"""Personal card/deck storage with explicit refresh and atomic, conflict-aware writes.

The library contains data only: equipping a deck never applies settings, changes
role slots, submits a task or starts a Blender operation.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import errno
import hashlib
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

from .catalog import CatalogCard, CardDeck, build_catalog
from .presets import normalize_preset


SCHEMA = 3
DEFAULT_DECK_ID = "builtin:starter"
FILENAME = "card_library.json"
MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_ITEMS = 4096


class CardLibraryError(RuntimeError):
    """Validation/storage refusal that a caller can show without losing its draft."""


@contextmanager
def _write_lock(path):
    """One nonblocking writer across Blender processes sharing this data dir.

    The stable lock inode is intentionally kept after close. Removing it would
    let a later process lock a new inode while an earlier writer still owns the
    previous one. OS locks are released automatically if a process terminates.
    """
    lock_path = path.with_name(path.name + ".lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0), 0o600)
    acquired = False
    try:
        if os.fstat(descriptor).st_size == 0:
            os.write(descriptor, b"\0")
        os.lseek(descriptor, 0, os.SEEK_SET)
        if os.name == "nt":
            import msvcrt
            lock = lambda: msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            unlock = lambda: msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            lock = lambda: fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            unlock = lambda: fcntl.flock(descriptor, fcntl.LOCK_UN)
        try:
            lock()
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise CardLibraryError("Card library is being edited elsewhere; try again") from exc
            raise
        acquired = True
        yield
    finally:
        if acquired:
            try:
                unlock()
            except OSError:
                # Closing also releases our lock; do not report a failed save
                # after a successful replace merely because unlock failed.
                pass
        os.close(descriptor)


def _required(value, label, limit=200):
    if not isinstance(value, str) or not value.strip():
        raise CardLibraryError(f"{label} cannot be empty")
    value = value.strip()
    if len(value) > limit:
        raise CardLibraryError(f"{label} is too long")
    return value


def _description(value):
    if not isinstance(value, str) or len(value) > 4000:
        raise CardLibraryError("Invalid card description")
    return value.strip()


def _prompt_text(value):
    _required(value, "Prompt text", 100000)
    if len(value) > 100000:
        raise CardLibraryError("Prompt text is too long")
    # Preserve authored line indentation and whitespace verbatim; content is
    # editable text, not an identity or display label.
    return value


def _ids(values):
    if not isinstance(values, (tuple, list)) or len(values) > MAX_ITEMS:
        raise CardLibraryError("Invalid deck card list")
    result = tuple(_required(value, "Card identity", 512) for value in values)
    if len(set(result)) != len(result):
        raise CardLibraryError("A deck cannot contain the same card twice")
    return result


class CardLibrary:
    def __init__(self, path=None, *, data_dir=None, command_sets=(), workflows=(), locale=None):
        if (path is None) == (data_dir is None):
            raise ValueError("Pass either a library file path or data_dir")
        self.path = Path(path) if path is not None else Path(data_dir) / FILENAME
        self._command_sets = tuple(command_sets)
        self._workflows = tuple(workflows)
        self._locale = locale
        self._prompts = ()
        self._presets = ()
        self._variants = ()
        self._personal_decks = ()
        self._active_deck_id = DEFAULT_DECK_ID
        self._disk_digest = None
        self.revision = 0
        self.load_error = ""
        self.read_only = False
        self._rebuild()
        self.refresh()

    @property
    def cards(self):
        return self._cards

    @property
    def decks(self):
        return self._decks

    @property
    def active_deck_id(self):
        return self._active_deck_id

    @property
    def active_deck(self):
        # An unavailable command set remains the saved choice. Show a safe
        # starter temporarily; reinstalling that set restores it on refresh.
        return self.get_deck(self._active_deck_id) or self.get_deck(DEFAULT_DECK_ID)

    def _rebuild(self):
        cards, decks = build_catalog(self._command_sets, workflows=self._workflows, locale=self._locale)
        sources = {card.id: card for card in cards}
        variants = tuple(replace(card, icon=sources[card.base_card_id].icon,
                                 art=sources[card.base_card_id].art,
                                 input_kinds=sources[card.base_card_id].input_kinds)
                         if card.base_card_id in sources else card for card in self._variants)
        self._cards = cards + self._prompts + self._presets + variants
        self._decks = decks + self._personal_decks
        self._card_index = {card.id: card for card in self._cards}
        self._deck_index = {deck.id: deck for deck in self._decks}

    def get_card(self, card_id):
        return self._card_index.get(card_id)

    def get_deck(self, deck_id):
        return self._deck_index.get(deck_id)

    def deck_cards(self, deck_id=None):
        deck = self.get_deck(deck_id) if deck_id is not None else self.active_deck
        return tuple(self._card_index[value] for value in deck.card_ids if value in self._card_index) if deck else ()

    def _read(self):
        try:
            with self.path.open("rb") as stream:
                raw = stream.read(MAX_FILE_BYTES + 1)
        except FileNotFoundError:
            return None, None
        if len(raw) > MAX_FILE_BYTES:
            raise CardLibraryError("Card library is too large")
        return raw, hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _decode(raw):
        if raw is None:
            return (), (), (), (), DEFAULT_DECK_ID
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict) or value.get("schema") not in {1, 2, SCHEMA}:
            raise CardLibraryError("Unsupported card library format")
        raw_prompts, raw_decks = value.get("prompts"), value.get("decks")
        raw_presets = value.get("presets", [])
        raw_variants = value.get("variants", [])
        if (not isinstance(raw_prompts, list) or not isinstance(raw_decks, list)
                or not isinstance(raw_presets, list) or len(raw_presets) > MAX_ITEMS
                or not isinstance(raw_variants, list) or len(raw_variants) > MAX_ITEMS
                or len(raw_prompts) > MAX_ITEMS or len(raw_decks) > MAX_ITEMS):
            raise CardLibraryError("Invalid card library contents")
        prompts, presets, variants, decks, seen = [], [], [], [], set()
        for item in raw_prompts:
            if not isinstance(item, dict):
                raise CardLibraryError("Invalid personal prompt card")
            identity = _required(item.get("id"), "Card identity", 512)
            if not identity.startswith("personal-prompt:") or identity in seen:
                raise CardLibraryError("Invalid personal prompt identity")
            seen.add(identity)
            prompts.append(CatalogCard(identity, _required(item.get("title"), "Card title"),
                _description(item.get("description", "")), "prompt",
                text=_prompt_text(item.get("text")),
                icon="prompt_optimizer/style", source="personal"))
        for item in raw_presets:
            if not isinstance(item, dict):
                raise CardLibraryError("Invalid personal configuration card")
            identity = _required(item.get("id"), "Card identity", 512)
            if not identity.startswith("personal-preset:") or identity in seen:
                raise CardLibraryError("Invalid personal configuration identity")
            seen.add(identity)
            presets.append(CatalogCard(identity, _required(item.get("title"), "Card title"),
                _description(item.get("description", "")), "preset",
                icon="navigation/settings", source="personal", preset=normalize_preset(item.get("preset"))))
        builtins = {card.id: card for card in build_catalog()[0]}
        for item in raw_variants:
            if not isinstance(item, dict):
                raise CardLibraryError("Invalid personal card variant")
            identity = _required(item.get("id"), "Card identity", 512)
            if not identity.startswith("personal-card:") or identity in seen:
                raise CardLibraryError("Invalid personal card identity")
            seen.add(identity)
            kind = item.get("kind")
            if not isinstance(kind, str) or kind not in {"prompt", "agent", "local", "generation", "preset", "image_edit"}:
                raise CardLibraryError("Invalid personal card kind")
            text = item.get("text", "")
            if not isinstance(text, str) or len(text) > 100000 or (kind in {"prompt", "agent"} and not text.strip()):
                raise CardLibraryError("Invalid card instruction")
            base = _required(item.get("base_card_id"), "Source card identity", 512)
            action = item.get("action_id", "")
            if not isinstance(action, str) or len(action) > 512:
                raise CardLibraryError("Invalid card action identity")
            # A saved variant can change safe authored defaults, never invent
            # a backend operation. Command actions retain their qualified ID.
            builtin = builtins.get(base)
            if builtin is not None:
                if kind != builtin.kind or action != builtin.action_id:
                    raise CardLibraryError("A card variant cannot change its execution action")
            elif base.startswith("command:"):
                if kind not in {"prompt", "agent"} or action != base.removeprefix("command:"):
                    raise CardLibraryError("Invalid command card variant")
            elif kind not in {"prompt", "preset"} or action:
                raise CardLibraryError("Unknown card variant source")
            variants.append(CatalogCard(identity, _required(item.get("title"), "Card title"),
                _description(item.get("description", "")), kind, action_id=action, text=text,
                icon=builtin.icon if builtin else "navigation/settings" if kind == "preset" else "prompt_optimizer/style",
                art=builtin.art if builtin else "", input_kinds=builtin.input_kinds if builtin else (),
                source="personal", base_card_id=base, preset=item.get("preset", {}),
                parameters=item.get("parameters", {})))
        seen.clear()
        for item in raw_decks:
            if not isinstance(item, dict):
                raise CardLibraryError("Invalid personal deck")
            identity = _required(item.get("id"), "Deck identity", 512)
            if not identity.startswith("personal-deck:") or identity in seen:
                raise CardLibraryError("Invalid personal deck identity")
            seen.add(identity)
            decks.append(CardDeck(identity, _required(item.get("title"), "Deck title"),
                _ids(item.get("card_ids")), _description(item.get("description", ""))))
        active = _required(value.get("active_deck_id", DEFAULT_DECK_ID), "Active deck identity", 512)
        return tuple(prompts), tuple(presets), tuple(variants), tuple(decks), active

    def refresh(self, *, command_sets=None, workflows=None, locale=None):
        """Reload on explicit request. A broken file never replaces known good memory."""
        before = (self._cards, self._decks, self._active_deck_id, self.load_error, self.read_only)
        if command_sets is not None:
            self._command_sets = tuple(command_sets)
        if workflows is not None:
            self._workflows = tuple(workflows)
        if locale is not None:
            self._locale = locale
        try:
            raw, digest = self._read()
            prompts, presets, variants, decks, active = self._decode(raw)
        except (OSError, ValueError, UnicodeError, RecursionError, CardLibraryError) as exc:
            self.load_error = f"Cannot load card library: {exc}"
            self.read_only = True
        else:
            self._prompts, self._personal_decks, self._active_deck_id = prompts, decks, active
            self._presets = presets
            self._variants = variants
            self._disk_digest = digest
            self.load_error = ""
            self.read_only = False
        self._rebuild()
        changed = before != (self._cards, self._decks, self._active_deck_id, self.load_error, self.read_only)
        if changed:
            self.revision += 1
        return changed

    def _save(self, prompts, decks, active, *, presets=None, variants=None):
        if self.read_only:
            raise CardLibraryError("Repair or restore the card library and refresh before editing")
        presets = self._presets if presets is None else tuple(presets)
        variants = self._variants if variants is None else tuple(variants)
        if len(prompts) > MAX_ITEMS or len(presets) > MAX_ITEMS or len(variants) > MAX_ITEMS or len(decks) > MAX_ITEMS:
            raise CardLibraryError("Card library item limit reached")
        value = {"schema": SCHEMA, "active_deck_id": active,
            "prompts": [{"id": p.id, "title": p.title, "text": p.text, "description": p.description} for p in prompts],
            "presets": [{"id": p.id, "title": p.title, "description": p.description,
                         "preset": normalize_preset(p.preset)} for p in presets],
            "variants": [{"id": p.id, "title": p.title, "description": p.description, "kind": p.kind,
                          "base_card_id": p.base_card_id, "action_id": p.action_id, "text": p.text,
                          "preset": normalize_preset(p.preset) if p.kind == "preset" else {},
                          "parameters": dict(p.parameters)} for p in variants],
            "decks": [{"id": d.id, "title": d.title, "card_ids": list(d.card_ids), "description": d.description} for d in decks]}
        raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        if len(raw) > MAX_FILE_BYTES:
            raise CardLibraryError("Card library is too large")
        temporary = None
        try:
            _, digest = self._read()
            if digest != self._disk_digest:
                raise CardLibraryError("Card library changed externally; refresh before editing")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="wb", dir=self.path.parent,
                    prefix=self.path.name + ".", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            # Only this short commit boundary holds the cross-process lock.
            # The final digest check must be inside it, otherwise two writers
            # can both pass the check and silently replace each other's data.
            with _write_lock(self.path):
                if self._read()[1] != self._disk_digest:
                    raise CardLibraryError("Card library changed externally; refresh before editing")
                os.replace(temporary, self.path)
                temporary = None
        except OSError as exc:
            raise CardLibraryError(f"Cannot save card library: {exc}") from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        self._prompts, self._personal_decks, self._active_deck_id = tuple(prompts), tuple(decks), active
        self._presets = presets
        self._variants = variants
        self._disk_digest = hashlib.sha256(raw).hexdigest()
        self._rebuild()
        self.revision += 1

    def _editable_deck(self, deck_id):
        deck = self.get_deck(deck_id)
        if deck is None:
            raise CardLibraryError("Deck is unavailable")
        if deck.readonly:
            raise CardLibraryError("Duplicate this recommended deck before editing")
        return deck

    def _replace_deck(self, deck):
        decks = tuple(deck if item.id == deck.id else item for item in self._personal_decks)
        self._save(self._prompts, decks, self._active_deck_id)
        return deck

    def create_deck(self, title, card_ids=(), description=""):
        deck = CardDeck("personal-deck:" + uuid4().hex, _required(title, "Deck title"),
            _ids(card_ids), _description(description))
        self._save(self._prompts, self._personal_decks + (deck,), self._active_deck_id)
        return deck

    def rename_deck(self, deck_id, title):
        return self._replace_deck(replace(self._editable_deck(deck_id), title=_required(title, "Deck title")))

    def duplicate_deck(self, deck_id, title=None):
        deck = self.get_deck(deck_id)
        if deck is None:
            raise CardLibraryError("Deck is unavailable")
        return self.create_deck(title if title is not None else deck.title + " (copy)", deck.card_ids, deck.description)

    def delete_deck(self, deck_id):
        self._editable_deck(deck_id)
        decks = tuple(deck for deck in self._personal_decks if deck.id != deck_id)
        active = DEFAULT_DECK_ID if self._active_deck_id == deck_id else self._active_deck_id
        self._save(self._prompts, decks, active)

    def equip_deck(self, deck_id):
        if self.get_deck(deck_id) is None:
            raise CardLibraryError("Deck is unavailable")
        if self._active_deck_id != deck_id:
            self._save(self._prompts, self._personal_decks, deck_id)
        return self.get_deck(deck_id)

    def add_card(self, deck_id, card_id, index=None):
        deck = self._editable_deck(deck_id)
        if self.get_card(card_id) is None:
            raise CardLibraryError("Card is unavailable")
        if card_id in deck.card_ids:
            return deck
        ids = list(deck.card_ids)
        ids.insert(len(ids) if index is None else self._index(index, len(ids)), card_id)
        return self._replace_deck(replace(deck, card_ids=_ids(ids)))

    def remove_card(self, deck_id, card_id):
        deck = self._editable_deck(deck_id)
        if card_id not in deck.card_ids:
            return deck
        return self._replace_deck(replace(deck, card_ids=tuple(value for value in deck.card_ids if value != card_id)))

    @staticmethod
    def _index(index, size):
        if not isinstance(index, int) or isinstance(index, bool) or index < 0 or index > size:
            raise CardLibraryError("Card position is outside this deck")
        return index

    def move_card(self, deck_id, card_id, index):
        deck = self._editable_deck(deck_id)
        if card_id not in deck.card_ids:
            raise CardLibraryError("This card is not in the deck")
        self._index(index, len(deck.card_ids) - 1)
        ids = list(deck.card_ids)
        ids.remove(card_id)
        ids.insert(index, card_id)
        if tuple(ids) == deck.card_ids:
            return deck
        return self._replace_deck(replace(deck, card_ids=tuple(ids)))

    def create_prompt(self, title, text, description=""):
        card = CatalogCard("personal-prompt:" + uuid4().hex, _required(title, "Card title"),
            _description(description), "prompt", text=_prompt_text(text),
            icon="prompt_optimizer/style", source="personal")
        self._save(self._prompts + (card,), self._personal_decks, self._active_deck_id)
        return card

    def update_prompt(self, card_id, *, title=None, text=None, description=None):
        card = self.get_card(card_id)
        if card is None or card.source != "personal" or card.kind != "prompt":
            raise CardLibraryError("Only personal prompt cards can be edited")
        if card.base_card_id:
            return self.update_card(card_id, **{key: value for key, value in
                {"title": title, "text": text, "description": description}.items() if value is not None})
        card = replace(card, title=card.title if title is None else _required(title, "Card title"),
            text=card.text if text is None else _prompt_text(text),
            description=card.description if description is None else _description(description))
        prompts = tuple(card if item.id == card_id else item for item in self._prompts)
        self._save(prompts, self._personal_decks, self._active_deck_id)
        return card

    def delete_prompt(self, card_id):
        card = self.get_card(card_id)
        if card is None or card.source != "personal" or card.kind != "prompt":
            raise CardLibraryError("Only personal prompt cards can be deleted")
        if card.base_card_id:
            return self.delete_card(card_id)
        prompts = tuple(item for item in self._prompts if item.id != card_id)
        decks = tuple(replace(deck, card_ids=tuple(value for value in deck.card_ids if value != card_id))
            for deck in self._personal_decks)
        self._save(prompts, decks, self._active_deck_id)

    def create_preset(self, title, preset, description=""):
        """Save portable settings, retaining the same atomic/locked commit path."""
        card = CatalogCard("personal-preset:" + uuid4().hex, _required(title, "Card title"),
            _description(description), "preset", icon="navigation/settings", source="personal",
            preset=normalize_preset(preset))
        self._save(self._prompts, self._personal_decks, self._active_deck_id,
                   presets=self._presets + (card,))
        return card

    def delete_preset(self, card_id):
        card = self.get_card(card_id)
        if card is None or card.source != "personal" or card.kind != "preset":
            raise CardLibraryError("Only personal configuration cards can be deleted")
        if card.base_card_id:
            return self.delete_card(card_id)
        presets = tuple(item for item in self._presets if item.id != card_id)
        decks = tuple(replace(deck, card_ids=tuple(value for value in deck.card_ids if value != card_id))
                      for deck in self._personal_decks)
        self._save(self._prompts, decks, self._active_deck_id, presets=presets)

    def preview_card(self, card_id, changes=None, *, expected=None, **kwargs):
        """Validate and freeze one use without persisting or changing identity."""
        card = self.get_card(card_id)
        if card is None:
            raise CardLibraryError("Card is unavailable")
        if expected is not None and card != expected:
            raise CardLibraryError("This card changed; reload its details before saving")
        values = dict(changes or {})
        values.update(kwargs)
        allowed = {"title", "description"}
        if card.kind in {"prompt", "agent", "generation"}:
            allowed.add("text")
        if card.kind == "preset":
            allowed.add("preset")
        if card.kind == "generation":
            allowed.add("parameters")
        if set(values) - allowed:
            raise CardLibraryError("A card variant cannot change its execution action")
        if "title" in values:
            values["title"] = _required(values["title"], "Card title")
        if "description" in values:
            values["description"] = _description(values["description"])
        if "text" in values:
            if card.kind in {"prompt", "agent"}:
                values["text"] = _prompt_text(values["text"])
            elif not isinstance(values["text"], str) or len(values["text"]) > 100000:
                raise CardLibraryError("Invalid card instruction")
        # Authored edits must not be shadowed by a built-in localization.
        return replace(card, **values, translations={})

    def create_variant(self, card_id, *, expected=None, **changes):
        card = self.preview_card(card_id, changes, expected=expected)
        if card.kind == "workflow":
            raise CardLibraryError("Multi-step cards use their original workflow; add them to a personal deck")
        card = replace(card, id="personal-card:" + uuid4().hex, source="personal",
                       base_card_id=card.base_card_id or card.id)
        self._save(self._prompts, self._personal_decks, self._active_deck_id,
                   variants=self._variants + (card,))
        return card

    def update_card(self, card_id, *, expected=None, **changes):
        original = self.get_card(card_id)
        if original is None or original.source != "personal":
            raise CardLibraryError("Save a personal copy before editing this card")
        card = self.preview_card(card_id, changes, expected=expected)
        prompts = tuple(card if item.id == card_id else item for item in self._prompts)
        presets = tuple(card if item.id == card_id else item for item in self._presets)
        variants = tuple(card if item.id == card_id else item for item in self._variants)
        self._save(prompts, self._personal_decks, self._active_deck_id, presets=presets, variants=variants)
        return card

    def delete_card(self, card_id):
        card = self.get_card(card_id)
        if card is None or card.source != "personal":
            raise CardLibraryError("Only personal cards can be deleted")
        decks = tuple(replace(deck, card_ids=tuple(value for value in deck.card_ids if value != card_id))
                      for deck in self._personal_decks)
        self._save(tuple(item for item in self._prompts if item.id != card_id), decks, self._active_deck_id,
                   presets=tuple(item for item in self._presets if item.id != card_id),
                   variants=tuple(item for item in self._variants if item.id != card_id))
