"""Stable, self-contained drag data for prompt optimizer cards.

Prompt cards are text instructions rather than media assets.  Keeping their
drag protocol separate from :mod:`studio.gui.asset_drag_payload` lets a drop
target decide whether it wants to append text, build a task, or submit a
generation without pretending that the prompt has a filesystem path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from .models import OptimizationDraft, PromptCatalog


# Keep the public symbol and wire value explicit: controller/event code uses
# this type marker to distinguish prompt drops from media asset drops.
PROMPT_DRAG_PAYLOAD_TYPE = "IHO_PROMPT_DRAG"
PROMPT_DRAG_SCHEMA_VERSION = 1
PROMPT_DRAG_MAX_ITEMS = 256
PROMPT_DRAG_MAX_BYTES = 2 * 1024 * 1024
PROMPT_DRAG_CONTENT_KINDS = frozenset({"points", "optimized"})


class PromptDragPayloadError(ValueError):
    """Raised when a prompt drag payload is malformed or exceeds its budget."""


def _require_text(value: object, name: str, *, allow_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise PromptDragPayloadError(f"{name} must be a string")
    value = value.strip()
    if not allow_empty and not value:
        raise PromptDragPayloadError(f"{name} must be nonempty")
    return value


def _require_revision(value: object) -> int:
    # ``bool`` is an ``int`` subclass but is not a useful revision value.
    if type(value) is not int:
        raise PromptDragPayloadError("source_revision must be an integer")
    if value < -1:
        raise PromptDragPayloadError("source_revision must be >= -1")
    return value


@dataclass(frozen=True)
class PromptDragItem:
    """A frozen catalog point carried by a prompt drag."""

    id: str
    category_id: str
    category_label: str
    label: str
    fragment: str
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _require_text(self.id, "item.id", allow_empty=False))
        object.__setattr__(self, "category_id", _require_text(self.category_id, "item.category_id", allow_empty=False))
        object.__setattr__(self, "category_label", _require_text(self.category_label, "item.category_label", allow_empty=False))
        object.__setattr__(self, "label", _require_text(self.label, "item.label", allow_empty=False))
        object.__setattr__(self, "fragment", _require_text(self.fragment, "item.fragment", allow_empty=False))
        object.__setattr__(self, "note", _require_text(self.note, "item.note"))

    @property
    def prompt_fragment(self) -> str:
        """Alias used by drop targets that call fragments ``prompt_fragment``."""

        return self.fragment

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "category_id": self.category_id,
            "category_label": self.category_label,
            "label": self.label,
            "fragment": self.fragment,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, raw: object) -> "PromptDragItem":
        if not isinstance(raw, dict):
            raise PromptDragPayloadError("Prompt drag item must be an object")
        required = ("id", "category_id", "category_label", "label", "fragment")
        missing = [key for key in required if key not in raw]
        if missing:
            raise PromptDragPayloadError(f"Prompt drag item is missing {missing[0]!r}")
        return cls(
            id=raw["id"],
            category_id=raw["category_id"],
            category_label=raw["category_label"],
            label=raw["label"],
            fragment=raw["fragment"],
            note=raw.get("note", ""),
        )


@dataclass(frozen=True)
class PromptDragPayload:
    """Serialized prompt content exchanged between drag sources and drop targets.

    ``content_kind == "points"`` carries the selected catalog items and their
    assembled fragment.  ``content_kind == "optimized"`` carries the frozen
    optimized text; its source items are intentionally empty so a result stays
    independent of later card selection changes.
    """

    mode: str
    content_kind: str
    prompt_fragment: str
    items: tuple[PromptDragItem, ...] = ()
    source_prompt: str = ""
    source_revision: int = -1
    drop_id: str = field(init=False)

    def __post_init__(self) -> None:
        mode = _require_text(self.mode, "mode", allow_empty=False)
        if mode not in {"image", "video", "model"}:
            raise PromptDragPayloadError(f"Unknown prompt drag mode: {mode!r}")
        content_kind = _require_text(self.content_kind, "content_kind", allow_empty=False)
        if content_kind not in PROMPT_DRAG_CONTENT_KINDS:
            raise PromptDragPayloadError(f"Unknown prompt drag content_kind: {content_kind!r}")
        prompt_fragment = _require_text(self.prompt_fragment, "prompt_fragment", allow_empty=False)
        if not isinstance(self.items, tuple):
            raise PromptDragPayloadError("items must be a tuple")
        if len(self.items) > PROMPT_DRAG_MAX_ITEMS:
            raise PromptDragPayloadError(
                f"At most {PROMPT_DRAG_MAX_ITEMS} prompt items can be dragged together"
            )
        if any(not isinstance(item, PromptDragItem) for item in self.items):
            raise PromptDragPayloadError("items must contain PromptDragItem values")
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise PromptDragPayloadError("Prompt drag items must have unique ids")
        if content_kind == "optimized" and self.items:
            raise PromptDragPayloadError("optimized payloads cannot carry catalog items")
        if content_kind == "points" and not self.items:
            raise PromptDragPayloadError("points payloads require at least one catalog item")
        source_prompt = _require_text(self.source_prompt, "source_prompt")
        source_revision = _require_revision(self.source_revision)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "content_kind", content_kind)
        object.__setattr__(self, "prompt_fragment", prompt_fragment)
        object.__setattr__(self, "source_prompt", source_prompt)
        object.__setattr__(self, "source_revision", source_revision)
        object.__setattr__(self, "drop_id", self._calculate_drop_id())
        self._validate_size()

    @property
    def text(self) -> str:
        """Short alias for drop targets that use a generic text property."""

        return self.prompt_fragment

    @property
    def optimized_text(self) -> str:
        """Compatibility view of the dragged text for optimized drops."""

        return self.prompt_fragment if self.content_kind == "optimized" else ""

    @property
    def payload_type(self) -> str:
        return PROMPT_DRAG_PAYLOAD_TYPE

    def _canonical_dict(self) -> dict:
        return {
            "type": PROMPT_DRAG_PAYLOAD_TYPE,
            "schema_version": PROMPT_DRAG_SCHEMA_VERSION,
            "mode": self.mode,
            "content_kind": self.content_kind,
            "prompt_fragment": self.prompt_fragment,
            "items": [item.to_dict() for item in self.items],
            "source_prompt": self.source_prompt,
            "source_revision": self.source_revision,
        }

    def _calculate_drop_id(self) -> str:
        canonical = json.dumps(
            self._canonical_dict_without_drop_id(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _canonical_dict_without_drop_id(self) -> dict:
        return {
            "type": PROMPT_DRAG_PAYLOAD_TYPE,
            "schema_version": PROMPT_DRAG_SCHEMA_VERSION,
            "mode": self.mode,
            "content_kind": self.content_kind,
            "prompt_fragment": self.prompt_fragment,
            "items": [item.to_dict() for item in self.items],
            "source_prompt": self.source_prompt,
            "source_revision": self.source_revision,
        }

    def _validate_size(self) -> None:
        encoded = self.to_json().encode("utf-8")
        if len(encoded) > PROMPT_DRAG_MAX_BYTES:
            raise PromptDragPayloadError(
                f"Prompt drag payload exceeds {PROMPT_DRAG_MAX_BYTES} bytes"
            )

    def to_dict(self) -> dict:
        data = self._canonical_dict_without_drop_id()
        data["drop_id"] = self.drop_id
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def to_bytes(self) -> bytes:
        return self.to_json().encode("utf-8")

    @classmethod
    def from_catalog(
        cls,
        catalog: "PromptCatalog",
        selected: Iterable[str],
        *,
        content_kind: str = "points",
        optimized_text: str = "",
        source_prompt: str = "",
        source_revision: int = -1,
    ) -> "PromptDragPayload":
        selected_ids = list(selected)
        if any(not isinstance(item_id, str) or not item_id for item_id in selected_ids):
            raise PromptDragPayloadError("selected must contain nonempty item ids")
        selected_set = set(selected_ids)
        known_ids = catalog.item_ids()
        unknown = selected_set - known_ids
        if unknown:
            raise PromptDragPayloadError(f"Unknown selected prompt item: {sorted(unknown)[0]!r}")
        if content_kind == "optimized":
            return cls(
                mode=catalog.mode,
                content_kind=content_kind,
                prompt_fragment=optimized_text,
                source_prompt=source_prompt,
                source_revision=source_revision,
            )
        if content_kind != "points":
            raise PromptDragPayloadError(f"Unknown prompt drag content_kind: {content_kind!r}")
        items: list[PromptDragItem] = []
        for category in catalog.categories:
            for item in category.items:
                if item.id not in selected_set:
                    continue
                fragment = (item.example or item.note or item.label).strip()
                if not fragment:
                    raise PromptDragPayloadError(f"Catalog item {item.id!r} has no prompt text")
                items.append(PromptDragItem(
                    id=item.id,
                    category_id=category.id,
                    category_label=category.label,
                    label=item.label,
                    fragment=fragment,
                    note=item.note,
                ))
        if not items:
            raise PromptDragPayloadError("At least one prompt item must be selected")
        return cls(
            mode=catalog.mode,
            content_kind="points",
            prompt_fragment=assemble_prompt_fragment(item.fragment for item in items),
            items=tuple(items),
            source_prompt=source_prompt,
            source_revision=source_revision,
        )

    @classmethod
    def from_draft(
        cls,
        catalog: "PromptCatalog",
        draft: "OptimizationDraft",
        *,
        optimized: bool = False,
    ) -> "PromptDragPayload":
        source_revision = draft.source_revision
        source_prompt = draft.source_prompt
        if optimized:
            return cls.from_catalog(
                catalog,
                (),
                content_kind="optimized",
                optimized_text=draft.optimized_text,
                source_prompt=source_prompt,
                source_revision=source_revision,
            )
        return cls.from_catalog(
            catalog,
            draft.selected,
            source_prompt=source_prompt,
            source_revision=source_revision,
        )

    @classmethod
    def from_dict(cls, raw: object) -> "PromptDragPayload":
        if not isinstance(raw, dict):
            raise PromptDragPayloadError("Prompt drag payload must be an object")
        if raw.get("type") != PROMPT_DRAG_PAYLOAD_TYPE:
            raise PromptDragPayloadError("Unknown prompt drag payload type")
        if raw.get("schema_version") != PROMPT_DRAG_SCHEMA_VERSION:
            raise PromptDragPayloadError("Unsupported prompt drag schema_version")
        raw_items = raw.get("items", [])
        if not isinstance(raw_items, list):
            raise PromptDragPayloadError("Prompt drag items must be a list")
        items = tuple(PromptDragItem.from_dict(item) for item in raw_items)
        try:
            payload = cls(
                mode=raw.get("mode"),
                content_kind=raw.get("content_kind"),
                prompt_fragment=raw.get("prompt_fragment"),
                items=items,
                source_prompt=raw.get("source_prompt", ""),
                source_revision=raw.get("source_revision", -1),
            )
        except (TypeError, AttributeError) as error:
            raise PromptDragPayloadError("Malformed prompt drag payload") from error
        supplied_drop_id = raw.get("drop_id")
        if not isinstance(supplied_drop_id, str) or supplied_drop_id != payload.drop_id:
            raise PromptDragPayloadError("Prompt drag drop_id does not match payload")
        return payload

    @classmethod
    def from_json(cls, raw: str | bytes | bytearray) -> "PromptDragPayload":
        if isinstance(raw, (bytes, bytearray)):
            try:
                raw = bytes(raw).decode("utf-8")
            except UnicodeDecodeError as error:
                raise PromptDragPayloadError("Prompt drag JSON must be UTF-8") from error
        if not isinstance(raw, str):
            raise PromptDragPayloadError("Prompt drag JSON must be text")
        if len(raw.encode("utf-8")) > PROMPT_DRAG_MAX_BYTES:
            raise PromptDragPayloadError("Prompt drag JSON exceeds size limit")
        try:
            value = json.loads(raw)
        except (TypeError, ValueError, UnicodeError) as error:
            raise PromptDragPayloadError("Invalid prompt drag JSON") from error
        return cls.from_dict(value)

    @classmethod
    def from_bytes(cls, raw: bytes | bytearray | str) -> "PromptDragPayload":
        return cls.from_json(raw)


def assemble_prompt_fragment(fragments: Iterable[str]) -> str:
    """Join prompt fragments in a predictable, generation-friendly form."""

    values = []
    for fragment in fragments:
        value = _require_text(fragment, "prompt fragment", allow_empty=False)
        values.append(value)
    if not values:
        raise PromptDragPayloadError("At least one prompt fragment is required")
    return "\n".join(values)


__all__ = [
    "PROMPT_DRAG_CONTENT_KINDS",
    "PROMPT_DRAG_MAX_BYTES",
    "PROMPT_DRAG_MAX_ITEMS",
    "PROMPT_DRAG_PAYLOAD_TYPE",
    "PROMPT_DRAG_SCHEMA_VERSION",
    "PromptDragItem",
    "PromptDragPayload",
    "PromptDragPayloadError",
    "assemble_prompt_fragment",
]
