"""Atomic user drafts and reversible import batches, independent of Blender."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile

from .model import Catalog, Draft, Entry, LOCALES, format_error


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class DraftStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.drafts: dict[str, Draft] = {}
        self.view: dict[str, str] = {}
        self.undo: dict[str, Draft | None] = {}
        self.undo_after: dict[str, Draft] = {}
        self.batch: str = ""
        self.revision = 0
        self.source_migrations: set[str] = set()
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("format_version") != 1:
                raise ValueError("Unsupported draft version")
            self.drafts = {key: Draft(**value) for key, value in data["drafts"].items()}
            self.view = data.get("view", {})
            self.undo = {key: Draft(**value) if value is not None else None
                         for key, value in data.get("undo", {}).items()}
            self.batch = data.get("batch", "")
            self.undo_after = {key: Draft(**value) for key, value in data.get("undo_after", {}).items()}
            self.source_migrations = set(data.get("source_migrations", ()))

    @staticmethod
    def key(entry: Entry, locale: str) -> str:
        return locale + ":" + entry.id

    def get(self, entry: Entry, locale: str) -> Draft | None:
        return self.drafts.get(self.key(entry, locale))

    def value(self, entry: Entry, locale: str) -> str:
        draft = self.get(entry, locale)
        return draft.translation if draft else entry.base(locale)

    def edit(self, entry: Entry, locale: str, text: str, *, reviewed: bool = False, note: str = "") -> None:
        if locale not in LOCALES:
            raise ValueError("English source is read-only")
        if reviewed and (not text or format_error(entry.source, text)):
            raise ValueError("Cannot review an invalid translation")
        self.drafts[self.key(entry, locale)] = Draft(entry.source, entry.base(locale), text,
                                                    entry.fingerprint(locale), reviewed, note)
        self.revision += 1

    def save(self) -> None:
        atomic_json(self.path, dict(format_version=1, drafts={key: asdict(value) for key, value in self.drafts.items()},
                                   view=self.view, batch=self.batch, source_migrations=sorted(self.source_migrations),
                                   undo_after={key: asdict(value) for key, value in self.undo_after.items()},
                                   undo={key: asdict(value) if value is not None else None for key, value in self.undo.items()}))

    def migrate_sources(self, catalog: Catalog) -> None:
        """Carry drafts forward once; keep old records for explicit conflict review.

        Fingerprints retain the previous source so migrated text needs review.
        If a canonical English draft already exists it always wins initially.
        """
        old = (self.drafts.copy(), self.undo.copy(), self.undo_after.copy(),
               self.view.copy(), self.source_migrations.copy(), self.revision)
        try:
            for legacy_id, entry in catalog.legacy_ids.items():
                for locale in LOCALES:
                    legacy_key = locale + ":" + legacy_id
                    if legacy_key not in self.drafts or legacy_key in self.source_migrations:
                        continue
                    key = self.key(entry, locale)
                    if key not in self.drafts:
                        self.drafts[key] = self.drafts[legacy_key]
                        for history in (self.undo, self.undo_after):
                            if legacy_key in history:
                                history[key] = history.pop(legacy_key)
                    self.source_migrations.add(legacy_key)
            selected = catalog.legacy_ids.get(self.view.get("selected", ""))
            if selected:
                self.view["selected"] = selected.id
            if self.source_migrations != old[4] or self.view != old[3]:
                self.revision += 1
                self.save()
        except Exception:
            (self.drafts, self.undo, self.undo_after, self.view,
             self.source_migrations, self.revision) = old
            raise

    def older_drafts(self, catalog: Catalog, locale: str) -> dict:
        """Use the existing import review for retained, potentially colliding drafts."""
        return dict(format_version=1, locale=locale, source_commit="", catalog_fingerprint="", entries=[
            dict(id=legacy_id, kind="ui", context=entry.context, source=draft.source,
                 base_translation=draft.base, translation=draft.translation,
                 reviewed=False, note=draft.note)
            for legacy_id, entry in catalog.legacy_ids.items()
            if (draft := self.drafts.get(locale + ":" + legacy_id)) is not None])

    def has_older_drafts(self, catalog: Catalog, locale: str) -> bool:
        return any(key.startswith(locale + ":") and key.split(":", 1)[1] in catalog.legacy_ids
                   for key in self.drafts)

    def undo_import(self) -> None:
        if any(self.drafts.get(key) != value for key, value in self.undo_after.items()):
            raise ValueError("Imported translations were edited; undo would overwrite newer drafts")
        for key, old in self.undo.items():
            if old is None:
                self.drafts.pop(key, None)
            else:
                self.drafts[key] = old
        self.undo.clear()
        self.undo_after.clear()
        self.batch = ""
        self.revision += 1
        self.save()
