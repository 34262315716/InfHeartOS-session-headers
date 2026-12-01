"""Portable translation packages and baseline/current/incoming merge decisions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import io
import json
from pathlib import Path
import re

from .model import Catalog, Entry, LOCALES, format_error, identity
from .store import DraftStore

FIELDS = ("format_version", "locale", "source_commit", "catalog_fingerprint", "id", "kind", "context",
          "source", "base_translation", "translation", "reviewed", "note", "locations", "base_reviewed", "base_note")
# Chinese is the original every language is translated from; ja/ko exports show it beside the English.
REFERENCE_LOCALE = "zh_HANS"
REFERENCE = "reference"
# Read-only cells after the package fields; import ignores them.
CSV_FIELDS = (*FIELDS, REFERENCE)


def spreadsheet_text(text: str) -> str:
    # Only editable cells are plain text. Protect formula/numeric-like values
    # with the conventional text prefix; CSV quoting preserves real newlines.
    protect = bool(text and (text[0] in "'=+-@ \t\r\n" or re.fullmatch(r"[0-9.]+", text)))
    return "'" + text if protect else text


def export_package(catalog: Catalog, store: DraftStore, locale: str, entries: tuple[Entry, ...], *, changes: bool) -> dict:
    if locale not in LOCALES:
        raise ValueError("Select a target language")
    rows: list[dict] = []
    for entry in entries:
        draft = store.get(entry, locale)
        if changes and (draft is None or (draft.translation == entry.base(locale) and not draft.reviewed and not draft.note)):
            continue
        # A stale draft keeps its original source/base for honest three-way review.
        row = dict(id=entry.id, kind=entry.kind, context=entry.context,
                   source=draft.source if draft else entry.source,
                   base_translation=draft.base if draft else entry.base(locale),
                   translation=draft.translation if draft else entry.base(locale),
                   reviewed=bool(draft and draft.reviewed and draft.fingerprint == entry.fingerprint(locale)),
                   note=draft.note if draft else "", base_reviewed=False, base_note="",
                   locations=[asdict(location) for location in entry.locations])
        if locale != REFERENCE_LOCALE:
            row[REFERENCE] = store.value(entry, REFERENCE_LOCALE)
        rows.append(row)
    return dict(format_version=1, locale=locale, source_commit=catalog.source_commit,
                catalog_fingerprint=catalog.fingerprint, entries=rows)


def encode_package(package: dict, csv_format: bool = False) -> str:
    if not csv_format:
        return json.dumps(package, ensure_ascii=False, indent=2) + "\n"
    stream = io.StringIO(newline="")
    reference = any(REFERENCE in row for row in package["entries"])
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS if reference else FIELDS)
    writer.writeheader()
    for row in package["entries"]:
        record = {key: package[key] for key in FIELDS[:4]}
        # Identity and baseline cells stay encoded; translators edit plain text.
        record.update({key: json.dumps(row[key], ensure_ascii=False) for key in FIELDS[4:]})
        for key in ("translation", "note"):
            record[key] = spreadsheet_text(row[key])
        if reference:
            record[REFERENCE] = spreadsheet_text(row.get(REFERENCE, ""))
        writer.writerow(record)
    return "\ufeff" + stream.getvalue()


def read_package(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() != ".csv":
        data = json.loads(text)
    else:
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            raise ValueError("Empty translation package")
        data = {key: rows[0][key] for key in FIELDS[:4]}
        data["format_version"] = int(data["format_version"])
        if any(any(row[key] != rows[0][key] for key in FIELDS[:4]) for row in rows):
            raise ValueError("Mixed translation package metadata")
        data["entries"] = [{key: (row[key][1:] if row[key].startswith("'") else row[key])
                            if key in {"translation", "note"} else json.loads(row[key])
                            for key in FIELDS[4:]} for row in rows]
    if not isinstance(data, dict) or data.get("format_version") != 1 or data.get("locale") not in LOCALES:
        raise ValueError("Unsupported translation package")
    if not isinstance(data.get("entries"), list):
        raise ValueError("Invalid translation entries")
    for row in data["entries"]:
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) for key in
                                            ("id", "kind", "source", "base_translation", "translation")):
            raise ValueError("Invalid translation entry")
        if row.get("context") is not None and not isinstance(row["context"], str):
            raise ValueError("Invalid translation context")
        if not isinstance(row.get("reviewed", False), bool) or not isinstance(row.get("note", ""), str):
            raise ValueError("Invalid review metadata")
    return data


@dataclass
class ImportRow:
    id: str
    source: str
    base: str
    current: str
    incoming: str
    status: str
    note: str = ""
    reviewed: bool = False
    choice: str = ""
    current_source: str = ""

    @property
    def can_apply(self) -> bool:
        return self.status in {"ready", "metadata", "conflict"} or (
            self.status == "source_changed" and bool(self.current_source))


def review_package(package: dict, catalog: Catalog, store: DraftStore) -> list[ImportRow]:
    locale = package["locale"]
    seen: set[str] = set()
    resolved = [catalog.by_id.get(row["id"]) or catalog.legacy_ids.get(row["id"]) for row in package["entries"]]
    ids = [entry.id if entry else row["id"] for row, entry in zip(package["entries"], resolved)]
    duplicates = {key for key in ids if key in seen or seen.add(key)}
    result: list[ImportRow] = []
    for data, entry, key in zip(package["entries"], resolved, ids):
        current = store.value(entry, locale) if entry else ""
        incoming, base = data["translation"], data["base_translation"]
        migrated = (entry is not None and catalog.legacy_ids.get(identity(data["kind"], data["context"], data["source"])) == entry
                    and data["kind"] == entry.kind and data["context"] == entry.context
                    and data["id"] in {entry.id, identity(data["kind"], data["context"], data["source"])})
        if key in duplicates:
            state = "duplicate"
        elif entry is None:
            state = "unknown"
        elif entry.source != data["source"] or entry.kind != data["kind"] or entry.context != data["context"]:
            state = "source_changed"
        elif format_error(entry.source, incoming):
            state = "error"
        elif not incoming:
            state = "empty"
        elif incoming == current:
            draft = store.get(entry, locale)
            current_meta = (draft.note if draft else "", bool(draft and draft.reviewed))
            incoming_meta = (data.get("note", ""), data.get("reviewed", False))
            base_meta = (data.get("base_note", ""), data.get("base_reviewed", False))
            state = ("same" if incoming_meta == current_meta else "metadata" if current_meta == base_meta
                     else "keep_local" if incoming_meta == base_meta else "conflict")
        elif current == base:
            state = "ready"
        elif incoming == base:
            state = "keep_local"
        else:
            state = "conflict"
        result.append(ImportRow(key, data["source"], base, current, incoming, state,
                                data.get("note", ""), data.get("reviewed", False),
                                "incoming" if state in {"ready", "metadata"} else "",
                                entry.source if migrated else ""))
    return result


def apply_import(rows: list[ImportRow], locale: str, catalog: Catalog, store: DraftStore, batch: str) -> int:
    accepted = [row for row in rows if row.choice == "incoming" and row.can_apply]
    if not accepted:
        return 0
    # Do not overwrite edits made while an import review was open.
    if any(store.value(catalog.by_id[row.id], locale) != row.current for row in accepted):
        raise ValueError("Local translations changed; reopen import review")
    if any(not row.incoming or format_error(catalog.by_id[row.id].source, row.incoming) for row in accepted):
        raise ValueError("Invalid translation in import selection")
    old = store.drafts.copy(), store.undo, store.undo_after, store.batch, store.revision
    try:
        store.undo = {store.key(catalog.by_id[row.id], locale): store.get(catalog.by_id[row.id], locale) for row in accepted}
        for row in accepted:
            store.edit(catalog.by_id[row.id], locale, row.incoming,
                       reviewed=row.reviewed and not row.current_source, note=row.note)
        store.batch = batch
        store.undo_after = {store.key(catalog.by_id[row.id], locale): store.get(catalog.by_id[row.id], locale) for row in accepted}
        store.save()
    except Exception:
        store.drafts, store.undo, store.undo_after, store.batch, store.revision = old
        raise
    return len(accepted)
