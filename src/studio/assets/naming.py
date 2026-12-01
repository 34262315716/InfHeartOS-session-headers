"""Reviewable asset display names and durable, conflict-aware batch undo."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import re
import time
from typing import TYPE_CHECKING
import unicodedata
from uuid import uuid4

from .models import AssetLibrarySnapshot, ManagedAsset
from .tagging import tag_matches_language

if TYPE_CHECKING:
    from .store import AssetLibraryStore


@dataclass(frozen=True)
class NamingOptions:
    language: str = "auto"
    instructions: str = ""
    preserve_numbers: bool = True


@dataclass
class NameProposal:
    asset_id: str
    before: str
    name: str
    name_revision: int = 0
    identity: tuple[str, ...] = ()
    selected: bool = True
    uncertain: bool = False
    language_mismatch: bool = False
    number_mismatch: bool = False

    @property
    def needs_confirmation(self) -> bool:
        return self.uncertain or self.language_mismatch or self.number_mismatch

    @property
    def review_reason(self) -> str:
        if self.name.strip() == self.before:
            return "Name unchanged"
        if self.language_mismatch:
            return "Language mismatch"
        if self.number_mismatch:
            return "Existing numbers missing"
        return "Needs confirmation" if self.uncertain else ""


def asset_identity(asset: ManagedAsset) -> tuple[str, ...]:
    return (asset.storage_mode, asset.managed_relpath, asset.external_path, asset.sha256)


def clean_name(value: str) -> str:
    name = unicodedata.normalize("NFC", value).strip()
    if not name or len(name) > 120 or any(unicodedata.category(c).startswith("C") for c in name):
        raise ValueError("Enter a name of 1–120 characters without control characters")
    return " ".join(name.split())


def parse_name(text: str, asset_id: str, before: str, options: NamingOptions) -> NameProposal:
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    value = json.loads(raw)
    if (not isinstance(value, dict) or value.get("asset_id") != asset_id or
            not isinstance(value.get("name"), str) or type(value.get("uncertain")) is not bool):
        raise ValueError("The model returned an invalid asset name")
    name = clean_name(value["name"])
    mismatch = not tag_matches_language(name, options.language)
    numbers_changed = options.preserve_numbers and not set(re.findall(r"\d+", before)).issubset(re.findall(r"\d+", name))
    uncertain = value["uncertain"] or mismatch or numbers_changed
    return NameProposal(asset_id, before, name, selected=not uncertain and name != before,
                        uncertain=value["uncertain"], language_mismatch=mismatch, number_mismatch=numbers_changed)


def update_review_flags(proposal: NameProposal, options: NamingOptions) -> None:
    proposal.language_mismatch = not tag_matches_language(proposal.name, options.language)
    proposal.number_mismatch = options.preserve_numbers and not set(re.findall(r"\d+", proposal.before)).issubset(re.findall(r"\d+", proposal.name))


def choose_names(snapshot: AssetLibrarySnapshot, proposals: tuple[NameProposal, ...], *,
                 automatic: bool, only_ids: frozenset[str] | None = None) -> dict[str, str]:
    """Choose the whole result set, preserving prior choices when adding a retry."""
    targets = {p.asset_id for p in proposals} if only_ids is None else only_ids
    candidates = tuple(replace(p, selected=p.name.strip() != p.before and
        (not automatic or not p.needs_confirmation)) if p.asset_id in targets else replace(p) for p in proposals)
    # Deselected proposals retain their original names; resolve those dependencies too.
    reasons: dict[str, str] = {}
    while True:
        conflicts = name_conflicts(snapshot, candidates)
        rejected = [p for p in candidates if p.asset_id in targets and p.selected and p.asset_id in conflicts]
        if not rejected:
            break
        for p in rejected:
            reasons[p.asset_id] = conflicts[p.asset_id]
            p.selected = False
    choices = {p.asset_id: p.selected for p in candidates}
    for p in proposals:
        if p.asset_id in targets:
            p.selected = choices[p.asset_id]
    return reasons


def name_conflicts(snapshot: AssetLibrarySnapshot, proposals: tuple[NameProposal, ...]) -> dict[str, str]:
    selected = {p.asset_id for p in proposals if p.selected}
    used = {asset.display_name.casefold() for key, asset in snapshot.assets.items()
            if key not in selected and not asset.hidden}
    errors: dict[str, str] = {}
    owners: dict[str, str] = {}
    for proposal in proposals:
        if not proposal.selected:
            continue
        asset = snapshot.assets.get(proposal.asset_id)
        if (asset is None or asset.hidden or asset.display_name != proposal.before or
                asset.name_revision != proposal.name_revision or asset_identity(asset) != proposal.identity):
            errors[proposal.asset_id] = "The asset changed; review names again"
            continue
        try:
            folded = clean_name(proposal.name).casefold()
        except ValueError as exc:
            errors[proposal.asset_id] = str(exc)
            continue
        if folded in used or folded in owners:
            errors[proposal.asset_id] = "This asset name is already used"
            if folded in owners:
                errors[owners[folded]] = "This asset name is already used"
        owners[folded] = proposal.asset_id
    return errors


def suggest_unique_names(snapshot: AssetLibrarySnapshot, proposals: tuple[NameProposal, ...], *,
                         only_ids: frozenset[str] | None = None) -> None:
    """Resolve suggestions visibly, never change the approved name at write time."""
    targets = {p.asset_id for p in proposals if p.selected}
    used = {a.display_name.casefold() for key, a in snapshot.assets.items() if key not in targets and not a.hidden}
    used.update(p.name.casefold() for p in proposals if only_ids is not None and p.asset_id not in only_ids)
    for proposal in proposals:
        if only_ids is not None and proposal.asset_id not in only_ids:
            continue
        if proposal.name == proposal.before:
            continue
        base = clean_name(proposal.name)
        name, suffix = base, 2
        while name.casefold() in used:
            name = f"{base[:110]} ({suffix})"
            suffix += 1
        proposal.name = name
        used.add(name.casefold())


def apply_names(store: AssetLibraryStore, proposals: tuple[NameProposal, ...]) -> str:
    def mutate(snapshot: AssetLibrarySnapshot) -> str:
        if name_conflicts(snapshot, proposals):
            raise ValueError("Resolve name conflicts before applying")
        entries = []
        for proposal in proposals:
            if not proposal.selected or clean_name(proposal.name) == proposal.before:
                continue
            asset = snapshot.assets[proposal.asset_id]
            after = clean_name(proposal.name)
            entries.append(dict(asset_id=asset.id, before=asset.display_name, after=after,
                                revision=asset.name_revision + 1, undone=False))
            asset.display_name, asset.updated_at = after, time.time()
        if not entries:
            raise ValueError("No name changes selected")
        batch = dict(id=uuid4().hex, created_at=time.time(), entries=entries)
        snapshot.rename_batches.append(batch)
        return str(batch["id"])
    return store.transaction(mutate)[1]


def undo_names(store: AssetLibraryStore, batch_id: str) -> tuple[str, ...]:
    def mutate(snapshot: AssetLibrarySnapshot) -> tuple[str, ...]:
        batch = next((b for b in snapshot.rename_batches if b["id"] == batch_id), None)
        if batch is None:
            raise ValueError("This naming batch is no longer available")
        pending = [entry for entry in batch["entries"] if not entry["undone"]]
        eligible = {entry["asset_id"] for entry in pending
                    if (asset := snapshot.assets.get(entry["asset_id"])) is not None and not asset.hidden
                    and asset.display_name == entry["after"] and asset.name_revision == entry["revision"]}
        # A skipped member keeps its current name; propagate conflicts until stable.
        while True:
            used = {a.display_name.casefold() for key, a in snapshot.assets.items() if key not in eligible and not a.hidden}
            next_ids = {e["asset_id"] for e in pending if e["asset_id"] in eligible and e["before"].casefold() not in used}
            if next_ids == eligible:
                break
            eligible = next_ids
        skipped = []
        for entry in pending:
            if entry["asset_id"] not in eligible:
                skipped.append(entry["asset_id"])
                continue
            asset = snapshot.assets[entry["asset_id"]]
            asset.display_name, asset.updated_at = entry["before"], time.time()
            entry["undone"] = True
        return tuple(skipped)
    return store.transaction(mutate)[1]
