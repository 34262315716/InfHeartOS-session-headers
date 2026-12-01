from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from ..core.asset_list import MediaType
from .models import AssetLibrarySnapshot, ManagedAsset
from .file_locations import asset_path, external_status


@dataclass(frozen=True)
class AssetTarget:
    accepted_media_types: tuple[MediaType, ...]
    limit: int | None = None
    type_limits: dict[str, int] = field(default_factory=dict)
    current_total: int = 0
    current_type_counts: dict[str, int] = field(default_factory=dict)
    existing_asset_ids: frozenset[str] = frozenset()
    supported_roles: frozenset[str] | None = None
    supports_weight: bool = False


@dataclass(frozen=True)
class ResolutionIssue:
    code: str
    message: str
    severity: str = "error"
    member_index: int = -1


@dataclass(frozen=True)
class ResolvedAsset:
    asset: ManagedAsset
    path: str
    role: str = ""
    weight: float | None = None


@dataclass
class AssetResolution:
    source_kind: str
    source_id: str
    display_name: str
    members: list[ResolvedAsset] = field(default_factory=list)
    issues: list[ResolutionIssue] = field(default_factory=list)

    @property
    def requires_confirmation(self) -> bool:
        return any(issue.severity == "confirm" for issue in self.issues)

    @property
    def can_apply(self) -> bool:
        return bool(self.members) and not self.issues


class AssetResolver:
    def __init__(self, asset_root: Path | str):
        self.asset_root = Path(asset_root).resolve(strict=False)

    def _absolute_path(self, asset: ManagedAsset) -> Path:
        try:
            return asset_path(self.asset_root, asset)
        except ValueError:
            return Path()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    def resolve(
        self,
        snapshot: AssetLibrarySnapshot,
        source_kind: str,
        source_id: str,
        target: AssetTarget,
        *,
        ignore_unsupported_settings: bool = False,
    ) -> AssetResolution:
        if source_kind == "asset":
            source = snapshot.assets.get(source_id)
            # Visibility belongs to library pickers. Existing bindings keep
            # resolving their managed asset after it is removed from browsing.
            if source is None:
                return AssetResolution(source_kind, source_id, "", issues=[ResolutionIssue("missing_asset", "Asset is unavailable")])
            display_name = source.display_name
            raw_members = [(source, "", None)]
        else:
            return AssetResolution(source_kind, source_id, "", issues=[ResolutionIssue("invalid_source_kind", "Unknown asset source")])

        result = AssetResolution(source_kind, source_id, display_name)
        accepted = {MediaType(item) for item in target.accepted_media_types}
        pending_type_counts: dict[str, int] = {}
        for key, value in target.current_type_counts.items():
            try:
                normalized_key = MediaType(key).value
            except ValueError:
                normalized_key = str(key)
            pending_type_counts[normalized_key] = int(value)
        total = target.current_total
        present_asset_ids = set(target.existing_asset_ids)
        for index, (asset, role, weight) in enumerate(raw_members):
            if asset is None:
                result.issues.append(ResolutionIssue("missing_asset", "Asset is unavailable", member_index=index))
                continue
            if asset.media_type not in accepted:
                result.issues.append(ResolutionIssue("media_type_not_accepted", f"{asset.media_type.value} is not accepted", member_index=index))
                continue
            already_present = asset.id in present_asset_ids
            if not already_present and target.limit is not None and total + 1 > int(target.limit):
                result.issues.append(ResolutionIssue("asset_limit_exceeded", "Asset count limit would be exceeded", member_index=index))
                continue
            type_key = asset.media_type.value
            current_type = pending_type_counts.get(type_key, 0)
            type_limit = target.type_limits.get(type_key)
            if not already_present and type_limit is not None and current_type + 1 > int(type_limit):
                result.issues.append(ResolutionIssue("asset_type_limit_exceeded", f"{type_key} limit would be exceeded", member_index=index))
                continue
            path = self._absolute_path(asset)
            if asset.storage_mode == "external":
                status = external_status(asset)
                if status != "available":
                    message = {"missing": "External file is missing", "offline": "External drive is offline",
                               "changed": "External file changed; refresh its reference"}[status]
                    result.issues.append(ResolutionIssue("external_file_" + status, message, member_index=index))
                    continue
            if not path.is_file():
                result.issues.append(ResolutionIssue("managed_file_missing", "Managed asset file is missing", member_index=index))
                continue
            try:
                actual_size = path.stat().st_size
            except OSError:
                result.issues.append(ResolutionIssue("managed_file_missing", "Managed asset file is missing", member_index=index))
                continue
            if int(asset.size) != actual_size:
                result.issues.append(ResolutionIssue("managed_file_size_mismatch", "Managed asset file size does not match its manifest", member_index=index))
                continue
            try:
                actual_sha256 = self._sha256(path) if asset.storage_mode == "managed" else ""
            except OSError:
                result.issues.append(ResolutionIssue("managed_file_missing", "Managed asset file is missing", member_index=index))
                continue
            if actual_sha256.casefold() != str(asset.sha256).casefold():
                result.issues.append(ResolutionIssue("managed_file_hash_mismatch", "Managed asset file hash does not match its manifest", member_index=index))
                continue

            resolved_role = role
            resolved_weight = weight
            if role and target.supported_roles is not None and role not in target.supported_roles:
                if ignore_unsupported_settings:
                    resolved_role = ""
                else:
                    result.issues.append(ResolutionIssue("role_not_supported", f"Role '{role}' is not supported", "confirm", index))
            if weight is not None and not target.supports_weight:
                if ignore_unsupported_settings:
                    resolved_weight = None
                else:
                    result.issues.append(ResolutionIssue("weight_not_supported", "Weight is not supported", "confirm", index))
            result.members.append(ResolvedAsset(asset, str(path), resolved_role, resolved_weight))
            if not already_present:
                present_asset_ids.add(asset.id)
                total += 1
                pending_type_counts[type_key] = current_type + 1
        return result
