"""Trusted local tool outcomes; never discover files by parsing model text."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .mcp import MCPToolResult
from ..core.source_locations import merge_source_locations, result_source_locations


@dataclass
class OutcomeToolResult(MCPToolResult):
    output_assets: list[dict] = field(default_factory=list)
    outcome_session_id: str = ""


def output_kind(mime_type="", path="", generation_type=""):
    mime = str(mime_type).lower()
    suffix = Path(str(path)).suffix.lower()
    for kind in ("image", "video", "model", "audio", "text"):
        if mime.startswith(kind + "/"):
            return kind
    if suffix in {".blend", ".glb", ".gltf", ".obj", ".fbx", ".stl", ".ply", ".usd", ".usdz"}:
        return "model"
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".exr", ".tif", ".tiff"}:
        return "image"
    if suffix in {".mp4", ".mov", ".webm", ".avi", ".mkv"}:
        return "video"
    if suffix in {".wav", ".mp3", ".ogg", ".flac", ".m4a"}:
        return "audio"
    category = str(getattr(generation_type, "value", generation_type)).lower().removesuffix("_generation")
    return category if category in {"image", "video", "model", "audio", "text"} else "file"


def outcome_status(status):
    return {
        "pending": "submitted", "submitted": "submitted", "preparing": "submitted",
        "running": "generating", "processing": "generating", "downloading": "downloading",
        "failed": "failed", "error": "failed", "cancelled": "cancelled",
    }.get(str(status), "unknown")


def snapshot_output_assets(session, payload):
    """Only GenerationTools may call this with a local GenerationService snapshot.

    Registration validates and hashes local files outside the UI draw path.
    Unknown/missing outputs never become usable paths, even after remote success.
    """
    task_id = str(payload.get("task_id") or "")
    sources = result_source_locations(payload.get("source_locations", ()), task_id)
    status = outcome_status(payload.get("status"))
    if payload.get("local_stage") == "downloading" and payload.get("status") not in {"failed", "cancelled"}:
        status = "downloading"
    category = output_kind(generation_type=payload.get("generation_type", ""))
    assets, attachments, seen = [], [], set()
    outputs = payload.get("outputs")
    for index, output in enumerate(outputs if isinstance(outputs, list) else ()):
        if not isinstance(output, dict):
            continue
        path = str(output.get("file_path") or "")
        mime = str(output.get("mime_type") or "")
        kind = output_kind(mime, path, payload.get("generation_type", ""))
        asset = {"path": "", "name": Path(path).name if path else "", "type": kind,
                 "attachment_id": "", "preview_path": "", "source_locations": sources,
                 "task_id": task_id, "status": status, "output_index": index}
        if session is not None and payload.get("status") == "success" and status != "downloading" and path:
            try:
                record = session.register_attachment(path, kind)
                session.set_attachment_sources(record.id, sources)
                with session.transcript.lock:
                    record = session.attachments.get(record.id, record)
                asset.update(path=str(record.path), name=str(record.name), attachment_id=record.id,
                             source_locations=merge_source_locations(record.source_locations, sources),
                             status="available", mime_type=str(record.mime_type))
                output["attachment_uri"] = record.uri
                attachments.append({"uri": record.uri, "name": record.name, "kind": kind,
                                    "mime_type": mime, "file_path": record.path})
            except (OSError, RuntimeError, ValueError):
                # A remote success with no validated local file is unknown,
                # not proof that a download is running or has completed.
                asset["status"] = "unknown"
        identity = asset["attachment_id"] or path or (task_id, index)
        if identity in seen:
            continue
        seen.add(identity)
        assets.append(asset)
    if not assets:
        assets.append({"path": "", "name": "", "type": category, "attachment_id": "",
                       "preview_path": "", "source_locations": sources, "task_id": task_id,
                       "status": status, "output_index": 0})
    preview = next((asset["path"] for asset in assets
                    if asset["type"] == "image" and asset["status"] == "available"), "")
    for asset in assets:
        if asset["status"] == "available":
            asset["preview_path"] = asset["path"] if asset["type"] == "image" else preview
    if attachments:
        payload["attachments"] = list({item["uri"]: item for item in attachments}.values())
        session.mark_updated()
    return assets


def trusted_result_assets(session, result):
    """Plain MCP text or spoofed JSON cannot nominate local output files."""
    if not isinstance(result, OutcomeToolResult) or result.outcome_session_id != session.id:
        return []
    return [dict(asset) for asset in result.output_assets]


def publish_output_assets(session, block, assets, *, blocks=None):
    """Update the first owner of each task instead of duplicating polling cards.

    Caller holds transcript.lock. Passing blocks limits ordinary calls to the
    current assistant turn; background completion uses persisted task owners.
    """
    if not assets:
        return False
    candidates = list(blocks) if blocks is not None else [
        item for message in session.transcript.messages for item in message.blocks]
    changed = False
    for task_id in dict.fromkeys(str(asset.get("task_id") or "") for asset in assets):
        updates = [dict(asset) for asset in assets if str(asset.get("task_id") or "") == task_id]
        owner = next((item for item in candidates if task_id and any(
            value.get("task_id") == task_id for value in getattr(item, "output_assets", ()))), block)
        if owner is None:
            continue
        previous = getattr(owner, "output_assets", [])
        task_previous = [value for value in previous if str(value.get("task_id") or "") == task_id]
        if (any(value.get("status") in {"available", "failed", "cancelled"} for value in task_previous)
                and all(value.get("status") not in {"available", "failed", "cancelled"} for value in updates)):
            # A slower observer may return an older in-flight snapshot after
            # a foreground poll already published the completed task.
            continue
        merged = [value for value in previous if str(value.get("task_id") or "") != task_id] + updates
        if merged != previous:
            owner.output_assets = merged
            changed = True
    return changed


def pending_outcome_tasks(session):
    """Used once on service restore, not on every UI frame."""
    with session.transcript.lock:
        return {str(asset.get("task_id")) for message in session.transcript.messages
                for block in message.blocks for asset in getattr(block, "output_assets", ())
                if asset.get("task_id") and asset.get("status") not in {"available", "failed", "cancelled"}}
