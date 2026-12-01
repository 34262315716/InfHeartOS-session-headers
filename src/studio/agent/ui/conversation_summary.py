"""Pure, cached presentation of execution steps; never infer usable files from prose."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache


# State words are those of studio/task_status.py, kept literal: this module loads on its own.
_GENERATION_TOOLS = frozenset({"generate_image", "generate_video", "generate_model", "get_generation_task"})
_PHASE_LABELS = {
    "submitted": "Request submitted", "generating": "Generating",
    "downloading": "Preparing assets", "completed": "Generation completed",
    "available": "Assets ready", "failed": "Failed", "cancelled": "Canceled",
    "running": "Working", "pending": "Queued", "success": "Done", "unknown": "Unknown",
}


@lru_cache(maxsize=256)
def _object(text):
    if not isinstance(text, str) or not text or len(text) > 1_000_000:
        return {}
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _asset_phase(assets):
    phases = {str(item.get("status") or "") for item in assets if isinstance(item, dict)}
    for phase in ("failed", "cancelled", "downloading", "generating", "submitted", "unknown", "available"):
        if phase in phases:
            return phase
    return ""


def tool_phase(block):
    """Tool transport success is distinct from generation and local asset readiness."""
    if block.status in {"error", "failed"}:
        return "failed"
    if block.status == "cancelled":
        return "cancelled"
    assets = getattr(block, "output_assets", ()) or ()
    asset_phase = _asset_phase(assets)
    if asset_phase:
        return asset_phase
    if block.status != "success" or block.tool_name not in _GENERATION_TOOLS:
        return block.status
    payload = _object(block.result)
    status = str(payload.get("status") or "").lower()
    return {
        "pending": "submitted", "queued": "submitted", "submitted": "submitted",
        "running": "generating", "generating": "generating", "processing": "generating",
        "downloading": "downloading", "success": "completed", "completed": "completed",
        "failed": "failed", "error": "failed", "cancelled": "cancelled",
    }.get(status, "submitted" if block.tool_name.startswith("generate_") else "success")


def tool_phase_label(block):
    phase = tool_phase(block)
    return _PHASE_LABELS.get(phase, phase)


def polling_identity(block):
    if getattr(block, "tool_name", "") != "get_generation_task":
        return ""
    payload = _object(block.arguments)
    task_id = payload.get("task_id")
    return task_id.strip() if isinstance(task_id, str) else ""


@dataclass(frozen=True)
class ExecutionStep:
    blocks: tuple

    @property
    def latest(self):
        # The observer updates the first owner in place. Its current local
        # facts are newer than later status-only polling text in this group.
        return next((block for block in self.blocks if _asset_phase(getattr(block, "output_assets", ()))), self.blocks[-1])


def execution_steps(blocks):
    """Collapse only identified task queries; terminal errors remain visible.

    An error can be emitted after a successful tool batch (for example when a
    thinking request is rejected by the provider). Keeping it as a step lets the
    header report failure without pretending that the preceding tools failed.
    """
    rows, polls = [], {}
    for block in blocks:
        if getattr(block, "kind", "") not in {"reasoning", "tool_call", "error"}:
            continue
        task_id = polling_identity(block)
        if task_id and tool_phase(block) not in {"failed", "cancelled"}:
            index = polls.get(task_id)
            if index is not None:
                rows[index].append(block)
                continue
            polls[task_id] = len(rows)
        rows.append([block])
    return tuple(ExecutionStep(tuple(row)) for row in rows)


def execution_status(steps: tuple[ExecutionStep, ...], *, terminal_error: str = "", paused: bool = False,
                     retry: str = "") -> str:
    """One status for a message's steps. ``paused`` means the run stopped at a checkpoint
    without finishing, so finished steps must not read as a finished task. ``retry`` is
    "backoff" or "paused" while the message's round waits to send its request again."""
    tools = [step.latest for step in steps if getattr(step.latest, "kind", "") == "tool_call"]
    errors = [step.latest for step in steps if step.latest.kind == "error"
              and (step.latest.message.strip() or step.latest.message_id)]
    states = {}
    for block in tools:
        task_id = polling_identity(block)
        if block.tool_name in _GENERATION_TOOLS and not task_id:
            task_id = str(_object(block.result).get("task_id") or "")
            if not task_id:
                task_id = next((str(item.get("task_id") or "") for item in getattr(block, "output_assets", ())
                                if isinstance(item, dict) and item.get("task_id")), "")
        identity = ("task", task_id) if task_id else ("call", block.uid)
        phase = tool_phase(block)
        # Later status-only polls cannot downgrade already materialized assets.
        if states.get(identity) == "available" and phase == "completed":
            continue
        states[identity] = phase
    # Textual call results are historical snapshots. Structured outcomes are
    # the live task state, including downloads/completions arriving after the
    # agent stopped polling. Apply them after all snapshot fallbacks by task ID.
    authoritative = {}
    for step in steps:
        for block in step.blocks:
            for asset in getattr(block, "output_assets", ()) or ():
                if not isinstance(asset, dict) or not asset.get("task_id"):
                    continue
                authoritative.setdefault(str(asset["task_id"]), []).append(asset)
    for task_id, assets in authoritative.items():
        phase = _asset_phase(assets)
        if phase:
            states[("task", task_id)] = phase
    phases = tuple(states.values())
    if terminal_error.strip() or errors or "failed" in phases:
        return "Failed"
    if retry:
        return "Service busy" if retry == "paused" else "Retrying"
    if any(getattr(block, "running", False) for step in steps for block in step.blocks):
        return "Thinking…"
    for phase in ("running", "pending", "downloading", "generating", "submitted", "unknown", "cancelled"):
        if phase in phases:
            return _PHASE_LABELS[phase]
    if paused:
        return "Paused"
    if "available" in phases:
        return "Assets ready"
    if "completed" in phases:
        return "Generation completed"
    return "Canceled" if "cancelled" in phases else "Done"


def header_columns(pmin, pmax, status_width, *, leading=36.0, padding=10.0, gap=12.0):
    """Reserve a status column and clip both columns without changing the font."""
    left, right = pmin[0] + leading, max(pmin[0] + leading, pmax[0] - padding)
    usable = max(0.0, right - left)
    status_width = min(max(0.0, status_width), usable * 0.52)
    status_left = right - status_width
    title_right = max(left, status_left - (gap if status_width else 0.0))
    return ((left, pmin[1]), (title_right, pmax[1])), ((status_left, pmin[1]), (right, pmax[1]))


def unique_assets(blocks):
    """Stable local identity/path deduplication, without filesystem IO on the draw path."""
    result, identities, paths = [], set(), set()
    for block in blocks:
        path = str(getattr(block, "path", "") or "")
        identity = str(getattr(block, "attachment_id", "") or "")
        normalized = path.replace("\\", "/").casefold()
        if not path or (identity and identity in identities) or normalized in paths:
            continue
        if identity:
            identities.add(identity)
        paths.add(normalized)
        result.append(block)
    return tuple(result)
