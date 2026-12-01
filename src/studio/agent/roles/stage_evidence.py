"""Observed stage evidence from typed tool outcomes, never model-authored paths."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..transcript import ToolCallBlock

if TYPE_CHECKING:
    from ..sessions import Session
    from .models import StageRequirement


_TEXT_OUTPUTS = frozenset({"text", "plan", "report", "brief", "acceptance-checks", "acceptance-decision",
                           "product-shot-brief", "scene-plan", "asset-catalog"})
_ASSET_OUTPUTS = {"image": {"image"}, "video": {"video"}, "audio": {"audio"}, "model": {"model"},
                  "file": {"image", "video", "audio", "model", "text", "file"},
                  "generated-assets": {"image", "video", "audio", "model"}, "character-model": {"model"},
                  "reference-board": {"image"}, "scene-reference": {"image"}, "element-images": {"image"},
                  "render-preview": {"image"}, "product-render": {"image"}}


def stage_artifacts(session: Session, stage: StageRequirement) -> tuple[str, ...]:
    """Return registered local assets, or an explicitly textual stage record.

    A completed assistant turn alone does not prove a model/scene was created.
    Text-only output contracts may use their auditable conversation as evidence.
    """
    artifacts: list[str] = []
    observed_types: set[str] = set()
    with session.transcript.lock:
        for message in session.transcript.messages:
            if message.role != "assistant":
                continue
            for block in message.blocks:
                if not isinstance(block, ToolCallBlock) or block.status != "success":
                    continue
                for asset in block.output_assets:
                    record = session.attachments.get(str(asset.get("attachment_id", "")))
                    if (asset.get("status") == "available" and record is not None
                            and str(record.path) == str(asset.get("path", "")) and Path(record.path).is_file()):
                        identifier = "attachment:" + session.id + ":" + record.id
                        if identifier not in artifacts:
                            artifacts.append(identifier)
                        observed_types.add(str(asset.get("type", "")))
        contract = set(stage.output_types)
        physical = contract - _TEXT_OUTPUTS
        if (artifacts and physical and all(observed_types & _ASSET_OUTPUTS.get(kind, set()) for kind in physical)
                and (not contract & _TEXT_OUTPUTS or session.final_result.strip())):
            return tuple(artifacts)
        if stage.output_types and set(stage.output_types).issubset(_TEXT_OUTPUTS) and session.final_result.strip():
            return ("session:" + session.id + ":stage:" + stage.id,)
    return ()


__all__ = ["stage_artifacts"]
