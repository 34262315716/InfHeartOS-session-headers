"""Object-bound texture versions are a view of the existing DCC task history."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..core.retexture_request import MaterialTarget, RETEXTURE_ACTION, TextureGuidance

if TYPE_CHECKING:
    from ..account.session_scope import SessionScope
    from ..clients.history.history import StudioHistoryItem


@dataclass(frozen=True)
class MaterialVersion:
    task_id: str
    number: int
    description: str
    status: str
    cover: str


def object_texture_tasks(items: list[StudioHistoryItem], scope: SessionScope,
                         target: MaterialTarget) -> list[StudioHistoryItem]:
    matching = []
    for item in items:
        if item.scope != scope or item.spec.action != RETEXTURE_ACTION:
            continue
        saved = item.spec.params.get("material_target")
        if isinstance(saved, dict) and (saved.get("document_id"), saved.get("scene_id"), saved.get("object_id")) == (
                target.document_id, target.scene_id, target.object_id):
            matching.append(item)
    matching.sort(key=lambda item: (item.created_at, item.index, item.task_id))
    return matching


def object_versions(items: list[StudioHistoryItem], scope: SessionScope,
                    target: MaterialTarget) -> tuple[MaterialVersion, ...]:
    versions = []
    number = 0
    for item in object_texture_tasks(items, scope, target):
        reserved = item.spec.params.get("material_version_number")
        number = max(number + 1, reserved if type(reserved) is int else 0)
        guidance = TextureGuidance.from_params(item.spec.params)
        description = guidance.prompt or next((reference.label for reference in guidance.references), "")
        versions.append(MaterialVersion(item.task_id, number, description, item.status, item.material_cover()))
    return tuple(versions)
