from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from ..core.asset_list import MediaType
from ..core.common import GenerationType
from .base import PropertyType

if TYPE_CHECKING:
    from ..studio import AIStudio, StudioWrapper


class MediaToolValue(Protocol):
    def can_add(
        self,
        media_type: MediaType | str,
        count: int = 1,
        *,
        limit: int | None = None,
        type_limits: dict[str, int] | None = None,
    ) -> bool: ...


class MediaToolTarget(Protocol):
    ptype: PropertyType
    accepted_media_types: tuple[MediaType, ...]
    value: MediaToolValue
    widget_def: dict


ToolExecutor = Callable[[MediaToolTarget, "StudioWrapper", "AIStudio"], None]
TooltipBuilder = Callable[[MediaToolTarget, "StudioWrapper", "AIStudio"], list[str]]
RunningChecker = Callable[[MediaToolTarget, "StudioWrapper", "AIStudio"], bool]


@dataclass(frozen=True)
class MediaTool:
    id: str
    icon: str
    title: str
    produces_media_type: MediaType | tuple[MediaType, ...]
    execute: ToolExecutor
    tooltips: tuple[str, ...] = ()
    tooltip_builder: TooltipBuilder | None = None
    running_checker: RunningChecker | None = None
    generation_categories: tuple[GenerationType, ...] = ()
    target_types: tuple[type, ...] = ()
    target_ptypes: tuple[PropertyType, ...] = ()

    def supports(self, target: MediaToolTarget, _wrapper: "StudioWrapper", app: "AIStudio") -> bool:
        if self.target_types and not isinstance(target, self.target_types):
            return False
        if self.target_ptypes and target.ptype not in self.target_ptypes:
            return False
        if self.generation_categories:
            model_config = getattr(app.client, "model_config", None)
            if not model_config or model_config.category not in self.generation_categories:
                return False
        produced_media_types = self._produced_media_types()
        accepted = tuple(MediaType(item) for item in target.accepted_media_types)
        if accepted and not any(media_type in accepted for media_type in produced_media_types):
            return False
        return any(
            target.value.can_add(
                media_type,
                limit=target.widget_def.get("limit"),
                type_limits=target.widget_def.get("type_limits"),
            )
            for media_type in produced_media_types
        )

    def _produced_media_types(self) -> tuple[MediaType, ...]:
        if isinstance(self.produces_media_type, tuple):
            return tuple(MediaType(item) for item in self.produces_media_type)
        return (MediaType(self.produces_media_type),)

    def build_tooltips(self, target: MediaToolTarget, wrapper: "StudioWrapper", app: "AIStudio") -> list[str]:
        if self.tooltip_builder:
            return self.tooltip_builder(target, wrapper, app)
        return list(self.tooltips)

    def is_running(self, target: MediaToolTarget, wrapper: "StudioWrapper", app: "AIStudio") -> bool:
        if not self.running_checker:
            return False
        return self.running_checker(target, wrapper, app)


class MediaToolRegistry:
    _tools: dict[str, MediaTool] = {}

    @classmethod
    def register(cls, tool: MediaTool) -> MediaTool:
        cls._tools[tool.id] = tool
        return tool

    @classmethod
    def tools_for(cls, target: MediaToolTarget, wrapper: "StudioWrapper", app: "AIStudio") -> list[MediaTool]:
        return [tool for tool in cls._tools.values() if tool.supports(target, wrapper, app)]
