"""Pure responsive discovery layout and pointer-anchored preview transforms."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiscoveryLayout:
    preview: tuple[float, float, float, float]
    results: tuple[float, float, float, float]
    columns: int


def discovery_layout(width: float, height: float, unit: float = 1.0,
                     image_size: tuple[int, int] | None = None) -> DiscoveryLayout:
    width, height = max(1., width), max(1., height)
    gap = min(12 * unit, width * .05, height * .05)
    if width >= 740 * unit:
        result_width = min(360 * unit, width * .35)
        preview_width = max(1., width - result_width - gap)
        if image_size and image_size[0] > 0 and image_size[1] > 0:
            ideal_width = height * image_size[0] / image_size[1]
            preview_width = min(preview_width, max(width*.45, ideal_width))
            result_width = width-preview_width-gap
        return DiscoveryLayout((0., 0., preview_width, height),
                               (preview_width + gap, 0., result_width, height), 2)
    preview_height = max(1., (height - gap) * .62)
    if image_size and image_size[0] > 0 and image_size[1] > 0:
        preview_height = min(preview_height, max(height*.36, width*image_size[1]/image_size[0]))
    result_height = max(1., height - preview_height - gap)
    columns = max(1, min(4, int((width + gap) / (140 * unit + gap))))
    return DiscoveryLayout((0., 0., width, preview_height),
                           (0., preview_height + gap, width, result_height), columns)


@dataclass
class PreviewTransform:
    zoom: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0

    def reset(self) -> None:
        self.zoom, self.offset_x, self.offset_y = 1.0, 0.0, 0.0

    def bounds(self, viewport: tuple[float, float, float, float],
               image_size: tuple[int, int]) -> tuple[float, float, float, float]:
        x, y, width, height = viewport
        scale = min(width / max(1, image_size[0]), height / max(1, image_size[1])) * self.zoom
        iw, ih = image_size[0] * scale, image_size[1] * scale
        return x + (width - iw) * .5 + self.offset_x, y + (height - ih) * .5 + self.offset_y, iw, ih

    def zoom_at(self, amount: float, pointer: tuple[float, float],
                viewport: tuple[float, float, float, float], image_size: tuple[int, int]) -> None:
        before = self.bounds(viewport, image_size)
        next_zoom = min(8.0, max(1.0, self.zoom * (1.15 ** amount)))
        ratio = next_zoom / self.zoom
        self.zoom = next_zoom
        after = self.bounds(viewport, image_size)
        self.offset_x += pointer[0] - (after[0] + (pointer[0] - before[0]) * ratio)
        self.offset_y += pointer[1] - (after[1] + (pointer[1] - before[1]) * ratio)
        self.clamp(viewport, image_size)

    def clamp(self, viewport: tuple[float, float, float, float], image_size: tuple[int, int]) -> None:
        _x, _y, width, height = self.bounds(viewport, image_size)
        max_x, max_y = max(0., (width - viewport[2]) * .5), max(0., (height - viewport[3]) * .5)
        self.offset_x = min(max_x, max(-max_x, self.offset_x))
        self.offset_y = min(max_y, max(-max_y, self.offset_y))


def candidate_matches(first: dict, second: dict) -> bool:
    """Only identical semantic targets at nearly identical bounds are duplicates.

    Two answers naming the same target without any bounds are duplicates too.
    """
    first_label = first.get("semantic_label", first.get("label", "")).strip().casefold()
    second_label = second.get("semantic_label", second.get("label", "")).strip().casefold()
    if (first.get("kind") != second.get("kind") or first_label != second_label
            or (first.get("discovery_source_id") and second.get("discovery_source_id")
                and first["discovery_source_id"] != second["discovery_source_id"])):
        return False
    a, b = first.get("rect"), second.get("rect")
    if not a and not b:
        return True
    return bool(a and b and len(a) == len(b) == 4 and max(abs(x-y) for x,y in zip(a,b)) < .015)


def same_discovered_focus(first: dict, second: dict) -> bool:
    """Reuse durable targets only against the same immutable source revision."""
    if second.get("focus_state") not in {"ready", "unrecognized"}:
        return False
    fields = ("source_kind", "source_file_id", "source_scene_id", "source_object_id",
              "source_asset_id", "source_path", "source_revision", "image_id", "video_frame")
    if any(first.get(key) != second.get(key) for key in fields):
        return False
    return candidate_matches(first.get("target_candidate", {}), second.get("target_candidate", {}))
