"""历史结果拖拽到参考区的纯逻辑核心(payload/兼容矩阵/吸附数学/状态机)。

本模块不依赖 imgui/bpy, 只用标准库, 供 `drag_snap.py` 的绘制层与纯 Python
回归测试共用。所有动画均为每帧插值(阻尼弹簧), 不创建任何 timer。
"""
from __future__ import annotations

import json
import math

from dataclasses import dataclass, field

Vec2 = tuple[float, float]

# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------

HISTORY_RESULT_PAYLOAD_TYPE = "HISTORY_RESULT_PAYLOAD"
_PAYLOAD_SCHEMA = "HISTORY_RESULT"

MEDIA_KIND_IMAGE = "image"
MEDIA_KIND_VIDEO = "video"
MEDIA_KIND_AUDIO = "audio"
MEDIA_KIND_MODEL = "model"

#: 可以从历史卡片拖出的结果类型(text/unknown 不可拖)。
DRAGGABLE_MEDIA_KINDS = frozenset(
    {MEDIA_KIND_IMAGE, MEDIA_KIND_VIDEO, MEDIA_KIND_AUDIO, MEDIA_KIND_MODEL}
)
#: 可以成为参考资产的类型(3D 模型结果永远不能作参考)。
REFERENCE_MEDIA_KINDS = frozenset(
    {MEDIA_KIND_IMAGE, MEDIA_KIND_VIDEO, MEDIA_KIND_AUDIO}
)


def payload_media_kind(generation_type: object) -> str | None:
    """把历史项的 generation_type 值映射为可拖拽的 media kind。"""
    value = str(getattr(generation_type, "value", generation_type) or "").lower()
    return value if value in DRAGGABLE_MEDIA_KINDS else None


@dataclass(frozen=True)
class HistoryDragPayload:
    """跨窗口拖拽的最小载荷(同时写入 ImGui payload 通道)。"""

    media_kind: str
    path: str
    label: str = ""
    item_index: int = -1

    def to_bytes(self) -> bytes:
        return json.dumps(
            {
                "type": _PAYLOAD_SCHEMA,
                "media": self.media_kind,
                "path": self.path,
                "label": self.label,
                "index": self.item_index,
            }
        ).encode("utf-8")

    @staticmethod
    def from_bytes(data: bytes | bytearray | None) -> "HistoryDragPayload | None":
        if not data:
            return None
        try:
            raw = json.loads(bytes(data).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(raw, dict) or raw.get("type") != _PAYLOAD_SCHEMA:
            return None
        media = str(raw.get("media", ""))
        path = raw.get("path")
        if media not in DRAGGABLE_MEDIA_KINDS or not isinstance(path, str) or not path:
            return None
        try:
            index = int(raw.get("index", -1))
        except (TypeError, ValueError):
            index = -1
        return HistoryDragPayload(
            media_kind=media,
            path=path,
            label=str(raw.get("label", "")),
            item_index=index,
        )


# ---------------------------------------------------------------------------
# 兼容矩阵
# ---------------------------------------------------------------------------

DROP_OK = "ok"
DROP_TYPE_MISMATCH = "type_mismatch"
DROP_LIST_FULL = "list_full"
DROP_FILE_MISSING = "file_missing"


def evaluate_drop(
    accepted_kinds: tuple[str, ...] | frozenset[str] | list[str],
    media_kind: str,
    can_add: bool,
) -> str:
    """类型→目标兼容判定: 先看类型是否可作参考且被 widget 接受, 再看限额。"""
    kind = str(media_kind)
    accepted = {str(getattr(item, "value", item)) for item in accepted_kinds}
    if kind not in REFERENCE_MEDIA_KINDS or kind not in accepted:
        return DROP_TYPE_MISMATCH
    if not can_add:
        return DROP_LIST_FULL
    return DROP_OK


# ---------------------------------------------------------------------------
# 网格几何(与 AssetListDescriptorBase._display_asset_grid 的排布公式一致)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridGeometry:
    """参考格子网格的每帧几何快照(屏幕坐标)。"""

    grid_min: Vec2
    cols: int
    cell_size: float
    column_gap: float
    row_gap: float
    asset_count: int
    has_add_cell: bool

    def cell_rect(self, item_index: int) -> tuple[Vec2, Vec2]:
        cols = max(1, int(self.cols))
        row = item_index // cols
        col = item_index % cols
        x0 = self.grid_min[0] + col * (self.cell_size + self.column_gap)
        y0 = self.grid_min[1] + row * (self.cell_size + self.row_gap)
        return (x0, y0), (x0 + self.cell_size, y0 + self.cell_size)

    def add_cell_rect(self) -> tuple[Vec2, Vec2] | None:
        if not self.has_add_cell:
            return None
        return self.cell_rect(max(0, int(self.asset_count)))


def rect_center(rect_min: Vec2, rect_max: Vec2) -> Vec2:
    return ((rect_min[0] + rect_max[0]) * 0.5, (rect_min[1] + rect_max[1]) * 0.5)


def rect_contains(rect_min: Vec2, rect_max: Vec2, point: Vec2) -> bool:
    return (
        rect_min[0] <= point[0] <= rect_max[0]
        and rect_min[1] <= point[1] <= rect_max[1]
    )


def intersect_rects(
    a_min: Vec2,
    a_max: Vec2,
    b_min: Vec2,
    b_max: Vec2,
) -> tuple[Vec2, Vec2] | None:
    x0 = max(a_min[0], b_min[0])
    y0 = max(a_min[1], b_min[1])
    x1 = min(a_max[0], b_max[0])
    y1 = min(a_max[1], b_max[1])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0), (x1, y1)


# ---------------------------------------------------------------------------
# 吸附
# ---------------------------------------------------------------------------

SNAP_RADIUS_MIN = 90.0
SNAP_RADIUS_CELL_FACTOR = 1.35
#: 迟滞: 已吸附后需要离开 进入半径 * 该系数 才解除, 避免边界抖动。
SNAP_RELEASE_FACTOR = 1.3


def snap_radius_for_cell(cell_size: float) -> float:
    return max(SNAP_RADIUS_MIN, float(cell_size) * SNAP_RADIUS_CELL_FACTOR)


@dataclass(frozen=True)
class DropZone:
    """一个参考格子区在当前帧的可放置状态。"""

    key: str
    rect_min: Vec2
    rect_max: Vec2
    verdict: str
    snap_center: Vec2 | None = None
    snap_radius: float = SNAP_RADIUS_MIN


def resolve_snap_key(
    zones: list[DropZone] | tuple[DropZone, ...],
    mouse: Vec2,
    current_key: str | None,
) -> str | None:
    """在可放置(verdict=ok)的目标里找鼠标吸附对象, 带迟滞半径。"""
    best_key: str | None = None
    best_distance = math.inf
    for zone in zones:
        if zone.verdict != DROP_OK or zone.snap_center is None:
            continue
        distance = math.hypot(
            mouse[0] - zone.snap_center[0],
            mouse[1] - zone.snap_center[1],
        )
        radius = zone.snap_radius
        if zone.key == current_key:
            radius *= SNAP_RELEASE_FACTOR
        if distance <= radius and distance < best_distance:
            best_distance = distance
            best_key = zone.key
    return best_key


def hovered_zone(
    zones: list[DropZone] | tuple[DropZone, ...],
    mouse: Vec2,
) -> DropZone | None:
    for zone in zones:
        if rect_contains(zone.rect_min, zone.rect_max, mouse):
            return zone
    return None


# ---------------------------------------------------------------------------
# 阻尼弹簧(半隐式欧拉, 每帧插值, 无 timer)
# ---------------------------------------------------------------------------

#: 位置弹簧: 自由跟随(快)与吸附飞行(慢而顺滑), 都是临界阻尼(不越过目标)。
FOLLOW_OMEGA = 26.0
SNAP_OMEGA = 13.0
POSITION_ZETA = 1.0
#: 缩放弹簧: 欠阻尼产生"略微放大再回弹"。
SCALE_OMEGA = 16.0
SCALE_ZETA = 0.55
SCALE_FREE = 1.0
SCALE_SNAPPED = 1.07
SCALE_LIFT = 0.8
#: dt 上限(低帧率保护), 更大的间隔按 _SPRING_SUBSTEP 拆分子步积分。
MAX_SPRING_DT = 0.05
#: 半隐式欧拉的稳定子步: 阻尼项要求 2*zeta*omega*h < 2, h=1/120 支持 omega<120。
_SPRING_SUBSTEP = 1.0 / 120.0


def spring_step(
    value: float,
    velocity: float,
    target: float,
    omega: float,
    zeta: float,
    dt: float,
) -> tuple[float, float]:
    dt = max(0.0, float(dt))
    steps = max(1, math.ceil(dt / _SPRING_SUBSTEP))
    h = dt / steps
    for _ in range(steps):
        accel = omega * omega * (target - value) - 2.0 * zeta * omega * velocity
        velocity += accel * h
        value += velocity * h
    return value, velocity


def spring_step_vec2(
    value: Vec2,
    velocity: Vec2,
    target: Vec2,
    omega: float,
    zeta: float,
    dt: float,
) -> tuple[Vec2, Vec2]:
    x, vx = spring_step(value[0], velocity[0], target[0], omega, zeta, dt)
    y, vy = spring_step(value[1], velocity[1], target[1], omega, zeta, dt)
    return (x, y), (vx, vy)


# ---------------------------------------------------------------------------
# 拖拽状态机
# ---------------------------------------------------------------------------

PHASE_IDLE = "idle"
PHASE_DRAGGING = "dragging"
#: ESC 取消后鼠标仍按住: 吞掉本次手势直到松开, 不允许原手势复活。
PHASE_SUPPRESSED = "suppressed"

ACTION_NONE = "none"
ACTION_DROP = "drop"
ACTION_CANCEL = "cancel"


@dataclass(frozen=True)
class FrameInput:
    """一帧的输入快照(由绘制层从 imgui io 采集, 便于纯逻辑测试)。"""

    dt: float
    mouse: Vec2
    mouse_down: bool
    mouse_released: bool
    escape_pressed: bool
    source_active: bool


@dataclass(frozen=True)
class DropResolution:
    action: str
    zone: DropZone | None = None
    verdict: str = ""


@dataclass
class DragCore:
    """预览位置/缩放与吸附状态的每帧积分器 + 放下/取消判定。"""

    phase: str = PHASE_IDLE
    payload: HistoryDragPayload | None = None
    pos: Vec2 = (0.0, 0.0)
    velocity: Vec2 = (0.0, 0.0)
    scale: float = SCALE_FREE
    scale_velocity: float = 0.0
    snap_key: str | None = None
    hover_key: str | None = None
    hover_verdict: str | None = None
    zones: list[DropZone] = field(default_factory=list)

    # -- lifecycle --

    def begin(self, payload: HistoryDragPayload, start_pos: Vec2) -> bool:
        """由拖拽源每帧调用; 仅在 idle 时真正开始, 其余情况幂等。"""
        if self.phase != PHASE_IDLE:
            return False
        self.phase = PHASE_DRAGGING
        self.payload = payload
        self.pos = (float(start_pos[0]), float(start_pos[1]))
        self.velocity = (0.0, 0.0)
        self.scale = SCALE_LIFT
        self.scale_velocity = 0.0
        self.snap_key = None
        self.hover_key = None
        self.hover_verdict = None
        self.zones = []
        return True

    def register_zone(self, zone: DropZone) -> None:
        self.zones.append(zone)

    def reset(self) -> None:
        self.phase = PHASE_IDLE
        self.payload = None
        self.snap_key = None
        self.hover_key = None
        self.hover_verdict = None
        self.zones = []

    # -- per-frame update --

    def update(self, inp: FrameInput) -> DropResolution:
        zones = self.zones
        self.zones = []

        if self.phase == PHASE_IDLE:
            return DropResolution(ACTION_NONE)

        if self.phase == PHASE_SUPPRESSED:
            if inp.mouse_released or not inp.mouse_down:
                self.reset()
            return DropResolution(ACTION_NONE)

        # PHASE_DRAGGING
        if inp.escape_pressed:
            self.phase = PHASE_SUPPRESSED if inp.mouse_down else PHASE_IDLE
            if self.phase == PHASE_IDLE:
                self.reset()
            else:
                self.payload = None
                self.snap_key = None
                self.hover_key = None
                self.hover_verdict = None
            return DropResolution(ACTION_CANCEL)

        if inp.mouse_released:
            resolution = self._resolve_release(zones, inp.mouse)
            self.reset()
            return resolution

        if not inp.mouse_down or not inp.source_active:
            # 释放事件丢失(窗口失活)或 ImGui 拖拽被中止: 静默取消。
            self.reset()
            return DropResolution(ACTION_CANCEL)

        self._integrate(zones, inp)
        return DropResolution(ACTION_NONE)

    def _resolve_release(
        self,
        zones: list[DropZone],
        mouse: Vec2,
    ) -> DropResolution:
        snap_key = resolve_snap_key(zones, mouse, self.snap_key)
        if snap_key is not None:
            for zone in zones:
                if zone.key == snap_key:
                    return DropResolution(ACTION_DROP, zone, zone.verdict)
        zone = hovered_zone(zones, mouse)
        if zone is not None:
            return DropResolution(ACTION_DROP, zone, zone.verdict)
        return DropResolution(ACTION_CANCEL)

    def _integrate(self, zones: list[DropZone], inp: FrameInput) -> None:
        dt = max(1e-4, min(float(inp.dt), MAX_SPRING_DT))
        self.snap_key = resolve_snap_key(zones, inp.mouse, self.snap_key)
        zone_under_mouse = hovered_zone(zones, inp.mouse)
        self.hover_key = zone_under_mouse.key if zone_under_mouse else None
        self.hover_verdict = zone_under_mouse.verdict if zone_under_mouse else None

        target: Vec2 = inp.mouse
        omega = FOLLOW_OMEGA
        scale_target = SCALE_FREE
        if self.snap_key is not None:
            for zone in zones:
                if zone.key == self.snap_key and zone.snap_center is not None:
                    target = zone.snap_center
                    omega = SNAP_OMEGA
                    scale_target = SCALE_SNAPPED
                    break

        self.pos, self.velocity = spring_step_vec2(
            self.pos, self.velocity, target, omega, POSITION_ZETA, dt
        )
        self.scale, self.scale_velocity = spring_step(
            self.scale, self.scale_velocity, scale_target, SCALE_OMEGA, SCALE_ZETA, dt
        )

    # -- 供绘制层读取的快照 --

    def snapped_zone(self) -> str | None:
        return self.snap_key

    def is_dragging(self) -> bool:
        return self.phase == PHASE_DRAGGING


__all__ = [
    "ACTION_CANCEL",
    "ACTION_DROP",
    "ACTION_NONE",
    "DRAGGABLE_MEDIA_KINDS",
    "DROP_FILE_MISSING",
    "DROP_LIST_FULL",
    "DROP_OK",
    "DROP_TYPE_MISMATCH",
    "DragCore",
    "DropResolution",
    "DropZone",
    "FrameInput",
    "GridGeometry",
    "HISTORY_RESULT_PAYLOAD_TYPE",
    "HistoryDragPayload",
    "MEDIA_KIND_AUDIO",
    "MEDIA_KIND_IMAGE",
    "MEDIA_KIND_MODEL",
    "MEDIA_KIND_VIDEO",
    "PHASE_DRAGGING",
    "PHASE_IDLE",
    "PHASE_SUPPRESSED",
    "REFERENCE_MEDIA_KINDS",
    "SCALE_FREE",
    "SCALE_LIFT",
    "SCALE_SNAPPED",
    "SNAP_RELEASE_FACTOR",
    "evaluate_drop",
    "hovered_zone",
    "intersect_rects",
    "payload_media_kind",
    "rect_center",
    "rect_contains",
    "resolve_snap_key",
    "snap_radius_for_cell",
    "spring_step",
    "spring_step_vec2",
]
