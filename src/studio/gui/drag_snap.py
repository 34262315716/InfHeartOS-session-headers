"""历史生成结果 → 参考格子区的拖拽吸附动画(ImGui 绘制层)。

纯逻辑(payload/兼容矩阵/弹簧/状态机)在 `drag_snap_math.py`; 本模块负责:

- 历史卡片拖拽源(`history_card_drag_source`): 写入 ImGui payload 并驱动控制器;
- 参考格子区目标注册与辉光(`draw_history_drop_target_zone`): 由
  `AssetListDescriptorBase._display_asset_grid` 每帧调用;
- 每帧推进与前景预览绘制(`history_drag_overlay_tick`): 由历史面板每帧调用。

所有动画均为每帧插值绘制(阻尼弹簧 + 时间参数曲线), 不创建 Python timer,
不在绘制路径写 RNA。ESC/窗口失活/释放事件丢失都会干净取消拖拽。
"""
from __future__ import annotations

import math

from pathlib import Path
from typing import Any

from slimgui import imgui

from .app.animation import Easing
from .app.themes import get_theme
from .drag_snap_math import (
    ACTION_CANCEL,
    ACTION_DROP,
    DROP_FILE_MISSING,
    DROP_LIST_FULL,
    DROP_OK,
    DROP_TYPE_MISMATCH,
    DragCore,
    DropResolution,
    DropZone,
    FrameInput,
    GridGeometry,
    HISTORY_RESULT_PAYLOAD_TYPE,
    HistoryDragPayload,
    MEDIA_KIND_MODEL,
    evaluate_drop,
    intersect_rects,
    payload_media_kind,
    rect_center,
    rect_contains,
    snap_radius_for_cell,
)
from .texture import TexturePool
from ...i18n import STUDIO_TCTX, _T
from ...logger import logger

_CONTROLLER_ATTR = "_history_drag_snap_controller"

# 预览缩略图: 长边基准尺寸与圆角。
_PREVIEW_LONG_EDGE = 92.0
_PREVIEW_ROUNDING = 10.0
# 动画时长(秒)。
_FLY_DURATION = 0.22
_LANDING_DURATION = 0.62
_REJECT_DURATION = 0.5
_CANCEL_DURATION = 0.18
# 落位光环允许溢出格子区窗口的余量(前景绘制的裁剪扩边)。
_LANDING_CLIP_PAD = 24.0
# 目标区呼吸辉光角速度(rad/s, 约 0.5Hz)。
_ZONE_BREATH_SPEED = 3.0


def _t(msg: str, ctxt: str = STUDIO_TCTX) -> str:
    """Translate drag/drop feedback through the shared, None-safe helper."""
    return _T(msg, ctxt)


# ---------------------------------------------------------------------------
# descriptor 鸭子类型适配(不 import descriptors 包, 避免 gui→descriptors 回环)
# ---------------------------------------------------------------------------


def _zone_key(descriptor: Any) -> str:
    return f"{getattr(descriptor, 'title', '')}:{getattr(descriptor, 'widget_name', '')}"


def _descriptor_ptype(descriptor: Any) -> str:
    return str(getattr(getattr(descriptor, "ptype", None), "value", "") or "")


def _accepted_media_kinds(descriptor: Any) -> tuple[str, ...]:
    raw = getattr(descriptor, "accepted_media_types", ()) or ()
    return tuple(str(getattr(item, "value", item)) for item in raw)


def _descriptor_can_add(descriptor: Any, media_kind: str) -> bool:
    if _descriptor_ptype(descriptor) == "MEDIA_LIST":
        value = descriptor.value
        can_add = getattr(value, "can_add", None)
        if callable(can_add):
            widget_def = getattr(descriptor, "widget_def", None) or {}
            return bool(
                can_add(
                    media_kind,
                    limit=widget_def.get("limit"),
                    type_limits=widget_def.get("type_limits"),
                )
            )
    can_add_asset = getattr(descriptor, "_can_add_asset", None)
    return bool(can_add_asset()) if callable(can_add_asset) else False


def evaluate_descriptor_drop(descriptor: Any, media_kind: str) -> str:
    """把 widget 的 accept/limit 约束折算成 drop verdict。"""
    verdict = evaluate_drop(_accepted_media_kinds(descriptor), media_kind, True)
    if verdict != DROP_OK:
        return verdict
    return DROP_OK if _descriptor_can_add(descriptor, media_kind) else DROP_LIST_FULL


def _add_payload_to_descriptor(descriptor: Any, payload: HistoryDragPayload) -> Any:
    value = descriptor.value
    if _descriptor_ptype(descriptor) == "MEDIA_LIST":
        return value.add(payload.path, media_type=payload.media_kind)
    return value.add(payload.path)


# ---------------------------------------------------------------------------
# 时间参数化特效记录(每帧按时间重绘, 到期自然消失)
# ---------------------------------------------------------------------------


class _FlyEffect:
    __slots__ = ("tex", "aspect", "from_pos", "to_pos", "from_scale", "start")

    def __init__(self, tex, aspect, from_pos, to_pos, from_scale, start):
        self.tex = tex
        self.aspect = aspect
        self.from_pos = from_pos
        self.to_pos = to_pos
        self.from_scale = from_scale
        self.start = start


class _RejectEffect:
    __slots__ = ("tex", "aspect", "pos", "scale", "start")

    def __init__(self, tex, aspect, pos, scale, start):
        self.tex = tex
        self.aspect = aspect
        self.pos = pos
        self.scale = scale
        self.start = start


class _CancelEffect:
    __slots__ = ("tex", "aspect", "pos", "scale", "start")

    def __init__(self, tex, aspect, pos, scale, start):
        self.tex = tex
        self.aspect = aspect
        self.pos = pos
        self.scale = scale
        self.start = start


class _LandingEffect:
    __slots__ = ("zone_key", "asset_id", "start")

    def __init__(self, zone_key, asset_id, start):
        self.zone_key = zone_key
        self.asset_id = asset_id
        self.start = start


# ---------------------------------------------------------------------------
# 控制器
# ---------------------------------------------------------------------------


class HistoryDragController:
    """单个 Studio 实例内的拖拽状态 + 特效队列(挂在 app 属性上)。"""

    def __init__(self) -> None:
        self.core = DragCore()
        self.preview_tex: int = 0
        self.preview_aspect: float = 1.0
        self.zone_descriptors: dict[str, Any] = {}
        self.fly_effects: list[_FlyEffect] = []
        self.reject_effects: list[_RejectEffect] = []
        self.cancel_effects: list[_CancelEffect] = []
        self.landing_effects: list[_LandingEffect] = []
        self.last_source_frame: int = -1

    # -- 拖拽源(历史卡片) --

    def update_from_source(self, payload: HistoryDragPayload, tex_id: int) -> None:
        self.core.begin(payload, imgui.get_mouse_pos())
        if not self.core.is_dragging():
            return
        self.preview_tex = tex_id
        tex = TexturePool.get_tex(tex_id)
        if tex is not None and tex.height > 0:
            self.preview_aspect = tex.width / tex.height
        self.last_source_frame = imgui.get_frame_count()

    # -- 每帧推进 --

    def tick(self, app: Any) -> None:
        now = imgui.get_time()
        payload = self.core.payload
        pos = self.core.pos
        scale = self.core.scale
        was_dragging = self.core.is_dragging()

        resolution = self.core.update(self._collect_frame_input())
        if was_dragging and payload is not None:
            if resolution.action == ACTION_DROP:
                self._handle_drop(app, resolution, payload, pos, scale, now)
            elif resolution.action == ACTION_CANCEL:
                self.cancel_effects.append(
                    _CancelEffect(self.preview_tex, self.preview_aspect, pos, scale, now)
                )

        self._draw_overlay(now)
        self._expire_effects(now)
        self.zone_descriptors.clear()

    def _collect_frame_input(self) -> FrameInput:
        io = imgui.get_io()
        return FrameInput(
            dt=float(getattr(io, "delta_time", 0.0) or 0.0),
            mouse=tuple(imgui.get_mouse_pos()),
            mouse_down=imgui.is_mouse_down(imgui.MouseButton.LEFT),
            mouse_released=imgui.is_mouse_released(imgui.MouseButton.LEFT),
            escape_pressed=imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False),
            source_active=self.last_source_frame == imgui.get_frame_count(),
        )

    # -- 放下判定 --

    def _handle_drop(
        self,
        app: Any,
        resolution: DropResolution,
        payload: HistoryDragPayload,
        pos: tuple[float, float],
        scale: float,
        now: float,
    ) -> None:
        zone = resolution.zone
        descriptor = self.zone_descriptors.get(zone.key) if zone else None
        if zone is None or descriptor is None:
            self.cancel_effects.append(
                _CancelEffect(self.preview_tex, self.preview_aspect, pos, scale, now)
            )
            return

        verdict = resolution.verdict
        if verdict == DROP_OK:
            # 放下瞬间重验一次: 拖拽期间列表/模型可能已变化。
            verdict = evaluate_descriptor_drop(descriptor, payload.media_kind)
        if verdict == DROP_OK and not Path(payload.path).is_file():
            verdict = DROP_FILE_MISSING

        if verdict == DROP_OK:
            try:
                asset = _add_payload_to_descriptor(descriptor, payload)
            except Exception:
                logger.exception("history drag drop add failed")
                asset = None
            if asset is not None:
                target = zone.snap_center or rect_center(zone.rect_min, zone.rect_max)
                self.fly_effects.append(
                    _FlyEffect(self.preview_tex, self.preview_aspect, pos, target, scale, now)
                )
                self.landing_effects.append(
                    _LandingEffect(
                        zone.key,
                        str(getattr(asset, "id", "")),
                        now + _FLY_DURATION * 0.8,
                    )
                )
                app.push_success_message(_t("Added to references"))
                return
            verdict = DROP_TYPE_MISMATCH

        self.reject_effects.append(
            _RejectEffect(self.preview_tex, self.preview_aspect, pos, scale, now)
        )
        if verdict == DROP_FILE_MISSING:
            app.push_error_message(_t("Source file no longer exists"))
        elif verdict == DROP_LIST_FULL:
            app.push_warning_message(_t("Reference list is full"))
        elif payload.media_kind == MEDIA_KIND_MODEL:
            app.push_warning_message(_t("Model results cannot be used as references"))
        else:
            app.push_warning_message(_t("This media type is not accepted here"))

    # -- 前景绘制 --

    def _draw_overlay(self, now: float) -> None:
        has_effects = self.fly_effects or self.reject_effects or self.cancel_effects
        if not self.core.is_dragging() and not has_effects:
            return
        dl = imgui.get_foreground_draw_list()
        theme = get_theme()

        for effect in self.fly_effects:
            self._draw_fly_effect(dl, theme, effect, now)
        for effect in self.cancel_effects:
            self._draw_cancel_effect(dl, theme, effect, now)
        for effect in self.reject_effects:
            self._draw_reject_effect(dl, theme, effect, now)

        if self.core.is_dragging():
            # 已吸附到合法目标时优先展示吸附态, 即使指针擦过相邻的不兼容区。
            invalid = self.core.snap_key is None and self.core.hover_verdict in (
                DROP_TYPE_MISMATCH,
                DROP_LIST_FULL,
            )
            _draw_drag_preview(
                dl,
                theme,
                self.preview_tex,
                self.preview_aspect,
                self.core.pos,
                self.core.scale,
                alpha=0.95,
                invalid=invalid,
                snapped=self.core.snap_key is not None,
            )

    def _draw_fly_effect(self, dl, theme, effect: _FlyEffect, now: float) -> None:
        progress = (now - effect.start) / _FLY_DURATION
        if not 0.0 <= progress < 1.0:
            return
        eased = Easing.ease_in_quad(progress)
        pos = (
            effect.from_pos[0] + (effect.to_pos[0] - effect.from_pos[0]) * eased,
            effect.from_pos[1] + (effect.to_pos[1] - effect.from_pos[1]) * eased,
        )
        scale = effect.from_scale + (0.45 - effect.from_scale) * eased
        alpha = 0.95 * (1.0 - eased * 0.85)
        _draw_drag_preview(
            dl, theme, effect.tex, effect.aspect, pos, scale, alpha=alpha
        )

    def _draw_cancel_effect(self, dl, theme, effect: _CancelEffect, now: float) -> None:
        progress = (now - effect.start) / _CANCEL_DURATION
        if not 0.0 <= progress < 1.0:
            return
        eased = Easing.ease_out_quad(progress)
        _draw_drag_preview(
            dl,
            theme,
            effect.tex,
            effect.aspect,
            effect.pos,
            effect.scale * (1.0 - 0.18 * eased),
            alpha=0.85 * (1.0 - eased),
        )

    def _draw_reject_effect(self, dl, theme, effect: _RejectEffect, now: float) -> None:
        elapsed = now - effect.start
        progress = elapsed / _REJECT_DURATION
        if not 0.0 <= progress < 1.0:
            return
        fade = 1.0 - Easing.ease_in_quad(progress)
        shake = math.sin(elapsed * 46.0) * 9.0 * fade
        _draw_drag_preview(
            dl,
            theme,
            effect.tex,
            effect.aspect,
            (effect.pos[0] + shake, effect.pos[1]),
            effect.scale,
            alpha=0.15 + 0.8 * fade,
            invalid=True,
        )

    def _expire_effects(self, now: float) -> None:
        self.fly_effects = [
            e for e in self.fly_effects if now - e.start < _FLY_DURATION
        ]
        self.cancel_effects = [
            e for e in self.cancel_effects if now - e.start < _CANCEL_DURATION
        ]
        self.reject_effects = [
            e for e in self.reject_effects if now - e.start < _REJECT_DURATION
        ]
        self.landing_effects = [
            e for e in self.landing_effects if now - e.start < _LANDING_DURATION
        ]

    # -- 落位光环(由格子区每帧用最新几何重绘, 跟随布局变化) --

    def draw_landing_for(self, descriptor: Any, geometry: GridGeometry, now: float) -> None:
        if not self.landing_effects:
            return
        key = _zone_key(descriptor)
        theme = get_theme()
        window_min = imgui.get_window_pos()
        window_size = imgui.get_window_size()
        clip_min = (window_min[0] - _LANDING_CLIP_PAD, window_min[1] - _LANDING_CLIP_PAD)
        clip_max = (
            window_min[0] + window_size[0] + _LANDING_CLIP_PAD,
            window_min[1] + window_size[1] + _LANDING_CLIP_PAD,
        )
        for effect in self.landing_effects:
            if effect.zone_key != key:
                continue
            progress = (now - effect.start) / _LANDING_DURATION
            if not 0.0 <= progress < 1.0:
                continue
            index = _asset_index_by_id(descriptor, effect.asset_id)
            if index is None:
                continue
            rect_min, rect_max = geometry.cell_rect(index)
            dl = imgui.get_foreground_draw_list()
            dl.push_clip_rect(clip_min, clip_max, False)
            try:
                _draw_landing_burst(dl, theme, rect_min, rect_max, progress)
            finally:
                dl.pop_clip_rect()


def _asset_index_by_id(descriptor: Any, asset_id: str) -> int | None:
    if not asset_id:
        return None
    try:
        for index, asset in enumerate(descriptor.value):
            if str(getattr(asset, "id", "")) == asset_id:
                return index
    except Exception:
        return None
    return None


def _peek_controller(app: Any) -> HistoryDragController | None:
    return getattr(app, _CONTROLLER_ATTR, None)


def _ensure_controller(app: Any) -> HistoryDragController:
    controller = getattr(app, _CONTROLLER_ATTR, None)
    if controller is None:
        controller = HistoryDragController()
        setattr(app, _CONTROLLER_ATTR, controller)
    return controller


# ---------------------------------------------------------------------------
# 绘制原语
# ---------------------------------------------------------------------------


def _preview_half_size(aspect: float, scale: float) -> tuple[float, float]:
    aspect = max(0.05, float(aspect))
    if aspect >= 1.0:
        width = _PREVIEW_LONG_EDGE
        height = _PREVIEW_LONG_EDGE / aspect
    else:
        height = _PREVIEW_LONG_EDGE
        width = _PREVIEW_LONG_EDGE * aspect
    return width * 0.5 * scale, height * 0.5 * scale


def _draw_drag_preview(
    dl,
    theme,
    tex: int,
    aspect: float,
    pos: tuple[float, float],
    scale: float,
    *,
    alpha: float = 1.0,
    invalid: bool = False,
    snapped: bool = False,
) -> None:
    """圆角缩略图 + 层叠软阴影 + 描边; 不兼容时红描边 + 禁止符。"""
    alpha = max(0.0, min(1.0, alpha))
    if alpha <= 0.01:
        return
    half_w, half_h = _preview_half_size(aspect, scale)
    pmin = (pos[0] - half_w, pos[1] - half_h)
    pmax = (pos[0] + half_w, pos[1] + half_h)
    rounding = _PREVIEW_ROUNDING * max(0.5, scale)

    for expand, offset_y, shadow_alpha in ((2.0, 3.0, 0.10), (5.0, 6.0, 0.07), (9.0, 10.0, 0.05)):
        dl.add_rect_filled(
            (pmin[0] - expand, pmin[1] - expand + offset_y),
            (pmax[0] + expand, pmax[1] + expand + offset_y),
            imgui.get_color_u32((0.0, 0.0, 0.0, shadow_alpha * alpha)),
            rounding + expand,
        )

    if snapped and not invalid:
        accent = theme.palette.accent
        pulse = 0.5 + 0.5 * math.sin(imgui.get_time() * 6.0)
        for expand, glow_alpha, thickness in ((3.0, 0.4, 2.5), (7.0, 0.2, 4.5)):
            dl.add_rect(
                (pmin[0] - expand, pmin[1] - expand),
                (pmax[0] + expand, pmax[1] + expand),
                imgui.get_color_u32(
                    (*accent[:3], (glow_alpha + 0.12 * pulse) * alpha)
                ),
                rounding + expand,
                thickness=thickness,
            )

    dl.add_image_rounded(
        tex,
        pmin,
        pmax,
        (0.0, 0.0),
        (1.0, 1.0),
        imgui.get_color_u32((1.0, 1.0, 1.0, alpha)),
        rounding,
    )
    if invalid:
        border = theme.palette.danger
        dl.add_rect(
            pmin,
            pmax,
            imgui.get_color_u32((*border[:3], 0.95 * alpha)),
            rounding,
            thickness=2.5,
        )
        _draw_forbidden_badge(
            dl,
            (pmax[0] - 2.0, pmin[1] + 2.0),
            11.0,
            alpha,
            theme.palette.danger,
        )
    else:
        dl.add_rect(
            pmin,
            pmax,
            imgui.get_color_u32((1.0, 1.0, 1.0, 0.9 * alpha)),
            rounding,
            thickness=1.5,
        )


def _draw_forbidden_badge(dl, center, radius: float, alpha: float, danger) -> None:
    cx, cy = center
    dl.add_circle_filled(
        (cx, cy), radius, imgui.get_color_u32((*danger[:3], 0.95 * alpha)), 24
    )
    white = imgui.get_color_u32((1.0, 1.0, 1.0, 0.95 * alpha))
    inner = radius - 2.5
    dl.add_circle((cx, cy), inner, white, 24, 2.0)
    offset = inner * 0.7071
    dl.add_line((cx - offset, cy + offset), (cx + offset, cy - offset), white, 2.0)


def _draw_landing_burst(dl, theme, rect_min, rect_max, progress: float) -> None:
    """落位动画: 边框回弹 + 柔光填充 + 两圈扩散光环(主题 accent 配色)。"""
    accent = theme.palette.accent
    center = rect_center(rect_min, rect_max)
    half = max(rect_max[0] - rect_min[0], rect_max[1] - rect_min[1]) * 0.5

    fill_alpha = 0.22 * (1.0 - progress) ** 2
    if fill_alpha > 0.01:
        dl.add_rect_filled(
            rect_min,
            rect_max,
            imgui.get_color_u32((*accent[:3], fill_alpha)),
            8.0,
        )

    # 边框从外扩状态弹回贴合格子(ease_out_back 轻微过冲产生 bounce)。
    settle = Easing.ease_out_back(min(1.0, progress * 1.6))
    inflate = 10.0 * (1.0 - settle)
    border_alpha = (1.0 - progress) ** 1.4
    dl.add_rect(
        (rect_min[0] - inflate, rect_min[1] - inflate),
        (rect_max[0] + inflate, rect_max[1] + inflate),
        imgui.get_color_u32((*accent[:3], 0.85 * border_alpha)),
        8.0 + max(0.0, inflate),
        thickness=3.0,
    )

    for delay in (0.0, 0.18):
        phase = (progress - delay) / (1.0 - delay)
        if not 0.0 <= phase < 1.0:
            continue
        eased = Easing.ease_out_quad(phase)
        radius = half * (0.35 + 1.05 * eased)
        ring_alpha = 0.55 * (1.0 - phase)
        dl.add_circle(
            center,
            radius,
            imgui.get_color_u32((*accent[:3], ring_alpha)),
            48,
            2.5 * (1.0 - 0.5 * phase),
        )


def _draw_zone_glow(
    dl,
    theme,
    rect_min,
    rect_max,
    rounding: float,
    *,
    verdict: str,
    snapped: bool,
    hovered: bool,
    now: float,
) -> None:
    if verdict == DROP_OK:
        breath = 0.5 + 0.5 * math.sin(now * _ZONE_BREATH_SPEED)
        accent = theme.palette.accent
        if snapped:
            base_alpha = 0.65 + 0.25 * breath
            layers = ((0.0, base_alpha, 2.5), (3.0, base_alpha * 0.35, 5.0))
        else:
            base_alpha = 0.30 + 0.25 * breath
            layers = ((0.0, base_alpha, 2.0), (2.5, base_alpha * 0.30, 4.0))
        for inset, layer_alpha, thickness in layers:
            dl.add_rect(
                (rect_min[0] + inset, rect_min[1] + inset),
                (rect_max[0] - inset, rect_max[1] - inset),
                imgui.get_color_u32((*accent[:3], layer_alpha)),
                max(0.0, rounding - inset),
                thickness=thickness,
            )
    elif hovered:
        danger = theme.palette.danger
        dl.add_rect(
            (rect_min[0] + 1.0, rect_min[1] + 1.0),
            (rect_max[0] - 1.0, rect_max[1] - 1.0),
            imgui.get_color_u32((*danger[:3], 0.85)),
            rounding,
            thickness=2.5,
        )


def _draw_add_cell_highlight(dl, theme, rect_min, rect_max, *, snapped: bool, now: float) -> None:
    accent = theme.palette.accent
    pulse = 0.5 + 0.5 * math.sin(now * 5.2)
    if snapped:
        fill_alpha = 0.16 + 0.10 * pulse
        border_alpha = 0.9
        thickness = 2.5
    else:
        fill_alpha = 0.06 + 0.05 * pulse
        border_alpha = 0.45 + 0.2 * pulse
        thickness = 1.5
    dl.add_rect_filled(
        rect_min, rect_max, imgui.get_color_u32((*accent[:3], fill_alpha)), 8.0
    )
    dl.add_rect(
        rect_min,
        rect_max,
        imgui.get_color_u32((*accent[:3], border_alpha)),
        8.0,
        thickness=thickness,
    )


# ---------------------------------------------------------------------------
# 对外接入点
# ---------------------------------------------------------------------------


def history_card_drag_source(app: Any, item: Any, tex_id: int, *, multi_select: bool) -> None:
    """历史卡片缩略图的拖拽源。多选模式下禁用拖拽, 保持原有点选行为。"""
    if multi_select:
        return
    media_kind = payload_media_kind(getattr(item, "generation_type", None))
    if media_kind is None:
        return
    try:
        path = str(item.get_output_typed_origin_data() or "")
    except Exception:
        path = ""
    if not path:
        return
    flags = getattr(imgui.DragDropFlags, "SOURCE_NO_PREVIEW_TOOLTIP", 0)
    if not imgui.begin_drag_drop_source(flags):
        return
    payload = HistoryDragPayload(
        media_kind=media_kind,
        path=path,
        label=Path(path).stem,
        item_index=int(getattr(item, "index", -1) or 0),
    )
    imgui.set_drag_drop_payload(
        HISTORY_RESULT_PAYLOAD_TYPE, payload.to_bytes(), imgui.Cond.ALWAYS
    )
    _ensure_controller(app).update_from_source(payload, tex_id)
    imgui.end_drag_drop_source()


def draw_history_drop_target_zone(app: Any, descriptor: Any, geometry: GridGeometry) -> None:
    """参考格子网格的放置目标注册 + 可放置辉光 + 落位光环重绘。

    由 `AssetListDescriptorBase._display_asset_grid` 在网格绘制后调用(位于
    网格所在的 Box 子窗口内)。空闲且无落位动画时为廉价 no-op。
    """
    controller = _peek_controller(app)
    if controller is None:
        return
    now = imgui.get_time()
    controller.draw_landing_for(descriptor, geometry, now)

    core = controller.core
    if not core.is_dragging() or core.payload is None:
        return

    window_min = imgui.get_window_pos()
    window_size = imgui.get_window_size()
    window_max = (window_min[0] + window_size[0], window_min[1] + window_size[1])
    dl = imgui.get_window_draw_list()
    visible = intersect_rects(
        window_min, window_max, dl.get_clip_rect_min(), dl.get_clip_rect_max()
    )
    if visible is None:
        return
    visible_min, visible_max = visible

    verdict = evaluate_descriptor_drop(descriptor, core.payload.media_kind)
    add_rect = geometry.add_cell_rect()
    snap_center = None
    if add_rect is not None:
        candidate = rect_center(*add_rect)
        if rect_contains(visible_min, visible_max, candidate):
            snap_center = candidate

    key = _zone_key(descriptor)
    core.register_zone(
        DropZone(
            key=key,
            rect_min=visible_min,
            rect_max=visible_max,
            verdict=verdict,
            snap_center=snap_center,
            snap_radius=snap_radius_for_cell(geometry.cell_size),
        )
    )
    controller.zone_descriptors[key] = descriptor

    theme = get_theme()
    snapped = core.snap_key == key
    hovered = rect_contains(visible_min, visible_max, imgui.get_mouse_pos())
    rounding = float(getattr(descriptor, "frame_rounding", lambda: 8.0)()) * 0.5
    _draw_zone_glow(
        dl,
        theme,
        window_min,
        window_max,
        rounding,
        verdict=verdict,
        snapped=snapped,
        hovered=hovered,
        now=now,
    )
    if verdict == DROP_OK and add_rect is not None:
        _draw_add_cell_highlight(
            dl, theme, add_rect[0], add_rect[1], snapped=snapped, now=now
        )


def history_drag_overlay_tick(app: Any) -> None:
    """每帧推进拖拽状态机并绘制前景预览/特效(历史面板绘制末尾调用)。"""
    controller = _peek_controller(app)
    if controller is None:
        return
    controller.tick(app)
