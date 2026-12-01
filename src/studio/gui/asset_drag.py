"""One drag session across generation inputs, scene objects, and saved assets."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable

import bpy
from slimgui import imgui

from .display_scale import ui_unit
from .asset_drag_payload import (
    ASSET_DRAG_PAYLOAD_TYPE, IMAGE_EDIT_DOCUMENT_SOURCE, AssetDragPayload, scene_drop_compatible,
    scene_drop_replaceable,
    asset_payload_key, bundle_asset_payloads, iter_asset_payloads,
    group_scene_model_payloads,
    group_asset_payloads, iter_asset_leaves, material_model_payload, scene_drop_batch, TooManyDragAssets,
)
from .asset_drag_selection import AssetDragSelection
from .asset_drag_preview_layout import AssetDragPreviewLayout
from .asset_preparation import AssetPreparationQueue, needs_asset_preparation
from .scene_drop_placement import (
    SceneDropPlacement, capture_scene_drop_placement, scene_drop_placement_from_ray,
)
from .scene_drop_feedback import SceneDropFeedback, project_scene_drop_location, scene_drop_indicator_obstacles
from .scene_drop_jobs import scene_drop_records
from .undo_action import last_operator, undo_if_last
from .components.floating_panel import (draw_menu_separator, draw_menu_slider_row, draw_switch_menu_row,
                                        menu_slider_row_size, switch_menu_row_size)
from .components.scene_drop_indicator import (
    SceneDropIndicatorSpec, SceneDropIndicatorState, draw_scene_drop_indicator, draw_scene_landing,
)
from .scene_drop_landing import landing_for, model_size, project_landing
from .app.themes import get_theme
from .texture import TexturePool
from .tooltip import draw_item_tooltip, draw_text_tooltip, place_hover_overlay
from .paint import draw_centered_icon
from .scene_surfaces import (draw_framed_surface, draw_chip, scene_label, scene_button, scene_button_width,
                             control_icon_button, corner_grip_rect, draw_corner_grip)
from .viewport_regions import get_chrome_insets
from .window_bounds import get_viewport_safe_rect
from .os_header_layout import header_unit
from .material_symbols import material_icon
from ..core.common import GenerationType
from ..core.asset_origin import AssetOrigin, read_asset_origin
from ..core.seamless_texture import is_seamless_texture_file
from ..seamless.material import apply_seamless_texture, editable_meshes
from ..spaces.identity import OBJECT_ID_PROP, SCENE_ID_PROP, identity
from ...i18n import _T
from ...logger import logger
from ...utils.asset_video_preview import prepare_video_payloads_async
from ...utils import get_pref, handle_screen, scene_hud
from ...utils.board_mode import is_board_view
from ...utils.object_lock import is_locked, locked_top

if TYPE_CHECKING:
    from .app.themes.base import Theme
    from ..panels.app import AIStudio
    from ...utils.drop_landing import LandingPreview

_HANDLE_WINDOW_FLAGS = (
    imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV
    | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS | imgui.WindowFlags.NO_BACKGROUND
)
# The object rail rises when used: a rail pinned beside other bars must not stay under them.
_RAIL_WINDOW_FLAGS = _HANDLE_WINDOW_FLAGS & ~imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS
# Scroll events that turn a scene drag's landing.
_SPIN_EVENTS = frozenset({"WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN"})
# The scene HUD owner of a scene drag's key strip.
_KEYS_OWNER = "asset-drag"
# Alt replaces a mesh (model or board) or a point cloud under the pointer.
_REPLACEABLE_TYPES = frozenset({"MESH", "POINTCLOUD"})


@dataclass
class _Target:
    key: str
    pmin: tuple
    pmax: tuple
    label: str
    on_drop: Callable
    accepts: bool
    priority: int
    freeze: Callable[[], Callable[[], bool]] | None = None
    prepare: bool = True
    # Model-material results only land on targets that declare they take them.
    materials: bool = False

    def contains(self, position):
        return self.pmin[0] <= position[0] < self.pmax[0] and self.pmin[1] <= position[1] < self.pmax[1]


_HOVERABLE_FLAGS = imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM | imgui.HoveredFlags.CHILD_WINDOWS
_DRAG_SOURCE_FLAGS = imgui.DragDropFlags.SOURCE_NO_PREVIEW_TOOLTIP | imgui.DragDropFlags.SOURCE_ALLOW_NULL_ID


def _window_hoverable():
    return imgui.is_window_hovered(_HOVERABLE_FLAGS)


def get_asset_drag(app):
    controller = getattr(app, "asset_drag", None)
    if controller is None:
        controller = AssetDragController(app)
        app.asset_drag = controller
    return controller


def current_asset_payload(app):
    controller = get_asset_drag(app)
    if controller.blocked:
        return None
    if controller.payload is not None:
        return controller.payload
    native = imgui.get_drag_drop_payload()
    if native is not None and native.is_data_type(ASSET_DRAG_PAYLOAD_TYPE):
        return AssetDragPayload.from_bytes(native.data())
    return None


def asset_drag_active(app):
    return current_asset_payload(app) is not None


def asset_drag_source(app, payload, tex_id=0, size=(64, 64), *, candidates=None, group="",
                      source_owner: str = "", payload_factory: Callable[[], AssetDragPayload | None] | None = None,
                      source_key: str = "", preview_feedback_factory: Callable[[], tuple[str, str]] | None = None,
                      selection_on_click: bool = True, draw_selection: bool = True):
    controller = get_asset_drag(app)
    if controller.blocked or controller.cards_own_pointer():
        return
    if source_owner and controller.history_source_hidden(source_owner):
        return  # The controller now owns the gesture independently of this window.
    if payload is None and not source_key:
        return
    # A failed history record is a pointer handle for its selected batch, not
    # a fabricated transferable asset. Only its frozen factory can supply one.
    key = (source_owner, "", source_key) if source_key else asset_payload_key(payload)
    io = imgui.get_io()
    if group:
        if selection_on_click and imgui.is_item_clicked(imgui.MouseButton.LEFT):
            if io.key_ctrl or not controller.selection.contains(group, key):
                values = candidates() if callable(candidates) else (candidates or (payload,))
                controller.selection.select(group, [asset_payload_key(value) for value in values], key,
                                            ctrl=io.key_ctrl, shift=io.key_shift)
        if draw_selection and controller.selection.contains(group, key):
            imgui.get_window_draw_list().add_rect(
                imgui.get_item_rect_min(), imgui.get_item_rect_max(),
                imgui.get_color_u32(get_theme().palette.accent), 4.0, thickness=2.0,
            )
    flags = _DRAG_SOURCE_FLAGS
    if imgui.is_item_clicked(imgui.MouseButton.LEFT):
        selected_payload = payload
        controller._pressed_error = ""
        controller._pressed_feedback = ("", "")
        if payload_factory is not None:
            try:
                selected_payload = payload_factory()
                if selected_payload is not None and preview_feedback_factory is not None:
                    controller._pressed_feedback = preview_feedback_factory()
            except ValueError as error:
                selected_payload = None
                controller._pressed_error = str(error)
        try:
            if group and controller.selection.contains(group, key):
                values = candidates() if callable(candidates) else (candidates or (payload,))
                selected_payload = bundle_asset_payloads(value for value in values
                    if controller.selection.contains(group, asset_payload_key(value))) or payload
            shift = controller._scene_press_shift if controller._scene_press_shift is not None else bool(io.key_shift)
            if shift and selected_payload is not None:
                selected_payload = group_asset_payloads(iter_asset_payloads(selected_payload)) or selected_payload
        except ValueError as error:
            selected_payload = None
            controller._pressed_error = str(error)
        controller._pressed_source = (key, selected_payload)
    if not imgui.begin_drag_drop_source(flags):
        return
    try:
        if controller.payload is None:
            pressed = controller._pressed_source
            if pressed is not None and pressed[0] == key:
                payload = pressed[1]
                if payload is None:
                    controller.blocked = True
                    if controller._pressed_error:
                        app.push_error_message(_T(controller._pressed_error))
                    return
            elif group and controller.selection.contains(group, key):
                values = candidates() if callable(candidates) else (candidates or (payload,))
                payload = bundle_asset_payloads(value for value in values
                                               if controller.selection.contains(group, asset_payload_key(value))) or payload
            if payload is None:
                return
            if controller.begin(payload, tex_id, source_owner=source_owner) is False:
                return
            if pressed is not None and pressed[0] == key:
                controller.preview_feedback = controller._pressed_feedback
        imgui.set_drag_drop_payload(ASSET_DRAG_PAYLOAD_TYPE, controller.payload_bytes(), imgui.Cond.ALWAYS)
    finally:
        imgui.end_drag_drop_source()


class AssetDragController:
    SWITCH_DELAY = 0.5

    def __init__(self, app):
        self.app = app
        self.payload = None
        self.tex_id = 0
        self.preview_aspect = 1.0
        self.blocked = False
        self.targets = []
        self.panel_targets = []
        self.original_panel = None
        self.hover_panel = None
        self.hover_started = 0.0
        self._source_frame = -1
        self._closed_popup_frame = -2
        self.selection = AssetDragSelection()
        self._preview = None
        self._preview_layout = AssetDragPreviewLayout()
        self._external_position = None
        self._scene_shift = None
        # Host modifier snapshot for Alt (replace); an OS drop records its own.
        self._scene_alt = None
        self._external_alt = False
        # This frame's scene caption extras: (badge, badge tone, detail, outline tone).
        self._scene_caption = ("", "accent", "", "")
        # The part of the dragged selection this frame's scene target places; None means the whole payload.
        self._scene_payload: AssetDragPayload | None = None
        self._scene_press_shift = None
        self._scene_press_payload = None
        self._pressed_source = None
        self._pressed_error = ""
        self._pressed_feedback: tuple[str, str] = ("", "")
        self.preview_feedback: tuple[str, str] = ("", "")
        self.source_owner = ""
        self._minimum_motion: tuple[float, float] | None = None
        self.history_cancel_owned = False
        self._serialized_payload = b""
        self._source_fade_owner = ""
        self._source_fade_started = 0.0
        self._source_fade_from = 1.0
        self._source_fade_to = 1.0
        self.action_session = None
        self._source_epoch = 0
        self._pending_scene_drops: list[SceneDropFeedback] = []
        self._scene_placement: SceneDropPlacement | None = None
        # This frame's landing preview (world geometry) or the object Alt replaces; drawn with the caption.
        self._scene_landing: LandingPreview | None = None
        self._scene_replace: bpy.types.Object | None = None
        # The dragged model's size, measured once per payload.
        self._landing_size: tuple[AssetDragPayload | None, tuple[float, float, float] | None] = (None, None)
        # The wheel's turn of the landing in radians, and the trackpad scroll not yet worth a step.
        self.spin = 0.0
        self._spin_scroll = 0.0
        # Whether the wheel turned this drag, whether the landing under the pointer can turn, and whether the
        # last frame's drag was over the scene at all (elsewhere the wheel keeps its old meaning).
        self._spun = False
        self._spin_allowed = False
        self._over_scene = False
        self._repositioning = False
        self._reposition_armed = False
        self._reposition_done: Callable[[bool], None] | None = None
        self._reposition_valid: Callable[[], bool] | None = None
        self.preparations = AssetPreparationQueue(self._resolve_online, self._cancel_online, self._redraw_preparation)

    def invalidate_sources(self) -> None:
        """Invalidate scheduled handoffs as well as currently visible gestures."""
        self._source_epoch += 1
        self.cancel()
        self._pending_scene_drops.clear()
        self.preparations.invalidate()

    def start_reposition(self, payload: AssetDragPayload, on_done: Callable[[bool], None],
                         *, keep_valid: Callable[[], bool] | None = None) -> bool:
        if self.payload is not None or self.app.is_closed() or self.app.should_exit():
            return False
        self.blocked = False
        if not self.begin(payload):
            return False
        self._repositioning = True
        self._reposition_armed = False
        self._reposition_done = on_done
        self._reposition_valid = keep_valid
        if self.action_session is not None:
            self.action_session.close()
            self.action_session = None
        self._redraw_preparation()
        return True

    def handle_reposition_event(self, event: bpy.types.Event, *, ui_blocked: bool) -> bool:
        """Own placement clicks, while leaving viewport navigation available."""
        if not self._repositioning or ui_blocked:
            return False
        return event.type in {"LEFTMOUSE", "RIGHTMOUSE", "ESC"}

    def _redraw_preparation(self) -> None:
        if not self.app.is_closed():
            self.app._tag_host_redraw()

    def _resolve_online(self, payload: AssetDragPayload, ready: Callable[[AssetDragPayload], None],
                        failed: Callable[[str], None]) -> str:
        return self.app.settings_panel._online_history.request_resolve(payload, ready, failed)

    def _cancel_online(self, token: str) -> bool:
        return self.app.settings_panel._online_history.cancel_resolve(token)

    def resolve_for_drop(self, payload: AssetDragPayload, on_ready: Callable[[AssetDragPayload], bool | None],
                         *, label: str = "", valid: Callable[[], bool] | None = None) -> bool:
        if not needs_asset_preparation(payload):
            return on_ready(payload) is not False
        app = self.app
        scene, window, area, region = app.context.scene, app.context.window, app.context.area, app.context.region

        def still_valid() -> bool:
            try:
                return (not app.is_closed() and not app.should_exit() and app.context.scene == scene
                        and app.context.window == window and app.context.area == area
                        and app.context.region == region and (valid is None or valid()))
            except (ReferenceError, RuntimeError):
                return False

        return self.preparations.submit(payload, on_ready, label=label or "Prepare assets", valid=still_valid)

    def cards_own_pointer(self):
        cards = getattr(self.app, "action_cards", None)
        return bool(getattr(cards, "owns_pointer", False) or getattr(cards, "dragging", False))

    def _sync_card_visibility(self):
        sync = getattr(getattr(self.app, "action_cards", None), "sync_asset_drag_visibility", None)
        if callable(sync):
            sync()

    @property
    def moving(self) -> bool:
        """An asset is being dragged and has left its press point."""
        return self.payload is not None and not self.blocked and self._minimum_motion is None

    def history_source_hidden(self, owner: str) -> bool:
        return bool(self.payload is not None and self.source_owner == owner and self._minimum_motion is None)

    def source_visibility(self, owner: str) -> float:
        if self.payload is not None and self.source_owner == owner and self._minimum_motion is not None:
            return 1.0
        if owner != self._source_fade_owner:
            return 1.0
        progress = min(1.0, max(0.0, (imgui.get_time() - self._source_fade_started) / 0.15))
        progress = progress * progress * (3.0 - 2.0 * progress)
        return self._source_fade_from + (self._source_fade_to - self._source_fade_from) * progress

    def _set_source_focus(self, owner: str) -> None:
        fading = owner or self.source_owner
        if fading:
            alpha = self.source_visibility(fading)
            self._source_fade_owner = fading
            self._source_fade_from = alpha
            self._source_fade_to = 0.0 if owner else 1.0
            self._source_fade_started = imgui.get_time()
        self.source_owner = owner

    def payload_bytes(self) -> bytes:
        if not self._serialized_payload and self.payload is not None:
            self._serialized_payload = self.payload.to_bytes()
        return self._serialized_payload

    def draw_source_bridge(self) -> None:
        """Keep native drop/hover state alive after a history source is hidden."""
        if self.blocked or self.payload is None or not self.source_owner:
            return
        if not (imgui.is_mouse_down(imgui.MouseButton.LEFT) or imgui.is_mouse_released(imgui.MouseButton.LEFT)):
            return
        if self._minimum_motion is not None:
            origin, position = self._minimum_motion, imgui.get_mouse_pos()
            if (position[0] - origin[0]) ** 2 + (position[1] - origin[1]) ** 2 < (6 * ui_unit(self.app.screen_scale)) ** 2:
                return
            # Reveal destinations before this frame draws/registers them.
            self._minimum_motion = None
        flags = imgui.DragDropFlags.SOURCE_EXTERN | imgui.DragDropFlags.SOURCE_NO_PREVIEW_TOOLTIP
        if imgui.begin_drag_drop_source(flags):
            try:
                imgui.set_drag_drop_payload(ASSET_DRAG_PAYLOAD_TYPE, self.payload_bytes(), imgui.Cond.ALWAYS)
            finally:
                imgui.end_drag_drop_source()

    def continue_from_closed_popup(self) -> None:
        """Keep an owned drag through the popup snapshot's one-frame lag."""
        if self.payload is not None and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP):
            self._closed_popup_frame = imgui.get_frame_count()

    def begin(self, payload: AssetDragPayload, tex_id: int = 0, *, source_owner: str = "",
              require_movement: bool = False) -> bool:
        if self.cards_own_pointer():
            return False
        remote = needs_asset_preparation(payload)
        if not remote and any(item.media_kind == "video" and (item.scene_object or item.source not in {"history", "online_history"})
                              for item in iter_asset_leaves(payload)) and getattr(self.app, "context", None) is not None:
            from ...utils.asset_transfer import freeze_drag_video_frames

            payload = freeze_drag_video_frames(self.app.context, payload)
        self.payload = payload
        self._minimum_motion = tuple(imgui.get_mouse_pos()) if require_movement else None
        self.preview_feedback = ("", "")
        self._serialized_payload = b""
        self._set_source_focus(source_owner)
        self.tex_id = tex_id
        self._preview_layout.reset()
        texture = TexturePool.get_tex(tex_id) if tex_id else None
        self.preview_aspect = texture.width / max(texture.height, 1) if texture is not None else 1.0
        self.original_panel = self.app.active_panel
        self._source_frame = imgui.get_frame_count()
        self._sync_card_visibility()
        if (not remote and payload.media_kind != "material" and getattr(self.app, "asset_drop_zones", None) is not None
                and not any(item.media_kind == "splat" for item in iter_asset_leaves(payload))):
            from ..scene_actions.drop_session import DragActionSession

            try:
                self.action_session = DragActionSession(self.app, payload)
            except Exception:
                # Action discovery must not break an otherwise valid asset
                # transfer, including virtual references handled by a panel.
                logger.exception("Cannot prepare drag action choices")
        self._start_preview()
        return True

    def _start_preview(self):
        if self._preview is None and hasattr(self.app, "schedule_action"):
            from .asset_drag_preview import AssetDragPreview

            self._preview = AssetDragPreview(self.app, self.payload)

    def commit_at_window_position(self, payload, mouse_position, *, replace=False):
        """Queue an OS file drop for target resolution in the next Studio draw; ``replace`` is Alt."""
        if self.app.should_exit() or self.app.is_closed() or self.payload is not None or self.cards_own_pointer():
            return False
        context = self.app.context
        region = context.region
        scale = max(float(self.app.screen_scale), 1e-6)
        self.payload = payload
        self.preview_feedback = ("", "")
        self.original_panel = self.app.active_panel
        self.blocked = False
        self._external_alt = bool(replace)
        self._external_position = (
            (mouse_position[0] - region.x) / scale,
            self.app.screen_height - (mouse_position[1] - region.y) / scale,
        )
        self._sync_card_visibility()
        context.area.tag_redraw()
        return True

    def observe_event(self, event):
        # Viewport keyboard capture can be suspended while a scene handle owns
        # the pointer. Keep the host's modifier snapshot independently of ImGui.
        if event.type in {"LEFTMOUSE", "MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFT_SHIFT", "RIGHT_SHIFT",
                          "LEFT_ALT", "RIGHT_ALT"}:
            if hasattr(event, "shift"):
                self._scene_shift = bool(event.shift)
                if event.type == "LEFTMOUSE" and event.value == "PRESS":
                    self._scene_press_shift = self._scene_shift
            if hasattr(event, "alt"):
                self._scene_alt = bool(event.alt)
        if event.type == "WINDOW_DEACTIVATE" or (
            event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS"
        ):
            self.cancel()

    def handle_scene_wheel(self, event: bpy.types.Event, *, ui_blocked: bool) -> bool:
        """Turn the landing with the wheel while an asset is dragged over the scene; over a panel it scrolls.

        Wheel 15°, Shift+wheel 1° (the transform tool's wheel steps); Alt replaces,
        so it has no step of its own. A trackpad turns one step per notch-sized scroll.
        """
        if (self.payload is None or ui_blocked or not self._over_scene or self._external_position is not None
                or self._repositioning or event.type not in _SPIN_EVENTS or self.payload.media_kind == "material"):
            return False
        steps = 0
        if event.type == "TRACKPADPAN":
            self._spin_scroll += (event.mouse_prev_y - event.mouse_y) * .01 / max(float(self.app.screen_scale), 1e-6)
            if abs(self._spin_scroll) >= 1.0:
                steps = int(self._spin_scroll)
                self._spin_scroll -= steps
        else:
            steps = 1 if event.type == "WHEELUPMOUSE" else -1
        if steps and self._spin_allowed:
            preferences = get_pref()
            step = (preferences.bas_pt_event_ctrl_adsorption_angle if event.shift
                    else preferences.bas_pt_event_normal_adsorption_angle)
            self.spin = math.remainder(self.spin + math.radians(step) * steps, math.tau)
        self._spun = self._spun or bool(steps)
        tag_redraw = getattr(getattr(getattr(self.app, "context", None), "area", None), "tag_redraw", None)
        if tag_redraw is not None:
            tag_redraw()
        return True

    def cancel(self):
        if self.source_owner in {"history:local", "history:online", "assets:quick-look"}:
            self.history_cancel_owned = True
        self.blocked = True
        self._finish(False)

    def register_target(self, key, pmin, pmax, label, on_drop, accepts=True, priority=10, *, freeze=None, prepare=True,
                        materials=False):
        if current_asset_payload(self.app) is None or (self._external_position is None and not _window_hoverable()):
            return
        draw_list = imgui.get_window_draw_list()
        clip_min, clip_max = draw_list.get_clip_rect_min(), draw_list.get_clip_rect_max()
        pmin = (max(pmin[0], clip_min[0]), max(pmin[1], clip_min[1]))
        pmax = (min(pmax[0], clip_max[0]), min(pmax[1], clip_max[1]))
        if pmin[0] < pmax[0] and pmin[1] < pmax[1]:
            self.targets.append(_Target(key, pmin, pmax, label, on_drop, bool(accepts), priority, freeze, prepare,
                                         bool(materials)))

    def register_panel_target(self, panel, pmin, pmax):
        payload = current_asset_payload(self.app)
        if payload is None or any(item.source == "reference_virtual" for item in iter_asset_payloads(payload)) or not _window_hoverable():
            return
        value = getattr(panel, "value", panel)
        # Model sources may become still image references after the image page
        # receives them; conversion is deferred until the actual list drop.
        if value not in {
            GenerationType.IMAGE.value, GenerationType.VIDEO.value,
            GenerationType.MODEL.value, GenerationType.SPLAT.value, GenerationType.AUDIO.value,
            "ai_agent", "material_generation",
        }:
            return
        self.panel_targets.append((panel, pmin, pmax))

    def _switch_tick(self, position):
        panel = next((p for p, lo, hi in self.panel_targets if lo[0] <= position[0] < hi[0] and lo[1] <= position[1] < hi[1]), None)
        if panel != self.hover_panel:
            self.hover_panel = panel
            self.hover_started = imgui.get_time()
        if panel is not None and panel != self.app.active_panel:
            if imgui.get_time() - self.hover_started >= self.SWITCH_DELAY:
                self.app.preview_drag_panel(panel)

    def _finish(self, accepted: bool, *, scene_drop: bool = False) -> None:
        self._closed_popup_frame = -2
        done, self._reposition_done = self._reposition_done, None
        self._repositioning = self._reposition_armed = False
        self._reposition_valid = None
        if accepted and scene_drop and self.source_owner == "history:online":
            self.app.settings_panel._history_window.finish_scene_drop()
        if accepted and self.source_owner == "assets:quick-look":
            self.app.asset_library_ui.finish_quick_look_drop()
        self._set_source_focus("")
        if self.action_session is not None:
            self.action_session.close()
            self.action_session = None
        zones = getattr(self.app, "asset_drop_zones", None)
        if zones is not None:
            zones.clear()
        if self.original_panel is not None:
            if not accepted and self.app.active_panel != self.original_panel:
                self.app.preview_drag_panel(self.original_panel)
            elif accepted and self.app.active_panel != self.original_panel:
                self.app.commit_drag_panel()
        self.payload = None
        self._minimum_motion = None
        self._scene_placement = None
        # Measure again next drag: a drop may just have recorded the size of the same payload.
        self._scene_landing = None
        self._scene_replace = None
        self._scene_payload = None
        self._landing_size = (None, None)
        self.spin = 0.0
        self._spin_scroll = 0.0
        self._spun = False
        self._spin_allowed = False
        self._over_scene = False
        scene_hud.clear(None, _KEYS_OWNER)
        self.original_panel = None
        self.hover_panel = None
        self.tex_id = 0
        self._external_position = None
        self._external_alt = False
        self._scene_caption = ("", "accent", "", "")
        self._pressed_source = None
        self._pressed_error = ""
        self._pressed_feedback = ("", "")
        self.preview_feedback = ("", "")
        self._serialized_payload = b""
        if self._preview is not None:
            self._preview.close()
            self._preview = None
        self._preview_layout.reset()
        self._sync_card_visibility()
        if done is not None:
            done(accepted)

    def _applies_seamless_texture(self, payload: AssetDragPayload, obj: bpy.types.Object | None) -> bool:
        """A seamless texture dropped onto a mesh becomes its material; Alt still replaces the mesh."""
        return (obj is not None and obj.type == "MESH" and payload.media_kind == "image" and not payload.items
                and not self._alt_held() and is_seamless_texture_file(payload.path))

    def _material_replaces_model(self, context: bpy.types.Context, obj: bpy.types.Object) -> bool:
        """Whether a texture task's model may replace ``obj`` when its material cannot transfer onto it."""
        # Deferred like ``_scene_target``'s: the scene transfer helpers import this module.
        from ...utils.asset_transfer import scene_asset_payload

        if is_locked(obj):
            return False
        target_payload = scene_asset_payload(context, obj)
        return (target_payload is not None and obj.type in _REPLACEABLE_TYPES
                and scene_drop_replaceable("model", target_payload.media_kind))

    def _alt_held(self) -> bool:
        if self._external_position is not None:
            return self._external_alt
        if self._scene_alt is not None:
            return self._scene_alt
        return bool(imgui.get_io().key_alt)

    def _announce_replacements(self) -> None:
        """Offer Undo once for each finished replacement, guarded against later changes."""
        for record in scene_drop_records():
            if record.status != "completed" or not record.replaced or record.replace_announced:
                continue
            pointer = last_operator(bpy.context, "BAS_OT_drop_asset")
            if not pointer and time.time() - record.finished_at < 1.0:
                # Blender registers a modal operator only after its last call returns.
                continue
            record.replace_announced = True
            old, new = record.replaced
            app = self.app
            message = _T("Replaced “{old}” with “{new}”").format(old=old, new=new)
            if not pointer:
                app.push_success_message(message)
                continue
            app.bubble_logger.push_action_message(
                message, _T("Undo"), lambda pointer=pointer: undo_if_last(app, "BAS_OT_drop_asset", pointer),
                status="success")

    def tick(self, *, scene_targets: bool = True) -> None:
        """Advance the owned drag; ``scene_targets=False`` keeps drops off a covered viewport."""
        try:
            self._announce_replacements()
            self._pending_scene_drops[:] = [item for item in self._pending_scene_drops if item.active]
            for feedback in self._pending_scene_drops:
                feedback.draw(self.app)
            native = imgui.get_drag_drop_payload()
            down = imgui.is_mouse_down(imgui.MouseButton.LEFT)
            released = imgui.is_mouse_released(imgui.MouseButton.LEFT)
            if not down and not imgui.is_key_down(imgui.Key.KEY_ESCAPE):
                self.history_cancel_owned = False
            external = self._external_position is not None
            if external:
                down, released = False, True
            if self.blocked:
                if native is None and not down:
                    self.blocked = False
                    self._sync_card_visibility()
                return
            if self.payload is None:
                payload = current_asset_payload(self.app)
                if payload is None:
                    return
                if self.begin(payload) is False:
                    return
            if self.app.should_exit() or self.app.is_closed():
                self.cancel()
                return
            if self._repositioning and self._reposition_valid is not None and not self._reposition_valid():
                self.cancel()
                return
            if getattr(getattr(self.app, "overlay_manager", None), "native_popup_active", False):
                handoff_age = imgui.get_frame_count() - self._closed_popup_frame
                if not (0 <= handoff_age <= 1 and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)):
                    self.cancel()
                    return
            if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False) or imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
                self.cancel()
                return
            # Native prompt targets consume their payload before this tick.
            if native is None and released and not external and not self.source_owner and not self._repositioning:
                self.blocked = True
                self._finish(True)
                return
            if self._repositioning and not self._reposition_armed:
                if not down:
                    self._reposition_armed = True
                released = False
            if not down and not released and not self._repositioning:
                self.cancel()
                return
            if self._minimum_motion is not None:
                origin, position = self._minimum_motion, imgui.get_mouse_pos()
                if (position[0] - origin[0]) ** 2 + (position[1] - origin[1]) ** 2 >= (6 * ui_unit(self.app.screen_scale)) ** 2:
                    self._minimum_motion = None
                elif released:
                    self.cancel()  # A stationary long press never imports.
                    return
                else:
                    return
            zones = getattr(self.app, "asset_drop_zones", None)
            if zones is not None:
                # OS paths reach Python after release. Never introduce a new,
                # invisible target under that drop point; existing open tools
                # and normal import targets remain available to OS file drops.
                if external or self._repositioning or not scene_targets:
                    zones.clear()
                else:
                    zones.draw(self.action_session)
            position = self._external_position if external else tuple(imgui.get_mouse_pos())
            if down and not self._repositioning:
                self._switch_tick(position)
            welcome = self.app.welcome_hub
            welcome_surface = welcome.visible and welcome.hit_test(position)
            # The welcome page is a start-creating destination. Never activate
            # an obscured reference/tool or replace an object behind its card.
            material = self.payload.media_kind == "material"
            targets = [] if welcome_surface or self._repositioning else [
                target for target in self.targets if target.contains(position) and (target.materials or not material)]
            library_only = external and any(item.source_list_id == "asset-library:external-drop" for item in iter_asset_payloads(self.payload))
            if library_only:
                targets = [target for target in targets if target.key.startswith(("asset-browser:", "asset-folder:"))]
            target = max(targets, key=lambda item: item.priority) if targets else None
            label, accepts = _T("Drop not supported"), False
            scene = None
            self._scene_placement = None
            self._scene_landing = None
            self._scene_replace = None
            self._scene_payload = None
            self._spin_allowed = False
            if target is not None:
                label, accepts = target.label, target.accepts
                self._draw_target(target)
            elif not library_only and scene_targets:
                scene = (self._scene_target(position, welcome_surface=welcome_surface, ignore_welcome=True)
                         if welcome.visible else self._scene_target(position))
                if scene is not None:
                    label, accepts = scene[0], scene[1]
            self._over_scene = scene is not None and not external
            self._publish_keys(accepts if self._over_scene else None)
            if not external:
                if scene is not None:
                    self._draw_scene_preview(position, label, accepts, scene[3])
                else:
                    self._draw_preview(position, label, accepts)
            if released:
                accepted = False
                try:
                    if target is not None and accepts:
                        valid = target.freeze() if target.freeze is not None else None
                        accepted = (self.resolve_for_drop(self.payload, target.on_drop, label=target.label, valid=valid)
                                    if target.prepare else target.on_drop(self.payload) is not False)
                    elif scene is not None and accepts:
                        done = self._reposition_done
                        accepted = self._schedule_scene_drop(self._scene_payload or self.payload, scene[2], scene[3],
                            on_done=done, keep_valid=self._reposition_valid) is not False
                        if accepted:
                            # The queue remains in placing until the scheduled handoff accepts it.
                            self._reposition_done = None
                except Exception:
                    logger.exception("Asset drop failed")
                    label = _T("Asset drop failed")
                if accepted and welcome.visible:
                    welcome.dismiss()
                if not accepted:
                    self.app.push_error_message(label)
                self.blocked = True
                self._finish(accepted, scene_drop=scene is not None)
        finally:
            self.targets.clear()
            self.panel_targets.clear()

    def _scene_target(
        self, position: tuple[float, float], *, welcome_surface: bool = False,
        ignore_welcome: bool = False,
    ) -> tuple[str, bool, tuple[int, int], str] | None:
        from ...utils.asset_transfer import scene_asset_payload
        from ...utils.move_event import ray_cast

        app = self.app
        context = app.context
        area, region = context.area, context.region
        if area is None or area.type != "VIEW_3D" or region is None or region.type != "WINDOW" or context.mode != "OBJECT":
            return None
        scale = max(float(app.screen_scale), 1e-6)
        x = position[0] * scale
        y = (app.screen_height - position[1]) * scale
        insets = get_chrome_insets()
        if not (insets.left <= x < region.width - insets.right and insets.bottom <= y < region.height - insets.top):
            return None
        mouse = (int(region.x + x), int(region.y + y))
        event = SimpleNamespace(type="LEFTMOUSE", value="RELEASE", mouse_x=mouse[0], mouse_y=mouse[1],
                                mouse_region_x=mouse[0] - region.x, mouse_region_y=mouse[1] - region.y)
        overlay = app.overlay_manager
        if (
            (not welcome_surface and self._external_position is None and imgui.is_window_hovered(imgui.HoveredFlags.ANY_WINDOW | imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM))
            or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)
            or overlay.native_popup_active or overlay.current_hit_test(position)
            or (not welcome_surface and (
                app.ui_surface_hit_test(event, ignore_welcome=True) if ignore_welcome else app.ui_surface_hit_test(event)
            ))
        ):
            return None
        if welcome_surface:
            if self._external_position is None:
                self._scene_placement = capture_scene_drop_placement(context, mouse, self.payload.media_kind)
            placeable, _skipped = scene_drop_batch(self.payload)
            accepts = placeable is not None
            self._scene_payload = placeable
            label = "Create resource group" if accepts and placeable.media_kind == "group" else "Create in scene"
            return (_T(label) if accepts else _T("Use a reference or attachment area for this asset"),
                    accepts, mouse, "")
        hit, location, normal, obj, world = ray_cast(context, event)
        obj = getattr(obj, "original", obj) if hit else None
        self._scene_placement = scene_drop_placement_from_ray(context, hit, location, normal, world,
                                                              target=obj, media_kind=self.payload.media_kind)
        self._scene_caption = ("", "accent", "", "")
        if self.payload.media_kind == "material" and not self.payload.items:
            if obj is not None and is_locked(obj):
                self._draw_object_outline(obj, False)
                self._scene_caption = ("", "accent", _T("Right-click it to unlock"), "locked")
                return _T("“{name}” is locked").format(name=locked_top(obj).name), False, mouse, obj.name
            if obj is None:
                # A texture task returns a textured model file: on open ground it lands as a new object.
                self._scene_caption = (_T("Create in scene"), "neutral", "", "")
                return _T("Drop to the ground"), True, mouse, ""
            accepts = obj.type == "MESH" and obj.library is None and obj.override_library is None
            self._draw_object_outline(obj, accepts, tone="replace")
            if accepts:
                detail = (_T("Same faces: material only; otherwise the textured model replaces it")
                          if self._material_replaces_model(context, obj) else "")
                self._scene_caption = (_T("Replace"), "warning", detail, "replace")
                return _T("Release to apply to “{name}”").format(name=obj.name), True, mouse, obj.name
            return _T("Drop a material onto a mesh"), False, mouse, ""
        if self._applies_seamless_texture(self.payload, obj):
            accepts = bool(editable_meshes((obj,)))
            self._draw_object_outline(obj, accepts, tone="support")
            self._scene_caption = (_T("Apply texture to this mesh"), "accent", _T("Tiles across every face · undoable"),
                                   "support")
            return (_T("Apply texture to this mesh") if accepts else _T("This mesh cannot be edited"),
                    accepts, mouse, obj.name)
        if obj is not None and _part_of(self.payload, obj):
            # A marker's crop pasted back onto the object it was taken from is never meant.
            self._draw_object_outline(obj, False)
            return _T("Cannot drop a part back onto the object it came from"), False, mouse, obj.name
        items = iter_asset_payloads(self.payload)
        if len(items) > 1 or self.payload.scene_objects or self.payload.model_structure == "group" or self.payload.media_kind == "group":
            placeable, skipped = scene_drop_batch(self.payload)
            accepts = placeable is not None
            self._scene_payload = placeable
            if not accepts:
                # Name the reason: nothing in this selection can be shown in the scene.
                return _T("Some assets cannot be placed in the scene"), False, mouse, ""
            label = "Create resource group" if placeable.media_kind == "group" else "Create in scene"
            self._scene_placement = self._turned(self._scene_placement)
            self._scene_landing = self._landing(self._scene_placement)
            self._scene_caption = self._spin_caption(self._scene_caption, None)
            if skipped:
                badge, tone, detail, outline = self._scene_caption
                note = _T("{count} assets cannot be placed in the scene and are skipped").format(count=skipped)
                self._scene_caption = (badge, tone, " · ".join(value for value in (detail, note) if value), outline)
            return _T(label), True, mouse, ""
        own = obj is not None and self.payload.scene_object == obj.name
        # An edited image always lands as a new board (``ops/asset_drop.py``), so Alt never replaces with it.
        if obj is not None and self._alt_held() and self.payload.source != IMAGE_EDIT_DOCUMENT_SOURCE:
            # Alt replaces the object under the pointer, whatever its kind; a locked one stays as it is.
            if is_locked(obj):
                self._draw_object_outline(obj, False)
                self._scene_caption = ("", "accent", _T("Right-click it to unlock"), "locked")
                return _T("“{name}” is locked").format(name=locked_top(obj).name), False, mouse, obj.name
            target_payload = scene_asset_payload(context, obj)
            kind = target_payload.media_kind if target_payload else "unsupported"
            accepts = (scene_drop_replaceable(self.payload.media_kind, kind) and obj.type in _REPLACEABLE_TYPES and not own
                       and self.payload.source != "reference_virtual"
                       and self.payload.source != "scene_empty" and self.payload.model_structure != "empty")
            if not accepts:
                self._draw_object_outline(obj, False)
                return _T("Drop not supported"), False, mouse, obj.name
            self._scene_caption = (_T("Replace"), "warning", _T("Keeps its place and orientation · undoable"), "replace")
            self._scene_replace = obj
            return _T("Replace “{name}”").format(name=obj.name), True, mouse, obj.name
        accepts = (scene_drop_compatible(self.payload.media_kind, None)
                   and self.payload.source != "reference_virtual"
                   and not own)
        if not accepts:
            if obj is not None:
                self._draw_object_outline(obj, False)
            return _T("Drop not supported"), False, mouse, ""
        placement = self._scene_placement = self._turned(self._scene_placement)
        hint = _T("Hold Alt to replace it")
        self._scene_landing = self._landing(placement)
        if obj is None:
            label = _T("Drop to the ground")
            self._scene_caption = (_T("Stay upright"), "neutral",
                                   _T("Move over an object to replace it") if self._alt_held() else "", "")
        elif placement is not None and placement.layer:
            label = _T("Layer in front of “{name}”").format(name=obj.name)
            self._scene_caption = (_T("New layer"), "accent", hint, "support")
        elif placement is not None and placement.stick:
            label = _T("Stick to “{name}”").format(name=obj.name)
            self._scene_caption = (_T("Follows surface"), "accent", hint, "support")
        elif placement is not None and placement.push:
            label = (_T("In front of “{name}”") if is_board_view(context.region_data)
                     else _T("On the floor in front of “{name}”")).format(name=obj.name)
            self._scene_caption = (_T("Stay upright"), "neutral", hint, "support")
        else:
            follows = placement is not None and placement.align_to_normal
            label = (_T("Put on “{name}”") if self.payload.media_kind in {"model", "splat"}
                     else _T("Stand on “{name}”")).format(name=obj.name)
            self._scene_caption = (_T("Follows surface") if follows else _T("Stay upright"),
                                   "accent" if follows else "neutral", hint, "support")
        self._scene_caption = self._spin_caption(self._scene_caption, obj)
        return label, True, mouse, ""

    def _turned(self, placement: SceneDropPlacement | None) -> SceneDropPlacement | None:
        """``placement`` with the wheel's turn when the landing can turn, and note whether it can.

        Layers, pictures stuck to a face and edited images facing the view keep the orientation their target gives.
        """
        self._spin_allowed = (placement is not None and placement.spins
                              and self.payload.source != IMAGE_EDIT_DOCUMENT_SOURCE)
        return placement.with_spin(self.spin) if self._spin_allowed else placement

    def _spin_caption(self, caption: tuple[str, str, str, str], obj: bpy.types.Object | None
                      ) -> tuple[str, str, str, str]:
        """The caption's detail line names the wheel's turn, or why the wheel cannot turn this landing."""
        badge, tone, detail, outline = caption
        if self._spin_allowed:
            degrees = round(math.degrees(self.spin))
            if degrees:
                detail = _T("Rotated {angle}°").format(angle=degrees)
        elif self._spun:
            # A layer or a stuck picture faces like the object under it; an edited image faces the view.
            placement = self._scene_placement
            if placement is not None and not placement.spins and obj is not None:
                detail = _T("Follows “{name}”; the wheel does not turn it").format(name=obj.name)
            else:
                detail = _T("Faces the view; the wheel does not turn it")
        return badge, tone, detail, outline

    def _publish_keys(self, accepts: bool | None) -> None:
        """The keys of a scene drag along the scene's bottom edge; ``accepts`` None clears them."""
        area = getattr(getattr(self.app, "context", None), "area", None)
        if accepts is None or area is None or self._scene_replace is not None:
            scene_hud.clear(None, _KEYS_OWNER)
            return
        keys: tuple[scene_hud.HudKey, ...] = ()
        if accepts and self._spin_allowed:
            keys = (scene_hud.HudKey((_T("Wheel"),), _T("Rotate"), active=self._spun),
                    scene_hud.HudKey(("Shift", _T("Wheel")), _T("Fine")))
        if self.payload is None or self.payload.media_kind != "material":
            keys += (scene_hud.HudKey(("Alt",), _T("Replace"), active=self._alt_held()),)
        keys += (scene_hud.HudKey(("Esc",), _T("Cancel")),)
        scene_hud.publish(self.app.context, scene_hud.SceneHud(_KEYS_OWNER, area.as_pointer(), keys), status=False)

    def _landing(self, placement: SceneDropPlacement | None) -> LandingPreview | None:
        """Where the dragged asset will land, from metadata only; None before a placement exists."""
        if placement is None:
            return None
        payload = self.payload
        if self._landing_size[0] is not payload:
            size = None
            if payload.media_kind in {"model", "splat"} and len(iter_asset_payloads(payload)) == 1:
                try:
                    size = model_size(payload)
                except (OSError, ReferenceError, ValueError):
                    logger.debug("Cannot measure the dragged model", exc_info=True)
            self._landing_size = (payload, size)
        aspect = self._landing_aspect() if payload.media_kind in {"image", "video"} else self.preview_aspect
        return landing_for(payload, placement, aspect, self._landing_size[1], turnable=self._spin_allowed)

    def _landing_picture(self) -> int:
        """The picture a landing quad shows: the drag's own image, else its rendered thumbnail once ready."""
        if self.tex_id:
            return self.tex_id
        return self._preview.picture(self.payload) if self._preview is not None and self.payload is not None else 0

    def _landing_aspect(self) -> float:
        texture = TexturePool.get_tex(self._landing_picture())
        return texture.width / max(texture.height, 1) if texture is not None else self.preview_aspect

    def _schedule_scene_drop(self, payload: AssetDragPayload, mouse: tuple[int, int], target_name: str,
                             *, on_done: Callable[[bool], None] | None = None,
                             keep_valid: Callable[[], bool] | None = None) -> bool:
        app = self.app
        scene, window, area, region = app.context.scene, app.context.window, app.context.area, app.context.region
        target = scene.objects.get(target_name) if target_name else None
        placement = self._scene_placement or capture_scene_drop_placement(app.context, mouse, payload.media_kind)
        epoch = self._source_epoch
        history = app.settings_panel._online_history if needs_asset_preparation(payload) else None
        account = history._current_account() if history is not None else None
        feedback = SceneDropFeedback(placement.location, count=sum(
            len(item.scene_objects) or 1 for item in iter_asset_leaves(payload)))
        self._pending_scene_drops.append(feedback)

        def source_valid() -> bool:
            try:
                return (not app.is_closed() and not app.should_exit() and self._source_epoch == epoch
                        and (history is None or history._current_account() == account)
                        and (keep_valid is None or keep_valid()))
            except (ReferenceError, RuntimeError):
                return False

        def valid() -> bool:
            try:
                return (source_valid() and app.context.scene == scene and window.scene == scene
                        and app.context.window == window and app.context.area == area and app.context.region == region
                        and (not target_name or (target is not None and scene.objects.get(target.name) == target)))
            except (ReferenceError, RuntimeError):
                return False

        feedback.visible = valid
        feedback.alive = source_valid
        if payload.media_kind == "material" and target is None:
            # A texture task's result is a textured model file; empty ground places it as a new object.
            feedback.done = True
            return self._schedule_scene_drop(material_model_payload(payload), mouse, "", on_done=on_done,
                                             keep_valid=keep_valid)
        if payload.media_kind == "material":
            replaces_model = self._material_replaces_model(app.context, target)
            handed_off: list[bool] = [False]

            def replace_model() -> bool:
                # Different faces cannot take the texture, so the textured model takes the object's place.
                handed_off[0] = True
                return self._schedule_scene_drop(material_model_payload(payload), mouse, target.name,
                                                 on_done=on_done, keep_valid=keep_valid)

            def apply_material(_context: bpy.types.Context) -> None:
                accepted = False
                try:
                    if valid() and target is not None:
                        accepted = app.refinement.apply_material_drop(
                            payload, target, fallback=replace_model if replaces_model else None)
                    elif source_valid():
                        app.push_warning_message(_T("The material drop target changed"))
                finally:
                    feedback.done = True
                    # The model replacement reports through ``on_done`` itself.
                    if on_done is not None and not handed_off[0]:
                        on_done(accepted)
            app.schedule_action(apply_material)
            return True
        if self._applies_seamless_texture(payload, target):
            def apply(context: bpy.types.Context) -> None:
                accepted = False
                try:
                    if valid() and target is not None:
                        accepted = apply_seamless_texture(app, (target,), payload.path, payload.label)
                finally:
                    feedback.done = True
                    if on_done is not None:
                        on_done(accepted)
            app.schedule_action(apply)
            return True

        def recover(prepared: AssetDragPayload, done: Callable[[bool], None]) -> bool:
            return source_valid() and self.start_reposition(prepared, done, keep_valid=source_valid)

        def retain(prepared: AssetDragPayload) -> None:
            feedback.done = True
            if on_done is not None:
                on_done(False)
            elif source_valid():
                self.preparations.retain_prepared(prepared, label="Prepare assets for scene",
                    recover=recover, keep_valid=source_valid)

        def ready(prepared: AssetDragPayload) -> bool:
            if not valid():
                feedback.done = True
                return False

            def drop(context: bpy.types.Context, resolved: AssetDragPayload = prepared) -> None:
                if not valid():
                    retain(resolved)
                    return
                accepted = False
                try:
                    with context.temp_override(window=window, area=area, region=region):
                        result = bpy.ops.bas.drop_asset(
                            "INVOKE_DEFAULT", True, payload_json=resolved.to_bytes().decode("utf-8"),
                            mouse_position=mouse, target_name=target.name if target is not None else "",
                            placement_json=placement.to_json(),
                        )
                    accepted = bool({"FINISHED", "RUNNING_MODAL"}.intersection(result))
                    if not accepted:
                        retain(resolved)
                        app.push_error_message(_T("Asset drop failed"))
                except Exception:
                    logger.exception("Scene asset drop failed")
                    retain(resolved)
                    app.push_error_message(_T("Asset drop failed"))
                finally:
                    feedback.done = True
                    if accepted and on_done is not None:
                        on_done(True)

            def failed(_error: Exception) -> None:
                retain(prepared)
                app.push_error_message(_T("Video preview is unavailable"))

            if any(item.media_kind == "video" for item in iter_asset_leaves(prepared)):
                prepare_video_payloads_async(app, prepared, drop, valid=source_valid, on_error=failed,
                                            on_cancel=lambda: retain(prepared))
            else:
                app.schedule_action(drop)
            return True

        if needs_asset_preparation(payload):
            try:
                accepted = self.preparations.submit(payload, ready, label="Prepare assets for scene",
                    valid=valid, recover=recover, keep_valid=source_valid)
                feedback.preparation = next((record for record in self.preparations.records.values()
                                             if record.ready is ready), None)
                return accepted
            except Exception:
                feedback.done = True
                raise
        if not ready(payload):
            retain(payload)
        return True

    def _draw_target(self, target):
        color = get_theme().palette.accent if target.accepts else get_theme().palette.danger
        imgui.get_foreground_draw_list().add_rect(target.pmin, target.pmax, imgui.get_color_u32(color), 6.0, thickness=2.0)

    def _draw_object_outline(self, obj, accepts, *, tone=""):
        """``tone`` "replace" marks a replacement target; "support" marks the landing surface."""
        rect = scene_object_screen_rect(self.app, obj)
        if rect is None:
            return
        palette = get_theme().palette
        if not accepts:
            color, thickness = palette.danger, 2.0
        elif tone == "replace":
            color, thickness = palette.warning, 3.0
        elif tone == "support":
            color, thickness = (*palette.accent[:3], .45), 1.5
        else:
            color, thickness = palette.accent, 2.0
        imgui.get_foreground_draw_list().add_rect(*rect, imgui.get_color_u32(color), 4.0, thickness=thickness)

    def _draw_scene_preview(
        self, position: tuple[float, float], label: str, accepts: bool, target_name: str,
    ) -> None:
        point = (project_scene_drop_location(self.app, self._scene_placement.location)
                 if self._scene_placement is not None else position)
        # Only a picture landing shows an image; other landings never request one.
        picture = self._landing_picture() if self._scene_landing is not None and self._scene_landing.quad else 0
        landing, anchor = (project_landing(self.app, self._scene_landing, texture=picture,
                                           replace=self._scene_replace) if accepts else (None, None))
        if landing is not None:
            # The landing preview replaces the marker: a ring on the surface, the size box or picture, and guides.
            draw_scene_landing(imgui.get_foreground_draw_list(), landing, unit=ui_unit(self.app.screen_scale))
            point = anchor or point
        if point is None:
            return
        state = (SceneDropIndicatorState.BLOCKED if not accepts else
                 SceneDropIndicatorState.REPLACE if target_name else SceneDropIndicatorState.CREATE)
        count = sum(len(item.scene_objects) or 1 for item in iter_asset_leaves(self._scene_payload or self.payload))
        if self.payload.media_kind == "group" and not self.payload.group_items:
            count = self._preview.resource_count(self.payload) if self._preview is not None else None
        # A blocked drop says nothing more, except over a locked object: how to unlock it.
        badge, badge_tone, guidance, _outline = (self._scene_caption if accepts or self._scene_caption[3] == "locked"
                                                 else ("", "accent", "", ""))
        detail = " · ".join(value for value in self.preview_feedback if value) or guidance
        avoid = tuple(scene_drop_indicator_obstacles(self.app))
        if landing is not None and len(landing.front) == 3:
            # The caption never covers the front marker that shows where the turned asset faces.
            xs, ys = [corner[0] for corner in landing.front], [corner[1] for corner in landing.front]
            avoid += ((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)),)
        draw_scene_drop_indicator(imgui.get_foreground_draw_list(), point, (0.0, 0.0),
            (self.app.screen_width, self.app.screen_height),
            SceneDropIndicatorSpec(label, state, count, detail, badge=badge, badge_tone=badge_tone),
            unit=ui_unit(self.app.screen_scale), avoid=avoid, marker=landing is None)

    def _draw_preview(self, position: tuple[float, float], label: str, accepts: bool) -> None:
        dl = imgui.get_foreground_draw_list()
        theme = get_theme()
        palette = theme.palette
        unit = ui_unit(self.app.screen_scale)
        items = iter_asset_payloads(self.payload)
        shown = items[:3]
        total = sum(len(item.scene_objects) or 1 for item in iter_asset_leaves(self.payload))
        model_count = sum(len(item.scene_objects) for item in items if item.scene_objects)
        title = self.payload.label or self.payload.scene_object or _T(self.payload.media_kind.title())
        if self.payload.media_kind == "group" and not self.payload.items:
            counter = getattr(self._preview, "resource_count", None)
            total = counter(self.payload) if callable(counter) else total if self.payload.group_items else None
            title = _T("Resource group")
        elif len(items) > 1:
            title = _T("Drag %d assets") % len(items)
        elif model_count:
            title = _T("Model group (%d objects)") % model_count
        elif self.payload.model_structure == "empty" or self.payload.source == "scene_empty":
            title = _T("Empty node: {name}").format(name=self.payload.label or self.payload.scene_object)
        status = ""
        preview_status = getattr(self._preview, "status", None)
        if callable(preview_status):
            statuses = tuple(preview_status(item) for item in shown)
            if "loading" in statuses:
                status = _T("Loading preview...")
            elif "unavailable" in statuses:
                status = _T("Preview unavailable")
        feedback_title, feedback_detail = self.preview_feedback
        feedback_lines: list[str] = []
        if feedback_title:
            title, status = feedback_title, feedback_detail
            text_width = max(unit, min(268.0 * unit, self.app.screen_width - 16.0 * unit) - 28.0 * unit)
            imgui.push_font(imgui.get_font(), 18 * unit)
            try:
                for reason in feedback_detail.split(" · "):
                    joined = f"{feedback_lines[-1]} · {reason}" if feedback_lines else reason
                    if feedback_lines and imgui.calc_text_size(joined)[0] <= text_width:
                        feedback_lines[-1] = joined
                    else:
                        feedback_lines.append(reason)
            finally:
                imgui.pop_font()
        # Content may finish loading during the gesture; reserve its geometry
        # independently from texture availability or the destination label.
        count = len(shown)
        inset, gap = 6.0 * unit, 8.0 * unit
        offset_x, offset_y = 12.0 * unit, 8.0 * unit
        footer_height = (88.0 + 23.0 * max(0, len(feedback_lines) - 1)) * unit
        side = min(80.0 * unit,
                   max(96.0 * unit, self.app.screen_width - 16.0 * unit - inset * 2 - max(0, count - 1) * offset_x),
                   max(96.0 * unit, self.app.screen_height - 16.0 * unit - footer_height - gap - inset * 2 - max(0, count - 1) * offset_y))
        stack_width = side + inset * 2 + max(0, count - 1) * offset_x
        stack_height = side + inset * 2 + max(0, count - 1) * offset_y
        width = max(stack_width, min(268.0 * unit, max(unit, self.app.screen_width - 16.0 * unit)))
        full_extent = (width, stack_height + gap + footer_height)
        compact_side = 80.0 * unit
        compact_extent = (max(180.0 * unit, min(268.0 * unit, self.app.screen_width - 16.0 * unit)),
                          compact_side + inset * 2)
        thumbnail_edge = min(76.0 * unit, max(1.0, self.app.screen_width - 16.0 * unit),
                             max(1.0, self.app.screen_height - 16.0 * unit))
        docks = self.app.asset_drop_zones
        obstacles = tuple(docks.preview_avoid_rects) if docks is not None else ()
        obstacles += tuple(self.app.action_cards.rects)
        layout = self._preview_layout
        x, y = layout.resolve_preview(position, full_extent, compact_extent,
                                       (thumbnail_edge, thumbnail_edge),
                                       (self.app.screen_width, self.app.screen_height), obstacles,
                                       now=imgui.get_time(), unit=unit, compact_only=not bool(feedback_title))
        width, height = layout.extent

        def draw_images(item: AssetDragPayload, left: float, top: float, image_side: float) -> None:
            covers = self._preview.covers(item) if self._preview is not None else (self.tex_id,)
            image_flags = self._preview.cover_image_flags(item) if self._preview is not None else (True,)
            cell_gap = min(4.0 * unit, image_side * .1)
            half = (image_side - cell_gap) * .5
            cells = ((left, top, image_side, image_side),) if len(covers) <= 1 else (
                (left, top, half, image_side),
                (left + half + cell_gap, top, half, image_side if len(covers) == 2 else half),
                (left + half + cell_gap, top + half + cell_gap, half, half),
            )
            for icon, actual_image, (cx, cy, cw, ch) in zip(covers, image_flags, cells):
                if not icon:
                    continue
                texture = TexturePool.get_tex(icon)
                aspect = texture.width / max(texture.height, 1) if texture else 1.0
                image_width, image_height = min(cw, ch * aspect), min(ch, cw / max(aspect, 1e-6))
                if not actual_image:
                    image_width *= .4
                    image_height *= .4
                dl.add_image_rounded(icon, (cx + (cw - image_width) / 2, cy + (ch - image_height) / 2),
                                     (cx + (cw + image_width) / 2, cy + (ch + image_height) / 2),
                                     (0, 0), (1, 1), imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)),
                                     min(6.0 * unit, image_side * .1))

        imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * layout.opacity)
        try:
            if layout.compact:
                draw_framed_surface(dl, (x, y), (x + width, y + height),
                                    theme=theme, unit=unit, rounding=12 * unit)
                padding = min(inset, min(width, height) * .15)
                image_side = min(compact_side, min(width, height) - padding * 2)
                if shown:
                    draw_images(shown[0], x + padding, y + padding, image_side)
                if total is not None and total > 1 and image_side >= 36 * unit:
                    imgui.push_font(imgui.get_font(), 18 * unit)
                    try:
                        badge_width = min(image_side, max(26 * unit, imgui.calc_text_size(str(total))[0] + 12 * unit))
                        draw_chip(dl, (x + padding + image_side - badge_width, y + padding + image_side - 22 * unit),
                                  (x + padding + image_side, y + padding + image_side),
                                  str(total), theme=theme, unit=unit, color=palette.text_muted)
                    finally:
                        imgui.pop_font()
                if not layout.thumbnail_only:
                    left, right = x + padding + image_side + gap, x + width - inset
                    scene_label(dl, (left, y + 6 * unit), (right, y + 30 * unit), title,
                                color=palette.text, unit=unit, size=18)
                    scene_label(dl, (left, y + 32 * unit), (right, y + 57 * unit), label,
                                color=palette.accent if accepts else palette.danger, unit=unit, size=18)
                    if status:
                        scene_label(dl, (left, y + 59 * unit), (right, y + 83 * unit), status,
                                    color=palette.text_muted, unit=unit, size=18)
                return
            for index in reversed(range(count)):
                left, top = x + index * offset_x, y + index * offset_y
                draw_framed_surface(dl, (left, top), (left + side + inset * 2, top + side + inset * 2),
                                    theme=theme, unit=unit, rounding=12 * unit)
                draw_images(shown[index], left + inset, top + inset, side)
            y += stack_height + gap
            draw_framed_surface(dl, (x, y), (x + width, y + footer_height),
                                theme=theme, unit=unit, rounding=12 * unit)
            imgui.push_font(imgui.get_font(), 18 * unit)
            try:
                right = x + width - 14 * unit
                if total is not None and total > 1 and not feedback_title:
                    badge_width = max(26 * unit, imgui.calc_text_size(str(total))[0] + 12 * unit)
                    draw_chip(dl, (right - badge_width, y + 10 * unit), (right, y + 32 * unit),
                              str(total), theme=theme, unit=unit, color=palette.text_muted)
                    right -= badge_width + 8 * unit
                scene_label(dl, (x + 14 * unit, y + 9 * unit), (right, y + 32 * unit), title,
                            color=palette.text, unit=unit, size=18)
                scene_label(dl, (x + 14 * unit, y + 34 * unit),
                            (x + width - 14 * unit, y + 57 * unit), label,
                            color=palette.accent if accepts else palette.danger, unit=unit, size=18)
                for line_index, status_line in enumerate(feedback_lines or ((status,) if status else ())):
                    line_offset = line_index * 23 * unit
                    scene_label(dl, (x + 14 * unit, y + 56 * unit + line_offset),
                                (x + width - 14 * unit, y + 79 * unit + line_offset), status_line,
                                color=palette.text_muted, unit=unit, size=18)
            finally:
                imgui.pop_font()
        finally:
            imgui.pop_style_var()


def _part_of(payload: AssetDragPayload, obj: bpy.types.Object) -> bool:
    """Whether a dragged local part (a marker's crop) was taken from ``obj``."""
    object_id = obj.get(OBJECT_ID_PROP)
    for item in iter_asset_leaves(payload):
        reference = item.local_reference
        if item.source != "local_reference" or not reference:
            continue
        source_id = reference.get("source_object_id")
        if (source_id and source_id == object_id) or (not source_id and reference.get("source_object") == obj.name):
            return True
    return False


def asset_drag_preview_position(position: tuple[float, float], extent: tuple[float, float],
                                viewport: tuple[float, float], *,
                                avoid: tuple[tuple[float, float, float, float], ...] = (),
                                layout: AssetDragPreviewLayout | None = None, now: float = 0.0,
                                unit: float = 1.0) -> tuple[float, float]:
    """Follow the pointer; component/Dock rectangles no longer change sides.

    ``avoid`` remains accepted for older callers. Only the real viewport can
    change the direction retained by a drag's ``layout`` instance.
    """
    return (layout if layout is not None else AssetDragPreviewLayout()).resolve(
        position, extent, viewport, now=now, unit=unit)


def scene_object_screen_rect(app, obj, *, origin_anchor=False):
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from mathutils import Vector

    region = app.context.region
    rv3d = app.context.region_data
    if region is None or rv3d is None:
        return None
    scale = max(float(app.screen_scale), 1e-6)
    if origin_anchor:
        origin = location_3d_to_region_2d(region, rv3d, obj.matrix_world.translation)
        if origin is not None and 0 <= origin.x < region.width and 0 <= origin.y < region.height:
            cx, cy = origin.x / scale, app.screen_height - origin.y / scale
            return ((cx - 16, cy - 16), (cx + 16, cy + 16))
    geometry = [obj]
    if obj.type in {"EMPTY", "ARMATURE"}:
        geometry = [child for child in obj.children_recursive if child.type in {"MESH", "CURVE", "SURFACE", "FONT", "META"}]
    points = [location_3d_to_region_2d(region, rv3d, child.matrix_world @ Vector(corner))
              for child in geometry for corner in child.bound_box]
    points = [p for p in points if p is not None]
    if not points:
        # Nodes without geometry keep a fixed-size origin anchor.
        origin = location_3d_to_region_2d(region, rv3d, obj.matrix_world.translation)
        if origin is None:
            return None
        scale = max(float(app.screen_scale), 1e-6)
        cx = origin.x / scale
        cy = app.screen_height - origin.y / scale
        half = 16.0
        return ((cx - half, cy - half), (cx + half, cy + half))
    scale = max(float(app.screen_scale), 1e-6)
    return (
        (min(p.x for p in points) / scale, app.screen_height - max(p.y for p in points) / scale),
        (max(p.x for p in points) / scale, app.screen_height - min(p.y for p in points) / scale),
    )


def scene_asset_handle_position(rect, safe_rect, blockers=(), hit_test=None, *, size=(38.0, 38.0),
                                gap=8.0, outside_first=False):
    """Place the fixed-size handle beside a visible, unobscured object area."""
    width, height = size
    sx1, sy1, sx2, sy2 = safe_rect
    if sx2 - sx1 < width or sy2 - sy1 < height:
        return None
    (x1, y1), (x2, y2) = rect
    visible = (max(x1, sx1), max(y1, sy1), min(max(x2, x1 + 1), sx2), min(max(y2, y1 + 1), sy2))
    if visible[0] >= visible[2] or visible[1] >= visible[3]:
        return None
    fragments = [visible]
    # Subtract UI rectangles so a fully covered object cannot acquire a handle
    # in unrelated empty space beside the panel covering it.
    for bx1, by1, bx2, by2 in blockers:
        remaining = []
        for fx1, fy1, fx2, fy2 in fragments:
            ix1, iy1, ix2, iy2 = max(fx1, bx1), max(fy1, by1), min(fx2, bx2), min(fy2, by2)
            if ix1 >= ix2 or iy1 >= iy2:
                remaining.append((fx1, fy1, fx2, fy2))
                continue
            for fragment in (
                (fx1, fy1, fx2, iy1), (fx1, iy2, fx2, fy2),
                (fx1, iy1, ix1, iy2), (ix2, iy1, fx2, iy2),
            ):
                if fragment[0] < fragment[2] and fragment[1] < fragment[3]:
                    remaining.append(fragment)
        fragments = remaining
        if not fragments:
            return None
    preferred = (min(max(x2 + gap, sx1), sx2 - width), min(max(y1, sy1), sy2 - height))
    # Each surface hit test walks every UI owner, and edge clamping collapses
    # many candidates onto the same spot. Rank first, test each position once,
    # and stop at the nearest clear one: the first in candidate order among
    # equally near positions, exactly as a full scan would choose.
    candidates = {}
    for fx1, fy1, fx2, fy2 in fragments:
        for px, py in (
            (fx2 + gap, fy1), (fx2 - width, fy1),
            (fx1 - width - gap, fy1), (fx1, fy1),
            (fx2 - width, fy2 - height), (fx1, fy2 - height),
            # At larger UI scales the full rail can fit between header and
            # hand only after a small vertical shift, rather than a full jump.
            (fx2 + gap, fy1 - height * .25), (fx1 - width - gap, fy1 - height * .25),
            (fx2 + gap, fy1 - height * .5), (fx1 - width - gap, fy1 - height * .5),
            # Near the lower viewport edge the hand/role controls can cover
            # every side-aligned candidate. Keep the rail adjacent and visible
            # by also considering space above and below the visible fragment.
            (fx2 + gap, fy1 - height - gap), (fx1 - width - gap, fy1 - height - gap),
            (fx2 - width, fy1 - height - gap), (fx1, fy1 - height - gap),
            (fx2 + gap, fy2 + gap), (fx1 - width - gap, fy2 + gap),
            (fx2 + gap, fy1 - height * 1.5 - gap), (fx1 - width - gap, fy1 - height * 1.5 - gap),
            (fx2 + gap, fy1 - height * 2 - gap), (fx1 - width - gap, fy1 - height * 2 - gap),
        ):
            px, py = min(max(px, sx1), sx2 - width), min(max(py, sy1), sy2 - height)
            distance = (px - preferred[0]) ** 2 + (py - preferred[1]) ** 2
            if outside_first and px < x2 and px + width > x1 and py < y2 and py + height > y1:
                distance += (sx2 - sx1 + sy2 - sy1) ** 2
            candidates.setdefault((px, py), (distance, len(candidates)))
    for px, py in sorted(candidates, key=candidates.__getitem__):
        if any(px < bx2 and px + width > bx1 and py < by2 and py + height > by1
               for bx1, by1, bx2, by2 in blockers):
            continue
        if hit_test is not None and any(
            hit_test((px + dx, py + dy))
            for dx in (1.0, width * 0.5, width - 1.0)
            for dy in (1.0, height * 0.5, height - 1.0)
        ):
            continue
        return (px, py)
    return None


def _scene_handle_position(app, rect, *, size=(38.0, 38.0), gap=8.0, outside_first=False):
    scale = max(float(app.screen_scale), 1e-6)
    insets = get_chrome_insets()
    safe = (insets.left / scale + 4, insets.top / scale + 4,
            app.screen_width - insets.right / scale - 4,
            app.screen_height - insets.bottom / scale - 4)
    blockers = []
    header = getattr(app, "_os_header_rect", None)
    if header is not None:
        hx, hy, hw, hh = header
        if hw > 0 and hh > 0:
            blockers.append((hx, hy, hx + hw, hy + hh))
    for owner, attribute in (
        ("studio_shell", "win_rect"), ("history_panel", "window_rect"),
        ("sidebar_panel", "win_rect"), ("user_status_bar", "window_rect"),
    ):
        bounds = getattr(getattr(app, owner, None), attribute, None)
        if bounds is not None:
            x, y, width, height = bounds
            if width > 0 and height > 0:
                blockers.append((x, y, x + width, y + height))
    # A taller rail's corner/midpoint probes can skip a thin card strip.
    # Use its published rectangles so no button lands behind an action card.
    cards = app.__dict__.get("action_cards")
    if cards is not None:
        blockers.extend((x, y, x + width, y + height) for x, y, width, height in cards.rects)
    region = app.context.region
    # The transform tool's handles stay reachable: the rail never sits on the ring, arrow, squares or bars.
    area = app.context.area
    if area is not None and region is not None:
        for x, y, width, height in (handle_screen.to_studio(box, region.height, scale)
                                    for box in handle_screen.boxes(area.as_pointer())):
            blockers.append((x, y, x + width, y + height))
    event = SimpleNamespace(type="MOUSEMOVE", value="NOTHING")
    surface_hit_test = getattr(app, "scene_handle_surface_hit_test", app.ui_surface_hit_test)

    def hit_test(point):
        event.mouse_region_x = point[0] * scale
        event.mouse_region_y = (app.screen_height - point[1]) * scale
        event.mouse_x = region.x + event.mouse_region_x
        event.mouse_y = region.y + event.mouse_region_y
        return surface_hit_test(event)

    return scene_asset_handle_position(rect, safe, blockers, hit_test, size=size,
                                       gap=gap, outside_first=outside_first)


# Each placement probes up to nine surface hit tests per candidate. While the
# selection, panels and viewport are unchanged the answer is reused briefly;
# surfaces without published geometry (popups, cards) repel within this TTL.
_SCENE_HANDLE_POSITION_TTL = 0.12


def _cached_scene_handle_position(app, rect, *, size, gap, outside_first):
    cards = app.__dict__.get("action_cards")
    area = app.context.area
    key = (
        rect, size, gap, outside_first, app.screen_width, app.screen_height, app.screen_scale,
        getattr(app, "_os_header_rect", None),
        tuple(cards.rects) if cards is not None else (),
        handle_screen.boxes(area.as_pointer()) if area is not None else (),
        *(getattr(getattr(app, owner, None), attribute, None) for owner, attribute in (
            ("studio_shell", "win_rect"), ("history_panel", "window_rect"),
            ("sidebar_panel", "win_rect"), ("user_status_bar", "window_rect"),
        )),
    )
    now = imgui.get_time()
    cache = app.__dict__.setdefault("_scene_handle_position_cache", {})
    cached = cache.get(key)
    if cached is not None and 0.0 <= now - cached[0] < _SCENE_HANDLE_POSITION_TTL:
        return cached[1]
    position = _scene_handle_position(app, rect, size=size, gap=gap, outside_first=outside_first)
    if len(cache) > 8:
        cache.clear()
    cache[key] = (now, position)
    return position


def scene_asset_drag_roots(selected, active, describe):
    """Skip geometry already carried by a model ancestor; retain independent media."""
    described = {candidate: describe(candidate) for candidate in selected}
    model_ids = {candidate.as_pointer() for candidate, payload in described.items()
                 if payload is not None and payload.media_kind in {"model", "group"}}
    roots = []
    for candidate in selected:
        payload = described[candidate]
        if payload is None:
            continue
        parent = candidate.parent
        while parent is not None and parent.as_pointer() not in model_ids:
            parent = parent.parent
        parent_payload = described.get(parent)
        if parent is None or (parent_payload.media_kind != "group" and payload.media_kind != "model" and candidate.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}):
            roots.append(candidate)
    roots.sort(key=lambda candidate: (candidate != active, candidate.name))
    return [(candidate, described[candidate]) for candidate in roots]


def scene_asset_drag_values(selected, active, describe, *, include_selected=True):
    """Resolve the payload set at drag start, with an explicit group gesture."""
    if include_selected:
        return scene_asset_drag_roots(selected, active, describe)
    payload = describe(active)
    return [(active, payload)] if payload is not None else []


def _draw_count_badge(dl: imgui.DrawList, lo: tuple[float, float], hi: tuple[float, float],
                      count: int, theme: Theme, unit: float) -> None:
    """The corner count shared by rail buttons; 100 and more read 99+."""
    imgui.push_font(imgui.get_font(), 14 * unit)
    try:
        label = str(count) if count < 100 else "99+"
        # Insetting the count 3 units a side leaves it 1 unit of slack in this
        # width, so the chip never ellipsizes it at any interface scale.
        badge_width = max(17 * unit, imgui.calc_text_size(label)[0] + 7 * unit)
        right, top = hi[0] - 1 * unit, lo[1] + 1 * unit
        draw_chip(dl, (right - badge_width, top), (right, top + 17 * unit),
                  label, theme=theme, unit=unit, color=theme.palette.text, pad=3)
    finally:
        imgui.pop_font()


def rail_outer_side(rail: tuple[tuple[float, float], tuple[float, float]],
                    target: tuple[tuple[float, float], tuple[float, float]], horizontal: bool) -> str:
    """The rail side facing away from its object, where help and menus open."""
    (rx0, ry0), (rx1, ry1) = rail
    (tx0, ty0), (tx1, ty1) = target
    if horizontal:
        return "BELOW" if ry0 + ry1 >= ty0 + ty1 else "ABOVE"
    return "RIGHT" if rx0 + rx1 >= tx0 + tx1 else "LEFT"


_LOCAL_RECOGNITION_MENU = "##SceneLocalRecognitionMenu"
_RAIL_MENU = "##SceneRailPlacement"
# Distance between the object and its rail, in design pixels (preference ``scene_rail_gap_px``).
RAIL_GAP_DEFAULT, RAIL_GAP_MIN, RAIL_GAP_MAX = 24.0, 12.0, 240.0


def rail_gap_px() -> float:
    """The saved distance between the object and its rail, in design pixels."""
    return max(RAIL_GAP_MIN, min(RAIL_GAP_MAX, float(get_pref().scene_rail_gap_px)))


def _rail_pinned_fraction(app: AIStudio) -> tuple[float, float] | None:
    """The rail's pinned top-left as viewport fractions, or ``None`` while it follows the object."""
    if app._scene_rail_pin_pending:
        return app._scene_rail_pin
    return app.agent_panel.service.config.object_controls_settings()["position"]


def _clamp_rail_position(app: AIStudio, position: tuple[float, float],
                         size: tuple[float, float]) -> tuple[float, float]:
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    return (max(safe.x_min, min(position[0], safe.x_max - size[0])),
            max(safe.y_min, min(position[1], safe.y_max - size[1])))


def _store_rail_pin(app: AIStudio, fraction: tuple[float, float] | None) -> None:
    """Persist a pinned fraction (``None`` follows the object); the rail shows it until the write lands."""
    app._scene_rail_pin_pending, app._scene_rail_pin = True, fraction

    def store(_context: bpy.types.Context) -> None:
        try:
            app.agent_panel.service.config.set_object_controls_position(fraction)
        except (OSError, ValueError) as error:
            app.push_error_message(str(error))
        finally:
            # A newer drag may have queued another pin; only the latest write releases the override.
            if app._scene_rail_pin == fraction:
                app._scene_rail_pin_pending, app._scene_rail_pin = False, None
    app.schedule_action(store)


def _rail_move_grip(app: AIStudio, surface: tuple[tuple[float, float], tuple[float, float]],
                    size: tuple[float, float], unit: float) -> tuple[bool, bool]:
    """Bottom corner grips: dragging pins the rail where it is dropped, a double-click follows the object again.

    Submitted before the buttons so each owns the frame corner it shares with the first or
    last button's rounded corner; returns ``(hovered, active)`` for ``draw_corner_grip``.
    """
    cursor = imgui.get_cursor_screen_pos()
    mouse = tuple(imgui.get_mouse_pos())
    hovered = active = False
    for left in (False, True):
        lo, hi = corner_grip_rect(*surface, unit=unit, left=left)
        imgui.set_cursor_screen_pos(lo)
        imgui.invisible_button("##SceneRailMoveLeft" if left else "##SceneRailMove", (hi[0] - lo[0], hi[1] - lo[1]))
        hovered, active = hovered or imgui.is_item_hovered(), active or imgui.is_item_active()
        # The tooltip reads the item just submitted, so each corner asks for it right after its own button.
        if not imgui.is_item_active() and not asset_drag_active(app):
            draw_item_tooltip(app, _T("Drag to move the toolbar"), (_T("Double-click to follow the object again"),),
                              hover_key="scene:rail:move")
        if imgui.is_item_activated():
            app._scene_rail_move = (surface[0], mouse)
        if imgui.is_item_deactivated():
            move, live = app._scene_rail_move, app._scene_rail_live_position
            app._scene_rail_move, app._scene_rail_live_position = None, None
            # A plain click (or the first click of a double-click) leaves the rail where it is.
            if move is not None and live is not None and live != tuple(move[0]):
                width, height = max(1.0, float(app.screen_width)), max(1.0, float(app.screen_height))
                _store_rail_pin(app, (min(1.0, max(0.0, live[0] / width)), min(1.0, max(0.0, live[1] / height))))
    if active and app._scene_rail_move is not None:
        origin, pressed = app._scene_rail_move
        app._scene_rail_live_position = _clamp_rail_position(
            app, (origin[0] + mouse[0] - pressed[0], origin[1] + mouse[1] - pressed[1]), size)
    if hovered and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
        app._scene_rail_move, app._scene_rail_live_position = None, None
        _store_rail_pin(app, None)
    if hovered or active:
        imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_ALL)
    # The buttons continue from the window's content cursor, never from the drag origin.
    imgui.set_cursor_screen_pos(cursor)
    return hovered, active


def _draw_rail_menu(app: AIStudio, payload: AssetDragPayload | None,
                    anchor: tuple[tuple[float, float], tuple[float, float]], side: str, unit: float) -> None:
    """Right-click menu of the drag handle, beside the rail like the Local recognition menu.

    The rail keeps its place while the menu is open, so a changed distance
    applies when it closes and the slider never moves under the pointer.
    Without a payload (a selection over the drag limit) the library row is unavailable.
    """
    if not imgui.is_popup_open(_RAIL_MENU):
        return
    library, gap_label = _T("Add to asset library"), _T("Control spacing")
    slider_size = menu_slider_row_size(gap_label, f"{RAIL_GAP_MAX:.0f} px", unit=unit)
    pad, row_height, spacing = 6 * unit, 40 * unit, 4 * unit
    width = max(slider_size[0], scene_button_width(library, unit=unit, label_size=16, icon=True))
    size = (width + pad * 2, row_height + 3 * unit + slider_size[1] + spacing * 2 + pad * 2)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    position, _side = place_hover_overlay(anchor, size, safe, preferred=side, align="LEFT", gap=8 * unit)
    imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (spacing, spacing))
    try:
        if not imgui.begin_popup(_RAIL_MENU, imgui.WindowFlags.NO_BACKGROUND):
            return
        try:
            x, y = imgui.get_window_pos()
            draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + size[0], y + size[1]),
                                theme=get_theme(), unit=unit, rounding=14 * unit)
            if scene_button("##SceneAddToLibrary", library, icon=material_icon("library_add"), kind="row",
                            size=(width, row_height), unit=unit, label_size=16, enabled=payload is not None):
                app.settings_panel._history_window.browser.import_job.start_payloads(payload)
                imgui.close_current_popup()
            draw_menu_separator(width, unit)
            gap = draw_menu_slider_row(
                "##SceneRailGap", gap_label, rail_gap_px(), minimum=RAIL_GAP_MIN, maximum=RAIL_GAP_MAX,
                default=RAIL_GAP_DEFAULT, width=width, unit=unit, icon=material_icon("gap_beside"),
                reset_tip=_T("Restore default: {value}").format(value=f"{RAIL_GAP_DEFAULT:.0f} px"))
            if gap is not None:
                get_pref().scene_rail_gap_px = gap
            if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                imgui.close_current_popup()
        finally:
            imgui.end_popup()
    finally:
        imgui.pop_style_var(2)


def _draw_local_recognition_menu(app: AIStudio, anchor: tuple[tuple[float, float], tuple[float, float]], side: str,
                                 unit: float, marker_count: int, clear_markers: Callable[[], None]) -> None:
    """Right-click menu of the Local recognition button; clearing appears only with markers."""
    if not imgui.is_popup_open(_LOCAL_RECOGNITION_MENU):
        return
    rows = [("discover", _T("Auto-discover parts"), "material_symbols/auto_awesome",
             "AI finds parts you can reference; usage is billed by the provider", False),
            ("settings", _T("Recognition settings…"), "material_symbols/tune",
             "Open Settings → Smart recognition", False)]
    if marker_count:
        rows.append(("clear", _T("Clear {count} markers on this object").format(count=marker_count),
                     "material_symbols/delete", "Removes the markers; the toast offers Undo", True))
    # The global switch the discovery panel's menu and Settings also show; it can change before sampling.
    settings = app.local_references.recognition.settings.read()
    insert = settings.auto_insert
    insert_label, insert_detail = _T("Add recognition results to the chat"), _T("Global · shared by sampling and discovery")
    insert_size = switch_menu_row_size(insert_label, insert_detail, unit=unit)
    # The same choice as the viewport Display menu: part cards around the object, or names on it.
    cards = settings.marker_display == "cards"
    cards_label, cards_detail = _T("Part cards around objects"), _T("Off: names on the object")
    cards_size = switch_menu_row_size(cards_label, cards_detail, unit=unit)
    pad, row_height = 6 * unit, 40 * unit
    width = max(insert_size[0], cards_size[0], *(scene_button_width(label, unit=unit, label_size=16, icon=True)
                                                 for _key, label, *_rest in rows))
    size = (width + pad * 2,
            row_height * len(rows) + insert_size[1] + cards_size[1] + 4 * unit * (len(rows) + 1) + pad * 2)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    position, _side = place_hover_overlay(anchor, size, safe, preferred=side, align="LEFT", gap=8 * unit)
    imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (4 * unit, 4 * unit))
    try:
        if not imgui.begin_popup(_LOCAL_RECOGNITION_MENU, imgui.WindowFlags.NO_BACKGROUND):
            return
        try:
            x, y = imgui.get_window_pos()
            draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + size[0], y + size[1]),
                                theme=get_theme(), unit=unit, rounding=14 * unit)
            chosen = ""
            for key, label, icon, description, danger in rows[:2]:
                if scene_button("##LocalRecognitionMenu:" + key, label, icon=icon, kind="row",
                                size=(width, row_height), unit=unit, label_size=16, danger=danger):
                    chosen = key
                draw_item_tooltip(app, label, (_T(description),), hover_key="scene:local-recognition-menu:" + key,
                                  preferred=side)
            if draw_switch_menu_row("##LocalRecognitionMenu:insert", insert_label, insert_detail, insert,
                                    width=width, unit=unit, icon="material_symbols/add_circle"):
                chosen = "insert"
            if draw_switch_menu_row("##LocalRecognitionMenu:cards", cards_label, cards_detail, cards,
                                    width=width, unit=unit, icon="material_symbols/image"):
                chosen = "cards"
            for key, label, icon, description, danger in rows[2:]:
                if scene_button("##LocalRecognitionMenu:" + key, label, icon=icon, kind="row",
                                size=(width, row_height), unit=unit, label_size=16, danger=danger):
                    chosen = key
                draw_item_tooltip(app, label, (_T(description),), hover_key="scene:local-recognition-menu:" + key,
                                  preferred=side)
            if chosen or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                imgui.close_current_popup()
            if chosen == "discover":
                app.focus_discovery.open()
            elif chosen == "settings":
                app.focus_discovery.open_settings()
            elif chosen == "insert":
                app.schedule_action(lambda _context, value=not insert:
                                    app.local_references.recognition.settings.update(auto_insert=value))
            elif chosen == "cards":
                app.schedule_action(lambda _context, value="names" if cards else "cards":
                                    app.local_references.recognition.settings.update(marker_display=value))
            elif chosen == "clear":
                app.clear_confirm.request(
                    "local_markers", _T("Clear the local markers on this object?"), anchor, clear_markers,
                )
        finally:
            imgui.end_popup()
    finally:
        imgui.pop_style_var(2)


def draw_scene_asset_handle(app):
    from ...utils.asset_transfer import scene_asset_payload

    app._scene_asset_handle_rect = None
    app._scene_asset_drag_button_rect = None
    app._scene_asset_source_button_rect = None
    app._scene_local_reference_button_rect = None
    app._scene_local_recognition_anchor = None
    app._scene_master_move_anchor = None
    app._scene_master_move_button_rect = None
    app._scene_asset_selection_rect = None
    app._scene_focus_button_rect = None
    app._scene_focus_restore_rect = None
    obj = app.context.object
    if (obj is None or not obj.select_get() or app.context.mode != "OBJECT"
            or not app.agent_panel.service.config.object_controls_settings()["visible"]):
        # Viewport display can hide the whole rail so the 3D view works without it.
        app._scene_action_rail_popup = False
        app._scene_rail_move, app._scene_rail_live_position = None, None
        return
    # The active object is described again while resolving drag roots; reuse
    # each payload within this frame instead of rebuilding it.
    described = {}

    def describe(candidate):
        if candidate not in described:
            described[candidate] = scene_asset_payload(app.context, candidate)
        return described[candidate]

    active_payload = describe(obj)
    if active_payload is None:
        return
    origin = read_asset_origin(obj)
    controller = get_asset_drag(app)
    as_group = bool(imgui.get_io().key_shift) if controller._scene_shift is None else controller._scene_shift
    if imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and controller._scene_press_shift is not None:
        as_group = controller._scene_press_shift
    values = scene_asset_drag_values(
        tuple(app.context.selected_objects), obj, describe,
        include_selected=True,
    )
    try:
        payload = (group_asset_payloads if as_group else bundle_asset_payloads)(value for _candidate, value in values)
        over_limit = False
    except TooManyDragAssets:
        # Selecting everything in a large scene is normal: the rail stays and only its drag is unavailable.
        payload, over_limit = None, True
    # Position follows the active object regardless of Shift/selection changes.
    rect = scene_object_screen_rect(app, obj, origin_anchor=obj.type in {"EMPTY", "ARMATURE"})
    if rect is None or (payload is None and not over_limit):
        return
    if (
        (getattr(getattr(app, "overlay_manager", None), "native_popup_active", False)
         and not getattr(app, "_scene_action_rail_popup", False))
        or getattr(getattr(app, "welcome_hub", None), "visible", False)
    ):
        return
    unit = header_unit(app.screen_scale)
    master = app.__dict__.get("master_move")
    focus = getattr(app, "scene_focus", None)
    focus_service = app.asset_focus
    source_scene_id = identity(app.context.scene, SCENE_ID_PROP)
    source_object_id = identity(obj, OBJECT_ID_PROP)
    # An object without stable identities has no saved markers yet.
    object_focus_count = (focus_service.object_focus_count(source_scene_id, source_object_id)
                          if source_scene_id and source_object_id else 0)
    space_map = getattr(app, "space_map", None)
    portal_entry = getattr(space_map, "draw_rail_portal_entry", None)
    portal_available = bool(callable(portal_entry) and space_map.rail_portal_available())
    button, pad, gap = 40.0 * unit, 6.0 * unit, 4.0 * unit
    # View source only appears for objects that recorded where they came from.
    count_buttons = (2 + int(origin is not None) + int(focus is not None)
                     + int(master is not None) + int(portal_available))
    size = (button, button)
    window_size = (button + pad * 2,
                   button * count_buttons + gap * (count_buttons - 1) + pad * 2)
    distance = rail_gap_px() * unit
    position = (getattr(app, "_scene_action_rail_popup_position", None)
                if getattr(app, "_scene_action_rail_popup", False) else None)
    horizontal = bool(position is not None and getattr(app, "_scene_action_rail_horizontal", False))
    if horizontal:
        window_size = window_size[::-1]
    pinned_rail = False
    if position is None:
        # A rail moved with its grip stays where it was dropped, upright, until a double-click unpins it.
        pinned = app._scene_rail_live_position
        if pinned is None and (fraction := _rail_pinned_fraction(app)) is not None:
            pinned = (fraction[0] * app.screen_width, fraction[1] * app.screen_height)
        if pinned is not None:
            position, pinned_rail = _clamp_rail_position(app, pinned, window_size), True
    if position is None:
        position = _cached_scene_handle_position(app, rect, size=window_size, gap=distance, outside_first=True)
    if position is None and obj.type in {"EMPTY", "ARMATURE"}:
        # A parent origin may be under a panel while its children are visible.
        geometry_rect = scene_object_screen_rect(app, obj)
        if geometry_rect is not None:
            position = _cached_scene_handle_position(app, geometry_rect, size=window_size, gap=distance, outside_first=True)
    if position is None:
        # A large interface can leave enough room for a row beside the
        # selection while its full vertical rail overlaps the hand or header.
        horizontal = True
        window_size = window_size[::-1]
        position = _cached_scene_handle_position(app, rect, size=window_size, gap=distance, outside_first=True)
    if position is None:
        return
    app._scene_action_rail_horizontal = horizontal
    imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
    imgui.set_next_window_size(window_size, imgui.Cond.ALWAYS)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (gap, gap))
    try:
        imgui.begin("##SceneAssetDragHandle", False, _RAIL_WINDOW_FLAGS)
        if (pinned_rail and imgui.is_window_appearing() and not imgui.is_any_item_active()
                and not imgui.get_io().want_text_input):
            # A pinned rail may sit over other bars; it returns in front of them, without taking typing focus.
            imgui.set_window_focus()
        x, y = imgui.get_window_pos()
        width, height = imgui.get_window_size()
        # Dependent controls must avoid the whole toolbar, including its drag
        # target, rather than only the small Master Move button near its end.
        app._scene_asset_handle_rect = ((x, y), (x + width, y + height))
        dl = imgui.get_window_draw_list()
        theme = get_theme()
        draw_framed_surface(dl, (x, y), (x + width, y + height), theme=theme, unit=unit,
                            rounding=14 * unit)
        grip_hovered, grip_active = _rail_move_grip(app, ((x, y), (x + width, y + height)), (width, height), unit)
        # Over the limit the drag is unavailable unless one is already running; its help says why.
        refused = over_limit and controller.payload is None
        control_icon_button("##SceneAssetDrag", "drag", size=button, unit=unit, enabled=not refused)
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        app._scene_asset_drag_button_rect = (tuple(lo), tuple(hi))
        drag_hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED)
        # Freeze both selection and Shift intent before the native threshold.
        if imgui.is_item_clicked(imgui.MouseButton.LEFT):
            controller._scene_press_payload = payload
        if drag_hovered and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
            imgui.open_popup(_RAIL_MENU)
            app._scene_action_rail_popup = True
            app._scene_action_rail_popup_position = position
        if not refused and (imgui.is_item_active() or imgui.is_mouse_released(imgui.MouseButton.LEFT)):
            payload = getattr(controller, "_scene_press_payload", None) or payload
        payload = controller.payload or payload
        count = sum(len(item.scene_objects) or 1 for item in iter_asset_leaves(payload))
        if count > 1:
            _draw_count_badge(dl, lo, hi, count, theme, unit)
        # The handle icon is no picture of the dragged objects; the drag renders their thumbnail itself.
        asset_drag_source(app, payload)
        if drag_hovered and not asset_drag_active(app):
            tips = ((_T("At most 256 assets can be dragged together") if refused
                     else _T("Drag selected assets; hold Shift to make one resource group")),
                    _T("Right-click to adjust control spacing"))
            if refused:
                # Item tooltips skip disabled items, so the refused drag anchors its help itself.
                draw_text_tooltip(app, obj.name, tips, anchor=(tuple(lo), tuple(hi)),
                                  safe_rect=get_viewport_safe_rect(app.screen_width, app.screen_height,
                                                                   app.screen_scale),
                                  hover_key="scene:asset:drag")
            else:
                tooltip = globals().get("draw_item_tooltip")
                if tooltip is not None:
                    tooltip(app, obj.name, tips, hover_key="scene:asset:drag")
        if origin is not None:
            if horizontal:
                imgui.same_line(spacing=gap)
            if control_icon_button("##SceneAssetSource", "", size=button, unit=unit,
                                   icon=material_icon("library")):
                def reveal_source(_context: bpy.types.Context, source: AssetOrigin = origin) -> None:
                    try:
                        app.history_panel.reveal_asset_source(source)
                    except (OSError, RuntimeError, ValueError) as error:
                        logger.exception("Cannot open the scene asset source")
                        app.push_warning_message(_T(str(error)))
                app.schedule_action(reveal_source)
            app._scene_asset_source_button_rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered() and not asset_drag_active(app):
                lines = (_T("Open the original asset and generation info in Asset Craft Bench"),
                         _T("Preview shows the original asset, before scene edits"))
                draw_item_tooltip(app, _T("View source"), (obj.name, *lines), hover_key="scene:asset:source")
        if horizontal:
            imgui.same_line(spacing=gap)
        scene_picking = app.local_references.scene_picking
        if control_icon_button("##SceneLocalRecognition", "", size=button, unit=unit,
                               icon=material_icon("local_recognition"),
                               enabled=scene_picking or focus_service.can_sample_selection,
                               selected=scene_picking):
            app.toggle_local_recognition()
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        app._scene_local_reference_button_rect = (lo, hi)
        if object_focus_count:
            _draw_count_badge(dl, lo, hi, object_focus_count, theme, unit)
        # Help, the menu and the sampling hint open beside this button on the
        # rail's outer side, so they never cover the other rail buttons.
        side = rail_outer_side(((x, y), (x + width, y + height)), rect, horizontal)
        anchor = ((lo[0], y), (hi[0], y + height)) if horizontal else ((x, lo[1]), (x + width, hi[1]))
        app._scene_local_recognition_anchor = (anchor, side)
        # Surfaces opened beside the rail also keep clear of the object it serves.
        app._scene_asset_selection_rect = rect
        local_hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED)
        if local_hovered and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
            if scene_picking:
                # The menu and the sampling hint share the rail's outer side.
                app.toggle_local_recognition()
            imgui.open_popup(_LOCAL_RECOGNITION_MENU)
            app._scene_action_rail_popup = True
            app._scene_action_rail_popup_position = position
        # While sampling, the hint beside this button explains it instead.
        if (local_hovered and not scene_picking and not asset_drag_active(app)
                and not imgui.is_popup_open(_LOCAL_RECOGNITION_MENU)):
            lines = ("Click or drag over part of the object to add it to the conversation"
                     if focus_service.can_sample_selection else "The selection has no visible surface to sample",
                     "Right-click: discover, recognition settings, clear markers")
            draw_text_tooltip(app, _T("Local recognition"), tuple(_T(line) for line in lines), anchor=anchor,
                              safe_rect=get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale),
                              preferred=side, align="LEFT", hover_key="scene:local-recognition")

        def clear_markers(scene_id: str = source_scene_id, object_id: str = source_object_id) -> None:
            def clear(_context: bpy.types.Context) -> None:
                try:
                    focus_service.clear_object_focuses(scene_id, object_id)
                except (OSError, RuntimeError, ValueError) as error:
                    app.push_warning_message(_T(str(error)))
            app.schedule_action(clear)

        if focus is not None:
            if horizontal:
                imgui.same_line(spacing=gap)
            if control_icon_button("##SceneAssetFocus", "focus", size=button, unit=unit):
                # Viewport keyboard capture may be suspended while this rail
                # owns the pointer; use the actual mouse-down modifier snapshot.
                shift = controller._scene_press_shift
                focus.request_focus(keep_direction=bool(imgui.get_io().key_shift) if shift is None else shift)
            app._scene_focus_button_rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_clicked(imgui.MouseButton.RIGHT):
                focus.request_restore()
            if imgui.is_item_hovered() and not asset_drag_active(app):
                draw_item_tooltip(app, _T("Focus selection"),
                    (_T("Shift-click to keep the current viewing direction"),
                     _T("Right-click to return to the previous view")), hover_key="scene:focus")
        if master is not None:
            if horizontal:
                imgui.same_line(spacing=gap)
            master.draw_entry(button, unit)
            lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            app._scene_master_move_button_rect = (lo, hi)
            # Master Move opens beside its button on the rail's outer side, like the sampling hint.
            app._scene_master_move_anchor = (((lo[0], y), (hi[0], y + height)) if horizontal
                                             else ((x, lo[1]), (x + width, hi[1])), side)
        if portal_available:
            if horizontal:
                imgui.same_line(spacing=gap)
            portal_entry(size)
        draw_corner_grip(dl, (x, y), (x + width, y + height), theme=theme, unit=unit, rounding=14 * unit,
                         hovered=grip_hovered, active=grip_active)
        _draw_local_recognition_menu(app, anchor, side, unit, object_focus_count, clear_markers)
        drag_lo, drag_hi = app._scene_asset_drag_button_rect
        drag_anchor = (((drag_lo[0], y), (drag_hi[0], y + height)) if horizontal
                       else ((x, drag_lo[1]), (x + width, drag_hi[1])))
        _draw_rail_menu(app, payload, drag_anchor, side, unit)
        app._scene_action_rail_popup = imgui.is_popup_open(_RAIL_MENU) or imgui.is_popup_open(_LOCAL_RECOGNITION_MENU)
        imgui.end()
    finally:
        imgui.pop_style_var(2)
