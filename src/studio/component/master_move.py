"""Master Move: a floating panel of what can be done with the selected object.

It follows the selection, or a pinned object, and offers the target's moves:
AI suggestions on request or live, eight quick moves (keys 1-8) and All moves
grouped. One field filters the moves, asks the AI or sends a request to the
Agent. Each move freezes the target at the click and runs through
``SceneActionUI``; what it saves stays in Just done, where it drags like an
asset. Placement, title-bar drags and memory are the shared floating panel
frame; draw code only reads state, and the adviser starts requests only from
clicks and the live mode's dwell.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ...utils import get_pref, point_shading
from ...utils.asset_transfer import scene_asset_payload
from ..cards.recommendations import READY_STATES
from ..core.retexture_request import RETEXTURE_ACTION, STANDARD_CREDITS
from ..gui.asset_drag import asset_drag_active, asset_drag_source, scene_asset_drag_values
from ..gui.asset_drag_payload import (AssetDragPayload, TooManyDragAssets, bundle_asset_payloads, iter_asset_leaves,
                                      iter_asset_payloads)
from ..gui import effects_policy
from ..gui.components.floating_panel import FloatingHeader, HeaderButton, PanelMenuItem, PanelThumb
from ..gui.components.master_move_panel import (AdviceState, MasterMovePanelResult, MasterMovePanelSpec,
                                                MasterMovePanelState, MoveGroup, MoveResult, MoveSuggestion, MoveTile,
                                                draw_master_move_panel, master_move_panel_height)
from ..gui.display_scale import ui_unit
from ..gui.hover_media import draw_media_hover, media_from_path
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import control_icon_button
from ..gui.texture import TexturePool
from ..gui.tooltip import HoverRect, draw_item_tooltip, draw_text_tooltip
from ..gui.window_bounds import ViewportSafeRect, get_viewport_safe_rect
from ..scene_actions import master_moves
from ..scene_actions.advisor import FOLLOWUP, AdviceTarget, AdviceView, ObjectAdvisor
from ..scene_actions.composition import compose_snapshot
from ..scene_actions.master_moves import ASK, FOCUS, LOCAL_REFERENCE, SHADE_PRINCIPLED, SHADING_MOVES, CardChoice, Move
from ..scene_actions.models import ActionResult, SelectionSnapshot
from .floating_panel_frame import FloatingPanelFrame, PanelAnchor

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from .scene_action_ui import SceneActionUI


OWNER = "scene:master-move"
_PANEL_FLAGS = (imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_MOVE
                | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR
                | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
                | imgui.WindowFlags.NO_NAV)
# Keys the panel takes from Blender while the pointer is over it and no field has the keyboard.
_KEYS = {"ONE": 0, "TWO": 1, "THREE": 2, "FOUR": 3, "FIVE": 4, "SIX": 5, "SEVEN": 6, "EIGHT": 7}
_OWNED_KEYS = frozenset({*_KEYS, "SLASH", "RET", "NUMPAD_ENTER", "ESC"})
_RESULTS_KEPT = 3
_RECENT_KEPT = 3
# The moves are listed again at most this often while the target stays, for busy and availability changes.
_REFRESH_SECONDS = 1.0
_FLASH_SECONDS = 1.0
_KIND_ICONS = {"image": "material_symbols/image", "video": "material_symbols/movie",
               "model": "material_symbols/view_in_ar", "group": "material_symbols/grid_view",
               "multi": "material_symbols/grid_view"}
_KIND_LABELS = {"image": "Picture board", "video": "Video board", "model": "Model", "group": "Resource group"}
_ROUTES = {"generate": "generate", "ai": "agent", "share": "local", "scene": "local"}


@dataclass(frozen=True)
class MoveTarget:
    """What the panel is about: the selection when it last changed, or the pinned objects.

    ``objects`` are the selected objects' names (the active one first) and
    ``identity`` their session ids, which survive a rename.
    """
    key: str
    objects: tuple[str, ...]
    identity: tuple[int, ...]
    payload: AssetDragPayload
    label: str
    kind: str
    count: int
    image: str = ""


@dataclass(frozen=True)
class _Result:
    key: str
    path: str
    label: str


def _object_label(names: tuple[str, ...]) -> str:
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return _T("{first}, {second}").format(first=names[0], second=names[1])
    return _T("{count} objects").format(count=len(names))


def _payload_image(payload: AssetDragPayload) -> str:
    """A picture of the target to show: a board's own image or a frozen video frame."""
    for item in iter_asset_leaves(payload):
        if item.media_kind == "image" and item.path and item.source != "camera":
            return item.path
        if item.media_kind == "video" and item.preview_path:
            return item.preview_path
    return ""


def _thumb(path: str) -> PanelThumb | None:
    if not path:
        return None
    texture = TexturePool.get_preview_tex_id(path, max_dimension=256)
    if TexturePool.is_placeholder_tex_id(texture):
        return None
    gpu = TexturePool.get_tex(texture)
    aspect = float(gpu.width) / max(1.0, float(gpu.height)) if gpu is not None else 1.0
    return PanelThumb(texture, aspect=aspect)


class MasterMoveUI:
    def __init__(self, app: AIStudio, actions: SceneActionUI) -> None:
        self.app = app
        self.actions = actions
        self.advisor = ObjectAdvisor(app)
        self.visible = False
        self.collapsed = False
        self.frame = FloatingPanelFrame(app, preference="studio_master_move_panel_places")
        self.panel_state = MasterMovePanelState()
        self.window_rect: tuple[float, float, float, float] | None = None
        self.layout_rects: dict[str, tuple] = {}
        self.target: MoveTarget | None = None
        self.pinned = False
        self.query = ""
        self.compose = "separate"
        self.all_open = False
        self.consent_asked = False
        self.results: list[_Result] = []
        self._recent: list[str] = []
        self._selection_signature: tuple = ()
        self._selection_target: MoveTarget | None = None
        self._moves: tuple[Move, ...] = ()
        self._moves_key: tuple = ()
        self._moves_at = 0.0
        self._running = ""
        self._keys: list[str] = []
        self._owned_keys: set[str] = set()
        self._keys_shown = False
        self._flash_until = 0.0
        self._favorites_raw: str | None = None
        self._favorites: dict[str, tuple[str, ...]] = {}
        self._hovered: tuple[str, tuple | None] = ("", None)
        self._closed = False
        actions.result_listener = self._action_finished

    # ------------------------------------------------------------ opening

    def toggle(self) -> None:
        """The rail's Master Move button opens the panel or closes it."""
        if self.visible:
            self.close()
        else:
            self.open()

    def open(self) -> None:
        if self._closed:
            return
        if not self.visible:
            self.frame.drawn = None
            self.panel_state.scroll_to_top = True
        self.visible = True
        self.collapsed = False
        self.app._tag_host_redraw()

    def close(self) -> None:
        """Hide the panel; its request in flight is cancelled, a move already started continues."""
        self.visible = False
        self._withdraw()
        self.advisor.cancel()

    def _withdraw(self) -> None:
        """Take the window off screen: its consent line, title-bar drag, field focus and queued keys go with it."""
        self.window_rect = None
        self.consent_asked = False
        self.panel_state.drag_press, self.panel_state.dragging = None, False
        self.panel_state.input_active = False
        self._keys.clear()
        self.frame.cancel_drag()
        self.app.overlay_manager.invalidate_owner(OWNER)

    def shutdown(self) -> None:
        self._closed = True
        self.close()
        self.advisor.close()

    def invalidate(self) -> None:
        """The file changed: forget the target, the pin, Just done and the adviser's answers."""
        self._withdraw()
        self.target = self._selection_target = None
        self._selection_signature = ()
        self.pinned = False
        self.query = ""
        self.results.clear()
        self._recent.clear()
        self._moves, self._moves_key = (), ()
        self.advisor.forget()

    def draw_entry(self, size: float, unit: float) -> None:
        """The rail's Master Move button opens or closes the panel; in the scene layout the panel opens beside it."""
        if control_icon_button("##SceneMasterMove", "actions", size=size, unit=unit, selected=self.visible):
            self.toggle()
        if imgui.is_item_hovered() and not asset_drag_active(self.app):
            draw_item_tooltip(self.app, _T("Master Move"), (_T("Moves and AI suggestions for the selection"),),
                              hover_key="scene:master-move:entry")

    def hit_test(self, position: tuple[float, float] | None) -> bool:
        """The faded panel lets drops through, so it counts as nothing during an asset drag."""
        if position is None or not self.visible or self.frame.fading or self.window_rect is None:
            return False
        x, y, width, height = self.window_rect
        return x <= position[0] < x + width and y <= position[1] < y + height

    # ------------------------------------------------------------ keys

    def handle_key(self, event: bpy.types.Event | None) -> bool:
        """Take 1-8, /, Enter and Escape from Blender while the pointer is over the expanded panel.

        Key-up of a taken key is taken too. Typing in a field is routed as text before this.
        """
        if event is None:
            return False
        if event.type in self._owned_keys:
            if event.value == "RELEASE":
                self._owned_keys.discard(event.type)
            return True
        if (event.value != "PRESS" or event.type not in _OWNED_KEYS or not self.visible or self.collapsed
                or self.frame.fading or event.ctrl or event.alt or event.oskey or self.app.owns_text_keyboard()):
            return False
        if not self.hit_test(self.app.event_imgui_mouse_position(event)):
            return False
        self._owned_keys.add(event.type)
        self._keys.append(event.type)
        self.app._tag_host_redraw()
        return True

    def _apply_keys(self) -> None:
        keys, self._keys = self._keys, []
        for key in keys:
            if key in _KEYS:
                tiles = self._quick()
                index = _KEYS[key]
                if index < len(tiles) and tiles[index].enabled:
                    self._keys_shown = True
                    self.run(tiles[index].id)
            elif key == "SLASH":
                self.panel_state.focus_input = True
            elif key in {"RET", "NUMPAD_ENTER"}:
                suggestions = self._advice_view().suggestions
                if suggestions:
                    self.run_advice(suggestions[0].key)
            elif key == "ESC" and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID):
                if self.query:
                    self.set_query("")
                else:
                    self.set_collapsed(True)

    # ------------------------------------------------------------ target

    def _selection(self) -> MoveTarget | None:
        """The current selection as a target, rebuilt only when the selection changes."""
        context = self.app.context
        try:
            if context is None or context.mode != "OBJECT":
                selected, active = (), None
            else:
                selected, active = tuple(context.selected_objects), context.object
            signature = (context.scene.as_pointer() if context is not None else 0,
                         tuple(obj.as_pointer() for obj in selected),
                         active.as_pointer() if active is not None else 0)
        except (AttributeError, ReferenceError, RuntimeError):
            return None
        if signature == self._selection_signature:
            return self._selection_target
        self._selection_signature = signature
        self._selection_target = self._describe(context, selected, active)
        return self._selection_target

    def _describe(self, context: bpy.types.Context, selected: tuple[bpy.types.Object, ...],
                  active: bpy.types.Object | None) -> MoveTarget | None:
        if not selected:
            return None
        try:
            values = scene_asset_drag_values(selected, active, lambda obj: scene_asset_payload(context, obj))
            payload = bundle_asset_payloads(value for _obj, value in values)
        except TooManyDragAssets:
            return None  # Selecting a whole large scene is normal; the rail's drag help names the limit.
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            logger.exception("Master Move could not describe the selection")
            return None
        if payload is None:
            return None
        ordered = sorted(selected, key=lambda obj: (obj != active, obj.name))
        roots = tuple(obj.name for obj, _value in values)
        names = tuple(obj.name for obj in ordered)
        count = sum(len(item.scene_objects) or 1 for item in iter_asset_leaves(payload))
        key = "|".join((str(context.scene.session_uid), *(str(obj.session_uid) for obj in ordered)))
        return MoveTarget(key, names, tuple(int(obj.session_uid) for obj in ordered), payload,
                          _object_label(roots), master_moves.target_kind(payload), count, _payload_image(payload))

    def _pinned_objects(self) -> tuple[bpy.types.Object, ...] | None:
        """The pinned objects, found by name or, after a rename, by session id; None once any is gone."""
        target = self.target
        if target is None:
            return None
        objects = self.app.context.scene.objects
        found = []
        for name, identity in zip(target.objects, target.identity):
            obj = objects.get(name)
            if obj is None or int(obj.session_uid) != identity:
                obj = next((value for value in objects if int(value.session_uid) == identity), None)
            if obj is None:
                return None
            found.append(obj)
        return tuple(found)

    def _update_target(self) -> None:
        selection = self._selection()
        if self.pinned:
            if self.target is not None and self._pinned_objects() is None:
                self.pinned = False
                self.app.push_warning_message(_T("The pinned object no longer exists"))
            else:
                return
        if selection is None or self.target is None or selection.key != self.target.key:
            if selection is not None and self.target is not None:
                self._flash_until = monotonic() + _FLASH_SECONDS
            if selection is None and self.target is not None and self.visible:
                # Nothing selected: the panel steps aside, and the next selection brings it back.
                self._withdraw()
            if selection is None or self.target is None or selection.kind != self.target.kind:
                self.compose = "separate"
            self.target = selection
            self.query = "" if self.query and selection is None else self.query

    def set_pinned(self, pinned: bool) -> None:
        if self.target is None:
            return
        self.pinned = pinned
        if not pinned:
            self._selection_signature = ()
            self._flash_until = monotonic() + _FLASH_SECONDS
        self.app.bubble_logger.push_info_message(
            _T("Pinned: the panel stays on {name}").format(name=self.target.label) if pinned
            else _T("Unpinned: the panel follows the selection"))

    def _selected(self) -> bool:
        """Whether the target is the current selection, which local recognition, focus and scene cards act on."""
        selection = self._selection()
        return bool(self.target is not None and selection is not None and selection.key == self.target.key)

    def _composed(self) -> AssetDragPayload | None:
        target = self.target
        if target is None:
            return None
        if self.compose != "group" or target.kind != "multi":
            return target.payload
        return compose_snapshot(SelectionSnapshot("", target.payload, 0, ""), "group").payload

    # ------------------------------------------------------------ moves

    def _card_choices(self, payload: AssetDragPayload, selected: bool) -> tuple[CardChoice, ...]:
        workspace = self.app.__dict__.get("card_workspace")
        if workspace is None or workspace.library is None:
            return ()
        locale = bpy.app.translations.locale
        choices = []
        for card, availability in workspace.asset_card_choices(payload, selected=selected):
            title = card.localized("title", locale)
            enabled = availability.state in READY_STATES
            # A scene card on a pinned target explains itself like the other moves that act on the selection.
            selection_only = card.kind == "local" and not selected
            choices.append(CardChoice(card.id, _T(title), card.localized("description", locale), card.icon, card.kind,
                                      enabled, "Select the object to use this" if selection_only else availability.reason,
                                      selection_only=selection_only))
        return tuple(choices)

    def _refresh_moves(self) -> tuple[Move, ...]:
        target = self.target
        if target is None:
            self._moves, self._moves_key = (), ()
            return self._moves
        payload = self._composed()
        selected = self._selected()
        busy = bool(self.actions._running or self.actions.service.busy)
        workspace = self.app.__dict__.get("card_workspace")
        library = workspace.library if workspace is not None else None
        key = (target.key, self.compose, selected, busy, library.revision if library is not None else -1)
        now = monotonic()
        if key == self._moves_key and now - self._moves_at < _REFRESH_SECONDS:
            return self._moves
        self._moves_key, self._moves_at = key, now
        try:
            cards = self._card_choices(payload, selected) if payload is not None else ()
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            logger.exception("Master Move could not list cards")
            cards = ()
        self._moves = master_moves.available_moves(payload, cards, selected=selected, busy=busy,
                                                   shading=self._cloud_shading())
        return self._moves

    def _cloud_shading(self) -> str:
        """How the target's point clouds shade now ("emission" or "principled"); "" when it holds none."""
        objects = self._pinned_objects()
        clouds = [obj.data for obj in objects or () if obj.type == "POINTCLOUD"]
        if not clouds:
            return ""
        kinds = {point_shading.current_shading(cloud) for cloud in clouds}
        # Mixed: offer Principled first, which the switch applies to every cloud.
        return point_shading.PRINCIPLED if kinds == {point_shading.PRINCIPLED} else point_shading.EMISSION

    def favorites(self) -> dict[str, tuple[str, ...]]:
        raw = get_pref().master_move_quick_actions
        if raw != self._favorites_raw:
            self._favorites_raw, self._favorites = raw, master_moves.read_favorites(raw)
        return self._favorites

    def _set_favorites(self, favorites: dict[str, tuple[str, ...]]) -> None:
        value = master_moves.dump_favorites(favorites)
        self._favorites_raw, self._favorites = value, favorites
        self.app.schedule_action(lambda _context: setattr(get_pref(), "master_move_quick_actions", value))

    def _kind(self) -> str:
        if self.target is None:
            return ""
        return "group" if self.target.kind == "multi" and self.compose == "group" else self.target.kind

    def _quick(self) -> tuple[Move, ...]:
        kind = self._kind()
        return master_moves.quick_moves(self._refresh_moves(), kind, self.favorites().get(kind))

    def toggle_favorite(self, move_id: str) -> None:
        kind = self._kind()
        if not kind:
            return
        shown = tuple(move.id for move in self._quick())
        self._set_favorites(master_moves.toggle_favorite(self.favorites(), kind, move_id, shown))

    def reset_favorites(self) -> None:
        self._set_favorites({})
        self.app.bubble_logger.push_info_message(_T("Quick moves restored"))

    # ------------------------------------------------------------ running

    def _capture(self) -> SelectionSnapshot | None:
        """Freeze the target now: the pinned objects, or the selection as it is at the click."""
        context = self.app.context
        objects = self._pinned_objects() if self.pinned else None
        if self.pinned and objects is None:
            self.pinned = False
            self.app.push_warning_message(_T("The pinned object no longer exists"))
            return None
        try:
            snapshot = self.actions.service.capture(context, objects=objects)
        except (RuntimeError, ValueError, ReferenceError) as error:
            self.app.push_error_message(_T(str(error)))
            return None
        if self.compose == "group" and self.target is not None and self.target.kind == "multi":
            snapshot = compose_snapshot(snapshot, "group")
        return snapshot

    def run(self, move_id: str) -> None:
        move = next((value for value in self._refresh_moves() if value.id == move_id), None)
        if move is None or not move.enabled:
            return
        if move_id == ASK:
            self.panel_state.focus_input = True
            return
        if move_id == LOCAL_REFERENCE:
            self.app.toggle_local_recognition()
            return
        if move_id == FOCUS:
            focus = self.app.__dict__.get("scene_focus")
            if focus is not None:
                focus.request_focus(keep_direction=False)
            return
        if move_id in SHADING_MOVES:
            shading = point_shading.PRINCIPLED if move_id == SHADE_PRINCIPLED else point_shading.EMISSION
            self.app.schedule_action(lambda _context: self._shade(shading))
            return
        snapshot = self._capture()
        if snapshot is None:
            return
        self._running = move_id
        self._recent = [move_id, *(value for value in self._recent if value != move_id)][:_RECENT_KEPT]
        self.actions.start_move(snapshot, move_id)

    def _shade(self, shading: str) -> None:
        """Switch the selected point clouds' shading in one undo step, then offer the other one."""
        host = self.app.context
        with bpy.context.temp_override(window=host.window, area=host.area, region=host.region):
            if bpy.ops.bas.point_cloud_shading.poll():
                bpy.ops.bas.point_cloud_shading("EXEC_DEFAULT", True, shading=shading)
        self._moves_key = ()
        self._recent = [move for move in self._recent if move not in SHADING_MOVES]

    def send_to_agent(self, request: str) -> None:
        """Attach the target to the current conversation with ``request`` in the composer; nothing is sent."""
        text = " ".join(request.split())
        if not text:
            return
        snapshot = self._capture()
        if snapshot is None:
            return
        self._running = "send_genesis"
        self.actions.send_to_agent(snapshot, text)

    def run_advice(self, advice_key: str) -> None:
        item = next((value for value in self._advice_view().suggestions if value.key == advice_key), None)
        if item is None:
            return
        if item.action == FOLLOWUP:
            self.send_to_agent(item.request)
        else:
            self.run(item.action)

    def _action_finished(self, result: ActionResult) -> None:
        """Saved pictures stay in Just done, newest first."""
        self._running = ""
        if result.status != "success" or result.action_id not in {"capture_image", "export_image"}:
            return
        name = self.target.label if self.target is not None else ""
        for path in reversed(result.paths):
            if Path(path).is_file():
                self.results.insert(0, _Result(path, path, name))
        self.results = self.results[:_RESULTS_KEPT]

    def open_result_folder(self) -> None:
        if self.results:
            self.actions._open_result_folder((self.results[0].path,))

    # ------------------------------------------------------------ advice

    def _session_id(self) -> str:
        return str(self.app.agent_panel._session_id or "")

    def _advice_target(self) -> AdviceTarget | None:
        target = self.target
        if target is None:
            return None
        moves = tuple((move.id, move.label) for move in self._refresh_moves()
                      if move.enabled and move.id not in {ASK, LOCAL_REFERENCE, FOCUS})
        objects = tuple({"name": item.label or item.scene_object, "type": _KIND_LABELS.get(item.media_kind, "Asset")}
                        for item in iter_asset_payloads(self._composed() or target.payload))
        key = "|".join((self._session_id(), target.key, self.compose if target.kind == "multi" else ""))
        return AdviceTarget(key, target.label, objects, self._capture_or_raise, moves, tuple(self._recent))

    def _capture_or_raise(self) -> SelectionSnapshot:
        snapshot = self._capture()
        if snapshot is None:
            raise ValueError("The object changed; select it again")
        return snapshot

    def _advice_key(self) -> str:
        target = self.target
        if target is None:
            return ""
        return "|".join((self._session_id(), target.key, self.compose if target.kind == "multi" else ""))

    def _advice_view(self) -> AdviceView:
        return self.advisor.view(self._advice_key())

    def live(self) -> bool:
        return bool(get_pref().master_move_live_suggestions)

    def set_live(self, on: bool) -> None:
        """Turning live suggestions on asks once what is sent and that it may cost."""
        pref = get_pref()
        if on and not pref.master_move_live_consent:
            self.consent_asked = True
            self.collapsed = False
            return
        self.consent_asked = False
        self.app.schedule_action(lambda _context: setattr(get_pref(), "master_move_live_suggestions", on))

    def give_consent(self) -> None:
        self.consent_asked = False

        def apply(_context: bpy.types.Context) -> None:
            pref = get_pref()
            pref.master_move_live_consent = True
            pref.master_move_live_suggestions = True

        self.app.schedule_action(apply)
        self.app.bubble_logger.push_info_message(_T("Live AI suggestions are on; turn them off in the panel's menu"))

    def ask(self, *, text: str = "", manual: bool = True, next_batch: bool = False) -> None:
        target = self._advice_target()
        if target is not None:
            self.advisor.request(target, ask=text, manual=manual, next_batch=next_batch)

    def open_model_settings(self) -> None:
        self.app.set_scene_mode(False)
        self.app.restore_keyboard_focus()
        self.app.settings_panel.open_unified("generation")

    # ------------------------------------------------------------ query

    def set_query(self, text: str) -> None:
        self.query = text[:200]
        self.panel_state.scroll_to_top = True

    def set_collapsed(self, collapsed: bool) -> None:
        self.collapsed = collapsed
        self.app._tag_host_redraw()

    # ------------------------------------------------------------ spec

    def _tile(self, move: Move, favorites: tuple[str, ...], *, short: bool) -> MoveTile:
        return MoveTile(move.id, _T(move.short if short else move.label), move.icon, move.quote, move.enabled,
                        running=bool(self._running) and self._running == move.id, favorite=move.id in favorites)

    def _advice_spec(self) -> tuple[AdviceState, str, tuple[MoveSuggestion, ...]]:
        if self.consent_asked:
            return AdviceState.CONSENT, _T("Sends a picture of it to the analysis model; may incur charges"), ()
        view = self._advice_view()
        moves = {move.id: move for move in self._moves}
        suggestions = []
        for item in view.suggestions:
            move = moves.get(item.action)
            if item.action == FOLLOWUP:
                suggestions.append(MoveSuggestion(item.key, item.title, "navigation/roles", "agent"))
            elif move is not None:
                suggestions.append(MoveSuggestion(item.key, item.title, move.icon, _ROUTES.get(move.group, "local"),
                                                  move.quote))
        state = {"analyzing": AdviceState.ANALYZING, "ready": AdviceState.READY, "error": AdviceState.ERROR,
                 "no_model": AdviceState.NO_MODEL, "limit": AdviceState.LIMIT}.get(view.state, AdviceState.IDLE)
        line = ""
        if state is AdviceState.ERROR:
            line = _T("No suggestions this time")
        elif state is AdviceState.NO_MODEL:
            line = _T("No analysis model is set up")
        elif state is AdviceState.LIMIT:
            line = _T("Automatic suggestions resume in {minutes} min").format(
                minutes=self.advisor.budget.minutes_until_next())
        elif state is AdviceState.IDLE and self.advisor.waiting(self._advice_key(), live=self._live_active()):
            state, line = AdviceState.WAITING, _T("Suggestions come once the selection settles")
        return state, line, tuple(suggestions)

    def _flash(self) -> float:
        """The title's glow after the target changed, fading over a second; none with reduced motion."""
        left = self._flash_until - monotonic()
        if left <= 0.0 or effects_policy.reduced_motion():
            return 0.0
        return min(1.0, left / _FLASH_SECONDS)

    def _live_active(self) -> bool:
        return self.live() and not self.pinned

    def _menu(self) -> tuple[PanelMenuItem, ...]:
        return (PanelMenuItem("live", _T("Live AI suggestions"), "material_symbols/auto_awesome", toggled=self.live(),
                              detail=_T("{count} automatic requests left").format(count=self.advisor.budget.left())),
                PanelMenuItem("model", _T("Analysis model…"), "material_symbols/tune"),
                PanelMenuItem(""),
                PanelMenuItem("reset_quick", _T("Restore default quick moves"), "material_symbols/restart_alt"),
                PanelMenuItem("reset_place", _T("Back to the default place"), "material_symbols/fit_screen"))

    def spec(self, target: MoveTarget) -> MasterMovePanelSpec:
        """What the panel shows for ``target``, the current target."""
        moves = self._refresh_moves()
        state, line, suggestions = self._advice_spec()
        detail = ""
        if state is AdviceState.READY and suggestions:
            detail = _T("{count} suggestions").format(count=len(suggestions))
        elif self.pinned:
            detail = _T("Pinned here")
        header = FloatingHeader(
            target.label, icon=_KIND_ICONS.get(target.kind, "material_symbols/auto_awesome"),
            thumb=_thumb(target.image), count=target.count if target.count > 1 else 0,
            buttons=(HeaderButton("pin", icon="prompt/picker_pinned" if self.pinned else "prompt/picker_unpinned",
                                  selected=self.pinned,
                                  tip=_T("Unpin: follow the selection again") if self.pinned
                                  else _T("Pin to this object")),),
            menu=self._menu(), collapsed=self.collapsed, collapsed_detail=detail,
            collapsed_busy=state is AdviceState.ANALYZING, flash=self._flash())
        favorites = self.favorites().get(self._kind(), ())
        groups = tuple(MoveGroup(key, _T(title), tuple(self._tile(move, favorites, short=False) for move in values))
                       for key, title, values in master_moves.grouped(moves))
        matches = ()
        if self.query.strip():
            matches = tuple(self._tile(move, favorites, short=False)
                            for move in master_moves.search(moves, self.query, _T))
        results = tuple(MoveResult(item.key, _thumb(item.path)) for item in self.results)
        return MasterMovePanelSpec(
            header, compose=self.compose if target.kind == "multi" else "", query=self.query,
            hint=_T("Search or ask AI"), advice=state, advice_line=line, suggestions=suggestions,
            live=self.live(), quick=tuple(self._tile(move, favorites, short=True) for move in self._quick()),
            groups=groups, all_open=self.all_open, all_count=len(moves), matches=matches, results=results,
            keys_shown=self._keys_shown)

    # ------------------------------------------------------------ drawing

    def _anchor(self) -> PanelAnchor:
        app = self.app
        rect, side = app.__dict__.get("_scene_master_move_anchor") or (None, "RIGHT")
        return PanelAnchor(rect, side, app.__dict__.get("_scene_asset_handle_rect"),
                           app.__dict__.get("_scene_asset_selection_rect"))

    def _others(self) -> tuple:
        """Other floating panels this one's default place keeps clear of."""
        discovery = self.app.__dict__.get("focus_discovery")
        rect = discovery.window_rect if discovery is not None and discovery.visible else None
        if rect is None:
            return ()
        x, y, width, height = rect
        return (((x, y), (x + width, y + height)),)

    def _lead_drag(self) -> None:
        """The title's thumbnail drags the target like the rail's handle, while it is the selection."""
        payload = self._composed()
        if payload is None or not self._selected():
            return
        image = self.target.image if self.target is not None else ""
        icon = (TexturePool.get_preview_tex_id(image, max_dimension=256) if image
                else TexturePool.get_tex_id("tools/align/drag_handle"))
        asset_drag_source(self.app, payload, icon, selection_on_click=False, draw_selection=False)

    def _result_drag(self, key: str) -> None:
        item = next((value for value in self.results if value.key == key), None)
        if item is None:
            return
        payload = AssetDragPayload("image", item.path, Path(item.path).stem, source="scene_action_result")
        asset_drag_source(self.app, payload, TexturePool.get_preview_tex_id(item.path, max_dimension=256),
                          selection_on_click=False, draw_selection=False)

    def draw(self) -> None:
        if self._closed:
            return
        self._update_target()
        if not self.actions._running and not self.actions.service.busy:
            self._running = ""
        self.window_rect = None
        self.layout_rects.clear()
        self.advisor.tick(self._advice_target() if self.visible else None, live=self._live_active(),
                          active=self.visible)
        target = self.target
        # Without a target (nothing selected or pinned) the panel stays open but out of sight.
        if not self.visible or target is None:
            return
        if self._keys:
            self._apply_keys()
        app = self.app
        if self._flash_until > monotonic():
            # The title's glow fades on its own; keep frames coming until it is gone.
            app._tag_host_redraw()
        frame = self.frame
        unit = ui_unit(app.screen_scale)
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
        spec = self.spec(target)
        position, width, height, docks = frame.resolve(lambda value: master_move_panel_height(spec, value, unit=unit),
                                                       unit, safe, self._anchor(), clear_of=self._others())
        alpha = frame.alpha()
        flags = (_PANEL_FLAGS | imgui.WindowFlags.NO_INPUTS) if frame.fading else _PANEL_FLAGS
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * alpha)
        result = MasterMovePanelResult()
        try:
            shown = imgui.begin("##MasterMovePanel", False, flags)[0]
            try:
                self.window_rect = (*position, width, height)
                if not frame.fading:
                    app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner=OWNER)
                if not shown:
                    return
                frame.draw_guides(docks, width, safe, unit)
                result = draw_master_move_panel("##MasterMove", spec, self.panel_state, width=width, height=height,
                                                unit=unit, lead_drag=self._lead_drag, result_drag=self._result_drag)
                self.layout_rects.update(result.rects)
                self.layout_rects["panel"] = (position, (position[0] + width, position[1] + height))
                frame.follow_drag(result, position, width, height, docks, safe, unit)
                frame.draw_tip(frame.drag_position or position, safe, unit)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(3)
        if not frame.fading and not self.panel_state.dragging and self.app.asset_drag.payload is None:
            self._hover_card(result, position, width, safe)
        self.apply(result)

    def _hover_card(self, result: MasterMovePanelResult, position: tuple[float, float], width: float,
                    safe: ViewportSafeRect) -> None:
        """What the hovered row, tile or suggestion does, beside the panel and never over its rows."""
        key, rect = result.hovered, result.hovered_rect
        if not key or rect is None:
            return
        side = "LEFT" if position[0] + width * .5 > (safe.x_min + safe.x_max) * .5 else "RIGHT"
        rail = self.app.__dict__.get("_scene_asset_handle_rect")
        if rail is not None and rail[0][1] < rect[1][1] and rect[0][1] < rail[1][1]:
            # Beside the rail the cards go to the panel's other side, never over the rail's buttons.
            if rail[1][0] <= position[0] + 1.0:
                side = "RIGHT"
            elif rail[0][0] >= position[0] + width - 1.0:
                side = "LEFT"
        anchor = HoverRect((position[0], rect[0][1]), (position[0] + width, rect[1][1]))
        title, lines = self._hover_text(key)
        if key == "lead" and self.target is not None and self.target.image:
            draw_media_hover(self.app, media_from_path(self.target.image, title=self.target.label,
                                                       note=_T("Drag it like an asset")),
                             anchor=anchor, preferred=side)
            return
        if key.startswith("result:"):
            item = next((value for value in self.results if value.key == key[7:]), None)
            if item is not None:
                draw_media_hover(self.app, media_from_path(item.path, title=Path(item.path).name,
                                                           note=_T("Drag it to the chat, the Asset Craft Bench or the scene")),
                                 anchor=anchor, preferred=side)
            return
        if title:
            draw_text_tooltip(self.app, title, lines, anchor=anchor, safe_rect=safe, preferred=side,
                              hover_key="master-move:" + key, hover_delay_ms=300)

    @staticmethod
    def _move_cost(move: Move | None) -> str:
        if move is None or not move.quote:
            return _T("Free to use")
        if move.id == RETEXTURE_ACTION:
            return _T("From {credits} Tripo credits").format(credits=STANDARD_CREDITS)
        return _T("Quote first")

    def _hover_text(self, key: str) -> tuple[str, tuple[str, ...]]:
        moves = {move.id: move for move in self._moves}
        if key.startswith("move:"):
            move = moves.get(key[5:])
            if move is None:
                return "", ()
            index = next((position for position, value in enumerate(self._quick()) if value.id == move.id), -1)
            title = _T(move.label) + (f"  [{index + 1}]" if index >= 0 else "")
            return title, (_T(move.reason) if not move.enabled and move.reason else _T(move.description),
                           self._move_cost(move))
        if key.startswith("suggestion:"):
            item = next((value for value in self._advice_view().suggestions if value.key == key[11:]), None)
            if item is None:
                return "", ()
            if item.action == FOLLOWUP:
                return item.title, (item.reason, _T("Fills the chat with: {request}").format(request=item.request))
            move = moves.get(item.action)
            route = _T(move.label) if move is not None else ""
            cost = self._move_cost(move)
            return item.title, tuple(value for value in (item.reason, " · ".join(filter(None, (route, cost))))
                                     if value)
        if key.startswith("dismiss:"):
            return _T("Not interested"), (_T("Hides this kind of suggestion on this object for a day"),)
        if key == "advice":
            view = self._advice_view()
            if view.state == "ready" and view.seen:
                minutes = max(0, int((monotonic() - view.at) // 60))
                age = _T("just now") if minutes < 1 else _T("{minutes} min ago").format(minutes=minutes)
                return _T("AI suggestions"), (_T("The AI saw: {text}").format(text=view.seen), age)
            if view.state == "error" and view.error:
                return _T("AI suggestions"), (_T(view.error),)
            if view.state == "no_model" and view.error:
                return _T("AI suggestions"), (_T(view.error),)
            return _T("AI suggestions"), (_T("Next steps from a picture of it and the conversation"),)
        if key == "live":
            return _T("Live AI suggestions"), (_T("Asks 1.5 s after the selection settles"),
                                               _T("{count} automatic requests left").format(
                                                   count=self.advisor.budget.left()))
        if key == "next":
            return _T("Another batch"), ()
        if key == "folder":
            return _T("Open result folder"), ()
        if key == "input":
            return _T("Search or ask AI"), (_T("Press / to type · Enter asks the AI"),)
        return "", ()

    def apply(self, result: MasterMovePanelResult) -> None:
        action, key = result.action, result.key
        if not action:
            return
        if action in {"move", "suggestion", "ask_ai", "ask_agent", "advise"}:
            self._keys_shown = False
        handlers = {
            "close": self.close, "collapse": lambda: self.set_collapsed(True),
            "expand": lambda: self.set_collapsed(False), "reset_place": self.frame.reset_place,
            "pin": lambda: self.set_pinned(not self.pinned), "all": self._toggle_all,
            "advise": self.ask, "next": lambda: self.ask(next_batch=True), "retry": self.ask,
            "ask_once": self.ask, "live": lambda: self.set_live(not self.live()), "consent": self.give_consent,
            "consent_cancel": self._cancel_consent, "settings": self.open_model_settings,
            "folder": self.open_result_folder,
        }
        if action in handlers:
            handlers[action]()
        elif action == "menu":
            self._menu_action(key)
        elif action == "move":
            self.run(key)
        elif action == "favorite":
            self.toggle_favorite(key)
        elif action == "suggestion":
            self.run_advice(key)
        elif action == "dismiss":
            self.advisor.dismiss(self._advice_key(), key)
        elif action == "compose":
            self.compose = key
        elif action == "query":
            self.set_query(result.text)
        elif action == "ask_ai":
            text = result.text.strip()
            self.set_query("")
            self.ask(text=text)
        elif action == "ask_agent":
            text = result.text.strip()
            self.set_query("")
            self.send_to_agent(text)

    def _toggle_all(self) -> None:
        self.all_open = not self.all_open

    def _cancel_consent(self) -> None:
        self.consent_asked = False

    def _menu_action(self, key: str) -> None:
        if key == "live":
            self.set_live(not self.live())
        elif key == "model":
            self.open_model_settings()
        elif key == "reset_quick":
            self.reset_favorites()
        elif key == "reset_place":
            self.frame.reset_place()


__all__ = ["MasterMoveUI", "MoveTarget", "OWNER"]
