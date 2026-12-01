from __future__ import annotations

import math
import time

import bpy
from ...i18n import _T
from ...utils import get_pref
from ..gui.app.renderer import imgui
from ..gui.panel_header import PanelHeaderState, PanelHeaderAction, draw_panel_header
from ..gui.material_symbols import material_icon
from ..gui.app.style_scopes import push_panel_body, push_scrollbar, push_shell_window
from ..gui.app.themes import get_theme
from ..gui.controls import Button, Drag, drag_style, text_button_style
from ..gui.panel_resize import draw_window_resize_handles
from ..gui.widgets import CustomWidgets, draw_item_hover_border, try_backspace_reset, with_child
from ..gui.window_bounds import (
    clamp_pos,
    clamp_size,
    get_viewport_safe_rect,
    history_panel_layout,
)
from .world_env_socket import (
    WorldEnvSocketMetadata,
    build_world_env_socket_metadata,
    expand_soft_range_for_value,
    iter_editable_sockets,
    iter_world_env_nodes,
    reload_world_env_from_hdr_blend,
    scene_has_world_env_nodes,
    snap_socket_value_fast,
    socket_unique_id,
)

_GAP = 12.0
_WORLD_ENV_TOP_MARGIN = 20.0
_DEFAULT_WIDTH = 450.0
_HEIGHT_RATIO = 0.5
_MIN_WIDTH = 430.0
# 窗口标志每帧相同; 模块级一次拼好, 避免逐帧 IntFlag OR 运算。
_WORLD_ENV_WIN_FLAGS = (
    imgui.WindowFlags.NO_RESIZE
    | imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_TITLE_BAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_MOVE
)
_MIN_HEIGHT = 500.0
# 与 sidebar_panel 竖条参数保持一致
_SIDEBAR_BTN_W = 78.0
_SIDEBAR_GAP = 6.0
_SIDEBAR_WIN_PAD_X = 18.0
_HEADER_ICON_GAP = 8.0
_HEADER_BUTTON_GAP = 0.0
_HEADER_CLOSE_ICON_SCALE = 0.68
_HEADER_REFRESH_HIT_WIDTH_SCALE = 0.55
_HEADER_ICON = material_icon("world_environment")  # the same glyph as the rail's HDR button
_RELOAD_ICON = "panels/world_env/reload"
_OVERWRITE_POPUP_ID = "##WorldEnvOverwriteConfirm"
_WORLD_ENV_METADATA_RECHECK_SECONDS = 1.0


class WorldEnvPanel:

    def _ensure_world_env_state(self) -> None:
        if "_world_env_header" not in self.__dict__:
            self._world_env_header = PanelHeaderState()
        if not hasattr(self, "_world_env_pos"):
            self._world_env_pos: list[float] | None = None
        if not hasattr(self, "_world_env_size"):
            self._world_env_size: list[float] | None = None
        if not hasattr(self, "_world_env_user_positioned"):
            self._world_env_user_positioned = False
        if not hasattr(self, "_world_env_panel_was_visible"):
            self._world_env_panel_was_visible = False
        if not hasattr(self, "_world_env_show_overwrite_confirm"):
            self._world_env_show_overwrite_confirm = False
        if not hasattr(self, "_world_env_overwrite_anchor"):
            self._world_env_overwrite_anchor: tuple[tuple[float, float], tuple[float, float]] | None = None
        if not hasattr(self, "_world_env_socket_cache_signature"):
            self._world_env_socket_cache_signature = None
        if not hasattr(self, "_world_env_socket_structure_signature"):
            self._world_env_socket_structure_signature = None
        if not hasattr(self, "_world_env_socket_cache_recheck_at"):
            self._world_env_socket_cache_recheck_at = 0.0
        if not hasattr(self, "_world_env_socket_metadata"):
            self._world_env_socket_metadata: dict[tuple[int, str], WorldEnvSocketMetadata] = {}
        if not hasattr(self, "_world_env_numeric_controls"):
            self._world_env_numeric_controls: dict[str, Drag] = {}
        if not hasattr(self, "_world_env_numeric_style_theme"):
            self._world_env_numeric_style_theme = None
        if not hasattr(self, "_world_env_numeric_style"):
            self._world_env_numeric_style = None

    @property
    def _world_env_width(self) -> float:
        if self._world_env_size:
            return self._world_env_size[0]
        return _DEFAULT_WIDTH

    @classmethod
    def _world_env_sidebar_bar_x(cls, history_x: float) -> float:
        bar_total_w = _SIDEBAR_BTN_W + _SIDEBAR_WIN_PAD_X * 2
        return history_x - bar_total_w - _SIDEBAR_GAP

    def _world_env_default_anchor_x(self, history_x: float) -> float:
        return self._world_env_sidebar_bar_x(history_x) - self._world_env_width - _GAP

    def _world_env_ensure_layout(self, history_x: float, reference_h: float) -> None:
        if self._world_env_size is None:
            self._world_env_size = [_DEFAULT_WIDTH, max(_MIN_HEIGHT, reference_h * _HEIGHT_RATIO)]
        anchor_x = self._world_env_default_anchor_x(history_x)
        default_y = self._world_env_safe_rect().y_min + _WORLD_ENV_TOP_MARGIN
        if self._world_env_pos is None:
            self._world_env_pos = [anchor_x, default_y]
        elif not self._world_env_user_positioned:
            self._world_env_pos[0] = anchor_x

    def _world_env_safe_rect(self):
        return get_viewport_safe_rect(
            self.screen_width,
            self.screen_height,
            self.screen_scale,
            area_origin=True,
        )

    def _world_env_clamp_layout(self) -> None:
        if self._world_env_pos is None or self._world_env_size is None:
            return
        safe = self._world_env_safe_rect()
        pos, size = clamp_size(
            (self._world_env_pos[0], self._world_env_pos[1]),
            (self._world_env_size[0], self._world_env_size[1]),
            safe,
            min_size=(_MIN_WIDTH, _MIN_HEIGHT),
        )
        self._world_env_pos[0], self._world_env_pos[1] = pos
        self._world_env_size[0], self._world_env_size[1] = size

    def _world_env_handle_panel_open(self) -> None:
        if not scene_has_world_env_nodes():
            self._world_env_do_import(show_success=False)

    def _world_env_do_import(self, *, show_success: bool = True) -> bool:
        try:
            reload_world_env_from_hdr_blend()
            self._world_env_socket_cache_signature = None
            self._world_env_socket_structure_signature = None
            self._world_env_socket_cache_recheck_at = 0.0
            self._world_env_socket_metadata.clear()
            self._world_env_numeric_controls.clear()
            if show_success:
                self.push_success_message(_T("World environment reloaded"))
            return True
        except Exception as exc:
            self.push_error_message(str(exc))
            return False

    @staticmethod
    def _world_env_signature_value(value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return tuple(sorted((str(key), WorldEnvPanel._world_env_signature_value(val)) for key, val in value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(WorldEnvPanel._world_env_signature_value(item) for item in value)
        try:
            return tuple(WorldEnvPanel._world_env_signature_value(item) for item in value)
        except TypeError:
            return repr(value)

    @staticmethod
    def _world_env_pointer(value) -> int:
        if value is None:
            return 0
        try:
            return int(value.as_pointer())
        except (AttributeError, ReferenceError, TypeError, ValueError):
            # Only test doubles lack RNA pointers; this value is used for the
            # current-frame signature and is never retained as an RNA proxy.
            return id(value)

    @classmethod
    def _world_env_ui_metadata_signature(cls, sock):
        try:
            metadata = sock.id_properties_ui("default_value").as_dict()
        except (AttributeError, KeyError, ReferenceError, TypeError):
            return ()
        return tuple(
            (
                key,
                cls._world_env_signature_value(metadata.get(key)),
            )
            for key in (
                "min",
                "max",
                "soft_min",
                "soft_max",
                "step",
                "precision",
            )
            if key in metadata
        )

    @classmethod
    def _world_env_interface_signature(cls, node):
        tree = getattr(node, "node_tree", None)
        if tree is None:
            return (0, ())
        try:
            items = tree.interface.items_tree
        except (AttributeError, ReferenceError):
            return (0, ())
        return (
            cls._world_env_pointer(tree),
            tuple(
                (
                    getattr(item, "item_type", None),
                    getattr(item, "in_out", None),
                    getattr(item, "identifier", None),
                    getattr(item, "name", None),
                    getattr(item, "socket_type", None),
                    cls._world_env_signature_value(getattr(item, "min_value", None)),
                    cls._world_env_signature_value(getattr(item, "max_value", None)),
                    cls._world_env_signature_value(getattr(item, "default_value", None)),
                )
                for item in items
            ),
        )

    @classmethod
    def _world_env_full_socket_signature(cls, node_entries, locale):
        node_signature = []
        for node, socket_entries in node_entries:
            socket_signature = []
            for sock, _key in socket_entries:
                socket_signature.append(
                    (
                        cls._world_env_pointer(sock),
                        sock.identifier,
                        sock.name,
                        sock.type,
                        getattr(sock, "subtype", None),
                        cls._world_env_signature_value(getattr(sock, "step", None)),
                        cls._world_env_signature_value(getattr(sock, "min_value", None)),
                        cls._world_env_signature_value(getattr(sock, "max_value", None)),
                        cls._world_env_signature_value(getattr(sock, "soft_min", None)),
                        cls._world_env_signature_value(getattr(sock, "soft_max", None)),
                        cls._world_env_ui_metadata_signature(sock),
                    )
                )
            node_signature.append(
                (
                    cls._world_env_pointer(node),
                    node.name,
                    node.label,
                    cls._world_env_interface_signature(node),
                    tuple(socket_signature),
                )
            )
        return locale, tuple(node_signature)

    @classmethod
    def _world_env_structure_signature(cls, node_entries, locale):
        return (
            locale,
            tuple(
                (
                    cls._world_env_pointer(node),
                    node.name,
                    node.label,
                    cls._world_env_pointer(getattr(node, "node_tree", None)),
                    tuple(
                        (
                            cls._world_env_pointer(sock),
                            sock.identifier,
                            sock.name,
                            sock.type,
                            getattr(sock, "subtype", None),
                        )
                        for sock, _key in socket_entries
                    ),
                )
                for node, socket_entries in node_entries
            ),
        )

    def _world_env_prepare_socket_layout(self, world):
        """Collect live sockets and rebuild static metadata only on change."""
        node_entries = []
        try:
            world_nodes = iter_world_env_nodes(world)
            for node in world_nodes:
                try:
                    editable = tuple(iter_editable_sockets(node))
                except ReferenceError:
                    continue

                socket_entries = []
                for sock in editable:
                    try:
                        key = (self._world_env_pointer(node), sock.identifier)
                        socket_entries.append((sock, key))
                    except ReferenceError:
                        continue

                node_entries.append((node, tuple(socket_entries)))
        except ReferenceError:
            node_entries = []

        locale = getattr(getattr(bpy.app, "translations", None), "locale", None)
        structure_signature = self._world_env_structure_signature(node_entries, locale)
        now = time.perf_counter()
        structure_changed = structure_signature != self._world_env_socket_structure_signature
        if structure_changed:
            CustomWidgets.cancel_number_drag()
            self._world_env_numeric_controls.clear()
        full_check_due = (
            self._world_env_socket_cache_signature is None
            or now >= self._world_env_socket_cache_recheck_at
        )
        if structure_changed or full_check_due:
            signature = self._world_env_full_socket_signature(node_entries, locale)
        else:
            signature = self._world_env_socket_cache_signature

        if structure_changed or full_check_due:
            if signature != self._world_env_socket_cache_signature:
                metadata = {}
                expected_count = sum(len(socket_entries) for _node, socket_entries in node_entries)
                for node, socket_entries in node_entries:
                    for sock, key in socket_entries:
                        try:
                            metadata[key] = build_world_env_socket_metadata(node, sock)
                        except ReferenceError:
                            continue
                self._world_env_socket_metadata = metadata
                self._world_env_socket_cache_signature = signature if len(metadata) == expected_count else None
            self._world_env_socket_cache_recheck_at = now + _WORLD_ENV_METADATA_RECHECK_SECONDS
        self._world_env_socket_structure_signature = structure_signature
        return node_entries, self._world_env_socket_metadata

    def _world_env_draw_overwrite_confirm(self) -> None:
        pending_open = self._world_env_show_overwrite_confirm
        popup_open = imgui.is_popup_open(_OVERWRITE_POPUP_ID)
        if not pending_open and not popup_open:
            self._world_env_overwrite_anchor = None
            return
        if pending_open:
            imgui.open_popup(_OVERWRITE_POPUP_ID, imgui.PopupFlags.NO_REOPEN)
            self._world_env_show_overwrite_confirm = False

        theme = get_theme()
        anchor = self._world_env_overwrite_anchor
        safe = self._world_env_safe_rect()
        popup_w = min(300.0, safe.width)
        flags = (
            imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_SCROLLBAR
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | imgui.WindowFlags.NO_MOVE
        )
        popup = theme.controls.dropdown
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, theme.spacing.window_padding)
        imgui.push_style_var(
            imgui.StyleVar.WINDOW_BORDER_SIZE,
            popup.popup_stroke.thickness,
        )
        imgui.push_style_color(imgui.Col.POPUP_BG, popup.popup_bg)
        imgui.push_style_color(
            imgui.Col.BORDER,
            popup.popup_stroke.outer or theme.palette.border,
        )
        message = _T("Replace the current world environment?")
        window_padding = imgui.get_style().window_padding
        content_w = max(1.0, popup_w - window_padding[0] * 2.0)
        text_h = imgui.calc_text_size(message, False, content_w)[1]
        popup_h = min(
            safe.height,
            window_padding[1] * 2.0
            + text_h
            + imgui.get_style().item_spacing[1]
            + imgui.get_frame_height(),
        )
        popup_size = (popup_w, popup_h)
        if anchor is None:
            popup_pos = clamp_pos((safe.x_min, safe.y_min), popup_size, safe)
        else:
            anchor_min, anchor_max = anchor
            gap = 8.0
            popup_y = anchor_max[1] + gap
            if (
                popup_y + popup_h > safe.y_max
                and anchor_min[1] - gap - popup_h >= safe.y_min
            ):
                popup_y = anchor_min[1] - gap - popup_h
            popup_pos = clamp_pos(
                (anchor_max[0] - popup_w, popup_y),
                popup_size,
                safe,
            )
        imgui.set_next_window_pos(popup_pos, imgui.Cond.ALWAYS)
        imgui.set_next_window_size(popup_size, imgui.Cond.ALWAYS)
        popup_visible = imgui.begin_popup(_OVERWRITE_POPUP_ID, flags)
        if popup_visible:
            imgui.text_wrapped(message)
            imgui.spacing()
            button_h = imgui.get_frame_height()
            gap = imgui.get_style().item_spacing[0]
            button_w = max(1.0, (imgui.get_content_region_avail()[0] - gap) * 0.5)
            primary = theme.controls.buttons.primary
            if (
                Button(
                    text_button_style(
                        primary.fill,
                        primary.label,
                        rounding=theme.radius.control_inner,
                    ),
                    "##WorldEnvOverwriteConfirm",
                )
                .size(button_w, button_h)
                .render(_T("Confirm"))
            ):
                imgui.close_current_popup()
                self._world_env_show_overwrite_confirm = False
                self._world_env_overwrite_anchor = None
                self._world_env_do_import()
            imgui.same_line()
            secondary = theme.controls.buttons.secondary
            if (
                Button(
                    text_button_style(
                        secondary.fill,
                        secondary.label,
                        rounding=theme.radius.control_inner,
                    ),
                    "##WorldEnvOverwriteCancel",
                )
                .size(button_w, button_h)
                .render(_T("Cancel"))
            ):
                imgui.close_current_popup()
                self._world_env_show_overwrite_confirm = False
                self._world_env_overwrite_anchor = None
            imgui.end_popup()
        elif not imgui.is_popup_open(_OVERWRITE_POPUP_ID):
            self._world_env_overwrite_anchor = None
        imgui.pop_style_color(2)
        imgui.pop_style_var(3)

    def draw_world_env_panel(self) -> None:
        self._ensure_world_env_state()

        visible = get_pref().show_world_env_panel
        if not visible:
            self._world_env_panel_was_visible = False
            return

        if not self._world_env_panel_was_visible:
            self._world_env_socket_cache_signature = None
            self._world_env_socket_structure_signature = None
            self._world_env_socket_cache_recheck_at = 0.0
            self._world_env_handle_panel_open()
        self._world_env_panel_was_visible = True

        context = self.context
        try:
            scene = context.scene if context else None
        except ReferenceError:
            scene = bpy.context.scene if bpy.context else None

        history_x, _, _, history_window_h = history_panel_layout(
            self,
            panel_width=self.history_panel.width,
            margin_top=self.history_panel.margin_top,
            margin_bottom=self.history_panel.margin_bottom,
            min_height=self.history_panel.min_height,
        )

        self._world_env_ensure_layout(history_x, history_window_h)
        assert self._world_env_pos is not None and self._world_env_size is not None
        self._world_env_clamp_layout()

        imgui.set_next_window_pos(tuple(self._world_env_pos), imgui.Cond.ALWAYS)
        imgui.set_next_window_size(tuple(self._world_env_size), imgui.Cond.ALWAYS)

        win_flags = _WORLD_ENV_WIN_FLAGS

        theme = get_theme()
        if self._world_env_numeric_style_theme is not theme:
            numeric_style = drag_style(
                rounding=theme.radius.control_inner
            )
            for control in self._world_env_numeric_controls.values():
                control.style(numeric_style)
            self._world_env_numeric_style_theme = theme
            self._world_env_numeric_style = numeric_style
        win_scope = push_shell_window(
            window_bg=theme.palette.surface_raised,
            include_table_layout=False,
        )

        visible = imgui.begin("##WorldEnvPanel", False, win_flags)[0]

        # 缩放手柄须在内容之前绘制，避免 invisible_button 撑大滚动区域
        self._world_env_draw_resize_handles()

        if self._world_env_draw_header_bar():
            imgui.end()
            win_scope.pop()
            self._world_env_draw_overwrite_confirm()
            return

        body_scope = push_panel_body()
        scroll_flags = imgui.WindowFlags.ALWAYS_VERTICAL_SCROLLBAR
        child_flags = imgui.ChildFlags.FRAME_STYLE | imgui.ChildFlags.AUTO_RESIZE_Y
        sb_scope = push_scrollbar(get_theme().palette.bg_base)
        with with_child("##WorldEnvScroll", (0, -1), child_flags, scroll_flags):
            try:
                panel_scene = bpy.context.scene
            except ReferenceError:
                panel_scene = scene
            panel_world = panel_scene.world if panel_scene else None
            node_entries, socket_metadata = self._world_env_prepare_socket_layout(panel_world)
            for node, socket_entries in node_entries:
                self._world_env_draw_node_group(panel_world, node, socket_entries, socket_metadata)
        sb_scope.pop()
        body_scope.pop()

        imgui.end()
        win_scope.pop()

        self._world_env_draw_overwrite_confirm()

    def _world_env_draw_header_bar(self) -> bool:
        result = draw_panel_header(self.font_manager, self._world_env_header, "WorldEnvHeader",
                                  "World", _HEADER_ICON,
                                  # Compact at every width: the full header grows taller past 320 px.
                                  draggable=True, compact=True,
                                  actions=(PanelHeaderAction("reload", _RELOAD_ICON, "Reload world environment",
                                                             sound_key="world_env_reload", animate_refresh=True),))
        if result.drag_delta != (0.0, 0.0) and self._world_env_pos is not None:
            self._world_env_pos[0] += result.drag_delta[0]
            self._world_env_pos[1] += result.drag_delta[1]
            self._world_env_user_positioned = True
            self._world_env_clamp_layout()
        if result.closed:
            get_pref().show_world_env_panel = False
        if result.action == "reload":
            if scene_has_world_env_nodes():
                x, y, w, h = result.action_rects["reload"]
                self._world_env_overwrite_anchor = ((x, y), (x + w, y + h))
                self._world_env_show_overwrite_confirm = True
            elif self._world_env_do_import():
                return True
        return False

    def _world_env_draw_resize_handles(self) -> None:
        if self._world_env_pos is None or self._world_env_size is None:
            return
        draw_window_resize_handles(
            "##WorldEnv",
            lambda delta, edges: self._world_env_resize_by(
                delta[0],
                delta[1],
                **{edge: True for edge in edges},
            ),
        )

    def _world_env_resize_by(
        self,
        dx: float,
        dy: float,
        *,
        left: bool = False,
        right: bool = False,
        top: bool = False,
        bottom: bool = False,
    ) -> None:
        if self._world_env_size is None or self._world_env_pos is None:
            return
        safe = self._world_env_safe_rect()
        pos_x, pos_y = self._world_env_pos
        width, height = self._world_env_size
        max_w = min(self.screen_width * 0.55, safe.width)
        # Any resize pins the panel where the user left it; otherwise the
        # sidebar anchor shifts it back each frame and a right-edge drag
        # keeps growing the width while the edge never follows the pointer.
        self._world_env_user_positioned = True

        if left:
            right_x = pos_x + width
            new_w = max(_MIN_WIDTH, min(width - dx, max_w, right_x - safe.x_min))
            self._world_env_pos[0] = right_x - new_w
            self._world_env_size[0] = new_w
        if right:
            self._world_env_size[0] = max(_MIN_WIDTH, min(width + dx, max_w, safe.x_max - pos_x))
        if top:
            bottom_y = pos_y + height
            new_h = max(_MIN_HEIGHT, min(height - dy, safe.height, bottom_y - safe.y_min))
            self._world_env_pos[1] = bottom_y - new_h
            self._world_env_size[1] = new_h
        if bottom:
            self._world_env_size[1] = max(_MIN_HEIGHT, min(height + dy, safe.height, safe.y_max - pos_y))
        self._world_env_clamp_layout()

    def _world_env_draw_node_group(self, world, node, socket_entries, socket_metadata) -> None:
        theme = get_theme()
        title = f"{world.name}:{node.name}"
        imgui.spacing()
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
        imgui.text_wrapped(title)
        imgui.pop_style_color()
        imgui.spacing()

        for sock, key in socket_entries:
            metadata = socket_metadata.get(key)
            if metadata is not None:
                self._world_env_draw_socket(node, sock, metadata)

    def _world_env_draw_socket(self, node, sock, metadata: WorldEnvSocketMetadata) -> None:
        uid = socket_unique_id(node, sock)
        name = metadata.name
        factory = metadata.factory

        if metadata.is_color:
            imgui.spacing()
            imgui.begin_group()
            imgui.text(name)
            default = sock.default_value
            show_alpha = len(default) >= 4
            changed, new_col = CustomWidgets.color_edit_swatch(
                uid,
                default,
                show_alpha=show_alpha,
                popup_id=f"WorldEnvColor_{uid}",
                context=self.context,
            )
            imgui.end_group()
            reset = try_backspace_reset(factory)
            if reset is not None:
                CustomWidgets._play_widget_sound("button", "click")
                if isinstance(reset, tuple):
                    if show_alpha and len(reset) >= 4:
                        sock.default_value = tuple(float(c) for c in reset[:4])
                    else:
                        sock.default_value = tuple(float(c) for c in reset[:3])
                return
            draw_item_hover_border(rounding=6.0)
            if changed:
                if show_alpha and len(new_col) >= 4:
                    sock.default_value = tuple(float(c) for c in new_col[:4])
                else:
                    sock.default_value = tuple(float(c) for c in new_col[:3])
            return

        if sock.type == "BOOLEAN" or isinstance(sock.default_value, bool):
            reset_bool = factory if isinstance(factory, bool) else None
            changed, val = CustomWidgets.bool_toggle(
                f"##{uid}", bool(sock.default_value), text=name, hover_border=True,
                reset_value=reset_bool,
            )
            if changed:
                sock.default_value = val
            return

        if sock.type in {"VALUE", "INT"}:
            v_min, v_max = metadata.scalar_range
            step = metadata.step
            fmt = metadata.format
            val = float(sock.default_value)
            if not metadata.scalar_range_is_fixed:
                v_min, v_max = expand_soft_range_for_value(v_min, v_max, val)
            reset_val = float(factory) if isinstance(factory, (int, float)) else None
            changed, new_val = self._world_env_draw_numeric_drag(
                uid, name, val, v_min, v_max, fmt, step, metadata.is_int, reset_val
            )
            if changed:
                sock.default_value = snap_socket_value_fast(
                    new_val,
                    v_min,
                    v_max,
                    is_int=metadata.is_int,
                    step=step,
                )
            return

        if sock.type in {"VECTOR", "ROTATION"}:
            is_rot = metadata.is_rotation
            if is_rot and name and not name.endswith(":"):
                imgui.spacing()
                imgui.text(f"{name}:")
            vec = list(sock.default_value)
            factory_vec = factory if isinstance(factory, tuple) else None
            step = metadata.angle_step if is_rot else metadata.step
            fmt = metadata.angle_format if is_rot else metadata.format
            for i, axis in enumerate("XYZ"):
                comp = float(vec[i])
                display = math.degrees(comp) if is_rot else comp
                axis_min, axis_max = metadata.vector_ranges[i]
                if is_rot:
                    axis_min, axis_max = math.degrees(axis_min), math.degrees(axis_max)
                else:
                    axis_min, axis_max = expand_soft_range_for_value(axis_min, axis_max, display)
                label = axis if is_rot else f"{name} {axis}"
                reset_val = None
                if factory_vec is not None and len(factory_vec) > i:
                    raw = float(factory_vec[i])
                    reset_val = math.degrees(raw) if is_rot else raw
                changed, new_val = self._world_env_draw_numeric_drag(
                    f"{uid}_{axis}",
                    label,
                    display,
                    axis_min,
                    axis_max,
                    fmt,
                    step,
                    metadata.is_int,
                    reset_val,
                )
                if changed:
                    if is_rot:
                        snapped = snap_socket_value_fast(
                            new_val,
                            axis_min,
                            axis_max,
                            is_int=metadata.is_int,
                            step=metadata.step,
                        )
                        vec[i] = math.radians(float(snapped))
                    else:
                        vec[i] = float(
                            snap_socket_value_fast(
                                new_val,
                                axis_min,
                                axis_max,
                                is_int=metadata.is_int,
                                step=metadata.step,
                            )
                        )
                    sock.default_value = vec
            return

        if hasattr(sock.default_value, "__len__") and len(sock.default_value) == 1:
            v_min, v_max = metadata.scalar_range
            step = metadata.step
            fmt = metadata.format
            val = float(sock.default_value[0])
            if not metadata.scalar_range_is_fixed:
                v_min, v_max = expand_soft_range_for_value(v_min, v_max, val)
            reset_val = None
            if isinstance(factory, tuple) and factory:
                reset_val = float(factory[0])
            elif isinstance(factory, (int, float)):
                reset_val = float(factory)
            changed, new_val = self._world_env_draw_numeric_drag(
                uid, name, val, v_min, v_max, fmt, step, metadata.is_int, reset_val
            )
            if changed:
                sock.default_value[0] = snap_socket_value_fast(
                    new_val,
                    v_min,
                    v_max,
                    is_int=metadata.is_int,
                    step=step,
                )
            return

        imgui.text(f"{name}: (unsupported)")

    def _world_env_draw_numeric_drag(
        self,
        uid: str,
        label: str,
        value: float,
        v_min: float,
        v_max: float,
        fmt: str,
        step: float,
        is_int: bool,
        reset_value: float | None,
    ) -> tuple[bool, float]:
        control = self._world_env_numeric_controls.get(uid)
        if control is None:
            style = self._world_env_numeric_style
            if style is None:
                theme = get_theme()
                style = drag_style(rounding=theme.radius.control_inner)
                self._world_env_numeric_style_theme = theme
                self._world_env_numeric_style = style
            control = Drag(style, f"##world_env_{uid}")
            self._world_env_numeric_controls[uid] = control
        control.range(v_min, v_max).speed(step).fmt("%d" if is_int else fmt).text(label)
        return control.size(0).reset_to(reset_value).render(value)
