"""上下文菜单管理器：统一管理菜单状态和生命周期。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .core import ContextMenuRenderer
from ..audio.sound_manager import SoundManager
from ..core.pricing import PricingKey
from ..gui.app.renderer import imgui
from ..gui.tooltip import HoverRect, hover_rect
from ..gui.window_bounds import clamp_pos, get_viewport_safe_rect

if TYPE_CHECKING:
    from .providers.base import MenuProvider
    from ..studio import AIStudio


class ContextMenuManager:
    """上下文菜单管理器。

    统一管理菜单的打开/关闭状态，替代分散在各处的 _ctx_menu_pending_open 和 _ctx_menu_active。
    提供简洁的 API：request_open() 和 draw()。
    """

    def __init__(
        self,
        popup_id: str,
        provider: "MenuProvider",
        *,
        close_on_leave: bool = False,
        leave_delay: float = 0.12,
    ):
        """初始化菜单管理器。

        Args:
            popup_id: ImGui popup 的唯一 ID
            provider: 菜单提供者，负责生成菜单项
            close_on_leave: 鼠标离开来源与菜单后是否自动关闭
            leave_delay: 自动关闭前的短暂宽限时间（秒）
        """
        self.popup_id = popup_id
        self.provider = provider
        self.close_on_leave = bool(close_on_leave)
        self.leave_delay = max(0.0, float(leave_delay))
        self._pending_open = False
        self._active = False
        self._context: Any = None
        self._anchor: HoverRect | None = None
        self._opening_pos: tuple[float, float] | None = None
        self._opened_frame: int | None = None
        self._leave_started_at: float | None = None
        self._dismiss_requested = False

    def request_open(self, context: Any, *, anchor: HoverRect | None = None):
        """请求打开菜单。

        Args:
            context: 上下文对象，将传递给 provider.get_menu_items()
            anchor: 触发菜单的屏幕空间矩形，用于可选的离开关闭策略
        """
        self._context = context
        self._anchor = hover_rect(anchor.min, anchor.max) if anchor is not None else None
        mouse_pos = imgui.get_mouse_pos()
        self._opening_pos = (float(mouse_pos[0]), float(mouse_pos[1]))
        self._opened_frame = None
        self._leave_started_at = None
        self._dismiss_requested = False
        self._pending_open = True
        try:
            SoundManager.get_instance().play_ui_sound("button", "rightclick")
        except Exception:
            pass

    def is_active(self) -> bool:
        """返回菜单是否处于激活状态。"""
        return self._active

    def is_for_context(self, context: Any) -> bool:
        """Return whether the menu currently belongs to this exact context."""
        return self._context is context

    def dismiss(self) -> None:
        """Request a safe close without retaining a stale action context."""
        self._pending_open = False
        self._dismiss_requested = True
        self._active = False
        self._context = None
        self._anchor = None
        self._opening_pos = None
        self._opened_frame = None
        self._leave_started_at = None

    def draw(self, app: "AIStudio"):
        """每帧调用，处理菜单绘制。

        Args:
            app: AIStudio 实例
        """
        opened_this_frame = False
        if self._pending_open:
            imgui.open_popup(self.popup_id)
            self._pending_open = False
            opened_this_frame = True
            self._opened_frame = int(imgui.get_frame_count())

        popup_open = imgui.is_popup_open(self.popup_id)
        items = None
        if popup_open and not self._dismiss_requested:
            items = self.provider.get_menu_items(self._context, app)
            safe = get_viewport_safe_rect(
                app.screen_width,
                app.screen_height,
                app.screen_scale,
            )
            estimated_size = ContextMenuRenderer.estimate_popup_size(items, self._get_pricing_ctx(app))
            popup_size = (
                min(estimated_size[0], max(1.0, safe.width)),
                min(estimated_size[1], max(1.0, safe.height)),
            )
            opening_pos = self._opening_pos or imgui.get_mouse_pos()
            popup_pos = self._popup_position(opening_pos, popup_size, safe)
            imgui.set_next_window_pos(popup_pos, imgui.Cond.ALWAYS)
            imgui.set_next_window_size((popup_size[0], 0.0), imgui.Cond.ALWAYS)
            imgui.set_next_window_size_constraints(
                (1.0, 1.0),
                (popup_size[0], max(1.0, safe.height)),
            )

        popup_begun = False
        closed_this_frame = False
        if popup_open:
            ContextMenuRenderer.begin_popup_style()
            try:
                popup_begun = imgui.begin_popup(self.popup_id)
                if popup_begun:
                    try:
                        if self._dismiss_requested:
                            imgui.close_current_popup()
                            closed_this_frame = True
                        else:
                            clicked = ContextMenuRenderer.draw_items(
                                items or [],
                                app,
                                self._get_pricing_ctx(app),
                            )
                            if clicked is not None:
                                self.provider.on_item_clicked(clicked, self._context, app)
                                imgui.close_current_popup()
                                closed_this_frame = True
                            elif imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
                                imgui.close_current_popup()
                                closed_this_frame = True
                            elif self._should_close_on_leave(opened_this_frame):
                                imgui.close_current_popup()
                                closed_this_frame = True
                    finally:
                        imgui.end_popup()
            finally:
                ContextMenuRenderer.end_popup_style()

        self._active = popup_begun and not closed_this_frame
        if not popup_open or closed_this_frame:
            self._context = None
            self._opened_frame = None
            self._leave_started_at = None
            self._anchor = None
            self._opening_pos = None
            self._dismiss_requested = False

        # 绘制工具附属弹窗(在 popup 外每帧调用)
        self.provider.draw_tools(app)

    @staticmethod
    def _popup_position(opening_pos, popup_size, safe) -> tuple[float, float]:
        x = float(opening_pos[0])
        y = float(opening_pos[1])
        width, height = popup_size
        # Flip only when the opposite side can contain the whole popup. If
        # neither side fits, clamping the original origin keeps it on the
        # opening side and pins it to the nearest far edge.
        if x + width > safe.x_max and x - width >= safe.x_min:
            x -= width
        if y + height > safe.y_max and y - height >= safe.y_min:
            y -= height
        return clamp_pos((x, y), popup_size, safe)

    def _should_close_on_leave(self, opened_this_frame: bool) -> bool:
        if not self.close_on_leave or self._anchor is None:
            return False
        current_frame = int(imgui.get_frame_count())
        if (
            opened_this_frame
            or self._opened_frame is None
            or current_frame <= self._opened_frame
        ):
            self._leave_started_at = None
            return False

        # Holding a menu button makes IsWindowHovered() false unless this flag
        # is set. Closing on that false hover dismisses the popup before
        # imgui.button() sees mouse-up, so the click never fires.
        if imgui.is_mouse_down(imgui.MouseButton.LEFT) or imgui.is_mouse_down(
            imgui.MouseButton.RIGHT
        ):
            self._leave_started_at = None
            return False

        margin = 4.0
        anchor = self._anchor
        anchor_hovered = imgui.is_mouse_hovering_rect(
            (anchor.min[0] - margin, anchor.min[1] - margin),
            (anchor.max[0] + margin, anchor.max[1] + margin),
            clip=False,
        )
        popup_hovered = imgui.is_window_hovered(
            imgui.HoveredFlags.CHILD_WINDOWS
            | imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM
        )
        if anchor_hovered or popup_hovered:
            self._leave_started_at = None
            return False

        now = float(imgui.get_time())
        if self._leave_started_at is None or now < self._leave_started_at:
            self._leave_started_at = now
            return False
        return now - self._leave_started_at >= self.leave_delay

    def _get_pricing_ctx(self, app: "AIStudio") -> dict:
        """构建定价上下文。"""
        return {
            PricingKey.RESOLUTION: app.get_resolution(),
        }
