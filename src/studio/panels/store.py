from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

from .utils import _T
from ..account import Account
from ..account.tripo_status import TripoAccountView
from ..gui.app.themes import get_theme
from ..gui.credit_refresh import draw_credit_refresh_button
from ..gui.texture import TexturePool
from ..gui.widgets import CustomWidgets, with_child, DEFAULT_CHILD_FLAGS

if TYPE_CHECKING:
    from ..studio import AIStudio


class StorePanel:
    """Plain account panel of the legacy settings surface; the Tripo device login is the login."""

    def __init__(self, app: "AIStudio"):
        self.app = app

    def _tripo_view(self) -> TripoAccountView | None:
        account = self.app.state
        if not isinstance(account, Account):
            return None
        return TripoAccountView.from_account(account, imgui.get_time())

    def draw_login_panel(self):
        if self.app.state.is_logged_in():
            return

        with with_child("##Login", (0, 0), child_flags=DEFAULT_CHILD_FLAGS):
            self.app.font_manager.push_h3_font()
            bh = imgui.get_text_line_height_with_spacing() * 2
            view = self._tripo_view()
            if view is not None and view.waiting:
                # The browser page asks for this code; the countdown is the adapter's window.
                imgui.text(view.user_code)
                imgui.text_colored(get_theme().palette.text_muted,
                                   _T("Enter this code on the Tripo page · {remaining} left").format(remaining=view.remaining))
                if CustomWidgets.button(_T("Open page"), (-imgui.FLOAT_MIN, bh)):
                    self.app.state.open_tripo_verification_page()
                if CustomWidgets.button(_T("Cancel"), (-imgui.FLOAT_MIN, bh)):
                    self.app.state.cancel_tripo_login()
            elif self.app.state.is_waiting_for_login():
                label = _T("Waiting for sign-in") + "." * round(imgui.get_time() // 0.5 % 4)
                CustomWidgets.button(label, (-imgui.FLOAT_MIN, bh))
            else:
                if CustomWidgets.button(_T("Sign In / Sign Up"), (-imgui.FLOAT_MIN, bh)):
                    self.app.state.login()
            self.app.font_manager.pop_font()
        # --- 底部: 警告信息 (单行全宽) ---
        imgui.push_style_color(imgui.Col.BUTTON, get_theme().palette.bg_base)
        imgui.push_style_color(imgui.Col.BUTTON_HOVERED, get_theme().palette.bg_base)
        imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, get_theme().palette.bg_base)
        isize = 24
        label = _T("Support Tool Dev")
        CustomWidgets.icon_label_button("common/status/warning", label, "CENTER", (0, 54), isize)
        imgui.pop_style_color(3)

    def draw_login(self):
        if not self.app.state.is_logged_in():
            return

    def draw_account(self):
        if not self.app.state.is_logged_in():
            return

        with with_child("Outer", (0, 0), imgui.ChildFlags.FRAME_STYLE | imgui.ChildFlags.AUTO_RESIZE_Y):
            bh = 45
            fpx = imgui.get_style().frame_padding[0]
            isize = 24
            aw = imgui.get_content_region_avail()[0]
            imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, get_theme().radius.card * 0.5)
            imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, imgui.get_style().frame_padding)

            # --- 表格 1: 邮箱 + 登出
            bw = aw - bh - imgui.get_style().item_spacing[0]
            CustomWidgets.icon_label_button(
                "account/email",
                self.app.state.nickname,
                "BETWEEN",
                (bw, bh),
                isize,
                fpx * 2,
            )
            imgui.same_line()
            if CustomWidgets.icon_label_button("account/logout", "", "CENTER", (bh, bh), isize):
                self.app.state.logout()

            # --- 表格 2: Tripo 余额(两位小数) + 刷新
            view = self._tripo_view()
            balance = view.balance_text if view is not None and view.balance_text else str(self.app.state.credits)
            CustomWidgets.icon_label_button(
                "account/token",
                balance,
                "BETWEEN",
                (bw, bh),
                isize,
                fpx * 2,
            )
            imgui.same_line()
            draw_credit_refresh_button(self.app, "##account_refresh", (bh, bh), icon_size=isize)
            imgui.pop_style_var(2)

        # --- 底部: 警告信息 (单行全宽) ---
        imgui.push_style_color(imgui.Col.BUTTON, get_theme().palette.bg_base)
        imgui.push_style_color(imgui.Col.BUTTON_HOVERED, get_theme().palette.bg_base)
        imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, get_theme().palette.bg_base)
        # 服务器状态
        if True:
            label = _T("Server Status") + ":"
            if self.app.state.services_connected:
                connect_state = _T("Connected")
                icon = "common/status/cloud_online"
                text_col = get_theme().palette.accent
            else:
                connect_state = _T("Disconnected")
                icon = "common/status/cloud_offline"
                text_col = get_theme().palette.text_disabled

            # 1. 基础尺寸与位置计算
            width = imgui.get_content_region_avail()[0]
            height = 54
            screen_pos = imgui.get_cursor_screen_pos()

            CustomWidgets.button(f"##btn_{icon}_{label}", (width, height))

            dl = imgui.get_window_draw_list()
            tex_id = TexturePool.get_tex_id(icon)

            icon_w = imgui.get_text_line_height()
            gap = icon_w * 0.25 if label else 0  # 图标与文字间距

            text_size1 = imgui.calc_text_size(label)
            text_size2 = imgui.calc_text_size(connect_state)

            # 整体居中: ..[Icon + Text]..
            content_w = icon_w + gap + text_size1[0] + gap + text_size2[0]
            start_x = screen_pos[0] + (width - content_w) / 2
            icon_x = start_x
            text_x = start_x + icon_w + gap

            height = imgui.get_item_rect_size()[1]
            icon_y = screen_pos[1] + (height - icon_w) / 2
            dl.add_image(tex_id, (icon_x, icon_y), (icon_x + icon_w, icon_y + icon_w))

            # 文字1
            if True:
                text_y = screen_pos[1] + (height - text_size1[1]) / 2
                tex_col = imgui.get_style_color_vec4(imgui.Col.TEXT)
                col = imgui.get_color_u32(tex_col)
                dl.add_text((text_x, text_y), col, label)

            text_x += text_size1[0] + gap

            # 文字2
            if True:
                text_y = screen_pos[1] + (height - text_size2[1]) / 2
                col = imgui.get_color_u32(text_col)
                dl.add_text((text_x, text_y), col, connect_state)
        # 警告信息
        if True:
            label = _T("Proceeds → open source")
            CustomWidgets.icon_label_button("common/status/warning", label, "CENTER", (0, 54), isize)
            imgui.pop_style_color(3)
