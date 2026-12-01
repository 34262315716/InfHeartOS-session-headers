"""The account center's membership and redemption dialog."""

from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

from ..account.vip_api import normalize_vip_code
from ..gui.app.style_scopes import push_text_input
from ..gui.dialog import DialogAction, DialogOverlay, ModalDialog
from ...i18n import _T

if TYPE_CHECKING:
    from ..account.core import Account
    from ..account.vip import VipState
    from ..panels.app import AIStudio


_OVERLAY = DialogOverlay("account:vip")


class VipMembershipDialog:
    def __init__(self) -> None:
        self.dialog = ModalDialog("##VipMembership", "##VipMembershipHeader")
        self.code_rect: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._open_requested = False
        self._session_revision = -1
        self._code = ""
        self._invalid_code = self._submitted = False
        self._displayed_state: VipState | None = None
        self._expiry = ""

    def open(self, account: Account) -> None:
        self._open_requested = True
        self._session_revision = account._session_revision
        self._code = ""
        self._invalid_code = self._submitted = False

    def draw(self, app: AIStudio) -> None:
        account = app.state
        if self._open_requested:
            self._open_requested = False
            imgui.open_popup(self.dialog.popup_id)
        opened, closed = self.dialog.begin(app, "PRO membership", "common/status/info",
                                           overlay=_OVERLAY)
        self.code_rect = None
        try:
            if not opened:
                return
            if (closed or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)
                    or not account.logged_in or account._session_revision != self._session_revision):
                self._close()
                return
            vip = account.vip_state
            self._draw_status(vip)
            order_pending = account.vip_purchases.blocks_redemption
            if order_pending:
                imgui.text_wrapped(_T("Resolve the PRO order before redeeming a code"))
            if vip is None or not vip.allows_vip1 or order_pending:
                if self.dialog.actions((DialogAction("close", _T("Close"), "##CloseVipMembership"),)):
                    self._close()
                return

            status = account.vip_redeem_status
            busy = status == "PENDING"
            if self._submitted and status == "SUCCESS":
                self._code = ""
                self._submitted = False
            self.dialog.gap(8)
            imgui.set_next_item_width(-1.0)
            imgui.begin_disabled(busy)
            field = push_text_input()
            changed, value = imgui.input_text_with_hint("##VipRedeemCode", _T("PRO redemption code"), self._code)
            self.code_rect = (imgui.get_item_rect_min(), imgui.get_item_rect_max())
            field.pop()
            imgui.end_disabled()
            if changed:
                self._code = value
                self._invalid_code = self._submitted = False
            if self._invalid_code:
                imgui.text_wrapped(_T("Enter a valid PRO redemption code"))
            elif busy:
                imgui.text_wrapped(_T("Redeeming PRO membership…"))
            elif self._submitted and status == "FAILED":
                imgui.text_wrapped(_T("PRO redemption failed. Try again."))

            can_redeem = bool(self._code) and not busy
            action = self.dialog.actions((
                DialogAction("close", _T("Close"), "##CloseVipMembership"),
                DialogAction("redeem", _T("Redeem"), "##RedeemVipCode",
                             tone="primary" if can_redeem else "secondary", enabled=can_redeem),
            ))
            if action == "close":
                self._close()
            elif action == "redeem":
                self._invalid_code = not bool(normalize_vip_code(self._code))
                if not self._invalid_code:
                    self._submitted = account.redeem_vip(self._code)
        finally:
            self.dialog.end()

    def _draw_status(self, vip: VipState | None) -> None:
        if vip is None:
            imgui.text_wrapped(_T("Membership status unavailable"))
            return
        status = vip.effective_status
        if vip.level == "VIP1" and status == "ACTIVE":
            imgui.text_wrapped(_T("PRO active"))
        elif status == "EXPIRED":
            imgui.text_wrapped(_T("Membership expired"))
        elif not vip.allows_vip1:
            imgui.text_wrapped(_T("Another membership is active"))
            return
        else:
            imgui.text_wrapped(_T("No active membership"))
        if vip is not self._displayed_state:
            self._displayed_state = vip
            self._expiry = vip.expires_at.astimezone().strftime("%Y-%m-%d %H:%M %z") if vip.expires_at else ""
        if self._expiry:
            label = _T("Expired on {time}") if status == "EXPIRED" else _T("Valid until {time}")
            imgui.text_wrapped(label.format(time=self._expiry))

    def _close(self) -> None:
        self._code = ""
        self._invalid_code = self._submitted = False
        imgui.close_current_popup()
