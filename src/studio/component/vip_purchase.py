"""The account center's PRO purchase confirmation and order status."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from slimgui import imgui

from ..gui.app.themes import Theme, get_theme
from ..gui.controls import Button, TextButtonStyle, text_button_style
from ..gui.dialog import DialogAction, DialogOverlay, ModalDialog
from ...i18n import _T

if TYPE_CHECKING:
    from decimal import Decimal

    from ..account.core import Account
    from ..account.vip_api import Vip1Plan, VipOrder
    from ..account.vip_order_store import PendingVipOrder
    from ..account.vip_purchases import VipPurchases
    from ..panels.app import AIStudio


_OVERLAY = DialogOverlay("account:vip-purchase")


@lru_cache(maxsize=32)
def _credit_amount(amount: Decimal) -> str:
    if amount == 0:
        return "0"
    text = format(amount, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


class VipPurchaseDialog:
    def __init__(self) -> None:
        self.dialog = ModalDialog("##VipPurchase", "##VipPurchaseHeader")
        self.plan_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._open_requested = False
        self._session_revision = -1
        self._selected_plan = ""
        self._styles: tuple[Theme | None, tuple[TextButtonStyle, ...]] = (None, ())

    def open(self, account: Account) -> None:
        self._open_requested = True
        self._session_revision = account._session_revision
        self._selected_plan = ""
        account.vip_purchases.refresh()

    def draw(self, app: AIStudio) -> None:
        account = app.state
        if self._open_requested:
            self._open_requested = False
            imgui.open_popup(self.dialog.popup_id)
        opened, closed = self.dialog.begin(app, "PRO purchase and orders", "common/status/info", overlay=_OVERLAY)
        self.plan_rects.clear()
        try:
            if not opened:
                return
            if (closed or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)
                    or not account.logged_in or account._session_revision != self._session_revision):
                imgui.close_current_popup()
                return

            purchases = account.vip_purchases
            actions = [DialogAction("close", _T("Close"), "##CloseVipPurchase")]
            pending = purchases.pending
            if pending is not None:
                actions.extend(self._draw_pending(purchases, pending))
            else:
                if purchases.order is not None:
                    self._draw_receipt(purchases.order)
                actions.extend(self._draw_catalog(purchases))
            if purchases.error:
                imgui.text_wrapped(_T(purchases.error))
            action = self.dialog.actions(actions)
            if action == "close":
                imgui.close_current_popup()
            elif action == "refresh":
                purchases.refresh()
            elif action == "retry":
                purchases.retry()
            elif action == "purchase" and purchases.submit(self._selected_plan):
                self._selected_plan = ""
        finally:
            self.dialog.end()

    def _draw_pending(self, purchases: VipPurchases, pending: PendingVipOrder) -> list[DialogAction]:
        if purchases.order is not None:
            self._draw_receipt(purchases.order)
        elif pending.status == "REVIEW":
            imgui.text_wrapped(_T("PRO order requires manual review"))
        elif pending.status == "PENDING":
            imgui.text_wrapped(_T("PRO order is processing"))
        elif purchases.busy == "purchase":
            imgui.text_wrapped(_T("Submitting PRO order…"))
        elif purchases.busy == "lookup":
            imgui.text_wrapped(_T("Checking PRO order…"))
        else:
            imgui.text_wrapped(_T("PRO order outcome unknown"))
        imgui.text_wrapped(_T("Request ID {id}").format(id=pending.req_id))
        actions = [DialogAction("refresh", _T("Check order"), "##CheckVipOrder", enabled=purchases.busy is None)]
        if purchases.can_retry and purchases.can_submit:
            imgui.text_wrapped(_T("Retrying uses the original request and may use DCC credits."))
            actions.append(DialogAction("retry", _T("Retry original order"), "##RetryVipOrder", tone="primary"))
        return actions

    def _draw_receipt(self, order: VipOrder) -> None:
        if order.status == "SUCCESS":
            imgui.text_wrapped(_T("PRO purchase completed"))
        elif order.status == "FAILED":
            imgui.text_wrapped(_T("PRO order failed"))
        elif order.status == "REVIEW":
            imgui.text_wrapped(_T("PRO order requires manual review"))
        else:
            imgui.text_wrapped(_T("PRO order is processing"))
        if order.credits_consumed is not None:
            amount = _credit_amount(order.credits_consumed)
            imgui.text_wrapped(_T("Actual charge {amount} DCC credits").format(amount=amount))
        if order.reason and order.status in ("FAILED", "REVIEW"):
            imgui.text_wrapped(order.reason)

    def _draw_catalog(self, purchases: VipPurchases) -> list[DialogAction]:
        plans = purchases.plans
        if purchases.busy == "plans":
            imgui.text_wrapped(_T("Loading PRO plans…"))
            return []
        if not plans:
            if not purchases.error:
                imgui.text_wrapped(_T("PRO plans unavailable"))
            return [DialogAction("refresh", _T("Refresh plans"), "##RefreshVipPlans")]
        enabled = purchases.can_submit and any(plan.purchase_enabled for plan in plans)
        imgui.text_wrapped(_T("Purchase uses DCC credits") if enabled else _T("PRO purchases are currently unavailable"))
        self._draw_plan_choices(plans, enabled)
        can_confirm = enabled and any(plan.code == self._selected_plan and plan.purchase_enabled for plan in plans)
        return [DialogAction("purchase", _T("Confirm purchase"), "##ConfirmVipPurchase",
                             tone="primary" if can_confirm else "secondary", enabled=can_confirm)]

    def _draw_plan_choices(self, plans: tuple[Vip1Plan, ...], enabled: bool) -> None:
        theme = get_theme()
        cached_theme, styles = self._styles
        if theme is not cached_theme:
            styles = tuple(text_button_style(role.fill, role.label, rounding=theme.radius.control_inner)
                           for role in (theme.controls.buttons.default, theme.controls.buttons.selected))
            self._styles = (theme, styles)
        width = max(1.0, imgui.get_content_region_avail()[0])
        for plan in plans:
            label = _T("{days} days").format(days=plan.days)
            price_caption = ""
            if plan.reference_price is not None:
                price = _T("Reference price {amount} DCC credits").format(amount=_credit_amount(plan.reference_price))
                priced_label = f"{label} · {price}"
                if imgui.calc_text_size(priced_label)[0] <= width:
                    label = priced_label
                else:
                    price_caption = price
            active = enabled and plan.purchase_enabled
            imgui.begin_disabled(not active)
            button = Button(styles[int(active and self._selected_plan == plan.code)], "##VipPlan" + plan.code)
            if button.size(width, self.dialog.px(38)).render(label) and active:
                self._selected_plan = plan.code
            self.plan_rects[plan.code] = (imgui.get_item_rect_min(), imgui.get_item_rect_max())
            imgui.end_disabled()
            if price_caption:
                imgui.text_wrapped(price_caption)
