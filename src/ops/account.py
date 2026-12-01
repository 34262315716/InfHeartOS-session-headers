import bpy

from ..i18n import OPS_TCTX, _T
from ..utils.blender_dialogs import track_dialog


class LoginAccountAuth(bpy.types.Operator):
    bl_idname = "bas.login_account_auth"
    bl_label = "Sign In"

    def execute(self, context):
        from ..studio.account import Account
        Account.get_instance().login()
        return {"FINISHED"}


class LogoutAccountAuth(bpy.types.Operator):
    bl_idname = "bas.logout_account_auth"
    bl_label = "Sign Out"

    def execute(self, context):
        from ..studio.account import Account
        Account.get_instance().logout()
        return {"FINISHED"}


class RefreshAccountCredits(bpy.types.Operator):
    bl_idname = "bas.refresh_account_credits"
    bl_label = "Refresh"
    bl_description = "Refresh account credits"

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from ..studio.account import Account
        return {"FINISHED"} if Account.get_instance().refresh_account_balances() else {"CANCELLED"}


class ExchangeGenesisCp(bpy.types.Operator):
    bl_idname = "bas.exchange_genesis_cp"
    bl_label = "Confirm exchange"
    bl_description = "Exchange Tripo credits for Genesis CP"
    bl_translation_context = OPS_TCTX
    bl_options = {"INTERNAL"}

    pack: bpy.props.IntProperty(options={"HIDDEN"})

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        from ..studio.account.genesis_cp import exchange_quote

        try:
            exchange_quote(self.pack)
        except ValueError:
            return {"CANCELLED"}
        return track_dialog(self, context.window_manager.invoke_props_dialog(
            self,
            width=420,
            confirm_text=_T("Confirm exchange"),
        ))

    def draw(self, _context: bpy.types.Context) -> None:
        from ..studio.account.genesis_cp import exchange_quote, format_genesis_cp
        from ..studio.account.tripo_status import format_credits

        try:
            quote = exchange_quote(self.pack)
        except ValueError:
            self.layout.label(text=_T("Exchange option unavailable"), icon="ERROR")
            return
        self.layout.label(
            text=_T("Spend {cost} Tripo credits").format(
                cost=format_credits(quote.cost_credits),
            ),
            translate=False,
        )
        self.layout.label(
            text=_T("Receive {cp} Genesis CP").format(
                cp=format_genesis_cp(quote.estimated_cp),
            ),
            translate=False,
        )

    def execute(self, _context: bpy.types.Context) -> set[str]:
        from ..studio.account import Account
        from ..studio.account.genesis_cp import exchange_quote
        from ..studio.account.tripo_status import format_credits

        account = Account.get_instance()
        if not account.is_logged_in():
            self.report({"ERROR"}, _T("Please sign in first"))
            return {"CANCELLED"}
        try:
            quote = exchange_quote(self.pack)
        except ValueError:
            self.report({"ERROR"}, _T("Exchange option unavailable"))
            return {"CANCELLED"}
        balance = account.tripo_balance
        if balance is not None and balance.available_credits < quote.cost_credits:
            self.report(
                {"ERROR"},
                _T("Need {cost} Tripo credits; available {available}").format(
                    cost=format_credits(quote.cost_credits),
                    available=format_credits(balance.available_credits),
                ),
            )
            return {"CANCELLED"}
        if not account.exchange_genesis_cp(self.pack):
            self.report({"WARNING"}, _T("Another exchange is still processing. Please try again in a moment."))
            return {"CANCELLED"}
        return {"FINISHED"}
