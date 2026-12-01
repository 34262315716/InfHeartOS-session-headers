"""A shared-style, explicit confirmation for one metered card run."""
from slimgui import imgui

from ...i18n import _T
from ..gui.app.themes import get_theme
from ..gui.scene_surfaces import scene_button


class CardAgentChargeUI:
    def __init__(self, app, workspace):
        self.app, self.workspace = app, workspace
        self.window_rect = None
        self.control_rects = {}

    def draw_inline(self, charge, unit, width):
        """Render one frozen consent request inside the Activity detail window."""
        self.window_rect = None
        self._request_id = charge.action_id
        self.control_rects.clear()
        imgui.push_id("activity-charge:" + charge.action_id + ":" + str(id(charge)))
        try:
            imgui.text_colored(get_theme().palette.accent, _T("Usage-based cost"))
            imgui.text_wrapped(_T("This AI run is billed by actual usage. Its total cannot be fixed in advance."))
            if charge.policy.mode == "authorized":
                imgui.text_wrapped(_T("This separately confirmed run is outside the fixed-price authorization budget."))
            imgui.spacing()
            for key, label, confirm in (("confirm", "Confirm this AI run", True),
                                        ("cancel", "Keep without sending", False)):
                if scene_button("##CardAgentCharge:" + key, _T(label), size=(width, 36 * unit),
                                unit=unit, kind="tile", primary=confirm):
                    self.workspace.enqueue_agent_charge(charge.action_id, confirm)
                self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        finally:
            imgui.pop_id()
