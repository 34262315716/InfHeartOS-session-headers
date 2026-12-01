"""Shared compact source navigation for activity and history details."""
from __future__ import annotations


def draw_source_navigation(app, locations, key, *, size=(0, 32)):
    from slimgui import imgui
    from ..core.source_locations import merge_source_locations
    from ..gui.widgets import CustomWidgets
    from ...i18n import _T

    locations = merge_source_locations(locations)
    if not locations or getattr(app, "spaces", None) is None:
        return False
    popup = "##TaskSources:" + key
    clicked = CustomWidgets.button(_T("Locate source") + "##" + key, size)
    if clicked:
        if len(locations) == 1:
            app.spaces.request_locate_source(locations[0])
        else:
            imgui.open_popup(popup)
    if imgui.begin_popup(popup):
        try:
            for index, location in enumerate(locations):
                label = location["scene_name"] or _T("Creative spaces")
                if imgui.selectable(label + "##source:" + str(index))[0]:
                    app.spaces.request_locate_source(location)
                    imgui.close_current_popup()
        finally:
            imgui.end_popup()
    return clicked
