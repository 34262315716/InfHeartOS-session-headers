"""Switch a Properties tab, light a row with Blender's own search or filter the Outliner, and put it back.

A guide step may name the Properties editor with a tab and a label, or the
Outliner with a label. While the step plays, the reveal switches the tab when
the Agent's pointer reaches it, then searches for the label (Properties) or
filters for it (Outliner), so Blender itself lights the row. In guide mode the
tab is the user's to click: the plan never switches it, and its search time is
set once the user has opened the tab (the same run, a later time). Leaving the step
restores the search or filter text it set, never text the user typed in the
meantime. The tab stays where the guide took the user; "back to the previous
tab" restores it after clearing the search and letting the editor redraw
(changed in one update, Blender keeps the panels collapsed).

Every write runs on the Studio modal timer (``schedule_action``) or a
``bpy.app.timers`` callback, never in a draw callback. Nothing else in Blender
is changed.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

import bpy

from ...logger import logger

if TYPE_CHECKING:
    from ..panels.app import AIStudio


# Blender needs a redraw between clearing a search and switching the tab.
_TAB_AFTER_CLEAR = .15
_ENUM_ITEMS = re.compile(r"\(([^)]*)\)")


@dataclass(frozen=True)
class RevealPlan:
    """One run of a guide step on one editor; ``tab_at`` and ``label_at`` are clock times (``inf``: not yet)."""

    run: tuple[int, int, int]
    area_key: int
    ui_type: str
    tab: str = ""
    label: str = ""
    tab_at: float = 0.
    label_at: float = 0.


def find_area(area_key: int) -> bpy.types.Area | None:
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.as_pointer() == area_key:
                return area
    return None


def shown_tabs(space: bpy.types.SpaceProperties) -> tuple[str, ...]:
    """The tabs the navigation bar shows now, in order.

    Blender lists an enum's items for the current context when it refuses a
    value, so asking for an unknown tab reads them without changing anything.
    """
    try:
        space.context = "__INFHEARTOS_NO_TAB__"
    except TypeError as error:
        found = _ENUM_ITEMS.search(str(error))
        if found is not None:
            return tuple(item.strip().strip("'\"") for item in found.group(1).split(",") if item.strip())
    return ()


def tab_name(tab: str) -> str:
    """A tab's interface name in the current language ("Render" in English)."""
    items = bpy.types.SpaceProperties.bl_rna.properties["context"].enum_items
    item = items.get(tab)
    return bpy.app.translations.pgettext_iface(item.name) if item is not None else tab


class EditorReveal:
    """The one editor change a guide holds at a time."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._plan: RevealPlan | None = None
        self._original_text = ""
        self._shown_text = ""
        self._tab_requested = False
        self._label_requested = False
        # The guide whose tab changes are held, and each editor's tab before that guide switched it.
        self._guide = 0
        self._tab_origin: dict[int, str] = {}
        # Read on the timer when a step starts: the Properties tabs shown for the active object.
        self.tabs: tuple[str, ...] = ()
        self.entries = 0
        # The tab this guide switched to, while the user has not gone back.
        self.switched_tab = ""

    @property
    def plan(self) -> RevealPlan | None:
        return self._plan

    def _same(self, plan: RevealPlan | None) -> bool:
        """The same run on the same editor and target, whatever its times."""
        current = self._plan
        if plan is None or current is None:
            return plan is current
        return (plan.run, plan.area_key, plan.tab, plan.label) == (current.run, current.area_key, current.tab,
                                                                    current.label)

    def update(self, plan: RevealPlan | None, now: float) -> None:
        """The current step's plan this frame; a new run first puts the previous one back."""
        if self._same(plan):
            # A guide-mode step learns when the user opened its tab; that only moves its times.
            self._plan = plan
        else:
            if self._plan is not None:
                self._restore_text()
            self._plan = plan
            self._original_text = self._shown_text = ""
            self._tab_requested = self._label_requested = False
            self.tabs, self.entries = (), 0
            if plan is not None and plan.run[0] != self._guide:
                self.forget()
                self._guide = plan.run[0]
            if plan is not None:
                self._schedule(self._read)
        if plan is None:
            return
        if plan.tab and not self._tab_requested and now >= plan.tab_at:
            self._tab_requested = True
            self._schedule(self._switch)
        if plan.label and not self._label_requested and now >= plan.label_at:
            self._label_requested = True
            self._schedule(self._search)

    def forget(self) -> None:
        """The guide is gone: the tabs it switched stay, and so does the user's way of working."""
        self._guide = 0
        self._tab_origin = {}
        self.switched_tab = ""

    def back_to_tab(self) -> None:
        """Return the Properties editor to the tab it showed before the guide."""
        plan = self._plan
        tab = self._tab_origin.get(plan.area_key, "") if plan is not None else ""
        if plan is None or not tab:
            return
        self._restore_text()
        self._shown_text = ""
        self.switched_tab = ""

        def switch() -> None:
            area = find_area(plan.area_key)
            if area is None or area.type != "PROPERTIES":
                return None
            try:
                area.spaces.active.context = tab
            except TypeError:
                logger.debug("The previous Properties tab is no longer shown: %s", tab)
            area.tag_redraw()
            return None
        bpy.app.timers.register(switch, first_interval=_TAB_AFTER_CLEAR)

    def close(self) -> None:
        self.update(None, 0.)
        self.forget()

    def _schedule(self, action: Callable[[RevealPlan], None]) -> None:
        plan = self._plan

        def run(_context: bpy.types.Context | None) -> None:
            if plan is not None and self._same(plan):
                action(plan)
        self.app.schedule_action(run)

    def _read(self, plan: RevealPlan) -> None:
        area = find_area(plan.area_key)
        if area is None:
            return
        space = area.spaces.active
        if area.type == "PROPERTIES":
            self._tab_origin.setdefault(plan.area_key, space.context)
            self._original_text = space.search_filter
            self.tabs = shown_tabs(space)
            self.entries = len(space.tab_search_results)
        elif area.type == "OUTLINER":
            self._original_text = space.filter_text

    def _switch(self, plan: RevealPlan) -> None:
        area = find_area(plan.area_key)
        if area is None or area.type != "PROPERTIES":
            return
        space = area.spaces.active
        if plan.tab not in (self.tabs or shown_tabs(space)):
            return
        space.context = plan.tab
        self.switched_tab = plan.tab if plan.tab != self._tab_origin.get(plan.area_key, plan.tab) else ""
        self.entries = len(space.tab_search_results)
        area.tag_redraw()

    def _search(self, plan: RevealPlan) -> None:
        area = find_area(plan.area_key)
        if area is None:
            return
        space = area.spaces.active
        if area.type == "PROPERTIES":
            text = bpy.app.translations.pgettext_iface(plan.label)
            space.search_filter = text
        elif area.type == "OUTLINER":
            text = plan.label
            space.filter_text = text
        else:
            return
        self._shown_text = text
        area.tag_redraw()

    def _restore_text(self) -> None:
        """Put back the search or filter text, unless the user changed it since."""
        plan, shown, original = self._plan, self._shown_text, self._original_text
        if plan is None or not shown:
            return

        def restore(_context: bpy.types.Context | None) -> None:
            area = find_area(plan.area_key)
            if area is None:
                return
            space = area.spaces.active
            if area.type == "PROPERTIES" and space.search_filter == shown:
                space.search_filter = original
            elif area.type == "OUTLINER" and space.filter_text == shown:
                space.filter_text = original
            area.tag_redraw()
        self.app.schedule_action(restore)
