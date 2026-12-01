"""Card navigation while dragging, independent of asset payload ownership."""
from __future__ import annotations

import time


def panel_kind(panel):
    value = str(getattr(panel, "value", panel)).lower()
    return "genesis" if value == "ai_agent" else value.removesuffix("_generation")


def card_panel_kinds(card):
    kind = getattr(card, "kind", "")
    if kind == "prompt":
        command = getattr(card, "source", "") == "command" or str(getattr(card, "base_card_id", "")).startswith("command:")
        return ("genesis",) if command else ("genesis", "image", "video", "model")
    if kind == "agent":
        return ("genesis",)
    if kind == "preset":
        target = panel_kind(getattr(card, "preset", {}).get("generation_type", ""))
        return (target,) if target in {"image", "video", "model"} else ()
    return ()


class CardPanelNavigation:
    """Only preview navigation; a completed drop separately binds execution."""
    delay = .5

    def __init__(self, app, *, clock=None):
        self.app = app
        self.clock = clock or time.monotonic
        self.targets = {}
        self.original = None
        self.active = False
        self.hover = None
        self.started = 0.
        self.allowed = ()

    def begin(self, card):
        self.original = getattr(self.app, "active_panel", None)
        self.active = True
        self.allowed = card_panel_kinds(card)
        self.hover = None

    def register(self, panel, pmin, pmax):
        self.targets[panel] = (tuple(pmin), tuple(pmax), self.clock())

    def target_at(self, position):
        if not self.active or position is None:
            return None
        now = self.clock()
        for panel, (lo, hi, seen) in self.targets.items():
            if now - seen < .3 and panel_kind(panel) in self.allowed and lo[0] <= position[0] < hi[0] and lo[1] <= position[1] < hi[1]:
                return panel
        return None

    def tick(self, position, *, blocked=False):
        panel = None if blocked else self.target_at(position)
        if panel != self.hover:
            self.hover, self.started = panel, self.clock()
        if panel is not None and self.clock() - self.started >= self.delay and panel != self.app.active_panel:
            self.app.preview_drag_panel(panel)
        return panel

    @property
    def progress(self):
        return min(1., max(0., (self.clock() - self.started) / self.delay)) if self.hover is not None else 0.

    def finish(self, accepted):
        if self.active and self.original is not None and self.app.active_panel != self.original:
            if accepted:
                self.app.commit_drag_panel()
            else:
                self.app.preview_drag_panel(self.original)
        self.original = self.hover = None
        self.active = False
        self.allowed = ()
