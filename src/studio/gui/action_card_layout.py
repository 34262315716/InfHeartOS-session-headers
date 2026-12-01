"""Bounded horizontal hand geometry and complete pointer-gesture ownership."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot


Rect = tuple[float, float, float, float]


def contains(rect, position):
    return bool(rect and position is not None and rect[0] <= position[0] < rect[0] + rect[2]
                and rect[1] <= position[1] < rect[1] + rect[3])


def intersects(a, b):
    return bool(a and b and a[0] < b[0] + b[2] and a[0] + a[2] > b[0]
                and a[1] < b[1] + b[3] and a[1] + a[3] > b[1])


def mix_rect(a, b, progress):
    t = min(1., max(0., float(progress)))
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def snap_rect(rect, scale=1.):
    """Snap origin and extent separately in physical pixels, avoiding shimmer."""
    scale = max(.001, float(scale))
    x, y, w, h = rect
    return round(x * scale) / scale, round(y * scale) / scale, round(w * scale) / scale, round(h * scale) / scale


@dataclass(frozen=True)
class ActionCardLayout:
    cards: tuple[Rect, ...] = ()
    expanded_cards: tuple[Rect, ...] = ()
    hand: Rect | None = None
    controls: Rect | None = None
    settings: Rect | None = None
    previous: Rect | None = None
    next: Rect | None = None
    versions: Rect | None = None
    offset: int = 0
    capacity: int = 0
    tasks: Rect | None = None
    task_capacity: int = 0
    task_toggle: Rect | None = None

    @property
    def card(self):
        return self.cards[0] if self.cards else None

    @property
    def expanded(self):
        return self.expanded_cards[0] if self.expanded_cards else None


def action_card_layout(safe, *, count=1, offset=0, unit=1., controls=False, settings=False,
                       show_hand=True, versions=False, obstacles=(), task_count=0, task_toggle=False):
    """Bottom-anchored hand with its compact task strip directly above it.

    Hover envelopes are allocated before placement. Explicit details sit next
    to this stack or above it; very small hosts prioritize reachable tasks.
    """
    unit = max(.001, float(unit))
    x0, y0, x1, y1 = map(float, safe)
    pad, gap, rail = 12 * unit, 12 * unit, 30 * unit
    x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
    width, height = x1 - x0, y1 - y0
    if width < 80 * unit or height < 50 * unit:
        return ActionCardLayout()
    count = max(0, int(count)) if show_hand else 0
    task_count = max(0, int(task_count))
    card_w, card_h = 128 * unit, 183 * unit
    hover_w, hover_h = 140 * unit, 200 * unit
    hand_h = (245 if width < 170 * unit else 211) * unit
    task_h = 52 * unit if task_count else 0.
    task_extra = task_h + gap if task_count else 0.
    capacity = min(count, max(0, int((width - rail) // (card_w + gap))))
    if count and capacity == 0 and width >= hover_w:
        capacity = 1
    hand_w = min(width, capacity * (card_w + gap) + rail) if capacity else 0.
    stack_h = hand_h + task_extra if capacity else task_h
    stack_w = hand_w if capacity else min(510 * unit, width) if task_count else 0.
    stack = (x0 + (width - stack_w) / 2, y1 - stack_h, stack_w, stack_h) if stack_w else None
    for obstacle in obstacles:
        if intersects(stack, obstacle) and obstacle[1] - y0 > stack_h + gap:
            y1 = min(y1, obstacle[1] - gap)
            stack = (stack[0], y1 - stack_h, stack_w, stack_h)
    height = max(0., y1 - y0)
    panel = None
    if controls or settings:
        panel_w = min(378 * unit, width)
        panel_h = min((300 if settings else 260) * unit, height)
        if stack and width >= stack_w + gap + panel_w and height >= max(stack_h, panel_h):
            group_x = x0 + (width - stack_w - gap - panel_w) / 2
            stack = (group_x, y1 - stack_h, stack_w, stack_h)
            panel = (group_x + stack_w + gap, y1 - panel_h, panel_w, panel_h)
        elif stack and height >= stack_h + gap + panel_h:
            panel = (x0 + (width - panel_w) / 2, y1 - stack_h - gap - panel_h, panel_w, panel_h)
        else:
            capacity = 0
            if task_count and height >= task_h + gap + 60 * unit:
                stack_w = min(510 * unit, width)
                stack = (x0 + (width - stack_w) / 2, y1 - task_h, stack_w, task_h)
                panel_h = min(panel_h, height - task_h - gap)
                panel = (x0 + (width - panel_w) / 2, stack[1] - gap - panel_h, panel_w, panel_h)
            else:
                stack = None
                panel = (x0 + (width - panel_w) / 2, y1 - panel_h, panel_w, panel_h)
    elif height < stack_h:
        capacity = 0
        stack_w = min(510 * unit, width)
        stack = (x0 + (width - stack_w) / 2, y1 - task_h, stack_w, task_h) if task_count and height >= task_h else None
    task_rect = None
    task_capacity = 0
    candidate = None
    if stack:
        sx, sy, sw, sh = stack
        if task_count:
            task_rect = (sx, sy, sw, task_h)
            task_capacity = min(3, task_count, max(0, int((sw - 3 * unit) // (113 * unit))))
            if task_capacity == 0 and sw >= 96 * unit:
                task_capacity = 1
        if capacity:
            candidate = (sx, sy + task_extra, sw, hand_h)
    visible_offset = min(max(0, int(offset)), max(0, count - capacity)) if capacity else 0
    cards, expanded, gear, prev, nxt, toggle = (), (), None, None, None, None
    if capacity and candidate:
        hx, hy, hw, hh = candidate
        if hw >= capacity * (card_w + gap) + rail - .001:
            card_x = hx + 6 * unit
            gear = (hx + hw - 26 * unit, hy + hh - 26 * unit, 26 * unit, 26 * unit)
            toggle = (gear[0], gear[1] - 32 * unit, 26 * unit, 26 * unit) if task_toggle else None
            if count > capacity:
                lift = 32 * unit if task_toggle else 0.
                prev = (gear[0], gear[1] - 64 * unit - lift, 26 * unit, 26 * unit)
                nxt = (gear[0], gear[1] - 32 * unit - lift, 26 * unit, 26 * unit)
        else:
            card_x = hx + (hw - card_w) / 2
            gear = (hx + hw - 25 * unit, hy, 25 * unit, 25 * unit)
            toggle = (gear[0] - 31 * unit, hy, 25 * unit, 25 * unit) if task_toggle else None
            if count > capacity:
                prev = (hx, hy, 25 * unit, 25 * unit)
                nxt = (hx + 31 * unit, hy, 25 * unit, 25 * unit)
        base_y = hy + hh - card_h
        cards = tuple((card_x + i * (card_w + gap), base_y, card_w, card_h) for i in range(capacity))
        expanded = tuple((x - 6 * unit, y + card_h - hover_h - 5 * unit, hover_w, hover_h) for x, y, _, _ in cards)
    if task_toggle and candidate is None:
        # A hidden or unavailable hand must never strand an open task surface.
        # Reserve a separate bottom row so its toggle cannot overlap details.
        sx0, sy0, sx1, sy1 = map(float, safe)
        nested = action_card_layout((sx0, sy0, sx1, sy1 - 38 * unit), count=0, unit=unit,
                                    controls=controls, settings=settings, show_hand=False,
                                    versions=versions, obstacles=obstacles, task_count=task_count)
        anchor = nested.tasks or nested.controls or nested.versions
        tx = min(x1 - 26 * unit, anchor[0] + anchor[2] - 26 * unit) if anchor else x0 + (width - 26 * unit) / 2
        return replace(nested, task_toggle=(tx, sy1 - pad - 26 * unit, 26 * unit, 26 * unit))
    version_rect = None
    if versions:
        vw, vh = min(154 * unit, width), 30 * unit
        top = min(rect[1] for rect in (stack, panel) if rect) if stack or panel else y1
        if (stack or panel) and top - y0 >= vh + gap:
            anchor = stack or panel
            version_rect = (anchor[0], top - vh - gap, vw, vh)
        elif panel is None and stack is None:
            version_rect = (x0 + (width - vw) / 2, y1 - vh, vw, vh)
    return ActionCardLayout(cards, expanded, candidate, panel, gear, prev, nxt, version_rect,
                            visible_offset, capacity, task_rect, task_capacity, toggle)


def drag_indicator_rect(position, safe, *, unit=1., width=230.):
    """Small action label, never another card or asset preview."""
    x0, y0, x1, y1 = map(float, safe)
    margin = 8 * unit
    w, h = min(width * unit, max(0., x1 - x0 - margin * 2)), 54 * unit
    x = min(max(position[0] + 18 * unit, x0 + margin), x1 - margin - w)
    y = min(max(position[1] + 16 * unit, y0 + margin), y1 - margin - h)
    return x, y, w, h


def dragged_card_layout(position, safe, *, unit=1.):
    """One complete resting-size card offset from the drop point.

    Prefer the right side, flip left at the edge and only shrink as a last
    resort on a host smaller than the card. The label travels with the card;
    neither rect is an input target.
    """
    unit = max(.001, float(unit))
    x0, y0, x1, y1 = map(float, safe)
    margin, gap = 8 * unit, 18 * unit
    label_h, label_gap = 26 * unit, 5 * unit
    fit = min(1., max(.05, (x1 - x0 - margin * 2) / (128 * unit)),
              max(.05, (y1 - y0 - margin * 2) / (214 * unit)))
    render_unit = unit * fit
    w, h = 128 * render_unit, 183 * render_unit
    label_h, label_gap = 26 * render_unit, 5 * render_unit
    px, py = position
    right = px + gap
    left = px - gap - w
    if right + w <= x1 - margin:
        x = right
    elif left >= x0 + margin:
        x = left
    else:
        x = min(max(right, x0 + margin), x1 - margin - w)
    y = min(max(py - h * .28, y0 + margin), y1 - margin - h - label_h - label_gap)
    return (x, y, w, h), (x, y + h + label_gap, w, label_h), render_unit


@dataclass
class CardPointer:
    """A cancelled gesture still owns its later release to stop scene clicks."""
    origin: tuple[float, float] | None = None
    position: tuple[float, float] | None = None
    dragging: bool = False
    release_pending: bool = False

    @property
    def active(self):
        return self.origin is not None

    @property
    def owns_release(self):
        return self.active or self.release_pending

    def press(self, position):
        self.origin = self.position = tuple(position)
        self.dragging = False
        self.release_pending = True

    def move(self, position, *, threshold=8.):
        self.position = tuple(position)
        if self.origin is not None and hypot(position[0] - self.origin[0], position[1] - self.origin[1]) >= threshold:
            self.dragging = True
        return self.dragging

    def release(self):
        result = "drag" if self.dragging else "click" if self.active else "cancelled" if self.release_pending else "none"
        self.origin = None
        self.dragging = self.release_pending = False
        return result

    def cancel(self):
        self.release_pending = self.release_pending or self.active
        self.origin = None
        self.dragging = False
