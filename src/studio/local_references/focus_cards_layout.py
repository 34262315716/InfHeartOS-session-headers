"""Part cards around an object: columns, stacking, overflow and leaders, independent of Blender and ImGui.

Every visible marker gets a card (its crop and name) in a column left or right
of the object, and a leader runs from the card to the marker, so the object
itself stays uncovered. Sizes are design pixels multiplied by ``unit``.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import floor


Rect = tuple[float, float, float, float]
Point = tuple[float, float]

CARD_WIDTH = 164.0
CARD_HEIGHT = 142.0
# The thumbnail inside the card's 8-pixel padding, and the name line below it.
CARD_PADDING = 8.0
CARD_IMAGE_HEIGHT = 96.0
# Between stacked cards, and between the object and its columns.
CARD_GAP = 12.0
CARD_OUTSET = 56.0
# The last card of a full column, which lists the parts that did not fit.
MORE_HEIGHT = 58.0
# Columns keep this far from panels and the object rail.
OBSTACLE_GAP = 12.0
# A leader turns toward its marker this far outside the object.
ELBOW = 6.0
# The object's box: its screen rectangle and markers, plus this margin.
BOX_MARGIN = 8.0


@dataclass(frozen=True)
class FocusCard:
    """One card: a marker's (``ids`` holds its id) or a column's overflow card listing the rest."""
    key: str
    rect: Rect
    side: str
    ids: tuple[str, ...]
    overflow: bool = False


@dataclass(frozen=True)
class CardLayout:
    """The cards of one frame; ``fallback`` means no column fits, so markers show their names instead."""
    cards: tuple[FocusCard, ...] = ()
    box: Rect = (0.0, 0.0, 0.0, 0.0)
    fallback: bool = False


def object_box(selection: Rect | None, points: tuple[Point, ...], unit: float) -> Rect:
    """The area the cards surround: the object's screen rectangle with every marker in it, plus a margin."""
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    if selection is not None:
        xs += [selection[0], selection[2]]
        ys += [selection[1], selection[3]]
    if not xs:
        return (0.0, 0.0, 0.0, 0.0)
    margin = BOX_MARGIN * unit
    return (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)


def _overlaps_x(rect: Rect, left: float, right: float) -> bool:
    return rect[0] < right and rect[2] > left


def _column_x(side: str, box: Rect, area: Rect, unit: float, passable: tuple[Rect, ...]) -> float | None:
    """The column's left edge beside ``box``, stepped past the object rail; None when it leaves the area."""
    width, gap = CARD_WIDTH * unit, OBSTACLE_GAP * unit
    x = box[0] - CARD_OUTSET * unit - width if side == "L" else box[2] + CARD_OUTSET * unit
    for _step in range(len(passable) + 1):
        hit = next((rect for rect in passable if _overlaps_x(rect, x - gap, x + width + gap)
                    and rect[1] < box[3] and rect[3] > box[1]), None)
        if hit is None:
            break
        x = hit[0] - gap - width if side == "L" else hit[2] + gap
    return x if area[0] <= x and x + width <= area[2] else None


def _free_intervals(x: float, area: Rect, unit: float, obstacles: tuple[Rect, ...]) -> list[tuple[float, float]]:
    """The column's vertical spans that no panel covers."""
    width, gap = CARD_WIDTH * unit, OBSTACLE_GAP * unit
    intervals = [(area[1], area[3])]
    for rect in obstacles:
        if not _overlaps_x(rect, x - gap, x + width + gap):
            continue
        low, high = rect[1] - gap, rect[3] + gap
        intervals = [piece for top, bottom in intervals
                     for piece in ((top, min(bottom, low)), (max(top, high), bottom)) if piece[1] > piece[0]]
    height = CARD_HEIGHT * unit
    return [(top, bottom) for top, bottom in intervals if bottom - top >= height]


def _capacity(intervals: list[tuple[float, float]], unit: float) -> list[int]:
    step, gap = (CARD_HEIGHT + CARD_GAP) * unit, CARD_GAP * unit
    return [max(0, floor((bottom - top + gap) / step)) for top, bottom in intervals]


def _room_above_more(interval: tuple[float, float], unit: float) -> int:
    """The cards a span holds above the overflow card, which is shorter than a card."""
    top, bottom = interval
    return max(0, floor((bottom - top - MORE_HEIGHT * unit) / ((CARD_HEIGHT + CARD_GAP) * unit)))


def _stack(slots: list[tuple[float, float]], top: float, bottom: float, gap: float) -> list[float]:
    """Tops for ``slots`` (desired top, height) in order, inside [top, bottom], as close to the desired as they fit."""
    tops = []
    edge = top - gap
    for desired, height in slots:
        value = max(desired, edge + gap)
        tops.append(value)
        edge = value + height
    floor_edge = bottom + gap
    for index in range(len(slots) - 1, -1, -1):
        tops[index] = min(tops[index], floor_edge - gap - slots[index][1])
        floor_edge = tops[index]
    edge = top - gap
    for index, (_desired, height) in enumerate(slots):
        tops[index] = max(tops[index], edge + gap)
        edge = tops[index] + height
    return tops


def _place_column(side: str, x: float, entries: list[tuple[str, Point]], intervals: list[tuple[float, float]],
                  capacities: list[int], unit: float, pinned: frozenset[str]) -> list[FocusCard]:
    """Stack one column's cards in marker order; the last slot lists the markers that do not fit."""
    def order(entry: tuple[str, Point]) -> tuple[float, float]:
        return entry[1][1], entry[1][0]

    entries = sorted(entries, key=order)
    height, more_height, gap = CARD_HEIGHT * unit, MORE_HEIGHT * unit, CARD_GAP * unit
    shown, rest = entries, []
    if len(entries) > sum(capacities):
        capacities = capacities[:-1] + [_room_above_more(intervals[-1], unit)]
        count = sum(capacities)
        shown, rest = entries[:count], entries[count:]
        kept = [entry for entry in rest if entry[0] in pinned]
        dropped = [entry for entry in reversed(shown) if entry[0] not in pinned][:len(kept)]
        if kept and len(dropped) == len(kept):
            # The marker whose details are open keeps its card; the lowest other card makes way.
            shown = sorted([entry for entry in shown if entry not in dropped] + kept, key=order)
            rest = sorted([entry for entry in rest if entry not in kept] + dropped, key=order)
    slots: list[tuple[str, tuple[str, ...], float, float, bool]] = [
        (identifier, (identifier,), point[1] - height * .5, height, False) for identifier, point in shown]
    if rest:
        below = slots[-1][2] + height + gap if slots else intervals[0][0]
        slots.append(("more:" + side, tuple(identifier for identifier, _point in rest), below, more_height, True))
    # Fill the spans top to bottom: a slot moves on to the next span when this one is full,
    # or when its marker lies below it and the later spans still hold every remaining slot.
    groups: list[list[int]] = [[] for _interval in intervals]
    span = 0
    for index, slot in enumerate(slots):
        remaining = len(slots) - index
        while span + 1 < len(intervals) and (
                len(groups[span]) >= capacities[span]
                or (slot[2] + slot[3] * .5 > intervals[span][1] and sum(capacities[span + 1:]) >= remaining)):
            span += 1
        groups[span].append(index)
    cards = []
    width = CARD_WIDTH * unit
    for (top, bottom), members in zip(intervals, groups):
        if not members:
            continue
        tops = _stack([(slots[index][2], slots[index][3]) for index in members], top, bottom, gap)
        for index, value in zip(members, tops):
            key, ids, _desired, slot_height, overflow = slots[index]
            cards.append(FocusCard(key, (x, value, x + width, value + slot_height), side, ids, overflow))
    return cards


def card_layout(points: tuple[tuple[str, Point], ...], box: Rect, area: Rect, unit: float, *,
                obstacles: tuple[Rect, ...] = (), passable: tuple[Rect, ...] = (),
                pinned: frozenset[str] = frozenset()) -> CardLayout:
    """Cards for ``points`` (marker id, screen point) in columns beside ``box``.

    ``obstacles`` (panels) take the column spans they cover; ``passable``
    rectangles (the object rail) push the column outward instead. Each marker
    goes to its nearer side, and to the other side once a column is full; a
    column that still cannot hold its markers ends with an overflow card, which
    never takes a ``pinned`` marker (the one whose details are open).
    """
    if not points:
        return CardLayout(box=box)
    columns: dict[str, tuple[float, list[tuple[float, float]], list[int]]] = {}
    for side in ("L", "R"):
        x = _column_x(side, box, area, unit, passable)
        if x is None:
            continue
        intervals = _free_intervals(x, area, unit, obstacles)
        capacities = _capacity(intervals, unit)
        if sum(capacities):
            columns[side] = (x, intervals, capacities)
    if not columns:
        return CardLayout(box=box, fallback=True)
    middle = (box[0] + box[2]) * .5
    sides: dict[str, list[tuple[str, Point]]] = {"L": [], "R": []}
    for identifier, point in points:
        side = "L" if point[0] < middle else "R"
        sides[side if side in columns else ("R" if side == "L" else "L")].append((identifier, point))
    if len(columns) == 2:
        for source, target in (("L", "R"), ("R", "L")):
            spare = sum(columns[target][2]) - len(sides[target])
            while len(sides[source]) > sum(columns[source][2]) and spare > 0:
                # The marker nearest the middle crosses over.
                nearest = min(sides[source], key=lambda entry: abs(entry[1][0] - middle))
                sides[source].remove(nearest)
                sides[target].append(nearest)
                spare -= 1
    cards: list[FocusCard] = []
    for side, (x, intervals, capacities) in columns.items():
        if sides[side]:
            cards.extend(_place_column(side, x, sides[side], intervals, capacities, unit, pinned))
    return CardLayout(tuple(cards), box)


def leader_path(card: FocusCard, point: Point, box: Rect, unit: float) -> tuple[Point, Point, Point]:
    """From the card's inner edge, level to the object's edge, then straight to the marker."""
    middle = (card.rect[1] + card.rect[3]) * .5
    if card.side == "L":
        start = (card.rect[2], middle)
        elbow = min(max(start[0], box[0] - ELBOW * unit), max(start[0], point[0]))
    else:
        start = (card.rect[0], middle)
        elbow = max(min(start[0], box[2] + ELBOW * unit), min(start[0], point[0]))
    return start, (elbow, middle), point


def interpolate_rect(start: Rect, end: Rect, progress: float) -> Rect:
    """Ease-out between two rectangles, for a card moving to its new place."""
    eased = 1.0 - (1.0 - min(1.0, max(0.0, progress))) ** 3
    return tuple(a + (b - a) * eased for a, b in zip(start, end))


__all__ = ["BOX_MARGIN", "CARD_GAP", "CARD_HEIGHT", "CARD_IMAGE_HEIGHT", "CARD_OUTSET", "CARD_PADDING",
           "CARD_WIDTH", "CardLayout", "FocusCard", "MORE_HEIGHT", "card_layout", "interpolate_rect",
           "leader_path", "object_box"]
