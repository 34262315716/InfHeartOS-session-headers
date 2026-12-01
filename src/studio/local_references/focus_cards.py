"""The part card display across frames: frozen while the view moves, laid out again once it settles.

While the view moves the cards keep their places and only their leaders follow
the markers; a moment after it stops, the cards move to their new places.
Markers appearing or disappearing, panels opening or closing, and the rail
moving while the view is still lay them out at once.
"""
from __future__ import annotations

from dataclasses import replace

from .focus_cards_layout import CardLayout, FocusCard, Point, Rect, card_layout, interpolate_rect, object_box


# After the view stops moving, the cards wait this long before moving to their new places.
SETTLE_SECONDS = .25
# A card glides to its new place in this long.
MOVE_SECONDS = .2


class FocusCards:
    """The current card layout and each card's drawn place; time is passed in, so tests drive it."""

    def __init__(self) -> None:
        self.layout = CardLayout()
        self._key: tuple = ()
        # The rail the layout stepped past; it moves with the view, so only a still view compares it.
        self._passable: tuple[Rect, ...] = ()
        # The projection the layout was made from, the latest one seen and when it arrived.
        self._laid_out = 0
        self._seen = 0
        self._changed_at = 0.0
        self._from: dict[str, Rect] = {}
        self._moved_at = 0.0

    def update(self, points: tuple[tuple[str, Point], ...], selection: Rect | None, area: Rect, unit: float, *,
               obstacles: tuple[Rect, ...], passable: tuple[Rect, ...], projection: int, now: float,
               reduced_motion: bool = False, pinned: frozenset[str] = frozenset()) -> CardLayout:
        """The layout to draw this frame; ``projection`` identifies the markers' current screen positions."""
        if projection != self._seen:
            self._seen, self._changed_at = projection, now
        key = (area, unit, obstacles, pinned, frozenset(identifier for identifier, _point in points))
        if key == self._key:
            if projection != self._laid_out:
                if now - self._changed_at < SETTLE_SECONDS:
                    return self.layout
            elif passable == self._passable:
                return self.layout
            # Otherwise the view is still and the rail moved on its own, pushed aside by a panel.
        box = object_box(selection, tuple(point for _identifier, point in points), unit)
        layout = card_layout(points, box, area, unit, obstacles=obstacles, passable=passable, pinned=pinned)
        if reduced_motion or layout.fallback or self.layout.fallback:
            self._from = {}
        else:
            self._from = {card.key: self.rect(card, now) for card in self.layout.cards}
            self._moved_at = now
        self._key, self._laid_out, self._passable, self.layout = key, projection, passable, layout
        return layout

    @property
    def waiting(self) -> bool:
        """The view moved since the layout was made: a later frame moves the cards."""
        return self._seen != self._laid_out

    def animating(self, now: float) -> bool:
        return bool(self._from) and now - self._moved_at < MOVE_SECONDS

    def rect(self, card: FocusCard, now: float) -> Rect:
        """Where ``card`` is drawn now: on its way from its previous place, or at its place."""
        start = self._from.get(card.key)
        progress = (now - self._moved_at) / MOVE_SECONDS
        if start is None or progress >= 1.0:
            return card.rect
        return interpolate_rect(start, card.rect, progress)

    def placed(self, card: FocusCard, now: float) -> FocusCard:
        return replace(card, rect=self.rect(card, now))

    def reset(self) -> None:
        self.layout = CardLayout()
        self._key = ()
        self._passable = ()
        self._laid_out = self._seen = 0
        self._from = {}


__all__ = ["FocusCards", "MOVE_SECONDS", "SETTLE_SECONDS"]
