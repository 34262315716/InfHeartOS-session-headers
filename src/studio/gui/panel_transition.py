"""Shared four-direction motion for the primary Studio surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from .app.animation import AnimationSystem, Easing, Tween
from . import effects_policy


class PanelEntranceEdge(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"


@dataclass(frozen=True)
class PanelEntranceState:
    offset: tuple[float, float]
    alpha: float
    progress: float


@dataclass(frozen=True)
class _EntranceSpec:
    offset: tuple[float, float]
    delay: float


_DURATION = 0.28
_MIN_ALPHA = 0.04
_SPECS = {
    PanelEntranceEdge.LEFT: _EntranceSpec((-48.0, 0.0), 0.0),
    PanelEntranceEdge.RIGHT: _EntranceSpec((48.0, 0.0), 0.035),
    PanelEntranceEdge.TOP: _EntranceSpec((0.0, -34.0), 0.07),
    PanelEntranceEdge.BOTTOM: _EntranceSpec((0.0, 42.0), 0.105),
}
_SETTLED = PanelEntranceState((0.0, 0.0), 1.0, 1.0)


class PanelEntranceTransition:
    """Own one staggered entrance/exit timeline for a Studio app instance."""

    def __init__(self, animation_system: AnimationSystem) -> None:
        self._animation_system = animation_system
        self._progress = {edge: 0.0 for edge in PanelEntranceEdge}
        self._tweens: list[Tween] = []
        self._is_exiting = False
        self._opaque = False
        self._exit_pending = 0
        self._exit_complete: Callable[[], None] | None = None
        self.restart()

    @property
    def is_exiting(self) -> bool:
        return self._is_exiting

    def restart(self, *, opaque: bool = False, duration: float = _DURATION,
                stagger: bool = True, from_current: bool = False) -> None:
        """Restart entry; customization uses a short, fully opaque reveal."""
        progress = self._progress.copy() if from_current else {
            edge: 0.0 for edge in PanelEntranceEdge
        }
        self.stop()
        self._opaque = opaque
        if effects_policy.reduced_motion():
            self._progress = {edge: 1.0 for edge in PanelEntranceEdge}
            return
        self._progress = progress
        for edge, spec in _SPECS.items():
            start = progress[edge]
            if start >= 1.0:
                continue
            tween = Tween(
                start,
                1.0,
                duration=max(1e-6, duration * (1.0 - start)),
                delay=spec.delay if stagger else 0.0,
                easing=Easing.ease_out_quad,
                on_update=lambda value, target=edge: self._set_progress(
                    target,
                    value,
                ),
            )
            self._tweens.append(self._animation_system.add(tween))

    def settle(self) -> None:
        """Finish an entry deterministically when its owning handoff expires."""
        self.stop()
        self._opaque = False
        self._progress = {edge: 1.0 for edge in PanelEntranceEdge}

    def start_exit(self, on_complete: Callable[[], None]) -> bool:
        """Animate every visible track out once, then invoke ``on_complete``."""
        if self._is_exiting:
            return False

        self._stop_tweens()
        self._is_exiting = True
        self._exit_complete = on_complete
        active_edges = [
            edge for edge in PanelEntranceEdge if self._progress[edge] > 0.0
        ]
        if not active_edges or effects_policy.reduced_motion():
            self._finish_exit()
            return True

        # Reverse the entrance stagger: bottom leaves first and left leaves last.
        latest_entrance_delay = max(_SPECS[edge].delay for edge in active_edges)
        self._exit_pending = len(active_edges)
        for edge in active_edges:
            progress = self._progress[edge]
            tween = Tween(
                progress,
                0.0,
                duration=max(_DURATION * progress, 1e-6),
                delay=latest_entrance_delay - _SPECS[edge].delay,
                easing=Easing.ease_in_quad,
                on_update=lambda value, target=edge: self._set_progress(
                    target,
                    value,
                ),
            ).on_complete(self._complete_exit_track)
            self._tweens.append(self._animation_system.add(tween))
        return True

    def stop(self) -> None:
        self._stop_tweens()
        self._is_exiting = False
        self._exit_pending = 0
        self._exit_complete = None

    def _stop_tweens(self) -> None:
        for tween in self._tweens:
            tween.stop()
        self._tweens.clear()

    def _complete_exit_track(self) -> None:
        if not self._is_exiting:
            return
        self._exit_pending -= 1
        if self._exit_pending <= 0:
            self._finish_exit()

    def _finish_exit(self) -> None:
        if not self._is_exiting:
            return
        for edge in PanelEntranceEdge:
            self._progress[edge] = 0.0
        callback = self._exit_complete
        self._tweens.clear()
        self._is_exiting = False
        self._exit_pending = 0
        self._exit_complete = None
        if callback is not None:
            callback()

    def _set_progress(self, edge: PanelEntranceEdge, value: float) -> None:
        self._progress[edge] = max(0.0, min(1.0, float(value)))

    def state(self, edge: PanelEntranceEdge | str) -> PanelEntranceState:
        edge = PanelEntranceEdge(edge)
        if effects_policy.reduced_motion():
            if self._is_exiting:
                # Let the existing completion callback finish outside drawing.
                return PanelEntranceState((0.0, 0.0), 0.0, 0.0)
            self._stop_tweens()
            self._progress = {item: 1.0 for item in PanelEntranceEdge}
            return _SETTLED
        progress = self._progress[edge]
        spec = _SPECS[edge]
        remaining = 1.0 - progress
        return PanelEntranceState(
            (
                spec.offset[0] * remaining,
                spec.offset[1] * remaining,
            ),
            1.0 if self._opaque else _MIN_ALPHA + (1.0 - _MIN_ALPHA) * progress,
            progress,
        )


def panel_entrance_state(
    app,
    edge: PanelEntranceEdge | str,
) -> PanelEntranceState:
    """Return settled state for lightweight hosts without the controller."""
    controller = getattr(app, "panel_entrance_transition", None)
    state = getattr(controller, "state", None)
    if not callable(state):
        return _SETTLED
    return state(edge)
