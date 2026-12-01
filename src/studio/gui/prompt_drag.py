"""UI-agnostic native drag/drop controller for prompt payloads.

Prompt cards carry text and therefore use a transport separate from
``AssetDragPayload``.  This module owns the native ImGui source/target bridge,
visible target geometry, and one-shot release contract.  It deliberately does
not know how a prompt is inserted or submitted; callers provide the predicate
and release callback for each target.

The controller has no Blender dependency.  SlimGUI is optional so its state
machine and target-resolution behavior can be tested in a normal Python
process.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import json
from typing import Callable, Protocol
from uuid import uuid4

PROMPT_DRAG_PAYLOAD_TYPE = "IHO_PROMPT_DRAG"
MAX_PROMPT_DRAG_BYTES = 512 * 1024

try:
    from slimgui import imgui
except ImportError:  # pragma: no cover - pure controller tests do not load SlimGUI
    imgui = None

try:
    from ..prompt_optimizer.drag_payload import PromptDragPayload as _PromptDragPayload
except ImportError:  # Payload is a sibling feature and may be installed later.
    _PromptDragPayload = None

Vec2 = tuple[float, float]
Rect = tuple[Vec2, Vec2]
RectInput = Rect | tuple[float, float, float, float]
Revision = str | int | tuple[str, ...] | None


class PromptPayload(Protocol):
    """The minimal runtime contract supplied by the prompt payload module."""

    def to_bytes(self) -> bytes:
        ...


@dataclass(frozen=True)
class PromptDropVerdict:
    """The current target's answer for a payload at a pointer position."""

    accepted: bool
    target_key: str = ""
    label: str = ""
    reason: str = ""
    priority: int = 0
    revision: Revision = None
    frame_id: int = 0

    @property
    def accepts(self) -> bool:
        """Alias useful to drawing code that uses ``accepts`` terminology."""
        return self.accepted


AcceptResult = bool | str | PromptDropVerdict
Accepts = Callable[[PromptPayload], AcceptResult] | bool
DropHandler = Callable[[PromptPayload], bool | None]


@dataclass(frozen=True)
class PromptDropTarget:
    """A target registered for one target frame.

    ``rect`` is normalized to ``((x0, y0), (x1, y1))``.  ``revision`` is an
    immutable destination identity captured with the target geometry and
    checked again at commit.
    """

    key: str
    rect: Rect
    accepts: Accepts
    on_drop: DropHandler
    label: str = ""
    priority: int = 0
    revision: Revision = None
    frame_id: int = 0
    order: int = 0

    def contains(self, position: Vec2) -> bool:
        """Return whether a screen-space point is inside this target."""
        (x0, y0), (x1, y1) = self.rect
        return x0 <= position[0] < x1 and y0 <= position[1] < y1


@dataclass(frozen=True)
class PromptDropResult:
    """Terminal outcome of a prompt drag gesture."""

    status: str
    accepted: bool = False
    target_key: str = ""
    label: str = ""
    reason: str = ""
    drop_id: str = ""
    payload: PromptPayload | None = None

    @property
    def committed(self) -> bool:
        return self.status == "committed"

    @property
    def rejected(self) -> bool:
        return self.status in {"rejected", "duplicate"}

    @property
    def cancelled(self) -> bool:
        return self.status == "cancelled"

    def __bool__(self) -> bool:
        return self.accepted


def _normalize_rect(rect: RectInput) -> Rect:
    """Normalize either two points or a four-number rectangle."""
    if len(rect) == 2:
        lo, hi = rect
        x0, y0 = float(lo[0]), float(lo[1])
        x1, y1 = float(hi[0]), float(hi[1])
    else:
        x0, y0, x1, y1 = (float(value) for value in rect)
    return (min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1))


def _payload_bytes(payload: PromptPayload | bytes | bytearray) -> bytes:
    """Serialize a payload while enforcing a bounded native transfer."""
    if isinstance(payload, (bytes, bytearray)):
        raw = bytes(payload)
    else:
        raw = payload.to_bytes()
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_PROMPT_DRAG_BYTES:
        raise ValueError("Invalid or oversized prompt drag payload")
    return raw


def _decode_payload(raw: bytes) -> PromptPayload | None:
    """Decode the installed optimizer payload without importing Blender."""
    if _PromptDragPayload is None:
        return None
    try:
        return _PromptDragPayload.from_bytes(raw)
    except (TypeError, ValueError, UnicodeError, json.JSONDecodeError):
        return None


class PromptDropController:
    """Own one prompt drag and resolve visible targets at release.

    Source and target registration are frame-scoped.  Call
    ``begin_target_frame`` before drawing targets and ``end_target_frame``
    after them.  A release only succeeds against a target registered in the
    current target frame and whose revision still matches the revision seen
    while hovering.
    """

    def __init__(self) -> None:
        self._payload: PromptPayload | None = None
        self._serialized: bytes = b""
        self._drop_id = ""
        self._state = "idle"
        self._source_frame = 0
        self._source_frame_open = False
        self._source_seen = False
        self._target_frame = 0
        self._target_frame_open = False
        self._targets: list[PromptDropTarget] = []
        self._target_order = 0
        self._last_position: Vec2 | None = None
        self._hovered: PromptDropVerdict | None = None
        self._previous_hovered: PromptDropVerdict | None = None
        self._last_result: PromptDropResult | None = None
        self._completed_ids: deque[str] = deque(maxlen=128)

    @property
    def payload(self) -> PromptPayload | None:
        return self._payload

    @property
    def dragging(self) -> bool:
        return self._payload is not None and self._state == "dragging"

    @property
    def drop_id(self) -> str:
        return self._drop_id

    @property
    def state(self) -> str:
        return self._state

    @property
    def hovered_target(self) -> PromptDropVerdict | None:
        return self._hovered

    @property
    def last_result(self) -> PromptDropResult | None:
        return self._last_result

    @property
    def source_frame(self) -> int:
        return self._source_frame

    @property
    def target_frame(self) -> int:
        return self._target_frame

    # ------------------------------------------------------------------
    # Frame lifecycle
    # ------------------------------------------------------------------

    def begin_source_frame(self) -> int:
        """Start a source submission frame and return its monotonically increasing id."""
        self._source_frame += 1
        self._source_frame_open = True
        self._source_seen = False
        return self._source_frame

    def end_source_frame(self) -> None:
        """End source registration without cancelling an active native drag."""
        self._source_frame_open = False

    def begin_target_frame(self) -> int:
        """Start a frame of target geometry registrations."""
        self._target_frame += 1
        self._target_frame_open = True
        self._targets.clear()
        self._target_order = 0
        self._previous_hovered = self._hovered
        self._hovered = None
        return self._target_frame

    def end_target_frame(self) -> None:
        """Stop accepting registrations while retaining geometry for release."""
        self._target_frame_open = False

    # ------------------------------------------------------------------
    # Source and native transport
    # ------------------------------------------------------------------

    def begin(self, payload: PromptPayload | bytes | bytearray) -> bool:
        """Freeze one payload for a drag; same bytes are idempotent."""
        try:
            raw = _payload_bytes(payload)
        except (AttributeError, TypeError, ValueError):
            self._state = "rejected"
            return False
        if self._payload is not None:
            return raw == self._serialized and self._state == "dragging"
        decoded = payload if not isinstance(payload, (bytes, bytearray)) else _decode_payload(raw)
        if decoded is None:
            self._state = "rejected"
            return False
        if not self._source_frame_open:
            self.begin_source_frame()
        self._payload = decoded
        self._serialized = raw
        self._drop_id = uuid4().hex
        self._state = "dragging"
        self._source_seen = True
        self._last_position = None
        self._hovered = None
        self._previous_hovered = None
        self._last_result = None
        return True

    def begin_drag_drop_source(
        self,
        payload: PromptPayload | bytes | bytearray | None = None,
        flags: int | None = None,
    ) -> bool:
        """Submit the frozen payload through ImGui's native drag source."""
        if imgui is None:
            return False
        if flags is None:
            flags = imgui.DragDropFlags.SOURCE_NO_PREVIEW_TOOLTIP
        started = bool(imgui.begin_drag_drop_source(flags))
        if not started:
            return False
        # ImGui only reports a source after the pointer has actually entered
        # a drag gesture. Freeze the payload after that confirmation so a
        # regular click never leaves a live prompt drag behind for the next
        # frame. During an existing gesture ``payload`` is optional and the
        # already-frozen value is reused.
        if payload is not None and not self.begin(payload):
            imgui.end_drag_drop_source()
            return False
        if self._payload is None:
            imgui.end_drag_drop_source()
            return False
        imgui.set_drag_drop_payload(
            PROMPT_DRAG_PAYLOAD_TYPE,
            self._serialized,
            imgui.Cond.ALWAYS,
        )
        self._source_seen = True
        return True

    def end_drag_drop_source(self) -> None:
        """Close a native ImGui source begun by ``begin_drag_drop_source``."""
        if imgui is not None:
            imgui.end_drag_drop_source()

    def begin_drag_drop_target(self) -> bool:
        """Begin an ImGui native target scope, when SlimGUI is available."""
        return bool(imgui is not None and imgui.begin_drag_drop_target())

    def accept_drag_drop_payload(self) -> PromptPayload | None:
        """Read a native prompt payload without committing a custom target."""
        if imgui is None:
            return None
        native = imgui.accept_drag_drop_payload(PROMPT_DRAG_PAYLOAD_TYPE)
        if native is None:
            return None
        raw = native.data()
        payload = _decode_payload(raw)
        if payload is not None and self._payload is None:
            self.begin(payload)
        return payload

    def end_drag_drop_target(self) -> None:
        """Close a native ImGui target scope."""
        if imgui is not None:
            imgui.end_drag_drop_target()

    # ------------------------------------------------------------------
    # Target registration and verdicts
    # ------------------------------------------------------------------

    def register_target(
        self,
        key: str,
        rect: RectInput,
        accepts: Accepts,
        on_drop: DropHandler,
        label: str = "",
        priority: int = 0,
        *,
        revision: Revision = None,
    ) -> PromptDropTarget:
        """Register a target for the current target frame.

        Registration outside an explicit frame starts one implicitly, keeping
        the controller convenient for small standalone surfaces.
        """
        if not self._target_frame_open:
            self.begin_target_frame()
        self._target_order += 1
        target = PromptDropTarget(
            key=str(key),
            rect=_normalize_rect(rect),
            accepts=accepts,
            on_drop=on_drop,
            label=str(label),
            priority=int(priority),
            revision=revision,
            frame_id=self._target_frame,
            order=self._target_order,
        )
        self._targets.append(target)
        return target

    def _target_at(self, position: Vec2) -> PromptDropTarget | None:
        candidates = [
            target for target in self._targets
            if target.frame_id == self._target_frame and target.contains(position)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda target: (target.priority, target.order))

    @staticmethod
    def _verdict(target: PromptDropTarget, payload: PromptPayload) -> PromptDropVerdict:
        if isinstance(target.accepts, bool):
            decision: AcceptResult = target.accepts
        else:
            try:
                decision = target.accepts(payload)
            except Exception as error:  # target predicates are fail-closed
                return PromptDropVerdict(
                    False, target.key, target.label, str(error), target.priority,
                    target.revision, target.frame_id,
                )
        if isinstance(decision, PromptDropVerdict):
            return replace(
                decision,
                target_key=target.key,
                label=decision.label or target.label,
                priority=target.priority,
                revision=target.revision,
                frame_id=target.frame_id,
            )
        if isinstance(decision, str):
            return PromptDropVerdict(
                False, target.key, target.label, decision, target.priority,
                target.revision, target.frame_id,
            )
        accepted = bool(decision)
        return PromptDropVerdict(
            accepted, target.key, target.label,
            "" if accepted else "Drop not supported",
            target.priority, target.revision, target.frame_id,
        )

    def hover(self, position: Vec2 | None = None) -> PromptDropVerdict | None:
        """Resolve and cache the highest-priority target under the pointer."""
        if not self.dragging:
            self._hovered = None
            return None
        if position is None:
            if imgui is None:
                return self._hovered
            position = tuple(float(value) for value in imgui.get_mouse_pos())
        self._last_position = position
        target = self._target_at(position)
        self._hovered = self._verdict(target, self._payload) if target is not None else None
        return self._hovered

    # ------------------------------------------------------------------
    # Terminal outcomes
    # ------------------------------------------------------------------

    def _remember_terminal(self, result: PromptDropResult) -> PromptDropResult:
        self._last_result = result
        if result.drop_id:
            self._completed_ids.append(result.drop_id)
        self._payload = None
        self._serialized = b""
        self._drop_id = ""
        self._state = result.status
        self._hovered = None
        self._previous_hovered = None
        self._last_position = None
        return result

    @staticmethod
    def _duplicate_result(drop_id: str) -> PromptDropResult:
        return PromptDropResult("duplicate", False, reason="Drop already handled", drop_id=drop_id)

    def commit(
        self,
        position: Vec2 | None = None,
        *,
        drop_id: str | None = None,
        target_revision: Revision = None,
    ) -> PromptDropResult:
        """Commit once against the current target and its frozen revision."""
        requested_id = str(drop_id or self._drop_id)
        if requested_id and requested_id in self._completed_ids:
            result = self._duplicate_result(requested_id)
            self._last_result = result
            return result
        payload = self._payload
        if payload is None or self._state != "dragging":
            return PromptDropResult("cancelled", False, reason="No active prompt drag", drop_id=requested_id)
        previous_verdict = self._previous_hovered or self._hovered
        verdict = self.hover(position)
        if verdict is None:
            return self.reject("Drop not supported")
        if (previous_verdict is not None
                and previous_verdict.target_key == verdict.target_key
                and previous_verdict.revision != verdict.revision):
            return self.reject("The drop target changed; drag again")
        target = next((item for item in self._targets if item.key == verdict.target_key
                       and item.frame_id == self._target_frame), None)
        if target is None:
            return self.reject("The drop target changed; drag again")
        if verdict.frame_id != self._target_frame or target.revision != verdict.revision:
            return self.reject("The drop target changed; drag again")
        if target_revision is not None and target.revision != target_revision:
            return self.reject("The drop target changed; drag again")
        if not verdict.accepted:
            return self.reject(verdict.reason or "Drop not supported", target=verdict)
        try:
            accepted = target.on_drop(payload)
        except Exception as error:  # callbacks are a boundary; preserve controller state
            return self.reject(str(error), target=verdict)
        if accepted is False:
            return self.reject(verdict.reason or "Drop not supported", target=verdict)
        return self._remember_terminal(PromptDropResult(
            "committed", True, verdict.target_key, verdict.label,
            "", requested_id, payload,
        ))

    def reject(self, reason: str = "Drop not supported", *, target: PromptDropVerdict | None = None) -> PromptDropResult:
        """Reject and consume the active drop while retaining a visible result."""
        return self._remember_terminal(PromptDropResult(
            "rejected", False, target.target_key if target else "",
            target.label if target else "", str(reason), self._drop_id, self._payload,
        ))

    def cancel(self, reason: str = "") -> PromptDropResult:
        """Cancel and consume the active drop without invoking a target."""
        return self._remember_terminal(PromptDropResult(
            "cancelled", False, reason=str(reason), drop_id=self._drop_id,
            payload=self._payload,
        ))

    def tick(self) -> PromptDropResult | None:
        """Advance the native gesture once per Studio draw frame.

        The controller intentionally commits only after ImGui reports a mouse
        release.  This keeps generation and text mutations outside the source
        card's draw callback while still allowing targets to be registered by
        panels drawn earlier in the frame.
        """
        if not self.dragging or imgui is None:
            return None
        if imgui.is_key_down(imgui.Key.KEY_ESCAPE):
            return self.cancel("Escape")
        if imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
            return self.cancel("Canceled")
        position = tuple(float(value) for value in imgui.get_mouse_pos())
        self.hover(position)
        if imgui.is_mouse_released(imgui.MouseButton.LEFT):
            return self.commit(position)
        return None

    def draw_feedback(self, translate: Callable[[str], str] = str, *,
                      accepted_color: tuple[float, float, float, float] | None = None) -> None:
        """Draw a lightweight target highlight and action label for the drag."""
        if not self.dragging or imgui is None:
            return
        verdict = self._hovered
        target = next((item for item in self._targets
                       if verdict is not None
                       and item.key == verdict.target_key
                       and item.frame_id == self._target_frame), None)
        accepted = bool(verdict is not None and verdict.accepted)
        color = (accepted_color or (0.30, 0.86, 0.58, 0.95)) if accepted else (0.95, 0.35, 0.35, 0.95)
        draw_list = imgui.get_foreground_draw_list()
        mouse = tuple(float(value) for value in imgui.get_mouse_pos())
        if target is not None:
            draw_list.add_rect(target.rect[0], target.rect[1], imgui.get_color_u32(color), 8.0, thickness=2.0)
        message = (verdict.label if accepted else verdict.reason) if verdict is not None else ""
        # The host supplies its shared translation helper; keep the transport
        # independent of Blender while translating built-in fallback messages.
        text = translate(message or "Drop not supported")
        draw_list.add_text((mouse[0] + 14.0, mouse[1] + 14.0), imgui.get_color_u32(color), text)


def get_prompt_drag(app) -> PromptDropController:
    """Return the app-owned prompt drag controller, creating it lazily.

    Lazy creation keeps Blender-free presentation tests and older callers
    independent of the Studio host while ensuring all prompt sources and
    targets share one pointer owner in a real app.
    """
    controller = getattr(app, "prompt_drag", None)
    if isinstance(controller, PromptDropController):
        return controller
    controller = PromptDropController()
    app.prompt_drag = controller
    return controller


__all__ = [
    "MAX_PROMPT_DRAG_BYTES",
    "PROMPT_DRAG_PAYLOAD_TYPE",
    "PromptDropController",
    "PromptDropResult",
    "PromptDropTarget",
    "PromptDropVerdict",
    "get_prompt_drag",
]
