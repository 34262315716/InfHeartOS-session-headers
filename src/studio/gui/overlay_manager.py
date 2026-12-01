from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum
from functools import wraps
from typing import Callable, Iterator

from slimgui import imgui


class OverlayLevel(IntEnum):
    """Logical hit-test levels; native ImGui still owns real popup ordering."""

    WINDOW = 0
    PANEL = WINDOW
    FLOATING = 5
    PINNED = 10
    PICKER = 20
    MODAL_DIM = 25
    NATIVE = 30
    POPUP = NATIVE
    MODAL = NATIVE


class HoverPriority(IntEnum):
    TRUNCATED_TEXT = 10
    CONTENT_PREVIEW = 20
    CONTROL_HELP = 30


@dataclass(frozen=True)
class OverlayBlocker:
    owner: str
    rect_min: tuple[float, float]
    rect_max: tuple[float, float]
    level: OverlayLevel
    sequence: int
    hover_floor: int

    def contains(self, position: tuple[float, float]) -> bool:
        x, y = position
        return (
            self.rect_min[0] <= x <= self.rect_max[0]
            and self.rect_min[1] <= y <= self.rect_max[1]
        )


@dataclass
class HoverRequest:
    owner: str
    priority: HoverPriority
    sequence: int
    draw: Callable[[], None]
    reject: Callable[[], None] | None = None
    select: Callable[[], None] | None = None


@dataclass
class DeferredWindow:
    owner: str
    sequence: int
    draw: Callable[[], None]
    level: OverlayLevel = OverlayLevel.PICKER


@dataclass
class PersistentWindow:
    owner: str
    level: OverlayLevel
    draw: Callable[[], None]


_ACTIVE_MANAGERS: list["OverlayManager"] = []


def current_overlay_manager() -> "OverlayManager | None":
    if not _ACTIVE_MANAGERS:
        return None
    manager = _ACTIVE_MANAGERS[-1]
    return manager if manager.scope_active else None


def current_frame_overlay_manager() -> "OverlayManager | None":
    """Return the manager owning the current Studio frame, if any."""
    if not _ACTIVE_MANAGERS:
        return None
    manager = _ACTIVE_MANAGERS[-1]
    return manager if manager.frame_active else None


def with_picker_overlay_scope(func):
    """Run one reference-picker draw entry inside its App-local overlay scope."""

    @wraps(func)
    def wrapped(*args, **kwargs):
        app = kwargs.get("app")
        if app is None and len(args) >= 3:
            app = args[2]
        manager = getattr(app, "overlay_manager", None)
        if manager is None:
            return func(*args, **kwargs)
        with manager.picker_scope():
            return func(*args, **kwargs)

    return wrapped


@contextmanager
def overlay_window_scope(
    owner: str,
    level: OverlayLevel,
) -> Iterator[None]:
    """Publish the current native ImGui popup/modal and bind its Hover owner."""
    manager = current_overlay_manager()
    if manager is None:
        yield
        return
    with manager.popup_scope(owner, level):
        yield


class OverlayManager:
    """Per-App deferred-window, blocker, and single-Hover coordinator."""

    _HOST_WINDOW_ID = "##BAS_OverlayHost"

    def __init__(self, app) -> None:
        self.app = app
        self._deferred: list[DeferredWindow] = []
        self._persistent: dict[str, PersistentWindow] = {}
        self._blockers: list[OverlayBlocker] = []
        self._published_blockers: tuple[OverlayBlocker, ...] = ()
        self._hover_requests: list[HoverRequest] = []
        self._owner_stack: list[str] = ["studio"]
        self._owner_parent: dict[str, str] = {}
        self._published_owner_parent: dict[str, str] = {}
        self._window_owner: str | None = None
        self._cleanup_callbacks: dict[str, Callable[[], bool | None]] = {}
        self._sequence = 0
        self._frame_active = False
        self._scope_active = False
        self._scope_used = False
        self._escape_claimed = False
        self._native_open = False
        self._published_native_open = False

    @property
    def current_owner(self) -> str:
        return self._owner_stack[-1]

    @property
    def frame_active(self) -> bool:
        return self._frame_active

    @property
    def scope_active(self) -> bool:
        return self._scope_active

    @property
    def escape_claimed(self) -> bool:
        """Whether a currently open native Popup/Modal owns Escape this frame."""
        return self._escape_claimed

    @property
    def escape_owned(self) -> bool:
        """Whether a native Popup/Modal owns the current Escape gesture.

        Blender events reach ImGui before the next draw pass. When a native
        popup closes because of Escape, it is absent from the current pass but
        remains in the published previous-frame snapshot. Feature overlays
        must honor that snapshot for this one gesture instead of treating the
        same Escape as their own close or unpin command.
        """
        return bool(self._escape_claimed or self.native_popup_active)

    @property
    def native_popup_open(self) -> bool:
        """Whether the previous complete frame published a native Popup/Modal."""
        return self._published_native_open

    @property
    def native_popup_active(self) -> bool:
        """Whether a native Popup/Modal is open in either frame snapshot."""
        # Event routing must use the published snapshot because it runs before
        # draw callbacks.  Feature code running during the current draw can
        # also see a child popup that was registered earlier in this frame.
        return bool(self._published_native_open or self._native_open)

    @property
    def native_popup_current(self) -> bool:
        """Whether a native Popup/Modal was registered earlier this frame.

        The published snapshot is intentionally one frame behind for event
        routing.  Window ordering, however, must use the current draw pass so
        a popup that just closed does not keep the picker behind it for an
        extra frame.
        """
        return self._native_open

    @property
    def picker_overlay_active(self) -> bool:
        """Whether the last complete frame published a Picker surface."""
        return bool(self._published_blockers or self._published_native_open)

    def begin_frame(self) -> None:
        if self._frame_active:
            self.abort_frame()
        self._deferred.clear()
        self._blockers.clear()
        self._hover_requests.clear()
        self._owner_stack[:] = ["studio"]
        self._owner_parent.clear()
        self._window_owner = None
        self._sequence = 0
        self._scope_active = False
        self._scope_used = False
        self._escape_claimed = False
        self._native_open = False
        self._frame_active = True
        _ACTIVE_MANAGERS.append(self)

    def abort_frame(self) -> None:
        self._deferred.clear()
        self._blockers.clear()
        self._published_blockers = ()
        self._published_owner_parent.clear()
        self._published_native_open = False
        self._native_open = False
        self._scope_active = False
        self._scope_used = False
        self._reject_all_hovers()
        self._owner_stack[:] = ["studio"]
        self._window_owner = None
        self._frame_active = False
        self._remove_active_manager()

    def end_callback(self) -> None:
        """Restore the frame-local owner cursor after one draw callback.

        Most callers use ``with owner(...)``.  A legacy popup path still has
        manual enter/exit pairs, though, and an exception between those calls
        would otherwise make the next callback inherit the stale owner and
        window association.  The registered blockers/parent map remain valid
        for this frame; only the implicit cursor for the next callback is
        reset.
        """
        if not self._frame_active:
            return
        self._owner_stack[:] = ["studio"]
        self._window_owner = None

    @contextmanager
    def owner(self, owner: str) -> Iterator[None]:
        owner_name = str(owner)
        stack_index = len(self._owner_stack)
        self._owner_parent[owner_name] = self._owner_stack[-1]
        self._owner_stack.append(owner_name)
        try:
            yield
        finally:
            # Popup callers historically used manual ``__enter__`` /
            # ``__exit__`` pairs, and a draw exception can abort the frame
            # before their exit runs.  Do not pop the base owner (or a newer
            # nested owner) when that happens; the next frame must start with
            # a clean owner stack.
            if (
                stack_index > 0
                and stack_index < len(self._owner_stack)
                and self._owner_stack[stack_index] == owner_name
            ):
                del self._owner_stack[stack_index]
            else:
                for index in range(len(self._owner_stack) - 1, 0, -1):
                    if self._owner_stack[index] == owner_name:
                        del self._owner_stack[index]
                        break

    @contextmanager
    def popup_scope(self, owner: str, level: OverlayLevel) -> Iterator[None]:
        """Bind a native Popup/Modal to an explicit parent owner."""
        with self.owner(owner):
            self.register_current_window(level=level)
            yield

    @contextmanager
    def picker_scope(self) -> Iterator[None]:
        """Expose overlay arbitration only while the reference Picker draws."""
        previous = self._scope_active
        self._scope_active = True
        try:
            yield
        finally:
            self._scope_active = previous

    def defer_window(
        self,
        owner: str,
        draw: Callable[[], None],
        *,
        level: OverlayLevel = OverlayLevel.PICKER,
    ) -> None:
        self._scope_used = True
        if not self._frame_active:
            draw()
            return
        owner = str(owner)
        for item in self._deferred:
            if item.owner == owner:
                item.draw = draw
                item.level = OverlayLevel(level)
                return
        self._deferred.append(
            DeferredWindow(owner, self._next_sequence(), draw, OverlayLevel(level))
        )

    def register_persistent_window(
        self,
        owner: str,
        draw: Callable[[], None],
        *,
        level: OverlayLevel = OverlayLevel.PINNED,
    ) -> None:
        """Register a window that must be submitted every frame until removed."""
        self._scope_used = True
        key = str(owner)
        self._deferred[:] = [item for item in self._deferred if item.owner != key]
        current = self._persistent.get(key)
        if current is None:
            self._persistent[key] = PersistentWindow(
                key,
                OverlayLevel(level),
                draw,
            )
        else:
            current.draw = draw
            current.level = OverlayLevel(level)

    def unregister_persistent_window(self, owner: str) -> None:
        key = str(owner)
        self._persistent.pop(key, None)
        # A handoff or explicit close can happen after a transient entry was
        # queued but before the deferred pass runs.  Remove both forms so a
        # stale descriptor cannot submit one last window.
        self._deferred[:] = [item for item in self._deferred if item.owner != key]

    def schedule_cleanup(
        self,
        key: str,
        callback: Callable[[], bool | None],
    ) -> None:
        """Run a native-popup cleanup at the next valid ImGui frame boundary."""
        self._scope_used = True
        self._cleanup_callbacks[str(key)] = callback

    def _run_cleanup_callbacks(self) -> None:
        if not self._cleanup_callbacks:
            return
        pending = self._cleanup_callbacks
        self._cleanup_callbacks = {}
        for key, callback in pending.items():
            try:
                completed = callback()
            except Exception:
                completed = False
            if completed is False:
                self._cleanup_callbacks[key] = callback

    def register_blocker(
        self,
        rect_min: tuple[float, float],
        rect_max: tuple[float, float],
        *,
        level: OverlayLevel,
        owner: str | None = None,
    ) -> None:
        self._scope_used = True
        x1, y1 = float(rect_min[0]), float(rect_min[1])
        x2, y2 = float(rect_max[0]), float(rect_max[1])
        resolved_owner = self._resolve_owner(owner)
        if resolved_owner not in self._owner_parent and resolved_owner != "studio":
            self._owner_parent[resolved_owner] = self._owner_stack[-1]
        self._blockers.append(
            OverlayBlocker(
                owner=resolved_owner,
                rect_min=(min(x1, x2), min(y1, y2)),
                rect_max=(max(x1, x2), max(y1, y2)),
                level=OverlayLevel(level),
                sequence=self._next_sequence(),
                hover_floor=len(self._hover_requests),
            )
        )

    def register_viewport_blocker(
        self,
        *,
        level: OverlayLevel,
        owner: str,
    ) -> None:
        """Register a full-work-area blocker, used by Modal dim backgrounds."""
        self._scope_used = True
        resolved_owner = self._resolve_owner(owner)
        position = (0.0, 0.0)
        size = (0.0, 0.0)
        try:
            viewport = imgui.get_main_viewport()
            position = tuple(getattr(viewport, "work_pos", position))
            size = tuple(getattr(viewport, "work_size", size))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
        if size[0] <= 0.0 or size[1] <= 0.0:
            try:
                size = (
                    float(getattr(self.app, "screen_width", 0.0) or 0.0),
                    float(getattr(self.app, "screen_height", 0.0) or 0.0),
                )
            except (AttributeError, TypeError, ValueError):
                size = (0.0, 0.0)
        if size[0] <= 0.0 or size[1] <= 0.0:
            try:
                display = tuple(imgui.get_io().display_size)
                size = (float(display[0]), float(display[1]))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                return
        self.register_blocker(
            position,
            (position[0] + size[0], position[1] + size[1]),
            level=level,
            owner=owner,
        )

    def register_current_window(
        self,
        *,
        level: OverlayLevel,
        owner: str | None = None,
        modal_dim: bool | None = None,
    ) -> None:
        self._scope_used = True
        resolved_level = OverlayLevel(level)
        if resolved_level >= OverlayLevel.NATIVE:
            self._native_open = True
            try:
                if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    self._escape_claimed = True
            except (AttributeError, RuntimeError, TypeError):
                pass
        position = tuple(imgui.get_window_pos())
        size = tuple(imgui.get_window_size())
        resolved_owner = self._resolve_owner(owner)
        self.register_blocker(
            position,
            (position[0] + size[0], position[1] + size[1]),
            level=resolved_level,
            owner=owner,
        )
        if self.current_owner == "studio":
            self._window_owner = resolved_owner
        if resolved_level == OverlayLevel.MODAL and modal_dim is not False:
            self._owner_parent[f"{resolved_owner}:dim"] = resolved_owner
            self.register_viewport_blocker(
                level=OverlayLevel.MODAL_DIM,
                owner=f"{resolved_owner}:dim",
            )

    def invalidate_owner(
        self,
        owner: str,
        *,
        descendants: bool = True,
        remove_persistent: bool = False,
    ) -> None:
        """Drop current-frame blockers/Hovers for a closed overlay owner."""
        key = str(owner)
        matches = {
            candidate
            for candidate in set(self._owner_parent) | {key}
            if self._owner_matches(candidate, key, descendants=descendants)
        }
        requests = self._hover_requests
        self._hover_requests = []
        for request in requests:
            if request.owner in matches:
                if request.reject is not None:
                    request.reject()
            else:
                self._hover_requests.append(request)
        self._blockers[:] = [
            blocker for blocker in self._blockers if blocker.owner not in matches
        ]
        self._deferred[:] = [
            item for item in self._deferred if item.owner not in matches
        ]
        if remove_persistent:
            for candidate in matches:
                self._persistent.pop(candidate, None)
        self._native_open = any(
            blocker.level >= OverlayLevel.NATIVE for blocker in self._blockers
        )

    def request_hover(
        self,
        draw: Callable[[], None],
        *,
        priority: HoverPriority,
        reject: Callable[[], None] | None = None,
        select: Callable[[], None] | None = None,
        owner: str | None = None,
    ) -> None:
        self._scope_used = True
        if not self._frame_active:
            if select is not None:
                select()
            draw()
            return
        resolved_owner = owner
        if resolved_owner is None and self.current_owner == "studio":
            resolved_owner = self._window_owner
        self._hover_requests.append(
            HoverRequest(
                owner=str(resolved_owner or self.current_owner),
                priority=HoverPriority(priority),
                sequence=self._next_sequence(),
                draw=draw,
                reject=reject,
                select=select,
            )
        )

    def hit_test(self, position: tuple[float, float] | None, *, exclude_owners=()) -> bool:
        """Read the published input geometry, optionally omitting layout dependents."""
        if position is None:
            return False
        return any(blocker.owner not in exclude_owners and blocker.contains(position)
                   for blocker in self._published_blockers)

    def placement_obstacles(
        self,
        *,
        exclude_owners: tuple[str, ...] = (),
        minimum_level: OverlayLevel = OverlayLevel.WINDOW,
    ) -> tuple[tuple[float, float, float, float], ...]:
        """Read unique nonempty ``(x, y, width, height)`` layout obstacles.

        Include the previous complete frame so surfaces submitted later in
        this frame still take part in placement. Exclusions include owned
        descendants, using the hierarchy from each blocker snapshot.
        """
        rectangles: dict[tuple[float, float, float, float], None] = {}
        for blockers, parents in (
            (self._blockers, self._owner_parent),
            (self._published_blockers, self._published_owner_parent),
        ):
            for blocker in blockers:
                if blocker.level < minimum_level or any(
                    self._owner_matches(blocker.owner, owner, descendants=True, parents=parents)
                    for owner in exclude_owners
                ):
                    continue
                x, y = blocker.rect_min
                width, height = blocker.rect_max[0] - x, blocker.rect_max[1] - y
                if width > 0.0 and height > 0.0:
                    rectangles[x, y, width, height] = None
        return tuple(rectangles)

    def published_rects(self, owner: str) -> tuple[tuple[float, float, float, float], ...]:
        """``owner``'s ``(x, y, width, height)`` windows in the last complete frame.

        A surface drawn later in the frame than its reader resets its own
        rectangle first; this keeps it readable for layout.
        """
        return tuple((blocker.rect_min[0], blocker.rect_min[1], blocker.rect_max[0] - blocker.rect_min[0],
                      blocker.rect_max[1] - blocker.rect_min[1])
                     for blocker in self._published_blockers if blocker.owner == owner)

    def current_hit_test(self, position: tuple[float, float] | None) -> bool:
        if position is None:
            return False
        return any(blocker.contains(position) for blocker in self._blockers)

    def flush(self) -> None:
        if not self._frame_active:
            return
        try:
            # Keep outside clicks in ImGui while any native popup is open.
            # This covers shared combos and popup helpers without requiring
            # every call site to participate in Picker-specific scopes.
            is_popup_open = getattr(imgui, "is_popup_open", None)
            popup_flags = getattr(imgui, "PopupFlags", None)
            any_popup_id = getattr(popup_flags, "ANY_POPUP_ID", 0)
            native_popup_open = bool(
                is_popup_open("", any_popup_id)
                if callable(is_popup_open)
                else False
            )
            self._native_open = bool(self._native_open or native_popup_open)
            if self._scope_used:
                self._draw_deferred_windows()
                self._draw_hover_winner()
                self._published_blockers = tuple(self._blockers)
                self._published_owner_parent = dict(self._owner_parent)
            else:
                self._published_blockers = ()
                self._published_owner_parent.clear()
            self._published_native_open = self._native_open
        except Exception:
            self._published_blockers = ()
            self._published_owner_parent.clear()
            self._published_native_open = False
            self._reject_all_hovers()
            raise
        finally:
            self._deferred.clear()
            self._blockers.clear()
            self._hover_requests.clear()
            self._owner_stack[:] = ["studio"]
            self._scope_active = False
            self._scope_used = False
            self._frame_active = False
            self._remove_active_manager()

    def clear(self) -> None:
        if self._frame_active:
            self.abort_frame()
        self._persistent.clear()
        self._cleanup_callbacks.clear()
        self._owner_parent.clear()
        self._scope_active = False
        self._scope_used = False
        self._published_blockers = ()
        self._published_owner_parent.clear()
        self._published_native_open = False

    def _draw_deferred_windows(self) -> None:
        if not self._deferred and not self._persistent and not self._cleanup_callbacks:
            return
        flags = (
            imgui.WindowFlags.NO_BACKGROUND
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_MOVE
            | imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | getattr(imgui.WindowFlags, "NO_FOCUS_ON_APPEARING", 0)
            | imgui.WindowFlags.NO_NAV_FOCUS
            | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS
            | imgui.WindowFlags.NO_INPUTS
        )
        imgui.set_next_window_pos((0.0, 0.0), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((1.0, 1.0), imgui.Cond.ALWAYS)
        imgui.begin(self._HOST_WINDOW_ID, False, flags)
        try:
            # Popup ids are resolved against the current ImGui id stack.  Run
            # deferred compatibility cleanup while this stable host is
            # current, matching the stack used when the Picker opened it.
            self._run_cleanup_callbacks()
            entries = [
                (int(item.level), item.sequence, item.owner, item.draw)
                for item in self._deferred
            ]
            persistent = sorted(
                self._persistent.values(),
                key=lambda value: value.owner,
            )
            entries.extend(
                (
                    int(item.level),
                    -index - 1,
                    item.owner,
                    item.draw,
                )
                for index, item in enumerate(persistent)
            )
            for _level, _sequence, owner, draw in sorted(
                entries,
                key=lambda value: (value[0], value[1]),
            ):
                with self.owner(owner):
                    draw()
        finally:
            imgui.end()

    def _draw_hover_winner(self) -> None:
        if not self._hover_requests:
            return
        pointer = tuple(imgui.get_mouse_pos())
        covering = [blocker for blocker in self._blockers if blocker.contains(pointer)]
        top = max(
            covering,
            key=lambda blocker: (int(blocker.level), blocker.sequence),
            default=None,
        )
        eligible = self._hover_requests
        if top is not None:
            eligible = [
                request
                for index, request in enumerate(self._hover_requests)
                if request.owner == top.owner and index >= top.hover_floor
            ]
        winner = max(
            eligible,
            key=lambda request: (int(request.priority), request.sequence),
            default=None,
        )
        for request in self._hover_requests:
            if request is winner:
                continue
            if request.reject is not None:
                request.reject()
        if winner is None:
            return
        if winner.select is not None:
            winner.select()
        winner.draw()

    def _reject_all_hovers(self) -> None:
        for request in self._hover_requests:
            if request.reject is not None:
                request.reject()
        self._hover_requests.clear()

    def _next_sequence(self) -> int:
        sequence = self._sequence
        self._sequence += 1
        return sequence

    def _resolve_owner(self, owner: str | None) -> str:
        """Resolve an omitted owner to the current regular window.

        Native combos/popups often call ``register_current_window`` without an
        explicit owner while the parent regular window is still current.  The
        owner stack is intentionally only used for nested overlays, so the
        frame's last registered regular window is the correct implicit parent
        when the stack is at its base.
        """
        if owner is not None:
            return str(owner)
        if self.current_owner != "studio":
            return self.current_owner
        return str(self._window_owner or "studio")

    def _owner_chain(self, owner: str, *, parents: dict[str, str] | None = None) -> tuple[str, ...]:
        parents = self._owner_parent if parents is None else parents
        chain = [str(owner)]
        seen = set(chain)
        while chain[-1] in parents:
            parent = parents[chain[-1]]
            if parent in seen:
                break
            chain.append(parent)
            seen.add(parent)
        return tuple(chain)

    def _owner_matches(
        self,
        owner: str,
        target: str,
        *,
        descendants: bool,
        parents: dict[str, str] | None = None,
    ) -> bool:
        if owner == target:
            return True
        return descendants and target in self._owner_chain(owner, parents=parents)[1:]

    def _remove_active_manager(self) -> None:
        if _ACTIVE_MANAGERS and _ACTIVE_MANAGERS[-1] is self:
            _ACTIVE_MANAGERS.pop()
            return
        try:
            _ACTIVE_MANAGERS.remove(self)
        except ValueError:
            pass
