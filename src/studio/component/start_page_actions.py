"""Deferred start-page navigation through existing workspace owners."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..panels.types import AIStudioPanelType
from ...i18n import _T
from ...logger import logger

if TYPE_CHECKING:
    import bpy
    from ..panels.app import AIStudio

_PANELS = {
    "image": AIStudioPanelType.IMAGE_GENERATION,
    "video": AIStudioPanelType.VIDEO_GENERATION,
    "model": AIStudioPanelType.MODEL_GENERATION,
    "genesis": AIStudioPanelType.AI_AGENT,
}


class StartPageActions:
    """No activation, session creation or draft mutation occurs while drawing."""

    def __init__(self) -> None:
        self._request = 0

    def cancel_pending(self) -> None:
        """Dismiss/reopen invalidates queued clicks from the previous page visit."""
        self._request += 1

    def _schedule(self, app: AIStudio, action: Callable[[], bool]) -> bool:
        if app.is_closed() or app.should_exit() or not app.welcome_hub.visible:
            return False
        epoch = app.agent_panel.service.project_snapshot()[0]
        hub = app.welcome_hub
        self._request += 1
        request = self._request

        def execute(_context: bpy.types.Context) -> None:
            if (request != self._request or app.is_closed() or app.should_exit()
                    or app.welcome_hub is not hub or not hub.visible
                    or app.agent_panel.service.project_snapshot()[0] != epoch):
                return
            try:
                if action():
                    hub.dismiss()
            except (OSError, ValueError, RuntimeError):
                logger.exception("Unable to open the selected start-page destination")
                app.push_error_message(_T("The destination could not be opened. Please try again."))

        app.schedule_action(execute)
        return True

    def navigate(self, app: AIStudio, key: str) -> bool:
        destination = _PANELS.get(key)
        if destination is None:
            return False

        def open_panel() -> bool:
            app.select_active_panel(destination)
            return True

        return self._schedule(app, open_panel)

    def open_history(self, app: AIStudio) -> bool:
        def open_browser() -> bool:
            # Existing navigation opens the generation browser idempotently,
            # preserving its filters and the current creative workspace.
            app.settings_panel.open_unified("history")
            return True

        return self._schedule(app, open_browser)

    def open_training(self, app: AIStudio) -> bool:
        def open_center() -> bool:
            app.training_center.show()
            return app.training_center.visible

        return self._schedule(app, open_center)
