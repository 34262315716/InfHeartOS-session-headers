"""Compatibility entry for feedback; the Mail window owns all UI and state."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .feedback_form import FeedbackForm
    from .feedback_tickets import FeedbackTickets
    from ..panels.app import AIStudio

FEEDBACK_ICON = "navigation/customer_service"


class FeedbackWindow:
    """Keep existing navigation callers while using one mailbox conversation."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app

    @property
    def visible(self) -> bool:
        inbox = self.app.inbox_window
        return inbox.visible and inbox.feedback_active

    @property
    def keyboard_owned(self) -> bool:
        return self.visible and self.app.inbox_window.keyboard_owned

    @property
    def rect(self) -> tuple[float, float, float, float] | None:
        return self.app.inbox_window.rect if self.visible else None

    @property
    def control_rects(self) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
        return self.app.inbox_window.control_rects

    @property
    def form(self) -> FeedbackForm:
        return self.app.inbox_window.feedback.form

    @property
    def tickets(self) -> FeedbackTickets:
        return self.app.inbox_window.feedback.tickets

    def toggle(self) -> None:
        if self.visible:
            self.close()
        else:
            self.app.inbox_window.request_feedback(compose=True)

    def close(self) -> None:
        if self.visible:
            self.app.inbox_window.close()

    def tick(self) -> None:
        """The inbox's timer processes feedback once, including while hidden."""

    def draw(self) -> None:
        """The inbox draws the single shared mail surface."""

    def suspend(self) -> None:
        """The inbox releases its own geometry and keyboard ownership."""

    def shutdown(self) -> None:
        """The inbox flushes its own drafts and invalidates feedback workers."""
