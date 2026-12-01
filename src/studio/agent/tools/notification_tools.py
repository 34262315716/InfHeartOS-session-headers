"""Model-facing tool for user-visible Agent notifications.

The tool deliberately delegates to :mod:`src.notification` instead of touching
the viewport notification store or webhook dispatcher directly.  This keeps
notifications emitted by an Agent turn, a scheduled turn, and other add-on
subsystems on the same path (including the user's Webhook configuration).
"""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING, Protocol

from ..mcp import MCPToolResult

if TYPE_CHECKING:
    from ..sessions import Session


NOTIFICATION_TOOL = "send_notification"

_TOOL_NAMES = frozenset({NOTIFICATION_TOOL})

_SEVERITIES = ("info", "success", "warning", "error")
_MAX_TITLE_CHARS = 200
_MAX_BODY_CHARS = 4_000
_MAX_SOURCE_CHARS = 80
_MAX_KEY_CHARS = 160

_DESCRIPTION = (
    "Send a meaningful user-visible notification through InfHeartOS's "
    "activity island. Use this for an important milestone, actionable result, warning, or error "
    "that the user should see even when they are away from the chat (including scheduled "
    "runs). Do not use it for routine reasoning, every small progress step, or to repeat "
    "the final answer: run completion is already tracked by the activity island. The "
    "notification is also forwarded to the configured external Webhook by default. "
    "Never include secrets, credentials, or private data that the user did not ask to "
    "send. A key updates an existing active notification in place, which is useful for "
    "a small number of progress milestones."
)


class NotificationSink(Protocol):
    def __call__(
        self,
        title: str,
        body: str,
        *,
        severity: str,
        source: str,
        key: str,
        forward_webhook: bool,
        presentation: str,
        target_id: str,
    ) -> str: ...


def _default_notifier(
    title: str,
    body: str,
    *,
    severity: str,
    source: str,
    key: str,
    forward_webhook: bool,
    presentation: str,
    target_id: str,
) -> str:
    # Lazy import keeps the internal tool usable by lightweight, Blender-free
    # Agent test harnesses and avoids importing bpy while agent modules load.
    from ....notification import notify

    return notify(
        title,
        body,
        severity=severity,
        source=source,
        key=key,
        forward_webhook=forward_webhook,
        presentation=presentation,
        target_id=target_id,
    )


class NotificationTools:
    """Expose the shared notification API as one safe internal Agent tool."""

    def __init__(
        self,
        notifier: NotificationSink | None = None,
    ) -> None:
        self._notifier = notifier or _default_notifier

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name in _TOOL_NAMES

    def get_openai_tools(self, _session: Session) -> list[dict[str, object]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": NOTIFICATION_TOOL,
                    "description": _DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": (
                                    "Short notification heading. Defaults to "
                                    "'Agent notification'."
                                ),
                            },
                            "body": {
                                "type": "string",
                                "description": "The concise message shown to the user.",
                            },
                            "severity": {
                                "type": "string",
                                "enum": list(_SEVERITIES),
                                "description": "Visual severity; defaults to 'info'.",
                            },
                            "source": {
                                "type": "string",
                                "description": (
                                    "Optional origin label, such as 'Agent' or "
                                    "'Scheduled Message'."
                                ),
                            },
                            "key": {
                                "type": "string",
                                "description": (
                                    "Optional stable key for updating one active "
                                    "notification instead of creating another."
                                ),
                            },
                            "forward_webhook": {
                                "type": "boolean",
                                "description": (
                                    "Forward to the configured external Webhook; "
                                    "defaults to true."
                                ),
                            },
                        },
                        "required": ["body"],
                        "additionalProperties": False,
                    },
                },
            }
        ]

    def call(
        self,
        session: Session,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        del timeout
        if not self.handles(tool_name):
            return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)
        if cancel.is_set():
            return MCPToolResult("Notification cancelled", is_error=True)
        try:
            arguments = self._parse(arguments_json)
        except (TypeError, ValueError) as exc:
            return MCPToolResult(str(exc), is_error=True)
        try:
            origin_label = session.origin_label
        except AttributeError:
            origin_label = ""
        if arguments["source"] == "Agent" and str(origin_label or "").strip():
            # Scheduled turns use the same tool as ordinary chats.  Preserve
            # the existing notification-center convention without requiring
            # every scheduled prompt to repeat an implementation detail.
            arguments["source"] = "Scheduled Message"

        # Routing is trusted execution context, never model-supplied arguments.
        arguments["presentation"] = "activity"
        arguments["target_id"] = str(getattr(session, "id", "") or "").strip()

        try:
            notification_id = self._notifier(**arguments)
        except Exception as exc:
            # A failed viewport redraw or Webhook enqueue must not crash the
            # Agent worker, but the model should know this call did not finish.
            return MCPToolResult(
                f"Notification could not be sent: {type(exc).__name__}: {exc}",
                is_error=True,
            )
        return MCPToolResult(
            json.dumps(
                {
                    "status": "sent",
                    "notification_id": str(notification_id),
                    "forward_webhook": arguments["forward_webhook"],
                },
                ensure_ascii=False,
            )
        )

    @staticmethod
    def _parse(arguments_json: str) -> dict[str, object]:
        try:
            payload = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            raise ValueError(f"Invalid notification arguments (not JSON): {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("Invalid notification arguments: expected an object")
        unknown = sorted(
            set(payload)
            - {"title", "body", "severity", "source", "key", "forward_webhook"}
        )
        if unknown:
            raise ValueError(
                "Invalid notification arguments: unknown field(s): "
                + ", ".join(unknown)
            )

        body = payload.get("body")
        if not isinstance(body, str) or not body.strip():
            raise ValueError("Invalid notification arguments: body must be a non-empty string")
        body = body.strip()
        if len(body) > _MAX_BODY_CHARS:
            raise ValueError(
                f"Invalid notification arguments: body must be at most {_MAX_BODY_CHARS} characters"
            )

        title = payload.get("title", "Agent notification")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Invalid notification arguments: title must be a non-empty string")
        title = title.strip()
        if len(title) > _MAX_TITLE_CHARS:
            raise ValueError(
                "Invalid notification arguments: title must be at most "
                f"{_MAX_TITLE_CHARS} characters"
            )

        severity = payload.get("severity", "info")
        if not isinstance(severity, str) or severity not in _SEVERITIES:
            raise ValueError(
                "Invalid notification arguments: severity must be one of "
                + ", ".join(_SEVERITIES)
            )

        source = payload.get("source", "Agent")
        if not isinstance(source, str):
            raise ValueError("Invalid notification arguments: source must be a string")
        source = source.strip()
        if len(source) > _MAX_SOURCE_CHARS:
            raise ValueError(
                "Invalid notification arguments: source must be at most "
                f"{_MAX_SOURCE_CHARS} characters"
            )

        key = payload.get("key", "")
        if not isinstance(key, str):
            raise ValueError("Invalid notification arguments: key must be a string")
        key = key.strip()
        if len(key) > _MAX_KEY_CHARS:
            raise ValueError(
                f"Invalid notification arguments: key must be at most {_MAX_KEY_CHARS} characters"
            )

        forward_webhook = payload.get("forward_webhook", True)
        if not isinstance(forward_webhook, bool):
            raise ValueError(
                "Invalid notification arguments: forward_webhook must be a boolean"
            )
        return {
            "title": title,
            "body": body,
            "severity": severity,
            "source": source,
            "key": key,
            "forward_webhook": forward_webhook,
        }


__all__ = ["NOTIFICATION_TOOL", "NotificationSink", "NotificationTools"]
