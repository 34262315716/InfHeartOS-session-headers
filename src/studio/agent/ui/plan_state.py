"""Pure interaction state for the Agent Plan review card.

Mirrors question_state: keys include the session and persisted Plan block
uid so several chats keep their unfinished feedback drafts while the user
switches between them, and the state stays testable without ImGui.
"""

from __future__ import annotations


class PlanInteractionState:
    """Feedback draft and inline-editor visibility for waiting Plan blocks."""

    def __init__(self) -> None:
        self._live_blocks: dict[str, int] = {}
        self._feedback: dict[tuple[str, int], str] = {}
        self._feedback_open: set[tuple[str, int]] = set()

    @staticmethod
    def block_key(session_id: str, block_uid: int) -> tuple[str, int]:
        return str(session_id), int(block_uid)

    def sync_block(self, session_id: str, block_uid: int) -> None:
        """Keep one active state set per session, pruning a resolved old block."""

        session_id = str(session_id)
        block_uid = int(block_uid)
        if self._live_blocks.get(session_id) == block_uid:
            return
        self.clear_session(session_id)
        self._live_blocks[session_id] = block_uid

    def session_ids(self) -> set[str]:
        return set(self._live_blocks)

    def clear_session(self, session_id: str) -> None:
        session_id = str(session_id)
        self._live_blocks.pop(session_id, None)
        for key in tuple(self._feedback):
            if key[0] == session_id:
                self._feedback.pop(key, None)
        self._feedback_open = {
            key for key in self._feedback_open if key[0] != session_id
        }

    def feedback_for(self, key: tuple[str, int]) -> str:
        return self._feedback.get(key, "")

    def set_feedback(self, key: tuple[str, int], text: str) -> None:
        self._feedback[key] = str(text)

    def feedback_is_open(self, key: tuple[str, int]) -> bool:
        return key in self._feedback_open

    def open_feedback(self, key: tuple[str, int]) -> None:
        self._feedback_open.add(key)

    def close_feedback(self, key: tuple[str, int]) -> None:
        self._feedback_open.discard(key)


__all__ = ["PlanInteractionState"]
