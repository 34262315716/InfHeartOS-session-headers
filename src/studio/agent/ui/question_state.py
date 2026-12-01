"""Pure interaction state for the Agent Question card.

The state is intentionally independent from ImGui so navigation and answer
semantics can be tested without a Blender UI context.  Keys include the
session and persisted Question block uid, allowing several chats to retain
their unfinished choices while the user switches between them.
"""

from __future__ import annotations

import re


_RECOMMENDED_SUFFIX = re.compile(r"\s*[（(](?:recommended|推荐)[）)]\s*$", re.IGNORECASE)


def option_marker(index: int) -> str:
    """Return spreadsheet-style option markers: A..Z, AA, AB, ..."""

    value = max(0, int(index)) + 1
    marker = ""
    while value:
        value, remainder = divmod(value - 1, 26)
        marker = chr(ord("A") + remainder) + marker
    return marker


def split_recommended_label(label: object) -> tuple[str, bool]:
    """Separate the model-facing ``(Recommended)`` suffix for badge drawing."""

    text = str(label or "").strip()
    match = _RECOMMENDED_SUFFIX.search(text)
    if match is None:
        return text, False
    return text[: match.start()].rstrip(), True


class QuestionInteractionState:
    """Selections, custom text, and current page for waiting Question blocks."""

    def __init__(self) -> None:
        self._live_blocks: dict[str, int] = {}
        self._current: dict[tuple[str, int], int] = {}
        self._selected: dict[tuple[str, int, str], set[str]] = {}
        self._custom: dict[tuple[str, int, str], str] = {}
        self._custom_open: set[tuple[str, int, str]] = set()

    @staticmethod
    def question_key(
        session_id: str,
        block_uid: int,
        question_id: str,
    ) -> tuple[str, int, str]:
        return str(session_id), int(block_uid), str(question_id)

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
        for mapping in (self._current, self._selected, self._custom):
            for key in tuple(mapping):
                if key[0] == session_id:
                    mapping.pop(key, None)
        self._custom_open = {
            key for key in self._custom_open if key[0] != session_id
        }

    def current_index(
        self,
        session_id: str,
        block_uid: int,
        question_count: int,
    ) -> int:
        block_key = str(session_id), int(block_uid)
        last = max(0, int(question_count) - 1)
        current = min(max(0, self._current.get(block_key, 0)), last)
        self._current[block_key] = current
        return current

    def set_current(self, session_id: str, block_uid: int, index: int) -> None:
        self._current[(str(session_id), int(block_uid))] = max(0, int(index))

    def selected_for(self, key: tuple[str, int, str]) -> set[str]:
        return self._selected.setdefault(key, set())

    def custom_for(self, key: tuple[str, int, str]) -> str:
        return self._custom.get(key, "")

    def custom_is_open(self, key: tuple[str, int, str]) -> bool:
        """Whether the custom draft is the active answer, not its visibility."""

        return key in self._custom_open

    def open_custom(self, key: tuple[str, int, str]) -> None:
        self._custom_open.add(key)
        # "Other" is an alternative answer, including for multi-select
        # questions.  It never coexists with predefined choices.
        self.selected_for(key).clear()

    def set_custom(
        self,
        key: tuple[str, int, str],
        text: str,
    ) -> None:
        self.open_custom(key)
        self._custom[key] = str(text)

    def choose_option(
        self,
        key: tuple[str, int, str],
        option_id: str,
        *,
        multiple: bool,
        current_index: int,
        question_count: int,
    ) -> int:
        """Apply a predefined option and return the page to show next."""

        selected = self.selected_for(key)
        option_id = str(option_id)
        # Preserve the draft for a later return, but exclude it from answers
        # while predefined choices are active.
        self._custom_open.discard(key)
        if multiple:
            if option_id in selected:
                selected.remove(option_id)
            else:
                selected.add(option_id)
            return current_index

        selected.clear()
        selected.add(option_id)
        if current_index < max(0, int(question_count) - 1):
            return current_index + 1
        return current_index

    def is_answered(
        self,
        key: tuple[str, int, str],
    ) -> bool:
        if self.custom_is_open(key):
            return bool(self.custom_for(key).strip())
        return bool(self.selected_for(key))

    def answer_payload(
        self,
        session_id: str,
        block_uid: int,
        questions: list[dict],
    ) -> list[dict]:
        payload: list[dict] = []
        for index, question in enumerate(questions):
            question_id = str(question.get("id") or f"question_{index + 1}")
            key = self.question_key(session_id, block_uid, question_id)
            custom_active = self.custom_is_open(key)
            payload.append(
                {
                    "question_id": question_id,
                    "selected_option_ids": (
                        [] if custom_active else sorted(self.selected_for(key))
                    ),
                    "custom": self.custom_for(key) if custom_active else "",
                }
            )
        return payload


__all__ = [
    "QuestionInteractionState",
    "option_marker",
    "split_recommended_label",
]
