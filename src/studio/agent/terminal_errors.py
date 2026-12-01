"""Converge one request failure without losing its original diagnostics."""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .transcript import ErrorBlock, Message


_REQUEST_ID = re.compile(r"request[\s_-]*id[\"']?\s*[:=]\s*[\"']?([\w][\w.:-]{5,127})", re.IGNORECASE)
_DETAILS_KEY = "_related_error_details"
# The [provider, model id] of a truncated reply, whose output limit the user can set.
_OUTPUT_LIMIT_MODEL_KEY = "_output_limit_model"
# What the official backend's balance refusal (HTTP 429 insufficient_quota) leaves
# behind. Relayed teammate failures keep only the text, not the typed error, and
# the lead's own refusal carries the "Not enough Genesis CP" message id.
_QUOTA_MARKERS = ("insufficient_quota", "余额不足", "insufficient balance", "genesis cp")


def same_terminal_error(first: str, second: str) -> bool:
    """Match a request id or a complete cause retained by a parent wrapper."""
    left, right = " ".join(first.split()), " ".join(second.split())
    if not left or not right:
        return False
    left_ids, right_ids = set(_REQUEST_ID.findall(left)), set(_REQUEST_ID.findall(right))
    if left_ids and right_ids:
        return bool(left_ids & right_ids)
    return left == right or (min(len(left), len(right)) >= 24 and (left in right or right in left))


def terminal_error_details(block: ErrorBlock) -> tuple[str, ...]:
    return _details(block.message_values)


def _details(values: dict[str, str | int]) -> tuple[str, ...]:
    raw = values.get(_DETAILS_KEY, "")
    if not isinstance(raw, str) or not raw:
        return ()
    try:
        details = json.loads(raw)
    except ValueError:
        return ()
    return tuple(value for value in details if isinstance(value, str) and value) if isinstance(details, list) else ()


def with_error_detail(values: dict[str, str | int], text: str) -> dict[str, str | int]:
    """A copy of a failure's message values that also keeps ``text`` as a collapsed detail."""
    details = _details(values)
    if not text or text in details:
        return dict(values)
    return {**values, _DETAILS_KEY: json.dumps((*details[-15:], text), ensure_ascii=False)}


def output_limit_values(provider: str, model_id: str) -> dict[str, str | int]:
    """Message values that let a truncated reply lead to its model's output limit."""
    return {_OUTPUT_LIMIT_MODEL_KEY: json.dumps([provider, model_id], ensure_ascii=False)}


def output_limit_model(block: ErrorBlock) -> tuple[str, str] | None:
    """The (provider, model id) whose output limit cut this reply short, if it names one."""
    raw = block.message_values.get(_OUTPUT_LIMIT_MODEL_KEY, "")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    if not (isinstance(value, list) and len(value) == 2 and all(isinstance(part, str) and part for part in value)):
        return None
    return value[0], value[1]


def quota_exhausted_error(block: ErrorBlock) -> bool:
    """The failure, or a teammate failure it retains, is a model balance refusal."""
    texts = (block.message_id, block.message, *terminal_error_details(block))
    return any(marker in text.casefold() for text in texts for marker in _QUOTA_MARKERS)


def retain_error_detail(block: ErrorBlock, text: str) -> bool:
    """Keep a secondary wrapper in persisted diagnostics instead of another row."""
    details = terminal_error_details(block)
    if not text or text == block.message or text in details:
        return False
    block.message_values[_DETAILS_KEY] = json.dumps((*details[-15:], text), ensure_ascii=False)
    return True


def terminal_error_projection(messages: list[Message]) -> dict[int, tuple[str, ...] | None]:
    """Group historical duplicate errors within their run, preserving every text.

    Primary blocks map to collapsed diagnostic details; secondary blocks map to
    None. Empty run ids use the current real user boundary for legacy histories.
    The projection never changes blocks or tool results and needs no filesystem.
    """
    by_run: dict[str, list[list[ErrorBlock]]] = {}
    legacy_run, active_run = "legacy", ""
    for message in messages:
        if message.role == "user" and not message.host_only:
            legacy_run, active_run = "legacy:" + message.message_id, ""
        if message.run_id:
            active_run = message.run_id
        run_id = message.run_id or active_run or legacy_run
        for block in message.blocks:
            if block.kind != "error":
                continue
            groups = by_run.setdefault(run_id, [])
            matches = [group for group in groups if any(
                same_terminal_error(member.message, block.message) for member in group)]
            if not matches:
                groups.append([block])
                continue
            primary = matches[0]
            for group in matches[1:]:
                primary.extend(group)
                groups.remove(group)
            primary.append(block)
    result: dict[int, tuple[str, ...] | None] = {}
    for groups in by_run.values():
        for group in groups:
            primary = group[0]
            details = list(terminal_error_details(primary))
            for block in group[1:]:
                result[block.uid] = None
                details.extend((block.message, *terminal_error_details(block)))
            result[primary.uid] = tuple(dict.fromkeys(text for text in details if text and text != primary.message))
    return result
