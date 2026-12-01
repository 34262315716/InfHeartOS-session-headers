"""Shared read-only task details for Genesis progress and the activity island."""
from __future__ import annotations

from functools import lru_cache

from .tooltip import _auto_tooltip_width, _measure_tooltip_height, clear_hover_delay, draw_text_tooltip
from .app.themes import get_theme
from .task_status_text import task_state_text
from .. import task_status
from ...i18n import _T


_STEP_STATES = {"pending": task_status.QUEUED, "in_progress": task_status.WORKING,
                "completed": task_status.COMPLETED, "cancelled": task_status.CANCELLED,
                "failed": task_status.FAILED}


def task_step_lines(steps, *, title="", message="", max_steps=10, char_limit=None):
    states = tuple((status, task_state_text(label)) for status, label in _STEP_STATES.items())
    labels = tuple(_T(label) for label in ("Completed", "{count} earlier steps omitted",
                                          "{count} later steps omitted", "Click to open the task list"))
    return _task_step_lines(tuple(steps), str(title), str(message), states, labels,
                            max(1, min(10, int(max_steps))), char_limit)


@lru_cache(maxsize=16)
def _task_step_lines(steps, title, message, states, summary_labels, max_steps, char_limit):
    # User titles and step content belong in the wrapped body: the shared
    # tooltip's heading intentionally ellipsizes and would lose long titles.
    def shorten(value):
        if char_limit is None or len(value) <= char_limit:
            return value
        return value[:max(1, char_limit - 1)].rstrip() + "…"

    lines = [shorten(value) for value in (title, message) if value]
    completed = sum(step.status == "completed" for step in steps)
    lines.append(f"{summary_labels[0]} · {completed}/{len(steps)}")
    current = next((index for index, step in enumerate(steps) if step.status == "in_progress"),
                   next((index for index, step in enumerate(steps) if step.status == "pending"), 0))
    start = max(0, min(current - max_steps // 2, len(steps) - max_steps))
    end = min(len(steps), start + max_steps)
    if start:
        lines.append(summary_labels[1].format(count=start))
    labels = dict(states)
    # Short titles only: the whole step is in the task list, one click away.
    lines.extend(f"{index}. [{labels.get(step.status, step.status)}] {shorten(_short_title(step.content))}"
                 for index, step in enumerate(steps[start:end], start + 1))
    if end < len(steps):
        lines.append(summary_labels[2].format(count=len(steps) - end))
    lines.append(summary_labels[3])
    return tuple(lines)


def _short_title(content):
    """``agent/ui/task_drawer.short_title``'s title, kept here so this module stays light."""
    text = " ".join(str(content or "").split())
    cut = min((index for index in (text.find(mark) for mark in ("：", ": ", " — ", " - ", "；", "; ")) if index > 0),
              default=-1)
    if 0 < cut <= 28:
        return text[:cut].rstrip()
    if len(text) <= 34:
        return text
    space = text.rfind(" ", 0, 29)
    return (text[:space] if space > 14 else text[:28]).rstrip() + "…"


def _fit_task_step_lines(app, steps, title, message):
    """Measure only when this hover's content or viewport changes."""
    theme = get_theme()
    height = max(80.0, float(app.screen_height) * .75)
    language = (*(_T(label) for label in ("Tasks", "Completed", "Details")), task_state_text(task_status.WORKING))
    signature = (steps, title, message, float(app.screen_width), height, language)
    cached = getattr(app, "_task_steps_hover_layout", None)
    if cached is not None and cached[0] is theme and cached[1] == signature:
        return cached[2], cached[3]

    max_steps, char_limit = 10, None
    while True:
        lines = task_step_lines(steps, title=title, message=message,
                                max_steps=max_steps, char_limit=char_limit)
        width = _auto_tooltip_width(
            app, _T("Tasks"), lines, float(theme.spacing.window_padding[0]),
        )
        measured = _measure_tooltip_height(app, _T("Tasks"), lines, width, theme.spacing.window_padding)
        if measured <= height or (max_steps == 1 and char_limit == 24):
            break
        if char_limit is None:
            char_limit = 240
        elif char_limit > 24:
            char_limit = max(24, char_limit // 2)
        else:
            max_steps -= 1
    app._task_steps_hover_layout = (theme, signature, lines, width)
    return lines, width


def draw_task_steps_tooltip(app, steps, *, title="", message="", anchor,
                            hover_key, hovered=True, preferred="ABOVE"):
    if not steps or not hovered:
        clear_hover_delay(app, hover_key)
        return False
    lines, width = _fit_task_step_lines(app, steps, str(title), str(message))
    return draw_text_tooltip(
        app, _T("Tasks"), lines,
        anchor=anchor, preferred=preferred, hover_key=hover_key,
        hover_delay_ms=350, hovered=hovered,
    )
