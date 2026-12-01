"""Rewrite, Translate and Save as card under an editable prompt, with a frozen pointer selection.

The row uses the panel's own unit (``ui_unit``), so its 16 px labels match the
controls around it. The buttons take the fewest rows that keep every label
whole: one row on a wide panel; Rewrite and Translate, then Save as card, on a
narrower one; one per row when even that is too narrow.
"""
from copy import deepcopy
from dataclasses import replace

from slimgui import imgui

from ...i18n import _T
from ..agent.roles import active_locale
from ..cards.continuity import TRANSLATE_TIPS, translation_target
from ..gui.tooltip import request_item_tooltip
from ..gui.display_scale import ui_unit
from ..gui.scene_surfaces import scene_button, scene_label_width
from ..gui.typography import ACTION

ACTIONS = (("prepare_rewrite", "Rewrite"), ("prepare_translate", "Translate"), ("save", "Save as card"))
BUTTON_HEIGHT = 30.0
GAP = 6.0
# scene_button insets its label 16 units on each side; one unit of slack per side.
LABEL_INSET = 34.0
_ARRANGEMENTS = (((0, 1, 2),), ((0, 1), (2,)), ((0,), (1,), (2,)))


def action_layout(sizes: tuple[float, ...], available: float, gap: float) -> tuple[tuple[tuple[int, float], ...], ...]:
    """Rows of (button, width): the fewest rows that keep every label whole.

    ``sizes`` are the widths the buttons need. Each button gets its size plus an
    equal share of its row's spare width, so a single button spans the row.
    """
    rows = next((rows for rows in _ARRANGEMENTS
                 if all(sum(sizes[i] for i in row) + gap * (len(row) - 1) <= available for row in rows)),
                _ARRANGEMENTS[-1])
    layout = []
    for row in rows:
        spare = max(0.0, available - sum(sizes[i] for i in row) - gap * (len(row) - 1)) / len(row)
        layout.append(tuple((i, min(available, sizes[i] + spare)) for i in row))
    return tuple(layout)


def draw_text_actions(app, workspace, target):
    cache = getattr(workspace, "_text_action_targets", None)
    if cache is None:
        cache = workspace._text_action_targets = {}
    selected = str(target.selection())
    span = target.selection_range()
    frozen = cache.get(target.key)
    if selected.strip() and span and span[0] != span[1]:
        text, span = str(target.read()), tuple(span)
        tokens, references = tuple(target.token_spans()), deepcopy(tuple(target.references()))
        frozen = replace(target, read=lambda: text, selection=lambda: selected,
            selection_range=lambda: span, token_spans=lambda: tokens, references=lambda: references,
            origin=deepcopy(target.origin))
        cache[target.key] = frozen
    elif frozen is not None and (not target.valid() or target.read() != frozen.read()):
        cache.pop(target.key, None)
        frozen = None
    if frozen is None:
        return
    # Clicking these controls can end native InputText's selection before the
    # release frame. Keep the last exact selection until the action consumes it.
    unit = ui_unit(app.screen_scale)
    width = max(1., imgui.get_content_region_avail()[0])
    gap = GAP * unit
    labels = tuple(_T(label) for _action, label in ACTIONS)
    sizes = tuple(scene_label_width(label, unit=unit, size=ACTION.px) + LABEL_INSET * unit for label in labels)
    # The drawn buttons by action, for native checks.
    rects = workspace.__dict__.setdefault("text_action_rects", {})
    rects.clear()
    imgui.push_id("CardTextActions:" + str(target.key))
    try:
        for row in action_layout(sizes, width, gap):
            for position, (index, button_width) in enumerate(row):
                action, label = ACTIONS[index][0], labels[index]
                if position:
                    imgui.same_line(spacing=gap)
                clicked = scene_button("##" + action, label, size=(button_width, BUTTON_HEIGHT * unit), unit=unit,
                                       kind="tile", label_size=ACTION.px)
                rects[action] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                if clicked:
                    _run(workspace, action, frozen)
                    cache.pop(target.key, None)
                if action == "prepare_translate" and imgui.is_item_hovered():
                    # Which way it goes: into the interface language, or English from it.
                    request_item_tooltip(_T(TRANSLATE_TIPS[translation_target(frozen.selection(), active_locale())]))
    finally:
        imgui.pop_id()


def _run(workspace, action, frozen):
    if action == "save":
        text = frozen.selection()
        if any(frozen.read()[a:b] in text for a, b in frozen.token_spans()):
            workspace._report(None, "Choose text without resource mentions for a prompt card", "error")
        else:
            workspace._queue.append(("save_prompt", text))
            workspace._redraw()
    else:
        workspace.enqueue_text_action(action, frozen)
