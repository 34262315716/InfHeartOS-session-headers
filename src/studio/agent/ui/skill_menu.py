"""Skills in the composer: the ``/`` menu, the skill chip and this chat's skill row.

A skill is activated by ``/name`` at the very start of a message (see
``skills/invocation.py``). People could only use that by typing an exact
English identifier, with no list, no feedback and no trace. Here:

- typing ``/`` at the start of the draft (or the composer's "/" button) opens a
  menu of enabled skills, searchable by translated name, identifier or summary;
- choosing one puts ``/name `` at the start of the draft, drawn as a chip that
  names the skill (removing the chip removes the marker);
- a row above the composer names the skills this chat has loaded, each with x
  to stop using it.

Pure helpers (``skill_query``, ``match_skills``, ``draft_skill``) are tested on
their own; ``SkillMenu`` draws with ImGui.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from slimgui import imgui

from ...gui.app.themes import get_theme
from ...gui.overlay_manager import OverlayLevel
from ...gui.paint import draw_ellipsized_text, draw_smooth_rect_filled
from ....i18n import _T
from ....i18n.translations.skills import CONTEXT as SKILLS_TCTX

_MARKER = re.compile(r"^/(?P<name>[a-z0-9]+(?:-[a-z0-9]+)*(?:/[a-z0-9]+(?:-[a-z0-9]+)*)?)(?=$|\s)")
_QUERY = re.compile(r"^/(?P<query>[^\s/]*)$")
MAX_ROWS = 8


@dataclass(frozen=True)
class SkillOption:
    identifier: str
    name: str
    summary: str
    loaded: bool = False


def _identifier(entry) -> str:
    return str(entry.get("identifier") or entry.get("name") or "")


def _display_name(entry) -> str:
    identifier = _identifier(entry)
    display = str(entry.get("display_name") or identifier)
    return _T(display, SKILLS_TCTX) if display != identifier else identifier


def skill_names(snapshots) -> dict[str, str]:
    """Every listed skill's name in the user's language, enabled or not."""
    return {_identifier(entry): _display_name(entry) for entry in snapshots if _identifier(entry)}


def options_from_snapshots(snapshots) -> tuple[SkillOption, ...]:
    """Enabled, valid skills as the menu shows them, in the user's language."""
    rows = []
    for entry in snapshots:
        if not entry.get("enabled") or not entry.get("valid", True):
            continue
        identifier = _identifier(entry)
        if not identifier:
            continue
        summary = str(entry.get("short_description") or "")
        rows.append(SkillOption(identifier, _display_name(entry),
                                _T(summary, SKILLS_TCTX) if summary else _first_sentence(entry.get("description")),
                                bool(entry.get("loaded"))))
    return tuple(sorted(rows, key=lambda option: (not option.loaded, option.name.casefold())))


def _first_sentence(text) -> str:
    text = " ".join(str(text or "").split())
    cut = min((index for index in (text.find(". "), text.find("。")) if index > 0), default=-1)
    return (text[:cut + 1] if 0 < cut < 90 else text[:90]).strip()


def skill_query(draft: str, cursor: int) -> str | None:
    """The text after a leading "/" while the caret is still in that first word; None otherwise."""
    if cursor < 1 or cursor > len(draft):
        return None
    match = _QUERY.match(draft[:cursor])
    return match.group("query") if match else None


def match_skills(options, query: str) -> tuple[SkillOption, ...]:
    """Options whose name, identifier or summary contain the query, best matches first."""
    needle = query.casefold().strip()
    if not needle:
        return tuple(options)[:MAX_ROWS * 3]

    def rank(option: SkillOption) -> int | None:
        name, identifier = option.name.casefold(), option.identifier.casefold()
        if name.startswith(needle) or identifier.startswith(needle):
            return 0
        if needle in name or needle in identifier:
            return 1
        if needle in option.summary.casefold():
            return 2
        return None

    ranked = sorted(((rank(option), index, option) for index, option in enumerate(options)
                     if rank(option) is not None), key=lambda row: row[:2])
    return tuple(option for _rank, _index, option in ranked)


def draft_skill(draft: str) -> tuple[str, int] | None:
    """The skill marker at the start of a draft: (identifier, end of the marker and its space)."""
    match = _MARKER.match(draft)
    if not match:
        return None
    end = match.end()
    if end < len(draft) and draft[end] == " ":
        end += 1
    return match.group("name"), end


def with_skill(draft: str, identifier: str) -> str:
    """The draft with ``identifier``'s marker at its start, replacing a typed "/query" or another marker."""
    rest = draft
    marker = draft_skill(draft)
    if marker is not None:
        rest = draft[marker[1]:]
    else:
        typed = re.match(r"^/[^\s/]*\s?", draft)
        if typed:
            rest = draft[typed.end():]
    return "/" + identifier + " " + rest.lstrip(" ")


def without_skill(draft: str) -> str:
    marker = draft_skill(draft)
    return draft[marker[1]:] if marker is not None else draft


class SkillMenu:
    """The ``/`` popup above the composer; keyboard follows the composer's @ picker."""

    def __init__(self) -> None:
        self.open = False
        self.index = 0
        self.rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._query: str | None = None
        self._forced = False
        # Esc closed the menu for the "/" being typed; typing on or a new "/" opens it again.
        self._dismissed = False

    def force_open(self) -> None:
        """The composer's "/" button: open the menu without a typed query."""
        self.open, self._forced, self.index, self._dismissed = True, True, 0, False

    def close(self) -> None:
        self.open, self._forced = False, False

    def sync(self, draft: str, cursor: int, focused: bool) -> str | None:
        """Track the typed query; returns it while the menu is open."""
        query = skill_query(draft, cursor) if focused else None
        if query is not None:
            if query != self._query:
                self.index, self._dismissed = 0, False
            self._query = query
            if self._dismissed:
                self.open = False
                return None
            self.open = True
            return query
        if self._forced and self.open:
            return ""
        self.open, self._query, self._forced, self._dismissed = False, None, False, False
        return None

    def key(self, matches) -> tuple[str, str | None]:
        """Up and Down move, Enter chooses, Esc closes; returns (the key taken, the chosen identifier).

        Called before the input draws, like the @ picker. The key taken is "" (none),
        "escape", "move" or "enter". With nothing matching, Enter is left to the composer,
        so a "/command" that is not a skill still sends.
        """
        if not self.open:
            return "", None
        if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
            self.close()
            self._dismissed = True
            return "escape", None
        if not matches:
            return "", None
        if imgui.is_key_pressed(imgui.Key.KEY_DOWN_ARROW, repeat=True):
            self.index = (self.index + 1) % len(matches)
            return "move", None
        if imgui.is_key_pressed(imgui.Key.KEY_UP_ARROW, repeat=True):
            self.index = (self.index - 1) % len(matches)
            return "move", None
        if imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False):
            return "enter", matches[min(self.index, len(matches) - 1)].identifier
        return "", None

    def draw(self, anchor: tuple[float, float], width: float, matches, *, overlay=None) -> str | None:
        """Draw above ``anchor`` (the composer's top left); returns a clicked identifier.

        ``overlay`` is the app's overlay manager: registered at picker level, the menu
        blocks the panel's hover and clicks under it.
        """
        self.rects.clear()
        if not self.open:
            return None
        theme = get_theme()
        palette = theme.palette
        row = max(34.0, imgui.get_text_line_height() * 2.0)
        header = 16.0 + imgui.get_text_line_height()
        # As many rows as fit between the top of the screen and the composer.
        room = max(1, int((anchor[1] - 12.0 - header) // row))
        shown = matches[:min(MAX_ROWS, room)]
        height = (row * max(1, len(shown))) + header
        top = max(6.0, anchor[1] - height - 6.0)
        imgui.set_next_window_pos((anchor[0], top))
        imgui.set_next_window_size((width, height))
        flags = (imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_SAVED_SETTINGS
                 | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV)
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, theme.radius.popup)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (6.0, 6.0))
        imgui.push_style_color(imgui.Col.WINDOW_BG, palette.surface_raised)
        chosen = None
        try:
            visible = imgui.begin("##ComposerSkillMenu", flags=flags)[0]
            if overlay is not None:
                overlay.register_current_window(level=OverlayLevel.PICKER)
            if visible:
                lo = tuple(imgui.get_window_pos())
                self.rects["menu"] = (lo, (lo[0] + width, lo[1] + height))
                imgui.text_disabled(_T("Skills", SKILLS_TCTX) + "  ·  " + _T("Enter to choose, Esc to close", SKILLS_TCTX))
                if not shown:
                    imgui.text_disabled(_T("No matching skill", SKILLS_TCTX))
                dl = imgui.get_window_draw_list()
                inner = max(1.0, imgui.get_content_region_avail()[0])
                for index, option in enumerate(shown):
                    start = tuple(imgui.get_cursor_screen_pos())
                    if imgui.invisible_button("##skill:" + option.identifier, (inner, row)):
                        chosen = option.identifier
                    end = (start[0] + inner, start[1] + row)
                    self.rects["skill:" + option.identifier] = (start, end)
                    if imgui.is_item_hovered():
                        self.index = index
                    if index == self.index:
                        draw_smooth_rect_filled(dl, start, end, imgui.get_color_u32((*palette.accent[:3], .22)),
                                                8.0, target="controls")
                    name_w = min(inner * .42, imgui.calc_text_size(option.name)[0] + 2.0)
                    draw_ellipsized_text(dl, (start[0] + 10.0, start[1]), (start[0] + 10.0 + name_w, end[1]),
                                         option.name, palette.text, (0., .5))
                    tail = option.summary + ("  ·  " + _T("Loaded", SKILLS_TCTX) if option.loaded else "")
                    draw_ellipsized_text(dl, (start[0] + 22.0 + name_w, start[1]), (end[0] - 8.0, end[1]),
                                         tail, palette.text_muted, (0., .5))
            imgui.end()
        finally:
            imgui.pop_style_color()
            imgui.pop_style_var(2)
        return chosen
