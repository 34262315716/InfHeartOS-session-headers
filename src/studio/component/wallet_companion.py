"""Aurora, the wallet companion: the user's character in the viewport, watching the credits and Genesis CP.

A new install keeps her tucked away on the corner of the user's avatar in the
account bar, silent. Clicking her there (or dragging the HUD battery out)
summons her; the first time she says hello. In the viewport she stands where
the user left her (one place per layout, sticking to the canvas edges) with the
balance battery on her plate, at the size, idle opacity and brightness of the
preferences; hovering her or her speaking shows her at 100%. A click opens her
conversation in the live commentary's black card: unheard reminders first, then
the balances, the plan and one small line. Right-click (or ⋯) opens her menu:
the three looks as sliders, then tuck away, usage & plan, back to the default
place and hide. Reminders, top-ups and large spends make her speak up on her
own unless live commentary is off; amounts float up from her plate. Tucked away
she speaks reminders under the HUD battery; hidden she is silent until summoned.

``gui/wallet_companion_lines`` writes her lines, ``gui/components/
wallet_companion_view`` draws her, and ``app.wallet`` supplies the balances.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin
import time
from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ...utils import get_pref
from ..account.local_profile import resolve_profile
from ..account.wallet_view import ALERTS, WalletView
from ..agent.roles import active_locale
from ..gui import effects_policy, feedback_policy
from ..gui.components.balance_gauge import GaugeSpec, short_cp, whole_credits
from ..gui.components.wallet_companion_view import (CARD_WIDTH, MENU_WIDTH, CompanionMenuSpec, DialogueButton,
                                                    DialogueLayout, DialogueSpec, FigureLayout, FigureSpec, MenuRow,
                                                    MenuSlider, companion_menu_height, dialogue_layout,
                                                    dialogue_window, draw_coins, draw_companion_menu, draw_dialogue,
                                                    draw_drop_zone, draw_emote, draw_figure, draw_float, draw_sprite,
                                                    figure_layout, line_text, place_dialogue, plain,
                                                    plate_gauge_width, reveal_count, round_button)
from ..gui.display_scale import ui_unit
from ..gui.overlay_manager import OverlayLevel
from ..gui.role_text import RoleFonts, role_fonts
from ..gui.texture import TexturePool
from ..gui.tooltip import draw_text_tooltip
from ..gui.wallet_companion_lines import (BIG_SPEND, CATCHPHRASES, NAME, Page, Reminders, Voice, alert_page,
                                          conversation, cp_text, credits_text, intro, spend_page, topup_page)
from ..gui.widgets import mouse_hovering_rect
from ..gui.window_bounds import ViewportSafeRect, get_scene_content_rect, get_viewport_safe_rect
from .account_menu import activate_account
from .character_speech_player import CharacterSpeechPlayer
from .floating_panel_frame import FloatingPanelFrame, PanelPlace, panel_layout

if TYPE_CHECKING:
    from ...preferences import BlenderAIStudioPref
    from ..panels.app import AIStudio

Point = tuple[float, float]
Rect = tuple[Point, Point]
Color = tuple[float, float, float, float]

_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
OWNER = "scene:companion"
_FIGURE = "##WalletCompanion"
_CARD = "##WalletCompanionSay"
_MENU = "##WalletCompanionMenu"
POSES = ("plead", "happy", "surprised", "cold", "dozing")
_SPRITE = "illustrations/companion/{pose}"
_HEAD = "illustrations/companion/head"
# Design pixels: she sticks to a canvas edge closer than _SNAP, keeping _EDGE from it;
# her first place is _HOME from the canvas's bottom-left corner.
_SNAP = 24.0
_EDGE = 8.0
_HOME = 40.0
_MENU_GAP = 10.0  # between her largest size and her menu
_DRAG_START = 6.0
_HOME_SETTLE = 1.0  # seconds before her first place is remembered
# Her looks in percent: (preference, minimum, maximum), as the preferences declare them. Her menu has the first
# three; the bottom fade is set in the settings only.
LOOKS = {"scale": ("studio_companion_scale", 60, 140), "opacity": ("studio_companion_opacity", 30, 100),
         "brightness": ("studio_companion_brightness", 50, 100), "fade": ("studio_companion_fade", 0, 40)}
# Seconds.
_PRESENCE = .12  # hovering or speaking eases her to 100% over about this long
_FLY = .45
_LAND = .7  # share of a flight after which the flying sprite fades into her window
_SURPRISED = 2.6
_HOP = .46
_BOP = .24
_TREMBLE = .54
_SPARKLE = 1.8
_FLOAT = 1.6
_FADE_IN = .16
_IDLE_CLOSE = 12.0  # a revealed line closes this long after it appeared, unless hovered
_ASK_CLOSE = 30.0  # a line with answers waits longer
_AUTO_NEXT = 4.0  # a line she started herself moves on after this, plus reading time
# Her answers: label and button kind.
ANSWERS = {"wallet": ("View wallet", "secondary"), "topup": ("Top up", "primary"), "later": ("Later", "ghost"),
           "exchange": ("Exchange 50 CP…", "accent"), "plan": ("View plan", "secondary"),
           "login": ("Sign in", "primary"), "ok": ("Got it", "secondary")}
_EMOTIONS = {"plead": "CONCERNED", "cold": "CONCERNED", "surprised": "EXCITED", "happy": "CALM"}
_GLUE = tuple(dict.fromkeys((*CATCHPHRASES.values(), "meow")))
_SPENT = (1.0, 226 / 255, 168 / 255, 1.0)
_ARRIVED = (255 / 255, 212 / 255, 59 / 255, 1.0)
_CP = (217 / 255, 213 / 255, 1.0, 1.0)


@dataclass(frozen=True)
class _Float:
    text: str
    color: Color
    started: float


@dataclass(frozen=True)
class _Fly:
    """Her sprite flying from ``start`` to ``end``: into the account bar, or out of it."""
    start: Rect
    end: Rect
    started: float
    pose: str
    opacity: float = 1.0
    brightness: float = 1.0
    fade: float = 0.0


def _inside(point: Point, rect: Rect | None, grow: float = 0.0) -> bool:
    return (rect is not None and rect[0][0] - grow <= point[0] <= rect[1][0] + grow
            and rect[0][1] - grow <= point[1] <= rect[1][1] + grow)


def _ease(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


class WalletCompanion:
    """Aurora in the viewport: her place, her mood, her conversation and her voice."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.frame = FloatingPanelFrame(app, preference="studio_companion_places")
        # The account bar sets its battery's and its avatar badge's rectangles each frame before she draws.
        self.hud_anchor: Rect | None = None
        self.badge_anchor: Rect | None = None
        self.figure_rect: Rect | None = None
        self.card_rect: Rect | None = None
        self.control_rects: dict[str, Rect] = {}
        self.reminders = Reminders()
        self.pose = "happy"
        # Choices made this session, until the TIMER writes them to the preferences.
        self._shown: bool | None = None
        self._silent: bool | None = None
        self._introduced = False
        self._look: dict[str, int] = {}
        # 0 shows her idle look, 1 shows her at 100% (hovered, speaking or dragged).
        self._presence = 0.0
        self._presence_at = 0.0
        self._hovered = False
        self._menu_open = False
        self._menu_position: Point = (0.0, 0.0)
        # While her menu is open: the x she keeps (her left edge if True, else her right), and her bottom.
        self._menu_hold: tuple[float, float, bool] | None = None
        # Her opacity, brightness and bottom fade as last drawn, for a flight into the account bar.
        self._drawn_look = (1.0, 1.0, 0.0)
        # Escape reaches her open menu through the app's key routing, before the frame draws it.
        self._dismiss_menu = False
        # Summoned from the avatar badge: she flies out of it on her next frame and fades in.
        self._summon_from: Rect | None = None
        self._appear_at = -10.0
        self._pages: list[Page] = []
        self._page = 0
        self._page_started = 0.0
        self._revealed_at: float | None = None
        self._opened_at = 0.0
        self._anchor = "figure"
        self._auto = False
        self._intro = False
        self._talks = 0
        self._card_hovered = False
        self._layout_key: tuple[str, float, float, int] | None = None
        self._layout: DialogueLayout | None = None
        self._speech: CharacterSpeechPlayer | None = None
        self._surprised_until = 0.0
        self._sparkle_until = 0.0
        self._hop_started = -10.0
        self._bop_started = -10.0
        self._tremble_started = -10.0
        self._coins_started = -10.0
        self._note_started = -10.0
        self._floats: list[_Float] = []
        self._fly: _Fly | None = None
        # A drag: where the press began and where she was then; dragged out of the account bar.
        self._press: Point | None = None
        self._press_origin: Point | None = None
        self._dragging = False
        self._hud_drag = False
        self._drag_position: Point | None = None
        self._last_mouse_x = 0.0
        self._tilt = 0.0
        self._sprite: Rect | None = None
        self._hud: Rect | None = None
        self._badge: Rect | None = None
        self._home_since = 0.0
        self._closed = False

    # ------------------------------------------------------------ state

    def _prefs(self) -> BlenderAIStudioPref:
        return get_pref()

    def _write(self, name: str, value: bool | int) -> None:
        """Keep ``value`` in the preference ``name``; the TIMER writes it, outside the draw."""
        self.app.schedule_action(lambda _context: setattr(get_pref(), name, value))
        self.app._tag_host_redraw()

    def shown(self) -> bool:
        """Standing in the viewport; otherwise tucked into the corner of the user's avatar."""
        stored = bool(self._prefs().studio_companion_shown)
        if self._shown == stored:
            self._shown = None
        return stored if self._shown is None else self._shown

    def _set_shown(self, value: bool) -> None:
        self._shown = value
        self._write("studio_companion_shown", value)

    def silent(self) -> bool:
        """Hidden: tucked away and quiet until summoned (a new install starts so, too)."""
        stored = bool(self._prefs().studio_companion_silent)
        if self._silent == stored:
            self._silent = None
        return stored if self._silent is None else self._silent

    def _set_silent(self, value: bool) -> None:
        self._silent = value
        self._write("studio_companion_silent", value)

    def _stored_looks(self) -> dict[str, int]:
        pref = self._prefs()
        return {"scale": int(pref.studio_companion_scale), "opacity": int(pref.studio_companion_opacity),
                "brightness": int(pref.studio_companion_brightness), "fade": int(pref.studio_companion_fade)}

    def look(self) -> dict[str, int]:
        """Size, idle opacity, brightness and bottom fade in percent; a slider being dragged wins over the
        preference."""
        return {**self._stored_looks(), **self._look}

    def _keep_look(self, key: str) -> None:
        value = self._look.get(key)
        if value is not None:
            self._write(LOOKS[key][0], value)

    def _forget_written_looks(self) -> None:
        stored = self._stored_looks()
        for key in [key for key, value in self._look.items() if stored[key] == value and not self._menu_open]:
            del self._look[key]

    def introduced(self) -> bool:
        return self._introduced or self._prefs().studio_companion_introduced

    def _mark_introduced(self) -> None:
        if self.introduced():
            return
        self._introduced = True
        self.app.schedule_action(lambda _context: setattr(get_pref(), "studio_companion_introduced", True))

    @property
    def talking(self) -> bool:
        return bool(self._pages)

    def _suppressed(self) -> bool:
        """Full-viewport modes (start page, image editing, setup, training) have the canvas to themselves."""
        app = self.app
        values = app.__dict__
        wizard = values.get("customization_wizard")
        training = values.get("training_center")
        hub = values.get("welcome_hub")
        image_edit = values.get("image_edit")
        chroma_key = values.get("chroma_key")
        return bool((hub is not None and hub.visible) or (wizard is not None and wizard.visible)
                    or (training is not None and training.running)
                    or (image_edit is not None and image_edit.visible)
                    or (chroma_key is not None and chroma_key.visible))

    def _may_speak(self, pref: BlenderAIStudioPref) -> bool:
        """Whether she may speak up on her own now: introduced, not hidden, live commentary on, nothing modal."""
        if not self.introduced() or (self.silent() and not self.shown()):
            return False
        if pref.activity_narration_mode == "OFF" or pref.activity_narration_frequency == "OFF":
            return False
        overlays = self.app.__dict__.get("overlay_manager")
        return not ((overlays is not None and overlays.native_popup_active)
                    or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)
                    or self.app.asset_drag.payload is not None)

    # ------------------------------------------------------------ entry points

    def badge_visible(self) -> bool:
        """The account bar shows her on the avatar's corner while she is tucked away."""
        return not self.shown()

    def badge_alert(self) -> bool:
        """A reminder she has not told yet: the badge lights an amber dot."""
        return bool(self.reminders.unheard)

    def summon(self, source: Rect | None = None) -> None:
        """Bring her into the viewport: she flies out of ``source`` (the avatar badge) and lands in her place."""
        if self.shown() or self._suppressed():
            return
        self._set_shown(True)
        self._set_silent(False)
        self._summon_from = source or self._badge
        self._hop_started = time.monotonic()
        self._close()

    def drag_out_of_hud(self, mouse: Point) -> None:
        """The HUD battery is dragged out: she comes back and follows the pointer until it is released."""
        if self._hud_drag or self.shown() or self._suppressed():
            return
        self._set_shown(True)
        self._set_silent(False)
        self._hud_drag = True
        self._dragging = True
        self._close()
        self._fly = None
        self._last_mouse_x = mouse[0]

    def escape(self) -> bool:
        """Escape closes her open menu; returns whether it was hers to take."""
        if not self._menu_open:
            return False
        self._dismiss_menu = True
        self.app._tag_host_redraw()
        return True

    def reset_place(self) -> None:
        """Forget where she was left in this layout; she returns to her first place."""
        self._menu_hold = None
        self.frame.remember_place(panel_layout(self.app), None)
        self._home_since = 0.0

    def hit_test(self, position: Point | None) -> bool:
        if position is None or self.frame.fading:
            return False
        return _inside(position, self.figure_rect) or _inside(position, self.card_rect)

    def shutdown(self) -> None:
        self._closed = True
        self._close()
        if self._speech is not None:
            self._speech.close()
            self._speech = None
        overlays = self.app.__dict__.get("overlay_manager")
        if overlays is not None:
            overlays.invalidate_owner(OWNER)

    # ------------------------------------------------------------ conversation

    def _open(self, pages: list[Page], anchor: str, *, auto: bool, now: float, pref: BlenderAIStudioPref) -> None:
        if not pages:
            return
        if self._pages and auto:
            # Never interrupt: what she wants to add waits after the current line.
            known = {page.text for page in self._pages}
            fresh = [page for page in pages if page.text not in known]
            self._pages[self._page + 1:self._page + 1] = fresh
            return
        self._pages = list(pages)
        self._anchor, self._auto, self._opened_at = anchor, auto, now
        self._show(0, now, pref)

    def _show(self, index: int, now: float, pref: BlenderAIStudioPref) -> None:
        self._page, self._page_started, self._revealed_at = index, now, None
        page = self._pages[index]
        if page.alert:
            self.reminders.heard(page.alert)
        self._speak(page, pref)
        self.app._tag_host_redraw()

    def _advance(self, now: float, pref: BlenderAIStudioPref) -> None:
        """A click on the card: finish the line, else the next one, else close."""
        if self._revealed_at is None:
            self._page_started = float("-inf")
            return
        if self._page + 1 < len(self._pages):
            self._show(self._page + 1, now, pref)
        else:
            self._close()

    def _close(self) -> None:
        if self._intro:
            self._intro = False
            self._mark_introduced()
        self._pages = []
        self._layout = self._layout_key = None
        self._card_hovered = False
        if self._speech is not None:
            self._speech.stop()

    def _talk(self, view: WalletView, anchor: str, voice: Voice, now: float, pref: BlenderAIStudioPref) -> None:
        alerts = tuple(kind for kind in ALERTS if kind in self.reminders.active and kind not in self.reminders.snoozed)
        pages = conversation(view, voice, alerts=alerts, talk=self._talks)
        self._talks += 1
        self._open(pages, anchor, auto=False, now=now, pref=pref)

    def _answer(self, key: str, now: float, pref: BlenderAIStudioPref) -> None:
        page = self._pages[self._page] if self._pages else None
        if key == "later":
            if page is not None and page.alert:
                self.reminders.later(page.alert, now)
            self._advance(now, pref)
            return
        self._close()
        settings = self.app.settings_panel
        if key in ("wallet", "topup"):
            settings.open_account("wallet")
        elif key == "exchange":
            settings.open_account("wallet")
            settings.account_center.preselect_exchange(50)
        elif key == "plan":
            settings.open_account("plan")
        elif key == "login":
            activate_account(self.app)

    def _speak(self, page: Page, pref: BlenderAIStudioPref) -> None:
        """Her voice under the line, when character speech is on."""
        mode, volume = pref.activity_narration_sound_mode, float(pref.activity_narration_volume)
        if mode == "OFF" or volume <= 0 or not feedback_policy.allowed("speech"):
            return
        key = f"companion:{self._opened_at:.3f}:{self._page}"
        if not feedback_policy.claim_event("speech:" + key):
            return
        if self._speech is None:
            self._speech = CharacterSpeechPlayer()
        accepted = self._speech.speak(plain(page.text), cue_id=key, role_key=NAME, voice=pref.activity_narration_voice,
                                      softness=pref.activity_narration_softness, mode=mode,
                                      emotion=_EMOTIONS.get(page.mood or self.pose, "CALM"), volume=volume,
                                      max_duration=8.0)
        if accepted is False:
            feedback_policy.release_event("speech:" + key)

    # ------------------------------------------------------------ what happened

    def _observe(self, view: WalletView, voice: Voice, now: float, pref: BlenderAIStudioPref, *, figure: bool,
                 hud: bool) -> None:
        """React to this frame's reminders and balance changes."""
        due = self.reminders.update(view.alerts if view.signed_in else (), now)
        speak = self._may_speak(pref) and (figure or hud)
        anchor = "figure" if figure else "hud"
        if due and speak:
            pages = [alert_page(kind, view, voice) for kind in ALERTS if kind in due]
            self._open(pages, anchor, auto=True, now=now, pref=pref)
            self.reminders.spoke(due, now)
        if not view.signed_in:
            return
        for change in self.app.wallet.changes:
            amount = change.amount
            if change.currency == "cp":
                if amount > 0 or view.reminders.spend_float:
                    self._add_float(("+" if amount > 0 else "-") + cp_text(abs(amount)) + " CP", _CP, now)
                continue
            if amount < 0:
                spent = -amount
                if view.reminders.spend_float:
                    self._add_float("-" + credits_text(spent), _SPENT, now)
                if spent >= BIG_SPEND and change.category != "exchange":
                    self._tremble_started = now
                    self._surprised_until = now + _SURPRISED
                    if speak and figure:
                        self._open([spend_page(spent, change.category, voice)], anchor, auto=True, now=now, pref=pref)
            else:
                self._add_float("+" + credits_text(amount), _ARRIVED, now)
                self._surprised_until = now + _SURPRISED
                self._sparkle_until = now + _SPARKLE
                self._hop_started = self._coins_started = now
                if speak and figure:
                    self._open([topup_page(amount, view, voice)], anchor, auto=True, now=now, pref=pref)

    def _add_float(self, text: str, color: Color, now: float) -> None:
        self._floats.append(_Float(text, color, now))
        del self._floats[:-4]

    def _pose(self, view: WalletView, now: float) -> str:
        if self._pages and self._pages[self._page].mood:
            return self._pages[self._page].mood
        if now < self._surprised_until:
            return "surprised"
        if not view.signed_in:
            return "dozing"
        if "empty" in view.alerts or "plan_100" in view.alerts:
            return "cold"
        if view.alerts:
            return "plead"
        return "happy"

    @staticmethod
    def gauge(view: WalletView) -> GaugeSpec:
        if not view.signed_in:
            return GaugeSpec(None, "off", off_text=_T("Not signed in"))
        return GaugeSpec(view.level, view.tone, whole_credits(view.credits),
                         short_cp(view.cp) if view.cp is not None else "",
                         cp_low=view.cp is not None and view.cp < view.reminders.cp_below)

    # ------------------------------------------------------------ frame

    def draw(self) -> None:
        hud, self.hud_anchor = self.hud_anchor, None
        badge, self.badge_anchor = self.badge_anchor, None
        self._hud = hud
        if badge is not None:
            self._badge = badge
        self.figure_rect = self.card_rect = None
        self.control_rects.clear()
        if self._closed:
            return
        app = self.app
        pref = self._prefs()
        view = app.wallet.tick()
        now = time.monotonic()
        unit = ui_unit(app.screen_scale)
        fonts = role_fonts(app.font_manager)
        still = effects_policy.reduced_motion()
        # The nickname she calls the user by; the generic "You" of an unnamed account is no name.
        profile = resolve_profile(app.state)
        name = profile.display_name if profile.logged_in and profile.display_name != "You" else ""
        voice = Voice(_T, active_locale(), pref.activity_narration_tone == "PROFESSIONAL", name)
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
        present = not self._suppressed()
        figure = present and self.shown()
        hud_shown = present and hud is not None
        self._forget_written_looks()
        self._observe(view, voice, now, pref, figure=figure, hud=hud_shown and not figure)
        self.pose = self._pose(view, now)
        # Summoned, she flies out of the badge first; her hello and her card wait until she has landed.
        landing = figure and (self._summon_from is not None or now - self._appear_at < _FLY)
        if figure and not landing and not self.introduced() and not self._intro:
            # The first time she is summoned she says hello.
            self._mark_introduced()
            self._intro = True
            self._hop_started = now
            self._open(intro(voice), "figure", auto=True, now=now, pref=pref)
        target: Rect | None = None
        if figure:
            target = self._draw_figure(view, hud, safe, unit, fonts, now, still, voice, pref)
        elif self._hud_drag:
            self._hud_drag = self._dragging = False
        if not figure and hud_shown:
            target = hud
            self._draw_hud_extras(hud, unit, fonts, now, still)
        self._draw_fly(now, still)
        if self._pages and (target is None or self._anchor != ("figure" if figure else "hud")):
            self._close()
        if self._pages and target is not None:
            if landing:
                self._opened_at = self._page_started = now
            else:
                self._draw_card(target, self._anchor == "hud", safe, unit, fonts, now, still, pref)
        if self._speech is not None:
            self._speech.tick(visible=bool(self._pages), volume=float(pref.activity_narration_volume))
        if (self._pages or self._floats or self._fly is not None or now < self._surprised_until
                or 0.0 < self._presence < 1.0):
            app._tag_host_redraw()

    # ------------------------------------------------------------ figure

    def _obstacles(self) -> list[tuple[float, float, float, float]]:
        """Surfaces her first place keeps clear of, as (x, y, width, height)."""
        values = self.app.__dict__
        rects = [values.get("_studio_mode_bar_rect"), values.get("_tool_bar_window_rect")]
        for name, fields in (("role_command_bar", ("window_rect",)), ("activity_island", ("window_rect",)),
                             ("forge", ("rect",)), ("generation_drafts", ("rect",)),
                             ("space_map", ("entry_rect", "portal_rect")), ("master_move", ("window_rect",)),
                             ("training_center", ("window_rect", "hud_rect"))):
            owner = values.get(name)
            if owner is not None:
                rects.extend(owner.__dict__.get(field) for field in fields)
        cards = values.get("action_cards")
        if cards is not None:
            rects.extend(cards.rects)
        rail = values.get("hero_squad_rail")
        if rail is not None and rail.visible:
            rects.append(rail.window_rect)
        handle = values.get("_scene_asset_handle_rect")
        if handle is not None:
            (x0, y0), (x1, y1) = handle
            rects.append((x0, y0, x1 - x0, y1 - y0))
        return [rect for rect in rects if rect is not None and len(rect) == 4 and rect[2] > 0 and rect[3] > 0]

    def _home(self, size: Point, unit: float) -> Point:
        """Her first place: the bottom-left of the canvas, else another corner clear of the surfaces there."""
        scene = get_scene_content_rect(self.app)
        gap, (width, height) = _HOME * unit, size
        top, bottom = scene.y_min + 2.5 * gap, scene.y_max - height - gap
        left, right = scene.x_min + gap, scene.x_max - width - gap
        candidates = ((left, bottom), (left, top), (right, top), (right, bottom),
                      (left, (scene.y_min + scene.y_max - height) * .5))
        margin = _EDGE * unit
        obstacles = self._obstacles()
        for x, y in candidates:
            x0, y0, x1, y1 = x - margin, y - margin, x + width + margin, y + height + margin
            if not any(x0 < ox + ow and ox < x1 and y0 < oy + oh and oy < y1 for ox, oy, ow, oh in obstacles):
                return x, y
        return candidates[0]

    def _stick(self, position: Point, size: Point, safe: ViewportSafeRect, unit: float) -> Point:
        """Inside the canvas, and against an edge when closer than the snap distance."""
        edge, snap = _EDGE * unit, _SNAP * unit
        low_x, high_x = safe.x_min + edge, max(safe.x_min + edge, safe.x_max - size[0] - edge)
        low_y, high_y = safe.y_min + edge, max(safe.y_min + edge, safe.y_max - size[1] - edge)
        x, y = min(max(position[0], low_x), high_x), min(max(position[1], low_y), high_y)
        if x - low_x < snap:
            x = low_x
        elif high_x - x < snap:
            x = high_x
        if y - low_y < snap:
            y = low_y
        elif high_y - y < snap:
            y = high_y
        return x, y

    def _place(self, size: Point, safe: ViewportSafeRect, unit: float, now: float) -> Point:
        place = self.frame.places().get(panel_layout(self.app))
        if place is None:
            position = self._stick(self._home(size, unit), size, safe, unit)
            # Once the surfaces around her have settled, her first place is kept like a dragged one.
            if not self._home_since:
                self._home_since = now
            elif now - self._home_since > _HOME_SETTLE:
                self._home_since = 0.0
                self._remember(position, size, safe)
            return position
        return self._stick((safe.x_min + place.x * max(0.0, safe.width - size[0]),
                            safe.y_min + place.y * max(0.0, safe.height - size[1])), size, safe, unit)

    def _remember(self, position: Point, size: Point, safe: ViewportSafeRect) -> None:
        fx = (position[0] - safe.x_min) / max(1.0, safe.width - size[0])
        fy = (position[1] - safe.y_min) / max(1.0, safe.height - size[1])
        self.frame.remember_place(panel_layout(self.app),
                                  PanelPlace("free", min(max(fx, 0.0), 1.0), min(max(fy, 0.0), 1.0)))

    def _over_hud(self, sprite: Rect, unit: float) -> Rect | None:
        """The account bar under her head while she is dragged, if any."""
        status = self.app.user_status_bar.window_rect
        if status is None or panel_layout(self.app) != "workbench":
            return None
        x, y, width, height = status
        zone = ((x, y), (x + width, y + height))
        head = ((sprite[0][0] + sprite[1][0]) * .5, sprite[0][1] + (sprite[1][1] - sprite[0][1]) * .3)
        return zone if _inside(head, zone, 10 * unit) else None

    def _hop(self, now: float, still: bool) -> float:
        if still:
            return 0.0
        age = now - self._hop_started
        if 0 <= age < 2 * _HOP:
            return 14.0 * sin(pi * (age % _HOP) / _HOP)
        age = now - self._bop_started
        if 0 <= age < _BOP:
            return 3.0 * sin(pi * age / _BOP)
        return 0.0

    def _draw_figure(self, view: WalletView, hud: Rect | None, safe: ViewportSafeRect, unit: float,
                     fonts: RoleFonts, now: float, still: bool, voice: Voice, pref: BlenderAIStudioPref) -> Rect:
        """Her window: sprite, plate, emotes and floats; returns it for the card to stand clear of."""
        gauge = self.gauge(view)
        gauge_w = plate_gauge_width(gauge, fonts, unit)
        look = self.look()
        scale = look["scale"] / 100.0
        size = figure_layout((0.0, 0.0), scale, gauge_w, unit).window[1]
        mouse = tuple(imgui.get_mouse_pos())
        if self._hud_drag:
            # Called out of the account bar: the pointer holds her by the head.
            sprite_h = size[1] * .8
            self._drag_position = self._stick((mouse[0] - size[0] * .5, mouse[1] - sprite_h * .3), size, safe, unit)
        elif self._press is not None and self._dragging and imgui.is_mouse_down(imgui.MouseButton.LEFT):
            origin = self._press_origin or (0.0, 0.0)
            self._drag_position = self._stick((origin[0] + mouse[0] - self._press[0],
                                               origin[1] + mouse[1] - self._press[1]), size, safe, unit)
        if self._drag_position is not None:
            position = self._drag_position
        elif self._menu_hold is not None:
            # While her menu is open she grows and shrinks away from it, her feet and her far side fixed.
            edge, bottom, keep_left = self._menu_hold
            position = self._stick((edge if keep_left else edge - size[0], bottom - size[1]), size, safe, unit)
        else:
            position = self._place(size, safe, unit, now)
        layout = figure_layout(position, scale, gauge_w, unit)
        self._sprite = layout.sprite
        dragging = self._dragging and self._drag_position is not None
        if dragging and not still:
            self._tilt += (max(-.16, min(.16, (mouse[0] - self._last_mouse_x) * .016)) - self._tilt) * .35
        else:
            self._tilt *= .5
        self._last_mouse_x = mouse[0]
        zone = self._over_hud(layout.sprite, unit) if dragging else None

        # Her idle look, eased to 100% while she is hovered, speaking or dragged; the menu previews the idle look.
        wanted = 1.0 if (self._hovered or self._pages or dragging or self._hud_drag) and not self._menu_open else 0.0
        step = 1.0 if still else min(1.0, max(0.0, now - self._presence_at) / _PRESENCE)
        self._presence += (wanted - self._presence) * step
        if abs(wanted - self._presence) < .01:
            self._presence = wanted
        self._presence_at = now
        opacity = look["opacity"] / 100.0
        brightness = look["brightness"] / 100.0
        opacity += (1.0 - opacity) * self._presence
        brightness += (1.0 - brightness) * self._presence
        self._drawn_look = (opacity, brightness, look["fade"] / 100.0)
        if self._summon_from is not None:
            if not still:
                self._fly = _Fly(self._summon_from, layout.sprite, now, self.pose, *self._drawn_look)
                self._appear_at = now
                # She hops once she has landed.
                self._hop_started = now + _FLY
            self._summon_from = None
        # Flying out of the badge, her window shows only as the flying sprite fades into it.
        appear = min(1.0, max(0.0, (now - self._appear_at - _LAND * _FLY) / ((1.0 - _LAND) * _FLY)))
        frame = self.frame
        alpha = frame.alpha() * opacity * _ease(appear)
        flags = (_FLAGS | imgui.WindowFlags.NO_INPUTS) if frame.fading else _FLAGS
        lo, hi = layout.window
        imgui.set_next_window_pos(lo, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((hi[0] - lo[0], hi[1] - lo[1]), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * alpha)
        clicked = released = False
        try:
            shown = imgui.begin(_FIGURE, False, flags)[0]
            try:
                self.figure_rect = layout.window
                if not frame.fading:
                    self.app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner=OWNER)
                if shown:
                    clicked, released = self._figure_contents(view, layout, gauge, gauge_w, zone, unit, fonts, now,
                                                              still, dragging, brightness, look, pref)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(3)
        if self._menu_hold is not None and not self._menu_open:
            # Her menu closed: she keeps the place she was held at, at her new size.
            self._menu_hold = None
            self._remember(position, size, safe)
        if self._hud_drag and not imgui.is_mouse_down(imgui.MouseButton.LEFT):
            self._hud_drag, released = False, True
        if released:
            self._drop(layout, size, safe, unit, now)
        elif clicked:
            self._bop_started = now
            if self._pages and self._anchor == "figure":
                self._advance(now, pref)
            else:
                self._talk(view, "figure", voice, now, pref)
        return layout.window

    def _figure_contents(self, view: WalletView, layout: FigureLayout, gauge: GaugeSpec, gauge_w: float,
                         zone: Rect | None, unit: float, fonts: RoleFonts, now: float, still: bool, dragging: bool,
                         brightness: float, look: dict[str, int], pref: BlenderAIStudioPref) -> tuple[bool, bool]:
        """Draw her and handle the pointer; returns (clicked, drag released)."""
        dl = imgui.get_window_draw_list()
        lo, hi = layout.window
        sprite = layout.sprite
        self.control_rects["sprite"] = sprite
        # A pressed ⋯ is the active item: the window must stay hovered under it, or the button vanishes mid-click.
        hovered = mouse_hovering_rect(lo, hi, allow_when_blocked_by_active_item=True) and not dragging
        self._hovered = hovered
        clock = imgui.get_time()
        # The guide and everything floating around her may leave her window.
        dl.push_clip_rect((0.0, 0.0), tuple(imgui.get_io().display_size), False)
        try:
            if zone is not None or (dragging and self.app.user_status_bar.window_rect is not None
                                    and panel_layout(self.app) == "workbench"):
                status = self.app.user_status_bar.window_rect
                if status is not None:
                    x, y, width, height = status
                    draw_drop_zone(dl, ((x, y), (x + width, y + height)), unit=unit, hot=zone is not None)
            texture = self._texture(_SPRITE.format(pose=self.pose))
            tremble = 0.0 if still or not 0 <= now - self._tremble_started < _TREMBLE else (
                .035 * sin((now - self._tremble_started) * 70.0))
            spec = FigureSpec(texture=texture, gauge=gauge, tone=view.tone, dim=self.pose == "dozing",
                              cold=self.pose == "cold", breathe=0.0 if still else .5 - .5 * cos(2 * pi * clock / 3.6),
                              tilt=self._tilt + tremble, hop=self._hop(now, still),
                              squash=1.0 if self._press is not None and not self._dragging and not still else 0.0,
                              brightness=brightness, fade=look["fade"] / 100.0)
            draw_figure(dl, layout, spec, unit=unit, fonts=fonts)
            for kind in self._emotes(view, now):
                draw_emote(dl, kind, sprite, unit=unit, fonts=fonts, now=clock, age=now - self._note_started,
                           still=still)
            if not still and 0 <= now - self._coins_started < 1.4:
                draw_coins(dl, sprite, layout.plate, now - self._coins_started, unit=unit)
            base = ((sprite[0][0] + sprite[1][0]) * .5, sprite[0][1] + (sprite[1][1] - sprite[0][1]) * .34)
            self._draw_floats(dl, base, now, unit, fonts, still)
        finally:
            dl.pop_clip_rect()

        # The ⋯ button first: the body behind it takes the pointer only where the button is not.
        menu_open = imgui.is_popup_open(_MENU)
        if (hovered or menu_open) and not dragging:
            center = (sprite[1][0] - 14 * unit, sprite[0][1] + (sprite[1][1] - sprite[0][1]) * .21)
            pressed, _over = round_button(_FIGURE + ":more", center, 13 * unit, unit=unit)
            anchor = ((center[0] - 13 * unit, center[1] - 13 * unit), (center[0] + 13 * unit, center[1] + 13 * unit))
            self.control_rects["more"] = anchor
            if pressed:
                self._open_menu(layout, gauge_w, look, unit)
        imgui.set_cursor_screen_pos(lo)
        imgui.invisible_button(_FIGURE + ":body", (hi[0] - lo[0], hi[1] - lo[1]))
        self.control_rects["body"] = (lo, hi)
        if imgui.is_item_clicked(imgui.MouseButton.RIGHT) and not dragging:
            self._open_menu(layout, gauge_w, look, unit)
        clicked = released = False
        if imgui.is_item_hovered() and not self._dragging:
            imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
        if imgui.is_item_activated():
            self._press = tuple(imgui.get_mouse_pos())
            self._press_origin = lo
            self._dragging = False
        if self._press is not None and imgui.is_item_active() and not self._dragging:
            mouse = imgui.get_mouse_pos()
            if abs(mouse[0] - self._press[0]) + abs(mouse[1] - self._press[1]) > _DRAG_START * unit:
                self._dragging = True
        if self._dragging and self._press is not None:
            imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_ALL)
        if imgui.is_item_deactivated() and self._press is not None:
            released, clicked = self._dragging, not self._dragging
            self._press = None
        self._menu(look, unit, fonts, now)
        if hovered and not self._pages and not self._menu_open:
            self._tooltip(view, (lo, hi))
        return clicked, released

    def _menu_spec(self, look: dict[str, int]) -> CompanionMenuSpec:
        sliders = tuple(MenuSlider(key, label, look[key], LOOKS[key][1], LOOKS[key][2])
                        for key, label in (("scale", _T("Size")), ("opacity", _T("Opacity")),
                                           ("brightness", _T("Brightness"))))
        rows = (MenuRow("tuck", _T("Tuck into the account bar")), MenuRow("plan", _T("Usage & plan")),
                MenuRow("home", _T("Back to the default place")), MenuRow("hide", _T("Hide"), divider=True))
        return CompanionMenuSpec(_T(NAME), self._texture(_HEAD), sliders, rows)

    def _open_menu(self, layout: FigureLayout, gauge_w: float, look: dict[str, int], unit: float) -> None:
        """Open her menu beside her, where it fits next to her largest size, and hold her there while it is open.

        She keeps her feet and her side away from the menu, so resizing never reaches under it and the slider being
        dragged stays under the pointer.
        """
        (x0, y0), (x1, y1) = layout.window
        width = MENU_WIDTH * unit
        height = companion_menu_height(self._menu_spec(look), unit)
        room = max(x1 - x0, figure_layout((0.0, 0.0), LOOKS["scale"][2] / 100.0, gauge_w, unit).window[1][0])
        gap = _MENU_GAP * unit
        right, left = x0 + room + gap, x1 - room - gap - width
        display_w = imgui.get_io().display_size[0]
        on_right = max(0.0, right + width - display_w) <= max(0.0, -left)
        self._menu_position = (right if on_right else left, (y0 + y1 - height) * .5)
        self._menu_hold = (x0 if on_right else x1, y1, on_right)
        imgui.open_popup(_MENU)

    def _menu(self, look: dict[str, int], unit: float, fonts: RoleFonts, now: float) -> None:
        """Her menu: the looks as sliders (each kept when let go), then tuck away, plan, place and hide."""
        self._menu_open = imgui.is_popup_open(_MENU)
        if not self._menu_open:
            return
        action = draw_companion_menu(_MENU, self._menu_spec(look), self._menu_position, unit=unit, fonts=fonts,
                                     rects=self.control_rects, dismiss=self._dismiss_menu)
        self._dismiss_menu = False
        if action.changed is not None:
            key, value = action.changed
            self._look[key] = value
            self.app._tag_host_redraw()
        if action.released:
            self._keep_look(action.released)
        if action.chosen in ("tuck", "hide"):
            self._tuck(now, silent=action.chosen == "hide")
        elif action.chosen == "plan":
            self.app.settings_panel.open_account("plan")
        elif action.chosen == "home":
            self.reset_place()
        self._menu_open = imgui.is_popup_open(_MENU)

    def _tooltip(self, view: WalletView, rect: Rect) -> None:
        if view.signed_in:
            credits = "--" if view.credits is None else credits_text(view.credits)
            cp = "--" if view.cp is None else cp_text(view.cp)
            lines = (_T("Tripo credits {credits} · Genesis CP {cp}").format(credits=credits, cp=cp),
                     _T("Click to talk · Drag to move · Right-click for the menu"))
        else:
            lines = (_T("Click to talk · Drag to move · Right-click for the menu"),)
        draw_text_tooltip(self.app, _T(NAME), lines, anchor=rect, hover_key="companion:figure", hover_delay_ms=800)

    def _emotes(self, view: WalletView, now: float) -> list[str]:
        emotes = []
        if self.pose == "dozing":
            emotes.append("zzz")
        elif self.pose in ("plead", "cold") and not self._pages:
            emotes.append("sweat")
        if view.signed_in and view.loading and view.credits is None:
            emotes.append("dots")
        if now < self._sparkle_until:
            emotes.append("spark")
        if 0 <= now - self._note_started < 2.2:
            emotes.append("note")
        if view.signed_in and self.reminders.unheard and not self._pages:
            emotes.append("alert")
        return emotes

    def _draw_floats(self, dl: imgui.DrawList, base: Point, now: float, unit: float, fonts: RoleFonts,
                     still: bool) -> None:
        self._floats = [item for item in self._floats if now - item.started < _FLOAT]
        for index, item in enumerate(self._floats):
            # Without motion an amount simply shows for a moment, already risen a little.
            draw_float(dl, item.text, item.color, (base[0], base[1] - index * 4 * unit),
                       .45 if still else now - item.started, unit=unit, fonts=fonts)

    def _draw_hud_extras(self, hud: Rect, unit: float, fonts: RoleFonts, now: float, still: bool) -> None:
        """Tucked away, the amounts rise from the account bar's battery."""
        self._floats = [item for item in self._floats if now - item.started < _FLOAT]
        if not self._floats:
            return
        dl = imgui.get_foreground_draw_list()
        self._draw_floats(dl, (hud[0][0] + 70 * unit, hud[0][1]), now, unit, fonts, still)

    def _texture(self, key: str) -> int:
        texture = TexturePool.get_tex_id(key)
        return 0 if TexturePool.is_placeholder_tex_id(texture) else texture

    # ------------------------------------------------------------ tucking away

    def _drop(self, layout: FigureLayout, size: Point, safe: ViewportSafeRect, unit: float, now: float) -> None:
        self._dragging = False
        position = self._drag_position
        self._drag_position = None
        self._press = self._press_origin = None
        if position is None:
            return
        if self._over_hud(layout.sprite, unit) is not None:
            self._tuck(now, silent=False)
            return
        self._remember(position, size, safe)

    def _tuck(self, now: float, *, silent: bool) -> None:
        """Fly into the avatar's corner in the account bar (or toward the canvas corner without it) and tuck away.

        ``silent`` hides her: she stays quiet until summoned again.
        """
        sprite = self._sprite
        if sprite is not None and not effects_policy.reduced_motion():
            badge = self._badge
            if badge is not None:
                end = badge
            else:
                side = (sprite[1][1] - sprite[0][1]) * .16
                corner = (sprite[1][0] + 240.0, sprite[0][1] - 240.0)
                end = (corner, (corner[0] + side * .88, corner[1] + side))
            self._fly = _Fly(sprite, end, now, self.pose, *self._drawn_look)
        self._close()
        self._menu_hold = None
        self._dragging = False
        self._drag_position = None
        self._presence = 0.0
        self._hovered = False
        self._set_shown(False)
        self._set_silent(silent)

    def _draw_fly(self, now: float, still: bool) -> None:
        fly = self._fly
        if fly is None:
            return
        progress = (now - fly.started) / _FLY
        if still or progress >= 1.0:
            self._fly = None
            return
        texture = self._texture(_SPRITE.format(pose=fly.pose))
        if not texture:
            return
        t = _ease(max(0.0, progress))
        (a0, a1), (b0, b1) = fly.start, fly.end
        lo = (a0[0] + (b0[0] - a0[0]) * t, a0[1] + (b0[1] - a0[1]) * t)
        hi = (a1[0] + (b1[0] - a1[0]) * t, a1[1] + (b1[1] - a1[1]) * t)
        alpha = 1.0 if progress < _LAND else max(0.0, (1.0 - progress) / (1.0 - _LAND))
        tint = fly.brightness
        draw_sprite(imgui.get_foreground_draw_list(), texture, (lo, (hi[0], lo[1]), hi, (lo[0], hi[1])),
                    (tint, tint, tint, alpha * fly.opacity), fly.fade)

    # ------------------------------------------------------------ card

    def _draw_card(self, target: Rect, hud: bool, safe: ViewportSafeRect, unit: float, fonts: RoleFonts,
                   now: float, still: bool, pref: BlenderAIStudioPref) -> None:
        page = self._pages[self._page]
        buttons = tuple(DialogueButton(key, _T(ANSWERS[key][0]), ANSWERS[key][1]) for key in page.actions
                        if key in ANSWERS)
        head = self._texture(_HEAD) if hud else 0
        spec = DialogueSpec(_T(NAME), page.text, self._page, len(self._pages), buttons, head=head, glue=_GLUE)
        width = min(CARD_WIDTH * unit, max(1.0, safe.width - 16 * unit))
        key = (page.text, unit, width, len(self._pages))
        if self._layout is None or key != self._layout_key:
            self._layout_key, self._layout = key, dialogue_layout(spec, fonts=fonts, unit=unit, width=width)
        layout = self._layout
        margin = 8 * unit
        area = (safe.x_min + margin, safe.y_min + margin, safe.x_max - margin, safe.y_max - margin)
        place = place_dialogue((layout.width, layout.height), target, area, unit, hud=hud)
        shown = -1
        if self._revealed_at is None:
            count = reveal_count(line_text(layout.lines), now - self._page_started)
            if still or count >= layout.characters:
                self._revealed_at = now
            else:
                shown = count
        if self._card_hovered and self._revealed_at is not None:
            self._revealed_at = now
        lo, hi = dialogue_window(place, unit)
        fade = 1.0 if still else min(1.0, (now - self._opened_at) / _FADE_IN)
        alpha = self.frame.alpha() * (1.0 - (1.0 - fade) ** 3)
        flags = (_FLAGS | imgui.WindowFlags.NO_INPUTS) if self.frame.fading else _FLAGS
        imgui.set_next_window_pos(lo, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((hi[0] - lo[0], hi[1] - lo[1]), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * alpha)
        action = None
        try:
            visible = imgui.begin(_CARD, False, flags)[0]
            try:
                self.card_rect = place.card
                if not self.frame.fading:
                    self.app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner=OWNER + ":say")
                if visible:
                    action = draw_dialogue(_CARD, spec, layout, place, unit=unit, fonts=fonts, shown=shown,
                                           now=imgui.get_time(), still=still, rects=self.control_rects)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(3)
        self._card_hovered = action is not None and action.hovered
        if action is None:
            return
        if action.close:
            later = page.alert and page.actions
            if later:
                self.reminders.later(page.alert, now)
            self._close()
        elif action.button:
            self._answer(action.button, now, pref)
        elif action.advance:
            self._advance(now, pref)
        elif self._revealed_at is not None and not self._card_hovered:
            waited = now - self._revealed_at
            if self._auto and not page.actions and self._page + 1 < len(self._pages):
                if waited > _AUTO_NEXT + .04 * len(plain(page.text)):
                    self._show(self._page + 1, now, pref)
            elif waited > (_ASK_CLOSE if page.actions else _IDLE_CLOSE):
                self._close()



__all__ = ["ANSWERS", "LOOKS", "OWNER", "POSES", "WalletCompanion"]
