"""What Aurora, the wallet companion, says: pages of one line each, her catchphrase and when she may speak.

A click opens a conversation: reminders first (each with its buttons), then
the balance and how long it lasts, today's spending, Genesis CP, the plan and
one small line. Every line she says ends with her catchphrase, placed before
the closing mark (中文 喵, 日本語 にゃ, 한국어 냥, English meow); the
Professional commentary tone uses shorter lines without it. ``**`` marks the
figures the dialogue card highlights. She calls the user by their nickname
where it matters: the first page of a conversation and every reminder.

Reminders (``wallet_view.ALERTS``) speak up at most once per kind every 30
minutes; until heard they raise the "!" above her head. Everything here is
bpy-free: callers pass the translation function and the locale.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_FLOOR
from math import isinf

from ..account.wallet_view import ALERTS, WalletView

Translate = Callable[[str], str]

CATCHPHRASES = {"zh_HANS": "喵", "zh_HANT": "喵", "ja_JP": "にゃ", "ko_KR": "냥"}
_DEFAULT_CATCHPHRASE = "meow"
# Closing marks: CJK locales take full-width ones.
_ENDS = {"~": "～", "!": "！", "?": "？", ".": "。", "...": "……"}
_FULL_WIDTH = frozenset({"zh_HANS", "zh_HANT", "ja_JP"})
# A reminder of one kind speaks again only after this long.
REMINDER_COOLDOWN = 30 * 60.0
# How she calls the user by name, per locale; English joins it with a comma.
_ADDRESS = {"zh_HANS": "{name}，", "zh_HANT": "{name}，", "ja_JP": "{name}さん、", "ko_KR": "{name}님, "}
# English words that keep their capital after "Name, ".
_PROPER = frozenset({"I", "I'll", "I'm", "Genesis", "Tripo"})
# One spend at least this large is worth a line, not only a floating number.
BIG_SPEND = Decimal(100)
NAME = "Aurora"


@dataclass(frozen=True)
class Page:
    """One line in the dialogue card; ``actions`` are button keys, ``alert`` the reminder it answers."""

    text: str
    actions: tuple[str, ...] = ()
    alert: str = ""
    mood: str = ""  # a pose for this line: "plead", "happy", "surprised", "cold" or "" (her current one)


def with_catchphrase(text: str, end: str, locale: str, *, professional: bool = False) -> str:
    """``text`` closed by ``end``; a lively line puts the catchphrase before the closing mark."""
    full = locale in _FULL_WIDTH
    mark = _ENDS.get(end, end) if full else end
    if professional:
        # The professional tone states facts: a plain full stop, never a question or a cheer.
        return text + ("。" if full else ".")
    phrase = CATCHPHRASES.get(locale, _DEFAULT_CATCHPHRASE)
    if phrase == _DEFAULT_CATCHPHRASE:
        return f"{text}, {phrase}{mark}"
    bare = text.replace("**", "")
    # After a figure or Latin text the catchphrase stands apart; after CJK it joins the word.
    gap = " " if bare and bare[-1].isascii() and bare[-1].isalnum() else ""
    return f"{text}{gap}{phrase}{mark}"


def whole(amount: Decimal | None) -> str:
    if amount is None:
        return "--"
    return f"{int(amount.to_integral_value(rounding=ROUND_FLOOR)):,}"


def credits_text(amount: Decimal | None) -> str:
    """Credits with up to two decimals and grouping, as the wallet shows them."""
    if amount is None:
        return "--"
    value = amount.quantize(Decimal("0.01"), rounding=ROUND_FLOOR)
    whole_part, _, fraction = format(value, "f").partition(".")
    fraction = fraction.rstrip("0")
    return f"{int(whole_part):,}" + (f".{fraction}" if fraction else "")


def cp_text(amount: Decimal | None) -> str:
    if amount is None:
        return "--"
    value = amount.quantize(Decimal("0.1"), rounding=ROUND_FLOOR)
    return format(value, "f").rstrip("0").rstrip(".") or "0"


@dataclass(frozen=True)
class Voice:
    """How she speaks right now: the translation function, the locale and the commentary tone."""

    translate: Translate
    locale: str
    professional: bool = False
    # The user's nickname; empty when signed out or unknown, and then she uses no name.
    name: str = ""

    def line(self, lively: str, mark: str, professional: str = "", /, *, address: bool = False,
             **values: str | int) -> str:
        """``lively`` (or, in the professional tone, ``professional``) translated, filled and closed by ``mark``.

        ``address`` opens the line with the user's nickname, as in "Alex, you still have …".
        """
        message = professional if self.professional and professional else lively
        text = self.translate(message).format(**values)
        name = self.name.strip()
        if address and name:
            pattern = _ADDRESS.get(self.locale)
            if pattern is not None:
                text = pattern.format(name=name) + text
            else:
                first, _, rest = text.partition(" ")
                word = first.replace("*", "")
                text = f"{name}, " + (text if word in _PROPER or word[1:2].isupper() else text[:1].lower() + text[1:])
        return with_catchphrase(text, mark, self.locale, professional=self.professional)


SMALL_TALK = (("Stretch a little when you get tired", "~"), ("Let's keep going today", "!"),
              ("I keep track of every credit for you", "~"))


def alert_page(kind: str, view: WalletView, voice: Voice) -> Page:
    days = view.runway_days
    if kind == "empty":
        return Page(voice.line("Your credits are used up; new generations can't start", "...",
                               "Credits are used up; new generations will be refused", address=True),
                    ("topup",), kind, "cold")
    if kind == "low":
        return Page(voice.line("Credits last only about **{days} days**... could you top up a little", "?",
                               "Credits last about **{days} days**; consider topping up", address=True,
                               days=max(1, days or 1)),
                    ("topup", "later"), kind, "plead")
    if kind == "cp_low":
        return Page(voice.line("Genesis CP is down to **{cp}**; the Agent's official models will stop soon", "!",
                               "Genesis CP is at **{cp}**; consider an exchange", address=True, cp=cp_text(view.cp)),
                    ("exchange", "later"), kind, "plead")
    plan = view.plan
    used = plan.fraction if plan is not None else 0.0
    if kind == "plan_100":
        return Page(voice.line("This period's budget is used up", "...", "This period's budget is used up",
                               address=True),
                    ("plan", "later"), kind, "cold")
    return Page(voice.line("**{percent}%** of this period's budget is used", "~",
                           "**{percent}%** of this period's budget is used", address=True,
                           percent=int(used * 100)),
                ("plan", "later"), kind, "plead")


def conversation(view: WalletView, voice: Voice, *, alerts: tuple[str, ...], talk: int) -> list[Page]:
    """The pages one click opens: unheard reminders first, then the balances, the plan and a small line."""
    if not view.signed_in:
        return [Page(voice.line("Not signed in yet... sign in and I'll watch your credits", "!",
                                "Sign in to see your credits"), ("login",), mood="plead")]
    pages = [alert_page(kind, view, voice) for kind in ALERTS if kind in alerts]
    if "empty" not in alerts and "low" not in alerts:
        # Without a reminder first, the balance opens the conversation with the user's name.
        first = not pages
        if view.credits is None:
            text = voice.line("Your balance hasn't arrived yet; one moment", "~", "The balance is loading", address=first)
        elif view.runway is None:
            text = voice.line("You still have **{credits}** credits; after a few more days I can tell how long they last",
                              "~", "**{credits}** credits", address=first, credits=credits_text(view.credits))
        elif isinf(view.runway):
            text = voice.line("You still have **{credits}** credits and spent little lately", "~",
                              "**{credits}** credits", address=first, credits=credits_text(view.credits))
        else:
            text = voice.line("You still have **{credits}** credits, about **{days} days** at the recent pace", "~",
                              "**{credits}** credits, about **{days} days**", address=first,
                              credits=credits_text(view.credits), days=max(1, view.runway_days or 1))
        pages.append(Page(text, ("wallet",)))
    if view.today is not None:
        if view.average is not None and view.average > 0 and view.today > view.average * Decimal("1.1"):
            message = "Today you spent **{today}** credits, a bit more than usual"
        elif view.average is not None and view.average > 0 and view.today < view.average * Decimal("0.9"):
            message = "Today you spent **{today}** credits, a bit less than usual"
        else:
            message = "Today you spent **{today}** credits"
        pages.append(Page(voice.line(message, ".", "Spent today: **{today}** credits", today=whole(view.today))))
    if "cp_low" not in alerts and view.cp is not None:
        if view.cp_runway is not None and not isinf(view.cp_runway):
            pages.append(Page(voice.line("Genesis CP is **{cp}**; the official models last about **{days} days**", "!",
                                         "Genesis CP **{cp}**, about **{days} days**", cp=cp_text(view.cp),
                                         days=max(1, view.cp_runway_days or 1))))
        else:
            pages.append(Page(voice.line("Genesis CP is **{cp}**", "~", "Genesis CP **{cp}**", cp=cp_text(view.cp))))
    plan = view.plan
    if plan is not None and "plan_80" not in alerts and "plan_100" not in alerts:
        if plan.projected is not None and plan.days_left > 0:
            text = voice.line("**{left}** credits of the budget are left; at this pace the period ends near **{end}**",
                              "~", "Budget left **{left}**, projected **{end}**", left=whole(plan.remaining),
                              end=whole(plan.projected))
        else:
            text = voice.line("**{left}** credits of the budget are left", "~", "Budget left **{left}**",
                              left=whole(plan.remaining))
        pages.append(Page(text, ("plan",)))
    if not voice.professional:
        message, end = SMALL_TALK[talk % len(SMALL_TALK)]
        pages.append(Page(voice.line(message, end), mood="happy"))
    return pages


def intro(voice: Voice) -> list[Page]:
    return [Page(voice.line("Nice to meet you! I'll watch your credits and CP", "~",
                            "Aurora shows your credits and CP here"), mood="happy"),
            Page(voice.line("Click me for your balance; if I'm in the way, drag me into the top-right corner", "~",
                            "Click for the balance; drag to the top-right corner to tuck away"), ("ok",),
                 mood="happy")]


_SPEND_KINDS = {"model": "This 3D generation cost **{amount}** credits",
                "image": "This image generation cost **{amount}** credits",
                "video": "This video generation cost **{amount}** credits",
                "exchange": "This exchange used **{amount}** credits"}


def spend_page(amount: Decimal, category: str, voice: Voice) -> Page:
    message = _SPEND_KINDS.get(category, "That just cost **{amount}** credits")
    return Page(voice.line(message, "!", message, amount=credits_text(amount)), mood="surprised")


def topup_page(amount: Decimal, view: WalletView, voice: Voice) -> Page:
    return Page(voice.line("Supplies arrived! **{amount}** more credits, thank you", "~",
                           "**{amount}** credits arrived", amount=credits_text(amount)), mood="surprised")


@dataclass
class Reminders:
    """Which reminders are raised, which are still unheard ("!"), when each spoke and which wait after "Later".

    A reminder speaks when it is raised, at most once per kind in
    ``REMINDER_COOLDOWN``; one that stays raised speaks again only after its
    "Later" ran out.
    """

    spoken: dict[str, float] = field(default_factory=dict)
    unheard: set[str] = field(default_factory=set)
    snoozed: dict[str, float] = field(default_factory=dict)
    active: tuple[str, ...] = ()

    def update(self, alerts: tuple[str, ...], now: float) -> tuple[str, ...]:
        """Track ``alerts`` (most urgent first); returns the kinds due to speak now."""
        due = []
        for kind in alerts:
            if kind not in self.active:
                self.unheard.add(kind)
                if now - self.spoken.get(kind, float("-inf")) >= REMINDER_COOLDOWN:
                    due.append(kind)
            elif kind in self.snoozed and now >= self.snoozed[kind]:
                del self.snoozed[kind]
                self.unheard.add(kind)
                due.append(kind)
        self.active = alerts
        self.unheard &= set(alerts)
        for kind in [kind for kind in self.snoozed if kind not in alerts]:
            del self.snoozed[kind]
        return tuple(due)

    def spoke(self, kinds: tuple[str, ...], now: float) -> None:
        for kind in kinds:
            self.spoken[kind] = now

    def heard(self, kind: str) -> None:
        self.unheard.discard(kind)

    def later(self, kind: str, now: float) -> None:
        """"Later": heard for now; if it is still raised after the cooldown she brings it up again."""
        self.spoken[kind] = now
        self.snoozed[kind] = now + REMINDER_COOLDOWN
        self.unheard.discard(kind)


__all__ = ["BIG_SPEND", "CATCHPHRASES", "NAME", "Page", "REMINDER_COOLDOWN", "Reminders", "SMALL_TALK", "Voice",
           "alert_page", "conversation", "cp_text", "credits_text", "intro", "spend_page", "topup_page",
           "whole", "with_catchphrase"]
