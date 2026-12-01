"""Screening for numeric widget format strings that reach C ``printf``.

slimgui forwards a numeric widget's ``format`` argument straight to ImGui,
which hands it to ``vsnprintf`` with exactly one value.  A conversion that does
not match the widget's value type (``%s``/``%ls``/``%n`` and friends), or a
second conversion, makes printf read an argument that was never pushed and
fault inside the CRT during the region draw callback, so caller-supplied
formats are screened before they reach ImGui.
"""

from __future__ import annotations

from functools import lru_cache

from ...logger import logger

# Conversions that consume the widget's numeric value as a number.  Anything
# else (``%s``, ``%S``, ``%ls``, ``%ws``, ``%c``, ``%p``, ``%n``) either reads
# the value as an address or consumes an argument the widget never supplies.
NUMERIC_CONVERSIONS = frozenset("diouxXfFeEgGaA")

# Characters that may appear between ``%`` and the conversion letter: flags,
# width, precision, positional indices and length modifiers.  ``*`` is absent
# on purpose: ImGui supplies exactly one value to printf, so a ``*`` width or
# precision would read an argument that was never pushed.
_SPEC_CHARS = frozenset("-+ #0.0123456789$hlLqjztwI")


def is_numeric_format(fmt: str) -> bool:
    """Whether ``fmt`` consumes at most one value, numerically, as ``%%`` or text.

    A format with two conversions is as unsafe as ``%s``: ImGui pushes the
    widget's single value and printf reads the next slot for the second
    conversion, which was never written.
    """
    index = 0
    length = len(fmt)
    conversions = 0
    while index < length:
        if fmt[index] != "%":
            index += 1
            continue
        index += 1
        if index < length and fmt[index] == "%":
            index += 1
            continue
        while index < length and fmt[index] in _SPEC_CHARS:
            index += 1
        if index >= length or fmt[index] not in NUMERIC_CONVERSIONS:
            return False
        conversions += 1
        if conversions > 1:
            return False
        index += 1
    return True


@lru_cache(maxsize=256)
def safe_numeric_format(fmt: str, fallback: str) -> str:
    """Return ``fmt`` when it is numeric-safe, otherwise ``fallback``.

    Draw code calls this every frame, so the accepted formats are memoised per
    ``(fmt, fallback)`` pair; a rejection is logged once per pair.
    """
    if is_numeric_format(fmt):
        return fmt
    logger.warning(
        "Numeric widget format %r is not a single numeric conversion; using %r",
        fmt,
        fallback,
    )
    return fallback
