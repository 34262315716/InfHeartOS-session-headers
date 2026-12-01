def _rgb(r: float, g: float, b: float, a: float = 1.0) -> tuple[float, float, float, float]:
    """8-bit RGB -> 0..1 float RGBA。所有主题样式文件共用的取色 helper。"""
    return (r / 255, g / 255, b / 255, a)


def _mix(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
    amount: float,
) -> tuple[float, float, float, float]:
    """Mix immutable theme colors at construction time, never per control."""
    weight = max(0.0, min(1.0, amount))
    return (
        first[0] + (second[0] - first[0]) * weight,
        first[1] + (second[1] - first[1]) * weight,
        first[2] + (second[2] - first[2]) * weight,
        first[3] + (second[3] - first[3]) * weight,
    )


def _luminance(color: tuple[float, float, float, float]) -> float:
    """WCAG relative luminance of the opaque color channels."""
    channels = tuple(
        channel / 12.92 if channel <= 0.04045
        else ((channel + 0.055) / 1.055) ** 2.4
        for channel in color[:3]
    )
    return channels[0] * 0.2126 + channels[1] * 0.7152 + channels[2] * 0.0722


def _contrast(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """WCAG contrast ratio between two opaque colors."""
    light, dark = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def _readable(
    color: tuple[float, float, float, float],
    background: tuple[float, float, float, float],
    text: tuple[float, float, float, float],
    minimum: float = 4.5,
) -> tuple[float, float, float, float]:
    """Keep a semantic hue, moving it toward ``text`` until it reaches ``minimum``."""
    for step in range(17):
        candidate = _mix(color, text, step / 16.0)
        if _contrast(candidate, background) >= minimum:
            return candidate
    return text


def _on_color(
    color: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Choose an opaque foreground with the higher WCAG contrast ratio."""
    return (0.0, 0.0, 0.0, 1.0) if _luminance(color) > 0.179 else (1.0, 1.0, 1.0, 1.0)


_WHITE = (1, 1, 1, 1)
_BLACK = (0, 0, 0, 1)
_WHITE_OVERLAY = (*_WHITE[:3], 0.1)
_WHITE_OVERLAY_STRONG = (*_WHITE[:3], 0.2)

_RED = (1, 0, 0, 1)
_GREEN = (0, 1, 0, 1)
_BLUE = (0, 0, 1, 1)

_TRANSPARENT = (0, 0, 0, 0)

_GRAY_24 = (24 / 255, 24 / 255, 24 / 255, 1)
_GRAY_28 = (28 / 255, 28 / 255, 28 / 255, 1)
_GRAY_40 = (40 / 255, 40 / 255, 40 / 255, 1)
_GRAY_41 = (41 / 255, 41 / 255, 41 / 255, 1)
_GRAY_45 = (45 / 255, 45 / 255, 45 / 255, 1)
_GRAY_48 = (48 / 255, 48 / 255, 48 / 255, 1)
_GRAY_56 = (56 / 255, 56 / 255, 56 / 255, 1)
_GRAY_60 = (60 / 255, 60 / 255, 60 / 255, 1)
_GRAY_75 = (75 / 255, 75 / 255, 75 / 255, 1)
_GRAY_84 = (84 / 255, 84 / 255, 84 / 255, 1)
_GRAY_104 = (104 / 255, 104 / 255, 104 / 255, 1)
_GRAY_128 = (128 / 255, 128 / 255, 128 / 255, 1)
_GRAY_166 = (166 / 255, 166 / 255, 166 / 255, 1)
