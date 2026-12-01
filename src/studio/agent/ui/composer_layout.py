"""Deterministic composer geometry shared by reservation and drawing."""
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ComposerLayout:
    width: float
    padding: float
    gap: float
    control_height: float
    mode_width: float
    permission_width: float
    header_wrap: bool
    model_width: float
    send_width: float
    stop_width: float
    footer_wrap: bool
    # Which width of each header trigger was chosen: 0 is its fullest label, the last its icon.
    mode_variant: int = 0
    permission_variant: int = 0

    @property
    def inner_width(self):
        return max(1.0, self.width - 2 * self.padding)

    @property
    def header_height(self):
        return self.control_height * (2 if self.header_wrap else 1) + (self.gap if self.header_wrap else 0)

    @property
    def footer_height(self):
        return self.control_height * (2 if self.footer_wrap else 1) + (self.gap if self.footer_wrap else 0)

    @property
    def fixed_height(self):
        # Header -> optional assets -> input -> divider -> footer.
        return 2 * self.padding + self.header_height + self.footer_height + 3 * self.gap + 1


def _widths(value: float | Sequence[float]) -> tuple[float, ...]:
    return (float(value),) if isinstance(value, (int, float)) else tuple(float(item) for item in value) or (0.0,)


def composer_layout(width, control_height, mode_widths, permission_widths, send_width,
                    *, running=False, padding=12.0, gap=8.0, model_min_width=96.0, side_buttons=1):
    """Place the header's mode and permission triggers and the footer's model and send controls.

    ``mode_widths`` and ``permission_widths`` list a trigger's widths from its fullest label to
    its icon alone (one number when it has a single form). The permission gives up its label
    first, then the mode its switches and its word, so no label is cut to an ellipsis; only a
    composer too narrow for both icons moves the permission to a second row.
    """
    width = max(1.0, float(width))
    padding = min(float(padding), width / 8)
    inner = max(1.0, width - 2 * padding)
    height = max(1.0, float(control_height))
    modes, permissions = _widths(mode_widths), _widths(permission_widths)
    order = [(0, index) for index in range(len(permissions))]
    order += [(index, len(permissions) - 1) for index in range(1, len(modes))]
    mode_variant, permission_variant = next(
        ((m, p) for m, p in order if modes[m] + permissions[p] + gap <= inner), order[-1])
    mode = min(inner, modes[mode_variant])
    permission = min(inner, permissions[permission_variant])
    header_wrap = mode + permission + gap > inner
    # A wrapped permission icon keeps its square hit target instead of becoming
    # a full-width selector. The extra row still reserves the control height.
    stop = height if running else 0.0
    send = min(float(send_width), max(1.0, inner - stop - (gap if running else 0.0)))
    # ``side_buttons`` square buttons sit left of the model ("+", and "/" for skills).
    sides = max(1, int(side_buttons))
    model = inner - height * sides - send - stop - gap * ((3 if running else 2) + sides - 1)
    footer_wrap = model < model_min_width
    if footer_wrap:
        model = max(1.0, inner - (height + gap) * sides)
    return ComposerLayout(width, padding, gap, height, mode, permission, header_wrap,
                          model, send, stop, footer_wrap, mode_variant, permission_variant)
