from __future__ import annotations

from dataclasses import dataclass

from .scheme import (  # noqa: F401  (re-export building blocks)
    CheckboxColors,
    Color,
    ControlColors,
    DropdownColors,
    EnumTileColors,
    ProgressColors,
    SliderColors,
    StateColor,
    Stroke,
    TextInputColors,
    WindowColors,
    state,
)

Size = tuple[float, float]


# ---------------------------------------------------------------------------
# Layer 1 — 语义调色板(唯一真源)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Palette:
    # 表面
    bg_base: Color
    surface: Color
    surface_raised: Color
    surface_hovered: Color
    # 文字
    text: Color
    text_muted: Color
    text_disabled: Color
    # 意图色
    accent: Color
    accent_hovered: Color
    accent_active: Color
    danger: Color
    warning: Color
    success: Color
    # 线
    border: Color
    divider: Color
    # 结构性表面(无交互状态)
    overlay_bar_bg: Color
    input_area_bg: Color
    icon_inactive: Color
    modal_dim: Color = (0, 0, 0, 0.7)


# ---------------------------------------------------------------------------
# 布局 token
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RadiusTokens:
    window: float
    panel: float
    card: float
    control: float
    control_inner: float
    pill: float
    popup: float
    grab: float = 10
    scrollbar: float = 6
    tab: float = 12
    # Continuous-corner amount in percent.  Zero keeps the native circular
    # rounded rectangle; the preference layer can override this per session.
    smoothing: float = 0.0
    # CONTROLS keeps smoothing on the shared paint layer. SURFACES also opts
    # in the explicitly connected Studio-drawn surfaces.
    smoothing_scope: str = "CONTROLS"
    # User override for rectangular surfaces. Functional circles and pills
    # keep their own geometry, independently of this presentation preference.
    corner_style: str = "THEME"


@dataclass(frozen=True)
class SpacingTokens:
    window_padding: Size
    panel_padding: Size
    card_padding: Size
    cell_padding: Size
    item_spacing: Size
    child_item_spacing: Size
    panel_header_cell_padding: Size
    panel_body_item_spacing: Size
    scrollbar_size: float = 18
    scrollbar_padding: float = 6
    divider_thickness: float = 3.0
    panel_body_padding_y: float = 24
    tab_cell_padding: Size = (3, 0)
    control_height: float = 60.0


# ---------------------------------------------------------------------------
# Layer 2 — 控件主题
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ButtonTheme:
    default: ControlColors
    primary: ControlColors
    secondary: ControlColors
    ghost: ControlColors
    selected: ControlColors
    close: ControlColors
    help: ControlColors


@dataclass(frozen=True)
class ControlTheme:
    buttons: ButtonTheme
    slider: SliderColors
    dropdown: DropdownColors
    enum_tile: EnumTileColors
    progress: ProgressColors
    checkbox: CheckboxColors
    text_input: TextInputColors
    window: WindowColors


# ---------------------------------------------------------------------------
# 业务皮肤
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NavigationSkin:
    image: ControlColors
    video: ControlColors
    model: ControlColors
    customer: ControlColors
    settings: ControlColors
    # 可选: AI Agent 导航色; 主题未定义时由 shell 用回退色。
    agent: ControlColors | None = None
    # 可选: 导航栏当前项(底板 + 前景 + 描边); 未定义时当前项沿用各入口的导航色。
    rail_selected: ControlColors | None = None


@dataclass(frozen=True)
class AssetTypeColors:
    """Media type colors of thumbnail badges: the navigation hues at full chroma.

    Navigation fills are deepened for white labels; these colors are glyphs on
    the badge's dark plate, so they stay saturated and light.
    """
    image: Color
    video: Color
    model: Color
    audio: Color
    group: Color
    text: Color

    def of(self, kind: str) -> Color | None:
        return {"image": self.image, "video": self.video, "model": self.model, "material": self.model, "splat": self.model, "audio": self.audio,
                "group": self.group, "text": self.text}.get(kind)


@dataclass(frozen=True)
class SegmentSkin:
    default: ControlColors
    selected: ControlColors


@dataclass(frozen=True)
class HistorySkin:
    export_button: ControlColors
    list_item_spacing: Size


@dataclass(frozen=True)
class StudioSkins:
    navigation: NavigationSkin
    segment: SegmentSkin
    history: HistorySkin
    # 可选: 面板头关闭钮(底色 + 图标色); 未定义时使用 palette.danger 渐变。
    header_close: ControlColors | None = None
    # 可选: 缩略图类型角标的类型色; 未定义时不画角标。
    asset_type: AssetTypeColors | None = None


# ---------------------------------------------------------------------------
# 顶层主题
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Theme:
    name: str
    display_name: str
    palette: Palette
    radius: RadiusTokens
    spacing: SpacingTokens
    controls: ControlTheme
    skins: StudioSkins
