"""Markdown 渲染样式: 从全局主题与 FontManager 派生, 按 (主题, 字号) 缓存。

所有颜色在这里一次性转换为 u32, 布局图元直接持有最终值,
每帧回放时无需再做颜色换算。

转换必须用 color_convert_float4_to_u32 而不是 get_color_u32:
后者会乘上当前 style.alpha, 而 Studio 外壳打开时有淡入动画(alpha 0.04→1),
首帧若恰好落在淡入期间(如启动即恢复上次会话), 半透明颜色会被永久烤进缓存,
表现为正文发灰, 直到主题对象更换才恢复。
"""

from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ...gui.app.themes import Theme, get_theme

Color = tuple[float, float, float, float]


def _lighten(color: Color, amount: float) -> Color:
    r, g, b, a = color
    return (r + (1.0 - r) * amount, g + (1.0 - g) * amount, b + (1.0 - b) * amount, a)


@dataclass(slots=True)
class MarkdownStyle:
    body_font: object
    bold_font: object
    heading_font: object
    mono_font: object
    base_size: float
    line_factor: float
    rounding: float
    # 颜色 (u32)
    text_col: int
    italic_col: int  # 斜体降级: 同字体、略降透明度
    muted_col: int
    link_col: int
    link_hover_col: int
    inline_code_col: int
    inline_code_bg: int
    code_col: int
    # Shared semantic code palette: plain/comment/string/number/keyword/
    # type/builtin/constant/operator.  Languages never own colors.
    syntax_cols: tuple[int, ...]
    code_bg: int
    code_border: int
    quote_bar: int
    quote_col: int
    hr_col: int
    table_border: int
    table_header_bg: int
    # Optional per-surface emphasis; shared Markdown keeps its existing color.
    strong_col: int | None = None


# 值为 (theme, style): 缓存持有 theme 引用, 保证其存活期间 id 不会被新主题对象复用
_cache: dict[tuple, tuple[Theme, MarkdownStyle]] = {}


def get_style(font_manager) -> MarkdownStyle:
    theme = get_theme()
    base = imgui.get_font_size()
    key = (id(theme), int(base * 2), id(font_manager.medium_font))
    entry = _cache.get(key)
    if entry is not None:
        return entry[1]

    p = theme.palette
    u32 = imgui.color_convert_float4_to_u32
    accent = p.accent
    text = p.text
    code_text = (*text[:3], text[3] * 0.92)
    style = MarkdownStyle(
        body_font=font_manager.medium_font,
        bold_font=font_manager.bold_font,
        heading_font=font_manager.heavy_font,
        mono_font=font_manager.mono_font,
        base_size=base,
        line_factor=1.45,
        rounding=theme.radius.control_inner,
        text_col=u32(text),
        italic_col=u32((*text[:3], text[3] * 0.8)),
        muted_col=u32(p.text_muted),
        link_col=u32(_lighten(accent, 0.35)),
        link_hover_col=u32(_lighten(accent, 0.6)),
        inline_code_col=u32((0.95, 0.82, 0.6, 1.0)),
        inline_code_bg=u32((1.0, 1.0, 1.0, 0.08)),
        code_col=u32(code_text),
        syntax_cols=(
            u32(code_text),
            u32((0.48, 0.68, 0.52, 0.95)),  # comment
            u32((0.91, 0.73, 0.48, 1.0)),  # string
            u32((0.76, 0.65, 0.93, 1.0)),  # number
            u32(_lighten(accent, 0.38)),  # keyword
            u32((0.42, 0.82, 0.78, 1.0)),  # type
            u32((0.53, 0.75, 0.95, 1.0)),  # builtin
            u32((0.95, 0.59, 0.66, 1.0)),  # constant
            u32((*text[:3], text[3] * 0.76)),  # operator
        ),
        # 黑色叠加 + 细描边, 在 bg_base 面板内嵌套时也能读出层次
        code_bg=u32((0.0, 0.0, 0.0, 0.28)),
        code_border=u32((1.0, 1.0, 1.0, 0.08)),
        quote_bar=u32((*accent[:3], 0.55)),
        quote_col=u32(p.text_muted),
        hr_col=u32(p.border),
        table_border=u32(p.border),
        table_header_bg=u32((1.0, 1.0, 1.0, 0.06)),
    )
    if len(_cache) > 16:
        _cache.clear()
    _cache[key] = (theme, style)
    return style
