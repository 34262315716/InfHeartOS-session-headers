from __future__ import annotations

from enum import Enum
from typing import Any, Callable, Dict, TYPE_CHECKING

from slimgui import imgui

from ..gui.app.themes import get_theme
from ..gui.app.themes.scheme import Stroke, Color
from ..gui.controls import Box
from ..gui.paint import BoxStyle, StrokeLayer
from ..gui.widgets import DEFAULT_CHILD_FLAGS
from ...i18n import _T

if TYPE_CHECKING:
    from ..gui.app.app import App


class PropertyType(Enum):
    NONE = "NONE"
    INT = "INT"
    FLOAT = "FLOAT"
    COLOR = "COLOR"
    BOOLEAN = "BOOLEAN"
    ENUM = "ENUM"
    COMBO = "COMBO"
    STRING = "STRING"
    IMAGE = "IMAGE"
    IMAGE_LIST = "IMAGE_LIST"
    MEDIA_LIST = "MEDIA_LIST"


class BaseAdapter:
    def __init__(self, name: str = "") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def get_ctxt(self) -> str:
        return ""

    def get_meta(self, prop: str) -> dict[str, Any]:
        return {}

    def get_value(self, prop: str) -> Any:
        raise NotImplementedError

    def set_value(self, prop: str, value: Any) -> None:
        raise NotImplementedError

    def on_image_action(self, prop: str, action: str) -> None:
        pass


class WidgetDescriptor:
    ptype: PropertyType = PropertyType.NONE

    def __init__(self, widget_name: str, owner: Any):
        self.owner = owner
        self.adapter: BaseAdapter = owner.adapter
        self.widget_name = widget_name
        self.widget_def = self.adapter.get_meta(self.widget_name)
        self.col_bg = (0.2, 0.2, 0.2, 1.0)
        self.col_widget = (0.4, 0.4, 0.4, 1.0)
        self.flags = DEFAULT_CHILD_FLAGS
        self._custom_display_begin: Dict[Callable[[], None], None] = {}
        self._custom_display_end: Dict[Callable[[], None], None] = {}

    @property
    def display_name(self):
        name = self.widget_def.get("display_name", self.widget_name)
        return _T(name, self.adapter.get_ctxt())

    @property
    def value(self):
        return self.adapter.get_value(self.widget_name)

    @value.setter
    def value(self, value):
        self.adapter.set_value(self.widget_name, value)

    def replace_text(self, text: str) -> None:
        """Replace the whole value from code, outside the user's own editing."""
        self.value = text

    @property
    def title(self):
        return self.adapter.name

    @property
    def ui_style(self) -> dict[str, Any]:
        return self.widget_def.get("ui_style") or {}

    @property
    def hide_title(self) -> bool:
        return self.ui_style.get("hide_title", False)

    @property
    def layout_mode(self) -> str:
        """Layout contract for the descriptor's outer container.

        ``control`` is a single-row leaf and therefore must not be wrapped in
        the auto-resizing card child.  The legacy fallback keeps old scalar
        metadata with ``hide_title`` working until it is regenerated with the
        explicit layout value.
        """
        style = self.ui_style
        mode = style.get("layout")
        if mode is not None:
            return str(mode).strip().lower()
        legacy_type = str(self.widget_def.get("type", "")).upper()
        descriptor_type = self.ptype
        scalar_type = descriptor_type in {
            PropertyType.ENUM,
            PropertyType.COMBO,
            PropertyType.INT,
            PropertyType.FLOAT,
        }
        if style.get("hide_title") and (
            legacy_type in {"ENUM", "COMBO", "INT", "FLOAT", "NUMBER"}
            or scalar_type
        ):
            return "control"
        return "card"

    @property
    def is_control_row(self) -> bool:
        if self.layout_mode != "control":
            return False
        widget_type = str(self.widget_def.get("type", "")).upper()
        scalar_type = self.ptype in {
            PropertyType.ENUM,
            PropertyType.COMBO,
            PropertyType.INT,
            PropertyType.FLOAT,
        }
        if (
            widget_type not in {"ENUM", "COMBO", "INT", "FLOAT", "NUMBER"}
            and not scalar_type
        ):
            return False
        # Expanded enums are a multi-cell layout and still need their card
        # container; only a dropdown is a single-row control.
        if self.ptype in {PropertyType.ENUM, PropertyType.COMBO} or widget_type in {
            "ENUM",
            "COMBO",
        }:
            enum_style = str(self.ui_style.get("enum_style", "dropdown"))
            return enum_style.strip().lower() != "expand"
        return True

    def _apply_ui_style_colors(self) -> None:
        self.col_bg = self.ui_style.get("bg_color", self.col_bg)
        self.col_widget = self.ui_style.get("normal_color", self.col_widget)

    def frame_rounding(self) -> float:
        rounding = self.ui_style.get("rounding")
        if rounding is not None:
            return float(rounding)
        return get_theme().radius.control_inner

    def _resolve_ui_color(self, value: Any, default: Color | None = None):
        if isinstance(value, str):
            if value == "bg_color":
                return self.col_bg
            if value == "normal_color":
                return self.col_widget
            theme_color = getattr(get_theme().palette, value, None)
            if theme_color is not None:
                return theme_color
            return default
        if isinstance(value, (list, tuple)) and len(value) >= 4:
            return tuple(float(v) for v in value[:4])
        return default

    def decoration_spec(self) -> Stroke | None:
        decoration = self.ui_style.get("decoration") or {}
        if not isinstance(decoration, dict):
            return None

        outer = self._resolve_ui_color(decoration.get("outer", "bg_base"))
        inner = self._resolve_ui_color(decoration.get("inner", "border"))
        if not outer and not inner:
            return None

        # 用解析后的颜色构造,支持 outer/inner 写成主题色名或 "bg_color"/"normal_color"。
        return Stroke(
            outer=outer,
            inner=inner,
            thickness=float(decoration.get("thickness", 3.0)),
        )

    def decoration_layers(self) -> tuple[StrokeLayer, ...]:
        deco = self.decoration_spec()
        if not deco:
            return ()
        layers: list[StrokeLayer] = []
        if deco.outer:
            layers.append((deco.outer, deco.thickness))
        if deco.inner:
            layers.append((deco.inner, deco.thickness))
        return tuple(layers)

    def resolve_box(self, *, rounding: float | None = None) -> BoxStyle:
        """把 ui_style 统一解析为 paint.BoxStyle(底色 + 由外到内描边)。

        与 decoration_spec 共用同一套颜色解析,作为自绘控件(paint.paint_box / widgets
        的 controls.Box/EnumTile 等)的样式真源,避免各 descriptor 各写一套散装解析。
        """
        self._apply_ui_style_colors()
        strokes = self.decoration_layers()
        rounding = rounding if rounding is not None else self.frame_rounding()
        return BoxStyle(rounding=rounding, fill=self.col_bg, strokes=strokes)

    @property
    def category(self):
        return self.widget_def.get("category", "")

    @property
    def group(self):
        return self.widget_def.get("group", None)

    @property
    def group_display_name(self) -> str:
        name = self.widget_def.get("group_display_name", self.group or "")
        return _T(name, self.adapter.get_ctxt())

    @property
    def visible_when(self):
        """获取可见性条件配置

        Returns:
            dict | None: 条件字典，如 {"input_source": "BlenderRender"}
        """
        return self.widget_def.get("visible_when", None)

    def is_visible(self) -> bool:
        """判断当前是否应该显示

        支持的条件格式：
        1. 单个值：{"input_source": "BlenderRender"}
        2. 多个值(OR)：{"input_source": ["BlenderRender", "LocalFile"]}
        3. 多个条件(AND)：{"input_source": "BlenderRender", "enable_advanced": True}
        4. 非空：{"reference_images": {"present": True}}

        Returns:
            bool: True 表示应该显示，False 表示应该隐藏
        """
        visible_when = self.visible_when

        # 没有条件，默认显示
        if not visible_when:
            return True

        # 检查所有条件是否满足(AND 逻辑)
        for key, expected_value in visible_when.items():
            try:
                current_value = self.adapter.get_value(key)
            except (KeyError, AttributeError):
                # 依赖的参数不存在，默认隐藏
                return False

            if isinstance(expected_value, dict) and "present" in expected_value:
                value = current_value.strip() if isinstance(current_value, str) else current_value
                if bool(value) != expected_value["present"]:
                    return False
            elif isinstance(expected_value, list):
                if current_value not in expected_value:
                    return False
            else:
                # 单个值(精确匹配)
                if current_value != expected_value:
                    return False

        # 所有条件都满足
        return True

    def _calc_window_size(self):
        return (0, 0)

    def _calc_window_title(self) -> str:
        return ""

    def add_custom_display_begin(self, callback):
        self._custom_display_begin[callback] = None

    def remove_custom_display_begin(self, callback):
        self._custom_display_begin.pop(callback)

    def call_custom_display_begin(self, wrapper, app: App):
        for cb in self._custom_display_begin:
            cb(self, wrapper, app)

    def add_custom_display_end(self, callback):
        self._custom_display_end[callback] = None

    def remove_custom_display_end(self, callback):
        self._custom_display_end.pop(callback)

    def call_custom_display_end(self, wrapper, app: App):
        for cb in self._custom_display_end:
            cb(self, wrapper, app)

    def draw_card(self, wrapper, app: App, content_fn):
        """统一卡片外壳:push_id + controls.Box(resolve_box)。

        ui_style 经 resolve_box() 解析为 BoxStyle(底色/圆角/描边),由 Box 负责 child 与描边绘制。
        content_fn(wrapper, app) 在卡片内渲染正文(通常是 display_content)。
        需要在卡片内注入额外 UI 的(如 prompt 高级面板)走 add_custom_display_end,
        会在 call_custom_display_end 时被回调。子类一般只实现 display_content,无需关心卡片外壳。
        """
        imgui.push_id(f"{self.title}_{self.widget_name}")
        w, h = self._calc_window_size()
        with Box(self.resolve_box(), self._calc_window_title()).flags(child_flags=self.flags).size(w, h):
            self.call_custom_display_begin(wrapper, app)
            content_fn(wrapper, app)
            self.call_custom_display_end(wrapper, app)
        imgui.pop_id()

    def display(self, wrapper, app: App):
        if self.is_control_row:
            self.display_control_row(wrapper, app)
            return
        self.draw_card(wrapper, app, self.display_content)

    def display_control_row(self, wrapper, app: App):
        """Render a one-line descriptor without an auto-resizing card child."""
        imgui.push_id(f"{self.title}_{self.widget_name}")
        try:
            # ``draw_card`` resolves UI colors before invoking callbacks. Keep
            # that contract for the compact path even though no Box is used.
            self._apply_ui_style_colors()
            self.call_custom_display_begin(wrapper, app)
            self.display_content(wrapper, app)
            self.call_custom_display_end(wrapper, app)
        finally:
            imgui.pop_id()

    def display_group_content(self, wrapper, app: App):
        """Render only the descriptor body when an outer parameter group owns the card."""
        imgui.push_id(f"{self.title}_{self.widget_name}")
        self.call_custom_display_begin(wrapper, app)
        self.display_content(wrapper, app)
        self.call_custom_display_end(wrapper, app)
        imgui.pop_id()

    def display_content(self, wrapper, app: App):
        pass
