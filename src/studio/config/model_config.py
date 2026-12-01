"""模型配置对象与参数归一化"""

from copy import deepcopy
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from ...logger import logger

if TYPE_CHECKING:
    from .url_config import URLConfigManager


def _url_manager() -> "URLConfigManager":
    # 函数内导入: url_config 在偏好注册后才可用, 且部分纯 Python 测试只加载本模块
    from .url_config import URLConfigManager

    return URLConfigManager.get_instance()


# 官方渠道键; 官渠道只走 Tripo 中转, 没有映射时不可用而不是回落 DCC
OFFICIAL_CHANNEL_KEY = "官"
OFFICIAL_CHANNEL_KEYS: frozenset[str] = frozenset({OFFICIAL_CHANNEL_KEY})
# endpoint.auth 取此值表示请求由 Tripo 凭据签名(与 account.backend_names.TRIPO_BACKEND 同值)
TRIPO_AUTH_BACKEND = "tripo"
# 官渠道缺少 Tripo 映射时的原因 msgid, UI 用 _T 翻译后展示
OFFICIAL_CHANNEL_UNMAPPED = "This official channel needs a newer plugin version."
# 目录刷新后已下架(停用或供应商维护)的模型的原因 msgid
MODEL_RETIRED = "This model is not available right now. Choose another model."

PARAM_UI_STYLE_KEYS: tuple[str, ...] = (
    "hide_title",
    "multiline",
    "resizable",
    "enum_style",
    "layout",
    "rounding",
    "highlight_color",
    "active_color",
    "normal_color",
    "bg_color",
)

ParameterScalar = str | int | float | bool | None


def resolve_dynamic_options(
    param_def: dict,
    get_value: Callable[[str], ParameterScalar],
) -> list[str]:
    """Filter catalog enum options using the first matching dependency rule.

    Conditions follow dynamic_bounds semantics. Rules only remove options;
    they cannot introduce a value that the selected backend channel omitted.
    """
    options = list(param_def.get("options") or [])
    rule = resolve_dynamic_option_rule(param_def, get_value)
    excluded = rule.get("exclude") or []
    max_ratio = rule.get("max_aspect_ratio")
    return [
        option for option in options
        if option not in excluded and (
            max_ratio is None or option.lower() == "auto" or aspect_ratio_within_limit(option, max_ratio)
        )
    ]


def resolve_dynamic_option_rule(param_def: dict, get_value: Callable[[str], ParameterScalar]) -> dict:
    for rule in param_def.get("dynamic_options") or []:
        if isinstance(rule, dict) and _bounds_rule_matches(rule.get("when"), get_value):
            return rule
    return {}


def aspect_ratio_within_limit(value: str, max_ratio: int) -> bool:
    width, _, height = value.partition(":")
    try:
        short, long = sorted((int(width), int(height)))
    except ValueError:
        return False
    return short > 0 and long <= short * max_ratio


def normalize_parameter(param: dict[str, Any]) -> dict[str, Any]:
    """将参数定义中的 UI 样式字段归并到 ui_style 子字典。"""
    normalized = deepcopy(param)
    ui_style = dict(normalized.pop("ui_style", None) or {})

    for key in PARAM_UI_STYLE_KEYS:
        if key in normalized:
            ui_style.setdefault(key, normalized.pop(key))

    if ui_style:
        normalized["ui_style"] = ui_style
    return normalized


def normalize_parameters(parameters: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if parameters is None:
        return None
    return [normalize_parameter(param) for param in parameters if isinstance(param, dict)]


def resolve_dynamic_bounds(
    param_def: dict[str, Any],
    get_value: Callable[[str], Any],
) -> tuple[Any, Any]:
    """解析参数当前生效的 min/max(可随其他参数取值变化)。

    ``dynamic_bounds`` 是有序规则列表, 形如::

        dynamic_bounds:
          - max: 150000
            when:
              quad: true

    与 ``visible_when`` 同语义: ``when`` 内多个键为 AND, 值为列表时为 OR;
    按声明顺序取首个命中的规则, 未命中时回退到静态 min/max。
    UI 控件、请求构建器与生成服务校验共用本函数, 保证三处边界一致。
    """
    minimum = param_def.get("min")
    maximum = param_def.get("max")
    for rule in param_def.get("dynamic_bounds") or []:
        if not isinstance(rule, dict):
            continue
        if not _bounds_rule_matches(rule.get("when"), get_value):
            continue
        if "min" in rule:
            minimum = rule["min"]
        if "max" in rule:
            maximum = rule["max"]
        break
    return minimum, maximum


def _bounds_rule_matches(
    conditions: Any,
    get_value: Callable[[str], Any],
) -> bool:
    if not isinstance(conditions, dict) or not conditions:
        return False
    for key, expected in conditions.items():
        try:
            current = get_value(str(key))
        except (KeyError, AttributeError):
            return False
        candidates = expected if isinstance(expected, (list, tuple)) else (expected,)
        if not any(
            current == candidate or str(current) == str(candidate)
            for candidate in candidates
        ):
            return False
    return True


class ModelConfig:
    """模型配置类

    从配置文件加载并管理单个模型的所有配置信息。
    """

    def __init__(self, config_dict: dict):
        self.model_id: str = config_dict["modelId"]
        self.catalog_key: str = str(
            config_dict.get("catalogKey") or config_dict["modelId"]
        )
        self.model_name: str = config_dict["modelName"]
        self.provider: str = config_dict["provider"]
        # 后端目录的渠道键(A / B / 官 / tripo ...), 由 registry 在同步或切换渠道时写入; yaml 模板为空
        self.channel: str = str(config_dict.get("channel") or "")
        self.category: str = config_dict["category"]
        self.endpoint: Dict[str, Any] = config_dict["endpoint"]
        # 官渠道的 Tripo 中转映射; 只在 channel 是官渠道时替代 endpoint
        self.direct_endpoint: Dict[str, Any] = config_dict.get("direct_endpoint") or {}
        # DCC 目录不下发官渠道: 声明了 Tripo 映射的模型由插件补上, 这里是它的目录条目(priceConfigJson / paramsConfigJson)
        self.official_channel: Dict[str, Any] = config_dict.get("official_channel") or {}
        self.parameters: Optional[List[Dict[str, Any]]] = normalize_parameters(config_dict.get("parameters"))
        self.request_builder: Optional[str] = config_dict.get("request_builder")
        self.response_parser: Optional[str] = config_dict.get("response_parser")
        self.pricing: Dict[str, Any] = config_dict.get("pricing") or {}
        self.is_service_default: bool = bool(
            config_dict.get(
                "isServiceDefault",
                config_dict.get("is_service_default", False),
            )
        )

        self.actions: Dict[str, Dict[str, str]] = config_dict.get("actions", {})
        self.default_action: str = config_dict.get("default_action", "generate")
        self.image_text_only: bool = config_dict.get("image_text_only") is True
        if self.image_text_only:
            self.actions = {"generate": self.actions.get("generate", {})}
            self.parameters = [param for param in self.parameters or [] if param.get("name") != "reference_images"]

        self.input_processors: List[Dict[str, Any]] = config_dict.get("input_processors") or []
        self.validators: List[str] = config_dict.get("validators") or []
        # registry 在目录不再列出该模型时置位; 界面仍持有的旧配置据此被提交门禁拒绝
        self.retired: bool = False

    def get_endpoint(self) -> Dict[str, Any]:
        """获取当前生效的端点配置

        路由由「模型 × 渠道」决定: 官渠道声明了 Tripo 映射(direct_endpoint)时返回它
        (builder / parser / 鉴权都随之切换), 其余情况返回 endpoint。Tripo 3D 的
        endpoint 本身就是中转, 因此不需要映射。

        Returns:
            端点配置字典，包含 base_url, entry, method, headers 等
        """
        if self.is_official_channel and self.direct_endpoint:
            return self.direct_endpoint
        return self.endpoint

    @property
    def is_official_channel(self) -> bool:
        return self.channel in OFFICIAL_CHANNEL_KEYS

    @property
    def official_tripo_model(self) -> str:
        """官渠道 Tripo 映射里的 Tripo 模型名; 没有映射时为空串。"""
        if self.direct_endpoint.get("auth") != TRIPO_AUTH_BACKEND:
            return ""
        return str(self.direct_endpoint.get("model") or "").strip()

    def route_unavailable_reason(self) -> str:
        """模型已下架, 或官渠道没有 Tripo 映射(官渠道不回落 DCC)时返回原因 msgid, 否则返回空串。"""
        if self.retired:
            return MODEL_RETIRED
        if self.is_official_channel and self.auth_backend != TRIPO_AUTH_BACKEND:
            return OFFICIAL_CHANNEL_UNMAPPED
        return ""

    @property
    def auth_backend(self) -> str:
        """当前端点鉴权所属的后端名(如 ``tripo``); 空表示我方后端。"""
        return str(self.get_endpoint().get("auth") or "")

    def get_help_url(self) -> str:
        """获取帮助文档 URL"""
        return self.endpoint.get("help_url", "")

    def build_api_url(self) -> str:
        """构建完整的 API URL(支持占位符替换)

        Returns:
            完整的 API 端点 URL
        """
        endpoint = self.get_endpoint()
        base_url = self._resolve_base_url(endpoint.get("base_url", ""))
        entry: str = endpoint.get("entry", "")

        # 替换 entry 中的占位符
        entry = entry.replace("{model}", self.model_id)

        return f"{base_url}/{entry}" if entry else base_url

    _BASE_URL_PLACEHOLDERS: Dict[str, Callable[["URLConfigManager"], Optional[str]]] = {
        "{account_api_base_url}": lambda manager: manager.get_model_api_base_url(),
        "{tripo_api_base_url}": lambda manager: manager.get_tripo_api_base_url(),
    }

    def _resolve_base_url(self, base_url: str) -> str:
        """把 base_url 里的环境占位符换成 URLConfigManager 的当前取值。"""
        for placeholder, resolve in self._BASE_URL_PLACEHOLDERS.items():
            if placeholder not in base_url:
                continue
            try:
                dynamic_base_url = resolve(_url_manager())
                if dynamic_base_url:
                    base_url = base_url.replace(placeholder, dynamic_base_url)
            except Exception as e:
                logger.warning(f"Failed to resolve base_url placeholder {placeholder}: {e}")
        return base_url

    def get_parameter(self, param_name: str) -> Optional[Dict[str, Any]]:
        """根据参数名获取参数定义

        Args:
            param_name: 参数名称

        Returns:
            参数定义字典，如果不存在返回 None
        """
        for param in self.parameters or []:
            if param.get("name") == param_name:
                return param
        return None

    def supports_action(self, action: str) -> bool:
        """检查是否支持指定的功能

        Args:
            action: 功能名称，如 "generate", "edit", "transfer"

        Returns:
            True 如果支持该功能
        """
        # 如果没有定义 actions，则支持所有功能(向后兼容)
        if not self.actions:
            return True
        return action in self.actions

    def get_action_info(self, action: str) -> Optional[Dict[str, str]]:
        """获取功能的详细信息

        Args:
            action: 功能名称

        Returns:
            功能信息字典，包含 display_name 和 description
        """
        return self.actions.get(action)

    def get_action_output_type(self, action: str) -> str:
        """获取指定 action 的实际输出类型。

        优先使用 action 级别的 output_type，回退到模型级别的 category。
        """
        info = self.get_action_info(action)
        if info and "output_type" in info:
            return info["output_type"]
        return self.category

    def get_available_actions(self) -> List[str]:
        """获取所有支持的功能列表

        Returns:
            功能名称列表
        """
        if not self.actions:
            return [self.default_action]
        return list(self.actions.keys())

    def inherit_from_base(self, base_config: "ModelConfig"):
        """从基础模型继承配置

        特价模型可以继承基础模型的以下配置：
        - request_builder (请求构建器)
        - response_parser (响应解析器)
        - parameters (参数定义)
        - endpoint (API 端点，如果未定义)

        Args:
            base_config: 基础模型配置对象
        """
        # 继承请求构建器
        if not self.request_builder:
            self.request_builder = base_config.request_builder

        # 继承响应解析器
        if not self.response_parser:
            self.response_parser = base_config.response_parser

        # 继承输入处理器
        if not self.input_processors:
            self.input_processors = base_config.input_processors

        # 继承模型校验器
        if not self.validators:
            self.validators = base_config.validators

        # 继承参数定义
        # 注意：只有当参数未定义(None)时才继承，空列表 [] 表示明确不需要参数
        if self.parameters is None:
            self.parameters = base_config.parameters

        # 继承端点配置(仅当特价模型未定义时)
        if not self.endpoint:
            self.endpoint = base_config.endpoint
        if not self.direct_endpoint:
            self.direct_endpoint = base_config.direct_endpoint

        # 继承 actions 和 default_action
        # 注意：只有当 actions 未定义或为空字典时才继承
        if not self.actions:
            self.actions = base_config.actions
            self.default_action = base_config.default_action

        if not self.pricing:
            self.pricing = base_config.pricing
