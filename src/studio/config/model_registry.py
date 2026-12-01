"""模型注册器

从配置文件/后端模型列表加载并管理所有模型配置。
拆分说明：
- yaml_parser.py      SimpleYAMLParser
- model_config.py     ModelConfig 与参数归一化
- backend_models.py   后端模型列表 DTO
- model_templates.py  内置模型模板
"""

import json
import re
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from .backend_models import Backend3DModel, BackendImageModel, BackendModelChannel
from .model_config import (
    OFFICIAL_CHANNEL_KEY,
    OFFICIAL_CHANNEL_KEYS,
    PARAM_UI_STYLE_KEYS,
    TRIPO_AUTH_BACKEND,
    ModelConfig,
    normalize_parameter,
    normalize_parameters,
)
from .model_templates import MODEL_TEMPLATE_CLASSES, ImageV2Template, ModelTemplate
from .yaml_parser import SimpleYAMLParser

from ...logger import logger


EXCLUDE_MODAL_ID_MANUALLY = [
    "gemini-3.1-flash-image-preview",
]

# 插件自带官渠道的提交 ID 前缀: 目录里没有这条渠道的 ID, 用 ``tripo:<Tripo 模型>`` 维持 id ↔ name 映射
_PLUGIN_OFFICIAL_ID_PREFIX = "tripo:"

__all__ = [
    "Backend3DModel",
    "BackendImageModel",
    "BackendModelChannel",
    "EXCLUDE_MODAL_ID_MANUALLY",
    "MODEL_TEMPLATE_CLASSES",
    "ImageV2Template",
    "ModelConfig",
    "ModelRegistry",
    "ModelTemplate",
    "PARAM_UI_STYLE_KEYS",
    "SimpleYAMLParser",
    "normalize_parameter",
    "normalize_parameters",
]


class ModelRegistry:
    """模型注册器(单例)

    负责加载和管理所有模型配置。
    支持 YAML 和 JSON 两种格式(优先使用 YAML)。
    提供模型查询、筛选等功能。
    """

    _instance = None
    _INHERIT_KEYS = ("inherit_from", "inheritFrom", "extends")
    _INTERNAL_CONFIG_KEYS = _INHERIT_KEYS + ("abstract",)

    def __init__(self):
        self.models: Dict[str, ModelConfig] = {}
        self._template_models: list[ModelConfig] = []
        self._id_to_name: Dict[str, str] = {}
        self._catalog_key_to_name: Dict[str, str] = {}
        # model_name -> submit_model_id
        self._submit_id_table: Dict[str, str] = {}
        # model_name -> [BackendModelChannel]
        self._image_channels: Dict[str, List[BackendModelChannel]] = {}
        # model_name -> 当前选中渠道名
        self._selected_channel: Dict[str, str] = {}
        self._load_model_config()

    def reset_backend_catalog(self) -> None:
        """Discard service-owned IDs/channels and rebuild the local templates.

        Retire old live references so a panel cannot submit a previous region's
        configuration. Accepted tasks own deep-copied model configurations.
        """
        for model in self.models.values():
            model.retired = True
        self.models.clear()
        self._template_models.clear()
        self._id_to_name.clear()
        self._catalog_key_to_name.clear()
        self._submit_id_table.clear()
        self._image_channels.clear()
        self._selected_channel.clear()
        self._load_model_config()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load_config_file(self) -> dict:
        """加载配置文件(支持 YAML 和 JSON)

        优先级：
        1. models_config.yaml
        2. models_config.json(备选)

        Returns:
            配置字典

        Raises:
            FileNotFoundError: 配置文件不存在
            ValueError: 配置格式错误
        """
        config_dir = Path(__file__).parent
        yaml_file = config_dir / "models_config.yaml"
        json_file = config_dir / "models_config.json"

        # 优先尝试加载 YAML
        if yaml_file.exists():
            try:
                logger.info("Loading config from YAML")
                data = SimpleYAMLParser.load(str(yaml_file))
                logger.info("Successfully loaded from YAML")
                return data
            except Exception as e:
                logger.error(f"Failed to load YAML ({e})")

        # 备选：加载 JSON
        if json_file.exists():
            try:
                logger.info("Loading config from JSON")
                with open(json_file, encoding="utf-8") as f:
                    data = json.load(f)
                logger.info("Successfully loaded from JSON")
                return data
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in config file: {e}")

        return {}

    def _load_model_config(self):
        """从配置文件加载模型

        1. 加载配置文件
        2. 更新id到name映射

        Raises:
            FileNotFoundError: 配置文件不存在
            ValueError: 配置格式错误
            KeyError: 必需字段缺失
        """
        try:
            data = self._load_config_file()
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            raise

        if "models" not in data:
            raise KeyError("Missing 'models' key in config file")

        model_templates = [
            *self._get_builtin_model_templates(),
            *self._normalize_model_item_list(data.get("model_templates") or []),
        ]
        model_items = self._normalize_model_item_list(data["models"])
        raw_model_lookup = self._build_raw_model_lookup([*model_templates, *model_items])
        resolved_cache: dict[int, dict] = {}

        for model_data in model_items:
            try:
                config_dict = self._resolve_model_data(
                    model_data=model_data,
                    raw_model_lookup=raw_model_lookup,
                    resolved_cache=resolved_cache,
                    resolving_stack=[],
                )
                config = ModelConfig(config_dict)
                if model_data.get("abstract"):
                    self._template_models.append(config)
                    continue
                self.models[config.model_name] = config
            except KeyError as e:
                logger.warning(f"Failed to parse base model: missing field {e}")
                continue
            except ValueError as e:
                logger.warning(f"Failed to resolve model inheritance: {e}")
                continue

        # 加载id到name映射
        for model in self.models.values():
            self._update_id_to_name_one(model.model_id, model.model_name)
            self._catalog_key_to_name[model.catalog_key] = model.model_name

        logger.info(f"Total models loaded: {len(self.models)}")

    def _get_builtin_model_templates(self) -> list[dict]:
        return [template.to_model_data() for template in MODEL_TEMPLATE_CLASSES]

    def _normalize_model_item_list(self, value: Any) -> list[dict]:
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return list(value.values())
        return []

    def _build_raw_model_lookup(self, model_items: list[dict]) -> dict[str, dict]:
        """建立可用于继承引用的 modelName/modelId 索引。"""
        lookup: dict[str, dict] = {}
        for item in model_items:
            if not isinstance(item, dict):
                continue
            for key_name in ("modelName", "modelId"):
                key = item.get(key_name)
                if not key:
                    continue
                key = str(key)
                if key in lookup:
                    if lookup[key] is item:
                        continue
                    logger.warning(f"Duplicate model inheritance key ignored: {key}")
                    continue
                lookup[key] = item
        return lookup

    def _resolve_model_data(
        self,
        model_data: dict,
        raw_model_lookup: dict[str, dict],
        resolved_cache: dict[int, dict],
        resolving_stack: list[str],
    ) -> dict:
        """递归展开单个模型的继承配置。"""
        model_identity = self._model_data_identity(model_data)
        cache_key = id(model_data)
        if cache_key in resolved_cache:
            return deepcopy(resolved_cache[cache_key])
        if model_identity in resolving_stack:
            cycle = " -> ".join([*resolving_stack, model_identity])
            raise ValueError(f"circular inheritance detected: {cycle}")

        inherit_ref = self._get_inherit_ref(model_data)
        clean_model_data = self._strip_internal_config_keys(model_data)
        if not inherit_ref:
            resolved = clean_model_data
        else:
            base_data = raw_model_lookup.get(inherit_ref)
            if not base_data:
                raise ValueError(f"{model_identity} inherits missing model/template '{inherit_ref}'")
            base_resolved = self._resolve_model_data(
                model_data=base_data,
                raw_model_lookup=raw_model_lookup,
                resolved_cache=resolved_cache,
                resolving_stack=[*resolving_stack, model_identity],
            )
            resolved = self._merge_model_dict(base_resolved, clean_model_data)

        resolved_cache[cache_key] = deepcopy(resolved)
        return deepcopy(resolved)

    def _model_data_identity(self, model_data: dict) -> str:
        return str(model_data.get("modelName") or model_data.get("modelId") or f"<anonymous:{id(model_data)}>")

    def _get_inherit_ref(self, model_data: dict) -> str:
        for key in self._INHERIT_KEYS:
            value = model_data.get(key)
            if value:
                return str(value)
        return ""

    def _strip_internal_config_keys(self, model_data: dict) -> dict:
        return {key: deepcopy(value) for key, value in model_data.items() if key not in self._INTERNAL_CONFIG_KEYS}

    def _merge_model_dict(self, base: dict, override: dict) -> dict:
        """合并继承配置。

        普通字典递归合并；parameters 按 name 合并，新参数用 insert_after 可紧跟继承来的参数。
        """
        merged = deepcopy(base)
        for key, value in override.items():
            if key == "parameters" and isinstance(value, list):
                merged[key] = self._merge_parameter_lists(merged.get(key), value)
                continue

            if isinstance(merged.get(key), dict) and isinstance(value, dict):
                merged[key] = self._merge_model_dict(merged[key], value)
            else:
                merged[key] = deepcopy(value)
        return merged

    def _merge_parameter_lists(self, base_params: Any, override_params: list) -> list:
        if not isinstance(base_params, list):
            base_params = []
        if not override_params:
            return []

        merged = deepcopy(base_params)
        param_index = self._build_parameter_index(merged)
        for override_param in override_params:
            if not isinstance(override_param, dict):
                merged.append(deepcopy(override_param))
                continue

            param_name = override_param.get("name")
            if not param_name:
                merged.append(deepcopy(override_param))
                continue

            if override_param.get("remove"):
                if param_name in param_index:
                    merged.pop(param_index[param_name])
                    param_index = self._build_parameter_index(merged)
                continue

            if param_name in param_index:
                index = param_index[param_name]
                merged[index] = self._merge_model_dict(merged[index], override_param)
                merged[index].pop("remove", None)
            else:
                new_param = deepcopy(override_param)
                anchor = new_param.pop("insert_after", None)
                if anchor is None:
                    param_index[param_name] = len(merged)
                    merged.append(new_param)
                else:
                    if anchor not in param_index:
                        raise ValueError(f"Missing parameter '{anchor}' before '{param_name}'")
                    merged.insert(param_index[anchor] + 1, new_param)
                    param_index = self._build_parameter_index(merged)

        return merged

    def _build_parameter_index(self, parameters: list) -> dict[str, int]:
        return {str(param.get("name")): index for index, param in enumerate(parameters) if isinstance(param, dict) and param.get("name")}

    def get_model(self, model_name: str) -> ModelConfig:
        """根据模型 Name 获取模型配置

        Args:
            model_name: 模型 Name

        Returns:
            ModelConfig 对象

        Raises:
            ValueError: 模型不存在
        """
        if model_name not in self.models:
            available = ", ".join(self.models.keys())
            raise ValueError(f"Model '{model_name}' not found. Available models: {available}")
        return self.models[model_name]

    def get_model_by_id(self, model_id: str) -> ModelConfig:
        model_name = self.resolve_model_name(model_id)
        if not model_name:
            # 检查登录状态或联系开发者
            error_msg = "Model ID not found. Check your sign-in status or contact the developer."
            logger.error(error_msg)
            raise ValueError(error_msg)
        return self.get_model(model_name)

    def has_model(self, model_name: str) -> bool:
        """检查模型是否存在"""
        return model_name in self.models

    def get_model_by_catalog_key(self, catalog_key: str) -> ModelConfig:
        model_name = self._catalog_key_to_name.get(str(catalog_key), "")
        if not model_name:
            raise ValueError(f"Generation catalog model not found: {catalog_key}")
        return self.get_model(model_name)

    def get_all_models(self) -> List[ModelConfig]:
        """获取所有模型配置"""
        return list(self.models.values())

    def list_models(
        self,
        category: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> List[ModelConfig]:
        """列出符合条件的模型

        Args:
            category: 按类别筛选，如 "IMAGE_GENERATION"
            provider: 按提供商筛选，如 "gemini"

        Returns:
            符合条件的模型配置列表
        """
        result = []
        for model in self.models.values():
            # 类别筛选
            if category and model.category != category:
                continue

            # 提供商筛选
            if provider and model.provider != provider:
                continue

            result.append(model)
        # yaml 按「新家族在前、家族内新版本在前」排列; 目录与同步顺序不代表运营排序
        rank = {id(template): index for index, template in enumerate(self._template_models)}
        return sorted(result, key=lambda model: (
            not model.is_service_default, rank.get(id(self._template_of(model)), len(rank))))

    def update_id_to_name(self, id_name_map: Dict[str, str]) -> None:
        """更新 ID 到 Name 的映射"""
        self._id_to_name.update(id_name_map)

    def _update_id_to_name_one(self, model_id: str, model_name: str) -> None:
        """更新单个 ID 到 Name 的映射"""
        self._id_to_name[model_id] = model_name

    def resolve_model_name(self, model_id: str) -> str:
        return self._id_to_name.get(model_id, "")

    def update_submit_ids(self, submit_id_data: Dict[str, str]) -> None:
        """更新 model_name -> submit_model_id 映射

        Args:
            submit_id_data: {model_name: model_id}
        """
        self._submit_id_table = submit_id_data
        logger.info(f"Submit ID table updated: {len(self._submit_id_table)} models")

    def resolve_submit_id(self, model_name: str) -> Optional[str]:
        """根据模型名称解析提交 ID

        Args:
            model_name: 模型名称

        Returns:
            提交给后端的 model_id，找不到时返回 None
        """
        return self._submit_id_table.get(model_name)

    # ==================== 动态模型管理（账户模式） ====================

    def add_model(self, model_config: ModelConfig) -> None:
        """动态添加或替换模型配置。"""
        previous = self.models.get(model_config.model_name)
        if previous is not None:
            self._catalog_key_to_name.pop(previous.catalog_key, None)
        self.models[model_config.model_name] = model_config
        self._update_id_to_name_one(model_config.model_id, model_config.model_name)
        self._catalog_key_to_name[model_config.catalog_key] = model_config.model_name

    def remove_model(self, model_name: str) -> None:
        """动态删除模型配置并清理映射。"""
        model_config = self.models.pop(model_name, None)
        if not model_config:
            return
        # 面板与客户端可能仍持有这份配置; 标记后提交门禁会拒绝它, 不再带着旧的提交 ID 发出
        model_config.retired = True

        for model_id, mapped_name in list(self._id_to_name.items()):
            if mapped_name == model_name or model_id == model_config.model_id:
                self._id_to_name.pop(model_id, None)
        self._catalog_key_to_name.pop(model_config.catalog_key, None)
        self._submit_id_table.pop(model_name, None)

    def sync_image_models_from_backend(self, image_models: list[BackendImageModel]) -> dict[str, Any]:
        """同步 v1/model/list 返回的 imageModel(多渠道)到注册表。

        只注册本地 yaml 中有对应条目(modelName/modelId/catalogKey 匹配)的服务端模型，
        统一切到 V2 提交/解析流程。每个模型按其当前选中渠道(默认沿用旧选择，否则取首个渠道)生成配置。
        DCC 目录不下发 Tripo 官渠道: yaml 声明了 Tripo 映射的模型由插件把官渠道补在目录渠道之后,
        目录没列出的这类模型只带官渠道上架; ``model_count`` 仍只计目录模型。
        """
        account_only_image_names = {m.model_name for m in self.models.values() if m.category == "IMAGE_GENERATION"}
        backend_names: set[str] = set()
        id_map: dict[str, str] = {}
        pricing: dict[str, Any] = {}
        submit_ids: dict[str, str] = {}
        new_channels: dict[str, list[BackendModelChannel]] = {}
        new_selected: dict[str, str] = {}

        entries: list[tuple[BackendImageModel, ModelConfig]] = []
        for m in image_models:
            if not m.channels:
                continue
            base_config = self._find_local_base("IMAGE_GENERATION", m.display_name, m.model_key)
            if base_config is None:
                logger.info(f"Skip backend image model without local config: '{m.display_name}'")
                continue
            entries.append((self._with_plugin_official_channel(m, base_config), base_config))
        catalog_count = len(entries)
        entries.extend(self._official_only_image_models({self._template_of(base) for _, base in entries}))

        for m, base_config in entries:
            backend_names.add(m.display_name)
            new_channels[m.display_name] = list(m.channels)

            channel = self._resolve_default_channel(m, self._selected_channel.get(m.display_name), base_config)
            new_selected[m.display_name] = channel.channel

            config = self._build_image_model_config_from_backend(
                m.display_name,
                channel,
                base_config=base_config,
                catalog_key=m.model_key,
            )
            self.add_model(config)
            pricing[m.display_name] = deepcopy(channel.price_config)
            submit_ids[m.display_name] = channel.submit_id
            for c in m.channels:
                if c.submit_id:
                    id_map[c.submit_id] = m.display_name

        self._image_channels = new_channels
        self._selected_channel = new_selected

        for model_name in account_only_image_names - backend_names:
            self.remove_model(model_name)
            self._image_channels.pop(model_name, None)
            self._selected_channel.pop(model_name, None)

        self._order_image_models_by_template()
        self.update_id_to_name(id_map)
        logger.info(f"Image models synced: {catalog_count} from the catalog, {len(backend_names) - catalog_count} official only")
        return {
            "model_count": catalog_count,
            "id_map": id_map,
            "pricing": pricing,
            "submit_ids": submit_ids,
        }

    def sync_3d_models_from_backend(self, models_3d: list[Backend3DModel]) -> dict[str, Any]:
        """同步 v1/model/list 返回的 3dModel。

        新版 3dModel 结构为 {modelId: {channel: config}}，外层 key 对应本地 modelId；
        只注册本地 yaml 中有对应条目的服务端模型。Tripo 3D 只走 Tripo 中转、不由 DCC 提供,
        目录没列出(或整组缺失)的 Tripo 模型按 yaml 原样上架, 目录列出时更新提交 ID / 参数。
        Tripo 3D 的价格由插件本地配置维护, 忽略目录价格; 其他模型仍同步目录价格。
        旧版 list 结构仍按本地 Tripo 模型顺序 zip 回退。
        """
        pricing: dict[str, Any] = {}
        submit_ids: dict[str, str] = {}
        id_map: dict[str, str] = {}

        backend_by_key = {entry.model_key: entry for entry in models_3d if entry.model_key}
        legacy_entries = [entry for entry in models_3d if not entry.model_key]

        targets = [
            model
            for model in self.models.values()
            if model.category == "MODEL_GENERATION"
            and (model.pricing or {}).get("resolver") == "TripoModelPricingResolver"
        ]

        if backend_by_key or not legacy_entries:
            service_names: set[str] = set()
            listed_templates: set[Optional[ModelConfig]] = set()
            for backend in backend_by_key.values():
                if not backend.channels:
                    continue
                base_config = self._find_local_base(
                    "MODEL_GENERATION", backend.model_key, backend.display_name
                )
                if base_config is None:
                    logger.info(
                        f"Skip backend 3D model without local config: '{backend.model_key}'"
                    )
                    continue
                listed_templates.add(self._template_of(base_config))
                channel = self._resolve_backend_channel(
                    backend.channels,
                    self._selected_channel.get(backend.display_name),
                )
                model_name = (
                    channel.display_name
                    or (
                        base_config.model_name
                        if base_config.catalog_key == backend.model_key
                        else ""
                    )
                    or backend.model_key
                )
                service_names.add(model_name)
                if base_config.pricing.get("resolver") != "TripoModelPricingResolver":
                    pricing[model_name] = deepcopy(channel.price_config)
                submit_ids[model_name] = channel.submit_id
                id_map[channel.submit_id] = model_name
                config = self._build_3d_model_config_from_backend(
                    base_config,
                    channel,
                    model_name=model_name,
                    catalog_key=backend.model_key,
                )
                self.add_model(config)

            for template in self._template_models:
                if (
                    template.category == "MODEL_GENERATION"
                    and template.auth_backend == TRIPO_AUTH_BACKEND
                    and template not in listed_templates
                ):
                    service_names.add(template.model_name)
                    self.add_model(ModelConfig(self._model_config_to_dict(template)))

            for model_name in {
                model.model_name
                for model in targets
            } - service_names:
                self.remove_model(model_name)
        else:
            legacy_template = self._template_for_category("MODEL_GENERATION")
            for index, backend in enumerate(legacy_entries):
                if not backend.channels:
                    continue
                channel = backend.channels[0]
                local_model = targets[index] if index < len(targets) else legacy_template
                if local_model is None:
                    continue
                model_name = local_model.model_name
                if local_model.pricing.get("resolver") != "TripoModelPricingResolver":
                    pricing[model_name] = deepcopy(channel.price_config)
                submit_ids[model_name] = channel.submit_id
                id_map[channel.submit_id] = model_name
                config = self._build_3d_model_config_from_backend(
                    local_model,
                    channel,
                    model_name=model_name,
                    catalog_key=local_model.catalog_key,
                )
                self.add_model(config)

        if id_map:
            self.update_id_to_name(id_map)
        return {
            "pricing": pricing,
            "submit_ids": submit_ids,
            "id_map": id_map,
        }

    def _build_3d_model_config_from_backend(
        self,
        base_config: ModelConfig,
        channel: BackendModelChannel,
        *,
        model_name: str,
        catalog_key: str,
    ) -> ModelConfig:
        config_dict = self._model_config_to_dict(base_config)
        config_dict["catalogKey"] = str(
            channel.metadata.get("catalogKey")
            or channel.metadata.get("modelKey")
            or catalog_key
            or model_name
        )
        config_dict["modelId"] = channel.submit_id
        config_dict["modelName"] = model_name
        config_dict["provider"] = channel.channel or base_config.provider
        config_dict["channel"] = channel.channel
        config_dict["category"] = "MODEL_GENERATION"
        self._apply_channel_metadata(config_dict, channel)
        self._apply_params_config(
            config_dict,
            self._normalize_3d_params_config(channel.params_config),
        )
        return ModelConfig(config_dict)

    # 后端 3D paramsConfigJson 的模式面数键(除 faceLimitMin/Max 外)。
    _FACE_LIMIT_MODE_KEYS = (
        "faceLimitMaxQuad",
        "faceLimitMaxDetailed",
        "faceLimitMinSmartLowPoly",
        "faceLimitMaxSmartLowPoly",
        "faceLimitMaxSmartLowPolyQuad",
    )

    def _normalize_3d_params_config(self, params_config: dict[str, Any]) -> dict[str, Any]:
        """翻译后端 3D paramsConfigJson 的小驼峰键为本地参数定义。

        - faceLimitMin/faceLimitMax 归并为 face_limit 的 min/max;
        - faceLimitMax{Quad,Detailed,...} 归并为 face_limit.dynamic_bounds
          有序规则, UI 面数滑条、请求构建器与生成服务校验按当前
          quad/smart_low_poly/geometry_quality 取值解析同一份边界;
        - 其余键(如 geometryQuality/textureAlignment)转 snake_case 后
          与本地 yaml 参数按名合并。
        """
        normalized: dict[str, Any] = {}
        face_limit: dict[str, Any] = {}
        mode_values: dict[str, int] = {}
        for key, value in (params_config or {}).items():
            if key in ("faceLimitMin", "faceLimitMax"):
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    face_limit["min" if key == "faceLimitMin" else "max"] = int(value)
                continue
            if key in self._FACE_LIMIT_MODE_KEYS:
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    mode_values[key] = int(value)
                continue
            normalized[self._snake_case_param_name(key)] = value
        dynamic_bounds = self._face_limit_dynamic_bounds(mode_values)
        if dynamic_bounds:
            face_limit["dynamic_bounds"] = dynamic_bounds
        if face_limit:
            normalized["face_limit"] = face_limit
        return normalized

    @staticmethod
    def _face_limit_dynamic_bounds(mode_values: dict[str, int]) -> list[dict[str, Any]]:
        """把模式面数键编译为有序 dynamic_bounds 规则(专用规则优先)。"""
        smart_min = mode_values.get("faceLimitMinSmartLowPoly")
        smart_max = mode_values.get("faceLimitMaxSmartLowPoly")
        smart_quad_max = mode_values.get("faceLimitMaxSmartLowPolyQuad")
        quad_max = mode_values.get("faceLimitMaxQuad")
        detailed_max = mode_values.get("faceLimitMaxDetailed")

        rules: list[dict[str, Any]] = []
        if smart_min is not None or smart_quad_max is not None:
            rule: dict[str, Any] = {"when": {"smart_low_poly": True, "quad": True}}
            if smart_min is not None:
                rule["min"] = smart_min
            if smart_quad_max is not None:
                rule["max"] = smart_quad_max
            rules.append(rule)
        if smart_min is not None or smart_max is not None:
            rule = {"when": {"smart_low_poly": True}}
            if smart_min is not None:
                rule["min"] = smart_min
            if smart_max is not None:
                rule["max"] = smart_max
            rules.append(rule)
        if quad_max is not None:
            rules.append({"when": {"quad": True}, "max": quad_max})
        if detailed_max is not None:
            rules.append(
                {"when": {"geometry_quality": "detailed"}, "max": detailed_max}
            )
        return rules

    @staticmethod
    def _snake_case_param_name(name: str) -> str:
        return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", str(name)).lower()

    def sync_video_models_from_backend(self, video_models: list[BackendImageModel]) -> dict[str, Any]:
        """同步 v1/model/list 返回的 videoModel，只注册本地 yaml 中有对应条目的模型。"""
        pricing: dict[str, Any] = {}
        submit_ids: dict[str, str] = {}
        id_map: dict[str, str] = {}

        local_video_models = [
            model.model_name
            for model in self.models.values()
            if model.category == "VIDEO_GENERATION"
        ]
        backend_names: set[str] = set()

        for m in video_models:
            if not m.channels:
                continue

            base_config = self._find_local_base("VIDEO_GENERATION", m.display_name, m.model_key)
            if base_config is None:
                logger.info(f"Skip backend video model without local config: '{m.display_name}'")
                continue
            channel = self._resolve_default_channel(m, self._selected_channel.get(m.display_name), base_config)
            backend_names.add(m.display_name)
            config = self._build_video_model_config_from_backend(
                m.display_name,
                channel,
                base_config=base_config,
                catalog_key=m.model_key,
            )
            self.add_model(config)
            pricing[m.display_name] = deepcopy(channel.price_config)
            if channel.submit_id:
                submit_ids[m.display_name] = channel.submit_id
            for c in m.channels:
                if c.submit_id:
                    id_map[c.submit_id] = m.display_name

        for model_name in set(local_video_models) - backend_names:
            self.remove_model(model_name)

        if id_map:
            self.update_id_to_name(id_map)
        return {
            "pricing": pricing,
            "submit_ids": submit_ids,
            "id_map": id_map,
        }

    def _build_video_model_config_from_backend(
        self,
        model_name: str,
        channel: BackendModelChannel,
        *,
        base_config: ModelConfig | None = None,
        catalog_key: str = "",
    ) -> ModelConfig:
        base_config = base_config or self.models.get(model_name)
        if not base_config:
            raise ValueError(f"No video model config available for '{model_name}'")

        template = self._template_of(base_config) or base_config
        frame_definition = template.get_parameter("start_end_frames") or {}
        config_dict = self._model_config_to_dict(base_config)
        config_dict["catalogKey"] = catalog_key or base_config.catalog_key
        config_dict["modelId"] = channel.submit_id
        config_dict["modelName"] = model_name
        config_dict["provider"] = channel.channel or base_config.provider
        config_dict["channel"] = channel.channel
        config_dict["category"] = "VIDEO_GENERATION"
        config_dict["pricing"] = self._video_pricing_config(template, channel)
        self._apply_channel_metadata(config_dict, channel)
        self._apply_params_config(
            config_dict,
            self._normalize_video_params_config(
                channel.params_config,
                config_dict.get("parameters") or [],
                frame_limit=frame_definition.get("limit"),
            ),
        )
        return ModelConfig(config_dict)

    def _video_pricing_config(self, template: ModelConfig, channel: BackendModelChannel) -> dict[str, Any]:
        """yaml 模板的 pricing 叠加目录下发的免费参考图张数(freeRefImages), 供定价器读取。

        每次都从模板重建, 目录不再下发时不沿用上一次同步的值。
        """
        pricing = deepcopy(template.pricing)
        free_images = self._as_int_bound(channel.params_config.get("freeRefImages"))
        if free_images is not None and free_images >= 0:
            pricing["free_reference_images"] = free_images
        return pricing

    # 后端视频 paramsConfigJson 的参考素材数量键 → multi_source_media.type_limits 的类型键。
    _VIDEO_REF_LIMIT_KEYS = {
        "maxRefImages": "image",
        "maxRefVideos": "video",
        "maxRefAudios": "audio",
    }
    # 后端视频 paramsConfigJson 的 sefMode 取值 → reference_strategy 的选项。
    _VIDEO_SEF_MODE_STRATEGIES = {False: "MultiSource", True: "StartEndFrame"}
    # 后端视频 paramsConfigJson 里不对应表单参数的键: 素材时长窗口与纯音频开关由模型校验器检查,
    # 免费参考图张数属于计费口径(见 _video_pricing_config)。
    _VIDEO_NON_PARAMETER_KEYS = frozenset({"refVideoLimits", "refAudioLimits", "allowAudioOnly", "freeRefImages"})

    def _normalize_video_params_config(
        self,
        params_config: dict[str, object],
        parameters: list[dict],
        *,
        frame_limit: int | None = None,
    ) -> dict[str, object]:
        """翻译后端视频 paramsConfigJson 的标量边界键为本地参数定义。

        - durationMin/durationMax 归并为 duration 的 min/max;
        - maxRefImages/maxRefVideos/maxRefAudios 归并为 multi_source_media 的
          type_limits, 与本地 yaml 已有 type_limits 合并, 只覆盖后端下发的类型;
        - sefMode 列出允许的首尾帧开关取值, 归并为 reference_strategy 的选项;
        - maxRefImageTotalBytes 是所有参考图的字节总和上限, 归并为 multi_source_media 的
          total_size_limit_bytes, 无法识别时保留本地 yaml 的值;
        - maxStartEndFrameDuration 是首帧与尾帧同时使用时的输出时长上限, 归并为 start_end_frames 的
          both_frames_max_duration, 无法识别时保留本地 yaml 的值;
        - _VIDEO_NON_PARAMETER_KEYS 里的键不对应表单参数, 不生成控件;
        - 其余键(如 resolution/aspectRatio 列表)转 snake_case 后交给
          _apply_params_config, 与本地同名参数合并(与图片/3D 路径一致)。
        后端说明这些键仅供插件表单校验, 服务端按 snapshot 校验, 因此这里只影响 UI 与提交前校验。
        """
        normalized: dict[str, object] = {}
        duration: dict[str, int] = {}
        ref_limits: dict[str, int] = {}
        strategies: list[str] = []
        image_budget: int | None = None
        both_frames_duration: int | None = None
        for key, value in (params_config or {}).items():
            bound = self._as_int_bound(value)
            if key in ("durationMin", "durationMax"):
                if bound is not None:
                    duration["min" if key == "durationMin" else "max"] = bound
                continue
            media_type = self._VIDEO_REF_LIMIT_KEYS.get(key)
            if media_type is not None:
                if bound is not None:
                    ref_limits[media_type] = bound
                continue
            if key in self._VIDEO_NON_PARAMETER_KEYS:
                continue
            if key == "sefMode":
                if isinstance(value, (list, tuple)):
                    strategies = self._reference_strategies(value)
                continue
            if key == "maxRefImageTotalBytes":
                image_budget = self._as_byte_budget(value)
                continue
            if key == "maxStartEndFrameDuration":
                both_frames_duration = bound if bound is not None and bound > 0 else None
                continue
            normalized[self._snake_case_param_name(key)] = value
        if duration:
            normalized["duration"] = duration
        if strategies and any(param.get("name") == "reference_strategy" for param in parameters):
            normalized["reference_strategy"] = strategies
        if ref_limits and any(param.get("name") == "multi_source_media" for param in parameters):
            type_limits = dict(self._existing_type_limits(parameters, "multi_source_media"))
            media = normalized.get("multi_source_media")
            media = dict(media) if isinstance(media, dict) else {}
            declared_limits = media.get("type_limits")
            if isinstance(declared_limits, dict):
                type_limits.update(declared_limits)
            type_limits.update(ref_limits)
            media["type_limits"] = type_limits
            normalized["multi_source_media"] = media
        if image_budget is not None and any(param.get("name") == "multi_source_media" for param in parameters):
            media = normalized.get("multi_source_media")
            media = dict(media) if isinstance(media, dict) else {}
            media["total_size_limit_bytes"] = image_budget
            normalized["multi_source_media"] = media
        if "image" in ref_limits:
            for parameter in parameters:
                if parameter.get("name") == "start_end_frames":
                    # Use the template cap so a refreshed catalog can raise a previously reduced limit.
                    cap = frame_limit if frame_limit is not None else parameter["limit"]
                    limit = min(cap, ref_limits["image"])
                    normalized["start_end_frames"] = {"limit": limit, "type_limits": {"image": limit}}
        if both_frames_duration is not None and any(param.get("name") == "start_end_frames" for param in parameters):
            frames = normalized.get("start_end_frames")
            frames = dict(frames) if isinstance(frames, dict) else {}
            frames["both_frames_max_duration"] = both_frames_duration
            normalized["start_end_frames"] = frames
        return normalized

    def _reference_strategies(self, sef_modes: list | tuple) -> list[str]:
        """目录 sefMode 的布尔取值逐个对应 reference_strategy 的选项, 其它取值忽略。"""
        return [self._VIDEO_SEF_MODE_STRATEGIES[mode] for mode in sef_modes if isinstance(mode, bool)]

    @staticmethod
    def _as_int_bound(value: object) -> Optional[int]:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return int(value)

    @classmethod
    def _as_byte_budget(cls, value: int | float | str | bool | list | dict | None) -> Optional[int]:
        """目录下发的字节预算: 视频目录给的是数字字符串, 图片目录给的是数字; 非正数或无法识别时为 None。"""
        if isinstance(value, str) and value.strip().isdecimal():
            value = int(value.strip())
        budget = cls._as_int_bound(value)
        return budget if budget is not None and budget > 0 else None

    @staticmethod
    def _existing_type_limits(parameters: list[dict], param_name: str) -> dict[str, int]:
        for param_def in parameters:
            if isinstance(param_def, dict) and param_def.get("name") == param_name:
                type_limits = param_def.get("type_limits")
                return dict(type_limits) if isinstance(type_limits, dict) else {}
        return {}

    # ── 渠道(供应商)选择 ────────────────────────────────────────────

    def get_image_channels(self, model_name: str) -> list[BackendModelChannel]:
        """返回模型的全部渠道(供应商)条目。"""
        return list(self._image_channels.get(model_name, []))

    def get_channel(self, model_name: str, channel_name: str) -> Optional[BackendModelChannel]:
        for channel in self._image_channels.get(model_name, []):
            if channel.channel == channel_name:
                return channel
        return None

    def get_selected_channel(self, model_name: str) -> str:
        return self._selected_channel.get(model_name, "")

    def get_channel_model(self, model_name: str, channel_name: str) -> ModelConfig:
        """Resolve channel-specific parameters without changing the active model or price table."""
        channel = self.get_channel(model_name, channel_name)
        if channel is None:
            raise ValueError(f"Model channel unavailable: {model_name} / {channel_name}")
        config = self._build_image_model_config_from_backend(model_name, channel)
        if reason := config.route_unavailable_reason():
            raise ValueError(reason)
        return config

    def select_channel(self, model_name: str, channel_name: str) -> bool:
        """切换模型当前渠道，并同步提交 ID / 价格 / 参数选项。

        路由不可用的渠道(没有 Tripo 映射的官渠道)不可选, 返回 False 并保持当前渠道。
        """
        channel = self.get_channel(model_name, channel_name)
        if channel is None:
            return False
        if self._selected_channel.get(model_name) == channel_name:
            return True
        config = self._build_image_model_config_from_backend(model_name, channel)
        if config.route_unavailable_reason():
            return False

        self._selected_channel[model_name] = channel_name
        self.add_model(config)
        self._submit_id_table[model_name] = channel.submit_id

        try:
            from ..core.pricing import PricingService

            PricingService.get_instance().set_model_pricing(model_name, channel.price_config)
        except Exception as e:  # noqa: BLE001 - 定价更新失败不应阻断渠道切换
            logger.warning(f"Failed to update pricing for channel switch: {e}")
        return True

    def route_unavailable_reason(self, model_name: str, channel_name: str) -> str:
        """渠道当前不能提交的原因 msgid(见 ``ModelConfig.route_unavailable_reason``); 可用或渠道不存在时为空串。"""
        channel = self.get_channel(model_name, channel_name)
        base_config = self.models.get(model_name)
        if channel is None or base_config is None:
            return ""
        return self._channel_route_unavailable_reason(base_config, channel)

    def _channel_route_unavailable_reason(
        self,
        base_config: ModelConfig,
        channel: BackendModelChannel,
    ) -> str:
        """按 ``channel`` 叠加到 ``base_config`` 上得到的路由结论, 不注册配置。"""
        config_dict = self._model_config_to_dict(base_config)
        config_dict["channel"] = channel.channel
        self._apply_channel_metadata(config_dict, channel)
        return ModelConfig(config_dict).route_unavailable_reason()

    def _resolve_default_channel(
        self,
        model: BackendImageModel,
        previous_channel: Optional[str],
        base_config: ModelConfig,
    ) -> BackendModelChannel:
        """优先沿用先前选择的渠道，否则取默认 / 首个渠道; 路由不可用的渠道不作默认。"""
        routable = tuple(
            channel
            for channel in model.channels
            if not self._channel_route_unavailable_reason(base_config, channel)
        )
        return self._resolve_backend_channel(routable or model.channels, previous_channel)

    def _plugin_official_channel(self, config: ModelConfig) -> Optional[BackendModelChannel]:
        """yaml 声明了 Tripo 映射时插件自带的官渠道条目(价格 / 参数取自 ``official_channel``), 否则为 None。"""
        tripo_model = config.official_tripo_model
        # Native Tripo image tasks (multiview) have no wire-level model field.
        if not tripo_model and config.endpoint.get("auth") == TRIPO_AUTH_BACKEND:
            tripo_model = config.catalog_key
        if not tripo_model:
            return None
        return BackendModelChannel.from_dict(
            OFFICIAL_CHANNEL_KEY,
            {**config.official_channel, "id": f"{_PLUGIN_OFFICIAL_ID_PREFIX}{tripo_model}"},
        )

    def _with_plugin_official_channel(
        self,
        model: BackendImageModel,
        base_config: ModelConfig,
    ) -> BackendImageModel:
        """目录没下发官渠道时把插件的官渠道补在目录渠道之后; 目录下发的官渠道优先。"""
        if any(channel.channel in OFFICIAL_CHANNEL_KEYS for channel in model.channels):
            return model
        official = self._plugin_official_channel(base_config)
        if official is None:
            return model
        return replace(model, channels=(*model.channels, official))

    def _official_only_image_models(
        self,
        listed_templates: set[Optional[ModelConfig]],
    ) -> list[tuple[BackendImageModel, ModelConfig]]:
        """目录没列出、但 yaml 声明了 Tripo 映射的图像模板, 只带官渠道上架。"""
        entries: list[tuple[BackendImageModel, ModelConfig]] = []
        for template in self._template_models:
            if template.category != "IMAGE_GENERATION" or template in listed_templates:
                continue
            official = self._plugin_official_channel(template)
            if official is None:
                continue
            model = BackendImageModel(
                display_name=template.model_name,
                channels=(official,),
                model_key=template.catalog_key,
            )
            entries.append((model, template))
        return entries

    def _build_image_model_config_from_backend(
        self,
        model_name: str,
        channel: BackendModelChannel,
        *,
        base_config: ModelConfig | None = None,
        catalog_key: str = "",
    ) -> ModelConfig:
        base_config = base_config or self.models.get(model_name)
        if not base_config:
            raise ValueError(f"No image model config available for '{model_name}'")

        # 已注册配置带着上一个渠道的参数(如参考图上限), 当底版会漏进新渠道; 有 yaml 模板时从模板叠加
        template = self._template_of(base_config) or base_config
        config_dict = self._model_config_to_dict(template)
        config_dict["catalogKey"] = catalog_key or base_config.catalog_key
        config_dict["modelId"] = channel.submit_id
        config_dict["modelName"] = model_name
        config_dict["provider"] = channel.channel or base_config.provider
        config_dict["channel"] = channel.channel
        config_dict["category"] = "IMAGE_GENERATION"
        native_tripo = base_config.endpoint.get("auth") == TRIPO_AUTH_BACKEND
        if not native_tripo:
            config_dict["request_builder"] = "V2ImageBuilder"
            config_dict["response_parser"] = "V2ImageParser"
        self._apply_channel_metadata(config_dict, channel)

        # DCC 图像渠道使用 V2; 原生 Tripo 任务保留独立 builder/parser。
        endpoint = config_dict.get("endpoint") or {}
        if not native_tripo:
            endpoint["request_builder"] = "V2ImageBuilder"
            endpoint["response_parser"] = "V2ImageParser"
        config_dict["endpoint"] = endpoint

        params_config = self._normalize_image_params_config(channel.params_config)
        for name in ("output_format", "background"):
            advertised = params_config.pop(name, None)
            definition = template.get_parameter(name)
            if definition is None:
                continue
            # 只展示当前渠道和插件均支持的选项。
            options = []
            if isinstance(advertised, (list, tuple)):
                options = [value for value in advertised if value in definition["options"]]
            if options:
                params_config[name] = options
            else:
                config_dict["parameters"] = [
                    param for param in config_dict["parameters"] if param["name"] != name
                ]
        self._apply_params_config(config_dict, params_config)
        return ModelConfig(config_dict)

    _IMAGE_REF_LIMIT_KEYS = {
        "maxRefImages": "limit",
        "maxRefImageTotalBytes": "total_size_limit_bytes",
    }

    def _normalize_image_params_config(self, params_config: dict[str, object]) -> dict[str, object]:
        """Merge catalog reference limits and convert names to local parameter keys."""
        normalized: dict[str, object] = {}
        ref_limits: dict[str, int] = {}
        for key, value in (params_config or {}).items():
            limit_key = self._IMAGE_REF_LIMIT_KEYS.get(key)
            if limit_key is not None:
                bound = self._as_int_bound(value)
                if bound is not None and bound >= (0 if limit_key == "limit" else 1):
                    ref_limits[limit_key] = bound
                continue
            normalized[self._snake_case_param_name(key)] = value
        if ref_limits:
            reference_config = normalized.get("reference_images")
            reference_config = dict(reference_config) if isinstance(reference_config, dict) else {}
            reference_config.update(ref_limits)
            normalized["reference_images"] = reference_config
        return normalized

    def _template_for_category(self, category: str) -> Optional[ModelConfig]:
        for model in self._template_models:
            if model.category == category:
                return model
        return None

    def _find_local_base(self, category: str, *names: str) -> Optional[ModelConfig]:
        """按 modelName/modelId/catalog_key 在本地已注册模型与 yaml 抽象模板中查找匹配项。

        服务端模型只有在这里能找到对应本地条目时才会被注册；找不到返回 None，调用方应跳过。
        已注册模型优先(保留上次同步/切换渠道后的状态)，其次才是 yaml 模板。
        """
        for name in names:
            if not name:
                continue
            for model in self.models.values():
                if model.category != category:
                    continue
                if name in (model.model_name, model.model_id, model.catalog_key):
                    return model
            template = self._find_template(category, name)
            if template is not None:
                return template
        return None

    def _find_template(self, category: str, name: str) -> Optional[ModelConfig]:
        """按名称(modelName/modelId/catalog_key)匹配类别内的抽象模板。"""
        if not name:
            return None
        for model in self._template_models:
            if model.category != category:
                continue
            if name in (model.model_name, model.model_id, model.catalog_key):
                return model
        return None

    def _order_image_models_by_template(self) -> None:
        """图像模型按 yaml 模板顺序排列。

        目录的 imageModel 是 JSON 对象, 键序由后端映射决定而非运营排序; 列表顺序以 yaml 为准,
        yaml 未声明的模型保持同步顺序排在最后。
        """
        rank = {id(template): index for index, template in enumerate(self._template_models)}
        image_names = [name for name, model in self.models.items() if model.category == "IMAGE_GENERATION"]

        def template_rank(name: str) -> int:
            return rank.get(id(self._template_of(self.models[name])), len(rank))

        for name in sorted(image_names, key=template_rank):
            self.models[name] = self.models.pop(name)

    def _template_of(self, config: ModelConfig) -> Optional[ModelConfig]:
        """配置对应的 yaml 抽象模板(按 modelName / catalog_key 匹配), 没有时为 None。"""
        for name in (config.model_name, config.catalog_key):
            template = self._find_template(config.category, name)
            if template is not None:
                return template
        return None

    def _model_config_to_dict(self, config: ModelConfig) -> dict:
        return {
            "modelId": config.model_id,
            "catalogKey": config.catalog_key,
            "modelName": config.model_name,
            "provider": config.provider,
            "channel": config.channel,
            "category": config.category,
            "endpoint": deepcopy(config.endpoint),
            "direct_endpoint": deepcopy(config.direct_endpoint),
            "official_channel": deepcopy(config.official_channel),
            "parameters": deepcopy(config.parameters),
            "request_builder": config.request_builder,
            "response_parser": config.response_parser,
            "pricing": deepcopy(config.pricing),
            "isServiceDefault": config.is_service_default,
            "actions": deepcopy(config.actions),
            "default_action": config.default_action,
            "image_text_only": config.image_text_only,
            "input_processors": deepcopy(config.input_processors),
            "validators": deepcopy(config.validators),
        }

    def _apply_channel_metadata(
        self,
        config_dict: dict,
        channel: BackendModelChannel,
    ) -> None:
        metadata = channel.metadata
        aliases = {
            "requestBuilder": "request_builder",
            "request_builder": "request_builder",
            "responseParser": "response_parser",
            "response_parser": "response_parser",
            "defaultAction": "default_action",
            "default_action": "default_action",
            "actions": "actions",
            # 后端可按渠道下发端点覆盖(如 Tripo 3D 的 model 版本号合并进 endpoint)
            "endpoint": "endpoint",
            # 官渠道的 Tripo 映射也可由目录下发
            "directEndpoint": "direct_endpoint",
            "direct_endpoint": "direct_endpoint",
        }
        for source, target in aliases.items():
            if source in metadata:
                value = deepcopy(metadata[source])
                if (
                    target in ("endpoint", "direct_endpoint")
                    and isinstance(value, dict)
                    and isinstance(config_dict.get(target), dict)
                ):
                    endpoint = deepcopy(config_dict[target])
                    endpoint.update(value)
                    config_dict[target] = endpoint
                else:
                    config_dict[target] = value
        config_dict["isServiceDefault"] = channel.is_default

    @staticmethod
    def _resolve_backend_channel(
        channels: tuple[BackendModelChannel, ...],
        previous_channel: str | None,
    ) -> BackendModelChannel:
        if previous_channel:
            for channel in channels:
                if channel.channel == previous_channel:
                    return channel
        for channel in channels:
            if channel.is_default:
                return channel
        return channels[0]

    def _apply_params_config(self, config_dict: dict, params_config: dict) -> None:
        parameters = config_dict.get("parameters") or []
        for param_name, remote_config in params_config.items():
            if remote_config in (None, [], {}):
                continue
            if not isinstance(remote_config, (dict, list, tuple)):
                # 标量键(如面数上限)是参数边界而非参数本身,
                # 不能凭空生成空选项的 ENUM 控件。
                logger.info(f"Skip scalar params config entry: {param_name}={remote_config}")
                continue
            param_def = self._get_or_create_param(parameters, param_name)
            if isinstance(remote_config, dict):
                for key in (
                    "type",
                    "default",
                    "min",
                    "max",
                    "limit",
                    "total_size_limit_bytes",
                    "both_frames_max_duration",
                    "accept",
                    "type_limits",
                    "text_only",
                    "dynamic_bounds",
                    "dynamic_options",
                    "display_name",
                ):
                    if key in remote_config:
                        value = remote_config[key]
                        if value is None:
                            continue
                        if key == "display_name" and (
                            not isinstance(value, str) or not value.strip()
                        ):
                            continue
                        param_def[key] = deepcopy(value)
                options = remote_config.get("options")
            else:
                options = remote_config
            if not isinstance(options, (list, tuple)):
                continue
            param_def["options"] = [
                self._normalize_param_option(param_name, option)
                for option in options
            ]
            if param_def["options"]:
                default = param_def.get("default")
                if default not in param_def["options"]:
                    param_def["default"] = param_def["options"][0]
            else:
                param_def.setdefault("default", "")
        config_dict["parameters"] = parameters

    def _get_or_create_param(self, parameters: list[dict], param_name: str) -> dict:
        for param_def in parameters:
            if param_def.get("name") == param_name:
                return param_def
        display_name = param_name.replace("_", " ").title()
        param_def = {
            "name": param_name,
            "display_name": display_name,
            "category": "Input",
            "type": "ENUM",
            "options": [],
            "ui_style": {
                "hide_title": False,
            },
        }
        parameters.append(param_def)
        return param_def

    def _normalize_param_option(self, param_name: str, option: Any) -> str:
        value = str(option)
        if param_name == "resolution" and value in ["05K", "512"]:
            return "0.5K"
        if param_name == "aspect_ratio" and value in ["auto", "Auto"]:
            return "auto"
        return value
