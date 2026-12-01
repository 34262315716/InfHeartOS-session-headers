"""后端 v1/model/list 数据条目(DTO)"""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class BackendModelChannel:
    """后端 v1/model/list 中单个模型的一个渠道(供应商)条目。

    新版 imageModel 结构为 ``{modelName: {channel: {id, priceConfigJson, paramsConfigJson}}}``,
    每个渠道拥有独立的提交 ID、价格表与参数选项。
    """

    channel: str
    submit_id: str
    price_config: dict[str, Any] = field(default_factory=dict)
    params_config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, channel: str, data: dict[str, Any]) -> Optional["BackendModelChannel"]:
        submit_id = str(data.get("id") or "")
        if not submit_id:
            return None
        return cls(
            channel=str(channel),
            submit_id=submit_id,
            price_config=deepcopy(data.get("priceConfigJson") or {}),
            params_config=deepcopy(data.get("paramsConfigJson") or {}),
            metadata={
                key: deepcopy(value)
                for key, value in data.items()
                if key not in {"id", "priceConfigJson", "paramsConfigJson"}
            },
        )

    @property
    def display_name(self) -> str:
        for key in ("displayName", "modelName", "name"):
            value = self.metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    @property
    def is_default(self) -> bool:
        return bool(
            self.metadata.get("isDefault", self.metadata.get("is_default", False))
        )


@dataclass(frozen=True)
class BackendImageModel:
    """后端 v1/model/list 的 imageModel 条目(含多渠道)。"""

    display_name: str
    channels: tuple[BackendModelChannel, ...] = ()
    model_key: str = ""

    @classmethod
    def parse_image_models(cls, image_model_data: dict[str, Any]) -> list["BackendImageModel"]:
        """解析新版 imageModel 结构(modelName -> channel -> config)。"""
        models: list[BackendImageModel] = []
        if not isinstance(image_model_data, dict):
            return models
        for model_name, channel_map in image_model_data.items():
            if not isinstance(channel_map, dict):
                continue
            channels: list[BackendModelChannel] = []
            if "id" in channel_map:
                channel = BackendModelChannel.from_dict(
                    str(channel_map.get("channel") or channel_map.get("provider") or "default"),
                    channel_map,
                )
                if channel:
                    channels.append(channel)
            else:
                for channel_name, channel_cfg in channel_map.items():
                    if not isinstance(channel_cfg, dict):
                        continue
                    channel = BackendModelChannel.from_dict(channel_name, channel_cfg)
                    if channel:
                        channels.append(channel)
            if channels:
                model_key = str(
                    next(
                        (
                            channel.metadata.get(key)
                            for channel in channels
                            for key in ("catalogKey", "modelKey", "modelId")
                            if channel.metadata.get(key)
                        ),
                        model_name,
                    )
                )
                models.append(
                    cls(
                        display_name=str(model_name),
                        channels=tuple(channels),
                        model_key=model_key,
                    )
                )
        return models


@dataclass(frozen=True)
class Backend3DModel:
    """后端 v1/model/list 的 3dModel 条目(含多渠道)。

    新版结构为 ``{modelId: {channel: {id, priceConfigJson}}}``，与 imageModel 相同。
    外层 key 是服务目录中的稳定模型键。
    """

    model_key: str
    channels: tuple[BackendModelChannel, ...] = ()

    @property
    def display_name(self) -> str:
        for channel in self.channels:
            if channel.display_name:
                return channel.display_name
        return self.model_key

    @classmethod
    def parse_3d_models(cls, model_data: Any) -> list["Backend3DModel"]:
        if isinstance(model_data, dict):
            return cls._parse_dict(model_data)
        if isinstance(model_data, list):
            return cls._parse_legacy_list(model_data)
        return []

    @classmethod
    def _parse_dict(cls, model_data: dict[str, Any]) -> list["Backend3DModel"]:
        models: list[Backend3DModel] = []
        for model_key, channel_map in model_data.items():
            if not isinstance(channel_map, dict):
                continue
            channels: list[BackendModelChannel] = []
            if "id" in channel_map:
                channel = BackendModelChannel.from_dict(
                    str(channel_map.get("channel") or channel_map.get("provider") or "default"),
                    channel_map,
                )
                if channel:
                    channels.append(channel)
            else:
                for channel_name, channel_cfg in channel_map.items():
                    if not isinstance(channel_cfg, dict):
                        continue
                    channel = BackendModelChannel.from_dict(channel_name, channel_cfg)
                    if channel:
                        channels.append(channel)
            if channels:
                models.append(cls(model_key=str(model_key), channels=tuple(channels)))
        return models

    @classmethod
    def _parse_legacy_list(cls, items: list[Any]) -> list["Backend3DModel"]:
        """兼容旧版 list 结构 [{id, priceConfigJson}, ...]。"""
        models: list[Backend3DModel] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            submit_id = str(item.get("id") or "")
            if not submit_id:
                continue
            channel = BackendModelChannel(
                channel="",
                submit_id=submit_id,
                price_config=deepcopy(item.get("priceConfigJson") or {}),
            )
            models.append(cls(model_key="", channels=(channel,)))
        return models
