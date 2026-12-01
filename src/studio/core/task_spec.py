from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from .asset_params import asset_list_from_dict_list
from .image_asset import ImageAssetList
from .media_asset import MediaAssetList
from .source_locations import normalize_source_locations

SCHEMA_VERSION = 3

# 提交管线注入的私有键, 永不进入 TaskSpec
PRIVATE_PARAM_KEYS = (
    "__render_source_info",
    "__render_source_info_by_param",
    "__approved_local_image_sha256",
    "__approved_local_asset_sha256",
    "__replace_original",
)

_ASSET_LIST_TAG = "__asset_list__"


def encode_param_value(value: Any) -> Any:
    """编码单个参数值为 JSON 安全形态。资产列表转为带类型标签的 dict。"""
    if isinstance(value, ImageAssetList):
        return {_ASSET_LIST_TAG: "IMAGE_LIST", "items": value.to_dict_list()}
    if isinstance(value, MediaAssetList):
        return {_ASSET_LIST_TAG: "MEDIA_LIST", "items": value.to_dict_list()}
    return copy.deepcopy(value)


def is_encoded_asset_list(value: Any) -> bool:
    return isinstance(value, dict) and _ASSET_LIST_TAG in value


def decode_param_value(value: Any) -> Any:
    """解码单个参数值。编码资产列表 → SequentialAssetList, 其余原样返回。"""
    if is_encoded_asset_list(value):
        return asset_list_from_dict_list(value[_ASSET_LIST_TAG], value.get("items") or [])
    return copy.deepcopy(value)


@dataclass
class TaskSpec:
    """一次生成任务的完整输入规格。

    - ``model_name``: 模型稳定标识(渠道无关), 再生成时据此重新解析提交 ID
    - ``model_id``: 提交当时实际使用的模型 ID(仅作记录)
    - ``channel``: 提交时的渠道快照; 旧记录未保存时为空
    - ``action``: 任务动作(``__action``), 决定输出类型
    - ``generation_type``: GenerationType 的值(IMAGE_GENERATION 等)
    - ``params``: UI 形态参数, 值经 :func:`encode_param_value` 编码
    """

    model_name: str = ""
    model_id: str = ""
    action: str = ""
    generation_type: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    asset_bindings: list[dict[str, Any]] = field(default_factory=list)
    source_locations: list[dict[str, Any]] = field(default_factory=list)
    channel: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_id": self.model_id,
            "channel": self.channel,
            "action": self.action,
            "generation_type": self.generation_type,
            "params": copy.deepcopy(self.params),
            "asset_bindings": copy.deepcopy(self.asset_bindings),
            "source_locations": normalize_source_locations(self.source_locations),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskSpec":
        return cls(
            model_name=str(data.get("model_name", "")),
            model_id=str(data.get("model_id", "")),
            channel=str(data.get("channel") or ""),
            action=str(data.get("action", "")),
            generation_type=str(data.get("generation_type", "")),
            params=copy.deepcopy(data.get("params") or {}),
            asset_bindings=copy.deepcopy(data.get("asset_bindings") or []),
            source_locations=normalize_source_locations(data.get("source_locations")),
        )

    def copy(self) -> "TaskSpec":
        return TaskSpec.from_dict(self.to_dict())

    def decoded_params(self) -> dict[str, Any]:
        return {key: decode_param_value(value) for key, value in self.params.items()}

    def get_prompt(self) -> str:
        prompt = self.params.get("prompt", "")
        return prompt if isinstance(prompt, str) else ""

    def is_valid(self) -> bool:
        return bool(self.model_name)
