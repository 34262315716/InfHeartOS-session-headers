from __future__ import annotations

import uuid

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from .asset_list import SequentialAssetList
from .prompt_text import remove_atomic_token
from .source_locations import normalize_source_locations
from ..local_references.models import normalize_local_reference
from ...utils.render import RenderType


class ImageSource(str, Enum):
    """图片来源类型

    - FILE: 用户手动添加的本地文件(默认)
    - CAMERA_RENDER: Blender 相机渲染(提交时自动渲染)
    - FRAME: 对应帧的视口渲染(提交时自动渲染)
    """

    FILE = "file"
    CAMERA = "camera"
    FRAME = "frame"

    @property
    def is_render_source(self) -> bool:
        """是否为需要提交时渲染的渲染源"""
        return self in (ImageSource.CAMERA, ImageSource.FRAME)

    @property
    def display_name(self) -> str:
        _map = {
            ImageSource.FILE: "File",
            ImageSource.CAMERA: "Camera",
            ImageSource.FRAME: "Frame",
        }
        return _map.get(self, "File")


@dataclass
class ImageAsset:
    """参考图资产对象

    每张参考图拥有一个稳定的 ``seq`` 序号(1-indexed)，由 :class:`ImageAssetList`
    在添加时分配。该序号用于 prompt 中的 ``[图片N]`` 引用，拖拽/移动/替换操作
    不会改变它。

    ``source_type`` 字段标识图片来源：
    - ``ImageSource.FILE``: 用户手动添加的本地文件
    - ``ImageSource.CAMERA`` / ``FRAME``: 渲染源占位，
      提交时由 ``RenderProcessor`` 在子线程中自动渲染并替换为真实路径
    ``render_type`` 字段标识渲染类型：
    - ``RenderType.NO``: 不渲染
    - ``RenderType.CAMERA_RENDER``: 相机渲染
    - ``RenderType.CAMERA_DEPTH``: 相机深度图
    - ``RenderType.FAST_RENDER``: 快速渲染
    - ``RenderType.WHITE_MODEL``: 白模渲染
    """

    path: str
    seq: int = 0
    name: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    source_type: ImageSource = ImageSource.FILE
    render_type: RenderType = RenderType.CAMERA_RENDER
    frame: int = 0
    source_locations: list[dict] = field(default_factory=list)
    local_reference: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.name:
            if self.source_type.is_render_source:
                self.name = self.source_type.display_name
            else:
                self.name = Path(self.path).stem
        try:
            self.source_type = ImageSource(self.source_type)
        except ValueError:
            self.source_type = ImageSource.FILE
        try:
            self.render_type = RenderType(self.render_type)
        except ValueError:
            self.render_type = RenderType.NO

    # -- 兼容协议: str(asset) / Path(asset) 可直接用于 TexturePool 等旧接口 --

    def __str__(self) -> str:
        return self.path

    def __fspath__(self) -> str:
        return self.path

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ImageAsset):
            return self.path == other.path
        if isinstance(other, str):
            return self.path == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.path)

    # -- 序列化 --

    def to_dict(self) -> dict[str, str | int]:
        return {
            "path": self.path,
            "seq": self.seq,
            "name": self.name,
            "id": self.id,
            "source_type": self.source_type,
            "render_type": self.render_type,
            "frame": self.frame,
            "source_locations": normalize_source_locations(self.source_locations),
            "local_reference": normalize_local_reference(self.local_reference),
        }

    @classmethod
    def from_dict(cls, d: dict[str, str | int]) -> ImageAsset:
        source_str = d.get("source_type", ImageSource.FILE)
        render_type = d.get("render_type", RenderType.NO)
        try:
            source_type = ImageSource(source_str)
        except ValueError:
            source_type = ImageSource.FILE
        try:
            render_type = RenderType(render_type)
        except ValueError:
            render_type = RenderType.NO
        return cls(
            path=str(d["path"]),
            seq=int(d.get("seq", 0)),
            name=str(d.get("name", "")),
            id=str(d.get("id", uuid.uuid4().hex[:8])),
            source_type=source_type,
            render_type=render_type,
            frame=int(d.get("frame", 0)),
            source_locations=normalize_source_locations(d.get("source_locations")),
            local_reference=normalize_local_reference(d.get("local_reference")),
        )


class ImageAssetList(SequentialAssetList[ImageAsset]):
    """参考图列表容器

    内部维护显示顺序(``_items``)和 seq 自增计数器(``_next_seq``)。
    提供 list 协议兼容(``__iter__`` / ``__len__`` / ``__getitem__`` / ``append`` / ``pop``)
    使上层遍历代码无需改动。
    """

    def add(self, path: str, name: str = "", source: ImageSource = ImageSource.FILE) -> ImageAsset:
        """添加图片，自动分配 seq"""
        seq = self._alloc_seq()
        asset = ImageAsset(path=path, seq=seq, name=name, source_type=source)
        self._items.append(asset)
        return asset

    def add_render_source(self, source: ImageSource) -> ImageAsset:
        """添加一个渲染源占位 Asset(path 为空，提交时由 RenderProcessor 渲染填充)"""
        # Frame 类型默认使用快速渲染(视口渲染)，Camera 类型默认使用相机渲染
        default_render_type = RenderType.FAST_RENDER
        seq = self._alloc_seq()
        asset = ImageAsset(
            path="",
            seq=seq,
            name=source.display_name,
            source_type=source,
            render_type=default_render_type,
        )
        self._items.append(asset)
        return asset

    def replace(self, index: int, path: str, name: str = "") -> ImageAsset:
        """替换指定位置图片，继承原 seq(不破坏 prompt 引用)"""
        old = self._items[index]
        new_asset = ImageAsset(path=path, seq=old.seq, name=name, id=old.id)
        self._items[index] = new_asset
        return new_asset

    @classmethod
    def from_dict_list(cls, data: list[dict[str, str | int]]) -> ImageAssetList:
        """从序列化数据恢复"""
        lst = cls()
        for d in data:
            asset = ImageAsset.from_dict(d)
            lst._items.append(asset)
        lst._restore_next_seq()
        return lst

    def append(self, item: object):
        """兼容旧代码的 append — 传入 str 时自动包装并分配 seq"""
        if isinstance(item, str):
            _ = self.add(item)
        elif isinstance(item, ImageAsset):
            self._append_asset(item)
        else:
            raise TypeError(f"Expected str or ImageAsset, got {type(item)}")


# ---------------------------------------------------------------------------
# 图片引用标记工具函数
# ---------------------------------------------------------------------------

# 所有已知的引用标签别名，用于解析/删除时兼容多语言
IMAGE_REF_ALIASES: list[str] = ["图片", "Picture"]

# 当前默认标签(显示 & 插入用)
IMAGE_REF_LABEL: str = IMAGE_REF_ALIASES[0]


def build_image_ref(seq: int, label: str = IMAGE_REF_LABEL) -> str:
    """根据 seq 生成图片引用标记，如 ``[图片3]`` / ``[Picture3]``"""
    return f"[{label}{seq}]"


def remove_image_ref(
    prompt: str,
    seq: int,
    labels: list[str] | None = None,
) -> str:
    """从 prompt 中删除指定 seq 的原子图片引用标记，并清理多余空白"""
    if labels is None:
        labels = IMAGE_REF_ALIASES
    for label in labels:
        token = f"[#{label}{seq}#]"
        prompt = remove_atomic_token(prompt, token)
    return prompt
