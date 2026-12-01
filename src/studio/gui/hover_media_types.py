from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HoverMedia:
    """一次悬停预览所需的数据。"""

    path: str
    kind: str = "image"  # image / video / file
    title: str = ""
    note: str = ""
    details: str = ""
    preview_path: str = ""
    key: str = ""
