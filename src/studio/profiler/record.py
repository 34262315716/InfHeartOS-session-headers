"""性能分析数据模型 — 独立于任何框架，可在任意 Python 项目中复用。"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field


@dataclass
class ProfileRecord:
    """单次计时区间记录。"""

    name: str
    module: str = ""
    start_time: float = 0.0  # perf_counter 时间戳
    end_time: float = 0.0  # perf_counter 时间戳
    duration_ms: float = 0.0  # 耗时(毫秒)
    depth: int = 0  # 嵌套深度
    children: list[ProfileRecord] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    def finish(self, end_time: float | None = None) -> None:
        """结束计时并计算 duration_ms。"""
        self.end_time = end_time if end_time is not None else time.perf_counter()
        self.duration_ms = (self.end_time - self.start_time) * 1000.0

    def to_dict(self) -> dict:
        """序列化为可 JSON 化的字典。"""
        return {
            "name": self.name,
            "module": self.module,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": round(self.duration_ms, 4),
            "depth": self.depth,
            "children": [c.to_dict() for c in self.children],
            "metadata": self.metadata,
        }


@dataclass
class ProfileSession:
    """一帧或一个逻辑单元的完整分析会话。"""

    name: str = ""
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    records: list[ProfileRecord] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)  # wall-clock
    total_duration_ms: float = 0.0
    frame_count: int = 0
    started_at: float = 0.0
    interval_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "session_id": self.session_id,
            "records": [r.to_dict() for r in self.records],
            "created_at": self.created_at,
            "total_duration_ms": round(self.total_duration_ms, 4),
            "frame_count": self.frame_count,
            "interval_ms": round(self.interval_ms, 4),
        }
