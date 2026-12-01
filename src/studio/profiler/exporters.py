"""导出器 — 将性能数据输出到 Logger / JSON / cProfile .prof 文件。"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core import Profiler
    from .record import ProfileRecord, ProfileSession


# ------------------------------------------------------------------
# Logger 导出器
# ------------------------------------------------------------------


class LoggerExporter:
    """将 ProfileSession 输出到 Python logging，格式兼容现有缩进式日志。"""

    def __init__(self, *, indent: str = "    ", precision: int = 4) -> None:
        self.indent = indent
        self.precision = precision

    def export(self, session: "ProfileSession", logger: logging.Logger) -> None:
        fmt = f".{self.precision}f"
        logger.info(f"Profile [{session.name}] Start" + "-" * 32)
        self._export_records(session.records, logger, fmt, depth=0)
        logger.info(f"{self.indent}total time: {session.total_duration_ms / 1000:{fmt}}s")
        logger.info(f"Profile [{session.name}] End" + "-" * 32)

    def _export_records(
        self,
        records: list["ProfileRecord"],
        logger: logging.Logger,
        fmt: str,
        depth: int,
    ) -> None:
        prefix = self.indent * (depth + 1)
        for rec in records:
            logger.info(f"{prefix}{rec.name} time: {rec.duration_ms / 1000:{fmt}}s")
            if rec.children:
                self._export_records(rec.children, logger, fmt, depth + 1)


# ------------------------------------------------------------------
# JSON 导出器
# ------------------------------------------------------------------


class JSONExporter:
    """将 ProfileSession 列表导出为 JSON 文件。"""

    def export(
        self,
        sessions: list["ProfileSession"],
        path: str | Path,
    ) -> None:
        data = {
            "exported_at": time.time(),
            "session_count": len(sessions),
            "sessions": [s.to_dict() for s in sessions],
            "summary": self._build_summary(sessions),
        }
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _build_summary(sessions: list["ProfileSession"]) -> dict:
        if not sessions:
            return {}
        durations = [s.total_duration_ms for s in sessions]
        return {
            "total_sessions": len(sessions),
            "avg_duration_ms": round(sum(durations) / len(durations), 4),
            "min_duration_ms": round(min(durations), 4),
            "max_duration_ms": round(max(durations), 4),
            "total_frames": sessions[-1].frame_count if sessions else 0,
        }


# ------------------------------------------------------------------
# cProfile 导出器
# ------------------------------------------------------------------


class CProfileExporter:
    """将 cProfile 数据导出为 .prof 文件(可用 snakeviz / pstats 打开)。"""

    def export(self, profiler: Profiler, path: str | Path) -> None:
        profiler.dump_cprofile(str(path))

    def export_text(
        self,
        profiler: Profiler,
        sort_by: str = "cumulative",
        limit: int = 30,
    ) -> str:
        return profiler.get_cprofile_text(sort_by=sort_by, limit=limit)
