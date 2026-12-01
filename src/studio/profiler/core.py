"""Profiler 核心引擎 — 单例、调用栈、session 管理、cProfile 集成。"""

from __future__ import annotations

import cProfile
import heapq
import pstats
import re
import time

from collections import deque
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from threading import Lock
from typing import ClassVar

from .record import ProfileRecord, ProfileSession
from ...logger import logger

_ADDON_NAME = Path(__file__).resolve().parents[3].name
_ADDON_NEEDLE = f"/{_ADDON_NAME}/".lower()
_SRC_PREFIX = "src/"
_BUILTIN_METHOD = re.compile(r"<built-in method (.+)>")
_TYPE_METHOD = re.compile(r"<method '(.+)' of '(.+)' objects>")

# pstats key: (filename, lineno, funcname)
StatKey = tuple[str, int, str]
# 函数全局统计: (ncalls, tottime_s, cumtime_s)
StatInfo = tuple[int, float, float]
# caller→callee 边: (callee key, 边 ncalls, 边 tottime_s, 边 cumtime_s)
CallEdge = tuple[StatKey, int, float, float]

COMPACT_TREE_HEADER = (
    "# call tree, hides cum<{threshold:.1f}ms — cols: <indent=depth> func | ncalls self_ms cum_ms"
    " — ':N(f)' = parent's file, '^' = subtree listed above"
)


def shorten_path(text: str) -> str:
    """压缩文件路径以节省字符。

    - 插件内文件: 转为相对插件根目录的路径, 再去掉 ``src/`` 前缀。
    - 第三方/标准库: 只保留最后两段路径。
    - 内置(``~``)、frozen 模块(``<...>``)等保持原样。

    cProfile 在 Windows 上给出反斜杠路径, 先统一为 ``/`` 再匹配。
    """
    if not text or text.startswith("<") or text.startswith("~"):
        return text
    text = text.replace("\\", "/")
    # 定位插件根目录段 (大小写不敏感, 兼容 macOS 的 Addons/addons 差异)
    idx = text.lower().find(_ADDON_NEEDLE)
    if idx != -1:
        relative = text[idx + len(_ADDON_NEEDLE) :]
        return relative[len(_SRC_PREFIX) :] if relative.startswith(_SRC_PREFIX) else relative
    parts = text.split("/")
    return "/".join(parts[-2:]) if len(parts) >= 2 else text


def _builtin_label(func_name: str) -> str:
    """``<built-in method builtins.getattr>`` → ``builtins.getattr``,
    ``<method 'get' of 'dict' objects>`` → ``dict.get``。"""
    match = _BUILTIN_METHOD.fullmatch(func_name)
    if match is not None:
        return match.group(1)
    match = _TYPE_METHOD.fullmatch(func_name)
    if match is not None:
        return f"{match.group(2)}.{match.group(1)}"
    return func_name


def compact_location(filename: str, lineno: int, func_name: str, parent_file: str = "") -> str:
    """单行函数定位: ``dir/file.py:N(func)``; 与父节点同文件时省略为 ``:N(func)``。"""
    if filename == "~":
        return f"~{_builtin_label(func_name)}"
    path = "" if filename == parent_file else shorten_path(filename)
    if func_name == "<module>":
        return f"{path}:{lineno}"
    return f"{path}:{lineno}({func_name})"


@dataclass
class CProfileNode:
    """cProfile 调用树节点。"""

    name: str
    full_key: str = ""
    ncalls: int = 0
    tottime_ms: float = 0.0
    cumtime_ms: float = 0.0
    children: list[CProfileNode] = field(default_factory=list)
    filename: str = ""
    lineno: int = 0
    func_name: str = ""

    @classmethod
    def from_stat(cls, key: StatKey, ncalls: int, tottime_s: float, cumtime_s: float) -> CProfileNode:
        filename, lineno, func_name = key
        return cls(
            name=func_name if func_name != "<module>" else f"{shorten_path(filename)}:{lineno}",
            full_key=f"{filename}:{lineno}({func_name})",
            ncalls=ncalls,
            tottime_ms=tottime_s * 1000.0,
            cumtime_ms=cumtime_s * 1000.0,
            filename=filename,
            lineno=lineno,
            func_name=func_name,
        )

    def sort_children(self, depth: int = 0, max_depth: int = 20) -> None:
        """递归按 cumtime 降序排序子节点。"""
        self.children.sort(key=lambda x: x.cumtime_ms, reverse=True)
        if depth < max_depth:
            for child in self.children:
                child.sort_children(depth + 1, max_depth)

    def to_compact(self, depth: int = 0, parent_file: str = "") -> str:
        """友好的单行格式: 相对路径 + 紧凑数值, 省字符。"""
        location = compact_location(self.filename, self.lineno, self.func_name, parent_file)
        return f"{' ' * depth}{location} | {self.ncalls} {self.tottime_ms:.1f} {self.cumtime_ms:.1f}"


def format_compact_tree(
    roots: list[CProfileNode],
    *,
    max_depth: int = 16,
    min_share: float = 0.003,
    min_cum_ms: float = 1.0,
) -> str:
    """多棵调用树的紧凑文本: 单空格缩进, 裁剪小子树, 同一函数的子树只展开一次。

    裁剪阈值取 ``min_cum_ms`` 与最热根 cumtime × ``min_share`` 的较大者, 热路径可深入
    展开而冷分支不占篇幅。子节点只取决于函数自身 (调用边是全局统计), 重复出现的
    函数子树完全相同, 后续出现只打一行并标 ``^``; 仅当首次展开被 max_depth 截断且
    这次位置更浅时才重新展开。
    """
    hottest = max((root.cumtime_ms for root in roots), default=0.0)
    threshold = max(min_cum_ms, hottest * min_share)
    lines = [COMPACT_TREE_HEADER.format(threshold=threshold)]
    # full_key → 被截断的首次展开深度; -1 表示已完整展开
    expanded_at: dict[str, int] = {}
    for root in roots:
        _append_compact_lines(lines, root, 0, "", expanded_at, max_depth, threshold)
    return "\n".join(lines)


def _append_compact_lines(
    lines: list[str],
    node: CProfileNode,
    depth: int,
    parent_file: str,
    expanded_at: dict[str, int],
    max_depth: int,
    min_cum_ms: float,
) -> bool:
    """追加 node 子树, 返回是否有可见子级被 max_depth 截掉。"""
    visible = [child for child in node.children if child.cumtime_ms >= min_cum_ms]
    line = node.to_compact(depth, parent_file)
    if not visible or depth >= max_depth:
        lines.append(line)
        return bool(visible)
    first_depth = expanded_at.get(node.full_key)
    if first_depth is not None and first_depth <= depth:
        lines.append(f"{line} ^")
        return first_depth >= 0
    expanded_at[node.full_key] = depth
    lines.append(line)
    truncated = False
    for child in visible:
        if _append_compact_lines(lines, child, depth + 1, node.filename, expanded_at, max_depth, min_cum_ms):
            truncated = True
    if not truncated:
        expanded_at[node.full_key] = -1
    return truncated


class Profiler:
    """通用性能分析器，支持手动打点 / 装饰器 / 上下文管理器，可并行启用 cProfile。"""

    _instance: ClassVar[Profiler | None] = None
    _lock: ClassVar[Lock] = Lock()

    # 调用树按路径展开时节点数随深度指数增长 (共享 helper 越多越严重), 采样结束在
    # draw 回调里同步构建, 必须有硬上限, 否则界面卡死。
    TREE_NODE_BUDGET: ClassVar[int] = 2000
    TREE_MAX_CHILDREN: ClassVar[int] = 32
    TREE_MAX_DEPTH: ClassVar[int] = 20

    # ------------------------------------------------------------------
    # 单例
    # ------------------------------------------------------------------

    @classmethod
    def get(cls) -> Profiler:
        """获取全局单例，线程安全。"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """重置全局单例(主要用于测试)。"""
        with cls._lock:
            cls._instance = None

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def __init__(self, *, max_sessions: int = 300) -> None:
        self.enabled: bool = False
        self._stack: list[ProfileRecord] = []
        self._current_session: ProfileSession | None = None
        self._sessions: deque[ProfileSession] = deque(maxlen=max_sessions)
        self._frame_counter: int = 0
        self._last_session_start: dict[str, float] = {}

        # cProfile
        self._cprofile: cProfile.Profile | None = None
        self._cprofile_active: bool = False
        self._cprofile_sample_frames: int = 0
        self._cprofile_frame_only = False
        self._cprofile_in_frame = False
        self._cprofile_stats_cache: list[CProfileNode] = []  # 采样结果缓存(树)

    # ------------------------------------------------------------------
    # 开关
    # ------------------------------------------------------------------

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False
        self._stack.clear()
        self._current_session = None
        self._last_session_start.clear()

    # ------------------------------------------------------------------
    # 手动打点
    # ------------------------------------------------------------------

    def begin(self, name: str, *, module: str = "", **meta) -> None:
        """开始一个计时区间。"""
        if not self.enabled:
            return
        depth = len(self._stack)
        record = ProfileRecord(
            name=name,
            module=module,
            start_time=time.perf_counter(),
            depth=depth,
            metadata=meta if meta else {},
        )
        # 挂到父节点的 children
        if self._stack:
            self._stack[-1].children.append(record)
        self._stack.append(record)

    def end(self) -> ProfileRecord | None:
        """结束最近一个 begin() 开启的区间，返回记录。"""
        if not self.enabled or not self._stack:
            return None
        record = self._stack.pop()
        record.finish()
        # 如果栈空了且有活跃 session，作为顶层记录加入 session
        if not self._stack and self._current_session is not None:
            self._current_session.records.append(record)
        return record

    # ------------------------------------------------------------------
    # Session 管理
    # ------------------------------------------------------------------

    def begin_session(self, name: str = "") -> None:
        """开始一个分析会话(通常对应一帧)。"""
        if not self.enabled:
            return
        self._stack.clear()
        self._frame_counter += 1
        started = time.perf_counter()
        previous = self._last_session_start.get(name)
        self._last_session_start[name] = started
        self._current_session = ProfileSession(
            name=name,
            frame_count=self._frame_counter,
            started_at=started,
            interval_ms=(started - previous) * 1000.0 if previous is not None else 0.0,
        )

    def end_session(self) -> ProfileSession | None:
        """结束当前会话，返回 ProfileSession。"""
        if not self.enabled or self._current_session is None:
            return None
        session = self._current_session
        # 清理未关闭的区间
        while self._stack:
            self.end()
        session.total_duration_ms = (time.perf_counter() - session.started_at) * 1000.0
        self._sessions.append(session)
        self._current_session = None
        return session

    def recent_sessions(self, n: int | None = None) -> list[ProfileSession]:
        """返回最近 n 个 session(默认全部)。"""
        if n is None:
            return list(self._sessions)
        return list(self._sessions)[-n:]

    @property
    def last_session(self) -> ProfileSession | None:
        return self._sessions[-1] if self._sessions else None

    # ------------------------------------------------------------------
    # cProfile 集成
    # ------------------------------------------------------------------

    def start_cprofile(self, sample_frames: int = 0, *, frame_only: bool = False) -> None:
        """启动 cProfile 采集(与手动打点并行工作)。

        sample_frames: 采样帧数，0 表示不限(手动停止)。
        """
        if self._cprofile_active:
            self.stop_cprofile()
        self._cprofile = cProfile.Profile()
        self._cprofile_frame_only = frame_only
        self._cprofile_in_frame = False
        if not frame_only:
            self._cprofile.enable()
        self._cprofile_active = True
        self._cprofile_sample_frames = sample_frames
        self._cprofile_stats_cache = []

    def begin_cprofile_frame(self) -> bool:
        """Begin only at the next complete draw boundary, never at a UI button."""
        if not self._cprofile_active:
            return False
        if self._cprofile_frame_only:
            self._cprofile.enable()
        self._cprofile_in_frame = True
        return True

    def end_cprofile_frame(self) -> None:
        if not self._cprofile_active or not self._cprofile_in_frame:
            return
        if self._cprofile_frame_only:
            self._cprofile.disable()
        self._cprofile_in_frame = False
        self.tick_cprofile()

    def tick_cprofile(self) -> None:
        """每帧调用，用于自动停止采样。"""
        if not self._cprofile_active or self._cprofile_sample_frames <= 0:
            return
        self._cprofile_sample_frames -= 1
        if self._cprofile_sample_frames <= 0:
            self.stop_cprofile()

    def stop_cprofile(self) -> pstats.Stats | None:
        """停止 cProfile 采集，缓存结果，返回 pstats.Stats 对象。"""
        if not self._cprofile or not self._cprofile_active:
            return None
        self._cprofile.disable()
        self._cprofile_active = False
        self._cprofile_in_frame = False
        try:
            stats = pstats.Stats(self._cprofile, stream=StringIO())
        except TypeError:
            # pstats 拒绝空采集(采样窗口内没有任何 Python 调用记录)。
            self._cprofile_stats_cache = []
            return None
        # 缓存 top 函数数据供 overlay 显示; 提取失败或为空时退化为扁平热点,
        # 保证采样结束后 Sample 页始终有内容。
        try:
            self._cprofile_stats_cache = self._extract_top_stats(stats, limit=20)
        except Exception:
            logger.exception("cProfile tree extraction failed; using flat top list")
            self._cprofile_stats_cache = []
        if not self._cprofile_stats_cache:
            self._cprofile_stats_cache = self._flat_top_nodes(stats, limit=20)
        return stats

    @property
    def cprofile_active(self) -> bool:
        return self._cprofile_active

    @property
    def cprofile_results(self) -> list[CProfileNode]:
        """返回缓存的 cProfile 结果树。"""
        return self._cprofile_stats_cache

    @staticmethod
    def _extract_top_stats(stats: pstats.Stats, limit: int = 30) -> list[CProfileNode]:
        """从 pstats.Stats 构建调用树。

        每条 caller→callee 边创建独立的子节点，使用该边的 per-edge
        统计数据，确保同一函数被不同父级调用时各自拥有独立的统计。
        """
        key_info, caller_to_edges = Profiler._index_call_graph(stats)
        root_keys = Profiler._select_root_keys(key_info, caller_to_edges, limit)
        return Profiler._expand_call_tree(root_keys, key_info, caller_to_edges)

    @staticmethod
    def _index_call_graph(stats: pstats.Stats) -> tuple[dict[StatKey, StatInfo], dict[StatKey, list[CallEdge]]]:
        """预计算每个 key 的全局统计与 caller→callee 边表(边按 cumtime 降序)。"""
        stat_items = stats.stats
        key_info: dict[StatKey, StatInfo] = {
            key: (nc, tt, ct) for key, (_cc, nc, tt, ct, _callers) in stat_items.items()
        }

        caller_to_edges: dict[StatKey, list[CallEdge]] = {}
        for key, (_cc, nc, tt, ct, callers) in stat_items.items():
            for caller_key, caller_data in callers.items():
                if caller_key not in key_info:
                    continue
                # caller_data 格式: (nc, cc, tt, ct)
                if isinstance(caller_data, tuple) and len(caller_data) >= 4:
                    e_nc, _e_cc, e_tt, e_ct = caller_data[:4]
                else:
                    e_nc = caller_data[0] if isinstance(caller_data, tuple) else nc
                    e_tt, e_ct = tt, ct
                caller_to_edges.setdefault(caller_key, []).append((key, e_nc, e_tt, e_ct))
        for edges in caller_to_edges.values():
            edges.sort(key=lambda edge: edge[3], reverse=True)
        return key_info, caller_to_edges

    @staticmethod
    def _select_root_keys(
        key_info: dict[StatKey, StatInfo],
        caller_to_edges: dict[StatKey, list[CallEdge]],
        limit: int,
    ) -> list[StatKey]:
        """根节点 = 没有被任何人调用的节点, 按 cumtime 降序取前 limit 个。"""
        called = {edge[0] for edges in caller_to_edges.values() for edge in edges}
        by_cumtime = sorted(key_info, key=lambda key: key_info[key][2], reverse=True)
        root_keys = [key for key in by_cumtime if key not in called]

        # 采样从按钮回调中途启动 / 调用图含环时, 热点函数可能人人都有 caller,
        # 零调用方根节点只剩 stop 之类的杂项而丢掉整个主体。真实根的累计时长
        # 达不到全局最热函数的一半时, 退化为按 cumtime 的合成根; 已能从更热的
        # 合成根到达的函数跳过, 否则同一棵子树会在每个后代根下重复一遍。
        max_ct = key_info[by_cumtime[0]][2] if by_cumtime else 0.0
        covered_ct = key_info[root_keys[0]][2] if root_keys else 0.0
        if max_ct > 0.0 and covered_ct < max_ct * 0.5:
            return Profiler._uncovered_hot_keys(by_cumtime, caller_to_edges, limit)
        return root_keys[:limit]

    @staticmethod
    def _uncovered_hot_keys(
        by_cumtime: list[StatKey],
        caller_to_edges: dict[StatKey, list[CallEdge]],
        limit: int,
    ) -> list[StatKey]:
        """按 cumtime 贪心选根, 跳过已被选中根可达的函数。

        covered 始终是若干可达闭包的并集, 遍历遇到已覆盖节点即可剪枝, 总代价 O(V+E)。
        """
        covered: set[StatKey] = set()
        selected: list[StatKey] = []
        for key in by_cumtime:
            if key in covered:
                continue
            selected.append(key)
            if len(selected) >= limit:
                break
            covered.add(key)
            pending = [key]
            while pending:
                for child_key, _nc, _tt, _ct in caller_to_edges.get(pending.pop(), ()):
                    if child_key not in covered:
                        covered.add(child_key)
                        pending.append(child_key)
        return selected

    @staticmethod
    def _expand_call_tree(
        root_keys: list[StatKey],
        key_info: dict[StatKey, StatInfo],
        caller_to_edges: dict[StatKey, list[CallEdge]],
    ) -> list[CProfileNode]:
        """按边 cumtime 优先展开, 节点总数不超过 TREE_NODE_BUDGET。

        成环的边仍保留为叶子节点, 只是不再向下展开。子节点按边降序加入,
        展开完成后只需整体排序一次。
        """
        roots: list[CProfileNode] = []
        frontier: list[tuple[float, int, CProfileNode, StatKey, frozenset[StatKey]]] = []
        for key in root_keys:
            node = CProfileNode.from_stat(key, *key_info[key])
            roots.append(node)
            heapq.heappush(frontier, (-node.cumtime_ms, len(roots), node, key, frozenset((key,))))

        budget = Profiler.TREE_NODE_BUDGET - len(roots)
        order = len(roots)
        while frontier and budget > 0:
            _, _, node, key, path = heapq.heappop(frontier)
            if len(path) > Profiler.TREE_MAX_DEPTH:
                continue
            for child_key, e_nc, e_tt, e_ct in caller_to_edges.get(key, ())[: Profiler.TREE_MAX_CHILDREN]:
                if budget <= 0:
                    break
                child = CProfileNode.from_stat(child_key, e_nc, e_tt, e_ct)
                node.children.append(child)
                budget -= 1
                if child_key not in path:
                    order += 1
                    heapq.heappush(frontier, (-child.cumtime_ms, order, child, child_key, path | {child_key}))

        for root in roots:
            root.sort_children(max_depth=Profiler.TREE_MAX_DEPTH)
        return roots

    @staticmethod
    def _flat_top_nodes(stats: pstats.Stats, limit: int = 20) -> list[CProfileNode]:
        """按 cumtime 取 Top-N 作为无子级根节点 — 采集到数据时必然非空。"""
        rows = [
            CProfileNode.from_stat(key, nc, tt, ct)
            for key, (_cc, nc, tt, ct, _callers) in stats.stats.items()
        ]
        rows.sort(key=lambda x: x.cumtime_ms, reverse=True)
        return rows[:limit]

    def dump_cprofile(self, path: str) -> None:
        """将 cProfile 数据导出为 .prof 文件(可用 snakeviz / pstats 分析)。"""
        if self._cprofile is None:
            return
        self._cprofile.dump_stats(path)

    def get_cprofile_text(self, sort_by: str = "cumulative", limit: int = 30) -> str:
        """获取 cProfile 的文本摘要。"""
        if self._cprofile is None:
            return ""
        stream = StringIO()
        stats = pstats.Stats(self._cprofile, stream=stream)
        stats.sort_stats(sort_by)
        stats.print_stats(limit)
        return stream.getvalue()

    def get_cprofile_flat_text(self, limit: int = 25) -> str:
        """友好的扁平热点摘要 (按 self 时间降序)。

        去除调用树重复, +相对路径, 最省字符的格式。
        """
        if self._cprofile is None:
            return ""
        stats = pstats.Stats(self._cprofile, stream=StringIO())
        rows: list[tuple[float, float, int, str]] = []
        for (filename, lineno, func), (_cc, nc, tt, ct, _callers) in stats.stats.items():
            rows.append((tt * 1000.0, ct * 1000.0, nc, compact_location(filename, lineno, func)))
        rows.sort(reverse=True)
        lines = [f"# cProfile flat top{limit} (sorted by self_ms) — cols: self_ms cum_ms ncalls func"]
        for self_ms, cum_ms, nc, key in rows[:limit]:
            lines.append(f"{self_ms:.1f} {cum_ms:.1f} {nc} {key}")
        return "\n".join(lines)
