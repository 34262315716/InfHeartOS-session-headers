"""ImGui 实时性能叠加层 — 可选组件，未安装 imgui 时不会报错。"""

from __future__ import annotations

import time

import numpy as np
from collections import deque
from typing import TYPE_CHECKING

from .core import CProfileNode, format_compact_tree

if TYPE_CHECKING:
    from .record import ProfileRecord, ProfileSession
    from .core import Profiler

try:
    from slimgui import imgui

    _HAS_IMGUI = True
except ImportError:
    _HAS_IMGUI = False

if _HAS_IMGUI:
    from ...i18n import _T
    from ..gui import frame_stats
    from ..gui.widgets import CustomWidgets

# 采样帧数选项
_SAMPLE_FRAME_OPTIONS = [60, 120, 300, 600]

# 平滑 FPS/ms 刷新间隔（秒）
_AVG_REFRESH_INTERVAL = 0.5

# 表格通用 flags
_TABLE_FLAGS = 0
if _HAS_IMGUI:
    _TABLE_FLAGS = imgui.TableFlags.BORDERS | imgui.TableFlags.ROW_BG | imgui.TableFlags.RESIZABLE | imgui.TableFlags.SCROLL_Y | imgui.TableFlags.SORTABLE


class ProfilerOverlay:
    """在 ImGui 窗口中实时显示性能数据，支持实时/采样双模式。"""

    def __init__(self, *, max_history: int = 120) -> None:
        self.visible: bool = True
        self._history: deque[ProfileSession] = deque(maxlen=max_history)
        self._fps: float = 0.0
        self._frame_ms: float = 0.0
        self._estimated_fps: float = 0.0
        self._avg_fps: float = 0.0
        self._avg_frame_ms: float = 0.0
        self._avg_accum_ms: float = 0.0
        self._avg_accum_n: int = 0
        self._avg_last_t: float = 0.0
        self._p95_ms = 0.0
        self._p99_ms = 0.0
        self._profiler: Profiler | None = None
        self._sample_frame_idx: int = 0

    # ------------------------------------------------------------------
    # 数据更新
    # ------------------------------------------------------------------

    def update(self, session: ProfileSession | None, profiler: Profiler | None = None) -> None:
        if profiler is not None:
            self._profiler = profiler
        if session is None:
            return
        self._history.append(session)
        self._frame_ms = session.total_duration_ms
        self._estimated_fps = 1000.0 / self._frame_ms if self._frame_ms > 0 else 0.0
        self._fps = 1000.0 / session.interval_ms if session.interval_ms > 0 else 0.0

        # 区间平均：每 0.5s 刷新一次，数值更稳、仍能反映近期帧率
        self._avg_accum_ms += session.total_duration_ms
        self._avg_accum_n += 1
        now = time.perf_counter()
        if self._avg_last_t == 0.0:
            self._avg_last_t = now
        elif now - self._avg_last_t >= _AVG_REFRESH_INTERVAL and self._avg_accum_n > 0:
            ordered = sorted(s.total_duration_ms for s in self._history)
            self._p95_ms = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
            self._p99_ms = ordered[min(len(ordered) - 1, int(len(ordered) * 0.99))]
            avg_ms = self._avg_accum_ms / self._avg_accum_n
            self._avg_frame_ms = avg_ms
            self._avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
            self._avg_accum_ms = 0.0
            self._avg_accum_n = 0
            self._avg_last_t = now

    # ------------------------------------------------------------------
    # 绘制入口
    # ------------------------------------------------------------------

    def draw(self) -> None:
        if not _HAS_IMGUI or not self.visible or not self._history:
            return

        imgui.set_next_window_size((480, 420), imgui.Cond.FIRST_USE_EVER)
        flags = 0
        expanded, self.visible = imgui.begin("Profiler", self.visible, flags)
        if not expanded:
            imgui.end()
            return

        try:
            self._draw_header()
            imgui.separator()
            if imgui.begin_tab_bar("##profiler_tabs"):
                if imgui.begin_tab_item("Realtime")[0]:
                    self._draw_realtime_tab()
                    imgui.end_tab_item()
                if imgui.begin_tab_item("Sample")[0]:
                    self._draw_sample_tab()
                    imgui.end_tab_item()
                imgui.end_tab_bar()
        finally:
            imgui.end()

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------

    def _draw_header(self) -> None:
        imgui.text(f"Draw rate: {self._fps:.1f} Hz")
        imgui.same_line()
        imgui.text(f"  CPU draw: {self._frame_ms:.2f}ms")
        if self._profiler and self._profiler.cprofile_active:
            imgui.same_line()
            imgui.text_colored((1.0, 0.4, 0.4, 1.0), "  [Sampling...]")
        imgui.text(f"{_T('Estimated FPS')}: {self._estimated_fps:.1f}")
        imgui.text("Avg CPU draw:")
        imgui.same_line()
        imgui.text(f"  {self._avg_frame_ms:.2f}ms")
        imgui.text(f"CPU p95: {self._p95_ms:.2f}ms  p99: {self._p99_ms:.2f}ms")

    # ------------------------------------------------------------------
    # Realtime Tab — TreeNode 表格
    # ------------------------------------------------------------------

    def _draw_realtime_tab(self) -> None:
        self._draw_frame_graph()
        self._draw_frame_volume()
        imgui.separator()
        self._draw_scope_tree()

    def _draw_frame_volume(self) -> None:
        """上一帧的绘制量计数 (paint/renderer 侧打点)。

        紧凑单行换行展示: 放在作用域树之前, 长表格不再把它挤出首屏。
        """
        stats = frame_stats.last_frame()
        if not stats:
            return
        imgui.separator()
        imgui.text("Frame Volume (last frame)")
        imgui.same_line()
        if CustomWidgets.small_button("Copy##frame_volume"):
            header = (
                "# frame stats — cpu_capacity_hz avg_cpu_ms draw_hz cpu_ms estimated_fps\n"
                f"# {self._avg_fps:.1f}  {self._avg_frame_ms:.2f}ms  "
                f"{self._fps:.1f}  {self._frame_ms:.2f}ms  {self._estimated_fps:.1f}"
            )
            body = "\n".join(
                f"{key}={stats[key]}"
                for key in sorted(stats, key=lambda k: stats[k], reverse=True)
            )
            imgui.set_clipboard_text(f"{header}\n{body}")
        parts = [
            f"{key}={stats[key]}"
            for key in sorted(stats, key=lambda k: stats[k], reverse=True)
        ]
        imgui.text_wrapped("  ".join(parts))

    def _draw_frame_graph(self) -> None:
        values = np.array([s.total_duration_ms for s in self._history], dtype=np.float32)
        if len(values) == 0:
            return
        overlay_text = f"{values[-1]:.2f}ms"
        imgui.plot_lines(
            "##frame_times",
            values,
            overlay_text=overlay_text,
            scale_min=0.0,
            scale_max=float(values.max()) * 1.2 or 1.0,
            graph_size=(imgui.get_content_region_avail()[0], 60),
        )

    def _draw_scope_tree(self) -> None:
        session = self._history[-1]
        if not session.records:
            return
        total = session.total_duration_ms or 1.0

        flags = _TABLE_FLAGS & ~imgui.TableFlags.SORTABLE  # tree 不需要排序
        if not imgui.begin_table("##scope_tree", 3, flags):
            return

        imgui.table_setup_column("Scope", imgui.TableColumnFlags.WIDTH_STRETCH)
        imgui.table_setup_column("Time (ms)", imgui.TableColumnFlags.WIDTH_FIXED, 80)
        imgui.table_setup_column("%", imgui.TableColumnFlags.WIDTH_FIXED, 50)
        imgui.table_headers_row()

        for rec in session.records:
            self._draw_scope_row(rec, total)

        imgui.end_table()

    def _draw_scope_row(self, rec: ProfileRecord, total: float) -> None:
        imgui.table_next_row()
        imgui.table_next_column()

        has_children = bool(rec.children)
        node_flags = imgui.TreeNodeFlags.SPAN_ALL_COLUMNS | imgui.TreeNodeFlags.DEFAULT_OPEN
        if not has_children:
            node_flags |= imgui.TreeNodeFlags.LEAF | imgui.TreeNodeFlags.NO_TREE_PUSH_ON_OPEN

        opened = imgui.tree_node(rec.name, node_flags)

        # Time 列
        imgui.table_next_column()
        imgui.text(f"{rec.duration_ms:.3f}")

        # % 列
        imgui.table_next_column()
        pct = (rec.duration_ms / total * 100.0) if total > 0 else 0.0
        imgui.text(f"{pct:.1f}%")

        if opened and has_children:
            for child in rec.children:
                self._draw_scope_row(child, total)
            imgui.tree_pop()

    # ------------------------------------------------------------------
    # Sample Tab — cProfile 结果表格
    # ------------------------------------------------------------------

    def _draw_sample_tab(self) -> None:
        if self._profiler is None:
            imgui.text("Profiler not available")
            return

        is_sampling = self._profiler.cprofile_active

        if not is_sampling:
            imgui.text("Frames:")
            imgui.same_line()
            imgui.set_next_item_width(80)
            labels = [str(n) for n in _SAMPLE_FRAME_OPTIONS]
            opened = imgui.begin_combo(
                "##sample_frames",
                labels[self._sample_frame_idx],
            )
            if opened:
                def draw_options() -> None:
                    for index, label in enumerate(labels):
                        selected = index == self._sample_frame_idx
                        if imgui.selectable(label, selected)[0]:
                            self._sample_frame_idx = index
                        if selected:
                            imgui.set_item_default_focus()

                draw_options()
                imgui.end_combo()
            imgui.same_line()
            if CustomWidgets.button("Start"):
                frames = _SAMPLE_FRAME_OPTIONS[self._sample_frame_idx]
                self._profiler.start_cprofile(sample_frames=frames, frame_only=True)
        else:
            remaining = self._profiler._cprofile_sample_frames
            imgui.text(f"Sampling... {remaining} frames left")
            imgui.same_line()
            if CustomWidgets.button("Stop"):
                self._profiler.stop_cprofile()

        imgui.separator()

        results = self._profiler.cprofile_results
        if not results:
            imgui.text("No sample data. Click Start to begin.")
            return

        # 友好导出 — 压缩字符
        if CustomWidgets.button("Copy Flat"):
            imgui.set_clipboard_text(self._profiler.get_cprofile_flat_text())
        imgui.same_line()
        if CustomWidgets.button("Copy Tree"):
            imgui.set_clipboard_text(format_compact_tree(results))
        imgui.separator()

        self._draw_sample_table(results)

    def _draw_sample_table(self, results: list[CProfileNode]) -> None:
        if not imgui.begin_table("##cprofile_results", 6, _TABLE_FLAGS):
            return

        imgui.table_setup_column("Function", imgui.TableColumnFlags.WIDTH_STRETCH)
        imgui.table_setup_column("Calls", imgui.TableColumnFlags.WIDTH_FIXED, 60)
        imgui.table_setup_column("Self ms", imgui.TableColumnFlags.WIDTH_FIXED, 75)
        imgui.table_setup_column("Cum ms", imgui.TableColumnFlags.WIDTH_FIXED, 75)
        imgui.table_setup_column("##copy_row", imgui.TableColumnFlags.WIDTH_FIXED | imgui.TableColumnFlags.NO_SORT, 24)
        imgui.table_setup_column("##copy_tree", imgui.TableColumnFlags.WIDTH_FIXED | imgui.TableColumnFlags.NO_SORT, 24)
        imgui.table_headers_row()

        for node in results:
            self._draw_cprofile_row(node)

        imgui.end_table()

    def _draw_cprofile_row(self, node: CProfileNode) -> None:
        imgui.table_next_row()
        imgui.table_next_column()

        has_children = bool(node.children)
        node_flags = 0
        if not has_children:
            node_flags |= imgui.TreeNodeFlags.LEAF | imgui.TreeNodeFlags.NO_TREE_PUSH_ON_OPEN

        opened = imgui.tree_node(f"{node.name}##{node.full_key}", node_flags)

        imgui.table_next_column()
        imgui.text(str(node.ncalls))
        imgui.table_next_column()
        imgui.text(f"{node.tottime_ms:.2f}")
        imgui.table_next_column()
        imgui.text(f"{node.cumtime_ms:.2f}")

        # 复制当前行
        imgui.table_next_column()
        if CustomWidgets.small_button(f"C##{id(node)}"):
            imgui.set_clipboard_text(node.to_compact())

        # 复制当前行 + 所有子级
        imgui.table_next_column()
        if CustomWidgets.small_button(f"T##{id(node)}"):
            imgui.set_clipboard_text(format_compact_tree([node]))

        if opened and has_children:
            for child in node.children:
                self._draw_cprofile_row(child)
            imgui.tree_pop()
