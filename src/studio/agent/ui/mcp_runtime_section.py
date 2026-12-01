"""Agent 配置弹窗中的 MCP "运行环境" 卡片: uv / Node 私有副本、软件源、网络、代理、缓存与环境诊断。

从 ``agent_panel.AgentPanel`` 拆出的区块对象 (与 ``MemorySettingsSection`` 同一模式): 自己持有
下拉控件与安装状态, 只依赖 ``app`` (提示与字体) 和 ``service`` (doctor / installer / 运行时
设置)。每项一行, 说明收进悬停卡片; 绘制仍是每帧热路径, 不缓存 imgui 对象。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from .approval_overlay import config_icon_button, draw_config_section_title
from ..mcp import RuntimeInstallError, format_message
from ...gui.app.themes import get_theme
from ...gui.components.setting_rows import SettingRows, row_button, row_button_width
from ...gui.controls import Dropdown, dropdown_style
from ...gui.material_symbols import material_icon
from ....i18n import _T

if TYPE_CHECKING:
    from ..runtime.service import AgentService
    from ...gui.app.app import AIStudio

TOOL_NAMES = {"uv": "uv", "node": "Node.js"}
PRESET_LABELS = {
    "auto": "Auto",
    "official": "Official sources",
    "china": "China mirrors",
    "custom": "Custom (agent_config.json)",
}


def format_bytes(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"


def short_path(path: str) -> str:
    """把 /Users/me/.local/bin/uvx 收成 ~/.local/bin/uvx, 太长再保留尾部两段。"""
    text = str(path)
    home = str(Path.home())
    if home and text.startswith(home):
        text = "~" + text[len(home):]
    parts = text.replace("\\", "/").split("/")
    if len(parts) > 4:
        text = "…/" + "/".join(parts[-3:])
    return text


class MCPRuntimeSection:
    """运行时区块: 每帧由 MCP 分页调用 ``draw``; ``notify_install_transitions`` 由指示器每帧调用。"""

    def __init__(self, app: "AIStudio", service: "AgentService") -> None:
        self.app = app
        self.service = service
        # 网络预设下拉 + 多副本选择下拉 + 首次打开分页时自动跑一次环境诊断
        self._preset_dropdown = Dropdown(dropdown_style(), "##McpNetworkPreset")
        self._tool_dropdowns = {
            "uv": Dropdown(dropdown_style(), "##McpRuntimeUv"),
            "node": Dropdown(dropdown_style(), "##McpRuntimeNode"),
        }
        self._doctor_requested = False
        self._rows = SettingRows("##McpRuntime")
        # 上一帧看到的安装状态, 用于在 installing -> installed 时弹一次完成提示
        # (安装回调跑在工作线程, 不能直接碰 UI)。
        self._install_states: dict[str, str] = {}

    # ------------------------------------------------------------------ 状态
    def ensure_doctor_report(self) -> dict:
        """打开分页时自动跑一次(不含网络)环境诊断; 返回当前诊断快照。"""
        doctor = self.service.mcp_doctor
        snapshot = doctor.snapshot()
        if snapshot["report"] is None and not snapshot["running"] and not self._doctor_requested:
            self._doctor_requested = True
            self.service.run_mcp_doctor(include_network=False)
        return snapshot

    def notify_install_transitions(self, install_snapshot: dict) -> None:
        """installing -> installed / error 时各弹一次 toast; 错误详情仍留在行下方。"""
        for tool, item in install_snapshot.items():
            current = str(item.get("state") or "idle")
            previous = self._install_states.get(tool)
            self._install_states[tool] = current
            if previous != "installing" or current == previous:
                continue
            name = TOOL_NAMES.get(tool, tool)
            if current == "installed":
                self.app.push_success_message(
                    _T("{tool} {version} installed").format(tool=name, version=str(item.get("version") or ""))
                )
            elif current == "error":
                self.app.push_error_message(
                    _T("{tool} download failed, see the Runtime section for details").format(tool=name)
                )

    # ------------------------------------------------------------------ 绘制
    def draw(self, doctor_snapshot: dict, report: dict, install_snapshot: dict) -> None:
        palette = get_theme().palette
        running = bool(doctor_snapshot.get("running"))
        if draw_config_section_title(
            self.app, _T("Runtime"),
            info=_T("uvx/npx based servers need uv or Node.js. Install a private copy "
                    "here; no system changes or Blender restart required."),
            action=("##McpDoctorRefresh", material_icon("refresh"),
                    _T("Checking…") if running else _T("Re-check runtimes")),
            action_enabled=not running,
        ):
            self.service.run_mcp_doctor(include_network=False)
        rows = self._rows
        rows.begin()
        try:
            if doctor_snapshot.get("error"):
                rows.note(str(doctor_snapshot["error"])[:300], palette.danger)
            probes = report.get("probes") or {}
            for tool, label in (("uv", "uv (uvx)"), ("node", "Node.js (npx)")):
                imgui.push_id(f"runtime_{tool}")
                self._draw_tool_row(rows, tool, label, probes.get(tool), install_snapshot.get(tool))
                imgui.pop_id()
            self._draw_network_rows(rows, doctor_snapshot, report)
            self._draw_cache_row(rows, doctor_snapshot, report)
        finally:
            rows.end()

    # ------------------------------------------------------------------ 行
    def _draw_cache_row(self, rows: SettingRows, doctor_snapshot: dict, report: dict) -> None:
        """uv/npm 缓存占用 + 清理; 有 stdio server 在跑时禁用(uvx 环境就在缓存里)。"""
        runtime_info = report.get("runtime") or {}
        if not runtime_info:
            return
        cache_bytes = runtime_info.get("cache_bytes")
        cache_running = bool(doctor_snapshot.get("cache_running"))
        if cache_bytes is None:
            size_text = _T("Checking…") if cache_running else "—"
        else:
            size_text = format_bytes(float(cache_bytes))
        server_busy = any(
            entry["transport"] == "stdio" and entry["status"] in ("starting", "ready")
            for entry in self.service.mcp.snapshot()
        )
        busy = server_busy or cache_running
        clear = _T("Clear")
        row = rows.row("cache", _T("Cache"), meta=size_text, controls=row_button_width(clear),
                       tip=_T("Runtime caches (uv, npm, downloads): {size}").format(size=size_text))
        clicked = row_button("##McpClearCaches", clear, row.controls, enabled=not busy)
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(
                _T("Checking…")
                if cache_running
                else (
                    _T("Stop running MCP servers first")
                    if server_busy
                    else _T("Delete downloaded packages and managed Python builds; they are re-fetched on demand")
                )
            )
        if clicked:
            try:
                freed = self.service.clear_mcp_runtime_caches()
            except (OSError, ValueError, RuntimeInstallError) as exc:
                # 传异常对象而不是 str(exc): 可翻译异常在 push_error_message 边界翻译。
                self.app.push_error_message(exc)
            else:
                self.app.push_info_message(_T("Freed {size}").format(size=format_bytes(float(freed))))

    def _draw_tool_row(
        self,
        rows: SettingRows,
        tool: str,
        label: str,
        probe: dict | None,
        install_state: dict | None,
    ) -> None:
        palette = get_theme().palette
        metrics = rows.metrics
        side, gap = metrics.control, metrics.gap
        install_status = str((install_state or {}).get("state") or "idle")
        installing = install_status == "installing"
        managed_installed = install_status == "installed"
        found = bool(probe and probe.get("found"))
        candidates = list((probe or {}).get("candidates") or [])
        selected = str((probe or {}).get("selected") or "")
        install = _T("Install")
        # 行尾操作: 下载中=取消; 已找到=下载私有副本(+ 删除私有副本); 未找到=安装
        if installing:
            actions = side
        elif found:
            actions = side * 2 + gap if managed_installed else side
        else:
            actions = row_button_width(install)
        # 多份 uvx/npx: 行尾加一个下拉框让用户指定, 空值 = 自动(私有副本优先, 其次 PATH)。
        chooser = metrics.em * 9.0 if len(candidates) > 1 and not installing else 0.0
        meta, meta_color = "", None
        if not chooser:
            if probe is None:
                meta = _T("Checking…")
            elif found:
                meta = str(probe.get("version") or "").strip() or _T("found")
                meta += " · " + (_T("private copy") if probe.get("managed") else _T("system"))
            else:
                meta, meta_color = _T("Not found"), palette.warning
        dot = palette.success if found else (palette.warning if installing else palette.icon_inactive)
        row = rows.row(tool, label, dot=dot, meta=meta, meta_color=meta_color,
                       controls=actions + (chooser + gap if chooser else 0.0),
                       tip=str((probe or {}).get("path") or ""))
        (left, top), (right, bottom) = row.controls
        if chooser:
            self._draw_candidate_dropdown(tool, probe or {}, candidates, selected, (left, top), (left + chooser, bottom))
        if installing:
            if config_icon_button("##runtime_cancel", "common/chrome/close", side, pos=(right - side, top)):
                installer = self.service.runtime_installer
                if installer is not None:
                    installer.cancel(tool)
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Cancel download"))
        elif found:
            if managed_installed:
                if config_icon_button("##runtime_remove", "common/actions/delete", side, pos=(right - side * 2 - gap, top)):
                    self._remove_runtime(tool)
                if imgui.is_item_hovered():
                    request_item_tooltip(_T("Remove the private copy"))
            if config_icon_button("##runtime_reinstall", "common/status/cloud_online", side, pos=(right - side, top)):
                self.install_runtime(tool)
            if imgui.is_item_hovered():
                request_item_tooltip(
                    _T("Re-download the private copy")
                    if managed_installed
                    else _T("Download a private copy for the agent")
                )
        elif row_button("##runtime_install", install, row.controls, primary=True):
            self.install_runtime(tool)

        # 探测告警: 选中的副本已丢失(回退自动) / --version 跑不起来
        probe_error = format_message((probe or {}).get("error"), _T)
        if probe_error and (found or (probe or {}).get("selection_missing")):
            rows.note(probe_error[:300], palette.warning)
        # 安装进度 / 错误
        if installing:
            fraction = float((install_state or {}).get("fraction") or 0.0)
            with rows.inset() as width:
                x, y = imgui.get_cursor_screen_pos()
                dl = imgui.get_window_draw_list()
                dl.add_rect_filled((x, y + 2.0), (x + width, y + 6.0), imgui.get_color_u32(palette.divider), 2.0)
                dl.add_rect_filled((x, y + 2.0), (x + width * max(0.02, fraction), y + 6.0),
                                   imgui.get_color_u32(palette.accent), 2.0)
                imgui.dummy((width, 8.0))
            rows.note(format_message((install_state or {}).get("progress"), _T)[:200])
        elif install_status == "error" and (install_state or {}).get("error"):
            rows.note(format_message(install_state["error"], _T)[:600], palette.danger)

    def _draw_candidate_dropdown(
        self,
        tool: str,
        probe: dict,
        candidates: list[dict],
        selected: str,
        rect_min: tuple[float, float],
        rect_max: tuple[float, float],
    ) -> None:
        theme = get_theme()
        effective = str(probe.get("path") or "")
        items: list[tuple[str, str]] = []
        auto_label = _T("Auto")
        if not selected and effective:
            auto_label += f" · {short_path(effective)}"
        items.append(("", auto_label))
        for candidate in candidates:
            path = str(candidate.get("path") or "")
            version = str(candidate.get("version") or "").strip() or "?"
            where = _T("private copy") if candidate.get("managed") else short_path(path)
            items.append((path, f"{version} · {where}"))
        if selected and selected not in {value for value, _label in items}:
            items.append((selected, f"{_T('missing')} · {short_path(selected)}"))
        preview = dict(items).get(selected, auto_label)

        control = self._tool_dropdowns[tool]
        control.style(dropdown_style(rounding=theme.radius.control_inner))
        control.size(max(120.0, rect_max[0] - rect_min[0]))
        control.padding(theme.spacing.card_padding[0] * 0.5, 0.0)
        imgui.set_cursor_screen_pos((rect_min[0], (rect_min[1] + rect_max[1] - Dropdown.default_height()) * 0.5))
        changed, new_value = control.render(preview, items, selected)
        if control.trigger_hovered:
            tooltip = selected or effective
            if tooltip:
                request_item_tooltip(tooltip)
        if changed and str(new_value) != selected:
            try:
                self.service.select_runtime_executable(tool, str(new_value))
            except (OSError, TypeError, ValueError) as exc:
                self.app.push_error_message(exc)

    def _remove_runtime(self, tool: str) -> None:
        try:
            self.service.remove_managed_runtime(tool)
        except (OSError, ValueError, RuntimeInstallError) as exc:
            self.app.push_error_message(exc)
            return
        self.app.push_info_message(_T("Private copy removed"))

    def install_runtime(self, tool: str) -> None:
        """启动私有副本下载; 服务器条目的"缺少运行时"提示也从这里进入。"""
        try:
            started = self.service.install_managed_runtime(tool)
        except (OSError, ValueError) as exc:
            self.app.push_error_message(exc)
            return
        if not started:
            self.app.push_info_message(_T("Download already in progress"))

    def _draw_network_rows(self, rows: SettingRows, doctor_snapshot: dict, report: dict) -> None:
        """软件源 / 网络 / 代理, 每项一行; 网络探测的建议在网络行下面。"""
        theme = get_theme()
        palette = theme.palette
        metrics = rows.metrics
        settings = self.service.config.mcp_runtime_settings()
        preset = str(settings.get("network_preset") or "auto")
        runtime_info = report.get("runtime") or {}
        resolved = str(runtime_info.get("resolved_preset") or "")

        items = [(key, _T(label)) for key, label in PRESET_LABELS.items()]
        preview = dict(items).get(preset, preset)
        if preset == "auto" and resolved:
            preview += f" · {_T(PRESET_LABELS.get(resolved, resolved))}"
        chooser = metrics.em * 9.0
        row = rows.row("sources", _T("Package sources"), controls=chooser,
                       tip=_T("Choose the package sources used by Agent runtime downloads"))
        (left, top), (right, bottom) = row.controls
        imgui.set_cursor_screen_pos((left, (top + bottom - Dropdown.default_height()) * 0.5))
        control = self._preset_dropdown
        control.style(dropdown_style(rounding=theme.radius.control_inner))
        # 只给宽度, 高度交给 Dropdown 从主题令牌解析(与其它下拉框一致)。
        control.size(right - left)
        control.padding(theme.spacing.card_padding[0] * 0.5, 0.0)
        changed, new_preset = control.render(preview, items, preset)
        if changed and new_preset != preset:
            self._set_network_preset(str(new_preset))

        running = bool(doctor_snapshot.get("running"))
        network = report.get("network")
        results = ""
        if network:
            parts = []
            for probe in network:
                ok = bool(probe.get("ok"))
                parts.append(f"{_T(str(probe['label']))} {'✓' if ok else '✗'}" + (f" {probe['latency_ms']}ms" if ok else ""))
            results = " · ".join(parts)
        test = _T("Checking…") if running else _T("Test")
        row = rows.row("network", _T("Network"), meta=results or _T("Not tested"), tip=results,
                       controls=max(row_button_width(_T("Test")), row_button_width(_T("Checking…"))))
        if row_button("##McpNetworkTest", test, row.controls, enabled=not running):
            self.service.run_mcp_doctor(include_network=True)
        suggested = str(report.get("suggested_preset") or "")
        reason = format_message(report.get("suggestion_reason"), _T)
        if network and suggested and suggested != resolved and preset != suggested:
            apply = _T("Use {preset}").format(preset=_T(PRESET_LABELS.get(suggested, suggested)))
            row = rows.row("suggestion", reason or apply, label_color=palette.warning, controls=row_button_width(apply),
                           tip=reason)
            if row_button("##McpApplySuggestedPreset", apply, row.controls):
                self._set_network_preset(suggested)
        elif network and reason:
            rows.note(reason, palette.warning if (suggested and suggested != resolved) else palette.text_muted)

        if runtime_info:
            proxy = str(runtime_info.get("proxy") or "")
            rows.row("proxy", _T("Proxy"), meta=proxy or _T("None"), keep_meta_end=True, info=True,
                     tip=proxy or _T("Set one in the add-on preferences if downloads fail"))

    def _set_network_preset(self, preset: str) -> None:
        try:
            self.service.set_mcp_runtime_settings(network_preset=preset)
        except (OSError, TypeError, ValueError) as exc:
            self.app.push_error_message(exc)
            return
        self.service.run_mcp_doctor(include_network=False)


__all__ = ["MCPRuntimeSection", "PRESET_LABELS", "TOOL_NAMES", "format_bytes", "short_path"]
