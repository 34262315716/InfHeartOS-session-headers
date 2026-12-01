"""Blender 开发闭环工具: 在 Blender 进程内执行 Python、重载插件、列出插件。

WS-D 模块 —— 与通用 coding agent 差异化的部分: 让 Agent 能在 Blender 内
开发插件并立即验证效果。三个工具的真实工作全部经 dispatcher 调度到
Blender 主线程执行, 工作线程只做参数校验、审批与等待结果, 遵守
"后台线程不得直接触碰 bpy 数据"的仓库约定 (见 src/timer.py)。

设计约束:
- bpy / addon_utils 惰性导入 (函数体内), 模块本体可在无 Blender 环境下被
  单元测试直载; 主线程派发与等待委托给 main_thread.MainThreadRunner。
- workspace.py 由并行分支开发, 本模块只声明 WorkspaceLike 结构协议,
  运行期实例经构造参数注入, 绝不 import 该模块。
- 参数/业务错误一律返回 is_error=True 的 MCPToolResult, 不向上抛异常。
"""

from __future__ import annotations

import io
import json
import sys
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Protocol

from ..mcp import MCPToolResult
from .blender_json import to_jsonable
from .call_markers import NOT_RECORDED, call_start_marker
from .data_names import standard_data_names
from .late_results import late_result_receiver, report_still_running
from .main_thread import (STATUS_CANCELLED, STATUS_DONE, STATUS_ERROR, STATUS_STILL_RUNNING, STATUS_TIMEOUT,
                          Dispatcher, MainThreadRunner)

RUN_PYTHON_TOOL = "run_python"
RELOAD_ADDON_TOOL = "reload_addon"
LIST_ADDONS_TOOL = "list_addons"

_DEFAULT_RUN_TIMEOUT_MS = 30_000
_MAX_RUN_TIMEOUT_MS = 120_000
_DEFAULT_WAIT_SECONDS = 30.0
_APPROVAL_TIMEOUT_SECONDS = 120.0
_APPROVAL_DETAIL_CHARS = 2000
_OUTPUT_CAP_CHARS = 30_000
_LIST_ADDONS_CAP_LINES = 200


class WorkspaceLike(Protocol):
    """并行分支 workspace.py 所提供对象的结构协议 (共享契约 v1)。

    本模块只依赖注入的实例, 不 import workspace 模块本身。
    """

    root: Path

    def resolve(self, path: object) -> Path: ...

    def display(self, path: object) -> str: ...

    def is_ignored(self, path: object) -> bool: ...

    def record_read(self, path: object) -> None: ...

    def read_state(self, path: object) -> str: ...


# 审批回调: (请求描述, cancel, 超时秒) -> None; 正常返回=允许,
# 拒绝/超时 raise RuntimeError, None 表示无需审批直接放行。
ApprovalCallable = Callable[[dict, threading.Event, float], None]


def _own_top_package() -> str:
    """运行期从 __package__ 链推导本插件顶层包名, 不写死字符串。

    本模块位于 <插件包>/src/studio/agent/tools/ 内, __package__ 的首段
    即插件顶层包名; 测试直载时得到的是测试脚手架的伪包名, 行为一致。
    """
    package = __package__ or __name__
    return package.split(".", 1)[0]


def _own_addon_dir() -> Path | None:
    """本插件根目录: blender_dev_tools.py 固定位于 <根>/src/studio/agent/tools/ 下。"""
    try:
        return Path(__file__).resolve().parents[4]
    except (IndexError, OSError):
        return None


_RUN_PYTHON_DESCRIPTION = (
    "Execute a Python snippet inside the running Blender process and return its "
    "captured stdout/stderr.\n"
    "\n"
    "The snippet runs on Blender's MAIN THREAD with the `bpy` module already "
    'available in its globals (`__name__` is "__main__"). This is NOT a shell: it '
    "cannot run external commands such as git or pip, and no state persists "
    "between calls.\n"
    "\n"
    "Use the structured tools first: apply_scene_changes for objects, transforms, "
    "modifiers, materials and their colors, lights, cameras and new primitives; "
    "edit_mesh_objects, edit_node_graph, edit_keyframes, edit_scene_data and "
    "edit_scene_settings for the rest. Use run_python only for what they cannot do.\n"
    "\n"
    "Keep snippets SHORT and NON-BLOCKING. Never start modal operators, infinite "
    "or long-running loops, blocking renders, or anything that waits for user "
    "input: the snippet freezes the entire Blender UI while it runs, and once "
    "submitted it CANNOT be interrupted - a timeout only stops waiting, not the "
    "code itself; output of code that outlives the wait is reported later in the "
    "conversation. Think carefully before mutating scene data or preferences; "
    "changes apply to the user's live session immediately. Prefer small "
    "read-only inspections first.\n"
    "\n"
    "To return structured data, assign a JSON-serialisable value (typically a "
    "dict) to the variable `result` instead of printing it; it is returned in a "
    "`[result]` section. Blender vectors/matrices become lists and datablocks "
    "become their names.\n"
    "\n"
    "New data gets Blender's standard English names while the snippet runs. "
    "Blender 4 and 5 API notes: find nodes by type (node.type == "
    '"BSDF_PRINCIPLED"), not by name; Principled BSDF inputs are "Base Color", '
    '"Metallic", "Roughness", "Alpha", "Emission Color", "Emission Strength", '
    '"Specular IOR Level", "Transmission Weight", "Coat Weight", "Subsurface Weight"; '
    "materials always have nodes (do not set use_nodes) and transparency uses "
    'material.surface_render_method = "BLENDED"; mesh.use_auto_smooth is gone '
    "(use bpy.ops.object.shade_auto_smooth()); node group sockets are created "
    "with node_group.interface.new_socket(name, in_out=\"INPUT\", socket_type=...); "
    "operators take a context override only through bpy.context.temp_override(...); "
    'the EEVEE engine id is "BLENDER_EEVEE"; the bgl module is gone (use gpu).'
)

_RELOAD_ADDON_DESCRIPTION = (
    "Reload an installed Blender add-on by module name: disable it, purge its "
    "modules from sys.modules, then re-enable it. Use this after editing an "
    "add-on's source files on disk so the running Blender picks up the new code. "
    "Runs on Blender's main thread and reports the result with elapsed time. "
    "Reloading this agent's own host add-on is always refused, because disabling "
    "it would terminate the agent itself. Use `list_addons` to look up exact "
    "module names."
)

_LIST_ADDONS_DESCRIPTION = (
    "List installed Blender add-ons, one per line, formatted as "
    "`module_name  [enabled|disabled]  <display name>`. Read-only; use it to "
    "find exact module names before calling `reload_addon`."
)


class BlenderDevTools:
    """run_python / reload_addon / list_addons 三个 Blender 内开发工具。"""

    def __init__(
        self,
        workspace_for: Callable[[object], WorkspaceLike | None],
        approval: ApprovalCallable | None = None,
        dispatcher: Dispatcher | None = None,
    ) -> None:
        """构造工具 Provider。

        workspace_for: 会话 -> WorkspaceLike 的解析器 (由集成阶段注入)。
            当前三个工具都不依赖 workspace 路径, 返回 None 时 run_python /
            reload_addon 仍然可用; 将来可能收紧为 "无 workspace 的会话
            拒绝执行编码类工具"。
        approval: 审批回调, None 表示直接放行。
        dispatcher: 把闭包调度到 Blender 主线程执行的注入点; None 时使用
            src/timer.py 的 Timer 队列 (惰性导入)。测试注入同步 dispatcher。
        """
        self._workspace_for = workspace_for
        self._approval = approval
        self._runner = MainThreadRunner(dispatcher)

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name in (RUN_PYTHON_TOOL, RELOAD_ADDON_TOOL, LIST_ADDONS_TOOL)

    def get_openai_tools(self, _session: object) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": RUN_PYTHON_TOOL,
                    "description": _RUN_PYTHON_DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {
                                "type": "string",
                                "description": (
                                    "Python source code to execute in Blender."
                                ),
                            },
                            "timeout_ms": {
                                "type": "number",
                                "description": (
                                    "Milliseconds to wait for completion. Default "
                                    f"{_DEFAULT_RUN_TIMEOUT_MS}, capped at "
                                    f"{_MAX_RUN_TIMEOUT_MS}. On timeout the "
                                    "snippet may still be running; it cannot be "
                                    "aborted."
                                ),
                            },
                        },
                        "required": ["code"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": RELOAD_ADDON_TOOL,
                    "description": _RELOAD_ADDON_DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "module": {
                                "type": "string",
                                "description": (
                                    "Exact add-on module name as reported by "
                                    "list_addons."
                                ),
                            },
                        },
                        "required": ["module"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": LIST_ADDONS_TOOL,
                    "description": _LIST_ADDONS_DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "enabled_only": {
                                "type": "boolean",
                                "description": (
                                    "When true, list only enabled add-ons. "
                                    "Default false."
                                ),
                            },
                        },
                        "required": [],
                        "additionalProperties": False,
                    },
                },
            },
        ]

    def call(
        self,
        session: object,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            return MCPToolResult(
                f"Invalid tool arguments (not JSON): {exc}",
                is_error=True,
            )
        if not isinstance(arguments, dict):
            return MCPToolResult(
                "Invalid tool arguments: expected a JSON object",
                is_error=True,
            )
        if tool_name == RUN_PYTHON_TOOL:
            return self._run_python(arguments, cancel, timeout)
        if tool_name == RELOAD_ADDON_TOOL:
            return self._reload_addon(arguments, cancel, timeout)
        if tool_name == LIST_ADDONS_TOOL:
            return self._list_addons(arguments, cancel, timeout)
        return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)

    # ------------------------------------------------------------------ 工具实现

    def _run_python(
        self,
        arguments: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult:
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            return MCPToolResult("code must be a non-empty string", is_error=True)
        raw_timeout_ms = arguments.get("timeout_ms", _DEFAULT_RUN_TIMEOUT_MS)
        if (
            isinstance(raw_timeout_ms, bool)
            or not isinstance(raw_timeout_ms, (int, float))
            or raw_timeout_ms <= 0
        ):
            return MCPToolResult(
                "timeout_ms must be a positive number of milliseconds",
                is_error=True,
            )
        timeout_ms = min(float(raw_timeout_ms), float(_MAX_RUN_TIMEOUT_MS))

        denied = self._request_approval(
            {
                "action": "python.run",
                "title": "Run Python in Blender",
                "detail": code[:_APPROVAL_DETAIL_CHARS],
                "diff": None,
            },
            cancel,
            timeout,
        )
        if denied is not None:
            return denied

        marker = call_start_marker()

        def task() -> dict:
            import bpy  # 惰性: 仅在主线程真正执行时导入

            stdout_io = io.StringIO()
            stderr_io = io.StringIO()
            payload: dict = {"traceback": None, "result": None}
            if marker is not None and not marker():
                return dict(payload, traceback=NOT_RECORDED, stdout="", stderr="")
            # 预置 result = None: 代码给它赋值即返回结构化数据 (对齐官方
            # execute_blender_code 的约定); 未赋值时输出与以往完全一致。
            exec_globals: dict[str, object] = {
                "__name__": "__main__",
                "bpy": bpy,
                "result": None,
            }
            try:
                # New data keeps its standard names, so lookups such as nodes["Principled BSDF"] work.
                with redirect_stdout(stdout_io), redirect_stderr(stderr_io), \
                        standard_data_names(bpy.context.preferences):
                    exec(compile(code, "<agent_python>", "exec"), exec_globals)
            except BaseException:
                # 捕获 BaseException: 代码里的 sys.exit()/KeyboardInterrupt 若
                # 泄漏给 bpy timer 回调, 可能直接终止 Blender。
                payload["traceback"] = traceback.format_exc()
            payload["stdout"] = stdout_io.getvalue()
            payload["stderr"] = stderr_io.getvalue()
            result_value = exec_globals.get("result")
            if result_value is not None:
                # bpy 结构的 JSON 化必须在主线程完成 (会读 bl_rna / name)。
                payload["result"] = json.dumps(
                    to_jsonable(result_value),
                    ensure_ascii=False,
                )
            return payload

        receiver = late_result_receiver()

        def late(status: str, payload: dict | str | None) -> None:
            # Main thread, after this call already returned "still running".
            if receiver is None:
                return
            if status == STATUS_DONE and isinstance(payload, dict):
                result = _python_result(payload)
                receiver(result.text, result.is_error)
            else:
                receiver(f"Internal error while executing code on the main thread:\n{payload}", True)

        status, payload = self._run_on_main_thread(task, cancel, timeout_ms / 1000.0, on_late=late)
        if status == STATUS_CANCELLED:
            return MCPToolResult(
                "Cancelled before the code reached the Blender main thread; it did not run.",
                is_error=True,
            )
        if status == STATUS_TIMEOUT:
            return MCPToolResult(
                f"Timed out after {timeout_ms:.0f} ms waiting for the busy Blender main "
                "thread; the code did not run and will not run later.",
                is_error=True,
            )
        if status == STATUS_STILL_RUNNING:
            report_still_running()
            return MCPToolResult(
                f"The code is still running on the Blender main thread after {timeout_ms:.0f} ms "
                "and cannot be interrupted; its result is unknown. Do not run it again: its "
                "output will be added to this conversation when it finishes."
            )
        if status == STATUS_ERROR:
            return MCPToolResult(
                f"Internal error while executing code on the main thread:\n{payload}",
                is_error=True,
            )
        assert isinstance(payload, dict)
        return _python_result(payload)

    def _reload_addon(
        self,
        arguments: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult:
        module = arguments.get("module")
        if not isinstance(module, str) or not module.strip():
            return MCPToolResult("module must be a non-empty string", is_error=True)
        module = module.strip()

        # 自我保护第一层 (按包名): 重载宿主插件会把正在运行的 Agent 一起卸载。
        own_top = _own_top_package()
        if own_top and (module == own_top or module.startswith(own_top + ".")):
            return MCPToolResult(
                f"Refusing to reload '{module}': it is this agent's own host "
                f"add-on ('{own_top}'). Disabling it would terminate the agent "
                "itself.",
                is_error=True,
            )

        denied = self._request_approval(
            {
                "action": "addon.reload",
                "title": "Reload Blender Add-on",
                "detail": (
                    f"Disable add-on '{module}', purge its modules from "
                    "sys.modules, then re-enable it."
                ),
                "diff": None,
            },
            cancel,
            timeout,
        )
        if denied is not None:
            return denied

        own_dir = _own_addon_dir()

        def task() -> dict:
            import addon_utils  # 惰性: 仅在主线程真正执行时导入

            started = time.perf_counter()
            payload: dict = {"module": module, "reloaded": False}
            target = None
            for installed in addon_utils.modules():
                if getattr(installed, "__name__", None) == module:
                    target = installed
                    break
            if target is None:
                payload["error"] = (
                    f"Add-on '{module}' is not installed. Use list_addons to "
                    "see available module names."
                )
                return payload
            # 自我保护第二层 (按文件路径): 覆盖包名与目录名不一致的安装形态。
            module_file = getattr(target, "__file__", None)
            if own_dir is not None and module_file:
                try:
                    inside_self = Path(module_file).resolve().is_relative_to(own_dir)
                except OSError:
                    inside_self = False
                if inside_self:
                    payload["error"] = (
                        f"Refusing to reload '{module}': its files live inside "
                        f"this agent's host add-on directory ({own_dir}). "
                        "Reloading it would terminate the agent itself."
                    )
                    return payload
            # disable 失败也继续清模块并 enable: 宁可尝试恢复插件, 也不要把它
            # 留在 "半禁用 + 旧模块仍驻留" 的状态。
            try:
                addon_utils.disable(module, default_set=False)
            except Exception:
                payload["disable_error"] = traceback.format_exc()
            prefix = module + "."
            purged = [
                name
                for name in list(sys.modules)
                if name == module or name.startswith(prefix)
            ]
            for name in purged:
                sys.modules.pop(name, None)
            payload["purged_modules"] = len(purged)
            try:
                enabled = addon_utils.enable(
                    module,
                    default_set=False,
                    persistent=True,
                )
            except Exception:
                payload["enable_error"] = traceback.format_exc()
                enabled = None
            payload["reloaded"] = enabled is not None
            payload["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
            return payload

        wait_seconds = _DEFAULT_WAIT_SECONDS if timeout is None else max(0.0, float(timeout))
        receiver = late_result_receiver()

        def late(status: str, payload: dict | str | None) -> None:
            if receiver is None:
                return
            if status == STATUS_DONE and isinstance(payload, dict):
                result = _reload_result(module, payload)
                receiver(result.text, result.is_error)
            else:
                receiver(f"Internal error while reloading add-on:\n{payload}", True)

        status, payload = self._run_on_main_thread(task, cancel, wait_seconds, on_late=late)
        if status == STATUS_CANCELLED:
            return MCPToolResult(
                f"Cancelled before the reload of '{module}' reached the Blender main thread; "
                "it did not run.",
                is_error=True,
            )
        if status == STATUS_TIMEOUT:
            return MCPToolResult(
                f"Timed out after {wait_seconds:.0f} s waiting for the busy Blender main "
                f"thread; the reload of '{module}' did not run and will not run later.",
                is_error=True,
            )
        if status == STATUS_STILL_RUNNING:
            report_still_running()
            return MCPToolResult(
                f"The reload of '{module}' is still running on the Blender main thread after "
                f"{wait_seconds:.0f} s; the add-on may currently be disabled. Do not reload it "
                "again: the result will be added to this conversation when it finishes."
            )
        if status == STATUS_ERROR:
            return MCPToolResult(
                f"Internal error while reloading add-on:\n{payload}",
                is_error=True,
            )
        assert isinstance(payload, dict)
        return _reload_result(module, payload)

    def _list_addons(
        self,
        arguments: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult:
        enabled_only = arguments.get("enabled_only", False)
        if not isinstance(enabled_only, bool):
            return MCPToolResult("enabled_only must be a boolean", is_error=True)

        def task() -> dict:
            import addon_utils  # 惰性: 仅在主线程真正执行时导入
            import bpy

            enabled_modules = {
                addon.module for addon in bpy.context.preferences.addons
            }
            lines: list[str] = []
            for installed in addon_utils.modules():
                name = getattr(installed, "__name__", "")
                is_enabled = name in enabled_modules
                if enabled_only and not is_enabled:
                    continue
                bl_info = getattr(installed, "bl_info", None) or {}
                display = str(bl_info.get("name", ""))
                state = "enabled" if is_enabled else "disabled"
                lines.append(f"{name}  [{state}]  {display}".rstrip())
            return {"lines": lines}

        wait_seconds = _DEFAULT_WAIT_SECONDS if timeout is None else max(0.0, float(timeout))
        status, payload = self._run_on_main_thread(task, cancel, wait_seconds)
        if status == STATUS_CANCELLED:
            return MCPToolResult(
                "Cancelled while waiting for the Blender main thread.",
                is_error=True,
            )
        if status in (STATUS_TIMEOUT, STATUS_STILL_RUNNING):
            return MCPToolResult(
                f"Timed out after {wait_seconds:.0f} s waiting for the Blender "
                "main thread. Listing add-ons is read-only; call list_addons again later.",
                is_error=True,
            )
        if status == STATUS_ERROR:
            return MCPToolResult(
                f"Internal error while listing add-ons:\n{payload}",
                is_error=True,
            )
        assert isinstance(payload, dict)
        lines = payload["lines"]
        if len(lines) > _LIST_ADDONS_CAP_LINES:
            omitted = len(lines) - _LIST_ADDONS_CAP_LINES
            lines = lines[:_LIST_ADDONS_CAP_LINES]
            lines.append(f"... ({omitted} more add-ons omitted)")
        return MCPToolResult("\n".join(lines) if lines else "(no add-ons found)")

    # ------------------------------------------------------------------ 基础设施

    def _request_approval(
        self,
        request: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult | None:
        """返回 None 表示放行; 拒绝/超时返回 is_error 结果。"""
        if self._approval is None:
            return None
        approval_timeout = _APPROVAL_TIMEOUT_SECONDS
        if timeout is not None:
            approval_timeout = min(approval_timeout, max(0.0, float(timeout)))
        try:
            self._approval(request, cancel, approval_timeout)
        except RuntimeError as exc:
            return MCPToolResult(str(exc), is_error=True)
        return None

    def _run_on_main_thread(
        self,
        task: Callable[[], dict],
        cancel: threading.Event,
        timeout_seconds: float,
        *,
        on_late: Callable[[str, dict | str | None], None] | None = None,
    ) -> tuple[str, dict | str | None]:
        """把 task 调度到主线程并等待完成 (委托 MainThreadRunner)。

        返回 (status, payload): status 为 "done"/"error"/"timeout"/"cancelled"/
        "still_running"; payload 在 done 时是 task 的返回值, error 时是 traceback
        文本。task 约定自行捕获业务异常, 这里的 error 只兜底意外崩溃。已开始的
        task 停止等待后仍会跑完, 结果交给 ``on_late``。
        """
        return self._runner.run(task, cancel, timeout_seconds, on_late=on_late)


def _python_result(payload: dict) -> MCPToolResult:
    text = _render_run_output(
        payload["traceback"],
        payload["stdout"],
        payload["stderr"],
        payload["result"],
    )
    return MCPToolResult(text, is_error=payload["traceback"] is not None)


def _reload_result(module: str, payload: dict) -> MCPToolResult:
    if "error" in payload:
        return MCPToolResult(payload["error"], is_error=True)
    payload_json = json.dumps(payload, ensure_ascii=False)
    if payload["reloaded"]:
        return MCPToolResult(payload_json)
    return MCPToolResult(
        f"Failed to reload add-on '{module}'.\n{payload_json}",
        is_error=True,
    )


def _render_run_output(
    traceback_text: str | None,
    stdout: str,
    stderr: str,
    result_json: str | None = None,
) -> str:
    sections: list[str] = []
    if traceback_text:
        sections.append(traceback_text.rstrip("\n"))
    if stdout:
        sections.append("[stdout]\n" + stdout.rstrip("\n"))
    if stderr:
        sections.append("[stderr]\n" + stderr.rstrip("\n"))
    if result_json is not None:
        sections.append("[result]\n" + result_json)
    if not sections:
        return "(no output)"
    text = "\n\n".join(sections)
    if len(text) > _OUTPUT_CAP_CHARS:
        text = text[:_OUTPUT_CAP_CHARS] + (
            f"\n... (output truncated at {_OUTPUT_CAP_CHARS} characters)"
        )
    return text


__all__ = [
    "BlenderDevTools",
    "WorkspaceLike",
    "ApprovalCallable",
    "RUN_PYTHON_TOOL",
    "RELOAD_ADDON_TOOL",
    "LIST_ADDONS_TOOL",
]
