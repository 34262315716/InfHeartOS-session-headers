"""Computer Use 工具: 经 cua-driver 原生工具契约控制桌面。

依赖 `cua_driver`(pip 包 cua-driver): 可选依赖, 由用户在偏好设置 Agent 页
按需安装, 因此本模块对它一律惰性导入(函数体内), 与 blender_dev_tools 对
bpy 的处理一致 —— 模块本体可在未安装 cua-driver 的环境下被直载/单测。

设计(对齐 cua-driver 0.20.0 原生契约, 见 `cua-driver dump-docs`):
- 类型化 SDK 仅负责 runtime/会话生命周期(创建受信会话、start_session 声明
  capture_scope、close); 全部观察与动作统一走 session.call_tool(原生工具名,
  JSON)。参数按原生 schema 透传, 校验交给 driver —— 它返回带 code 的结构化
  错误, 比本地复刻校验更不易漂移。
- 双会话: desktop 会话承载主屏观察与无寻址动作(注入 scope="desktop");
  window 会话承载应用/窗口枚举、窗口快照与窗口寻址动作。element_token/
  element_index 缓存按 runtime 隔离, 快照与后续 AX 动作必须共用 window 会话。
- 结构化结果(code/effect/escalation/retry_from_character)被解析为
  "[recovery] ..." 提示附加在输出文本后, 引导模型走确定性的恢复分支
  (只重发剩余后缀、按建议升级 delivery_mode、疑似无效时先重新观察)。
- 未安装 cua_driver 时 get_openai_tools 返回空列表, 工具对模型不可见。
- macOS 首次使用时探测/申请辅助功能与录屏权限, TCC 归属 Blender 进程。
- 参数/业务错误一律返回 is_error=True 的 MCPToolResult, 不向上抛异常。
- 可见性: 观察与操作都在视口留下标记(agent/visibility/presence.py); 会移动用户
  真实鼠标的操作先倒数, Esc/停止即中断本轮控制; 动作结果首行写明目标
  ("[target] 应用 · “按钮”"); driver 自带的 Agent 光标层在会话启动时打开。
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from collections.abc import Coroutine
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..mcp import MCPImage, MCPToolResult
from ..visibility.actions import TARGET_RECEIPT
from ..visibility.presence import COUNTDOWN_SECONDS, PRESENCE, ControlTarget
from .computer_targets import TargetCache
from ....utils.computer_use_deps import get_cua_component_manager

if TYPE_CHECKING:
    from cua_driver import CuaDriverSession, ToolResult

    from .blender_dev_tools import ApprovalCallable

COMPUTER_STATE_TOOL = "computer_state"
COMPUTER_APPS_TOOL = "computer_apps"
COMPUTER_WINDOWS_TOOL = "computer_windows"
COMPUTER_LAUNCH_APP_TOOL = "computer_launch_app"
COMPUTER_WINDOW_STATE_TOOL = "computer_window_state"
COMPUTER_CLICK_TOOL = "computer_click"
COMPUTER_TYPE_TOOL = "computer_type"
COMPUTER_KEY_TOOL = "computer_key"
COMPUTER_SET_VALUE_TOOL = "computer_set_value"
COMPUTER_SCROLL_TOOL = "computer_scroll"
COMPUTER_DRAG_TOOL = "computer_drag"
COMPUTER_MOVE_TOOL = "computer_move"

# 模型工具名 → cua-driver 原生工具名(0.20.0 契约)。
_RAW_TOOL_NAMES = {
    COMPUTER_STATE_TOOL: "get_desktop_state",
    COMPUTER_APPS_TOOL: "list_apps",
    COMPUTER_WINDOWS_TOOL: "list_windows",
    COMPUTER_LAUNCH_APP_TOOL: "launch_app",
    COMPUTER_WINDOW_STATE_TOOL: "get_window_state",
    COMPUTER_CLICK_TOOL: "click",
    COMPUTER_TYPE_TOOL: "type_text",
    COMPUTER_KEY_TOOL: "press_key",
    COMPUTER_SET_VALUE_TOOL: "set_value",
    COMPUTER_SCROLL_TOOL: "scroll",
    COMPUTER_DRAG_TOOL: "drag",
    COMPUTER_MOVE_TOOL: "move_cursor",
}

COMPUTER_TOOL_NAMES = tuple(_RAW_TOOL_NAMES)

_OBSERVE_TOOL_NAMES = (
    COMPUTER_STATE_TOOL,
    COMPUTER_APPS_TOOL,
    COMPUTER_WINDOWS_TOOL,
    COMPUTER_WINDOW_STATE_TOOL,
)

# 固定路由到 window 会话的工具: 枚举/启动/快照/AX 写值都属于窗口工作流,
# 且 element 缓存必须与后续 AX 动作同 runtime。
_WINDOW_ROUTED_TOOLS = (
    COMPUTER_APPS_TOOL,
    COMPUTER_WINDOWS_TOOL,
    COMPUTER_LAUNCH_APP_TOOL,
    COMPUTER_WINDOW_STATE_TOOL,
    COMPUTER_SET_VALUE_TOOL,
)

# 固定路由到 desktop 会话的工具。move_cursor 原生契约不接受窗口寻址。
_DESKTOP_ROUTED_TOOLS = (
    COMPUTER_STATE_TOOL,
    COMPUTER_MOVE_TOOL,
)

# 走 desktop 会话时需要注入 scope="desktop" 的动作工具。
_SCOPED_ACTION_TOOLS = (
    COMPUTER_CLICK_TOOL,
    COMPUTER_TYPE_TOOL,
    COMPUTER_KEY_TOOL,
    COMPUTER_SCROLL_TOOL,
    COMPUTER_DRAG_TOOL,
    COMPUTER_MOVE_TOOL,
)

# 出现任意一个即视为窗口寻址(element_index 可为 0, 必须用 is not None 判断)。
_WINDOW_ADDRESS_KEYS = (
    "pid",
    "window_id",
    "element_token",
    "element_index",
    "snapshot_id",
)

# 元素定位键: computer_type 带任一键时丢弃 x/y。
_ELEMENT_KEYS = ("element_token", "element_index", "snapshot_id")

_CUA_IMPORT_NAME = "cua_driver"
_PUBLIC_DESKTOP_SESSION = "blender-ai-studio-agent"
_PUBLIC_WINDOW_SESSION = "blender-ai-studio-agent-window"
_SESSION_TTL_SECONDS = 3600
_SESSION_IDLE_TTL_SECONDS = 900
_DEFAULT_ACTION_TIMEOUT_SECONDS = 60.0
_APPROVAL_TIMEOUT_SECONDS = 120.0
_APPROVAL_DETAIL_CHARS = 500
_TEXT_CAP_CHARS = 60_000

_STOPPED_MESSAGE = (
    "The user stopped computer control (Esc or Stop in Blender). Do not retry "
    "computer actions in this run; explain what you were about to do instead."
)
_PREVIEW_DIRECTORY = "infheartos-computer-previews"

_MACOS_PERMISSION_HINT = (
    "cua-driver is missing required macOS permissions. Ask the user to grant "
    "BOTH 'Accessibility' and 'Screen Recording' to Blender in System Settings "
    "> Privacy & Security, then restart Blender and try again."
)

_ELEMENT_NOTE = (
    "PREFER element_token addressing (from computer_window_state) over pixel "
    "coordinates: it works on backgrounded/minimized/off-Space windows and "
    "identifies exactly one snapshot element. Use window-local x/y only for "
    "canvas/video/WebGL/custom-drawn surfaces with no AX tree (e.g. Blender). "
    "Without any of pid/window_id/element_token, x/y are desktop points on "
    "the PRIMARY display (top-left origin), matching computer_state geometry."
)

_STATE_DESCRIPTION = (
    "Observe the desktop: capture a screenshot plus the current desktop state "
    "(windows, apps, geometry). Covers the PRIMARY display only; for a "
    "specific window (any display) use computer_window_state instead. ALWAYS "
    "observe before the first action, and re-observe after acting to verify."
)

_APPS_DESCRIPTION = (
    "List installed and running applications (pid, bundle_id, name, running). "
    "App-level discovery only - it does NOT return window ids. Use "
    "computer_windows or computer_launch_app to obtain window_id values."
)

_WINDOWS_DESCRIPTION = (
    "List top-level windows across all displays and Spaces, including "
    "minimized/off-screen ones: window_id, pid, app_name, title, bounds, "
    "z_index, is_on_screen. Copy pid + window_id exactly into "
    "computer_window_state and action tools; never invent ids or use 0."
)

_LAUNCH_APP_DESCRIPTION = (
    "Launch a macOS app IN THE BACKGROUND (it does not come to the "
    "foreground) and return its pid plus a windows array. Idempotent: if the "
    "app is already running it returns the existing pid. Prefer bundle_id "
    "(unambiguous); fall back to name. This is the fastest way to get a "
    "pid + window_id pair for window addressing."
)

_WINDOW_STATE_DESCRIPTION = (
    "Snapshot one window by pid + window_id: accessibility tree (structured "
    "elements array with element_token/element_index/role/label/value/frame "
    "plus a markdown rendering) and a screenshot. Works for windows on ANY "
    "display, minimized or backgrounded. INVARIANT: re-snapshot once per "
    "turn before element-addressed actions - tokens and indices are replaced "
    "by the next snapshot of the same window. Coordinates in the result are "
    "window-local screenshot pixels."
)

_CLICK_DESCRIPTION = (
    "Click. Element path (element_token, or element_index+snapshot_id) "
    "performs the AX action without moving the cursor; pixel path (x/y "
    "window-local with pid+window_id, or desktop x/y with no target) "
    "synthesizes mouse events. button left/right/middle; count for "
    "double/triple (pixel path). " + _ELEMENT_NOTE
)

_TYPE_DESCRIPTION = (
    "Type text into the target. With element addressing, writes directly "
    "into that field via AX; without it, types into the pid's focused "
    "element (or the frontmost app when no pid is given). Falls back to "
    "per-character CGEvent synthesis for Chromium/Electron inputs (delay_ms "
    "controls pacing). Special keys (return/tab/escape) go through "
    "computer_key, not the text. " + _ELEMENT_NOTE
)

_KEY_DESCRIPTION = (
    "Press and release a single key, optionally with modifiers (cmd, ctrl, "
    "alt, shift). Key names: return, tab, escape, space, delete, "
    "up/down/left/right, or a character key. With element addressing it "
    "focuses that element first. Background delivery by default; "
    "delivery_mode='foreground' (requires window_id) briefly fronts the "
    "window for renderer-focus-sensitive commits."
)

_SET_VALUE_DESCRIPTION = (
    "Set a UI element's whole value directly via AX: text fields, sliders, "
    "steppers, date pickers, and popup/select dropdowns (matches the option "
    "by title, without opening the menu). The most reliable write for "
    "native controls and for minimized windows where keyboard commits fail. "
    "For free-form typing into web inputs prefer computer_type."
)

_SCROLL_DESCRIPTION = (
    "Scroll. With a target (element or window-local x/y) synthesizes real "
    "wheel events at that point - the only way to scroll nested "
    "overflow:auto regions. With only pid + direction, synthesizes "
    "PageUp/PageDown (by='page') or arrow keys (by='line') into the focused "
    "region. amount = wheel notches or key repeats (default 3). "
    + _ELEMENT_NOTE
)

_DRAG_DESCRIPTION = (
    "Press, drag and release the mouse from one coordinate to another. "
    "With pid + window_id, coordinates are window-local; without a target, "
    "desktop coordinates on the primary display. Use duration_ms for "
    "precise drags in canvas-style UIs."
)

_MOVE_DESCRIPTION = (
    "Move the user's REAL pointer to a desktop coordinate on the PRIMARY "
    "display without clicking (desktop scope; no window target). Use it only "
    "when a hover is required: the user sees a countdown first and can stop "
    "control with Esc."
)


def _cua_driver_available() -> bool:
    # Discovery is owned by the component service; drawing/tool enumeration
    # never loads native code or performs OS permission requests.
    return get_cua_component_manager().snapshot()["state"] in {"ready", "permissions"}


def _window_ref_properties() -> dict:
    return {
        "pid": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "Target app's process id (from computer_windows / "
                "computer_launch_app / computer_apps)."
            ),
        },
        "window_id": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "Window id copied exactly from computer_windows or "
                "computer_launch_app. Never an array index, never 0."
            ),
        },
    }


def _element_target_properties() -> dict:
    return {
        "element_token": {
            "type": "string",
            "description": (
                "Opaque per-snapshot element handle from "
                "computer_window_state elements[].element_token. Preferred "
                "addressing. Stale once a newer snapshot of the same window "
                "exists - re-snapshot every turn."
            ),
        },
        "element_index": {
            "type": "integer",
            "minimum": 0,
            "description": (
                "Element index from the LAST computer_window_state snapshot. "
                "Must be paired with snapshot_id."
            ),
        },
        "snapshot_id": {
            "type": "string",
            "description": (
                "Snapshot handle from computer_window_state. Required when "
                "targeting by element_index; stale snapshots fail closed."
            ),
        },
    }


def _pixel_properties(x_desc: str, y_desc: str) -> dict:
    return {
        "x": {"type": "number", "description": x_desc},
        "y": {"type": "number", "description": y_desc},
    }


def _delivery_mode_property() -> dict:
    return {
        "delivery_mode": {
            "type": "string",
            "enum": ["background", "foreground"],
            "description": (
                "Default 'background' (no focus steal). Use 'foreground' "
                "ONLY after the driver recommends it (escalation in a "
                "previous result) or a verified no-op: it briefly fronts "
                "the exact window, acts, then restores the prior frontmost. "
                "Requires window_id."
            ),
        },
    }


def _function_schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


@runtime_checkable
class _RunIdentity(Protocol):
    """Whose conversation an action belongs to, and when its run began (wall time)."""

    id: str
    root_session_id: str
    started_at: float | None


class ComputerTools:
    """computer_* 桌面控制工具 Provider(cua-driver 原生契约直通)。"""

    def __init__(self, approval: "ApprovalCallable | None" = None) -> None:
        """approval: 审批回调, 与 BlenderDevTools 相同契约; None 表示直接放行。"""
        self._approval = approval
        self._lock = threading.Lock()
        self._desktop_session: "CuaDriverSession | None" = None
        self._window_session: "CuaDriverSession | None" = None
        # Names and geometry the driver reported, so actions can say what they act on.
        self._targets = TargetCache()
        # Why the driver's own agent cursor could not be shown, for diagnostics.
        self.cursor_overlay_error = ""

    # ------------------------------------------------------------------ 路由契约

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name in COMPUTER_TOOL_NAMES

    def _available(self) -> bool:
        return _cua_driver_available()

    def get_openai_tools(self, _session: object) -> list[dict]:
        if not self._available():
            return []
        return [
            _function_schema(
                COMPUTER_STATE_TOOL,
                _STATE_DESCRIPTION,
                {},
                [],
            ),
            _function_schema(
                COMPUTER_APPS_TOOL,
                _APPS_DESCRIPTION,
                {},
                [],
            ),
            _function_schema(
                COMPUTER_WINDOWS_TOOL,
                _WINDOWS_DESCRIPTION,
                {
                    "pid": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "Optional pid filter. Omit to list all windows."
                        ),
                    },
                    "on_screen_only": {
                        "type": "boolean",
                        "description": (
                            "When true, drop windows not on the current "
                            "Space. Default false."
                        ),
                    },
                },
                [],
            ),
            _function_schema(
                COMPUTER_LAUNCH_APP_TOOL,
                _LAUNCH_APP_DESCRIPTION,
                {
                    "bundle_id": {
                        "type": "string",
                        "description": (
                            "App bundle identifier, e.g. "
                            "com.apple.calculator. Preferred over name."
                        ),
                    },
                    "name": {
                        "type": "string",
                        "description": (
                            "App display name, e.g. 'Calculator'. Used only "
                            "when bundle_id is absent."
                        ),
                    },
                    "urls": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional open targets handed to the app (e.g. "
                            "a folder path for Finder, a URL for a browser)."
                        ),
                    },
                },
                [],
            ),
            _function_schema(
                COMPUTER_WINDOW_STATE_TOOL,
                _WINDOW_STATE_DESCRIPTION,
                {
                    **_window_ref_properties(),
                    "query": {
                        "type": "string",
                        "description": (
                            "Case-insensitive filter: return matching "
                            "actionable elements (plus ancestors) without "
                            "renumbering element_index values."
                        ),
                    },
                    "max_elements": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "Cap on AX nodes walked (default 2000). Lower "
                            "for Electron/web apps with huge trees."
                        ),
                    },
                },
                ["pid", "window_id"],
            ),
            _function_schema(
                COMPUTER_CLICK_TOOL,
                _CLICK_DESCRIPTION,
                {
                    **_element_target_properties(),
                    **_window_ref_properties(),
                    **_pixel_properties(
                        "X: window-local pixels with pid+window_id; "
                        "desktop points otherwise.",
                        "Y: window-local pixels with pid+window_id; "
                        "desktop points otherwise.",
                    ),
                    "button": {
                        "type": "string",
                        "enum": ["left", "right", "middle"],
                        "description": "Mouse button. Default left.",
                    },
                    "count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 3,
                        "description": (
                            "Click count (pixel path): 1 single, 2 double, "
                            "3 triple. Default 1."
                        ),
                    },
                    "action": {
                        "type": "string",
                        "enum": [
                            "press",
                            "show_menu",
                            "pick",
                            "confirm",
                            "cancel",
                            "open",
                        ],
                        "description": (
                            "AX action for the element path. Default press; "
                            "show_menu = context menu, pick = menu item."
                        ),
                    },
                    "modifier": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Modifier keys held during the click: cmd, "
                            "shift, alt, ctrl. Modified clicks require "
                            "delivery_mode='foreground'."
                        ),
                    },
                    **_delivery_mode_property(),
                },
                [],
            ),
            _function_schema(
                COMPUTER_TYPE_TOOL,
                _TYPE_DESCRIPTION,
                {
                    "text": {
                        "type": "string",
                        "description": "Text to insert.",
                    },
                    **_element_target_properties(),
                    **_window_ref_properties(),
                    **_pixel_properties(
                        "Optional X to pixel-focus the field before typing.",
                        "Optional Y to pixel-focus the field before typing.",
                    ),
                    "delay_ms": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "Milliseconds between characters on the CGEvent "
                            "fallback path (default 30). Ignored when AX "
                            "insertion succeeds."
                        ),
                    },
                    **_delivery_mode_property(),
                },
                ["text"],
            ),
            _function_schema(
                COMPUTER_KEY_TOOL,
                _KEY_DESCRIPTION,
                {
                    "key": {
                        "type": "string",
                        "description": (
                            'Key name, e.g. "return", "escape", "tab", '
                            '"delete", "space", "up"/"down"/"left"/"right", '
                            "or a character key."
                        ),
                    },
                    "modifiers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Modifier keys held while pressing: cmd, ctrl, "
                            "alt, shift."
                        ),
                    },
                    **_element_target_properties(),
                    **_window_ref_properties(),
                    **_delivery_mode_property(),
                },
                ["key"],
            ),
            _function_schema(
                COMPUTER_SET_VALUE_TOOL,
                _SET_VALUE_DESCRIPTION,
                {
                    "pid": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Target app's process id.",
                    },
                    "value": {
                        "type": "string",
                        "description": (
                            "New value; AX coerces it to the element's "
                            "native type. For dropdowns, the option title."
                        ),
                    },
                    **_element_target_properties(),
                    "window_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "Window id; must agree with the element handle."
                        ),
                    },
                },
                ["pid", "value"],
            ),
            _function_schema(
                COMPUTER_SCROLL_TOOL,
                _SCROLL_DESCRIPTION,
                {
                    "direction": {
                        "type": "string",
                        "enum": ["up", "down", "left", "right"],
                        "description": "Scroll direction.",
                    },
                    **_element_target_properties(),
                    **_window_ref_properties(),
                    **_pixel_properties(
                        "X of the point to wheel-scroll at (window-local "
                        "with pid+window_id, desktop otherwise).",
                        "Y of the point to wheel-scroll at (window-local "
                        "with pid+window_id, desktop otherwise).",
                    ),
                    "amount": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "Wheel notches (targeted path) or keystroke "
                            "repetitions (focused path). Default 3."
                        ),
                    },
                    "by": {
                        "type": "string",
                        "enum": ["line", "page"],
                        "description": (
                            "Keystroke-path granularity. Default line."
                        ),
                    },
                    **_delivery_mode_property(),
                },
                ["direction"],
            ),
            _function_schema(
                COMPUTER_DRAG_TOOL,
                _DRAG_DESCRIPTION,
                {
                    "from_x": {"type": "number", "description": "Drag start X."},
                    "from_y": {"type": "number", "description": "Drag start Y."},
                    "to_x": {"type": "number", "description": "Drag end X."},
                    "to_y": {"type": "number", "description": "Drag end Y."},
                    **_window_ref_properties(),
                    "duration_ms": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "Total drag duration in milliseconds. Use a "
                            "larger value for precise drags in canvas-style "
                            "UIs."
                        ),
                    },
                    **_delivery_mode_property(),
                },
                ["from_x", "from_y", "to_x", "to_y"],
            ),
            _function_schema(
                COMPUTER_MOVE_TOOL,
                _MOVE_DESCRIPTION,
                _pixel_properties(
                    "Desktop X on the primary display.",
                    "Desktop Y on the primary display.",
                ),
                ["x", "y"],
            ),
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
        if not self._available():
            return MCPToolResult(
                "Computer use is unavailable: the cua-driver package is not "
                "installed. Ask the user to install it in Preferences > Agent "
                "> Computer Use.",
                is_error=True,
            )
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

        observe = tool_name in _OBSERVE_TOOL_NAMES
        with self._lock:
            control = self._targets.describe(tool_name, arguments, own_pid=os.getpid())
        denied = self._request_approval(tool_name, arguments, cancel, timeout, None if observe else control)
        if denied is not None:
            return denied

        action_timeout = (
            _DEFAULT_ACTION_TIMEOUT_SECONDS
            if timeout is None
            else max(1.0, min(float(timeout), _DEFAULT_ACTION_TIMEOUT_SECONDS * 2))
        )
        # The viewport shows the visible conversation the action belongs to.
        session_id, run_started = "", 0.0
        if isinstance(session, _RunIdentity):
            session_id = str(session.root_session_id or session.id or "")
            run_started = float(session.started_at or 0.0)
        if observe:
            with self._lock:
                app = self._targets.app_name(arguments) if tool_name == COMPUTER_WINDOW_STATE_TOOL else ""
            mark = PRESENCE.begin("screen", session_id, control=ControlTarget(tool_name, app=app))
            try:
                with self._lock:
                    result = self._perform(tool_name, arguments, action_timeout)
            finally:
                PRESENCE.end(mark)
            return result
        if PRESENCE.control_cancelled(session_id, run_started):
            return MCPToolResult(_STOPPED_MESSAGE, is_error=True)
        mark = PRESENCE.begin("control", session_id, control=control)
        if control.takes_pointer and PRESENCE.needs_countdown(session_id):
            # The user's own pointer is about to move: show a countdown they can stop.
            if not PRESENCE.wait_countdown(mark, COUNTDOWN_SECONDS, cancel, run_started):
                PRESENCE.end(mark, ok=False)
                return MCPToolResult(_STOPPED_MESSAGE, is_error=True)
        ok = False
        try:
            # 动作串行化: 键鼠指令交错执行没有意义, 还会互相干扰。
            with self._lock:
                result = self._perform(tool_name, arguments, action_timeout)
            ok = not result.is_error
        finally:
            PRESENCE.end(mark, ok=ok)
        return self._with_receipt(result, control)

    @staticmethod
    def _with_receipt(result: MCPToolResult, control: ControlTarget) -> MCPToolResult:
        """Open the result with one line naming the target, for the user and the model."""
        label = f"“{control.label}”" if control.label and control.tool != "computer_launch_app" else control.label
        parts = [part for part in (control.app, label) if part]
        if not parts:
            return result
        text = TARGET_RECEIPT + " · ".join(parts) + "\n" + result.text
        return MCPToolResult(text, is_error=result.is_error, images=list(result.images))

    # ------------------------------------------------------------------ 审批

    def _request_approval(
        self,
        tool_name: str,
        arguments: dict,
        cancel: threading.Event,
        timeout: float | None,
        control: ControlTarget | None = None,
    ) -> MCPToolResult | None:
        if self._approval is None:
            return None
        if tool_name in _OBSERVE_TOOL_NAMES:
            action = "computer.observe"
            title = "Look at the screen"
        else:
            action = "computer.control"
            title = "Operate the computer"
        detail = json.dumps(
            {"tool": tool_name, "arguments": arguments},
            ensure_ascii=False,
        )[:_APPROVAL_DETAIL_CHARS]
        approval_timeout = _APPROVAL_TIMEOUT_SECONDS
        if timeout is not None:
            approval_timeout = min(approval_timeout, max(0.0, float(timeout)))
        request = {"action": action, "title": title, "detail": detail, "diff": None}
        if control is not None:
            # The card names the target and shows where it lands on the window's last screenshot.
            request["target"] = {"tool": control.tool, "label": control.label, "app": control.app,
                                 "moves_pointer": control.takes_pointer or control.blender}
            with self._lock:
                preview = self._targets.preview(tool_name, arguments)
            if preview is not None:
                request["preview_path"] = self._preview_file(preview[0], preview[1])
                request["marker"] = preview[2]
        try:
            self._approval(
                request,
                cancel,
                approval_timeout,
            )
        except RuntimeError as exc:
            return MCPToolResult(str(exc), is_error=True)
        return None

    # ------------------------------------------------------------------ 执行

    @staticmethod
    def _requires_window_session(tool_name: str, arguments: dict) -> bool:
        """窗口工作流与任何窗口寻址走 window 会话; 其余走 desktop 会话。"""
        if tool_name in _DESKTOP_ROUTED_TOOLS:
            return False
        if tool_name in _WINDOW_ROUTED_TOOLS:
            return True
        return any(
            arguments.get(key) is not None for key in _WINDOW_ADDRESS_KEYS
        )

    @staticmethod
    def _raw_arguments(
        tool_name: str,
        arguments: dict,
        window_scope: bool,
    ) -> dict:
        """原样透传模型参数(丢弃 null); desktop 会话的动作注入 scope。"""
        payload = {
            key: value for key, value in arguments.items() if value is not None
        }
        if tool_name == COMPUTER_TYPE_TOOL and any(key in payload for key in _ELEMENT_KEYS):
            # 元素定位优先: 多余的 x/y 会让 driver 拒绝调用; 元素过期时必须重新快照, 不能回放坐标。
            payload.pop("x", None)
            payload.pop("y", None)
        if not window_scope and tool_name in _SCOPED_ACTION_TOOLS:
            payload["scope"] = "desktop"
        return payload

    def _perform(
        self,
        tool_name: str,
        arguments: dict,
        action_timeout: float,
    ) -> MCPToolResult:
        raw_name = _RAW_TOOL_NAMES.get(tool_name)
        if raw_name is None:
            return MCPToolResult(
                f"Unknown internal tool: {tool_name}",
                is_error=True,
            )
        window_scope = self._requires_window_session(tool_name, arguments)
        try:
            session = self._ensure_session(window_scope)
        except Exception as exc:
            return MCPToolResult(
                f"Failed to start the computer-use driver: {exc}",
                is_error=True,
            )

        payload = self._raw_arguments(tool_name, arguments, window_scope)
        coro = session.call_tool(
            raw_name,
            json.dumps(payload, ensure_ascii=False),
        )
        try:
            result = self._run_async(coro, action_timeout)
            self._learn(tool_name, arguments, result)
        except TimeoutError:
            self._reset_session(window_scope)
            return MCPToolResult(
                f"Timed out after {action_timeout:.0f} s waiting for "
                f"{tool_name}. The action may or may not have been delivered; "
                "re-observe (computer_state / computer_window_state) before "
                "retrying anything that mutates state.",
                is_error=True,
            )
        except Exception as exc:
            # 会话可能过期/失效: 丢弃并对只读观察自动重试一次。
            self._reset_session(window_scope)
            if tool_name in _OBSERVE_TOOL_NAMES:
                return self._retry_observe_once(
                    tool_name,
                    raw_name,
                    payload,
                    window_scope,
                    action_timeout,
                    exc,
                )
            return MCPToolResult(
                f"{tool_name} failed: {exc}",
                is_error=True,
            )
        return self._to_mcp_result(result)

    def _retry_observe_once(
        self,
        tool_name: str,
        raw_name: str,
        payload: dict,
        window_scope: bool,
        action_timeout: float,
        first_error: Exception,
    ) -> MCPToolResult:
        try:
            session = self._ensure_session(window_scope)
            coro = session.call_tool(
                raw_name,
                json.dumps(payload, ensure_ascii=False),
            )
            result = self._run_async(coro, action_timeout)
            self._learn(tool_name, payload, result)
        except Exception as exc:
            self._reset_session(window_scope)
            return MCPToolResult(
                f"{tool_name} failed twice: first {first_error}; then {exc}",
                is_error=True,
            )
        return self._to_mcp_result(result)

    def _learn(self, tool_name: str, arguments: dict, result: "ToolResult") -> None:
        """Remember app, window and element names from a driver answer (caller holds the lock)."""
        try:
            structured = json.loads(result.structured_json) if result.structured_json else None
        except ValueError:
            structured = None
        images = [(image.data_base64, image.mime_type) for image in result.images]
        self._targets.observe(tool_name, arguments, structured if isinstance(structured, dict) else None, images)

    @staticmethod
    def _preview_file(image: str, mime: str) -> str:
        """Write a window screenshot for the approval card; returns its path ("" on failure)."""
        suffix = ".png" if mime == "image/png" else ".jpg" if mime in {"image/jpeg", "image/jpg"} else ""
        if not suffix:
            return ""
        try:
            data = base64.b64decode(image, validate=False)
            directory = Path(tempfile.gettempdir()) / _PREVIEW_DIRECTORY
            directory.mkdir(parents=True, exist_ok=True)
            # A new name per card: textures are cached by path.
            path = directory / (f"approval-{time.time_ns()}" + suffix)
            path.write_bytes(data)
            for old in sorted(directory.glob("approval-*"), key=lambda item: item.name)[:-4]:
                old.unlink(missing_ok=True)
        except (binascii.Error, OSError, ValueError):
            return ""
        return str(path)

    # ------------------------------------------------------------------ 会话

    def _ensure_session(self, window_scope: bool) -> "CuaDriverSession":
        """按作用域创建或复用受信会话; 调用方持有 self._lock。"""
        existing = self._window_session if window_scope else self._desktop_session
        if existing is not None:
            return existing
        cua_driver = get_cua_component_manager().load_driver()

        if sys.platform == "darwin":
            status = cua_driver.current_mac_os_permission_status()
            if not (status.accessibility and status.screen_recording):
                # 首次触发系统权限弹窗; TCC 将授权归属到 Blender 进程。
                status = cua_driver.request_mac_os_permissions()
            if not (status.accessibility and status.screen_recording):
                raise RuntimeError(_MACOS_PERMISSION_HINT)

        # 必须用 create_configured 显式声明授权上限, 否则 runtime 不启用
        # "trusted per-session mode delegation", create_trusted_session 会被拒。
        driver = cua_driver.CuaDriver.create_configured(
            cua_driver.ConfiguredDriverOptions(
                claude_code_compatibility=False,
                authorization=cua_driver.RuntimeAuthorizationOptions(
                    allowed_modes=[cua_driver.SessionPermissionMode.STANDARD],
                    compatibility_mode=cua_driver.SessionPermissionMode.STANDARD,
                    compatibility_capability_manifest_path=None,
                    compatibility_bounded_manifest_path=None,
                    unrestricted_acknowledged=False,
                    max_session_ttl_seconds=_SESSION_TTL_SECONDS,
                    max_idle_ttl_seconds=_SESSION_IDLE_TTL_SECONDS,
                ),
            )
        )
        session = cua_driver.create_trusted_session(
            driver,
            cua_driver.TrustedSessionOptions(
                public_session=(
                    _PUBLIC_WINDOW_SESSION
                    if window_scope
                    else _PUBLIC_DESKTOP_SESSION
                ),
                mode=cua_driver.SessionPermissionMode.STANDARD,
                ttl_seconds=_SESSION_TTL_SECONDS,
                idle_ttl_seconds=_SESSION_IDLE_TTL_SECONDS,
                capability_manifest_path=None,
                bounded_manifest_path=None,
            ),
        )
        capture_scope = (
            cua_driver.CaptureScope.WINDOW
            if window_scope
            else cua_driver.CaptureScope.DESKTOP
        )
        start_output = self._run_async(
            session.start_session(
                cua_driver.StartSessionInput(
                    session=None,
                    capture_scope=capture_scope,
                    cursor_theme=None,
                )
            ),
            _DEFAULT_ACTION_TIMEOUT_SECONDS,
        )
        state = start_output.state
        if not window_scope and not state.desktop_unlocked:
            # 会话仍停留在窗口级: 显式提升到桌面级作用域。
            self._run_async(
                session.escalate_session(
                    cua_driver.EscalateSessionInput(
                        session=state.session,
                        reason=cua_driver.EscalationReason.OTHER,
                        detail=(
                            "Agent requires full-desktop observation and "
                            "control across applications"
                        ),
                    )
                ),
                _DEFAULT_ACTION_TIMEOUT_SECONDS,
            )
        try:
            # Show the driver's own agent cursor so the user sees where actions land.
            # Optional: an embedded runtime without a window-server host cannot draw it.
            overlay = self._run_async(
                session.set_agent_cursor_enabled(
                    cua_driver.SetAgentCursorEnabledInput(session=state.session, enabled=True)
                ),
                10.0,
            )
            self.cursor_overlay_error = overlay.text if overlay.is_error else ""
        except Exception as exc:
            self.cursor_overlay_error = str(exc)
        if window_scope:
            self._window_session = session
        else:
            self._desktop_session = session
        return session

    def _reset_session(self, window_scope: bool) -> None:
        if window_scope:
            session = self._window_session
            self._window_session = None
        else:
            session = self._desktop_session
            self._desktop_session = None
        if session is None:
            return
        try:
            session.close()
        except Exception:
            pass  # close 幂等; 失效会话关闭失败可安全忽略

    @staticmethod
    def _run_async(
        coro: "Coroutine[object, object, object]",
        timeout_seconds: float,
    ) -> object:
        """在当前(Agent 工作)线程驱动 SDK 协程; 超时抛 TimeoutError。

        返回值由调用点决定: call_tool 返回 ToolResult, start_session 返回
        StartSessionOutput。
        """

        async def runner() -> object:
            return await asyncio.wait_for(coro, timeout=timeout_seconds)

        return asyncio.run(runner())

    # ------------------------------------------------------------------ 结果转换

    @staticmethod
    def _recovery_hint(structured: dict) -> str | None:
        """把 driver 的结构化裁决翻译成确定性的下一步提示。"""
        code = structured.get("code")
        if code == "type_text_incomplete":
            retry_from = structured.get("retry_from_character")
            delivered = structured.get("delivered_chars")
            requested = structured.get("requested_chars")
            if isinstance(retry_from, int):
                return (
                    f"Partial text delivery ({delivered} of {requested} "
                    "characters landed). Re-call computer_type with ONLY the "
                    f"remaining text starting at character index {retry_from}; "
                    "do not resend the delivered prefix."
                )
        if code == "window_scope_disabled":
            return (
                "The action carried a window target but ran desktop-scoped. "
                "Re-issue it with pid + window_id (or element_token) intact "
                "so it routes to the window session."
            )
        if code == "desktop_scope_disabled":
            return (
                "The action had no window target but ran window-scoped. "
                "Either add pid + window_id, or drop all targeting to use "
                "desktop coordinates."
            )
        escalation = structured.get("escalation")
        if isinstance(escalation, dict):
            recommended = escalation.get("recommended")
            if recommended == "foreground":
                return (
                    "Driver recommends re-calling this action with "
                    "delivery_mode='foreground' (requires window_id)."
                )
            if recommended == "px":
                return (
                    "Driver recommends the pixel path: click the target's "
                    "window-local x/y to establish focus, then retry."
                )
            if recommended == "page":
                return (
                    "Driver recommends driving the browser page content "
                    "directly instead of AX/pixel input."
                )
        if structured.get("effect") == "suspected_noop":
            return (
                "The action likely had NO effect. Re-observe the window "
                "(computer_window_state) before retrying; do not assume "
                "success."
            )
        return None

    @classmethod
    def _to_mcp_result(cls, result: "ToolResult") -> MCPToolResult:
        parts: list[str] = []
        if result.text:
            parts.append(result.text)
        structured: dict | None = None
        if result.structured_json:
            structured_part = result.structured_json
            try:
                decoded = json.loads(result.structured_json)
            except ValueError:
                decoded = None
            if isinstance(decoded, dict):
                structured = decoded
                if "tree_markdown" in decoded and result.text:
                    # 文本部分已含渲染后的 AX 树; 去重以免撑爆截断上限,
                    # elements/snapshot_id 等结构化字段完整保留。
                    compact = {
                        key: value
                        for key, value in decoded.items()
                        if key != "tree_markdown"
                    }
                    structured_part = json.dumps(compact, ensure_ascii=False)
            if structured_part != result.text:
                parts.append(structured_part)
        if result.is_error and result.error_code:
            parts.append(f"[error_code] {result.error_code}")
        if structured is not None:
            hint = cls._recovery_hint(structured)
            if hint:
                parts.append(f"[recovery] {hint}")
        text = "\n\n".join(parts) if parts else "(no output)"
        if len(text) > _TEXT_CAP_CHARS:
            text = text[:_TEXT_CAP_CHARS] + (
                f"\n... (output truncated at {_TEXT_CAP_CHARS} characters)"
            )
        images = [
            MCPImage(data=image.data_base64, mime_type=image.mime_type)
            for image in result.images
        ]
        return MCPToolResult(text, is_error=result.is_error, images=images)


__all__ = [
    "ComputerTools",
    "COMPUTER_TOOL_NAMES",
    "COMPUTER_STATE_TOOL",
    "COMPUTER_APPS_TOOL",
    "COMPUTER_WINDOWS_TOOL",
    "COMPUTER_LAUNCH_APP_TOOL",
    "COMPUTER_WINDOW_STATE_TOOL",
    "COMPUTER_CLICK_TOOL",
    "COMPUTER_TYPE_TOOL",
    "COMPUTER_KEY_TOOL",
    "COMPUTER_SET_VALUE_TOOL",
    "COMPUTER_SCROLL_TOOL",
    "COMPUTER_DRAG_TOOL",
    "COMPUTER_MOVE_TOOL",
]
