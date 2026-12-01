"""AI Agent 子系统。

除注册入口与 ``ui`` 外不依赖 bpy / imgui:
  - config     agent_config.json 读写(providers / mcp_servers / defaults)
  - transcript 类型化消息块(text / reasoning / tool_call / error), 线程安全
  - llm        OpenAI 协议 SSE 流式客户端 + delta 聚合
  - mcp        通用 MCP stdio 客户端(子进程 JSON-RPC)
  - sessions   会话模型与磁盘持久化
  - tools      MCP 与 subagent 内部工具的统一路由
  - runtime    AgentService(全局单例) + 每会话工作线程 / subagent 协调
  - ui         ImGui 面板(仅此模块接触 imgui / studio 其他模块)
"""

import bpy
from bpy.app.translations import pgettext_iface as _T

from ... import i18n
from ...logger import logger
from ...utils import get_pref
from ..generation import GenerationApprovalManager
from .coding_approval import CodingApprovalManager
from .mcp.builtin_server import BuiltinMCPServer
from .mcp.builtin_tools import build_builtin_mcp_tools
from .config import AgentConfig
from .official_account import install_official_provider
from .runtime.service import AgentService
from .scheduled import ScheduledMessageService
from . import project_lifecycle

__all__ = [
    "AgentService",
    "ScheduledMessageService",
    "get_builtin_mcp_server",
    "refresh_builtin_mcp_tools",
]


# 官方积分 provider 必须先于任何 AgentConfig.list_models() 调用注入。
install_official_provider()
_BUILTIN_MCP_SERVER = BuiltinMCPServer.get_instance()
_BUILTIN_MCP_SERVER.configure_translation(_T)


def refresh_builtin_mcp_tools(config: AgentConfig) -> None:
    """按当前配置重建内置 MCP 服务端的工具表 (生成路由 / blender_tools 开关变化时调用)。

    场景工具的审批走 Agent 会话共用的 CodingApprovalManager; 服务端线程没有会话
    绑定, 卡片以外部身份 (builtin-mcp) 出现并按 ask 档位处理。
    """
    _BUILTIN_MCP_SERVER.configure_tools(
        build_builtin_mcp_tools(
            config,
            approval=CodingApprovalManager.get_instance().approve,
        )
    )


refresh_builtin_mcp_tools(AgentConfig())


def get_builtin_mcp_server() -> BuiltinMCPServer:
    return _BUILTIN_MCP_SERVER


def _start_builtin_mcp_server() -> float | None:
    try:
        pref = get_pref()
        if pref.enable_builtin_mcp_server:
            _BUILTIN_MCP_SERVER.start(pref.builtin_mcp_port)
        return None
    except (AttributeError, KeyError):
        # Add-on preferences may not be registered yet during initial startup.
        return 0.5


# How often blocked or interrupted chats are checked for an automatic continuation.
_AUTO_CONTINUE_SECONDS = 2.0


def _continue_ready_tasks() -> float:
    """Continue chats whose blocker is gone (see AgentService.continue_ready_tasks)."""
    service = AgentService.instance_if_created()
    if service is not None:
        try:
            # The visible message is the add-on's own text, translated in its context.
            service.continue_ready_tasks(i18n._T("Continue task (automatic)"))
        except Exception:
            logger.exception("Automatic Agent continuation failed")
    return _AUTO_CONTINUE_SECONDS


def register() -> None:
    project_lifecycle.register()
    ScheduledMessageService.get_instance().register()
    if not bpy.app.timers.is_registered(_start_builtin_mcp_server):
        bpy.app.timers.register(
            _start_builtin_mcp_server,
            first_interval=0.5,
            persistent=True,
        )
    if not bpy.app.timers.is_registered(_continue_ready_tasks):
        bpy.app.timers.register(
            _continue_ready_tasks,
            first_interval=_AUTO_CONTINUE_SECONDS,
            persistent=True,
        )


def unregister() -> None:
    project_lifecycle.unregister()
    ScheduledMessageService.shutdown_instance()
    if bpy.app.timers.is_registered(_start_builtin_mcp_server):
        bpy.app.timers.unregister(_start_builtin_mcp_server)
    if bpy.app.timers.is_registered(_continue_ready_tasks):
        bpy.app.timers.unregister(_continue_ready_tasks)
    _BUILTIN_MCP_SERVER.stop()
    GenerationApprovalManager.clear_sessions_if_created()
