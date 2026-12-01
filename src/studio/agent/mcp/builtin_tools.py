"""内置 MCP 服务端的工具聚合: 生成工具 + 内置 Blender 场景工具。

``BuiltinMCPServer`` 只认识一个 Provider (get_openai_tools / get_file_param_descriptors /
call)。此前只接了 ``GenerationTools``; 这里把 ``BlenderSceneTools`` 也挂上, 外部 MCP
客户端 (Claude Desktop / Cursor / 自定义 agent) 连到本机端点即可检查、截图、导航、
渲染与结构化修改当前 Blender 场景, 不需要官方 blender_mcp 扩展。

- 场景工具的审批走同一个 ``CodingApprovalManager``: 服务端线程没有会话绑定, 身份是
  ``EXTERNAL_SESSION_ID`` ("builtin-mcp"), 档位固定为 ask —— 只读检查自动放行,
  导航 / 渲染 / 编辑弹审批卡, "本会话记住" 按 action 对外部身份生效。
- 外部客户端没有 Skill 概念, Skill 门控的工具 (节点 / 关键帧 / 网格) 全部披露。
- 同名工具先注册的 Provider 优先 (生成工具在前), 冲突记日志而不是静默覆盖。
- ``run_python`` 等开发工具不在此暴露。

本模块不依赖 bpy; 不能从 ``mcp/__init__`` 导入 (会与 ``tools.blender_scene`` 成环)。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..tools.blender_scene import BlenderSceneTools
from ..tools.generation_tools import GenerationTools
from .client import MCPToolResult

try:
    from ....logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..config import AgentConfig
    from ..tools.blender_dev_tools import ApprovalCallable, WorkspaceLike


@runtime_checkable
class BuiltinToolProvider(Protocol):
    """聚合器接受的 Provider 最小面 (与 router 的 Provider 协议一致)。"""

    def handles(self, tool_name: str) -> bool:
        ...

    def get_openai_tools(self, session: None) -> list[dict]:
        ...

    def call(
        self,
        session: None,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        ...


@runtime_checkable
class _FileParamAware(Protocol):
    def get_file_param_descriptors(self, tool_name: str) -> dict[str, dict]:
        ...


def _no_workspace(_session: object) -> "WorkspaceLike | None":
    """外部 MCP 调用没有绑定工作区: 渲染只能输出到临时目录 (裸文件名)。"""
    return None


class BuiltinToolAggregate:
    """把多个 Provider 合成 ``BuiltinMCPServer`` 需要的单个 Provider。"""

    def __init__(self, providers: Sequence[BuiltinToolProvider]) -> None:
        self._providers = tuple(providers)

    @property
    def providers(self) -> tuple[BuiltinToolProvider, ...]:
        return self._providers

    def _owner(self, tool_name: str) -> BuiltinToolProvider | None:
        for provider in self._providers:
            if provider.handles(tool_name):
                return provider
        return None

    def handles(self, tool_name: str) -> bool:
        return self._owner(tool_name) is not None

    def get_openai_tools(self, session: None) -> list[dict]:
        """按 Provider 顺序拼接; 同名工具保留先出现的那个。"""
        tools: list[dict] = []
        seen: dict[str, str] = {}
        for provider in self._providers:
            provider_name = type(provider).__name__
            for tool in provider.get_openai_tools(session):
                function = tool.get("function") or {}
                name = str(function.get("name") or "")
                if not name:
                    continue
                if name in seen:
                    logger.warning(
                        "[builtin MCP] tool '%s' from %s is shadowed by %s",
                        name,
                        provider_name,
                        seen[name],
                    )
                    continue
                seen[name] = provider_name
                tools.append(tool)
        return tools

    def get_file_param_descriptors(self, tool_name: str) -> dict[str, dict]:
        owner = self._owner(tool_name)
        if owner is None or not isinstance(owner, _FileParamAware):
            return {}
        return owner.get_file_param_descriptors(tool_name)

    def call(
        self,
        session: None,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        owner = self._owner(tool_name)
        if owner is None:
            return MCPToolResult(f"Unknown tool: {tool_name}", is_error=True)
        return owner.call(session, tool_name, arguments_json, cancel, timeout=timeout)


def build_builtin_mcp_tools(
    config: "AgentConfig",
    *,
    approval: "ApprovalCallable | None" = None,
    workspace_for: Callable[[object], "WorkspaceLike | None"] = _no_workspace,
) -> BuiltinToolAggregate:
    """内置 MCP 服务端的 Provider: 生成工具, 加上 (``blender_tools.enabled`` 时) 场景工具。

    ``approval`` 为 None 时场景工具直接放行 —— 只有测试脚手架这样用; 运行期由
    ``agent/__init__`` 传入 ``CodingApprovalManager.approve``。
    """
    providers: list[BuiltinToolProvider] = [GenerationTools(config=config)]
    if config.blender_tools_enabled():
        providers.append(
            BlenderSceneTools(workspace_for, approval, disclose_gated_tools=True)
        )
    return BuiltinToolAggregate(providers)


__all__ = [
    "BuiltinToolAggregate",
    "BuiltinToolProvider",
    "build_builtin_mcp_tools",
]
