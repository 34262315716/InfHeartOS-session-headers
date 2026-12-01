"""Agent 内部工具与 MCP 工具的统一路由。"""

from .router import AgentToolRouter, AgentToolTurn
from .attachment_tools import AttachmentTools
from .blender_dev_tools import BlenderDevTools
from .blender_scene import BlenderSceneTools
from .content_authoring_tools import AgentContentTools
from .computer_tools import ComputerTools
from .file_tools import FileTools
from .generation_tools import GenerationTools
from .mcp_resource_tools import MCPResourceTools
from .capability_registry import CapabilityRegistry, CapabilityDefinition, CapabilitySnapshot
from .notification_tools import NotificationTools
from .plan_tools import PlanTools
from .question_tools import QuestionTools
from .shell_tools import ShellTools
from .subagent_tools import SubagentTools
from .todo_tools import TodoTools
from .training_tools import TrainingTools
from .web_tools import WebTools

__all__ = [
    "AgentToolRouter",
    "AgentToolTurn",
    "AttachmentTools",
    "BlenderDevTools",
    "BlenderSceneTools",
    "AgentContentTools",
    "ComputerTools",
    "FileTools",
    "GenerationTools",
    "MCPResourceTools",
    "CapabilityRegistry",
    "CapabilityDefinition",
    "CapabilitySnapshot",
    "NotificationTools",
    "PlanTools",
    "QuestionTools",
    "ShellTools",
    "SubagentTools",
    "TodoTools",
    "TrainingTools",
    "WebTools",
]
