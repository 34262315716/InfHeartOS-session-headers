"""Agent 记忆: 用户级 (跨项目 JSON) 与项目级 (.blend 内) 的已批准条目。

子模块分工: models (条目与提议校验) / store (文件与进程缓存) / context (系统
消息渲染与 AGENTS.md) / service (AgentService 持有的门面) / tools (模型工具
``propose_memory``) 都不依赖 bpy; 只有 blend_store 在主线程读写 Text datablock。
"""

from .models import (
    KINDS,
    SCOPES,
    SCOPE_PROJECT,
    SCOPE_USER,
    MemoryDataError,
    MemoryEntry,
    normalize_proposals,
)
from .service import AgentMemory
from .store import ProjectMemoryCache, UserMemoryStore, project_cache

__all__ = [
    "KINDS",
    "SCOPES",
    "SCOPE_PROJECT",
    "SCOPE_USER",
    "AgentMemory",
    "MemoryDataError",
    "MemoryEntry",
    "ProjectMemoryCache",
    "UserMemoryStore",
    "normalize_proposals",
    "project_cache",
]
