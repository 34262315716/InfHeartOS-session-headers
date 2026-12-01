from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Optional

from .session_scope import SessionScope
from .task_query import TaskQuery


def parse_credits_consumed(value: int | float | str | bool | list | dict | None) -> int | float | None:
    if type(value) is int and value >= 0:
        return value
    if type(value) is float and isfinite(value) and value >= 0:
        return value
    return None


class TaskStatus(Enum):
    NONE = "NONE"
    PENDING = "PENDING"
    SUCCESS = "SUCCESS"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"
    ERROR = "ERROR"

    def is_success(self) -> bool:
        return self == self.SUCCESS

    def is_pending(self) -> bool:
        return self == self.PENDING

    def is_running(self) -> bool:
        return self == self.RUNNING

    def is_in_progress(self) -> bool:
        return self in (self.PENDING, self.RUNNING)

    def is_failed(self) -> bool:
        return self == self.FAILED

    def is_unknown(self) -> bool:
        return self == self.UNKNOWN

    def is_error(self) -> bool:
        return self == self.ERROR


@dataclass
class TaskStatusData:
    """任务状态数据(从 API 响应解析得到)

    这是临时的 DTO (Data Transfer Object)，用于在网络层和业务层之间传递数据。
    """

    task_id: str
    state: TaskStatus = TaskStatus.NONE
    urls: Optional[list[str]] = None  # 结果下载地址
    progress: float = 0.0
    error_message: str = ""
    credits_consumed: int | float | None = None
    splat_url: str | None = field(default=None, repr=False)  # Empty means the expected Splat result is missing.


@dataclass
class TaskHistoryData:
    """
    任务历史数据(持久化模型)
    """

    state: TaskStatus = TaskStatus.NONE
    outputs: list[tuple[str, str]] = field(default_factory=list)  # [(mime_type, file_path), ...]
    progress: float = 0.0
    error_message: str = ""
    finished_at: float = 0.0
    task_id: str = ""  # 本地请求 id(req_id), 即轮询键; Tripo 中转任务也用它
    backend: str = ""  # 查询该任务的状态后端名; 空表示 legacy
    result: list[tuple[str, bytes]] = field(default_factory=list)  # 原始结果数据(可选)
    not_found_attempts: int = 0
    sync_error_attempts: int = 0
    # Transient local I/O stage; not a backend status or saved Studio history.
    local_stage: str = ""
    scope: SessionScope | None = None
    credits_consumed: int | float | None = None


class AccountTaskHistory:
    """账户任务历史管理器

    职责：
    - 存储任务历史记录(按本地请求 id 索引)
    - 提供查询接口
    - 不包含业务逻辑(纯数据层)
    """

    def __init__(self):
        self.task_history_map: dict[str, TaskHistoryData] = {}

    def ensure_task_history(self, task_id: str, backend: str = "", scope: SessionScope | None = None) -> TaskHistoryData:
        key = TaskQuery(task_id, scope=scope).identity
        if key not in self.task_history_map:
            self.task_history_map[key] = TaskHistoryData(task_id=task_id, backend=backend, scope=scope)
        history = self.task_history_map[key]
        if backend and not history.backend:
            history.backend = backend
        return history

    def fetch_task_history(self, task_ids: list[str], scope: SessionScope | None = None) -> dict[str, TaskHistoryData]:
        return {task_id: deepcopy(item) for task_id in task_ids
                if (item := self.get_task(task_id, scope)) is not None}

    def get_task(self, task_id: str, scope: SessionScope | None = None) -> Optional[TaskHistoryData]:
        if scope is not None:
            return self.task_history_map.get(TaskQuery(task_id, scope=scope).identity)
        matches = [item for item in self.task_history_map.values() if item.task_id == task_id]
        return matches[0] if len(matches) == 1 else None

    def find_needs_sync_tasks(self) -> list[TaskHistoryData]:
        return [t for t in self.task_history_map.values() if t.state in (TaskStatus.UNKNOWN, TaskStatus.PENDING, TaskStatus.RUNNING)]
