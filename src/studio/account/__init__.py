import bpy

from .access import AccessTier
from .auth_providers import AuthProvider, TripoWebLogin
from .backend_names import TRIPO_BACKEND
from .core import Account
from .network import get_session, RETRY_STRATEGY, ADAPTER
from .task_history import (
    TaskStatus,
    TaskStatusData,
    TaskHistoryData,
    AccountTaskHistory,
)
from .task_backends import (
    LEGACY_BACKEND,
    LegacyHistoryBackend,
    TaskStatusBackend,
)
from .task_sync import (
    StatusResponseParser,
    TaskSyncService,
    TaskStatusPoller,
)
from .vip_purchases import VIP_ORDER_POLL_SECONDS
from ...logger import logger
from ...utils import get_pref


__all__ = [
    # 核心
    "Account",
    "AccessTier",
    # 网络
    "get_session",
    "RETRY_STRATEGY",
    "ADAPTER",
    # 任务历史
    "TaskStatus",
    "TaskStatusData",
    "TaskHistoryData",
    "AccountTaskHistory",
    # 任务同步
    "StatusResponseParser",
    "TaskSyncService",
    "TaskStatusPoller",
    # 任务状态后端
    "LEGACY_BACKEND",
    "TRIPO_BACKEND",
    "TaskStatusBackend",
    "LegacyHistoryBackend",
    # 登录流程
    "AuthProvider",
    "TripoWebLogin",
    # 注册函数
    "init_account",
    "start_task_status_poller",
    "stop_task_status_poller",
    "register",
    "unregister",
]


# ==================== Blender 集成函数 ====================


def init_account():
    # This Blender timer runs after preference registration, on the main thread.
    account = Account.get_instance()
    if not account.initialize_session():
        return 1
    account.init()
    return None


def start_task_status_poller():
    if not get_pref():
        return 1

    try:
        account = Account.get_instance()
        account.task_poller.start()
    except Exception as e:
        logger.error(f"Failed to start task status poller: {e}")


def stop_task_status_poller():
    try:
        account = Account.get_instance()
        account.task_poller.stop()
        logger.info("Task status poller stopped")
    except Exception as e:
        logger.error(f"Failed to stop task status poller: {e}")


def poll_vip_orders() -> float:
    account = Account.get_instance()
    if account._session_initialized:
        account.vip_purchases.tick()
    return VIP_ORDER_POLL_SECONDS


def register():
    bpy.app.timers.register(init_account, first_interval=1, persistent=True)
    bpy.app.timers.register(start_task_status_poller, first_interval=1, persistent=True)
    bpy.app.timers.register(poll_vip_orders, first_interval=VIP_ORDER_POLL_SECONDS, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(init_account):
        bpy.app.timers.unregister(init_account)
    if bpy.app.timers.is_registered(start_task_status_poller):
        bpy.app.timers.unregister(start_task_status_poller)
    if bpy.app.timers.is_registered(poll_vip_orders):
        bpy.app.timers.unregister(poll_vip_orders)
    account = Account.get_instance()
    with account._session_lock:
        account.vip_purchases.reset()
    stop_task_status_poller()
