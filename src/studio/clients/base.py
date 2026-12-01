import time
from threading import Lock
from weakref import WeakSet
from requests.exceptions import ConnectionError as RequestsConnectionError, Timeout as RequestsTimeout
from .history import StudioHistory, StudioHistoryItem
from ..account import Account
from ..account.task_backends import resolve_remote_binding
from ..audio.sound_manager import SoundManager
from ..core.common import GenerationType
from ..core.task_spec import PRIVATE_PARAM_KEYS
from ..core.pricing import format_price, price_amount
from ..core.exception import (
    AuthFailedException,
    InsufficientBalanceException,
    TaskPrepareException,
    ToeknExpiredException,
    TranslatableNotice,
    TripoInsufficientBalanceException,
)
from ..tasks import TaskManager, TaskState, Task, TaskResult, UniversalModelTask
from ..descriptors.base import BaseAdapter
from ... import logger
from ...i18n import PROP_TCTX


class StudioClient(BaseAdapter):
    _instances: WeakSet = WeakSet()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._instances.add(self)
        self.task_id: str = ""
        self.is_task_submitting = False
        self.history = StudioHistory.get_instance()
        self.error_messages: list = []
        self.notification_messages: list[tuple[str, object]] = []
        self._message_lock = Lock()

    @property
    def task_manager(self) -> TaskManager:
        return TaskManager.get_instance()

    def take_errors(self) -> list:
        with self._message_lock:
            errors, self.error_messages = self.error_messages, []
            return errors

    def push_error(self, error):
        with self._message_lock:
            self.error_messages.append(error)

    def take_notifications(self) -> list[tuple[str, object]]:
        with self._message_lock:
            messages, self.notification_messages = self.notification_messages, []
            return messages

    def push_notification(self, status: str, message) -> None:
        with self._message_lock:
            self.notification_messages.append((status, message))

    def get_ctxt(self) -> str:
        return PROP_TCTX

    def get_value(self, prop: str):
        return getattr(self, prop)

    def set_value(self, prop: str, value):
        setattr(self, prop, value)

    def get_properties(self) -> list[str]:
        return []

    def add_history(self, item: "StudioHistoryItem"):
        self.history.add(item)

    def remove_history(self, item: "StudioHistoryItem"):
        self.history.remove(item)

    def add_task(self, account: "Account"):
        pass

    def _register_task_callbacks(self, task: Task):
        """注册标准回调(所有 Client 通用)"""
        task.register_callback("state_changed", self._on_task_state_changed)
        task.register_callback("progress_updated", self._on_progress)
        task.register_callback("cancelled", self._on_task_cancelled)
        task.register_callback("failed", self._on_task_failed)

    def _on_task_state_changed(self, event_data):
        """状态变化通用处理"""
        state = event_data["new_state"]
        task: Task = event_data["task"]
        item = self.history.find_by_task_id(task.task_id, task.auth.scope if isinstance(task, UniversalModelTask) else None)
        if item:
            if state == TaskState.PREPARING:
                item.status = StudioHistoryItem.STATUS_PREPARING
                if not item.started_at:
                    item.started_at = time.time()
            elif state == TaskState.RUNNING or state == TaskState.PROCESSING:
                item.status = StudioHistoryItem.STATUS_RUNNING if state == TaskState.RUNNING else StudioHistoryItem.STATUS_PROCESSING
            elif state == TaskState.SUBMITTED:
                item.status = StudioHistoryItem.STATUS_SUBMITTED
                if self.task_id == task.task_id:
                    self.task_id = ""
                # 按本地 id 轮询; Tripo 中转任务另带远端生成的 task_id 与任务种类, 由插件后端代查
                binding = resolve_remote_binding(
                    task.task_id, task.result.metadata if task.result else {}
                )
                if task.result and task.result.metadata.get("category") == "SPLAT_GENERATION":
                    params = task.result.metadata.get("params") or {}
                    item.resolved_params = {key: value for key, value in params.items() if key not in PRIVATE_PARAM_KEYS}
                self.history.bind_remote_task(item, binding)
                self.history.update_item(item)
                account = Account.get_instance()
                account.add_task_queries_to_fetch_status_threaded([item.query], binding.backend)
                account.fetch_credits()
            elif state == TaskState.COMPLETED:
                self.task_id = ""
            if state == TaskState.RUNNING:
                item.started_at = time.time()
        if state == TaskState.PREPARING:
            logger.info(f"⏳ 任务准备 {task.progress.message}")
        elif state == TaskState.RUNNING:
            logger.info(f"🚀 任务运行 {task.progress.message}")
        elif state == TaskState.SUBMITTED:
            logger.info(f"📨 任务已提交: {task.task_id}")
        elif state == TaskState.COMPLETED:
            logger.info(f"✅ 任务完成: {task.task_id}")
            SoundManager.get_instance().play_message("message_generatesuccess")
            self.push_notification("success", "Task completed")

    def _on_progress(self, event_data):
        task: Task = event_data["task"]
        progress: dict = event_data["progress"]
        item = self.history.find_by_task_id(task.task_id, task.auth.scope if isinstance(task, UniversalModelTask) else None)
        if item:
            item.progress = progress["percentage"]
            item.progress_message = progress.get("message", "")
            item.elapsed_time = task.get_elapsed_time()
        logger.debug(f"进度: {progress['percentage'] * 100}% - {progress.get('message', '')}")

    def _on_task_cancelled(self, event_data):
        task: Task = event_data["task"]
        if self.task_id == task.task_id:
            self.task_id = ""
        item = self.history.find_by_task_id(task.task_id, task.auth.scope if isinstance(task, UniversalModelTask) else None)
        if item:
            item.status = StudioHistoryItem.STATUS_CANCELLED
            item.finished_at = time.time()
            self.history.update_item(item)
        logger.info(f"任务已取消: {task.task_id}")
        self.push_notification("info", "Task cancelled")

    def _on_task_failed(self, event_data):
        task: Task = event_data["task"]
        result: TaskResult = event_data["result"]

        item = self.history.find_by_task_id(task.task_id, task.auth.scope if isinstance(task, UniversalModelTask) else None)
        if not item:
            return

        # 网络层异常(超时/连接失败): 请求可能已到达后端, 标记 UNKNOWN 交给后台同步确认真实状态
        is_connection_error = isinstance(result.error, (RequestsConnectionError, RequestsTimeout))
        account = Account.get_instance()

        if isinstance(result.error, TaskPrepareException):
            # 任务准备失败
            item.status = StudioHistoryItem.STATUS_FAILED
            item.error_message = result.error_message or str(result.error or "")
            logger.warning(f"Task {task.task_id} 任务准备失败 {item.error_message}")
        elif is_connection_error:
            # 网络异常，标记为待确认状态
            item.status = StudioHistoryItem.STATUS_UNKNOWN
            item.error_message = "Network error, syncing task status in background..."
            logger.warning(f"Task {task.task_id} marked as unknown status for background sync")
            account.add_task_queries_to_fetch_status_threaded([item.query], item.backend)
        else:
            # 真正的失败
            item.status = StudioHistoryItem.STATUS_FAILED
            item.error_message = result.error_message or str(result.error or "")
            logger.error(f"Task failed 真正的失败: {task.task_id} {result.error_message}")
            logger.critical(f"Task failed: {task.task_id}")

        if not result.success:
            error = result.error or result.error_message
            if isinstance(result.error, InsufficientBalanceException):
                SoundManager.get_instance().play_message("message_insufficientpoints")
                # Every route settles against the one Tripo wallet; credits are bought on the developers site.
                error = TripoInsufficientBalanceException(account.tripo_login.developers_site())
                if isinstance(task, UniversalModelTask) and task.model_config.category == GenerationType.VIDEO:
                    # This is the submitted task's precharge quote, not the current
                    # form's price or the final charge after settlement.
                    required = price_amount(item.estimated_cost)
                    if required is not None and required > 0:
                        error = TranslatableNotice(
                            "Insufficient balance; at least {credits} credits are required to run",
                            credits=format_price(required),
                        )
            if isinstance(result.error, (AuthFailedException, ToeknExpiredException)):
                # The backend confirmed the key is unusable: the account ends the session and reports it once.
                if isinstance(task, UniversalModelTask):
                    account.reject_scope(task.auth.scope, task.auth.backend.fingerprint, result.error)
                else:
                    self.push_error(error)
            elif is_connection_error:
                self.push_error("Generate Timeout, will refresh automatically.")
            else:
                self.push_error(error)

        item.finished_at = 0.0 if is_connection_error else time.time()
        self.history.update_item(item)
        account.fetch_credits()

    def cancel_generate_task(self):
        pass

    def query_task_elapsed_time(self) -> float:
        if not self.task_id:
            return 0
        if not (task := self.task_manager.get_task(self.task_id)):
            return 0
        return task.get_elapsed_time()

    def query_status(self) -> dict:
        if not self.task_id:
            return {}
        if not (task := self.task_manager.get_task(self.task_id)):
            return {}
        return task.get_info()

    def query_result(self):
        if not self.task_id:
            return None
        # 无任务
        if not (task := self.task_manager.get_task(self.task_id)):
            return None
        # 未完成
        if not task.is_finished():
            return
        # 无结果
        if not (result := task.result):
            return None
        # 执行失败
        if not result.is_success():
            error_msg = result.error_message
            print(f"任务失败: {error_msg}")
            return None
        image_data = result.get_data()
        print("任务完成！")
        return image_data
