import mimetypes
import time
import datetime
import uuid
from collections.abc import Iterable
from copy import deepcopy
from threading import Event, Thread, Lock
from typing import Callable, Optional, TYPE_CHECKING
from urllib.parse import urlsplit

from .network import get_session
from .task_backends import LEGACY_BACKEND, TaskStatusBackend, LegacyHistoryBackend
from .credential import key_fingerprint
from .session_scope import SessionScope
from .task_history import (
    TaskStatus,
    TaskStatusData,
    TaskHistoryData,
    AccountTaskHistory,
)
from .task_query import TaskQuery
from ..audio.sound_manager import SoundManager
from ..core.exception import (
    AuthFailedException,
    RateLimitedException,
    ToeknExpiredException,
)
from ..core.utils import save_mime_typed_datas_to_temp_files
from ..core.result_download import download_splat_file
from ..core.splat import SPLAT_MIME
from ..inbox.milestones import record_saved_generation
from ..image_edit.matting_output import MattingOutputError, finalize_matting_outputs
from ...timer import Timer
from ...logger import logger
from ...utils import get_pref

if TYPE_CHECKING:
    from .core import Account


mimetypes.add_type("model/glb", ".glb")
mimetypes.add_type("model/gltf", ".gltf")
# quad(H 系列/P2)输出为 FBX; 缺少映射时 guess_extension 返回空,
# 文件会以无后缀落盘导致后续导入失败。
mimetypes.add_type("model/fbx", ".fbx")
mimetypes.add_type("model/blend", ".blend")
mimetypes.add_type("model/obj", ".obj")
mimetypes.add_type("model/usdz", ".usdz")

_MAX_NOT_FOUND_ATTEMPTS = 3
_MAX_SYNC_ERROR_ATTEMPTS = 3
# Used when a provider answers 429 without a usable ``Retry-After``.
_DEFAULT_RATE_LIMIT_BACKOFF = 10.0


class StatusResponseParser:
    """结果下载与 MIME 识别

    状态响应本身由 ``task_backends`` 中的各后端解析成 ``TaskStatusData``；
    这里只负责把解析出的结果地址下载回来并统一成 (mime_type, bytes)。
    结果地址可能带签名查询串且有效期很短，须在同一次轮询内完成下载。
    """

    def download_result(self, urls: list[str], task_history: TaskHistoryData) -> list[tuple[str, bytes]]:
        # TODO 是否考虑在下一次轮询前未下载完成时, 是否会导致重复下载?
        results = []
        for url in urls:
            logger.info(f"Downloading result {task_history.task_id} from: {url}")
            session = get_session()
            response = session.get(url)
            response.raise_for_status()
            results.append((url, response.content))
        return results

    def convert_to_unified_format(self, parsed_data: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
        results = []
        for url, data in parsed_data:
            mime_type = self._detect_mime_type(url, data)
            results.append((mime_type, data))
        return results

    def _detect_mime_type(self, url: str, data: bytes) -> str:
        # 0. 内联文本(非 URL)
        if not url.startswith("http://") and not url.startswith("https://"):
            return "text/plain"

        # 1. Image bytes name their own format. A provider can serve a JPEG under a
        #    ".png" URL; trusting the suffix saves a file Blender cannot open.
        if data.startswith(b"\x89PNG"):
            return "image/png"
        if data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if data.startswith(b"RIFF") and b"WEBP" in data[:12]:
            return "image/webp"
        if data.startswith((b"GIF87a", b"GIF89a")):
            return "image/gif"

        # 2. 尝试从 URL 后缀推断; 签名直链带查询串(?Expires=...), 只看 path 部分
        path = urlsplit(url).path
        mime_type = mimetypes.guess_type(path)[0]
        if mime_type:
            return mime_type
        if path.endswith(".glb"):
            return "model/glb"
        if path.endswith(".gltf"):
            return "model/gltf"
        if path.endswith(".obj"):
            return "model/obj"
        if path.endswith(".fbx"):
            return "model/fbx"
        if path.endswith(".usdz"):
            return "model/usdz"

        # 3. 尝试从数据头推断
        if data.startswith(b"glTF"):
            return "model/glb"

        # 4. 默认返回 PNG
        return "image/png"


class TaskSyncService:
    """任务同步服务

    职责：
    - 通过已注册的状态后端批量查询任务状态(插件后端 /v2/history, Tripo 中转任务也由它代查)
    - 下载并保存结果文件
    - 更新 History 记录
    - 通过回调通知上层(解耦 Blender 操作)
    - 防止并发重复同步(主动查询 vs 定时轮询)
    - 按后端记录鉴权拒绝(每个凭证只上报一次)与限频退避
    """

    def __init__(
        self,
        account: "Account",
        task_history: "AccountTaskHistory",
        backends: Iterable[TaskStatusBackend] = (),
    ):
        self.account = account
        self.task_history = task_history
        self.parser = StatusResponseParser()
        self.result_callback: Optional[Callable[[TaskHistoryData], None]] = None
        self.status_callback: Optional[Callable[[TaskHistoryData], None]] = None

        self._backends: dict[str, TaskStatusBackend] = {}
        self._syncing_task_ids: set[str] = set()
        self._sync_lock = Lock()
        self._rejected_tokens: dict[str, str] = {}
        self._backoff_until: dict[str, float] = {}
        for backend in backends:
            self.register_backend(backend)

    # ==================== 后端注册 ====================

    def register_backend(self, backend: TaskStatusBackend) -> None:
        self._backends[backend.name] = backend

    def backend_names(self) -> list[str]:
        return list(self._backends)

    def backend_interval(self, backend: str) -> Optional[float]:
        entry = self._backends.get(backend)
        return None if entry is None else entry.interval

    def backend_batch_limit(self, backend: str) -> int:
        """Max IDs per request; 0 means the backend accepts any batch size."""
        entry = self._backends.get(backend)
        return 0 if entry is None else entry.batch_limit

    def backend_backoff_until(self, backend: str) -> float:
        """Monotonic time before which ``backend`` must not be polled (0 when free)."""
        return self._backoff_until.get(backend, 0.0)

    def set_result_callback(self, callback: Callable[[TaskHistoryData], None]):
        """设置结果回调函数

        当任务完成下载后，会调用此回调通知上层。
        这允许上层(如 Studio)决定如何处理结果(例如加载到 Blender)。

        Args:
            callback: 回调函数，接收 TaskHistoryData 参数
        """
        self.result_callback = callback

    def set_status_callback(
        self,
        callback: Optional[Callable[[TaskHistoryData], None]],
    ) -> None:
        """Set the plain-data callback used to project status into Studio."""
        self.status_callback = callback

    def sync_tasks(self, queries: list[TaskQuery], backend: str = LEGACY_BACKEND) -> int:
        if not queries:
            return 0

        groups: dict[SessionScope | None, list[TaskQuery]] = {}
        for query in queries:
            groups.setdefault(query.scope, []).append(query)
        if len(groups) > 1:
            return sum(self.sync_tasks(group, backend) for group in groups.values())
        scope = queries[0].scope
        entry = self._backends.get(backend)
        scope_key = f"{backend}:{scope.cache_key}" if scope else backend
        if scope is not None and backend == LEGACY_BACKEND:
            credential = self.account.resolve_scope_credential(scope)
            entry = LegacyHistoryBackend(lambda: scope.backend_origin, lambda: credential)
        if entry is None:
            logger.error(f"Skipping task status sync: unknown backend {backend!r}")
            return 0

        # Without a credential the service rejects every poll (legacy answers -4000).
        # Keep the tasks pending so they resume after re-login.
        if scope is None and isinstance(entry, LegacyHistoryBackend):
            return 0
        if not entry.is_ready():
            logger.debug(f"Skipping task status sync: {backend} backend has no credential")
            return 0

        if time.monotonic() < self._backoff_until.get(scope_key, 0.0):
            logger.debug(f"Skipping task status sync: {backend} backend is backing off")
            return 0

        #  过滤掉已在同步中的任务
        with self._sync_lock:
            available_queries = [query for query in queries if query.identity not in self._syncing_task_ids]
            if not available_queries:
                return 0

            available_task_ids = [query.req_id for query in available_queries]
            self._syncing_task_ids.update(query.identity for query in available_queries)  # 标记为同步中

        try:
            use_debug_mode = Timer.wait_run(lambda: bool(get_pref().use_debug_mode))()

            ci = str(uuid.uuid4())[:8]
            # 1. 查询后端状态(各后端自行解析成按 req_id 索引的 TaskStatusData)
            if use_debug_mode:
                t = datetime.datetime.now()
                logger.info(f"Querying status of {ci} {t} {len(available_task_ids)} {backend} tasks... {available_task_ids}")
            status_map = entry.fetch(available_queries)
            if use_debug_mode:
                t = datetime.datetime.now()
                logger.info(f"{ci} {len(available_task_ids)}  {t}  tasks {status_map}")

            # 2. 更新每个任务
            success_count = 0
            for task_id in available_task_ids:
                task_history = self.task_history.ensure_task_history(task_id, backend, scope)
                if task_id in status_map:
                    if self._update_single_task(task_history, status_map[task_id]):
                        success_count += 1
                else:
                    # 任务不在响应中，标记为不存在
                    self._mark_task_not_found(task_history)
                self._notify_status_changed(task_history)

            logger.info(f"Successfully synced {success_count}/{len(available_task_ids)} {backend} tasks")
            return success_count

        except (AuthFailedException, ToeknExpiredException) as e:
            self._handle_auth_rejection(entry, e, scope, scope_key)
            return 0

        except RateLimitedException as e:
            self._handle_rate_limit(entry, e, scope_key)
            return 0

        except Exception as e:
            logger.error(f"Failed to sync {backend} task status: {e}")
            return 0

        finally:
            # 移除标记
            with self._sync_lock:
                self._syncing_task_ids.difference_update(query.identity for query in available_queries)

    def _handle_auth_rejection(self, entry: TaskStatusBackend, error: Exception, scope: SessionScope | None = None, scope_key: str = "") -> None:
        """The backend refused our token, so the poll result says nothing about
        the tasks: leave them pending and hand the session problem to Account."""
        scope_key = scope_key or entry.name
        token = key_fingerprint(entry.current_token())
        if self._rejected_tokens.get(scope_key) == token:
            logger.debug(f"{entry.name} task status sync still rejected: {error}")
            return
        self._rejected_tokens[scope_key] = token
        logger.warning(f"{entry.name} task status sync rejected by backend: {error}")
        if scope is not None:
            self.account.reject_scope(scope, token, error, entry.name)
        else:
            self.account.on_session_rejected(error, entry.name)

    def _handle_rate_limit(self, entry: TaskStatusBackend, error: RateLimitedException, scope_key: str = "") -> None:
        """Pause this backend only; tasks stay pending and are polled after the wait."""
        wait = error.retry_after if error.retry_after is not None else _DEFAULT_RATE_LIMIT_BACKOFF
        self._backoff_until[scope_key or entry.name] = time.monotonic() + wait
        logger.warning(f"{entry.name} task status sync rate limited, backing off {wait:.1f}s: {error}")

    def sync_single_task(self, task_id: str, backend: str = LEGACY_BACKEND) -> bool:
        return self.sync_tasks([TaskQuery(task_id)], backend) > 0

    def _update_single_task(self, task_history: TaskHistoryData, status: TaskStatusData) -> bool:
        try:
            if not status.state.is_unknown():
                task_history.not_found_attempts = 0
            if status.state.is_success():
                if status.credits_consumed is not None:
                    task_history.credits_consumed = status.credits_consumed
                self._handle_completed_task(task_history, status)
            elif status.state.is_in_progress():
                self._handle_processing_task(task_history, status)
            elif status.state.is_failed():
                self._handle_failed_task(task_history, status)
            elif status.state.is_unknown():
                self._handle_not_found_task(task_history, status)
            task_history.sync_error_attempts = 0
            return True
        except Exception as e:
            self._record_sync_error(task_history, e)
            return False

    def _handle_completed_task(self, task_history: TaskHistoryData, status: TaskStatusData):
        # 检查任务是否已经下载过
        if task_history.state == TaskStatus.SUCCESS and task_history.outputs:
            logger.info(f"Task {task_history.task_id} already downloaded, skip re-download")
            return
        logger.info(f"Task {task_history.task_id} completed, downloading result...")

        # Local observers can distinguish real downloading from remote
        # generation. Never leave this marker behind after conversion/write
        # errors; the existing sync-error policy still owns task state.
        task_history.local_stage = "downloading"
        try:
            if status.splat_url is not None:
                if not status.splat_url:
                    raise ValueError("The service returned no Gaussian Splat result")
                # The history package imports Account while task sync is initializing.
                from ..clients.history.media import splat_history_path

                query = TaskQuery(task_history.task_id, scope=task_history.scope)
                output_root = Timer.wait_run(lambda: get_pref().output_cache_dir)()
                destination = splat_history_path(query.identity, output_root)
                if not destination.is_file() or destination.stat().st_size <= 0:
                    with get_session() as session:
                        download_splat_file(session, status.splat_url, destination)
                outputs = [(SPLAT_MIME, destination.as_posix())]
                parsed_data = []
                preview_urls = [url for url in (status.urls or ())
                                if (mimetypes.guess_type(urlsplit(url).path)[0] or "").startswith("image/")]
                if preview_urls:
                    try:
                        previews = self.parser.download_result(preview_urls, task_history)
                        outputs.extend(save_mime_typed_datas_to_temp_files(self.parser.convert_to_unified_format(previews)))
                    except Exception as error:
                        logger.warning("Gaussian Splat preview download failed: %s", type(error).__name__)
            else:
                data = self.parser.download_result(status.urls, task_history)
                parsed_data = self.parser.convert_to_unified_format(data)
                outputs = save_mime_typed_datas_to_temp_files(parsed_data)
            task_history.local_stage = "processing"
            outputs = finalize_matting_outputs(TaskQuery(task_history.task_id, scope=task_history.scope).identity, outputs)
        except MattingOutputError as error:
            task_history.state = TaskStatus.FAILED
            task_history.outputs = []
            task_history.result = []
            task_history.error_message = str(error)
            task_history.finished_at = time.time()
            task_history.progress = 0.0
            return
        finally:
            task_history.local_stage = ""

        # 更新 History
        task_history.state = TaskStatus.SUCCESS
        task_history.outputs = outputs
        task_history.result = parsed_data
        task_history.error_message = ""
        task_history.finished_at = time.time()
        task_history.progress = 1.0

        record_saved_generation(task_history.task_id, outputs)
        logger.info(f"Task {task_history.task_id} result synchronized")

        # 播放生成完成音效
        def notify_completed():
            SoundManager.get_instance().play_message("message_generatesuccess")
            self.account.push_notification("success", "Task completed")
            if self.result_callback:
                self.result_callback(task_history)

        Timer.put((notify_completed,))

    def _handle_processing_task(self, task_history: TaskHistoryData, status: TaskStatusData):
        logger.info(f"Task {task_history.task_id} is {status.state.value.lower()}")
        task_history.state = status.state
        task_history.error_message = ""
        task_history.progress = status.progress

    def _handle_failed_task(self, task_history: TaskHistoryData, status: TaskStatusData):
        logger.warning(f"Task {task_history.task_id} failed in backend")
        task_history.state = TaskStatus.FAILED
        task_history.error_message = status.error_message
        task_history.finished_at = time.time()
        task_history.progress = 0.0
        SoundManager.get_instance().play_message("message_generatefailed")
        self.account.push_error(status.error_message or "Task failed")

    def _handle_not_found_task(self, task_history: TaskHistoryData, status: TaskStatusData):
        self._record_task_not_found(task_history, status.error_message)

    def _mark_task_not_found(self, task_history: TaskHistoryData):
        self._record_task_not_found(task_history, "")

    def _record_task_not_found(
        self,
        task_history: TaskHistoryData,
        error_message: str,
    ) -> None:
        if (
            task_history.state.is_failed()
            and task_history.not_found_attempts >= _MAX_NOT_FOUND_ATTEMPTS
        ):
            return

        task_history.not_found_attempts = min(
            task_history.not_found_attempts + 1,
            _MAX_NOT_FOUND_ATTEMPTS,
        )
        task_history.progress = 0.0
        message = error_message or "Task not found"
        if task_history.not_found_attempts < _MAX_NOT_FOUND_ATTEMPTS:
            task_history.state = TaskStatus.UNKNOWN
            task_history.error_message = error_message or ""
            logger.info(
                "Task %s not found in backend; retrying (%s/%s)",
                task_history.task_id,
                task_history.not_found_attempts,
                _MAX_NOT_FOUND_ATTEMPTS,
            )
            return

        task_history.state = TaskStatus.FAILED
        task_history.error_message = message
        task_history.finished_at = time.time()
        logger.warning(
            "Task %s not found in backend after %s attempts",
            task_history.task_id,
            task_history.not_found_attempts,
        )
        self.account.push_notification("warning", message)

    def _notify_status_changed(self, task_history: TaskHistoryData) -> None:
        callback = self.status_callback
        if callback is None:
            return
        try:
            callback(deepcopy(task_history))
        except Exception as exc:
            logger.error(
                "Failed to publish task status %s: %s",
                task_history.task_id,
                exc,
            )

    def _record_sync_error(
        self,
        task_history: TaskHistoryData,
        error: Exception,
    ) -> None:
        task_history.sync_error_attempts = min(
            task_history.sync_error_attempts + 1,
            _MAX_SYNC_ERROR_ATTEMPTS,
        )
        task_history.error_message = f"Status sync failed: {error}"
        task_history.progress = 0.0
        if task_history.sync_error_attempts < _MAX_SYNC_ERROR_ATTEMPTS:
            task_history.state = TaskStatus.ERROR
            task_history.finished_at = 0.0
            logger.error(
                "Failed to update task %s; retrying (%s/%s): %s",
                task_history.task_id,
                task_history.sync_error_attempts,
                _MAX_SYNC_ERROR_ATTEMPTS,
                error,
            )
            return

        task_history.state = TaskStatus.FAILED
        task_history.finished_at = time.time()
        logger.error(
            "Failed to update task %s after %s attempts: %s",
            task_history.task_id,
            task_history.sync_error_attempts,
            error,
        )
        self.account.push_notification("error", task_history.error_message)


class TaskStatusPoller:
    """任务状态轮询器

    定期扫描待同步的任务，按后端各自的间隔、批大小与退避调用同步服务更新状态。
    待同步集合以本地请求 id 为键; Tripo 中转任务另登记查询项(Tripo task_id 与任务种类)。
    提示词反求任务也通过同一轮询器查询 v2/history。
    主动刷新合并进轮询线程，保证每个后端同一时刻只有一个请求在途。
    """

    _WAKE_GRANULARITY = 0.25

    def __init__(self, account: "Account", sync_service: "TaskSyncService", interval: float = 10.0):
        self.account = account
        self.sync_service = sync_service
        self.interval = interval  # 后端未声明间隔时的兜底值
        self.running = False
        self.thread = None
        self._pending: dict[str, set[str]] = {}
        # Kept after a task leaves the pending set: a later refresh by request ID still carries the relay details.
        self._queries: dict[str, TaskQuery] = {}
        self._pending_lock = Lock()
        self._next_due: dict[str, float] = {}
        self._wake = Event()

    # ==================== 待同步集合 ====================

    def add_pending_task_ids(self, task_ids: list[str], backend: str = LEGACY_BACKEND) -> None:
        self.add_pending_queries(self._queries_for(task_ids), backend)

    def add_pending_queries(self, queries: list[TaskQuery], backend: str = LEGACY_BACKEND) -> None:
        with self._pending_lock:
            pending = self._pending.setdefault(backend, set())
            for query in queries:
                if query.req_id:
                    pending.add(query.identity)
                    self._queries[query.identity] = query

    def _queries_for(self, task_ids: list[str]) -> list[TaskQuery]:
        with self._pending_lock:
            queries: list[TaskQuery] = []
            for task_id in task_ids:
                if not task_id:
                    continue
                query = self._queries.get(task_id)
                if query is not None:
                    queries.append(query)
                    continue
                matches = [entry for entry in self._queries.values() if entry.req_id == task_id]
                if len(matches) == 1:
                    queries.append(matches[0])
                elif not matches:
                    queries.append(TaskQuery(task_id))
            return queries

    def remove_pending_task_ids(self, task_ids: list[str]) -> None:
        self.remove_pending_queries(self._queries_for(task_ids))

    def remove_pending_queries(self, queries: list[TaskQuery]) -> None:
        """Retire explicit owners without resolving a bare ID to another session."""
        removed = {query.identity for query in queries}
        with self._pending_lock:
            for pending in self._pending.values():
                pending.difference_update(removed)

    def get_pending_task_ids(self, backend: Optional[str] = None) -> list[str]:
        """Return a stable snapshot without consuming non-terminal tasks."""
        with self._pending_lock:
            if backend is not None:
                return sorted(self._pending.get(backend, ()))
            return sorted(set().union(*self._pending.values())) if self._pending else []

    def pending_backends(self) -> list[str]:
        with self._pending_lock:
            return [name for name, pending in self._pending.items() if pending]

    def _discard_terminal_task_ids(self, task_ids: list[str]) -> None:
        terminal_task_ids: list[str] = []
        for task_id in task_ids:
            queries = self._queries_for([task_id])
            if not queries:
                continue
            query = queries[0]
            task_history = self.sync_service.task_history.get_task(query.req_id, query.scope)
            if not task_history:
                continue
            state = task_history.state
            if state.is_success() or state.is_failed():
                terminal_task_ids.append(task_id)

        if terminal_task_ids:
            self.remove_pending_task_ids(terminal_task_ids)

    # ==================== 同步入口 ====================

    def sync_now(self, task_ids: list[str], backend: str = LEGACY_BACKEND) -> int:
        """Sync an explicit snapshot in backend-sized batches and retire terminal IDs."""
        if not task_ids:
            return 0
        success_count = 0
        for chunk in self._chunks(self._queries_for(task_ids), backend):
            success_count += self.sync_service.sync_tasks(chunk, backend)
        self._discard_terminal_task_ids(task_ids)
        return success_count

    def request_sync(self, task_ids: list[str], backend: str = LEGACY_BACKEND) -> None:
        """Queue ``task_ids`` and poll ``backend`` on the next loop turn.

        Before the loop runs (early registration), fall back to a one-off thread
        so the request is not silently dropped.
        """
        if not task_ids:
            return
        self.add_pending_task_ids(task_ids, backend)
        self._mark_due_now(backend)
        if self.running:
            self._wake.set()
        else:
            Thread(target=self.sync_now, args=(list(task_ids), backend), daemon=True).start()

    def request_refresh(self) -> int:
        """Poll every backend with pending tasks as soon as possible; returns the pending count."""
        backends = self.pending_backends()
        for backend in backends:
            self._mark_due_now(backend)
        if backends:
            self._wake.set()
        return len(self.get_pending_task_ids())

    def _chunks(self, queries: list[TaskQuery], backend: str) -> list[list[TaskQuery]]:
        limit = self.sync_service.backend_batch_limit(backend)
        if limit <= 0 or len(queries) <= limit:
            return [list(queries)]
        return [queries[i:i + limit] for i in range(0, len(queries), limit)]

    # ==================== 调度 ====================

    def _interval_for(self, backend: str) -> float:
        interval = self.sync_service.backend_interval(backend)
        return self.interval if interval is None else interval

    def _mark_due_now(self, backend: str) -> None:
        self._next_due[backend] = 0.0

    def _schedule_next(self, backend: str, now: float) -> None:
        # A 429 recorded during this turn pushes the next poll past the Retry-After.
        self._next_due[backend] = max(
            now + self._interval_for(backend),
            self.sync_service.backend_backoff_until(backend),
        )

    def start(self):
        if self.running:
            logger.warning("Poller is already running")
            return

        self.running = True
        self._wake.clear()
        self.thread = Thread(target=self._polling_loop, daemon=True, name="TaskStatusPoller")
        self.thread.start()
        logger.info(f"Task status poller started (fallback interval: {self.interval} seconds)")

    def stop(self):
        self.running = False
        self._wake.set()
        if self.thread:
            self.thread.join(timeout=2.0)
        logger.info("Task status poller stopped")

    def _polling_loop(self):
        while self.running:
            try:
                self._poll_due_backends(time.monotonic())
            except Exception as e:
                logger.error(f"Error during polling: {e}")

            # 短等待兼顾停止信号与主动刷新; 是否真的发请求由各后端的到期时间决定
            if self._wake.wait(timeout=self._WAKE_GRANULARITY):
                self._wake.clear()

    def _poll_due_backends(self, now: float) -> None:
        for backend in self.pending_backends():
            if now < self._next_due.get(backend, 0.0):
                continue
            self._poll_backend(backend)
            # 间隔从本次请求(含结果下载)结束算起, 与旧的「同步后再休眠」节拍一致
            self._schedule_next(backend, time.monotonic())

    def _poll_backend(self, backend: str) -> None:
        task_ids = self.get_pending_task_ids(backend)
        if not task_ids:
            return
        logger.info(f"{len(task_ids)} {backend} tasks to sync")
        self.sync_now(task_ids, backend)

    def _poll_once(self):
        """Sync every pending task of every backend, ignoring due times."""
        for backend in self.pending_backends():
            self._poll_backend(backend)
