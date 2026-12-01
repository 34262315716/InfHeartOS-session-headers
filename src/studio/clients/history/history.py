import bpy
import json
import os
import tempfile
import time
import traceback
from pathlib import Path
from collections.abc import Callable
from typing import Optional
from uuid import uuid4

from ..progress_estimator import TaskProgressEstimator
from .generation_store import upsert_generation_record, upsert_generation_records
from ...account import Account
from ...account.task_backends import LEGACY_BACKEND, RemoteTaskBinding
from ...account.task_backends.binding import resource_set_id_from
from ...account.task_history import TaskHistoryData, parse_credits_consumed
from ...account.session_scope import SessionScope
from ...account.task_query import TaskQuery, normalize_task_type
from ...core.common import GenerationType
from ...core.retexture_request import RETEXTURE_ACTION
from ...core.seamless_texture import is_seamless_texture_task, seamless_base_color, texture_maps
from ...core.splat import is_splat_path, splat_cover
from ...core.task_spec import SCHEMA_VERSION, TaskSpec
from .... import logger
from ....timer import Timer


class StudioHistoryItem:
    STATUS_PENDING = "pending"
    STATUS_PREPARING = "preparing"
    STATUS_RUNNING = "running"
    STATUS_PROCESSING = "processing"
    STATUS_SUBMITTED = "submitted"  # 后端已接收，等待轮询结果
    STATUS_SUCCESS = "success"
    STATUS_FAILED = "failed"
    STATUS_CANCELLED = "cancelled"
    STATUS_UNKNOWN = "unknown"  # 网络异常，需要查询后端确认真实状态
    # progress_message of a finished generation that a local follow-up step is reworking
    STAGE_REPAIRING = "Repairing"

    def __init__(self) -> None:
        self._cached_gen_type: GenerationType | None = None
        self.result: dict = {}
        self.outputs: list[tuple[str, str]] = []
        self.material_thumbnail = ""  # SHA-256 of the GLB used for a local display-only cover.
        # 任务规格: 用户意图的完整快照, 再生成/恢复到 UI 的唯一依据
        self.spec: TaskSpec = TaskSpec()
        # 任务完成时实际提交的参数(提交形态, 渲染源已解析为真实文件路径)
        self.resolved_params: dict = {}
        self.model: str = ""
        self.index: int = 0
        self.timestamp: float = 0
        self.task_id: str = ""
        self.scope: SessionScope | None = None
        # 状态后端与 Tripo 侧的任务 id 及供应商; 一律按本地 task_id(req_id) 轮询, backend_task_id 为空表示插件后端自有任务
        self.backend: str = LEGACY_BACKEND
        self.backend_task_id: str = ""
        self.task_type: str = ""
        # Tripo 图生模型输入图所在的预上传资源集; 后端导入该任务时以 resourceSetId 关联原图
        self.resource_set_id: int | None = None
        self.status: str = self.STATUS_PENDING
        self.progress: float = 0.0
        self.progress_message: str = ""
        self.elapsed_time: float = 0.0
        self.estimated_cost: int | float | None = None
        self.actual_cost: int | float | None = None
        self.error_message: str = ""
        self.created_at: float = 0.0
        self.started_at: float = 0.0
        self.finished_at: float = 0.0
        self.is_debug_fixture: bool = False
        # Intermediate tasks owned by another tool (the HDR seam repair) stay out of every panel.
        self.show_in_panel: bool = True
        # Restored terminal records stay offline; unfinished tasks are rearmed
        # after their saved request identities and history indexes are restored.
        self._restored_from_document = False

    def stringify(self) -> str:
        """序列化"""
        return json.dumps(self.data)

    @property
    def data(self) -> dict:
        """字典数据"""
        return {
            "schema_version": SCHEMA_VERSION,
            "outputs": self.outputs,
            **({"material_thumbnail": self.material_thumbnail} if self.material_thumbnail else {}),
            "spec": self.spec.to_dict(),
            "resolved_params": self.resolved_params,
            "model": self.model,
            "index": self.index,
            "timestamp": self.timestamp,
            "task_id": self.task_id,
            "scope": self.scope.to_dict() if self.scope else None,
            "backend": self.backend,
            "backend_task_id": self.backend_task_id,
            "task_type": self.task_type,
            "resource_set_id": self.resource_set_id,
            "status": self.status,
            "progress": self.progress,
            "progress_message": self.progress_message,
            "elapsed_time": self.elapsed_time,
            "estimated_cost": self.estimated_cost,
            **({"actual_cost": self.actual_cost} if self.actual_cost is not None else {}),
            "error_message": self.error_message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "is_debug_fixture": self.is_debug_fixture,
            "show_in_panel": self.show_in_panel,
        }

    @staticmethod
    def load(data: dict) -> "StudioHistoryItem | None":
        """从字典恢复。旧 schema(无 spec)的记录直接丢弃。"""
        if not isinstance(data, dict):
            return None
        spec_data = data.get("spec")
        if not isinstance(spec_data, dict):
            return None
        # A damaged JSON record must not make the whole local-history panel
        # unreadable.  TaskSpec.from_dict is intentionally permissive for
        # older payloads, but a non-mapping params value would still fail later
        # when the prompt or generation type is read.
        params = spec_data.get("params")
        if params is not None and not isinstance(params, dict):
            return None
        history = StudioHistoryItem()
        try:
            history.spec = TaskSpec.from_dict(spec_data)
        except (AttributeError, TypeError, ValueError):
            return None
        for k in history.__dict__:
            if k.startswith("_") or k == "spec" or k not in data:
                continue
            value = data.get(k)
            if k == "scope":
                value = SessionScope.from_dict(value) if isinstance(value, dict) else None
            elif k == "actual_cost":
                value = parse_credits_consumed(value)
            elif k == "outputs":
                if not isinstance(value, (list, tuple)):
                    continue
                value = [
                    (output[0], output[1])
                    for output in value
                    if isinstance(output, (list, tuple))
                    and len(output) >= 2
                    and isinstance(output[0], str)
                    and isinstance(output[1], str)
                ]
            elif k in ("result", "resolved_params") and not isinstance(value, dict):
                continue
            elif k == "material_thumbnail" and (not isinstance(value, str) or len(value) != 64
                                                or any(c not in "0123456789abcdef" for c in value)):
                continue
            setattr(history, k, value)
        if not isinstance(history.model, str):
            history.model = ""
        if not isinstance(history.task_id, str):
            history.task_id = ""
        if not isinstance(history.status, str):
            history.status = history.STATUS_UNKNOWN
        if type(history.index) is not int or history.index < 0:
            history.index = 0
        if type(history.is_debug_fixture) is not bool:
            history.is_debug_fixture = False
        if type(history.show_in_panel) is not bool:
            history.show_in_panel = True
        if "is_debug_fixture" not in data and history.model.startswith("debug/"):
            history.is_debug_fixture = True
        # 旧记录没有后端字段: 一律视为 legacy, 按本地 id 轮询
        if not history.backend:
            history.backend = LEGACY_BACKEND
        # 后端定稿供应商枚举之前落盘的任务种类名, 读出时换成供应商
        history.task_type = normalize_task_type(history.task_type) if isinstance(history.task_type, str) else ""
        history.resource_set_id = resource_set_id_from(history.resource_set_id)
        return history

    @property
    def query(self) -> TaskQuery:
        """What the status backend is asked about this task; ``task_id`` is the poll key."""
        # Older addon-backend records store their own request id here; it is not a provider task id.
        provider_task_id = self.backend_task_id if self.backend_task_id != self.task_id else ""
        return TaskQuery(self.task_id, provider_task_id, self.task_type, self.resource_set_id, self.scope,
                         expect_splat=self.spec.generation_type == "SPLAT_GENERATION")

    def is_pending(self) -> bool:
        return self.status == self.STATUS_PENDING

    def is_preparing(self) -> bool:
        return self.status == self.STATUS_PREPARING

    def is_running(self) -> bool:
        return self.status == self.STATUS_RUNNING

    def is_generating(self) -> bool:
        return self.status in (self.STATUS_SUBMITTED, self.STATUS_UNKNOWN)

    def is_processing(self) -> bool:
        return self.status == self.STATUS_PROCESSING

    def is_success(self) -> bool:
        return self.status == self.STATUS_SUCCESS or bool(self.outputs)

    def is_repairing(self) -> bool:
        """A finished image being reworked by a follow-up step; it already has outputs, so test this first."""
        return self.status == self.STATUS_PROCESSING and self.progress_message == self.STAGE_REPAIRING

    def is_failed(self) -> bool:
        return self.status == self.STATUS_FAILED

    def is_cancelled(self) -> bool:
        return self.status == self.STATUS_CANCELLED

    def is_finished(self) -> bool:
        return self.status in (self.STATUS_SUCCESS, self.STATUS_FAILED, self.STATUS_CANCELLED)

    def needs_status_sync(self) -> bool:
        return (
            not self.is_debug_fixture
            and not self._restored_from_document
            and self.status in (
                self.STATUS_SUBMITTED,
                self.STATUS_UNKNOWN,
            )
        )

    def has_image(self) -> bool:
        return bool(self.get_output_file_image())

    def need_update_elapsed_time(self) -> bool:
        return self.status not in (
            self.STATUS_SUCCESS,
            self.STATUS_FAILED,
            self.STATUS_CANCELLED,
        )

    def update_elapsed_time(self):
        if not self.need_update_elapsed_time():
            return
        if not self.task_id:
            return
        if self.started_at <= 0:
            return
        self.elapsed_time = time.time() - self.started_at

    def get_estimated_progress(self) -> float:
        if not self.model or self.started_at <= 0:
            return 0.0

        if self.is_finished():
            return 1.0

        current_elapsed_time = time.time() - self.started_at
        return TaskProgressEstimator.estimate_progress(self.model, current_elapsed_time)

    def get_prompt(self):
        return self.spec.get_prompt()

    def get_output_typed_origin_data(self):
        if self.generation_type == GenerationType.IMAGE:
            return self.get_output_file_image()
        elif self.generation_type == GenerationType.MODEL:
            return self.get_output_file_model()
        elif self.generation_type == GenerationType.SPLAT:
            return self.get_output_file_splat()
        elif self.generation_type == GenerationType.VIDEO:
            return self.get_output_file_video()
        elif self.generation_type == GenerationType.AUDIO:
            return self.get_output_file_audio()
        elif self.generation_type == GenerationType.TEXT:
            return self.get_output_file_text()
        return ""

    def get_output_file_image(self):
        for output in self.outputs:
            if output[0].startswith("image/"):
                return output[1]
        return ""

    def get_output_files_image(self) -> list[str]:
        """Every image output in order; the first one is the card cover."""
        return [output[1] for output in self.outputs if output[0].startswith("image/")]

    def get_export_paths(self) -> list[str]:
        """The files one export of this record writes: every image, else the typed output."""
        if self.generation_type == GenerationType.IMAGE:
            return self.get_output_files_image()
        path = self.get_output_typed_origin_data()
        return [path] if path else []

    def set_cover_image(self, image_path: str) -> bool:
        """Move ``image_path`` to the first image slot; other outputs keep their positions."""
        slots = [index for index, output in enumerate(self.outputs) if output[0].startswith("image/")]
        target = os.path.normcase(os.path.abspath(image_path))
        chosen = next(
            (index for index in slots if os.path.normcase(os.path.abspath(self.outputs[index][1])) == target),
            None,
        )
        if chosen is None or chosen == slots[0]:
            return False
        images = [tuple(self.outputs[index]) for index in slots]
        images.insert(0, images.pop(slots.index(chosen)))
        outputs = [tuple(output) for output in self.outputs]
        for index, image in zip(slots, images):
            outputs[index] = image
        self.outputs = outputs
        return True

    def get_output_file_text(self) -> str:
        for output in self.outputs:
            if output[0].startswith("text/"):
                return output[1]
        return ""

    def get_output_text_content(self) -> str:
        """读取文本输出文件的实际内容"""
        text_file = self.get_output_file_text()
        if not text_file:
            return ""
        try:
            return Path(text_file).read_text(encoding="utf-8").strip()
        except Exception:
            return ""

    def get_one_output_file_by_mime_type(self, mime_type: str) -> str:
        for output in self.outputs:
            if output[0] == mime_type:
                return output[1]
        return ""

    def get_output_files_by_mime_type(self, mime_type: str) -> list[str]:
        return [output[1] for output in self.outputs if output[0] == mime_type]

    def get_output_file_video(self) -> str:
        """返回第一个 video/* 输出路径"""
        for output in self.outputs:
            if output[0].startswith("video/"):
                return output[1]
        return ""

    def get_output_file_audio(self) -> str:
        """返回第一个 audio/* 输出路径"""
        for output in self.outputs:
            if output[0].startswith("audio/"):
                return output[1]
        return ""

    def get_output_file_model(self) -> str:
        """返回第一个 3D 模型输出路径(model/* 或常见 3D 扩展名)"""
        for output in self.outputs:
            mime = output[0]
            path = output[1]
            if not is_splat_path(path) and (
                mime.startswith("model/") or path.endswith((".blend", ".glb", ".gltf", ".obj", ".fbx", ".usdz"))
            ):
                return path
        return ""

    def get_output_file_splat(self) -> str:
        return next((path for _mime, path in self.outputs if is_splat_path(path)), "")

    def get_splat_cover(self) -> tuple[str, bool]:
        return splat_cover(self.outputs, self.spec.params, self.resolved_params)

    @property
    def seamless_texture(self) -> str:
        """The colour map of a seamless texture (an image record carrying its PBR maps), else empty."""
        return seamless_base_color(self.outputs, self.spec.params) if self.is_success() else ""

    @property
    def history_filter_type(self) -> GenerationType | str:
        """User-facing category; DCC retains MODEL_GENERATION for a texture task."""
        if self.spec.action == RETEXTURE_ACTION or self.seamless_texture:
            return "MATERIAL"
        # A texture task is a material before its maps exist and when it failed; a success without maps (a run cut
        # off by a crash) stays the image it holds.
        if is_seamless_texture_task(self.spec.params) and self.status != self.STATUS_SUCCESS:
            return "MATERIAL"
        return self.generation_type

    def material_cover(self) -> str:
        if base := self.seamless_texture:
            return texture_maps(base)["preview"]
        image = self.get_output_file_image()
        if image or not self.material_thumbnail:
            return image or ""
        model = self.get_output_file_model()
        return str(Path(model).with_name(f"material-{self.material_thumbnail}.png")) if model else ""

    @property
    def generation_type(self) -> "GenerationType":
        """从 spec.generation_type 获取生成类型(结果缓存)"""
        if self._cached_gen_type is not None:
            return self._cached_gen_type
        if self.get_output_file_splat():
            self._cached_gen_type = GenerationType.SPLAT
            return self._cached_gen_type
        try:
            result = GenerationType(self.spec.generation_type)
        except ValueError:
            # 回退：根据 outputs MIME type 推断
            if self.get_output_file_image():
                result = GenerationType.IMAGE
            elif self.get_output_file_text():
                result = GenerationType.TEXT
            elif self.get_output_file_video():
                result = GenerationType.VIDEO
            elif self.get_output_file_audio():
                result = GenerationType.AUDIO
            elif self.get_output_file_model():
                result = GenerationType.MODEL
            else:
                result = GenerationType.UNKNOWN
        self._cached_gen_type = result
        return result


# Task kinds the usage history splits spending into (account/usage_ledger.CATEGORIES).
_USAGE_CATEGORIES = {GenerationType.MODEL: "model", GenerationType.SPLAT: "model",
                     GenerationType.IMAGE: "image", GenerationType.VIDEO: "video"}
_USAGE_CHARGED = frozenset({StudioHistoryItem.STATUS_SUBMITTED, StudioHistoryItem.STATUS_RUNNING,
                            StudioHistoryItem.STATUS_PROCESSING, StudioHistoryItem.STATUS_SUCCESS})
_USAGE_REFUNDED = frozenset({StudioHistoryItem.STATUS_FAILED, StudioHistoryItem.STATUS_CANCELLED})
# Only a task submitted in this session counts; restored records were counted when they ran.
_USAGE_FRESH_SECONDS = 3600.0


def _note_usage(item: StudioHistoryItem) -> None:
    """Give the usage history this task's quoted cost and kind, or take it back when the task failed."""
    category = _USAGE_CATEGORIES.get(item.generation_type)
    if category is None or not item.task_id or item.is_debug_fixture:
        return
    if item.actual_cost is not None:
        Account.get_instance().note_usage_charge(item.scope, item.task_id, category, item.actual_cost, settled=True)
    elif item.status in _USAGE_REFUNDED:
        Account.get_instance().drop_usage_charge(item.scope, item.task_id)
    elif (item.status in _USAGE_CHARGED and item.estimated_cost
          and time.time() - (item.created_at or item.timestamp or 0.0) < _USAGE_FRESH_SECONDS):
        Account.get_instance().note_usage_charge(item.scope, item.task_id, category, item.estimated_cost)


class StudioHistory:
    _INSTANCE = None

    def __new__(cls, *args, **kwargs):
        if cls._INSTANCE is None:
            cls._INSTANCE = super().__new__(cls)
        return cls._INSTANCE

    def __init__(self):
        self.items: list[StudioHistoryItem] = []
        self._task_id_map: dict[str, StudioHistoryItem] = {}
        # Tripo 侧 id → 记录; 只登记与本地 id 不同的绑定, 插件后端自有任务走 _task_id_map
        self._remote_task_id_map: dict[str, StudioHistoryItem] = {}
        self.current_index = 0
        self._save_scheduled = False
        self._save_callback = None
        self._restore_callback = None
        # Runs on the main thread when a server update delivers a record's result files.
        self.result_ready_callback: Callable[["StudioHistoryItem"], None] | None = None
        self._document_epoch = 0
        self._storage_ready = False
        self._storage_error = False
        self._revision = 0
        self._membership_revision = 0

    @property
    def revision(self) -> int:
        """Monotonic content revision for local-history UI projections."""
        return self._revision

    @property
    def membership_revision(self) -> int:
        """List/type projections remain valid across progress-only updates."""
        return self._membership_revision

    def _mark_items_changed(self, *, membership: bool = True) -> None:
        self._revision += 1
        if membership:
            self._membership_revision += 1

    @staticmethod
    def _persist_generation_snapshot(item: "StudioHistoryItem") -> None:
        """Keep Generation History independent from Asset Workshop deletion."""
        try:
            # A completion callback can be the last callback observed before
            # Blender exits.  Copy the result out of the OS temporary folder
            # before publishing the snapshot, so the independent index never
            # points at a path that has not yet been made durable.
            StudioHistory._persist_item_outputs(item)
            upsert_generation_record(item.data)
        except (OSError, RuntimeError, TypeError, ValueError):
            logger.debug("保存生成历史快照失败: %s", item.task_id)

    def add_fake_items(self):
        fake_output_dir = Path(tempfile.gettempdir()) / "BlenderAIStudio" / "fake_history"
        from .debug_fixtures import ensure_debug_history_assets

        assets = ensure_debug_history_assets(fake_output_dir)
        image_output = ("image/png", assets["image"].as_posix())
        success_items = (
            (
                GenerationType.IMAGE,
                [image_output],
                "google/Gemini-2.0-Flash",
                "A cinematic mountain lake at dawn",
            ),
            (
                GenerationType.VIDEO,
                [("video/mp4", assets["video"].as_posix())],
                "wan-ai/Wan2.1-T2V-14B",
                "A colorful abstract animation",
            ),
            (
                GenerationType.MODEL,
                [("model/gltf-binary", assets["model"].as_posix()), image_output],
                "trellis-ai/TRELLIS-image-large",
                "A stylized pyramid prop",
            ),
            (
                GenerationType.AUDIO,
                [("audio/wav", assets["audio"].as_posix())],
                "audio-gen/MusicGen-Large",
                "A short ambient synth cue",
            ),
            (
                GenerationType.TEXT,
                [("text/plain", assets["text"].as_posix())],
                "deepseek/DeepSeek-V3",
                "Describe a product lighting setup",
            ),
        )
        state_items = (
            (StudioHistoryItem.STATUS_PENDING, GenerationType.IMAGE, "Queued image generation"),
            (StudioHistoryItem.STATUS_PREPARING, GenerationType.VIDEO, "Preparing video references"),
            (StudioHistoryItem.STATUS_RUNNING, GenerationType.MODEL, "Building a detailed 3D asset"),
            (StudioHistoryItem.STATUS_PROCESSING, GenerationType.IMAGE, "Upscaling and post-processing"),
            (StudioHistoryItem.STATUS_FAILED, GenerationType.VIDEO, "A failed cinematic video request"),
            (StudioHistoryItem.STATUS_CANCELLED, GenerationType.MODEL, "A cancelled model generation"),
        )

        added = []
        for category, outputs, model, prompt in success_items:
            item = self._add_fake_item_with_type(category, outputs, model, prompt)
            item.status = StudioHistoryItem.STATUS_SUCCESS
            added.append(item)
        for status, category, prompt in state_items:
            item = self._add_fake_item_with_type(
                category,
                [],
                f"debug/{category.value.lower()}",
                prompt,
            )
            item.status = status
            item.progress = (
                0.42
                if status in (item.STATUS_RUNNING, item.STATUS_PROCESSING)
                else 0.0
            )
            if status == item.STATUS_FAILED:
                item.error_message = "Task execution failed: debug preview error"
            added.append(item)

        now = time.time()
        for offset, item in enumerate(added):
            item.timestamp = now - offset * 45
            item.created_at = item.timestamp - 8
            item.started_at = item.timestamp - 3
            if item.is_finished():
                item.finished_at = item.timestamp
        self.save_history()
        return len(added)

    def _add_fake_item_with_type(
        self,
        category: str,
        outputs: list[tuple[str, str]],
        model: str,
        prompt: str,
    ) -> StudioHistoryItem:
        """创建指定生成类型的 fake 历史项。"""
        history_item = StudioHistoryItem()
        history_item.result = {}
        history_item.outputs = outputs
        history_item.spec = TaskSpec(
            model_name=model,
            generation_type=category,
            params={"prompt": prompt},
        )
        history_item.model = model
        history_item.timestamp = time.time()
        history_item.started_at = time.time()
        history_item.task_id = str(uuid4())
        history_item.is_debug_fixture = True
        self.add(history_item, save=False)
        return history_item

    def add_fake_item(self):
        output_file = (
            Path(tempfile.gettempdir())
            / "BlenderAIStudio"
            / "fake_history"
            / "fake_output_image.png"
        )
        history_item = StudioHistoryItem()
        history_item.result = {}
        history_item.outputs = [("image/png", output_file.as_posix())]
        history_item.spec = TaskSpec(
            model_name="",
            generation_type=GenerationType.IMAGE,
            params={"prompt": "这是一个测试"},
        )
        history_item.model = "service-default"
        history_item.timestamp = time.time()
        history_item.started_at = time.time()
        history_item.task_id = str(uuid4())
        history_item.is_debug_fixture = True
        self.add(history_item)
        return history_item

    @classmethod
    def get_instance(cls) -> "StudioHistory":
        if cls._INSTANCE is None:
            cls._INSTANCE = cls()
        return cls._INSTANCE

    def add(self, item: "StudioHistoryItem", *, save: bool = True):
        if not self._storage_ready and not self._storage_error:
            self.restore_history()
        self.current_index += 1
        item.index = self.current_index
        self.items.insert(0, item)
        self._index_item(item)
        self._mark_items_changed()
        self._persist_generation_snapshot(item)
        if save:
            self.save_history()

    def remove(self, item: "StudioHistoryItem"):
        try:
            self.items.remove(item)
            self._task_id_map.pop(TaskQuery(item.task_id, scope=item.scope).identity, None)
            self._remote_task_id_map.pop(TaskQuery(item.backend_task_id, scope=item.scope).identity, None)
            self._mark_items_changed()
            self.save_history()
        except ValueError:
            pass

    def _index_item(self, item: "StudioHistoryItem") -> None:
        if item.task_id:
            self._task_id_map[TaskQuery(item.task_id, scope=item.scope).identity] = item
        if item.backend_task_id and item.backend_task_id != item.task_id:
            self._remote_task_id_map[TaskQuery(item.backend_task_id, scope=item.scope).identity] = item

    def _rebuild_indexes(self) -> None:
        self._task_id_map = {}
        self._remote_task_id_map = {}
        for item in self.items:
            self._index_item(item)

    def find_by_task_identity(self, identity: str) -> Optional["StudioHistoryItem"]:
        """Resolve a frozen query identity, including an explicitly ownerless record."""
        return self._task_id_map.get(identity)

    def find_by_task_id(self, task_id: str, scope: SessionScope | None = None) -> Optional["StudioHistoryItem"]:
        if scope is not None:
            return self._task_id_map.get(TaskQuery(task_id, scope=scope).identity)
        matches = [item for item in self._task_id_map.values() if item.task_id == task_id]
        return matches[0] if len(matches) == 1 else None

    def rearm_task_ids(self, task_ids: list[str]) -> tuple[str, ...]:
        """Resume status polling for unfinished tasks restored from local storage."""
        if not self._storage_ready and not self._storage_error:
            self.restore_history()
        if not self._storage_ready:
            return ()
        items = [
            item for item in self._task_id_map.values()
            if item.task_id in task_ids
            and item._restored_from_document
            and not item.is_debug_fixture
            and item.status in (
                StudioHistoryItem.STATUS_SUBMITTED,
                StudioHistoryItem.STATUS_UNKNOWN,
            )
        ]
        if not items:
            return ()
        try:
            self.bind_task_status_callback()
            for item in items:
                item._restored_from_document = False
            Account.get_instance().add_task_queries_to_fetch_status_threaded(
                [item.query for item in items]
            )
        except Exception as exc:
            for item in items:
                item._restored_from_document = True
            logger.warning("无法恢复生成任务状态查询: %s", exc)
            return ()
        return tuple(item.task_id for item in items)

    def find_by_remote_task_id(self, remote_task_id: str, scope: SessionScope | None = None) -> Optional["StudioHistoryItem"]:
        """Return only an unambiguous record owned by the requested session."""
        if scope is not None:
            item = self._remote_task_id_map.get(TaskQuery(remote_task_id, scope=scope).identity)
            return item if item is not None else self.find_by_task_id(remote_task_id, scope)
        matches = [item for item in self.items if remote_task_id in (item.task_id, item.backend_task_id)]
        return matches[0] if len(matches) == 1 else None

    def bind_remote_task(self, item: "StudioHistoryItem", binding: RemoteTaskBinding) -> None:
        """Record which backend polls ``item`` and the relay details it is queried with."""
        if item.backend_task_id and item.backend_task_id != binding.task_id:
            self._remote_task_id_map.pop(TaskQuery(item.backend_task_id, scope=item.scope).identity, None)
        item.backend = binding.backend
        item.backend_task_id = binding.task_id
        item.task_type = binding.task_type
        item.resource_set_id = binding.resource_set_id
        self._index_item(item)

    @staticmethod
    def remote_task_queries_by_backend(items: list["StudioHistoryItem"]) -> dict[str, list[TaskQuery]]:
        """Status queries grouped by status backend, in ``items`` order."""
        grouped: dict[str, list[TaskQuery]] = {}
        for item in items:
            if item.task_id:
                grouped.setdefault(item.backend or LEGACY_BACKEND, []).append(item.query)
        return grouped

    def get_items_by_type(self, gen_type: GenerationType) -> list[StudioHistoryItem]:
        """按生成类型过滤历史记录"""
        return [item for item in self.items if item.generation_type == gen_type]

    def find_all_needs_status_sync_items(self) -> list[StudioHistoryItem]:
        return [item for item in self.items if item.needs_status_sync()]

    def bind_task_status_callback(self) -> None:
        Account.get_instance().sync_service.set_status_callback(
            self.queue_task_history_update
        )

    def unbind_task_status_callback(self) -> None:
        account = Account._INSTANCE
        if account is not None:
            account.sync_service.set_status_callback(None)

    def queue_task_history_update(self, task_history: "TaskHistoryData") -> None:
        Timer.put((self.load_from_task_history, task_history))

    def load_from_task_history(
        self,
        task_history: "TaskHistoryData",
        save: bool = True,
    ) -> bool:
        # Status callbacks are keyed by the local request ID, relay tasks included.
        item = self.find_by_task_id(task_history.task_id, task_history.scope)
        if not item or item.scope != task_history.scope:
            return False
        # Only rearmed unfinished records accept server updates after restore.
        # Keep terminal local snapshots protected from late status callbacks.
        if item._restored_from_document:
            return False
        if item.is_debug_fixture:
            Account.get_instance().remove_task_queries_from_status_poller([item.query])
            return False

        before = (
            item.status,
            item.progress,
            item.error_message,
            item.finished_at,
            tuple(tuple(output) for output in item.outputs),
            item.actual_cost,
        )
        if task_history.credits_consumed is not None:
            item.actual_cost = task_history.credits_consumed
        load_outputs = False
        if task_history.state.is_success():
            load_outputs = (
                item.status != StudioHistoryItem.STATUS_SUCCESS
                or item.outputs != task_history.outputs
            )
            item.status = StudioHistoryItem.STATUS_SUCCESS
            item.finished_at = task_history.finished_at
            item.timestamp = task_history.finished_at
            # started_at 为 0 的恢复项直接相减会得到 epoch 级别的巨大耗时
            item.elapsed_time = item.finished_at - item.started_at if item.started_at > 0 else 0.0
            item.progress = 100.0
            item.error_message = ""
            item.outputs = task_history.outputs
            item._cached_gen_type = None
            item.result = task_history.result

            # 记录任务完成时间到进度估算器
            if load_outputs and item.started_at > 0 and item.model:
                TaskProgressEstimator.record_task_completion(item.model, item.elapsed_time)

            # 自动加载图像结果到 Blender
            if load_outputs and task_history.outputs and item.generation_type != GenerationType.SPLAT:
                from ...core.utils import load_into_blender
                load_into_blender(task_history.outputs)
            if load_outputs and self.result_ready_callback is not None:
                Timer.put((self.result_ready_callback, item))
        elif task_history.state.is_pending():
            item.status = StudioHistoryItem.STATUS_SUBMITTED
            item.progress = task_history.progress
            item.error_message = ""
            item.elapsed_time = time.time() - item.started_at if item.started_at > 0 else 0.0
        elif task_history.state.is_running():
            item.status = StudioHistoryItem.STATUS_RUNNING
            item.progress = task_history.progress
            item.error_message = ""
            item.elapsed_time = time.time() - item.started_at if item.started_at > 0 else 0.0
        elif task_history.state.is_failed():
            logger.info(f"任务失败: {task_history.task_id} {task_history.error_message}")
            item.status = StudioHistoryItem.STATUS_FAILED
            item.finished_at = task_history.finished_at
            item.timestamp = task_history.finished_at
            item.elapsed_time = item.finished_at - item.started_at if item.started_at > 0 else 0.0
            item.progress = 0.0
            item.error_message = task_history.error_message
        elif task_history.state.is_unknown():
            logger.info(f"任务未知: {task_history.task_id} {task_history.error_message}")
            item.status = StudioHistoryItem.STATUS_UNKNOWN
            item.progress = 0.0
            if task_history.error_message:
                item.error_message = task_history.error_message
        elif task_history.state.is_error():
            item.status = StudioHistoryItem.STATUS_UNKNOWN
            item.error_message = task_history.error_message

        after = (
            item.status,
            item.progress,
            item.error_message,
            item.finished_at,
            tuple(tuple(output) for output in item.outputs),
            item.actual_cost,
        )
        changed = before != after
        if changed:
            durable_changed = before[:1] + before[2:] != after[:1] + after[2:]
            self._mark_items_changed(membership=durable_changed)
            # Progress is transient: persisting every poll rewrites both full
            # history indexes on the UI thread for every concurrent task.
            # Keep durable state/error/output transitions immediate; explicit
            # history flushes still capture the latest progress and elapsed time.
            if durable_changed:
                if item.actual_cost != before[-1] or task_history.state.is_failed():
                    _note_usage(item)
                self._persist_generation_snapshot(item)
                if save:
                    self.save_history()
        return changed

    def update_item(self, item: "StudioHistoryItem"):
        _note_usage(item)
        self._mark_items_changed()
        self._persist_generation_snapshot(item)
        self.save_history()

    def rewrite_output_paths(self, previous_root: Path, target_root: Path) -> None:
        """Update live Asset Workshop snapshots after the storage root moves."""
        changed = False
        previous_root = previous_root.resolve(strict=False)
        target_root = target_root.resolve(strict=False)
        for item in self.items:
            outputs: list[tuple[str, str]] = []
            item_changed = False
            for mime_type, raw_path in item.outputs:
                try:
                    relative = Path(raw_path).resolve(strict=False).relative_to(previous_root)
                except (OSError, RuntimeError, ValueError):
                    outputs.append((mime_type, raw_path))
                    continue
                outputs.append((mime_type, (target_root / relative).as_posix()))
                item_changed = True
            if item_changed:
                item.outputs = outputs
                self._persist_generation_snapshot(item)
                changed = True
        if changed:
            self._mark_items_changed()
            self.save_history()

    @staticmethod
    def _durable_media_root() -> Path | None:
        """Resolve the history media root once for a whole-history loop."""
        try:
            from .media import history_media_root

            return history_media_root()
        except (ImportError, OSError, RuntimeError, TypeError, ValueError):
            return None

    @staticmethod
    def _persist_item_outputs(item: "StudioHistoryItem", durable_root: Path | None = None) -> bool:
        """Move legacy result paths out of OS temp storage when possible."""
        try:
            is_debug_fixture = item.is_debug_fixture
            outputs = item.outputs
            task_id = TaskQuery(item.task_id, scope=item.scope).identity
        except (AttributeError, ReferenceError):
            return False
        if is_debug_fixture or not outputs:
            return False
        try:
            # Keep the storage layer optional for the AST-loaded lifecycle
            # tests and avoid importing it while the history package boots.
            from .media import outputs_in_durable_bucket, persist_history_outputs

            if durable_root is not None and outputs_in_durable_bucket(outputs, task_id, durable_root):
                return False
            durable = persist_history_outputs(outputs, task_id)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError):
            return False
        if durable == item.outputs:
            return False
        item.outputs = durable
        return True

    def save_history(self):
        """Debounce writes to the global local-history index."""
        if self._save_scheduled:
            return
        self._save_scheduled = True
        epoch = self._document_epoch

        def save_task():
            if self._save_callback is not save_task or epoch != self._document_epoch:
                return
            self._save_scheduled = False
            self._save_callback = None
            try:
                self.flush_history()
            except Exception as e:
                logger.debug("保存历史记录失败: %s", e)
                traceback.print_exc()

        self._save_callback = save_task
        bpy.app.timers.register(save_task, first_interval=0.1)

    def cancel_pending_save(self):
        callback, self._save_callback = self._save_callback, None
        if callback is not None and bpy.app.timers.is_registered(callback):
            bpy.app.timers.unregister(callback)
        self._save_scheduled = False

    def flush_history(self) -> None:
        from .storage import write_records
        self.cancel_pending_save()
        if self._storage_error or (not self._storage_ready and not self.items):
            return
        migrated_outputs = False
        durable_root = self._durable_media_root() if self.items else None
        for item in self.items:
            migrated_outputs = self._persist_item_outputs(item, durable_root) or migrated_outputs
        if migrated_outputs:
            self._mark_items_changed()
        records = [item.data for item in self.items]
        try:
            upsert_generation_records(records)
        except (OSError, RuntimeError, TypeError, ValueError):
            logger.debug("保存生成历史快照失败")
        write_records(records)
        self._storage_ready = True
        self.update_max_index()

    def cancel_pending_restore(self):
        callback, self._restore_callback = self._restore_callback, None
        if callback is not None and bpy.app.timers.is_registered(callback):
            bpy.app.timers.unregister(callback)

    def schedule_restore(self):
        """Registration uses restricted bpy.data; restore once on the next tick."""
        if self._storage_ready or self._restore_callback is not None:
            return
        epoch = self._document_epoch

        def restore_task():
            if self._restore_callback is not restore_task or epoch != self._document_epoch:
                return
            self._restore_callback = None
            if not self._storage_ready:
                self.restore_history()

        self._restore_callback = restore_task
        bpy.app.timers.register(restore_task, first_interval=0.1)

    def reset_document(self):
        self._document_epoch += 1
        self.cancel_pending_restore()
        self.cancel_pending_save()
        self.unbind_task_status_callback()
        self.items = []
        self._task_id_map = {}
        self._remote_task_id_map = {}
        self._storage_ready = False
        self._storage_error = False
        self._mark_items_changed()
        self.current_index = 0

    def restore_history(self) -> None:
        if self._storage_ready:
            return
        self.cancel_pending_restore()
        self._storage_error = False
        try:
            from .storage import read_records
            self.cancel_pending_save()
            data = read_records()
            if not isinstance(data, list):
                logger.debug("Invalid history data")
                logger.debug(data)
                return
            loaded = [StudioHistoryItem.load(item) for item in data if isinstance(item, dict)]
            dropped = sum(1 for item in loaded if item is None)
            if dropped:
                logger.info(f"Dropped {dropped} legacy history items (schema < {SCHEMA_VERSION})")
            items = [item for item in loaded if item is not None]
            # 排除未提交的任务(排队中、准备中)
            items = [
                item
                for item in items
                if item.is_debug_fixture
                or item.status
                not in (
                    StudioHistoryItem.STATUS_PENDING,
                    StudioHistoryItem.STATUS_PREPARING,
                )
            ]
            # Preserve terminal snapshots. Interrupted work must query the
            # server again because its local worker no longer exists.
            migrated_outputs = False
            restored_state_changed = False
            durable_root = self._durable_media_root() if items else None
            for item in items:
                item._restored_from_document = True
                previous_status = item.status
                if (
                    item.is_debug_fixture
                    or item.status not in (
                        StudioHistoryItem.STATUS_RUNNING,
                        StudioHistoryItem.STATUS_PROCESSING,
                        StudioHistoryItem.STATUS_SUBMITTED,
                    )
                ):
                    migrated_outputs = self._persist_item_outputs(item, durable_root) or migrated_outputs
                    restored_state_changed = item.status != previous_status or restored_state_changed
                    continue
                item.status = StudioHistoryItem.STATUS_UNKNOWN
                migrated_outputs = self._persist_item_outputs(item, durable_root) or migrated_outputs
                restored_state_changed = item.status != previous_status or restored_state_changed
            logger.debug(f"load history {len(items)}")
            self.items = items
            self._storage_ready = True
            # Persist migrated paths before returning from restore. A user can
            # close Blender immediately after opening a legacy file, so waiting
            # for the debounced save timer would leave the JSON index pointing
            # at old OS-temporary files after a crash or forced close.
            if migrated_outputs or restored_state_changed:
                try:
                    self.flush_history()
                except Exception as exc:
                    logger.warning("无法立即保存恢复后的历史路径: %s", exc)
            self._mark_items_changed()
            self._rebuild_indexes()
            self.update_max_index()
            self.bind_task_status_callback()
            account = Account.get_instance()
            # The poller is keyed by the local request id, relay tasks included.
            restored_task_ids = [item.task_id for item in items if item.task_id]
            if restored_task_ids:
                try:
                    account.remove_task_queries_from_status_poller([item.query for item in items if item.task_id])
                except AttributeError:
                    logger.debug("status poller does not expose restored-task cleanup")
            # Queue every unfinished generation, independently of the UI or
            # image document that created it. The poller waits for credentials
            # when account restoration has not completed yet.
            self.rearm_task_ids(restored_task_ids)
        except Exception as e:
            self._storage_error = not self._storage_ready
            traceback.print_exc()
            logger.debug("恢复历史记录失败: %s", e)

    def update_max_index(self):
        self.current_index = max([item.index for item in self.items] or [0])

    @classmethod
    def thread_restore_history(cls):
        """Schedule Blender scene access on the main thread."""
        Timer.put((cls.get_instance().schedule_restore,))
