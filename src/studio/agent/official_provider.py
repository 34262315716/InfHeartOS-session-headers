"""官方积分计费 LLM 服务: 以普通 OpenAI 兼容 provider 的形态并入 Agent 模型列表。

后端鉴权与 OpenAI 一致(登录 Token 即 API key), 因此这里只负责三件事: 从登录态
取 base_url / token、按 TTL 后台拉取 ``/v1/models``、把结果拼成与用户 providers
同构的条目交给 ``config``。本模块不依赖 bpy, 登录态与网络访问通过
``OfficialBackend`` 注入(Blender 侧由 ``official_account`` 适配 Account)。
"""

from __future__ import annotations

import json
from hashlib import sha256
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from .config import IMAGE_TRANSPORT_URL, OFFICIAL_PROVIDER_NAME, default_data_dir
from .provider_discovery import ProviderDiscoveryError

# 后端未返回列表前的保底模型, 保证零配置也能选到默认模型。
OFFICIAL_SEED_MODEL_IDS: tuple[str, ...] = ("deepseek-flash",)
OFFICIAL_REFRESH_TTL_SECONDS = 3600.0
_RETRY_AFTER_FAILURE_SECONDS = 60.0
_RECHECK_WITHOUT_TOKEN_SECONDS = 5.0
# 登录态读取涉及 bpy 偏好设置, 每帧 list_models 只在此间隔后重读。
_CREDENTIAL_RECHECK_SECONDS = 0.5
_CACHE_VERSION = 2
_CACHE_FILE_NAME = "official_models.json"

SOURCE_SEED = "seed"
SOURCE_CACHE = "cache"
SOURCE_LIVE = "live"


class OfficialBackend(Protocol):
    """官方服务的登录态与网络访问, 由 Blender 侧注入。"""

    def base_url(self) -> str:
        """后端根地址(不含 /v1)。"""

    def token(self) -> str:
        """当前登录 Token(同时作为 OpenAI 兼容接口的 API key); 为空表示未登录。"""

    def fetch_models(self, base_url: str, token: str) -> list[dict]:
        """Fetch model identity and token capabilities; failures raise ProviderDiscoveryError."""


@runtime_checkable
class ScopedOfficialBackend(Protocol):
    def binding(self) -> tuple[str, str, str]:
        """Atomic origin/key/account identity, including placeholder deployments."""


@dataclass(frozen=True)
class OfficialCatalogSnapshot:
    """模型列表状态的不可变快照, UI 可直接读取。"""

    model_ids: tuple[str, ...]  # 当前模型 id
    source: str  # seed / cache / live
    fetched_at: float  # 上次成功拉取的 unix 时间; 种子为 0
    error: str  # 最近一次拉取失败原因; 成功后清空
    refreshing: bool  # 是否有后台拉取在进行


def _openai_base_url(base_url: str) -> str:
    return base_url.strip().rstrip("/") + "/v1"


class OfficialProvider:
    """线程安全; 实现 config.OfficialProviderSource。"""

    _instance: "OfficialProvider | None" = None
    _instance_lock = threading.Lock()

    def __init__(self, cache_path: Path | None = None) -> None:
        self._cache_path = cache_path or default_data_dir() / "cache" / _CACHE_FILE_NAME
        self._default_cache_path = self._cache_path
        self._scope_key = ""
        self._lock = threading.Lock()
        # External account reads are serialized separately; never hold _lock
        # while reading the backend. Lock order is binding lock, then _lock.
        self._binding_lock = threading.RLock()
        self._binding_epoch = 0
        self._catalog_revision = 0
        self._backend: OfficialBackend | None = None
        self._model_ids: tuple[str, ...] = OFFICIAL_SEED_MODEL_IDS
        self._models: tuple[dict, ...] = tuple({"id": identifier} for identifier in self._model_ids)
        self._source = SOURCE_SEED
        self._fetched_at = 0.0
        self._error = ""
        self._version = 0
        self._credentials: tuple[str, str] = ("", "")  # (base_url, token) 最近快照
        self._credentials_checked_at = float("-inf")  # monotonic
        self._refresh_thread: threading.Thread | None = None
        self._next_attempt_at = 0.0  # monotonic; ensure_fresh 的节流闸
        self._load_cache()

    @classmethod
    def get_instance(cls) -> "OfficialProvider":
        """进程级单例(多个 AgentConfig 实例共享)。"""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    # ------------------------------------------------------------------
    def bind_backend(self, backend: OfficialBackend) -> None:
        """注入登录态与网络访问; 重新绑定后立即重读凭证并允许刷新。"""
        with self._binding_lock:
            with self._lock:
                self._backend = backend
                self._binding_epoch += 1
                self._credentials_checked_at = float("-inf")
                self._next_attempt_at = 0.0
            self._read_credentials(force=True)

    @property
    def version(self) -> int:
        self._read_credentials()
        with self._lock:
            return self._version

    def provider_entry(self) -> dict | None:
        """与用户 providers 同构的条目; 未绑定后端时为 None。

        条目同时声明官方渠道的传输方式: 附件先上传到账号 OSS, 再以公网 URL
        交给模型 (``image_transport: url``)。后端只转发 DeepSeek 官方接口并拒绝
        ``file`` / ``file_id`` 输入, 所以每个模型都关闭原生文件块; 视觉等其余
        能力按模型族推断。API 模式是用户偏好, 由 ``AgentConfig`` 叠加, 这里不声明。
        """
        with self._binding_lock:
            self._read_credentials()
            with self._lock:
                if self._backend is None:
                    return None
                base_url, token = self._credentials
                models = [dict(model, supports_file_input=False) for model in self._models]
        return {
            "base_url": _openai_base_url(base_url),
            "api_key": token,
            "image_transport": IMAGE_TRANSPORT_URL,
            "models": models,
        }

    def logged_in(self) -> bool:
        """当前是否持有登录 Token。"""
        return bool(self._read_credentials()[1])

    def credentials(self) -> tuple[str, str]:
        """(后端根地址, LLM key) 的最近快照, 供同一把 key 鉴权的其它官方接口使用; key 为空表示未登录。"""
        return self._read_credentials()

    def snapshot(self) -> OfficialCatalogSnapshot:
        self._read_credentials()
        with self._lock:
            return OfficialCatalogSnapshot(
                model_ids=self._model_ids,
                source=self._source,
                fetched_at=self._fetched_at,
                error=self._error,
                refreshing=self._refresh_thread is not None,
            )

    def _read_credentials(self, *, force: bool = False) -> tuple[str, str]:
        """按间隔重读 (base_url, token); 变化时递增 version 让模型列表重建。"""
        with self._binding_lock:
            return self._read_credentials_locked(force=force)

    def _read_credentials_locked(self, *, force: bool) -> tuple[str, str]:
        now = time.monotonic()
        with self._lock:
            backend, epoch = self._backend, self._binding_epoch
        binding = backend.binding() if isinstance(backend, ScopedOfficialBackend) else None
        scope = binding[2] if binding is not None else ""
        with self._lock:
            if backend is None or backend is not self._backend or epoch != self._binding_epoch:
                return self._credentials
            if (not force and scope == self._scope_key
                    and now - self._credentials_checked_at < _CREDENTIAL_RECHECK_SECONDS):
                return self._credentials
        credentials = binding[:2] if binding is not None else (backend.base_url(), backend.token())
        with self._lock:
            if backend is not self._backend or epoch != self._binding_epoch:
                return self._credentials
            self._credentials_checked_at = now
            scope_changed = scope != self._scope_key
            if scope_changed or credentials != self._credentials:
                self._binding_epoch += 1
            if scope_changed:
                self._scope_key = scope
                self._catalog_revision += 1
                digest = sha256(scope.encode()).hexdigest()
                self._cache_path = (self._default_cache_path.with_name(f"official_models-{digest}.json")
                                    if scope else self._default_cache_path)
                self._model_ids = OFFICIAL_SEED_MODEL_IDS
                self._models = tuple({"id": identifier} for identifier in self._model_ids)
                self._source, self._fetched_at, self._error = SOURCE_SEED, 0.0, ""
                self._next_attempt_at = 0.0
                self._version += 1
            if credentials != self._credentials:
                self._credentials = credentials
                self._version += 1
        if scope_changed:
            self._load_cache()
        return credentials

    # ------------------------------------------------------------------
    def ensure_fresh(self) -> bool:
        """按 TTL 节流地触发后台刷新; 返回是否真的启动了拉取。"""
        now = time.monotonic()
        with self._lock:
            if self._refresh_thread is not None or now < self._next_attempt_at:
                return False
        return self.refresh_async()

    def refresh_async(self) -> bool:
        """后台线程拉取模型列表(不受 TTL 限制); 已有拉取进行中或未登录时返回 False。"""
        if self._backend is None:
            return False
        if not self._read_credentials(force=True)[1]:
            with self._lock:
                self._next_attempt_at = time.monotonic() + _RECHECK_WITHOUT_TOKEN_SECONDS
            return False
        with self._lock:
            if self._refresh_thread is not None:
                return False
            thread = threading.Thread(
                target=self._refresh_worker,
                name="BlenderAIStudio-OfficialModels",
                daemon=True,
            )
            self._refresh_thread = thread
        thread.start()
        return True

    def wait_for_refresh(self, timeout: float) -> None:
        """等待进行中的后台拉取结束(测试与关闭流程使用)。"""
        with self._lock:
            thread = self._refresh_thread
        if thread is not None:
            thread.join(timeout)

    def refresh_now(self) -> bool:
        """同步拉取一次; 成功返回 True, 失败记录 error 并保留原列表。"""
        with self._binding_lock:
            self._read_credentials(force=True)
            with self._lock:
                backend = self._backend
                binding = (*self._credentials, self._scope_key)
                epoch = self._binding_epoch
        base_url, token, _scope = binding
        if backend is None or not token:
            return False
        try:
            models = backend.fetch_models(_openai_base_url(base_url), token)
        except ProviderDiscoveryError as exc:
            self._read_credentials(force=True)
            self._record_failure(str(exc), binding=binding, epoch=epoch)
            return False
        self._read_credentials(force=True)
        return self._apply_models(models, binding=binding, epoch=epoch)

    def _refresh_worker(self) -> None:
        try:
            self.refresh_now()
        finally:
            with self._lock:
                self._refresh_thread = None

    def _record_failure(self, message: str, *, binding: tuple[str, str, str] | None = None, epoch: int | None = None) -> None:
        with self._lock:
            if ((binding is not None and binding != (*self._credentials, self._scope_key))
                    or (epoch is not None and epoch != self._binding_epoch)):
                return
            self._error = message
            self._next_attempt_at = time.monotonic() + _RETRY_AFTER_FAILURE_SECONDS

    @staticmethod
    def _catalog(models: list[dict]) -> tuple[dict, ...]:
        catalog: dict[str, dict] = {}
        for entry in models:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                continue
            identifier = entry["id"].strip()
            if not identifier:
                continue
            model = catalog.setdefault(identifier, {"id": identifier})
            for key in ("context_window", "max_output_tokens"):
                value = entry.get(key)
                if type(value) is int and value > 0:
                    model[key] = value
        return tuple(catalog.values())

    def _apply_models(self, models: list[dict], *, binding: tuple[str, str, str] | None = None, epoch: int | None = None) -> bool:
        catalog = self._catalog(models)
        ids = tuple(model["id"] for model in catalog)
        if not ids:
            self._record_failure("Official service returned no models", binding=binding, epoch=epoch)
            return False
        fetched_at = time.time()
        with self._lock:
            if ((binding is not None and binding != (*self._credentials, self._scope_key))
                    or (epoch is not None and epoch != self._binding_epoch)):
                return False
            cache_path = self._cache_path
            changed = catalog != self._models
            self._model_ids = ids
            self._models = catalog
            self._source = SOURCE_LIVE
            self._catalog_revision += 1
            self._fetched_at = fetched_at
            self._error = ""
            self._next_attempt_at = time.monotonic() + OFFICIAL_REFRESH_TTL_SECONDS
            if changed:
                self._version += 1
        self._write_cache(catalog, fetched_at, cache_path)
        return True

    # ------------------------------------------------------------------
    def _load_cache(self) -> None:
        with self._lock:
            cache_path, scope, revision = self._cache_path, self._scope_key, self._catalog_revision
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        version = data.get("version")
        if type(version) is not int or version not in (1, _CACHE_VERSION):
            return
        raw_models = data.get("models")
        if not isinstance(raw_models, list):
            raw_ids = data.get("model_ids")
            if not isinstance(raw_ids, list):
                return
            raw_models = [{"id": identifier} for identifier in raw_ids if isinstance(identifier, str)]
        catalog = self._catalog(raw_models)
        if not catalog:
            return
        ids = tuple(model["id"] for model in catalog)
        fetched_at = data.get("fetched_at", 0.0)
        with self._lock:
            if scope != self._scope_key or revision != self._catalog_revision:
                return
            self._model_ids = ids
            self._models = catalog
            self._source = SOURCE_CACHE
            self._catalog_revision += 1
            self._fetched_at = float(fetched_at) if isinstance(fetched_at, (int, float)) else 0.0

    def _write_cache(self, models: tuple[dict, ...], fetched_at: float, cache_path: Path) -> None:
        payload = {
            "version": _CACHE_VERSION,
            "model_ids": [model["id"] for model in models],
            "models": list(models),
            "fetched_at": fetched_at,
        }
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass  # 缓存只是加速冷启动, 写失败不影响功能


__all__ = [
    "OFFICIAL_PROVIDER_NAME",
    "OFFICIAL_SEED_MODEL_IDS",
    "OfficialBackend",
    "OfficialCatalogSnapshot",
    "OfficialProvider",
    "SOURCE_CACHE",
    "SOURCE_LIVE",
    "SOURCE_SEED",
]
