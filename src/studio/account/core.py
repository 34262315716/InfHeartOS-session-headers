import bpy
import requests
import time
import traceback
from concurrent.futures import Future
from copy import deepcopy
from decimal import Decimal, ROUND_FLOOR
from math import isfinite
from pathlib import Path
from threading import Lock, RLock, Thread, current_thread, main_thread
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .access import AccessTier, resolve_access_tier
from .auth_providers import TripoWebLogin
from .session_scope import SessionScope
from .regional_store import RegionalAccountStore, ScopedAccountStore
from .region_bootstrap import RegionBootstrap, RegionSelection, RouteTiming
from ..config import release_features
from ..config.service_profiles import service_profile
from ...customization_bootstrap import existing_installation_hint
from .auth_session import LoginStateResult, fetch_login_state, parse_login_vo, reset_llm_key
from .backend_names import LEGACY_BACKEND, TRIPO_BACKEND
from .backend_version import fetch_backend_version, is_outdated
from .credential import Credential, dcc_signed_credential, key_fingerprint, tripo_relay_credential
from .genesis_cp import (
    EXCHANGE_PACKS,
    PENDING_EXCHANGE_FILE,
    PendingExchange,
    PendingExchangeStore,
    exchange_genesis_cp as request_genesis_cp_exchange,
    exchange_quote,
    format_genesis_cp,
)
from .local_profile import prepare_account
from .network import format_network_error, get_session
from .task_auth import TaskAuth
from .task_backends import LegacyHistoryBackend
from .task_history import AccountTaskHistory, TaskHistoryData
from .task_query import TaskQuery
from .task_sync import TaskSyncService, TaskStatusPoller
from .tripo_campaigns import TripoCampaignFeed
from .tripo_status import format_credits
from .usage_ledger import UsageBook
from .vip import VipState
from .vip_api import VipRedeemStatus, normalize_vip_code, redeem_vip as request_vip_redeem
from .vip_purchases import VipPurchases
from .tripo_dcc import (
    DccRequestAuth,
    TripoBalance,
    TripoDccClient,
    adapter_base_url,
    app_credentials_for,
)
from .tripo_dcc.dcc_account import FILE_NAME as TRIPO_ACCOUNT_FILE, TripoAccountRecord, TripoAccountStore
from ..config.model_registry import Backend3DModel, BackendImageModel, ModelRegistry
from ..config.url_config import URLConfigManager
from ..core.exception import (
    AuthFailedException,
    BackendUnavailableException,
    ExchangeInProgressException,
    ExchangeUnsettledException,
    GenesisCpExchangeFailedException,
    GenesisCpExchangeReviewException,
    SubmissionRefusedException,
    StudioException,
    TranslatableNotice,
    ToeknExpiredException,
    TripoUnavailableException,
)
from ..core.pricing import PriceAmount, PricingService
from ...i18n import _T
from ...logger import logger
from ...timer import Timer

if TYPE_CHECKING:
    from typing import Self

    from ..config.model_config import ModelConfig


def _first_value(payload: dict, keys: tuple[str, ...]):
    """First present, non-blank candidate; unset server fields are omitted or blank."""
    for key in keys:
        value = payload.get(key)
        if value is not None and value != "":
            return value
    return None


def _non_negative_number(value, default):
    """Clamp a server count to a finite, non-negative int-or-float."""
    try:
        number = float(value)
        if not isfinite(number) or number < 0:
            return default
        return int(number) if number.is_integer() else number
    except (TypeError, ValueError):
        return default


def _text_value(payload: dict, keys: tuple[str, ...], default: str) -> str:
    value = _first_value(payload, keys)
    text = str(value).strip() if value is not None else ""
    return text or default


def _tripo_account_path() -> Path:
    """``<user data>/BlenderAIStudio/tripo/account.json``: a spending key never goes to the temp dir."""
    # 函数内导入: assets 包经 clients 反向依赖 account, 顶层导入会成环 (同 local_profile.prepare_account)
    from ..assets.paths import app_data_dir

    return app_data_dir() / "tripo" / TRIPO_ACCOUNT_FILE


def _usage_root() -> Path:
    """``<user data>/BlenderAIStudio/usage``: one usage history per account and server."""
    # 函数内导入: 理由同 _tripo_account_path
    from ..assets.paths import app_data_dir

    return app_data_dir() / "usage"


def _write_clipboard(text: str, result: Future[bool]) -> None:
    try:
        bpy.context.window_manager.clipboard = text
    except (AttributeError, ReferenceError, RuntimeError) as exc:
        logger.warning("[Account] clipboard write failed: %s", exc)
        result.set_result(False)
    else:
        result.set_result(True)


def _copy_to_clipboard(text: str) -> Future[bool]:
    """Window-manager writes belong to the main thread; worker callers are queued onto it."""
    result: Future[bool] = Future()
    if current_thread() is main_thread():
        _write_clipboard(text, result)
    else:
        Timer.put((_write_clipboard, text, result))
    return result


def _interface_locale() -> str:
    """Current Blender UI locale, or English when interface translation is disabled."""
    try:
        if not bpy.context.preferences.view.use_translate_interface:
            return "en_US"
        return str(bpy.app.translations.locale or "en_US")
    except (AttributeError, ReferenceError, RuntimeError):
        return "en_US"


def _redraw_account_preferences() -> None:
    """Publish background account changes to native preferences on the main thread."""
    if current_thread() is not main_thread():
        Timer.put(_redraw_account_preferences)
        return
    try:
        window_manager = bpy.context.window_manager
        if window_manager is None:
            return
        for window in window_manager.windows:
            screen = window.screen
            if screen is None:
                continue
            for area in screen.areas:
                if area.type == "PREFERENCES":
                    area.tag_redraw()
    except (AttributeError, ReferenceError, RuntimeError):
        # A preferences window may close before the queued update runs.
        return


# Official-model usage moves the genesis_cp balance; a burst of model calls shares one ``/v1/auth/state`` re-read.
_GENESIS_CP_REFRESH_SECONDS = 3.0
# The signer allows ±300 s; a backend clock this far off is worth a log line before requests start failing.
_CLOCK_SKEW_WARNING_SECONDS = 60.0


def _report_device_statistics() -> None:
    """Send the device statistics once a signed session exists (the endpoint answers ``-4000`` without one)."""
    # 函数内导入: preferences 包在加载时经 studio.agent 反向依赖 account, 顶层导入会成环 (同 initialize_session)
    from ...preferences.privacy import collect_info

    collect_info()


class Account:
    """账户管理类(单例)

    职责：
    - 用户认证(Tripo 设备授权登录、登出; 唯一的会话就是 Tripo key)
    - 积分管理(查询)
    - 价格表管理
    - 任务状态查询(网络层)
    - 错误队列管理
    """

    _INSTANCE = None
    _LOCK = Lock()

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self) -> None:
        # 避免重复初始化
        if hasattr(self, "_initialized") and self._initialized:
            return

        self.initialized = False
        # 用户信息: 每次启动从 /v1/auth/state 拉取, 只放内存
        self.nickname = ""
        self.account_id = ""
        self.account_origin = ""
        self.services_connected = False
        # /v1/sys/backend-version 探测结果: 开发环境下低于 6.0.0 的后端会把每个签名请求回成 -4, 此时暂停签名请求
        self.backend_version = ""
        self.backend_outdated = False
        # 钱包只有 Tripo 一份: tripo_balance 是 Decimal 快照, credits 是向下取整的整数, available_credits 是
        # 不取整的原值(报价比较用); 刷新入口是 fetch_credits()
        self.credits_loading = False
        self.account_balances_loading = False
        self.credits_refresh_succeeded_until = 0.0
        self._credits_fetch_lock = Lock()
        # Tripo API key (tsk_): 设备授权登录写入, 持久化在 tripo_store; 我方后端的请求也用它签名
        self._tripo_token = ""
        self._tripo_store: TripoAccountStore | ScopedAccountStore | None = None
        self.tripo_record: TripoAccountRecord | None = None
        self.tripo_balance: TripoBalance | None = None
        self.tripo_login = TripoWebLogin(
            self,
            copy_text=_copy_to_clipboard,
            locale_getter=_interface_locale,
            on_change=_redraw_account_preferences,
        )
        self._session_lock = RLock()
        self._session_revision = 0
        self._profile_revision = 0
        self._login_state_serial = 0
        self._access_state_serial = 0
        self._auth_info = {}
        # 随资料下发的官方 LLM key 与 genesis_cp 余额(官方 LLM 的结算货币): 只放内存, 登出与 -4 登出时清空
        self.llm_key = ""
        self.genesis_cp: Decimal | None = None
        self.vip_state: VipState | None = None
        self._experimental_features_enabled = False
        self.vip_redeem_status: VipRedeemStatus = "IDLE"
        self._vip_redeem_attempt: tuple[str, str] | None = None
        self.vip_purchases = VipPurchases(self, _tripo_account_path)
        # genesis_cp 兑换: 一次只跑一笔; 结果未知的那笔连同 reqId 落盘, 下次用同一个 id 重放
        self.exchange_busy = False
        self._exchange_lock = Lock()
        self._pending_exchange_store: PendingExchangeStore | None = None
        # monotonic 时刻, 之前的用量触发刷新一律跳过 (见 refresh_genesis_cp)
        self._genesis_cp_refresh_after = 0.0
        # 已因 -4 / 6103 登出过的 key 的指纹: 同一把 key 只提示一次
        self._rejected_key = ""

        # 价格表
        self.price_table = []
        self.model_list_loading = False
        self._model_catalog_ready = False
        self._catalog_request_serial = 0
        self._catalog_loading_token: int | None = None

        # 任务历史和同步服务; base_url/凭据 延迟读取, 跟随环境切换与重新登录。
        # Tripo 中转任务也由插件后端 /v2/history 代查; 没有 key 时 is_ready() 为假, 任务保持待同步直到重新登录。
        self.task_history = AccountTaskHistory()
        legacy_backend = LegacyHistoryBackend(
            base_url=lambda: self.base_url,
            credential=lambda: self.backend_credential,
        )
        self.sync_service = TaskSyncService(self, self.task_history, (legacy_backend,))
        self.task_poller = TaskStatusPoller(self, self.sync_service, interval=5)

        # 状态标志
        self.error_messages: list = []
        self.notification_messages: list[tuple[str, object]] = []
        self._message_lock = Lock()

        # URL 管理器
        self._url_manager = URLConfigManager.get_instance()
        self._regional_store: RegionalAccountStore | None = None
        self._regional_snapshots: dict[str, dict] = {}
        self._regional_credentials: dict[SessionScope, str] = {}
        self._balance_key = ""
        self._cached_scope: SessionScope | None = None
        self._active_service: SessionScope | None = None
        self.tripo_campaigns = TripoCampaignFeed()
        self._active_dev_token = ""
        self._region_bootstrap: RegionBootstrap | None = None
        self._region_preference_guard = False
        self._session_initialized = False
        # Local usage histories (account/usage_ledger.py), created on first use.
        self._usage_book: UsageBook | None = None
        self._initialized = True
        self.initialize_session()

    def initialize_session(self) -> bool:
        """Restore auth only after registered preferences expose the real endpoint.

        History registration can construct this singleton before preferences.
        Never resolve their default production values or make requests then.
        """
        if self._session_initialized:
            return True
        if current_thread() is not main_thread():
            Timer.put(self.initialize_session)
            return False
        from ...utils import get_pref
        try:
            if get_pref() is None:
                return False
        except (KeyError, AttributeError):
            return False
        self._session_initialized = True
        self._initialize_region()
        self.account_origin = self.base_url
        prepare_account(self)
        self.restore_tripo_session()
        self.ping_once()
        return True

    @property
    def usage_book(self) -> UsageBook:
        """Where each account's observed spending and usage plan are kept."""
        if self._usage_book is None:
            self._usage_book = UsageBook(_usage_root())
        return self._usage_book

    def note_usage_charge(self, scope: SessionScope | None, key: str, category: str,
                          amount: Decimal | float | int | None, *, settled: bool = False) -> None:
        """A submitted task's quoted cost and kind, so spending can be split by kind."""
        if scope is not None and key:
            self.usage_book.note_charge(scope.cache_key, key, category, amount, settled=settled)

    def drop_usage_charge(self, scope: SessionScope | None, key: str) -> None:
        if scope is not None and key:
            self.usage_book.drop_charge(scope.cache_key, key)

    @property
    def region_detecting(self) -> bool:
        return self._region_bootstrap is not None and self._region_bootstrap.detecting

    @property
    def region_detection_result(self) -> RegionSelection | None:
        return self._region_bootstrap.result if self._region_bootstrap is not None else None

    def detect_region(self, *, force: bool = True) -> None:
        """Resolve configured origins on the main thread before starting public probes."""
        if self._region_bootstrap is not None:
            origins = (self._url_manager.get_service_base_url("cn"), self._url_manager.get_service_base_url("ov"))
            self._region_bootstrap.start(force=force, origins=origins)

    def measure_regions(self) -> bool:
        """Time both servers again for the server cards; never switches the server."""
        if self._region_bootstrap is None:
            return False
        origins = (self._url_manager.get_service_base_url("cn"), self._url_manager.get_service_base_url("ov"))
        return self._region_bootstrap.measure(origins=origins)

    @property
    def region_measuring(self) -> bool:
        return self._region_bootstrap is not None and self._region_bootstrap.measuring

    @property
    def region_timings(self) -> dict[str, RouteTiming]:
        return dict(self._region_bootstrap.timings) if self._region_bootstrap is not None else {}

    @property
    def region_measured_at(self) -> float:
        """``time.monotonic()`` of the last finished timing, 0 before any."""
        return self._region_bootstrap.measured_at if self._region_bootstrap is not None else 0.0

    @property
    def recommended_region(self) -> str | None:
        return self._region_bootstrap.recommended if self._region_bootstrap is not None else None

    def remembered_region_account(self, region: str) -> tuple[str, Decimal | None]:
        """The nickname and Tripo credits last seen on ``region``'s server this session, if it was used."""
        if region == self.tripo_region:
            balance = self.tripo_balance
            return (self.nickname if self.logged_in else "",
                    balance.available_credits if balance is not None and self.logged_in else None)
        profile = service_profile(region, self._url_manager.get_tripo_env())
        key = SessionScope(profile.region, profile.deployment, profile.environment,
                           self._url_manager.get_service_base_url(region), "").service_key
        snapshot = self._regional_snapshots.get(key)
        if not snapshot or not snapshot.get("_tripo_token"):
            return "", None
        balance = snapshot.get("tripo_balance")
        return str(snapshot.get("nickname") or ""), (
            balance.available_credits if isinstance(balance, TripoBalance) else None)

    @property
    def service_scope(self) -> SessionScope:
        return self._active_service or self._service_scope()

    def estimate_tripo_campaign(
        self, model: "ModelConfig", list_price: PriceAmount | None, *, batch_count: int = 1,
    ) -> PriceAmount | None:
        """Read a campaign estimate for the active service on the main thread."""
        if list_price is None or model.auth_backend != TRIPO_BACKEND:
            return None
        return self.tripo_campaigns.estimate(
            self.service_scope, model.build_api_url(), str(model.get_endpoint().get("model") or ""),
            list_price, batch_count=batch_count,
        )

    @property
    def region_selection_source(self) -> str:
        return self._region_bootstrap.selection.source if self._region_bootstrap is not None else "pending"

    def _initialize_region(self) -> None:
        path = _tripo_account_path()
        legacy = RegionalAccountStore(path).is_legacy_installation(existing_installation_hint() is True)
        self._region_bootstrap = RegionBootstrap(path.with_name("region.json"), self._publish_region)
        if self._region_bootstrap.load():
            self._set_region_preference(self._region_bootstrap.selection.region)
        elif legacy:
            self._region_bootstrap.choose("cn", "legacy")
        self._active_service = self._service_scope()
        self._active_dev_token = self._url_manager.get_dev_tripo_token()
        self._regional_store = RegionalAccountStore(path)
        self._regional_store.migrate(self.base_url)
        self.detect_region(force=False)

    def _set_region_preference(self, region: str) -> None:
        # preferences imports Studio/account while registering; delayed to avoid that cycle.
        from ...utils import get_pref
        self._region_preference_guard = True
        try:
            preference = get_pref()
            if preference is not None:
                preference.tripo_region = region
        finally:
            self._region_preference_guard = False

    def _publish_region(self, selection: RegionSelection) -> None:
        def publish() -> None:
            # A queued auto completion must not override a later manual selection.
            if self._region_bootstrap is None or self._region_bootstrap.selection is not selection:
                return
            self.switch_region(selection.region, manual=False)
        Timer.put(publish)

    def _service_scope(self) -> SessionScope:
        profile = service_profile(self._url_manager.get_tripo_region(), self._url_manager.get_tripo_env())
        return SessionScope(profile.region, profile.deployment, profile.environment, self._url_manager.get_service_base_url(), "")

    @property
    def session_scope(self) -> SessionScope | None:
        service = self._active_service or self._service_scope()
        if not self.tripo_token:
            return None
        user_id = self.tripo_record.user_id if self.tripo_record is not None and self.tripo_record.api_key == self.tripo_token else 0
        if not user_id and self.tripo_balance is not None and self._balance_key == self.session_key:
            user_id = self.tripo_balance.user_id
        identity = f"tripo:{user_id}" if user_id else ""
        if not identity:
            return None
        cached = self._cached_scope
        if cached is None or cached.account_id != identity or cached.service_key != service.service_key:
            cached = SessionScope(service.region, service.deployment, service.environment, service.backend_origin, identity)
            self._cached_scope = cached
        return cached

    def official_binding(self) -> tuple[str, str, str]:
        with self._session_lock:
            scope = self.session_scope
            service = self.service_scope
            return service.backend_origin, self.llm_key, scope.cache_key if scope is not None else service.service_key

    def attachment_binding(self) -> tuple[str, str, Credential]:
        """Capture upload endpoint, non-secret owner namespace and signed key together."""
        with self._session_lock:
            scope = self.session_scope
            service = self.service_scope
            credential = self.backend_credential
            namespace = (scope.cache_key if scope is not None
                         else f"{service.service_key}:unverified:{credential.fingerprint}")
            return service.backend_origin, namespace, credential

    def resolve_scope_credential(self, scope: SessionScope, *, relay: bool = False) -> Credential:
        """Resolve a cached original owner; never substitute the active account."""
        with self._session_lock:
            active = self.session_scope
            if active == scope:
                token = self.tripo_token
                if self.backend_outdated:
                    return Credential(token="")
            elif scope in self._regional_credentials:
                token = self._regional_credentials[scope]
            else:
                if self._regional_store is None or self._regional_store.scope(scope.service_key) != scope:
                    return Credential(token="")
                record = self._regional_store.load(scope.service_key)
                token = record.api_key if record is not None else ""
            profile = service_profile(scope.region, scope.environment)
            if not token or profile.deployment != scope.deployment:
                return Credential(token="")
            app = app_credentials_for(scope.region, scope.environment)
            if app is None:
                return Credential(token="")
            signer = DccRequestAuth(app, lambda: token, enforce_relay_limit=relay)
            return tripo_relay_credential(token, signer) if relay else dcc_signed_credential(token, signer)

    def reject_scope(self, scope: SessionScope | None, credential_fingerprint: str, error: Exception,
                     backend: str = LEGACY_BACKEND) -> None:
        if scope is None:
            return
        with self._session_lock:
            credential = self.resolve_scope_credential(scope)
            if not credential or credential.fingerprint != credential_fingerprint:
                return
            if self.session_scope == scope:
                self.on_session_rejected(error, backend)
            elif self._regional_store is not None:
                stored = self._regional_store.load(scope.service_key)
                if (self._regional_store.scope(scope.service_key) == scope and stored is not None
                        and key_fingerprint(stored.api_key) == credential_fingerprint):
                    self._regional_store.remove(scope.service_key)
                snapshot = self._regional_snapshots.get(scope.service_key)
                if snapshot is not None:
                    snapshot_key = snapshot["_balance_key"] or key_fingerprint(snapshot.get("_tripo_token", ""))
                    if snapshot_key == credential_fingerprint:
                        self._regional_snapshots.pop(scope.service_key, None)
                self._regional_credentials.pop(scope, None)

    def switch_region(self, region: str, *, manual: bool = True) -> None:
        """Select new-work ownership while retaining each deployment's cached session."""
        if region not in ("cn", "ov"):
            raise ValueError(f"Unknown region {region!r}")
        if self._region_preference_guard:
            return
        if manual and self._region_bootstrap is not None:
            self._region_bootstrap.choose(region)
        fields = ("nickname", "account_id", "account_origin", "_auth_info", "llm_key", "genesis_cp", "vip_state",
                  "tripo_balance", "tripo_record", "_tripo_token", "_balance_key", "_rejected_key", "backend_version",
                  "backend_outdated", "services_connected")
        with self._session_lock:
            old_service = self._active_service
            old_scope = self.session_scope
            old_token = self.tripo_token
            self._set_region_preference(region)
            new_service = self._service_scope()
            new_dev_token = self._url_manager.get_dev_tripo_token()
            if old_service == new_service and new_dev_token == self._active_dev_token:
                return
            if old_scope is not None:
                self._regional_credentials[old_scope] = old_token
            if old_service is not None and old_service != new_service:
                self._regional_snapshots[old_service.service_key] = {name: deepcopy(self.__dict__[name]) for name in fields}
            self.tripo_login.cancel()
            self.tripo_login = TripoWebLogin(self, copy_text=_copy_to_clipboard, locale_getter=_interface_locale,
                                             on_change=_redraw_account_preferences)
            self._session_revision += 1
            self._profile_revision += 1
            self._active_service = new_service
            self._active_dev_token = new_dev_token
            self._tripo_store = None
            self._pending_exchange_store = None
            self._credits_fetch_lock = Lock()
            self._exchange_lock = Lock()
            self.credits_loading = self.account_balances_loading = self.exchange_busy = self.model_list_loading = False
            self.credits_refresh_succeeded_until = self._genesis_cp_refresh_after = 0.0
            self._tripo_token = ""
            self.tripo_record = self.tripo_balance = None
            self._balance_key = ""
            self._clear_profile()
            self.account_origin = new_service.backend_origin
            self.backend_version = ""
            self.backend_outdated = self.services_connected = False
            self.price_table = []
            self._model_catalog_ready = False
            self._catalog_request_serial += 1
            self._catalog_loading_token = None
            ModelRegistry.get_instance().reset_backend_catalog()
            PricingService.get_instance().update_from_backend({})
            self._rejected_key = ""
            cached = self._regional_snapshots.get(new_service.service_key) if old_service != new_service else None
            if cached is not None:
                self.__dict__.update(cached)
                if self._balance_key != self.session_key:
                    self.tripo_balance = None
                    self._balance_key = ""
                    self._clear_profile()
            self._apply_profile_identity(self._auth_info, origin=new_service.backend_origin)
        self.restore_tripo_session()
        self.ping_once()
        self._url_manager.notify_service_changed()
        self.fetch_model_list(force=True)
        _redraw_account_preferences()

    # ==================== 属性 ====================

    @property
    def help_url(self) -> str:
        return self._url_manager.get_help_url()

    @property
    def base_url(self) -> str:
        return self._active_service.backend_origin if self._active_service is not None else self._url_manager.get_service_base_url()

    @property
    def logged_in(self) -> bool:
        """A Tripo key is present and Tripo issued app credentials for the configured region / environment."""
        return bool(self.tripo_token) and self.tripo_available

    @property
    def access_tier(self) -> AccessTier:
        """The current account's effective tier, including membership expiry."""
        return resolve_access_tier(self.vip_state if self.logged_in else None)

    def has_access(self, required_tier: AccessTier) -> bool:
        """Whether the account meets a feature's minimum tier."""
        return self.access_tier >= required_tier

    @property
    def is_pro(self) -> bool:
        """Whether the account can use features requiring at least Pro."""
        return self.has_access(AccessTier.PRO)

    @property
    def experimental_features_enabled(self) -> bool:
        """Whether the backend granted experimental access to the current account."""
        with self._session_lock:
            return self._experimental_features_enabled and self.logged_in

    @property
    def waiting_for_login(self) -> bool:
        return self.tripo_login.flow.active

    @property
    def credits(self) -> int:
        """Whole Tripo credits available (rounded down), for whole-credit displays and the Agent's has-credits check.

        Quotes can be decimal, so generation quotes compare against :attr:`available_credits`;
        the exact two-decimal snapshot stays in :attr:`tripo_balance` for display.
        """
        balance = self.tripo_balance
        if balance is None:
            return 0
        return max(0, int(balance.available_credits.to_integral_value(rounding=ROUND_FLOOR)))

    @property
    def available_credits(self) -> float:
        """Exact Tripo credits available (two decimals, not rounded); generation quotes compare against this."""
        balance = self.tripo_balance
        if balance is None:
            return 0.0
        return max(0.0, float(balance.available_credits))

    @property
    def session_key(self) -> str:
        """Fingerprint of the key in use; captured by profile edits so a later reply can be matched to its session."""
        return key_fingerprint(self.tripo_token)

    @property
    def backend_credential(self) -> Credential:
        """Addon-backend session: the Tripo key, signed into ``X-Dcc-*`` headers at send time.

        Empty (falsy) without a key or without app credentials for the
        configured region / environment, and while the development backend is
        known to predate the signed session (``backend_outdated``); callers
        then send nothing. The key is read once here, so a worker that sends
        later never reaches the preferences.
        """
        api_key = self.tripo_token
        app = app_credentials_for(self.tripo_region, self.tripo_env)
        if not api_key or app is None or self.backend_outdated:
            return Credential(token="")
        # The 2 MiB cap is the relay's; the addon backend takes large bodies (multipart uploads).
        return dcc_signed_credential(api_key, DccRequestAuth(app, lambda: api_key, enforce_relay_limit=False))

    @property
    def tripo_token(self) -> str:
        # 开发环境手填的 Tripo key 优先, 便于联调
        dev_key = self._active_dev_token
        if dev_key:
            return dev_key
        return self._tripo_token

    @tripo_token.setter
    def tripo_token(self, value: str):
        self._tripo_token = value

    @property
    def tripo_credential(self) -> Credential:
        """Tripo API key for the DCC relay; empty until the user signs in to Tripo.

        No static header: the :class:`DccRequestAuth` signs each request at
        send time and carries the key in the envelope. The key is read once
        here, so a worker that sends later never reaches the preferences.
        Raises :class:`TripoUnavailableException` when Tripo issued no app
        credentials for the configured region / environment.
        """
        app = app_credentials_for(self.tripo_region, self.tripo_env)
        if app is None:
            raise TripoUnavailableException()
        api_key = self.tripo_token
        return tripo_relay_credential(api_key, DccRequestAuth(app, lambda: api_key))

    def task_auth(self, model_config: "ModelConfig") -> TaskAuth:
        """Freeze a task's credentials and URLs; they read preferences, so call this on the main thread."""
        with self._session_lock:
            if self.region_detecting:
                raise SubmissionRefusedException("Service region is still being detected; please try again")
            if self.backend_outdated:
                raise SubmissionRefusedException(
                    "The development backend (v{version}) predates this plugin; signed requests are paused",
                    version=self.backend_version,
                )
            scope = self.session_scope
            if scope is None:
                raise SubmissionRefusedException("Account identity is still loading; please try again")
            if not self.is_model_list_ready:
                raise SubmissionRefusedException("The service model list is still loading; please try again")
            return TaskAuth(
                backend=self.backend_credential,
                endpoint=self._endpoint_credential(model_config.auth_backend),
                backend_base_url=self.base_url,
                endpoint_url=model_config.build_api_url(),
                scope=scope,
            )

    def _endpoint_credential(self, backend: str) -> Credential:
        """Credential of the model endpoint (empty ``backend`` = addon backend).

        A Tripo route without app credentials for the configured region yields
        an empty credential; the builder refuses it before sending anything.
        """
        if backend != TRIPO_BACKEND:
            return self.backend_credential
        try:
            return self.tripo_credential
        except TripoUnavailableException:
            return Credential(token="", header="", provider=TRIPO_BACKEND)

    # ==================== Tripo 账号 (DCC 适配器) ====================

    @property
    def tripo_region(self) -> str:
        return self._active_service.region if self._active_service is not None else self._url_manager.get_tripo_region()

    @property
    def tripo_env(self) -> str:
        return self._active_service.environment if self._active_service is not None else self._url_manager.get_tripo_env()

    @property
    def tripo_available(self) -> bool:
        """Tripo issued app credentials for the configured region / environment, so the relay can be signed."""
        return app_credentials_for(self.tripo_region, self.tripo_env) is not None

    @property
    def tripo_store(self) -> TripoAccountStore | ScopedAccountStore:
        if self._tripo_store is None:
            if self._regional_store is None:
                self._regional_store = RegionalAccountStore(_tripo_account_path())
                self._regional_store.migrate(self.base_url)
            self._tripo_store = ScopedAccountStore(self._regional_store, self._active_service or self._service_scope())
        return self._tripo_store

    @property
    def tripo_logged_in(self) -> bool:
        return bool(self.tripo_token)

    def tripo_dcc_client(self) -> TripoDccClient | None:
        """Adapter client for the configured region / environment; ``None`` without app credentials."""
        region, env = self.tripo_region, self.tripo_env
        app = app_credentials_for(region, env)
        if app is None:
            return None
        return TripoDccClient(adapter_base_url(region, env), app)

    def login_tripo(self) -> None:
        if self.region_detecting:
            return
        if self.tripo_logged_in:
            return
        self.tripo_login.begin_login()

    def cancel_tripo_login(self) -> None:
        self.tripo_login.cancel()

    def logout_tripo(self) -> None:
        self.tripo_login.revoke()

    def open_tripo_verification_page(self) -> bool:
        """Bring the pending authorization page back; the card also shows the code."""
        return self.tripo_login.open_verification_page()

    def copy_tripo_user_code(self) -> bool:
        return self.tripo_login.copy_user_code()

    def open_tripo_developers_site(self) -> bool:
        return self.tripo_login.open_developers_site()

    def open_tripo_recharge_page(self) -> bool:
        return self.tripo_login.open_recharge_page()

    def restore_tripo_session(self) -> None:
        """Pick up the key saved by an earlier device authorization; wallet and profile are fetched in the background."""
        record = self.tripo_store.load()
        self.tripo_record = record
        if record is not None and record.api_key:
            if self.tripo_token != record.api_key and not self._active_dev_token:
                self._clear_access_state()
            self._tripo_token = record.api_key
            self._show_key_name(record.key_name)
        if not self.tripo_token:  # neither a saved key nor the development override
            return
        self.fetch_credits()
        self.verify_login_state()
        Timer.put(_report_device_statistics)

    def _show_key_name(self, key_name: str) -> None:
        """Until the DCC profile arrives (or when it cannot), the account is shown by its key name."""
        if key_name and not self.account_id:
            self.nickname = key_name

    def apply_tripo_login(
        self,
        *,
        api_key: str,
        key_name: str,
        balance: TripoBalance,
        region: str,
        env: str,
        request_revision: int | None = None,
    ) -> None:
        """Store an approved key and the wallet that accepted it (called from the login worker)."""
        record = TripoAccountRecord(
            api_key=api_key,
            key_name=key_name,
            region=region,
            env=env,
            client_id=balance.client_id,
            user_id=balance.user_id,
        )
        with self._session_lock:
            if request_revision is not None and request_revision != self._session_revision:
                return
            self.tripo_store.save(record)
            self._session_revision += 1
            self._clear_access_state()
            self.tripo_record = record
            self._pending_exchange_store = None
            self._tripo_token = api_key
            self.tripo_balance = balance
            self._balance_key = key_fingerprint(api_key)
            self._rejected_key = ""
            self._show_key_name(key_name)
            revision = self._session_revision
        self.push_notification("info", "Tripo account connected")
        logger.info("[AccountAuth] Tripo wallet accepted key_fp=%s region=%s env=%s revision=%s; backend verification queued",
                    key_fingerprint(api_key), region, env, revision)

        def finish_login() -> None:
            # URLs and development-key overrides are Blender preferences.
            # Resolve them on the main thread, after the worker stores the key.
            with self._session_lock:
                if self._session_revision != revision:
                    logger.info("[AccountAuth] skipped obsolete login completion revision=%s", revision)
                    return
            self.verify_login_state(retries=2)
            _report_device_statistics()

        Timer.put(finish_login)

    def sign_out_tripo(self) -> None:
        """Forget the key locally (it stays valid on the Tripo side until the user deletes it there).

        The profile and LLM key came with that key, so they go too.
        """
        with self._session_lock:
            scope = self.session_scope
            if scope is not None:
                self._regional_credentials.pop(scope, None)
            self._tripo_token = ""
            self._active_dev_token = ""
            self.tripo_balance = None
            self._balance_key = ""
            self.tripo_store.sign_out()
            self.tripo_record = None
            self._clear_profile()
            # An exchange id belongs to the account that opened it; another account cannot replay it.
            self._pending_exchange_store = None
        # A finished authorization must not read as "still connecting" once the key is gone.
        self.tripo_login.clear_outcome()

    # ==================== 单例和初始化 ====================

    @classmethod
    def get_instance(cls) -> "Self":
        if cls._INSTANCE is None:
            with cls._LOCK:
                if cls._INSTANCE is None:
                    cls._INSTANCE = cls()
        return cls._INSTANCE

    def init(self):
        if self.initialized:
            return
        self.init_force()

    def init_force(self):
        logger.debug("初始化账户")
        self.initialized = True
        self.fetch_model_list()

    # ==================== 错误管理 ====================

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

    # ==================== 登录状态 ====================

    def is_logged_in(self) -> bool:
        return self.logged_in

    def is_waiting_for_login(self) -> bool:
        return self.waiting_for_login

    # ==================== 登录/登出 ====================

    def login(self):
        """Start the Tripo device authorization; the approved key is the whole session."""
        self.login_tripo()

    def logout(self):
        """Forget the key, wallet, profile and LLM key locally; nothing is revoked server-side."""
        self.tripo_login.revoke()

    def _clear_profile(self) -> None:
        """Drop everything that came with the key; the next key fetches its own state."""
        with self._session_lock:
            self._session_revision += 1
            self.nickname = "Not Login"
            self.account_id = ""
            self._auth_info = {}
            self.llm_key = ""
            self.genesis_cp = None
            self._clear_access_state()

    def _clear_access_state(self) -> None:
        self._experimental_features_enabled = False
        self.vip_state = None
        self.vip_redeem_status = "IDLE"
        self._vip_redeem_attempt = None
        self.vip_purchases.reset()

    def verify_login_state(self, *, retries: int = 0, refresh_credits_after: bool = False) -> bool:
        """Fetch the profile and LLM key of the signed-in key from ``/v1/auth/state`` in a worker.

        Returns whether a request was started: nothing is sent without a
        signable key. An authentication rejection means the key is unusable,
        so the session ends and the user is asked to log in again. Late
        replies never dress a newer session or a newer profile save.
        """
        # Preference-backed URL / key resolution belongs to the caller thread.
        with self._session_lock:
            origin = self.base_url
            credential = self.backend_credential
            if not credential:
                return False
            identity = self._session_revision
            profile_revision = self._profile_revision
            self._login_state_serial += 1
            login_serial = self._login_state_serial
        logger.info("[AccountAuth] verify start key_fp=%s revision=%s retries=%s",
                    credential.fingerprint, identity, max(0, retries))

        def current_session() -> bool:
            return self._session_revision == identity

        def _verify() -> None:
            remaining_retries = max(0, retries)
            while True:
                with self._session_lock:
                    if not current_session():
                        logger.info("[AccountAuth] stopped obsolete verification key_fp=%s revision=%s",
                                    credential.fingerprint, identity)
                        return
                try:
                    result = fetch_login_state(origin, credential)
                except Exception:
                    traceback.print_exc()
                    with self._session_lock:
                        if current_session():
                            if refresh_credits_after:
                                self.account_balances_loading = False
                            self.push_error("Network connection failed")
                    return
                if not result.session_invalid or remaining_retries == 0:
                    break
                logger.warning(
                    "[AccountAuth] backend rejected key_fp=%s code=%s errCode=%s; retries_remaining=%s",
                    credential.fingerprint, result.code, result.err_code, remaining_retries,
                )
                remaining_retries -= 1
                time.sleep(1.0)

            with self._session_lock:
                if not current_session():
                    return  # Late replies cannot restore or overwrite another session.
                if result.ok:
                    if self._profile_revision != profile_revision:
                        if refresh_credits_after:
                            self.account_balances_loading = False
                        return  # A profile save completed after this GET started.
                    self._apply_login_state(result, origin=origin, login_serial=login_serial)
                    if refresh_credits_after:
                        Timer.put(lambda: self.fetch_credits(notify_balances=True) if current_session() else None)
                    return
                if result.session_invalid:
                    if refresh_credits_after:
                        self.account_balances_loading = False
                    logger.warning(
                        "[AccountAuth] backend verification rejected session key_fp=%s revision=%s code=%s errCode=%s; sign-out queued",
                        credential.fingerprint, identity, result.code, result.err_code,
                    )

                    def reject_session() -> None:
                        # The rejection handler resolves the active preference-backed key.
                        # A queued rejection must never clear a newer login.
                        with self._session_lock:
                            if not current_session():
                                return
                            if result.token_expired:
                                self.on_session_rejected(ToeknExpiredException("Token expired!"))
                            else:
                                self.on_session_rejected(AuthFailedException("Authentication failed!"))

                    Timer.put(reject_session)
                    return

            logger.warning(
                "Login state check failed: code=%s errCode=%s", result.code, result.err_code
            )
            with self._session_lock:
                if refresh_credits_after and current_session():
                    self.account_balances_loading = False
                    self.push_error("Account refresh failed")

        try:
            Thread(target=_verify, daemon=True).start()
        except Exception:
            if refresh_credits_after:
                self.account_balances_loading = False
            self.push_error("Account refresh failed")
            return False
        return True

    def refresh_account_balances(self) -> bool:
        """Refresh Genesis CP first, then the Tripo wallet and report both final balances."""
        if self.account_balances_loading:
            return False
        self.account_balances_loading = True
        if self.verify_login_state(refresh_credits_after=True):
            return True
        self.account_balances_loading = False
        return False

    def _apply_login_state(self, result: LoginStateResult, *, origin: str, login_serial: int) -> None:
        """Take the server profile as the whole truth about the account; the Tripo wallet comes from Tripo."""
        profile = dict(result.profile)
        self.nickname = profile.get("nickname", self.nickname)
        self._apply_profile_identity(profile, origin=origin)
        profile.update(id=self.account_id, nickname=self.nickname, _profile_origin=origin)
        self._auth_info = profile
        self.llm_key = result.llm_key
        self.genesis_cp = result.genesis_cp
        if login_serial > self._access_state_serial:
            self.vip_state = result.vip
            self._experimental_features_enabled = profile.get("experimentalFeaturesEnabled") is True
            self._access_state_serial = login_serial
        _redraw_account_preferences()

    def redeem_vip(self, code: str) -> bool:
        """Redeem once in the active session and reuse the request ID after a lost reply."""
        normalized = normalize_vip_code(code)
        if not normalized:
            if release_features.PRO_MEMBERSHIP_UI_ENABLED:
                self.push_error(_T("Enter a valid PRO redemption code"))
            return False
        with self._session_lock:
            credential = self.backend_credential
            vip = self.vip_state
            if not credential or vip is None or not vip.allows_vip1 or self.vip_redeem_status == "PENDING":
                return False
            self.vip_purchases.sync_session()
            if self.vip_purchases.blocks_redemption:
                return False
            origin, revision = self.base_url, self._session_revision
            attempt = self._vip_redeem_attempt
            if attempt is None or attempt[0] != normalized:
                attempt = (normalized, str(uuid4()))
                self._vip_redeem_attempt = attempt
            req_id = attempt[1]
            self.vip_redeem_status = "PENDING"

        def redeem() -> None:
            try:
                state = request_vip_redeem(origin, credential, normalized, req_id)
            except (AuthFailedException, ToeknExpiredException) as error:
                with self._session_lock:
                    if self._session_revision == revision:
                        self.on_session_rejected(error)
            except Exception as error:
                logger.warning("[VIP] redemption %s failed (%s)", req_id, type(error).__name__)
                with self._session_lock:
                    if self._session_revision == revision:
                        self.vip_redeem_status = "FAILED"
                        if release_features.PRO_MEMBERSHIP_UI_ENABLED:
                            message = error if isinstance(error, StudioException) else "PRO redemption failed. Try again."
                            self.push_error(message)
            else:
                with self._session_lock:
                    if self._session_revision != revision:
                        return
                    # Ignore profile reads started before this membership change.
                    self._profile_revision += 1
                    self.vip_state = state
                    self.vip_redeem_status = "SUCCESS"
                    self._vip_redeem_attempt = None
                    if release_features.PRO_MEMBERSHIP_UI_ENABLED:
                        self.push_notification("info", TranslatableNotice("PRO membership redeemed"))
                Timer.put(lambda: self.verify_login_state() if self._session_revision == revision else None)
            finally:
                _redraw_account_preferences()

        try:
            Thread(target=redeem, name="InfHeartOS-vip-redeem", daemon=True).start()
        except RuntimeError:
            with self._session_lock:
                if self._session_revision == revision:
                    self.vip_redeem_status = "FAILED"
                    if release_features.PRO_MEMBERSHIP_UI_ENABLED:
                        self.push_error("PRO redemption failed. Try again.")
            return False
        return True

    def reset_llm_key(self) -> bool:
        """Rotate the official LLM key through ``/v1/auth/api-key/reset`` in a worker; returns whether a request was started.

        The reply carries the new key (and the current genesis_cp balance) for
        the session that asked; a reply that arrives after a sign-out or a new
        key is dropped, and an authentication rejection ends the session like
        any other ``-4`` reply.
        """
        with self._session_lock:
            origin = self.base_url
            credential = self.backend_credential
            if not credential:
                return False
            identity = self._session_revision

        def current_session() -> bool:
            return self._session_revision == identity

        def _reset() -> None:
            try:
                result = reset_llm_key(origin, credential)
            except Exception as exc:
                logger.warning("[Account] LLM key reset failed (%s)", type(exc).__name__)
                with self._session_lock:
                    if current_session():
                        self.push_error("Network connection failed")
                return
            with self._session_lock:
                if not current_session():
                    return
                if result.ok:
                    self.llm_key = result.llm_key
                    if result.genesis_cp is not None:
                        self.genesis_cp = result.genesis_cp
                    self.push_notification("info", _T("LLM key reset"))
                    return
                if result.session_invalid:
                    if result.token_expired:
                        self.on_session_rejected(ToeknExpiredException("Token expired!"))
                    else:
                        self.on_session_rejected(AuthFailedException("Authentication failed!"))
                    return
            self.push_error(result.err_msg or _T("LLM key reset failed"))

        Thread(target=_reset, daemon=True).start()
        return True

    # ==================== genesis_cp (官方 LLM 的结算货币) ====================

    @property
    def pending_exchange_store(self) -> PendingExchangeStore:
        if self._pending_exchange_store is None:
            scope = self.session_scope
            name = f"pending_exchange_{scope.cache_key}.json" if scope is not None else PENDING_EXCHANGE_FILE
            path = _tripo_account_path().with_name(name)
            self._pending_exchange_store = PendingExchangeStore(path)
        return self._pending_exchange_store

    def exchange_genesis_cp(self, pack: int) -> bool:
        """Buy a genesis_cp pack with Tripo credits in a worker; returns whether a request was started.

        The request id is written to disk before anything is sent and reused
        until the backend reports an outcome: transport failures, a running
        exchange (429) and any internal backend error (``-3``) keep it; ``SUCCESS``,
        ``FAILED``, a manual review (``REVIEW`` / ``-6003``) and any other business
        refusal spend it. A pending
        exchange is replayed as it was recorded, whatever pack is asked for now.
        One exchange runs at a time; the UI polls ``exchange_busy``.
        """
        if pack not in EXCHANGE_PACKS:
            raise ValueError(f"Unsupported exchange pack: {pack}")
        with self._session_lock:
            origin = self.base_url
            credential = self.backend_credential
            if not credential or self.session_scope is None:
                return False
            exchange_lock = self._exchange_lock
            if not exchange_lock.acquire(blocking=False):
                return False
            store = self.pending_exchange_store
            pending = store.load()
            if pending is None:
                pending = PendingExchange(req_id=str(uuid4()), pack=pack, created_at=time.time())
                store.save(pending)
            self.exchange_busy = True
            _redraw_account_preferences()
            identity = self._session_revision
            scope = self.session_scope
        # The usage history files the coming credit drop under exchanges; a refusal takes it back.
        charge = "exchange:" + pending.req_id
        self.note_usage_charge(scope, charge, "exchange", exchange_quote(pending.pack).cost_credits)

        def current_session() -> bool:
            return self._session_revision == identity

        def clear_pending() -> None:
            # Call under _session_lock: a replay from before a region roundtrip
            # must not remove a newer exchange written through another store instance.
            current = store.load()
            if current is not None and current.req_id == pending.req_id:
                store.clear()

        def _exchange() -> None:
            try:
                result = request_genesis_cp_exchange(origin, credential, pending.pack, pending.req_id)
            except (ExchangeInProgressException, ExchangeUnsettledException, BackendUnavailableException) as exc:
                # The backend has not settled this id: keep it and let the user try again shortly.
                if current_session():
                    self.push_error(exc)
            except (AuthFailedException, ToeknExpiredException) as exc:
                with self._session_lock:
                    if current_session():
                        self.on_session_rejected(exc)
            except StudioException as exc:
                # A business refusal (balance, deprecated endpoint, ...) is an outcome: the id is spent.
                self.drop_usage_charge(scope, charge)
                with self._session_lock:
                    clear_pending()
                    if current_session():
                        self.push_error(exc)
            except Exception as exc:
                # Transport failure or an unreadable reply: the outcome is unknown, the id must be replayed.
                logger.warning("[GenesisCP] exchange %s failed (%s)", pending.req_id, type(exc).__name__)
                if current_session():
                    self.push_error("Network connection failed")
            else:
                with self._session_lock:
                    if not current_session():
                        if result.succeeded or result.failed or result.under_review:
                            clear_pending()
                        return
                    if result.succeeded:
                        clear_pending()
                        self.genesis_cp = result.genesis_cp
                        self.push_notification(
                            "info",
                            TranslatableNotice(
                                "Exchanged {credit} Genesis CP",
                                credit=format_genesis_cp(result.credit),
                            ),
                        )
                        Timer.put(lambda: self.fetch_credits() if current_session() else None)
                    elif result.failed:
                        clear_pending()
                        self.drop_usage_charge(scope, charge)
                        self.push_error(GenesisCpExchangeFailedException())
                    elif result.under_review:
                        # A replay only reads REVIEW back and it does not block the next exchange.
                        clear_pending()
                        self.push_error(GenesisCpExchangeReviewException())
                    else:
                        self.push_notification("warning", _T("The exchange is still processing; try again in a moment"))
            finally:
                if current_session():
                    self.exchange_busy = False
                exchange_lock.release()
                _redraw_account_preferences()

        Thread(target=_exchange, daemon=True).start()
        return True

    def refresh_genesis_cp(self) -> bool:
        """Re-read ``/v1/auth/state`` because official-model usage moved the balance; returns whether a fetch started.

        Called on the main thread after each official request settles. The
        backend has no balance endpoint of its own, so the whole state (profile,
        key, genesis_cp) is fetched again; at most one fetch per
        ``_GENESIS_CP_REFRESH_SECONDS`` keeps an agent's tool loop from turning
        into a stream of adapter ``/userinfo`` calls.
        """
        now = time.monotonic()
        if now < self._genesis_cp_refresh_after:
            return False
        if not self.verify_login_state():
            return False
        self._genesis_cp_refresh_after = now + _GENESIS_CP_REFRESH_SECONDS
        return True

    def on_session_rejected(self, error: Exception, backend: str = LEGACY_BACKEND) -> None:
        """A request was refused as unauthenticated (DCC ``-4`` or Tripo ``6103``).

        Both services are used with the same key, so either rejection ends the
        one session: the key, wallet, profile and LLM key are dropped and the
        error is surfaced once per key, however many workers report it. Safe to
        call from worker threads: it only touches plain fields and the error
        queue.
        """
        with self._session_lock:
            fingerprint = key_fingerprint(self.tripo_token)
            if not fingerprint or fingerprint == self._rejected_key:
                return
            self._rejected_key = fingerprint
            logger.warning(
                "[AccountAuth] clearing session backend=%s error_type=%s key_fp=%s revision=%s",
                backend, type(error).__name__, fingerprint, self._session_revision,
            )
            self.sign_out_tripo()
        self.push_error(error)

    # ==================== 账户资料 ====================

    def _apply_profile_identity(self, data: dict, *, origin: str | None = None) -> None:
        """Retain a stable backend identity; never infer identity from nickname/token."""
        if origin is not None:
            if str(getattr(self, "account_origin", "")).rstrip("/").lower() != str(origin).rstrip("/").lower():
                self.account_id = ""
            self.account_origin = origin
        for field in ("id", "user_id", "userId", "account_id", "accountId"):
            value = data.get(field)
            if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip():
                self.account_id = str(value).strip()
                break
        # Keep one normalized server snapshot for the HUD/card. Reset optional
        # fields on every login so a second account cannot inherit the first
        # account's tier, XP, recharge count, or portrait.
        payload = data if isinstance(data, dict) else {}
        self.recharge_count = _non_negative_number(payload.get("rechargeCount"), 0)
        self.avatar = _text_value(payload, ("avatar", "avatarUrl"), "")
        self.account_tier = _text_value(payload, ("tier", "levelName", "membership"), "")
        self.account_level = int(_non_negative_number(payload.get("level"), 0))
        self.account_current_xp = _non_negative_number(
            _first_value(payload, ("currentXp", "xp", "experience")), 0)
        self.account_next_xp = _non_negative_number(
            _first_value(payload, ("nextXp", "nextLevelXp")), 0)
        prepare_account(self)

    def apply_profile_update(self, data: dict, *, request_key: str,
                             request_origin: str, request_revision: int | None = None) -> None:
        """Apply a LoginVo to the session the edit was made in; ``request_key`` is that session's key fingerprint.

        The reply also carries the LLM key and the genesis_cp balance; they
        refresh the cached values and stay out of the profile snapshot.
        """
        with self._session_lock:
            if (not self.logged_in or self.session_key != request_key
                    or self.base_url != request_origin
                    or (request_revision is not None and self._session_revision != request_revision)):
                raise RuntimeError("Account changed. Please choose the avatar or edit the profile again.")
            vo = parse_login_vo(data)
            updated = dict(self._auth_info)
            updated.update(vo.profile)
            updated["_profile_origin"] = request_origin
            self._profile_revision += 1
            self._auth_info = updated
            self.nickname = updated.get("nickname", self.nickname)
            self._apply_profile_identity(updated, origin=request_origin)
            if vo.llm_key:
                self.llm_key = vo.llm_key
            if vo.genesis_cp is not None:
                self.genesis_cp = vo.genesis_cp

    # ==================== 服务连接检测 ====================

    def ping_once(self) -> None:
        """Reachability of the addon backend plus its release version, in one worker.

        The version probe needs no login. In the development environment a
        backend older than 6.0.0 (no signed session yet) sets
        ``backend_outdated``, which empties ``backend_credential`` so no signed
        request is sent to be answered with ``-4``; production only logs it. A
        failed probe changes nothing; an unreadable version does not establish
        incompatibility. The reply's ``Date`` header is logged
        when it is far from the local clock (troubleshooting, not correction).
        """
        origin = self.base_url
        url = f"{origin}/v1/model/list"
        headers = {
            "Content-Type": "application/json",
        }
        development = self._url_manager.is_dev_environment()
        revision = self._session_revision

        def job() -> None:
            try:
                session = get_session()
                resp = session.get(url, headers=headers, timeout=2)
                with self._session_lock:
                    if self._session_revision == revision:
                        self.services_connected = resp.status_code == 200
            except Exception:
                with self._session_lock:
                    if self._session_revision == revision:
                        self.services_connected = False
            try:
                probe = fetch_backend_version(origin)
            except Exception as exc:
                logger.warning("[Account] backend-version probe failed (%s: %s)", type(exc).__name__, exc)
                return
            with self._session_lock:
                if self._session_revision != revision:
                    return
                self.backend_version = probe.version
                outdated = is_outdated(probe.version)
                logger.info("[Account] backend %s version %s%s", origin, probe.version, " (below 6.0.0)" if outdated else "")
                if probe.clock_skew is not None and abs(probe.clock_skew) >= _CLOCK_SKEW_WARNING_SECONDS:
                    logger.warning("[Account] backend clock is %.0f s from the local clock", probe.clock_skew)
                self.backend_outdated = development and outdated
                if self.backend_outdated:
                    self.push_notification(
                        "warning",
                        _T("The development backend (v{version}) predates this plugin; signed requests are paused").format(
                            version=probe.version
                        ),
                    )

        Thread(target=job, daemon=True).start()

    # ==================== 积分管理 ====================

    def fetch_credits(self, *, notify_balances: bool = False) -> bool:
        """Refresh the Tripo wallet in a worker; returns whether a request was started.

        The only balance is Tripo's ``/balance``. Key and adapter client are
        resolved on the caller (main) thread; one request is in flight at a
        time and the UI polls ``credits_loading``. A reply that arrives after a
        sign-out or a new key is dropped.
        """
        with self._session_lock:
            api_key = self.tripo_token
            if not api_key:
                self.tripo_balance = None
                if notify_balances:
                    self.account_balances_loading = False
                return False
            client = self.tripo_dcc_client()
            if client is None:
                if notify_balances:
                    self.account_balances_loading = False
                return False
            fetch_lock = self._credits_fetch_lock
            if not fetch_lock.acquire(blocking=False):
                if notify_balances:
                    self.account_balances_loading = False
                return False
            self.credits_loading = True
            revision = self._session_revision

        def current_account() -> bool:
            return self._session_revision == revision

        def _fetch() -> None:
            try:
                balance = client.balance(api_key)
            except AuthFailedException as exc:
                with self._session_lock:
                    if current_account():
                        self.on_session_rejected(exc, TRIPO_BACKEND)
            except (requests.ConnectionError, requests.Timeout, ConnectionError) as exc:
                logger.warning("[TripoDCC] balance refresh failed: %s", format_network_error(exc))
                if current_account():
                    self.push_error("Network connection failed")
            except Exception as exc:
                logger.warning("[TripoDCC] balance refresh failed: %s", format_network_error(exc))
                if current_account():
                    self.push_error("Credits fetch failed")
            else:
                with self._session_lock:
                    if current_account():
                        self.tripo_balance = balance
                        self._balance_key = key_fingerprint(api_key)
                        succeeded_until = time.monotonic() + 3.0
                        self.credits_refresh_succeeded_until = succeeded_until
                        if notify_balances:
                            credits_text = format_credits(balance.available_credits)
                            genesis_cp_text = format_genesis_cp(self.genesis_cp) or "--"

                            def _notify_balances_refreshed() -> None:
                                if not current_account():
                                    return
                                message = _T("Refreshed: Tripo {credits} | Genesis {genesis_cp}").format(
                                    credits=credits_text, genesis_cp=genesis_cp_text
                                )
                                self.push_notification("success", message)

                            Timer.put(_notify_balances_refreshed)
                        _redraw_account_preferences()
            finally:
                if self._credits_fetch_lock is fetch_lock:
                    self.credits_loading = False
                    if notify_balances and current_account():
                        self.account_balances_loading = False
                fetch_lock.release()

        try:
            Thread(target=_fetch, daemon=True).start()
        except Exception:
            self.credits_loading = False
            if notify_balances:
                self.account_balances_loading = False
            fetch_lock.release()
            self.push_error("Credits fetch failed")
            return False
        return True

    # ==================== 模型列表管理 ====================

    @property
    def is_model_list_ready(self) -> bool:
        return self._model_catalog_ready

    def fetch_model_list_if_needed(self) -> None:
        """面板打开时调用：已成功拉取则跳过。"""
        if self.is_model_list_ready:
            return
        self.fetch_model_list()

    def fetch_model_list(self, force: bool = False) -> None:
        with self._session_lock:
            if self.model_list_loading or (self.is_model_list_ready and not force):
                return
            origin = self.base_url
            revision = self._session_revision
            self._catalog_request_serial += 1
            token = self._catalog_request_serial
            self._catalog_loading_token = token
            self.model_list_loading = True

        def _fetch_model_list() -> None:
            try:
                with self._session_lock:
                    if self._catalog_loading_token != token or self._session_revision != revision:
                        return
                url = f"{origin}/v1/model/list"
                headers = {
                    "Content-Type": "application/json",
                }
                try:
                    session = get_session()
                    resp = session.get(url, headers=headers)
                except requests.ConnectionError as exc:
                    logger.warning(
                        "Model list request failed: %s",
                        format_network_error(exc, url=url),
                    )
                    with self._session_lock:
                        if self._session_revision == revision:
                            self.push_error(_T("Network connection failed"))
                    return
                except Exception as exc:
                    logger.error(
                        "Model list request failed: %s",
                        format_network_error(exc, url=url),
                    )
                    with self._session_lock:
                        if self._session_revision == revision:
                            self.push_error(_T("Network connection failed"))
                    return

                with self._session_lock:
                    if self._session_revision != revision:
                        return
                    if resp.status_code == 404:
                        self.push_error(_T("Model list fetch failed"))
                        return
                    if resp.status_code == 502:
                        self.push_error(_T("Server Error: Bad Gateway"))
                        return

                    resp.raise_for_status()

                    if resp.status_code == 200:
                        resp_json: dict = resp.json()
                        code = resp_json.get("code")
                        err_msg = resp_json.get("errMsg")

                        if code != 0:
                            self.push_error(_T("Model list fetch failed") + ": " + err_msg)
                            return

                        data = resp_json.get("data", {})
                        data = data if isinstance(data, dict) else {}
                        image_models = BackendImageModel.parse_image_models(data.get("imageModel", {}))
                        video_models = BackendImageModel.parse_image_models(data.get("videoModel", {}))
                        models_3d = Backend3DModel.parse_3d_models(data.get("3dModel", {}))

                        registry = ModelRegistry.get_instance()
                        image_sync = registry.sync_image_models_from_backend(image_models)
                        video_sync = registry.sync_video_models_from_backend(video_models)
                        sync_3d = registry.sync_3d_models_from_backend(models_3d)
                        self._apply_backend_pricing(image_sync, video_sync, sync_3d)

                        self.price_table = self._build_price_table(image_sync, video_sync, sync_3d)
                        self._model_catalog_ready = True
                        logger.info(
                            f"Model list synced: {image_sync.get('model_count', 0)} image models, "
                            f"{len(video_sync.get('pricing', {}))} video models, "
                            f"{len(registry.list_models(category='MODEL_GENERATION'))} 3d models"
                        )
                    else:
                        self.push_error(_T("Model list fetch failed") + ": " + resp.text)
            finally:
                with self._session_lock:
                    if self._catalog_loading_token == token:
                        self._catalog_loading_token = None
                        self.model_list_loading = False

        try:
            Thread(target=_fetch_model_list, daemon=True).start()
        except Exception:
            with self._session_lock:
                if self._catalog_loading_token == token:
                    self._catalog_loading_token = None
                    self.model_list_loading = False
                    self.push_error(_T("Model list fetch failed"))

    def _apply_backend_pricing(self, image_sync: dict[str, Any], video_sync: dict[str, Any], sync_3d: dict[str, Any]) -> None:
        """将注册表同步出的价格 / 提交 ID / id 映射注入定价服务与注册表。"""
        pricing_data: dict[str, Any] = {}
        pricing_data.update(image_sync.get("pricing", {}))
        pricing_data.update(video_sync.get("pricing", {}))
        pricing_data.update(sync_3d.get("pricing", {}))

        submit_id_data: dict[str, str] = {}
        submit_id_data.update(image_sync.get("submit_ids", {}))
        submit_id_data.update(video_sync.get("submit_ids", {}))
        submit_id_data.update(sync_3d.get("submit_ids", {}))

        id_map: dict[str, str] = {}
        id_map.update(image_sync.get("id_map", {}))
        id_map.update(video_sync.get("id_map", {}))
        id_map.update(sync_3d.get("id_map", {}))

        PricingService.get_instance().update_from_backend(pricing_data)
        registry = ModelRegistry.get_instance()
        registry.update_id_to_name(id_map)
        registry.update_submit_ids(submit_id_data)

    def _build_price_table(self, image_sync: dict[str, Any], video_sync: dict[str, Any], sync_3d: dict[str, Any]) -> list[dict]:
        rows: list[dict] = []
        for model_name, price_config in image_sync.get("pricing", {}).items():
            rows.append({
                "modelName": model_name,
                "priceConfigJson": deepcopy(price_config),
            })
        for model_name, price_config in video_sync.get("pricing", {}).items():
            rows.append({
                "modelName": model_name,
                "priceConfigJson": deepcopy(price_config),
            })
        for model_name, price_config in sync_3d.get("pricing", {}).items():
            rows.append({
                "modelName": model_name,
                "priceConfigJson": deepcopy(price_config),
            })
        return rows

    # ==================== 任务状态查询 ====================

    def add_task_ids_to_fetch_status_threaded(self, task_ids: list[str], backend: str = LEGACY_BACKEND):
        """``task_ids`` are our request IDs; a task registered with a query keeps it."""
        self.task_poller.add_pending_task_ids(task_ids, backend)

    def add_task_queries_to_fetch_status_threaded(self, queries: list[TaskQuery], backend: str = LEGACY_BACKEND):
        """Relay tasks are queried with their Tripo task ID and kind next to our request ID."""
        self.task_poller.add_pending_queries(queries, backend)

    def remove_task_ids_from_status_poller(self, task_ids: list[str]):
        self.task_poller.remove_pending_task_ids(task_ids)

    def remove_task_queries_from_status_poller(self, queries: list[TaskQuery]) -> None:
        self.task_poller.remove_pending_queries(queries)

    def add_task_ids_to_fetch_status_now(self, task_ids: list[str], backend: str = LEGACY_BACKEND):
        # 合并进轮询线程而不是每次起线程, 每个后端同一时刻只保留一个请求在途
        self.task_poller.request_sync(task_ids, backend)

    def refresh_pending_task_status_now(self) -> int:
        return self.task_poller.request_refresh()

    def fetch_task_history(self, task_ids: list[str], scope: SessionScope | None = None) -> dict[str, TaskHistoryData]:
        return self.task_history.fetch_task_history(task_ids, scope=scope)
