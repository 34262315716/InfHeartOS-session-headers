from collections.abc import Callable

from ...logger import logger
from .tripo_endpoints import ENV_STAGING, TRIPO_REGION_SELECTABLE, relay_api_base_url
from .service_profiles import ServiceProfile, service_profile


class URLConfigManager:
    """URL 配置管理器(单例)

    职责：
    - 统一管理所有服务 URL
    - 支持正式/测试环境切换
    - 从 preferences 读取配置
    - 提供 URL 构建方法

    """

    # 正式环境固定配置
    PRODUCTION_CONFIG = {
        "help_url": "https://shimo.im/docs/47kgMZ7nj4Sm963V",
        "api_base_url": "https://api-addon.acggit.com",
        "api_version": "v1",
    }

    _instance = None

    def __init__(self):
        """初始化 URL 配置管理器"""
        self._service_listeners: list[Callable[[], None]] = []

    @classmethod
    def get_instance(cls):
        """获取单例实例"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def is_dev_environment(self) -> bool:
        """检查是否使用测试环境

        Returns:
            True 如果使用测试环境，False 使用正式环境
        """
        try:
            from ...utils import get_pref

            pref = get_pref()
            if pref is None:
                return False
            return bool(pref.use_dev_environment)
        except Exception as e:
            logger.warning(f"Failed to get environment setting: {e}, using production")
            return False

    # ==================== 服务切换通知 ====================
    # Holders of per-backend state (the update feed) subscribe here instead of importing
    # the account package, which sits on an import cycle with the preferences.

    def add_service_listener(self, listener: Callable[[], None]) -> None:
        if listener not in self._service_listeners:
            self._service_listeners.append(listener)

    def remove_service_listener(self, listener: Callable[[], None]) -> None:
        if listener in self._service_listeners:
            self._service_listeners.remove(listener)

    def notify_service_changed(self) -> None:
        """The active backend changed region; one failing listener must not stop the others."""
        for listener in tuple(self._service_listeners):
            try:
                listener()
            except Exception as e:
                logger.error(f"Service change listener failed: {e}")

    def get_help_url(self) -> str:
        return self.PRODUCTION_CONFIG["help_url"]

    def get_service_base_url(self, region: str | None = None) -> str:
        if self.is_dev_environment():
            try:
                from ...utils import get_pref

                url = get_pref().dev_api_base_url.strip().rstrip("/")
                if url:
                    return url
            except Exception as e:
                logger.warning(f"Failed to get dev_api_base_url: {e}, using production")
        return self.get_service_profile(region).backend_origin

    def get_service_profile(self, region: str | None = None) -> ServiceProfile:
        return service_profile(region if region is not None else self.get_tripo_region(), self.get_tripo_env())

    def get_service_url(self) -> str:
        base = self.get_service_base_url()
        version = self.PRODUCTION_CONFIG["api_version"]
        return f"{base}/{version}"

    def get_model_api_base_url(self) -> str | None:
        # account 模式使用服务 URL
        return self.get_service_base_url()

    # ==================== Tripo 中转 ====================

    def get_tripo_api_base_url(self) -> str:
        """apiv3 base the model endpoints and the status poller append their entries to.

        Staging uses its selected regional relay. Production can use a manual
        override in development mode.
        """
        environment = self.get_tripo_env()
        if environment == self.TRIPO_ENV_PRODUCTION and self.is_dev_environment():
            try:
                from ...utils import get_pref

                url = get_pref().dev_tripo_api_base_url.strip().rstrip("/")
                if url:
                    return url
            except Exception as e:
                logger.warning(f"Failed to get dev_tripo_api_base_url: {e}, using the region default")
        return relay_api_base_url(self.get_tripo_region(), environment)

    def get_dev_tripo_token(self) -> str:
        """Return the manual production key override for development."""
        if self.is_dev_environment() and self.get_tripo_env() == self.TRIPO_ENV_PRODUCTION:
            try:
                from ...utils import get_pref

                token = get_pref().dev_tripo_token.strip()
                return token if token else ""
            except Exception as e:
                logger.warning(f"Failed to get dev_tripo_token: {e}")
        return ""

    # ==================== Tripo DCC 适配器 ====================
    # 地区 / 环境到主机名的映射在同包的 tripo_endpoints.py;
    # account/tripo_dcc 从那里再导出, config 不反向依赖 account 包。

    TRIPO_REGION_DEFAULT = "cn"
    TRIPO_ENV_PRODUCTION = "production"

    def get_tripo_region(self) -> str:
        """用户选择的 Tripo 站点地区 (``cn`` / ``ov``); 站点不开放切换或偏好不可用时为国内站。"""
        if not TRIPO_REGION_SELECTABLE:
            return self.TRIPO_REGION_DEFAULT
        try:
            from ...utils import get_pref

            pref = get_pref()
            if pref is None:
                return self.TRIPO_REGION_DEFAULT
            region = str(pref.tripo_region or "").strip()
            return region if region in ("cn", "ov") else self.TRIPO_REGION_DEFAULT
        except Exception as e:
            logger.warning(f"Failed to get tripo_region: {e}, using {self.TRIPO_REGION_DEFAULT}")
            return self.TRIPO_REGION_DEFAULT

    def get_tripo_env(self) -> str:
        """Select Tripo staging only while both development switches are on."""
        try:
            # Preferences resolve Studio services during add-on registration.
            from ...utils import get_pref

            pref = get_pref()
            if pref is not None and pref.use_dev_environment and pref.use_tripo_staging:
                return ENV_STAGING
        except (AttributeError, ImportError, KeyError, ReferenceError, RuntimeError):
            pass
        return self.TRIPO_ENV_PRODUCTION
