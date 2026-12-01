"""把插件账号(Account)适配成官方 provider 所需的 OfficialBackend。"""

from __future__ import annotations

from ..account import Account
from ..model_services.requests import OFFICIAL_BILLING_SOURCE, UsageRecord, set_balance_probe, set_usage_listener
from ...timer import Timer
from .attachment_transport import set_default_attachment_uploader
from .config import set_official_provider_source
from .official_attachment_uploader import OfficialAttachmentUploader
from .official_provider import OfficialProvider
from .provider_discovery import fetch_openai_models
from .web import set_search_account
from .web.official_search import FrozenSearchAccount


class AccountOfficialBackend:
    """官方 OpenAI 兼容接口的 API key 是 ``/v1/auth/state`` 随资料下发的 LLM key; 模型列表走同一 ``/v1/models``。

    key 为空(后端未下发、未登录或已登出)时官方 provider 不可用, 不发请求。
    """

    def base_url(self) -> str:
        return Account.get_instance().base_url

    def token(self) -> str:
        return Account.get_instance().llm_key

    def binding(self) -> tuple[str, str, str]:
        return Account.get_instance().official_binding()

    def fetch_models(self, base_url: str, token: str) -> list[dict]:
        return fetch_openai_models(base_url, token)


class AccountSearchBinding:
    """Agent web_search 走插件后端的博查转发: 与官方模型同一把 LLM key, 每次搜索扣 genesis_cp。"""

    def __init__(self, provider: OfficialProvider) -> None:
        self._provider = provider

    def credentials(self) -> tuple[str, str]:
        return self._provider.credentials()

    def freeze(self) -> FrozenSearchAccount:
        account = Account.get_instance()
        with account._session_lock:
            base_url, key, owner = account.official_binding()
            revision = account._session_revision

        def refresh() -> None:
            with account._session_lock:
                if account._session_revision == revision:
                    account.refresh_genesis_cp()

        return FrozenSearchAccount(base_url, key, owner, lambda: Timer.put(refresh))

    def balance_changed(self) -> None:
        # 搜索在工具工作线程完成; 余额刷新读偏好设置, 回主线程执行(自带节流)
        Timer.put(Account.get_instance().refresh_genesis_cp)


def refresh_genesis_cp_after_usage(record: UsageRecord) -> None:
    """官方模型的每次请求都可能动了 genesis_cp (扣费或退款): 回主线程重读登录态。

    用量记录产生在模型请求的工作线程; ``Account.refresh_genesis_cp`` 读偏好设置,
    只能在主线程跑, 并自带节流。个人 provider 的请求与账号无关。
    """
    if record.billing_source != OFFICIAL_BILLING_SOURCE:
        return
    Timer.put(Account.get_instance().refresh_genesis_cp)


def install_official_provider() -> OfficialProvider:
    """绑定账号后端并注入官方 provider, 供 agent 包加载时调用(幂等)。

    同时注册账号 OSS 上传器: 任何 ``image_transport: url`` 的模型都经它把附件
    变成公网 URL; 官方 provider 不回退内联, 其余模型未登录或上传失败时传输层
    自行回退内联 base64。用量监听把官方模型的每次请求接到 genesis_cp 余额刷新。
    Agent 的 web_search 也绑定到同一账号, 搜索按次计费后同样刷新余额。
    """
    provider = OfficialProvider.get_instance()
    provider.bind_backend(AccountOfficialBackend())
    set_official_provider_source(provider)
    set_default_attachment_uploader(OfficialAttachmentUploader())
    set_usage_listener(refresh_genesis_cp_after_usage)
    set_balance_probe(lambda: Account.get_instance().genesis_cp)
    set_search_account(AccountSearchBinding(provider))
    return provider
