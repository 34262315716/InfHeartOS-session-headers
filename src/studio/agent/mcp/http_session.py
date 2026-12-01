"""HTTP 会话的结构协议与默认工厂, 供托管下载与网络诊断共用。

真实实现是插件 ``network.get_session()`` 返回的 requests Session(带代理快照与
超时); 单元测试用同构的假对象替换。协议只声明两边实际用到的成员。
"""

from __future__ import annotations

from typing import Callable, Iterable, Mapping, Protocol

import requests
from requests.adapters import HTTPAdapter

try:
    from ....network import get_session
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    get_session = None


class HttpResponse(Protocol):
    status_code: int
    headers: Mapping[str, str]

    @property
    def text(self) -> str: ...

    def iter_content(self, chunk_size: int) -> Iterable[bytes]: ...

    def close(self) -> None: ...


class HttpSession(Protocol):
    def get(self, url: str, **kwargs: object) -> HttpResponse: ...

    def mount(self, prefix: str, adapter: object) -> None: ...


SessionFactory = Callable[[], HttpSession]


def default_session_factory() -> HttpSession:
    """插件内走 network.get_session(代理/超时); 独立加载时退回裸 Session。"""
    if get_session is None:
        return requests.Session()
    return get_session()


def failover_session_factory() -> HttpSession:
    """下载源本身负责重试其它站点，因此单个站点不再叠加 HTTP 重试。"""
    session = default_session_factory()
    session.mount("https://", HTTPAdapter(max_retries=0))
    session.mount("http://", HTTPAdapter(max_retries=0))
    return session


__all__ = [
    "HttpResponse",
    "HttpSession",
    "SessionFactory",
    "default_session_factory",
    "failover_session_factory",
]
