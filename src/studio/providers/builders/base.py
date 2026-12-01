from abc import ABC, abstractmethod
from typing import Dict, Any, TYPE_CHECKING, Optional
from dataclasses import dataclass, field

from requests.auth import AuthBase

if TYPE_CHECKING:
    from ...account.task_auth import TaskAuth
    from ...config.model_registry import ModelConfig


@dataclass
class RequestData:
    """HTTP 请求数据"""

    url: str
    headers: Dict[str, str]
    payload: Optional[Dict[str, Any]] = None
    files: Optional[list[dict[str, Any]]] = None
    method: str = "POST"
    query_params: Dict[str, str] = field(default_factory=dict)
    timeout: int = 80
    # 我方后端用 ?reqId= 关联任务; 直连第三方时不能把本地 id 带出去
    attach_request_id: bool = True
    # 发送时签名的鉴权钩子 (requests auth=); Tripo DCC 中转要对最终字节签名, 静态 headers 给不了
    auth: Optional[AuthBase] = None
    # 我方后端预上传返回的 setId: Tripo 图生模型 / 图生图的输入图所在资源集, 提交成功后随任务登记,
    # /v2/history 导入该任务时以 resourceSetId 交给后端; 第三方端点本身不收这个字段
    resource_set_id: Optional[int] = None
    # 端点按请求体里的 reqId 幂等(同账户重放只回原任务、不再预扣), 连接失败时可原样再发一次
    replay_safe: bool = False
    # 端点在建任务前就以限流拒绝(不建任务、不扣费), 被限流时可退避后原样再发
    retry_on_rate_limit: bool = False


def pre_upload_resource_set_id(pre_upload_data: Dict[str, Any]) -> Optional[int]:
    """The pre-upload ``setId`` as the backend's int64, or ``None`` when it is not one.

    The set only helps the backend link the input images when it imports the
    Tripo task; a missing or odd value must not stop the submission.
    """
    raw = pre_upload_data.get("setId")
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


@dataclass(frozen=True)
class ProviderRequest:
    """构建 provider 请求所需的显式上下文。

    auth 是任务创建时在主线程冻结的凭证与地址: backend 是我方后端会话(预上传等自有服务
    仍然要用)；endpoint 是模型端点自己的凭证, Tripo 路由时是中转签名器, 其余与 backend
    相同。builder 在 worker 线程里只读这些值, 不再读偏好。task_id、model_config、params
    分别由任务、模型配置和参数系统拥有，避免再混进 credentials dict。
    """

    task_id: str
    auth: "TaskAuth"
    model_config: "ModelConfig"
    params: Dict[str, Any]


class RequestBuilder(ABC):
    """请求构建器抽象基类

    所有请求构建器必须继承此类并实现 build 方法。
    负责构建完整的 HTTP 请求，包括 URL、Headers、Payload 等。
    """

    @abstractmethod
    def build(self, request: ProviderRequest) -> RequestData:
        """构建完整的 HTTP 请求

        Args:
            request: Provider 请求上下文，包含 task_id、auth、model_config、params。

        Returns:
            RequestData 对象，包含完整的请求信息

        Raises:
            ValueError: 参数不合法
        """
        pass
