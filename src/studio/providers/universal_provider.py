import threading
import requests
from typing import Any, Callable, Optional
from .base import BaseProvider
from .builders import BuilderRegistry, ProviderRequest, RequestData
from .parsers import ParserRegistry
from .validators import ModelValidatorRegistry, ProviderValidationContext
from ..account.task_auth import TaskAuth
from ..config.model_registry import ModelConfig
from ..core.exception import AsyncTaskSubmitted, RateLimitedException
from ... import logger
from ...network import get_session

# 限流重发: 最多 8 次, 无 Retry-After 时从 5 秒起翻倍; 单次等待限制在 1~60 秒, 最坏约 5 分钟
_RATE_LIMIT_MAX_RETRIES = 8
_RATE_LIMIT_BASE_DELAY = 5.0
_RATE_LIMIT_MIN_DELAY = 1.0
_RATE_LIMIT_MAX_DELAY = 60.0


def _rate_limit_delay(retry_after: Optional[float], attempt: int) -> float:
    """第 ``attempt`` 次重发前的等待秒数: 优先服务端的 Retry-After, 否则指数退避。"""
    delay = retry_after if retry_after is not None else _RATE_LIMIT_BASE_DELAY * 2 ** (attempt - 1)
    return min(max(delay, _RATE_LIMIT_MIN_DELAY), _RATE_LIMIT_MAX_DELAY)


class UniversalProvider(BaseProvider):
    """通用 Provider

    根据模型配置动态加载对应的 Validator、Builder 和 Parser，
    实现统一的校验、请求发送和响应处理。

    支持多种模态：
    - 图像(生成、编辑、风格迁移)
    - 音频(生成、转换、语音识别)
    - 视频(生成、编辑、转换)
    - 文本(生成、翻译、摘要)
    """

    def __init__(
        self,
        model_config: ModelConfig,
        task_id: str,
        auth: TaskAuth,
    ):
        """初始化通用 Provider

        Args:
            model_config: 模型配置对象
            task_id: 任务ID
            auth: 任务创建时在主线程冻结的凭证与地址(我方后端会话、模型端点凭证与 URL)

        Raises:
            ValueError: 如果 Builder/Parser 未注册
        """
        self.model_config = model_config
        self.task_id = task_id
        self.auth = auth

        validator_names = model_config.validators or []
        self.validators = [self._get_validator(name) for name in validator_names]
        if self.validators:
            logger.debug(f"Using validators: {validator_names}")

        # 动态加载构建器(优先从 endpoint 配置中获取)
        endpoint = model_config.get_endpoint()
        builder_name = endpoint.get("request_builder") or model_config.request_builder
        self.request_builder = self._get_builder(builder_name)
        logger.debug(f"Using request builder: {self.request_builder}")

        # 动态加载觧析器(优先从 endpoint 配置中获取)
        parser_name = endpoint.get("response_parser") or model_config.response_parser
        logger.debug(f"parser_name:{parser_name}")
        self.response_parser = self._get_parser(parser_name)

        # 限流退避中的等待由取消唤醒
        self._cancel_event = threading.Event()
        # 每次限流退避开始时收到等待秒数, 任务用它展示排队状态
        self.on_rate_limited: Optional[Callable[[float], None]] = None

    def cancel(self) -> None:
        """结束正在进行的限流退避; 已发出的请求不受影响。"""
        self._cancel_event.set()

    def _get_builder(self, builder_name: str):
        """从注册表获取构建器实例"""
        return BuilderRegistry.get(builder_name)

    def _get_parser(self, parser_name: str):
        """从注册表获取解析器实例"""
        return ParserRegistry.get(parser_name)

    def _get_validator(self, validator_name: str):
        """从注册表获取模型校验器实例"""
        return ModelValidatorRegistry.get(validator_name)

    def _validate_params(self, params: dict[str, Any]) -> None:
        """Run configured validators before request building."""
        if not self.validators:
            return
        context = ProviderValidationContext(
            task_id=self.task_id,
            auth=self.auth,
            model_config=self.model_config,
            params=params,
        )
        for validator in self.validators:
            validator.validate(context)

    def execute(self, params: dict[str, Any]) -> Any:
        """执行模型请求(通用方法)

        这是一个通用的执行方法，适用于所有模态和功能：
        - 图像：生成、编辑、风格迁移
        - 音频：生成、转换、语音识别
        - 视频：生成、编辑、转换
        - 文本：生成、翻译、摘要

        Args:
            params: 参数字典，由用户提供，必须包含：
                - action: 功能类型(可选，默认使用 model_config.default_action)
                - 其他模型特定参数

        Returns:
            解析后的响应数据，类型由 ResponseParser 决定：
            - 图像模型：Tuple[str, bytes] (mime_type, image_data)
            - 音频模型：Tuple[str, bytes] (mime_type, audio_data)
            - 视频模型：Tuple[str, bytes] (mime_type, video_data)
            - 文本模型：Tuple[str, str]   (mime_type, text_data)

        Raises:
            requests.RequestException: 网络请求异常
            ValueError: 参数验证失败或 action 不支持
            Exception: 其他异常
        """
        # 1. 运行模型级校验器
        self._validate_params(params)

        # 2. 使用 Builder 构建完整请求
        request_data = self.request_builder.build(
            ProviderRequest(
                task_id=self.task_id,
                auth=self.auth,
                model_config=self.model_config,
                params=params,
            )
        )

        # reqId 属于任务生命周期，统一由 Task.task_id 提供。
        if request_data.attach_request_id:
            request_data.query_params["reqId"] = self.task_id

        # 3. 发送 HTTP 请求并解析响应
        with get_session() as session:
            return self._submit(session, request_data)

    def _submit(self, session: requests.Session, request_data: RequestData) -> Any:
        """发送并解析; 允许限流重发的端点被拒时退避后原样再发, 次数用尽或任务取消时抛出限流异常。"""
        attempt = 0
        while True:
            try:
                return self._parse(self._send(session, request_data), request_data)
            except RateLimitedException as error:
                if not request_data.retry_on_rate_limit or attempt >= _RATE_LIMIT_MAX_RETRIES:
                    raise
                attempt += 1
                if not self._wait_for_retry(error, attempt):
                    raise

    def _wait_for_retry(self, error: RateLimitedException, attempt: int) -> bool:
        """等待一次限流退避; 期间任务被取消时返回 False。"""
        delay = _rate_limit_delay(error.retry_after, attempt)
        logger.warning(
            f"Task {self.task_id} rate limited, retry {attempt}/{_RATE_LIMIT_MAX_RETRIES} in {delay:.0f}s: {error}"
        )
        if self.on_rate_limited is not None:
            self.on_rate_limited(delay)
        return not self._cancel_event.wait(delay)

    def _parse(self, response: requests.Response, request_data: RequestData) -> Any:
        try:
            return self.response_parser.parse(response)
        except AsyncTaskSubmitted as submitted:
            # 解析器只看到端点的响应; 预上传资源集是 builder 知道的, 在这里补给提交结果
            if submitted.resource_set_id is None and request_data.resource_set_id is not None:
                submitted.resource_set_id = request_data.resource_set_id
            raise

    def _send(self, session: requests.Session, request_data: RequestData) -> requests.Response:
        """发出请求; 幂等端点连接失败时带同一请求体(同一 reqId)再发一次。

        只重放连接层失败: 读超时说明后端可能仍在处理, 交给按 reqId 的状态同步确认。
        每次发送都重新签名, 同一 reqId 在后端只受理、只预扣一次。
        """
        try:
            return self._request_once(session, request_data)
        except requests.ConnectionError as exc:
            if not request_data.replay_safe:
                raise
            logger.warning(f"Task {self.task_id} submission connection failed ({type(exc).__name__}); replaying the same reqId")
        return self._request_once(session, request_data)

    @staticmethod
    def _request_once(session: requests.Session, request_data: RequestData) -> requests.Response:
        return session.request(
            method=request_data.method,
            url=request_data.url,
            headers=request_data.headers,
            json=request_data.payload,
            files=request_data.files,
            params=request_data.query_params,
            timeout=request_data.timeout,
            auth=request_data.auth,
        )
