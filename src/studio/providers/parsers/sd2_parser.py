"""SD2 视频生成响应解析器

解析 /v2/service/video 的响应格式：
{
    "responseId": "...",
    "code": 0,
    "data": 580694604421005312
}

由于 v2 API 是异步的（返回 taskId 而非视频数据），
解析器会抛出特定异常以触发异步任务状态轮询。
回传的 taskId 是后端本地的 task_history id, 只作记录; /v2/history 按 reqId 查后端自有任务。
"""

import requests

from .base import ResponseParser
from .utils import _check_response_account_mode
from ...core.exception import AsyncTaskSubmitted, StudioException

from ....logger import logger


class SD2SubmittedException(AsyncTaskSubmitted):
    """SD2 任务已提交异常

    用于通知上层任务已异步提交，需要通过轮询获取结果。
    """

    def __init__(self, backend_task_id: str):
        self.backend_task_id = backend_task_id
        super().__init__(backend_task_id)


class SD2Parser(ResponseParser):
    """SD2 视频生成响应解析器

    解析 /v2/service/video 的响应，提取后端 taskId。
    由于 v2 是异步接口，解析成功后抛出 SD2SubmittedException，
    触发现有的异步任务状态轮询机制。
    """

    def parse(self, response: requests.Response):
        self._check_response(response)

        resp_json = response.json()
        _check_response_account_mode(resp_json)

        task_id = self._extract_task_id(resp_json)
        if not task_id:
            raise SD2APIError("Invalid SD2 response: missing task ID")

        logger.info(f"SD2 video task submitted: backend_task_id={task_id}")
        raise SD2SubmittedException(task_id)

    def _extract_task_id(self, resp_json) -> str:
        if not isinstance(resp_json, dict):
            return ""
        data = resp_json.get("data")
        if isinstance(data, (str, int)):
            return str(data)
        if isinstance(data, dict):
            for key in ("taskId", "reqId", "id"):
                value = data.get(key)
                if value is not None:
                    return str(value)
        return ""

    def _check_response(self, response: requests.Response) -> None:
        code = response.status_code
        if code == 200:
            return
        if code in (401, 403):
            raise SD2APIError("Authentication failed or token expired.")
        if code == 429:
            raise SD2APIError("Rate limit exceeded.")
        if code == 400:
            logger.debug(getattr(response, "text", ""))
            raise SD2APIError("Bad request (400)")
        if code == 502:
            raise SD2APIError("Server Error: Bad Gateway.")
        try:
            j = response.json()
            if isinstance(j, dict) and "errMsg" in j:
                raise SD2APIError(j["errMsg"])
        except SD2APIError:
            raise
        except Exception:
            pass
        raise SD2APIError(f"API request failed with status {code}")


class SD2APIError(StudioException):
    pass
