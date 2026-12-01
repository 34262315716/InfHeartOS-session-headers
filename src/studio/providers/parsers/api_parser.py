from typing import Any
from .base import ResponseParser
from ...core.exception import AsyncTaskSubmitted


class APIParser(ResponseParser):
    def parse(self, response) -> list[tuple[str, Any]]:
        response.raise_for_status()
        raise AsyncTaskSubmitted()
