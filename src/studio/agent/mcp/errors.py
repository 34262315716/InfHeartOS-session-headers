"""MCP 运行时管理的可翻译消息与异常。

Blender 的 ``pgettext`` 系列只在主线程生效(``BLT_translate()`` 检查
``BLI_thread_is_main()``), 而安装器 / 诊断都跑在工作线程。所以这里的数据层
一律只携带 msgid + 格式化参数(``UIMessage``), 由 UI 在绘制(主线程)时用
``_T`` 翻译并格式化; 服务层异常沿用 ``TranslatableExceptionMixin``, 在
``push_error_message`` 边界翻译。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

from ...core.exception import TranslatableExceptionMixin

TranslationFunction = Callable[[str], str]


def identity_translation(message: str) -> str:
    return message


@dataclass(frozen=True)
class UIMessage:
    """一条待翻译的消息: ``translate(msgid).format(**kwargs)``。

    kwargs 的值可以嵌套 ``UIMessage`` / ``UIMessageLines``, 格式化时递归翻译。
    ``str()`` 给出英文(日志用); 面板必须调用 ``format(_T)``。
    """

    msgid: str
    kwargs: Mapping[str, object] = field(default_factory=dict)

    @classmethod
    def literal(cls, text: str) -> "UIMessage":
        """不需要翻译的原文(路径、命令名), 走同一条格式化路径以免花括号出错。"""
        return cls("{text}", {"text": text})

    def format(self, translate: TranslationFunction = identity_translation) -> str:
        values = {key: format_value(value, translate) for key, value in self.kwargs.items()}
        try:
            return translate(self.msgid).format(**values)
        except (KeyError, IndexError, ValueError):
            return self.msgid

    def __str__(self) -> str:
        return self.format()


@dataclass(frozen=True)
class UIMessageLines:
    """多行消息(逐行翻译后用换行拼接), 用于聚合错误的明细。"""

    lines: tuple[UIMessage, ...]

    def format(self, translate: TranslationFunction = identity_translation) -> str:
        return "\n".join(line.format(translate) for line in self.lines)

    def __str__(self) -> str:
        return self.format()


def format_value(value: object, translate: TranslationFunction) -> object:
    if isinstance(value, (UIMessage, UIMessageLines)):
        return value.format(translate)
    return value


def format_message(
    message: "UIMessage | UIMessageLines | TranslatableExceptionMixin | str | None",
    translate: TranslationFunction,
) -> str:
    """UI 边界的统一入口: 消息对象 / 可翻译异常 / 普通字符串都能得到显示文本。"""
    if message is None:
        return ""
    if isinstance(message, (UIMessage, UIMessageLines)):
        return message.format(translate)
    if isinstance(message, TranslatableExceptionMixin):
        return message_from_exception(message).format(translate)
    return str(message)


def message_from_exception(exc: BaseException) -> UIMessage:
    """把可翻译异常转成 ``UIMessage``(保留嵌套参数); 其它异常按原文处理。"""
    if isinstance(exc, TranslatableExceptionMixin):
        return UIMessage(exc.msgid, dict(exc.kwargs))
    return UIMessage.literal(str(exc))


class MCPRuntimeError(TranslatableExceptionMixin, ValueError):
    """运行时管理操作被拒绝或参数无效(面向用户)。"""


class RuntimeInstallError(TranslatableExceptionMixin, RuntimeError):
    """托管下载 / 校验 / 解包失败(面向用户)。"""


class RuntimeInstallCancelled(RuntimeInstallError):
    """用户取消。"""


__all__ = [
    "MCPRuntimeError",
    "RuntimeInstallCancelled",
    "RuntimeInstallError",
    "TranslationFunction",
    "UIMessage",
    "UIMessageLines",
    "format_message",
    "format_value",
    "identity_translation",
    "message_from_exception",
]
