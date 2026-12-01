import logging
import os
import platform
import sys
import threading
from collections import deque
from logging import handlers
from pathlib import Path

DEBUG = True
LOGFILE = None
NAME = "InfHeartOS"
# Keep existing log history alongside the legacy asset-data directory.
_DATA_DIR_NAME = "BlenderAIStudio"

L = logging.WARNING
if DEBUG:
    L = logging.DEBUG

FMTDICT = {
    'DEBUG': ["[36m", "DBG"],
    'INFO': ["[37m", "INF"],
    'WARN': ["[33m", "WRN"],
    'WARNING': ["[33m", "WRN"],
    'ERROR': ["[31m", "ERR"],
    'CRITICAL': ["[35m", "CRT"],
}

_LOG_CAPTURE_LIMIT = 2000
_CONSOLE_CAPTURE_LIMIT = 4000
_capture_lock = threading.Lock()
_logger_lines = deque(maxlen=_LOG_CAPTURE_LIMIT)
_console_lines = deque(maxlen=_CONSOLE_CAPTURE_LIMIT)
_console_capture_installed = False


def _default_logfile():
    # Match studio.assets.paths.app_data_dir without importing Studio during
    # logger bootstrap, which would introduce a circular import.
    system = platform.system()
    if system == "Windows":
        raw = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        base = Path(raw) if raw else Path.home() / "AppData" / "Local"
    elif system == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        raw = os.environ.get("XDG_DATA_HOME")
        base = Path(raw) if raw else Path.home() / ".local" / "share"
    path = (base / _DATA_DIR_NAME / "logs" / f"blender-{os.getpid()}.log").resolve()
    if path.is_relative_to(Path(__file__).resolve().parent.parent):
        raise ValueError("The log directory must be outside the add-on directory")
    return path


class FileLogHandler(handlers.TimedRotatingFileHandler):
    """A detached handler cannot reopen its file through a late worker record."""

    def emit(self, record):
        if not self._closed:
            super().emit(record)

    def handleError(self, record):
        error = sys.exc_info()[1]
        try:
            self.close()
        except Exception:
            self._closed = True
        try:
            sys.stderr.write(f"InfHeartOS file logging disabled: {error}\n")
        except Exception:
            pass


def _append_console_text(text: str):
    if not text:
        return
    with _capture_lock:
        for line in text.splitlines():
            if line.strip():
                _console_lines.append(line)


class ConsoleTee:
    """保留原有输出行为，并缓存控制台文本"""

    def __init__(self, stream):
        self._stream = stream

    def write(self, text):
        _append_console_text(text)
        return self._stream.write(text)

    def flush(self):
        return self._stream.flush()

    def isatty(self):
        return self._stream.isatty()

    def fileno(self):
        return self._stream.fileno()

    def __getattr__(self, item):
        return getattr(self._stream, item)


class MemoryLogHandler(logging.Handler):
    """缓存 logger 文本，供错误上报使用"""

    def emit(self, record):
        try:
            msg = self.format(record)
            with _capture_lock:
                _logger_lines.append(msg)
        except Exception:
            self.handleError(record)


def _install_console_capture():
    global _console_capture_installed
    if _console_capture_installed:
        return
    try:
        if sys.stdout and not isinstance(sys.stdout, ConsoleTee):
            sys.stdout = ConsoleTee(sys.stdout)
        if sys.stderr and not isinstance(sys.stderr, ConsoleTee):
            sys.stderr = ConsoleTee(sys.stderr)
        _console_capture_installed = True
    except Exception:
        ...


class Handler(logging.StreamHandler):
    with_same_line = False

    def emit(self, record):
        try:
            msg = self.format(record)
            stream = self.stream

            is_same_line = getattr(record, "same_line", False)
            was_same_line = self.with_same_line
            self.with_same_line = is_same_line
            # 上次不是 这次是 则打印到新行, 但下次打印到同一行(除非再次设置为False)

            if was_same_line and not is_same_line:
                # 上次是 sameline 但这次不是 则补换行
                stream.write(self.terminator)

            end = "" if is_same_line else self.terminator
            stream.write(msg + end)
            self.flush()
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)


class Filter(logging.Filter):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.translate_func = lambda _: _

    def fill_color(self, color_code="[37m", msg=""):
        return f'\033{color_code}{msg}\033[0m'

    def filter(self, record: logging.LogRecord) -> bool:
        # 颜色map
        color_code, level_shortname = FMTDICT.get(record.levelname, ["[37m", "UN"])
        record.msg = self.translate_func(record.msg)
        record.msg = self.fill_color(color_code, record.msg)
        record.levelname = self.fill_color(color_code, level_shortname)
        return True


class Logger(logging.Logger):
    def __init__(self, name, level=logging.NOTSET):
        super().__init__(name, level)
        self._file_lock = threading.RLock()

    def open_file_logging(self):
        global LOGFILE
        with self._file_lock:
            if any(isinstance(handler, FileLogHandler) and not handler._closed
                   for handler in self.handlers):
                return
            self.close()
            try:
                if LOGFILE is None:
                    LOGFILE = _default_logfile()
                LOGFILE.parent.mkdir(parents=True, exist_ok=True)
                handler = FileLogHandler(
                    filename=LOGFILE, when="D", backupCount=2,
                    encoding="utf-8", errors="backslashreplace",
                )
                handler.setLevel(logging.DEBUG)
                handler.setFormatter(logging.Formatter(
                    '[%(levelname)s]:%(filename)s>%(lineno)s: %(message)s',
                ))
                self.handlers = [handler, *self.handlers]
            except Exception as exc:
                self.warning("File logging is unavailable: %s", exc)

    def set_translate(self, translate_func):
        for handler in self.handlers:
            for filter in handler.filters:
                if not isinstance(filter, Filter):
                    continue
                filter.translate_func = translate_func

    def close(self):
        with self._file_lock:
            file_handlers = [handler for handler in self.handlers
                             if isinstance(handler, logging.FileHandler)]
            self.handlers = [handler for handler in self.handlers if handler not in file_handlers]
            for handler in file_handlers:
                try:
                    handler.close()
                except Exception:
                    pass


def getLogger(name="CLOG", level=logging.INFO, fmt='[%(name)s-%(levelname)s]: %(message)s',
              fmt_date="%H:%M:%S") -> Logger:
    file_fmter = logging.Formatter('[%(levelname)s]:%(filename)s>%(lineno)s: %(message)s')
    # 内存缓存
    mh = MemoryLogHandler()
    mh.setLevel(logging.DEBUG)
    mh.setFormatter(file_fmter)
    # 命令行打印
    filter = Filter()
    fmter = logging.Formatter(fmt, fmt_date)
    _install_console_capture()
    ch = Handler()
    ch.setLevel(level)
    ch.setFormatter(fmter)
    ch.addFilter(filter)

    logger = Logger(name)
    logger.setLevel(level)
    # 防止卸载模块后重新加载导致 重复打印
    if not logger.hasHandlers():
        # 注意添加顺序, ch有filter, 如果fh后添加 则会默认带上ch的filter
        logger.addHandler(mh)
        logger.addHandler(ch)
        logger.open_file_logging()
    return logger


logger = getLogger(NAME, L)


def close_logger():
    """Stop file logging while retaining in-memory and console diagnostics."""
    logger.close()


def start_file_logging():
    """Resume file logging explicitly when the add-on is enabled again."""
    logger.open_file_logging()


def get_recent_logger_text(limit=500) -> str:
    with _capture_lock:
        data = list(_logger_lines)[-limit:]
    return "\n".join(data)


def get_recent_console_text(limit=800) -> str:
    with _capture_lock:
        data = list(_console_lines)[-limit:]
    return "\n".join(data)
