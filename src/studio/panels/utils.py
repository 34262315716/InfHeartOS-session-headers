import os
import platform
import subprocess
from pathlib import Path
from traceback import print_exc

# _T / _translation_state 的规范实现已上移到 src.i18n; 这里保留再导出,
# 既有调用方 (含 agent 面板) 的 from .utils import _T 不需要改动。
from ...i18n import _T, _translation_state  # noqa: F401
from ...logger import logger
from ..gui.viewport_regions import (
    get_asset_shelf_height,
    get_bottom_chrome_height,
    get_footer_height,
    get_header_panel_height,
    get_sidebar_width,
    get_tool_header_height,
    get_tool_panel_width,
    get_top_chrome_height,
)


def _exceptions_equal(e1: Exception, e2: Exception) -> bool:
    return type(e1) is type(e2) and e1.args == e2.args


def open_dir(path):
    try:
        system = platform.system()
        if system == "Windows":
            command = ["explorer", str(path)]
        elif system == "Darwin":
            command = ["open", str(path)]
        else:
            command = ["xdg-open", str(path)]
        subprocess.run(command, check=True)
    except Exception as e:
        print(e.args)
        print_exc()


def open_path(path) -> bool:
    """Open a file with the OS default application.

    Uses argument-array APIs (and ``os.startfile`` on Windows) rather than
    shell interpolation, so a path containing spaces or quotes stays inert.
    """
    target = Path(path)
    if not target.is_file():
        return False
    try:
        system = platform.system()
        if system == "Windows":
            os.startfile(str(target))
        elif system == "Darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
    except Exception:
        logger.exception("Failed to open %s with the default application", target)
        return False
    return True
