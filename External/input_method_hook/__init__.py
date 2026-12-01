import sys
import traceback
from .ime import IMEManager


class DummyIMEManager(IMEManager):
    def enable_ime(self) -> bool:
        return False

    def disable_ime(self) -> bool:
        return False

    def get_composition_string(self) -> str:
        return ""

    def set_composition_position(self, x: int, y: int):
        pass


def create_ime_manager() -> IMEManager:
    """按平台创建 IME 管理器; 任何 import / 初始化异常均回退到 Dummy, 保证插件可加载。"""
    try:
        if sys.platform == "darwin":
            from .macosx import MacOSIMEManager

            return MacOSIMEManager()
        elif sys.platform == "win32":
            from .windows import WindowsIMEManager

            return WindowsIMEManager()
        elif sys.platform.startswith("linux"):
            from .linux import LinuxIMEManager

            return LinuxIMEManager()
    except Exception:
        traceback.print_exc()
    return DummyIMEManager()


input_manager: IMEManager = create_ime_manager()
