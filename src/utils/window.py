import ctypes
import sys

from ctypes import wintypes


_IMAGE_EDITOR_TITLES = (
    "图像编辑器...",
    "Image Editor",
    "Image Editor...",
    "图像编辑器",
)
_VIDEO_EDITOR_TITLES = (
    "视频序列编辑器...",
    "视频序列编辑器…",
    "视频序列编辑器",
    "Video Sequencer...",
    "Video Sequencer…",
    "Video Sequencer",
    "Video Editing...",
    "Video Editing…",
    "Video Editing",
    "视频编辑...",
    "视频编辑…",
    "视频编辑",
)


_SW_MAXIMIZE = 3


def process_window_handles() -> set[int]:
    """Visible top-level OS window handles owned by this Blender process (Windows only)."""
    if sys.platform != "win32":
        return set()
    user32 = ctypes.windll.user32
    current_pid = ctypes.windll.kernel32.GetCurrentProcessId()
    handles: set[int] = set()

    def enum_windows_callback(hwnd: int, _lparam: int) -> bool:
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == current_pid and user32.IsWindowVisible(hwnd):
            handles.add(int(hwnd))
        return True

    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows(enum_proc(enum_windows_callback), 0)
    return handles


def maximize_window_handles(handles: set[int]) -> bool:
    """Maximize the given OS windows that are not maximized yet; True when any changed (Windows only)."""
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    changed = False
    for hwnd in handles:
        if not user32.IsZoomed(hwnd):
            user32.ShowWindow(hwnd, _SW_MAXIMIZE)
            changed = True
    return changed


def foreground_blender_window(
    titles: tuple[str, ...],
    *,
    substring: bool = False,
    activate: bool = False,
) -> None:
    """Restore a Blender OS window whose title matches *titles*."""
    if sys.platform != "win32":
        return

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    current_pid = kernel32.GetCurrentProcessId()
    wanted = frozenset(titles)

    def enum_windows_callback(hwnd):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value != current_pid:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        matched = buffer.value in wanted
        if substring and not matched:
            matched = any(token in buffer.value for token in wanted)
        if matched:
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            if activate:
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
            return False
        return True

    ENUM_WINDOWS_PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND)
    callback = ENUM_WINDOWS_PROC(enum_windows_callback)
    user32.EnumWindows(callback, 0)


def foreground_image_edit_window():
    """1.获取当前窗口
    2.查找有没有活动的窗口
    3.设置聚焦
    """
    foreground_blender_window(_IMAGE_EDITOR_TITLES)


def foreground_video_editor_window():
    """Restore a Video Sequencer window belonging to this Blender process."""
    foreground_blender_window(_VIDEO_EDITOR_TITLES, substring=True, activate=True)


if __name__ == "__main__":
    print("foreground_image_edit_window")
    foreground_image_edit_window()
    print()
