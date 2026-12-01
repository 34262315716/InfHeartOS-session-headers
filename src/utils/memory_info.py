import ctypes
import platform


class _MemoryStatus(ctypes.Structure):
    # Windows MEMORYSTATUSEX.
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _windows_memory_status() -> _MemoryStatus:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status


def get_total_system_memory():
    """
    纯标准库获取系统总物理内存(单位：字节)
    支持 Windows / Linux / macOS
    无第三方依赖，无Blender专属API
    """
    sys_type = platform.system()
    total_bytes = 0

    try:
        if sys_type == "Windows":
            total_bytes = _windows_memory_status().ullTotalPhys

        elif sys_type == "Linux":
            # Linux 平台：读取/proc/meminfo系统文件
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        # 格式：MemTotal:       16384000 kB
                        kb_value = int(line.split()[1])
                        total_bytes = kb_value * 1024
                        break

        elif sys_type == "Darwin":
            # macOS 平台：执行sysctl系统命令
            import subprocess
            result = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
            total_bytes = int(result.strip())

    except Exception as e:
        print(f"获取系统内存失败：{str(e)}")
        return 0

    return total_bytes


def get_available_system_memory() -> int:
    """Physical memory available to new allocations in bytes, or 0 when unknown.

    Cheap enough to sample every few seconds on Windows and Linux; macOS has no
    stdlib equivalent without spawning a process, so it reports unknown.
    """
    try:
        sys_type = platform.system()
        if sys_type == "Windows":
            return int(_windows_memory_status().ullAvailPhys)
        if sys_type == "Linux":
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


def _nearest_even_gibibytes(value: float) -> int:
    """Return the nearest positive multiple of two, preferring the larger tie."""
    lower = max(2, int(value // 2) * 2)
    upper = lower + 2
    return lower if value - lower < upper - value else upper


def format_memory_info() -> str:
    """Format total memory as an integer multiple-of-two GB bucket."""
    gibibyte = 1024 ** 3
    total_mem = get_total_system_memory()
    if total_mem <= 0:
        return "获取失败"
    return f"{_nearest_even_gibibytes(total_mem / gibibyte)} GB"


# 执行主函数
if __name__ == "__main__":
    print(format_memory_info())
