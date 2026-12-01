bl_info = {
    "name": "InfHeartOS",
    "author": "Tripo",
    "version": (1, 0, 14),
    "blender": (5, 0, 0),
    "location": "3DView->Panel",
    "category": "AI",
}

import sys  # noqa: E402

import bpy  # noqa: E402

from .runtime_support import check_runtime  # noqa: E402

# Fail before importing business modules or native dependencies.
check_runtime(bpy.app.version)

modules = [
    "src",
]

# 必须在 reg() 前触发 bundled wheels 注入, 避免子模块导入 slimgui/fragfx 失败
from pathlib import Path
from .src.customization_bootstrap import capture_existing_installation
from .src.logger import _default_logfile

# Imports below may create default Agent files. Freeze prior-install evidence
# before importing Studio or utilities that can initialize local services.
capture_existing_installation(log_directory=_default_logfile().parent, user_home=Path.home())

from .src.utils.wheel_vendor import ensure_bundled_vendors

ensure_bundled_vendors(Path(__file__).parent, required=True)

reg, unreg = bpy.utils.register_submodule_factory(__package__, modules)

from .src.utils import debug_time  # noqa: E402


@debug_time
def register():
    from .src.addon_identity import prepare_legacy_upgrade, finish_legacy_upgrade

    prepare_legacy_upgrade(__package__)
    reg()
    finish_legacy_upgrade()


def _purge_src_modules() -> None:
    """
    清掉整棵 src 模块树: register_submodule_factory 只删直接子模块, 深层模块残留会导致 reg/unreg 后新旧状态混杂
    """
    root = f"{__package__}.src"
    prefix = f"{root}."
    for name in [n for n in sys.modules if n == root or n.startswith(prefix)]:
        sys.modules.pop(name, None)


def unregister():
    # Imported here: the src tree is purged below and rebuilt on the next enable.
    from .src.utils.blender_dialogs import keep_open_dialog_classes

    try:
        with keep_open_dialog_classes():
            unreg()
    finally:
        _purge_src_modules()
