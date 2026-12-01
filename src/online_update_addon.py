"""InfHeartOS updates through the addon backend's release feed.

``UpdateService`` owns the version feed and one ``UpdateJob``. Blender
preferences and the Studio ImGui window are two presentations of that job.
"""
import json
import os
import pathlib
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePosixPath
from zipfile import ZipFile, ZipInfo

import bpy
from bpy.app.translations import pgettext_iface as iface

from .logger import logger
from . import update_config
from .logger import close_logger
from .studio.config.url_config import URLConfigManager
from .update_changelog import ChangelogBlock, changelog_text, release_blocks
from .utils import (
    get_addon_version_str,
    get_pref,
    get_addon_version,
    str_version_to_int,
    calculate_sha256,
    start_blender,
)
from .utils.async_request import DownloadCancelled, GetRequestThread, DownloadZipRequestThread
from .utils.ime_event import is_ime_event
from .utils.blender_dialogs import track_dialog

MAX_UPDATE_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_UPDATE_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024


def _validated_update_members(archive: ZipFile) -> tuple[str, list[tuple[ZipInfo, pathlib.PurePath]]]:
    """Validate an update archive and map its single top-level folder to the add-on root."""
    members: list[tuple[ZipInfo, pathlib.PurePath]] = []
    roots: set[str] = set()
    total_size = 0

    for member in archive.infolist():
        normalized = member.filename.replace("\\", "/")
        path = PurePosixPath(normalized)
        parts = tuple(part for part in path.parts if part not in ("", "."))
        if not parts:
            continue
        if path.is_absolute() or any(part == ".." for part in parts):
            raise ValueError(f"Unsafe update archive member: {member.filename!r}")
        mode = member.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError(f"Update archive contains a symbolic link: {member.filename!r}")

        roots.add(parts[0])
        total_size += member.file_size
        if total_size > MAX_UPDATE_UNCOMPRESSED_BYTES:
            raise ValueError("Update archive is too large after extraction")
        if len(parts) == 1:
            continue
        members.append((member, pathlib.PurePath(*parts[1:])))

    if len(roots) != 1:
        raise ValueError("Update archive must contain exactly one top-level directory")
    if roots != {update_config.PACKAGE_NAME}:
        raise ValueError("Update archive must contain the InfHeartOS package, not a legacy add-on")
    if not members:
        raise ValueError("Update archive does not contain add-on files")
    return next(iter(roots)), members


def _stage_update_archive(zip_file_path: str, addon_root: pathlib.Path) -> pathlib.Path:
    archive_path = pathlib.Path(zip_file_path)
    if archive_path.stat().st_size > MAX_UPDATE_ARCHIVE_BYTES:
        raise ValueError("Update archive exceeds the maximum allowed size")

    staging_parent = pathlib.Path(tempfile.mkdtemp(prefix=f".{addon_root.name}-update-", dir=addon_root.parent))
    staged_root = staging_parent / addon_root.name
    staged_root.mkdir()
    try:
        with ZipFile(archive_path, mode="r") as archive:
            _, members = _validated_update_members(archive)
            for member, relative_path in members:
                destination = (staged_root / pathlib.Path(*relative_path.parts)).resolve()
                if destination != staged_root and staged_root not in destination.parents:
                    raise ValueError(f"Unsafe update destination: {member.filename!r}")
                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member, "r") as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)

        if not (staged_root / "__init__.py").is_file():
            raise ValueError("Update archive is missing the add-on entry point")
        return staged_root
    except Exception:
        shutil.rmtree(staging_parent, ignore_errors=True)
        raise


def _install_staged_update(staged_root: pathlib.Path, addon_root: pathlib.Path) -> None:
    """Install only inside the current add-on root, using atomic replacement per file."""
    for source in staged_root.rglob("*"):
        relative_path = source.relative_to(staged_root)
        destination = addon_root / relative_path
        if source.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.update-{os.getpid()}")
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)


def _verify_package(path: str, file_size: int, sha256: str) -> str:
    """Return an error message, or an empty string when the archive matches the published size and digest."""
    if os.path.getsize(path) != file_size:
        return "The downloaded file size does not match the release"
    if calculate_sha256(path) != sha256:
        return "SHA-256 verification of the downloaded file failed"
    return ""


SOURCE_CHECKOUT = "This add-on runs from a source checkout; online updates never overwrite it"


def _addon_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def _is_source_checkout(addon_root: pathlib.Path) -> bool:
    """A git working tree is updated through git, never overwritten by a release archive."""
    return (addon_root / ".git").exists()


def _install_archive(zip_file_path: str) -> None:
    addon_root = _addon_root()
    if _is_source_checkout(addon_root):
        raise ValueError(SOURCE_CHECKOUT)
    close_logger()  # 安装更新前要取消日志文件占用
    import addon_utils
    addon_utils.modules(refresh=True)

    staged_root = _stage_update_archive(zip_file_path, addon_root)
    try:
        _install_staged_update(staged_root, addon_root)
    finally:
        shutil.rmtree(staged_root.parent, ignore_errors=True)

    addon_utils.modules_refresh()
    addon_utils.modules(refresh=True)
    bpy.ops.extensions.repo_refresh_all()
    addon_utils.extensions_refresh()
    bpy.utils.refresh_script_paths()


def _check_archive(zip_file_path: str) -> None:
    """Stage the archive outside the add-on folder and discard it, leaving the installed files untouched."""
    staged_root = _stage_update_archive(zip_file_path, pathlib.Path(tempfile.gettempdir()) / "InfHeartOS")
    shutil.rmtree(staged_root.parent, ignore_errors=True)


@dataclass(frozen=True)
class UpdateLogLine:
    text: str
    level: str = "INFO"


# Phases in order; ``failed``/``cancelled`` may follow any active phase.
UPDATE_STEPS = ("downloading", "verifying", "installing")
ACTIVE_PHASES = frozenset(UPDATE_STEPS)


class UpdateJob:
    """One download/verify/install attempt; callbacks run on the main thread."""

    def __init__(self, *, schedule: Callable[[Callable[[], None], float], None] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._schedule = schedule or (lambda callback, delay: bpy.app.timers.register(callback, first_interval=delay))
        self._clock = clock
        self._serial = 0
        self.phase = "idle"
        self.version = ""
        self.file_size = 0
        self.sha256 = ""
        self.error = ""
        self.dry_run = False
        self.lines: list[UpdateLogLine] = []
        self.started_at = 0.0
        self.finished_at = 0.0
        self.done_bytes = 0
        self.total_bytes = 0
        self._speed_sample = (0.0, 0)
        self.speed = 0.0
        self._cancel = threading.Event()

    @property
    def active(self) -> bool:
        return self.phase in ACTIVE_PHASES

    @property
    def fraction(self) -> float | None:
        if self.phase == "downloading":
            return min(1.0, self.done_bytes / self.total_bytes) if self.total_bytes else None
        return 1.0 if self.phase in {"verifying", "installing", "done"} else 0.0

    @property
    def elapsed(self) -> float:
        return max(0.0, (self.finished_at or self._clock()) - self.started_at)

    def log(self, text: str, level: str = "INFO") -> None:
        (logger.error if level == "ERROR" else logger.info)(text)
        self.lines.append(UpdateLogLine(text, level))

    def start(self, release: dict, dry_run: bool = False) -> None:
        """Download, verify and install one feed release."""
        if self.active:
            raise ValueError("An update is already in progress")
        if not update_config.installable_release(release):
            raise ValueError("The release has no valid download address")
        self._serial += 1
        serial = self._serial
        self._cancel = threading.Event()
        self.phase, self.version = "downloading", release["version"]
        self.file_size, self.sha256 = release["fileSize"], release["sha256"]
        self.dry_run = dry_run
        self.error, self.lines = "", []
        self.started_at, self.finished_at = self._clock(), 0.0
        self.done_bytes = self.total_bytes = 0
        self.speed, self._speed_sample = 0.0, (self.started_at, 0)
        logger.info(f"Start online update to {self.version}")
        self.log("Start downloading updates")
        folder = os.path.abspath(tempfile.mkdtemp(prefix="bas_online_update_addon_"))
        path = os.path.join(folder, "InfHeartOS.zip")
        DownloadZipRequestThread(release["downloadUrl"], path,
                                 lambda file_path, exc: self._downloaded(serial, file_path, exc),
                                 on_progress=self._progress, cancel_event=self._cancel).start()

    def cancel(self) -> bool:
        if self.phase != "downloading":
            return False
        self._cancel.set()
        self._serial += 1
        self._finish("cancelled")
        self.log("Cancel update")
        return True

    def reset(self) -> None:
        if not self.active:
            self.phase, self.error, self.lines = "idle", "", []

    def _fail(self, message: str) -> None:
        self.error = message
        self.log(message, "ERROR")
        self._finish("failed")

    def _finish(self, phase: str) -> None:
        self.phase = phase
        self.finished_at = self._clock()

    def _progress(self, done: int, total: int) -> None:
        # Worker thread: plain integer/float assignments only.
        self.done_bytes, self.total_bytes = done, total
        now = self._clock()
        sample_at, sample_bytes = self._speed_sample
        if now - sample_at >= .5:
            self.speed = (done - sample_bytes) / (now - sample_at)
            self._speed_sample = (now, done)

    def _downloaded(self, serial: int, path: str | None, error: Exception | None) -> None:
        if serial != self._serial or isinstance(error, DownloadCancelled):
            return
        if error is not None or not path:
            self._fail(str(error) or "Download failed")
            return
        self.log("Download finished")
        self.phase = "verifying"
        self.log("Verifying the file")
        # Yield a frame so the verifying state is visible before hashing.
        self._schedule(lambda: self._verify(serial, path), .05)

    def _verify(self, serial: int, path: str) -> None:
        if serial != self._serial:
            return
        message = _verify_package(path, self.file_size, self.sha256)
        if message:
            self._fail(message)
            return
        self.log("Verifying completed!!!")
        self.phase = "installing"
        self.log("Start installing updates")
        self._schedule(lambda: self._install(serial, path), .1)

    def _install(self, serial: int, path: str) -> None:
        if serial != self._serial:
            return
        try:
            if self.dry_run:
                _check_archive(path)
            else:
                _install_archive(path)
        except Exception as exc:
            self._fail(f"{iface('Installing the update failed')}: {exc}")
            return
        if self.dry_run:
            self.log("Test update: skipped replacing the add-on files")
        self._finish("done")
        self.log("Update completed!")


class UpdateService:
    """Check the addon backend's InfHeartOS release feed on the main-thread bridge."""
    version_info = None  # ``data`` of the last ``/v2/sys/version/history`` reply
    is_refreshing = False  # 正在刷新中, 防止重复请求
    last_error = ""
    checked_at = 0.0  # wall clock of the last completed check
    revision = 0  # bumped on every completed check for presentation caches
    job = UpdateJob()
    # Debug test mode: offer the latest feed version even when not newer, and never replace files.
    test_mode = False
    # The backend switched region while a check was in flight; its reply belongs to the old feed.
    _recheck = False
    _changelog: tuple[dict | None, tuple[ChangelogBlock, ...]] = (None, ())

    @staticmethod
    def update_addon_version_info(is_start: bool = False) -> None:
        """更新插件版本信息; 启动检查只更新状态, 由 Studio 决定是否展示。"""
        cls = UpdateService
        if cls.is_refreshing:
            return
        cls.version_info = None
        cls.last_error = ""
        request_url = update_config.version_url(URLConfigManager.get_instance().get_service_base_url())

        def on_request_finished(result, error):
            if cls._recheck:
                cls._recheck = False
                cls.is_refreshing = False
                cls.update_addon_version_info(is_start)
                return
            cls.checked_at = time.time()
            cls.revision += 1
            if error:
                cls.last_error = str(error)
                logger.error(f"获取插件版本信息失败 {type(error).__name__}: {error}")
                cls.is_refreshing = False
            else:
                try:
                    cls.version_info = update_config.validate_version_response(json.loads(result))
                    logger.info(f"Successfully requested version information, obtained {len(cls.releases())} releases")
                    if cls.is_update_available():
                        logger.info(f"is_update_available!!!")
                except Exception as e:
                    cls.version_info = None
                    cls.last_error = str(e)
                    logger.error(f"解析版本信息失败: {e}")
                finally:
                    cls.is_refreshing = False

        cls.is_refreshing = True
        try:
            GetRequestThread(request_url, on_request_finished).start()
        except Exception as error:
            cls.is_refreshing = False
            cls.last_error = str(error)
            logger.error(cls.last_error)

    @classmethod
    def on_service_changed(cls) -> None:
        """Re-read the feed of the newly active region once a check has been started."""
        if cls.is_refreshing:
            cls._recheck = True
        elif cls.checked_at:
            cls.update_addon_version_info()

    @classmethod
    def releases(cls) -> list[dict]:
        """Valid published releases of the last check, newest first."""
        return update_config.published_releases(cls.version_info["list"]) if cls.version_info else []

    @staticmethod
    def get_last_version_data() -> dict | None:
        """获取最新版本"""
        cls = UpdateService
        try:
            if cls.version_info:
                return update_config.latest_published_version(cls.version_info["list"])
        except Exception as e:
            logger.error(f"获取最新一个插件版本信息失败: {e}")
        return None

    @staticmethod
    def get_last_version() -> str:
        """获取最新版本号"""
        cls = UpdateService
        try:
            if last_version_data := cls.get_last_version_data():
                last_version = last_version_data.get("version", "unknown")
                return last_version
        except Exception as e:
            logger.error(f"获取最新版本失败: {e}")
        return "unknown"

    @classmethod
    def get_update_log(cls) -> str:
        """反回更新日志"""
        return changelog_text(cls.changelog())

    @classmethod
    def changelog(cls) -> tuple[ChangelogBlock, ...]:
        """Release-note blocks of the feed, newest first; rebuilt only when the feed changes.

        Releases newer than the installable latest (no digest yet) are left out, so
        every presentation's "Latest" and "What's new" match the version offered.
        """
        if cls._changelog[0] is not cls.version_info:
            releases = cls.releases()
            if latest := cls.get_last_version_data():
                ceiling = update_config.version_tuple(latest["version"])
                releases = [entry for entry in releases if update_config.version_tuple(entry["version"]) <= ceiling]
            cls._changelog = (cls.version_info, release_blocks(releases))
        return cls._changelog[1]

    @staticmethod
    def is_update_available():
        """检查是否有更新可用
        用版本int元组来对比
        string的话不正确
        """
        cls = UpdateService
        try:
            install_version = get_addon_version()
            if last := cls.get_last_version_data():
                return str_version_to_int(last['version']) > install_version
        except Exception as e:
            logger.error(f"检查更新失败: {e}")
            return False

    @classmethod
    def is_force_update(cls) -> bool:
        """The offered update includes a release published as required."""
        if not cls.version_info or not cls.is_update_available():
            return False
        return update_config.force_update_required(cls.version_info["list"], tuple(get_addon_version()))

    @classmethod
    def start_update(cls, version: str) -> None:
        """Start installing ``version`` only when it is still the newest feed entry."""
        latest = cls.get_last_version_data()
        if not latest or latest["version"] != version or not (cls.test_mode or cls.is_update_available()):
            raise ValueError("Refresh updates before installing the latest newer version")
        if not cls.test_mode and _is_source_checkout(_addon_root()):
            raise ValueError(SOURCE_CHECKOUT)
        cls.job.start(latest, dry_run=cls.test_mode)

    @classmethod
    def draw_update_info_state(cls, layout: bpy.types.UILayout) -> bool:
        job = cls.job
        if not job.lines or job.phase == "idle":
            return False
        column = layout.box().column(align=True)
        for line in job.lines:
            column.alert = line.level == "ERROR"
            column.label(text=line.text)
        if job.phase == "downloading" and job.total_bytes:
            column.alert = False
            column.label(text=f"{job.done_bytes / job.total_bytes:.0%}")
        return job.active

    @staticmethod
    def draw_update_info(layout: bpy.types.UILayout):
        cls = UpdateService

        col = layout.column()
        if cls.last_error:
            col.label(text=cls.last_error, icon="ERROR")

        if last_version_data := cls.get_last_version_data():
            last_version = last_version_data.get("version", "unknown")

            col.label(text=f"{iface('Current version')}: {get_addon_version_str()}")
            col.label(text=f"{iface('Latest version')}: {last_version}")
            is_update_available = cls.is_update_available()
            if cls.draw_update_info_state(col):
                return
            if is_update_available:
                text = iface("Update to %s") % last_version
                cc = col.column()
                cc.alert = True
                cc.label(text="A new version is available!")
                if cls.is_force_update():
                    cc.label(text="This update is required", icon="ERROR")
                ops = col.operator(OnlineUpdateAddon.bl_idname, text=text, )
                ops.version = last_version
            else:
                text = "Check for updates" if not cls.is_refreshing else "Under inspection..."
                col.operator(UpdateAddonUpdateVersionInfo.bl_idname, text=text)
            cls.draw_update_log(col)
        else:
            col.label(text="No published version" if cls.version_info else "Error in obtaining updated data")
            col.active = not cls.is_refreshing
            text = "Retrieve again" if not cls.is_refreshing else "Fetching..."
            col.operator(UpdateAddonUpdateVersionInfo.bl_idname, text=text)

    @staticmethod
    def draw_update_log(layout: bpy.types.UILayout):
        cls = UpdateService
        update_log = cls.get_update_log()
        pref = get_pref()
        is_expand = pref.expand_update_log
        icon = "DOWNARROW_HLT" if is_expand else "RIGHTARROW"
        co = layout.box().column(align=True)
        co.row().prop(pref, "expand_update_log", text="Changelog", expand=True, emboss=False, icon=icon)
        sp = update_log.split("\n")
        logs = sp if pref.expand_update_log or "" not in sp else sp[:sp.index("")] + ["...", ]
        c = co.column()
        for text in logs:
            c.label(text=text)

    @classmethod
    def draw_update_info_panel(cls, layout: bpy.types.UILayout):
        if cls.is_update_available():
            if cls.draw_update_info_state(layout):
                return
            box = layout.box()
            col = box.column()
            col.alert = True
            col.label(text=iface("Update available"))
            if cls.is_force_update():
                col.label(text=iface("This update is required"), icon="ERROR")
            cls.draw_update_log(box)

            if last_version_data := cls.get_last_version_data():
                last_version = last_version_data.get("version", "unknown")
                ops = box.operator(OnlineUpdateAddon.bl_idname, text=iface("Update to %s") % last_version)
                ops.version = last_version


def restart_blender() -> None:
    """Quit and relaunch; Blender's own quit prompt still guards unsaved files."""
    bpy.ops.wm.quit_blender()
    start_blender()


class UpdateAddonUpdateVersionInfo(bpy.types.Operator):
    """更新插件信息"""
    bl_idname = "bas.update_addon_version_info"
    bl_label = "Update Addon Info"

    timer = None
    time = 0

    def invoke(self, context, event):
        self.execute(context)
        context.window_manager.modal_handler_add(self)
        self.timer = context.window_manager.event_timer_add(1, window=context.window)
        self.time = 0
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if event.type == "TIMER":
            self.time += 1
        if self.time > 30:
            self.exit(context)
            self.report({"ERROR"}, "Check version timeout")
            return {"FINISHED"}
        elif not UpdateService.is_refreshing:  # 不在刷新中,已获取到数据
            if UpdateService.last_error:
                self.report({"ERROR"}, UpdateService.last_error)
            elif UpdateService.is_update_available():
                text = bpy.app.translations.pgettext_iface("Update available %s")
                self.report({"INFO"}, text % UpdateService.get_last_version())
            else:
                self.report({"INFO"}, "No updates available")
            self.exit(context)
            return {"FINISHED"}
        return {"PASS_THROUGH"}

    def exit(self, context):
        if self.timer:
            context.window_manager.event_timer_remove(self.timer)
        if context.area:
            context.area.tag_redraw()

    def execute(self, context):
        UpdateService.update_addon_version_info()
        return {"FINISHED"}


class OnlineUpdateAddon(bpy.types.Operator):
    """Native preference-panel presentation of ``UpdateService.job``."""
    bl_idname = "bas.online_update_addon"
    bl_label = "Online Update Addon"
    version: bpy.props.StringProperty(default="")

    timer = None

    def invoke(self, context, event):
        try:
            UpdateService.start_update(self.version)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        wm = context.window_manager
        wm.progress_begin(0, len(UPDATE_STEPS))
        self.timer = wm.event_timer_add(1 / 30, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        job = UpdateService.job
        if context.area:
            context.area.tag_redraw()
        if job.phase in ACTIVE_PHASES:
            context.window_manager.progress_update(UPDATE_STEPS.index(job.phase))
        if event.type == "ESC" and job.cancel():
            self.exit(context)
            return {"CANCELLED"}
        if job.phase == "done":
            self.exit(context)
            self.report({"INFO"}, "Update completed!")
            bpy.ops.bas.restart("INVOKE_DEFAULT")  # 让用户重启BLender
            return {"FINISHED"}
        if job.phase in {"failed", "cancelled"}:
            self.exit(context)
            if job.error:
                self.report({"ERROR"}, job.error)
            return {"FINISHED"}
        return {"PASS_THROUGH"}

    def exit(self, context):
        context.window_manager.event_timer_remove(self.timer)
        context.window_manager.progress_end()

    def execute(self, context):
        start_blender()
        return {"FINISHED"}


class Restart(bpy.types.Operator):
    bl_idname = "bas.restart"
    bl_label = "Restart Blender"

    def invoke(self, context, event):
        return track_dialog(self, context.window_manager.invoke_confirm(self, event, title="Update completed",
                                                     message="Do you want to restart the program to apply the updates? (Remember to save your files)"))

    def execute(self, context):
        restart_blender()
        return {"FINISHED"}


class_list = [
    UpdateAddonUpdateVersionInfo,
    OnlineUpdateAddon,
    Restart,
]

register_class, unregister_class = bpy.utils.register_classes_factory(class_list)


def register():
    register_class()
    URLConfigManager.get_instance().add_service_listener(UpdateService.on_service_changed)


def unregister():
    URLConfigManager.get_instance().remove_service_listener(UpdateService.on_service_changed)
    unregister_class()
