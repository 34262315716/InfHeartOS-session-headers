"""渲染工具 (blender.render): 缩略图渲染与正式渲染, 后台 job 经 DeferredJob 轮询。

交互模式下 ``bpy.ops.render.render("INVOKE_DEFAULT", write_still=True)`` 立即返回,
渲染在 Blender 自己的 job 线程里进行; handler 返回 DeferredJob, 由
MainThreadRunner 每 0.25 s 把 ``check`` 派回主线程判定完成。所有临时改动集中在
``_RenderOverride``, 按 Blender 读取它们的时机分两组恢复 (依 4.2 ``RE_RenderFrame``
源码核对):
- 分辨率 / simplify / 采样: job 线程启动时随 ``scene.render`` 拷入 ``re->r`` 并进入
  渲染 depsgraph 的 evaluated scene, 在首次 check 时恢复 (立刻恢复有竞态风险);
- ``render.filepath``: job 启动时快照进 ``rd.pic``, 留到 ``cleanup`` 立刻恢复;
- ``image_settings`` (媒体类型 / 格式 / 色彩模式 / 位深): **编码格式在 job 结束写盘时
  读 live scene** (``BKE_image_format_init_for_write``), 提前恢复会把错误格式的字节
  写进 ``.png``; 正常完成时 ``cleanup`` 已在 job 之后, 立刻恢复; 超时 / 取消时 job
  还在跑, 改由 ``_restore_format_after_job`` 用 render_complete / render_cancel
  handler 置标志 + ``bpy.app.timers`` 主线程轮询, 等 job 结束再恢复。
``cleanup`` 在完成 / 超时 / 取消 / 异常任一路径都执行, 且幂等。

输出路径策略 (修正官方"接受路径却只留 basename"):
- 纯文件名 → ``<bpy.app.tempdir>/blender_ai_studio/renders/<name>``;
- 带目录的路径必须是绝对路径且位于会话已绑定的编码工作区内, 拒绝 ``..``;
- 扩展名按 ``scene.render.image_settings.file_format`` 归一, 返回真实绝对路径。
"""

from __future__ import annotations

import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..main_thread import DeferredJob
from . import runtime
from .spec import (
    RENDER_ACTION,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    boolean_param,
    float_arg,
    int_arg,
    integer_param,
    number_param,
    object_schema,
    string_param,
)

if TYPE_CHECKING:
    from bpy.types import ImageFormatSettings, RenderSettings, Scene

RENDER_THUMBNAIL = "render_thumbnail_to_path"
RENDER_VIEWPORT = "render_viewport_to_path"

RENDER_SUBDIR = ("blender_ai_studio", "renders")

DEFAULT_THUMBNAIL_DIMENSION = 320
MIN_THUMBNAIL_DIMENSION = 64
MAX_THUMBNAIL_DIMENSION = 1024
DEFAULT_THUMBNAIL_SAMPLES = 16
MAX_SAMPLES = 1024
DEFAULT_THUMBNAIL_TIMEOUT = 120.0
DEFAULT_RENDER_TIMEOUT = 300.0
MIN_RENDER_TIMEOUT = 10.0
MAX_RENDER_TIMEOUT = 3600.0
# 等待主线程首次返回 (启动 job) 的上限。
START_TIMEOUT_SECONDS = 30.0
# is_job_running 不可用时的回退判定: 文件存在且连续两次 poll 大小不变。
_STABLE_POLLS_REQUIRED = 2

# ImageFormatData.file_format → 扩展名 (与 BKE_image_path_ext_from_imformat 一致)。
_FORMAT_EXTENSIONS: dict[str, str] = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "JPEG2000": ".jp2",
    "BMP": ".bmp",
    "TARGA": ".tga",
    "TARGA_RAW": ".tga",
    "OPEN_EXR": ".exr",
    "OPEN_EXR_MULTILAYER": ".exr",
    "HDR": ".hdr",
    "TIFF": ".tif",
    "WEBP": ".webp",
    "CINEON": ".cin",
    "DPX": ".dpx",
    "IRIS": ".rgb",
}
_MOVIE_FORMATS: frozenset[str] = frozenset({"FFMPEG", "AVI_JPEG", "AVI_RAW"})
# 可内联给模型看的格式。
_PREVIEWABLE_FORMATS: frozenset[str] = frozenset({"PNG", "JPEG", "WEBP"})
_KNOWN_IMAGE_SUFFIXES: frozenset[str] = frozenset(_FORMAT_EXTENSIONS.values()) | {".jpeg", ".tiff"}


# ---------------------------------------------------------------------- 输出路径


def resolve_output_path(
    raw: str,
    *,
    workspace_root: Path | None,
    tempdir: Path,
    file_format: str,
) -> Path | str:
    """返回绝对输出路径, 或错误文案 (str)。纯函数, 便于单测。"""
    text = raw.strip()
    if not text:
        return "output_path must not be empty"
    candidate = Path(text)
    if any(part == ".." for part in candidate.parts):
        return "output_path must not contain '..'"
    if len(candidate.parts) == 1:
        target = tempdir.joinpath(*RENDER_SUBDIR) / candidate.name
    else:
        if not candidate.is_absolute():
            return (
                "output_path with a directory must be an absolute path inside the bound "
                "workspace; pass a bare file name to render into the temporary directory"
            )
        if workspace_root is None:
            return (
                "output_path points to a directory but this session has no bound workspace; "
                "pass a bare file name to render into the temporary directory"
            )
        try:
            candidate.resolve().relative_to(workspace_root.resolve())
        except ValueError:
            return f"output_path must be inside the bound workspace {workspace_root}"
        target = candidate
    extension = _FORMAT_EXTENSIONS.get(file_format)
    if extension is not None and target.suffix.lower() != extension:
        if target.suffix.lower() in _KNOWN_IMAGE_SUFFIXES:
            target = target.with_suffix(extension)
        else:
            target = target.with_name(target.name + extension)
    return target


# ---------------------------------------------------------------------- 临时覆盖


def _media_type(image_settings: ImageFormatSettings) -> str | None:
    """5.0 起 ImageFormatData 多了 media_type (IMAGE / MULTI_LAYER_IMAGE / VIDEO), file_format
    的可选值随之收窄 (VIDEO 下只有 FFMPEG); 4.x 没有该属性时返回 None。"""
    if "media_type" not in image_settings.bl_rna.properties:
        return None
    return str(image_settings.media_type)


@dataclass
class _SavedRender:
    """apply 改动前的原值; None 表示该项没有被改动。"""

    filepath: str = ""
    file_format: str = ""
    color_mode: str = ""
    color_depth: str = ""
    media_type: str | None = None
    resolution_x: int | None = None
    resolution_y: int | None = None
    resolution_percentage: int | None = None
    use_simplify: bool = False
    simplify_subdivision_render: int = 0
    cycles_samples: int | None = None
    eevee_samples: int | None = None


class _RenderOverride:
    """集中管理渲染期间的临时设置; 三组 restore_* 各自幂等, restore_all 全恢复。

    按 Blender 读取时机分三组 (见模块 docstring):
    - restore_settings: 分辨率 / simplify / 采样, job 启动时已拷走, 首次 check 即可恢复;
    - restore_filepath: render.filepath, job 启动时快照进 rd.pic, cleanup 时可立刻恢复;
    - restore_format: image_settings (media_type / 格式 / 色彩), job 写盘时读 live scene,
      必须等 job 结束 (正常完成时 cleanup 即满足; 超时 / 取消见 _restore_format_after_job)。

    apply 先存原值再改, 并在改动前就置 pending 标志: 中途任一赋值抛错 (如 5.x 在
    VIDEO 媒体类型下不接受 PNG) 时, 调用方仍可用 restore_all 把已改的部分恢复。
    """

    def __init__(
        self,
        scene: Scene,
        *,
        filepath: str,
        max_dimension: int | None = None,
        samples: int | None = None,
        force_previewable: bool = False,
    ) -> None:
        self.scene = scene
        self.filepath = filepath
        self.max_dimension = max_dimension
        self.samples = samples
        self.force_previewable = force_previewable
        self._saved = _SavedRender()
        self._settings_pending = False
        self._filepath_pending = False
        self._format_pending = False

    @property
    def format_pending(self) -> bool:
        """image_settings 仍是临时值 (只有强制 PNG 的缩略图会为 True)。"""
        return self._format_pending

    # -- apply

    def apply(self) -> None:
        rd = self.scene.render
        settings = rd.image_settings
        saved = self._saved
        saved.filepath = str(rd.filepath)
        self._filepath_pending = True
        rd.filepath = self.filepath
        if self.force_previewable and str(settings.file_format) not in _PREVIEWABLE_FORMATS:
            saved.file_format = str(settings.file_format)
            saved.color_mode = str(settings.color_mode)
            saved.color_depth = str(settings.color_depth)
            self._format_pending = True
            media_type = _media_type(settings)
            if media_type is not None and media_type != "IMAGE":
                # 5.x: VIDEO / MULTI_LAYER_IMAGE 下 file_format 枚举里没有 PNG, 先切回 IMAGE。
                saved.media_type = media_type
                settings.media_type = "IMAGE"
            settings.file_format = "PNG"
        if self.max_dimension is not None:
            width, height = effective_resolution(rd)
            scale = self.max_dimension / max(width, height)
            if scale < 1.0:
                width = max(1, int(round(width * scale)))
                height = max(1, int(round(height * scale)))
            saved.resolution_x = int(rd.resolution_x)
            saved.resolution_y = int(rd.resolution_y)
            saved.resolution_percentage = int(rd.resolution_percentage)
            saved.use_simplify = bool(rd.use_simplify)
            saved.simplify_subdivision_render = int(rd.simplify_subdivision_render)
            self._settings_pending = True
            rd.resolution_x = width
            rd.resolution_y = height
            rd.resolution_percentage = 100
            rd.use_simplify = True
            rd.simplify_subdivision_render = 1
        if self.samples is not None:
            engine = str(rd.engine)
            eevee = self.scene.eevee
            if engine == "CYCLES":
                saved.cycles_samples = int(self.scene.cycles.samples)
                self._settings_pending = True
                self.scene.cycles.samples = self.samples
            elif runtime.is_eevee(engine) and eevee is not None:
                saved.eevee_samples = int(eevee.taa_render_samples)
                self._settings_pending = True
                eevee.taa_render_samples = self.samples

    # -- restore

    def restore_settings(self) -> None:
        """恢复分辨率 / simplify / 采样 (只执行一次); 输出路径与格式留给 restore_all。"""
        if not self._settings_pending:
            return
        self._settings_pending = False
        rd = self.scene.render
        saved = self._saved
        if (
            saved.resolution_x is not None
            and saved.resolution_y is not None
            and saved.resolution_percentage is not None
        ):
            rd.resolution_x = saved.resolution_x
            rd.resolution_y = saved.resolution_y
            rd.resolution_percentage = saved.resolution_percentage
            rd.use_simplify = saved.use_simplify
            rd.simplify_subdivision_render = saved.simplify_subdivision_render
        if saved.cycles_samples is not None:
            self.scene.cycles.samples = saved.cycles_samples
        eevee = self.scene.eevee
        if saved.eevee_samples is not None and eevee is not None:
            eevee.taa_render_samples = saved.eevee_samples

    def restore_filepath(self) -> None:
        """恢复 render.filepath (只执行一次); job 启动时已快照, 随时可恢复。"""
        if not self._filepath_pending:
            return
        self._filepath_pending = False
        self.scene.render.filepath = self._saved.filepath

    def restore_format(self) -> None:
        """恢复 image_settings (只执行一次); 必须在 job 写盘之后调用。"""
        if not self._format_pending:
            return
        self._format_pending = False
        settings = self.scene.render.image_settings
        saved = self._saved
        # RNA 枚举在 stub 里是 Literal, 恢复时只能写回运行期读到的 str。
        if saved.media_type is not None:
            # 先回到原媒体类型, 原 file_format (如 FFMPEG) 才重新成为合法枚举值。
            settings.media_type = saved.media_type  # pyright: ignore[reportAttributeAccessIssue]
        settings.file_format = saved.file_format  # pyright: ignore[reportAttributeAccessIssue]
        # 改回原格式后 color_mode / depth 可能被 Blender 重置; 逐个尝试恢复,
        # 组合非法时 RNA 会抛 TypeError, 不能让它打断清理。
        try:
            settings.color_mode = saved.color_mode  # pyright: ignore[reportAttributeAccessIssue]
        except (TypeError, ValueError, RuntimeError):
            pass
        try:
            settings.color_depth = saved.color_depth  # pyright: ignore[reportAttributeAccessIssue]
        except (TypeError, ValueError, RuntimeError):
            pass

    def restore_all(self) -> None:
        """立刻恢复全部 (同步路径 / 启动失败 / job 已结束时用; 幂等)。"""
        self.restore_settings()
        self.restore_filepath()
        self.restore_format()


# 超时 / 取消后 job 仍在跑时, 等待它结束再恢复格式的轮询间隔与兜底上限。
_DEFERRED_RESTORE_POLL_SECONDS = 0.25
_DEFERRED_RESTORE_MAX_SECONDS = 3600.0


def _restore_format_after_job(override: _RenderOverride) -> None:
    """主线程调用: job 仍在跑, 把 restore_format 推迟到它结束之后。

    render_complete / render_cancel handler 在渲染线程里触发 (RE_RenderFrame 末尾,
    已在写盘之后), 这里只用它置标志, 不碰 bpy 数据; 真正的恢复由 bpy.app.timers
    在主线程轮询执行。另以 is_job_running 与总时长兜底: handler 没触发时 job 一结束
    也恢复, 超过上限则无条件恢复。
    """
    import bpy  # Blender 专有, 惰性

    finished = threading.Event()

    def on_render_done(*_args: object) -> None:
        finished.set()

    handler_lists = (bpy.app.handlers.render_complete, bpy.app.handlers.render_cancel)
    for handler_list in handler_lists:
        handler_list.append(on_render_done)
    deadline = time.monotonic() + _DEFERRED_RESTORE_MAX_SECONDS

    def poll() -> float | None:
        still_running = runtime.job_running("RENDER") is True
        if still_running and not finished.is_set() and time.monotonic() < deadline:
            return _DEFERRED_RESTORE_POLL_SECONDS
        for handler_list in handler_lists:
            if on_render_done in handler_list:
                handler_list.remove(on_render_done)
        override.restore_format()
        return None

    bpy.app.timers.register(poll, first_interval=_DEFERRED_RESTORE_POLL_SECONDS)


def _cleanup_after_job(override: _RenderOverride) -> None:
    """DeferredJob.cleanup: 完成 / 超时 / 取消 / 异常任一路径都执行一次。

    渲染设置与输出路径立刻恢复; 输出格式只有在 job 已结束时才立刻恢复, 否则
    (超时 / 取消, job 还在跑) 交给 _restore_format_after_job, 以免它写盘时把恢复
    后的格式字节写进 .png。
    """
    override.restore_settings()
    override.restore_filepath()
    if not override.format_pending or runtime.job_running("RENDER") is not True:
        override.restore_format()
        return
    _restore_format_after_job(override)


def effective_resolution(render_settings: RenderSettings) -> tuple[int, int]:
    percentage = int(render_settings.resolution_percentage)
    width = max(1, int(int(render_settings.resolution_x) * percentage / 100))
    height = max(1, int(int(render_settings.resolution_y) * percentage / 100))
    return width, height


# ---------------------------------------------------------------------- 渲染流程


def _finish(
    output: Path,
    *,
    width: int,
    height: int,
    engine: str,
    file_format: str,
    started: float,
    return_image: bool,
) -> ToolOutcome:
    if not output.is_file():
        return ToolOutcome.error(
            f"Render job finished but no output file was written to {output} "
            "(the render was cancelled or failed; check Blender's console)."
        )
    data: dict[str, object] = {
        "filepath": str(output),
        "width": width,
        "height": height,
        "engine": engine,
        "file_format": file_format,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    if not return_image:
        return ToolOutcome(data=data)
    if file_format not in _PREVIEWABLE_FORMATS:
        return ToolOutcome(
            text=f"Inline preview is not available for {file_format}; open the file instead.",
            data=data,
        )
    # 缩放副本放独立临时目录: output 可能在用户工作区, 不能留下 *_rN 文件。
    with tempfile.TemporaryDirectory(prefix="bas_render_preview_") as tmp:
        packed = runtime.pack_image(output, size_limit=runtime.MAX_IMAGE_BYTES, work_dir=Path(tmp))
        if isinstance(packed, str):
            return ToolOutcome(text=f"Rendered, but the preview could not be attached: {packed}", data=data)
        image, size_text = packed
    return ToolOutcome(text=f"Preview attached ({size_text}).", data=data, images=(image,))


def _render(
    tool_name: str,
    args: dict[str, object],
    context: ToolContext,
    *,
    max_dimension: int | None,
    samples: int | None,
    force_previewable: bool,
) -> ToolOutcome | DeferredJob[ToolOutcome]:
    import bpy  # Blender 专有, 惰性

    scene, _view_layer = runtime.resolve_scene_and_view_layer()
    rd = scene.render
    file_format = str(rd.image_settings.file_format)
    if file_format in _MOVIE_FORMATS and not force_previewable:
        return ToolOutcome.error(
            f"The scene output format is a movie ({file_format}); {tool_name} writes a single "
            "image. Set scene.render.image_settings.file_format to an image format first."
        )
    effective_format = "PNG" if force_previewable and file_format not in _PREVIEWABLE_FORMATS else file_format
    output = resolve_output_path(
        str(args["output_path"]),
        workspace_root=context.workspace_root,
        tempdir=Path(bpy.app.tempdir),
        file_format=effective_format,
    )
    if isinstance(output, str):
        return ToolOutcome.error(output)
    if runtime.job_running("RENDER") is True:
        return ToolOutcome.error("A render job is already running in Blender; wait for it to finish and retry.")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return ToolOutcome.error(f"Cannot create output directory {output.parent}: {exc}")
    if output.exists():
        try:
            output.unlink()
        except OSError as exc:
            return ToolOutcome.error(f"Cannot overwrite existing file {output}: {exc}")

    return_image = bool(args["return_image"])
    timeout_seconds = float_arg(args, "timeout_seconds")
    override = _RenderOverride(
        scene,
        filepath=str(output),
        max_dimension=max_dimension,
        samples=samples,
        force_previewable=force_previewable,
    )
    started = time.monotonic()
    try:
        override.apply()
    except (TypeError, ValueError, RuntimeError) as exc:
        # RNA 枚举赋值失败 (版本差异); 已改的部分立刻恢复, 不能留下被覆盖的 filepath。
        override.restore_all()
        return ToolOutcome.error(f"Could not apply temporary render settings: {exc}")
    width, height = effective_resolution(rd)
    engine = str(rd.engine)

    def finish() -> ToolOutcome:
        return _finish(
            output,
            width=width,
            height=height,
            engine=engine,
            file_format=effective_format,
            started=started,
            return_image=return_image,
        )

    if bpy.app.background:
        try:
            bpy.ops.render.render(write_still=True)
        except RuntimeError as exc:
            return ToolOutcome.error(f"Render failed: {exc}")
        finally:
            override.restore_all()
        return finish()

    # 渲染工具不声明 requires_window (后台模式也可用), 交互模式下与其他工具一样
    # 用 temp_override 给算子补窗口: timer 上下文不保证带 window。
    window = runtime.resolve_window()
    try:
        if window is not None:
            with bpy.context.temp_override(window=window):
                result = bpy.ops.render.render("INVOKE_DEFAULT", write_still=True)
        else:
            result = bpy.ops.render.render("INVOKE_DEFAULT", write_still=True)
    except RuntimeError as exc:
        override.restore_all()
        return ToolOutcome.error(f"Could not start the render job: {exc}")
    if "CANCELLED" in result:
        # screen_render_invoke 有几条不带 report 的 OPERATOR_CANCELLED 路径 (已有渲染 job、
        # 引擎不可渲染、序列器场景递归): 不会抛异常, 只能看返回值; 不能等 poll 再报"无输出"。
        override.restore_all()
        return ToolOutcome.error(
            "Blender refused to start the render job (another render may be running, or the "
            "engine cannot render this scene); check Blender's status bar and retry."
        )

    stable_polls = 0
    last_size = -1

    def check() -> ToolOutcome | None:
        nonlocal stable_polls, last_size
        running = runtime.job_running("RENDER")
        if running is None:
            # 无 is_job_running (待 4.2 实机核对): 文件存在且大小连续稳定即视为完成。
            override.restore_settings()
            if not output.is_file():
                return None
            size = output.stat().st_size
            stable_polls = stable_polls + 1 if size == last_size and size > 0 else 0
            last_size = size
            if stable_polls < _STABLE_POLLS_REQUIRED:
                return None
            return finish()
        # job 线程启动时已拷走分辨率 / 采样, 此时恢复它们不再影响本次渲染;
        # 输出路径与格式要等 job 写盘后由 cleanup 恢复。
        override.restore_settings()
        if running:
            return None
        return finish()

    def cleanup() -> None:
        _cleanup_after_job(override)

    return DeferredJob(check=check, timeout_seconds=timeout_seconds, cleanup=cleanup)


def render_thumbnail_to_path(args: dict[str, object], context: ToolContext) -> ToolOutcome | DeferredJob[ToolOutcome]:
    return _render(
        RENDER_THUMBNAIL,
        args,
        context,
        max_dimension=int_arg(args, "max_dimension"),
        samples=int_arg(args, "samples"),
        force_previewable=True,
    )


def render_viewport_to_path(args: dict[str, object], context: ToolContext) -> ToolOutcome | DeferredJob[ToolOutcome]:
    return _render(
        RENDER_VIEWPORT,
        args,
        context,
        max_dimension=None,
        samples=None,
        force_previewable=False,
    )


# ---------------------------------------------------------------------- 工具表


_OUTPUT_PATH_DESCRIPTION = (
    "Where to write the image. A bare file name goes to Blender's temporary directory "
    "(blender_ai_studio/renders/); a path with directories must be absolute and inside "
    "the bound workspace. The extension is normalised to the scene's output format. The "
    "real absolute path is returned."
)
_TIMEOUT_DESCRIPTION = "Seconds to wait for the render job before giving up (settings are restored either way)."

SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=RENDER_THUMBNAIL,
        description=(
            "Render a quick low-resolution preview of the scene through the active camera "
            "and, by default, return it inline so you can look at it. Temporarily lowers "
            "resolution to max_dimension, samples to `samples`, enables simplify and forces "
            "a PNG output; all settings are restored afterwards. Runs as a background job "
            "(the tool returns when it finishes). Use it to check lighting, framing and "
            "materials cheaply before a full render."
        ),
        parameters=object_schema(
            {
                "output_path": string_param(_OUTPUT_PATH_DESCRIPTION, default="thumbnail.png"),
                "max_dimension": integer_param(
                    "Longest edge of the thumbnail in pixels.",
                    minimum=MIN_THUMBNAIL_DIMENSION,
                    maximum=MAX_THUMBNAIL_DIMENSION,
                    default=DEFAULT_THUMBNAIL_DIMENSION,
                ),
                "samples": integer_param(
                    "Render samples for Cycles / EEVEE during the thumbnail.",
                    minimum=1,
                    maximum=MAX_SAMPLES,
                    default=DEFAULT_THUMBNAIL_SAMPLES,
                ),
                "return_image": boolean_param("Attach the rendered image inline.", default=True),
                "timeout_seconds": number_param(
                    _TIMEOUT_DESCRIPTION,
                    minimum=MIN_RENDER_TIMEOUT,
                    maximum=MAX_RENDER_TIMEOUT,
                    default=DEFAULT_THUMBNAIL_TIMEOUT,
                ),
            }
        ),
        action=RENDER_ACTION,
        handler=render_thumbnail_to_path,
        timeout_seconds=START_TIMEOUT_SECONDS,
        approval_title="Render thumbnail",
    ),
    ToolSpec(
        name=RENDER_VIEWPORT,
        description=(
            "Render the scene through the active camera with the CURRENT render settings "
            "(resolution, samples, engine, output format) and write the image to "
            "output_path. This is a full render, NOT an OpenGL viewport capture: for what "
            "the 3D viewport shows use get_screenshot_of_area_as_image('VIEW_3D'); for a "
            "cheap preview use render_thumbnail_to_path. Can take long; runs as a background "
            "job and returns when finished. Only render.filepath is touched and restored."
        ),
        parameters=object_schema(
            {
                "output_path": string_param(_OUTPUT_PATH_DESCRIPTION, default="render.png"),
                "return_image": boolean_param(
                    "Attach the rendered image inline (downscaled). Default false.",
                    default=False,
                ),
                "timeout_seconds": number_param(
                    _TIMEOUT_DESCRIPTION,
                    minimum=MIN_RENDER_TIMEOUT,
                    maximum=MAX_RENDER_TIMEOUT,
                    default=DEFAULT_RENDER_TIMEOUT,
                ),
            }
        ),
        action=RENDER_ACTION,
        handler=render_viewport_to_path,
        timeout_seconds=START_TIMEOUT_SECONDS,
        approval_title="Render scene image",
    ),
)


__all__ = [
    "RENDER_SUBDIR",
    "RENDER_THUMBNAIL",
    "RENDER_VIEWPORT",
    "SPECS",
    "effective_resolution",
    "render_thumbnail_to_path",
    "render_viewport_to_path",
    "resolve_output_path",
]
