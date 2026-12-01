import mimetypes
from pathlib import Path
from shutil import copyfile
from typing import TYPE_CHECKING

import bpy

from ..logger import logger
from ..i18n.translations.zh_HANS import OPS_TCTX
from ..utils import png_name_suffix, get_temp_folder, save_image_to_temp_folder, refresh_image_preview, \
    get_edit_main_image
from ..utils.area import check_region_is_ai, find_image_editor_areas
from ..utils.render import capture_render_context
from ..studio.core.exception import TranslatableExceptionMixin
from .mask_image import get_active_mask

if TYPE_CHECKING:
    from ..studio.config.model_config import ModelConfig
    from ..studio.config.model_registry import ModelRegistry


class NativeImageEditSubmissionError(TranslatableExceptionMixin, ValueError):
    """Keep validation messages translatable until they reach the editor UI."""


def get_history_by_task_id(task_id, scene=None):
    try:
        scene = scene or getattr(bpy.context, "scene", None)
        if oii := getattr(scene, "blender_ai_studio_property", None):
            for h in oii.edit_history:
                if h.task_id == task_id:
                    return h
    except ReferenceError:
        return None
    return None


def _image_origin(image):
    if image is None:
        return None
    try:
        props = getattr(image, "blender_ai_studio_property", None)
        return getattr(props, "origin_image", None) or image
    except ReferenceError:
        return None


def _image_belongs_to_origin(image, origin_image):
    return origin_image is not None and (
        image == origin_image or _image_origin(image) == origin_image
    )


def _matching_history_for_image(histories, image):
    origin_image = _image_origin(image)
    if origin_image is None:
        return None
    for history in reversed(histories):
        try:
            if history.origin_image == image or history.origin_image == origin_image:
                return history
            if any(item.image == image for item in history.generated_images):
                return history
        except ReferenceError:
            continue
    return None


def _replace_visible_source_images(scene, origin_image, generated_image):
    """Switch only initiating-scene editors still showing this edit chain."""
    try:
        windows = bpy.context.window_manager.windows
    except (AttributeError, ReferenceError):
        return
    for window in windows:
        try:
            if window.scene != scene:
                continue
            for area in window.screen.areas:
                if area.type != "IMAGE_EDITOR":
                    continue
                if not any(check_region_is_ai(region) for region in area.regions):
                    continue
                space = area.spaces.active
                if _image_belongs_to_origin(getattr(space, "image", None), origin_image):
                    space.image = generated_image
                    if redraw := getattr(area, "tag_redraw", None):
                        redraw()
        except ReferenceError:
            continue


def _resolved_model_option(
    model: "ModelConfig", name: str, value: str | None, fallback: str,
) -> str:
    definition = model.get_parameter(name) or {}
    options = definition.get("options") or []
    use_default = value == "None" or not value
    if use_default:
        value = definition.get("default") or (options[0] if options else fallback)
    # Remote catalogs canonicalize Auto to auto; local templates may retain
    # Auto. Send the actual catalog token without accepting unrelated values.
    if name == "aspect_ratio" and value.lower() == "auto" and value not in options:
        value = next((option for option in options if option.lower() == "auto"), value)
    if use_default and options and value not in options:
        value = options[0]
    if options and value not in options:
        raise NativeImageEditSubmissionError(
            "{parameter} '{value}' is not supported by model '{model_name}'",
            parameter=name, value=value, model_name=model.model_name,
        )
    return value


def build_native_edit_submission(
    model_registry: "ModelRegistry",
    model_name: str,
    prompt: str,
    origin_image_path: str,
    reference_image_paths: list[str],
    mask_image_path: str,
    resolution: str | None,
    aspect_ratio: str | None,
    *,
    replace_original: bool = False,
) -> tuple[str, dict[str, str | bool | list[str]]]:
    """Build the legacy editor request against the current generation contract."""
    model = model_registry.get_model(model_name)
    if not model.supports_action("edit"):
        raise NativeImageEditSubmissionError(
            "Model '{model_name}' does not support image editing", model_name=model_name,
        )

    aspect_ratio = _resolved_model_option(model, "aspect_ratio", aspect_ratio, "Auto")
    model_id = model_registry.resolve_submit_id(model_name) or model.model_id
    if not model_id:
        raise NativeImageEditSubmissionError(
            "No submit ID is available for model '{model_name}'", model_name=model_name,
        )

    references = []
    if mask_image_path:
        references.append(mask_image_path)
    references.extend(path for path in reference_image_paths if path)
    reference_definition = model.get_parameter("reference_images") or {}
    reference_limit = reference_definition.get("limit")
    # V2 uploads the original together with mask/reference assets in one set.
    if isinstance(reference_limit, int) and 1 + len(references) > reference_limit:
        raise NativeImageEditSubmissionError(
            "Too many input images: {count}, must be at most {limit} for model '{model_name}'",
            count=1 + len(references), limit=reference_limit, model_name=model_name,
        )
    params: dict[str, str | bool | list[str]] = {
        "main_image": origin_image_path,
        "prompt": prompt,
        "reference_images": references,
        "aspect_ratio": aspect_ratio,
        "__action": "edit",
    }
    if model.get_parameter("resolution") is not None:
        params["resolution"] = _resolved_model_option(model, "resolution", resolution, "1K")
    if replace_original:
        params["__replace_original"] = True
    return model_id, params


def _save_task_output(temp_folder, generate_image_name, task_id, index, mime_type, data):
    ext = mimetypes.guess_extension(mime_type) or ""
    suffix = f"_{index}" if index else ""
    save_file = Path(temp_folder).joinpath(
        f"{generate_image_name}_Output_{task_id}{suffix}{ext}"
    )
    if isinstance(data, bytes):
        save_file.write_bytes(data)
    elif isinstance(data, str) and Path(data).is_file():
        copyfile(data, save_file)
    else:
        raise TypeError(f"Unsupported image result data: {type(data).__name__}")
    return save_file


def add_callback(task, temp_folder, generate_image_name, scene=None):
    from ..studio.tasks import TaskResult, TaskState, Task
    task_id = task.task_id
    scene = scene or getattr(bpy.context, "scene", None)

    # 2. 注册回调
    def on_state_changed(event_data):
        def f():
            edit_history = get_history_by_task_id(task_id, scene)
            if edit_history is None:
                return
            _task: Task = event_data["task"]
            old_state: TaskState = event_data["old_state"]
            new_state: TaskState = event_data["new_state"]
            text = f"状态改变: {old_state.value} -> {new_state.value}"
            logger.info(text)
            try:
                edit_history.running_state = new_state.value
                if new_state == TaskState.CANCELLED:
                    edit_history.stop_running()
            except Exception as e:
                logger.error(str(e))

        bpy.app.timers.register(f, first_interval=0.1)

    def on_progress(event_data):
        def f():
            # {
            #     "current_step": 2,
            #     "total_steps": 4,
            #     "percentage": 0.5,
            #     "message": "正在调用 API...",
            #     "details": {},
            # }
            _task: Task = event_data["task"]
            progress: dict = event_data["progress"]
            percent = progress["percentage"]
            message = progress["message"]
            p = bpy.app.translations.pgettext("Progress")
            text = f"{p}: {percent * 100}% - {message}"
            edit_history = get_history_by_task_id(task_id, scene)
            if edit_history is None:
                return

            try:
                edit_history.running_progress = percent
                edit_history.running_message = text
            except Exception as e:
                logger.error(str(e))
            logger.info(text)

        bpy.app.timers.register(f, first_interval=0.1)

    def on_completed(event_data):
        def f():
            # result_data = {
            #     "image_data": b"",
            #     "mime_type": "image/png",
            #     "width": 1024,
            #     "height": 1024,
            # }
            edit_history = get_history_by_task_id(task_id, scene)
            if edit_history is None:
                return

            _task: Task = event_data["task"]
            result: TaskResult = event_data["result"]
            results: list[tuple[str, str | bytes]] = result.data
            if not results:
                logger.warning("No results")
                edit_history.stop_running()
                edit_history.running_state = "failed"
                edit_history.running_message = "No image result"
                return

            try:
                try:
                    origin_image = edit_history.origin_image
                except ReferenceError:
                    origin_image = None
                loaded_count = 0
                for index, (mime_type, data) in enumerate(results):
                    if not mime_type.startswith("image/"):
                        continue
                    save_file = _save_task_output(
                        temp_folder,
                        generate_image_name,
                        task_id,
                        index,
                        mime_type,
                        data,
                    )
                    logger.info(f"任务完成: {_task.task_id} {save_file}")
                    gi = bpy.data.images.load(str(save_file), check_existing=False)
                    try:
                        gi.preview_ensure()
                        gi.name = generate_image_name if index == 0 else f"{generate_image_name}_{index}"

                        if origin_image is not None:
                            try:
                                gi.blender_ai_studio_property.origin_image = origin_image
                                origin_image.blender_ai_studio_property.add_generated_image(gi)
                            except ReferenceError:
                                origin_image = None

                        _replace_visible_source_images(scene, origin_image, gi)

                        edit_history.add_generated_image(gi)
                        loaded_count += 1
                    except Exception:
                        logger.exception("生成完成设置生成图像到活动项错误")

                if loaded_count == 0:
                    raise ValueError("Task completed without a loadable image result")
                edit_history.stop_running()
                edit_history.running_state = "completed"
                edit_history.running_message = "Running completed"

            except Exception as e:
                edit_history.stop_running()
                edit_history.running_state = "failed"
                edit_history.running_message = str(e)
                logger.exception("Failed to process native image edit result")

        bpy.app.timers.register(f, first_interval=0.1)

    def on_failed(event_data):
        def f():
            from ..studio.core.exception import TaskPrepareException

            text = f"on_failed {event_data}"
            logger.info(text)

            _task: Task = event_data["task"]
            result: TaskResult = event_data["result"]
            try:
                edit_history = get_history_by_task_id(task_id, scene)
                if edit_history is None:
                    return
                edit_history.running_state = "failed"

                if not result.success:
                    edit_history.running_message = str(result.error or "Unknown error")
                    logger.info(edit_history.running_message)
                    if isinstance(result.error, TaskPrepareException):
                        edit_history.failed_check_state = "COMPLETED"
                else:
                    edit_history.running_message = "Unknown error" + " " + str(result.data)
                edit_history.stop_running()
            except Exception as e:
                logger.error(str(e))
            oii = getattr(scene, "blender_ai_studio_property", None)
            if oii is not None:
                oii.check_all_failed(True)

        bpy.app.timers.register(f, first_interval=0.1)

    def on_submitted(event_data):
        from ..studio.account import Account

        _task: Task = event_data["task"]
        # V2 returns asynchronously. The account poller resolves the local
        # request ID to its backend task and later hydrates this native history.
        account = Account.get_instance()
        account.add_task_ids_to_fetch_status_threaded([_task.task_id])
        account.fetch_credits()

        def f():
            edit_history = get_history_by_task_id(task_id, scene)
            if edit_history is None:
                return
            edit_history.running_state = "submitted"
            edit_history.running_message = "Task submitted; waiting for remote result"

        bpy.app.timers.register(f, first_interval=0.1)

    task.register_callback("state_changed", on_state_changed)
    task.register_callback("progress_updated", on_progress)
    task.register_callback("completed", on_completed)
    task.register_callback("failed", on_failed)
    task.register_callback("submitted", on_submitted)


class ApplyAiEditImage(bpy.types.Operator):
    bl_idname = "bas.apply_ai_edit_image"
    bl_description = "Apply AI Edit Image"
    bl_translation_context = OPS_TCTX
    bl_label = "Apply AI Edit"
    bl_options = {"REGISTER"}
    running_operator: bpy.props.StringProperty(default=bl_label, options={"HIDDEN", "SKIP_SAVE"})

    _timer = None

    def invoke(self, context, event):
        result = self.execute(context)
        if result != {"FINISHED"}:
            return result

        if self.__class__._timer is None:
            self.__class__._timer = context.window_manager.event_timer_add(1 / 60, window=context.window)
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL", "PASS_THROUGH"}
        return {"FINISHED"}

    def exit(self, context):
        if self.__class__._timer:
            context.window_manager.event_timer_remove(self.__class__._timer)
            self.__class__._timer = None
        if context.area:
            context.area.tag_redraw()

    def modal(self, context, event):
        oii = context.scene.blender_ai_studio_property
        areas = find_image_editor_areas()
        for area in areas:
            area.tag_redraw()

        if not any(
            getattr(scene, "blender_ai_studio_property", None)
            and scene.blender_ai_studio_property.running_task_list
            for scene in bpy.data.scenes
        ):
            self.exit(context)
            return {"FINISHED"}
        return {"PASS_THROUGH"}

    def execute(self, context):
        oii = context.scene.blender_ai_studio_property
        origin_image = get_edit_main_image(context)
        aspect_ratio = oii.aspect_ratio
        resolution = oii.resolution
        if not origin_image:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No image"))
            return {"CANCELLED"}

        if not oii.prompt.strip():
            self.report({"ERROR"}, bpy.app.translations.pgettext("Please enter the prompt"))
            return {"CANCELLED"}

        generate_image_name = png_name_suffix(origin_image.name, f"_{self.running_operator}")
        # 将blender图片保存到临时文件夹
        try:
            temp_folder = get_temp_folder(prefix="edit")
        except PermissionError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}

        origin_image_file_path = save_image_to_temp_folder(origin_image, temp_folder)
        reference_images_path = []
        mask_image_path = ""

        if not origin_image_file_path:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Could not save the image"))
            return {"CANCELLED"}
        oii.clear_invalid_data()
        for ri in oii.reference_images:
            if ri.image:
                if rii := save_image_to_temp_folder(ri.image, temp_folder):
                    reference_images_path.append(rii)
                else:
                    self.report({"ERROR"}, bpy.app.translations.pgettext("Could not save the reference image"))
                    return {"CANCELLED"}
            else:
                self.report({"ERROR"}, bpy.app.translations.pgettext("Reference image not found"))
                return {"CANCELLED"}

        mask_image = get_active_mask(context, origin_image)

        if mask_image:
            if mask_path := save_image_to_temp_folder(mask_image, temp_folder):
                mask_image_path = mask_path
            else:
                self.report({"ERROR"}, bpy.app.translations.pgettext("Could not save the mask image"))
                return {"CANCELLED"}

        logger.debug(
            "Native image edit prepared: model=%s resolution=%s aspect_ratio=%s "
            "references=%d mask=%s",
            oii.model_name,
            resolution,
            aspect_ratio,
            len(reference_images_path),
            bool(mask_image_path),
        )
        try:
            for i in range(oii.batch_count):
                self.task_start(
                    context, resolution,
                    aspect_ratio,
                    origin_image,
                    origin_image_file_path,
                    oii.reference_images,
                    reference_images_path,
                    oii.mask_images,
                    mask_image_path,
                    temp_folder,
                    generate_image_name,
                )
        except Exception as e:
            logger.error(str(e))
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}

    def cancel(self, context):
        self.exit(context)

    def task_start(self,
                   context,
                   resolution,
                   aspect_ratio,
                   origin_image,
                   origin_image_file_path,
                   reference_images,
                   reference_images_path,
                   mask_images,
                   mask_image_path,
                   temp_folder,
                   generate_image_name,
                   ):

        from ..studio.tasks import UniversalModelTask, TaskManager
        from ..studio.account import Account
        from ..studio.clients.submission_gate import require_submission
        from ..studio.config.model_registry import ModelRegistry

        oii = context.scene.blender_ai_studio_property

        account = Account.get_instance()
        model_registry = ModelRegistry.get_instance()
        model_name = oii.model_name  # service catalog model name
        model_id, params = build_native_edit_submission(
            model_registry=model_registry,
            model_name=model_name,
            prompt=oii.prompt,
            origin_image_path=origin_image_file_path,
            reference_image_paths=reference_images_path,
            mask_image_path=mask_image_path,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
        )
        logger.info(f"model_name:{model_name} submit_model_id:{model_id}")

        model_config = model_registry.get_model_by_id(model_id)
        require_submission(account, model_config)
        task = UniversalModelTask(
            model_id=model_id,
            auth=account.task_auth(model_config),
            params=params,
            context=capture_render_context(),
        )

        # Only expose a running history item after task construction succeeds.
        edit_history = oii.edit_history.add()
        edit_history.start_running(model_name)
        edit_history.running_operator = self.running_operator
        edit_history.prompt = oii.prompt
        edit_history.origin_image = origin_image
        edit_history.mask_index = oii.mask_index
        edit_history.generation_resolution = params.get("resolution", "")
        edit_history.generation_aspect_ratio = params["aspect_ratio"]
        edit_history.generation_batch_count = oii.batch_count
        edit_history.running_state = "running"
        edit_history.running_progress = 0.1
        for mi in mask_images:
            m = edit_history.mask_images.add()
            m.image = mi.image
        for ri in reference_images:
            r = edit_history.reference_images.add()
            r.image = ri.image
        refresh_image_preview(origin_image)

        edit_history.running_message = "Start..."
        edit_history.task_id = task.task_id
        add_callback(task, temp_folder, generate_image_name, context.scene)
        try:
            TaskManager.get_instance().submit_task(task)
        except Exception:
            edit_history.running_state = "failed"
            edit_history.running_message = "Task submission failed"
            edit_history.stop_running()
            raise
        logger.info(f"任务提交: {task.task_id}")


class SmartFixImage(bpy.types.Operator):
    bl_idname = "bas.smart_fix"
    bl_description = "Smart Fix"
    bl_translation_context = OPS_TCTX
    bl_label = "Smart Fix"
    bl_options = {"REGISTER"}

    def execute(self, context):
        oii = context.scene.blender_ai_studio_property
        oii.prompt = "[智能修复]"

        self.report({"INFO"}, bpy.app.translations.pgettext("Smart Fix - unifying colors, contrast, lighting..."))
        try:
            bpy.ops.bas.apply_ai_edit_image("INVOKE_DEFAULT", running_operator=self.bl_label)
        except Exception as e:
            self.report({"ERROR"}, str(e))
        return {"FINISHED"}


class ReRenderImage(bpy.types.Operator):
    bl_idname = "bas.rerender_image"
    bl_translation_context = OPS_TCTX
    bl_label = "ReRender Image"
    bl_options = {"REGISTER"}
    bl_description = "Generate a new variation with the same prompt and settings"

    def execute(self, context):
        oii = context.scene.blender_ai_studio_property

        image = context.space_data.image

        if not image:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No image in editor"))
            return {"CANCELLED"}

        history = _matching_history_for_image(oii.edit_history, image)
        if history is None:
            self.report({"INFO"}, bpy.app.translations.pgettext("No history yet. Use Render first."))
            return {"CANCELLED"}
        history.restore_history(context)

        self.report({"INFO"}, bpy.app.translations.pgettext("Re-rendering with previous settings..."))

        try:
            bpy.ops.bas.apply_ai_edit_image("INVOKE_DEFAULT", running_operator=self.bl_label)
        except Exception as e:
            self.report({"ERROR"}, str(e))
        return {"FINISHED"}
