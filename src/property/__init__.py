from __future__ import annotations

import time
from datetime import datetime

import bpy
from bpy.app.handlers import persistent

from .. import logger
from ..i18n import PROP_TCTX, _T
from .transform_tool_props import BasTransformProSceneProps
from ..studio.account import Account, TaskStatus
from ..studio.config.model_registry import ModelRegistry
from ..studio.core.common import GenerationType
from ..studio.core.pricing import PricingContext, PricingService
from ..utils import get_custom_icon, get_edit_main_image, time_diff_to_str, get_pref
from ..utils.property import get_bl_property, set_bl_property

translation_context = {}
_dynamic_enum_items_cache = {}

if bpy.app.version >= (4, 0, 0):
    translation_context["translation_context"] = PROP_TCTX


def _cache_dynamic_enum_items(scope: str, items: list[tuple[str, str, str]]):
    """Keep dynamic enum strings alive for Blender's C-side callbacks."""
    cache_key = (scope, tuple(items))
    return _dynamic_enum_items_cache.setdefault(cache_key, items)


def _image_preview_icon_id(image) -> int:
    return getattr(getattr(image, "preview", None), "icon_id", 0)


class ImageItem(bpy.types.PropertyGroup):
    """集合使用的项,需要使用PropertyGroup包装一下才能被CollectionProperty使用"""

    image: bpy.props.PointerProperty(translation_context=PROP_TCTX, type=bpy.types.Image, name='Image')


class MaskImageProperty(bpy.types.PropertyGroup):
    """
    图片属性
    """

    origin_image: bpy.props.PointerProperty(translation_context=PROP_TCTX, type=bpy.types.Image, name='Original Image', description="Source image for generation or masking")
    generated_images: bpy.props.CollectionProperty(translation_context=PROP_TCTX, type=ImageItem, name='Generated Images')
    is_mask_image: bpy.props.BoolProperty(name="Mask Image", default=False, translation_context=PROP_TCTX)
    is_edit_mask_image: bpy.props.BoolProperty(name="Edit Mask Image", default=False, translation_context=PROP_TCTX)

    def add_generated_image(self, image):
        gi = self.generated_images.add()
        gi.image = image


class GeneralProperty:
    """
    参考图片属性
    在历史及生成面板都有使用
    """

    reference_images: bpy.props.CollectionProperty(translation_context=PROP_TCTX, type=ImageItem, name='Reference Images', description='The current model determines the maximum number of images')
    mask_images: bpy.props.CollectionProperty(translation_context=PROP_TCTX, type=ImageItem, name='Edited Images')
    mask_index: bpy.props.IntProperty(name="Mask Image Index", default=0, translation_context=PROP_TCTX)
    # Consumers resolve this scene selection through get_active_mask(context)
    # so masks from a different source image cannot be used accidentally.

    prompt: bpy.props.StringProperty(
        name="Prompt",
        maxlen=10000,
        translation_context=PROP_TCTX,
    )

    def clear_invalid_data(self):
        while True:
            is_ok = True
            for index, mask_image in enumerate(self.mask_images):
                if not mask_image.image:
                    self.mask_images.remove(index)
                    if self.mask_index == index:
                        self.mask_index = -1
                    elif self.mask_index > index:
                        self.mask_index -= 1
                    is_ok = False
                    break
            for index, ri in enumerate(self.reference_images):
                if not ri.image:
                    self.reference_images.remove(index)
                    is_ok = False
                    break
            if is_ok:
                return


class HistoryState:
    ACTIVE_STATES = frozenset({"pending", "preparing", "running", "processing", "submitted"})

    running_operator: bpy.props.StringProperty()
    running_state: bpy.props.StringProperty(name="running    completed    failed TaskState", translation_context=PROP_TCTX)
    running_message: bpy.props.StringProperty()
    running_progress: bpy.props.FloatProperty(translation_context=PROP_TCTX, name='Progress', min=0, max=1.0)

    start_time: bpy.props.IntProperty(translation_context=PROP_TCTX, name='Start Time')
    end_time: bpy.props.IntProperty(translation_context=PROP_TCTX, name='End Time')

    @property
    def is_running(self) -> bool:
        return self.running_state in self.ACTIVE_STATES

    def clear_running_state(self):
        self.running_operator = ""
        self.running_message = ""
        self.running_state = ""


class HistoryFailedCheck:
    """历史失败检查
    如果生成的过程中失败了,要检查是否正确的生成了的
    """

    task_id: bpy.props.StringProperty(translation_context=PROP_TCTX, name='Task ID')
    failed_check_state: bpy.props.EnumProperty(
        name="Check Failed",
        translation_context=PROP_TCTX,
        items=[
            ("NOT_CHECKED", 'Not Checked', ""),
            # ("FAILED", "检查失败", ""), 应该没有这种情况
            ("COMPLETED", 'Check Complete', ""),
            ("CHECKING", 'Checking', ""),
        ],
        default="NOT_CHECKED",
    )
    is_refund_points: bpy.props.BoolProperty(translation_context=PROP_TCTX, name='Credits Refunded', default=False)
    failed_check_message: bpy.props.StringProperty(translation_context=PROP_TCTX, name='Check Details')

    @property
    def is_have_failed_check(self) -> bool:
        """是需要错误检查的"""
        if self.running_state == "submitted":
            return True
        if self.running_state == "failed":  # 生成状态是错误
            if self.failed_check_state != "COMPLETED":  # 没检查完成 ,就需要一直检查
                return True
        return False

    def draw_failed_check(self, layout: bpy.types.UILayout):
        column = layout.column()
        if self.is_refund_points:
            column.label(text="Credits Refunded")
        if self.failed_check_message:
            column.alert = self.running_state == "failed"
            for j in self.failed_check_message.split("\n"):
                column.label(text=j)


class EditHistory(HistoryState, GeneralProperty, HistoryFailedCheck, bpy.types.PropertyGroup):
    origin_image: bpy.props.PointerProperty(translation_context=PROP_TCTX, type=bpy.types.Image, name='Original Image')
    generated_images: bpy.props.CollectionProperty(translation_context=PROP_TCTX, type=ImageItem, name='Generated Images')

    generation_time: bpy.props.StringProperty(translation_context=PROP_TCTX, name='Generation Time')
    generation_model: bpy.props.StringProperty(translation_context=PROP_TCTX, name='Generation Model')
    generation_resolution: bpy.props.StringProperty(translation_context=PROP_TCTX, name='Generation Resolution')
    generation_aspect_ratio: bpy.props.StringProperty(translation_context=PROP_TCTX, name='Generation Aspect Ratio')
    generation_batch_count: bpy.props.IntProperty(translation_context=PROP_TCTX, name='Generation Batch Count', default=1, min=1)

    expand_history: bpy.props.BoolProperty(default=False)

    def add_generated_image(self, image):
        gih = self.generated_images.add()
        gih.image = image

    def start_running(self, model_name: str):
        """开始运行"""
        self.generated_image = None
        self.origin_image = None
        self.start_time = int(time.time())
        self.end_time = 0
        self.generation_model = model_name
        self.generation_time = self.name = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def stop_running(self):
        """停止运行"""
        self.end_time = int(time.time())

    def restore_history(self, context):
        """恢复历史,将历史项里面的全部复制回来"""
        oii = context.scene.blender_ai_studio_property
        oii.prompt = self.prompt
        oii.mask_index = self.mask_index
        available_models = {item[0] for item in oii.get_models_name_items(context)}
        if self.generation_model in available_models:
            oii.model_name = self.generation_model
        available_resolutions = {item[0] for item in oii.get_resolution_items(context)}
        if self.generation_resolution in available_resolutions:
            oii.resolution = self.generation_resolution
        available_aspect_ratios = {item[0] for item in oii.get_aspect_ratio_items(context)}
        if self.generation_aspect_ratio in available_aspect_ratios:
            oii.aspect_ratio = self.generation_aspect_ratio
        oii.batch_count = max(1, self.generation_batch_count)
        oii.reference_images.clear()
        for ri in self.reference_images:
            nri = oii.reference_images.add()
            nri.name = ri.name
            nri.image = ri.image

        oii.mask_images.clear()
        for mi in self.mask_images:
            nmi = oii.mask_images.add()
            nmi.name = mi.name
            nmi.image = mi.image

        if space_data := getattr(context, "space_data", None):
            if self.origin_image:
                setattr(space_data, "image", self.origin_image)

    def draw_history(self, context, layout: bpy.types.UILayout, index):
        if self.is_running:
            self.draw_task(context, layout)
            return
        box = layout.box()

        self.draw_debug(box)
        self.draw_failed_check(box)

        column = box.column(align=True)
        row = column.row(align=True)
        row.context_pointer_set("history", self)
        row.prop(
            self,
            "expand_history",
            text=self.name,
            icon="RIGHTARROW" if not self.expand_history else "DOWNARROW_HLT",
            emboss=False,
        )

        if self.running_state == "failed":  # 错误图标
            rr = row.row()
            rr.alert = True
            rr.label(text="", icon="ERROR")

        ops = row.operator("wm.context_set_string", icon="COPY_ID", text="", emboss=False)
        ops.data_path = "window_manager.clipboard"
        ops.value = self.task_id
        row.operator("bas.remove_history", icon="PANEL_CLOSE", text="", emboss=False).index = index
        row.operator("bas.restore_history", icon="FILE_PARENT", text="", emboss=False)
        if self.prompt:
            column.label(text=self.prompt)

        elif not self.expand_history:
            column.label(text="No Prompt")
            if oi := self.origin_image:
                row = box.row()
                row.context_pointer_set("image", oi)
                row.template_icon(_image_preview_icon_id(oi), scale=5)

        if self.running_state == "failed" and self.running_message:
            for j in self.running_message.split("\n"):
                rr = column.row(align=True)
                rr.alert = True
                rr.label(text=j)
            # TODO 重试按钮
        if not self.expand_history:
            return

        column = box.column(align=True)
        if generated_images := self.generated_images:
            row = column.row()
            for i in generated_images:
                if not i.image:
                    continue
                w, h = i.image.size
                row.label(text=f"{w}*{h} px(72dpi)", icon_value=get_custom_icon("info_resolution"))
        column.label(text=self.generation_model, icon_value=get_custom_icon("info_vendor"))
        column.label(text=self.generation_time, icon_value=get_custom_icon("info_timestamp"))
        text = bpy.app.translations.pgettext("%s reference images") % len(self.reference_images)
        column.label(text=text, icon_value=get_custom_icon("by_bl_image"))

        column = box.column(align=True)
        icon_size = 1
        if generated_images := self.generated_images:
            for gih in generated_images:
                gi = gih.image
                if not gi:
                    continue
                row = column.row()
                row.context_pointer_set("image", gi)
                row.template_icon(_image_preview_icon_id(gi), scale=icon_size)
                row.operator("bas.view_image", text="View Generated Image")
                if gi.filepath:
                    row.operator("bas.copy_image_to_clipboard_by_path", text="", icon="COPYDOWN").image_path = bpy.path.abspath(gi.filepath)
        if oi := self.origin_image:
            row = column.row()
            row.context_pointer_set("image", oi)
            row.template_icon(_image_preview_icon_id(oi), scale=icon_size)
            row.operator("bas.view_image", text="View Origin Image")

        row = box.row(align=True)
        row.context_pointer_set("history", self)
        row.operator("bas.restore_history", icon="FILE_PARENT")

    @property
    def more_history_information(self) -> str:
        r = bpy.app.translations.pgettext("%s reference images") % len(self.reference_images)
        m = bpy.app.translations.pgettext("%s mask images") % len(self.mask_images)
        prompt = bpy.app.translations.pgettext("Prompt", msgctxt=PROP_TCTX)
        return f"{self.generation_model}\n" + f"{self.generation_time}\n" + f"{r}\n" + f"{m}\n" + f"\n" + f"{prompt}\n" + f"{self.prompt}\n"

    def draw_task(self, context, layout: bpy.types.UILayout):
        column = layout.box().column(align=True)

        # RNA/persisted state may be unset while a history item is restored;
        # keep the translation API's msgid contract (always a string).
        state_str = self.running_state or ""
        time_str = ""

        if state_str in self.ACTIVE_STATES:
            time_str = time_diff_to_str(time_diff=time.time() - self.start_time)
        elif state_str in ("completed", "failed"):
            time_str = time_diff_to_str(time_diff=self.end_time - self.start_time)
        if state_str == "failed":
            column.alert = True
        for text in (
            self.running_operator,
            bpy.app.translations.pgettext(state_str.title()) + "  " + time_str,
            self.running_message,
        ):
            if text.strip():
                column.label(text=text)
        self.draw_debug(column)

    def draw_debug(self, layout):
        if get_pref().debug_native_image_edit:
            column = layout.box().column(align=True)
            column.label(text=self.task_id)
            column.prop(self, "failed_check_state")

            spt = {}
            if bpy.app.version >= (4, 2, 0):
                spt["type"] = "LINE"
            column.separator(**spt)

            column.label(text=f"is_have_failed_check:{self.is_have_failed_check}")
            column.prop(self, "is_refund_points")
            column.prop(self, "running_state")


class DynamicEnumeration:
    @classmethod
    def get_model_registry(cls):
        return ModelRegistry.get_instance()

    def get_models_name_items(self, context):
        try:
            models = self._get_editable_models()
            if not models:
                return _cache_dynamic_enum_items(
                    "native_image_models_empty",
                    [("None", "None", "No image editing models are available")],
                )
            return _cache_dynamic_enum_items(
                "native_image_models",
                [(m.model_name, m.model_name, m.provider) for m in models],
            )
        except Exception as e:
            print(e)
            return [
                ("None", "None", "None"),
            ]

    def _get_editable_models(self):
        models = self.get_model_registry().list_models(category=GenerationType.IMAGE)
        return [model for model in models if model.supports_action("edit")]

    def get_model_name(self):
        try:
            models = self._get_editable_models()
        except Exception as e:
            logger.warning(f"Failed to resolve native image model selection: {e}")
            return 0
        selected_name = get_bl_property(self, "account_model_identifier", "")
        for index, model in enumerate(models):
            if model.model_name == selected_name:
                return index

        if selected_name:
            for index, model in enumerate(models):
                if model.is_service_default:
                    return index
            return 0

        legacy_index = get_bl_property(self, "account_model_name", -1)
        if isinstance(legacy_index, int) and 0 <= legacy_index < len(models):
            return legacy_index
        for index, model in enumerate(models):
            if model.is_service_default:
                return index
        return 0

    def set_model_name(self, value):
        key = "account_model_name"
        set_bl_property(self, key, value)
        try:
            models = self._get_editable_models()
        except Exception as e:
            logger.warning(f"Failed to persist native image model selection: {e}")
            return
        if 0 <= value < len(models):
            set_bl_property(self, "account_model_identifier", models[value].model_name)

    model_name: bpy.props.EnumProperty(items=get_models_name_items, name="Model", get=get_model_name, set=set_model_name, translation_context=PROP_TCTX)

    def _get_parameter_items(self, parameter_name: str) -> list[tuple[str, str, str]]:
        if self.model_name in ("", "None"):
            return _cache_dynamic_enum_items(
                f"native_image_{parameter_name}_empty",
                [("None", "None", "None")],
            )
        try:
            model = self.get_model_registry().get_model(self.model_name)
            parameter = model.get_parameter(parameter_name) if model else None
            options = parameter.get("options") if parameter else None
            if options:
                return _cache_dynamic_enum_items(
                    f"native_image_{parameter_name}",
                    [(str(option), str(option), str(option)) for option in options],
                )
        except Exception as e:
            logger.warning(f"Failed to resolve native image parameter '{parameter_name}': {e}")
        return [("None", "None", "None")]

    def _get_parameter_index(self, parameter_name: str) -> int:
        items = self._get_parameter_items(parameter_name)
        key = f"{self.model_name}_{parameter_name}"
        selected_value = get_bl_property(self, f"{key}_identifier", "")
        for index, item in enumerate(items):
            if item[0] == selected_value:
                return index
        if selected_value:
            return self._get_parameter_default_index(parameter_name, items)
        index = get_bl_property(self, key, -1)
        if isinstance(index, int) and 0 <= index < len(items):
            return index

        return self._get_parameter_default_index(parameter_name, items)

    def _get_parameter_default_index(self, parameter_name: str, items) -> int:
        try:
            model = self.get_model_registry().get_model(self.model_name)
            parameter = model.get_parameter(parameter_name) if model else None
            default = str(parameter.get("default")) if parameter and parameter.get("default") is not None else None
            if default is not None:
                return next(i for i, item in enumerate(items) if item[0] == default)
        except (AttributeError, StopIteration):
            pass
        return 0

    def get_resolution_items(self, context) -> list[(str, str, str),]:
        return self._get_parameter_items("resolution")

    def get_resolution(self):
        key = f"{self.model_name}_resolution"

        return self._get_parameter_index("resolution")

    def set_resolution(self, value):
        key = f"{self.model_name}_resolution"
        set_bl_property(self, key, value)
        items = self._get_parameter_items("resolution")
        if 0 <= value < len(items):
            set_bl_property(self, f"{key}_identifier", items[value][0])

    resolution: bpy.props.EnumProperty(
        name="Output Resolution",
        items=get_resolution_items,
        get=get_resolution,
        set=set_resolution,
        translation_context=PROP_TCTX,
    )

    def get_aspect_ratio_items(self, context) -> list[(str, str, str),]:
        """
        [
            ("AUTO", "Auto", "Auto"),
            ("1:1", "1:1", "1:1"),
            ("2:3", "2:3", "2:3"),
            ("3:2", "3:2", "3:2"),
            ("3:4", "3:4", "3:4"),
            ("4:3", "4:3", "4:3"),
            ("4:5", "4:5", "4:5"),
            ("5:4", "5:4", "5:4"),
            ("9:16", "9:16", "9:16"),
            ("16:9", "16:9", "16:9"),
            ("21:9", "21:9", "21:9"),
        ]
        """
        return self._get_parameter_items("aspect_ratio")

    def get_aspect_ratio(self):
        key = f"{self.model_name}_aspect_ratio"

        return self._get_parameter_index("aspect_ratio")

    def set_aspect_ratio(self, value):
        key = f"{self.model_name}_aspect_ratio"
        logger.debug(f"set_aspect_ratio {key} {value}")
        set_bl_property(self, key, value)
        items = self._get_parameter_items("aspect_ratio")
        if 0 <= value < len(items):
            set_bl_property(self, f"{key}_identifier", items[value][0])

    aspect_ratio: bpy.props.EnumProperty(
        name="Aspect Ratio",
        items=get_aspect_ratio_items,
        get=get_aspect_ratio,
        set=set_aspect_ratio,
        **translation_context,
    )


class SceneFailedCheck:
    CHECK_INTERVAL = 5.0

    def check_all_failed(self, immediately=False):
        """在场景属性下使用
        找所有的失败问题
        immediately 立刻刷新,如果是请求的时候发生的错误就立即检查一次
        """
        account = Account.get_instance()

        new_check_task_ids = []  # 首次进入检查，需要加入 poller 的 id
        checking_task_ids = {}  # 需要检查有没有检查结果的id

        for history in self.edit_history:
            if not history.is_have_failed_check:
                continue
            if not history.task_id:
                history.failed_check_message = "Inspection stage error, points not deducted"
                history.failed_check_state = "COMPLETED"
                continue
            if history.failed_check_state == "NOT_CHECKED":
                history.failed_check_state = "CHECKING"  # 将此项设置为检查中
                new_check_task_ids.append(history.task_id)
            checking_task_ids[history.task_id] = history

        if new_check_task_ids:
            account.add_task_ids_to_fetch_status_threaded(new_check_task_ids)
            if immediately:
                account.add_task_ids_to_fetch_status_now(new_check_task_ids)

        check_result = account.fetch_task_history(checking_task_ids.keys())  # 查找检查结果
        for task_id, thd in check_result.items():
            match_history = checking_task_ids.get(task_id, None)
            if thd and match_history:
                if thd.state == TaskStatus.UNKNOWN:
                    match_history.failed_check_message = "Checking task status..."
                elif thd.state == TaskStatus.FAILED:  # 生成失败的情况
                    match_history.running_state = "failed"
                    match_history.stop_running()
                    if thd.not_found_attempts:
                        match_history.failed_check_message = "Inspection stage error, points not deducted"
                    else:
                        match_history.is_refund_points = True
                        match_history.failed_check_message = "Generation failed, points not deducted\nPlease check your prompt words&reference pictures"
                    match_history.failed_check_state = "COMPLETED"
                    match_history.running_message = thd.error_message or "Generation failed"
                    logger.info(f"生成失败 task_id:{task_id} {thd.error_message}")
                elif thd.state == TaskStatus.SUCCESS:  # 生成成功的情况
                    # 将成功的图片加载到Blender中
                    try:
                        from ..ops.ai_edit_image import _replace_visible_source_images

                        loaded_count = 0
                        for mime_type, file_path in thd.outputs:
                            if mime_type.startswith("image/"):
                                image = bpy.data.images.load(file_path, check_existing=False)

                                match_history.add_generated_image(image)  # 添加生成的图片到历史
                                match_history.failed_check_message = "Retrieve image again completed"

                                if image.preview:
                                    image.preview.reload()
                                else:
                                    image.preview_ensure()

                                origin_image = match_history.origin_image
                                image.blender_ai_studio_property.origin_image = origin_image
                                if origin_image:
                                    origin_image.blender_ai_studio_property.add_generated_image(image)  # 处理多张图片

                                _replace_visible_source_images(self.id_data, origin_image, image)
                                loaded_count += 1

                                logger.info(f"Retrieve the image again task_id:{task_id} {image}")
                        if loaded_count == 0:
                            raise ValueError("No image result")
                    except Exception as e:
                        logger.error(f"Failed to load image: task_id:{task_id}  {e}")
                        match_history.running_message = str(e)
                        match_history.running_state = "failed"
                        match_history.failed_check_message = "Failed to load generated image"
                        match_history.stop_running()
                        match_history.failed_check_state = "COMPLETED"
                    else:
                        match_history.running_message = ""
                        match_history.running_state = "completed"
                        match_history.stop_running()
                        match_history.failed_check_state = "COMPLETED"

                elif thd.state in (TaskStatus.PENDING, TaskStatus.RUNNING):  # 这个图片正在生成中,这样的情况一般是在生成图片的时候强制关闭了Blender
                    match_history.failed_check_message = "Generating..."
                    match_history.running_message = "Generating..."
                    match_history.running_progress = max(
                        match_history.running_progress,
                        float(getattr(thd, "progress", 0.0) or 0.0),
                    )
                elif thd.state not in (TaskStatus.NONE, TaskStatus.ERROR):
                    logger.error(f"其他情况 task_id:{task_id} {thd.state}")
        return self.CHECK_INTERVAL


class SceneProperty(bpy.types.PropertyGroup, GeneralProperty, DynamicEnumeration, SceneFailedCheck):
    """
    生成的属性
    """

    expand_ui: bpy.props.BoolProperty(name="Expand UI Images", default=True, description='Expand images when displaying references', translation_context=PROP_TCTX)
    edit_history: bpy.props.CollectionProperty(translation_context=PROP_TCTX, type=EditHistory, name='Edit History')
    generate_history: bpy.props.StringProperty(translation_context=PROP_TCTX, default="[]", name='3D View Generation History')
    batch_count: bpy.props.IntProperty(name="Batch Count", default=1, min=1, max=16, translation_context=PROP_TCTX)
    orientation_reference_object: bpy.props.PointerProperty(
        type=bpy.types.Object,
        name="Orientation Reference Object",
        description="Reference object for computing camera relative azimuth and elevation. Its position is origin, its forward direction is positive.",
        translation_context=PROP_TCTX,
    )

    @property
    def all_references_images(self) -> list[bpy.types.Image]:
        return [i.image for i in self.reference_images if i.image]

    @property
    def active_mask(self) -> bpy.types.Image | None:
        """
        获取当前使用的蒙版图片
        """
        index = self.mask_index
        if 0 <= index <= len(self.mask_images) - 1:
            return self.mask_images[index].image
        return None

    @property
    def running_task_list(self) -> list[EditHistory]:
        """反回运行中的任务列表
        只要是在运行中就反回这个"""
        return [h for h in self.edit_history if h.is_running]

    def get_reference_image_limit(self) -> int:
        """Return the selected model's total image-input budget."""
        if self.model_name in ("", "None"):
            return 0
        try:
            model = self.get_model_registry().get_model(self.model_name)
            parameter = model.get_parameter("reference_images") if model else None
            limit = parameter.get("limit") if parameter else None
            if isinstance(limit, (int, float)) and not isinstance(limit, bool):
                return max(0, int(limit))
        except Exception as e:
            logger.warning(f"Failed to resolve native image reference limit: {e}")
        return 0

    def _get_active_edit_mask(self, context):
        if context is None:
            return None
        from ..ops.mask_image import get_active_mask

        return get_active_mask(context, get_edit_main_image(context))

    def get_additional_reference_image_limit(self, context=None) -> int:
        """Return slots left for optional references after origin/mask inputs."""
        reserved = 1 + int(self._get_active_edit_mask(context) is not None)
        return max(0, self.get_reference_image_limit() - reserved)

    def draw_reference_images(self, context, layout: bpy.types.UILayout):
        """绘制参考图片"""
        box = layout.box()

        # 参考图头
        row = box.row()
        row.alignment = "EXPAND"
        rr = row.row()
        rr.alignment = "LEFT"
        text = bpy.app.translations.pgettext_iface("Reference Images")
        rl = len(self.reference_images)
        reference_limit = self.get_additional_reference_image_limit(context)
        alert = rl > reference_limit
        count = f" ({rl})" if rl else ""
        rr.alert = alert
        rr.prop(
            self,
            "expand_ui",
            text=f"{text}{count}",
            icon="RIGHTARROW" if not self.expand_ui else "DOWNARROW_HLT",
            emboss=False,
        )
        if alert:
            rr.label(text="", icon="ERROR")
        rr = row.row(align=True)
        rr.alignment = "RIGHT"
        rr.operator("bas.clipboard_paste_reference_image", text="", emboss=False, icon="PASTEDOWN")
        rr.operator(
            "bas.select_reference_image_by_image",
            text="",
            emboss=False,
            icon_value=get_custom_icon("by_bl_image"),
        )
        rr.operator(
            "bas.select_reference_image_by_file",
            text="",
            emboss=False,
            icon_value=get_custom_icon("info_resolution"),
        )
        if not self.expand_ui:
            return

        column = box.column()
        is_small_width = context.region.width < 200  # 是太小的宽度
        if alert:
            col = column.column()
            col.alert = True
            col.label(
                text=_T("Too many reference images: {count}, must be at most {limit}.").format(
                    count=rl,
                    limit=reference_limit,
                )
            )
        for i, item in enumerate(self.reference_images):
            if item.image:
                if is_small_width:
                    ly = column.column(align=True)
                else:
                    ly = column.row(align=True)
                ly.box().template_icon(_image_preview_icon_id(item.image), scale=5)

                if is_small_width:
                    lay = ly.row(align=True)
                else:
                    lay = ly.column(align=True)
                lay.operator(
                    "bas.remove_reference_image",
                    text="",
                    icon="X",
                ).index = i
                lay.operator(
                    "bas.replace_reference_image",
                    text="",
                    icon="RESTRICT_SELECT_OFF",
                ).index = i
        if rl == 0:
            box.label(text="Click top right ops to reference")

    def get_points_consumption(self, context) -> int | None:
        """获取消耗的价格"""
        if self.model_name in ("", "None"):
            return None
        try:
            pricing = PricingService.get_instance()
            resolution = "1K" if self.resolution == "None" else self.resolution
            model_config = ModelRegistry.get_instance().get_model(self.model_name)
            active_mask = self._get_active_edit_mask(context)
        except Exception as e:
            logger.warning(f"Native image edit pricing unavailable: {e}")
            return None
        ctx = PricingContext(
            model_name=self.model_name,
            resolution=resolution,
            batch_count=getattr(self, "batch_count", 1),
            category=model_config.category,
            action="edit",
            params={
                "resolution": resolution,
                "main_image": True,
                "reference_images": [
                    *([True] if active_mask is not None else []),
                    *[True for item in self.reference_images if item.image],
                ],
                "__action": "edit",
            },
        ).to_dict()
        price = pricing.resolve_model_price(self.model_name, ctx, model_config)
        return price

    def clear_task_running_state(self):
        """
        清理任务的运行状态
        只会在启动插件或加载文件时进行
        会出现这种情况一般是生成结果还没反回时Blender就被关闭了
        """
        for h in self.edit_history:
            if h.running_state not in ("completed", "failed", "cancelled"):
                h.running_state = "failed"
            if h.failed_check_state not in (
                "NOT_CHECKED",
                # "FAILED",
                "COMPLETED",
            ):
                h.failed_check_state = "NOT_CHECKED"


class ObjectProperty(bpy.types.PropertyGroup):
    canvas_type: bpy.props.EnumProperty(
        name="Canvas Type",
        items=[
            ("NONE", "None", ""),
            ("IMAGE", "Image Plane", ""),
            ("VIDEO", "Video Plane", ""),
            ("WHITEBOARD", "Whiteboard", ""),
        ],
        default="NONE",
        translation_context=PROP_TCTX,
    )
    image_plane_rotation: bpy.props.FloatProperty(
        name="Image Plane Rotation",
        default=0.0,
        subtype="ANGLE",
        translation_context=PROP_TCTX,
    )
    image_plane_z_offset: bpy.props.FloatProperty(
        name="Image Plane Z Offset",
        default=0.0,
        subtype="DISTANCE",
        translation_context=PROP_TCTX,
    )
    image_plane_use_raycast_rotation: bpy.props.BoolProperty(
        name="Use Raycast Rotation for Image Planes",
        default=False,
        translation_context=PROP_TCTX,
    )


class_list = [
    ImageItem,
    EditHistory,
    SceneProperty,
    MaskImageProperty,
    ObjectProperty,
    BasTransformProSceneProps,
]
register_class, unregister_class = bpy.utils.register_classes_factory(class_list)


def clear_run():
    bpy.context.scene.blender_ai_studio_property.clear_task_running_state()


@persistent
def load_post(a, b):
    clear_run()


def register():
    register_class()
    bpy.types.Scene.blender_ai_studio_property = bpy.props.PointerProperty(type=SceneProperty)
    bpy.types.Scene.bas_transform_pro_tool = bpy.props.PointerProperty(type=BasTransformProSceneProps)
    bpy.types.Image.blender_ai_studio_property = bpy.props.PointerProperty(type=MaskImageProperty)
    bpy.types.Object.blender_ai_studio_property = bpy.props.PointerProperty(type=ObjectProperty)
    bpy.types.Text.blender_ai_studio_prompt_hash = bpy.props.StringProperty()
    bpy.types.Text.blender_ai_studio_prompt_scene = bpy.props.PointerProperty(type=bpy.types.Scene)
    bpy.app.timers.register(clear_run, first_interval=0.1, persistent=True)
    bpy.app.handlers.load_post.append(load_post)


def unregister():
    if bpy.app.timers.is_registered(clear_run):
        bpy.app.timers.unregister(clear_run)
    del bpy.types.Scene.bas_transform_pro_tool
    del bpy.types.Scene.blender_ai_studio_property
    del bpy.types.Image.blender_ai_studio_property
    del bpy.types.Text.blender_ai_studio_prompt_hash
    del bpy.types.Text.blender_ai_studio_prompt_scene
    del bpy.types.Object.blender_ai_studio_property
    unregister_class()
    bpy.app.handlers.load_post.remove(load_post)
