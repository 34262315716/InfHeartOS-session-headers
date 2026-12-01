import bpy

from .sequencer import (
    SequencerSplit,
    SequencerTrim,
    SequencerMatchFrameRange,
    SequencerMirror,
)

from .account import ExchangeGenesisCp, LoginAccountAuth, LogoutAccountAuth, RefreshAccountCredits
from .agent_computer_use import classes as agent_computer_use_classes
from .agent_provider_settings import classes as agent_provider_settings_classes
from .agent_provider_settings import cancel_connection_tests
from .network_proxy import classes as network_proxy_classes
from .builtin_mcp import CopyBuiltinMCPConfig, RestartBuiltinMCPServer
from .apply_image_to_world import ApplyImageToWorldEnvironment
from .apply_image_document import BAS_OT_apply_image_document
from .ai_edit_image import (
    ApplyAiEditImage,
    SmartFixImage,
    ReRenderImage,
)
from .alpha_png_split import AlphaMeshFromObject, SplitByPNGLooseParts, AlphaMeshSplitByPNGLooseParts
from .color_calibration import ColorCalibration
from .copy_image_to_clipboard_by_path import CopyImageToClipboardByPath
from .copy_material_image_to_clipboard import CopyMaterialImageToClipboard
from .copy_media_file_to_clipboard import CopyMediaFileToClipboard
from .canvas_image_tools import BAS_OT_canvas_remove_background, BAS_OT_canvas_apply_to_world_environment
from .image_edit_mode import BAS_OT_image_edit_mode
from .canvas_from_clipboard import BAS_OT_canvas_from_clipboard
from .canvas_to_reference import BAS_OT_canvas_to_reference_images
from .canvas_merge import BAS_OT_merge_canvases
from .fill_material_image_solid import FillMaterialImageSolid
from .generate_model_from_object import GenerateModelFromObject
from .draw_image_flip import BAS_OT_draw_image_flip
from .draw_image_layer_y import BAS_OT_draw_image_layer_y_move
from .drag_image import DragImage, ImportAndDragImage
from .drag_model import ImportAndDragModel
from .drag_splat import ImportAndDragSplat
from .point_cloud_shading import classes as point_cloud_shading_classes
from .drag_video import ImportAndDragVideo
from .asset_drop import BAS_OT_drop_asset
from ..studio.gui.scene_drop_jobs import cancel_scene_drops
from .space_transfer import classes as space_transfer_classes
from .local_reference_focus import classes as local_reference_focus_classes
from .model_refinement import classes as model_refinement_classes
from .material_retexture import BAS_OT_apply_retexture_material
from .card_action import classes as card_action_classes
from .agent_scene_action import classes as agent_scene_action_classes
from .agent_data_action import classes as agent_data_action_classes
from ..studio import refinement as _refinement_runtime
from .external_asset_drop import classes as external_asset_drop_classes
from .quit_guard import classes as quit_guard_classes
from . import external_drop_priority
from .entry_edit_image import EntryEditImage
from .error_report import UploadErrorReport, PreviewErrorReport, ConfirmUploadErrorReport, ExportErrorReport, reports as _error_report_runtime
from .edit_object_image import EditObjectImage
from .export_material_image import ExportMaterialImage
from .history import (
    ViewImage,
    RestoreHistory,
    OpenImageInNewWindow,
    RemoveHistory,
    ClearHistory,
)
from .mask_image import DrawImageMask, ApplyImageMask, SelectMask, RemoveMask, EditImageMask
from .privacy_tips import PrivacyTips
from .prompt_edit import (
    PromptEdit,
    PromptSave,
)
from .references_image import (
    RemoveReferenceImage,
    ReplaceReferenceImage,
    SelectReferenceImageByFile,
    SelectReferenceImageByImage,
    ClipboardPasteReferenceImage,
)
from .replace_image import ReplaceImage
from .replace_model import ReplaceModel
from .replace_video import ReplaceVideo
from .test import Test
from .test_online_update import BAS_OT_test_online_update
from .toast_debug import BAS_OT_toast_debug
from .language_debug import BAS_OT_debug_set_language
from .fake_history import BAS_OT_add_fake_history
from .video_editor import (
    BAS_OT_open_video_editor,
    BAS_OT_send_video_canvas_to_track,
    BAS_OT_send_video_frame,
    BAS_OT_edit_history_in_video_editor,
    BAS_OT_add_history_video_to_track,
)
from .whiteboard import BAS_OT_add_whiteboard
from .window_data import ClearWindowData
class_list = [
    SequencerSplit,
    SequencerTrim,
    SequencerMatchFrameRange,
    SequencerMirror,

    ApplyAiEditImage,
    ApplyImageToWorldEnvironment,
    BAS_OT_apply_image_document,
    SmartFixImage,
    ReRenderImage,

    RemoveReferenceImage,
    SelectReferenceImageByFile,
    SelectReferenceImageByImage,
    ReplaceReferenceImage,
    ClipboardPasteReferenceImage,

    SelectMask,
    DrawImageMask,
    EditImageMask,
    ApplyImageMask,
    RemoveMask,

    AlphaMeshFromObject,
    SplitByPNGLooseParts,
    AlphaMeshSplitByPNGLooseParts,

    PromptEdit,
    PromptSave,

    ViewImage,
    RestoreHistory,
    OpenImageInNewWindow,
    RemoveHistory,
    ClearHistory,

    LoginAccountAuth,
    LogoutAccountAuth,
    RefreshAccountCredits,
    ExchangeGenesisCp,
    *agent_computer_use_classes,
    *agent_provider_settings_classes,
    *network_proxy_classes,
    CopyBuiltinMCPConfig,
    RestartBuiltinMCPServer,

    PrivacyTips,


    EntryEditImage,

    UploadErrorReport,
    ClearWindowData,
    PreviewErrorReport,
    ConfirmUploadErrorReport,
    ExportErrorReport,

    ColorCalibration,

    BAS_OT_draw_image_flip,
    BAS_OT_draw_image_layer_y_move,

    DragImage,
    ImportAndDragImage,
    ImportAndDragModel,
    ImportAndDragSplat,
    *point_cloud_shading_classes,
    ImportAndDragVideo,
    BAS_OT_drop_asset,
    *space_transfer_classes,
    *local_reference_focus_classes,
    *model_refinement_classes,
    BAS_OT_apply_retexture_material,
    *card_action_classes,
    *agent_scene_action_classes,
    *agent_data_action_classes,
    *external_asset_drop_classes,
    *quit_guard_classes,

    Test,
    BAS_OT_test_online_update,
    BAS_OT_toast_debug,
    BAS_OT_debug_set_language,
    BAS_OT_add_fake_history,

    ReplaceImage,
    ReplaceModel,
    ReplaceVideo,

    CopyImageToClipboardByPath,
    CopyMaterialImageToClipboard,
    CopyMediaFileToClipboard,
    BAS_OT_canvas_remove_background,
    BAS_OT_canvas_apply_to_world_environment,
    BAS_OT_image_edit_mode,
    BAS_OT_canvas_from_clipboard,
    BAS_OT_canvas_to_reference_images,
    BAS_OT_merge_canvases,
    EditObjectImage,
    ExportMaterialImage,
    FillMaterialImageSolid,
    GenerateModelFromObject,

    BAS_OT_add_whiteboard,

    BAS_OT_open_video_editor,
    BAS_OT_send_video_canvas_to_track,
    BAS_OT_send_video_frame,
    BAS_OT_edit_history_in_video_editor,
    BAS_OT_add_history_video_to_track,
]

register_class, unregister_class = bpy.utils.register_classes_factory(class_list)


def register() -> None:
    _refinement_runtime.register()
    register_class()
    _error_report_runtime.register()
    external_drop_priority.register()
    PromptSave.register_ui()


def unregister() -> None:
    cancel_connection_tests()
    cancel_scene_drops()
    external_drop_priority.unregister()
    _error_report_runtime.unregister()
    unregister_class()
    _refinement_runtime.unregister()
    PromptSave.unregister_ui()
