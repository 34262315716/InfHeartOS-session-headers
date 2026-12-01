import bpy

from ..i18n import OPS_TCTX
from ..utils.clipboard import write_clipboard_files


class CopyMediaFileToClipboard(bpy.types.Operator):
    """将文件(图片/视频/音频等)以"文件剪切板"的方式复制到系统剪贴板, 可直接粘贴到聊天软件/文件管理器。"""

    bl_idname = "bas.copy_media_file_to_clipboard"
    bl_label = "Copy File To Clipboard"
    bl_description = "Copy the file to the system clipboard, then paste it into chat apps or file managers"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    file_path: bpy.props.StringProperty(subtype="FILE_PATH")

    def execute(self, context):
        path = bpy.path.abspath(self.file_path) if self.file_path else ""
        ok, error = write_clipboard_files([path]) if path else (False, "No file path")
        if not ok:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Copy to clipboard failed") + f" {error}")
            return {"CANCELLED"}
        self.report({"INFO"}, bpy.app.translations.pgettext("File copied to clipboard"))
        return {"FINISHED"}
