import bpy

from ..utils import (
    get_text_generic_keymap,
    get_text_window,
)
from ..i18n import _T


def get_text_data(context) -> bpy.types.Text:
    """
    获取脚本数据块

    :param context:
    :return:
    """
    prompt = context.scene.blender_ai_studio_property.prompt

    # Never overwrite an unrelated user Text datablock named "Prompt".
    text = bpy.data.texts.new("InfHeartOS Prompt")
    text.write(prompt)
    text.blender_ai_studio_prompt_hash = str(hash(prompt))
    text.blender_ai_studio_prompt_scene = context.scene
    return text


class PromptEdit(bpy.types.Operator):
    bl_idname = "bas.prompt_edit"
    bl_label = "Prompt Edit"

    @staticmethod
    def add_save_key(context):
        keymap = get_text_generic_keymap(context)
        if keymap is not None and keymap.keymap_items.find_from_operator(PromptSave.bl_idname) is None:
            keymap.keymap_items.new(PromptSave.bl_idname, type="S", value="PRESS", ctrl=True)

    def execute(self, context):
        get_text_window(context, get_text_data(context))
        self.add_save_key(context)
        return {"FINISHED"}


def draw_save_script_button(self, context):
    layout = self.layout

    if PromptSave.poll(context):
        row = layout.row()
        row.alert = True
        text = _T("Save Parameters (Ctrl+S)")
        row.operator(PromptSave.bl_idname, text=text)


class PromptSave(bpy.types.Operator):
    bl_label = "Save script"
    bl_idname = "bas.prompt_save"

    @classmethod
    def poll(cls, context):
        text = getattr(getattr(context, "space_data", None), "text", None)
        return bool(text and text.blender_ai_studio_prompt_scene is not None)

    @staticmethod
    def register_ui():
        bpy.types.TEXT_HT_header.append(draw_save_script_button)

    @staticmethod
    def unregister_ui():
        bpy.types.TEXT_HT_header.remove(draw_save_script_button)

    def remove_save_key(self, context):
        keymap = get_text_generic_keymap(context)
        if keymap is not None:
            while True:
                ops = keymap.keymap_items.find_from_operator(self.bl_idname)
                if ops is None:
                    break
                keymap.keymap_items.remove(ops)

    def execute(self, context):
        text = context.space_data.text
        scene = text.blender_ai_studio_prompt_scene
        if scene is None:
            return {"CANCELLED"}
        scene.blender_ai_studio_property.prompt = text.as_string()
        bpy.data.texts.remove(text)
        if not any(item.blender_ai_studio_prompt_scene for item in bpy.data.texts):
            self.remove_save_key(context)
        bpy.ops.wm.window_close()
        return {"FINISHED"}
