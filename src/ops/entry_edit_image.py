import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from ..ui import AIStudioImagePanel
from ..utils.area import find_image_editor_areas, check_region_is_ai
from ..utils.ime_event import is_ime_event


class EntryEditImage(bpy.types.Operator):
    bl_idname = "bas.entry_edit_image"
    bl_label = "Entry Edit Image"
    bl_translation_context = OPS_TCTX
    count = 0

    @classmethod
    def poll(cls, context):
        space_data = context.space_data
        return getattr(space_data, "image", None) is not None

    def invoke(self, context, event):
        area = context.area

        self.count = 0
        if space_date := context.space_data:
            if space_date.show_region_ui:
                if area:  # 如果界面是打开的则关闭
                    for region in area.regions:
                        if check_region_is_ai(region):
                            space_date.show_region_ui = False
                            return {"FINISHED"}
                return self.execute(context)
            else:
                space_date.show_region_ui = True

        context.window_manager.modal_handler_add(self)
        self._timer = context.window_manager.event_timer_add(1 / 30, window=context.window)
        return {"RUNNING_MODAL", "PASS_THROUGH"}

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        # print(self.bl_idname, "modal", event.type, event.value)
        for area in find_image_editor_areas():
            area.tag_redraw()
        if event.type == "TIMER":
            self.count += 1
            result = self.execute(context)
            if result == {"FINISHED"} or self.count >= 20:
                self.exit(context)
                return result if result == {"FINISHED"} else {"CANCELLED"}
        return {"PASS_THROUGH"}

    def execute(self, context):
        if space_date := context.space_data:
            if not space_date.show_region_ui:
                space_date.show_region_ui = True
        if area := context.area:
            area.tag_redraw()
        if context.area is None:
            return {"CANCELLED"}
        for region in context.area.regions:
            if region.type == "UI":
                try:
                    region.active_panel_category = AIStudioImagePanel.bl_category
                    if region.active_panel_category == AIStudioImagePanel.bl_category:
                        return {"FINISHED"}
                except (AttributeError, TypeError, RuntimeError):
                    pass  # The UI region may need another draw before activation.
        return {"CANCELLED"}

    def exit(self, context):
        if getattr(self, "_timer", None) is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None

    def cancel(self, context):
        self.exit(context)
