from pathlib import Path

import bpy

from ..i18n import OPS_TCTX
from ..utils.alpha_mesh import alpha_mesh
from ..utils.image_plane import import_image_as_plane


class Test(bpy.types.Operator):
    """Test"""
    bl_idname = "bas.test"
    bl_label = "Test"
    bl_translation_context = OPS_TCTX

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.png", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from ..utils import get_temp_folder, split_png_loose_parts

        image_path = Path(bpy.path.abspath(self.filepath))
        if not image_path.is_file():
            self.report({"ERROR"}, "Image path not found")
            return {"CANCELLED"}

        output_dir = get_temp_folder(prefix="bas_test_png_split", suffix="_png_parts")
        l = split_png_loose_parts(str(image_path), output_dir)
        print(self.bl_idname, l)
        if l:
            for p in l:
                obj = import_image_as_plane(context, p)
                print(obj)
                _, _ = alpha_mesh(obj, p)
        return {"FINISHED"}
