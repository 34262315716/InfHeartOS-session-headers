import bpy

from ..utils.color_calibration import color_calibration


class ColorCalibration(bpy.types.Operator):
    bl_idname = "bas.color_calibration"
    bl_label = "Color Calibration"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        color_calibration(context.scene)
        return {'FINISHED'}
