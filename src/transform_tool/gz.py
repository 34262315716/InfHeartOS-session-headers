import bpy
from dataclasses import dataclass
from mathutils import Color

from ..property.transform_tool_props import bas_transform_pro_props


@dataclass
class GizmoInfo:
    alpha: float = 0.9
    color: Color = (0.48, 0.4, 1)
    alpha_highlight: float = 1
    color_highlight: Color = (1.0, 1.0, 1.0)

    use_draw_modal: bool = True
    use_event_handle_all: bool = False
    scale_basis: float = 1
    use_tooltip: bool = True

    def set_up(self, gzg, typ):
        self.gz = gzg.gizmos.new(typ)
        for key in self.__annotations__.keys():
            self.gz.__setattr__(key, self.__getattribute__(key))

        tp = bas_transform_pro_props()
        self.gz.use_event_handle_all = bool(
            getattr(tp, "bas_tf_use_event_handle_all", False) if tp else False
        )

        return self.gz
