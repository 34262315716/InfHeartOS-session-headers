from dataclasses import dataclass

from mathutils import Color

from ...utils import get_pref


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

    def set_up(self, gzg, gizmo_type):
        # Do not name the parameter `type` — it shadows builtin `type`.
        self.gz = gzg.gizmos.new(gizmo_type)
        for key in type(self).__annotations__:
            self.gz.__setattr__(key, getattr(self, key))

        pref = get_pref()
        self.gz.use_event_handle_all = getattr(
            pref, "bas_place_tool_use_event_handle_all", False
        )

        return self.gz
