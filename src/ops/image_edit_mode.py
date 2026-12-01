"""Enter the image document from the selected object's material texture."""

import json

import bpy

from ..i18n import OPS_TCTX
from ..logger import logger
from ..utils import get_temp_folder, save_image_to_temp_folder
from ..utils.canvas_type import (
    CANVAS_TYPE_IMAGE,
    CANVAS_TYPE_VIDEO,
    CANVAS_TYPE_WHITEBOARD,
    get_canvas_type,
)
from .copy_material_image_to_clipboard import (
    _resolve_image_path,
)


_NODE_ID_PROP = "bas_image_editor_node_uuid"
_MATERIAL_ID_PROP = "bas_local_reference_material_uuid"
_IMAGE_ID_PROP = "bas_local_reference_image_uuid"


_ImageBinding = tuple[int, bpy.types.Material, bpy.types.Node, bpy.types.Image]


def _material_image_bindings(obj: bpy.types.Object) -> list[_ImageBinding]:
    bindings = []
    for index, slot in enumerate(obj.material_slots):
        material = slot.material
        if not material or not material.use_nodes or not material.node_tree:
            continue
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                bindings.append((index, material, node, node.image))
    return bindings


def _selected_material_image_binding(obj: bpy.types.Object) -> _ImageBinding | None:
    bindings = _material_image_bindings(obj)
    if len(bindings) <= 1:
        return bindings[0] if bindings else None
    active_index = obj.active_material_index
    for binding in bindings:
        index, material, node, _image = binding
        if (index == active_index and material.node_tree.nodes.active == node
                and node.select):
            return binding
    raise ValueError(
        "Select an Image Texture node in the active material before editing this object"
    )


def _target_identity(obj: bpy.types.Object, binding: _ImageBinding) -> tuple[str, str]:
    from ..studio.spaces.identity import IDENTITIES, OBJECT_ID_PROP, identity

    index, material, node, image = binding
    if (index >= len(obj.material_slots) or obj.material_slots[index].material != material
            or material.node_tree is None
            or not any(item == node for item in material.node_tree.nodes)
            or node.image != image):
        raise ValueError("The selected image is no longer assigned to this object")
    IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
    IDENTITIES.ensure(bpy.data.materials, _MATERIAL_ID_PROP)
    IDENTITIES.ensure(bpy.data.images, _IMAGE_ID_PROP)
    IDENTITIES.ensure(material.node_tree.nodes, _NODE_ID_PROP)
    owner_id = identity(obj, OBJECT_ID_PROP)
    material_id = identity(material, _MATERIAL_ID_PROP)
    node_id = identity(node, _NODE_ID_PROP)
    image_id = identity(image, _IMAGE_ID_PROP)
    if not all((owner_id, material_id, node_id, image_id)):
        raise ValueError("The selected material image cannot store a stable identity")
    slot_id = json.dumps({
        "slot": index,
        "material_id": material_id,
        "node_id": node_id,
        "image_id": image_id,
    }, sort_keys=True, separators=(",", ":"))
    return owner_id, slot_id


class BAS_OT_image_edit_mode(bpy.types.Operator):
    """Open the image document for the selected object's material image."""

    bl_idname = "bas.image_edit_mode"
    bl_label = "Edit Image"
    bl_description = "Edit this material image in a document with an explicit object target"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    start_matting: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return (obj is not None and get_canvas_type(obj) != CANVAS_TYPE_VIDEO
                and bool(_material_image_bindings(obj)))

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = context.active_object
        if obj is None or get_canvas_type(obj) == CANVAS_TYPE_VIDEO:
            return {"CANCELLED"}
        try:
            binding = _selected_material_image_binding(obj)
        except ValueError as error:
            self.report({"WARNING"}, bpy.app.translations.pgettext(str(error), OPS_TCTX))
            return {"CANCELLED"}
        if binding is None:
            return {"CANCELLED"}
        image = binding[3]
        if image.is_dirty:
            temp_dir = get_temp_folder(prefix="bas_image_edit", suffix="_source")
            path = save_image_to_temp_folder(image, temp_dir)
        else:
            path = _resolve_image_path(image)
        if not path:
            self.report(
                {"WARNING"},
                bpy.app.translations.pgettext(
                    "Unable to resolve the material image to a file",
                    OPS_TCTX,
                ),
            )
            return {"CANCELLED"}
        try:
            owner_id, slot_id = _target_identity(obj, binding)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}

        # ops registration precedes panels.app, which imports edit submission.
        # Resolve this edge at invocation to avoid that registration cycle.
        from ..studio.panels.app import AIStudio

        app = AIStudio.get_instance(context)
        if app is None or app.is_closed():
            result = bpy.ops.bas.open_ai_studio("INVOKE_DEFAULT")
            if "CANCELLED" in result:
                return {"CANCELLED"}
            app = AIStudio.get_instance(context)
            if app is None or app.is_closed():
                self.report(
                    {"WARNING"},
                    bpy.app.translations.pgettext("Could not start AI Studio", OPS_TCTX),
                )
                return {"CANCELLED"}
        kind = (
            "image_plane"
            if get_canvas_type(obj) in {CANVAS_TYPE_IMAGE, CANVAS_TYPE_WHITEBOARD}
            else "material_slot"
        )
        from ..studio.image_edit.document import ImageTarget
        from ..studio.image_edit.matting_entry import submit_background_removal

        try:
            if self.start_matting:
                def source_is_current() -> bool:
                    try:
                        return _target_identity(obj, binding) == (owner_id, slot_id)
                    except (ReferenceError, RuntimeError, ValueError):
                        return False

                submit_background_removal(path, app, source_kind=kind,
                    source_owner_id=owner_id, source_slot_id=slot_id,
                    target=ImageTarget(kind, owner_id, slot_id),
                    color_space=image.colorspace_settings.name,
                    source_is_current=source_is_current)
                return {"FINISHED"}
            opened = app.image_edit.open(
                path,
                source_kind=kind,
                source_owner_id=owner_id,
                source_slot_id=slot_id,
                target=ImageTarget(kind, owner_id, slot_id),
                color_space=image.colorspace_settings.name,
            )
            if opened is False:
                return {"CANCELLED"}
        except (OSError, ValueError, RuntimeError) as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        logger.info("image edit mode opened from viewport: %s", path)
        area = context.area
        if area is not None:
            area.tag_redraw()
        return {"FINISHED"}
