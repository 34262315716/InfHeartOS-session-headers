"""从物体材质图片生成3D模型（使用服务当前默认模型）。"""

from __future__ import annotations

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from .copy_material_image_to_clipboard import first_image_from_object_materials, _resolve_image_path
from .object_targets import collect_targets_with_material_slots


class GenerateModelFromObject(bpy.types.Operator):
    """Generate a 3D model using the current service default model."""

    bl_idname = "bas.generate_model_from_object"
    bl_label = "Generate Model (AI)"
    bl_description = "Generate 3D model from the active object's material image using the service default model"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(collect_targets_with_material_slots(context))

    def execute(self, context: bpy.types.Context):
        from ..studio.account import Account
        from ..studio.clients.universal_client import UniversalClient
        from ..studio.panels.app import AIStudio
        from ..utils.image_processor import ImageProcessor

        targets = collect_targets_with_material_slots(context)
        if not targets:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No active object"))
            return {"CANCELLED"}

        account = Account.get_instance()

        # 获取或创建 UniversalClient
        client = None
        apps = AIStudio.list_apps()
        if apps:
            client = apps[0].client
        if not client:
            # 从缓存中取任意一个，或新建
            cached = AIStudio.CACHED_CLIENT
            if cached:
                client = next(iter(cached.values()))
            else:
                client = UniversalClient()

        submitted = 0
        skipped = 0
        for obj in targets:
            image = first_image_from_object_materials(obj)
            if not image:
                skipped += 1
                continue

            path = _resolve_image_path(image)
            if not path:
                skipped += 1
                continue

            # 压缩图片
            compressed = ImageProcessor.compress_image_to_tempfile(path)
            if not compressed:
                skipped += 1
                continue

            item, _task = client.add_generate_model_task(compressed, account)
            if not item:
                skipped += 1
                continue
            submitted += 1

        if submitted == 0:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Failed to submit the model generation task"))
            return {"CANCELLED"}
        self.report({"INFO"}, bpy.app.translations.pgettext("Model generation tasks submitted: %d") % submitted)
        if skipped:
            self.report({"WARNING"}, bpy.app.translations.pgettext("Skipped objects: %d") % skipped)
        return {"FINISHED"}
