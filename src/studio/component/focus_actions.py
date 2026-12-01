"""Small existing-workflow exits for a durable local reference."""
from __future__ import annotations

from copy import deepcopy
import json
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ..agent.attachment_inputs import PendingAttachment, pending_attachment_payload
from ..gui.scene_surfaces import scene_button
from ..local_references.targets import focus_capabilities, visual_reference_payload
from ..panels.types import AIStudioPanelType
from ..gui.tooltip import request_item_tooltip

if TYPE_CHECKING:
    from ..panels.app import AIStudio


class FocusActions:
    def __init__(self, app: AIStudio) -> None:
        self.app = app

    def send_reference(self, item: PendingAttachment) -> None:
        frozen = deepcopy(item)

        def apply(context: bpy.types.Context) -> None:
            owner = self.app.scene_actions.service
            snapshot = None
            try:
                payload = pending_attachment_payload(frozen)
                if payload is None:
                    raise ValueError("The local reference image is not ready")
                payload = visual_reference_payload(payload)
                snapshot = owner.capture(context, payload=payload)
                if not self.app.scene_actions.start_dropped_snapshot(snapshot, "send_reference"):
                    raise ValueError("Finish the current asset transfer before adding this reference")
                self.app.local_references.finish()
                self.app.select_active_panel(AIStudioPanelType.IMAGE_GENERATION)
            except Exception as error:
                logger.exception("Local focus reference handoff failed")
                self.app.push_error_message(_T(str(error)))
            finally:
                if snapshot is not None:
                    owner.release(snapshot)
        self.app.schedule_action(apply)

    def analyze_material(self, item: PendingAttachment) -> None:
        frozen = deepcopy(item)
        session_id = self.app.agent_panel._session_id

        def apply(_context: bpy.types.Context) -> None:
            if not focus_capabilities(frozen.local_reference).sampled_material:
                self.app.push_error_message(_T("No actual material was sampled from this surface"))
                return
            details = frozen.local_reference.get("material_details", {})
            instruction = (_T("Analyze the sampled Blender material and suggest specific parameter improvements. "
                              "Distinguish recorded material facts from visual guesses; do not modify the scene yet.")
                           + "\n" + json.dumps(details, ensure_ascii=False, indent=2))
            if self.app.agent_panel.prepare_focus_prompt(frozen, instruction, session_id):
                self.app.local_references.finish()
                self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
        self.app.schedule_action(apply)

    def draw(self, item: PendingAttachment, unit: float, width: float) -> None:
        capabilities = focus_capabilities(item.local_reference)
        inline = capabilities.sampled_material and width >= 280 * unit
        size = ((width - 6 * unit) / 2 if inline else width, 34 * unit)
        if scene_button("##FocusAsReference", _T("Image reference"), size=size, unit=unit,
                        enabled=capabilities.visual_reference, label_size=15):
            self.send_reference(item)
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Use the clean sampled image and keep its source location"))
        if capabilities.sampled_material:
            if inline:
                imgui.same_line(spacing=6 * unit)
            if scene_button("##FocusMaterialAnalysis", _T("Analyze material"), size=size,
                            unit=unit, label_size=15):
                self.analyze_material(item)
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Add the sampled material facts to the conversation draft"))
