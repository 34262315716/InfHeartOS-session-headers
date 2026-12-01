"""Version-stable template IDs and English message IDs translated by the UI."""
from __future__ import annotations

from .models import MailTemplate


TEMPLATES = {
    "welcome": MailTemplate(
        "welcome", "welcome", "Welcome to InfHeartOS",
        "Start with a card when you have a task in mind. Your hero brings professional habits and conversation memory; global tendencies control shared interaction preferences.\n\nThe avatar opens your account, the envelope opens Mail, and the menu takes you to settings. Local messages stay on this device and work while signed out. Feedback conversations require an account and a connection.",
        "Open settings", "settings:appearance"),
    "tool_notice": MailTemplate(
        "tool_notice", "notice", "Before you create",
        "Local tools and local messages work offline. Feedback conversations, AI generation, online history, and account services need their configured connection; some providers may charge for requests. Review the provider and cost before submitting.\n\nSave your Blender project and keep a copy of important exports. A task is complete only when its result has been saved or applied successfully. Local template messages do not contain credentials, prompts, or private file paths.",
        "Generation and services", "settings:generation"),
    "tip_cards": MailTemplate(
        "tip_cards", "tip", "One task, one card",
        "Cards collect reusable actions and workflows. Choose a card for the work you want to do, then review its inputs before running it. Your hero stays responsible for conversation and expertise; account controls stay in the upper-right corner."),
    "tip_history": MailTemplate(
        "tip_history", "tip", "Keep your next step close",
        "A saved generation result can become the starting point for another card or a scene import. You can find results again in history; moving or deleting their files may make an old result unavailable.",
        "Open history", "history"),
    "tip_scene": MailTemplate(
        "tip_scene", "tip", "Build on your scene",
        "Select the objects you want to work with before choosing a scene action. Check the selection and available undo behavior before applying changes, and save a copy of important work."),
    "tip_workflow": MailTemplate(
        "tip_workflow", "tip", "Reuse a successful workflow",
        "A workflow card helps repeat a sequence with consistent inputs. Review its steps before starting and use Activity to follow the current run. Closing a result view does not replace task cancellation."),
    "tip_export": MailTemplate(
        "tip_export", "tip", "Keep an editable original",
        "An exported image or asset is ready to use elsewhere. Keep its editable project too, so you can return to layers, inputs, and earlier decisions without rebuilding your work."),
    "generation_saved": MailTemplate(
        "generation_saved", "milestone", "Your first result is saved",
        "You completed a generation and saved its result successfully. This is the first step from an idea to a usable asset. You can continue working with the result or find it again in history.",
        "Open history", "history"),
    "scene_imported": MailTemplate(
        "scene_imported", "milestone", "Your first asset is in the scene",
        "You successfully imported an asset into your scene. Your work now has a place in Blender; take a moment to check its scale and placement, then save your project."),
    "workflow_completed": MailTemplate(
        "workflow_completed", "milestone", "Your first workflow is complete",
        "You completed your first workflow with multiple successful steps. A repeatable process is taking shape. Review the result and keep the card handy for similar work."),
    "work_exported": MailTemplate(
        "work_exported", "milestone", "Your first export is ready",
        "You successfully exported your work. Keep an editable original alongside the exported file so you can make changes later. This milestone is saved locally and does not grant account credits or membership benefits."),
}

STARTER_TEMPLATE_IDS = ("welcome", "tool_notice", "tip_cards")
MILESTONE_IDS = frozenset(("generation_saved", "scene_imported", "workflow_completed", "work_exported"))
CONTEXT_TIPS = {
    "generation_saved": "tip_history",
    "scene_imported": "tip_scene",
    "workflow_completed": "tip_workflow",
    "work_exported": "tip_export",
}
