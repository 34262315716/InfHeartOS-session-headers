"""Blender Preferences UI for Agent safety defaults and permission history."""

from __future__ import annotations

import time
from dataclasses import replace

import bpy
from bpy.app.translations import pgettext_iface as iface

from ..i18n import PROP_TCTX
from ..studio.generation.approval import GenerationApprovalManager
from ..studio.permissions import SecurityProfile
from ..utils.blender_dialogs import track_dialog


_TRANSLATION_CONTEXT = {"translation_context": PROP_TCTX}
_PROFILE_ITEMS = (
    (
        SecurityProfile.GUARDED.value,
        "Guarded",
        "Ask before coding changes, shell commands, and remote uploads.",
    ),
    (
        SecurityProfile.BALANCED.value,
        "Balanced",
        "Auto-approve bounded generation requests; keep coding approvals per session.",
    ),
    (
        SecurityProfile.TRUSTED_PROJECT.value,
        "Trusted Project",
        "Allow persistent file rules inside a bound workspace; shell remains session-only.",
    ),
)
_PROFILE_IDENTIFIERS = tuple(item[0] for item in _PROFILE_ITEMS)
_PROFILE_INDEX = {
    identifier: index
    for index, identifier in enumerate(_PROFILE_IDENTIFIERS)
}


def _P(message: str) -> str:
    return iface(message, msgctxt=PROP_TCTX)


def _manager() -> GenerationApprovalManager:
    return GenerationApprovalManager.get_instance()


def _budget_value(field: str) -> int:
    value = getattr(_manager().budget_policy(), field)
    return int(value) if value is not None else 0


def _set_budget_value(field: str, value: int) -> None:
    manager = _manager()
    policy = manager.budget_policy()
    updated = replace(
        policy,
        **{field: int(value) if int(value) > 0 else None},
    )
    try:
        manager.set_budget_policy(updated)
    except (OSError, ValueError) as exc:
        print(f"BlenderAIStudio security setting failed: {exc}")


def _get_request_cap(_self) -> int:
    return _budget_value("max_credits_per_request")


def _set_request_cap(_self, value: int) -> None:
    _set_budget_value("max_credits_per_request", value)


def _get_session_cap(_self) -> int:
    return _budget_value("max_credits_per_session")


def _set_session_cap(_self, value: int) -> None:
    _set_budget_value("max_credits_per_session", value)


def _get_daily_cap(_self) -> int:
    return _budget_value("max_credits_per_day")


def _set_daily_cap(_self, value: int) -> None:
    _set_budget_value("max_credits_per_day", value)


def _get_auto_approve(_self) -> bool:
    return _manager().budget_policy().auto_approve_within_budget


def _set_auto_approve(_self, value: bool) -> None:
    manager = _manager()
    policy = manager.budget_policy()
    try:
        manager.set_budget_policy(replace(policy, auto_approve_within_budget=bool(value)))
    except (OSError, ValueError) as exc:
        print(f"BlenderAIStudio security setting failed: {exc}")


def _get_uploads(_self) -> bool:
    return _manager().budget_policy().allow_reference_uploads


def _set_uploads(_self, value: bool) -> None:
    manager = _manager()
    policy = manager.budget_policy()
    try:
        manager.set_budget_policy(replace(policy, allow_reference_uploads=bool(value)))
    except (OSError, ValueError) as exc:
        print(f"BlenderAIStudio security setting failed: {exc}")


def _get_profile(_self) -> int:
    profile = _manager().security_policy().profile
    return _PROFILE_INDEX.get(profile, 0)


def _set_profile(_self, value: int | str) -> None:
    if isinstance(value, str):
        profile = value if value in _PROFILE_INDEX else _PROFILE_IDENTIFIERS[0]
    else:
        try:
            profile = _PROFILE_IDENTIFIERS[int(value)]
        except (IndexError, TypeError, ValueError):
            profile = _PROFILE_IDENTIFIERS[0]
    try:
        _manager().apply_security_profile(profile)
    except (OSError, ValueError) as exc:
        print(f"BlenderAIStudio security profile failed: {exc}")


class AgentSecurityPreferences:
    """RNA properties proxying the shared PermissionStore."""

    security_profile: bpy.props.EnumProperty(
        name="Security Profile",
        description="Choose the default Agent permission policy",
        items=_PROFILE_ITEMS,
        get=_get_profile,
        set=_set_profile,
        **_TRANSLATION_CONTEXT,
    )
    auto_approve_generation: bpy.props.BoolProperty(
        name="Auto-approve generation within budget",
        description="Allow generation requests when all configured usage-limit conditions are met",
        get=_get_auto_approve,
        set=_set_auto_approve,
        **_TRANSLATION_CONTEXT,
    )
    allow_reference_uploads: bpy.props.BoolProperty(
        name="Allow automatic reference uploads",
        description="Allow generation rules with usage limits to upload local reference images",
        get=_get_uploads,
        set=_set_uploads,
        **_TRANSLATION_CONTEXT,
    )
    max_credits_per_request: bpy.props.IntProperty(
        name="Per-request credit cap (0 = unlimited)",
        min=0,
        max=1_000_000,
        get=_get_request_cap,
        set=_set_request_cap,
        **_TRANSLATION_CONTEXT,
    )
    max_credits_per_session: bpy.props.IntProperty(
        name="Per-chat credit cap (0 = unlimited)",
        min=0,
        max=1_000_000,
        get=_get_session_cap,
        set=_set_session_cap,
        **_TRANSLATION_CONTEXT,
    )
    max_credits_per_day: bpy.props.IntProperty(
        name="Daily credit cap (0 = unlimited)",
        min=0,
        max=1_000_000,
        get=_get_daily_cap,
        set=_set_daily_cap,
        **_TRANSLATION_CONTEXT,
    )

    def draw_safety(self, layout: bpy.types.UILayout) -> None:
        manager = _manager()
        policy = manager.budget_policy()
        security = manager.security_policy()

        profile_box = layout.box()
        profile_box.label(text=_P("Security Profile"), icon="LOCKED")
        profile_box.prop(self, "security_profile", expand=True)
        description = next(
            (
                description
                for identifier, _label, description in _PROFILE_ITEMS
                if identifier == security.profile
            ),
            "",
        )
        profile_box.label(text=_P(description), icon="INFO")

        generation_box = layout.box()
        generation_box.label(text=_P("Generation & Credits"), icon="MATERIAL")
        generation_box.prop(self, "auto_approve_generation")
        uploads_row = generation_box.row()
        uploads_row.enabled = policy.auto_approve_within_budget
        uploads_row.prop(self, "allow_reference_uploads")
        generation_box.prop(self, "max_credits_per_request")
        generation_box.prop(self, "max_credits_per_session")
        generation_box.prop(self, "max_credits_per_day")
        if policy.auto_approve_within_budget and policy.max_credits_per_request is None:
            generation_box.label(
                text=_P("Set a per-request cap before automatic approval can take effect."),
                icon="ERROR",
            )

        coding_box = layout.box()
        coding_box.label(text=_P("Coding & Workspace"), icon="FILE_SCRIPT")
        if security.allows_persistent_coding_rules:
            coding_box.label(
                text=_P("Persistent file rules are limited to the bound workspace."),
                icon="INFO",
            )
        else:
            coding_box.label(
                text=_P("File changes can be remembered for the current chat only."),
                icon="INFO",
            )
        coding_box.label(
            text=_P("Shell commands never receive persistent approval."),
            icon="LOCKED",
        )
        coding_box.label(
            text=_P("Remote attachment uploads always require a separate approval."),
            icon="WORLD",
        )

        rules_box = layout.box()
        rules_header = rules_box.row(align=True)
        rules_header.label(text=_P("Saved Permission Rules"), icon="PRESET")
        clear_rules = rules_header.operator(
            "bas.clear_agent_permission_rules",
            text="",
            icon="X",
        )
        clear_rules.confirm = True
        rules = manager.saved_rules()
        if not rules:
            rules_box.label(text=_P("No saved rules."), icon="INFO")
        for rule in rules:
            row = rules_box.row(align=True)
            label = f"{rule.effect.value} · {rule.action} · {rule.resource}"
            if rule.max_credits_per_request is not None:
                label += f" · ≤{rule.max_credits_per_request}"
            row.label(text=label)
            remove = row.operator(
                "bas.remove_agent_permission_rule",
                text="",
                icon="X",
            )
            remove.rule_id = rule.id

        audit_box = layout.box()
        audit_header = audit_box.row(align=True)
        audit_header.label(text=_P("Permission Audit"), icon="TEXT")
        audit_clear = audit_header.operator(
            "bas.clear_agent_permission_audit",
            text="",
            icon="TRASH",
        )
        audit_clear.confirm = True
        events = manager.audit_events(limit=20)
        if not events:
            audit_box.label(text=_P("No permission events recorded yet."), icon="INFO")
        for event in reversed(events):
            row = audit_box.row()
            stamp = time.strftime("%m-%d %H:%M:%S", time.localtime(event.timestamp))
            row.label(
                text=f"{stamp} · {event.action} · {event.scope} · {event.source} · {event.outcome}"
            )
            detail = audit_box.row()
            detail.enabled = False
            detail.label(text=event.resource)

        actions = layout.row(align=True)
        reset = actions.operator(
            "bas.reset_agent_security_defaults",
            text=_P("Restore Safe Defaults"),
            icon="LOOP_BACK",
        )
        reset.confirm = True


class BAS_OT_remove_agent_permission_rule(bpy.types.Operator):
    bl_idname = "bas.remove_agent_permission_rule"
    bl_label = "Remove Permission Rule"
    bl_options = {"INTERNAL"}

    rule_id: bpy.props.StringProperty()

    def execute(self, _context):
        try:
            _manager().remove_saved_rule(self.rule_id)
        except OSError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class BAS_OT_clear_agent_permission_rules(bpy.types.Operator):
    bl_idname = "bas.clear_agent_permission_rules"
    bl_label = "Clear Permission Rules"
    bl_options = {"INTERNAL"}

    confirm: bpy.props.BoolProperty(default=False, options={"HIDDEN"})

    def invoke(self, context, _event):
        return track_dialog(self, context.window_manager.invoke_confirm(self, _event))

    def execute(self, _context):
        try:
            _manager().clear_saved_rules()
        except OSError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class BAS_OT_reset_agent_security_defaults(bpy.types.Operator):
    bl_idname = "bas.reset_agent_security_defaults"
    bl_label = "Restore Safe Defaults"
    bl_options = {"INTERNAL"}

    confirm: bpy.props.BoolProperty(default=False, options={"HIDDEN"})

    def invoke(self, context, _event):
        return track_dialog(self, context.window_manager.invoke_confirm(self, _event))

    def execute(self, _context):
        try:
            _manager().reset_safe_defaults()
        except OSError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class BAS_OT_clear_agent_permission_audit(bpy.types.Operator):
    bl_idname = "bas.clear_agent_permission_audit"
    bl_label = "Clear Permission Audit"
    bl_options = {"INTERNAL"}

    confirm: bpy.props.BoolProperty(default=False, options={"HIDDEN"})

    def invoke(self, context, _event):
        return track_dialog(self, context.window_manager.invoke_confirm(self, _event))

    def execute(self, _context):
        try:
            _manager().clear_audit()
        except OSError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


def agent_security_classes() -> tuple[type[bpy.types.Operator], ...]:
    return (
        BAS_OT_remove_agent_permission_rule,
        BAS_OT_clear_agent_permission_rules,
        BAS_OT_reset_agent_security_defaults,
        BAS_OT_clear_agent_permission_audit,
    )


__all__ = ["AgentSecurityPreferences", "agent_security_classes"]
