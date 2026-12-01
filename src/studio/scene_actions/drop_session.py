"""Frozen, offline action choices owned by one asset drag gesture."""
from __future__ import annotations

from dataclasses import dataclass

from .suggestions import SuggestionContext, build_suggestions
from ..gui.asset_drag_payload import iter_asset_leaves, iter_asset_payloads
from ..cards.definitions import payload_compatibility_reason
from ..local_references.focus_hover import focus_part_ids
from ...i18n import _T


@dataclass(frozen=True)
class DropAction:
    id: str
    label: str
    reason: str
    icon: str
    enabled: bool = True
    disabled_reason: str = ""


class DragActionSession:
    """Retain input until cancellation or transfer to an explicit action.

    Building choices performs no model discovery, rendering or network calls.
    Revalidate live destination capacity on release without reordering choices.
    """
    def __init__(self, app, payload):
        self.app = app
        self.actions = app.scene_actions
        self._genesis_session_id = str(getattr(app.agent_panel, "_session_id", "") or "")
        self.snapshot = self.actions.service.capture(app.context, payload=payload)
        self._closed = False
        self._delivered = False
        self.quick_actions = ()
        self.tools = ()
        try:
            payload = self.snapshot.payload
            items = tuple(iter_asset_payloads(payload))
            leaves = tuple(iter_asset_leaves(payload))
            virtual = any(item.source == "reference_virtual" for item in leaves)
            self.grouped = len(items) == 1 and (payload.media_kind == "group" or bool(payload.scene_objects))
            self.count = sum(len(item.scene_objects) or 1 for item in leaves)
            self.summary = (_T("One resource group") if self.grouped else
                            _T("Separate inputs: %d") % self.count if len(items) > 1 else
                            _T({"image": "Image", "video": "Video", "model": "Model", "audio": "Audio"}.get(payload.media_kind, "Asset")))
            suggestions = {option.id: option for option in build_suggestions(self.snapshot, SuggestionContext())}
            # The quick-action rail is intentionally stable: users learn four
            # creation destinations and can drop any asset onto them. Existing
            # scene-action ids remain the execution contract underneath.
            quick_specs = (
                ("generate_image", "Prepare image", "send_reference", "generation/image"),
                ("generate_video", "Prepare video", "prepare_video", "generation/video"),
                ("generate_model", "Prepare 3D model", "prepare_model", "generation/model"),
                ("genesis", "Add to conversation", "send_genesis", "navigation/roles"),
            )
            quick = []
            for identifier, label, source_id, icon in quick_specs:
                option = suggestions.get(source_id)
                reason = ("Save the asset before using this action" if virtual else
                          (option.disabled_reason if option is not None else "Drop not supported"))
                enabled = bool(option is not None and option.enabled and not virtual)
                quick.append(DropAction(identifier, label, option.reason if option else reason,
                                        icon, enabled, reason if not enabled else ""))
            self.quick_actions = tuple(quick)
            # Static compatibility is frozen; capacity and busy state stay live.
            forge_ok = bool(quick and quick[0].enabled)
            self.tools = (
                DropAction("forge", "Advanced custom Forge", "Customize the prompt and reference recipe", "tools/align/pack_grid",
                           forge_ok, "Forge cannot accept these assets right now" if not forge_ok else ""),
                DropAction("send_genesis", "Agent Mode", "Attach original assets and open the conversation", "navigation/roles",
                           not virtual and "send_genesis" in suggestions and suggestions["send_genesis"].enabled,
                           "Save the asset before using this action" if virtual else
                           suggestions["send_genesis"].disabled_reason if "send_genesis" in suggestions else "Drop not supported"),
            )
            self.tools = tuple(
                DropAction("card:preserve_refine" if option.id == "refine_model" else option.id,
                           "Shape-preserving refinement" if option.id == "refine_model" else option.label, option.reason, option.icon,
                           option.enabled and not virtual,
                           "Save the asset before using this action" if virtual else option.disabled_reason)
                for identifier in ("refine_model", "image_to_scene")
                if (option := suggestions.get(identifier)) is not None
            ) + self.tools
            card_specs = (("reference_fusion", "Fuse references", "tools/align/pack_grid"),) if len(items) > 1 else (
                ("replicate", "Same-source replica", "tools/image/copy"),
                ("summon_model", "Summon a model", "generation/model"))
            self.tools = tuple(DropAction("card:" + card_id, label, "Prepare this card with the frozen references", icon)
                               for card_id, label, icon in card_specs
                               if not virtual and not payload_compatibility_reason(payload, card_id)) + self.tools
        except Exception:
            self.close()
            raise

    @property
    def active(self):
        return not self._closed and not self._delivered and self.snapshot is not None

    def accepts(self, action_id):
        if action_id == "refine_model":
            action_id = "card:preserve_refine"
        if (self._closed or self._delivered or self.snapshot is None or self.actions._closed
                or self.app.is_closed() or self.app.should_exit()):
            return False
        option = next((item for item in (*self.quick_actions, *self.tools) if item.id == action_id), None)
        legacy_to_quick = {"capture_image": "generate_image", "send_reference": "generate_image", "prepare_video": "generate_video",
                           "prepare_model": "generate_model", "send_genesis": "genesis"}
        if option is None and action_id in legacy_to_quick:
            option = next((item for item in self.quick_actions if item.id == legacy_to_quick[action_id]), None)
        if option is None and action_id == "copy_image":
            # Keep the pre-Dock programmatic action available to older callers;
            # it is intentionally not rendered as a quick-action card.
            option = DropAction(action_id, "Copy image", "Copy image results", "tools/image/copy",
                                not any(item.source == "reference_virtual" for item in iter_asset_leaves(self.snapshot.payload)))
        if option is None or not option.enabled:
            return False
        if action_id.startswith("card:"):
            return not payload_compatibility_reason(self.snapshot.payload, action_id.removeprefix("card:"))
        if action_id in {"generate_image", "generate_video", "generate_model"}:
            return not self.actions._running and not self.actions.service.busy
        action_id = {"generate_image": "send_reference", "generate_video": "prepare_video",
                     "generate_model": "prepare_model", "genesis": "send_genesis"}.get(action_id, action_id)
        if action_id == "forge":
            return self.app.forge.service.accepts(self.snapshot.payload)
        if action_id in {"prepare_video", "prepare_model"}:
            return self.app.generation_drafts.accepts(action_id)
        if action_id == "image_to_scene":
            target = getattr(self.app, "refinement", None)
            return target is not None and target.accepts(action_id)
        if self.actions._closed or self.actions._running or self.actions.service.busy:
            return False
        if action_id == "send_genesis":
            panel = self.app.agent_panel
            # Draw-time checks use in-memory state. Group archive inspection
            # and exact attachment capacity validation belong to actual drop.
            # A never-opened composer creates its first session only on drop.
            if not self._genesis_session_id:
                return not panel._session_id
            session = panel.service.get_session(self._genesis_session_id)
            return (session is not None and panel._session_id == self._genesis_session_id
                    and not panel.service.is_waiting_for_user(session.id))
        return True

    def availability(self, action_id):
        if action_id == "refine_model":
            action_id = "card:preserve_refine"
        option = next((item for item in (*self.quick_actions, *self.tools) if item.id == action_id), None)
        if option is None:
            return False, "Drop not supported"
        if not option.enabled:
            return False, option.disabled_reason
        if self.accepts(action_id):
            return True, option.reason
        if action_id == "forge":
            return False, "Forge cannot accept these assets right now"
        if action_id in {"prepare_video", "prepare_model", "generate_image", "generate_video", "generate_model", "genesis"}:
            return False, "InfHeartOS is unavailable"
        if action_id == "image_to_scene":
            return False, "Finish or cancel the current refinement before starting another"
        if action_id == "send_genesis":
            return False, "Agent Mode cannot accept these attachments right now"
        return False, "Wait for the current scene action to finish"

    def unavailable_reason(self, action_id):
        return self.availability(action_id)[1]

    def execute(self, action_id):
        if not self.accepts(action_id):
            return False
        self._delivered = True
        # The target adopts its own retained view. This owner always releases
        # its record on drag finish, including a target refusing the handoff.
        is_new_quick = action_id in {"generate_image", "generate_video", "generate_model", "genesis"}
        routed = {"generate_image": "send_reference", "generate_video": "prepare_video",
                  "generate_model": "prepare_model", "genesis": "send_genesis"}.get(action_id, action_id)
        kwargs = {"replace_existing": True} if is_new_quick and routed != "send_genesis" else {}
        if routed == "send_genesis":
            parts = focus_part_ids(self.snapshot.payload)
            if parts and self._genesis_session_id:
                # Dragged marker parts join by their focus, as on the composer: never twice.
                return self.app.agent_panel.add_focus_parts(self._genesis_session_id, parts)
            if self._genesis_session_id:
                kwargs["agent_session_id"] = self._genesis_session_id
            # Adding references must preserve text and attachments already in
            # the conversation. Replacement belongs to an explicit editor action.
        return self.actions.start_dropped_snapshot(self.snapshot, routed, **kwargs)

    def close(self):
        if self._closed:
            return
        self._closed = True
        snapshot, self.snapshot = self.snapshot, None
        if snapshot is not None:
            self.actions.service.release(snapshot)
