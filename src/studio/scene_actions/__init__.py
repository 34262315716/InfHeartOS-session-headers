"""Scene actions reuse existing asset transfer and reference/attachment contracts."""

from .models import ActionOption, ActionResult, SelectionSnapshot
from .action_registry import ActionSpec, ACTION_IDS, get_action_spec
from .service import SceneActionService
from .suggestion_policy import (
    AUTO, ALWAYS, MANUAL, POLICY_AUTO, POLICY_ALWAYS, POLICY_MANUAL,
    POLICY_MODES, SuggestionPolicy,
    normalize_policy, normalize_suggestion_policy, policy_from_value, policy_from_preferences,
    serialize_policy, should_offer, resolve_policy,
)

__all__ = ["ActionOption", "ActionResult", "SelectionSnapshot", "SceneActionService",
           "ActionSpec", "ACTION_IDS", "get_action_spec", "AUTO", "ALWAYS", "MANUAL",
           "POLICY_AUTO", "POLICY_ALWAYS", "POLICY_MANUAL",
           "POLICY_MODES", "SuggestionPolicy", "normalize_policy", "policy_from_value",
           "normalize_suggestion_policy", "policy_from_preferences", "serialize_policy",
           "should_offer", "resolve_policy"]
