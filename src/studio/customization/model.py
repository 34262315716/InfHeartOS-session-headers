"""Transactional, host-independent first-use customization state machine."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from math import isfinite
from random import Random
from typing import Callable, Iterable, Mapping, Protocol, TypeAlias
from uuid import uuid4

from ..agent.global_tendencies import TENDENCY_OPTIONS
from ..sound_theme_identity import DEFAULT_SOUND_THEME, valid_sound_theme_name
from .presence import DEFAULT_LEVEL, MODES_VERSION, PRESENCE_LEVELS, apply_presence_values

Value: TypeAlias = str | bool | int | float
SCHEMA_VERSION = 1
PRESENTATION_VERSION = 2


class PreferenceHost(Protocol):
    """Dynamic RNA fields are accessed only through the explicit field registry."""
    customization_schema_version: int
    customization_revision: int
    customization_status: str
    customization_draft: str

    def is_property_set(self, key: str) -> bool: ...
    def keys(self) -> Iterable[str]: ...


@dataclass(frozen=True)
class FieldSpec:
    default: Value
    category: str
    choices: tuple[Value, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    local_sound_theme: bool = False

    def validate(self, value: Value) -> Value:
        if isinstance(self.default, bool):
            if not isinstance(value, bool):
                raise ValueError("Expected a boolean preference")
        elif isinstance(self.default, str):
            if not isinstance(value, str):
                raise ValueError("Expected a named preference")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError("Expected a finite numeric preference")
            if isinstance(self.default, int) and int(value) != value:
                raise ValueError("Expected an integer preference")
            if self.minimum is not None and value < self.minimum:
                raise ValueError("Preference is below its safe range")
            if self.maximum is not None and value > self.maximum:
                raise ValueError("Preference exceeds its safe range")
        if self.choices and value not in self.choices:
            raise ValueError("Unknown preference option")
        if self.local_sound_theme and not valid_sound_theme_name(str(value)):
            raise ValueError("Expected a local sound pack name")
        return value


_THEME_IDS = ("tripo", "neon", "chili_quiet", "chili_mist", "chili_deepsea")
FIELDS: dict[str, FieldSpec] = {
    "ui_theme": FieldSpec("tripo", "appearance", _THEME_IDS),
    "ui_corner_style": FieldSpec("THEME", "appearance", ("THEME", "SQUARE", "ROUND", "SOFT")),
    "corner_smoothing": FieldSpec(45, "appearance", minimum=0, maximum=100),
    "corner_radius_scale": FieldSpec(1.0, "appearance", minimum=.5, maximum=2),
    "ui_scale_percent": FieldSpec(100, "appearance", minimum=60, maximum=400),
    "ui_pre_scale": FieldSpec(.5, "appearance", minimum=.3, maximum=2),
    # Keep the exact legacy float and apply mode after setters choosing CUSTOM.
    "ui_scale_mode": FieldSpec("AUTO", "appearance", ("AUTO", "CUSTOM")),
    "settings_density": FieldSpec("COMPACT", "appearance", ("COMPACT", "STANDARD", "COMFORTABLE")),
    # Set the pack before enabling the live channels on Apply.
    # Keep a real pack selected even while sound is muted.  "none" is an
    # explicit opt-out, so enabling sound later always has a local asset.
    "sound_theme": FieldSpec(DEFAULT_SOUND_THEME, "sound", local_sound_theme=True),
    "sound_enabled": FieldSpec(False, "sound"),
    "feedback_task_sounds_enabled": FieldSpec(False, "sound"),
    "sound_volume": FieldSpec(1.0, "sound", minimum=0, maximum=5),
    "activity_narration_mode": FieldSpec("STATUS", "interaction", tuple(v[0] for v in TENDENCY_OPTIONS["activity_narration_mode"])),
    "activity_narration_frequency": FieldSpec("KEY", "interaction", tuple(v[0] for v in TENDENCY_OPTIONS["activity_narration_frequency"])),
    "activity_narration_sound_mode": FieldSpec("OFF", "sound", tuple(v[0] for v in TENDENCY_OPTIONS["activity_narration_sound_mode"])),
    "activity_narration_sound_frequency": FieldSpec("STANDARD", "sound", ("KEY", "STANDARD", "ALL")),
    "activity_narration_volume": FieldSpec(.25, "sound", minimum=0, maximum=1),
    "activity_narration_completion_sound": FieldSpec(False, "sound"),
    "activity_narration_completion_volume": FieldSpec(.2, "sound", minimum=0, maximum=1),
    "feedback_muted": FieldSpec(True, "sound"),
    "suggestion_policy": FieldSpec("AUTO", "interaction", tuple(v[0] for v in TENDENCY_OPTIONS["suggestion_policy"])),
    "auto_open_subagent_windows": FieldSpec(False, "interaction"),
    "assistant_presence": FieldSpec("STANDARD", "interaction", PRESENCE_LEVELS),
    "card_presentation": FieldSpec("CARDS", "interaction", ("LIST", "CARDS")),
    "activity_celebration": FieldSpec("LIGHT", "interaction", ("OFF", "LIGHT", "STANDARD", "MILESTONE")),
    "activity_narration_tone": FieldSpec("LIVELY", "interaction", ("PROFESSIONAL", "LIVELY", "ENERGETIC")),
    "ui_effects_profile": FieldSpec("BALANCED", "effects", ("LOW", "BALANCED", "HIGH", "ULTRA")),
    "ui_reduce_motion": FieldSpec(False, "effects"),
    "activity_island_reduce_motion": FieldSpec(False, "effects"),
    "customization_direction": FieldSpec("GAME", "identity", ("GAME", "QUIET", "CREATE", "INFORMATION", "CUSTOM")),
    "customization_profession": FieldSpec("NONE", "identity", ("NONE", "GAME_3D", "DESIGN", "DEVELOPMENT", "CONTENT", "BUSINESS", "LEARNING")),
}
OPTIONS: dict[str, tuple[Value, ...]] = {
    key: spec.choices or ((False, True) if isinstance(spec.default, bool) else ())
    for key, spec in FIELDS.items()
}
OPTIONS.update({
    "ui_theme": _THEME_IDS,
    "customization_direction": ("GAME", "QUIET", "CREATE", "INFORMATION"),
    "ui_scale_percent": (100, 125, 150, 175, 200),
    "corner_smoothing": (0, 45, 65, 75),
    "corner_radius_scale": (.5, 1.0, 1.5, 2.0),
    "sound_volume": (.25, .5, 1.0),
    "activity_narration_volume": (.15, .25, .5),
    "activity_narration_completion_volume": (.1, .2, .4),
})
# A direction sets look and tone. How present heroes, cards and commentary are
# is its own choice (assistant_presence), so no starting point raises it.
DIRECTION_PRESETS: dict[str, dict[str, Value]] = {
    "GAME": {"ui_theme": "tripo", "card_presentation": "CARDS", "suggestion_policy": "AUTO", "settings_density": "STANDARD", "activity_celebration": "LIGHT", "activity_narration_tone": "LIVELY"},
    "QUIET": {"ui_theme": "chili_quiet", "card_presentation": "LIST", "suggestion_policy": "MANUAL", "settings_density": "COMFORTABLE", "activity_celebration": "OFF", "activity_narration_tone": "PROFESSIONAL"},
    "CREATE": {"ui_theme": "chili_mist", "card_presentation": "CARDS", "suggestion_policy": "AUTO", "settings_density": "COMFORTABLE", "activity_celebration": "LIGHT", "activity_narration_tone": "PROFESSIONAL"},
    "INFORMATION": {"ui_theme": "chili_deepsea", "card_presentation": "LIST", "suggestion_policy": "MANUAL", "settings_density": "COMPACT", "activity_celebration": "OFF", "activity_narration_tone": "PROFESSIONAL"},
}
PROFESSION_RECOMMENDATIONS: dict[str, str] = {
    "NONE": "GAME", "GAME_3D": "GAME", "DESIGN": "CREATE",
    "DEVELOPMENT": "INFORMATION", "CONTENT": "CREATE",
    "BUSINESS": "QUIET", "LEARNING": "GAME",
}
_PERSIST: Callable[[], None] | None = None


def configure_persistence(callback: Callable[[], None] | None) -> None:
    """Registration binds Blender's user preference saver; pure tests omit it."""
    global _PERSIST
    _PERSIST = callback


def _persist() -> None:
    if _PERSIST is not None:
        _PERSIST()


def read_preferences(preferences: PreferenceHost) -> dict[str, Value]:
    """Take a detached snapshot, without migration, fallback writes or callbacks."""
    # RNA is dynamic; getattr is necessary for this validated field registry.
    return {key: getattr(preferences, key, spec.default) for key, spec in FIELDS.items()}


@dataclass(frozen=True)
class ApplyResult:
    status: str
    message: str = ""
    changed: tuple[str, ...] = ()


@dataclass
class DraftSession:
    current: dict[str, Value]
    draft: dict[str, Value]
    base_revision: int
    suggestions: dict[str, Value] = field(default_factory=dict)
    manual_keys: set[str] = field(default_factory=set)
    route: str = "QUICK"
    step: int = 0
    closed: bool = False
    recovery_token: str = field(default_factory=lambda: uuid4().hex)
    _recovery_snapshot: str = field(default="", repr=False)
    _random: Random = field(default_factory=Random, repr=False)

    @classmethod
    def open(cls, preferences: PreferenceHost, *, resume: bool = False) -> DraftSession:
        current = read_preferences(preferences)
        session = cls(current.copy(), current.copy(), preferences.customization_revision)
        if resume and preferences.customization_draft:
            session._restore(preferences.customization_draft)
        return session

    def _require_open(self) -> None:
        if self.closed:
            raise ValueError("This customization session is closed")

    def choose(self, key: str, value: Value) -> None:
        self._require_open()
        if key not in FIELDS:
            raise ValueError("This preference is outside customization")
        FIELDS[key].validate(value)
        if key == "customization_direction" and value in DIRECTION_PRESETS:
            self.select_direction(str(value))
            return
        self.draft[key] = value
        self.manual_keys.add(key)
        self.suggestions.pop(key, None)
        if key == "sound_enabled" and self.route == "QUICK":
            self.draft["feedback_task_sounds_enabled"] = bool(value)
            self.manual_keys.add("feedback_task_sounds_enabled")
        if key in {"sound_enabled", "feedback_task_sounds_enabled"} and value is True and self.draft["sound_theme"] == "none":
            self.draft["sound_theme"] = DEFAULT_SOUND_THEME
            self.manual_keys.add("sound_theme")
        if (key in {"sound_enabled", "feedback_task_sounds_enabled", "activity_narration_completion_sound"} and value is True) or (key == "activity_narration_sound_mode" and value != "OFF"):
            self.draft["feedback_muted"] = False
            self.manual_keys.add("feedback_muted")
        if key == "ui_scale_percent":
            self.draft["ui_pre_scale"] = float(value) / 200.0
            self.manual_keys.add("ui_pre_scale")
            self.draft["ui_scale_mode"] = "CUSTOM"
            self.manual_keys.add("ui_scale_mode")
        if key == "ui_reduce_motion":
            self.draft["activity_island_reduce_motion"] = bool(value)
            self.manual_keys.add("activity_island_reduce_motion")

    def select_direction(self, direction: str) -> None:
        self._require_open()
        if direction not in DIRECTION_PRESETS:
            raise ValueError("Unknown customization direction")
        self.draft["customization_direction"] = direction
        self.manual_keys.add("customization_direction")
        self.suggestions.pop("customization_direction", None)
        for key, value in DIRECTION_PRESETS[direction].items():
            if key not in self.manual_keys:
                self.draft[key] = value
                self.suggestions.pop(key, None)

    def roll(self, key: str, candidates: Iterable[Value] | None = None) -> Value:
        self._require_open()
        if key not in FIELDS:
            raise ValueError("This preference cannot be randomized")
        values = tuple(dict.fromkeys(OPTIONS[key] if candidates is None else candidates))
        if not values:
            raise ValueError("No safe random options are available")
        for value in values:
            FIELDS[key].validate(value)
        previous = self.suggestions.get(key)
        pool = tuple(value for value in values if value != previous) if len(values) > 1 else values
        result = self._random.choice(pool)
        self.suggestions[key] = result
        return result

    def adopt_suggestion(self, key: str) -> None:
        if key not in self.suggestions:
            raise ValueError("No pending suggestion for this option")
        self.choose(key, self.suggestions[key])

    def set_route(self, route: str) -> None:
        self._require_open()
        if route not in {"QUICK", "DEEP"}:
            raise ValueError("Unknown customization route")
        self.route = route
        self.step = 0

    def recommendation(self) -> str:
        return PROFESSION_RECOMMENDATIONS[str(self.draft["customization_profession"])]

    def has_conflict(self, preferences: PreferenceHost) -> bool:
        return self.base_revision != preferences.customization_revision or self.current != read_preferences(preferences)

    def rebase(self, preferences: PreferenceHost) -> None:
        """Explicit conflict recovery retains edits, refreshing unchanged values."""
        self._require_open()
        latest = read_preferences(preferences)
        changed = {key for key in FIELDS if self.draft[key] != self.current[key]}
        for key in FIELDS:
            if key not in changed:
                self.draft[key] = latest[key]
        self.current = latest.copy()
        self.base_revision = preferences.customization_revision
        self.suggestions.clear()

    def checkpoint(self, preferences: PreferenceHost) -> None:
        self._require_open()
        payload = {"version": SCHEMA_VERSION, "presentation_version": PRESENTATION_VERSION, "token": self.recovery_token, "checkpoint": uuid4().hex,
                   "current": self.current, "draft": self.draft,
                   "revision": self.base_revision, "manual_keys": sorted(self.manual_keys),
                   "route": self.route, "step": self.step}
        before = preferences.customization_draft
        preferences.customization_draft = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        try:
            _persist()
        except Exception:
            preferences.customization_draft = before
            raise
        self._recovery_snapshot = preferences.customization_draft

    def _restore(self, raw: str) -> None:
        if len(raw) > 65536:
            return
        try:
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get("version") != SCHEMA_VERSION:
                return
            current, draft = data["current"], data["draft"]
            # Earlier schema-1 drafts predate sound-pack ownership. They never
            # edited this field, so both sides inherit the real current pack.
            legacy_keys = set(FIELDS) - {"sound_theme"}
            if isinstance(current, dict) and isinstance(draft, dict) and set(current) == set(draft) == legacy_keys:
                current = dict(current, sound_theme=self.current["sound_theme"])
                draft = dict(draft, sound_theme=self.current["sound_theme"])
            if not isinstance(current, dict) or not isinstance(draft, dict) or set(current) != set(FIELDS) or set(draft) != set(FIELDS):
                return
            for key in FIELDS:
                FIELDS[key].validate(current[key])
                FIELDS[key].validate(draft[key])
            route, step, revision = data["route"], data["step"], data["revision"]
            if route not in {"QUICK", "DEEP"} or type(step) is not int or not 0 <= step <= 20 or type(revision) is not int or revision < 0:
                return
            manual = data["manual_keys"]
            if not isinstance(manual, list) or any(key not in FIELDS for key in manual):
                return
            presentation_version = data.get("presentation_version", 1)
            if type(presentation_version) is not int or not 1 <= presentation_version <= PRESENTATION_VERSION:
                return
        except (ValueError, TypeError, KeyError):
            return
        if presentation_version < PRESENTATION_VERSION:
            if route == "DEEP":
                step = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 3, 7: 3, 8: 0}.get(step, 4)
            else:
                step = min(step, 2)
        token = data.get("token")
        if isinstance(token, str) and len(token) <= 64:
            self.recovery_token = token
        self.current, self.draft = current.copy(), draft.copy()
        self.base_revision, self.route, self.step = revision, route, step
        self.manual_keys = set(manual)
        self._recovery_snapshot = raw
        # Pending dice results never survive recovery as confirmed choices.
        self.suggestions.clear()


def _metadata(preferences: PreferenceHost) -> dict[str, Value]:
    return {"customization_schema_version": preferences.customization_schema_version,
            "customization_revision": preferences.customization_revision,
            "customization_status": preferences.customization_status,
            "customization_draft": preferences.customization_draft}


def _assign(preferences: PreferenceHost, values: Mapping[str, Value]) -> None:
    for key, value in values.items():
        if getattr(preferences, key, None) != value:
            setattr(preferences, key, value)


def apply_preferences(preferences: PreferenceHost, session: DraftSession, *, categories: Iterable[str] | None = None) -> ApplyResult:
    """Validate, commit once and persist; callbacks cannot observe half a frame."""
    if session.closed:
        return ApplyResult("closed", "This customization session is already closed")
    if session.has_conflict(preferences):
        return ApplyResult("conflict", "Preferences changed in another window; review the latest values before applying")
    selected = set(categories) if categories is not None else {spec.category for spec in FIELDS.values()}
    if not selected <= {spec.category for spec in FIELDS.values()}:
        return ApplyResult("failed", "Unknown preference category")
    target = {key: value for key, value in session.draft.items() if key in FIELDS and FIELDS[key].category in selected}
    try:
        for key, value in target.items():
            FIELDS[key].validate(value)
        if set(session.draft) != set(FIELDS):
            raise ValueError("Customization draft contains unsupported values")
    except ValueError as exc:
        return ApplyResult("failed", str(exc))
    before, metadata = read_preferences(preferences), _metadata(preferences)
    changed = tuple(key for key, value in target.items() if before[key] != value)
    try:
        # An ordered registry keeps dependent setters (scale -> mode) coherent.
        _assign(preferences, {key: target[key] for key in FIELDS if key in target})
        preferences.customization_revision += 1
        preferences.customization_schema_version = SCHEMA_VERSION
        preferences.customization_status = "COMPLETED"
        preferences.customization_draft = ""
        _persist()
    except Exception as exc:
        try:
            _assign(preferences, before)
            _assign(preferences, metadata)
            _persist()
        except Exception:
            return ApplyResult("failed", f"Could not apply preferences; recovery also failed: {exc}")
        return ApplyResult("failed", f"Could not save preferences; original values restored: {exc}")
    session.closed = True
    session.suggestions.clear()
    return ApplyResult("applied", changed=changed)


def cancel_preferences(preferences: PreferenceHost, session: DraftSession) -> None:
    """Discard this draft without restoring stale values over another window."""
    if session.closed:
        return
    previous = preferences.customization_draft
    # Resumed windows share a draft token, but may have different checkpoint
    # versions. Cancel only the exact version this window restored or saved.
    owns_recovery = bool(previous) and previous == session._recovery_snapshot
    if not owns_recovery:
        session.closed = True
        session.suggestions.clear()
        return
    preferences.customization_draft = ""
    try:
        _persist()
    except Exception:
        preferences.customization_draft = previous
        raise
    session.closed = True
    session.suggestions.clear()


def defer_preferences(preferences: PreferenceHost, session: DraftSession) -> None:
    previous = preferences.customization_status
    if previous != "COMPLETED":
        preferences.customization_status = "DEFERRED"
    try:
        session.checkpoint(preferences)
    except Exception:
        preferences.customization_status = previous
        raise
    session.closed = True
    session.suggestions.clear()


def initialize_preferences(preferences: PreferenceHost, *, existing_user: bool | None = None,
                           persist: bool = True) -> str:
    """Initialize metadata once; explicit upgrade values and defaults survive."""
    if preferences.customization_schema_version >= SCHEMA_VERSION:
        return first_run_state(preferences)
    # RNA's keys are explicitly saved values. Metadata itself is not evidence
    # of an older install. The caller may supply stronger profile evidence.
    if existing_user is None:
        # Blender may materialize runtime-only ID properties while registering
        # inherited preferences. They do not demonstrate a saved user choice.
        transient = {"rna_type", "bl_idname", "_RNA_UI", "expand_update_log"}
        existing_user = any(not key.startswith("customization_") and key not in transient
                            and preferences.is_property_set(key) for key in preferences.keys())
    before, metadata = read_preferences(preferences), _metadata(preferences)
    try:
        if existing_user:
            setattr(preferences, "feedback_muted", False)
            setattr(preferences, "feedback_task_sounds_enabled", bool(before["sound_enabled"]))
            preferences.customization_status = "UPGRADE"
        else:
            # Only new installs start on the brand theme; upgrades keep theirs.
            setattr(preferences, "ui_theme", "tripo")
            # New users start Efficient: silent, without commentary, heroes,
            # cards. The first Studio host hides the hero
            # bar and cards; a later choice of Simple still invites companions once.
            setattr(preferences, "sound_theme", str(FIELDS["sound_theme"].default))
            apply_presence_values(preferences, DEFAULT_LEVEL)
            setattr(preferences, "presence_surfaces_pending", True)
            setattr(preferences, "companion_invitation_pending", True)
            setattr(preferences, "studio_modes_version", MODES_VERSION)
            # Messages sent while the Agent works steer the current turn.
            setattr(preferences, "agent_append_behavior", "steer")
            preferences.customization_status = "NEW"
        preferences.customization_schema_version = SCHEMA_VERSION
        if persist:
            _persist()
    except Exception:
        _assign(preferences, before)
        _assign(preferences, metadata)
        raise
    return first_run_state(preferences)


def first_run_state(preferences: PreferenceHost) -> str:
    """Return a presentation hint, never claim a modal or mutate preferences."""
    status = preferences.customization_status
    if status == "DEFERRED":
        return "deferred"
    if status == "COMPLETED":
        return "completed"
    if preferences.customization_draft:
        return "resume"
    if status == "UPGRADE":
        return "upgrade"
    return "first_run"
