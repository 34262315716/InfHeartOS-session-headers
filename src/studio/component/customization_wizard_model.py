"""Presentation metadata and responsive layout for the native customization wizard."""
from __future__ import annotations

from dataclasses import dataclass

Choice = str | int | float | bool


@dataclass(frozen=True)
class Option:
    value: Choice
    label: str
    detail: str
    icon: str = "settings"


@dataclass(frozen=True)
class Stage:
    key: str
    title: str
    detail: str
    options: tuple[Option, ...]


STAGES = {
    "customization_direction": Stage("customization_direction", "What feels like your OS?",
        "Choose a starting point. Your individual choices stay yours.", (
        Option("GAME", "Immersive play", "Tripo colors, illustrated cards and lively feedback", "cards"),
        Option("QUIET", "Quiet simplicity", "Calm surfaces and fewer interruptions", "tasks"),
        Option("CREATE", "Visual creation", "Soft gray surfaces, focused on your content", "image"),
        Option("INFORMATION", "Information efficiency", "Structured lists and compact information", "arrange"))),
    "customization_profession": Stage("customization_profession", "Your profession or main use?",
        "Optional: recommends a starting point only. It does not change your Agent or tools.", (
        Option("NONE", "Prefer not to say", "Explore freely without recommendations", "more"),
        Option("GAME_3D", "3D and game art", "Scenes, models and interactive worlds", "model"),
        Option("DESIGN", "Design and illustration", "Composition, images and visual ideas", "image"),
        Option("DEVELOPMENT", "Development and technical art", "Structured work and technical workflows", "graph"),
        Option("CONTENT", "Content creation", "Images, video and storytelling", "video"),
        Option("BUSINESS", "Business and product", "Clear progress and restrained feedback", "tasks"),
        Option("LEARNING", "Teaching and exploration", "Discover capabilities at your pace", "search"))),
    "ui_theme": Stage("ui_theme", "Choose your UI style", "The same workspace, five different characters.", (
        Option("tripo", "Tripo", "Tripo's brand colors: yellow actions and indigo focus", "verified"),
        Option("neon", "Colorful Chili", "Bold color and the original playful personality", "cards"),
        Option("chili_quiet", "Chili Quiet", "Chili with focused graphite surfaces", "tasks"),
        Option("chili_mist", "Chili Mist", "Chili with soft gray surfaces", "image"),
        Option("chili_deepsea", "Chili Deep Sea", "Chili with blue-gray surfaces", "arrange"))),
    "sound_enabled": Stage("sound_enabled", "Would you like interface sounds?",
        "This controls clicks and interface feedback. Character speech is a separate choice.", (
        Option(True, "With interface sounds", "Small sounds for deliberate interactions", "tasks"),
        Option(False, "Without interface sounds", "Clear visual feedback, quietly", "close"))),
    "activity_narration_mode": Stage("activity_narration_mode", "How should progress be shown?",
        "Text and voice are independent. Enable a sound option to hear it.", (
        Option("OFF", "No automatic commentary", "Keep progress in the task record", "tasks"),
        Option("STATUS", "Compact status", "A small current-stage indicator", "more"),
        Option("DIALOG", "Dialogue subtitles", "A short commentary bubble", "cards"),
        Option("IMMERSIVE", "Expressive commentary", "A bubble with stronger stage emphasis", "image_edit_magic_wand"))),
    "activity_narration_sound_mode": Stage("activity_narration_sound_mode", "Character speech",
        "Local character syllables accompany subtitles; they are not spoken text.", (
        Option("OFF", "Silent subtitles", "No character voice", "close"),
        Option("SHORT", "Short character phrases", "A brief voice at the start of a line", "more"),
        Option("FULL", "Full character phrases", "Character syllables reveal with subtitles", "tasks"))),
    "ui_corner_style": Stage("ui_corner_style", "Choose your corners", "Square, rounded or a smoother continuous curve.", (
        Option("THEME", "Follow the theme", "Use this theme's original geometry", "settings"),
        Option("SQUARE", "Square corners", "Straight edges and true zero-radius corners", "arrange"),
        Option("ROUND", "Rounded corners", "Simple circular arcs", "cards"),
        Option("SOFT", "Smooth corners", "A softer continuous rounded curve", "image"))),
    "ui_effects_profile": Stage("ui_effects_profile", "Interface effects and resource use",
        "Higher levels allow richer decoration. Generation quality and task responsiveness stay the same.", (
        Option("LOW", "Lightweight", "Minimal decoration and reduced motion", "tasks"),
        Option("BALANCED", "Balanced", "Short transitions with a bounded budget", "arrange"),
        Option("HIGH", "Rich", "More decorative feedback", "cards"),
        Option("ULTRA", "Extreme", "The richest effects, still with a fixed upper limit", "image_edit_magic_wand"))),
    "ui_scale_percent": Stage("ui_scale_percent", "Make the interface readable",
        "Try a comfortable size here. Apply it to your workspace when ready.", (
        Option(100, "100%", "Standard readable size", "zoom_in"),
        Option(125, "125%", "A little more breathing room", "zoom_in"),
        Option(150, "150%", "Larger labels and controls", "zoom_in"),
        Option(175, "175%", "Extra-large interface", "zoom_in"),
        Option(200, "200%", "Double-size labels and controls", "zoom_in"))),
    "settings_density": Stage("settings_density", "How much breathing room?",
        "Density adjusts spacing, independently of text size.", (
        Option("COMPACT", "Compact", "Fit more information in each view", "arrange"),
        Option("STANDARD", "Standard spacing", "Balanced information and space", "cards"),
        Option("COMFORTABLE", "Comfortable", "Generous spacing between controls", "image"))),
    "assistant_presence": Stage("assistant_presence", "How present should your assistant be?",
        "All tools remain accessible. Choose how prominently help is presented.", (
        Option("FOCUS", "Efficient", "Silent; no commentary, heroes or cards", "close"),
        Option("QUIET", "Simple", "Only what the task needs; heroes and cards wait until you open them", "tasks"),
        Option("STANDARD", "Standard", "Suggestions and status when useful", "more"),
        Option("EXPRESSIVE", "Companion", "Heroes, card hands and live commentary", "cards"))),
}
STAGES.update({
    "suggestion_policy": Stage("suggestion_policy", "When would you like suggestions?", "Suggestions and assistant appearance are independent.", (
        Option("MANUAL", "Only when I ask", "Keep suggestions available on request", "search"),
        Option("AUTO", "When relevant", "Offer a useful next step when appropriate", "tasks"),
        Option("ALWAYS", "After every reply", "Always offer a safe follow-up action", "cards"))),
    "card_presentation": Stage("card_presentation", "Cards or an action list?", "Both have the same actions and confirmation steps.", (
        Option("CARDS", "Illustrated cards", "Keep the visual card hand", "cards"),
        Option("LIST", "Compact action list", "Use a clear list of action names", "tasks"))),
    "feedback_task_sounds_enabled": Stage("feedback_task_sounds_enabled", "Task alert sounds", "Independent from interface clicks and character speech.", (
        Option(False, "Silent task alerts", "Show completion and failure visually", "close"),
        Option(True, "Audible task alerts", "Allow local task completion and attention sounds", "tasks"))),
    "sound_volume": Stage("sound_volume", "Sound effects volume", "You can fine-tune this after choosing a starting level.", (
        Option(.25, "Soft", "25% gain", "more"), Option(.5, "Moderate", "50% gain", "tasks"),
        Option(1.0, "Original level", "100% gain", "cards"))),
    "activity_narration_frequency": Stage("activity_narration_frequency", "Narration frequency", "Choose how much task detail should be announced.", (
        Option("OFF", "Off", "No automatic commentary", "close"),
        Option("KEY", "Key moments", "Start, waiting, completion and failure", "tasks"),
        Option("STANDARD", "Standard", "Each major stage once", "more"),
        Option("DETAILED", "Detailed", "Include important sub-step changes", "cards"))),
})
QUICK_STEPS = ("customization_direction", "sound_enabled", "ui_effects_profile")
DEEP_STEPS = ("customization_profession", "ui_theme", "sound_enabled", "ui_corner_style", "review")
DIRECTION_THEMES = {"GAME": "tripo", "QUIET": "chili_quiet", "CREATE": "chili_mist", "INFORMATION": "chili_deepsea"}
CHAPTER_FIELDS = {
    "customization_profession": ("customization_profession", "customization_direction", "assistant_presence", "suggestion_policy", "card_presentation"),
    "ui_theme": ("ui_theme",),
    "sound_enabled": ("sound_enabled", "feedback_task_sounds_enabled", "sound_volume", "activity_narration_mode", "activity_narration_sound_mode", "activity_narration_frequency"),
    "ui_corner_style": ("ui_corner_style", "ui_scale_percent", "settings_density", "ui_effects_profile"),
    "customization_direction": ("customization_direction",),
    "ui_effects_profile": ("ui_effects_profile",),
    "review": (),
}
CHAPTER_LABELS = {
    "customization_profession": ("Your habits", "Choose how your workspace helps you.", "model"),
    "ui_theme": ("Interface style", "Preview your workspace before applying.", "arrange"),
    "sound_enabled": ("Sound and commentary", "Choose the feedback you want to hear and see.", "tasks"),
    "ui_corner_style": ("Interaction and comfort", "Make the workspace comfortable for you.", "settings"),
    "customization_direction": ("Your starting point", "Choose a starting point. Your individual choices stay yours.", "cards"),
    "ui_effects_profile": ("Effects and review", "Choose an effects budget, then review your preferences.", "settings"),
    "review": ("Review preferences", "Only your confirmed choices will be applied.", "tasks"),
}



def route_steps(route: str) -> tuple[str, ...]:
    return DEEP_STEPS if route == "DEEP" else QUICK_STEPS


def chapter_fields(route: str, chapter: str) -> tuple[str, ...]:
    if route == "QUICK" and chapter == "sound_enabled":
        return ("sound_enabled",)
    return CHAPTER_FIELDS[chapter]


def is_review_step(route: str, step: int) -> bool:
    """Review belongs to the last chapter on both routes, never a hidden sixth step."""
    return step >= len(route_steps(route)) - 1


def selected_value(key: str, draft: dict[str, Choice | float]) -> Choice | float | None:
    if key == "ui_scale_percent" and draft.get("ui_scale_mode") == "AUTO":
        return None
    return draft.get(key)


def option_label(key: str, value: Choice | float | None) -> str:
    if key == "ui_scale_percent" and value is None:
        return "Automatic scale"
    stage = STAGES.get(key)
    if stage is not None:
        for option in stage.options:
            if option.value == value:
                return option.label
    return str(value) if value is not None else "Custom"


def card_columns(width: float, unit: float) -> int:
    """Wrapping replaces shrinking: retain readable text at high display scales."""
    return 2 if width >= 520.0 * unit else 1


def window_size(safe_width: float, safe_height: float, unit: float) -> tuple[float, float]:
    gap = min(16.0 * unit, safe_width * .03, safe_height * .03)
    return max(1.0, min(1220.0 * unit, safe_width - gap * 2)), max(1.0, min(850.0 * unit, safe_height - gap * 2))
