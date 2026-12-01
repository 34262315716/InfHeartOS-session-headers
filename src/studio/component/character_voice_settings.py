"""Shared settings cards for role voices; changes use the host action queue."""
from types import SimpleNamespace

from ...i18n import _T
from ...utils import get_pref
from ..agent.roles import active_locale, localized
from ..agent.runtime.character_voice_profiles import FAMILIES, VOICE_LABELS, binding, resolve_profile, set_binding
from ..gui.controls import Dropdown, dropdown_style


def _choice(panel, key, label, description, current, choices, setter):
    def control(width, height):
        dropdown = panel._unified_dropdowns.get(key)
        if dropdown is None:
            dropdown = panel._unified_dropdowns[key] = Dropdown(dropdown_style(), '##' + key)
        title = next((name for value, name in choices if value == current), current)
        changed, value = dropdown.style(dropdown_style()).size(width, height).render(title, choices, current)
        if changed:
            setter(str(value))
    panel._draw_settings_row(key, label, description, control, control_width=210)


def role_choices(panel):
    agent = getattr(panel.app, 'agent_panel', None)
    service = getattr(agent, 'service', None)
    system = getattr(service, 'role_system', None)
    revision = system.profile_revision() if system else -1
    locale = active_locale()
    signature = (revision, locale)
    if (getattr(panel, '_character_role_source', None) is not service
            or getattr(panel, '_character_role_signature', None) != signature):
        roles = system.roles() if system else ()
        panel._character_role_rows = (('__default__', _T('Default assistant')),) + tuple(
            (role.id, localized(role, 'name', locale)) for role in roles[:255])
        panel._character_role_source, panel._character_role_signature = service, signature
    rows = panel._character_role_rows
    if getattr(panel, '_character_role_id', '') not in {key for key, _ in rows}:
        session = service.get_session(getattr(agent, '_session_id', '')) if service else None
        candidate = getattr(session, 'role_id', '')
        panel._character_role_id = candidate if candidate in {key for key, _ in rows} else '__default__'
    return rows


def save_role_voice(panel, *, reset=False):
    pref = get_pref()
    role_id = getattr(panel, '_character_role_id', '__default__')
    voice, soft = resolve_profile(SimpleNamespace(role_id=role_id), pref)
    if voice == 'AUTO':
        voice = 'NEUTRAL'
    def apply(_context):
        current = get_pref()
        current.activity_narration_role_voices = set_binding(
            current.activity_narration_role_voices, role_id, None if reset else voice, soft)
        if not reset:
            current.activity_narration_voice_family = 'AUTO'
            current.activity_narration_voice = 'AUTO'
    panel.app.schedule_action(apply)


def draw_character_voice_settings(panel):
    pref = get_pref()
    family = getattr(pref, 'activity_narration_voice_family', 'AUTO')
    rows = role_choices(panel)
    role_id = panel._character_role_id
    voice, _soft = resolve_profile(SimpleNamespace(role_id=role_id), pref)
    panel._draw_settings_heading('Character speech', 'Local character syllables accompany commentary; subtitles carry the meaning')
    panel._draw_settings_columns('character_speech_style',
        lambda: panel._draw_enum_row('activity_narration_sound_mode', 'Character speech',
            'Local character syllables accompany commentary; subtitles carry the meaning',
            (('OFF', 'Off', 'Silent commentary'), ('SHORT', 'Short phrases', 'A brief character voice at the start of each spoken line'),
             ('FULL', 'Full phrases', 'Reveal the subtitle along with the character voice')), control_width=190),
        lambda: panel._draw_enum_row('activity_narration_voice_family', 'Voice type', 'Choose a voice type or follow saved role voices',
            (('AUTO', 'Follow role', ''), ('CHARACTER', 'Character voices', ''),
             ('INSTRUMENT', 'Instrument voices', ''), ('FANTASY', 'Fantasy voices', '')), control_width=190))
    if family == 'AUTO':
        panel._draw_readonly_row('character_effective_voice', 'Character voice',
            'Use each role\'s saved voice', _T(VOICE_LABELS.get(voice, 'Follow role')))
    else:
        panel._draw_enum_row('activity_narration_voice', 'Character voice', 'Choose the sound of this voice',
            tuple((key, VOICE_LABELS[key], '') for key in FAMILIES.get(family, FAMILIES['CHARACTER'])), control_width=190)
    panel._draw_settings_columns('character_speech_level',
        lambda: panel._draw_enum_row('activity_narration_sound_frequency', 'Voice frequency',
            'Choose how often the character speaks independently of subtitle frequency',
            (('KEY', 'Key moments', ''), ('STANDARD', 'Standard', ''), ('ALL', 'Every line', '')), control_width=190),
        lambda: panel._draw_float_row('activity_narration_volume', 'Commentary volume',
            'Character speech volume; automatically lowered while media plays', 0, 1, control_width=190))
    panel._draw_float_row('activity_narration_softness', 'Voice softness',
        'Soften sharpness and dense attacks without only lowering volume', 0, 1, control_width=190)
    _choice(panel, 'character_voice_role', 'Voice role', 'Save a voice for a role without changing its avatar',
        role_id, rows, lambda value: setattr(panel, '_character_role_id', value))
    saved = binding(getattr(pref, 'activity_narration_role_voices', '{}'), role_id)
    panel._draw_settings_columns('character_role_bindings',
        lambda: panel._draw_action_row('character_voice_bind', 'Save voice for this role',
            'Save the selected voice and softness, then follow role voices', 'Save voice', lambda: save_role_voice(panel), control_width=120),
        lambda: panel._draw_action_row('character_voice_unbind', 'Reset role voice',
            'Remove this role\'s saved voice', 'Reset', lambda: save_role_voice(panel, reset=True), control_width=120))
    if saved:
        panel._draw_readonly_row('character_saved_voice', 'Saved voice', 'This voice follows the selected role', _T(VOICE_LABELS[saved[0]]))
    panel._draw_enum_row('activity_narration_preview_scene', 'Voice preview scene', 'Listen to different expressions of the same voice',
        (('NORMAL', 'Commentary', ''), ('QUESTION', 'Question', ''), ('COMPLETE', 'Completion', '')), control_width=190)
    choices = FAMILIES.get(family, (voice,) if voice != 'AUTO' else FAMILIES['CHARACTER'])
    panel._draw_settings_columns('character_speech_auditions',
        *(lambda key=key: panel._draw_action_row('character_voice_' + key.lower(), VOICE_LABELS[key],
            'Listen to this character voice', 'Listen', lambda: panel._preview_character_voice(key), control_width=90)
          for key in choices))
    panel._draw_action_row('character_voice_stop', 'Voice preview', 'Stop the current voice preview', 'Stop preview',
        lambda: panel._preview_character_voice(''), control_width=130)
    panel._draw_settings_heading('Completion feedback', 'Give the result time to be seen after the character finishes')
    panel._draw_enum_row('activity_narration_completion_duration', 'Completion display', 'Keep the result readable after speech ends',
        (('5', '5 seconds', ''), ('8', '8 seconds', ''), ('12', '12 seconds', ''), ('MANUAL', 'Close manually', '')), control_width=190)
    panel._draw_settings_columns('character_completion_audio',
        lambda: panel._draw_bool_row('activity_narration_completion_sound', 'Completion sound',
            'Play one short tone after a successful result, independently of narration'),
        lambda: panel._draw_float_row('activity_narration_completion_volume', 'Completion volume',
            'Completion sound has its own volume', 0, 1, control_width=190))
