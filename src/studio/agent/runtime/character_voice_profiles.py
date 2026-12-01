"""Pure, bounded role voice preferences; no role registry or disk access."""
from functools import lru_cache
import json
from math import isfinite

VOICE_LABELS = {
    'MALE': 'Male voice', 'FEMALE': 'Female voice', 'NEUTRAL': 'Neutral voice',
    'XYLOPHONE': 'Wooden xylophone', 'PLUCKED': 'Soft plucked strings',
    'SOFT': 'Soft voice', 'LIVELY': 'Lively voice', 'ELECTRONIC': 'Electronic sprite',
}
FAMILIES = {
    'CHARACTER': ('MALE', 'FEMALE', 'NEUTRAL'),
    'INSTRUMENT': ('XYLOPHONE', 'PLUCKED'),
    'FANTASY': ('SOFT', 'LIVELY', 'ELECTRONIC'),
}


def softness(value):
    try:
        number = float(value)
        return min(1.0, max(0.0, number)) if isfinite(number) else .5
    except (ValueError, TypeError, OverflowError):
        return .5


@lru_cache(maxsize=8)
def _bindings(raw):
    if not isinstance(raw, str) or len(raw) > 65536:
        return ()
    try:
        data = json.loads(raw or '{}')
    except (ValueError, RecursionError):
        return ()
    if not isinstance(data, dict):
        return ()
    result = []
    for key, value in tuple(data.items())[:256]:
        if (isinstance(key, str) and 0 < len(key) <= 256 and isinstance(value, dict)
                and isinstance(value.get('voice'), str) and value['voice'] in VOICE_LABELS):
            result.append((key, value['voice'], softness(value.get('softness', .5))))
    return tuple(result)


def binding(raw, role_id):
    return next(((voice, soft) for key, voice, soft in _bindings(raw) if key == role_id), None)


def set_binding(raw, role_id, voice=None, soft=.5):
    if not isinstance(role_id, str) or not 0 < len(role_id) <= 256:
        raise ValueError('A stable role identity is required')
    data = {key: {'voice': v, 'softness': s} for key, v, s in _bindings(raw)}
    if voice is None:
        data.pop(role_id, None)
    elif isinstance(voice, str) and voice in VOICE_LABELS:
        if role_id not in data and len(data) >= 256:
            raise ValueError('The role voice limit has been reached')
        data[role_id] = {'voice': voice, 'softness': softness(soft)}
    else:
        raise ValueError('Unknown character voice')
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'))


def resolve_profile(cue, preferences):
    family = getattr(preferences, 'activity_narration_voice_family', 'AUTO')
    selected = getattr(preferences, 'activity_narration_voice', 'AUTO')
    soft = softness(getattr(preferences, 'activity_narration_softness', .5))
    role_id = str(getattr(cue, 'role_id', '') or '__default__')
    if family == 'AUTO':
        saved = binding(getattr(preferences, 'activity_narration_role_voices', '{}'), role_id)
        if saved:
            return saved
        # Old saved explicit voices remain usable until the user picks a family.
        return (selected if selected in VOICE_LABELS else 'AUTO'), soft
    choices = FAMILIES.get(family, FAMILIES['CHARACTER'])
    return (selected if selected in choices else choices[0]), soft
