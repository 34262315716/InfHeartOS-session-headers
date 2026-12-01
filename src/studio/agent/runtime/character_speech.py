"""Original offline character babble: short voiced syllables, never recorded speech.

Only Python numeric work, optional NumPy and the bundled Mandarin pronunciation table
run here. No Blender, aud, network, model API, or filesystem cache is involved.
Mandarin tones influence pitch contours; this deliberately remains fictional
speech rather than an intelligible text-to-speech voice or a game voice copy.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass, replace
from hashlib import blake2b
from io import BytesIO
from math import exp, isfinite, pi, sin, sqrt, tanh
import re
import sys
import wave


SAMPLE_RATE = 22050
MAX_SECONDS = 9.0
SYNTH_VERSION = "infheartos-original-babble-v2"
_PUNCTUATION = frozenset("，,、；;：:。.!！?？…")
_VOWELS = {
    "a": (760, 1250, 2500), "e": (480, 1700, 2700),
    "i": (310, 2240, 3010), "o": (500, 920, 2380),
    "u": (350, 760, 2200), "v": (340, 1750, 2700),
}
_INITIALS = ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w")
_PROFILES = {
    "SOFT": dict(pitch=265.0, rate=1.0, brightness=.92, breath=.10, metallic=0.0, tilt=.55, body=.14, onset=.9),
    "LIVELY": dict(pitch=345.0, rate=1.10, brightness=1.14, breath=.07, metallic=.04, tilt=.44, body=.06, onset=1.1),
    "ELECTRONIC": dict(pitch=310.0, rate=1.04, brightness=1.02, breath=.045, metallic=.22, tilt=.5, body=.03, onset=.9),
    # These are fictional character colors, not sampled or cloned identities.
    # Formant scale, glottal harmonic slope, breath and onsets all differ.
    "MALE": dict(pitch=190.0, rate=.97, brightness=.78, breath=.055, metallic=0.0, tilt=.74, body=.26, onset=.78),
    "FEMALE": dict(pitch=335.0, rate=1.03, brightness=1.10, breath=.13, metallic=0.0, tilt=.43, body=.065, onset=.95),
    "NEUTRAL": dict(pitch=255.0, rate=1.0, brightness=.96, breath=.085, metallic=0.0, tilt=.59, body=.14, onset=.9),
    "XYLOPHONE": dict(pitch=390.0, rate=.96, brightness=.96, breath=0.0, metallic=0.0, tilt=.6, body=.1, onset=.8, instrument="wood"),
    "PLUCKED": dict(pitch=300.0, rate=.96, brightness=.90, breath=0.0, metallic=0.0, tilt=.7, body=.2, onset=.7, instrument="string"),
}
_EMOTIONS = {"neutral", "question", "excited", "concerned", "success"}


def _seed(value: str) -> int:
    return int.from_bytes(blake2b(value.encode("utf-8", errors="replace"), digest_size=8).digest(), "little")


def _softness(value):
    try:
        value = float(value)
        return min(1.0, max(0.0, value)) if isfinite(value) else .5
    except (TypeError, ValueError, OverflowError):
        return .5


def _voice(value, role_key):
    value = str(value).upper()
    if value == "AUTO":
        # Preserve existing roles' automatic sound after the profile expansion.
        value = ("SOFT", "LIVELY", "ELECTRONIC")[_seed(str(role_key or "default")) % 3]
    return value if value in _PROFILES else "SOFT"


def _profile(plan):
    profile = dict(_PROFILES[plan.voice])
    soft = plan.softness
    profile["brightness"] *= 1.04-.08*soft
    profile["tilt"] += .32*(soft-.5)
    profile["breath"] *= 1-.5*soft
    profile["metallic"] *= 1-.4*soft
    profile["onset"] *= 1-.55*soft
    profile["attack"] = .005+.012*soft
    profile["release"] = .014+.016*soft
    if plan.kind == "completion" and not profile.get("instrument"):
        profile["instrument"] = "wood" if plan.voice in {"FEMALE", "LIVELY"} else "string"
    return profile


def role_pitch(role_key: str, voice: str = "SOFT") -> float:
    profile = _PROFILES.get(str(voice).upper(), _PROFILES["SOFT"])
    # Role identity sets a reproducible range, unaffected by Python hash seed.
    semitones = ((_seed(str(role_key or "default")) % 1001) / 1000.0 - .5) * 4.0
    return profile["pitch"] * 2.0 ** (semitones / 12.0)


@dataclass(frozen=True)
class SpeechUnit:
    phoneme: str
    tone: int
    duration: float
    gap: float
    stress: float
    phrase_end: bool = False
    syllables: int = 1
    note_offset: float = 0.0


@dataclass(frozen=True)
class SpeechPlan:
    units: tuple[SpeechUnit, ...]
    voice: str
    role_key: str
    emotion: str
    base_pitch: float
    duration: float
    tone_coverage: float
    cache_key: str
    softness: float = .5
    kind: str = "speech"


@dataclass(frozen=True)
class SpeechClip:
    pcm: bytes
    sample_rate: int
    duration: float
    peak: float
    rms: float
    syllable_count: int
    tone_coverage: float
    cache_key: str
    reveal_points: tuple[tuple[float, float], ...] = ()

    def wav_bytes(self) -> bytes:
        buffer = BytesIO()
        with wave.open(buffer, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(self.sample_rate)
            writer.writeframes(self.pcm)
        return buffer.getvalue()


def _phonemes(text: str):
    """Pronunciation is phrase-aware when the bundled pypinyin is available.

    Unknown characters use neutral fictional syllables; they never get random
    fake Mandarin tone labels. Coverage reports actual pronunciation hits.
    """
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        lazy_pinyin = None
    for chunk in re.findall(r"[\u3400-\u9fff]+|[A-Za-z]+|\d+|[^\s]", text):
        if chunk[0] in _PUNCTUATION:
            yield ("", 0, chunk[0], False, False)
        elif "\u3400" <= chunk[0] <= "\u9fff":
            values = (lazy_pinyin(chunk, style=Style.TONE3, neutral_tone_with_five=True,
                                  errors=lambda value: list(value)) if lazy_pinyin else list(chunk))
            for character, pinyin in zip(chunk, values):
                match = re.fullmatch(r"([a-zvü]+)([1-5])", pinyin)
                if match:
                    yield (match[1].replace("ü", "v"), int(match[2]), "", True, True)
                else:
                    # No claimed lexical pitch for unsupported characters.
                    yield (("ma", "nu", "li", "po", "wa")[_seed(character) % 5], 5, "", True, False)
        elif chunk.isascii() and chunk.isalpha():
            # English follows vowel groups and stress, not one beep per letter.
            groups = re.findall(r"[^aeiouy]*[aeiouy]+[^aeiouy]?(?=[^aeiouy]*[aeiouy]|$)", chunk.lower())
            for group in (groups or [chunk.lower()]):
                yield (group[:10], 0, "", False, False)
        elif chunk.isdigit():
            for digit in chunk:
                yield (("nu", "wi", "tu", "ri", "fo", "fa", "si", "se", "ei", "na")[int(digit)], 0, "", False, False)


def plan_speech(text: str, *, role_key="default", voice="SOFT", mode="SHORT", emotion="neutral", max_duration=None, softness=.5) -> SpeechPlan:
    voice = _voice(voice, role_key)
    softness = _softness(softness)
    mode = str(mode).upper()
    text = " ".join(str(text or "").split())[:800]
    emotion = str(emotion or "neutral").lower()
    emotion = {"calm": "neutral", "curious": "question"}.get(emotion, emotion)
    if emotion not in _EMOTIONS:
        emotion = "concerned" if emotion in {"failure", "error", "attention"} else "neutral"
    if emotion == "neutral":
        emotion = "question" if text.endswith(("?", "？")) else "excited" if text.endswith(("!", "！")) else "neutral"
    try:
        duration_limit = MAX_SECONDS if max_duration is None else float(max_duration)
    except (TypeError, ValueError, OverflowError):
        duration_limit = 0.0
    duration_limit = min(MAX_SECONDS, max(0.0, duration_limit)) if isfinite(duration_limit) else 0.0
    identity = f"{SYNTH_VERSION}|{voice}|{mode}|{emotion}|{role_key}|{text}|{duration_limit:.3f}|soft={softness:.6f}"
    key = blake2b(identity.encode("utf-8", errors="replace"), digest_size=16).hexdigest()
    pitch = role_pitch(str(role_key), voice)
    if mode == "OFF" or not text or duration_limit < .05:
        return SpeechPlan((), voice, str(role_key), emotion, pitch, 0.0, 0.0, key, softness)
    maximum = min(1.85 if mode != "FULL" else MAX_SECONDS - .05, duration_limit)
    rate = _PROFILES[voice]["rate"] * ({"excited": 1.14, "success": 1.08, "concerned": .86, "question": .96}.get(emotion, 1.0))
    units = []
    elapsed = .018
    cjk_total = cjk_known = 0
    for phoneme, tone, punctuation, cjk, known in _phonemes(text):
        if punctuation:
            if units:
                last = units[-1]
                pause = .145 if punctuation in "，,、：:；;" else .245
                pause /= rate
                extra = max(0.0, pause-last.gap)
                if mode != "FULL":
                    extra = min(max(0.0, maximum-elapsed), extra)
                units[-1] = SpeechUnit(last.phoneme, last.tone, last.duration, last.gap+extra,
                                       last.stress, True)
                elapsed += extra
            continue
        variation = (_seed(phoneme + str(len(units))) % 100) / 100.0
        duration = (.105 + .035*variation + (.022 if tone == 3 else 0)) / rate
        gap = (.014 + .010*variation) / rate
        if (mode != "FULL" and elapsed + duration + gap > maximum) or len(units) >= 96:
            break
        stress = 1.13 if not units or units[-1].phrase_end or len(units) % 4 == 0 else .88 + .12*variation
        units.append(SpeechUnit(phoneme, tone, duration, gap, stress))
        elapsed += duration + gap
        if cjk:
            cjk_total += 1
            cjk_known += int(known)
    if units:
        last = units[-1]
        units[-1] = SpeechUnit(last.phoneme, last.tone, last.duration, last.gap, last.stress, True)
        if _PROFILES[voice].get("instrument"):
            units = _group_instrument_units(units, emotion, str(role_key))
        # FULL keeps the whole bounded phrase, including proportional pauses,
        # and fits the real caption lifetime supplied by the presenter.
        if elapsed + .025 > maximum:
            scale = max(0.0, (maximum-.043)/max(.001, elapsed-.018))
            units = [replace(unit, duration=unit.duration*scale, gap=unit.gap*scale) for unit in units]
            elapsed = .018+sum(unit.duration+unit.gap for unit in units)
    return SpeechPlan(tuple(units), voice, str(role_key), emotion, pitch,
                      min(MAX_SECONDS, elapsed+.025) if units else 0.0,
                      cjk_known / cjk_total if cjk_total else 0.0, key, softness)


def _group_instrument_units(units, emotion, role_key):
    """Use short 2-3-syllable gestures and preserve punctuation pauses.

    This is rhythmic grouping, not a claim of linguistic word segmentation.
    The instrument stays within a five-semitone region of the role's tonic.
    """
    grouped, pending = [], []
    for unit in units:
        pending.append(unit)
        size = 2+(_seed(role_key+str(len(grouped))) % 2)
        if len(pending) < size and not unit.phrase_end:
            continue
        tone = pending[0].tone
        note = {1: 0, 2: 2, 3: -2, 4: 3, 5: 0}.get(tone, 0)
        if emotion == "concerned":
            note = min(0, note)
        elif emotion == "question" and unit.phrase_end:
            note = 2
        elif emotion in {"success", "excited"}:
            note = max(0, note)
        duration = sum(part.duration+part.gap for part in pending)-unit.gap
        grouped.append(SpeechUnit("-".join(part.phoneme for part in pending), tone,
                                  duration, unit.gap, max(part.stress for part in pending),
                                  unit.phrase_end, len(pending), note))
        pending.clear()
    return grouped


def plan_completion(*, voice="SOFT", softness=.5, role_key="completion") -> SpeechPlan:
    """Original, self-contained 0.64-second completion motif; no sampled audio."""
    voice, softness = _voice(voice, role_key), _softness(softness)
    units = (SpeechUnit("done", 0, .11, .015, .78, False, 1, 0),
             SpeechUnit("done", 0, .14, .018, .88, False, 1, 4),
             SpeechUnit("done", 0, .27, .04, .86, True, 1, 7))
    identity = f"{SYNTH_VERSION}|completion|{voice}|{role_key}|soft={softness:.6f}"
    key = blake2b(identity.encode("utf-8"), digest_size=16).hexdigest()
    return SpeechPlan(units, voice, str(role_key), "success", role_pitch(str(role_key), voice),
                      .043+sum(unit.duration+unit.gap for unit in units), 0.0, key, softness, "completion")


def _harmonic_weights(first, last, f0, profile, softness):
    weights = []
    for vowel in (first, last):
        weights.append(tuple(((.07 if harmonic <= 2 else .008)/harmonic + sum(
            strength*exp(-.5*((harmonic*f0-center*profile["brightness"])/bandwidth)**2)
            for center, bandwidth, strength in zip(_VOWELS[vowel], (160, 240, 340), (1.0, .65, .28))))
            / harmonic**profile["tilt"] * exp(-harmonic*(.012+.055*softness))
            for harmonic in range(1, 15)))
    return weights


def tone_offset(tone: int, fraction: float) -> float:
    t = max(0.0, min(1.0, fraction))
    if tone == 1:
        return 1.1
    if tone == 2:
        return -1.7 + 3.6*t
    if tone == 3:
        return -.3-4.1*t if t < .55 else -2.555 + 5.3*(t-.55)
    if tone == 4:
        return 2.4-5.1*t
    return -.7*t


def _vowel(phoneme: str):
    final = phoneme
    for initial in _INITIALS:
        if phoneme.startswith(initial):
            final = phoneme[len(initial):]
            break
    vowels = [letter for letter in final if letter in _VOWELS]
    if not vowels:
        vowels = [letter for letter in phoneme if letter in _VOWELS] or ["u"]
    return vowels[0], vowels[-1]


def synthesize_plan(plan: SpeechPlan, *, cancel=None) -> SpeechClip | None:
    """Synthesize finite PCM16 with formants, breath and consonant onsets.

    The excitation is a harmonic glottal source. Parallel broad vowel formants
    shape its spectrum, and aspirated/plosive onsets add consonant character.
    Every syllable starts and ends at zero; the fixed soft limiter leaves headroom.
    """
    if cancel is not None and cancel.is_set():
        return None
    if not plan.units:
        return SpeechClip(b"", SAMPLE_RATE, 0.0, 0.0, 0.0, 0, plan.tone_coverage, plan.cache_key)
    try:
        import numpy as np
    except ImportError:
        np = None
    if _profile(plan).get("instrument"):
        return _synthesize_instrument(plan, np, cancel)
    if np is not None:
        return _synthesize_numpy(plan, np, cancel)
    profile = _profile(plan)
    output = array("h", [0] * int(.018*SAMPLE_RATE))
    reveal_points = [(0.0, 0.0)]
    energy = peak = 0.0
    seed = _seed(plan.cache_key)
    for unit_index, unit in enumerate(plan.units):
        if cancel is not None and cancel.is_set():
            return None
        count = max(1, int(unit.duration*SAMPLE_RATE))
        reveal_points.extend(((len(output)/SAMPLE_RATE, unit_index/len(plan.units)),
                              ((len(output)+count)/SAMPLE_RATE, (unit_index+1)/len(plan.units))))
        first, last = _vowel(unit.phoneme)
        # Rounded, nasal-like voiced onsets alternate with airy consonants.
        initial = next((part for part in _INITIALS if unit.phoneme.startswith(part)), "")
        hiss = initial in {"s", "sh", "x", "f", "h", "ch", "q", "z", "c"}
        plosive = initial in {"p", "b", "t", "d", "k", "g"}
        f0 = plan.base_pitch * (1.06 if plan.emotion in {"success", "excited"} else .95 if plan.emotion == "concerned" else 1)
        # Harmonic weights interpolate between vowel colors for diphthongs.
        weights = _harmonic_weights(first, last, f0, profile, plan.softness)
        normalizer = max(1.0, sum(max(a, b) for a, b in zip(*weights)))
        phase = 0.0
        phrase_fraction = unit_index/max(1, len(plan.units)-1)
        for index in range(count):
            if index % 1024 == 0 and cancel is not None and cancel.is_set():
                return None
            t = index/max(1, count-1)
            time_in_unit = index/SAMPLE_RATE
            stress_pitch = .8 if unit.stress > 1 else -.1
            contour = .65*tone_offset(unit.tone, t)+stress_pitch
            if plan.emotion == "question" and phrase_fraction > .65:
                contour += 3.6*(phrase_fraction-.65)/.35*t
            elif plan.emotion == "excited":
                contour += 1.2*sin(pi*t) + .8*sin(unit_index*1.7)
            elif plan.emotion == "concerned":
                contour -= 1.6*phrase_fraction + .4*t
            else:
                contour -= .65*phrase_fraction
            frequency = f0*2**(contour/12.0)*(1+.003*sin(time_in_unit*31+unit_index))
            phase += 2*pi*frequency/SAMPLE_RATE
            transition = t*t*(3-2*t)
            voiced = sum((a+(b-a)*transition)*sin(phase*(harmonic+1))
                         for harmonic, (a, b) in enumerate(zip(*weights))) / normalizer
            voiced = voiced*(1-profile["body"])+profile["body"]*sin(phase)
            # Deterministic noise is only an onset
            # or breath component; it never dominates the voiced vowel body.
            seed = (1664525*seed+1013904223) & 0xffffffff
            noise = ((seed >> 8)/8388607.5)-1
            onset = exp(-time_in_unit*(65 if plosive else 35))
            consonant = noise*onset*(.22 if hiss else .15 if plosive else .018)*profile["onset"]
            breath = noise*profile["breath"]*.10
            if initial in {"m", "n", "l"}:
                voiced = voiced*(1-.25*onset)+.12*onset*sin(phase)
            if profile["metallic"]:
                voiced = voiced*(1-profile["metallic"])+profile["metallic"]*sin(phase+.7*sin(phase*2.01))*.55
            attack = min(1.0, time_in_unit/profile["attack"])
            release = min(1.0, ((count-1-index)/SAMPLE_RATE)/profile["release"])
            envelope = sin(pi*.5*max(0, attack))**2*sin(pi*.5*max(0, release))**2
            amplitude = envelope*unit.stress*(voiced+consonant+breath)
            value = .64*tanh(amplitude*1.35)
            pcm = max(-32767, min(32767, round(value*32767)))
            output.append(pcm)
            energy += (pcm/32768.0)**2
            peak = max(peak, abs(pcm)/32768.0)
        output.extend([0]*int(unit.gap*SAMPLE_RATE))
    output.extend([0]*int(.025*SAMPLE_RATE))
    if sys.byteorder != "little":
        output.byteswap()
    duration = len(output)/SAMPLE_RATE
    return SpeechClip(output.tobytes(), SAMPLE_RATE, duration, peak, sqrt(energy/max(1, len(output))),
                      len(plan.units), plan.tone_coverage, plan.cache_key, tuple(reveal_points))


def _synthesize_numpy(plan, np, cancel):
    """Blender bundles numpy; array sin/filter work releases the Python GIL."""
    profile = _profile(plan)
    parts = [np.zeros(int(.018*SAMPLE_RATE), dtype=np.int16)]
    samples = len(parts[0])
    reveal_points = [(0.0, 0.0)]
    rng = np.random.default_rng(_seed(plan.cache_key))
    energy = peak = 0.0
    for unit_index, unit in enumerate(plan.units):
        if cancel is not None and cancel.is_set():
            return None
        count = max(1, int(unit.duration*SAMPLE_RATE))
        t = np.linspace(0.0, 1.0, count)
        times = np.arange(count)/SAMPLE_RATE
        first, last = _vowel(unit.phoneme)
        initial = next((part for part in _INITIALS if unit.phoneme.startswith(part)), "")
        hiss = initial in {"s", "sh", "x", "f", "h", "ch", "q", "z", "c"}
        plosive = initial in {"p", "b", "t", "d", "k", "g"}
        f0 = plan.base_pitch * (1.06 if plan.emotion in {"success", "excited"} else .95 if plan.emotion == "concerned" else 1)
        if unit.tone == 1:
            contour = np.full(count, 1.1)
        elif unit.tone == 2:
            contour = -1.7+3.6*t
        elif unit.tone == 3:
            contour = np.where(t < .55, -.3-4.1*t, -2.555+5.3*(t-.55))
        elif unit.tone == 4:
            contour = 2.4-5.1*t
        else:
            contour = -.7*t
        contour = contour*.65+(.8 if unit.stress > 1 else -.1)
        fraction = unit_index/max(1, len(plan.units)-1)
        if plan.emotion == "question" and fraction > .65:
            contour += 3.6*(fraction-.65)/.35*t
        elif plan.emotion == "excited":
            contour += 1.2*np.sin(pi*t)+.8*sin(unit_index*1.7)
        elif plan.emotion == "concerned":
            contour -= 1.6*fraction+.4*t
        else:
            contour -= .65*fraction
        frequency = f0*np.power(2.0, contour/12)*(1+.003*np.sin(times*31+unit_index))
        phase = np.cumsum(frequency)*(2*pi/SAMPLE_RATE)
        weights = _harmonic_weights(first, last, f0, profile, plan.softness)
        normalizer = max(1.0, sum(max(a, b) for a, b in zip(*weights)))
        transition = t*t*(3-2*t)
        voiced = np.zeros(count)
        for harmonic, (a, b) in enumerate(zip(*weights), 1):
            voiced += (a+(b-a)*transition)*np.sin(phase*harmonic)/normalizer
        voiced = voiced*(1-profile["body"])+profile["body"]*np.sin(phase)
        noise = rng.uniform(-1.0, 1.0, count)
        onset = np.exp(-times*(65 if plosive else 35))
        consonant = noise*onset*(.22 if hiss else .15 if plosive else .018)*profile["onset"]
        if initial in {"m", "n", "l"}:
            voiced = voiced*(1-.25*onset)+.12*onset*np.sin(phase)
        if profile["metallic"]:
            voiced = voiced*(1-profile["metallic"])+profile["metallic"]*np.sin(phase+.7*np.sin(phase*2.01))*.55
        envelope = np.sin(pi*.5*np.clip(times/profile["attack"], 0, 1))**2 * np.sin(pi*.5*np.clip(times[::-1]/profile["release"], 0, 1))**2
        values = .64*np.tanh(envelope*unit.stress*(voiced+consonant+noise*profile["breath"]*.10)*1.35)
        pcm = np.rint(values*32767).astype("<i2")
        peak = max(peak, float(np.max(np.abs(values))))
        energy += float(np.dot(values, values))
        reveal_points.extend(((samples/SAMPLE_RATE, unit_index/len(plan.units)),
                              ((samples+count)/SAMPLE_RATE, (unit_index+1)/len(plan.units))))
        gap = np.zeros(int(unit.gap*SAMPLE_RATE), dtype=np.int16)
        parts.extend((pcm, gap))
        samples += len(pcm)+len(gap)
    parts.append(np.zeros(int(.025*SAMPLE_RATE), dtype=np.int16))
    pcm = np.concatenate(parts).astype("<i2", copy=False)
    return SpeechClip(pcm.tobytes(), SAMPLE_RATE, len(pcm)/SAMPLE_RATE, peak, sqrt(energy/max(1, len(pcm))),
                      len(plan.units), plan.tone_coverage, plan.cache_key, tuple(reveal_points))


def _instrument_partials(profile, softness):
    if profile["instrument"] == "wood":
        raw = ((1.0, .92, 4.6), (2.756, .25, 12.0), (5.404, .10, 22.0))
    else:
        raw = tuple((float(h), abs(sin(pi*.22*h))/h**1.15, 2.8+.5*h) for h in range(1, 10))
    return tuple((ratio, amplitude*exp(-(ratio-1)*(.12+.25*softness)), decay*(.8+.35*softness))
                 for ratio, amplitude, decay in raw)


def _synthesize_instrument(plan, np, cancel):
    """Damped wooden-bar or plucked-string gestures, with no sampled assets."""
    profile = _profile(plan)
    partials = _instrument_partials(profile, plan.softness)
    normalizer = max(1.0, sum(amplitude for _, amplitude, _ in partials))
    output = array("h", [0]*int(.018*SAMPLE_RATE))
    reveal_points = [(0.0, 0.0)]
    total_syllables = sum(unit.syllables for unit in plan.units)
    revealed = 0
    energy = peak = 0.0
    for unit_index, unit in enumerate(plan.units):
        if cancel is not None and cancel.is_set():
            return None
        count = max(1, int(unit.duration*SAMPLE_RATE))
        frequency = plan.base_pitch*2**(unit.note_offset/12.0)
        attack, release = .003+.014*plan.softness, .022+.012*plan.softness
        reveal_points.extend(((len(output)/SAMPLE_RATE, revealed/total_syllables),
                              ((len(output)+count)/SAMPLE_RATE, (revealed+unit.syllables)/total_syllables)))
        revealed += unit.syllables
        if np is not None:
            times = np.arange(count)/SAMPLE_RATE
            values = np.zeros(count)
            for ratio, amplitude, decay in partials:
                values += amplitude*np.sin(2*pi*frequency*ratio*times)*np.exp(-decay*times)
            envelope = np.sin(pi*.5*np.clip(times/attack, 0, 1))**2*np.sin(pi*.5*np.clip(times[::-1]/release, 0, 1))**2
            values = .64*np.tanh(envelope*unit.stress*values*1.5/normalizer)
            pcm = np.rint(values*32767).astype("<i2")
            peak = max(peak, float(np.max(np.abs(values))))
            energy += float(np.dot(values, values))
            # array.frombytes takes native endian, then the final output converts.
            chunk = array("h")
            chunk.frombytes(pcm.tobytes())
            if sys.byteorder != "little":
                chunk.byteswap()
            output.extend(chunk)
        else:
            for index in range(count):
                if index % 1024 == 0 and cancel is not None and cancel.is_set():
                    return None
                at = index/SAMPLE_RATE
                value = sum(amplitude*sin(2*pi*frequency*ratio*at)*exp(-decay*at)
                            for ratio, amplitude, decay in partials)
                envelope = sin(pi*.5*min(1.0, at/attack))**2*sin(pi*.5*min(1.0, (count-1-index)/SAMPLE_RATE/release))**2
                value = .64*tanh(envelope*unit.stress*value*1.5/normalizer)
                output.append(round(value*32767))
                peak = max(peak, abs(value))
                energy += value*value
        output.extend([0]*int(unit.gap*SAMPLE_RATE))
    output.extend([0]*int(.025*SAMPLE_RATE))
    if sys.byteorder != "little":
        output.byteswap()
    return SpeechClip(output.tobytes(), SAMPLE_RATE, len(output)/SAMPLE_RATE, peak,
                      sqrt(energy/max(1, len(output))), total_syllables, plan.tone_coverage,
                      plan.cache_key, tuple(reveal_points))


def synthesize_completion(*, voice="SOFT", softness=.5, role_key="completion", cancel=None):
    return synthesize_plan(plan_completion(voice=voice, softness=softness, role_key=role_key), cancel=cancel)


def synthesize_speech(text: str, *, role_key="default", voice="SOFT", mode="SHORT", emotion="neutral", max_duration=None, softness=.5, cancel=None):
    return synthesize_plan(plan_speech(text, role_key=role_key, voice=voice, mode=mode,
                                    emotion=emotion, max_duration=max_duration, softness=softness), cancel=cancel)
