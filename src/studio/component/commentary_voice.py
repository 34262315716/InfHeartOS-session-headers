"""Presentation-owned voice policy; audio never controls the underlying task."""
from __future__ import annotations

from collections import deque
from uuid import uuid4

from ..gui import feedback_policy


class CommentaryVoice:
    def __init__(self, player, *, preview_visible=lambda: False, media_playing=lambda: False,
                 profile_resolver=None):
        self.player = player
        self._preview_visible, self._media_playing = preview_visible, media_playing
        self._seen = self._active = None
        self._text = ""
        self._follow_audio = False
        self._last_voice = float("-inf")
        self._heard_runs = deque(maxlen=256)
        self._preview = False
        self._preview_serial = 0
        self._preview_owner = uuid4().hex
        self._preferences = None
        self._profile_resolver = profile_resolver
        self._completion_candidate = None
        self._completed_runs = deque(maxlen=256)
        self._audio_ids = ()
        self._feedback_owner = "commentary:" + self._preview_owner
        feedback_policy.register_stopper(self._feedback_owner, self._stop_feedback)

    @property
    def debug(self):
        value = dict(self.player.debug_snapshot)
        value.update(preview=self._preview, follow_audio=self._follow_audio)
        return value

    def prepare_line(self, cue, text, preferences, now):
        self._preferences = preferences
        identity = (cue.task_key, cue.created_at, cue.replayed, text)
        if identity == self._seen or self._preview:
            return
        self.player.stop()
        self._seen, self._active = identity, identity
        self._text, self._follow_audio = text, False
        self._completion_candidate = cue if getattr(cue, "outcome", "") == "success" and not cue.replayed else None
        audio_id = cue.task_key + ":" + repr(cue.event_id)
        if cue.replayed:
            audio_id += ":replay:" + str(cue.created_at)
        self._audio_ids = (audio_id, "completion:" + cue.task_key)
        if self._completion_candidate is not None and not feedback_policy.allowed("completion"):
            feedback_policy.claim_event("completion:" + cue.task_key)
            self._completed_runs.append(cue.task_key)
            self._completion_candidate = None
        mode = getattr(preferences, "activity_narration_sound_mode", "SHORT")
        volume = float(getattr(preferences, "activity_narration_volume", .25))
        if not feedback_policy.allowed("speech") or mode == "OFF" or volume <= 0:
            feedback_policy.claim_event("speech:" + audio_id)
            return
        first = cue.task_key not in self._heard_runs
        if first:
            self._heard_runs.append(cue.task_key)
        important = first or cue.priority < 2
        frequency = getattr(preferences, "activity_narration_sound_frequency", "STANDARD")
        if not cue.replayed:
            if frequency == "KEY" and not important:
                return
            if frequency == "STANDARD" and not important and now-self._last_voice < 6.0:
                return
        remaining = 9.0 if getattr(cue, "outcome", "") == "success" else max(0.0, cue.expires_at-now-.25)
        if remaining < .6:
            return
        role = str(getattr(cue, "role_id", "") or "__default__")
        voice, soft = (self._profile_resolver(cue, preferences) if self._profile_resolver else
                       (getattr(preferences, "activity_narration_voice", "AUTO"),
                        getattr(preferences, "activity_narration_softness", .5)))
        if not feedback_policy.claim_event("speech:" + audio_id):
            return
        accepted = self.player.speak(text, cue_id=audio_id, role_key=role,
                          voice=voice, softness=soft,
                          mode=mode, emotion=getattr(cue, "emotion", "CALM"),
                          volume=volume, max_duration=remaining)
        if accepted is False:
            feedback_policy.release_event("speech:" + audio_id)
            return
        self._follow_audio = mode == "FULL"
        self._last_voice = now

    def reveal_fraction(self):
        if not self._follow_audio:
            return 1.0
        state = self.player.debug_snapshot
        if state.get("error") or state.get("state") in {"idle", "stopped", "finished", "closed", "error"}:
            return 1.0
        return max(0.0, min(1.0, float(state.get("reveal_fraction", 0.0))))

    def presentation_audio_state(self):
        shared = getattr(self.player, 'shared_state', None)
        return shared(self._audio_ids) if callable(shared) and self._audio_ids else self.player.debug_snapshot.get('state', 'finished')

    def finish_frame(self, *, visible, preferences, now):
        self._preferences = preferences
        if self._preview:
            if not self._preview_visible():
                self.stop()
                return
        elif not visible:
            self.stop()
            return
        elif not feedback_policy.allowed(
                "completion" if self.player.debug_snapshot.get("kind") == "completion" else "speech"):
            self.player.stop()
            self._follow_audio = False
        elif (getattr(preferences, "activity_narration_sound_mode", "SHORT") == "OFF"
              or float(getattr(preferences, "activity_narration_volume", .25)) <= 0):
            if self.player.debug_snapshot.get("kind") != "completion":
                self.player.stop()
                self._follow_audio = False
        if not self._preview:
            if (self.player.debug_snapshot.get("kind") == "completion"
                    and (not getattr(preferences, "activity_narration_completion_sound", False)
                         or getattr(preferences, "activity_narration_completion_volume", .2) <= 0)):
                self.player.stop()
        self.player.tick(visible=True, media_playing=self._media_playing(),
                         volume=float(getattr(preferences, "activity_narration_volume", .25)),
                         completion_volume=float(getattr(preferences, "activity_narration_completion_volume", .2)), now=now)
        if not self._preview:
            self._maybe_completion(preferences)

    def _maybe_completion(self, preferences):
        cue = self._completion_candidate
        if cue is None or cue.task_key in self._completed_runs:
            return
        if not feedback_policy.allowed("completion"):
            feedback_policy.claim_event("completion:" + cue.task_key)
            self._completed_runs.append(cue.task_key)
            self._completion_candidate = None
            return
        if (not getattr(preferences, "activity_narration_completion_sound", False)
                or getattr(preferences, "activity_narration_completion_volume", .2) <= 0):
            return
        if self.player.debug_snapshot.get("state") in {"pending", "preparing", "playing", "ducked"}:
            return
        event_key = "completion:" + cue.task_key
        if not feedback_policy.claim_event(event_key):
            self._completed_runs.append(cue.task_key)
            self._completion_candidate = None
            return
        accepted = self.player.play_completion(cue_id=event_key,
            volume=float(getattr(preferences, "activity_narration_completion_volume", .2)),
            softness=getattr(preferences, "activity_narration_softness", .5))
        if accepted:
            self._completed_runs.append(cue.task_key)
            self._follow_audio = False
        else:
            feedback_policy.release_event(event_key)

    def preview(self, voice, text, preferences, *, emotion="CURIOUS", role_key="InfHeartOS preview"):
        self.stop()
        self._preferences = preferences
        self._preview = True
        self._preview_serial += 1
        self.player.speak(text, cue_id="preview:" + self._preview_owner + ":" + str(self._preview_serial),
                          role_key=role_key, voice=voice, mode="FULL", emotion=emotion,
                          softness=getattr(preferences, "activity_narration_softness", .5),
                          volume=float(getattr(preferences, "activity_narration_volume", .25)),
                          max_duration=4.0)

    def stop(self):
        self.player.stop()
        self._follow_audio = self._preview = False
        self._active = None
        self._completion_candidate = None
        self._audio_ids = ()

    def _stop_feedback(self) -> None:
        """Discard pending feedback globally before invalidating its worker."""
        cue = self._completion_candidate
        if cue is not None:
            feedback_policy.claim_event("completion:" + cue.task_key)
            self._completed_runs.append(cue.task_key)
        self.stop()

    def close(self):
        self.stop()
        feedback_policy.unregister_stopper(self._feedback_owner)
        self.player.close()
        self._heard_runs.clear()
        self._completed_runs.clear()
