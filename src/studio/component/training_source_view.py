"""Compact tutorial-source controls sharing the native training surfaces."""
from __future__ import annotations

from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ..gui.training_journey_layout import JourneyMediaView

if TYPE_CHECKING:
    from .training_journey import JourneyController


def draw_source_controls(journey: JourneyController, unit: float) -> None:
    # The training view calls this module; delayed access avoids an import cycle.
    from .training_journey_view import _text, _button, _text_action, _record, _gap, _media_overlay, _dropdown
    _gap(unit, 10)
    if _text_action(journey, 'source:expand', 'Tutorial source (optional)', unit):
        journey._source_details_open = not journey._source_details_open
    if not journey._source_details_open:
        if journey._lesson_source:
            _text(journey, journey._lesson_source.title, unit, size=12, muted=True)
        return
    busy = journey.source_busy or journey._planner.busy
    imgui.begin_disabled(busy)
    try:
        imgui.set_next_item_width(-1.)
        changed, text = imgui.input_text_with_hint('##training-source-url', _T('Paste a Bilibili video link'), journey._source_input)
        _record(journey, 'source:url')
        if changed:
            journey._source_input = text[:2000]
        if _button(journey, 'source:read', 'Read video source', unit, enabled=bool(journey._source_input.strip())):
            journey.read_training_link()
        imgui.same_line()
        if _text_action(journey, 'source:file', 'Import video or subtitles', unit):
            journey._request(journey.choose_training_source_file)
        changed, mode = _dropdown(journey, 'source:mode', journey._source_mode,
                                  (('follow', 'Follow this tutorial'), ('adapt', 'Apply its method to my goal')), unit)
        if changed:
            journey._source_mode = mode
            journey._invalidate_source_route()
        source = journey._lesson_source
        if source:
            _text(journey, source.title, unit, size=16, font=journey.app.font_manager.bold_font)
            frames = journey._lesson_video.frames if journey._lesson_video else ()
            media = tuple(JourneyMediaView(str(frame.path), f'{int(frame.time)//60:02d}:{int(frame.time)%60:02d}', 'file', caption='Sampled video frame') for frame in frames)
            if not media and source.cover_path:
                media = (JourneyMediaView(source.cover_path, 'Source cover', 'file', caption='Cover only; not video evidence'),)
            if media:
                width = max(1., imgui.get_content_region_avail()[0])
                x, y = imgui.get_cursor_screen_pos()
                height = min(180 * unit, width * .5)
                _media_overlay(journey, media, (x, y, width, height), unit)
                imgui.dummy((width, height))
            labels = {'metadata': 'Page information only', 'subtitles': 'Subtitles available',
                      'text': 'Supplied notes', 'video': 'Local video ready for sampling'}
            _text(journey, labels.get(source.evidence_kind, source.evidence_kind), unit, size=12, muted=True)
            if source.notice:
                for notice in source.notice.splitlines():
                    _text(journey, notice, unit, size=12, muted=True)
            if len(source.parts) > 1:
                changed, part = _dropdown(journey, 'source:part', str(source.part),
                    tuple((str(part.index), f'P{part.index} · {part.title}') for part in source.parts), unit)
                if changed:
                    journey.read_training_link(part=int(part))
            _text(journey, 'Choose a short segment (seconds)', unit, size=12, muted=True)
            imgui.set_next_item_width(125 * unit)
            changed_start, start = imgui.input_float('##source-start', journey._source_start, format='%.0f')
            _record(journey, 'source:start')
            imgui.same_line()
            imgui.text('—')
            imgui.same_line()
            imgui.set_next_item_width(125 * unit)
            changed_end, end = imgui.input_float('##source-end', journey._source_end, format='%.0f')
            _record(journey, 'source:end')
            if changed_start or changed_end:
                journey.update_source_range(start, end)
            if source.video_path or source.kind == 'bilibili':
                if _button(journey, 'source:frames', 'Prepare keyframes', unit):
                    journey.analyze_training_video()
                _text(journey, 'Only these sampled frames will be sent when you create the lesson.', unit, size=11, muted=True)
            if source.cues:
                _text(journey, f'{len(source.cues)} ' + _T('subtitle segments'), unit, size=12, muted=True)
            if _text_action(journey, 'source:clear', 'Remove tutorial source', unit):
                journey._request(journey.clear_training_source)
        changed, text = imgui.input_text_multiline('##source-notes', journey._source_notes, (-1., 60 * unit), imgui.InputTextFlags.WORD_WRAP)
        _record(journey, 'source:notes')
        if changed:
            journey._source_notes = text[:26000]
        if _text_action(journey, 'source:use-notes', 'Use pasted subtitles or notes', unit, enabled=bool(journey._source_notes.strip())):
            journey.add_training_notes()
        if _text_action(journey, 'source:asr-expand', 'Local transcription settings', unit):
            journey._source_asr_open = not journey._source_asr_open
        if journey._source_asr_open:
            _text(journey, 'Use your installed FFmpeg and whisper.cpp model.', unit, size=12, muted=True)
            settings = journey._transcription_settings
            for key, label in (('ffmpeg', 'FFmpeg executable'), ('executable', 'whisper.cpp executable'), ('model', 'Local speech model')):
                imgui.set_next_item_width(-1.)
                value = {'ffmpeg': settings.ffmpeg, 'executable': settings.executable, 'model': settings.model}[key]
                changed, text = imgui.input_text_with_hint('##source-asr-' + key, _T(label), value)
                _record(journey, 'source:asr:' + key)
                if changed:
                    settings = replace(settings, **{key: text})
                    journey._transcription_settings = settings
            if _button(journey, 'source:transcribe', 'Transcribe selected segment locally', unit,
                       enabled=bool(source and source.video_path and settings.ffmpeg and settings.executable and settings.model)):
                journey.transcribe_training_video()
    finally:
        imgui.end_disabled()
    if journey.source_busy:
        labels = {'reading': 'Reading tutorial source…', 'sampling': 'Preparing video keyframes…', 'transcribing': 'Transcribing the selected clip…'}
        _text(journey, _T(labels.get(journey._source_phase, 'Reading tutorial source…')) + f' {int(monotonic()-journey._source_started)}s', unit, size=13)
        if _text_action(journey, 'source:cancel', 'Cancel', unit):
            journey.cancel_source_request()
    elif journey._source_phase == 'cancelled':
        _text(journey, 'Source reading cancelled. Existing material is preserved.', unit, size=12, muted=True)
    if journey._source_error:
        _text(journey, journey._source_error, unit, color=(1., .5, .6, 1.))
