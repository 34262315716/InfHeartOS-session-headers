"""Host-owned tutorial sources, bounded background jobs and persisted citations."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
import json
import hashlib
import math
import shutil
from pathlib import Path
from threading import Event
from time import monotonic
from typing import TYPE_CHECKING, Callable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import bpy

from ...i18n import _T
from ...logger import logger
from ..agent import project_context
from ..training.capabilities import JsonValue, valid_id
from ..training.lesson_sources import LessonSource, identify_source, source_from_payload, source_to_payload, select_source_range
from ..training.source_reader import LessonSourceReader
from ..training.video_evidence import VideoEvidence, extract_evidence
from ..training.transcription import TranscriptionSettings, transcribe_clip

if TYPE_CHECKING:
    from .training_journey import JourneyController


@dataclass(frozen=True)
class SourceJobResult:
    source: LessonSource
    video: VideoEvidence | None = None


def _check_saved_evidence(payload: dict, directory: Path) -> None:
    evidence = payload.get('source_evidence')
    if not isinstance(evidence, dict):
        raise ValueError('Invalid saved source evidence')
    for field in ('title', 'url'):
        if not isinstance(evidence.get(field, ''), str):
            raise ValueError('Invalid saved source label')
    cues, frames = evidence.get('cues', []), payload.get('image_frames', [])
    if not isinstance(cues, list) or len(cues) > 1000 or not isinstance(frames, list) or len(frames) > 6:
        raise ValueError('Invalid saved source rows')
    for row in cues + frames:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str):
            raise ValueError('Invalid saved source reference')
        key = 'start' if row in cues else 'time'
        timestamp = row.get(key)
        if type(timestamp) not in {int, float} or not math.isfinite(timestamp) or not 0 <= timestamp <= 14400:
            raise ValueError('Invalid saved source time')
    for cue in cues:
        if not isinstance(cue.get('text'), str) or len(cue['text']) > 4000:
            raise ValueError('Invalid saved source text')
    for frame in frames:
        if not isinstance(frame.get('path'), str) or not Path(frame['path']).resolve().is_relative_to(directory.resolve()):
            raise ValueError('Invalid saved source image')


class TrainingJourneySources:
    def _init_learning_sources(self: JourneyController) -> None:
        self._lesson_source: LessonSource | None = None
        self._lesson_video: VideoEvidence | None = None
        self._source_input = ''
        self._source_notes = ''
        self._source_mode = 'follow'
        self._source_start = 0.
        self._source_end = 120.
        self._source_part = 1
        self._source_phase = 'idle'
        self._source_error = ''
        self._source_started = 0.
        self._source_future: Future[SourceJobResult] | None = None
        self._source_pool: ThreadPoolExecutor | None = None
        self._source_cancel = Event()
        self._source_epoch = project_context.snapshot()[0]
        self._source_picker = ''
        self._source_details_open = False
        self._source_asr_open = False
        self._transcription_settings = TranscriptionSettings()
        self._course_source_cache: dict[str, dict] = {}
        self._source_directory = self.store.directory / 'lesson_sources'
        self._source_reader = LessonSourceReader(self._source_directory)
        path = self._source_directory / 'draft.json'
        try:
            if path.is_file() and path.stat().st_size < 2 * 1024 * 1024:
                draft = json.loads(path.read_text())
                if not isinstance(draft, dict):
                    raise ValueError('Invalid source draft')
                self._source_input = str(draft.get('input', ''))[:2000]
                self._source_mode = 'adapt' if draft.get('mode') == 'adapt' else 'follow'
                settings = draft.get('transcription', {})
                if isinstance(settings, dict):
                    self._transcription_settings = TranscriptionSettings(**{key: str(settings.get(key, '')) for key in ('ffmpeg', 'executable', 'model')})
                if isinstance(draft.get('source'), dict):
                    self._lesson_source = source_from_payload(draft['source'])
                start, end = draft.get('start', 0.), draft.get('end', 120.)
                if type(start) in {float, int} and type(end) in {float, int} and math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= start + 600:
                    self._source_start, self._source_end = start, end
                if self._lesson_source and self._lesson_source.duration:
                    self._source_end = min(self._source_end, self._lesson_source.duration)
                    if self._source_start >= self._source_end:
                        self._source_start = 0.
        except (OSError, ValueError, TypeError) as exc:
            self._source_error = 'Saved tutorial source is unavailable; import it again'
            logger.warning('Training source draft could not be read: %s', type(exc).__name__)

    @property
    def source_busy(self: JourneyController) -> bool:
        return self._source_future is not None

    def _save_source_draft(self: JourneyController) -> None:
        self._source_directory.mkdir(parents=True, exist_ok=True)
        payload = {'input': self._source_input, 'mode': self._source_mode,
                   'start': self._source_start, 'end': self._source_end,
                   'transcription': asdict(self._transcription_settings),
                   'source': source_to_payload(self._lesson_source) if self._lesson_source else None}
        path = self._source_directory / 'draft.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        temporary.replace(path)

    def _invalidate_source_route(self: JourneyController) -> None:
        self._cancel_planning()
        self._goal_revision += 1
        self._route = None
        self._planning_notice = self._planning_error = ''
        self._planning_phase = self.error = ''

    def _start_source_job(self: JourneyController, phase: str, action: Callable[[Event], SourceJobResult]) -> None:
        if self.source_busy or self._closed:
            return
        self._invalidate_source_route()
        self._source_error = ''
        self._source_phase = phase
        self._source_started = monotonic()
        self._source_epoch = project_context.snapshot()[0]
        self._source_cancel = Event()
        if self._source_pool is None:
            self._source_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='InfHeartOSLessonSource')
        self._source_future = self._source_pool.submit(action, self._source_cancel)

    def cancel_source_request(self: JourneyController) -> None:
        self._source_cancel.set()
        if self._source_future is not None:
            self._source_future.cancel()
            self._source_future = None
        # Retain one worker: a cancelled HTTP request must finish before another
        # starts, so repeated cancel/retry cannot create unbounded threads.
        self._source_phase = 'cancelled'

    def _poll_learning_sources(self: JourneyController) -> None:
        if self._source_epoch != project_context.snapshot()[0]:
            self.cancel_source_request()
            self._source_epoch = project_context.snapshot()[0]
        future = self._source_future
        if future is None or not future.done():
            return
        self._source_future = None
        try:
            result = future.result()
            if self._source_cancel.is_set():
                return
            self._lesson_source, self._lesson_video = result.source, result.video
            self._source_phase = 'complete'
            self._source_part = result.source.part
            if result.source.duration > 0:
                self._source_end = min(self._source_end, result.source.duration)
            if self._source_end <= self._source_start:
                self._source_start, self._source_end = 0., min(120., result.source.duration or 120.)
            self._save_source_draft()
        except Exception as exc:
            self._source_phase = 'error'
            self._source_error = str(exc)[:600]
            logger.warning('Training source %s failed: %s', self._source_phase, type(exc).__name__)
        self.app._tag_host_redraw()

    def read_training_link(self: JourneyController, *, part: int | None = None) -> None:
        url = self._source_input.strip()
        self._start_source_job('reading', lambda cancel: SourceJobResult(self._source_reader.read_url(url, part=part, cancel=cancel)))

    def add_training_notes(self: JourneyController) -> None:
        text = self._source_notes
        original = self._lesson_source
        def read(cancel: Event) -> SourceJobResult:
            if cancel.is_set():
                raise ValueError('Source reading was cancelled')
            notes = self._source_reader.read_text(text, title='Tutorial notes')
            return SourceJobResult(notes if original is None else identify_source(replace(notes,
                kind=original.kind, title=original.title, url=original.url, cover_path=original.cover_path,
                duration=original.duration,
                video_path=original.video_path, parts=original.parts, part=original.part,
                notice='Lesson based on supplied notes; video contents were not inferred')))
        self._start_source_job('reading', read)

    def import_training_source(self: JourneyController, path: str) -> None:
        original = self._lesson_source
        def read(cancel: Event) -> SourceJobResult:
            source = self._source_reader.read_file(Path(path), cancel=cancel)
            if original and source.evidence_kind == 'subtitles':
                if original.duration and source.duration > original.duration + .1:
                    raise ValueError('Imported subtitles extend beyond the source video')
                source = identify_source(replace(source, kind=original.kind, title=original.title, url=original.url, cover_path=original.cover_path,
                                 duration=original.duration or source.duration,
                                 video_path=original.video_path, parts=original.parts, part=original.part,
                                 notice='Lesson based on imported subtitles'))
            return SourceJobResult(source)
        self._start_source_job('reading', read)

    def choose_training_source_file(self: JourneyController) -> None:
        # ops imports the Studio host, so the file-picker registry is loaded lazily.
        from ..ops import FileCallbackRegistry
        self._clear_source_picker()
        epoch = project_context.snapshot()[0]
        def selected(path: str) -> None:
            self._clear_source_picker()
            if not self._closed and epoch == project_context.snapshot()[0]:
                self._request(lambda: self.import_training_source(path))
        self._source_picker = FileCallbackRegistry.register_callback(selected)
        try:
            bpy.ops.bas.file_importer('INVOKE_DEFAULT', callback_id=self._source_picker,
                filter_glob='*.srt;*.vtt;*.txt;*.md;*.json;*.mp4')
        except Exception:
            self._clear_source_picker()
            raise

    def _clear_source_picker(self: JourneyController) -> None:
        if self._source_picker:
            # Registry owns an ops/Studio cycle.
            from ..ops import FileCallbackRegistry
            FileCallbackRegistry.unregister_callback(self._source_picker)
            self._source_picker = ''

    def clear_training_source(self: JourneyController) -> None:
        self.cancel_source_request()
        self._lesson_source = self._lesson_video = None
        self._source_error = ''
        self._source_phase = 'idle'
        self._invalidate_source_route()
        self._save_source_draft()

    def update_source_range(self: JourneyController, start: float, end: float) -> None:
        if not math.isfinite(start) or not math.isfinite(end):
            self._source_error = 'Choose a tutorial segment of at most ten minutes'
            return
        self._source_start, self._source_end = max(0., start), max(0., end)
        self._lesson_video = None
        self._invalidate_source_route()

    def analyze_training_video(self: JourneyController) -> None:
        source = self._lesson_source
        if source is None:
            return
        start, end, blender_path = self._source_start, self._source_end, bpy.app.binary_path
        directory = self._source_directory / 'frames'
        def analyze(cancel: Event) -> SourceJobResult:
            local = source if source.video_path else self._source_reader.download_video(source, cancel=cancel)
            if not local.video_path:
                return SourceJobResult(local)
            evidence = extract_evidence(Path(local.video_path), directory, start=start, end=end,
                                       cancel=cancel, max_frames=6, blender_path=blender_path)
            return SourceJobResult(local, evidence)
        self._start_source_job('sampling', analyze)

    def transcribe_training_video(self: JourneyController) -> None:
        source, settings = self._lesson_source, self._transcription_settings
        if source is None or not source.video_path:
            self._source_error = 'Import or retrieve the video before local transcription'
            return
        start, end = self._source_start, self._source_end
        directory = self._source_directory / 'transcripts' / uuid4().hex
        def transcribe(cancel: Event) -> SourceJobResult:
            result = transcribe_clip(Path(source.video_path), directory, settings, start=start, end=end, cancel=cancel)
            subtitles = self._source_reader.read_file(result, cancel=cancel)
            cues = tuple(replace(cue, start=cue.start + start, end=cue.end + start) for cue in subtitles.cues)
            return SourceJobResult(identify_source(replace(subtitles, kind=source.kind, title=source.title, url=source.url, duration=max(source.duration, end),
                cues=cues, video_path=source.video_path, cover_path=source.cover_path,
                parts=source.parts, part=source.part,
                notice='Subtitles transcribed locally; review them before creating a lesson')))
        self._start_source_job('transcribing', transcribe)

    def _training_source_context(self: JourneyController) -> dict[str, JsonValue]:
        if self.source_busy:
            raise ValueError('Wait for the tutorial source to finish reading')
        source = self._lesson_source
        if source is None:
            if 'bilibili.com/' in self._goal_text or 'b23.tv/' in self._goal_text:
                raise ValueError('Add the video link in Tutorial source and read its content first')
            return {}
        if not 0 <= self._source_start < self._source_end or self._source_end - self._source_start > 600:
            raise ValueError('Choose a tutorial segment of at most ten minutes')
        frames = self._lesson_video.frames if self._lesson_video else ()
        ranged = source
        if frames and source.evidence_kind == 'subtitles' and not any(
                cue.end > self._source_start and cue.start < self._source_end for cue in source.cues):
            ranged = identify_source(replace(source, cues=(), evidence_kind='metadata'))
        selected = ranged if ranged.evidence_kind == 'text' else select_source_range(ranged, self._source_start, self._source_end)
        if not selected.cues and not frames:
            raise ValueError('Only source information is available. Add subtitles, notes or analyze frames first')
        cues = [asdict(cue) for cue in selected.cues]
        if len(json.dumps(cues, ensure_ascii=False)) > 26000:
            raise ValueError('This segment contains too much text; select a shorter range')
        evidence = {'id': selected.id, 'title': selected.title, 'url': selected.url,
            'evidence_kind': 'subtitles_and_frames' if cues and frames else 'frames' if frames else selected.evidence_kind,
            'range_start': self._source_start, 'range_end': self._source_end, 'mode': self._source_mode,
            'cues': cues, 'frames': [{'id': frame.id, 'time': frame.time, 'sha256': frame.sha256} for frame in frames]}
        return {'source_evidence': evidence, 'image_frames': [asdict(frame) for frame in frames]}

    def _persist_training_source_result(self: JourneyController, course_id: str, context: dict[str, JsonValue]) -> None:
        if not valid_id(course_id):
            raise ValueError('Invalid course source identity')
        if not context.get('source_evidence'):
            return
        self._source_directory.mkdir(parents=True, exist_ok=True)
        payload = json.loads(json.dumps(context))
        if payload.get('image_frames'):
            asset_directory = self._source_directory / 'courses' / course_id
            asset_directory.mkdir(parents=True, exist_ok=True)
            for frame in payload['image_frames']:
                path = Path(frame['path'])
                if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
                    raise ValueError('A tutorial frame is unavailable; analyze the source again')
                if hashlib.sha256(path.read_bytes()).hexdigest() != frame['sha256']:
                    raise ValueError('A tutorial frame changed before the lesson was saved')
                destination = asset_directory / (frame['sha256'] + '.png')
                shutil.copyfile(path, destination)
                frame['path'] = str(destination)
        if self._lesson_source:
            payload['source_record'] = source_to_payload(self._lesson_source)
        path = self._source_directory / (course_id + '.json')
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        temporary.replace(path)
        self._course_source_cache[course_id] = payload

    def _course_source(self: JourneyController, course_id: str) -> dict:
        if course_id not in self._course_source_cache:
            payload = {}
            if valid_id(course_id):
                path = self._source_directory / (course_id + '.json')
                try:
                    if path.is_file() and path.stat().st_size <= 2 * 1024 * 1024:
                        value = json.loads(path.read_text())
                        if isinstance(value, dict):
                            _check_saved_evidence(value, self._source_directory / 'courses' / course_id)
                            payload = value
                except (OSError, ValueError, TypeError):
                    pass
            self._course_source_cache[course_id] = payload
        return self._course_source_cache[course_id]

    def _training_course_source_context(self: JourneyController, course_id: str) -> dict[str, JsonValue]:
        payload = self._course_source(course_id)
        return {key: payload[key] for key in ('source_evidence', 'image_frames') if key in payload}

    def lesson_step_source(self: JourneyController) -> tuple[str, str, str, str]:
        if self.step is None or self.attempt is None:
            return '', '', '', ''
        payload = self._course_source(self.attempt.course_id)
        evidence = payload.get('source_evidence', {})
        references = set(self.step.source_refs)
        cues = [row for row in evidence.get('cues', []) if row.get('id') in references]
        frames = [row for row in payload.get('image_frames', []) if row.get('id') in references]
        times = [row['start'] for row in cues] + [row['time'] for row in frames]
        if not times:
            return '', '', '', ''
        timestamp = min(times)
        label = str(evidence.get('title', 'Tutorial')) + f' · {int(timestamp)//60:02d}:{int(timestamp)%60:02d}'
        image = str(frames[0].get('path', '')) if frames else ''
        if not image and payload.get('image_frames'):
            nearest = min(payload['image_frames'], key=lambda row: abs(float(row['time']) - timestamp))
            image = str(nearest.get('path', ''))
        quote = '\n'.join(str(row.get('text', '')) for row in cues)[:700]
        url = str(evidence.get('url', ''))
        parsed = urlsplit(url)
        if parsed.scheme == 'https' and parsed.hostname in {'www.bilibili.com', 'bilibili.com'}:
            query = dict(parse_qsl(parsed.query)); query['t'] = str(int(timestamp))
            url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(query), ''))
        else:
            url = ''
        return label, image, quote, url

    def open_lesson_source(self: JourneyController) -> None:
        url = self.lesson_step_source()[3]
        if url:
            bpy.ops.wm.url_open(url=url)

    def _close_learning_sources(self: JourneyController) -> None:
        self.cancel_source_request()
        self._clear_source_picker()
        if self._source_pool is not None:
            self._source_pool.shutdown(wait=False, cancel_futures=True)
            self._source_pool = None
        try:
            self._save_source_draft()
        except (OSError, ValueError) as exc:
            logger.warning('Training source draft could not be saved: %s', type(exc).__name__)
