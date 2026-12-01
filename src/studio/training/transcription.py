"""Optional local whisper.cpp transcription of an explicitly selected video clip."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from threading import Event, Thread
from typing import BinaryIO
import wave


MAX_SEGMENT_SECONDS = 600.0
MAX_VIDEO_BYTES = 2 * 1024 ** 3
MAX_MODEL_BYTES = 8 * 1024 ** 3
MAX_AUDIO_BYTES = 24 * 1024 * 1024
MAX_SUBTITLE_BYTES = 2 * 1024 * 1024
MAX_LOG_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class TranscriptionSettings:
    ffmpeg: str = ''
    executable: str = ''
    model: str = ''
    language: str = 'auto'


def _check_cancel(cancel: Event) -> None:
    if cancel.is_set():
        raise ValueError('Local transcription was cancelled')


def _drain_output(stream: BinaryIO, log: Path, overflow: Event, errors: list[str]) -> None:
    """Drain subprocess output through a pipe with a hard on-disk log bound."""
    try:
        with stream, log.open('wb') as output:
            remaining = MAX_LOG_BYTES
            while chunk := stream.read(65536):
                if len(chunk) > remaining:
                    output.write(chunk[:remaining])
                    overflow.set()
                    return
                output.write(chunk)
                remaining -= len(chunk)
    except (OSError, ValueError):
        errors.append('Local transcription diagnostic output could not be read')


def _check_output_limits(limits: tuple[tuple[Path, int], ...]) -> None:
    for path, maximum in limits:
        if path.is_file() and path.stat().st_size > maximum:
            raise ValueError('Local transcription output exceeds the resource limit')


def _run(arguments: list[str], cancel: Event, *, timeout: float, log: Path,
         limits: tuple[tuple[Path, int], ...] = ()) -> None:
    _check_cancel(cancel)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Invalid local transcription timeout')
    process = subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, shell=False, bufsize=0)
    if process.stdout is None:
        process.kill()
        process.wait(timeout=3)
        raise ValueError('Local transcription diagnostic output is unavailable')
    overflow = Event()
    errors: list[str] = []
    reader = Thread(target=_drain_output, args=(process.stdout, log, overflow, errors),
                    name='TrainingTranscriptionLog', daemon=True)
    deadline = time.monotonic() + timeout
    reader.start()
    try:
        while True:
            _check_cancel(cancel)
            _check_output_limits(limits)
            if overflow.is_set():
                raise ValueError('Local transcription produced too much diagnostic output')
            if errors:
                raise ValueError(errors[0])
            if process.poll() is not None:
                break
            if time.monotonic() >= deadline:
                raise ValueError('Local transcription timed out')
            cancel.wait(.05)
        reader.join(timeout=1)
        _check_cancel(cancel)
        _check_output_limits(limits)
        if overflow.is_set():
            raise ValueError('Local transcription produced too much diagnostic output')
        if reader.is_alive() or errors:
            raise ValueError('Local transcription diagnostic output did not close')
        if process.returncode:
            raise ValueError('Local transcription failed; check the executable and model settings')
    finally:
        if process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        reader.join(timeout=1)
        if reader.is_alive():
            process.stdout.close()


def _local_file(value: str, label: str, *, executable: bool = False) -> Path:
    path = Path(value).expanduser()
    if not value or not path.is_absolute() or not path.is_file():
        raise ValueError('Choose an existing local ' + label + ' file')
    path = path.resolve()
    if executable and os.name != 'nt' and not os.access(path, os.X_OK):
        raise ValueError('The selected ' + label + ' file is not executable')
    return path


def _validate_audio(audio: Path, duration: float) -> None:
    if not audio.is_file() or not 0 < audio.stat().st_size <= MAX_AUDIO_BYTES:
        raise ValueError('The selected clip produced no usable bounded audio')
    try:
        with wave.open(str(audio), 'rb') as content:
            if (content.getnchannels(), content.getsampwidth(), content.getframerate()) != (1, 2, 16000):
                raise ValueError('Local transcription requires 16 kHz mono PCM audio')
            if not 0 < content.getnframes() <= math.ceil((duration + 1) * 16000):
                raise ValueError('Local transcription audio exceeds the selected segment')
            content.setpos(content.getnframes() - 1)
            if len(content.readframes(1)) != 2:
                raise ValueError('The selected clip produced truncated audio')
    except (wave.Error, EOFError) as exc:
        raise ValueError('The selected clip produced invalid audio') from exc


def transcribe_clip(video: Path, directory: Path, settings: TranscriptionSettings, *,
                    start: float, end: float, cancel: Event) -> Path:
    """Return bounded SRT relative to clip start; never install or download tools."""
    if type(start) not in {int, float} or type(end) not in {int, float}:
        raise ValueError('Choose a video clip of at most ten minutes for local transcription')
    try:
        start, end = float(start), float(end)
    except OverflowError as exc:
        raise ValueError('Choose a video clip of at most ten minutes for local transcription') from exc
    if (not math.isfinite(start) or not math.isfinite(end)
            or not 0 <= start < end or end - start > MAX_SEGMENT_SECONDS):
        raise ValueError('Choose a video clip of at most ten minutes for local transcription')
    _check_cancel(cancel)
    ffmpeg = _local_file(settings.ffmpeg, 'FFmpeg', executable=True)
    whisper = _local_file(settings.executable, 'whisper.cpp', executable=True)
    model = _local_file(settings.model, 'speech model')
    if not 0 < model.stat().st_size <= MAX_MODEL_BYTES:
        raise ValueError('Choose a nonempty local speech model no larger than 8 GiB')
    if (not settings.language.isascii() or not settings.language.isalpha()
            or len(settings.language) > 8):
        raise ValueError('Use a short language code or auto')
    video = video.expanduser().resolve()
    if not video.is_file() or not 0 < video.stat().st_size <= MAX_VIDEO_BYTES:
        raise ValueError('Choose an available local video smaller than 2 GB')
    source_stat = video.stat()
    source_identity = (source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ctime_ns, source_stat.st_ino)
    _check_cancel(cancel)
    directory = directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.transcribing-', dir=directory))
    published = directory / temporary.name[1:]
    audio = temporary / 'clip.wav'
    prefix = temporary / 'transcript'
    result = prefix.with_suffix('.srt')
    try:
        _run([str(ffmpeg), '-nostdin', '-v', 'error', '-y', '-ss', str(start), '-i', str(video),
              '-t', str(end - start), '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le',
              '-fs', str(MAX_AUDIO_BYTES), str(audio)],
             cancel, timeout=90, log=temporary / 'audio.log', limits=((audio, MAX_AUDIO_BYTES),))
        _check_cancel(cancel)
        _validate_audio(audio, end - start)
        _run([str(whisper), '-m', str(model), '-f', str(audio), '-l', settings.language, '-osrt', '-of', str(prefix)],
             cancel, timeout=600, log=temporary / 'transcription.log', limits=((result, MAX_SUBTITLE_BYTES),))
        _check_cancel(cancel)
        if not result.is_file() or not 0 < result.stat().st_size <= MAX_SUBTITLE_BYTES:
            raise ValueError('Local transcription returned no usable subtitles')
        current = video.stat()
        if (current.st_size, current.st_mtime_ns, current.st_ctime_ns, current.st_ino) != source_identity:
            raise ValueError('The source video changed during transcription; try again')
        (temporary / 'provenance.json').write_text(json.dumps({'start': start, 'end': end,
            'method': 'local_whisper_cpp', 'source': str(video)}), encoding='utf-8')
        audio.unlink(missing_ok=True)
        _check_cancel(cancel)
        temporary.replace(published)
        return published / result.name
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
