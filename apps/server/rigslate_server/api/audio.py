"""Voiceover TTS synthesis, music score generation, and voice catalog API routes."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import os
import random
import re
import unicodedata
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, status

from rigslate_server.api.deps import AppState, format_asset_out, get_state
from rigslate_server.audio.kokoro_tts import (
    KOKORO_VOICES,
    VoiceoverResult,
    resolve_kokoro_model_path,
    resolve_voice_path,
    synthesize_voiceover,
)
from rigslate_server.engines.base import OutputRef
from rigslate_server.errors import (
    AudioSynthesisError,
    CudaOutOfMemoryError,
    ModelMissingError,
    RequestValidationError,
    RigSlateError,
)
from rigslate_server.media.ffmpeg import compute_sha256, find_ffmpeg, probe_media
from rigslate_server.media.subtitles import SubtitleSegment, format_srt, write_srt_file
from rigslate_server.schemas import (
    AssetOut,
    MusicGenerateOut,
    MusicGenerateRequest,
    SubtitleSegmentOut,
    VoiceListOut,
    VoiceoverSynthesizeOut,
    VoiceoverSynthesizeRequest,
    VoiceProfileOut,
)
from rigslate_server.security import assert_within_root, sanitize_filename

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["audio"])

_DEFAULT_VOICE_ID = "bm_george"
_ACESTEP_MODEL_ID = "acestep_15_turbo_aio"
_ACESTEP_FILENAME = "ace_step_1.5_turbo_aio.safetensors"
_ACESTEP_STEPS = 8
_MUSIC_SAMPLE_RATE = 48000
_MUSIC_CHANNELS = 2
_MUSIC_SAMPLE_WIDTH_BYTES = 2
_MOCK_TARGET_RMS = 10.0 ** (-20.0 / 20.0)
_MAX_SEED_INCLUSIVE = 2**31 - 1
_SYSTEM_RANDOM = random.SystemRandom()
_TITLE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_TITLE_SEGMENT_LENGTH = 48

_KEY_ROOT_SEMITONES: dict[str, int] = {
    "c": 0,
    "c#": 1,
    "db": 1,
    "d": 2,
    "d#": 3,
    "eb": 3,
    "e": 4,
    "f": 5,
    "f#": 6,
    "gb": 6,
    "g": 7,
    "g#": 8,
    "ab": 8,
    "a": 9,
    "a#": 10,
    "bb": 10,
    "b": 11,
}


def _resolve_models_dir(state: AppState) -> Path:
    if state.settings.models_dir:
        return Path(state.settings.models_dir).resolve()
    return state.config.resolved_models_dir.resolve()


def _sanitize_audio_title(raw_title: str | None, *, default: str) -> str:
    if not raw_title or not raw_title.strip():
        return default
    ascii_title = unicodedata.normalize("NFKD", raw_title).encode("ascii", "ignore").decode("ascii")
    cleaned = _TITLE_TOKEN_RE.sub("_", ascii_title.strip()).strip("_-")
    trimmed = cleaned[:_MAX_TITLE_SEGMENT_LENGTH].rstrip("_-")
    return trimmed or default


def _prepare_audio_dir_sync(raw_project_root: str) -> tuple[Path, Path]:
    project_root = Path(raw_project_root).resolve()
    audio_dir = assert_within_root(project_root / "inputs" / "audio", project_root)
    audio_dir.mkdir(parents=True, exist_ok=True)
    return project_root, audio_dir


def _stat_size_sync(path: Path) -> int:
    return path.stat().st_size


def _is_file_sync(path: Path) -> bool:
    return path.is_file()


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Failed to remove temporary audio file", extra={"path": str(path)})


def _optional_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _inspect_voices_sync(models_dir: Path) -> VoiceListOut:
    kokoro_model_path = resolve_kokoro_model_path(models_dir)
    engine_installed = kokoro_model_path is not None and kokoro_model_path.is_file()

    voices: list[VoiceProfileOut] = []
    for profile in KOKORO_VOICES:
        voice_path = resolve_voice_path(models_dir, profile.voice_id)
        voice_installed = voice_path is not None and voice_path.is_file()
        voices.append(
            VoiceProfileOut(
                voice_id=profile.voice_id,
                name=profile.name,
                accent=profile.accent,
                gender=profile.gender,
                style=profile.style,
                model_id=profile.model_id,
                installed=voice_installed,
                engine_installed=engine_installed,
            )
        )

    return VoiceListOut(
        voices=voices,
        engine_installed=engine_installed,
        default_voice_id=_DEFAULT_VOICE_ID,
    )


def _is_acestep_installed_sync(models_dir: Path, home_dir: Path) -> bool:
    candidates = [
        models_dir / "checkpoints" / _ACESTEP_FILENAME,
        home_dir / "engine" / "ComfyUI" / "models" / "checkpoints" / _ACESTEP_FILENAME,
    ]
    return any(path.is_file() for path in candidates)


def _parse_keyscale_frequencies(keyscale: str) -> list[float]:
    tokens = keyscale.strip().lower().split()
    note_token = tokens[0] if tokens else "d"
    semitone = _KEY_ROOT_SEMITONES.get(note_token, 2)
    is_major = any(tok in {"major", "maj"} for tok in tokens[1:])

    # Anchor root in octave 2 (C2 = 65.4064 Hz) for warm cinematic cello/pad register.
    root_hz = 65.40639132514966 * (2.0 ** (semitone / 12.0))
    intervals = (0, 4, 7, 12, 14) if is_major else (0, 3, 7, 12, 14)
    return [root_hz * (2.0 ** (semi / 12.0)) for semi in intervals]


def _synthesize_mock_music_pad_wav_sync(
    dest_wav: Path,
    *,
    prompt: str,
    duration_sec: float,
    bpm: int,
    keyscale: str,
    seed: int,
) -> Path:
    """Deterministically synthesize a 48 kHz stereo cinema-pad WAV near -20 dBFS."""
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_wav.with_name(f".{dest_wav.name}.{uuid.uuid4().hex[:8]}.tmp")

    num_frames = max(1, round(duration_sec * _MUSIC_SAMPLE_RATE))
    t = np.arange(num_frames, dtype=np.float64) / float(_MUSIC_SAMPLE_RATE)

    digest = hashlib.sha256(f"{prompt}|{bpm}|{keyscale}|{seed}".encode()).digest()
    base_phase = (int.from_bytes(digest[:4], "big") / float(2**32)) * (2.0 * math.pi)
    lfo_phase = (int.from_bytes(digest[4:8], "big") / float(2**32)) * (2.0 * math.pi)

    freqs = _parse_keyscale_frequencies(keyscale)
    weights = (0.42, 0.24, 0.30, 0.20, 0.12)
    detune_hz = (0.18, -0.25, 0.32, -0.40, 0.28)

    left = np.zeros(num_frames, dtype=np.float64)
    right = np.zeros(num_frames, dtype=np.float64)

    for idx, (freq, weight, detune) in enumerate(zip(freqs, weights, detune_hz, strict=True)):
        voice_phase = base_phase + idx * 0.73
        left += weight * np.sin(2.0 * math.pi * (freq + detune) * t + voice_phase)
        right += weight * np.sin(2.0 * math.pi * (freq - detune) * t + voice_phase + 0.35)
        # Subtle warm second harmonic overtone.
        left += (weight * 0.18) * np.sin(2.0 * math.pi * (freq * 2.0) * t + voice_phase * 0.5)
        right += (weight * 0.18) * np.sin(
            2.0 * math.pi * (freq * 2.0 + 0.15) * t + voice_phase * 0.5
        )

    pulse_hz = max(0.15, float(bpm) / 120.0)
    left_env = 0.84 + 0.16 * np.sin(2.0 * math.pi * pulse_hz * t + lfo_phase)
    right_env = 0.84 + 0.16 * np.sin(2.0 * math.pi * pulse_hz * t + lfo_phase + math.pi * 0.5)
    left *= left_env
    right *= right_env

    # Smooth cosine fade-in and fade-out to avoid edge clicks.
    fade_in_sec = min(0.4, duration_sec * 0.15)
    fade_out_sec = min(0.8, duration_sec * 0.2)
    fade_in_frames = min(num_frames // 2, max(1, round(fade_in_sec * _MUSIC_SAMPLE_RATE)))
    fade_out_frames = min(num_frames // 2, max(1, round(fade_out_sec * _MUSIC_SAMPLE_RATE)))
    fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in_frames)))
    fade_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out_frames)))
    left[:fade_in_frames] *= fade_in
    right[:fade_in_frames] *= fade_in
    left[-fade_out_frames:] *= fade_out
    right[-fade_out_frames:] *= fade_out

    stereo = np.stack((left, right), axis=1)
    rms = float(np.sqrt(np.mean(stereo * stereo)))
    if rms > 1e-9:
        stereo *= _MOCK_TARGET_RMS / rms
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.85:
        stereo *= 0.85 / peak

    pcm = np.clip(np.rint(stereo * 32767.0), -32768.0, 32767.0).astype("<i2")

    try:
        with wave.open(str(tmp_path), "wb") as wav_out:
            wav_out.setnchannels(_MUSIC_CHANNELS)
            wav_out.setsampwidth(_MUSIC_SAMPLE_WIDTH_BYTES)
            wav_out.setframerate(_MUSIC_SAMPLE_RATE)
            wav_out.writeframes(pcm.tobytes())
        os.replace(tmp_path, dest_wav)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise

    return dest_wav


async def _convert_audio_to_stereo_wav_atomic(src_path: Path, dest_wav: Path) -> Path:
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        if src_path.suffix.lower() == ".wav":
            await asyncio.to_thread(os.replace, src_path, dest_wav)
            return dest_wav
        raise AudioSynthesisError(
            "FFmpeg binary is required to convert synthesized music audio to 48 kHz stereo WAV."
        )

    tmp_wav = dest_wav.with_name(f".{dest_wav.stem}.{uuid.uuid4().hex[:8]}.tmp.wav")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-vn",
        "-ar",
        str(_MUSIC_SAMPLE_RATE),
        "-ac",
        str(_MUSIC_CHANNELS),
        "-c:a",
        "pcm_s16le",
        str(tmp_wav),
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        tmp_exists = await asyncio.to_thread(_is_file_sync, tmp_wav)
        if proc.returncode != 0 or not tmp_exists:
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise AudioSynthesisError(
                f"FFmpeg audio conversion to 48 kHz stereo WAV failed (exit {proc.returncode}).",
                diagnostic_detail=stderr_text or None,
            )
        await asyncio.to_thread(os.replace, tmp_wav, dest_wav)
        return dest_wav
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_wav)
        raise


@router.get("/audio/voices", response_model=VoiceListOut)
async def list_audio_voices(state: AppState = Depends(get_state)) -> VoiceListOut:
    """List curated Kokoro TTS voice profiles and their local installation status."""
    models_dir = _resolve_models_dir(state)
    return await asyncio.to_thread(_inspect_voices_sync, models_dir)


@router.post(
    "/projects/{project_id}/voiceover/synthesize",
    response_model=VoiceoverSynthesizeOut,
    status_code=status.HTTP_201_CREATED,
)
async def synthesize_project_voiceover(
    project_id: str,
    payload: VoiceoverSynthesizeRequest,
    state: AppState = Depends(get_state),
) -> VoiceoverSynthesizeOut:
    """Synthesize a narration WAV track and synchronized SRT subtitle sidecar."""
    project = await state.repo.get_project(project_id)

    script = payload.script.strip()
    if not script:
        raise RequestValidationError("Voiceover script must not be blank.")

    voice_id = payload.voice_id.strip()
    known_voice_ids = {profile.voice_id for profile in KOKORO_VOICES}
    if voice_id not in known_voice_ids:
        raise RequestValidationError(
            f"Unsupported voice_id '{voice_id}'. Choose one of: "
            f"{', '.join(sorted(known_voice_ids))}."
        )

    project_root, audio_dir = await asyncio.to_thread(
        _prepare_audio_dir_sync,
        str(project["root_dir"]),
    )

    asset_id = f"asset_{uuid.uuid4().hex[:12]}"
    safe_title = _sanitize_audio_title(payload.title, default=f"vo_{voice_id}")
    wav_filename = sanitize_filename(f"{asset_id}_{safe_title}.wav")
    wav_path = await asyncio.to_thread(assert_within_root, audio_dir / wav_filename, project_root)
    srt_path = await asyncio.to_thread(
        assert_within_root,
        wav_path.with_suffix(".srt"),
        project_root,
    )

    models_dir = _resolve_models_dir(state)
    mock_mode = state.adapter.engine_id == "mock"

    try:
        try:
            result: VoiceoverResult = await asyncio.to_thread(
                synthesize_voiceover,
                script,
                voice_id=voice_id,
                models_dir=models_dir,
                output_wav=wav_path,
                speed=payload.speed,
                mock_mode=mock_mode,
            )
        except ValueError as exc:
            raise RequestValidationError(str(exc)) from exc

        raw_segments: list[SubtitleSegment] = list(result.segments)
        srt_text = format_srt(raw_segments)
        if raw_segments:
            await asyncio.to_thread(write_srt_file, raw_segments, srt_path)
        elif srt_text.strip():
            await asyncio.to_thread(srt_path.write_text, srt_text, "utf-8")

        wav_sha256 = await compute_sha256(wav_path)
        wav_size_bytes = await asyncio.to_thread(_stat_size_sync, wav_path)
        wav_probe = await probe_media(wav_path)
        probed_duration_ms = _optional_int(wav_probe.get("duration_ms"))
        duration_ms: int | None
        if probed_duration_ms is not None and probed_duration_ms > 0:
            duration_ms = probed_duration_ms
            duration_sec = round(probed_duration_ms / 1000.0, 3)
        else:
            duration_sec = round(max(0.0, float(result.duration_sec)), 3)
            duration_ms = max(1, round(duration_sec * 1000.0)) if duration_sec > 0.0 else None

        wav_rel_path = wav_path.relative_to(project_root).as_posix()
        vo_row = await state.repo.create_asset(
            asset_id=asset_id,
            project_id=project_id,
            kind="voiceover",
            rel_path=wav_rel_path,
            sha256=wav_sha256,
            duration_ms=duration_ms,
            file_size_bytes=wav_size_bytes,
        )
        vo_asset_out = format_asset_out(vo_row)

        srt_asset_out: AssetOut | None = None
        srt_url: str | None = None
        if await asyncio.to_thread(_is_file_sync, srt_path):
            srt_size_bytes = await asyncio.to_thread(_stat_size_sync, srt_path)
            if srt_size_bytes > 0:
                srt_asset_id = f"asset_{uuid.uuid4().hex[:12]}"
                srt_sha256 = await compute_sha256(srt_path)
                srt_rel_path = srt_path.relative_to(project_root).as_posix()
                srt_row = await state.repo.create_asset(
                    asset_id=srt_asset_id,
                    project_id=project_id,
                    kind="subtitle",
                    rel_path=srt_rel_path,
                    sha256=srt_sha256,
                    file_size_bytes=srt_size_bytes,
                )
                srt_asset_out = format_asset_out(srt_row)
                srt_url = srt_asset_out.media_url
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, srt_path)
        await asyncio.to_thread(_unlink_quietly, wav_path)
        raise

    segments_out = [
        SubtitleSegmentOut(
            index=seg.index,
            start_sec=seg.start_sec,
            end_sec=seg.end_sec,
            text=seg.text,
        )
        for seg in raw_segments
    ]

    return VoiceoverSynthesizeOut(
        asset=vo_asset_out,
        srt_asset=srt_asset_out,
        srt_url=srt_url,
        srt_text=srt_text,
        segments=segments_out,
        duration_sec=duration_sec,
        voice_id=result.voice_id,
        model_used=result.model_used,
        oov_words=list(result.oov_words),
    )


@router.post(
    "/projects/{project_id}/music/generate",
    response_model=MusicGenerateOut,
    status_code=status.HTTP_201_CREATED,
)
async def generate_project_music(
    project_id: str,
    payload: MusicGenerateRequest,
    state: AppState = Depends(get_state),
) -> MusicGenerateOut:
    """Generate an instrumental cinema music score WAV for the project."""
    project = await state.repo.get_project(project_id)

    prompt = payload.prompt.strip()
    if not prompt:
        raise RequestValidationError("Music prompt must not be blank.")

    keyscale = payload.keyscale.strip() or "D minor"
    seed = (
        payload.seed if payload.seed is not None else _SYSTEM_RANDOM.randint(0, _MAX_SEED_INCLUSIVE)
    )

    project_root, audio_dir = await asyncio.to_thread(
        _prepare_audio_dir_sync,
        str(project["root_dir"]),
    )

    asset_id = f"asset_{uuid.uuid4().hex[:12]}"
    safe_title = _sanitize_audio_title(payload.title, default="music_score")
    wav_filename = sanitize_filename(f"{asset_id}_{safe_title}.wav")
    wav_path = await asyncio.to_thread(assert_within_root, audio_dir / wav_filename, project_root)
    raw_output_path: Path | None = None

    try:
        if state.adapter.engine_id == "mock":
            await asyncio.to_thread(
                _synthesize_mock_music_pad_wav_sync,
                wav_path,
                prompt=prompt,
                duration_sec=payload.duration_sec,
                bpm=payload.bpm,
                keyscale=keyscale,
                seed=seed,
            )
            model_used = "mock_cinema_pad_v1"
        else:
            models_dir = _resolve_models_dir(state)
            acestep_installed = await asyncio.to_thread(
                _is_acestep_installed_sync,
                models_dir,
                state.config.home_dir,
            )
            if not acestep_installed:
                raise ModelMissingError(
                    "ACE-Step 1.5 Turbo AIO checkpoint ('acestep_15_turbo_aio') is not installed. "
                    "Download it from Models before generating original music scores.",
                    primary_action="Download ACE-Step 1.5 Turbo AIO",
                    diagnostic_detail=f"Missing checkpoints/{_ACESTEP_FILENAME}",
                )

            compiled = state.compiler.compile_acestep_music_graph(
                prompt=prompt,
                duration_sec=payload.duration_sec,
                bpm=payload.bpm,
                keyscale=keyscale,
                seed=seed,
                lyrics="[Instrumental]",
                steps=_ACESTEP_STEPS,
                filename_prefix=f"rigslate_music_{asset_id}",
            )

            output_ref: OutputRef | None = None
            oom_message: str | None = None
            engine_error_code: str | None = None
            engine_error_message: str | None = None

            async with state.worker.gpu_lock:
                await state.adapter.free_memory(unload_models=True)
                state.worker.mark_vram_evicted()
                try:
                    prompt_id = await state.adapter.submit(
                        compiled.graph,
                        client_id=f"rigslate-music-{asset_id}",
                    )
                    try:
                        async for event in state.adapter.stream_events(prompt_id):
                            if event.kind == "completed":
                                output_ref = event.output_ref
                                break
                            if event.kind == "error":
                                msg = (
                                    event.error_message
                                    or "Music generation failed in inference engine."
                                )
                                if event.error_code == "CUDA_OOM" or "out of memory" in msg.lower():
                                    oom_message = msg
                                    break
                                engine_error_code = event.error_code or "AUDIO_SYNTHESIS_FAILED"
                                engine_error_message = msg
                                break
                    except CudaOutOfMemoryError as exc:
                        oom_message = exc.message
                finally:
                    with contextlib.suppress(RigSlateError, RuntimeError, OSError):
                        await state.adapter.free_memory(unload_models=True)
                    state.worker.mark_vram_evicted()

            if oom_message is not None:
                raise CudaOutOfMemoryError(oom_message)

            if engine_error_code is not None:
                raise AudioSynthesisError(
                    engine_error_message or "ACE-Step 1.5 music generation failed.",
                    error_code=engine_error_code,
                )

            if output_ref is None:
                raise AudioSynthesisError(
                    "Inference engine completed without returning a synthesized music audio file."
                )

            raw_ext = Path(output_ref.filename).suffix.lower() or ".flac"
            raw_output_path = await asyncio.to_thread(
                assert_within_root,
                audio_dir / f".{asset_id}_raw{raw_ext}",
                project_root,
            )
            await state.adapter.fetch_output(output_ref, raw_output_path)
            await _convert_audio_to_stereo_wav_atomic(raw_output_path, wav_path)
            model_used = _ACESTEP_MODEL_ID

        wav_sha256 = await compute_sha256(wav_path)
        wav_size_bytes = await asyncio.to_thread(_stat_size_sync, wav_path)
        wav_probe = await probe_media(wav_path)
        probed_duration_ms = _optional_int(wav_probe.get("duration_ms"))
        if probed_duration_ms is not None and probed_duration_ms > 0:
            duration_ms = probed_duration_ms
            effective_duration_sec = round(probed_duration_ms / 1000.0, 3)
        else:
            effective_duration_sec = round(float(payload.duration_sec), 3)
            duration_ms = max(1, round(effective_duration_sec * 1000.0))

        wav_rel_path = wav_path.relative_to(project_root).as_posix()
        asset_row = await state.repo.create_asset(
            asset_id=asset_id,
            project_id=project_id,
            kind="music",
            rel_path=wav_rel_path,
            sha256=wav_sha256,
            duration_ms=duration_ms,
            file_size_bytes=wav_size_bytes,
        )
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, wav_path)
        raise
    finally:
        if raw_output_path is not None:
            await asyncio.to_thread(_unlink_quietly, raw_output_path)

    return MusicGenerateOut(
        asset=format_asset_out(asset_row),
        duration_sec=effective_duration_sec,
        prompt=prompt,
        bpm=payload.bpm,
        keyscale=keyscale,
        seed=seed,
        model_used=model_used,
    )
