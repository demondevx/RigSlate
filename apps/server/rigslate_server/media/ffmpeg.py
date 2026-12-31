"""FFmpeg/FFprobe subprocess wrappers, media probing, and geometry constraints."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

from rigslate_server.errors import RigSlateError

logger = logging.getLogger(__name__)

HASH_CHUNK_BYTES = 1024 * 1024
MIN_WAN_FRAMES = 17
HIGH_RES_TIERS = frozenset({"tier_std_16g", "tier_pro_24g"})
STATIC_IMAGE_CODECS = frozenset({"png", "mjpeg", "webp", "bmp", "tiff"})
VALID_VIDEO_CODECS = frozenset({"h264", "hevc"})
VALID_INTERPOLATION_FPS = frozenset({0, 24, 48, 60})
VALID_AUDIO_CROSSFADE_MS = frozenset({0, 150, 300})
AUDIO_AUDIBLE_THRESHOLD_DB = -60.0
_MEAN_VOLUME_RE = re.compile(
    r"mean_volume:\s*([-+]?(?:\d+(?:\.\d+)?|inf))\s*dB",
    re.IGNORECASE,
)
_MAX_VOLUME_RE = re.compile(
    r"max_volume:\s*([-+]?(?:\d+(?:\.\d+)?|inf))\s*dB",
    re.IGNORECASE,
)

PROJECT_SUBDIRS: tuple[str, ...] = (
    "inputs/frames",
    "inputs/characters",
    "inputs/videos",
    "takes",
    "exports",
)

LOW_TIER_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9": (832, 480),
    "9:16": (480, 832),
    "1:1": (480, 480),
    "2.39:1": (832, 352),
}

HIGH_TIER_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (720, 720),
    "2.39:1": (1280, 544),
}


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def find_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def _hash_file_sync(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


async def compute_sha256(path: Path) -> str:
    return await asyncio.to_thread(_hash_file_sync, path)


def _parse_frame_rate(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw:
        return None
    if "/" in raw:
        num_str, _, den_str = raw.partition("/")
        try:
            num = float(num_str)
            den = float(den_str)
        except ValueError:
            return None
        if den <= 0.0 or num <= 0.0:
            return None
        return round(num / den, 4)
    try:
        value = float(raw)
    except ValueError:
        return None
    return round(value, 4) if value > 0.0 else None


def _parse_duration_sec(raw: object) -> float | None:
    if raw is None or raw == "N/A" or isinstance(raw, bool):
        return None
    try:
        seconds = float(str(raw))
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds <= 0.0:
        return None
    return round(seconds, 6)


def _parse_optional_positive_float(raw: object) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) and val > 0.0 else None
    return None


def _parse_duration_ms(raw: object) -> int | None:
    if raw is None or raw == "N/A":
        return None
    try:
        seconds = float(str(raw))
    except ValueError:
        return None
    if seconds <= 0.0:
        return None
    return round(seconds * 1000.0)


def _probe_image_pillow_sync(path: Path) -> tuple[int | None, int | None, str | None]:
    try:
        with Image.open(path) as img:
            width, height = img.size
            codec = img.format.lower() if img.format else None
            return int(width), int(height), codec
    except (OSError, UnidentifiedImageError):
        return None, None, None


async def probe_media(path: Path) -> dict[str, Any]:
    if not await asyncio.to_thread(path.exists):
        raise FileNotFoundError(f"Media file does not exist: {path}")

    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None
    fps: float | None = None
    codec_name: str | None = None

    ffprobe_bin = find_ffprobe()
    if ffprobe_bin is not None:
        proc = await asyncio.create_subprocess_exec(
            ffprobe_bin,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, _ = await proc.communicate()
        if proc.returncode == 0 and stdout_bytes:
            try:
                parsed = json.loads(stdout_bytes.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                parsed = {}

            streams = parsed.get("streams")
            video_stream: dict[str, Any] | None = None
            if isinstance(streams, list):
                for item in streams:
                    if isinstance(item, dict) and item.get("codec_type") == "video":
                        video_stream = item
                        break
                if video_stream is None and streams and isinstance(streams[0], dict):
                    video_stream = streams[0]

            fmt = parsed.get("format") if isinstance(parsed.get("format"), dict) else {}

            if video_stream is not None:
                raw_width = video_stream.get("width")
                raw_height = video_stream.get("height")
                if isinstance(raw_width, int) and raw_width > 0:
                    width = raw_width
                if isinstance(raw_height, int) and raw_height > 0:
                    height = raw_height

                raw_codec = video_stream.get("codec_name")
                if isinstance(raw_codec, str) and raw_codec:
                    codec_name = raw_codec

                duration_ms = _parse_duration_ms(video_stream.get("duration"))
                if duration_ms is None:
                    duration_ms = _parse_duration_ms(fmt.get("duration"))

                # Static images often report a synthetic r_frame_rate (e.g. 25/1) in ffprobe.
                is_static_image = codec_name in STATIC_IMAGE_CODECS and duration_ms is None
                if not is_static_image:
                    fps = _parse_frame_rate(video_stream.get("avg_frame_rate"))
                    if fps is None:
                        fps = _parse_frame_rate(video_stream.get("r_frame_rate"))
            else:
                duration_ms = _parse_duration_ms(fmt.get("duration"))

    if width is None or height is None:
        pil_width, pil_height, pil_codec = await asyncio.to_thread(_probe_image_pillow_sync, path)
        if pil_width is not None and pil_height is not None:
            width = pil_width
            height = pil_height
            if codec_name is None:
                codec_name = pil_codec

    return {
        "width": width,
        "height": height,
        "duration_ms": duration_ms,
        "fps": fps,
        "codec_name": codec_name,
    }


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Failed to remove temporary media file", extra={"path": str(path)})


def _rmtree_quietly(path: Path) -> None:
    try:
        shutil.rmtree(path, ignore_errors=True)
    except OSError:
        logger.debug("Failed to remove temporary media directory", extra={"path": str(path)})


def _require_ffmpeg() -> str:
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise RigSlateError(
            "FFmpeg binary was not found on PATH.",
            error_code="FFMPEG_MISSING",
            status_code=500,
            primary_action="Install FFmpeg",
        )
    return ffmpeg_bin


def _parse_optional_positive_int(raw: object) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        parsed = int(str(raw))
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_volume_db(pattern: re.Pattern[str], stderr_text: str) -> float | None:
    match = pattern.search(stderr_text)
    if match is None:
        return None
    try:
        val = float(match.group(1))
    except ValueError:
        return None
    if math.isfinite(val):
        return round(val, 2)
    return -120.0 if val < 0.0 else None


async def remux_mp4_atomic(src: Path, dest: Path) -> Path:
    ffmpeg_bin = _require_ffmpeg()
    await asyncio.to_thread(dest.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.stem}.tmp.mp4")
    src_has_audio = await _has_audio_stream(src)

    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src),
        "-map",
        "0:v:0",
    ]
    if src_has_audio:
        cmd.extend(["-map", "0:a:0"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if src_has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    cmd.extend(["-movflags", "+faststart", str(tmp_path)])

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        tmp_exists = await asyncio.to_thread(tmp_path.exists)
        if proc.returncode != 0 or not tmp_exists:
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RigSlateError(
                f"FFmpeg MP4 remux failed with exit code {proc.returncode}.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=500,
                primary_action="Inspect Media Logs",
                diagnostic_detail=stderr_text or None,
            )

        await asyncio.to_thread(os.replace, tmp_path, dest)
        return dest
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_path)
        raise


async def _has_audio_stream(path: Path) -> bool:
    ffprobe_bin = find_ffprobe()
    if ffprobe_bin is None:
        return False

    proc = await asyncio.create_subprocess_exec(
        ffprobe_bin,
        "-v",
        "quiet",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index,codec_type",
        "-print_format",
        "json",
        str(path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_bytes, _ = await proc.communicate()
    if proc.returncode != 0 or not stdout_bytes:
        return False

    try:
        parsed = json.loads(stdout_bytes.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return False

    streams = parsed.get("streams")
    return isinstance(streams, list) and any(
        isinstance(item, dict) and item.get("codec_type") == "audio" for item in streams
    )


async def detect_audio_volume(media_path: Path) -> dict[str, Any]:
    """Inspect audio stream metadata and measure loudness via FFmpeg volumedetect."""
    if not await asyncio.to_thread(media_path.is_file):
        raise FileNotFoundError(f"Media file does not exist: {media_path}")

    has_audio = False
    codec_name: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    mean_volume_db: float | None = None
    max_volume_db: float | None = None

    ffprobe_bin = find_ffprobe()
    if ffprobe_bin is not None:
        probe_proc = await asyncio.create_subprocess_exec(
            ffprobe_bin,
            "-v",
            "quiet",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=index,codec_type,codec_name,sample_rate,channels",
            "-print_format",
            "json",
            str(media_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, _ = await probe_proc.communicate()
        if probe_proc.returncode == 0 and stdout_bytes:
            try:
                parsed = json.loads(stdout_bytes.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                parsed = {}

            streams = parsed.get("streams")
            audio_stream: dict[str, Any] | None = None
            if isinstance(streams, list):
                for item in streams:
                    if isinstance(item, dict) and item.get("codec_type") == "audio":
                        audio_stream = item
                        break
            if audio_stream is not None:
                has_audio = True
                raw_codec = audio_stream.get("codec_name")
                if isinstance(raw_codec, str) and raw_codec.strip():
                    codec_name = raw_codec.strip()
                sample_rate = _parse_optional_positive_int(audio_stream.get("sample_rate"))
                channels = _parse_optional_positive_int(audio_stream.get("channels"))

    if has_audio:
        ffmpeg_bin = find_ffmpeg()
        if ffmpeg_bin is not None:
            vol_proc = await asyncio.create_subprocess_exec(
                ffmpeg_bin,
                "-hide_banner",
                "-i",
                str(media_path),
                "-af",
                "volumedetect",
                "-f",
                "null",
                "-",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr_bytes = await vol_proc.communicate()
            if vol_proc.returncode == 0:
                stderr_text = stderr_bytes.decode("utf-8", errors="replace")
                mean_volume_db = _parse_volume_db(_MEAN_VOLUME_RE, stderr_text)
                max_volume_db = _parse_volume_db(_MAX_VOLUME_RE, stderr_text)

    audible = bool(
        has_audio and mean_volume_db is not None and mean_volume_db > AUDIO_AUDIBLE_THRESHOLD_DB
    )
    return {
        "has_audio": has_audio,
        "audible": audible,
        "mean_volume_db": mean_volume_db,
        "max_volume_db": max_volume_db,
        "codec_name": codec_name,
        "sample_rate": sample_rate,
        "channels": channels,
    }


async def probe_av_sync(media_path: Path) -> dict[str, Any]:
    """Probe exact video/audio stream durations and A/V sync delta in milliseconds."""
    if not await asyncio.to_thread(media_path.is_file):
        raise FileNotFoundError(f"Media file does not exist: {media_path}")

    video_duration_sec: float | None = None
    audio_duration_sec: float | None = None
    has_audio = False
    video_nb_frames: int | None = None
    video_fps: float | None = None

    ffprobe_bin = find_ffprobe()
    if ffprobe_bin is not None:
        proc = await asyncio.create_subprocess_exec(
            ffprobe_bin,
            "-v",
            "quiet",
            "-show_entries",
            "stream=codec_type,duration,nb_frames,r_frame_rate,avg_frame_rate",
            "-show_entries",
            "format=duration",
            "-print_format",
            "json",
            str(media_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, _ = await proc.communicate()
        if proc.returncode == 0 and stdout_bytes:
            try:
                raw_parsed = json.loads(stdout_bytes.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                raw_parsed = {}
            parsed = raw_parsed if isinstance(raw_parsed, dict) else {}

            streams = parsed.get("streams")
            video_stream: dict[str, Any] | None = None
            audio_stream: dict[str, Any] | None = None
            if isinstance(streams, list):
                for item in streams:
                    if not isinstance(item, dict):
                        continue
                    codec_type = item.get("codec_type")
                    if video_stream is None and codec_type == "video":
                        video_stream = item
                    elif audio_stream is None and codec_type == "audio":
                        audio_stream = item

            fmt_raw = parsed.get("format")
            fmt = fmt_raw if isinstance(fmt_raw, dict) else {}

            if video_stream is not None:
                video_nb_frames = _parse_optional_positive_int(video_stream.get("nb_frames"))
                video_fps = _parse_frame_rate(video_stream.get("avg_frame_rate"))
                if video_fps is None:
                    video_fps = _parse_frame_rate(video_stream.get("r_frame_rate"))

                if (
                    video_nb_frames is not None
                    and video_fps is not None
                    and video_nb_frames > 0
                    and video_fps > 0.0
                ):
                    video_duration_sec = round(video_nb_frames / video_fps, 6)
                else:
                    video_duration_sec = _parse_duration_sec(video_stream.get("duration"))
                    if video_duration_sec is None:
                        video_duration_sec = _parse_duration_sec(fmt.get("duration"))

            if audio_stream is not None:
                has_audio = True
                audio_duration_sec = _parse_duration_sec(audio_stream.get("duration"))

    av_sync_delta_ms: float | None = None
    if video_duration_sec is not None and audio_duration_sec is not None:
        av_sync_delta_ms = round(abs(video_duration_sec - audio_duration_sec) * 1000.0, 2)

    return {
        "video_duration_sec": video_duration_sec,
        "audio_duration_sec": audio_duration_sec,
        "has_audio": has_audio,
        "av_sync_delta_ms": av_sync_delta_ms,
        "video_nb_frames": video_nb_frames,
        "video_fps": video_fps,
    }


async def prepare_video_for_mmaudio_sync(
    src_mp4: Path,
    dest_mp4: Path,
    *,
    target_fps: int = 24,
) -> dict[str, Any]:
    """Resample video smoothly to target_fps atomically for MMAudio Synchformer alignment."""
    if not await asyncio.to_thread(src_mp4.is_file):
        raise FileNotFoundError(f"Source MP4 file does not exist: {src_mp4}")

    if (
        isinstance(target_fps, bool)
        or not isinstance(target_fps, int)
        or not (8 <= target_fps <= 60)
    ):
        raise RigSlateError(
            f"MMAudio sync target_fps must be between 8 and 60 (got {target_fps}).",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=400,
            primary_action="Check Render Settings",
        )

    ffmpeg_bin = _require_ffmpeg()
    await asyncio.to_thread(dest_mp4.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_mp4.with_name(f"{dest_mp4.stem}.tmp.mp4")

    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_mp4),
        "-map",
        "0:v:0",
        "-vf",
        f"minterpolate=fps={target_fps}:mi_mode=blend,format=yuv420p",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        tmp_exists = await asyncio.to_thread(tmp_path.exists)
        if proc.returncode != 0 or not tmp_exists:
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RigSlateError(
                f"FFmpeg MMAudio sync video preparation failed with exit code {proc.returncode}.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=500,
                primary_action="Inspect Media Logs",
                diagnostic_detail=stderr_text or None,
            )

        await asyncio.to_thread(os.replace, tmp_path, dest_mp4)
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_path)
        raise

    av_sync, media_probe = await asyncio.gather(
        probe_av_sync(dest_mp4),
        probe_media(dest_mp4),
    )

    probed_fps = (
        _parse_optional_positive_float(av_sync.get("video_fps"))
        or _parse_optional_positive_float(media_probe.get("fps"))
        or float(target_fps)
    )
    nb_frames = _parse_optional_positive_int(av_sync.get("video_nb_frames"))

    probed_duration_sec = _parse_optional_positive_float(av_sync.get("video_duration_sec"))
    if probed_duration_sec is None:
        raw_duration_ms = media_probe.get("duration_ms")
        if (
            isinstance(raw_duration_ms, int)
            and not isinstance(raw_duration_ms, bool)
            and raw_duration_ms > 0
        ):
            probed_duration_sec = raw_duration_ms / 1000.0
        else:
            probed_duration_sec = 0.0

    return {
        "path": str(dest_mp4),
        "fps": probed_fps,
        "nb_frames": nb_frames,
        "duration_sec": round(probed_duration_sec, 4),
    }


async def mux_video_and_audio_atomic(
    video_path: Path,
    audio_path: Path,
    dest_mp4: Path,
    *,
    copy_video: bool = True,
    audio_bitrate: str = "192k",
) -> Path:
    """Mux a rendered video file and external audio track into MP4 atomically."""
    if not await asyncio.to_thread(video_path.is_file):
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    if not await asyncio.to_thread(audio_path.is_file):
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

    ffmpeg_bin = _require_ffmpeg()
    video_probe, av_sync = await asyncio.gather(
        probe_media(video_path),
        probe_av_sync(video_path),
    )
    raw_codec = video_probe.get("codec_name")
    video_codec = raw_codec.lower() if isinstance(raw_codec, str) else ""
    use_stream_copy = copy_video and video_codec == "h264"

    await asyncio.to_thread(dest_mp4.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_mp4.with_name(f"{dest_mp4.stem}.tmp.mp4")

    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
    ]
    if use_stream_copy:
        cmd.extend(["-c:v", "copy"])
    else:
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])

    video_sec = _parse_optional_positive_float(av_sync.get("video_duration_sec"))
    if video_sec is None:
        raw_duration_ms = video_probe.get("duration_ms")
        if (
            isinstance(raw_duration_ms, int)
            and not isinstance(raw_duration_ms, bool)
            and raw_duration_ms > 0
        ):
            video_sec = raw_duration_ms / 1000.0

    if video_sec is not None and video_sec > 0.0:
        cmd.extend(
            [
                "-af",
                f"apad=whole_dur={video_sec:.4f},atrim=0:{video_sec:.4f},asetpts=PTS-STARTPTS",
            ]
        )

    cmd.extend(
        [
            "-c:a",
            "aac",
            "-b:a",
            audio_bitrate,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
    )

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        tmp_exists = await asyncio.to_thread(tmp_path.exists)
        if proc.returncode != 0 or not tmp_exists:
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RigSlateError(
                f"FFmpeg audio/video mux failed with exit code {proc.returncode}.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=500,
                primary_action="Inspect Media Logs",
                diagnostic_detail=stderr_text or None,
            )

        await asyncio.to_thread(os.replace, tmp_path, dest_mp4)
        return dest_mp4
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_path)
        raise


async def apply_post_render_enhancements(
    src_mp4: Path,
    dest_mp4: Path,
    *,
    upscale_2x: bool = False,
    interpolate_fps: int = 0,
    enable_audio: bool = False,
) -> Path:
    """Apply optional 2x Lanczos upscaling and FPS resampling while preserving real audio."""
    _ = enable_audio
    if not await asyncio.to_thread(src_mp4.is_file):
        raise RigSlateError(
            f"Source MP4 file does not exist: {src_mp4}",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=400,
            primary_action="Inspect Media Logs",
        )

    if isinstance(interpolate_fps, bool) or interpolate_fps not in VALID_INTERPOLATION_FPS:
        raise RigSlateError(
            f"Unsupported interpolate_fps value '{interpolate_fps}' "
            "(expected one of 0, 24, 48, 60).",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=400,
            primary_action="Check Render Settings",
        )

    if not upscale_2x and interpolate_fps == 0:
        return await remux_mp4_atomic(src_mp4, dest_mp4)

    ffmpeg_bin = _require_ffmpeg()
    # Check audio unconditionally so real LTX-2.3 or MMAudio tracks are never dropped.
    src_has_audio = await _has_audio_stream(src_mp4)

    vf_parts: list[str] = []
    if upscale_2x:
        vf_parts.append("scale=trunc(iw*2/2)*2:trunc(ih*2/2)*2:flags=lanczos")
    if interpolate_fps in {24, 48, 60}:
        vf_parts.append(f"fps={interpolate_fps}")
        vf_parts.append("format=yuv420p")

    await asyncio.to_thread(dest_mp4.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_mp4.with_name(f"{dest_mp4.stem}.tmp.mp4")

    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_mp4),
        "-map",
        "0:v:0",
    ]

    if src_has_audio:
        cmd.extend(["-map", "0:a:0"])

    if vf_parts:
        cmd.extend(["-vf", ",".join(vf_parts)])

    if src_has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
    )

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        tmp_exists = await asyncio.to_thread(tmp_path.exists)
        if proc.returncode != 0 or not tmp_exists:
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RigSlateError(
                f"FFmpeg post-render enhancement failed with exit code {proc.returncode}.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=500,
                primary_action="Inspect Media Logs",
                diagnostic_detail=stderr_text or None,
            )

        await asyncio.to_thread(os.replace, tmp_path, dest_mp4)
        return dest_mp4
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_path)
        raise


async def extract_poster_jpeg(video_path: Path, dest_jpg: Path) -> Path:
    ffmpeg_bin = _require_ffmpeg()
    await asyncio.to_thread(dest_jpg.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_jpg.with_name(f"{dest_jpg.stem}.tmp.jpg")

    try:
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(tmp_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        tmp_exists = await asyncio.to_thread(tmp_path.exists)
        if proc.returncode != 0 or not tmp_exists:
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RigSlateError(
                f"FFmpeg poster extraction failed with exit code {proc.returncode}.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=500,
                primary_action="Inspect Media Logs",
                diagnostic_detail=stderr_text or None,
            )

        await asyncio.to_thread(os.replace, tmp_path, dest_jpg)
        return dest_jpg
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_path)
        raise


def _stat_size_sync(path: Path) -> int:
    return path.stat().st_size


def _is_non_empty_file_sync(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


async def _run_last_frame_command(
    cmd: list[str],
    tmp_path: Path,
) -> tuple[bool, int | None, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate()
    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    produced = proc.returncode == 0 and await asyncio.to_thread(
        _is_non_empty_file_sync,
        tmp_path,
    )
    return produced, proc.returncode, stderr_text


async def extract_last_frame_png(video_path: Path, dest_png: Path) -> dict[str, Any]:
    """Extract the exact final decoded video frame as a lossless PNG atomically."""
    if not await asyncio.to_thread(video_path.is_file):
        raise FileNotFoundError(f"Video file does not exist: {video_path}")

    ffmpeg_bin = _require_ffmpeg()
    await asyncio.to_thread(dest_png.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_png.with_name(f"{dest_png.stem}.tmp.png")

    fast_cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-sseof",
        "-0.5",
        "-i",
        str(video_path),
        "-vf",
        "reverse",
        "-frames:v",
        "1",
        str(tmp_path),
    ]
    fallback_cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        "reverse",
        "-frames:v",
        "1",
        str(tmp_path),
    ]

    try:
        produced, returncode, stderr_text = await _run_last_frame_command(fast_cmd, tmp_path)
        if not produced:
            # Sub-0.5s clips can fail tail seeking with -sseof; decode the full clip instead.
            await asyncio.to_thread(_unlink_quietly, tmp_path)
            produced, returncode, fallback_stderr = await _run_last_frame_command(
                fallback_cmd,
                tmp_path,
            )
            stderr_text = fallback_stderr or stderr_text

        if not produced:
            raise RigSlateError(
                f"FFmpeg last-frame PNG extraction failed with exit code {returncode}.",
                error_code="EXTEND_FRAME_FAILED",
                status_code=500,
                primary_action="Inspect Media Logs",
                diagnostic_detail=stderr_text or None,
            )

        await asyncio.to_thread(os.replace, tmp_path, dest_png)
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_path)
        raise

    probe = await probe_media(dest_png)
    width = probe.get("width")
    height = probe.get("height")
    if (
        not isinstance(width, int)
        or isinstance(width, bool)
        or width <= 0
        or not isinstance(height, int)
        or isinstance(height, bool)
        or height <= 0
    ):
        raise RigSlateError(
            f"Extracted last-frame PNG has invalid dimensions ({width}x{height}).",
            error_code="EXTEND_FRAME_FAILED",
            status_code=500,
            primary_action="Inspect Media Logs",
        )

    sha256 = await compute_sha256(dest_png)
    file_size_bytes = await asyncio.to_thread(_stat_size_sync, dest_png)
    return {
        "path": str(dest_png),
        "width": width,
        "height": height,
        "sha256": sha256,
        "file_size_bytes": file_size_bytes,
    }


def _write_sidecar_json_sync(dest_json: Path, payload: dict[str, Any]) -> Path:
    dest_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_json.with_suffix(".tmp")
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, dest_json)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise
    return dest_json


async def write_sidecar_json(dest_json: Path, payload: dict[str, Any]) -> Path:
    return await asyncio.to_thread(_write_sidecar_json_sync, dest_json, payload)


def _ensure_project_dirs_sync(project_root: Path) -> None:
    for rel_dir in PROJECT_SUBDIRS:
        (project_root / rel_dir).mkdir(parents=True, exist_ok=True)


async def ensure_project_dirs(project_root: Path) -> None:
    await asyncio.to_thread(_ensure_project_dirs_sync, project_root)


def snap_to_stride(value: int, stride: int = 16) -> int:
    if stride <= 0:
        raise ValueError("stride must be a positive integer")
    return max(stride, ((value + stride // 2) // stride) * stride)


def clamp_wan_frame_count(raw_frames: int) -> int:
    # Wan 3D VAE temporal downsampling (4x) requires frame_count == 4k + 1.
    if raw_frames <= MIN_WAN_FRAMES:
        return MIN_WAN_FRAMES
    return ((raw_frames - 1) // 4) * 4 + 1


def resolve_dimensions(aspect_ratio: str, tier: str) -> tuple[int, int]:
    is_high_res = tier in HIGH_RES_TIERS
    table = HIGH_TIER_DIMENSIONS if is_high_res else LOW_TIER_DIMENSIONS
    if aspect_ratio in table:
        return table[aspect_ratio]

    max_w, max_h = (1280, 720) if is_high_res else (832, 480)
    if ":" in aspect_ratio:
        w_part, _, h_part = aspect_ratio.partition(":")
        try:
            ratio_w = float(w_part)
            ratio_h = float(h_part)
        except ValueError:
            return (max_w, max_h)
        if ratio_w > 0.0 and ratio_h > 0.0:
            scale = min(max_w / ratio_w, max_h / ratio_h)
            snapped_w = min(max_w, snap_to_stride(round(ratio_w * scale), 16))
            snapped_h = min(max_h, snap_to_stride(round(ratio_h * scale), 16))
            return (snapped_w, snapped_h)

    return (max_w, max_h)


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _parse_aspect_ratio(aspect_ratio: str) -> tuple[float, float] | None:
    stripped = aspect_ratio.strip()
    if not stripped:
        return None
    if ":" in stripped:
        w_part, _, h_part = stripped.partition(":")
        try:
            ratio_w = float(w_part)
            ratio_h = float(h_part)
        except ValueError:
            return None
        if math.isfinite(ratio_w) and math.isfinite(ratio_h) and ratio_w > 0.0 and ratio_h > 0.0:
            return (ratio_w, ratio_h)
        return None
    try:
        numeric = float(stripped)
    except ValueError:
        return None
    if math.isfinite(numeric) and numeric > 0.0:
        return (numeric, 1.0)
    return None


def _resolve_aligned_dimensions(
    target_width: int,
    target_height: int,
    aspect_ratio: str,
    stride: int,
) -> tuple[int, int]:
    if stride <= 0:
        raise ValueError("stride must be a positive integer")
    if target_width <= 0 or target_height <= 0:
        raise ValueError("target_width and target_height must be positive integers")

    snapped_w = snap_to_stride(target_width, stride)
    snapped_h = snap_to_stride(target_height, stride)

    parsed_ratio = _parse_aspect_ratio(aspect_ratio)
    if parsed_ratio is None:
        return (snapped_w, snapped_h)

    ratio_w, ratio_h = parsed_ratio
    desired_ratio = ratio_w / ratio_h
    snapped_ratio = snapped_w / snapped_h
    rel_diff = abs(snapped_ratio - desired_ratio) / desired_ratio
    expected_h = snapped_w / desired_ratio
    expected_w = snapped_h * desired_ratio

    # Preserve canonical stride-aligned targets (e.g. 832x480 for 16:9) when within one stride.
    if rel_diff <= 0.10 and (
        abs(snapped_h - expected_h) <= stride or abs(snapped_w - expected_w) <= stride
    ):
        return (snapped_w, snapped_h)

    scale = min(target_width / ratio_w, target_height / ratio_h)
    fitted_w = snap_to_stride(round(ratio_w * scale), stride)
    fitted_h = snap_to_stride(round(ratio_h * scale), stride)
    return (fitted_w, fitted_h)


def _parse_crop_box(crop_box: dict[str, float]) -> tuple[float, float, float, float]:
    required = ("x", "y", "width", "height")
    missing = [key for key in required if key not in crop_box]
    if missing:
        raise ValueError(f"crop_box is missing required keys: {', '.join(missing)}")

    try:
        raw_x = float(crop_box["x"])
        raw_y = float(crop_box["y"])
        raw_w = float(crop_box["width"])
        raw_h = float(crop_box["height"])
    except (TypeError, ValueError) as exc:
        raise ValueError("crop_box coordinates must be numeric floats") from exc

    if not all(math.isfinite(val) for val in (raw_x, raw_y, raw_w, raw_h)):
        raise ValueError("crop_box coordinates must be finite numbers")
    if raw_w <= 0.0 or raw_h <= 0.0:
        raise ValueError("crop_box width and height must be positive")

    x1 = min(1.0, max(0.0, raw_x))
    y1 = min(1.0, max(0.0, raw_y))
    x2 = min(1.0, max(0.0, raw_x + raw_w))
    y2 = min(1.0, max(0.0, raw_y + raw_h))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("crop_box defines an empty region inside [0, 1]")
    return (x1, y1, x2, y2)


def _to_rgb_image(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode == "RGBA":
        background = Image.new("RGB", img.size, (0, 0, 0))
        background.paste(img, mask=img.getchannel("A"))
        return background
    if img.mode == "LA" or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (0, 0, 0))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return img.convert("RGB")


def _crop_and_align_image_sync(
    src: Path,
    dest: Path,
    aligned_width: int,
    aligned_height: int,
    normalized_box: tuple[float, float, float, float] | None,
) -> Path:
    if not src.is_file():
        raise FileNotFoundError(f"Source image does not exist: {src}")

    try:
        with Image.open(src) as opened:
            transposed = ImageOps.exif_transpose(opened)
            source_img = transposed if transposed is not None else opened
            rgb_img = _to_rgb_image(source_img)
            if normalized_box is not None:
                x1, y1, x2, y2 = normalized_box
                src_w, src_h = rgb_img.size
                left = max(0, min(src_w - 1, round(x1 * src_w)))
                top = max(0, min(src_h - 1, round(y1 * src_h)))
                right = max(left + 1, min(src_w, round(x2 * src_w)))
                bottom = max(top + 1, min(src_h, round(y2 * src_h)))
                rgb_img = rgb_img.crop((left, top, right, bottom))

            aligned = ImageOps.fit(
                rgb_img,
                (aligned_width, aligned_height),
                method=Image.Resampling.LANCZOS,
            )
            if aligned.mode != "RGB":
                aligned = aligned.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise RigSlateError(
            "Source image could not be decoded for alignment.",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=422,
            primary_action="Upload Valid Image",
            diagnostic_detail=str(exc),
        ) from exc

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.stem}.tmp.png")
    try:
        aligned.save(tmp_path, format="PNG")
        os.replace(tmp_path, dest)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise
    return dest


async def crop_and_align_image(
    src: Path,
    dest: Path,
    *,
    aspect_ratio: str,
    target_width: int,
    target_height: int,
    crop_box: dict[str, float] | None = None,
    stride: int = 16,
) -> Path:
    aligned_width, aligned_height = _resolve_aligned_dimensions(
        target_width=target_width,
        target_height=target_height,
        aspect_ratio=aspect_ratio,
        stride=stride,
    )
    normalized_box = _parse_crop_box(crop_box) if crop_box is not None else None
    return await asyncio.to_thread(
        _crop_and_align_image_sync,
        src,
        dest,
        aligned_width,
        aligned_height,
        normalized_box,
    )


def _zip_png_frames_sync(frames_dir: Path, tmp_zip: Path, dest_zip: Path) -> Path:
    frame_files = sorted(frames_dir.glob("frame_*.png"))
    if not frame_files:
        raise RigSlateError(
            "FFmpeg produced zero PNG frames during sequence export.",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=500,
            primary_action="Inspect Media Logs",
        )

    # PNG frames are already zlib-compressed, so ZIP_STORED avoids redundant re-compression.
    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for frame_file in frame_files:
            archive.write(frame_file, arcname=frame_file.name)

    os.replace(tmp_zip, dest_zip)
    return dest_zip


async def export_png_sequence(video_path: Path, dest_zip: Path) -> Path:
    if not await asyncio.to_thread(video_path.is_file):
        raise FileNotFoundError(f"Video file does not exist: {video_path}")

    ffmpeg_bin = _require_ffmpeg()
    await asyncio.to_thread(dest_zip.parent.mkdir, parents=True, exist_ok=True)
    tmp_dir = Path(
        await asyncio.to_thread(
            tempfile.mkdtemp,
            prefix="rigslate_pngseq_",
            dir=str(dest_zip.parent),
        )
    )
    tmp_zip = dest_zip.with_name(f"{dest_zip.name}.tmp")

    try:
        frame_pattern = tmp_dir / "frame_%05d.png"
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-pix_fmt",
            "rgb24",
            str(frame_pattern),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        if proc.returncode != 0:
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RigSlateError(
                f"FFmpeg PNG sequence export failed with exit code {proc.returncode}.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=500,
                primary_action="Inspect Media Logs",
                diagnostic_detail=stderr_text or None,
            )

        await asyncio.to_thread(_zip_png_frames_sync, tmp_dir, tmp_zip, dest_zip)
        return dest_zip
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_zip)
        raise
    finally:
        await asyncio.to_thread(_rmtree_quietly, tmp_dir)


def _select_sample_timestamps(duration_ms: object, fps: object) -> list[float]:
    if not _is_positive_int(duration_ms):
        return [0.0]

    assert isinstance(duration_ms, int)
    duration_sec = duration_ms / 1000.0
    if isinstance(fps, (int, float)) and not isinstance(fps, bool) and fps > 0.0:
        fps_val = float(fps)
        estimated_frames = max(1, round(duration_sec * fps_val))
        last_frame_sec = max(0.0, duration_sec - (1.0 / fps_val))
    else:
        estimated_frames = 3
        last_frame_sec = duration_sec * 0.85

    if estimated_frames <= 1 or last_frame_sec <= 0.0:
        return [0.0]
    if estimated_frames == 2:
        return [0.0, round(last_frame_sec * 0.9, 4)]
    return [
        0.0,
        round(last_frame_sec * 0.5, 4),
        round(last_frame_sec * 0.9, 4),
    ]


async def _extract_sample_frame(
    ffmpeg_bin: str,
    video_path: Path,
    dest_png: Path,
    timestamp_sec: float,
) -> tuple[bool, str]:
    cmd: list[str] = [ffmpeg_bin, "-y"]
    if timestamp_sec > 0.0:
        cmd.extend(["-ss", f"{timestamp_sec:.4f}"])
    cmd.extend(["-i", str(video_path), "-frames:v", "1", str(dest_png)])

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate()
    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    produced = proc.returncode == 0 and await asyncio.to_thread(dest_png.is_file)
    return produced, stderr_text


def _compute_frame_lumas_sync(frame_paths: list[Path]) -> list[float]:
    lumas: list[float] = []
    for frame_path in frame_paths:
        try:
            with Image.open(frame_path) as img:
                gray = img.convert("L")
                stat = ImageStat.Stat(gray)
                lumas.append(float(stat.mean[0]))
        except (OSError, UnidentifiedImageError) as exc:
            raise RigSlateError(
                "Extracted video frame could not be decoded for luma verification.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=500,
                primary_action="Inspect Media Logs",
                diagnostic_detail=str(exc),
            ) from exc
    return lumas


async def verify_video_non_black(
    video_path: Path,
    *,
    min_mean_luma: float = 4.0,
) -> dict[str, Any]:
    if not await asyncio.to_thread(video_path.is_file):
        raise FileNotFoundError(f"Video file does not exist: {video_path}")

    ffmpeg_bin = _require_ffmpeg()
    probe = await probe_media(video_path)
    timestamps = _select_sample_timestamps(probe.get("duration_ms"), probe.get("fps"))
    tmp_dir = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix="rigslate_luma_"))

    try:
        frame_paths: list[Path] = []
        last_stderr = ""
        for idx, ts in enumerate(timestamps):
            candidate = tmp_dir / f"sample_{idx:02d}.png"
            produced, stderr_text = await _extract_sample_frame(
                ffmpeg_bin,
                video_path,
                candidate,
                ts,
            )
            if stderr_text:
                last_stderr = stderr_text
            if produced:
                frame_paths.append(candidate)

        if not frame_paths and timestamps != [0.0]:
            fallback = tmp_dir / "sample_fallback.png"
            produced, stderr_text = await _extract_sample_frame(
                ffmpeg_bin,
                video_path,
                fallback,
                0.0,
            )
            if stderr_text:
                last_stderr = stderr_text
            if produced:
                frame_paths.append(fallback)

        if not frame_paths:
            raise RigSlateError(
                "FFmpeg failed to extract representative frames for non-black verification.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=500,
                primary_action="Inspect Media Logs",
                diagnostic_detail=last_stderr or None,
            )

        lumas = await asyncio.to_thread(_compute_frame_lumas_sync, frame_paths)
        frames_checked = len(lumas)
        raw_mean = sum(lumas) / frames_checked
        return {
            "non_black": raw_mean >= min_mean_luma,
            "frames_checked": frames_checked,
            "mean_luma": round(raw_mean, 4),
            "min_luma": round(min(lumas), 4),
            "max_luma": round(max(lumas), 4),
        }
    finally:
        await asyncio.to_thread(_rmtree_quietly, tmp_dir)


async def validate_video_codec(video_path: Path) -> dict[str, Any]:
    probe = await probe_media(video_path)
    raw_codec = probe.get("codec_name")
    codec_name = raw_codec.lower() if isinstance(raw_codec, str) and raw_codec else None
    width = probe.get("width")
    height = probe.get("height")
    duration_ms = probe.get("duration_ms")

    issues: list[str] = []
    if codec_name is None:
        issues.append("missing video stream or codec_name")
    elif codec_name not in VALID_VIDEO_CODECS:
        issues.append(f"unsupported codec '{codec_name}' (expected h264 or hevc)")

    if not _is_positive_int(width) or not _is_positive_int(height):
        issues.append(f"invalid video dimensions ({width}x{height})")

    if not _is_positive_int(duration_ms):
        issues.append(f"invalid video duration_ms ({duration_ms})")

    if issues:
        raise RigSlateError(
            f"Video codec validation failed for {video_path.name}: {'; '.join(issues)}.",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=500,
            primary_action="Inspect Media Logs",
            diagnostic_detail=json.dumps(probe, sort_keys=True),
        )

    return {
        "valid": True,
        "width": width,
        "height": height,
        "duration_ms": duration_ms,
        "fps": probe.get("fps"),
        "codec_name": codec_name,
    }


@dataclass(frozen=True, slots=True)
class TimelineClipSpec:
    source_path: Path
    trim_in_ms: int = 0
    trim_out_ms: int | None = None


def _is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _find_missing_clip_path_sync(paths: list[Path]) -> Path | None:
    for path in paths:
        if not path.is_file():
            return path
    return None


async def export_rough_cut_reel(
    clips: list[TimelineClipSpec],
    dest_mp4: Path,
    *,
    target_width: int = 1280,
    target_height: int = 720,
    target_fps: int = 24,
    include_audio_track: bool = True,
    preserve_clip_audio: bool = True,
    audio_crossfade_ms: int = 0,
    normalize_loudness: bool = True,
) -> dict[str, Any]:
    if not clips:
        raise RigSlateError(
            "Rough-cut timeline export requires at least one clip.",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Add Clips to Timeline",
        )

    if not _is_positive_int(target_width) or not _is_positive_int(target_height):
        raise RigSlateError(
            f"Export dimensions must be positive integers (got {target_width}x{target_height}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )

    if (
        isinstance(target_fps, bool)
        or not isinstance(target_fps, int)
        or not (8 <= target_fps <= 60)
    ):
        raise RigSlateError(
            f"Export target_fps must be between 8 and 60 (got {target_fps}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )

    if (
        isinstance(audio_crossfade_ms, bool)
        or not isinstance(audio_crossfade_ms, int)
        or audio_crossfade_ms not in VALID_AUDIO_CROSSFADE_MS
    ):
        raise RigSlateError(
            f"Export audio_crossfade_ms must be one of 0, 150, or 300 (got {audio_crossfade_ms}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )

    for idx, clip in enumerate(clips):
        if not _is_non_negative_int(clip.trim_in_ms):
            raise RigSlateError(
                f"Timeline clip {idx} has negative or invalid trim_in_ms ({clip.trim_in_ms}).",
                error_code="INVALID_TIMELINE",
                status_code=400,
                primary_action="Check Timeline Trim",
            )
        if clip.trim_out_ms is not None and (
            not _is_positive_int(clip.trim_out_ms) or clip.trim_out_ms <= clip.trim_in_ms
        ):
            raise RigSlateError(
                f"Timeline clip {idx} has invalid trim range "
                f"(trim_in_ms={clip.trim_in_ms}, trim_out_ms={clip.trim_out_ms}).",
                error_code="INVALID_TIMELINE",
                status_code=400,
                primary_action="Check Timeline Trim",
            )

    missing_path = await asyncio.to_thread(
        _find_missing_clip_path_sync,
        [clip.source_path for clip in clips],
    )
    if missing_path is not None:
        raise RigSlateError(
            f"Timeline clip source file does not exist: {missing_path}",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Timeline Clips",
        )

    ffmpeg_bin = _require_ffmpeg()
    aligned_width = snap_to_stride(target_width, 2)
    aligned_height = snap_to_stride(target_height, 2)

    await asyncio.to_thread(dest_mp4.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_mp4.with_name(f"{dest_mp4.stem}.tmp.mp4")

    clip_filters: list[str] = []
    for idx, clip in enumerate(clips):
        start_sec = clip.trim_in_ms / 1000.0
        if clip.trim_out_ms is not None:
            end_sec = clip.trim_out_ms / 1000.0
            trim_expr = f"trim=start={start_sec:.3f}:end={end_sec:.3f}"
        else:
            trim_expr = f"trim=start={start_sec:.3f}"

        clip_filters.append(
            f"[{idx}:v]{trim_expr},setpts=PTS-STARTPTS,"
            f"scale={aligned_width}:{aligned_height}:force_original_aspect_ratio=decrease,"
            f"pad={aligned_width}:{aligned_height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"setsar=1,fps={target_fps},format=yuv420p[v{idx}]"
        )

    concat_inputs = "".join(f"[v{idx}]" for idx in range(len(clips)))
    clip_filters.append(f"{concat_inputs}concat=n={len(clips)}:v=1:a=0[vout]")

    audible_clip_count = 0
    normalized_clip_count = 0
    use_preserved_audio = include_audio_track and preserve_clip_audio

    if use_preserved_audio:
        clip_has_audio: list[bool] = []
        clip_can_normalize: list[bool] = []
        clip_end_secs: list[float | None] = []
        trimmed_secs: list[float] = []
        for clip in clips:
            clip_sync, clip_probe = await asyncio.gather(
                probe_av_sync(clip.source_path),
                probe_media(clip.source_path),
            )
            has_a = bool(clip_sync.get("has_audio"))
            clip_has_audio.append(has_a)

            if has_a and normalize_loudness:
                clip_vol = await detect_audio_volume(clip.source_path)
                # Guard loudnorm against all-zero digital silence streams, which trigger
                # NaN/Inf samples in FFmpeg's EBU R128 filter.
                clip_can_normalize.append(bool(clip_vol.get("audible")))
            else:
                clip_can_normalize.append(False)

            probed_sec = _parse_optional_positive_float(clip_sync.get("video_duration_sec"))
            if probed_sec is None:
                probed_duration_ms = clip_probe.get("duration_ms")
                if (
                    isinstance(probed_duration_ms, int)
                    and not isinstance(probed_duration_ms, bool)
                    and probed_duration_ms > 0
                ):
                    probed_sec = probed_duration_ms / 1000.0

            start_sec = clip.trim_in_ms / 1000.0
            if clip.trim_out_ms is not None:
                requested_end_sec = clip.trim_out_ms / 1000.0
                end_sec = (
                    min(requested_end_sec, probed_sec)
                    if probed_sec is not None
                    else requested_end_sec
                )
            else:
                end_sec = probed_sec if probed_sec is not None else 5.0
            clip_end_secs.append(
                end_sec if (clip.trim_out_ms is not None or probed_sec is not None) else None
            )
            trimmed_secs.append(max(0.1, end_sec - start_sec))

        audible_clip_count = sum(1 for has_a in clip_has_audio if has_a)

        for idx, clip in enumerate(clips):
            start_sec = clip.trim_in_ms / 1000.0
            if clip_has_audio[idx]:
                bound_end_sec = clip_end_secs[idx]
                if bound_end_sec is not None and bound_end_sec > start_sec:
                    atrim_expr = f"atrim=start={start_sec:.4f}:end={bound_end_sec:.4f}"
                else:
                    atrim_expr = f"atrim=start={start_sec:.4f}"
                audio_chain = (
                    f"[{idx}:a]{atrim_expr},asetpts=PTS-STARTPTS,"
                    "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
                )
                if normalize_loudness and clip_can_normalize[idx]:
                    audio_chain += (
                        ",loudnorm=I=-18:TP=-1.5:LRA=11,"
                        "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
                    )
                    normalized_clip_count += 1
                clip_filters.append(f"{audio_chain}[a{idx}]")
            else:
                clip_filters.append(
                    f"anullsrc=r=48000:cl=stereo,atrim=duration={trimmed_secs[idx]:.4f},"
                    f"asetpts=PTS-STARTPTS,aformat=sample_fmts=fltp:channel_layouts=stereo[a{idx}]"
                )

        total_video_sec = max(0.1, sum(trimmed_secs))
        bounded_pad = (
            f"apad=whole_dur={total_video_sec:.4f},"
            f"atrim=0:{total_video_sec:.4f},"
            "asetpts=PTS-STARTPTS"
        )

        if len(clips) == 1:
            clip_filters.append(f"[a0]{bounded_pad}[aout]")
        elif audio_crossfade_ms == 0:
            concat_a_inputs = "".join(f"[a{idx}]" for idx in range(len(clips)))
            clip_filters.append(
                f"{concat_a_inputs}concat=n={len(clips)}:v=0:a=1,{bounded_pad}[aout]"
            )
        else:
            prev_label = "[a0]"
            accum_sec = trimmed_secs[0]
            for idx in range(1, len(clips)):
                xfade_sec = round(
                    min(audio_crossfade_ms / 1000.0, 0.35 * min(accum_sec, trimmed_secs[idx])),
                    4,
                )
                if xfade_sec >= 0.01:
                    join_expr = f"acrossfade=d={xfade_sec:.4f}:c1=tri:c2=tri"
                    accum_sec = accum_sec + trimmed_secs[idx] - xfade_sec
                else:
                    join_expr = "concat=n=2:v=0:a=1"
                    accum_sec = accum_sec + trimmed_secs[idx]

                if idx == len(clips) - 1:
                    clip_filters.append(f"{prev_label}[a{idx}]{join_expr},{bounded_pad}[aout]")
                else:
                    next_label = f"[ax{idx}]"
                    clip_filters.append(f"{prev_label}[a{idx}]{join_expr}{next_label}")
                    prev_label = next_label

    filter_complex = ";".join(clip_filters)

    cmd: list[str] = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
    for clip in clips:
        cmd.extend(["-i", str(clip.source_path)])

    if include_audio_track and not preserve_clip_audio:
        # Silent stereo track ensures players requiring A/V muxing accept video-only takes.
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
            ]
        )

    cmd.extend(["-filter_complex", filter_complex, "-map", "[vout]"])

    if use_preserved_audio:
        # apad + -shortest keeps full concatenated video length across acrossfade overlaps.
        cmd.extend(
            [
                "-map",
                "[aout]",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
            ]
        )
    elif include_audio_track:
        audio_input_idx = len(clips)
        cmd.extend(
            [
                "-map",
                f"{audio_input_idx}:a",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
            ]
        )

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
    )

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        tmp_exists = await asyncio.to_thread(tmp_path.exists)
        if proc.returncode != 0 or not tmp_exists:
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RigSlateError(
                f"FFmpeg rough-cut reel export failed with exit code {proc.returncode}.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=500,
                primary_action="Inspect Media Logs",
                diagnostic_detail=stderr_text or None,
            )

        await asyncio.to_thread(os.replace, tmp_path, dest_mp4)
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_path)
        raise

    codec_info = await validate_video_codec(dest_mp4)
    probe, av_sync = await asyncio.gather(
        probe_media(dest_mp4),
        probe_av_sync(dest_mp4),
    )
    audio_mean_volume_db: float | None = None
    if include_audio_track:
        audio_vol = await detect_audio_volume(dest_mp4)
        raw_mean_db = audio_vol.get("mean_volume_db")
        if isinstance(raw_mean_db, (int, float)) and not isinstance(raw_mean_db, bool):
            audio_mean_volume_db = float(raw_mean_db)

    effective_crossfade_ms = (
        audio_crossfade_ms
        if (include_audio_track and preserve_clip_audio and len(clips) > 1)
        else 0
    )
    return {
        "path": str(dest_mp4),
        "width": probe.get("width") if probe.get("width") is not None else codec_info["width"],
        "height": probe.get("height") if probe.get("height") is not None else codec_info["height"],
        "duration_ms": (
            probe.get("duration_ms")
            if probe.get("duration_ms") is not None
            else codec_info["duration_ms"]
        ),
        "fps": probe.get("fps") if probe.get("fps") is not None else codec_info["fps"],
        "codec_name": codec_info["codec_name"],
        "has_audio": include_audio_track,
        "clip_count": len(clips),
        "audio_crossfade_ms": effective_crossfade_ms,
        "audio_mean_volume_db": audio_mean_volume_db,
        "audible_clip_count": audible_clip_count,
        "av_sync_delta_ms": av_sync["av_sync_delta_ms"],
        "loudness_normalized": bool(
            use_preserved_audio and normalize_loudness and normalized_clip_count > 0
        ),
    }
