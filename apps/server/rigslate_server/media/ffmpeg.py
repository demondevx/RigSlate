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
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

try:
    from PIL import ImageCms as _pil_image_cms
except ImportError:
    _pil_image_cms = None  # type: ignore[assignment]

from rigslate_server.errors import RigSlateError
from rigslate_server.media.luts import (
    escape_ffmpeg_lut_path,
    resolve_lut_path,
)
from rigslate_server.media.subtitles import (
    SubtitleSegment,
    parse_srt,
    render_subtitle_overlay_png,
    render_title_slate_png,
    write_srt_file,
)

logger = logging.getLogger(__name__)

HASH_CHUNK_BYTES = 1024 * 1024
MIN_WAN_FRAMES = 17
HIGH_RES_TIERS = frozenset({"tier_std_16g", "tier_pro_24g"})
STATIC_IMAGE_CODECS = frozenset({"png", "mjpeg", "webp", "bmp", "tiff"})
VALID_VIDEO_CODECS = frozenset({"h264", "hevc"})
VALID_INTERPOLATION_FPS = frozenset({0, 24, 48, 60})
VALID_AUDIO_CROSSFADE_MS = frozenset({0, 150, 300})
VALID_VIDEO_TRANSITIONS = frozenset({"cut", "dissolve", "dip_to_black", "whip"})
VALID_DELIVERY_ASPECTS = frozenset({"source", "16:9", "2.39:1", "9:16"})
VALID_FRAMING_MODES = frozenset({"cover", "contain"})
_XFADE_MAP: dict[str, str] = {
    "dissolve": "fade",
    "dip_to_black": "fadeblack",
    "whip": "slideleft",
}
_MIN_TRANSITION_MS = 0
_MAX_TRANSITION_MS = 1000
_DEFAULT_TRANSITION_MS = 400
_MIN_XFADE_DURATION_SEC = 0.04
_MIN_OPENING_TITLE_SEC = 1.0
_MAX_OPENING_TITLE_SEC = 6.0
_MIN_END_CREDITS_SEC = 1.0
_MAX_END_CREDITS_SEC = 8.0
_SLATE_FADE_SEC = 0.35
AUDIO_AUDIBLE_THRESHOLD_DB = -60.0
LAB_MATCH_DEFAULT_STRENGTH = 0.65
LAB_MATCH_SCALE_MIN = 0.75
LAB_MATCH_SCALE_MAX = 1.35
_LAB_STD_EPSILON = 1e-4
_LAB_L_BYTE_TO_STAR = 100.0 / 255.0
_LAB_AB_BYTE_OFFSET = 128.0
_IDENTITY_BYTE_LUT: list[int] = list(range(256))
_SRGB_TO_LINEAR_LUT: tuple[float, ...] = tuple(
    (idx / 255.0) / 12.92 if (idx / 255.0) <= 0.04045 else (((idx / 255.0) + 0.055) / 1.055) ** 2.4
    for idx in range(256)
)
_XYZ_D65_X = 0.95047
_XYZ_D65_Y = 1.00000
_XYZ_D65_Z = 1.08883
_LAB_DELTA = 6.0 / 29.0
_LAB_EPSILON = _LAB_DELTA**3
_LAB_KAPPA_INV = 1.0 / (3.0 * (_LAB_DELTA**2))
_LAB_OFFSET = 4.0 / 29.0
_CMS_THREAD_LOCAL = threading.local()
MAX_REEL_CLIPS = 100
_REEL_CHUNK_CLIP_LIMIT = 12
_REEL_PROBE_CONCURRENCY = 8
DEFAULT_MUSIC_GAIN_DB = -12.0
DEFAULT_SFX_GAIN_DB = -6.0
MIN_STEM_GAIN_DB = -36.0
MAX_STEM_GAIN_DB = 6.0
DEFAULT_DUCKING_DB = -10.0
MIN_DUCKING_DB = -24.0
MAX_DUCKING_DB = 0.0
DUCKING_DISABLE_THRESHOLD_DB = -0.5
DEFAULT_TARGET_LUFS = -16.0
MIN_TARGET_LUFS = -24.0
MAX_TARGET_LUFS = -12.0
_SUBTITLE_OVERLAY_CHUNK_SIZE = 24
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
    "inputs/audio",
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


async def resample_video_fps_atomic(src: Path, dest: Path, target_fps: int) -> Path:
    """Resample video to target_fps atomically while preserving audio when present."""
    if not await asyncio.to_thread(src.is_file):
        raise FileNotFoundError(f"Source video file does not exist: {src}")

    if (
        isinstance(target_fps, bool)
        or not isinstance(target_fps, int)
        or not (8 <= target_fps <= 60)
    ):
        raise RigSlateError(
            f"Resample target_fps must be between 8 and 60 (got {target_fps}).",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=400,
            primary_action="Check Render Settings",
        )

    ffmpeg_bin = _require_ffmpeg()
    src_has_audio = await _has_audio_stream(src)
    await asyncio.to_thread(dest.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.stem}.fps.tmp.mp4")

    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-vf",
        f"fps={target_fps},format=yuv420p",
    ]
    if src_has_audio:
        cmd.extend(["-map", "0:a:0", "-c:a", "copy"])
    else:
        cmd.append("-an")
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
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
                f"FFmpeg FPS resample failed with exit code {proc.returncode}.",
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


def _cie76_delta_e(
    first_lab: tuple[float, float, float],
    second_lab: tuple[float, float, float],
) -> float:
    dl = first_lab[0] - second_lab[0]
    da = first_lab[1] - second_lab[1]
    db = first_lab[2] - second_lab[2]
    return math.sqrt(dl * dl + da * da + db * db)


def _clamp_scale_ratio(anchor_std: float, source_std: float) -> float:
    raw_ratio = anchor_std / max(source_std, _LAB_STD_EPSILON)
    return min(LAB_MATCH_SCALE_MAX, max(LAB_MATCH_SCALE_MIN, raw_ratio))


def _srgb_to_lab_pixel(r_val: int, g_val: int, b_val: int) -> tuple[float, float, float]:
    rl = _SRGB_TO_LINEAR_LUT[r_val]
    gl = _SRGB_TO_LINEAR_LUT[g_val]
    bl = _SRGB_TO_LINEAR_LUT[b_val]

    x_norm = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / _XYZ_D65_X
    y_norm = (0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl) / _XYZ_D65_Y
    z_norm = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / _XYZ_D65_Z

    fx = x_norm ** (1.0 / 3.0) if x_norm > _LAB_EPSILON else (x_norm * _LAB_KAPPA_INV + _LAB_OFFSET)
    fy = y_norm ** (1.0 / 3.0) if y_norm > _LAB_EPSILON else (y_norm * _LAB_KAPPA_INV + _LAB_OFFSET)
    fz = z_norm ** (1.0 / 3.0) if z_norm > _LAB_EPSILON else (z_norm * _LAB_KAPPA_INV + _LAB_OFFSET)

    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return (l_star, a_star, b_star)


def _linear_to_srgb_byte(linear_val: float) -> int:
    clamped = 0.0 if linear_val <= 0.0 else 1.0 if linear_val >= 1.0 else linear_val
    encoded = 12.92 * clamped if clamped <= 0.0031308 else 1.055 * (clamped ** (1.0 / 2.4)) - 0.055
    byte_val = round(encoded * 255.0)
    return 0 if byte_val < 0 else 255 if byte_val > 255 else byte_val


def _lab_to_srgb_pixel(l_star: float, a_star: float, b_star: float) -> tuple[int, int, int]:
    fy = (l_star + 16.0) / 116.0
    fx = fy + (a_star / 500.0)
    fz = fy - (b_star / 200.0)

    x_norm = fx**3 if fx > _LAB_DELTA else 3.0 * (_LAB_DELTA**2) * (fx - _LAB_OFFSET)
    y_norm = fy**3 if fy > _LAB_DELTA else 3.0 * (_LAB_DELTA**2) * (fy - _LAB_OFFSET)
    z_norm = fz**3 if fz > _LAB_DELTA else 3.0 * (_LAB_DELTA**2) * (fz - _LAB_OFFSET)

    x_val = x_norm * _XYZ_D65_X
    y_val = y_norm * _XYZ_D65_Y
    z_val = z_norm * _XYZ_D65_Z

    rl = 3.2404542 * x_val - 1.5371385 * y_val - 0.4985314 * z_val
    gl = -0.9692660 * x_val + 1.8760108 * y_val + 0.0415560 * z_val
    bl = 0.0556434 * x_val - 0.2040259 * y_val + 1.0572252 * z_val
    return (
        _linear_to_srgb_byte(rl),
        _linear_to_srgb_byte(gl),
        _linear_to_srgb_byte(bl),
    )


def _compute_lab_stats_python(
    rgb_img: Image.Image,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    raw = rgb_img.tobytes()
    pixel_count = len(raw) // 3
    if pixel_count <= 0:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    sum_l = 0.0
    sum_a = 0.0
    sum_b = 0.0
    sum_l2 = 0.0
    sum_a2 = 0.0
    sum_b2 = 0.0

    for offset in range(0, len(raw), 3):
        l_val, a_val, b_val = _srgb_to_lab_pixel(raw[offset], raw[offset + 1], raw[offset + 2])
        sum_l += l_val
        sum_a += a_val
        sum_b += b_val
        sum_l2 += l_val * l_val
        sum_a2 += a_val * a_val
        sum_b2 += b_val * b_val

    inv_n = 1.0 / pixel_count
    mean_l = sum_l * inv_n
    mean_a = sum_a * inv_n
    mean_b = sum_b * inv_n
    std_l = math.sqrt(max(0.0, sum_l2 * inv_n - mean_l * mean_l))
    std_a = math.sqrt(max(0.0, sum_a2 * inv_n - mean_a * mean_a))
    std_b = math.sqrt(max(0.0, sum_b2 * inv_n - mean_b * mean_b))
    return ((mean_l, mean_a, mean_b), (std_l, std_a, std_b))


def _match_frame_color_lab_python(
    src_rgb: Image.Image,
    anchor_rgb: Image.Image,
    strength: float,
    *,
    same_image: bool,
) -> tuple[
    Image.Image, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
]:
    src_means, src_stds = _compute_lab_stats_python(src_rgb)
    if same_image:
        anc_means, anc_stds = src_means, src_stds
    else:
        anc_means, anc_stds = _compute_lab_stats_python(anchor_rgb)

    if strength == 0.0:
        return src_rgb, anc_means, src_means, src_means

    ratio_l = _clamp_scale_ratio(anc_stds[0], src_stds[0])
    ratio_a = _clamp_scale_ratio(anc_stds[1], src_stds[1])
    ratio_b = _clamp_scale_ratio(anc_stds[2], src_stds[2])
    one_minus_s = 1.0 - strength

    raw = src_rgb.tobytes()
    out_buf = bytearray(len(raw))
    sum_l = 0.0
    sum_a = 0.0
    sum_b = 0.0
    pixel_count = len(raw) // 3

    for offset in range(0, len(raw), 3):
        l_val, a_val, b_val = _srgb_to_lab_pixel(raw[offset], raw[offset + 1], raw[offset + 2])
        trans_l = (l_val - src_means[0]) * ratio_l + anc_means[0]
        trans_a = (a_val - src_means[1]) * ratio_a + anc_means[1]
        trans_b = (b_val - src_means[2]) * ratio_b + anc_means[2]

        new_l = min(100.0, max(0.0, one_minus_s * l_val + strength * trans_l))
        new_a = min(127.0, max(-128.0, one_minus_s * a_val + strength * trans_a))
        new_b = min(127.0, max(-128.0, one_minus_s * b_val + strength * trans_b))

        sum_l += new_l
        sum_a += new_a
        sum_b += new_b
        out_r, out_g, out_b = _lab_to_srgb_pixel(new_l, new_a, new_b)
        out_buf[offset] = out_r
        out_buf[offset + 1] = out_g
        out_buf[offset + 2] = out_b

    out_img = Image.frombytes("RGB", src_rgb.size, bytes(out_buf))
    inv_n = 1.0 / max(1, pixel_count)
    after_means = (sum_l * inv_n, sum_a * inv_n, sum_b * inv_n)
    return out_img, anc_means, src_means, after_means


def _get_cms_lab_transforms() -> tuple[Any, Any] | None:
    cached: Any = getattr(_CMS_THREAD_LOCAL, "lab_transforms", None)
    if cached is not None:
        return (cached[0], cached[1])
    if getattr(_CMS_THREAD_LOCAL, "cms_unavailable", False) or _pil_image_cms is None:
        _CMS_THREAD_LOCAL.cms_unavailable = True
        return None

    try:
        srgb_profile = _pil_image_cms.createProfile("sRGB")
        lab_profile = _pil_image_cms.createProfile("LAB")
        rgb_to_lab = _pil_image_cms.buildTransformFromOpenProfiles(
            srgb_profile,
            lab_profile,
            "RGB",
            "LAB",
            renderingIntent=_pil_image_cms.Intent.RELATIVE_COLORIMETRIC,
            flags=_pil_image_cms.Flags.NONE,
        )
        lab_to_rgb = _pil_image_cms.buildTransformFromOpenProfiles(
            lab_profile,
            srgb_profile,
            "LAB",
            "RGB",
            renderingIntent=_pil_image_cms.Intent.RELATIVE_COLORIMETRIC,
            flags=_pil_image_cms.Flags.NONE,
        )
    except (_pil_image_cms.PyCMSError, OSError, RuntimeError, ValueError):
        _CMS_THREAD_LOCAL.cms_unavailable = True
        return None

    pair = (rgb_to_lab, lab_to_rgb)
    _CMS_THREAD_LOCAL.lab_transforms = pair
    return pair


def _lab_stat_to_cielab_means(stat: ImageStat.Stat) -> tuple[float, float, float]:
    return (
        float(stat.mean[0]) * _LAB_L_BYTE_TO_STAR,
        float(stat.mean[1]) - _LAB_AB_BYTE_OFFSET,
        float(stat.mean[2]) - _LAB_AB_BYTE_OFFSET,
    )


def _build_reinhard_channel_lut(
    src_mean: float,
    anchor_mean: float,
    scale_ratio: float,
    strength: float,
    *,
    bias_toward_anchor: bool = False,
) -> list[int]:
    lut: list[int] = []
    one_minus_s = 1.0 - strength
    for val in range(256):
        transferred = (val - src_mean) * scale_ratio + anchor_mean
        blended = one_minus_s * val + strength * transferred
        if bias_toward_anchor:
            if anchor_mean < src_mean and blended < val:
                rounded = math.floor(blended)
            elif anchor_mean > src_mean and blended > val:
                rounded = math.ceil(blended)
            else:
                rounded = round(blended)
        else:
            rounded = round(blended)
        lut.append(0 if rounded < 0 else 255 if rounded > 255 else rounded)
    return lut


def _match_frame_color_lab_cms(
    src_rgb: Image.Image,
    anchor_rgb: Image.Image,
    strength: float,
    *,
    same_image: bool,
    rgb_to_lab: Any,
    lab_to_rgb: Any,
) -> tuple[
    Image.Image, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
]:
    assert _pil_image_cms is not None
    src_lab = _pil_image_cms.applyTransform(src_rgb, rgb_to_lab)
    if src_lab is None:
        raise RigSlateError(
            "LittleCMS sRGB-to-LAB conversion returned no image.",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=500,
            primary_action="Inspect Media Logs",
        )
    src_stat = ImageStat.Stat(src_lab)

    if same_image:
        anc_stat = src_stat
    else:
        anc_lab = _pil_image_cms.applyTransform(anchor_rgb, rgb_to_lab)
        if anc_lab is None:
            raise RigSlateError(
                "LittleCMS anchor sRGB-to-LAB conversion returned no image.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=500,
                primary_action="Inspect Media Logs",
            )
        anc_stat = ImageStat.Stat(anc_lab)

    src_means_lab = _lab_stat_to_cielab_means(src_stat)
    anc_means_lab = _lab_stat_to_cielab_means(anc_stat)
    if strength == 0.0:
        return src_rgb, anc_means_lab, src_means_lab, src_means_lab

    ratio_l = _clamp_scale_ratio(
        float(anc_stat.stddev[0]) * _LAB_L_BYTE_TO_STAR,
        float(src_stat.stddev[0]) * _LAB_L_BYTE_TO_STAR,
    )
    ratio_a = _clamp_scale_ratio(float(anc_stat.stddev[1]), float(src_stat.stddev[1]))
    ratio_b = _clamp_scale_ratio(float(anc_stat.stddev[2]), float(src_stat.stddev[2]))

    lut_l = _build_reinhard_channel_lut(
        float(src_stat.mean[0]),
        float(anc_stat.mean[0]),
        ratio_l,
        strength,
    )
    lut_a = _build_reinhard_channel_lut(
        float(src_stat.mean[1]),
        float(anc_stat.mean[1]),
        ratio_a,
        strength,
    )
    lut_b = _build_reinhard_channel_lut(
        float(src_stat.mean[2]),
        float(anc_stat.mean[2]),
        ratio_b,
        strength,
    )

    matched_lab = src_lab.point(lut_l + lut_a + lut_b)
    after_stat = ImageStat.Stat(matched_lab)
    after_means_lab = _lab_stat_to_cielab_means(after_stat)

    delta_e_before = _cie76_delta_e(src_means_lab, anc_means_lab)
    delta_e_after = _cie76_delta_e(after_means_lab, anc_means_lab)

    if delta_e_before > 0.5 and delta_e_after >= delta_e_before:
        lut_l = _build_reinhard_channel_lut(
            float(src_stat.mean[0]),
            float(anc_stat.mean[0]),
            ratio_l,
            strength,
            bias_toward_anchor=abs(float(anc_stat.mean[0]) - float(src_stat.mean[0])) > 0.25,
        )
        lut_a = _build_reinhard_channel_lut(
            float(src_stat.mean[1]),
            float(anc_stat.mean[1]),
            ratio_a,
            strength,
            bias_toward_anchor=abs(float(anc_stat.mean[1]) - float(src_stat.mean[1])) > 0.25,
        )
        lut_b = _build_reinhard_channel_lut(
            float(src_stat.mean[2]),
            float(anc_stat.mean[2]),
            ratio_b,
            strength,
            bias_toward_anchor=abs(float(anc_stat.mean[2]) - float(src_stat.mean[2])) > 0.25,
        )
        matched_lab = src_lab.point(lut_l + lut_a + lut_b)
        after_stat = ImageStat.Stat(matched_lab)
        after_means_lab = _lab_stat_to_cielab_means(after_stat)

    if lut_l == _IDENTITY_BYTE_LUT and lut_a == _IDENTITY_BYTE_LUT and lut_b == _IDENTITY_BYTE_LUT:
        return src_rgb, anc_means_lab, src_means_lab, src_means_lab

    out_rgb = _pil_image_cms.applyTransform(matched_lab, lab_to_rgb)
    if out_rgb is None:
        raise RigSlateError(
            "LittleCMS LAB-to-sRGB conversion returned no image.",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=500,
            primary_action="Inspect Media Logs",
        )
    return out_rgb, anc_means_lab, src_means_lab, after_means_lab


def _write_atomic_png_sync(image: Image.Image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".tmp.png",
        dir=str(output_path.parent),
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        image.save(tmp_path, format="PNG", compress_level=1)
        os.replace(tmp_path, output_path)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise


def _copy_frame_atomic_sync(source_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".tmp.png",
        dir=str(output_path.parent),
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(source_path, tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise


def match_frame_color_lab(
    source_frame_path: Path,
    anchor_frame_path: Path,
    output_path: Path,
    strength: float = LAB_MATCH_DEFAULT_STRENGTH,
) -> dict[str, float]:
    """Match a continuation frame's CIELAB luminance and color distribution to an anchor frame."""
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise ValueError(f"strength must be a numeric float, got {strength!r}")
    raw_strength = float(strength)
    if not math.isfinite(raw_strength):
        raise ValueError(f"strength must be finite, got {strength!r}")
    clamped_strength = min(1.0, max(0.0, raw_strength))

    if not source_frame_path.is_file():
        raise FileNotFoundError(f"Source frame does not exist: {source_frame_path}")
    if not anchor_frame_path.is_file():
        raise FileNotFoundError(f"Anchor frame does not exist: {anchor_frame_path}")

    try:
        with Image.open(source_frame_path) as src_opened:
            src_format = src_opened.format
            src_rgb = src_opened.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise RigSlateError(
            "Source frame could not be decoded for CIELAB color matching.",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=422,
            primary_action="Inspect Media Logs",
            diagnostic_detail=str(exc),
        ) from exc

    try:
        same_file = source_frame_path.resolve() == anchor_frame_path.resolve()
    except OSError:
        same_file = False

    if same_file:
        anchor_rgb = src_rgb
    else:
        try:
            with Image.open(anchor_frame_path) as anc_opened:
                anchor_rgb = anc_opened.convert("RGB")
        except (OSError, UnidentifiedImageError) as exc:
            raise RigSlateError(
                "Anchor frame could not be decoded for CIELAB color matching.",
                error_code="MEDIA_PIPELINE_ERROR",
                status_code=422,
                primary_action="Inspect Media Logs",
                diagnostic_detail=str(exc),
            ) from exc

    cms_pair = _get_cms_lab_transforms()
    if cms_pair is not None:
        rgb_to_lab, lab_to_rgb = cms_pair
        out_rgb, anc_means, before_means, after_means = _match_frame_color_lab_cms(
            src_rgb,
            anchor_rgb,
            clamped_strength,
            same_image=same_file,
            rgb_to_lab=rgb_to_lab,
            lab_to_rgb=lab_to_rgb,
        )
    else:
        out_rgb, anc_means, before_means, after_means = _match_frame_color_lab_python(
            src_rgb,
            anchor_rgb,
            clamped_strength,
            same_image=same_file,
        )

    if clamped_strength == 0.0:
        if src_format == "PNG" or output_path.suffix.lower() != ".png":
            _copy_frame_atomic_sync(source_frame_path, output_path)
        else:
            _write_atomic_png_sync(src_rgb, output_path)
        delta_e_before = _cie76_delta_e(before_means, anc_means)
        return {
            "anchor_l_mean": round(anc_means[0], 4),
            "before_l_mean": round(before_means[0], 4),
            "after_l_mean": round(before_means[0], 4),
            "delta_e_before": round(delta_e_before, 4),
            "delta_e_after": round(delta_e_before, 4),
            "strength": 0.0,
        }

    _write_atomic_png_sync(out_rgb, output_path)
    delta_e_before = _cie76_delta_e(before_means, anc_means)
    delta_e_after = _cie76_delta_e(after_means, anc_means)
    return {
        "anchor_l_mean": round(anc_means[0], 4),
        "before_l_mean": round(before_means[0], 4),
        "after_l_mean": round(after_means[0], 4),
        "delta_e_before": round(delta_e_before, 4),
        "delta_e_after": round(delta_e_after, 4),
        "strength": round(clamped_strength, 4),
    }


async def match_frame_color_lab_async(
    source_frame_path: Path,
    anchor_frame_path: Path,
    output_path: Path,
    strength: float = LAB_MATCH_DEFAULT_STRENGTH,
) -> dict[str, float]:
    """Run CIELAB color and luminance drift matching on a worker thread."""
    return await asyncio.to_thread(
        match_frame_color_lab,
        source_frame_path,
        anchor_frame_path,
        output_path,
        strength,
    )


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


def resolve_delivery_dimensions(
    delivery_aspect: str | None,
    fallback_width: int,
    fallback_height: int,
) -> tuple[int, int]:
    """Resolve even target export dimensions for a delivery aspect preset or source fallback."""
    if not _is_positive_int(fallback_width) or not _is_positive_int(fallback_height):
        raise RigSlateError(
            f"Export dimensions must be positive integers "
            f"(got {fallback_width}x{fallback_height}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )

    if delivery_aspect is None:
        return (snap_to_stride(fallback_width, 2), snap_to_stride(fallback_height, 2))

    if not isinstance(delivery_aspect, str):
        raise RigSlateError(
            f"Unsupported delivery_aspect '{delivery_aspect}' "
            "(expected one of source, 16:9, 2.39:1, 9:16).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )

    normalized = delivery_aspect.strip()
    if normalized in ("", "source"):
        return (snap_to_stride(fallback_width, 2), snap_to_stride(fallback_height, 2))

    if normalized not in VALID_DELIVERY_ASPECTS:
        raise RigSlateError(
            f"Unsupported delivery_aspect '{delivery_aspect}' "
            "(expected one of source, 16:9, 2.39:1, 9:16).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )

    is_hd = max(fallback_width, fallback_height) >= 1600
    if normalized == "16:9":
        return (1920, 1080) if is_hd else (1280, 720)
    if normalized == "2.39:1":
        return (1920, 804) if is_hd else (1280, 536)
    return (1080, 1920) if is_hd else (720, 1280)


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


@dataclass(frozen=True, slots=True)
class _ClipAudioPlan:
    has_audio: bool
    can_normalize: bool
    bound_end_sec: float | None
    snapped_dur_sec: float


def _is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _find_missing_clip_path_sync(paths: list[Path]) -> Path | None:
    for path in paths:
        if not path.is_file():
            return path
    return None


def _escape_concat_demuxer_path(path: Path) -> str:
    escaped = path.as_posix().replace("'", "'\\''")
    return f"file '{escaped}'"


async def _probe_reel_clip_audio_plans(
    clips: list[TimelineClipSpec],
    *,
    target_fps: int,
    normalize_loudness: bool,
) -> list[_ClipAudioPlan]:
    unique_paths = list(dict.fromkeys(clip.source_path for clip in clips))
    sem = asyncio.Semaphore(_REEL_PROBE_CONCURRENCY)
    probed_cache: dict[Path, tuple[bool, bool, float | None]] = {}

    async def _probe_one(path: Path) -> tuple[Path, tuple[bool, bool, float | None]]:
        async with sem:
            clip_sync, clip_probe = await asyncio.gather(
                probe_av_sync(path),
                probe_media(path),
            )
            has_a = bool(clip_sync.get("has_audio"))
            can_norm = False
            if has_a and normalize_loudness:
                clip_vol = await detect_audio_volume(path)
                # Guard loudnorm against all-zero digital silence streams, which trigger
                # NaN/Inf samples in FFmpeg's EBU R128 filter.
                can_norm = bool(clip_vol.get("audible"))

            probed_sec = _parse_optional_positive_float(clip_sync.get("video_duration_sec"))
            if probed_sec is None:
                probed_duration_ms = clip_probe.get("duration_ms")
                if (
                    isinstance(probed_duration_ms, int)
                    and not isinstance(probed_duration_ms, bool)
                    and probed_duration_ms > 0
                ):
                    probed_sec = probed_duration_ms / 1000.0
            return path, (has_a, can_norm, probed_sec)

    results = await asyncio.gather(*(_probe_one(path) for path in unique_paths))
    for path, info in results:
        probed_cache[path] = info

    plans: list[_ClipAudioPlan] = []
    for clip in clips:
        has_a, can_norm, probed_sec = probed_cache[clip.source_path]
        start_sec = clip.trim_in_ms / 1000.0
        if clip.trim_out_ms is not None:
            requested_end_sec = clip.trim_out_ms / 1000.0
            end_sec = (
                min(requested_end_sec, probed_sec) if probed_sec is not None else requested_end_sec
            )
        else:
            end_sec = probed_sec if probed_sec is not None else 5.0

        bound_end = end_sec if (clip.trim_out_ms is not None or probed_sec is not None) else None
        raw_trimmed_sec = max(0.1, end_sec - start_sec)
        snapped_frames = max(1, math.floor(raw_trimmed_sec * target_fps + 1e-6))
        snapped_dur = snapped_frames / target_fps
        plans.append(
            _ClipAudioPlan(
                has_audio=has_a,
                can_normalize=can_norm,
                bound_end_sec=bound_end,
                snapped_dur_sec=snapped_dur,
            )
        )
    return plans


def _build_framing_filter(
    aligned_width: int,
    aligned_height: int,
    *,
    delivery_aspect: str,
    framing_mode: str,
) -> str:
    if framing_mode == "cover" and delivery_aspect != "source":
        return (
            f"scale={aligned_width}:{aligned_height}:force_original_aspect_ratio=increase,"
            f"crop={aligned_width}:{aligned_height},setsar=1"
        )
    return (
        f"scale={aligned_width}:{aligned_height}:force_original_aspect_ratio=decrease,"
        f"pad={aligned_width}:{aligned_height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
    )


def _build_reel_batch_filter_complex(
    batch_clips: list[TimelineClipSpec],
    batch_audio_plans: list[_ClipAudioPlan] | None,
    *,
    global_start_index: int,
    total_clip_count: int,
    aligned_width: int,
    aligned_height: int,
    target_fps: int,
    audio_crossfade_ms: int,
    normalize_loudness: bool,
    include_preserved_audio: bool | None = None,
    delivery_aspect: str = "source",
    framing_mode: str = "cover",
    xfade_transition: str | None = None,
    xfade_duration_sec: float = 0.0,
    lut_filter_expr: str | None = None,
) -> str:
    clip_filters: list[str] = []
    batch_count = len(batch_clips)
    use_preserved_audio = (
        (batch_audio_plans is not None)
        if include_preserved_audio is None
        else include_preserved_audio
    )
    use_xfade_mode = bool(
        xfade_transition and xfade_duration_sec >= _MIN_XFADE_DURATION_SEC and total_clip_count >= 2
    )
    apply_batch_xfade = bool(use_xfade_mode and batch_count >= 2 and batch_audio_plans is not None)
    framing_expr = _build_framing_filter(
        aligned_width,
        aligned_height,
        delivery_aspect=delivery_aspect,
        framing_mode=framing_mode,
    )

    for local_idx, clip in enumerate(batch_clips):
        start_sec = clip.trim_in_ms / 1000.0
        if clip.trim_out_ms is not None:
            end_sec = clip.trim_out_ms / 1000.0
            trim_expr = f"trim=start={start_sec:.3f}:end={end_sec:.3f}"
        else:
            trim_expr = f"trim=start={start_sec:.3f}"

        if apply_batch_xfade and batch_audio_plans is not None:
            snapped_frames = max(
                1,
                round(batch_audio_plans[local_idx].snapped_dur_sec * target_fps),
            )
            clip_filters.append(
                f"[{local_idx}:v]{trim_expr},setpts=PTS-STARTPTS,"
                f"{framing_expr},settb=AVTB,fps={target_fps},"
                f"trim=end_frame={snapped_frames},setpts=PTS-STARTPTS,"
                f"format=yuv420p[v{local_idx}]"
            )
        else:
            clip_filters.append(
                f"[{local_idx}:v]{trim_expr},setpts=PTS-STARTPTS,"
                f"{framing_expr},fps={target_fps},format=yuv420p[v{local_idx}]"
            )

    if use_preserved_audio and batch_audio_plans is not None:
        for local_idx, (clip, plan) in enumerate(zip(batch_clips, batch_audio_plans, strict=True)):
            global_idx = global_start_index + local_idx
            start_sec = clip.trim_in_ms / 1000.0
            if plan.has_audio:
                if plan.bound_end_sec is not None and plan.bound_end_sec > start_sec:
                    atrim_expr = f"atrim=start={start_sec:.4f}:end={plan.bound_end_sec:.4f}"
                else:
                    atrim_expr = f"atrim=start={start_sec:.4f}"
                audio_chain = (
                    f"[{local_idx}:a]{atrim_expr},asetpts=PTS-STARTPTS,"
                    "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
                )
                if normalize_loudness and plan.can_normalize:
                    audio_chain += (
                        ",loudnorm=I=-18:TP=-1.5:LRA=11,"
                        "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
                    )
                audio_chain += (
                    f",apad=whole_dur={plan.snapped_dur_sec:.4f},"
                    f"atrim=0:{plan.snapped_dur_sec:.4f},"
                    "asetpts=PTS-STARTPTS"
                )
            else:
                audio_chain = (
                    f"anullsrc=r=48000:cl=stereo,atrim=duration={plan.snapped_dur_sec:.4f},"
                    "asetpts=PTS-STARTPTS,aformat=sample_fmts=fltp:channel_layouts=stereo"
                )

            if not use_xfade_mode and audio_crossfade_ms > 0 and total_clip_count > 1:
                half_fade_sec = round(
                    min(audio_crossfade_ms / 2000.0, 0.35 * plan.snapped_dur_sec),
                    4,
                )
                if half_fade_sec >= 0.005:
                    if global_idx > 0:
                        audio_chain += f",afade=t=in:st=0:d={half_fade_sec:.4f}:curve=tri"
                    if global_idx < total_clip_count - 1:
                        fade_out_start = max(0.0, plan.snapped_dur_sec - half_fade_sec)
                        audio_chain += (
                            f",afade=t=out:st={fade_out_start:.4f}:d={half_fade_sec:.4f}:curve=tri"
                        )

            clip_filters.append(f"{audio_chain}[a{local_idx}]")

    v_final_label = "vout_pre_lut" if lut_filter_expr else "vout"

    if apply_batch_xfade and batch_audio_plans is not None and xfade_transition is not None:
        accumulated_dur = batch_audio_plans[0].snapped_dur_sec
        prev_v = "v0"
        for idx in range(1, batch_count):
            clip_dur = batch_audio_plans[idx].snapped_dur_sec
            offset = max(0.0, round(accumulated_dur - xfade_duration_sec, 4))
            next_v = v_final_label if idx == batch_count - 1 else f"vx{idx}"
            clip_filters.append(
                f"[{prev_v}][v{idx}]xfade=transition={xfade_transition}:"
                f"duration={xfade_duration_sec:.4f}:offset={offset:.4f}[{next_v}]"
            )
            accumulated_dur = accumulated_dur + clip_dur - xfade_duration_sec
            prev_v = next_v

        if use_preserved_audio:
            prev_a = "a0"
            for idx in range(1, batch_count):
                next_a = "aout_raw" if idx == batch_count - 1 else f"ax{idx}"
                clip_filters.append(
                    f"[{prev_a}][a{idx}]acrossfade=d={xfade_duration_sec:.4f}:"
                    f"c1=tri:c2=tri[{next_a}]"
                )
                prev_a = next_a
            clip_filters.append("[aout_raw]asetpts=PTS-STARTPTS[aout]")
    elif not use_preserved_audio:
        if batch_count == 1:
            clip_filters.append(f"[v0]null[{v_final_label}]")
        else:
            concat_v_inputs = "".join(f"[v{idx}]" for idx in range(batch_count))
            clip_filters.append(f"{concat_v_inputs}concat=n={batch_count}:v=1:a=0[{v_final_label}]")
    else:
        # Use a single interleaved concat=n=N:v=1:a=1 filter so video and audio advance in
        # lockstep across clips and never trigger FFmpeg 6.x separate-branch filter queue ENOSPC.
        if batch_count == 1:
            clip_filters.append(f"[v0]null[{v_final_label}]")
            clip_filters.append("[a0]asetpts=PTS-STARTPTS[aout]")
        else:
            concat_av_inputs = "".join(f"[v{idx}][a{idx}]" for idx in range(batch_count))
            clip_filters.append(
                f"{concat_av_inputs}concat=n={batch_count}:v=1:a=1[{v_final_label}][aout_raw]"
            )
            clip_filters.append("[aout_raw]asetpts=PTS-STARTPTS[aout]")

    if lut_filter_expr:
        clip_filters.append(f"[{v_final_label}]{lut_filter_expr},format=yuv420p[vout]")

    return ";".join(clip_filters)


def _build_chunk_xfade_stitch_filter_complex(
    chunk_video_durations: list[float],
    *,
    target_fps: int,
    use_preserved_audio: bool,
    xfade_transition: str,
    xfade_duration_sec: float,
    lut_filter_expr: str | None,
) -> str:
    chunk_count = len(chunk_video_durations)
    min_chunk_dur = min(chunk_video_durations)
    eff_d = round(min(xfade_duration_sec, 0.4 * min_chunk_dur), 4)
    filters: list[str] = []

    for idx, chunk_dur in enumerate(chunk_video_durations):
        filters.append(
            f"[{idx}:v]setpts=PTS-STARTPTS,settb=AVTB,fps={target_fps},format=yuv420p[cv{idx}]"
        )
        if use_preserved_audio:
            filters.append(
                f"[{idx}:a]asetpts=PTS-STARTPTS,"
                "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"apad=whole_dur={chunk_dur:.6f},atrim=0:{chunk_dur:.6f},"
                f"asetpts=PTS-STARTPTS[ca{idx}]"
            )

    v_final_label = "vout_pre_lut" if lut_filter_expr else "vout"
    if eff_d >= _MIN_XFADE_DURATION_SEC and chunk_count >= 2:
        accum = chunk_video_durations[0]
        prev_v = "cv0"
        for idx in range(1, chunk_count):
            offset = max(0.0, round(accum - eff_d, 4))
            next_v = v_final_label if idx == chunk_count - 1 else f"cvx{idx}"
            filters.append(
                f"[{prev_v}][cv{idx}]xfade=transition={xfade_transition}:"
                f"duration={eff_d:.4f}:offset={offset:.4f}[{next_v}]"
            )
            accum = accum + chunk_video_durations[idx] - eff_d
            prev_v = next_v

        if use_preserved_audio:
            prev_a = "ca0"
            for idx in range(1, chunk_count):
                next_a = "aout_raw" if idx == chunk_count - 1 else f"cax{idx}"
                filters.append(
                    f"[{prev_a}][ca{idx}]acrossfade=d={eff_d:.4f}:c1=tri:c2=tri[{next_a}]"
                )
                prev_a = next_a
            filters.append("[aout_raw]asetpts=PTS-STARTPTS[aout]")
    elif use_preserved_audio:
        concat_av = "".join(f"[cv{idx}][ca{idx}]" for idx in range(chunk_count))
        filters.append(f"{concat_av}concat=n={chunk_count}:v=1:a=1[{v_final_label}][aout_raw]")
        filters.append("[aout_raw]asetpts=PTS-STARTPTS[aout]")
    else:
        concat_v = "".join(f"[cv{idx}]" for idx in range(chunk_count))
        filters.append(f"{concat_v}concat=n={chunk_count}:v=1:a=0[{v_final_label}]")

    if lut_filter_expr:
        filters.append(f"[{v_final_label}]{lut_filter_expr},format=yuv420p[vout]")

    return ";".join(filters)


async def _run_reel_ffmpeg_cmd(cmd: list[str], expected_output: Path) -> None:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate()
    output_exists = await asyncio.to_thread(expected_output.exists)
    if proc.returncode != 0 or not output_exists:
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RigSlateError(
            f"FFmpeg rough-cut reel export failed with exit code {proc.returncode}.",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=500,
            primary_action="Inspect Media Logs",
            diagnostic_detail=stderr_text or None,
        )


def _write_concat_list_sync(list_path: Path, chunk_paths: list[Path]) -> None:
    content = "\n".join(_escape_concat_demuxer_path(path) for path in chunk_paths) + "\n"
    list_path.write_text(content, encoding="utf-8")


async def _align_reel_av_if_needed(
    *,
    ffmpeg_bin: str,
    mp4_path: Path,
    include_audio_track: bool,
) -> None:
    """Trim or pad reel audio to exact probed video duration when AAC framing exceeds 25 ms."""
    if not include_audio_track:
        return
    av_sync = await probe_av_sync(mp4_path)
    delta_ms = av_sync.get("av_sync_delta_ms")
    video_dur = _parse_optional_positive_float(av_sync.get("video_duration_sec"))
    if (
        video_dur is None
        or not isinstance(delta_ms, (int, float))
        or isinstance(delta_ms, bool)
        or float(delta_ms) <= 25.0
    ):
        return

    aligned_tmp = mp4_path.with_name(f"{mp4_path.stem}.aligned.mp4")
    try:
        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-c:v",
            "copy",
            "-af",
            f"apad=whole_dur={video_dur:.6f},atrim=0:{video_dur:.6f},asetpts=PTS-STARTPTS",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-t",
            f"{video_dur:.6f}",
            "-movflags",
            "+faststart",
            str(aligned_tmp),
        ]
        await _run_reel_ffmpeg_cmd(cmd, aligned_tmp)
        await asyncio.to_thread(os.replace, aligned_tmp, mp4_path)
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, aligned_tmp)
        raise


def _clamp_finite_float(
    value: float,
    *,
    field_name: str,
    min_val: float,
    max_val: float,
) -> float:
    if isinstance(value, bool):
        raise RigSlateError(
            f"Export parameter '{field_name}' must be a finite number (got {value!r}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise RigSlateError(
            f"Export parameter '{field_name}' must be a finite number (got {value!r}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        ) from exc
    if not math.isfinite(numeric):
        raise RigSlateError(
            f"Export parameter '{field_name}' must be finite (got {value!r}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )
    return round(min(max_val, max(min_val, numeric)), 4)


def _compute_sidechain_duck_params(ducking_db: float) -> tuple[float, float]:
    """Map target narration ducking depth (dB) to FFmpeg sidechaincompress ratio and level_sc."""
    duck_depth = max(0.5, min(abs(MIN_DUCKING_DB), abs(ducking_db)))
    # Typical narration RMS sits around -18 dBFS, about 16 dB above threshold=0.02 (-34 dBFS).
    reference_overshoot_db = 16.0
    if duck_depth <= 15.0:
        ratio = round(
            min(20.0, max(1.05, 1.0 / (1.0 - (duck_depth / reference_overshoot_db)))),
            3,
        )
        return (ratio, 1.0)
    ratio = 20.0
    needed_overshoot = duck_depth / (1.0 - (1.0 / ratio))
    extra_db = max(0.0, needed_overshoot - reference_overshoot_db)
    level_sc = round(min(4.0, 10.0 ** (extra_db / 20.0)), 3)
    return (ratio, level_sc)


def _build_three_stem_filter_complex(
    *,
    video_dur: float,
    has_clip_sfx: bool,
    vo_input_idx: int | None,
    music_input_idx: int | None,
    sfx_gain_db: float,
    music_gain_db: float,
    ducking_db: float,
    target_lufs: float,
    apply_loudnorm: bool,
    use_sidechain: bool = True,
) -> tuple[str, bool]:
    """Build FFmpeg filter_complex graph for 3-stem narration, music, and SFX mastering."""
    filters: list[str] = []

    if has_clip_sfx:
        filters.append(
            "[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={sfx_gain_db:.2f}dB,"
            f"apad=whole_dur={video_dur:.6f},atrim=0:{video_dur:.6f},asetpts=PTS-STARTPTS[sfx]"
        )

    if music_input_idx is not None:
        fade_in_dur = round(min(0.4, video_dur * 0.25), 3)
        fade_out_dur = round(min(0.8, video_dur * 0.4), 3)
        fade_out_start = round(max(0.0, video_dur - fade_out_dur), 3)
        music_chain = (
            f"[{music_input_idx}:a]aresample=48000,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad=whole_dur={video_dur:.6f},atrim=0:{video_dur:.6f},asetpts=PTS-STARTPTS"
        )
        if fade_in_dur >= 0.01:
            music_chain += f",afade=t=in:st=0:d={fade_in_dur:.3f}"
        if fade_out_dur >= 0.01:
            music_chain += f",afade=t=out:st={fade_out_start:.3f}:d={fade_out_dur:.3f}"
        music_chain += f",volume={music_gain_db:.2f}dB[music]"
        filters.append(music_chain)

    has_bed = False
    if has_clip_sfx and music_input_idx is not None:
        filters.append(
            "[sfx][music]amix=inputs=2:duration=first:normalize=0,asetpts=PTS-STARTPTS[bed]"
        )
        has_bed = True
    elif has_clip_sfx:
        filters.append("[sfx]anull[bed]")
        has_bed = True
    elif music_input_idx is not None:
        filters.append("[music]anull[bed]")
        has_bed = True

    if vo_input_idx is not None:
        filters.append(
            f"[{vo_input_idx}:a]aresample=48000,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad=whole_dur={video_dur:.6f},atrim=0:{video_dur:.6f},asetpts=PTS-STARTPTS[vo]"
        )

    ducking_applied = (
        vo_input_idx is not None and has_bed and ducking_db < DUCKING_DISABLE_THRESHOLD_DB
    )

    if vo_input_idx is not None and has_bed:
        if ducking_applied and use_sidechain:
            ratio, level_sc = _compute_sidechain_duck_params(ducking_db)
            sc_opts = f"threshold=0.02:ratio={ratio:.3f}:attack=25:release=350:makeup=1:knee=2.828"
            if level_sc > 1.0:
                sc_opts += f":level_sc={level_sc:.3f}"
            filters.append("[vo]asplit=2[vo_mix][vo_sc]")
            filters.append(f"[bed][vo_sc]sidechaincompress={sc_opts}[bed_ducked]")
            filters.append(
                "[bed_ducked][vo_mix]amix=inputs=2:duration=first:normalize=0,"
                "asetpts=PTS-STARTPTS[mixed]"
            )
        elif ducking_applied:
            filters.append(f"[bed]volume={ducking_db:.2f}dB[bed_ducked]")
            filters.append(
                "[bed_ducked][vo]amix=inputs=2:duration=first:normalize=0,"
                "asetpts=PTS-STARTPTS[mixed]"
            )
        else:
            filters.append(
                "[bed][vo]amix=inputs=2:duration=first:normalize=0,asetpts=PTS-STARTPTS[mixed]"
            )
    elif vo_input_idx is not None:
        filters.append("[vo]anull[mixed]")
    elif has_bed:
        filters.append("[bed]anull[mixed]")
    else:
        filters.append(
            f"anullsrc=r=48000:cl=stereo,atrim=0:{video_dur:.6f},asetpts=PTS-STARTPTS[mixed]"
        )

    if apply_loudnorm:
        filters.append(
            f"[mixed]loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11,"
            "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad=whole_dur={video_dur:.6f},atrim=0:{video_dur:.6f},"
            "asetpts=PTS-STARTPTS[aout]"
        )
    else:
        filters.append(
            "[mixed]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"apad=whole_dur={video_dur:.6f},atrim=0:{video_dur:.6f},"
            "asetpts=PTS-STARTPTS[aout]"
        )

    return (";".join(filters), ducking_applied)


async def apply_three_stem_audio_mix(
    video_path: Path,
    dest_mp4: Path,
    *,
    voiceover_path: Path | None = None,
    music_path: Path | None = None,
    include_clip_sfx: bool = True,
    music_gain_db: float = DEFAULT_MUSIC_GAIN_DB,
    sfx_gain_db: float = DEFAULT_SFX_GAIN_DB,
    ducking_db: float = DEFAULT_DUCKING_DB,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    normalize_loudness: bool = True,
) -> dict[str, Any]:
    """Master 3-stem audio (voiceover, music score, clip SFX) with auto-ducking and loudnorm."""
    if not await asyncio.to_thread(video_path.is_file):
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    if voiceover_path is not None and not await asyncio.to_thread(voiceover_path.is_file):
        raise FileNotFoundError(f"Voiceover audio file does not exist: {voiceover_path}")
    if music_path is not None and not await asyncio.to_thread(music_path.is_file):
        raise FileNotFoundError(f"Music audio file does not exist: {music_path}")

    clamped_music_gain_db = _clamp_finite_float(
        music_gain_db,
        field_name="music_gain_db",
        min_val=MIN_STEM_GAIN_DB,
        max_val=MAX_STEM_GAIN_DB,
    )
    clamped_sfx_gain_db = _clamp_finite_float(
        sfx_gain_db,
        field_name="sfx_gain_db",
        min_val=MIN_STEM_GAIN_DB,
        max_val=MAX_STEM_GAIN_DB,
    )
    clamped_ducking_db = _clamp_finite_float(
        ducking_db,
        field_name="ducking_db",
        min_val=MIN_DUCKING_DB,
        max_val=MAX_DUCKING_DB,
    )
    clamped_target_lufs = _clamp_finite_float(
        target_lufs,
        field_name="target_lufs",
        min_val=MIN_TARGET_LUFS,
        max_val=MAX_TARGET_LUFS,
    )

    ffmpeg_bin = _require_ffmpeg()
    video_probe, av_sync = await asyncio.gather(
        probe_media(video_path),
        probe_av_sync(video_path),
    )

    video_dur = _parse_optional_positive_float(av_sync.get("video_duration_sec"))
    if video_dur is None:
        raw_duration_ms = video_probe.get("duration_ms")
        if (
            isinstance(raw_duration_ms, int)
            and not isinstance(raw_duration_ms, bool)
            and raw_duration_ms > 0
        ):
            video_dur = raw_duration_ms / 1000.0
    if video_dur is None or video_dur <= 0.0:
        raise RigSlateError(
            f"Unable to determine positive video duration for {video_path.name}.",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=500,
            primary_action="Inspect Media Logs",
        )

    has_clip_sfx = False
    if include_clip_sfx and bool(av_sync.get("has_audio")):
        clip_vol = await detect_audio_volume(video_path)
        has_clip_sfx = bool(clip_vol.get("audible"))

    vo_audible = False
    if voiceover_path is not None:
        vo_vol = await detect_audio_volume(voiceover_path)
        if not bool(vo_vol.get("has_audio")):
            raise RigSlateError(
                f"Voiceover file does not contain a readable audio stream: {voiceover_path.name}",
                error_code="INVALID_TIMELINE",
                status_code=400,
                primary_action="Check Voiceover Audio",
            )
        vo_audible = bool(vo_vol.get("audible"))

    music_audible = False
    music_needs_loop = False
    if music_path is not None:
        music_vol, music_sync, music_probe = await asyncio.gather(
            detect_audio_volume(music_path),
            probe_av_sync(music_path),
            probe_media(music_path),
        )
        if not bool(music_vol.get("has_audio")):
            raise RigSlateError(
                f"Music file does not contain a readable audio stream: {music_path.name}",
                error_code="INVALID_TIMELINE",
                status_code=400,
                primary_action="Check Music Audio",
            )
        music_audible = bool(music_vol.get("audible"))
        music_dur = _parse_optional_positive_float(music_sync.get("audio_duration_sec"))
        if music_dur is None:
            raw_music_ms = music_probe.get("duration_ms")
            if (
                isinstance(raw_music_ms, int)
                and not isinstance(raw_music_ms, bool)
                and raw_music_ms > 0
            ):
                music_dur = raw_music_ms / 1000.0
        music_needs_loop = music_dur is None or music_dur < (video_dur - 0.05)

    any_audible = has_clip_sfx or vo_audible or music_audible
    apply_loudnorm = bool(normalize_loudness and any_audible)

    raw_codec = video_probe.get("codec_name")
    video_codec = raw_codec.lower() if isinstance(raw_codec, str) else ""
    use_stream_copy = video_codec in VALID_VIDEO_CODECS

    await asyncio.to_thread(dest_mp4.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_mp4.with_name(f"{dest_mp4.stem}.mix.tmp.mp4")

    def _build_cmd(*, use_sidechain: bool) -> tuple[list[str], bool]:
        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
        ]
        next_idx = 1
        vo_idx: int | None = None
        music_idx: int | None = None
        if voiceover_path is not None:
            vo_idx = next_idx
            next_idx += 1
            cmd.extend(["-i", str(voiceover_path)])
        if music_path is not None:
            music_idx = next_idx
            next_idx += 1
            if music_needs_loop:
                cmd.extend(["-stream_loop", "-1"])
            cmd.extend(["-i", str(music_path)])

        filter_complex, duck_applied = _build_three_stem_filter_complex(
            video_dur=video_dur,
            has_clip_sfx=has_clip_sfx,
            vo_input_idx=vo_idx,
            music_input_idx=music_idx,
            sfx_gain_db=clamped_sfx_gain_db,
            music_gain_db=clamped_music_gain_db,
            ducking_db=clamped_ducking_db,
            target_lufs=clamped_target_lufs,
            apply_loudnorm=apply_loudnorm,
            use_sidechain=use_sidechain,
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "0:v:0", "-map", "[aout]"])
        if use_stream_copy:
            cmd.extend(["-c:v", "copy"])
        else:
            cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        cmd.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-t",
                f"{video_dur:.6f}",
                "-movflags",
                "+faststart",
                str(tmp_path),
            ]
        )
        return (cmd, duck_applied)

    try:
        mix_cmd, ducking_applied = _build_cmd(use_sidechain=True)
        try:
            await _run_reel_ffmpeg_cmd(mix_cmd, tmp_path)
        except RigSlateError as exc:
            detail = (exc.diagnostic_detail or "").lower()
            if ducking_applied and "sidechaincompress" in detail:
                logger.warning(
                    "FFmpeg sidechaincompress unavailable; falling back to static bed ducking",
                    extra={"ducking_db": clamped_ducking_db},
                )
                await asyncio.to_thread(_unlink_quietly, tmp_path)
                fallback_cmd, ducking_applied = _build_cmd(use_sidechain=False)
                await _run_reel_ffmpeg_cmd(fallback_cmd, tmp_path)
            else:
                raise

        await _align_reel_av_if_needed(
            ffmpeg_bin=ffmpeg_bin,
            mp4_path=tmp_path,
            include_audio_track=True,
        )
        await asyncio.to_thread(os.replace, tmp_path, dest_mp4)
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_path)
        raise

    out_sync, out_vol = await asyncio.gather(
        probe_av_sync(dest_mp4),
        detect_audio_volume(dest_mp4),
    )
    raw_mean_db = out_vol.get("mean_volume_db")
    audio_mean_volume_db = (
        float(raw_mean_db)
        if isinstance(raw_mean_db, (int, float)) and not isinstance(raw_mean_db, bool)
        else None
    )

    return {
        "path": str(dest_mp4),
        "has_audio": True,
        "has_voiceover": voiceover_path is not None,
        "has_music": music_path is not None,
        "has_clip_sfx": has_clip_sfx,
        "ducking_applied": ducking_applied,
        "ducking_db": clamped_ducking_db if ducking_applied else 0.0,
        "music_gain_db": clamped_music_gain_db,
        "sfx_gain_db": clamped_sfx_gain_db,
        "target_lufs": clamped_target_lufs,
        "loudness_normalized": apply_loudnorm,
        "audio_mean_volume_db": audio_mean_volume_db,
        "av_sync_delta_ms": out_sync["av_sync_delta_ms"],
        "video_duration_sec": out_sync["video_duration_sec"],
        "audio_duration_sec": out_sync["audio_duration_sec"],
    }


mix_three_stem_audio = apply_three_stem_audio_mix


def _copy_media_atomic_sync(source_path: Path, output_path: Path) -> None:
    if source_path.resolve() == output_path.resolve():
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.stem}.copy.tmp{output_path.suffix}")
    try:
        shutil.copyfile(source_path, tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        _unlink_quietly(tmp_path)
        raise


async def burn_subtitles_onto_video(
    video_path: Path,
    dest_mp4: Path,
    *,
    subtitle_srt_text: str | None = None,
    srt_output_path: Path | None = None,
    burn_subtitles: bool = True,
) -> dict[str, Any]:
    """Write optional synced .srt sidecar and burn PIL-rendered subtitle overlays onto video."""
    if not await asyncio.to_thread(video_path.is_file):
        raise FileNotFoundError(f"Video file does not exist: {video_path}")

    if subtitle_srt_text is None or not subtitle_srt_text.strip():
        await asyncio.to_thread(_copy_media_atomic_sync, video_path, dest_mp4)
        return {
            "path": str(dest_mp4),
            "srt_path": None,
            "subtitles_burned": False,
            "segment_count": 0,
        }

    parsed_segments = parse_srt(subtitle_srt_text)
    cues: list[SubtitleSegment] = [
        seg
        for seg in parsed_segments
        if seg.text.strip()
        and math.isfinite(seg.start_sec)
        and math.isfinite(seg.end_sec)
        and seg.end_sec > max(0.0, seg.start_sec)
    ]

    written_srt_path: Path | None = None
    if srt_output_path is not None and parsed_segments:
        written_srt_path = await asyncio.to_thread(
            write_srt_file,
            parsed_segments,
            srt_output_path,
        )

    if not burn_subtitles or not cues:
        await asyncio.to_thread(_copy_media_atomic_sync, video_path, dest_mp4)
        return {
            "path": str(dest_mp4),
            "srt_path": str(written_srt_path) if written_srt_path is not None else None,
            "subtitles_burned": False,
            "segment_count": len(cues),
        }

    ffmpeg_bin = _require_ffmpeg()
    video_probe, has_audio = await asyncio.gather(
        probe_media(video_path),
        _has_audio_stream(video_path),
    )
    width = video_probe.get("width")
    height = video_probe.get("height")
    if not _is_positive_int(width) or not _is_positive_int(height):
        raise RigSlateError(
            f"Unable to determine video dimensions for subtitle burn ({width}x{height}).",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=500,
            primary_action="Inspect Media Logs",
        )
    assert isinstance(width, int) and isinstance(height, int)

    await asyncio.to_thread(dest_mp4.parent.mkdir, parents=True, exist_ok=True)
    tmp_dir = Path(
        await asyncio.to_thread(
            tempfile.mkdtemp,
            prefix="rigslate_subs_",
            dir=str(dest_mp4.parent),
        )
    )
    tmp_final = dest_mp4.with_name(f"{dest_mp4.stem}.sub.tmp.mp4")

    try:
        rendered_cues: list[tuple[SubtitleSegment, Path]] = []
        for idx, seg in enumerate(cues):
            png_path = tmp_dir / f"sub_{idx:04d}.png"
            await asyncio.to_thread(render_subtitle_overlay_png, seg.text, width, height, png_path)
            if not await asyncio.to_thread(_is_non_empty_file_sync, png_path):
                raise RigSlateError(
                    f"Subtitle overlay renderer produced no PNG for cue {idx}.",
                    error_code="MEDIA_PIPELINE_ERROR",
                    status_code=500,
                    primary_action="Inspect Media Logs",
                )
            rendered_cues.append((seg, png_path))

        chunks = [
            rendered_cues[offset : offset + _SUBTITLE_OVERLAY_CHUNK_SIZE]
            for offset in range(0, len(rendered_cues), _SUBTITLE_OVERLAY_CHUNK_SIZE)
        ]
        current_input = video_path
        for pass_idx, chunk in enumerate(chunks):
            is_last_pass = pass_idx == len(chunks) - 1
            pass_output = tmp_final if is_last_pass else (tmp_dir / f"sub_pass_{pass_idx:03d}.mp4")

            cmd: list[str] = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(current_input),
            ]
            for _, png_path in chunk:
                cmd.extend(["-i", str(png_path)])

            filter_parts: list[str] = []
            prev_label = "0:v"
            for input_idx, (seg, _) in enumerate(chunk, start=1):
                out_label = "vout_raw" if input_idx == len(chunk) else f"vsub{input_idx}"
                start_sec = max(0.0, seg.start_sec)
                enable_expr = f"between(t,{start_sec:.3f},{seg.end_sec:.3f})"
                filter_parts.append(
                    f"[{prev_label}][{input_idx}:v]"
                    f"overlay=0:0:eof_action=repeat:enable='{enable_expr}'[{out_label}]"
                )
                prev_label = out_label
            filter_parts.append("[vout_raw]format=yuv420p[vout]")

            cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]"])
            if has_audio:
                cmd.extend(["-map", "0:a:0", "-c:a", "copy"])
            else:
                cmd.append("-an")

            if is_last_pass:
                cmd.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "18",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(pass_output),
                    ]
                )
            else:
                cmd.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "14",
                        "-pix_fmt",
                        "yuv420p",
                        str(pass_output),
                    ]
                )

            await _run_reel_ffmpeg_cmd(cmd, pass_output)
            current_input = pass_output

        await asyncio.to_thread(os.replace, tmp_final, dest_mp4)
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_final)
        raise
    finally:
        await asyncio.to_thread(_rmtree_quietly, tmp_dir)

    return {
        "path": str(dest_mp4),
        "srt_path": str(written_srt_path) if written_srt_path is not None else None,
        "subtitles_burned": True,
        "segment_count": len(cues),
    }


def _validate_finite_float_range(
    value: float,
    *,
    field_name: str,
    min_val: float,
    max_val: float,
) -> float:
    if isinstance(value, bool):
        raise RigSlateError(
            f"Export parameter '{field_name}' must be a finite number (got {value!r}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise RigSlateError(
            f"Export parameter '{field_name}' must be a finite number (got {value!r}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        ) from exc
    if not math.isfinite(numeric) or not (min_val <= numeric <= max_val):
        raise RigSlateError(
            f"Export parameter '{field_name}' must be between {min_val} and {max_val} "
            f"(got {value!r}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )
    return round(numeric, 4)


def _split_credits_title_and_subtitle(credits_text: str) -> tuple[str, str | None]:
    normalized = credits_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in normalized.split("\n") if line.strip()]
    if not lines:
        return ("", None)
    if len(lines) == 1:
        return (lines[0], None)
    return (lines[0], " / ".join(lines[1:]))


async def _render_title_slate_clip(
    *,
    ffmpeg_bin: str,
    title: str,
    subtitle: str | None,
    width: int,
    height: int,
    target_fps: int,
    duration_sec: float,
    include_audio: bool,
    tmp_dir: Path,
    stem: str,
) -> tuple[Path, float]:
    slate_png = tmp_dir / f"{stem}.png"
    await asyncio.to_thread(render_title_slate_png, title, subtitle, width, height, slate_png)
    if not await asyncio.to_thread(_is_non_empty_file_sync, slate_png):
        raise RigSlateError(
            f"Title slate renderer produced no PNG for '{stem}'.",
            error_code="MEDIA_PIPELINE_ERROR",
            status_code=500,
            primary_action="Inspect Media Logs",
        )

    slate_frames = max(1, round(duration_sec * target_fps))
    exact_dur = slate_frames / target_fps
    fade_dur = round(min(_SLATE_FADE_SEC, exact_dur * 0.35), 4)
    fade_out_start = round(max(0.0, exact_dur - fade_dur), 4)

    dest_mkv = tmp_dir / f"{stem}.mkv"
    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-loop",
        "1",
        "-framerate",
        str(target_fps),
        "-t",
        f"{exact_dur:.6f}",
        "-i",
        str(slate_png),
    ]
    if include_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-t",
                f"{exact_dur:.6f}",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
            ]
        )

    vf = (
        f"scale={width}:{height},setsar=1,fps={target_fps},"
        f"fade=t=in:st=0:d={fade_dur:.4f},"
        f"fade=t=out:st={fade_out_start:.4f}:d={fade_dur:.4f},"
        f"trim=end_frame={slate_frames},setpts=PTS-STARTPTS,format=yuv420p"
    )
    cmd.extend(["-map", "0:v:0", "-vf", vf])

    if include_audio:
        cmd.extend(
            [
                "-map",
                "1:a:0",
                "-af",
                f"apad=whole_dur={exact_dur:.6f},atrim=0:{exact_dur:.6f},asetpts=PTS-STARTPTS",
                "-c:a",
                "pcm_s16le",
                "-ar",
                "48000",
                "-ac",
                "2",
            ]
        )
    else:
        cmd.append("-an")

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            str(dest_mkv),
        ]
    )
    await _run_reel_ffmpeg_cmd(cmd, dest_mkv)
    return (dest_mkv, exact_dur)


async def _apply_title_and_credits_slates(
    *,
    ffmpeg_bin: str,
    film_mp4: Path,
    aligned_width: int,
    aligned_height: int,
    target_fps: int,
    include_audio: bool,
    opening_title: str | None,
    opening_subtitle: str | None,
    opening_title_sec: float,
    end_credits: str | None,
    end_credits_sec: float,
) -> None:
    if opening_title is None and end_credits is None:
        return

    tmp_dir = Path(
        await asyncio.to_thread(
            tempfile.mkdtemp,
            prefix="rigslate_slates_",
            dir=str(film_mp4.parent),
        )
    )
    slated_tmp = film_mp4.with_name(f"{film_mp4.stem}.slated.mp4")

    try:
        segments: list[tuple[Path, float | None]] = []

        if opening_title is not None:
            opening_mkv, opening_dur = await _render_title_slate_clip(
                ffmpeg_bin=ffmpeg_bin,
                title=opening_title,
                subtitle=opening_subtitle,
                width=aligned_width,
                height=aligned_height,
                target_fps=target_fps,
                duration_sec=opening_title_sec,
                include_audio=include_audio,
                tmp_dir=tmp_dir,
                stem="opening_slate",
            )
            segments.append((opening_mkv, opening_dur))

        film_v_dur: float | None = None
        if include_audio:
            film_sync = await probe_av_sync(film_mp4)
            film_v_dur = _parse_optional_positive_float(film_sync.get("video_duration_sec"))
        segments.append((film_mp4, film_v_dur))

        if end_credits is not None:
            credits_title, credits_sub = _split_credits_title_and_subtitle(end_credits)
            credits_mkv, credits_dur = await _render_title_slate_clip(
                ffmpeg_bin=ffmpeg_bin,
                title=credits_title,
                subtitle=credits_sub,
                width=aligned_width,
                height=aligned_height,
                target_fps=target_fps,
                duration_sec=end_credits_sec,
                include_audio=include_audio,
                tmp_dir=tmp_dir,
                stem="end_credits_slate",
            )
            segments.append((credits_mkv, credits_dur))

        cmd: list[str] = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
        for seg_path, _ in segments:
            cmd.extend(["-i", str(seg_path)])

        filter_parts: list[str] = []
        for idx, (_, seg_dur) in enumerate(segments):
            filter_parts.append(
                f"[{idx}:v]scale={aligned_width}:{aligned_height},setsar=1,"
                f"fps={target_fps},format=yuv420p,setpts=PTS-STARTPTS[sv{idx}]"
            )
            if include_audio:
                audio_part = (
                    f"[{idx}:a]aresample=48000,"
                    "aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS"
                )
                if seg_dur is not None and seg_dur > 0.0:
                    audio_part += (
                        f",apad=whole_dur={seg_dur:.6f},atrim=0:{seg_dur:.6f},asetpts=PTS-STARTPTS"
                    )
                filter_parts.append(f"{audio_part}[sa{idx}]")

        seg_count = len(segments)
        if include_audio:
            concat_inputs = "".join(f"[sv{idx}][sa{idx}]" for idx in range(seg_count))
            filter_parts.append(f"{concat_inputs}concat=n={seg_count}:v=1:a=1[vout][aout_raw]")
            filter_parts.append("[aout_raw]asetpts=PTS-STARTPTS[aout]")
        else:
            concat_inputs = "".join(f"[sv{idx}]" for idx in range(seg_count))
            filter_parts.append(f"{concat_inputs}concat=n={seg_count}:v=1:a=0[vout]")

        cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]"])
        if include_audio:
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
                ]
            )
        else:
            cmd.append("-an")

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(slated_tmp),
            ]
        )

        await _run_reel_ffmpeg_cmd(cmd, slated_tmp)
        await _align_reel_av_if_needed(
            ffmpeg_bin=ffmpeg_bin,
            mp4_path=slated_tmp,
            include_audio_track=include_audio,
        )
        await asyncio.to_thread(os.replace, slated_tmp, film_mp4)
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, slated_tmp)
        raise
    finally:
        await asyncio.to_thread(_rmtree_quietly, tmp_dir)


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
    voiceover_path: Path | None = None,
    music_path: Path | None = None,
    music_gain_db: float = DEFAULT_MUSIC_GAIN_DB,
    sfx_gain_db: float = DEFAULT_SFX_GAIN_DB,
    ducking_db: float = DEFAULT_DUCKING_DB,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    subtitle_srt_text: str | None = None,
    srt_output_path: Path | None = None,
    burn_subtitles: bool = False,
    lut_preset: str | None = None,
    transition_type: str = "cut",
    transition_ms: int = 0,
    opening_title: str | None = None,
    opening_subtitle: str | None = None,
    opening_title_sec: float = 2.5,
    end_credits: str | None = None,
    end_credits_sec: float = 3.0,
    delivery_aspect: str | None = None,
    framing_mode: str = "cover",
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

    if not isinstance(transition_type, str) or transition_type not in VALID_VIDEO_TRANSITIONS:
        raise RigSlateError(
            f"Export transition_type must be one of cut, dissolve, dip_to_black, or whip "
            f"(got {transition_type!r}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )

    if (
        isinstance(transition_ms, bool)
        or not isinstance(transition_ms, int)
        or not (_MIN_TRANSITION_MS <= transition_ms <= _MAX_TRANSITION_MS)
    ):
        raise RigSlateError(
            f"Export transition_ms must be between {_MIN_TRANSITION_MS} and {_MAX_TRANSITION_MS} "
            f"(got {transition_ms}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )

    if not isinstance(framing_mode, str) or framing_mode not in VALID_FRAMING_MODES:
        raise RigSlateError(
            f"Export framing_mode must be one of cover or contain (got {framing_mode!r}).",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Export Settings",
        )

    valid_opening_title_sec = _validate_finite_float_range(
        opening_title_sec,
        field_name="opening_title_sec",
        min_val=_MIN_OPENING_TITLE_SEC,
        max_val=_MAX_OPENING_TITLE_SEC,
    )
    valid_end_credits_sec = _validate_finite_float_range(
        end_credits_sec,
        field_name="end_credits_sec",
        min_val=_MIN_END_CREDITS_SEC,
        max_val=_MAX_END_CREDITS_SEC,
    )

    aligned_width, aligned_height = resolve_delivery_dimensions(
        delivery_aspect,
        target_width,
        target_height,
    )
    normalized_delivery_aspect = (
        delivery_aspect.strip()
        if isinstance(delivery_aspect, str) and delivery_aspect.strip() not in ("", "source")
        else "source"
    )

    lut_path = resolve_lut_path(lut_preset)
    normalized_lut_preset = (
        lut_preset.strip().lower()
        if isinstance(lut_preset, str) and lut_preset.strip() and lut_path is not None
        else "none"
    )
    lut_filter_expr = (
        f"lut3d=file='{escape_ffmpeg_lut_path(lut_path)}':interp=tetrahedral"
        if lut_path is not None
        else None
    )

    effective_transition_ms = (
        0
        if transition_type == "cut"
        else (_DEFAULT_TRANSITION_MS if transition_ms == 0 else transition_ms)
    )

    cleaned_opening_title = (
        opening_title.strip() if isinstance(opening_title, str) and opening_title.strip() else None
    )
    cleaned_opening_subtitle = (
        opening_subtitle.strip()
        if isinstance(opening_subtitle, str) and opening_subtitle.strip()
        else None
    )
    cleaned_end_credits = (
        end_credits.strip() if isinstance(end_credits, str) and end_credits.strip() else None
    )

    clamped_music_gain_db = _clamp_finite_float(
        music_gain_db,
        field_name="music_gain_db",
        min_val=MIN_STEM_GAIN_DB,
        max_val=MAX_STEM_GAIN_DB,
    )
    clamped_sfx_gain_db = _clamp_finite_float(
        sfx_gain_db,
        field_name="sfx_gain_db",
        min_val=MIN_STEM_GAIN_DB,
        max_val=MAX_STEM_GAIN_DB,
    )
    clamped_ducking_db = _clamp_finite_float(
        ducking_db,
        field_name="ducking_db",
        min_val=MIN_DUCKING_DB,
        max_val=MAX_DUCKING_DB,
    )
    clamped_target_lufs = _clamp_finite_float(
        target_lufs,
        field_name="target_lufs",
        min_val=MIN_TARGET_LUFS,
        max_val=MAX_TARGET_LUFS,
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

    if voiceover_path is not None and not await asyncio.to_thread(voiceover_path.is_file):
        raise RigSlateError(
            f"Voiceover audio file does not exist: {voiceover_path}",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Voiceover Audio",
        )
    if music_path is not None and not await asyncio.to_thread(music_path.is_file):
        raise RigSlateError(
            f"Music audio file does not exist: {music_path}",
            error_code="INVALID_TIMELINE",
            status_code=400,
            primary_action="Check Music Audio",
        )

    ffmpeg_bin = _require_ffmpeg()

    await asyncio.to_thread(dest_mp4.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_mp4.with_name(f"{dest_mp4.stem}.tmp.mp4")

    audible_clip_count = 0
    normalized_clip_count = 0
    use_preserved_audio = include_audio_track and preserve_clip_audio
    want_video_transition = (
        transition_type != "cut" and effective_transition_ms > 0 and len(clips) >= 2
    )
    clip_plans: list[_ClipAudioPlan] | None = None

    if use_preserved_audio or want_video_transition:
        clip_plans = await _probe_reel_clip_audio_plans(
            clips,
            target_fps=target_fps,
            normalize_loudness=(normalize_loudness and use_preserved_audio),
        )
        if use_preserved_audio:
            audible_clip_count = sum(1 for plan in clip_plans if plan.has_audio)
            normalized_clip_count = sum(
                1
                for plan in clip_plans
                if plan.has_audio and normalize_loudness and plan.can_normalize
            )

    xfade_transition: str | None = None
    xfade_duration_sec = 0.0
    if want_video_transition and clip_plans is not None:
        min_clip_dur = min(plan.snapped_dur_sec for plan in clip_plans)
        candidate_d = round(min(effective_transition_ms / 1000.0, 0.4 * min_clip_dur), 4)
        if candidate_d >= _MIN_XFADE_DURATION_SEC:
            xfade_transition = _XFADE_MAP[transition_type]
            xfade_duration_sec = candidate_d

    use_xfade = xfade_transition is not None and xfade_duration_sec >= _MIN_XFADE_DURATION_SEC

    has_external_stems = voiceover_path is not None or music_path is not None
    effective_has_audio = bool(include_audio_track or has_external_stems)
    ducking_applied = False
    mix_loudness_normalized = False
    written_srt_path: str | None = None
    subtitles_burned = False

    tmp_chunk_dir: Path | None = None
    try:
        if len(clips) <= _REEL_CHUNK_CLIP_LIMIT:
            filter_complex = _build_reel_batch_filter_complex(
                clips,
                clip_plans,
                global_start_index=0,
                total_clip_count=len(clips),
                aligned_width=aligned_width,
                aligned_height=aligned_height,
                target_fps=target_fps,
                audio_crossfade_ms=audio_crossfade_ms,
                normalize_loudness=normalize_loudness,
                include_preserved_audio=use_preserved_audio,
                delivery_aspect=normalized_delivery_aspect,
                framing_mode=framing_mode,
                xfade_transition=xfade_transition,
                xfade_duration_sec=xfade_duration_sec,
                lut_filter_expr=lut_filter_expr,
            )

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
            await _run_reel_ffmpeg_cmd(cmd, tmp_path)
        else:
            # Chunk long reels (up to 100 clips / multi-minute films) into bounded intermediate
            # MKV segments with uncompressed PCM audio to avoid CLI length limits, high decoder
            # RAM usage, and cumulative AAC priming drift.
            tmp_chunk_dir = Path(
                await asyncio.to_thread(
                    tempfile.mkdtemp,
                    prefix="rigslate_reel_chunks_",
                    dir=str(dest_mp4.parent),
                )
            )
            chunk_paths: list[Path] = []
            chunk_video_durations: list[float] = []

            for batch_start in range(0, len(clips), _REEL_CHUNK_CLIP_LIMIT):
                batch_end = min(len(clips), batch_start + _REEL_CHUNK_CLIP_LIMIT)
                batch_clips = clips[batch_start:batch_end]
                batch_plans = (
                    clip_plans[batch_start:batch_end] if clip_plans is not None else None
                )
                chunk_path = tmp_chunk_dir / f"chunk_{batch_start:04d}.mkv"
                batch_filter = _build_reel_batch_filter_complex(
                    batch_clips,
                    batch_plans,
                    global_start_index=batch_start,
                    total_clip_count=len(clips),
                    aligned_width=aligned_width,
                    aligned_height=aligned_height,
                    target_fps=target_fps,
                    audio_crossfade_ms=audio_crossfade_ms,
                    normalize_loudness=normalize_loudness,
                    include_preserved_audio=use_preserved_audio,
                    delivery_aspect=normalized_delivery_aspect,
                    framing_mode=framing_mode,
                    xfade_transition=xfade_transition,
                    xfade_duration_sec=xfade_duration_sec,
                    lut_filter_expr=None,
                )
                chunk_cmd: list[str] = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
                for clip in batch_clips:
                    chunk_cmd.extend(["-i", str(clip.source_path)])
                chunk_cmd.extend(["-filter_complex", batch_filter, "-map", "[vout]"])
                if use_preserved_audio:
                    chunk_cmd.extend(
                        [
                            "-map",
                            "[aout]",
                            "-c:a",
                            "pcm_s16le",
                            "-ar",
                            "48000",
                            "-ac",
                            "2",
                            "-shortest",
                        ]
                    )
                else:
                    chunk_cmd.append("-an")
                chunk_cmd.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "14",
                        "-pix_fmt",
                        "yuv420p",
                        str(chunk_path),
                    ]
                )
                await _run_reel_ffmpeg_cmd(chunk_cmd, chunk_path)
                chunk_paths.append(chunk_path)
                if use_preserved_audio or use_xfade:
                    chunk_sync = await probe_av_sync(chunk_path)
                    chunk_v_dur = _parse_optional_positive_float(
                        chunk_sync.get("video_duration_sec")
                    )
                    if chunk_v_dur is None:
                        chunk_probe = await probe_media(chunk_path)
                        raw_ms = chunk_probe.get("duration_ms")
                        if isinstance(raw_ms, int) and not isinstance(raw_ms, bool) and raw_ms > 0:
                            chunk_v_dur = raw_ms / 1000.0
                    if chunk_v_dur is not None:
                        chunk_video_durations.append(chunk_v_dur)

            if (
                use_xfade
                and xfade_transition is not None
                and len(chunk_paths) >= 2
                and len(chunk_video_durations) == len(chunk_paths)
            ):
                stitch_filter = _build_chunk_xfade_stitch_filter_complex(
                    chunk_video_durations,
                    target_fps=target_fps,
                    use_preserved_audio=use_preserved_audio,
                    xfade_transition=xfade_transition,
                    xfade_duration_sec=xfade_duration_sec,
                    lut_filter_expr=lut_filter_expr,
                )
                stitch_cmd: list[str] = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
                for c_path in chunk_paths:
                    stitch_cmd.extend(["-i", str(c_path)])
                if include_audio_track and not preserve_clip_audio:
                    stitch_cmd.extend(
                        [
                            "-f",
                            "lavfi",
                            "-i",
                            "anullsrc=channel_layout=stereo:sample_rate=48000",
                        ]
                    )
                stitch_cmd.extend(["-filter_complex", stitch_filter, "-map", "[vout]"])
                if use_preserved_audio:
                    stitch_cmd.extend(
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
                    audio_input_idx = len(chunk_paths)
                    stitch_cmd.extend(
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
                else:
                    stitch_cmd.append("-an")
                stitch_cmd.extend(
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
                await _run_reel_ffmpeg_cmd(stitch_cmd, tmp_path)
            else:
                concat_list_path = tmp_chunk_dir / "chunks.txt"
                await asyncio.to_thread(_write_concat_list_sync, concat_list_path, chunk_paths)

                stitch_cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list_path),
                ]
                if include_audio_track and not preserve_clip_audio:
                    stitch_cmd.extend(
                        [
                            "-f",
                            "lavfi",
                            "-i",
                            "anullsrc=channel_layout=stereo:sample_rate=48000",
                        ]
                    )

                stitch_cmd.extend(["-map", "0:v:0"])
                if lut_filter_expr is not None:
                    stitch_cmd.extend(["-vf", f"{lut_filter_expr},format=yuv420p"])

                if use_preserved_audio:
                    if len(chunk_video_durations) == len(chunk_paths) and chunk_video_durations:
                        exact_total_sec = sum(chunk_video_durations)
                        audio_tail_filter = (
                            f"apad=whole_dur={exact_total_sec:.4f},"
                            f"atrim=0:{exact_total_sec:.4f},"
                            "asetpts=PTS-STARTPTS"
                        )
                    else:
                        audio_tail_filter = "apad,asetpts=PTS-STARTPTS"
                    stitch_cmd.extend(
                        [
                            "-map",
                            "0:a:0",
                            "-af",
                            audio_tail_filter,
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
                    stitch_cmd.extend(
                        [
                            "-map",
                            "1:a",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "128k",
                            "-shortest",
                        ]
                    )
                else:
                    stitch_cmd.append("-an")

                stitch_cmd.extend(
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
                await _run_reel_ffmpeg_cmd(stitch_cmd, tmp_path)

        if has_external_stems:
            mix_result = await apply_three_stem_audio_mix(
                tmp_path,
                tmp_path,
                voiceover_path=voiceover_path,
                music_path=music_path,
                include_clip_sfx=use_preserved_audio,
                music_gain_db=clamped_music_gain_db,
                sfx_gain_db=clamped_sfx_gain_db,
                ducking_db=clamped_ducking_db,
                target_lufs=clamped_target_lufs,
                normalize_loudness=normalize_loudness,
            )
            ducking_applied = bool(mix_result["ducking_applied"])
            mix_loudness_normalized = bool(mix_result["loudness_normalized"])
        else:
            await _align_reel_av_if_needed(
                ffmpeg_bin=ffmpeg_bin,
                mp4_path=tmp_path,
                include_audio_track=include_audio_track,
            )

        if subtitle_srt_text is not None and subtitle_srt_text.strip():
            if cleaned_opening_title is not None:
                if burn_subtitles:
                    sub_result = await burn_subtitles_onto_video(
                        tmp_path,
                        tmp_path,
                        subtitle_srt_text=subtitle_srt_text,
                        srt_output_path=None,
                        burn_subtitles=True,
                    )
                    subtitles_burned = bool(sub_result.get("subtitles_burned", False))
                if srt_output_path is not None:
                    parsed_segments = parse_srt(subtitle_srt_text)
                    if parsed_segments:
                        shifted_segments = [
                            SubtitleSegment(
                                index=seg.index,
                                start_sec=round(
                                    max(0.0, seg.start_sec) + valid_opening_title_sec,
                                    3,
                                ),
                                end_sec=round(
                                    max(0.0, seg.end_sec) + valid_opening_title_sec,
                                    3,
                                ),
                                text=seg.text,
                            )
                            for seg in parsed_segments
                        ]
                        shifted_path = await asyncio.to_thread(
                            write_srt_file,
                            shifted_segments,
                            srt_output_path,
                        )
                        written_srt_path = str(shifted_path)
            else:
                sub_result = await burn_subtitles_onto_video(
                    tmp_path,
                    tmp_path,
                    subtitle_srt_text=subtitle_srt_text,
                    srt_output_path=srt_output_path,
                    burn_subtitles=burn_subtitles,
                )
                raw_srt = sub_result.get("srt_path")
                written_srt_path = str(raw_srt) if isinstance(raw_srt, str) and raw_srt else None
                subtitles_burned = bool(sub_result.get("subtitles_burned", False))

        if cleaned_opening_title is not None or cleaned_end_credits is not None:
            await _apply_title_and_credits_slates(
                ffmpeg_bin=ffmpeg_bin,
                film_mp4=tmp_path,
                aligned_width=aligned_width,
                aligned_height=aligned_height,
                target_fps=target_fps,
                include_audio=effective_has_audio,
                opening_title=cleaned_opening_title,
                opening_subtitle=cleaned_opening_subtitle,
                opening_title_sec=valid_opening_title_sec,
                end_credits=cleaned_end_credits,
                end_credits_sec=valid_end_credits_sec,
            )

        await asyncio.to_thread(os.replace, tmp_path, dest_mp4)
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, tmp_path)
        raise
    finally:
        if tmp_chunk_dir is not None:
            await asyncio.to_thread(_rmtree_quietly, tmp_chunk_dir)

    codec_info = await validate_video_codec(dest_mp4)
    probe, av_sync = await asyncio.gather(
        probe_media(dest_mp4),
        probe_av_sync(dest_mp4),
    )
    audio_mean_volume_db: float | None = None
    if effective_has_audio:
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
        "has_audio": effective_has_audio,
        "clip_count": len(clips),
        "audio_crossfade_ms": effective_crossfade_ms,
        "audio_mean_volume_db": audio_mean_volume_db,
        "audible_clip_count": audible_clip_count,
        "av_sync_delta_ms": av_sync["av_sync_delta_ms"],
        "loudness_normalized": bool(
            mix_loudness_normalized
            or (use_preserved_audio and normalize_loudness and normalized_clip_count > 0)
        ),
        "has_voiceover": voiceover_path is not None,
        "has_music": music_path is not None,
        "ducking_applied": ducking_applied,
        "srt_path": written_srt_path,
        "subtitles_burned": subtitles_burned,
        "lut_preset": normalized_lut_preset,
        "lut_applied": lut_path is not None,
        "transition_type": transition_type,
        "transition_ms": effective_transition_ms if len(clips) > 1 else 0,
        "has_opening_title": bool(cleaned_opening_title),
        "has_end_credits": bool(cleaned_end_credits),
        "delivery_aspect": normalized_delivery_aspect,
        "framing_mode": framing_mode,
    }
