"""Unit tests for last-frame PNG extraction and rough-cut reel audio mixing via real FFmpeg."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from rigslate_server.errors import RigSlateError
from rigslate_server.media.ffmpeg import (
    TimelineClipSpec,
    compute_sha256,
    detect_audio_volume,
    export_rough_cut_reel,
    extract_last_frame_png,
    find_ffmpeg,
    probe_media,
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


async def _run_ffmpeg(args: list[str]) -> None:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH for media tests"
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate()
    assert proc.returncode == 0, (
        f"ffmpeg exited with code {proc.returncode}: "
        f"{stderr_bytes.decode('utf-8', errors='replace')}"
    )


def _write_frame_sequence_sync(
    frames_dir: Path,
    frame_colors: list[tuple[int, int, int]],
    *,
    width: int,
    height: int,
) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    for idx, color in enumerate(frame_colors, start=1):
        img = Image.new("RGB", (width, height), color)
        img.save(frames_dir / f"frame_{idx:04d}.png", format="PNG")


async def _generate_color_sequence_mp4(
    dest_mp4: Path,
    *,
    frame_colors: list[tuple[int, int, int]],
    fps: int = 16,
    width: int = 320,
    height: int = 180,
) -> Path:
    assert frame_colors, "at least one frame color is required"
    frames_dir = dest_mp4.parent / f"{dest_mp4.stem}_src_frames"
    await asyncio.to_thread(
        _write_frame_sequence_sync,
        frames_dir,
        frame_colors,
        width=width,
        height=height,
    )
    await _run_ffmpeg(
        [
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest_mp4),
        ]
    )
    assert await asyncio.to_thread(dest_mp4.is_file)
    return dest_mp4


async def _generate_clip_mp4(
    dest_mp4: Path,
    *,
    color: str,
    duration_sec: float = 1.5,
    fps: int = 16,
    width: int = 320,
    height: int = 180,
    audio_freq_hz: int | None = None,
) -> Path:
    cmd: list[str] = [
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:r={fps}:d={duration_sec:.3f}",
    ]
    if audio_freq_hz is not None:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={audio_freq_hz}:sample_rate=48000:duration={duration_sec:.3f}",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                "-movflags",
                "+faststart",
                str(dest_mp4),
            ]
        )
    else:
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest_mp4),
            ]
        )

    await _run_ffmpeg(cmd)
    assert await asyncio.to_thread(dest_mp4.is_file)
    return dest_mp4


def _inspect_png_center_rgb_sync(
    png_path: Path,
) -> tuple[str | None, tuple[int, int], tuple[int, int, int]]:
    with Image.open(png_path) as img:
        img.load()
        fmt = img.format
        size = img.size
        rgb_img = img.convert("RGB")
        pixel = rgb_img.getpixel((size[0] // 2, size[1] // 2))
        assert isinstance(pixel, tuple) and len(pixel) == 3
        return fmt, size, (int(pixel[0]), int(pixel[1]), int(pixel[2]))


def _list_tmp_pngs_sync(directory: Path) -> list[Path]:
    return list(directory.glob("*.tmp.png"))


@pytest.mark.asyncio
async def test_extract_last_frame_png_standard_two_second_video_matches_final_frame(
    tmp_path: Path,
) -> None:
    video_path = await _generate_color_sequence_mp4(
        tmp_path / "standard_2s.mp4",
        frame_colors=[*([(20, 40, 220)] * 30), (30, 200, 50), (230, 30, 30)],
        fps=16,
    )
    video_probe = await probe_media(video_path)
    assert video_probe["duration_ms"] == 2000

    out_dir = tmp_path / "frames"
    dest_png = out_dir / "standard_last.png"

    result = await extract_last_frame_png(video_path, dest_png)

    assert await asyncio.to_thread(dest_png.is_file)
    assert result["path"] == str(dest_png)
    assert result["width"] == 320
    assert result["height"] == 180
    assert _SHA256_HEX_RE.fullmatch(str(result["sha256"])) is not None
    assert result["sha256"] == await compute_sha256(dest_png)
    assert result["file_size_bytes"] == (await asyncio.to_thread(dest_png.stat)).st_size
    assert result["file_size_bytes"] > 0

    fmt, size, (r, g, b) = await asyncio.to_thread(_inspect_png_center_rgb_sync, dest_png)
    assert fmt == "PNG"
    assert size == (320, 180)
    assert r > 180 and g < 65 and b < 65
    assert await asyncio.to_thread(_list_tmp_pngs_sync, out_dir) == []


@pytest.mark.asyncio
async def test_extract_last_frame_png_short_three_frame_video_matches_final_frame(
    tmp_path: Path,
) -> None:
    video_path = await _generate_color_sequence_mp4(
        tmp_path / "short_3f.mp4",
        frame_colors=[(20, 40, 220), (30, 200, 50), (240, 220, 20)],
        fps=20,
    )
    video_probe = await probe_media(video_path)
    assert video_probe["duration_ms"] == 150

    out_dir = tmp_path / "short_frames"
    dest_png = out_dir / "short_last.png"

    result = await extract_last_frame_png(video_path, dest_png)

    assert await asyncio.to_thread(dest_png.is_file)
    assert result["width"] == 320
    assert result["height"] == 180
    assert _SHA256_HEX_RE.fullmatch(str(result["sha256"])) is not None
    assert result["sha256"] == await compute_sha256(dest_png)
    assert result["file_size_bytes"] > 0

    fmt, size, (r, g, b) = await asyncio.to_thread(_inspect_png_center_rgb_sync, dest_png)
    assert fmt == "PNG"
    assert size == (320, 180)
    assert r > 180 and g > 170 and b < 70
    assert await asyncio.to_thread(_list_tmp_pngs_sync, out_dir) == []


@pytest.mark.asyncio
async def test_extract_last_frame_png_single_frame_video(tmp_path: Path) -> None:
    video_path = await _generate_color_sequence_mp4(
        tmp_path / "single_1f.mp4",
        frame_colors=[(20, 220, 230)],
        fps=16,
    )
    out_dir = tmp_path / "single_frames"
    dest_png = out_dir / "single_last.png"

    result = await extract_last_frame_png(video_path, dest_png)

    assert await asyncio.to_thread(dest_png.is_file)
    assert result["width"] == 320
    assert result["height"] == 180
    assert _SHA256_HEX_RE.fullmatch(str(result["sha256"])) is not None
    assert result["sha256"] == await compute_sha256(dest_png)
    assert result["file_size_bytes"] > 0

    fmt, size, (r, g, b) = await asyncio.to_thread(_inspect_png_center_rgb_sync, dest_png)
    assert fmt == "PNG"
    assert size == (320, 180)
    assert r < 70 and g > 170 and b > 170
    assert await asyncio.to_thread(_list_tmp_pngs_sync, out_dir) == []


@pytest.mark.asyncio
async def test_extract_last_frame_png_missing_file_and_corrupt_mp4_errors(
    tmp_path: Path,
) -> None:
    missing_video = tmp_path / "does_not_exist.mp4"
    with pytest.raises(FileNotFoundError):
        await extract_last_frame_png(missing_video, tmp_path / "unused.png")

    corrupt_video = tmp_path / "corrupt.mp4"
    await asyncio.to_thread(
        corrupt_video.write_bytes,
        b"not-a-valid-mp4-stream\x00\xff\x13\x37" * 64,
    )
    out_dir = tmp_path / "corrupt_out"
    dest_png = out_dir / "failed_last.png"

    with pytest.raises(RigSlateError) as exc_info:
        await extract_last_frame_png(corrupt_video, dest_png)

    assert exc_info.value.error_code == "EXTEND_FRAME_FAILED"
    assert exc_info.value.status_code == 500
    assert not await asyncio.to_thread(dest_png.exists)
    assert await asyncio.to_thread(_list_tmp_pngs_sync, out_dir) == []


@pytest.mark.asyncio
async def test_export_rough_cut_reel_video_only_when_audio_track_disabled(
    tmp_path: Path,
) -> None:
    clip_a = await _generate_clip_mp4(
        tmp_path / "audible_a.mp4",
        color="#2244aa",
        duration_sec=1.5,
        audio_freq_hz=440,
    )
    clip_b = await _generate_clip_mp4(
        tmp_path / "audible_b.mp4",
        color="#22aa44",
        duration_sec=1.5,
        audio_freq_hz=660,
    )
    dest_mp4 = tmp_path / "exports" / "video_only.mp4"

    result = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=clip_a), TimelineClipSpec(source_path=clip_b)],
        dest_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=False,
        preserve_clip_audio=True,
        audio_crossfade_ms=150,
    )

    assert await asyncio.to_thread(dest_mp4.is_file)
    assert result["has_audio"] is False
    assert result["audio_crossfade_ms"] == 0
    assert result["audible_clip_count"] == 0
    assert result["audio_mean_volume_db"] is None

    audio_vol = await detect_audio_volume(dest_mp4)
    assert audio_vol["has_audio"] is False
    assert audio_vol["audible"] is False
    assert audio_vol["mean_volume_db"] is None

    probe = await probe_media(dest_mp4)
    assert probe["codec_name"] == "h264"
    assert probe["width"] == 640
    assert probe["height"] == 360
    assert probe["duration_ms"] is not None
    assert 2800 <= int(probe["duration_ms"]) <= 3300


@pytest.mark.asyncio
async def test_export_rough_cut_reel_legacy_silent_stereo_aac_track(tmp_path: Path) -> None:
    clip_a = await _generate_clip_mp4(
        tmp_path / "audible_a.mp4",
        color="#3355bb",
        duration_sec=1.5,
        audio_freq_hz=440,
    )
    clip_b = await _generate_clip_mp4(
        tmp_path / "audible_b.mp4",
        color="#bb5533",
        duration_sec=1.5,
        audio_freq_hz=660,
    )
    dest_mp4 = tmp_path / "exports" / "legacy_silent.mp4"

    result = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=clip_a), TimelineClipSpec(source_path=clip_b)],
        dest_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=False,
        audio_crossfade_ms=150,
    )

    assert await asyncio.to_thread(dest_mp4.is_file)
    assert result["has_audio"] is True
    assert result["audible_clip_count"] == 0
    assert result["audio_crossfade_ms"] == 0

    audio_vol = await detect_audio_volume(dest_mp4)
    assert audio_vol["has_audio"] is True
    assert audio_vol["audible"] is False
    assert audio_vol["codec_name"] == "aac"
    assert audio_vol["channels"] == 2
    assert audio_vol["mean_volume_db"] is not None
    assert float(audio_vol["mean_volume_db"]) <= -60.0

    probe = await probe_media(dest_mp4)
    assert probe["codec_name"] == "h264"
    assert probe["duration_ms"] is not None
    assert 2800 <= int(probe["duration_ms"]) <= 3300


@pytest.mark.asyncio
async def test_export_rough_cut_reel_preserve_single_audible_clip(tmp_path: Path) -> None:
    clip_a = await _generate_clip_mp4(
        tmp_path / "single_audible.mp4",
        color="#2a6eb8",
        duration_sec=1.5,
        audio_freq_hz=440,
    )
    dest_mp4 = tmp_path / "exports" / "single_audible_out.mp4"

    result = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=clip_a)],
        dest_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        audio_crossfade_ms=150,
    )

    assert await asyncio.to_thread(dest_mp4.is_file)
    assert result["has_audio"] is True
    assert result["audible_clip_count"] == 1
    assert result["audio_crossfade_ms"] == 0
    assert result["audio_mean_volume_db"] is not None
    assert float(result["audio_mean_volume_db"]) > -60.0

    audio_vol = await detect_audio_volume(dest_mp4)
    assert audio_vol["has_audio"] is True
    assert audio_vol["audible"] is True
    assert audio_vol["codec_name"] == "aac"
    assert audio_vol["sample_rate"] == 48000
    assert audio_vol["channels"] == 2
    assert audio_vol["mean_volume_db"] is not None
    assert float(audio_vol["mean_volume_db"]) > -60.0

    probe = await probe_media(dest_mp4)
    assert probe["codec_name"] == "h264"
    assert probe["duration_ms"] is not None
    assert 1350 <= int(probe["duration_ms"]) <= 1750


@pytest.mark.asyncio
@pytest.mark.parametrize("crossfade_ms", [0, 150, 300])
async def test_export_rough_cut_reel_preserve_two_audible_clips_with_crossfade(
    tmp_path: Path,
    crossfade_ms: int,
) -> None:
    clip_a = await _generate_clip_mp4(
        tmp_path / f"clip_a_{crossfade_ms}.mp4",
        color="#2266cc",
        duration_sec=1.5,
        audio_freq_hz=440,
    )
    clip_b = await _generate_clip_mp4(
        tmp_path / f"clip_b_{crossfade_ms}.mp4",
        color="#cc6622",
        duration_sec=1.5,
        audio_freq_hz=660,
    )
    dest_mp4 = tmp_path / "exports" / f"two_audible_{crossfade_ms}ms.mp4"

    result = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=clip_a), TimelineClipSpec(source_path=clip_b)],
        dest_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        audio_crossfade_ms=crossfade_ms,
    )

    assert await asyncio.to_thread(dest_mp4.is_file)
    assert result["has_audio"] is True
    assert result["audible_clip_count"] == 2
    assert result["audio_crossfade_ms"] == crossfade_ms
    assert result["audio_mean_volume_db"] is not None
    assert float(result["audio_mean_volume_db"]) > -60.0

    audio_vol = await detect_audio_volume(dest_mp4)
    assert audio_vol["has_audio"] is True
    assert audio_vol["audible"] is True
    assert audio_vol["codec_name"] == "aac"
    assert audio_vol["sample_rate"] == 48000
    assert audio_vol["channels"] == 2
    assert audio_vol["mean_volume_db"] is not None
    assert float(audio_vol["mean_volume_db"]) > -60.0

    probe = await probe_media(dest_mp4)
    assert probe["codec_name"] == "h264"
    assert probe["width"] == 640
    assert probe["height"] == 360
    assert probe["duration_ms"] is not None
    assert 2800 <= int(probe["duration_ms"]) <= 3300


@pytest.mark.asyncio
async def test_export_rough_cut_reel_mixed_audible_silent_audible_with_crossfade(
    tmp_path: Path,
) -> None:
    audible_first = await _generate_clip_mp4(
        tmp_path / "mixed_1_audible.mp4",
        color="#2458a8",
        duration_sec=1.5,
        audio_freq_hz=440,
    )
    silent_middle = await _generate_clip_mp4(
        tmp_path / "mixed_2_silent.mp4",
        color="#555555",
        duration_sec=1.5,
        audio_freq_hz=None,
    )
    audible_last = await _generate_clip_mp4(
        tmp_path / "mixed_3_audible.mp4",
        color="#a85824",
        duration_sec=1.5,
        audio_freq_hz=587,
    )
    dest_mp4 = tmp_path / "exports" / "mixed_crossfade_150ms.mp4"

    result = await export_rough_cut_reel(
        [
            TimelineClipSpec(source_path=audible_first),
            TimelineClipSpec(source_path=silent_middle),
            TimelineClipSpec(source_path=audible_last),
        ],
        dest_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        audio_crossfade_ms=150,
    )

    assert await asyncio.to_thread(dest_mp4.is_file)
    assert result["has_audio"] is True
    assert result["clip_count"] == 3
    assert result["audible_clip_count"] == 2
    assert result["audio_crossfade_ms"] == 150
    assert result["audio_mean_volume_db"] is not None
    assert float(result["audio_mean_volume_db"]) > -60.0

    audio_vol = await detect_audio_volume(dest_mp4)
    assert audio_vol["has_audio"] is True
    assert audio_vol["audible"] is True
    assert audio_vol["codec_name"] == "aac"
    assert audio_vol["sample_rate"] == 48000
    assert audio_vol["channels"] == 2
    assert audio_vol["mean_volume_db"] is not None
    assert float(audio_vol["mean_volume_db"]) > -60.0

    probe = await probe_media(dest_mp4)
    assert probe["codec_name"] == "h264"
    assert probe["duration_ms"] is not None
    assert 4250 <= int(probe["duration_ms"]) <= 4800


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_crossfade", [75, -10, 500, True])
async def test_export_rough_cut_reel_rejects_unsupported_crossfade_ms(
    tmp_path: Path,
    bad_crossfade: Any,
) -> None:
    clip = await _generate_clip_mp4(
        tmp_path / "valid_clip.mp4",
        color="#336699",
        duration_sec=1.0,
        audio_freq_hz=440,
    )
    dest_mp4 = tmp_path / "exports" / "invalid_crossfade.mp4"

    with pytest.raises(RigSlateError) as exc_info:
        await export_rough_cut_reel(
            [TimelineClipSpec(source_path=clip)],
            dest_mp4,
            audio_crossfade_ms=bad_crossfade,
        )

    assert exc_info.value.error_code == "INVALID_TIMELINE"
    assert exc_info.value.status_code == 400
    assert not await asyncio.to_thread(dest_mp4.exists)
