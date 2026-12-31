"""Unit and ASGI integration tests for Cycle 4 audio sync, ambient prompting, and loudness."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from rigslate_server.compiler.workflow_compiler import (
    DEFAULT_AUDIO_CFG,
    DEFAULT_AUDIO_NEGATIVE_PROMPT,
    MMAUDIO_SYNC_FPS,
    WorkflowCompiler,
    build_grounded_ambient_audio_prompt,
)
from rigslate_server.config import AppConfig
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.errors import RequestValidationError, RigSlateError
from rigslate_server.main import create_app
from rigslate_server.media.ffmpeg import (
    TimelineClipSpec,
    detect_audio_volume,
    export_rough_cut_reel,
    find_ffmpeg,
    mux_video_and_audio_atomic,
    prepare_video_for_mmaudio_sync,
    probe_av_sync,
)
from rigslate_server.schemas import ShotParams

_TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})
_MEAN_VOLUME_RE = re.compile(
    r"mean_volume:\s*([-+]?(?:\d+(?:\.\d+)?|inf))\s*dB",
    re.IGNORECASE,
)


async def _run_ffmpeg(args: list[str]) -> str:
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
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")
    assert proc.returncode == 0, f"ffmpeg exited with code {proc.returncode}: {stderr_text}"
    return stderr_text


async def _measure_segment_mean_volume_db(
    media_path: Path,
    *,
    start_sec: float,
    duration_sec: float,
) -> float:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH for loudness measurement"
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-hide_banner",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration_sec:.3f}",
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
    _, stderr_bytes = await proc.communicate()
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")
    assert proc.returncode == 0, f"volumedetect failed: {stderr_text}"
    match = _MEAN_VOLUME_RE.search(stderr_text)
    assert match is not None, f"mean_volume not found in ffmpeg output: {stderr_text}"
    return float(match.group(1))


async def _generate_synthetic_video_mp4(
    dest_mp4: Path,
    *,
    color: str = "#2b5c8f",
    duration_sec: float = 1.5,
    fps: int = 16,
    width: int = 320,
    height: int = 180,
    audio_freq_hz: int | None = None,
    audio_gain_db: float = 0.0,
    digital_silence_audio: bool = False,
) -> Path:
    cmd: list[str] = [
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:r={fps}:d={duration_sec:.3f}",
    ]
    if digital_silence_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-t",
                f"{duration_sec:.3f}",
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
    elif audio_freq_hz is not None:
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
                "-af",
                f"volume={audio_gain_db:.1f}dB",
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


async def _generate_synthetic_audio_flac(
    dest_flac: Path,
    *,
    duration_sec: float,
    freq_hz: int = 440,
) -> Path:
    await _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq_hz}:sample_rate=44100:duration={duration_sec:.3f}",
            "-ac",
            "2",
            "-c:a",
            "flac",
            str(dest_flac),
        ]
    )
    assert await asyncio.to_thread(dest_flac.is_file)
    return dest_flac


def _list_tmp_mp4s_sync(directory: Path) -> list[Path]:
    return list(directory.glob("*.tmp.mp4"))


async def _poll_take_until_terminal(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    *,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_take: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert resp.status_code == 200
        for take in resp.json():
            if take["id"] == take_id:
                last_take = take
                if take["status"] in _TERMINAL_TAKE_STATUSES:
                    return dict(take)
                break
        await asyncio.sleep(0.03)
    raise AssertionError(
        f"Take {take_id} did not reach terminal state within {timeout_sec}s; last={last_take}"
    )


class _InspectingMockAdapter(MockEngineAdapter):
    """MockEngineAdapter subclass that records submitted graphs and uploaded media probes."""

    def __init__(self, *, work_dir: Path, step_delay_sec: float = 0.005) -> None:
        super().__init__(work_dir=work_dir, step_delay_sec=step_delay_sec, total_steps=3)
        self.submitted_mmaudio_graphs: list[dict[str, Any]] = []
        self.uploaded_video_sync_probes: list[dict[str, Any]] = []

    async def upload_image(self, local_path: Path) -> str:
        if local_path.suffix.lower() == ".mp4":
            sync_info = await probe_av_sync(local_path)
            self.uploaded_video_sync_probes.append(sync_info)
        return await super().upload_image(local_path)

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        meta = graph.get("_meta", {})
        if isinstance(meta, dict) and meta.get("kind") == "mmaudio_v2a":
            self.submitted_mmaudio_graphs.append(json.loads(json.dumps(graph)))
        return await super().submit(graph, client_id)


@pytest.mark.asyncio
async def test_prepare_video_for_mmaudio_sync_resamples_16fps_to_24fps_and_strips_audio(
    tmp_path: Path,
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    src_mp4 = await _generate_synthetic_video_mp4(
        tmp_path / "source_16fps_with_audio.mp4",
        color="#2d6496",
        duration_sec=1.5,
        fps=16,
        audio_freq_hz=440,
        audio_gain_db=-10.0,
    )
    src_sync = await probe_av_sync(src_mp4)
    assert src_sync["video_fps"] == pytest.approx(16.0, abs=0.1)
    assert src_sync["video_nb_frames"] == 24
    assert src_sync["has_audio"] is True

    out_dir = tmp_path / "synced"
    dest_mp4 = out_dir / "clip_24fps.mp4"
    result = await prepare_video_for_mmaudio_sync(src_mp4, dest_mp4, target_fps=24)

    assert await asyncio.to_thread(dest_mp4.is_file)
    assert await asyncio.to_thread(_list_tmp_mp4s_sync, out_dir) == []
    assert result["path"] == str(dest_mp4)
    assert result["fps"] == pytest.approx(24.0, abs=0.1)
    assert isinstance(result["nb_frames"], int)
    assert result["nb_frames"] >= 34
    assert result["nb_frames"] > int(src_sync["video_nb_frames"])
    expected_exact_duration = round(result["nb_frames"] / result["fps"], 4)
    assert result["duration_sec"] == pytest.approx(expected_exact_duration, abs=0.01)
    assert result["duration_sec"] == pytest.approx(1.5, abs=0.1)

    dest_sync = await probe_av_sync(dest_mp4)
    assert dest_sync["video_fps"] == pytest.approx(24.0, abs=0.1)
    assert dest_sync["video_nb_frames"] == result["nb_frames"]
    assert dest_sync["has_audio"] is False
    assert dest_sync["audio_duration_sec"] is None
    assert dest_sync["av_sync_delta_ms"] is None

    dest_vol = await detect_audio_volume(dest_mp4)
    assert dest_vol["has_audio"] is False
    assert dest_vol["audible"] is False

    raw_probe = await asyncio.to_thread(ffprobe_inspect, dest_mp4)
    video_streams = [s for s in raw_probe.get("streams", []) if s.get("codec_type") == "video"]
    audio_streams = [s for s in raw_probe.get("streams", []) if s.get("codec_type") == "audio"]
    assert len(video_streams) == 1
    assert video_streams[0]["codec_name"] == "h264"
    assert video_streams[0]["pix_fmt"] == "yuv420p"
    assert audio_streams == []


@pytest.mark.asyncio
async def test_prepare_video_for_mmaudio_sync_validation_errors(tmp_path: Path) -> None:
    missing_src = tmp_path / "does_not_exist.mp4"
    with pytest.raises(FileNotFoundError):
        await prepare_video_for_mmaudio_sync(missing_src, tmp_path / "out.mp4")

    valid_src = await _generate_synthetic_video_mp4(
        tmp_path / "valid_16fps.mp4",
        duration_sec=0.5,
        fps=16,
    )
    for bad_fps in (4, 120, True):
        with pytest.raises(RigSlateError) as exc_info:
            await prepare_video_for_mmaudio_sync(
                valid_src,
                tmp_path / "invalid_fps_out.mp4",
                target_fps=bad_fps,  # type: ignore[arg-type]
            )
        assert exc_info.value.error_code == "MEDIA_PIPELINE_ERROR"
        assert exc_info.value.status_code == 400


def test_compile_mmaudio_v2a_defaults_and_input_fps_clamping(repo_root: Path) -> None:
    template_path = repo_root / "engine" / "workflows" / "mmaudio_v2a.json"
    template = json.loads(template_path.read_text(encoding="utf-8"))
    assert template["1"]["inputs"]["force_rate"] == 24
    assert template["4"]["inputs"]["cfg"] == 4.0
    template_neg = str(template["4"]["inputs"]["negative_prompt"]).lower()
    assert "buzzing" in template_neg
    assert "mismatched footsteps" in template_neg

    assert MMAUDIO_SYNC_FPS == 24
    assert DEFAULT_AUDIO_CFG == 4.0
    assert "buzzing" in DEFAULT_AUDIO_NEGATIVE_PROMPT.lower()
    assert "mismatched footsteps" in DEFAULT_AUDIO_NEGATIVE_PROMPT.lower()

    default_shot_params = ShotParams()
    assert default_shot_params.audio_cfg == 4.0
    assert "buzzing" in default_shot_params.audio_negative_prompt.lower()
    assert "mismatched footsteps" in default_shot_params.audio_negative_prompt.lower()

    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    default_compiled = compiler.compile_mmaudio_v2a(
        video_filename="synced_clip.mp4",
        duration_sec=3.0,
        prompt="rain hitting metal awning",
    )
    assert default_compiled.graph["1"]["inputs"]["force_rate"] == 24
    assert default_compiled.graph["4"]["inputs"]["cfg"] == 4.0
    default_neg = str(default_compiled.graph["4"]["inputs"]["negative_prompt"])
    assert default_neg == DEFAULT_AUDIO_NEGATIVE_PROMPT
    assert "buzzing" in default_neg.lower()
    assert "mismatched footsteps" in default_neg.lower()
    assert default_compiled.resolved_params["input_fps"] == 24
    assert default_compiled.resolved_params["cfg"] == 4.0
    assert default_compiled.graph["_meta"]["input_fps"] == 24

    blank_neg_compiled = compiler.compile_mmaudio_v2a(
        video_filename="synced_clip.mp4",
        duration_sec=3.0,
        prompt="wind through pines",
        negative_prompt="   ",
    )
    assert (
        blank_neg_compiled.graph["4"]["inputs"]["negative_prompt"] == DEFAULT_AUDIO_NEGATIVE_PROMPT
    )

    custom_30fps = compiler.compile_mmaudio_v2a(
        video_filename="synced_clip.mp4",
        duration_sec=3.0,
        prompt="rain hitting metal awning",
        input_fps=30,
    )
    assert custom_30fps.graph["1"]["inputs"]["force_rate"] == 30
    assert custom_30fps.resolved_params["input_fps"] == 30
    assert custom_30fps.workflow_hash != default_compiled.workflow_hash

    clamped_low = compiler.compile_mmaudio_v2a(
        video_filename="synced_clip.mp4",
        duration_sec=3.0,
        prompt="rain hitting metal awning",
        input_fps=2,
    )
    assert clamped_low.graph["1"]["inputs"]["force_rate"] == 8
    assert clamped_low.resolved_params["input_fps"] == 8

    clamped_high = compiler.compile_mmaudio_v2a(
        video_filename="synced_clip.mp4",
        duration_sec=3.0,
        prompt="rain hitting metal awning",
        input_fps=144,
    )
    assert clamped_high.graph["1"]["inputs"]["force_rate"] == 60
    assert clamped_high.resolved_params["input_fps"] == 60

    with pytest.raises(RequestValidationError):
        compiler.compile_mmaudio_v2a(
            video_filename="synced_clip.mp4",
            duration_sec=3.0,
            prompt="rain hitting metal awning",
            input_fps=True,  # type: ignore[arg-type]
        )

    presets = json.loads((repo_root / "registry" / "presets.json").read_text(encoding="utf-8"))
    dolly_preset = next(item for item in presets if item["id"] == "dolly_push_in")
    stage1_defaults = compiler.compile_i2v(
        shot={
            "id": "shot_c4_defaults",
            "preset_id": "dolly_push_in",
            "prompt": "Rainy city courtyard at dusk",
            "negative_prompt": "",
            "params": {
                "engine_backend": "wan22_i2v",
                "audio_mode": "mmaudio",
                "duration_sec": 3,
                "fps": 16,
            },
        },
        preset=dolly_preset,
        tier="tier_mid_12g",
        seed=42,
        start_frame_name="start.png",
    )
    assert stage1_defaults.resolved_params["audio_cfg"] == 4.0
    assert stage1_defaults.resolved_params["audio_negative_prompt"] == DEFAULT_AUDIO_NEGATIVE_PROMPT


def test_build_grounded_ambient_audio_prompt_strips_jargon_and_footsteps() -> None:
    scene = (
        "Push-in camera on rainy neon Tokyo alley at midnight with puddles reflecting "
        "storefront signs, smooth dolly push-in, 35mm cinema lens, shallow depth of field, "
        "continuous walking forward, rhythmic footsteps on wet asphalt, 4k HDR, cinematic lighting"
    )
    grounded = build_grounded_ambient_audio_prompt(scene)
    lowered = grounded.lower()

    assert "rainy neon tokyo alley at midnight" in lowered
    assert "puddles reflecting storefront signs" in lowered
    assert "wet asphalt" in lowered
    assert "natural environmental room tone" in lowered
    assert "subtle synchronized foley matching visible motion only" in lowered

    for forbidden in (
        "push-in",
        "dolly",
        "camera",
        "35mm",
        "cinema lens",
        "depth of field",
        "walking",
        "footsteps",
        "4k",
        "hdr",
        "cinematic lighting",
    ):
        assert forbidden not in lowered

    styled_scene = (
        "photorealistic live-action 35mm film photography, natural lighting, "
        "authentic skin and material textures, realistic optical depth of field, "
        "subtle natural 35mm film grain, wind rustling through quiet pine forest at dusk"
    )
    styled_grounded = build_grounded_ambient_audio_prompt(
        styled_scene,
        visual_style="live_action_realism",
    )
    styled_lower = styled_grounded.lower()
    assert "wind rustling through quiet pine forest at dusk" in styled_lower
    assert "photorealistic" not in styled_lower
    assert "film grain" not in styled_lower
    assert "skin and material textures" not in styled_lower

    motion_scene = (
        "Crane up reveal over empty wooden train platform in light drizzle, "
        "85mm telephoto lens, steady linear camera motion, slowly strolling forward, "
        "pacing back and forth, whip pan left"
    )
    motion_grounded = build_grounded_ambient_audio_prompt(motion_scene)
    motion_lower = motion_grounded.lower()
    assert "empty wooden train platform in light drizzle" in motion_lower
    for forbidden in ("crane", "85mm", "telephoto", "camera", "strolling", "pacing", "whip pan"):
        assert forbidden not in motion_lower

    empty_result = build_grounded_ambient_audio_prompt("")
    whitespace_result = build_grounded_ambient_audio_prompt("   \n\t  ")
    jargon_only_result = build_grounded_ambient_audio_prompt(
        "Smooth dolly push-in, 35mm cinema lens, handheld camera movement, "
        "continuous walking forward, steady footsteps, 4k HDR"
    )
    assert empty_result == whitespace_result == jargon_only_result
    assert empty_result.strip() != ""
    assert "natural environmental room tone" in empty_result.lower()
    for forbidden in ("dolly", "35mm", "camera", "walking", "footsteps"):
        assert forbidden not in jargon_only_result.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_duration_sec", [0.6, 2.5])
async def test_mux_video_and_audio_atomic_sync_for_shorter_and_longer_audio(
    tmp_path: Path,
    audio_duration_sec: float,
) -> None:
    video_mp4 = await _generate_synthetic_video_mp4(
        tmp_path / f"video_1p25s_{audio_duration_sec:.1f}.mp4",
        color="#336699",
        duration_sec=1.25,
        fps=16,
    )
    audio_flac = await _generate_synthetic_audio_flac(
        tmp_path / f"audio_{audio_duration_sec:.1f}s.flac",
        duration_sec=audio_duration_sec,
        freq_hz=440 if audio_duration_sec < 1.0 else 587,
    )
    out_dir = tmp_path / "muxed"
    dest_mp4 = out_dir / f"muxed_{audio_duration_sec:.1f}s.mp4"

    muxed_path = await mux_video_and_audio_atomic(video_mp4, audio_flac, dest_mp4)
    assert muxed_path == dest_mp4
    assert await asyncio.to_thread(dest_mp4.is_file)
    assert await asyncio.to_thread(_list_tmp_mp4s_sync, out_dir) == []

    sync = await probe_av_sync(dest_mp4)
    assert sync["has_audio"] is True
    assert sync["video_duration_sec"] == pytest.approx(1.25, abs=0.05)
    assert sync["audio_duration_sec"] == pytest.approx(1.25, abs=0.05)
    assert sync["av_sync_delta_ms"] is not None
    assert float(sync["av_sync_delta_ms"]) <= 40.0

    vol = await detect_audio_volume(dest_mp4)
    assert vol["has_audio"] is True
    assert vol["audible"] is True
    assert vol["codec_name"] == "aac"
    assert vol["sample_rate"] == 48000
    assert vol["channels"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("crossfade_ms", [0, 150, 300])
async def test_export_rough_cut_reel_loudness_normalization_and_av_sync_across_crossfades(
    tmp_path: Path,
    crossfade_ms: int,
) -> None:
    quiet_clip = await _generate_synthetic_video_mp4(
        tmp_path / f"quiet_clip_{crossfade_ms}.mp4",
        color="#1d3d6e",
        duration_sec=2.0,
        fps=16,
        audio_freq_hz=440,
        audio_gain_db=-10.0,
    )
    loud_clip = await _generate_synthetic_video_mp4(
        tmp_path / f"loud_clip_{crossfade_ms}.mp4",
        color="#8a3d1d",
        duration_sec=2.0,
        fps=16,
        audio_freq_hz=660,
        audio_gain_db=16.0,
    )

    quiet_vol = await detect_audio_volume(quiet_clip)
    loud_vol = await detect_audio_volume(loud_clip)
    assert quiet_vol["mean_volume_db"] is not None
    assert loud_vol["mean_volume_db"] is not None
    assert -37.0 <= float(quiet_vol["mean_volume_db"]) <= -31.0
    assert -11.0 <= float(loud_vol["mean_volume_db"]) <= -5.0

    norm_mp4 = tmp_path / "exports" / f"reel_norm_{crossfade_ms}ms.mp4"
    raw_mp4 = tmp_path / "exports" / f"reel_raw_{crossfade_ms}ms.mp4"

    norm_result = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=quiet_clip), TimelineClipSpec(source_path=loud_clip)],
        norm_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        audio_crossfade_ms=crossfade_ms,
        normalize_loudness=True,
    )
    raw_result = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=quiet_clip), TimelineClipSpec(source_path=loud_clip)],
        raw_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        audio_crossfade_ms=crossfade_ms,
        normalize_loudness=False,
    )

    assert await asyncio.to_thread(norm_mp4.is_file)
    assert await asyncio.to_thread(raw_mp4.is_file)

    assert norm_result["loudness_normalized"] is True
    assert raw_result["loudness_normalized"] is False
    assert norm_result["audio_crossfade_ms"] == crossfade_ms
    assert raw_result["audio_crossfade_ms"] == crossfade_ms
    assert norm_result["audible_clip_count"] == 2
    assert raw_result["audible_clip_count"] == 2

    assert norm_result["av_sync_delta_ms"] is not None
    assert float(norm_result["av_sync_delta_ms"]) <= 40.0
    assert raw_result["av_sync_delta_ms"] is not None
    assert float(raw_result["av_sync_delta_ms"]) <= 40.0

    norm_sync = await probe_av_sync(norm_mp4)
    raw_sync = await probe_av_sync(raw_mp4)
    assert norm_sync["av_sync_delta_ms"] is not None
    assert float(norm_sync["av_sync_delta_ms"]) <= 40.0
    assert raw_sync["av_sync_delta_ms"] is not None
    assert float(raw_sync["av_sync_delta_ms"]) <= 40.0

    # Measure loudness in the steady middle of clip 1 and clip 2 to prove balanced output.
    norm_clip1_db = await _measure_segment_mean_volume_db(norm_mp4, start_sec=0.3, duration_sec=1.1)
    norm_clip2_db = await _measure_segment_mean_volume_db(norm_mp4, start_sec=2.4, duration_sec=1.1)
    raw_clip1_db = await _measure_segment_mean_volume_db(raw_mp4, start_sec=0.3, duration_sec=1.1)
    raw_clip2_db = await _measure_segment_mean_volume_db(raw_mp4, start_sec=2.4, duration_sec=1.1)

    norm_spread = abs(norm_clip2_db - norm_clip1_db)
    raw_spread = abs(raw_clip2_db - raw_clip1_db)
    assert raw_spread >= 18.0
    assert norm_spread <= 6.0
    assert norm_spread < raw_spread - 12.0

    assert norm_result["audio_mean_volume_db"] is not None
    assert -24.0 <= float(norm_result["audio_mean_volume_db"]) <= -12.0


@pytest.mark.asyncio
async def test_export_rough_cut_reel_mixed_silent_and_audible_clips_with_normalization(
    tmp_path: Path,
) -> None:
    quiet_clip = await _generate_synthetic_video_mp4(
        tmp_path / "mix_1_quiet.mp4",
        color="#224488",
        duration_sec=1.5,
        fps=16,
        audio_freq_hz=440,
        audio_gain_db=-10.0,
    )
    video_only_clip = await _generate_synthetic_video_mp4(
        tmp_path / "mix_2_no_audio.mp4",
        color="#444444",
        duration_sec=1.5,
        fps=16,
    )
    digital_silence_clip = await _generate_synthetic_video_mp4(
        tmp_path / "mix_3_digital_silence.mp4",
        color="#666666",
        duration_sec=1.5,
        fps=16,
        digital_silence_audio=True,
    )
    loud_clip = await _generate_synthetic_video_mp4(
        tmp_path / "mix_4_loud.mp4",
        color="#884422",
        duration_sec=1.5,
        fps=16,
        audio_freq_hz=660,
        audio_gain_db=16.0,
    )

    mixed_out = tmp_path / "exports" / "mixed_normalized.mp4"
    mixed_result = await export_rough_cut_reel(
        [
            TimelineClipSpec(source_path=quiet_clip),
            TimelineClipSpec(source_path=video_only_clip),
            TimelineClipSpec(source_path=digital_silence_clip),
            TimelineClipSpec(source_path=loud_clip),
        ],
        mixed_out,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        audio_crossfade_ms=150,
        normalize_loudness=True,
    )
    assert await asyncio.to_thread(mixed_out.is_file)
    assert mixed_result["has_audio"] is True
    assert mixed_result["loudness_normalized"] is True
    assert mixed_result["av_sync_delta_ms"] is not None
    assert float(mixed_result["av_sync_delta_ms"]) <= 40.0

    mixed_vol = await detect_audio_volume(mixed_out)
    assert mixed_vol["has_audio"] is True
    assert mixed_vol["audible"] is True
    assert mixed_vol["codec_name"] == "aac"
    assert mixed_vol["sample_rate"] == 48000
    assert mixed_vol["channels"] == 2

    all_silent_out = tmp_path / "exports" / "all_silent_normalized.mp4"
    all_silent_result = await export_rough_cut_reel(
        [
            TimelineClipSpec(source_path=video_only_clip),
            TimelineClipSpec(source_path=digital_silence_clip),
        ],
        all_silent_out,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        audio_crossfade_ms=150,
        normalize_loudness=True,
    )
    assert await asyncio.to_thread(all_silent_out.is_file)
    assert all_silent_result["has_audio"] is True
    assert all_silent_result["loudness_normalized"] is False
    assert all_silent_result["av_sync_delta_ms"] is not None
    assert float(all_silent_result["av_sync_delta_ms"]) <= 40.0


@pytest.mark.asyncio
async def test_api_mmaudio_grounded_prompt_sync_and_timeline_export_e2e(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
) -> None:
    spy_adapter = _InspectingMockAdapter(
        work_dir=isolated_config.home_dir / "c4_spy_engine",
        step_delay_sec=0.005,
    )
    app = create_app(config=isolated_config, adapter=spy_adapter)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "Cycle 4 Audio Sync E2E"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        upload_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "harbor_start.png",
                    make_png_bytes(width=320, height=180, color=(38, 76, 124)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert upload_resp.status_code == 201
        start_asset_id = upload_resp.json()["id"]

        blank_audio_scene_prompt = (
            "Push-in camera on misty harbor pier with gentle ocean waves, "
            "smooth dolly push-in, 35mm cinema lens, continuous walking forward, "
            "rhythmic footsteps on wet timber planks"
        )
        expected_grounded_prompt = build_grounded_ambient_audio_prompt(
            blank_audio_scene_prompt,
            visual_style="live_action_realism",
        )

        shot_fallback_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Grounded Ambient Fallback Shot",
                "start_frame_asset_id": start_asset_id,
                "prompt": blank_audio_scene_prompt,
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "visual_style": "live_action_realism",
                    "audio_mode": "mmaudio",
                    "audio_prompt": "   ",
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_fallback_resp.status_code == 201
        shot_fallback_id = shot_fallback_resp.json()["id"]

        explicit_audio_prompt = "crisp campfire crackle and distant night crickets"
        shot_verbatim_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Verbatim Audio Prompt Shot",
                "start_frame_asset_id": start_asset_id,
                "prompt": "Push-in camera on alpine clearing under twilight stars",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "audio_mode": "mmaudio",
                    "audio_prompt": f"  {explicit_audio_prompt}  ",
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_verbatim_resp.status_code == 201
        shot_verbatim_id = shot_verbatim_resp.json()["id"]

        render_fallback_resp = await client.post(
            f"/api/v1/shots/{shot_fallback_id}/render",
            json={"seed": 8101, "tier_override": "tier_mid_12g"},
        )
        assert render_fallback_resp.status_code == 202
        take_fallback_id = render_fallback_resp.json()["id"]
        take_fallback = await _poll_take_until_terminal(client, shot_fallback_id, take_fallback_id)

        assert take_fallback["status"] == "completed"
        assert take_fallback["has_audio"] is True
        fallback_delta = take_fallback["resolved_params"].get("av_sync_delta_ms")
        assert fallback_delta is not None
        assert float(fallback_delta) <= 40.0
        assert take_fallback["resolved_params"]["audio_prompt_used"] == expected_grounded_prompt
        assert "misty harbor pier" in expected_grounded_prompt.lower()
        assert "footsteps" not in expected_grounded_prompt.lower()
        assert "dolly" not in expected_grounded_prompt.lower()

        fallback_sidecar_path = project_root / "takes" / f"{take_fallback_id}.json"
        fallback_sidecar = json.loads(
            await asyncio.to_thread(fallback_sidecar_path.read_text, encoding="utf-8")
        )
        assert fallback_sidecar["resolved_params"]["audio_prompt_used"] == expected_grounded_prompt
        assert fallback_sidecar["resolved_params"]["av_sync_delta_ms"] is not None
        assert float(fallback_sidecar["resolved_params"]["av_sync_delta_ms"]) <= 40.0
        assert fallback_sidecar["output"]["av_sync_delta_ms"] is not None
        assert float(fallback_sidecar["output"]["av_sync_delta_ms"]) <= 40.0

        render_verbatim_resp = await client.post(
            f"/api/v1/shots/{shot_verbatim_id}/render",
            json={"seed": 8102, "tier_override": "tier_mid_12g"},
        )
        assert render_verbatim_resp.status_code == 202
        take_verbatim_id = render_verbatim_resp.json()["id"]
        take_verbatim = await _poll_take_until_terminal(client, shot_verbatim_id, take_verbatim_id)

        assert take_verbatim["status"] == "completed"
        assert take_verbatim["has_audio"] is True
        verbatim_delta = take_verbatim["resolved_params"].get("av_sync_delta_ms")
        assert verbatim_delta is not None
        assert float(verbatim_delta) <= 40.0
        assert take_verbatim["resolved_params"]["audio_prompt_used"] == explicit_audio_prompt

        verbatim_sidecar_path = project_root / "takes" / f"{take_verbatim_id}.json"
        verbatim_sidecar = json.loads(
            await asyncio.to_thread(verbatim_sidecar_path.read_text, encoding="utf-8")
        )
        assert verbatim_sidecar["resolved_params"]["audio_prompt_used"] == explicit_audio_prompt
        assert verbatim_sidecar["output"]["av_sync_delta_ms"] is not None
        assert float(verbatim_sidecar["output"]["av_sync_delta_ms"]) <= 40.0

        assert len(spy_adapter.submitted_mmaudio_graphs) == 2
        fallback_graph, verbatim_graph = spy_adapter.submitted_mmaudio_graphs
        assert fallback_graph["1"]["inputs"]["force_rate"] == 24
        assert fallback_graph["4"]["inputs"]["cfg"] == 4.0
        assert fallback_graph["4"]["inputs"]["prompt"] == expected_grounded_prompt
        assert "buzzing" in str(fallback_graph["4"]["inputs"]["negative_prompt"]).lower()
        assert (
            "mismatched footsteps" in str(fallback_graph["4"]["inputs"]["negative_prompt"]).lower()
        )
        assert verbatim_graph["1"]["inputs"]["force_rate"] == 24
        assert verbatim_graph["4"]["inputs"]["cfg"] == 4.0
        assert verbatim_graph["4"]["inputs"]["prompt"] == explicit_audio_prompt

        assert len(spy_adapter.uploaded_video_sync_probes) == 2
        for uploaded_probe in spy_adapter.uploaded_video_sync_probes:
            assert uploaded_probe["video_fps"] == pytest.approx(24.0, abs=0.1)
            assert uploaded_probe["has_audio"] is False

        # Export rough-cut reel with default normalize_loudness=True.
        export_resp = await client.post(
            f"/api/v1/projects/{project_id}/timeline/export",
            json={
                "clips": [
                    {"shot_id": shot_fallback_id, "take_id": take_fallback_id},
                    {"shot_id": shot_verbatim_id, "take_id": take_verbatim_id},
                ],
                "title": "Cycle 4 Normalized Cut",
                "fps": 24,
                "include_audio_track": True,
                "preserve_clip_audio": True,
                "audio_crossfade_ms": 150,
            },
        )
        assert export_resp.status_code == 201
        export_body = export_resp.json()
        assert export_body["loudness_normalized"] is True
        assert export_body["av_sync_delta_ms"] is not None
        assert float(export_body["av_sync_delta_ms"]) <= 40.0
        assert export_body["has_audio"] is True
        assert export_body["audible_clip_count"] == 2

        exported_mp4 = project_root / export_body["asset"]["rel_path"]
        assert await asyncio.to_thread(exported_mp4.is_file)
        exported_sync = await probe_av_sync(exported_mp4)
        assert exported_sync["av_sync_delta_ms"] is not None
        assert float(exported_sync["av_sync_delta_ms"]) <= 40.0

        export_sidecar_path = exported_mp4.with_suffix(".json")
        assert await asyncio.to_thread(export_sidecar_path.is_file)
        export_sidecar = json.loads(
            await asyncio.to_thread(export_sidecar_path.read_text, encoding="utf-8")
        )
        assert export_sidecar["loudness_normalized"] is True
        assert export_sidecar["av_sync_delta_ms"] == export_body["av_sync_delta_ms"]
        assert float(export_sidecar["av_sync_delta_ms"]) <= 40.0

        # Confirm explicit normalize_loudness=False is respected and persisted too.
        raw_export_resp = await client.post(
            f"/api/v1/projects/{project_id}/timeline/export",
            json={
                "clips": [
                    {"shot_id": shot_fallback_id, "take_id": take_fallback_id},
                    {"shot_id": shot_verbatim_id, "take_id": take_verbatim_id},
                ],
                "title": "Cycle 4 Raw Cut",
                "fps": 24,
                "include_audio_track": True,
                "preserve_clip_audio": True,
                "audio_crossfade_ms": 0,
                "normalize_loudness": False,
            },
        )
        assert raw_export_resp.status_code == 201
        raw_export_body = raw_export_resp.json()
        assert raw_export_body["loudness_normalized"] is False
        assert raw_export_body["av_sync_delta_ms"] is not None
        assert float(raw_export_body["av_sync_delta_ms"]) <= 40.0

        raw_exported_mp4 = project_root / raw_export_body["asset"]["rel_path"]
        raw_sidecar_path = raw_exported_mp4.with_suffix(".json")
        raw_sidecar = json.loads(
            await asyncio.to_thread(raw_sidecar_path.read_text, encoding="utf-8")
        )
        assert raw_sidecar["loudness_normalized"] is False
        assert raw_sidecar["av_sync_delta_ms"] == raw_export_body["av_sync_delta_ms"]
