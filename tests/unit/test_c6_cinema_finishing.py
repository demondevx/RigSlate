"""Unit, real-FFmpeg, and ASGI integration tests for the Cinema Finishing Suite."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw
from rigslate_server.compiler.workflow_compiler import (
    RIFE_MODEL_FILENAME,
    RIFE_MODEL_ID,
    RIFE_TEMPLATE_NAME,
    WorkflowCompiler,
    compile_rife_interpolation_workflow,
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
    probe_av_sync,
    probe_media,
    resolve_delivery_dimensions,
    verify_video_non_black,
)
from rigslate_server.media.luts import (
    LUT_PRESETS,
    escape_ffmpeg_lut_path,
    get_luts_dir,
    list_lut_presets,
    resolve_lut_path,
)
from rigslate_server.media.subtitles import parse_srt, render_title_slate_png
from rigslate_server.schemas import LutPresetOut, TimelineExportOut

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})
_EXPECTED_LUT_IDS: tuple[str, ...] = (
    "kodak_2383",
    "teal_orange",
    "dark_fantasy_cold",
    "anime_vivid",
    "cinema_noir",
)
_EXPECTED_RIFE_NODE_CLASSES: dict[str, str] = {
    "1": "VHS_LoadVideo",
    "2": "FrameInterpolationModelLoader",
    "3": "FrameInterpolate",
    "4": "VHS_VideoCombine",
}


class _CinemaSpyMockAdapter(MockEngineAdapter):
    """MockEngineAdapter recording chronological submit and VRAM free_memory calls."""

    def __init__(self, *, work_dir: Path, step_delay_sec: float = 0.005) -> None:
        super().__init__(work_dir=work_dir, step_delay_sec=step_delay_sec, total_steps=3)
        self.events: list[tuple[str, Any]] = []
        self.recorded_graphs: list[tuple[str, dict[str, Any]]] = []

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        meta = graph.get("_meta", {})
        kind = meta.get("kind") if isinstance(meta, dict) else None
        if kind == "mmaudio_v2a":
            label = "mmaudio"
        elif kind == "rife_interpolation":
            label = "rife"
        elif kind == "seedvr2_upscale":
            label = "seedvr2"
        else:
            label = "video"
        self.events.append(("submit", label))
        self.recorded_graphs.append((label, graph))
        return await super().submit(graph, client_id)

    async def free_memory(self, unload_models: bool = True) -> None:
        self.events.append(("free_memory", unload_models))
        await super().free_memory(unload_models=unload_models)


class _RecordingWebSocket:
    """In-memory WebSocket double capturing EventHub broadcast payloads."""

    def __init__(self) -> None:
        self.accepted = False
        self.messages: list[dict[str, Any]] = []

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.messages.append(dict(payload))


async def _poll_take_until_terminal(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    *,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert resp.status_code == 200
        for take in resp.json():
            if take["id"] == take_id and take["status"] in _TERMINAL_TAKE_STATUSES:
                return dict(take)
        await asyncio.sleep(0.03)
    raise AssertionError(f"Timed out waiting for take {take_id} to reach a terminal state")


def _write_colorful_frame_png(
    path: Path,
    *,
    width: int = 320,
    height: int = 180,
    variant: int = 0,
) -> Path:
    """Create a saturated multi-region RGB PNG ideal for LUT and transition verification."""
    img = Image.new("RGB", (width, height), (24, 34, 48))
    draw = ImageDraw.Draw(img)
    half_w = width // 2
    half_h = height // 2
    if variant % 2 == 0:
        palettes = (
            (228, 74, 44),
            (32, 168, 212),
            (46, 184, 88),
            (236, 198, 52),
        )
    else:
        palettes = (
            (48, 132, 224),
            (220, 88, 148),
            (240, 152, 46),
            (64, 204, 164),
        )
    draw.rectangle((0, 0, half_w, half_h), fill=palettes[0])
    draw.rectangle((half_w, 0, width, half_h), fill=palettes[1])
    draw.rectangle((0, half_h, half_w, height), fill=palettes[2])
    draw.rectangle((half_w, half_h, width, height), fill=palettes[3])
    draw.ellipse(
        (width // 4, height // 4, width - width // 4, height - height // 4),
        fill=(218, 164, 128),
        outline=(244, 246, 250),
        width=4,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


async def _make_synthetic_av_clip(
    dest_mp4: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 24,
    duration_sec: float = 1.5,
    tone_hz: float = 440.0,
    variant: int = 0,
    solid_rgb: tuple[int, int, int] | None = None,
) -> Path:
    """Generate a real H.264 + AAC 48kHz stereo MP4 clip using FFmpeg."""
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH"
    dest_mp4.parent.mkdir(parents=True, exist_ok=True)

    still_png = dest_mp4.with_suffix(".src.png")
    if solid_rgb is not None:
        img = Image.new("RGB", (width, height), solid_rgb)
        await asyncio.to_thread(img.save, still_png, format="PNG")
    else:
        await asyncio.to_thread(
            _write_colorful_frame_png,
            still_png,
            width=width,
            height=height,
            variant=variant,
        )

    try:
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-t",
            f"{duration_sec:.3f}",
            "-i",
            str(still_png),
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={tone_hz}:sample_rate=48000:duration={duration_sec:.3f}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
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
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        assert proc.returncode == 0, (
            f"FFmpeg clip generation failed: {stderr_bytes.decode('utf-8', errors='replace')}"
        )
        return dest_mp4
    finally:
        await asyncio.to_thread(still_png.unlink, missing_ok=True)


async def _extract_frame_rgb_array(video_path: Path, timestamp_sec: float) -> np.ndarray:
    """Extract a single decoded RGB frame at timestamp_sec as a uint8 numpy array."""
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH"
    out_png = video_path.with_name(f"{video_path.stem}_frame_{round(timestamp_sec * 1000)}.png")
    try:
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-ss",
            f"{timestamp_sec:.3f}",
            "-frames:v",
            "1",
            str(out_png),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        assert proc.returncode == 0 and await asyncio.to_thread(out_png.is_file), (
            f"FFmpeg frame extract failed: {stderr_bytes.decode('utf-8', errors='replace')}"
        )

        def _load_rgb() -> np.ndarray:
            with Image.open(out_png) as img:
                return np.asarray(img.convert("RGB"), dtype=np.uint8)

        return await asyncio.to_thread(_load_rgb)
    finally:
        await asyncio.to_thread(out_png.unlink, missing_ok=True)


def test_rife_template_manifest_and_model_registry_registration(repo_root: Path) -> None:
    template_path = repo_root / "engine" / "workflows" / RIFE_TEMPLATE_NAME
    assert template_path.is_file()
    template = json.loads(template_path.read_text(encoding="utf-8"))
    exec_nodes = {k: v for k, v in template.items() if not k.startswith("_")}
    assert {nid: node["class_type"] for nid, node in exec_nodes.items()} == (
        _EXPECTED_RIFE_NODE_CLASSES
    )
    assert exec_nodes["1"]["inputs"]["video"] == "input_clip.mp4"
    assert exec_nodes["2"]["inputs"]["model_name"] == RIFE_MODEL_FILENAME
    assert exec_nodes["3"]["inputs"]["interp_model"] == ["2", 0]
    assert exec_nodes["3"]["inputs"]["images"] == ["1", 0]
    assert exec_nodes["3"]["inputs"]["multiplier"] == 2
    assert exec_nodes["4"]["inputs"]["images"] == ["3", 0]
    assert exec_nodes["4"]["inputs"]["frame_rate"] == 32
    assert exec_nodes["4"]["inputs"]["format"] == "video/h264-mp4"
    assert exec_nodes["4"]["inputs"]["pix_fmt"] == "yuv420p"

    nodes_manifest = json.loads(
        (repo_root / "engine" / "nodes_manifest.json").read_text(encoding="utf-8")
    )
    core_nodes = set(nodes_manifest["comfyui"]["core_nodes"])
    assert {"FrameInterpolationModelLoader", "FrameInterpolate"}.issubset(core_nodes)

    workflows = nodes_manifest["workflows"]
    assert RIFE_TEMPLATE_NAME in workflows
    spec = workflows[RIFE_TEMPLATE_NAME]
    assert spec["engine_backend"] == "interpolate_rife"
    assert spec["required_custom_nodes"] == ["ComfyUI-VideoHelperSuite"]
    assert set(spec["required_nodes"]) == set(_EXPECTED_RIFE_NODE_CLASSES.values())

    models_manifest = json.loads(
        (repo_root / "registry" / "models.json").read_text(encoding="utf-8")
    )
    rife_entries = [m for m in models_manifest["models"] if m["model_id"] == RIFE_MODEL_ID]
    assert len(rife_entries) == 1
    assert rife_entries[0]["filename"] == RIFE_MODEL_FILENAME
    assert rife_entries[0]["kind"] == "interpolator"
    assert rife_entries[0]["target_subdir"] == "frame_interpolation"


@pytest.mark.parametrize(
    ("source_fps", "target_fps", "expected_multiplier", "expected_output_fps"),
    [
        (16.0, 24, 2, 32),
        (16.0, 48, 3, 48),
        (16.0, 60, 4, 64),
        (24.0, 48, 2, 48),
        (24.0, 60, 3, 72),
    ],
)
def test_compile_rife_interpolation_multipliers_and_node_pins(
    repo_root: Path,
    source_fps: float,
    target_fps: Literal[24, 48, 60],
    expected_multiplier: int,
    expected_output_fps: int,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    compiled = compiler.compile_rife_interpolation(
        video_filename="take_clip_01.mp4",
        source_fps=source_fps,
        target_fps=target_fps,
        filename_prefix="rigslate_rife_test",
        width=1280,
        height=720,
    )

    assert compiled.template_name == RIFE_TEMPLATE_NAME
    assert compiled.required_model_ids == [RIFE_MODEL_ID]
    assert _SHA256_HEX_RE.fullmatch(compiled.workflow_hash) is not None
    expected_sig = f"{RIFE_MODEL_ID}|{RIFE_MODEL_FILENAME}|m{expected_multiplier}"
    assert compiled.model_signature == expected_sig

    graph = compiled.graph
    assert graph["1"]["class_type"] == "VHS_LoadVideo"
    assert graph["1"]["inputs"]["video"] == "take_clip_01.mp4"
    assert graph["2"]["class_type"] == "FrameInterpolationModelLoader"
    assert graph["2"]["inputs"]["model_name"] == RIFE_MODEL_FILENAME
    assert graph["3"]["class_type"] == "FrameInterpolate"
    assert graph["3"]["inputs"]["interp_model"] == ["2", 0]
    assert graph["3"]["inputs"]["images"] == ["1", 0]
    assert graph["3"]["inputs"]["multiplier"] == expected_multiplier
    assert graph["4"]["class_type"] == "VHS_VideoCombine"
    assert graph["4"]["inputs"]["images"] == ["3", 0]
    assert graph["4"]["inputs"]["frame_rate"] == expected_output_fps
    assert graph["4"]["inputs"]["filename_prefix"] == "rigslate_rife_test"

    assert graph["_meta"]["kind"] == "rife_interpolation"
    assert graph["_meta"]["multiplier"] == expected_multiplier
    assert graph["_meta"]["output_fps"] == expected_output_fps
    assert compiled.resolved_params["multiplier"] == expected_multiplier
    assert compiled.resolved_params["output_fps"] == expected_output_fps
    assert compiled.resolved_params["target_fps"] == target_fps
    assert compiled.resolved_params["rife_model_id"] == RIFE_MODEL_ID
    assert compiled.resolved_params["rife_model_filename"] == RIFE_MODEL_FILENAME

    helper_compiled = compile_rife_interpolation_workflow(
        video_filename="take_clip_01.mp4",
        source_fps=source_fps,
        target_fps=target_fps,
        filename_prefix="rigslate_rife_test",
        workflows_dir=repo_root / "engine" / "workflows",
        width=1280,
        height=720,
    )
    assert helper_compiled.workflow_hash == compiled.workflow_hash


@pytest.mark.parametrize(
    "kwargs",
    [
        {"video_filename": "", "source_fps": 16.0, "target_fps": 24},
        {"video_filename": "../escape.mp4", "source_fps": 16.0, "target_fps": 24},
        {"video_filename": "sub/clip.mp4", "source_fps": 16.0, "target_fps": 24},
        {"video_filename": "clip.mp4", "filename_prefix": "../bad", "target_fps": 24},
        {"video_filename": "clip.mp4", "source_fps": 0.0, "target_fps": 24},
        {"video_filename": "clip.mp4", "source_fps": -16.0, "target_fps": 24},
        {"video_filename": "clip.mp4", "source_fps": float("nan"), "target_fps": 24},
        {"video_filename": "clip.mp4", "source_fps": float("inf"), "target_fps": 24},
        {"video_filename": "clip.mp4", "source_fps": True, "target_fps": 24},
        {"video_filename": "clip.mp4", "source_fps": 16.0, "target_fps": 0},
        {"video_filename": "clip.mp4", "source_fps": 16.0, "target_fps": 30},
        {"video_filename": "clip.mp4", "source_fps": 16.0, "target_fps": 120},
        {"video_filename": "clip.mp4", "source_fps": 16.0, "target_fps": True},
        {"video_filename": "clip.mp4", "source_fps": 16.0, "target_fps": 24, "width": 0},
        {"video_filename": "clip.mp4", "source_fps": 16.0, "target_fps": 24, "height": -10},
    ],
)
def test_compile_rife_interpolation_rejects_invalid_inputs(
    repo_root: Path,
    kwargs: dict[str, Any],
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    with pytest.raises(RequestValidationError):
        compiler.compile_rife_interpolation(**kwargs)


@pytest.mark.asyncio
async def test_worker_rife_with_mmaudio_e2e_vram_flush_progress_sync_and_sidecar(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    spy_adapter = _CinemaSpyMockAdapter(
        work_dir=isolated_config.home_dir / "spy_rife_mmaudio_engine",
        step_delay_sec=0.005,
    )
    app = create_app(config=isolated_config, adapter=spy_adapter)
    ws_recorder = _RecordingWebSocket()

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        await app.state.rigslate.hub.connect(ws_recorder)
        try:
            proj_resp = await client.post("/api/v1/projects", json={"name": "RIFE + MMAudio E2E"})
            assert proj_resp.status_code == 201
            project = proj_resp.json()
            project_id = project["id"]
            project_root = Path(project["root_dir"])

            upload_resp = await client.post(
                f"/api/v1/projects/{project_id}/assets",
                files={
                    "file": (
                        "rife_start.png",
                        make_png_bytes(width=320, height=180, color=(48, 86, 152)),
                        "image/png",
                    )
                },
                data={"kind": "start_frame"},
            )
            assert upload_resp.status_code == 201
            start_asset_id = upload_resp.json()["id"]

            shot_resp = await client.post(
                f"/api/v1/projects/{project_id}/shots",
                json={
                    "title": "RIFE 24fps + MMAudio Shot",
                    "start_frame_asset_id": start_asset_id,
                    "prompt": "Rain-slicked midnight avenue with drifting mist and neon signs",
                    "preset_id": "dolly_push_in",
                    "params": {
                        "engine_backend": "wan22_i2v",
                        "audio_mode": "mmaudio",
                        "audio_prompt": "gentle rainfall on wet stone and distant street ambience",
                        "interpolate_fps": 24,
                        "duration_sec": 3,
                        "fps": 16,
                    },
                },
            )
            assert shot_resp.status_code == 201
            shot_id = shot_resp.json()["id"]

            render_resp = await client.post(
                f"/api/v1/shots/{shot_id}/render",
                json={"seed": 8101, "tier_override": "tier_mid_12g"},
            )
            assert render_resp.status_code == 202
            take_id = render_resp.json()["id"]

            completed = await _poll_take_until_terminal(client, shot_id, take_id)
            assert completed["status"] == "completed"
            assert completed["error_code"] is None
            assert completed["has_audio"] is True
            assert completed["audio_mean_volume_db"] is not None
            assert float(completed["audio_mean_volume_db"]) > -60.0
            assert completed["resolved_params"]["rife_applied"] is True
            assert completed["resolved_params"]["rife_multiplier"] == 2
            assert completed["resolved_params"]["rife_target_fps"] == 24
            assert _SHA256_HEX_RE.fullmatch(
                str(completed["resolved_params"]["rife_workflow_hash"])
            )

            # Verify strict single-GPU VRAM flush chronology across video, MMAudio, and RIFE.
            assert spy_adapter.events == [
                ("submit", "video"),
                ("free_memory", True),
                ("submit", "mmaudio"),
                ("free_memory", True),
                ("free_memory", True),
                ("submit", "rife"),
                ("free_memory", True),
            ]

            rife_progress = [
                msg["payload"]
                for msg in ws_recorder.messages
                if msg["type"] == "job.progress"
                and msg["payload"].get("take_id") == take_id
                and msg["payload"].get("stage") == "interpolating_rife"
            ]
            assert len(rife_progress) >= 2
            assert any(int(ev.get("step", -1)) == 0 for ev in rife_progress)
            assert any(int(ev.get("step", 0)) >= 1 for ev in rife_progress)

            mp4_path = project_root / "takes" / f"{take_id}.mp4"
            sidecar_path = project_root / "takes" / f"{take_id}.json"
            assert await asyncio.to_thread(mp4_path.is_file)
            assert await asyncio.to_thread(sidecar_path.is_file)

            probe = await asyncio.to_thread(ffprobe_inspect, mp4_path)
            video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
            audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
            assert len(video_streams) == 1
            assert video_streams[0]["codec_name"] == "h264"
            assert video_streams[0]["pix_fmt"] == "yuv420p"
            assert len(audio_streams) == 1
            assert audio_streams[0]["codec_name"] == "aac"

            media_probe = await probe_media(mp4_path)
            assert media_probe["fps"] == pytest.approx(24.0, abs=0.05)

            audio_vol = await detect_audio_volume(mp4_path)
            assert audio_vol["has_audio"] is True
            assert audio_vol["audible"] is True
            assert audio_vol["mean_volume_db"] is not None
            assert float(audio_vol["mean_volume_db"]) > -60.0

            av_sync = await probe_av_sync(mp4_path)
            assert av_sync["has_audio"] is True
            assert av_sync["av_sync_delta_ms"] is not None
            assert float(av_sync["av_sync_delta_ms"]) <= 40.0

            sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
            assert sidecar["rife_applied"] is True
            assert sidecar["rife_multiplier"] == 2
            assert sidecar["rife_target_fps"] == 24
            assert _SHA256_HEX_RE.fullmatch(str(sidecar["rife_workflow_hash"]))
            assert sidecar["has_audio"] is True
            assert sidecar["output"]["fps"] == pytest.approx(24.0, abs=0.05)
            assert sidecar["output"]["av_sync_delta_ms"] <= 40.0
        finally:
            await app.state.rigslate.hub.disconnect(ws_recorder)


@pytest.mark.parametrize("lut_id", _EXPECTED_LUT_IDS)
def test_bundled_cube_lut_files_valid_header_and_4913_rgb_triples(lut_id: str) -> None:
    resolved = resolve_lut_path(lut_id)
    assert resolved is not None
    assert resolved.is_file()
    assert resolved.parent == get_luts_dir().resolve()
    assert resolved.name == f"{lut_id}.cube"

    lines = [
        line.strip()
        for line in resolved.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines[0].startswith("TITLE ")
    assert "LUT_3D_SIZE 17" in lines[:6]
    assert "DOMAIN_MIN 0.0 0.0 0.0" in lines[:6]
    assert "DOMAIN_MAX 1.0 1.0 1.0" in lines[:6]

    data_lines = [
        line
        for line in lines
        if not line.startswith(("TITLE", "LUT_3D_SIZE", "DOMAIN_MIN", "DOMAIN_MAX"))
    ]
    assert len(data_lines) == 17**3 == 4913

    for idx, row in enumerate(data_lines):
        parts = row.split()
        assert len(parts) == 3, f"Expected 3 RGB channels at line {idx} of {lut_id}.cube"
        for channel_str in parts:
            val = float(channel_str)
            assert math.isfinite(val) and 0.0 <= val <= 1.0, (
                f"RGB value {val} out of [0, 1] at line {idx} of {lut_id}.cube"
            )

    escaped = escape_ffmpeg_lut_path(resolved)
    assert f"{lut_id}.cube" in escaped
    assert "\\" not in escaped.replace(r"\:", "").replace(r"\[", "").replace(r"\]", "")


def test_lut_catalog_allowlist_and_traversal_rejection() -> None:
    presets = list_lut_presets()
    assert len(presets) == len(LUT_PRESETS) == 6
    assert [p["id"] for p in presets] == ["none", *_EXPECTED_LUT_IDS]
    for item in presets:
        validated = LutPresetOut.model_validate(item)
        assert validated.available is True
        assert validated.name.strip()
        assert validated.description.strip()

    assert resolve_lut_path(None) is None
    assert resolve_lut_path("") is None
    assert resolve_lut_path("none") is None
    assert resolve_lut_path("  KODAK_2383  ") == resolve_lut_path("kodak_2383")

    for bad_id in (
        "../evil",
        "..\\evil",
        "unknown_lut",
        "kodak_2383.cube",
        "assets/luts/kodak_2383.cube",
        "/etc/passwd",
    ):
        with pytest.raises(RequestValidationError):
            resolve_lut_path(bad_id)


@pytest.mark.asyncio
async def test_get_timeline_luts_route_returns_all_available_presets(
    isolated_config: AppConfig,
) -> None:
    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        resp = await client.get("/api/v1/timeline/luts")
        assert resp.status_code == 200
        payload = resp.json()
        assert isinstance(payload, list)
        assert len(payload) == 6
        validated = [LutPresetOut.model_validate(item) for item in payload]
        assert [item.id for item in validated] == ["none", *_EXPECTED_LUT_IDS]
        assert all(item.available for item in validated)


@pytest.mark.asyncio
async def test_export_rough_cut_reel_real_ffmpeg_3d_luts_transform_color(
    tmp_path: Path,
) -> None:
    clip_path = await _make_synthetic_av_clip(
        tmp_path / "colorful_clip.mp4",
        width=320,
        height=180,
        fps=24,
        duration_sec=1.0,
        tone_hz=330.0,
        variant=0,
    )
    clips = [TimelineClipSpec(source_path=clip_path)]

    base_mp4 = tmp_path / "reel_none.mp4"
    noir_mp4 = tmp_path / "reel_cinema_noir.mp4"
    kodak_mp4 = tmp_path / "reel_kodak_2383.mp4"

    base_info = await export_rough_cut_reel(
        clips,
        base_mp4,
        target_width=320,
        target_height=180,
        target_fps=24,
        lut_preset="none",
    )
    noir_info = await export_rough_cut_reel(
        clips,
        noir_mp4,
        target_width=320,
        target_height=180,
        target_fps=24,
        lut_preset="cinema_noir",
    )
    kodak_info = await export_rough_cut_reel(
        clips,
        kodak_mp4,
        target_width=320,
        target_height=180,
        target_fps=24,
        lut_preset="kodak_2383",
    )

    assert base_info["lut_applied"] is False
    assert base_info["lut_preset"] == "none"
    assert noir_info["lut_applied"] is True
    assert noir_info["lut_preset"] == "cinema_noir"
    assert kodak_info["lut_applied"] is True
    assert kodak_info["lut_preset"] == "kodak_2383"

    base_rgb = (await _extract_frame_rgb_array(base_mp4, 0.5)).astype(np.float32)
    noir_rgb = (await _extract_frame_rgb_array(noir_mp4, 0.5)).astype(np.float32)
    kodak_rgb = (await _extract_frame_rgb_array(kodak_mp4, 0.5)).astype(np.float32)

    base_chroma = float(np.mean(np.max(base_rgb, axis=2) - np.min(base_rgb, axis=2)))
    noir_chroma = float(np.mean(np.max(noir_rgb, axis=2) - np.min(noir_rgb, axis=2)))
    assert base_chroma > 110.0
    assert noir_chroma < 15.0
    assert noir_chroma < base_chroma * 0.15

    kodak_delta = float(np.mean(np.abs(kodak_rgb - base_rgb)))
    assert kodak_delta > 4.0
    assert (await verify_video_non_black(noir_mp4))["non_black"] is True
    assert (await verify_video_non_black(kodak_mp4))["non_black"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("transition_type", ["dissolve", "dip_to_black", "whip"])
async def test_export_rough_cut_reel_real_ffmpeg_xfade_transitions(
    tmp_path: Path,
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
    transition_type: str,
) -> None:
    clip_a = await _make_synthetic_av_clip(
        tmp_path / f"{transition_type}_clip_a.mp4",
        width=320,
        height=180,
        fps=24,
        duration_sec=2.0,
        tone_hz=392.0,
        variant=0,
    )
    clip_b = await _make_synthetic_av_clip(
        tmp_path / f"{transition_type}_clip_b.mp4",
        width=320,
        height=180,
        fps=24,
        duration_sec=2.0,
        tone_hz=523.25,
        variant=1,
    )
    sync_a = await probe_av_sync(clip_a)
    sync_b = await probe_av_sync(clip_b)
    dur_a = float(sync_a["video_duration_sec"])
    dur_b = float(sync_b["video_duration_sec"])

    dest_mp4 = tmp_path / f"reel_{transition_type}.mp4"
    result = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=clip_a), TimelineClipSpec(source_path=clip_b)],
        dest_mp4,
        target_width=320,
        target_height=180,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        transition_type=transition_type,
        transition_ms=400,
    )

    assert result["transition_type"] == transition_type
    assert result["transition_ms"] == 400
    assert result["has_audio"] is True

    expected_dur = dur_a + dur_b - 0.4
    av_sync = await probe_av_sync(dest_mp4)
    actual_dur = float(av_sync["video_duration_sec"])
    assert abs(actual_dur - expected_dur) <= 0.12
    assert actual_dur < (dur_a + dur_b - 0.25)
    assert av_sync["has_audio"] is True
    assert av_sync["av_sync_delta_ms"] is not None
    assert float(av_sync["av_sync_delta_ms"]) <= 40.0

    probe = await asyncio.to_thread(ffprobe_inspect, dest_mp4)
    video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
    assert len(video_streams) == 1
    assert video_streams[0]["codec_name"] == "h264"
    assert video_streams[0]["pix_fmt"] == "yuv420p"
    assert len(audio_streams) == 1
    assert audio_streams[0]["codec_name"] == "aac"
    assert int(audio_streams[0]["channels"]) == 2
    assert int(audio_streams[0]["sample_rate"]) == 48000

    audio_vol = await detect_audio_volume(dest_mp4)
    assert audio_vol["has_audio"] is True
    assert audio_vol["audible"] is True
    assert audio_vol["mean_volume_db"] is not None
    assert float(audio_vol["mean_volume_db"]) > -60.0

    if transition_type == "dip_to_black":
        start_luma = float(np.mean(await _extract_frame_rgb_array(dest_mp4, 0.5)))
        dip_lumas = [
            float(np.mean(await _extract_frame_rgb_array(dest_mp4, ts)))
            for ts in (dur_a - 0.24, dur_a - 0.20, dur_a - 0.16)
        ]
        assert start_luma > 80.0
        assert min(dip_lumas) < start_luma * 0.35


@pytest.mark.asyncio
async def test_export_rough_cut_reel_pil_title_credits_slates_and_srt_shift(
    tmp_path: Path,
) -> None:
    slate_png = await asyncio.to_thread(
        render_title_slate_png,
        "RigSlate Cinema",
        "Local Film Finishing",
        640,
        360,
        tmp_path / "unit_title_slate.png",
    )
    assert await asyncio.to_thread(slate_png.is_file)

    def _inspect_slate() -> tuple[tuple[int, int], str, float, float]:
        with Image.open(slate_png) as img:
            arr = np.asarray(img, dtype=np.uint8)
            corner_luma = float(np.mean(arr[0:10, 0:10]))
            max_pixel = float(np.max(arr))
            return img.size, img.mode, corner_luma, max_pixel

    slate_size, slate_mode, corner_luma, max_pixel = await asyncio.to_thread(_inspect_slate)
    assert slate_size == (640, 360)
    assert slate_mode == "RGB"
    assert corner_luma < 20.0
    assert max_pixel > 200.0

    clip_path = await _make_synthetic_av_clip(
        tmp_path / "slate_body_clip.mp4",
        width=640,
        height=360,
        fps=24,
        duration_sec=1.5,
        tone_hz=440.0,
        variant=0,
    )
    base_sync = await probe_av_sync(clip_path)
    clip_dur = float(base_sync["video_duration_sec"])

    raw_srt = (
        "1\n"
        "00:00:00,200 --> 00:00:01,200\n"
        "Opening voiceover narration cue.\n"
    )
    opening_sec = 2.0
    credits_sec = 2.5

    burned_mp4 = tmp_path / "slated_burned.mp4"
    burned_srt = tmp_path / "slated_burned.srt"
    unburned_mp4 = tmp_path / "slated_unburned.mp4"

    burned_info = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=clip_path)],
        burned_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        opening_title="RigSlate Cinema",
        opening_subtitle="Local Film Finishing",
        opening_title_sec=opening_sec,
        end_credits="Directed Locally\nEdited in RigSlate",
        end_credits_sec=credits_sec,
        subtitle_srt_text=raw_srt,
        srt_output_path=burned_srt,
        burn_subtitles=True,
    )
    await export_rough_cut_reel(
        [TimelineClipSpec(source_path=clip_path)],
        unburned_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        opening_title="RigSlate Cinema",
        opening_subtitle="Local Film Finishing",
        opening_title_sec=opening_sec,
        end_credits="Directed Locally\nEdited in RigSlate",
        end_credits_sec=credits_sec,
    )

    assert burned_info["has_opening_title"] is True
    assert burned_info["has_end_credits"] is True
    assert burned_info["subtitles_burned"] is True
    assert burned_info["srt_path"] == str(burned_srt)
    assert await asyncio.to_thread(burned_srt.is_file)

    av_sync = await probe_av_sync(burned_mp4)
    total_dur = float(av_sync["video_duration_sec"])
    expected_total = clip_dur + opening_sec + credits_sec
    assert abs(total_dur - expected_total) <= 0.2
    assert av_sync["has_audio"] is True
    assert av_sync["av_sync_delta_ms"] is not None
    assert float(av_sync["av_sync_delta_ms"]) <= 40.0

    shifted_cues = parse_srt(await asyncio.to_thread(burned_srt.read_text, encoding="utf-8"))
    assert len(shifted_cues) == 1
    assert shifted_cues[0].start_sec == pytest.approx(2.2, abs=0.01)
    assert shifted_cues[0].end_sec == pytest.approx(3.2, abs=0.01)
    assert shifted_cues[0].text == "Opening voiceover narration cue."

    # During the opening title slate (t=0.8s), burned and unburned frames must match closely.
    slate_burned = (await _extract_frame_rgb_array(burned_mp4, 0.8)).astype(np.float32)
    slate_unburned = (await _extract_frame_rgb_array(unburned_mp4, 0.8)).astype(np.float32)
    assert float(np.mean(np.abs(slate_burned[260:, :] - slate_unburned[260:, :]))) < 2.0

    # Inside the shifted cue window (t=2.7s), the bottom-third subtitle pill must be burned in.
    body_burned = (await _extract_frame_rgb_array(burned_mp4, 2.7)).astype(np.float32)
    body_unburned = (await _extract_frame_rgb_array(unburned_mp4, 2.7)).astype(np.float32)
    bottom_diff = np.abs(body_burned[260:, :] - body_unburned[260:, :])
    assert float(np.mean(bottom_diff)) > 5.0
    assert float(np.max(bottom_diff)) > 100.0


def test_resolve_delivery_dimensions_all_presets_and_validation() -> None:
    assert resolve_delivery_dimensions("source", 832, 480) == (832, 480)
    assert resolve_delivery_dimensions(None, 832, 480) == (832, 480)
    assert resolve_delivery_dimensions("16:9", 1280, 720) == (1280, 720)
    assert resolve_delivery_dimensions("2.39:1", 1280, 720) == (1280, 536)
    assert resolve_delivery_dimensions("9:16", 1280, 720) == (720, 1280)
    assert resolve_delivery_dimensions("16:9", 1920, 1080) == (1920, 1080)
    assert resolve_delivery_dimensions("2.39:1", 1920, 1080) == (1920, 804)
    assert resolve_delivery_dimensions("9:16", 1920, 1080) == (1080, 1920)

    with pytest.raises(RigSlateError):
        resolve_delivery_dimensions("4:3", 1280, 720)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("delivery_aspect", "framing_mode", "expected_w", "expected_h"),
    [
        ("2.39:1", "cover", 1280, 536),
        ("2.39:1", "contain", 1280, 536),
        ("9:16", "cover", 720, 1280),
        ("9:16", "contain", 720, 1280),
        ("16:9", "cover", 1280, 720),
        ("16:9", "contain", 1280, 720),
    ],
)
async def test_export_rough_cut_reel_delivery_aspects_cover_and_contain(
    tmp_path: Path,
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
    delivery_aspect: str,
    framing_mode: str,
    expected_w: int,
    expected_h: int,
) -> None:
    clip_path = await _make_synthetic_av_clip(
        tmp_path / f"aspect_{delivery_aspect.replace(':', '_')}_{framing_mode}.mp4",
        width=640,
        height=360,
        fps=24,
        duration_sec=0.8,
        tone_hz=440.0,
        solid_rgb=(210, 110, 64),
    )
    dest_mp4 = tmp_path / f"out_{delivery_aspect.replace(':', '_')}_{framing_mode}.mp4"
    result = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=clip_path)],
        dest_mp4,
        target_width=1280,
        target_height=720,
        target_fps=24,
        delivery_aspect=delivery_aspect,
        framing_mode=framing_mode,
    )

    assert result["width"] == expected_w
    assert result["height"] == expected_h
    assert result["delivery_aspect"] == delivery_aspect
    assert result["framing_mode"] == framing_mode

    probe = await asyncio.to_thread(ffprobe_inspect, dest_mp4)
    video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    assert len(video_streams) == 1
    assert int(video_streams[0]["width"]) == expected_w
    assert int(video_streams[0]["height"]) == expected_h

    frame = (await _extract_frame_rgb_array(dest_mp4, 0.4)).astype(np.float32)
    assert frame.shape == (expected_h, expected_w, 3)
    center_luma = float(np.mean(frame[expected_h // 2 - 20 : expected_h // 2 + 20, :]))
    assert center_luma > 60.0

    if delivery_aspect == "9:16":
        top_band_luma = float(np.mean(frame[0:40, :]))
        bottom_band_luma = float(np.mean(frame[-40:, :]))
        if framing_mode == "contain":
            assert top_band_luma < 5.0
            assert bottom_band_luma < 5.0
        else:
            assert top_band_luma > 60.0
            assert bottom_band_luma > 60.0
    elif delivery_aspect == "2.39:1":
        left_band_luma = float(np.mean(frame[:, 0:40]))
        right_band_luma = float(np.mean(frame[:, -40:]))
        if framing_mode == "contain":
            assert left_band_luma < 5.0
            assert right_band_luma < 5.0
        else:
            assert left_band_luma > 60.0
            assert right_band_luma > 60.0


@pytest.mark.asyncio
async def test_timeline_export_route_full_cinema_finishing_pipeline_e2e(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    adapter = _CinemaSpyMockAdapter(
        work_dir=isolated_config.home_dir / "cinema_route_engine",
        step_delay_sec=0.005,
    )
    app = create_app(config=isolated_config, adapter=adapter)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post(
            "/api/v1/projects",
            json={"name": "Cinema Finishing E2E Project"},
        )
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        upload_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "cinema_start.png",
                    make_png_bytes(width=320, height=180, color=(40, 112, 178)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert upload_resp.status_code == 201
        start_asset_id = upload_resp.json()["id"]

        clips_payload: list[dict[str, Any]] = []
        for idx, title in enumerate(("Shot One Establishing", "Shot Two Detail"), start=1):
            shot_resp = await client.post(
                f"/api/v1/projects/{project_id}/shots",
                json={
                    "title": title,
                    "start_frame_asset_id": start_asset_id,
                    "prompt": f"Dramatic evening skyline scene beat {idx}",
                    "preset_id": "dolly_push_in",
                    "params": {
                        "engine_backend": "ltx_i2v",
                        "audio_mode": "ltx_native",
                        "duration_sec": 3,
                        "fps": 16,
                    },
                },
            )
            assert shot_resp.status_code == 201
            shot_id = shot_resp.json()["id"]

            render_resp = await client.post(
                f"/api/v1/shots/{shot_id}/render",
                json={"seed": 9100 + idx, "tier_override": "tier_pro_24g"},
            )
            assert render_resp.status_code == 202
            take_id = render_resp.json()["id"]
            completed = await _poll_take_until_terminal(client, shot_id, take_id)
            assert completed["status"] == "completed"
            clips_payload.append({"shot_id": shot_id, "take_id": take_id, "trim_in_ms": 0})

        export_resp = await client.post(
            f"/api/v1/projects/{project_id}/timeline/export",
            json={
                "clips": clips_payload,
                "title": "RigSlate Vertical Master",
                "fps": 24,
                "include_audio_track": True,
                "preserve_clip_audio": True,
                "lut_preset": "kodak_2383",
                "transition_type": "dissolve",
                "transition_ms": 400,
                "opening_title": "RigSlate Cinema",
                "opening_subtitle": "Local Film Suite",
                "opening_title_sec": 2.0,
                "end_credits": "Directed Locally",
                "end_credits_sec": 2.0,
                "delivery_aspect": "9:16",
                "framing_mode": "cover",
            },
        )
        assert export_resp.status_code == 201
        export_out = TimelineExportOut.model_validate(export_resp.json())

        assert export_out.clip_count == 2
        assert export_out.width == 720
        assert export_out.height == 1280
        assert export_out.fps == pytest.approx(24.0, abs=0.05)
        assert export_out.has_audio is True
        assert export_out.lut_preset == "kodak_2383"
        assert export_out.transition_type == "dissolve"
        assert export_out.transition_ms == 400
        assert export_out.has_opening_title is True
        assert export_out.has_end_credits is True
        assert export_out.delivery_aspect == "9:16"
        assert export_out.framing_mode == "cover"
        assert export_out.av_sync_delta_ms is not None
        assert export_out.av_sync_delta_ms <= 40.0

        export_mp4 = project_root / export_out.asset.rel_path
        sidecar_path = export_mp4.with_suffix(".json")
        assert await asyncio.to_thread(export_mp4.is_file)
        assert await asyncio.to_thread(sidecar_path.is_file)

        probe = await asyncio.to_thread(ffprobe_inspect, export_mp4)
        video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
        audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
        assert len(video_streams) == 1
        assert int(video_streams[0]["width"]) == 720
        assert int(video_streams[0]["height"]) == 1280
        assert video_streams[0]["codec_name"] == "h264"
        assert video_streams[0]["pix_fmt"] == "yuv420p"
        assert len(audio_streams) == 1
        assert audio_streams[0]["codec_name"] == "aac"

        luma = await verify_video_non_black(export_mp4)
        assert luma["non_black"] is True

        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["width"] == 720
        assert sidecar["height"] == 1280
        assert sidecar["lut_preset"] == "kodak_2383"
        assert sidecar["lut_applied"] is True
        assert sidecar["transition_type"] == "dissolve"
        assert sidecar["transition_ms"] == 400
        assert sidecar["opening_title"] == "RigSlate Cinema"
        assert sidecar["opening_subtitle"] == "Local Film Suite"
        assert sidecar["opening_title_sec"] == 2.0
        assert sidecar["end_credits"] == "Directed Locally"
        assert sidecar["end_credits_sec"] == 2.0
        assert sidecar["has_opening_title"] is True
        assert sidecar["has_end_credits"] is True
        assert sidecar["delivery_aspect"] == "9:16"
        assert sidecar["framing_mode"] == "cover"

        dl_resp = await client.get(export_out.download_url)
        assert dl_resp.status_code == 200
        assert len(dl_resp.content) == export_out.asset.file_size_bytes
