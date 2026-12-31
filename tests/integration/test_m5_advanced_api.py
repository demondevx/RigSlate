"""End-to-end FastAPI integration tests for M5 backends, post-render enhancements, and presets."""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from rigslate_server.api.presets import load_presets_registry
from rigslate_server.compiler.workflow_compiler import (
    LTX_SIGNATURE_PREFIX,
    UNI3C_SIGNATURE_PREFIX,
)
from rigslate_server.config import AppConfig
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.main import create_app
from rigslate_server.media.ffmpeg import find_ffmpeg, verify_video_non_black

TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})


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
                if take["status"] in TERMINAL_TAKE_STATUSES:
                    return take
                break
        await asyncio.sleep(0.03)
    raise AssertionError(
        f"Take {take_id} did not reach a terminal state within {timeout_sec}s; last={last_take}"
    )


def _parse_ffprobe_rate(raw_rate: str) -> float:
    if "/" in raw_rate:
        num_str, _, den_str = raw_rate.partition("/")
        return float(num_str) / float(den_str)
    return float(raw_rate)


def _parse_top_level_mp4_boxes(mp4_path: Path) -> list[tuple[str, int]]:
    data = mp4_path.read_bytes()
    total_len = len(data)
    offset = 0
    boxes: list[tuple[str, int]] = []
    while offset + 8 <= total_len:
        size, raw_type = struct.unpack(">I4s", data[offset : offset + 8])
        box_type = raw_type.decode("ascii", errors="replace")
        boxes.append((box_type, offset))
        if size == 0:
            break
        if size == 1:
            if offset + 16 > total_len:
                break
            (size,) = struct.unpack(">Q", data[offset + 8 : offset + 16])
        if size < 8:
            break
        offset += size
    return boxes


async def _generate_synthetic_mp4_file(
    dest_mp4: Path,
    *,
    source_filter: str = "testsrc2=size=320x180:rate=16",
    duration_sec: float = 1.0,
) -> Path:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH for media integration tests"
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        source_filter,
        "-t",
        f"{duration_sec:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest_mp4),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    assert proc.returncode == 0, f"ffmpeg clip generation failed: {stderr.decode(errors='replace')}"
    assert await asyncio.to_thread(dest_mp4.is_file)
    return dest_mp4


def _make_custom_preset_payload(
    *,
    preset_id: str,
    name: str = "Custom Spiral Push",
    filename: str = "spiral_push_v1.safetensors",
    download_url: str | None = None,
    sha256: str | None = None,
    min_strength: float = 0.3,
    default_strength: float = 0.85,
    max_strength: float = 1.3,
) -> dict[str, Any]:
    lora: dict[str, Any] = {
        "filename": filename,
        "default_strength": default_strength,
        "min_strength": min_strength,
        "max_strength": max_strength,
    }
    if download_url is not None:
        lora["download_url"] = download_url
    if sha256 is not None:
        lora["sha256"] = sha256
    return {
        "schema_version": "1.0",
        "id": preset_id,
        "name": name,
        "author": "Camera Ops Lab",
        "license": "MIT",
        "category": "orbit_arc",
        "description": "Custom community camera LoRA move.",
        "engine_compat": ["wan22_i2v", "uni3c_3dcam"],
        "control_mode": "camera_lora",
        "lora": lora,
        "prompt_directives": {
            "prefix": "controlled spiral forward camera push",
            "suffix": "steady horizon, crisp foreground parallax",
        },
        "defaults": {
            "speed_curve": "ease_in_out",
            "lens_mm": 35,
            "duration_sec": 3,
        },
        "trajectory_template": {"type": "spiral_push", "turns": 0.25},
    }


async def test_ltx_fast_audio_upscale_2x_and_48fps_interpolation_e2e(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post(
            "/api/v1/projects",
            json={"name": "LTX Fast Audio Postpass", "default_aspect_ratio": "16:9"},
        )
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        upload_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "ltx_opening.png",
                    make_png_bytes(width=416, height=240, color=(48, 122, 186)),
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
                "title": "LTX Fast Audio Hero",
                "start_frame_asset_id": start_asset_id,
                "prompt": "Raindrops hitting illuminated diner neon sign",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "ltx_i2v",
                    "enable_audio": True,
                    "upscale_2x": True,
                    "interpolate_fps": 48,
                    "duration_sec": 3,
                    "fps": 16,
                    "aspect_ratio": "16:9",
                },
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 5101, "tier_override": "tier_mid_12g"},
        )
        assert render_resp.status_code == 202
        take_id = render_resp.json()["id"]

        completed = await _poll_take_until_terminal(client, shot_id, take_id)
        assert completed["status"] == "completed"
        assert completed["error_code"] is None
        assert completed["asset_id"] is not None

        resolved = completed["resolved_params"]
        assert resolved["engine_backend"] == "ltx_i2v"
        assert resolved["enable_audio"] is True
        assert resolved["upscale_2x"] is True
        assert resolved["interpolate_fps"] == 48
        assert resolved["width"] == 832
        assert resolved["height"] == 448
        assert resolved["two_stage_hd"] is True
        assert resolved["stage1_width"] == 416
        assert resolved["stage1_height"] == 224
        assert resolved["output_width"] == 1664
        assert resolved["output_height"] == 896
        assert resolved["output_fps"] == 48
        assert resolved["rife_multiplier"] == 3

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
        assert int(video_streams[0]["width"]) == 1664
        assert int(video_streams[0]["height"]) == 896
        assert abs(_parse_ffprobe_rate(str(video_streams[0]["avg_frame_rate"])) - 48.0) < 0.1

        assert len(audio_streams) == 1
        assert audio_streams[0]["codec_name"] == "aac"
        assert int(audio_streams[0]["channels"]) == 2

        luma = await verify_video_non_black(mp4_path)
        assert luma["non_black"] is True

        boxes = await asyncio.to_thread(_parse_top_level_mp4_boxes, mp4_path)
        offsets = {box_type: offset for box_type, offset in boxes}
        assert "moov" in offsets and "mdat" in offsets
        assert offsets["moov"] < offsets["mdat"]

        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["take_id"] == take_id
        assert sidecar["engine_backend"] == "ltx_i2v"
        assert sidecar["enable_audio"] is True
        assert sidecar["upscale_2x"] is True
        assert sidecar["interpolate_fps"] == 48
        assert sidecar["output"]["width"] == 1664
        assert sidecar["output"]["height"] == 896
        assert abs(float(sidecar["output"]["fps"]) - 48.0) < 0.1

        range_resp = await client.get(
            f"/media/{project_id}/{completed['asset_id']}",
            headers={"Range": "bytes=0-1023"},
        )
        assert range_resp.status_code == 206
        assert len(range_resp.content) == 1024


async def test_uni3c_3d_camera_path_and_automatic_vram_eviction_e2e(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        adapter = app.state.rigslate.adapter
        assert isinstance(adapter, MockEngineAdapter)

        proj_resp = await client.post("/api/v1/projects", json={"name": "Uni3C 3D Camera Path"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        upload_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "uni3c_frame.png",
                    make_png_bytes(width=320, height=180, color=(156, 92, 64)),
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
                "title": "Backend Switch Shot",
                "start_frame_asset_id": start_asset_id,
                "prompt": "Sunlit marble atrium with sweeping camera crane arc",
                "preset_id": "crane_up_reveal",
                "params": {
                    "engine_backend": "ltx_i2v",
                    "duration_sec": 3,
                    "fps": 16,
                    "aspect_ratio": "16:9",
                },
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        ltx_render = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 5201, "tier_override": "tier_mid_12g"},
        )
        assert ltx_render.status_code == 202
        ltx_done = await _poll_take_until_terminal(client, shot_id, ltx_render.json()["id"])
        assert ltx_done["status"] == "completed"

        stats_after_ltx = app.state.rigslate.worker.get_vram_guard_stats()
        assert str(stats_after_ltx["last_model_signature"]).startswith(LTX_SIGNATURE_PREFIX)
        free_before = adapter.free_memory_calls
        evictions_before = int(stats_after_ltx["eviction_count"])

        custom_keyframes = [
            {
                "t": 0.0,
                "position": [0.0, 0.2, 3.2],
                "rotation_deg": [0.0, -15.0, 0.0],
                "fov_deg": 42.0,
            },
            {
                "t": 0.5,
                "position": [1.4, 0.8, 2.4],
                "rotation_deg": [-8.0, 10.0, 2.0],
                "fov_deg": 38.0,
            },
            {
                "t": 1.0,
                "position": [0.2, 1.5, 1.6],
                "rotation_deg": [-16.0, 25.0, 0.0],
                "fov_deg": 34.0,
            },
        ]
        patch_resp = await client.patch(
            f"/api/v1/shots/{shot_id}",
            json={
                "params": {
                    "engine_backend": "uni3c_3dcam",
                    "duration_sec": 3,
                    "fps": 16,
                    "aspect_ratio": "16:9",
                    "camera_trajectory": custom_keyframes,
                }
            },
        )
        assert patch_resp.status_code == 200
        patched_shot = patch_resp.json()
        assert patched_shot["params"]["engine_backend"] == "uni3c_3dcam"
        assert len(patched_shot["params"]["camera_trajectory"]) == 3

        uni3c_render = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 5202, "tier_override": "tier_mid_12g"},
        )
        assert uni3c_render.status_code == 202
        uni3c_take_id = uni3c_render.json()["id"]

        uni3c_done = await _poll_take_until_terminal(client, shot_id, uni3c_take_id)
        assert uni3c_done["status"] == "completed"
        assert uni3c_done["error_code"] is None
        assert uni3c_done["resolved_params"]["engine_backend"] == "uni3c_3dcam"
        assert uni3c_done["resolved_params"]["trajectory_frames"] == 49

        # Switching from ltx_i2v to uni3c_3dcam must trigger automatic /free VRAM eviction.
        assert adapter.free_memory_calls == free_before + 1
        stats_after_uni3c = app.state.rigslate.worker.get_vram_guard_stats()
        assert int(stats_after_uni3c["eviction_count"]) == evictions_before + 1
        assert str(stats_after_uni3c["last_model_signature"]).startswith(UNI3C_SIGNATURE_PREFIX)

        mp4_path = project_root / "takes" / f"{uni3c_take_id}.mp4"
        sidecar_path = project_root / "takes" / f"{uni3c_take_id}.json"
        assert await asyncio.to_thread(mp4_path.is_file)
        assert await asyncio.to_thread(sidecar_path.is_file)

        probe = await asyncio.to_thread(ffprobe_inspect, mp4_path)
        video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
        assert len(video_streams) == 1
        assert video_streams[0]["codec_name"] == "h264"
        assert video_streams[0]["pix_fmt"] == "yuv420p"
        assert int(video_streams[0]["width"]) == 832
        assert int(video_streams[0]["height"]) == 480

        luma = await verify_video_non_black(mp4_path)
        assert luma["non_black"] is True

        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["engine_backend"] == "uni3c_3dcam"
        assert sidecar["trajectory_frames"] == 49
        traj_node = sidecar["workflow_graph"]["6"]
        assert traj_node["class_type"] == "Uni3CCameraTrajectory"
        parsed_traj = json.loads(traj_node["inputs"]["trajectory_json"])
        assert len(parsed_traj) == 49
        assert abs(parsed_traj[0]["extrinsic_4x4"][2][3] - 3.2) < 1e-4
        assert abs(parsed_traj[-1]["extrinsic_4x4"][1][3] - 1.5) < 1e-4


async def test_recammaster_source_video_validation_ownership_and_recamera_e2e(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
    tmp_path: Path,
) -> None:
    clip_a_path = await _generate_synthetic_mp4_file(
        tmp_path / "project_a_source.mp4",
        source_filter="testsrc2=size=320x180:rate=16",
        duration_sec=1.0,
    )
    clip_b_path = await _generate_synthetic_mp4_file(
        tmp_path / "project_b_foreign.mp4",
        source_filter="smptebars=size=320x180:rate=16",
        duration_sec=1.0,
    )
    clip_a_bytes = await asyncio.to_thread(clip_a_path.read_bytes)
    clip_b_bytes = await asyncio.to_thread(clip_b_path.read_bytes)

    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_a_resp = await client.post("/api/v1/projects", json={"name": "ReCamMaster Studio A"})
        proj_b_resp = await client.post("/api/v1/projects", json={"name": "ReCamMaster Studio B"})
        assert proj_a_resp.status_code == 201
        assert proj_b_resp.status_code == 201
        project_a = proj_a_resp.json()
        project_a_id = project_a["id"]
        project_a_root = Path(project_a["root_dir"])
        project_b_id = proj_b_resp.json()["id"]

        wrong_kind_upload = await client.post(
            f"/api/v1/projects/{project_a_id}/assets",
            files={
                "file": (
                    "still_frame.png",
                    make_png_bytes(width=320, height=180),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert wrong_kind_upload.status_code == 201
        wrong_kind_asset_id = wrong_kind_upload.json()["id"]

        foreign_video_upload = await client.post(
            f"/api/v1/projects/{project_b_id}/assets",
            files={"file": ("foreign_clip.mp4", clip_b_bytes, "video/mp4")},
            data={"kind": "source_video"},
        )
        assert foreign_video_upload.status_code == 201
        foreign_video_id = foreign_video_upload.json()["id"]

        shot_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/shots",
            json={
                "title": "Re-Camera Plate Shot",
                "start_frame_asset_id": None,
                "prompt": "Re-shoot source action with low sweeping arc",
                "preset_id": "low_arc_reveal",
                "params": {
                    "engine_backend": "recammaster_v2v",
                    "duration_sec": 3,
                    "fps": 16,
                    "aspect_ratio": "16:9",
                },
            },
        )
        assert shot_resp.status_code == 201
        shot = shot_resp.json()
        shot_id = shot["id"]
        assert shot["start_frame_asset_id"] is None

        missing_src_render = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 5300},
        )
        assert missing_src_render.status_code == 400
        assert missing_src_render.json()["error_code"] == "VALIDATION_ERROR"

        wrong_kind_patch = await client.patch(
            f"/api/v1/shots/{shot_id}",
            json={
                "params": {
                    "engine_backend": "recammaster_v2v",
                    "source_video_asset_id": wrong_kind_asset_id,
                }
            },
        )
        assert wrong_kind_patch.status_code == 400
        assert wrong_kind_patch.json()["error_code"] == "VALIDATION_ERROR"

        wrong_kind_render = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={
                "seed": 5300,
                "params_override": {
                    "engine_backend": "recammaster_v2v",
                    "source_video_asset_id": wrong_kind_asset_id,
                },
            },
        )
        assert wrong_kind_render.status_code == 400
        assert wrong_kind_render.json()["error_code"] == "VALIDATION_ERROR"

        foreign_patch = await client.patch(
            f"/api/v1/shots/{shot_id}",
            json={
                "params": {
                    "engine_backend": "recammaster_v2v",
                    "source_video_asset_id": foreign_video_id,
                }
            },
        )
        assert foreign_patch.status_code == 403
        assert foreign_patch.json()["error_code"] == "OWNERSHIP_MISMATCH"

        foreign_render = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={
                "seed": 5300,
                "params_override": {
                    "engine_backend": "recammaster_v2v",
                    "source_video_asset_id": foreign_video_id,
                },
            },
        )
        assert foreign_render.status_code == 403
        assert foreign_render.json()["error_code"] == "OWNERSHIP_MISMATCH"

        src_upload = await client.post(
            f"/api/v1/projects/{project_a_id}/assets",
            files={"file": ("source_plate.mp4", clip_a_bytes, "video/mp4")},
            data={"kind": "source_video"},
        )
        assert src_upload.status_code == 201
        src_asset = src_upload.json()
        src_video_id = src_asset["id"]
        assert src_asset["kind"] == "source_video"
        assert src_asset["rel_path"].startswith("inputs/videos/")
        assert src_asset["width"] == 320
        assert src_asset["height"] == 180
        assert src_asset["duration_ms"] is not None and src_asset["duration_ms"] > 0

        recam_keyframes = [
            {
                "t": 0.0,
                "position": [-1.0, -0.3, 2.8],
                "rotation_deg": [4.0, -22.0, 0.0],
                "fov_deg": 45.0,
            },
            {
                "t": 0.5,
                "position": [0.0, 0.1, 2.4],
                "rotation_deg": [0.0, 0.0, 0.0],
                "fov_deg": 40.0,
            },
            {
                "t": 1.0,
                "position": [1.0, 0.5, 2.0],
                "rotation_deg": [-6.0, 22.0, 0.0],
                "fov_deg": 35.0,
            },
        ]
        patch_valid = await client.patch(
            f"/api/v1/shots/{shot_id}",
            json={
                "params": {
                    "engine_backend": "recammaster_v2v",
                    "duration_sec": 3,
                    "fps": 16,
                    "aspect_ratio": "16:9",
                    "source_video_asset_id": src_video_id,
                    "camera_trajectory": recam_keyframes,
                }
            },
        )
        assert patch_valid.status_code == 200
        assert patch_valid.json()["start_frame_asset_id"] is None
        assert patch_valid.json()["params"]["source_video_asset_id"] == src_video_id

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 5301, "tier_override": "tier_mid_12g"},
        )
        assert render_resp.status_code == 202
        take_id = render_resp.json()["id"]

        completed = await _poll_take_until_terminal(client, shot_id, take_id)
        assert completed["status"] == "completed"
        assert completed["error_code"] is None
        assert completed["resolved_params"]["engine_backend"] == "recammaster_v2v"
        assert completed["resolved_params"]["source_video_asset_id"] == src_video_id
        assert completed["resolved_params"]["trajectory_frames"] == 49

        mp4_path = project_a_root / "takes" / f"{take_id}.mp4"
        sidecar_path = project_a_root / "takes" / f"{take_id}.json"
        assert await asyncio.to_thread(mp4_path.is_file)
        assert await asyncio.to_thread(sidecar_path.is_file)

        probe = await asyncio.to_thread(ffprobe_inspect, mp4_path)
        video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
        assert len(video_streams) == 1
        assert video_streams[0]["codec_name"] == "h264"
        assert video_streams[0]["pix_fmt"] == "yuv420p"
        assert int(video_streams[0]["width"]) == 832
        assert int(video_streams[0]["height"]) == 480

        luma = await verify_video_non_black(mp4_path)
        assert luma["non_black"] is True

        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["engine_backend"] == "recammaster_v2v"
        assert sidecar["source_video_asset_id"] == src_video_id
        assert sidecar["trajectory_frames"] == 49
        assert sidecar["workflow_graph"]["4"]["class_type"] == "VHS_LoadVideo"
        assert sidecar["workflow_graph"]["6"]["class_type"] == "ReCamMasterTrajectory"


async def test_custom_rigpreset_importer_persistence_validation_and_delete_e2e(
    isolated_config: AppConfig,
) -> None:
    remote_url = (
        "https://huggingface.co/rigslate-community/cam-loras/resolve/main/spiral_push.safetensors"
    )
    remote_sha = "a" * 64
    custom_presets_dir = isolated_config.home_dir / "custom_presets"
    loras_dir = isolated_config.models_dir / "loras"

    local_lora_bytes = b"RIGSLATE_SAFETENSORS_HEADER_STUB_V1" + bytes(range(256))
    local_lora_sha = hashlib.sha256(local_lora_bytes).hexdigest()

    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        remote_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="custom_spiral_push",
                name="Custom Spiral Push",
                filename="spiral_push.safetensors",
                download_url=remote_url,
                sha256=remote_sha.upper(),
            ),
        )
        assert remote_resp.status_code == 201
        remote_preset = remote_resp.json()
        assert remote_preset["id"] == "custom_spiral_push"
        assert remote_preset["is_custom"] is True
        assert remote_preset["lora"]["download_url"] == remote_url
        assert remote_preset["lora"]["sha256"] == remote_sha

        remote_file = custom_presets_dir / "custom_spiral_push.rigpreset.json"
        assert await asyncio.to_thread(remote_file.is_file)

        listed_resp = await client.get("/api/v1/presets")
        assert listed_resp.status_code == 200
        listed_by_id = {item["id"]: item for item in listed_resp.json()}
        assert "custom_spiral_push" in listed_by_id
        assert listed_by_id["custom_spiral_push"]["is_custom"] is True

        await asyncio.to_thread(loras_dir.mkdir, parents=True, exist_ok=True)
        local_lora_path = loras_dir / "custom_move.safetensors"
        await asyncio.to_thread(local_lora_path.write_bytes, local_lora_bytes)

        local_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="local_custom_move",
                name="Local Custom Move",
                filename="custom_move.safetensors",
                download_url=None,
                sha256=None,
            ),
        )
        assert local_resp.status_code == 201
        local_preset = local_resp.json()
        assert local_preset["id"] == "local_custom_move"
        assert local_preset["is_custom"] is True
        assert local_preset["lora"]["sha256"] == local_lora_sha
        assert local_preset["lora"]["download_url"] is None
        assert local_preset["readiness"] == "ready"
        local_file = custom_presets_dir / "local_custom_move.rigpreset.json"
        assert await asyncio.to_thread(local_file.is_file)

        loaded_registry = await asyncio.to_thread(
            load_presets_registry,
            isolated_config.registry_dir,
            custom_presets_dir=custom_presets_dir,
        )
        assert "custom_spiral_push" in loaded_registry
        assert "local_custom_move" in loaded_registry
        assert loaded_registry["local_custom_move"]["lora"]["sha256"] == local_lora_sha

        mismatch_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="local_sha_mismatch",
                filename="custom_move.safetensors",
                download_url=None,
                sha256="b" * 64,
            ),
        )
        assert mismatch_resp.status_code == 422
        assert mismatch_resp.json()["error_code"] == "CHECKSUM_MISMATCH"

        missing_local_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="local_file_missing",
                filename="missing_move.safetensors",
                download_url=None,
                sha256=None,
            ),
        )
        assert missing_local_resp.status_code == 404
        assert missing_local_resp.json()["error_code"] == "NOT_FOUND"

        bad_id_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="Bad-ID!",
                filename="custom_move.safetensors",
            ),
        )
        assert bad_id_resp.status_code == 400
        assert bad_id_resp.json()["error_code"] == "INVALID_PRESET"

        builtin_collision_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="dolly_push_in",
                filename="custom_move.safetensors",
            ),
        )
        assert builtin_collision_resp.status_code == 409
        assert builtin_collision_resp.json()["error_code"] == "CONFLICT"

        duplicate_custom_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="custom_spiral_push",
                filename="custom_move.safetensors",
            ),
        )
        assert duplicate_custom_resp.status_code == 409
        assert duplicate_custom_resp.json()["error_code"] == "CONFLICT"

        pickle_ckpt_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="reject_ckpt_weight",
                filename="evil.ckpt",
                download_url="https://huggingface.co/org/repo/resolve/main/evil.ckpt",
                sha256=remote_sha,
            ),
        )
        assert pickle_ckpt_resp.status_code == 422
        assert pickle_ckpt_resp.json()["error_code"] == "UNSAFE_WEIGHT_FORMAT"

        gguf_lora_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="reject_gguf_weight",
                filename="model.gguf",
                download_url="https://huggingface.co/org/repo/resolve/main/model.gguf",
                sha256=remote_sha,
            ),
        )
        assert gguf_lora_resp.status_code == 400
        assert gguf_lora_resp.json()["error_code"] == "INVALID_PRESET"

        traversal_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="reject_path_traversal",
                filename="../evil.safetensors",
                download_url=remote_url,
                sha256=remote_sha,
            ),
        )
        assert traversal_resp.status_code == 400
        assert traversal_resp.json()["error_code"] == "INVALID_PATH"

        missing_sha_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="reject_missing_sha",
                filename="spiral_push.safetensors",
                download_url=remote_url,
                sha256=None,
            ),
        )
        assert missing_sha_resp.status_code == 400
        assert missing_sha_resp.json()["error_code"] == "INVALID_PRESET"

        for bad_url in (
            "http://127.0.0.1/x.safetensors",
            "https://127.0.0.1/x.safetensors",
            "https://evil.example/x.safetensors",
        ):
            ssrf_resp = await client.post(
                "/api/v1/presets/import",
                json=_make_custom_preset_payload(
                    preset_id="reject_ssrf_url",
                    filename="x.safetensors",
                    download_url=bad_url,
                    sha256=remote_sha,
                ),
            )
            assert ssrf_resp.status_code == 400
            assert ssrf_resp.json()["error_code"] == "INVALID_PATH"

        inverted_strengths_resp = await client.post(
            "/api/v1/presets/import",
            json=_make_custom_preset_payload(
                preset_id="reject_inverted_strengths",
                filename="custom_move.safetensors",
                min_strength=1.2,
                default_strength=0.8,
                max_strength=0.5,
            ),
        )
        assert inverted_strengths_resp.status_code == 400
        assert inverted_strengths_resp.json()["error_code"] == "VALIDATION_ERROR"

    # Restart the FastAPI application on the same config to confirm disk persistence.
    restarted_app = create_app(config=isolated_config)
    async with (
        restarted_app.router.lifespan_context(restarted_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=restarted_app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        after_restart = await client.get("/api/v1/presets")
        assert after_restart.status_code == 200
        restarted_by_id = {item["id"]: item for item in after_restart.json()}
        assert "custom_spiral_push" in restarted_by_id
        assert restarted_by_id["custom_spiral_push"]["is_custom"] is True
        assert restarted_by_id["custom_spiral_push"]["lora"]["sha256"] == remote_sha
        assert restarted_by_id["custom_spiral_push"]["lora"]["download_url"] == remote_url

        assert "local_custom_move" in restarted_by_id
        assert restarted_by_id["local_custom_move"]["is_custom"] is True
        assert restarted_by_id["local_custom_move"]["lora"]["sha256"] == local_lora_sha
        assert restarted_by_id["local_custom_move"]["readiness"] == "ready"

        delete_builtin = await client.delete("/api/v1/presets/dolly_push_in")
        assert delete_builtin.status_code == 400
        assert delete_builtin.json()["error_code"] == "VALIDATION_ERROR"
        still_builtin = await client.get("/api/v1/presets/dolly_push_in")
        assert still_builtin.status_code == 200

        delete_custom = await client.delete("/api/v1/presets/custom_spiral_push")
        assert delete_custom.status_code == 204
        assert not await asyncio.to_thread(
            (custom_presets_dir / "custom_spiral_push.rigpreset.json").exists
        )

        gone_resp = await client.get("/api/v1/presets/custom_spiral_push")
        assert gone_resp.status_code == 404

        remaining_ids = {item["id"] for item in (await client.get("/api/v1/presets")).json()}
        assert "custom_spiral_push" not in remaining_ids
        assert "local_custom_move" in remaining_ids

        delete_missing = await client.delete("/api/v1/presets/nonexistent_custom_preset")
        assert delete_missing.status_code == 404
        assert delete_missing.json()["error_code"] == "NOT_FOUND"
