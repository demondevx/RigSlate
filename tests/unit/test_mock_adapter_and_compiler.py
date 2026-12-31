"""Unit tests for MockEngineAdapter streaming/synthesis and basic graph compilation."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.errors import EngineUnavailableError
from rigslate_server.media.ffmpeg import clamp_wan_frame_count, snap_to_stride
from rigslate_server.queue.worker import compile_basic_graph, compute_fallback_suggestion

SAMPLE_PRESET: dict[str, Any] = {
    "id": "orbit_cw_180",
    "name": "Half Orbit Clockwise",
    "category": "orbit_arc",
    "lora": {
        "model_id": "wan_cam_orbit_cw_v1",
        "filename": "wan_cam_orbit_cw.safetensors",
        "default_strength": 0.90,
        "min_strength": 0.35,
        "max_strength": 1.35,
    },
    "prompt_directives": {
        "prefix": "curved cinema orbit arc gliding clockwise around the central subject",
        "suffix": "consistent parallax, stable horizon",
    },
    "defaults": {
        "speed_curve": "ease_in_out",
        "lens_mm": 35,
        "duration_sec": 5,
    },
}


def _decode_and_validate_jpeg(b64_data: str) -> tuple[str | None, tuple[int, int]]:
    raw = base64.b64decode(b64_data)
    with Image.open(io.BytesIO(raw)) as img:
        img.load()
        return img.format, img.size


@pytest.mark.asyncio
async def test_mock_adapter_streams_loading_progress_previews_and_real_h264_mp4(
    tmp_path: Path,
    sample_start_frame_png: Path,
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    adapter = MockEngineAdapter(
        work_dir=tmp_path / "mock_engine",
        step_delay_sec=0.005,
        total_steps=10,
    )
    health = await adapter.health()
    assert health.engine_id == "mock"
    assert health.connected is True
    assert health.vram_total_mb > 0

    uploaded_name = await adapter.upload_image(sample_start_frame_png)
    assert uploaded_name == sample_start_frame_png.name
    assert uploaded_name in adapter.uploaded_images

    graph = {
        "_meta": {
            "width": 480,
            "height": 320,
            "fps": 16,
            "frame_count": 17,
            "preset_id": "dolly_push_in",
            "seed": 42,
            "start_frame": uploaded_name,
        }
    }
    prompt_id = await adapter.submit(graph, client_id="unit-client")
    events = [event async for event in adapter.stream_events(prompt_id)]

    assert events[0].kind == "stage"
    assert events[0].stage == "loading_model"

    progress_events = [event for event in events if event.kind == "progress"]
    assert len(progress_events) == 10
    assert [event.step for event in progress_events] == list(range(1, 11))
    assert all(event.total_steps == 10 for event in progress_events)

    preview_events = [event for event in events if event.kind == "preview"]
    assert len(preview_events) == 10
    for preview_event in preview_events:
        assert preview_event.preview_jpeg_b64 is not None
        img_format, img_size = await asyncio.to_thread(
            _decode_and_validate_jpeg,
            preview_event.preview_jpeg_b64,
        )
        assert img_format == "JPEG"
        assert img_size == (320, 180)

    stages = [event.stage for event in events if event.kind == "stage"]
    assert "vae_decode" in stages
    assert "encoding" in stages

    final_event = events[-1]
    assert final_event.kind == "completed"
    assert final_event.output_ref is not None
    assert final_event.peak_vram_mb is not None and final_event.peak_vram_mb > 0

    output_path = await adapter.fetch_output(final_event.output_ref, tmp_path / "rendered.mp4")
    assert output_path.is_file()
    assert output_path.stat().st_size > 0

    probe = await asyncio.to_thread(ffprobe_inspect, output_path)
    video_streams = [
        stream for stream in probe.get("streams", []) if stream.get("codec_type") == "video"
    ]
    assert len(video_streams) == 1
    video_stream = video_streams[0]
    assert video_stream["codec_name"] == "h264"
    assert video_stream["pix_fmt"] == "yuv420p"
    assert int(video_stream["width"]) == 480
    assert int(video_stream["height"]) == 320
    duration_raw = video_stream.get("duration") or probe.get("format", {}).get("duration")
    assert duration_raw is not None and float(duration_raw) > 0.0


@pytest.mark.asyncio
async def test_mock_adapter_simulate_oom_triggers_cuda_oom_at_step_2(tmp_path: Path) -> None:
    adapter = MockEngineAdapter(
        work_dir=tmp_path / "mock_oom",
        step_delay_sec=0.005,
        total_steps=10,
    )
    prompt_id = await adapter.submit(
        {
            "_meta": {
                "width": 832,
                "height": 480,
                "fps": 16,
                "frame_count": 25,
                "preset_id": "dolly_push_in",
                "seed": 7,
                "simulate_oom": True,
            }
        },
        client_id="oom-client",
    )

    events = [event async for event in adapter.stream_events(prompt_id)]
    assert events[0].kind == "stage"
    assert events[0].stage == "loading_model"

    progress_steps = [event.step for event in events if event.kind == "progress"]
    assert progress_steps == [1]

    assert events[-1].kind == "error"
    assert events[-1].error_code == "CUDA_OOM"
    assert events[-1].step == 2
    assert all(event.kind != "completed" for event in events)


@pytest.mark.asyncio
async def test_mock_adapter_interrupt_and_free_memory(tmp_path: Path) -> None:
    adapter = MockEngineAdapter(
        work_dir=tmp_path / "mock_cancel",
        step_delay_sec=0.05,
        total_steps=10,
    )
    prompt_id = await adapter.submit(
        {
            "_meta": {
                "width": 480,
                "height": 320,
                "fps": 16,
                "frame_count": 17,
                "preset_id": "truck_left",
                "seed": 19,
            }
        },
        client_id="cancel-client",
    )

    collected = []
    async for event in adapter.stream_events(prompt_id):
        collected.append(event)
        if event.kind == "progress" and event.step == 1:
            await adapter.interrupt()

    assert adapter.interrupt_calls == 1
    assert collected[-1].kind == "error"
    assert collected[-1].error_code == "CANCELLED"
    assert all(event.kind != "completed" for event in collected)

    assert adapter.free_memory_calls == 0
    await adapter.free_memory(unload_models=True)
    await adapter.free_memory(unload_models=False)
    assert adapter.free_memory_calls == 2


@pytest.mark.asyncio
async def test_mock_adapter_disconnected_fails_submit(tmp_path: Path) -> None:
    adapter = MockEngineAdapter(
        work_dir=tmp_path / "mock_disconnected",
        force_disconnected=True,
    )
    assert (await adapter.health()).connected is False
    with pytest.raises(EngineUnavailableError):
        await adapter.submit({"_meta": {}}, client_id="offline-client")


@pytest.mark.parametrize(
    ("raw_w", "raw_h", "expected_w", "expected_h"),
    [
        (835, 485, 832, 480),
        (500, 300, 496, 304),
        (504, 300, 512, 304),
        (1277, 715, 1280, 720),
    ],
)
def test_compile_basic_graph_snaps_dimensions_to_multiples_of_16(
    raw_w: int,
    raw_h: int,
    expected_w: int,
    expected_h: int,
) -> None:
    shot = {
        "id": "shot_dim",
        "preset_id": SAMPLE_PRESET["id"],
        "prompt": "Neon alley in rain",
        "negative_prompt": "",
        "params": {"width": raw_w, "height": raw_h, "duration_sec": 3, "fps": 16},
    }
    graph, _, resolved = compile_basic_graph(
        shot=shot,
        preset=SAMPLE_PRESET,
        tier="tier_mid_12g",
        seed=123,
        start_frame_name="start.png",
    )

    assert resolved["width"] == snap_to_stride(raw_w, 16) == expected_w
    assert resolved["height"] == snap_to_stride(raw_h, 16) == expected_h
    assert resolved["width"] % 16 == 0
    assert resolved["height"] % 16 == 0
    assert graph["8"]["inputs"]["width"] == expected_w
    assert graph["8"]["inputs"]["height"] == expected_h


@pytest.mark.parametrize(
    ("raw_frames", "expected_frames"),
    [
        (5, 17),
        (17, 17),
        (18, 17),
        (20, 17),
        (21, 21),
        (24, 21),
        (50, 49),
        (81, 81),
        (84, 81),
    ],
)
def test_compile_basic_graph_clamps_wan_frame_count_to_4k_plus_1(
    raw_frames: int,
    expected_frames: int,
) -> None:
    shot = {
        "id": "shot_frames",
        "preset_id": SAMPLE_PRESET["id"],
        "prompt": "Desert canyon sunrise",
        "negative_prompt": "",
        "params": {"frame_count": raw_frames, "fps": 16},
    }
    graph, _, resolved = compile_basic_graph(
        shot=shot,
        preset=SAMPLE_PRESET,
        tier="tier_mid_12g",
        seed=456,
        start_frame_name=None,
    )

    assert clamp_wan_frame_count(raw_frames) == expected_frames
    assert resolved["frame_count"] == expected_frames
    assert (resolved["frame_count"] - 1) % 4 == 0
    assert resolved["frame_count"] >= 17
    assert graph["8"]["inputs"]["length"] == expected_frames


@pytest.mark.parametrize(
    ("tier", "expected_tiled_decode"),
    [
        ("tier_low_8g", True),
        ("tier_mid_12g", True),
        ("tier_std_16g", True),
        ("tier_pro_24g", False),
    ],
)
def test_compile_basic_graph_enables_decode_only_tiled_vae_below_24g(
    tier: str,
    expected_tiled_decode: bool,
) -> None:
    shot = {
        "id": "shot_vae",
        "preset_id": SAMPLE_PRESET["id"],
        "prompt": "Coastal lighthouse at dusk",
        "negative_prompt": "",
        "params": {"aspect_ratio": "16:9", "duration_sec": 5, "fps": 16},
    }
    graph, _, resolved = compile_basic_graph(
        shot=shot,
        preset=SAMPLE_PRESET,
        tier=tier,
        seed=789,
        start_frame_name="lighthouse.png",
    )

    assert resolved["tiled_vae_decode"] is expected_tiled_decode
    assert resolved["tiled_vae_encode"] is False
    assert graph["_meta"]["tiled_vae_decode"] is expected_tiled_decode
    assert graph["_meta"]["tiled_vae_encode"] is False
    assert "tiled_encode" not in graph["8"]["inputs"]
    if tier in {"tier_std_16g", "tier_pro_24g"}:
        assert graph["1"]["class_type"] == "UNETLoader"
        assert graph["1"]["inputs"]["weight_dtype"] == "default"
    expected_node_type = "VAEDecodeTiled" if expected_tiled_decode else "VAEDecode"
    assert graph["10"]["class_type"] == expected_node_type


@pytest.mark.parametrize(
    ("requested_intensity", "expected_strength"),
    [
        (0.05, 0.35),
        (0.35, 0.35),
        (0.95, 0.95),
        (1.35, 1.35),
        (2.40, 1.35),
    ],
)
def test_compile_basic_graph_clamps_lora_strength_to_preset_bounds(
    requested_intensity: float,
    expected_strength: float,
) -> None:
    shot = {
        "id": "shot_lora",
        "preset_id": SAMPLE_PRESET["id"],
        "prompt": "Portrait studio key light",
        "negative_prompt": "",
        "params": {"motion_intensity": requested_intensity},
    }
    graph, _, resolved = compile_basic_graph(
        shot=shot,
        preset=SAMPLE_PRESET,
        tier="tier_mid_12g",
        seed=321,
        start_frame_name="portrait.png",
    )

    assert resolved["lora_strength"] == expected_strength
    assert graph["2"]["inputs"]["strength_model"] == expected_strength


def test_compile_basic_graph_workflow_hash_is_deterministic_sha256() -> None:
    shot_a = {
        "id": "shot_hash",
        "preset_id": SAMPLE_PRESET["id"],
        "prompt": "Mountain highway aerial view",
        "negative_prompt": "flicker",
        "params": {
            "aspect_ratio": "16:9",
            "duration_sec": 5,
            "fps": 16,
            "motion_intensity": 0.9,
            "lens_mm": 35,
        },
    }
    shot_b = {
        "id": "shot_hash",
        "preset_id": SAMPLE_PRESET["id"],
        "prompt": "Mountain highway aerial view",
        "negative_prompt": "flicker",
        "params": {
            "lens_mm": 35,
            "motion_intensity": 0.9,
            "fps": 16,
            "duration_sec": 5,
            "aspect_ratio": "16:9",
        },
    }

    graph_a, hash_a, _ = compile_basic_graph(
        shot=shot_a,
        preset=SAMPLE_PRESET,
        tier="tier_std_16g",
        seed=999,
        start_frame_name="frame.png",
    )
    graph_b, hash_b, _ = compile_basic_graph(
        shot=shot_b,
        preset=SAMPLE_PRESET,
        tier="tier_std_16g",
        seed=999,
        start_frame_name="frame.png",
    )

    assert hash_a == hash_b
    assert graph_a == graph_b
    assert len(hash_a) == 64
    canonical = json.dumps(graph_a, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert hash_a == hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    _, hash_diff_seed, _ = compile_basic_graph(
        shot=shot_a,
        preset=SAMPLE_PRESET,
        tier="tier_std_16g",
        seed=1000,
        start_frame_name="frame.png",
    )
    assert hash_diff_seed != hash_a


def test_compute_fallback_suggestion_steps_down_across_tiers() -> None:
    from_pro = compute_fallback_suggestion("tier_pro_24g", 1280, 720)
    assert from_pro["tier_profile"] == "tier_mid_12g"
    assert (from_pro["width"], from_pro["height"]) == (832, 480)
    assert from_pro["tiled_vae_decode"] is True

    from_mid = compute_fallback_suggestion("tier_mid_12g", 832, 480)
    assert from_mid["tier_profile"] == "tier_low_8g"
    assert from_mid["duration_sec"] == 3
    assert from_mid["tiled_vae_decode"] is True

    from_low = compute_fallback_suggestion("tier_low_8g", 832, 480)
    assert from_low["tier_profile"] == "tier_low_8g"
    assert from_low["width"] < 832
    assert from_low["height"] < 480
    assert from_low["width"] % 16 == 0
    assert from_low["height"] % 16 == 0
