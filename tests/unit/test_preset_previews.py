"""Unit tests for camera preset motion previews, readiness resolution, and range streaming."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image, ImageChops, ImageStat
from rigslate_server.api.presets import get_preset_preview
from rigslate_server.config import AppConfig
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.errors import PathSecurityError
from rigslate_server.main import create_app
from rigslate_server.schemas import CameraPresetOut
from starlette.requests import Request

MAX_PREVIEW_BYTES = 150 * 1024
MAX_TOTAL_PREVIEW_BYTES = 3 * 1024 * 1024
EXPECTED_PREVIEW_WIDTH = 320
EXPECTED_PREVIEW_HEIGHT = 180
EXPECTED_PRESET_COUNT = 24


def _load_preset_entries(repo_root: Path) -> list[dict[str, Any]]:
    presets_path = repo_root / "registry" / "presets.json"
    raw = json.loads(presets_path.read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    return raw


def _make_stub_comfyui_adapter(config: AppConfig) -> MockEngineAdapter:
    return MockEngineAdapter(
        work_dir=config.home_dir / "stub_engine",
        step_delay_sec=0.01,
    )


def test_all_24_presets_have_valid_h264_preview_mp4s_under_150kb(
    repo_root: Path,
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    preset_entries = _load_preset_entries(repo_root)
    assert len(preset_entries) == EXPECTED_PRESET_COUNT

    previews_dir = repo_root / "registry" / "previews"
    assert previews_dir.is_dir()

    expected_filenames = {f"{entry['id']}.mp4" for entry in preset_entries}
    actual_filenames = {path.name for path in previews_dir.glob("*.mp4")}
    assert actual_filenames == expected_filenames

    for entry in preset_entries:
        preset_id = str(entry["id"])
        mp4_path = previews_dir / f"{preset_id}.mp4"
        assert mp4_path.is_file(), f"Missing preview MP4 for preset '{preset_id}'"

        file_size = mp4_path.stat().st_size
        assert 0 < file_size < MAX_PREVIEW_BYTES, (
            f"Preview '{mp4_path.name}' size {file_size} bytes must be between 1 and "
            f"{MAX_PREVIEW_BYTES - 1} bytes"
        )

        probe = ffprobe_inspect(mp4_path)
        streams = probe.get("streams")
        assert isinstance(streams, list)
        video_streams = [
            stream
            for stream in streams
            if isinstance(stream, dict) and stream.get("codec_type") == "video"
        ]
        assert len(video_streams) >= 1, f"Preview '{mp4_path.name}' has no video stream"

        video = video_streams[0]
        assert video.get("codec_name") == "h264", (
            f"Preview '{mp4_path.name}' codec was {video.get('codec_name')!r}, expected 'h264'"
        )
        assert video.get("pix_fmt") == "yuv420p", (
            f"Preview '{mp4_path.name}' pix_fmt was {video.get('pix_fmt')!r}, expected 'yuv420p'"
        )
        assert int(video["width"]) == EXPECTED_PREVIEW_WIDTH
        assert int(video["height"]) == EXPECTED_PREVIEW_HEIGHT

        fmt = probe.get("format")
        assert isinstance(fmt, dict)
        duration_sec = float(fmt["duration"])
        assert duration_sec > 0.0, f"Preview '{mp4_path.name}' duration must be positive"

    total_bytes = sum(
        (previews_dir / f"{entry['id']}.mp4").stat().st_size for entry in preset_entries
    )
    assert total_bytes < MAX_TOTAL_PREVIEW_BYTES, (
        f"Combined size of all 24 preset previews ({total_bytes} bytes) must stay below "
        f"{MAX_TOTAL_PREVIEW_BYTES} bytes"
    )


def _decode_mp4_rgb_frames(ffmpeg_bin: str, mp4_path: Path) -> list[Image.Image]:
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Failed to decode {mp4_path.name}: {proc.stderr.decode(errors='replace')}"
    )
    frame_bytes = EXPECTED_PREVIEW_WIDTH * EXPECTED_PREVIEW_HEIGHT * 3
    raw = proc.stdout
    count = len(raw) // frame_bytes
    assert count >= 16, f"Preview '{mp4_path.name}' decoded only {count} frames"
    return [
        Image.frombytes(
            "RGB",
            (EXPECTED_PREVIEW_WIDTH, EXPECTED_PREVIEW_HEIGHT),
            raw[idx * frame_bytes : (idx + 1) * frame_bytes],
        )
        for idx in range(count)
    ]


def test_all_24_preset_previews_are_non_black_and_animate(repo_root: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH"

    preset_entries = _load_preset_entries(repo_root)
    previews_dir = repo_root / "registry" / "previews"

    for entry in preset_entries:
        preset_id = str(entry["id"])
        mp4_path = previews_dir / f"{preset_id}.mp4"
        frames = _decode_mp4_rgb_frames(ffmpeg_bin, mp4_path)

        early = frames[2]
        mid = frames[len(frames) // 2]
        late = frames[-6]

        mean_luma = float(ImageStat.Stat(mid.convert("L")).mean[0])
        assert mean_luma >= 8.0, (
            f"Preview '{preset_id}' midpoint frame is too dark (luma={mean_luma:.2f})"
        )

        diff_early_mid = float(sum(ImageStat.Stat(ImageChops.difference(early, mid)).mean) / 3.0)
        diff_early_late = float(sum(ImageStat.Stat(ImageChops.difference(early, late)).mean) / 3.0)
        peak_diff = max(diff_early_mid, diff_early_late)

        min_diff = 0.15 if preset_id == "locked_tripod" else 1.5
        assert peak_diff >= min_diff, (
            f"Preview '{preset_id}' lacks expected visual motion "
            f"(peak_diff={peak_diff:.3f} < {min_diff})"
        )


@pytest.mark.asyncio
async def test_list_presets_returns_24_presets_with_preview_media_urls(
    isolated_config: AppConfig,
    repo_root: Path,
) -> None:
    expected_ids = {str(entry["id"]) for entry in _load_preset_entries(repo_root)}
    app = create_app(config=isolated_config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        resp = await client.get("/api/v1/presets")
        assert resp.status_code == 200

        payload = resp.json()
        assert isinstance(payload, list)
        assert len(payload) == EXPECTED_PRESET_COUNT

        presets = [CameraPresetOut.model_validate(item) for item in payload]
        assert {preset.id for preset in presets} == expected_ids

        for preset in presets:
            assert preset.preview_media == f"/api/v1/presets/previews/{preset.id}.mp4"
            assert preset.readiness == "ready"

        filtered_resp = await client.get("/api/v1/presets", params={"category": "push_pull"})
        assert filtered_resp.status_code == 200
        filtered_presets = [CameraPresetOut.model_validate(item) for item in filtered_resp.json()]
        assert len(filtered_presets) == 4
        assert all(preset.category == "push_pull" for preset in filtered_presets)
        for preset in filtered_presets:
            assert preset.preview_media == f"/api/v1/presets/previews/{preset.id}.mp4"


@pytest.mark.asyncio
async def test_comfyui_readiness_resolution_from_disk_models(
    make_config: Callable[..., AppConfig],
) -> None:
    config = make_config(engine="comfyui")
    app = create_app(config=config, adapter=_make_stub_comfyui_adapter(config))

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        models_dir = Path(app.state.rigslate.settings.models_dir)

        empty_resp = await client.get("/api/v1/presets")
        assert empty_resp.status_code == 200
        empty_presets = [CameraPresetOut.model_validate(item) for item in empty_resp.json()]
        assert len(empty_presets) == EXPECTED_PRESET_COUNT
        assert all(preset.readiness == "missing_base_model" for preset in empty_presets)

        base_model_path = models_dir / "diffusion_models" / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
        base_model_path.parent.mkdir(parents=True, exist_ok=True)
        base_model_path.write_bytes(b"stub-dit-weight")

        base_only_resp = await client.get("/api/v1/presets")
        assert base_only_resp.status_code == 200
        base_only_presets = [CameraPresetOut.model_validate(item) for item in base_only_resp.json()]
        assert len(base_only_presets) == EXPECTED_PRESET_COUNT
        assert all(preset.readiness == "missing_lora" for preset in base_only_presets)

        dolly_lora_path = models_dir / "loras" / "wan_cam_dolly_in_v1.safetensors"
        dolly_lora_path.parent.mkdir(parents=True, exist_ok=True)
        dolly_lora_path.write_bytes(b"stub-lora-weight")

        with_lora_resp = await client.get("/api/v1/presets")
        assert with_lora_resp.status_code == 200
        by_id = {
            preset.id: preset
            for preset in (CameraPresetOut.model_validate(item) for item in with_lora_resp.json())
        }
        assert len(by_id) == EXPECTED_PRESET_COUNT
        assert by_id["dolly_push_in"].readiness == "ready"
        for preset_id, preset in by_id.items():
            if preset_id != "dolly_push_in":
                assert preset.readiness == "missing_lora"


@pytest.mark.asyncio
async def test_comfyui_readiness_resolution_from_installed_models_db(
    make_config: Callable[..., AppConfig],
) -> None:
    config = make_config(engine="comfyui")
    app = create_app(config=config, adapter=_make_stub_comfyui_adapter(config))

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        repo = app.state.rigslate.repo

        resp_empty = await client.get("/api/v1/presets")
        assert resp_empty.status_code == 200
        assert all(item["readiness"] == "missing_base_model" for item in resp_empty.json())

        await repo.upsert_installed_model(
            {
                "model_id": "wan22_ti2v_5b_gguf_q4_k_m",
                "kind": "dit",
                "filename": "Wan2.2-TI2V-5B-Q4_K_M.gguf",
                "local_rel_path": "diffusion_models/Wan2.2-TI2V-5B-Q4_K_M.gguf",
                "sha256": "a" * 64,
                "size_bytes": 1024,
                "license": "Apache-2.0",
                "source_url": "https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF",
            }
        )

        resp_base = await client.get("/api/v1/presets")
        assert resp_base.status_code == 200
        assert all(item["readiness"] == "missing_lora" for item in resp_base.json())

        await repo.upsert_installed_model(
            {
                "model_id": "wan_cam_orbit_cw_v1",
                "kind": "camera_lora",
                "filename": "wan_cam_orbit_cw.safetensors",
                "local_rel_path": "loras/wan_cam_orbit_cw.safetensors",
                "sha256": "b" * 64,
                "size_bytes": 512,
                "license": "MIT",
                "source_url": "https://huggingface.co/ostris/wan22_i2v_14b_orbit_shot_lora",
            }
        )

        resp_with_lora = await client.get("/api/v1/presets")
        assert resp_with_lora.status_code == 200
        readiness_map = {item["id"]: item["readiness"] for item in resp_with_lora.json()}
        assert len(readiness_map) == EXPECTED_PRESET_COUNT
        assert readiness_map["orbit_cw_180"] == "ready"
        for preset_id, readiness in readiness_map.items():
            if preset_id != "orbit_cw_180":
                assert readiness == "missing_lora"


@pytest.mark.asyncio
async def test_preview_endpoint_full_and_partial_range_streaming(
    isolated_config: AppConfig,
    repo_root: Path,
) -> None:
    expected_bytes = (repo_root / "registry" / "previews" / "dolly_push_in.mp4").read_bytes()
    total_size = len(expected_bytes)
    assert total_size > 1024

    app = create_app(config=isolated_config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        full_resp = await client.get("/api/v1/presets/previews/dolly_push_in.mp4")
        assert full_resp.status_code == 200
        assert full_resp.headers["content-type"] == "video/mp4"
        assert "cache-control" in full_resp.headers
        assert "max-age=" in full_resp.headers["cache-control"]
        assert full_resp.headers["accept-ranges"] == "bytes"
        assert full_resp.headers["content-length"] == str(total_size)
        assert full_resp.content == expected_bytes

        range_resp = await client.get(
            "/api/v1/presets/previews/dolly_push_in.mp4",
            headers={"Range": "bytes=0-511"},
        )
        assert range_resp.status_code == 206
        assert range_resp.headers["content-type"] == "video/mp4"
        assert range_resp.headers["accept-ranges"] == "bytes"
        assert range_resp.headers["content-range"] == f"bytes 0-511/{total_size}"
        assert range_resp.headers["content-length"] == "512"
        assert "cache-control" in range_resp.headers
        assert len(range_resp.content) == 512
        assert range_resp.content == expected_bytes[:512]

        suffix_resp = await client.get(
            "/api/v1/presets/previews/dolly_push_in.mp4",
            headers={"Range": "bytes=-128"},
        )
        assert suffix_resp.status_code == 206
        assert suffix_resp.headers["accept-ranges"] == "bytes"
        assert suffix_resp.headers["content-range"] == (
            f"bytes {total_size - 128}-{total_size - 1}/{total_size}"
        )
        assert suffix_resp.content == expected_bytes[-128:]

        open_end_resp = await client.get(
            "/api/v1/presets/previews/dolly_push_in.mp4",
            headers={"Range": f"bytes={total_size - 64}-"},
        )
        assert open_end_resp.status_code == 206
        assert open_end_resp.headers["content-range"] == (
            f"bytes {total_size - 64}-{total_size - 1}/{total_size}"
        )
        assert open_end_resp.content == expected_bytes[-64:]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_range",
    [
        "bytes=9999999-99999999",
        "bytes=512-100",
        "bytes=0-10, 20-30",
        "bytes=-0",
        "items=0-511",
        "bytes=abc-def",
    ],
)
async def test_preview_endpoint_rejects_unsatisfiable_ranges_with_416(
    isolated_config: AppConfig,
    repo_root: Path,
    bad_range: str,
) -> None:
    total_size = (repo_root / "registry" / "previews" / "dolly_push_in.mp4").stat().st_size
    app = create_app(config=isolated_config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        resp = await client.get(
            "/api/v1/presets/previews/dolly_push_in.mp4",
            headers={"Range": bad_range},
        )
        assert resp.status_code == 416
        assert resp.headers["content-range"] == f"bytes */{total_size}"
        assert resp.headers["accept-ranges"] == "bytes"


@pytest.mark.asyncio
async def test_preview_endpoint_rejects_missing_non_mp4_and_traversal_filenames(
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
        missing_resp = await client.get("/api/v1/presets/previews/does_not_exist.mp4")
        assert missing_resp.status_code == 404
        assert missing_resp.json()["error_code"] == "NOT_FOUND"

        for rejected_path in (
            "/api/v1/presets/previews/foo.txt",
            "/api/v1/presets/previews/models.json",
            "/api/v1/presets/previews/..%5Cmodels.json",
            "/api/v1/presets/previews/..%252Fmodels.json",
            "/api/v1/presets/previews/..models.mp4",
            "/api/v1/presets/previews/.hidden.mp4",
            "/api/v1/presets/previews/dolly%20push_in.mp4",
        ):
            resp = await client.get(rejected_path)
            assert resp.status_code == 400, (
                f"Expected 400 for {rejected_path}, got {resp.status_code}: {resp.text}"
            )
            assert resp.json()["error_code"] == "INVALID_PATH"

        # Single-segment route prevents slash traversal over HTTP before handler invocation.
        for slash_traversal_path in (
            "/api/v1/presets/previews/../models.json",
            "/api/v1/presets/previews/..%2Fmodels.json",
        ):
            slash_resp = await client.get(slash_traversal_path)
            assert slash_resp.status_code in {400, 404}
            assert "starter_packs" not in slash_resp.text

        # Direct handler defense-in-depth rejects literal "../models.json" with 400.
        raw_request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": "/api/v1/presets/previews/../models.json",
                "headers": [],
            }
        )
        with pytest.raises(PathSecurityError) as exc_info:
            await get_preset_preview("../models.json", raw_request, app.state.rigslate)
        assert exc_info.value.status_code == 400
        assert exc_info.value.error_code == "INVALID_PATH"
