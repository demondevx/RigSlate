"""Integration tests for start-frame generation, low-VRAM queue stress, and rough-cut timeline."""

from __future__ import annotations

import asyncio
import gc
import io
import json
import time
import tracemalloc
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageStat
from rigslate_server.compiler.workflow_compiler import (
    STARTFRAME_FLUX_MODEL_ID,
    STARTFRAME_SDXL_MODEL_ID,
)
from rigslate_server.config import AppConfig
from rigslate_server.engines.base import EngineEvent, EngineHealth, OutputRef
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.main import create_app
from rigslate_server.media.ffmpeg import verify_video_non_black

TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})
STRESS_MAX_MEMORY_DELTA_BYTES = 50 * 1024 * 1024


class _GpuSpyAdapter:
    """InferenceAdapter spy counting VRAM flushes and max concurrent GPU executions."""

    def __init__(self, inner: MockEngineAdapter) -> None:
        self._inner = inner
        self.engine_id: str = inner.engine_id
        self.free_memory_calls: int = 0
        self.max_concurrent: int = 0
        self._active_prompts: set[str] = set()
        self.submitted_graphs: dict[str, dict[str, Any]] = inner.submitted_graphs

    async def health(self) -> EngineHealth:
        return await self._inner.health()

    async def upload_image(self, path: Path) -> str:
        return await self._inner.upload_image(path)

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        prompt_id = await self._inner.submit(graph, client_id)
        self._active_prompts.add(prompt_id)
        if len(self._active_prompts) > self.max_concurrent:
            self.max_concurrent = len(self._active_prompts)
        return prompt_id

    async def stream_events(self, prompt_id: str) -> AsyncIterator[EngineEvent]:
        try:
            async for event in self._inner.stream_events(prompt_id):
                yield event
        finally:
            self._active_prompts.discard(prompt_id)

    async def interrupt(self) -> None:
        await self._inner.interrupt()

    async def free_memory(self, unload_models: bool = True) -> None:
        self.free_memory_calls += 1
        await self._inner.free_memory(unload_models=unload_models)

    async def fetch_output(self, ref: OutputRef, dest: Path) -> Path:
        return await self._inner.fetch_output(ref, dest)


async def _poll_take_until_terminal(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    *,
    timeout_sec: float = 25.0,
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


async def _wait_for_take_running_or_done(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    *,
    timeout_sec: float = 5.0,
) -> str:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert resp.status_code == 200
        for take in resp.json():
            if take["id"] == take_id:
                status_val = str(take["status"])
                if status_val != "queued":
                    return status_val
                break
        await asyncio.sleep(0.01)
    raise AssertionError(f"Take {take_id} remained queued for more than {timeout_sec}s")


def _inspect_png_bytes(payload: bytes) -> tuple[str | None, str, tuple[int, int], float]:
    with Image.open(io.BytesIO(payload)) as img:
        img.load()
        mean_luma = float(ImageStat.Stat(img.convert("L")).mean[0])
        return img.format, img.mode, img.size, mean_luma


def _inspect_png_file(path: Path) -> tuple[str | None, str, tuple[int, int], float]:
    return _inspect_png_bytes(path.read_bytes())


async def test_start_frame_generation_character_ref_bank_oom_and_asset_deletion(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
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

        proj_a_resp = await client.post("/api/v1/projects", json={"name": "Character Bank Alpha"})
        assert proj_a_resp.status_code == 201
        project_a = proj_a_resp.json()
        project_a_id = project_a["id"]
        project_a_root = Path(project_a["root_dir"])

        proj_b_resp = await client.post("/api/v1/projects", json={"name": "Character Bank Beta"})
        assert proj_b_resp.status_code == 201
        project_b_id = proj_b_resp.json()["id"]

        shot_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/shots",
            json={
                "title": "Lead Detective Intro",
                "prompt": "Rainy noir street corner",
                "preset_id": "dolly_push_in",
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        char_ref_ids: list[str] = []
        char_ref_paths: list[Path] = []
        colors = ((196, 72, 68), (64, 168, 128), (78, 112, 206))
        for idx, color in enumerate(colors):
            upload = await client.post(
                f"/api/v1/projects/{project_a_id}/assets",
                files={
                    "file": (
                        f"portrait_{idx + 1}.png",
                        make_png_bytes(width=256, height=256, color=color),
                        "image/png",
                    )
                },
                data={"kind": "character_ref"},
            )
            assert upload.status_code == 201
            asset = upload.json()
            assert asset["kind"] == "character_ref"
            char_ref_ids.append(asset["id"])
            char_ref_paths.append(project_a_root / asset["rel_path"])

        wrong_kind_upload = await client.post(
            f"/api/v1/projects/{project_a_id}/assets",
            files={
                "file": (
                    "background_plate.png",
                    make_png_bytes(width=320, height=180),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert wrong_kind_upload.status_code == 201
        wrong_kind_id = wrong_kind_upload.json()["id"]

        foreign_ref_upload = await client.post(
            f"/api/v1/projects/{project_b_id}/assets",
            files={
                "file": (
                    "foreign_portrait.png",
                    make_png_bytes(width=256, height=256),
                    "image/png",
                )
            },
            data={"kind": "character_ref"},
        )
        assert foreign_ref_upload.status_code == 201
        foreign_ref_id = foreign_ref_upload.json()["id"]

        fourth_ref_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/start-frame/generate",
            json={
                "prompt": "Too many character references",
                "character_ref_asset_ids": [*char_ref_ids, "asset_extra_fourth"],
            },
        )
        assert fourth_ref_resp.status_code == 422

        wrong_kind_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/start-frame/generate",
            json={
                "prompt": "Wrong asset kind passed as character reference",
                "character_ref_asset_ids": [wrong_kind_id],
            },
        )
        assert wrong_kind_resp.status_code == 400
        assert wrong_kind_resp.json()["error_code"] == "VALIDATION_ERROR"

        foreign_ref_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/start-frame/generate",
            json={
                "prompt": "Cross-project character reference attempt",
                "character_ref_asset_ids": [foreign_ref_id],
            },
        )
        assert foreign_ref_resp.status_code == 403
        assert foreign_ref_resp.json()["error_code"] == "OWNERSHIP_MISMATCH"

        selected_refs = char_ref_ids[:2]
        gen_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/start-frame/generate",
            json={
                "prompt": "Noir detective beneath glowing amber streetlamp in light rain",
                "negative_prompt": "blurry, flat lighting",
                "aspect_ratio": "16:9",
                "seed": 424242,
                "character_ref_asset_ids": selected_refs,
                "identity_weight": 0.8,
                "shot_id": shot_id,
                "tier_override": "tier_mid_12g",
            },
        )
        assert gen_resp.status_code == 201
        gen_data = gen_resp.json()
        generated_asset = gen_data["asset"]
        generated_asset_id = generated_asset["id"]

        assert gen_data["shot_id"] == shot_id
        assert gen_data["model_used"] == STARTFRAME_FLUX_MODEL_ID
        assert gen_data["tier_profile"] == "tier_mid_12g"
        assert gen_data["seed"] == 424242
        assert gen_data["character_ref_count"] == 2
        assert len(gen_data["workflow_hash"]) == 64
        assert generated_asset["kind"] == "start_frame"
        assert generated_asset["media_url"] == f"/media/{project_a_id}/{generated_asset_id}"

        png_path = project_a_root / generated_asset["rel_path"]
        sidecar_path = png_path.with_suffix(".json")
        assert await asyncio.to_thread(png_path.is_file)
        assert await asyncio.to_thread(sidecar_path.is_file)

        fmt, mode, size, mean_luma = await asyncio.to_thread(_inspect_png_file, png_path)
        assert fmt == "PNG"
        assert mode == "RGB"
        assert size == (832, 480)
        assert mean_luma >= 4.0

        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["asset_id"] == generated_asset_id
        assert sidecar["shot_id"] == shot_id
        assert sidecar["seed"] == 424242
        assert sidecar["workflow_hash"] == gen_data["workflow_hash"]
        assert sidecar["character_ref_asset_ids"] == selected_refs
        assert sidecar["identity_weight"] == 0.8

        updated_shot_resp = await client.get(f"/api/v1/shots/{shot_id}")
        assert updated_shot_resp.status_code == 200
        updated_shot = updated_shot_resp.json()
        assert updated_shot["start_frame_asset_id"] == generated_asset_id
        assert updated_shot["params"]["character_ref_asset_ids"] == selected_refs

        media_resp = await client.get(generated_asset["media_url"])
        assert media_resp.status_code == 200
        assert media_resp.headers["content-type"].startswith("image/png")
        served_fmt, _, served_size, _ = await asyncio.to_thread(
            _inspect_png_bytes,
            media_resp.content,
        )
        assert served_fmt == "PNG"
        assert served_size == size
        assert media_resp.content == await asyncio.to_thread(png_path.read_bytes)

        free_before_oom = adapter.free_memory_calls
        oom_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/start-frame/generate",
            json={
                "prompt": "Heavy high-detail cityscape triggering OOM",
                "tier_override": "tier_mid_12g",
                "simulate_oom": True,
            },
        )
        assert oom_resp.status_code == 507
        oom_payload = oom_resp.json()
        assert oom_payload["error_code"] == "CUDA_OOM"
        assert adapter.free_memory_calls > free_before_oom
        fallback = oom_payload["suggested_fallback"]
        assert isinstance(fallback, dict)
        assert fallback["tier_profile"] == "tier_low_8g"
        assert fallback["model_preference"] == "sdxl_turbo"

        third_ref_id = char_ref_ids[2]
        third_ref_path = char_ref_paths[2]
        assert await asyncio.to_thread(third_ref_path.is_file)

        cross_delete_resp = await client.delete(
            f"/api/v1/projects/{project_b_id}/assets/{third_ref_id}"
        )
        assert cross_delete_resp.status_code == 403
        assert cross_delete_resp.json()["error_code"] == "OWNERSHIP_MISMATCH"
        assert await asyncio.to_thread(third_ref_path.is_file)

        delete_resp = await client.delete(f"/api/v1/projects/{project_a_id}/assets/{third_ref_id}")
        assert delete_resp.status_code == 204
        assert not await asyncio.to_thread(third_ref_path.exists)

        assets_after_delete = await client.get(f"/api/v1/projects/{project_a_id}/assets")
        assert assets_after_delete.status_code == 200
        remaining_ids = {item["id"] for item in assets_after_delete.json()}
        assert third_ref_id not in remaining_ids

        deleted_media_resp = await client.get(f"/media/{project_a_id}/{third_ref_id}")
        assert deleted_media_resp.status_code == 404


async def test_ten_job_mixed_queue_low_vram_stress_serializes_evicts_and_bounds_memory(
    make_config: Callable[..., AppConfig],
    make_png_bytes: Callable[..., bytes],
) -> None:
    config = make_config(mock_step_delay_sec=0.005)
    inner_adapter = MockEngineAdapter(
        work_dir=config.home_dir / "mock_engine",
        step_delay_sec=config.mock_step_delay_sec,
        total_steps=6,
    )
    spy_adapter = _GpuSpyAdapter(inner_adapter)
    app = create_app(config=config, adapter=spy_adapter)

    presets_plan: tuple[tuple[str, str, str, str, bool], ...] = (
        ("dolly_push_in", "tier_mid_12g", "tier_mid_12g", "flux1_schnell", True),
        ("orbit_cw_180", "tier_low_8g", "tier_low_8g", "sdxl_turbo", False),
        ("crane_up_reveal", "tier_mid_12g", "tier_mid_12g", "flux1_schnell", True),
        ("truck_left", "tier_low_8g", "tier_low_8g", "sdxl_turbo", False),
        ("whip_pan_right", "tier_mid_12g", "tier_low_8g", "flux1_schnell", True),
    )

    was_tracing = tracemalloc.is_tracing()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "Low VRAM Stress Gate"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        ref_ids: list[str] = []
        for idx in range(2):
            upload = await client.post(
                f"/api/v1/projects/{project_id}/assets",
                files={
                    "file": (
                        f"stress_char_{idx + 1}.png",
                        make_png_bytes(width=192, height=192, color=(80 + idx * 50, 120, 180)),
                        "image/png",
                    )
                },
                data={"kind": "character_ref"},
            )
            assert upload.status_code == 201
            ref_ids.append(upload.json()["id"])

        shot_ids: list[str] = []
        for idx, (preset_id, _, _, _, _) in enumerate(presets_plan):
            shot_resp = await client.post(
                f"/api/v1/projects/{project_id}/shots",
                json={
                    "title": f"Stress Shot {idx + 1} ({preset_id})",
                    "prompt": f"Cinematic test scene {idx + 1} with crisp rim light",
                    "preset_id": preset_id,
                    "params": {"duration_sec": 3, "fps": 16, "aspect_ratio": "16:9"},
                },
            )
            assert shot_resp.status_code == 201
            shot_ids.append(shot_resp.json()["id"])

        try:
            if not was_tracing:
                tracemalloc.start()
            gc.collect()
            baseline_current_bytes, _ = tracemalloc.get_traced_memory()

            completed_start_frames: list[dict[str, Any]] = []
            completed_takes: list[dict[str, Any]] = []
            prev_take_handle: tuple[str, str] | None = None

            for idx, (preset_id, sf_tier, i2v_tier, sf_pref, use_pulid_refs) in enumerate(
                presets_plan
            ):
                shot_id = shot_ids[idx]
                sf_payload: dict[str, Any] = {
                    "prompt": f"Opening cinema keyframe {idx + 1} for {preset_id}",
                    "aspect_ratio": "16:9",
                    "seed": 1000 + idx * 10,
                    "tier_override": sf_tier,
                    "model_preference": sf_pref,
                    "shot_id": shot_id,
                    "character_ref_asset_ids": ref_ids if use_pulid_refs else [],
                    "identity_weight": 0.78,
                }

                # Overlap the middle start-frame call with the previous in-flight I2V job
                # so the single-GPU lock is exercised under real contention.
                if idx == 2 and prev_take_handle is not None:
                    prev_shot_id, prev_take_id = prev_take_handle
                    await _wait_for_take_running_or_done(client, prev_shot_id, prev_take_id)
                    sf_resp, prev_done = await asyncio.gather(
                        client.post(
                            f"/api/v1/projects/{project_id}/start-frame/generate",
                            json=sf_payload,
                        ),
                        _poll_take_until_terminal(client, prev_shot_id, prev_take_id),
                    )
                    assert prev_done["status"] == "completed"
                    completed_takes.append(prev_done)
                    prev_take_handle = None
                else:
                    if prev_take_handle is not None:
                        prev_shot_id, prev_take_id = prev_take_handle
                        prev_done = await _poll_take_until_terminal(
                            client,
                            prev_shot_id,
                            prev_take_id,
                        )
                        assert prev_done["status"] == "completed"
                        completed_takes.append(prev_done)
                        prev_take_handle = None

                    sf_resp = await client.post(
                        f"/api/v1/projects/{project_id}/start-frame/generate",
                        json=sf_payload,
                    )

                assert sf_resp.status_code == 201
                sf_data = sf_resp.json()
                expected_model = (
                    STARTFRAME_FLUX_MODEL_ID
                    if sf_pref == "flux1_schnell"
                    else STARTFRAME_SDXL_MODEL_ID
                )
                assert sf_data["model_used"] == expected_model
                assert sf_data["character_ref_count"] == (len(ref_ids) if use_pulid_refs else 0)
                assert await asyncio.to_thread(
                    (project_root / sf_data["asset"]["rel_path"]).is_file
                )
                completed_start_frames.append(sf_data)

                render_resp = await client.post(
                    f"/api/v1/shots/{shot_id}/render",
                    json={"seed": 2000 + idx * 10, "tier_override": i2v_tier},
                )
                assert render_resp.status_code == 202
                prev_take_handle = (shot_id, render_resp.json()["id"])

            assert prev_take_handle is not None
            final_take = await _poll_take_until_terminal(
                client,
                prev_take_handle[0],
                prev_take_handle[1],
            )
            assert final_take["status"] == "completed"
            completed_takes.append(final_take)

            gc.collect()
            final_current_bytes, _ = tracemalloc.get_traced_memory()
            memory_delta_bytes = final_current_bytes - baseline_current_bytes
        finally:
            if not was_tracing and tracemalloc.is_tracing():
                tracemalloc.stop()

        assert len(completed_start_frames) == 5
        assert len(completed_takes) == 5
        assert all(take["status"] == "completed" for take in completed_takes)
        assert all(take["error_code"] is None for take in completed_takes)
        for take in completed_takes:
            mp4_path = project_root / "takes" / f"{take['id']}.mp4"
            assert await asyncio.to_thread(mp4_path.is_file)

        submitted_presets = {
            graph.get("_meta", {}).get("preset_id")
            for graph in spy_adapter.submitted_graphs.values()
            if graph.get("_meta", {}).get("job_kind") != "start_frame"
        }
        assert submitted_presets == {
            "dolly_push_in",
            "orbit_cw_180",
            "crane_up_reveal",
            "truck_left",
            "whip_pan_right",
        }
        pulid_graphs = [
            graph
            for graph in spy_adapter.submitted_graphs.values()
            if graph.get("_meta", {}).get("job_kind") == "start_frame"
            and graph.get("30", {}).get("class_type") == "ApplyPulidFlux"
        ]
        assert len(pulid_graphs) == 3

        assert spy_adapter.max_concurrent == 1
        assert spy_adapter.free_memory_calls >= 5

        vram_stats = app.state.rigslate.worker.get_vram_guard_stats()
        assert vram_stats["completed_jobs_count"] == 10
        assert vram_stats["eviction_count"] == spy_adapter.free_memory_calls
        assert memory_delta_bytes < STRESS_MAX_MEMORY_DELTA_BYTES


async def test_rough_cut_timeline_reorder_ffmpeg_reel_export_and_cross_project_guard(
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
        proj_a_resp = await client.post(
            "/api/v1/projects",
            json={"name": "Rough Cut Reel A", "default_aspect_ratio": "16:9", "default_fps": 16},
        )
        assert proj_a_resp.status_code == 201
        project_a = proj_a_resp.json()
        project_a_id = project_a["id"]
        project_a_root = Path(project_a["root_dir"])

        proj_b_resp = await client.post("/api/v1/projects", json={"name": "Rough Cut Reel B"})
        assert proj_b_resp.status_code == 201
        project_b_id = proj_b_resp.json()["id"]

        sf_1_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/assets",
            files={
                "file": (
                    "shot1_frame.png",
                    make_png_bytes(width=320, height=180, color=(42, 118, 192)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        sf_2_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/assets",
            files={
                "file": (
                    "shot2_frame.png",
                    make_png_bytes(width=320, height=180, color=(196, 98, 44)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert sf_1_resp.status_code == 201
        assert sf_2_resp.status_code == 201
        sf_1_id = sf_1_resp.json()["id"]
        sf_2_id = sf_2_resp.json()["id"]

        shot_1_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/shots",
            json={
                "title": "Opening Push",
                "start_frame_asset_id": sf_1_id,
                "prompt": "Dawn fog lifting from harbor cranes",
                "preset_id": "dolly_push_in",
                "params": {"duration_sec": 3, "fps": 16},
            },
        )
        shot_2_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/shots",
            json={
                "title": "Hero Orbit",
                "start_frame_asset_id": sf_2_id,
                "prompt": "Sunlit clocktower spinning into silhouette",
                "preset_id": "orbit_cw_180",
                "params": {"duration_sec": 3, "fps": 16},
            },
        )
        assert shot_1_resp.status_code == 201
        assert shot_2_resp.status_code == 201
        shot_1_id = shot_1_resp.json()["id"]
        shot_2_id = shot_2_resp.json()["id"]

        render_1 = await client.post(f"/api/v1/shots/{shot_1_id}/render", json={"seed": 3101})
        render_2 = await client.post(f"/api/v1/shots/{shot_2_id}/render", json={"seed": 3102})
        assert render_1.status_code == 202
        assert render_2.status_code == 202
        take_1_id = render_1.json()["id"]
        take_2_id = render_2.json()["id"]

        take_1 = await _poll_take_until_terminal(client, shot_1_id, take_1_id)
        take_2 = await _poll_take_until_terminal(client, shot_2_id, take_2_id)
        assert take_1["status"] == "completed"
        assert take_2["status"] == "completed"

        hero_1 = await client.patch(
            f"/api/v1/shots/{shot_1_id}",
            json={"hero_take_id": take_1_id},
        )
        hero_2 = await client.patch(
            f"/api/v1/shots/{shot_2_id}",
            json={"hero_take_id": take_2_id},
        )
        assert hero_1.status_code == 200
        assert hero_2.status_code == 200

        timeline_before = await client.get(f"/api/v1/projects/{project_a_id}/timeline")
        assert timeline_before.status_code == 200
        tl_before_data = timeline_before.json()
        assert tl_before_data["project_id"] == project_a_id
        assert [item["shot"]["id"] for item in tl_before_data["shots"]] == [shot_1_id, shot_2_id]
        assert tl_before_data["shots"][0]["hero_take"]["id"] == take_1_id
        assert tl_before_data["shots"][1]["hero_take"]["id"] == take_2_id
        assert tl_before_data["shots"][0]["start_frame_url"] == f"/media/{project_a_id}/{sf_1_id}"
        assert tl_before_data["shots"][1]["start_frame_url"] == f"/media/{project_a_id}/{sf_2_id}"

        reorder_resp = await client.patch(
            f"/api/v1/projects/{project_a_id}/shots/reorder",
            json={"shot_ids": [shot_2_id, shot_1_id]},
        )
        assert reorder_resp.status_code == 200
        reordered_shots = reorder_resp.json()
        assert [s["id"] for s in reordered_shots] == [shot_2_id, shot_1_id]
        assert [s["sort_order"] for s in reordered_shots] == [0, 1]

        timeline_after = await client.get(f"/api/v1/projects/{project_a_id}/timeline")
        assert timeline_after.status_code == 200
        tl_after_data = timeline_after.json()
        assert [item["shot"]["id"] for item in tl_after_data["shots"]] == [shot_2_id, shot_1_id]
        assert tl_after_data["shots"][0]["hero_take"]["id"] == take_2_id
        assert tl_after_data["shots"][1]["hero_take"]["id"] == take_1_id

        export_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/timeline/export",
            json={
                "title": "Director Cut Assembly",
                "fps": 24,
                "include_audio_track": True,
                "clips": [
                    {
                        "shot_id": shot_2_id,
                        "take_id": take_2_id,
                        "trim_in_ms": 200,
                        "trim_out_ms": 1000,
                    },
                    {
                        "shot_id": shot_1_id,
                        "take_id": take_1_id,
                        "trim_in_ms": 100,
                        "trim_out_ms": 900,
                    },
                ],
            },
        )
        assert export_resp.status_code == 201
        export_data = export_resp.json()
        export_asset = export_data["asset"]
        assert export_asset["kind"] == "timeline_export"
        assert export_data["clip_count"] == 2
        assert export_data["has_audio"] is True
        assert 1400 <= int(export_data["total_duration_ms"]) <= 1800
        assert export_data["download_url"] == f"{export_asset['media_url']}?download=1"

        reel_path = project_a_root / export_asset["rel_path"]
        reel_sidecar = reel_path.with_suffix(".json")
        assert await asyncio.to_thread(reel_path.is_file)
        assert await asyncio.to_thread(reel_sidecar.is_file)

        probe = await asyncio.to_thread(ffprobe_inspect, reel_path)
        video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
        audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
        assert len(video_streams) == 1
        assert video_streams[0]["codec_name"] == "h264"
        assert video_streams[0]["pix_fmt"] == "yuv420p"
        assert len(audio_streams) == 1
        assert audio_streams[0]["codec_name"] == "aac"
        assert int(audio_streams[0]["channels"]) == 2

        luma = await verify_video_non_black(reel_path)
        assert luma["non_black"] is True

        reel_bytes = await asyncio.to_thread(reel_path.read_bytes)
        reel_size = len(reel_bytes)
        assert reel_size > 1024

        range_resp = await client.get(
            export_asset["media_url"],
            headers={"Range": "bytes=0-1023"},
        )
        assert range_resp.status_code == 206
        assert range_resp.headers["accept-ranges"] == "bytes"
        assert range_resp.headers["content-length"] == "1024"
        assert range_resp.headers["content-range"] == f"bytes 0-1023/{reel_size}"
        assert range_resp.content == reel_bytes[:1024]

        timeline_with_export = await client.get(f"/api/v1/projects/{project_a_id}/timeline")
        assert timeline_with_export.status_code == 200
        export_ids = [item["id"] for item in timeline_with_export.json()["exports"]]
        assert export_asset["id"] in export_ids

        # Create a shot and completed take in Project B to test cross-project export blocking.
        shot_b_resp = await client.post(
            f"/api/v1/projects/{project_b_id}/shots",
            json={
                "title": "Beta Shot",
                "prompt": "Isolated project B shot",
                "preset_id": "dolly_push_in",
                "params": {"duration_sec": 3, "fps": 16},
            },
        )
        assert shot_b_resp.status_code == 201
        shot_b_id = shot_b_resp.json()["id"]
        render_b = await client.post(f"/api/v1/shots/{shot_b_id}/render", json={"seed": 3201})
        assert render_b.status_code == 202
        take_b = await _poll_take_until_terminal(client, shot_b_id, render_b.json()["id"])
        assert take_b["status"] == "completed"

        cross_proj_export_1 = await client.post(
            f"/api/v1/projects/{project_b_id}/timeline/export",
            json={
                "title": "Illegal Foreign Shot Export",
                "clips": [{"shot_id": shot_1_id, "take_id": take_1_id}],
            },
        )
        assert cross_proj_export_1.status_code in {403, 404}
        assert cross_proj_export_1.status_code == 403
        assert cross_proj_export_1.json()["error_code"] == "OWNERSHIP_MISMATCH"

        cross_proj_export_2 = await client.post(
            f"/api/v1/projects/{project_a_id}/timeline/export",
            json={
                "title": "Illegal Foreign Take Export",
                "clips": [{"shot_id": shot_1_id, "take_id": take_b["id"]}],
            },
        )
        assert cross_proj_export_2.status_code in {403, 404}
        assert cross_proj_export_2.status_code == 403
        assert cross_proj_export_2.json()["error_code"] == "OWNERSHIP_MISMATCH"

        missing_take_export = await client.post(
            f"/api/v1/projects/{project_a_id}/timeline/export",
            json={
                "title": "Missing Take Export",
                "clips": [{"shot_id": shot_1_id, "take_id": "take_nonexistent"}],
            },
        )
        assert missing_take_export.status_code == 404
        assert missing_take_export.json()["error_code"] == "NOT_FOUND"
