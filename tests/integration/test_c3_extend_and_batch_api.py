"""Integration tests for take extension, batch render-all, auto-extend chains, and audio export."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from rigslate_server.config import AppConfig
from rigslate_server.main import create_app
from rigslate_server.media.ffmpeg import detect_audio_volume

_TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})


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
        f"Take {take_id} did not reach a terminal state within {timeout_sec}s; last={last_take}"
    )


async def _wait_for_take_status(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    target_statuses: frozenset[str],
    *,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_take: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert resp.status_code == 200
        for take in resp.json():
            if take["id"] == take_id:
                last_take = take
                if take["status"] in target_statuses:
                    return dict(take)
                break
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"Take {take_id} did not enter {target_statuses} within {timeout_sec}s; last={last_take}"
    )


async def _upload_start_frame(
    client: httpx.AsyncClient,
    project_id: str,
    make_png_bytes: Callable[..., bytes],
    *,
    filename: str = "opening.png",
    color: tuple[int, int, int] = (44, 92, 156),
) -> dict[str, Any]:
    resp = await client.post(
        f"/api/v1/projects/{project_id}/assets",
        files={"file": (filename, make_png_bytes(width=320, height=180, color=color), "image/png")},
        data={"kind": "start_frame"},
    )
    assert resp.status_code == 201
    return dict(resp.json())


def _verify_png_file_sync(path: Path) -> tuple[str | None, tuple[int, int]]:
    with Image.open(path) as img:
        img.load()
        return img.format, img.size


@pytest.mark.asyncio
async def test_extend_take_manual_and_auto_render_with_audio_override(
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
        proj_resp = await client.post("/api/v1/projects", json={"name": "Extend Flow Studio"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        start_asset = await _upload_start_frame(client, project_id, make_png_bytes)

        parent_shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Neon Alley Tracking",
                "start_frame_asset_id": start_asset["id"],
                "prompt": "Rainy neon alley reflecting off wet asphalt",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "audio_mode": "mmaudio",
                    "audio_prompt": "rain footsteps",
                    "crop_box": {"x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8},
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert parent_shot_resp.status_code == 201
        parent_shot = parent_shot_resp.json()
        parent_shot_id = parent_shot["id"]

        trailing_shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Trailing Cutaway",
                "start_frame_asset_id": start_asset["id"],
                "prompt": "Distant rooftop neon sign in mist",
                "preset_id": "dolly_push_in",
            },
        )
        assert trailing_shot_resp.status_code == 201
        trailing_shot_id = trailing_shot_resp.json()["id"]

        render_resp = await client.post(
            f"/api/v1/shots/{parent_shot_id}/render",
            json={"seed": 4101},
        )
        assert render_resp.status_code == 202
        parent_take_id = render_resp.json()["id"]

        parent_take = await _poll_take_until_terminal(client, parent_shot_id, parent_take_id)
        assert parent_take["status"] == "completed"
        assert parent_take["has_audio"] is True
        assert parent_take["audio_mean_volume_db"] is not None
        assert float(parent_take["audio_mean_volume_db"]) > -60.0

        manual_resp = await client.post(
            f"/api/v1/takes/{parent_take_id}/extend",
            json={"auto_render": False},
        )
        assert manual_resp.status_code == 201
        manual_body = manual_resp.json()
        assert manual_body["source_take_id"] == parent_take_id
        assert manual_body["queued_take"] is None

        extracted_asset = manual_body["extracted_frame_asset"]
        assert extracted_asset["kind"] == "start_frame"
        extracted_path = project_root / extracted_asset["rel_path"]
        assert await asyncio.to_thread(extracted_path.is_file)
        png_fmt, png_size = await asyncio.to_thread(_verify_png_file_sync, extracted_path)
        assert png_fmt == "PNG"
        assert png_size[0] > 0 and png_size[1] > 0

        child_shot = manual_body["shot"]
        assert child_shot["parent_shot_id"] == parent_shot_id
        assert child_shot["parent_take_id"] == parent_take_id
        assert child_shot["title"].endswith("(Part 2)")
        assert child_shot["sort_order"] == int(parent_shot["sort_order"]) + 1
        assert child_shot["start_frame_asset_id"] == extracted_asset["id"]
        assert child_shot["params"]["audio_mode"] == "mmaudio"
        assert child_shot["params"]["audio_prompt"] == "rain footsteps"
        assert child_shot["params"]["crop_box"] is None
        assert child_shot["params"]["seed"] is None

        shots_after_manual = (await client.get(f"/api/v1/projects/{project_id}/shots")).json()
        by_id = {item["id"]: item for item in shots_after_manual}
        assert by_id[trailing_shot_id]["sort_order"] == int(parent_shot["sort_order"]) + 2

        auto_resp = await client.post(
            f"/api/v1/takes/{parent_take_id}/extend",
            json={"auto_render": True, "audio_mode": "off"},
        )
        assert auto_resp.status_code == 201
        auto_body = auto_resp.json()
        auto_shot = auto_body["shot"]
        assert auto_shot["params"]["audio_mode"] == "off"
        assert auto_shot["params"]["enable_audio"] is False

        queued_take = auto_body["queued_take"]
        assert queued_take is not None
        assert queued_take["status"] == "queued"
        assert isinstance(queued_take["chain_group_id"], str)
        assert queued_take["chain_group_id"].strip() != ""
        assert int(queued_take["chain_index"]) >= 1

        completed_child = await _poll_take_until_terminal(
            client,
            auto_shot["id"],
            queued_take["id"],
        )
        assert completed_child["status"] == "completed"
        assert completed_child["has_audio"] is False
        assert completed_child["audio_mean_volume_db"] is None

        child_mp4 = project_root / "takes" / f"{queued_take['id']}.mp4"
        child_audio = await detect_audio_volume(child_mp4)
        assert child_audio["has_audio"] is False
        assert child_audio["audible"] is False

        bad_preset_resp = await client.post(
            f"/api/v1/takes/{parent_take_id}/extend",
            json={"preset_id": "nonexistent_camera_preset"},
        )
        assert bad_preset_resp.status_code == 400
        assert bad_preset_resp.json()["error_code"] == "INVALID_PRESET"

        missing_take_resp = await client.post(
            "/api/v1/takes/take_nonexistent_999/extend",
            json={"auto_render": False},
        )
        assert missing_take_resp.status_code == 404
        assert missing_take_resp.json()["error_code"] == "NOT_FOUND"


@pytest.mark.asyncio
async def test_extend_take_rejects_queued_and_failed_takes_with_conflict(
    make_config: Callable[..., AppConfig],
    make_png_bytes: Callable[..., bytes],
) -> None:
    slow_config = make_config(mock_step_delay_sec=0.15)
    app = create_app(config=slow_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "Extend Conflict Project"})
        assert proj_resp.status_code == 201
        project_id = proj_resp.json()["id"]
        start_asset = await _upload_start_frame(client, project_id, make_png_bytes)

        normal_shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Active Queue Shot",
                "start_frame_asset_id": start_asset["id"],
                "prompt": "Slow dolly across rainy street",
                "preset_id": "dolly_push_in",
                "params": {"duration_sec": 3, "fps": 16},
            },
        )
        assert normal_shot_resp.status_code == 201
        normal_shot_id = normal_shot_resp.json()["id"]

        oom_shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "OOM Failure Shot",
                "start_frame_asset_id": start_asset["id"],
                "prompt": "Volumetric cathedral hall",
                "preset_id": "dolly_push_in",
                "params": {"simulate_oom": True, "duration_sec": 3, "fps": 16},
            },
        )
        assert oom_shot_resp.status_code == 201
        oom_shot_id = oom_shot_resp.json()["id"]

        first_render = await client.post(
            f"/api/v1/shots/{normal_shot_id}/render",
            json={"seed": 101},
        )
        assert first_render.status_code == 202
        take_running_id = first_render.json()["id"]

        second_render = await client.post(
            f"/api/v1/shots/{normal_shot_id}/render",
            json={"seed": 102},
        )
        assert second_render.status_code == 202
        take_queued_id = second_render.json()["id"]

        await _wait_for_take_status(
            client,
            normal_shot_id,
            take_running_id,
            frozenset({"running"}),
        )

        queued_extend_resp = await client.post(
            f"/api/v1/takes/{take_queued_id}/extend",
            json={"auto_render": False},
        )
        assert queued_extend_resp.status_code == 409
        assert queued_extend_resp.json()["error_code"] == "CONFLICT"

        assert (await client.post(f"/api/v1/takes/{take_queued_id}/cancel")).status_code == 200
        assert (await client.post(f"/api/v1/takes/{take_running_id}/cancel")).status_code == 200
        await _poll_take_until_terminal(client, normal_shot_id, take_running_id)

        oom_render = await client.post(
            f"/api/v1/shots/{oom_shot_id}/render",
            json={"seed": 103, "tier_override": "tier_std_16g"},
        )
        assert oom_render.status_code == 202
        oom_take_id = oom_render.json()["id"]

        failed_take = await _poll_take_until_terminal(client, oom_shot_id, oom_take_id)
        assert failed_take["status"] == "failed"
        assert failed_take["error_code"] == "CUDA_OOM"

        failed_extend_resp = await client.post(
            f"/api/v1/takes/{oom_take_id}/extend",
            json={"auto_render": False},
        )
        assert failed_extend_resp.status_code == 409
        assert failed_extend_resp.json()["error_code"] == "CONFLICT"


@pytest.mark.asyncio
async def test_batch_render_all_filtering_idempotency_and_validation(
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
        proj_a_resp = await client.post("/api/v1/projects", json={"name": "Batch Primary Project"})
        assert proj_a_resp.status_code == 201
        project_a_id = proj_a_resp.json()["id"]
        start_asset = await _upload_start_frame(client, project_a_id, make_png_bytes)

        hero_shot = (
            await client.post(
                f"/api/v1/projects/{project_a_id}/shots",
                json={
                    "title": "Completed Hero Shot",
                    "start_frame_asset_id": start_asset["id"],
                    "prompt": "Opening establishing shot",
                    "preset_id": "dolly_push_in",
                    "params": {"duration_sec": 3, "fps": 16},
                },
            )
        ).json()
        hero_take_id = (
            await client.post(f"/api/v1/shots/{hero_shot['id']}/render", json={"seed": 2001})
        ).json()["id"]
        completed_hero = await _poll_take_until_terminal(client, hero_shot["id"], hero_take_id)
        assert completed_hero["status"] == "completed"

        patch_hero = await client.patch(
            f"/api/v1/shots/{hero_shot['id']}",
            json={"hero_take_id": hero_take_id},
        )
        assert patch_hero.status_code == 200
        assert patch_hero.json()["hero_take_id"] == hero_take_id

        eligible_shot = (
            await client.post(
                f"/api/v1/projects/{project_a_id}/shots",
                json={
                    "title": "Eligible Unrendered Shot",
                    "start_frame_asset_id": start_asset["id"],
                    "prompt": "Slow pan across misty harbor",
                    "preset_id": "dolly_push_in",
                    "params": {"duration_sec": 3, "fps": 16, "audio_mode": "off"},
                },
            )
        ).json()

        missing_frame_shot = (
            await client.post(
                f"/api/v1/projects/{project_a_id}/shots",
                json={
                    "title": "Missing Start Frame Shot",
                    "prompt": "Empty plate without keyframe",
                    "preset_id": "dolly_push_in",
                    "params": {"engine_backend": "wan22_i2v", "duration_sec": 3, "fps": 16},
                },
            )
        ).json()

        missing_source_video_shot = (
            await client.post(
                f"/api/v1/projects/{project_a_id}/shots",
                json={
                    "title": "Missing Source Video Shot",
                    "prompt": "Re-camera shot without source clip",
                    "preset_id": "dolly_push_in",
                    "params": {"engine_backend": "recammaster_v2v", "duration_sec": 3, "fps": 16},
                },
            )
        ).json()

        invalid_audio_shot = (
            await client.post(
                f"/api/v1/projects/{project_a_id}/shots",
                json={
                    "title": "Invalid Audio Mode Shot",
                    "start_frame_asset_id": start_asset["id"],
                    "prompt": "Wan 2.1 configured with LTX native audio",
                    "preset_id": "dolly_push_in",
                    "params": {
                        "engine_backend": "wan21_i2v",
                        "audio_mode": "ltx_native",
                        "duration_sec": 3,
                        "fps": 16,
                    },
                },
            )
        ).json()

        first_batch_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/render-all",
            json={"only_missing_hero": True},
        )
        assert first_batch_resp.status_code == 202
        first_batch = first_batch_resp.json()
        assert first_batch["project_id"] == project_a_id
        assert first_batch["queued_count"] == 1
        assert len(first_batch["queued_takes"]) == 1
        queued_eligible_take = first_batch["queued_takes"][0]
        assert queued_eligible_take["shot_id"] == eligible_shot["id"]
        assert first_batch["skipped_count"] == 4

        skipped_reasons = {item["shot_id"]: item["reason"] for item in first_batch["skipped_shots"]}
        assert skipped_reasons == {
            hero_shot["id"]: "has_hero_take",
            missing_frame_shot["id"]: "missing_start_frame",
            missing_source_video_shot["id"]: "missing_source_video",
            invalid_audio_shot["id"]: "invalid_audio_mode",
        }

        completed_eligible = await _poll_take_until_terminal(
            client,
            eligible_shot["id"],
            queued_eligible_take["id"],
        )
        assert completed_eligible["status"] == "completed"

        patch_eligible = await client.patch(
            f"/api/v1/shots/{eligible_shot['id']}",
            json={"hero_take_id": queued_eligible_take["id"]},
        )
        assert patch_eligible.status_code == 200

        second_batch_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/render-all",
            json={"only_missing_hero": True},
        )
        assert second_batch_resp.status_code == 200
        second_batch = second_batch_resp.json()
        assert second_batch["queued_count"] == 0
        assert second_batch["queued_takes"] == []
        assert second_batch["skipped_count"] == 5

        hero_only_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/render-all",
            json={"shot_ids": [hero_shot["id"]], "only_missing_hero": True},
        )
        assert hero_only_resp.status_code == 200
        assert hero_only_resp.json()["queued_count"] == 0
        assert hero_only_resp.json()["skipped_shots"][0]["reason"] == "has_hero_take"

        too_many_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/render-all",
            json={"shot_ids": [f"shot_{idx:03d}" for idx in range(101)]},
        )
        assert too_many_resp.status_code in {400, 422}
        assert too_many_resp.status_code == 400
        assert too_many_resp.json()["error_code"] == "VALIDATION_ERROR"

        proj_b_resp = await client.post("/api/v1/projects", json={"name": "Batch Foreign Project"})
        assert proj_b_resp.status_code == 201
        project_b_id = proj_b_resp.json()["id"]
        foreign_shot = (
            await client.post(
                f"/api/v1/projects/{project_b_id}/shots",
                json={
                    "title": "Foreign Project Shot",
                    "prompt": "Belongs to project B",
                    "preset_id": "dolly_push_in",
                },
            )
        ).json()

        foreign_batch_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/render-all",
            json={"shot_ids": [foreign_shot["id"]]},
        )
        assert foreign_batch_resp.status_code == 403
        assert foreign_batch_resp.json()["error_code"] == "OWNERSHIP_MISMATCH"


@pytest.mark.asyncio
async def test_unattended_auto_extend_chains_three_audible_segments(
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
        proj_resp = await client.post("/api/v1/projects", json={"name": "Auto Extend Chain"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])
        start_asset = await _upload_start_frame(client, project_id, make_png_bytes)

        root_shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Ocean Cliff Dolly",
                "start_frame_asset_id": start_asset["id"],
                "prompt": "Coastal twilight waves breaking beneath cliff lighthouse",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "audio_mode": "mmaudio",
                    "audio_prompt": "ocean waves crashing against rocky shoreline",
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert root_shot_resp.status_code == 201
        root_shot_id = root_shot_resp.json()["id"]

        render_resp = await client.post(
            f"/api/v1/shots/{root_shot_id}/render",
            json={"seed": 3100, "auto_extend_count": 2},
        )
        assert render_resp.status_code == 202
        root_take = render_resp.json()
        assert root_take["chain_group_id"] is not None
        assert root_take["chain_index"] == 0

        deadline = time.monotonic() + 60.0
        chained_shots: list[dict[str, Any]] = []
        chained_takes: list[dict[str, Any]] = []

        while time.monotonic() < deadline:
            shots_resp = await client.get(f"/api/v1/projects/{project_id}/shots")
            assert shots_resp.status_code == 200
            chained_shots = list(shots_resp.json())
            if len(chained_shots) == 3:
                collected: list[dict[str, Any]] = []
                all_completed = True
                for shot in chained_shots:
                    takes_resp = await client.get(f"/api/v1/shots/{shot['id']}/takes")
                    assert takes_resp.status_code == 200
                    shot_takes = list(takes_resp.json())
                    if not shot_takes or shot_takes[0]["status"] != "completed":
                        all_completed = False
                        break
                    collected.append(shot_takes[0])
                if all_completed:
                    chained_takes = collected
                    break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError(
                f"Auto-extend chain did not finish 3 segments within 60s; "
                f"shots={len(chained_shots)}"
            )

        await asyncio.sleep(0.15)
        final_shots = (await client.get(f"/api/v1/projects/{project_id}/shots")).json()
        assert len(final_shots) == 3
        assert [item["title"] for item in final_shots] == [
            "Ocean Cliff Dolly",
            "Ocean Cliff Dolly (Part 2)",
            "Ocean Cliff Dolly (Part 3)",
        ]
        assert [item["sort_order"] for item in final_shots] == [0, 1, 2]

        assert final_shots[0]["parent_shot_id"] is None
        assert final_shots[0]["parent_take_id"] is None
        assert final_shots[1]["parent_shot_id"] == final_shots[0]["id"]
        assert final_shots[1]["parent_take_id"] == chained_takes[0]["id"]
        assert final_shots[2]["parent_shot_id"] == final_shots[1]["id"]
        assert final_shots[2]["parent_take_id"] == chained_takes[1]["id"]

        chain_groups = {take["chain_group_id"] for take in chained_takes}
        assert len(chain_groups) == 1
        assert next(iter(chain_groups)) == root_take["chain_group_id"]
        assert [int(take["chain_index"]) for take in chained_takes] == [0, 1, 2]

        for take in chained_takes:
            assert take["status"] == "completed"
            assert take["has_audio"] is True
            assert take["audio_mean_volume_db"] is not None
            assert float(take["audio_mean_volume_db"]) > -60.0
            mp4_path = project_root / "takes" / f"{take['id']}.mp4"
            assert await asyncio.to_thread(mp4_path.is_file)

        queue_state = (await client.get("/api/v1/queue")).json()
        assert queue_state == {"active": None, "pending": []}


@pytest.mark.asyncio
async def test_auto_extend_halts_on_oom_and_cancellation_creating_zero_children(
    make_config: Callable[..., AppConfig],
    make_png_bytes: Callable[..., bytes],
) -> None:
    oom_config = make_config(mock_step_delay_sec=0.01)
    oom_app = create_app(config=oom_config)
    async with (
        oom_app.router.lifespan_context(oom_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=oom_app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "OOM Chain Halt"})
        assert proj_resp.status_code == 201
        project_id = proj_resp.json()["id"]
        start_asset = await _upload_start_frame(client, project_id, make_png_bytes)

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "OOM Root Segment",
                "start_frame_asset_id": start_asset["id"],
                "prompt": "Heavy scene triggering simulated VRAM exhaustion",
                "preset_id": "dolly_push_in",
                "params": {
                    "simulate_oom": True,
                    "audio_mode": "mmaudio",
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 3201, "auto_extend_count": 2, "tier_override": "tier_std_16g"},
        )
        assert render_resp.status_code == 202
        take_id = render_resp.json()["id"]

        failed_take = await _poll_take_until_terminal(client, shot_id, take_id)
        assert failed_take["status"] == "failed"
        assert failed_take["error_code"] == "CUDA_OOM"

        await asyncio.sleep(0.15)
        shots = (await client.get(f"/api/v1/projects/{project_id}/shots")).json()
        assert len(shots) == 1
        assert shots[0]["id"] == shot_id
        assert (await client.get("/api/v1/queue")).json() == {"active": None, "pending": []}

    cancel_config = make_config(mock_step_delay_sec=0.12)
    cancel_app = create_app(config=cancel_config)
    async with (
        cancel_app.router.lifespan_context(cancel_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=cancel_app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "Cancel Chain Halt"})
        assert proj_resp.status_code == 201
        project_id = proj_resp.json()["id"]
        start_asset = await _upload_start_frame(client, project_id, make_png_bytes)

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Cancel Root Segment",
                "start_frame_asset_id": start_asset["id"],
                "prompt": "Slow crane climb cancelled mid-render",
                "preset_id": "dolly_push_in",
                "params": {"audio_mode": "mmaudio", "duration_sec": 3, "fps": 16},
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 3202, "auto_extend_count": 2},
        )
        assert render_resp.status_code == 202
        take_id = render_resp.json()["id"]

        await _wait_for_take_status(client, shot_id, take_id, frozenset({"running"}))
        cancel_resp = await client.post(f"/api/v1/takes/{take_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "cancelled"

        await asyncio.sleep(0.25)
        shots = (await client.get(f"/api/v1/projects/{project_id}/shots")).json()
        assert len(shots) == 1
        assert shots[0]["id"] == shot_id
        assert (await client.get("/api/v1/queue")).json() == {"active": None, "pending": []}


@pytest.mark.asyncio
async def test_timeline_export_with_preserved_audio_crossfade_and_validation(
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
        proj_resp = await client.post("/api/v1/projects", json={"name": "Timeline Audio Export"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])
        start_asset = await _upload_start_frame(client, project_id, make_png_bytes)

        audible_shot = (
            await client.post(
                f"/api/v1/projects/{project_id}/shots",
                json={
                    "title": "Audible Rain Shot",
                    "start_frame_asset_id": start_asset["id"],
                    "prompt": "Rainy city corner at midnight",
                    "preset_id": "dolly_push_in",
                    "params": {
                        "engine_backend": "wan22_i2v",
                        "audio_mode": "mmaudio",
                        "audio_prompt": "raindrops on umbrellas and wet street traffic",
                        "duration_sec": 3,
                        "fps": 16,
                    },
                },
            )
        ).json()

        silent_shot = (
            await client.post(
                f"/api/v1/projects/{project_id}/shots",
                json={
                    "title": "Silent Cutaway Shot",
                    "start_frame_asset_id": start_asset["id"],
                    "prompt": "Quiet studio marble bust",
                    "preset_id": "dolly_push_in",
                    "params": {
                        "engine_backend": "wan22_i2v",
                        "audio_mode": "off",
                        "enable_audio": False,
                        "duration_sec": 3,
                        "fps": 16,
                    },
                },
            )
        ).json()

        audible_take_id = (
            await client.post(f"/api/v1/shots/{audible_shot['id']}/render", json={"seed": 5001})
        ).json()["id"]
        silent_take_id = (
            await client.post(f"/api/v1/shots/{silent_shot['id']}/render", json={"seed": 5002})
        ).json()["id"]

        audible_done = await _poll_take_until_terminal(client, audible_shot["id"], audible_take_id)
        silent_done = await _poll_take_until_terminal(client, silent_shot["id"], silent_take_id)
        assert audible_done["status"] == "completed"
        assert audible_done["has_audio"] is True
        assert audible_done["audio_mean_volume_db"] is not None
        assert float(audible_done["audio_mean_volume_db"]) > -60.0
        assert silent_done["status"] == "completed"
        assert silent_done["has_audio"] is False

        export_resp = await client.post(
            f"/api/v1/projects/{project_id}/timeline/export",
            json={
                "clips": [
                    {"shot_id": audible_shot["id"], "take_id": audible_take_id},
                    {"shot_id": silent_shot["id"], "take_id": silent_take_id},
                ],
                "title": "Mixed Audio Cut",
                "fps": 24,
                "include_audio_track": True,
                "preserve_clip_audio": True,
                "audio_crossfade_ms": 150,
            },
        )
        assert export_resp.status_code in {200, 201}
        assert export_resp.status_code == 201
        export_body = export_resp.json()
        assert export_body["clip_count"] == 2
        assert export_body["has_audio"] is True
        assert export_body["audio_crossfade_ms"] == 150
        assert export_body["audible_clip_count"] == 1
        assert export_body["audio_mean_volume_db"] is not None
        assert float(export_body["audio_mean_volume_db"]) > -60.0

        exported_mp4 = project_root / export_body["asset"]["rel_path"]
        assert await asyncio.to_thread(exported_mp4.is_file)

        audio_vol = await detect_audio_volume(exported_mp4)
        assert audio_vol["has_audio"] is True
        assert audio_vol["audible"] is True
        assert audio_vol["codec_name"] == "aac"
        assert audio_vol["mean_volume_db"] is not None
        assert float(audio_vol["mean_volume_db"]) > -60.0

        sidecar_path = exported_mp4.with_suffix(".json")
        assert await asyncio.to_thread(sidecar_path.is_file)
        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["has_audio"] is True
        assert sidecar["preserve_clip_audio"] is True
        assert sidecar["audio_crossfade_ms"] == 150
        assert sidecar["audible_clip_count"] == 1
        assert float(sidecar["audio_mean_volume_db"]) > -60.0

        invalid_xfade_resp = await client.post(
            f"/api/v1/projects/{project_id}/timeline/export",
            json={
                "clips": [
                    {"shot_id": audible_shot["id"], "take_id": audible_take_id},
                    {"shot_id": silent_shot["id"], "take_id": silent_take_id},
                ],
                "title": "Bad Crossfade Cut",
                "fps": 24,
                "include_audio_track": True,
                "preserve_clip_audio": True,
                "audio_crossfade_ms": 99,
            },
        )
        assert invalid_xfade_resp.status_code in {400, 422}
        assert invalid_xfade_resp.status_code == 422
