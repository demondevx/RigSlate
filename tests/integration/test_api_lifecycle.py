"""End-to-end FastAPI integration tests for RigSlate control plane lifecycle."""

from __future__ import annotations

import asyncio
import io
import json
import socket
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from PIL import Image
from rigslate_server.config import AppConfig
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.main import create_app
from rigslate_server.schemas import SystemStatusOut
from websockets.asyncio.client import connect as ws_connect

TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})


async def _poll_take_until_terminal(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    *,
    timeout_sec: float = 20.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_take: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert resp.status_code == 200
        takes: list[dict[str, Any]] = resp.json()
        for take in takes:
            if take["id"] == take_id:
                last_take = take
                if take["status"] in TERMINAL_TAKE_STATUSES:
                    return take
                break
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"Take {take_id} did not reach a terminal state within {timeout_sec}s; last={last_take}"
    )


async def _wait_for_take_status(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    target_statuses: frozenset[str],
    *,
    timeout_sec: float = 5.0,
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
                    return take
                break
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"Take {take_id} did not enter {target_statuses} within {timeout_sec}s; last={last_take}"
    )


def _verify_jpeg_file(path: Path) -> tuple[str | None, tuple[int, int]]:
    with Image.open(path) as img:
        img.load()
        return img.format, img.size


def _verify_jpeg_bytes(payload: bytes) -> str | None:
    with Image.open(io.BytesIO(payload)) as img:
        img.load()
        return img.format


async def test_system_status_and_csrf_origin_protection(isolated_config: AppConfig) -> None:
    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        health_resp = await client.get("/api/v1/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}
        assert health_resp.headers["x-content-type-options"] == "nosniff"
        assert health_resp.headers["x-frame-options"] == "DENY"
        assert health_resp.headers["referrer-policy"] == "no-referrer"

        status_resp = await client.get("/api/v1/system/status")
        assert status_resp.status_code == 200
        status_data = SystemStatusOut.model_validate(status_resp.json())
        assert status_data.engine.engine_id == "mock"
        assert status_data.engine.connected is True
        assert status_data.hardware.ffmpeg_available is True
        assert status_data.hardware.ffprobe_available is True
        assert status_data.hardware.active_tier == "tier_mid_12g"
        assert status_data.hardware.vram_total_mb == 12288

        blocked_resp = await client.post(
            "/api/v1/projects",
            json={"name": "Cross Origin Attack"},
            headers={"Origin": "https://evil.example"},
        )
        assert blocked_resp.status_code == 403
        assert blocked_resp.json()["error_code"] == "ORIGIN_FORBIDDEN"

        allowed_resp = await client.post(
            "/api/v1/projects",
            json={"name": "Loopback Studio"},
            headers={"Origin": "http://127.0.0.1:8420"},
        )
        assert allowed_resp.status_code == 201
        project_id = allowed_resp.json()["id"]

        blocked_delete = await client.delete(
            f"/api/v1/projects/{project_id}",
            headers={"Origin": "https://evil.example"},
        )
        assert blocked_delete.status_code == 403
        assert blocked_delete.json()["error_code"] == "ORIGIN_FORBIDDEN"


async def test_full_render_lifecycle_range_streaming_and_cross_project_isolation(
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
            json={"name": "Alpha Commercial", "default_aspect_ratio": "16:9", "default_fps": 16},
        )
        assert proj_a_resp.status_code == 201
        project_a = proj_a_resp.json()
        project_a_id = project_a["id"]
        project_a_root = Path(project_a["root_dir"])

        png_bytes = make_png_bytes(width=320, height=180)
        upload_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/assets",
            files={"file": ("opening_frame.png", png_bytes, "image/png")},
            data={"kind": "start_frame"},
        )
        assert upload_resp.status_code == 201
        start_asset = upload_resp.json()
        assert start_asset["kind"] == "start_frame"
        assert start_asset["width"] == 320
        assert start_asset["height"] == 180
        assert start_asset["media_url"] == f"/media/{project_a_id}/{start_asset['id']}"

        shot_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/shots",
            json={
                "title": "Hero Push-In",
                "start_frame_asset_id": start_asset["id"],
                "prompt": "Rainy neon alley reflecting off wet asphalt",
                "preset_id": "dolly_push_in",
                "params": {"duration_sec": 3, "fps": 16, "motion_intensity": 0.9},
            },
        )
        assert shot_resp.status_code == 201
        shot = shot_resp.json()
        shot_id = shot["id"]
        assert shot["preset_id"] == "dolly_push_in"

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 424242},
        )
        assert render_resp.status_code == 202
        queued_take = render_resp.json()
        take_id = queued_take["id"]
        assert queued_take["seed"] == 424242

        completed_take = await _poll_take_until_terminal(client, shot_id, take_id)
        assert completed_take["status"] == "completed"
        assert completed_take["seed"] == 424242
        assert completed_take["asset_id"] is not None
        assert completed_take["media_url"] == f"/media/{project_a_id}/{completed_take['asset_id']}"
        assert completed_take["thumbnail_url"] == f"/media/{project_a_id}/takes/{take_id}/thumbnail"
        assert completed_take["render_duration_ms"] is not None
        assert completed_take["peak_vram_mb"] is not None and completed_take["peak_vram_mb"] > 0

        mp4_path = project_a_root / "takes" / f"{take_id}.mp4"
        poster_path = project_a_root / "takes" / f"{take_id}.jpg"
        sidecar_path = project_a_root / "takes" / f"{take_id}.json"

        assert mp4_path.is_file()
        assert poster_path.is_file()
        assert sidecar_path.is_file()

        probe = await asyncio.to_thread(ffprobe_inspect, mp4_path)
        video_streams = [
            stream for stream in probe.get("streams", []) if stream.get("codec_type") == "video"
        ]
        assert len(video_streams) == 1
        assert video_streams[0]["codec_name"] == "h264"
        assert video_streams[0]["pix_fmt"] == "yuv420p"

        poster_fmt, poster_size = await asyncio.to_thread(_verify_jpeg_file, poster_path)
        assert poster_fmt == "JPEG"
        assert poster_size[0] > 0 and poster_size[1] > 0

        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["take_id"] == take_id
        assert sidecar["preset_id"] == "dolly_push_in"
        assert sidecar["seed"] == completed_take["seed"] == 424242
        assert sidecar["workflow_hash"] == completed_take["workflow_hash"]

        mp4_bytes = await asyncio.to_thread(mp4_path.read_bytes)
        mp4_size = len(mp4_bytes)
        assert mp4_size > 512

        range_resp = await client.get(
            f"/media/{project_a_id}/{completed_take['asset_id']}",
            headers={"Range": "bytes=0-511"},
        )
        assert range_resp.status_code == 206
        assert range_resp.headers["accept-ranges"] == "bytes"
        assert range_resp.headers["content-length"] == "512"
        assert range_resp.headers["content-range"] == f"bytes 0-511/{mp4_size}"
        assert len(range_resp.content) == 512
        assert range_resp.content == mp4_bytes[:512]

        thumb_resp = await client.get(f"/media/{project_a_id}/takes/{take_id}/thumbnail")
        assert thumb_resp.status_code == 200
        assert thumb_resp.headers["content-type"].startswith("image/jpeg")
        assert await asyncio.to_thread(_verify_jpeg_bytes, thumb_resp.content) == "JPEG"

        proj_b_resp = await client.post("/api/v1/projects", json={"name": "Beta Commercial"})
        assert proj_b_resp.status_code == 201
        project_b_id = proj_b_resp.json()["id"]

        cross_media_resp = await client.get(f"/media/{project_b_id}/{completed_take['asset_id']}")
        assert cross_media_resp.status_code in {403, 404}
        assert cross_media_resp.status_code == 403
        assert cross_media_resp.json()["error_code"] == "OWNERSHIP_MISMATCH"

        missing_media_resp = await client.get(f"/media/{project_b_id}/asset_nonexistent")
        assert missing_media_resp.status_code == 404

        cancel_completed = await client.post(f"/api/v1/takes/{take_id}/cancel")
        assert cancel_completed.status_code == 409
        assert cancel_completed.json()["error_code"] == "CONFLICT"


async def test_simulated_cuda_oom_calls_free_memory_and_populates_fallback(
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
        adapter = app.state.rigslate.adapter
        assert isinstance(adapter, MockEngineAdapter)
        assert adapter.free_memory_calls == 0

        proj_resp = await client.post("/api/v1/projects", json={"name": "OOM Recovery Project"})
        assert proj_resp.status_code == 201
        project_id = proj_resp.json()["id"]

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Heavy 720p Shot",
                "prompt": "Volumetric warehouse rays",
                "preset_id": "dolly_push_in",
                "params": {"simulate_oom": True},
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 9001, "tier_override": "tier_std_16g"},
        )
        assert render_resp.status_code == 202
        take_id = render_resp.json()["id"]

        failed_take = await _poll_take_until_terminal(client, shot_id, take_id)
        assert failed_take["status"] == "failed"
        assert failed_take["error_code"] == "CUDA_OOM"
        assert failed_take["error_message"] is not None
        assert "memory" in failed_take["error_message"].lower()
        assert adapter.free_memory_calls == 1

        fallback = failed_take["suggested_fallback"]
        assert isinstance(fallback, dict)
        assert fallback["tier_profile"] == "tier_mid_12g"
        assert fallback["width"] == 832
        assert fallback["height"] == 480
        assert fallback["tiled_vae_decode"] is True
        assert fallback["label"]
        assert fallback["reason"]


class _SignalingServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.started_event = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.started_event.set()


async def test_websocket_events_receives_initial_health_state_changes_and_progress(
    isolated_config: AppConfig,
) -> None:
    app = create_app(config=isolated_config)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.listen(128)
    sock.setblocking(False)

    server = _SignalingServer(
        uvicorn.Config(
            app=app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            access_log=False,
        )
    )
    server_task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        async with asyncio.timeout(5.0):
            await server.started_event.wait()

        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            proj_resp = await client.post("/api/v1/projects", json={"name": "Telemetry Project"})
            assert proj_resp.status_code == 201
            project_id = proj_resp.json()["id"]

            shot_resp = await client.post(
                f"/api/v1/projects/{project_id}/shots",
                json={
                    "title": "WS Stream Shot",
                    "prompt": "City skyline timelapse",
                    "preset_id": "dolly_push_in",
                    "params": {"duration_sec": 3, "fps": 16},
                },
            )
            assert shot_resp.status_code == 201
            shot_id = shot_resp.json()["id"]

            async with ws_connect(f"ws://127.0.0.1:{port}/ws/events") as ws:
                initial = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                assert initial["type"] == "engine.health"
                assert initial["payload"]["connected"] is True
                assert initial["payload"]["vram_total_mb"] > 0

                await ws.send("ping")
                pong = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                assert pong == {"type": "pong", "payload": {}}

                render_resp = await client.post(
                    f"/api/v1/shots/{shot_id}/render",
                    json={"seed": 5150},
                )
                assert render_resp.status_code == 202
                take_id = render_resp.json()["id"]

                state_statuses: list[str] = []
                progress_events: list[dict[str, Any]] = []
                reached_completed = False

                async with asyncio.timeout(20.0):
                    for _ in range(200):
                        envelope = json.loads(await ws.recv())
                        event_type = envelope.get("type")
                        payload = envelope.get("payload", {})
                        if payload.get("take_id") != take_id:
                            continue
                        if event_type == "job.state_changed":
                            status_val = str(payload["status"])
                            state_statuses.append(status_val)
                            if status_val == "completed":
                                reached_completed = True
                                break
                        elif event_type == "job.progress":
                            progress_events.append(payload)

                assert reached_completed is True
                assert "queued" in state_statuses
                assert "running" in state_statuses
                assert "completed" in state_statuses
                assert len(progress_events) > 0
                sampling_steps = [
                    int(ev["step"])
                    for ev in progress_events
                    if ev.get("stage") == "sampling" and int(ev.get("step", 0)) > 0
                ]
                assert sampling_steps == list(range(1, 11))
    finally:
        server.should_exit = True
        await server_task
        sock.close()


async def test_cancel_take_flow_cancels_queued_and_active_takes(
    make_config: Callable[..., AppConfig],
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
        adapter = app.state.rigslate.adapter
        assert isinstance(adapter, MockEngineAdapter)

        proj_resp = await client.post("/api/v1/projects", json={"name": "Cancel Flow Project"})
        assert proj_resp.status_code == 201
        project_id = proj_resp.json()["id"]

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Cancel Target Shot",
                "prompt": "Slow crane ascent over forest",
                "preset_id": "dolly_push_in",
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        first_render = await client.post(f"/api/v1/shots/{shot_id}/render", json={"seed": 111})
        assert first_render.status_code == 202
        take_one_id = first_render.json()["id"]

        second_render = await client.post(f"/api/v1/shots/{shot_id}/render", json={"seed": 222})
        assert second_render.status_code == 202
        take_two_id = second_render.json()["id"]

        await _wait_for_take_status(
            client,
            shot_id,
            take_one_id,
            frozenset({"running"}),
        )

        cancel_queued = await client.post(f"/api/v1/takes/{take_two_id}/cancel")
        assert cancel_queued.status_code == 200
        assert cancel_queued.json()["status"] == "cancelled"

        cancel_active = await client.post(f"/api/v1/takes/{take_one_id}/cancel")
        assert cancel_active.status_code == 200
        assert cancel_active.json()["status"] == "cancelled"
        assert adapter.interrupt_calls >= 1

        await asyncio.sleep(0.2)

        takes_resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert takes_resp.status_code == 200
        takes_by_id = {item["id"]: item for item in takes_resp.json()}
        assert takes_by_id[take_one_id]["status"] == "cancelled"
        assert takes_by_id[take_two_id]["status"] == "cancelled"
        assert takes_by_id[take_one_id]["completed_at"] is not None
        assert takes_by_id[take_two_id]["completed_at"] is not None

        queue_resp = await client.get("/api/v1/queue")
        assert queue_resp.status_code == 200
        assert queue_resp.json() == {"active": None, "pending": []}
