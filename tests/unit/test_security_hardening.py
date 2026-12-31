"""Security hardening regression tests covering LAN config, WS CSWSH, redirects, and ownership."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import socket
from pathlib import Path

import httpx
import pytest
import uvicorn
from PIL import Image
from rigslate_server.config import AppConfig
from rigslate_server.db.database import Database
from rigslate_server.db.repositories import Repository
from rigslate_server.engines.comfyui_adapter import ComfyUIAdapter
from rigslate_server.errors import RigSlateError
from rigslate_server.main import create_app
from rigslate_server.models.downloader import ModelManager
from rigslate_server.models.registry import ModelRegistry
from rigslate_server.supervisor.comfyui_supervisor import ComfyUISupervisor
from rigslate_server.ws_hub import EventHub
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import InvalidStatus


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (40, 80, 120)).save(buf, format="PNG")
    return buf.getvalue()


class _SignalingServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.started_event = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.started_event.set()


def test_app_config_and_supervisor_honor_docker_lan_engine_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIGSLATE_HOME_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("RIGSLATE_ENGINE", "comfyui")
    monkeypatch.setenv("RIGSLATE_ENGINE_URL", "http://engine:8188")
    monkeypatch.setenv("RIGSLATE_ALLOW_LAN_ENGINE", "1")
    monkeypatch.setenv("RIGSLATE_MANAGED_ENGINE", "0")

    cfg = AppConfig()
    assert cfg.allow_lan_engine is True
    assert cfg.engine_url == "http://engine:8188"

    settings = cfg.load_persisted_settings()
    assert settings.allow_lan_engine is True
    assert settings.engine_url == "http://engine:8188"

    supervisor = ComfyUISupervisor.from_config(cfg, settings=settings)
    assert supervisor.engine_url == "http://engine:8188"

    adapter = ComfyUIAdapter(
        base_url=settings.engine_url,
        allow_lan=settings.allow_lan_engine,
    )
    assert adapter.base_url == "http://engine:8188"

    # Existing config.json with allow_lan_engine=False must still honor explicit env override.
    cfg.save_persisted_settings(
        settings.model_copy(
            update={"allow_lan_engine": False, "engine_url": "http://127.0.0.1:8188"}
        )
    )
    reloaded = cfg.load_persisted_settings()
    assert reloaded.allow_lan_engine is True
    assert reloaded.engine_url == "http://engine:8188"


async def test_websocket_events_rejects_cross_origin_and_allows_loopback(tmp_path: Path) -> None:
    config = AppConfig(home_dir=tmp_path / "home", engine="mock", mock_step_delay_sec=0.01)
    app = create_app(config)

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

        with pytest.raises(InvalidStatus) as evil_exc:
            async with ws_connect(
                f"ws://127.0.0.1:{port}/ws/events",
                origin="https://evil.example",
            ):
                pass
        assert evil_exc.value.response.status_code == 403

        with pytest.raises(InvalidStatus) as null_exc:
            async with ws_connect(
                f"ws://127.0.0.1:{port}/ws/events",
                origin="null",
            ):
                pass
        assert null_exc.value.response.status_code == 403

        async with ws_connect(
            f"ws://127.0.0.1:{port}/ws/events",
            origin=f"http://127.0.0.1:{port}",
        ) as ws:
            initial = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            assert initial["type"] == "engine.health"
    finally:
        server.should_exit = True
        await asyncio.wait_for(server_task, timeout=5.0)
        sock.close()


async def test_model_downloader_blocks_unsafe_redirects_and_allows_https_cdn(
    tmp_path: Path,
) -> None:
    payload = b"rigslate-safe-redirect-weight-bytes-0123456789"
    digest = hashlib.sha256(payload).hexdigest()

    manifest_path = tmp_path / "models.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "starter_packs": {},
                "models": [
                    {
                        "model_id": "redirect_test_lora",
                        "name": "Redirect Test LoRA",
                        "kind": "camera_lora",
                        "repo_id": "org/repo",
                        "filename": "redirect_test.safetensors",
                        "target_subdir": "loras",
                        "download_url": (
                            "https://huggingface.co/org/repo/resolve/main/redirect_test.safetensors"
                        ),
                        "mirror_urls": [],
                        "size_bytes": len(payload),
                        "sha256": digest,
                        "license": "MIT",
                        "requires_auth": False,
                        "min_vram_gb": 8,
                        "tiers": ["tier_low_8g"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    db = Database(tmp_path / "test.db")
    await db.initialize()
    repo = Repository(db)
    hub = EventHub()
    registry = ModelRegistry(manifest_path)
    models_dir = tmp_path / "models"
    manager = ModelManager(registry=registry, repo=repo, hub=hub, models_dir=models_dir)

    # 1. HTTP downgrade redirect must be blocked.
    def downgrade_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            return httpx.Response(
                302,
                headers={"Location": "http://cdn-lfs.hf.co/file.safetensors"},
            )
        return httpx.Response(200, content=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(downgrade_handler)) as client:
        with pytest.raises(RigSlateError) as exc_info:
            await manager.download_model("redirect_test_lora", client=client)
        assert exc_info.value.error_code == "DOWNLOAD_FAILED"
        assert "Unsafe redirect blocked" in (exc_info.value.diagnostic_detail or "")

    # 2. Private / metadata IP redirect must be blocked.
    def metadata_ip_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            return httpx.Response(
                302,
                headers={"Location": "https://169.254.169.254/latest/meta-data"},
            )
        return httpx.Response(200, content=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(metadata_ip_handler)) as client:
        with pytest.raises(RigSlateError) as exc_info:
            await manager.download_model("redirect_test_lora", client=client)
        assert exc_info.value.error_code == "DOWNLOAD_FAILED"
        assert "Unsafe redirect blocked" in (exc_info.value.diagnostic_detail or "")

    # 3. Legitimate HTTPS CDN redirect succeeds and passes SHA-256 verification.
    def safe_cdn_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "huggingface.co":
            return httpx.Response(
                302,
                headers={"Location": "https://cdn-lfs.hf.co/blobs/redirect_test.safetensors"},
            )
        return httpx.Response(
            200,
            headers={"Content-Length": str(len(payload))},
            content=payload,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(safe_cdn_handler)) as client:
        status_out = await manager.download_model("redirect_test_lora", client=client)
        assert status_out.status == "installed"
        assert (models_dir / "loras" / "redirect_test.safetensors").read_bytes() == payload


async def test_shot_create_and_update_enforce_character_ref_ownership_and_kind(
    tmp_path: Path,
) -> None:
    config = AppConfig(home_dir=tmp_path / "home", engine="mock", mock_step_delay_sec=0.01)
    app = create_app(config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_a = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()
        proj_b = (await client.post("/api/v1/projects", json={"name": "Project B"})).json()

        png = _make_png_bytes()
        ref_b = (
            await client.post(
                f"/api/v1/projects/{proj_b['id']}/assets",
                files={"file": ("portrait_b.png", png, "image/png")},
                data={"kind": "character_ref"},
            )
        ).json()
        frame_a = (
            await client.post(
                f"/api/v1/projects/{proj_a['id']}/assets",
                files={"file": ("frame_a.png", png, "image/png")},
                data={"kind": "start_frame"},
            )
        ).json()
        ref_a = (
            await client.post(
                f"/api/v1/projects/{proj_a['id']}/assets",
                files={"file": ("portrait_a.png", png, "image/png")},
                data={"kind": "character_ref"},
            )
        ).json()

        # Cross-project character ref rejected on create (403).
        resp_foreign_create = await client.post(
            f"/api/v1/projects/{proj_a['id']}/shots",
            json={
                "title": "Shot Foreign Ref",
                "params": {"character_ref_asset_ids": [ref_b["id"]]},
            },
        )
        assert resp_foreign_create.status_code == 403

        # Wrong-kind asset rejected on create (400).
        resp_wrong_kind = await client.post(
            f"/api/v1/projects/{proj_a['id']}/shots",
            json={
                "title": "Shot Wrong Kind",
                "params": {"character_ref_asset_ids": [frame_a["id"]]},
            },
        )
        assert resp_wrong_kind.status_code == 400

        # Valid same-project character_ref succeeds on create.
        shot_a = await client.post(
            f"/api/v1/projects/{proj_a['id']}/shots",
            json={
                "title": "Shot Valid Ref",
                "params": {"character_ref_asset_ids": [ref_a["id"]]},
            },
        )
        assert shot_a.status_code == 201
        shot_id = shot_a.json()["id"]

        # Cross-project character ref rejected on PATCH update (403).
        resp_foreign_patch = await client.patch(
            f"/api/v1/shots/{shot_id}",
            json={"params": {"character_ref_asset_ids": [ref_b["id"]]}},
        )
        assert resp_foreign_patch.status_code == 403
