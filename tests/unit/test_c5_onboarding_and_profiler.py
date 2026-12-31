"""Unit tests for C5-M1 onboarding, profiler parity, remote GPU connect, and CI/launcher hygiene."""

from __future__ import annotations

import json
import re
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from rigslate_server.compiler.workflow_compiler import _TIER_SPECS
from rigslate_server.config import AppConfig, PersistedSettings
from rigslate_server.engines.comfyui_adapter import ComfyUIAdapter
from rigslate_server.hardware import profiler
from rigslate_server.hardware.profiler import (
    MINIMUM_LOCAL_VRAM_MB,
    TIER_PROFILES,
    TierExecutionProfile,
    probe_hardware,
)
from rigslate_server.main import create_app
from rigslate_server.schemas import HardwareTierId, RemoteEngineTestOut, SystemStatusOut

_ORDERED_TIERS: tuple[HardwareTierId, ...] = (
    "tier_low_8g",
    "tier_mid_12g",
    "tier_std_16g",
    "tier_pro_24g",
)

_EXPECTED_TIER_TUNING: dict[HardwareTierId, tuple[int, int, int]] = {
    "tier_low_8g": (20, 6, 8),
    "tier_mid_12g": (12, 8, 10),
    "tier_std_16g": (0, 8, 25),
    "tier_pro_24g": (0, 8, 25),
}

_MIB = 1024 * 1024


class _MockComfyServerState:
    def __init__(
        self,
        *,
        system_stats: dict[str, Any],
        object_info: dict[str, Any],
    ) -> None:
        self.system_stats = system_stats
        self.object_info = object_info
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record(self, path: str, headers: dict[str, str]) -> None:
        with self._lock:
            self.requests.append({"path": path, "headers": headers})


@contextmanager
def _local_mock_comfyui_server(
    *,
    system_stats: dict[str, Any],
    object_info: dict[str, Any],
) -> Iterator[tuple[str, _MockComfyServerState]]:
    state = _MockComfyServerState(
        system_stats=system_stats,
        object_info=object_info,
    )

    class _ComfyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            headers_lower = {k.lower(): v for k, v in self.headers.items()}
            state.record(self.path, headers_lower)

            if self.path == "/system_stats":
                body = json.dumps(state.system_stats).encode("utf-8")
                status_code = 200
            elif self.path == "/object_info":
                body = json.dumps(state.object_info).encode("utf-8")
                status_code = 200
            else:
                body = b'{"error": "not found"}'
                status_code = 404

            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ComfyHandler)
    port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _reserve_unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_comfyui_config(
    tmp_path: Path,
    repo_root: Path,
    *,
    engine_url: str = "http://127.0.0.1:8188",
    managed_engine: bool = True,
    allow_lan_engine: bool = False,
) -> AppConfig:
    home_dir = tmp_path / "rigslate_home"
    return AppConfig(
        engine="comfyui",
        engine_url=engine_url,
        managed_engine=managed_engine,
        allow_lan_engine=allow_lan_engine,
        home_dir=home_dir,
        projects_root=tmp_path / "projects",
        models_dir=tmp_path / "models",
        db_path=home_dir / "rigslate.db",
        repo_root=repo_root,
        mock_step_delay_sec=0.01,
    )


def _attach_mock_adapter_transport(
    monkeypatch: pytest.MonkeyPatch,
    adapter: ComfyUIAdapter,
    *,
    recorded_urls: list[str],
    gpu_name: str = "NVIDIA L4",
    vram_total_mb: int = 24576,
    vram_free_mb: int = 22528,
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        recorded_urls.append(str(request.url))
        if request.url.path == "/system_stats":
            return httpx.Response(
                200,
                json={
                    "system": {"os": "posix"},
                    "devices": [
                        {
                            "name": gpu_name,
                            "type": "cuda",
                            "vram_total": vram_total_mb * _MIB,
                            "vram_free": vram_free_mb * _MIB,
                        }
                    ],
                },
            )
        if request.url.path == "/object_info":
            return httpx.Response(200, json={"KSampler": {}, "LoadImage": {}})
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(_handler)

    def _build_client() -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=adapter.base_url,
            timeout=adapter.timeout_sec,
            trust_env=False,
            transport=transport,
        )

    monkeypatch.setattr(adapter, "_http_client", _build_client)


# ---------------------------------------------------------------------------
# 1. Unified Block-Swap Single Source of Truth
# ---------------------------------------------------------------------------


def test_tier_profiles_match_compiler_tier_specs_single_source_of_truth() -> None:
    expected_tier_set = set(_ORDERED_TIERS)
    assert set(TIER_PROFILES.keys()) == expected_tier_set
    assert set(_TIER_SPECS.keys()) == expected_tier_set

    for tier_id in _ORDERED_TIERS:
        profile = TIER_PROFILES[tier_id]
        spec = _TIER_SPECS[tier_id]
        expected_swap, expected_draft, expected_quality = _EXPECTED_TIER_TUNING[tier_id]

        assert profile.block_swap_count == expected_swap
        assert spec.block_swap_blocks == expected_swap
        assert profile.block_swap_count == spec.block_swap_blocks

        assert profile.draft_steps == expected_draft
        assert spec.draft_steps == expected_draft
        assert profile.draft_steps == spec.draft_steps

        assert profile.quality_steps == expected_quality
        assert spec.high_steps == expected_quality
        assert profile.quality_steps == spec.high_steps

        assert profile.default_video_model_id == spec.dit_model_id
        assert profile.max_width == spec.max_long
        assert profile.max_height == spec.max_short
        assert profile.tiled_vae_decode == spec.tiled_vae_decode
        assert profile.enable_teacache == spec.teacache_enabled
        assert profile.cpu_text_encoder_offload == (spec.clip_device == "cpu")
        assert profile.workflow_template == spec.template_name


@pytest.mark.asyncio
async def test_system_tiers_api_returns_unified_block_swap_and_step_counts(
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
        response = await client.get("/api/v1/system/tiers")
        assert response.status_code == 200
        raw_tiers = response.json()

    assert isinstance(raw_tiers, list)
    assert len(raw_tiers) == len(_ORDERED_TIERS)

    profiles = [TierExecutionProfile.model_validate(item) for item in raw_tiers]
    assert tuple(profile.tier_id for profile in profiles) == _ORDERED_TIERS

    for profile in profiles:
        expected_swap, expected_draft, expected_quality = _EXPECTED_TIER_TUNING[profile.tier_id]
        spec = _TIER_SPECS[profile.tier_id]
        assert profile.block_swap_count == expected_swap == spec.block_swap_blocks
        assert profile.draft_steps == expected_draft == spec.draft_steps
        assert profile.quality_steps == expected_quality == spec.high_steps


# ---------------------------------------------------------------------------
# 2. Below-8 GB GPU Detection & Warning
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_probe_hardware_6gb_gpu_flags_below_minimum_vram_with_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert MINIMUM_LOCAL_VRAM_MB == 8192
    monkeypatch.setattr(
        profiler,
        "probe_gpu_nvidia_smi",
        lambda: ("NVIDIA GeForce RTX 3060 Laptop GPU", 6144, 5120),
    )

    status = await probe_hardware(mock_mode=False, disk_path=tmp_path)

    assert status.gpu_name == "NVIDIA GeForce RTX 3060 Laptop GPU"
    assert status.vram_total_mb == 6144
    assert status.vram_free_mb == 5120
    assert status.detected_tier == "tier_low_8g"
    assert status.below_minimum_vram is True
    assert status.minimum_vram_warning is not None
    assert "8 GB" in status.minimum_vram_warning
    assert "Remote" in status.minimum_vram_warning
    assert "Mock" in status.minimum_vram_warning


@pytest.mark.asyncio
async def test_probe_hardware_cpu_only_flags_below_minimum_vram_with_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(profiler, "probe_gpu_nvidia_smi", lambda: None)

    status = await probe_hardware(mock_mode=False, disk_path=tmp_path)

    assert status.vram_total_mb == 0
    assert status.vram_free_mb == 0
    assert status.effective_vram_mb == 0
    assert status.detected_tier == "tier_low_8g"
    assert status.below_minimum_vram is True
    assert status.minimum_vram_warning is not None
    assert status.minimum_vram_warning.strip() != ""
    assert "Mock" in status.minimum_vram_warning
    assert "Remote" in status.minimum_vram_warning


@pytest.mark.asyncio
async def test_probe_hardware_8gb_gpu_clears_below_minimum_vram_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        profiler,
        "probe_gpu_nvidia_smi",
        lambda: ("NVIDIA GeForce RTX 4060", 8192, 7400),
    )

    status = await probe_hardware(mock_mode=False, disk_path=tmp_path)

    assert status.gpu_name == "NVIDIA GeForce RTX 4060"
    assert status.vram_total_mb == 8192
    assert status.detected_tier == "tier_low_8g"
    assert status.below_minimum_vram is False
    assert status.minimum_vram_warning is None


@pytest.mark.asyncio
async def test_probe_hardware_mock_mode_clears_below_minimum_vram_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _forbid_nvidia_smi() -> tuple[str, int, int] | None:
        raise AssertionError("nvidia-smi must not be called in mock mode")

    monkeypatch.setattr(profiler, "probe_gpu_nvidia_smi", _forbid_nvidia_smi)

    status = await probe_hardware(mock_mode=True, disk_path=tmp_path)

    assert status.below_minimum_vram is False
    assert status.minimum_vram_warning is None


@pytest.mark.asyncio
async def test_system_status_api_surfaces_below_minimum_vram_warning_in_live_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    monkeypatch.setattr(
        profiler,
        "probe_gpu_nvidia_smi",
        lambda: ("NVIDIA GeForce GTX 1660 Ti", 6144, 5300),
    )
    cfg = _make_comfyui_config(tmp_path, repo_root)
    adapter = ComfyUIAdapter(base_url="http://127.0.0.1:8188", allow_lan=False)
    recorded_urls: list[str] = []
    _attach_mock_adapter_transport(monkeypatch, adapter, recorded_urls=recorded_urls)

    app = create_app(config=cfg, adapter=adapter)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        response = await client.get("/api/v1/system/status")
        assert response.status_code == 200
        status = SystemStatusOut.model_validate(response.json())

    assert status.hardware.vram_total_mb == 6144
    assert status.hardware.below_minimum_vram is True
    assert status.hardware.minimum_vram_warning is not None
    assert "8 GB" in status.hardware.minimum_vram_warning
    assert "Remote" in status.hardware.minimum_vram_warning
    assert "Mock" in status.hardware.minimum_vram_warning


# ---------------------------------------------------------------------------
# 3. Remote / Colab GPU Connect API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("engine_url", "allow_lan_engine"),
    [
        ("https://colab-gpu.example.com", False),
        ("http://192.168.1.50:8188", False),
        ("http://169.254.169.254:8188", True),
        ("http://[fe80::1]:8188", True),
        ("http://0.0.0.0:8188", True),
        ("http://224.0.0.1:8188", True),
        ("http://user:pass@127.0.0.1:8188", False),
        ("http://user:pass@127.0.0.1:8188", True),
        ("https://user:secret@colab-gpu.example.com", True),
    ],
)
async def test_engine_test_connection_blocks_ssrf_metadata_and_credentials(
    isolated_config: AppConfig,
    engine_url: str,
    allow_lan_engine: bool,
) -> None:
    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        response = await client.post(
            "/api/v1/system/engine/test-connection",
            json={
                "engine_url": engine_url,
                "allow_lan_engine": allow_lan_engine,
            },
        )

    assert response.status_code == 400
    payload = response.json()
    assert payload["error_code"] == "INVALID_PATH"


@pytest.mark.asyncio
async def test_engine_test_connection_probes_reachable_mock_comfyui_server(
    isolated_config: AppConfig,
) -> None:
    stats_payload: dict[str, Any] = {
        "system": {"os": "posix", "comfyui_version": "0.3.18"},
        "devices": [
            {
                "name": "cpu",
                "type": "cpu",
                "vram_total": 0,
                "vram_free": 0,
            },
            {
                "name": "NVIDIA Tesla T4",
                "type": "cuda",
                "vram_total": 15360 * _MIB,
                "vram_free": 14336 * _MIB,
            },
        ],
    }
    object_info_payload: dict[str, Any] = {
        "KSampler": {},
        "LoadImage": {},
        "WanImageToVideo": {},
        "VHS_VideoCombine": {},
    }

    with _local_mock_comfyui_server(
        system_stats=stats_payload,
        object_info=object_info_payload,
    ) as (base_url, server_state):
        app = create_app(config=isolated_config)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1:8420",
            ) as client,
        ):
            response = await client.post(
                "/api/v1/system/engine/test-connection",
                json={"engine_url": base_url, "allow_lan_engine": False},
            )

    assert response.status_code == 200
    result = RemoteEngineTestOut.model_validate(response.json())
    assert result.reachable is True
    assert result.url == base_url
    assert result.gpu_name == "NVIDIA Tesla T4"
    assert result.vram_total_mb == 15360
    assert result.vram_free_mb == 14336
    assert result.node_count == 4
    assert result.latency_ms is not None
    assert result.latency_ms >= 0
    assert result.error is None

    paths = [req["path"] for req in server_state.requests]
    assert paths == ["/system_stats", "/object_info"]
    assert server_state.requests[0]["headers"].get("ngrok-skip-browser-warning") == "true"


@pytest.mark.asyncio
async def test_engine_test_connection_unreachable_localhost_port_returns_200_error(
    isolated_config: AppConfig,
) -> None:
    unused_port = _reserve_unused_loopback_port()
    target_url = f"http://127.0.0.1:{unused_port}"

    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        response = await client.post(
            "/api/v1/system/engine/test-connection",
            json={"engine_url": target_url, "allow_lan_engine": False},
        )

    assert response.status_code == 200
    result = RemoteEngineTestOut.model_validate(response.json())
    assert result.reachable is False
    assert result.url == target_url
    assert result.error is not None
    assert result.error.strip() != ""
    assert result.latency_ms is not None
    assert result.latency_ms >= 0
    assert result.gpu_name is None
    assert result.vram_total_mb is None
    assert result.vram_free_mb is None
    assert result.node_count is None


@pytest.mark.asyncio
async def test_patch_settings_remote_https_persists_and_updates_live_comfyui_adapter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    monkeypatch.setattr(
        profiler,
        "probe_gpu_nvidia_smi",
        lambda: ("NVIDIA GeForce RTX 4060", 8192, 7400),
    )

    cfg = _make_comfyui_config(
        tmp_path,
        repo_root,
        engine_url="http://127.0.0.1:8188",
        managed_engine=True,
        allow_lan_engine=False,
    )
    adapter = ComfyUIAdapter(base_url="http://127.0.0.1:8188", allow_lan=False)
    adapter._object_info = {"StaleLocalNode": {}}
    recorded_urls: list[str] = []
    _attach_mock_adapter_transport(monkeypatch, adapter, recorded_urls=recorded_urls)

    remote_url_with_slash = "https://colab-gpu.example.com:8443/"
    expected_remote_url = "https://colab-gpu.example.com:8443"
    expected_ws_url = "wss://colab-gpu.example.com:8443"

    app = create_app(config=cfg, adapter=adapter)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        state = app.state.rigslate
        assert state.settings.managed_engine is True
        assert state.settings.allow_lan_engine is False
        assert adapter.base_url == "http://127.0.0.1:8188"
        assert adapter.ws_base_url == "ws://127.0.0.1:8188"

        blocked = await client.patch(
            "/api/v1/system/settings",
            json={
                "engine_url": remote_url_with_slash,
                "allow_lan_engine": False,
            },
        )
        assert blocked.status_code == 400
        assert blocked.json()["error_code"] == "INVALID_PATH"

        patched = await client.patch(
            "/api/v1/system/settings",
            json={
                "engine_url": remote_url_with_slash,
                "allow_lan_engine": True,
            },
        )
        assert patched.status_code == 200
        status = SystemStatusOut.model_validate(patched.json())

        assert status.engine.url == expected_remote_url
        assert status.engine.allow_lan_engine is True
        assert status.engine.managed is False
        assert status.engine.connected is True

        assert state.settings.engine_url == expected_remote_url
        assert state.settings.allow_lan_engine is True
        assert state.settings.managed_engine is False

        assert adapter.base_url == expected_remote_url
        assert adapter.ws_base_url == expected_ws_url
        assert adapter.allow_lan is True
        assert adapter._object_info is None

        disable_lan_resp = await client.patch(
            "/api/v1/system/settings",
            json={"allow_lan_engine": False},
        )
        assert disable_lan_resp.status_code == 400
        assert disable_lan_resp.json()["error_code"] == "INVALID_PATH"

    assert f"{expected_remote_url}/system_stats" in recorded_urls

    raw_persisted = json.loads(cfg.config_file_path.read_text(encoding="utf-8"))
    persisted = PersistedSettings.model_validate(raw_persisted)
    assert persisted.engine_url == expected_remote_url
    assert persisted.allow_lan_engine is True
    assert persisted.managed_engine is False


# ---------------------------------------------------------------------------
# 4. 1-Click Launchers, Installers & CI Hygiene Contract Tests
# ---------------------------------------------------------------------------


def test_one_click_launchers_exist_and_support_all_required_flags(repo_root: Path) -> None:
    bat_path = repo_root / "Start-RigSlate.bat"
    sh_path = repo_root / "start-rigslate.sh"

    assert bat_path.is_file(), f"Missing Windows launcher: {bat_path}"
    assert sh_path.is_file(), f"Missing POSIX launcher: {sh_path}"

    bat_text = bat_path.read_text(encoding="utf-8")
    sh_raw = sh_path.read_bytes()
    sh_text = sh_raw.decode("utf-8")

    assert b"\r\n" not in sh_raw, "start-rigslate.sh must use LF line endings"
    assert sh_text.startswith("#!/usr/bin/env bash\n")
    assert "setlocal enabledelayedexpansion" in bat_text.lower()

    required_flags = ("--mock", "--comfyui", "--remote-url", "--port", "--no-browser")
    for flag in required_flags:
        assert re.search(rf'"!ARG1!"=="{re.escape(flag)}"', bat_text, re.IGNORECASE) is not None, (
            f"Start-RigSlate.bat must handle CLI flag {flag}"
        )
        assert re.search(rf"(?m)^\s*{re.escape(flag)}\)", sh_text) is not None, (
            f"start-rigslate.sh must handle CLI flag {flag}"
        )

    assert "--allow-lan" in bat_text
    assert "--allow-lan" in sh_text
    assert r"apps\web\dist\index.html" in bat_text
    assert "apps/web/dist/index.html" in sh_text


def test_installers_enforce_delayed_expansion_pnpm_flag_models_dir_and_prebuilt_dist(
    repo_root: Path,
) -> None:
    bat_path = repo_root / "scripts" / "install.bat"
    sh_path = repo_root / "scripts" / "install.sh"

    assert bat_path.is_file(), f"Missing Windows installer: {bat_path}"
    assert sh_path.is_file(), f"Missing POSIX installer: {sh_path}"

    bat_text = bat_path.read_text(encoding="utf-8")
    sh_raw = sh_path.read_bytes()
    sh_text = sh_raw.decode("utf-8")

    assert b"\r\n" not in sh_raw, "scripts/install.sh must use LF line endings"
    assert "setlocal enabledelayedexpansion" in bat_text.lower()
    assert "!MANIFEST_PATH!" in bat_text
    assert "%MANIFEST_PATH%" not in bat_text
    assert "--config.minimum-release-age=0" in bat_text
    assert "--config.minimum-release-age=0" in sh_text

    assert re.search(r'"!ARG1!"=="--models-dir"', bat_text, re.IGNORECASE) is not None
    assert re.search(r"(?m)^\s*--models-dir\)", sh_text) is not None

    dist_def_pos = bat_text.find(r"apps\web\dist\index.html")
    dist_check_pos = bat_text.find('if exist "!WEB_DIST_INDEX!"')
    where_node_pos = bat_text.find("where node")
    where_pnpm_pos = bat_text.find("where pnpm")
    assert dist_def_pos != -1
    assert dist_check_pos != -1
    assert where_node_pos != -1
    assert where_pnpm_pos != -1
    assert dist_def_pos < dist_check_pos < where_node_pos < where_pnpm_pos

    web_step_start = bat_text.find("[7/7] Checking static Studio web bundle")
    assert web_step_start != -1
    web_step_section = bat_text[web_step_start:]
    step_dist_check_pos = web_step_section.find('if exist "!WEB_DIST_INDEX!"')
    step_toolchain_pos = web_step_section.find("call :ensure_web_toolchain")
    assert step_dist_check_pos != -1
    assert step_toolchain_pos != -1
    assert step_dist_check_pos < step_toolchain_pos

    sh_dist_check_pos = sh_text.find('[[ -f "$WEB_DIST_INDEX" ]]')
    sh_pnpm_check_pos = sh_text.find("command -v pnpm")
    assert sh_dist_check_pos != -1
    assert sh_pnpm_check_pos != -1
    assert sh_dist_check_pos < sh_pnpm_check_pos


def test_ci_workflow_pins_node24_actions_and_pnpm_minimum_release_age(repo_root: Path) -> None:
    ci_path = repo_root / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), f"Missing CI workflow: {ci_path}"

    workflow = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)

    all_uses: list[str] = []
    web_run_commands: list[str] = []
    for job_name, job_def in jobs.items():
        assert isinstance(job_def, dict)
        steps = job_def.get("steps")
        assert isinstance(steps, list)
        for step in steps:
            assert isinstance(step, dict)
            uses = step.get("uses")
            if isinstance(uses, str):
                all_uses.append(uses.strip())
            run_cmd = step.get("run")
            if job_name == "web" and isinstance(run_cmd, str):
                web_run_commands.append(run_cmd)

    required_actions = {
        "actions/checkout": "actions/checkout@v7",
        "actions/setup-node": "actions/setup-node@v7",
        "astral-sh/setup-uv": "astral-sh/setup-uv@v10",
        "pnpm/action-setup": "pnpm/action-setup@v6",
    }
    for action_prefix, expected_pin in required_actions.items():
        matching = [item for item in all_uses if item.startswith(f"{action_prefix}@")]
        assert matching, f"Expected workflow to use {expected_pin}"
        assert all(item == expected_pin for item in matching), (
            f"All {action_prefix} steps must pin {expected_pin}, found: {matching}"
        )

    assert any(
        "pnpm install" in cmd and "--config.minimum-release-age=0" in cmd
        for cmd in web_run_commands
    ), "Web CI job must pass --config.minimum-release-age=0 to pnpm install"
