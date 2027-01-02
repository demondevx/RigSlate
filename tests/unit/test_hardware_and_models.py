"""Unit tests for hardware VRAM profiling, model registry validation, and resumable downloads."""

from __future__ import annotations

import asyncio
import hashlib
import re
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from rigslate_server.db.database import Database
from rigslate_server.db.repositories import Repository
from rigslate_server.errors import (
    ConflictError,
    ModelIntegrityError,
    ModelMissingError,
    PathSecurityError,
    ResourceNotFoundError,
    RigSlateError,
)
from rigslate_server.hardware import profiler
from rigslate_server.hardware.profiler import (
    TIER_PROFILES,
    WINDOWS_WDDM_HEADROOM_FACTOR,
    classify_tier,
    get_tier_profile,
    parse_nvidia_smi_csv,
    probe_hardware,
)
from rigslate_server.models.downloader import ModelManager
from rigslate_server.models.registry import ModelRegistry, RegistryModelEntry
from rigslate_server.schemas import HardwareTierId
from rigslate_server.ws_hub import EventHub

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_RANGE_HEADER_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


def _make_manifest_entry(
    *,
    model_id: str = "test_wan_dit",
    filename: str = "test_wan_dit.safetensors",
    target_subdir: str = "diffusion_models",
    kind: str = "dit",
    download_url: str = "https://huggingface.co/org/repo/resolve/main/test_wan_dit.safetensors",
    mirror_urls: list[str] | None = None,
    size_bytes: int = 1024,
    sha256: str | None = None,
    requires_auth: bool = False,
) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "name": f"Test Model {model_id}",
        "kind": kind,
        "repo_id": "org/repo",
        "filename": filename,
        "target_subdir": target_subdir,
        "download_url": download_url,
        "mirror_urls": mirror_urls if mirror_urls is not None else [],
        "size_bytes": size_bytes,
        "sha256": sha256 or ("a" * 64),
        "license": "Apache-2.0",
        "requires_auth": requires_auth,
        "min_vram_gb": 8,
        "tiers": ["tier_low_8g", "tier_mid_12g"],
    }


class _RangeServerState:
    def __init__(
        self,
        files: dict[str, bytes],
        truncate_once: dict[str, int] | None = None,
    ) -> None:
        self.files = files
        self.truncate_once = dict(truncate_once or {})
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def pop_truncate_cutoff(self, path: str) -> int | None:
        with self._lock:
            return self.truncate_once.pop(path, None)

    def record(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self.requests.append(entry)


@contextmanager
def _local_range_http_server(
    files: dict[str, bytes],
    *,
    truncate_once: dict[str, int] | None = None,
) -> Iterator[tuple[str, _RangeServerState]]:
    state = _RangeServerState(files=files, truncate_once=truncate_once)

    class _RangeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            payload = state.files.get(self.path)
            if payload is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                state.record(
                    {
                        "path": self.path,
                        "range": self.headers.get("Range"),
                        "status": 404,
                        "bytes_sent": 0,
                    }
                )
                return

            total = len(payload)
            range_header = self.headers.get("Range")
            if range_header:
                match = _RANGE_HEADER_RE.fullmatch(range_header.strip())
                if match is None:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    state.record(
                        {
                            "path": self.path,
                            "range": range_header,
                            "status": 416,
                            "bytes_sent": 0,
                        }
                    )
                    return

                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else total - 1
                if start >= total or end < start:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    state.record(
                        {
                            "path": self.path,
                            "range": range_header,
                            "status": 416,
                            "bytes_sent": 0,
                        }
                    )
                    return

                end = min(end, total - 1)
                chunk = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(chunk)
                self.wfile.flush()
                state.record(
                    {
                        "path": self.path,
                        "range": range_header,
                        "status": 206,
                        "bytes_sent": len(chunk),
                    }
                )
                return

            cutoff = state.pop_truncate_cutoff(self.path)
            body = payload[:cutoff] if cutoff is not None else payload
            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(total))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            self.close_connection = True
            state.record(
                {
                    "path": self.path,
                    "range": None,
                    "status": 200,
                    "bytes_sent": len(body),
                }
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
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


@pytest.mark.parametrize(
    ("vram_total_mb", "expected_linux_tier", "expected_win_tier"),
    [
        (0, "tier_low_8g", "tier_low_8g"),
        (8192, "tier_low_8g", "tier_low_8g"),
        (12288, "tier_mid_12g", "tier_mid_12g"),
        (16384, "tier_std_16g", "tier_mid_12g"),
        (24576, "tier_pro_24g", "tier_std_16g"),
        (81920, "tier_pro_24g", "tier_pro_24g"),
        (98304, "tier_pro_24g", "tier_pro_24g"),
    ],
)
def test_classify_tier_across_vram_budgets_on_linux_and_windows(
    vram_total_mb: int,
    expected_linux_tier: HardwareTierId,
    expected_win_tier: HardwareTierId,
) -> None:
    linux_tier, linux_effective = classify_tier(vram_total_mb, platform_name="linux")
    assert linux_tier == expected_linux_tier
    assert linux_effective == vram_total_mb

    expected_win_effective = int(vram_total_mb * WINDOWS_WDDM_HEADROOM_FACTOR)
    assert WINDOWS_WDDM_HEADROOM_FACTOR == 0.85

    win_tier, win_effective = classify_tier(vram_total_mb, platform_name="Windows")
    assert win_tier == expected_win_tier
    assert win_effective == expected_win_effective

    win32_tier, win32_effective = classify_tier(vram_total_mb, platform_name="win32")
    assert win32_tier == expected_win_tier
    assert win32_effective == expected_win_effective


def test_classify_tier_clamps_negative_vram_and_profiles_keep_untiled_encode() -> None:
    tier, effective = classify_tier(-1024, platform_name="windows")
    assert tier == "tier_low_8g"
    assert effective == 0

    for tier_id, profile in TIER_PROFILES.items():
        assert get_tier_profile(tier_id) == profile
        assert profile.tiled_vae_encode is False
        assert profile.tiled_vae_decode is (tier_id != "tier_pro_24g")


def test_parse_nvidia_smi_csv_selects_highest_vram_and_handles_edge_cases() -> None:
    multi_gpu_output = "\n".join(
        [
            "NVIDIA GeForce RTX 4060, 8192, 7400",
            "NVIDIA GeForce RTX 4090, 24576, 22100",
            "NVIDIA GeForce RTX 3060, 12288, 11200",
        ]
    )
    assert parse_nvidia_smi_csv(multi_gpu_output) == ("NVIDIA GeForce RTX 4090", 24576, 22100)

    tied_vram_output = "\n".join(
        [
            "NVIDIA A100-SXM4-80GB, 81920, 41000",
            "NVIDIA H100 80GB HBM3, 81920, 79500",
        ]
    )
    assert parse_nvidia_smi_csv(tied_vram_output) == ("NVIDIA H100 80GB HBM3", 81920, 79500)

    noisy_output = "\n".join(
        [
            "",
            "malformed-row",
            "Broken GPU, N/A, 1024",
            "Negative GPU, -100, 500",
            "Inf GPU, inf, 500",
            '"NVIDIA RTX, Workstation Edition", 16384.0, 14000.5',
        ]
    )
    assert parse_nvidia_smi_csv(noisy_output) == (
        "NVIDIA RTX, Workstation Edition",
        16384,
        14000,
    )

    assert parse_nvidia_smi_csv("") is None
    assert parse_nvidia_smi_csv("bad, nope, nada\n") is None


async def _make_repo(tmp_path: Path) -> Repository:
    database = Database(tmp_path / "test_models.db")
    await database.initialize()
    return Repository(database)


@pytest.mark.asyncio
async def test_probe_hardware_mock_mode_never_calls_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _forbid_nvidia_smi(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("nvidia-smi must never be invoked when mock_mode=True")

    monkeypatch.setattr(profiler, "probe_gpu_nvidia_smi", _forbid_nvidia_smi)
    monkeypatch.setattr(subprocess, "run", _forbid_nvidia_smi)

    status = await probe_hardware(mock_mode=True, disk_path=tmp_path)

    assert status.gpu_name == "Mock GPU (Zero-GPU Dev Mode)"
    assert status.vram_total_mb == 12288
    assert status.vram_free_mb == 10240
    assert status.effective_vram_mb == 12288
    assert status.detected_tier == "tier_mid_12g"
    assert status.active_tier == "tier_mid_12g"
    assert status.tier_overridden is False
    assert status.ram_total_gb > 0.0
    assert status.disk_free_gb >= 0.0
    assert status.below_minimum_vram is False
    assert status.minimum_vram_warning is None


@pytest.mark.asyncio
async def test_probe_hardware_no_gpu_fallback_and_tier_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(profiler, "probe_gpu_nvidia_smi", lambda: None)

    cpu_only = await probe_hardware(mock_mode=False, disk_path=tmp_path)
    assert cpu_only.vram_total_mb == 0
    assert cpu_only.vram_free_mb == 0
    assert cpu_only.effective_vram_mb == 0
    assert cpu_only.detected_tier == "tier_low_8g"
    assert cpu_only.active_tier == "tier_low_8g"
    assert cpu_only.tier_overridden is False
    assert cpu_only.below_minimum_vram is True
    assert cpu_only.minimum_vram_warning is not None
    assert cpu_only.minimum_vram_warning.strip() != ""

    overridden_mock = await probe_hardware(
        mock_mode=True,
        disk_path=tmp_path,
        tier_override="tier_pro_24g",
    )
    assert overridden_mock.detected_tier == "tier_mid_12g"
    assert overridden_mock.active_tier == "tier_pro_24g"
    assert overridden_mock.tier_overridden is True

    overridden_real = await probe_hardware(
        mock_mode=False,
        disk_path=tmp_path,
        tier_override="tier_std_16g",
    )
    assert overridden_real.detected_tier == "tier_low_8g"
    assert overridden_real.active_tier == "tier_std_16g"
    assert overridden_real.tier_overridden is True


def test_model_registry_loads_real_manifest_73_ungated_entries_and_4_starter_packs(
    repo_root: Path,
) -> None:
    registry = ModelRegistry(repo_root / "registry" / "models.json")
    entries = registry.list_entries()
    assert len(entries) == 73

    entries_by_id = {entry.model_id: entry for entry in entries}
    for entry in entries:
        assert entry.requires_auth is False
        assert _SHA256_HEX_RE.fullmatch(entry.sha256) is not None
        assert entry.size_bytes > 0
        assert Path(entry.filename).suffix.lower() in {".safetensors", ".gguf", ".onnx"}
        assert entry.download_url.startswith("https://")
        assert "ltx25" not in entry.model_id.lower()
        assert "ltx25" not in entry.filename.lower()
        assert "ltx25" not in entry.download_url.lower()

    expected_mmaudio_ids = {
        "mmaudio_large_44k_v2_fp16",
        "mmaudio_vae_44k_fp16",
        "mmaudio_synchformer_fp16",
        "mmaudio_clip_vit_h_fp16",
    }
    assert expected_mmaudio_ids.issubset(entries_by_id.keys())
    for mmaudio_id in expected_mmaudio_ids:
        entry = entries_by_id[mmaudio_id]
        assert entry.kind == "audio_gen"
        assert entry.target_subdir == "mmaudio"

    expected_ltx23_ids = {
        "ltx23_distilled_fp8",
        "ltx23_distilled_gguf_q4_k_m",
        "ltx23_distilled_video_vae",
        "ltx23_distilled_audio_vae",
        "ltx23_distilled_embeddings_connectors",
        "ltx23_spatial_upscaler_x2",
        "gemma_3_12b_it_fp8_scaled",
    }
    assert expected_ltx23_ids.issubset(entries_by_id.keys())
    assert entries_by_id["ltx23_spatial_upscaler_x2"].kind == "upscaler"
    assert entries_by_id["ltx23_spatial_upscaler_x2"].target_subdir == "latent_upscale_models"
    assert entries_by_id["wan_lightx2v_lightning_low_noise_lora"].kind == "distill_lora"
    assert entries_by_id["wan_lightx2v_lightning_low_noise_lora"].target_subdir == "loras"
    assert entries_by_id["realvisxl_v5_fp16"].kind == "image_gen"
    assert entries_by_id["realvisxl_v5_fp16"].target_subdir == "checkpoints"

    expected_c5_models = {
        "seedvr2_3b_fp8": ("upscaler", "diffusion_models", 3392794232),
        "seedvr2_7b_sharp_fp8": ("upscaler", "diffusion_models", 8240979248),
        "seedvr2_ema_vae_fp16": ("vae", "vae", 501324814),
        "ltx23_camera_controls_lora": ("camera_lora", "loras", 337361064),
    }
    for c5_id, (c5_kind, c5_subdir, c5_size) in expected_c5_models.items():
        c5_entry = entries_by_id[c5_id]
        assert c5_entry.requires_auth is False
        assert _SHA256_HEX_RE.fullmatch(c5_entry.sha256) is not None
        assert c5_entry.kind == c5_kind
        assert c5_entry.target_subdir == c5_subdir
        assert c5_entry.size_bytes == c5_size

    camera_loras = registry.list_entries(kind="camera_lora")
    assert len(camera_loras) == 25

    starter_packs = registry.list_starter_packs()
    assert len(starter_packs) == 4
    assert [pack.tier_id for pack in starter_packs] == [
        "tier_low_8g",
        "tier_mid_12g",
        "tier_std_16g",
        "tier_pro_24g",
    ]
    for pack in starter_packs:
        assert len(pack.model_ids) > 0
        assert pack.total_size_bytes > 0
        for pack_model_id in pack.model_ids:
            assert registry.get_entry(pack_model_id).model_id == pack_model_id

    mid_pack = registry.get_starter_pack("tier_mid_12g")
    assert {
        "wan22_i2v_14b_low_noise_gguf_q5_k_m",
        "wan_lightx2v_lightning_low_noise_lora",
    }.issubset(mid_pack.model_ids)
    for fp8_tier in ("tier_std_16g", "tier_pro_24g"):
        fp8_pack = registry.get_starter_pack(fp8_tier)
        assert {
            "wan22_i2v_14b_low_noise_fp8",
            "wan_lightx2v_lightning_low_noise_lora",
        }.issubset(fp8_pack.model_ids)

    dir_loaded = ModelRegistry(repo_root / "registry")
    assert len(dir_loaded.list_entries()) == 73

    with pytest.raises(ResourceNotFoundError):
        registry.get_entry("nonexistent_model_id")

    with pytest.raises(ResourceNotFoundError):
        registry.get_starter_pack("tier_unknown")


def test_model_registry_rejects_gated_models() -> None:
    manifest = {"models": [_make_manifest_entry(requires_auth=True)]}
    with pytest.raises(ModelIntegrityError) as exc_info:
        ModelRegistry.from_dict(manifest)

    assert exc_info.value.error_code == "GATED_MODEL_REJECTED"


@pytest.mark.parametrize(
    "bad_filename",
    [
        "model_weights.ckpt",
        "model_weights.pt",
        "model_weights.bin",
        "model_weights.pth",
        "model_weights.pkl",
    ],
)
def test_model_registry_rejects_pickle_weight_extensions(bad_filename: str) -> None:
    manifest = {"models": [_make_manifest_entry(filename=bad_filename)]}
    with pytest.raises(ModelIntegrityError) as exc_info:
        ModelRegistry.from_dict(manifest)

    assert exc_info.value.error_code == "UNSAFE_WEIGHT_FORMAT"


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://evil.example.com/org/repo/model.safetensors",
        "http://huggingface.co/org/repo/resolve/main/model.safetensors",
        "https://127.0.0.1/model.safetensors",
        "https://user:pass@huggingface.co/org/repo/resolve/main/model.safetensors",
        "https://huggingface.co:8443/org/repo/resolve/main/model.safetensors",
        "https://hf-mirror.com/org/repo/resolve/main/model.safetensors",
    ],
)
def test_model_registry_rejects_non_allowlisted_download_urls(bad_url: str) -> None:
    manifest = {"models": [_make_manifest_entry(download_url=bad_url)]}
    with pytest.raises(PathSecurityError):
        ModelRegistry.from_dict(manifest)


def test_model_registry_allows_hf_mirror_in_mirror_urls_only() -> None:
    entry = _make_manifest_entry(
        mirror_urls=["https://hf-mirror.com/org/repo/resolve/main/test_wan_dit.safetensors"]
    )
    registry = ModelRegistry.from_dict({"models": [entry]})
    loaded = registry.get_entry("test_wan_dit")
    assert loaded.mirror_urls == [
        "https://hf-mirror.com/org/repo/resolve/main/test_wan_dit.safetensors"
    ]


@pytest.mark.asyncio
async def test_model_downloader_range_part_resume_sha256_and_atomic_rename(
    tmp_path: Path,
) -> None:
    repo = await _make_repo(tmp_path)
    payload = bytes(range(256)) * 512  # 131072 bytes
    expected_sha = hashlib.sha256(payload).hexdigest()
    first_cutoff = 49152
    route_path = "/weights/wan22_resume_test.safetensors"

    with _local_range_http_server(
        {route_path: payload},
        truncate_once={route_path: first_cutoff},
    ) as (base_url, server_state):
        entry = RegistryModelEntry(
            model_id="wan22_resume_test",
            name="Resume Test Weight",
            kind="dit",
            repo_id="local/test",
            filename="wan22_resume_test.safetensors",
            target_subdir="diffusion_models",
            download_url=f"{base_url}{route_path}",
            mirror_urls=[],
            size_bytes=len(payload),
            sha256=expected_sha,
            license="Apache-2.0",
            requires_auth=False,
            min_vram_gb=8,
            tiers=["tier_low_8g"],
        )
        registry = ModelRegistry.from_entries([entry], allow_local_test_urls=True)
        models_dir = tmp_path / "models"
        manager = ModelManager(
            registry=registry,
            repo=repo,
            hub=EventHub(),
            models_dir=models_dir,
        )

        async with httpx.AsyncClient(trust_env=False) as client:
            with pytest.raises(RigSlateError) as first_exc:
                await manager.download_model(
                    entry.model_id,
                    client=client,
                    allow_local_test_url=True,
                )
            assert first_exc.value.error_code == "DOWNLOAD_FAILED"

            part_path = models_dir / ".downloads" / f"{entry.model_id}.part"
            assert part_path.is_file()
            assert part_path.stat().st_size == first_cutoff

            dest_path = models_dir / entry.target_subdir / entry.filename
            assert not dest_path.exists()

            status = await manager.download_model(
                entry.model_id,
                client=client,
                allow_local_test_url=True,
            )

        assert len(server_state.requests) == 2
        assert server_state.requests[0]["status"] == 200
        assert server_state.requests[0]["range"] is None
        assert server_state.requests[1]["status"] == 206
        assert server_state.requests[1]["range"] == f"bytes={first_cutoff}-"
        assert server_state.requests[1]["bytes_sent"] == len(payload) - first_cutoff

        assert status.installed is True
        assert status.status == "installed"
        assert status.local_rel_path == f"{entry.target_subdir}/{entry.filename}"
        assert status.installed_size_bytes == len(payload)
        assert status.verified_at is not None

        assert dest_path.is_file()
        assert not part_path.exists()
        assert dest_path.read_bytes() == payload

        db_row = await repo.get_installed_model(entry.model_id)
        assert db_row is not None
        assert db_row["sha256"] == expected_sha
        assert db_row["size_bytes"] == len(payload)
        assert db_row["local_rel_path"] == "diffusion_models/wan22_resume_test.safetensors"


@pytest.mark.asyncio
async def test_model_downloader_checksum_mismatch_discards_corrupt_part(
    tmp_path: Path,
) -> None:
    repo = await _make_repo(tmp_path)
    corrupt_payload = b"corrupted-weight-bytes-" * 1024
    wrong_sha = "0" * 64
    route_path = "/weights/corrupt_model.safetensors"

    with _local_range_http_server({route_path: corrupt_payload}) as (base_url, _):
        entry = RegistryModelEntry(
            model_id="corrupt_model",
            name="Corrupt Test Model",
            kind="camera_lora",
            repo_id="local/test",
            filename="corrupt_model.safetensors",
            target_subdir="loras",
            download_url=f"{base_url}{route_path}",
            mirror_urls=[],
            size_bytes=len(corrupt_payload),
            sha256=wrong_sha,
            license="MIT",
            requires_auth=False,
            min_vram_gb=8,
            tiers=["tier_low_8g"],
        )
        registry = ModelRegistry.from_entries([entry], allow_local_test_urls=True)
        models_dir = tmp_path / "models"
        manager = ModelManager(
            registry=registry,
            repo=repo,
            hub=EventHub(),
            models_dir=models_dir,
        )

        async with httpx.AsyncClient(trust_env=False) as client:
            with pytest.raises(ModelIntegrityError) as exc_info:
                await manager.download_model(
                    entry.model_id,
                    client=client,
                    allow_local_test_url=True,
                )

        assert exc_info.value.error_code == "CHECKSUM_MISMATCH"

        part_path = models_dir / ".downloads" / f"{entry.model_id}.part"
        dest_path = models_dir / entry.target_subdir / entry.filename
        assert not part_path.exists()
        assert not dest_path.exists()
        assert await repo.get_installed_model(entry.model_id) is None

        listed = await manager.list_models()
        assert len(listed) == 1
        assert listed[0].installed is False
        assert listed[0].status == "failed"
        assert listed[0].error_code == "CHECKSUM_MISMATCH"


@pytest.mark.asyncio
async def test_verify_installed_model_catches_tampering_and_delete_enforces_active_conflict(
    tmp_path: Path,
) -> None:
    repo = await _make_repo(tmp_path)
    payload = b"valid-safetensors-header-and-weights" * 256
    expected_sha = hashlib.sha256(payload).hexdigest()
    route_path = "/weights/tamper_check.safetensors"

    with _local_range_http_server({route_path: payload}) as (base_url, _):
        entry = RegistryModelEntry(
            model_id="tamper_check_lora",
            name="Tamper Check LoRA",
            kind="camera_lora",
            repo_id="local/test",
            filename="tamper_check.safetensors",
            target_subdir="loras",
            download_url=f"{base_url}{route_path}",
            mirror_urls=[],
            size_bytes=len(payload),
            sha256=expected_sha,
            license="Apache-2.0",
            requires_auth=False,
            min_vram_gb=8,
            tiers=["tier_low_8g"],
        )
        registry = ModelRegistry.from_entries([entry], allow_local_test_urls=True)
        models_dir = tmp_path / "models"
        manager = ModelManager(
            registry=registry,
            repo=repo,
            hub=EventHub(),
            models_dir=models_dir,
        )

        with pytest.raises(ModelMissingError):
            await manager.verify_installed_model(entry.model_id)

        async with httpx.AsyncClient(trust_env=False) as client:
            await manager.download_model(
                entry.model_id,
                client=client,
                allow_local_test_url=True,
            )

    verified = await manager.verify_installed_model(entry.model_id)
    assert verified["verified"] is True
    assert verified["sha256"] == expected_sha
    assert verified["size_bytes"] == len(payload)

    dest_path = models_dir / entry.target_subdir / entry.filename
    tampered_bytes = bytearray(dest_path.read_bytes())
    tampered_bytes[0] ^= 0xFF
    await asyncio.to_thread(dest_path.write_bytes, bytes(tampered_bytes))

    with pytest.raises(ModelIntegrityError) as tamper_exc:
        await manager.verify_installed_model(entry.model_id)
    assert tamper_exc.value.error_code == "CHECKSUM_MISMATCH"

    after_tamper = await manager.list_models()
    assert after_tamper[0].status == "corrupted"
    assert after_tamper[0].error_code == "CHECKSUM_MISMATCH"

    with pytest.raises(ConflictError) as conflict_exc:
        await manager.delete_model(
            entry.model_id,
            active_model_ids={entry.model_id, "other_active_model"},
        )
    assert conflict_exc.value.error_code == "CONFLICT"
    assert conflict_exc.value.status_code == 409
    assert dest_path.is_file()
    assert await repo.get_installed_model(entry.model_id) is not None

    await manager.delete_model(entry.model_id, active_model_ids={"unrelated_model"})
    assert not dest_path.exists()
    assert await repo.get_installed_model(entry.model_id) is None

    after_delete = await manager.list_models()
    assert after_delete[0].installed is False
    assert after_delete[0].status == "not_installed"


@pytest.mark.asyncio
async def test_model_manager_disk_usage_breakdown_by_kind_and_partials(
    tmp_path: Path,
) -> None:
    repo = await _make_repo(tmp_path)
    dit_payload = b"D" * 16384
    lora_payload = b"L" * 4096
    vae_payload = b"V" * 8192
    part_payload = b"P" * 2048

    files = {
        "/weights/dit.gguf": dit_payload,
        "/weights/lora.safetensors": lora_payload,
        "/weights/vae.safetensors": vae_payload,
    }

    with _local_range_http_server(files) as (base_url, _):
        entries = [
            RegistryModelEntry(
                model_id="usage_dit",
                name="Usage DiT",
                kind="dit",
                repo_id="local/test",
                filename="dit.gguf",
                target_subdir="diffusion_models",
                download_url=f"{base_url}/weights/dit.gguf",
                mirror_urls=[],
                size_bytes=len(dit_payload),
                sha256=hashlib.sha256(dit_payload).hexdigest(),
                license="Apache-2.0",
                requires_auth=False,
                min_vram_gb=8,
                tiers=["tier_low_8g"],
            ),
            RegistryModelEntry(
                model_id="usage_lora",
                name="Usage LoRA",
                kind="camera_lora",
                repo_id="local/test",
                filename="lora.safetensors",
                target_subdir="loras",
                download_url=f"{base_url}/weights/lora.safetensors",
                mirror_urls=[],
                size_bytes=len(lora_payload),
                sha256=hashlib.sha256(lora_payload).hexdigest(),
                license="MIT",
                requires_auth=False,
                min_vram_gb=8,
                tiers=["tier_low_8g"],
            ),
            RegistryModelEntry(
                model_id="usage_vae",
                name="Usage VAE",
                kind="vae",
                repo_id="local/test",
                filename="vae.safetensors",
                target_subdir="vae",
                download_url=f"{base_url}/weights/vae.safetensors",
                mirror_urls=[],
                size_bytes=len(vae_payload),
                sha256=hashlib.sha256(vae_payload).hexdigest(),
                license="Apache-2.0",
                requires_auth=False,
                min_vram_gb=8,
                tiers=["tier_low_8g"],
            ),
        ]
        registry = ModelRegistry.from_entries(entries, allow_local_test_urls=True)
        models_dir = tmp_path / "models"
        manager = ModelManager(
            registry=registry,
            repo=repo,
            hub=EventHub(),
            models_dir=models_dir,
        )

        async with httpx.AsyncClient(trust_env=False) as client:
            for item in entries:
                await manager.download_model(
                    item.model_id,
                    client=client,
                    allow_local_test_url=True,
                )

    partial_file = models_dir / ".downloads" / "in_progress.part"
    partial_file.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(partial_file.write_bytes, part_payload)

    usage = await manager.disk_usage()
    assert usage.models_dir == str(models_dir.resolve(strict=False))
    assert usage.by_kind == {
        "dit": len(dit_payload),
        "camera_lora": len(lora_payload),
        "vae": len(vae_payload),
    }
    assert usage.total_installed_bytes == len(dit_payload) + len(lora_payload) + len(vae_payload)
    assert usage.partial_downloads_bytes == len(part_payload)
    assert usage.installed_model_count == 3
    assert usage.disk_free_bytes > 0
    assert usage.disk_total_bytes >= usage.disk_free_bytes
