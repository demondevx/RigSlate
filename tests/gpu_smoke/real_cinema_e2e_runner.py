"""Reproducible CUDA GPU end-to-end cinema inference runner for RigSlate.

Usage:
    python -m tests.gpu_smoke.real_cinema_e2e_runner \\
        --cache-dir /content/drive/MyDrive/RigSlateCache \\
        --comfyui-url http://127.0.0.1:8188

Executes the full two-stage RigSlate pipeline against a live loopback ComfyUI server on
an attached NVIDIA CUDA GPU:
  1. Verifies CUDA GPU hardware and resolves/downloads ungated weights with resumable
     HTTP streaming and SHA-256 verification via ModelRegistry and ModelManager.
  2. Stage A: compiles and renders a FLUX.1-schnell start frame via WorkflowCompiler and
     ComfyUIAdapter, validates non-black image statistics, and flushes GPU VRAM via /free.
  3. Stage B: uploads the start frame, compiles and renders a camera-controlled Wan I2V
     video take, ensures +faststart H.264/yuv420p MP4 delivery, extracts three JPEG
     keyframes, verifies real temporal camera motion with Pillow, and writes
     real_cinema_report.json.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import csv
import hashlib
import importlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from PIL import Image, ImageChops, ImageStat, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_SRC_DIR = REPO_ROOT / "apps" / "server"
if SERVER_SRC_DIR.is_dir() and str(SERVER_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_SRC_DIR))

from rigslate_server.api.presets import load_presets_registry  # noqa: E402
from rigslate_server.compiler import WorkflowCompiler  # noqa: E402
from rigslate_server.db.database import Database  # noqa: E402
from rigslate_server.db.repositories import Repository  # noqa: E402
from rigslate_server.engines.base import OutputRef  # noqa: E402
from rigslate_server.engines.comfyui_adapter import (  # noqa: E402
    ComfyUIAdapter,
    is_cuda_oom_message,
)
from rigslate_server.errors import ModelIntegrityError, RigSlateError  # noqa: E402
from rigslate_server.hardware.profiler import classify_tier  # noqa: E402
from rigslate_server.media.ffmpeg import (  # noqa: E402
    clamp_wan_frame_count,
    compute_sha256,
    find_ffmpeg,
    find_ffprobe,
    remux_mp4_atomic,
    snap_to_stride,
    write_sidecar_json,
)
from rigslate_server.models.downloader import ModelManager  # noqa: E402
from rigslate_server.models.registry import ModelRegistry, RegistryModelEntry  # noqa: E402
from rigslate_server.schemas import HardwareTierId  # noqa: E402
from rigslate_server.security import validate_engine_url  # noqa: E402
from rigslate_server.ws_hub import EventHub  # noqa: E402

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NO_CUDA_GPU = 2

DEFAULT_CACHE_DIR = Path("/content/drive/MyDrive/RigSlateCache")
DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
DEFAULT_PRESET_ID = "dolly_push_in"
DEFAULT_ENGINE_BACKEND: Literal["wan21_i2v", "wan22_i2v"] = "wan21_i2v"
DEFAULT_PROMPT = (
    "cinematic 35mm film shot of a lone motorcyclist standing beside a dark cafe racer "
    "in a rain-slicked neon alleyway at midnight, volumetric warm amber and cool cyan rim "
    "light reflecting on wet cobblestones, mist drifting through air, shallow depth of "
    "field, photorealistic cinema camera"
)
DEFAULT_NEGATIVE_PROMPT = (
    "static camera, frozen frame, blurry, distorted, jittery camera, temporal flickering, "
    "overexposed, watermark, text, low quality, artifacts"
)
DEFAULT_WIDTH = 832
DEFAULT_HEIGHT = 480
DEFAULT_DURATION_SEC = 4
DEFAULT_FPS = 16
DEFAULT_STEPS_NATIVE = 20
DEFAULT_STEPS_DISTILL = 8
DEFAULT_SEED = 20260420
DEFAULT_TIMEOUT_SEC = 900.0
DEFAULT_MOTION_INTENSITY = 0.95
DEFAULT_LENS_MM = 35
DEFAULT_SPEED_CURVE = "ease_in_out"

WAN_NATIVE_CFG = 5.0
WAN_DISTILL_CFG = 1.5
WAN_NATIVE_SHIFT = 8.0
WAN_DISTILL_SHIFT = 5.0
FLUX_MODEL_ID = "flux1_schnell_fp8"
WAN21_DIT_MODEL_ID = "wan21_i2v_14b_720p_fp8"
WAN22_DIT_MODEL_ID = "wan22_i2v_14b_fp8_e4m3fn"
UMT5_MODEL_ID = "umt5_xxl_fp8_e4m3fn"
WAN_VAE_MODEL_ID = "wan21_vae_fp16"
CLIP_VISION_MODEL_ID = "clip_vision_h_fp16"
WAN21_DISTILL_MODEL_ID = "wan_lightx2v_rank32_lora"
WAN22_DISTILL_MODEL_ID = "wan_lightx2v_lightning_lora"

MIN_VERIFIED_FRAMES = 49
MIN_VERIFIED_DURATION_SEC = 3.0
MIN_IMAGE_MEAN_LUMA = 10.0
MIN_IMAGE_STD_LUMA = 8.0
MIN_MOTION_DIFF_START_TO_END = 2.0
MAX_DOWNLOAD_ATTEMPTS = 3

MODEL_SUBDIRS: tuple[str, ...] = (
    "checkpoints",
    "diffusion_models",
    "loras",
    "vae",
    "text_encoders",
    "clip_vision",
    "upscale_models",
)

REQUIRED_COMFYUI_NODES: tuple[str, ...] = (
    "CheckpointLoaderSimple",
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "CLIPVisionLoader",
    "CLIPVisionEncode",
    "LoraLoaderModelOnly",
    "LoadImage",
    "CLIPTextEncode",
    "EmptySD3LatentImage",
    "ModelSamplingSD3",
    "WanImageToVideo",
    "KSampler",
    "VAEDecode",
    "SaveImage",
    "VHS_VideoCombine",
)

REPORT_FILENAME = "real_cinema_report.json"
START_FRAME_FILENAME = "start_frame.png"
FINAL_VIDEO_FILENAME = "real_take.mp4"
KEYFRAME_FILENAMES: tuple[str, str, str] = ("frame_start.jpg", "frame_mid.jpg", "frame_end.jpg")


class CudaRuntimeRequiredError(RuntimeError):
    """Raised when no active NVIDIA CUDA GPU is available."""


@dataclass(frozen=True, slots=True)
class GpuInfo:
    """Normalized CUDA GPU hardware telemetry discovered at startup."""

    name: str
    driver_version: str | None
    cuda_version: str | None
    compute_capability: str | None
    vram_total_mb: int
    vram_free_mb: int
    effective_vram_mb: int
    detected_tier: HardwareTierId
    platform: str
    device_count: int
    bf16_supported: bool | None
    torch_installed: bool


@dataclass(frozen=True, slots=True)
class WeightRecord:
    """Verification and transfer record for a single registry model artifact."""

    model_id: str
    filename: str
    target_subdir: str
    local_path: str
    size_bytes: int
    expected_size_bytes: int
    sha256: str
    expected_sha256: str
    status: Literal["downloaded", "cached_verified", "skipped"]
    duration_sec: float


@dataclass(frozen=True, slots=True)
class StepTiming:
    """Sampling step timestamp recorded from live ComfyUI WebSocket progress."""

    step: int
    total_steps: int
    elapsed_sec: float


@dataclass(frozen=True, slots=True)
class KeyframeStats:
    """Image quality statistics computed on an extracted JPEG keyframe."""

    path: str
    timestamp_sec: float
    width: int
    height: int
    mean_luma: float
    std_luma: float
    rgb_mean: tuple[float, float, float]
    file_size_bytes: int


@dataclass(frozen=True, slots=True)
class RunnerConfig:
    """Resolved CLI configuration for an end-to-end cinema render run."""

    cache_dir: Path
    comfyui_url: str
    output_dir: Path
    preset_id: str
    engine_backend: Literal["wan21_i2v", "wan22_i2v"]
    prompt: str
    start_frame_prompt: str
    width: int
    height: int
    duration_sec: int
    steps: int
    use_distill: bool
    seed: int
    skip_start_frame_if_exists: bool
    timeout_sec: float


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _log(section: str, message: str) -> None:
    print(f"[{section}] {message}", flush=True)


def _derive_aspect_ratio(width: int, height: int) -> str:
    if width == height:
        return "1:1"
    if height > width:
        return "9:16"
    if (width / float(height)) >= 2.1:
        return "2.39:1"
    return "16:9"


def _compute_graph_hash(graph: dict[str, Any]) -> str:
    clean_graph = {key: value for key, value in graph.items() if not str(key).startswith("_")}
    canonical = json.dumps(clean_graph, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _probe_nvidia_smi() -> tuple[str, int, int, str | None, int] | None:
    """Query nvidia-smi for GPU name, total/free MiB, driver version, and device count."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None

    try:
        result = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if result.returncode != 0 or not result.stdout.strip():
        return None

    best: tuple[str, int, int, str | None] | None = None
    device_count = 0
    for raw_line in result.stdout.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        row = next(csv.reader([stripped]), [])
        if len(row) < 4:
            continue
        name = ",".join(row[:-3]).strip() or "NVIDIA GPU"
        driver_ver = row[-1].strip() or None
        try:
            total_mib = int(float(row[-3].strip()))
            free_mib = int(float(row[-2].strip()))
        except ValueError:
            continue
        if total_mib <= 0 or free_mib < 0:
            continue
        device_count += 1
        if best is None or (total_mib, free_mib) > (best[1], best[2]):
            best = (name, total_mib, free_mib, driver_ver)

    if best is None:
        return None
    return (best[0], best[1], best[2], best[3], device_count)


def detect_cuda_gpu() -> GpuInfo:
    """Detect an active NVIDIA CUDA GPU via nvidia-smi and PyTorch (when installed)."""
    smi_info = _probe_nvidia_smi()

    torch_mod: Any | None = None
    try:
        torch_mod = importlib.import_module("torch")
    except ImportError:
        torch_mod = None

    torch_installed = torch_mod is not None
    cuda_version: str | None = None
    compute_capability: str | None = None
    bf16_supported: bool | None = None
    torch_name = ""
    torch_total_mb = 0
    torch_free_mb = 0
    torch_device_count = 0

    if torch_mod is not None:
        cuda_available = bool(torch_mod.cuda.is_available())
        torch_device_count = int(torch_mod.cuda.device_count()) if cuda_available else 0
        if not cuda_available or torch_device_count < 1:
            smi_hint = (
                f"nvidia-smi detected '{smi_info[0]}' ({smi_info[1]} MiB)"
                if smi_info is not None
                else "nvidia-smi did not detect an NVIDIA GPU"
            )
            raise CudaRuntimeRequiredError(
                "PyTorch is installed but no active CUDA GPU is available "
                f"(torch.cuda.is_available()={cuda_available}, device_count={torch_device_count}; "
                f"{smi_hint}). Attach an NVIDIA CUDA GPU runtime and rerun."
            )

        props = torch_mod.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch_mod.cuda.mem_get_info(0)
        torch_total_mb = int(total_bytes // (1024 * 1024))
        torch_free_mb = int(free_bytes // (1024 * 1024))
        torch_name = str(torch_mod.cuda.get_device_name(0)).strip()
        compute_capability = f"{props.major}.{props.minor}"
        cuda_version = str(torch_mod.version.cuda) if torch_mod.version.cuda else None
        bf16_supported = bool(
            hasattr(torch_mod.cuda, "is_bf16_supported") and torch_mod.cuda.is_bf16_supported()
        )
    elif smi_info is None:
        raise CudaRuntimeRequiredError(
            "No NVIDIA CUDA GPU detected via nvidia-smi and PyTorch is not installed. "
            "Run this script on a CUDA-enabled GPU host."
        )

    driver_version: str | None = None
    if smi_info is not None:
        smi_name, smi_total_mb, smi_free_mb, driver_version, smi_count = smi_info
        gpu_name = torch_name or smi_name
        vram_total_mb = smi_total_mb if smi_total_mb > 0 else torch_total_mb
        vram_free_mb = smi_free_mb if smi_free_mb > 0 else torch_free_mb
        device_count = max(torch_device_count, smi_count)
    else:
        gpu_name = torch_name or "NVIDIA CUDA GPU"
        vram_total_mb = torch_total_mb
        vram_free_mb = torch_free_mb
        device_count = torch_device_count

    host_platform = platform.system().lower()
    detected_tier, effective_vram_mb = classify_tier(
        vram_total_mb,
        platform_name=host_platform,
    )
    return GpuInfo(
        name=gpu_name,
        driver_version=driver_version,
        cuda_version=cuda_version,
        compute_capability=compute_capability,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        effective_vram_mb=effective_vram_mb,
        detected_tier=detected_tier,
        platform=host_platform,
        device_count=device_count,
        bf16_supported=bf16_supported,
        torch_installed=torch_installed,
    )


def _ensure_directories_sync(cache_dir: Path, output_dir: Path) -> Path:
    models_dir = cache_dir / "models"
    for subdir in MODEL_SUBDIRS:
        (models_dir / subdir).mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def _build_runner_registry(models_manifest_path: Path) -> ModelRegistry:
    """Load registry/models.json and place flux1_schnell_fp8 under checkpoints/."""
    base_registry = ModelRegistry(models_manifest_path)
    entries: list[RegistryModelEntry] = []
    for entry in base_registry.list_entries():
        if entry.model_id == FLUX_MODEL_ID:
            entries.append(entry.model_copy(update={"target_subdir": "checkpoints"}))
        else:
            entries.append(entry)
    return ModelRegistry.from_entries(entries)


def _prepare_flux_checkpoint_sync(models_dir: Path, entry: RegistryModelEntry) -> str:
    """Reuse flux1-schnell-fp8.safetensors from diffusion_models/ if already cached there."""
    ckpt_path = models_dir / "checkpoints" / entry.filename
    diff_path = models_dir / "diffusion_models" / entry.filename

    if ckpt_path.is_file() and ckpt_path.stat().st_size == entry.size_bytes:
        return "already_in_checkpoints"

    if not diff_path.is_file() or diff_path.stat().st_size != entry.size_bytes:
        return "not_cached_yet"

    # Prefer a zero-copy symlink into checkpoints/; fall back to atomic rename on FUSE mounts
    # (such as Google Drive on Colab) that disallow POSIX symlinks.
    if ckpt_path.is_symlink() or ckpt_path.exists():
        with contextlib.suppress(OSError):
            ckpt_path.unlink()
    try:
        os.symlink(diff_path, ckpt_path)
        return "symlinked_from_diffusion_models"
    except OSError:
        os.replace(diff_path, ckpt_path)
        with contextlib.suppress(OSError):
            os.symlink(ckpt_path, diff_path)
        return "moved_from_diffusion_models"


def _ensure_flux_diffusion_symlink_sync(models_dir: Path, entry: RegistryModelEntry) -> str:
    """Expose checkpoints/flux1-schnell-fp8.safetensors under diffusion_models/ when supported."""
    ckpt_path = models_dir / "checkpoints" / entry.filename
    diff_path = models_dir / "diffusion_models" / entry.filename

    if not ckpt_path.is_file():
        return "checkpoint_missing"
    if diff_path.is_file() and diff_path.stat().st_size == entry.size_bytes:
        return "already_present"
    if diff_path.is_symlink():
        with contextlib.suppress(OSError):
            diff_path.unlink()

    try:
        os.symlink(ckpt_path, diff_path)
        return "symlink_created"
    except OSError as exc:
        return f"symlink_unsupported ({exc.strerror or type(exc).__name__})"


class _DownloadProgressHub(EventHub):
    """EventHub subclass printing ModelManager transfer progress every 10% with MiB/s."""

    def __init__(self) -> None:
        super().__init__()
        self._last_pct_bucket: dict[str, int] = {}
        self._last_status: dict[str, str] = {}

    def reset_model(self, model_id: str) -> None:
        self._last_pct_bucket.pop(model_id, None)
        self._last_status.pop(model_id, None)

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        await super().broadcast(event_type, payload)
        if event_type != "download.progress":
            return

        model_id = str(payload.get("model_id") or "")
        status = str(payload.get("status") or "")
        bytes_done = int(payload.get("bytes_done") or 0)
        bytes_total = int(payload.get("bytes_total") or 0)
        speed_bps = int(payload.get("speed_bps") or 0)

        pct = (100.0 * bytes_done / bytes_total) if bytes_total > 0 else 0.0
        bucket = min(100, int(pct // 10) * 10)
        prev_bucket = self._last_pct_bucket.get(model_id, -1)
        prev_status = self._last_status.get(model_id, "")

        if status == "downloading":
            if bucket > prev_bucket or prev_status != "downloading":
                self._last_pct_bucket[model_id] = bucket
                self._last_status[model_id] = status
                done_mib = bytes_done / (1024.0 * 1024.0)
                total_mib = bytes_total / (1024.0 * 1024.0)
                speed_mibs = speed_bps / (1024.0 * 1024.0)
                _log(
                    "weights",
                    f"{model_id}: {pct:5.1f}% ({done_mib:,.1f} / {total_mib:,.1f} MiB) "
                    f"@ {speed_mibs:.2f} MiB/s",
                )
        elif status in {"verifying", "completed", "failed"} and status != prev_status:
            self._last_status[model_id] = status
            if status == "verifying":
                _log("weights", f"{model_id}: transfer finished, verifying SHA-256...")
            elif status == "completed":
                total_mib = bytes_total / (1024.0 * 1024.0)
                _log("weights", f"{model_id}: SHA-256 verified ({total_mib:,.1f} MiB)")
            elif status == "failed":
                _log("weights", f"{model_id}: download attempt failed")


def _validate_start_frame_sync(
    image_path: Path,
    *,
    expected_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    if not image_path.is_file():
        raise FileNotFoundError(f"Start frame PNG not found: {image_path}")

    try:
        with Image.open(image_path) as img:
            img.load()
            width, height = img.size
            rgb_img = img.convert("RGB")
            gray_img = rgb_img.convert("L")
            gray_stat = ImageStat.Stat(gray_img)
            rgb_stat = ImageStat.Stat(rgb_img)
            mean_luma = round(float(gray_stat.mean[0]), 3)
            std_luma = round(float(gray_stat.stddev[0]), 3)
            rgb_mean = (
                round(float(rgb_stat.mean[0]), 3),
                round(float(rgb_stat.mean[1]), 3),
                round(float(rgb_stat.mean[2]), 3),
            )
    except (OSError, UnidentifiedImageError) as exc:
        raise RuntimeError(f"Start frame '{image_path}' is not a readable image: {exc}") from exc

    if expected_size is not None and (width, height) != expected_size:
        raise AssertionError(
            f"Start frame dimensions mismatch: got {width}x{height}, "
            f"expected {expected_size[0]}x{expected_size[1]}"
        )
    if width < 256 or height < 256:
        raise AssertionError(f"Start frame dimensions too small: {width}x{height}")
    if mean_luma < MIN_IMAGE_MEAN_LUMA:
        raise AssertionError(
            f"Start frame appears black: mean_luma={mean_luma} < {MIN_IMAGE_MEAN_LUMA}"
        )
    if std_luma < MIN_IMAGE_STD_LUMA:
        raise AssertionError(
            f"Start frame lacks visual contrast/texture: std_luma={std_luma} < {MIN_IMAGE_STD_LUMA}"
        )

    return {
        "width": int(width),
        "height": int(height),
        "mean_luma": mean_luma,
        "std_luma": std_luma,
        "rgb_mean": list(rgb_mean),
        "file_size_bytes": int(image_path.stat().st_size),
    }


def _resolve_required_model_ids(
    *,
    engine_backend: Literal["wan21_i2v", "wan22_i2v"],
    camera_lora_model_id: str,
    use_distill: bool,
    need_start_frame_weights: bool,
) -> list[str]:
    model_ids: list[str] = []
    if need_start_frame_weights:
        model_ids.append(FLUX_MODEL_ID)

    if engine_backend == "wan21_i2v":
        model_ids.extend(
            [
                WAN21_DIT_MODEL_ID,
                UMT5_MODEL_ID,
                WAN_VAE_MODEL_ID,
                CLIP_VISION_MODEL_ID,
            ]
        )
        if use_distill:
            model_ids.append(WAN21_DISTILL_MODEL_ID)
    else:
        model_ids.extend(
            [
                WAN22_DIT_MODEL_ID,
                UMT5_MODEL_ID,
                WAN_VAE_MODEL_ID,
            ]
        )
        if use_distill:
            model_ids.append(WAN22_DISTILL_MODEL_ID)

    if camera_lora_model_id not in model_ids:
        model_ids.append(camera_lora_model_id)

    return model_ids


def _file_size_sync(path: Path) -> int:
    return path.stat().st_size if path.is_file() else -1


def _unlink_quietly_sync(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


async def ensure_required_weights(
    *,
    registry: ModelRegistry,
    models_dir: Path,
    model_ids: list[str],
) -> tuple[list[WeightRecord], str]:
    """Download missing or mismatched weights via ModelManager and verify SHA-256 digests."""
    # Place the SQLite tracking DB on local temp storage rather than a network/FUSE mount
    # so WAL mode never fails with FUSE shared-memory lock errors.
    db_path = Path(tempfile.gettempdir()) / f"rigslate_e2e_{os.getpid()}.sqlite3"
    db = Database(db_path)
    await db.initialize()
    repo = Repository(db)
    hub = _DownloadProgressHub()
    manager = ModelManager(
        registry=registry,
        repo=repo,
        hub=hub,
        models_dir=models_dir,
    )

    records: list[WeightRecord] = []
    flux_symlink_status = "not_requested"

    try:
        for model_id in model_ids:
            entry = registry.get_entry(model_id)
            dest_path = registry.resolve_local_path(entry, models_dir)
            item_start = time.monotonic()

            if model_id == FLUX_MODEL_ID:
                prep_status = await asyncio.to_thread(
                    _prepare_flux_checkpoint_sync,
                    models_dir,
                    entry,
                )
                if prep_status != "not_cached_yet":
                    _log("weights", f"{model_id}: checkpoint cache state = {prep_status}")

            existing_size = await asyncio.to_thread(_file_size_sync, dest_path)
            status_label: Literal["downloaded", "cached_verified", "skipped"] = "downloaded"
            verified_sha256 = ""

            if existing_size == entry.size_bytes:
                size_mib = existing_size / (1024.0 * 1024.0)
                _log(
                    "weights",
                    f"{model_id}: found cached file ({size_mib:,.1f} MiB), verifying SHA-256...",
                )
                try:
                    verify_info = await manager.verify_installed_model(model_id)
                    verified_sha256 = str(verify_info["sha256"])
                    status_label = "cached_verified"
                    _log("weights", f"{model_id}: cached SHA-256 verified")
                except ModelIntegrityError as exc:
                    _log(
                        "weights",
                        f"{model_id}: cached checksum mismatch ({exc.message}), re-downloading...",
                    )
                    await asyncio.to_thread(_unlink_quietly_sync, dest_path)
                    existing_size = -1

            if status_label != "cached_verified":
                if existing_size >= 0 and existing_size != entry.size_bytes:
                    _log(
                        "weights",
                        f"{model_id}: size mismatch ({existing_size} != {entry.size_bytes} bytes), "
                        "removing incomplete file and downloading...",
                    )
                    await asyncio.to_thread(_unlink_quietly_sync, dest_path)
                else:
                    expected_mib = entry.size_bytes / (1024.0 * 1024.0)
                    _log(
                        "weights",
                        f"{model_id}: downloading {entry.filename} ({expected_mib:,.1f} MiB)...",
                    )

                last_error: Exception | None = None
                for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
                    hub.reset_model(model_id)
                    try:
                        dl_status = await manager.download_model(model_id)
                        if not dl_status.installed:
                            raise RuntimeError(
                                f"ModelManager finished without installing '{model_id}' "
                                f"(status={dl_status.status})."
                            )
                        verified_sha256 = dl_status.sha256
                        last_error = None
                        break
                    except (RigSlateError, httpx.HTTPError) as exc:
                        last_error = exc
                        if attempt < MAX_DOWNLOAD_ATTEMPTS:
                            _log(
                                "weights",
                                f"{model_id}: attempt {attempt}/{MAX_DOWNLOAD_ATTEMPTS} failed "
                                f"({exc}); resuming in 3s...",
                            )
                            await asyncio.sleep(3.0)
                        else:
                            raise

                if last_error is not None:
                    raise last_error

            final_size = await asyncio.to_thread(_file_size_sync, dest_path)
            if final_size != entry.size_bytes:
                raise ModelIntegrityError(
                    f"Verified weight '{model_id}' has unexpected size {final_size} "
                    f"(expected {entry.size_bytes}).",
                    error_code="INVALID_SIZE",
                )

            if model_id == FLUX_MODEL_ID:
                flux_symlink_status = await asyncio.to_thread(
                    _ensure_flux_diffusion_symlink_sync,
                    models_dir,
                    entry,
                )

            elapsed_sec = round(time.monotonic() - item_start, 2)
            records.append(
                WeightRecord(
                    model_id=entry.model_id,
                    filename=entry.filename,
                    target_subdir=entry.target_subdir,
                    local_path=str(dest_path),
                    size_bytes=final_size,
                    expected_size_bytes=entry.size_bytes,
                    sha256=verified_sha256,
                    expected_sha256=entry.sha256,
                    status=status_label,
                    duration_sec=elapsed_sec,
                )
            )
    finally:
        await manager.shutdown()
        for suffix in ("", "-wal", "-shm"):
            await asyncio.to_thread(_unlink_quietly_sync, Path(f"{db_path}{suffix}"))

    return records, flux_symlink_status


def _node_schema_inputs(object_info: dict[str, Any], node_type: str) -> dict[str, Any]:
    node_meta = object_info.get(node_type)
    if not isinstance(node_meta, dict):
        return {}
    raw_input = node_meta.get("input")
    if not isinstance(raw_input, dict):
        return {}
    merged: dict[str, Any] = {}
    for section in ("required", "optional"):
        block = raw_input.get(section)
        if isinstance(block, dict):
            merged.update(block)
    return merged


def _node_accepts_input(object_info: dict[str, Any], node_type: str, input_name: str) -> bool:
    schema_inputs = _node_schema_inputs(object_info, node_type)
    if not schema_inputs:
        return True
    return input_name in schema_inputs


def _extract_combo_options(
    object_info: dict[str, Any],
    node_type: str,
    input_name: str,
) -> list[str] | None:
    schema_inputs = _node_schema_inputs(object_info, node_type)
    spec = schema_inputs.get(input_name)
    if not isinstance(spec, list) or not spec:
        return None
    first = spec[0]
    if isinstance(first, list):
        return [str(item) for item in first]
    if first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        raw_options = spec[1].get("options")
        if isinstance(raw_options, list):
            return [str(item) for item in raw_options]
    return None


def _resolve_comfyui_choice(
    object_info: dict[str, Any],
    *,
    node_type: str,
    input_name: str,
    desired: str,
) -> str:
    options = _extract_combo_options(object_info, node_type, input_name)
    if options is None:
        return desired
    if desired in options:
        return desired

    desired_basename = Path(desired.replace("\\", "/")).name
    for option in options:
        if Path(option.replace("\\", "/")).name == desired_basename:
            return option

    sample = ", ".join(options[:12]) if options else "<none>"
    raise RuntimeError(
        f"ComfyUI node '{node_type}' input '{input_name}' does not list '{desired}'. "
        f"Ensure ComfyUI extra_model_paths.yaml points to your cache models directory. "
        f"Available options ({len(options)}): {sample}"
    )


def _find_node_id_by_type(graph: dict[str, Any], class_type: str) -> str | None:
    for node_id, node in graph.items():
        if (
            not str(node_id).startswith("_")
            and isinstance(node, dict)
            and node.get("class_type") == class_type
        ):
            return str(node_id)
    return None


def _next_numeric_node_id(graph: dict[str, Any]) -> str:
    used = {
        int(key)
        for key in graph
        if isinstance(key, str) and not key.startswith("_") and key.isdigit()
    }
    candidate = 1
    while candidate in used:
        candidate += 1
    return str(candidate)


def _is_node_referenced(graph: dict[str, Any], target_node_id: str) -> bool:
    for node_id, node in graph.items():
        if str(node_id).startswith("_") or str(node_id) == target_node_id:
            continue
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for value in inputs.values():
            if isinstance(value, list) and len(value) == 2 and str(value[0]) == target_node_id:
                return True
    return False


def _reconcile_start_frame_graph(
    *,
    compiled_graph: dict[str, Any],
    flux_filename: str,
    object_info: dict[str, Any],
) -> tuple[dict[str, Any], tuple[int, int]]:
    """Ensure the FLUX.1-schnell start-frame graph loads cleanly as an all-in-one checkpoint."""
    graph = copy.deepcopy(compiled_graph)
    ckpt_choice = _resolve_comfyui_choice(
        object_info,
        node_type="CheckpointLoaderSimple",
        input_name="ckpt_name",
        desired=flux_filename,
    )

    ckpt_node_id = _find_node_id_by_type(graph, "CheckpointLoaderSimple")
    if ckpt_node_id is not None:
        graph[ckpt_node_id]["inputs"]["ckpt_name"] = ckpt_choice
    else:
        # Comfy-Org/flux1-schnell ships UNET + CLIP + VAE packed in one checkpoint file,
        # so rewire split UNETLoader/DualCLIPLoader/VAELoader templates to CheckpointLoaderSimple.
        unet_id = _find_node_id_by_type(graph, "UNETLoader")
        dual_clip_id = _find_node_id_by_type(graph, "DualCLIPLoader")
        vae_id = _find_node_id_by_type(graph, "VAELoader")

        loader_id = unet_id or "1"
        graph[loader_id] = {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ckpt_choice},
            "_meta": {"title": "Load FLUX.1-schnell FP8 Checkpoint"},
        }

        for node_id, node in list(graph.items()):
            if str(node_id).startswith("_") or not isinstance(node, dict):
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                continue
            for input_key, input_val in list(inputs.items()):
                if not (isinstance(input_val, list) and len(input_val) == 2):
                    continue
                ref_id = str(input_val[0])
                if unet_id is not None and ref_id == unet_id:
                    inputs[input_key] = [loader_id, 0]
                elif dual_clip_id is not None and ref_id == dual_clip_id:
                    inputs[input_key] = [loader_id, 1]
                elif vae_id is not None and ref_id == vae_id:
                    inputs[input_key] = [loader_id, 2]

        if dual_clip_id is not None and dual_clip_id != loader_id:
            graph.pop(dual_clip_id, None)
        if vae_id is not None and vae_id != loader_id:
            graph.pop(vae_id, None)

    latent_id = _find_node_id_by_type(graph, "EmptySD3LatentImage") or _find_node_id_by_type(
        graph, "EmptyLatentImage"
    )
    if latent_id is None:
        raise RuntimeError("Compiled FLUX start-frame graph is missing an empty latent node.")

    latent_inputs = graph[latent_id]["inputs"]
    target_w = int(latent_inputs["width"])
    target_h = int(latent_inputs["height"])
    return graph, (target_w, target_h)


def _reconcile_video_graph(
    *,
    compiled_graph: dict[str, Any],
    engine_backend: Literal["wan21_i2v", "wan22_i2v"],
    dit_filename: str,
    clip_filename: str,
    vae_filename: str,
    clip_vision_filename: str | None,
    camera_lora_filename: str,
    distill_lora_filename: str | None,
    width: int,
    height: int,
    frame_count: int,
    steps: int,
    cfg: float,
    seed: int,
    object_info: dict[str, Any],
) -> dict[str, Any]:
    """Align compiled Wan I2V graph with live ComfyUI node schemas and backend weights."""
    graph = copy.deepcopy(compiled_graph)

    unet_id = _find_node_id_by_type(graph, "UNETLoader")
    if unet_id is None:
        raise RuntimeError("Compiled Wan I2V graph is missing UNETLoader node.")
    unet_choice = _resolve_comfyui_choice(
        object_info,
        node_type="UNETLoader",
        input_name="unet_name",
        desired=dit_filename,
    )
    existing_dtype = str(graph[unet_id]["inputs"].get("weight_dtype") or "default")
    weight_dtype_options = _extract_combo_options(object_info, "UNETLoader", "weight_dtype")
    if weight_dtype_options is not None and existing_dtype not in weight_dtype_options:
        existing_dtype = "default" if "default" in weight_dtype_options else weight_dtype_options[0]
    graph[unet_id]["inputs"]["unet_name"] = unet_choice
    graph[unet_id]["inputs"]["weight_dtype"] = existing_dtype

    clip_id = _find_node_id_by_type(graph, "CLIPLoader")
    if clip_id is None:
        raise RuntimeError("Compiled Wan I2V graph is missing CLIPLoader node.")
    graph[clip_id]["inputs"]["clip_name"] = _resolve_comfyui_choice(
        object_info,
        node_type="CLIPLoader",
        input_name="clip_name",
        desired=clip_filename,
    )
    if not _node_accepts_input(object_info, "CLIPLoader", "device"):
        graph[clip_id]["inputs"].pop("device", None)

    vae_id = _find_node_id_by_type(graph, "VAELoader")
    if vae_id is None:
        raise RuntimeError("Compiled Wan I2V graph is missing VAELoader node.")
    graph[vae_id]["inputs"]["vae_name"] = _resolve_comfyui_choice(
        object_info,
        node_type="VAELoader",
        input_name="vae_name",
        desired=vae_filename,
    )

    load_image_id = _find_node_id_by_type(graph, "LoadImage")
    wan_id = _find_node_id_by_type(graph, "WanImageToVideo")
    ksampler_id = _find_node_id_by_type(graph, "KSampler")
    if load_image_id is None or wan_id is None or ksampler_id is None:
        raise RuntimeError(
            "Compiled Wan I2V graph is missing LoadImage, WanImageToVideo, or KSampler."
        )

    wan_inputs = graph[wan_id]["inputs"]
    wan_inputs["width"] = width
    wan_inputs["height"] = height
    wan_inputs["length"] = frame_count
    wan_inputs["batch_size"] = 1
    wan_inputs["start_image"] = [load_image_id, 0]
    if not _node_accepts_input(object_info, "WanImageToVideo", "tiled_encode"):
        wan_inputs.pop("tiled_encode", None)

    clip_vision_loader_id = _find_node_id_by_type(graph, "CLIPVisionLoader")
    clip_vision_encode_id = _find_node_id_by_type(graph, "CLIPVisionEncode")

    if engine_backend == "wan21_i2v":
        if clip_vision_filename is None:
            raise RuntimeError("Wan 2.1 I2V requires clip_vision_h_fp16 weights.")
        cv_choice = _resolve_comfyui_choice(
            object_info,
            node_type="CLIPVisionLoader",
            input_name="clip_name",
            desired=clip_vision_filename,
        )
        if clip_vision_loader_id is None:
            clip_vision_loader_id = _next_numeric_node_id(graph)
            graph[clip_vision_loader_id] = {
                "class_type": "CLIPVisionLoader",
                "inputs": {"clip_name": cv_choice},
                "_meta": {"title": "Load CLIP Vision H"},
            }
        else:
            graph[clip_vision_loader_id]["inputs"]["clip_name"] = cv_choice

        # Wan 2.1 I2V cross-attention requires CLIPVisionEncode embeddings of the start frame.
        if clip_vision_encode_id is None:
            clip_vision_encode_id = _next_numeric_node_id(graph)
            encode_inputs: dict[str, Any] = {
                "clip_vision": [clip_vision_loader_id, 0],
                "image": [load_image_id, 0],
            }
            if _node_accepts_input(object_info, "CLIPVisionEncode", "crop"):
                encode_inputs["crop"] = "center"
            graph[clip_vision_encode_id] = {
                "class_type": "CLIPVisionEncode",
                "inputs": encode_inputs,
                "_meta": {"title": "Encode Start Frame CLIP Vision"},
            }
        else:
            graph[clip_vision_encode_id]["inputs"]["clip_vision"] = [clip_vision_loader_id, 0]
            graph[clip_vision_encode_id]["inputs"]["image"] = [load_image_id, 0]
            if _node_accepts_input(object_info, "CLIPVisionEncode", "crop"):
                graph[clip_vision_encode_id]["inputs"].setdefault("crop", "center")

        wan_inputs["clip_vision_output"] = [clip_vision_encode_id, 0]
    else:
        wan_inputs.pop("clip_vision_output", None)
        if clip_vision_encode_id is not None:
            graph.pop(clip_vision_encode_id, None)
        if clip_vision_loader_id is not None and not _is_node_referenced(
            graph, clip_vision_loader_id
        ):
            graph.pop(clip_vision_loader_id, None)

    camera_lora_choice = _resolve_comfyui_choice(
        object_info,
        node_type="LoraLoaderModelOnly",
        input_name="lora_name",
        desired=camera_lora_filename,
    )

    lora_nodes = [
        node_id
        for node_id, node in graph.items()
        if not str(node_id).startswith("_")
        and isinstance(node, dict)
        and node.get("class_type") == "LoraLoaderModelOnly"
    ]
    camera_lora_id: str | None = None
    distill_lora_id: str | None = None

    for node_id in lora_nodes:
        lora_name = str(graph[node_id].get("inputs", {}).get("lora_name") or "")
        if Path(lora_name.replace("\\", "/")).name == Path(camera_lora_filename).name:
            camera_lora_id = node_id
        else:
            distill_lora_id = node_id

    if camera_lora_id is None:
        camera_lora_id = lora_nodes[-1] if lora_nodes else _next_numeric_node_id(graph)
        if camera_lora_id not in graph:
            graph[camera_lora_id] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": [unet_id, 0],
                    "lora_name": camera_lora_choice,
                    "strength_model": DEFAULT_MOTION_INTENSITY,
                },
                "_meta": {"title": "Camera Motion LoRA"},
            }
        if distill_lora_id == camera_lora_id:
            distill_lora_id = None

    current_model_ref: list[Any] = [unet_id, 0]
    if distill_lora_filename is not None:
        distill_choice = _resolve_comfyui_choice(
            object_info,
            node_type="LoraLoaderModelOnly",
            input_name="lora_name",
            desired=distill_lora_filename,
        )
        if distill_lora_id is None:
            distill_lora_id = _next_numeric_node_id(graph)
        graph[distill_lora_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": current_model_ref,
                "lora_name": distill_choice,
                "strength_model": 1.0,
            },
            "_meta": {"title": "LightX2V Step-Distillation LoRA"},
        }
        current_model_ref = [distill_lora_id, 0]
    elif distill_lora_id is not None:
        graph.pop(distill_lora_id, None)

    graph[camera_lora_id]["inputs"]["model"] = current_model_ref
    graph[camera_lora_id]["inputs"]["lora_name"] = camera_lora_choice
    current_model_ref = [camera_lora_id, 0]

    # Wan rectified flow uses ModelSamplingSD3 shift; preserve compiler shift when present.
    default_shift = WAN_DISTILL_SHIFT if distill_lora_filename is not None else WAN_NATIVE_SHIFT
    sampling_shift_id = _find_node_id_by_type(graph, "ModelSamplingSD3")
    if sampling_shift_id is None:
        sampling_shift_id = _next_numeric_node_id(graph)
        graph[sampling_shift_id] = {
            "class_type": "ModelSamplingSD3",
            "inputs": {
                "model": current_model_ref,
                "shift": default_shift,
            },
            "_meta": {"title": "Wan Flow Matching Shift"},
        }
    else:
        graph[sampling_shift_id]["inputs"]["model"] = current_model_ref
        graph[sampling_shift_id]["inputs"].setdefault("shift", default_shift)

    ksampler_inputs = graph[ksampler_id]["inputs"]
    ksampler_inputs["model"] = [sampling_shift_id, 0]
    ksampler_inputs["seed"] = seed
    ksampler_inputs["steps"] = steps
    ksampler_inputs["cfg"] = cfg

    tiled_decode_id = _find_node_id_by_type(graph, "VAEDecodeTiled")
    if tiled_decode_id is not None:
        for opt_key in ("temporal_size", "temporal_overlap"):
            if not _node_accepts_input(object_info, "VAEDecodeTiled", opt_key):
                graph[tiled_decode_id]["inputs"].pop(opt_key, None)

    return graph


def _extract_output_ref_from_history_entry(entry: dict[str, Any]) -> OutputRef | None:
    outputs = entry.get("outputs")
    if not isinstance(outputs, dict):
        return None
    best_ref: OutputRef | None = None
    best_priority: tuple[int, int] = (-1, -1)
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        for bucket in ("gifs", "videos", "images"):
            items = node_output.get(bucket)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                filename = str(item.get("filename") or "").strip()
                if not filename:
                    continue
                ref = OutputRef(
                    filename=filename,
                    subfolder=str(item.get("subfolder") or ""),
                    kind=str(item.get("type") or "output"),
                )
                priority = (
                    1 if bucket in {"gifs", "videos"} else 0,
                    1 if ref.kind == "output" else 0,
                )
                if priority >= best_priority:
                    best_ref = ref
                    best_priority = priority
    return best_ref


def _extract_history_error(entry: dict[str, Any]) -> tuple[str, str] | None:
    status_obj = entry.get("status")
    if not isinstance(status_obj, dict):
        return None
    if str(status_obj.get("status_str") or "").lower() != "error":
        return None

    messages = status_obj.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
                detail = msg[1] if isinstance(msg[1], dict) else {}
                exc_type = str(detail.get("exception_type") or "")
                exc_msg = str(detail.get("exception_message") or "")
                code = (
                    "CUDA_OOM"
                    if is_cuda_oom_message(exc_type, exc_msg)
                    else "ENGINE_EXECUTION_ERROR"
                )
                text = f"{exc_type}: {exc_msg}".strip(": ") or "ComfyUI execution failed."
                return (code, text)
    return ("ENGINE_EXECUTION_ERROR", "ComfyUI reported execution error in history.")


async def _fetch_prompt_history_entry(
    base_url: str,
    prompt_id: str,
) -> dict[str, Any] | None:
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=15.0, trust_env=False) as client:
            resp = await client.get(f"/history/{prompt_id}")
            resp.raise_for_status()
            payload: Any = resp.json()
    except (httpx.HTTPError, ValueError, OSError):
        return None

    if not isinstance(payload, dict):
        return None
    entry = payload.get(prompt_id)
    return entry if isinstance(entry, dict) else None


async def _is_prompt_in_queue(base_url: str, prompt_id: str) -> bool:
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=10.0, trust_env=False) as client:
            resp = await client.get("/queue")
            resp.raise_for_status()
            payload: Any = resp.json()
    except (httpx.HTTPError, ValueError, OSError):
        return False

    if not isinstance(payload, dict):
        return False
    for bucket in ("queue_running", "queue_pending"):
        items = payload.get(bucket)
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, list) and len(item) >= 2 and str(item[1]) == prompt_id:
                return True
    return False


async def _poll_history_until_done(
    base_url: str,
    prompt_id: str,
    *,
    initial_delay_sec: float,
    poll_interval_sec: float,
    fail_if_not_queued: bool,
) -> OutputRef:
    if initial_delay_sec > 0:
        await asyncio.sleep(initial_delay_sec)

    missing_queue_polls = 0
    while True:
        entry = await _fetch_prompt_history_entry(base_url, prompt_id)
        if entry is not None:
            hist_error = _extract_history_error(entry)
            if hist_error is not None:
                raise RuntimeError(f"ComfyUI execution failed ({hist_error[0]}): {hist_error[1]}")
            output_ref = _extract_output_ref_from_history_entry(entry)
            if output_ref is not None:
                return output_ref

        if fail_if_not_queued:
            still_queued = await _is_prompt_in_queue(base_url, prompt_id)
            if not still_queued:
                missing_queue_polls += 1
                if missing_queue_polls >= 3:
                    raise RuntimeError(
                        f"ComfyUI prompt '{prompt_id}' disappeared from queue without outputs."
                    )
            else:
                missing_queue_polls = 0

        await asyncio.sleep(poll_interval_sec)


async def _execute_comfyui_graph(
    *,
    adapter: ComfyUIAdapter,
    graph: dict[str, Any],
    stage_label: str,
    timeout_sec: float,
) -> tuple[str, OutputRef, list[StepTiming], float]:
    """Submit graph via ComfyUIAdapter, stream live steps, and return OutputRef + timings."""
    client_id = f"rigslate-e2e-{stage_label}-{uuid.uuid4().hex[:8]}"
    stage_start = time.monotonic()
    prompt_id = await adapter.submit(graph, client_id=client_id)
    _log(stage_label, f"Submitted prompt_id={prompt_id}")

    step_timings: list[StepTiming] = []
    disconnected = False

    async def _consume_ws() -> OutputRef | None:
        nonlocal disconnected
        last_printed_step = -1
        async for event in adapter.stream_events(prompt_id):
            elapsed = round(time.monotonic() - stage_start, 2)
            if event.kind == "stage":
                _log(stage_label, f"Stage: {event.stage} ({elapsed:.1f}s)")
            elif event.kind == "progress":
                if event.step != last_printed_step:
                    last_printed_step = event.step
                    step_timings.append(
                        StepTiming(
                            step=event.step,
                            total_steps=event.total_steps,
                            elapsed_sec=elapsed,
                        )
                    )
                    _log(
                        stage_label,
                        f"Step {event.step}/{event.total_steps} ({elapsed:.1f}s elapsed)",
                    )
            elif event.kind == "completed":
                _log(stage_label, f"Completed execution in {elapsed:.1f}s")
                return event.output_ref
            elif event.kind == "error":
                if event.error_code == "ENGINE_DISCONNECTED":
                    disconnected = True
                    _log(
                        stage_label,
                        f"WebSocket closed at {elapsed:.1f}s; monitoring /history and /queue...",
                    )
                    return None
                raise RuntimeError(
                    f"ComfyUI execution error ({event.error_code}): {event.error_message}"
                )
        return None

    ws_task: asyncio.Task[OutputRef | None] = asyncio.create_task(
        _consume_ws(),
        name=f"rigslate-ws-{stage_label}",
    )
    poll_task: asyncio.Task[OutputRef] = asyncio.create_task(
        _poll_history_until_done(
            adapter.base_url,
            prompt_id,
            initial_delay_sec=3.0,
            poll_interval_sec=4.0,
            fail_if_not_queued=False,
        ),
        name=f"rigslate-poll-{stage_label}",
    )

    output_ref: OutputRef | None = None
    try:
        async with asyncio.timeout(timeout_sec):
            done, _pending = await asyncio.wait(
                {ws_task, poll_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if ws_task in done:
                ws_result = ws_task.result()
                if ws_result is not None:
                    output_ref = ws_result
                elif disconnected:
                    poll_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await poll_task
                    output_ref = await _poll_history_until_done(
                        adapter.base_url,
                        prompt_id,
                        initial_delay_sec=0.0,
                        poll_interval_sec=2.0,
                        fail_if_not_queued=True,
                    )
                else:
                    entry = await _fetch_prompt_history_entry(adapter.base_url, prompt_id)
                    if entry is not None:
                        output_ref = _extract_output_ref_from_history_entry(entry)
            else:
                output_ref = poll_task.result()
    except TimeoutError as exc:
        with contextlib.suppress(Exception):
            await adapter.interrupt()
        raise TimeoutError(
            f"ComfyUI {stage_label} prompt '{prompt_id}' exceeded timeout of {timeout_sec:.0f}s."
        ) from exc
    finally:
        for task in (ws_task, poll_task):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    if output_ref is None:
        raise RuntimeError(
            f"ComfyUI {stage_label} prompt '{prompt_id}' finished without producing an output file."
        )

    elapsed_sec = round(time.monotonic() - stage_start, 2)
    return prompt_id, output_ref, step_timings, elapsed_sec


def _inspect_mp4_faststart_sync(mp4_path: Path) -> dict[str, Any]:
    """Scan top-level ISO BMFF boxes and check whether moov precedes mdat (+faststart)."""
    file_size = mp4_path.stat().st_size
    moov_offset: int | None = None
    mdat_offset: int | None = None

    with mp4_path.open("rb") as handle:
        offset = 0
        while offset + 8 <= file_size:
            handle.seek(offset)
            header = handle.read(8)
            if len(header) < 8:
                break
            box_size, box_type = struct.unpack(">I4s", header)
            if box_size == 1:
                ext = handle.read(8)
                if len(ext) < 8:
                    break
                box_size = struct.unpack(">Q", ext)[0]
            elif box_size == 0:
                box_size = file_size - offset
            if box_size < 8:
                break
            if box_type == b"moov" and moov_offset is None:
                moov_offset = offset
            elif box_type == b"mdat" and mdat_offset is None:
                mdat_offset = offset
            offset += box_size

    is_faststart = moov_offset is not None and mdat_offset is not None and moov_offset < mdat_offset
    return {
        "moov_offset": moov_offset,
        "mdat_offset": mdat_offset,
        "faststart_verified": is_faststart,
    }


def _parse_rate(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    if "/" in raw:
        num_str, _, den_str = raw.partition("/")
        try:
            num = float(num_str)
            den = float(den_str)
        except ValueError:
            return None
        if den <= 0.0 or num <= 0.0:
            return None
        return round(num / den, 4)
    try:
        val = float(raw)
    except ValueError:
        return None
    return round(val, 4) if val > 0.0 else None


async def _ffprobe_video_details(mp4_path: Path) -> dict[str, Any]:
    ffprobe_bin = find_ffprobe()
    if ffprobe_bin is None:
        raise RuntimeError("ffprobe binary was not found on PATH.")

    proc = await asyncio.create_subprocess_exec(
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-count_frames",
        str(mp4_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_bytes, stderr_bytes = await proc.communicate()
    if proc.returncode != 0:
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffprobe failed (exit {proc.returncode}): {stderr_text}")

    parsed: Any = json.loads(stdout_bytes.decode("utf-8", errors="replace"))
    raw_streams = parsed.get("streams") if isinstance(parsed, dict) else None
    raw_fmt = parsed.get("format") if isinstance(parsed, dict) else None
    fmt: dict[str, Any] = raw_fmt if isinstance(raw_fmt, dict) else {}

    video_stream: dict[str, Any] | None = None
    if isinstance(raw_streams, list):
        for stream in raw_streams:
            if isinstance(stream, dict) and stream.get("codec_type") == "video":
                video_stream = stream
                break

    if video_stream is None:
        raise AssertionError(f"No video stream found in '{mp4_path}'.")

    codec_name = str(video_stream.get("codec_name") or "").strip().lower()
    pix_fmt = str(video_stream.get("pix_fmt") or "").strip().lower()
    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)

    nb_frames = 0
    for key in ("nb_frames", "nb_read_frames"):
        raw_count = video_stream.get(key)
        if raw_count is not None and str(raw_count).isdigit():
            nb_frames = int(str(raw_count))
            if nb_frames > 0:
                break

    duration_sec = 0.0
    for candidate in (video_stream.get("duration"), fmt.get("duration")):
        if candidate is None or str(candidate) == "N/A":
            continue
        try:
            parsed_dur = float(str(candidate))
        except ValueError:
            continue
        if parsed_dur > 0.0:
            duration_sec = round(parsed_dur, 4)
            break

    fps = _parse_rate(video_stream.get("avg_frame_rate")) or _parse_rate(
        video_stream.get("r_frame_rate")
    )
    bit_rate_raw = video_stream.get("bit_rate") or fmt.get("bit_rate")
    bit_rate = int(str(bit_rate_raw)) if bit_rate_raw and str(bit_rate_raw).isdigit() else None
    file_size_bytes = await asyncio.to_thread(_file_size_sync, mp4_path)

    return {
        "codec_name": codec_name,
        "pix_fmt": pix_fmt,
        "width": width,
        "height": height,
        "nb_frames": nb_frames,
        "duration_sec": duration_sec,
        "fps": fps,
        "bit_rate": bit_rate,
        "file_size_bytes": file_size_bytes,
    }


async def _remux_faststart_copy(src_mp4: Path, dest_mp4: Path) -> Path:
    """Losslessly relocate MP4 moov atom before mdat via stream copy."""
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary was not found on PATH.")

    tmp_path = dest_mp4.with_name(f"{dest_mp4.stem}.faststart.tmp.mp4")
    try:
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(src_mp4),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        if proc.returncode != 0 or not await asyncio.to_thread(tmp_path.is_file):
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"FFmpeg +faststart remux failed (exit {proc.returncode}): {stderr_text}"
            )
        await asyncio.to_thread(os.replace, tmp_path, dest_mp4)
        return dest_mp4
    except BaseException:
        await asyncio.to_thread(_unlink_quietly_sync, tmp_path)
        raise


async def _ensure_streaming_mp4(raw_mp4: Path, final_mp4: Path) -> tuple[bool, dict[str, Any]]:
    """Ensure the output MP4 is H.264/yuv420p with moov before mdat (+faststart)."""
    raw_probe = await _ffprobe_video_details(raw_mp4)
    raw_faststart = await asyncio.to_thread(_inspect_mp4_faststart_sync, raw_mp4)

    codec_ok = raw_probe["codec_name"] == "h264" and raw_probe["pix_fmt"] == "yuv420p"
    faststart_ok = bool(raw_faststart["faststart_verified"])

    remuxed = False
    if codec_ok and faststart_ok:
        if raw_mp4 != final_mp4:
            await asyncio.to_thread(os.replace, raw_mp4, final_mp4)
    elif codec_ok:
        _log("verify", "Remuxing MP4 with lossless +faststart for immediate HTML5 playback...")
        await _remux_faststart_copy(raw_mp4, final_mp4)
        remuxed = True
    else:
        _log(
            "verify",
            f"Transcoding MP4 ({raw_probe['codec_name']}/{raw_probe['pix_fmt']}) "
            "to h264/yuv420p +faststart...",
        )
        await remux_mp4_atomic(raw_mp4, final_mp4)
        remuxed = True

    if raw_mp4 != final_mp4:
        await asyncio.to_thread(_unlink_quietly_sync, raw_mp4)

    final_faststart = await asyncio.to_thread(_inspect_mp4_faststart_sync, final_mp4)
    if not final_faststart["faststart_verified"]:
        raise AssertionError(f"Output MP4 failed +faststart verification: {final_faststart}")
    return remuxed, final_faststart


async def _extract_keyframe_jpeg(
    mp4_path: Path,
    dest_jpg: Path,
    timestamp_sec: float,
) -> Path:
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary was not found on PATH.")

    tmp_path = dest_jpg.with_name(f"{dest_jpg.stem}.tmp.jpg")
    seek_attempts = [max(0.0, timestamp_sec), max(0.0, timestamp_sec - 0.25), 0.0]
    last_err = ""

    for seek_ts in seek_attempts:
        await asyncio.to_thread(_unlink_quietly_sync, tmp_path)
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-ss",
            f"{seek_ts:.3f}",
            "-i",
            str(mp4_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(tmp_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        size = await asyncio.to_thread(_file_size_sync, tmp_path)
        if proc.returncode == 0 and size > 0:
            await asyncio.to_thread(os.replace, tmp_path, dest_jpg)
            return dest_jpg
        last_err = stderr_bytes.decode("utf-8", errors="replace").strip()

    await asyncio.to_thread(_unlink_quietly_sync, tmp_path)
    raise RuntimeError(
        f"FFmpeg failed to extract keyframe '{dest_jpg.name}' at {timestamp_sec:.2f}s: {last_err}"
    )


def _mean_abs_rgb_diff(img_a: Image.Image, img_b: Image.Image) -> float:
    if img_a.size != img_b.size:
        img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)
    diff_img = ImageChops.difference(img_a, img_b)
    diff_stat = ImageStat.Stat(diff_img)
    return round(sum(float(v) for v in diff_stat.mean) / float(len(diff_stat.mean)), 3)


def _analyze_keyframes_sync(
    keyframe_paths: tuple[Path, Path, Path],
    timestamps: tuple[float, float, float],
) -> dict[str, Any]:
    """Compute luma/texture stats and temporal motion diffs across start, mid, and end frames."""
    loaded_rgb: list[Image.Image] = []
    stats_list: list[KeyframeStats] = []

    try:
        for path, ts in zip(keyframe_paths, timestamps, strict=True):
            with Image.open(path) as opened:
                opened.load()
                if opened.format != "JPEG":
                    raise AssertionError(
                        f"Keyframe '{path.name}' expected JPEG format, got {opened.format!r}"
                    )
                rgb = opened.convert("RGB")
                gray = rgb.convert("L")
                gray_stat = ImageStat.Stat(gray)
                rgb_stat = ImageStat.Stat(rgb)
                mean_luma = round(float(gray_stat.mean[0]), 3)
                std_luma = round(float(gray_stat.stddev[0]), 3)
                rgb_mean = (
                    round(float(rgb_stat.mean[0]), 3),
                    round(float(rgb_stat.mean[1]), 3),
                    round(float(rgb_stat.mean[2]), 3),
                )
                width, height = rgb.size
                loaded_rgb.append(rgb)

            if mean_luma < MIN_IMAGE_MEAN_LUMA:
                raise AssertionError(
                    f"Keyframe '{path.name}' appears black: "
                    f"mean_luma={mean_luma} < {MIN_IMAGE_MEAN_LUMA}"
                )
            if std_luma < MIN_IMAGE_STD_LUMA:
                raise AssertionError(
                    f"Keyframe '{path.name}' lacks texture/contrast: "
                    f"std_luma={std_luma} < {MIN_IMAGE_STD_LUMA}"
                )

            stats_list.append(
                KeyframeStats(
                    path=str(path),
                    timestamp_sec=round(ts, 3),
                    width=int(width),
                    height=int(height),
                    mean_luma=mean_luma,
                    std_luma=std_luma,
                    rgb_mean=rgb_mean,
                    file_size_bytes=int(path.stat().st_size),
                )
            )

        diff_start_to_mid = _mean_abs_rgb_diff(loaded_rgb[0], loaded_rgb[1])
        diff_mid_to_end = _mean_abs_rgb_diff(loaded_rgb[1], loaded_rgb[2])
        diff_start_to_end = _mean_abs_rgb_diff(loaded_rgb[0], loaded_rgb[2])
    finally:
        for img in loaded_rgb:
            img.close()

    if diff_start_to_end <= MIN_MOTION_DIFF_START_TO_END:
        raise AssertionError(
            f"Video exhibits insufficient camera/scene motion across time: "
            f"motion_diff_start_to_end={diff_start_to_end} "
            f"(required > {MIN_MOTION_DIFF_START_TO_END})"
        )

    return {
        "frame_start": asdict(stats_list[0]),
        "frame_mid": asdict(stats_list[1]),
        "frame_end": asdict(stats_list[2]),
        "motion_diff_start_to_mid": diff_start_to_mid,
        "motion_diff_mid_to_end": diff_mid_to_end,
        "motion_diff_start_to_end": diff_start_to_end,
    }


async def run_real_cinema_e2e(config: RunnerConfig) -> dict[str, Any]:
    """Run the full two-stage RigSlate cinema pipeline on live CUDA + ComfyUI hardware."""
    started_at = _utc_now_iso()
    run_start = time.monotonic()

    gpu = await asyncio.to_thread(detect_cuda_gpu)
    _log(
        "gpu",
        f"{gpu.name} | VRAM: {gpu.vram_free_mb}/{gpu.vram_total_mb} MiB free | "
        f"driver={gpu.driver_version or 'n/a'} | cuda={gpu.cuda_version or 'n/a'} | "
        f"tier={gpu.detected_tier}",
    )

    models_dir = await asyncio.to_thread(
        _ensure_directories_sync,
        config.cache_dir,
        config.output_dir,
    )
    presets = await asyncio.to_thread(load_presets_registry, REPO_ROOT / "registry")
    if config.preset_id not in presets:
        available = ", ".join(sorted(presets.keys()))
        raise ValueError(f"Unknown preset_id '{config.preset_id}'. Available presets: {available}")
    preset = presets[config.preset_id]
    preset_lora = preset.get("lora")
    if not isinstance(preset_lora, dict) or not isinstance(preset_lora.get("model_id"), str):
        raise ValueError(f"Preset '{config.preset_id}' does not define a camera LoRA model_id.")
    camera_lora_model_id = str(preset_lora["model_id"])

    registry = await asyncio.to_thread(
        _build_runner_registry,
        REPO_ROOT / "registry" / "models.json",
    )

    start_frame_path = config.output_dir / START_FRAME_FILENAME
    reuse_existing_start_frame = False
    existing_start_stats: dict[str, Any] | None = None
    if config.skip_start_frame_if_exists and await asyncio.to_thread(start_frame_path.is_file):
        existing_start_stats = await asyncio.to_thread(
            _validate_start_frame_sync,
            start_frame_path,
        )
        reuse_existing_start_frame = True
        _log(
            "stage_a",
            f"Reusing existing valid start frame: {start_frame_path} "
            f"({existing_start_stats['width']}x{existing_start_stats['height']})",
        )

    required_model_ids = _resolve_required_model_ids(
        engine_backend=config.engine_backend,
        camera_lora_model_id=camera_lora_model_id,
        use_distill=config.use_distill,
        need_start_frame_weights=not reuse_existing_start_frame,
    )
    _log("weights", f"Ensuring {len(required_model_ids)} weights in {models_dir}...")
    weight_records, flux_symlink_status = await ensure_required_weights(
        registry=registry,
        models_dir=models_dir,
        model_ids=required_model_ids,
    )

    validated_url = validate_engine_url(config.comfyui_url, allow_lan=False)
    adapter = ComfyUIAdapter(base_url=validated_url, allow_lan=False, timeout_sec=60.0)
    health = await adapter.health()
    if not health.connected:
        raise RuntimeError(
            f"ComfyUI server at {validated_url} is unreachable (/system_stats failed)."
        )

    object_info = await adapter.get_object_info(refresh=True)
    missing_nodes = sorted(set(REQUIRED_COMFYUI_NODES) - set(object_info.keys()))
    if missing_nodes:
        raise RuntimeError(
            "ComfyUI is missing required nodes for cinema inference: " + ", ".join(missing_nodes)
        )
    _log(
        "comfyui",
        f"Connected to {validated_url} | VRAM {health.vram_used_mb}/{health.vram_total_mb} MiB | "
        f"{len(object_info)} nodes registered | "
        f"all {len(REQUIRED_COMFYUI_NODES)} required nodes OK",
    )

    compiler = WorkflowCompiler(REPO_ROOT / "engine" / "workflows")
    width = snap_to_stride(config.width, 16)
    height = snap_to_stride(config.height, 16)
    aspect_ratio = _derive_aspect_ratio(width, height)
    frame_count = clamp_wan_frame_count(config.duration_sec * DEFAULT_FPS + 1)
    # FP8 templates map to tier_pro_24g (>=24 GB) or tier_std_16g (tiled VAE decode + CPU UMT5).
    video_tier: HardwareTierId = (
        "tier_pro_24g" if gpu.effective_vram_mb >= 20000 else "tier_std_16g"
    )

    # Stage A: Start Frame generation via FLUX.1-schnell
    stage_a_start = time.monotonic()
    start_workflow_hash: str | None = None
    start_prompt_id: str | None = None
    start_step_timings: list[StepTiming] = []

    if reuse_existing_start_frame:
        assert existing_start_stats is not None
        start_frame_stats = existing_start_stats
    else:
        _log("stage_a", "Compiling FLUX.1-schnell start-frame workflow...")
        start_compiled = compiler.compile_start_frame(
            prompt=config.start_frame_prompt,
            negative_prompt="",
            aspect_ratio=aspect_ratio,
            tier="tier_pro_24g",
            seed=config.seed,
            model_preference="flux1_schnell",
        )
        flux_entry = registry.get_entry(FLUX_MODEL_ID)
        start_graph, expected_start_size = _reconcile_start_frame_graph(
            compiled_graph=start_compiled.graph,
            flux_filename=flux_entry.filename,
            object_info=object_info,
        )
        start_workflow_hash = _compute_graph_hash(start_graph)
        start_prompt_id, start_output_ref, start_step_timings, _ = await _execute_comfyui_graph(
            adapter=adapter,
            graph=start_graph,
            stage_label="stage_a",
            timeout_sec=config.timeout_sec,
        )
        await adapter.fetch_output(start_output_ref, start_frame_path)
        start_frame_stats = await asyncio.to_thread(
            _validate_start_frame_sync,
            start_frame_path,
            expected_size=expected_start_size,
        )
        _log(
            "stage_a",
            f"Saved {start_frame_path.name} ({start_frame_stats['width']}x"
            f"{start_frame_stats['height']}, mean_luma={start_frame_stats['mean_luma']}, "
            f"std_luma={start_frame_stats['std_luma']})",
        )

        # Unload FLUX.1-schnell checkpoint from GPU VRAM before loading Wan 14B.
        _log("stage_a", "Flushing ComfyUI VRAM cache via /free before loading Wan 14B...")
        await adapter.free_memory(unload_models=True)
        await asyncio.sleep(1.0)

    stage_a_duration_sec = round(time.monotonic() - stage_a_start, 2)
    start_frame_sha256 = await compute_sha256(start_frame_path)

    # Stage B: Camera-controlled Wan I2V video render
    stage_b_start = time.monotonic()
    uploaded_start_frame = await adapter.upload_image(start_frame_path)
    _log("stage_b", f"Uploaded start frame to ComfyUI input as '{uploaded_start_frame}'")

    quality_mode = "fast_draft" if config.use_distill else "standard"

    shot_payload: dict[str, Any] = {
        "id": f"real_cinema_{config.preset_id}",
        "preset_id": config.preset_id,
        "prompt": config.prompt,
        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        "params": {
            "engine_backend": config.engine_backend,
            "aspect_ratio": aspect_ratio,
            "width": width,
            "height": height,
            "duration_sec": config.duration_sec,
            "fps": DEFAULT_FPS,
            "frame_count": frame_count,
            "quality_mode": quality_mode,
            "motion_intensity": DEFAULT_MOTION_INTENSITY,
            "lens_mm": DEFAULT_LENS_MM,
            "speed_curve": DEFAULT_SPEED_CURVE,
        },
    }

    video_compiled = compiler.compile_i2v(
        shot=shot_payload,
        preset=preset,
        tier=video_tier,
        seed=config.seed,
        start_frame_name=uploaded_start_frame,
    )
    compiled_cfg = video_compiled.resolved_params.get("cfg")
    cfg = (
        float(compiled_cfg)
        if isinstance(compiled_cfg, (int, float)) and not isinstance(compiled_cfg, bool)
        else (WAN_DISTILL_CFG if config.use_distill else WAN_NATIVE_CFG)
    )

    dit_model_id = (
        WAN21_DIT_MODEL_ID if config.engine_backend == "wan21_i2v" else WAN22_DIT_MODEL_ID
    )
    distill_model_id: str | None = None
    if config.use_distill:
        distill_model_id = (
            WAN21_DISTILL_MODEL_ID
            if config.engine_backend == "wan21_i2v"
            else WAN22_DISTILL_MODEL_ID
        )

    dit_entry = registry.get_entry(dit_model_id)
    clip_entry = registry.get_entry(UMT5_MODEL_ID)
    vae_entry = registry.get_entry(WAN_VAE_MODEL_ID)
    camera_lora_entry = registry.get_entry(camera_lora_model_id)
    clip_vision_filename = (
        registry.get_entry(CLIP_VISION_MODEL_ID).filename
        if config.engine_backend == "wan21_i2v"
        else None
    )
    distill_lora_filename = (
        registry.get_entry(distill_model_id).filename if distill_model_id is not None else None
    )

    video_graph = _reconcile_video_graph(
        compiled_graph=video_compiled.graph,
        engine_backend=config.engine_backend,
        dit_filename=dit_entry.filename,
        clip_filename=clip_entry.filename,
        vae_filename=vae_entry.filename,
        clip_vision_filename=clip_vision_filename,
        camera_lora_filename=camera_lora_entry.filename,
        distill_lora_filename=distill_lora_filename,
        width=width,
        height=height,
        frame_count=frame_count,
        steps=config.steps,
        cfg=cfg,
        seed=config.seed,
        object_info=object_info,
    )
    video_workflow_hash = _compute_graph_hash(video_graph)

    _log(
        "stage_b",
        f"Rendering {config.engine_backend} | preset={config.preset_id} | "
        f"{width}x{height} @ {DEFAULT_FPS} fps ({frame_count} frames) | "
        f"steps={config.steps}, cfg={cfg}, distill={config.use_distill}, seed={config.seed}",
    )
    (
        video_prompt_id,
        video_output_ref,
        video_step_timings,
        render_duration_sec,
    ) = await _execute_comfyui_graph(
        adapter=adapter,
        graph=video_graph,
        stage_label="stage_b",
        timeout_sec=config.timeout_sec,
    )

    raw_video_path = config.output_dir / "real_take_raw.mp4"
    final_video_path = config.output_dir / FINAL_VIDEO_FILENAME
    await adapter.fetch_output(video_output_ref, raw_video_path)
    faststart_remuxed, faststart_info = await _ensure_streaming_mp4(
        raw_video_path,
        final_video_path,
    )
    stage_b_duration_sec = round(time.monotonic() - stage_b_start, 2)

    # Strict ffprobe verification
    ffprobe_meta = await _ffprobe_video_details(final_video_path)
    if ffprobe_meta["codec_name"] != "h264":
        raise AssertionError(f"Expected MP4 video codec 'h264', got '{ffprobe_meta['codec_name']}'")
    if ffprobe_meta["pix_fmt"] != "yuv420p":
        raise AssertionError(f"Expected MP4 pix_fmt 'yuv420p', got '{ffprobe_meta['pix_fmt']}'")
    if int(ffprobe_meta["nb_frames"]) < MIN_VERIFIED_FRAMES:
        raise AssertionError(
            f"Expected nb_frames >= {MIN_VERIFIED_FRAMES}, got {ffprobe_meta['nb_frames']}"
        )
    video_duration = float(ffprobe_meta["duration_sec"])
    if video_duration < MIN_VERIFIED_DURATION_SEC:
        raise AssertionError(
            f"Expected duration >= {MIN_VERIFIED_DURATION_SEC}s, got {video_duration}s"
        )
    if int(ffprobe_meta["width"]) != width or int(ffprobe_meta["height"]) != height:
        raise AssertionError(
            f"Expected video dimensions {width}x{height}, "
            f"got {ffprobe_meta['width']}x{ffprobe_meta['height']}"
        )

    # Keyframe extraction and Pillow motion analysis
    t_start = min(0.2, max(0.0, video_duration * 0.05))
    t_mid = video_duration * 0.5
    t_end = max(0.0, video_duration - 0.2)
    keyframe_timestamps = (t_start, t_mid, t_end)
    keyframe_paths = (
        config.output_dir / KEYFRAME_FILENAMES[0],
        config.output_dir / KEYFRAME_FILENAMES[1],
        config.output_dir / KEYFRAME_FILENAMES[2],
    )

    for kf_path, ts in zip(keyframe_paths, keyframe_timestamps, strict=True):
        await _extract_keyframe_jpeg(final_video_path, kf_path, ts)

    keyframe_report = await asyncio.to_thread(
        _analyze_keyframes_sync,
        keyframe_paths,
        keyframe_timestamps,
    )
    video_sha256 = await compute_sha256(final_video_path)

    completed_at = _utc_now_iso()
    total_duration_sec = round(time.monotonic() - run_start, 2)
    report_path = config.output_dir / REPORT_FILENAME

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "passed",
        "started_at": started_at,
        "completed_at": completed_at,
        "total_duration_sec": total_duration_sec,
        "config": {
            "cache_dir": str(config.cache_dir),
            "comfyui_url": validated_url,
            "output_dir": str(config.output_dir),
            "preset_id": config.preset_id,
            "engine_backend": config.engine_backend,
            "prompt": config.prompt,
            "start_frame_prompt": config.start_frame_prompt,
            "width": width,
            "height": height,
            "aspect_ratio": aspect_ratio,
            "duration_sec": config.duration_sec,
            "fps": DEFAULT_FPS,
            "frame_count": frame_count,
            "steps": config.steps,
            "cfg": cfg,
            "use_distill": config.use_distill,
            "seed": config.seed,
            "skip_start_frame_if_exists": config.skip_start_frame_if_exists,
            "timeout_sec": config.timeout_sec,
            "video_tier": video_tier,
        },
        "gpu": asdict(gpu),
        "comfyui": {
            "url": validated_url,
            "connected": health.connected,
            "vram_used_mb": health.vram_used_mb,
            "vram_total_mb": health.vram_total_mb,
            "object_info_node_count": len(object_info),
            "verified_required_nodes": list(REQUIRED_COMFYUI_NODES),
        },
        "weights_verified": [asdict(item) for item in weight_records],
        "flux_diffusion_symlink_status": flux_symlink_status,
        "workflow_hashes": {
            "start_frame": start_workflow_hash,
            "video": video_workflow_hash,
        },
        "stage_a_start_frame": {
            "reused_existing": reuse_existing_start_frame,
            "prompt_id": start_prompt_id,
            "workflow_hash": start_workflow_hash,
            "output_path": str(start_frame_path),
            "sha256": start_frame_sha256,
            "image_stats": start_frame_stats,
            "step_timings": [asdict(st) for st in start_step_timings],
            "duration_sec": stage_a_duration_sec,
        },
        "stage_b_video": {
            "uploaded_start_frame": uploaded_start_frame,
            "preset_id": config.preset_id,
            "engine_backend": config.engine_backend,
            "dit_model": dit_entry.filename,
            "camera_lora": camera_lora_entry.filename,
            "distill_lora": distill_lora_filename,
            "prompt_id": video_prompt_id,
            "workflow_hash": video_workflow_hash,
            "output_path": str(final_video_path),
            "sha256": video_sha256,
            "file_size_bytes": ffprobe_meta["file_size_bytes"],
            "faststart_remuxed": faststart_remuxed,
            "faststart": faststart_info,
            "step_timings": [asdict(st) for st in video_step_timings],
            "render_duration_sec": render_duration_sec,
            "total_stage_duration_sec": stage_b_duration_sec,
        },
        "ffprobe": ffprobe_meta,
        "keyframes": keyframe_report,
        "artifacts": {
            "start_frame_png": {
                "path": str(start_frame_path),
                "sha256": start_frame_sha256,
                "size_bytes": start_frame_stats["file_size_bytes"],
            },
            "real_take_mp4": {
                "path": str(final_video_path),
                "sha256": video_sha256,
                "size_bytes": ffprobe_meta["file_size_bytes"],
            },
            "frame_start_jpg": str(keyframe_paths[0]),
            "frame_mid_jpg": str(keyframe_paths[1]),
            "frame_end_jpg": str(keyframe_paths[2]),
            "report_json": str(report_path),
        },
    }

    await write_sidecar_json(report_path, report)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rigslate-real-cinema-e2e",
        description=(
            "Run a reproducible two-stage RigSlate CUDA cinema render (FLUX.1-schnell "
            "start frame + Wan I2V camera LoRA video) against a live ComfyUI loopback server."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Persistent cache directory containing models/ (default: %(default)s).",
    )
    parser.add_argument(
        "--comfyui-url",
        type=str,
        default=DEFAULT_COMFYUI_URL,
        help="Loopback ComfyUI HTTP base URL (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for rendered outputs and report JSON (default: <cache-dir>/demos).",
    )
    parser.add_argument(
        "--preset-id",
        type=str,
        default=DEFAULT_PRESET_ID,
        help="Camera preset identifier from registry/presets.json (default: %(default)s).",
    )
    parser.add_argument(
        "--engine-backend",
        type=str,
        choices=("wan21_i2v", "wan22_i2v"),
        default=DEFAULT_ENGINE_BACKEND,
        help="Video diffusion backend to execute (default: %(default)s).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Cinematic scene prompt for video generation.",
    )
    parser.add_argument(
        "--start-frame-prompt",
        type=str,
        default=None,
        help=(
            "Optional prompt override for Stage A FLUX.1-schnell start frame "
            "(defaults to --prompt)."
        ),
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH,
        help="Target video width in pixels, snapped to 16px stride (default: %(default)s).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
        help="Target video height in pixels, snapped to 16px stride (default: %(default)s).",
    )
    parser.add_argument(
        "--duration-sec",
        type=int,
        default=DEFAULT_DURATION_SEC,
        help="Target clip duration in seconds at 16 fps (default: %(default)s -> 65 frames).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help=(
            f"Sampling steps for Wan I2V (default: {DEFAULT_STEPS_NATIVE} native, "
            f"or {DEFAULT_STEPS_DISTILL} when --use-distill is passed)."
        ),
    )
    parser.add_argument(
        "--use-distill",
        action="store_true",
        default=False,
        help="Enable LightX2V step-distillation LoRA for faster low-step sampling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic RNG seed for start frame and video sampling (default: %(default)s).",
    )
    parser.add_argument(
        "--skip-start-frame-if-exists",
        action="store_true",
        default=False,
        help=(
            "Reuse existing valid start_frame.png in --output-dir instead of re-rendering Stage A."
        ),
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="Per-stage ComfyUI execution timeout in seconds (default: %(default)s).",
    )
    return parser


def _parse_config(argv: list[str] | None = None) -> RunnerConfig:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    cache_dir: Path = args.cache_dir.expanduser().resolve()
    output_dir: Path = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (cache_dir / "demos")
    )
    use_distill = bool(args.use_distill)
    steps = (
        int(args.steps)
        if args.steps is not None
        else (DEFAULT_STEPS_DISTILL if use_distill else DEFAULT_STEPS_NATIVE)
    )
    if steps < 1:
        parser.error("--steps must be >= 1")
    if int(args.width) < 256 or int(args.height) < 256:
        parser.error("--width and --height must be >= 256")
    if int(args.duration_sec) < 1:
        parser.error("--duration-sec must be >= 1")
    if float(args.timeout_sec) <= 0.0:
        parser.error("--timeout-sec must be > 0")

    prompt = str(args.prompt).strip()
    if not prompt:
        parser.error("--prompt must not be empty")
    start_prompt_raw = args.start_frame_prompt
    start_frame_prompt = (
        str(start_prompt_raw).strip()
        if start_prompt_raw is not None and str(start_prompt_raw).strip()
        else prompt
    )

    backend: Literal["wan21_i2v", "wan22_i2v"] = (
        "wan22_i2v" if args.engine_backend == "wan22_i2v" else "wan21_i2v"
    )

    return RunnerConfig(
        cache_dir=cache_dir,
        comfyui_url=str(args.comfyui_url).strip(),
        output_dir=output_dir,
        preset_id=str(args.preset_id).strip(),
        engine_backend=backend,
        prompt=prompt,
        start_frame_prompt=start_frame_prompt,
        width=int(args.width),
        height=int(args.height),
        duration_sec=int(args.duration_sec),
        steps=steps,
        use_distill=use_distill,
        seed=int(args.seed),
        skip_start_frame_if_exists=bool(args.skip_start_frame_if_exists),
        timeout_sec=float(args.timeout_sec),
    )


def _print_summary(report: dict[str, Any]) -> None:
    gpu = report["gpu"]
    ffprobe = report["ffprobe"]
    kf = report["keyframes"]
    stage_a = report["stage_a_start_frame"]
    stage_b = report["stage_b_video"]
    artifacts = report["artifacts"]

    print("\n=== RigSlate Real Cinema E2E Summary ===")
    print(
        f"Status          : {str(report['status']).upper()} ({report['total_duration_sec']}s total)"
    )
    print(
        f"GPU             : {gpu['name']} ({gpu['vram_total_mb']} MiB, tier={gpu['detected_tier']})"
    )
    print(
        f"Backend/Preset  : {stage_b['engine_backend']} / {stage_b['preset_id']} "
        f"(LoRA={stage_b['camera_lora']})"
    )
    print(
        f"Start Frame     : {artifacts['start_frame_png']['path']} "
        f"({stage_a['image_stats']['width']}x{stage_a['image_stats']['height']}, "
        f"sha256={artifacts['start_frame_png']['sha256'][:16]}...)"
    )
    print(
        f"Cinema Video    : {artifacts['real_take_mp4']['path']} "
        f"({ffprobe['width']}x{ffprobe['height']}, {ffprobe['codec_name']}/{ffprobe['pix_fmt']}, "
        f"{ffprobe['nb_frames']} frames, {ffprobe['duration_sec']}s, "
        f"sha256={artifacts['real_take_mp4']['sha256'][:16]}...)"
    )
    print(
        f"Motion Metrics  : start->mid={kf['motion_diff_start_to_mid']}, "
        f"mid->end={kf['motion_diff_mid_to_end']}, "
        f"start->end={kf['motion_diff_start_to_end']}"
    )
    print(f"Report JSON     : {artifacts['report_json']}")


def main(argv: list[str] | None = None) -> int:
    config = _parse_config(argv)
    try:
        report = asyncio.run(run_real_cinema_e2e(config))
    except CudaRuntimeRequiredError as exc:
        print(f"ERROR (no CUDA GPU): {exc}", file=sys.stderr)
        return EXIT_NO_CUDA_GPU
    except Exception as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return EXIT_FAILED

    _print_summary(report)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
