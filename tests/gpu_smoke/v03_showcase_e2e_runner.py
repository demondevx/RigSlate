"""Reproducible, resumable Google Colab Pro+ GPU 5-video E2E showcase runner for RigSlate v0.3.0.

Usage (inside Colab Pro+ A100-80GB or L4-24GB):
    python tests/gpu_smoke/v03_showcase_e2e_runner.py \\
        --models-dir /content/drive/MyDrive/RigSlateCache/models \\
        --out-dir /content/drive/MyDrive/RigSlateCache/demos_v03_showcase \\
        [--comfyui-dir /content/ComfyUI] \\
        [--comfyui-url http://127.0.0.1:8188] \\
        [--only all|1,2,3,4,5] \\
        [--force]

Pipeline summary:
  1. Ensures runtime Python packages (onnxruntime, numpy, pillow, pydantic,
     pyyaml, httpx, websockets) are installed only when missing.
  2. Verifies required weights against registry/models.json, downloading any
     missing model cleanly with curl (-L --fail -C -) and SHA-256 verification.
  3. Bootstraps or verifies ComfyUI at /content/ComfyUI (pinned SHA from
     engine/nodes_manifest.json) plus required custom nodes and writes
     extra_model_paths.yaml mapping all model subdirectories to models_dir.
     If ComfyUI is not already responding at /system_stats, launches it fully
     detached (start_new_session=True, close_fds=True) so no shell or notebook
     cell hangs.
  4. Verifies CUDA GPU availability via nvidia-smi and ComfyUI /system_stats,
     and validates compiled RigSlate v0.3.0 workflow graphs against live
     ComfyUI /object_info.
  5. Renders and verifies all 5 showcase videos using real RigSlate modules
     (skipping any video already present and passing full verification unless
     --force is specified), flushing VRAM via POST /free between every stage
     and persisting incremental v03_showcase_report.json after each video:
       - 01_live_action_1080p_minifilm.mp4 (+ .srt)
       - 02_anime_2d_cinema_24fps.mp4
       - 03_cgi_3d_stylized_clip.mp4
       - 04_flf2v_commercial_transition.mp4
       - 05_vertical_9x16_talking_short.mp4 (+ .srt)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from rigslate_server.compiler.workflow_compiler import CompiledWorkflow, WorkflowCompiler
    from rigslate_server.engines.base import OutputRef
    from rigslate_server.engines.comfyui_adapter import ComfyUIAdapter
    from rigslate_server.schemas import HardwareTierId

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NO_CUDA_GPU = 2

DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
DEFAULT_COMFYUI_DIR = Path("/content/ComfyUI")
DEFAULT_MODELS_DIR = Path("/content/drive/MyDrive/RigSlateCache/models")
DEFAULT_OUT_DIR = Path("/content/drive/MyDrive/RigSlateCache/demos_v03_showcase")
DEFAULT_COLAB_REPO_DIR = Path("/content/RigSlate")
DEFAULT_TIMEOUT_SEC = 1800.0
COMFYUI_BOOT_TIMEOUT_SEC = 240.0
REPORT_FILENAME = "v03_showcase_report.json"

MIN_FILE_SIZE_BYTES = 100 * 1024
MIN_MOTION_PIXEL_DELTA = 1.5
MIN_MEAN_VOLUME_DB = -55.0
MAX_AV_SYNC_DELTA_MS = 40.0
TARGET_DELIVERY_FPS = 24
FPS_TOLERANCE = 0.5
MIN_IMAGE_LUMA = 4.0
HASH_CHUNK_BYTES = 4 * 1024 * 1024

ExpectedOutputKind = Literal["image", "video", "audio"]

_REQUIRED_PY_PACKAGES: tuple[tuple[str, str], ...] = (
    ("onnxruntime", "onnxruntime"),
    ("numpy", "numpy"),
    ("PIL", "pillow"),
    ("pydantic", "pydantic"),
    ("pydantic_settings", "pydantic-settings"),
    ("yaml", "pyyaml"),
    ("httpx", "httpx"),
    ("websockets", "websockets"),
    ("starlette", "starlette"),
    ("psutil", "psutil"),
)

_MODEL_COMBO_INPUT_KEYS: frozenset[str] = frozenset(
    {
        "ckpt_name",
        "unet_name",
        "clip_name",
        "vae_name",
        "lora_name",
        "model_name",
        "text_encoder",
        "mmaudio_model",
        "vae_model",
        "synchformer_model",
        "clip_model",
        "audio_encoder_name",
    }
)

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".webm", ".mov", ".mkv", ".avi"})
_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".flac", ".wav", ".mp3", ".ogg", ".m4a", ".aac"})
_L4_TOKEN_RE = re.compile(r"\bL4\b", re.IGNORECASE)
_G4_TOKEN_RE = re.compile(r"\b(?:G4|RTX\s+PRO\s+6000|B200)\b", re.IGNORECASE)

# Showcase video filenames and strict target delivery specifications.
VIDEO_1_KEY = "01_live_action_1080p_minifilm"
VIDEO_2_KEY = "02_anime_2d_cinema_24fps"
VIDEO_3_KEY = "03_cgi_3d_stylized_clip"
VIDEO_4_KEY = "04_flf2v_commercial_transition"
VIDEO_5_KEY = "05_vertical_9x16_talking_short"

ALL_VIDEO_KEYS: tuple[str, ...] = (
    VIDEO_1_KEY,
    VIDEO_2_KEY,
    VIDEO_3_KEY,
    VIDEO_4_KEY,
    VIDEO_5_KEY,
)

VIDEO_ALIAS_MAP: dict[str, str] = {
    "1": VIDEO_1_KEY,
    "01": VIDEO_1_KEY,
    "v1": VIDEO_1_KEY,
    "live": VIDEO_1_KEY,
    VIDEO_1_KEY: VIDEO_1_KEY,
    "2": VIDEO_2_KEY,
    "02": VIDEO_2_KEY,
    "v2": VIDEO_2_KEY,
    "anime": VIDEO_2_KEY,
    VIDEO_2_KEY: VIDEO_2_KEY,
    "3": VIDEO_3_KEY,
    "03": VIDEO_3_KEY,
    "v3": VIDEO_3_KEY,
    "cgi": VIDEO_3_KEY,
    VIDEO_3_KEY: VIDEO_3_KEY,
    "4": VIDEO_4_KEY,
    "04": VIDEO_4_KEY,
    "v4": VIDEO_4_KEY,
    "flf2v": VIDEO_4_KEY,
    VIDEO_4_KEY: VIDEO_4_KEY,
    "5": VIDEO_5_KEY,
    "05": VIDEO_5_KEY,
    "v5": VIDEO_5_KEY,
    "s2v": VIDEO_5_KEY,
    "short": VIDEO_5_KEY,
    VIDEO_5_KEY: VIDEO_5_KEY,
}


@dataclass(frozen=True, slots=True)
class VideoTargetSpec:
    """Target output contract for one v0.3.0 showcase video."""

    key: str
    mp4_filename: str
    srt_filename: str | None
    expected_width: int
    expected_height: int
    expected_fps: int


VIDEO_TARGETS: dict[str, VideoTargetSpec] = {
    VIDEO_1_KEY: VideoTargetSpec(
        key=VIDEO_1_KEY,
        mp4_filename=f"{VIDEO_1_KEY}.mp4",
        srt_filename=f"{VIDEO_1_KEY}.srt",
        expected_width=1920,
        expected_height=1080,
        expected_fps=TARGET_DELIVERY_FPS,
    ),
    VIDEO_2_KEY: VideoTargetSpec(
        key=VIDEO_2_KEY,
        mp4_filename=f"{VIDEO_2_KEY}.mp4",
        srt_filename=None,
        expected_width=1280,
        expected_height=720,
        expected_fps=TARGET_DELIVERY_FPS,
    ),
    VIDEO_3_KEY: VideoTargetSpec(
        key=VIDEO_3_KEY,
        mp4_filename=f"{VIDEO_3_KEY}.mp4",
        srt_filename=None,
        expected_width=1280,
        expected_height=720,
        expected_fps=TARGET_DELIVERY_FPS,
    ),
    VIDEO_4_KEY: VideoTargetSpec(
        key=VIDEO_4_KEY,
        mp4_filename=f"{VIDEO_4_KEY}.mp4",
        srt_filename=None,
        expected_width=1280,
        expected_height=720,
        expected_fps=TARGET_DELIVERY_FPS,
    ),
    VIDEO_5_KEY: VideoTargetSpec(
        key=VIDEO_5_KEY,
        mp4_filename=f"{VIDEO_5_KEY}.mp4",
        srt_filename=f"{VIDEO_5_KEY}.srt",
        expected_width=720,
        expected_height=1280,
        expected_fps=TARGET_DELIVERY_FPS,
    ),
}


@dataclass(frozen=True, slots=True)
class ShowcaseConfig:
    """Resolved CLI parameters for the RigSlate v0.3.0 5-video showcase run."""

    repo_root: Path
    models_dir: Path
    out_dir: Path
    work_dir: Path
    comfyui_dir: Path
    comfyui_url: str
    comfyui_input_dir: Path | None
    selected_videos: tuple[str, ...]
    force: bool
    skip_bootstrap: bool
    tier_override: str | None
    timeout_sec: float


@dataclass(frozen=True, slots=True)
class GpuTelemetry:
    """NVIDIA CUDA GPU telemetry and detected RigSlate hardware tier."""

    name: str
    sku: str
    vram_total_mb: int
    vram_free_mb: int
    effective_vram_mb: int
    detected_tier: str
    platform: str


@dataclass(frozen=True, slots=True)
class VramFlushRecord:
    """Measured GPU VRAM before and after a ComfyUI POST /free eviction call."""

    label: str
    vram_total_mb: int
    vram_free_before_mb: int
    vram_used_before_mb: int
    vram_free_after_mb: int
    vram_used_after_mb: int
    vram_reclaimed_mb: int
    flush_duration_sec: float


@dataclass(frozen=True, slots=True)
class VideoVerificationResult:
    """Strict automated verification record for one finished showcase MP4."""

    key: str
    path: str
    size_bytes: int
    sha256: str
    width: int
    height: int
    duration_ms: int
    fps: float
    video_codec: str
    audio_codec: str
    audio_sample_rate: int | None
    audio_channels: int | None
    has_audio: bool
    mean_volume_db: float
    max_volume_db: float | None
    video_duration_sec: float | None
    audio_duration_sec: float | None
    av_sync_delta_ms: float
    non_black: bool
    mean_luma: float
    diff_15_to_50: float
    diff_50_to_85: float
    diff_15_to_85: float
    motion_diff_mean: float
    srt_path: str | None
    srt_cue_count: int


class CudaRuntimeRequiredError(RuntimeError):
    """Raised when no NVIDIA CUDA GPU is attached or ComfyUI is not running on CUDA."""


class ObjectInfoValidationError(RuntimeError):
    """Raised when required nodes or model weights fail live /object_info validation."""


class CudaOomExecutionError(RuntimeError):
    """Raised when ComfyUI aborts execution with a CUDA out-of-memory error."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _log(section: str, message: str) -> None:
    print(f"[{section}] {message}", flush=True)


def _unlink_quietly_sync(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _file_size_sync(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def _copy_file_atomic_sync(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dest)
        return dest
    except BaseException:
        _unlink_quietly_sync(tmp_path)
        raise


def _write_json_atomic_sync(dest: Path, payload: dict[str, Any]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, dest)
        return dest
    except BaseException:
        _unlink_quietly_sync(tmp_path)
        raise


def _read_json_dict_sync(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _resolve_repo_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "apps" / "server" / "rigslate_server").is_dir():
        return candidate
    if (DEFAULT_COLAB_REPO_DIR / "apps" / "server" / "rigslate_server").is_dir():
        return DEFAULT_COLAB_REPO_DIR
    return candidate


def _configure_sys_path_and_env(repo_root: Path, models_dir: Path) -> None:
    server_src_dir = repo_root / "apps" / "server"
    if server_src_dir.is_dir():
        src_str = str(server_src_dir)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
    os.environ["RIGSLATE_MODELS_DIR"] = str(models_dir)


def ensure_python_dependencies() -> list[str]:
    """Install missing runtime Python packages via pip install -q."""
    missing_pip_specs: list[str] = []
    for import_name, pip_name in _REQUIRED_PY_PACKAGES:
        if importlib.util.find_spec(import_name) is None:
            missing_pip_specs.append(pip_name)

    if not missing_pip_specs:
        _log("deps", "All required Python packages are already installed.")
        return []

    _log("deps", f"Installing missing Python packages: {', '.join(missing_pip_specs)}")
    cmd = [sys.executable, "-m", "pip", "install", "-q", *missing_pip_specs]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"pip install failed (exit {proc.returncode}) for {missing_pip_specs}: {detail}"
        )
    _log("deps", f"Installed packages successfully: {', '.join(missing_pip_specs)}")
    return missing_pip_specs


def _hash_file_sha256_sync(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_models_registry_sync(repo_root: Path) -> dict[str, dict[str, Any]]:
    """Load registry/models.json keyed by model_id."""
    models_path = repo_root / "registry" / "models.json"
    parsed = json.loads(models_path.read_text(encoding="utf-8"))
    entries = parsed.get("models")
    if not isinstance(entries, list):
        raise ValueError(f"Expected 'models' list in {models_path}")
    registry: dict[str, dict[str, Any]] = {}
    for item in entries:
        if isinstance(item, dict) and isinstance(item.get("model_id"), str):
            registry[item["model_id"]] = item
    return registry


def load_presets_registry_sync(repo_root: Path) -> dict[str, dict[str, Any]]:
    """Load registry/presets.json keyed by preset id."""
    presets_path = repo_root / "registry" / "presets.json"
    parsed = json.loads(presets_path.read_text(encoding="utf-8"))
    entries = parsed.get("presets") if isinstance(parsed, dict) else parsed
    if not isinstance(entries, list):
        raise ValueError(f"Expected JSON array of presets in {presets_path}")
    presets: dict[str, dict[str, Any]] = {}
    for item in entries:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            presets[item["id"]] = item
    return presets


def required_model_ids_for_showcase(
    tier: str,
    selected_videos: tuple[str, ...],
) -> list[str]:
    """Return ordered unique model_ids needed for the selected showcase videos and tier."""
    is_high_tier = tier in {"tier_std_16g", "tier_pro_24g"}
    selected = set(selected_videos)
    ordered: list[str] = []

    def _add(*ids: str) -> None:
        for mid in ids:
            if mid not in ordered:
                ordered.append(mid)

    def _add_wan22_core() -> None:
        if is_high_tier:
            _add(
                "wan22_i2v_14b_fp8_e4m3fn",
                "wan22_i2v_14b_low_noise_fp8",
                "umt5_xxl_fp8_e4m3fn",
                "wan21_vae_fp16",
                "clip_vision_h_fp16",
                "wan_lightx2v_lightning_lora",
                "wan_lightx2v_lightning_low_noise_lora",
            )
        elif tier == "tier_mid_12g":
            _add(
                "wan22_i2v_14b_gguf_q5_k_m",
                "wan22_i2v_14b_low_noise_gguf_q5_k_m",
                "umt5_xxl_gguf_q4_k_m",
                "wan21_vae_fp16",
                "clip_vision_h_fp16",
                "wan_lightx2v_lightning_lora",
                "wan_lightx2v_lightning_low_noise_lora",
            )
        else:
            _add(
                "wan22_ti2v_5b_gguf_q4_k_m",
                "umt5_xxl_gguf_q4_k_m",
                "wan22_vae_fp16",
                "clip_vision_h_fp16",
                "wan_lightx2v_rank32_lora",
            )

    def _add_mmaudio() -> None:
        _add(
            "mmaudio_large_44k_v2_fp16",
            "mmaudio_vae_44k_fp16",
            "mmaudio_synchformer_fp16",
            "mmaudio_clip_vit_h_fp16",
        )

    if VIDEO_1_KEY in selected:
        _add("realvisxl_v5_fp16")
        _add_wan22_core()
        _add("wan_cam_dolly_in_v1")
        _add_mmaudio()
        _add("seedvr2_3b_fp8", "seedvr2_ema_vae_fp16")
        _add("rife_v4")
        _add("kokoro_82m_v1_onnx", "kokoro_voice_bm_george")
        _add("acestep_15_turbo_aio")

    if VIDEO_2_KEY in selected:
        _add("flux1_schnell_fp8")
        _add_wan22_core()
        _add("wan_cam_truck_right_v1")
        _add_mmaudio()
        _add("rife_v4")

    if VIDEO_3_KEY in selected:
        _add("flux1_schnell_fp8")
        _add_wan22_core()
        _add("wan_cam_dolly_in_v1")
        _add_mmaudio()
        _add("rife_v4")

    if VIDEO_4_KEY in selected:
        _add("realvisxl_v5_fp16")
        _add_wan22_core()
        _add("wan_cam_dolly_in_v1")
        _add("rife_v4")
        _add("kokoro_82m_v1_onnx", "kokoro_voice_am_adam")
        _add("acestep_15_turbo_aio")

    if VIDEO_5_KEY in selected:
        _add("realvisxl_v5_fp16")
        _add("kokoro_82m_v1_onnx", "kokoro_voice_af_heart")
        if is_high_tier:
            _add(
                "wan22_s2v_14b_fp8",
                "wav2vec2_large_english_fp16",
                "umt5_xxl_fp8_e4m3fn",
                "wan21_vae_fp16",
            )
        else:
            _add(
                "wan22_s2v_14b_q4_k_m",
                "wav2vec2_large_english_fp16",
                "umt5_xxl_gguf_q4_k_m",
                "wan21_vae_fp16",
            )

    return ordered


def _find_cached_model_file(
    models_dir: Path,
    target_subdir: str,
    filename: str,
) -> Path | None:
    """Locate an already-cached model file across target_subdir and checkpoint aliases."""
    candidates: list[Path] = [models_dir / target_subdir / filename]
    if target_subdir == "diffusion_models":
        candidates.append(models_dir / "checkpoints" / filename)
    elif target_subdir == "checkpoints":
        candidates.append(models_dir / "diffusion_models" / filename)
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def _download_with_curl_and_verify_sync(
    *,
    urls: list[str],
    dest_path: Path,
    expected_sha256: str,
    model_id: str,
) -> Path:
    """Download a missing model with curl -L --fail -C - and verify exact SHA-256."""
    curl_bin = shutil.which("curl")
    if curl_bin is None:
        raise RuntimeError(f"curl binary is required to download missing model '{model_id}'.")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f"{dest_path.name}.part")
    last_error = ""

    for url in urls:
        _log("models", f"Downloading {model_id} -> {dest_path} from {url}")
        cmd = [
            curl_bin,
            "-L",
            "--fail",
            "-C",
            "-",
            "--retry",
            "3",
            "--retry-delay",
            "3",
            "--connect-timeout",
            "30",
            "-o",
            str(part_path),
            url,
        ]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0 and part_path.is_file() and part_path.stat().st_size > 0:
            actual_sha = _hash_file_sha256_sync(part_path)
            if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
                _unlink_quietly_sync(part_path)
                last_error = (
                    f"SHA-256 mismatch for {model_id} from {url}: "
                    f"expected {expected_sha256}, got {actual_sha}"
                )
                _log("models", f"WARNING: {last_error}")
                continue
            os.replace(part_path, dest_path)
            _log(
                "models",
                f"Verified {model_id} ({dest_path.stat().st_size:,} bytes, "
                f"sha256={actual_sha[:12]}...)",
            )
            return dest_path
        last_error = f"curl exited with code {proc.returncode} for {url}"
        _log("models", f"WARNING: {last_error}")

    raise RuntimeError(f"Failed to download and verify model '{model_id}': {last_error}")


def ensure_models_cached_sync(
    models_dir: Path,
    model_ids: list[str],
    registry: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Ensure every required model is cached under models_dir; download missing via curl."""
    cached: list[str] = []
    downloaded: list[str] = []

    for model_id in model_ids:
        entry = registry.get(model_id)
        if entry is None:
            raise KeyError(f"Model ID '{model_id}' not found in registry/models.json.")

        filename = str(entry["filename"])
        target_subdir = str(entry["target_subdir"])
        expected_size = int(entry.get("size_bytes") or 0)
        expected_sha = str(entry.get("sha256") or "").strip()

        existing = _find_cached_model_file(models_dir, target_subdir, filename)
        if existing is not None:
            actual_size = existing.stat().st_size
            size_ok = (expected_size <= 0 and actual_size > 0) or (
                expected_size > 0 and actual_size == expected_size
            )
            if size_ok:
                cached.append(f"{model_id} ({existing.parent.name}/{existing.name})")
                continue
            # Existing file size differs from registry; verify SHA-256 before re-downloading.
            if expected_sha:
                actual_sha = _hash_file_sha256_sync(existing)
                if actual_sha.lower() == expected_sha.lower():
                    cached.append(f"{model_id} ({existing.parent.name}/{existing.name})")
                    continue
            _log(
                "models",
                f"Incomplete/mismatched cache file for {model_id} at {existing} "
                f"(size={actual_size}, expected={expected_size}); re-downloading cleanly.",
            )
            _unlink_quietly_sync(existing)

        urls: list[str] = []
        primary_url = str(entry.get("download_url") or "").strip()
        if primary_url:
            urls.append(primary_url)
        raw_mirrors = entry.get("mirror_urls")
        if isinstance(raw_mirrors, list):
            for mirror in raw_mirrors:
                if isinstance(mirror, str) and mirror.strip() and mirror.strip() not in urls:
                    urls.append(mirror.strip())
        if not urls:
            raise RuntimeError(f"Model '{model_id}' is missing and has no download_url.")

        dest_path = models_dir / target_subdir / filename
        _download_with_curl_and_verify_sync(
            urls=urls,
            dest_path=dest_path,
            expected_sha256=expected_sha,
            model_id=model_id,
        )
        downloaded.append(f"{model_id} ({target_subdir}/{filename})")

    _log(
        "models",
        f"Model cache ready: {len(cached)} cached, {len(downloaded)} downloaded.",
    )
    return {
        "models_dir": str(models_dir),
        "cached_count": len(cached),
        "downloaded_count": len(downloaded),
        "cached": cached,
        "downloaded": downloaded,
    }


def write_colab_extra_model_paths_sync(models_dir: Path, dest_path: Path) -> Path:
    """Atomically write ComfyUI extra_model_paths.yaml mapping all RigSlate model subdirs."""
    import yaml

    resolved_models_dir = models_dir.expanduser().resolve(strict=False)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, dict[str, str]] = {
        "rigslate": {
            "base_path": str(resolved_models_dir),
            "checkpoints": "checkpoints\ndiffusion_models",
            "diffusion_models": "diffusion_models",
            "unet": "diffusion_models",
            "loras": "loras",
            "vae": "vae",
            "text_encoders": "text_encoders",
            "clip": "text_encoders",
            "clip_vision": "clip_vision",
            "upscale_models": "upscale_models",
            "latent_upscale_models": "latent_upscale_models",
            "mmaudio": "mmaudio",
            "frame_interpolation": "frame_interpolation",
            "audio_encoders": "audio_encoders",
            "tts": "tts",
        }
    }
    serialized = yaml.safe_dump(payload, sort_keys=False)
    tmp_path = dest_path.with_name(f".{dest_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, dest_path)
    except BaseException:
        _unlink_quietly_sync(tmp_path)
        raise
    return dest_path


def _run_git(args: list[str], *, cwd: Path | None = None) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd is not None else None,
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (exit {proc.returncode}): {detail}")
    return proc.stdout.strip()


def _probe_comfyui_stats_sync(base_url: str, *, timeout_sec: float = 4.0) -> dict[str, Any] | None:
    import httpx

    try:
        with httpx.Client(base_url=base_url, timeout=timeout_sec, trust_env=False) as client:
            resp = client.get("/system_stats")
            if resp.status_code != 200:
                return None
            parsed = resp.json()
            return parsed if isinstance(parsed, dict) else None
    except (httpx.HTTPError, ValueError, OSError):
        return None


def _tail_file_lines_sync(path: Path, max_lines: int = 60) -> str:
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


def _ensure_git_repo_at_commit_sync(
    *,
    repo_url: str,
    commit: str,
    target_dir: Path,
    requirements_rel: str | None = None,
    label: str,
) -> bool:
    """Clone or checkout target_dir to pinned commit; returns True if newly cloned or updated."""
    changed = False
    if not (target_dir / ".git").is_dir():
        _log("bootstrap", f"Cloning {label} into {target_dir}...")
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        _run_git(["clone", repo_url, str(target_dir)])
        changed = True

    current_head = _run_git(["rev-parse", "HEAD"], cwd=target_dir)
    if commit and current_head.lower() != commit.lower():
        _log("bootstrap", f"Checking out pinned {label} commit {commit[:12]}...")
        _run_git(["fetch", "--all", "--tags"], cwd=target_dir)
        _run_git(["checkout", "--force", commit], cwd=target_dir)
        changed = True
    else:
        _log("bootstrap", f"{label} already at pinned commit {current_head[:12]}.")

    if changed and requirements_rel:
        req_path = target_dir / requirements_rel
        if req_path.is_file():
            _log("bootstrap", f"Installing requirements for {label}: {req_path}")
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_path)],
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(
                    f"pip install -r {req_path} failed (exit {proc.returncode}): {detail}"
                )
    return changed


def bootstrap_and_ensure_comfyui_sync(
    config: ShowcaseConfig,
    *,
    active_tier: str,
) -> dict[str, Any]:
    """Ensure ComfyUI + pinned custom nodes + extra_model_paths.yaml and detached server."""
    manifest_path = config.repo_root / "engine" / "nodes_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    comfy_spec = manifest.get("comfyui", {})
    comfy_repo_url = str(
        comfy_spec.get("repo_url") or "https://github.com/comfyanonymous/ComfyUI.git"
    )
    comfy_commit = str(comfy_spec.get("commit") or "").strip()

    extra_yaml_path = config.comfyui_dir / "extra_model_paths.yaml"
    already_up = _probe_comfyui_stats_sync(config.comfyui_url) is not None
    if already_up:
        if config.comfyui_dir.is_dir():
            write_colab_extra_model_paths_sync(config.models_dir, extra_yaml_path)
        _log(
            "bootstrap",
            f"ComfyUI is already responding at {config.comfyui_url}/system_stats; "
            "attaching to existing runtime.",
        )
        return {
            "comfyui_dir": str(config.comfyui_dir),
            "comfyui_commit": comfy_commit,
            "extra_model_paths_yaml": str(extra_yaml_path),
            "launched_detached": False,
            "attached_existing": True,
        }

    if not config.skip_bootstrap:
        _ensure_git_repo_at_commit_sync(
            repo_url=comfy_repo_url,
            commit=comfy_commit,
            target_dir=config.comfyui_dir,
            requirements_rel="requirements.txt",
            label="ComfyUI",
        )

        needed_custom_ids = {"comfyui_video_helper_suite", "comfyui_mmaudio"}
        if active_tier in {"tier_low_8g", "tier_mid_12g"}:
            needed_custom_ids.add("comfyui_gguf")

        custom_nodes = manifest.get("custom_nodes", [])
        if isinstance(custom_nodes, list):
            for node_entry in custom_nodes:
                if not isinstance(node_entry, dict):
                    continue
                node_id = str(node_entry.get("id") or "")
                if node_id not in needed_custom_ids:
                    continue
                install_subdir = str(node_entry.get("install_subdir") or f"custom_nodes/{node_id}")
                _ensure_git_repo_at_commit_sync(
                    repo_url=str(node_entry["repo_url"]),
                    commit=str(node_entry.get("commit") or ""),
                    target_dir=config.comfyui_dir / install_subdir,
                    requirements_rel=str(node_entry.get("requirements_file") or "") or None,
                    label=str(node_entry.get("name") or node_id),
                )

    main_py = config.comfyui_dir / "main.py"
    if not main_py.is_file():
        raise RuntimeError(
            f"ComfyUI entrypoint not found at {main_py}. "
            "Run without --skip-bootstrap or verify --comfyui-dir."
        )

    write_colab_extra_model_paths_sync(config.models_dir, extra_yaml_path)
    _log("bootstrap", f"Wrote ComfyUI extra_model_paths.yaml -> {extra_yaml_path}")

    parsed_url = urlsplit(config.comfyui_url)
    listen_host = parsed_url.hostname or "127.0.0.1"
    listen_port = parsed_url.port or 8188
    log_path = config.out_dir / "comfyui_v03_showcase.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    launch_cmd = [
        sys.executable,
        str(main_py),
        "--listen",
        listen_host,
        "--port",
        str(listen_port),
    ]
    _log("bootstrap", f"Launching ComfyUI detached -> {config.comfyui_url} (log: {log_path})")
    with log_path.open("ab") as lf:
        proc = subprocess.Popen(
            launch_cmd,
            cwd=str(config.comfyui_dir),
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=lf,
            start_new_session=True,
            close_fds=True,
        )

    deadline = time.monotonic() + COMFYUI_BOOT_TIMEOUT_SEC
    last_log_t = 0.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = _tail_file_lines_sync(log_path, 60)
            raise RuntimeError(
                f"ComfyUI exited early with code {proc.returncode}.\n"
                f"--- ComfyUI log tail ---\n{tail}"
            )
        if _probe_comfyui_stats_sync(config.comfyui_url) is not None:
            _log("bootstrap", f"ComfyUI ready at {config.comfyui_url} (pid={proc.pid}).")
            return {
                "comfyui_dir": str(config.comfyui_dir),
                "comfyui_commit": comfy_commit,
                "extra_model_paths_yaml": str(extra_yaml_path),
                "launched_detached": True,
                "attached_existing": False,
                "pid": proc.pid,
                "log_path": str(log_path),
            }
        now = time.monotonic()
        if now - last_log_t >= 10.0:
            _log("bootstrap", "Waiting for ComfyUI /system_stats to come online...")
            last_log_t = now
        time.sleep(2.0)

    tail = _tail_file_lines_sync(log_path, 60)
    raise RuntimeError(
        f"Timed out after {COMFYUI_BOOT_TIMEOUT_SEC:.0f}s waiting for ComfyUI at "
        f"{config.comfyui_url}.\n--- ComfyUI log tail ---\n{tail}"
    )


def detect_gpu_sku(gpu_name: str) -> str:
    """Classify an NVIDIA GPU name string into a canonical SKU label."""
    upper = gpu_name.upper()
    if "H200" in upper:
        return "H200"
    if "H100" in upper:
        return "H100"
    if "A100" in upper:
        return "A100"
    if _G4_TOKEN_RE.search(gpu_name) is not None:
        return "G4"
    if "L40" in upper:
        return "L40"
    if _L4_TOKEN_RE.search(gpu_name) is not None:
        return "L4"
    if "RTX" in upper:
        return "RTX"
    if "A10" in upper:
        return "A10"
    if "T4" in upper:
        return "T4"
    if "V100" in upper:
        return "V100"
    return "NVIDIA_CUDA"


def detect_cuda_gpu_sync() -> GpuTelemetry:
    """Require an attached NVIDIA CUDA GPU via nvidia-smi and classify active tier."""
    from rigslate_server.hardware.profiler import classify_tier, probe_gpu_nvidia_smi

    gpu_info = probe_gpu_nvidia_smi()
    if gpu_info is None:
        raise CudaRuntimeRequiredError(
            "No NVIDIA CUDA GPU detected via nvidia-smi. Attach an NVIDIA CUDA GPU "
            "runtime (A100, L4, H100, G4, or RTX) and rerun."
        )

    gpu_name, vram_total_mb, vram_free_mb = gpu_info
    if vram_total_mb <= 0:
        raise CudaRuntimeRequiredError(
            f"nvidia-smi reported invalid VRAM capacity ({vram_total_mb} MiB) for '{gpu_name}'."
        )

    host_platform = platform.system().lower()
    detected_tier, effective_vram_mb = classify_tier(
        vram_total_mb,
        platform_name=host_platform,
    )
    return GpuTelemetry(
        name=gpu_name,
        sku=detect_gpu_sku(gpu_name),
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        effective_vram_mb=effective_vram_mb,
        detected_tier=str(detected_tier),
        platform=host_platform,
    )


async def verify_comfyui_cuda_runtime(base_url: str) -> dict[str, Any]:
    """Query ComfyUI /system_stats and verify an active CUDA compute device."""
    import httpx

    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0, trust_env=False) as client:
            response = await client.get("/system_stats")
            response.raise_for_status()
            payload: Any = response.json()
    except (httpx.HTTPError, ValueError, OSError) as exc:
        raise RuntimeError(f"ComfyUI /system_stats at {base_url} is unreachable: {exc}") from exc

    if not isinstance(payload, dict):
        raise RuntimeError(f"ComfyUI /system_stats returned unexpected payload: {type(payload)}")

    devices = payload.get("devices")
    if not isinstance(devices, list) or not devices:
        raise CudaRuntimeRequiredError(
            "ComfyUI /system_stats reported zero compute devices; CUDA GPU is required."
        )

    cuda_devices = [
        dev
        for dev in devices
        if isinstance(dev, dict) and str(dev.get("type") or "").strip().lower() == "cuda"
    ]
    if not cuda_devices:
        reported = [
            f"{dev.get('name', 'unknown')} (type={dev.get('type', 'unknown')})"
            for dev in devices
            if isinstance(dev, dict)
        ]
        raise CudaRuntimeRequiredError(
            "ComfyUI is not running on a CUDA device. "
            f"Reported devices: {', '.join(reported) or 'none'}."
        )

    primary = cuda_devices[0]
    vram_total_mb = int(primary.get("vram_total") or 0) // (1024 * 1024)
    vram_free_mb = int(primary.get("vram_free") or 0) // (1024 * 1024)
    return {
        "device_name": str(primary.get("name") or "CUDA GPU"),
        "device_type": str(primary.get("type") or "cuda"),
        "vram_total_mb": vram_total_mb,
        "vram_free_mb": vram_free_mb,
        "vram_used_mb": max(0, vram_total_mb - vram_free_mb),
    }


def _extract_input_schema_sections(
    node_meta: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_input = node_meta.get("input")
    if not isinstance(raw_input, dict):
        return ({}, {})
    raw_required = raw_input.get("required")
    raw_optional = raw_input.get("optional")
    required: dict[str, Any] = dict(raw_required) if isinstance(raw_required, dict) else {}
    optional: dict[str, Any] = dict(raw_optional) if isinstance(raw_optional, dict) else {}
    return (required, optional)


def _extract_dynamic_widget_keys(
    required_schema: dict[str, Any],
    optional_schema: dict[str, Any],
    node_inputs: dict[str, Any],
) -> set[str]:
    dynamic_keys: set[str] = set()
    combined = {**required_schema, **optional_schema}

    for input_name, spec in combined.items():
        if not isinstance(spec, list) or len(spec) < 2 or not isinstance(spec[1], dict):
            continue
        meta = spec[1]
        if meta.get("image_upload"):
            dynamic_keys.add("upload")

        formats_map = meta.get("formats")
        if isinstance(formats_map, dict):
            selected_format = node_inputs.get(input_name)
            if isinstance(selected_format, str) and selected_format in formats_map:
                widget_defs = formats_map[selected_format]
                if isinstance(widget_defs, list):
                    for item in widget_defs:
                        if isinstance(item, list) and item and isinstance(item[0], str):
                            dynamic_keys.add(item[0])
                        elif isinstance(item, dict) and isinstance(item.get("name"), str):
                            dynamic_keys.add(item["name"])

    return dynamic_keys


def _extract_combo_options(
    object_info: dict[str, Any],
    class_type: str,
    input_name: str,
) -> list[str] | None:
    """Extract combo choices supporting legacy [[choices...]] and v3 ['COMBO', {'options': ...}]."""
    node_meta = object_info.get(class_type)
    if not isinstance(node_meta, dict):
        return None
    required_schema, optional_schema = _extract_input_schema_sections(node_meta)
    spec = required_schema.get(input_name)
    if spec is None:
        spec = optional_schema.get(input_name)
    if not isinstance(spec, list) or not spec:
        return None
    first = spec[0]
    if isinstance(first, list):
        return [str(item) for item in first]
    if first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        raw_options = spec[1].get("options")
        if raw_options is None:
            raw_options = spec[1].get("values")
        if isinstance(raw_options, list):
            return [str(item) for item in raw_options]
    return None


def _match_combo_choice(desired: str, options: list[str]) -> str | None:
    if desired in options:
        return desired
    desired_base = Path(desired.replace("\\", "/")).name
    for option in options:
        if Path(option.replace("\\", "/")).name == desired_base:
            return option
    return None


def resolve_graph_model_choices_in_place(
    graph: dict[str, Any],
    object_info: dict[str, Any],
) -> dict[str, Any]:
    """Map model loader filenames to exact ComfyUI combo entries when stored in subpaths."""
    resolved = copy.deepcopy(graph)
    for node_id, node in resolved.items():
        if str(node_id).startswith("_") or not isinstance(node, dict):
            continue
        class_type = str(node.get("class_type") or "")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for key, value in list(inputs.items()):
            if key not in _MODEL_COMBO_INPUT_KEYS or not isinstance(value, str):
                continue
            options = _extract_combo_options(object_info, class_type, key)
            if options is None:
                continue
            matched = _match_combo_choice(value, options)
            if matched is not None:
                inputs[key] = matched
    return resolved


def validate_graph_against_object_info(
    workflow_name: str,
    graph: dict[str, Any],
    object_info: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Validate node class_types, inputs, edge refs, and model combo choices vs /object_info."""
    errors: list[str] = []
    executable_nodes: dict[str, dict[str, Any]] = {
        str(node_id): node
        for node_id, node in graph.items()
        if not str(node_id).startswith("_") and isinstance(node, dict)
    }

    if not executable_nodes:
        errors.append(f"[{workflow_name}] compiled graph contains zero executable nodes.")
        return (
            {
                "workflow_name": workflow_name,
                "node_count": 0,
                "validated_model_choices": {},
                "passed": False,
            },
            errors,
        )

    validated_model_choices: dict[str, str] = {}
    for node_id, node in executable_nodes.items():
        raw_class_type = node.get("class_type")
        if not isinstance(raw_class_type, str) or not raw_class_type.strip():
            errors.append(f"[{workflow_name}] node {node_id}: missing valid class_type.")
            continue
        class_type = raw_class_type.strip()

        node_meta = object_info.get(class_type)
        if not isinstance(node_meta, dict):
            errors.append(
                f"[{workflow_name}] node {node_id}: class_type '{class_type}' is missing "
                "from live ComfyUI /object_info."
            )
            continue

        raw_inputs = node.get("inputs")
        if not isinstance(raw_inputs, dict):
            errors.append(f"[{workflow_name}] node {node_id} ({class_type}): missing inputs dict.")
            continue

        required_schema, optional_schema = _extract_input_schema_sections(node_meta)
        dynamic_keys = _extract_dynamic_widget_keys(required_schema, optional_schema, raw_inputs)
        allowed_keys = set(required_schema.keys()) | set(optional_schema.keys()) | dynamic_keys

        for req_key in sorted(required_schema.keys()):
            if req_key not in raw_inputs:
                errors.append(
                    f"[{workflow_name}] node {node_id} ({class_type}): missing required "
                    f"input '{req_key}'."
                )

        for provided_key, provided_val in raw_inputs.items():
            if provided_key not in allowed_keys:
                errors.append(
                    f"[{workflow_name}] node {node_id} ({class_type}): input '{provided_key}' "
                    f"not in /object_info schema (allowed: {sorted(allowed_keys)})."
                )
            if (
                isinstance(provided_val, list)
                and len(provided_val) == 2
                and isinstance(provided_val[0], str)
                and isinstance(provided_val[1], int)
                and not isinstance(provided_val[1], bool)
            ):
                src_id = provided_val[0]
                if src_id not in executable_nodes:
                    errors.append(
                        f"[{workflow_name}] node {node_id} ({class_type}).{provided_key}: "
                        f"references unknown node '{src_id}'."
                    )
                continue

            if provided_key in _MODEL_COMBO_INPUT_KEYS and isinstance(provided_val, str):
                options = _extract_combo_options(object_info, class_type, provided_key)
                if options is not None:
                    matched = _match_combo_choice(provided_val, options)
                    if matched is not None:
                        validated_model_choices[f"{node_id}.{provided_key}"] = matched
                    else:
                        sample = ", ".join(options[:8]) if options else "<none>"
                        errors.append(
                            f"[{workflow_name}] node {node_id} ({class_type}).{provided_key}="
                            f"'{provided_val}' missing from live ComfyUI options "
                            f"({len(options)} available: {sample})."
                        )

    return (
        {
            "workflow_name": workflow_name,
            "node_count": len(executable_nodes),
            "validated_model_choices": validated_model_choices,
            "passed": len(errors) == 0,
        },
        errors,
    )


def validate_showcase_object_info(
    *,
    compiler: WorkflowCompiler,
    presets: dict[str, dict[str, Any]],
    object_info: dict[str, Any],
    active_tier: HardwareTierId,
    selected_videos: tuple[str, ...],
) -> dict[str, Any]:
    """Compile and validate all v0.3.0 showcase workflows against live /object_info."""
    from rigslate_server.compiler.workflow_compiler import (
        DEFAULT_AUDIO_CFG,
        DEFAULT_AUDIO_NEGATIVE_PROMPT,
        DEFAULT_AUDIO_STEPS,
        MMAUDIO_SYNC_FPS,
    )

    selected = set(selected_videos)
    checks: list[tuple[str, CompiledWorkflow]] = []
    dolly_preset = presets["dolly_push_in"]
    truck_preset = presets["truck_right"]
    locked_preset = presets["locked_tripod"]

    if selected & {VIDEO_1_KEY, VIDEO_4_KEY, VIDEO_5_KEY}:
        checks.append(
            (
                "startframe_realvisxl",
                compiler.compile_start_frame(
                    prompt="sunlit Atlantic stone lighthouse on coastal cliffs, 35mm lens",
                    aspect_ratio="16:9",
                    tier=active_tier,
                    seed=101,
                    model_preference="realvisxl_v5",
                    visual_style="live_action_realism",
                    subtle_film_grain=True,
                ),
            )
        )

    if selected & {VIDEO_2_KEY, VIDEO_3_KEY}:
        checks.append(
            (
                "startframe_flux_schnell",
                compiler.compile_start_frame(
                    prompt="hand-drawn 2D Japanese anime coastal commuter train by turquoise sea",
                    aspect_ratio="16:9",
                    tier=active_tier,
                    seed=102,
                    model_preference="flux1_schnell",
                    visual_style="anime_2d",
                ),
            )
        )

    if selected & {VIDEO_1_KEY, VIDEO_3_KEY}:
        checks.append(
            (
                "wan22_i2v_dolly",
                compiler.compile_i2v(
                    shot={
                        "id": "pf_wan22_dolly",
                        "preset_id": "dolly_push_in",
                        "prompt": "coastal lighthouse cliffs with crashing waves",
                        "params": {
                            "engine_backend": "wan22_i2v",
                            "aspect_ratio": "16:9",
                            "fps": 16,
                            "frame_count": 65,
                            "quality_mode": "fast_draft",
                            "visual_style": "live_action_realism",
                        },
                    },
                    preset=dolly_preset,
                    tier=active_tier,
                    seed=103,
                    start_frame_name="pf_start.png",
                    inject_inline_rife=False,
                ),
            )
        )

    if VIDEO_2_KEY in selected:
        checks.append(
            (
                "wan22_i2v_truck_right",
                compiler.compile_i2v(
                    shot={
                        "id": "pf_wan22_truck",
                        "preset_id": "truck_right",
                        "prompt": "coastal anime commuter train gliding over turquoise sea",
                        "params": {
                            "engine_backend": "wan22_i2v",
                            "aspect_ratio": "16:9",
                            "fps": 16,
                            "frame_count": 65,
                            "quality_mode": "fast_draft",
                            "visual_style": "anime_2d",
                        },
                    },
                    preset=truck_preset,
                    tier=active_tier,
                    seed=104,
                    start_frame_name="pf_start.png",
                    inject_inline_rife=False,
                ),
            )
        )

    if selected & {VIDEO_1_KEY, VIDEO_2_KEY, VIDEO_3_KEY}:
        checks.append(
            (
                "mmaudio_v2a",
                compiler.compile_mmaudio_v2a(
                    video_filename="pf_sync24.mp4",
                    duration_sec=4.06,
                    prompt="ocean surf and coastal wind",
                    negative_prompt=DEFAULT_AUDIO_NEGATIVE_PROMPT,
                    seed=105,
                    steps=DEFAULT_AUDIO_STEPS,
                    cfg=DEFAULT_AUDIO_CFG,
                    tier=active_tier,
                    input_fps=MMAUDIO_SYNC_FPS,
                ),
            )
        )

    if VIDEO_1_KEY in selected:
        checks.append(
            (
                "seedvr2_3b_1080p",
                compiler.compile_seedvr2_upscale(
                    video_filename="pf_720p.mp4",
                    output_resolution="1080p",
                    tier_id=active_tier,
                    aspect_ratio="16:9",
                    fps=16,
                    seed=106,
                    upscale_engine="seedvr2_3b",
                ),
            )
        )

    if selected & {VIDEO_1_KEY, VIDEO_2_KEY, VIDEO_3_KEY, VIDEO_4_KEY}:
        checks.append(
            (
                "rife_v426",
                compiler.compile_rife_interpolation(
                    video_filename="pf_16fps.mp4",
                    source_fps=16.0,
                    target_fps=24,
                ),
            )
        )

    if selected & {VIDEO_1_KEY, VIDEO_4_KEY}:
        checks.append(
            (
                "acestep_15_music",
                compiler.compile_acestep_music_graph(
                    prompt="warm cinematic piano and gentle cello strings, instrumental only",
                    duration_sec=12.0,
                    bpm=80,
                    keyscale="D minor",
                    seed=107,
                    steps=8,
                ),
            )
        )

    if VIDEO_4_KEY in selected:
        checks.append(
            (
                "wan22_flf2v",
                compiler.compile_i2v(
                    shot={
                        "id": "pf_flf2v",
                        "preset_id": "dolly_push_in",
                        "prompt": "chronograph wristwatch lighting transition dawn to golden hour",
                        "params": {
                            "engine_backend": "wan22_i2v",
                            "aspect_ratio": "16:9",
                            "fps": 16,
                            "frame_count": 65,
                            "quality_mode": "fast_draft",
                            "visual_style": "live_action_realism",
                        },
                    },
                    preset=dolly_preset,
                    tier=active_tier,
                    seed=108,
                    start_frame_name="pf_a.png",
                    end_frame_name="pf_b.png",
                    inject_inline_rife=False,
                ),
            )
        )

    if VIDEO_5_KEY in selected:
        checks.append(
            (
                "wan22_s2v",
                compiler.compile_i2v(
                    shot={
                        "id": "pf_s2v",
                        "preset_id": "locked_tripod",
                        "prompt": "confident film director speaking naturally to camera",
                        "params": {
                            "engine_backend": "wan22_s2v",
                            "aspect_ratio": "1:1",
                            "width": 768,
                            "height": 768,
                            "fps": 16,
                            "frame_count": 77,
                            "quality_mode": "standard",
                            "visual_style": "live_action_realism",
                        },
                    },
                    preset=locked_preset,
                    tier=active_tier,
                    seed=109,
                    start_frame_name="pf_portrait.png",
                    dialogue_audio_name="pf_dialogue.wav",
                    inject_inline_rife=False,
                ),
            )
        )

    all_errors: list[str] = []
    proofs: dict[str, Any] = {}
    for wf_name, compiled in checks:
        summary, errors = validate_graph_against_object_info(wf_name, compiled.graph, object_info)
        summary["template_name"] = compiled.template_name
        summary["workflow_hash"] = compiled.workflow_hash
        proofs[wf_name] = summary
        all_errors.extend(errors)

    if all_errors:
        raise ObjectInfoValidationError(
            "Live ComfyUI /object_info validation failed:\n  - " + "\n  - ".join(all_errors)
        )

    return {
        "passed": True,
        "object_info_node_count": len(object_info),
        "workflows": proofs,
    }


async def stage_input_file(
    *,
    adapter: ComfyUIAdapter,
    src_path: Path,
    target_name: str,
    comfyui_input_dir: Path | None,
    staging_dir: Path,
) -> str:
    """Copy an image, video, or audio file into ComfyUI input/ or upload via /upload/image."""
    clean_name = Path(target_name).name
    if not clean_name or clean_name.startswith("."):
        raise ValueError(f"Invalid ComfyUI input target name: {target_name!r}")

    if comfyui_input_dir is not None and await asyncio.to_thread(comfyui_input_dir.is_dir):
        dest = comfyui_input_dir / clean_name
        await asyncio.to_thread(_copy_file_atomic_sync, src_path, dest)
        _log("stage", f"Copied '{src_path.name}' -> '{dest}'")
        return clean_name

    upload_source = src_path
    temp_copy: Path | None = None
    if src_path.name != clean_name:
        temp_copy = staging_dir / clean_name
        await asyncio.to_thread(_copy_file_atomic_sync, src_path, temp_copy)
        upload_source = temp_copy

    try:
        uploaded = await adapter.upload_image(upload_source)
    finally:
        if temp_copy is not None:
            await asyncio.to_thread(_unlink_quietly_sync, temp_copy)

    _log("stage", f"Uploaded '{src_path.name}' to ComfyUI input as '{uploaded}'")
    return str(uploaded)


async def flush_vram_and_record(
    adapter: ComfyUIAdapter,
    *,
    label: str,
    vram_log: list[dict[str, Any]],
    settle_sec: float = 1.0,
) -> VramFlushRecord:
    """Flush ComfyUI VRAM via POST /free and record free/used MiB before and after."""
    from rigslate_server.hardware.profiler import probe_gpu_nvidia_smi

    before_info = await asyncio.to_thread(probe_gpu_nvidia_smi)
    if before_info is None:
        raise CudaRuntimeRequiredError("nvidia-smi unavailable during VRAM flush.")
    _, total_mb, free_before_mb = before_info
    used_before_mb = max(0, total_mb - free_before_mb)

    t0 = time.monotonic()
    await adapter.free_memory(unload_models=True)
    if settle_sec > 0.0:
        await asyncio.sleep(settle_sec)
    flush_sec = round(time.monotonic() - t0, 2)

    after_info = await asyncio.to_thread(probe_gpu_nvidia_smi)
    if after_info is None:
        raise CudaRuntimeRequiredError("nvidia-smi unavailable after VRAM flush.")
    _, after_total_mb, free_after_mb = after_info
    effective_total_mb = after_total_mb if after_total_mb > 0 else total_mb
    used_after_mb = max(0, effective_total_mb - free_after_mb)
    reclaimed_mb = free_after_mb - free_before_mb

    record = VramFlushRecord(
        label=label,
        vram_total_mb=effective_total_mb,
        vram_free_before_mb=free_before_mb,
        vram_used_before_mb=used_before_mb,
        vram_free_after_mb=free_after_mb,
        vram_used_after_mb=used_after_mb,
        vram_reclaimed_mb=reclaimed_mb,
        flush_duration_sec=flush_sec,
    )
    vram_log.append(asdict(record))
    _log(
        "vram",
        f"{label}: free {free_before_mb} -> {free_after_mb} MiB "
        f"(delta {reclaimed_mb:+d} MiB, {flush_sec:.2f}s)",
    )
    return record


def _output_rank(
    bucket: str,
    ref: OutputRef,
    expected_kind: ExpectedOutputKind,
) -> tuple[int, int, int]:
    suffix = Path(ref.filename).suffix.lower()
    is_saved = 1 if ref.kind == "output" else 0
    if expected_kind == "image":
        bucket_rank = 3 if bucket == "images" else (1 if suffix in _IMAGE_EXTENSIONS else 0)
        ext_rank = 3 if suffix == ".png" else (2 if suffix in _IMAGE_EXTENSIONS else 0)
        return (bucket_rank, ext_rank, is_saved)
    if expected_kind == "audio":
        bucket_rank = 3 if bucket == "audio" else (2 if suffix in _AUDIO_EXTENSIONS else 0)
        ext_rank = 2 if suffix in _AUDIO_EXTENSIONS else 0
        return (bucket_rank, ext_rank, is_saved)

    bucket_rank = (
        3
        if bucket in {"gifs", "videos"}
        else (1 if bucket == "images" and suffix in _VIDEO_EXTENSIONS else 0)
    )
    ext_rank = (3 if "-audio" in ref.filename.lower() else 2) if suffix in _VIDEO_EXTENSIONS else 0
    return (bucket_rank, ext_rank, is_saved)


def _extract_output_ref_from_history_entry(
    entry: dict[str, Any],
    *,
    expected_kind: ExpectedOutputKind,
) -> OutputRef | None:
    from rigslate_server.engines.base import OutputRef

    outputs = entry.get("outputs")
    if not isinstance(outputs, dict):
        return None

    best_ref: OutputRef | None = None
    best_rank: tuple[int, int, int] = (-1, -1, -1)
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        for bucket in ("gifs", "videos", "audio", "images"):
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
                rank = _output_rank(bucket, ref, expected_kind)
                if (rank[0] > 0 or rank[1] > 0) and rank >= best_rank:
                    best_ref = ref
                    best_rank = rank
    return best_ref


def _extract_history_error(entry: dict[str, Any]) -> tuple[str, str] | None:
    from rigslate_server.engines.comfyui_adapter import is_cuda_oom_message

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
    return ("ENGINE_EXECUTION_ERROR", "ComfyUI reported execution error in /history.")


async def _fetch_history_entry(base_url: str, prompt_id: str) -> dict[str, Any] | None:
    import httpx

    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=15.0, trust_env=False) as client:
            response = await client.get(f"/history/{prompt_id}")
            response.raise_for_status()
            payload: Any = response.json()
    except (httpx.HTTPError, ValueError, OSError):
        return None

    if not isinstance(payload, dict):
        return None
    entry = payload.get(prompt_id)
    return entry if isinstance(entry, dict) else None


async def _is_prompt_queued(base_url: str, prompt_id: str) -> bool:
    import httpx

    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=10.0, trust_env=False) as client:
            response = await client.get("/queue")
            response.raise_for_status()
            payload: Any = response.json()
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
    expected_kind: ExpectedOutputKind,
    initial_delay_sec: float,
    poll_interval_sec: float,
    fail_if_not_queued: bool,
) -> OutputRef:
    if initial_delay_sec > 0.0:
        await asyncio.sleep(initial_delay_sec)

    missing_polls = 0
    while True:
        entry = await _fetch_history_entry(base_url, prompt_id)
        if entry is not None:
            hist_error = _extract_history_error(entry)
            if hist_error is not None:
                if hist_error[0] == "CUDA_OOM":
                    raise CudaOomExecutionError(
                        f"ComfyUI execution failed ({hist_error[0]}): {hist_error[1]}"
                    )
                raise RuntimeError(f"ComfyUI execution failed ({hist_error[0]}): {hist_error[1]}")
            output_ref = _extract_output_ref_from_history_entry(
                entry,
                expected_kind=expected_kind,
            )
            if output_ref is not None:
                return output_ref

        if fail_if_not_queued:
            still_queued = await _is_prompt_queued(base_url, prompt_id)
            if not still_queued:
                missing_polls += 1
                if missing_polls >= 3:
                    raise RuntimeError(
                        f"ComfyUI prompt '{prompt_id}' left the queue without producing outputs."
                    )
            else:
                missing_polls = 0

        await asyncio.sleep(poll_interval_sec)


async def submit_and_fetch(
    *,
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    graph: dict[str, Any],
    stage_label: str,
    expected_kind: ExpectedOutputKind,
    dest_path: Path,
    timeout_sec: float,
) -> tuple[Path, float]:
    """Resolve model combos, submit graph, await completion, and download artifact."""
    import httpx
    from rigslate_server.engines.comfyui_adapter import is_cuda_oom_message
    from rigslate_server.errors import RigSlateError

    resolved_graph = resolve_graph_model_choices_in_place(graph, object_info)
    client_id = f"rigslate-v03-{stage_label}-{uuid.uuid4().hex[:8]}"
    started = time.monotonic()
    prompt_id = await adapter.submit(resolved_graph, client_id=client_id)
    _log(stage_label, f"Submitted prompt_id={prompt_id}")

    disconnected = False

    async def _consume_ws() -> OutputRef | None:
        nonlocal disconnected
        last_step = -1
        async for event in adapter.stream_events(prompt_id):
            elapsed = round(time.monotonic() - started, 2)
            if event.kind == "stage":
                _log(stage_label, f"Stage: {event.stage} ({elapsed:.1f}s)")
            elif event.kind == "progress":
                if event.step != last_step:
                    last_step = event.step
                    _log(
                        stage_label,
                        f"Step {event.step}/{event.total_steps} ({elapsed:.1f}s)",
                    )
            elif event.kind == "completed":
                _log(stage_label, f"Completed in {elapsed:.1f}s")
                return event.output_ref
            elif event.kind == "error":
                if event.error_code == "ENGINE_DISCONNECTED":
                    disconnected = True
                    _log(
                        stage_label,
                        f"WebSocket closed at {elapsed:.1f}s; polling /history...",
                    )
                    return None
                if event.error_code == "CUDA_OOM" or is_cuda_oom_message(
                    str(event.error_code or ""),
                    str(event.error_message or ""),
                ):
                    raise CudaOomExecutionError(
                        f"ComfyUI CUDA OOM ({event.error_code}): {event.error_message}"
                    )
                raise RuntimeError(
                    f"ComfyUI execution error ({event.error_code}): {event.error_message}"
                )
        return None

    ws_task: asyncio.Task[OutputRef | None] = asyncio.create_task(
        _consume_ws(),
        name=f"v03-ws-{stage_label}",
    )
    poll_task: asyncio.Task[OutputRef] = asyncio.create_task(
        _poll_history_until_done(
            adapter.base_url,
            prompt_id,
            expected_kind=expected_kind,
            initial_delay_sec=3.0,
            poll_interval_sec=4.0,
            fail_if_not_queued=False,
        ),
        name=f"v03-poll-{stage_label}",
    )

    output_ref: OutputRef | None = None
    try:
        async with asyncio.timeout(timeout_sec):
            done, _ = await asyncio.wait(
                {ws_task, poll_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if ws_task in done:
                ws_ref = ws_task.result()
                if ws_ref is not None:
                    hist_entry = await _fetch_history_entry(adapter.base_url, prompt_id)
                    hist_ref = (
                        _extract_output_ref_from_history_entry(
                            hist_entry,
                            expected_kind=expected_kind,
                        )
                        if hist_entry is not None
                        else None
                    )
                    output_ref = hist_ref or ws_ref
                elif disconnected:
                    poll_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await poll_task
                    output_ref = await _poll_history_until_done(
                        adapter.base_url,
                        prompt_id,
                        expected_kind=expected_kind,
                        initial_delay_sec=0.0,
                        poll_interval_sec=2.0,
                        fail_if_not_queued=True,
                    )
                else:
                    hist_entry = await _fetch_history_entry(adapter.base_url, prompt_id)
                    if hist_entry is not None:
                        output_ref = _extract_output_ref_from_history_entry(
                            hist_entry,
                            expected_kind=expected_kind,
                        )
            else:
                output_ref = poll_task.result()
    except TimeoutError as exc:
        with contextlib.suppress(RigSlateError, httpx.HTTPError, OSError):
            await adapter.interrupt()
        raise TimeoutError(
            f"ComfyUI {stage_label} prompt '{prompt_id}' exceeded timeout of {timeout_sec:.0f}s."
        ) from exc
    finally:
        for task in (ws_task, poll_task):
            if not task.done():
                task.cancel()
                with contextlib.suppress(
                    asyncio.CancelledError,
                    RigSlateError,
                    httpx.HTTPError,
                    OSError,
                    RuntimeError,
                ):
                    await task

    if output_ref is None:
        raise RuntimeError(
            f"ComfyUI {stage_label} prompt '{prompt_id}' finished without {expected_kind} output."
        )

    await adapter.fetch_output(output_ref, dest_path)
    elapsed_sec = round(time.monotonic() - started, 2)
    _log(stage_label, f"Fetched '{output_ref.filename}' -> {dest_path} ({elapsed_sec:.1f}s)")
    return dest_path, elapsed_sec


def _validate_image_non_black_sync(image_path: Path, *, slug: str) -> dict[str, Any]:
    from PIL import Image, ImageStat, UnidentifiedImageError

    if not image_path.is_file():
        raise FileNotFoundError(f"Start-frame image missing: {image_path}")
    try:
        with Image.open(image_path) as img:
            img.load()
            width, height = img.size
            gray = img.convert("RGB").convert("L")
            stat = ImageStat.Stat(gray)
            mean_luma = round(float(stat.mean[0]), 3)
            std_luma = round(float(stat.stddev[0]), 3)
    except (OSError, UnidentifiedImageError) as exc:
        raise RuntimeError(f"[{slug}] Image unreadable: {exc}") from exc

    if width < 64 or height < 64:
        raise AssertionError(f"[{slug}] Image dimensions too small: {width}x{height}")
    if mean_luma < MIN_IMAGE_LUMA:
        raise AssertionError(
            f"[{slug}] Image '{image_path.name}' appears black (mean_luma={mean_luma})."
        )
    return {
        "width": int(width),
        "height": int(height),
        "mean_luma": mean_luma,
        "std_luma": std_luma,
    }


async def _extract_frame_at_sec(mp4_path: Path, dest_jpg: Path, timestamp_sec: float) -> Path:
    from rigslate_server.media.ffmpeg import find_ffmpeg

    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary was not found on PATH.")

    await asyncio.to_thread(dest_jpg.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_jpg.with_name(f"{dest_jpg.stem}.tmp.jpg")
    seek_attempts = [max(0.0, timestamp_sec), max(0.0, timestamp_sec - 0.2), 0.0]
    last_stderr = ""

    for seek_ts in seek_attempts:
        await asyncio.to_thread(_unlink_quietly_sync, tmp_path)
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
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
        last_stderr = stderr_bytes.decode("utf-8", errors="replace").strip()

    await asyncio.to_thread(_unlink_quietly_sync, tmp_path)
    raise RuntimeError(
        f"FFmpeg failed to extract frame at {timestamp_sec:.2f}s from '{mp4_path.name}': "
        f"{last_stderr}"
    )


def _measure_three_frame_motion_sync(
    frame_15: Path,
    frame_50: Path,
    frame_85: Path,
) -> tuple[float, float, float, float]:
    """Return (diff_15_to_50, diff_50_to_85, diff_15_to_85, mean_diff) in RGB [0..255]."""
    from PIL import Image, ImageChops, ImageStat

    opened_images: list[Image.Image] = []
    try:
        for path in (frame_15, frame_50, frame_85):
            with Image.open(path) as img:
                img.load()
                opened_images.append(img.convert("RGB"))

        def _mean_abs_delta(img_a: Image.Image, img_b: Image.Image) -> float:
            if img_a.size != img_b.size:
                img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)
            diff = ImageChops.difference(img_a, img_b)
            stat = ImageStat.Stat(diff)
            return round(sum(float(ch) for ch in stat.mean) / float(len(stat.mean)), 3)

        d12 = _mean_abs_delta(opened_images[0], opened_images[1])
        d23 = _mean_abs_delta(opened_images[1], opened_images[2])
        d13 = _mean_abs_delta(opened_images[0], opened_images[2])
        mean_diff = round((d12 + d23 + d13) / 3.0, 3)
        return (d12, d23, d13, mean_diff)
    finally:
        for opened in opened_images:
            opened.close()


async def verify_showcase_video(
    spec: VideoTargetSpec,
    out_dir: Path,
) -> VideoVerificationResult:
    """Strictly verify size, H.264+AAC streams, geometry, FPS, loudness, A/V sync, and motion."""
    from rigslate_server.media.ffmpeg import (
        compute_sha256,
        detect_audio_volume,
        probe_av_sync,
        probe_media,
        verify_video_non_black,
    )
    from rigslate_server.media.subtitles import parse_srt

    mp4_path = out_dir / spec.mp4_filename
    if not await asyncio.to_thread(mp4_path.is_file):
        raise FileNotFoundError(f"[{spec.key}] Missing output MP4: {mp4_path}")

    size_bytes = await asyncio.to_thread(_file_size_sync, mp4_path)
    if size_bytes <= MIN_FILE_SIZE_BYTES:
        raise AssertionError(
            f"[{spec.key}] File too small: {size_bytes} bytes (must be > {MIN_FILE_SIZE_BYTES})."
        )

    probe, audio_vol, av_sync, non_black_info = await asyncio.gather(
        probe_media(mp4_path),
        detect_audio_volume(mp4_path),
        probe_av_sync(mp4_path),
        verify_video_non_black(mp4_path),
    )

    video_codec = str(probe.get("codec_name") or "").lower()
    width = int(probe.get("width") or 0)
    height = int(probe.get("height") or 0)
    duration_ms = int(probe.get("duration_ms") or 0)
    fps = float(probe.get("fps") or av_sync.get("video_fps") or 0.0)

    if video_codec != "h264":
        raise AssertionError(
            f"[{spec.key}] Expected H.264 video stream, got '{video_codec}' ({mp4_path.name})."
        )
    if width != spec.expected_width or height != spec.expected_height:
        raise AssertionError(
            f"[{spec.key}] Expected geometry {spec.expected_width}x{spec.expected_height}, "
            f"got {width}x{height}."
        )
    if abs(fps - float(spec.expected_fps)) > FPS_TOLERANCE:
        raise AssertionError(
            f"[{spec.key}] Expected {spec.expected_fps} fps (+/- {FPS_TOLERANCE}), got {fps:.3f}."
        )
    if duration_ms < 1500:
        raise AssertionError(f"[{spec.key}] Video duration too short: {duration_ms} ms.")

    has_audio = bool(audio_vol.get("has_audio"))
    audio_codec = str(audio_vol.get("codec_name") or "").lower()
    raw_mean_db = audio_vol.get("mean_volume_db")
    mean_volume_db = float(raw_mean_db) if isinstance(raw_mean_db, (int, float)) else -120.0
    raw_max_db = audio_vol.get("max_volume_db")
    max_volume_db = float(raw_max_db) if isinstance(raw_max_db, (int, float)) else None

    if not has_audio or audio_codec != "aac":
        raise AssertionError(
            f"[{spec.key}] Expected AAC audio stream, got has_audio={has_audio}, "
            f"codec='{audio_codec}'."
        )
    if mean_volume_db <= MIN_MEAN_VOLUME_DB:
        raise AssertionError(
            f"[{spec.key}] Audio is too quiet or silent: "
            f"mean_volume_db={mean_volume_db:.2f} <= {MIN_MEAN_VOLUME_DB}."
        )

    raw_sync_delta = av_sync.get("av_sync_delta_ms")
    av_sync_delta_ms = float(raw_sync_delta) if isinstance(raw_sync_delta, (int, float)) else 9999.0
    if av_sync_delta_ms > MAX_AV_SYNC_DELTA_MS:
        raise AssertionError(
            f"[{spec.key}] A/V sync drift exceeds threshold: "
            f"{av_sync_delta_ms:.2f} ms > {MAX_AV_SYNC_DELTA_MS} ms."
        )

    if not bool(non_black_info.get("non_black")):
        mean_luma_val = non_black_info.get("mean_luma")
        raise AssertionError(
            f"[{spec.key}] Video failed non-black check: mean_luma={mean_luma_val}"
        )

    duration_sec = duration_ms / 1000.0
    tmp_dir = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix=f"rigslate_verify_{spec.key}_"))
    try:
        frame_15 = tmp_dir / "f15.jpg"
        frame_50 = tmp_dir / "f50.jpg"
        frame_85 = tmp_dir / "f85.jpg"
        await _extract_frame_at_sec(mp4_path, frame_15, duration_sec * 0.15)
        await _extract_frame_at_sec(mp4_path, frame_50, duration_sec * 0.50)
        await _extract_frame_at_sec(mp4_path, frame_85, duration_sec * 0.85)
        d12, d23, d13, motion_mean = await asyncio.to_thread(
            _measure_three_frame_motion_sync,
            frame_15,
            frame_50,
            frame_85,
        )
    finally:
        await asyncio.to_thread(shutil.rmtree, tmp_dir, True)

    if motion_mean <= MIN_MOTION_PIXEL_DELTA:
        raise AssertionError(
            f"[{spec.key}] Insufficient visual motion across 15%/50%/85% frames: "
            f"mean_abs_delta={motion_mean:.3f} <= {MIN_MOTION_PIXEL_DELTA} "
            f"(pairs: {d12}, {d23}, {d13})."
        )

    srt_path_str: str | None = None
    srt_cue_count = 0
    if spec.srt_filename is not None:
        srt_path = out_dir / spec.srt_filename
        if not await asyncio.to_thread(srt_path.is_file):
            raise FileNotFoundError(f"[{spec.key}] Missing subtitle file: {srt_path}")
        srt_text = await asyncio.to_thread(srt_path.read_text, encoding="utf-8")
        parsed_cues = parse_srt(srt_text)
        if not parsed_cues:
            raise AssertionError(f"[{spec.key}] Subtitle file '{srt_path.name}' has zero cues.")
        srt_path_str = str(srt_path)
        srt_cue_count = len(parsed_cues)

    sha256 = await compute_sha256(mp4_path)
    result = VideoVerificationResult(
        key=spec.key,
        path=str(mp4_path),
        size_bytes=size_bytes,
        sha256=sha256,
        width=width,
        height=height,
        duration_ms=duration_ms,
        fps=round(fps, 3),
        video_codec=video_codec,
        audio_codec=audio_codec,
        audio_sample_rate=(
            int(audio_vol["sample_rate"]) if audio_vol.get("sample_rate") is not None else None
        ),
        audio_channels=(
            int(audio_vol["channels"]) if audio_vol.get("channels") is not None else None
        ),
        has_audio=has_audio,
        mean_volume_db=round(mean_volume_db, 2),
        max_volume_db=round(max_volume_db, 2) if max_volume_db is not None else None,
        video_duration_sec=(
            float(av_sync["video_duration_sec"])
            if av_sync.get("video_duration_sec") is not None
            else None
        ),
        audio_duration_sec=(
            float(av_sync["audio_duration_sec"])
            if av_sync.get("audio_duration_sec") is not None
            else None
        ),
        av_sync_delta_ms=round(av_sync_delta_ms, 2),
        non_black=True,
        mean_luma=round(float(non_black_info.get("mean_luma") or 0.0), 3),
        diff_15_to_50=d12,
        diff_50_to_85=d23,
        diff_15_to_85=d13,
        motion_diff_mean=motion_mean,
        srt_path=srt_path_str,
        srt_cue_count=srt_cue_count,
    )
    _log(
        "verify",
        f"{spec.key}: PASS | {width}x{height} @ {result.fps}fps | {size_bytes:,}B | "
        f"vol={result.mean_volume_db}dB | sync={result.av_sync_delta_ms}ms | "
        f"motion={result.motion_diff_mean} | sha={sha256[:12]}...",
    )
    return result


async def _run_rife_24fps_stage(
    *,
    compiler: WorkflowCompiler,
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    input_mp4: Path,
    audio_source: Path | None,
    dest_mp4: Path,
    stage_prefix: str,
    width: int,
    height: int,
    comfyui_input_dir: Path | None,
    staging_dir: Path,
    timeout_sec: float,
    vram_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run Practical-RIFE v4.26 2x interpolation, snap to 24 fps, and re-mux audio if provided."""
    from rigslate_server.media.ffmpeg import (
        mux_video_and_audio_atomic,
        probe_av_sync,
        probe_media,
        resample_video_fps_atomic,
    )

    in_probe, in_sync = await asyncio.gather(probe_media(input_mp4), probe_av_sync(input_mp4))
    raw_fps = in_probe.get("fps") or in_sync.get("video_fps") or 16.0
    source_fps = (
        float(raw_fps)
        if isinstance(raw_fps, (int, float)) and float(raw_fps) > 0
        else 16.0
    )

    staged_video = await stage_input_file(
        adapter=adapter,
        src_path=input_mp4,
        target_name=f"{stage_prefix}_rife_in.mp4",
        comfyui_input_dir=comfyui_input_dir,
        staging_dir=staging_dir,
    )
    compiled_rife = compiler.compile_rife_interpolation(
        video_filename=staged_video,
        source_fps=source_fps,
        target_fps=24,
        filename_prefix=f"rigslate_{stage_prefix}_rife",
        width=width,
        height=height,
    )
    rife_raw_mp4 = staging_dir / f"{stage_prefix}_rife_raw.mp4"
    _, rife_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=compiled_rife.graph,
        stage_label=f"{stage_prefix}_rife",
        expected_kind="video",
        dest_path=rife_raw_mp4,
        timeout_sec=timeout_sec,
    )
    await flush_vram_and_record(adapter, label=f"{stage_prefix}_after_rife", vram_log=vram_log)

    rife_24_mp4 = staging_dir / f"{stage_prefix}_rife_24fps.mp4"
    await resample_video_fps_atomic(rife_raw_mp4, rife_24_mp4, 24)
    if audio_source is not None:
        await mux_video_and_audio_atomic(rife_24_mp4, audio_source, dest_mp4)
    else:
        await asyncio.to_thread(_copy_file_atomic_sync, rife_24_mp4, dest_mp4)

    return {
        "rife_sec": rife_sec,
        "source_fps": round(source_fps, 3),
        "multiplier": int(compiled_rife.resolved_params["multiplier"]),
        "workflow_hash": compiled_rife.workflow_hash,
    }


async def run_video_1_live_action_1080p(
    *,
    config: ShowcaseConfig,
    compiler: WorkflowCompiler,
    presets: dict[str, dict[str, Any]],
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    active_tier: HardwareTierId,
    vram_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Video 1: 01_live_action_1080p_minifilm.mp4 (+ .srt)."""
    from rigslate_server.audio.kokoro_tts import synthesize_voiceover
    from rigslate_server.compiler.workflow_compiler import (
        DEFAULT_AUDIO_CFG,
        DEFAULT_AUDIO_NEGATIVE_PROMPT,
        DEFAULT_AUDIO_STEPS,
        MMAUDIO_SYNC_FPS,
    )
    from rigslate_server.media.ffmpeg import (
        TimelineClipSpec,
        export_rough_cut_reel,
        mux_video_and_audio_atomic,
        prepare_video_for_mmaudio_sync,
        probe_av_sync,
        probe_media,
    )
    from rigslate_server.media.subtitles import format_srt

    t_start = time.monotonic()
    stage_dir = config.work_dir / VIDEO_1_KEY
    await asyncio.to_thread(stage_dir.mkdir, parents=True, exist_ok=True)

    # 1. Start frame via RealVisXL V5.0 (live_action_realism, 16:9).
    start_compiled = compiler.compile_start_frame(
        prompt=(
            "atmospheric sunlit Atlantic stone lighthouse perched on dramatic coastal cliffs "
            "with gentle sea mist and crashing ocean waves, 35mm cinema lens, natural morning "
            "daylight, crisp weathered masonry and ocean spray, documentary cinema still"
        ),
        negative_prompt=(
            "neon, cyberpunk, oversaturated, cgi, cartoon, anime, plastic, blurry, watermark"
        ),
        aspect_ratio="16:9",
        tier=active_tier,
        seed=3030101,
        model_preference="realvisxl_v5",
        visual_style="live_action_realism",
        subtle_film_grain=True,
    )
    start_png = stage_dir / "v1_start_frame.png"
    _, start_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=start_compiled.graph,
        stage_label="v1_realvisxl_start",
        expected_kind="image",
        dest_path=start_png,
        timeout_sec=config.timeout_sec,
    )
    await asyncio.to_thread(_validate_image_non_black_sync, start_png, slug="v1_start_frame")
    await flush_vram_and_record(adapter, label="v1_after_startframe", vram_log=vram_log)

    # 2. Wan 2.2 Dual-Expert MoE 720p (dolly_push_in, 8 steps LightX2V, 65 frames).
    staged_start = await stage_input_file(
        adapter=adapter,
        src_path=start_png,
        target_name="v03_v1_start.png",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    wan_compiled = compiler.compile_i2v(
        shot={
            "id": "v03_v1_lighthouse",
            "preset_id": "dolly_push_in",
            "prompt": (
                "smooth forward dolly push-in toward the sunlit Atlantic stone lighthouse on "
                "dramatic coastal cliffs as whitecap ocean waves crash below and sea mist "
                "drifts gently past the rocks in crisp natural daylight"
            ),
            "negative_prompt": "neon, oversaturated, jittery, flickering, blurry, cartoon",
            "params": {
                "engine_backend": "wan22_i2v",
                "aspect_ratio": "16:9",
                "fps": 16,
                "frame_count": 65,
                "quality_mode": "fast_draft",
                "lens_mm": 35,
                "speed_curve": "ease_in_out",
                "visual_style": "live_action_realism",
                "subtle_film_grain": True,
                "audio_mode": "mmaudio",
                "enable_audio": True,
            },
        },
        preset=presets["dolly_push_in"],
        tier=active_tier,
        seed=3030102,
        start_frame_name=staged_start,
        inject_inline_rife=False,
    )
    wan_raw_mp4 = stage_dir / "v1_wan_raw.mp4"
    _, wan_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=wan_compiled.graph,
        stage_label="v1_wan22_i2v",
        expected_kind="video",
        dest_path=wan_raw_mp4,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v1_after_wan22", vram_log=vram_log)

    # 3. MMAudio 44k v2 SFX synced at 24 fps.
    sync24_mp4 = stage_dir / "v1_mmaudio_sync24.mp4"
    sync_info = await prepare_video_for_mmaudio_sync(
        wan_raw_mp4,
        sync24_mp4,
        target_fps=MMAUDIO_SYNC_FPS,
    )
    sync_dur = float(sync_info.get("duration_sec") or 4.0625)
    staged_sync24 = await stage_input_file(
        adapter=adapter,
        src_path=sync24_mp4,
        target_name="v03_v1_sync24.mp4",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    mmaudio_compiled = compiler.compile_mmaudio_v2a(
        video_filename=staged_sync24,
        duration_sec=sync_dur,
        prompt=(
            "crashing Atlantic ocean surf against rocky cliffs, gentle coastal sea wind, "
            "distant seagulls calling over the water"
        ),
        negative_prompt=DEFAULT_AUDIO_NEGATIVE_PROMPT,
        seed=3030103,
        steps=DEFAULT_AUDIO_STEPS,
        cfg=DEFAULT_AUDIO_CFG,
        tier=active_tier,
        input_fps=MMAUDIO_SYNC_FPS,
    )
    sfx_flac = stage_dir / "v1_mmaudio_sfx.flac"
    _, mmaudio_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=mmaudio_compiled.graph,
        stage_label="v1_mmaudio_sfx",
        expected_kind="audio",
        dest_path=sfx_flac,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v1_after_mmaudio", vram_log=vram_log)

    wan_sfx_mp4 = stage_dir / "v1_wan_with_sfx.mp4"
    await mux_video_and_audio_atomic(wan_raw_mp4, sfx_flac, wan_sfx_mp4)

    # 4. SeedVR2 3B FP8 1080p temporal upscale (CIELAB color lock) + re-mux SFX.
    pre_up_probe, pre_up_sync = await asyncio.gather(
        probe_media(wan_sfx_mp4),
        probe_av_sync(wan_sfx_mp4),
    )
    raw_up_fps = pre_up_probe.get("fps") or pre_up_sync.get("video_fps") or 16.0
    seedvr2_fps = max(8, min(60, round(float(raw_up_fps))))
    staged_up_in = await stage_input_file(
        adapter=adapter,
        src_path=wan_sfx_mp4,
        target_name="v03_v1_seedvr2_in.mp4",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    seedvr2_compiled = compiler.compile_seedvr2_upscale(
        video_filename=staged_up_in,
        output_resolution="1080p",
        tier_id=active_tier,
        aspect_ratio="16:9",
        fps=seedvr2_fps,
        seed=3030104,
        upscale_engine="seedvr2_3b",
        filename_prefix="rigslate_v03_v1_seedvr2",
    )
    seedvr2_raw_mp4 = stage_dir / "v1_seedvr2_1080p_raw.mp4"
    _, seedvr2_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=seedvr2_compiled.graph,
        stage_label="v1_seedvr2_1080p",
        expected_kind="video",
        dest_path=seedvr2_raw_mp4,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v1_after_seedvr2", vram_log=vram_log)

    seedvr2_sfx_mp4 = stage_dir / "v1_seedvr2_1080p_sfx.mp4"
    await mux_video_and_audio_atomic(seedvr2_raw_mp4, sfx_flac, seedvr2_sfx_mp4)

    # 5. Practical-RIFE v4.26 2x -> exact 24 fps -> re-mux SFX.
    rife_clip_mp4 = stage_dir / "v1_1080p_24fps_sfx.mp4"
    rife_info = await _run_rife_24fps_stage(
        compiler=compiler,
        adapter=adapter,
        object_info=object_info,
        input_mp4=seedvr2_sfx_mp4,
        audio_source=sfx_flac,
        dest_mp4=rife_clip_mp4,
        stage_prefix="v1",
        width=1920,
        height=1080,
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
        timeout_sec=config.timeout_sec,
        vram_log=vram_log,
    )

    # 6. Kokoro-82M ONNX CPU voiceover (bm_george) -> WAV + SRT.
    vo_wav = stage_dir / "v1_voiceover_bm_george.wav"
    vo_script = (
        "At dawn, the Atlantic mist lifts above the coastal cliffs. "
        "Every frame, camera move, and soundtrack runs locally."
    )
    vo_t0 = time.monotonic()
    vo_result = await asyncio.to_thread(
        synthesize_voiceover,
        vo_script,
        voice_id="bm_george",
        models_dir=config.models_dir,
        output_wav=vo_wav,
        speed=1.0,
        mock_mode=False,
    )
    vo_sec = round(time.monotonic() - vo_t0, 2)
    subtitle_srt_text = format_srt(vo_result.segments)
    _log(
        "v1_kokoro_tts",
        f"Synthesized bm_george ({vo_result.duration_sec:.2f}s, "
        f"{len(vo_result.segments)} cues, {vo_sec:.2f}s wall)",
    )

    # 7. ACE-Step 1.5 Turbo AIO orchestral film score (12s, 80 bpm, D minor).
    music_compiled = compiler.compile_acestep_music_graph(
        prompt=(
            "warm cinematic orchestral film score, expressive solo piano and gentle cello "
            "strings, atmospheric coastal dawn mood, instrumental only, no vocals"
        ),
        duration_sec=12.0,
        bpm=80,
        keyscale="D minor",
        seed=3030105,
        steps=8,
        filename_prefix="rigslate_v03_v1_score",
    )
    music_flac = stage_dir / "v1_acestep_score.flac"
    _, music_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=music_compiled.graph,
        stage_label="v1_acestep_music",
        expected_kind="audio",
        dest_path=music_flac,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v1_after_acestep", vram_log=vram_log)

    # 8. Final cinema mastering via export_rough_cut_reel.
    spec = VIDEO_TARGETS[VIDEO_1_KEY]
    dest_mp4 = config.out_dir / spec.mp4_filename
    assert spec.srt_filename is not None
    dest_srt = config.out_dir / spec.srt_filename
    finish_t0 = time.monotonic()
    export_meta = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=rife_clip_mp4)],
        dest_mp4,
        target_width=1920,
        target_height=1080,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        normalize_loudness=True,
        voiceover_path=vo_wav,
        music_path=music_flac,
        music_gain_db=-12.0,
        sfx_gain_db=-6.0,
        ducking_db=-10.0,
        target_lufs=-16.0,
        subtitle_srt_text=subtitle_srt_text,
        srt_output_path=dest_srt,
        burn_subtitles=True,
        lut_preset="kodak_2383",
        opening_title="ATLANTIC DAWN",
        opening_subtitle="Shot Locally in RigSlate Studio",
        opening_title_sec=1.5,
        delivery_aspect="16:9",
    )
    finish_sec = round(time.monotonic() - finish_t0, 2)
    verified = await verify_showcase_video(spec, config.out_dir)

    return {
        "key": VIDEO_1_KEY,
        "status": "passed",
        "skipped_already_verified": False,
        "total_sec": round(time.monotonic() - t_start, 2),
        "stage_timings_sec": {
            "start_frame_realvisxl": start_sec,
            "wan22_i2v_moe": wan_sec,
            "mmaudio_sfx": mmaudio_sec,
            "seedvr2_3b_1080p": seedvr2_sec,
            "rife_24fps": rife_info["rife_sec"],
            "kokoro_tts_cpu": vo_sec,
            "acestep_15_score": music_sec,
            "cinema_finishing": finish_sec,
        },
        "voiceover": {
            "voice_id": vo_result.voice_id,
            "model_used": vo_result.model_used,
            "duration_sec": vo_result.duration_sec,
            "cue_count": len(vo_result.segments),
        },
        "export_meta": export_meta,
        "verification": asdict(verified),
    }


async def run_video_2_anime_2d(
    *,
    config: ShowcaseConfig,
    compiler: WorkflowCompiler,
    presets: dict[str, dict[str, Any]],
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    active_tier: HardwareTierId,
    vram_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Video 2: 02_anime_2d_cinema_24fps.mp4."""
    from rigslate_server.compiler.workflow_compiler import (
        DEFAULT_AUDIO_CFG,
        DEFAULT_AUDIO_NEGATIVE_PROMPT,
        DEFAULT_AUDIO_STEPS,
        MMAUDIO_SYNC_FPS,
    )
    from rigslate_server.media.ffmpeg import (
        TimelineClipSpec,
        export_rough_cut_reel,
        prepare_video_for_mmaudio_sync,
    )

    t_start = time.monotonic()
    stage_dir = config.work_dir / VIDEO_2_KEY
    await asyncio.to_thread(stage_dir.mkdir, parents=True, exist_ok=True)

    # 1. Start frame via FLUX.1-schnell (anime_2d).
    start_compiled = compiler.compile_start_frame(
        prompt=(
            "detailed hand-drawn 2D Japanese anime film scene of a vintage coastal commuter "
            "train gliding along a cliffside rail overlooking a shimmering turquoise ocean "
            "under puffy summer cumulus clouds, cel-shaded Makoto Shinkai and Studio Ghibli "
            "inspired color palette, crisp linework, luminous sunlight"
        ),
        negative_prompt="",
        aspect_ratio="16:9",
        tier=active_tier,
        seed=3030201,
        model_preference="flux1_schnell",
        visual_style="anime_2d",
        subtle_film_grain=False,
    )
    compiled_neg = str(start_compiled.resolved_params.get("compiled_negative_prompt") or "").lower()
    if "anime" in compiled_neg:
        raise AssertionError("anime_2d style must not inject 'anime' into negative prompts.")

    start_png = stage_dir / "v2_anime_start_frame.png"
    _, start_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=start_compiled.graph,
        stage_label="v2_flux_anime_start",
        expected_kind="image",
        dest_path=start_png,
        timeout_sec=config.timeout_sec,
    )
    await asyncio.to_thread(_validate_image_non_black_sync, start_png, slug="v2_anime_start")
    await flush_vram_and_record(adapter, label="v2_after_startframe", vram_log=vram_log)

    # 2. Wan 2.2 Dual-Expert MoE 720p (truck_right, anime_2d, 65 frames).
    staged_start = await stage_input_file(
        adapter=adapter,
        src_path=start_png,
        target_name="v03_v2_anime_start.png",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    wan_compiled = compiler.compile_i2v(
        shot={
            "id": "v03_v2_anime_train",
            "preset_id": "truck_right",
            "prompt": (
                "vintage coastal commuter train gliding smoothly along the cliffside steel "
                "tracks beside shimmering turquoise ocean waves under drifting cumulus clouds, "
                "crisp hand-drawn 2D Japanese cel animation"
            ),
            "negative_prompt": "",
            "params": {
                "engine_backend": "wan22_i2v",
                "aspect_ratio": "16:9",
                "fps": 16,
                "frame_count": 65,
                "quality_mode": "fast_draft",
                "lens_mm": 35,
                "speed_curve": "ease_in_out",
                "visual_style": "anime_2d",
                "subtle_film_grain": False,
                "audio_mode": "mmaudio",
                "enable_audio": True,
            },
        },
        preset=presets["truck_right"],
        tier=active_tier,
        seed=3030202,
        start_frame_name=staged_start,
        inject_inline_rife=False,
    )
    wan_raw_mp4 = stage_dir / "v2_wan_raw.mp4"
    _, wan_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=wan_compiled.graph,
        stage_label="v2_wan22_anime",
        expected_kind="video",
        dest_path=wan_raw_mp4,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v2_after_wan22", vram_log=vram_log)

    # 3. MMAudio SFX (rhythmic railway clatter on coastal tracks and soft sea breeze).
    sync24_mp4 = stage_dir / "v2_mmaudio_sync24.mp4"
    sync_info = await prepare_video_for_mmaudio_sync(
        wan_raw_mp4,
        sync24_mp4,
        target_fps=MMAUDIO_SYNC_FPS,
    )
    sync_dur = float(sync_info.get("duration_sec") or 4.0625)
    staged_sync24 = await stage_input_file(
        adapter=adapter,
        src_path=sync24_mp4,
        target_name="v03_v2_sync24.mp4",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    mmaudio_compiled = compiler.compile_mmaudio_v2a(
        video_filename=staged_sync24,
        duration_sec=sync_dur,
        prompt=(
            "rhythmic commuter train wheels clattering along coastal steel railway tracks, "
            "soft summer sea breeze and calm distant ocean waves"
        ),
        negative_prompt=DEFAULT_AUDIO_NEGATIVE_PROMPT,
        seed=3030203,
        steps=DEFAULT_AUDIO_STEPS,
        cfg=DEFAULT_AUDIO_CFG,
        tier=active_tier,
        input_fps=MMAUDIO_SYNC_FPS,
    )
    sfx_flac = stage_dir / "v2_mmaudio_sfx.flac"
    _, mmaudio_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=mmaudio_compiled.graph,
        stage_label="v2_mmaudio_sfx",
        expected_kind="audio",
        dest_path=sfx_flac,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v2_after_mmaudio", vram_log=vram_log)

    # 4. Practical-RIFE v4.26 24 fps + re-mux SFX audio.
    rife_clip_mp4 = stage_dir / "v2_anime_24fps_sfx.mp4"
    rife_info = await _run_rife_24fps_stage(
        compiler=compiler,
        adapter=adapter,
        object_info=object_info,
        input_mp4=wan_raw_mp4,
        audio_source=sfx_flac,
        dest_mp4=rife_clip_mp4,
        stage_prefix="v2",
        width=1280,
        height=720,
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
        timeout_sec=config.timeout_sec,
        vram_log=vram_log,
    )

    # 5. Finish via export_rough_cut_reel with anime_vivid LUT at 1280x720 24 fps.
    spec = VIDEO_TARGETS[VIDEO_2_KEY]
    dest_mp4 = config.out_dir / spec.mp4_filename
    finish_t0 = time.monotonic()
    export_meta = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=rife_clip_mp4)],
        dest_mp4,
        target_width=1280,
        target_height=720,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        normalize_loudness=True,
        lut_preset="anime_vivid",
    )
    finish_sec = round(time.monotonic() - finish_t0, 2)
    verified = await verify_showcase_video(spec, config.out_dir)

    return {
        "key": VIDEO_2_KEY,
        "status": "passed",
        "skipped_already_verified": False,
        "total_sec": round(time.monotonic() - t_start, 2),
        "stage_timings_sec": {
            "start_frame_flux": start_sec,
            "wan22_i2v_moe": wan_sec,
            "mmaudio_sfx": mmaudio_sec,
            "rife_24fps": rife_info["rife_sec"],
            "cinema_finishing": finish_sec,
        },
        "export_meta": export_meta,
        "verification": asdict(verified),
    }


async def run_video_3_cgi_3d(
    *,
    config: ShowcaseConfig,
    compiler: WorkflowCompiler,
    presets: dict[str, dict[str, Any]],
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    active_tier: HardwareTierId,
    vram_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Video 3: 03_cgi_3d_stylized_clip.mp4."""
    from rigslate_server.compiler.workflow_compiler import (
        DEFAULT_AUDIO_CFG,
        DEFAULT_AUDIO_NEGATIVE_PROMPT,
        DEFAULT_AUDIO_STEPS,
        MMAUDIO_SYNC_FPS,
    )
    from rigslate_server.media.ffmpeg import (
        TimelineClipSpec,
        export_rough_cut_reel,
        prepare_video_for_mmaudio_sync,
    )

    t_start = time.monotonic()
    stage_dir = config.work_dir / VIDEO_3_KEY
    await asyncio.to_thread(stage_dir.mkdir, parents=True, exist_ok=True)

    # 1. Start frame via FLUX.1-schnell (cgi_3d).
    start_compiled = compiler.compile_start_frame(
        prompt=(
            "stylized 3D animated feature film still of a small expressive vintage brass robot "
            "kneeling on a warm oak workbench gazing curiously at a glowing lantern firefly "
            "inside a cozy sunlit workshop, physically based Pixar-style 3D CGI rendering, "
            "warm floating dust motes, shallow depth of field"
        ),
        negative_prompt="",
        aspect_ratio="16:9",
        tier=active_tier,
        seed=3030301,
        model_preference="flux1_schnell",
        visual_style="cgi_3d",
        subtle_film_grain=False,
    )
    start_png = stage_dir / "v3_cgi3d_start_frame.png"
    _, start_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=start_compiled.graph,
        stage_label="v3_flux_cgi3d_start",
        expected_kind="image",
        dest_path=start_png,
        timeout_sec=config.timeout_sec,
    )
    await asyncio.to_thread(_validate_image_non_black_sync, start_png, slug="v3_cgi3d_start")
    await flush_vram_and_record(adapter, label="v3_after_startframe", vram_log=vram_log)

    # 2. Wan 2.2 Dual-Expert MoE 720p (dolly_push_in, cgi_3d, 65 frames).
    staged_start = await stage_input_file(
        adapter=adapter,
        src_path=start_png,
        target_name="v03_v3_cgi3d_start.png",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    wan_compiled = compiler.compile_i2v(
        shot={
            "id": "v03_v3_cgi_robot",
            "preset_id": "dolly_push_in",
            "prompt": (
                "small expressive vintage brass robot gently tilting its head on the warm oak "
                "workbench while the glowing golden lantern firefly hovers softly through "
                "sunlit dust motes in the cozy wooden workshop, Pixar-style 3D CGI animation"
            ),
            "negative_prompt": "",
            "params": {
                "engine_backend": "wan22_i2v",
                "aspect_ratio": "16:9",
                "fps": 16,
                "frame_count": 65,
                "quality_mode": "fast_draft",
                "lens_mm": 35,
                "speed_curve": "ease_in_out",
                "visual_style": "cgi_3d",
                "subtle_film_grain": False,
                "audio_mode": "mmaudio",
                "enable_audio": True,
            },
        },
        preset=presets["dolly_push_in"],
        tier=active_tier,
        seed=3030302,
        start_frame_name=staged_start,
        inject_inline_rife=False,
    )
    wan_raw_mp4 = stage_dir / "v3_wan_raw.mp4"
    _, wan_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=wan_compiled.graph,
        stage_label="v3_wan22_cgi3d",
        expected_kind="video",
        dest_path=wan_raw_mp4,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v3_after_wan22", vram_log=vram_log)

    # 3. MMAudio SFX (delicate clockwork ticking, warm glass chime, cozy workshop room tone).
    sync24_mp4 = stage_dir / "v3_mmaudio_sync24.mp4"
    sync_info = await prepare_video_for_mmaudio_sync(
        wan_raw_mp4,
        sync24_mp4,
        target_fps=MMAUDIO_SYNC_FPS,
    )
    sync_dur = float(sync_info.get("duration_sec") or 4.0625)
    staged_sync24 = await stage_input_file(
        adapter=adapter,
        src_path=sync24_mp4,
        target_name="v03_v3_sync24.mp4",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    mmaudio_compiled = compiler.compile_mmaudio_v2a(
        video_filename=staged_sync24,
        duration_sec=sync_dur,
        prompt=(
            "soft delicate brass clockwork ticking, gentle warm glass lantern chime, "
            "quiet cozy wooden workshop room tone"
        ),
        negative_prompt=DEFAULT_AUDIO_NEGATIVE_PROMPT,
        seed=3030303,
        steps=DEFAULT_AUDIO_STEPS,
        cfg=DEFAULT_AUDIO_CFG,
        tier=active_tier,
        input_fps=MMAUDIO_SYNC_FPS,
    )
    sfx_flac = stage_dir / "v3_mmaudio_sfx.flac"
    _, mmaudio_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=mmaudio_compiled.graph,
        stage_label="v3_mmaudio_sfx",
        expected_kind="audio",
        dest_path=sfx_flac,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v3_after_mmaudio", vram_log=vram_log)

    # 4. Practical-RIFE v4.26 24 fps + re-mux SFX audio.
    rife_clip_mp4 = stage_dir / "v3_cgi3d_24fps_sfx.mp4"
    rife_info = await _run_rife_24fps_stage(
        compiler=compiler,
        adapter=adapter,
        object_info=object_info,
        input_mp4=wan_raw_mp4,
        audio_source=sfx_flac,
        dest_mp4=rife_clip_mp4,
        stage_prefix="v3",
        width=1280,
        height=720,
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
        timeout_sec=config.timeout_sec,
        vram_log=vram_log,
    )

    # 5. Finish via export_rough_cut_reel with teal_orange LUT at 1280x720 24 fps.
    spec = VIDEO_TARGETS[VIDEO_3_KEY]
    dest_mp4 = config.out_dir / spec.mp4_filename
    finish_t0 = time.monotonic()
    export_meta = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=rife_clip_mp4)],
        dest_mp4,
        target_width=1280,
        target_height=720,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        normalize_loudness=True,
        lut_preset="teal_orange",
    )
    finish_sec = round(time.monotonic() - finish_t0, 2)
    verified = await verify_showcase_video(spec, config.out_dir)

    return {
        "key": VIDEO_3_KEY,
        "status": "passed",
        "skipped_already_verified": False,
        "total_sec": round(time.monotonic() - t_start, 2),
        "stage_timings_sec": {
            "start_frame_flux": start_sec,
            "wan22_i2v_moe": wan_sec,
            "mmaudio_sfx": mmaudio_sec,
            "rife_24fps": rife_info["rife_sec"],
            "cinema_finishing": finish_sec,
        },
        "export_meta": export_meta,
        "verification": asdict(verified),
    }


async def run_video_4_flf2v_commercial(
    *,
    config: ShowcaseConfig,
    compiler: WorkflowCompiler,
    presets: dict[str, dict[str, Any]],
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    active_tier: HardwareTierId,
    vram_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Video 4: 04_flf2v_commercial_transition.mp4."""
    from rigslate_server.audio.kokoro_tts import synthesize_voiceover
    from rigslate_server.media.ffmpeg import TimelineClipSpec, export_rough_cut_reel

    t_start = time.monotonic()
    stage_dir = config.work_dir / VIDEO_4_KEY
    await asyncio.to_thread(stage_dir.mkdir, parents=True, exist_ok=True)

    # 1. Two matched-composition start/end stills via RealVisXL V5.0 (same seed for lock).
    matched_seed = 3030401
    frame_a_compiled = compiler.compile_start_frame(
        prompt=(
            "luxury matte-black mechanical chronograph wristwatch centered at three-quarter "
            "angle resting on dark wet slate stone under cool diffused studio dawn light, "
            "crisp macro commercial product photography, 35mm cinema lens"
        ),
        negative_prompt="blurry, distorted dial, cartoon, cgi, watermark, text, logo",
        aspect_ratio="16:9",
        tier=active_tier,
        seed=matched_seed,
        model_preference="realvisxl_v5",
        visual_style="live_action_realism",
        subtle_film_grain=True,
    )
    frame_a_png = stage_dir / "v4_watch_frame_a.png"
    _, frame_a_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=frame_a_compiled.graph,
        stage_label="v4_realvisxl_frame_a",
        expected_kind="image",
        dest_path=frame_a_png,
        timeout_sec=config.timeout_sec,
    )
    await asyncio.to_thread(_validate_image_non_black_sync, frame_a_png, slug="v4_frame_a")

    frame_b_compiled = compiler.compile_start_frame(
        prompt=(
            "the same luxury matte-black mechanical chronograph wristwatch centered at "
            "three-quarter angle resting on dark wet slate stone illuminated by warm golden "
            "amber studio rim lighting, glowing metallic edge highlights, crisp macro "
            "commercial product photography, 35mm cinema lens"
        ),
        negative_prompt="blurry, distorted dial, cartoon, cgi, watermark, text, logo",
        aspect_ratio="16:9",
        tier=active_tier,
        seed=matched_seed,
        model_preference="realvisxl_v5",
        visual_style="live_action_realism",
        subtle_film_grain=True,
    )
    frame_b_png = stage_dir / "v4_watch_frame_b.png"
    _, frame_b_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=frame_b_compiled.graph,
        stage_label="v4_realvisxl_frame_b",
        expected_kind="image",
        dest_path=frame_b_png,
        timeout_sec=config.timeout_sec,
    )
    await asyncio.to_thread(_validate_image_non_black_sync, frame_b_png, slug="v4_frame_b")
    await flush_vram_and_record(adapter, label="v4_after_start_end_frames", vram_log=vram_log)

    # 2. Wan 2.2 Dual-Expert MoE FLF2V (WanFirstLastFrameToVideo, 8 steps split 4/4, 65 frames).
    staged_a = await stage_input_file(
        adapter=adapter,
        src_path=frame_a_png,
        target_name="v03_v4_frame_a.png",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    staged_b = await stage_input_file(
        adapter=adapter,
        src_path=frame_b_png,
        target_name="v03_v4_frame_b.png",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    flf2v_compiled = compiler.compile_i2v(
        shot={
            "id": "v03_v4_flf2v_watch",
            "preset_id": "dolly_push_in",
            "prompt": (
                "smooth commercial macro lighting sweep transitioning the matte-black "
                "mechanical chronograph wristwatch on wet dark slate from cool dawn studio "
                "light to warm golden amber rim lighting with subtle reflections gliding "
                "across sapphire glass"
            ),
            "negative_prompt": "morphing, warped watch dial, flickering, abrupt jump, blurry",
            "params": {
                "engine_backend": "wan22_i2v",
                "aspect_ratio": "16:9",
                "fps": 16,
                "frame_count": 65,
                "quality_mode": "fast_draft",
                "lens_mm": 35,
                "speed_curve": "ease_in_out",
                "visual_style": "live_action_realism",
                "subtle_film_grain": True,
                "audio_mode": "off",
                "enable_audio": False,
            },
        },
        preset=presets["dolly_push_in"],
        tier=active_tier,
        seed=3030402,
        start_frame_name=staged_a,
        end_frame_name=staged_b,
        inject_inline_rife=False,
    )
    flf2v_raw_mp4 = stage_dir / "v4_flf2v_raw.mp4"
    _, flf2v_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=flf2v_compiled.graph,
        stage_label="v4_wan22_flf2v",
        expected_kind="video",
        dest_path=flf2v_raw_mp4,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v4_after_flf2v", vram_log=vram_log)

    # 3. Practical-RIFE v4.26 24 fps.
    rife_clip_mp4 = stage_dir / "v4_flf2v_24fps.mp4"
    rife_info = await _run_rife_24fps_stage(
        compiler=compiler,
        adapter=adapter,
        object_info=object_info,
        input_mp4=flf2v_raw_mp4,
        audio_source=None,
        dest_mp4=rife_clip_mp4,
        stage_prefix="v4",
        width=1280,
        height=720,
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
        timeout_sec=config.timeout_sec,
        vram_log=vram_log,
    )

    # 4. Kokoro-82M ONNX CPU commercial voiceover (am_adam).
    vo_wav = stage_dir / "v4_voiceover_am_adam.wav"
    vo_script = (
        "Precision forged in silence. From first light to golden hour, every second counts."
    )
    vo_t0 = time.monotonic()
    vo_result = await asyncio.to_thread(
        synthesize_voiceover,
        vo_script,
        voice_id="am_adam",
        models_dir=config.models_dir,
        output_wav=vo_wav,
        speed=1.0,
        mock_mode=False,
    )
    vo_sec = round(time.monotonic() - vo_t0, 2)
    _log(
        "v4_kokoro_tts",
        f"Synthesized am_adam ({vo_result.duration_sec:.2f}s, {vo_sec:.2f}s wall)",
    )

    # 5. ACE-Step 1.5 warm luxury minimal piano score (10s).
    music_compiled = compiler.compile_acestep_music_graph(
        prompt=(
            "warm luxury minimal grand piano commercial score, soft intimate felted piano "
            "chords with subtle warm strings pad, refined modern elegance, instrumental only, "
            "no vocals"
        ),
        duration_sec=10.0,
        bpm=76,
        keyscale="A minor",
        seed=3030405,
        steps=8,
        filename_prefix="rigslate_v03_v4_score",
    )
    music_flac = stage_dir / "v4_acestep_luxury_piano.flac"
    _, music_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=music_compiled.graph,
        stage_label="v4_acestep_music",
        expected_kind="audio",
        dest_path=music_flac,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v4_after_acestep", vram_log=vram_log)

    # 6. Finish via export_rough_cut_reel with VO + ducked score + end credits slate.
    spec = VIDEO_TARGETS[VIDEO_4_KEY]
    dest_mp4 = config.out_dir / spec.mp4_filename
    finish_t0 = time.monotonic()
    export_meta = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=rife_clip_mp4)],
        dest_mp4,
        target_width=1280,
        target_height=720,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=False,
        normalize_loudness=True,
        voiceover_path=vo_wav,
        music_path=music_flac,
        music_gain_db=-12.0,
        ducking_db=-10.0,
        target_lufs=-16.0,
        end_credits="RIGSLATE STUDIO / LOCAL CINEMA ENGINE",
        end_credits_sec=1.5,
    )
    finish_sec = round(time.monotonic() - finish_t0, 2)
    verified = await verify_showcase_video(spec, config.out_dir)

    return {
        "key": VIDEO_4_KEY,
        "status": "passed",
        "skipped_already_verified": False,
        "total_sec": round(time.monotonic() - t_start, 2),
        "stage_timings_sec": {
            "start_frame_a": frame_a_sec,
            "end_frame_b": frame_b_sec,
            "wan22_flf2v": flf2v_sec,
            "rife_24fps": rife_info["rife_sec"],
            "kokoro_tts_cpu": vo_sec,
            "acestep_15_score": music_sec,
            "cinema_finishing": finish_sec,
        },
        "flf2v_template": flf2v_compiled.template_name,
        "voiceover": {
            "voice_id": vo_result.voice_id,
            "model_used": vo_result.model_used,
            "duration_sec": vo_result.duration_sec,
        },
        "export_meta": export_meta,
        "verification": asdict(verified),
    }


async def run_video_5_vertical_s2v_short(
    *,
    config: ShowcaseConfig,
    compiler: WorkflowCompiler,
    presets: dict[str, dict[str, Any]],
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    active_tier: HardwareTierId,
    vram_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Video 5: 05_vertical_9x16_talking_short.mp4 (+ .srt)."""
    from rigslate_server.audio.kokoro_tts import synthesize_voiceover
    from rigslate_server.media.ffmpeg import (
        TimelineClipSpec,
        clamp_wan_frame_count,
        export_rough_cut_reel,
        mux_video_and_audio_atomic,
        probe_av_sync,
    )
    from rigslate_server.media.subtitles import format_srt

    t_start = time.monotonic()
    stage_dir = config.work_dir / VIDEO_5_KEY
    await asyncio.to_thread(stage_dir.mkdir, parents=True, exist_ok=True)

    # 1. Photorealistic portrait via RealVisXL V5.0 (1:1 centered framing for 768x768 S2V).
    portrait_compiled = compiler.compile_start_frame(
        prompt=(
            "warm medium close-up portrait of a confident female film director in a dark-room "
            "cinema studio with soft amber key light and bokeh cinema camera lenses behind her, "
            "centered framing with clean headroom, looking straight into the lens, natural skin "
            "texture, 50mm cinema lens, 35mm film photography"
        ),
        negative_prompt="blurry, distorted face, anime, cartoon, cgi, plastic skin, watermark",
        aspect_ratio="1:1",
        tier=active_tier,
        seed=3030501,
        model_preference="realvisxl_v5",
        visual_style="live_action_realism",
        subtle_film_grain=True,
    )
    portrait_png = stage_dir / "v5_director_portrait.png"
    _, portrait_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=portrait_compiled.graph,
        stage_label="v5_realvisxl_portrait",
        expected_kind="image",
        dest_path=portrait_png,
        timeout_sec=config.timeout_sec,
    )
    await asyncio.to_thread(_validate_image_non_black_sync, portrait_png, slug="v5_portrait")
    await flush_vram_and_record(adapter, label="v5_after_portrait", vram_log=vram_log)

    # 2. Kokoro-82M ONNX CPU dialogue (af_heart) -> WAV + SRT.
    dialogue_wav = stage_dir / "v5_dialogue_af_heart.wav"
    dialogue_script = (
        "Welcome to RigSlate Studio. Direct camera moves, voiceover, and sound locally "
        "with zero subscriptions."
    )
    vo_t0 = time.monotonic()
    vo_result = await asyncio.to_thread(
        synthesize_voiceover,
        dialogue_script,
        voice_id="af_heart",
        models_dir=config.models_dir,
        output_wav=dialogue_wav,
        speed=1.0,
        mock_mode=False,
    )
    vo_sec = round(time.monotonic() - vo_t0, 2)
    subtitle_srt_text = format_srt(vo_result.segments)
    _log(
        "v5_kokoro_tts",
        f"Synthesized af_heart ({vo_result.duration_sec:.2f}s, "
        f"{len(vo_result.segments)} cues, {vo_sec:.2f}s wall)",
    )

    # Match S2V frame count to dialogue duration (clamped 4n+1 in [77, 97] at 16 fps).
    raw_needed_frames = math.ceil(vo_result.duration_sec * 16.0) + 1
    rounded_up_4n1 = ((raw_needed_frames + 3) // 4) * 4 + 1
    s2v_frame_count = clamp_wan_frame_count(min(97, max(77, rounded_up_4n1)))

    # 3. Wan 2.2 S2V 14B FP8 + wav2vec2_large_english_fp16 (768x768, 20 steps uni_pc, cfg=5.5).
    staged_portrait = await stage_input_file(
        adapter=adapter,
        src_path=portrait_png,
        target_name="v03_v5_portrait.png",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    staged_dialogue = await stage_input_file(
        adapter=adapter,
        src_path=dialogue_wav,
        target_name="v03_v5_dialogue.wav",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=stage_dir,
    )
    s2v_compiled = compiler.compile_i2v(
        shot={
            "id": "v03_v5_s2v_talking",
            "preset_id": "locked_tripod",
            "prompt": (
                "confident female film director speaking naturally and warmly straight into the "
                "camera lens with accurate synchronized lip movement, natural eye blinks, subtle "
                "head motion, soft amber cinema studio lighting"
            ),
            "negative_prompt": (
                "blurry, warped face, melting mouth, extra teeth, frozen lips, flickering, "
                "distortion, anime, cartoon"
            ),
            "params": {
                "engine_backend": "wan22_s2v",
                "aspect_ratio": "1:1",
                "width": 768,
                "height": 768,
                "fps": 16,
                "frame_count": s2v_frame_count,
                "quality_mode": "standard",
                "lens_mm": 50,
                "visual_style": "live_action_realism",
                "subtle_film_grain": True,
            },
        },
        preset=presets["locked_tripod"],
        tier=active_tier,
        seed=3030502,
        start_frame_name=staged_portrait,
        dialogue_audio_name=staged_dialogue,
        inject_inline_rife=False,
    )
    s2v_raw_mp4 = stage_dir / "v5_s2v_raw.mp4"
    _, s2v_sec = await submit_and_fetch(
        adapter=adapter,
        object_info=object_info,
        graph=s2v_compiled.graph,
        stage_label="v5_wan22_s2v",
        expected_kind="video",
        dest_path=s2v_raw_mp4,
        timeout_sec=config.timeout_sec,
    )
    await flush_vram_and_record(adapter, label="v5_after_s2v", vram_log=vram_log)

    # Guarantee tight audio lock if ComfyUI output lacked muxed audio or exceeded sync tolerance.
    s2v_ready_mp4 = s2v_raw_mp4
    raw_sync = await probe_av_sync(s2v_raw_mp4)
    raw_delta = raw_sync.get("av_sync_delta_ms")
    if (
        not bool(raw_sync.get("has_audio"))
        or not isinstance(raw_delta, (int, float))
        or float(raw_delta) > 35.0
    ):
        s2v_synced_mp4 = stage_dir / "v5_s2v_synced.mp4"
        await mux_video_and_audio_atomic(s2v_raw_mp4, dialogue_wav, s2v_synced_mp4)
        s2v_ready_mp4 = s2v_synced_mp4

    # 4. Finish via export_rough_cut_reel (9:16 cover 720x1280, 24 fps, kodak_2383, burned subs).
    spec = VIDEO_TARGETS[VIDEO_5_KEY]
    dest_mp4 = config.out_dir / spec.mp4_filename
    assert spec.srt_filename is not None
    dest_srt = config.out_dir / spec.srt_filename
    finish_t0 = time.monotonic()
    export_meta = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=s2v_ready_mp4)],
        dest_mp4,
        target_width=720,
        target_height=1280,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        normalize_loudness=True,
        lut_preset="kodak_2383",
        subtitle_srt_text=subtitle_srt_text,
        srt_output_path=dest_srt,
        burn_subtitles=True,
        delivery_aspect="9:16",
        framing_mode="cover",
    )
    finish_sec = round(time.monotonic() - finish_t0, 2)
    verified = await verify_showcase_video(spec, config.out_dir)

    return {
        "key": VIDEO_5_KEY,
        "status": "passed",
        "skipped_already_verified": False,
        "total_sec": round(time.monotonic() - t_start, 2),
        "stage_timings_sec": {
            "portrait_realvisxl": portrait_sec,
            "kokoro_tts_cpu": vo_sec,
            "wan22_s2v": s2v_sec,
            "cinema_finishing": finish_sec,
        },
        "s2v_params": {
            "frame_count": s2v_frame_count,
            "width": s2v_compiled.resolved_params.get("width"),
            "height": s2v_compiled.resolved_params.get("height"),
            "steps": s2v_compiled.resolved_params.get("steps"),
            "cfg": s2v_compiled.resolved_params.get("cfg"),
        },
        "voiceover": {
            "voice_id": vo_result.voice_id,
            "model_used": vo_result.model_used,
            "duration_sec": vo_result.duration_sec,
            "cue_count": len(vo_result.segments),
        },
        "export_meta": export_meta,
        "verification": asdict(verified),
    }


def _parse_only_filter(raw_only: str) -> tuple[str, ...]:
    cleaned = raw_only.strip().lower()
    if not cleaned or cleaned == "all":
        return ALL_VIDEO_KEYS
    selected: list[str] = []
    for token in cleaned.split(","):
        tok = token.strip()
        if not tok:
            continue
        mapped = VIDEO_ALIAS_MAP.get(tok)
        if mapped is None:
            valid = ", ".join(sorted(VIDEO_ALIAS_MAP.keys()))
            raise ValueError(f"Unknown --only video selector '{tok}'. Valid values: all, {valid}")
        if mapped not in selected:
            selected.append(mapped)
    if not selected:
        return ALL_VIDEO_KEYS
    return tuple(selected)


def _persist_incremental_report_sync(report_path: Path, report: dict[str, Any]) -> None:
    report["updated_at_utc"] = _utc_now_iso()
    _write_json_atomic_sync(report_path, report)


async def run_showcase(config: ShowcaseConfig) -> int:
    """Execute the full resumable 5-video RigSlate v0.3.0 GPU showcase pipeline."""
    from rigslate_server.compiler.workflow_compiler import WorkflowCompiler
    from rigslate_server.engines.comfyui_adapter import ComfyUIAdapter
    from rigslate_server.media.ffmpeg import find_ffmpeg, find_ffprobe
    from rigslate_server.security import validate_engine_url

    await asyncio.to_thread(config.out_dir.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(config.work_dir.mkdir, parents=True, exist_ok=True)

    if find_ffmpeg() is None or find_ffprobe() is None:
        raise RuntimeError("Both ffmpeg and ffprobe must be installed on PATH.")

    gpu = await asyncio.to_thread(detect_cuda_gpu_sync)
    active_tier_str = config.tier_override or gpu.detected_tier
    if active_tier_str not in {"tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"}:
        raise ValueError(f"Unsupported hardware tier: {active_tier_str!r}")
    active_tier = cast("HardwareTierId", active_tier_str)
    _log(
        "gpu",
        f"Detected {gpu.name} ({gpu.sku}) | {gpu.vram_total_mb} MiB total, "
        f"{gpu.vram_free_mb} MiB free | active_tier={active_tier}",
    )

    # Check/download missing models before booting ComfyUI so /object_info sees every weight.
    registry = await asyncio.to_thread(load_models_registry_sync, config.repo_root)
    needed_model_ids = required_model_ids_for_showcase(active_tier, config.selected_videos)
    model_cache_report = await asyncio.to_thread(
        ensure_models_cached_sync,
        config.models_dir,
        needed_model_ids,
        registry,
    )

    # Bootstrap ComfyUI and launch detached if not already up.
    validated_url = validate_engine_url(config.comfyui_url, allow_lan=False)
    bootstrap_report = await asyncio.to_thread(
        bootstrap_and_ensure_comfyui_sync,
        config,
        active_tier=active_tier,
    )
    comfy_cuda_stats = await verify_comfyui_cuda_runtime(validated_url)
    _log(
        "comfyui",
        f"CUDA confirmed: {comfy_cuda_stats['device_name']} "
        f"({comfy_cuda_stats['vram_free_mb']}/{comfy_cuda_stats['vram_total_mb']} MiB free)",
    )

    adapter = ComfyUIAdapter(
        base_url=validated_url,
        allow_lan=False,
        timeout_sec=60.0,
        ws_inactivity_timeout_sec=config.timeout_sec,
    )
    object_info = await adapter.get_object_info(refresh=True)
    presets = await asyncio.to_thread(load_presets_registry_sync, config.repo_root)
    compiler = WorkflowCompiler(workflows_dir=config.repo_root / "engine" / "workflows")

    object_info_proof = validate_showcase_object_info(
        compiler=compiler,
        presets=presets,
        object_info=object_info,
        active_tier=active_tier,
        selected_videos=config.selected_videos,
    )
    _log(
        "preflight",
        f"PASS | Validated {len(object_info_proof['workflows'])} workflows against "
        f"{object_info_proof['object_info_node_count']} live ComfyUI nodes.",
    )

    report_path = config.out_dir / REPORT_FILENAME
    prior_report = await asyncio.to_thread(_read_json_dict_sync, report_path)
    existing_videos = prior_report.get("videos")
    videos_report: dict[str, Any] = (
        dict(existing_videos) if isinstance(existing_videos, dict) else {}
    )
    vram_log: list[dict[str, Any]] = []

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "release": "v0.3.0",
        "started_at_utc": _utc_now_iso(),
        "updated_at_utc": _utc_now_iso(),
        "status": "running",
        "passed": False,
        "out_dir": str(config.out_dir),
        "models_dir": str(config.models_dir),
        "selected_videos": list(config.selected_videos),
        "force": config.force,
        "gpu": asdict(gpu),
        "active_tier": active_tier,
        "comfyui_cuda": comfy_cuda_stats,
        "bootstrap": bootstrap_report,
        "model_cache": model_cache_report,
        "object_info_validation": object_info_proof,
        "videos": videos_report,
        "vram_flushes": vram_log,
        "errors": [],
    }
    await asyncio.to_thread(_persist_incremental_report_sync, report_path, report)

    video_runners = {
        VIDEO_1_KEY: run_video_1_live_action_1080p,
        VIDEO_2_KEY: run_video_2_anime_2d,
        VIDEO_3_KEY: run_video_3_cgi_3d,
        VIDEO_4_KEY: run_video_4_flf2v_commercial,
        VIDEO_5_KEY: run_video_5_vertical_s2v_short,
    }

    all_passed = True
    for video_key in config.selected_videos:
        spec = VIDEO_TARGETS[video_key]
        if not config.force:
            target_mp4 = config.out_dir / spec.mp4_filename
            if await asyncio.to_thread(target_mp4.is_file):
                try:
                    existing_verified = await verify_showcase_video(spec, config.out_dir)
                    _log(
                        "resume",
                        f"SKIP {spec.mp4_filename} (already exists and passes full verification).",
                    )
                    videos_report[video_key] = {
                        "key": video_key,
                        "status": "passed",
                        "skipped_already_verified": True,
                        "verification": asdict(existing_verified),
                    }
                    await asyncio.to_thread(_persist_incremental_report_sync, report_path, report)
                    continue
                except Exception as exc:
                    _log(
                        "resume",
                        f"Existing '{spec.mp4_filename}' failed verification ({exc}); "
                        "regenerating cleanly.",
                    )

        _log("showcase", f"=== Starting {video_key} ({spec.mp4_filename}) ===")
        try:
            runner_fn = video_runners[video_key]
            result = await runner_fn(
                config=config,
                compiler=compiler,
                presets=presets,
                adapter=adapter,
                object_info=object_info,
                active_tier=active_tier,
                vram_log=vram_log,
            )
            videos_report[video_key] = result
            _log(
                "showcase",
                f"=== COMPLETED {video_key} in {result['total_sec']:.1f}s ===",
            )
        except Exception as exc:
            all_passed = False
            err_msg = f"[{video_key}] {type(exc).__name__}: {exc}"
            _log("error", err_msg)
            report["errors"].append(err_msg)
            videos_report[video_key] = {
                "key": video_key,
                "status": "failed",
                "error": err_msg,
            }
            with contextlib.suppress(Exception):
                await flush_vram_and_record(
                    adapter,
                    label=f"{video_key}_error_cleanup",
                    vram_log=vram_log,
                )
        finally:
            await asyncio.to_thread(_persist_incremental_report_sync, report_path, report)

    report["completed_at_utc"] = _utc_now_iso()
    report["passed"] = all_passed and all(
        isinstance(videos_report.get(k), dict) and videos_report[k].get("status") == "passed"
        for k in config.selected_videos
    )
    report["status"] = "passed" if report["passed"] else "failed"
    await asyncio.to_thread(_persist_incremental_report_sync, report_path, report)

    _log(
        "summary",
        f"Showcase status={report['status'].upper()} | report={report_path}",
    )
    return EXIT_OK if report["passed"] else EXIT_FAILED


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproducible, resumable Colab Pro+ GPU 5-video E2E showcase runner "
            "for RigSlate v0.3.0."
        )
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(os.environ.get("RIGSLATE_MODELS_DIR") or str(DEFAULT_MODELS_DIR)),
        help="Root directory containing RigSlate cached model subdirectories.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for the 5 showcase MP4s, SRTs, and report JSON.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch directory for intermediate files (defaults to /content/rigslate_v03_work).",
    )
    parser.add_argument(
        "--comfyui-dir",
        type=Path,
        default=DEFAULT_COMFYUI_DIR,
        help="Path to the ComfyUI checkout directory (default: /content/ComfyUI).",
    )
    parser.add_argument(
        "--comfyui-url",
        type=str,
        default=DEFAULT_COMFYUI_URL,
        help="Loopback ComfyUI HTTP base URL (default: http://127.0.0.1:8188).",
    )
    parser.add_argument(
        "--comfyui-input-dir",
        type=Path,
        default=None,
        help="Optional ComfyUI input/ directory override (defaults to <comfyui-dir>/input).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated video filter: all or any of 1,2,3,4,5 or video keys.",
    )
    parser.add_argument(
        "--tier",
        type=str,
        choices=["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
        default=None,
        help="Optional RigSlate hardware tier override.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="Per-stage ComfyUI execution timeout in seconds (default: 1800).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration even when a video already exists and passes verification.",
    )
    parser.add_argument(
        "--skip-bootstrap",
        action="store_true",
        help="Skip git clone/checkout of ComfyUI and custom nodes if already prepared.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo_root = _resolve_repo_root()
    models_dir = args.models_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    comfyui_dir = args.comfyui_dir.expanduser()

    if args.work_dir is not None:
        work_dir = args.work_dir.expanduser()
    elif Path("/content").is_dir():
        work_dir = Path("/content/rigslate_v03_work")
    else:
        work_dir = out_dir / "_work"

    comfyui_input_dir: Path | None = (
        args.comfyui_input_dir.expanduser()
        if args.comfyui_input_dir is not None
        else (comfyui_dir / "input")
    )

    _configure_sys_path_and_env(repo_root, models_dir)
    ensure_python_dependencies()

    selected_videos = _parse_only_filter(args.only)
    config = ShowcaseConfig(
        repo_root=repo_root,
        models_dir=models_dir,
        out_dir=out_dir,
        work_dir=work_dir,
        comfyui_dir=comfyui_dir,
        comfyui_url=args.comfyui_url,
        comfyui_input_dir=comfyui_input_dir,
        selected_videos=selected_videos,
        force=bool(args.force),
        skip_bootstrap=bool(args.skip_bootstrap),
        tier_override=args.tier,
        timeout_sec=float(args.timeout_sec),
    )

    try:
        return asyncio.run(run_showcase(config))
    except CudaRuntimeRequiredError as exc:
        _log("cuda", f"ERROR: {exc}")
        return EXIT_NO_CUDA_GPU
    except Exception as exc:
        _log("fatal", f"{type(exc).__name__}: {exc}")
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
