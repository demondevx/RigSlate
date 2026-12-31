"""Standalone CUDA GPU smoke suite for RigSlate runtime verification.

Usage:
    python -m tests.gpu_smoke.gpu_smoke_runner [--cache-dir PATH] [--comfyui-url URL]

Runs verifiable runtime checks on any attached NVIDIA CUDA GPU (consumer 8-24 GB RTX
cards, L4, A100, H100, G4, and compatible CUDA runtimes), including 4-tier Wan 2.2
Dual-Expert MoE, official LTX-2.3 2-Stage HD, 5-mode multi-style + RealVisXL V5.0
compilation, model registry and latent_upscale_models path validation, the 10-job mixed
low-VRAM stress check, smooth 24 fps MMAudio pre-conditioning and -18 LUFS
loudness-normalized timeline export (<= 40 ms A/V alignment), advanced camera (Uni3C
6-DoF 3D path, ReCamMaster V2V) plus post-render enhancement checks, and optional live
ComfyUI /object_info (including v3 COMBO schema) + /free verification. Writes a
structured ``gpu_smoke_report.json`` artifact into the configured cache directory.
Refuses to execute without an active CUDA GPU and never falls back to CPU silently.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import gc
import hashlib
import http.server
import importlib
import inspect
import io
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import httpx
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_SRC_DIR = REPO_ROOT / "apps" / "server"
if SERVER_SRC_DIR.is_dir() and str(SERVER_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_SRC_DIR))

from rigslate_server.api.presets import load_presets_registry  # noqa: E402
from rigslate_server.compiler import (  # noqa: E402
    CompiledWorkflow,
    WorkflowCompiler,
    compute_oom_fallback,
)
from rigslate_server.compiler.workflow_compiler import (  # noqa: E402
    DEFAULT_AUDIO_CFG,
    DEFAULT_NEGATIVE_PROMPT,
    DISTILL_CFG_SCALE,
    LTX_STAGE1_SIGMAS,
    LTX_STAGE2_SIGMAS,
    LTX_UPSCALER_FILENAME,
    LTX_UPSCALER_MODEL_ID,
    MMAUDIO_SYNC_FPS,
    REALVISXL_CFG,
    REALVISXL_STARTFRAME_TEMPLATE,
    REALVISXL_STEPS,
    STARTFRAME_REALVISXL_FILENAME,
    STARTFRAME_REALVISXL_MODEL_ID,
    WAN22_MOE_DISTILL_CFG,
    WAN22_MOE_QUALITY_CFG,
    WAN22_SHIFT,
    VisualStyle,
    build_grounded_ambient_audio_prompt,
)
from rigslate_server.config import MODEL_CACHE_SUBDIRS  # noqa: E402
from rigslate_server.engines.comfyui_adapter import ComfyUIAdapter  # noqa: E402
from rigslate_server.errors import ModelIntegrityError, PathSecurityError  # noqa: E402
from rigslate_server.hardware.profiler import (  # noqa: E402
    WINDOWS_WDDM_HEADROOM_FACTOR,
    classify_tier,
    get_tier_profile,
    parse_nvidia_smi_csv,
    probe_gpu_nvidia_smi,
    probe_hardware,
)
from rigslate_server.media.ffmpeg import (  # noqa: E402
    TimelineClipSpec,
    apply_post_render_enhancements,
    clamp_wan_frame_count,
    compute_sha256,
    detect_audio_volume,
    export_rough_cut_reel,
    extract_poster_jpeg,
    find_ffmpeg,
    find_ffprobe,
    mux_video_and_audio_atomic,
    prepare_video_for_mmaudio_sync,
    probe_av_sync,
    probe_media,
    remux_mp4_atomic,
    resolve_dimensions,
    snap_to_stride,
    validate_video_codec,
    verify_video_non_black,
    write_sidecar_json,
)
from rigslate_server.models.registry import MODEL_TARGET_SUBDIRS, ModelRegistry  # noqa: E402
from rigslate_server.schemas import HardwareTierId  # noqa: E402
from rigslate_server.security import (  # noqa: E402
    validate_download_url,
    validate_engine_url,
    validate_weight_filename,
)
from rigslate_server.supervisor.comfyui_supervisor import (  # noqa: E402
    write_extra_model_paths_yaml,
)

EXIT_OK = 0
EXIT_CHECK_FAILED = 1
EXIT_NO_CUDA_GPU = 2

REPORT_FILENAME = "gpu_smoke_report.json"
DRIVE_MOUNT_ROOT = Path("/content/drive/MyDrive")
DEFAULT_DRIVE_CACHE_DIR = DRIVE_MOUNT_ROOT / "RigSlateCache"
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
ALL_TIERS: tuple[HardwareTierId, ...] = (
    "tier_low_8g",
    "tier_mid_12g",
    "tier_std_16g",
    "tier_pro_24g",
)
GGUF_TIERS: frozenset[HardwareTierId] = frozenset({"tier_low_8g", "tier_mid_12g"})
ALL_VISUAL_STYLES: tuple[VisualStyle, ...] = (
    "live_action_realism",
    "anime_2d",
    "cgi_3d",
    "cartoon_stylized",
    "custom_raw",
)
MIN_EXPECTED_REGISTRY_MODELS = 57
MIN_EXPECTED_WORKFLOW_TEMPLATES = 10
REQUIRED_CATALOG_MODEL_IDS: tuple[str, ...] = (
    "wan22_i2v_14b_low_noise_fp8",
    "wan22_i2v_14b_low_noise_gguf_q5_k_m",
    "wan_lightx2v_lightning_low_noise_lora",
    LTX_UPSCALER_MODEL_ID,
    STARTFRAME_REALVISXL_MODEL_ID,
    "mmaudio_large_44k_v2_fp16",
    "mmaudio_vae_44k_fp16",
    "mmaudio_synchformer_fp16",
    "mmaudio_clip_vit_h_fp16",
)
CYCLE4_COMFYUI_CORE_NODES: tuple[str, ...] = (
    "KSamplerAdvanced",
    "ModelSamplingSD3",
    "ManualSigmas",
    "SamplerCustomAdvanced",
    "LatentUpscaleModelLoader",
    "LTXVLatentUpsampler",
    "LTXVPreprocess",
    "EmptyLTXVLatentVideo",
    "LTXVImgToVideoInplace",
)
COMFYUI_COMBO_PROBE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("LatentUpscaleModelLoader", "model_name", "latent_upscale_models"),
    ("CheckpointLoaderSimple", "ckpt_name", "checkpoints"),
    ("UNETLoader", "unet_name", "diffusion_models"),
    ("MMAudioModelLoader", "mmaudio_model", "mmaudio"),
)
FORBIDDEN_PICKLE_SAMPLES: tuple[str, ...] = (
    "legacy_model.ckpt",
    "weights.pt",
    "checkpoint.pth",
    "pytorch_model.bin",
    "unsafe.pkl",
    "archive.pickle",
)
HF_PROBE_CANDIDATE_IDS: tuple[str, ...] = (
    "wan21_vae_fp16",
    "clip_vision_h_fp16",
    "wan_cam_dolly_in_v1",
)
HF_PROBE_FIRST_CHUNK_END = 8191
HF_PROBE_TOTAL_END = 32767
POST_PURGE_ALLOCATED_TOLERANCE_MB = 32.0
POST_PURGE_RESERVED_TOLERANCE_MB = 64.0
MIN_NON_BLACK_LUMA = 15.0
MIN_TEMPORAL_MOTION_DELTA = 0.5
MIXED_QUEUE_VRAM_DRIFT_LIMIT_MB = 64.0
MIXED_QUEUE_HEAP_DELTA_LIMIT_MB = 50.0
TIMELINE_CLIP_DURATION_SEC = 2.0
TIMELINE_CLIP_WIDTH = 832
TIMELINE_CLIP_HEIGHT = 480
TIMELINE_CLIP_FPS = 16
TIMELINE_CLIP_TRIM_IN_MS = 250
TIMELINE_CLIP_TRIM_OUT_MS = 1250
TIMELINE_EXPECTED_DURATION_MS = 3000
TIMELINE_DURATION_TOLERANCE_MS = 500
TIMELINE_MAX_AV_SYNC_DELTA_MS = 40.0
M5_WORKFLOW_TEMPLATES: tuple[str, ...] = (
    "ltx_i2v_fast.json",
    "mmaudio_v2a.json",
    "uni3c_3dcam.json",
    "recammaster_v2v.json",
)
M5_EXTRINSIC_ORTHO_TOLERANCE = 1e-4
M5_POST_SRC_WIDTH = 416
M5_POST_SRC_HEIGHT = 240
M5_POST_SRC_FPS = 16
M5_POST_SRC_DURATION_SEC = 1.5
M5_POST_EXPECTED_WIDTH = 832
M5_POST_EXPECTED_HEIGHT = 480
M5_POST_EXPECTED_FPS = 48.0
M5_POST_FPS_TOLERANCE = 0.5
M5_CUSTOM_3D_KEYFRAMES: tuple[dict[str, Any], ...] = (
    {
        "t": 0.0,
        "position": [0.0, 0.2, 3.2],
        "look_at": [0.0, 0.0, 0.0],
        "roll_deg": 0.0,
        "fov_deg": 37.8,
    },
    {
        "t": 0.5,
        "position": [1.1, 0.5, 2.4],
        "look_at": [0.0, 0.1, 0.0],
        "roll_deg": 4.0,
        "fov_deg": 40.0,
    },
    {
        "t": 1.0,
        "position": [1.8, 0.7, 1.6],
        "look_at": [0.0, 0.0, 0.0],
        "roll_deg": 0.0,
        "fov_deg": 42.0,
    },
)
_EXTRINSIC_MATRIX_KEYS: tuple[str, ...] = (
    "extrinsic",
    "extrinsic_4x4",
    "matrix",
    "matrix_4x4",
    "c2w",
    "w2c",
    "pose",
    "rt",
    "transform",
    "camera_matrix",
)
_EXTRINSIC_SEQUENCE_KEYS: tuple[str, ...] = (
    "extrinsics",
    "camera_extrinsics",
    "extrinsic_matrices",
    "camera_matrices",
    "camera_poses",
    "poses",
    "matrices",
    "frames",
    "camera_trajectory",
    "trajectory",
    "cam_params",
    "camera_pose_json",
    "trajectory_json",
)


class CudaRuntimeRequiredError(RuntimeError):
    """Raised when no NVIDIA CUDA GPU runtime is available for smoke execution."""


@dataclass(frozen=True, slots=True)
class GpuEnvironment:
    """Normalized NVIDIA CUDA GPU telemetry discovered at runtime."""

    name: str
    driver_version: str | None
    cuda_version: str | None
    compute_capability: str
    vram_total_mb: int
    vram_free_mb: int
    effective_vram_mb: int
    detected_tier: HardwareTierId
    platform: str
    device_count: int
    bf16_supported: bool


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Structured outcome for a single GPU smoke check."""

    name: str
    status: Literal["passed", "failed"]
    duration_ms: int
    details: dict[str, Any]
    error: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def resolve_cache_dir(cli_cache_dir: str | None = None) -> Path:
    """Resolve persistent cache directory from CLI flag, env var, Drive mount, or temp dir."""
    if cli_cache_dir is not None and cli_cache_dir.strip():
        resolved = Path(cli_cache_dir.strip()).expanduser().resolve()
    else:
        env_dir = os.environ.get("RIGSLATE_CACHE_DIR", "").strip()
        if env_dir:
            resolved = Path(env_dir).expanduser().resolve()
        elif DRIVE_MOUNT_ROOT.is_dir():
            resolved = DEFAULT_DRIVE_CACHE_DIR
        else:
            resolved = Path(tempfile.gettempdir()) / "rigslate_gpu_smoke_cache"

    resolved.mkdir(parents=True, exist_ok=True)
    (resolved / "downloads").mkdir(parents=True, exist_ok=True)
    (resolved / "artifacts").mkdir(parents=True, exist_ok=True)
    return resolved


def _probe_nvidia_smi_extended() -> tuple[str, int, int, str | None] | None:
    """Query nvidia-smi for GPU name, total/free MiB, and driver version."""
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
        if best is None or (total_mib, free_mib) > (best[1], best[2]):
            best = (name, total_mib, free_mib, driver_ver)
    return best


def detect_cuda_gpu() -> tuple[GpuEnvironment, Any]:
    """Detect attached NVIDIA CUDA GPU via nvidia-smi and torch.cuda or fail loudly."""
    smi_info = _probe_nvidia_smi_extended()
    try:
        torch_mod: Any = importlib.import_module("torch")
    except ImportError as exc:
        raise CudaRuntimeRequiredError(
            "PyTorch with CUDA support is required to run the RigSlate GPU smoke suite. "
            "Attach an NVIDIA CUDA GPU runtime and install a CUDA-enabled PyTorch build."
        ) from exc

    cuda_available = bool(torch_mod.cuda.is_available())
    device_count = int(torch_mod.cuda.device_count()) if cuda_available else 0
    if not cuda_available or device_count < 1:
        smi_hint = (
            f"nvidia-smi detected '{smi_info[0]}' ({smi_info[1]} MiB)"
            if smi_info is not None
            else "nvidia-smi did not detect an NVIDIA GPU"
        )
        raise CudaRuntimeRequiredError(
            "No active CUDA GPU device is attached to this Python runtime "
            f"(torch.cuda.is_available()={cuda_available}, device_count={device_count}; "
            f"{smi_hint}). Attach an NVIDIA CUDA GPU runtime and rerun; CPU fallback is "
            "disabled for the GPU smoke suite."
        )

    device_idx = 0
    props = torch_mod.cuda.get_device_properties(device_idx)
    free_bytes, total_bytes = torch_mod.cuda.mem_get_info(device_idx)
    torch_total_mb = int(total_bytes // (1024 * 1024))
    torch_free_mb = int(free_bytes // (1024 * 1024))

    gpu_name = str(torch_mod.cuda.get_device_name(device_idx)).strip()
    driver_version: str | None = None
    if smi_info is not None:
        smi_name, smi_total_mb, smi_free_mb, driver_version = smi_info
        if not gpu_name:
            gpu_name = smi_name
        vram_total_mb = smi_total_mb if smi_total_mb > 0 else torch_total_mb
        vram_free_mb = smi_free_mb if smi_free_mb > 0 else torch_free_mb
    else:
        vram_total_mb = torch_total_mb
        vram_free_mb = torch_free_mb

    host_platform = platform.system().lower()
    detected_tier, effective_vram_mb = classify_tier(
        vram_total_mb,
        platform_name=host_platform,
    )
    compute_capability = f"{props.major}.{props.minor}"
    cuda_version = str(torch_mod.version.cuda) if torch_mod.version.cuda else None
    bf16_supported = bool(
        hasattr(torch_mod.cuda, "is_bf16_supported") and torch_mod.cuda.is_bf16_supported()
    )

    gpu_env = GpuEnvironment(
        name=gpu_name or "NVIDIA CUDA GPU",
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
    )
    return gpu_env, torch_mod


async def run_hardware_profiler_check(
    gpu: GpuEnvironment,
    cache_dir: Path,
) -> dict[str, Any]:
    """Check 1: verify live GPU tiering and synthetic 8/12/16/24 GB + WDDM 15% fixtures."""
    live_tier, live_effective_mb = classify_tier(
        gpu.vram_total_mb,
        platform_name=gpu.platform,
    )
    if live_tier != gpu.detected_tier or live_effective_mb != gpu.effective_vram_mb:
        raise AssertionError(
            f"Inconsistent live tier classification: {(live_tier, live_effective_mb)} "
            f"!= {(gpu.detected_tier, gpu.effective_vram_mb)}"
        )

    live_profile = get_tier_profile(live_tier)
    expected_live_tiled = live_tier != "tier_pro_24g"
    if live_profile.tiled_vae_decode is not expected_live_tiled:
        raise AssertionError(
            f"Expected tiled_vae_decode={expected_live_tiled} for {live_tier}, "
            f"got {live_profile.tiled_vae_decode}"
        )
    if live_profile.tiled_vae_encode is not False:
        raise AssertionError("tiled_vae_encode must remain False to avoid start-frame grid seams")

    linux_fixtures: list[tuple[int, HardwareTierId]] = [
        (8192, "tier_low_8g"),
        (12288, "tier_mid_12g"),
        (16384, "tier_std_16g"),
        (24576, "tier_pro_24g"),
        (40960, "tier_pro_24g"),
        (81920, "tier_pro_24g"),
        (98304, "tier_pro_24g"),
    ]
    verified_linux: list[dict[str, Any]] = []
    for vram_mb, expected_tier in linux_fixtures:
        tier, effective_mb = classify_tier(vram_mb, platform_name="linux")
        if tier != expected_tier or effective_mb != vram_mb:
            raise AssertionError(
                f"Linux fixture {vram_mb} MiB classified as {(tier, effective_mb)}, "
                f"expected {(expected_tier, vram_mb)}"
            )
        verified_linux.append({"vram_mb": vram_mb, "effective_vram_mb": effective_mb, "tier": tier})

    if abs(WINDOWS_WDDM_HEADROOM_FACTOR - 0.85) > 1e-6:
        raise AssertionError(
            f"Expected Windows WDDM headroom factor 0.85, got {WINDOWS_WDDM_HEADROOM_FACTOR}"
        )

    windows_fixtures: list[tuple[int, HardwareTierId]] = [
        (8192, "tier_low_8g"),
        (12288, "tier_mid_12g"),
        (16384, "tier_mid_12g"),
        (24576, "tier_std_16g"),
        (32768, "tier_pro_24g"),
    ]
    verified_windows: list[dict[str, Any]] = []
    for vram_mb, expected_tier in windows_fixtures:
        expected_effective = int(vram_mb * WINDOWS_WDDM_HEADROOM_FACTOR)
        tier, effective_mb = classify_tier(vram_mb, platform_name="windows")
        if effective_mb != expected_effective or tier != expected_tier:
            raise AssertionError(
                f"Windows WDDM fixture {vram_mb} MiB classified as {(tier, effective_mb)}, "
                f"expected {(expected_tier, expected_effective)}"
            )
        verified_windows.append(
            {"vram_mb": vram_mb, "effective_vram_mb": effective_mb, "tier": tier}
        )

    multi_gpu_csv = "NVIDIA RTX 3060, 12288, 11000\nNVIDIA L4, 24576, 23800\n"
    parsed_multi = parse_nvidia_smi_csv(multi_gpu_csv)
    if parsed_multi != ("NVIDIA L4", 24576, 23800):
        raise AssertionError(f"parse_nvidia_smi_csv failed multi-GPU selection: {parsed_multi}")

    hw_status = await probe_hardware(mock_mode=False, disk_path=cache_dir)
    smi_tuple = await asyncio.to_thread(probe_gpu_nvidia_smi)
    if smi_tuple is not None and hw_status.vram_total_mb <= 0:
        raise AssertionError("probe_hardware reported 0 MiB VRAM despite active nvidia-smi GPU")
    if hw_status.ram_total_gb <= 0:
        raise AssertionError(f"Invalid host RAM reported by probe_hardware: {hw_status}")

    return {
        "live_gpu": asdict(gpu),
        "live_profile_template": live_profile.workflow_template,
        "live_probe_status": hw_status.model_dump(),
        "linux_fixtures_verified": verified_linux,
        "windows_wddm_fixtures_verified": verified_windows,
        "wddm_headroom_factor": WINDOWS_WDDM_HEADROOM_FACTOR,
    }


def _extract_combo_options(
    object_info: dict[str, Any],
    class_type: str,
    input_name: str,
) -> list[str] | None:
    """Parse ComfyUI combo options for both legacy list and v3 ['COMBO', {'options': ...}]."""
    node_meta = object_info.get(class_type)
    if not isinstance(node_meta, dict):
        return None
    input_spec = node_meta.get("input")
    if not isinstance(input_spec, dict):
        return None
    required_section = input_spec.get("required")
    optional_section = input_spec.get("optional")
    spec: Any = None
    if isinstance(required_section, dict) and input_name in required_section:
        spec = required_section[input_name]
    elif isinstance(optional_section, dict) and input_name in optional_section:
        spec = optional_section[input_name]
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


def _verify_combo_parser_v3_sync() -> dict[str, Any]:
    """Verify legacy and ComfyUI v3 ['COMBO', {'options': [...]}] schema parsing."""
    synthetic_object_info: dict[str, Any] = {
        "LatentUpscaleModelLoader": {
            "input": {
                "required": {
                    "model_name": [
                        "COMBO",
                        {"options": [LTX_UPSCALER_FILENAME, "alt_upscaler.safetensors"]},
                    ]
                }
            }
        },
        "CheckpointLoaderSimple": {
            "input": {
                "required": {
                    "ckpt_name": [[STARTFRAME_REALVISXL_FILENAME, "flux1-schnell-fp8.safetensors"]]
                }
            }
        },
    }
    v3_opts = _extract_combo_options(
        synthetic_object_info,
        "LatentUpscaleModelLoader",
        "model_name",
    )
    legacy_opts = _extract_combo_options(
        synthetic_object_info,
        "CheckpointLoaderSimple",
        "ckpt_name",
    )
    if v3_opts != [LTX_UPSCALER_FILENAME, "alt_upscaler.safetensors"]:
        raise AssertionError(f"ComfyUI v3 COMBO parser mismatch: {v3_opts!r}")
    if legacy_opts != [STARTFRAME_REALVISXL_FILENAME, "flux1-schnell-fp8.safetensors"]:
        raise AssertionError(f"Legacy ComfyUI combo parser mismatch: {legacy_opts!r}")
    return {
        "v3_combo_parsed": True,
        "legacy_combo_parsed": True,
    }


def _assert_wan22_moe_graph(
    *,
    compiled: CompiledWorkflow,
    tier: HardwareTierId,
    expected_loader: str,
    expect_distill: bool,
) -> None:
    """Validate Wan 2.2 Dual-Expert MoE (12/16/24 GB) vs single-backbone 5B (8 GB) wiring."""
    graph = compiled.graph
    resolved = compiled.resolved_params
    steps = int(resolved["steps"])

    executable_nodes = [
        node
        for node_id, node in graph.items()
        if not str(node_id).startswith("_") and isinstance(node, dict)
    ]
    if any(node.get("class_type") == "KSampler" for node in executable_nodes):
        raise AssertionError(f"Wan 2.2 graph for {tier} unexpectedly contains legacy KSampler")

    node_21 = graph.get("21")
    if not isinstance(node_21, dict) or node_21.get("class_type") != "ModelSamplingSD3":
        raise AssertionError(f"Wan 2.2 graph for {tier} missing ModelSamplingSD3 node 21")
    if float(node_21["inputs"].get("shift", 0.0)) != WAN22_SHIFT:
        raise AssertionError(
            f"Wan 2.2 ModelSamplingSD3 shift for {tier} expected {WAN22_SHIFT}, "
            f"got {node_21['inputs'].get('shift')!r}"
        )

    node_11 = graph.get("11")
    if not isinstance(node_11, dict) or node_11.get("class_type") != "KSamplerAdvanced":
        raise AssertionError(f"Wan 2.2 graph for {tier} expected KSamplerAdvanced on node 11")

    if tier == "tier_low_8g":
        if resolved.get("dual_expert_moe") is not False:
            raise AssertionError("tier_low_8g must preserve single-backbone Wan 2.2 TI2V 5B")
        if resolved.get("moe_split_step") is not None:
            raise AssertionError("tier_low_8g single-backbone must have moe_split_step=None")
        for moe_node_id in ("22", "23", "24", "25"):
            if moe_node_id in graph:
                raise AssertionError(
                    f"tier_low_8g single-backbone unexpectedly contains MoE node {moe_node_id}"
                )
        if node_11["inputs"].get("return_with_leftover_noise") != "disable":
            raise AssertionError("tier_low_8g KSamplerAdvanced must disable leftover noise")
        if float(node_11["inputs"].get("cfg", 0.0)) != DISTILL_CFG_SCALE:
            raise AssertionError(
                f"tier_low_8g CFG expected {DISTILL_CFG_SCALE}, got {node_11['inputs'].get('cfg')}"
            )
        if graph["12"]["inputs"].get("samples") != ["11", 0]:
            raise AssertionError("tier_low_8g VAE decode must read directly from node 11")
        if "wan22_ti2v_5b_gguf_q4_k_m" not in compiled.required_model_ids:
            raise AssertionError("tier_low_8g missing wan22_ti2v_5b_gguf_q4_k_m")
        return

    expected_split = max(1, steps // 2)
    expected_cfg = WAN22_MOE_DISTILL_CFG if expect_distill else WAN22_MOE_QUALITY_CFG
    if resolved.get("dual_expert_moe") is not True:
        raise AssertionError(f"Tier {tier} must compile Wan 2.2 Dual-Expert MoE")
    if int(resolved.get("moe_split_step") or 0) != expected_split:
        raise AssertionError(
            f"Tier {tier} expected moe_split_step={expected_split}, "
            f"got {resolved.get('moe_split_step')!r}"
        )

    node_22 = graph.get("22")
    if not isinstance(node_22, dict) or node_22.get("class_type") != expected_loader:
        raise AssertionError(
            f"Tier {tier} expected LowNoise loader {expected_loader} on node 22, got {node_22!r}"
        )
    node_24 = graph.get("24")
    if not isinstance(node_24, dict) or node_24.get("class_type") != "ModelSamplingSD3":
        raise AssertionError(f"Tier {tier} missing LowNoise ModelSamplingSD3 on node 24")
    if float(node_24["inputs"].get("shift", 0.0)) != WAN22_SHIFT:
        raise AssertionError(f"Tier {tier} LowNoise shift expected {WAN22_SHIFT}")

    if expect_distill:
        if "5" not in graph or "23" not in graph:
            raise AssertionError(f"Tier {tier} distilled MoE must wire paired LoRAs 5 and 23")
        if "wan_lightx2v_lightning_low_noise_lora" not in compiled.required_model_ids:
            raise AssertionError(f"Tier {tier} distilled MoE missing low-noise LightX2V LoRA")
    else:
        if "5" in graph or "23" in graph:
            raise AssertionError(f"Tier {tier} full-CFG MoE must omit distillation LoRAs 5 and 23")

    if node_11["inputs"].get("add_noise") != "enable":
        raise AssertionError(f"Tier {tier} HighNoise KSamplerAdvanced must enable add_noise")
    if int(node_11["inputs"].get("start_at_step", -1)) != 0:
        raise AssertionError(f"Tier {tier} HighNoise pass must start at step 0")
    if int(node_11["inputs"].get("end_at_step", -1)) != expected_split:
        raise AssertionError(f"Tier {tier} HighNoise pass must end at step {expected_split}")
    if node_11["inputs"].get("return_with_leftover_noise") != "enable":
        raise AssertionError(f"Tier {tier} HighNoise pass must return leftover noise")
    if float(node_11["inputs"].get("cfg", 0.0)) != expected_cfg:
        raise AssertionError(
            f"Tier {tier} HighNoise CFG expected {expected_cfg}, got {node_11['inputs'].get('cfg')}"
        )

    node_25 = graph.get("25")
    if not isinstance(node_25, dict) or node_25.get("class_type") != "KSamplerAdvanced":
        raise AssertionError(f"Tier {tier} missing chained LowNoise KSamplerAdvanced on node 25")
    if node_25["inputs"].get("add_noise") != "disable":
        raise AssertionError(f"Tier {tier} LowNoise pass must disable add_noise")
    if node_25["inputs"].get("return_with_leftover_noise") != "disable":
        raise AssertionError(f"Tier {tier} LowNoise pass must disable leftover noise")
    if node_25["inputs"].get("latent_image") != ["11", 0]:
        raise AssertionError(f"Tier {tier} LowNoise pass must chain latent from node 11")
    if int(node_25["inputs"].get("start_at_step", -1)) != expected_split:
        raise AssertionError(f"Tier {tier} LowNoise pass must start at step {expected_split}")
    if int(node_25["inputs"].get("end_at_step", -1)) != steps:
        raise AssertionError(f"Tier {tier} LowNoise pass must end at step {steps}")
    if float(node_25["inputs"].get("cfg", 0.0)) != expected_cfg:
        raise AssertionError(
            f"Tier {tier} LowNoise CFG expected {expected_cfg}, got {node_25['inputs'].get('cfg')}"
        )
    if graph["12"]["inputs"].get("samples") != ["25", 0]:
        raise AssertionError(f"Tier {tier} VAE decode must read from LowNoise node 25")

    expected_low_noise_id = (
        "wan22_i2v_14b_low_noise_gguf_q5_k_m"
        if tier == "tier_mid_12g"
        else "wan22_i2v_14b_low_noise_fp8"
    )
    if expected_low_noise_id not in compiled.required_model_ids:
        raise AssertionError(
            f"Tier {tier} missing low-noise expert model {expected_low_noise_id} "
            f"in {compiled.required_model_ids}"
        )


def _compile_all_tiers_sync(
    workflows_dir: Path,
    preset: dict[str, Any],
) -> dict[str, Any]:
    disk_templates = sorted(path.name for path in workflows_dir.glob("*.json"))
    if len(disk_templates) < MIN_EXPECTED_WORKFLOW_TEMPLATES:
        raise AssertionError(
            f"Expected at least {MIN_EXPECTED_WORKFLOW_TEMPLATES} workflow templates in "
            f"{workflows_dir}, found {len(disk_templates)}: {disk_templates}"
        )
    for filename in disk_templates:
        template_errors = WorkflowCompiler.validate_template(workflows_dir / filename)
        if template_errors:
            raise AssertionError(
                f"Workflow template {filename} failed validation: {'; '.join(template_errors)}"
            )

    compiler = WorkflowCompiler(workflows_dir)
    per_tier_results: dict[str, Any] = {}

    for tier in ALL_TIERS:
        profile = get_tier_profile(tier)
        expected_template = "wan22_i2v_gguf.json" if tier in GGUF_TIERS else "wan22_i2v_fp8.json"
        if profile.workflow_template != expected_template:
            raise AssertionError(
                f"Tier {tier} profile mapped to {profile.workflow_template}, "
                f"expected {expected_template}"
            )

        shot_a = {
            "id": f"smoke_{tier}",
            "preset_id": "dolly_push_in",
            "prompt": "Cinema test subject standing on a wet studio floor under tungsten key light",
            "negative_prompt": "flicker, wobble, artifacts",
            "params": {
                "aspect_ratio": "16:9",
                "duration_sec": 5,
                "fps": 16,
                "motion_intensity": 0.9,
                "lens_mm": 35,
                "quality_mode": "fast_draft",
            },
        }
        shot_b = {
            "id": f"smoke_{tier}",
            "preset_id": "dolly_push_in",
            "prompt": "Cinema test subject standing on a wet studio floor under tungsten key light",
            "negative_prompt": "flicker, wobble, artifacts",
            "params": {
                "quality_mode": "fast_draft",
                "lens_mm": 35,
                "motion_intensity": 0.9,
                "fps": 16,
                "duration_sec": 5,
                "aspect_ratio": "16:9",
            },
        }

        compiled_a = compiler.compile_i2v(
            shot=shot_a,
            preset=preset,
            tier=tier,
            seed=202601,
            start_frame_name="smoke_start.png",
        )
        compiled_b = compiler.compile_i2v(
            shot=shot_b,
            preset=preset,
            tier=tier,
            seed=202601,
            start_frame_name="smoke_start.png",
        )
        compiled_c = compiler.compile_i2v(
            shot=shot_a,
            preset=preset,
            tier=tier,
            seed=202602,
            start_frame_name="smoke_start.png",
        )

        if compiled_a.template_name != expected_template:
            raise AssertionError(
                f"Compiled template for {tier} was {compiled_a.template_name}, "
                f"expected {expected_template}"
            )

        resolved = compiled_a.resolved_params
        width = int(resolved["width"])
        height = int(resolved["height"])
        frame_count = int(resolved["frame_count"])
        tiled_decode = bool(resolved["tiled_vae_decode"])
        tiled_encode = bool(resolved["tiled_vae_encode"])

        if width % 16 != 0 or height % 16 != 0:
            raise AssertionError(f"Unaligned dimensions for {tier}: {width}x{height}")
        if frame_count < 17 or (frame_count - 1) % 4 != 0:
            raise AssertionError(f"Invalid Wan 4k+1 frame count for {tier}: {frame_count}")
        expected_tiled_decode = tier != "tier_pro_24g"
        if tiled_decode is not expected_tiled_decode:
            raise AssertionError(
                f"Expected tiled_vae_decode={expected_tiled_decode} for {tier}, got {tiled_decode}"
            )
        if resolved["tiled_vae_encode"] is not False:
            raise AssertionError(
                f"Expected tiled_vae_encode=False for {tier}, got {resolved['tiled_vae_encode']}"
            )

        expected_decode_node = "VAEDecodeTiled" if expected_tiled_decode else "VAEDecode"
        actual_decode_node = compiled_a.graph["12"]["class_type"]
        if actual_decode_node != expected_decode_node:
            raise AssertionError(
                f"Expected decode node {expected_decode_node} for {tier}, got {actual_decode_node}"
            )
        node_10 = compiled_a.graph["10"]
        if "tiled_encode" in node_10["inputs"]:
            raise AssertionError(f"Expected WanImageToVideo.inputs to omit tiled_encode for {tier}")

        expected_loader = "UnetLoaderGGUF" if tier in GGUF_TIERS else "UNETLoader"
        actual_loader = compiled_a.graph["1"]["class_type"]
        if actual_loader != expected_loader:
            raise AssertionError(
                f"Expected loader node {expected_loader} for {tier}, got {actual_loader}"
            )

        _assert_wan22_moe_graph(
            compiled=compiled_a,
            tier=tier,
            expected_loader=expected_loader,
            expect_distill=True,
        )

        if SHA256_HEX_RE.fullmatch(compiled_a.workflow_hash) is None:
            raise AssertionError(
                f"workflow_hash is not valid SHA-256 hex: {compiled_a.workflow_hash!r}"
            )
        if compiled_a.workflow_hash != compiled_b.workflow_hash:
            raise AssertionError(f"workflow_hash is non-deterministic for {tier}")
        if compiled_a.workflow_hash == compiled_c.workflow_hash:
            raise AssertionError(f"workflow_hash failed to reflect seed change for {tier}")

        per_tier_results[tier] = {
            "template": compiled_a.template_name,
            "loader": actual_loader,
            "decode_node": actual_decode_node,
            "dual_expert_moe": bool(resolved.get("dual_expert_moe")),
            "moe_split_step": resolved.get("moe_split_step"),
            "steps": int(resolved["steps"]),
            "cfg": float(resolved["cfg"]),
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "tiled_vae_decode": tiled_decode,
            "tiled_vae_encode": tiled_encode,
            "workflow_hash": compiled_a.workflow_hash,
            "required_model_ids": compiled_a.required_model_ids,
        }

    # Verify full-CFG Dual-Expert MoE (un-distilled) on tier_std_16g.
    std_full_cfg = compiler.compile_i2v(
        shot={
            "id": "smoke_std_full_cfg_moe",
            "preset_id": "dolly_push_in",
            "prompt": "Rainy glass atrium at twilight with wet marble reflections",
            "negative_prompt": "",
            "params": {
                "engine_backend": "wan22_i2v",
                "aspect_ratio": "16:9",
                "duration_sec": 5,
                "fps": 16,
                "quality_mode": "standard",
            },
        },
        preset=preset,
        tier="tier_std_16g",
        seed=202609,
        start_frame_name="smoke_start.png",
    )
    _assert_wan22_moe_graph(
        compiled=std_full_cfg,
        tier="tier_std_16g",
        expected_loader="UNETLoader",
        expect_distill=False,
    )

    # Verify 5-Mode Multi-Style Prompt Engine and ungated RealVisXL V5.0 start-frame routing.
    neg_lower = DEFAULT_NEGATIVE_PROMPT.lower()
    for forbidden_bias in ("anime", "cartoon", "cgi", "cel shaded", "plastic skin"):
        if forbidden_bias in neg_lower:
            raise AssertionError(
                f"DEFAULT_NEGATIVE_PROMPT contains hidden style bias '{forbidden_bias}'"
            )

    style_results: dict[str, Any] = {}
    sample_prompt = "Courier standing beside a vintage tram in misty twilight"
    for style in ALL_VISUAL_STYLES:
        grain_flag = style == "live_action_realism"
        sf_compiled = compiler.compile_start_frame(
            prompt=sample_prompt,
            negative_prompt="",
            aspect_ratio="16:9",
            tier="tier_std_16g",
            seed=202610,
            model_preference="auto",
            visual_style=style,
            subtle_film_grain=grain_flag,
        )
        i2v_styled = compiler.compile_i2v(
            shot={
                "id": f"smoke_style_{style}",
                "preset_id": "dolly_push_in",
                "prompt": sample_prompt,
                "negative_prompt": "",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "visual_style": style,
                    "subtle_film_grain": grain_flag,
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
            preset=preset,
            tier="tier_std_16g",
            seed=202610,
            start_frame_name="smoke_start.png",
        )

        if style == "live_action_realism":
            if sf_compiled.template_name != REALVISXL_STARTFRAME_TEMPLATE:
                raise AssertionError(
                    "live_action_realism start-frame auto mode expected "
                    f"{REALVISXL_STARTFRAME_TEMPLATE!r}, got {sf_compiled.template_name!r}"
                )
            if sf_compiled.resolved_params.get("model_id") != STARTFRAME_REALVISXL_MODEL_ID:
                raise AssertionError(
                    f"live_action_realism start-frame expected {STARTFRAME_REALVISXL_MODEL_ID!r}"
                )
            if (
                int(sf_compiled.graph["5"]["inputs"]["steps"]) != REALVISXL_STEPS
                or float(sf_compiled.graph["5"]["inputs"]["cfg"]) != REALVISXL_CFG
            ):
                raise AssertionError("RealVisXL V5.0 sampler steps/cfg mismatch")
            if (
                "subtle natural 35mm film grain"
                not in str(sf_compiled.resolved_params.get("compiled_prompt", "")).lower()
            ):
                raise AssertionError("live_action_realism with subtle_film_grain=True missing cue")
        elif style == "custom_raw":
            if sf_compiled.resolved_params.get("compiled_prompt") != sample_prompt:
                raise AssertionError("custom_raw start-frame altered user positive prompt")
            if sf_compiled.resolved_params.get("compiled_negative_prompt") != "":
                raise AssertionError("custom_raw start-frame injected hidden negative filters")

        style_results[style] = {
            "startframe_template": sf_compiled.template_name,
            "startframe_model_id": sf_compiled.resolved_params.get("model_id"),
            "i2v_visual_style": i2v_styled.resolved_params.get("visual_style"),
            "subtle_film_grain": bool(sf_compiled.resolved_params.get("subtle_film_grain")),
        }

    # Verify MMAudio 24 fps sync defaults, cfg=4.0, and grounded ambient fallback.
    grounded_prompt = build_grounded_ambient_audio_prompt(
        "Smooth dolly push-in, 35mm cinema lens on rainy harbor pier, continuous footsteps",
        visual_style="live_action_realism",
    )
    grounded_lower = grounded_prompt.lower()
    if "rainy harbor pier" not in grounded_lower:
        raise AssertionError(f"Grounded ambient prompt lost scene setting: {grounded_prompt!r}")
    for stripped_term in ("dolly", "35mm", "footsteps"):
        if stripped_term in grounded_lower:
            raise AssertionError(
                f"Grounded ambient prompt failed to strip '{stripped_term}': {grounded_prompt!r}"
            )
    mmaudio_compiled = compiler.compile_mmaudio_v2a(
        video_filename="synced_24fps.mp4",
        duration_sec=3.0,
        prompt=grounded_prompt,
    )
    if int(mmaudio_compiled.graph["1"]["inputs"]["force_rate"]) != MMAUDIO_SYNC_FPS:
        raise AssertionError(
            f"MMAudio VHS_LoadVideo force_rate expected {MMAUDIO_SYNC_FPS}, "
            f"got {mmaudio_compiled.graph['1']['inputs']['force_rate']!r}"
        )
    if float(mmaudio_compiled.graph["4"]["inputs"]["cfg"]) != DEFAULT_AUDIO_CFG:
        raise AssertionError(
            f"MMAudio sampler cfg expected {DEFAULT_AUDIO_CFG}, "
            f"got {mmaudio_compiled.graph['4']['inputs']['cfg']!r}"
        )

    unaligned_shot = {
        "id": "smoke_unaligned",
        "preset_id": "dolly_push_in",
        "prompt": "Unaligned dimension and frame test",
        "negative_prompt": "",
        "params": {"width": 835, "height": 485, "frame_count": 50, "fps": 16},
    }
    unaligned = compiler.compile_i2v(
        shot=unaligned_shot,
        preset=preset,
        tier="tier_mid_12g",
        seed=7,
        start_frame_name="unaligned.png",
    )
    expected_w = snap_to_stride(835, 16)
    expected_h = snap_to_stride(485, 16)
    expected_frames = clamp_wan_frame_count(50)
    if (unaligned.resolved_params["width"], unaligned.resolved_params["height"]) != (
        expected_w,
        expected_h,
    ):
        raise AssertionError(f"Stride snapping mismatch: {unaligned.resolved_params}")
    if unaligned.resolved_params["frame_count"] != expected_frames:
        raise AssertionError(f"4k+1 clamping mismatch: {unaligned.resolved_params['frame_count']}")

    return {
        "preset_id": "dolly_push_in",
        "templates_validated": disk_templates,
        "workflow_template_count": len(disk_templates),
        "tiers": per_tier_results,
        "std_full_cfg_moe_verified": {
            "steps": std_full_cfg.resolved_params["steps"],
            "moe_split_step": std_full_cfg.resolved_params["moe_split_step"],
            "cfg": std_full_cfg.resolved_params["cfg"],
            "workflow_hash": std_full_cfg.workflow_hash,
        },
        "visual_styles_verified": style_results,
        "mmaudio_sync_defaults": {
            "input_fps": MMAUDIO_SYNC_FPS,
            "cfg": DEFAULT_AUDIO_CFG,
            "grounded_prompt_verified": True,
            "workflow_hash": mmaudio_compiled.workflow_hash,
        },
        "unaligned_snap_verified": {
            "input": {"width": 835, "height": 485, "frame_count": 50},
            "output": {
                "width": unaligned.resolved_params["width"],
                "height": unaligned.resolved_params["height"],
                "frame_count": unaligned.resolved_params["frame_count"],
            },
        },
    }


async def run_workflow_compiler_check() -> dict[str, Any]:
    """Check 2: compile dolly_push_in across all 4 tiers and verify compiler invariants."""
    presets = await asyncio.to_thread(load_presets_registry, REPO_ROOT / "registry")
    if "dolly_push_in" not in presets:
        raise AssertionError("Preset 'dolly_push_in' is missing from registry/presets.json")
    preset = presets["dolly_push_in"]
    return await asyncio.to_thread(
        _compile_all_tiers_sync,
        REPO_ROOT / "engine" / "workflows",
        preset,
    )


def _build_minimal_safetensors_bytes() -> bytes:
    """Create a valid minimal .safetensors payload for deterministic Range/SHA-256 tests."""
    payload = bytes((i * 37 + 13) % 256 for i in range(512))
    header_obj = {
        "__metadata__": {"format": "pt", "purpose": "rigslate_smoke_fixture"},
        "smoke_weight": {
            "dtype": "F16",
            "shape": [16, 16],
            "data_offsets": [0, len(payload)],
        },
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + payload


def _validate_safetensors_header_prefix(data: bytes) -> dict[str, Any]:
    """Validate that downloaded bytes begin with a genuine safetensors header."""
    if len(data) < 16:
        raise AssertionError(f"Safetensors probe payload too short: {len(data)} bytes")
    header_len = int(struct.unpack("<Q", data[:8])[0])
    if header_len <= 2 or header_len > 100 * 1024 * 1024:
        raise AssertionError(f"Invalid safetensors header length: {header_len}")
    header_slice = data[8 : min(len(data), 8 + header_len)]
    header_text = header_slice.decode("utf-8", errors="strict")
    if not header_text.lstrip().startswith("{"):
        raise AssertionError("Safetensors header does not begin with a JSON object")
    if not any(token in header_text for token in ('"dtype"', '"shape"', '"__metadata__"')):
        raise AssertionError("Safetensors header prefix lacks expected tensor metadata keys")
    return {
        "header_length_bytes": header_len,
        "inspected_prefix_bytes": len(header_slice),
    }


class _RangeFixtureServer:
    """Ephemeral loopback HTTP server supporting HTTP Range requests for resume tests."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.range_requests_seen = 0

    def start(self) -> str:
        parent = self
        data = self._payload

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                _ = (format, args)

            def do_GET(self) -> None:
                range_header = self.headers.get("Range")
                total = len(data)
                if range_header and range_header.startswith("bytes="):
                    parent.range_requests_seen += 1
                    spec = range_header[len("bytes=") :].strip()
                    start_str, _, end_str = spec.partition("-")
                    start = int(start_str) if start_str else 0
                    end = int(end_str) if end_str else total - 1
                    end = min(end, total - 1)
                    if start < 0 or start > end or start >= total:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.end_headers()
                        return
                    chunk = data[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total))
                self.end_headers()
                self.wfile.write(data)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host_raw, port = self._server.server_address[:2]
        host = host_raw.decode("ascii") if isinstance(host_raw, bytes) else str(host_raw)
        return f"http://{host}:{int(port)}/smoke_fixture.safetensors"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def _write_bytes_sync(path: Path, data: bytes, *, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "ab" if append else "wb"
    with path.open(mode) as handle:
        handle.write(data)


def _unlink_quietly_sync(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


async def _resumable_range_download(
    *,
    client: httpx.AsyncClient,
    url: str,
    dest_path: Path,
    expected_sha256: str,
) -> dict[str, Any]:
    """Resume a .part file via HTTP Range, verify SHA-256, and atomically commit or reject."""
    part_path = dest_path.with_name(f"{dest_path.name}.part")
    existing_size = await asyncio.to_thread(
        lambda: part_path.stat().st_size if part_path.is_file() else 0
    )

    headers: dict[str, str] = {}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    response = await client.get(url, headers=headers, follow_redirects=True)
    if existing_size > 0 and response.status_code == 206:
        await asyncio.to_thread(_write_bytes_sync, part_path, response.content, append=True)
        resumed = True
    elif response.status_code == 200:
        await asyncio.to_thread(_write_bytes_sync, part_path, response.content, append=False)
        resumed = False
    else:
        raise AssertionError(f"Unexpected HTTP status {response.status_code} downloading {url}")

    actual_sha256 = await compute_sha256(part_path)
    if actual_sha256.lower() != expected_sha256.lower():
        await asyncio.to_thread(_unlink_quietly_sync, part_path)
        raise ModelIntegrityError(
            f"SHA-256 mismatch for {dest_path.name}: expected {expected_sha256}, "
            f"got {actual_sha256}",
            diagnostic_detail=f"expected={expected_sha256} actual={actual_sha256}",
        )

    await asyncio.to_thread(os.replace, part_path, dest_path)
    final_size = await asyncio.to_thread(lambda: dest_path.stat().st_size)
    return {
        "resumed_from_bytes": existing_size,
        "used_http_range": resumed,
        "final_size_bytes": final_size,
        "sha256": actual_sha256,
    }


def _validate_models_registry_sync(
    registry_path: Path,
    cache_dir: Path,
) -> tuple[int, list[str], dict[str, Any]]:
    registry = ModelRegistry(registry_path)
    entries = registry.list_entries()
    if len(entries) < MIN_EXPECTED_REGISTRY_MODELS:
        raise AssertionError(
            f"Expected at least {MIN_EXPECTED_REGISTRY_MODELS} models in registry/models.json, "
            f"found {len(entries)}"
        )

    entries_by_id = {item.model_id: item for item in entries}
    for entry in entries:
        if entry.requires_auth is not False:
            raise AssertionError(f"Registry model {entry.model_id} violates ungated policy")
        if Path(entry.filename).suffix.lower() not in {".safetensors", ".gguf"}:
            raise AssertionError(
                f"Registry model {entry.model_id} uses disallowed extension: {entry.filename}"
            )
        validate_weight_filename(entry.filename)
        validate_download_url(entry.download_url)

    missing_required = [mid for mid in REQUIRED_CATALOG_MODEL_IDS if mid not in entries_by_id]
    if missing_required:
        raise AssertionError(
            f"registry/models.json missing required catalog models: {missing_required}"
        )

    upscaler_entry = entries_by_id[LTX_UPSCALER_MODEL_ID]
    if upscaler_entry.target_subdir != "latent_upscale_models":
        raise AssertionError(
            f"{LTX_UPSCALER_MODEL_ID} target_subdir expected 'latent_upscale_models', "
            f"got {upscaler_entry.target_subdir!r}"
        )
    realvis_entry = entries_by_id[STARTFRAME_REALVISXL_MODEL_ID]
    if realvis_entry.target_subdir != "checkpoints":
        raise AssertionError(
            f"{STARTFRAME_REALVISXL_MODEL_ID} target_subdir expected 'checkpoints', "
            f"got {realvis_entry.target_subdir!r}"
        )

    for required_subdir in ("latent_upscale_models", "mmaudio"):
        if required_subdir not in MODEL_TARGET_SUBDIRS:
            raise AssertionError(
                f"MODEL_TARGET_SUBDIRS missing '{required_subdir}': {MODEL_TARGET_SUBDIRS}"
            )
        if required_subdir not in MODEL_CACHE_SUBDIRS:
            raise AssertionError(
                f"MODEL_CACHE_SUBDIRS missing '{required_subdir}': {MODEL_CACHE_SUBDIRS}"
            )

    yaml_probe_path = cache_dir / "artifacts" / "smoke_extra_model_paths.yaml"
    try:
        write_extra_model_paths_yaml(cache_dir / "models", yaml_probe_path)
        parsed_yaml = yaml.safe_load(yaml_probe_path.read_text(encoding="utf-8"))
        rigslate_paths = parsed_yaml.get("rigslate", {}) if isinstance(parsed_yaml, dict) else {}
        if rigslate_paths.get("latent_upscale_models") != "latent_upscale_models":
            raise AssertionError(
                f"extra_model_paths.yaml missing latent_upscale_models mapping: {rigslate_paths!r}"
            )
        if rigslate_paths.get("mmaudio") != "mmaudio":
            raise AssertionError(
                f"extra_model_paths.yaml missing mmaudio mapping: {rigslate_paths!r}"
            )
    finally:
        _unlink_quietly_sync(yaml_probe_path)

    nodes_manifest_path = REPO_ROOT / "engine" / "nodes_manifest.json"
    nodes_manifest = json.loads(nodes_manifest_path.read_text(encoding="utf-8"))
    manifest_workflows = nodes_manifest.get("workflows", {})
    disk_workflows = {path.name for path in (REPO_ROOT / "engine" / "workflows").glob("*.json")}
    if len(manifest_workflows) < MIN_EXPECTED_WORKFLOW_TEMPLATES:
        raise AssertionError(
            f"Expected at least {MIN_EXPECTED_WORKFLOW_TEMPLATES} workflows in "
            f"engine/nodes_manifest.json, found {len(manifest_workflows)}"
        )
    if set(manifest_workflows.keys()) != disk_workflows:
        raise AssertionError(
            "engine/nodes_manifest.json workflows mismatch disk templates: "
            f"manifest={sorted(manifest_workflows.keys())}, disk={sorted(disk_workflows)}"
        )

    packs = registry.list_starter_packs()
    if {pack.tier_id for pack in packs} != set(ALL_TIERS):
        raise AssertionError("registry/models.json must define all 4 hardware starter packs")
    for pack in packs:
        expected_sum = sum(entries_by_id[mid].size_bytes for mid in pack.model_ids)
        if pack.total_size_bytes != expected_sum:
            raise AssertionError(
                f"Starter pack {pack.tier_id} total_size_bytes mismatch: "
                f"{pack.total_size_bytes} != {expected_sum}"
            )

    # Confirm gated model entries are rejected by ModelRegistry policy enforcement.
    gated_rejected = False
    try:
        ModelRegistry.from_dict(
            {
                "models": [
                    {
                        "model_id": "gated_test_model",
                        "name": "Gated Test",
                        "kind": "dit",
                        "repo_id": "example/gated",
                        "filename": "gated.safetensors",
                        "target_subdir": "diffusion_models",
                        "download_url": "https://huggingface.co/example/gated/resolve/main/gated.safetensors",
                        "size_bytes": 1024,
                        "sha256": "a" * 64,
                        "license": "Apache-2.0",
                        "requires_auth": True,
                    }
                ]
            }
        )
    except ModelIntegrityError:
        gated_rejected = True
    if not gated_rejected:
        raise AssertionError("ModelRegistry failed to reject requires_auth=True model entry")

    combo_check = _verify_combo_parser_v3_sync()

    candidate_urls: list[str] = []
    for candidate_id in HF_PROBE_CANDIDATE_IDS:
        candidate = entries_by_id.get(candidate_id)
        if candidate is not None and candidate.filename.endswith(".safetensors"):
            candidate_urls.append(candidate.download_url)
    catalog_meta = {
        "latent_upscale_models_configured": True,
        "manifest_workflow_count": len(manifest_workflows),
        "required_catalog_models_verified": list(REQUIRED_CATALOG_MODEL_IDS),
        **combo_check,
    }
    return len(entries), candidate_urls, catalog_meta


async def _run_real_hf_range_probe(
    *,
    cache_dir: Path,
    candidate_urls: list[str],
) -> dict[str, Any]:
    """Verify ungated Hugging Face HTTP Range .part resume and safetensors header integrity."""
    downloads_dir = cache_dir / "downloads"
    target_path = downloads_dir / "hf_ungated_header_probe.safetensors"
    part_path = target_path.with_name(f"{target_path.name}.part")
    errors: list[str] = []

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        for url in candidate_urls:
            validate_download_url(url)
            try:
                await asyncio.to_thread(_unlink_quietly_sync, part_path)
                resp1 = await client.get(
                    url,
                    headers={"Range": f"bytes=0-{HF_PROBE_FIRST_CHUNK_END}"},
                )
                if resp1.status_code != 206:
                    errors.append(f"{url}: chunk 1 returned HTTP {resp1.status_code}")
                    continue
                await asyncio.to_thread(_write_bytes_sync, part_path, resp1.content, append=False)

                resume_offset = len(resp1.content)
                resp2 = await client.get(
                    url,
                    headers={"Range": f"bytes={resume_offset}-{HF_PROBE_TOTAL_END}"},
                )
                if resp2.status_code != 206:
                    errors.append(f"{url}: chunk 2 returned HTTP {resp2.status_code}")
                    continue
                await asyncio.to_thread(_write_bytes_sync, part_path, resp2.content, append=True)

                combined_bytes = await asyncio.to_thread(part_path.read_bytes)
                header_info = _validate_safetensors_header_prefix(combined_bytes)

                ref_resp = await client.get(
                    url,
                    headers={"Range": f"bytes=0-{HF_PROBE_TOTAL_END}"},
                )
                if ref_resp.status_code != 206:
                    errors.append(f"{url}: reference range returned HTTP {ref_resp.status_code}")
                    continue

                expected_sha = hashlib.sha256(ref_resp.content).hexdigest()
                resumed_sha = await compute_sha256(part_path)
                if resumed_sha != expected_sha:
                    raise ModelIntegrityError(
                        f"Resumed Hugging Face range digest mismatch: {resumed_sha} != "
                        f"{expected_sha}"
                    )

                await asyncio.to_thread(os.replace, part_path, target_path)
                return {
                    "status": "verified",
                    "source_url": url,
                    "chunk_1_bytes": len(resp1.content),
                    "chunk_2_bytes": len(resp2.content),
                    "total_bytes": len(combined_bytes),
                    "sha256": resumed_sha,
                    "cached_path": str(target_path),
                    **header_info,
                }
            except (httpx.HTTPError, OSError, AssertionError, ModelIntegrityError) as exc:
                errors.append(f"{url}: {exc}")
                await asyncio.to_thread(_unlink_quietly_sync, part_path)

    raise AssertionError(
        "Failed ungated Hugging Face Range resume verification across all candidate URLs: "
        + "; ".join(errors)
    )


async def run_model_downloader_check(
    cache_dir: Path,
    *,
    hf_probe_url: str | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Check 3: enforce ungated/safe-weight policy, HTTP Range .part resume, and SHA-256 check."""
    registry_path = REPO_ROOT / "registry" / "models.json"
    registry_count, candidate_urls, catalog_meta = await asyncio.to_thread(
        _validate_models_registry_sync,
        registry_path,
        cache_dir,
    )

    rejected_pickles: list[str] = []
    for bad_name in FORBIDDEN_PICKLE_SAMPLES:
        try:
            validate_weight_filename(bad_name)
        except ModelIntegrityError:
            rejected_pickles.append(bad_name)
        else:
            raise AssertionError(f"Unsafe weight filename was not rejected: {bad_name}")

    for traversal_name in ("../evil.safetensors", "nested/weight.safetensors"):
        try:
            validate_weight_filename(traversal_name)
        except PathSecurityError:
            pass
        else:
            raise AssertionError(f"Traversal weight filename was not rejected: {traversal_name}")

    fixture_bytes = _build_minimal_safetensors_bytes()
    fixture_header = _validate_safetensors_header_prefix(fixture_bytes)
    fixture_sha256 = hashlib.sha256(fixture_bytes).hexdigest()

    downloads_dir = cache_dir / "downloads"
    local_dest = downloads_dir / "smoke_resume_verified.safetensors"
    local_part = local_dest.with_name(f"{local_dest.name}.part")
    await asyncio.to_thread(_unlink_quietly_sync, local_dest)
    await asyncio.to_thread(_unlink_quietly_sync, local_part)

    half_len = len(fixture_bytes) // 2
    await asyncio.to_thread(_write_bytes_sync, local_part, fixture_bytes[:half_len], append=False)

    server = _RangeFixtureServer(fixture_bytes)
    fixture_url = await asyncio.to_thread(server.start)
    try:
        async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
            resume_stats = await _resumable_range_download(
                client=client,
                url=fixture_url,
                dest_path=local_dest,
                expected_sha256=fixture_sha256,
            )
            if not resume_stats["used_http_range"] or server.range_requests_seen < 1:
                raise AssertionError("Expected HTTP 206 Range resume on pre-populated .part file")
            if await asyncio.to_thread(local_part.exists):
                raise AssertionError("Temporary .part file was not cleaned up after atomic rename")
            if await compute_sha256(local_dest) != fixture_sha256:
                raise AssertionError("Committed local safetensors file failed SHA-256 verification")

            bad_dest = downloads_dir / "smoke_bad_checksum.safetensors"
            bad_part = bad_dest.with_name(f"{bad_dest.name}.part")
            await asyncio.to_thread(_unlink_quietly_sync, bad_dest)
            await asyncio.to_thread(_unlink_quietly_sync, bad_part)
            mismatch_rejected = False
            try:
                await _resumable_range_download(
                    client=client,
                    url=fixture_url,
                    dest_path=bad_dest,
                    expected_sha256="0" * 64,
                )
            except ModelIntegrityError:
                mismatch_rejected = True
            if not mismatch_rejected:
                raise AssertionError("Corrupt SHA-256 download did not raise ModelIntegrityError")
            if await asyncio.to_thread(bad_dest.exists) or await asyncio.to_thread(bad_part.exists):
                raise AssertionError("Checksum mismatch left behind corrupt target or .part file")
    finally:
        await asyncio.to_thread(server.stop)

    if offline:
        hf_probe_result: dict[str, Any] = {"status": "skipped_offline"}
    else:
        probe_urls = [hf_probe_url] if hf_probe_url else candidate_urls
        hf_probe_result = await _run_real_hf_range_probe(
            cache_dir=cache_dir,
            candidate_urls=probe_urls,
        )

    return {
        "registry_models_verified": registry_count,
        "all_requires_auth_false": True,
        "gated_entry_rejected": True,
        "pickle_extensions_rejected": rejected_pickles,
        "local_range_resume": {
            **resume_stats,
            **fixture_header,
            "checksum_mismatch_rejected": True,
        },
        "huggingface_ungated_probe": hf_probe_result,
        **catalog_meta,
    }


def _run_cuda_workload_and_oom_sync(
    gpu: GpuEnvironment,
    torch_mod: Any,
) -> dict[str, Any]:
    """Execute diffusion-shaped CUDA workload, real OOM catch, purge, and fallback checks."""
    device = torch_mod.device("cuda:0")
    dtype = torch_mod.bfloat16 if gpu.bf16_supported else torch_mod.float16
    dtype_label = "bfloat16" if gpu.bf16_supported else "float16"

    gc.collect()
    torch_mod.cuda.synchronize(device)
    torch_mod.cuda.empty_cache()
    torch_mod.cuda.reset_peak_memory_stats(device)

    baseline_alloc_mb = round(torch_mod.cuda.memory_allocated(device) / (1024**2), 2)
    baseline_reserved_mb = round(torch_mod.cuda.memory_reserved(device) / (1024**2), 2)
    free_before_bytes, total_bytes = torch_mod.cuda.mem_get_info(device)

    width, height = resolve_dimensions("16:9", gpu.detected_tier)
    frame_count = clamp_wan_frame_count(81)
    t_lat = (frame_count - 1) // 4 + 1
    h_lat = height // 8
    w_lat = width // 8

    # Keep attention sequence length bounded so the workload scales safely across 8 GB to 96 GB.
    token_dim = 512 if gpu.vram_total_mb >= 16000 else 256
    num_heads = 8
    head_dim = token_dim // num_heads
    seq_len = min(1024, t_lat * 32)
    steps = 6

    workload_start = time.monotonic()
    with torch_mod.no_grad():
        latents = torch_mod.randn((1, 16, t_lat, h_lat, w_lat), device=device, dtype=dtype)
        temporal_kernel = torch_mod.randn((16, 16, 3, 3, 3), device=device, dtype=dtype) * 0.02
        proj_qkv = torch_mod.randn((token_dim, token_dim * 3), device=device, dtype=dtype) * 0.02
        proj_out = torch_mod.randn((token_dim, token_dim), device=device, dtype=dtype) * 0.02
        tokens = torch_mod.randn((1, seq_len, token_dim), device=device, dtype=dtype)

        for step_idx in range(steps):
            sigma = 1.0 - (step_idx / float(steps))
            conv_delta = torch_mod.nn.functional.conv3d(latents, temporal_kernel, padding=1)
            qkv = tokens @ proj_qkv
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(1, seq_len, num_heads, head_dim).transpose(1, 2)
            k = k.view(1, seq_len, num_heads, head_dim).transpose(1, 2)
            v = v.view(1, seq_len, num_heads, head_dim).transpose(1, 2)
            attn = torch_mod.nn.functional.scaled_dot_product_attention(q, k, v)
            attn_flat = attn.transpose(1, 2).contiguous().view(1, seq_len, token_dim)
            tokens = tokens + 0.05 * (attn_flat @ proj_out)
            latents = latents - (0.05 * sigma) * conv_delta

        torch_mod.cuda.synchronize(device)
        finite_latents = bool(torch_mod.isfinite(latents).all().item())
        finite_tokens = bool(torch_mod.isfinite(tokens).all().item())
        peak_alloc_mb = round(torch_mod.cuda.max_memory_allocated(device) / (1024**2), 2)

        del latents, temporal_kernel, proj_qkv, proj_out, tokens
        del conv_delta, qkv, q, k, v, attn, attn_flat

    workload_ms = round((time.monotonic() - workload_start) * 1000.0)
    if not (finite_latents and finite_tokens):
        raise AssertionError("CUDA diffusion tensor workload produced non-finite values")
    if peak_alloc_mb <= baseline_alloc_mb:
        raise AssertionError(
            f"Expected measurable CUDA allocation above baseline ({baseline_alloc_mb} MiB), "
            f"got peak {peak_alloc_mb} MiB"
        )

    gc.collect()
    torch_mod.cuda.empty_cache()
    torch_mod.cuda.synchronize(device)

    # Request 1.5x total device VRAM in one contiguous tensor to trigger a deterministic CUDA OOM
    # inside PyTorch's allocator without fragmenting or destabilizing the GPU context.
    oom_target_bytes = int(total_bytes * 1.5)
    oom_elements = max(1, oom_target_bytes // 2)
    oom_caught = False
    oom_error_type = ""
    oom_error_excerpt = ""

    oom_exc_class = getattr(torch_mod.cuda, "OutOfMemoryError", RuntimeError)
    try:
        _ = torch_mod.empty((oom_elements,), dtype=torch_mod.float16, device=device)
    except (oom_exc_class, RuntimeError) as exc:
        msg = str(exc)
        if not (isinstance(exc, oom_exc_class) or "out of memory" in msg.lower()):
            raise
        oom_caught = True
        oom_error_type = type(exc).__name__
        oom_error_excerpt = msg.splitlines()[0][:200]

    if not oom_caught:
        raise AssertionError("Over-capacity CUDA allocation unexpectedly succeeded without OOM")

    gc.collect()
    torch_mod.cuda.empty_cache()
    if hasattr(torch_mod.cuda, "ipc_collect"):
        torch_mod.cuda.ipc_collect()
    torch_mod.cuda.synchronize(device)

    post_alloc_mb = round(torch_mod.cuda.memory_allocated(device) / (1024**2), 2)
    post_reserved_mb = round(torch_mod.cuda.memory_reserved(device) / (1024**2), 2)
    free_after_bytes, _ = torch_mod.cuda.mem_get_info(device)

    alloc_delta_mb = round(abs(post_alloc_mb - baseline_alloc_mb), 2)
    reserved_delta_mb = round(max(0.0, post_reserved_mb - baseline_reserved_mb), 2)
    if alloc_delta_mb > POST_PURGE_ALLOCATED_TOLERANCE_MB:
        raise AssertionError(
            f"Post-purge allocated VRAM exceeded tolerance: delta={alloc_delta_mb} MiB "
            f"(limit {POST_PURGE_ALLOCATED_TOLERANCE_MB} MiB)"
        )
    if reserved_delta_mb > POST_PURGE_RESERVED_TOLERANCE_MB:
        raise AssertionError(
            f"Post-purge reserved VRAM exceeded tolerance: delta={reserved_delta_mb} MiB "
            f"(limit {POST_PURGE_RESERVED_TOLERANCE_MB} MiB)"
        )

    fallback_matrix: dict[str, Any] = {}
    for tier in ALL_TIERS:
        tier_w, tier_h = resolve_dimensions("16:9", tier)
        fb = compute_oom_fallback(tier, tier_w, tier_h)
        if fb.get("tiled_vae_decode") is not True or fb.get("tiled_vae_encode") is not False:
            raise AssertionError(
                f"OOM fallback for {tier} must enforce decode-only tiled VAE: {fb}"
            )
        fb_w = int(fb["width"])
        fb_h = int(fb["height"])
        if fb_w % 16 != 0 or fb_h % 16 != 0:
            raise AssertionError(f"OOM fallback dimensions for {tier} are not 16px aligned: {fb}")
        fallback_matrix[tier] = fb

    return {
        "dtype": dtype_label,
        "latent_shape": [1, 16, t_lat, h_lat, w_lat],
        "attention_shape": [1, seq_len, token_dim],
        "denoising_steps": steps,
        "workload_duration_ms": workload_ms,
        "baseline_allocated_mb": baseline_alloc_mb,
        "baseline_reserved_mb": baseline_reserved_mb,
        "peak_allocated_mb": peak_alloc_mb,
        "post_purge_allocated_mb": post_alloc_mb,
        "post_purge_reserved_mb": post_reserved_mb,
        "allocated_delta_mb": alloc_delta_mb,
        "reserved_delta_mb": reserved_delta_mb,
        "free_vram_before_mb": round(free_before_bytes / (1024**2), 1),
        "free_vram_after_mb": round(free_after_bytes / (1024**2), 1),
        "oom_caught": oom_caught,
        "oom_error_type": oom_error_type,
        "oom_error_excerpt": oom_error_excerpt,
        "detected_tier_fallback": fallback_matrix[gpu.detected_tier],
        "all_tier_fallbacks": fallback_matrix,
    }


async def run_cuda_tensor_and_vram_guard_check(
    gpu: GpuEnvironment,
    torch_mod: Any,
) -> dict[str, Any]:
    """Check 4: run CUDA FP16/BF16 workload, OOM recovery, and VRAM guard validation."""
    return await asyncio.to_thread(_run_cuda_workload_and_oom_sync, gpu, torch_mod)


def _cubic_ease_in_out(t: float) -> float:
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def _render_dolly_push_in_frames_cuda(
    *,
    torch_mod: Any,
    width: int,
    height: int,
    frame_count: int,
) -> list[bytes]:
    """Synthesize a 3D-projected camera dolly push-in sequence directly on CUDA."""
    device = torch_mod.device("cuda:0")
    aspect = width / float(height)
    xs = torch_mod.linspace(-aspect, aspect, width, device=device, dtype=torch_mod.float32)
    ys = torch_mod.linspace(1.0, -1.0, height, device=device, dtype=torch_mod.float32)
    grid_y, grid_x = torch_mod.meshgrid(ys, xs, indexing="ij")

    radial = torch_mod.sqrt((grid_x * 0.7) ** 2 + (grid_y - 0.12) ** 2)
    bg_r = torch_mod.clamp(42.0 + 78.0 * torch_mod.exp(-radial * 1.4), 18.0, 255.0)
    bg_g = torch_mod.clamp(38.0 + 52.0 * torch_mod.exp(-radial * 1.5), 18.0, 255.0)
    bg_b = torch_mod.clamp(48.0 + 36.0 * torch_mod.exp(-radial * 1.8), 22.0, 255.0)

    focal = 1.65
    floor_mask = grid_y < -0.05
    floor_y = torch_mod.where(floor_mask, -grid_y, torch_mod.ones_like(grid_y))
    frames_rgb: list[bytes] = []

    with torch_mod.no_grad():
        for idx in range(frame_count):
            t = idx / float(max(1, frame_count - 1))
            eased = _cubic_ease_in_out(t)
            # Matches dolly_push_in trajectory_template: camera moves from z=3.0 toward z=1.8.
            z_cam = 3.0 - 1.2 * eased

            r = bg_r.clone()
            g = bg_g.clone()
            b = bg_b.clone()

            ray_t = (0.85 * focal) / torch_mod.clamp(floor_y, min=0.05)
            world_z = z_cam - ray_t
            world_x = (grid_x * ray_t) / focal
            grid_line_x = torch_mod.abs(torch_mod.sin(world_x * math.pi * 1.6)) < 0.06
            grid_line_z = torch_mod.abs(torch_mod.sin(world_z * math.pi * 1.6)) < 0.06
            grid_lines = floor_mask & (grid_line_x | grid_line_z)
            depth_fade = torch_mod.exp(-ray_t * 0.14)
            r = torch_mod.where(floor_mask, r * 0.72 + 20.0 * depth_fade, r)
            g = torch_mod.where(floor_mask, g * 0.74 + 26.0 * depth_fade, g)
            b = torch_mod.where(floor_mask, b * 0.80 + 38.0 * depth_fade, b)
            r = torch_mod.where(grid_lines, r + 95.0 * depth_fade, r)
            g = torch_mod.where(grid_lines, g + 110.0 * depth_fade, g)
            b = torch_mod.where(grid_lines, b + 135.0 * depth_fade, b)

            rail_scale = focal / max(0.4, z_cam - 0.9)
            rail_x = grid_x / rail_scale
            rail_y = grid_y / rail_scale
            rails_mask = (torch_mod.abs(torch_mod.abs(rail_x) - 0.72) < 0.035) & (
                torch_mod.abs(rail_y) < 0.42
            )
            r = torch_mod.where(rails_mask, torch_mod.full_like(r, 74.0), r)
            g = torch_mod.where(rails_mask, torch_mod.full_like(g, 168.0), g)
            b = torch_mod.where(rails_mask, torch_mod.full_like(b, 212.0), b)

            subj_scale = focal / z_cam
            sx = grid_x / subj_scale
            sy = grid_y / subj_scale
            outer_box = (torch_mod.abs(sx) < 0.46) & (torch_mod.abs(sy) < 0.30)
            inner_box = (torch_mod.abs(sx) < 0.41) & (torch_mod.abs(sy) < 0.25)
            border_box = outer_box & (~inner_box)
            stripe_band = (
                inner_box & (sy > 0.14) & (torch_mod.sin((sx * 16.0) + (t * 6.28318)) > 0.0)
            )
            reticle = inner_box & (
                ((torch_mod.abs(sx) < 0.008) & (torch_mod.abs(sy) < 0.08))
                | ((torch_mod.abs(sy) < 0.008) & (torch_mod.abs(sx) < 0.08))
            )

            r = torch_mod.where(inner_box, 36.0 + 48.0 * (sx + 0.5), r)
            g = torch_mod.where(inner_box, 44.0 + 58.0 * (sy + 0.5), g)
            b = torch_mod.where(inner_box, 58.0 + 68.0 * (0.5 - sx), b)
            r = torch_mod.where(border_box, torch_mod.full_like(r, 232.0), r)
            g = torch_mod.where(border_box, torch_mod.full_like(g, 178.0), g)
            b = torch_mod.where(border_box, torch_mod.full_like(b, 76.0), b)
            r = torch_mod.where(stripe_band, torch_mod.full_like(r, 236.0), r)
            g = torch_mod.where(stripe_band, torch_mod.full_like(g, 238.0), g)
            b = torch_mod.where(stripe_band, torch_mod.full_like(b, 242.0), b)
            r = torch_mod.where(reticle, torch_mod.full_like(r, 245.0), r)
            g = torch_mod.where(reticle, torch_mod.full_like(g, 198.0), g)
            b = torch_mod.where(reticle, torch_mod.full_like(b, 92.0), b)

            rgb = (
                torch_mod.stack((r, g, b), dim=-1)
                .clamp(0.0, 255.0)
                .to(dtype=torch_mod.uint8)
                .contiguous()
            )
            frames_rgb.append(bytes(rgb.cpu().numpy().tobytes()))

    torch_mod.cuda.synchronize(device)
    del xs, ys, grid_x, grid_y, radial, bg_r, bg_g, bg_b, floor_mask, floor_y
    gc.collect()
    torch_mod.cuda.empty_cache()
    return frames_rgb


def _verify_mp4_faststart_sync(mp4_path: Path) -> dict[str, Any]:
    """Scan top-level ISO BMFF boxes and verify moov appears before mdat (+faststart)."""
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

    if moov_offset is None or mdat_offset is None:
        raise AssertionError(f"MP4 missing required boxes (moov={moov_offset}, mdat={mdat_offset})")
    if moov_offset >= mdat_offset:
        raise AssertionError(
            f"MP4 is not +faststart aligned: moov at {moov_offset} >= mdat at {mdat_offset}"
        )
    return {
        "moov_offset": moov_offset,
        "mdat_offset": mdat_offset,
        "faststart_verified": True,
    }


async def _ffprobe_all_streams(mp4_path: Path) -> dict[str, Any]:
    ffprobe_bin = find_ffprobe()
    if ffprobe_bin is None:
        raise AssertionError("ffprobe binary was not found on PATH")

    proc = await asyncio.create_subprocess_exec(
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(mp4_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_bytes, stderr_bytes = await proc.communicate()
    if proc.returncode != 0:
        raise AssertionError(
            f"ffprobe failed (exit {proc.returncode}): "
            f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
        )
    parsed = json.loads(stdout_bytes.decode("utf-8", errors="replace"))
    raw_streams = parsed.get("streams", [])
    video_streams = [
        item for item in raw_streams if isinstance(item, dict) and item.get("codec_type") == "video"
    ]
    audio_streams = [
        item for item in raw_streams if isinstance(item, dict) and item.get("codec_type") == "audio"
    ]
    return {
        "video_streams": video_streams,
        "audio_streams": audio_streams,
        "format": parsed.get("format", {}),
    }


async def _ffprobe_video_stream(mp4_path: Path) -> dict[str, Any]:
    probed = await _ffprobe_all_streams(mp4_path)
    video_streams = probed["video_streams"]
    if not video_streams:
        raise AssertionError("Encoded MP4 contains no video stream")
    return {"video_stream": video_streams[0], "format": probed["format"]}


async def _measure_temporal_motion_delta(
    mp4_path: Path,
    *,
    sample_timestamps: tuple[float, ...] = (0.1, 1.0, 2.0, 2.8),
) -> float:
    """Confirm the rendered dolly sequence animates across sampled timestamps."""
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise AssertionError("ffmpeg binary was not found on PATH")

    sample_frames: list[bytes] = []
    for ts in sample_timestamps:
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            "-v",
            "error",
            "-ss",
            f"{ts:.2f}",
            "-i",
            str(mp4_path),
            "-frames:v",
            "1",
            "-vf",
            "scale=160:90,format=gray",
            "-f",
            "rawvideo",
            "pipe:1",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        raw_gray, _ = await proc.communicate()
        if proc.returncode == 0 and raw_gray:
            sample_frames.append(raw_gray)

    if len(sample_frames) < 2:
        raise AssertionError("Unable to decode multiple sampled frames for motion verification")

    motion_deltas: list[float] = []
    for idx in range(1, len(sample_frames)):
        prev_buf = sample_frames[idx - 1]
        curr_buf = sample_frames[idx]
        pair_len = min(len(prev_buf), len(curr_buf))
        if pair_len > 0:
            diff = sum(abs(curr_buf[i] - prev_buf[i]) for i in range(pair_len)) / float(pair_len)
            motion_deltas.append(round(diff, 2))

    max_delta = max(motion_deltas) if motion_deltas else 0.0
    if max_delta < MIN_TEMPORAL_MOTION_DELTA:
        raise AssertionError(
            f"Dolly sequence appears static across frames: max motion delta {max_delta}"
        )
    return max_delta


def _verify_poster_jpeg_sync(poster_path: Path, expected_size: tuple[int, int]) -> dict[str, Any]:
    with Image.open(poster_path) as img:
        img.load()
        if img.format != "JPEG":
            raise AssertionError(f"Poster format expected JPEG, got {img.format}")
        if img.size != expected_size:
            raise AssertionError(f"Poster size expected {expected_size}, got {img.size}")
        gray_small = img.convert("L").resize((160, 90))
        raw_pixels: Any = (
            gray_small.get_flattened_data()
            if hasattr(gray_small, "get_flattened_data")
            else gray_small.getdata()
        )
        pixels = [int(value) for value in raw_pixels]
        mean_luma = round(sum(pixels) / float(len(pixels)), 2)
        if mean_luma < MIN_NON_BLACK_LUMA:
            raise AssertionError(f"Poster JPEG appears black: mean luma {mean_luma}")
        return {
            "format": img.format,
            "width": img.size[0],
            "height": img.size[1],
            "mean_luma": mean_luma,
            "file_size_bytes": poster_path.stat().st_size,
        }


async def run_video_encode_and_codec_check(
    gpu: GpuEnvironment,
    torch_mod: Any,
    cache_dir: Path,
) -> dict[str, Any]:
    """Check 5: render CUDA dolly push-in MP4, verify codec/faststart/luma, poster, and sidecar."""
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise AssertionError("ffmpeg binary was not found on PATH")

    width, height = resolve_dimensions("16:9", gpu.detected_tier)
    fps = 16
    frame_count = clamp_wan_frame_count(49)

    frames_rgb = await asyncio.to_thread(
        _render_dolly_push_in_frames_cuda,
        torch_mod=torch_mod,
        width=width,
        height=height,
        frame_count=frame_count,
    )

    artifacts_dir = cache_dir / "artifacts"
    raw_mp4 = artifacts_dir / "dolly_push_in_raw.mp4"
    final_mp4 = artifacts_dir / "dolly_push_in_smoke.mp4"
    poster_jpg = artifacts_dir / "dolly_push_in_smoke.jpg"
    sidecar_json = artifacts_dir / "dolly_push_in_smoke.json"

    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        str(raw_mp4),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin is not None
    raw_payload = b"".join(frames_rgb)
    _, stderr_bytes = await proc.communicate(input=raw_payload)
    if proc.returncode != 0 or not await asyncio.to_thread(raw_mp4.is_file):
        raise AssertionError(
            f"FFmpeg raw frame encode failed (exit {proc.returncode}): "
            f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
        )

    await remux_mp4_atomic(raw_mp4, final_mp4)
    await asyncio.to_thread(_unlink_quietly_sync, raw_mp4)

    codec_summary = await validate_video_codec(final_mp4)
    media_probe = await probe_media(final_mp4)
    ffprobe_raw = await _ffprobe_video_stream(final_mp4)
    stream = ffprobe_raw["video_stream"]

    codec_name = str(stream.get("codec_name") or "")
    pix_fmt = str(stream.get("pix_fmt") or "")
    probed_w = int(stream.get("width") or 0)
    probed_h = int(stream.get("height") or 0)
    duration_ms = int(media_probe.get("duration_ms") or 0)

    if codec_name != "h264":
        raise AssertionError(f"Expected codec h264, got {codec_name!r}")
    if pix_fmt != "yuv420p":
        raise AssertionError(f"Expected pix_fmt yuv420p, got {pix_fmt!r}")
    if (probed_w, probed_h) != (width, height):
        raise AssertionError(f"Expected dimensions {width}x{height}, got {probed_w}x{probed_h}")
    if duration_ms < 2000:
        raise AssertionError(f"Encoded duration unexpectedly short: {duration_ms} ms")

    faststart_info = await asyncio.to_thread(_verify_mp4_faststart_sync, final_mp4)

    non_black_info = await verify_video_non_black(final_mp4, min_mean_luma=MIN_NON_BLACK_LUMA)
    if non_black_info.get("non_black") is not True:
        raise AssertionError(
            f"verify_video_non_black rejected rendered dolly MP4: {non_black_info}"
        )
    max_motion_delta = await _measure_temporal_motion_delta(final_mp4)

    await extract_poster_jpeg(final_mp4, poster_jpg)
    poster_info = await asyncio.to_thread(_verify_poster_jpeg_sync, poster_jpg, (width, height))

    mp4_sha256 = await compute_sha256(final_mp4)
    mp4_size_bytes = await asyncio.to_thread(lambda: final_mp4.stat().st_size)

    sidecar_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "preset_id": "dolly_push_in",
        "tier_profile": gpu.detected_tier,
        "gpu_name": gpu.name,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "codec": codec_name,
        "pix_fmt": pix_fmt,
        "duration_ms": duration_ms,
        "mp4_filename": final_mp4.name,
        "poster_filename": poster_jpg.name,
        "sha256": mp4_sha256,
        "file_size_bytes": mp4_size_bytes,
        "generated_at": _utc_now_iso(),
    }
    await write_sidecar_json(sidecar_json, sidecar_payload)

    roundtrip_sidecar = await asyncio.to_thread(
        lambda: json.loads(sidecar_json.read_text(encoding="utf-8"))
    )
    if roundtrip_sidecar.get("sha256") != mp4_sha256:
        raise AssertionError("Sidecar JSON round-trip sha256 mismatch")

    return {
        "mp4_path": str(final_mp4),
        "poster_path": str(poster_jpg),
        "sidecar_path": str(sidecar_json),
        "codec": codec_name,
        "pix_fmt": pix_fmt,
        "width": probed_w,
        "height": probed_h,
        "fps": fps,
        "frame_count": frame_count,
        "duration_ms": duration_ms,
        "file_size_bytes": mp4_size_bytes,
        "sha256": mp4_sha256,
        "codec_validation": codec_summary,
        "faststart": faststart_info,
        "luminance": {
            **non_black_info,
            "max_temporal_motion_delta": max_motion_delta,
        },
        "poster": poster_info,
        "sidecar_verified": True,
    }


@dataclass(frozen=True, slots=True)
class _MixedQueueJobSpec:
    job_index: int
    job_kind: Literal["start_frame", "wan_i2v"]
    tier: HardwareTierId
    seed: int
    prompt: str
    model_preference: Literal["auto", "flux1_schnell", "sdxl_turbo"] = "auto"
    character_ref_filenames: tuple[str, ...] = ()
    identity_weight: float = 0.75
    preset_id: str | None = None


MIXED_10_JOB_SEQUENCE: tuple[_MixedQueueJobSpec, ...] = (
    _MixedQueueJobSpec(
        job_index=1,
        job_kind="start_frame",
        tier="tier_mid_12g",
        seed=4001,
        prompt="Portrait of a weathered lighthouse keeper under sodium harbor lamps, 35mm cinema",
        model_preference="flux1_schnell",
        character_ref_filenames=("keeper_front.png", "keeper_profile.png"),
        identity_weight=0.8,
    ),
    _MixedQueueJobSpec(
        job_index=2,
        job_kind="wan_i2v",
        tier="tier_mid_12g",
        seed=5001,
        prompt="Lighthouse keeper turns slowly toward rolling ocean fog",
        preset_id="dolly_push_in",
    ),
    _MixedQueueJobSpec(
        job_index=3,
        job_kind="start_frame",
        tier="tier_low_8g",
        seed=4002,
        prompt="Rainy neon alleyway reflecting magenta signage on wet asphalt, wide shot",
        model_preference="sdxl_turbo",
    ),
    _MixedQueueJobSpec(
        job_index=4,
        job_kind="wan_i2v",
        tier="tier_low_8g",
        seed=5002,
        prompt="Steam drifts across rain-slicked cobblestones as neon reflections shimmer",
        preset_id="orbit_cw_180",
    ),
    _MixedQueueJobSpec(
        job_index=5,
        job_kind="start_frame",
        tier="tier_mid_12g",
        seed=4003,
        prompt="Close-up of the same lighthouse keeper adjusting brass compass in cabin",
        model_preference="flux1_schnell",
        character_ref_filenames=("keeper_front.png",),
        identity_weight=0.75,
    ),
    _MixedQueueJobSpec(
        job_index=6,
        job_kind="wan_i2v",
        tier="tier_mid_12g",
        seed=5003,
        prompt="Lantern light sways across the wooden chart table as storm wind rises",
        preset_id="crane_up_reveal",
    ),
    _MixedQueueJobSpec(
        job_index=7,
        job_kind="start_frame",
        tier="tier_low_8g",
        seed=4004,
        prompt="Desert observatory dome silhouette against twilight stars, anamorphic frame",
        model_preference="sdxl_turbo",
    ),
    _MixedQueueJobSpec(
        job_index=8,
        job_kind="wan_i2v",
        tier="tier_low_8g",
        seed=5004,
        prompt="Observatory shutter opens steadily while dust motes catch dusk light",
        preset_id="truck_left",
    ),
    _MixedQueueJobSpec(
        job_index=9,
        job_kind="start_frame",
        tier="tier_mid_12g",
        seed=4005,
        prompt="Medium shot of the lighthouse keeper stepping onto windswept stone balcony",
        model_preference="flux1_schnell",
        character_ref_filenames=("keeper_front.png", "keeper_three_quarter.png"),
        identity_weight=0.7,
    ),
    _MixedQueueJobSpec(
        job_index=10,
        job_kind="wan_i2v",
        tier="tier_mid_12g",
        seed=5005,
        prompt="Ocean spray breaks against the lighthouse balcony railing in dramatic motion",
        preset_id="whip_pan_right",
    ),
)


def _compile_mixed_10_job_sequence_sync(
    workflows_dir: Path,
    presets: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    for filename in (
        "startframe_flux_schnell.json",
        "startframe_sdxl_turbo.json",
        "startframe_realvisxl.json",
        "wan22_i2v_gguf.json",
    ):
        template_errors = WorkflowCompiler.validate_template(workflows_dir / filename)
        if template_errors:
            raise AssertionError(
                f"Workflow template {filename} failed validation: {'; '.join(template_errors)}"
            )

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    gc.collect()
    heap_before_bytes, _ = tracemalloc.get_traced_memory()

    compiled_jobs: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    seen_camera_loras: set[str] = set()
    seen_startframe_templates: set[str] = set()
    seen_tiers: set[str] = set()
    prev_signature: str | None = None
    prev_kind: str | None = None

    try:
        compiler = WorkflowCompiler(workflows_dir)
        for job in MIXED_10_JOB_SEQUENCE:
            seen_tiers.add(job.tier)
            if job.job_kind == "start_frame":
                ref_list = (
                    list(job.character_ref_filenames) if job.character_ref_filenames else None
                )
                compiled_a = compiler.compile_start_frame(
                    prompt=job.prompt,
                    negative_prompt="blurry, distorted, low quality, watermark",
                    aspect_ratio="16:9",
                    tier=job.tier,
                    seed=job.seed,
                    character_ref_filenames=ref_list,
                    identity_weight=job.identity_weight,
                    model_preference=job.model_preference,
                )
                compiled_b = compiler.compile_start_frame(
                    prompt=job.prompt,
                    negative_prompt="blurry, distorted, low quality, watermark",
                    aspect_ratio="16:9",
                    tier=job.tier,
                    seed=job.seed,
                    character_ref_filenames=ref_list,
                    identity_weight=job.identity_weight,
                    model_preference=job.model_preference,
                )

                if SHA256_HEX_RE.fullmatch(compiled_a.workflow_hash) is None:
                    raise AssertionError(
                        f"Job {job.job_index} produced invalid workflow_hash: "
                        f"{compiled_a.workflow_hash!r}"
                    )
                if compiled_a.workflow_hash != compiled_b.workflow_hash:
                    raise AssertionError(
                        f"Job {job.job_index} start-frame workflow_hash is non-deterministic"
                    )
                if not compiled_a.model_signature.startswith("startframe:"):
                    raise AssertionError(
                        f"Job {job.job_index} start-frame model_signature must start with "
                        f"'startframe:', got {compiled_a.model_signature!r}"
                    )

                expected_template = (
                    "startframe_sdxl_turbo.json"
                    if job.tier == "tier_low_8g" or job.model_preference == "sdxl_turbo"
                    else "startframe_flux_schnell.json"
                )
                if compiled_a.template_name != expected_template:
                    raise AssertionError(
                        f"Job {job.job_index} compiled template {compiled_a.template_name!r}, "
                        f"expected {expected_template!r}"
                    )

                resolved = compiled_a.resolved_params
                if resolved.get("job_kind") != "start_frame":
                    raise AssertionError(
                        f"Job {job.job_index} resolved_params.job_kind expected 'start_frame', "
                        f"got {resolved.get('job_kind')!r}"
                    )
                if resolved.get("tier_profile") != job.tier:
                    raise AssertionError(
                        f"Job {job.job_index} tier_profile expected {job.tier!r}, "
                        f"got {resolved.get('tier_profile')!r}"
                    )
                width = int(resolved["width"])
                height = int(resolved["height"])
                if width % 16 != 0 or height % 16 != 0:
                    raise AssertionError(
                        f"Job {job.job_index} start-frame dimensions not 16px aligned: "
                        f"{width}x{height}"
                    )
                if ref_list:
                    if "pulid_flux_v091" not in compiled_a.required_model_ids:
                        raise AssertionError(
                            f"Job {job.job_index} with character refs missing 'pulid_flux_v091' "
                            f"in required_model_ids: {compiled_a.required_model_ids}"
                        )
                    if int(resolved.get("character_ref_count", -1)) != len(ref_list):
                        raise AssertionError(
                            f"Job {job.job_index} character_ref_count mismatch: "
                            f"{resolved.get('character_ref_count')} != {len(ref_list)}"
                        )

                seen_startframe_templates.add(compiled_a.template_name)
                curr_signature = compiled_a.model_signature
                job_summary: dict[str, Any] = {
                    "job_index": job.job_index,
                    "job_kind": job.job_kind,
                    "tier": job.tier,
                    "template_name": compiled_a.template_name,
                    "model_id": resolved.get("model_id"),
                    "width": width,
                    "height": height,
                    "character_ref_count": int(resolved.get("character_ref_count", 0)),
                    "model_signature": curr_signature,
                    "workflow_hash": compiled_a.workflow_hash,
                    "required_model_ids": list(compiled_a.required_model_ids),
                }
            else:
                if job.preset_id is None or job.preset_id not in presets:
                    raise AssertionError(
                        f"Job {job.job_index} preset {job.preset_id!r} missing from registry"
                    )
                preset = presets[job.preset_id]
                duration_sec = 3 if job.tier == "tier_low_8g" else 5
                shot_a = {
                    "id": f"mixed_job_{job.job_index:02d}",
                    "preset_id": job.preset_id,
                    "prompt": job.prompt,
                    "negative_prompt": "flicker, wobble, artifacts",
                    "params": {
                        "aspect_ratio": "16:9",
                        "duration_sec": duration_sec,
                        "fps": 16,
                        "motion_intensity": 0.9,
                        "lens_mm": 35,
                        "quality_mode": "fast_draft",
                    },
                }
                shot_b = {
                    "id": f"mixed_job_{job.job_index:02d}",
                    "preset_id": job.preset_id,
                    "prompt": job.prompt,
                    "negative_prompt": "flicker, wobble, artifacts",
                    "params": {
                        "quality_mode": "fast_draft",
                        "lens_mm": 35,
                        "motion_intensity": 0.9,
                        "fps": 16,
                        "duration_sec": duration_sec,
                        "aspect_ratio": "16:9",
                    },
                }
                start_frame_name = f"mixed_start_{job.job_index - 1:02d}.png"
                compiled_a = compiler.compile_i2v(
                    shot=shot_a,
                    preset=preset,
                    tier=job.tier,
                    seed=job.seed,
                    start_frame_name=start_frame_name,
                )
                compiled_b = compiler.compile_i2v(
                    shot=shot_b,
                    preset=preset,
                    tier=job.tier,
                    seed=job.seed,
                    start_frame_name=start_frame_name,
                )

                if SHA256_HEX_RE.fullmatch(compiled_a.workflow_hash) is None:
                    raise AssertionError(
                        f"Job {job.job_index} produced invalid workflow_hash: "
                        f"{compiled_a.workflow_hash!r}"
                    )
                if compiled_a.workflow_hash != compiled_b.workflow_hash:
                    raise AssertionError(
                        f"Job {job.job_index} Wan I2V workflow_hash is non-deterministic"
                    )
                if compiled_a.model_signature.startswith("startframe:"):
                    raise AssertionError(
                        f"Job {job.job_index} Wan I2V signature unexpectedly prefixed with "
                        f"'startframe:': {compiled_a.model_signature!r}"
                    )
                if compiled_a.template_name != "wan22_i2v_gguf.json":
                    raise AssertionError(
                        f"Job {job.job_index} on {job.tier} expected wan22_i2v_gguf.json, "
                        f"got {compiled_a.template_name!r}"
                    )

                resolved = compiled_a.resolved_params
                expected_block_swap = 20 if job.tier == "tier_low_8g" else 12
                actual_block_swap = int(resolved.get("block_swap_blocks", -1))
                if actual_block_swap != expected_block_swap:
                    raise AssertionError(
                        f"Job {job.job_index} ({job.tier}) expected block_swap_blocks="
                        f"{expected_block_swap}, got {actual_block_swap}"
                    )
                if resolved.get("tiled_vae_decode") is not True:
                    raise AssertionError(
                        f"Job {job.job_index} ({job.tier}) must enable tiled_vae_decode"
                    )
                if resolved.get("tiled_vae_encode") is not False:
                    raise AssertionError(
                        f"Job {job.job_index} ({job.tier}) must keep tiled_vae_encode=False"
                    )
                decode_node = compiled_a.graph["12"]["class_type"]
                if decode_node != "VAEDecodeTiled":
                    raise AssertionError(
                        f"Job {job.job_index} ({job.tier}) expected VAEDecodeTiled, "
                        f"got {decode_node!r}"
                    )
                node_10 = compiled_a.graph["10"]
                if "tiled_encode" in node_10["inputs"]:
                    raise AssertionError(
                        f"Job {job.job_index} ({job.tier}) WanImageToVideo.inputs must "
                        "omit tiled_encode"
                    )
                _assert_wan22_moe_graph(
                    compiled=compiled_a,
                    tier=job.tier,
                    expected_loader="UnetLoaderGGUF",
                    expect_distill=True,
                )

                camera_lora = str(compiled_a.graph["6"]["inputs"]["lora_name"])
                seen_camera_loras.add(camera_lora)
                curr_signature = compiled_a.model_signature
                job_summary = {
                    "job_index": job.job_index,
                    "job_kind": job.job_kind,
                    "tier": job.tier,
                    "preset_id": job.preset_id,
                    "template_name": compiled_a.template_name,
                    "dual_expert_moe": bool(resolved.get("dual_expert_moe")),
                    "camera_lora": camera_lora,
                    "block_swap_blocks": actual_block_swap,
                    "decode_node": decode_node,
                    "tiled_vae_decode": True,
                    "tiled_vae_encode": False,
                    "model_signature": curr_signature,
                    "workflow_hash": compiled_a.workflow_hash,
                    "required_model_ids": list(compiled_a.required_model_ids),
                }

            if prev_signature is not None:
                if curr_signature == prev_signature:
                    raise AssertionError(
                        f"Transition {job.job_index - 1}->{job.job_index} failed to produce a "
                        f"distinct model_signature ({curr_signature!r})"
                    )
                transitions.append(
                    {
                        "from_job": job.job_index - 1,
                        "to_job": job.job_index,
                        "from_kind": prev_kind,
                        "to_kind": job.job_kind,
                        "signature_changed": True,
                    }
                )

            prev_signature = curr_signature
            prev_kind = job.job_kind
            compiled_jobs.append(job_summary)
            del compiled_a, compiled_b

        del compiler
    finally:
        gc.collect()
        heap_after_bytes, heap_peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

    heap_delta_bytes = heap_after_bytes - heap_before_bytes
    heap_delta_mb = round(heap_delta_bytes / (1024 * 1024), 4)
    heap_peak_mb = round(heap_peak_bytes / (1024 * 1024), 4)
    if heap_delta_mb >= MIXED_QUEUE_HEAP_DELTA_LIMIT_MB:
        raise AssertionError(
            f"Python heap growth across 10-job compilation exceeded limit: "
            f"{heap_delta_mb} MB >= {MIXED_QUEUE_HEAP_DELTA_LIMIT_MB} MB"
        )

    if len(compiled_jobs) != 10 or len(transitions) != 9:
        raise AssertionError(
            f"Expected 10 compiled jobs and 9 transitions, got "
            f"{len(compiled_jobs)} jobs and {len(transitions)} transitions"
        )
    if len(seen_camera_loras) < 5:
        raise AssertionError(
            f"Expected 5 distinct Camera LoRAs across Wan I2V jobs, got {sorted(seen_camera_loras)}"
        )
    if seen_startframe_templates != {"startframe_flux_schnell.json", "startframe_sdxl_turbo.json"}:
        raise AssertionError(
            f"Expected both FLUX.1-schnell and SDXL Turbo start-frame templates, "
            f"got {sorted(seen_startframe_templates)}"
        )
    if seen_tiers != {"tier_low_8g", "tier_mid_12g"}:
        raise AssertionError(
            f"Expected both tier_low_8g and tier_mid_12g in mixed sequence, "
            f"got {sorted(seen_tiers)}"
        )

    return {
        "job_count": len(compiled_jobs),
        "transition_count": len(transitions),
        "distinct_camera_loras": sorted(seen_camera_loras),
        "startframe_templates_exercised": sorted(seen_startframe_templates),
        "tiers_exercised": sorted(seen_tiers),
        "jobs": compiled_jobs,
        "transitions": transitions,
        "tracemalloc": {
            "heap_before_mb": round(heap_before_bytes / (1024 * 1024), 4),
            "heap_after_mb": round(heap_after_bytes / (1024 * 1024), 4),
            "heap_delta_mb": heap_delta_mb,
            "heap_peak_mb": heap_peak_mb,
            "limit_mb": MIXED_QUEUE_HEAP_DELTA_LIMIT_MB,
        },
    }


def _reset_cuda_device_sync(torch_mod: Any) -> None:
    device = torch_mod.device("cuda:0")
    gc.collect()
    torch_mod.cuda.synchronize(device)
    torch_mod.cuda.empty_cache()
    torch_mod.cuda.reset_peak_memory_stats(device)


def _run_single_mixed_swap_cuda_cycle_sync(
    gpu: GpuEnvironment,
    torch_mod: Any,
    *,
    job_kind: str,
    cycle_index: int,
) -> dict[str, Any]:
    """Run one CUDA tensor allocation and cache-purge cycle simulating a model-family swap."""
    device = torch_mod.device("cuda:0")
    dtype = torch_mod.bfloat16 if gpu.bf16_supported else torch_mod.float16
    oom_exc_class = getattr(torch_mod.cuda, "OutOfMemoryError", RuntimeError)

    torch_mod.cuda.reset_peak_memory_stats(device)
    cycle_start = time.monotonic()

    try:
        with torch_mod.no_grad():
            if job_kind == "start_frame":
                latent_2d = torch_mod.randn((1, 16, 60, 104), device=device, dtype=dtype)
                conv_w = torch_mod.randn((16, 16, 3, 3), device=device, dtype=dtype) * 0.02
                proj_a = torch_mod.randn((2048, 2048), device=device, dtype=dtype) * 0.02
                proj_b = torch_mod.randn((2048, 2048), device=device, dtype=dtype) * 0.02
                tokens = torch_mod.randn((1, 256, 2048), device=device, dtype=dtype)

                spatial = torch_mod.nn.functional.conv2d(latent_2d, conv_w, padding=1)
                hidden = torch_mod.nn.functional.gelu(tokens @ proj_a) @ proj_b
                torch_mod.cuda.synchronize(device)
                finite_ok = bool(
                    torch_mod.isfinite(spatial).all().item()
                    and torch_mod.isfinite(hidden).all().item()
                )
                peak_alloc_mb = round(torch_mod.cuda.max_memory_allocated(device) / (1024**2), 2)
                del latent_2d, conv_w, proj_a, proj_b, tokens, spatial, hidden
            else:
                latent_3d = torch_mod.randn((1, 16, 13, 60, 104), device=device, dtype=dtype)
                conv3d_w = torch_mod.randn((16, 16, 3, 3, 3), device=device, dtype=dtype) * 0.02
                dit_w1 = torch_mod.randn((3072, 3072), device=device, dtype=dtype) * 0.02
                dit_w2 = torch_mod.randn((3072, 3072), device=device, dtype=dtype) * 0.02
                seq_tokens = torch_mod.randn((1, 384, 3072), device=device, dtype=dtype)

                temporal = torch_mod.nn.functional.conv3d(latent_3d, conv3d_w, padding=1)
                dit_out = torch_mod.nn.functional.silu(seq_tokens @ dit_w1) @ dit_w2
                torch_mod.cuda.synchronize(device)
                finite_ok = bool(
                    torch_mod.isfinite(temporal).all().item()
                    and torch_mod.isfinite(dit_out).all().item()
                )
                peak_alloc_mb = round(torch_mod.cuda.max_memory_allocated(device) / (1024**2), 2)
                del latent_3d, conv3d_w, dit_w1, dit_w2, seq_tokens, temporal, dit_out
    except (oom_exc_class, RuntimeError) as exc:
        msg = str(exc)
        if isinstance(exc, oom_exc_class) or "out of memory" in msg.lower():
            gc.collect()
            torch_mod.cuda.empty_cache()
            raise AssertionError(
                f"Unexpected CUDA OOM on mixed-queue cycle {cycle_index} ({job_kind}): "
                f"{msg.splitlines()[0][:200]}"
            ) from exc
        raise

    if not finite_ok:
        raise AssertionError(
            f"Non-finite CUDA tensor output on mixed-queue cycle {cycle_index} ({job_kind})"
        )

    gc.collect()
    torch_mod.cuda.empty_cache()
    torch_mod.cuda.synchronize(device)
    post_alloc_mb = round(torch_mod.cuda.memory_allocated(device) / (1024**2), 2)
    post_reserved_mb = round(torch_mod.cuda.memory_reserved(device) / (1024**2), 2)
    torch_mod.cuda.reset_peak_memory_stats(device)
    elapsed_ms = round((time.monotonic() - cycle_start) * 1000.0)

    return {
        "cycle": cycle_index,
        "job_kind": job_kind,
        "peak_allocated_mb": peak_alloc_mb,
        "post_allocated_mb": post_alloc_mb,
        "post_reserved_mb": post_reserved_mb,
        "duration_ms": elapsed_ms,
        "oom": False,
    }


async def run_mixed_10_job_low_vram_check(
    gpu: GpuEnvironment,
    torch_mod: Any,
    *,
    comfyui_url: str | None = None,
    allow_lan: bool = False,
) -> dict[str, Any]:
    """Check 6: verify 10-job alternating Start-Frame/Wan I2V compilation, VRAM swaps, and heap."""
    presets = await asyncio.to_thread(load_presets_registry, REPO_ROOT / "registry")
    compile_report = await asyncio.to_thread(
        _compile_mixed_10_job_sequence_sync,
        REPO_ROOT / "engine" / "workflows",
        presets,
    )

    validated_comfy_url: str | None = None
    if comfyui_url is not None and comfyui_url.strip():
        validated_comfy_url = validate_engine_url(comfyui_url.strip(), allow_lan=allow_lan)

    cuda_available = torch_mod is not None and bool(torch_mod.cuda.is_available())
    if cuda_available:
        await asyncio.to_thread(_reset_cuda_device_sync, torch_mod)

    cuda_cycles: list[dict[str, Any]] = []
    comfyui_free_transitions: list[dict[str, Any]] = []

    async with contextlib.AsyncExitStack() as stack:
        comfy_client: httpx.AsyncClient | None = None
        if validated_comfy_url is not None:
            comfy_client = await stack.enter_async_context(
                httpx.AsyncClient(
                    base_url=validated_comfy_url,
                    timeout=30.0,
                    trust_env=False,
                )
            )

        for idx, job_summary in enumerate(compile_report["jobs"]):
            if idx > 0 and comfy_client is not None:
                response = await comfy_client.post(
                    "/free",
                    json={"unload_models": True, "free_memory": True},
                )
                if response.status_code != 200:
                    raise AssertionError(
                        f"ComfyUI POST /free returned HTTP {response.status_code} on transition "
                        f"{idx}->{idx + 1}: {response.text[:200]}"
                    )
                comfyui_free_transitions.append(
                    {
                        "transition": f"{idx}->{idx + 1}",
                        "status_code": response.status_code,
                    }
                )

            if cuda_available:
                cycle_metrics = await asyncio.to_thread(
                    _run_single_mixed_swap_cuda_cycle_sync,
                    gpu,
                    torch_mod,
                    job_kind=str(job_summary["job_kind"]),
                    cycle_index=idx + 1,
                )
                cuda_cycles.append(cycle_metrics)

    cuda_stress_report: dict[str, Any]
    if cuda_available:
        cycle_1_alloc_mb = float(cuda_cycles[0]["post_allocated_mb"])
        cycle_10_alloc_mb = float(cuda_cycles[-1]["post_allocated_mb"])
        allocated_drift_mb = round(abs(cycle_10_alloc_mb - cycle_1_alloc_mb), 2)
        if allocated_drift_mb >= MIXED_QUEUE_VRAM_DRIFT_LIMIT_MB:
            raise AssertionError(
                f"Steady-state CUDA allocated VRAM drift exceeded limit between cycle 1 and "
                f"cycle 10: {allocated_drift_mb} MiB >= {MIXED_QUEUE_VRAM_DRIFT_LIMIT_MB} MiB"
            )
        cuda_stress_report = {
            "executed": True,
            "cycles_completed": len(cuda_cycles),
            "oom_count": 0,
            "cycle_1_post_allocated_mb": cycle_1_alloc_mb,
            "cycle_10_post_allocated_mb": cycle_10_alloc_mb,
            "allocated_drift_mb": allocated_drift_mb,
            "drift_limit_mb": MIXED_QUEUE_VRAM_DRIFT_LIMIT_MB,
            "max_peak_allocated_mb": max(item["peak_allocated_mb"] for item in cuda_cycles),
            "cycles": cuda_cycles,
        }
    else:
        cuda_stress_report = {
            "executed": False,
            "reason": "cuda_unavailable",
        }

    if validated_comfy_url is not None:
        if len(comfyui_free_transitions) != 9:
            raise AssertionError(
                f"Expected 9 ComfyUI /free calls across 10-job switches, "
                f"got {len(comfyui_free_transitions)}"
            )
        comfyui_free_report: dict[str, Any] = {
            "executed": True,
            "url": validated_comfy_url,
            "free_calls_ok": len(comfyui_free_transitions),
            "transitions": comfyui_free_transitions,
        }
    else:
        comfyui_free_report = {
            "executed": False,
            "reason": "comfyui_url_not_provided",
        }

    return {
        "compilation": compile_report,
        "cuda_swap_stress": cuda_stress_report,
        "comfyui_free_on_switch": comfyui_free_report,
    }


async def _generate_lavfi_clip_mp4(
    *,
    ffmpeg_bin: str,
    lavfi_filter: str,
    dest_mp4: Path,
    duration_sec: float,
    audio_freq_hz: int | None = None,
    audio_gain_db: float = 0.0,
) -> Path:
    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        lavfi_filter,
    ]
    if audio_freq_hz is not None:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={audio_freq_hz}:sample_rate=48000:duration={duration_sec:.2f}",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-af",
                f"volume={audio_gain_db:.1f}dB",
                "-t",
                f"{duration_sec:.2f}",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                "-movflags",
                "+faststart",
                str(dest_mp4),
            ]
        )
    else:
        cmd.extend(
            [
                "-t",
                f"{duration_sec:.2f}",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest_mp4),
            ]
        )

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate()
    if proc.returncode != 0 or not await asyncio.to_thread(dest_mp4.is_file):
        raise AssertionError(
            f"FFmpeg lavfi clip generation failed for '{lavfi_filter}' "
            f"(exit {proc.returncode}): "
            f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
        )
    return dest_mp4


async def _generate_lavfi_audio_flac(
    *,
    ffmpeg_bin: str,
    dest_flac: Path,
    duration_sec: float,
    freq_hz: int = 440,
) -> Path:
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq_hz}:sample_rate=44100:duration={duration_sec:.2f}",
        "-ac",
        "2",
        "-c:a",
        "flac",
        str(dest_flac),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate()
    if proc.returncode != 0 or not await asyncio.to_thread(dest_flac.is_file):
        raise AssertionError(
            f"FFmpeg lavfi FLAC generation failed (exit {proc.returncode}): "
            f"{stderr_bytes.decode('utf-8', errors='replace').strip()}"
        )
    return dest_flac


async def run_timeline_reel_export_check(cache_dir: Path) -> dict[str, Any]:
    """Check 7: verify 24 fps MMAudio prep, atomic mux sync, and -18 LUFS rough-cut export."""
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise AssertionError("ffmpeg binary was not found on PATH")
    if find_ffprobe() is None:
        raise AssertionError("ffprobe binary was not found on PATH")

    tmp_dir = Path(
        await asyncio.to_thread(
            tempfile.mkdtemp,
            prefix="rigslate_timeline_smoke_",
        )
    )
    dest_mp4 = cache_dir / "artifacts" / "rough_cut_reel_smoke.mp4"

    source_specs: tuple[tuple[str, str, int | None, float], ...] = (
        (
            "take_01_testsrc2.mp4",
            f"testsrc2=size={TIMELINE_CLIP_WIDTH}x{TIMELINE_CLIP_HEIGHT}:rate={TIMELINE_CLIP_FPS}",
            440,
            -10.0,
        ),
        (
            "take_02_smptebars.mp4",
            f"smptebars=size={TIMELINE_CLIP_WIDTH}x{TIMELINE_CLIP_HEIGHT}:rate={TIMELINE_CLIP_FPS}",
            None,
            0.0,
        ),
        (
            "take_03_rgbtestsrc.mp4",
            f"rgbtestsrc=size={TIMELINE_CLIP_WIDTH}x{TIMELINE_CLIP_HEIGHT}:rate={TIMELINE_CLIP_FPS}",
            660,
            12.0,
        ),
    )

    try:
        generated_paths: list[Path] = []
        for filename, lavfi_filter, audio_freq_hz, audio_gain_db in source_specs:
            clip_path = await _generate_lavfi_clip_mp4(
                ffmpeg_bin=ffmpeg_bin,
                lavfi_filter=lavfi_filter,
                dest_mp4=tmp_dir / filename,
                duration_sec=TIMELINE_CLIP_DURATION_SEC,
                audio_freq_hz=audio_freq_hz,
                audio_gain_db=audio_gain_db,
            )
            generated_paths.append(clip_path)

        # Verify smooth 24 fps MMAudio pre-conditioning and <= 40 ms atomic A/V muxing.
        mmaudio_sync_mp4 = tmp_dir / "take_01_mmaudio_24fps.mp4"
        sync_prep = await prepare_video_for_mmaudio_sync(
            generated_paths[0],
            mmaudio_sync_mp4,
            target_fps=MMAUDIO_SYNC_FPS,
        )
        sync_prep_probe = await probe_av_sync(mmaudio_sync_mp4)
        if abs(float(sync_prep["fps"]) - float(MMAUDIO_SYNC_FPS)) > 0.5:
            raise AssertionError(
                f"Expected 24 fps MMAudio pre-conditioning, got {sync_prep['fps']!r}"
            )
        if sync_prep_probe.get("has_audio") is not False:
            raise AssertionError("MMAudio 24 fps sync clip must be video-only")

        short_flac = await _generate_lavfi_audio_flac(
            ffmpeg_bin=ffmpeg_bin,
            dest_flac=tmp_dir / "short_foley.flac",
            duration_sec=1.1,
            freq_hz=520,
        )
        muxed_mp4 = tmp_dir / "take_01_muxed_sync.mp4"
        await mux_video_and_audio_atomic(mmaudio_sync_mp4, short_flac, muxed_mp4)
        muxed_sync = await probe_av_sync(muxed_mp4)
        muxed_delta = muxed_sync.get("av_sync_delta_ms")
        if muxed_delta is None or float(muxed_delta) > TIMELINE_MAX_AV_SYNC_DELTA_MS:
            raise AssertionError(
                f"Atomic A/V mux drift {muxed_delta} ms exceeds "
                f"{TIMELINE_MAX_AV_SYNC_DELTA_MS} ms limit"
            )

        clips = [
            TimelineClipSpec(
                source_path=clip_path,
                trim_in_ms=TIMELINE_CLIP_TRIM_IN_MS,
                trim_out_ms=TIMELINE_CLIP_TRIM_OUT_MS,
            )
            for clip_path in generated_paths
        ]

        export_result = await export_rough_cut_reel(
            clips,
            dest_mp4,
            target_width=TIMELINE_CLIP_WIDTH,
            target_height=TIMELINE_CLIP_HEIGHT,
            target_fps=TIMELINE_CLIP_FPS,
            include_audio_track=True,
            preserve_clip_audio=True,
            audio_crossfade_ms=150,
            normalize_loudness=True,
        )
    finally:
        await asyncio.to_thread(shutil.rmtree, tmp_dir, ignore_errors=True)

    if not await asyncio.to_thread(dest_mp4.is_file):
        raise AssertionError(f"Exported rough-cut MP4 not found at {dest_mp4}")
    if int(export_result.get("clip_count") or 0) != 3:
        raise AssertionError(
            f"Expected clip_count=3 from export_rough_cut_reel, got {export_result}"
        )
    if export_result.get("has_audio") is not True:
        raise AssertionError(
            f"Expected has_audio=True from export_rough_cut_reel, got {export_result}"
        )
    if export_result.get("loudness_normalized") is not True:
        raise AssertionError(f"Expected loudness_normalized=True (-18 LUFS), got {export_result}")
    if int(export_result.get("audible_clip_count") or 0) != 2:
        raise AssertionError(f"Expected audible_clip_count=2 for mixed clips, got {export_result}")
    av_sync_probe = await probe_av_sync(dest_mp4)
    reel_av_delta = av_sync_probe.get("av_sync_delta_ms")
    if reel_av_delta is None or float(reel_av_delta) > TIMELINE_MAX_AV_SYNC_DELTA_MS:
        raise AssertionError(
            f"Exported rough-cut A/V sync delta {reel_av_delta} ms exceeds "
            f"{TIMELINE_MAX_AV_SYNC_DELTA_MS} ms limit"
        )
    reel_vol = await detect_audio_volume(dest_mp4)
    if reel_vol.get("audible") is not True:
        raise AssertionError(f"Exported rough-cut audio is not audible: {reel_vol}")

    codec_summary = await validate_video_codec(dest_mp4)
    media_probe = await probe_media(dest_mp4)
    probed_streams = await _ffprobe_all_streams(dest_mp4)

    video_streams = probed_streams["video_streams"]
    audio_streams = probed_streams["audio_streams"]
    if not video_streams:
        raise AssertionError("Exported rough-cut MP4 contains no video stream")
    if not audio_streams:
        raise AssertionError("Exported rough-cut MP4 contains no audio stream")

    v_stream = video_streams[0]
    a_stream = audio_streams[0]
    video_codec = str(v_stream.get("codec_name") or "")
    video_pix_fmt = str(v_stream.get("pix_fmt") or "")
    video_width = int(v_stream.get("width") or 0)
    video_height = int(v_stream.get("height") or 0)
    audio_codec = str(a_stream.get("codec_name") or "")
    audio_sample_rate = int(a_stream.get("sample_rate") or 0)
    audio_channels = int(a_stream.get("channels") or 0)

    if video_codec != "h264":
        raise AssertionError(f"Expected rough-cut video codec h264, got {video_codec!r}")
    if video_pix_fmt != "yuv420p":
        raise AssertionError(f"Expected rough-cut video pix_fmt yuv420p, got {video_pix_fmt!r}")
    if (video_width, video_height) != (TIMELINE_CLIP_WIDTH, TIMELINE_CLIP_HEIGHT):
        raise AssertionError(
            f"Expected rough-cut dimensions {TIMELINE_CLIP_WIDTH}x{TIMELINE_CLIP_HEIGHT}, "
            f"got {video_width}x{video_height}"
        )
    if audio_codec != "aac":
        raise AssertionError(f"Expected rough-cut audio codec aac, got {audio_codec!r}")
    if audio_sample_rate <= 0 or audio_channels < 1:
        raise AssertionError(
            f"Invalid rough-cut AAC audio stream metadata: "
            f"sample_rate={audio_sample_rate}, channels={audio_channels}"
        )

    faststart_info = await asyncio.to_thread(_verify_mp4_faststart_sync, dest_mp4)
    non_black_info = await verify_video_non_black(dest_mp4, min_mean_luma=MIN_NON_BLACK_LUMA)
    if non_black_info.get("non_black") is not True:
        raise AssertionError(
            f"verify_video_non_black rejected exported rough-cut MP4: {non_black_info}"
        )

    duration_ms = int(media_probe.get("duration_ms") or export_result.get("duration_ms") or 0)
    if abs(duration_ms - TIMELINE_EXPECTED_DURATION_MS) > TIMELINE_DURATION_TOLERANCE_MS:
        raise AssertionError(
            f"Exported rough-cut duration {duration_ms} ms outside expected "
            f"{TIMELINE_EXPECTED_DURATION_MS} +/- {TIMELINE_DURATION_TOLERANCE_MS} ms"
        )

    mp4_sha256 = await compute_sha256(dest_mp4)
    mp4_size_bytes = await asyncio.to_thread(lambda: dest_mp4.stat().st_size)

    return {
        "mp4_path": str(dest_mp4),
        "source_clip_count": len(source_specs),
        "source_generators": ["testsrc2", "smptebars", "rgbtestsrc"],
        "per_clip_trim_ms": {
            "trim_in_ms": TIMELINE_CLIP_TRIM_IN_MS,
            "trim_out_ms": TIMELINE_CLIP_TRIM_OUT_MS,
        },
        "expected_duration_ms": TIMELINE_EXPECTED_DURATION_MS,
        "duration_tolerance_ms": TIMELINE_DURATION_TOLERANCE_MS,
        "actual_duration_ms": duration_ms,
        "video_stream": {
            "codec_name": video_codec,
            "pix_fmt": video_pix_fmt,
            "width": video_width,
            "height": video_height,
            "fps": media_probe.get("fps"),
        },
        "audio_stream": {
            "codec_name": audio_codec,
            "sample_rate": audio_sample_rate,
            "channels": audio_channels,
            "mean_volume_db": reel_vol.get("mean_volume_db"),
            "audible": reel_vol.get("audible"),
        },
        "loudness_normalized": True,
        "av_sync_delta_ms": reel_av_delta,
        "mmaudio_24fps_sync_prep": {
            "fps": sync_prep.get("fps"),
            "nb_frames": sync_prep.get("nb_frames"),
            "muxed_av_sync_delta_ms": muxed_delta,
        },
        "faststart": faststart_info,
        "luminance": non_black_info,
        "codec_validation": codec_summary,
        "export_metadata": export_result,
        "file_size_bytes": mp4_size_bytes,
        "sha256": mp4_sha256,
    }


def _invoke_compile_i2v(
    compiler: WorkflowCompiler,
    *,
    shot: dict[str, Any],
    preset: dict[str, Any],
    tier: HardwareTierId,
    seed: int,
    start_frame_name: str | None,
    source_video_filename: str | None = None,
) -> CompiledWorkflow:
    params = inspect.signature(compiler.compile_i2v).parameters
    kwargs: dict[str, Any] = {
        "shot": shot,
        "preset": preset,
        "tier": tier,
        "seed": seed,
    }
    if "start_frame_name" in params:
        kwargs["start_frame_name"] = start_frame_name
    elif "start_frame_filename" in params:
        kwargs["start_frame_filename"] = start_frame_name
    else:
        raise AssertionError(
            "WorkflowCompiler.compile_i2v is missing start_frame_name/start_frame_filename"
        )

    if source_video_filename is not None:
        if "source_video_filename" in params:
            kwargs["source_video_filename"] = source_video_filename
        elif "source_video_name" in params:
            kwargs["source_video_name"] = source_video_filename
        else:
            raise AssertionError(
                "WorkflowCompiler.compile_i2v does not accept source_video_filename"
            )

    compile_fn: Any = compiler.compile_i2v
    return cast(CompiledWorkflow, compile_fn(**kwargs))


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _try_parse_matrix_4x4(candidate: Any) -> list[list[float]] | None:
    if isinstance(candidate, list):
        if len(candidate) == 4 and all(
            isinstance(row, list) and len(row) == 4 and all(_is_finite_number(v) for v in row)
            for row in candidate
        ):
            return [[float(v) for v in row] for row in candidate]
        if len(candidate) == 16 and all(_is_finite_number(v) for v in candidate):
            flat = [float(v) for v in candidate]
            return [flat[i : i + 4] for i in range(0, 16, 4)]
        return None

    if isinstance(candidate, dict):
        for key in _EXTRINSIC_MATRIX_KEYS:
            if key in candidate:
                parsed = _try_parse_matrix_4x4(candidate[key])
                if parsed is not None:
                    return parsed
    return None


def _try_parse_extrinsic_sequence(
    raw: Any,
    *,
    expected_count: int | None = None,
) -> list[list[list[float]]] | None:
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped[0] not in "[{":
            return None
        try:
            parsed_json = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        return _try_parse_extrinsic_sequence(parsed_json, expected_count=expected_count)

    if isinstance(raw, list) and raw:
        matrices: list[list[list[float]]] = []
        for item in raw:
            mat = _try_parse_matrix_4x4(item)
            if mat is None:
                return None
            matrices.append(mat)
        return matrices

    if isinstance(raw, dict):
        best: list[list[list[float]]] | None = None
        seen_keys: set[str] = set()
        for key in _EXTRINSIC_SEQUENCE_KEYS:
            if key in raw:
                seen_keys.add(key)
                seq = _try_parse_extrinsic_sequence(raw[key], expected_count=expected_count)
                if seq is not None:
                    if expected_count is not None and len(seq) == expected_count:
                        return seq
                    if best is None or len(seq) > len(best):
                        best = seq
        for key, value in raw.items():
            if key in seen_keys:
                continue
            seq = _try_parse_extrinsic_sequence(value, expected_count=expected_count)
            if seq is not None:
                if expected_count is not None and len(seq) == expected_count:
                    return seq
                if best is None or len(seq) > len(best):
                    best = seq
        return best

    return None


def _extract_extrinsic_matrices_4x4(
    compiled: CompiledWorkflow,
    *,
    expected_count: int,
) -> list[list[list[float]]]:
    candidates: list[list[list[list[float]]]] = []

    for node_id, node in compiled.graph.items():
        if node_id.startswith("_") or not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        seq = _try_parse_extrinsic_sequence(inputs, expected_count=expected_count)
        if seq is not None:
            if len(seq) == expected_count:
                return seq
            candidates.append(seq)

    resolved_seq = _try_parse_extrinsic_sequence(
        compiled.resolved_params,
        expected_count=expected_count,
    )
    if resolved_seq is not None:
        if len(resolved_seq) == expected_count:
            return resolved_seq
        candidates.append(resolved_seq)

    meta = compiled.graph.get("_meta")
    if isinstance(meta, dict):
        meta_seq = _try_parse_extrinsic_sequence(meta, expected_count=expected_count)
        if meta_seq is not None:
            if len(meta_seq) == expected_count:
                return meta_seq
            candidates.append(meta_seq)

    if not candidates:
        return []
    return max(candidates, key=len)


def _validate_extrinsic_matrices_sync(
    matrices: list[list[list[float]]],
    *,
    expected_frames: int,
    label: str,
) -> dict[str, Any]:
    if len(matrices) != expected_frames:
        raise AssertionError(
            f"{label}: expected {expected_frames} 4x4 extrinsic matrices, found {len(matrices)}"
        )

    max_det_error = 0.0
    max_ortho_error = 0.0
    max_bottom_row_error = 0.0

    for frame_idx, mat in enumerate(matrices):
        det_r = (
            mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
            - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
            + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0])
        )
        det_err = abs(det_r - 1.0)
        if det_err >= M5_EXTRINSIC_ORTHO_TOLERANCE:
            raise AssertionError(
                f"{label} frame {frame_idx} rotation determinant out of bounds: "
                f"det(R)={det_r:.6f} (|det(R)-1|={det_err:.6e} >= {M5_EXTRINSIC_ORTHO_TOLERANCE})"
            )
        if det_err > max_det_error:
            max_det_error = det_err

        for row_i in range(3):
            for col_j in range(3):
                dot_ij = (
                    mat[row_i][0] * mat[col_j][0]
                    + mat[row_i][1] * mat[col_j][1]
                    + mat[row_i][2] * mat[col_j][2]
                )
                target_ij = 1.0 if row_i == col_j else 0.0
                ortho_err = abs(dot_ij - target_ij)
                if ortho_err >= M5_EXTRINSIC_ORTHO_TOLERANCE:
                    raise AssertionError(
                        f"{label} frame {frame_idx} rotation not orthonormal at "
                        f"({row_i},{col_j}): (R @ R.T)={dot_ij:.6f}, expected {target_ij:.1f}"
                    )
                if ortho_err > max_ortho_error:
                    max_ortho_error = ortho_err

        bottom_err = max(
            abs(mat[3][0]),
            abs(mat[3][1]),
            abs(mat[3][2]),
            abs(mat[3][3] - 1.0),
        )
        if bottom_err >= M5_EXTRINSIC_ORTHO_TOLERANCE:
            raise AssertionError(
                f"{label} frame {frame_idx} homogeneous bottom row invalid: {mat[3]}"
            )
        if bottom_err > max_bottom_row_error:
            max_bottom_row_error = bottom_err

    return {
        "frame_count": len(matrices),
        "max_det_error": round(max_det_error, 8),
        "max_ortho_error": round(max_ortho_error, 8),
        "max_bottom_row_error": round(max_bottom_row_error, 8),
        "tolerance": M5_EXTRINSIC_ORTHO_TOLERANCE,
        "all_orthonormal": True,
    }


def _contains_string_value(obj: Any, target: str) -> bool:
    if isinstance(obj, str):
        return obj == target or target in obj
    if isinstance(obj, list):
        return any(_contains_string_value(item, target) for item in obj)
    if isinstance(obj, dict):
        return any(_contains_string_value(val, target) for val in obj.values())
    return False


def _graph_contains_string_value(graph: dict[str, Any], target: str) -> bool:
    for node_id, node in graph.items():
        if node_id.startswith("_") or not isinstance(node, dict):
            continue
        if _contains_string_value(node.get("inputs"), target):
            return True
    return False


def _parse_ffprobe_rate(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw:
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
        value = float(raw)
    except ValueError:
        return None
    return round(value, 4) if value > 0.0 else None


def _compile_m5_workflows_sync(
    workflows_dir: Path,
    preset: dict[str, Any],
) -> tuple[dict[str, Any], list[list[list[float]]], int, int, int]:
    for filename in M5_WORKFLOW_TEMPLATES:
        template_errors = WorkflowCompiler.validate_template(workflows_dir / filename)
        if template_errors:
            raise AssertionError(
                f"Workflow template {filename} failed validation: {'; '.join(template_errors)}"
            )

    compiler = WorkflowCompiler(workflows_dir)
    custom_keyframes = [dict(kf) for kf in M5_CUSTOM_3D_KEYFRAMES]

    ltx_shot_a = {
        "id": "smoke_m5_ltx_audio",
        "preset_id": "dolly_push_in",
        "prompt": "Rain falling across neon harbor pilings with distant foghorn reverberation",
        "negative_prompt": "flicker, wobble, artifacts",
        "params": {
            "engine_backend": "ltx_i2v",
            "aspect_ratio": "16:9",
            "duration_sec": 5,
            "fps": 16,
            "motion_intensity": 0.85,
            "lens_mm": 35,
            "quality_mode": "fast_draft",
            "audio_mode": "ltx_native",
            "enable_audio": True,
        },
    }
    ltx_shot_b = {
        "id": "smoke_m5_ltx_audio",
        "preset_id": "dolly_push_in",
        "prompt": "Rain falling across neon harbor pilings with distant foghorn reverberation",
        "negative_prompt": "flicker, wobble, artifacts",
        "params": {
            "enable_audio": True,
            "audio_mode": "ltx_native",
            "quality_mode": "fast_draft",
            "lens_mm": 35,
            "motion_intensity": 0.85,
            "fps": 16,
            "duration_sec": 5,
            "aspect_ratio": "16:9",
            "engine_backend": "ltx_i2v",
        },
    }
    ltx_a = _invoke_compile_i2v(
        compiler,
        shot=ltx_shot_a,
        preset=preset,
        tier="tier_pro_24g",
        seed=202651,
        start_frame_name="smoke_m5_start.png",
    )
    ltx_b = _invoke_compile_i2v(
        compiler,
        shot=ltx_shot_b,
        preset=preset,
        tier="tier_pro_24g",
        seed=202651,
        start_frame_name="smoke_m5_start.png",
    )
    ltx_mid = _invoke_compile_i2v(
        compiler,
        shot=ltx_shot_a,
        preset=preset,
        tier="tier_mid_12g",
        seed=202651,
        start_frame_name="smoke_m5_start.png",
    )
    if ltx_a.template_name != "ltx_i2v_fast.json":
        raise AssertionError(
            f"LTX-2.3 compiled template was {ltx_a.template_name!r}, expected 'ltx_i2v_fast.json'"
        )
    if SHA256_HEX_RE.fullmatch(ltx_a.workflow_hash) is None:
        raise AssertionError(f"LTX-2.3 invalid workflow_hash: {ltx_a.workflow_hash!r}")
    if ltx_a.workflow_hash != ltx_b.workflow_hash:
        raise AssertionError("LTX-2.3 workflow_hash is non-deterministic")
    ltx_resolved = ltx_a.resolved_params
    ltx_width = int(ltx_resolved["width"])
    ltx_height = int(ltx_resolved["height"])
    ltx_frame_count = int(ltx_resolved["frame_count"])
    if ltx_width % 32 != 0 or ltx_height % 32 != 0:
        raise AssertionError(
            f"LTX-2.3 dimensions must be 32px aligned, got {ltx_width}x{ltx_height}"
        )
    if (ltx_width, ltx_height) != (1280, 704):
        raise AssertionError(
            f"LTX-2.3 tier_pro_24g 2-Stage HD expected 1280x704, got {ltx_width}x{ltx_height}"
        )
    if ltx_resolved.get("two_stage_hd") is not True:
        raise AssertionError("LTX-2.3 tier_pro_24g must enable two_stage_hd=True")
    if (
        int(ltx_resolved.get("stage1_width") or 0),
        int(ltx_resolved.get("stage1_height") or 0),
    ) != (
        640,
        352,
    ):
        raise AssertionError(
            "LTX-2.3 tier_pro_24g Stage-1 expected 640x352, got "
            f"{ltx_resolved.get('stage1_width')}x{ltx_resolved.get('stage1_height')}"
        )
    if ltx_resolved.get("audio_mode") != "ltx_native":
        raise AssertionError(
            "LTX-2.3 resolved_params.audio_mode expected 'ltx_native', "
            f"got {ltx_resolved.get('audio_mode')!r}"
        )
    if ltx_resolved.get("enable_audio") is not True:
        raise AssertionError(
            f"LTX-2.3 resolved_params.enable_audio expected True, "
            f"got {ltx_resolved.get('enable_audio')!r}"
        )
    if not ltx_a.model_signature.startswith("ltx23:"):
        raise AssertionError(
            f"LTX-2.3 model_signature must start with 'ltx23:', got {ltx_a.model_signature!r}"
        )
    for ltx_label, ltx_compiled in (("tier_pro_24g", ltx_a), ("tier_mid_12g", ltx_mid)):
        ltx_nodes = [
            node
            for nid, node in ltx_compiled.graph.items()
            if not str(nid).startswith("_") and isinstance(node, dict)
        ]
        if any(node.get("class_type") == "KSampler" for node in ltx_nodes):
            raise AssertionError(
                f"LTX-2.3 {ltx_label} must use SamplerCustomAdvanced, not legacy KSampler"
            )
        if ltx_compiled.graph["9"]["class_type"] != "SamplerCustomAdvanced":
            raise AssertionError(
                f"LTX-2.3 {ltx_label} Stage-1 node 9 must be SamplerCustomAdvanced"
            )
        if ltx_compiled.graph["33"]["class_type"] != "SamplerCustomAdvanced":
            raise AssertionError(
                f"LTX-2.3 {ltx_label} Stage-2 node 33 must be SamplerCustomAdvanced"
            )
        if ltx_compiled.graph["23"]["class_type"] != "ManualSigmas":
            raise AssertionError(f"LTX-2.3 {ltx_label} Stage-1 node 23 must be ManualSigmas")
        if ltx_compiled.graph["23"]["inputs"].get("sigmas") != LTX_STAGE1_SIGMAS:
            raise AssertionError(f"LTX-2.3 {ltx_label} Stage-1 ManualSigmas schedule mismatch")
        if ltx_compiled.graph["31"]["class_type"] != "ManualSigmas":
            raise AssertionError(f"LTX-2.3 {ltx_label} Stage-2 node 31 must be ManualSigmas")
        if ltx_compiled.graph["31"]["inputs"].get("sigmas") != LTX_STAGE2_SIGMAS:
            raise AssertionError(f"LTX-2.3 {ltx_label} Stage-2 ManualSigmas schedule mismatch")
        if ltx_compiled.graph["25"]["class_type"] != "LatentUpscaleModelLoader":
            raise AssertionError(f"LTX-2.3 {ltx_label} node 25 must be LatentUpscaleModelLoader")
        if ltx_compiled.graph["25"]["inputs"].get("model_name") != LTX_UPSCALER_FILENAME:
            raise AssertionError(f"LTX-2.3 {ltx_label} upscaler expected {LTX_UPSCALER_FILENAME!r}")
        if ltx_compiled.graph["26"]["class_type"] != "LTXVLatentUpsampler":
            raise AssertionError(f"LTX-2.3 {ltx_label} node 26 must be LTXVLatentUpsampler")
        if LTX_UPSCALER_MODEL_ID not in ltx_compiled.required_model_ids:
            raise AssertionError(
                f"LTX-2.3 {ltx_label} required_model_ids missing '{LTX_UPSCALER_MODEL_ID}': "
                f"{ltx_compiled.required_model_ids}"
            )

    if "ltx23_distilled_fp8" not in ltx_a.required_model_ids:
        raise AssertionError(
            "LTX-2.3 tier_pro_24g required_model_ids missing 'ltx23_distilled_fp8': "
            f"{ltx_a.required_model_ids}"
        )
    if "gemma_3_12b_it_fp8_scaled" not in ltx_a.required_model_ids:
        raise AssertionError(
            "LTX-2.3 tier_pro_24g required_model_ids missing 'gemma_3_12b_it_fp8_scaled': "
            f"{ltx_a.required_model_ids}"
        )
    if not ltx_mid.model_signature.startswith("ltx23:"):
        raise AssertionError(
            "LTX-2.3 tier_mid_12g model_signature must start with 'ltx23:', "
            f"got {ltx_mid.model_signature!r}"
        )
    if ltx_mid.resolved_params.get("audio_mode") != "ltx_native":
        raise AssertionError(
            "LTX-2.3 tier_mid_12g resolved_params.audio_mode expected 'ltx_native', "
            f"got {ltx_mid.resolved_params.get('audio_mode')!r}"
        )
    if (
        int(ltx_mid.resolved_params["width"]),
        int(ltx_mid.resolved_params["height"]),
    ) != (832, 448):
        raise AssertionError(
            "LTX-2.3 tier_mid_12g 2-Stage expected 832x448, got "
            f"{ltx_mid.resolved_params['width']}x{ltx_mid.resolved_params['height']}"
        )
    if "ltx23_distilled_gguf_q4_k_m" not in ltx_mid.required_model_ids:
        raise AssertionError(
            "LTX-2.3 tier_mid_12g required_model_ids missing 'ltx23_distilled_gguf_q4_k_m': "
            f"{ltx_mid.required_model_ids}"
        )

    uni3c_shot_a = {
        "id": "smoke_m5_uni3c_3dcam",
        "preset_id": "dolly_push_in",
        "prompt": "Sculptor inspecting a bronze bust on a sunlit studio turntable",
        "negative_prompt": "flicker, wobble, artifacts",
        "params": {
            "engine_backend": "uni3c_3dcam",
            "aspect_ratio": "16:9",
            "duration_sec": 5,
            "fps": 16,
            "motion_intensity": 0.9,
            "lens_mm": 35,
            "quality_mode": "standard",
            "camera_trajectory": custom_keyframes,
        },
    }
    uni3c_shot_b = {
        "id": "smoke_m5_uni3c_3dcam",
        "preset_id": "dolly_push_in",
        "prompt": "Sculptor inspecting a bronze bust on a sunlit studio turntable",
        "negative_prompt": "flicker, wobble, artifacts",
        "params": {
            "camera_trajectory": custom_keyframes,
            "quality_mode": "standard",
            "lens_mm": 35,
            "motion_intensity": 0.9,
            "fps": 16,
            "duration_sec": 5,
            "aspect_ratio": "16:9",
            "engine_backend": "uni3c_3dcam",
        },
    }
    uni3c_a = _invoke_compile_i2v(
        compiler,
        shot=uni3c_shot_a,
        preset=preset,
        tier="tier_pro_24g",
        seed=202652,
        start_frame_name="smoke_m5_start.png",
    )
    uni3c_b = _invoke_compile_i2v(
        compiler,
        shot=uni3c_shot_b,
        preset=preset,
        tier="tier_pro_24g",
        seed=202652,
        start_frame_name="smoke_m5_start.png",
    )
    if uni3c_a.template_name != "uni3c_3dcam.json":
        raise AssertionError(
            f"Uni3C compiled template was {uni3c_a.template_name!r}, expected 'uni3c_3dcam.json'"
        )
    if SHA256_HEX_RE.fullmatch(uni3c_a.workflow_hash) is None:
        raise AssertionError(f"Uni3C invalid workflow_hash: {uni3c_a.workflow_hash!r}")
    if uni3c_a.workflow_hash != uni3c_b.workflow_hash:
        raise AssertionError("Uni3C workflow_hash is non-deterministic")
    if not uni3c_a.model_signature.startswith("uni3c:"):
        raise AssertionError(
            f"Uni3C model_signature must start with 'uni3c:', got {uni3c_a.model_signature!r}"
        )
    if "uni3c_pcd_controller" not in uni3c_a.required_model_ids:
        raise AssertionError(
            f"Uni3C required_model_ids missing 'uni3c_pcd_controller': {uni3c_a.required_model_ids}"
        )
    uni3c_resolved = uni3c_a.resolved_params
    uni3c_frame_count = int(uni3c_resolved["frame_count"])
    if "trajectory_frames" in uni3c_resolved:
        reported_uni3c_frames = int(uni3c_resolved["trajectory_frames"])
        if reported_uni3c_frames != uni3c_frame_count:
            raise AssertionError(
                f"Uni3C trajectory_frames ({reported_uni3c_frames}) != "
                f"frame_count ({uni3c_frame_count})"
            )
    uni3c_matrices = _extract_extrinsic_matrices_4x4(uni3c_a, expected_count=uni3c_frame_count)
    uni3c_matrix_report = _validate_extrinsic_matrices_sync(
        uni3c_matrices,
        expected_frames=uni3c_frame_count,
        label="uni3c_3dcam",
    )

    recam_shot_a = {
        "id": "smoke_m5_recammaster_v2v",
        "preset_id": "dolly_push_in",
        "prompt": "Re-film workshop footage along a smooth sweeping arc around the workbench",
        "negative_prompt": "flicker, wobble, artifacts",
        "params": {
            "engine_backend": "recammaster_v2v",
            "aspect_ratio": "16:9",
            "duration_sec": 5,
            "fps": 16,
            "motion_intensity": 0.9,
            "lens_mm": 35,
            "quality_mode": "standard",
            "camera_trajectory": custom_keyframes,
        },
    }
    recam_shot_b = {
        "id": "smoke_m5_recammaster_v2v",
        "preset_id": "dolly_push_in",
        "prompt": "Re-film workshop footage along a smooth sweeping arc around the workbench",
        "negative_prompt": "flicker, wobble, artifacts",
        "params": {
            "camera_trajectory": custom_keyframes,
            "quality_mode": "standard",
            "lens_mm": 35,
            "motion_intensity": 0.9,
            "fps": 16,
            "duration_sec": 5,
            "aspect_ratio": "16:9",
            "engine_backend": "recammaster_v2v",
        },
    }
    recam_a = _invoke_compile_i2v(
        compiler,
        shot=recam_shot_a,
        preset=preset,
        tier="tier_pro_24g",
        seed=202653,
        start_frame_name=None,
        source_video_filename="source_clip.mp4",
    )
    recam_b = _invoke_compile_i2v(
        compiler,
        shot=recam_shot_b,
        preset=preset,
        tier="tier_pro_24g",
        seed=202653,
        start_frame_name=None,
        source_video_filename="source_clip.mp4",
    )
    if recam_a.template_name != "recammaster_v2v.json":
        raise AssertionError(
            f"ReCamMaster compiled template was {recam_a.template_name!r}, "
            "expected 'recammaster_v2v.json'"
        )
    if SHA256_HEX_RE.fullmatch(recam_a.workflow_hash) is None:
        raise AssertionError(f"ReCamMaster invalid workflow_hash: {recam_a.workflow_hash!r}")
    if recam_a.workflow_hash != recam_b.workflow_hash:
        raise AssertionError("ReCamMaster workflow_hash is non-deterministic")
    if not recam_a.model_signature.startswith("recammaster:"):
        raise AssertionError(
            "ReCamMaster model_signature must start with 'recammaster:', "
            f"got {recam_a.model_signature!r}"
        )
    if "recammaster_wan21" not in recam_a.required_model_ids:
        raise AssertionError(
            "ReCamMaster required_model_ids missing 'recammaster_wan21': "
            f"{recam_a.required_model_ids}"
        )
    if not (
        _graph_contains_string_value(recam_a.graph, "source_clip.mp4")
        or _contains_string_value(recam_a.resolved_params, "source_clip.mp4")
    ):
        raise AssertionError(
            "ReCamMaster compiled workflow did not wire source_video_filename='source_clip.mp4'"
        )
    recam_resolved = recam_a.resolved_params
    recam_frame_count = int(recam_resolved["frame_count"])
    if "trajectory_frames" in recam_resolved:
        reported_recam_frames = int(recam_resolved["trajectory_frames"])
        if reported_recam_frames != recam_frame_count:
            raise AssertionError(
                f"ReCamMaster trajectory_frames ({reported_recam_frames}) != "
                f"frame_count ({recam_frame_count})"
            )
    recam_matrices = _extract_extrinsic_matrices_4x4(recam_a, expected_count=recam_frame_count)
    recam_matrix_report = _validate_extrinsic_matrices_sync(
        recam_matrices,
        expected_frames=recam_frame_count,
        label="recammaster_v2v",
    )

    enhanced_shot = {
        "id": "smoke_m5_post_render",
        "preset_id": "dolly_push_in",
        "prompt": "Cinema test scene with crisp architectural edges and smooth dolly motion",
        "negative_prompt": "flicker, wobble, artifacts",
        "params": {
            "engine_backend": "wan22_i2v",
            "aspect_ratio": "16:9",
            "duration_sec": 5,
            "fps": 16,
            "motion_intensity": 0.85,
            "lens_mm": 35,
            "quality_mode": "fast_draft",
            "upscale_2x": True,
            "interpolate_fps": 48,
        },
    }
    enhanced = _invoke_compile_i2v(
        compiler,
        shot=enhanced_shot,
        preset=preset,
        tier="tier_pro_24g",
        seed=202654,
        start_frame_name="smoke_m5_start.png",
    )
    if SHA256_HEX_RE.fullmatch(enhanced.workflow_hash) is None:
        raise AssertionError(
            f"Post-render enhanced compile invalid workflow_hash: {enhanced.workflow_hash!r}"
        )
    _assert_wan22_moe_graph(
        compiled=enhanced,
        tier="tier_pro_24g",
        expected_loader="UNETLoader",
        expect_distill=True,
    )
    if "realesrgan_x4plus" not in enhanced.required_model_ids:
        raise AssertionError(
            "Post-render upscale_2x=True missing 'realesrgan_x4plus' in required_model_ids: "
            f"{enhanced.required_model_ids}"
        )
    if "rife_v4" not in enhanced.required_model_ids:
        raise AssertionError(
            "Post-render interpolate_fps=48 missing 'rife_v4' in required_model_ids: "
            f"{enhanced.required_model_ids}"
        )
    if (
        "upscale_2x" in enhanced.resolved_params
        and enhanced.resolved_params["upscale_2x"] is not True
    ):
        raise AssertionError(
            "Expected resolved_params.upscale_2x=True, "
            f"got {enhanced.resolved_params['upscale_2x']!r}"
        )
    if (
        "interpolate_fps" in enhanced.resolved_params
        and int(enhanced.resolved_params["interpolate_fps"]) != 48
    ):
        raise AssertionError(
            "Expected resolved_params.interpolate_fps=48, "
            f"got {enhanced.resolved_params['interpolate_fps']!r}"
        )

    distinct_signatures = {
        ltx_a.model_signature,
        uni3c_a.model_signature,
        recam_a.model_signature,
        enhanced.model_signature,
    }
    if len(distinct_signatures) != 4:
        raise AssertionError(
            f"Expected 4 distinct model_signatures across M5 backends, got {distinct_signatures}"
        )

    summary: dict[str, Any] = {
        "templates_validated": list(M5_WORKFLOW_TEMPLATES),
        "ltx_audio": {
            "template_name": ltx_a.template_name,
            "two_stage_hd": True,
            "stage1_width": int(ltx_resolved["stage1_width"]),
            "stage1_height": int(ltx_resolved["stage1_height"]),
            "width": ltx_width,
            "height": ltx_height,
            "stride": int(ltx_resolved.get("stride", 32)),
            "frame_count": ltx_frame_count,
            "audio_mode": "ltx_native",
            "enable_audio": True,
            "model_signature": ltx_a.model_signature,
            "workflow_hash": ltx_a.workflow_hash,
            "required_model_ids": list(ltx_a.required_model_ids),
            "tier_mid_12g_width": int(ltx_mid.resolved_params["width"]),
            "tier_mid_12g_height": int(ltx_mid.resolved_params["height"]),
            "tier_mid_12g_model_signature": ltx_mid.model_signature,
            "tier_mid_12g_required_model_ids": list(ltx_mid.required_model_ids),
        },
        "uni3c_3dcam": {
            "template_name": uni3c_a.template_name,
            "keyframe_count": len(custom_keyframes),
            "frame_count": uni3c_frame_count,
            "trajectory_frames": len(uni3c_matrices),
            "model_signature": uni3c_a.model_signature,
            "workflow_hash": uni3c_a.workflow_hash,
            "required_model_ids": list(uni3c_a.required_model_ids),
            "extrinsics_validation": uni3c_matrix_report,
        },
        "recammaster_v2v": {
            "template_name": recam_a.template_name,
            "source_video_filename": "source_clip.mp4",
            "keyframe_count": len(custom_keyframes),
            "frame_count": recam_frame_count,
            "trajectory_frames": len(recam_matrices),
            "model_signature": recam_a.model_signature,
            "workflow_hash": recam_a.workflow_hash,
            "required_model_ids": list(recam_a.required_model_ids),
            "extrinsics_validation": recam_matrix_report,
        },
        "post_render_compilation": {
            "template_name": enhanced.template_name,
            "upscale_2x": True,
            "interpolate_fps": 48,
            "model_signature": enhanced.model_signature,
            "workflow_hash": enhanced.workflow_hash,
            "required_model_ids": list(enhanced.required_model_ids),
        },
    }
    return summary, uni3c_matrices, ltx_width, ltx_height, ltx_frame_count


def _run_m5_cuda_tensor_validation_sync(
    gpu: GpuEnvironment | None,
    torch_mod: Any,
    *,
    ltx_width: int,
    ltx_height: int,
    ltx_frame_count: int,
    extrinsic_matrices: list[list[list[float]]],
) -> dict[str, Any]:
    """Verify 32px-aligned LTX latent shapes and 4x4 extrinsic R @ R.T == I on CUDA."""
    device = torch_mod.device("cuda:0")
    use_bf16 = (
        gpu.bf16_supported
        if gpu is not None
        else bool(
            hasattr(torch_mod.cuda, "is_bf16_supported") and torch_mod.cuda.is_bf16_supported()
        )
    )
    latent_dtype = torch_mod.bfloat16 if use_bf16 else torch_mod.float16
    dtype_label = "bfloat16" if use_bf16 else "float16"

    gc.collect()
    torch_mod.cuda.synchronize(device)
    torch_mod.cuda.empty_cache()
    baseline_alloc_mb = round(torch_mod.cuda.memory_allocated(device) / (1024**2), 2)

    if ltx_width % 32 != 0 or ltx_height % 32 != 0:
        raise AssertionError(
            f"LTX CUDA latent validation requires 32px dimensions, got {ltx_width}x{ltx_height}"
        )

    # LTX-2.3 3D VAE uses 32x spatial and 8x temporal compression with 128 latent channels.
    t_lat = max(1, (ltx_frame_count - 1) // 8 + 1)
    h_lat = ltx_height // 32
    w_lat = ltx_width // 32

    ltx_latents: Any = None
    proj_weight: Any = None
    proj_out: Any = None
    extrinsics: Any = None
    rot: Any = None
    gram: Any = None
    eye3: Any = None
    dets: Any = None
    inv_prod: Any = None
    eye4: Any = None

    try:
        with torch_mod.no_grad():
            ltx_latents = torch_mod.randn(
                (1, 128, t_lat, h_lat, w_lat),
                device=device,
                dtype=latent_dtype,
            )
            proj_weight = (
                torch_mod.randn((128, 128, 1, 1, 1), device=device, dtype=latent_dtype) * 0.02
            )
            proj_out = torch_mod.nn.functional.conv3d(ltx_latents, proj_weight)

            # Use float32 on CUDA for batched determinant and matrix inversion precision.
            extrinsics = torch_mod.tensor(
                extrinsic_matrices,
                device=device,
                dtype=torch_mod.float32,
            )
            rot = extrinsics[:, :3, :3]
            gram = torch_mod.bmm(rot, rot.transpose(1, 2))
            eye3 = torch_mod.eye(3, device=device, dtype=torch_mod.float32).unsqueeze(0)
            dets = torch_mod.linalg.det(rot)
            inv_prod = torch_mod.bmm(extrinsics, torch_mod.linalg.inv(extrinsics))
            eye4 = torch_mod.eye(4, device=device, dtype=torch_mod.float32).unsqueeze(0)

            torch_mod.cuda.synchronize(device)

            latent_shape = [int(dim) for dim in proj_out.shape]
            expected_latent_shape = [1, 128, t_lat, h_lat, w_lat]
            if latent_shape != expected_latent_shape:
                raise AssertionError(
                    f"CUDA LTX latent shape mismatch: {latent_shape} != {expected_latent_shape}"
                )
            if not bool(proj_out.is_cuda) or not bool(torch_mod.isfinite(proj_out).all().item()):
                raise AssertionError(
                    "CUDA LTX 32px latent tensor validation produced invalid output"
                )

            expected_batch_shape = [len(extrinsic_matrices), 4, 4]
            actual_batch_shape = [int(dim) for dim in extrinsics.shape]
            if actual_batch_shape != expected_batch_shape or not bool(extrinsics.is_cuda):
                raise AssertionError(
                    f"CUDA extrinsic batch shape mismatch: {actual_batch_shape} != "
                    f"{expected_batch_shape}"
                )

            max_ortho_error = float((gram - eye3).abs().max().item())
            max_det_error = float((dets - 1.0).abs().max().item())
            max_se3_inv_error = float((inv_prod - eye4).abs().max().item())
            if max_ortho_error >= M5_EXTRINSIC_ORTHO_TOLERANCE:
                raise AssertionError(f"CUDA batched R @ R.T != I: max_error={max_ortho_error:.6e}")
            if max_det_error >= M5_EXTRINSIC_ORTHO_TOLERANCE:
                raise AssertionError(f"CUDA batched det(R) != 1.0: max_error={max_det_error:.6e}")
            if max_se3_inv_error >= M5_EXTRINSIC_ORTHO_TOLERANCE:
                raise AssertionError(
                    f"CUDA batched T @ inv(T) != I_4: max_error={max_se3_inv_error:.6e}"
                )
    finally:
        del ltx_latents, proj_weight, proj_out
        del extrinsics, rot, gram, eye3, dets, inv_prod, eye4
        gc.collect()
        torch_mod.cuda.empty_cache()
        torch_mod.cuda.synchronize(device)

    post_alloc_mb = round(torch_mod.cuda.memory_allocated(device) / (1024**2), 2)
    alloc_delta_mb = round(abs(post_alloc_mb - baseline_alloc_mb), 2)
    if alloc_delta_mb > POST_PURGE_ALLOCATED_TOLERANCE_MB:
        raise AssertionError(
            f"M5 CUDA tensor validation leaked VRAM after empty_cache(): "
            f"delta={alloc_delta_mb} MiB (limit {POST_PURGE_ALLOCATED_TOLERANCE_MB} MiB)"
        )

    return {
        "executed": True,
        "latent_dtype": dtype_label,
        "ltx_latent_shape": [1, 128, t_lat, h_lat, w_lat],
        "ltx_reconstructed_spatial": [w_lat * 32, h_lat * 32],
        "extrinsic_batch_shape": [len(extrinsic_matrices), 4, 4],
        "cuda_max_ortho_error": round(max_ortho_error, 8),
        "cuda_max_det_error": round(max_det_error, 8),
        "cuda_max_se3_inv_error": round(max_se3_inv_error, 8),
        "baseline_allocated_mb": baseline_alloc_mb,
        "post_purge_allocated_mb": post_alloc_mb,
        "allocated_delta_mb": alloc_delta_mb,
        "empty_cache_verified": True,
    }


async def run_m5_advanced_camera_and_enhancements_check(
    gpu: GpuEnvironment | None,
    torch_mod: Any,
    cache_dir: Path,
) -> dict[str, Any]:
    """Check 8: validate M5 templates, LTX/Uni3C/ReCamMaster compiles, FFmpeg post-render, CUDA."""
    presets = await asyncio.to_thread(load_presets_registry, REPO_ROOT / "registry")
    if "dolly_push_in" not in presets:
        raise AssertionError("Preset 'dolly_push_in' is missing from registry/presets.json")
    preset = presets["dolly_push_in"]

    (
        compile_report,
        uni3c_matrices,
        ltx_width,
        ltx_height,
        ltx_frame_count,
    ) = await asyncio.to_thread(
        _compile_m5_workflows_sync,
        REPO_ROOT / "engine" / "workflows",
        preset,
    )

    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise AssertionError("ffmpeg binary was not found on PATH")
    if find_ffprobe() is None:
        raise AssertionError("ffprobe binary was not found on PATH")

    tmp_dir = Path(
        await asyncio.to_thread(
            tempfile.mkdtemp,
            prefix="rigslate_m5_post_smoke_",
        )
    )
    dest_mp4 = cache_dir / "artifacts" / "m5_post_render_enhanced_smoke.mp4"

    try:
        # 1) Silent source clip must never fabricate a synthetic audio track.
        silent_src_mp4 = await _generate_lavfi_clip_mp4(
            ffmpeg_bin=ffmpeg_bin,
            lavfi_filter=(
                f"testsrc2=size={M5_POST_SRC_WIDTH}x{M5_POST_SRC_HEIGHT}:rate={M5_POST_SRC_FPS}"
            ),
            dest_mp4=tmp_dir / "m5_src_silent_416x240_16fps.mp4",
            duration_sec=M5_POST_SRC_DURATION_SEC,
        )
        silent_enhanced = await apply_post_render_enhancements(
            silent_src_mp4,
            tmp_dir / "m5_enhanced_silent.mp4",
            upscale_2x=True,
            interpolate_fps=48,
            enable_audio=True,
        )
        silent_streams = await _ffprobe_all_streams(silent_enhanced)
        if silent_streams["audio_streams"]:
            raise AssertionError(
                "apply_post_render_enhancements fabricated audio for a silent source clip"
            )

        # 2) Audible source clip must preserve stereo AAC audio across 2x upscale + 48 fps.
        src_mp4 = await _generate_lavfi_clip_mp4(
            ffmpeg_bin=ffmpeg_bin,
            lavfi_filter=(
                f"testsrc2=size={M5_POST_SRC_WIDTH}x{M5_POST_SRC_HEIGHT}:rate={M5_POST_SRC_FPS}"
            ),
            dest_mp4=tmp_dir / "m5_src_audio_416x240_16fps.mp4",
            duration_sec=M5_POST_SRC_DURATION_SEC,
            audio_freq_hz=440,
            audio_gain_db=-6.0,
        )
        src_probe = await probe_media(src_mp4)
        if (src_probe.get("width"), src_probe.get("height")) != (
            M5_POST_SRC_WIDTH,
            M5_POST_SRC_HEIGHT,
        ):
            raise AssertionError(
                f"Source test clip dimensions mismatch: {src_probe.get('width')}x"
                f"{src_probe.get('height')} != {M5_POST_SRC_WIDTH}x{M5_POST_SRC_HEIGHT}"
            )

        enhanced_path = await apply_post_render_enhancements(
            src_mp4,
            dest_mp4,
            upscale_2x=True,
            interpolate_fps=48,
            enable_audio=True,
        )
    finally:
        await asyncio.to_thread(shutil.rmtree, tmp_dir, ignore_errors=True)

    if not await asyncio.to_thread(enhanced_path.is_file):
        raise AssertionError(f"Post-render enhanced MP4 not found at {enhanced_path}")

    codec_summary = await validate_video_codec(enhanced_path)
    media_probe = await probe_media(enhanced_path)
    probed_streams = await _ffprobe_all_streams(enhanced_path)

    video_streams = probed_streams["video_streams"]
    audio_streams = probed_streams["audio_streams"]
    if not video_streams:
        raise AssertionError("Post-render enhanced MP4 contains no video stream")
    if not audio_streams:
        raise AssertionError("Post-render enhanced MP4 contains no audio stream")

    v_stream = video_streams[0]
    a_stream = audio_streams[0]
    video_codec = str(v_stream.get("codec_name") or "")
    video_pix_fmt = str(v_stream.get("pix_fmt") or "")
    video_width = int(v_stream.get("width") or 0)
    video_height = int(v_stream.get("height") or 0)
    audio_codec = str(a_stream.get("codec_name") or "")
    audio_sample_rate = int(a_stream.get("sample_rate") or 0)
    audio_channels = int(a_stream.get("channels") or 0)

    raw_fps = media_probe.get("fps")
    probed_fps: float | None = (
        float(raw_fps)
        if isinstance(raw_fps, (int, float)) and not isinstance(raw_fps, bool)
        else _parse_ffprobe_rate(v_stream.get("avg_frame_rate"))
        or _parse_ffprobe_rate(v_stream.get("r_frame_rate"))
    )

    if video_codec != "h264":
        raise AssertionError(f"Expected enhanced video codec h264, got {video_codec!r}")
    if video_pix_fmt != "yuv420p":
        raise AssertionError(f"Expected enhanced video pix_fmt yuv420p, got {video_pix_fmt!r}")
    if (video_width, video_height) != (M5_POST_EXPECTED_WIDTH, M5_POST_EXPECTED_HEIGHT):
        raise AssertionError(
            f"Expected 2x upscaled dimensions {M5_POST_EXPECTED_WIDTH}x{M5_POST_EXPECTED_HEIGHT}, "
            f"got {video_width}x{video_height}"
        )
    if probed_fps is None or abs(probed_fps - M5_POST_EXPECTED_FPS) > M5_POST_FPS_TOLERANCE:
        raise AssertionError(
            f"Expected interpolated frame rate {M5_POST_EXPECTED_FPS} fps "
            f"(+/- {M5_POST_FPS_TOLERANCE}), got {probed_fps!r}"
        )
    if audio_codec != "aac":
        raise AssertionError(f"Expected enhanced audio codec aac, got {audio_codec!r}")
    if audio_channels != 2 or audio_sample_rate <= 0:
        raise AssertionError(
            "Expected stereo AAC audio stream (channels=2, sample_rate>0), "
            f"got channels={audio_channels}, sample_rate={audio_sample_rate}"
        )

    faststart_info = await asyncio.to_thread(_verify_mp4_faststart_sync, enhanced_path)
    non_black_info = await verify_video_non_black(enhanced_path, min_mean_luma=MIN_NON_BLACK_LUMA)
    if non_black_info.get("non_black") is not True:
        raise AssertionError(
            f"verify_video_non_black rejected post-render enhanced MP4: {non_black_info}"
        )
    enhanced_vol = await detect_audio_volume(enhanced_path)
    if enhanced_vol.get("audible") is not True:
        raise AssertionError(f"Post-render preserved audio is not audible: {enhanced_vol}")

    mp4_sha256 = await compute_sha256(enhanced_path)
    mp4_size_bytes = await asyncio.to_thread(lambda: enhanced_path.stat().st_size)

    ffmpeg_post_report: dict[str, Any] = {
        "mp4_path": str(enhanced_path),
        "silent_source_no_fake_audio": True,
        "source_dimensions": [M5_POST_SRC_WIDTH, M5_POST_SRC_HEIGHT],
        "source_fps": M5_POST_SRC_FPS,
        "video_stream": {
            "codec_name": video_codec,
            "pix_fmt": video_pix_fmt,
            "width": video_width,
            "height": video_height,
            "fps": probed_fps,
        },
        "audio_stream": {
            "codec_name": audio_codec,
            "sample_rate": audio_sample_rate,
            "channels": audio_channels,
            "audible": enhanced_vol.get("audible"),
            "mean_volume_db": enhanced_vol.get("mean_volume_db"),
        },
        "faststart": faststart_info,
        "luminance": non_black_info,
        "codec_validation": codec_summary,
        "file_size_bytes": mp4_size_bytes,
        "sha256": mp4_sha256,
    }

    cuda_available = torch_mod is not None and bool(torch_mod.cuda.is_available())
    if cuda_available:
        cuda_tensor_report = await asyncio.to_thread(
            _run_m5_cuda_tensor_validation_sync,
            gpu,
            torch_mod,
            ltx_width=ltx_width,
            ltx_height=ltx_height,
            ltx_frame_count=ltx_frame_count,
            extrinsic_matrices=uni3c_matrices,
        )
    else:
        cuda_tensor_report = {
            "executed": False,
            "reason": "cuda_unavailable",
        }

    return {
        **compile_report,
        "ffmpeg_post_render_enhancement": ffmpeg_post_report,
        "cuda_tensor_validation": cuda_tensor_report,
    }


def _create_probe_png_sync(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), color=(82, 124, 168))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    dest.write_bytes(buf.getvalue())
    return dest


async def run_comfyui_live_check(
    comfyui_url: str,
    cache_dir: Path,
    *,
    allow_lan: bool = False,
    upload_image_path: Path | None = None,
) -> dict[str, Any]:
    """Optional check: validate live ComfyUI endpoints via ComfyUIAdapter."""
    validated_url = validate_engine_url(comfyui_url, allow_lan=allow_lan)
    nodes_manifest_path = REPO_ROOT / "engine" / "nodes_manifest.json"
    nodes_manifest: dict[str, Any] | None = None
    if await asyncio.to_thread(nodes_manifest_path.is_file):
        nodes_manifest = await asyncio.to_thread(
            lambda: json.loads(nodes_manifest_path.read_text(encoding="utf-8"))
        )

    adapter = ComfyUIAdapter(
        base_url=validated_url,
        allow_lan=allow_lan,
        timeout_sec=30.0,
        nodes_manifest=nodes_manifest,
    )

    health = await adapter.health()
    if not health.connected:
        raise AssertionError(f"ComfyUI /system_stats health probe failed for {validated_url}")

    object_info = await adapter.get_object_info(refresh=True)
    if not object_info:
        raise AssertionError(
            f"ComfyUI /object_info returned an empty node registry at {validated_url}"
        )

    cycle4_nodes_present = {
        node_name: node_name in object_info for node_name in CYCLE4_COMFYUI_CORE_NODES
    }
    combo_inventory: dict[str, Any] = {}
    for class_type, input_name, bucket_label in COMFYUI_COMBO_PROBE_SPECS:
        options = _extract_combo_options(object_info, class_type, input_name)
        combo_inventory[bucket_label] = {
            "node_present": class_type in object_info,
            "option_count": len(options) if options is not None else 0,
            "sample": options[:5] if options is not None else [],
        }

    probe_image = upload_image_path
    if probe_image is None or not await asyncio.to_thread(probe_image.is_file):
        probe_image = await asyncio.to_thread(
            _create_probe_png_sync,
            cache_dir / "artifacts" / "comfyui_upload_probe.png",
        )

    uploaded_name = await adapter.upload_image(probe_image)
    if not uploaded_name.strip():
        raise AssertionError("ComfyUI /upload/image returned an empty filename")

    await adapter.free_memory(unload_models=True)

    return {
        "url": validated_url,
        "connected": health.connected,
        "vram_used_mb": health.vram_used_mb,
        "vram_total_mb": health.vram_total_mb,
        "object_info_node_count": len(object_info),
        "missing_nodes_count": len(health.missing_nodes),
        "missing_nodes_sample": health.missing_nodes[:10],
        "cycle4_core_nodes_present": cycle4_nodes_present,
        "combo_inventory": combo_inventory,
        "uploaded_image_name": uploaded_name,
        "free_memory_ok": True,
    }


async def _execute_check(name: str, coro: Any) -> CheckResult:
    start = time.monotonic()
    try:
        details = await coro
    except Exception as exc:
        elapsed_ms = round((time.monotonic() - start) * 1000.0)
        return CheckResult(
            name=name,
            status="failed",
            duration_ms=elapsed_ms,
            details={},
            error=f"{type(exc).__name__}: {exc}",
        )
    elapsed_ms = round((time.monotonic() - start) * 1000.0)
    return CheckResult(
        name=name,
        status="passed",
        duration_ms=elapsed_ms,
        details=details,
        error=None,
    )


async def run_smoke_suite(
    *,
    cache_dir: Path,
    comfyui_url: str | None = None,
    allow_lan_engine: bool = False,
    hf_probe_url: str | None = None,
    offline: bool = False,
    skip_m4_checks: bool = False,
    skip_m5_checks: bool = False,
) -> dict[str, Any]:
    """Run all GPU smoke checks and persist gpu_smoke_report.json to cache_dir."""
    started_at = _utc_now_iso()
    suite_start = time.monotonic()

    gpu, torch_mod = await asyncio.to_thread(detect_cuda_gpu)

    results: list[CheckResult] = [
        await _execute_check(
            "hardware_profiler_check",
            run_hardware_profiler_check(gpu, cache_dir),
        ),
        await _execute_check(
            "workflow_compiler_check",
            run_workflow_compiler_check(),
        ),
        await _execute_check(
            "model_downloader_check",
            run_model_downloader_check(
                cache_dir,
                hf_probe_url=hf_probe_url,
                offline=offline,
            ),
        ),
        await _execute_check(
            "cuda_tensor_and_vram_guard_check",
            run_cuda_tensor_and_vram_guard_check(gpu, torch_mod),
        ),
        await _execute_check(
            "video_encode_and_codec_check",
            run_video_encode_and_codec_check(gpu, torch_mod, cache_dir),
        ),
    ]

    poster_path: Path | None = None
    video_check = results[-1]
    if video_check.status == "passed":
        raw_poster = video_check.details.get("poster_path")
        if isinstance(raw_poster, str) and raw_poster:
            poster_path = Path(raw_poster)

    cleaned_comfyui_url = comfyui_url.strip() if comfyui_url and comfyui_url.strip() else None

    if not skip_m4_checks:
        results.append(
            await _execute_check(
                "mixed_10_job_low_vram_check",
                run_mixed_10_job_low_vram_check(
                    gpu,
                    torch_mod,
                    comfyui_url=cleaned_comfyui_url,
                    allow_lan=allow_lan_engine,
                ),
            )
        )
        results.append(
            await _execute_check(
                "timeline_reel_export_check",
                run_timeline_reel_export_check(cache_dir),
            )
        )

    if not skip_m5_checks:
        results.append(
            await _execute_check(
                "m5_advanced_camera_and_enhancements_check",
                run_m5_advanced_camera_and_enhancements_check(
                    gpu,
                    torch_mod,
                    cache_dir,
                ),
            )
        )

    if cleaned_comfyui_url is not None:
        results.append(
            await _execute_check(
                "comfyui_live_check",
                run_comfyui_live_check(
                    cleaned_comfyui_url,
                    cache_dir,
                    allow_lan=allow_lan_engine,
                    upload_image_path=poster_path,
                ),
            )
        )

    overall_passed = all(item.status == "passed" for item in results)
    completed_at = _utc_now_iso()
    duration_ms = round((time.monotonic() - suite_start) * 1000.0)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "overall_status": "passed" if overall_passed else "failed",
        "started_at": started_at,
        "completed_at": completed_at,
        "duration_ms": duration_ms,
        "cache_dir": str(cache_dir),
        "gpu": asdict(gpu),
        "checks": {
            item.name: {
                "status": item.status,
                "duration_ms": item.duration_ms,
                "details": item.details,
                "error": item.error,
            }
            for item in results
        },
    }

    report_path = cache_dir / REPORT_FILENAME
    await write_sidecar_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rigslate-gpu-smoke",
        description=(
            "Run the RigSlate CUDA GPU smoke suite and write gpu_smoke_report.json "
            "to the configured cache directory."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help=(
            "Persistent directory for cached probe files, rendered artifacts, and "
            "gpu_smoke_report.json (defaults to RIGSLATE_CACHE_DIR, "
            "/content/drive/MyDrive/RigSlateCache when mounted, or system temp dir)."
        ),
    )
    parser.add_argument(
        "--comfyui-url",
        default=None,
        help=(
            "Optional live loopback ComfyUI URL (e.g. http://127.0.0.1:8188) to verify "
            "/system_stats, /object_info, /upload/image, and /free via ComfyUIAdapter."
        ),
    )
    parser.add_argument(
        "--allow-lan-engine",
        action="store_true",
        help="Allow a non-loopback ComfyUI URL when --comfyui-url targets a LAN host.",
    )
    parser.add_argument(
        "--hf-probe-url",
        default=None,
        help="Optional override ungated Hugging Face .safetensors URL for Range resume testing.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live Hugging Face network Range probe and run local loopback resume tests only.",
    )
    parser.add_argument(
        "--skip-m4-checks",
        action="store_true",
        help=(
            "Skip the M4 10-job mixed low-VRAM stress check and FFmpeg rough-cut "
            "timeline reel export check."
        ),
    )
    parser.add_argument(
        "--skip-m5-checks",
        action="store_true",
        help=(
            "Skip the M5 advanced camera (LTX-2.3 audio, Uni3C 3D path, ReCamMaster V2V) "
            "and FFmpeg post-render enhancement check."
        ),
    )
    parser.add_argument(
        "--json-stdout",
        action="store_true",
        help="Print the complete JSON report to stdout after writing gpu_smoke_report.json.",
    )
    return parser


def _print_human_summary(report: dict[str, Any]) -> None:
    gpu_info = report["gpu"]
    print(
        f"RigSlate GPU Smoke Suite | GPU: {gpu_info['name']} "
        f"({gpu_info['vram_total_mb']} MiB total, tier={gpu_info['detected_tier']})"
    )
    for check_name, payload in report["checks"].items():
        status_label = str(payload["status"]).upper()
        line = f"  [{status_label}] {check_name} ({payload['duration_ms']} ms)"
        if payload.get("error"):
            line = f"{line} -> {payload['error']}"
        print(line)
    print(f"Overall: {str(report['overall_status']).upper()} | Report: {report['report_path']}")


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    cache_dir = resolve_cache_dir(args.cache_dir)

    try:
        report = asyncio.run(
            run_smoke_suite(
                cache_dir=cache_dir,
                comfyui_url=args.comfyui_url,
                allow_lan_engine=bool(args.allow_lan_engine),
                hf_probe_url=args.hf_probe_url,
                offline=bool(args.offline),
                skip_m4_checks=bool(args.skip_m4_checks),
                skip_m5_checks=bool(args.skip_m5_checks),
            )
        )
    except CudaRuntimeRequiredError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_NO_CUDA_GPU

    if args.json_stdout:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human_summary(report)

    return EXIT_OK if report["overall_status"] == "passed" else EXIT_CHECK_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
