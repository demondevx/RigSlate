"""Reproducible CUDA GPU end-to-end audio and shot-chaining runner for RigSlate.

Usage:
    python -m tests.gpu_smoke.c3_audio_chaining_e2e_runner \\
        --comfyui-url http://127.0.0.1:8188 \\
        --cache-dir /content/drive/MyDrive/RigSlateCache \\
        --out-dir /content/drive/MyDrive/RigSlateCache/demos_c3 \\
        [--only take1|take2|take3|all]

Executes the full Cycle-3 audio and shot-chaining pipeline against a live loopback
ComfyUI runtime on an attached NVIDIA CUDA GPU:
  1. Verifies NVIDIA CUDA GPU presence via nvidia-smi (exits with code 2 if absent),
     detects GPU SKU and HardwareTierId, and verifies ComfyUI is on a CUDA device.
  2. Compiles RigSlate's real Wan 2.1 I2V, MMAudio V2A, and LTX-2.3 Native Joint AV
     workflows through WorkflowCompiler and validates every node class_type, required
     input, provided input key, and edge reference against live GET /object_info.
  3. Take 1: renders Wan 2.1 dolly_push_in -> flushes VRAM via POST /free -> synthesizes
     synchronized Foley via MMAudio V2A -> muxes take1_wan21_mmaudio.mp4.
  4. Take 2 + Chained Reel: extracts exact final frame from Take 1 via
     extract_last_frame_png -> renders Wan 2.1 low_arc_reveal continuation + MMAudio
     Foley into take2_extended_mmaudio.mp4 -> stitches both takes with a 150 ms audio
     crossfade via export_rough_cut_reel into chained_reel_crossfade.mp4.
  5. Take 3: flushes VRAM -> renders LTX-2.3 22B Distilled native joint audio+video into
     take3_ltx23_native_av.mp4.
  6. Runs real media verification (probe_media, detect_audio_volume,
     verify_video_non_black, keyframe extraction, and pixel motion diff) on every MP4
     and writes c3_audio_e2e_report.json.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import os
import platform
import re
import shutil
import sys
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
from rigslate_server.compiler.workflow_compiler import (  # noqa: E402
    DEFAULT_AUDIO_CFG,
    DEFAULT_AUDIO_NEGATIVE_PROMPT,
    DEFAULT_AUDIO_STEPS,
    DEFAULT_NEGATIVE_PROMPT,
    CompiledWorkflow,
    WorkflowCompiler,
)
from rigslate_server.engines.base import OutputRef  # noqa: E402
from rigslate_server.engines.comfyui_adapter import (  # noqa: E402
    ComfyUIAdapter,
    is_cuda_oom_message,
)
from rigslate_server.errors import RigSlateError  # noqa: E402
from rigslate_server.hardware.profiler import (  # noqa: E402
    classify_tier,
    probe_gpu_nvidia_smi,
)
from rigslate_server.media.ffmpeg import (  # noqa: E402
    AUDIO_AUDIBLE_THRESHOLD_DB,
    TimelineClipSpec,
    compute_sha256,
    detect_audio_volume,
    export_rough_cut_reel,
    extract_last_frame_png,
    extract_poster_jpeg,
    find_ffmpeg,
    mux_video_and_audio_atomic,
    probe_media,
    remux_mp4_atomic,
    snap_to_stride,
    verify_video_non_black,
    write_sidecar_json,
)
from rigslate_server.schemas import HardwareTierId  # noqa: E402
from rigslate_server.security import validate_engine_url  # noqa: E402

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NO_CUDA_GPU = 2

OnlyTarget = Literal["take1", "take2", "take3", "all"]

DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
DEFAULT_CACHE_DIR = Path("/content/drive/MyDrive/RigSlateCache")
DEFAULT_DURATION_SEC = 4
DEFAULT_WAN_WIDTH = 832
DEFAULT_WAN_HEIGHT = 480
DEFAULT_WAN_FPS = 16
DEFAULT_LTX_WIDTH = 832
DEFAULT_LTX_HEIGHT = 480
DEFAULT_LTX_FPS = 24
DEFAULT_SEED = 20260501
DEFAULT_TIMEOUT_SEC = 1200.0
DEFAULT_CROSSFADE_MS = 150

TAKE1_PRESET_ID = "dolly_push_in"
TAKE2_PRESET_ID = "low_arc_reveal"
TAKE3_PRESET_ID = "dolly_push_in"

_PRESET_ALIASES: dict[str, str] = {
    "low_angle_arc": "low_arc_reveal",
}

DEFAULT_TAKE1_PROMPT = (
    "lone figure walking down a rain-drenched neon Tokyo street at night, glowing kanji signs "
    "reflecting in dark puddles on wet asphalt, gentle mist and falling rain, 35mm cinema camera"
)
DEFAULT_TAKE1_AUDIO_PROMPT = (
    "steady rain falling on wet neon Tokyo asphalt, footsteps splashing in puddles, "
    "distant city traffic and neon electrical hum"
)
DEFAULT_TAKE2_PROMPT = (
    "continuous low-angle cinematic arc orbit around the lone figure walking down the "
    "rain-drenched neon Tokyo street, wet reflections, steam rising"
)
DEFAULT_TAKE2_AUDIO_PROMPT = (
    "continuous rain pattering on wet neon Tokyo asphalt, footsteps splashing through puddles, "
    "hissing street steam vent, distant city traffic and neon hum"
)
DEFAULT_TAKE3_PROMPT = (
    "Slow cinematic dolly push-in along a rain-drenched neon Tokyo street at night as puddles "
    "ripple under falling rain, footsteps echo on wet pavement, and distant city traffic hums "
    "softly"
)
DEFAULT_TAKE3_AUDIO_PROMPT = (
    "falling rain pattering on puddles, footsteps echoing on wet pavement, "
    "distant city traffic humming softly"
)

TAKE1_FILENAME = "take1_wan21_mmaudio.mp4"
TAKE1_LAST_FRAME_FILENAME = "take1_last_frame.png"
TAKE2_FILENAME = "take2_extended_mmaudio.mp4"
CHAINED_REEL_FILENAME = "chained_reel_crossfade.mp4"
TAKE3_FILENAME = "take3_ltx23_native_av.mp4"
REPORT_FILENAME = "c3_audio_e2e_report.json"

MIN_VERIFIED_DURATION_MS = 1500
MIN_AUDIBLE_MEAN_DB = AUDIO_AUDIBLE_THRESHOLD_DB
MIN_MOTION_DIFF_MEAN = 1.0
MIN_IMAGE_LUMA = 4.0

# Model loader input keys whose combo lists represent installed weight files in ComfyUI.
_MODEL_COMBO_INPUT_KEYS: frozenset[str] = frozenset(
    {
        "ckpt_name",
        "unet_name",
        "clip_name",
        "vae_name",
        "lora_name",
        "text_encoder",
        "mmaudio_model",
        "vae_model",
        "synchformer_model",
        "clip_model",
    }
)
_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".webm", ".mov", ".mkv", ".avi"})
_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".flac", ".wav", ".mp3", ".ogg", ".m4a", ".aac"})
_L4_TOKEN_RE = re.compile(r"\bL4\b", re.IGNORECASE)
_G4_TOKEN_RE = re.compile(r"\b(?:G4|RTX\s+PRO\s+6000|B200)\b", re.IGNORECASE)


class CudaRuntimeRequiredError(RuntimeError):
    """Raised when no NVIDIA CUDA GPU is attached or ComfyUI is not using CUDA."""


class ObjectInfoValidationError(RuntimeError):
    """Raised when compiled RigSlate workflow graphs fail live /object_info validation."""


@dataclass(frozen=True, slots=True)
class GpuTelemetry:
    """NVIDIA CUDA GPU telemetry and derived RigSlate execution tiers."""

    name: str
    sku: str
    vram_total_mb: int
    vram_free_mb: int
    effective_vram_mb: int
    detected_tier: HardwareTierId
    wan_compile_tier: HardwareTierId
    ltx_compile_tier: HardwareTierId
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
class StepTiming:
    """Sampling progress timestamp captured from ComfyUI WebSocket events."""

    step: int
    total_steps: int
    elapsed_sec: float


@dataclass(frozen=True, slots=True)
class Mp4VerificationResult:
    """Full media, audio loudness, non-black, and motion verification record for one MP4."""

    slug: str
    path: str
    size_bytes: int
    sha256: str
    width: int
    height: int
    duration_ms: int
    fps: float | None
    video_codec: str
    audio_codec: str
    audio_sample_rate: int
    audio_channels: int | None
    has_audio: bool
    audible: bool
    mean_volume_db: float
    max_volume_db: float | None
    non_black: bool
    mean_luma: float
    min_luma: float
    max_luma: float
    motion_diff_mean: float
    motion_diff_start_to_mid: float
    motion_diff_mid_to_end: float
    keyframes: dict[str, str]
    render_sec: float


@dataclass(frozen=True, slots=True)
class RunnerConfig:
    """Resolved CLI parameters for a Cycle-3 audio and shot-chaining E2E run."""

    comfyui_url: str
    cache_dir: Path
    out_dir: Path
    only: OnlyTarget
    start_frame: Path | None
    comfyui_input_dir: Path | None
    duration_sec: int
    wan_width: int
    wan_height: int
    wan_fps: int
    ltx_width: int
    ltx_height: int
    ltx_fps: int
    audio_steps: int
    audio_cfg: float
    seed: int
    timeout_sec: float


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


def detect_cuda_gpu() -> GpuTelemetry:
    """Require an attached NVIDIA CUDA GPU via nvidia-smi and classify active tiers."""
    gpu_info = probe_gpu_nvidia_smi()
    if gpu_info is None:
        raise CudaRuntimeRequiredError(
            "No NVIDIA CUDA GPU detected via nvidia-smi. CPU fallback is forbidden; "
            "attach an NVIDIA CUDA GPU runtime (L4, A100, H100, G4, or RTX) and rerun."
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
    sku = detect_gpu_sku(gpu_name)

    # Wan 2.1 standard quality requires tier_std_16g or tier_pro_24g so LightX2V LoRA is not
    # forced when only base FP8 Wan 2.1 weights are present in the cache.
    wan_compile_tier: HardwareTierId = (
        "tier_pro_24g" if detected_tier == "tier_pro_24g" else "tier_std_16g"
    )
    # LTX-2.3 22B FP8 + Gemma 3 12B FP8 fits fully in GPU memory at >=36 GB VRAM; smaller
    # GPUs (such as 24 GB L4/RTX) offload Gemma 3 to host RAM and use tiled VAE decode via
    # tier_std_16g while still selecting the FP8 checkpoint.
    ltx_compile_tier: HardwareTierId = "tier_pro_24g" if vram_total_mb >= 36000 else "tier_std_16g"

    return GpuTelemetry(
        name=gpu_name,
        sku=sku,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        effective_vram_mb=effective_vram_mb,
        detected_tier=detected_tier,
        wan_compile_tier=wan_compile_tier,
        ltx_compile_tier=ltx_compile_tier,
        platform=host_platform,
    )


async def verify_comfyui_cuda_runtime(base_url: str) -> dict[str, Any]:
    """Query ComfyUI /system_stats and verify an active CUDA device (no CPU fallback)."""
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
            "ComfyUI is not running on a CUDA device (zero CPU fallback policy). "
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


def _resolve_preset(presets: dict[str, dict[str, Any]], preset_id: str) -> dict[str, Any]:
    canonical = _PRESET_ALIASES.get(preset_id, preset_id)
    if canonical not in presets:
        available = ", ".join(sorted(presets.keys()))
        raise ValueError(f"Unknown preset '{preset_id}'. Available presets: {available}")
    return presets[canonical]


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
    """Read ComfyUI dynamic widget extensions declared in /object_info metadata."""
    dynamic_keys: set[str] = set()
    combined = {**required_schema, **optional_schema}

    for input_name, spec in combined.items():
        if not isinstance(spec, list) or len(spec) < 2 or not isinstance(spec[1], dict):
            continue
        meta = spec[1]

        # ComfyUI LoadImage declares {"image_upload": True} for the frontend "upload" hint.
        if meta.get("image_upload"):
            dynamic_keys.add("upload")

        # VHS_VideoCombine attaches format-specific codec inputs (pix_fmt, crf, save_metadata)
        # under required["format"][1]["formats"][<selected_format>].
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
        if isinstance(raw_options, list):
            return [str(item) for item in raw_options]
    return None


def validate_graph_against_object_info(
    workflow_name: str,
    graph: dict[str, Any],
    object_info: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Validate every node class_type, input key, and edge reference against /object_info."""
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
                "validated_class_types": [],
                "input_keys_checked": 0,
                "passed": False,
            },
            errors,
        )

    validated_class_types: list[str] = []
    input_keys_checked = 0

    for node_id, node in executable_nodes.items():
        raw_class_type = node.get("class_type")
        if not isinstance(raw_class_type, str) or not raw_class_type.strip():
            errors.append(f"[{workflow_name}] node {node_id}: missing valid 'class_type'.")
            continue
        class_type = raw_class_type.strip()

        node_meta = object_info.get(class_type)
        if not isinstance(node_meta, dict):
            errors.append(
                f"[{workflow_name}] node {node_id}: class_type '{class_type}' is missing "
                "from live ComfyUI /object_info."
            )
            continue

        validated_class_types.append(class_type)
        raw_inputs = node.get("inputs")
        if not isinstance(raw_inputs, dict):
            errors.append(
                f"[{workflow_name}] node {node_id} ({class_type}): missing 'inputs' dict."
            )
            continue

        required_schema, optional_schema = _extract_input_schema_sections(node_meta)
        dynamic_keys = _extract_dynamic_widget_keys(required_schema, optional_schema, raw_inputs)
        allowed_keys = set(required_schema.keys()) | set(optional_schema.keys()) | dynamic_keys

        for req_key in sorted(required_schema.keys()):
            if req_key not in raw_inputs:
                errors.append(
                    f"[{workflow_name}] node {node_id} ({class_type}): missing required input "
                    f"'{req_key}'."
                )

        for provided_key, provided_val in raw_inputs.items():
            input_keys_checked += 1
            if provided_key not in allowed_keys:
                errors.append(
                    f"[{workflow_name}] node {node_id} ({class_type}): input '{provided_key}' "
                    f"is not in /object_info required/optional schema "
                    f"(allowed: {sorted(allowed_keys)})."
                )

            if (
                isinstance(provided_val, list)
                and len(provided_val) == 2
                and isinstance(provided_val[0], str)
                and isinstance(provided_val[1], int)
                and not isinstance(provided_val[1], bool)
            ):
                src_id, src_slot = provided_val[0], provided_val[1]
                if src_id not in executable_nodes:
                    errors.append(
                        f"[{workflow_name}] node {node_id} ({class_type}) input '{provided_key}': "
                        f"references unknown source node '{src_id}'."
                    )
                else:
                    src_class = str(executable_nodes[src_id].get("class_type") or "")
                    src_meta = object_info.get(src_class)
                    if isinstance(src_meta, dict):
                        src_outputs = src_meta.get("output")
                        if isinstance(src_outputs, list) and not (0 <= src_slot < len(src_outputs)):
                            errors.append(
                                f"[{workflow_name}] node {node_id} ({class_type}) input "
                                f"'{provided_key}': output slot {src_slot} out of bounds for "
                                f"node {src_id} ({src_class}, {len(src_outputs)} outputs)."
                            )

    summary = {
        "workflow_name": workflow_name,
        "node_count": len(executable_nodes),
        "validated_class_types": sorted(set(validated_class_types)),
        "input_keys_checked": input_keys_checked,
        "passed": len(errors) == 0,
    }
    return summary, errors


def resolve_graph_model_choices(
    workflow_name: str,
    graph: dict[str, Any],
    object_info: dict[str, Any],
) -> dict[str, Any]:
    """Match model loader filenames against ComfyUI combo lists by exact or basename match."""
    resolved = copy.deepcopy(graph)
    missing_models: list[str] = []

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
            if value in options:
                continue

            desired_base = Path(value.replace("\\", "/")).name
            matched = next(
                (opt for opt in options if Path(opt.replace("\\", "/")).name == desired_base),
                None,
            )
            if matched is not None:
                inputs[key] = matched
            else:
                sample = ", ".join(options[:8]) if options else "<none>"
                missing_models.append(
                    f"[{workflow_name}] node {node_id} ({class_type}).{key}='{value}' not found "
                    f"in ComfyUI options ({len(options)} available: {sample})"
                )

    if missing_models:
        raise RuntimeError(
            "Required model weights are missing from ComfyUI model search paths:\n  - "
            + "\n  - ".join(missing_models)
        )

    return resolved


def _build_wan21_shot(
    *,
    shot_id: str,
    preset_id: str,
    prompt: str,
    audio_prompt: str,
    config: RunnerConfig,
) -> dict[str, Any]:
    return {
        "id": shot_id,
        "preset_id": preset_id,
        "prompt": prompt,
        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        "params": {
            "engine_backend": "wan21_i2v",
            "aspect_ratio": "16:9",
            "width": config.wan_width,
            "height": config.wan_height,
            "duration_sec": config.duration_sec,
            "fps": config.wan_fps,
            "quality_mode": "standard",
            "motion_intensity": 0.9,
            "lens_mm": 35,
            "speed_curve": "ease_in_out",
            "audio_mode": "mmaudio",
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": DEFAULT_AUDIO_NEGATIVE_PROMPT,
            "audio_steps": config.audio_steps,
            "audio_cfg": config.audio_cfg,
            "enable_audio": True,
        },
    }


def _build_ltx23_shot(
    *,
    shot_id: str,
    preset_id: str,
    prompt: str,
    audio_prompt: str,
    config: RunnerConfig,
) -> dict[str, Any]:
    return {
        "id": shot_id,
        "preset_id": preset_id,
        "prompt": prompt,
        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        "params": {
            "engine_backend": "ltx_i2v",
            "aspect_ratio": "16:9",
            "width": config.ltx_width,
            "height": config.ltx_height,
            "duration_sec": config.duration_sec,
            "fps": config.ltx_fps,
            "quality_mode": "standard",
            "motion_intensity": 0.9,
            "lens_mm": 35,
            "speed_curve": "ease_in_out",
            "audio_mode": "ltx_native",
            "audio_prompt": audio_prompt,
            "enable_audio": True,
        },
    }


def validate_all_compiled_workflows(
    *,
    compiler: WorkflowCompiler,
    presets: dict[str, dict[str, Any]],
    gpu: GpuTelemetry,
    config: RunnerConfig,
    object_info: dict[str, Any],
) -> dict[str, Any]:
    """Compile all 3 RigSlate C3 workflows and strictly validate them against /object_info."""
    preset_dolly = _resolve_preset(presets, TAKE1_PRESET_ID)

    wan_compiled = compiler.compile_i2v(
        shot=_build_wan21_shot(
            shot_id="preflight_wan21_i2v",
            preset_id=preset_dolly["id"],
            prompt=DEFAULT_TAKE1_PROMPT,
            audio_prompt=DEFAULT_TAKE1_AUDIO_PROMPT,
            config=config,
        ),
        preset=preset_dolly,
        tier=gpu.wan_compile_tier,
        seed=config.seed,
        start_frame_name="start_frame.png",
    )
    if wan_compiled.resolved_params.get("use_distill_lora"):
        raise ObjectInfoValidationError(
            "Wan 2.1 preflight unexpectedly enabled LightX2V distill LoRA on standard quality."
        )

    mmaudio_compiled = compiler.compile_mmaudio_v2a(
        video_filename="preflight_stage1.mp4",
        duration_sec=float(config.duration_sec),
        prompt=DEFAULT_TAKE1_AUDIO_PROMPT,
        negative_prompt=DEFAULT_AUDIO_NEGATIVE_PROMPT,
        seed=config.seed,
        steps=config.audio_steps,
        cfg=config.audio_cfg,
        tier=gpu.wan_compile_tier,
    )

    ltx_compiled = compiler.compile_i2v(
        shot=_build_ltx23_shot(
            shot_id="preflight_ltx23_native_av",
            preset_id=preset_dolly["id"],
            prompt=DEFAULT_TAKE3_PROMPT,
            audio_prompt=DEFAULT_TAKE3_AUDIO_PROMPT,
            config=config,
        ),
        preset=preset_dolly,
        tier=gpu.ltx_compile_tier,
        seed=config.seed,
        start_frame_name="start_frame.png",
    )

    workflows_to_check: tuple[tuple[str, CompiledWorkflow], ...] = (
        ("wan21_i2v", wan_compiled),
        ("mmaudio_v2a", mmaudio_compiled),
        ("ltx23_native_av", ltx_compiled),
    )

    all_errors: list[str] = []
    workflow_proofs: dict[str, Any] = {}
    for name, compiled in workflows_to_check:
        summary, errors = validate_graph_against_object_info(name, compiled.graph, object_info)
        summary["template_name"] = compiled.template_name
        summary["workflow_hash"] = compiled.workflow_hash
        workflow_proofs[name] = summary
        all_errors.extend(errors)

    if all_errors:
        raise ObjectInfoValidationError(
            "Live ComfyUI /object_info schema validation failed:\n  - " + "\n  - ".join(all_errors)
        )

    return {
        "passed": True,
        "object_info_node_count": len(object_info),
        "workflows": workflow_proofs,
    }


def _resolve_start_frame_path_sync(config: RunnerConfig) -> Path:
    candidates: list[Path] = []
    if config.start_frame is not None:
        candidates.append(config.start_frame)
    else:
        candidates.extend(
            [
                config.cache_dir / "demos_v2" / "start_frame.png",
                config.cache_dir / "demos" / "start_frame.png",
                config.out_dir / "start_frame.png",
            ]
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Start frame PNG was not found. Provide --start-frame or place start_frame.png "
        f"in one of: {searched}"
    )


def _validate_image_non_black_sync(image_path: Path) -> dict[str, Any]:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {image_path}")
    try:
        with Image.open(image_path) as img:
            img.load()
            width, height = img.size
            gray = img.convert("RGB").convert("L")
            stat = ImageStat.Stat(gray)
            mean_luma = round(float(stat.mean[0]), 3)
            std_luma = round(float(stat.stddev[0]), 3)
    except (OSError, UnidentifiedImageError) as exc:
        raise RuntimeError(f"Image '{image_path}' is unreadable: {exc}") from exc

    if width < 64 or height < 64:
        raise AssertionError(f"Image '{image_path}' dimensions too small: {width}x{height}")
    if mean_luma < MIN_IMAGE_LUMA:
        raise AssertionError(
            f"Image '{image_path}' appears black: mean_luma={mean_luma} < {MIN_IMAGE_LUMA}"
        )

    return {
        "path": str(image_path),
        "width": int(width),
        "height": int(height),
        "mean_luma": mean_luma,
        "std_luma": std_luma,
        "size_bytes": int(image_path.stat().st_size),
    }


async def stage_input_file(
    *,
    adapter: ComfyUIAdapter,
    src_path: Path,
    target_name: str,
    comfyui_input_dir: Path | None,
    staging_dir: Path,
) -> str:
    """Place an image or video in ComfyUI's input/ directory and return its bare filename."""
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
    except RigSlateError as exc:
        raise RuntimeError(
            f"ComfyUI /upload/image failed for '{clean_name}': {exc.message}. "
            "If uploading video files is restricted, pass --comfyui-input-dir <ComfyUI/input>."
        ) from exc
    finally:
        if temp_copy is not None:
            await asyncio.to_thread(_unlink_quietly_sync, temp_copy)

    _log("stage", f"Uploaded '{src_path.name}' to ComfyUI input as '{uploaded}'")
    return uploaded


async def flush_vram_and_record(
    adapter: ComfyUIAdapter,
    *,
    label: str,
    settle_sec: float = 1.0,
) -> VramFlushRecord:
    """Flush ComfyUI VRAM via POST /free and record free/used MiB before and after."""
    before_info = await asyncio.to_thread(probe_gpu_nvidia_smi)
    if before_info is None:
        raise CudaRuntimeRequiredError("nvidia-smi became unavailable during VRAM flush.")
    _, total_mb, free_before_mb = before_info
    used_before_mb = max(0, total_mb - free_before_mb)

    t0 = time.monotonic()
    await adapter.free_memory(unload_models=True)
    if settle_sec > 0.0:
        await asyncio.sleep(settle_sec)
    flush_sec = round(time.monotonic() - t0, 2)

    after_info = await asyncio.to_thread(probe_gpu_nvidia_smi)
    if after_info is None:
        raise CudaRuntimeRequiredError("nvidia-smi became unavailable after VRAM flush.")
    _, after_total_mb, free_after_mb = after_info
    effective_total_mb = after_total_mb if after_total_mb > 0 else total_mb
    used_after_mb = max(0, effective_total_mb - free_after_mb)
    reclaimed_mb = free_after_mb - free_before_mb

    _log(
        "vram",
        f"{label}: free {free_before_mb} MiB -> {free_after_mb} MiB "
        f"(delta {reclaimed_mb:+d} MiB, used {used_before_mb} -> {used_after_mb} MiB, "
        f"{flush_sec:.2f}s)",
    )
    return VramFlushRecord(
        label=label,
        vram_total_mb=effective_total_mb,
        vram_free_before_mb=free_before_mb,
        vram_used_before_mb=used_before_mb,
        vram_free_after_mb=free_after_mb,
        vram_used_after_mb=used_after_mb,
        vram_reclaimed_mb=reclaimed_mb,
        flush_duration_sec=flush_sec,
    )


def _output_rank(
    bucket: str,
    ref: OutputRef,
    expected_kind: Literal["video", "audio"],
) -> tuple[int, int, int]:
    suffix = Path(ref.filename).suffix.lower()
    is_saved = 1 if ref.kind == "output" else 0
    if expected_kind == "audio":
        bucket_rank = 3 if bucket == "audio" else (2 if suffix in _AUDIO_EXTENSIONS else 0)
        ext_rank = 2 if suffix in _AUDIO_EXTENSIONS else 0
        return (bucket_rank, ext_rank, is_saved)

    bucket_rank = 3 if bucket in {"gifs", "videos"} else (1 if bucket == "images" else 0)
    # VHS_VideoCombine emits both silent and '-audio.mp4' outputs when audio is connected;
    # prefer the audio-muxed MP4 when multiple video files appear in the same node output.
    ext_rank = (3 if "-audio" in ref.filename.lower() else 2) if suffix in _VIDEO_EXTENSIONS else 0
    return (bucket_rank, ext_rank, is_saved)


def _extract_output_ref_from_history_entry(
    entry: dict[str, Any],
    *,
    expected_kind: Literal["video", "audio"],
) -> OutputRef | None:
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
                if rank >= best_rank:
                    best_ref = ref
                    best_rank = rank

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
    return ("ENGINE_EXECUTION_ERROR", "ComfyUI reported execution error in /history.")


async def _fetch_history_entry(base_url: str, prompt_id: str) -> dict[str, Any] | None:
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
    expected_kind: Literal["video", "audio"],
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


async def submit_and_wait(
    *,
    adapter: ComfyUIAdapter,
    graph: dict[str, Any],
    stage_label: str,
    expected_kind: Literal["video", "audio"],
    timeout_sec: float,
) -> tuple[str, OutputRef, list[StepTiming], float]:
    """Submit a workflow via ComfyUIAdapter, stream progress, and return its OutputRef."""
    client_id = f"rigslate-c3-{stage_label}-{uuid.uuid4().hex[:8]}"
    started = time.monotonic()
    prompt_id = await adapter.submit(graph, client_id=client_id)
    _log(stage_label, f"Submitted prompt_id={prompt_id}")

    step_timings: list[StepTiming] = []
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
                _log(stage_label, f"Execution completed in {elapsed:.1f}s")
                return event.output_ref
            elif event.kind == "error":
                if event.error_code == "ENGINE_DISCONNECTED":
                    disconnected = True
                    _log(
                        stage_label,
                        f"WebSocket closed at {elapsed:.1f}s; falling back to /history polling...",
                    )
                    return None
                raise RuntimeError(
                    f"ComfyUI execution error ({event.error_code}): {event.error_message}"
                )
        return None

    ws_task: asyncio.Task[OutputRef | None] = asyncio.create_task(
        _consume_ws(),
        name=f"c3-ws-{stage_label}",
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
        name=f"c3-poll-{stage_label}",
    )

    output_ref: OutputRef | None = None
    try:
        async with asyncio.timeout(timeout_sec):
            done, _pending = await asyncio.wait(
                {ws_task, poll_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if ws_task in done:
                ws_ref = ws_task.result()
                if ws_ref is not None:
                    # Cross-check /history so expected_kind ranking picks audio vs video cleanly.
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
            f"ComfyUI {stage_label} prompt '{prompt_id}' completed with no {expected_kind} output."
        )

    elapsed_sec = round(time.monotonic() - started, 2)
    return prompt_id, output_ref, step_timings, elapsed_sec


async def _extract_keyframe_jpeg(
    mp4_path: Path,
    dest_jpg: Path,
    timestamp_sec: float,
) -> Path:
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary was not found on PATH.")

    await asyncio.to_thread(dest_jpg.parent.mkdir, parents=True, exist_ok=True)
    tmp_path = dest_jpg.with_name(f"{dest_jpg.stem}.tmp.jpg")
    seek_attempts = [max(0.0, timestamp_sec), max(0.0, timestamp_sec - 0.25), 0.0]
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
        f"FFmpeg failed to extract keyframe '{dest_jpg.name}' at {timestamp_sec:.2f}s: "
        f"{last_stderr}"
    )


def _compute_keyframe_motion_sync(
    start_jpg: Path,
    mid_jpg: Path,
    end_jpg: Path,
) -> tuple[float, float, float]:
    """Compute mean absolute RGB pixel differences across start, mid, and end keyframes."""
    images: list[Image.Image] = []
    try:
        for path in (start_jpg, mid_jpg, end_jpg):
            with Image.open(path) as opened:
                opened.load()
                images.append(opened.convert("RGB"))

        def _mean_abs_diff(img_a: Image.Image, img_b: Image.Image) -> float:
            if img_a.size != img_b.size:
                img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)
            diff = ImageChops.difference(img_a, img_b)
            stat = ImageStat.Stat(diff)
            return round(sum(float(ch) for ch in stat.mean) / float(len(stat.mean)), 3)

        start_to_mid = _mean_abs_diff(images[0], images[1])
        mid_to_end = _mean_abs_diff(images[1], images[2])
        start_to_end = _mean_abs_diff(images[0], images[2])
        return (start_to_end, start_to_mid, mid_to_end)
    finally:
        for img in images:
            img.close()


async def verify_mp4_artifact(
    mp4_path: Path,
    *,
    slug: str,
    keyframes_dir: Path,
    render_sec: float,
) -> Mp4VerificationResult:
    """Run strict video, audio loudness, non-black, and motion verification on an MP4."""
    probe = await probe_media(mp4_path)
    raw_width = probe.get("width")
    raw_height = probe.get("height")
    raw_duration_ms = probe.get("duration_ms")
    raw_video_codec = probe.get("codec_name")
    raw_fps = probe.get("fps")

    video_codec = str(raw_video_codec or "").strip().lower()
    if video_codec != "h264":
        raise AssertionError(
            f"[{slug}] Expected video codec 'h264', got '{video_codec}' ({mp4_path})."
        )
    if not isinstance(raw_width, int) or isinstance(raw_width, bool) or raw_width <= 0:
        raise AssertionError(f"[{slug}] Invalid video width: {raw_width}")
    if not isinstance(raw_height, int) or isinstance(raw_height, bool) or raw_height <= 0:
        raise AssertionError(f"[{slug}] Invalid video height: {raw_height}")
    if (
        not isinstance(raw_duration_ms, int)
        or isinstance(raw_duration_ms, bool)
        or raw_duration_ms <= MIN_VERIFIED_DURATION_MS
    ):
        raise AssertionError(
            f"[{slug}] Expected duration_ms > {MIN_VERIFIED_DURATION_MS}, got {raw_duration_ms}"
        )

    fps = (
        float(raw_fps)
        if isinstance(raw_fps, (int, float)) and not isinstance(raw_fps, bool)
        else None
    )

    audio_info = await detect_audio_volume(mp4_path)
    has_audio = bool(audio_info.get("has_audio"))
    audio_codec = str(audio_info.get("codec_name") or "").strip().lower()
    raw_sample_rate = audio_info.get("sample_rate")
    raw_channels = audio_info.get("channels")
    raw_mean_db = audio_info.get("mean_volume_db")
    raw_max_db = audio_info.get("max_volume_db")

    if not has_audio:
        raise AssertionError(f"[{slug}] Missing audio stream in '{mp4_path.name}'.")
    if audio_codec != "aac":
        raise AssertionError(f"[{slug}] Expected AAC audio stream ('aac'), got '{audio_codec}'.")
    if (
        not isinstance(raw_sample_rate, int)
        or isinstance(raw_sample_rate, bool)
        or raw_sample_rate <= 0
    ):
        raise AssertionError(f"[{slug}] Invalid audio_sample_rate: {raw_sample_rate}")
    if (
        not isinstance(raw_mean_db, (int, float))
        or isinstance(raw_mean_db, bool)
        or float(raw_mean_db) <= MIN_AUDIBLE_MEAN_DB
    ):
        raise AssertionError(
            f"[{slug}] Audio stream is silent or unmeasurable: "
            f"mean_volume_db={raw_mean_db} (required > {MIN_AUDIBLE_MEAN_DB} dB)."
        )

    mean_volume_db = round(float(raw_mean_db), 2)
    max_volume_db = (
        round(float(raw_max_db), 2)
        if isinstance(raw_max_db, (int, float)) and not isinstance(raw_max_db, bool)
        else None
    )
    audio_channels = (
        raw_channels
        if isinstance(raw_channels, int) and not isinstance(raw_channels, bool)
        else None
    )

    luma_info = await verify_video_non_black(mp4_path)
    if not bool(luma_info.get("non_black")):
        raise AssertionError(f"[{slug}] Video failed non-black frame verification: {luma_info}")

    duration_sec = raw_duration_ms / 1000.0
    t_start = min(0.1, max(0.0, duration_sec * 0.05))
    t_mid = duration_sec * 0.50
    t_end = duration_sec * 0.95

    poster_jpg = keyframes_dir / f"{slug}_poster.jpg"
    start_jpg = keyframes_dir / f"{slug}_start.jpg"
    mid_jpg = keyframes_dir / f"{slug}_mid.jpg"
    end_jpg = keyframes_dir / f"{slug}_end.jpg"

    await extract_poster_jpeg(mp4_path, poster_jpg)
    await _extract_keyframe_jpeg(mp4_path, start_jpg, t_start)
    await _extract_keyframe_jpeg(mp4_path, mid_jpg, t_mid)
    await _extract_keyframe_jpeg(mp4_path, end_jpg, t_end)

    motion_diff_mean, diff_start_mid, diff_mid_end = await asyncio.to_thread(
        _compute_keyframe_motion_sync,
        start_jpg,
        mid_jpg,
        end_jpg,
    )
    if motion_diff_mean <= MIN_MOTION_DIFF_MEAN:
        raise AssertionError(
            f"[{slug}] Insufficient motion between start and end keyframes: "
            f"motion_diff_mean={motion_diff_mean} (required > {MIN_MOTION_DIFF_MEAN})."
        )

    sha256 = await compute_sha256(mp4_path)
    size_bytes = await asyncio.to_thread(_file_size_sync, mp4_path)

    _log(
        "verify",
        f"{slug}: PASS | {raw_width}x{raw_height} {raw_duration_ms}ms {video_codec}/{audio_codec} "
        f"{raw_sample_rate}Hz | mean_vol={mean_volume_db} dB | "
        f"luma={luma_info['mean_luma']} | motion_diff={motion_diff_mean}",
    )
    return Mp4VerificationResult(
        slug=slug,
        path=str(mp4_path),
        size_bytes=size_bytes,
        sha256=sha256,
        width=raw_width,
        height=raw_height,
        duration_ms=raw_duration_ms,
        fps=fps,
        video_codec=video_codec,
        audio_codec=audio_codec,
        audio_sample_rate=raw_sample_rate,
        audio_channels=audio_channels,
        has_audio=has_audio,
        audible=bool(audio_info.get("audible")),
        mean_volume_db=mean_volume_db,
        max_volume_db=max_volume_db,
        non_black=bool(luma_info.get("non_black")),
        mean_luma=float(luma_info["mean_luma"]),
        min_luma=float(luma_info["min_luma"]),
        max_luma=float(luma_info["max_luma"]),
        motion_diff_mean=motion_diff_mean,
        motion_diff_start_to_mid=diff_start_mid,
        motion_diff_mid_to_end=diff_mid_end,
        keyframes={
            "poster": str(poster_jpg),
            "start": str(start_jpg),
            "mid": str(mid_jpg),
            "end": str(end_jpg),
        },
        render_sec=round(render_sec, 2),
    )


async def _run_wan21_plus_mmaudio_take(
    *,
    take_label: str,
    slug: str,
    preset: dict[str, Any],
    scene_prompt: str,
    audio_prompt: str,
    uploaded_start_frame: str,
    seed: int,
    compiler: WorkflowCompiler,
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    gpu: GpuTelemetry,
    config: RunnerConfig,
    intermediate_dir: Path,
    keyframes_dir: Path,
    dest_mp4: Path,
    vram_flushes: list[VramFlushRecord],
) -> tuple[dict[str, Any], Mp4VerificationResult]:
    """Execute Wan 2.1 Stage-1 video -> /free VRAM flush -> MMAudio Stage-2 -> atomic mux."""
    take_start = time.monotonic()

    wan_compiled = compiler.compile_i2v(
        shot=_build_wan21_shot(
            shot_id=f"c3_{take_label}_{preset['id']}",
            preset_id=str(preset["id"]),
            prompt=scene_prompt,
            audio_prompt=audio_prompt,
            config=config,
        ),
        preset=preset,
        tier=gpu.wan_compile_tier,
        seed=seed,
        start_frame_name=uploaded_start_frame,
    )
    wan_graph = resolve_graph_model_choices(
        f"{take_label}_wan21",
        wan_compiled.graph,
        object_info,
    )

    _log(
        take_label,
        f"Stage 1 (Wan 2.1): preset={preset['id']} "
        f"lora={wan_compiled.resolved_params['lora_name']} "
        f"{wan_compiled.resolved_params['width']}x{wan_compiled.resolved_params['height']} "
        f"{wan_compiled.resolved_params['frame_count']} frames @ "
        f"{wan_compiled.resolved_params['fps']} fps, "
        f"steps={wan_compiled.resolved_params['steps']}, cfg={wan_compiled.resolved_params['cfg']}",
    )
    video_prompt_id, video_ref, video_steps, video_render_sec = await submit_and_wait(
        adapter=adapter,
        graph=wan_graph,
        stage_label=f"{take_label}_wan21",
        expected_kind="video",
        timeout_sec=config.timeout_sec,
    )

    stage1_video_name = f"rigslate_c3_{take_label}_stage1.mp4"
    stage1_video_path = intermediate_dir / stage1_video_name
    await adapter.fetch_output(video_ref, stage1_video_path)
    stage1_probe = await probe_media(stage1_video_path)
    raw_stage1_ms = stage1_probe.get("duration_ms")
    audio_duration_sec = (
        round(float(raw_stage1_ms) / 1000.0, 3)
        if isinstance(raw_stage1_ms, (int, float))
        and not isinstance(raw_stage1_ms, bool)
        and raw_stage1_ms > 0
        else float(config.duration_sec)
    )

    # Flush Wan 2.1 14B diffusion weights from GPU VRAM before loading MMAudio V2A models.
    flush_before_audio = await flush_vram_and_record(
        adapter,
        label=f"{take_label}_before_mmaudio",
    )
    vram_flushes.append(flush_before_audio)

    staged_video_name = await stage_input_file(
        adapter=adapter,
        src_path=stage1_video_path,
        target_name=stage1_video_name,
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=intermediate_dir,
    )

    mmaudio_compiled = compiler.compile_mmaudio_v2a(
        video_filename=staged_video_name,
        duration_sec=audio_duration_sec,
        prompt=audio_prompt,
        negative_prompt=DEFAULT_AUDIO_NEGATIVE_PROMPT,
        seed=seed,
        steps=config.audio_steps,
        cfg=config.audio_cfg,
        tier=gpu.wan_compile_tier,
    )
    mmaudio_graph = resolve_graph_model_choices(
        f"{take_label}_mmaudio",
        mmaudio_compiled.graph,
        object_info,
    )

    _log(
        take_label,
        f"Stage 2 (MMAudio V2A): duration={audio_duration_sec}s steps={config.audio_steps} "
        f"cfg={config.audio_cfg}",
    )
    audio_prompt_id, audio_ref, audio_steps, audio_render_sec = await submit_and_wait(
        adapter=adapter,
        graph=mmaudio_graph,
        stage_label=f"{take_label}_mmaudio",
        expected_kind="audio",
        timeout_sec=config.timeout_sec,
    )

    audio_suffix = Path(audio_ref.filename).suffix.lower() or ".flac"
    stage2_audio_path = intermediate_dir / f"rigslate_c3_{take_label}_audio{audio_suffix}"
    await adapter.fetch_output(audio_ref, stage2_audio_path)

    mux_start = time.monotonic()
    await mux_video_and_audio_atomic(stage1_video_path, stage2_audio_path, dest_mp4)
    mux_sec = round(time.monotonic() - mux_start, 2)

    total_render_sec = round(time.monotonic() - take_start, 2)
    verified = await verify_mp4_artifact(
        dest_mp4,
        slug=slug,
        keyframes_dir=keyframes_dir,
        render_sec=total_render_sec,
    )

    detail: dict[str, Any] = {
        **asdict(verified),
        "preset_id": str(preset["id"]),
        "camera_lora": str(wan_compiled.resolved_params.get("lora_name") or ""),
        "engine_backend": "wan21_i2v",
        "audio_mode": "mmaudio",
        "scene_prompt": scene_prompt,
        "audio_prompt": audio_prompt,
        "video_prompt_id": video_prompt_id,
        "video_workflow_hash": wan_compiled.workflow_hash,
        "video_render_sec": video_render_sec,
        "video_step_timings": [asdict(st) for st in video_steps],
        "vram_flush_before_mmaudio": asdict(flush_before_audio),
        "staged_stage1_video": staged_video_name,
        "audio_prompt_id": audio_prompt_id,
        "audio_workflow_hash": mmaudio_compiled.workflow_hash,
        "audio_output_filename": audio_ref.filename,
        "audio_render_sec": audio_render_sec,
        "audio_step_timings": [asdict(st) for st in audio_steps],
        "mux_sec": mux_sec,
    }
    return detail, verified


async def run_c3_audio_chaining_e2e(config: RunnerConfig) -> dict[str, Any]:
    """Run Cycle-3 GPU E2E audio synthesis and shot-chaining verification suite."""
    started_at = _utc_now_iso()
    run_start = time.monotonic()

    gpu = await asyncio.to_thread(detect_cuda_gpu)
    _log(
        "gpu",
        f"{gpu.name} (sku={gpu.sku}) | VRAM: {gpu.vram_free_mb}/{gpu.vram_total_mb} MiB free | "
        f"detected_tier={gpu.detected_tier} | wan_tier={gpu.wan_compile_tier} | "
        f"ltx_tier={gpu.ltx_compile_tier}",
    )

    validated_url = validate_engine_url(config.comfyui_url, allow_lan=False)
    comfyui_cuda = await verify_comfyui_cuda_runtime(validated_url)
    adapter = ComfyUIAdapter(base_url=validated_url, allow_lan=False, timeout_sec=60.0)
    object_info = await adapter.get_object_info(refresh=True)
    _log(
        "comfyui",
        f"Connected to {validated_url} | CUDA={comfyui_cuda['device_name']} "
        f"({comfyui_cuda['vram_used_mb']}/{comfyui_cuda['vram_total_mb']} MiB used) | "
        f"{len(object_info)} nodes registered",
    )

    presets = await asyncio.to_thread(load_presets_registry, REPO_ROOT / "registry")
    compiler = WorkflowCompiler(REPO_ROOT / "engine" / "workflows")

    _log("schema", "Validating Wan 2.1, MMAudio V2A, and LTX-2.3 graphs against /object_info...")
    object_info_proof = validate_all_compiled_workflows(
        compiler=compiler,
        presets=presets,
        gpu=gpu,
        config=config,
        object_info=object_info,
    )
    _log(
        "schema",
        "All 3 compiled RigSlate workflows passed strict /object_info schema validation.",
    )

    await asyncio.to_thread(config.out_dir.mkdir, parents=True, exist_ok=True)
    intermediate_dir = config.out_dir / "intermediate"
    keyframes_dir = config.out_dir / "keyframes"
    await asyncio.to_thread(intermediate_dir.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(keyframes_dir.mkdir, parents=True, exist_ok=True)

    run_take1 = config.only in {"take1", "all"}
    run_take2 = config.only in {"take2", "all"}
    run_take3 = config.only in {"take3", "all"}

    start_frame_report: dict[str, Any] | None = None
    uploaded_start_frame: str | None = None
    if run_take1 or run_take3:
        start_frame_src = await asyncio.to_thread(_resolve_start_frame_path_sync, config)
        start_frame_stats = await asyncio.to_thread(
            _validate_image_non_black_sync,
            start_frame_src,
        )
        uploaded_start_frame = await stage_input_file(
            adapter=adapter,
            src_path=start_frame_src,
            target_name="rigslate_c3_start_frame.png",
            comfyui_input_dir=config.comfyui_input_dir,
            staging_dir=intermediate_dir,
        )
        start_frame_sha256 = await compute_sha256(start_frame_src)
        start_frame_report = {
            **start_frame_stats,
            "sha256": start_frame_sha256,
            "uploaded_name": uploaded_start_frame,
        }

    vram_flushes: list[VramFlushRecord] = []
    takes_report: dict[str, Any] = {}
    take1_mp4 = config.out_dir / TAKE1_FILENAME
    take1_last_frame_png = config.out_dir / TAKE1_LAST_FRAME_FILENAME
    take2_mp4 = config.out_dir / TAKE2_FILENAME
    chained_reel_mp4 = config.out_dir / CHAINED_REEL_FILENAME
    take3_mp4 = config.out_dir / TAKE3_FILENAME

    # Take 1: Wan 2.1 dolly_push_in + /free VRAM flush + MMAudio Foley
    if run_take1:
        assert uploaded_start_frame is not None
        take1_preset = _resolve_preset(presets, TAKE1_PRESET_ID)
        take1_detail, _ = await _run_wan21_plus_mmaudio_take(
            take_label="take1",
            slug="take1_wan21_mmaudio",
            preset=take1_preset,
            scene_prompt=DEFAULT_TAKE1_PROMPT,
            audio_prompt=DEFAULT_TAKE1_AUDIO_PROMPT,
            uploaded_start_frame=uploaded_start_frame,
            seed=config.seed,
            compiler=compiler,
            adapter=adapter,
            object_info=object_info,
            gpu=gpu,
            config=config,
            intermediate_dir=intermediate_dir,
            keyframes_dir=keyframes_dir,
            dest_mp4=take1_mp4,
            vram_flushes=vram_flushes,
        )
        takes_report["take1_wan21_mmaudio"] = take1_detail

        if run_take2 or run_take3:
            vram_flushes.append(await flush_vram_and_record(adapter, label="after_take1_mmaudio"))

    # Take 2: Chained via extract_last_frame_png + low_arc_reveal + MMAudio + Crossfaded Reel
    if run_take2:
        if not await asyncio.to_thread(take1_mp4.is_file):
            raise FileNotFoundError(
                f"Take 2 requires '{take1_mp4}' from Take 1. Run with --only all or --only take1 "
                "first."
            )

        _log("take2", f"Extracting exact final frame from '{take1_mp4.name}'...")
        last_frame_info = await extract_last_frame_png(take1_mp4, take1_last_frame_png)
        last_frame_stats = await asyncio.to_thread(
            _validate_image_non_black_sync,
            take1_last_frame_png,
        )
        uploaded_last_frame = await stage_input_file(
            adapter=adapter,
            src_path=take1_last_frame_png,
            target_name="rigslate_c3_take1_last_frame.png",
            comfyui_input_dir=config.comfyui_input_dir,
            staging_dir=intermediate_dir,
        )

        take2_preset = _resolve_preset(presets, TAKE2_PRESET_ID)
        take2_detail, take2_verified = await _run_wan21_plus_mmaudio_take(
            take_label="take2",
            slug="take2_extended_mmaudio",
            preset=take2_preset,
            scene_prompt=DEFAULT_TAKE2_PROMPT,
            audio_prompt=DEFAULT_TAKE2_AUDIO_PROMPT,
            uploaded_start_frame=uploaded_last_frame,
            seed=config.seed + 1,
            compiler=compiler,
            adapter=adapter,
            object_info=object_info,
            gpu=gpu,
            config=config,
            intermediate_dir=intermediate_dir,
            keyframes_dir=keyframes_dir,
            dest_mp4=take2_mp4,
            vram_flushes=vram_flushes,
        )
        take2_detail["chained_from_take1"] = {
            **last_frame_info,
            "mean_luma": last_frame_stats["mean_luma"],
            "uploaded_name": uploaded_last_frame,
        }
        takes_report["take2_extended_mmaudio"] = take2_detail

        _log(
            "reel",
            f"Stitching Take 1 + Take 2 with {DEFAULT_CROSSFADE_MS}ms audio crossfade...",
        )
        reel_start = time.monotonic()
        reel_meta = await export_rough_cut_reel(
            clips=[
                TimelineClipSpec(source_path=take1_mp4),
                TimelineClipSpec(source_path=take2_mp4),
            ],
            dest_mp4=chained_reel_mp4,
            target_width=take2_verified.width,
            target_height=take2_verified.height,
            target_fps=24,
            include_audio_track=True,
            preserve_clip_audio=True,
            audio_crossfade_ms=DEFAULT_CROSSFADE_MS,
        )
        reel_render_sec = round(time.monotonic() - reel_start, 2)
        if int(reel_meta.get("audible_clip_count") or 0) != 2:
            raise AssertionError(
                "Expected 2 audible clips in chained reel, "
                f"got {reel_meta.get('audible_clip_count')}"
            )
        if int(reel_meta.get("audio_crossfade_ms") or 0) != DEFAULT_CROSSFADE_MS:
            raise AssertionError(
                f"Expected audio_crossfade_ms={DEFAULT_CROSSFADE_MS}, "
                f"got {reel_meta.get('audio_crossfade_ms')}"
            )

        reel_verified = await verify_mp4_artifact(
            chained_reel_mp4,
            slug="chained_reel_crossfade",
            keyframes_dir=keyframes_dir,
            render_sec=reel_render_sec,
        )
        takes_report["chained_reel_crossfade"] = {
            **asdict(reel_verified),
            "clip_count": int(reel_meta["clip_count"]),
            "audible_clip_count": int(reel_meta["audible_clip_count"]),
            "audio_crossfade_ms": int(reel_meta["audio_crossfade_ms"]),
            "source_clips": [str(take1_mp4), str(take2_mp4)],
        }

    # Take 3: LTX-2.3 22B Distilled Native Joint Audio+Video
    if run_take3:
        assert uploaded_start_frame is not None
        flush_before_ltx = await flush_vram_and_record(adapter, label="before_take3_ltx23")
        vram_flushes.append(flush_before_ltx)

        take3_start = time.monotonic()
        take3_preset = _resolve_preset(presets, TAKE3_PRESET_ID)
        ltx_compiled = compiler.compile_i2v(
            shot=_build_ltx23_shot(
                shot_id="c3_take3_ltx23_native_av",
                preset_id=str(take3_preset["id"]),
                prompt=DEFAULT_TAKE3_PROMPT,
                audio_prompt=DEFAULT_TAKE3_AUDIO_PROMPT,
                config=config,
            ),
            preset=take3_preset,
            tier=gpu.ltx_compile_tier,
            seed=config.seed + 2,
            start_frame_name=uploaded_start_frame,
        )
        ltx_graph = resolve_graph_model_choices(
            "take3_ltx23_native_av",
            ltx_compiled.graph,
            object_info,
        )

        _log(
            "take3",
            f"Rendering LTX-2.3 Native Joint AV | "
            f"{ltx_compiled.resolved_params['width']}x{ltx_compiled.resolved_params['height']} "
            f"{ltx_compiled.resolved_params['frame_count']} frames @ "
            f"{ltx_compiled.resolved_params['fps']} fps, "
            f"steps={ltx_compiled.resolved_params['steps']}, "
            f"cfg={ltx_compiled.resolved_params['cfg']}, "
            f"tier={gpu.ltx_compile_tier}",
        )
        ltx_prompt_id, ltx_ref, ltx_steps, ltx_render_sec = await submit_and_wait(
            adapter=adapter,
            graph=ltx_graph,
            stage_label="take3_ltx23",
            expected_kind="video",
            timeout_sec=config.timeout_sec,
        )

        raw_take3_path = intermediate_dir / "rigslate_c3_take3_raw.mp4"
        await adapter.fetch_output(ltx_ref, raw_take3_path)
        await remux_mp4_atomic(raw_take3_path, take3_mp4)

        take3_total_sec = round(time.monotonic() - take3_start, 2)
        take3_verified = await verify_mp4_artifact(
            take3_mp4,
            slug="take3_ltx23_native_av",
            keyframes_dir=keyframes_dir,
            render_sec=take3_total_sec,
        )
        takes_report["take3_ltx23_native_av"] = {
            **asdict(take3_verified),
            "preset_id": str(take3_preset["id"]),
            "engine_backend": "ltx_i2v",
            "audio_mode": "ltx_native",
            "scene_prompt": DEFAULT_TAKE3_PROMPT,
            "audio_prompt": DEFAULT_TAKE3_AUDIO_PROMPT,
            "prompt_id": ltx_prompt_id,
            "workflow_hash": ltx_compiled.workflow_hash,
            "comfyui_output_filename": ltx_ref.filename,
            "inference_sec": ltx_render_sec,
            "step_timings": [asdict(st) for st in ltx_steps],
            "vram_flush_before_ltx23": asdict(flush_before_ltx),
        }

    completed_at = _utc_now_iso()
    total_duration_sec = round(time.monotonic() - run_start, 2)
    report_path = config.out_dir / REPORT_FILENAME

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "passed",
        "started_at": started_at,
        "completed_at": completed_at,
        "total_duration_sec": total_duration_sec,
        "config": {
            "comfyui_url": validated_url,
            "cache_dir": str(config.cache_dir),
            "out_dir": str(config.out_dir),
            "only": config.only,
            "start_frame": str(config.start_frame) if config.start_frame is not None else None,
            "comfyui_input_dir": (
                str(config.comfyui_input_dir) if config.comfyui_input_dir is not None else None
            ),
            "duration_sec": config.duration_sec,
            "wan_width": config.wan_width,
            "wan_height": config.wan_height,
            "wan_fps": config.wan_fps,
            "ltx_width": config.ltx_width,
            "ltx_height": config.ltx_height,
            "ltx_fps": config.ltx_fps,
            "audio_steps": config.audio_steps,
            "audio_cfg": config.audio_cfg,
            "seed": config.seed,
            "timeout_sec": config.timeout_sec,
        },
        "gpu": asdict(gpu),
        "comfyui": {
            "url": validated_url,
            **comfyui_cuda,
        },
        "object_info_validation": object_info_proof,
        "start_frame": start_frame_report,
        "vram_flushes": [asdict(record) for record in vram_flushes],
        "takes": takes_report,
        "report_path": str(report_path),
    }

    await write_sidecar_json(report_path, report)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rigslate-c3-audio-chaining-e2e",
        description=(
            "Run live CUDA GPU E2E verification for RigSlate Wan 2.1 + MMAudio Foley, "
            "shot chaining with audio crossfade, and LTX-2.3 native joint audio+video."
        ),
    )
    parser.add_argument(
        "--comfyui-url",
        type=str,
        default=DEFAULT_COMFYUI_URL,
        help="Loopback ComfyUI HTTP base URL (default: %(default)s).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Persistent cache directory containing models/ and demos_v2/ (default: %(default)s).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for rendered MP4s, keyframes, and report JSON "
        "(default: <cache-dir>/demos_c3).",
    )
    parser.add_argument(
        "--only",
        type=str,
        choices=("take1", "take2", "take3", "all"),
        default="all",
        help="Subset of takes to execute (default: %(default)s).",
    )
    parser.add_argument(
        "--start-frame",
        type=Path,
        default=None,
        help="Optional explicit start frame PNG path "
        "(defaults to <cache-dir>/demos_v2/start_frame.png).",
    )
    parser.add_argument(
        "--comfyui-input-dir",
        type=Path,
        default=None,
        help="Optional local ComfyUI input/ directory for direct zero-HTTP file staging.",
    )
    parser.add_argument(
        "--duration-sec",
        type=int,
        default=DEFAULT_DURATION_SEC,
        help="Target duration in seconds per generated take (default: %(default)s).",
    )
    parser.add_argument(
        "--wan-width",
        type=int,
        default=DEFAULT_WAN_WIDTH,
        help="Wan 2.1 render width snapped to 16px stride (default: %(default)s).",
    )
    parser.add_argument(
        "--wan-height",
        type=int,
        default=DEFAULT_WAN_HEIGHT,
        help="Wan 2.1 render height snapped to 16px stride (default: %(default)s).",
    )
    parser.add_argument(
        "--wan-fps",
        type=int,
        default=DEFAULT_WAN_FPS,
        help="Wan 2.1 frame rate (default: %(default)s).",
    )
    parser.add_argument(
        "--ltx-width",
        type=int,
        default=DEFAULT_LTX_WIDTH,
        help="LTX-2.3 render width snapped to 32px stride (default: %(default)s).",
    )
    parser.add_argument(
        "--ltx-height",
        type=int,
        default=DEFAULT_LTX_HEIGHT,
        help="LTX-2.3 render height snapped to 32px stride (default: %(default)s).",
    )
    parser.add_argument(
        "--ltx-fps",
        type=int,
        default=DEFAULT_LTX_FPS,
        help="LTX-2.3 frame rate (default: %(default)s).",
    )
    parser.add_argument(
        "--audio-steps",
        type=int,
        default=DEFAULT_AUDIO_STEPS,
        help="MMAudio sampling steps (default: %(default)s).",
    )
    parser.add_argument(
        "--audio-cfg",
        type=float,
        default=DEFAULT_AUDIO_CFG,
        help="MMAudio guidance scale (default: %(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Base deterministic RNG seed (default: %(default)s).",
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

    cache_dir = args.cache_dir.expanduser().resolve()
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else (cache_dir / "demos_c3")
    )
    start_frame = args.start_frame.expanduser().resolve() if args.start_frame is not None else None
    comfyui_input_dir = (
        args.comfyui_input_dir.expanduser().resolve()
        if args.comfyui_input_dir is not None
        else None
    )

    if int(args.duration_sec) < 2:
        parser.error("--duration-sec must be >= 2")
    if int(args.wan_width) < 256 or int(args.wan_height) < 256:
        parser.error("--wan-width and --wan-height must be >= 256")
    if int(args.ltx_width) < 256 or int(args.ltx_height) < 256:
        parser.error("--ltx-width and --ltx-height must be >= 256")
    if float(args.timeout_sec) <= 0.0:
        parser.error("--timeout-sec must be > 0")

    only_raw = str(args.only)
    only: OnlyTarget
    if only_raw == "take1":
        only = "take1"
    elif only_raw == "take2":
        only = "take2"
    elif only_raw == "take3":
        only = "take3"
    else:
        only = "all"

    return RunnerConfig(
        comfyui_url=str(args.comfyui_url).strip(),
        cache_dir=cache_dir,
        out_dir=out_dir,
        only=only,
        start_frame=start_frame,
        comfyui_input_dir=comfyui_input_dir,
        duration_sec=int(args.duration_sec),
        wan_width=snap_to_stride(int(args.wan_width), 16),
        wan_height=snap_to_stride(int(args.wan_height), 16),
        wan_fps=int(args.wan_fps),
        ltx_width=snap_to_stride(int(args.ltx_width), 32),
        ltx_height=snap_to_stride(int(args.ltx_height), 32),
        ltx_fps=int(args.ltx_fps),
        audio_steps=int(args.audio_steps),
        audio_cfg=float(args.audio_cfg),
        seed=int(args.seed),
        timeout_sec=float(args.timeout_sec),
    )


def _print_summary(report: dict[str, Any]) -> None:
    gpu = report["gpu"]
    takes: dict[str, Any] = report["takes"]

    print("\n=== RigSlate C3 Audio & Shot-Chaining GPU E2E Summary ===")
    print(f"Status          : {str(report['status']).upper()} ({report['total_duration_sec']}s)")
    print(
        f"GPU             : {gpu['name']} (sku={gpu['sku']}, "
        f"{gpu['vram_total_mb']} MiB, tier={gpu['detected_tier']})"
    )
    print(f"VRAM Flushes    : {len(report['vram_flushes'])} recorded via POST /free")
    for key, info in takes.items():
        print(
            f"  {key:<24} : {info['width']}x{info['height']} {info['duration_ms']}ms "
            f"{info['video_codec']}/{info['audio_codec']} {info['audio_sample_rate']}Hz | "
            f"vol={info['mean_volume_db']} dB | motion={info['motion_diff_mean']} | "
            f"{info['render_sec']}s | sha256={info['sha256'][:12]}..."
        )
    print(f"Report JSON     : {report['report_path']}")


def main(argv: list[str] | None = None) -> int:
    config = _parse_config(argv)
    try:
        report = asyncio.run(run_c3_audio_chaining_e2e(config))
    except CudaRuntimeRequiredError as exc:
        print(f"ERROR (no CUDA GPU): {exc}", file=sys.stderr)
        return EXIT_NO_CUDA_GPU
    except ObjectInfoValidationError as exc:
        print(f"ERROR (ComfyUI /object_info mismatch): {exc}", file=sys.stderr)
        return EXIT_FAILED
    except Exception as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return EXIT_FAILED

    _print_summary(report)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
