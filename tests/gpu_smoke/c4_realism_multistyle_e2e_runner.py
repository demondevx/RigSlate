"""Reproducible CUDA GPU end-to-end realism and multi-style runner for RigSlate.

Usage:
    python -m tests.gpu_smoke.c4_realism_multistyle_e2e_runner \\
        --comfyui-url http://127.0.0.1:8188 \\
        --cache-dir /content/drive/MyDrive/RigSlateCache \\
        --out-dir /content/drive/MyDrive/RigSlateCache/demos_c4 \\
        [--only start_live|wan22_live|ltx23_live|anime|reel|all]

Executes the Cycle-4 realism and multi-style pipeline against a live loopback
ComfyUI runtime on an attached NVIDIA CUDA GPU:
  1. Verifies NVIDIA CUDA GPU presence via nvidia-smi (exits with code 2 if absent),
     verifies ComfyUI /system_stats CUDA device, and validates compiled RigSlate
     Cycle-4 workflows (nodes, required/provided inputs, edges, and model combo
     choices in both legacy and v3 COMBO formats) against live /object_info.
  2. Stage start_live: renders a 1280x720 live-action realism start frame via
     RealVisXL V5.0 with subtle 35mm film grain into live_action_start_frame.png.
  3. Stage wan22_live: renders 1280x720 Wan 2.2 Dual-Expert MoE dolly_push_in,
     resamples smoothly to 24 fps for MMAudio Foley sync, muxes into
     live_action_wan22_dual_moe_720p.mp4, verifies A/V sync and radial push-in.
  4. Stage ltx23_live: renders 1280x704 official 2-Stage HD LTX-2.3 Native Joint AV
     into live_action_ltx23_2stage_hd_av.mp4 and verifies A/V sync and audio spectral
     cleanliness.
  5. Stage anime: renders a 1280x720 anime_2d start frame via FLUX.1-schnell and a
     1280x720 Wan 2.2 Dual-Expert MoE + 24 fps MMAudio clip into
     stylized_anime_720p_mmaudio.mp4, asserting anime is absent from negative prompts.
  6. Stage reel: stitches the two live-action takes with EBU R128 loudness
     normalization and a 150 ms audio crossfade into c4_loudness_crossfade_reel.mp4.
  7. Writes and merges structured verification output into c4_realism_e2e_report.json.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import importlib
import json
import math
import os
import platform
import re
import shutil
import struct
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
from rigslate_server.compiler.workflow_compiler import (  # noqa: E402
    DEFAULT_AUDIO_CFG,
    DEFAULT_AUDIO_NEGATIVE_PROMPT,
    DEFAULT_AUDIO_STEPS,
    MMAUDIO_SYNC_FPS,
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
    find_ffmpeg,
    mux_video_and_audio_atomic,
    prepare_video_for_mmaudio_sync,
    probe_av_sync,
    probe_media,
    remux_mp4_atomic,
    verify_video_non_black,
    write_sidecar_json,
)
from rigslate_server.schemas import HardwareTierId  # noqa: E402
from rigslate_server.security import validate_engine_url  # noqa: E402

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NO_CUDA_GPU = 2

OnlyTarget = Literal["start_live", "wan22_live", "ltx23_live", "anime", "reel", "all"]
ExpectedOutputKind = Literal["image", "video", "audio"]

_NARROW_ERRORS: tuple[type[BaseException], ...] = (
    RigSlateError,
    httpx.HTTPError,
    OSError,
    RuntimeError,
    ValueError,
    KeyError,
    TypeError,
)

DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
DEFAULT_CACHE_DIR = Path("/content/drive/MyDrive/RigSlateCache")
DEFAULT_TIMEOUT_SEC = 1800.0
DEFAULT_DURATION_SEC = 4
DEFAULT_WAN_FPS = 16
DEFAULT_LTX_FPS = 24
DEFAULT_REEL_FPS = 24
DEFAULT_CROSSFADE_MS = 150
DEFAULT_DOLLY_LORA_STRENGTH = 0.7
DEFAULT_LTX_I2V_STRENGTH = 0.85

SEED_START_LIVE = 20260601
SEED_WAN22_LIVE = 20260611
SEED_LTX23_LIVE = 20260622
SEED_ANIME_START = 20260633
SEED_ANIME_VIDEO = 20260644

PRESET_DOLLY_PUSH_IN = "dolly_push_in"

PROMPT_START_LIVE = (
    "candid documentary 35mm photograph of a woman in an olive linen jacket standing on a "
    "sunlit Mediterranean stone terrace overlooking calm blue sea in warm morning daylight, "
    "terracotta planters, crisp authentic skin texture, natural shadows"
)
PROMPT_WAN22_LIVE = (
    "woman in an olive linen jacket smiling gently as warm sea breeze moves her hair on a "
    "sunlit stone terrace overlooking shimmering ocean waves, natural breathing and slight "
    "head turn"
)
AUDIO_PROMPT_WAN22_LIVE = (
    "gentle warm coastal sea breeze, soft distant Mediterranean ocean waves lapping against "
    "rocks, quiet outdoor terrace ambience"
)
PROMPT_LTX23_LIVE = (
    "Slow smooth forward camera dolly push-in toward the woman in an olive linen jacket on "
    "the sunlit stone terrace as warm sea breeze moves her hair and calm blue ocean waves "
    "shimmer below"
)
AUDIO_PROMPT_LTX23_LIVE = (
    "soft coastal morning breeze and gentle distant ocean waves lapping calmly below the "
    "stone terrace"
)
PROMPT_ANIME_START = (
    "vibrant 2D anime film scene of a sunlit Japanese seaside train station platform "
    "overlooking sparkling turquoise ocean, fluffy summer cumulus clouds, red commuter train "
    "approaching along the coastal track, crisp cel-shaded linework"
)
PROMPT_ANIME_VIDEO = (
    "red commuter train gliding smoothly into the sunlit Japanese seaside anime station as "
    "ocean sparkles and wind flutters station banners"
)
AUDIO_PROMPT_ANIME = (
    "gentle coastal wind fluttering banners, soft ocean waves, commuter train gliding "
    "smoothly along steel rails"
)

START_LIVE_FILENAME = "live_action_start_frame.png"
WAN22_LIVE_FILENAME = "live_action_wan22_dual_moe_720p.mp4"
LTX23_LIVE_FILENAME = "live_action_ltx23_2stage_hd_av.mp4"
ANIME_START_FILENAME = "stylized_anime_start_frame.png"
ANIME_VIDEO_FILENAME = "stylized_anime_720p_mmaudio.mp4"
REEL_FILENAME = "c4_loudness_crossfade_reel.mp4"
REPORT_FILENAME = "c4_realism_e2e_report.json"

MIN_VERIFIED_DURATION_MS = 1500
MIN_AUDIBLE_MEAN_DB = AUDIO_AUDIBLE_THRESHOLD_DB
MAX_AV_SYNC_DELTA_MS = 40.0
MIN_MOTION_DIFF_MEAN = 1.0
MIN_IMAGE_LUMA = 4.0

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
    }
)
_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".webm", ".mov", ".mkv", ".avi"})
_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".flac", ".wav", ".mp3", ".ogg", ".m4a", ".aac"})
_L4_TOKEN_RE = re.compile(r"\bL4\b", re.IGNORECASE)
_G4_TOKEN_RE = re.compile(r"\b(?:G4|RTX\s+PRO\s+6000|B200)\b", re.IGNORECASE)


class CudaRuntimeRequiredError(RuntimeError):
    """Raised when no NVIDIA CUDA GPU is attached or ComfyUI is not using CUDA."""


class ObjectInfoValidationError(RuntimeError):
    """Raised when compiled RigSlate workflow graphs fail live /object_info validation."""


class CudaOomExecutionError(RuntimeError):
    """Raised when ComfyUI aborts execution with a CUDA out-of-memory error."""


@dataclass(frozen=True, slots=True)
class GpuTelemetry:
    """NVIDIA CUDA GPU telemetry and detected RigSlate tier."""

    name: str
    sku: str
    vram_total_mb: int
    vram_free_mb: int
    effective_vram_mb: int
    detected_tier: HardwareTierId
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
class ImageVerificationResult:
    """Verification record for a rendered start-frame PNG image."""

    slug: str
    path: str
    width: int
    height: int
    size_bytes: int
    sha256: str
    mean_luma: float
    std_luma: float
    non_black: bool


@dataclass(frozen=True, slots=True)
class Mp4VerificationResult:
    """Full media, audio loudness, A/V sync, non-black, and motion verification for one MP4."""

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
    video_duration_sec: float | None
    audio_duration_sec: float | None
    av_sync_delta_ms: float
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
    """Resolved CLI parameters for a Cycle-4 realism and multi-style E2E run."""

    comfyui_url: str
    cache_dir: Path
    out_dir: Path
    only: OnlyTarget
    comfyui_input_dir: Path | None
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


def _read_existing_report_sync(report_path: Path) -> dict[str, Any]:
    if not report_path.is_file():
        return {}
    try:
        raw = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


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
    """Require an attached NVIDIA CUDA GPU via nvidia-smi and classify active tier."""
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
    return GpuTelemetry(
        name=gpu_name,
        sku=sku,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        effective_vram_mb=effective_vram_mb,
        detected_tier=detected_tier,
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
    if preset_id not in presets:
        available = ", ".join(sorted(presets.keys()))
        raise ValueError(f"Unknown preset '{preset_id}'. Available presets: {available}")
    return presets[preset_id]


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
                "validated_class_types": [],
                "input_keys_checked": 0,
                "validated_model_choices": {},
                "passed": False,
            },
            errors,
        )

    validated_class_types: list[str] = []
    validated_model_choices: dict[str, str] = {}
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
                            f"'{provided_val}' not found in live ComfyUI combo options "
                            f"({len(options)} available: {sample})."
                        )

    summary = {
        "workflow_name": workflow_name,
        "node_count": len(executable_nodes),
        "validated_class_types": sorted(set(validated_class_types)),
        "input_keys_checked": input_keys_checked,
        "validated_model_choices": validated_model_choices,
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
            matched = _match_combo_choice(value, options)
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


def _build_wan22_shot(
    *,
    shot_id: str,
    preset_id: str,
    prompt: str,
    audio_prompt: str,
    visual_style: Literal["live_action_realism", "anime_2d"],
    subtle_film_grain: bool,
) -> dict[str, Any]:
    return {
        "id": shot_id,
        "preset_id": preset_id,
        "prompt": prompt,
        "negative_prompt": "",
        "params": {
            "engine_backend": "wan22_i2v",
            "aspect_ratio": "16:9",
            "duration_sec": DEFAULT_DURATION_SEC,
            "fps": DEFAULT_WAN_FPS,
            "quality_mode": "fast_draft",
            "motion_intensity": DEFAULT_DOLLY_LORA_STRENGTH,
            "lens_mm": 35,
            "speed_curve": "ease_in_out",
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "audio_mode": "mmaudio",
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": DEFAULT_AUDIO_NEGATIVE_PROMPT,
            "audio_steps": DEFAULT_AUDIO_STEPS,
            "audio_cfg": DEFAULT_AUDIO_CFG,
            "enable_audio": True,
        },
    }


def _build_ltx23_shot(
    *,
    shot_id: str,
    preset_id: str,
    prompt: str,
    audio_prompt: str,
) -> dict[str, Any]:
    return {
        "id": shot_id,
        "preset_id": preset_id,
        "prompt": prompt,
        "negative_prompt": "",
        "params": {
            "engine_backend": "ltx_i2v",
            "aspect_ratio": "16:9",
            "duration_sec": DEFAULT_DURATION_SEC,
            "fps": DEFAULT_LTX_FPS,
            "quality_mode": "standard",
            "motion_intensity": DEFAULT_LTX_I2V_STRENGTH,
            "lens_mm": 35,
            "speed_curve": "ease_in_out",
            "visual_style": "live_action_realism",
            "subtle_film_grain": True,
            "audio_mode": "ltx_native",
            "audio_prompt": audio_prompt,
            "enable_audio": True,
        },
    }


def validate_all_compiled_workflows(
    *,
    compiler: WorkflowCompiler,
    presets: dict[str, dict[str, Any]],
    object_info: dict[str, Any],
    include_anime_start: bool,
) -> dict[str, Any]:
    """Compile Cycle-4 workflows and strictly validate nodes, edges, and combos vs /object_info."""
    preset_dolly = _resolve_preset(presets, PRESET_DOLLY_PUSH_IN)

    realvis_compiled = compiler.compile_start_frame(
        prompt=PROMPT_START_LIVE,
        negative_prompt="",
        aspect_ratio="16:9",
        tier="tier_pro_24g",
        seed=SEED_START_LIVE,
        model_preference="auto",
        visual_style="live_action_realism",
        subtle_film_grain=True,
    )
    if realvis_compiled.template_name != "startframe_realvisxl.json":
        raise ObjectInfoValidationError(
            "Expected startframe_realvisxl.json for auto + live_action_realism, "
            f"got '{realvis_compiled.template_name}'."
        )

    wan22_compiled = compiler.compile_i2v(
        shot=_build_wan22_shot(
            shot_id="preflight_wan22_live",
            preset_id=str(preset_dolly["id"]),
            prompt=PROMPT_WAN22_LIVE,
            audio_prompt=AUDIO_PROMPT_WAN22_LIVE,
            visual_style="live_action_realism",
            subtle_film_grain=True,
        ),
        preset=preset_dolly,
        tier="tier_pro_24g",
        seed=SEED_WAN22_LIVE,
        start_frame_name="start_frame.png",
    )
    if not wan22_compiled.resolved_params.get("dual_expert_moe"):
        raise ObjectInfoValidationError(
            "Expected Wan 2.2 Dual-Expert MoE graph on tier_pro_24g, got single-backbone graph."
        )

    ltx23_compiled = compiler.compile_i2v(
        shot=_build_ltx23_shot(
            shot_id="preflight_ltx23_live",
            preset_id=str(preset_dolly["id"]),
            prompt=PROMPT_LTX23_LIVE,
            audio_prompt=AUDIO_PROMPT_LTX23_LIVE,
        ),
        preset=preset_dolly,
        tier="tier_pro_24g",
        seed=SEED_LTX23_LIVE,
        start_frame_name="start_frame.png",
    )
    if not ltx23_compiled.resolved_params.get("two_stage_hd"):
        raise ObjectInfoValidationError(
            "Expected LTX-2.3 2-Stage HD graph on tier_pro_24g, got single-stage graph."
        )

    mmaudio_compiled = compiler.compile_mmaudio_v2a(
        video_filename="preflight_sync24.mp4",
        duration_sec=float(DEFAULT_DURATION_SEC),
        prompt=AUDIO_PROMPT_WAN22_LIVE,
        negative_prompt=DEFAULT_AUDIO_NEGATIVE_PROMPT,
        seed=SEED_WAN22_LIVE,
        steps=DEFAULT_AUDIO_STEPS,
        cfg=DEFAULT_AUDIO_CFG,
        tier="tier_pro_24g",
        input_fps=MMAUDIO_SYNC_FPS,
    )

    workflows_to_check: list[tuple[str, CompiledWorkflow]] = [
        ("startframe_realvisxl", realvis_compiled),
        ("wan22_i2v_fp8", wan22_compiled),
        ("ltx_i2v_fast", ltx23_compiled),
        ("mmaudio_v2a", mmaudio_compiled),
    ]

    if include_anime_start:
        flux_compiled = compiler.compile_start_frame(
            prompt=PROMPT_ANIME_START,
            negative_prompt="",
            aspect_ratio="16:9",
            tier="tier_pro_24g",
            seed=SEED_ANIME_START,
            model_preference="flux1_schnell",
            visual_style="anime_2d",
            subtle_film_grain=False,
        )
        workflows_to_check.append(("startframe_flux_schnell", flux_compiled))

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
            "Live ComfyUI /object_info schema and model validation failed:\n  - "
            + "\n  - ".join(all_errors)
        )

    return {
        "passed": True,
        "object_info_node_count": len(object_info),
        "workflows": workflow_proofs,
    }


def _validate_image_non_black_sync(
    image_path: Path,
    *,
    slug: str,
    expected_width: int | None = None,
    expected_height: int | None = None,
) -> dict[str, Any]:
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
        raise RuntimeError(f"[{slug}] Image '{image_path}' is unreadable: {exc}") from exc

    if expected_width is not None and width != expected_width:
        raise AssertionError(
            f"[{slug}] Expected image width {expected_width}, got {width} ({image_path})."
        )
    if expected_height is not None and height != expected_height:
        raise AssertionError(
            f"[{slug}] Expected image height {expected_height}, got {height} ({image_path})."
        )
    if width < 64 or height < 64:
        raise AssertionError(f"[{slug}] Image dimensions too small: {width}x{height}")
    if mean_luma < MIN_IMAGE_LUMA:
        raise AssertionError(
            f"[{slug}] Image '{image_path.name}' appears black: "
            f"mean_luma={mean_luma} < {MIN_IMAGE_LUMA}"
        )

    return {
        "path": str(image_path),
        "width": int(width),
        "height": int(height),
        "mean_luma": mean_luma,
        "std_luma": std_luma,
        "non_black": True,
        "size_bytes": int(image_path.stat().st_size),
    }


async def verify_image_artifact(
    image_path: Path,
    *,
    slug: str,
    expected_width: int,
    expected_height: int,
) -> ImageVerificationResult:
    """Verify image dimensions, non-black luminance, file size, and SHA-256."""
    stats = await asyncio.to_thread(
        _validate_image_non_black_sync,
        image_path,
        slug=slug,
        expected_width=expected_width,
        expected_height=expected_height,
    )
    sha256 = await compute_sha256(image_path)
    _log(
        "verify",
        f"{slug}: PASS | {stats['width']}x{stats['height']} PNG | "
        f"luma={stats['mean_luma']} (std={stats['std_luma']}) | sha256={sha256[:12]}...",
    )
    return ImageVerificationResult(
        slug=slug,
        path=str(image_path),
        width=int(stats["width"]),
        height=int(stats["height"]),
        size_bytes=int(stats["size_bytes"]),
        sha256=sha256,
        mean_luma=float(stats["mean_luma"]),
        std_luma=float(stats["std_luma"]),
        non_black=bool(stats["non_black"]),
    )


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


async def submit_and_wait(
    *,
    adapter: ComfyUIAdapter,
    graph: dict[str, Any],
    stage_label: str,
    expected_kind: ExpectedOutputKind,
    timeout_sec: float,
) -> tuple[str, OutputRef, list[StepTiming], float]:
    """Submit a workflow via ComfyUIAdapter, stream progress, and return its OutputRef."""
    client_id = f"rigslate-c4-{stage_label}-{uuid.uuid4().hex[:8]}"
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
        name=f"c4-ws-{stage_label}",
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
        name=f"c4-poll-{stage_label}",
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
        with contextlib.suppress(*_NARROW_ERRORS):
            await adapter.interrupt()
        raise TimeoutError(
            f"ComfyUI {stage_label} prompt '{prompt_id}' exceeded timeout of {timeout_sec:.0f}s."
        ) from exc
    finally:
        for task in (ws_task, poll_task):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, *_NARROW_ERRORS):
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


def _central_crop_resize(
    img: Image.Image,
    *,
    crop_ratio: float,
    target_size: tuple[int, int],
) -> Image.Image:
    orig_w, orig_h = img.size
    crop_w = max(8, min(orig_w, round(orig_w * crop_ratio)))
    crop_h = max(8, min(orig_h, round(orig_h * crop_ratio)))
    left = max(0, (orig_w - crop_w) // 2)
    top = max(0, (orig_h - crop_h) // 2)
    right = min(orig_w, left + crop_w)
    bottom = min(orig_h, top + crop_h)
    cropped = img.crop((left, top, right, bottom))
    return cropped.resize(target_size, Image.Resampling.BILINEAR)


def _mean_l1_rgb(img_a: Image.Image, img_b: Image.Image) -> float:
    diff = ImageChops.difference(img_a, img_b)
    stat = ImageStat.Stat(diff)
    return sum(float(ch) for ch in stat.mean) / float(len(stat.mean))


def _compute_optional_radial_optical_flow(
    early_ref: Image.Image,
    late_ref: Image.Image,
) -> tuple[float | None, bool]:
    """Compute mean outward radial optical flow from frame center if cv2 and numpy exist."""
    try:
        cv2 = importlib.import_module("cv2")
        np = importlib.import_module("numpy")
    except ImportError:
        return (None, False)

    gray_early = np.asarray(early_ref.convert("L"), dtype=np.uint8)
    gray_late = np.asarray(late_ref.convert("L"), dtype=np.uint8)
    if gray_early.shape != gray_late.shape or gray_early.ndim != 2:
        return (None, True)

    flow = cv2.calcOpticalFlowFarneback(
        gray_early,
        gray_late,
        None,
        0.5,
        3,
        21,
        3,
        5,
        1.2,
        0,
    )
    height, width = gray_early.shape
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    ys, xs = np.mgrid[0:height, 0:width]
    rx = xs.astype(np.float32) - cx
    ry = ys.astype(np.float32) - cy
    radius = np.hypot(rx, ry)
    min_radius = max(1.0, 0.05 * min(width, height))
    mask = radius >= min_radius
    if not bool(np.any(mask)):
        return (0.0, True)

    ux = rx[mask] / radius[mask]
    uy = ry[mask] / radius[mask]
    radial_dot = flow[..., 0][mask] * ux + flow[..., 1][mask] * uy
    return (round(float(np.mean(radial_dot)), 4), True)


def _analyze_radial_push_in_sync(
    early_jpg: Path,
    late_jpg: Path,
    *,
    early_ts: float,
    late_ts: float,
) -> dict[str, Any]:
    with Image.open(early_jpg) as raw_early, Image.open(late_jpg) as raw_late:
        raw_early.load()
        raw_late.load()
        early_rgb = raw_early.convert("RGB")
        late_rgb = raw_late.convert("RGB")

    try:
        orig_w, orig_h = early_rgb.size
        if late_rgb.size != (orig_w, orig_h):
            late_rgb = late_rgb.resize((orig_w, orig_h), Image.Resampling.BILINEAR)

        eval_w = min(320, orig_w)
        eval_h = max(64, round(eval_w * (orig_h / float(orig_w))))
        eval_size = (eval_w, eval_h)

        early_ref = early_rgb.resize(eval_size, Image.Resampling.BILINEAR)
        late_ref = late_rgb.resize(eval_size, Image.Resampling.BILINEAR)
        l1_at_identity = _mean_l1_rgb(early_ref, late_ref)

        best_scale = 1.0
        best_l1 = l1_at_identity

        # Sweep [0.88 .. 1.18] in 0.005 increments (61 points).
        for step_idx in range(61):
            scale = round(0.88 + step_idx * 0.005, 4)
            if abs(scale - 1.0) < 1e-9:
                candidate_l1 = l1_at_identity
            elif scale > 1.0:
                zoomed_early = _central_crop_resize(
                    early_rgb,
                    crop_ratio=1.0 / scale,
                    target_size=eval_size,
                )
                candidate_l1 = _mean_l1_rgb(zoomed_early, late_ref)
                zoomed_early.close()
            else:
                zoomed_late = _central_crop_resize(
                    late_rgb,
                    crop_ratio=scale,
                    target_size=eval_size,
                )
                candidate_l1 = _mean_l1_rgb(early_ref, zoomed_late)
                zoomed_late.close()

            if candidate_l1 < best_l1:
                best_l1 = candidate_l1
                best_scale = scale

        radial_flow_mean, optical_flow_available = _compute_optional_radial_optical_flow(
            early_ref,
            late_ref,
        )
        early_ref.close()
        late_ref.close()
    finally:
        early_rgb.close()
        late_rgb.close()

    push_in_confirmed = bool(
        best_scale > 1.0 or (radial_flow_mean is not None and radial_flow_mean > 0.0)
    )
    return {
        "early_timestamp_sec": round(early_ts, 3),
        "late_timestamp_sec": round(late_ts, 3),
        "scale_search_min": 0.88,
        "scale_search_max": 1.18,
        "best_scale_factor": round(best_scale, 4),
        "l1_at_identity": round(l1_at_identity, 4),
        "l1_at_best_scale": round(best_l1, 4),
        "l1_improvement": round(max(0.0, l1_at_identity - best_l1), 4),
        "radial_flow_mean": radial_flow_mean,
        "optical_flow_available": optical_flow_available,
        "push_in_confirmed": push_in_confirmed,
    }


async def measure_radial_push_in(mp4_path: Path) -> dict[str, Any]:
    """Measure forward camera push-in between 15% and 85% timestamps of an MP4."""
    probe = await probe_media(mp4_path)
    raw_duration_ms = probe.get("duration_ms")
    if (
        not isinstance(raw_duration_ms, int)
        or isinstance(raw_duration_ms, bool)
        or raw_duration_ms <= 0
    ):
        raise RuntimeError(f"Cannot measure radial push-in: invalid duration for '{mp4_path}'.")

    duration_sec = raw_duration_ms / 1000.0
    early_ts = duration_sec * 0.15
    late_ts = duration_sec * 0.85

    tmp_dir = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix="rigslate_c4_pushin_"))
    try:
        early_jpg = tmp_dir / "early.jpg"
        late_jpg = tmp_dir / "late.jpg"
        await _extract_keyframe_jpeg(mp4_path, early_jpg, early_ts)
        await _extract_keyframe_jpeg(mp4_path, late_jpg, late_ts)
        result = await asyncio.to_thread(
            _analyze_radial_push_in_sync,
            early_jpg,
            late_jpg,
            early_ts=early_ts,
            late_ts=late_ts,
        )
    finally:
        await asyncio.to_thread(shutil.rmtree, tmp_dir, ignore_errors=True)

    _log(
        "metric",
        f"radial_push_in ({mp4_path.name}): best_scale={result['best_scale_factor']}, "
        f"radial_flow_mean={result['radial_flow_mean']}, "
        f"push_in_confirmed={result['push_in_confirmed']}",
    )
    return result


def _radix2_fft(values: list[complex]) -> list[complex]:
    """Iterative in-place Radix-2 Cooley-Tukey FFT for pure-Python spectral fallback."""
    n = len(values)
    if n <= 1:
        return list(values)
    out = list(values)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            out[i], out[j] = out[j], out[i]

    size = 2
    while size <= n:
        half = size // 2
        angle_step = -2.0 * math.pi / size
        w_step = complex(math.cos(angle_step), math.sin(angle_step))
        for start in range(0, n, size):
            w = 1.0 + 0.0j
            for k in range(half):
                u = out[start + k]
                t = w * out[start + k + half]
                out[start + k] = u + t
                out[start + k + half] = u - t
                w *= w_step
        size <<= 1
    return out


def _analyze_pcm_spectral_health_sync(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 16000,
) -> dict[str, Any]:
    sample_count = len(pcm_bytes) // 4
    if sample_count == 0:
        raise RuntimeError("Decoded PCM audio stream is empty.")

    fft_size = 1024
    hf_bin = max(1, round(4000.0 * fft_size / float(sample_rate)))

    try:
        np = importlib.import_module("numpy")
    except ImportError:
        np = None

    if np is not None:
        samples = np.frombuffer(pcm_bytes[: sample_count * 4], dtype="<f4")
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        rms = float(np.sqrt(np.mean(samples * samples)))
        peak_amp = float(np.max(np.abs(samples)))
        clipping_fraction = float(np.mean(np.abs(samples) >= 0.99))

        window = np.hanning(fft_size).astype(np.float32)
        hop = fft_size // 2
        total_energy = 0.0
        hf_energy = 0.0
        if sample_count < fft_size:
            padded = np.zeros(fft_size, dtype=np.float32)
            padded[:sample_count] = samples
            spec = np.fft.rfft(padded * window)
            power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float64)
            total_energy = float(np.sum(power[1:]))
            hf_energy = float(np.sum(power[hf_bin:]))
        else:
            for offset in range(0, sample_count - fft_size + 1, hop):
                frame = samples[offset : offset + fft_size] * window
                spec = np.fft.rfft(frame)
                power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float64)
                total_energy += float(np.sum(power[1:]))
                hf_energy += float(np.sum(power[hf_bin:]))
        backend = "numpy"
    else:
        raw_vals = struct.unpack(f"<{sample_count}f", pcm_bytes[: sample_count * 4])
        clean_vals = [val if math.isfinite(val) else 0.0 for val in raw_vals]
        sum_sq = sum(val * val for val in clean_vals)
        rms = math.sqrt(sum_sq / float(sample_count))
        peak_amp = max(abs(val) for val in clean_vals)
        clipped = sum(1 for val in clean_vals if abs(val) >= 0.99)
        clipping_fraction = clipped / float(sample_count)

        hann = [
            0.5 * (1.0 - math.cos(2.0 * math.pi * idx / (fft_size - 1))) for idx in range(fft_size)
        ]
        nyquist_bin = fft_size // 2
        total_energy = 0.0
        hf_energy = 0.0

        if sample_count <= fft_size:
            offsets = [0]
        else:
            max_frames = 24
            max_offset = sample_count - fft_size
            stride = max(fft_size // 2, max_offset // max(1, max_frames - 1))
            offsets = list(range(0, max_offset + 1, stride))[:max_frames]

        for offset in offsets:
            segment = clean_vals[offset : offset + fft_size]
            if len(segment) < fft_size:
                segment = segment + [0.0] * (fft_size - len(segment))
            windowed = [complex(segment[idx] * hann[idx], 0.0) for idx in range(fft_size)]
            spectrum = _radix2_fft(windowed)
            for bin_idx in range(1, nyquist_bin + 1):
                c_val = spectrum[bin_idx]
                power = c_val.real * c_val.real + c_val.imag * c_val.imag
                total_energy += power
                if bin_idx >= hf_bin:
                    hf_energy += power
        backend = "stdlib"

    rms_db = round(20.0 * math.log10(max(rms, 1e-9)), 2) if rms > 1e-9 else -120.0
    hf_ratio = round(hf_energy / total_energy, 5) if total_energy > 1e-18 else 0.0
    clipping_frac_rounded = round(clipping_fraction, 6)
    spectral_clean = bool(
        rms_db > MIN_AUDIBLE_MEAN_DB and clipping_frac_rounded < 0.02 and hf_ratio < 0.65
    )

    return {
        "sample_rate": sample_rate,
        "sample_count": sample_count,
        "duration_sec": round(sample_count / float(sample_rate), 3),
        "hf_energy_ratio_above_4khz": hf_ratio,
        "rms_db": rms_db,
        "peak_amplitude": round(peak_amp, 4),
        "clipping_fraction": clipping_frac_rounded,
        "spectral_clean": spectral_clean,
        "backend": backend,
    }


async def measure_audio_spectral_health(media_path: Path) -> dict[str, Any]:
    """Decode audio to 16 kHz mono float32 PCM and evaluate HF energy ratio, RMS, and clipping."""
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary was not found on PATH.")

    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_bytes, stderr_bytes = await proc.communicate()
    if proc.returncode != 0 or not stdout_bytes:
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg PCM decode failed for '{media_path.name}' "
            f"(exit={proc.returncode}): {stderr_text}"
        )

    result = await asyncio.to_thread(_analyze_pcm_spectral_health_sync, stdout_bytes)
    _log(
        "metric",
        f"audio_spectral_health ({media_path.name}): rms_db={result['rms_db']}, "
        f"hf_ratio_4khz={result['hf_energy_ratio_above_4khz']}, "
        f"clipping={result['clipping_fraction']}, clean={result['spectral_clean']}",
    )
    return result


async def verify_mp4_artifact(
    mp4_path: Path,
    *,
    slug: str,
    keyframes_dir: Path,
    keyframe_prefix: str,
    render_sec: float,
    expected_width: int,
    expected_height: int,
    expected_fps: float | None = None,
) -> Mp4VerificationResult:
    """Run strict video, audio loudness, A/V sync, non-black, and motion verification on an MP4."""
    probe, av_sync = await asyncio.gather(
        probe_media(mp4_path),
        probe_av_sync(mp4_path),
    )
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
    if raw_width != expected_width or raw_height != expected_height:
        raise AssertionError(
            f"[{slug}] Expected dimensions {expected_width}x{expected_height}, "
            f"got {raw_width}x{raw_height} ({mp4_path})."
        )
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
    if expected_fps is not None and (fps is None or abs(fps - expected_fps) > 0.5):
        raise AssertionError(f"[{slug}] Expected fps near {expected_fps}, got {fps} ({mp4_path}).")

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

    raw_sync_delta = av_sync.get("av_sync_delta_ms")
    if (
        not isinstance(raw_sync_delta, (int, float))
        or isinstance(raw_sync_delta, bool)
        or float(raw_sync_delta) > MAX_AV_SYNC_DELTA_MS
    ):
        raise AssertionError(
            f"[{slug}] A/V sync delta {raw_sync_delta} ms exceeds limit "
            f"{MAX_AV_SYNC_DELTA_MS} ms (video={av_sync.get('video_duration_sec')}s, "
            f"audio={av_sync.get('audio_duration_sec')}s)."
        )
    av_sync_delta_ms = round(float(raw_sync_delta), 2)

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

    start_jpg = keyframes_dir / f"{keyframe_prefix}_start.jpg"
    mid_jpg = keyframes_dir / f"{keyframe_prefix}_mid.jpg"
    end_jpg = keyframes_dir / f"{keyframe_prefix}_end.jpg"

    await _extract_keyframe_jpeg(mp4_path, start_jpg, t_start)
    await _extract_keyframe_jpeg(mp4_path, mid_jpg, t_mid)
    await _extract_keyframe_jpeg(mp4_path, end_jpg, t_end)

    motion_diff_mean, diff_start_mid, diff_mid_end = await asyncio.to_thread(
        _compute_keyframe_motion_sync,
        start_jpg,
        mid_jpg,
        end_jpg,
    )
    if motion_diff_mean < MIN_MOTION_DIFF_MEAN:
        raise AssertionError(
            f"[{slug}] Insufficient motion between start and end keyframes: "
            f"motion_diff_mean={motion_diff_mean} (required >= {MIN_MOTION_DIFF_MEAN})."
        )

    sha256 = await compute_sha256(mp4_path)
    size_bytes = await asyncio.to_thread(_file_size_sync, mp4_path)

    raw_vid_sec = av_sync.get("video_duration_sec")
    raw_aud_sec = av_sync.get("audio_duration_sec")
    video_duration_sec = (
        round(float(raw_vid_sec), 4)
        if isinstance(raw_vid_sec, (int, float)) and not isinstance(raw_vid_sec, bool)
        else None
    )
    audio_duration_sec = (
        round(float(raw_aud_sec), 4)
        if isinstance(raw_aud_sec, (int, float)) and not isinstance(raw_aud_sec, bool)
        else None
    )

    _log(
        "verify",
        f"{slug}: PASS | {raw_width}x{raw_height} {raw_duration_ms}ms {fps}fps "
        f"{video_codec}/{audio_codec} {raw_sample_rate}Hz | mean_vol={mean_volume_db} dB | "
        f"av_sync={av_sync_delta_ms}ms | luma={luma_info['mean_luma']} | "
        f"motion_diff={motion_diff_mean}",
    )
    return Mp4VerificationResult(
        slug=slug,
        path=str(mp4_path),
        size_bytes=size_bytes,
        sha256=sha256,
        width=int(raw_width),
        height=int(raw_height),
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
        video_duration_sec=video_duration_sec,
        audio_duration_sec=audio_duration_sec,
        av_sync_delta_ms=av_sync_delta_ms,
        non_black=bool(luma_info.get("non_black")),
        mean_luma=float(luma_info["mean_luma"]),
        min_luma=float(luma_info["min_luma"]),
        max_luma=float(luma_info["max_luma"]),
        motion_diff_mean=motion_diff_mean,
        motion_diff_start_to_mid=diff_start_mid,
        motion_diff_mid_to_end=diff_mid_end,
        keyframes={
            "start": str(start_jpg),
            "mid": str(mid_jpg),
            "end": str(end_jpg),
        },
        render_sec=round(render_sec, 2),
    )


async def _run_start_frame_stage(
    *,
    stage_label: str,
    slug: str,
    prompt: str,
    negative_prompt: str,
    model_preference: Literal["auto", "flux1_schnell"],
    visual_style: Literal["live_action_realism", "anime_2d"],
    subtle_film_grain: bool,
    seed: int,
    dest_png: Path,
    compiler: WorkflowCompiler,
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    timeout_sec: float,
    vram_flushes: list[VramFlushRecord],
    forbid_anime_in_negative: bool = False,
) -> tuple[dict[str, Any], ImageVerificationResult]:
    """Flush VRAM, compile start frame, render on ComfyUI (with OOM fallback), and verify PNG."""
    flush_before = await flush_vram_and_record(adapter, label=f"before_{stage_label}")
    vram_flushes.append(flush_before)

    stage_start = time.monotonic()
    tier_used: HardwareTierId = "tier_pro_24g"
    oom_retried = False

    def _compile_for_tier(tier: HardwareTierId) -> CompiledWorkflow:
        compiled = compiler.compile_start_frame(
            prompt=prompt,
            negative_prompt=negative_prompt,
            aspect_ratio="16:9",
            tier=tier,
            seed=seed,
            model_preference=model_preference,
            visual_style=visual_style,
            subtle_film_grain=subtle_film_grain,
        )
        compiled_neg = str(compiled.resolved_params.get("compiled_negative_prompt") or "")
        if forbid_anime_in_negative and "anime" in compiled_neg.lower():
            raise AssertionError(
                f"[{stage_label}] 'anime' must NOT appear in compiled negative prompt for "
                f"visual_style='{visual_style}', got: {compiled_neg!r}"
            )
        if visual_style == "live_action_realism" and "anime" not in compiled_neg.lower():
            raise AssertionError(
                f"[{stage_label}] Expected live_action_realism style engine to inject negative "
                f"guards when negative_prompt is empty, got: {compiled_neg!r}"
            )
        return compiled

    compiled = _compile_for_tier(tier_used)
    graph = resolve_graph_model_choices(stage_label, compiled.graph, object_info)

    _log(
        stage_label,
        f"Rendering start frame | template={compiled.template_name} "
        f"model={compiled.resolved_params['model_filename']} "
        f"style={visual_style} grain={subtle_film_grain} "
        f"{compiled.resolved_params['width']}x{compiled.resolved_params['height']} "
        f"steps={compiled.resolved_params['steps']} cfg={compiled.resolved_params['cfg']} "
        f"seed={seed}",
    )

    try:
        prompt_id, output_ref, step_timings, inference_sec = await submit_and_wait(
            adapter=adapter,
            graph=graph,
            stage_label=stage_label,
            expected_kind="image",
            timeout_sec=timeout_sec,
        )
    except CudaOomExecutionError:
        _log(
            stage_label,
            "CUDA OOM on tier_pro_24g; flushing VRAM and retrying on tier_std_16g (tiled VAE)...",
        )
        oom_retried = True
        tier_used = "tier_std_16g"
        vram_flushes.append(await flush_vram_and_record(adapter, label=f"{stage_label}_oom_retry"))
        compiled = _compile_for_tier(tier_used)
        graph = resolve_graph_model_choices(f"{stage_label}_retry", compiled.graph, object_info)
        prompt_id, output_ref, step_timings, inference_sec = await submit_and_wait(
            adapter=adapter,
            graph=graph,
            stage_label=f"{stage_label}_retry",
            expected_kind="image",
            timeout_sec=timeout_sec,
        )

    await adapter.fetch_output(output_ref, dest_png)
    verified = await verify_image_artifact(
        dest_png,
        slug=slug,
        expected_width=1280,
        expected_height=720,
    )
    total_sec = round(time.monotonic() - stage_start, 2)

    detail: dict[str, Any] = {
        **asdict(verified),
        "template_name": compiled.template_name,
        "model_id": str(compiled.resolved_params.get("model_id") or ""),
        "model_filename": str(compiled.resolved_params.get("model_filename") or ""),
        "visual_style": visual_style,
        "subtle_film_grain": subtle_film_grain,
        "tier_used": tier_used,
        "oom_retried": oom_retried,
        "seed": seed,
        "steps": int(compiled.resolved_params["steps"]),
        "cfg": float(compiled.resolved_params["cfg"]),
        "compiled_prompt": str(compiled.resolved_params.get("compiled_prompt") or ""),
        "compiled_negative_prompt": str(
            compiled.resolved_params.get("compiled_negative_prompt") or ""
        ),
        "negative_excludes_anime": "anime"
        not in str(compiled.resolved_params.get("compiled_negative_prompt") or "").lower(),
        "prompt_id": prompt_id,
        "workflow_hash": compiled.workflow_hash,
        "comfyui_output_filename": output_ref.filename,
        "inference_sec": inference_sec,
        "render_sec": total_sec,
        "step_timings": [asdict(st) for st in step_timings],
        "vram_flush_before": asdict(flush_before),
    }
    return detail, verified


async def _run_wan22_dual_moe_mmaudio_stage(
    *,
    stage_label: str,
    slug: str,
    keyframe_prefix: str,
    start_frame_png: Path,
    upload_start_name: str,
    scene_prompt: str,
    audio_prompt: str,
    visual_style: Literal["live_action_realism", "anime_2d"],
    subtle_film_grain: bool,
    seed: int,
    dest_mp4: Path,
    preset: dict[str, Any],
    compiler: WorkflowCompiler,
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    config: RunnerConfig,
    intermediate_dir: Path,
    keyframes_dir: Path,
    vram_flushes: list[VramFlushRecord],
    forbid_anime_in_negative: bool = False,
) -> tuple[dict[str, Any], Mp4VerificationResult]:
    """Run Wan 2.2 Dual-Expert MoE 720p -> /free -> 24 fps sync -> MMAudio -> atomic mux."""
    stage_start = time.monotonic()

    start_verified = await verify_image_artifact(
        start_frame_png,
        slug=f"{stage_label}_input_start_frame",
        expected_width=1280,
        expected_height=720,
    )

    flush_before_video = await flush_vram_and_record(
        adapter,
        label=f"before_{stage_label}_video",
    )
    vram_flushes.append(flush_before_video)

    uploaded_start = await stage_input_file(
        adapter=adapter,
        src_path=start_frame_png,
        target_name=upload_start_name,
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=intermediate_dir,
    )

    tier_used: HardwareTierId = "tier_pro_24g"
    oom_retried = False

    def _compile_wan22(tier: HardwareTierId) -> CompiledWorkflow:
        compiled = compiler.compile_i2v(
            shot=_build_wan22_shot(
                shot_id=f"c4_{stage_label}",
                preset_id=str(preset["id"]),
                prompt=scene_prompt,
                audio_prompt=audio_prompt,
                visual_style=visual_style,
                subtle_film_grain=subtle_film_grain,
            ),
            preset=preset,
            tier=tier,
            seed=seed,
            start_frame_name=uploaded_start,
        )
        rp = compiled.resolved_params
        if not rp.get("dual_expert_moe"):
            raise AssertionError(f"[{stage_label}] Expected dual_expert_moe=True.")
        if int(rp.get("width") or 0) != 1280 or int(rp.get("height") or 0) != 720:
            raise AssertionError(
                f"[{stage_label}] Expected 1280x720 Wan 2.2 compile, "
                f"got {rp.get('width')}x{rp.get('height')}."
            )
        if int(rp.get("frame_count") or 0) != 65:
            raise AssertionError(
                f"[{stage_label}] Expected 65 frames (4s @ 16fps), got {rp.get('frame_count')}."
            )
        if int(rp.get("steps") or 0) != 8 or int(rp.get("moe_split_step") or 0) != 4:
            raise AssertionError(
                f"[{stage_label}] Expected 8 steps with split_step=4, "
                f"got steps={rp.get('steps')} split={rp.get('moe_split_step')}."
            )
        if str(rp.get("lora_name") or "") != "wan_cam_dolly_in_v1.safetensors":
            raise AssertionError(
                f"[{stage_label}] Expected camera LoRA 'wan_cam_dolly_in_v1.safetensors', "
                f"got {rp.get('lora_name')!r}."
            )
        if abs(float(rp.get("lora_strength") or 0.0) - DEFAULT_DOLLY_LORA_STRENGTH) > 1e-6:
            raise AssertionError(
                f"[{stage_label}] Expected camera LoRA strength {DEFAULT_DOLLY_LORA_STRENGTH}, "
                f"got {rp.get('lora_strength')!r}."
            )
        if "push-in camera" not in str(rp.get("compiled_prompt") or "").lower():
            raise AssertionError(
                f"[{stage_label}] Expected 'Push-in camera' trigger phrase in compiled prompt."
            )
        compiled_neg = str(rp.get("negative_prompt") or "")
        if forbid_anime_in_negative and "anime" in compiled_neg.lower():
            raise AssertionError(
                f"[{stage_label}] 'anime' must NOT appear in Wan 2.2 negative prompt for "
                f"visual_style='{visual_style}', got: {compiled_neg!r}"
            )
        return compiled

    wan_compiled = _compile_wan22(tier_used)
    wan_graph = resolve_graph_model_choices(
        f"{stage_label}_wan22",
        wan_compiled.graph,
        object_info,
    )

    _log(
        stage_label,
        f"Stage 1 (Wan 2.2 Dual-Expert MoE): style={visual_style} preset={preset['id']} "
        f"lora={wan_compiled.resolved_params['lora_name']}@"
        f"{wan_compiled.resolved_params['lora_strength']} "
        f"{wan_compiled.resolved_params['width']}x{wan_compiled.resolved_params['height']} "
        f"{wan_compiled.resolved_params['frame_count']} frames @ "
        f"{wan_compiled.resolved_params['fps']} fps, "
        f"steps={wan_compiled.resolved_params['steps']} "
        f"(split={wan_compiled.resolved_params['moe_split_step']}), "
        f"cfg={wan_compiled.resolved_params['cfg']}",
    )

    try:
        video_prompt_id, video_ref, video_steps, video_render_sec = await submit_and_wait(
            adapter=adapter,
            graph=wan_graph,
            stage_label=f"{stage_label}_wan22",
            expected_kind="video",
            timeout_sec=config.timeout_sec,
        )
    except CudaOomExecutionError:
        _log(
            stage_label,
            "CUDA OOM on tier_pro_24g; flushing VRAM and retrying Wan 2.2 on tier_std_16g "
            "(1280x720 CPU CLIP + tiled VAE)...",
        )
        oom_retried = True
        tier_used = "tier_std_16g"
        vram_flushes.append(
            await flush_vram_and_record(adapter, label=f"{stage_label}_wan22_oom_retry")
        )
        wan_compiled = _compile_wan22(tier_used)
        wan_graph = resolve_graph_model_choices(
            f"{stage_label}_wan22_retry",
            wan_compiled.graph,
            object_info,
        )
        video_prompt_id, video_ref, video_steps, video_render_sec = await submit_and_wait(
            adapter=adapter,
            graph=wan_graph,
            stage_label=f"{stage_label}_wan22_retry",
            expected_kind="video",
            timeout_sec=config.timeout_sec,
        )

    raw_mp4 = intermediate_dir / f"rigslate_c4_{stage_label}_raw.mp4"
    await adapter.fetch_output(video_ref, raw_mp4)

    flush_before_audio = await flush_vram_and_record(
        adapter,
        label=f"before_{stage_label}_mmaudio",
    )
    vram_flushes.append(flush_before_audio)

    sync24_name = f"rigslate_c4_{stage_label}_sync24.mp4"
    sync24_mp4 = intermediate_dir / sync24_name
    sync_info = await prepare_video_for_mmaudio_sync(
        raw_mp4,
        sync24_mp4,
        target_fps=MMAUDIO_SYNC_FPS,
    )
    raw_sync_dur = sync_info.get("duration_sec")
    audio_duration_sec = (
        round(float(raw_sync_dur), 4)
        if isinstance(raw_sync_dur, (int, float))
        and not isinstance(raw_sync_dur, bool)
        and float(raw_sync_dur) > 0.0
        else float(DEFAULT_DURATION_SEC)
    )

    staged_sync24_name = await stage_input_file(
        adapter=adapter,
        src_path=sync24_mp4,
        target_name=sync24_name,
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=intermediate_dir,
    )

    mmaudio_compiled = compiler.compile_mmaudio_v2a(
        video_filename=staged_sync24_name,
        duration_sec=audio_duration_sec,
        prompt=audio_prompt,
        negative_prompt=DEFAULT_AUDIO_NEGATIVE_PROMPT,
        seed=seed,
        steps=DEFAULT_AUDIO_STEPS,
        cfg=DEFAULT_AUDIO_CFG,
        tier="tier_pro_24g",
        input_fps=MMAUDIO_SYNC_FPS,
    )
    mmaudio_graph = resolve_graph_model_choices(
        f"{stage_label}_mmaudio",
        mmaudio_compiled.graph,
        object_info,
    )

    _log(
        stage_label,
        f"Stage 2 (MMAudio V2A @ 24fps): duration={audio_duration_sec}s "
        f"steps={DEFAULT_AUDIO_STEPS} cfg={DEFAULT_AUDIO_CFG}",
    )
    audio_prompt_id, audio_ref, audio_steps, audio_render_sec = await submit_and_wait(
        adapter=adapter,
        graph=mmaudio_graph,
        stage_label=f"{stage_label}_mmaudio",
        expected_kind="audio",
        timeout_sec=config.timeout_sec,
    )

    audio_suffix = Path(audio_ref.filename).suffix.lower() or ".flac"
    stage2_audio_path = intermediate_dir / f"rigslate_c4_{stage_label}_audio{audio_suffix}"
    await adapter.fetch_output(audio_ref, stage2_audio_path)

    mux_start = time.monotonic()
    await mux_video_and_audio_atomic(raw_mp4, stage2_audio_path, dest_mp4)
    mux_sec = round(time.monotonic() - mux_start, 2)

    total_render_sec = round(time.monotonic() - stage_start, 2)
    verified = await verify_mp4_artifact(
        dest_mp4,
        slug=slug,
        keyframes_dir=keyframes_dir,
        keyframe_prefix=keyframe_prefix,
        render_sec=total_render_sec,
        expected_width=1280,
        expected_height=720,
    )

    rp = wan_compiled.resolved_params
    detail: dict[str, Any] = {
        **asdict(verified),
        "engine_backend": "wan22_i2v",
        "tier_used": tier_used,
        "oom_retried": oom_retried,
        "preset_id": str(preset["id"]),
        "visual_style": visual_style,
        "subtle_film_grain": subtle_film_grain,
        "quality_mode": "fast_draft",
        "dual_expert_moe": bool(rp.get("dual_expert_moe")),
        "moe_split_step": rp.get("moe_split_step"),
        "high_noise_model": str(rp.get("high_noise_model") or ""),
        "low_noise_model": str(rp.get("low_noise_model") or ""),
        "lora_name": str(rp.get("lora_name") or ""),
        "lora_strength": float(rp.get("lora_strength") or 0.0),
        "lora_trigger_phrase": str(rp.get("lora_trigger_phrase") or ""),
        "steps": int(rp["steps"]),
        "cfg": float(rp["cfg"]),
        "seed": seed,
        "compiled_prompt": str(rp.get("compiled_prompt") or ""),
        "negative_prompt": str(rp.get("negative_prompt") or ""),
        "negative_excludes_anime": "anime" not in str(rp.get("negative_prompt") or "").lower(),
        "start_frame_path": str(start_frame_png),
        "start_frame_sha256": start_verified.sha256,
        "uploaded_start_frame": uploaded_start,
        "video_prompt_id": video_prompt_id,
        "video_workflow_hash": wan_compiled.workflow_hash,
        "video_render_sec": video_render_sec,
        "video_step_timings": [asdict(st) for st in video_steps],
        "vram_flush_before_video": asdict(flush_before_video),
        "vram_flush_before_mmaudio": asdict(flush_before_audio),
        "mmaudio_sync_24fps": sync_info,
        "staged_sync24_video": staged_sync24_name,
        "audio_mode": "mmaudio",
        "audio_prompt": audio_prompt,
        "audio_prompt_id": audio_prompt_id,
        "audio_workflow_hash": mmaudio_compiled.workflow_hash,
        "audio_output_filename": audio_ref.filename,
        "audio_render_sec": audio_render_sec,
        "audio_step_timings": [asdict(st) for st in audio_steps],
        "mux_sec": mux_sec,
    }
    return detail, verified


async def _run_ltx23_live_stage(
    *,
    start_frame_png: Path,
    dest_mp4: Path,
    preset: dict[str, Any],
    compiler: WorkflowCompiler,
    adapter: ComfyUIAdapter,
    object_info: dict[str, Any],
    config: RunnerConfig,
    intermediate_dir: Path,
    keyframes_dir: Path,
    vram_flushes: list[VramFlushRecord],
) -> tuple[dict[str, Any], Mp4VerificationResult]:
    """Run LTX-2.3 official 2-Stage HD (640x352 -> 1280x704) Native Joint AV stage."""
    stage_start = time.monotonic()

    start_verified = await verify_image_artifact(
        start_frame_png,
        slug="ltx23_live_input_start_frame",
        expected_width=1280,
        expected_height=720,
    )

    flush_before = await flush_vram_and_record(adapter, label="before_ltx23_live")
    vram_flushes.append(flush_before)

    uploaded_start = await stage_input_file(
        adapter=adapter,
        src_path=start_frame_png,
        target_name="rigslate_c4_ltx23_live_start.png",
        comfyui_input_dir=config.comfyui_input_dir,
        staging_dir=intermediate_dir,
    )

    tier_used: HardwareTierId = "tier_pro_24g"
    oom_retried = False

    def _compile_ltx23(tier: HardwareTierId) -> CompiledWorkflow:
        compiled = compiler.compile_i2v(
            shot=_build_ltx23_shot(
                shot_id="c4_ltx23_live",
                preset_id=str(preset["id"]),
                prompt=PROMPT_LTX23_LIVE,
                audio_prompt=AUDIO_PROMPT_LTX23_LIVE,
            ),
            preset=preset,
            tier=tier,
            seed=SEED_LTX23_LIVE,
            start_frame_name=uploaded_start,
        )
        rp = compiled.resolved_params
        if not rp.get("two_stage_hd"):
            raise AssertionError("[ltx23_live] Expected two_stage_hd=True.")
        if int(rp.get("stage1_width") or 0) != 640 or int(rp.get("stage1_height") or 0) != 352:
            raise AssertionError(
                "[ltx23_live] Expected Stage 1 dimensions 640x352, "
                f"got {rp.get('stage1_width')}x{rp.get('stage1_height')}."
            )
        if int(rp.get("width") or 0) != 1280 or int(rp.get("height") or 0) != 704:
            raise AssertionError(
                "[ltx23_live] Expected Stage 2 dimensions 1280x704, "
                f"got {rp.get('width')}x{rp.get('height')}."
            )
        if int(rp.get("frame_count") or 0) != 97 or int(rp.get("fps") or 0) != 24:
            raise AssertionError(
                "[ltx23_live] Expected 97 frames @ 24 fps, "
                f"got {rp.get('frame_count')} @ {rp.get('fps')}."
            )
        return compiled

    ltx_compiled = _compile_ltx23(tier_used)
    ltx_graph = resolve_graph_model_choices("ltx23_live", ltx_compiled.graph, object_info)

    _log(
        "ltx23_live",
        f"Rendering LTX-2.3 2-Stage HD Native AV | "
        f"stage1={ltx_compiled.resolved_params['stage1_width']}x"
        f"{ltx_compiled.resolved_params['stage1_height']} -> "
        f"stage2={ltx_compiled.resolved_params['width']}x"
        f"{ltx_compiled.resolved_params['height']} | "
        f"{ltx_compiled.resolved_params['frame_count']} frames @ "
        f"{ltx_compiled.resolved_params['fps']} fps | tier={tier_used}",
    )

    try:
        prompt_id, output_ref, step_timings, inference_sec = await submit_and_wait(
            adapter=adapter,
            graph=ltx_graph,
            stage_label="ltx23_live",
            expected_kind="video",
            timeout_sec=config.timeout_sec,
        )
    except CudaOomExecutionError:
        _log(
            "ltx23_live",
            "CUDA OOM on tier_pro_24g; flushing VRAM and retrying LTX-2.3 on tier_std_16g "
            "(1280x704 CPU Gemma 3 + tiled VAE)...",
        )
        oom_retried = True
        tier_used = "tier_std_16g"
        vram_flushes.append(await flush_vram_and_record(adapter, label="ltx23_live_oom_retry"))
        ltx_compiled = _compile_ltx23(tier_used)
        ltx_graph = resolve_graph_model_choices(
            "ltx23_live_retry",
            ltx_compiled.graph,
            object_info,
        )
        prompt_id, output_ref, step_timings, inference_sec = await submit_and_wait(
            adapter=adapter,
            graph=ltx_graph,
            stage_label="ltx23_live_retry",
            expected_kind="video",
            timeout_sec=config.timeout_sec,
        )

    raw_mp4 = intermediate_dir / "rigslate_c4_ltx23_live_raw.mp4"
    await adapter.fetch_output(output_ref, raw_mp4)

    remux_start = time.monotonic()
    await remux_mp4_atomic(raw_mp4, dest_mp4)
    remux_sec = round(time.monotonic() - remux_start, 2)

    total_sec = round(time.monotonic() - stage_start, 2)
    verified = await verify_mp4_artifact(
        dest_mp4,
        slug="live_action_ltx23_2stage_hd_av",
        keyframes_dir=keyframes_dir,
        keyframe_prefix="ltx23_live_frame",
        render_sec=total_sec,
        expected_width=1280,
        expected_height=704,
        expected_fps=24.0,
    )
    spectral_health = await measure_audio_spectral_health(dest_mp4)

    rp = ltx_compiled.resolved_params
    detail: dict[str, Any] = {
        **asdict(verified),
        "engine_backend": "ltx_i2v",
        "tier_used": tier_used,
        "oom_retried": oom_retried,
        "preset_id": str(preset["id"]),
        "audio_mode": "ltx_native",
        "visual_style": "live_action_realism",
        "subtle_film_grain": True,
        "two_stage_hd": True,
        "stage1_width": int(rp["stage1_width"]),
        "stage1_height": int(rp["stage1_height"]),
        "stage1_sigmas": str(rp.get("stage1_sigmas") or ""),
        "stage2_sigmas": str(rp.get("stage2_sigmas") or ""),
        "frame_count": int(rp["frame_count"]),
        "seed": SEED_LTX23_LIVE,
        "scene_prompt": PROMPT_LTX23_LIVE,
        "audio_prompt": AUDIO_PROMPT_LTX23_LIVE,
        "compiled_prompt": str(rp.get("compiled_prompt") or ""),
        "negative_prompt": str(rp.get("negative_prompt") or ""),
        "start_frame_path": str(start_frame_png),
        "start_frame_sha256": start_verified.sha256,
        "uploaded_start_frame": uploaded_start,
        "prompt_id": prompt_id,
        "workflow_hash": ltx_compiled.workflow_hash,
        "comfyui_output_filename": output_ref.filename,
        "inference_sec": inference_sec,
        "remux_sec": remux_sec,
        "step_timings": [asdict(st) for st in step_timings],
        "vram_flush_before": asdict(flush_before),
        "audio_spectral_health": spectral_health,
    }
    return detail, verified


async def run_c4_realism_multistyle_e2e(config: RunnerConfig) -> dict[str, Any]:
    """Run Cycle-4 GPU E2E realism, multi-style, and loudness-normalized reel suite."""
    started_at = _utc_now_iso()
    run_start = time.monotonic()

    gpu = await asyncio.to_thread(detect_cuda_gpu)
    _log(
        "gpu",
        f"{gpu.name} (sku={gpu.sku}) | VRAM: {gpu.vram_free_mb}/{gpu.vram_total_mb} MiB free | "
        f"detected_tier={gpu.detected_tier}",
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
    preset_dolly = _resolve_preset(presets, PRESET_DOLLY_PUSH_IN)

    run_start_live = config.only in {"start_live", "all"}
    run_wan22_live = config.only in {"wan22_live", "all"}
    run_ltx23_live = config.only in {"ltx23_live", "all"}
    run_anime = config.only in {"anime", "all"}
    run_reel = config.only in {"reel", "all"}

    _log(
        "schema",
        "Validating startframe_realvisxl, wan22_i2v_fp8, ltx_i2v_fast, and mmaudio_v2a "
        "against live /object_info (nodes, inputs, edges, model combo choices)...",
    )
    object_info_proof = validate_all_compiled_workflows(
        compiler=compiler,
        presets=presets,
        object_info=object_info,
        include_anime_start=run_anime,
    )
    _log(
        "schema",
        f"All {len(object_info_proof['workflows'])} compiled RigSlate workflows passed "
        "strict /object_info schema and model validation.",
    )

    await asyncio.to_thread(config.out_dir.mkdir, parents=True, exist_ok=True)
    intermediate_dir = config.out_dir / "intermediate"
    keyframes_dir = config.out_dir / "keyframes"
    await asyncio.to_thread(intermediate_dir.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(keyframes_dir.mkdir, parents=True, exist_ok=True)

    start_live_png = config.out_dir / START_LIVE_FILENAME
    wan22_live_mp4 = config.out_dir / WAN22_LIVE_FILENAME
    ltx23_live_mp4 = config.out_dir / LTX23_LIVE_FILENAME
    anime_start_png = config.out_dir / ANIME_START_FILENAME
    anime_video_mp4 = config.out_dir / ANIME_VIDEO_FILENAME
    reel_mp4 = config.out_dir / REEL_FILENAME
    report_path = config.out_dir / REPORT_FILENAME

    vram_flushes: list[VramFlushRecord] = []
    stages_this_run: dict[str, Any] = {}
    artifacts_this_run: dict[str, str] = {}

    # Stage 2: start_live -> live_action_start_frame.png (1280x720)
    if run_start_live:
        start_live_detail, _ = await _run_start_frame_stage(
            stage_label="start_live",
            slug="live_action_start_frame",
            prompt=PROMPT_START_LIVE,
            negative_prompt="",
            model_preference="auto",
            visual_style="live_action_realism",
            subtle_film_grain=True,
            seed=SEED_START_LIVE,
            dest_png=start_live_png,
            compiler=compiler,
            adapter=adapter,
            object_info=object_info,
            timeout_sec=config.timeout_sec,
            vram_flushes=vram_flushes,
        )
        stages_this_run["start_live"] = start_live_detail
        artifacts_this_run["live_action_start_frame"] = str(start_live_png)

    # Stage 3: wan22_live -> live_action_wan22_dual_moe_720p.mp4
    if run_wan22_live:
        if not await asyncio.to_thread(start_live_png.is_file):
            raise FileNotFoundError(
                f"Stage 'wan22_live' requires '{start_live_png}'. "
                "Run with --only start_live or --only all first."
            )
        wan22_detail, _ = await _run_wan22_dual_moe_mmaudio_stage(
            stage_label="wan22_live",
            slug="live_action_wan22_dual_moe_720p",
            keyframe_prefix="wan22_live_frame",
            start_frame_png=start_live_png,
            upload_start_name="rigslate_c4_live_action_start.png",
            scene_prompt=PROMPT_WAN22_LIVE,
            audio_prompt=AUDIO_PROMPT_WAN22_LIVE,
            visual_style="live_action_realism",
            subtle_film_grain=True,
            seed=SEED_WAN22_LIVE,
            dest_mp4=wan22_live_mp4,
            preset=preset_dolly,
            compiler=compiler,
            adapter=adapter,
            object_info=object_info,
            config=config,
            intermediate_dir=intermediate_dir,
            keyframes_dir=keyframes_dir,
            vram_flushes=vram_flushes,
        )
        wan22_detail["radial_push_in"] = await measure_radial_push_in(wan22_live_mp4)
        stages_this_run["wan22_live"] = wan22_detail
        artifacts_this_run["live_action_wan22_dual_moe_720p"] = str(wan22_live_mp4)

    # Stage 4: ltx23_live -> live_action_ltx23_2stage_hd_av.mp4
    if run_ltx23_live:
        if not await asyncio.to_thread(start_live_png.is_file):
            raise FileNotFoundError(
                f"Stage 'ltx23_live' requires '{start_live_png}'. "
                "Run with --only start_live or --only all first."
            )
        ltx23_detail, _ = await _run_ltx23_live_stage(
            start_frame_png=start_live_png,
            dest_mp4=ltx23_live_mp4,
            preset=preset_dolly,
            compiler=compiler,
            adapter=adapter,
            object_info=object_info,
            config=config,
            intermediate_dir=intermediate_dir,
            keyframes_dir=keyframes_dir,
            vram_flushes=vram_flushes,
        )
        stages_this_run["ltx23_live"] = ltx23_detail
        artifacts_this_run["live_action_ltx23_2stage_hd_av"] = str(ltx23_live_mp4)

    # Stage 5: anime -> stylized_anime_start_frame.png & stylized_anime_720p_mmaudio.mp4
    if run_anime:
        anime_start_detail, _ = await _run_start_frame_stage(
            stage_label="anime_start",
            slug="stylized_anime_start_frame",
            prompt=PROMPT_ANIME_START,
            negative_prompt="",
            model_preference="flux1_schnell",
            visual_style="anime_2d",
            subtle_film_grain=False,
            seed=SEED_ANIME_START,
            dest_png=anime_start_png,
            compiler=compiler,
            adapter=adapter,
            object_info=object_info,
            timeout_sec=config.timeout_sec,
            vram_flushes=vram_flushes,
            forbid_anime_in_negative=True,
        )
        anime_video_detail, _ = await _run_wan22_dual_moe_mmaudio_stage(
            stage_label="anime_video",
            slug="stylized_anime_720p_mmaudio",
            keyframe_prefix="anime_frame",
            start_frame_png=anime_start_png,
            upload_start_name="rigslate_c4_anime_start.png",
            scene_prompt=PROMPT_ANIME_VIDEO,
            audio_prompt=AUDIO_PROMPT_ANIME,
            visual_style="anime_2d",
            subtle_film_grain=False,
            seed=SEED_ANIME_VIDEO,
            dest_mp4=anime_video_mp4,
            preset=preset_dolly,
            compiler=compiler,
            adapter=adapter,
            object_info=object_info,
            config=config,
            intermediate_dir=intermediate_dir,
            keyframes_dir=keyframes_dir,
            vram_flushes=vram_flushes,
            forbid_anime_in_negative=True,
        )
        stages_this_run["anime"] = {
            "start_frame": anime_start_detail,
            "video": anime_video_detail,
        }
        artifacts_this_run["stylized_anime_start_frame"] = str(anime_start_png)
        artifacts_this_run["stylized_anime_720p_mmaudio"] = str(anime_video_mp4)

    # Stage 6: reel -> c4_loudness_crossfade_reel.mp4 (1280x720 24fps)
    if run_reel:
        for required_clip in (wan22_live_mp4, ltx23_live_mp4):
            if not await asyncio.to_thread(required_clip.is_file):
                raise FileNotFoundError(
                    f"Stage 'reel' requires '{required_clip}'. "
                    "Run wan22_live and ltx23_live (or --only all) first."
                )

        _log(
            "reel",
            f"Stitching '{wan22_live_mp4.name}' + '{ltx23_live_mp4.name}' with EBU R128 "
            f"loudness normalization and {DEFAULT_CROSSFADE_MS}ms audio crossfade...",
        )
        reel_start = time.monotonic()
        reel_meta = await export_rough_cut_reel(
            clips=[
                TimelineClipSpec(source_path=wan22_live_mp4),
                TimelineClipSpec(source_path=ltx23_live_mp4),
            ],
            dest_mp4=reel_mp4,
            target_width=1280,
            target_height=720,
            target_fps=DEFAULT_REEL_FPS,
            include_audio_track=True,
            preserve_clip_audio=True,
            audio_crossfade_ms=DEFAULT_CROSSFADE_MS,
            normalize_loudness=True,
        )
        reel_render_sec = round(time.monotonic() - reel_start, 2)

        if not bool(reel_meta.get("loudness_normalized")):
            got_norm = reel_meta.get("loudness_normalized")
            raise AssertionError(f"[reel] Expected loudness_normalized=True, got {got_norm}")
        if int(reel_meta.get("audible_clip_count") or 0) != 2:
            raise AssertionError(
                f"[reel] Expected 2 audible clips, got {reel_meta.get('audible_clip_count')}"
            )
        if int(reel_meta.get("audio_crossfade_ms") or 0) != DEFAULT_CROSSFADE_MS:
            raise AssertionError(
                f"[reel] Expected audio_crossfade_ms={DEFAULT_CROSSFADE_MS}, "
                f"got {reel_meta.get('audio_crossfade_ms')}"
            )

        reel_verified = await verify_mp4_artifact(
            reel_mp4,
            slug="c4_loudness_crossfade_reel",
            keyframes_dir=keyframes_dir,
            keyframe_prefix="reel_frame",
            render_sec=reel_render_sec,
            expected_width=1280,
            expected_height=720,
            expected_fps=float(DEFAULT_REEL_FPS),
        )
        stages_this_run["reel"] = {
            **asdict(reel_verified),
            "clip_count": int(reel_meta["clip_count"]),
            "audible_clip_count": int(reel_meta["audible_clip_count"]),
            "audio_crossfade_ms": int(reel_meta["audio_crossfade_ms"]),
            "loudness_normalized": bool(reel_meta["loudness_normalized"]),
            "source_clips": [str(wan22_live_mp4), str(ltx23_live_mp4)],
            "export_meta": reel_meta,
        }
        artifacts_this_run["c4_loudness_crossfade_reel"] = str(reel_mp4)

    # Stage 7: Merge previous stage results if --only was used and write JSON report atomically.
    completed_at = _utc_now_iso()
    total_duration_sec = round(time.monotonic() - run_start, 2)

    merged_stages: dict[str, Any] = {}
    merged_artifacts: dict[str, str] = {}
    merged_vram_flushes: list[dict[str, Any]] = []
    if config.only != "all":
        previous = await asyncio.to_thread(_read_existing_report_sync, report_path)
        prev_stages = previous.get("stages")
        if isinstance(prev_stages, dict):
            merged_stages.update(prev_stages)
        prev_artifacts = previous.get("artifacts")
        if isinstance(prev_artifacts, dict):
            for k, v in prev_artifacts.items():
                if isinstance(k, str) and isinstance(v, str):
                    merged_artifacts[k] = v
        prev_flushes = previous.get("vram_flushes")
        if isinstance(prev_flushes, list):
            merged_vram_flushes.extend(item for item in prev_flushes if isinstance(item, dict))

    merged_stages.update(stages_this_run)
    merged_artifacts.update(artifacts_this_run)
    merged_vram_flushes.extend(asdict(record) for record in vram_flushes)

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
            "comfyui_input_dir": (
                str(config.comfyui_input_dir) if config.comfyui_input_dir is not None else None
            ),
            "timeout_sec": config.timeout_sec,
        },
        "gpu": asdict(gpu),
        "comfyui": {
            "url": validated_url,
            **comfyui_cuda,
        },
        "object_info_validation": object_info_proof,
        "executed_stages_this_run": sorted(stages_this_run.keys()),
        "completed_stages": sorted(merged_stages.keys()),
        "artifacts": merged_artifacts,
        "vram_flushes": merged_vram_flushes,
        "stages": merged_stages,
        "report_path": str(report_path),
    }

    await write_sidecar_json(report_path, report)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rigslate-c4-realism-multistyle-e2e",
        description=(
            "Run live CUDA GPU E2E verification for RigSlate Cycle-4 live-action realism "
            "(RealVisXL V5.0, Wan 2.2 Dual-Expert MoE + 24fps MMAudio, LTX-2.3 2-Stage HD "
            "Native AV), anime_2d multi-style synthesis, and loudness-normalized reel export."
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
        help="Persistent cache directory containing model weights (default: %(default)s).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for rendered assets, keyframes, and report JSON "
        "(default: <cache-dir>/demos_c4).",
    )
    parser.add_argument(
        "--only",
        type=str,
        choices=("start_live", "wan22_live", "ltx23_live", "anime", "reel", "all"),
        default="all",
        help="Subset of pipeline stages to execute (default: %(default)s).",
    )
    parser.add_argument(
        "--comfyui-input-dir",
        type=Path,
        default=None,
        help="Optional local ComfyUI input/ directory for direct zero-HTTP file staging.",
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
        else (cache_dir / "demos_c4")
    )
    comfyui_input_dir = (
        args.comfyui_input_dir.expanduser().resolve()
        if args.comfyui_input_dir is not None
        else None
    )
    if float(args.timeout_sec) <= 0.0:
        parser.error("--timeout-sec must be > 0")

    only_raw = str(args.only)
    only: OnlyTarget
    if only_raw == "start_live":
        only = "start_live"
    elif only_raw == "wan22_live":
        only = "wan22_live"
    elif only_raw == "ltx23_live":
        only = "ltx23_live"
    elif only_raw == "anime":
        only = "anime"
    elif only_raw == "reel":
        only = "reel"
    else:
        only = "all"

    return RunnerConfig(
        comfyui_url=str(args.comfyui_url).strip(),
        cache_dir=cache_dir,
        out_dir=out_dir,
        only=only,
        comfyui_input_dir=comfyui_input_dir,
        timeout_sec=float(args.timeout_sec),
    )


def _print_summary(report: dict[str, Any]) -> None:
    gpu = report["gpu"]
    stages: dict[str, Any] = report["stages"]

    print("\n=== RigSlate C4 Realism & Multi-Style GPU E2E Summary ===")
    print(f"Status          : {str(report['status']).upper()} ({report['total_duration_sec']}s)")
    print(
        f"GPU             : {gpu['name']} (sku={gpu['sku']}, "
        f"{gpu['vram_total_mb']} MiB, tier={gpu['detected_tier']})"
    )
    print(f"Stages Executed : {', '.join(report['executed_stages_this_run'])}")
    print(f"VRAM Flushes    : {len(report['vram_flushes'])} recorded via POST /free")

    if "start_live" in stages:
        s = stages["start_live"]
        print(
            f"  start_live     : {s['width']}x{s['height']} PNG | luma={s['mean_luma']} | "
            f"{s['render_sec']}s | sha256={s['sha256'][:12]}..."
        )
    if "wan22_live" in stages:
        w = stages["wan22_live"]
        push = w.get("radial_push_in", {})
        print(
            f"  wan22_live     : {w['width']}x{w['height']} {w['duration_ms']}ms "
            f"{w['video_codec']}/{w['audio_codec']} | vol={w['mean_volume_db']} dB | "
            f"sync={w['av_sync_delta_ms']}ms | push_scale={push.get('best_scale_factor')} "
            f"(confirmed={push.get('push_in_confirmed')}) | {w['render_sec']}s"
        )
    if "ltx23_live" in stages:
        lx = stages["ltx23_live"]
        spec = lx.get("audio_spectral_health", {})
        print(
            f"  ltx23_live     : {lx['width']}x{lx['height']} {lx['duration_ms']}ms "
            f"{lx['fps']}fps {lx['video_codec']}/{lx['audio_codec']} | "
            f"vol={lx['mean_volume_db']} dB | sync={lx['av_sync_delta_ms']}ms | "
            f"hf_4k={spec.get('hf_energy_ratio_above_4khz')} | {lx['render_sec']}s"
        )
    if "anime" in stages:
        an_v = stages["anime"]["video"]
        print(
            f"  anime          : {an_v['width']}x{an_v['height']} {an_v['duration_ms']}ms "
            f"{an_v['video_codec']}/{an_v['audio_codec']} | vol={an_v['mean_volume_db']} dB | "
            f"sync={an_v['av_sync_delta_ms']}ms | neg_no_anime={an_v['negative_excludes_anime']}"
        )
    if "reel" in stages:
        rl = stages["reel"]
        print(
            f"  reel           : {rl['width']}x{rl['height']} {rl['duration_ms']}ms "
            f"{rl['fps']}fps | vol={rl['mean_volume_db']} dB | sync={rl['av_sync_delta_ms']}ms | "
            f"loudnorm={rl['loudness_normalized']} | {rl['render_sec']}s"
        )
    print(f"Report JSON     : {report['report_path']}")


def main(argv: list[str] | None = None) -> int:
    config = _parse_config(argv)
    try:
        report = asyncio.run(run_c4_realism_multistyle_e2e(config))
    except CudaRuntimeRequiredError as exc:
        print(f"ERROR (no CUDA GPU): {exc}", file=sys.stderr)
        return EXIT_NO_CUDA_GPU
    except ObjectInfoValidationError as exc:
        print(f"ERROR (ComfyUI /object_info mismatch): {exc}", file=sys.stderr)
        return EXIT_FAILED
    except (
        RigSlateError,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        AssertionError,
    ) as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return EXIT_FAILED

    _print_summary(report)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
