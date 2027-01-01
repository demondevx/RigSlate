"""Reproducible CUDA GPU end-to-end 30s+ 1080p film and crash-resume runner for RigSlate v0.2.0.

Usage:
    python -m tests.gpu_smoke.v02_film_upscale_e2e_runner \\
        --comfyui-url http://127.0.0.1:8188 \\
        --cache-root /content/drive/MyDrive/RigSlateCache \\
        --out-dir /content/drive/MyDrive/RigSlateCache/demos_v02_e2e \\
        [--resume-existing]

Executes the RigSlate v0.2.0 Prompt-to-Film backend end-to-end against a live
loopback ComfyUI runtime on an attached NVIDIA CUDA GPU (Colab Pro+ G4, A100,
L4, or local workstation):
  1. Verifies NVIDIA CUDA GPU availability via nvidia-smi (exits with code 2 if
     absent), verifies ComfyUI /system_stats CUDA execution, and validates live
     /object_info schemas and model combo entries for native SeedVR2 nodes,
     Wan 2.2 Dual-Expert MoE, RealVisXL V5.0, MMAudio, and LTX-2.3 Camera
     Controls LoRA.
  2. Initializes a persistent RigSlate SQLite database (Alembic revision
     0003_cycle5_film_jobs_and_long_video), Repository, WorkflowCompiler,
     ComfyUIAdapter, EventHub, and RenderQueueWorker under
     <out-dir>/rigslate_home so progress survives runtime disconnects.
  3. Plans a 6-shot 30-second live-action realism 1080p film from one prompt
     using plan_film_storyboard (Wan 2.2 Dual-Expert fast_draft 8 steps,
     RealVisXL V5.0 26 steps, MMAudio 25 steps, SeedVR2 3B 1 step, 150 ms
     audio crossfade, EBU R128 loudness normalization).
  4. Executes Shots 1-3, stops the first worker cleanly to simulate an abrupt
     mid-film process crash, starts a fresh RenderQueueWorker against the same
     SQLite database, asserts crash-recovery reconciliation and zero duplicate
     re-renders for Shots 1-3, and completes Shots 4-6 plus Final Film export.
  5. Copies the exported MP4 to <out-dir>/rigslate_v02_30s_1080p_film.mp4, runs
     strict ffprobe, volumedetect, A/V sync, non-black, and frame-motion checks,
     and writes structured verification telemetry to <out-dir>/v02_e2e_report.json.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import importlib
import json
import os
import platform
import re
import shutil
import sqlite3
import sys
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import httpx
from fastapi import WebSocket
from PIL import Image, ImageChops, ImageStat

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_SRC_DIR = REPO_ROOT / "apps" / "server"
if SERVER_SRC_DIR.is_dir() and str(SERVER_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_SRC_DIR))

from rigslate_server.api.presets import load_presets_registry  # noqa: E402
from rigslate_server.compiler.workflow_compiler import (  # noqa: E402
    DEFAULT_AUDIO_CFG,
    DEFAULT_AUDIO_NEGATIVE_PROMPT,
    DEFAULT_AUDIO_STEPS,
    LTX_CAMERA_LORA_FILENAME,
    MMAUDIO_SYNC_FPS,
    REALVISXL_STEPS,
    CompiledWorkflow,
    WorkflowCompiler,
)
from rigslate_server.config import AppConfig  # noqa: E402
from rigslate_server.db.database import Database  # noqa: E402
from rigslate_server.db.repositories import Repository  # noqa: E402
from rigslate_server.director.planner import plan_film_storyboard  # noqa: E402
from rigslate_server.engines.base import EngineEvent  # noqa: E402
from rigslate_server.engines.comfyui_adapter import ComfyUIAdapter  # noqa: E402
from rigslate_server.errors import RigSlateError  # noqa: E402
from rigslate_server.hardware.profiler import (  # noqa: E402
    classify_tier,
    probe_gpu_nvidia_smi,
)
from rigslate_server.media.ffmpeg import (  # noqa: E402
    AUDIO_AUDIBLE_THRESHOLD_DB,
    compute_sha256,
    detect_audio_volume,
    ensure_project_dirs,
    find_ffmpeg,
    probe_av_sync,
    probe_media,
    verify_video_non_black,
    write_sidecar_json,
)
from rigslate_server.queue.worker import RenderQueueWorker  # noqa: E402
from rigslate_server.schemas import FilmPlanRequest, HardwareTierId  # noqa: E402
from rigslate_server.security import assert_within_root, validate_engine_url  # noqa: E402
from rigslate_server.ws_hub import EventHub  # noqa: E402

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NO_CUDA_GPU = 2

EXPECTED_ALEMBIC_REVISION = "0003_cycle5_film_jobs_and_long_video"
DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
DEFAULT_CACHE_ROOT = Path("/content/drive/MyDrive/RigSlateCache")
DEFAULT_TIMEOUT_SEC = 5400.0
CRASH_CHECKPOINT_SHOT_COUNT = 3
TARGET_FILM_DURATION_SEC = 30
EXPECTED_SHOT_COUNT = 6
DEFAULT_AUDIO_CROSSFADE_MS: Literal[150] = 150
DEFAULT_WAN_FPS = 16
EXPECTED_WIDTH = 1920
EXPECTED_HEIGHT = 1080
MIN_FILM_DURATION_SEC = 28.0
MIN_AUDIBLE_MEAN_DB = AUDIO_AUDIBLE_THRESHOLD_DB
MAX_AV_SYNC_DELTA_MS = 40.0
MIN_MEAN_FRAME_DIFF = 1.0

FINAL_FILM_FILENAME = "rigslate_v02_30s_1080p_film.mp4"
REPORT_FILENAME = "v02_e2e_report.json"

DEFAULT_FILM_PROMPT = (
    "Natural 35mm live-action cinema film following a solo traveler in a weathered "
    "olive linen jacket walking along a sunlit Mediterranean coastal stone path "
    "above turquoise ocean waves, dramatic cliffs, warm afternoon sunlight, "
    "gentle ocean wind"
)
DEFAULT_FILM_TITLE = "Mediterranean Coastal Journey"

SEEDVR2_NATIVE_NODES: tuple[str, ...] = (
    "SeedVR2Preprocess",
    "SeedVR2TemporalChunk",
    "SeedVR2Conditioning",
    "SeedVR2TemporalMerge",
    "SeedVR2PostProcessing",
    "VAEEncodeTiled",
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
    }
)
_TERMINAL_FILM_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})
_L4_TOKEN_RE = re.compile(r"\bL4\b", re.IGNORECASE)
_G4_TOKEN_RE = re.compile(r"\b(?:G4|RTX\s+PRO\s+6000|B200)\b", re.IGNORECASE)


class CudaRuntimeRequiredError(RuntimeError):
    """Raised when no NVIDIA CUDA GPU is attached or ComfyUI is not running on CUDA."""


class ObjectInfoValidationError(RuntimeError):
    """Raised when required nodes or model weights fail live /object_info validation."""


@dataclass(frozen=True, slots=True)
class GpuTelemetry:
    """NVIDIA CUDA GPU telemetry and detected RigSlate hardware tier."""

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
class StageExecutionRecord:
    """Wall-clock timing record captured for one ComfyUI prompt submission."""

    worker_label: str
    stage_kind: str
    prompt_id: str
    client_id: str
    template_name: str
    duration_sec: float
    steps_reported: int
    total_steps: int


@dataclass(frozen=True, slots=True)
class RunnerConfig:
    """Resolved CLI parameters for the RigSlate v0.2.0 30s+ 1080p film E2E run."""

    comfyui_url: str
    cache_root: Path
    out_dir: Path
    resume_existing: bool
    comfyui_input_dir: Path | None
    tier_override: HardwareTierId | None
    prompt: str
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


def _resolve_path_sync(raw_path: str) -> Path:
    return Path(raw_path).resolve()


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


def _parse_json_str_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item) for item in raw if item is not None]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [str(item) for item in parsed if item is not None]
    return []


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _parse_json_dict_list(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, dict)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [dict(item) for item in parsed if isinstance(item, dict)]
    return []


def _query_alembic_revision_sync(db_path: Path) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT version_num FROM alembic_version;").fetchone()
    return str(row[0]) if row is not None else "unknown"


def _resolve_models_dir_sync(cache_root: Path, rigslate_home: Path) -> Path:
    models_subdir = cache_root / "models"
    if models_subdir.is_dir():
        return models_subdir
    if (cache_root / "loras").is_dir() or (cache_root / "diffusion_models").is_dir():
        return cache_root
    return rigslate_home / "models"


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
            "attach an NVIDIA CUDA GPU runtime (G4, A100, L4, H100, or RTX) and rerun."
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
        detected_tier=detected_tier,
        platform=host_platform,
    )


async def verify_comfyui_cuda_runtime(base_url: str) -> dict[str, Any]:
    """Query ComfyUI /system_stats and verify an active CUDA compute device."""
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


def validate_graph_against_object_info(
    workflow_name: str,
    graph: dict[str, Any],
    object_info: dict[str, Any],
    *,
    check_model_combos: bool = True,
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

            if (
                check_model_combos
                and provided_key in _MODEL_COMBO_INPUT_KEYS
                and isinstance(provided_val, str)
            ):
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


def validate_v02_object_info(
    *,
    compiler: WorkflowCompiler,
    presets: dict[str, dict[str, Any]],
    object_info: dict[str, Any],
    active_tier: HardwareTierId,
    planned_preset_ids: list[str],
    prompt: str,
) -> dict[str, Any]:
    """Validate SeedVR2, Wan 2.2 Dual-Expert, RealVisXL V5.0, MMAudio, and LTX-2.3 camera LoRA."""
    all_errors: list[str] = []

    missing_seedvr2_nodes = [node for node in SEEDVR2_NATIVE_NODES if node not in object_info]
    if missing_seedvr2_nodes:
        all_errors.append(
            "Missing native SeedVR2 core nodes in live ComfyUI /object_info: "
            + ", ".join(missing_seedvr2_nodes)
        )

    realvis_compiled = compiler.compile_start_frame(
        prompt=prompt,
        negative_prompt="",
        aspect_ratio="16:9",
        tier=active_tier,
        seed=20260701,
        model_preference="auto",
        visual_style="live_action_realism",
        subtle_film_grain=True,
    )
    if realvis_compiled.template_name != "startframe_realvisxl.json":
        all_errors.append(
            "Expected startframe_realvisxl.json for auto + live_action_realism, "
            f"got '{realvis_compiled.template_name}'."
        )
    if int(realvis_compiled.resolved_params.get("steps") or 0) != REALVISXL_STEPS:
        all_errors.append(
            f"Expected RealVisXL V5.0 steps={REALVISXL_STEPS}, "
            f"got {realvis_compiled.resolved_params.get('steps')}."
        )

    dolly_preset = presets.get("dolly_push_in")
    if dolly_preset is None:
        raise ObjectInfoValidationError("Preset 'dolly_push_in' is missing from registry.")

    wan22_compiled = compiler.compile_i2v(
        shot={
            "id": "preflight_wan22",
            "preset_id": "dolly_push_in",
            "prompt": prompt,
            "negative_prompt": "",
            "params": {
                "engine_backend": "wan22_i2v",
                "aspect_ratio": "16:9",
                "duration_sec": 5,
                "fps": DEFAULT_WAN_FPS,
                "quality_mode": "fast_draft",
                "visual_style": "live_action_realism",
                "subtle_film_grain": True,
                "audio_mode": "mmaudio",
                "enable_audio": True,
                "output_resolution": "1080p",
                "upscale_engine": "seedvr2_3b",
            },
        },
        preset=dolly_preset,
        tier=active_tier,
        seed=20260702,
        start_frame_name="preflight_start.png",
    )
    if active_tier != "tier_low_8g":
        if not bool(wan22_compiled.resolved_params.get("dual_expert_moe")):
            all_errors.append(
                f"Expected Wan 2.2 Dual-Expert MoE graph on {active_tier}, "
                "got single-backbone graph."
            )
        if int(wan22_compiled.resolved_params.get("steps") or 0) != 8:
            all_errors.append(
                "Expected fast_draft Lightning Wan 2.2 Dual-Expert steps=8, "
                f"got {wan22_compiled.resolved_params.get('steps')}."
            )

    mmaudio_compiled = compiler.compile_mmaudio_v2a(
        video_filename="preflight_sync24.mp4",
        duration_sec=5.0,
        prompt="warm coastal sea breeze, turquoise ocean waves against rocky cliffs",
        negative_prompt=DEFAULT_AUDIO_NEGATIVE_PROMPT,
        seed=20260703,
        steps=DEFAULT_AUDIO_STEPS,
        cfg=DEFAULT_AUDIO_CFG,
        tier=active_tier,
        input_fps=MMAUDIO_SYNC_FPS,
    )
    if int(mmaudio_compiled.resolved_params.get("steps") or 0) != DEFAULT_AUDIO_STEPS:
        all_errors.append(
            f"Expected MMAudio steps={DEFAULT_AUDIO_STEPS}, "
            f"got {mmaudio_compiled.resolved_params.get('steps')}."
        )

    seedvr2_compiled = compiler.compile_seedvr2_upscale(
        video_filename="preflight_upscale.mp4",
        output_resolution="1080p",
        tier_id=active_tier,
        aspect_ratio="16:9",
        fps=24,
        seed=20260704,
        upscale_engine="seedvr2_3b",
    )
    if int(seedvr2_compiled.graph["9"]["inputs"].get("steps") or 0) != 1:
        all_errors.append(
            "Expected SeedVR2 3B single-step sampler (steps=1), "
            f"got {seedvr2_compiled.graph['9']['inputs'].get('steps')}."
        )

    ltx23_compiled = compiler.compile_i2v(
        shot={
            "id": "preflight_ltx23",
            "preset_id": "dolly_push_in",
            "prompt": prompt,
            "negative_prompt": "",
            "params": {
                "engine_backend": "ltx_i2v",
                "aspect_ratio": "16:9",
                "duration_sec": 3,
                "fps": 24,
                "quality_mode": "standard",
                "visual_style": "live_action_realism",
                "subtle_film_grain": True,
                "audio_mode": "ltx_native",
                "enable_audio": True,
                "use_ltx_camera_lora": True,
            },
        },
        preset=dolly_preset,
        tier=active_tier,
        seed=20260705,
        start_frame_name="preflight_start.png",
        use_ltx_camera_lora=True,
    )
    if not bool(ltx23_compiled.resolved_params.get("ltx_camera_lora_applied")):
        all_errors.append("Expected LTX-2.3 compiler to wire LTX-2.3 Camera Controls LoRA node 35.")

    required_workflows: list[tuple[str, CompiledWorkflow]] = [
        ("startframe_realvisxl", realvis_compiled),
        ("wan22_dual_expert_moe", wan22_compiled),
        ("mmaudio_v2a", mmaudio_compiled),
        ("upscale_seedvr2_3b_1080p", seedvr2_compiled),
    ]

    workflow_proofs: dict[str, Any] = {}
    for name, compiled in required_workflows:
        summary, errors = validate_graph_against_object_info(
            name,
            compiled.graph,
            object_info,
            check_model_combos=True,
        )
        summary["template_name"] = compiled.template_name
        summary["workflow_hash"] = compiled.workflow_hash
        workflow_proofs[name] = summary
        all_errors.extend(errors)

    ltx_node_summary, ltx_node_errors = validate_graph_against_object_info(
        "ltx23_camera_controls_graph",
        ltx23_compiled.graph,
        object_info,
        check_model_combos=False,
    )
    ltx_node_summary["template_name"] = ltx23_compiled.template_name
    ltx_node_summary["workflow_hash"] = ltx23_compiled.workflow_hash
    workflow_proofs["ltx23_camera_controls_graph"] = ltx_node_summary
    all_errors.extend(ltx_node_errors)

    lora_options = _extract_combo_options(object_info, "LoraLoaderModelOnly", "lora_name")
    ltx_camera_lora_match = (
        _match_combo_choice(LTX_CAMERA_LORA_FILENAME, lora_options)
        if lora_options is not None
        else None
    )
    if ltx_camera_lora_match is None:
        sample = ", ".join((lora_options or [])[:8]) if lora_options else "<none>"
        all_errors.append(
            f"[ltx23_camera_controls_lora] '{LTX_CAMERA_LORA_FILENAME}' not found in "
            f"LoraLoaderModelOnly.lora_name combo options ({len(lora_options or [])} available: "
            f"{sample})."
        )

    planned_camera_loras: dict[str, str] = {}
    for preset_id in sorted(set(planned_preset_ids)):
        preset_obj = presets.get(preset_id)
        if preset_obj is None:
            all_errors.append(f"[storyboard_presets] Planned preset '{preset_id}' not in registry.")
            continue
        lora_spec = preset_obj.get("lora")
        lora_filename = (
            str(lora_spec.get("filename") or "").strip() if isinstance(lora_spec, dict) else ""
        )
        if not lora_filename:
            continue
        matched_lora = (
            _match_combo_choice(lora_filename, lora_options) if lora_options is not None else None
        )
        if matched_lora is None:
            all_errors.append(
                f"[storyboard_presets] Planned preset '{preset_id}' requires camera LoRA "
                f"'{lora_filename}', which is missing from LoraLoaderModelOnly.lora_name."
            )
        else:
            planned_camera_loras[preset_id] = matched_lora

    if all_errors:
        raise ObjectInfoValidationError(
            "Live ComfyUI /object_info preflight validation failed:\n  - "
            + "\n  - ".join(all_errors)
        )

    return {
        "passed": True,
        "object_info_node_count": len(object_info),
        "seedvr2_native_nodes_present": list(SEEDVR2_NATIVE_NODES),
        "ltx23_camera_controls_lora": ltx_camera_lora_match,
        "planned_camera_loras": planned_camera_loras,
        "workflows": workflow_proofs,
    }


def _classify_graph_stage(graph: dict[str, Any]) -> tuple[str, str]:
    raw_meta = graph.get("_meta")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    template_name = str(meta.get("template_name") or "")
    if meta.get("job_kind") == "start_frame":
        return ("start_frame", template_name or "startframe_realvisxl.json")
    kind = str(meta.get("kind") or "")
    if kind == "mmaudio_v2a":
        return ("mmaudio", template_name or "mmaudio_v2a.json")
    if kind == "seedvr2_upscale":
        return ("seedvr2", template_name or "upscale_seedvr2.json")
    return ("video", template_name or "wan22_i2v_fp8.json")


class _TelemetryComfyUIAdapter(ComfyUIAdapter):
    """ComfyUIAdapter subclass recording live step logs, stage timings, and VRAM flushes."""

    def __init__(
        self,
        *,
        base_url: str,
        worker_label: str,
        object_info: dict[str, Any],
        staging_dir: Path,
        comfyui_input_dir: Path | None,
        vram_flushes: list[VramFlushRecord],
        stage_records: list[StageExecutionRecord],
        timeout_sec: float = 60.0,
        ws_inactivity_timeout_sec: float = 900.0,
    ) -> None:
        super().__init__(
            base_url=base_url,
            allow_lan=False,
            timeout_sec=timeout_sec,
            ws_inactivity_timeout_sec=ws_inactivity_timeout_sec,
        )
        self._worker_label = worker_label
        self._cached_object_info = object_info
        self._staging_dir = staging_dir
        self._comfyui_input_dir = comfyui_input_dir
        self._vram_flushes = vram_flushes
        self._stage_records = stage_records
        self._pending_prompts: dict[str, tuple[str, str, str, float]] = {}

    async def upload_image(self, path: Path) -> str:
        source = Path(path)
        raw_name = source.name
        # ComfyUI file pickers on Linux can hide leading-dot filenames; strip leading dots safely.
        clean_name = f"rigslate_{raw_name.lstrip('.')}" if raw_name.startswith(".") else raw_name

        if self._comfyui_input_dir is not None and await asyncio.to_thread(
            self._comfyui_input_dir.is_dir
        ):
            dest = self._comfyui_input_dir / clean_name
            await asyncio.to_thread(_copy_file_atomic_sync, source, dest)
            return clean_name

        if clean_name == raw_name:
            return await super().upload_image(source)

        staged_path = self._staging_dir / f"{uuid.uuid4().hex[:6]}_{clean_name}"
        await asyncio.to_thread(_copy_file_atomic_sync, source, staged_path)
        try:
            return await super().upload_image(staged_path)
        finally:
            await asyncio.to_thread(_unlink_quietly_sync, staged_path)

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        stage_kind, template_name = _classify_graph_stage(graph)
        resolved_graph = resolve_graph_model_choices_in_place(graph, self._cached_object_info)
        started = time.monotonic()
        prompt_id = await super().submit(resolved_graph, client_id=client_id)
        self._pending_prompts[prompt_id] = (stage_kind, template_name, client_id, started)
        _log(
            self._worker_label,
            f"Submitted {stage_kind} ({template_name}) | prompt_id={prompt_id} "
            f"client_id={client_id}",
        )
        return prompt_id

    async def stream_events(self, prompt_id: str) -> AsyncIterator[EngineEvent]:
        stage_kind, template_name, client_id, started = self._pending_prompts.pop(
            prompt_id,
            ("unknown", "", "", time.monotonic()),
        )
        last_step = -1
        max_total_steps = 0
        async for event in super().stream_events(prompt_id):
            elapsed = round(time.monotonic() - started, 1)
            if event.kind == "progress":
                max_total_steps = max(max_total_steps, event.total_steps)
                if event.step != last_step:
                    last_step = event.step
                    if (
                        event.total_steps <= 10
                        or event.step in {1, event.total_steps}
                        or event.step % 5 == 0
                    ):
                        _log(
                            self._worker_label,
                            f"  {stage_kind}: step {event.step}/{event.total_steps} "
                            f"({elapsed:.1f}s)",
                        )
            elif event.kind == "completed":
                duration_sec = round(time.monotonic() - started, 2)
                self._stage_records.append(
                    StageExecutionRecord(
                        worker_label=self._worker_label,
                        stage_kind=stage_kind,
                        prompt_id=prompt_id,
                        client_id=client_id,
                        template_name=template_name,
                        duration_sec=duration_sec,
                        steps_reported=max(0, last_step),
                        total_steps=max_total_steps,
                    )
                )
                _log(
                    self._worker_label,
                    f"  {stage_kind}: completed in {duration_sec:.2f}s",
                )
            elif event.kind == "error":
                _log(
                    self._worker_label,
                    f"  {stage_kind}: ERROR ({event.error_code}): {event.error_message}",
                )
            yield event

    async def free_memory(self, unload_models: bool = True) -> None:
        before_info = await asyncio.to_thread(probe_gpu_nvidia_smi)
        t0 = time.monotonic()
        await super().free_memory(unload_models=unload_models)
        flush_sec = round(time.monotonic() - t0, 2)
        after_info = await asyncio.to_thread(probe_gpu_nvidia_smi)

        if before_info is not None and after_info is not None:
            _, total_mb, free_before_mb = before_info
            _, after_total_mb, free_after_mb = after_info
            eff_total = after_total_mb if after_total_mb > 0 else total_mb
            record = VramFlushRecord(
                label=f"{self._worker_label}_free_{len(self._vram_flushes) + 1}",
                vram_total_mb=eff_total,
                vram_free_before_mb=free_before_mb,
                vram_used_before_mb=max(0, eff_total - free_before_mb),
                vram_free_after_mb=free_after_mb,
                vram_used_after_mb=max(0, eff_total - free_after_mb),
                vram_reclaimed_mb=free_after_mb - free_before_mb,
                flush_duration_sec=flush_sec,
            )
            self._vram_flushes.append(record)
            _log(
                "vram",
                f"{record.label}: free {free_before_mb} MiB -> {free_after_mb} MiB "
                f"(delta {record.vram_reclaimed_mb:+d} MiB, {flush_sec:.2f}s)",
            )


class _LiveEventListener:
    """In-process EventHub WebSocket listener printing live film progress and crash trigger."""

    def __init__(self, *, film_id: str, crash_after_shots: int) -> None:
        self.film_id = film_id
        self.crash_after_shots = crash_after_shots
        self.accepted = False
        self.events: list[dict[str, Any]] = []
        self.shot_checkpoint_event = asyncio.Event()
        self.terminal_event = asyncio.Event()

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, envelope: dict[str, Any]) -> None:
        self.events.append(dict(envelope))
        event_type = str(envelope.get("type") or "")
        payload = envelope.get("payload")
        if not isinstance(payload, dict):
            return

        if event_type == "film.progress" and payload.get("film_id") == self.film_id:
            stage = str(payload.get("stage") or "")
            idx = int(payload.get("current_shot_index") or 0)
            done_cnt = int(payload.get("completed_shots_count") or 0)
            total_cnt = int(payload.get("total_shots_count") or 0)
            title = str(payload.get("shot_title") or "")
            extra = f" ({title})" if title else ""
            _log(
                "film",
                f"stage={stage} | shot_index={idx} | completed={done_cnt}/{total_cnt}{extra}",
            )
            if stage == "shot_completed" and done_cnt >= self.crash_after_shots:
                self.shot_checkpoint_event.set()
        elif event_type == "film.state_changed" and payload.get("film_id") == self.film_id:
            status = str(payload.get("status") or "")
            done_cnt = int(payload.get("completed_shots_count") or 0)
            total_cnt = int(payload.get("total_shots_count") or 0)
            err = payload.get("error_message")
            err_suffix = f" | error={err}" if err else ""
            _log("film", f"state -> {status} ({done_cnt}/{total_cnt}){err_suffix}")
            if status in _TERMINAL_FILM_STATUSES:
                self.terminal_event.set()
        elif event_type == "film.recovered":
            ids = payload.get("film_job_ids")
            _log("recovery", f"EventHub film.recovered broadcast: {ids}")
        elif event_type == "job.state_changed":
            take_id = str(payload.get("take_id") or "")
            status = str(payload.get("status") or "")
            if status in {"completed", "failed", "cancelled"}:
                vol = payload.get("audio_mean_volume_db")
                vol_suffix = f" | audio_mean_db={vol}" if vol is not None else ""
                _log("take", f"{take_id} -> {status}{vol_suffix}")


async def _wait_for_comfyui_queue_idle(base_url: str, *, timeout_sec: float = 45.0) -> None:
    """Wait until ComfyUI reports zero running prompts after an interrupt."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            async with httpx.AsyncClient(base_url=base_url, timeout=10.0, trust_env=False) as cli:
                resp = await cli.get("/queue")
                resp.raise_for_status()
                payload: Any = resp.json()
            if isinstance(payload, dict):
                running = payload.get("queue_running")
                if isinstance(running, list) and len(running) == 0:
                    return
        except (httpx.HTTPError, ValueError, OSError):
            return
        await asyncio.sleep(0.5)


async def _poll_film_until_condition(
    *,
    repo: Repository,
    film_id: str,
    target_completed_shots: int | None,
    wake_event: asyncio.Event | None,
    timeout_sec: float,
    run_start_monotonic: float,
) -> dict[str, Any]:
    """Poll film_job in SQLite until target_completed_shots is reached or job terminates."""
    deadline = time.monotonic() + timeout_sec
    last_reported_completed = -1
    last_status = ""

    while time.monotonic() < deadline:
        job = await repo.get_film_job(film_id)
        status = str(job.get("status") or "")
        completed = int(job.get("completed_shots_count") or 0)
        total = int(job.get("total_shots_count") or 0)

        if completed != last_reported_completed or status != last_status:
            elapsed = round(time.monotonic() - run_start_monotonic, 1)
            _log(
                "progress",
                f"film={film_id} | status={status} | shots={completed}/{total} | "
                f"elapsed={elapsed:.1f}s",
            )
            last_reported_completed = completed
            last_status = status

        if status in _TERMINAL_FILM_STATUSES:
            return job
        if target_completed_shots is not None and completed >= target_completed_shots:
            return job

        if wake_event is not None:
            try:
                async with asyncio.timeout(0.5):
                    await wake_event.wait()
            except TimeoutError:
                pass
            else:
                wake_event.clear()
        else:
            await asyncio.sleep(0.5)

    final_snapshot = await repo.get_film_job(film_id)
    raise TimeoutError(
        f"Film job '{film_id}' timed out after {timeout_sec:.0f}s "
        f"(status={final_snapshot.get('status')}, "
        f"completed={final_snapshot.get('completed_shots_count')}/"
        f"{final_snapshot.get('total_shots_count')})."
    )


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
    seek_attempts = [max(0.0, timestamp_sec), max(0.0, timestamp_sec - 0.35), 0.0]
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


def _compute_frame_motion_metrics_sync(
    frame_paths: list[Path],
) -> tuple[float, dict[str, float], str]:
    """Compute mean absolute frame-to-frame pixel difference via OpenCV or Pillow."""
    if len(frame_paths) < 2:
        raise ValueError("At least two keyframes are required for motion verification.")

    try:
        cv2 = importlib.import_module("cv2")
        np = importlib.import_module("numpy")
    except ImportError:
        cv2 = None
        np = None

    if cv2 is not None and np is not None:
        arrays: list[Any] = []
        for path in frame_paths:
            arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if arr is None:
                raise RuntimeError(f"OpenCV failed to decode keyframe '{path}'.")
            arrays.append(arr)

        pair_diffs: dict[str, float] = {}
        for idx in range(len(arrays) - 1):
            a = arrays[idx]
            b = arrays[idx + 1]
            if a.shape != b.shape:
                b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
            diff_val = float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))
            pair_diffs[f"{frame_paths[idx].stem}_to_{frame_paths[idx + 1].stem}"] = round(
                diff_val, 3
            )
        mean_diff = round(sum(pair_diffs.values()) / float(len(pair_diffs)), 3)
        return (mean_diff, pair_diffs, "opencv")

    images: list[Image.Image] = []
    try:
        for path in frame_paths:
            with Image.open(path) as opened:
                opened.load()
                images.append(opened.convert("RGB"))

        pair_diffs = {}
        for idx in range(len(images) - 1):
            img_a = images[idx]
            img_b = images[idx + 1]
            if img_a.size != img_b.size:
                img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)
            diff_img = ImageChops.difference(img_a, img_b)
            stat = ImageStat.Stat(diff_img)
            diff_val = sum(float(ch) for ch in stat.mean) / float(len(stat.mean))
            pair_diffs[f"{frame_paths[idx].stem}_to_{frame_paths[idx + 1].stem}"] = round(
                diff_val, 3
            )
        mean_diff = round(sum(pair_diffs.values()) / float(len(pair_diffs)), 3)
        return (mean_diff, pair_diffs, "pillow")
    finally:
        for img in images:
            img.close()


async def verify_final_film_mp4(
    mp4_path: Path,
    *,
    keyframes_dir: Path,
) -> dict[str, Any]:
    """Run strict 1080p, 28s+, audible audio, A/V sync, non-black, and motion checks."""
    probe, av_sync, audio_info, luma_info = await asyncio.gather(
        probe_media(mp4_path),
        probe_av_sync(mp4_path),
        detect_audio_volume(mp4_path),
        verify_video_non_black(mp4_path),
    )

    raw_width = probe.get("width")
    raw_height = probe.get("height")
    raw_duration_ms = probe.get("duration_ms")
    raw_fps = probe.get("fps")
    video_codec = str(probe.get("codec_name") or "").strip().lower()

    if video_codec != "h264":
        raise AssertionError(f"Expected final film video codec 'h264', got '{video_codec}'.")
    if raw_width != EXPECTED_WIDTH or raw_height != EXPECTED_HEIGHT:
        raise AssertionError(
            f"Expected final film dimensions {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}, "
            f"got {raw_width}x{raw_height}."
        )

    raw_vid_sec = av_sync.get("video_duration_sec")
    if (
        isinstance(raw_vid_sec, (int, float))
        and not isinstance(raw_vid_sec, bool)
        and float(raw_vid_sec) > 0.0
    ):
        video_duration_sec = round(float(raw_vid_sec), 4)
    elif isinstance(raw_duration_ms, int) and not isinstance(raw_duration_ms, bool):
        video_duration_sec = round(raw_duration_ms / 1000.0, 4)
    else:
        raise AssertionError(
            f"Unable to determine final film video duration (probe={probe}, av_sync={av_sync})."
        )

    if video_duration_sec < MIN_FILM_DURATION_SEC:
        raise AssertionError(
            f"Expected final film video_duration_sec >= {MIN_FILM_DURATION_SEC:.1f}s, "
            f"got {video_duration_sec:.3f}s."
        )

    has_audio = bool(audio_info.get("has_audio"))
    audio_codec = str(audio_info.get("codec_name") or "").strip().lower()
    raw_sample_rate = audio_info.get("sample_rate")
    raw_channels = audio_info.get("channels")
    raw_mean_db = audio_info.get("mean_volume_db")
    raw_max_db = audio_info.get("max_volume_db")

    if not has_audio:
        raise AssertionError(f"Final film '{mp4_path.name}' is missing an audio stream.")
    if audio_codec != "aac":
        raise AssertionError(f"Expected AAC audio codec in final film, got '{audio_codec}'.")
    if (
        not isinstance(raw_mean_db, (int, float))
        or isinstance(raw_mean_db, bool)
        or float(raw_mean_db) <= MIN_AUDIBLE_MEAN_DB
    ):
        raise AssertionError(
            f"Final film audio is silent or below audible threshold: "
            f"audio_mean_volume_db={raw_mean_db} (required > {MIN_AUDIBLE_MEAN_DB} dB)."
        )

    raw_sync_delta = av_sync.get("av_sync_delta_ms")
    if (
        not isinstance(raw_sync_delta, (int, float))
        or isinstance(raw_sync_delta, bool)
        or float(raw_sync_delta) > MAX_AV_SYNC_DELTA_MS
    ):
        raise AssertionError(
            f"Final film av_sync_delta_ms={raw_sync_delta} exceeds limit "
            f"{MAX_AV_SYNC_DELTA_MS} ms (video={av_sync.get('video_duration_sec')}s, "
            f"audio={av_sync.get('audio_duration_sec')}s)."
        )
    av_sync_delta_ms = round(float(raw_sync_delta), 2)

    if not bool(luma_info.get("non_black")):
        raise AssertionError(f"Final film failed non-black frame check: {luma_info}")

    # Sample keyframes across all 6 shots (start, 20%, 40%, 60%, 80%, near-end).
    sample_fractions = (
        ("f0_start", 0.02),
        ("f1_20pct", 0.20),
        ("f2_40pct", 0.40),
        ("f3_60pct", 0.60),
        ("f4_80pct", 0.80),
        ("f5_end", 0.96),
    )
    keyframe_paths: list[Path] = []
    keyframe_map: dict[str, str] = {}
    for label, frac in sample_fractions:
        ts = max(0.05, min(video_duration_sec - 0.1, video_duration_sec * frac))
        dest_jpg = keyframes_dir / f"film_{label}.jpg"
        await _extract_keyframe_jpeg(mp4_path, dest_jpg, ts)
        keyframe_paths.append(dest_jpg)
        keyframe_map[label] = str(dest_jpg)

    mean_frame_diff, pair_diffs, motion_backend = await asyncio.to_thread(
        _compute_frame_motion_metrics_sync,
        keyframe_paths,
    )
    if mean_frame_diff <= MIN_MEAN_FRAME_DIFF:
        raise AssertionError(
            f"Final film appears static: mean_frame_diff={mean_frame_diff} "
            f"(required > {MIN_MEAN_FRAME_DIFF})."
        )

    sha256 = await compute_sha256(mp4_path)
    size_bytes = await asyncio.to_thread(_file_size_sync, mp4_path)
    audio_duration_sec = (
        round(float(av_sync["audio_duration_sec"]), 4)
        if isinstance(av_sync.get("audio_duration_sec"), (int, float))
        and not isinstance(av_sync.get("audio_duration_sec"), bool)
        else None
    )
    fps = (
        round(float(raw_fps), 3)
        if isinstance(raw_fps, (int, float)) and not isinstance(raw_fps, bool)
        else None
    )
    mean_volume_db = round(float(raw_mean_db), 2)
    max_volume_db = (
        round(float(raw_max_db), 2)
        if isinstance(raw_max_db, (int, float)) and not isinstance(raw_max_db, bool)
        else None
    )

    _log(
        "verify",
        f"{mp4_path.name}: PASS | {raw_width}x{raw_height} {video_duration_sec:.2f}s "
        f"{fps}fps {video_codec}/{audio_codec} | mean_vol={mean_volume_db} dB | "
        f"av_sync={av_sync_delta_ms}ms | luma={luma_info['mean_luma']} | "
        f"mean_frame_diff={mean_frame_diff} ({motion_backend})",
    )

    return {
        "path": str(mp4_path),
        "size_bytes": size_bytes,
        "sha256": sha256,
        "width": int(raw_width),
        "height": int(raw_height),
        "duration_ms": int(raw_duration_ms)
        if isinstance(raw_duration_ms, int) and not isinstance(raw_duration_ms, bool)
        else round(video_duration_sec * 1000.0),
        "video_duration_sec": video_duration_sec,
        "audio_duration_sec": audio_duration_sec,
        "fps": fps,
        "video_codec": video_codec,
        "audio_codec": audio_codec,
        "audio_sample_rate": int(raw_sample_rate)
        if isinstance(raw_sample_rate, int) and not isinstance(raw_sample_rate, bool)
        else None,
        "audio_channels": int(raw_channels)
        if isinstance(raw_channels, int) and not isinstance(raw_channels, bool)
        else None,
        "has_audio": has_audio,
        "audible": bool(audio_info.get("audible")),
        "audio_mean_volume_db": mean_volume_db,
        "audio_max_volume_db": max_volume_db,
        "av_sync_delta_ms": av_sync_delta_ms,
        "non_black": bool(luma_info.get("non_black")),
        "mean_luma": float(luma_info["mean_luma"]),
        "min_luma": float(luma_info["min_luma"]),
        "max_luma": float(luma_info["max_luma"]),
        "mean_frame_diff": mean_frame_diff,
        "frame_diff_pairs": pair_diffs,
        "motion_backend": motion_backend,
        "keyframes": keyframe_map,
    }


async def _find_latest_film_job(repo: Repository) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return the most recently created (project, film_job) pair in SQLite, if any."""
    projects = await repo.list_projects()
    best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
    best_created = ""
    for project in projects:
        jobs = await repo.list_film_jobs(str(project["id"]))
        for job in jobs:
            created_at = str(job.get("created_at") or "")
            if best_pair is None or created_at > best_created:
                best_pair = (project, job)
                best_created = created_at
    return best_pair


async def _capture_completed_take_ids(
    repo: Repository,
    shot_ids: list[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Record exact single completed take_id and asset_id for each shot in shot_ids."""
    take_ids: dict[str, str] = {}
    asset_ids: dict[str, str] = {}
    for idx, shot_id in enumerate(shot_ids):
        takes = await repo.list_takes_for_shot(shot_id)
        if len(takes) != 1:
            raise AssertionError(
                f"Expected exactly 1 take for Shot {idx + 1} ({shot_id}) before crash "
                f"simulation, found {len(takes)}."
            )
        take = takes[0]
        if str(take.get("status") or "") != "completed":
            raise AssertionError(
                f"Expected Shot {idx + 1} ({shot_id}) take '{take['id']}' to be completed, "
                f"got status='{take.get('status')}'."
            )
        raw_asset_id = str(take.get("asset_id") or "").strip()
        if not raw_asset_id:
            raise AssertionError(
                f"Shot {idx + 1} ({shot_id}) take '{take['id']}' is missing asset_id."
            )
        take_ids[shot_id] = str(take["id"])
        asset_ids[shot_id] = raw_asset_id
    return take_ids, asset_ids


async def _collect_and_verify_shot_records(
    *,
    repo: Repository,
    film_job: dict[str, Any],
    pre_crash_take_ids: dict[str, str],
    pre_crash_asset_ids: dict[str, str],
    stage_records: list[StageExecutionRecord],
) -> tuple[list[dict[str, Any]], dict[str, str], bool]:
    """Verify all 6 shots, zero duplicate re-renders on Shots 1-3, and chained drift metrics."""
    plan = _parse_json_dict_list(film_job.get("plan_json"))
    shot_ids = _parse_json_str_list(film_job.get("shot_ids_json"))

    if len(plan) != EXPECTED_SHOT_COUNT:
        raise AssertionError(f"Expected {EXPECTED_SHOT_COUNT} planned beats, got {len(plan)}.")
    if len(shot_ids) != EXPECTED_SHOT_COUNT or len(set(shot_ids)) != EXPECTED_SHOT_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_SHOT_COUNT} distinct persisted shot_ids, got {shot_ids}."
        )

    stage_by_take: dict[str, list[dict[str, Any]]] = {}
    stage_by_start_asset: dict[str, list[dict[str, Any]]] = {}
    for rec in stage_records:
        take_match = re.search(r"(take_[0-9a-f]+)", rec.client_id)
        if take_match is not None:
            stage_by_take.setdefault(take_match.group(1), []).append(asdict(rec))
        sf_match = re.search(r"rigslate-sf-(asset_[0-9a-f]+)", rec.client_id)
        if sf_match is not None:
            stage_by_start_asset.setdefault(sf_match.group(1), []).append(asdict(rec))

    shot_rows: list[dict[str, Any]] = []
    for shot_id in shot_ids:
        shot_rows.append(await repo.get_shot(shot_id, project_id=str(film_job["project_id"])))

    post_resume_first_three_takes: dict[str, str] = {}
    shot_reports: list[dict[str, Any]] = []

    for idx, (beat, shot) in enumerate(zip(plan, shot_rows, strict=True)):
        shot_id = str(shot["id"])
        takes = await repo.list_takes_for_shot(shot_id)
        completed_takes = [t for t in takes if str(t.get("status") or "") == "completed"]
        hero_take_id = str(shot.get("hero_take_id") or "").strip()

        if not hero_take_id:
            raise AssertionError(f"Shot {idx + 1} ({shot_id}) has no hero_take_id populated.")
        if idx < CRASH_CHECKPOINT_SHOT_COUNT and len(takes) != 1:
            raise AssertionError(
                f"Shot {idx + 1} ({shot_id}) expected exactly 1 take after resume "
                f"(zero duplicate re-renders), found {len(takes)}: {[t['id'] for t in takes]}."
            )
        if len(completed_takes) != 1:
            raise AssertionError(
                f"Shot {idx + 1} ({shot_id}) expected exactly 1 completed take, "
                f"found {len(completed_takes)}: {[t['id'] for t in completed_takes]}."
            )

        take = completed_takes[0]
        take_id = str(take["id"])
        if take_id != hero_take_id:
            raise AssertionError(
                f"Shot {idx + 1} ({shot_id}) hero_take_id='{hero_take_id}' does not match "
                f"completed take '{take_id}'."
            )

        if idx < CRASH_CHECKPOINT_SHOT_COUNT:
            post_resume_first_three_takes[shot_id] = take_id

        if shot_id in pre_crash_take_ids:
            expected_take_id = pre_crash_take_ids[shot_id]
            expected_asset_id = pre_crash_asset_ids[shot_id]
            if take_id != expected_take_id:
                raise AssertionError(
                    f"Shot {idx + 1} ({shot_id}) was re-rendered after crash resume: "
                    f"pre_crash='{expected_take_id}', post_resume='{take_id}'."
                )
            if str(take.get("asset_id") or "") != expected_asset_id:
                raise AssertionError(
                    f"Shot {idx + 1} ({shot_id}) asset_id changed after crash resume: "
                    f"pre_crash='{expected_asset_id}', post_resume='{take.get('asset_id')}'."
                )

        resolved_params = _parse_json_dict(take.get("resolved_params_json"))
        if not bool(resolved_params.get("seedvr2_applied")):
            raise AssertionError(
                f"Shot {idx + 1} ({shot_id}) take '{take_id}' did not apply SeedVR2 upscaling."
            )
        if (
            int(resolved_params.get("upscaled_width") or 0) != EXPECTED_WIDTH
            or int(resolved_params.get("upscaled_height") or 0) != EXPECTED_HEIGHT
        ):
            raise AssertionError(
                f"Shot {idx + 1} ({shot_id}) take '{take_id}' expected 1920x1080 upscale, "
                f"got {resolved_params.get('upscaled_width')}x"
                f"{resolved_params.get('upscaled_height')}."
            )
        if not bool(take.get("has_audio")):
            raise AssertionError(
                f"Shot {idx + 1} ({shot_id}) take '{take_id}' is missing MMAudio audio track."
            )

        chain_from_previous = bool(beat.get("chain_from_previous", False))
        anchor_frame_asset_id = shot.get("anchor_frame_asset_id")
        drift_correction = resolved_params.get("drift_correction")

        if chain_from_previous:
            prev_shot = shot_rows[idx - 1]
            if str(shot.get("parent_shot_id") or "") != str(prev_shot["id"]):
                raise AssertionError(
                    f"Chained Shot {idx + 1} ({shot_id}) expected parent_shot_id="
                    f"'{prev_shot['id']}', got '{shot.get('parent_shot_id')}'."
                )
            if not anchor_frame_asset_id:
                raise AssertionError(
                    f"Chained Shot {idx + 1} ({shot_id}) is missing anchor_frame_asset_id."
                )
            expected_anchor = prev_shot.get("anchor_frame_asset_id") or prev_shot.get(
                "start_frame_asset_id"
            )
            if str(anchor_frame_asset_id) != str(expected_anchor):
                raise AssertionError(
                    f"Chained Shot {idx + 1} ({shot_id}) anchor_frame_asset_id="
                    f"'{anchor_frame_asset_id}' did not inherit anchor '{expected_anchor}'."
                )
            if not isinstance(drift_correction, dict):
                raise AssertionError(
                    f"Chained Shot {idx + 1} ({shot_id}) take '{take_id}' is missing "
                    "CIELAB drift_correction metrics."
                )
            for metric_key in ("delta_e_before", "delta_e_after", "strength"):
                val = drift_correction.get(metric_key)
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    raise AssertionError(
                        f"Chained Shot {idx + 1} ({shot_id}) drift_correction missing "
                        f"numeric '{metric_key}': {drift_correction}."
                    )

        render_duration_ms = take.get("render_duration_ms")
        render_duration_sec = (
            round(float(render_duration_ms) / 1000.0, 2)
            if isinstance(render_duration_ms, (int, float))
            and not isinstance(render_duration_ms, bool)
            else None
        )

        sf_asset_id = str(shot.get("start_frame_asset_id") or "")
        shot_stage_timings = [
            *stage_by_start_asset.get(sf_asset_id, []),
            *stage_by_take.get(take_id, []),
        ]

        shot_reports.append(
            {
                "index": idx,
                "shot_id": shot_id,
                "title": str(shot.get("title") or beat.get("title") or f"Shot {idx + 1}"),
                "beat_role": str(beat.get("beat_role") or ""),
                "preset_id": str(shot.get("preset_id") or beat.get("preset_id") or ""),
                "duration_sec": int(beat.get("duration_sec") or 5),
                "chain_from_previous": chain_from_previous,
                "parent_shot_id": shot.get("parent_shot_id"),
                "parent_take_id": shot.get("parent_take_id"),
                "start_frame_asset_id": shot.get("start_frame_asset_id"),
                "anchor_frame_asset_id": anchor_frame_asset_id,
                "hero_take_id": hero_take_id,
                "take_count": len(takes),
                "completed_take_count": len(completed_takes),
                "take_id": take_id,
                "asset_id": take.get("asset_id"),
                "status": str(take.get("status") or ""),
                "seed": int(take.get("seed") or 0),
                "render_duration_ms": render_duration_ms,
                "render_duration_sec": render_duration_sec,
                "peak_vram_mb": take.get("peak_vram_mb"),
                "has_audio": bool(take.get("has_audio")),
                "audio_mean_volume_db": take.get("audio_mean_volume_db"),
                "av_sync_delta_ms": resolved_params.get("av_sync_delta_ms"),
                "seedvr2_applied": bool(resolved_params.get("seedvr2_applied")),
                "upscaled_width": resolved_params.get("upscaled_width"),
                "upscaled_height": resolved_params.get("upscaled_height"),
                "seedvr2_model_id": resolved_params.get("seedvr2_model_id"),
                "wan22_steps": resolved_params.get("steps"),
                "wan22_dual_expert_moe": bool(resolved_params.get("dual_expert_moe")),
                "mmaudio_steps": resolved_params.get("audio_steps"),
                "drift_correction": (
                    drift_correction if isinstance(drift_correction, dict) else None
                ),
                "stage_timings": shot_stage_timings,
            }
        )

    preserved_without_rerender = bool(pre_crash_take_ids) and all(
        post_resume_first_three_takes.get(sid) == tid for sid, tid in pre_crash_take_ids.items()
    )
    return shot_reports, post_resume_first_three_takes, preserved_without_rerender


async def run_v02_film_upscale_e2e(config: RunnerConfig) -> dict[str, Any]:
    """Run the RigSlate v0.2.0 30s+ 1080p film and mid-film crash-resume E2E suite."""
    started_at = _utc_now_iso()
    run_start = time.monotonic()

    gpu = await asyncio.to_thread(detect_cuda_gpu)
    active_tier: HardwareTierId = (
        config.tier_override if config.tier_override is not None else gpu.detected_tier
    )
    _log(
        "gpu",
        f"{gpu.name} (sku={gpu.sku}) | VRAM: {gpu.vram_free_mb}/{gpu.vram_total_mb} MiB free | "
        f"detected_tier={gpu.detected_tier} | active_tier={active_tier}",
    )

    validated_url = validate_engine_url(config.comfyui_url, allow_lan=False)
    comfyui_cuda = await verify_comfyui_cuda_runtime(validated_url)
    preflight_adapter = ComfyUIAdapter(
        base_url=validated_url,
        allow_lan=False,
        timeout_sec=60.0,
        ws_inactivity_timeout_sec=900.0,
    )
    object_info = await preflight_adapter.get_object_info(refresh=True)
    _log(
        "comfyui",
        f"Connected to {validated_url} | CUDA={comfyui_cuda['device_name']} "
        f"({comfyui_cuda['vram_used_mb']}/{comfyui_cuda['vram_total_mb']} MiB used) | "
        f"{len(object_info)} nodes registered",
    )

    presets = await asyncio.to_thread(load_presets_registry, REPO_ROOT / "registry")
    compiler = WorkflowCompiler(REPO_ROOT / "engine" / "workflows")

    plan_request = FilmPlanRequest(
        title=DEFAULT_FILM_TITLE,
        prompt=config.prompt,
        visual_style="live_action_realism",
        subtle_film_grain=True,
        target_duration_sec=TARGET_FILM_DURATION_SEC,
        aspect_ratio="16:9",
        output_resolution="1080p",
        upscale_engine="seedvr2_3b",
        audio_mode="mmaudio",
        audio_crossfade_ms=DEFAULT_AUDIO_CROSSFADE_MS,
        engine_backend="wan22_i2v",
    )
    film_plan = plan_film_storyboard(
        plan_request,
        tier_id=active_tier,
        available_preset_ids=set(presets.keys()),
    )
    if len(film_plan.shots) != EXPECTED_SHOT_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_SHOT_COUNT} planned beats for 30s film, "
            f"got {len(film_plan.shots)}."
        )
    _log(
        "planner",
        f"Planned '{film_plan.title}' | {len(film_plan.shots)} shots "
        f"({film_plan.actual_duration_sec}s, ETA {film_plan.estimated_minutes_label}) | "
        f"presets={[b.preset_id for b in film_plan.shots]} | "
        f"chained_indices={[b.index for b in film_plan.shots if b.chain_from_previous]}",
    )

    _log(
        "preflight",
        "Validating SeedVR2 native nodes, Wan 2.2 Dual-Expert MoE, RealVisXL V5.0, "
        "MMAudio V2A, LTX-2.3 Camera Controls LoRA, and all 6 storyboard camera LoRAs "
        "against live /object_info...",
    )
    object_info_validation = validate_v02_object_info(
        compiler=compiler,
        presets=presets,
        object_info=object_info,
        active_tier=active_tier,
        planned_preset_ids=[beat.preset_id for beat in film_plan.shots],
        prompt=config.prompt,
    )
    _log(
        "preflight",
        "PASS | All native SeedVR2 nodes, Wan 2.2 Dual-Expert (8 steps), RealVisXL V5.0 "
        "(26 steps), MMAudio (25 steps), SeedVR2 3B (1 step), and LTX-2.3 Camera Controls "
        "LoRA verified in live /object_info.",
    )

    await asyncio.to_thread(config.out_dir.mkdir, parents=True, exist_ok=True)
    rigslate_home = config.out_dir / "rigslate_home"
    staging_dir = config.out_dir / "staging"
    keyframes_dir = config.out_dir / "keyframes"
    await asyncio.to_thread(staging_dir.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(keyframes_dir.mkdir, parents=True, exist_ok=True)

    resolved_models_dir = await asyncio.to_thread(
        _resolve_models_dir_sync,
        config.cache_root,
        rigslate_home,
    )
    app_config = AppConfig(
        engine="comfyui",
        engine_url=validated_url,
        home_dir=rigslate_home,
        models_dir=resolved_models_dir,
        hardware_tier_override=active_tier,
        allow_lan_engine=False,
    )
    await asyncio.to_thread(app_config.ensure_directories)

    db = Database(app_config.resolved_db_path)
    await db.initialize()
    alembic_revision = await asyncio.to_thread(
        _query_alembic_revision_sync,
        app_config.resolved_db_path,
    )
    wal_mode = await db.check_wal_mode()
    if alembic_revision != EXPECTED_ALEMBIC_REVISION:
        raise AssertionError(
            f"Expected Alembic revision '{EXPECTED_ALEMBIC_REVISION}', got '{alembic_revision}'."
        )
    _log(
        "db",
        f"Initialized persistent SQLite at '{app_config.resolved_db_path}' "
        f"(alembic={alembic_revision}, journal_mode={wal_mode})",
    )

    repo = Repository(db)
    hub = EventHub()
    vram_flushes: list[VramFlushRecord] = []
    stage_records: list[StageExecutionRecord] = []

    project: dict[str, Any]
    film_job: dict[str, Any]
    resumed_existing_job = False

    if config.resume_existing:
        existing_pair = await _find_latest_film_job(repo)
        if existing_pair is not None:
            project, film_job = existing_pair
            resumed_existing_job = True
            _log(
                "resume",
                f"Found existing film_job '{film_job['id']}' in project '{project['id']}' | "
                f"status={film_job['status']} | "
                f"completed={film_job['completed_shots_count']}/{film_job['total_shots_count']}",
            )
        else:
            _log(
                "resume",
                "No existing film_job found in SQLite under --resume-existing; "
                "starting a fresh 6-shot 30s 1080p film job.",
            )

    if not resumed_existing_job:
        # Cancel any stale unfinished jobs from prior runs so worker executes only this film.
        stale_jobs = await repo.list_resumable_film_jobs()
        for stale in stale_jobs:
            await repo.update_film_job(
                str(stale["id"]),
                {"status": "cancelled", "completed_at": _utc_now_iso()},
            )

        run_suffix = uuid.uuid4().hex[:8]
        project_id = f"proj_v02_{run_suffix}"
        project_slug = f"v02-film-e2e-{run_suffix}"
        project_root = app_config.resolved_projects_root / project_slug
        await ensure_project_dirs(project_root)
        project = await repo.create_project(
            project_id=project_id,
            name=f"RigSlate v0.2.0 E2E ({run_suffix})",
            slug=project_slug,
            root_dir=str(project_root),
            default_aspect_ratio="16:9",
            default_fps=DEFAULT_WAN_FPS,
        )
        film_job_id = f"film_v02_{run_suffix}"
        film_job = await repo.create_film_job(
            film_job_id=film_job_id,
            project_id=project_id,
            title=film_plan.title,
            prompt=film_plan.prompt,
            visual_style=film_plan.visual_style,
            target_duration_sec=film_plan.target_duration_sec,
            aspect_ratio=film_plan.aspect_ratio,
            output_resolution=film_plan.output_resolution,
            upscale_engine=film_plan.upscale_engine,
            audio_mode=film_plan.audio_mode,
            audio_crossfade_ms=film_plan.audio_crossfade_ms,
            engine_backend=film_plan.engine_backend,
            plan=film_plan.shots,
            shot_ids=[],
            status="queued",
            current_shot_index=0,
            completed_shots_count=0,
            total_shots_count=len(film_plan.shots),
            estimated_total_seconds=film_plan.estimated_total_seconds,
        )
        _log(
            "film",
            f"Persisted film_job '{film_job['id']}' (project='{project_id}', "
            f"status='queued', shots={film_job['total_shots_count']})",
        )

    film_id = str(film_job["id"])
    project_id = str(project["id"])
    project_root = await asyncio.to_thread(_resolve_path_sync, str(project["root_dir"]))

    pre_crash_take_ids: dict[str, str] = {}
    pre_crash_asset_ids: dict[str, str] = {}
    reconciled_film_job_ids: list[str] = []
    reconciled_take_ids: list[str] = []
    simulated_crash_after_shot = 0
    crash_restart_executed = False

    listener = _LiveEventListener(
        film_id=film_id,
        crash_after_shots=CRASH_CHECKPOINT_SHOT_COUNT,
    )
    listener_ws = cast(WebSocket, listener)
    await hub.connect(listener_ws)

    def _make_worker(label: str) -> tuple[RenderQueueWorker, _TelemetryComfyUIAdapter]:
        adapter = _TelemetryComfyUIAdapter(
            base_url=validated_url,
            worker_label=label,
            object_info=object_info,
            staging_dir=staging_dir,
            comfyui_input_dir=config.comfyui_input_dir,
            vram_flushes=vram_flushes,
            stage_records=stage_records,
        )
        worker = RenderQueueWorker(
            repo=repo,
            adapter=adapter,
            hub=hub,
            config=app_config,
            preset_lookup=presets.get,
            compiler=compiler,
        )
        return worker, adapter

    try:
        current_status = str(film_job.get("status") or "")
        current_completed = int(film_job.get("completed_shots_count") or 0)

        if current_status == "completed":
            _log(
                "resume",
                f"Existing film_job '{film_id}' is already completed; "
                "proceeding directly to database and media verification.",
            )
            existing_shots = _parse_json_str_list(film_job.get("shot_ids_json"))
            pre_crash_take_ids, pre_crash_asset_ids = await _capture_completed_take_ids(
                repo,
                existing_shots[:CRASH_CHECKPOINT_SHOT_COUNT],
            )
        else:
            # Phase A: run Worker 1 until at least 3 shots complete (unless resuming at >= 3).
            if current_completed < CRASH_CHECKPOINT_SHOT_COUNT:
                if current_status in {"paused", "failed", "cancelled", "planned"}:
                    film_job = await repo.update_film_job(
                        film_id,
                        {"status": "queued", "error_message": None, "completed_at": None},
                    )
                worker1, adapter1 = _make_worker("worker1")
                _log(
                    "worker1",
                    f"Starting Worker 1 to render Shots 1-{CRASH_CHECKPOINT_SHOT_COUNT} "
                    f"(film_id={film_id})...",
                )
                try:
                    await worker1.start()
                    if worker1.last_reconciled_film_job_ids:
                        _log(
                            "worker1",
                            f"Initial startup reconciled prior interrupted jobs: "
                            f"{worker1.last_reconciled_film_job_ids}",
                        )
                    mid_job = await _poll_film_until_condition(
                        repo=repo,
                        film_id=film_id,
                        target_completed_shots=CRASH_CHECKPOINT_SHOT_COUNT,
                        wake_event=listener.shot_checkpoint_event,
                        timeout_sec=config.timeout_sec,
                        run_start_monotonic=run_start,
                    )
                finally:
                    _log(
                        "crash-sim",
                        "Halting Worker 1 at mid-film checkpoint to simulate process crash...",
                    )
                    await worker1.stop()
                    with contextlib.suppress(RigSlateError, RuntimeError, OSError):
                        await adapter1.interrupt()
                    await _wait_for_comfyui_queue_idle(validated_url, timeout_sec=45.0)

                mid_status = str(mid_job.get("status") or "")
                if mid_status in {"failed", "cancelled"}:
                    raise RuntimeError(
                        f"Film job '{film_id}' aborted before Shot {CRASH_CHECKPOINT_SHOT_COUNT}: "
                        f"status={mid_status}, error={mid_job.get('error_message')}"
                    )
                film_job = await repo.get_film_job(film_id)
                current_completed = int(film_job.get("completed_shots_count") or 0)
                if current_completed < CRASH_CHECKPOINT_SHOT_COUNT:
                    raise AssertionError(
                        f"Expected at least {CRASH_CHECKPOINT_SHOT_COUNT} completed shots "
                        f"before crash simulation, got {current_completed}."
                    )

            # Phase B: record Shots 1-3 take IDs, ensure SQLite status='running', start Worker 2.
            mid_shot_ids = _parse_json_str_list(film_job.get("shot_ids_json"))
            checkpoint_shot_ids = mid_shot_ids[:CRASH_CHECKPOINT_SHOT_COUNT]
            if len(checkpoint_shot_ids) < CRASH_CHECKPOINT_SHOT_COUNT:
                raise AssertionError(
                    f"Expected at least {CRASH_CHECKPOINT_SHOT_COUNT} persisted shot_ids "
                    f"at crash checkpoint, got {mid_shot_ids}."
                )
            pre_crash_take_ids, pre_crash_asset_ids = await _capture_completed_take_ids(
                repo,
                checkpoint_shot_ids,
            )
            simulated_crash_after_shot = current_completed
            _log(
                "crash-sim",
                f"Recorded pre-crash completed take IDs for Shots 1-{CRASH_CHECKPOINT_SHOT_COUNT}: "
                f"{pre_crash_take_ids}",
            )

            latest_before_w2 = await repo.get_film_job(film_id)
            if str(latest_before_w2.get("status") or "") != "running":
                await repo.update_film_job(
                    film_id,
                    {"status": "running", "error_message": None, "completed_at": None},
                )
                _log(
                    "crash-sim",
                    f"Marked film_job '{film_id}' status='running' in SQLite to simulate "
                    "an abrupt mid-film crash.",
                )

            worker2, adapter2 = _make_worker("worker2")
            _log(
                "worker2",
                f"Starting fresh RenderQueueWorker (Worker 2) against same SQLite DB "
                f"'{app_config.resolved_db_path}'...",
            )
            try:
                await worker2.start()
                reconciled_film_job_ids = list(worker2.last_reconciled_film_job_ids)
                reconciled_take_ids = list(worker2.last_reconciled_take_ids)
                crash_restart_executed = True

                if film_id not in reconciled_film_job_ids:
                    raise AssertionError(
                        f"Crash-recovery reconciliation failed: expected '{film_id}' in "
                        f"worker2.last_reconciled_film_job_ids={reconciled_film_job_ids}."
                    )
                _log(
                    "recovery",
                    f"PASS | Worker 2 reconciled interrupted film_job '{film_id}' "
                    f"(reconciled_film_job_ids={reconciled_film_job_ids}, "
                    f"reconciled_take_ids={reconciled_take_ids}). "
                    f"Resuming remaining shots and Final Film export...",
                )

                remaining_timeout = max(600.0, config.timeout_sec - (time.monotonic() - run_start))
                film_job = await _poll_film_until_condition(
                    repo=repo,
                    film_id=film_id,
                    target_completed_shots=None,
                    wake_event=listener.terminal_event,
                    timeout_sec=remaining_timeout,
                    run_start_monotonic=run_start,
                )
            finally:
                await worker2.stop()
                with contextlib.suppress(RigSlateError, RuntimeError, OSError):
                    await adapter2.free_memory(unload_models=True)
    finally:
        await hub.disconnect(listener_ws)

    final_job = await repo.get_film_job(film_id)
    if str(final_job.get("status") or "") != "completed":
        raise RuntimeError(
            f"Film job '{film_id}' finished with status='{final_job.get('status')}' "
            f"(error={final_job.get('error_message')})."
        )

    final_export_asset_id = str(final_job.get("final_export_asset_id") or "").strip()
    if not final_export_asset_id:
        raise AssertionError(f"Completed film_job '{film_id}' is missing final_export_asset_id.")

    (
        shot_reports,
        post_resume_first_three_takes,
        shot_1_to_3_preserved,
    ) = await _collect_and_verify_shot_records(
        repo=repo,
        film_job=final_job,
        pre_crash_take_ids=pre_crash_take_ids,
        pre_crash_asset_ids=pre_crash_asset_ids,
        stage_records=stage_records,
    )
    if not shot_1_to_3_preserved:
        raise AssertionError(
            "Shots 1-3 were not preserved cleanly across crash resume: "
            f"pre={pre_crash_take_ids}, post={post_resume_first_three_takes}."
        )

    export_asset = await repo.get_asset(final_export_asset_id, project_id=project_id)
    source_export_mp4 = await asyncio.to_thread(
        assert_within_root,
        project_root / str(export_asset["rel_path"]),
        project_root,
    )
    if not await asyncio.to_thread(source_export_mp4.is_file):
        raise FileNotFoundError(
            f"Exported final film MP4 does not exist on disk: {source_export_mp4}"
        )

    delivered_film_mp4 = config.out_dir / FINAL_FILM_FILENAME
    await asyncio.to_thread(_copy_file_atomic_sync, source_export_mp4, delivered_film_mp4)
    _log("deliver", f"Copied Final Film MP4 -> '{delivered_film_mp4}'")

    final_film_telemetry = await verify_final_film_mp4(
        delivered_film_mp4,
        keyframes_dir=keyframes_dir,
    )
    final_film_telemetry["source_export_path"] = str(source_export_mp4)

    completed_at = _utc_now_iso()
    total_duration_sec = round(time.monotonic() - run_start, 2)
    report_path = config.out_dir / REPORT_FILENAME

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "suite": "rigslate_v02_film_upscale_e2e",
        "status": "passed",
        "started_at": started_at,
        "completed_at": completed_at,
        "total_duration_sec": total_duration_sec,
        "config": {
            "comfyui_url": validated_url,
            "cache_root": str(config.cache_root),
            "out_dir": str(config.out_dir),
            "rigslate_home": str(rigslate_home),
            "db_path": str(app_config.resolved_db_path),
            "resume_existing": config.resume_existing,
            "resumed_existing_job": resumed_existing_job,
            "comfyui_input_dir": (
                str(config.comfyui_input_dir) if config.comfyui_input_dir is not None else None
            ),
            "active_tier": active_tier,
            "timeout_sec": config.timeout_sec,
        },
        "database": {
            "path": str(app_config.resolved_db_path),
            "alembic_revision": alembic_revision,
            "journal_mode": wal_mode,
        },
        "gpu": asdict(gpu),
        "comfyui": {
            "url": validated_url,
            **comfyui_cuda,
        },
        "object_info_validation": object_info_validation,
        "film_job": {
            "id": film_id,
            "project_id": project_id,
            "title": str(final_job.get("title") or ""),
            "prompt": str(final_job.get("prompt") or ""),
            "visual_style": str(final_job.get("visual_style") or ""),
            "target_duration_sec": int(final_job.get("target_duration_sec") or 0),
            "aspect_ratio": str(final_job.get("aspect_ratio") or ""),
            "output_resolution": final_job.get("output_resolution"),
            "upscale_engine": str(final_job.get("upscale_engine") or ""),
            "audio_mode": str(final_job.get("audio_mode") or ""),
            "audio_crossfade_ms": int(final_job.get("audio_crossfade_ms") or 0),
            "engine_backend": str(final_job.get("engine_backend") or ""),
            "status": str(final_job.get("status") or ""),
            "completed_shots_count": int(final_job.get("completed_shots_count") or 0),
            "total_shots_count": int(final_job.get("total_shots_count") or 0),
            "estimated_total_seconds": int(final_job.get("estimated_total_seconds") or 0),
            "final_export_asset_id": final_export_asset_id,
            "created_at": str(final_job.get("created_at") or ""),
            "completed_at": final_job.get("completed_at"),
        },
        "crash_recovery_proof": {
            "crash_restart_executed": crash_restart_executed,
            "simulated_crash_after_shot": simulated_crash_after_shot,
            "reconciled_film_job_ids": reconciled_film_job_ids,
            "reconciled_take_ids": reconciled_take_ids,
            "film_id_reconciled": film_id in reconciled_film_job_ids,
            "shot_1_to_3_pre_crash_take_ids": pre_crash_take_ids,
            "shot_1_to_3_post_resume_take_ids": post_resume_first_three_takes,
            "shot_1_to_3_preserved_without_re_render": shot_1_to_3_preserved,
            "duplicate_take_count": sum(max(0, int(s["take_count"]) - 1) for s in shot_reports),
        },
        "shots": shot_reports,
        "vram_flushes": [asdict(record) for record in vram_flushes],
        "stage_executions": [asdict(record) for record in stage_records],
        "final_film": final_film_telemetry,
        "artifacts": {
            "final_film_mp4": str(delivered_film_mp4),
            "source_export_mp4": str(source_export_mp4),
            "report_json": str(report_path),
            "sqlite_db": str(app_config.resolved_db_path),
        },
        "report_path": str(report_path),
    }

    await write_sidecar_json(report_path, report)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rigslate-v02-film-upscale-e2e",
        description=(
            "Run live CUDA GPU E2E verification for RigSlate v0.2.0: one-prompt 6-shot "
            "30s+ 1080p live-action audible film (RealVisXL V5.0 + Wan 2.2 Dual-Expert "
            "MoE + MMAudio + SeedVR2 3B) with mid-film crash-restart resume proof."
        ),
    )
    parser.add_argument(
        "--comfyui-url",
        type=str,
        default=DEFAULT_COMFYUI_URL,
        help="Loopback ComfyUI HTTP base URL (default: %(default)s).",
    )
    parser.add_argument(
        "--cache-root",
        "--cache-dir",
        dest="cache_root",
        type=Path,
        default=DEFAULT_CACHE_ROOT,
        help="Persistent cache root directory on local disk or Drive (default: %(default)s).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for rigslate_home, final MP4, keyframes, and report JSON "
        "(default: <cache-root>/demos_v02_e2e).",
    )
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        default=False,
        help="Resume the latest existing film_job in <out-dir>/rigslate_home/rigslate.db "
        "without re-rendering already-completed shots.",
    )
    parser.add_argument(
        "--comfyui-input-dir",
        type=Path,
        default=None,
        help="Optional local ComfyUI input/ directory for direct zero-HTTP file staging.",
    )
    parser.add_argument(
        "--tier-override",
        type=str,
        choices=("tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"),
        default=None,
        help="Optional HardwareTierId override (default: auto-detected from nvidia-smi).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_FILM_PROMPT,
        help="Single cinematic prompt to plan into a 6-shot 30s 1080p film.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="Total film execution timeout in seconds (default: %(default)s).",
    )
    return parser


def _parse_config(argv: list[str] | None = None) -> RunnerConfig:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    cache_root = args.cache_root.expanduser().resolve()
    out_dir = (
        args.out_dir.expanduser().resolve()
        if args.out_dir is not None
        else (cache_root / "demos_v02_e2e")
    )
    comfyui_input_dir = (
        args.comfyui_input_dir.expanduser().resolve()
        if args.comfyui_input_dir is not None
        else None
    )
    if float(args.timeout_sec) <= 0.0:
        parser.error("--timeout-sec must be > 0")

    prompt_text = str(args.prompt).strip()
    if len(prompt_text) < 3:
        parser.error("--prompt must contain at least 3 characters")

    raw_tier = args.tier_override
    tier_override: HardwareTierId | None
    if raw_tier == "tier_low_8g":
        tier_override = "tier_low_8g"
    elif raw_tier == "tier_mid_12g":
        tier_override = "tier_mid_12g"
    elif raw_tier == "tier_std_16g":
        tier_override = "tier_std_16g"
    elif raw_tier == "tier_pro_24g":
        tier_override = "tier_pro_24g"
    else:
        tier_override = None

    return RunnerConfig(
        comfyui_url=str(args.comfyui_url).strip(),
        cache_root=cache_root,
        out_dir=out_dir,
        resume_existing=bool(args.resume_existing),
        comfyui_input_dir=comfyui_input_dir,
        tier_override=tier_override,
        prompt=prompt_text,
        timeout_sec=float(args.timeout_sec),
    )


def _print_summary(report: dict[str, Any]) -> None:
    gpu = report["gpu"]
    film = report["final_film"]
    recovery = report["crash_recovery_proof"]
    shots: list[dict[str, Any]] = report["shots"]

    print("\n=== RigSlate v0.2.0 30s+ 1080p Audible Film E2E Summary ===", flush=True)
    print(
        f"Status          : {str(report['status']).upper()} ({report['total_duration_sec']}s)",
        flush=True,
    )
    print(
        f"GPU             : {gpu['name']} (sku={gpu['sku']}, "
        f"{gpu['vram_total_mb']} MiB, tier={report['config']['active_tier']})",
        flush=True,
    )
    print(
        f"Database        : {report['database']['path']} "
        f"(alembic={report['database']['alembic_revision']}, "
        f"mode={report['database']['journal_mode']})",
        flush=True,
    )
    print(
        f"Crash Recovery  : executed={recovery['crash_restart_executed']} | "
        f"reconciled={recovery['reconciled_film_job_ids']} | "
        f"shots_1_to_3_preserved={recovery['shot_1_to_3_preserved_without_re_render']} | "
        f"duplicates={recovery['duplicate_take_count']}",
        flush=True,
    )
    for s in shots:
        drift = s.get("drift_correction")
        drift_str = (
            f" | drift_dE={drift['delta_e_before']:.2f}->{drift['delta_e_after']:.2f}"
            if isinstance(drift, dict)
            and isinstance(drift.get("delta_e_before"), (int, float))
            and isinstance(drift.get("delta_e_after"), (int, float))
            else ""
        )
        print(
            f"  Shot {int(s['index']) + 1} [{s['preset_id']}] : "
            f"{s['upscaled_width']}x{s['upscaled_height']} | "
            f"vol={s['audio_mean_volume_db']} dB | "
            f"render={s['render_duration_sec']}s | "
            f"chained={s['chain_from_previous']}{drift_str}",
            flush=True,
        )
    print(
        f"Final Film MP4  : {film['path']} | {film['width']}x{film['height']} "
        f"{film['video_duration_sec']}s {film['fps']}fps "
        f"{film['video_codec']}/{film['audio_codec']} | "
        f"mean_vol={film['audio_mean_volume_db']} dB | "
        f"av_sync={film['av_sync_delta_ms']}ms | "
        f"motion_diff={film['mean_frame_diff']}",
        flush=True,
    )
    print(f"Report JSON     : {report['report_path']}", flush=True)


def main(argv: list[str] | None = None) -> int:
    config = _parse_config(argv)
    try:
        report = asyncio.run(run_v02_film_upscale_e2e(config))
    except CudaRuntimeRequiredError as exc:
        print(f"ERROR (no CUDA GPU): {exc}", file=sys.stderr, flush=True)
        return EXIT_NO_CUDA_GPU
    except ObjectInfoValidationError as exc:
        print(f"ERROR (ComfyUI /object_info mismatch): {exc}", file=sys.stderr, flush=True)
        return EXIT_FAILED
    except (
        RigSlateError,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
        KeyError,
        TypeError,
        AssertionError,
    ) as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr, flush=True)
        return EXIT_FAILED

    _print_summary(report)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
