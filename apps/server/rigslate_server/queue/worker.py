"""Serial GPU render queue worker, basic graph compiler, and OOM fallback engine."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import os
import re
import secrets
import shutil
import time
import uuid
import wave
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from rigslate_server.audio.kokoro_tts import (
    KOKORO_VOICES,
    VoiceoverResult,
    synthesize_voiceover,
)
from rigslate_server.compiler.workflow_compiler import (
    ACESTEP15_FILENAME,
    ACESTEP15_MODEL_ID,
    LTX_CAMERA_LORA_FILENAME,
    S2V_BACKEND,
    StartFrameModelPreference,
    WorkflowCompiler,
    build_grounded_ambient_audio_prompt,
    compile_rife_interpolation_workflow,
    compile_seedvr2_upscale_workflow,
    compute_oom_fallback,
    resolve_s2v_dimensions,
    resolve_seedvr2_dimensions,
)
from rigslate_server.config import AppConfig, HardwareTierId, resolve_repo_root
from rigslate_server.db.repositories import Repository
from rigslate_server.engines.base import InferenceAdapter, OutputRef
from rigslate_server.engines.comfyui_adapter import ComfyUIAdapter
from rigslate_server.errors import (
    AudioSynthesisError,
    ConflictError,
    CudaOutOfMemoryError,
    DiskLowError,
    InvalidPresetError,
    ModelMissingError,
    RequestValidationError,
    ResourceNotFoundError,
    RigSlateError,
)
from rigslate_server.hardware.profiler import probe_hardware
from rigslate_server.media.ffmpeg import (
    VALID_AUDIO_CROSSFADE_MS,
    TimelineClipSpec,
    apply_post_render_enhancements,
    clamp_wan_frame_count,
    compute_sha256,
    crop_and_align_image,
    detect_audio_volume,
    ensure_project_dirs,
    export_rough_cut_reel,
    extract_last_frame_png,
    extract_poster_jpeg,
    find_ffmpeg,
    match_frame_color_lab_async,
    mux_video_and_audio_atomic,
    prepare_video_for_mmaudio_sync,
    probe_av_sync,
    probe_media,
    resample_video_fps_atomic,
    resolve_dimensions,
    snap_to_stride,
    write_sidecar_json,
)
from rigslate_server.media.subtitles import SubtitleSegment, format_srt, write_srt_file
from rigslate_server.schemas import ShotParams, VisualStyle
from rigslate_server.security import assert_within_root
from rigslate_server.ws_hub import EventHub

logger = logging.getLogger(__name__)

DEFAULT_MIN_DISK_FREE_BYTES = 2 * 1024**3
HIGH_VRAM_TIER = "tier_pro_24g"
LOW_VRAM_PROACTIVE_EVICT_TIERS = frozenset({"tier_low_8g", "tier_mid_12g"})
ACTIVE_TAKE_STATUSES = frozenset({"preparing", "running", "postprocessing"})
LTX_BACKEND = "ltx_i2v"
RECAMMASTER_BACKEND = "recammaster_v2v"
TRAJECTORY_BACKENDS = frozenset({"uni3c_3dcam", "recammaster_v2v"})
VALID_AUDIO_MODES = frozenset({"off", "mmaudio", "ltx_native"})
DEFAULT_AUDIO_NEGATIVE_PROMPT = (
    "music, speech, static, buzzing, harsh noise, distortion, clipping, mismatched footsteps"
)
DEFAULT_AUDIO_STEPS = 25
DEFAULT_AUDIO_CFG = 4.0
MAX_AUTO_EXTEND_COUNT = 36
ANCHOR_DRIFT_MATCH_STRENGTH = 0.65
_MAX_SEED_EXCLUSIVE = 2**31 - 1
_PART_SUFFIX_RE = re.compile(r"^(.*?)\s*\(Part\s+(\d+)\)\s*$", re.IGNORECASE)
_MAX_SHOT_TITLE_LENGTH = 140
_VALID_LENS_MM = frozenset({24, 35, 50, 85})
_VALID_DURATION_SEC = frozenset({3, 5})
_VALID_INTERPOLATE_FPS = frozenset({0, 24, 48, 60})
_VALID_OUTPUT_RESOLUTIONS = frozenset({"480p", "720p", "1080p", "2k"})
_VALID_UPSCALE_ENGINES = frozenset({"seedvr2_3b", "seedvr2_7b", "realesrgan"})
_SEEDVR2_LOW_VRAM_TIERS = frozenset({"tier_low_8g", "tier_mid_12g"})
_VALID_SUBTITLE_MODES = frozenset({"off", "srt", "burn"})
_DEFAULT_FILM_VOICE_ID = "bm_george"
_MUSIC_SAMPLE_RATE = 48000
_MUSIC_CHANNELS = 2
_MUSIC_SAMPLE_WIDTH_BYTES = 2
_MOCK_MUSIC_TARGET_RMS = 10.0 ** (-20.0 / 20.0)
_ACESTEP_STEPS = 8
_KEY_ROOT_SEMITONES: dict[str, int] = {
    "c": 0,
    "c#": 1,
    "db": 1,
    "d": 2,
    "d#": 3,
    "eb": 3,
    "e": 4,
    "f": 5,
    "f#": 6,
    "gb": 6,
    "g": 7,
    "g#": 8,
    "ab": 8,
    "a": 9,
    "a#": 10,
    "bb": 10,
    "b": 11,
}
OVERRIDABLE_PARAM_KEYS = frozenset(
    {
        "motion_intensity",
        "speed_curve",
        "lens_mm",
        "duration_sec",
        "quality_mode",
        "aspect_ratio",
        "fps",
        "engine_backend",
        "audio_mode",
        "audio_prompt",
        "audio_negative_prompt",
        "audio_steps",
        "audio_cfg",
        "auto_extend_count",
        "enable_audio",
        "output_resolution",
        "upscale_engine",
        "upscale_2x",
        "interpolate_fps",
        "crop_box",
        "camera_trajectory",
        "source_video_asset_id",
        "dialogue_audio_asset_id",
        "character_ref_asset_ids",
        "visual_style",
        "subtle_film_grain",
        "simulate_oom",
        "width",
        "height",
        "frame_count",
    }
)


@dataclass(frozen=True, slots=True)
class _TierExecutionProfile:
    loader_class: str
    quantization: str
    default_model: str
    block_swap_blocks: int
    cpu_text_encoder: bool
    teacache: bool
    draft_steps: int
    standard_steps: int
    high_steps: int
    always_distill: bool


_TIER_PROFILES: dict[str, _TierExecutionProfile] = {
    "tier_low_8g": _TierExecutionProfile(
        loader_class="UnetLoaderGGUF",
        quantization="Q4_K_M",
        default_model="wan2.2_i2v_5b_q4_k_m.gguf",
        block_swap_blocks=20,
        cpu_text_encoder=True,
        teacache=False,
        draft_steps=6,
        standard_steps=8,
        high_steps=12,
        always_distill=True,
    ),
    "tier_mid_12g": _TierExecutionProfile(
        loader_class="UnetLoaderGGUF",
        quantization="Q5_K_M",
        default_model="wan2.2_i2v_14b_q5_k_m.gguf",
        block_swap_blocks=12,
        cpu_text_encoder=True,
        teacache=True,
        draft_steps=8,
        standard_steps=10,
        high_steps=16,
        always_distill=True,
    ),
    "tier_std_16g": _TierExecutionProfile(
        loader_class="UNETLoader",
        quantization="FP8_E4M3FN",
        default_model="wan2.2_i2v_14b_fp8_e4m3fn.safetensors",
        block_swap_blocks=0,
        cpu_text_encoder=True,
        teacache=True,
        draft_steps=8,
        standard_steps=20,
        high_steps=25,
        always_distill=False,
    ),
    "tier_pro_24g": _TierExecutionProfile(
        loader_class="UNETLoader",
        quantization="FP8_E4M3FN",
        default_model="wan2.2_i2v_14b_fp8_e4m3fn.safetensors",
        block_swap_blocks=0,
        cpu_text_encoder=False,
        teacache=False,
        draft_steps=12,
        standard_steps=24,
        high_steps=30,
        always_distill=False,
    ),
}


def _coerce_tier(tier: str) -> HardwareTierId:
    if tier == "tier_low_8g":
        return "tier_low_8g"
    if tier == "tier_mid_12g":
        return "tier_mid_12g"
    if tier == "tier_std_16g":
        return "tier_std_16g"
    if tier == "tier_pro_24g":
        return "tier_pro_24g"
    return "tier_low_8g"


def _coerce_start_frame_preference(value: str) -> StartFrameModelPreference:
    if value == "auto":
        return "auto"
    if value == "realvisxl_v5":
        return "realvisxl_v5"
    if value == "flux1_schnell":
        return "flux1_schnell"
    if value == "sdxl_turbo":
        return "sdxl_turbo"
    raise RequestValidationError(f"Unsupported start-frame model preference: '{value}'.")


def _coerce_visual_style(value: str) -> VisualStyle:
    cleaned = value.strip().lower()
    if cleaned == "live_action_realism":
        return "live_action_realism"
    if cleaned == "anime_2d":
        return "anime_2d"
    if cleaned == "cgi_3d":
        return "cgi_3d"
    if cleaned == "cartoon_stylized":
        return "cartoon_stylized"
    return "custom_raw"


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


def _parse_json_str_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item) for item in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    return []


def _optional_positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _optional_positive_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None


def _resolve_path_sync(raw_path: str) -> Path:
    return Path(raw_path).resolve()


def _is_file_sync(path: Path) -> bool:
    return path.is_file()


def _sanitize_film_slug_suffix(film_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", film_id[-8:]).strip("_-")
    return cleaned or uuid.uuid4().hex[:8]


def _read_persisted_tier_override_sync(config: AppConfig) -> HardwareTierId | None:
    if config.config_file_path.is_file():
        try:
            raw = json.loads(config.config_file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            raw = None
        if isinstance(raw, dict):
            raw_override = raw.get("hardware_tier_override")
            if isinstance(raw_override, str) and raw_override in _TIER_PROFILES:
                return _coerce_tier(raw_override)
    if config.hardware_tier_override is not None:
        return _coerce_tier(config.hardware_tier_override)
    return None


def _resolve_film_export_dimensions(
    output_resolution: str | None,
    aspect_ratio: str,
    active_tier: HardwareTierId,
) -> tuple[int, int]:
    if output_resolution == "1080p":
        return resolve_seedvr2_dimensions("1080p", aspect_ratio)
    if output_resolution == "2k":
        return resolve_seedvr2_dimensions("2k", aspect_ratio)
    if output_resolution == "480p":
        return resolve_dimensions(aspect_ratio, "tier_low_8g")
    if output_resolution == "720p":
        return resolve_dimensions(aspect_ratio, "tier_std_16g")
    return resolve_dimensions(aspect_ratio, active_tier)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def build_continuation_title(parent_title: str) -> str:
    """Build a continuation shot title by appending or incrementing a (Part N) suffix."""
    cleaned = parent_title.strip() or "Shot"
    match = _PART_SUFFIX_RE.match(cleaned)
    if match is not None:
        base = match.group(1).strip() or "Shot"
        next_part = int(match.group(2)) + 1
    else:
        base = cleaned
        next_part = 2
    suffix = f" (Part {next_part})"
    max_base_len = max(1, _MAX_SHOT_TITLE_LENGTH - len(suffix))
    if len(base) > max_base_len:
        base = base[:max_base_len].rstrip()
    return f"{base}{suffix}"


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, BaseModel):
        return raw.model_dump()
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


def _extract_shot_params(shot: dict[str, Any]) -> dict[str, Any]:
    if "params" in shot and shot["params"] is not None:
        return _parse_json_dict(shot["params"])
    return _parse_json_dict(shot.get("params_json"))


_HIGH_TO_LOW_DIM_MAP: dict[tuple[int, int], tuple[int, int]] = {
    (1280, 720): (832, 480),
    (720, 1280): (480, 832),
    (720, 720): (480, 480),
    (1280, 544): (832, 352),
}


def _scale_dimensions_for_ceiling(
    width: int,
    height: int,
    *,
    max_long: int,
    max_short: int,
) -> tuple[int, int]:
    if (max_long, max_short) == (832, 480) and (width, height) in _HIGH_TO_LOW_DIM_MAP:
        return _HIGH_TO_LOW_DIM_MAP[(width, height)]

    safe_w = max(64, width)
    safe_h = max(64, height)
    if safe_w > safe_h:
        limit_w, limit_h = max_long, max_short
    elif safe_h > safe_w:
        limit_w, limit_h = max_short, max_long
    else:
        limit_w, limit_h = max_short, max_short

    scale = min(1.0, limit_w / safe_w, limit_h / safe_h)
    target_w = min(limit_w, snap_to_stride(round(safe_w * scale), 16))
    target_h = min(limit_h, snap_to_stride(round(safe_h * scale), 16))
    return (target_w, target_h)


def compute_fallback_suggestion(tier: str, width: int, height: int) -> dict[str, Any]:
    """Compute the next safer tier, resolution, and offload profile after CUDA OOM."""
    if tier in {"tier_pro_24g", "tier_std_16g"}:
        target_w, target_h = _scale_dimensions_for_ceiling(
            width,
            height,
            max_long=832,
            max_short=480,
        )
        return {
            "tier_profile": "tier_mid_12g",
            "width": target_w,
            "height": target_h,
            "tiled_vae_decode": True,
            "quantization": "Q5_K_M",
            "quality_mode": "fast_draft",
            "duration_sec": 5,
            "label": "Retry at 480p (12 GB GGUF + Tiled VAE)",
            "reason": "Reduced resolution to 480p ceiling with GGUF weights and tiled VAE decode.",
        }

    if tier == "tier_mid_12g":
        target_w, target_h = _scale_dimensions_for_ceiling(
            width,
            height,
            max_long=832,
            max_short=480,
        )
        return {
            "tier_profile": "tier_low_8g",
            "width": target_w,
            "height": target_h,
            "tiled_vae_decode": True,
            "quantization": "Q4_K_M",
            "quality_mode": "fast_draft",
            "duration_sec": 3,
            "label": "Retry at 480p 3s (8 GB Q4 + Block Swap)",
            "reason": (
                "Switched to Q4_K_M quantization, aggressive block swap, tiled VAE decode, "
                "and 3-second clip length."
            ),
        }

    reduced_w = max(256, snap_to_stride(round(max(256, width) * 0.75), 16))
    reduced_h = max(256, snap_to_stride(round(max(256, height) * 0.75), 16))
    return {
        "tier_profile": "tier_low_8g",
        "width": reduced_w,
        "height": reduced_h,
        "tiled_vae_decode": True,
        "quantization": "Q4_K_M",
        "quality_mode": "fast_draft",
        "duration_sec": 3,
        "label": f"Retry at {reduced_w}x{reduced_h} 3s (Low-VRAM Safe Mode)",
        "reason": "Reduced canvas dimensions and clip length for tight 8 GB VRAM headroom.",
    }


def _resolve_step_count(profile: _TierExecutionProfile, quality_mode: str) -> int:
    if quality_mode == "high":
        return profile.high_steps
    if quality_mode == "standard":
        return profile.standard_steps
    return profile.draft_steps


def _as_int(value: Any, default: int) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _subdict(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    raw = mapping.get(key)
    return raw if isinstance(raw, dict) else {}


def _resolve_audio_mode(params: dict[str, Any], engine_backend: str) -> str:
    if engine_backend == S2V_BACKEND:
        return "off"
    raw_mode = params.get("audio_mode")
    if isinstance(raw_mode, str):
        cleaned = raw_mode.strip().lower()
        if cleaned in VALID_AUDIO_MODES and cleaned != "off":
            return cleaned
    if bool(params.get("enable_audio", False)):
        return "ltx_native" if engine_backend == LTX_BACKEND else "mmaudio"
    return "off"


def compile_basic_graph(
    *,
    shot: dict[str, Any],
    preset: dict[str, Any],
    tier: str,
    seed: int,
    start_frame_name: str | None,
    source_video_filename: str | None = None,
    end_frame_name: str | None = None,
    dialogue_audio_name: str | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Compile shot controls, camera preset, and hardware tier into an engine graph."""
    params = _extract_shot_params(shot)
    profile = _TIER_PROFILES.get(tier, _TIER_PROFILES["tier_low_8g"])

    defaults = _subdict(preset, "defaults")
    lora_spec = _subdict(preset, "lora")
    directives = _subdict(preset, "prompt_directives")

    aspect_ratio = str(params.get("aspect_ratio") or "16:9")
    raw_output_res = params.get("output_resolution")
    output_resolution = (
        raw_output_res.strip().lower()
        if isinstance(raw_output_res, str) and raw_output_res.strip()
        else None
    )
    raw_upscale_engine = params.get("upscale_engine")
    upscale_engine = (
        raw_upscale_engine.strip().lower()
        if isinstance(raw_upscale_engine, str) and raw_upscale_engine.strip()
        else "seedvr2_3b"
    )
    effective_dim_tier = "tier_low_8g" if output_resolution == "480p" else tier
    tier_w, tier_h = resolve_dimensions(aspect_ratio, effective_dim_tier)
    raw_width = params.get("width")
    raw_height = params.get("height")
    if (
        isinstance(raw_width, int)
        and not isinstance(raw_width, bool)
        and isinstance(raw_height, int)
        and not isinstance(raw_height, bool)
        and raw_width > 0
        and raw_height > 0
    ):
        width = snap_to_stride(raw_width, 16)
        height = snap_to_stride(raw_height, 16)
    else:
        width = tier_w
        height = tier_h

    default_duration = _as_int(defaults.get("duration_sec"), 5)
    duration_sec = max(1, _as_int(params.get("duration_sec"), default_duration))
    fps = max(8, min(60, _as_int(params.get("fps"), 16)))
    raw_frame_override = params.get("frame_count")
    if (
        isinstance(raw_frame_override, int)
        and not isinstance(raw_frame_override, bool)
        and raw_frame_override > 0
    ):
        raw_frames = raw_frame_override
    else:
        raw_frames = duration_sec * fps + 1
    frame_count = clamp_wan_frame_count(raw_frames)

    quality_mode = str(params.get("quality_mode") or "fast_draft")
    speed_curve = str(params.get("speed_curve") or defaults.get("speed_curve") or "ease_in_out")
    default_lens = _as_int(defaults.get("lens_mm"), 35)
    lens_mm = _as_int(params.get("lens_mm"), default_lens)
    engine_backend = str(params.get("engine_backend") or "wan22_i2v")
    audio_mode = _resolve_audio_mode(params, engine_backend)
    enable_audio = audio_mode != "off"
    upscale_2x = bool(params.get("upscale_2x", False))
    interpolate_fps = _as_int(params.get("interpolate_fps"), 0)
    raw_source_video_asset_id = params.get("source_video_asset_id")
    source_video_asset_id = (
        raw_source_video_asset_id.strip()
        if isinstance(raw_source_video_asset_id, str) and raw_source_video_asset_id.strip()
        else None
    )
    steps = _resolve_step_count(profile, quality_mode)
    use_distill_lora = profile.always_distill or quality_mode == "fast_draft"
    cfg = 1.0 if use_distill_lora else 5.0

    # Decode-only tiled VAE prevents end-of-sample VRAM spikes on GPUs below 24 GB.
    tiled_vae_decode = tier != HIGH_VRAM_TIER
    tiled_vae_encode = False

    min_strength = _as_float(lora_spec.get("min_strength"), 0.30)
    max_strength = max(min_strength, _as_float(lora_spec.get("max_strength"), 1.30))
    default_strength = _as_float(lora_spec.get("default_strength"), 0.85)
    requested_strength = _as_float(params.get("motion_intensity"), default_strength)
    clamped_strength = round(max(min_strength, min(max_strength, requested_strength)), 4)

    preset_id = str(preset.get("id") or shot.get("preset_id") or "dolly_push_in")
    lora_name = str(
        lora_spec.get("filename") or lora_spec.get("model_id") or f"{preset_id}.safetensors"
    )

    prefix = str(directives.get("prefix") or "").strip()
    suffix = str(directives.get("suffix") or "").strip()
    subject_prompt = str(shot.get("prompt") or "").strip()
    prompt_parts = [part for part in (prefix, subject_prompt, f"{lens_mm}mm lens", suffix) if part]
    compiled_prompt = ", ".join(prompt_parts)
    negative_prompt = (
        str(shot.get("negative_prompt") or "").strip()
        or "blurry, distorted, jittery camera, artifacts, low quality"
    )
    simulate_oom = bool(params.get("simulate_oom", False))

    loader_inputs: dict[str, Any] = {"unet_name": profile.default_model}
    if profile.loader_class == "UNETLoader":
        loader_inputs["weight_dtype"] = "default"

    model_ref: list[Any] = ["2", 0]
    graph: dict[str, Any] = {
        "1": {
            "class_type": profile.loader_class,
            "inputs": loader_inputs,
        },
        "2": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": lora_name,
                "strength_model": clamped_strength,
            },
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "type": "wan",
                "device": "cpu" if profile.cpu_text_encoder else "default",
            },
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["3", 0],
                "text": compiled_prompt,
            },
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["3", 0],
                "text": negative_prompt,
            },
        },
        "6": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": "wan_2.1_vae.safetensors",
            },
        },
    }

    if start_frame_name is not None:
        graph["7"] = {
            "class_type": "LoadImage",
            "inputs": {
                "image": start_frame_name,
            },
        }
        graph["8"] = {
            "class_type": "WanImageToVideo",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["5", 0],
                "vae": ["6", 0],
                "start_image": ["7", 0],
                "width": width,
                "height": height,
                "length": frame_count,
                "batch_size": 1,
            },
        }
        positive_ref: list[Any] = ["8", 0]
        negative_ref: list[Any] = ["8", 1]
        latent_ref: list[Any] = ["8", 2]
    else:
        graph["8"] = {
            "class_type": "EmptyHunyuanLatentVideo",
            "inputs": {
                "width": width,
                "height": height,
                "length": frame_count,
                "batch_size": 1,
            },
        }
        positive_ref = ["4", 0]
        negative_ref = ["5", 0]
        latent_ref = ["8", 0]

    graph["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": positive_ref,
            "negative": negative_ref,
            "latent_image": latent_ref,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    }

    if tiled_vae_decode:
        graph["10"] = {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["9", 0],
                "vae": ["6", 0],
                "tile_size": 256,
                "overlap": 64,
                "temporal_size": 16,
                "temporal_overlap": 4,
            },
        }
    else:
        graph["10"] = {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["9", 0],
                "vae": ["6", 0],
            },
        }

    graph["11"] = {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": ["10", 0],
            "frame_rate": fps,
            "loop_count": 0,
            "filename_prefix": "rigslate_take",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 19,
            "save_metadata": True,
            "pingpong": False,
            "save_output": True,
        },
    }

    graph["_meta"] = {
        "compiler_version": "1.0",
        "tier_profile": tier,
        "preset_id": preset_id,
        "engine_backend": engine_backend,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "fps": fps,
        "steps": steps,
        "seed": seed,
        "tiled_vae_decode": tiled_vae_decode,
        "tiled_vae_encode": tiled_vae_encode,
        "lora_name": lora_name,
        "lora_strength": clamped_strength,
        "block_swap_blocks": profile.block_swap_blocks,
        "teacache_enabled": profile.teacache,
        "use_distill_lora": use_distill_lora,
        "start_frame": start_frame_name,
        "end_frame": end_frame_name,
        "dialogue_audio": dialogue_audio_name,
        "simulate_oom": simulate_oom,
    }
    if engine_backend == S2V_BACKEND:
        graph["_meta"]["job_kind"] = "wan22_s2v"
        graph["_meta"]["has_native_audio"] = True
        graph["_meta"]["enable_audio"] = True
    elif engine_backend == "wan22_i2v" and end_frame_name is not None:
        graph["_meta"]["job_kind"] = "wan22_flf2v"
        graph["_meta"]["flf2v_enabled"] = True

    canonical_payload = json.dumps(
        graph,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    workflow_hash = hashlib.sha256(canonical_payload).hexdigest()

    resolved_params: dict[str, Any] = {
        "aspect_ratio": aspect_ratio,
        "width": width,
        "height": height,
        "fps": fps,
        "duration_sec": duration_sec,
        "frame_count": frame_count,
        "steps": steps,
        "cfg": cfg,
        "seed": seed,
        "quality_mode": quality_mode,
        "speed_curve": speed_curve,
        "lens_mm": lens_mm,
        "engine_backend": engine_backend,
        "audio_mode": audio_mode,
        "enable_audio": enable_audio,
        "output_resolution": output_resolution,
        "upscale_engine": upscale_engine,
        "upscale_2x": upscale_2x,
        "interpolate_fps": interpolate_fps,
        "tier_profile": tier,
        "quantization": profile.quantization,
        "tiled_vae_decode": tiled_vae_decode,
        "tiled_vae_encode": tiled_vae_encode,
        "cpu_text_encoder": profile.cpu_text_encoder,
        "block_swap_blocks": profile.block_swap_blocks,
        "teacache_enabled": profile.teacache,
        "use_distill_lora": use_distill_lora,
        "preset_id": preset_id,
        "lora_name": lora_name,
        "lora_strength": clamped_strength,
        "requested_motion_intensity": requested_strength,
        "compiled_prompt": compiled_prompt,
        "negative_prompt": negative_prompt,
        "start_frame_name": start_frame_name,
        "simulate_oom": simulate_oom,
    }
    if engine_backend in TRAJECTORY_BACKENDS:
        resolved_params["trajectory_frames"] = frame_count
    if engine_backend == RECAMMASTER_BACKEND:
        if source_video_asset_id is not None:
            resolved_params["source_video_asset_id"] = source_video_asset_id
        if source_video_filename is not None:
            resolved_params["source_video_filename"] = source_video_filename
    if engine_backend == S2V_BACKEND:
        resolved_params["s2v_enabled"] = True
        resolved_params["enable_audio"] = True
        if dialogue_audio_name is not None:
            resolved_params["dialogue_audio_name"] = dialogue_audio_name
    elif engine_backend == "wan22_i2v" and end_frame_name is not None:
        resolved_params["flf2v_enabled"] = True
        resolved_params["end_frame_name"] = end_frame_name

    return graph, workflow_hash, resolved_params


def _resolve_models_dir_sync(config: AppConfig) -> Path:
    if config.config_file_path.is_file():
        try:
            raw_settings = json.loads(config.config_file_path.read_text(encoding="utf-8"))
            if isinstance(raw_settings, dict):
                persisted_models = raw_settings.get("models_dir")
                if isinstance(persisted_models, str) and persisted_models.strip():
                    return Path(persisted_models.strip()).resolve()
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return config.resolved_models_dir.resolve()


def _prepare_audio_dir_sync(project_root: Path) -> Path:
    audio_dir = assert_within_root(project_root / "inputs" / "audio", project_root)
    audio_dir.mkdir(parents=True, exist_ok=True)
    return audio_dir


def _is_acestep_installed_sync(models_dir: Path, home_dir: Path) -> bool:
    candidates = [
        models_dir / "checkpoints" / ACESTEP15_FILENAME,
        home_dir / "engine" / "ComfyUI" / "models" / "checkpoints" / ACESTEP15_FILENAME,
    ]
    return any(path.is_file() for path in candidates)


def _parse_keyscale_frequencies(keyscale: str) -> list[float]:
    tokens = keyscale.strip().lower().split()
    note_token = tokens[0] if tokens else "d"
    semitone = _KEY_ROOT_SEMITONES.get(note_token, 2)
    is_major = any(tok in {"major", "maj"} for tok in tokens[1:])
    root_hz = 65.40639132514966 * (2.0 ** (semitone / 12.0))
    intervals = (0, 4, 7, 12, 14) if is_major else (0, 3, 7, 12, 14)
    return [root_hz * (2.0 ** (semi / 12.0)) for semi in intervals]


def _synthesize_mock_music_pad_wav_sync(
    dest_wav: Path,
    *,
    prompt: str,
    duration_sec: float,
    bpm: int,
    keyscale: str,
    seed: int,
) -> Path:
    """Deterministically synthesize a 48 kHz stereo cinema-pad WAV near -20 dBFS."""
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_wav.with_name(f".{dest_wav.name}.{uuid.uuid4().hex[:8]}.tmp")

    num_frames = max(1, round(duration_sec * _MUSIC_SAMPLE_RATE))
    t = np.arange(num_frames, dtype=np.float64) / float(_MUSIC_SAMPLE_RATE)

    digest = hashlib.sha256(f"{prompt}|{bpm}|{keyscale}|{seed}".encode()).digest()
    base_phase = (int.from_bytes(digest[:4], "big") / float(2**32)) * (2.0 * math.pi)
    lfo_phase = (int.from_bytes(digest[4:8], "big") / float(2**32)) * (2.0 * math.pi)

    freqs = _parse_keyscale_frequencies(keyscale)
    weights = (0.42, 0.24, 0.30, 0.20, 0.12)
    detune_hz = (0.18, -0.25, 0.32, -0.40, 0.28)

    left = np.zeros(num_frames, dtype=np.float64)
    right = np.zeros(num_frames, dtype=np.float64)

    for idx, (freq, weight, detune) in enumerate(zip(freqs, weights, detune_hz, strict=True)):
        voice_phase = base_phase + idx * 0.73
        left += weight * np.sin(2.0 * math.pi * (freq + detune) * t + voice_phase)
        right += weight * np.sin(2.0 * math.pi * (freq - detune) * t + voice_phase + 0.35)
        left += (weight * 0.18) * np.sin(2.0 * math.pi * (freq * 2.0) * t + voice_phase * 0.5)
        right += (weight * 0.18) * np.sin(
            2.0 * math.pi * (freq * 2.0 + 0.15) * t + voice_phase * 0.5
        )

    pulse_hz = max(0.15, float(bpm) / 120.0)
    left_env = 0.84 + 0.16 * np.sin(2.0 * math.pi * pulse_hz * t + lfo_phase)
    right_env = 0.84 + 0.16 * np.sin(2.0 * math.pi * pulse_hz * t + lfo_phase + math.pi * 0.5)
    left *= left_env
    right *= right_env

    fade_in_sec = min(0.4, duration_sec * 0.15)
    fade_out_sec = min(0.8, duration_sec * 0.2)
    fade_in_frames = min(num_frames // 2, max(1, round(fade_in_sec * _MUSIC_SAMPLE_RATE)))
    fade_out_frames = min(num_frames // 2, max(1, round(fade_out_sec * _MUSIC_SAMPLE_RATE)))
    fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in_frames)))
    fade_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out_frames)))
    left[:fade_in_frames] *= fade_in
    right[:fade_in_frames] *= fade_in
    left[-fade_out_frames:] *= fade_out
    right[-fade_out_frames:] *= fade_out

    stereo = np.stack((left, right), axis=1)
    rms = float(np.sqrt(np.mean(stereo * stereo)))
    if rms > 1e-9:
        stereo *= _MOCK_MUSIC_TARGET_RMS / rms
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.85:
        stereo *= 0.85 / peak

    pcm = np.clip(np.rint(stereo * 32767.0), -32768.0, 32767.0).astype("<i2")

    try:
        with wave.open(str(tmp_path), "wb") as wav_out:
            wav_out.setnchannels(_MUSIC_CHANNELS)
            wav_out.setsampwidth(_MUSIC_SAMPLE_WIDTH_BYTES)
            wav_out.setframerate(_MUSIC_SAMPLE_RATE)
            wav_out.writeframes(pcm.tobytes())
        os.replace(tmp_path, dest_wav)
    except BaseException:
        _unlink_if_exists_sync(tmp_path)
        raise

    return dest_wav


async def _convert_audio_to_stereo_wav_atomic(src_path: Path, dest_wav: Path) -> Path:
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        if src_path.suffix.lower() == ".wav":
            await asyncio.to_thread(os.replace, src_path, dest_wav)
            return dest_wav
        raise AudioSynthesisError(
            "FFmpeg binary is required to convert synthesized music audio to 48 kHz stereo WAV."
        )

    tmp_wav = dest_wav.with_name(f".{dest_wav.stem}.{uuid.uuid4().hex[:8]}.tmp.wav")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-vn",
        "-ar",
        str(_MUSIC_SAMPLE_RATE),
        "-ac",
        str(_MUSIC_CHANNELS),
        "-c:a",
        "pcm_s16le",
        str(tmp_wav),
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr_bytes = await proc.communicate()
        tmp_exists = await asyncio.to_thread(_is_file_sync, tmp_wav)
        if proc.returncode != 0 or not tmp_exists:
            stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise AudioSynthesisError(
                f"FFmpeg audio conversion to 48 kHz stereo WAV failed (exit {proc.returncode}).",
                diagnostic_detail=stderr_text or None,
            )
        await asyncio.to_thread(os.replace, tmp_wav, dest_wav)
        return dest_wav
    except BaseException:
        await asyncio.to_thread(_unlink_if_exists_sync, tmp_wav)
        raise


def _check_disk_space_sync(target_dir: Path, min_free_bytes: int) -> None:
    usage = shutil.disk_usage(target_dir)
    if usage.free < min_free_bytes:
        if min_free_bytes >= 1024**3:
            limit_desc = f"{min_free_bytes // (1024**3)} GB"
        else:
            limit_desc = f"{max(1, min_free_bytes // (1024**2))} MB"
        raise DiskLowError(
            f"Less than {limit_desc} free on project drive. Free space or change storage path.",
            diagnostic_detail=(
                f"free_bytes={usage.free}, required_bytes={min_free_bytes}, path={target_dir}"
            ),
        )


def _unlink_if_exists_sync(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Failed to delete temporary file", extra={"path": str(path)})


def _stat_size_sync(path: Path) -> int:
    return path.stat().st_size


def _resolve_contained_existing_file_sync(project_root: Path, rel_path: str) -> tuple[Path, bool]:
    resolved = assert_within_root(project_root / rel_path, project_root)
    return resolved, resolved.is_file()


def _is_ltx_camera_lora_installed_sync(config: AppConfig) -> bool:
    candidate_roots: list[Path] = [config.resolved_models_dir]
    if config.config_file_path.is_file():
        try:
            raw_settings = json.loads(config.config_file_path.read_text(encoding="utf-8"))
            if isinstance(raw_settings, dict):
                persisted_models = raw_settings.get("models_dir")
                if isinstance(persisted_models, str) and persisted_models.strip():
                    candidate_roots.append(Path(persisted_models.strip()))
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    candidate_roots.append(config.home_dir / "engine" / "ComfyUI" / "models")

    seen: set[Path] = set()
    for root in candidate_roots:
        resolved_root = root.resolve()
        if resolved_root in seen:
            continue
        seen.add(resolved_root)
        lora_path = resolved_root / "loras" / LTX_CAMERA_LORA_FILENAME
        if lora_path.is_file():
            return True
    return False


def _comfyui_object_info_has_lora(object_info: dict[str, Any], filename: str) -> bool:
    node_info = object_info.get("LoraLoaderModelOnly")
    if not isinstance(node_info, dict):
        return False
    input_spec = node_info.get("input")
    if not isinstance(input_spec, dict):
        return False
    required = input_spec.get("required")
    if not isinstance(required, dict):
        return False
    lora_spec = required.get("lora_name")
    if not isinstance(lora_spec, list) or not lora_spec:
        return False
    choices = lora_spec[0]
    if not isinstance(choices, list):
        return False
    target = filename.lower()
    for item in choices:
        if not isinstance(item, str):
            continue
        normalized = item.replace("\\", "/").lower()
        if normalized == target or normalized.endswith(f"/{target}"):
            return True
    return False


class RenderQueueWorker:
    """Single-GPU serial job worker coordinating engine execution and postprocessing."""

    def __init__(
        self,
        *,
        repo: Repository,
        adapter: InferenceAdapter,
        hub: EventHub,
        config: AppConfig,
        preset_lookup: Callable[[str], dict[str, Any] | None],
        compiler: WorkflowCompiler | None = None,
        min_disk_free_bytes: int = DEFAULT_MIN_DISK_FREE_BYTES,
    ) -> None:
        self.repo = repo
        self.adapter = adapter
        self.hub = hub
        self.config = config
        self._preset_lookup = preset_lookup
        self.compiler = compiler
        self._min_disk_free_bytes = min_disk_free_bytes
        self._wakeup = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._state_lock = asyncio.Lock()
        self._gpu_lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._startup_task: asyncio.Task[None] | None = None
        self._active_take_id: str | None = None
        self._active_film_job_id: str | None = None
        self._last_model_signature: str | None = None
        self._eviction_count: int = 0
        self._completed_jobs_count: int = 0
        self._cancelled_take_ids: set[str] = set()
        self._cancel_notified: set[str] = set()
        self.last_reconciled_take_ids: list[str] = []
        self.last_reconciled_film_job_ids: list[str] = []

    @property
    def gpu_lock(self) -> asyncio.Lock:
        """Return the single-GPU execution lock shared with auxiliary GPU endpoints."""
        return self._gpu_lock

    def mark_vram_evicted(self) -> None:
        """Reset cached model signature and record an external VRAM flush."""
        self._last_model_signature = None
        self._eviction_count += 1

    def get_vram_guard_stats(self) -> dict[str, Any]:
        """Return single-GPU eviction and job completion telemetry counters."""
        return {
            "eviction_count": self._eviction_count,
            "completed_jobs_count": self._completed_jobs_count,
            "last_model_signature": self._last_model_signature,
        }

    async def _resolve_ltx_camera_lora_enabled(self, params: dict[str, Any]) -> bool:
        """Check whether the optional LTX-2.3 camera controls LoRA should be wired."""
        if not bool(params.get("use_ltx_camera_lora", True)):
            return False
        if self.adapter.engine_id == "mock":
            return True
        if await asyncio.to_thread(_is_ltx_camera_lora_installed_sync, self.config):
            return True
        if isinstance(self.adapter, ComfyUIAdapter):
            try:
                object_info = await self.adapter.get_object_info()
                if _comfyui_object_info_has_lora(object_info, LTX_CAMERA_LORA_FILENAME):
                    return True
            except (RigSlateError, OSError, RuntimeError):
                logger.debug("Unable to inspect ComfyUI /object_info for LTX camera LoRA.")
        logger.info(
            "Optional LTX-2.3 camera controls LoRA is not installed locally; "
            "continuing with base LTX-2.3 graph.",
            extra={"lora_filename": LTX_CAMERA_LORA_FILENAME},
        )
        return False

    async def execute_start_frame_generation(
        self,
        *,
        project: dict[str, Any],
        prompt: str,
        negative_prompt: str = "",
        aspect_ratio: str = "16:9",
        tier: HardwareTierId = "tier_mid_12g",
        seed: int = 0,
        character_ref_paths: list[Path] | None = None,
        identity_weight: float = 0.75,
        model_preference: str = "auto",
        visual_style: VisualStyle = "custom_raw",
        subtle_film_grain: bool = False,
        simulate_oom: bool = False,
    ) -> dict[str, Any]:
        """Generate a start frame under the single-GPU lock with VRAM eviction protection."""
        typed_tier = _coerce_tier(tier)
        ref_paths = list(character_ref_paths) if character_ref_paths is not None else []
        project_id = str(project.get("id") or "")
        project_root = Path(str(project["root_dir"]))

        # Serialize all GPU workloads so start-frame models never overlap with Wan 2.2 I2V.
        async with self._gpu_lock:
            await ensure_project_dirs(project_root)
            await asyncio.to_thread(
                _check_disk_space_sync,
                project_root,
                self._min_disk_free_bytes,
            )

            uploaded_ref_filenames: list[str] = []
            for ref_path in ref_paths:
                uploaded_name = await self.adapter.upload_image(ref_path)
                uploaded_ref_filenames.append(uploaded_name)

            compiler = self.compiler
            if compiler is None:
                raise RigSlateError(
                    "Workflow compiler is not configured for start-frame generation.",
                    error_code="START_FRAME_COMPILER_UNAVAILABLE",
                    status_code=500,
                )

            typed_preference = _coerce_start_frame_preference(model_preference)
            compiled = compiler.compile_start_frame(
                prompt=prompt,
                negative_prompt=negative_prompt,
                aspect_ratio=aspect_ratio,
                tier=typed_tier,
                seed=seed,
                character_ref_filenames=uploaded_ref_filenames or None,
                identity_weight=identity_weight,
                model_preference=typed_preference,
                visual_style=visual_style,
                subtle_film_grain=subtle_film_grain,
            )

            if simulate_oom:
                raw_meta = compiled.graph.setdefault("_meta", {})
                if isinstance(raw_meta, dict):
                    raw_meta["simulate_oom"] = True
                else:
                    compiled.graph["_meta"] = {"simulate_oom": True}

            evicted_previous_models = False
            if (
                self._last_model_signature is not None
                and self._last_model_signature != compiled.model_signature
            ):
                try:
                    await self.adapter.free_memory(unload_models=True)
                    self._eviction_count += 1
                    self._last_model_signature = None
                    evicted_previous_models = True
                except (RigSlateError, RuntimeError, OSError):
                    logger.warning(
                        "Failed to flush VRAM before switching to start-frame model",
                        extra={"project_id": project_id},
                    )

            asset_id = f"asset_{uuid.uuid4().hex[:12]}"
            output_ref: OutputRef | None = None
            oom_message: str | None = None
            engine_error_code: str | None = None
            engine_error_message: str | None = None

            try:
                prompt_id = await self.adapter.submit(
                    compiled.graph,
                    client_id=f"rigslate-sf-{asset_id}",
                )
                async for event in self.adapter.stream_events(prompt_id):
                    if event.kind == "completed":
                        output_ref = event.output_ref
                        break
                    if event.kind == "error":
                        msg = event.error_message or "Inference engine reported an error."
                        if event.error_code == "CUDA_OOM" or "out of memory" in msg.lower():
                            oom_message = msg
                            break
                        engine_error_code = event.error_code or "ENGINE_ERROR"
                        engine_error_message = msg
                        break
            except CudaOutOfMemoryError as exc:
                oom_message = exc.message

            if oom_message is not None:
                try:
                    await self.adapter.free_memory(unload_models=True)
                    self._eviction_count += 1
                    self._last_model_signature = None
                except (RigSlateError, RuntimeError, OSError):
                    logger.warning(
                        "Failed to flush VRAM after start-frame CUDA OOM",
                        extra={"project_id": project_id, "asset_id": asset_id},
                    )
                fallback_w, fallback_h = resolve_dimensions(aspect_ratio, "tier_low_8g")
                raise CudaOutOfMemoryError(
                    oom_message,
                    primary_action="Retry with SDXL Turbo (Low-VRAM Tier)",
                    suggested_fallback={
                        "tier_profile": "tier_low_8g",
                        "next_tier": "tier_low_8g",
                        "model_preference": "sdxl_turbo",
                        "width": fallback_w,
                        "height": fallback_h,
                        "label": "Retry with SDXL Turbo (8 GB Low-VRAM Tier)",
                        "reason": (
                            "Switched start-frame generation to sdxl_turbo on tier_low_8g "
                            "after flushing GPU VRAM."
                        ),
                    },
                )

            if engine_error_code is not None:
                raise RigSlateError(
                    engine_error_message or "Start-frame generation failed.",
                    error_code=engine_error_code,
                    status_code=500,
                )

            if output_ref is None:
                raise RigSlateError(
                    "Inference engine completed without returning a start-frame image.",
                    error_code="ENGINE_NO_OUTPUT",
                    status_code=500,
                )

            rel_path = f"inputs/frames/{asset_id}_generated.png"
            target_path = await asyncio.to_thread(
                assert_within_root,
                project_root / rel_path,
                project_root,
            )
            await self.adapter.fetch_output(output_ref, target_path)

            self._last_model_signature = compiled.model_signature
            self._completed_jobs_count += 1

            # Proactively release start-frame weights on 8 GB and 12 GB GPUs so the next
            # Wan 2.2 I2V render starts with full VRAM headroom.
            if typed_tier in LOW_VRAM_PROACTIVE_EVICT_TIERS:
                try:
                    await self.adapter.free_memory(unload_models=True)
                    self._eviction_count += 1
                    self._last_model_signature = None
                except (RigSlateError, RuntimeError, OSError):
                    logger.warning(
                        "Failed to proactively flush VRAM after start-frame generation",
                        extra={"project_id": project_id, "asset_id": asset_id},
                    )

            resolved_params = dict(compiled.resolved_params)
            raw_model_used = (
                resolved_params.get("model_used")
                or resolved_params.get("model_family")
                or resolved_params.get("base_model_id")
                or resolved_params.get("model_id")
                or resolved_params.get("model")
                or (compiled.required_model_ids[0] if compiled.required_model_ids else None)
                or compiled.template_name
            )

            return {
                "asset_id": asset_id,
                "output_path": target_path,
                "rel_path": rel_path,
                "model_used": str(raw_model_used),
                "tier_profile": typed_tier,
                "seed": seed,
                "workflow_hash": compiled.workflow_hash,
                "resolved_params": resolved_params,
                "evicted_previous_models": evicted_previous_models,
            }

    async def _reconcile_and_start_loop(self) -> None:
        try:
            self.last_reconciled_take_ids = await self.repo.reconcile_interrupted_takes()
            self.last_reconciled_film_job_ids = await self.repo.reconcile_interrupted_film_jobs()
            if self.last_reconciled_take_ids or self.last_reconciled_film_job_ids:
                logger.info(
                    "Crash recovery reconciled %d interrupted take(s) and %d interrupted "
                    "film job(s) back to queued state.",
                    len(self.last_reconciled_take_ids),
                    len(self.last_reconciled_film_job_ids),
                    extra={
                        "reconciled_take_ids": list(self.last_reconciled_take_ids),
                        "reconciled_film_job_ids": list(self.last_reconciled_film_job_ids),
                    },
                )
                for recovered_take_id in self.last_reconciled_take_ids:
                    await self.hub.broadcast(
                        "job.state_changed",
                        {
                            "take_id": recovered_take_id,
                            "status": "queued",
                            "crash_recovered": True,
                        },
                    )
                if self.last_reconciled_film_job_ids:
                    await self.hub.broadcast(
                        "film.recovered",
                        {
                            "film_job_ids": list(self.last_reconciled_film_job_ids),
                            "status": "queued",
                        },
                    )

            if not self._stop_event.is_set() and (self._task is None or self._task.done()):
                self._task = asyncio.create_task(
                    self._run_loop(),
                    name="rigslate-render-queue-worker",
                )
                self._wakeup.set()
        finally:
            if self._startup_task is asyncio.current_task():
                self._startup_task = None

    def start(self) -> asyncio.Future[None]:
        if self._startup_task is not None and not self._startup_task.done():
            return self._startup_task
        if self._task is not None and not self._task.done():
            done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            done.set_result(None)
            return done
        self._stop_event.clear()
        self._startup_task = asyncio.create_task(
            self._reconcile_and_start_loop(),
            name="rigslate-render-queue-worker-startup",
        )
        return self._startup_task

    def notify(self) -> None:
        self._wakeup.set()

    async def stop(self) -> None:
        self._stop_event.set()
        self._wakeup.set()
        startup_task = self._startup_task
        self._startup_task = None
        if startup_task is not None:
            try:
                async with asyncio.timeout(2.0):
                    await startup_task
            except TimeoutError:
                startup_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await startup_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug(
                    "Worker startup reconciliation task exited with error during stop",
                    exc_info=True,
                )

        task = self._task
        self._task = None
        if task is None:
            return

        if self._active_take_id is not None:
            try:
                await self.adapter.interrupt()
            except (RigSlateError, RuntimeError, OSError):
                logger.debug(
                    "Interrupt during worker stop failed",
                    extra={"take_id": self._active_take_id},
                )

        try:
            async with asyncio.timeout(2.0):
                await task
        except TimeoutError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        except asyncio.CancelledError:
            pass

    async def cancel_take(self, take_id: str) -> dict[str, Any]:
        should_interrupt = False
        should_broadcast = False

        async with self._state_lock:
            take = await self.repo.get_take(take_id)
            status = str(take["status"])

            if status == "cancelled":
                return take
            if status in {"completed", "failed"}:
                raise ConflictError(
                    f"Take '{take_id}' is already {status} and cannot be cancelled."
                )

            if status == "queued":
                updated = await self.repo.update_take(
                    take_id,
                    {
                        "status": "cancelled",
                        "completed_at": _utc_now_iso(),
                    },
                )
                should_broadcast = True
            elif status in ACTIVE_TAKE_STATUSES or self._active_take_id == take_id:
                self._cancelled_take_ids.add(take_id)
                self._cancel_notified.add(take_id)
                updated = await self.repo.update_take(
                    take_id,
                    {
                        "status": "cancelled",
                        "completed_at": _utc_now_iso(),
                    },
                )
                should_interrupt = True
                should_broadcast = True
            else:
                raise ConflictError(f"Take '{take_id}' in state '{status}' cannot be cancelled.")

        if should_interrupt:
            try:
                await self.adapter.interrupt()
            except (RigSlateError, RuntimeError, OSError):
                logger.warning(
                    "Adapter interrupt raised during take cancellation",
                    extra={"take_id": take_id},
                )

        if should_broadcast:
            await self.hub.broadcast(
                "job.state_changed",
                {"take_id": take_id, "status": "cancelled"},
            )

        return updated

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wakeup.clear()
            claimed: dict[str, Any] | None = None

            async with self._state_lock:
                if not self._stop_event.is_set():
                    try:
                        claimed = await self.repo.claim_next_queued_take()
                    except (RigSlateError, OSError, RuntimeError):
                        logger.exception("Failed to claim next queued take from repository")
                        claimed = None
                    if claimed is not None:
                        self._active_take_id = str(claimed["id"])

            if claimed is None:
                if self._stop_event.is_set():
                    break
                queued_film_job: dict[str, Any] | None = None
                try:
                    resumable_jobs = await self.repo.list_resumable_film_jobs()
                except (RigSlateError, OSError, RuntimeError):
                    logger.exception("Failed to list resumable film jobs from repository")
                    resumable_jobs = []
                for candidate_job in resumable_jobs:
                    if str(candidate_job.get("status") or "") == "queued":
                        queued_film_job = candidate_job
                        break

                if queued_film_job is not None:
                    film_id = str(queued_film_job["id"])
                    async with self._state_lock:
                        self._active_film_job_id = film_id
                    try:
                        await self._process_film_job(queued_film_job)
                    finally:
                        async with self._state_lock:
                            if self._active_film_job_id == film_id:
                                self._active_film_job_id = None
                    continue

                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(1.0):
                        await self._wakeup.wait()
                continue

            take_id = str(claimed["id"])
            try:
                await self._process_take(claimed)
            finally:
                async with self._state_lock:
                    if self._active_take_id == take_id:
                        self._active_take_id = None
                    self._cancelled_take_ids.discard(take_id)
                    self._cancel_notified.discard(take_id)

    def _is_cancelled(self, take_id: str) -> bool:
        return take_id in self._cancelled_take_ids

    async def _finalize_cancelled(self, take_id: str, start_monotonic: float) -> None:
        should_broadcast = False
        elapsed_ms = round((time.monotonic() - start_monotonic) * 1000.0)
        async with self._state_lock:
            self._cancelled_take_ids.add(take_id)
            await self.repo.update_take(
                take_id,
                {
                    "status": "cancelled",
                    "completed_at": _utc_now_iso(),
                    "render_duration_ms": elapsed_ms,
                },
            )
            if take_id not in self._cancel_notified:
                self._cancel_notified.add(take_id)
                should_broadcast = True

        if should_broadcast:
            await self.hub.broadcast(
                "job.state_changed",
                {"take_id": take_id, "status": "cancelled"},
            )

    async def _handle_oom(
        self,
        *,
        take_id: str,
        tier: str,
        resolved_params: dict[str, Any],
        error_message: str,
        start_monotonic: float,
        peak_vram_mb: int | None,
    ) -> None:
        try:
            await self.adapter.free_memory(unload_models=True)
            self._eviction_count += 1
            self._last_model_signature = None
        except (RigSlateError, RuntimeError, OSError):
            logger.warning(
                "Failed to flush engine VRAM after CUDA OOM",
                extra={"take_id": take_id},
            )

        width = int(resolved_params.get("width", 832))
        height = int(resolved_params.get("height", 480))
        suggested_fallback = compute_oom_fallback(_coerce_tier(tier), width, height)
        updated_params = {**resolved_params, "suggested_fallback": suggested_fallback}
        elapsed_ms = round((time.monotonic() - start_monotonic) * 1000.0)

        await self.repo.update_take(
            take_id,
            {
                "status": "failed",
                "error_code": "CUDA_OOM",
                "error_message": error_message,
                "resolved_params_json": json.dumps(updated_params),
                "completed_at": _utc_now_iso(),
                "render_duration_ms": elapsed_ms,
                "peak_vram_mb": peak_vram_mb,
            },
        )
        await self.hub.broadcast(
            "job.state_changed",
            {
                "take_id": take_id,
                "status": "failed",
                "error_code": "CUDA_OOM",
            },
        )

    async def _mark_failed(
        self,
        *,
        take_id: str,
        error_code: str,
        error_message: str,
        start_monotonic: float,
        peak_vram_mb: int | None = None,
    ) -> None:
        if self._is_cancelled(take_id):
            await self._finalize_cancelled(take_id, start_monotonic)
            return

        elapsed_ms = round((time.monotonic() - start_monotonic) * 1000.0)
        await self.repo.update_take(
            take_id,
            {
                "status": "failed",
                "error_code": error_code,
                "error_message": error_message,
                "completed_at": _utc_now_iso(),
                "render_duration_ms": elapsed_ms,
                "peak_vram_mb": peak_vram_mb,
            },
        )
        await self.hub.broadcast(
            "job.state_changed",
            {
                "take_id": take_id,
                "status": "failed",
                "error_code": error_code,
            },
        )

    async def _process_take(self, take: dict[str, Any]) -> None:
        take_id = str(take["id"])
        start_monotonic = time.monotonic()

        await self.hub.broadcast(
            "job.state_changed",
            {"take_id": take_id, "status": "preparing"},
        )

        # Serialize I2V renders with start-frame generation on the single local GPU.
        async with self._gpu_lock:
            if self._is_cancelled(take_id):
                await self._finalize_cancelled(take_id, start_monotonic)
                return
            await self._execute_take_locked(take, start_monotonic=start_monotonic)

    async def _execute_take_locked(
        self,
        take: dict[str, Any],
        *,
        start_monotonic: float,
    ) -> None:
        take_id = str(take["id"])
        tier = str(take["tier_profile"])
        seed = int(take["seed"])
        initial_resolved_params = _parse_json_dict(take.get("resolved_params_json"))
        resolved_params = dict(initial_resolved_params)
        chain_remaining = min(
            MAX_AUTO_EXTEND_COUNT,
            max(0, _as_int(initial_resolved_params.get("chain_remaining"), 0)),
        )
        peak_vram_mb: int | None = None

        try:
            shot = await self.repo.get_shot(str(take["shot_id"]))
            project = await self.repo.get_project(str(shot["project_id"]))
            project_root = Path(str(project["root_dir"]))

            await ensure_project_dirs(project_root)
            await asyncio.to_thread(
                _check_disk_space_sync,
                project_root,
                self._min_disk_free_bytes,
            )

            preset_id = str(shot["preset_id"])
            preset = self._preset_lookup(preset_id)
            if preset is None:
                raise InvalidPresetError(f"Camera preset '{preset_id}' was not found.")

            shot_params = _extract_shot_params(shot)
            merged_params = dict(shot_params)
            for key, value in resolved_params.items():
                if key in OVERRIDABLE_PARAM_KEYS and value is not None:
                    merged_params[key] = value

            typed_tier = _coerce_tier(tier)
            engine_backend = str(merged_params.get("engine_backend") or "wan22_i2v")
            raw_output_res = merged_params.get("output_resolution")
            output_resolution: str | None = (
                raw_output_res.strip().lower()
                if isinstance(raw_output_res, str) and raw_output_res.strip()
                else None
            )
            if output_resolution is not None and output_resolution not in _VALID_OUTPUT_RESOLUTIONS:
                raise RequestValidationError(
                    f"Unsupported output_resolution value: '{output_resolution}'."
                )
            raw_upscale_engine = merged_params.get("upscale_engine")
            upscale_engine = (
                raw_upscale_engine.strip().lower()
                if isinstance(raw_upscale_engine, str) and raw_upscale_engine.strip()
                else "seedvr2_3b"
            )
            if upscale_engine not in _VALID_UPSCALE_ENGINES:
                raise RequestValidationError(
                    f"Unsupported upscale_engine value: '{upscale_engine}'."
                )
            should_run_seedvr2 = (
                output_resolution in {"1080p", "2k"} and upscale_engine != "realesrgan"
            )
            if (
                should_run_seedvr2
                and output_resolution == "2k"
                and typed_tier in _SEEDVR2_LOW_VRAM_TIERS
            ):
                raise RequestValidationError(
                    "2K (2560x1440) SeedVR2 upscaling requires a 16 GB+ GPU tier "
                    "(tier_std_16g or tier_pro_24g). Select 1080p with seedvr2_3b on "
                    "8 to 12 GB GPUs."
                )
            upscale_2x = bool(merged_params.get("upscale_2x", False))
            interpolate_fps = _as_int(merged_params.get("interpolate_fps"), 0)
            audio_mode = _resolve_audio_mode(merged_params, engine_backend)
            if audio_mode == "ltx_native" and engine_backend != LTX_BACKEND:
                raise RequestValidationError(
                    "LTX native audio mode requires the ltx_i2v engine backend."
                )
            enable_audio = True if engine_backend == S2V_BACKEND else (audio_mode != "off")
            audio_prompt = str(merged_params.get("audio_prompt") or "")
            raw_audio_neg = merged_params.get("audio_negative_prompt")
            audio_negative_prompt = (
                str(raw_audio_neg)
                if isinstance(raw_audio_neg, str)
                else DEFAULT_AUDIO_NEGATIVE_PROMPT
            )
            audio_steps = max(
                8,
                min(50, _as_int(merged_params.get("audio_steps"), DEFAULT_AUDIO_STEPS)),
            )
            audio_cfg = max(
                1.0,
                min(10.0, _as_float(merged_params.get("audio_cfg"), DEFAULT_AUDIO_CFG)),
            )
            auto_extend_count = max(
                0,
                min(MAX_AUTO_EXTEND_COUNT, _as_int(merged_params.get("auto_extend_count"), 0)),
            )

            stage1_params = dict(merged_params)
            stage1_params["audio_mode"] = audio_mode
            stage1_params["enable_audio"] = (
                True if engine_backend == S2V_BACKEND else (audio_mode == "ltx_native")
            )
            effective_shot = {**shot, "params": stage1_params}

            source_video_asset_id: str | None = None
            source_video_filename: str | None = None
            start_frame_name: str | None = None
            end_frame_asset_id: str | None = None
            end_frame_name: str | None = None
            dialogue_audio_asset_id: str | None = None
            dialogue_audio_name: str | None = None
            dialogue_audio_path: Path | None = None
            aligned_temp_path: Path | None = None

            if engine_backend == RECAMMASTER_BACKEND:
                raw_source_video_id = merged_params.get("source_video_asset_id")
                if not isinstance(raw_source_video_id, str) or not raw_source_video_id.strip():
                    raise RequestValidationError(
                        "Re-Camera mode requires a source video clip uploaded to the project."
                    )
                source_video_asset_id = raw_source_video_id.strip()
                source_video_asset = await self.repo.get_asset(
                    source_video_asset_id,
                    project_id=str(project["id"]),
                )
                if str(source_video_asset["kind"]) != "source_video":
                    raise RequestValidationError(
                        f"Asset '{source_video_asset_id}' has kind "
                        f"'{source_video_asset['kind']}', expected 'source_video'."
                    )
                source_video_path, source_exists = await asyncio.to_thread(
                    _resolve_contained_existing_file_sync,
                    project_root,
                    str(source_video_asset["rel_path"]),
                )
                if not source_exists:
                    raise ResourceNotFoundError(
                        f"Source video asset '{source_video_asset_id}' file was not found on disk."
                    )
                source_video_filename = await self.adapter.upload_image(source_video_path)
            else:
                aspect_ratio = str(merged_params.get("aspect_ratio") or "16:9")
                dim_tier = "tier_low_8g" if output_resolution == "480p" else typed_tier
                if engine_backend == S2V_BACKEND:
                    raw_aspect = merged_params.get("aspect_ratio")
                    explicit_s2v_aspect = (
                        str(raw_aspect).strip()
                        if isinstance(raw_aspect, str) and raw_aspect.strip()
                        else None
                    )
                    target_w, target_h = resolve_s2v_dimensions(
                        aspect_ratio=explicit_s2v_aspect,
                        tier=typed_tier,
                        raw_width=merged_params.get("width"),
                        raw_height=merged_params.get("height"),
                    )
                    stride = 16
                else:
                    target_w, target_h = resolve_dimensions(aspect_ratio, dim_tier)
                    stride = 32 if engine_backend == LTX_BACKEND else 16

                start_frame_asset_id = shot.get("start_frame_asset_id")
                if start_frame_asset_id is not None:
                    start_asset = await self.repo.get_asset(
                        str(start_frame_asset_id),
                        project_id=str(project["id"]),
                    )
                    start_frame_path = await asyncio.to_thread(
                        assert_within_root,
                        project_root / str(start_asset["rel_path"]),
                        project_root,
                    )
                    crop_box_raw = merged_params.get("crop_box")
                    crop_box = crop_box_raw if isinstance(crop_box_raw, dict) else None
                    aligned_temp_path = await asyncio.to_thread(
                        assert_within_root,
                        project_root / "inputs" / "frames" / f".{take_id}_aligned.png",
                        project_root,
                    )
                    upload_path = await crop_and_align_image(
                        start_frame_path,
                        aligned_temp_path,
                        aspect_ratio=aspect_ratio,
                        target_width=target_w,
                        target_height=target_h,
                        crop_box=crop_box,
                        stride=stride,
                    )
                    try:
                        start_frame_name = await self.adapter.upload_image(upload_path)
                    finally:
                        await asyncio.to_thread(_unlink_if_exists_sync, aligned_temp_path)

                if engine_backend == S2V_BACKEND:
                    raw_dialogue_id = merged_params.get("dialogue_audio_asset_id")
                    if not isinstance(raw_dialogue_id, str) or not raw_dialogue_id.strip():
                        raise RequestValidationError(
                            "Wan 2.2 S2V talking lip-sync requires a dialogue audio asset."
                        )
                    dialogue_audio_asset_id = raw_dialogue_id.strip()
                    dialogue_asset = await self.repo.get_asset(
                        dialogue_audio_asset_id,
                        project_id=str(project["id"]),
                    )
                    if str(dialogue_asset["kind"]) not in {"voiceover", "music"}:
                        raise RequestValidationError(
                            f"Asset '{dialogue_audio_asset_id}' has kind "
                            f"'{dialogue_asset['kind']}', expected 'voiceover' or 'music'."
                        )
                    dialogue_audio_path, dialogue_exists = await asyncio.to_thread(
                        _resolve_contained_existing_file_sync,
                        project_root,
                        str(dialogue_asset["rel_path"]),
                    )
                    if not dialogue_exists:
                        raise ResourceNotFoundError(
                            f"Dialogue audio asset '{dialogue_audio_asset_id}' "
                            "file was not found on disk."
                        )
                    dialogue_audio_name = await self.adapter.upload_image(dialogue_audio_path)
                else:
                    raw_end_frame_id = shot.get("end_frame_asset_id")
                    if isinstance(raw_end_frame_id, str) and raw_end_frame_id.strip():
                        end_frame_asset_id = raw_end_frame_id.strip()
                        end_asset = await self.repo.get_asset(
                            end_frame_asset_id,
                            project_id=str(project["id"]),
                        )
                        end_frame_path, end_exists = await asyncio.to_thread(
                            _resolve_contained_existing_file_sync,
                            project_root,
                            str(end_asset["rel_path"]),
                        )
                        if not end_exists:
                            raise ResourceNotFoundError(
                                f"End frame asset '{end_frame_asset_id}' file was not found "
                                "on disk."
                            )
                        end_aligned_temp_path = await asyncio.to_thread(
                            assert_within_root,
                            project_root / "inputs" / "frames" / f".{take_id}_end_aligned.png",
                            project_root,
                        )
                        end_upload_path = await crop_and_align_image(
                            end_frame_path,
                            end_aligned_temp_path,
                            aspect_ratio=aspect_ratio,
                            target_width=target_w,
                            target_height=target_h,
                            crop_box=None,
                            stride=stride,
                        )
                        try:
                            end_frame_name = await self.adapter.upload_image(end_upload_path)
                        finally:
                            await asyncio.to_thread(_unlink_if_exists_sync, end_aligned_temp_path)

            if self._is_cancelled(take_id):
                await self._finalize_cancelled(take_id, start_monotonic)
                return

            model_signature: str | None = None
            if self.compiler is not None:
                use_ltx_camera_lora = (
                    await self._resolve_ltx_camera_lora_enabled(merged_params)
                    if engine_backend == LTX_BACKEND
                    else True
                )
                compiled = self.compiler.compile_i2v(
                    shot=effective_shot,
                    preset=preset,
                    tier=typed_tier,
                    seed=seed,
                    start_frame_name=start_frame_name,
                    source_video_filename=source_video_filename,
                    use_ltx_camera_lora=use_ltx_camera_lora,
                    inject_inline_rife=False,
                    end_frame_name=end_frame_name,
                    dialogue_audio_name=dialogue_audio_name,
                )
                graph = compiled.graph
                workflow_hash = compiled.workflow_hash
                resolved_params = dict(compiled.resolved_params)
                model_signature = compiled.model_signature
            else:
                graph, workflow_hash, resolved_params = compile_basic_graph(
                    shot=effective_shot,
                    preset=preset,
                    tier=tier,
                    seed=seed,
                    start_frame_name=start_frame_name,
                    source_video_filename=source_video_filename,
                    end_frame_name=end_frame_name,
                    dialogue_audio_name=dialogue_audio_name,
                )

            flf2v_enabled = bool(
                resolved_params.get("flf2v_enabled", False)
                or (engine_backend == "wan22_i2v" and end_frame_name is not None)
            )
            resolved_params["engine_backend"] = engine_backend
            resolved_params["output_resolution"] = output_resolution
            resolved_params["upscale_engine"] = upscale_engine
            resolved_params["seedvr2_applied"] = False
            resolved_params["rife_applied"] = False
            resolved_params["flf2v_enabled"] = flf2v_enabled
            if end_frame_asset_id is not None:
                resolved_params["end_frame_asset_id"] = end_frame_asset_id
            if end_frame_name is not None:
                resolved_params["end_frame_name"] = end_frame_name
            if engine_backend == S2V_BACKEND:
                resolved_params["s2v_enabled"] = True
                resolved_params["has_native_audio"] = True
                if dialogue_audio_asset_id is not None:
                    resolved_params["dialogue_audio_asset_id"] = dialogue_audio_asset_id
                if dialogue_audio_name is not None:
                    resolved_params["dialogue_audio_name"] = dialogue_audio_name
            resolved_params["audio_mode"] = audio_mode
            resolved_params["audio_prompt"] = audio_prompt
            resolved_params["audio_negative_prompt"] = audio_negative_prompt
            resolved_params["audio_steps"] = audio_steps
            resolved_params["audio_cfg"] = audio_cfg
            resolved_params["auto_extend_count"] = auto_extend_count
            if chain_remaining > 0:
                resolved_params["chain_remaining"] = chain_remaining
            elif "chain_remaining" in initial_resolved_params:
                resolved_params["chain_remaining"] = 0
            raw_drift_correction = initial_resolved_params.get("drift_correction")
            if isinstance(raw_drift_correction, dict):
                resolved_params["drift_correction"] = dict(raw_drift_correction)
            if bool(initial_resolved_params.get("crash_recovered")):
                resolved_params["crash_recovered"] = True
            resolved_params["enable_audio"] = enable_audio
            resolved_params["upscale_2x"] = upscale_2x
            resolved_params["interpolate_fps"] = interpolate_fps
            raw_graph_meta = graph.get("_meta")
            if isinstance(raw_graph_meta, dict):
                raw_graph_meta["audio_mode"] = audio_mode
                raw_graph_meta["enable_audio"] = (
                    True if engine_backend == S2V_BACKEND else (audio_mode == "ltx_native")
                )
            if (
                engine_backend in TRAJECTORY_BACKENDS
                and resolved_params.get("trajectory_frames") is None
            ):
                resolved_params["trajectory_frames"] = _as_int(
                    resolved_params.get("frame_count"),
                    0,
                )
            if engine_backend == RECAMMASTER_BACKEND and source_video_asset_id is not None:
                resolved_params["source_video_asset_id"] = source_video_asset_id
                if source_video_filename is not None:
                    resolved_params.setdefault("source_video_filename", source_video_filename)

            # Flush engine VRAM between consecutive jobs that switch base models or LoRAs
            # so UMT5/DiT caches from the prior render cannot trigger CUDA OOM.
            if (
                model_signature is not None
                and self._last_model_signature is not None
                and model_signature != self._last_model_signature
            ):
                try:
                    await self.adapter.free_memory(unload_models=True)
                    self._eviction_count += 1
                    self._last_model_signature = None
                except (RigSlateError, RuntimeError, OSError):
                    logger.warning(
                        "Failed to flush VRAM before switching model signature",
                        extra={"take_id": take_id},
                    )
            if model_signature is not None:
                self._last_model_signature = model_signature

            async with self._state_lock:
                if self._is_cancelled(take_id):
                    cancelled_early = True
                else:
                    cancelled_early = False
                    await self.repo.update_take(
                        take_id,
                        {
                            "status": "running",
                            "workflow_hash": workflow_hash,
                            "resolved_params_json": json.dumps(resolved_params),
                        },
                    )
            if cancelled_early:
                await self._finalize_cancelled(take_id, start_monotonic)
                return

            await self.hub.broadcast(
                "job.state_changed",
                {"take_id": take_id, "status": "running"},
            )

            prompt_id = await self.adapter.submit(graph, client_id=f"rigslate-{take_id}")

            sampling_started_at = time.monotonic()
            output_ref: OutputRef | None = None
            oom_message: str | None = None
            engine_error_code: str | None = None
            engine_error_message: str | None = None
            cancelled_by_engine = False

            async for event in self.adapter.stream_events(prompt_id):
                if event.peak_vram_mb is not None:
                    peak_vram_mb = max(peak_vram_mb or 0, event.peak_vram_mb)

                if self._is_cancelled(take_id):
                    cancelled_by_engine = True
                    break

                if event.kind == "stage":
                    if event.stage == "loading_model":
                        sampling_started_at = time.monotonic()
                    await self.hub.broadcast(
                        "job.progress",
                        {
                            "take_id": take_id,
                            "stage": event.stage or "preparing",
                            "step": event.step,
                            "total_steps": event.total_steps,
                            "eta_sec": None,
                        },
                    )
                elif event.kind == "progress":
                    eta_sec: float | None = None
                    if event.step > 0 and event.total_steps > 0:
                        elapsed_sampling = max(0.0, time.monotonic() - sampling_started_at)
                        sec_per_step = elapsed_sampling / event.step
                        remaining_steps = max(0, event.total_steps - event.step)
                        eta_sec = round(sec_per_step * remaining_steps, 1)

                    await self.hub.broadcast(
                        "job.progress",
                        {
                            "take_id": take_id,
                            "stage": event.stage or "sampling",
                            "step": event.step,
                            "total_steps": event.total_steps,
                            "eta_sec": eta_sec,
                        },
                    )
                elif event.kind == "preview":
                    if event.preview_jpeg_b64:
                        await self.hub.broadcast(
                            "job.preview",
                            {
                                "take_id": take_id,
                                "format": "jpeg_base64",
                                "data": event.preview_jpeg_b64,
                            },
                        )
                elif event.kind == "completed":
                    output_ref = event.output_ref
                    break
                elif event.kind == "error":
                    if event.error_code == "CANCELLED" or self._is_cancelled(take_id):
                        cancelled_by_engine = True
                        break
                    msg = event.error_message or "Inference engine reported an error."
                    if event.error_code == "CUDA_OOM" or "out of memory" in msg.lower():
                        oom_message = msg
                        break
                    engine_error_code = event.error_code or "ENGINE_ERROR"
                    engine_error_message = msg
                    break

            if cancelled_by_engine or self._is_cancelled(take_id):
                await self._finalize_cancelled(take_id, start_monotonic)
                return

            if oom_message is not None:
                await self._handle_oom(
                    take_id=take_id,
                    tier=tier,
                    resolved_params=resolved_params,
                    error_message=oom_message,
                    start_monotonic=start_monotonic,
                    peak_vram_mb=peak_vram_mb,
                )
                return

            if engine_error_code is not None:
                await self._mark_failed(
                    take_id=take_id,
                    error_code=engine_error_code,
                    error_message=engine_error_message or "Inference engine reported an error.",
                    start_monotonic=start_monotonic,
                    peak_vram_mb=peak_vram_mb,
                )
                return

            if output_ref is None:
                await self._mark_failed(
                    take_id=take_id,
                    error_code="ENGINE_NO_OUTPUT",
                    error_message="Inference engine completed without returning an output file.",
                    start_monotonic=start_monotonic,
                    peak_vram_mb=peak_vram_mb,
                )
                return

            async with self._state_lock:
                if self._is_cancelled(take_id):
                    cancelled_before_post = True
                else:
                    cancelled_before_post = False
                    await self.repo.update_take(take_id, {"status": "postprocessing"})
            if cancelled_before_post:
                await self._finalize_cancelled(take_id, start_monotonic)
                return

            await self.hub.broadcast(
                "job.state_changed",
                {"take_id": take_id, "status": "postprocessing"},
            )

            takes_dir = assert_within_root(project_root / "takes", project_root)
            raw_output_path = assert_within_root(
                takes_dir / f".{take_id}.raw.mp4",
                project_root,
            )
            mmaudio_sync_path = assert_within_root(
                takes_dir / f".{take_id}.mmaudio24.mp4",
                project_root,
            )
            raw_audio_path = assert_within_root(
                takes_dir / f".{take_id}.audio.flac",
                project_root,
            )
            muxed_mp4_path = assert_within_root(
                takes_dir / f".{take_id}.muxed.mp4",
                project_root,
            )
            seedvr2_raw_path = assert_within_root(
                takes_dir / f".{take_id}.seedvr2.mp4",
                project_root,
            )
            seedvr2_remuxed_path = assert_within_root(
                takes_dir / f".{take_id}.seedvr2_av.mp4",
                project_root,
            )
            rife_raw_path = assert_within_root(
                takes_dir / f".{take_id}.rife.mp4",
                project_root,
            )
            rife_remuxed_path = assert_within_root(
                takes_dir / f".{take_id}.rife_av.mp4",
                project_root,
            )
            rife_snapped_path = assert_within_root(
                takes_dir / f".{take_id}.rife_snapped.mp4",
                project_root,
            )
            final_mp4_path = assert_within_root(takes_dir / f"{take_id}.mp4", project_root)
            poster_jpg_path = assert_within_root(takes_dir / f"{take_id}.jpg", project_root)
            sidecar_json_path = assert_within_root(takes_dir / f"{take_id}.json", project_root)

            try:
                await self.adapter.fetch_output(output_ref, raw_output_path)
                if self._is_cancelled(take_id):
                    await self._finalize_cancelled(take_id, start_monotonic)
                    return

                source_for_postpass = raw_output_path
                if engine_backend == S2V_BACKEND and dialogue_audio_path is not None:
                    raw_s2v_av = await probe_av_sync(source_for_postpass)
                    if not raw_s2v_av.get("has_audio"):
                        await mux_video_and_audio_atomic(
                            source_for_postpass,
                            dialogue_audio_path,
                            muxed_mp4_path,
                        )
                        source_for_postpass = muxed_mp4_path

                if audio_mode == "mmaudio" and engine_backend != S2V_BACKEND:
                    # Unload video diffusion weights before loading MMAudio on 8-12 GB GPUs.
                    try:
                        await self.adapter.free_memory(unload_models=True)
                        self._eviction_count += 1
                        self._last_model_signature = None
                    except (RigSlateError, RuntimeError, OSError):
                        logger.warning(
                            "Failed to flush video VRAM before MMAudio synthesis",
                            extra={"take_id": take_id},
                        )

                    await self.hub.broadcast(
                        "job.progress",
                        {
                            "take_id": take_id,
                            "stage": "audio_synthesis",
                            "step": 0,
                            "total_steps": audio_steps,
                            "eta_sec": None,
                        },
                    )

                    sync_info = await prepare_video_for_mmaudio_sync(
                        raw_output_path,
                        mmaudio_sync_path,
                        target_fps=24,
                    )
                    raw_sync_duration = sync_info.get("duration_sec")
                    if (
                        isinstance(raw_sync_duration, (int, float))
                        and not isinstance(raw_sync_duration, bool)
                        and raw_sync_duration > 0
                    ):
                        audio_duration_sec = round(float(raw_sync_duration), 4)
                    else:
                        audio_duration_sec = round(
                            float(_as_float(resolved_params.get("duration_sec"), 5.0)),
                            4,
                        )

                    uploaded_video_filename = await self.adapter.upload_image(mmaudio_sync_path)
                    if self.compiler is None:
                        raise AudioSynthesisError(
                            "Workflow compiler is not configured for MMAudio synthesis."
                        )

                    cleaned_audio_prompt = audio_prompt.strip()
                    if cleaned_audio_prompt:
                        effective_audio_prompt = cleaned_audio_prompt
                    else:
                        effective_audio_prompt = build_grounded_ambient_audio_prompt(
                            str(shot.get("prompt") or ""),
                            visual_style=str(resolved_params.get("visual_style") or "custom_raw"),
                        )
                    compiled_audio = self.compiler.compile_mmaudio_v2a(
                        video_filename=uploaded_video_filename,
                        duration_sec=audio_duration_sec,
                        prompt=effective_audio_prompt,
                        negative_prompt=audio_negative_prompt,
                        seed=seed,
                        steps=audio_steps,
                        cfg=audio_cfg,
                        tier=typed_tier,
                        input_fps=24,
                        simulate_oom=bool(merged_params.get("simulate_oom", False)),
                    )

                    audio_prompt_id = await self.adapter.submit(
                        compiled_audio.graph,
                        client_id=f"rigslate-{take_id}-audio",
                    )
                    audio_started_at = time.monotonic()
                    audio_output_ref: OutputRef | None = None
                    audio_oom_message: str | None = None
                    audio_error_message: str | None = None
                    audio_cancelled = False

                    async for event in self.adapter.stream_events(audio_prompt_id):
                        if event.peak_vram_mb is not None:
                            peak_vram_mb = max(peak_vram_mb or 0, event.peak_vram_mb)

                        if self._is_cancelled(take_id):
                            audio_cancelled = True
                            break

                        if event.kind == "stage":
                            await self.hub.broadcast(
                                "job.progress",
                                {
                                    "take_id": take_id,
                                    "stage": "audio_synthesis",
                                    "step": event.step,
                                    "total_steps": event.total_steps or audio_steps,
                                    "eta_sec": None,
                                },
                            )
                        elif event.kind == "progress":
                            effective_total = event.total_steps or audio_steps
                            audio_eta_sec: float | None = None
                            if event.step > 0 and effective_total > 0:
                                elapsed_audio = max(0.0, time.monotonic() - audio_started_at)
                                sec_per_step = elapsed_audio / event.step
                                remaining_steps = max(0, effective_total - event.step)
                                audio_eta_sec = round(sec_per_step * remaining_steps, 1)
                            await self.hub.broadcast(
                                "job.progress",
                                {
                                    "take_id": take_id,
                                    "stage": "audio_synthesis",
                                    "step": event.step,
                                    "total_steps": effective_total,
                                    "eta_sec": audio_eta_sec,
                                },
                            )
                        elif event.kind == "completed":
                            audio_output_ref = event.output_ref
                            break
                        elif event.kind == "error":
                            if event.error_code == "CANCELLED" or self._is_cancelled(take_id):
                                audio_cancelled = True
                                break
                            msg = event.error_message or "MMAudio synthesis reported an error."
                            if event.error_code == "CUDA_OOM" or "out of memory" in msg.lower():
                                audio_oom_message = msg
                                break
                            audio_error_message = msg
                            break

                    if audio_cancelled or self._is_cancelled(take_id):
                        await self._finalize_cancelled(take_id, start_monotonic)
                        return

                    if audio_oom_message is not None:
                        await self._handle_oom(
                            take_id=take_id,
                            tier=tier,
                            resolved_params=resolved_params,
                            error_message=audio_oom_message,
                            start_monotonic=start_monotonic,
                            peak_vram_mb=peak_vram_mb,
                        )
                        return

                    if audio_error_message is not None:
                        await self._mark_failed(
                            take_id=take_id,
                            error_code="AUDIO_SYNTHESIS_FAILED",
                            error_message=audio_error_message,
                            start_monotonic=start_monotonic,
                            peak_vram_mb=peak_vram_mb,
                        )
                        return

                    if audio_output_ref is None:
                        await self._mark_failed(
                            take_id=take_id,
                            error_code="AUDIO_SYNTHESIS_FAILED",
                            error_message="MMAudio completed without returning an audio file.",
                            start_monotonic=start_monotonic,
                            peak_vram_mb=peak_vram_mb,
                        )
                        return

                    await self.adapter.fetch_output(audio_output_ref, raw_audio_path)
                    try:
                        await self.adapter.free_memory(unload_models=True)
                        self._eviction_count += 1
                        self._last_model_signature = None
                    except (RigSlateError, RuntimeError, OSError):
                        logger.warning(
                            "Failed to flush MMAudio VRAM after audio synthesis",
                            extra={"take_id": take_id},
                        )

                    if self._is_cancelled(take_id):
                        await self._finalize_cancelled(take_id, start_monotonic)
                        return

                    await mux_video_and_audio_atomic(
                        raw_output_path,
                        raw_audio_path,
                        muxed_mp4_path,
                    )
                    source_for_postpass = muxed_mp4_path
                    resolved_params["audio_workflow_hash"] = compiled_audio.workflow_hash
                    resolved_params["audio_prompt_used"] = effective_audio_prompt

                seedvr2_applied = False
                if should_run_seedvr2:
                    if output_resolution == "2k" and typed_tier in _SEEDVR2_LOW_VRAM_TIERS:
                        raise RequestValidationError(
                            "2K (2560x1440) SeedVR2 upscaling requires a 16 GB+ GPU tier "
                            "(tier_std_16g or tier_pro_24g). Select 1080p with seedvr2_3b on "
                            "8 to 12 GB GPUs."
                        )

                    # Evict base video and MMAudio weights from VRAM before loading SeedVR2.
                    try:
                        await self.adapter.free_memory(unload_models=True)
                        self._eviction_count += 1
                        self._last_model_signature = None
                    except (RigSlateError, RuntimeError, OSError):
                        logger.warning(
                            "Failed to flush VRAM before SeedVR2 upscaling",
                            extra={"take_id": take_id},
                        )

                    await self.hub.broadcast(
                        "job.progress",
                        {
                            "take_id": take_id,
                            "stage": "upscaling_seedvr2",
                            "step": 0,
                            "total_steps": 1,
                            "eta_sec": None,
                        },
                    )

                    pre_upscale_path = source_for_postpass
                    pre_probe = await probe_media(pre_upscale_path)
                    pre_av_sync = await probe_av_sync(pre_upscale_path)
                    pre_has_audio = bool(pre_av_sync.get("has_audio"))
                    raw_pre_fps = pre_probe.get("fps") or pre_av_sync.get("video_fps")
                    if (
                        isinstance(raw_pre_fps, (int, float))
                        and not isinstance(raw_pre_fps, bool)
                        and raw_pre_fps > 0
                    ):
                        seedvr2_fps = max(8, min(60, round(float(raw_pre_fps))))
                    else:
                        seedvr2_fps = max(8, min(60, _as_int(resolved_params.get("fps"), 24)))

                    uploaded_upscale_video = await self.adapter.upload_image(pre_upscale_path)
                    typed_output_res: Literal["1080p", "2k"] = (
                        "2k" if output_resolution == "2k" else "1080p"
                    )
                    typed_upscale_engine: Literal["seedvr2_3b", "seedvr2_7b"] = (
                        "seedvr2_7b" if upscale_engine == "seedvr2_7b" else "seedvr2_3b"
                    )
                    upscale_aspect_ratio = str(
                        merged_params.get("aspect_ratio")
                        or resolved_params.get("aspect_ratio")
                        or "16:9"
                    )
                    if self.compiler is not None:
                        compiled_seedvr2 = self.compiler.compile_seedvr2_upscale(
                            video_filename=uploaded_upscale_video,
                            output_resolution=typed_output_res,
                            tier_id=typed_tier,
                            aspect_ratio=upscale_aspect_ratio,
                            fps=seedvr2_fps,
                            seed=seed,
                            upscale_engine=typed_upscale_engine,
                            filename_prefix=f"rigslate_seedvr2_{take_id}",
                            simulate_oom=bool(merged_params.get("simulate_oom", False)),
                        )
                    else:
                        compiled_seedvr2 = compile_seedvr2_upscale_workflow(
                            video_filename=uploaded_upscale_video,
                            output_resolution=typed_output_res,
                            tier_id=typed_tier,
                            aspect_ratio=upscale_aspect_ratio,
                            fps=seedvr2_fps,
                            seed=seed,
                            upscale_engine=typed_upscale_engine,
                            filename_prefix=f"rigslate_seedvr2_{take_id}",
                            simulate_oom=bool(merged_params.get("simulate_oom", False)),
                        )

                    seedvr2_prompt_id = await self.adapter.submit(
                        compiled_seedvr2.graph,
                        client_id=f"rigslate-{take_id}-seedvr2",
                    )
                    seedvr2_started_at = time.monotonic()
                    seedvr2_output_ref: OutputRef | None = None
                    seedvr2_oom_message: str | None = None
                    seedvr2_error_message: str | None = None
                    seedvr2_cancelled = False

                    async for event in self.adapter.stream_events(seedvr2_prompt_id):
                        if event.peak_vram_mb is not None:
                            peak_vram_mb = max(peak_vram_mb or 0, event.peak_vram_mb)

                        if self._is_cancelled(take_id):
                            seedvr2_cancelled = True
                            break

                        if event.kind == "stage":
                            await self.hub.broadcast(
                                "job.progress",
                                {
                                    "take_id": take_id,
                                    "stage": "upscaling_seedvr2",
                                    "step": event.step,
                                    "total_steps": event.total_steps or 1,
                                    "eta_sec": None,
                                },
                            )
                        elif event.kind == "progress":
                            effective_total = event.total_steps or 1
                            seedvr2_eta_sec: float | None = None
                            if event.step > 0 and effective_total > 0:
                                elapsed_up = max(0.0, time.monotonic() - seedvr2_started_at)
                                sec_per_step = elapsed_up / event.step
                                remaining_steps = max(0, effective_total - event.step)
                                seedvr2_eta_sec = round(sec_per_step * remaining_steps, 1)
                            await self.hub.broadcast(
                                "job.progress",
                                {
                                    "take_id": take_id,
                                    "stage": "upscaling_seedvr2",
                                    "step": event.step,
                                    "total_steps": effective_total,
                                    "eta_sec": seedvr2_eta_sec,
                                },
                            )
                        elif event.kind == "completed":
                            seedvr2_output_ref = event.output_ref
                            break
                        elif event.kind == "error":
                            if event.error_code == "CANCELLED" or self._is_cancelled(take_id):
                                seedvr2_cancelled = True
                                break
                            msg = event.error_message or "SeedVR2 upscaling reported an error."
                            if event.error_code == "CUDA_OOM" or "out of memory" in msg.lower():
                                seedvr2_oom_message = msg
                                break
                            seedvr2_error_message = msg
                            break

                    if seedvr2_cancelled or self._is_cancelled(take_id):
                        await self._finalize_cancelled(take_id, start_monotonic)
                        return

                    if seedvr2_oom_message is not None:
                        await self._handle_oom(
                            take_id=take_id,
                            tier=tier,
                            resolved_params=resolved_params,
                            error_message=seedvr2_oom_message,
                            start_monotonic=start_monotonic,
                            peak_vram_mb=peak_vram_mb,
                        )
                        return

                    if seedvr2_error_message is not None:
                        await self._mark_failed(
                            take_id=take_id,
                            error_code="UPSCALE_FAILED",
                            error_message=seedvr2_error_message,
                            start_monotonic=start_monotonic,
                            peak_vram_mb=peak_vram_mb,
                        )
                        return

                    if seedvr2_output_ref is None:
                        await self._mark_failed(
                            take_id=take_id,
                            error_code="UPSCALE_FAILED",
                            error_message="SeedVR2 completed without returning an upscaled video.",
                            start_monotonic=start_monotonic,
                            peak_vram_mb=peak_vram_mb,
                        )
                        return

                    await self.adapter.fetch_output(seedvr2_output_ref, seedvr2_raw_path)
                    try:
                        await self.adapter.free_memory(unload_models=True)
                        self._eviction_count += 1
                        self._last_model_signature = None
                    except (RigSlateError, RuntimeError, OSError):
                        logger.warning(
                            "Failed to flush SeedVR2 VRAM after upscaling",
                            extra={"take_id": take_id},
                        )

                    if self._is_cancelled(take_id):
                        await self._finalize_cancelled(take_id, start_monotonic)
                        return

                    # SeedVR2 outputs video-only; re-mux original synchronized audio when present.
                    if pre_has_audio:
                        await mux_video_and_audio_atomic(
                            seedvr2_raw_path,
                            pre_upscale_path,
                            seedvr2_remuxed_path,
                        )
                        post_remux_av = await probe_av_sync(seedvr2_remuxed_path)
                        if not post_remux_av.get("has_audio"):
                            raise RigSlateError(
                                "Audio track was not preserved after SeedVR2 upscaling remux.",
                                error_code="UPSCALE_AUDIO_LOST",
                                status_code=500,
                                primary_action="Retry Render",
                            )
                        source_for_postpass = seedvr2_remuxed_path
                    else:
                        source_for_postpass = seedvr2_raw_path

                    upscaled_probe = await probe_media(source_for_postpass)
                    expected_up_w = int(compiled_seedvr2.resolved_params["width"])
                    expected_up_h = int(compiled_seedvr2.resolved_params["height"])
                    probed_up_w = upscaled_probe.get("width")
                    probed_up_h = upscaled_probe.get("height")
                    if (
                        not isinstance(probed_up_w, int)
                        or not isinstance(probed_up_h, int)
                        or probed_up_w != expected_up_w
                        or probed_up_h != expected_up_h
                    ):
                        raise RigSlateError(
                            f"SeedVR2 output dimensions ({probed_up_w}x{probed_up_h}) did not "
                            f"match expected target ({expected_up_w}x{expected_up_h}).",
                            error_code="UPSCALE_FAILED",
                            status_code=500,
                            primary_action="Inspect Media Logs",
                        )

                    seedvr2_applied = True
                    resolved_params["output_resolution"] = typed_output_res
                    resolved_params["upscale_engine"] = compiled_seedvr2.resolved_params[
                        "upscale_engine"
                    ]
                    resolved_params["seedvr2_applied"] = True
                    resolved_params["seedvr2_model_id"] = compiled_seedvr2.resolved_params[
                        "seedvr2_model_id"
                    ]
                    resolved_params["seedvr2_workflow_hash"] = compiled_seedvr2.workflow_hash
                    resolved_params["upscaled_width"] = probed_up_w
                    resolved_params["upscaled_height"] = probed_up_h
                    resolved_params["output_width"] = probed_up_w
                    resolved_params["output_height"] = probed_up_h

                rife_applied = False
                if interpolate_fps in (24, 48, 60):
                    pre_rife_path = source_for_postpass
                    pre_rife_probe = await probe_media(pre_rife_path)
                    pre_rife_av = await probe_av_sync(pre_rife_path)
                    pre_rife_has_audio = bool(pre_rife_av.get("has_audio"))
                    raw_rife_fps = pre_rife_probe.get("fps") or pre_rife_av.get("video_fps")
                    if (
                        isinstance(raw_rife_fps, (int, float))
                        and not isinstance(raw_rife_fps, bool)
                        and float(raw_rife_fps) > 0.0
                    ):
                        probed_fps = float(raw_rife_fps)
                    else:
                        probed_fps = float(max(1, _as_int(resolved_params.get("fps"), 16)))

                    if probed_fps < interpolate_fps - 0.5:
                        # Evict prior video/audio/upscaler weights before loading RIFE.
                        try:
                            await self.adapter.free_memory(unload_models=True)
                            self._eviction_count += 1
                            self._last_model_signature = None
                        except (RigSlateError, RuntimeError, OSError):
                            logger.warning(
                                "Failed to flush VRAM before RIFE frame interpolation",
                                extra={"take_id": take_id},
                            )

                        await self.hub.broadcast(
                            "job.progress",
                            {
                                "take_id": take_id,
                                "stage": "interpolating_rife",
                                "step": 0,
                                "total_steps": 1,
                                "eta_sec": None,
                            },
                        )

                        uploaded_rife_video = await self.adapter.upload_image(pre_rife_path)
                        typed_target_fps: Literal[24, 48, 60] = (
                            60 if interpolate_fps == 60 else (48 if interpolate_fps == 48 else 24)
                        )
                        pre_rife_w = _optional_positive_int(pre_rife_probe.get("width"))
                        pre_rife_h = _optional_positive_int(pre_rife_probe.get("height"))
                        if self.compiler is not None:
                            compiled_rife = self.compiler.compile_rife_interpolation(
                                video_filename=uploaded_rife_video,
                                source_fps=probed_fps,
                                target_fps=typed_target_fps,
                                filename_prefix=f"rigslate_rife_{take_id}",
                                width=pre_rife_w,
                                height=pre_rife_h,
                                simulate_oom=bool(merged_params.get("simulate_oom", False)),
                            )
                        else:
                            compiled_rife = compile_rife_interpolation_workflow(
                                video_filename=uploaded_rife_video,
                                source_fps=probed_fps,
                                target_fps=typed_target_fps,
                                filename_prefix=f"rigslate_rife_{take_id}",
                                width=pre_rife_w,
                                height=pre_rife_h,
                                simulate_oom=bool(merged_params.get("simulate_oom", False)),
                            )

                        rife_prompt_id = await self.adapter.submit(
                            compiled_rife.graph,
                            client_id=f"rigslate-{take_id}-rife",
                        )
                        rife_started_at = time.monotonic()
                        rife_output_ref: OutputRef | None = None
                        rife_oom_message: str | None = None
                        rife_error_message: str | None = None
                        rife_cancelled = False

                        async for event in self.adapter.stream_events(rife_prompt_id):
                            if event.peak_vram_mb is not None:
                                peak_vram_mb = max(peak_vram_mb or 0, event.peak_vram_mb)

                            if self._is_cancelled(take_id):
                                rife_cancelled = True
                                break

                            if event.kind == "stage":
                                await self.hub.broadcast(
                                    "job.progress",
                                    {
                                        "take_id": take_id,
                                        "stage": "interpolating_rife",
                                        "step": event.step,
                                        "total_steps": event.total_steps or 1,
                                        "eta_sec": None,
                                    },
                                )
                            elif event.kind == "progress":
                                effective_total = event.total_steps or 1
                                rife_eta_sec: float | None = None
                                if event.step > 0 and effective_total > 0:
                                    elapsed_rife = max(0.0, time.monotonic() - rife_started_at)
                                    sec_per_step = elapsed_rife / event.step
                                    remaining_steps = max(0, effective_total - event.step)
                                    rife_eta_sec = round(sec_per_step * remaining_steps, 1)
                                await self.hub.broadcast(
                                    "job.progress",
                                    {
                                        "take_id": take_id,
                                        "stage": "interpolating_rife",
                                        "step": event.step,
                                        "total_steps": effective_total,
                                        "eta_sec": rife_eta_sec,
                                    },
                                )
                            elif event.kind == "completed":
                                rife_output_ref = event.output_ref
                                break
                            elif event.kind == "error":
                                if event.error_code == "CANCELLED" or self._is_cancelled(take_id):
                                    rife_cancelled = True
                                    break
                                msg = (
                                    event.error_message
                                    or "RIFE frame interpolation reported an error."
                                )
                                if event.error_code == "CUDA_OOM" or "out of memory" in msg.lower():
                                    rife_oom_message = msg
                                    break
                                rife_error_message = msg
                                break

                        if rife_cancelled or self._is_cancelled(take_id):
                            await self._finalize_cancelled(take_id, start_monotonic)
                            return

                        if rife_oom_message is not None:
                            await self._handle_oom(
                                take_id=take_id,
                                tier=tier,
                                resolved_params=resolved_params,
                                error_message=rife_oom_message,
                                start_monotonic=start_monotonic,
                                peak_vram_mb=peak_vram_mb,
                            )
                            return

                        if rife_error_message is not None:
                            await self._mark_failed(
                                take_id=take_id,
                                error_code="INTERPOLATION_FAILED",
                                error_message=rife_error_message,
                                start_monotonic=start_monotonic,
                                peak_vram_mb=peak_vram_mb,
                            )
                            return

                        if rife_output_ref is None:
                            await self._mark_failed(
                                take_id=take_id,
                                error_code="INTERPOLATION_FAILED",
                                error_message=(
                                    "RIFE completed without returning an interpolated video."
                                ),
                                start_monotonic=start_monotonic,
                                peak_vram_mb=peak_vram_mb,
                            )
                            return

                        await self.adapter.fetch_output(rife_output_ref, rife_raw_path)
                        try:
                            await self.adapter.free_memory(unload_models=True)
                            self._eviction_count += 1
                            self._last_model_signature = None
                        except (RigSlateError, RuntimeError, OSError):
                            logger.warning(
                                "Failed to flush RIFE VRAM after frame interpolation",
                                extra={"take_id": take_id},
                            )

                        if self._is_cancelled(take_id):
                            await self._finalize_cancelled(take_id, start_monotonic)
                            return

                        # RIFE outputs video-only; re-mux original synchronized audio when present.
                        rife_for_snap = rife_raw_path
                        if pre_rife_has_audio:
                            await mux_video_and_audio_atomic(
                                rife_raw_path,
                                pre_rife_path,
                                rife_remuxed_path,
                            )
                            post_rife_av = await probe_av_sync(rife_remuxed_path)
                            if not post_rife_av.get("has_audio"):
                                raise RigSlateError(
                                    "Audio track was not preserved after RIFE interpolation remux.",
                                    error_code="INTERPOLATION_AUDIO_LOST",
                                    status_code=500,
                                    primary_action="Retry Render",
                                )
                            rife_for_snap = rife_remuxed_path

                        await resample_video_fps_atomic(
                            rife_for_snap,
                            rife_snapped_path,
                            interpolate_fps,
                        )
                        source_for_postpass = rife_snapped_path
                        rife_applied = True
                        resolved_params["rife_applied"] = True
                        resolved_params["rife_workflow_hash"] = compiled_rife.workflow_hash
                        resolved_params["rife_multiplier"] = int(
                            compiled_rife.resolved_params["multiplier"]
                        )
                        resolved_params["rife_target_fps"] = interpolate_fps
                        resolved_params["output_fps"] = interpolate_fps

                graph_has_upscaler = any(
                    isinstance(node, dict) and node.get("class_type") == "ImageUpscaleWithModel"
                    for node in graph.values()
                )
                graph_has_rife = any(
                    isinstance(node, dict) and node.get("class_type") == "RIFE VFI"
                    for node in graph.values()
                )
                # Real ComfyUI executes injected ESRGAN/RIFE nodes in-graph; skip redundant
                # FFmpeg upscaling or FPS resampling while keeping +faststart remux.
                skip_ffmpeg_upscale = seedvr2_applied or (
                    self.adapter.engine_id != "mock" and upscale_2x and graph_has_upscaler
                )
                skip_ffmpeg_interpolate = rife_applied or (
                    self.adapter.engine_id != "mock" and interpolate_fps > 0 and graph_has_rife
                )
                if upscale_2x and not skip_ffmpeg_upscale:
                    raw_probe = await probe_media(source_for_postpass)
                    raw_w = raw_probe.get("width")
                    raw_h = raw_probe.get("height")
                    expected_out_w = _as_int(resolved_params.get("output_width"), 0)
                    expected_out_h = _as_int(resolved_params.get("output_height"), 0)
                    base_w = _as_int(resolved_params.get("width"), 0)
                    base_h = _as_int(resolved_params.get("height"), 0)
                    if (
                        isinstance(raw_w, int)
                        and isinstance(raw_h, int)
                        and expected_out_w > base_w > 0
                        and expected_out_h > base_h > 0
                        and raw_w >= expected_out_w
                        and raw_h >= expected_out_h
                    ):
                        skip_ffmpeg_upscale = True

                await apply_post_render_enhancements(
                    source_for_postpass,
                    final_mp4_path,
                    upscale_2x=False if skip_ffmpeg_upscale else upscale_2x,
                    interpolate_fps=0 if skip_ffmpeg_interpolate else interpolate_fps,
                    enable_audio=enable_audio,
                )
                await extract_poster_jpeg(final_mp4_path, poster_jpg_path)

                probe_info = await probe_media(final_mp4_path)
                audio_info = await detect_audio_volume(final_mp4_path)
                av_sync_info = await probe_av_sync(final_mp4_path)
                has_audio = bool(audio_info["has_audio"])
                audio_mean_volume_db = audio_info["mean_volume_db"]
                audio_codec = audio_info["codec_name"]
                audio_sample_rate = audio_info["sample_rate"]
                raw_av_sync_delta = av_sync_info.get("av_sync_delta_ms")
                av_sync_delta_ms = (
                    float(raw_av_sync_delta)
                    if isinstance(raw_av_sync_delta, (int, float))
                    and not isinstance(raw_av_sync_delta, bool)
                    else None
                )
                sha256_hex = await compute_sha256(final_mp4_path)
                file_size_bytes = await asyncio.to_thread(_stat_size_sync, final_mp4_path)
            finally:
                await asyncio.to_thread(_unlink_if_exists_sync, raw_output_path)
                await asyncio.to_thread(_unlink_if_exists_sync, mmaudio_sync_path)
                await asyncio.to_thread(_unlink_if_exists_sync, raw_audio_path)
                await asyncio.to_thread(_unlink_if_exists_sync, muxed_mp4_path)
                await asyncio.to_thread(_unlink_if_exists_sync, seedvr2_raw_path)
                await asyncio.to_thread(_unlink_if_exists_sync, seedvr2_remuxed_path)
                await asyncio.to_thread(_unlink_if_exists_sync, rife_raw_path)
                await asyncio.to_thread(_unlink_if_exists_sync, rife_remuxed_path)
                await asyncio.to_thread(_unlink_if_exists_sync, rife_snapped_path)

            resolved_params["has_audio"] = has_audio
            resolved_params["audio_mode"] = audio_mode
            resolved_params["audio_mean_volume_db"] = audio_mean_volume_db
            resolved_params["audio_codec"] = audio_codec
            resolved_params["audio_sample_rate"] = audio_sample_rate
            resolved_params["av_sync_delta_ms"] = av_sync_delta_ms

            if peak_vram_mb is None:
                try:
                    health = await self.adapter.health()
                    if health.vram_used_mb > 0:
                        peak_vram_mb = health.vram_used_mb
                except (RigSlateError, RuntimeError, OSError):
                    pass

            mp4_rel_path = f"takes/{take_id}.mp4"
            thumb_rel_path = f"takes/{take_id}.jpg"
            completed_at = _utc_now_iso()
            elapsed_ms = round((time.monotonic() - start_monotonic) * 1000.0)

            sidecar_payload: dict[str, Any] = {
                "take_id": take_id,
                "shot_id": str(shot["id"]),
                "project_id": str(project["id"]),
                "preset_id": preset_id,
                "tier_profile": tier,
                "engine_id": str(take["engine_id"]),
                "engine_backend": engine_backend,
                "audio_mode": audio_mode,
                "has_audio": has_audio,
                "audio_mean_volume_db": audio_mean_volume_db,
                "audio_codec": audio_codec,
                "audio_sample_rate": audio_sample_rate,
                "enable_audio": enable_audio,
                "output_resolution": resolved_params.get("output_resolution"),
                "upscale_engine": resolved_params.get("upscale_engine"),
                "seedvr2_applied": bool(resolved_params.get("seedvr2_applied", False)),
                "rife_applied": bool(resolved_params.get("rife_applied", False)),
                "rife_workflow_hash": resolved_params.get("rife_workflow_hash"),
                "rife_multiplier": resolved_params.get("rife_multiplier"),
                "rife_target_fps": resolved_params.get("rife_target_fps"),
                "upscale_2x": upscale_2x,
                "interpolate_fps": interpolate_fps,
                "chain_group_id": take.get("chain_group_id"),
                "chain_index": _as_int(take.get("chain_index"), 0),
                "seed": seed,
                "workflow_hash": workflow_hash,
                "resolved_params": resolved_params,
                "workflow_graph": graph,
                "output": {
                    "rel_path": mp4_rel_path,
                    "thumbnail_rel_path": thumb_rel_path,
                    "sha256": sha256_hex,
                    "file_size_bytes": file_size_bytes,
                    "width": probe_info.get("width") or int(resolved_params["width"]),
                    "height": probe_info.get("height") or int(resolved_params["height"]),
                    "duration_ms": probe_info.get("duration_ms"),
                    "fps": probe_info.get("fps") or float(resolved_params["fps"]),
                    "codec_name": probe_info.get("codec_name"),
                    "has_audio": has_audio,
                    "audio_mean_volume_db": audio_mean_volume_db,
                    "audio_codec": audio_codec,
                    "audio_sample_rate": audio_sample_rate,
                    "av_sync_delta_ms": av_sync_delta_ms,
                },
                "peak_vram_mb": peak_vram_mb,
                "render_duration_ms": elapsed_ms,
                "completed_at": completed_at,
            }
            if engine_backend in TRAJECTORY_BACKENDS:
                sidecar_payload["trajectory_frames"] = resolved_params.get("trajectory_frames")
            if engine_backend == RECAMMASTER_BACKEND and source_video_asset_id is not None:
                sidecar_payload["source_video_asset_id"] = source_video_asset_id
            sidecar_payload["flf2v_enabled"] = flf2v_enabled
            if end_frame_asset_id is not None:
                sidecar_payload["end_frame_asset_id"] = end_frame_asset_id
            if engine_backend == S2V_BACKEND:
                sidecar_payload["s2v_enabled"] = True
                if dialogue_audio_asset_id is not None:
                    sidecar_payload["dialogue_audio_asset_id"] = dialogue_audio_asset_id
            await write_sidecar_json(sidecar_json_path, sidecar_payload)

            async with self._state_lock:
                if self._is_cancelled(take_id):
                    cancelled_at_commit = True
                else:
                    cancelled_at_commit = False
                    asset_id = f"asset_{uuid.uuid4().hex[:12]}"
                    await self.repo.create_asset(
                        asset_id=asset_id,
                        project_id=str(project["id"]),
                        kind="rendered_take",
                        rel_path=mp4_rel_path,
                        sha256=sha256_hex,
                        width=probe_info.get("width") or int(resolved_params["width"]),
                        height=probe_info.get("height") or int(resolved_params["height"]),
                        duration_ms=probe_info.get("duration_ms"),
                        fps=probe_info.get("fps") or float(resolved_params["fps"]),
                        file_size_bytes=file_size_bytes,
                    )
                    await self.repo.update_take(
                        take_id,
                        {
                            "status": "completed",
                            "asset_id": asset_id,
                            "thumbnail_rel_path": thumb_rel_path,
                            "has_audio": has_audio,
                            "audio_mean_volume_db": audio_mean_volume_db,
                            "resolved_params_json": json.dumps(resolved_params),
                            "render_duration_ms": elapsed_ms,
                            "peak_vram_mb": peak_vram_mb,
                            "completed_at": completed_at,
                            "error_code": None,
                            "error_message": None,
                        },
                    )
                    self._completed_jobs_count += 1
            if cancelled_at_commit:
                await self._finalize_cancelled(take_id, start_monotonic)
                return

            await self.hub.broadcast(
                "job.state_changed",
                {
                    "take_id": take_id,
                    "status": "completed",
                    "has_audio": has_audio,
                    "audio_mode": audio_mode,
                    "audio_mean_volume_db": audio_mean_volume_db,
                    "audio_codec": audio_codec,
                    "audio_sample_rate": audio_sample_rate,
                },
            )

            remaining_segments = min(
                MAX_AUTO_EXTEND_COUNT,
                max(0, _as_int(resolved_params.get("chain_remaining"), 0)),
            )
            if (
                remaining_segments > 0
                and not self._is_cancelled(take_id)
                and not self._stop_event.is_set()
            ):
                try:
                    await self._chain_next_segment(
                        take=take,
                        shot=shot,
                        project=project,
                        project_root=project_root,
                        preset=preset,
                        final_mp4_path=final_mp4_path,
                        resolved_params=resolved_params,
                        merged_params=merged_params,
                        chain_remaining=remaining_segments,
                    )
                except (RigSlateError, OSError, RuntimeError, ValueError):
                    logger.warning(
                        "Auto-extend chaining failed after parent take completed",
                        extra={
                            "take_id": take_id,
                            "shot_id": str(shot["id"]),
                            "chain_remaining": remaining_segments,
                        },
                        exc_info=True,
                    )
        except CudaOutOfMemoryError as exc:
            await self._handle_oom(
                take_id=take_id,
                tier=tier,
                resolved_params=resolved_params,
                error_message=exc.message,
                start_monotonic=start_monotonic,
                peak_vram_mb=peak_vram_mb,
            )
        except DiskLowError as exc:
            await self._mark_failed(
                take_id=take_id,
                error_code=exc.error_code,
                error_message=exc.message,
                start_monotonic=start_monotonic,
                peak_vram_mb=peak_vram_mb,
            )
        except RigSlateError as exc:
            logger.warning(
                "Render take failed with domain error",
                extra={"take_id": take_id, "error_code": exc.error_code},
            )
            await self._mark_failed(
                take_id=take_id,
                error_code=exc.error_code,
                error_message=exc.message,
                start_monotonic=start_monotonic,
                peak_vram_mb=peak_vram_mb,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logger.exception(
                "Render take failed unexpectedly",
                extra={"take_id": take_id},
            )
            await self._mark_failed(
                take_id=take_id,
                error_code="RENDER_FAILED",
                error_message=str(exc) or "Render failed unexpectedly.",
                start_monotonic=start_monotonic,
                peak_vram_mb=peak_vram_mb,
            )

    async def _chain_next_segment(
        self,
        *,
        take: dict[str, Any],
        shot: dict[str, Any],
        project: dict[str, Any],
        project_root: Path,
        preset: dict[str, Any],
        final_mp4_path: Path,
        resolved_params: dict[str, Any],
        merged_params: dict[str, Any],
        chain_remaining: int,
    ) -> None:
        take_id = str(take["id"])
        project_id = str(project["id"])
        effective_chain_remaining = min(MAX_AUTO_EXTEND_COUNT, max(0, chain_remaining))
        if effective_chain_remaining <= 0:
            return

        existing_child = await self.repo.find_child_shot_by_parent_take(take_id)
        if existing_child is not None:
            logger.info(
                "Skipping duplicate auto-extend chain because child shot already exists.",
                extra={
                    "take_id": take_id,
                    "existing_child_shot_id": str(existing_child["id"]),
                },
            )
            return

        latest_shot = await self.repo.get_shot(str(shot["id"]))
        raw_anchor_id = (
            latest_shot.get("anchor_frame_asset_id")
            or latest_shot.get("start_frame_asset_id")
            or shot.get("anchor_frame_asset_id")
            or shot.get("start_frame_asset_id")
        )
        anchor_frame_asset_id = (
            str(raw_anchor_id).strip()
            if isinstance(raw_anchor_id, str) and raw_anchor_id.strip()
            else None
        )

        await self.hub.broadcast(
            "job.progress",
            {
                "take_id": take_id,
                "stage": "chaining",
                "step": 1,
                "total_steps": 1,
                "eta_sec": None,
            },
        )

        short_uuid = uuid.uuid4().hex[:8]
        frame_rel_path = f"inputs/frames/chain_{take_id}_{short_uuid}.png"
        dest_png = await asyncio.to_thread(
            assert_within_root,
            project_root / frame_rel_path,
            project_root,
        )
        frame_info = await extract_last_frame_png(final_mp4_path, dest_png)

        frame_asset_id = f"asset_{uuid.uuid4().hex[:12]}"
        drift_metrics: dict[str, float] | None = None
        try:
            if anchor_frame_asset_id is not None:
                try:
                    anchor_asset: dict[str, Any] | None = await self.repo.get_asset(
                        anchor_frame_asset_id,
                        project_id=project_id,
                    )
                except ResourceNotFoundError:
                    anchor_asset = None
                    anchor_frame_asset_id = None

                if anchor_asset is not None:
                    anchor_path, anchor_exists = await asyncio.to_thread(
                        _resolve_contained_existing_file_sync,
                        project_root,
                        str(anchor_asset["rel_path"]),
                    )
                    if anchor_exists:
                        drift_metrics = await match_frame_color_lab_async(
                            dest_png,
                            anchor_path,
                            dest_png,
                            strength=ANCHOR_DRIFT_MATCH_STRENGTH,
                        )

            frame_sha256 = (
                await compute_sha256(dest_png)
                if drift_metrics is not None
                else str(frame_info["sha256"])
            )
            frame_file_size_bytes = (
                await asyncio.to_thread(_stat_size_sync, dest_png)
                if drift_metrics is not None
                else int(frame_info["file_size_bytes"])
            )

            await self.repo.create_asset(
                asset_id=frame_asset_id,
                project_id=project_id,
                kind="start_frame",
                rel_path=frame_rel_path,
                sha256=frame_sha256,
                width=(int(frame_info["width"]) if frame_info.get("width") is not None else None),
                height=(
                    int(frame_info["height"]) if frame_info.get("height") is not None else None
                ),
                duration_ms=None,
                fps=None,
                file_size_bytes=frame_file_size_bytes,
            )
        except BaseException:
            await asyncio.to_thread(_unlink_if_exists_sync, dest_png)
            raise

        engine_backend = str(merged_params.get("engine_backend") or "wan22_i2v")
        audio_mode = _resolve_audio_mode(merged_params, engine_backend)
        raw_audio_neg = merged_params.get("audio_negative_prompt")
        audio_negative_prompt = (
            str(raw_audio_neg) if isinstance(raw_audio_neg, str) else DEFAULT_AUDIO_NEGATIVE_PROMPT
        )
        raw_char_refs = merged_params.get("character_ref_asset_ids")
        char_refs = (
            [str(item).strip() for item in raw_char_refs if isinstance(item, str) and item.strip()]
            if isinstance(raw_char_refs, list)
            else []
        )[:3]
        raw_lens = _as_int(merged_params.get("lens_mm"), 35)
        lens_mm = raw_lens if raw_lens in _VALID_LENS_MM else 35
        raw_duration = _as_int(merged_params.get("duration_sec"), 5)
        duration_sec = raw_duration if raw_duration in _VALID_DURATION_SEC else 5
        raw_interp = _as_int(merged_params.get("interpolate_fps"), 0)
        interpolate_fps = raw_interp if raw_interp in _VALID_INTERPOLATE_FPS else 0
        raw_motion = _as_float(merged_params.get("motion_intensity"), 0.85)
        motion_intensity = max(0.2, min(1.5, raw_motion))

        child_params = ShotParams.model_validate(
            {
                "motion_intensity": motion_intensity,
                "speed_curve": str(merged_params.get("speed_curve") or "ease_in_out"),
                "lens_mm": lens_mm,
                "duration_sec": duration_sec,
                "quality_mode": str(merged_params.get("quality_mode") or "fast_draft"),
                "aspect_ratio": str(merged_params.get("aspect_ratio") or "16:9"),
                "fps": max(8, min(60, _as_int(merged_params.get("fps"), 16))),
                "seed": None,
                "engine_backend": engine_backend,
                "audio_mode": audio_mode,
                "audio_prompt": str(merged_params.get("audio_prompt") or ""),
                "audio_negative_prompt": audio_negative_prompt,
                "audio_steps": max(
                    8,
                    min(50, _as_int(merged_params.get("audio_steps"), DEFAULT_AUDIO_STEPS)),
                ),
                "audio_cfg": max(
                    1.0,
                    min(10.0, _as_float(merged_params.get("audio_cfg"), DEFAULT_AUDIO_CFG)),
                ),
                "auto_extend_count": 0,
                "enable_audio": audio_mode != "off",
                "output_resolution": merged_params.get("output_resolution"),
                "upscale_engine": str(merged_params.get("upscale_engine") or "seedvr2_3b"),
                "upscale_2x": bool(merged_params.get("upscale_2x", False)),
                "interpolate_fps": interpolate_fps,
                "crop_box": None,
                "camera_trajectory": merged_params.get("camera_trajectory"),
                "source_video_asset_id": (
                    merged_params.get("source_video_asset_id")
                    if engine_backend == RECAMMASTER_BACKEND
                    else None
                ),
                "character_ref_asset_ids": char_refs,
                "visual_style": str(merged_params.get("visual_style") or "custom_raw"),
                "subtle_film_grain": bool(merged_params.get("subtle_film_grain", False)),
                "simulate_oom": False,
            }
        )

        child_title = build_continuation_title(str(latest_shot.get("title") or "Shot"))
        child_shot_id = f"shot_{uuid.uuid4().hex[:12]}"
        child_shot = await self.repo.create_shot(
            shot_id=child_shot_id,
            project_id=project_id,
            title=child_title,
            start_frame_asset_id=frame_asset_id,
            anchor_frame_asset_id=anchor_frame_asset_id,
            parent_shot_id=str(latest_shot["id"]),
            parent_take_id=take_id,
            prompt=str(latest_shot.get("prompt") or ""),
            negative_prompt=str(latest_shot.get("negative_prompt") or ""),
            preset_id=str(latest_shot["preset_id"]),
            params_json=child_params.model_dump_json(),
            insert_after_sort_order=int(latest_shot["sort_order"]),
        )

        await self.hub.broadcast(
            "shot.created",
            {
                "project_id": project_id,
                "shot_id": str(child_shot["id"]),
                "parent_shot_id": str(latest_shot["id"]),
                "parent_take_id": take_id,
                "sort_order": int(child_shot["sort_order"]),
            },
        )

        tier = str(take["tier_profile"])
        typed_tier = _coerce_tier(tier)
        next_seed = secrets.randbelow(_MAX_SEED_EXCLUSIVE)
        next_params_dict = child_params.model_dump()
        next_stage1_params = {
            **next_params_dict,
            "audio_mode": audio_mode,
            "enable_audio": audio_mode == "ltx_native",
        }
        next_effective_shot = {**child_shot, "params": next_stage1_params}
        start_frame_name = Path(frame_rel_path).name
        raw_source_video_filename = resolved_params.get("source_video_filename")
        source_video_filename = (
            str(raw_source_video_filename)
            if engine_backend == RECAMMASTER_BACKEND
            and isinstance(raw_source_video_filename, str)
            and raw_source_video_filename.strip()
            else None
        )

        if self.compiler is not None:
            next_use_ltx_lora = (
                await self._resolve_ltx_camera_lora_enabled(next_params_dict)
                if engine_backend == LTX_BACKEND
                else True
            )
            next_compiled = self.compiler.compile_i2v(
                shot=next_effective_shot,
                preset=preset,
                tier=typed_tier,
                seed=next_seed,
                start_frame_name=start_frame_name,
                source_video_filename=source_video_filename,
                use_ltx_camera_lora=next_use_ltx_lora,
            )
            next_workflow_hash = next_compiled.workflow_hash
            next_resolved = dict(next_compiled.resolved_params)
        else:
            _, next_workflow_hash, next_resolved = compile_basic_graph(
                shot=next_effective_shot,
                preset=preset,
                tier=tier,
                seed=next_seed,
                start_frame_name=start_frame_name,
                source_video_filename=source_video_filename,
            )

        next_resolved.setdefault("motion_intensity", child_params.motion_intensity)
        next_resolved["engine_backend"] = engine_backend
        next_resolved["audio_mode"] = audio_mode
        next_resolved["audio_prompt"] = child_params.audio_prompt
        next_resolved["audio_negative_prompt"] = child_params.audio_negative_prompt
        next_resolved["audio_steps"] = child_params.audio_steps
        next_resolved["audio_cfg"] = child_params.audio_cfg
        next_resolved["auto_extend_count"] = 0
        next_resolved["enable_audio"] = audio_mode != "off"
        next_resolved["upscale_2x"] = child_params.upscale_2x
        next_resolved["interpolate_fps"] = child_params.interpolate_fps
        next_resolved["chain_remaining"] = max(0, effective_chain_remaining - 1)
        if drift_metrics is not None:
            next_resolved["drift_correction"] = dict(drift_metrics)
        if engine_backend in TRAJECTORY_BACKENDS and next_resolved.get("trajectory_frames") is None:
            next_resolved["trajectory_frames"] = _as_int(next_resolved.get("frame_count"), 0)
        if engine_backend == RECAMMASTER_BACKEND and child_params.source_video_asset_id is not None:
            next_resolved["source_video_asset_id"] = child_params.source_video_asset_id
            if source_video_filename is not None:
                next_resolved.setdefault("source_video_filename", source_video_filename)

        raw_chain_group = take.get("chain_group_id")
        next_chain_group_id = (
            str(raw_chain_group)
            if isinstance(raw_chain_group, str) and raw_chain_group.strip()
            else f"chain_{take_id}"
        )
        next_chain_index = _as_int(take.get("chain_index"), 0) + 1
        next_take_id = f"take_{uuid.uuid4().hex[:12]}"

        await self.repo.create_take(
            take_id=next_take_id,
            shot_id=child_shot_id,
            tier_profile=tier,
            engine_id=str(take["engine_id"]),
            seed=next_seed,
            workflow_hash=next_workflow_hash,
            resolved_params_json=json.dumps(next_resolved),
            status="queued",
            chain_group_id=next_chain_group_id,
            chain_index=next_chain_index,
        )
        await self.hub.broadcast(
            "job.state_changed",
            {"take_id": next_take_id, "status": "queued"},
        )
        self.notify()

    async def _resolve_active_tier(self) -> HardwareTierId:
        tier_override = await asyncio.to_thread(_read_persisted_tier_override_sync, self.config)
        if tier_override is not None:
            return tier_override
        if self.adapter.engine_id == "mock" or self.config.engine == "mock":
            return "tier_mid_12g"
        hardware = await probe_hardware(
            mock_mode=False,
            disk_path=self.config.resolved_projects_root,
            tier_override=None,
        )
        return hardware.active_tier

    async def _check_film_should_halt(self, film_id: str) -> bool:
        if self._stop_event.is_set():
            return True
        try:
            latest_job = await self.repo.get_film_job(film_id)
        except ResourceNotFoundError:
            return True
        return str(latest_job.get("status") or "") in {"cancelled", "paused"}

    async def _fail_film_job(
        self,
        *,
        film_id: str,
        project_id: str,
        error_message: str,
        current_shot_index: int,
        completed_shots_count: int,
        total_shots_count: int,
    ) -> None:
        if self._stop_event.is_set():
            return
        try:
            latest_job = await self.repo.get_film_job(film_id)
        except ResourceNotFoundError:
            return
        if str(latest_job.get("status") or "") in {"cancelled", "paused"}:
            return

        cleaned_message = error_message.strip() or "Film generation failed unexpectedly."
        await self.repo.update_film_job(
            film_id,
            {
                "status": "failed",
                "error_message": cleaned_message,
                "current_shot_index": current_shot_index,
                "completed_shots_count": completed_shots_count,
            },
        )
        await self.hub.broadcast(
            "film.state_changed",
            {
                "film_id": film_id,
                "project_id": project_id,
                "status": "failed",
                "current_shot_index": current_shot_index,
                "completed_shots_count": completed_shots_count,
                "total_shots_count": total_shots_count,
                "error_message": cleaned_message,
            },
        )

    def _resolve_film_beat_preset(self, raw_preset_id: str) -> tuple[str, dict[str, Any]]:
        cleaned = raw_preset_id.strip() or "dolly_push_in"
        preset = self._preset_lookup(cleaned)
        if preset is not None:
            return cleaned, preset
        fallback = self._preset_lookup("dolly_push_in")
        if fallback is not None:
            logger.warning(
                "Film beat preset '%s' was not found; falling back to 'dolly_push_in'.",
                cleaned,
            )
            return "dolly_push_in", fallback
        raise InvalidPresetError(f"Camera preset '{cleaned}' was not found.")

    async def _resolve_film_character_refs(
        self,
        *,
        project_id: str,
        project_root: Path,
        raw_ref_ids: list[str],
    ) -> tuple[list[str], list[Path]]:
        valid_ids: list[str] = []
        valid_paths: list[Path] = []
        seen: set[str] = set()
        for raw_id in raw_ref_ids:
            cleaned = raw_id.strip()
            if not cleaned or cleaned in seen:
                continue
            try:
                ref_asset = await self.repo.get_asset(cleaned, project_id=project_id)
            except ResourceNotFoundError:
                logger.warning(
                    "Skipping missing character reference asset during film execution.",
                    extra={"project_id": project_id, "asset_id": cleaned},
                )
                continue
            if str(ref_asset.get("kind") or "") != "character_ref":
                continue
            ref_path, exists = await asyncio.to_thread(
                _resolve_contained_existing_file_sync,
                project_root,
                str(ref_asset["rel_path"]),
            )
            if not exists:
                logger.warning(
                    "Skipping character reference asset whose file is missing on disk.",
                    extra={"project_id": project_id, "asset_id": cleaned},
                )
                continue
            seen.add(cleaned)
            valid_ids.append(cleaned)
            valid_paths.append(ref_path)
            if len(valid_ids) >= 3:
                break
        return valid_ids, valid_paths

    async def _find_completed_take_for_shot(
        self,
        *,
        shot: dict[str, Any],
        project_id: str,
        project_root: Path,
    ) -> tuple[dict[str, Any], Path] | None:
        existing_takes = await self.repo.list_takes_for_shot(str(shot["id"]))
        hero_take_id = shot.get("hero_take_id")
        ordered_takes = sorted(
            existing_takes,
            key=lambda item: (
                0 if hero_take_id is not None and str(item["id"]) == str(hero_take_id) else 1
            ),
        )
        for take_row in ordered_takes:
            if str(take_row.get("status") or "") != "completed":
                continue
            raw_asset_id = take_row.get("asset_id")
            if not isinstance(raw_asset_id, str) or not raw_asset_id.strip():
                continue
            try:
                asset_row = await self.repo.get_asset(raw_asset_id.strip(), project_id=project_id)
            except ResourceNotFoundError:
                continue
            mp4_path, exists = await asyncio.to_thread(
                _resolve_contained_existing_file_sync,
                project_root,
                str(asset_row["rel_path"]),
            )
            if exists:
                return take_row, mp4_path
        return None

    async def _prepare_film_beat_start_frame(
        self,
        *,
        film_id: str,
        film_short: str,
        project: dict[str, Any],
        project_id: str,
        project_root: Path,
        idx: int,
        beat_title: str,
        beat_prompt: str,
        beat_neg: str,
        aspect_ratio: str,
        active_tier: HardwareTierId,
        visual_style: VisualStyle,
        character_ref_paths: list[Path],
        base_seed: int,
        can_chain: bool,
        prev_take_video_path: Path | None,
        prev_anchor_asset_id: str | None,
        completed_shots_count: int,
        total_shots_count: int,
    ) -> tuple[str, str, dict[str, float] | None]:
        if can_chain and prev_take_video_path is not None:
            await self.hub.broadcast(
                "film.progress",
                {
                    "film_id": film_id,
                    "project_id": project_id,
                    "stage": "chaining_start_frame",
                    "current_shot_index": idx,
                    "completed_shots_count": completed_shots_count,
                    "total_shots_count": total_shots_count,
                    "shot_title": beat_title,
                },
            )
            frame_rel_path = f"inputs/frames/film_{film_short}_s{idx + 1}_chain.png"
            dest_png = await asyncio.to_thread(
                assert_within_root,
                project_root / frame_rel_path,
                project_root,
            )
            frame_info = await extract_last_frame_png(prev_take_video_path, dest_png)
            drift_metrics: dict[str, float] | None = None
            resolved_anchor_id = prev_anchor_asset_id
            start_frame_asset_id = f"asset_{uuid.uuid4().hex[:12]}"
            try:
                if resolved_anchor_id is not None:
                    try:
                        anchor_asset: dict[str, Any] | None = await self.repo.get_asset(
                            resolved_anchor_id,
                            project_id=project_id,
                        )
                    except ResourceNotFoundError:
                        anchor_asset = None
                        resolved_anchor_id = None

                    if anchor_asset is not None:
                        anchor_path, anchor_exists = await asyncio.to_thread(
                            _resolve_contained_existing_file_sync,
                            project_root,
                            str(anchor_asset["rel_path"]),
                        )
                        if anchor_exists:
                            drift_metrics = await match_frame_color_lab_async(
                                dest_png,
                                anchor_path,
                                dest_png,
                                strength=ANCHOR_DRIFT_MATCH_STRENGTH,
                            )

                frame_sha256 = (
                    await compute_sha256(dest_png)
                    if drift_metrics is not None
                    else str(frame_info["sha256"])
                )
                frame_size_bytes = (
                    await asyncio.to_thread(_stat_size_sync, dest_png)
                    if drift_metrics is not None
                    else int(frame_info["file_size_bytes"])
                )
                await self.repo.create_asset(
                    asset_id=start_frame_asset_id,
                    project_id=project_id,
                    kind="start_frame",
                    rel_path=frame_rel_path,
                    sha256=frame_sha256,
                    width=_optional_positive_int(frame_info.get("width")),
                    height=_optional_positive_int(frame_info.get("height")),
                    duration_ms=None,
                    fps=None,
                    file_size_bytes=frame_size_bytes,
                )
            except BaseException:
                await asyncio.to_thread(_unlink_if_exists_sync, dest_png)
                raise

            anchor_frame_asset_id = resolved_anchor_id or start_frame_asset_id
            return start_frame_asset_id, anchor_frame_asset_id, drift_metrics

        await self.hub.broadcast(
            "film.progress",
            {
                "film_id": film_id,
                "project_id": project_id,
                "stage": "generating_start_frame",
                "current_shot_index": idx,
                "completed_shots_count": completed_shots_count,
                "total_shots_count": total_shots_count,
                "shot_title": beat_title,
            },
        )
        sf_seed = (base_seed + idx * 101) % _MAX_SEED_EXCLUSIVE
        gen = await self.execute_start_frame_generation(
            project=project,
            prompt=beat_prompt or beat_title,
            negative_prompt=beat_neg,
            aspect_ratio=aspect_ratio,
            tier=active_tier,
            seed=sf_seed,
            character_ref_paths=character_ref_paths,
            visual_style=visual_style,
            subtle_film_grain=(visual_style == "live_action_realism"),
        )
        start_frame_asset_id = str(gen["asset_id"])
        sf_rel_path = str(gen["rel_path"])
        sf_output_path = await asyncio.to_thread(
            assert_within_root,
            Path(gen["output_path"]),
            project_root,
        )
        sf_sidecar_path = await asyncio.to_thread(
            assert_within_root,
            sf_output_path.with_suffix(".json"),
            project_root,
        )
        try:
            sf_probe = await probe_media(sf_output_path)
            sf_sha256 = await compute_sha256(sf_output_path)
            sf_size_bytes = await asyncio.to_thread(_stat_size_sync, sf_output_path)
            await write_sidecar_json(
                sf_sidecar_path,
                {
                    "asset_id": start_frame_asset_id,
                    "film_id": film_id,
                    "project_id": project_id,
                    "rel_path": sf_rel_path,
                    "sha256": sf_sha256,
                    "file_size_bytes": sf_size_bytes,
                    "width": _optional_positive_int(sf_probe.get("width")),
                    "height": _optional_positive_int(sf_probe.get("height")),
                    "aspect_ratio": aspect_ratio,
                    "model_used": str(gen.get("model_used") or ""),
                    "tier_profile": active_tier,
                    "seed": sf_seed,
                    "workflow_hash": str(gen.get("workflow_hash") or ""),
                    "prompt": beat_prompt or beat_title,
                    "negative_prompt": beat_neg,
                    "visual_style": visual_style,
                    "subtle_film_grain": visual_style == "live_action_realism",
                },
            )
            await self.repo.create_asset(
                asset_id=start_frame_asset_id,
                project_id=project_id,
                kind="start_frame",
                rel_path=sf_rel_path,
                sha256=sf_sha256,
                width=_optional_positive_int(sf_probe.get("width")),
                height=_optional_positive_int(sf_probe.get("height")),
                duration_ms=None,
                fps=None,
                file_size_bytes=sf_size_bytes,
            )
        except BaseException:
            await asyncio.to_thread(_unlink_if_exists_sync, sf_sidecar_path)
            await asyncio.to_thread(_unlink_if_exists_sync, sf_output_path)
            raise

        return start_frame_asset_id, start_frame_asset_id, None

    async def _prepare_or_reuse_film_take(
        self,
        *,
        film_id: str,
        project_id: str,
        shot_row: dict[str, Any],
        preset: dict[str, Any],
        active_tier: HardwareTierId,
        idx: int,
        base_seed: int,
        drift_metrics: dict[str, float] | None,
    ) -> dict[str, Any]:
        shot_id = str(shot_row["id"])
        existing_takes = await self.repo.list_takes_for_shot(shot_id)
        for existing_take in existing_takes:
            if str(existing_take.get("status") or "") == "queued":
                return existing_take

        shot_params_dict = _extract_shot_params(shot_row)
        engine_backend = str(shot_params_dict.get("engine_backend") or "wan22_i2v")
        audio_mode = _resolve_audio_mode(shot_params_dict, engine_backend)
        take_seed = (base_seed + idx * 101 + 17) % _MAX_SEED_EXCLUSIVE

        start_frame_name: str | None = None
        raw_sf_id = shot_row.get("start_frame_asset_id")
        if isinstance(raw_sf_id, str) and raw_sf_id.strip():
            sf_asset = await self.repo.get_asset(raw_sf_id.strip(), project_id=project_id)
            start_frame_name = Path(str(sf_asset["rel_path"])).name

        stage1_params = {
            **shot_params_dict,
            "audio_mode": audio_mode,
            "enable_audio": audio_mode == "ltx_native",
            "auto_extend_count": 0,
        }
        effective_shot = {**shot_row, "params": stage1_params}

        if self.compiler is not None:
            use_ltx_lora = (
                await self._resolve_ltx_camera_lora_enabled(shot_params_dict)
                if engine_backend == LTX_BACKEND
                else True
            )
            compiled = self.compiler.compile_i2v(
                shot=effective_shot,
                preset=preset,
                tier=active_tier,
                seed=take_seed,
                start_frame_name=start_frame_name,
                use_ltx_camera_lora=use_ltx_lora,
            )
            workflow_hash = compiled.workflow_hash
            initial_resolved = dict(compiled.resolved_params)
        else:
            _, workflow_hash, initial_resolved = compile_basic_graph(
                shot=effective_shot,
                preset=preset,
                tier=active_tier,
                seed=take_seed,
                start_frame_name=start_frame_name,
            )

        initial_resolved["engine_backend"] = engine_backend
        initial_resolved["audio_mode"] = audio_mode
        initial_resolved["audio_prompt"] = str(shot_params_dict.get("audio_prompt") or "")
        initial_resolved["audio_negative_prompt"] = str(
            shot_params_dict.get("audio_negative_prompt") or DEFAULT_AUDIO_NEGATIVE_PROMPT
        )
        initial_resolved["audio_steps"] = max(
            8,
            min(50, _as_int(shot_params_dict.get("audio_steps"), DEFAULT_AUDIO_STEPS)),
        )
        initial_resolved["audio_cfg"] = max(
            1.0,
            min(10.0, _as_float(shot_params_dict.get("audio_cfg"), DEFAULT_AUDIO_CFG)),
        )
        initial_resolved["enable_audio"] = audio_mode != "off"
        initial_resolved["output_resolution"] = shot_params_dict.get("output_resolution")
        initial_resolved["upscale_engine"] = str(
            shot_params_dict.get("upscale_engine") or "seedvr2_3b"
        )
        initial_resolved["visual_style"] = str(
            shot_params_dict.get("visual_style") or "live_action_realism"
        )
        initial_resolved["subtle_film_grain"] = bool(
            shot_params_dict.get("subtle_film_grain", False)
        )
        initial_resolved["auto_extend_count"] = 0
        initial_resolved["chain_remaining"] = 0
        if drift_metrics is not None:
            initial_resolved["drift_correction"] = dict(drift_metrics)

        take_id = f"take_{uuid.uuid4().hex[:12]}"
        take_row = await self.repo.create_take(
            take_id=take_id,
            shot_id=shot_id,
            tier_profile=active_tier,
            engine_id=self.adapter.engine_id,
            seed=take_seed,
            workflow_hash=workflow_hash,
            resolved_params_json=json.dumps(initial_resolved),
            status="queued",
            chain_group_id=film_id,
            chain_index=idx,
        )
        await self.hub.broadcast(
            "job.state_changed",
            {"take_id": take_id, "status": "queued"},
        )
        return take_row

    async def _synthesize_film_voiceover(
        self,
        *,
        project_id: str,
        project_root: Path,
        film_short: str,
        script: str,
        voice_id: str,
    ) -> tuple[str, Path, str | None, str | None]:
        cleaned_script = script.strip()
        if not cleaned_script:
            raise RequestValidationError("Film voiceover script must not be blank.")

        cleaned_voice_id = voice_id.strip() or _DEFAULT_FILM_VOICE_ID
        known_voice_ids = {profile.voice_id for profile in KOKORO_VOICES}
        if cleaned_voice_id not in known_voice_ids:
            raise RequestValidationError(
                f"Unsupported voice_id '{cleaned_voice_id}'. Choose one of: "
                f"{', '.join(sorted(known_voice_ids))}."
            )

        await asyncio.to_thread(_prepare_audio_dir_sync, project_root)
        vo_rel_path = f"inputs/audio/film_{film_short}_vo.wav"
        vo_wav_path = await asyncio.to_thread(
            assert_within_root,
            project_root / vo_rel_path,
            project_root,
        )
        vo_srt_path = await asyncio.to_thread(
            assert_within_root,
            vo_wav_path.with_suffix(".srt"),
            project_root,
        )

        models_dir = await asyncio.to_thread(_resolve_models_dir_sync, self.config)
        mock_mode = self.adapter.engine_id == "mock"
        vo_asset_id = f"asset_{uuid.uuid4().hex[:12]}"

        try:
            try:
                result: VoiceoverResult = await asyncio.to_thread(
                    synthesize_voiceover,
                    cleaned_script,
                    voice_id=cleaned_voice_id,
                    models_dir=models_dir,
                    output_wav=vo_wav_path,
                    speed=1.0,
                    mock_mode=mock_mode,
                )
            except ValueError as exc:
                raise RequestValidationError(str(exc)) from exc

            raw_segments: list[SubtitleSegment] = list(result.segments)
            srt_text = format_srt(raw_segments)
            if raw_segments:
                await asyncio.to_thread(write_srt_file, raw_segments, vo_srt_path)
            elif srt_text.strip():
                await asyncio.to_thread(vo_srt_path.write_text, srt_text, "utf-8")

            wav_sha256 = await compute_sha256(vo_wav_path)
            wav_size_bytes = await asyncio.to_thread(_stat_size_sync, vo_wav_path)
            wav_probe = await probe_media(vo_wav_path)
            probed_duration_ms = _optional_positive_int(wav_probe.get("duration_ms"))
            if probed_duration_ms is not None:
                duration_ms: int | None = probed_duration_ms
            else:
                dur_sec = max(0.0, float(result.duration_sec))
                duration_ms = max(1, round(dur_sec * 1000.0)) if dur_sec > 0.0 else None

            await self.repo.create_asset(
                asset_id=vo_asset_id,
                project_id=project_id,
                kind="voiceover",
                rel_path=vo_rel_path,
                sha256=wav_sha256,
                duration_ms=duration_ms,
                file_size_bytes=wav_size_bytes,
            )

            srt_asset_id: str | None = None
            if await asyncio.to_thread(_is_file_sync, vo_srt_path):
                srt_size_bytes = await asyncio.to_thread(_stat_size_sync, vo_srt_path)
                if srt_size_bytes > 0:
                    srt_asset_id = f"asset_{uuid.uuid4().hex[:12]}"
                    srt_sha256 = await compute_sha256(vo_srt_path)
                    srt_rel_path = vo_srt_path.relative_to(project_root).as_posix()
                    await self.repo.create_asset(
                        asset_id=srt_asset_id,
                        project_id=project_id,
                        kind="subtitle",
                        rel_path=srt_rel_path,
                        sha256=srt_sha256,
                        file_size_bytes=srt_size_bytes,
                    )
        except BaseException:
            await asyncio.to_thread(_unlink_if_exists_sync, vo_srt_path)
            await asyncio.to_thread(_unlink_if_exists_sync, vo_wav_path)
            raise

        return vo_asset_id, vo_wav_path, srt_asset_id, (srt_text if srt_text.strip() else None)

    async def _generate_film_music(
        self,
        *,
        project_id: str,
        project_root: Path,
        film_short: str,
        prompt: str,
        duration_sec: float,
        seed: int,
    ) -> tuple[str, Path]:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise RequestValidationError("Film music prompt must not be blank.")

        audio_dir = await asyncio.to_thread(_prepare_audio_dir_sync, project_root)
        music_rel_path = f"inputs/audio/film_{film_short}_music.wav"
        music_wav_path = await asyncio.to_thread(
            assert_within_root,
            project_root / music_rel_path,
            project_root,
        )
        music_asset_id = f"asset_{uuid.uuid4().hex[:12]}"
        raw_output_path: Path | None = None

        try:
            if self.adapter.engine_id == "mock":
                await asyncio.to_thread(
                    _synthesize_mock_music_pad_wav_sync,
                    music_wav_path,
                    prompt=cleaned_prompt,
                    duration_sec=duration_sec,
                    bpm=84,
                    keyscale="D minor",
                    seed=seed,
                )
            else:
                models_dir = await asyncio.to_thread(_resolve_models_dir_sync, self.config)
                acestep_installed = await asyncio.to_thread(
                    _is_acestep_installed_sync,
                    models_dir,
                    self.config.home_dir,
                )
                if not acestep_installed:
                    raise ModelMissingError(
                        f"ACE-Step 1.5 Turbo AIO checkpoint ('{ACESTEP15_MODEL_ID}') is not "
                        "installed. Download it from Models before generating music scores.",
                        primary_action="Download ACE-Step 1.5 Turbo AIO",
                        diagnostic_detail=f"Missing checkpoints/{ACESTEP15_FILENAME}",
                    )

                async with self._gpu_lock:
                    try:
                        await self.adapter.free_memory(unload_models=True)
                        self._eviction_count += 1
                        self._last_model_signature = None
                    except (RigSlateError, RuntimeError, OSError):
                        logger.warning(
                            "Failed to flush VRAM before film music generation",
                            extra={"project_id": project_id, "film_short": film_short},
                        )

                    compiler = self.compiler or WorkflowCompiler(
                        resolve_repo_root() / "engine" / "workflows"
                    )
                    compiled = compiler.compile_acestep_music_graph(
                        prompt=cleaned_prompt,
                        duration_sec=duration_sec,
                        bpm=84,
                        keyscale="D minor",
                        seed=seed,
                        lyrics="[Instrumental]",
                        steps=_ACESTEP_STEPS,
                        filename_prefix=f"rigslate_film_music_{film_short}",
                    )

                    prompt_id = await self.adapter.submit(
                        compiled.graph,
                        client_id=f"rigslate-film-music-{music_asset_id}",
                    )
                    output_ref: OutputRef | None = None
                    oom_message: str | None = None
                    engine_error_code: str | None = None
                    engine_error_message: str | None = None

                    try:
                        async for event in self.adapter.stream_events(prompt_id):
                            if event.kind == "completed":
                                output_ref = event.output_ref
                                break
                            if event.kind == "error":
                                msg = (
                                    event.error_message
                                    or "Music generation failed in inference engine."
                                )
                                if event.error_code == "CUDA_OOM" or "out of memory" in msg.lower():
                                    oom_message = msg
                                    break
                                engine_error_code = event.error_code or "AUDIO_SYNTHESIS_FAILED"
                                engine_error_message = msg
                                break
                    except CudaOutOfMemoryError as exc:
                        oom_message = exc.message

                    if oom_message is not None:
                        with contextlib.suppress(RigSlateError, RuntimeError, OSError):
                            await self.adapter.free_memory(unload_models=True)
                            self._eviction_count += 1
                            self._last_model_signature = None
                        raise CudaOutOfMemoryError(oom_message)

                    if engine_error_code is not None:
                        raise AudioSynthesisError(
                            engine_error_message or "ACE-Step 1.5 music generation failed.",
                            error_code=engine_error_code,
                        )

                    if output_ref is None:
                        raise AudioSynthesisError(
                            "Inference engine completed without returning a music audio file."
                        )

                    raw_ext = Path(output_ref.filename).suffix.lower() or ".flac"
                    raw_output_path = await asyncio.to_thread(
                        assert_within_root,
                        audio_dir / f".{music_asset_id}_raw{raw_ext}",
                        project_root,
                    )
                    await self.adapter.fetch_output(output_ref, raw_output_path)
                    await _convert_audio_to_stereo_wav_atomic(raw_output_path, music_wav_path)
                    with contextlib.suppress(RigSlateError, RuntimeError, OSError):
                        await self.adapter.free_memory(unload_models=True)
                        self._eviction_count += 1
                        self._last_model_signature = None

            wav_sha256 = await compute_sha256(music_wav_path)
            wav_size_bytes = await asyncio.to_thread(_stat_size_sync, music_wav_path)
            wav_probe = await probe_media(music_wav_path)
            probed_duration_ms = _optional_positive_int(wav_probe.get("duration_ms"))
            duration_ms = (
                probed_duration_ms
                if probed_duration_ms is not None
                else max(1, round(float(duration_sec) * 1000.0))
            )

            await self.repo.create_asset(
                asset_id=music_asset_id,
                project_id=project_id,
                kind="music",
                rel_path=music_rel_path,
                sha256=wav_sha256,
                duration_ms=duration_ms,
                file_size_bytes=wav_size_bytes,
            )
        except BaseException:
            await asyncio.to_thread(_unlink_if_exists_sync, music_wav_path)
            raise
        finally:
            if raw_output_path is not None:
                await asyncio.to_thread(_unlink_if_exists_sync, raw_output_path)

        return music_asset_id, music_wav_path

    async def _process_film_job(self, film_job: dict[str, Any]) -> None:
        film_id = str(film_job["id"])
        try:
            latest_job = await self.repo.get_film_job(film_id)
        except ResourceNotFoundError:
            return

        initial_status = str(latest_job.get("status") or "")
        if initial_status not in {"queued", "running", "exporting"} or self._stop_event.is_set():
            return

        project_id = str(latest_job["project_id"])
        plan = _parse_json_dict_list(latest_job.get("plan_json"))
        shot_ids = _parse_json_str_list(latest_job.get("shot_ids_json"))
        raw_char_ref_ids = _parse_json_str_list(latest_job.get("character_ref_asset_ids_json"))
        visual_style = _coerce_visual_style(
            str(latest_job.get("visual_style") or "live_action_realism")
        )
        aspect_ratio = str(latest_job.get("aspect_ratio") or "16:9")
        raw_output_res = latest_job.get("output_resolution")
        output_resolution: str | None = (
            raw_output_res.strip().lower()
            if isinstance(raw_output_res, str) and raw_output_res.strip()
            else None
        )
        upscale_engine = (
            str(latest_job.get("upscale_engine") or "seedvr2_3b").strip().lower() or "seedvr2_3b"
        )
        engine_backend = str(latest_job.get("engine_backend") or "wan22_i2v").strip() or "wan22_i2v"
        raw_audio_mode = str(latest_job.get("audio_mode") or "off").strip().lower()
        audio_mode = raw_audio_mode if raw_audio_mode in VALID_AUDIO_MODES else "off"
        raw_crossfade_ms = _as_int(latest_job.get("audio_crossfade_ms"), 150)
        audio_crossfade_ms = raw_crossfade_ms if raw_crossfade_ms in VALID_AUDIO_CROSSFADE_MS else 0
        raw_vo_script = latest_job.get("voiceover_script")
        voiceover_script: str | None = (
            raw_vo_script.strip()
            if isinstance(raw_vo_script, str) and raw_vo_script.strip()
            else None
        )
        raw_voice_id = latest_job.get("voice_id")
        voice_id = (
            raw_voice_id.strip()
            if isinstance(raw_voice_id, str) and raw_voice_id.strip()
            else _DEFAULT_FILM_VOICE_ID
        )
        raw_music_prompt = latest_job.get("music_prompt")
        music_prompt: str | None = (
            raw_music_prompt.strip()
            if isinstance(raw_music_prompt, str) and raw_music_prompt.strip()
            else None
        )
        raw_lut_preset = latest_job.get("lut_preset")
        lut_preset = (
            raw_lut_preset.strip().lower()
            if isinstance(raw_lut_preset, str) and raw_lut_preset.strip()
            else "none"
        )
        raw_subtitle_mode = latest_job.get("subtitle_mode")
        subtitle_mode = (
            raw_subtitle_mode.strip().lower()
            if isinstance(raw_subtitle_mode, str) and raw_subtitle_mode.strip()
            else "off"
        )
        if subtitle_mode not in _VALID_SUBTITLE_MODES:
            subtitle_mode = "off"
        raw_delivery_aspect = latest_job.get("delivery_aspect")
        delivery_aspect = (
            raw_delivery_aspect.strip()
            if isinstance(raw_delivery_aspect, str) and raw_delivery_aspect.strip()
            else "source"
        )

        total_shots_count = len(plan)
        current_shot_index = _as_int(latest_job.get("current_shot_index"), 0)
        completed_shots_count = 0

        try:
            if not plan:
                await self._fail_film_job(
                    film_id=film_id,
                    project_id=project_id,
                    error_message="Film job has an empty shot plan.",
                    current_shot_index=0,
                    completed_shots_count=0,
                    total_shots_count=0,
                )
                return

            project = await self.repo.get_project(project_id)
            project_root = await asyncio.to_thread(_resolve_path_sync, str(project["root_dir"]))
            await ensure_project_dirs(project_root)

            active_tier = await self._resolve_active_tier()
            valid_char_ref_ids, character_ref_paths = await self._resolve_film_character_refs(
                project_id=project_id,
                project_root=project_root,
                raw_ref_ids=raw_char_ref_ids,
            )

            if await self._check_film_should_halt(film_id):
                return

            await self.repo.update_film_job(
                film_id,
                {
                    "status": "running",
                    "total_shots_count": total_shots_count,
                    "error_message": None,
                },
            )
            await self.hub.broadcast(
                "film.state_changed",
                {
                    "film_id": film_id,
                    "project_id": project_id,
                    "status": "running",
                    "current_shot_index": current_shot_index,
                    "completed_shots_count": _as_int(latest_job.get("completed_shots_count"), 0),
                    "total_shots_count": total_shots_count,
                },
            )

            film_short = _sanitize_film_slug_suffix(film_id)
            base_seed = int(hashlib.sha256(film_id.encode("utf-8")).hexdigest()[:8], 16) % (
                _MAX_SEED_EXCLUSIVE - 100_000
            )
            default_fps = max(8, min(60, _as_int(project.get("default_fps"), 16)))

            completed_clip_paths: list[tuple[str, Path, float]] = []
            prev_take_video_path: Path | None = None
            prev_anchor_asset_id: str | None = None
            prev_shot_id: str | None = None
            prev_take_id: str | None = None

            for idx, beat in enumerate(plan):
                current_shot_index = idx
                if await self._check_film_should_halt(film_id):
                    return

                beat_title = (
                    str(beat.get("title") or f"Shot {idx + 1}").strip()[:_MAX_SHOT_TITLE_LENGTH]
                    or f"Shot {idx + 1}"
                )
                beat_prompt = str(beat.get("prompt") or latest_job.get("prompt") or "").strip()
                beat_neg = str(beat.get("negative_prompt") or "").strip()
                beat_audio_prompt = str(beat.get("audio_prompt") or "").strip()
                raw_duration = _as_int(beat.get("duration_sec"), 5)
                duration_sec = 3 if raw_duration <= 3 else 5
                beat_preset_id, preset = self._resolve_film_beat_preset(
                    str(beat.get("preset_id") or "dolly_push_in")
                )

                existing_shot: dict[str, Any] | None = None
                if idx < len(shot_ids) and shot_ids[idx].strip():
                    try:
                        existing_shot = await self.repo.get_shot(
                            shot_ids[idx].strip(),
                            project_id=project_id,
                        )
                    except ResourceNotFoundError:
                        existing_shot = None

                # Crash-resume and zero-duplication check for already completed beats.
                if existing_shot is not None:
                    existing_shot_id = str(existing_shot["id"])
                    completed_pair = await self._find_completed_take_for_shot(
                        shot=existing_shot,
                        project_id=project_id,
                        project_root=project_root,
                    )
                    if completed_pair is not None:
                        completed_take, completed_mp4_path = completed_pair
                        completed_take_id = str(completed_take["id"])
                        if existing_shot.get("hero_take_id") != completed_take_id:
                            await self.repo.update_shot(
                                existing_shot_id,
                                {"hero_take_id": completed_take_id},
                            )
                        prev_take_video_path = completed_mp4_path
                        raw_existing_anchor = existing_shot.get(
                            "anchor_frame_asset_id"
                        ) or existing_shot.get("start_frame_asset_id")
                        prev_anchor_asset_id = (
                            str(raw_existing_anchor).strip()
                            if isinstance(raw_existing_anchor, str) and raw_existing_anchor.strip()
                            else None
                        )
                        prev_shot_id = existing_shot_id
                        prev_take_id = completed_take_id
                        completed_clip_paths.append(
                            (existing_shot_id, completed_mp4_path, float(duration_sec))
                        )
                        completed_shots_count += 1
                        if not await self._check_film_should_halt(film_id):
                            await self.repo.update_film_job(
                                film_id,
                                {
                                    "current_shot_index": idx + 1,
                                    "completed_shots_count": completed_shots_count,
                                },
                            )
                        continue

                # Reuse an existing valid start frame on crash resume when present.
                start_frame_asset_id: str | None = None
                anchor_frame_asset_id: str | None = None
                drift_metrics: dict[str, float] | None = None

                if existing_shot is not None:
                    raw_existing_sf = existing_shot.get("start_frame_asset_id")
                    if isinstance(raw_existing_sf, str) and raw_existing_sf.strip():
                        try:
                            existing_sf_asset: dict[str, Any] | None = await self.repo.get_asset(
                                raw_existing_sf.strip(),
                                project_id=project_id,
                            )
                        except ResourceNotFoundError:
                            existing_sf_asset = None
                        if existing_sf_asset is not None:
                            _, sf_exists = await asyncio.to_thread(
                                _resolve_contained_existing_file_sync,
                                project_root,
                                str(existing_sf_asset["rel_path"]),
                            )
                            if sf_exists:
                                start_frame_asset_id = raw_existing_sf.strip()
                                raw_anchor = (
                                    existing_shot.get("anchor_frame_asset_id")
                                    or start_frame_asset_id
                                )
                                anchor_frame_asset_id = (
                                    str(raw_anchor).strip()
                                    if isinstance(raw_anchor, str) and raw_anchor.strip()
                                    else start_frame_asset_id
                                )

                chain_from_previous = bool(beat.get("chain_from_previous", False))
                prev_video_exists = prev_take_video_path is not None and await asyncio.to_thread(
                    _is_file_sync,
                    prev_take_video_path,
                )
                can_chain = chain_from_previous and prev_video_exists

                if start_frame_asset_id is None:
                    (
                        start_frame_asset_id,
                        anchor_frame_asset_id,
                        drift_metrics,
                    ) = await self._prepare_film_beat_start_frame(
                        film_id=film_id,
                        film_short=film_short,
                        project=project,
                        project_id=project_id,
                        project_root=project_root,
                        idx=idx,
                        beat_title=beat_title,
                        beat_prompt=beat_prompt,
                        beat_neg=beat_neg,
                        aspect_ratio=aspect_ratio,
                        active_tier=active_tier,
                        visual_style=visual_style,
                        character_ref_paths=character_ref_paths,
                        base_seed=base_seed,
                        can_chain=can_chain,
                        prev_take_video_path=prev_take_video_path,
                        prev_anchor_asset_id=prev_anchor_asset_id,
                        completed_shots_count=completed_shots_count,
                        total_shots_count=total_shots_count,
                    )

                if existing_shot is None:
                    shot_params = ShotParams.model_validate(
                        {
                            "duration_sec": duration_sec,
                            "aspect_ratio": aspect_ratio,
                            "fps": default_fps,
                            "visual_style": visual_style,
                            "subtle_film_grain": visual_style == "live_action_realism",
                            "engine_backend": engine_backend,
                            "audio_mode": audio_mode,
                            "enable_audio": audio_mode != "off",
                            "audio_prompt": beat_audio_prompt,
                            "output_resolution": output_resolution,
                            "upscale_engine": upscale_engine,
                            "character_ref_asset_ids": valid_char_ref_ids,
                            "auto_extend_count": 0,
                        }
                    )
                    new_shot_id = f"shot_{uuid.uuid4().hex[:12]}"
                    shot_row = await self.repo.create_shot(
                        shot_id=new_shot_id,
                        project_id=project_id,
                        title=beat_title,
                        start_frame_asset_id=start_frame_asset_id,
                        anchor_frame_asset_id=anchor_frame_asset_id,
                        parent_shot_id=prev_shot_id if can_chain else None,
                        parent_take_id=prev_take_id if can_chain else None,
                        prompt=beat_prompt,
                        negative_prompt=beat_neg,
                        preset_id=beat_preset_id,
                        params_json=shot_params.model_dump_json(),
                    )
                    await self.hub.broadcast(
                        "shot.created",
                        {
                            "project_id": project_id,
                            "shot_id": new_shot_id,
                            "parent_shot_id": prev_shot_id if can_chain else None,
                            "parent_take_id": prev_take_id if can_chain else None,
                            "sort_order": int(shot_row["sort_order"]),
                        },
                    )
                else:
                    shot_row = existing_shot
                    shot_updates: dict[str, Any] = {}
                    if shot_row.get("start_frame_asset_id") != start_frame_asset_id:
                        shot_updates["start_frame_asset_id"] = start_frame_asset_id
                    if shot_row.get("anchor_frame_asset_id") != anchor_frame_asset_id:
                        shot_updates["anchor_frame_asset_id"] = anchor_frame_asset_id
                    if shot_updates:
                        shot_row = await self.repo.update_shot(str(shot_row["id"]), shot_updates)

                shot_id = str(shot_row["id"])
                while len(shot_ids) <= idx:
                    shot_ids.append("")
                shot_ids[idx] = shot_id

                if await self._check_film_should_halt(film_id):
                    return

                await self.repo.update_film_job(
                    film_id,
                    {
                        "shot_ids_json": json.dumps(shot_ids),
                        "current_shot_index": idx,
                    },
                )

                take_row = await self._prepare_or_reuse_film_take(
                    film_id=film_id,
                    project_id=project_id,
                    shot_row=shot_row,
                    preset=preset,
                    active_tier=active_tier,
                    idx=idx,
                    base_seed=base_seed,
                    drift_metrics=drift_metrics,
                )

                if await self._check_film_should_halt(film_id):
                    return

                take_id = str(take_row["id"])
                async with self._state_lock:
                    if self._stop_event.is_set():
                        return
                    take_row = await self.repo.update_take(
                        take_id,
                        {
                            "status": "preparing",
                            "started_at": _utc_now_iso(),
                        },
                    )
                    self._active_take_id = take_id

                await self.hub.broadcast(
                    "film.progress",
                    {
                        "film_id": film_id,
                        "project_id": project_id,
                        "stage": "rendering_shot",
                        "current_shot_index": idx,
                        "completed_shots_count": completed_shots_count,
                        "total_shots_count": total_shots_count,
                        "shot_id": shot_id,
                        "take_id": take_id,
                    },
                )

                try:
                    await self._process_take(take_row)
                finally:
                    async with self._state_lock:
                        if self._active_take_id == take_id:
                            self._active_take_id = None
                        self._cancelled_take_ids.discard(take_id)
                        self._cancel_notified.discard(take_id)

                if await self._check_film_should_halt(film_id):
                    return

                finished_take = await self.repo.get_take(take_id)
                finished_asset_id = finished_take.get("asset_id")
                if (
                    str(finished_take.get("status") or "") != "completed"
                    or not isinstance(finished_asset_id, str)
                    or not finished_asset_id.strip()
                ):
                    err_msg = (
                        str(finished_take.get("error_message") or "").strip()
                        or f"Shot {idx + 1} failed during film generation."
                    )
                    await self._fail_film_job(
                        film_id=film_id,
                        project_id=project_id,
                        error_message=err_msg,
                        current_shot_index=idx,
                        completed_shots_count=completed_shots_count,
                        total_shots_count=total_shots_count,
                    )
                    return

                await self.repo.update_shot(shot_id, {"hero_take_id": take_id})
                rendered_asset = await self.repo.get_asset(
                    finished_asset_id.strip(),
                    project_id=project_id,
                )
                rendered_mp4_path, mp4_exists = await asyncio.to_thread(
                    _resolve_contained_existing_file_sync,
                    project_root,
                    str(rendered_asset["rel_path"]),
                )
                if not mp4_exists:
                    await self._fail_film_job(
                        film_id=film_id,
                        project_id=project_id,
                        error_message=f"Rendered video for shot {idx + 1} was not found on disk.",
                        current_shot_index=idx,
                        completed_shots_count=completed_shots_count,
                        total_shots_count=total_shots_count,
                    )
                    return

                prev_take_video_path = rendered_mp4_path
                prev_anchor_asset_id = anchor_frame_asset_id
                prev_shot_id = shot_id
                prev_take_id = take_id
                completed_clip_paths.append((shot_id, rendered_mp4_path, float(duration_sec)))
                completed_shots_count += 1
                current_shot_index = idx + 1

                await self.repo.update_film_job(
                    film_id,
                    {
                        "shot_ids_json": json.dumps(shot_ids),
                        "current_shot_index": current_shot_index,
                        "completed_shots_count": completed_shots_count,
                    },
                )
                await self.hub.broadcast(
                    "film.progress",
                    {
                        "film_id": film_id,
                        "project_id": project_id,
                        "stage": "shot_completed",
                        "current_shot_index": current_shot_index,
                        "completed_shots_count": completed_shots_count,
                        "total_shots_count": total_shots_count,
                        "shot_id": shot_id,
                        "take_id": take_id,
                    },
                )

            if await self._check_film_should_halt(film_id):
                return

            if not completed_clip_paths:
                await self._fail_film_job(
                    film_id=film_id,
                    project_id=project_id,
                    error_message="No completed shot clips were available for final film export.",
                    current_shot_index=current_shot_index,
                    completed_shots_count=completed_shots_count,
                    total_shots_count=total_shots_count,
                )
                return

            await self.repo.update_film_job(
                film_id,
                {
                    "status": "exporting",
                    "current_shot_index": total_shots_count,
                    "completed_shots_count": completed_shots_count,
                },
            )
            await self.hub.broadcast(
                "film.state_changed",
                {
                    "film_id": film_id,
                    "project_id": project_id,
                    "status": "exporting",
                    "current_shot_index": total_shots_count,
                    "completed_shots_count": completed_shots_count,
                    "total_shots_count": total_shots_count,
                },
            )

            voiceover_asset_id: str | None = None
            voiceover_path: Path | None = None
            subtitle_asset_id: str | None = None
            vo_srt_text: str | None = None
            if voiceover_script is not None:
                if await self._check_film_should_halt(film_id):
                    return
                await self.hub.broadcast(
                    "film.progress",
                    {
                        "film_id": film_id,
                        "project_id": project_id,
                        "stage": "synthesizing_voiceover",
                        "current_shot_index": total_shots_count,
                        "completed_shots_count": completed_shots_count,
                        "total_shots_count": total_shots_count,
                    },
                )
                (
                    voiceover_asset_id,
                    voiceover_path,
                    subtitle_asset_id,
                    vo_srt_text,
                ) = await self._synthesize_film_voiceover(
                    project_id=project_id,
                    project_root=project_root,
                    film_short=film_short,
                    script=voiceover_script,
                    voice_id=voice_id,
                )

            music_asset_id: str | None = None
            music_path: Path | None = None
            if music_prompt is not None:
                if await self._check_film_should_halt(film_id):
                    return
                await self.hub.broadcast(
                    "film.progress",
                    {
                        "film_id": film_id,
                        "project_id": project_id,
                        "stage": "generating_music",
                        "current_shot_index": total_shots_count,
                        "completed_shots_count": completed_shots_count,
                        "total_shots_count": total_shots_count,
                    },
                )
                planned_music_dur = sum(dur for _, _, dur in completed_clip_paths)
                if planned_music_dur <= 0.0:
                    planned_music_dur = float(_as_int(latest_job.get("target_duration_sec"), 20))
                music_duration_sec = max(5.0, min(180.0, planned_music_dur))
                music_seed = (base_seed + 7919) % _MAX_SEED_EXCLUSIVE
                music_asset_id, music_path = await self._generate_film_music(
                    project_id=project_id,
                    project_root=project_root,
                    film_short=film_short,
                    prompt=music_prompt,
                    duration_sec=music_duration_sec,
                    seed=music_seed,
                )

            if await self._check_film_should_halt(film_id):
                return

            await self.hub.broadcast(
                "film.progress",
                {
                    "film_id": film_id,
                    "project_id": project_id,
                    "stage": "exporting_film",
                    "current_shot_index": total_shots_count,
                    "completed_shots_count": completed_shots_count,
                    "total_shots_count": total_shots_count,
                },
            )

            export_width, export_height = _resolve_film_export_dimensions(
                output_resolution,
                aspect_ratio,
                active_tier,
            )
            export_rel_path = f"exports/film_{film_short}.mp4"
            export_mp4_path = await asyncio.to_thread(
                assert_within_root,
                project_root / export_rel_path,
                project_root,
            )
            export_sidecar_path = await asyncio.to_thread(
                assert_within_root,
                export_mp4_path.with_suffix(".json"),
                project_root,
            )
            export_srt_path = await asyncio.to_thread(
                assert_within_root,
                export_mp4_path.with_suffix(".srt"),
                project_root,
            )
            clip_specs = [
                TimelineClipSpec(source_path=clip_path) for _, clip_path, _ in completed_clip_paths
            ]

            should_emit_srt = bool(vo_srt_text and subtitle_mode in {"srt", "burn"})
            effective_lut_preset = lut_preset if lut_preset != "none" else None
            effective_delivery_aspect = (
                delivery_aspect if delivery_aspect and delivery_aspect != "source" else None
            )

            reel_info = await export_rough_cut_reel(
                clip_specs,
                export_mp4_path,
                target_width=export_width,
                target_height=export_height,
                target_fps=24,
                include_audio_track=True,
                preserve_clip_audio=True,
                audio_crossfade_ms=audio_crossfade_ms,
                normalize_loudness=True,
                voiceover_path=voiceover_path,
                music_path=music_path,
                lut_preset=effective_lut_preset,
                subtitle_srt_text=(vo_srt_text if should_emit_srt else None),
                srt_output_path=(export_srt_path if should_emit_srt else None),
                burn_subtitles=(subtitle_mode == "burn" and bool(vo_srt_text)),
                delivery_aspect=effective_delivery_aspect,
                framing_mode="cover",
            )

            if await self._check_film_should_halt(film_id):
                return

            export_asset_id = f"asset_{uuid.uuid4().hex[:12]}"
            export_sha256 = await compute_sha256(export_mp4_path)
            export_probe = await probe_media(export_mp4_path)
            export_size_bytes = await asyncio.to_thread(_stat_size_sync, export_mp4_path)
            export_srt_exists = should_emit_srt and await asyncio.to_thread(
                _is_file_sync,
                export_srt_path,
            )
            srt_rel_path = (
                export_srt_path.relative_to(project_root).as_posix() if export_srt_exists else None
            )

            out_width = (
                _optional_positive_int(export_probe.get("width"))
                or _optional_positive_int(reel_info.get("width"))
                or export_width
            )
            out_height = (
                _optional_positive_int(export_probe.get("height"))
                or _optional_positive_int(reel_info.get("height"))
                or export_height
            )
            out_duration_ms = _optional_positive_int(
                export_probe.get("duration_ms")
            ) or _optional_positive_int(reel_info.get("duration_ms"))
            out_fps = (
                _optional_positive_float(export_probe.get("fps"))
                or _optional_positive_float(reel_info.get("fps"))
                or 24.0
            )

            try:
                await write_sidecar_json(
                    export_sidecar_path,
                    {
                        "asset_id": export_asset_id,
                        "film_id": film_id,
                        "project_id": project_id,
                        "title": str(latest_job.get("title") or "Untitled Film"),
                        "rel_path": export_rel_path,
                        "sha256": export_sha256,
                        "file_size_bytes": export_size_bytes,
                        "width": out_width,
                        "height": out_height,
                        "duration_ms": out_duration_ms,
                        "fps": out_fps,
                        "clip_count": len(clip_specs),
                        "shot_ids": [sid for sid, _, _ in completed_clip_paths],
                        "audio_crossfade_ms": int(
                            reel_info.get("audio_crossfade_ms", audio_crossfade_ms)
                        ),
                        "audio_mean_volume_db": reel_info.get("audio_mean_volume_db"),
                        "av_sync_delta_ms": reel_info.get("av_sync_delta_ms"),
                        "loudness_normalized": bool(reel_info.get("loudness_normalized", False)),
                        "voiceover_asset_id": voiceover_asset_id,
                        "music_asset_id": music_asset_id,
                        "subtitle_asset_id": subtitle_asset_id,
                        "srt_rel_path": srt_rel_path,
                        "lut_preset": lut_preset,
                        "subtitle_mode": subtitle_mode,
                        "delivery_aspect": delivery_aspect,
                        "has_voiceover": bool(
                            reel_info.get("has_voiceover", voiceover_path is not None)
                        ),
                        "has_music": bool(reel_info.get("has_music", music_path is not None)),
                        "ducking_applied": bool(reel_info.get("ducking_applied", False)),
                        "subtitles_burned": bool(reel_info.get("subtitles_burned", False)),
                    },
                )
                await self.repo.create_asset(
                    asset_id=export_asset_id,
                    project_id=project_id,
                    kind="timeline_export",
                    rel_path=export_rel_path,
                    sha256=export_sha256,
                    width=out_width,
                    height=out_height,
                    duration_ms=out_duration_ms,
                    fps=out_fps,
                    file_size_bytes=export_size_bytes,
                )
            except BaseException:
                await asyncio.to_thread(_unlink_if_exists_sync, export_sidecar_path)
                await asyncio.to_thread(_unlink_if_exists_sync, export_mp4_path)
                await asyncio.to_thread(_unlink_if_exists_sync, export_srt_path)
                raise

            if await self._check_film_should_halt(film_id):
                return

            completed_at = _utc_now_iso()
            final_export_url = f"/media/{project_id}/{export_asset_id}"
            await self.repo.update_film_job(
                film_id,
                {
                    "status": "completed",
                    "shot_ids_json": json.dumps(shot_ids),
                    "final_export_asset_id": export_asset_id,
                    "completed_shots_count": total_shots_count,
                    "current_shot_index": total_shots_count,
                    "completed_at": completed_at,
                    "error_message": None,
                },
            )
            completed_payload: dict[str, Any] = {
                "film_id": film_id,
                "project_id": project_id,
                "status": "completed",
                "current_shot_index": total_shots_count,
                "completed_shots_count": total_shots_count,
                "total_shots_count": total_shots_count,
                "final_export_asset_id": export_asset_id,
                "final_export_url": final_export_url,
            }
            await self.hub.broadcast("film.state_changed", completed_payload)
            await self.hub.broadcast("film.completed", completed_payload)
        except asyncio.CancelledError:
            raise
        except RigSlateError as exc:
            logger.warning(
                "Film job failed with domain error",
                extra={"film_id": film_id, "error_code": exc.error_code},
            )
            await self._fail_film_job(
                film_id=film_id,
                project_id=project_id,
                error_message=exc.message,
                current_shot_index=current_shot_index,
                completed_shots_count=completed_shots_count,
                total_shots_count=total_shots_count,
            )
        except Exception as exc:
            logger.exception(
                "Film job failed unexpectedly",
                extra={"film_id": film_id},
            )
            await self._fail_film_job(
                film_id=film_id,
                project_id=project_id,
                error_message=str(exc) or "Film generation failed unexpectedly.",
                current_shot_index=current_shot_index,
                completed_shots_count=completed_shots_count,
                total_shots_count=total_shots_count,
            )
