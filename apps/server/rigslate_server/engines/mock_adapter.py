"""Deterministic zero-GPU mock inference adapter for tests and local development."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import hashlib
import io
import logging
import math
import os
import random
import shutil
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import (
    Image,
    ImageChops,
    ImageDraw,
    ImageEnhance,
    ImageFilter,
    ImageFont,
    ImageOps,
    UnidentifiedImageError,
)

from rigslate_server.engines.base import EngineEvent, EngineHealth, OutputRef
from rigslate_server.errors import EngineUnavailableError, ResourceNotFoundError

logger = logging.getLogger(__name__)

PREVIEW_WIDTH = 320
PREVIEW_HEIGHT = 180
DEFAULT_WIDTH = 832
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 16
DEFAULT_FRAME_COUNT = 25
DEFAULT_DURATION_SEC = 1.5
MIN_VIDEO_DIMENSION = 64
MAX_VIDEO_DIMENSION = 3840
MOCK_PEAK_VRAM_MB = 5120
START_FRAME_STEPS = 4
START_FRAME_PEAK_VRAM_MB = 4608
MMAUDIO_STEPS = 2
MMAUDIO_PEAK_VRAM_MB = 3072
SEEDVR2_STEPS = 2
SEEDVR2_PEAK_VRAM_MB = 4096
_SEEDVR2_NODE_TYPES: frozenset[str] = frozenset({"SeedVR2Conditioning", "SeedVR2Preprocess"})
RIFE_STEPS = 2
RIFE_PEAK_VRAM_MB = 2048
_RIFE_NODE_TYPES: frozenset[str] = frozenset({"FrameInterpolate", "FrameInterpolationModelLoader"})
MAX_CHARACTER_INSETS = 4
VALID_INTERPOLATION_FPS = frozenset({0, 24, 48, 60})
_AMBIENT_CHORD_ROOTS_HZ: tuple[float, ...] = (110.0, 130.81, 146.83, 164.81)
ENGINE_BACKEND_WAN = "wan22_i2v"
ENGINE_BACKEND_LTX = "ltx_i2v"
ENGINE_BACKEND_UNI3C = "uni3c_3dcam"
ENGINE_BACKEND_RECAMMASTER = "recammaster_v2v"
ENGINE_BACKEND_S2V = "wan22_s2v"
JOB_KIND_FLF2V = "wan22_flf2v"
JOB_KIND_S2V = "wan22_s2v"
MAX_TRAJECTORY_OVERLAY_POINTS = 32
MOTION_OVERSCAN_FACTOR = 1.36
ACCENT_CORAL = (224, 90, 43)

_ARCHETYPE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "cyber_rain",
        (
            "cyber",
            "neon",
            "rain",
            "alley",
            "city",
            "street",
            "noir",
            "night",
            "diner",
            "tokyo",
            "urban",
            "asphalt",
            "detective",
            "storefront",
            "wet",
            "downtown",
            "skyline",
            "midnight",
            "metro",
        ),
    ),
    (
        "dusk_mountain",
        (
            "mountain",
            "valley",
            "canyon",
            "desert",
            "pine",
            "forest",
            "sunset",
            "sunrise",
            "dawn",
            "dusk",
            "alpine",
            "ridge",
            "cliff",
            "landscape",
            "highway",
            "horizon",
            "mist",
            "fog",
            "mesa",
            "woods",
            "peak",
        ),
    ),
    (
        "coastal_twilight",
        (
            "coast",
            "ocean",
            "sea",
            "harbor",
            "lighthouse",
            "water",
            "beach",
            "wave",
            "pier",
            "port",
            "bay",
            "lake",
            "river",
            "blue hour",
            "marina",
            "boat",
            "ship",
            "shore",
            "dock",
        ),
    ),
    (
        "studio_spotlight",
        (
            "studio",
            "portrait",
            "atrium",
            "marble",
            "warehouse",
            "interior",
            "stage",
            "spotlight",
            "clocktower",
            "corridor",
            "room",
            "hall",
            "arch",
            "gallery",
            "key light",
            "rim light",
            "volumetric",
            "cathedral",
        ),
    ),
)

_ARCHETYPE_ORDER: tuple[str, ...] = (
    "cyber_rain",
    "dusk_mountain",
    "coastal_twilight",
    "studio_spotlight",
)


@dataclass(frozen=True, slots=True)
class _RenderMeta:
    width: int
    height: int
    fps: int
    frame_count: int
    duration_sec: float
    preset_id: str
    seed: int
    simulate_oom: bool
    start_frame_ref: str | None
    engine_backend: str = ENGINE_BACKEND_WAN
    enable_audio: bool = False
    audio_mode: str = "off"
    upscale_2x: bool = False
    interpolate_fps: int = 0
    trajectory_frame_count: int = 0
    trajectory_points: tuple[tuple[float, float], ...] = ()
    source_video_filename: str | None = None
    prompt: str = ""
    job_kind: str = ""
    end_frame_ref: str | None = None
    dialogue_audio_ref: str | None = None
    has_native_audio: bool = False


@dataclass(frozen=True, slots=True)
class _MMAudioMeta:
    duration_sec: float
    seed: int
    prompt: str
    simulate_oom: bool


@dataclass(frozen=True, slots=True)
class _SeedVR2Meta:
    width: int
    height: int
    fps: int
    video_filename: str | None
    seed: int
    simulate_oom: bool


@dataclass(frozen=True, slots=True)
class _RifeMeta:
    frame_rate: float
    multiplier: int
    video_filename: str | None
    width: int | None
    height: int | None
    simulate_oom: bool


@dataclass(frozen=True, slots=True)
class _StartFrameMeta:
    width: int
    height: int
    seed: int
    prompt: str
    model_id: str
    character_ref_filenames: tuple[str, ...]
    simulate_oom: bool


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _ease_cubic_in_out(u: float) -> float:
    t = _clamp(u, 0.0, 1.0)
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def _ease_cubic_out(u: float) -> float:
    t = _clamp(u, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


def _ease_quintic_in_out(u: float) -> float:
    t = _clamp(u, 0.0, 1.0)
    if t < 0.5:
        return 16.0 * (t**5)
    return 1.0 - ((-2.0 * t + 2.0) ** 5) / 2.0


def _clamp_even_dimension(value: Any, default: int) -> int:
    try:
        dim = int(value)
    except (TypeError, ValueError):
        dim = default
    dim = max(MIN_VIDEO_DIMENSION, min(MAX_VIDEO_DIMENSION, dim))
    if dim % 2 != 0:
        dim += 1
    return dim


def _parse_fps(value: Any, default: int = DEFAULT_FPS) -> int:
    try:
        fps = round(float(value))
    except (TypeError, ValueError):
        fps = default
    return max(1, min(60, fps))


def _parse_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _resolve_duration_sec(raw_frame_count: Any, fps: int) -> float:
    if raw_frame_count is None:
        return DEFAULT_DURATION_SEC
    try:
        frame_count = int(raw_frame_count)
    except (TypeError, ValueError):
        return DEFAULT_DURATION_SEC
    if frame_count <= 0:
        return DEFAULT_DURATION_SEC
    return round(min(2.0, max(0.5, frame_count / fps)), 3)


def _resolve_s2v_duration_sec(raw_frame_count: Any, fps: int) -> float:
    if raw_frame_count is None:
        return DEFAULT_DURATION_SEC
    try:
        frame_count = int(raw_frame_count)
    except (TypeError, ValueError):
        return DEFAULT_DURATION_SEC
    if frame_count <= 0:
        return DEFAULT_DURATION_SEC
    return round(min(6.0, max(0.5, frame_count / fps)), 4)


def _detect_job_kind(graph: dict[str, Any], meta: dict[str, Any], engine_backend: str) -> str:
    raw_kind = meta.get("job_kind")
    if isinstance(raw_kind, str) and raw_kind.strip():
        return raw_kind.strip().lower()
    if engine_backend == ENGINE_BACKEND_S2V:
        return JOB_KIND_S2V
    for key, node in graph.items():
        if str(key).startswith("_") or not isinstance(node, dict):
            continue
        cls_type = node.get("class_type")
        if cls_type == "WanSoundImageToVideo":
            return JOB_KIND_S2V
        if cls_type == "WanFirstLastFrameToVideo":
            return JOB_KIND_FLF2V
    return ""


def _resolve_linked_image_input(graph: dict[str, Any], ref: Any) -> str | None:
    if not (isinstance(ref, list) and len(ref) == 2 and isinstance(ref[0], str)):
        return None
    target_node = graph.get(ref[0])
    if not isinstance(target_node, dict) or target_node.get("class_type") != "LoadImage":
        return None
    inputs = target_node.get("inputs")
    if isinstance(inputs, dict):
        image_val = inputs.get("image")
        if isinstance(image_val, str) and image_val.strip():
            return image_val.strip()
    return None


def _find_end_frame_ref(graph: dict[str, Any], meta: dict[str, Any]) -> str | None:
    for key in ("end_frame", "end_frame_name", "end_frame_filename", "end_frame_path"):
        candidate = meta.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    for key, node in graph.items():
        if str(key).startswith("_") or not isinstance(node, dict):
            continue
        if node.get("class_type") == "WanFirstLastFrameToVideo":
            inputs = node.get("inputs")
            if isinstance(inputs, dict):
                resolved = _resolve_linked_image_input(graph, inputs.get("end_image"))
                if resolved is not None:
                    return resolved

    node_26 = graph.get("26")
    if isinstance(node_26, dict) and node_26.get("class_type") == "LoadImage":
        inputs = node_26.get("inputs")
        if isinstance(inputs, dict):
            image_val = inputs.get("image")
            if isinstance(image_val, str) and image_val.strip():
                return image_val.strip()
    return None


def _find_dialogue_audio_ref(graph: dict[str, Any], meta: dict[str, Any]) -> str | None:
    for key in (
        "dialogue_audio",
        "dialogue_audio_name",
        "dialogue_audio_filename",
        "dialogue_audio_path",
    ):
        candidate = meta.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    for key, node in graph.items():
        if str(key).startswith("_") or not isinstance(node, dict):
            continue
        if node.get("class_type") != "LoadAudio":
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, dict):
            audio_val = inputs.get("audio")
            if isinstance(audio_val, str) and audio_val.strip():
                return audio_val.strip()
    return None


def _find_start_frame_ref(graph: dict[str, Any], meta: dict[str, Any]) -> str | None:
    for key in ("start_frame", "start_frame_filename", "start_frame_path", "input_image"):
        candidate = meta.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    for key, node in graph.items():
        if str(key).startswith("_") or not isinstance(node, dict):
            continue
        cls_type = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        if cls_type == "WanFirstLastFrameToVideo":
            resolved = _resolve_linked_image_input(graph, inputs.get("start_image"))
            if resolved is not None:
                return resolved
        elif cls_type == "WanSoundImageToVideo":
            resolved = _resolve_linked_image_input(graph, inputs.get("ref_image"))
            if resolved is not None:
                return resolved

    for key, node in graph.items():
        if str(key).startswith("_") or str(key) == "26" or not isinstance(node, dict):
            continue
        if node.get("class_type") != "LoadImage":
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, dict):
            image_val = inputs.get("image")
            if isinstance(image_val, str) and image_val.strip():
                return image_val.strip()
    return None


def _find_prompt_text(graph: dict[str, Any], meta: dict[str, Any]) -> str:
    raw_prompt = meta.get("prompt")
    if isinstance(raw_prompt, str) and raw_prompt.strip():
        return raw_prompt.strip()

    for node_id, node in graph.items():
        if node_id.startswith("_") or not isinstance(node, dict):
            continue
        if node.get("class_type") != "CLIPTextEncode":
            continue
        node_meta = node.get("_meta")
        title = str(node_meta.get("title", "")).lower() if isinstance(node_meta, dict) else ""
        if "negative" in title:
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, dict):
            text_val = inputs.get("text")
            if isinstance(text_val, str) and text_val.strip():
                return text_val.strip()
    return ""


def _parse_interpolate_fps(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return parsed if parsed in VALID_INTERPOLATION_FPS else 0


def _to_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _project_3d_to_2d(x: float, y: float, z: float) -> tuple[float, float]:
    # Oblique projection ensures pure Z-axis dolly paths stay visible on 2D preview overlays.
    return (x + 0.45 * z, y - 0.30 * z)


def _extract_trajectory_point(entry: Any) -> tuple[float, float] | None:
    if isinstance(entry, (list, tuple)):
        if len(entry) >= 3:
            px = _to_finite_float(entry[0])
            py = _to_finite_float(entry[1])
            pz = _to_finite_float(entry[2])
            if px is not None and py is not None and pz is not None:
                return _project_3d_to_2d(px, py, pz)
        elif len(entry) == 2:
            px = _to_finite_float(entry[0])
            py = _to_finite_float(entry[1])
            if px is not None and py is not None:
                return (px, py)
        return None

    if not isinstance(entry, dict):
        return None

    for vec_key in ("position", "pos"):
        vec = entry.get(vec_key)
        if isinstance(vec, (list, tuple)) and len(vec) >= 2:
            return _extract_trajectory_point(vec)

    for x_key, y_key, z_key in (("x", "y", "z"), ("tx", "ty", "tz")):
        px = _to_finite_float(entry.get(x_key))
        py = _to_finite_float(entry.get(y_key))
        if px is not None and py is not None:
            pz = _to_finite_float(entry.get(z_key)) or 0.0
            return _project_3d_to_2d(px, py, pz)

    for mat_key in ("c2w", "extrinsic", "extrinsic_4x4", "matrix"):
        mat = entry.get(mat_key)
        if isinstance(mat, (list, tuple)) and len(mat) >= 3:
            row0, row1, row2 = mat[0], mat[1], mat[2]
            if (
                isinstance(row0, (list, tuple))
                and isinstance(row1, (list, tuple))
                and isinstance(row2, (list, tuple))
                and len(row0) >= 4
                and len(row1) >= 4
                and len(row2) >= 4
            ):
                tx = _to_finite_float(row0[3])
                ty = _to_finite_float(row1[3])
                tz = _to_finite_float(row2[3])
                if tx is not None and ty is not None and tz is not None:
                    return _project_3d_to_2d(tx, ty, tz)

    return None


def _parse_trajectory_frames(raw_value: Any) -> tuple[int, tuple[tuple[float, float], ...]]:
    if isinstance(raw_value, int) and not isinstance(raw_value, bool):
        return (max(0, raw_value), ())

    if not isinstance(raw_value, (list, tuple)):
        return (0, ())

    frame_count = len(raw_value)
    points: list[tuple[float, float]] = []
    for item in raw_value:
        pt = _extract_trajectory_point(item)
        if pt is not None:
            points.append(pt)

    if len(points) > MAX_TRAJECTORY_OVERLAY_POINTS:
        last_idx = len(points) - 1
        sampled = [
            points[round(idx * last_idx / (MAX_TRAJECTORY_OVERLAY_POINTS - 1))]
            for idx in range(MAX_TRAJECTORY_OVERLAY_POINTS)
        ]
        points = sampled

    if len(points) < 2:
        return (frame_count, ())

    xs = [pt[0] for pt in points]
    ys = [pt[1] for pt in points]
    if (max(xs) - min(xs)) <= 1e-6 and (max(ys) - min(ys)) <= 1e-6:
        return (frame_count, ())

    return (frame_count, tuple(points))


def _find_source_video_ref(graph: dict[str, Any], meta: dict[str, Any]) -> str | None:
    for key in ("source_video_filename", "source_video", "source_video_path", "input_video"):
        candidate = meta.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    for node in graph.values():
        if not isinstance(node, dict):
            continue
        if node.get("class_type") != "VHS_LoadVideo":
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, dict):
            for input_key in ("video", "video_path", "filename"):
                video_val = inputs.get(input_key)
                if isinstance(video_val, str) and video_val.strip():
                    return video_val.strip()
    return None


def _extract_render_meta(graph: dict[str, Any]) -> _RenderMeta:
    raw_meta = graph.get("_meta")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    width = _clamp_even_dimension(meta.get("width"), DEFAULT_WIDTH)
    height = _clamp_even_dimension(meta.get("height"), DEFAULT_HEIGHT)
    fps = _parse_fps(meta.get("fps"), DEFAULT_FPS)
    raw_frame_count = meta.get("frame_count")
    frame_count = max(1, _parse_int(raw_frame_count, DEFAULT_FRAME_COUNT))
    duration_sec = _resolve_duration_sec(raw_frame_count, fps)
    raw_preset = meta.get("preset_id")
    preset_id = str(raw_preset).strip() if raw_preset else "default"
    seed = _parse_int(meta.get("seed"), 0)
    simulate_oom = bool(meta.get("simulate_oom", False))
    start_frame_ref = _find_start_frame_ref(graph, meta)
    raw_backend = meta.get("engine_backend")
    engine_backend = (
        str(raw_backend).strip().lower()
        if isinstance(raw_backend, str) and raw_backend.strip()
        else ENGINE_BACKEND_WAN
    )
    job_kind = _detect_job_kind(graph, meta, engine_backend)
    if job_kind == JOB_KIND_S2V:
        duration_sec = _resolve_s2v_duration_sec(raw_frame_count, fps)
    end_frame_ref = _find_end_frame_ref(graph, meta)
    dialogue_audio_ref = _find_dialogue_audio_ref(graph, meta)
    has_native_audio = bool(meta.get("has_native_audio", False) or job_kind == JOB_KIND_S2V)
    enable_audio = bool(meta.get("enable_audio", False) or has_native_audio)
    raw_audio_mode = meta.get("audio_mode")
    audio_mode = (
        str(raw_audio_mode).strip().lower()
        if isinstance(raw_audio_mode, str) and raw_audio_mode.strip()
        else "off"
    )
    upscale_2x = bool(meta.get("upscale_2x", False))
    interpolate_fps = _parse_interpolate_fps(meta.get("interpolate_fps"))
    raw_trajectory = meta.get("trajectory_frames")
    if raw_trajectory is None:
        raw_trajectory = meta.get("camera_trajectory")
    trajectory_frame_count, trajectory_points = _parse_trajectory_frames(raw_trajectory)
    source_video_filename = _find_source_video_ref(graph, meta)
    prompt = _find_prompt_text(graph, meta)
    return _RenderMeta(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration_sec,
        preset_id=preset_id,
        seed=seed,
        simulate_oom=simulate_oom,
        start_frame_ref=start_frame_ref,
        engine_backend=engine_backend,
        enable_audio=enable_audio,
        audio_mode=audio_mode,
        upscale_2x=upscale_2x,
        interpolate_fps=interpolate_fps,
        trajectory_frame_count=trajectory_frame_count,
        trajectory_points=trajectory_points,
        source_video_filename=source_video_filename,
        prompt=prompt,
        job_kind=job_kind,
        end_frame_ref=end_frame_ref,
        dialogue_audio_ref=dialogue_audio_ref,
        has_native_audio=has_native_audio,
    )


def _should_mux_ltx_native_audio(meta: _RenderMeta) -> bool:
    if meta.engine_backend != ENGINE_BACKEND_LTX:
        return False
    if meta.audio_mode == "ltx_native":
        return True
    return meta.audio_mode != "mmaudio" and meta.enable_audio


def _is_mmaudio_graph(graph: dict[str, Any], meta: dict[str, Any]) -> bool:
    if meta.get("kind") == "mmaudio_v2a" or meta.get("job_kind") == "mmaudio_v2a":
        return True
    for key, node in graph.items():
        if str(key).startswith("_") or not isinstance(node, dict):
            continue
        if node.get("class_type") == "MMAudioSampler":
            return True
    return False


def _is_seedvr2_graph(graph: dict[str, Any], meta: dict[str, Any]) -> bool:
    if meta.get("kind") == "seedvr2_upscale" or meta.get("job_kind") == "seedvr2_upscale":
        return True
    for key, node in graph.items():
        if str(key).startswith("_") or not isinstance(node, dict):
            continue
        if node.get("class_type") in _SEEDVR2_NODE_TYPES:
            return True
    return False


def _is_rife_graph(graph: dict[str, Any], meta: dict[str, Any]) -> bool:
    if meta.get("kind") == "rife_interpolation" or meta.get("job_kind") == "rife_interpolation":
        return True
    for key, node in graph.items():
        if str(key).startswith("_") or not isinstance(node, dict):
            continue
        if node.get("class_type") in _RIFE_NODE_TYPES:
            return True
    return False


def _extract_rife_meta(graph: dict[str, Any], meta: dict[str, Any]) -> _RifeMeta:
    combine_inputs: dict[str, Any] = {}
    node_4 = graph.get("4")
    if (
        isinstance(node_4, dict)
        and node_4.get("class_type") == "VHS_VideoCombine"
        and isinstance(node_4.get("inputs"), dict)
    ):
        combine_inputs = node_4["inputs"]
    else:
        for key, node in graph.items():
            if str(key).startswith("_") or not isinstance(node, dict):
                continue
            if node.get("class_type") == "VHS_VideoCombine" and isinstance(
                node.get("inputs"), dict
            ):
                combine_inputs = node["inputs"]
                break

    interp_inputs: dict[str, Any] = {}
    node_3 = graph.get("3")
    if (
        isinstance(node_3, dict)
        and node_3.get("class_type") == "FrameInterpolate"
        and isinstance(node_3.get("inputs"), dict)
    ):
        interp_inputs = node_3["inputs"]
    else:
        for key, node in graph.items():
            if str(key).startswith("_") or not isinstance(node, dict):
                continue
            if node.get("class_type") == "FrameInterpolate" and isinstance(
                node.get("inputs"), dict
            ):
                interp_inputs = node["inputs"]
                break

    raw_rate = combine_inputs.get("frame_rate")
    if raw_rate is None:
        raw_rate = meta.get("output_fps")
    if raw_rate is None:
        raw_rate = meta.get("target_fps")
    parsed_rate = _to_finite_float(raw_rate)
    frame_rate = (
        round(_clamp(parsed_rate, 1.0, 240.0), 3) if parsed_rate and parsed_rate > 0 else 32.0
    )

    raw_mult = interp_inputs.get("multiplier")
    if raw_mult is None:
        raw_mult = meta.get("multiplier")
    multiplier = max(2, min(4, _parse_int(raw_mult, 2)))

    raw_video: str | None = None
    node_1 = graph.get("1")
    if isinstance(node_1, dict) and isinstance(node_1.get("inputs"), dict):
        candidate = node_1["inputs"].get("video")
        if isinstance(candidate, str) and candidate.strip():
            raw_video = candidate.strip()
    if raw_video is None:
        raw_video = _find_source_video_ref(graph, meta)

    raw_width = meta.get("width")
    raw_height = meta.get("height")
    width: int | None = None
    height: int | None = None
    if (
        isinstance(raw_width, int)
        and not isinstance(raw_width, bool)
        and raw_width > 0
        and isinstance(raw_height, int)
        and not isinstance(raw_height, bool)
        and raw_height > 0
    ):
        width = _clamp_even_dimension(raw_width, 1280)
        height = _clamp_even_dimension(raw_height, 720)

    simulate_oom = bool(meta.get("simulate_oom", False))
    return _RifeMeta(
        frame_rate=frame_rate,
        multiplier=multiplier,
        video_filename=raw_video,
        width=width,
        height=height,
        simulate_oom=simulate_oom,
    )


def _extract_seedvr2_meta(graph: dict[str, Any], meta: dict[str, Any]) -> _SeedVR2Meta:
    scale_inputs: dict[str, Any] = {}
    node_2 = graph.get("2")
    if isinstance(node_2, dict) and isinstance(node_2.get("inputs"), dict):
        scale_inputs = node_2["inputs"]
    else:
        for key, node in graph.items():
            if str(key).startswith("_") or not isinstance(node, dict):
                continue
            if node.get("class_type") == "ImageScale" and isinstance(node.get("inputs"), dict):
                scale_inputs = node["inputs"]
                break

    combine_inputs: dict[str, Any] = {}
    node_13 = graph.get("13")
    if isinstance(node_13, dict) and isinstance(node_13.get("inputs"), dict):
        combine_inputs = node_13["inputs"]
    else:
        for key, node in graph.items():
            if str(key).startswith("_") or not isinstance(node, dict):
                continue
            if node.get("class_type") == "VHS_VideoCombine" and isinstance(
                node.get("inputs"), dict
            ):
                combine_inputs = node["inputs"]
                break

    sampler_inputs: dict[str, Any] = {}
    node_9 = graph.get("9")
    if isinstance(node_9, dict) and isinstance(node_9.get("inputs"), dict):
        sampler_inputs = node_9["inputs"]

    raw_width = scale_inputs.get("width")
    if raw_width is None:
        raw_width = meta.get("width")
    raw_height = scale_inputs.get("height")
    if raw_height is None:
        raw_height = meta.get("height")
    width = _clamp_even_dimension(raw_width, 1920)
    height = _clamp_even_dimension(raw_height, 1080)

    raw_fps = combine_inputs.get("frame_rate")
    if raw_fps is None:
        raw_fps = meta.get("fps")
    fps = _parse_fps(raw_fps, 24)

    raw_video: str | None = None
    node_1 = graph.get("1")
    if isinstance(node_1, dict) and isinstance(node_1.get("inputs"), dict):
        candidate = node_1["inputs"].get("video")
        if isinstance(candidate, str) and candidate.strip():
            raw_video = candidate.strip()
    if raw_video is None:
        raw_video = _find_source_video_ref(graph, meta)

    raw_seed = sampler_inputs.get("seed")
    if raw_seed is None:
        raw_seed = meta.get("seed")
    seed = _parse_int(raw_seed, 42)
    simulate_oom = bool(meta.get("simulate_oom", False))
    return _SeedVR2Meta(
        width=width,
        height=height,
        fps=fps,
        video_filename=raw_video,
        seed=seed,
        simulate_oom=simulate_oom,
    )


def _extract_mmaudio_meta(graph: dict[str, Any], meta: dict[str, Any]) -> _MMAudioMeta:
    sampler_inputs: dict[str, Any] = {}
    for key, node in graph.items():
        if str(key).startswith("_") or not isinstance(node, dict):
            continue
        if node.get("class_type") == "MMAudioSampler":
            raw_inputs = node.get("inputs")
            if isinstance(raw_inputs, dict):
                sampler_inputs = raw_inputs
            break

    raw_dur = meta.get("duration_sec")
    if raw_dur is None:
        raw_dur = sampler_inputs.get("duration")
    parsed_dur = _to_finite_float(raw_dur)
    duration_sec = round(_clamp(parsed_dur, 0.25, 30.0), 3) if parsed_dur else DEFAULT_DURATION_SEC

    raw_seed = meta.get("seed")
    if raw_seed is None:
        raw_seed = sampler_inputs.get("seed")
    seed = _parse_int(raw_seed, 0)

    raw_prompt = meta.get("prompt")
    if not isinstance(raw_prompt, str) or not raw_prompt.strip():
        raw_prompt = sampler_inputs.get("prompt")
    prompt = str(raw_prompt).strip() if isinstance(raw_prompt, str) else ""

    simulate_oom = bool(meta.get("simulate_oom", False))
    return _MMAudioMeta(
        duration_sec=duration_sec,
        seed=seed,
        prompt=prompt,
        simulate_oom=simulate_oom,
    )


def _resolve_sampling_stage(meta: _RenderMeta) -> str:
    if meta.job_kind == JOB_KIND_S2V or meta.engine_backend == ENGINE_BACKEND_S2V:
        return "Sampling Wan 2.2 S2V Lip-Sync"
    if meta.job_kind == JOB_KIND_FLF2V:
        return "Sampling Wan 2.2 FLF2V"
    if meta.engine_backend == ENGINE_BACKEND_LTX:
        if _should_mux_ltx_native_audio(meta):
            return "Sampling LTX-2.3 Distilled + Audio"
        return "Sampling LTX-2.3 Distilled"
    if meta.engine_backend == ENGINE_BACKEND_UNI3C:
        return "Sampling Uni3C 3D Camera Path"
    if meta.engine_backend == ENGINE_BACKEND_RECAMMASTER:
        return "Re-Filming Video (ReCamMaster)"
    return "sampling"


def _extract_start_frame_meta(meta: dict[str, Any]) -> _StartFrameMeta:
    width = _clamp_even_dimension(meta.get("width"), DEFAULT_WIDTH)
    height = _clamp_even_dimension(meta.get("height"), DEFAULT_HEIGHT)
    seed = _parse_int(meta.get("seed"), 0)
    raw_prompt = meta.get("prompt")
    prompt = str(raw_prompt).strip() if raw_prompt is not None else ""
    raw_model_id = meta.get("model_id")
    model_id = str(raw_model_id).strip() if raw_model_id else "default"
    raw_refs = meta.get("character_ref_filenames")
    refs: list[str] = []
    if isinstance(raw_refs, (list, tuple)):
        for item in raw_refs:
            if isinstance(item, str) and item.strip():
                refs.append(item.strip())
    simulate_oom = bool(meta.get("simulate_oom", False))
    return _StartFrameMeta(
        width=width,
        height=height,
        seed=seed,
        prompt=prompt,
        model_id=model_id,
        character_ref_filenames=tuple(refs),
        simulate_oom=simulate_oom,
    )


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _copy_file_atomic(source: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == dest.resolve():
        return dest
    tmp_path = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, tmp_path)
        os.replace(tmp_path, dest)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _replace_file(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, dest)


def _unlink_if_exists(path: Path) -> None:
    path.unlink(missing_ok=True)


def _first_existing_file(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _select_scene_archetype(prompt: str, digest: bytes) -> str:
    lowered = prompt.lower()
    best_archetype: str | None = None
    best_score = 0
    for archetype, keywords in _ARCHETYPE_KEYWORDS:
        score = sum(1 for kw in keywords if kw in lowered)
        if score > best_score:
            best_score = score
            best_archetype = archetype
    if best_archetype is not None:
        return best_archetype
    return _ARCHETYPE_ORDER[digest[0] % len(_ARCHETYPE_ORDER)]


def _blend_rgb(
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    u = _clamp(t, 0.0, 1.0)
    return (
        round(_lerp(c0[0], c1[0], u)),
        round(_lerp(c0[1], c1[1], u)),
        round(_lerp(c0[2], c1[2], u)),
    )


def _build_vertical_gradient(
    width: int,
    height: int,
    stops: tuple[tuple[float, tuple[int, int, int]], ...],
) -> Image.Image:
    ramp_h = 64
    strip = Image.new("RGB", (1, ramp_h))
    px = strip.load()
    assert px is not None
    for y in range(ramp_h):
        pos = y / max(1, ramp_h - 1)
        color = stops[-1][1]
        for idx in range(len(stops) - 1):
            p0, c0 = stops[idx]
            p1, c1 = stops[idx + 1]
            if pos <= p1 or idx == len(stops) - 2:
                local = (pos - p0) / max(1e-6, p1 - p0)
                color = _blend_rgb(c0, c1, local)
                break
        px[0, y] = color
    return strip.resize((width, height), Image.Resampling.BILINEAR)


def _apply_vignette(img: Image.Image, *, corner_floor: float = 0.56) -> Image.Image:
    w, h = img.size
    vw, vh = 48, 27
    mask = Image.new("L", (vw, vh), 255)
    px = mask.load()
    assert px is not None
    cx = (vw - 1) * 0.5
    cy = (vh - 1) * 0.5
    for y in range(vh):
        dy = (y - cy) / max(1.0, cy)
        for x in range(vw):
            dx = (x - cx) / max(1.0, cx)
            dist = min(1.0, math.hypot(dx * 0.92, dy * 1.04))
            attenuation = 1.0 - (1.0 - corner_floor) * (dist**2.2)
            px[x, y] = round(255.0 * _clamp(attenuation, corner_floor, 1.0))
    scaled_mask = mask.resize((w, h), Image.Resampling.BILINEAR)
    dark = Image.new("RGB", (w, h), (0, 0, 0))
    return Image.composite(img, dark, scaled_mask)


def _apply_film_grain(
    img: Image.Image,
    rng: random.Random,
    *,
    strength: float = 0.045,
) -> Image.Image:
    if strength <= 0.001:
        return img
    w, h = img.size
    tile_w = min(128, w)
    tile_h = min(128, h)
    # Deterministic per-seed byte tile avoids slow Python per-pixel loops over full HD frames.
    raw_bytes = rng.randbytes(tile_w * tile_h)
    tile = Image.frombytes("L", (tile_w, tile_h), raw_bytes).convert("RGB")
    if tile_w == w and tile_h == h:
        grain_canvas = tile
    else:
        grain_canvas = Image.new("RGB", (w, h))
        for gy in range(0, h, tile_h):
            for gx in range(0, w, tile_w):
                grain_canvas.paste(tile, (gx, gy))
    return Image.blend(img, grain_canvas, _clamp(strength, 0.0, 0.35))


def _composite_glow_layer(
    base_rgba: Image.Image,
    glow_layer: Image.Image,
    *,
    blur_radius: float,
) -> Image.Image:
    blurred = glow_layer.filter(ImageFilter.GaussianBlur(radius=max(0.5, blur_radius)))
    if blurred.size != base_rgba.size:
        blurred = blurred.resize(base_rgba.size, Image.Resampling.BILINEAR)
    return Image.alpha_composite(base_rgba, blurred)


def _draw_bokeh_planes(
    base_rgba: Image.Image,
    *,
    rng: random.Random,
    palette: tuple[tuple[int, int, int], ...],
    glow_size: tuple[int, int],
    y_min_frac: float,
    y_max_frac: float,
    far_count: int = 16,
    near_count: int = 14,
) -> Image.Image:
    gw, gh = glow_size
    far_layer = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    far_draw = ImageDraw.Draw(far_layer)
    for _ in range(far_count):
        col = palette[rng.randrange(len(palette))]
        bx = rng.uniform(-0.04, 1.04) * gw
        by = rng.uniform(y_min_frac, y_max_frac) * gh
        rx = rng.uniform(0.025, 0.068) * gw
        ry = rx * rng.uniform(0.88, 1.06)
        alpha = rng.randint(44, 102)
        far_draw.ellipse((bx - rx, by - ry, bx + rx, by + ry), fill=(*col, alpha))
    out = _composite_glow_layer(base_rgba, far_layer, blur_radius=max(2.0, gw * 0.024))

    near_layer = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    near_draw = ImageDraw.Draw(near_layer)
    for _ in range(near_count):
        col = palette[rng.randrange(len(palette))]
        bx = rng.uniform(0.03, 0.97) * gw
        by = rng.uniform(y_min_frac, y_max_frac) * gh
        r = rng.uniform(0.008, 0.024) * gw
        alpha = rng.randint(68, 148)
        near_draw.ellipse(
            (bx - r, by - r, bx + r, by + r),
            fill=(*col, alpha),
            outline=(
                min(255, col[0] + 45),
                min(255, col[1] + 45),
                min(255, col[2] + 45),
                min(220, alpha + 40),
            ),
            width=1,
        )
    return _composite_glow_layer(out, near_layer, blur_radius=max(1.0, gw * 0.0085))


def _render_cyber_rain_scene(
    width: int,
    height: int,
    rng: random.Random,
    digest: bytes,
) -> Image.Image:
    horizon_frac = 0.65 + (digest[1] % 7) * 0.008
    horizon_y = round(height * horizon_frac)
    gw = min(width, 320)
    gh = max(48, round(gw * height / max(1, width)))
    g_horizon = round(gh * horizon_frac)

    sky_stops = (
        (0.0, (7, 11, 20)),
        (0.36, (14, 24, 42)),
        (0.62, (24, 44, 64)),
        (horizon_frac, (46, 66, 86)),
        (horizon_frac + 0.03, (12, 17, 26)),
        (1.0, (7, 9, 14)),
    )
    canvas = _build_vertical_gradient(width, height, sky_stops).convert("RGBA")

    # Atmospheric haze and diagonal rain-lit streetlamp shafts.
    haze = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    haze_draw = ImageDraw.Draw(haze)
    cyan_x = round(gw * rng.uniform(0.18, 0.42))
    amber_x = round(gw * rng.uniform(0.58, 0.84))
    haze_draw.ellipse(
        (cyan_x - gw * 0.34, g_horizon - gh * 0.40, cyan_x + gw * 0.34, g_horizon + gh * 0.16),
        fill=(56, 178, 214, 72),
    )
    haze_draw.ellipse(
        (amber_x - gw * 0.32, g_horizon - gh * 0.36, amber_x + gw * 0.32, g_horizon + gh * 0.16),
        fill=(232, 128, 62, 76),
    )
    for beam_x, beam_col in ((cyan_x, (88, 206, 232, 42)), (amber_x, (242, 152, 82, 46))):
        haze_draw.polygon(
            [
                (beam_x - gw * 0.04, 0),
                (beam_x + gw * 0.03, 0),
                (beam_x + gw * 0.22, gh),
                (beam_x - gw * 0.10, gh),
            ],
            fill=beam_col,
        )
    canvas = _composite_glow_layer(canvas, haze, blur_radius=max(6.0, gw * 0.06))

    # Distant misty skyline silhouette.
    far_layer = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    far_draw = ImageDraw.Draw(far_layer)
    cursor = -4
    while cursor < gw + 4:
        bw = rng.randint(max(10, gw // 24), max(18, gw // 11))
        bh = rng.randint(round(gh * 0.16), round(gh * 0.46))
        top = max(4, g_horizon - bh)
        far_draw.rectangle((cursor, top, cursor + bw, g_horizon + 2), fill=(15, 24, 38, 232))
        cursor += bw - rng.randint(1, 3)
    canvas = _composite_glow_layer(canvas, far_layer, blur_radius=max(1.2, gw * 0.006))

    # Mid-ground architectural towers with fine window grids and glowing neon reflections.
    mid_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    mid_draw = ImageDraw.Draw(mid_layer)
    sign_glow = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    sign_draw = ImageDraw.Draw(sign_glow)
    neon_palette = (
        (68, 214, 232),
        (242, 154, 72),
        (228, 92, 74),
        (114, 186, 244),
    )

    x_pos = 0
    while x_pos < width:
        bw = rng.randint(max(28, width // 14), max(54, width // 6))
        # Open up a breathing alley gap near the visual center for depth perspective.
        center_dist = abs((x_pos + bw * 0.5) / width - 0.5)
        max_h_frac = 0.24 if center_dist < 0.14 else 0.58
        bh = rng.randint(round(height * 0.14), round(height * max_h_frac))
        top = max(6, horizon_y - bh)
        shade = rng.randint(9, 17)
        mid_draw.rectangle(
            (x_pos, top, x_pos + bw, horizon_y + 2),
            fill=(shade, shade + 4, shade + 10, 248),
        )

        # Fine architectural window clusters.
        win_w = max(2, width // 210)
        win_h = max(2, height // 145)
        col_step = win_w + max(3, width // 150)
        row_step = win_h + max(4, height // 95)
        win_col = (242, 198, 138) if rng.random() < 0.55 else (144, 206, 232)
        for wy in range(top + 8, horizon_y - 10, row_step):
            if rng.random() < 0.35:
                continue
            for wx in range(x_pos + 5, x_pos + bw - win_w - 5, col_step):
                if rng.random() < 0.42:
                    mid_draw.rectangle(
                        (wx, wy, wx + win_w, wy + win_h),
                        fill=(*win_col, rng.randint(65, 165)),
                    )

        # Slender glowing neon sign filament with bloom halo and wet-asphalt reflection.
        if rng.random() < 0.72 and bw >= 24:
            accent = neon_palette[rng.randrange(len(neon_palette))]
            bar_w = max(2, width // 260)
            bar_x = x_pos + rng.randint(4, max(5, bw - bar_w - 4))
            bar_y0 = top + rng.randint(10, max(12, bh // 3))
            bar_y1 = min(horizon_y - 10, bar_y0 + rng.randint(14, max(18, bh // 2)))
            core_col = (
                min(255, accent[0] + 55),
                min(255, accent[1] + 55),
                min(255, accent[2] + 55),
                215,
            )
            mid_draw.rectangle((bar_x, bar_y0, bar_x + bar_w, bar_y1), fill=core_col)

            gx = round((bar_x + bar_w * 0.5) * gw / width)
            gy0 = round(bar_y0 * gh / height)
            gy1 = round(bar_y1 * gh / height)
            sign_draw.rectangle((gx - 3, gy0 - 2, gx + 3, gy1 + 2), fill=(*accent, 148))
            refl_h = round((gh - g_horizon) * rng.uniform(0.50, 0.94))
            sign_draw.rectangle(
                (gx - 3, g_horizon + 2, gx + 3, min(gh, g_horizon + refl_h)),
                fill=(*accent, 128),
            )
        x_pos += bw + rng.randint(2, max(4, width // 46))

    # Wet asphalt base and horizontal shimmer streaks.
    mid_draw.rectangle((0, horizon_y, width, height), fill=(9, 13, 21, 232))
    canvas = Image.alpha_composite(canvas, mid_layer)
    canvas = _composite_glow_layer(canvas, sign_glow, blur_radius=max(3.0, gw * 0.018))

    # Horizontal wet-street sheen ripples.
    ripple_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ripple_draw = ImageDraw.Draw(ripple_layer)
    for _ in range(28):
        ry = rng.randint(horizon_y + 2, max(horizon_y + 3, height - 4))
        depth_t = (ry - horizon_y) / max(1, height - horizon_y)
        rw = round(width * rng.uniform(0.05, 0.22) * (0.4 + depth_t))
        rx = rng.randint(0, max(1, width - rw))
        col = neon_palette[rng.randrange(len(neon_palette))]
        ripple_draw.line((rx, ry, rx + rw, ry), fill=(*col, rng.randint(28, 72)), width=1)
    # Delicate diagonal misted rain streaks.
    for _ in range(36):
        rx = rng.randint(0, width)
        ry = rng.randint(0, height)
        rlen = rng.randint(max(8, height // 24), max(16, height // 11))
        ripple_draw.line(
            (rx, ry, rx - round(rlen * 0.22), ry + rlen),
            fill=(186, 214, 236, rng.randint(20, 48)),
            width=1,
        )
    canvas = Image.alpha_composite(canvas, ripple_layer)

    canvas = _draw_bokeh_planes(
        canvas,
        rng=rng,
        palette=neon_palette,
        glow_size=(gw, gh),
        y_min_frac=0.14,
        y_max_frac=0.88,
        far_count=16,
        near_count=15,
    )
    return canvas.convert("RGB")


def _render_dusk_mountain_scene(
    width: int,
    height: int,
    rng: random.Random,
    digest: bytes,
) -> Image.Image:
    horizon_frac = 0.54 + (digest[2] % 6) * 0.01
    gw = min(width, 320)
    gh = max(48, round(gw * height / max(1, width)))
    g_horizon = round(gh * horizon_frac)

    sky_stops = (
        (0.0, (9, 14, 28)),
        (0.28, (26, 26, 48)),
        (0.46, (78, 48, 62)),
        (horizon_frac, (186, 98, 58)),
        (horizon_frac + 0.08, (112, 62, 48)),
        (1.0, (12, 14, 20)),
    )
    canvas = _build_vertical_gradient(width, height, sky_stops).convert("RGBA")

    # Warm dusk sun bloom behind the mountain saddle.
    sun_x_frac = 0.34 + (digest[3] / 255.0) * 0.32
    bloom = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    bloom_draw = ImageDraw.Draw(bloom)
    sx = round(gw * sun_x_frac)
    bloom_draw.ellipse(
        (sx - gw * 0.38, g_horizon - gh * 0.32, sx + gw * 0.38, g_horizon + gh * 0.24),
        fill=(238, 134, 72, 108),
    )
    bloom_draw.ellipse(
        (sx - gw * 0.16, g_horizon - gh * 0.16, sx + gw * 0.16, g_horizon + gh * 0.10),
        fill=(255, 208, 144, 145),
    )
    canvas = _composite_glow_layer(canvas, bloom, blur_radius=max(6.0, gw * 0.055))

    # Subtle twilight stars in upper sky.
    star_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    star_draw = ImageDraw.Draw(star_layer)
    for _ in range(32):
        st_x = rng.randint(4, max(5, width - 5))
        st_y = rng.randint(4, max(5, round(height * 0.32)))
        alpha = rng.randint(45, 130)
        star_draw.ellipse((st_x - 1, st_y - 1, st_x + 1, st_y + 1), fill=(228, 232, 246, alpha))
    canvas = Image.alpha_composite(canvas, star_layer)

    # Four receding mountain ridges interleaved with soft valley mist bands.
    ridge_specs = (
        (0.50, 0.13, (46, 38, 56, 232), (218, 136, 86, 95)),
        (0.60, 0.12, (30, 28, 44, 242), (226, 132, 74, 82)),
        (0.71, 0.10, (18, 20, 32, 248), (192, 108, 62, 58)),
        (0.83, 0.08, (10, 12, 18, 255), None),
    )
    samples = 42
    for layer_idx, (base_frac, amp_frac, fill_col, rim_col) in enumerate(ridge_specs):
        p1 = rng.uniform(0.0, math.tau)
        p2 = rng.uniform(0.0, math.tau)
        p3 = rng.uniform(0.0, math.tau)
        f1 = rng.uniform(1.4, 2.6)
        f2 = rng.uniform(3.2, 5.8)
        f3 = rng.uniform(7.0, 11.0)

        ridge_pts: list[tuple[float, float]] = []
        for s_idx in range(samples + 1):
            u = s_idx / samples
            wave = (
                0.55 * math.sin(u * math.tau * f1 + p1)
                + 0.30 * math.sin(u * math.tau * f2 + p2)
                + 0.15 * math.cos(u * math.tau * f3 + p3)
            )
            # Carve a natural valley dip near the dusk sun so the glow shines through.
            valley_dip = 0.06 * math.exp(-(((u - sun_x_frac) / 0.22) ** 2))
            y_val = height * (base_frac + valley_dip - amp_frac * (0.5 + 0.5 * wave))
            ridge_pts.append((u * width, y_val))

        ridge_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        r_draw = ImageDraw.Draw(ridge_layer)
        poly = [(0.0, float(height)), *ridge_pts, (float(width), float(height))]
        r_draw.polygon(poly, fill=fill_col)
        canvas = Image.alpha_composite(canvas, ridge_layer)

        if rim_col is not None:
            rim_glow = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
            rg_draw = ImageDraw.Draw(rim_glow)
            scaled_pts = [(pt[0] * gw / width, pt[1] * gh / height) for pt in ridge_pts]
            rg_draw.line(scaled_pts, fill=rim_col, width=2)
            canvas = _composite_glow_layer(canvas, rim_glow, blur_radius=max(1.5, gw * 0.008))

        if layer_idx < 3:
            mist = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
            m_draw = ImageDraw.Draw(mist)
            mist_y = round(gh * (base_frac + 0.02))
            mist_col = (218, 146, 104, 52) if layer_idx == 0 else (126, 118, 146, 44)
            m_draw.ellipse(
                (-gw * 0.12, mist_y - gh * 0.07, gw * 1.12, mist_y + gh * 0.09),
                fill=mist_col,
            )
            canvas = _composite_glow_layer(canvas, mist, blur_radius=max(4.5, gw * 0.036))

    # Subtle distant horizon atmosphere bokeh tucked near the sky saddle.
    canvas = _draw_bokeh_planes(
        canvas,
        rng=rng,
        palette=((242, 162, 92), (224, 102, 64), (176, 152, 198)),
        glow_size=(gw, gh),
        y_min_frac=0.34,
        y_max_frac=0.58,
        far_count=7,
        near_count=4,
    )
    return canvas.convert("RGB")


def _render_coastal_twilight_scene(
    width: int,
    height: int,
    rng: random.Random,
    digest: bytes,
) -> Image.Image:
    horizon_frac = 0.56 + (digest[4] % 6) * 0.008
    horizon_y = round(height * horizon_frac)
    gw = min(width, 320)
    gh = max(48, round(gw * height / max(1, width)))
    g_horizon = round(gh * horizon_frac)

    sky_stops = (
        (0.0, (7, 15, 28)),
        (0.32, (16, 38, 62)),
        (0.50, (42, 72, 96)),
        (horizon_frac, (148, 102, 84)),
        (horizon_frac + 0.02, (20, 44, 62)),
        (0.78, (11, 26, 40)),
        (1.0, (7, 14, 24)),
    )
    canvas = _build_vertical_gradient(width, height, sky_stops).convert("RGBA")

    # Blue-hour horizon glow and coastal lighthouse beacon sweep.
    beacon_on_left = digest[5] % 2 == 0
    beacon_x_frac = 0.22 if beacon_on_left else 0.78
    glow = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    glow_draw.ellipse(
        (gw * 0.14, g_horizon - gh * 0.18, gw * 0.86, g_horizon + gh * 0.14),
        fill=(196, 134, 96, 78),
    )
    bx = round(gw * beacon_x_frac)
    by = round(g_horizon - gh * 0.14)
    beam_dir = 1.0 if beacon_on_left else -1.0
    glow_draw.polygon(
        [
            (bx, by),
            (bx + beam_dir * gw * 0.58, by - gh * 0.16),
            (bx + beam_dir * gw * 0.58, by + gh * 0.04),
        ],
        fill=(248, 224, 174, 62),
    )
    glow_draw.ellipse(
        (bx - gw * 0.06, by - gw * 0.06, bx + gw * 0.06, by + gw * 0.06),
        fill=(255, 220, 152, 165),
    )
    canvas = _composite_glow_layer(canvas, glow, blur_radius=max(4.0, gw * 0.032))

    # Headland silhouettes and grounded beacon tower.
    land = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    land_draw = ImageDraw.Draw(land)
    tower_x = round(width * beacon_x_frac)
    tower_base_y = horizon_y + 2
    tower_top_y = round(horizon_y - height * 0.145)
    tower_half = max(3, width // 140)
    land_draw.polygon(
        [
            (tower_x - tower_half, tower_base_y),
            (tower_x + tower_half, tower_base_y),
            (tower_x + max(2, tower_half - 2), tower_top_y),
            (tower_x - max(2, tower_half - 2), tower_top_y),
        ],
        fill=(15, 22, 34, 252),
    )
    if beacon_on_left:
        headland = [
            (0, horizon_y + 4),
            (0, round(horizon_y - height * 0.09)),
            (round(width * 0.24), round(horizon_y - height * 0.065)),
            (round(width * 0.36), round(horizon_y - height * 0.02)),
            (round(width * 0.45), horizon_y + 4),
        ]
        far_cape = [
            (round(width * 0.64), horizon_y + 3),
            (round(width * 0.80), round(horizon_y - height * 0.04)),
            (width, round(horizon_y - height * 0.06)),
            (width, horizon_y + 3),
        ]
    else:
        headland = [
            (round(width * 0.55), horizon_y + 4),
            (round(width * 0.64), round(horizon_y - height * 0.02)),
            (round(width * 0.76), round(horizon_y - height * 0.065)),
            (width, round(horizon_y - height * 0.09)),
            (width, horizon_y + 4),
        ]
        far_cape = [
            (0, horizon_y + 3),
            (0, round(horizon_y - height * 0.06)),
            (round(width * 0.20), round(horizon_y - height * 0.04)),
            (round(width * 0.36), horizon_y + 3),
        ]
    land_draw.polygon(far_cape, fill=(18, 30, 44, 224))
    land_draw.polygon(headland, fill=(11, 18, 28, 252))

    lamp_r = max(2, width // 210)
    land_draw.ellipse(
        (tower_x - lamp_r, tower_top_y - lamp_r, tower_x + lamp_r, tower_top_y + lamp_r),
        fill=(255, 236, 186, 248),
    )
    canvas = Image.alpha_composite(canvas, land)

    # Shimmering water surface reflections and sea-mist veil.
    water = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    water_draw = ImageDraw.Draw(water)
    for _ in range(56):
        wy = rng.randint(g_horizon + 2, max(g_horizon + 3, gh - 2))
        depth_t = (wy - g_horizon) / max(1, gh - g_horizon)
        span = round(gw * rng.uniform(0.06, 0.26) * (0.4 + 0.9 * depth_t))
        wx = round(gw * rng.uniform(0.08, 0.92))
        if abs(wx - bx) < gw * 0.14 or abs(wx - gw * 0.5) < gw * 0.22:
            col = (232, 168, 114, rng.randint(52, 118))
        else:
            col = (94, 158, 192, rng.randint(36, 84))
        line_w = max(1, round(1 + depth_t))
        water_draw.line((wx - span // 2, wy, wx + span // 2, wy), fill=col, width=line_w)
    water_draw.rectangle((0, g_horizon - 3, gw, g_horizon + 5), fill=(156, 174, 192, 46))
    canvas = _composite_glow_layer(canvas, water, blur_radius=max(1.6, gw * 0.010))

    # Distant coastal harbor bokeh along the horizon headland.
    canvas = _draw_bokeh_planes(
        canvas,
        rng=rng,
        palette=((244, 184, 116), (112, 188, 224), (218, 126, 94)),
        glow_size=(gw, gh),
        y_min_frac=max(0.36, horizon_frac - 0.09),
        y_max_frac=min(0.66, horizon_frac + 0.06),
        far_count=7,
        near_count=6,
    )
    return canvas.convert("RGB")


def _render_studio_spotlight_scene(
    width: int,
    height: int,
    rng: random.Random,
    digest: bytes,
) -> Image.Image:
    horizon_frac = 0.68 + (digest[6] % 5) * 0.008
    horizon_y = round(height * horizon_frac)
    gw = min(width, 320)
    gh = max(48, round(gw * height / max(1, width)))
    g_horizon = round(gh * horizon_frac)

    bg_stops = (
        (0.0, (8, 10, 15)),
        (0.42, (16, 20, 30)),
        (horizon_frac, (28, 30, 40)),
        (horizon_frac + 0.02, (14, 16, 22)),
        (1.0, (7, 9, 13)),
    )
    canvas = _build_vertical_gradient(width, height, bg_stops).convert("RGBA")

    # Warm key spotlight beam + cool rim fill haze.
    from_left = digest[7] % 2 == 0
    src_x = round(gw * (0.20 if from_left else 0.80))
    pool_x = round(gw * (0.56 if from_left else 0.44))
    rim_x = round(gw * (0.86 if from_left else 0.14))

    light_layer = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    l_draw = ImageDraw.Draw(light_layer)
    # Cool steel-blue atmospheric rim fill on opposite side.
    l_draw.ellipse(
        (rim_x - gw * 0.34, gh * 0.08, rim_x + gw * 0.34, gh * 0.78),
        fill=(76, 130, 192, 74),
    )
    # Warm tungsten overhead volumetric cone.
    l_draw.polygon(
        [
            (src_x - gw * 0.07, -6),
            (src_x + gw * 0.07, -6),
            (pool_x + gw * 0.28, g_horizon + gh * 0.16),
            (pool_x - gw * 0.26, g_horizon + gh * 0.16),
        ],
        fill=(234, 152, 84, 72),
    )
    # Floor reflection pool under spotlight.
    l_draw.ellipse(
        (pool_x - gw * 0.30, g_horizon - gh * 0.05, pool_x + gw * 0.30, g_horizon + gh * 0.22),
        fill=(242, 166, 98, 98),
    )
    canvas = _composite_glow_layer(canvas, light_layer, blur_radius=max(7.0, gw * 0.058))

    # Softly blurred receding architectural colonnade silhouettes on flanks.
    arch = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    a_draw = ImageDraw.Draw(arch)
    flank_pillars = (
        (0.00, 0.10, 0.00, 0.88, (9, 11, 16, 232)),
        (0.14, 0.20, 0.05, 0.78, (14, 17, 24, 185)),
        (0.80, 0.86, 0.05, 0.78, (14, 17, 24, 185)),
        (0.90, 1.00, 0.00, 0.88, (9, 11, 16, 232)),
    )
    for x0_f, x1_f, y0_f, y1_f, col in flank_pillars:
        x0 = round(gw * x0_f)
        x1 = round(gw * x1_f)
        y0 = round(gh * y0_f)
        y1 = round(gh * y1_f)
        a_draw.rectangle((x0, y0, x1, y1), fill=col)
        edge_x = x1 if x0_f < 0.5 else x0
        rim_tint = (224, 152, 92, 74) if (x0_f < 0.5) == from_left else (112, 164, 214, 68)
        a_draw.line((edge_x, y0, edge_x, y1), fill=rim_tint, width=2)
    a_draw.rectangle((0, g_horizon - 2, gw, g_horizon + 3), fill=(196, 152, 114, 34))
    canvas = _composite_glow_layer(canvas, arch, blur_radius=max(1.5, gw * 0.009))
    _ = horizon_y

    # Background cinema tungsten & steel bokeh practicals.
    canvas = _draw_bokeh_planes(
        canvas,
        rng=rng,
        palette=((236, 154, 82), (224, 96, 52), (104, 160, 216), (246, 204, 146)),
        glow_size=(gw, gh),
        y_min_frac=0.14,
        y_max_frac=0.78,
        far_count=15,
        near_count=12,
    )
    return canvas.convert("RGB")


def _build_start_frame_still_image(
    *,
    width: int,
    height: int,
    prompt: str,
    seed: int,
    model_id: str,
    character_ref_paths: list[Path],
    progress: float = 1.0,
) -> Image.Image:
    key_material = f"{prompt}|{seed}|{model_id}".encode()
    digest = hashlib.sha256(key_material).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    archetype = _select_scene_archetype(prompt, digest)

    if archetype == "cyber_rain":
        composited = _render_cyber_rain_scene(width, height, rng, digest)
    elif archetype == "dusk_mountain":
        composited = _render_dusk_mountain_scene(width, height, rng, digest)
    elif archetype == "coastal_twilight":
        composited = _render_coastal_twilight_scene(width, height, rng, digest)
    else:
        composited = _render_studio_spotlight_scene(width, height, rng, digest)

    composited = _apply_vignette(composited, corner_floor=0.58)
    composited = _apply_film_grain(composited, rng, strength=0.045)

    # Progressive denoising when rendering intermediate start-frame sampling previews.
    clamped_progress = _clamp(progress, 0.0, 1.0)
    if clamped_progress < 0.999:
        softness = (1.0 - clamped_progress) ** 1.25
        blur_r = max(0.4, min(width, height) * 0.022 * softness)
        composited = composited.filter(ImageFilter.GaussianBlur(radius=blur_r))
        composited = _apply_film_grain(composited, rng, strength=0.18 * softness)
        composited = ImageEnhance.Contrast(composited).enhance(0.76 + 0.24 * clamped_progress)

    # Composite uploaded character reference portraits into a clean top-right reference strip.
    if character_ref_paths:
        margin_x = max(10, round(width * 0.035))
        margin_y = max(10, round(height * 0.045))
        valid_refs = character_ref_paths[:MAX_CHARACTER_INSETS]
        inset_h = max(32, round(height * 0.19))
        inset_w = max(28, round(inset_h * 0.82))
        gap = max(6, round(width * 0.012))
        border = max(2, round(height * 0.004))
        total_strip_w = len(valid_refs) * inset_w + (len(valid_refs) - 1) * gap
        start_x = max(margin_x, width - margin_x - total_strip_w)
        top_strip_y = margin_y
        rgb_draw = ImageDraw.Draw(composited)

        for idx, ref_path in enumerate(valid_refs):
            try:
                with Image.open(ref_path) as opened:
                    transposed = ImageOps.exif_transpose(opened)
                    source_img = transposed if transposed is not None else opened
                    rgb_ref = source_img.convert("RGB")
                    fitted = ImageOps.fit(
                        rgb_ref,
                        (inset_w, inset_h),
                        method=Image.Resampling.LANCZOS,
                    )
            except (OSError, UnidentifiedImageError):
                logger.warning(
                    "Skipping unreadable character reference image during mock still synthesis",
                    extra={"path": str(ref_path)},
                )
                continue

            card_x = start_x + idx * (inset_w + gap)
            rgb_draw.rectangle(
                (
                    card_x - border,
                    top_strip_y - border,
                    card_x + inset_w + border,
                    top_strip_y + inset_h + border,
                ),
                fill=(12, 14, 18),
                outline=ACCENT_CORAL,
                width=max(1, border // 2),
            )
            composited.paste(fitted, (card_x, top_strip_y))

    return composited


def _compute_camera_motion_state(
    preset_id: str,
    u: float,
    seed: int,
) -> tuple[float, float, float, float, float]:
    """Return (zoom, shift_x, shift_y, roll_deg, smear_strength) for normalized progress u."""
    t = _clamp(u, 0.0, 1.0)
    eased = _ease_cubic_in_out(t)
    preset = preset_id.lower()

    if "crash_zoom" in preset:
        q = t * t * t * t
        return (_lerp(1.04, 1.46, q), 0.0, 0.0, 0.0, 0.0)

    if "vertigo" in preset or "dolly_zoom" in preset:
        return (_lerp(1.05, 1.38, t), 0.0, _lerp(-0.18, 0.18, t), 0.0, 0.0)

    if any(tok in preset for tok in ("push", "dolly_in", "zoom_in")):
        return (_lerp(1.04, 1.30, eased), 0.0, _lerp(0.06, -0.06, eased), 0.0, 0.0)

    if any(tok in preset for tok in ("pull", "dolly_out", "zoom_out")):
        return (_lerp(1.30, 1.04, eased), 0.0, _lerp(-0.06, 0.06, eased), 0.0, 0.0)

    if "whip" in preset:
        q5 = _ease_quintic_in_out(t)
        vel = 30.0 * (t * t) * ((1.0 - t) ** 2)
        smear = _clamp(vel / 1.875, 0.0, 1.0)
        return (1.22, _lerp(-0.92, 0.92, q5), 0.0, 0.0, smear)

    if "left" in preset and any(tok in preset for tok in ("truck", "pan", "track")):
        return (1.20, _lerp(0.84, -0.84, eased), 0.0, 0.0, 0.0)

    if "right" in preset and any(tok in preset for tok in ("truck", "pan", "track")):
        return (1.20, _lerp(-0.84, 0.84, eased), 0.0, 0.0, 0.0)

    if "low_arc" in preset:
        eo = _ease_cubic_out(t)
        return (
            _lerp(1.24, 1.12, eo),
            _lerp(-0.62, 0.62, eo),
            _lerp(0.72, -0.52, eo),
            _lerp(-2.5, 1.5, eo),
            0.0,
        )

    if any(tok in preset for tok in ("orbit_ccw", "ccw")):
        arc = math.sin(t * math.pi)
        return (1.18 + 0.08 * arc, _lerp(0.82, -0.82, eased), -0.26 * arc, -1.8 * arc, 0.0)

    if any(tok in preset for tok in ("orbit", "arc", "bullet_time")):
        arc = math.sin(t * math.pi)
        return (1.18 + 0.08 * arc, _lerp(-0.82, 0.82, eased), -0.26 * arc, 1.8 * arc, 0.0)

    if "fpv" in preset or "dive" in preset:
        q2 = t * t
        bank = 9.5 * math.sin(math.pi * _clamp(q2 * 1.1, 0.0, 1.0)) + 2.5 * q2
        return (_lerp(1.08, 1.40, q2), _lerp(0.24, -0.10, q2), _lerp(-0.56, 0.44, q2), bank, 0.0)

    if "crane_down" in preset or "descent" in preset:
        eo = _ease_cubic_out(t)
        return (_lerp(1.10, 1.24, eo), 0.0, _lerp(-0.78, 0.68, eo), 0.0, 0.0)

    if any(tok in preset for tok in ("crane", "overhead", "godseye", "tilt", "pedestal", "aerial")):
        return (_lerp(1.24, 1.06, eased), 0.0, _lerp(0.76, -0.76, eased), 0.0, 0.0)

    if "dutch" in preset or "roll" in preset:
        return (_lerp(1.16, 1.26, eased), 0.0, 0.0, _lerp(0.0, 12.5, eased), 0.0)

    if "snorri" in preset:
        phase = math.tau * t * 2.0
        return (
            1.16 + 0.04 * math.sin(phase),
            0.14 * math.sin(phase),
            0.16 * math.cos(phase + 0.4),
            -2.4 * math.sin(phase),
            0.0,
        )

    if "handheld" in preset:
        phase = math.tau * t
        sx = 0.24 * math.sin(phase) + 0.12 * math.cos(2.0 * phase + 0.6)
        sy = 0.20 * math.cos(phase + 0.4) + 0.08 * math.sin(3.0 * phase)
        roll = 1.8 * math.sin(phase + 0.3) + 0.7 * math.cos(2.0 * phase)
        return (1.12 + 0.025 * math.sin(phase - 0.5), sx, sy, roll, 0.0)

    if "follow" in preset:
        stride = math.tau * t * 2.0
        return (
            _lerp(1.06, 1.24, t),
            0.08 * math.cos(stride),
            0.10 * math.sin(stride),
            0.9 * math.sin(stride),
            0.0,
        )

    if "rack_focus" in preset:
        return (_lerp(1.06, 1.18, eased), 0.0, 0.0, 0.0, 0.0)

    if "locked" in preset or "static" in preset:
        return (1.03, 0.0, 0.0, 0.0, 0.0)

    direction = 1.0 if (seed % 2 == 0) else -1.0
    return (
        _lerp(1.08, 1.22, eased),
        direction * _lerp(-0.32, 0.32, eased),
        _lerp(0.12, -0.12, eased),
        0.0,
        0.0,
    )


def _sample_camera_frame(
    source_canvas: Image.Image,
    *,
    out_width: int,
    out_height: int,
    preset_id: str,
    u: float,
    seed: int,
) -> Image.Image:
    zoom, shift_x, shift_y, roll_deg, smear_strength = _compute_camera_motion_state(
        preset_id,
        u,
        seed,
    )
    src_w, src_h = source_canvas.size
    cx_out = out_width * 0.5
    cy_out = out_height * 0.5

    rad = math.radians(roll_deg)
    cos_t = math.cos(rad)
    sin_t = math.sin(rad)

    base_scale = min(src_w / max(1, out_width), src_h / max(1, out_height))
    scale = base_scale / max(1.0, zoom)

    half_span_x = scale * (cx_out * abs(cos_t) + cy_out * abs(sin_t))
    half_span_y = scale * (cx_out * abs(sin_t) + cy_out * abs(cos_t))

    # Clamp scale so rotated corners always stay inside the overscanned source bounds.
    max_half_x = max(1.0, src_w * 0.5 - 1.0)
    max_half_y = max(1.0, src_h * 0.5 - 1.0)
    if half_span_x > max_half_x or half_span_y > max_half_y:
        shrink = min(max_half_x / max(1e-6, half_span_x), max_half_y / max(1e-6, half_span_y))
        scale *= shrink
        half_span_x *= shrink
        half_span_y *= shrink

    avail_x = max(0.0, max_half_x - half_span_x)
    avail_y = max(0.0, max_half_y - half_span_y)
    src_cx = src_w * 0.5 + _clamp(shift_x, -1.0, 1.0) * avail_x
    src_cy = src_h * 0.5 + _clamp(shift_y, -1.0, 1.0) * avail_y

    a = scale * cos_t
    b = scale * sin_t
    d = -scale * sin_t
    e = scale * cos_t
    c = src_cx - (a * cx_out + b * cy_out)
    f = src_cy - (d * cx_out + e * cy_out)

    frame = source_canvas.transform(
        (out_width, out_height),
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
    )

    if smear_strength > 0.16:
        shift_px = max(2, round(out_width * 0.03 * smear_strength))
        accum = frame
        for dx in (-shift_px, shift_px):
            shifted = ImageChops.offset(frame, dx, 0)
            accum = Image.blend(accum, shifted, 0.28 * smear_strength)
        frame = accum

    if "rack_focus" in preset_id.lower() and u < 0.85:
        softness = max(0.0, 1.0 - _ease_cubic_in_out(u))
        blur_r = min(out_width, out_height) * 0.007 * softness
        if blur_r > 0.35:
            frame = frame.filter(ImageFilter.GaussianBlur(radius=blur_r))

    return frame


def _prepare_exact_frame(
    *,
    image_path: Path | None,
    width: int,
    height: int,
    prompt: str,
    seed: int,
    model_id: str,
) -> Image.Image:
    if image_path is not None:
        try:
            with Image.open(image_path) as opened:
                transposed = ImageOps.exif_transpose(opened)
                source_img = transposed if transposed is not None else opened
                rgb_img = source_img.convert("RGB")
                return ImageOps.fit(
                    rgb_img,
                    (width, height),
                    method=Image.Resampling.BILINEAR,
                )
        except (OSError, UnidentifiedImageError):
            logger.warning(
                "Falling back to atmospheric scene still after unreadable reference frame",
                extra={"path": str(image_path)},
            )

    return _build_start_frame_still_image(
        width=width,
        height=height,
        prompt=prompt,
        seed=seed,
        model_id=model_id,
        character_ref_paths=[],
        progress=1.0,
    )


def _prepare_overscan_source_canvas(
    *,
    start_frame_path: Path | None,
    width: int,
    height: int,
    prompt: str,
    seed: int,
    model_id: str,
) -> Image.Image:
    over_w = max(width + 32, round(width * MOTION_OVERSCAN_FACTOR))
    over_h = max(height + 32, round(height * MOTION_OVERSCAN_FACTOR))
    if over_w % 2 != 0:
        over_w += 1
    if over_h % 2 != 0:
        over_h += 1

    if start_frame_path is not None:
        try:
            with Image.open(start_frame_path) as opened:
                transposed = ImageOps.exif_transpose(opened)
                source_img = transposed if transposed is not None else opened
                rgb_img = source_img.convert("RGB")
                return ImageOps.fit(
                    rgb_img,
                    (over_w, over_h),
                    method=Image.Resampling.BILINEAR,
                )
        except (OSError, UnidentifiedImageError):
            logger.warning(
                "Falling back to atmospheric scene still after unreadable start frame",
                extra={"path": str(start_frame_path)},
            )

    return _build_start_frame_still_image(
        width=over_w,
        height=over_h,
        prompt=prompt,
        seed=seed,
        model_id=model_id,
        character_ref_paths=[],
        progress=1.0,
    )


def _compute_uni3c_mini_points(
    *,
    preset_id: str,
    digest: bytes,
    trajectory_points: tuple[tuple[float, float], ...],
    box: tuple[int, int, int, int],
) -> list[tuple[int, int]]:
    left, top, right, bottom = box
    span_w = max(4, right - left)
    span_h = max(4, bottom - top)

    if len(trajectory_points) >= 2:
        xs = [pt[0] for pt in trajectory_points]
        ys = [pt[1] for pt in trajectory_points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        dx = max(max_x - min_x, 1e-6)
        dy = max(max_y - min_y, 1e-6)
        scale = min(span_w / dx, span_h / dy)
        offset_x = left + (span_w - dx * scale) * 0.5
        offset_y = top + (span_h - dy * scale) * 0.5
        return [
            (
                round(offset_x + (px - min_x) * scale),
                round(offset_y + (max_y - py) * scale),
            )
            for px, py in trajectory_points
        ]

    curve_sign = -1.0 if (digest[13] % 2 == 0 or "cw" in preset_id.lower()) else 1.0
    points: list[tuple[int, int]] = []
    for idx in range(13):
        u = idx / 12.0
        px = round(left + span_w * u)
        arc = math.sin(u * math.pi) * (span_h * 0.42) * curve_sign
        py = round((top + bottom) * 0.5 + arc)
        points.append((px, max(top, min(bottom, py))))
    return points


def _interpolate_polyline(
    points: list[tuple[int, int]],
    t: float,
) -> tuple[int, int]:
    if not points:
        return (PREVIEW_WIDTH // 2, PREVIEW_HEIGHT // 2)
    if len(points) == 1:
        return points[0]
    clamped = _clamp(t, 0.0, 1.0)
    scaled = clamped * (len(points) - 1)
    lo = math.floor(scaled)
    hi = min(len(points) - 1, lo + 1)
    frac = scaled - lo
    x = round(points[lo][0] + (points[hi][0] - points[lo][0]) * frac)
    y = round(points[lo][1] + (points[hi][1] - points[lo][1]) * frac)
    return (x, y)


def _draw_filmic_telemetry_overlay(
    img: Image.Image,
    *,
    label: str,
    progress: float,
    right_tags: str = "",
    engine_backend: str = ENGINE_BACKEND_WAN,
    enable_audio: bool = False,
    preset_id: str = "default",
    digest: bytes = b"\x00" * 32,
    step: int = 1,
    total_steps: int = 1,
    trajectory_points: tuple[tuple[float, float], ...] = (),
    trajectory_frame_count: int = 0,
) -> Image.Image:
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    # Translucent minimal viewfinder corner ticks.
    margin = 9
    tick = 9
    tick_col = (232, 238, 246, 92)
    for cx_pt, dx in ((margin, tick), (w - margin, -tick)):
        for cy_pt, dy in ((margin, tick), (h - 24, -tick)):
            draw.line((cx_pt, cy_pt, cx_pt + dx, cy_pt), fill=tick_col, width=1)
            draw.line((cx_pt, cy_pt, cx_pt, cy_pt + dy), fill=tick_col, width=1)

    # Compact translucent trajectory card for Uni3C 3D camera renders.
    if engine_backend == ENGINE_BACKEND_UNI3C:
        card_w, card_h = 74, 42
        x0, y0 = w - card_w - 8, 8
        x1, y1 = x0 + card_w, y0 + card_h
        draw.rounded_rectangle(
            (x0, y0, x1, y1),
            radius=4,
            fill=(8, 10, 14, 184),
            outline=(116, 198, 255, 132),
            width=1,
        )
        pts = _compute_uni3c_mini_points(
            preset_id=preset_id,
            digest=digest,
            trajectory_points=trajectory_points,
            box=(x0 + 8, y0 + 8, x1 - 8, y1 - 8),
        )
        if len(pts) >= 2:
            draw.line(pts, fill=(116, 198, 255, 190), width=1)
            t_prog = (step - 1) / max(1, total_steps - 1) if total_steps > 1 else 1.0
            cx, cy = _interpolate_polyline(pts, t_prog)
            draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=(*ACCENT_CORAL, 245))
        if trajectory_frame_count > 0:
            draw.text(
                (x0 + 5, y0 + 2),
                f"{trajectory_frame_count}F",
                fill=(186, 224, 252, 220),
                font=font,
            )

    # Minimal translucent bottom telemetry bar with subtle progress hairline.
    bar_top = h - 20
    draw.rectangle((0, bar_top, w, h), fill=(8, 10, 14, 192))
    draw.line((0, bar_top, w, bar_top), fill=(255, 255, 255, 24), width=1)
    draw.text((8, bar_top + 4), label, fill=(228, 232, 240, 235), font=font)

    if engine_backend in {ENGINE_BACKEND_LTX, ENGINE_BACKEND_S2V} and enable_audio:
        meter_right = w - 8 if not right_tags else max(180, w - len(right_tags) * 6 - 18)
        for idx in range(7):
            phase = (digest[idx % len(digest)] / 255.0) * math.tau + step * 0.7 + idx * 0.55
            bh = 2 + round((math.sin(phase) * 0.5 + 0.5) * 8)
            bx = meter_right - (7 - idx) * 4
            draw.rectangle((bx, h - 5 - bh, bx + 2, h - 5), fill=(82, 212, 232, 210))

    if right_tags:
        tag_x = max(120, w - len(right_tags) * 6 - 8)
        draw.text((tag_x, bar_top + 4), right_tags, fill=(184, 196, 214, 220), font=font)

    fill_w = round(w * _clamp(progress, 0.0, 1.0))
    if fill_w > 0:
        draw.line((0, h - 1, fill_w, h - 1), fill=(*ACCENT_CORAL, 235), width=2)

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _render_preview_jpeg_b64(
    *,
    preset_id: str,
    seed: int,
    step: int,
    total_steps: int,
    engine_backend: str = ENGINE_BACKEND_WAN,
    enable_audio: bool = False,
    upscale_2x: bool = False,
    interpolate_fps: int = 0,
    trajectory_frame_count: int = 0,
    trajectory_points: tuple[tuple[float, float], ...] = (),
    source_video_filename: str | None = None,
    base_canvas: Image.Image | None = None,
    prompt: str = "",
    job_kind: str = "",
    end_canvas: Image.Image | None = None,
) -> str:
    digest = hashlib.sha256(f"{engine_backend}:{preset_id}:{seed}".encode()).digest()
    progress = _clamp(step / max(1, total_steps), 0.0, 1.0)
    motion_u = (step - 1) / max(1, total_steps - 1) if total_steps > 1 else 1.0

    canvas = base_canvas
    if canvas is None:
        canvas = _prepare_overscan_source_canvas(
            start_frame_path=None,
            width=PREVIEW_WIDTH,
            height=PREVIEW_HEIGHT,
            prompt=prompt,
            seed=seed,
            model_id=engine_backend,
        )

    if job_kind == JOB_KIND_FLF2V and end_canvas is not None:
        start_fit = ImageOps.fit(
            canvas,
            (PREVIEW_WIDTH, PREVIEW_HEIGHT),
            method=Image.Resampling.BILINEAR,
        )
        end_fit = ImageOps.fit(
            end_canvas,
            (PREVIEW_WIDTH, PREVIEW_HEIGHT),
            method=Image.Resampling.BILINEAR,
        )
        img = Image.blend(start_fit, end_fit, _ease_cubic_in_out(motion_u))
    else:
        img = _sample_camera_frame(
            canvas,
            out_width=PREVIEW_WIDTH,
            out_height=PREVIEW_HEIGHT,
            preset_id=preset_id,
            u=motion_u,
            seed=seed,
        )

    # Progressively denoise and sharpen from latent haze toward the crisp final frame.
    noise_amt = (1.0 - progress) ** 1.35
    if noise_amt > 0.02:
        img = img.filter(ImageFilter.GaussianBlur(radius=max(0.35, 3.6 * noise_amt)))
        step_rng = random.Random(int.from_bytes(digest[:8], "big") ^ (step * 2654435761))
        img = _apply_film_grain(img, step_rng, strength=0.22 * noise_amt)
        img = ImageEnhance.Contrast(img).enhance(0.78 + 0.22 * progress)

    short_preset = preset_id[:24]
    if job_kind == JOB_KIND_S2V or engine_backend == ENGINE_BACKEND_S2V:
        label = f"Wan 2.2 S2V | Lip-Sync | {step}/{total_steps}"
    elif job_kind == JOB_KIND_FLF2V:
        label = f"FLF2V | {short_preset[:16]} | {step}/{total_steps}"
    elif engine_backend == ENGINE_BACKEND_LTX:
        audio_tag = "+AUD" if enable_audio else ""
        label = f"LTX-2.3{audio_tag} | {short_preset[:14]} | {step}/{total_steps}"
    elif engine_backend == ENGINE_BACKEND_UNI3C:
        label = f"Uni3C 3D | {short_preset[:14]} | {step}/{total_steps}"
    elif engine_backend == ENGINE_BACKEND_RECAMMASTER:
        src_hint = (
            Path(source_video_filename).name[:14] if source_video_filename else short_preset[:14]
        )
        label = f"ReCam | {src_hint} | {step}/{total_steps}"
    else:
        label = f"{short_preset} | {step}/{total_steps}"

    tags: list[str] = []
    if upscale_2x:
        tags.append("2X")
    if interpolate_fps > 0:
        tags.append(f"{interpolate_fps}FPS")
    if enable_audio and engine_backend not in {ENGINE_BACKEND_LTX, ENGINE_BACKEND_S2V}:
        tags.append("AUD")

    img = _draw_filmic_telemetry_overlay(
        img,
        label=label,
        progress=progress,
        right_tags=" ".join(tags),
        engine_backend=engine_backend,
        enable_audio=enable_audio,
        preset_id=preset_id,
        digest=digest,
        step=step,
        total_steps=total_steps,
        trajectory_points=trajectory_points,
        trajectory_frame_count=trajectory_frame_count,
    )

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _render_start_frame_preview_jpeg_b64(
    *,
    prompt: str,
    seed: int,
    model_id: str,
    character_ref_paths: list[Path],
    step: int,
    total_steps: int,
) -> str:
    progress = _clamp(step / max(1, total_steps), 0.0, 1.0)
    img = _build_start_frame_still_image(
        width=PREVIEW_WIDTH,
        height=PREVIEW_HEIGHT,
        prompt=prompt,
        seed=seed,
        model_id=model_id,
        character_ref_paths=character_ref_paths,
        progress=progress,
    )
    short_model = model_id[:22]
    img = _draw_filmic_telemetry_overlay(
        img,
        label=f"{short_model} | step {step}/{total_steps}",
        progress=progress,
    )

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _synthesize_start_frame_png_sync(
    *,
    output_path: Path,
    meta: _StartFrameMeta,
    character_ref_paths: list[Path],
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = _build_start_frame_still_image(
        width=meta.width,
        height=meta.height,
        prompt=meta.prompt,
        seed=meta.seed,
        model_id=meta.model_id,
        character_ref_paths=character_ref_paths,
        progress=1.0,
    )
    tmp_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp.png")
    try:
        img.save(tmp_path, format="PNG")
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def _build_source_video_motion_filter(
    width: int,
    height: int,
    duration_sec: float,
    preset_id: str,
) -> str:
    overscan_w = width + max(48, (width // 6) * 2)
    overscan_h = height + max(48, (height // 6) * 2)
    preset = preset_id.lower()
    dur = f"{duration_sec:.3f}"
    # Smoothstep easing expression in FFmpeg time t: s = min(1, t/dur), e = s*s*(3-2*s).
    eased = f"pow(min(1\\,t/{dur})\\,2)*(3-2*min(1\\,t/{dur}))"

    if "left" in preset and any(tok in preset for tok in ("pan", "truck", "track")):
        x_expr = f"(in_w-out_w)*(1-({eased}))"
        y_expr = "(in_h-out_h)/2"
    elif any(tok in preset for tok in ("pan", "truck", "orbit", "arc", "track")):
        x_expr = f"(in_w-out_w)*({eased})"
        y_expr = "(in_h-out_h)/2"
    elif "crane_down" in preset or "descent" in preset:
        x_expr = "(in_w-out_w)/2"
        y_expr = f"(in_h-out_h)*({eased})"
    elif any(tok in preset for tok in ("tilt", "crane", "pedestal", "aerial", "overhead")):
        x_expr = "(in_w-out_w)/2"
        y_expr = f"(in_h-out_h)*(1-({eased}))"
    elif any(tok in preset for tok in ("pull", "dolly_out", "zoom_out")):
        x_expr = f"(in_w-out_w)*(0.75-0.5*({eased}))"
        y_expr = f"(in_h-out_h)*(0.75-0.5*({eased}))"
    else:
        x_expr = f"(in_w-out_w)*(0.25+0.5*({eased}))"
        y_expr = f"(in_h-out_h)*(0.25+0.5*({eased}))"

    return (
        f"scale={overscan_w + 2}:{overscan_h + 2}:force_original_aspect_ratio=increase,"
        f"crop={overscan_w}:{overscan_h},"
        f"crop={width}:{height}:x={x_expr}:y={y_expr},"
        "setsar=1"
    )


def _build_ambient_chord_expr(seed: int) -> str:
    root = _AMBIENT_CHORD_ROOTS_HZ[abs(seed) % len(_AMBIENT_CHORD_ROOTS_HZ)]
    fifth = round(root * 1.4983, 2)
    octave = round(root * 2.0, 2)
    tenth = round(root * 2.5198, 2)
    left = (
        f"0.45*sin(2*PI*{root}*t)"
        f"+0.30*sin(2*PI*{fifth}*t)"
        f"+0.20*sin(2*PI*{octave}*t)"
        f"+0.12*sin(2*PI*{tenth}*t)*0.5*(1+sin(2*PI*0.35*t))"
    )
    right = (
        f"0.45*sin(2*PI*{root}*t)"
        f"+0.30*sin(2*PI*{round(fifth + 0.6, 2)}*t)"
        f"+0.20*sin(2*PI*{octave}*t)"
        f"+0.12*sin(2*PI*{round(tenth + 0.7, 2)}*t)*0.5*(1+cos(2*PI*0.35*t))"
    )
    return f"{left}|{right}"


def _build_speech_cadence_audio_expr(seed: int) -> str:
    base_f0 = 135.0 + float(abs(seed) % 55)
    f2 = round(base_f0 * 2.0, 2)
    f3 = round(base_f0 * 3.15, 2)
    cadence = "(0.35+0.65*sin(2*PI*2.4*t)*sin(2*PI*2.4*t))*(0.65+0.35*sin(2*PI*0.7*t))"
    voice = (
        f"({cadence})*(0.48*sin(2*PI*{base_f0:.2f}*t)+0.32*sin(2*PI*{f2}*t)+0.18*sin(2*PI*{f3}*t))"
    )
    return f"{voice}|{voice}"


def _append_audio_bed_args(args: list[str], *, include_audio: bool, seed: int) -> None:
    if not include_audio:
        return
    chord_expr = _build_ambient_chord_expr(seed)
    args.extend(["-f", "lavfi", "-i", f"aevalsrc={chord_expr}:s=48000"])


def _append_output_encoding_args(
    args: list[str],
    *,
    vf: str | None,
    include_audio: bool,
    drop_input_audio: bool,
    tmp_path: Path,
) -> None:
    if include_audio:
        args.extend(["-map", "0:v:0", "-map", "1:a:0"])
    elif drop_input_audio:
        args.append("-an")

    if vf:
        args.extend(["-vf", vf])

    if include_audio:
        args.extend(
            [
                "-filter:a",
                "volume=0.22,aformat=channel_layouts=stereo",
                "-shortest",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
            ]
        )

    args.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
            str(tmp_path),
        ]
    )


async def _wait_step_or_cancel(cancel_event: asyncio.Event, delay_sec: float) -> bool:
    if cancel_event.is_set():
        return True
    if delay_sec <= 0:
        await asyncio.sleep(0)
        return cancel_event.is_set()
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(delay_sec):
            await cancel_event.wait()
    return cancel_event.is_set()


class MockEngineAdapter:
    """Deterministic zero-GPU inference adapter producing previews and playable H.264 MP4 clips."""

    engine_id: str = "mock"

    def __init__(
        self,
        *,
        work_dir: Path,
        step_delay_sec: float = 0.05,
        total_steps: int = 10,
        force_disconnected: bool = False,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.step_delay_sec = max(0.0, step_delay_sec)
        self.total_steps = max(1, total_steps)
        self.force_disconnected = force_disconnected
        self.free_memory_calls: int = 0
        self.interrupt_calls: int = 0
        self.uploaded_images: dict[str, Path] = {}
        self.submitted_graphs: dict[str, dict[str, Any]] = {}
        self._uploads_dir = self.work_dir / "uploads"
        self._outputs_dir = self.work_dir / "outputs"
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._active_processes: dict[str, asyncio.subprocess.Process] = {}
        self._last_unload_models: bool = True

    async def health(self) -> EngineHealth:
        return EngineHealth(
            engine_id=self.engine_id,
            connected=not self.force_disconnected,
            url="mock://local",
            vram_used_mb=2048 if not self.force_disconnected else 0,
            vram_total_mb=12288,
        )

    async def upload_image(self, path: Path) -> str:
        source = Path(path)
        if not await asyncio.to_thread(source.is_file):
            raise FileNotFoundError(f"Input image not found: {source}")
        filename = source.name
        dest = self._uploads_dir / filename
        await asyncio.to_thread(_copy_file_atomic, source, dest)
        self.uploaded_images[filename] = dest
        return filename

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        if self.force_disconnected:
            raise EngineUnavailableError(
                "Mock inference engine is currently disconnected.",
                diagnostic_detail=f"client_id={client_id}",
            )
        prompt_id = str(uuid.uuid4())
        self.submitted_graphs[prompt_id] = copy.deepcopy(graph)
        self._cancel_events[prompt_id] = asyncio.Event()
        return prompt_id

    async def _resolve_media_file(self, media_ref: str | None) -> Path | None:
        if media_ref is None:
            return None
        candidates: list[Path] = []
        registered = self.uploaded_images.get(media_ref)
        if registered is not None:
            candidates.append(registered)
        candidates.append(self._uploads_dir / Path(media_ref).name)
        candidates.append(Path(media_ref))
        return await asyncio.to_thread(_first_existing_file, candidates)

    async def _resolve_start_frame(self, start_frame_ref: str | None) -> Path | None:
        return await self._resolve_media_file(start_frame_ref)

    async def _resolve_character_refs(self, filenames: tuple[str, ...]) -> list[Path]:
        resolved: list[Path] = []
        for ref_name in filenames:
            candidates: list[Path] = []
            registered = self.uploaded_images.get(ref_name)
            if registered is not None:
                candidates.append(registered)
            candidates.append(self._uploads_dir / Path(ref_name).name)
            found = await asyncio.to_thread(_first_existing_file, candidates)
            if found is not None:
                resolved.append(found)
        return resolved

    async def _stream_start_frame_events(
        self,
        prompt_id: str,
        meta_dict: dict[str, Any],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[EngineEvent]:
        meta = _extract_start_frame_meta(meta_dict)
        total_steps = START_FRAME_STEPS
        oom_step = min(2, total_steps)
        character_ref_paths = await self._resolve_character_refs(meta.character_ref_filenames)

        yield EngineEvent(
            kind="stage",
            stage="Loading Start-Frame Model",
            step=0,
            total_steps=total_steps,
        )

        for step in range(1, total_steps + 1):
            if cancel_event.is_set():
                yield EngineEvent(
                    kind="error",
                    stage="Sampling Start Frame",
                    step=step - 1,
                    total_steps=total_steps,
                    error_code="CANCELLED",
                    error_message="Start-frame render interrupted by user.",
                )
                return

            if meta.simulate_oom and step == oom_step:
                yield EngineEvent(
                    kind="error",
                    stage="Sampling Start Frame",
                    step=step,
                    total_steps=total_steps,
                    error_code="CUDA_OOM",
                    error_message="CUDA out of memory while sampling start-frame image.",
                )
                return

            if await _wait_step_or_cancel(cancel_event, self.step_delay_sec):
                yield EngineEvent(
                    kind="error",
                    stage="Sampling Start Frame",
                    step=step - 1,
                    total_steps=total_steps,
                    error_code="CANCELLED",
                    error_message="Start-frame render interrupted by user.",
                )
                return

            yield EngineEvent(
                kind="progress",
                stage="Sampling Start Frame",
                step=step,
                total_steps=total_steps,
            )

            preview_b64 = await asyncio.to_thread(
                _render_start_frame_preview_jpeg_b64,
                prompt=meta.prompt,
                seed=meta.seed,
                model_id=meta.model_id,
                character_ref_paths=character_ref_paths,
                step=step,
                total_steps=total_steps,
            )
            yield EngineEvent(
                kind="preview",
                stage="Sampling Start Frame",
                step=step,
                total_steps=total_steps,
                preview_jpeg_b64=preview_b64,
            )

        if cancel_event.is_set():
            yield EngineEvent(
                kind="error",
                stage="Saving Start Frame",
                step=total_steps,
                total_steps=total_steps,
                error_code="CANCELLED",
                error_message="Start-frame render interrupted by user.",
            )
            return

        out_path = self._outputs_dir / f"startframe_{prompt_id}.png"
        await asyncio.to_thread(
            _synthesize_start_frame_png_sync,
            output_path=out_path,
            meta=meta,
            character_ref_paths=character_ref_paths,
        )

        yield EngineEvent(
            kind="completed",
            stage="Complete",
            step=total_steps,
            total_steps=total_steps,
            output_ref=OutputRef(
                filename=out_path.name,
                kind="output",
                local_path=str(out_path),
            ),
            peak_vram_mb=START_FRAME_PEAK_VRAM_MB,
        )

    async def _run_ffmpeg(
        self,
        prompt_id: str,
        args: list[str],
        cancel_event: asyncio.Event,
    ) -> tuple[int, str]:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        self._active_processes[prompt_id] = proc
        try:
            if cancel_event.is_set() and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            _, stderr_bytes = await proc.communicate()
        finally:
            self._active_processes.pop(prompt_id, None)
        returncode = proc.returncode if proc.returncode is not None else -1
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        return returncode, stderr_text

    async def _encode_animated_canvas_mp4(
        self,
        *,
        prompt_id: str,
        ffmpeg_bin: str,
        source_canvas: Image.Image,
        meta: _RenderMeta,
        tmp_path: Path,
        cancel_event: asyncio.Event,
    ) -> tuple[int, str]:
        include_audio = _should_mux_ltx_native_audio(meta)
        num_frames = max(2, round(meta.duration_sec * meta.fps))
        args: list[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{meta.width}x{meta.height}",
            "-r",
            str(meta.fps),
            "-i",
            "pipe:0",
        ]
        _append_audio_bed_args(args, include_audio=include_audio, seed=meta.seed)
        if include_audio:
            args.extend(["-t", f"{num_frames / meta.fps:.3f}"])
        _append_output_encoding_args(
            args,
            vf=None,
            include_audio=include_audio,
            drop_input_audio=False,
            tmp_path=tmp_path,
        )

        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        self._active_processes[prompt_id] = proc
        stderr_task = asyncio.create_task(proc.stderr.read()) if proc.stderr is not None else None
        try:
            assert proc.stdin is not None
            for frame_idx in range(num_frames):
                if cancel_event.is_set():
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    break
                u = frame_idx / max(1, num_frames - 1)
                frame_bytes = await asyncio.to_thread(
                    _render_motion_frame_bytes,
                    source_canvas,
                    meta.width,
                    meta.height,
                    meta.preset_id,
                    u,
                    meta.seed,
                )
                try:
                    proc.stdin.write(frame_bytes)
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    break
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                proc.stdin.close()
                await proc.stdin.wait_closed()
            returncode = await proc.wait()
            stderr_bytes = await stderr_task if stderr_task is not None else b""
        finally:
            self._active_processes.pop(prompt_id, None)
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stderr_task

        return returncode, stderr_bytes.decode("utf-8", errors="replace").strip()

    async def _encode_flf2v_blend_mp4(
        self,
        *,
        prompt_id: str,
        ffmpeg_bin: str,
        start_img: Image.Image,
        end_img: Image.Image,
        meta: _RenderMeta,
        tmp_path: Path,
        cancel_event: asyncio.Event,
    ) -> tuple[int, str]:
        num_frames = max(2, round(meta.duration_sec * meta.fps))
        args: list[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{meta.width}x{meta.height}",
            "-r",
            str(meta.fps),
            "-i",
            "pipe:0",
        ]
        _append_output_encoding_args(
            args,
            vf=None,
            include_audio=False,
            drop_input_audio=True,
            tmp_path=tmp_path,
        )

        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        self._active_processes[prompt_id] = proc
        stderr_task = asyncio.create_task(proc.stderr.read()) if proc.stderr is not None else None
        try:
            assert proc.stdin is not None
            for frame_idx in range(num_frames):
                if cancel_event.is_set():
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    break
                u = frame_idx / max(1, num_frames - 1)
                frame_bytes = await asyncio.to_thread(
                    _render_flf2v_frame_bytes,
                    start_img,
                    end_img,
                    u,
                )
                try:
                    proc.stdin.write(frame_bytes)
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    break
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                proc.stdin.close()
                await proc.stdin.wait_closed()
            returncode = await proc.wait()
            stderr_bytes = await stderr_task if stderr_task is not None else b""
        finally:
            self._active_processes.pop(prompt_id, None)
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stderr_task

        return returncode, stderr_bytes.decode("utf-8", errors="replace").strip()

    async def _encode_s2v_talking_mp4(
        self,
        *,
        prompt_id: str,
        ffmpeg_bin: str,
        portrait_canvas: Image.Image,
        dialogue_audio_path: Path | None,
        meta: _RenderMeta,
        tmp_path: Path,
        cancel_event: asyncio.Event,
    ) -> tuple[int, str]:
        num_frames = max(2, round(meta.duration_sec * meta.fps))
        exact_dur = num_frames / float(meta.fps)
        args: list[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{meta.width}x{meta.height}",
            "-r",
            str(meta.fps),
            "-i",
            "pipe:0",
        ]
        if dialogue_audio_path is not None:
            args.extend(["-i", str(dialogue_audio_path)])
            audio_filter = (
                f"apad=whole_dur={exact_dur:.6f},"
                f"atrim=0:{exact_dur:.6f},"
                "asetpts=PTS-STARTPTS,"
                "aformat=channel_layouts=stereo"
            )
        else:
            speech_expr = _build_speech_cadence_audio_expr(meta.seed)
            args.extend(["-f", "lavfi", "-i", f"aevalsrc={speech_expr}:s=48000:d={exact_dur:.6f}"])
            audio_filter = "volume=0.45,aformat=channel_layouts=stereo"

        args.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-filter:a",
                audio_filter,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(tmp_path),
            ]
        )

        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        self._active_processes[prompt_id] = proc
        stderr_task = asyncio.create_task(proc.stderr.read()) if proc.stderr is not None else None
        try:
            assert proc.stdin is not None
            for frame_idx in range(num_frames):
                if cancel_event.is_set():
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    break
                u = frame_idx / max(1, num_frames - 1)
                frame_bytes = await asyncio.to_thread(
                    _render_s2v_frame_bytes,
                    portrait_canvas,
                    meta.width,
                    meta.height,
                    u,
                    meta.seed,
                )
                try:
                    proc.stdin.write(frame_bytes)
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    break
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                proc.stdin.close()
                await proc.stdin.wait_closed()
            returncode = await proc.wait()
            stderr_bytes = await stderr_task if stderr_task is not None else b""
        finally:
            self._active_processes.pop(prompt_id, None)
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stderr_task

        return returncode, stderr_bytes.decode("utf-8", errors="replace").strip()

    async def _synthesize_mp4(
        self,
        prompt_id: str,
        meta: _RenderMeta,
        cancel_event: asyncio.Event,
    ) -> Path | None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise EngineUnavailableError(
                "FFmpeg binary is required for mock video synthesis but was not found on PATH.",
                error_code="FFMPEG_MISSING",
                primary_action="Install FFmpeg",
            )

        await asyncio.to_thread(_ensure_dir, self._outputs_dir)
        output_path = self._outputs_dir / f"mock_{prompt_id}.mp4"
        tmp_path = self._outputs_dir / f".mock_{prompt_id}.{uuid.uuid4().hex}.tmp.mp4"
        source_video_path = await self._resolve_media_file(meta.source_video_filename)
        start_frame_path = await self._resolve_start_frame(meta.start_frame_ref)

        if meta.job_kind == JOB_KIND_FLF2V:
            end_frame_path = await self._resolve_media_file(meta.end_frame_ref)
            start_img = await asyncio.to_thread(
                _prepare_exact_frame,
                image_path=start_frame_path,
                width=meta.width,
                height=meta.height,
                prompt=meta.prompt,
                seed=meta.seed,
                model_id=meta.engine_backend,
            )
            end_img = await asyncio.to_thread(
                _prepare_exact_frame,
                image_path=end_frame_path,
                width=meta.width,
                height=meta.height,
                prompt=f"{meta.prompt} closing shot",
                seed=meta.seed ^ 0x5F3759DF,
                model_id=f"{meta.engine_backend}_end",
            )
            returncode, stderr_text = await self._encode_flf2v_blend_mp4(
                prompt_id=prompt_id,
                ffmpeg_bin=ffmpeg_bin,
                start_img=start_img,
                end_img=end_img,
                meta=meta,
                tmp_path=tmp_path,
                cancel_event=cancel_event,
            )
            if cancel_event.is_set():
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                return None
            if returncode != 0:
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                raise RuntimeError(
                    f"FFmpeg FLF2V synthesis failed (exit {returncode}): {stderr_text}"
                )
            await asyncio.to_thread(_replace_file, tmp_path, output_path)
            return output_path

        if meta.job_kind == JOB_KIND_S2V or meta.engine_backend == ENGINE_BACKEND_S2V:
            dialogue_audio_path = await self._resolve_media_file(meta.dialogue_audio_ref)
            portrait_canvas = await asyncio.to_thread(
                _prepare_overscan_source_canvas,
                start_frame_path=start_frame_path,
                width=meta.width,
                height=meta.height,
                prompt=meta.prompt or "portrait speaker studio lighting",
                seed=meta.seed,
                model_id=ENGINE_BACKEND_S2V,
            )
            returncode, stderr_text = await self._encode_s2v_talking_mp4(
                prompt_id=prompt_id,
                ffmpeg_bin=ffmpeg_bin,
                portrait_canvas=portrait_canvas,
                dialogue_audio_path=dialogue_audio_path,
                meta=meta,
                tmp_path=tmp_path,
                cancel_event=cancel_event,
            )
            if cancel_event.is_set():
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                return None
            if returncode != 0 and dialogue_audio_path is not None:
                logger.warning(
                    "Falling back to synthetic speech-cadence audio after S2V dialogue mux failed",
                    extra={
                        "prompt_id": prompt_id,
                        "path": str(dialogue_audio_path),
                        "stderr": stderr_text,
                    },
                )
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                returncode, stderr_text = await self._encode_s2v_talking_mp4(
                    prompt_id=prompt_id,
                    ffmpeg_bin=ffmpeg_bin,
                    portrait_canvas=portrait_canvas,
                    dialogue_audio_path=None,
                    meta=meta,
                    tmp_path=tmp_path,
                    cancel_event=cancel_event,
                )
                if cancel_event.is_set():
                    await asyncio.to_thread(_unlink_if_exists, tmp_path)
                    return None
            if returncode != 0:
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                raise RuntimeError(
                    f"FFmpeg S2V synthesis failed (exit {returncode}): {stderr_text}"
                )
            await asyncio.to_thread(_replace_file, tmp_path, output_path)
            return output_path

        include_audio = _should_mux_ltx_native_audio(meta)
        encoded = False
        if source_video_path is not None:
            vf_parts = [
                _build_source_video_motion_filter(
                    meta.width,
                    meta.height,
                    meta.duration_sec,
                    meta.preset_id,
                ),
                f"fps={meta.fps}",
            ]
            source_video_args: list[str] = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-stream_loop",
                "-1",
                "-i",
                str(source_video_path),
            ]
            _append_audio_bed_args(
                source_video_args,
                include_audio=include_audio,
                seed=meta.seed,
            )
            source_video_args.extend(["-t", f"{meta.duration_sec:.3f}"])
            _append_output_encoding_args(
                source_video_args,
                vf=",".join(vf_parts),
                include_audio=include_audio,
                drop_input_audio=not include_audio,
                tmp_path=tmp_path,
            )
            returncode, stderr_text = await self._run_ffmpeg(
                prompt_id,
                source_video_args,
                cancel_event,
            )
            if cancel_event.is_set():
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                return None
            if returncode == 0:
                encoded = True
            else:
                logger.warning(
                    "Falling back to atmospheric scene synthesis after source-video re-film failed",
                    extra={
                        "prompt_id": prompt_id,
                        "path": str(source_video_path),
                        "stderr": stderr_text,
                    },
                )
                await asyncio.to_thread(_unlink_if_exists, tmp_path)

        if not encoded:
            source_canvas = await asyncio.to_thread(
                _prepare_overscan_source_canvas,
                start_frame_path=start_frame_path,
                width=meta.width,
                height=meta.height,
                prompt=meta.prompt,
                seed=meta.seed,
                model_id=meta.engine_backend,
            )
            returncode, stderr_text = await self._encode_animated_canvas_mp4(
                prompt_id=prompt_id,
                ffmpeg_bin=ffmpeg_bin,
                source_canvas=source_canvas,
                meta=meta,
                tmp_path=tmp_path,
                cancel_event=cancel_event,
            )
            if cancel_event.is_set():
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                return None
            if returncode != 0:
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                raise RuntimeError(f"FFmpeg synthesis failed (exit {returncode}): {stderr_text}")

        await asyncio.to_thread(_replace_file, tmp_path, output_path)
        return output_path

    async def _synthesize_mmaudio_flac(
        self,
        prompt_id: str,
        meta: _MMAudioMeta,
        cancel_event: asyncio.Event,
    ) -> Path | None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise EngineUnavailableError(
                "FFmpeg binary is required for mock audio synthesis but was not found on PATH.",
                error_code="FFMPEG_MISSING",
                primary_action="Install FFmpeg",
            )

        await asyncio.to_thread(_ensure_dir, self._outputs_dir)
        output_path = self._outputs_dir / f"mmaudio_{prompt_id}.flac"
        tmp_path = self._outputs_dir / f".mmaudio_{prompt_id}.{uuid.uuid4().hex}.tmp.flac"

        seed_material = int.from_bytes(
            hashlib.sha256(f"{meta.seed}:{meta.prompt}".encode()).digest()[:4],
            "big",
        )
        chord_expr = _build_ambient_chord_expr(seed_material)
        dur = f"{meta.duration_sec:.3f}"
        noise_seed = seed_material % 100000

        args: list[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"aevalsrc={chord_expr}:s=44100:d={dur}",
            "-f",
            "lavfi",
            "-i",
            f"anoisesrc=color=pink:amplitude=0.05:sample_rate=44100:duration={dur}:seed={noise_seed}",
            "-filter_complex",
            (
                "[0:a]volume=0.25[pad];"
                "[1:a]lowpass=f=1200,volume=0.25,aformat=channel_layouts=stereo[amb];"
                "[pad][amb]amix=inputs=2:duration=shortest:normalize=0[aout]"
            ),
            "-map",
            "[aout]",
            "-c:a",
            "flac",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(tmp_path),
        ]

        returncode, stderr_text = await self._run_ffmpeg(prompt_id, args, cancel_event)
        if cancel_event.is_set():
            await asyncio.to_thread(_unlink_if_exists, tmp_path)
            return None
        if returncode != 0:
            await asyncio.to_thread(_unlink_if_exists, tmp_path)
            raise RuntimeError(f"FFmpeg audio synthesis failed (exit {returncode}): {stderr_text}")

        await asyncio.to_thread(_replace_file, tmp_path, output_path)
        return output_path

    async def _stream_mmaudio_events(
        self,
        prompt_id: str,
        graph: dict[str, Any],
        meta_dict: dict[str, Any],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[EngineEvent]:
        meta = _extract_mmaudio_meta(graph, meta_dict)
        total_steps = MMAUDIO_STEPS
        oom_step = min(2, total_steps)

        yield EngineEvent(
            kind="stage",
            stage="audio_synthesis",
            step=0,
            total_steps=total_steps,
        )

        for step in range(1, total_steps + 1):
            if cancel_event.is_set():
                yield EngineEvent(
                    kind="error",
                    stage="audio_synthesis",
                    step=step - 1,
                    total_steps=total_steps,
                    error_code="CANCELLED",
                    error_message="Audio synthesis interrupted by user.",
                )
                return

            if meta.simulate_oom and step == oom_step:
                yield EngineEvent(
                    kind="error",
                    stage="audio_synthesis",
                    step=step,
                    total_steps=total_steps,
                    error_code="CUDA_OOM",
                    error_message="CUDA out of memory during MMAudio synthesis.",
                )
                return

            if await _wait_step_or_cancel(cancel_event, self.step_delay_sec):
                yield EngineEvent(
                    kind="error",
                    stage="audio_synthesis",
                    step=step - 1,
                    total_steps=total_steps,
                    error_code="CANCELLED",
                    error_message="Audio synthesis interrupted by user.",
                )
                return

            yield EngineEvent(
                kind="progress",
                stage="audio_synthesis",
                step=step,
                total_steps=total_steps,
            )

        if cancel_event.is_set():
            yield EngineEvent(
                kind="error",
                stage="audio_synthesis",
                step=total_steps,
                total_steps=total_steps,
                error_code="CANCELLED",
                error_message="Audio synthesis interrupted by user.",
            )
            return

        try:
            audio_path = await self._synthesize_mmaudio_flac(prompt_id, meta, cancel_event)
        except EngineUnavailableError as exc:
            yield EngineEvent(
                kind="error",
                stage="audio_synthesis",
                step=total_steps,
                total_steps=total_steps,
                error_code=exc.error_code,
                error_message=exc.message,
            )
            return
        except RuntimeError as exc:
            yield EngineEvent(
                kind="error",
                stage="audio_synthesis",
                step=total_steps,
                total_steps=total_steps,
                error_code="AUDIO_SYNTHESIS_FAILED",
                error_message=str(exc),
            )
            return

        if audio_path is None or cancel_event.is_set():
            yield EngineEvent(
                kind="error",
                stage="audio_synthesis",
                step=total_steps,
                total_steps=total_steps,
                error_code="CANCELLED",
                error_message="Audio synthesis interrupted by user.",
            )
            return

        yield EngineEvent(
            kind="completed",
            stage="completed",
            step=total_steps,
            total_steps=total_steps,
            output_ref=OutputRef(
                filename=audio_path.name,
                kind="output",
                local_path=str(audio_path),
            ),
            peak_vram_mb=MMAUDIO_PEAK_VRAM_MB,
        )

    async def _synthesize_seedvr2_mp4(
        self,
        prompt_id: str,
        meta: _SeedVR2Meta,
        cancel_event: asyncio.Event,
    ) -> Path | None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise EngineUnavailableError(
                "FFmpeg binary is required for mock SeedVR2 upscaling but was not found on PATH.",
                error_code="FFMPEG_MISSING",
                primary_action="Install FFmpeg",
            )

        await asyncio.to_thread(_ensure_dir, self._outputs_dir)
        output_path = self._outputs_dir / f"seedvr2_{prompt_id}.mp4"
        tmp_path = self._outputs_dir / f".seedvr2_{prompt_id}.{uuid.uuid4().hex}.tmp.mp4"
        input_video_path = await self._resolve_media_file(meta.video_filename)

        encoded = False
        if input_video_path is not None:
            # Output video-only (-an) matching real SeedVR2 so worker audio remux is exercised.
            scale_args: list[str] = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(input_video_path),
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                f"scale={meta.width}:{meta.height}:flags=lanczos,fps={meta.fps},setsar=1",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(tmp_path),
            ]
            returncode, stderr_text = await self._run_ffmpeg(prompt_id, scale_args, cancel_event)
            if cancel_event.is_set():
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                return None
            if returncode == 0:
                encoded = True
            else:
                logger.warning(
                    "Falling back to synthetic SeedVR2 test video after input upscale failed",
                    extra={
                        "prompt_id": prompt_id,
                        "path": str(input_video_path),
                        "stderr": stderr_text,
                    },
                )
                await asyncio.to_thread(_unlink_if_exists, tmp_path)

        if not encoded:
            synth_args: list[str] = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size={meta.width}x{meta.height}:rate={meta.fps}",
                "-t",
                f"{DEFAULT_DURATION_SEC:.3f}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(tmp_path),
            ]
            returncode, stderr_text = await self._run_ffmpeg(prompt_id, synth_args, cancel_event)
            if cancel_event.is_set():
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                return None
            if returncode != 0:
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                raise RuntimeError(
                    f"FFmpeg SeedVR2 synthesis failed (exit {returncode}): {stderr_text}"
                )

        await asyncio.to_thread(_replace_file, tmp_path, output_path)
        return output_path

    async def _stream_seedvr2_events(
        self,
        prompt_id: str,
        graph: dict[str, Any],
        meta_dict: dict[str, Any],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[EngineEvent]:
        meta = _extract_seedvr2_meta(graph, meta_dict)
        total_steps = SEEDVR2_STEPS
        oom_step = min(2, total_steps)

        yield EngineEvent(
            kind="stage",
            stage="upscaling_seedvr2",
            step=0,
            total_steps=total_steps,
        )

        for step in range(1, total_steps + 1):
            if cancel_event.is_set():
                yield EngineEvent(
                    kind="error",
                    stage="upscaling_seedvr2",
                    step=step - 1,
                    total_steps=total_steps,
                    error_code="CANCELLED",
                    error_message="SeedVR2 upscaling interrupted by user.",
                )
                return

            if meta.simulate_oom and step == oom_step:
                yield EngineEvent(
                    kind="error",
                    stage="upscaling_seedvr2",
                    step=step,
                    total_steps=total_steps,
                    error_code="CUDA_OOM",
                    error_message="CUDA out of memory during SeedVR2 video upscaling.",
                )
                return

            if await _wait_step_or_cancel(cancel_event, self.step_delay_sec):
                yield EngineEvent(
                    kind="error",
                    stage="upscaling_seedvr2",
                    step=step - 1,
                    total_steps=total_steps,
                    error_code="CANCELLED",
                    error_message="SeedVR2 upscaling interrupted by user.",
                )
                return

            yield EngineEvent(
                kind="progress",
                stage="upscaling_seedvr2",
                step=step,
                total_steps=total_steps,
            )

        if cancel_event.is_set():
            yield EngineEvent(
                kind="error",
                stage="upscaling_seedvr2",
                step=total_steps,
                total_steps=total_steps,
                error_code="CANCELLED",
                error_message="SeedVR2 upscaling interrupted by user.",
            )
            return

        try:
            mp4_path = await self._synthesize_seedvr2_mp4(prompt_id, meta, cancel_event)
        except EngineUnavailableError as exc:
            yield EngineEvent(
                kind="error",
                stage="upscaling_seedvr2",
                step=total_steps,
                total_steps=total_steps,
                error_code=exc.error_code,
                error_message=exc.message,
            )
            return
        except RuntimeError as exc:
            yield EngineEvent(
                kind="error",
                stage="upscaling_seedvr2",
                step=total_steps,
                total_steps=total_steps,
                error_code="UPSCALE_FAILED",
                error_message=str(exc),
            )
            return

        if mp4_path is None or cancel_event.is_set():
            yield EngineEvent(
                kind="error",
                stage="upscaling_seedvr2",
                step=total_steps,
                total_steps=total_steps,
                error_code="CANCELLED",
                error_message="SeedVR2 upscaling interrupted by user.",
            )
            return

        yield EngineEvent(
            kind="completed",
            stage="completed",
            step=total_steps,
            total_steps=total_steps,
            output_ref=OutputRef(
                filename=mp4_path.name,
                kind="output",
                local_path=str(mp4_path),
            ),
            peak_vram_mb=SEEDVR2_PEAK_VRAM_MB,
        )

    async def _synthesize_rife_mp4(
        self,
        prompt_id: str,
        meta: _RifeMeta,
        cancel_event: asyncio.Event,
    ) -> Path | None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise EngineUnavailableError(
                "FFmpeg binary is required for mock RIFE interpolation but was not found on PATH.",
                error_code="FFMPEG_MISSING",
                primary_action="Install FFmpeg",
            )

        await asyncio.to_thread(_ensure_dir, self._outputs_dir)
        output_path = self._outputs_dir / f"rife_{prompt_id}.mp4"
        tmp_path = self._outputs_dir / f".rife_{prompt_id}.{uuid.uuid4().hex}.tmp.mp4"
        input_video_path = await self._resolve_media_file(meta.video_filename)
        fps_arg = (
            str(int(meta.frame_rate))
            if float(meta.frame_rate).is_integer()
            else f"{meta.frame_rate:.3f}"
        )

        encoded = False
        if input_video_path is not None:
            # Output video-only (-an) matching real ComfyUI RIFE so worker audio remux runs.
            interp_args: list[str] = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(input_video_path),
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                f"fps={fps_arg},setsar=1",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(tmp_path),
            ]
            returncode, stderr_text = await self._run_ffmpeg(prompt_id, interp_args, cancel_event)
            if cancel_event.is_set():
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                return None
            if returncode == 0:
                encoded = True
            else:
                logger.warning(
                    "Falling back to synthetic RIFE test video after input interpolation failed",
                    extra={
                        "prompt_id": prompt_id,
                        "path": str(input_video_path),
                        "stderr": stderr_text,
                    },
                )
                await asyncio.to_thread(_unlink_if_exists, tmp_path)

        if not encoded:
            fallback_w = meta.width if meta.width is not None else 1280
            fallback_h = meta.height if meta.height is not None else 720
            synth_args: list[str] = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size={fallback_w}x{fallback_h}:rate={fps_arg}",
                "-t",
                f"{DEFAULT_DURATION_SEC:.3f}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                str(tmp_path),
            ]
            returncode, stderr_text = await self._run_ffmpeg(prompt_id, synth_args, cancel_event)
            if cancel_event.is_set():
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                return None
            if returncode != 0:
                await asyncio.to_thread(_unlink_if_exists, tmp_path)
                raise RuntimeError(
                    f"FFmpeg RIFE synthesis failed (exit {returncode}): {stderr_text}"
                )

        await asyncio.to_thread(_replace_file, tmp_path, output_path)
        return output_path

    async def _stream_rife_events(
        self,
        prompt_id: str,
        graph: dict[str, Any],
        meta_dict: dict[str, Any],
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[EngineEvent]:
        meta = _extract_rife_meta(graph, meta_dict)
        total_steps = RIFE_STEPS
        oom_step = min(2, total_steps)

        yield EngineEvent(
            kind="stage",
            stage="interpolating_rife",
            step=0,
            total_steps=total_steps,
        )

        for step in range(1, total_steps + 1):
            if cancel_event.is_set():
                yield EngineEvent(
                    kind="error",
                    stage="interpolating_rife",
                    step=step - 1,
                    total_steps=total_steps,
                    error_code="CANCELLED",
                    error_message="RIFE frame interpolation interrupted by user.",
                )
                return

            if meta.simulate_oom and step == oom_step:
                yield EngineEvent(
                    kind="error",
                    stage="interpolating_rife",
                    step=step,
                    total_steps=total_steps,
                    error_code="CUDA_OOM",
                    error_message="CUDA out of memory during RIFE frame interpolation.",
                )
                return

            if await _wait_step_or_cancel(cancel_event, self.step_delay_sec):
                yield EngineEvent(
                    kind="error",
                    stage="interpolating_rife",
                    step=step - 1,
                    total_steps=total_steps,
                    error_code="CANCELLED",
                    error_message="RIFE frame interpolation interrupted by user.",
                )
                return

            yield EngineEvent(
                kind="progress",
                stage="interpolating_rife",
                step=step,
                total_steps=total_steps,
            )

        if cancel_event.is_set():
            yield EngineEvent(
                kind="error",
                stage="interpolating_rife",
                step=total_steps,
                total_steps=total_steps,
                error_code="CANCELLED",
                error_message="RIFE frame interpolation interrupted by user.",
            )
            return

        try:
            mp4_path = await self._synthesize_rife_mp4(prompt_id, meta, cancel_event)
        except EngineUnavailableError as exc:
            yield EngineEvent(
                kind="error",
                stage="interpolating_rife",
                step=total_steps,
                total_steps=total_steps,
                error_code=exc.error_code,
                error_message=exc.message,
            )
            return
        except RuntimeError as exc:
            yield EngineEvent(
                kind="error",
                stage="interpolating_rife",
                step=total_steps,
                total_steps=total_steps,
                error_code="INTERPOLATION_FAILED",
                error_message=str(exc),
            )
            return

        if mp4_path is None or cancel_event.is_set():
            yield EngineEvent(
                kind="error",
                stage="interpolating_rife",
                step=total_steps,
                total_steps=total_steps,
                error_code="CANCELLED",
                error_message="RIFE frame interpolation interrupted by user.",
            )
            return

        yield EngineEvent(
            kind="completed",
            stage="completed",
            step=total_steps,
            total_steps=total_steps,
            output_ref=OutputRef(
                filename=mp4_path.name,
                kind="output",
                local_path=str(mp4_path),
            ),
            peak_vram_mb=RIFE_PEAK_VRAM_MB,
        )

    async def stream_events(self, prompt_id: str) -> AsyncIterator[EngineEvent]:
        graph = self.submitted_graphs.get(prompt_id)
        if graph is None:
            raise ResourceNotFoundError(f"Unknown prompt_id: {prompt_id}")

        cancel_event = self._cancel_events.setdefault(prompt_id, asyncio.Event())
        raw_meta = graph.get("_meta")
        meta_dict: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}

        try:
            if meta_dict.get("job_kind") == "start_frame":
                async for event in self._stream_start_frame_events(
                    prompt_id,
                    meta_dict,
                    cancel_event,
                ):
                    yield event
                return

            if _is_mmaudio_graph(graph, meta_dict):
                async for event in self._stream_mmaudio_events(
                    prompt_id,
                    graph,
                    meta_dict,
                    cancel_event,
                ):
                    yield event
                return

            if _is_seedvr2_graph(graph, meta_dict):
                async for event in self._stream_seedvr2_events(
                    prompt_id,
                    graph,
                    meta_dict,
                    cancel_event,
                ):
                    yield event
                return

            if _is_rife_graph(graph, meta_dict):
                async for event in self._stream_rife_events(
                    prompt_id,
                    graph,
                    meta_dict,
                    cancel_event,
                ):
                    yield event
                return

            meta = _extract_render_meta(graph)
            sampling_stage = _resolve_sampling_stage(meta)
            total_steps = self.total_steps
            oom_step = min(2, total_steps)

            yield EngineEvent(
                kind="stage",
                stage="loading_model",
                step=0,
                total_steps=total_steps,
            )

            start_frame_path = await self._resolve_start_frame(meta.start_frame_ref)
            preview_canvas = await asyncio.to_thread(
                _prepare_overscan_source_canvas,
                start_frame_path=start_frame_path,
                width=PREVIEW_WIDTH,
                height=PREVIEW_HEIGHT,
                prompt=meta.prompt,
                seed=meta.seed,
                model_id=meta.engine_backend,
            )
            preview_end_canvas: Image.Image | None = None
            if meta.job_kind == JOB_KIND_FLF2V:
                end_frame_path = await self._resolve_media_file(meta.end_frame_ref)
                preview_end_canvas = await asyncio.to_thread(
                    _prepare_exact_frame,
                    image_path=end_frame_path,
                    width=PREVIEW_WIDTH,
                    height=PREVIEW_HEIGHT,
                    prompt=f"{meta.prompt} closing shot",
                    seed=meta.seed ^ 0x5F3759DF,
                    model_id=f"{meta.engine_backend}_end",
                )

            for step in range(1, total_steps + 1):
                if cancel_event.is_set():
                    yield EngineEvent(
                        kind="error",
                        stage=sampling_stage,
                        step=step - 1,
                        total_steps=total_steps,
                        error_code="CANCELLED",
                        error_message="Render interrupted by user.",
                    )
                    return

                if meta.simulate_oom and step == oom_step:
                    yield EngineEvent(
                        kind="error",
                        stage=sampling_stage,
                        step=step,
                        total_steps=total_steps,
                        error_code="CUDA_OOM",
                        error_message="CUDA out of memory while sampling latent batch.",
                    )
                    return

                if await _wait_step_or_cancel(cancel_event, self.step_delay_sec):
                    yield EngineEvent(
                        kind="error",
                        stage=sampling_stage,
                        step=step - 1,
                        total_steps=total_steps,
                        error_code="CANCELLED",
                        error_message="Render interrupted by user.",
                    )
                    return

                yield EngineEvent(
                    kind="progress",
                    stage=sampling_stage,
                    step=step,
                    total_steps=total_steps,
                )

                preview_b64 = await asyncio.to_thread(
                    _render_preview_jpeg_b64,
                    preset_id=meta.preset_id,
                    seed=meta.seed,
                    step=step,
                    total_steps=total_steps,
                    engine_backend=meta.engine_backend,
                    enable_audio=meta.enable_audio,
                    upscale_2x=meta.upscale_2x,
                    interpolate_fps=meta.interpolate_fps,
                    trajectory_frame_count=meta.trajectory_frame_count,
                    trajectory_points=meta.trajectory_points,
                    source_video_filename=meta.source_video_filename,
                    base_canvas=preview_canvas,
                    prompt=meta.prompt,
                    job_kind=meta.job_kind,
                    end_canvas=preview_end_canvas,
                )
                yield EngineEvent(
                    kind="preview",
                    stage=sampling_stage,
                    step=step,
                    total_steps=total_steps,
                    preview_jpeg_b64=preview_b64,
                )

            if cancel_event.is_set():
                yield EngineEvent(
                    kind="error",
                    stage="vae_decode",
                    step=total_steps,
                    total_steps=total_steps,
                    error_code="CANCELLED",
                    error_message="Render interrupted by user.",
                )
                return

            yield EngineEvent(
                kind="stage",
                stage="vae_decode",
                step=total_steps,
                total_steps=total_steps,
            )
            yield EngineEvent(
                kind="stage",
                stage="encoding",
                step=total_steps,
                total_steps=total_steps,
            )

            try:
                mp4_path = await self._synthesize_mp4(prompt_id, meta, cancel_event)
            except EngineUnavailableError as exc:
                yield EngineEvent(
                    kind="error",
                    stage="encoding",
                    step=total_steps,
                    total_steps=total_steps,
                    error_code=exc.error_code,
                    error_message=exc.message,
                )
                return
            except RuntimeError as exc:
                yield EngineEvent(
                    kind="error",
                    stage="encoding",
                    step=total_steps,
                    total_steps=total_steps,
                    error_code="ENCODE_FAILED",
                    error_message=str(exc),
                )
                return

            if mp4_path is None or cancel_event.is_set():
                yield EngineEvent(
                    kind="error",
                    stage="encoding",
                    step=total_steps,
                    total_steps=total_steps,
                    error_code="CANCELLED",
                    error_message="Render interrupted by user.",
                )
                return

            yield EngineEvent(
                kind="completed",
                stage="completed",
                step=total_steps,
                total_steps=total_steps,
                output_ref=OutputRef(
                    filename=mp4_path.name,
                    local_path=str(mp4_path),
                ),
                peak_vram_mb=MOCK_PEAK_VRAM_MB,
            )
        finally:
            self._cancel_events.pop(prompt_id, None)

    async def interrupt(self) -> None:
        self.interrupt_calls += 1
        for event in self._cancel_events.values():
            event.set()
        for proc in list(self._active_processes.values()):
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()

    async def free_memory(self, unload_models: bool = True) -> None:
        self.free_memory_calls += 1
        self._last_unload_models = unload_models

    async def fetch_output(self, ref: OutputRef, dest: Path) -> Path:
        source = (
            Path(ref.local_path) if ref.local_path is not None else self._outputs_dir / ref.filename
        )
        if not await asyncio.to_thread(source.is_file):
            raise FileNotFoundError(f"Engine output file not found: {source}")
        return await asyncio.to_thread(_copy_file_atomic, source, Path(dest))


def _render_motion_frame_bytes(
    source_canvas: Image.Image,
    out_width: int,
    out_height: int,
    preset_id: str,
    u: float,
    seed: int,
) -> bytes:
    frame = _sample_camera_frame(
        source_canvas,
        out_width=out_width,
        out_height=out_height,
        preset_id=preset_id,
        u=u,
        seed=seed,
    )
    return frame.tobytes()


def _render_flf2v_frame_bytes(
    start_img: Image.Image,
    end_img: Image.Image,
    u: float,
) -> bytes:
    alpha = _ease_cubic_in_out(u)
    if alpha <= 0.0:
        return start_img.tobytes()
    if alpha >= 1.0:
        return end_img.tobytes()
    return Image.blend(start_img, end_img, alpha).tobytes()


def _render_s2v_frame_bytes(
    portrait_canvas: Image.Image,
    out_width: int,
    out_height: int,
    u: float,
    seed: int,
) -> bytes:
    frame = _sample_camera_frame(
        portrait_canvas,
        out_width=out_width,
        out_height=out_height,
        preset_id="handheld_doc",
        u=u * 0.35,
        seed=seed,
    )
    cadence = 0.5 + 0.5 * math.sin(math.tau * u * 4.5 + (seed % 7))
    mouth_box = (
        round(out_width * 0.38),
        round(out_height * 0.58),
        round(out_width * 0.62),
        round(out_height * 0.72),
    )
    if mouth_box[2] > mouth_box[0] + 4 and mouth_box[3] > mouth_box[1] + 4:
        region = frame.crop(mouth_box)
        modulated = ImageEnhance.Brightness(region).enhance(0.92 + 0.14 * cadence)
        frame.paste(modulated, (mouth_box[0], mouth_box[1]))
    return frame.tobytes()
