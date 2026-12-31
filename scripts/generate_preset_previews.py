"""Generate lightweight looping H.264 preview clips for all camera presets.

Reads registry/presets.json and renders a deterministic 320x180, 2-second, 16 fps
H.264 yuv420p (+faststart) optical cinematography study for each preset using Pillow
and FFmpeg on CPU without GPU acceleration.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter

OUTPUT_WIDTH = 320
OUTPUT_HEIGHT = 180
SUPERSAMPLE = 2
RENDER_WIDTH = OUTPUT_WIDTH * SUPERSAMPLE
RENDER_HEIGHT = OUTPUT_HEIGHT * SUPERSAMPLE
FPS = 16
DURATION_SEC = 2.0
TOTAL_FRAMES = int(FPS * DURATION_SEC)
TARGET_MAX_CLIP_BYTES = 135 * 1024

BG_OBSIDIAN = (8, 10, 14)
BG_ZENITH = (11, 15, 23)
BG_HORIZON = (28, 24, 24)
BG_INSET = (8, 10, 14, 178)
BORDER_GLASS = (255, 255, 255, 32)
RING_FLOOR = (56, 62, 76)
RING_FLOOR_WARM = (118, 86, 64)
RAY_FLOOR = (34, 39, 50)
ACCENT_PRIMARY = (224, 90, 43)
ACCENT_BRIGHT = (248, 134, 86)
ACCENT_DIM = (96, 40, 24)
ACCENT_CONE = (224, 90, 43, 56)
SUBJECT_HI = (244, 238, 232)
VIEWFINDER_TICK = (226, 232, 242, 102)

NEAR_CLIP_Z = 0.14
SIDE_ELEVATION_TYPES = frozenset({"crane_jib", "fpv_dive", "vertical_ascent"})
PERIODIC_TYPES = frozenset({"static_lock", "handheld_micro", "body_mount_lock"})

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]
RGB = tuple[int, int, int]
RGBA = tuple[int, int, int, int]

LIGHT_KEY_DIR: Vec3 = (0.59, 0.56, 0.58)
LIGHT_RIM_DIR: Vec3 = (-0.72, 0.42, -0.55)
LIGHT_KEY_COL: tuple[float, float, float] = (244.0, 176.0, 114.0)
LIGHT_RIM_COL: tuple[float, float, float] = (108.0, 170.0, 232.0)

# Smooth classical studio bust revolution profile: (y, rx, rz, tag)
_BUST_RINGS: tuple[tuple[float, float, float, str], ...] = (
    (-0.95, 0.50, 0.50, "plinth"),
    (-0.83, 0.48, 0.48, "plinth"),
    (-0.80, 0.46, 0.46, "plinth_rim"),
    (-0.77, 0.44, 0.44, "plinth_top"),
    (-0.75, 0.30, 0.19, "torso"),
    (-0.58, 0.34, 0.20, "torso"),
    (-0.38, 0.39, 0.21, "torso"),
    (-0.22, 0.41, 0.21, "torso"),
    (-0.12, 0.34, 0.19, "torso"),
    (-0.04, 0.22, 0.15, "torso"),
    (0.03, 0.115, 0.115, "neck"),
    (0.14, 0.105, 0.108, "neck"),
    (0.19, 0.132, 0.148, "head"),
    (0.28, 0.162, 0.186, "head"),
    (0.36, 0.170, 0.196, "head"),
    (0.41, 0.169, 0.196, "head_visor"),
    (0.48, 0.154, 0.176, "head"),
    (0.55, 0.118, 0.134, "head"),
    (0.60, 0.062, 0.070, "head"),
)
_BUST_SLICES = 24


@dataclass(frozen=True, slots=True)
class CameraPose:
    """Instantaneous 3D camera extrinsics and vertical field of view."""

    position: Vec3
    look_at: Vec3
    roll_deg: float
    fov_deg: float


@dataclass(frozen=True, slots=True)
class CameraBasis:
    """Orthonormal camera frame for perspective projection."""

    position: Vec3
    right: Vec3
    up: Vec3
    forward: Vec3
    focal_y: float


@dataclass(frozen=True, slots=True)
class _ProjectedFace:
    depth: float
    points: tuple[Vec2, ...]
    fill: RGB | RGBA
    outline: RGB | RGBA | None


@dataclass(frozen=True, slots=True)
class _BokehLight:
    pos: Vec3
    radius_world: float
    color: RGB
    alpha: int


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(v: Vec3, s: float) -> Vec3:
    return (v[0] * s, v[1] * s, v[2] * s)


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(v: Vec3) -> Vec3:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length < 1e-8:
        return (0.0, 0.0, -1.0)
    inv = 1.0 / length
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_vec3(a: Vec3, b: Vec3, t: float) -> Vec3:
    return (_lerp(a[0], b[0], t), _lerp(a[1], b[1], t), _lerp(a[2], b[2], t))


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _blend_rgb(c0: RGB, c1: RGB, t: float) -> RGB:
    u = _clamp(t, 0.0, 1.0)
    return (
        round(_lerp(c0[0], c1[0], u)),
        round(_lerp(c0[1], c1[1], u)),
        round(_lerp(c0[2], c1[2], u)),
    )


def _apply_easing(name: str, u: float) -> float:
    t = _clamp(u, 0.0, 1.0)
    if name == "cubic_in_out":
        if t < 0.5:
            return 4.0 * t * t * t
        return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0
    if name == "cubic_out":
        return 1.0 - (1.0 - t) ** 3
    if name == "cubic_in":
        return t * t * t
    if name == "quadratic_in":
        return t * t
    if name == "quadratic_out":
        return 1.0 - (1.0 - t) ** 2
    if name == "quartic_in":
        return t * t * t * t
    if name == "quintic_in_out":
        if t < 0.5:
            return 16.0 * (t**5)
        return 1.0 - ((-2.0 * t + 2.0) ** 5) / 2.0
    return t


def _parse_vec3(raw: Any, fallback: Vec3) -> Vec3:
    if isinstance(raw, list) and len(raw) == 3:
        return (float(raw[0]), float(raw[1]), float(raw[2]))
    return fallback


def _interpolate_keyframes(keyframes: list[dict[str, Any]], u: float) -> CameraPose:
    if not keyframes:
        return CameraPose((0.0, 0.0, 3.0), (0.0, 0.0, 0.0), 0.0, 37.8)

    t = _clamp(u, 0.0, 1.0)
    ordered = sorted(keyframes, key=lambda item: float(item.get("t", 0.0)))
    if t <= float(ordered[0].get("t", 0.0)):
        kf = ordered[0]
        return CameraPose(
            position=_parse_vec3(kf.get("position"), (0.0, 0.0, 3.0)),
            look_at=_parse_vec3(kf.get("look_at"), (0.0, 0.0, 0.0)),
            roll_deg=float(kf.get("roll_deg", 0.0)),
            fov_deg=float(kf.get("fov_deg", 37.8)),
        )

    for idx in range(len(ordered) - 1):
        kf0 = ordered[idx]
        kf1 = ordered[idx + 1]
        t0 = float(kf0.get("t", 0.0))
        t1 = float(kf1.get("t", 1.0))
        if t <= t1 or idx == len(ordered) - 2:
            span = max(1e-6, t1 - t0)
            local = _clamp((t - t0) / span, 0.0, 1.0)
            return CameraPose(
                position=_lerp_vec3(
                    _parse_vec3(kf0.get("position"), (0.0, 0.0, 3.0)),
                    _parse_vec3(kf1.get("position"), (0.0, 0.0, 3.0)),
                    local,
                ),
                look_at=_lerp_vec3(
                    _parse_vec3(kf0.get("look_at"), (0.0, 0.0, 0.0)),
                    _parse_vec3(kf1.get("look_at"), (0.0, 0.0, 0.0)),
                    local,
                ),
                roll_deg=_lerp(
                    float(kf0.get("roll_deg", 0.0)),
                    float(kf1.get("roll_deg", 0.0)),
                    local,
                ),
                fov_deg=_lerp(
                    float(kf0.get("fov_deg", 37.8)),
                    float(kf1.get("fov_deg", 37.8)),
                    local,
                ),
            )

    last = ordered[-1]
    return CameraPose(
        position=_parse_vec3(last.get("position"), (0.0, 0.0, 3.0)),
        look_at=_parse_vec3(last.get("look_at"), (0.0, 0.0, 0.0)),
        roll_deg=float(last.get("roll_deg", 0.0)),
        fov_deg=float(last.get("fov_deg", 37.8)),
    )


def _is_periodic_preset(preset: dict[str, Any]) -> bool:
    tpl = preset.get("trajectory_template", {})
    tpl_type = str(tpl.get("type", ""))
    if tpl_type in PERIODIC_TYPES:
        return True
    return tpl_type == "orbit_arc" and abs(float(tpl.get("orbit_angle_deg", 0.0))) >= 359.0


def _frame_to_progress(frame_idx: int, total_frames: int, *, periodic: bool) -> tuple[float, float]:
    """Map frame index to normalized trajectory progress u and fade-to-loop opacity."""
    if periodic:
        return (frame_idx / total_frames, 1.0)

    # Directional moves hold briefly at start and end, then dip smoothly on the final frames
    # so loop wrap never reads as backward motion.
    lead_frames = 2
    move_frames = total_frames - 6
    hold_end = lead_frames + move_frames + 2

    if frame_idx < lead_frames:
        return (0.0, 1.0)
    if frame_idx <= lead_frames + move_frames:
        u = (frame_idx - lead_frames) / max(1, move_frames)
        return (_clamp(u, 0.0, 1.0), 1.0)
    if frame_idx < hold_end:
        return (1.0, 1.0)

    fade_steps = max(1, total_frames - hold_end)
    fade_idx = frame_idx - hold_end + 1
    opacity = _clamp(1.0 - (fade_idx / (fade_steps + 0.5)), 0.16, 1.0)
    return (1.0, opacity)


def _evaluate_pose(preset: dict[str, Any], raw_u: float) -> CameraPose:
    tpl = preset.get("trajectory_template", {})
    tpl_type = str(tpl.get("type", "linear_z"))
    easing = str(tpl.get("easing", "linear"))
    keyframes = list(tpl.get("keyframes", []))
    eased = _apply_easing(easing, raw_u)

    if tpl_type in {"orbit_arc", "rising_arc", "frozen_orbit"}:
        radius = float(tpl.get("orbit_radius", 2.8))
        angle_deg = float(tpl.get("orbit_angle_deg", 180.0))
        theta = -math.radians(angle_deg) * eased
        first_kf = keyframes[0] if keyframes else {}
        base_pos = _parse_vec3(first_kf.get("position"), (0.0, 0.0, radius))
        look_at = _parse_vec3(first_kf.get("look_at"), (0.0, 0.0, 0.0))
        fov_deg = float(first_kf.get("fov_deg", 37.8))
        if tpl_type == "rising_arc":
            y_start = float(tpl.get("start_height_y", base_pos[1]))
            y_val = y_start + float(tpl.get("delta_y", 1.0)) * eased
        else:
            y_val = base_pos[1]
        pos = (radius * math.sin(theta), y_val, radius * math.cos(theta))
        return CameraPose(position=pos, look_at=look_at, roll_deg=0.0, fov_deg=fov_deg)

    if tpl_type == "dolly_zoom":
        kf0 = keyframes[0] if keyframes else {}
        kf1 = keyframes[-1] if keyframes else {}
        pos0 = _parse_vec3(kf0.get("position"), (0.0, 0.0, 2.0))
        pos1 = _parse_vec3(kf1.get("position"), (0.0, 0.0, 3.8))
        z_val = _lerp(pos0[2], pos1[2], eased)
        fov_start = float(tpl.get("fov_start_deg", 53.1))
        fov_end = float(tpl.get("fov_end_deg", 21.0))
        # Optical Vertigo equation keeps the z=0 subject scale nearly constant as Z retreats.
        half_height_ref = pos0[2] * math.tan(math.radians(fov_start) * 0.5)
        optical_fov = math.degrees(2.0 * math.atan(half_height_ref / max(0.5, z_val)))
        fov_val = _clamp(_lerp(optical_fov, _lerp(fov_start, fov_end, eased), 0.35), 14.0, 65.0)
        return CameraPose(
            position=(0.0, 0.0, z_val),
            look_at=(0.0, 0.0, 0.0),
            roll_deg=0.0,
            fov_deg=fov_val,
        )

    if tpl_type == "optical_zoom":
        pose = _interpolate_keyframes(keyframes, eased)
        fov_start = float(tpl.get("fov_start_deg", 46.0))
        fov_end = float(tpl.get("fov_end_deg", 16.1))
        return CameraPose(
            position=pose.position,
            look_at=pose.look_at,
            roll_deg=0.0,
            fov_deg=_lerp(fov_start, fov_end, eased),
        )

    if tpl_type == "whip_pan":
        yaw_total = float(tpl.get("yaw_deg", 110.0))
        yaw_rad = math.radians(_lerp(-yaw_total * 0.45, yaw_total * 0.55, eased))
        pos = (0.0, 0.0, 3.0)
        look_dist = 3.0
        look_at = (
            pos[0] + look_dist * math.sin(yaw_rad),
            0.0,
            pos[2] - look_dist * math.cos(yaw_rad),
        )
        return CameraPose(position=pos, look_at=look_at, roll_deg=0.0, fov_deg=37.8)

    if tpl_type == "handheld_micro":
        phase = 2.0 * math.pi * raw_u
        dx = 0.14 * math.sin(phase) + 0.07 * math.cos(2.0 * phase + 0.7)
        dy = 0.10 * math.cos(phase + 0.4) + 0.04 * math.sin(3.0 * phase)
        dz = 0.08 * math.sin(phase - 0.5)
        look_dx = 0.08 * math.sin(phase + 0.9)
        look_dy = 0.06 * math.cos(2.0 * phase + 0.2)
        roll_deg = 2.6 * math.sin(phase + 0.3) + 1.1 * math.cos(2.0 * phase)
        return CameraPose(
            position=(dx, dy, 3.0 + dz),
            look_at=(look_dx, look_dy, 0.0),
            roll_deg=roll_deg,
            fov_deg=37.8,
        )

    if tpl_type == "body_mount_lock":
        phase = 2.0 * math.pi * raw_u
        lock_dist = float(tpl.get("subject_lock_distance", 1.1))
        roll_deg = -2.6 * math.sin(2.0 * phase)
        bob_y = 0.04 * math.sin(2.0 * phase + 0.4)
        return CameraPose(
            position=(0.03 * math.sin(2.0 * phase), bob_y, lock_dist),
            look_at=(0.0, 0.05 + bob_y * 0.5, 0.0),
            roll_deg=roll_deg,
            fov_deg=53.1,
        )

    if tpl_type == "steadicam_follow":
        pose = _interpolate_keyframes(keyframes, eased)
        stride_phase = 2.0 * math.pi * raw_u * 2.0
        bob_y = 0.035 * math.sin(stride_phase)
        sway_x = 0.025 * math.cos(stride_phase)
        return CameraPose(
            position=(pose.position[0] + sway_x, pose.position[1] + bob_y, pose.position[2]),
            look_at=(pose.look_at[0], pose.look_at[1] + bob_y * 0.4, pose.look_at[2]),
            roll_deg=0.9 * math.sin(stride_phase),
            fov_deg=pose.fov_deg,
        )

    if tpl_type == "fpv_dive":
        pose = _interpolate_keyframes(keyframes, eased)
        bank_peak = float(tpl.get("bank_roll_deg", 18.0))
        roll_deg = bank_peak * math.sin(math.pi * _clamp(eased * 1.15, 0.0, 1.0)) + 5.0 * eased
        return CameraPose(
            position=pose.position,
            look_at=pose.look_at,
            roll_deg=roll_deg,
            fov_deg=pose.fov_deg,
        )

    if tpl_type == "z_axis_roll":
        pose = _interpolate_keyframes(keyframes, eased)
        roll_start = float(tpl.get("roll_start_deg", 0.0))
        roll_end = float(tpl.get("roll_end_deg", 24.0))
        return CameraPose(
            position=pose.position,
            look_at=pose.look_at,
            roll_deg=_lerp(roll_start, roll_end, eased),
            fov_deg=pose.fov_deg,
        )

    if tpl_type == "rack_focus_push":
        pose = _interpolate_keyframes(keyframes, eased)
        return CameraPose(
            position=pose.position,
            look_at=pose.look_at,
            roll_deg=0.0,
            fov_deg=24.0,
        )

    return _interpolate_keyframes(keyframes, eased)


def _build_camera_basis(pose: CameraPose, width: int, height: int) -> CameraBasis:
    forward = _v_norm(_v_sub(pose.look_at, pose.position))
    world_up: Vec3 = (0.0, 1.0, 0.0)
    if abs(_v_dot(forward, world_up)) > 0.985:
        world_up = (0.0, 0.0, -1.0)

    right0 = _v_norm(_v_cross(forward, world_up))
    up0 = _v_norm(_v_cross(right0, forward))

    roll_rad = math.radians(pose.roll_deg)
    cos_r = math.cos(roll_rad)
    sin_r = math.sin(roll_rad)
    right = _v_add(_v_scale(right0, cos_r), _v_scale(up0, sin_r))
    up = _v_add(_v_scale(right0, -sin_r), _v_scale(up0, cos_r))

    fov_rad = math.radians(_clamp(pose.fov_deg, 10.0, 100.0))
    focal_y = (height * 0.5) / math.tan(fov_rad * 0.5)
    return CameraBasis(
        position=pose.position,
        right=right,
        up=up,
        forward=forward,
        focal_y=focal_y,
    )


def _world_to_cam(point: Vec3, basis: CameraBasis) -> Vec3:
    rel = _v_sub(point, basis.position)
    return (
        _v_dot(rel, basis.right),
        _v_dot(rel, basis.up),
        _v_dot(rel, basis.forward),
    )


def _cam_to_screen(cam_pt: Vec3, basis: CameraBasis, width: int, height: int) -> Vec2:
    inv_z = basis.focal_y / cam_pt[2]
    return (
        width * 0.5 + cam_pt[0] * inv_z,
        height * 0.5 - cam_pt[1] * inv_z,
    )


def _project_point(
    point: Vec3,
    basis: CameraBasis,
    width: int,
    height: int,
) -> tuple[Vec2, float] | None:
    cam_pt = _world_to_cam(point, basis)
    if cam_pt[2] <= NEAR_CLIP_Z:
        return None
    return (_cam_to_screen(cam_pt, basis, width, height), cam_pt[2])


def _project_segment(
    p0: Vec3,
    p1: Vec3,
    basis: CameraBasis,
    width: int,
    height: int,
) -> tuple[Vec2, Vec2, float] | None:
    c0 = _world_to_cam(p0, basis)
    c1 = _world_to_cam(p1, basis)
    if c0[2] <= NEAR_CLIP_Z and c1[2] <= NEAR_CLIP_Z:
        return None

    if c0[2] <= NEAR_CLIP_Z:
        t = (NEAR_CLIP_Z - c0[2]) / max(1e-6, c1[2] - c0[2])
        c0 = _lerp_vec3(c0, c1, t)
    elif c1[2] <= NEAR_CLIP_Z:
        t = (NEAR_CLIP_Z - c1[2]) / max(1e-6, c0[2] - c1[2])
        c1 = _lerp_vec3(c1, c0, t)

    s0 = _cam_to_screen(c0, basis, width, height)
    s1 = _cam_to_screen(c1, basis, width, height)
    avg_z = 0.5 * (c0[2] + c1[2])
    return (s0, s1, avg_z)


def _build_studio_backdrop(width: int, height: int) -> Image.Image:
    """Create a deep obsidian #080A0E cinema studio cyclorama backdrop."""
    sw, sh = 48, 27
    small = Image.new("RGB", (sw, sh), BG_OBSIDIAN)
    px = small.load()
    assert px is not None
    cx = (sw - 1) * 0.5
    cy = (sh - 1) * 0.54
    for y in range(sh):
        vy = y / max(1, sh - 1)
        if vy < 0.54:
            base = _blend_rgb(BG_ZENITH, BG_HORIZON, (vy / 0.54) ** 1.4)
        else:
            base = _blend_rgb(BG_HORIZON, BG_OBSIDIAN, ((vy - 0.54) / 0.46) ** 0.9)
        for x in range(sw):
            dx = (x - cx) / max(1.0, cx)
            dy = (y - cy) / max(1.0, cy)
            radial = min(1.0, math.hypot(dx * 0.95, dy * 1.15))
            # Subtle warm studio key-haze bloom near stage center fading to #080A0E corners.
            warm = _blend_rgb((36, 26, 24), base, _clamp(radial * 1.1, 0.0, 1.0))
            px[x, y] = _blend_rgb(warm, BG_OBSIDIAN, (radial**2.0) * 0.72)
    return small.resize((width, height), Image.Resampling.BILINEAR)


def _build_stage_bokeh_lights(
    *,
    corridor_mode: bool,
    overhead_mode: bool,
    z_scroll: float,
) -> list[_BokehLight]:
    lights: list[_BokehLight] = []
    palette: tuple[RGB, ...] = (
        (246, 166, 92),
        (228, 108, 56),
        (106, 166, 226),
        (248, 206, 148),
        (224, 90, 43),
    )
    if corridor_mode:
        for idx in range(-6, 5):
            rz = idx * 1.35 + z_scroll
            col_l = palette[idx % len(palette)]
            col_r = palette[(idx + 2) % len(palette)]
            lights.append(_BokehLight((-1.95, 0.72, rz), 0.14, col_l, 150))
            lights.append(_BokehLight((1.95, 0.72, rz), 0.14, col_r, 150))
            lights.append(_BokehLight((-1.55, -0.58, rz + 0.5), 0.09, col_r, 110))
            lights.append(_BokehLight((1.55, -0.58, rz + 0.5), 0.09, col_l, 110))
        return lights

    if overhead_mode:
        for ring_idx, radius in enumerate((1.55, 2.65, 3.95)):
            count = 8 + ring_idx * 4
            for i in range(count):
                ang = (2.0 * math.pi * i / count) + ring_idx * 0.35
                col = palette[(i + ring_idx) % len(palette)]
                lights.append(
                    _BokehLight(
                        (radius * math.cos(ang), -0.92, radius * math.sin(ang)),
                        0.12 + 0.03 * ring_idx,
                        col,
                        128,
                    )
                )
        return lights

    # 360-degree studio perimeter bokeh constellation at varied distances and elevations.
    ring_count = 28
    for idx in range(ring_count):
        ang = 2.0 * math.pi * idx / ring_count + 0.14
        radius = 4.4 + (idx % 3) * 0.95
        elev = -0.35 + ((idx * 7) % 11) * 0.22
        size = 0.13 + (idx % 4) * 0.045
        col = palette[idx % len(palette)]
        alpha = 112 + (idx % 3) * 28
        lights.append(
            _BokehLight(
                (radius * math.cos(ang), elev, radius * math.sin(ang)),
                size,
                col,
                alpha,
            )
        )
    return lights


def _render_atmosphere_and_bokeh_layer(
    frame: Image.Image,
    basis: CameraBasis,
    *,
    subject_center: Vec3,
    corridor_mode: bool,
    overhead_mode: bool,
    z_scroll: float,
    blur_scale: float = 1.0,
    ambient_pulse: float = 0.0,
) -> Image.Image:
    gw, gh = OUTPUT_WIDTH, OUTPUT_HEIGHT
    half_basis = CameraBasis(
        position=basis.position,
        right=basis.right,
        up=basis.up,
        forward=basis.forward,
        focal_y=basis.focal_y * 0.5,
    )
    glow = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(glow)

    # Projected 3D warm studio floor spotlight pool beneath the sculpted subject.
    cx, _, cz = subject_center
    floor_y = -0.95
    pool_specs = (
        (1.85, (218, 128, 72, round(38 + 8 * ambient_pulse))),
        (1.22, (238, 152, 88, round(58 + 10 * ambient_pulse))),
        (0.68, (250, 188, 126, round(72 + 10 * ambient_pulse))),
    )
    for radius, col in pool_specs:
        poly: list[Vec2] = []
        for idx in range(24):
            ang = 2.0 * math.pi * idx / 24.0
            pt = (cx + radius * math.cos(ang), floor_y, cz + radius * math.sin(ang))
            proj = _project_point(pt, half_basis, gw, gh)
            if proj is not None:
                poly.append(proj[0])
        if len(poly) >= 6:
            draw.polygon(poly, fill=col)

    # Soft feathered studio key-light atmospheric haze behind the sculpted subject.
    halo_layer = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    halo_draw = ImageDraw.Draw(halo_layer)
    halo_proj = _project_point((cx + 0.12, 0.18, cz - 0.55), half_basis, gw, gh)
    if halo_proj is not None:
        (hx, hy), hdepth = halo_proj
        base_r = _clamp((0.95 * half_basis.focal_y) / max(0.8, hdepth), 18.0, 92.0)
        for mult, alpha in ((1.45, 22), (1.0, 34), (0.58, 38)):
            rr = base_r * mult
            halo_draw.ellipse((hx - rr, hy - rr, hx + rr, hy + rr), fill=(232, 144, 82, alpha))
    feathered_halo = halo_layer.filter(
        ImageFilter.GaussianBlur(radius=max(10.0, 18.0 * blur_scale))
    )

    # Subtle glowing horizon cyclorama cove seam in 3D space.
    if not overhead_mode:
        cove_r = 5.6
        for idx in range(28):
            a0 = 2.0 * math.pi * idx / 28.0
            a1 = 2.0 * math.pi * (idx + 1) / 28.0
            seg = _project_segment(
                (cove_r * math.cos(a0), -0.08, cove_r * math.sin(a0)),
                (cove_r * math.cos(a1), -0.08, cove_r * math.sin(a1)),
                half_basis,
                gw,
                gh,
            )
            if seg is not None:
                s0, s1, avg_z = seg
                alpha = round(_clamp(62.0 - avg_z * 4.5, 16.0, 56.0))
                draw.line((s0[0], s0[1], s1[0], s1[1]), fill=(208, 146, 102, alpha), width=2)

    # Soft far bokeh discs projected in 3D.
    lights = _build_stage_bokeh_lights(
        corridor_mode=corridor_mode,
        overhead_mode=overhead_mode,
        z_scroll=z_scroll,
    )
    crisp_bokeh = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    crisp_draw = ImageDraw.Draw(crisp_bokeh)
    for light in lights:
        proj = _project_point(light.pos, half_basis, gw, gh)
        if proj is None:
            continue
        (sx, sy), depth = proj
        if sx < -40 or sx > gw + 40 or sy < -40 or sy > gh + 40:
            continue
        screen_r = _clamp((light.radius_world * half_basis.focal_y) / max(0.7, depth), 2.2, 22.0)
        outer_r = screen_r * 1.45
        dist_fade = _clamp(1.15 - depth / 11.0, 0.35, 1.0)
        halo_alpha = round(light.alpha * 0.55 * dist_fade)
        core_alpha = round(light.alpha * 0.85 * dist_fade)
        draw.ellipse(
            (sx - outer_r, sy - outer_r, sx + outer_r, sy + outer_r),
            fill=(*light.color, halo_alpha),
        )
        crisp_draw.ellipse(
            (sx - screen_r, sy - screen_r, sx + screen_r, sy + screen_r),
            fill=(*light.color, core_alpha),
            outline=(
                min(255, light.color[0] + 38),
                min(255, light.color[1] + 38),
                min(255, light.color[2] + 38),
                min(220, core_alpha + 24),
            ),
            width=1,
        )

    blurred_halo = glow.filter(ImageFilter.GaussianBlur(radius=max(2.0, 6.2 * blur_scale)))
    blurred_orbs = crisp_bokeh.filter(ImageFilter.GaussianBlur(radius=max(0.8, 2.2 * blur_scale)))
    combined = Image.alpha_composite(feathered_halo, blurred_halo)
    combined = Image.alpha_composite(combined, blurred_orbs).resize(
        (RENDER_WIDTH, RENDER_HEIGHT),
        Image.Resampling.BILINEAR,
    )
    return Image.alpha_composite(frame.convert("RGBA"), combined).convert("RGB")


def _draw_segment_3d(
    draw: ImageDraw.ImageDraw,
    p0: Vec3,
    p1: Vec3,
    basis: CameraBasis,
    color: RGB,
    *,
    width_px: int = 2,
    fade_depth: bool = True,
) -> None:
    proj = _project_segment(p0, p1, basis, RENDER_WIDTH, RENDER_HEIGHT)
    if proj is None:
        return
    s0, s1, avg_z = proj
    if fade_depth:
        fade = _clamp((avg_z - 1.6) / 8.8, 0.0, 0.78)
        draw_color = _blend_rgb(color, BG_OBSIDIAN, fade)
    else:
        draw_color = color
    draw.line((s0[0], s0[1], s1[0], s1[1]), fill=draw_color, width=width_px)


def _draw_stage_architecture_floor(
    draw: ImageDraw.ImageDraw,
    basis: CameraBasis,
    *,
    subject_center: Vec3,
    z_scroll: float = 0.0,
    corridor_mode: bool = False,
    overhead_mode: bool = False,
) -> None:
    floor_y = -0.95
    cx, _, cz = subject_center

    if corridor_mode:
        # Clean perspective corridor floor guide rails and cross sleepers.
        for rail_x in (-1.6, -0.78, 0.78, 1.6):
            col = RING_FLOOR if abs(rail_x) > 1.0 else RAY_FLOOR
            _draw_segment_3d(
                draw, (rail_x, floor_y, -8.0), (rail_x, floor_y, 5.0), basis, col, width_px=2
            )
        for idx in range(-6, 5):
            rz = float(idx) * 1.35 + z_scroll
            _draw_segment_3d(
                draw, (-1.6, floor_y, rz), (1.6, floor_y, rz), basis, RAY_FLOOR, width_px=2
            )
        return

    # Minimal architectural concentric soundstage rings.
    radii = (0.78, 1.48, 2.45, 3.65) if overhead_mode else (1.18, 2.35, 3.85)
    segments = 40
    for ring_idx, radius in enumerate(radii):
        ring_col = RING_FLOOR_WARM if ring_idx == 0 else RING_FLOOR
        for idx in range(segments):
            a0 = 2.0 * math.pi * idx / segments
            a1 = 2.0 * math.pi * (idx + 1) / segments
            p0 = (cx + radius * math.cos(a0), floor_y, cz + radius * math.sin(a0))
            p1 = (cx + radius * math.cos(a1), floor_y, cz + radius * math.sin(a1))
            _draw_segment_3d(draw, p0, p1, basis, ring_col, width_px=2)

    # Sparse radial studio track lines for crisp perspective and roll legibility.
    ray_count = 8
    inner_r = 0.78 if overhead_mode else 1.18
    outer_r = 4.6 if overhead_mode else 5.2
    for idx in range(ray_count):
        ang = 2.0 * math.pi * idx / ray_count
        p0 = (cx + inner_r * math.cos(ang), floor_y, cz + inner_r * math.sin(ang))
        p1 = (cx + outer_r * math.cos(ang), floor_y, cz + outer_r * math.sin(ang))
        _draw_segment_3d(draw, p0, p1, basis, RAY_FLOOR, width_px=1)


def _shade_surface(
    normal: Vec3,
    center: Vec3,
    basis: CameraBasis,
    *,
    albedo: RGB,
    specular_power: float = 16.0,
    specular_strength: float = 0.42,
    rim_strength: float = 0.52,
    emissive: RGB = (0, 0, 0),
    fog_depth: float = 0.0,
) -> RGB:
    view_dir = _v_norm(_v_sub(basis.position, center))
    key_ndotl = max(0.0, _v_dot(normal, LIGHT_KEY_DIR))
    rim_ndotl = max(0.0, _v_dot(normal, LIGHT_RIM_DIR))

    half_vec = _v_norm(_v_add(LIGHT_KEY_DIR, view_dir))
    spec = (max(0.0, _v_dot(normal, half_vec)) ** specular_power) * specular_strength

    ndotv = max(0.0, _v_dot(normal, view_dir))
    fresnel = ((1.0 - ndotv) ** 2.2) * rim_strength * (0.35 + 0.65 * rim_ndotl)

    ambient = 0.28
    r = (
        albedo[0] * ambient
        + (albedo[0] / 255.0) * LIGHT_KEY_COL[0] * key_ndotl * 0.92
        + (albedo[0] / 255.0) * LIGHT_RIM_COL[0] * rim_ndotl * 0.48
        + LIGHT_KEY_COL[0] * spec
        + LIGHT_RIM_COL[0] * fresnel
        + emissive[0]
    )
    g = (
        albedo[1] * ambient
        + (albedo[1] / 255.0) * LIGHT_KEY_COL[1] * key_ndotl * 0.92
        + (albedo[1] / 255.0) * LIGHT_RIM_COL[1] * rim_ndotl * 0.48
        + LIGHT_KEY_COL[1] * spec
        + LIGHT_RIM_COL[1] * fresnel
        + emissive[1]
    )
    b = (
        albedo[2] * ambient
        + (albedo[2] / 255.0) * LIGHT_KEY_COL[2] * key_ndotl * 0.92
        + (albedo[2] / 255.0) * LIGHT_RIM_COL[2] * rim_ndotl * 0.48
        + LIGHT_KEY_COL[2] * spec
        + LIGHT_RIM_COL[2] * fresnel
        + emissive[2]
    )

    shaded = (
        round(_clamp(r, 0.0, 255.0)),
        round(_clamp(g, 0.0, 255.0)),
        round(_clamp(b, 0.0, 255.0)),
    )
    if fog_depth > 2.2:
        fog_t = _clamp((fog_depth - 2.2) / 9.5, 0.0, 0.72)
        return _blend_rgb(shaded, BG_OBSIDIAN, fog_t)
    return shaded


def _append_box_faces(
    faces: list[_ProjectedFace],
    basis: CameraBasis,
    *,
    cx: float,
    cz: float,
    half_w: float,
    half_d: float,
    floor_y: float,
    top_y: float,
    albedo: RGB = (36, 40, 50),
    rgba_alpha: int | None = None,
) -> None:
    x0, x1 = cx - half_w, cx + half_w
    z0, z1 = cz - half_d, cz + half_d
    y0, y1 = floor_y, top_y

    quads: tuple[tuple[Vec3, Vec3, Vec3, Vec3, Vec3], ...] = (
        ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0.0, 0.0, 1.0)),
        ((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (0.0, 0.0, -1.0)),
        ((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (1.0, 0.0, 0.0)),
        ((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (-1.0, 0.0, 0.0)),
        ((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0), (0.0, 1.0, 0.0)),
    )

    for v0, v1, v2, v3, normal in quads:
        center = (
            (v0[0] + v1[0] + v2[0] + v3[0]) * 0.25,
            (v0[1] + v1[1] + v2[1] + v3[1]) * 0.25,
            (v0[2] + v1[2] + v2[2] + v3[2]) * 0.25,
        )
        view_dir = _v_norm(_v_sub(basis.position, center))
        if _v_dot(normal, view_dir) <= -0.05:
            continue
        projected = [
            _project_point(v, basis, RENDER_WIDTH, RENDER_HEIGHT) for v in (v0, v1, v2, v3)
        ]
        if any(item is None for item in projected):
            continue
        pts = tuple(item[0] for item in projected if item is not None)
        depth = sum(item[1] for item in projected if item is not None) * 0.25
        shaded = _shade_surface(
            normal,
            center,
            basis,
            albedo=albedo,
            specular_power=14.0,
            specular_strength=0.22,
            rim_strength=0.38,
            fog_depth=depth,
        )
        edge_t = 0.22 if _v_dot(normal, LIGHT_KEY_DIR) > 0.25 else 0.08
        key_edge = _blend_rgb(shaded, (186, 134, 92), edge_t)
        if rgba_alpha is not None:
            faces.append(_ProjectedFace(depth, pts, (*shaded, rgba_alpha), (*key_edge, rgba_alpha)))
        else:
            faces.append(_ProjectedFace(depth, pts, shaded, key_edge))


def _append_sculpted_subject_faces(
    faces: list[_ProjectedFace],
    basis: CameraBasis,
    *,
    center: Vec3 = (0.0, 0.0, 0.0),
    sway_x: float = 0.0,
    rgba_alpha: int | None = None,
) -> None:
    """Build a smoothly lit 3D sculpted studio cinema bust on an obsidian plinth."""
    cx, cy, cz = center

    ring_points: list[list[Vec3]] = []
    for y_off, rx, rz, tag in _BUST_RINGS:
        if tag in {"head", "head_visor"}:
            sway = sway_x
        elif tag == "neck":
            sway = sway_x * 0.45
        else:
            sway = 0.0
        ring_verts: list[Vec3] = []
        for s_idx in range(_BUST_SLICES):
            ang = 2.0 * math.pi * s_idx / _BUST_SLICES
            # Slight sculptural nose/brow prominence toward +Z so front orientation reads clearly.
            front_boost = 1.0 + (0.07 if tag == "head_visor" and math.cos(ang) > 0.4 else 0.0)
            px = cx + sway + rx * math.sin(ang)
            py = cy + y_off
            pz = cz + rz * math.cos(ang) * front_boost
            ring_verts.append((px, py, pz))
        ring_points.append(ring_verts)

    for r_idx in range(len(_BUST_RINGS) - 1):
        ring_a = ring_points[r_idx]
        ring_b = ring_points[r_idx + 1]
        tag_a = _BUST_RINGS[r_idx][3]
        tag_b = _BUST_RINGS[r_idx + 1][3]
        is_plinth = tag_a.startswith("plinth") and tag_b.startswith("plinth")
        is_plinth_glow = tag_a == "plinth_rim" or tag_b == "plinth_rim"
        is_visor_band = tag_b == "head_visor"

        for s_idx in range(_BUST_SLICES):
            nxt = (s_idx + 1) % _BUST_SLICES
            v0 = ring_a[s_idx]
            v1 = ring_a[nxt]
            v2 = ring_b[nxt]
            v3 = ring_b[s_idx]

            edge1 = _v_sub(v1, v0)
            edge2 = _v_sub(v3, v0)
            normal = _v_norm(_v_cross(edge1, edge2))
            face_center = (
                (v0[0] + v1[0] + v2[0] + v3[0]) * 0.25,
                (v0[1] + v1[1] + v2[1] + v3[1]) * 0.25,
                (v0[2] + v1[2] + v2[2] + v3[2]) * 0.25,
            )
            # Ensure outward radial orientation for revolved strip quads.
            radial_out = (face_center[0] - cx, 0.0, face_center[2] - cz)
            if _v_dot(normal, radial_out) < 0.0:
                normal = _v_scale(normal, -1.0)

            view_dir = _v_norm(_v_sub(basis.position, face_center))
            if _v_dot(normal, view_dir) <= -0.08:
                continue

            projected = [
                _project_point(v, basis, RENDER_WIDTH, RENDER_HEIGHT) for v in (v0, v1, v2, v3)
            ]
            if any(item is None for item in projected):
                continue
            screen_pts = tuple(item[0] for item in projected if item is not None)
            depth = sum(item[1] for item in projected if item is not None) * 0.25

            # Precision front optical index accent (+Z) on brow inlay and plinth ring.
            mid_ang = 2.0 * math.pi * (s_idx + 0.5) / _BUST_SLICES
            facing_front = math.cos(mid_ang) > 0.84

            if is_plinth_glow:
                albedo: RGB = (82, 48, 36)
                emissive: RGB = (128, 48, 22) if facing_front else (54, 22, 12)
                spec_str = 0.55
            elif is_plinth:
                albedo = (32, 36, 46)
                emissive = (0, 0, 0)
                spec_str = 0.35
            elif is_visor_band and facing_front:
                albedo = (126, 98, 86)
                emissive = (122, 48, 22)
                spec_str = 0.65
            else:
                albedo = (92, 94, 106)
                emissive = (0, 0, 0)
                spec_str = 0.50

            shaded = _shade_surface(
                normal,
                face_center,
                basis,
                albedo=albedo,
                specular_power=20.0,
                specular_strength=spec_str,
                rim_strength=0.62,
                emissive=emissive,
                fog_depth=max(0.0, depth - 0.8),
            )
            if rgba_alpha is not None:
                faces.append(_ProjectedFace(depth, screen_pts, (*shaded, rgba_alpha), None))
            else:
                faces.append(_ProjectedFace(depth, screen_pts, shaded, None))

    # Top crown cap of head so overhead top-down shots look cleanly closed.
    crown_ring = ring_points[-1]
    crown_center = (cx + sway_x, cy + 0.62, cz)
    crown_normal: Vec3 = (0.0, 1.0, 0.0)
    if _v_dot(crown_normal, _v_norm(_v_sub(basis.position, crown_center))) > -0.05:
        proj_crown = [_project_point(pt, basis, RENDER_WIDTH, RENDER_HEIGHT) for pt in crown_ring]
        if all(item is not None for item in proj_crown):
            crown_pts = tuple(item[0] for item in proj_crown if item is not None)
            depth = sum(item[1] for item in proj_crown if item is not None) / len(proj_crown)
            shaded = _shade_surface(
                crown_normal,
                crown_center,
                basis,
                albedo=(102, 100, 110),
                specular_power=16.0,
                specular_strength=0.52,
                rim_strength=0.40,
            )
            if rgba_alpha is not None:
                faces.append(_ProjectedFace(depth, crown_pts, (*shaded, rgba_alpha), None))
            else:
                faces.append(_ProjectedFace(depth, crown_pts, shaded, None))


def _paint_projected_faces(draw: ImageDraw.ImageDraw, faces: list[_ProjectedFace]) -> None:
    for face in sorted(faces, key=lambda item: item.depth, reverse=True):
        draw.polygon(face.points, fill=face.fill, outline=face.outline)


def _append_stage_monoliths(
    faces: list[_ProjectedFace],
    basis: CameraBasis,
    *,
    corridor_mode: bool,
    overhead_mode: bool,
    z_scroll: float,
) -> None:
    floor_y = -0.95
    if corridor_mode:
        for rib_idx in range(-5, 4):
            rz = float(rib_idx) * 1.35 + z_scroll
            for side in (-1.68, 1.68):
                _append_box_faces(
                    faces,
                    basis,
                    cx=side,
                    cz=rz,
                    half_w=0.12,
                    half_d=0.14,
                    floor_y=floor_y,
                    top_y=1.28,
                    albedo=(34, 38, 48),
                )
        return

    if overhead_mode:
        for px, pz in ((-1.75, -1.35), (1.75, -1.35), (-1.75, 1.35), (1.75, 1.35)):
            _append_box_faces(
                faces,
                basis,
                cx=px,
                cz=pz,
                half_w=0.16,
                half_d=0.16,
                floor_y=floor_y,
                top_y=-0.25,
                albedo=(38, 42, 54),
            )
        return

    monoliths = (
        (-2.05, -2.05, 0.16, 1.35),
        (2.05, -2.05, 0.16, 1.35),
        (-3.25, -3.25, 0.20, 1.55),
        (3.25, -3.25, 0.20, 1.55),
        (-2.65, 0.35, 0.15, 1.15),
        (2.65, 0.35, 0.15, 1.15),
    )
    for px, pz, hw, ty in monoliths:
        _append_box_faces(
            faces,
            basis,
            cx=px,
            cz=pz + z_scroll,
            half_w=hw,
            half_d=hw,
            floor_y=floor_y,
            top_y=ty,
            albedo=(34, 38, 48),
        )


def _append_foreground_frame_posts(
    faces: list[_ProjectedFace],
    basis: CameraBasis,
    *,
    x_offset: float = 1.28,
    rgba_alpha: int | None = None,
) -> None:
    for px in (-x_offset, x_offset):
        _append_box_faces(
            faces,
            basis,
            cx=px,
            cz=1.36,
            half_w=0.10,
            half_d=0.10,
            floor_y=-0.95,
            top_y=1.18,
            albedo=(24, 27, 36),
            rgba_alpha=rgba_alpha,
        )


def _draw_bullet_time_embers(
    frame: Image.Image,
    basis: CameraBasis,
    raw_u: float,
) -> Image.Image:
    """Draw luminous suspended 3D airborne dust/glass embers for bullet-time orbit."""
    particle_specs = (
        (-0.92, 0.44, 0.56),
        (-0.70, -0.16, 0.78),
        (-0.54, 0.62, -0.44),
        (-1.10, 0.14, -0.22),
        (0.88, 0.52, 0.48),
        (0.65, -0.24, 0.80),
        (1.04, 0.08, -0.35),
        (0.58, 0.66, -0.58),
        (-0.28, 0.76, 0.60),
        (0.24, 0.80, -0.48),
        (-0.84, -0.40, -0.62),
        (0.90, -0.36, -0.50),
        (0.14, -0.28, 0.94),
        (-0.32, 0.18, -0.90),
        (0.42, 0.32, 0.70),
        (-0.60, 0.38, 0.20),
    )
    overlay = Image.new("RGBA", (RENDER_WIDTH, RENDER_HEIGHT), (0, 0, 0, 0))
    glow = Image.new("RGBA", (OUTPUT_WIDTH, OUTPUT_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    glow_draw = ImageDraw.Draw(glow)

    slow_drift = raw_u * 0.05
    for idx, (px, py, pz) in enumerate(particle_specs):
        pt = (
            px + slow_drift * (1.0 if idx % 2 == 0 else -1.0),
            py + slow_drift * 0.4,
            pz,
        )
        proj = _project_point(pt, basis, RENDER_WIDTH, RENDER_HEIGHT)
        if proj is None:
            continue
        (sx, sy), depth = proj
        r = _clamp(6.8 / max(1.0, depth), 2.2, 6.0)
        col = ACCENT_BRIGHT if idx % 3 == 0 else (246, 224, 198)
        glow_draw.ellipse(
            (sx * 0.5 - r * 1.1, sy * 0.5 - r * 1.1, sx * 0.5 + r * 1.1, sy * 0.5 + r * 1.1),
            fill=(*col, 130),
        )
        draw.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(*col, 240))

    blurred = glow.filter(ImageFilter.GaussianBlur(radius=3.0)).resize(
        (RENDER_WIDTH, RENDER_HEIGHT), Image.Resampling.BILINEAR
    )
    out = Image.alpha_composite(frame.convert("RGBA"), blurred)
    return Image.alpha_composite(out, overlay).convert("RGB")


def _draw_static_dust_motes(
    frame: Image.Image,
    basis: CameraBasis,
    raw_u: float,
) -> Image.Image:
    """Gentle ambient studio light motes so locked-tripod reads alive while camera stays rigid."""
    motes = (
        (-0.85, 0.35, 0.45),
        (-0.42, 0.58, 0.65),
        (0.36, 0.48, 0.55),
        (0.78, 0.22, 0.38),
        (-0.64, -0.18, 0.72),
        (0.62, -0.12, 0.68),
        (0.08, 0.72, 0.42),
    )
    overlay = Image.new("RGBA", (RENDER_WIDTH, RENDER_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    phase = 2.0 * math.pi * raw_u
    for idx, (mx, my, mz) in enumerate(motes):
        pt = (
            mx + 0.055 * math.sin(phase + idx * 1.1),
            my + 0.045 * math.cos(phase + idx * 0.8),
            mz,
        )
        proj = _project_point(pt, basis, RENDER_WIDTH, RENDER_HEIGHT)
        if proj is None:
            continue
        (sx, sy), depth = proj
        r = _clamp(4.2 / max(1.0, depth), 1.6, 3.8)
        alpha = round(92 + 54 * math.sin(phase + idx))
        draw.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(246, 206, 152, alpha))
    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def _draw_optical_velocity_streaks(
    frame: Image.Image,
    *,
    mode: str,
    intensity: float,
) -> Image.Image:
    if intensity <= 0.06:
        return frame
    overlay = Image.new("RGBA", (RENDER_WIDTH, RENDER_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    cx = RENDER_WIDTH * 0.5
    cy = RENDER_HEIGHT * 0.5
    alpha = round(_clamp(intensity * 118.0, 12.0, 118.0))
    if mode == "radial":
        for idx in range(16):
            ang = 2.0 * math.pi * idx / 16.0 + 0.1
            r_in = _lerp(225.0, 120.0, intensity)
            r_out = 370.0
            col = (*ACCENT_BRIGHT, alpha) if idx % 3 == 0 else (232, 204, 174, alpha // 2)
            draw.line(
                (
                    cx + r_in * math.cos(ang),
                    cy + r_in * math.sin(ang),
                    cx + r_out * math.cos(ang),
                    cy + r_out * math.sin(ang),
                ),
                fill=col,
                width=2,
            )
    elif mode == "horizontal":
        for row_idx in range(10):
            y = 36.0 + row_idx * ((RENDER_HEIGHT - 72.0) / 9.0)
            offset = ((row_idx * 97) % 160) - 80
            length = 110.0 + 240.0 * intensity
            x0 = max(24.0, cx - length * 0.5 + offset)
            x1 = min(RENDER_WIDTH - 24.0, x0 + length)
            col = (*ACCENT_BRIGHT, alpha) if row_idx % 2 == 0 else (180, 208, 238, alpha // 2)
            draw.line((x0, y, x1, y), fill=col, width=2)
    softened = overlay.filter(ImageFilter.GaussianBlur(radius=1.4))
    return Image.alpha_composite(frame.convert("RGBA"), softened).convert("RGB")


def _draw_cinema_hud_and_frustum(
    base_img: Image.Image,
    preset: dict[str, Any],
    pose: CameraPose,
    *,
    raw_u: float,
    subject_center: Vec3,
    focus_norm: float | None = None,
) -> Image.Image:
    """Composite translucent cinema viewfinder ticks and glowing #E05A2B camera frustum cue."""
    tpl = preset.get("trajectory_template", {})
    tpl_type = str(tpl.get("type", "linear_z"))
    locked_static = tpl_type == "static_lock"
    side_view = tpl_type in SIDE_ELEVATION_TYPES

    w, h = RENDER_WIDTH, RENDER_HEIGHT
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Translucent cinema viewfinder corner ticks.
    margin = 20
    tick = 18
    corner_col = (*ACCENT_PRIMARY, 190) if locked_static else VIEWFINDER_TICK
    corners = (
        ((margin, margin + tick), (margin, margin), (margin + tick, margin)),
        ((w - margin - tick, margin), (w - margin, margin), (w - margin, margin + tick)),
        ((margin, h - margin - tick), (margin, h - margin), (margin + tick, h - margin)),
        (
            (w - margin - tick, h - margin),
            (w - margin, h - margin),
            (w - margin, h - margin - tick),
        ),
    )
    for p0, p1, p2 in corners:
        draw.line((p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]), fill=corner_col, width=2)

    cx, cy = w * 0.5, h * 0.5
    reticle_col = (*ACCENT_PRIMARY, 152)
    draw.line((cx - 10, cy, cx - 4, cy), fill=reticle_col, width=2)
    draw.line((cx + 4, cy, cx + 10, cy), fill=reticle_col, width=2)
    draw.line((cx, cy - 10, cx, cy - 4), fill=reticle_col, width=2)
    draw.line((cx, cy + 4, cx, cy + 10), fill=reticle_col, width=2)

    # Dynamic horizon attitude ticks for roll and banking moves.
    if abs(pose.roll_deg) > 0.35 or tpl_type in {"z_axis_roll", "fpv_dive"}:
        rad = math.radians(pose.roll_deg)
        span = 66.0
        gap = 20.0
        dx = math.cos(rad)
        dy = math.sin(rad)
        roll_col = (*ACCENT_BRIGHT, 190)
        draw.line(
            (cx - span * dx, cy - span * dy, cx - gap * dx, cy - gap * dy),
            fill=roll_col,
            width=2,
        )
        draw.line(
            (cx + gap * dx, cy + gap * dy, cx + span * dx, cy + span * dy),
            fill=roll_col,
            width=2,
        )

    # Compact translucent dark-glass optical frustum radar in bottom-right corner.
    box_w = 156
    box_h = 96
    pad = 16
    x0 = w - box_w - pad
    y0 = h - box_h - pad - 4
    x1 = x0 + box_w
    y1 = y0 + box_h

    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=8,
        fill=BG_INSET,
        outline=BORDER_GLASS,
        width=2,
    )

    rcx = x0 + box_w * 0.5
    rcy = y0 + box_h * 0.52

    def map_pt(pt: Vec3) -> Vec2:
        if side_view:
            scale = 9.0
            return (
                _clamp(rcx - 24.0 + pt[2] * scale, x0 + 14.0, x1 - 12.0),
                _clamp(y1 - 22.0 - pt[1] * scale, y0 + 12.0, y1 - 12.0),
            )
        scale = 10.2
        return (
            _clamp(rcx + pt[0] * scale, x0 + 12.0, x1 - 12.0),
            _clamp(rcy + pt[2] * scale - 5.0, y0 + 12.0, y1 - 12.0),
        )

    path_pts: list[Vec2] = []
    for sample_idx in range(25):
        su = sample_idx / 24.0
        sample_pose = _evaluate_pose(preset, su)
        path_pts.append(map_pt(sample_pose.position))

    if len(path_pts) >= 2:
        active_seg = round(_clamp(raw_u, 0.0, 1.0) * (len(path_pts) - 1))
        for idx in range(len(path_pts) - 1):
            p_a = path_pts[idx]
            p_b = path_pts[idx + 1]
            col = (*ACCENT_PRIMARY, 220) if idx < active_seg else (*ACCENT_DIM, 185)
            draw.line((p_a[0], p_a[1], p_b[0], p_b[1]), fill=col, width=2)

    subj_xy = map_pt(subject_center)
    sr = 4.8
    draw.ellipse(
        (subj_xy[0] - sr, subj_xy[1] - sr, subj_xy[0] + sr, subj_xy[1] + sr),
        fill=(*SUBJECT_HI, 232),
        outline=(120, 128, 144, 200),
        width=1,
    )

    cam_xy = map_pt(pose.position)
    look_xy = map_pt(pose.look_at)
    dx = look_xy[0] - cam_xy[0]
    dy = look_xy[1] - cam_xy[1]
    dist = math.hypot(dx, dy)
    dir_x, dir_y = (0.0, -1.0) if dist < 1e-4 else (dx / dist, dy / dist)

    half_cone_rad = math.radians(_clamp(pose.fov_deg, 14.0, 68.0) * 0.5)
    cone_len = 25.0
    base_ang = math.atan2(dir_y, dir_x)
    left_pt = (
        cam_xy[0] + cone_len * math.cos(base_ang - half_cone_rad),
        cam_xy[1] + cone_len * math.sin(base_ang - half_cone_rad),
    )
    right_pt = (
        cam_xy[0] + cone_len * math.cos(base_ang + half_cone_rad),
        cam_xy[1] + cone_len * math.sin(base_ang + half_cone_rad),
    )

    draw.polygon([cam_xy, left_pt, right_pt], fill=ACCENT_CONE)
    draw.line(
        (cam_xy[0], cam_xy[1], left_pt[0], left_pt[1]),
        fill=(*ACCENT_PRIMARY, 240),
        width=2,
    )
    draw.line(
        (cam_xy[0], cam_xy[1], right_pt[0], right_pt[1]),
        fill=(*ACCENT_PRIMARY, 240),
        width=2,
    )
    draw.line(
        (left_pt[0], left_pt[1], right_pt[0], right_pt[1]),
        fill=(*ACCENT_BRIGHT, 148),
        width=2,
    )

    if focus_norm is not None:
        bar_dist = _lerp(9.0, 23.0, focus_norm)
        bar_half = bar_dist * math.tan(half_cone_rad)
        perp_x, perp_y = (-dir_y, dir_x)
        bar_cx = cam_xy[0] + dir_x * bar_dist
        bar_cy = cam_xy[1] + dir_y * bar_dist
        draw.line(
            (
                bar_cx - perp_x * bar_half,
                bar_cy - perp_y * bar_half,
                bar_cx + perp_x * bar_half,
                bar_cy + perp_y * bar_half,
            ),
            fill=(*SUBJECT_HI, 245),
            width=3,
        )

    if tpl_type == "body_mount_lock":
        draw.line(
            (cam_xy[0], cam_xy[1], subj_xy[0], subj_xy[1]),
            fill=(*ACCENT_BRIGHT, 210),
            width=2,
        )

    # Subtle glowing halo around the #E05A2B camera dot.
    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    g_draw = ImageDraw.Draw(glow_layer)
    gr = 10.5
    g_draw.ellipse(
        (cam_xy[0] - gr, cam_xy[1] - gr, cam_xy[0] + gr, cam_xy[1] + gr),
        fill=(*ACCENT_PRIMARY, 140),
    )
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=4.5))

    cr = 4.6
    draw.ellipse(
        (cam_xy[0] - cr, cam_xy[1] - cr, cam_xy[0] + cr, cam_xy[1] + cr),
        fill=(*ACCENT_PRIMARY, 255),
        outline=(*SUBJECT_HI, 240),
        width=2,
    )

    if locked_static:
        ring_r = 8.5 + 1.6 * math.sin(2.0 * math.pi * raw_u)
        draw.ellipse(
            (cam_xy[0] - ring_r, cam_xy[1] - ring_r, cam_xy[0] + ring_r, cam_xy[1] + ring_r),
            outline=(*ACCENT_BRIGHT, 185),
            width=2,
        )

    # Hairline progress bar along the bottom edge.
    bar_y = h - 3
    draw.line((0, bar_y, w, bar_y), fill=(255, 255, 255, 24), width=3)
    fill_x = round(w * _clamp(raw_u, 0.0, 1.0))
    if fill_x > 0:
        draw.line((0, bar_y, fill_x, bar_y), fill=(*ACCENT_PRIMARY, 232), width=3)

    composed = Image.alpha_composite(base_img.convert("RGBA"), glow_layer)
    composed = Image.alpha_composite(composed, overlay)
    return composed.convert("RGB")


def _apply_horizontal_motion_smear(frame: Image.Image, strength: float) -> Image.Image:
    max_shift = round(26 * strength)
    if max_shift < 2:
        return frame
    accum = frame.copy()
    offsets = (-max_shift, -max_shift // 2, max_shift // 2, max_shift)
    weight = 0.30 * strength
    for dx in offsets:
        shifted = ImageChops.offset(frame, dx, 0)
        accum = Image.blend(accum, shifted, weight)
    return accum


def _render_rack_focus_frame(
    backdrop: Image.Image,
    preset: dict[str, Any],
    pose: CameraPose,
    *,
    raw_u: float,
    eased_u: float,
) -> Image.Image:
    basis = _build_camera_basis(pose, RENDER_WIDTH, RENDER_HEIGHT)

    # Layer 1: Background obsidian stage, monoliths, and bokeh softening as focus locks midground.
    bg_layer = _render_atmosphere_and_bokeh_layer(
        backdrop.copy(),
        basis,
        subject_center=(0.0, 0.0, 0.0),
        corridor_mode=False,
        overhead_mode=False,
        z_scroll=0.0,
        blur_scale=1.15,
    )
    bg_draw = ImageDraw.Draw(bg_layer)
    _draw_stage_architecture_floor(bg_draw, basis, subject_center=(0.0, 0.0, 0.0))
    bg_faces: list[_ProjectedFace] = []
    _append_stage_monoliths(bg_faces, basis, corridor_mode=False, overhead_mode=False, z_scroll=0.0)
    _paint_projected_faces(bg_draw, bg_faces)
    bg_blur = _lerp(5.4, 2.4, eased_u)
    bg_layer = bg_layer.filter(ImageFilter.GaussianBlur(radius=bg_blur))

    # Layer 2: Central sculpted subject snapping from soft bokeh into crisp focus.
    subj_layer = Image.new("RGBA", (RENDER_WIDTH, RENDER_HEIGHT), (0, 0, 0, 0))
    subj_draw = ImageDraw.Draw(subj_layer)
    subj_faces: list[_ProjectedFace] = []
    _append_sculpted_subject_faces(subj_faces, basis, center=(0.0, 0.0, 0.0), rgba_alpha=255)
    _paint_projected_faces(subj_draw, subj_faces)
    subj_blur = _lerp(4.8, 0.0, eased_u)
    if subj_blur > 0.25:
        subj_layer = subj_layer.filter(ImageFilter.GaussianBlur(radius=subj_blur))

    # Layer 3: Foreground framing monoliths melting from crisp focus to smooth bokeh.
    fg_layer = Image.new("RGBA", (RENDER_WIDTH, RENDER_HEIGHT), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg_layer)
    fg_faces: list[_ProjectedFace] = []
    _append_foreground_frame_posts(fg_faces, basis, x_offset=0.60, rgba_alpha=246)
    _paint_projected_faces(fg_draw, fg_faces)
    fg_blur = _lerp(0.0, 5.6, eased_u)
    if fg_blur > 0.25:
        fg_layer = fg_layer.filter(ImageFilter.GaussianBlur(radius=fg_blur))

    composed = Image.alpha_composite(bg_layer.convert("RGBA"), subj_layer)
    composed = Image.alpha_composite(composed, fg_layer).convert("RGB")
    return _draw_cinema_hud_and_frustum(
        composed,
        preset,
        pose,
        raw_u=raw_u,
        subject_center=(0.0, 0.0, 0.0),
        focus_norm=eased_u,
    )


def _render_standard_frame(
    backdrop: Image.Image,
    preset: dict[str, Any],
    pose: CameraPose,
    *,
    raw_u: float,
    eased_u: float,
) -> Image.Image:
    tpl = preset.get("trajectory_template", {})
    tpl_type = str(tpl.get("type", "linear_z"))
    overhead_mode = tpl_type == "vertical_ascent"
    corridor_mode = tpl_type in {"body_mount_lock", "steadicam_follow"}
    locked_static = tpl_type == "static_lock"

    if tpl_type == "rack_focus_push":
        return _render_rack_focus_frame(backdrop, preset, pose, raw_u=raw_u, eased_u=eased_u)

    subject_center: Vec3 = (0.0, 0.0, 0.0)
    if tpl_type == "steadicam_follow":
        subject_center = (0.0, 0.0, _lerp(1.0, -1.0, eased_u))

    z_scroll = (raw_u * 4.05) % 1.35 if tpl_type == "body_mount_lock" else 0.0
    ambient_pulse = math.sin(2.0 * math.pi * raw_u) if locked_static else 0.0

    basis = _build_camera_basis(pose, RENDER_WIDTH, RENDER_HEIGHT)
    frame = _render_atmosphere_and_bokeh_layer(
        backdrop.copy(),
        basis,
        subject_center=subject_center,
        corridor_mode=corridor_mode,
        overhead_mode=overhead_mode,
        z_scroll=z_scroll,
        ambient_pulse=ambient_pulse,
    )
    draw = ImageDraw.Draw(frame)

    _draw_stage_architecture_floor(
        draw,
        basis,
        subject_center=subject_center,
        z_scroll=z_scroll,
        corridor_mode=corridor_mode,
        overhead_mode=overhead_mode,
    )

    faces: list[_ProjectedFace] = []
    _append_stage_monoliths(
        faces,
        basis,
        corridor_mode=corridor_mode,
        overhead_mode=overhead_mode,
        z_scroll=z_scroll,
    )

    if tpl_type in {"linear_x", "linear_z", "dolly_zoom", "optical_zoom", "handheld_micro"}:
        _append_foreground_frame_posts(faces, basis)

    if tpl_type == "whip_pan":
        start_pose = _evaluate_pose(preset, 0.0)
        end_pose = _evaluate_pose(preset, 1.0)
        _append_sculpted_subject_faces(faces, basis, center=start_pose.look_at)
        _append_sculpted_subject_faces(faces, basis, center=end_pose.look_at)
    else:
        sway = 0.028 * math.sin(2.0 * math.pi * raw_u) if locked_static else 0.0
        _append_sculpted_subject_faces(faces, basis, center=subject_center, sway_x=sway)

    _paint_projected_faces(draw, faces)

    if tpl_type == "frozen_orbit":
        frame = _draw_bullet_time_embers(frame, basis, raw_u)
    elif locked_static:
        frame = _draw_static_dust_motes(frame, basis, raw_u)

    if tpl_type == "optical_zoom":
        speed = _clamp(4.0 * (raw_u**3) * 0.48, 0.0, 1.0)
        frame = _draw_optical_velocity_streaks(frame, mode="radial", intensity=speed)
    elif tpl_type == "fpv_dive":
        speed = _clamp(raw_u * 0.85, 0.0, 0.85)
        frame = _draw_optical_velocity_streaks(frame, mode="radial", intensity=speed)
    elif tpl_type == "whip_pan":
        vel = 30.0 * (raw_u**2) * ((1.0 - raw_u) ** 2)
        blur_strength = _clamp(vel / 1.875, 0.0, 1.0)
        if blur_strength > 0.12:
            frame = _apply_horizontal_motion_smear(frame, blur_strength)
            frame = _draw_optical_velocity_streaks(
                frame,
                mode="horizontal",
                intensity=blur_strength * 0.9,
            )

    return _draw_cinema_hud_and_frustum(
        frame,
        preset,
        pose,
        raw_u=raw_u,
        subject_center=subject_center,
    )


def _render_preset_frames(preset: dict[str, Any], backdrop: Image.Image) -> bytes:
    periodic = _is_periodic_preset(preset)
    tpl = preset.get("trajectory_template", {})
    easing = str(tpl.get("easing", "linear"))
    dark_canvas = Image.new("RGB", (OUTPUT_WIDTH, OUTPUT_HEIGHT), BG_OBSIDIAN)

    chunks: list[bytes] = []
    for frame_idx in range(TOTAL_FRAMES):
        raw_u, opacity = _frame_to_progress(frame_idx, TOTAL_FRAMES, periodic=periodic)
        eased_u = _apply_easing(easing, raw_u)
        pose = _evaluate_pose(preset, raw_u)
        hi_res = _render_standard_frame(
            backdrop,
            preset,
            pose,
            raw_u=raw_u,
            eased_u=eased_u,
        )
        small = hi_res.resize((OUTPUT_WIDTH, OUTPUT_HEIGHT), Image.Resampling.LANCZOS)
        if opacity < 0.999:
            small = Image.blend(dark_canvas, small, opacity)
        chunks.append(small.tobytes())

    return b"".join(chunks)


def _encode_mp4_atomic(
    ffmpeg_bin: str,
    raw_rgb_bytes: bytes,
    output_path: Path,
    *,
    crf: int = 23,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    current_crf = crf
    for attempt in range(3):
        tmp_path = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.tmp.mp4")
        cmd = [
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
            f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(current_crf),
            "-g",
            str(TOTAL_FRAMES),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            "-f",
            "mp4",
            str(tmp_path),
        ]
        try:
            result = subprocess.run(
                cmd,
                input=raw_rgb_bytes,
                capture_output=True,
                check=False,
            )
            if result.returncode != 0:
                stderr = result.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"FFmpeg failed for {output_path.name}: {stderr}")
            if tmp_path.stat().st_size <= TARGET_MAX_CLIP_BYTES or attempt == 2:
                os.replace(tmp_path, output_path)
                return output_path
            tmp_path.unlink(missing_ok=True)
            current_crf += 3
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    return output_path


def generate_all_previews(
    presets_path: Path,
    output_dir: Path,
    *,
    preset_filter: set[str] | None = None,
    crf: int = 23,
    on_generated: Callable[[str, Path, int], None] | None = None,
) -> list[tuple[str, Path, int]]:
    """Generate preview MP4 files for all presets defined in registry/presets.json."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("FFmpeg executable was not found on PATH.")

    raw_data = json.loads(presets_path.read_text(encoding="utf-8"))
    entries: Any = raw_data.get("presets") if isinstance(raw_data, dict) else raw_data
    if not isinstance(entries, list):
        raise ValueError(f"Preset manifest at {presets_path} must contain a JSON array.")

    backdrop = _build_studio_backdrop(RENDER_WIDTH, RENDER_HEIGHT)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[tuple[str, Path, int]] = []

    for item in entries:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        preset_id = item["id"].strip()
        if preset_filter is not None and preset_id not in preset_filter:
            continue

        raw_frames = _render_preset_frames(item, backdrop)
        dest_path = output_dir / f"{preset_id}.mp4"
        _encode_mp4_atomic(ffmpeg_bin, raw_frames, dest_path, crf=crf)
        size_bytes = dest_path.stat().st_size
        generated.append((preset_id, dest_path, size_bytes))
        if on_generated is not None:
            on_generated(preset_id, dest_path, size_bytes)

    return generated


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    repo_root = _resolve_repo_root()
    parser = argparse.ArgumentParser(
        description="Generate 320x180 looping H.264 motion previews for RigSlate camera presets."
    )
    parser.add_argument(
        "--presets",
        type=Path,
        default=repo_root / "registry" / "presets.json",
        help="Path to registry/presets.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "registry" / "previews",
        help="Directory where <preset_id>.mp4 previews are written",
    )
    parser.add_argument(
        "--preset-id",
        action="append",
        dest="preset_ids",
        default=None,
        help="Optional preset ID filter (repeatable)",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=23,
        help="H.264 CRF quality factor (default: 23)",
    )
    args = parser.parse_args(argv)

    preset_filter = set(args.preset_ids) if args.preset_ids else None

    def _log_progress(preset_id: str, dest: Path, size_bytes: int) -> None:
        print(f"generated {preset_id:<22} -> {dest.name:<28} {size_bytes / 1024:5.1f} KB")

    results = generate_all_previews(
        args.presets,
        args.output_dir,
        preset_filter=preset_filter,
        crf=args.crf,
        on_generated=_log_progress,
    )
    total_bytes = sum(size for _, _, size in results)
    print(f"Generated {len(results)} preset previews ({total_bytes / 1024:.1f} KB total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
