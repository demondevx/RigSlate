"""Unit tests for M5 advanced workflow compilation, 6-DoF trajectories, and post-render FFmpeg."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from rigslate_server.compiler.workflow_compiler import (
    LTX_AUDIO_VAE_FILENAME,
    LTX_AUDIO_VAE_MODEL_ID,
    LTX_CAMERA_LORA_FILENAME,
    LTX_CAMERA_LORA_MODEL_ID,
    LTX_CONNECTORS_FILENAME,
    LTX_CONNECTORS_MODEL_ID,
    LTX_DEFAULT_IMG_COMPRESSION,
    LTX_DISTILLED_CFG,
    LTX_DISTILLED_STEPS,
    LTX_FP8_FILENAME,
    LTX_FP8_MODEL_ID,
    LTX_GGUF_FILENAME,
    LTX_GGUF_MODEL_ID,
    LTX_SIGNATURE_PREFIX,
    LTX_STAGE1_SIGMAS,
    LTX_STAGE2_SIGMAS,
    LTX_TEMPLATE_NAME,
    LTX_TEXT_ENCODER_FILENAME,
    LTX_TEXT_ENCODER_MODEL_ID,
    LTX_UPSCALER_FILENAME,
    LTX_UPSCALER_MODEL_ID,
    LTX_VIDEO_VAE_FILENAME,
    LTX_VIDEO_VAE_MODEL_ID,
    MMAUDIO_TEMPLATE_NAME,
    REALESRGAN_MODEL_FILENAME,
    REALESRGAN_MODEL_ID,
    RECAMMASTER_MODEL_FILENAME,
    RECAMMASTER_MODEL_ID,
    RECAMMASTER_SIGNATURE_PREFIX,
    RECAMMASTER_TEMPLATE_NAME,
    RECAMMASTER_VAE_MODEL_ID,
    RIFE_MODEL_FILENAME,
    RIFE_MODEL_ID,
    TILED_DECODE_OVERLAP,
    TILED_DECODE_TEMPORAL_OVERLAP,
    TILED_DECODE_TEMPORAL_SIZE,
    TILED_DECODE_TILE_SIZE,
    UNI3C_MODEL_FILENAME,
    UNI3C_MODEL_ID,
    UNI3C_SIGNATURE_PREFIX,
    UNI3C_TEMPLATE_NAME,
    WorkflowCompiler,
    build_extrinsic_trajectory,
)
from rigslate_server.errors import RequestValidationError, RigSlateError
from rigslate_server.media.ffmpeg import (
    apply_post_render_enhancements,
    detect_audio_volume,
    find_ffmpeg,
    probe_media,
    validate_video_codec,
    verify_video_non_black,
)
from rigslate_server.schemas import HardwareTierId


def _load_presets_by_id(repo_root: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads((repo_root / "registry" / "presets.json").read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in raw}


def _make_shot(
    *,
    preset_id: str = "dolly_push_in",
    prompt: str = "Rainy neon street at midnight with wet reflections",
    negative_prompt: str = "blurry, flickering, ghosting",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "shot_m5_unit",
        "preset_id": preset_id,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "params": dict(params or {}),
    }


def _assert_orthonormal_so3(extrinsic: list[list[float]], *, tol: float = 1e-4) -> None:
    assert len(extrinsic) == 4
    for row in extrinsic:
        assert len(row) == 4
        assert all(math.isfinite(val) for val in row)

    assert abs(extrinsic[3][0]) < tol
    assert abs(extrinsic[3][1]) < tol
    assert abs(extrinsic[3][2]) < tol
    assert abs(extrinsic[3][3] - 1.0) < tol

    r = [
        [extrinsic[0][0], extrinsic[0][1], extrinsic[0][2]],
        [extrinsic[1][0], extrinsic[1][1], extrinsic[1][2]],
        [extrinsic[2][0], extrinsic[2][1], extrinsic[2][2]],
    ]

    for i in range(3):
        for j in range(3):
            dot = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j]
            expected = 1.0 if i == j else 0.0
            assert abs(dot - expected) < tol, (
                f"R^T R[{i}][{j}]={dot} diverged from {expected} (tol={tol})"
            )

    det = (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )
    assert abs(det - 1.0) < tol, f"det(R)={det} diverged from +1.0 (tol={tol})"


def _parse_top_level_mp4_boxes(mp4_path: Path) -> list[tuple[str, int]]:
    """Return ordered (fourcc, byte_offset) pairs for top-level ISO BMFF boxes."""
    data = mp4_path.read_bytes()
    total_len = len(data)
    offset = 0
    boxes: list[tuple[str, int]] = []
    while offset + 8 <= total_len:
        size, raw_type = struct.unpack(">I4s", data[offset : offset + 8])
        box_type = raw_type.decode("ascii", errors="replace")
        boxes.append((box_type, offset))
        if size == 0:
            break
        if size == 1:
            if offset + 16 > total_len:
                break
            (size,) = struct.unpack(">Q", data[offset + 8 : offset + 16])
        if size < 8:
            break
        offset += size
    return boxes


def _parse_ffprobe_rate(raw_rate: str) -> float:
    if "/" in raw_rate:
        num_str, _, den_str = raw_rate.partition("/")
        return float(num_str) / float(den_str)
    return float(raw_rate)


async def _generate_synthetic_h264_clip(
    dest_mp4: Path,
    *,
    source_filter: str,
    duration_sec: float = 1.0,
    with_audio: bool = False,
) -> Path:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH for media pipeline tests"
    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        source_filter,
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"])
    cmd.extend(["-t", f"{duration_sec:.2f}"])
    if with_audio:
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-filter:a",
                "aformat=channel_layouts=stereo",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
            ]
        )
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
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
    _, stderr = await proc.communicate()
    assert proc.returncode == 0, f"ffmpeg clip generation failed: {stderr.decode(errors='replace')}"
    assert await asyncio.to_thread(dest_mp4.is_file)
    return dest_mp4


def test_m5_workflow_templates_pass_structural_validation(repo_root: Path) -> None:
    workflows_dir = repo_root / "engine" / "workflows"
    assert WorkflowCompiler.validate_template(workflows_dir / LTX_TEMPLATE_NAME) == []
    assert WorkflowCompiler.validate_template(workflows_dir / MMAUDIO_TEMPLATE_NAME) == []
    assert WorkflowCompiler.validate_template(workflows_dir / UNI3C_TEMPLATE_NAME) == []
    assert WorkflowCompiler.validate_template(workflows_dir / RECAMMASTER_TEMPLATE_NAME) == []


@pytest.mark.parametrize(
    "preset_id",
    [
        "dolly_push_in",
        "dolly_pull_out",
        "orbit_cw_180",
        "orbit_360_hero",
        "crane_up_reveal",
        "fpv_dive",
        "vertigo_dolly_zoom",
        "dutch_tilt_roll",
        "locked_tripod",
        "unrecognized_custom_preset",
    ],
)
def test_build_extrinsic_trajectory_default_preset_synthesis(preset_id: str) -> None:
    frame_count = 49
    from_none = build_extrinsic_trajectory(None, frame_count, default_preset_id=preset_id)
    from_empty = build_extrinsic_trajectory([], frame_count, default_preset_id=preset_id)

    assert from_none == from_empty
    assert len(from_none) == frame_count

    for idx, entry in enumerate(from_none):
        assert entry["frame"] == idx
        assert 1.0 <= float(entry["fov_deg"]) <= 179.0
        _assert_orthonormal_so3(entry["extrinsic_4x4"])

    if preset_id == "dolly_push_in":
        assert abs(from_none[0]["extrinsic_4x4"][2][3] - 3.0) < 1e-4
        assert abs(from_none[-1]["extrinsic_4x4"][2][3] - 1.8) < 1e-4
    elif preset_id == "vertigo_dolly_zoom":
        assert from_none[-1]["extrinsic_4x4"][2][3] > from_none[0]["extrinsic_4x4"][2][3]
        assert from_none[-1]["fov_deg"] < from_none[0]["fov_deg"]
    elif preset_id == "orbit_cw_180":
        assert abs(from_none[0]["extrinsic_4x4"][2][3] - 2.8) < 1e-4
        assert abs(from_none[-1]["extrinsic_4x4"][2][3] - (-2.8)) < 1e-4


def test_build_extrinsic_trajectory_euler_xyz_keyframe_interpolation() -> None:
    keyframes = [
        {
            "t": 0.0,
            "position": [0.0, 0.0, 3.0],
            "rotation_deg": [0.0, 0.0, 0.0],
            "fov_deg": 45.0,
        },
        {
            "t": 0.5,
            "position": [1.0, 0.5, 2.0],
            "rotation_deg": [10.0, 30.0, 5.0],
            "fov_deg": 38.0,
        },
        {
            "t": 1.0,
            "position": [2.0, 1.0, 1.0],
            "rotation_deg": [20.0, 60.0, 10.0],
            "fov_deg": 31.0,
        },
    ]
    trajectory = build_extrinsic_trajectory(keyframes, frame_count=25)
    assert len(trajectory) == 25

    for idx, entry in enumerate(trajectory):
        assert entry["frame"] == idx
        _assert_orthonormal_so3(entry["extrinsic_4x4"])

    # Verify exact endpoints and exact middle keyframe alignment.
    first_ext = trajectory[0]["extrinsic_4x4"]
    mid_ext = trajectory[12]["extrinsic_4x4"]
    last_ext = trajectory[24]["extrinsic_4x4"]

    assert abs(first_ext[0][3] - 0.0) < 1e-4
    assert abs(first_ext[1][3] - 0.0) < 1e-4
    assert abs(first_ext[2][3] - 3.0) < 1e-4
    assert abs(trajectory[0]["fov_deg"] - 45.0) < 1e-4

    assert abs(mid_ext[0][3] - 1.0) < 1e-4
    assert abs(mid_ext[1][3] - 0.5) < 1e-4
    assert abs(mid_ext[2][3] - 2.0) < 1e-4
    assert abs(trajectory[12]["fov_deg"] - 38.0) < 1e-4

    assert abs(last_ext[0][3] - 2.0) < 1e-4
    assert abs(last_ext[1][3] - 1.0) < 1e-4
    assert abs(last_ext[2][3] - 1.0) < 1e-4
    assert abs(trajectory[24]["fov_deg"] - 31.0) < 1e-4

    # Verify monotonic progression along X and unsorted/unnormalized t rescaling.
    xs = [entry["extrinsic_4x4"][0][3] for entry in trajectory]
    assert all(xs[i] <= xs[i + 1] + 1e-6 for i in range(len(xs) - 1))

    rescaled = build_extrinsic_trajectory(
        [
            {"t": 4.0, "position": [2.0, 0.0, 1.0], "look_at": [0.0, 0.0, 0.0], "roll_deg": 12.0},
            {"t": 0.0, "position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "roll_deg": 0.0},
        ],
        frame_count=17,
    )
    assert len(rescaled) == 17
    for entry in rescaled:
        _assert_orthonormal_so3(entry["extrinsic_4x4"])
    assert abs(rescaled[0]["extrinsic_4x4"][2][3] - 3.0) < 1e-4
    assert abs(rescaled[-1]["extrinsic_4x4"][0][3] - 2.0) < 1e-4


def test_build_extrinsic_trajectory_explicit_extrinsic_4x4_slerp_and_validation() -> None:
    # Start: identity rotation at (0, 0, 3). End: 90-deg yaw around Y at (2, 1, 1).
    start_matrix = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    end_matrix_slightly_skewed = [
        [0.0, 0.0, 1.02, 2.0],
        [0.0, 0.99, 0.0, 1.0],
        [-1.01, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ]

    trajectory = build_extrinsic_trajectory(
        [
            {"t": 0.0, "fov_deg": 40.0, "extrinsic_4x4": start_matrix},
            {"t": 1.0, "fov_deg": 60.0, "extrinsic_4x4": end_matrix_slightly_skewed},
        ],
        frame_count=25,
    )
    assert len(trajectory) == 25

    for idx, entry in enumerate(trajectory):
        assert entry["frame"] == idx
        _assert_orthonormal_so3(entry["extrinsic_4x4"], tol=1e-4)

    # At midpoint u=0.5, smoothstep(0.5) == 0.5, so SLERP yields a 45-degree yaw rotation.
    mid_ext = trajectory[12]["extrinsic_4x4"]
    half_angle_cos = math.cos(math.radians(45.0))
    half_angle_sin = math.sin(math.radians(45.0))
    assert abs(mid_ext[0][0] - half_angle_cos) < 1e-4
    assert abs(mid_ext[0][2] - half_angle_sin) < 1e-4
    assert abs(mid_ext[2][0] - (-half_angle_sin)) < 1e-4
    assert abs(mid_ext[2][2] - half_angle_cos) < 1e-4
    assert abs(mid_ext[1][1] - 1.0) < 1e-4
    assert abs(mid_ext[0][3] - 1.0) < 1e-4
    assert abs(mid_ext[1][3] - 0.5) < 1e-4
    assert abs(mid_ext[2][3] - 2.0) < 1e-4
    assert abs(trajectory[12]["fov_deg"] - 50.0) < 1e-4

    with pytest.raises(RequestValidationError):
        build_extrinsic_trajectory(None, 0)
    with pytest.raises(RequestValidationError):
        build_extrinsic_trajectory(None, True)  # type: ignore[arg-type]
    with pytest.raises(RequestValidationError):
        build_extrinsic_trajectory([{"t": 0.0, "fov_deg": 200.0}], 17)
    with pytest.raises(RequestValidationError):
        build_extrinsic_trajectory(
            [{"t": 0.0, "extrinsic_4x4": [[0.0, 0.0, 0.0, 0.0]] * 4}],
            17,
        )
    with pytest.raises(RequestValidationError):
        build_extrinsic_trajectory(
            [{"t": 0.0, "position": [float("nan"), 0.0, 1.0]}],
            17,
        )


@pytest.mark.parametrize(
    ("tier", "aspect_ratio", "expected_dims", "expected_tiled"),
    [
        ("tier_low_8g", "16:9", (832, 448), True),
        ("tier_low_8g", "9:16", (448, 832), True),
        ("tier_mid_12g", "1:1", (448, 448), True),
        ("tier_mid_12g", "2.39:1", (832, 320), True),
        ("tier_std_16g", "16:9", (1280, 704), True),
        ("tier_std_16g", "9:16", (704, 1280), True),
        ("tier_pro_24g", "1:1", (704, 704), False),
        ("tier_pro_24g", "2.39:1", (1280, 512), False),
    ],
)
def test_compile_i2v_ltx_stride_32_alignment_and_model_contract(
    repo_root: Path,
    tier: HardwareTierId,
    aspect_ratio: str,
    expected_dims: tuple[int, int],
    expected_tiled: bool,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]
    shot = _make_shot(
        params={
            "engine_backend": "ltx_i2v",
            "aspect_ratio": aspect_ratio,
            "duration_sec": 3,
            "fps": 16,
            "enable_audio": False,
        }
    )

    compiled = compiler.compile_i2v(
        shot=shot,
        preset=preset,
        tier=tier,
        seed=501,
        start_frame_name="ltx_start.png",
    )

    expected_stage1 = (expected_dims[0] // 2, expected_dims[1] // 2)
    assert compiled.template_name == LTX_TEMPLATE_NAME
    assert compiled.model_signature.startswith(LTX_SIGNATURE_PREFIX)
    assert "LTXVAudioSynth" not in json.dumps(compiled.graph)
    assert compiled.resolved_params["stride"] == 32
    assert compiled.resolved_params["two_stage_hd"] is True
    assert (
        compiled.resolved_params["stage1_width"],
        compiled.resolved_params["stage1_height"],
    ) == expected_stage1
    assert (compiled.resolved_params["width"], compiled.resolved_params["height"]) == expected_dims
    assert compiled.resolved_params["stage1_width"] % 32 == 0
    assert compiled.resolved_params["stage1_height"] % 32 == 0
    assert compiled.resolved_params["width"] % 64 == 0
    assert compiled.resolved_params["height"] % 64 == 0
    assert (compiled.resolved_params["frame_count"] - 1) % 8 == 0
    assert compiled.resolved_params["steps"] == LTX_DISTILLED_STEPS
    assert compiled.resolved_params["cfg"] == LTX_DISTILLED_CFG
    assert compiled.resolved_params["stage1_sigmas"] == LTX_STAGE1_SIGMAS
    assert compiled.resolved_params["stage2_sigmas"] == LTX_STAGE2_SIGMAS
    assert compiled.graph["2"]["class_type"] == "LTXAVTextEncoderLoader"
    assert compiled.graph["2"]["inputs"]["text_encoder"] == LTX_TEXT_ENCODER_FILENAME

    if tier in {"tier_std_16g", "tier_pro_24g"}:
        assert compiled.graph["1"]["class_type"] == "CheckpointLoaderSimple"
        assert compiled.graph["1"]["inputs"]["ckpt_name"] == LTX_FP8_FILENAME
        assert compiled.graph["2"]["inputs"]["ckpt_name"] == LTX_FP8_FILENAME
        assert "18" not in compiled.graph
        assert LTX_FP8_MODEL_ID in compiled.required_model_ids
        assert LTX_TEXT_ENCODER_MODEL_ID in compiled.required_model_ids
        assert LTX_UPSCALER_MODEL_ID in compiled.required_model_ids
    else:
        assert compiled.graph["1"]["class_type"] == "UnetLoaderGGUF"
        assert compiled.graph["1"]["inputs"]["unet_name"] == LTX_GGUF_FILENAME
        assert compiled.graph["18"]["class_type"] == "VAELoader"
        assert compiled.graph["18"]["inputs"]["vae_name"] == LTX_VIDEO_VAE_FILENAME
        assert compiled.graph["2"]["inputs"]["ckpt_name"] == LTX_CONNECTORS_FILENAME
        assert compiled.graph["2"]["inputs"]["device"] == "cpu"
        assert LTX_GGUF_MODEL_ID in compiled.required_model_ids
        assert LTX_VIDEO_VAE_MODEL_ID in compiled.required_model_ids
        assert LTX_CONNECTORS_MODEL_ID in compiled.required_model_ids
        assert LTX_TEXT_ENCODER_MODEL_ID in compiled.required_model_ids
        assert LTX_UPSCALER_MODEL_ID in compiled.required_model_ids

    assert compiled.graph["19"]["class_type"] == "LTXVPreprocess"
    assert compiled.graph["19"]["inputs"]["image"] == ["4", 0]
    assert compiled.graph["19"]["inputs"]["img_compression"] == LTX_DEFAULT_IMG_COMPRESSION
    assert compiled.graph["20"]["class_type"] == "EmptyLTXVLatentVideo"
    assert compiled.graph["20"]["inputs"]["width"] == expected_stage1[0]
    assert compiled.graph["20"]["inputs"]["height"] == expected_stage1[1]
    assert compiled.graph["8"]["class_type"] == "LTXVImgToVideoInplace"
    assert compiled.graph["8"]["inputs"]["image"] == ["19", 0]
    assert compiled.graph["8"]["inputs"]["latent"] == ["20", 0]
    assert compiled.graph["23"]["class_type"] == "ManualSigmas"
    assert compiled.graph["23"]["inputs"]["sigmas"] == LTX_STAGE1_SIGMAS
    assert compiled.graph["9"]["class_type"] == "SamplerCustomAdvanced"
    assert compiled.graph["9"]["inputs"]["latent_image"] == ["8", 0]
    assert compiled.graph["25"]["class_type"] == "LatentUpscaleModelLoader"
    assert compiled.graph["25"]["inputs"]["model_name"] == LTX_UPSCALER_FILENAME
    assert compiled.graph["26"]["class_type"] == "LTXVLatentUpsampler"
    assert compiled.graph["26"]["inputs"]["samples"] == ["9", 0]
    assert compiled.graph["26"]["inputs"]["upscale_model"] == ["25", 0]
    assert compiled.graph["27"]["class_type"] == "LTXVImgToVideoInplace"
    assert compiled.graph["27"]["inputs"]["image"] == ["19", 0]
    assert compiled.graph["27"]["inputs"]["latent"] == ["26", 0]
    assert compiled.graph["31"]["class_type"] == "ManualSigmas"
    assert compiled.graph["31"]["inputs"]["sigmas"] == LTX_STAGE2_SIGMAS
    assert compiled.graph["33"]["class_type"] == "SamplerCustomAdvanced"
    assert compiled.graph["33"]["inputs"]["latent_image"] == ["27", 0]

    if expected_tiled:
        assert compiled.graph["10"]["class_type"] == "VAEDecodeTiled"
        assert compiled.graph["10"]["inputs"]["tile_size"] == TILED_DECODE_TILE_SIZE
    else:
        assert compiled.graph["10"]["class_type"] == "VAEDecode"
        assert "tile_size" not in compiled.graph["10"]["inputs"]
    assert compiled.graph["10"]["inputs"]["samples"] == ["33", 0]

    custom_dims = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": "ltx_i2v",
                "width": 701,
                "height": 413,
                "frame_count": 30,
            }
        ),
        preset=preset,
        tier=tier,
        seed=502,
        start_frame_name="ltx_start.png",
    )
    assert custom_dims.resolved_params["stage1_width"] % 32 == 0
    assert custom_dims.resolved_params["stage1_height"] % 32 == 0
    assert custom_dims.resolved_params["width"] == custom_dims.resolved_params["stage1_width"] * 2
    assert custom_dims.resolved_params["height"] == custom_dims.resolved_params["stage1_height"] * 2
    assert custom_dims.resolved_params["width"] % 64 == 0
    assert custom_dims.resolved_params["height"] % 64 == 0
    assert custom_dims.resolved_params["frame_count"] == 25


def test_compile_i2v_ltx_audio_toggle(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["orbit_cw_180"]

    with_audio = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="orbit_cw_180",
            params={"engine_backend": "ltx_i2v", "enable_audio": True, "duration_sec": 3},
        ),
        preset=preset,
        tier="tier_mid_12g",
        seed=777,
        start_frame_name="start.png",
    )
    without_audio = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="orbit_cw_180",
            params={"engine_backend": "ltx_i2v", "enable_audio": False, "duration_sec": 3},
        ),
        preset=preset,
        tier="tier_mid_12g",
        seed=777,
        start_frame_name="start.png",
    )

    assert with_audio.model_signature.startswith("ltx23:")
    assert without_audio.model_signature.startswith("ltx23:")
    assert "LTXVAudioSynth" not in json.dumps(with_audio.graph)
    assert "LTXVAudioSynth" not in json.dumps(without_audio.graph)
    assert with_audio.required_model_ids == [
        LTX_GGUF_MODEL_ID,
        LTX_VIDEO_VAE_MODEL_ID,
        LTX_CONNECTORS_MODEL_ID,
        LTX_TEXT_ENCODER_MODEL_ID,
        LTX_UPSCALER_MODEL_ID,
        LTX_AUDIO_VAE_MODEL_ID,
        LTX_CAMERA_LORA_MODEL_ID,
    ]
    assert without_audio.required_model_ids == [
        LTX_GGUF_MODEL_ID,
        LTX_VIDEO_VAE_MODEL_ID,
        LTX_CONNECTORS_MODEL_ID,
        LTX_TEXT_ENCODER_MODEL_ID,
        LTX_UPSCALER_MODEL_ID,
        LTX_CAMERA_LORA_MODEL_ID,
    ]
    assert with_audio.graph["35"]["class_type"] == "LoraLoaderModelOnly"
    assert with_audio.graph["35"]["inputs"]["lora_name"] == LTX_CAMERA_LORA_FILENAME
    assert with_audio.graph["24"]["inputs"]["model"] == ["35", 0]
    assert with_audio.graph["32"]["inputs"]["model"] == ["35", 0]
    assert without_audio.graph["24"]["inputs"]["model"] == ["35", 0]
    assert without_audio.graph["32"]["inputs"]["model"] == ["35", 0]

    assert with_audio.resolved_params["audio_mode"] == "ltx_native"
    assert with_audio.resolved_params["enable_audio"] is True
    assert with_audio.graph["3"]["class_type"] == "LTXVAudioVAELoader"
    assert with_audio.graph["3"]["inputs"]["ckpt_name"] == LTX_AUDIO_VAE_FILENAME
    assert with_audio.graph["14"]["class_type"] == "LTXVEmptyLatentAudio"
    assert with_audio.graph["14"]["inputs"]["frames_number"] == 49
    assert with_audio.graph["14"]["inputs"]["frame_rate"] == 16
    assert with_audio.graph["14"]["inputs"]["audio_vae"] == ["3", 0]
    assert with_audio.graph["15"]["class_type"] == "LTXVConcatAVLatent"
    assert with_audio.graph["15"]["inputs"]["video_latent"] == ["8", 0]
    assert with_audio.graph["15"]["inputs"]["audio_latent"] == ["14", 0]
    assert with_audio.graph["9"]["class_type"] == "SamplerCustomAdvanced"
    assert with_audio.graph["9"]["inputs"]["latent_image"] == ["15", 0]
    assert with_audio.graph["16"]["class_type"] == "LTXVSeparateAVLatent"
    assert with_audio.graph["16"]["inputs"]["av_latent"] == ["9", 0]
    assert with_audio.graph["25"]["class_type"] == "LatentUpscaleModelLoader"
    assert with_audio.graph["25"]["inputs"]["model_name"] == LTX_UPSCALER_FILENAME
    assert with_audio.graph["26"]["class_type"] == "LTXVLatentUpsampler"
    assert with_audio.graph["26"]["inputs"]["samples"] == ["16", 0]
    assert with_audio.graph["27"]["class_type"] == "LTXVImgToVideoInplace"
    assert with_audio.graph["27"]["inputs"]["latent"] == ["26", 0]
    assert with_audio.graph["28"]["class_type"] == "LTXVConcatAVLatent"
    assert with_audio.graph["28"]["inputs"]["video_latent"] == ["27", 0]
    assert with_audio.graph["28"]["inputs"]["audio_latent"] == ["16", 1]
    assert with_audio.graph["33"]["class_type"] == "SamplerCustomAdvanced"
    assert with_audio.graph["33"]["inputs"]["latent_image"] == ["28", 0]
    assert with_audio.graph["34"]["class_type"] == "LTXVSeparateAVLatent"
    assert with_audio.graph["34"]["inputs"]["av_latent"] == ["33", 0]
    assert with_audio.graph["10"]["inputs"]["samples"] == ["34", 0]
    assert with_audio.graph["17"]["class_type"] == "LTXVAudioVAEDecode"
    assert with_audio.graph["17"]["inputs"]["samples"] == ["34", 1]
    assert with_audio.graph["17"]["inputs"]["audio_vae"] == ["3", 0]
    assert with_audio.graph["11"]["inputs"]["audio"] == ["17", 0]

    assert without_audio.resolved_params["audio_mode"] == "off"
    assert without_audio.resolved_params["enable_audio"] is False
    for audio_node_id in ("3", "14", "15", "16", "17", "28", "34"):
        assert audio_node_id not in without_audio.graph
    assert without_audio.graph["9"]["class_type"] == "SamplerCustomAdvanced"
    assert without_audio.graph["9"]["inputs"]["latent_image"] == ["8", 0]
    assert without_audio.graph["26"]["inputs"]["samples"] == ["9", 0]
    assert without_audio.graph["33"]["class_type"] == "SamplerCustomAdvanced"
    assert without_audio.graph["33"]["inputs"]["latent_image"] == ["27", 0]
    assert without_audio.graph["10"]["inputs"]["samples"] == ["33", 0]
    assert "audio" not in without_audio.graph["11"]["inputs"]

    assert with_audio.model_signature != without_audio.model_signature
    assert with_audio.workflow_hash != without_audio.workflow_hash

    without_camera_lora = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="orbit_cw_180",
            params={"engine_backend": "ltx_i2v", "enable_audio": False, "duration_sec": 3},
        ),
        preset=preset,
        tier="tier_mid_12g",
        seed=777,
        start_frame_name="start.png",
        use_ltx_camera_lora=False,
    )
    assert "35" not in without_camera_lora.graph
    assert without_camera_lora.graph["24"]["inputs"]["model"] == ["1", 0]
    assert without_camera_lora.graph["32"]["inputs"]["model"] == ["1", 0]
    assert without_camera_lora.resolved_params["ltx_camera_lora_applied"] is False
    assert without_camera_lora.required_model_ids == [
        LTX_GGUF_MODEL_ID,
        LTX_VIDEO_VAE_MODEL_ID,
        LTX_CONNECTORS_MODEL_ID,
        LTX_TEXT_ENCODER_MODEL_ID,
        LTX_UPSCALER_MODEL_ID,
    ]


@pytest.mark.parametrize(
    ("tier", "expected_tiled"),
    [
        ("tier_low_8g", True),
        ("tier_mid_12g", True),
        ("tier_std_16g", True),
        ("tier_pro_24g", False),
    ],
)
def test_compile_i2v_uni3c_3dcam_trajectory_models_and_tiled_vae(
    repo_root: Path,
    tier: HardwareTierId,
    expected_tiled: bool,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["crane_up_reveal"]
    custom_keyframes = [
        {
            "t": 0.0,
            "position": [0.0, 0.0, 3.0],
            "rotation_deg": [0.0, -20.0, 0.0],
            "fov_deg": 42.0,
        },
        {
            "t": 0.5,
            "position": [1.0, 1.2, 2.5],
            "rotation_deg": [-10.0, 0.0, 0.0],
            "fov_deg": 38.0,
        },
        {
            "t": 1.0,
            "position": [0.0, 2.2, 2.0],
            "rotation_deg": [-22.0, 18.0, 0.0],
            "fov_deg": 35.0,
        },
    ]

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="crane_up_reveal",
            params={
                "engine_backend": "uni3c_3dcam",
                "duration_sec": 3,
                "fps": 16,
                "camera_trajectory": custom_keyframes,
            },
        ),
        preset=preset,
        tier=tier,
        seed=888,
        start_frame_name="scene_start.png",
    )

    assert compiled.template_name == UNI3C_TEMPLATE_NAME
    assert compiled.model_signature.startswith(UNI3C_SIGNATURE_PREFIX)
    assert UNI3C_MODEL_ID in compiled.required_model_ids
    assert compiled.resolved_params["engine_backend"] == "uni3c_3dcam"
    assert compiled.resolved_params["frame_count"] == 49
    assert compiled.resolved_params["trajectory_frames"] == 49

    assert compiled.graph["5"]["class_type"] == "Uni3CModelLoader"
    assert compiled.graph["5"]["inputs"]["controlnet_name"] == UNI3C_MODEL_FILENAME
    traj_node = compiled.graph["6"]
    assert traj_node["class_type"] == "Uni3CCameraTrajectory"
    assert traj_node["inputs"]["frame_count"] == 49
    assert abs(traj_node["inputs"]["fov_deg"] - 42.0) < 1e-4

    parsed_traj = json.loads(traj_node["inputs"]["trajectory_json"])
    assert len(parsed_traj) == 49
    for entry in parsed_traj:
        _assert_orthonormal_so3(entry["extrinsic_4x4"])
    assert abs(parsed_traj[0]["extrinsic_4x4"][2][3] - 3.0) < 1e-4
    assert abs(parsed_traj[-1]["extrinsic_4x4"][1][3] - 2.2) < 1e-4

    assert compiled.graph["11"]["class_type"] == "Uni3CApplyControl"
    assert compiled.graph["11"]["inputs"]["uni3c_controlnet"] == ["5", 0]
    assert compiled.graph["11"]["inputs"]["camera_trajectory"] == ["6", 0]
    assert compiled.graph["12"]["inputs"]["model"] == ["11", 0]

    decode_node = compiled.graph["13"]
    assert compiled.resolved_params["tiled_vae_decode"] is expected_tiled
    if expected_tiled:
        assert decode_node["class_type"] == "VAEDecodeTiled"
        assert decode_node["inputs"]["tile_size"] == TILED_DECODE_TILE_SIZE
        assert decode_node["inputs"]["overlap"] == TILED_DECODE_OVERLAP
        assert decode_node["inputs"]["temporal_size"] == TILED_DECODE_TEMPORAL_SIZE
        assert decode_node["inputs"]["temporal_overlap"] == TILED_DECODE_TEMPORAL_OVERLAP
    else:
        assert decode_node["class_type"] == "VAEDecode"
        assert "tile_size" not in decode_node["inputs"]


def test_compile_i2v_recammaster_v2v_injection_and_validation(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["orbit_cw_180"]
    keyframes = [
        {
            "t": 0.0,
            "position": [-1.2, 0.0, 2.8],
            "rotation_deg": [0.0, -25.0, 0.0],
            "fov_deg": 40.0,
        },
        {
            "t": 1.0,
            "position": [1.2, 0.4, 2.2],
            "rotation_deg": [-5.0, 25.0, 0.0],
            "fov_deg": 36.0,
        },
    ]

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="orbit_cw_180",
            params={
                "engine_backend": "recammaster_v2v",
                "duration_sec": 3,
                "fps": 16,
                "camera_trajectory": keyframes,
            },
        ),
        preset=preset,
        tier="tier_mid_12g",
        seed=909,
        start_frame_name=None,
        source_video_filename="source_take_01.mp4",
    )

    assert compiled.template_name == RECAMMASTER_TEMPLATE_NAME
    assert compiled.model_signature.startswith(RECAMMASTER_SIGNATURE_PREFIX)
    assert RECAMMASTER_MODEL_ID in compiled.required_model_ids
    assert RECAMMASTER_VAE_MODEL_ID in compiled.required_model_ids
    assert compiled.resolved_params["engine_backend"] == "recammaster_v2v"
    assert compiled.resolved_params["source_video_filename"] == "source_take_01.mp4"
    assert compiled.resolved_params["trajectory_frames"] == 49

    assert compiled.graph["1"]["class_type"] == "ReCamMasterLoader"
    assert compiled.graph["1"]["inputs"]["model_name"] == RECAMMASTER_MODEL_FILENAME
    assert compiled.graph["4"]["class_type"] == "VHS_LoadVideo"
    assert compiled.graph["4"]["inputs"]["video"] == "source_take_01.mp4"
    assert compiled.graph["4"]["inputs"]["frame_load_cap"] == 49
    assert compiled.graph["5"]["class_type"] == "VAEEncode"
    assert compiled.graph["5"]["inputs"]["pixels"] == ["4", 0]

    traj_node = compiled.graph["6"]
    assert traj_node["class_type"] == "ReCamMasterTrajectory"
    assert traj_node["inputs"]["model"] == ["1", 0]
    assert traj_node["inputs"]["source_latent"] == ["5", 0]
    parsed_traj = json.loads(traj_node["inputs"]["trajectory_json"])
    assert len(parsed_traj) == 49
    for entry in parsed_traj:
        _assert_orthonormal_so3(entry["extrinsic_4x4"])
    assert abs(parsed_traj[0]["extrinsic_4x4"][0][3] - (-1.2)) < 1e-4
    assert abs(parsed_traj[-1]["extrinsic_4x4"][0][3] - 1.2) < 1e-4

    assert compiled.graph["10"]["class_type"] == "VAEDecodeTiled"

    pro_compiled = compiler.compile_i2v(
        shot=_make_shot(params={"engine_backend": "recammaster_v2v", "duration_sec": 3, "fps": 16}),
        preset=preset,
        tier="tier_pro_24g",
        seed=909,
        start_frame_name=None,
        source_video_filename="source_take_01.mp4",
    )
    assert pro_compiled.graph["10"]["class_type"] == "VAEDecode"

    with pytest.raises(RequestValidationError):
        compiler.compile_i2v(
            shot=_make_shot(params={"engine_backend": "recammaster_v2v"}),
            preset=preset,
            tier="tier_mid_12g",
            seed=909,
            start_frame_name=None,
            source_video_filename=None,
        )

    for bad_video in (
        "",
        "   ",
        "../escape.mp4",
        "nested/video.mp4",
        "nested\\video.mp4",
        "C:video.mp4",
        "clip\x00.mp4",
    ):
        with pytest.raises(RequestValidationError):
            compiler.compile_i2v(
                shot=_make_shot(params={"engine_backend": "recammaster_v2v"}),
                preset=preset,
                tier="tier_mid_12g",
                seed=909,
                start_frame_name=None,
                source_video_filename=bad_video,
            )


@pytest.mark.parametrize(
    ("backend", "decode_node_id", "combine_node_id", "source_video"),
    [
        ("wan22_i2v", "12", "13", None),
        ("ltx_i2v", "10", "11", None),
        ("uni3c_3dcam", "13", "14", None),
        ("recammaster_v2v", "10", "11", "source.mp4"),
    ],
)
def test_compile_i2v_universal_post_render_node_injection(
    repo_root: Path,
    backend: str,
    decode_node_id: str,
    combine_node_id: str,
    source_video: str | None,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    base = compiler.compile_i2v(
        shot=_make_shot(params={"engine_backend": backend, "duration_sec": 3, "fps": 16}),
        preset=preset,
        tier="tier_mid_12g",
        seed=1001,
        start_frame_name="start.png" if source_video is None else None,
        source_video_filename=source_video,
    )
    assert REALESRGAN_MODEL_ID not in base.required_model_ids
    assert RIFE_MODEL_ID not in base.required_model_ids
    assert base.graph[combine_node_id]["inputs"]["images"] == [decode_node_id, 0]
    assert base.graph[combine_node_id]["inputs"]["frame_rate"] == 16

    upscaled = compiler.compile_i2v(
        shot=_make_shot(
            params={"engine_backend": backend, "duration_sec": 3, "fps": 16, "upscale_2x": True}
        ),
        preset=preset,
        tier="tier_mid_12g",
        seed=1001,
        start_frame_name="start.png" if source_video is None else None,
        source_video_filename=source_video,
    )
    assert REALESRGAN_MODEL_ID in upscaled.required_model_ids
    assert RIFE_MODEL_ID not in upscaled.required_model_ids
    assert upscaled.graph["40"]["class_type"] == "UpscaleModelLoader"
    assert upscaled.graph["40"]["inputs"]["model_name"] == REALESRGAN_MODEL_FILENAME
    assert upscaled.graph["41"]["class_type"] == "ImageUpscaleWithModel"
    assert upscaled.graph["41"]["inputs"]["upscale_model"] == ["40", 0]
    assert upscaled.graph["41"]["inputs"]["image"] == [decode_node_id, 0]
    assert upscaled.graph["42"]["class_type"] == "ImageScaleBy"
    assert upscaled.graph["42"]["inputs"]["image"] == ["41", 0]
    assert upscaled.graph["42"]["inputs"]["upscale_method"] == "lanczos"
    assert upscaled.graph["42"]["inputs"]["scale_by"] == 0.5
    assert "43" not in upscaled.graph
    assert upscaled.graph[combine_node_id]["inputs"]["images"] == ["42", 0]
    assert upscaled.graph[combine_node_id]["inputs"]["frame_rate"] == 16
    assert upscaled.resolved_params["output_width"] == upscaled.resolved_params["width"] * 2
    assert upscaled.resolved_params["output_height"] == upscaled.resolved_params["height"] * 2

    interpolated = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": backend,
                "duration_sec": 3,
                "fps": 16,
                "interpolate_fps": 48,
            }
        ),
        preset=preset,
        tier="tier_mid_12g",
        seed=1001,
        start_frame_name="start.png" if source_video is None else None,
        source_video_filename=source_video,
    )
    assert RIFE_MODEL_ID in interpolated.required_model_ids
    assert REALESRGAN_MODEL_ID not in interpolated.required_model_ids
    assert "40" not in interpolated.graph
    assert interpolated.graph["43"]["class_type"] == "RIFE VFI"
    assert interpolated.graph["43"]["inputs"]["ckpt_name"] == RIFE_MODEL_FILENAME
    assert interpolated.graph["43"]["inputs"]["frames"] == [decode_node_id, 0]
    assert interpolated.graph["43"]["inputs"]["multiplier"] == 3
    assert interpolated.graph[combine_node_id]["inputs"]["images"] == ["43", 0]
    assert interpolated.graph[combine_node_id]["inputs"]["frame_rate"] == 48
    assert interpolated.resolved_params["output_fps"] == 48

    both = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": backend,
                "duration_sec": 3,
                "fps": 16,
                "upscale_2x": True,
                "interpolate_fps": 48,
            }
        ),
        preset=preset,
        tier="tier_mid_12g",
        seed=1001,
        start_frame_name="start.png" if source_video is None else None,
        source_video_filename=source_video,
    )
    assert REALESRGAN_MODEL_ID in both.required_model_ids
    assert RIFE_MODEL_ID in both.required_model_ids
    assert both.graph["41"]["inputs"]["image"] == [decode_node_id, 0]
    assert both.graph["43"]["inputs"]["frames"] == ["42", 0]
    assert both.graph[combine_node_id]["inputs"]["images"] == ["43", 0]
    assert both.graph[combine_node_id]["inputs"]["frame_rate"] == 48
    assert "upscale_2x" in both.model_signature
    assert "rife_48fps" in both.model_signature
    assert both.model_signature != base.model_signature

    clean_nodes = {k: v for k, v in both.graph.items() if not k.startswith("_")}
    expected_hash = hashlib.sha256(
        json.dumps(clean_nodes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert both.workflow_hash == expected_hash

    with pytest.raises(RequestValidationError):
        compiler.compile_i2v(
            shot=_make_shot(params={"engine_backend": backend, "interpolate_fps": 33}),
            preset=preset,
            tier="tier_mid_12g",
            seed=1001,
            start_frame_name="start.png" if source_video is None else None,
            source_video_filename=source_video,
        )


async def test_apply_post_render_enhancements_upscale_fps_no_fake_audio_faststart_and_non_black(
    tmp_path: Path,
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    src_mp4 = await _generate_synthetic_h264_clip(
        tmp_path / "src_416x240_16fps.mp4",
        source_filter="testsrc2=size=416x240:rate=16",
        duration_sec=1.0,
        with_audio=False,
    )
    out_dir = tmp_path / "enhanced"
    dest_mp4 = out_dir / "enhanced_832x480_48fps_silent.mp4"

    result_path = await apply_post_render_enhancements(
        src_mp4,
        dest_mp4,
        upscale_2x=True,
        interpolate_fps=48,
        enable_audio=True,
    )
    assert result_path == dest_mp4
    assert await asyncio.to_thread(dest_mp4.is_file)
    assert [p.name for p in await asyncio.to_thread(lambda: list(out_dir.iterdir()))] == [
        dest_mp4.name
    ]

    probe = await asyncio.to_thread(ffprobe_inspect, dest_mp4)
    video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]

    assert len(video_streams) == 1
    assert video_streams[0]["codec_name"] == "h264"
    assert video_streams[0]["pix_fmt"] == "yuv420p"
    assert int(video_streams[0]["width"]) == 832
    assert int(video_streams[0]["height"]) == 480
    assert abs(_parse_ffprobe_rate(str(video_streams[0]["avg_frame_rate"])) - 48.0) < 0.1

    # Never fabricate a synthetic 220 Hz sine wave when the source video has no audio track.
    assert audio_streams == []
    audio_vol = await detect_audio_volume(dest_mp4)
    assert audio_vol["has_audio"] is False
    assert audio_vol["audible"] is False
    assert audio_vol["mean_volume_db"] is None

    probed = await probe_media(dest_mp4)
    assert probed["width"] == 832
    assert probed["height"] == 480
    assert probed["fps"] == 48.0
    assert probed["codec_name"] == "h264"

    codec_check = await validate_video_codec(dest_mp4)
    assert codec_check["valid"] is True

    luma_info = await verify_video_non_black(dest_mp4)
    assert luma_info["non_black"] is True
    assert luma_info["mean_luma"] >= 4.0

    boxes = await asyncio.to_thread(_parse_top_level_mp4_boxes, dest_mp4)
    offsets = {box_type: offset for box_type, offset in boxes}
    assert "moov" in offsets and "mdat" in offsets
    assert offsets["moov"] < offsets["mdat"]


async def test_apply_post_render_enhancements_existing_audio_passthrough_and_errors(
    tmp_path: Path,
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    src_with_audio = await _generate_synthetic_h264_clip(
        tmp_path / "src_audio.mp4",
        source_filter="smptebars=size=416x240:rate=16",
        duration_sec=1.0,
        with_audio=True,
    )

    dest_24fps = tmp_path / "kept_audio_24fps.mp4"
    await apply_post_render_enhancements(
        src_with_audio,
        dest_24fps,
        upscale_2x=False,
        interpolate_fps=24,
        enable_audio=True,
    )
    probe = await asyncio.to_thread(ffprobe_inspect, dest_24fps)
    video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
    assert int(video_streams[0]["width"]) == 416
    assert int(video_streams[0]["height"]) == 240
    assert abs(_parse_ffprobe_rate(str(video_streams[0]["avg_frame_rate"])) - 24.0) < 0.1
    assert len(audio_streams) == 1
    assert audio_streams[0]["codec_name"] == "aac"
    assert int(audio_streams[0]["channels"]) == 2
    preserved_vol = await detect_audio_volume(dest_24fps)
    assert preserved_vol["has_audio"] is True
    assert preserved_vol["audible"] is True
    assert preserved_vol["mean_volume_db"] is not None
    assert preserved_vol["mean_volume_db"] > -60.0

    for bad_fps in (33, -1, 120, True):
        with pytest.raises(RigSlateError) as exc_info:
            await apply_post_render_enhancements(
                src_with_audio,
                tmp_path / f"invalid_{bad_fps}.mp4",
                interpolate_fps=bad_fps,  # type: ignore[arg-type]
            )
        assert exc_info.value.error_code == "MEDIA_PIPELINE_ERROR"
        assert exc_info.value.status_code == 400

    with pytest.raises(RigSlateError) as missing_exc:
        await apply_post_render_enhancements(
            tmp_path / "nonexistent_source.mp4",
            tmp_path / "never_written.mp4",
            upscale_2x=True,
        )
    assert missing_exc.value.error_code == "MEDIA_PIPELINE_ERROR"
    assert missing_exc.value.status_code == 400
