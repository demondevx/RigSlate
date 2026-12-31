"""Unit tests for ComfyUI workflow compiler v1 and the FFmpeg media pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from rigslate_server.compiler.workflow_compiler import (
    DISTILL_CFG_SCALE,
    FP8_TEMPLATE_NAME,
    GGUF_TEMPLATE_NAME,
    QUALITY_CFG_SCALE,
    TILED_DECODE_OVERLAP,
    TILED_DECODE_TEMPORAL_OVERLAP,
    TILED_DECODE_TEMPORAL_SIZE,
    TILED_DECODE_TILE_SIZE,
    WAN21_CLIP_FILENAME,
    WAN21_CLIP_MODEL_ID,
    WAN21_CLIP_VISION_FILENAME,
    WAN21_CLIP_VISION_MODEL_ID,
    WAN21_DISTILL_CFG,
    WAN21_DISTILL_FILENAME,
    WAN21_DISTILL_MODEL_ID,
    WAN21_DISTILL_STEPS,
    WAN21_HIGH_STEPS,
    WAN21_MODEL_FILENAME,
    WAN21_MODEL_ID,
    WAN21_SHIFT,
    WAN21_SIGNATURE_PREFIX,
    WAN21_TEMPLATE_NAME,
    WAN21_VAE_FILENAME,
    WAN21_VAE_MODEL_ID,
    WAN22_MOE_DISTILL_CFG,
    WAN22_MOE_QUALITY_CFG,
    WAN22_SHIFT,
    WorkflowCompiler,
    compute_oom_fallback,
)
from rigslate_server.errors import RequestValidationError, RigSlateError
from rigslate_server.media.ffmpeg import (
    crop_and_align_image,
    export_png_sequence,
    find_ffmpeg,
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
    prompt: str = "Rain-slicked Tokyo intersection at blue hour",
    negative_prompt: str = "ghosting, flicker",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "shot_m2_unit",
        "preset_id": preset_id,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "params": dict(params or {}),
    }


async def _generate_synthetic_mp4(
    dest_mp4: Path,
    *,
    source_filter: str,
    duration_sec: float = 0.75,
) -> Path:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH for media pipeline tests"
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        source_filter,
        "-t",
        f"{duration_sec:.2f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest_mp4),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    assert proc.returncode == 0, f"ffmpeg synthetic clip failed: {stderr.decode(errors='replace')}"
    assert await asyncio.to_thread(dest_mp4.is_file)
    return dest_mp4


def test_validate_template_accepts_fp8_and_gguf_and_rejects_broken_graphs(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    workflows_dir = repo_root / "engine" / "workflows"
    assert WorkflowCompiler.validate_template(workflows_dir / FP8_TEMPLATE_NAME) == []
    assert WorkflowCompiler.validate_template(workflows_dir / GGUF_TEMPLATE_NAME) == []
    assert WorkflowCompiler.validate_template(workflows_dir / WAN21_TEMPLATE_NAME) == []

    missing_errors = WorkflowCompiler.validate_template(tmp_path / "missing.json")
    assert len(missing_errors) == 1

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert len(WorkflowCompiler.validate_template(bad_json)) == 1

    broken_graph = tmp_path / "broken.json"
    broken_graph.write_text(
        json.dumps(
            {
                "1": {"class_type": "", "inputs": {"model": ["999", 0]}},
                "2": {"class_type": "VAEDecode", "inputs": "not-a-dict"},
            }
        ),
        encoding="utf-8",
    )
    errors = WorkflowCompiler.validate_template(broken_graph)
    assert len(errors) == 3
    assert any("class_type" in msg for msg in errors)
    assert any("999" in msg for msg in errors)
    assert any("inputs" in msg for msg in errors)


@pytest.mark.parametrize(
    (
        "tier",
        "expected_template",
        "expected_loader_class",
        "expected_dims",
        "expected_tiled_decode",
        "expected_clip_device",
    ),
    [
        ("tier_low_8g", GGUF_TEMPLATE_NAME, "UnetLoaderGGUF", (832, 480), True, "cpu"),
        ("tier_mid_12g", GGUF_TEMPLATE_NAME, "UnetLoaderGGUF", (832, 480), True, "cpu"),
        ("tier_std_16g", FP8_TEMPLATE_NAME, "UNETLoader", (1280, 720), True, "cpu"),
        ("tier_pro_24g", FP8_TEMPLATE_NAME, "UNETLoader", (1280, 720), False, "default"),
    ],
)
def test_compiler_compiles_dolly_push_in_across_all_four_tiers(
    repo_root: Path,
    tier: HardwareTierId,
    expected_template: str,
    expected_loader_class: str,
    expected_dims: tuple[int, int],
    expected_tiled_decode: bool,
    expected_clip_device: str,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    dolly_preset = _load_presets_by_id(repo_root)["dolly_push_in"]
    shot = _make_shot(
        preset_id="dolly_push_in",
        params={"aspect_ratio": "16:9", "duration_sec": 5, "fps": 16, "quality_mode": "fast_draft"},
    )

    compiled = compiler.compile_i2v(
        shot=shot,
        preset=dolly_preset,
        tier=tier,
        seed=4242,
        start_frame_name="keyframe_01.png",
    )

    assert compiled.template_name == expected_template
    assert compiled.graph["1"]["class_type"] == expected_loader_class
    if expected_loader_class == "UNETLoader":
        assert compiled.graph["1"]["inputs"]["weight_dtype"] == "default"
    else:
        assert "weight_dtype" not in compiled.graph["1"]["inputs"]

    assert compiled.graph["2"]["class_type"] == "CLIPLoader"
    assert compiled.graph["2"]["inputs"]["device"] == expected_clip_device
    assert compiled.graph["7"]["class_type"] == "LoadImage"
    assert compiled.graph["7"]["inputs"]["image"] == "keyframe_01.png"
    assert compiled.graph["10"]["inputs"]["start_image"] == ["7", 0]

    assert compiled.graph["21"]["class_type"] == "ModelSamplingSD3"
    assert compiled.graph["21"]["inputs"]["model"] == ["6", 0]
    assert compiled.graph["21"]["inputs"]["shift"] == WAN22_SHIFT
    assert compiled.graph["11"]["class_type"] == "KSamplerAdvanced"
    assert compiled.graph["11"]["inputs"]["model"] == ["21", 0]

    if tier == "tier_low_8g":
        assert compiled.resolved_params["dual_expert_moe"] is False
        assert compiled.resolved_params["moe_split_step"] is None
        for moe_node_id in ("22", "23", "24", "25"):
            assert moe_node_id not in compiled.graph
        assert compiled.graph["11"]["inputs"]["cfg"] == DISTILL_CFG_SCALE
        assert compiled.graph["11"]["inputs"]["return_with_leftover_noise"] == "disable"
        assert compiled.graph["12"]["inputs"]["samples"] == ["11", 0]
    else:
        assert compiled.resolved_params["dual_expert_moe"] is True
        assert compiled.resolved_params["moe_split_step"] == 4
        assert compiled.graph["22"]["class_type"] == expected_loader_class
        assert compiled.graph["23"]["class_type"] == "LoraLoaderModelOnly"
        assert compiled.graph["23"]["inputs"]["model"] == ["22", 0]
        assert compiled.graph["24"]["class_type"] == "ModelSamplingSD3"
        assert compiled.graph["24"]["inputs"]["model"] == ["23", 0]
        assert compiled.graph["24"]["inputs"]["shift"] == WAN22_SHIFT
        assert compiled.graph["11"]["inputs"]["add_noise"] == "enable"
        assert compiled.graph["11"]["inputs"]["start_at_step"] == 0
        assert compiled.graph["11"]["inputs"]["end_at_step"] == 4
        assert compiled.graph["11"]["inputs"]["return_with_leftover_noise"] == "enable"
        assert compiled.graph["11"]["inputs"]["cfg"] == WAN22_MOE_DISTILL_CFG
        assert compiled.graph["25"]["class_type"] == "KSamplerAdvanced"
        assert compiled.graph["25"]["inputs"]["model"] == ["24", 0]
        assert compiled.graph["25"]["inputs"]["add_noise"] == "disable"
        assert compiled.graph["25"]["inputs"]["latent_image"] == ["11", 0]
        assert compiled.graph["25"]["inputs"]["start_at_step"] == 4
        assert compiled.graph["25"]["inputs"]["end_at_step"] == 8
        assert compiled.graph["25"]["inputs"]["return_with_leftover_noise"] == "disable"
        assert compiled.graph["25"]["inputs"]["cfg"] == WAN22_MOE_DISTILL_CFG
        assert compiled.graph["12"]["inputs"]["samples"] == ["25", 0]
        assert "wan_lightx2v_lightning_low_noise_lora" in compiled.required_model_ids

    width = compiled.resolved_params["width"]
    height = compiled.resolved_params["height"]
    assert (width, height) == expected_dims
    assert width % 16 == 0
    assert height % 16 == 0
    assert compiled.graph["10"]["inputs"]["width"] == width
    assert compiled.graph["10"]["inputs"]["height"] == height

    # 5s at 16 fps yields 81 (4*20+1) Wan frames.
    assert compiled.resolved_params["frame_count"] == 81
    assert compiled.graph["10"]["inputs"]["length"] == 81
    assert (compiled.resolved_params["frame_count"] - 1) % 4 == 0

    # Decode-only tiled VAE below 24 GB; untiled VAEDecode on 24 GB+; encode always untiled.
    assert compiled.resolved_params["tiled_vae_encode"] is False
    assert "tiled_encode" not in compiled.graph["10"]["inputs"]
    assert compiled.graph["_meta"]["tiled_vae_encode"] is False
    assert compiled.resolved_params["tiled_vae_decode"] is expected_tiled_decode
    assert compiled.graph["_meta"]["tiled_vae_decode"] is expected_tiled_decode
    if expected_tiled_decode:
        assert compiled.graph["12"]["class_type"] == "VAEDecodeTiled"
        assert compiled.graph["12"]["inputs"]["tile_size"] == TILED_DECODE_TILE_SIZE
        assert compiled.graph["12"]["inputs"]["overlap"] == TILED_DECODE_OVERLAP
        assert compiled.graph["12"]["inputs"]["temporal_size"] == TILED_DECODE_TEMPORAL_SIZE
        assert compiled.graph["12"]["inputs"]["temporal_overlap"] == TILED_DECODE_TEMPORAL_OVERLAP
    else:
        assert compiled.graph["12"]["class_type"] == "VAEDecode"
        assert "tile_size" not in compiled.graph["12"]["inputs"]

    assert compiled.graph["6"]["inputs"]["lora_name"] == "wan_cam_dolly_in_v1.safetensors"
    assert "wan_cam_dolly_in_v1" in compiled.required_model_ids


@pytest.mark.parametrize(
    ("tier", "expected_dims", "expected_tiled_decode", "expected_clip_device"),
    [
        ("tier_mid_12g", (832, 480), True, "cpu"),
        ("tier_std_16g", (1280, 720), True, "cpu"),
        ("tier_pro_24g", (1280, 720), False, "default"),
    ],
)
def test_compiler_compiles_wan21_i2v_with_clip_vision_shift_lora_and_untiled_encode(
    repo_root: Path,
    tier: HardwareTierId,
    expected_dims: tuple[int, int],
    expected_tiled_decode: bool,
    expected_clip_device: str,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    dolly_preset = _load_presets_by_id(repo_root)["dolly_push_in"]
    shot = _make_shot(
        preset_id="dolly_push_in",
        params={
            "engine_backend": "wan21_i2v",
            "aspect_ratio": "16:9",
            "duration_sec": 5,
            "fps": 16,
            "quality_mode": "fast_draft",
        },
    )

    compiled = compiler.compile_i2v(
        shot=shot,
        preset=dolly_preset,
        tier=tier,
        seed=5150,
        start_frame_name="keyframe_wan21.png",
    )

    assert compiled.template_name == WAN21_TEMPLATE_NAME
    assert compiled.resolved_params["engine_backend"] == "wan21_i2v"
    assert compiled.model_signature.startswith(WAN21_SIGNATURE_PREFIX)

    assert compiled.graph["1"]["class_type"] == "UNETLoader"
    assert compiled.graph["1"]["inputs"]["unet_name"] == WAN21_MODEL_FILENAME
    assert compiled.graph["1"]["inputs"]["weight_dtype"] == "default"

    assert compiled.graph["2"]["class_type"] == "CLIPLoader"
    assert compiled.graph["2"]["inputs"]["clip_name"] == WAN21_CLIP_FILENAME
    assert compiled.graph["2"]["inputs"]["type"] == "wan"
    assert compiled.graph["2"]["inputs"]["device"] == expected_clip_device

    assert compiled.graph["3"]["class_type"] == "VAELoader"
    assert compiled.graph["3"]["inputs"]["vae_name"] == WAN21_VAE_FILENAME

    assert compiled.graph["4"]["class_type"] == "CLIPVisionLoader"
    assert compiled.graph["4"]["inputs"]["clip_name"] == WAN21_CLIP_VISION_FILENAME

    assert compiled.graph["5"]["class_type"] == "LoraLoaderModelOnly"
    assert compiled.graph["5"]["inputs"]["model"] == ["1", 0]
    assert compiled.graph["5"]["inputs"]["lora_name"] == WAN21_DISTILL_FILENAME

    assert compiled.graph["6"]["class_type"] == "LoraLoaderModelOnly"
    assert compiled.graph["6"]["inputs"]["model"] == ["5", 0]
    assert compiled.graph["6"]["inputs"]["lora_name"] == "wan_cam_dolly_in_v1.safetensors"

    assert compiled.graph["14"]["class_type"] == "ModelSamplingSD3"
    assert compiled.graph["14"]["inputs"]["model"] == ["6", 0]
    assert compiled.graph["14"]["inputs"]["shift"] == WAN21_SHIFT

    assert compiled.graph["7"]["class_type"] == "LoadImage"
    assert compiled.graph["7"]["inputs"]["image"] == "keyframe_wan21.png"

    assert compiled.graph["15"]["class_type"] == "CLIPVisionEncode"
    assert compiled.graph["15"]["inputs"]["clip_vision"] == ["4", 0]
    assert compiled.graph["15"]["inputs"]["image"] == ["7", 0]
    assert compiled.graph["15"]["inputs"]["crop"] == "center"

    node_10 = compiled.graph["10"]
    assert node_10["class_type"] == "WanImageToVideo"
    assert node_10["inputs"]["clip_vision_output"] == ["15", 0]
    assert node_10["inputs"]["start_image"] == ["7", 0]
    assert (node_10["inputs"]["width"], node_10["inputs"]["height"]) == expected_dims
    assert node_10["inputs"]["length"] == 81
    assert "tiled_encode" not in node_10["inputs"]

    assert compiled.resolved_params["tiled_vae_encode"] is False
    assert compiled.graph["_meta"]["tiled_vae_encode"] is False
    assert compiled.resolved_params["tiled_vae_decode"] is expected_tiled_decode

    assert compiled.graph["11"]["class_type"] == "KSampler"
    assert compiled.graph["11"]["inputs"]["model"] == ["14", 0]
    assert compiled.graph["11"]["inputs"]["steps"] == WAN21_DISTILL_STEPS
    assert compiled.graph["11"]["inputs"]["cfg"] == WAN21_DISTILL_CFG

    expected_decode_class = "VAEDecodeTiled" if expected_tiled_decode else "VAEDecode"
    assert compiled.graph["12"]["class_type"] == expected_decode_class

    assert WAN21_MODEL_ID in compiled.required_model_ids
    assert WAN21_CLIP_MODEL_ID in compiled.required_model_ids
    assert WAN21_VAE_MODEL_ID in compiled.required_model_ids
    assert WAN21_CLIP_VISION_MODEL_ID in compiled.required_model_ids
    assert WAN21_DISTILL_MODEL_ID in compiled.required_model_ids
    assert "wan_cam_dolly_in_v1" in compiled.required_model_ids


def test_compiler_wan21_i2v_high_quality_and_no_start_frame(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    dolly_preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="dolly_push_in",
            params={
                "engine_backend": "wan21_i2v",
                "aspect_ratio": "16:9",
                "duration_sec": 3,
                "fps": 16,
                "quality_mode": "high",
            },
        ),
        preset=dolly_preset,
        tier="tier_pro_24g",
        seed=888,
        start_frame_name=None,
    )

    assert compiled.template_name == WAN21_TEMPLATE_NAME
    assert compiled.resolved_params["use_distill_lora"] is False
    assert "5" not in compiled.graph
    assert compiled.graph["6"]["class_type"] == "LoraLoaderModelOnly"
    assert compiled.graph["6"]["inputs"]["model"] == ["1", 0]
    assert compiled.graph["14"]["class_type"] == "ModelSamplingSD3"
    assert compiled.graph["14"]["inputs"]["shift"] == WAN21_SHIFT
    assert compiled.graph["11"]["inputs"]["model"] == ["14", 0]
    assert compiled.graph["11"]["inputs"]["steps"] == WAN21_HIGH_STEPS
    assert compiled.graph["11"]["inputs"]["cfg"] == QUALITY_CFG_SCALE
    assert "7" not in compiled.graph
    assert "15" not in compiled.graph
    assert "start_image" not in compiled.graph["10"]["inputs"]
    assert "clip_vision_output" not in compiled.graph["10"]["inputs"]
    assert "tiled_encode" not in compiled.graph["10"]["inputs"]
    assert compiled.resolved_params["tiled_vae_encode"] is False
    assert WAN21_MODEL_ID in compiled.required_model_ids
    assert WAN21_DISTILL_MODEL_ID not in compiled.required_model_ids


def test_compiler_stride_16_and_32_alignment_and_wan_4k_plus_1_frame_counts(
    repo_root: Path,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    dolly_preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    wan_compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={"engine_backend": "wan22_i2v", "width": 701, "height": 413, "frame_count": 50}
        ),
        preset=dolly_preset,
        tier="tier_mid_12g",
        seed=11,
        start_frame_name=None,
    )
    assert wan_compiled.resolved_params["stride"] == 16
    assert wan_compiled.resolved_params["width"] % 16 == 0
    assert wan_compiled.resolved_params["height"] % 16 == 0
    assert wan_compiled.resolved_params["frame_count"] == 49
    assert wan_compiled.graph["10"]["inputs"]["length"] == 49
    assert "7" not in wan_compiled.graph
    assert "start_image" not in wan_compiled.graph["10"]["inputs"]

    ltx_compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={"engine_backend": "ltx_i2v", "aspect_ratio": "16:9", "frame_count": 10}
        ),
        preset=dolly_preset,
        tier="tier_pro_24g",
        seed=12,
        start_frame_name="frame.png",
    )
    assert ltx_compiled.resolved_params["stride"] == 32
    assert ltx_compiled.resolved_params["two_stage_hd"] is True
    assert (
        ltx_compiled.resolved_params["stage1_width"],
        ltx_compiled.resolved_params["stage1_height"],
    ) == (640, 352)
    assert (ltx_compiled.resolved_params["width"], ltx_compiled.resolved_params["height"]) == (
        1280,
        704,
    )
    assert ltx_compiled.resolved_params["width"] % 64 == 0
    assert ltx_compiled.resolved_params["height"] % 64 == 0
    assert ltx_compiled.resolved_params["frame_count"] == 17

    ltx_custom = compiler.compile_i2v(
        shot=_make_shot(
            params={"engine_backend": "ltx_i2v", "width": 910, "height": 525, "frame_count": 84}
        ),
        preset=dolly_preset,
        tier="tier_pro_24g",
        seed=13,
        start_frame_name="frame.png",
    )
    assert ltx_custom.resolved_params["width"] % 32 == 0
    assert ltx_custom.resolved_params["height"] % 32 == 0
    assert ltx_custom.resolved_params["frame_count"] == 81
    assert (ltx_custom.resolved_params["frame_count"] - 1) % 4 == 0


def test_compiler_lightx2v_low_cfg_draft_vs_quality_mode(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    dolly_preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    draft_pro = compiler.compile_i2v(
        shot=_make_shot(params={"quality_mode": "fast_draft"}),
        preset=dolly_preset,
        tier="tier_pro_24g",
        seed=77,
        start_frame_name="start.png",
    )
    assert draft_pro.resolved_params["dual_expert_moe"] is True
    assert draft_pro.resolved_params["use_distill_lora"] is True
    assert "5" in draft_pro.graph
    assert draft_pro.graph["5"]["class_type"] == "LoraLoaderModelOnly"
    assert draft_pro.graph["6"]["inputs"]["model"] == ["5", 0]
    assert draft_pro.graph["21"]["class_type"] == "ModelSamplingSD3"
    assert draft_pro.graph["21"]["inputs"]["shift"] == WAN22_SHIFT
    assert draft_pro.graph["22"]["class_type"] == "UNETLoader"
    assert "23" in draft_pro.graph
    assert draft_pro.graph["23"]["class_type"] == "LoraLoaderModelOnly"
    assert draft_pro.graph["23"]["inputs"]["model"] == ["22", 0]
    assert draft_pro.graph["24"]["class_type"] == "ModelSamplingSD3"
    assert draft_pro.graph["24"]["inputs"]["model"] == ["23", 0]
    assert draft_pro.graph["24"]["inputs"]["shift"] == WAN22_SHIFT
    assert draft_pro.graph["11"]["class_type"] == "KSamplerAdvanced"
    assert draft_pro.graph["11"]["inputs"]["cfg"] == WAN22_MOE_DISTILL_CFG
    assert draft_pro.graph["11"]["inputs"]["steps"] == 8
    assert draft_pro.graph["11"]["inputs"]["start_at_step"] == 0
    assert draft_pro.graph["11"]["inputs"]["end_at_step"] == 4
    assert draft_pro.graph["11"]["inputs"]["return_with_leftover_noise"] == "enable"
    assert draft_pro.graph["25"]["class_type"] == "KSamplerAdvanced"
    assert draft_pro.graph["25"]["inputs"]["latent_image"] == ["11", 0]
    assert draft_pro.graph["25"]["inputs"]["cfg"] == WAN22_MOE_DISTILL_CFG
    assert draft_pro.graph["25"]["inputs"]["steps"] == 8
    assert draft_pro.graph["25"]["inputs"]["start_at_step"] == 4
    assert draft_pro.graph["25"]["inputs"]["end_at_step"] == 8
    assert draft_pro.graph["25"]["inputs"]["return_with_leftover_noise"] == "disable"
    assert "wan_lightx2v_lightning_lora" in draft_pro.required_model_ids
    assert "wan_lightx2v_lightning_low_noise_lora" in draft_pro.required_model_ids
    assert "wan22_i2v_14b_low_noise_fp8" in draft_pro.required_model_ids

    quality_pro = compiler.compile_i2v(
        shot=_make_shot(params={"quality_mode": "high"}),
        preset=dolly_preset,
        tier="tier_pro_24g",
        seed=77,
        start_frame_name="start.png",
    )
    assert quality_pro.resolved_params["dual_expert_moe"] is True
    assert quality_pro.resolved_params["use_distill_lora"] is False
    assert "5" not in quality_pro.graph
    assert "23" not in quality_pro.graph
    assert quality_pro.graph["6"]["inputs"]["model"] == ["1", 0]
    assert quality_pro.graph["21"]["class_type"] == "ModelSamplingSD3"
    assert quality_pro.graph["21"]["inputs"]["shift"] == WAN22_SHIFT
    assert quality_pro.graph["24"]["class_type"] == "ModelSamplingSD3"
    assert quality_pro.graph["24"]["inputs"]["model"] == ["22", 0]
    assert quality_pro.graph["24"]["inputs"]["shift"] == WAN22_SHIFT
    assert quality_pro.graph["11"]["class_type"] == "KSamplerAdvanced"
    assert quality_pro.graph["11"]["inputs"]["cfg"] == WAN22_MOE_QUALITY_CFG
    assert quality_pro.graph["11"]["inputs"]["steps"] == 25
    assert quality_pro.graph["11"]["inputs"]["start_at_step"] == 0
    assert quality_pro.graph["11"]["inputs"]["end_at_step"] == 12
    assert quality_pro.graph["25"]["class_type"] == "KSamplerAdvanced"
    assert quality_pro.graph["25"]["inputs"]["cfg"] == WAN22_MOE_QUALITY_CFG
    assert quality_pro.graph["25"]["inputs"]["steps"] == 25
    assert quality_pro.graph["25"]["inputs"]["start_at_step"] == 12
    assert quality_pro.graph["25"]["inputs"]["end_at_step"] == 25
    assert "wan_lightx2v_lightning_lora" not in quality_pro.required_model_ids
    assert "wan_lightx2v_lightning_low_noise_lora" not in quality_pro.required_model_ids
    assert "wan22_i2v_14b_low_noise_fp8" in quality_pro.required_model_ids
    assert quality_pro.model_signature != draft_pro.model_signature

    # 8 GB stays single-backbone with LightX2V rank32 distillation at cfg=1.5 even in high mode.
    high_low_tier = compiler.compile_i2v(
        shot=_make_shot(params={"quality_mode": "high"}),
        preset=dolly_preset,
        tier="tier_low_8g",
        seed=77,
        start_frame_name="start.png",
    )
    assert high_low_tier.resolved_params["dual_expert_moe"] is False
    assert high_low_tier.resolved_params["use_distill_lora"] is True
    assert "5" in high_low_tier.graph
    for moe_node_id in ("22", "23", "24", "25"):
        assert moe_node_id not in high_low_tier.graph
    assert high_low_tier.graph["11"]["class_type"] == "KSamplerAdvanced"
    assert high_low_tier.graph["11"]["inputs"]["cfg"] == DISTILL_CFG_SCALE
    assert high_low_tier.graph["11"]["inputs"]["steps"] == 8
    assert high_low_tier.graph["11"]["inputs"]["start_at_step"] == 0
    assert high_low_tier.graph["11"]["inputs"]["end_at_step"] == 8
    assert high_low_tier.graph["11"]["inputs"]["return_with_leftover_noise"] == "disable"

    # 12 GB retains paired LightX2V dual-expert distillation at cfg=1.0 even in high mode.
    high_mid_tier = compiler.compile_i2v(
        shot=_make_shot(params={"quality_mode": "high"}),
        preset=dolly_preset,
        tier="tier_mid_12g",
        seed=77,
        start_frame_name="start.png",
    )
    assert high_mid_tier.resolved_params["dual_expert_moe"] is True
    assert high_mid_tier.resolved_params["use_distill_lora"] is True
    assert high_mid_tier.graph["11"]["inputs"]["cfg"] == WAN22_MOE_DISTILL_CFG
    assert high_mid_tier.graph["11"]["inputs"]["steps"] == 10
    assert high_mid_tier.graph["11"]["inputs"]["end_at_step"] == 5
    assert high_mid_tier.graph["25"]["inputs"]["cfg"] == WAN22_MOE_DISTILL_CFG
    assert high_mid_tier.graph["25"]["inputs"]["start_at_step"] == 5
    assert high_mid_tier.graph["25"]["inputs"]["end_at_step"] == 10
    assert "wan22_i2v_14b_low_noise_gguf_q5_k_m" in high_mid_tier.required_model_ids
    assert "wan_lightx2v_lightning_low_noise_lora" in high_mid_tier.required_model_ids


@pytest.mark.parametrize(
    ("requested_intensity", "expected_clamped"),
    [
        (0.01, 0.3),
        (0.3, 0.3),
        (0.92, 0.92),
        (1.3, 1.3),
        (3.5, 1.3),
    ],
)
def test_compiler_clamps_camera_lora_strength_to_preset_bounds(
    repo_root: Path,
    requested_intensity: float,
    expected_clamped: float,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    dolly_preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    compiled = compiler.compile_i2v(
        shot=_make_shot(params={"motion_intensity": requested_intensity}),
        preset=dolly_preset,
        tier="tier_mid_12g",
        seed=500,
        start_frame_name="frame.png",
    )
    assert compiled.resolved_params["lora_strength"] == expected_clamped
    assert compiled.graph["6"]["inputs"]["strength_model"] == expected_clamped


def test_compiler_deterministic_workflow_hash_and_model_signature_changes(
    repo_root: Path,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    presets = _load_presets_by_id(repo_root)
    dolly_preset = presets["dolly_push_in"]
    orbit_preset = presets["orbit_cw_180"]

    shot_a = _make_shot(
        params={
            "aspect_ratio": "16:9",
            "duration_sec": 5,
            "fps": 16,
            "lens_mm": 35,
            "motion_intensity": 0.85,
        }
    )
    shot_b = _make_shot(
        params={
            "motion_intensity": 0.85,
            "lens_mm": 35,
            "fps": 16,
            "duration_sec": 5,
            "aspect_ratio": "16:9",
        }
    )

    compiled_a = compiler.compile_i2v(
        shot=shot_a,
        preset=dolly_preset,
        tier="tier_std_16g",
        seed=9001,
        start_frame_name="shot_a.png",
    )
    compiled_b = compiler.compile_i2v(
        shot=shot_b,
        preset=dolly_preset,
        tier="tier_std_16g",
        seed=9001,
        start_frame_name="shot_a.png",
    )

    assert compiled_a.workflow_hash == compiled_b.workflow_hash
    assert len(compiled_a.workflow_hash) == 64

    clean_nodes = {k: v for k, v in compiled_a.graph.items() if not k.startswith("_")}
    expected_hash = hashlib.sha256(
        json.dumps(clean_nodes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert compiled_a.workflow_hash == expected_hash

    diff_seed = compiler.compile_i2v(
        shot=shot_a,
        preset=dolly_preset,
        tier="tier_std_16g",
        seed=9002,
        start_frame_name="shot_a.png",
    )
    assert diff_seed.workflow_hash != compiled_a.workflow_hash
    assert diff_seed.model_signature == compiled_a.model_signature

    diff_preset = compiler.compile_i2v(
        shot=_make_shot(preset_id="orbit_cw_180", params=shot_a["params"]),
        preset=orbit_preset,
        tier="tier_std_16g",
        seed=9001,
        start_frame_name="shot_a.png",
    )
    assert diff_preset.model_signature != compiled_a.model_signature
    assert diff_preset.workflow_hash != compiled_a.workflow_hash

    tier_signatures = {
        tier: compiler.compile_i2v(
            shot=shot_a,
            preset=dolly_preset,
            tier=tier,
            seed=9001,
            start_frame_name="shot_a.png",
        ).model_signature
        for tier in ("tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g")
    }
    assert len(set(tier_signatures.values())) == 4

    with pytest.raises(RequestValidationError):
        compiler.compile_i2v(
            shot=shot_a,
            preset=dolly_preset,
            tier="tier_invalid",  # type: ignore[arg-type]
            seed=1,
            start_frame_name=None,
        )


def test_compute_oom_fallback_step_downs_across_all_tiers() -> None:
    from_pro = compute_oom_fallback("tier_pro_24g", 1280, 720)
    assert from_pro == WorkflowCompiler.compute_oom_fallback("tier_pro_24g", 1280, 720)
    assert from_pro["next_tier"] == "tier_mid_12g"
    assert (from_pro["width"], from_pro["height"]) == (832, 480)
    assert from_pro["quantization"] == "Q5_K_M"
    assert from_pro["tiled_vae_decode"] is True
    assert from_pro["tiled_vae_encode"] is False
    assert from_pro["quality_mode"] == "fast_draft"

    from_std_portrait = compute_oom_fallback("tier_std_16g", 720, 1280)
    assert from_std_portrait["next_tier"] == "tier_mid_12g"
    assert (from_std_portrait["width"], from_std_portrait["height"]) == (480, 832)
    assert from_std_portrait["tiled_vae_decode"] is True
    assert from_std_portrait["tiled_vae_encode"] is False

    from_mid = compute_oom_fallback("tier_mid_12g", 832, 480)
    assert from_mid["next_tier"] == "tier_low_8g"
    assert (from_mid["width"], from_mid["height"]) == (832, 480)
    assert from_mid["quantization"] == "Q4_K_M"
    assert from_mid["duration_sec"] == 3
    assert from_mid["tiled_vae_decode"] is True
    assert from_mid["tiled_vae_encode"] is False

    from_low = compute_oom_fallback("tier_low_8g", 832, 480)
    assert from_low["next_tier"] == "tier_low_8g"
    assert from_low["width"] < 832
    assert from_low["height"] < 480
    assert from_low["width"] % 16 == 0
    assert from_low["height"] % 16 == 0
    assert from_low["width"] >= 256
    assert from_low["height"] >= 256
    assert from_low["duration_sec"] == 3
    assert from_low["tiled_vae_decode"] is True
    assert from_low["tiled_vae_encode"] is False


@pytest.mark.asyncio
async def test_crop_and_align_image_flattens_rgba_and_applies_custom_crop_box(
    tmp_path: Path,
) -> None:
    rgba_src = tmp_path / "alpha_input.png"
    rgba_img = Image.new("RGBA", (200, 120), (0, 0, 0, 0))
    for y in range(120):
        for x in range(100, 200):
            rgba_img.putpixel((x, y), (40, 180, 220, 255))
    await asyncio.to_thread(rgba_img.save, rgba_src, format="PNG")

    flat_dest = tmp_path / "flattened.png"
    result_path = await crop_and_align_image(
        rgba_src,
        flat_dest,
        aspect_ratio="16:9",
        target_width=320,
        target_height=176,
        stride=16,
    )
    assert result_path == flat_dest
    assert not flat_dest.with_name(f"{flat_dest.stem}.tmp.png").exists()

    with Image.open(flat_dest) as out_img:
        assert out_img.format == "PNG"
        assert out_img.mode == "RGB"
        assert out_img.size == (320, 176)
        left_px = out_img.getpixel((10, 88))
        right_px = out_img.getpixel((300, 88))
        assert left_px == (0, 0, 0)
        assert isinstance(right_px, tuple)
        assert right_px[2] > 180

    # Four-quadrant image to verify custom normalized crop_box isolates bottom-right yellow region.
    quad_src = tmp_path / "quadrants.png"
    quad_img = Image.new("RGB", (200, 200), (0, 0, 0))
    quad_img.paste(Image.new("RGB", (100, 100), (220, 20, 20)), (0, 0))
    quad_img.paste(Image.new("RGB", (100, 100), (20, 220, 20)), (100, 0))
    quad_img.paste(Image.new("RGB", (100, 100), (20, 20, 220)), (0, 100))
    quad_img.paste(Image.new("RGB", (100, 100), (235, 225, 30)), (100, 100))
    await asyncio.to_thread(quad_img.save, quad_src, format="PNG")

    cropped_dest = tmp_path / "cropped_quad.png"
    await crop_and_align_image(
        quad_src,
        cropped_dest,
        aspect_ratio="1:1",
        target_width=128,
        target_height=128,
        crop_box={"x": 0.5, "y": 0.5, "width": 0.5, "height": 0.5},
        stride=16,
    )
    with Image.open(cropped_dest) as cropped_img:
        assert cropped_img.mode == "RGB"
        assert cropped_img.size == (128, 128)
        center_px = cropped_img.getpixel((64, 64))
        assert isinstance(center_px, tuple)
        assert center_px[0] > 200 and center_px[1] > 200 and center_px[2] < 60

    with pytest.raises(ValueError, match="missing required keys"):
        await crop_and_align_image(
            quad_src,
            tmp_path / "invalid_box.png",
            aspect_ratio="1:1",
            target_width=128,
            target_height=128,
            crop_box={"x": 0.0, "y": 0.0},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stride", [16, 32])
@pytest.mark.parametrize(
    ("aspect_ratio", "target_width", "target_height"),
    [
        ("16:9", 835, 485),
        ("9:16", 485, 835),
        ("1:1", 490, 490),
        ("2.39:1", 840, 355),
    ],
)
async def test_crop_and_align_image_stride_alignment_across_aspect_ratios(
    tmp_path: Path,
    sample_start_frame_png: Path,
    stride: int,
    aspect_ratio: str,
    target_width: int,
    target_height: int,
) -> None:
    safe_ratio = aspect_ratio.replace(":", "x").replace(".", "_")
    dest = tmp_path / f"aligned_{safe_ratio}_s{stride}.png"
    await crop_and_align_image(
        sample_start_frame_png,
        dest,
        aspect_ratio=aspect_ratio,
        target_width=target_width,
        target_height=target_height,
        stride=stride,
    )

    with Image.open(dest) as img:
        width, height = img.size
        assert img.mode == "RGB"
        assert width % stride == 0
        assert height % stride == 0
        if aspect_ratio in {"16:9", "2.39:1"}:
            assert width > height
        elif aspect_ratio == "9:16":
            assert height > width
        else:
            assert width == height


@pytest.mark.asyncio
async def test_export_png_sequence_produces_rgb_png_zip_and_cleans_temp_dir(
    tmp_path: Path,
) -> None:
    src_mp4 = await _generate_synthetic_mp4(
        tmp_path / "source_clip.mp4",
        source_filter="testsrc2=size=160x96:rate=8",
        duration_sec=0.75,
    )
    export_dir = tmp_path / "exports"
    dest_zip = export_dir / "sequence.zip"

    result_zip = await export_png_sequence(src_mp4, dest_zip)
    assert result_zip == dest_zip
    assert dest_zip.is_file()

    # Verify no leftover temporary extraction directory or .tmp archive remains.
    remaining_names = [item.name for item in export_dir.iterdir()]
    assert remaining_names == ["sequence.zip"]

    with zipfile.ZipFile(dest_zip, mode="r") as archive:
        names = archive.namelist()
        assert len(names) >= 5
        assert names == sorted(names)
        assert all(name.startswith("frame_") and name.endswith(".png") for name in names)
        for frame_name in (names[0], names[-1]):
            raw_png = archive.read(frame_name)
            with Image.open(io.BytesIO(raw_png)) as frame_img:
                assert frame_img.format == "PNG"
                assert frame_img.mode == "RGB"
                assert frame_img.size == (160, 96)

    with pytest.raises(FileNotFoundError):
        await export_png_sequence(tmp_path / "does_not_exist.mp4", export_dir / "missing.zip")


@pytest.mark.asyncio
async def test_verify_video_non_black_passes_testsrc2_and_fails_black_clip(
    tmp_path: Path,
) -> None:
    bright_mp4 = await _generate_synthetic_mp4(
        tmp_path / "bright.mp4",
        source_filter="testsrc2=size=160x96:rate=8",
        duration_sec=1.0,
    )
    black_mp4 = await _generate_synthetic_mp4(
        tmp_path / "black.mp4",
        source_filter="color=c=black:s=160x96:r=8",
        duration_sec=1.0,
    )

    bright_result = await verify_video_non_black(bright_mp4)
    assert bright_result["non_black"] is True
    assert bright_result["frames_checked"] >= 3
    assert bright_result["mean_luma"] >= 4.0
    assert bright_result["min_luma"] <= bright_result["mean_luma"] <= bright_result["max_luma"]

    black_result = await verify_video_non_black(black_mp4)
    assert black_result["non_black"] is False
    assert black_result["frames_checked"] >= 3
    assert black_result["mean_luma"] < 4.0

    with pytest.raises(FileNotFoundError):
        await verify_video_non_black(tmp_path / "missing_video.mp4")


@pytest.mark.asyncio
async def test_validate_video_codec_accepts_h264_and_rejects_corrupt_file(
    tmp_path: Path,
    sample_start_frame_png: Path,
) -> None:
    valid_mp4 = await _generate_synthetic_mp4(
        tmp_path / "valid_h264.mp4",
        source_filter="testsrc2=size=160x96:rate=16",
        duration_sec=0.75,
    )

    codec_info = await validate_video_codec(valid_mp4)
    assert codec_info["valid"] is True
    assert codec_info["codec_name"] == "h264"
    assert codec_info["width"] == 160
    assert codec_info["height"] == 96
    assert codec_info["duration_ms"] > 0
    assert codec_info["fps"] > 0

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    await asyncio.to_thread(corrupt_mp4.write_bytes, b"corrupt-non-mp4-binary-payload-987654321")
    with pytest.raises(RigSlateError) as corrupt_exc:
        await validate_video_codec(corrupt_mp4)
    assert corrupt_exc.value.error_code == "MEDIA_PIPELINE_ERROR"

    with pytest.raises(RigSlateError) as png_exc:
        await validate_video_codec(sample_start_frame_png)
    assert png_exc.value.error_code == "MEDIA_PIPELINE_ERROR"
