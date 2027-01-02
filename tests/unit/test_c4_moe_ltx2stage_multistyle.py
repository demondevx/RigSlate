"""Unit and ASGI integration tests for Wan 2.2 MoE, LTX-2.3 2-stage HD, and multi-style prompts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from rigslate_server.compiler.workflow_compiler import (
    DEFAULT_NEGATIVE_PROMPT,
    DISTILL_CFG_SCALE,
    DISTILL_LORA_STRENGTH,
    FLUX_STARTFRAME_TEMPLATE,
    FP8_TEMPLATE_NAME,
    GGUF_TEMPLATE_NAME,
    LTX_AUDIO_VAE_FILENAME,
    LTX_AUDIO_VAE_MODEL_ID,
    LTX_CAMERA_LORA_FILENAME,
    LTX_CAMERA_LORA_MODEL_ID,
    LTX_CONNECTORS_FILENAME,
    LTX_CONNECTORS_MODEL_ID,
    LTX_DEFAULT_IMG_COMPRESSION,
    LTX_DISTILLED_CFG,
    LTX_FP8_FILENAME,
    LTX_FP8_MODEL_ID,
    LTX_GGUF_FILENAME,
    LTX_GGUF_MODEL_ID,
    LTX_STAGE1_SIGMAS,
    LTX_STAGE2_SIGMAS,
    LTX_TEMPLATE_NAME,
    LTX_TEXT_ENCODER_FILENAME,
    LTX_TEXT_ENCODER_MODEL_ID,
    LTX_UPSCALER_FILENAME,
    LTX_UPSCALER_MODEL_ID,
    LTX_VIDEO_VAE_FILENAME,
    LTX_VIDEO_VAE_MODEL_ID,
    REALVISXL_CFG,
    REALVISXL_STARTFRAME_TEMPLATE,
    REALVISXL_STEPS,
    SDXL_STARTFRAME_TEMPLATE,
    STARTFRAME_CLIP_VISION_FILENAME,
    STARTFRAME_FLUX_FILENAME,
    STARTFRAME_FLUX_MODEL_ID,
    STARTFRAME_REALVISXL_FILENAME,
    STARTFRAME_REALVISXL_MODEL_ID,
    STARTFRAME_SDXL_FILENAME,
    STARTFRAME_SDXL_MODEL_ID,
    TILED_DECODE_TILE_SIZE,
    WAN22_MOE_DISTILL_CFG,
    WAN22_MOE_QUALITY_CFG,
    WAN22_SHIFT,
    VisualStyle,
    WorkflowCompiler,
    apply_visual_style,
)
from rigslate_server.config import MODEL_CACHE_SUBDIRS, AppConfig
from rigslate_server.errors import RequestValidationError
from rigslate_server.main import create_app
from rigslate_server.schemas import HardwareTierId
from rigslate_server.supervisor.comfyui_supervisor import write_extra_model_paths_yaml

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})
_ALL_TIERS: tuple[HardwareTierId, ...] = (
    "tier_low_8g",
    "tier_mid_12g",
    "tier_std_16g",
    "tier_pro_24g",
)
_ALL_VISUAL_STYLES: tuple[VisualStyle, ...] = (
    "live_action_realism",
    "anime_2d",
    "cgi_3d",
    "cartoon_stylized",
    "custom_raw",
)
_FILM_GRAIN_CUE = "subtle natural 35mm film grain"


def _load_presets_list(repo_root: Path) -> list[dict[str, Any]]:
    raw: Any = json.loads((repo_root / "registry" / "presets.json").read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    return list(raw)


def _load_presets_by_id(repo_root: Path) -> dict[str, dict[str, Any]]:
    return {str(entry["id"]): entry for entry in _load_presets_list(repo_root)}


def _load_models_catalog(repo_root: Path) -> dict[str, Any]:
    raw: Any = json.loads((repo_root / "registry" / "models.json").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return dict(raw)


def _make_shot(
    *,
    preset_id: str = "dolly_push_in",
    prompt: str = "Rainy harbor pier at dusk with distant lighthouse beam",
    negative_prompt: str = "",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "shot_moe_ltx_style_unit",
        "preset_id": preset_id,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "params": dict(params or {}),
    }


def _executable_nodes(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        node_id: node
        for node_id, node in graph.items()
        if not node_id.startswith("_") and isinstance(node, dict)
    }


def _expected_graph_hash(graph: dict[str, Any]) -> str:
    clean_nodes = {key: value for key, value in graph.items() if not key.startswith("_")}
    canonical = json.dumps(clean_nodes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def _poll_take_until_terminal(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    *,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_take: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert resp.status_code == 200
        for take in resp.json():
            if take["id"] == take_id:
                last_take = take
                if take["status"] in _TERMINAL_TAKE_STATUSES:
                    return dict(take)
                break
        await asyncio.sleep(0.03)
    raise AssertionError(
        f"Take {take_id} did not reach terminal state within {timeout_sec}s; last={last_take}"
    )


def test_workflow_templates_pass_structural_validation(repo_root: Path) -> None:
    workflows_dir = repo_root / "engine" / "workflows"
    for template_name in (
        FP8_TEMPLATE_NAME,
        GGUF_TEMPLATE_NAME,
        LTX_TEMPLATE_NAME,
        REALVISXL_STARTFRAME_TEMPLATE,
    ):
        assert WorkflowCompiler.validate_template(workflows_dir / template_name) == []


@pytest.mark.parametrize("tier", ("tier_std_16g", "tier_pro_24g"))
@pytest.mark.parametrize(
    ("quality_mode", "expected_steps", "expected_split", "expected_cfg", "expect_distill"),
    [
        ("fast_draft", 8, 4, WAN22_MOE_DISTILL_CFG, True),
        ("standard", 20, 10, WAN22_MOE_QUALITY_CFG, False),
        ("high", 25, 12, WAN22_MOE_QUALITY_CFG, False),
    ],
)
def test_wan22_dual_expert_fp8_compilation(
    repo_root: Path,
    tier: HardwareTierId,
    quality_mode: str,
    expected_steps: int,
    expected_split: int,
    expected_cfg: float,
    expect_distill: bool,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": "wan22_i2v",
                "quality_mode": quality_mode,
                "aspect_ratio": "16:9",
                "duration_sec": 5,
                "fps": 16,
            }
        ),
        preset=preset,
        tier=tier,
        seed=4041,
        start_frame_name="scene_opening.png",
    )

    graph = compiled.graph
    assert compiled.template_name == FP8_TEMPLATE_NAME
    assert _SHA256_HEX_RE.fullmatch(compiled.workflow_hash) is not None
    assert compiled.workflow_hash == _expected_graph_hash(graph)

    assert graph["1"]["class_type"] == "UNETLoader"
    assert graph["1"]["inputs"]["unet_name"] == "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
    assert graph["22"]["class_type"] == "UNETLoader"
    assert graph["22"]["inputs"]["unet_name"] == "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"

    assert graph["10"]["class_type"] == "WanImageToVideo"
    assert graph["10"]["inputs"]["width"] == 1280
    assert graph["10"]["inputs"]["height"] == 720

    assert graph["21"]["class_type"] == "ModelSamplingSD3"
    assert graph["21"]["inputs"]["model"] == ["6", 0]
    assert graph["21"]["inputs"]["shift"] == WAN22_SHIFT
    assert graph["24"]["class_type"] == "ModelSamplingSD3"
    assert graph["24"]["inputs"]["shift"] == WAN22_SHIFT

    if expect_distill:
        assert graph["5"]["class_type"] == "LoraLoaderModelOnly"
        assert graph["5"]["inputs"]["model"] == ["1", 0]
        assert (
            graph["5"]["inputs"]["lora_name"]
            == "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
        )
        assert graph["5"]["inputs"]["strength_model"] == DISTILL_LORA_STRENGTH
        assert graph["6"]["inputs"]["model"] == ["5", 0]

        assert graph["23"]["class_type"] == "LoraLoaderModelOnly"
        assert graph["23"]["inputs"]["model"] == ["22", 0]
        assert (
            graph["23"]["inputs"]["lora_name"]
            == "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
        )
        assert graph["23"]["inputs"]["strength_model"] == DISTILL_LORA_STRENGTH
        assert graph["24"]["inputs"]["model"] == ["23", 0]

        assert "wan_lightx2v_lightning_lora" in compiled.required_model_ids
        assert "wan_lightx2v_lightning_low_noise_lora" in compiled.required_model_ids
    else:
        assert "5" not in graph
        assert "23" not in graph
        assert graph["6"]["inputs"]["model"] == ["1", 0]
        assert graph["24"]["inputs"]["model"] == ["22", 0]
        assert "wan_lightx2v_lightning_lora" not in compiled.required_model_ids
        assert "wan_lightx2v_lightning_low_noise_lora" not in compiled.required_model_ids

    assert "wan22_i2v_14b_fp8_e4m3fn" in compiled.required_model_ids
    assert "wan22_i2v_14b_low_noise_fp8" in compiled.required_model_ids

    assert graph["11"]["class_type"] == "KSamplerAdvanced"
    assert graph["11"]["inputs"] == {
        "model": ["21", 0],
        "add_noise": "enable",
        "noise_seed": 4041,
        "steps": expected_steps,
        "cfg": expected_cfg,
        "sampler_name": "euler",
        "scheduler": "simple",
        "positive": ["10", 0],
        "negative": ["10", 1],
        "latent_image": ["10", 2],
        "start_at_step": 0,
        "end_at_step": expected_split,
        "return_with_leftover_noise": "enable",
    }

    assert graph["25"]["class_type"] == "KSamplerAdvanced"
    assert graph["25"]["inputs"] == {
        "model": ["24", 0],
        "add_noise": "disable",
        "noise_seed": 4041,
        "steps": expected_steps,
        "cfg": expected_cfg,
        "sampler_name": "euler",
        "scheduler": "simple",
        "positive": ["10", 0],
        "negative": ["10", 1],
        "latent_image": ["11", 0],
        "start_at_step": expected_split,
        "end_at_step": expected_steps,
        "return_with_leftover_noise": "disable",
    }

    expected_decode_class = "VAEDecodeTiled" if tier == "tier_std_16g" else "VAEDecode"
    assert graph["12"]["class_type"] == expected_decode_class
    assert graph["12"]["inputs"]["samples"] == ["25", 0]

    assert compiled.resolved_params["dual_expert_moe"] is True
    assert compiled.resolved_params["moe_split_step"] == expected_split
    assert compiled.resolved_params["steps"] == expected_steps
    assert compiled.resolved_params["cfg"] == expected_cfg
    assert compiled.resolved_params["width"] == 1280
    assert compiled.resolved_params["height"] == 720
    assert compiled.resolved_params["wan22_shift"] == WAN22_SHIFT
    assert (
        compiled.resolved_params["high_noise_model"]
        == "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
    )
    assert (
        compiled.resolved_params["low_noise_model"]
        == "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
    )


@pytest.mark.parametrize(
    ("quality_mode", "expected_steps", "expected_split"),
    [
        ("fast_draft", 8, 4),
        ("standard", 8, 4),
        ("high", 10, 5),
    ],
)
def test_wan22_dual_expert_gguf_mid_12g_tier(
    repo_root: Path,
    quality_mode: str,
    expected_steps: int,
    expected_split: int,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": "wan22_i2v",
                "quality_mode": quality_mode,
                "aspect_ratio": "16:9",
                "duration_sec": 5,
                "fps": 16,
            }
        ),
        preset=preset,
        tier="tier_mid_12g",
        seed=4042,
        start_frame_name="mid_tier_frame.png",
    )

    graph = compiled.graph
    assert compiled.template_name == GGUF_TEMPLATE_NAME
    assert graph["1"]["class_type"] == "UnetLoaderGGUF"
    assert graph["1"]["inputs"]["unet_name"] == "Wan2.2-I2V-A14B-HighNoise-Q5_K_M.gguf"
    assert graph["22"]["class_type"] == "UnetLoaderGGUF"
    assert graph["22"]["inputs"]["unet_name"] == "Wan2.2-I2V-A14B-LowNoise-Q5_K_M.gguf"

    assert graph["5"]["class_type"] == "LoraLoaderModelOnly"
    assert (
        graph["5"]["inputs"]["lora_name"]
        == "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
    )
    assert graph["23"]["class_type"] == "LoraLoaderModelOnly"
    assert (
        graph["23"]["inputs"]["lora_name"]
        == "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
    )

    assert graph["21"]["class_type"] == "ModelSamplingSD3"
    assert graph["21"]["inputs"]["shift"] == WAN22_SHIFT
    assert graph["24"]["class_type"] == "ModelSamplingSD3"
    assert graph["24"]["inputs"]["shift"] == WAN22_SHIFT

    assert graph["11"]["class_type"] == "KSamplerAdvanced"
    assert graph["11"]["inputs"]["add_noise"] == "enable"
    assert graph["11"]["inputs"]["start_at_step"] == 0
    assert graph["11"]["inputs"]["end_at_step"] == expected_split
    assert graph["11"]["inputs"]["return_with_leftover_noise"] == "enable"
    assert graph["11"]["inputs"]["cfg"] == WAN22_MOE_DISTILL_CFG

    assert graph["25"]["class_type"] == "KSamplerAdvanced"
    assert graph["25"]["inputs"]["add_noise"] == "disable"
    assert graph["25"]["inputs"]["start_at_step"] == expected_split
    assert graph["25"]["inputs"]["end_at_step"] == expected_steps
    assert graph["25"]["inputs"]["return_with_leftover_noise"] == "disable"
    assert graph["25"]["inputs"]["latent_image"] == ["11", 0]
    assert graph["25"]["inputs"]["cfg"] == WAN22_MOE_DISTILL_CFG

    assert graph["12"]["class_type"] == "VAEDecodeTiled"
    assert graph["12"]["inputs"]["samples"] == ["25", 0]
    assert graph["12"]["inputs"]["tile_size"] == TILED_DECODE_TILE_SIZE

    assert compiled.resolved_params["dual_expert_moe"] is True
    assert compiled.resolved_params["moe_split_step"] == expected_split
    assert compiled.resolved_params["width"] == 832
    assert compiled.resolved_params["height"] == 480
    assert "wan22_i2v_14b_gguf_q5_k_m" in compiled.required_model_ids
    assert "wan22_i2v_14b_low_noise_gguf_q5_k_m" in compiled.required_model_ids
    assert "wan_lightx2v_lightning_lora" in compiled.required_model_ids
    assert "wan_lightx2v_lightning_low_noise_lora" in compiled.required_model_ids


@pytest.mark.parametrize(
    ("quality_mode", "expected_steps"),
    [
        ("fast_draft", 6),
        ("standard", 6),
        ("high", 8),
    ],
)
def test_wan22_low_8g_preserves_single_backbone_5b(
    repo_root: Path,
    quality_mode: str,
    expected_steps: int,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": "wan22_i2v",
                "quality_mode": quality_mode,
                "aspect_ratio": "16:9",
                "duration_sec": 3,
                "fps": 16,
            }
        ),
        preset=preset,
        tier="tier_low_8g",
        seed=4043,
        start_frame_name="low_vram_frame.png",
    )

    graph = compiled.graph
    assert compiled.template_name == GGUF_TEMPLATE_NAME
    assert graph["1"]["class_type"] == "UnetLoaderGGUF"
    assert graph["1"]["inputs"]["unet_name"] == "Wan2.2-TI2V-5B-Q4_K_M.gguf"

    for moe_node_id in ("22", "23", "24", "25"):
        assert moe_node_id not in graph

    assert graph["21"]["class_type"] == "ModelSamplingSD3"
    assert graph["21"]["inputs"]["shift"] == WAN22_SHIFT

    assert graph["11"]["class_type"] == "KSamplerAdvanced"
    assert graph["11"]["inputs"] == {
        "model": ["21", 0],
        "add_noise": "enable",
        "noise_seed": 4043,
        "steps": expected_steps,
        "cfg": DISTILL_CFG_SCALE,
        "sampler_name": "euler",
        "scheduler": "simple",
        "positive": ["10", 0],
        "negative": ["10", 1],
        "latent_image": ["10", 2],
        "start_at_step": 0,
        "end_at_step": expected_steps,
        "return_with_leftover_noise": "disable",
    }

    assert graph["12"]["class_type"] == "VAEDecodeTiled"
    assert graph["12"]["inputs"]["samples"] == ["11", 0]

    assert compiled.resolved_params["dual_expert_moe"] is False
    assert compiled.resolved_params["moe_split_step"] is None
    assert compiled.resolved_params["low_noise_model"] is None
    assert compiled.resolved_params["cfg"] == DISTILL_CFG_SCALE
    assert compiled.resolved_params["width"] == 832
    assert compiled.resolved_params["height"] == 480
    assert "wan22_ti2v_5b_gguf_q4_k_m" in compiled.required_model_ids
    assert "wan22_vae_fp16" in compiled.required_model_ids
    assert "wan_lightx2v_rank32_lora" in compiled.required_model_ids
    assert all("low_noise" not in mid for mid in compiled.required_model_ids)


@pytest.mark.parametrize("tier", ("tier_std_16g", "tier_pro_24g"))
@pytest.mark.parametrize("audio_mode", ("ltx_native", "off"))
@pytest.mark.parametrize("has_start_frame", (True, False))
def test_ltx23_two_stage_hd_fp8_graph_and_joint_av(
    repo_root: Path,
    tier: HardwareTierId,
    audio_mode: str,
    has_start_frame: bool,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": "ltx_i2v",
                "audio_mode": audio_mode,
                "audio_prompt": "harbor wind and rhythmic waves against stone jetty",
                "aspect_ratio": "16:9",
                "duration_sec": 3,
                "fps": 16,
            }
        ),
        preset=preset,
        tier=tier,
        seed=5101,
        start_frame_name="ltx_hd_start.png" if has_start_frame else None,
    )

    graph = compiled.graph
    nodes = _executable_nodes(graph)
    assert compiled.template_name == LTX_TEMPLATE_NAME
    assert _SHA256_HEX_RE.fullmatch(compiled.workflow_hash) is not None
    assert compiled.workflow_hash == _expected_graph_hash(graph)
    assert all(node["class_type"] != "KSampler" for node in nodes.values())

    assert graph["1"]["class_type"] == "CheckpointLoaderSimple"
    assert graph["1"]["inputs"]["ckpt_name"] == LTX_FP8_FILENAME
    assert "18" not in graph
    assert graph["2"]["class_type"] == "LTXAVTextEncoderLoader"
    assert graph["2"]["inputs"]["text_encoder"] == LTX_TEXT_ENCODER_FILENAME
    assert graph["2"]["inputs"]["ckpt_name"] == LTX_FP8_FILENAME

    assert graph["20"]["class_type"] == "EmptyLTXVLatentVideo"
    assert graph["20"]["inputs"]["width"] == 640
    assert graph["20"]["inputs"]["height"] == 352
    assert graph["20"]["inputs"]["length"] == compiled.resolved_params["frame_count"]

    if has_start_frame:
        assert graph["4"]["class_type"] == "LoadImage"
        assert graph["4"]["inputs"]["image"] == "ltx_hd_start.png"
        assert graph["19"]["class_type"] == "LTXVPreprocess"
        assert graph["19"]["inputs"] == {
            "image": ["4", 0],
            "img_compression": LTX_DEFAULT_IMG_COMPRESSION,
        }
        assert graph["8"]["class_type"] == "LTXVImgToVideoInplace"
        assert graph["8"]["inputs"]["vae"] == ["1", 2]
        assert graph["8"]["inputs"]["image"] == ["19", 0]
        assert graph["8"]["inputs"]["latent"] == ["20", 0]
        assert graph["8"]["inputs"]["bypass"] is False
        expected_stage1_video_ref = ["8", 0]
    else:
        for start_node_id in ("4", "19", "8", "27"):
            assert start_node_id not in graph
        expected_stage1_video_ref = ["20", 0]

    assert graph["35"]["class_type"] == "LoraLoaderModelOnly"
    assert graph["35"]["inputs"]["model"] == ["1", 0]
    assert graph["35"]["inputs"]["lora_name"] == LTX_CAMERA_LORA_FILENAME
    assert graph["21"]["class_type"] == "RandomNoise"
    assert graph["21"]["inputs"]["noise_seed"] == 5101
    assert graph["22"]["class_type"] == "KSamplerSelect"
    assert graph["22"]["inputs"]["sampler_name"] == "euler"
    assert graph["23"]["class_type"] == "ManualSigmas"
    assert graph["23"]["inputs"]["sigmas"] == LTX_STAGE1_SIGMAS
    assert graph["24"]["class_type"] == "CFGGuider"
    assert graph["24"]["inputs"] == {
        "model": ["35", 0],
        "positive": ["7", 0],
        "negative": ["7", 1],
        "cfg": LTX_DISTILLED_CFG,
    }
    assert graph["9"]["class_type"] == "SamplerCustomAdvanced"
    assert graph["9"]["inputs"]["noise"] == ["21", 0]
    assert graph["9"]["inputs"]["guider"] == ["24", 0]
    assert graph["9"]["inputs"]["sampler"] == ["22", 0]
    assert graph["9"]["inputs"]["sigmas"] == ["23", 0]

    assert graph["25"]["class_type"] == "LatentUpscaleModelLoader"
    assert graph["25"]["inputs"]["model_name"] == LTX_UPSCALER_FILENAME
    assert graph["26"]["class_type"] == "LTXVLatentUpsampler"
    assert graph["26"]["inputs"]["upscale_model"] == ["25", 0]
    assert graph["26"]["inputs"]["vae"] == ["1", 2]

    if has_start_frame:
        assert graph["27"]["class_type"] == "LTXVImgToVideoInplace"
        assert graph["27"]["inputs"]["vae"] == ["1", 2]
        assert graph["27"]["inputs"]["image"] == ["19", 0]
        assert graph["27"]["inputs"]["latent"] == ["26", 0]
        assert graph["27"]["inputs"]["bypass"] is False
        expected_stage2_video_ref = ["27", 0]
    else:
        expected_stage2_video_ref = ["26", 0]

    assert graph["29"]["class_type"] == "RandomNoise"
    assert graph["30"]["class_type"] == "KSamplerSelect"
    assert graph["31"]["class_type"] == "ManualSigmas"
    assert graph["31"]["inputs"]["sigmas"] == LTX_STAGE2_SIGMAS
    assert graph["32"]["class_type"] == "CFGGuider"
    assert graph["32"]["inputs"]["model"] == ["35", 0]
    assert graph["32"]["inputs"]["cfg"] == LTX_DISTILLED_CFG
    assert graph["33"]["class_type"] == "SamplerCustomAdvanced"
    assert graph["33"]["inputs"]["noise"] == ["29", 0]
    assert graph["33"]["inputs"]["guider"] == ["32", 0]
    assert graph["33"]["inputs"]["sampler"] == ["30", 0]
    assert graph["33"]["inputs"]["sigmas"] == ["31", 0]

    expected_decode_class = "VAEDecode" if tier == "tier_pro_24g" else "VAEDecodeTiled"
    assert graph["10"]["class_type"] == expected_decode_class
    assert graph["10"]["inputs"]["vae"] == ["1", 2]
    assert graph["11"]["class_type"] == "VHS_VideoCombine"
    assert graph["11"]["inputs"]["images"] == ["10", 0]

    if audio_mode == "ltx_native":
        assert graph["3"]["class_type"] == "LTXVAudioVAELoader"
        assert graph["3"]["inputs"]["ckpt_name"] == LTX_FP8_FILENAME
        assert graph["14"]["class_type"] == "LTXVEmptyLatentAudio"
        assert graph["14"]["inputs"]["audio_vae"] == ["3", 0]
        assert graph["15"]["class_type"] == "LTXVConcatAVLatent"
        assert graph["15"]["inputs"]["video_latent"] == expected_stage1_video_ref
        assert graph["15"]["inputs"]["audio_latent"] == ["14", 0]
        assert graph["9"]["inputs"]["latent_image"] == ["15", 0]
        assert graph["16"]["class_type"] == "LTXVSeparateAVLatent"
        assert graph["16"]["inputs"]["av_latent"] == ["9", 0]
        assert graph["26"]["inputs"]["samples"] == ["16", 0]
        assert graph["28"]["class_type"] == "LTXVConcatAVLatent"
        assert graph["28"]["inputs"]["video_latent"] == expected_stage2_video_ref
        assert graph["28"]["inputs"]["audio_latent"] == ["16", 1]
        assert graph["33"]["inputs"]["latent_image"] == ["28", 0]
        assert graph["34"]["class_type"] == "LTXVSeparateAVLatent"
        assert graph["34"]["inputs"]["av_latent"] == ["33", 0]
        assert graph["10"]["inputs"]["samples"] == ["34", 0]
        assert graph["17"]["class_type"] == "LTXVAudioVAEDecode"
        assert graph["17"]["inputs"]["samples"] == ["34", 1]
        assert graph["17"]["inputs"]["audio_vae"] == ["3", 0]
        assert graph["11"]["inputs"]["audio"] == ["17", 0]
    else:
        for audio_node_id in ("3", "14", "15", "16", "17", "28", "34"):
            assert audio_node_id not in graph
        assert graph["9"]["inputs"]["latent_image"] == expected_stage1_video_ref
        assert graph["26"]["inputs"]["samples"] == ["9", 0]
        assert graph["33"]["inputs"]["latent_image"] == expected_stage2_video_ref
        assert graph["10"]["inputs"]["samples"] == ["33", 0]
        assert "audio" not in graph["11"]["inputs"]

    assert compiled.resolved_params["two_stage_hd"] is True
    assert compiled.resolved_params["stage1_width"] == 640
    assert compiled.resolved_params["stage1_height"] == 352
    assert compiled.resolved_params["width"] == 1280
    assert compiled.resolved_params["height"] == 704
    assert compiled.resolved_params["output_width"] == 1280
    assert compiled.resolved_params["output_height"] == 704
    assert compiled.resolved_params["ltx_camera_lora_applied"] is True
    assert compiled.required_model_ids == [
        LTX_FP8_MODEL_ID,
        LTX_TEXT_ENCODER_MODEL_ID,
        LTX_UPSCALER_MODEL_ID,
        LTX_CAMERA_LORA_MODEL_ID,
    ]

    bypass_compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": "ltx_i2v",
                "audio_mode": audio_mode,
                "audio_prompt": "harbor wind and rhythmic waves against stone jetty",
                "aspect_ratio": "16:9",
                "duration_sec": 3,
                "fps": 16,
            }
        ),
        preset=preset,
        tier=tier,
        seed=5101,
        start_frame_name="ltx_hd_start.png" if has_start_frame else None,
        use_ltx_camera_lora=False,
    )
    assert "35" not in bypass_compiled.graph
    assert bypass_compiled.graph["24"]["inputs"]["model"] == ["1", 0]
    assert bypass_compiled.graph["32"]["inputs"]["model"] == ["1", 0]
    assert bypass_compiled.resolved_params["ltx_camera_lora_applied"] is False
    assert bypass_compiled.required_model_ids == [
        LTX_FP8_MODEL_ID,
        LTX_TEXT_ENCODER_MODEL_ID,
        LTX_UPSCALER_MODEL_ID,
    ]


@pytest.mark.parametrize("tier", ("tier_low_8g", "tier_mid_12g"))
@pytest.mark.parametrize("audio_mode", ("ltx_native", "off"))
@pytest.mark.parametrize("has_start_frame", (True, False))
def test_ltx23_two_stage_gguf_tiers_respect_480p_ceiling(
    repo_root: Path,
    tier: HardwareTierId,
    audio_mode: str,
    has_start_frame: bool,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": "ltx_i2v",
                "audio_mode": audio_mode,
                "audio_prompt": "soft rain tapping on tin awning",
                "aspect_ratio": "16:9",
                "width": 1280,
                "height": 720,
                "duration_sec": 3,
                "fps": 16,
            }
        ),
        preset=preset,
        tier=tier,
        seed=5102,
        start_frame_name="ltx_gguf_start.png" if has_start_frame else None,
    )

    graph = compiled.graph
    nodes = _executable_nodes(graph)
    assert all(node["class_type"] != "KSampler" for node in nodes.values())

    assert graph["1"]["class_type"] == "UnetLoaderGGUF"
    assert graph["1"]["inputs"]["unet_name"] == LTX_GGUF_FILENAME
    assert graph["18"]["class_type"] == "VAELoader"
    assert graph["18"]["inputs"]["vae_name"] == LTX_VIDEO_VAE_FILENAME
    assert graph["2"]["class_type"] == "LTXAVTextEncoderLoader"
    assert graph["2"]["inputs"]["ckpt_name"] == LTX_CONNECTORS_FILENAME
    assert graph["2"]["inputs"]["device"] == "cpu"

    assert graph["20"]["inputs"]["width"] == 416
    assert graph["20"]["inputs"]["height"] == 224
    assert compiled.resolved_params["two_stage_hd"] is True
    assert compiled.resolved_params["stage1_width"] == 416
    assert compiled.resolved_params["stage1_height"] == 224
    assert compiled.resolved_params["width"] == 832
    assert compiled.resolved_params["height"] == 448
    assert compiled.resolved_params["width"] <= 832
    assert compiled.resolved_params["height"] <= 480

    assert graph["25"]["class_type"] == "LatentUpscaleModelLoader"
    assert graph["25"]["inputs"]["model_name"] == LTX_UPSCALER_FILENAME
    assert graph["26"]["class_type"] == "LTXVLatentUpsampler"
    assert graph["26"]["inputs"]["vae"] == ["18", 0]
    assert graph["10"]["class_type"] == "VAEDecodeTiled"
    assert graph["10"]["inputs"]["vae"] == ["18", 0]

    assert graph["35"]["class_type"] == "LoraLoaderModelOnly"
    assert graph["35"]["inputs"]["model"] == ["1", 0]
    assert graph["35"]["inputs"]["lora_name"] == LTX_CAMERA_LORA_FILENAME
    assert graph["24"]["inputs"]["model"] == ["35", 0]
    assert graph["32"]["inputs"]["model"] == ["35", 0]
    assert compiled.resolved_params["ltx_camera_lora_applied"] is True

    expected_models = [
        LTX_GGUF_MODEL_ID,
        LTX_VIDEO_VAE_MODEL_ID,
        LTX_CONNECTORS_MODEL_ID,
        LTX_TEXT_ENCODER_MODEL_ID,
        LTX_UPSCALER_MODEL_ID,
    ]
    if audio_mode == "ltx_native":
        expected_models.append(LTX_AUDIO_VAE_MODEL_ID)
        assert graph["3"]["inputs"]["ckpt_name"] == LTX_AUDIO_VAE_FILENAME
        assert graph["11"]["inputs"]["audio"] == ["17", 0]
    else:
        assert "audio" not in graph["11"]["inputs"]
    expected_models.append(LTX_CAMERA_LORA_MODEL_ID)
    assert compiled.required_model_ids == expected_models

    static_preset = _load_presets_by_id(repo_root)["locked_tripod"]
    static_compiled = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="locked_tripod",
            params={
                "engine_backend": "ltx_i2v",
                "audio_mode": audio_mode,
                "audio_prompt": "soft rain tapping on tin awning",
                "aspect_ratio": "16:9",
                "width": 1280,
                "height": 720,
                "duration_sec": 3,
                "fps": 16,
            },
        ),
        preset=static_preset,
        tier=tier,
        seed=5102,
        start_frame_name="ltx_gguf_start.png" if has_start_frame else None,
    )
    assert "35" not in static_compiled.graph
    assert static_compiled.graph["24"]["inputs"]["model"] == ["1", 0]
    assert static_compiled.graph["32"]["inputs"]["model"] == ["1", 0]
    assert static_compiled.resolved_params["ltx_camera_lora_applied"] is False
    assert LTX_CAMERA_LORA_MODEL_ID not in static_compiled.required_model_ids


def test_default_negative_prompt_has_no_style_bias() -> None:
    lowered = DEFAULT_NEGATIVE_PROMPT.lower()
    for forbidden in (
        "anime",
        "cartoon",
        "cgi",
        "3d",
        "2d",
        "illustration",
        "cel shaded",
        "cel-shaded",
        "stylized",
        "plastic skin",
    ):
        assert forbidden not in lowered


@pytest.mark.parametrize("visual_style", _ALL_VISUAL_STYLES)
@pytest.mark.parametrize("subtle_film_grain", (False, True))
def test_multi_style_prompt_engine_across_i2v_and_start_frame(
    repo_root: Path,
    visual_style: VisualStyle,
    subtle_film_grain: bool,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]
    user_prompt = "Courier standing beside a vintage tram in misty twilight"

    i2v_compiled = compiler.compile_i2v(
        shot=_make_shot(
            prompt=user_prompt,
            negative_prompt="",
            params={
                "engine_backend": "wan22_i2v",
                "visual_style": visual_style,
                "subtle_film_grain": subtle_film_grain,
                "duration_sec": 3,
                "fps": 16,
            },
        ),
        preset=preset,
        tier="tier_std_16g",
        seed=6101,
        start_frame_name="tram_start.png",
    )
    i2v_pos = str(i2v_compiled.graph["8"]["inputs"]["text"])
    i2v_neg = str(i2v_compiled.graph["9"]["inputs"]["text"])
    assert i2v_compiled.resolved_params["visual_style"] == visual_style
    assert i2v_compiled.resolved_params["subtle_film_grain"] is subtle_film_grain
    assert i2v_compiled.resolved_params["compiled_prompt"] == i2v_pos
    assert i2v_compiled.resolved_params["negative_prompt"] == i2v_neg

    sf_compiled = compiler.compile_start_frame(
        prompt=user_prompt,
        negative_prompt="",
        aspect_ratio="16:9",
        tier="tier_std_16g",
        seed=6101,
        model_preference="auto",
        visual_style=visual_style,
        subtle_film_grain=subtle_film_grain,
    )
    if sf_compiled.template_name in {REALVISXL_STARTFRAME_TEMPLATE, SDXL_STARTFRAME_TEMPLATE}:
        sf_pos = str(sf_compiled.graph["2"]["inputs"]["text"])
        sf_neg = str(sf_compiled.graph["3"]["inputs"]["text"])
    else:
        sf_pos = str(sf_compiled.graph["5"]["inputs"]["text"])
        sf_neg = str(sf_compiled.graph["6"]["inputs"]["text"])
    assert sf_compiled.resolved_params["visual_style"] == visual_style
    assert sf_compiled.resolved_params["subtle_film_grain"] is subtle_film_grain
    assert sf_compiled.resolved_params["compiled_prompt"] == sf_pos
    assert sf_compiled.resolved_params["compiled_negative_prompt"] == sf_neg

    for compiled_pos, compiled_neg in ((i2v_pos, i2v_neg), (sf_pos, sf_neg)):
        pos_lower = compiled_pos.lower()
        neg_lower = compiled_neg.lower()
        if visual_style == "live_action_realism":
            assert "photorealistic live-action 35mm film photography" in pos_lower
            for suppressed in ("anime", "cgi", "cartoon", "plastic skin"):
                assert suppressed in neg_lower
            if subtle_film_grain:
                assert _FILM_GRAIN_CUE in pos_lower
            else:
                assert _FILM_GRAIN_CUE not in pos_lower
        elif visual_style == "anime_2d":
            assert "2d anime" in pos_lower
            assert _FILM_GRAIN_CUE not in pos_lower
            for protected in ("anime", "illustration", "cel shaded"):
                assert protected not in neg_lower
        elif visual_style == "cgi_3d":
            assert "3d cgi" in pos_lower
            assert _FILM_GRAIN_CUE not in pos_lower
            for protected in ("3d", "cgi"):
                assert protected not in neg_lower
        elif visual_style == "cartoon_stylized":
            assert "cartoon" in pos_lower
            assert _FILM_GRAIN_CUE not in pos_lower
            for protected in ("cartoon", "stylized"):
                assert protected not in neg_lower
        else:
            assert _FILM_GRAIN_CUE not in pos_lower

    if visual_style == "custom_raw":
        assert sf_pos == user_prompt
        assert sf_neg == ""
        assert i2v_neg == DEFAULT_NEGATIVE_PROMPT
        baseline_i2v = compiler.compile_i2v(
            shot=_make_shot(
                prompt=user_prompt,
                negative_prompt="watermark, border",
                params={"engine_backend": "wan22_i2v", "visual_style": "custom_raw"},
            ),
            preset=preset,
            tier="tier_std_16g",
            seed=6101,
            start_frame_name="tram_start.png",
        )
        assert baseline_i2v.resolved_params["negative_prompt"] == "watermark, border"
        assert baseline_i2v.resolved_params["compiled_prompt"] == i2v_pos


def test_invalid_visual_style_raises_validation_error(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    with pytest.raises(RequestValidationError):
        apply_visual_style("harbor dock", "", "watercolor_invalid")  # type: ignore[arg-type]

    with pytest.raises(RequestValidationError):
        compiler.compile_i2v(
            shot=_make_shot(params={"visual_style": "claymation_unknown"}),
            preset=preset,
            tier="tier_std_16g",
            seed=6201,
            start_frame_name="start.png",
        )

    with pytest.raises(RequestValidationError):
        compiler.compile_start_frame(
            prompt="Harbor dock at dawn",
            tier="tier_std_16g",
            seed=6202,
            visual_style="claymation_unknown",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("tier", _ALL_TIERS)
@pytest.mark.parametrize(
    ("model_preference", "visual_style"),
    [
        ("realvisxl_v5", "custom_raw"),
        ("realvisxl_v5", "live_action_realism"),
        ("auto", "live_action_realism"),
    ],
)
def test_compile_start_frame_routes_to_realvisxl_with_sdxl_faceid(
    repo_root: Path,
    tier: HardwareTierId,
    model_preference: str,
    visual_style: VisualStyle,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    compiled = compiler.compile_start_frame(
        prompt="Close portrait of a clockmaker inspecting brass gears by window light",
        negative_prompt="watermark",
        aspect_ratio="16:9",
        tier=tier,
        seed=7001,
        character_ref_filenames=["portrait_front.png", "portrait_profile.png"],
        identity_weight=0.8,
        model_preference=model_preference,  # type: ignore[arg-type]
        visual_style=visual_style,
        subtle_film_grain=True,
    )

    graph = compiled.graph
    assert compiled.template_name == REALVISXL_STARTFRAME_TEMPLATE
    assert compiled.resolved_params["model_id"] == STARTFRAME_REALVISXL_MODEL_ID
    assert compiled.resolved_params["model_filename"] == STARTFRAME_REALVISXL_FILENAME
    assert compiled.required_model_ids == [STARTFRAME_REALVISXL_MODEL_ID]

    assert graph["1"]["class_type"] == "CheckpointLoaderSimple"
    assert graph["1"]["inputs"]["ckpt_name"] == STARTFRAME_REALVISXL_FILENAME

    assert graph["5"]["class_type"] == "KSampler"
    assert graph["5"]["inputs"]["steps"] == REALVISXL_STEPS
    assert graph["5"]["inputs"]["cfg"] == REALVISXL_CFG
    assert graph["5"]["inputs"]["sampler_name"] == "dpmpp_2m"
    assert graph["5"]["inputs"]["scheduler"] == "karras"
    assert graph["5"]["inputs"]["denoise"] == 1.0
    assert graph["5"]["inputs"]["model"] == ["30", 0]

    expected_provider = "CUDA" if tier == "tier_pro_24g" else "CPU"
    assert graph["20"]["class_type"] == "LoadImage"
    assert graph["20"]["inputs"]["image"] == "portrait_front.png"
    assert graph["21"]["class_type"] == "LoadImage"
    assert graph["21"]["inputs"]["image"] == "portrait_profile.png"
    assert graph["25"]["class_type"] == "ImageBatch"
    assert graph["11"]["class_type"] == "IPAdapterUnifiedLoaderFaceID"
    assert graph["11"]["inputs"]["provider"] == expected_provider
    assert graph["12"]["class_type"] == "CLIPVisionLoader"
    assert graph["12"]["inputs"]["clip_name"] == STARTFRAME_CLIP_VISION_FILENAME
    assert graph["13"]["class_type"] == "IPAdapterInsightFaceLoader"
    assert graph["13"]["inputs"]["provider"] == expected_provider
    assert graph["30"]["class_type"] == "IPAdapterApplyFaceID"
    assert graph["30"]["inputs"]["image"] == ["25", 0]
    assert graph["30"]["inputs"]["weight"] == 0.8


@pytest.mark.parametrize("tier", _ALL_TIERS)
@pytest.mark.parametrize("visual_style", ("anime_2d", "custom_raw"))
def test_compile_start_frame_auto_keeps_flux_and_sdxl_turbo_for_other_styles(
    repo_root: Path,
    tier: HardwareTierId,
    visual_style: VisualStyle,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    compiled = compiler.compile_start_frame(
        prompt="Skyship anchored above floating terraced gardens",
        aspect_ratio="16:9",
        tier=tier,
        seed=7002,
        model_preference="auto",
        visual_style=visual_style,
    )

    if tier == "tier_low_8g":
        assert compiled.template_name == SDXL_STARTFRAME_TEMPLATE
        assert compiled.resolved_params["model_id"] == STARTFRAME_SDXL_MODEL_ID
        assert compiled.graph["1"]["inputs"]["ckpt_name"] == STARTFRAME_SDXL_FILENAME
    else:
        assert compiled.template_name == FLUX_STARTFRAME_TEMPLATE
        assert compiled.resolved_params["model_id"] == STARTFRAME_FLUX_MODEL_ID
        assert compiled.graph["1"]["inputs"]["ckpt_name"] == STARTFRAME_FLUX_FILENAME


@pytest.mark.asyncio
async def test_api_start_frame_shots_and_extend_preserve_visual_style_and_realvisxl(
    isolated_config: AppConfig,
) -> None:
    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "Multi Style Integration"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        sf_realvis_resp = await client.post(
            f"/api/v1/projects/{project_id}/start-frame/generate",
            json={
                "prompt": "Rainy neon tram stop at night",
                "aspect_ratio": "16:9",
                "seed": 801,
                "model_preference": "realvisxl_v5",
                "visual_style": "live_action_realism",
                "subtle_film_grain": True,
                "tier_override": "tier_std_16g",
            },
        )
        assert sf_realvis_resp.status_code == 201
        sf_realvis = sf_realvis_resp.json()
        assert sf_realvis["model_used"] == STARTFRAME_REALVISXL_MODEL_ID
        assert sf_realvis["visual_style"] == "live_action_realism"
        assert sf_realvis["subtle_film_grain"] is True
        start_frame_asset_id = sf_realvis["asset"]["id"]

        sidecar_path = (project_root / sf_realvis["asset"]["rel_path"]).with_suffix(".json")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert sidecar["model_used"] == STARTFRAME_REALVISXL_MODEL_ID
        assert sidecar["visual_style"] == "live_action_realism"
        assert sidecar["subtle_film_grain"] is True

        sf_auto_live_resp = await client.post(
            f"/api/v1/projects/{project_id}/start-frame/generate",
            json={
                "prompt": "Wet brick courtyard illuminated by warm sodium streetlamp",
                "aspect_ratio": "16:9",
                "seed": 804,
                "model_preference": "auto",
                "visual_style": "live_action_realism",
                "subtle_film_grain": False,
                "tier_override": "tier_std_16g",
            },
        )
        assert sf_auto_live_resp.status_code == 201
        sf_auto_live = sf_auto_live_resp.json()
        assert sf_auto_live["model_used"] == STARTFRAME_REALVISXL_MODEL_ID
        assert sf_auto_live["visual_style"] == "live_action_realism"
        assert sf_auto_live["subtle_film_grain"] is False

        sf_auto_anime_resp = await client.post(
            f"/api/v1/projects/{project_id}/start-frame/generate",
            json={
                "prompt": "Sunlit mountain station in crisp 2D cel animation",
                "aspect_ratio": "16:9",
                "seed": 802,
                "model_preference": "auto",
                "visual_style": "anime_2d",
                "subtle_film_grain": False,
                "tier_override": "tier_std_16g",
            },
        )
        assert sf_auto_anime_resp.status_code == 201
        sf_auto_anime = sf_auto_anime_resp.json()
        assert sf_auto_anime["model_used"] == STARTFRAME_FLUX_MODEL_ID
        assert sf_auto_anime["visual_style"] == "anime_2d"
        assert sf_auto_anime["subtle_film_grain"] is False

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Opening Tram Shot",
                "start_frame_asset_id": start_frame_asset_id,
                "prompt": "Steaming headlights cut through mist",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "visual_style": "live_action_realism",
                    "subtle_film_grain": True,
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_resp.status_code == 201
        shot = shot_resp.json()
        shot_id = shot["id"]
        assert shot["params"]["visual_style"] == "live_action_realism"
        assert shot["params"]["subtle_film_grain"] is True

        shot_get_resp = await client.get(f"/api/v1/shots/{shot_id}")
        assert shot_get_resp.status_code == 200
        persisted_shot = shot_get_resp.json()
        assert persisted_shot["params"]["visual_style"] == "live_action_realism"
        assert persisted_shot["params"]["subtle_film_grain"] is True

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 803, "tier_override": "tier_std_16g"},
        )
        assert render_resp.status_code == 202
        queued_take = render_resp.json()
        completed_take = await _poll_take_until_terminal(client, shot_id, queued_take["id"])
        assert completed_take["status"] == "completed"
        assert completed_take["resolved_params"]["visual_style"] == "live_action_realism"
        assert completed_take["resolved_params"]["subtle_film_grain"] is True
        assert _FILM_GRAIN_CUE in completed_take["resolved_params"]["compiled_prompt"].lower()

        extend_inherit_resp = await client.post(
            f"/api/v1/takes/{completed_take['id']}/extend",
            json={"auto_render": False},
        )
        assert extend_inherit_resp.status_code == 201
        inherited_shot = extend_inherit_resp.json()["shot"]
        assert inherited_shot["params"]["visual_style"] == "live_action_realism"
        assert inherited_shot["params"]["subtle_film_grain"] is True

        extend_override_resp = await client.post(
            f"/api/v1/takes/{completed_take['id']}/extend",
            json={
                "auto_render": False,
                "params_override": {
                    "visual_style": "cgi_3d",
                    "subtle_film_grain": False,
                },
            },
        )
        assert extend_override_resp.status_code == 201
        overridden_shot = extend_override_resp.json()["shot"]
        assert overridden_shot["params"]["visual_style"] == "cgi_3d"
        assert overridden_shot["params"]["subtle_film_grain"] is False


def test_camera_lora_triggers_and_deduplication(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    presets = _load_presets_list(repo_root)
    assert len(presets) == 24

    for preset in presets:
        lora = preset.get("lora")
        assert isinstance(lora, dict)
        assert "trigger_phrase" in lora
        assert isinstance(lora["trigger_phrase"], str)

    presets_by_id = {str(item["id"]): item for item in presets}
    dolly = presets_by_id["dolly_push_in"]
    assert dolly["lora"]["trigger_phrase"] == "Push-in camera"
    assert dolly["lora"]["default_strength"] == 0.7

    compiled_dolly = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="dolly_push_in",
            prompt="Quiet library reading room in afternoon sunlight",
            params={"engine_backend": "wan22_i2v"},
        ),
        preset=dolly,
        tier="tier_std_16g",
        seed=9001,
        start_frame_name="library.png",
    )
    dolly_prompt_lower = compiled_dolly.resolved_params["compiled_prompt"].lower()
    assert dolly_prompt_lower.count("push-in camera") == 1
    assert compiled_dolly.resolved_params["lora_trigger_phrase"] == "Push-in camera"
    assert compiled_dolly.resolved_params["lora_strength"] == 0.7

    compiled_dolly_with_prompt_trigger = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="dolly_push_in",
            prompt="Push-in camera toward antique brass globe on oak desk",
            params={"engine_backend": "wan22_i2v"},
        ),
        preset=dolly,
        tier="tier_std_16g",
        seed=9002,
        start_frame_name="library.png",
    )
    assert (
        compiled_dolly_with_prompt_trigger.resolved_params["compiled_prompt"]
        .lower()
        .count("push-in camera")
        == 2
    )
    assert not compiled_dolly_with_prompt_trigger.resolved_params["compiled_prompt"].startswith(
        "Push-in camera, Push-in camera"
    )

    custom_orbit_preset: dict[str, Any] = {
        "id": "custom_orbit_360",
        "lora": {
            "model_id": "wan_cam_orbit_cw_v1",
            "filename": "wan_cam_orbit_cw.safetensors",
            "trigger_phrase": "orbit 360",
            "default_strength": 0.9,
            "min_strength": 0.3,
            "max_strength": 1.3,
        },
        "prompt_directives": {
            "prefix": "smooth circular tracking movement around centered subject",
            "suffix": "consistent horizon and lighting",
        },
        "defaults": {
            "speed_curve": "ease_in_out",
            "lens_mm": 35,
            "duration_sec": 5,
        },
    }
    compiled_custom = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="custom_orbit_360",
            prompt="Ceramic tea set on dark slate table",
            params={"engine_backend": "wan22_i2v"},
        ),
        preset=custom_orbit_preset,
        tier="tier_std_16g",
        seed=9003,
        start_frame_name="tea_set.png",
    )
    custom_prompt = compiled_custom.resolved_params["compiled_prompt"]
    assert custom_prompt.startswith("orbit 360, ")
    assert custom_prompt.lower().count("orbit 360") == 1

    compiled_custom_dedup = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="custom_orbit_360",
            prompt="Orbit 360 around ceramic tea set on dark slate table",
            params={"engine_backend": "wan22_i2v"},
        ),
        preset=custom_orbit_preset,
        tier="tier_std_16g",
        seed=9004,
        start_frame_name="tea_set.png",
    )
    dedup_prompt = compiled_custom_dedup.resolved_params["compiled_prompt"]
    assert not dedup_prompt.lower().startswith("orbit 360, ")
    assert dedup_prompt.lower().count("orbit 360") == 1

    compiled_orbit_cw = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="orbit_cw_180",
            prompt="Sculpted marble bust in quiet sunlit atrium",
            params={"engine_backend": "wan22_i2v"},
        ),
        preset=presets_by_id["orbit_cw_180"],
        tier="tier_std_16g",
        seed=9005,
        start_frame_name="atrium.png",
    )
    orbit_cw_prompt = compiled_orbit_cw.resolved_params["compiled_prompt"]
    assert orbit_cw_prompt.startswith("orbit 360, ")
    assert orbit_cw_prompt.lower().count("orbit 360") == 1


def test_models_catalog_integrity_and_starter_pack_totals(repo_root: Path) -> None:
    catalog = _load_models_catalog(repo_root)
    models = catalog["models"]
    starter_packs = catalog["starter_packs"]

    assert isinstance(models, list)
    assert len(models) == 73

    models_by_id: dict[str, dict[str, Any]] = {}
    for entry in models:
        serialized = json.dumps(entry)
        assert "Muapi/dynamic-camera" not in serialized
        assert "singularunity-wan2.1-motioncraft" not in serialized
        assert entry["requires_auth"] is False
        assert _SHA256_HEX_RE.fullmatch(str(entry["sha256"])) is not None
        assert isinstance(entry["size_bytes"], int)
        assert entry["size_bytes"] > 0
        model_id = str(entry["model_id"])
        assert model_id not in models_by_id
        models_by_id[model_id] = entry

    assert models_by_id[LTX_UPSCALER_MODEL_ID]["target_subdir"] == "latent_upscale_models"
    assert models_by_id[STARTFRAME_REALVISXL_MODEL_ID]["target_subdir"] == "checkpoints"
    assert models_by_id["seedvr2_3b_fp8"]["target_subdir"] == "diffusion_models"
    assert models_by_id["seedvr2_3b_fp8"]["size_bytes"] == 3392794232
    assert models_by_id["seedvr2_7b_sharp_fp8"]["target_subdir"] == "diffusion_models"
    assert models_by_id["seedvr2_7b_sharp_fp8"]["size_bytes"] == 8240979248
    assert models_by_id["seedvr2_ema_vae_fp16"]["target_subdir"] == "vae"
    assert models_by_id["seedvr2_ema_vae_fp16"]["size_bytes"] == 501324814
    assert models_by_id[LTX_CAMERA_LORA_MODEL_ID]["target_subdir"] == "loras"
    assert models_by_id[LTX_CAMERA_LORA_MODEL_ID]["size_bytes"] == 337361064

    assert set(starter_packs.keys()) == set(_ALL_TIERS)
    for tier_id in _ALL_TIERS:
        pack = starter_packs[tier_id]
        pack_model_ids = pack["model_ids"]
        assert isinstance(pack_model_ids, list)
        assert len(pack_model_ids) > 0
        expected_sum = sum(int(models_by_id[mid]["size_bytes"]) for mid in pack_model_ids)
        assert pack["total_size_bytes"] == expected_sum


def test_latent_upscale_models_directory_and_extra_model_paths_yaml(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    assert "latent_upscale_models" in MODEL_CACHE_SUBDIRS

    home_dir = tmp_path / "rigslate_home"
    models_dir = tmp_path / "models_cache"
    cfg = AppConfig(
        home_dir=home_dir,
        projects_root=tmp_path / "projects",
        models_dir=models_dir,
        db_path=home_dir / "rigslate.db",
        repo_root=repo_root,
    )
    cfg.ensure_directories()
    assert (models_dir / "latent_upscale_models").is_dir()

    yaml_path = home_dir / "extra_model_paths.yaml"
    written = write_extra_model_paths_yaml(models_dir, yaml_path)
    assert written == yaml_path

    raw_yaml = yaml_path.read_text(encoding="utf-8")
    assert "latent_upscale_models: latent_upscale_models" in raw_yaml
    parsed = yaml.safe_load(raw_yaml)
    assert isinstance(parsed, dict)
    assert parsed["rigslate"]["latent_upscale_models"] == "latent_upscale_models"
    assert Path(parsed["rigslate"]["base_path"]) == models_dir.resolve()
