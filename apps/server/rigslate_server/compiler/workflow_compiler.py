"""Deterministic ComfyUI API workflow compiler and OOM fallback planner."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeAlias

from pydantic import BaseModel, Field

from rigslate_server.config import resolve_repo_root
from rigslate_server.errors import RequestValidationError, RigSlateError
from rigslate_server.media.ffmpeg import clamp_wan_frame_count, snap_to_stride
from rigslate_server.schemas import HardwareTierId, OutputResolution, UpscaleEngine
from rigslate_server.security import assert_within_root, validate_weight_filename

FP8_TEMPLATE_NAME = "wan22_i2v_fp8.json"
GGUF_TEMPLATE_NAME = "wan22_i2v_gguf.json"
FLF2V_FP8_TEMPLATE_NAME = "wan22_flf2v_fp8.json"
FLF2V_GGUF_TEMPLATE_NAME = "wan22_flf2v_gguf.json"
S2V_FP8_TEMPLATE_NAME = "wan22_s2v_fp8.json"
S2V_GGUF_TEMPLATE_NAME = "wan22_s2v_gguf.json"
WAN21_TEMPLATE_NAME = "wan21_i2v_fp8.json"
LTX_TEMPLATE_NAME = "ltx_i2v_fast.json"
MMAUDIO_TEMPLATE_NAME = "mmaudio_v2a.json"
ACESTEP15_TEMPLATE_NAME = "music_acestep15.json"
SEEDVR2_TEMPLATE_NAME = "upscale_seedvr2.json"
RIFE_TEMPLATE_NAME = "interpolate_rife.json"
UNI3C_TEMPLATE_NAME = "uni3c_3dcam.json"
RECAMMASTER_TEMPLATE_NAME = "recammaster_v2v.json"
FLUX_STARTFRAME_TEMPLATE = "startframe_flux_schnell.json"
SDXL_STARTFRAME_TEMPLATE = "startframe_sdxl_turbo.json"
REALVISXL_STARTFRAME_TEMPLATE = "startframe_realvisxl.json"

MMAUDIO_MODEL_ID = "mmaudio_large_44k_v2_fp16"
MMAUDIO_MODEL_FILENAME = "mmaudio_large_44k_v2_fp16.safetensors"
MMAUDIO_VAE_MODEL_ID = "mmaudio_vae_44k_fp16"
MMAUDIO_VAE_FILENAME = "mmaudio_vae_44k_fp16.safetensors"
MMAUDIO_SYNCHFORMER_MODEL_ID = "mmaudio_synchformer_fp16"
MMAUDIO_SYNCHFORMER_FILENAME = "mmaudio_synchformer_fp16.safetensors"
MMAUDIO_CLIP_MODEL_ID = "mmaudio_clip_vit_h_fp16"
MMAUDIO_CLIP_FILENAME = "apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors"
MMAUDIO_SIGNATURE_PREFIX = "mmaudio:"

ACESTEP15_MODEL_ID = "acestep_15_turbo_aio"
ACESTEP15_FILENAME = "ace_step_1.5_turbo_aio.safetensors"
ACESTEP15_SIGNATURE_PREFIX = "acestep15:"
MIN_MUSIC_DURATION_SEC = 5.0
MAX_MUSIC_DURATION_SEC = 180.0
MIN_MUSIC_BPM = 40
MAX_MUSIC_BPM = 220
MIN_MUSIC_STEPS = 4
MAX_MUSIC_STEPS = 24
DEFAULT_MUSIC_KEYSCALE = "D minor"
DEFAULT_MUSIC_LYRICS = "[Instrumental]"

AudioMode = Literal["off", "mmaudio", "ltx_native"]
_VALID_AUDIO_MODES: frozenset[str] = frozenset({"off", "mmaudio", "ltx_native"})
DEFAULT_AUDIO_PROMPT = "cinematic ambient foley matching visual scene"
DEFAULT_AUDIO_NEGATIVE_PROMPT = (
    "music, speech, static, buzzing, harsh noise, distortion, clipping, mismatched footsteps"
)
DEFAULT_AUDIO_STEPS = 25
DEFAULT_AUDIO_CFG = 4.0
MMAUDIO_SYNC_FPS = 24
MIN_AUDIO_DURATION_SEC = 0.5
MAX_AUDIO_DURATION_SEC = 30.0
MIN_AUDIO_STEPS = 8
MAX_AUDIO_STEPS = 50
MIN_AUDIO_CFG = 1.0
MAX_AUDIO_CFG = 10.0

WAN21_MODEL_ID = "wan21_i2v_14b_720p_fp8"
WAN21_MODEL_FILENAME = "wan2.1_i2v_720p_14B_fp8_e4m3fn.safetensors"
WAN21_CLIP_MODEL_ID = "umt5_xxl_fp8_e4m3fn"
WAN21_CLIP_FILENAME = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
WAN21_VAE_MODEL_ID = "wan21_vae_fp16"
WAN21_VAE_FILENAME = "wan_2.1_vae.safetensors"
WAN21_CLIP_VISION_MODEL_ID = "clip_vision_h_fp16"
WAN21_CLIP_VISION_FILENAME = "clip_vision_h.safetensors"
WAN21_DISTILL_MODEL_ID = "wan_lightx2v_rank32_lora"
WAN21_DISTILL_FILENAME = "lightx2v_I2V_14B_480p_cfg_step_distill_rank32_bf16.safetensors"
WAN21_SIGNATURE_PREFIX = "wan21:"
WAN21_DISTILL_STEPS = 8
WAN21_DISTILL_CFG = 1.0
WAN21_STANDARD_STEPS = 20
WAN21_HIGH_STEPS = 25
WAN21_SHIFT = 8.0
WAN21_MIN_LORA_STRENGTH = 0.2
WAN21_MAX_LORA_STRENGTH = 1.5

LTX_FP8_MODEL_ID = "ltx23_distilled_fp8"
LTX_FP8_FILENAME = "ltx-2.3-22b-distilled-fp8.safetensors"
LTX_GGUF_MODEL_ID = "ltx23_distilled_gguf_q4_k_m"
LTX_GGUF_FILENAME = "ltx-2.3-22b-distilled-Q4_K_M.gguf"
LTX_VIDEO_VAE_MODEL_ID = "ltx23_distilled_video_vae"
LTX_VIDEO_VAE_FILENAME = "ltx-2.3-22b-distilled_video_vae.safetensors"
LTX_AUDIO_VAE_MODEL_ID = "ltx23_distilled_audio_vae"
LTX_AUDIO_VAE_FILENAME = "ltx-2.3-22b-distilled_audio_vae.safetensors"
LTX_CONNECTORS_MODEL_ID = "ltx23_distilled_embeddings_connectors"
LTX_CONNECTORS_FILENAME = "ltx-2.3-22b-distilled_embeddings_connectors.safetensors"
LTX_TEXT_ENCODER_MODEL_ID = "gemma_3_12b_it_fp8_scaled"
LTX_TEXT_ENCODER_FILENAME = "gemma_3_12B_it_fp8_scaled.safetensors"
LTX_MODEL_ID = LTX_FP8_MODEL_ID
LTX_MODEL_FILENAME = LTX_FP8_FILENAME
LTX_UPSCALER_MODEL_ID = "ltx23_spatial_upscaler_x2"
LTX_UPSCALER_FILENAME = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
LTX_CAMERA_LORA_MODEL_ID = "ltx23_camera_controls_lora"
LTX_CAMERA_LORA_FILENAME = "camera-controls-ltx-2.3.safetensors"
LTX_CAMERA_LORA_MIN_STRENGTH = 0.2
LTX_CAMERA_LORA_MAX_STRENGTH = 1.2
LTX_CAMERA_TRIGGER_BY_PRESET: dict[str, str] = {
    "dolly_push_in": "the camera zooms in",
    "slow_push_in": "the camera zooms in",
    "crash_zoom_in": "the camera zooms in",
    "dolly_zoom_vertigo": "the camera zooms in",
    "vertigo_dolly_zoom": "the camera zooms in",
    "macro_push_in": "the camera zooms in",
    "rack_focus_push": "the camera zooms in",
    "follow_behind": "the camera zooms in",
    "dolly_pull_out": "the camera zooms out",
    "pull_back_reveal": "the camera zooms out",
    "crash_zoom_out": "the camera zooms out",
    "overhead_godseye": "the camera zooms out",
    "pan_left": "the camera pans to the left",
    "truck_left": "the camera pans to the left",
    "whip_pan_left": "the camera pans to the left",
    "arc_orbit_left": "the camera pans to the left",
    "orbit_360_left": "the camera pans to the left",
    "orbit_cw_180": "the camera pans to the left",
    "orbit_360_hero": "the camera pans to the left",
    "bullet_time_freeze": "the camera pans to the left",
    "pan_right": "the camera pans to the right",
    "truck_right": "the camera pans to the right",
    "whip_pan_right": "the camera pans to the right",
    "arc_orbit_right": "the camera pans to the right",
    "orbit_360_right": "the camera pans to the right",
    "orbit_ccw_180": "the camera pans to the right",
    "crane_up_reveal": "the camera tilts up",
    "tilt_up": "the camera tilts up",
    "pedestal_up": "the camera tilts up",
    "jib_up_reveal": "the camera tilts up",
    "low_angle_rise": "the camera tilts up",
    "low_arc_reveal": "the camera tilts up",
    "crane_down_land": "the camera tilts down",
    "tilt_down": "the camera tilts down",
    "pedestal_down": "the camera tilts down",
    "birds_eye_descend": "the camera tilts down",
    "overhead_drop": "the camera tilts down",
    "fpv_dive": "the camera tilts down",
}

SEEDVR2_3B_MODEL_ID = "seedvr2_3b_fp8"
SEEDVR2_3B_FILENAME = "seedvr2_3b_fp8_e4m3fn.safetensors"
SEEDVR2_7B_MODEL_ID = "seedvr2_7b_sharp_fp8"
SEEDVR2_7B_FILENAME = "seedvr2_7b_sharp_fp8_e4m3fn.safetensors"
SEEDVR2_VAE_MODEL_ID = "seedvr2_ema_vae_fp16"
SEEDVR2_VAE_FILENAME = "seedvr2_ema_vae_fp16.safetensors"
SEEDVR2_SIGNATURE_PREFIX = "seedvr2:"
_SEEDVR2_LOW_VRAM_TIERS: frozenset[HardwareTierId] = frozenset({"tier_low_8g", "tier_mid_12g"})
_SEEDVR2_HIGH_VRAM_TIERS: frozenset[HardwareTierId] = frozenset({"tier_std_16g", "tier_pro_24g"})
_VALID_OUTPUT_RESOLUTIONS: frozenset[str] = frozenset({"480p", "720p", "1080p", "2k"})
_VALID_UPSCALE_ENGINES: frozenset[str] = frozenset({"seedvr2_3b", "seedvr2_7b", "realesrgan"})
_SEEDVR2_1080P_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "2.39:1": (1920, 804),
}
_SEEDVR2_2K_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (2560, 1440),
    "9:16": (1440, 2560),
    "1:1": (1440, 1440),
    "2.39:1": (2560, 1072),
}
LTX_STAGE1_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
LTX_STAGE2_SIGMAS = "0.909375, 0.725, 0.421875, 0.0"
LTX_DEFAULT_IMG_COMPRESSION = 33
LTX_I2V_INPLACE_STRENGTH = 0.85
LTX_DISTILLED_STEPS = 8
LTX_DISTILLED_CFG = 1.0
LTX_SIGNATURE_PREFIX = "ltx23:"
MIN_LTX_FRAMES = 17
MIN_LTX_DURATION_FRAMES = 25

UNI3C_MODEL_ID = "uni3c_pcd_controller"
UNI3C_MODEL_FILENAME = "Wan21_Uni3C_controlnet_fp16.safetensors"
UNI3C_SIGNATURE_PREFIX = "uni3c:"

RECAMMASTER_MODEL_ID = "recammaster_wan21"
RECAMMASTER_MODEL_FILENAME = "Wan2_1_kwai_recammaster_1_3B_step20000_bf16.safetensors"
RECAMMASTER_VAE_MODEL_ID = "wan21_vae_fp16"
RECAMMASTER_VAE_FILENAME = "wan_2.1_vae.safetensors"
RECAMMASTER_SIGNATURE_PREFIX = "recammaster:"

S2V_BACKEND = "wan22_s2v"
WAN22_S2V_FP8_MODEL_ID = "wan22_s2v_14b_fp8"
WAN22_S2V_FP8_FILENAME = "wan2.2_s2v_14B_fp8_scaled.safetensors"
WAN22_S2V_GGUF_MODEL_ID = "wan22_s2v_14b_q4_k_m"
WAN22_S2V_GGUF_FILENAME = "Wan2.2-S2V-14B-Q4_K_M.gguf"
WAV2VEC2_MODEL_ID = "wav2vec2_large_english_fp16"
WAV2VEC2_FILENAME = "wav2vec2_large_english_fp16.safetensors"
WAN22_S2V_SHIFT = 8.0
WAN22_S2V_CFG = 5.5
WAN22_S2V_FPS = 16
WAN22_S2V_MAX_CHUNK_FRAMES = 77
WAN22_S2V_DRAFT_STEPS = 12
WAN22_S2V_STANDARD_STEPS = 20
WAN22_S2V_HIGH_STEPS = 24
WAN22_S2V_SIGNATURE_PREFIX = "wan22_s2v:"
WAN22_FLF2V_DRAFT_STEPS = 8
WAN22_FLF2V_QUALITY_STEPS = 12

REALESRGAN_MODEL_ID = "realesrgan_x4plus"
REALESRGAN_MODEL_FILENAME = "RealESRGAN_x4plus.safetensors"
RIFE_MODEL_ID = "rife_v4"
RIFE_MODEL_FILENAME = "rife_v4.26.safetensors"
VALID_INTERPOLATE_FPS: frozenset[int] = frozenset({24, 48, 60})
_VALID_ENGINE_BACKENDS: frozenset[str] = frozenset(
    {"wan22_i2v", "wan21_i2v", "ltx_i2v", "uni3c_3dcam", "recammaster_v2v", S2V_BACKEND}
)
DEFAULT_CAMERA_FOV_DEG = 37.8

STARTFRAME_FLUX_MODEL_ID = "flux1_schnell_fp8"
STARTFRAME_FLUX_FILENAME = "flux1-schnell-fp8.safetensors"
STARTFRAME_SDXL_MODEL_ID = "sdxl_turbo_fp16"
STARTFRAME_SDXL_FILENAME = "sd_xl_turbo_1.0_fp16.safetensors"
STARTFRAME_REALVISXL_MODEL_ID = "realvisxl_v5_fp16"
STARTFRAME_REALVISXL_FILENAME = "RealVisXL_V5.0_fp16.safetensors"
REALVISXL_STEPS = 26
REALVISXL_CFG = 5.5
PULID_FLUX_MODEL_ID = "pulid_flux_v091"
PULID_FLUX_FILENAME = "pulid_flux_v0.9.1.safetensors"
STARTFRAME_CLIP_VISION_FILENAME = "clip_vision_h.safetensors"
STARTFRAME_STEPS = 4
STARTFRAME_CFG = 1.0
MAX_CHARACTER_REFS = 3
MIN_IDENTITY_WEIGHT = 0.1
MAX_IDENTITY_WEIGHT = 1.0
STARTFRAME_SIGNATURE_PREFIX = "startframe:"

StartFrameModelPreference = Literal["auto", "realvisxl_v5", "flux1_schnell", "sdxl_turbo"]
_VALID_STARTFRAME_PREFERENCES: frozenset[str] = frozenset(
    {"auto", "realvisxl_v5", "flux1_schnell", "sdxl_turbo"}
)

DISTILL_CFG_SCALE = 1.5
QUALITY_CFG_SCALE = 5.0
WAN22_SHIFT = 5.0
WAN22_MOE_DISTILL_CFG = 1.0
WAN22_MOE_QUALITY_CFG = 3.5
DISTILL_LORA_STRENGTH = 1.0
TILED_DECODE_TILE_SIZE = 256
TILED_DECODE_OVERLAP = 64
TILED_DECODE_TEMPORAL_SIZE = 16
TILED_DECODE_TEMPORAL_OVERLAP = 4

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, distorted, jittery camera, temporal flickering, overexposed, low quality, artifacts"
)

VisualStyle = Literal[
    "live_action_realism",
    "anime_2d",
    "cgi_3d",
    "cartoon_stylized",
    "custom_raw",
]
_VALID_VISUAL_STYLES: frozenset[str] = frozenset(
    {
        "live_action_realism",
        "anime_2d",
        "cgi_3d",
        "cartoon_stylized",
        "custom_raw",
    }
)
_LIVE_ACTION_FILM_GRAIN_CUE = "subtle natural 35mm film grain"
_VISUAL_STYLE_PROFILES: dict[VisualStyle, tuple[str, str]] = {
    "live_action_realism": (
        (
            "photorealistic live-action 35mm film photography, natural lighting, "
            "authentic skin and material textures, realistic optical depth of field"
        ),
        (
            "anime, illustration, 2d art, cel shaded, cartoon, 3d render, cgi, "
            "plastic skin, airbrushed, stylized, video game"
        ),
    ),
    "anime_2d": (
        (
            "2D anime film aesthetic, crisp cel-shaded linework, painterly anime "
            "background art, expressive animation lighting"
        ),
        "photorealistic photo, live-action camera noise, muddy textures, deformed anatomy",
    ),
    "cgi_3d": (
        (
            "high-end 3D CGI feature animation, physically based shaders, "
            "volumetric studio lighting, detailed sculpted surfaces"
        ),
        "flat 2d sketch, muddy textures, low-poly artifacts, deformed geometry",
    ),
    "cartoon_stylized": (
        (
            "stylized animated cartoon art direction, bold clean shapes, "
            "cohesive color palette, expressive motion"
        ),
        "photorealistic noise, muddy textures, cluttered artifacts",
    ),
    "custom_raw": ("", ""),
}

_LENS_CUES: dict[int, str] = {
    24: "24mm wide-angle lens",
    35: "35mm cinema lens",
    50: "50mm normal lens",
    85: "85mm telephoto lens",
}

_SPEED_CURVE_CUES: dict[str, str] = {
    "linear": "steady linear camera motion",
    "ease_in": "gradual ease-in accelerating camera motion",
    "ease_out": "smooth ease-out decelerating camera motion",
    "ease_in_out": "smooth ease-in-out ramped camera motion",
}

_WAN_LOW_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (832, 480),
    "9:16": (480, 832),
    "1:1": (480, 480),
    "2.39:1": (832, 352),
}

_WAN_HIGH_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (720, 720),
    "2.39:1": (1280, 544),
}

_S2V_HIGH_DIMS: dict[str, tuple[int, int]] = {
    "1:1": (768, 768),
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "2.39:1": (1024, 432),
}

_S2V_LOW_DIMS: dict[str, tuple[int, int]] = {
    "1:1": (512, 512),
    "16:9": (768, 432),
    "9:16": (432, 768),
    "2.39:1": (768, 320),
}

_LTX_LOW_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (832, 480),
    "9:16": (480, 832),
    "1:1": (480, 480),
    "2.39:1": (832, 352),
}

_LTX_HIGH_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (1280, 704),
    "9:16": (704, 1280),
    "1:1": (704, 704),
    "2.39:1": (1280, 544),
}

_HIGH_TO_LOW_DIM_MAP: dict[tuple[int, int], tuple[int, int]] = {
    (1280, 720): (832, 480),
    (720, 1280): (480, 832),
    (720, 720): (480, 480),
    (1280, 544): (832, 352),
}

_STARTFRAME_FLUX_LOW_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (832, 480),
    "9:16": (480, 832),
    "1:1": (640, 640),
    "2.39:1": (832, 352),
}

_STARTFRAME_FLUX_HIGH_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (1024, 1024),
    "2.39:1": (1280, 544),
}

_STARTFRAME_SDXL_LOW_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (832, 480),
    "9:16": (480, 832),
    "1:1": (512, 512),
    "2.39:1": (832, 352),
}

_STARTFRAME_SDXL_HIGH_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "1:1": (1024, 1024),
    "2.39:1": (1024, 432),
}


@dataclass(frozen=True, slots=True)
class _TierSpec:
    template_name: str
    dit_model_id: str
    dit_filename: str
    quantization: str
    clip_model_id: str
    clip_filename: str
    clip_device: str
    vae_model_id: str
    vae_filename: str
    clip_vision_model_id: str
    clip_vision_filename: str
    distill_model_id: str
    distill_filename: str
    max_long: int
    max_short: int
    tiled_vae_decode: bool
    always_distill: bool
    draft_steps: int
    standard_steps: int
    high_steps: int
    block_swap_blocks: int
    teacache_enabled: bool
    dual_expert_moe: bool = False
    low_noise_dit_model_id: str | None = None
    low_noise_dit_filename: str | None = None
    low_noise_distill_model_id: str | None = None
    low_noise_distill_filename: str | None = None


_TIER_SPECS: dict[HardwareTierId, _TierSpec] = {
    "tier_low_8g": _TierSpec(
        template_name=GGUF_TEMPLATE_NAME,
        dit_model_id="wan22_ti2v_5b_gguf_q4_k_m",
        dit_filename="Wan2.2-TI2V-5B-Q4_K_M.gguf",
        quantization="Q4_K_M",
        clip_model_id="umt5_xxl_gguf_q4_k_m",
        clip_filename="umt5-xxl-encoder-Q4_K_M.gguf",
        clip_device="cpu",
        vae_model_id="wan22_vae_fp16",
        vae_filename="wan2.2_vae.safetensors",
        clip_vision_model_id="clip_vision_h_fp16",
        clip_vision_filename="clip_vision_h.safetensors",
        distill_model_id="wan_lightx2v_rank32_lora",
        distill_filename="lightx2v_I2V_14B_480p_cfg_step_distill_rank32_bf16.safetensors",
        max_long=832,
        max_short=480,
        tiled_vae_decode=True,
        always_distill=True,
        draft_steps=6,
        standard_steps=6,
        high_steps=8,
        block_swap_blocks=20,
        teacache_enabled=False,
        dual_expert_moe=False,
        low_noise_dit_model_id=None,
        low_noise_dit_filename=None,
        low_noise_distill_model_id=None,
        low_noise_distill_filename=None,
    ),
    "tier_mid_12g": _TierSpec(
        template_name=GGUF_TEMPLATE_NAME,
        dit_model_id="wan22_i2v_14b_gguf_q5_k_m",
        dit_filename="Wan2.2-I2V-A14B-HighNoise-Q5_K_M.gguf",
        quantization="Q5_K_M",
        clip_model_id="umt5_xxl_gguf_q4_k_m",
        clip_filename="umt5-xxl-encoder-Q4_K_M.gguf",
        clip_device="cpu",
        vae_model_id="wan21_vae_fp16",
        vae_filename="wan_2.1_vae.safetensors",
        clip_vision_model_id="clip_vision_h_fp16",
        clip_vision_filename="clip_vision_h.safetensors",
        distill_model_id="wan_lightx2v_lightning_lora",
        distill_filename="wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        max_long=832,
        max_short=480,
        tiled_vae_decode=True,
        always_distill=True,
        draft_steps=8,
        standard_steps=8,
        high_steps=10,
        block_swap_blocks=12,
        teacache_enabled=True,
        dual_expert_moe=True,
        low_noise_dit_model_id="wan22_i2v_14b_low_noise_gguf_q5_k_m",
        low_noise_dit_filename="Wan2.2-I2V-A14B-LowNoise-Q5_K_M.gguf",
        low_noise_distill_model_id="wan_lightx2v_lightning_low_noise_lora",
        low_noise_distill_filename="wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
    ),
    "tier_std_16g": _TierSpec(
        template_name=FP8_TEMPLATE_NAME,
        dit_model_id="wan22_i2v_14b_fp8_e4m3fn",
        dit_filename="wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        quantization="FP8_E4M3FN",
        clip_model_id="umt5_xxl_fp8_e4m3fn",
        clip_filename="umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        clip_device="cpu",
        vae_model_id="wan21_vae_fp16",
        vae_filename="wan_2.1_vae.safetensors",
        clip_vision_model_id="clip_vision_h_fp16",
        clip_vision_filename="clip_vision_h.safetensors",
        distill_model_id="wan_lightx2v_lightning_lora",
        distill_filename="wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        max_long=1280,
        max_short=720,
        tiled_vae_decode=True,
        always_distill=False,
        draft_steps=8,
        standard_steps=20,
        high_steps=25,
        block_swap_blocks=0,
        teacache_enabled=True,
        dual_expert_moe=True,
        low_noise_dit_model_id="wan22_i2v_14b_low_noise_fp8",
        low_noise_dit_filename="wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        low_noise_distill_model_id="wan_lightx2v_lightning_low_noise_lora",
        low_noise_distill_filename="wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
    ),
    "tier_pro_24g": _TierSpec(
        template_name=FP8_TEMPLATE_NAME,
        dit_model_id="wan22_i2v_14b_fp8_e4m3fn",
        dit_filename="wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        quantization="FP8_E4M3FN",
        clip_model_id="umt5_xxl_fp8_e4m3fn",
        clip_filename="umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        clip_device="default",
        vae_model_id="wan21_vae_fp16",
        vae_filename="wan_2.1_vae.safetensors",
        clip_vision_model_id="clip_vision_h_fp16",
        clip_vision_filename="clip_vision_h.safetensors",
        distill_model_id="wan_lightx2v_lightning_lora",
        distill_filename="wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        max_long=1280,
        max_short=720,
        tiled_vae_decode=False,
        always_distill=False,
        draft_steps=8,
        standard_steps=20,
        high_steps=25,
        block_swap_blocks=0,
        teacache_enabled=False,
        dual_expert_moe=True,
        low_noise_dit_model_id="wan22_i2v_14b_low_noise_fp8",
        low_noise_dit_filename="wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        low_noise_distill_model_id="wan_lightx2v_lightning_low_noise_lora",
        low_noise_distill_filename="wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
    ),
}


class CompiledWorkflow(BaseModel):
    """Compiled ComfyUI API graph and reproducibility metadata."""

    template_name: str
    graph: dict[str, Any]
    workflow_hash: str = Field(min_length=64, max_length=64)
    resolved_params: dict[str, Any]
    required_model_ids: list[str]
    model_signature: str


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


def _subdict(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    raw = mapping.get(key)
    if isinstance(raw, BaseModel):
        return raw.model_dump()
    return dict(raw) if isinstance(raw, dict) else {}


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


def _stride_for_backend(engine_backend: str) -> int:
    return 32 if engine_backend == "ltx_i2v" else 16


def clamp_ltx_frame_count(raw_frames: int, *, min_frames: int = MIN_LTX_FRAMES) -> int:
    """Clamp frame count to LTX 8k + 1 temporal VAE stride."""
    # LTX 3D VAE temporal downsampling (8x) requires frame_count == 8k + 1.
    aligned_min = max(MIN_LTX_FRAMES, ((max(MIN_LTX_FRAMES, min_frames) - 1) // 8) * 8 + 1)
    if raw_frames <= aligned_min:
        return aligned_min
    return ((raw_frames - 1) // 8) * 8 + 1


_Vec3: TypeAlias = tuple[float, float, float]
_Mat3: TypeAlias = tuple[_Vec3, _Vec3, _Vec3]
_Quat: TypeAlias = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class _ParsedKeyframe:
    t: float
    position: _Vec3
    fov_deg: float
    rotation_deg: _Vec3 | None
    rotation_matrix: _Mat3
    quaternion: _Quat


def _clean_float(value: float, *, digits: int = 8) -> float:
    if abs(value) < 1e-12:
        return 0.0
    rounded = round(value, digits)
    return 0.0 if abs(rounded) < 1e-12 else rounded


def _smoothstep(alpha: float) -> float:
    clamped = max(0.0, min(1.0, alpha))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def _lerp(a: float, b: float, factor: float) -> float:
    return a + (b - a) * factor


def _lerp_vec3(a: _Vec3, b: _Vec3, factor: float) -> _Vec3:
    return (
        _lerp(a[0], b[0], factor),
        _lerp(a[1], b[1], factor),
        _lerp(a[2], b[2], factor),
    )


def _parse_finite_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise RequestValidationError(f"Trajectory field '{field_name}' must be a finite number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise RequestValidationError(
            f"Trajectory field '{field_name}' must be a finite number."
        ) from exc
    if not math.isfinite(parsed):
        raise RequestValidationError(f"Trajectory field '{field_name}' must be finite.")
    return parsed


def _parse_vec3(raw: Any, *, field_name: str) -> _Vec3:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise RequestValidationError(
            f"Trajectory field '{field_name}' must be a 3-element numeric vector."
        )
    return (
        _parse_finite_float(raw[0], field_name=f"{field_name}[0]"),
        _parse_finite_float(raw[1], field_name=f"{field_name}[1]"),
        _parse_finite_float(raw[2], field_name=f"{field_name}[2]"),
    )


def _euler_xyz_to_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float) -> _Mat3:
    rx = math.radians(pitch_deg)
    ry = math.radians(yaw_deg)
    rz = math.radians(roll_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )


def _look_at_to_euler_deg(position: _Vec3, look_at: _Vec3, roll_deg: float) -> _Vec3:
    dx = look_at[0] - position[0]
    dy = look_at[1] - position[1]
    dz = look_at[2] - position[2]
    horiz = math.hypot(dx, dz)
    if horiz < 1e-9 and abs(dy) < 1e-9:
        return (0.0, 0.0, roll_deg)
    yaw_deg = math.degrees(math.atan2(-dx, -dz))
    pitch_deg = math.degrees(math.atan2(dy, horiz))
    return (pitch_deg, yaw_deg, roll_deg)


def _orthonormalize_rotation(matrix: _Mat3) -> _Mat3:
    c0 = (matrix[0][0], matrix[1][0], matrix[2][0])
    c1 = (matrix[0][1], matrix[1][1], matrix[2][1])

    norm0 = math.sqrt(c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2])
    if norm0 < 1e-8:
        raise RequestValidationError("Extrinsic rotation matrix has a degenerate first column.")
    u0 = (c0[0] / norm0, c0[1] / norm0, c0[2] / norm0)

    dot01 = u0[0] * c1[0] + u0[1] * c1[1] + u0[2] * c1[2]
    v1 = (c1[0] - dot01 * u0[0], c1[1] - dot01 * u0[1], c1[2] - dot01 * u0[2])
    norm1 = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
    if norm1 < 1e-8:
        raise RequestValidationError("Extrinsic rotation matrix has collinear basis columns.")
    u1 = (v1[0] / norm1, v1[1] / norm1, v1[2] / norm1)

    # Cross product enforces right-handed SO(3) orientation with det(R) == +1.
    u2 = (
        u0[1] * u1[2] - u0[2] * u1[1],
        u0[2] * u1[0] - u0[0] * u1[2],
        u0[0] * u1[1] - u0[1] * u1[0],
    )
    return (
        (u0[0], u1[0], u2[0]),
        (u0[1], u1[1], u2[1]),
        (u0[2], u1[2], u2[2]),
    )


def _matrix_to_quaternion(matrix: _Mat3) -> _Quat:
    r00, r01, r02 = matrix[0]
    r10, r11, r12 = matrix[1]
    r20, r21, r22 = matrix[2]
    trace = r00 + r11 + r22
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (r21 - r12) / scale
        y = (r02 - r20) / scale
        z = (r10 - r01) / scale
    elif r00 > r11 and r00 > r22:
        scale = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        w = (r21 - r12) / scale
        x = 0.25 * scale
        y = (r01 + r10) / scale
        z = (r02 + r20) / scale
    elif r11 > r22:
        scale = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        w = (r02 - r20) / scale
        x = (r01 + r10) / scale
        y = 0.25 * scale
        z = (r12 + r21) / scale
    else:
        scale = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        w = (r10 - r01) / scale
        x = (r02 + r20) / scale
        y = (r12 + r21) / scale
        z = 0.25 * scale

    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / norm, x / norm, y / norm, z / norm)


def _quaternion_to_matrix(quat: _Quat) -> _Mat3:
    w, x, y, z = quat
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def _slerp_quaternion(q0: _Quat, q1: _Quat, factor: float) -> _Quat:
    dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3]
    target = q1
    if dot < 0.0:
        target = (-q1[0], -q1[1], -q1[2], -q1[3])
        dot = -dot
    dot = min(1.0, dot)

    if dot > 0.9995:
        w = _lerp(q0[0], target[0], factor)
        x = _lerp(q0[1], target[1], factor)
        y = _lerp(q0[2], target[2], factor)
        z = _lerp(q0[3], target[3], factor)
    else:
        theta_0 = math.acos(dot)
        sin_theta_0 = math.sin(theta_0)
        theta = theta_0 * factor
        w0 = math.sin(theta_0 - theta) / sin_theta_0
        w1 = math.sin(theta) / sin_theta_0
        w = w0 * q0[0] + w1 * target[0]
        x = w0 * q0[1] + w1 * target[1]
        y = w0 * q0[2] + w1 * target[2]
        z = w0 * q0[3] + w1 * target[3]

    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / norm, x / norm, y / norm, z / norm)


def _assemble_extrinsic_4x4(rotation: _Mat3, position: _Vec3) -> list[list[float]]:
    return [
        [
            _clean_float(rotation[0][0]),
            _clean_float(rotation[0][1]),
            _clean_float(rotation[0][2]),
            _clean_float(position[0]),
        ],
        [
            _clean_float(rotation[1][0]),
            _clean_float(rotation[1][1]),
            _clean_float(rotation[1][2]),
            _clean_float(position[1]),
        ],
        [
            _clean_float(rotation[2][0]),
            _clean_float(rotation[2][1]),
            _clean_float(rotation[2][2]),
            _clean_float(position[2]),
        ],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _parse_extrinsic_4x4(raw_matrix: Any) -> tuple[_Mat3, _Vec3]:
    if not isinstance(raw_matrix, (list, tuple)) or len(raw_matrix) != 4:
        raise RequestValidationError("extrinsic_4x4 must be a 4x4 numeric matrix.")
    rows: list[list[float]] = []
    for row_idx, row in enumerate(raw_matrix):
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise RequestValidationError(
                f"extrinsic_4x4 row {row_idx} must contain exactly 4 finite numbers."
            )
        rows.append(
            [
                _parse_finite_float(cell, field_name=f"extrinsic_4x4[{row_idx}][{col_idx}]")
                for col_idx, cell in enumerate(row)
            ]
        )
    raw_rot: _Mat3 = (
        (rows[0][0], rows[0][1], rows[0][2]),
        (rows[1][0], rows[1][1], rows[1][2]),
        (rows[2][0], rows[2][1], rows[2][2]),
    )
    rot = _orthonormalize_rotation(raw_rot)
    pos: _Vec3 = (rows[0][3], rows[1][3], rows[2][3])
    return (rot, pos)


def _synthesize_default_trajectory(
    default_preset_id: str,
    frame_count: int,
) -> list[dict[str, Any]]:
    preset = default_preset_id.strip().lower()
    frames: list[dict[str, Any]] = []

    for frame_idx in range(frame_count):
        u = 0.0 if frame_count == 1 else frame_idx / (frame_count - 1)
        s = _smoothstep(u)
        fov_deg = DEFAULT_CAMERA_FOV_DEG
        pos: _Vec3
        rot_deg: _Vec3

        if preset == "dolly_pull_out":
            pos = (0.0, 0.0, _lerp(2.0, 3.4, s))
            rot_deg = (0.0, 0.0, 0.0)
        elif preset == "crash_zoom_in":
            ease_in = u * u * u
            pos = (0.0, 0.0, _lerp(3.0, 2.8, ease_in))
            rot_deg = (0.0, 0.0, 0.0)
            fov_deg = _lerp(46.0, 16.1, ease_in)
        elif preset == "vertigo_dolly_zoom":
            pos = (0.0, 0.0, _lerp(2.0, 3.8, u))
            rot_deg = (0.0, 0.0, 0.0)
            fov_deg = _lerp(53.1, 21.0, u)
        elif preset == "truck_left":
            pos = (_lerp(0.8, -0.8, s), 0.0, 3.0)
            rot_deg = (0.0, 0.0, 0.0)
        elif preset == "truck_right":
            pos = (_lerp(-0.8, 0.8, s), 0.0, 3.0)
            rot_deg = (0.0, 0.0, 0.0)
        elif preset == "pan_left":
            pos = (0.0, 0.0, 3.0)
            rot_deg = (0.0, _lerp(22.5, -22.5, s), 0.0)
            fov_deg = 27.0
        elif preset == "pan_right":
            pos = (0.0, 0.0, 3.0)
            rot_deg = (0.0, _lerp(-22.5, 22.5, s), 0.0)
            fov_deg = 27.0
        elif preset == "orbit_cw_180":
            angle = math.radians(180.0 * s)
            radius = 2.8
            pos = (-radius * math.sin(angle), 0.0, radius * math.cos(angle))
            rot_deg = (0.0, -math.degrees(angle), 0.0)
        elif preset == "orbit_ccw_180":
            angle = math.radians(-180.0 * s)
            radius = 2.8
            pos = (-radius * math.sin(angle), 0.0, radius * math.cos(angle))
            rot_deg = (0.0, -math.degrees(angle), 0.0)
        elif preset == "orbit_360_hero":
            angle = math.radians(360.0 * u)
            radius = 2.6
            pos = (-radius * math.sin(angle), 0.0, radius * math.cos(angle))
            rot_deg = (0.0, -math.degrees(angle), 0.0)
        elif preset == "low_arc_reveal":
            ease_out = 1.0 - (1.0 - u) ** 3
            angle = math.radians(90.0 * ease_out)
            radius = 2.5
            y = _lerp(-0.7, 0.4, ease_out)
            pos = (-radius * math.sin(angle), y, radius * math.cos(angle))
            rot_deg = _look_at_to_euler_deg(pos, (0.0, 0.1, 0.0), 0.0)
            fov_deg = 53.1
        elif preset == "crane_up_reveal":
            pos = (0.0, _lerp(0.0, 2.2, s), _lerp(3.0, 3.8, s))
            rot_deg = (_lerp(0.0, -28.0, s), 0.0, 0.0)
            fov_deg = 53.1
        elif preset == "crane_down_land":
            ease_out = 1.0 - (1.0 - u) ** 3
            pos = (0.0, _lerp(2.0, 0.0, ease_out), _lerp(3.6, 2.7, ease_out))
            rot_deg = (_lerp(-26.0, 0.0, ease_out), 0.0, 0.0)
            fov_deg = 53.1
        elif preset == "fpv_dive":
            ease_in = u * u
            pos = (_lerp(0.6, 0.0, ease_in), _lerp(2.6, 0.2, ease_in), _lerp(4.2, 1.4, ease_in))
            roll = 18.0 * math.sin(math.pi * u) + 8.0 * ease_in
            rot_deg = _look_at_to_euler_deg(pos, (0.0, 0.0, 0.0), roll)
            fov_deg = 53.1
        elif preset == "overhead_godseye":
            pos = (0.0, _lerp(1.6, 4.4, s), 0.0)
            rot_deg = (-90.0, 0.0, 0.0)
            fov_deg = 53.1
        elif preset == "locked_tripod":
            pos = (0.0, 0.0, 3.0)
            rot_deg = (0.0, 0.0, 0.0)
            fov_deg = 27.0
        elif preset == "handheld_doc":
            phase = 2.0 * math.pi * u
            pos = (
                0.04 * math.sin(phase * 1.5),
                0.03 * math.sin(phase * 2.0),
                3.0 + 0.02 * math.cos(phase),
            )
            rot_deg = (0.5 * math.sin(phase), 0.8 * math.cos(phase), 1.4 * math.sin(phase * 1.5))
        elif preset == "snorricam_chest":
            phase = 2.0 * math.pi * u
            pos = (0.03 * math.sin(phase * 2.0), 0.03 * math.cos(phase * 2.0), 1.1)
            rot_deg = (0.0, 0.0, 2.0 * math.sin(phase * 2.0))
            fov_deg = 53.1
        elif preset == "follow_behind":
            pos = (0.35, 0.15, _lerp(3.0, 1.0, u))
            rot_deg = (0.0, 0.0, 0.0)
        elif preset == "whip_pan_right":
            pos = (0.0, 0.0, 3.0)
            rot_deg = (0.0, _lerp(-35.0, 75.0, s), 0.0)
        elif preset == "dutch_tilt_roll":
            pos = (0.0, 0.0, _lerp(3.0, 2.6, s))
            rot_deg = (0.0, 0.0, _lerp(0.0, 24.0, s))
        elif preset == "bullet_time_freeze":
            angle = math.radians(150.0 * u)
            radius = 2.4
            pos = (-radius * math.sin(angle), 0.1, radius * math.cos(angle))
            rot_deg = (0.0, -math.degrees(angle), 0.0)
        elif preset == "rack_focus_push":
            pos = (0.0, 0.0, _lerp(3.2, 2.75, s))
            rot_deg = (0.0, 0.0, 0.0)
            fov_deg = 16.1
        else:
            pos = (0.0, 0.0, _lerp(3.0, 1.8, s))
            rot_deg = (0.0, 0.0, 0.0)

        rot_matrix = _euler_xyz_to_matrix(rot_deg[0], rot_deg[1], rot_deg[2])
        frames.append(
            {
                "frame": frame_idx,
                "fov_deg": _clean_float(fov_deg, digits=4),
                "extrinsic_4x4": _assemble_extrinsic_4x4(rot_matrix, pos),
            }
        )

    return frames


def build_extrinsic_trajectory(
    keyframes: list[dict[str, Any]] | None,
    frame_count: int,
    default_preset_id: str = "dolly_push_in",
) -> list[dict[str, Any]]:
    """Serialize 6-DoF camera keyframes into per-frame 4x4 [R|t] extrinsic matrices."""
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
        raise RequestValidationError("Trajectory frame_count must be a positive integer.")

    if keyframes is None or len(keyframes) == 0:
        return _synthesize_default_trajectory(default_preset_id, frame_count)

    if not isinstance(keyframes, list):
        raise RequestValidationError("camera_trajectory must be a list of keyframe objects.")

    keyframe_count = len(keyframes)
    raw_times: list[float] = []
    parsed_entries: list[tuple[float, _Vec3, float, _Vec3 | None, _Mat3, _Quat]] = []

    for idx, raw_kf in enumerate(keyframes):
        if not isinstance(raw_kf, dict):
            raise RequestValidationError(f"Trajectory keyframe {idx} must be an object.")

        default_t = 0.0 if keyframe_count == 1 else idx / (keyframe_count - 1)
        t_val = (
            _parse_finite_float(raw_kf["t"], field_name=f"keyframes[{idx}].t")
            if "t" in raw_kf and raw_kf["t"] is not None
            else default_t
        )
        raw_times.append(t_val)

        raw_fov = raw_kf.get("fov_deg")
        fov_deg = (
            _parse_finite_float(raw_fov, field_name=f"keyframes[{idx}].fov_deg")
            if raw_fov is not None
            else DEFAULT_CAMERA_FOV_DEG
        )
        if not (1.0 <= fov_deg <= 179.0):
            raise RequestValidationError(
                f"Trajectory keyframe {idx} fov_deg must be between 1.0 and 179.0."
            )

        if "extrinsic_4x4" in raw_kf and raw_kf["extrinsic_4x4"] is not None:
            rot_matrix, position = _parse_extrinsic_4x4(raw_kf["extrinsic_4x4"])
            rotation_deg: _Vec3 | None = None
        else:
            raw_pos = raw_kf.get("position")
            position = (
                _parse_vec3(raw_pos, field_name=f"keyframes[{idx}].position")
                if raw_pos is not None
                else (0.0, 0.0, 0.0)
            )
            if "rotation_deg" in raw_kf and raw_kf["rotation_deg"] is not None:
                rotation_deg = _parse_vec3(
                    raw_kf["rotation_deg"],
                    field_name=f"keyframes[{idx}].rotation_deg",
                )
            elif "look_at" in raw_kf and raw_kf["look_at"] is not None:
                look_at = _parse_vec3(
                    raw_kf["look_at"],
                    field_name=f"keyframes[{idx}].look_at",
                )
                roll_raw = raw_kf.get("roll_deg")
                roll_deg = (
                    _parse_finite_float(roll_raw, field_name=f"keyframes[{idx}].roll_deg")
                    if roll_raw is not None
                    else 0.0
                )
                rotation_deg = _look_at_to_euler_deg(position, look_at, roll_deg)
            else:
                roll_raw = raw_kf.get("roll_deg")
                roll_deg = (
                    _parse_finite_float(roll_raw, field_name=f"keyframes[{idx}].roll_deg")
                    if roll_raw is not None
                    else 0.0
                )
                rotation_deg = (0.0, 0.0, roll_deg)
            rot_matrix = _euler_xyz_to_matrix(rotation_deg[0], rotation_deg[1], rotation_deg[2])

        quaternion = _matrix_to_quaternion(rot_matrix)
        parsed_entries.append((t_val, position, fov_deg, rotation_deg, rot_matrix, quaternion))

    min_t = min(raw_times)
    max_t = max(raw_times)
    needs_rescale = min_t < 0.0 or max_t > 1.0
    span_t = max_t - min_t

    normalized_keyframes: list[_ParsedKeyframe] = []
    for t_val, position, fov_deg, rotation_deg, rot_matrix, quaternion in parsed_entries:
        norm_t = (0.0 if span_t <= 1e-12 else (t_val - min_t) / span_t) if needs_rescale else t_val
        normalized_keyframes.append(
            _ParsedKeyframe(
                t=norm_t,
                position=position,
                fov_deg=fov_deg,
                rotation_deg=rotation_deg,
                rotation_matrix=rot_matrix,
                quaternion=quaternion,
            )
        )

    normalized_keyframes.sort(key=lambda item: item.t)

    trajectory: list[dict[str, Any]] = []
    for frame_idx in range(frame_count):
        u = 0.0 if frame_count == 1 else frame_idx / (frame_count - 1)
        if u <= normalized_keyframes[0].t or len(normalized_keyframes) == 1:
            kf = normalized_keyframes[0]
            rot_mat = kf.rotation_matrix
            pos = kf.position
            fov = kf.fov_deg
        elif u >= normalized_keyframes[-1].t:
            kf = normalized_keyframes[-1]
            rot_mat = kf.rotation_matrix
            pos = kf.position
            fov = kf.fov_deg
        else:
            seg_idx = 0
            for candidate_idx in range(len(normalized_keyframes) - 1):
                if normalized_keyframes[candidate_idx + 1].t >= u:
                    seg_idx = candidate_idx
                    break
            kf0 = normalized_keyframes[seg_idx]
            kf1 = normalized_keyframes[seg_idx + 1]
            seg_span = kf1.t - kf0.t
            alpha = 0.0 if seg_span <= 1e-12 else (u - kf0.t) / seg_span
            factor = _smoothstep(alpha)
            pos = _lerp_vec3(kf0.position, kf1.position, factor)
            fov = _lerp(kf0.fov_deg, kf1.fov_deg, factor)

            if kf0.rotation_deg is not None and kf1.rotation_deg is not None:
                interp_euler = _lerp_vec3(kf0.rotation_deg, kf1.rotation_deg, factor)
                rot_mat = _euler_xyz_to_matrix(interp_euler[0], interp_euler[1], interp_euler[2])
            elif factor <= 0.0:
                rot_mat = kf0.rotation_matrix
            elif factor >= 1.0:
                rot_mat = kf1.rotation_matrix
            else:
                interp_quat = _slerp_quaternion(kf0.quaternion, kf1.quaternion, factor)
                rot_mat = _quaternion_to_matrix(interp_quat)

        trajectory.append(
            {
                "frame": frame_idx,
                "fov_deg": _clean_float(fov, digits=4),
                "extrinsic_4x4": _assemble_extrinsic_4x4(rot_mat, pos),
            }
        )

    return trajectory


def _scale_dimensions_for_ceiling(
    width: int,
    height: int,
    *,
    max_long: int,
    max_short: int,
    stride: int = 16,
) -> tuple[int, int]:
    if (
        stride == 16
        and (max_long, max_short) == (832, 480)
        and (width, height) in _HIGH_TO_LOW_DIM_MAP
    ):
        return _HIGH_TO_LOW_DIM_MAP[(width, height)]

    safe_w = max(stride, width)
    safe_h = max(stride, height)
    aligned_long = (max_long // stride) * stride
    aligned_short = (max_short // stride) * stride

    if safe_w > safe_h:
        limit_w, limit_h = aligned_long, aligned_short
    elif safe_h > safe_w:
        limit_w, limit_h = aligned_short, aligned_long
    else:
        limit_w, limit_h = aligned_short, aligned_short

    scale = min(1.0, limit_w / safe_w, limit_h / safe_h)
    target_w = min(limit_w, snap_to_stride(round(safe_w * scale), stride))
    target_h = min(limit_h, snap_to_stride(round(safe_h * scale), stride))
    return (target_w, target_h)


def resolve_seedvr2_dimensions(
    output_resolution: Literal["1080p", "2k"],
    aspect_ratio: str,
) -> tuple[int, int]:
    """Resolve exact SeedVR2 target upscale dimensions for 1080p or 2K delivery."""
    if output_resolution == "1080p":
        table = _SEEDVR2_1080P_DIMS
        max_long, max_short = 1920, 1080
    elif output_resolution == "2k":
        table = _SEEDVR2_2K_DIMS
        max_long, max_short = 2560, 1440
    else:
        raise RequestValidationError(
            f"Unsupported SeedVR2 output_resolution: {output_resolution!r}. "
            "Expected '1080p' or '2k'."
        )

    cleaned_ratio = aspect_ratio.strip() if isinstance(aspect_ratio, str) else "16:9"
    if cleaned_ratio in table:
        return table[cleaned_ratio]

    if ":" in cleaned_ratio:
        w_part, _, h_part = cleaned_ratio.partition(":")
        try:
            ratio_w = float(w_part)
            ratio_h = float(h_part)
        except ValueError:
            return table["16:9"]
        if ratio_w > 0.0 and ratio_h > 0.0:
            if ratio_w > ratio_h:
                limit_w, limit_h = max_long, max_short
            elif ratio_h > ratio_w:
                limit_w, limit_h = max_short, max_long
            else:
                limit_w, limit_h = max_short, max_short
            scale = min(limit_w / ratio_w, limit_h / ratio_h)
            snapped_w = min(limit_w, snap_to_stride(round(ratio_w * scale), 4))
            snapped_h = min(limit_h, snap_to_stride(round(ratio_h * scale), 4))
            return (snapped_w, snapped_h)

    return table["16:9"]


def _resolve_output_resolution(raw_value: Any) -> OutputResolution | None:
    if raw_value is None:
        return None
    if not isinstance(raw_value, str):
        raise RequestValidationError(
            f"Unsupported output_resolution value: {raw_value!r}. "
            "Expected one of: 480p, 720p, 1080p, 2k."
        )
    cleaned = raw_value.strip().lower()
    if not cleaned:
        return None
    if cleaned == "480p":
        return "480p"
    if cleaned == "720p":
        return "720p"
    if cleaned == "1080p":
        return "1080p"
    if cleaned == "2k":
        return "2k"
    raise RequestValidationError(
        f"Unsupported output_resolution value: '{cleaned}'. Expected one of: 480p, 720p, 1080p, 2k."
    )


def _resolve_upscale_engine(raw_value: Any) -> UpscaleEngine:
    if raw_value is None:
        return "seedvr2_3b"
    if not isinstance(raw_value, str):
        raise RequestValidationError(
            f"Unsupported upscale_engine value: {raw_value!r}. "
            "Expected one of: seedvr2_3b, seedvr2_7b, realesrgan."
        )
    cleaned = raw_value.strip().lower()
    if not cleaned or cleaned == "seedvr2_3b":
        return "seedvr2_3b"
    if cleaned == "seedvr2_7b":
        return "seedvr2_7b"
    if cleaned == "realesrgan":
        return "realesrgan"
    raise RequestValidationError(
        f"Unsupported upscale_engine value: '{cleaned}'. "
        "Expected one of: seedvr2_3b, seedvr2_7b, realesrgan."
    )


def resolve_s2v_dimensions(
    *,
    aspect_ratio: str | None,
    tier: HardwareTierId,
    raw_width: Any = None,
    raw_height: Any = None,
) -> tuple[int, int]:
    """Resolve 16-stride Wan 2.2 S2V dimensions capped at 1024 (16G+) or 768 (8 to 12G)."""
    is_high_tier = tier in {"tier_std_16g", "tier_pro_24g"}
    max_dim = 1024 if is_high_tier else 768
    default_square = (768, 768) if is_high_tier else (512, 512)

    if (
        isinstance(raw_width, int)
        and not isinstance(raw_width, bool)
        and isinstance(raw_height, int)
        and not isinstance(raw_height, bool)
        and raw_width > 0
        and raw_height > 0
    ):
        scale = min(1.0, max_dim / max(raw_width, raw_height))
        target_w = min(max_dim, snap_to_stride(round(raw_width * scale), 16))
        target_h = min(max_dim, snap_to_stride(round(raw_height * scale), 16))
        return (max(64, target_w), max(64, target_h))

    if not isinstance(aspect_ratio, str) or not aspect_ratio.strip():
        return default_square

    cleaned = aspect_ratio.strip()
    table = _S2V_HIGH_DIMS if is_high_tier else _S2V_LOW_DIMS
    if cleaned in table:
        return table[cleaned]

    if ":" in cleaned:
        w_part, _, h_part = cleaned.partition(":")
        try:
            ratio_w = float(w_part)
            ratio_h = float(h_part)
        except ValueError:
            return default_square
        if ratio_w > 0.0 and ratio_h > 0.0:
            scale = max_dim / max(ratio_w, ratio_h)
            snapped_w = min(max_dim, snap_to_stride(round(ratio_w * scale), 16))
            snapped_h = min(max_dim, snap_to_stride(round(ratio_h * scale), 16))
            return (max(64, snapped_w), max(64, snapped_h))

    return default_square


def _resolve_dimensions_for_tier(
    *,
    aspect_ratio: str,
    spec: _TierSpec,
    stride: int,
    raw_width: Any,
    raw_height: Any,
    output_resolution: OutputResolution | None = None,
) -> tuple[int, int]:
    max_long = min(spec.max_long, 832) if output_resolution == "480p" else spec.max_long
    max_short = min(spec.max_short, 480) if output_resolution == "480p" else spec.max_short
    aligned_long = (max_long // stride) * stride
    aligned_short = (max_short // stride) * stride

    if (
        isinstance(raw_width, int)
        and not isinstance(raw_width, bool)
        and isinstance(raw_height, int)
        and not isinstance(raw_height, bool)
        and raw_width > 0
        and raw_height > 0
    ):
        snapped_w = snap_to_stride(raw_width, stride)
        snapped_h = snap_to_stride(raw_height, stride)
        if raw_width > raw_height:
            limit_w, limit_h = aligned_long, aligned_short
        elif raw_height > raw_width:
            limit_w, limit_h = aligned_short, aligned_long
        else:
            limit_w, limit_h = aligned_short, aligned_short
        if snapped_w <= limit_w and snapped_h <= limit_h:
            return (snapped_w, snapped_h)
        return _scale_dimensions_for_ceiling(
            raw_width,
            raw_height,
            max_long=max_long,
            max_short=max_short,
            stride=stride,
        )

    is_high_tier = max_long >= 1280
    if stride == 32:
        table = _LTX_HIGH_DIMS if is_high_tier else _LTX_LOW_DIMS
    else:
        table = _WAN_HIGH_DIMS if is_high_tier else _WAN_LOW_DIMS
    if aspect_ratio in table:
        return table[aspect_ratio]

    if ":" in aspect_ratio:
        w_part, _, h_part = aspect_ratio.partition(":")
        try:
            ratio_w = float(w_part)
            ratio_h = float(h_part)
        except ValueError:
            return (aligned_long, aligned_short)
        if ratio_w > 0.0 and ratio_h > 0.0:
            if ratio_w > ratio_h:
                limit_w, limit_h = aligned_long, aligned_short
            elif ratio_h > ratio_w:
                limit_w, limit_h = aligned_short, aligned_long
            else:
                limit_w, limit_h = aligned_short, aligned_short
            scale = min(limit_w / ratio_w, limit_h / ratio_h)
            snapped_w = min(limit_w, snap_to_stride(round(ratio_w * scale), stride))
            snapped_h = min(limit_h, snap_to_stride(round(ratio_h * scale), stride))
            return (snapped_w, snapped_h)

    return (aligned_long, aligned_short)


def _resolve_visual_style(raw_value: Any) -> VisualStyle:
    if raw_value is None:
        return "custom_raw"
    if not isinstance(raw_value, str):
        raise RequestValidationError(
            f"Unsupported visual_style value: {raw_value!r}. Expected one of: "
            "live_action_realism, anime_2d, cgi_3d, cartoon_stylized, custom_raw."
        )
    cleaned = raw_value.strip()
    if cleaned == "live_action_realism":
        return "live_action_realism"
    if cleaned == "anime_2d":
        return "anime_2d"
    if cleaned == "cgi_3d":
        return "cgi_3d"
    if cleaned == "cartoon_stylized":
        return "cartoon_stylized"
    if cleaned == "custom_raw":
        return "custom_raw"
    raise RequestValidationError(
        f"Unsupported visual_style value: '{cleaned}'. Expected one of: "
        "live_action_realism, anime_2d, cgi_3d, cartoon_stylized, custom_raw."
    )


def apply_visual_style(
    positive_prompt: str,
    negative_prompt: str,
    visual_style: VisualStyle,
    subtle_film_grain: bool = False,
    *,
    use_default_negative_if_empty: bool = True,
) -> tuple[str, str]:
    """Shape positive and negative prompts according to the selected visual style mode."""
    if not isinstance(visual_style, str) or visual_style not in _VALID_VISUAL_STYLES:
        raise RequestValidationError(
            f"Unsupported visual_style value: {visual_style!r}. Expected one of: "
            "live_action_realism, anime_2d, cgi_3d, cartoon_stylized, custom_raw."
        )

    pos_addition, neg_addition = _VISUAL_STYLE_PROFILES[visual_style]
    if visual_style == "live_action_realism" and subtle_film_grain:
        pos_addition = f"{pos_addition}, {_LIVE_ACTION_FILM_GRAIN_CUE}"

    base_positive = positive_prompt.strip()
    if pos_addition:
        styled_positive = f"{base_positive}, {pos_addition}" if base_positive else pos_addition
    else:
        styled_positive = base_positive

    base_negative = (
        negative_prompt.strip() or DEFAULT_NEGATIVE_PROMPT
        if use_default_negative_if_empty
        else negative_prompt.strip()
    )
    if neg_addition:
        styled_negative = f"{base_negative}, {neg_addition}" if base_negative else neg_addition
    else:
        styled_negative = base_negative

    return (styled_positive, styled_negative)


def _compose_positive_prompt(
    *,
    prefix: str,
    lens_mm: int,
    speed_curve: str,
    subject_prompt: str,
    suffix: str,
    trigger_phrase: str = "",
) -> str:
    lens_cue = _LENS_CUES.get(lens_mm, f"{lens_mm}mm cinema lens")
    speed_cue = _SPEED_CURVE_CUES.get(speed_curve, "smooth ease-in-out ramped camera motion")
    cleaned_trigger = trigger_phrase.strip()
    parts: list[str] = []
    if cleaned_trigger:
        lower_trigger = cleaned_trigger.lower()
        if lower_trigger not in prefix.lower() and lower_trigger not in subject_prompt.lower():
            parts.append(cleaned_trigger)
    for part in (prefix, lens_cue, speed_cue, subject_prompt, suffix):
        if part and part.strip():
            parts.append(part.strip())
    return ", ".join(parts)


def _resolve_sampling_config(
    spec: _TierSpec,
    quality_mode: str,
) -> tuple[bool, int, float]:
    # LightX2V step-distillation LoRA requires low CFG (~1.5); higher CFG causes burnt-out frames.
    use_distill = spec.always_distill or quality_mode == "fast_draft"
    if quality_mode == "high":
        steps = spec.high_steps
    elif quality_mode == "standard":
        steps = spec.standard_steps
    else:
        steps = spec.draft_steps
    cfg = DISTILL_CFG_SCALE if use_distill else QUALITY_CFG_SCALE
    return (use_distill, steps, cfg)


def _compute_workflow_hash(graph: dict[str, Any]) -> str:
    clean_graph = {key: value for key, value in graph.items() if not key.startswith("_")}
    canonical_json = json.dumps(clean_graph, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _validate_media_filename(raw_name: str, *, field_label: str) -> str:
    name = raw_name.strip()
    if (
        not name
        or "\x00" in raw_name
        or "/" in name
        or "\\" in name
        or ":" in name
        or ".." in name
        or name in {".", ".."}
    ):
        raise RequestValidationError(f"{field_label} must be non-empty without path separators.")
    return name


def _parse_interpolate_fps(raw_value: Any) -> int:
    if raw_value is None or raw_value == 0:
        return 0
    if isinstance(raw_value, bool) or not isinstance(raw_value, int):
        raise RequestValidationError(
            f"Unsupported interpolate_fps value: {raw_value!r}. Expected 0, 24, 48, or 60."
        )
    if raw_value not in VALID_INTERPOLATE_FPS:
        raise RequestValidationError(
            f"Unsupported interpolate_fps value: {raw_value}. Expected 0, 24, 48, or 60."
        )
    return raw_value


_AMBIENT_FALLBACK_PROMPT = (
    "natural environmental room tone and subtle grounded ambient foley "
    "matching visible on-screen motion"
)
_CAMERA_AND_VISUAL_JARGON_RE = re.compile(
    r"(?i)"
    r"(?:"
    r"\b(?:smooth(?:ly)?|slow(?:ly)?|fast|steady|steadily|gradual(?:ly)?|dramatic(?:ally)?|"
    r"cinematic|subtle|continuous(?:ly)?|gentle|gently)?\s*"
    r"(?:dolly\s+push[- ]?in|dolly\s+pull[- ]?out|dolly\s+zoom|vertigo\s+dolly\s+zoom|"
    r"push[- ]?in\s+camera|pull[- ]?out\s+camera|camera\s+push[- ]?in|camera\s+pull[- ]?out|"
    r"push[- ]?in|pull[- ]?out|crash\s+zoom(?:\s+in)?|whip\s+pan(?:\s+(?:left|right))?|"
    r"dutch\s+tilt(?:\s+roll)?|rack\s+focus(?:\s+push)?|low\s+arc\s+reveal|"
    r"crane\s+up(?:\s+reveal)?|crane\s+down(?:\s+land)?|overhead\s+godseye|"
    r"locked\s+tripod|handheld\s+doc(?:umentary)?|snorricam(?:\s+chest)?|"
    r"bullet\s+time(?:\s+freeze)?|fpv\s+dive|orbit\s+(?:cw|ccw)?\s*(?:180|360)?(?:\s+hero)?|"
    r"truck\s+(?:left|right)|pan\s+(?:left|right)|tilt\s+(?:up|down)|follow\s+behind)"
    r"(?:\s+(?:camera|shot|motion|movement|move|reveal))?"
    r"(?:\s+(?:on|of|from|around|across|over|toward|towards|into|through))?\b"
    r"|"
    r"\b(?:steady\s+linear|gradual\s+ease[- ]?in\s+accelerating|"
    r"smooth\s+ease[- ]?out\s+decelerating|smooth\s+ease[- ]?in[- ]?out\s+ramped)\s+"
    r"camera\s+motion\b"
    r"|"
    r"\b(?:(?:smoothly|slowly|gently|steadily|gradually|softly)\s+)?"
    r"(?:camera\s+(?:movement|motion|move|moves|gliding|tracking|panning|tilting|"
    r"orbiting|dollying|pushing|pulling|following|zooming|sweeping|drifting|rising|descending)|"
    r"(?:tracking|establishing|wide|medium|close[- ]?up|extreme\s+close[- ]?up|"
    r"medium\s+close[- ]?up|long|aerial|drone|pov)\s+shot|"
    r"camera\s+rig|steadicam|gimbal|handheld|tripod|dolly|crane|orbiting|orbit|"
    r"panning|pan|tilting|tilt|zooming|zoom|slow\s+motion|slow[- ]?mo|"
    r"time[- ]?lapse|hyperlapse|camera)"
    r"(?:\s+(?:on|of|from|around|across|over|toward|towards))?\b"
    r"|"
    r"\b(?:\d{2,3}\s*mm(?:\s+(?:wide[- ]?angle|cinema|cine|normal|prime|telephoto|"
    r"anamorphic|macro|vintage))?(?:\s+(?:lens|film(?:\s+photography|\s+grain)?))?|"
    r"(?:wide[- ]?angle|cinema|cine|normal|prime|telephoto|anamorphic)\s+lens|"
    r"(?:realistic\s+)?(?:optical\s+)?(?:shallow\s+)?depth\s+of\s+field|"
    r"bokeh|anamorphic\s+flare|lens\s+flare|vignette)\b"
    r"|"
    r"\b(?:photorealistic|hyper[- ]?realistic|ultra[- ]?realistic|live[- ]?action|"
    r"ultra[- ]?detailed|highly\s+detailed|intricate\s+details?|masterpiece|"
    r"best\s+quality|high\s+resolution|high\s+quality|4k|8k|uhd|hdr|raw\s+photo|"
    r"cinematography|cinematic|cinema|film\s+still|subtle\s+natural\s+35mm\s+film\s+grain|"
    r"film\s+grain|natural\s+motion\s+blur|motion\s+blur|consistent\s+lighting|"
    r"cinematic\s+lighting|dramatic\s+lighting|studio\s+lighting|"
    r"volumetric\s+(?:studio\s+)?lighting|natural\s+lighting|soft\s+lighting|"
    r"color\s+grading|color\s+graded|sharp\s+focus|crisp\s+focus|"
    r"octane\s+render|unreal\s+engine|ray\s+traced|3d\s+cgi|cel[- ]?shaded|"
    r"2d\s+anime(?:\s+film\s+aesthetic)?|physically\s+based\s+shaders|"
    r"authentic\s+skin\s+and\s+material\s+textures|detailed\s+sculpted\s+surfaces)\b"
    r"|"
    r"\b(?:continuous(?:ly)?\s+|steady\s+|steadily\s+|slow(?:ly)?\s+|"
    r"rhythmic(?:ally)?\s+|heavy\s+|soft\s+|loud\s+|echoing\s+|brisk(?:ly)?\s+)?"
    r"(?:footsteps?|walking(?:\s+(?:forward|backward|slowly|steadily|continuously|"
    r"away|ahead))?|strolling(?:\s+(?:forward|slowly))?|striding(?:\s+forward)?|"
    r"marching(?:\s+forward)?|pacing(?:\s+(?:back\s+and\s+forth|slowly|around))?)\b"
    r")"
)
_LEADING_DANGLING_WORDS_RE = re.compile(
    r"(?i)^(?:(?:and|or|with|of|on|from|to|toward|towards|into|through|across|"
    r"down|along|around|over|for|by)\b\s*)+"
)
_TRAILING_DANGLING_WORDS_RE = re.compile(
    r"(?i)(?:\s*\b(?:and|or|with|of|on|from|to|toward|towards|into|through|across|"
    r"down|along|around|over|for|by|a|an|the))+$"
)
_EMPTY_CLAUSE_TOKENS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "with",
        "of",
        "on",
        "in",
        "at",
        "to",
        "for",
        "from",
        "by",
        "as",
        "into",
        "onto",
        "over",
        "around",
        "through",
        "across",
        "down",
        "along",
        "shot",
        "scene",
        "view",
        "frame",
        "lens",
        "motion",
        "movement",
        "lighting",
    }
)


def build_grounded_ambient_audio_prompt(
    scene_prompt: str,
    visual_style: str = "custom_raw",
) -> str:
    """Build a grounded ambient audio prompt by stripping camera and visual render jargon."""
    if not isinstance(scene_prompt, str) or not scene_prompt.strip():
        return _AMBIENT_FALLBACK_PROMPT

    working = scene_prompt
    style_key = visual_style.strip() if isinstance(visual_style, str) else "custom_raw"
    if style_key == "live_action_realism":
        style_pos = _VISUAL_STYLE_PROFILES["live_action_realism"][0]
    elif style_key == "anime_2d":
        style_pos = _VISUAL_STYLE_PROFILES["anime_2d"][0]
    elif style_key == "cgi_3d":
        style_pos = _VISUAL_STYLE_PROFILES["cgi_3d"][0]
    elif style_key == "cartoon_stylized":
        style_pos = _VISUAL_STYLE_PROFILES["cartoon_stylized"][0]
    else:
        style_pos = ""

    if style_pos:
        for style_phrase in (style_pos, _LIVE_ACTION_FILM_GRAIN_CUE):
            for fragment in style_phrase.split(","):
                cleaned_frag = fragment.strip()
                if cleaned_frag:
                    working = re.sub(rf"(?i)\b{re.escape(cleaned_frag)}\b", " ", working)

    stripped = _CAMERA_AND_VISUAL_JARGON_RE.sub(" ", working)
    cleaned_clauses: list[str] = []
    for raw_clause in re.split(r"[,;\n]+", stripped):
        clause = re.sub(r"\s+", " ", raw_clause).strip(" \t\r\n.,;:-/")
        clause = _LEADING_DANGLING_WORDS_RE.sub("", clause).strip(" \t\r\n.,;:-/")
        clause = _TRAILING_DANGLING_WORDS_RE.sub("", clause).strip(" \t\r\n.,;:-/")
        if not clause:
            continue
        words = [token.lower() for token in re.findall(r"[A-Za-z0-9]+", clause)]
        if not words or all(word in _EMPTY_CLAUSE_TOKENS for word in words):
            continue
        cleaned_clauses.append(clause)

    cleaned_setting = ", ".join(cleaned_clauses).strip()
    if not cleaned_setting:
        return _AMBIENT_FALLBACK_PROMPT

    return (
        f"natural environmental room tone and grounded ambient sound for {cleaned_setting}, "
        "subtle synchronized foley matching visible motion only"
    )


def _resolve_audio_settings(
    params: dict[str, Any],
    engine_backend: str,
) -> tuple[AudioMode, str, str, int, float, bool]:
    raw_mode = params.get("audio_mode")
    if raw_mode is None:
        audio_mode_str = "off"
    elif isinstance(raw_mode, str):
        audio_mode_str = raw_mode.strip()
    else:
        raise RequestValidationError(
            f"Unsupported audio_mode value: {raw_mode!r}. Expected 'off', 'mmaudio', or "
            "'ltx_native'."
        )

    if audio_mode_str not in _VALID_AUDIO_MODES:
        raise RequestValidationError(
            f"Unsupported audio_mode value: '{audio_mode_str}'. Expected 'off', 'mmaudio', or "
            "'ltx_native'."
        )

    legacy_enable_audio = bool(params.get("enable_audio", False))
    if legacy_enable_audio and audio_mode_str == "off" and engine_backend != S2V_BACKEND:
        audio_mode_str = "ltx_native" if engine_backend == "ltx_i2v" else "mmaudio"

    if audio_mode_str == "ltx_native" and engine_backend != "ltx_i2v":
        raise RequestValidationError("LTX native audio mode requires the ltx_i2v engine backend.")

    audio_mode: AudioMode
    if audio_mode_str == "mmaudio":
        audio_mode = "mmaudio"
    elif audio_mode_str == "ltx_native":
        audio_mode = "ltx_native"
    else:
        audio_mode = "off"

    raw_audio_prompt = params.get("audio_prompt")
    audio_prompt = raw_audio_prompt.strip() if isinstance(raw_audio_prompt, str) else ""

    raw_audio_neg = params.get("audio_negative_prompt")
    audio_negative_prompt = (
        raw_audio_neg.strip()
        if isinstance(raw_audio_neg, str) and raw_audio_neg.strip()
        else DEFAULT_AUDIO_NEGATIVE_PROMPT
    )

    audio_steps = max(
        MIN_AUDIO_STEPS,
        min(MAX_AUDIO_STEPS, _as_int(params.get("audio_steps"), DEFAULT_AUDIO_STEPS)),
    )

    raw_audio_cfg = _as_float(params.get("audio_cfg"), DEFAULT_AUDIO_CFG)
    if not math.isfinite(raw_audio_cfg):
        raw_audio_cfg = DEFAULT_AUDIO_CFG
    audio_cfg = round(max(MIN_AUDIO_CFG, min(MAX_AUDIO_CFG, raw_audio_cfg)), 4)

    enable_audio = audio_mode != "off"
    return (
        audio_mode,
        audio_prompt,
        audio_negative_prompt,
        audio_steps,
        audio_cfg,
        enable_audio,
    )


def _build_vae_decode_node(
    *,
    samples_ref: list[Any],
    vae_ref: list[Any],
    tiled: bool,
) -> dict[str, Any]:
    if tiled:
        return {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": samples_ref,
                "vae": vae_ref,
                "tile_size": TILED_DECODE_TILE_SIZE,
                "overlap": TILED_DECODE_OVERLAP,
                "temporal_size": TILED_DECODE_TEMPORAL_SIZE,
                "temporal_overlap": TILED_DECODE_TEMPORAL_OVERLAP,
            },
            "_meta": {"title": "VAE Decode (Tiled)"},
        }
    return {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": samples_ref,
            "vae": vae_ref,
        },
        "_meta": {"title": "VAE Decode"},
    }


def _inject_post_render_enhancements(
    *,
    graph: dict[str, Any],
    decode_node_id: str,
    combine_node_id: str,
    base_fps: int,
    upscale_2x: bool,
    interpolate_fps: int,
    required_model_ids: list[str],
) -> tuple[int, int | None]:
    current_image_ref: list[Any] = [decode_node_id, 0]
    output_fps = base_fps
    rife_multiplier: int | None = None

    if upscale_2x:
        # Real-ESRGAN x4plus upscales 4x; a 0.5x Lanczos pass yields clean 2x output dimensions.
        graph["40"] = {
            "class_type": "UpscaleModelLoader",
            "inputs": {
                "model_name": REALESRGAN_MODEL_FILENAME,
            },
            "_meta": {"title": "Load Real-ESRGAN 4x Spatial Upscaler"},
        }
        graph["41"] = {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {
                "upscale_model": ["40", 0],
                "image": current_image_ref,
            },
            "_meta": {"title": "Upscale Frames 4x (Real-ESRGAN)"},
        }
        graph["42"] = {
            "class_type": "ImageScaleBy",
            "inputs": {
                "image": ["41", 0],
                "upscale_method": "lanczos",
                "scale_by": 0.5,
            },
            "_meta": {"title": "Downscale 0.5x Lanczos for Net 2x Output"},
        }
        current_image_ref = ["42", 0]
        if REALESRGAN_MODEL_ID not in required_model_ids:
            required_model_ids.append(REALESRGAN_MODEL_ID)

    if interpolate_fps in VALID_INTERPOLATE_FPS:
        rife_multiplier = max(2, round(interpolate_fps / base_fps))
        graph["43"] = {
            "class_type": "RIFE VFI",
            "inputs": {
                "ckpt_name": RIFE_MODEL_FILENAME,
                "frames": current_image_ref,
                "clear_cache_after_n_frames": 10,
                "multiplier": rife_multiplier,
                "fast_mode": True,
                "ensemble": True,
                "scale_factor": 1.0,
            },
            "_meta": {"title": f"RIFE v4 Frame Interpolation ({interpolate_fps} fps)"},
        }
        current_image_ref = ["43", 0]
        output_fps = interpolate_fps
        if RIFE_MODEL_ID not in required_model_ids:
            required_model_ids.append(RIFE_MODEL_ID)

    graph[combine_node_id]["inputs"]["images"] = current_image_ref
    graph[combine_node_id]["inputs"]["frame_rate"] = output_fps
    return (output_fps, rife_multiplier)


def _append_post_render_signature(
    base_signature: str,
    *,
    upscale_2x: bool,
    interpolate_fps: int,
) -> str:
    parts = [base_signature]
    if upscale_2x:
        parts.append("upscale_2x")
    if interpolate_fps in VALID_INTERPOLATE_FPS:
        parts.append(f"rife_{interpolate_fps}fps")
    return "|".join(parts)


def _validate_character_ref_filenames(
    character_ref_filenames: list[str] | None,
) -> list[str]:
    if character_ref_filenames is None:
        return []
    if len(character_ref_filenames) > MAX_CHARACTER_REFS:
        raise RequestValidationError(
            f"At most {MAX_CHARACTER_REFS} character reference filenames are allowed."
        )
    cleaned: list[str] = []
    for raw_name in character_ref_filenames:
        if not isinstance(raw_name, str):
            raise RequestValidationError("Character reference filename must be a string.")
        cleaned.append(
            _validate_media_filename(raw_name, field_label="Character reference filename")
        )
    return cleaned


def _resolve_start_frame_dimensions(
    *,
    aspect_ratio: str,
    tier: HardwareTierId,
    use_sdxl: bool,
    use_realvisxl: bool = False,
) -> tuple[int, int]:
    if use_realvisxl:
        if tier == "tier_low_8g":
            table = _STARTFRAME_SDXL_LOW_DIMS
            max_long, max_short, max_square = 832, 480, 512
        elif tier == "tier_mid_12g":
            table = _STARTFRAME_SDXL_HIGH_DIMS
            max_long, max_short, max_square = 1024, 1024, 1024
        else:
            table = _STARTFRAME_FLUX_HIGH_DIMS
            max_long, max_short, max_square = 1280, 720, 1024
    elif use_sdxl:
        if tier == "tier_low_8g":
            table = _STARTFRAME_SDXL_LOW_DIMS
            max_long, max_short, max_square = 832, 480, 512
        else:
            table = _STARTFRAME_SDXL_HIGH_DIMS
            max_long, max_short, max_square = 1024, 1024, 1024
    elif tier in {"tier_std_16g", "tier_pro_24g"}:
        table = _STARTFRAME_FLUX_HIGH_DIMS
        max_long, max_short, max_square = 1280, 720, 1024
    else:
        table = _STARTFRAME_FLUX_LOW_DIMS
        max_long, max_short, max_square = 832, 480, 640

    if aspect_ratio in table:
        return table[aspect_ratio]

    if ":" in aspect_ratio:
        w_part, _, h_part = aspect_ratio.partition(":")
        try:
            ratio_w = float(w_part)
            ratio_h = float(h_part)
        except ValueError:
            return table["16:9"]
        if ratio_w > 0.0 and ratio_h > 0.0:
            if ratio_w > ratio_h:
                limit_w, limit_h = max_long, max_short
            elif ratio_h > ratio_w:
                limit_w, limit_h = max_short, max_long
            else:
                limit_w, limit_h = max_square, max_square
            scale = min(limit_w / ratio_w, limit_h / ratio_h)
            snapped_w = min(limit_w, snap_to_stride(round(ratio_w * scale), 16))
            snapped_h = min(limit_h, snap_to_stride(round(ratio_h * scale), 16))
            return (snapped_w, snapped_h)

    return table["16:9"]


def _inject_character_reference_loads(
    graph: dict[str, Any],
    ref_filenames: list[str],
) -> list[Any]:
    load_node_ids: list[str] = []
    for idx, filename in enumerate(ref_filenames):
        node_id = str(20 + idx)
        graph[node_id] = {
            "class_type": "LoadImage",
            "inputs": {
                "image": filename,
                "upload": "image",
            },
            "_meta": {"title": f"Load Character Reference {idx + 1}"},
        }
        load_node_ids.append(node_id)

    current_image_ref: list[Any] = [load_node_ids[0], 0]
    for batch_idx, next_node_id in enumerate(load_node_ids[1:]):
        batch_node_id = str(25 + batch_idx)
        graph[batch_node_id] = {
            "class_type": "ImageBatch",
            "inputs": {
                "image1": current_image_ref,
                "image2": [next_node_id, 0],
            },
            "_meta": {"title": f"Batch Character Reference {batch_idx + 2}"},
        }
        current_image_ref = [batch_node_id, 0]
    return current_image_ref


def compute_oom_fallback(tier: HardwareTierId, width: int, height: int) -> dict[str, Any]:
    """Compute the next safer tier, resolution, quantization, and decode-only tiled VAE profile."""
    if tier in {"tier_pro_24g", "tier_std_16g"}:
        target_w, target_h = _scale_dimensions_for_ceiling(
            width,
            height,
            max_long=832,
            max_short=480,
            stride=16,
        )
        return {
            "next_tier": "tier_mid_12g",
            "tier_profile": "tier_mid_12g",
            "width": target_w,
            "height": target_h,
            "quantization": "Q5_K_M",
            "tiled_vae_decode": True,
            "tiled_vae_encode": False,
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
            stride=16,
        )
        return {
            "next_tier": "tier_low_8g",
            "tier_profile": "tier_low_8g",
            "width": target_w,
            "height": target_h,
            "quantization": "Q4_K_M",
            "tiled_vae_decode": True,
            "tiled_vae_encode": False,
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
        "next_tier": "tier_low_8g",
        "tier_profile": "tier_low_8g",
        "width": reduced_w,
        "height": reduced_h,
        "quantization": "Q4_K_M",
        "tiled_vae_decode": True,
        "tiled_vae_encode": False,
        "quality_mode": "fast_draft",
        "duration_sec": 3,
        "label": f"Retry at {reduced_w}x{reduced_h} 3s (Low-VRAM Safe Mode)",
        "reason": "Reduced canvas dimensions and clip length for tight 8 GB VRAM headroom.",
    }


class WorkflowCompiler:
    """Compiles high-level RigSlate shot controls into parameterized ComfyUI API graphs."""

    WAN21_TEMPLATE_NAME: ClassVar[str] = WAN21_TEMPLATE_NAME
    FLF2V_FP8_TEMPLATE_NAME: ClassVar[str] = FLF2V_FP8_TEMPLATE_NAME
    FLF2V_GGUF_TEMPLATE_NAME: ClassVar[str] = FLF2V_GGUF_TEMPLATE_NAME
    S2V_FP8_TEMPLATE_NAME: ClassVar[str] = S2V_FP8_TEMPLATE_NAME
    S2V_GGUF_TEMPLATE_NAME: ClassVar[str] = S2V_GGUF_TEMPLATE_NAME
    LTX_TEMPLATE_NAME: ClassVar[str] = LTX_TEMPLATE_NAME
    MMAUDIO_TEMPLATE_NAME: ClassVar[str] = MMAUDIO_TEMPLATE_NAME
    ACESTEP15_TEMPLATE_NAME: ClassVar[str] = ACESTEP15_TEMPLATE_NAME
    SEEDVR2_TEMPLATE_NAME: ClassVar[str] = SEEDVR2_TEMPLATE_NAME
    RIFE_TEMPLATE_NAME: ClassVar[str] = RIFE_TEMPLATE_NAME
    UNI3C_TEMPLATE_NAME: ClassVar[str] = UNI3C_TEMPLATE_NAME
    RECAMMASTER_TEMPLATE_NAME: ClassVar[str] = RECAMMASTER_TEMPLATE_NAME
    FLUX_STARTFRAME_TEMPLATE: ClassVar[str] = FLUX_STARTFRAME_TEMPLATE
    SDXL_STARTFRAME_TEMPLATE: ClassVar[str] = SDXL_STARTFRAME_TEMPLATE
    REALVISXL_STARTFRAME_TEMPLATE: ClassVar[str] = REALVISXL_STARTFRAME_TEMPLATE

    def __init__(self, workflows_dir: Path) -> None:
        self.workflows_dir = Path(workflows_dir)
        self._template_cache: dict[str, tuple[int, dict[str, Any]]] = {}

    @staticmethod
    def validate_template(template_path: Path) -> list[str]:
        """Verify that every workflow node defines a class_type string and an inputs dict."""
        path = Path(template_path)
        if not path.is_file():
            return [f"Workflow template file not found: {path}"]

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return [f"Failed to parse workflow template JSON: {exc}"]

        if not isinstance(raw, dict):
            return ["Workflow template root must be a JSON object mapping node IDs to node dicts."]

        node_ids = [key for key in raw if isinstance(key, str) and not key.startswith("_")]
        if not node_ids:
            return ["Workflow template contains no executable nodes."]

        errors: list[str] = []
        valid_node_ids = set(node_ids)
        for node_id in node_ids:
            node = raw[node_id]
            if not isinstance(node, dict):
                errors.append(f"Node '{node_id}' must be a JSON object.")
                continue

            class_type = node.get("class_type")
            if not isinstance(class_type, str) or not class_type.strip():
                errors.append(f"Node '{node_id}' is missing a non-empty 'class_type' string.")

            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                errors.append(f"Node '{node_id}' is missing an 'inputs' dictionary.")
                continue

            for input_key, input_val in inputs.items():
                if (
                    isinstance(input_val, list)
                    and len(input_val) == 2
                    and isinstance(input_val[0], str)
                    and isinstance(input_val[1], int)
                    and not isinstance(input_val[1], bool)
                    and input_val[0] not in valid_node_ids
                ):
                    errors.append(
                        f"Node '{node_id}' input '{input_key}' references unknown node "
                        f"'{input_val[0]}'."
                    )

        return errors

    @staticmethod
    def compute_oom_fallback(tier: HardwareTierId, width: int, height: int) -> dict[str, Any]:
        """Compute the next safer execution configuration after CUDA OOM."""
        return compute_oom_fallback(tier, width, height)

    def _load_template(self, template_name: str) -> dict[str, Any]:
        template_path = assert_within_root(self.workflows_dir / template_name, self.workflows_dir)
        errors = self.validate_template(template_path)
        if errors:
            raise RigSlateError(
                f"Workflow template '{template_name}' failed validation.",
                error_code="INVALID_WORKFLOW_TEMPLATE",
                status_code=500,
                primary_action="Inspect Engine Workflow Templates",
                diagnostic_detail="; ".join(errors),
            )

        mtime_ns = template_path.stat().st_mtime_ns
        cached = self._template_cache.get(template_name)
        if cached is not None and cached[0] == mtime_ns:
            return copy.deepcopy(cached[1])

        loaded: dict[str, Any] = json.loads(template_path.read_text(encoding="utf-8"))
        self._template_cache[template_name] = (mtime_ns, loaded)
        return copy.deepcopy(loaded)

    def compile_i2v(
        self,
        *,
        shot: dict[str, Any],
        preset: dict[str, Any],
        tier: HardwareTierId,
        seed: int,
        start_frame_name: str | None,
        source_video_filename: str | None = None,
        use_ltx_camera_lora: bool = True,
        inject_inline_rife: bool = True,
        end_frame_name: str | None = None,
        dialogue_audio_name: str | None = None,
    ) -> CompiledWorkflow:
        """Compile a shot, camera preset, and hardware tier into a video ComfyUI graph."""
        spec = _TIER_SPECS.get(tier)
        if spec is None:
            raise RequestValidationError(f"Unsupported hardware tier profile: '{tier}'.")

        params = _extract_shot_params(shot)
        defaults = _subdict(preset, "defaults")
        lora_spec = _subdict(preset, "lora")
        directives = _subdict(preset, "prompt_directives")

        engine_backend = str(params.get("engine_backend") or "wan22_i2v")
        if engine_backend not in _VALID_ENGINE_BACKENDS:
            raise RequestValidationError(f"Unsupported engine backend: '{engine_backend}'.")

        output_resolution = _resolve_output_resolution(params.get("output_resolution"))
        upscale_engine = _resolve_upscale_engine(params.get("upscale_engine"))
        if (
            output_resolution == "2k"
            and upscale_engine != "realesrgan"
            and tier in _SEEDVR2_LOW_VRAM_TIERS
        ):
            raise RequestValidationError(
                "2K (2560x1440) SeedVR2 upscaling requires a 16 GB+ GPU tier "
                "(tier_std_16g or tier_pro_24g). Use 1080p with seedvr2_3b on 8 to 12 GB GPUs."
            )

        stride = _stride_for_backend(engine_backend)
        aspect_ratio = str(params.get("aspect_ratio") or "16:9")
        width, height = _resolve_dimensions_for_tier(
            aspect_ratio=aspect_ratio,
            spec=spec,
            stride=stride,
            raw_width=params.get("width"),
            raw_height=params.get("height"),
            output_resolution=output_resolution,
        )

        default_duration = _as_int(defaults.get("duration_sec"), 5)
        duration_sec = max(1, _as_int(params.get("duration_sec"), default_duration))
        fps = max(8, min(60, _as_int(params.get("fps"), 16)))

        raw_frame_override = params.get("frame_count")
        frame_override: int | None = (
            raw_frame_override
            if (
                isinstance(raw_frame_override, int)
                and not isinstance(raw_frame_override, bool)
                and raw_frame_override > 0
            )
            else None
        )
        if engine_backend == "ltx_i2v":
            if frame_override is not None:
                frame_count = clamp_ltx_frame_count(
                    frame_override,
                    min_frames=MIN_LTX_FRAMES,
                )
            else:
                frame_count = clamp_ltx_frame_count(
                    duration_sec * fps + 1,
                    min_frames=MIN_LTX_DURATION_FRAMES,
                )
        elif engine_backend == S2V_BACKEND:
            if frame_override is not None:
                frame_count = clamp_wan_frame_count(frame_override)
            else:
                frame_count = min(
                    WAN22_S2V_MAX_CHUNK_FRAMES,
                    clamp_wan_frame_count(duration_sec * WAN22_S2V_FPS + 1),
                )
        elif frame_override is not None:
            frame_count = clamp_wan_frame_count(frame_override)
        else:
            # Wan 3D VAE uses 4x temporal downsampling, so 5s@16fps maps to 81 (4*20+1) frames.
            frame_count = clamp_wan_frame_count(duration_sec * fps + 1)

        quality_mode = str(params.get("quality_mode") or "fast_draft")
        speed_curve = str(params.get("speed_curve") or defaults.get("speed_curve") or "ease_in_out")
        default_lens = _as_int(defaults.get("lens_mm"), 35)
        lens_mm = _as_int(params.get("lens_mm"), default_lens)

        min_strength = _as_float(lora_spec.get("min_strength"), 0.30)
        max_strength = max(min_strength, _as_float(lora_spec.get("max_strength"), 1.30))
        default_strength = _as_float(lora_spec.get("default_strength"), 0.85)
        requested_strength = _as_float(params.get("motion_intensity"), default_strength)
        clamped_strength = round(max(min_strength, min(max_strength, requested_strength)), 4)

        preset_id = str(preset.get("id") or shot.get("preset_id") or "dolly_push_in")
        trigger_phrase = str(lora_spec.get("trigger_phrase") or "").strip()
        visual_style = _resolve_visual_style(params.get("visual_style"))
        subtle_film_grain = bool(params.get("subtle_film_grain", False))
        raw_positive_prompt = _compose_positive_prompt(
            prefix=str(directives.get("prefix") or ""),
            lens_mm=lens_mm,
            speed_curve=speed_curve,
            subject_prompt=str(shot.get("prompt") or ""),
            suffix=str(directives.get("suffix") or ""),
            trigger_phrase=trigger_phrase,
        )
        positive_prompt, negative_prompt = apply_visual_style(
            raw_positive_prompt,
            str(shot.get("negative_prompt") or ""),
            visual_style,
            subtle_film_grain,
            use_default_negative_if_empty=True,
        )

        resolved_seed = max(0, int(seed))
        cleaned_start_frame = (
            start_frame_name.strip()
            if isinstance(start_frame_name, str) and start_frame_name.strip()
            else None
        )
        cleaned_end_frame = (
            end_frame_name.strip()
            if isinstance(end_frame_name, str) and end_frame_name.strip()
            else None
        )
        cleaned_dialogue_audio = (
            dialogue_audio_name.strip()
            if isinstance(dialogue_audio_name, str) and dialogue_audio_name.strip()
            else None
        )
        simulate_oom = bool(params.get("simulate_oom", False))
        upscale_2x = bool(params.get("upscale_2x", False))
        interpolate_fps = _parse_interpolate_fps(params.get("interpolate_fps", 0))
        inline_interpolate_fps = interpolate_fps if inject_inline_rife else 0
        (
            audio_mode,
            audio_prompt,
            audio_negative_prompt,
            audio_steps,
            audio_cfg,
            enable_audio,
        ) = _resolve_audio_settings(params, engine_backend)

        # Decode-only tiled VAE avoids end-of-sample VRAM spikes below 24 GB without encode seams.
        tiled_vae_decode = spec.tiled_vae_decode
        tiled_vae_encode = False

        if engine_backend == "wan21_i2v":
            compiled_wan21 = self._compile_wan21_i2v(
                spec=spec,
                tier=tier,
                lora_spec=lora_spec,
                lora_trigger_phrase=trigger_phrase,
                visual_style=visual_style,
                subtle_film_grain=subtle_film_grain,
                preset_id=preset_id,
                aspect_ratio=aspect_ratio,
                stride=stride,
                width=width,
                height=height,
                fps=fps,
                duration_sec=duration_sec,
                frame_count=frame_count,
                quality_mode=quality_mode,
                speed_curve=speed_curve,
                lens_mm=lens_mm,
                requested_strength=requested_strength,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                resolved_seed=resolved_seed,
                cleaned_start_frame=cleaned_start_frame,
                tiled_vae_decode=tiled_vae_decode,
                tiled_vae_encode=tiled_vae_encode,
                upscale_2x=upscale_2x,
                interpolate_fps=inline_interpolate_fps,
                audio_mode=audio_mode,
                audio_prompt=audio_prompt,
                audio_negative_prompt=audio_negative_prompt,
                audio_steps=audio_steps,
                audio_cfg=audio_cfg,
                enable_audio=enable_audio,
                simulate_oom=simulate_oom,
            )
            return self._attach_resolution_metadata(
                compiled_wan21,
                output_resolution=output_resolution,
                upscale_engine=upscale_engine,
                requested_interpolate_fps=interpolate_fps,
            )

        if engine_backend == "ltx_i2v":
            effective_use_ltx_camera_lora = use_ltx_camera_lora and bool(
                params.get("use_ltx_camera_lora", True)
            )
            compiled_ltx = self._compile_ltx_i2v(
                spec=spec,
                tier=tier,
                visual_style=visual_style,
                subtle_film_grain=subtle_film_grain,
                preset_id=preset_id,
                aspect_ratio=aspect_ratio,
                stride=stride,
                width=width,
                height=height,
                fps=fps,
                duration_sec=duration_sec,
                frame_count=frame_count,
                quality_mode=quality_mode,
                speed_curve=speed_curve,
                lens_mm=lens_mm,
                clamped_strength=clamped_strength,
                requested_strength=requested_strength,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                resolved_seed=resolved_seed,
                cleaned_start_frame=cleaned_start_frame,
                tiled_vae_decode=tiled_vae_decode,
                tiled_vae_encode=tiled_vae_encode,
                upscale_2x=upscale_2x,
                interpolate_fps=inline_interpolate_fps,
                audio_mode=audio_mode,
                audio_prompt=audio_prompt,
                audio_negative_prompt=audio_negative_prompt,
                audio_steps=audio_steps,
                audio_cfg=audio_cfg,
                enable_audio=enable_audio,
                simulate_oom=simulate_oom,
                use_ltx_camera_lora=effective_use_ltx_camera_lora,
            )
            return self._attach_resolution_metadata(
                compiled_ltx,
                output_resolution=output_resolution,
                upscale_engine=upscale_engine,
                requested_interpolate_fps=interpolate_fps,
            )

        if engine_backend == "uni3c_3dcam":
            compiled_uni3c = self._compile_uni3c_3dcam(
                spec=spec,
                tier=tier,
                params=params,
                visual_style=visual_style,
                subtle_film_grain=subtle_film_grain,
                preset_id=preset_id,
                aspect_ratio=aspect_ratio,
                stride=stride,
                width=width,
                height=height,
                fps=fps,
                duration_sec=duration_sec,
                frame_count=frame_count,
                quality_mode=quality_mode,
                speed_curve=speed_curve,
                lens_mm=lens_mm,
                clamped_strength=clamped_strength,
                requested_strength=requested_strength,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                resolved_seed=resolved_seed,
                cleaned_start_frame=cleaned_start_frame,
                tiled_vae_decode=tiled_vae_decode,
                tiled_vae_encode=tiled_vae_encode,
                upscale_2x=upscale_2x,
                interpolate_fps=inline_interpolate_fps,
                audio_mode=audio_mode,
                audio_prompt=audio_prompt,
                audio_negative_prompt=audio_negative_prompt,
                audio_steps=audio_steps,
                audio_cfg=audio_cfg,
                enable_audio=enable_audio,
                simulate_oom=simulate_oom,
            )
            return self._attach_resolution_metadata(
                compiled_uni3c,
                output_resolution=output_resolution,
                upscale_engine=upscale_engine,
                requested_interpolate_fps=interpolate_fps,
            )

        if engine_backend == "recammaster_v2v":
            compiled_recam = self._compile_recammaster_v2v(
                spec=spec,
                tier=tier,
                params=params,
                visual_style=visual_style,
                subtle_film_grain=subtle_film_grain,
                preset_id=preset_id,
                aspect_ratio=aspect_ratio,
                stride=stride,
                width=width,
                height=height,
                fps=fps,
                duration_sec=duration_sec,
                frame_count=frame_count,
                quality_mode=quality_mode,
                speed_curve=speed_curve,
                lens_mm=lens_mm,
                clamped_strength=clamped_strength,
                requested_strength=requested_strength,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                resolved_seed=resolved_seed,
                cleaned_start_frame=cleaned_start_frame,
                source_video_filename=source_video_filename,
                tiled_vae_decode=tiled_vae_decode,
                tiled_vae_encode=tiled_vae_encode,
                upscale_2x=upscale_2x,
                interpolate_fps=inline_interpolate_fps,
                audio_mode=audio_mode,
                audio_prompt=audio_prompt,
                audio_negative_prompt=audio_negative_prompt,
                audio_steps=audio_steps,
                audio_cfg=audio_cfg,
                enable_audio=enable_audio,
                simulate_oom=simulate_oom,
            )
            return self._attach_resolution_metadata(
                compiled_recam,
                output_resolution=output_resolution,
                upscale_engine=upscale_engine,
                requested_interpolate_fps=interpolate_fps,
            )

        if engine_backend == S2V_BACKEND:
            raw_aspect = params.get("aspect_ratio")
            explicit_aspect = (
                str(raw_aspect).strip()
                if isinstance(raw_aspect, str) and raw_aspect.strip()
                else None
            )
            compiled_s2v = self._compile_wan22_s2v(
                spec=spec,
                tier=tier,
                visual_style=visual_style,
                subtle_film_grain=subtle_film_grain,
                preset_id=preset_id,
                explicit_aspect=explicit_aspect,
                raw_width=params.get("width"),
                raw_height=params.get("height"),
                duration_sec=duration_sec,
                frame_count=frame_count,
                quality_mode=quality_mode,
                speed_curve=speed_curve,
                lens_mm=lens_mm,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                resolved_seed=resolved_seed,
                cleaned_start_frame=cleaned_start_frame,
                cleaned_dialogue_audio=cleaned_dialogue_audio,
                tiled_vae_decode=tiled_vae_decode,
                tiled_vae_encode=tiled_vae_encode,
                upscale_2x=upscale_2x,
                interpolate_fps=inline_interpolate_fps,
                simulate_oom=simulate_oom,
            )
            return self._attach_resolution_metadata(
                compiled_s2v,
                output_resolution=output_resolution,
                upscale_engine=upscale_engine,
                requested_interpolate_fps=interpolate_fps,
            )

        if engine_backend == "wan22_i2v" and cleaned_end_frame is not None:
            compiled_flf2v = self._compile_wan22_flf2v(
                spec=spec,
                tier=tier,
                lora_spec=lora_spec,
                lora_trigger_phrase=trigger_phrase,
                visual_style=visual_style,
                subtle_film_grain=subtle_film_grain,
                preset_id=preset_id,
                aspect_ratio=aspect_ratio,
                stride=stride,
                width=width,
                height=height,
                fps=fps,
                duration_sec=duration_sec,
                frame_count=frame_count,
                quality_mode=quality_mode,
                speed_curve=speed_curve,
                lens_mm=lens_mm,
                clamped_strength=clamped_strength,
                requested_strength=requested_strength,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                resolved_seed=resolved_seed,
                cleaned_start_frame=cleaned_start_frame,
                cleaned_end_frame=cleaned_end_frame,
                tiled_vae_decode=tiled_vae_decode,
                tiled_vae_encode=tiled_vae_encode,
                upscale_2x=upscale_2x,
                interpolate_fps=inline_interpolate_fps,
                audio_mode=audio_mode,
                audio_prompt=audio_prompt,
                audio_negative_prompt=audio_negative_prompt,
                audio_steps=audio_steps,
                audio_cfg=audio_cfg,
                enable_audio=enable_audio,
                simulate_oom=simulate_oom,
            )
            return self._attach_resolution_metadata(
                compiled_flf2v,
                output_resolution=output_resolution,
                upscale_engine=upscale_engine,
                requested_interpolate_fps=interpolate_fps,
            )

        use_distill_lora, steps, cfg = _resolve_sampling_config(spec, quality_mode)
        is_dual_expert = (
            spec.dual_expert_moe
            and spec.low_noise_dit_model_id is not None
            and spec.low_noise_dit_filename is not None
        )
        if is_dual_expert:
            cfg = WAN22_MOE_DISTILL_CFG if use_distill_lora else WAN22_MOE_QUALITY_CFG

        lora_model_id_raw = lora_spec.get("model_id")
        lora_model_id = (
            str(lora_model_id_raw).strip()
            if isinstance(lora_model_id_raw, str) and lora_model_id_raw.strip()
            else None
        )
        raw_camera_lora_name = str(
            lora_spec.get("filename")
            or (f"{lora_model_id}.safetensors" if lora_model_id else f"{preset_id}.safetensors")
        )
        camera_lora_filename = validate_weight_filename(raw_camera_lora_name)

        graph = self._load_template(spec.template_name)

        if spec.template_name == FP8_TEMPLATE_NAME:
            graph["1"]["class_type"] = "UNETLoader"
            graph["1"]["inputs"] = {
                "unet_name": spec.dit_filename,
                "weight_dtype": "default",
            }
        else:
            graph["1"]["class_type"] = "UnetLoaderGGUF"
            graph["1"]["inputs"] = {
                "unet_name": spec.dit_filename,
            }

        graph["2"]["class_type"] = "CLIPLoader"
        graph["2"]["inputs"] = {
            "clip_name": spec.clip_filename,
            "type": "wan",
            "device": spec.clip_device,
        }

        graph["3"]["class_type"] = "VAELoader"
        graph["3"]["inputs"] = {"vae_name": spec.vae_filename}

        graph["4"]["class_type"] = "CLIPVisionLoader"
        graph["4"]["inputs"] = {"clip_name": spec.clip_vision_filename}

        if use_distill_lora:
            graph["5"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": spec.distill_filename,
                    "strength_model": DISTILL_LORA_STRENGTH,
                },
                "_meta": {"title": "LightX2V Step-Distillation LoRA (High-Noise)"},
            }
            camera_lora_model_input: list[Any] = ["5", 0]
            active_distill_filename: str | None = spec.distill_filename
        else:
            graph.pop("5", None)
            camera_lora_model_input = ["1", 0]
            active_distill_filename = None

        graph["6"]["class_type"] = "LoraLoaderModelOnly"
        graph["6"]["inputs"] = {
            "model": camera_lora_model_input,
            "lora_name": camera_lora_filename,
            "strength_model": clamped_strength,
        }

        graph["21"] = {
            "class_type": "ModelSamplingSD3",
            "inputs": {
                "model": ["6", 0],
                "shift": WAN22_SHIFT,
            },
            "_meta": {"title": "ModelSamplingSD3 Shift (High-Noise)"},
        }

        graph["8"]["class_type"] = "CLIPTextEncode"
        graph["8"]["inputs"] = {
            "clip": ["2", 0],
            "text": positive_prompt,
        }

        graph["9"]["class_type"] = "CLIPTextEncode"
        graph["9"]["inputs"] = {
            "clip": ["2", 0],
            "text": negative_prompt,
        }

        wan_inputs: dict[str, Any] = {
            "positive": ["8", 0],
            "negative": ["9", 0],
            "vae": ["3", 0],
            "width": width,
            "height": height,
            "length": frame_count,
            "batch_size": 1,
        }
        if cleaned_start_frame is not None:
            graph["7"] = {
                "class_type": "LoadImage",
                "inputs": {
                    "image": cleaned_start_frame,
                    "upload": "image",
                },
                "_meta": {"title": "Load Start Frame Image"},
            }
            wan_inputs["start_image"] = ["7", 0]
        else:
            graph.pop("7", None)

        graph["10"]["class_type"] = "WanImageToVideo"
        graph["10"]["inputs"] = wan_inputs

        split_step: int | None
        active_low_noise_distill_filename: str | None = None
        if (
            is_dual_expert
            and spec.low_noise_dit_filename is not None
            and spec.low_noise_dit_model_id is not None
        ):
            split_step = max(1, steps // 2)
            if spec.template_name == FP8_TEMPLATE_NAME:
                graph["22"] = {
                    "class_type": "UNETLoader",
                    "inputs": {
                        "unet_name": spec.low_noise_dit_filename,
                        "weight_dtype": "default",
                    },
                    "_meta": {"title": "Load Wan 2.2 14B FP8 Low-Noise Expert Model"},
                }
            else:
                graph["22"] = {
                    "class_type": "UnetLoaderGGUF",
                    "inputs": {
                        "unet_name": spec.low_noise_dit_filename,
                    },
                    "_meta": {"title": "Load Wan 2.2 GGUF Low-Noise Expert Model"},
                }

            if use_distill_lora and spec.low_noise_distill_filename:
                graph["23"] = {
                    "class_type": "LoraLoaderModelOnly",
                    "inputs": {
                        "model": ["22", 0],
                        "lora_name": spec.low_noise_distill_filename,
                        "strength_model": DISTILL_LORA_STRENGTH,
                    },
                    "_meta": {"title": "LightX2V Step-Distillation LoRA (Low-Noise)"},
                }
                low_noise_model_ref: list[Any] = ["23", 0]
                active_low_noise_distill_filename = spec.low_noise_distill_filename
            else:
                graph.pop("23", None)
                low_noise_model_ref = ["22", 0]

            graph["24"] = {
                "class_type": "ModelSamplingSD3",
                "inputs": {
                    "model": low_noise_model_ref,
                    "shift": WAN22_SHIFT,
                },
                "_meta": {"title": "ModelSamplingSD3 Shift (Low-Noise)"},
            }

            graph["11"] = {
                "class_type": "KSamplerAdvanced",
                "inputs": {
                    "model": ["21", 0],
                    "add_noise": "enable",
                    "noise_seed": resolved_seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "positive": ["10", 0],
                    "negative": ["10", 1],
                    "latent_image": ["10", 2],
                    "start_at_step": 0,
                    "end_at_step": split_step,
                    "return_with_leftover_noise": "enable",
                },
                "_meta": {"title": "KSamplerAdvanced High-Noise Expert Pass"},
            }

            graph["25"] = {
                "class_type": "KSamplerAdvanced",
                "inputs": {
                    "model": ["24", 0],
                    "add_noise": "disable",
                    "noise_seed": resolved_seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "positive": ["10", 0],
                    "negative": ["10", 1],
                    "latent_image": ["11", 0],
                    "start_at_step": split_step,
                    "end_at_step": steps,
                    "return_with_leftover_noise": "disable",
                },
                "_meta": {"title": "KSamplerAdvanced Low-Noise Expert Pass"},
            }

            graph["12"] = _build_vae_decode_node(
                samples_ref=["25", 0],
                vae_ref=["3", 0],
                tiled=tiled_vae_decode,
            )
            active_low_noise_model: str | None = spec.low_noise_dit_filename
        else:
            split_step = None
            for moe_node_id in ("22", "23", "24", "25"):
                graph.pop(moe_node_id, None)
            graph["11"] = {
                "class_type": "KSamplerAdvanced",
                "inputs": {
                    "model": ["21", 0],
                    "add_noise": "enable",
                    "noise_seed": resolved_seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "positive": ["10", 0],
                    "negative": ["10", 1],
                    "latent_image": ["10", 2],
                    "start_at_step": 0,
                    "end_at_step": steps,
                    "return_with_leftover_noise": "disable",
                },
                "_meta": {"title": "KSamplerAdvanced Wan 2.2 Single-Backbone Pass"},
            }
            graph["12"] = _build_vae_decode_node(
                samples_ref=["11", 0],
                vae_ref=["3", 0],
                tiled=tiled_vae_decode,
            )
            active_low_noise_model = None

        graph["13"]["class_type"] = "VHS_VideoCombine"
        graph["13"]["inputs"] = {
            "images": ["12", 0],
            "frame_rate": fps,
            "loop_count": 0,
            "filename_prefix": "rigslate_take",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 19,
            "save_metadata": True,
            "pingpong": False,
            "save_output": True,
        }

        required_model_ids: list[str] = [
            spec.dit_model_id,
            spec.clip_model_id,
            spec.vae_model_id,
            spec.clip_vision_model_id,
        ]
        if (
            is_dual_expert
            and spec.low_noise_dit_model_id is not None
            and spec.low_noise_dit_model_id not in required_model_ids
        ):
            required_model_ids.append(spec.low_noise_dit_model_id)
        if use_distill_lora:
            required_model_ids.append(spec.distill_model_id)
            if (
                is_dual_expert
                and spec.low_noise_distill_model_id is not None
                and spec.low_noise_distill_model_id not in required_model_ids
            ):
                required_model_ids.append(spec.low_noise_distill_model_id)
        if lora_model_id is not None and lora_model_id not in required_model_ids:
            required_model_ids.append(lora_model_id)

        output_fps, rife_multiplier = _inject_post_render_enhancements(
            graph=graph,
            decode_node_id="12",
            combine_node_id="13",
            base_fps=fps,
            upscale_2x=upscale_2x,
            interpolate_fps=inline_interpolate_fps,
            required_model_ids=required_model_ids,
        )
        output_width = width * 2 if upscale_2x else width
        output_height = height * 2 if upscale_2x else height

        # Model signature changes whenever base weights, offload, LoRAs, or post-passes change.
        base_signature = "|".join(
            (
                spec.template_name,
                spec.dit_filename,
                active_low_noise_model or "single_backbone",
                spec.clip_filename,
                spec.clip_device,
                spec.vae_filename,
                active_distill_filename or "no_distill",
                active_low_noise_distill_filename or "no_low_distill",
                camera_lora_filename,
            )
        )
        model_signature = _append_post_render_signature(
            base_signature,
            upscale_2x=upscale_2x,
            interpolate_fps=inline_interpolate_fps,
        )

        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "compiler_version": "1.0",
            "template_name": spec.template_name,
            "tier_profile": tier,
            "preset_id": preset_id,
            "engine_backend": engine_backend,
            "model_signature": model_signature,
            "width": width,
            "height": height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": fps,
            "output_fps": output_fps,
            "frame_count": frame_count,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "dual_expert_moe": is_dual_expert,
            "moe_split_step": split_step,
            "high_noise_model": spec.dit_filename,
            "low_noise_model": active_low_noise_model,
            "wan22_shift": WAN22_SHIFT,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "use_distill_lora": use_distill_lora,
            "distill_lora_name": active_distill_filename,
            "lora_name": camera_lora_filename,
            "lora_strength": clamped_strength,
            "lora_trigger_phrase": trigger_phrase,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "start_frame": cleaned_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "simulate_oom": simulate_oom,
        }

        resolved_params: dict[str, Any] = {
            "template_name": spec.template_name,
            "tier_profile": tier,
            "engine_backend": engine_backend,
            "quantization": spec.quantization,
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "aspect_ratio": aspect_ratio,
            "stride": stride,
            "width": width,
            "height": height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": fps,
            "output_fps": output_fps,
            "duration_sec": duration_sec,
            "frame_count": frame_count,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "quality_mode": quality_mode,
            "speed_curve": speed_curve,
            "lens_mm": lens_mm,
            "dual_expert_moe": is_dual_expert,
            "moe_split_step": split_step,
            "high_noise_model": spec.dit_filename,
            "low_noise_model": active_low_noise_model,
            "wan22_shift": WAN22_SHIFT,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "vae_decode_tile_size": TILED_DECODE_TILE_SIZE if tiled_vae_decode else None,
            "cpu_text_encoder": spec.clip_device == "cpu",
            "block_swap_blocks": spec.block_swap_blocks,
            "teacache_enabled": spec.teacache_enabled,
            "use_distill_lora": use_distill_lora,
            "distill_lora_name": active_distill_filename,
            "preset_id": preset_id,
            "lora_name": camera_lora_filename,
            "lora_strength": clamped_strength,
            "lora_trigger_phrase": trigger_phrase,
            "requested_motion_intensity": requested_strength,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "compiled_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "start_frame_name": cleaned_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "simulate_oom": simulate_oom,
        }

        compiled_wan22 = CompiledWorkflow(
            template_name=spec.template_name,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )
        return self._attach_resolution_metadata(
            compiled_wan22,
            output_resolution=output_resolution,
            upscale_engine=upscale_engine,
            requested_interpolate_fps=interpolate_fps,
        )

    @staticmethod
    def _attach_resolution_metadata(
        compiled: CompiledWorkflow,
        *,
        output_resolution: OutputResolution | None,
        upscale_engine: UpscaleEngine,
        requested_interpolate_fps: int | None = None,
    ) -> CompiledWorkflow:
        meta = compiled.graph.get("_meta")
        if isinstance(meta, dict):
            meta["output_resolution"] = output_resolution
            meta["upscale_engine"] = upscale_engine
            if requested_interpolate_fps is not None:
                meta["interpolate_fps"] = requested_interpolate_fps
        compiled.resolved_params["output_resolution"] = output_resolution
        compiled.resolved_params["upscale_engine"] = upscale_engine
        if requested_interpolate_fps is not None:
            compiled.resolved_params["interpolate_fps"] = requested_interpolate_fps
        return compiled

    def _compile_wan22_s2v(
        self,
        *,
        spec: _TierSpec,
        tier: HardwareTierId,
        visual_style: VisualStyle,
        subtle_film_grain: bool,
        preset_id: str,
        explicit_aspect: str | None,
        raw_width: Any,
        raw_height: Any,
        duration_sec: int,
        frame_count: int,
        quality_mode: str,
        speed_curve: str,
        lens_mm: int,
        positive_prompt: str,
        negative_prompt: str,
        resolved_seed: int,
        cleaned_start_frame: str | None,
        cleaned_dialogue_audio: str | None,
        tiled_vae_decode: bool,
        tiled_vae_encode: bool,
        upscale_2x: bool,
        interpolate_fps: int,
        simulate_oom: bool,
    ) -> CompiledWorkflow:
        if cleaned_start_frame is None:
            raise RequestValidationError(
                "Wan 2.2 S2V talking lip-sync requires a portrait start_frame_name."
            )
        validated_start_frame = _validate_media_filename(
            cleaned_start_frame,
            field_label="Start frame filename",
        )
        if cleaned_dialogue_audio is None:
            raise RequestValidationError(
                "Wan 2.2 S2V talking lip-sync requires a non-empty dialogue_audio_name."
            )
        validated_dialogue_audio = _validate_media_filename(
            cleaned_dialogue_audio,
            field_label="Dialogue audio filename",
        )

        is_high_tier = tier in {"tier_std_16g", "tier_pro_24g"}
        if is_high_tier:
            template_name = S2V_FP8_TEMPLATE_NAME
            s2v_model_id = WAN22_S2V_FP8_MODEL_ID
            s2v_filename = WAN22_S2V_FP8_FILENAME
            quantization = "FP8_E4M3FN"
        else:
            template_name = S2V_GGUF_TEMPLATE_NAME
            s2v_model_id = WAN22_S2V_GGUF_MODEL_ID
            s2v_filename = WAN22_S2V_GGUF_FILENAME
            quantization = "Q4_K_M"

        s2v_width, s2v_height = resolve_s2v_dimensions(
            aspect_ratio=explicit_aspect,
            tier=tier,
            raw_width=raw_width,
            raw_height=raw_height,
        )
        s2v_aspect_ratio = explicit_aspect or "1:1"

        if quality_mode == "fast_draft":
            steps = WAN22_S2V_DRAFT_STEPS
        elif quality_mode == "high":
            steps = WAN22_S2V_HIGH_STEPS
        else:
            steps = WAN22_S2V_STANDARD_STEPS
        cfg = WAN22_S2V_CFG

        graph = self._load_template(template_name)

        if is_high_tier:
            graph["1"]["class_type"] = "UNETLoader"
            graph["1"]["inputs"] = {
                "unet_name": s2v_filename,
                "weight_dtype": "default",
            }
        else:
            graph["1"]["class_type"] = "UnetLoaderGGUF"
            graph["1"]["inputs"] = {
                "unet_name": s2v_filename,
            }

        graph["2"]["class_type"] = "ModelSamplingSD3"
        graph["2"]["inputs"] = {
            "model": ["1", 0],
            "shift": WAN22_S2V_SHIFT,
        }

        template_clip_class = str(graph.get("3", {}).get("class_type") or "CLIPLoader")
        if template_clip_class == "CLIPLoaderGGUF":
            graph["3"]["class_type"] = "CLIPLoaderGGUF"
            graph["3"]["inputs"] = {
                "clip_name": spec.clip_filename,
                "type": "wan",
            }
        else:
            graph["3"]["class_type"] = "CLIPLoader"
            graph["3"]["inputs"] = {
                "clip_name": spec.clip_filename,
                "type": "wan",
                "device": spec.clip_device,
            }

        graph["4"]["class_type"] = "VAELoader"
        graph["4"]["inputs"] = {"vae_name": WAN21_VAE_FILENAME}

        graph["5"]["class_type"] = "AudioEncoderLoader"
        graph["5"]["inputs"] = {"audio_encoder_name": WAV2VEC2_FILENAME}

        graph["6"]["class_type"] = "LoadAudio"
        graph["6"]["inputs"] = {"audio": validated_dialogue_audio}

        graph["7"]["class_type"] = "AudioEncoderEncode"
        graph["7"]["inputs"] = {
            "audio_encoder": ["5", 0],
            "audio": ["6", 0],
        }

        graph["8"]["class_type"] = "LoadImage"
        graph["8"]["inputs"] = {
            "image": validated_start_frame,
            "upload": "image",
        }

        graph["9"]["class_type"] = "CLIPTextEncode"
        graph["9"]["inputs"] = {
            "clip": ["3", 0],
            "text": positive_prompt,
        }

        graph["10"]["class_type"] = "CLIPTextEncode"
        graph["10"]["inputs"] = {
            "clip": ["3", 0],
            "text": negative_prompt,
        }

        graph["11"]["class_type"] = "WanSoundImageToVideo"
        graph["11"]["inputs"] = {
            "positive": ["9", 0],
            "negative": ["10", 0],
            "vae": ["4", 0],
            "width": s2v_width,
            "height": s2v_height,
            "length": frame_count,
            "batch_size": 1,
            "audio_encoder_output": ["7", 0],
            "ref_image": ["8", 0],
        }

        graph["12"]["class_type"] = "KSampler"
        graph["12"]["inputs"] = {
            "model": ["2", 0],
            "seed": resolved_seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "uni_pc",
            "scheduler": "simple",
            "positive": ["11", 0],
            "negative": ["11", 1],
            "latent_image": ["11", 2],
            "denoise": 1.0,
        }

        graph["13"] = _build_vae_decode_node(
            samples_ref=["12", 0],
            vae_ref=["4", 0],
            tiled=tiled_vae_decode,
        )

        graph["14"]["class_type"] = "VHS_VideoCombine"
        graph["14"]["inputs"] = {
            "images": ["13", 0],
            "audio": ["6", 0],
            "frame_rate": WAN22_S2V_FPS,
            "loop_count": 0,
            "filename_prefix": "rigslate_s2v",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 18,
            "save_metadata": True,
            "pingpong": False,
            "save_output": True,
        }

        required_model_ids: list[str] = [
            s2v_model_id,
            WAV2VEC2_MODEL_ID,
            spec.clip_model_id,
            WAN21_VAE_MODEL_ID,
        ]

        output_fps, rife_multiplier = _inject_post_render_enhancements(
            graph=graph,
            decode_node_id="13",
            combine_node_id="14",
            base_fps=WAN22_S2V_FPS,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
            required_model_ids=required_model_ids,
        )
        output_width = s2v_width * 2 if upscale_2x else s2v_width
        output_height = s2v_height * 2 if upscale_2x else s2v_height

        base_signature = WAN22_S2V_SIGNATURE_PREFIX + "|".join(
            (
                template_name,
                s2v_filename,
                WAV2VEC2_FILENAME,
                spec.clip_filename,
                spec.clip_device,
                WAN21_VAE_FILENAME,
            )
        )
        model_signature = _append_post_render_signature(
            base_signature,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
        )
        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "compiler_version": "1.0",
            "job_kind": "wan22_s2v",
            "template_name": template_name,
            "tier_profile": tier,
            "preset_id": preset_id,
            "engine_backend": S2V_BACKEND,
            "model_signature": model_signature,
            "width": s2v_width,
            "height": s2v_height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": WAN22_S2V_FPS,
            "output_fps": output_fps,
            "frame_count": frame_count,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "s2v_model": s2v_filename,
            "audio_encoder_model": WAV2VEC2_FILENAME,
            "dialogue_audio": validated_dialogue_audio,
            "has_native_audio": True,
            "enable_audio": True,
            "audio_mode": "off",
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "start_frame": validated_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "simulate_oom": simulate_oom,
        }

        resolved_params: dict[str, Any] = {
            "job_kind": "wan22_s2v",
            "template_name": template_name,
            "tier_profile": tier,
            "engine_backend": S2V_BACKEND,
            "quantization": quantization,
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "aspect_ratio": s2v_aspect_ratio,
            "stride": 16,
            "width": s2v_width,
            "height": s2v_height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": WAN22_S2V_FPS,
            "output_fps": output_fps,
            "duration_sec": duration_sec,
            "frame_count": frame_count,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "quality_mode": quality_mode,
            "speed_curve": speed_curve,
            "lens_mm": lens_mm,
            "s2v_enabled": True,
            "s2v_model": s2v_filename,
            "audio_encoder_model": WAV2VEC2_FILENAME,
            "dialogue_audio_name": validated_dialogue_audio,
            "has_native_audio": True,
            "enable_audio": True,
            "audio_mode": "off",
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "vae_decode_tile_size": TILED_DECODE_TILE_SIZE if tiled_vae_decode else None,
            "cpu_text_encoder": spec.clip_device == "cpu",
            "block_swap_blocks": spec.block_swap_blocks,
            "teacache_enabled": False,
            "preset_id": preset_id,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "compiled_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "start_frame_name": validated_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "simulate_oom": simulate_oom,
        }

        return CompiledWorkflow(
            template_name=template_name,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )

    def _compile_wan22_flf2v(
        self,
        *,
        spec: _TierSpec,
        tier: HardwareTierId,
        lora_spec: dict[str, Any],
        lora_trigger_phrase: str,
        visual_style: VisualStyle,
        subtle_film_grain: bool,
        preset_id: str,
        aspect_ratio: str,
        stride: int,
        width: int,
        height: int,
        fps: int,
        duration_sec: int,
        frame_count: int,
        quality_mode: str,
        speed_curve: str,
        lens_mm: int,
        clamped_strength: float,
        requested_strength: float,
        positive_prompt: str,
        negative_prompt: str,
        resolved_seed: int,
        cleaned_start_frame: str | None,
        cleaned_end_frame: str,
        tiled_vae_decode: bool,
        tiled_vae_encode: bool,
        upscale_2x: bool,
        interpolate_fps: int,
        audio_mode: AudioMode,
        audio_prompt: str,
        audio_negative_prompt: str,
        audio_steps: int,
        audio_cfg: float,
        enable_audio: bool,
        simulate_oom: bool,
    ) -> CompiledWorkflow:
        if cleaned_start_frame is None:
            raise RequestValidationError(
                "Wan 2.2 First-Last-Frame (FLF2V) requires both a start frame and an end frame."
            )
        validated_start_frame = _validate_media_filename(
            cleaned_start_frame,
            field_label="Start frame filename",
        )
        validated_end_frame = _validate_media_filename(
            cleaned_end_frame,
            field_label="End frame filename",
        )

        is_high_tier = tier in {"tier_std_16g", "tier_pro_24g"}
        template_name = FLF2V_FP8_TEMPLATE_NAME if is_high_tier else FLF2V_GGUF_TEMPLATE_NAME
        moe_spec = spec if is_high_tier else _TIER_SPECS["tier_mid_12g"]
        low_noise_dit_filename = moe_spec.low_noise_dit_filename
        low_noise_dit_model_id = moe_spec.low_noise_dit_model_id
        if low_noise_dit_filename is None or low_noise_dit_model_id is None:
            raise RigSlateError(
                "Dual-expert Wan 2.2 MoE specification is required for FLF2V compilation.",
                error_code="INVALID_WORKFLOW_TEMPLATE",
                status_code=500,
            )

        steps = (
            WAN22_FLF2V_DRAFT_STEPS if quality_mode == "fast_draft" else WAN22_FLF2V_QUALITY_STEPS
        )
        split_step = max(1, steps // 2)
        use_distill_lora = moe_spec.always_distill or quality_mode == "fast_draft"
        cfg = WAN22_MOE_DISTILL_CFG if use_distill_lora else WAN22_MOE_QUALITY_CFG

        lora_model_id_raw = lora_spec.get("model_id")
        lora_model_id = (
            str(lora_model_id_raw).strip()
            if isinstance(lora_model_id_raw, str) and lora_model_id_raw.strip()
            else None
        )
        raw_camera_lora_name = str(
            lora_spec.get("filename")
            or (f"{lora_model_id}.safetensors" if lora_model_id else f"{preset_id}.safetensors")
        )
        camera_lora_filename = validate_weight_filename(raw_camera_lora_name)

        graph = self._load_template(template_name)

        if is_high_tier:
            graph["1"]["class_type"] = "UNETLoader"
            graph["1"]["inputs"] = {
                "unet_name": moe_spec.dit_filename,
                "weight_dtype": "default",
            }
            graph["22"] = {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": low_noise_dit_filename,
                    "weight_dtype": "default",
                },
                "_meta": {"title": "Load Wan 2.2 14B FP8 Low-Noise Expert Model"},
            }
        else:
            graph["1"]["class_type"] = "UnetLoaderGGUF"
            graph["1"]["inputs"] = {
                "unet_name": moe_spec.dit_filename,
            }
            graph["22"] = {
                "class_type": "UnetLoaderGGUF",
                "inputs": {
                    "unet_name": low_noise_dit_filename,
                },
                "_meta": {"title": "Load Wan 2.2 GGUF Low-Noise Expert Model"},
            }

        template_clip_class = str(graph.get("2", {}).get("class_type") or "CLIPLoader")
        if template_clip_class == "CLIPLoaderGGUF":
            graph["2"]["class_type"] = "CLIPLoaderGGUF"
            graph["2"]["inputs"] = {
                "clip_name": moe_spec.clip_filename,
                "type": "wan",
            }
        else:
            graph["2"]["class_type"] = "CLIPLoader"
            graph["2"]["inputs"] = {
                "clip_name": moe_spec.clip_filename,
                "type": "wan",
                "device": spec.clip_device,
            }

        graph["3"]["class_type"] = "VAELoader"
        graph["3"]["inputs"] = {"vae_name": moe_spec.vae_filename}

        if use_distill_lora:
            graph["5"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": moe_spec.distill_filename,
                    "strength_model": DISTILL_LORA_STRENGTH,
                },
                "_meta": {"title": "LightX2V Step-Distillation LoRA (High-Noise)"},
            }
            camera_lora_model_input: list[Any] = ["5", 0]
            active_distill_filename: str | None = moe_spec.distill_filename
        else:
            graph.pop("5", None)
            camera_lora_model_input = ["1", 0]
            active_distill_filename = None

        graph["6"]["class_type"] = "LoraLoaderModelOnly"
        graph["6"]["inputs"] = {
            "model": camera_lora_model_input,
            "lora_name": camera_lora_filename,
            "strength_model": clamped_strength,
        }

        graph["21"] = {
            "class_type": "ModelSamplingSD3",
            "inputs": {
                "model": ["6", 0],
                "shift": WAN22_SHIFT,
            },
            "_meta": {"title": "ModelSamplingSD3 Shift (High-Noise)"},
        }

        active_low_noise_distill_filename: str | None = None
        if use_distill_lora and moe_spec.low_noise_distill_filename:
            graph["23"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["22", 0],
                    "lora_name": moe_spec.low_noise_distill_filename,
                    "strength_model": DISTILL_LORA_STRENGTH,
                },
                "_meta": {"title": "LightX2V Step-Distillation LoRA (Low-Noise)"},
            }
            low_noise_model_ref: list[Any] = ["23", 0]
            active_low_noise_distill_filename = moe_spec.low_noise_distill_filename
        else:
            graph.pop("23", None)
            low_noise_model_ref = ["22", 0]

        graph["24"] = {
            "class_type": "ModelSamplingSD3",
            "inputs": {
                "model": low_noise_model_ref,
                "shift": WAN22_SHIFT,
            },
            "_meta": {"title": "ModelSamplingSD3 Shift (Low-Noise)"},
        }

        graph["7"] = {
            "class_type": "LoadImage",
            "inputs": {
                "image": validated_start_frame,
                "upload": "image",
            },
            "_meta": {"title": "Load Start Frame Image"},
        }
        graph["26"] = {
            "class_type": "LoadImage",
            "inputs": {
                "image": validated_end_frame,
                "upload": "image",
            },
            "_meta": {"title": "Load End Frame Image"},
        }

        graph["8"]["class_type"] = "CLIPTextEncode"
        graph["8"]["inputs"] = {
            "clip": ["2", 0],
            "text": positive_prompt,
        }
        graph["9"]["class_type"] = "CLIPTextEncode"
        graph["9"]["inputs"] = {
            "clip": ["2", 0],
            "text": negative_prompt,
        }

        graph["10"] = {
            "class_type": "WanFirstLastFrameToVideo",
            "inputs": {
                "positive": ["8", 0],
                "negative": ["9", 0],
                "vae": ["3", 0],
                "width": width,
                "height": height,
                "length": frame_count,
                "batch_size": 1,
                "start_image": ["7", 0],
                "end_image": ["26", 0],
            },
            "_meta": {"title": "Wan 2.2 First-Last-Frame-to-Video Conditioning"},
        }

        graph["11"] = {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["21", 0],
                "add_noise": "enable",
                "noise_seed": resolved_seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["10", 0],
                "negative": ["10", 1],
                "latent_image": ["10", 2],
                "start_at_step": 0,
                "end_at_step": split_step,
                "return_with_leftover_noise": "enable",
            },
            "_meta": {"title": "KSamplerAdvanced High-Noise Expert Pass"},
        }
        graph["25"] = {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["24", 0],
                "add_noise": "disable",
                "noise_seed": resolved_seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["10", 0],
                "negative": ["10", 1],
                "latent_image": ["11", 0],
                "start_at_step": split_step,
                "end_at_step": steps,
                "return_with_leftover_noise": "disable",
            },
            "_meta": {"title": "KSamplerAdvanced Low-Noise Expert Pass"},
        }

        graph["12"] = _build_vae_decode_node(
            samples_ref=["25", 0],
            vae_ref=["3", 0],
            tiled=tiled_vae_decode,
        )

        graph["13"]["class_type"] = "VHS_VideoCombine"
        graph["13"]["inputs"] = {
            "images": ["12", 0],
            "frame_rate": fps,
            "loop_count": 0,
            "filename_prefix": "rigslate_flf2v",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 18,
            "save_metadata": True,
            "pingpong": False,
            "save_output": True,
        }

        required_model_ids: list[str] = [
            moe_spec.dit_model_id,
            low_noise_dit_model_id,
            moe_spec.clip_model_id,
            moe_spec.vae_model_id,
        ]
        if use_distill_lora:
            if moe_spec.distill_model_id not in required_model_ids:
                required_model_ids.append(moe_spec.distill_model_id)
            if (
                moe_spec.low_noise_distill_model_id is not None
                and moe_spec.low_noise_distill_model_id not in required_model_ids
            ):
                required_model_ids.append(moe_spec.low_noise_distill_model_id)
        if lora_model_id is not None and lora_model_id not in required_model_ids:
            required_model_ids.append(lora_model_id)

        output_fps, rife_multiplier = _inject_post_render_enhancements(
            graph=graph,
            decode_node_id="12",
            combine_node_id="13",
            base_fps=fps,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
            required_model_ids=required_model_ids,
        )
        output_width = width * 2 if upscale_2x else width
        output_height = height * 2 if upscale_2x else height

        base_signature = "|".join(
            (
                template_name,
                moe_spec.dit_filename,
                low_noise_dit_filename,
                moe_spec.clip_filename,
                spec.clip_device,
                moe_spec.vae_filename,
                active_distill_filename or "no_distill",
                active_low_noise_distill_filename or "no_low_distill",
                camera_lora_filename,
            )
        )
        model_signature = _append_post_render_signature(
            base_signature,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
        )
        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "compiler_version": "1.0",
            "job_kind": "wan22_flf2v",
            "template_name": template_name,
            "tier_profile": tier,
            "preset_id": preset_id,
            "engine_backend": "wan22_i2v",
            "model_signature": model_signature,
            "width": width,
            "height": height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": fps,
            "output_fps": output_fps,
            "frame_count": frame_count,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "dual_expert_moe": True,
            "moe_split_step": split_step,
            "high_noise_model": moe_spec.dit_filename,
            "low_noise_model": low_noise_dit_filename,
            "wan22_shift": WAN22_SHIFT,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "use_distill_lora": use_distill_lora,
            "distill_lora_name": active_distill_filename,
            "lora_name": camera_lora_filename,
            "lora_strength": clamped_strength,
            "lora_trigger_phrase": lora_trigger_phrase,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "start_frame": validated_start_frame,
            "end_frame": validated_end_frame,
            "flf2v_enabled": True,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "simulate_oom": simulate_oom,
        }

        resolved_params: dict[str, Any] = {
            "job_kind": "wan22_flf2v",
            "template_name": template_name,
            "tier_profile": tier,
            "engine_backend": "wan22_i2v",
            "quantization": moe_spec.quantization,
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "aspect_ratio": aspect_ratio,
            "stride": stride,
            "width": width,
            "height": height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": fps,
            "output_fps": output_fps,
            "duration_sec": duration_sec,
            "frame_count": frame_count,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "quality_mode": quality_mode,
            "speed_curve": speed_curve,
            "lens_mm": lens_mm,
            "dual_expert_moe": True,
            "moe_split_step": split_step,
            "high_noise_model": moe_spec.dit_filename,
            "low_noise_model": low_noise_dit_filename,
            "wan22_shift": WAN22_SHIFT,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "vae_decode_tile_size": TILED_DECODE_TILE_SIZE if tiled_vae_decode else None,
            "cpu_text_encoder": spec.clip_device == "cpu",
            "block_swap_blocks": spec.block_swap_blocks,
            "teacache_enabled": spec.teacache_enabled,
            "use_distill_lora": use_distill_lora,
            "distill_lora_name": active_distill_filename,
            "preset_id": preset_id,
            "lora_name": camera_lora_filename,
            "lora_strength": clamped_strength,
            "lora_trigger_phrase": lora_trigger_phrase,
            "requested_motion_intensity": requested_strength,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "compiled_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "start_frame_name": validated_start_frame,
            "end_frame_name": validated_end_frame,
            "flf2v_enabled": True,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "simulate_oom": simulate_oom,
        }

        return CompiledWorkflow(
            template_name=template_name,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )

    def _compile_wan21_i2v(
        self,
        *,
        spec: _TierSpec,
        tier: HardwareTierId,
        lora_spec: dict[str, Any],
        lora_trigger_phrase: str,
        visual_style: VisualStyle,
        subtle_film_grain: bool,
        preset_id: str,
        aspect_ratio: str,
        stride: int,
        width: int,
        height: int,
        fps: int,
        duration_sec: int,
        frame_count: int,
        quality_mode: str,
        speed_curve: str,
        lens_mm: int,
        requested_strength: float,
        positive_prompt: str,
        negative_prompt: str,
        resolved_seed: int,
        cleaned_start_frame: str | None,
        tiled_vae_decode: bool,
        tiled_vae_encode: bool,
        upscale_2x: bool,
        interpolate_fps: int,
        audio_mode: AudioMode,
        audio_prompt: str,
        audio_negative_prompt: str,
        audio_steps: int,
        audio_cfg: float,
        enable_audio: bool,
        simulate_oom: bool,
    ) -> CompiledWorkflow:
        use_distill_lora = spec.always_distill or quality_mode == "fast_draft"
        if use_distill_lora:
            steps = WAN21_DISTILL_STEPS
            cfg = WAN21_DISTILL_CFG
        else:
            steps = WAN21_HIGH_STEPS if quality_mode == "high" else WAN21_STANDARD_STEPS
            cfg = QUALITY_CFG_SCALE

        min_strength = max(
            WAN21_MIN_LORA_STRENGTH,
            _as_float(lora_spec.get("min_strength"), WAN21_MIN_LORA_STRENGTH),
        )
        max_strength = min(
            WAN21_MAX_LORA_STRENGTH,
            _as_float(lora_spec.get("max_strength"), WAN21_MAX_LORA_STRENGTH),
        )
        max_strength = max(min_strength, max_strength)
        clamped_strength = round(max(min_strength, min(max_strength, requested_strength)), 4)

        lora_model_id_raw = lora_spec.get("model_id")
        lora_model_id = (
            str(lora_model_id_raw).strip()
            if isinstance(lora_model_id_raw, str) and lora_model_id_raw.strip()
            else None
        )
        raw_camera_lora_name = str(
            lora_spec.get("filename")
            or (f"{lora_model_id}.safetensors" if lora_model_id else f"{preset_id}.safetensors")
        )
        camera_lora_filename = validate_weight_filename(raw_camera_lora_name)

        graph = self._load_template(WAN21_TEMPLATE_NAME)

        graph["1"]["class_type"] = "UNETLoader"
        graph["1"]["inputs"] = {
            "unet_name": WAN21_MODEL_FILENAME,
            "weight_dtype": "default",
        }

        graph["2"]["class_type"] = "CLIPLoader"
        graph["2"]["inputs"] = {
            "clip_name": WAN21_CLIP_FILENAME,
            "type": "wan",
            "device": spec.clip_device,
        }

        graph["3"]["class_type"] = "VAELoader"
        graph["3"]["inputs"] = {"vae_name": WAN21_VAE_FILENAME}

        graph["4"]["class_type"] = "CLIPVisionLoader"
        graph["4"]["inputs"] = {"clip_name": WAN21_CLIP_VISION_FILENAME}

        if use_distill_lora:
            graph["5"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": WAN21_DISTILL_FILENAME,
                    "strength_model": DISTILL_LORA_STRENGTH,
                },
                "_meta": {"title": "LightX2V Step-Distillation LoRA"},
            }
            camera_lora_model_input: list[Any] = ["5", 0]
            active_distill_filename: str | None = WAN21_DISTILL_FILENAME
        else:
            graph.pop("5", None)
            camera_lora_model_input = ["1", 0]
            active_distill_filename = None

        graph["6"]["class_type"] = "LoraLoaderModelOnly"
        graph["6"]["inputs"] = {
            "model": camera_lora_model_input,
            "lora_name": camera_lora_filename,
            "strength_model": clamped_strength,
        }

        graph["14"] = {
            "class_type": "ModelSamplingSD3",
            "inputs": {
                "model": ["6", 0],
                "shift": WAN21_SHIFT,
            },
            "_meta": {"title": "Wan 2.1 Flow-Matching Sampling Shift"},
        }

        graph["8"]["class_type"] = "CLIPTextEncode"
        graph["8"]["inputs"] = {
            "clip": ["2", 0],
            "text": positive_prompt,
        }

        graph["9"]["class_type"] = "CLIPTextEncode"
        graph["9"]["inputs"] = {
            "clip": ["2", 0],
            "text": negative_prompt,
        }

        wan_inputs: dict[str, Any] = {
            "positive": ["8", 0],
            "negative": ["9", 0],
            "vae": ["3", 0],
            "width": width,
            "height": height,
            "length": frame_count,
            "batch_size": 1,
        }
        if cleaned_start_frame is not None:
            graph["7"] = {
                "class_type": "LoadImage",
                "inputs": {
                    "image": cleaned_start_frame,
                    "upload": "image",
                },
                "_meta": {"title": "Load Start Frame Image"},
            }
            graph["15"] = {
                "class_type": "CLIPVisionEncode",
                "inputs": {
                    "clip_vision": ["4", 0],
                    "image": ["7", 0],
                    "crop": "center",
                },
                "_meta": {"title": "Encode Start Frame CLIP Vision Embeddings"},
            }
            wan_inputs["clip_vision_output"] = ["15", 0]
            wan_inputs["start_image"] = ["7", 0]
        else:
            graph.pop("7", None)
            graph.pop("15", None)

        graph["10"]["class_type"] = "WanImageToVideo"
        graph["10"]["inputs"] = wan_inputs

        graph["11"]["class_type"] = "KSampler"
        graph["11"]["inputs"] = {
            "model": ["14", 0],
            "positive": ["10", 0],
            "negative": ["10", 1],
            "latent_image": ["10", 2],
            "seed": resolved_seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        }

        graph["12"] = _build_vae_decode_node(
            samples_ref=["11", 0],
            vae_ref=["3", 0],
            tiled=tiled_vae_decode,
        )

        graph["13"]["class_type"] = "VHS_VideoCombine"
        graph["13"]["inputs"] = {
            "images": ["12", 0],
            "frame_rate": fps,
            "loop_count": 0,
            "filename_prefix": "rigslate_take",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 19,
            "save_metadata": True,
            "pingpong": False,
            "save_output": True,
        }

        required_model_ids: list[str] = [
            WAN21_MODEL_ID,
            WAN21_CLIP_MODEL_ID,
            WAN21_VAE_MODEL_ID,
            WAN21_CLIP_VISION_MODEL_ID,
        ]
        if use_distill_lora:
            required_model_ids.append(WAN21_DISTILL_MODEL_ID)
        if lora_model_id is not None and lora_model_id not in required_model_ids:
            required_model_ids.append(lora_model_id)

        output_fps, rife_multiplier = _inject_post_render_enhancements(
            graph=graph,
            decode_node_id="12",
            combine_node_id="13",
            base_fps=fps,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
            required_model_ids=required_model_ids,
        )
        output_width = width * 2 if upscale_2x else width
        output_height = height * 2 if upscale_2x else height

        base_signature = WAN21_SIGNATURE_PREFIX + "|".join(
            (
                WAN21_TEMPLATE_NAME,
                WAN21_MODEL_FILENAME,
                WAN21_CLIP_FILENAME,
                spec.clip_device,
                WAN21_VAE_FILENAME,
                active_distill_filename or "no_distill",
                camera_lora_filename,
            )
        )
        model_signature = _append_post_render_signature(
            base_signature,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
        )

        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "compiler_version": "1.0",
            "template_name": WAN21_TEMPLATE_NAME,
            "tier_profile": tier,
            "preset_id": preset_id,
            "engine_backend": "wan21_i2v",
            "model_signature": model_signature,
            "width": width,
            "height": height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": fps,
            "output_fps": output_fps,
            "frame_count": frame_count,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "use_distill_lora": use_distill_lora,
            "distill_lora_name": active_distill_filename,
            "lora_name": camera_lora_filename,
            "lora_strength": clamped_strength,
            "lora_trigger_phrase": lora_trigger_phrase,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "start_frame": cleaned_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "simulate_oom": simulate_oom,
        }

        resolved_params: dict[str, Any] = {
            "template_name": WAN21_TEMPLATE_NAME,
            "tier_profile": tier,
            "engine_backend": "wan21_i2v",
            "quantization": "FP8_E4M3FN",
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "aspect_ratio": aspect_ratio,
            "stride": stride,
            "width": width,
            "height": height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": fps,
            "output_fps": output_fps,
            "duration_sec": duration_sec,
            "frame_count": frame_count,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "quality_mode": quality_mode,
            "speed_curve": speed_curve,
            "lens_mm": lens_mm,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "vae_decode_tile_size": TILED_DECODE_TILE_SIZE if tiled_vae_decode else None,
            "cpu_text_encoder": spec.clip_device == "cpu",
            "block_swap_blocks": spec.block_swap_blocks,
            "teacache_enabled": spec.teacache_enabled,
            "use_distill_lora": use_distill_lora,
            "distill_lora_name": active_distill_filename,
            "preset_id": preset_id,
            "lora_name": camera_lora_filename,
            "lora_strength": clamped_strength,
            "lora_trigger_phrase": lora_trigger_phrase,
            "requested_motion_intensity": requested_strength,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "compiled_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "start_frame_name": cleaned_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "simulate_oom": simulate_oom,
        }

        return CompiledWorkflow(
            template_name=WAN21_TEMPLATE_NAME,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )

    def _compile_ltx_i2v(
        self,
        *,
        spec: _TierSpec,
        tier: HardwareTierId,
        visual_style: VisualStyle,
        subtle_film_grain: bool,
        preset_id: str,
        aspect_ratio: str,
        stride: int,
        width: int,
        height: int,
        fps: int,
        duration_sec: int,
        frame_count: int,
        quality_mode: str,
        speed_curve: str,
        lens_mm: int,
        clamped_strength: float,
        requested_strength: float,
        positive_prompt: str,
        negative_prompt: str,
        resolved_seed: int,
        cleaned_start_frame: str | None,
        tiled_vae_decode: bool,
        tiled_vae_encode: bool,
        upscale_2x: bool,
        interpolate_fps: int,
        audio_mode: AudioMode,
        audio_prompt: str,
        audio_negative_prompt: str,
        audio_steps: int,
        audio_cfg: float,
        enable_audio: bool,
        simulate_oom: bool,
        use_ltx_camera_lora: bool = True,
    ) -> CompiledWorkflow:
        steps = LTX_DISTILLED_STEPS
        cfg = LTX_DISTILLED_CFG
        use_fp8_checkpoint = tier in {"tier_std_16g", "tier_pro_24g"}
        use_ltx_native_audio = audio_mode == "ltx_native"

        stage1_width = max(64, (width // 64) * 32)
        stage1_height = max(64, (height // 64) * 32)
        hd_width = stage1_width * 2
        hd_height = stage1_height * 2

        graph = self._load_template(LTX_TEMPLATE_NAME)

        if use_fp8_checkpoint:
            graph["1"] = {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {
                    "ckpt_name": LTX_FP8_FILENAME,
                },
                "_meta": {"title": "Load LTX-2.3 22B Distilled FP8 Checkpoint"},
            }
            graph.pop("18", None)
            video_vae_ref: list[Any] = ["1", 2]
            text_encoder_device = spec.clip_device
            connectors_filename = LTX_FP8_FILENAME
            audio_vae_ckpt_name = LTX_FP8_FILENAME
            primary_model_filename = LTX_FP8_FILENAME
            video_vae_filename = LTX_FP8_FILENAME
            quantization = "FP8_E4M3FN"
            required_model_ids: list[str] = [
                LTX_FP8_MODEL_ID,
                LTX_TEXT_ENCODER_MODEL_ID,
                LTX_UPSCALER_MODEL_ID,
            ]
        else:
            graph["1"] = {
                "class_type": "UnetLoaderGGUF",
                "inputs": {
                    "unet_name": LTX_GGUF_FILENAME,
                },
                "_meta": {"title": "Load LTX-2.3 22B Distilled GGUF Model"},
            }
            graph["18"] = {
                "class_type": "VAELoader",
                "inputs": {
                    "vae_name": LTX_VIDEO_VAE_FILENAME,
                },
                "_meta": {"title": "Load LTX-2.3 Video VAE"},
            }
            video_vae_ref = ["18", 0]
            text_encoder_device = "cpu"
            connectors_filename = LTX_CONNECTORS_FILENAME
            audio_vae_ckpt_name = LTX_AUDIO_VAE_FILENAME
            primary_model_filename = LTX_GGUF_FILENAME
            video_vae_filename = LTX_VIDEO_VAE_FILENAME
            quantization = "Q4_K_M"
            required_model_ids = [
                LTX_GGUF_MODEL_ID,
                LTX_VIDEO_VAE_MODEL_ID,
                LTX_CONNECTORS_MODEL_ID,
                LTX_TEXT_ENCODER_MODEL_ID,
                LTX_UPSCALER_MODEL_ID,
            ]
            if use_ltx_native_audio:
                required_model_ids.append(LTX_AUDIO_VAE_MODEL_ID)

        ltx_camera_trigger = LTX_CAMERA_TRIGGER_BY_PRESET.get(preset_id)
        ltx_camera_lora_applied = bool(use_ltx_camera_lora and ltx_camera_trigger is not None)
        ltx_camera_lora_strength: float | None = None
        ltx_camera_lora_filename: str | None = None
        if ltx_camera_lora_applied and ltx_camera_trigger is not None:
            ltx_camera_lora_strength = round(
                min(
                    LTX_CAMERA_LORA_MAX_STRENGTH,
                    max(LTX_CAMERA_LORA_MIN_STRENGTH, requested_strength),
                ),
                2,
            )
            ltx_camera_lora_filename = LTX_CAMERA_LORA_FILENAME
            graph["35"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": LTX_CAMERA_LORA_FILENAME,
                    "strength_model": ltx_camera_lora_strength,
                },
                "_meta": {"title": "LTX-2.3 Camera Controls LoRA"},
            }
            model_ref: list[Any] = ["35", 0]
            if LTX_CAMERA_LORA_MODEL_ID not in required_model_ids:
                required_model_ids.append(LTX_CAMERA_LORA_MODEL_ID)
        else:
            graph.pop("35", None)
            model_ref = ["1", 0]
            ltx_camera_trigger = None

        graph["2"] = {
            "class_type": "LTXAVTextEncoderLoader",
            "inputs": {
                "text_encoder": LTX_TEXT_ENCODER_FILENAME,
                "ckpt_name": connectors_filename,
                "device": text_encoder_device,
            },
            "_meta": {"title": "Load LTX-2.3 Gemma 3 12B Text Encoder"},
        }

        compiled_positive_prompt = positive_prompt
        if (
            ltx_camera_lora_applied
            and ltx_camera_trigger is not None
            and ltx_camera_trigger.lower() not in compiled_positive_prompt.lower()
        ):
            if compiled_positive_prompt:
                compiled_positive_prompt = f"{ltx_camera_trigger}, {compiled_positive_prompt}"
            else:
                compiled_positive_prompt = ltx_camera_trigger
        if use_ltx_native_audio and audio_prompt:
            if compiled_positive_prompt:
                compiled_positive_prompt = f"{compiled_positive_prompt}, audio: {audio_prompt}"
            else:
                compiled_positive_prompt = f"audio: {audio_prompt}"

        graph["5"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["2", 0],
                "text": compiled_positive_prompt,
            },
            "_meta": {"title": "Positive Prompt Conditioning"},
        }
        graph["6"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["2", 0],
                "text": negative_prompt,
            },
            "_meta": {"title": "Negative Prompt Conditioning"},
        }
        graph["7"] = {
            "class_type": "LTXVConditioning",
            "inputs": {
                "positive": ["5", 0],
                "negative": ["6", 0],
                "frame_rate": fps,
            },
            "_meta": {"title": "LTX-2.3 Frame Rate Conditioning"},
        }

        graph["20"] = {
            "class_type": "EmptyLTXVLatentVideo",
            "inputs": {
                "width": stage1_width,
                "height": stage1_height,
                "length": frame_count,
                "batch_size": 1,
            },
            "_meta": {"title": "Stage 1 Empty LTX-2.3 Video Latent"},
        }

        raw_ltx_strength = (
            clamped_strength if math.isfinite(clamped_strength) else LTX_I2V_INPLACE_STRENGTH
        )
        ltx_i2v_strength = round(min(1.0, max(0.0, raw_ltx_strength)), 4)

        if cleaned_start_frame is not None:
            graph["4"] = {
                "class_type": "LoadImage",
                "inputs": {
                    "image": cleaned_start_frame,
                    "upload": "image",
                },
                "_meta": {"title": "Load Start Frame Image"},
            }
            graph["19"] = {
                "class_type": "LTXVPreprocess",
                "inputs": {
                    "image": ["4", 0],
                    "img_compression": LTX_DEFAULT_IMG_COMPRESSION,
                },
                "_meta": {"title": "LTX-2.3 Start Frame Preprocess"},
            }
            graph["8"] = {
                "class_type": "LTXVImgToVideoInplace",
                "inputs": {
                    "vae": video_vae_ref,
                    "image": ["19", 0],
                    "latent": ["20", 0],
                    "strength": ltx_i2v_strength,
                    "bypass": False,
                },
                "_meta": {"title": "Stage 1 LTX-2.3 Image-to-Video Inplace Conditioning"},
            }
            stage1_video_latent_ref: list[Any] = ["8", 0]
        else:
            for start_node_id in ("4", "19", "8", "27"):
                graph.pop(start_node_id, None)
            stage1_video_latent_ref = ["20", 0]

        graph["21"] = {
            "class_type": "RandomNoise",
            "inputs": {
                "noise_seed": resolved_seed,
            },
            "_meta": {"title": "Stage 1 Random Noise"},
        }
        graph["22"] = {
            "class_type": "KSamplerSelect",
            "inputs": {
                "sampler_name": "euler",
            },
            "_meta": {"title": "Stage 1 Sampler Select (Euler)"},
        }
        graph["23"] = {
            "class_type": "ManualSigmas",
            "inputs": {
                "sigmas": LTX_STAGE1_SIGMAS,
            },
            "_meta": {"title": "Stage 1 Distilled Sigma Schedule"},
        }
        graph["24"] = {
            "class_type": "CFGGuider",
            "inputs": {
                "model": model_ref,
                "positive": ["7", 0],
                "negative": ["7", 1],
                "cfg": LTX_DISTILLED_CFG,
            },
            "_meta": {"title": "Stage 1 CFG Guider"},
        }

        combine_inputs: dict[str, Any] = {
            "images": ["10", 0],
            "frame_rate": fps,
            "loop_count": 0,
            "filename_prefix": "rigslate_ltx_take",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 19,
            "save_metadata": True,
            "pingpong": False,
            "save_output": True,
        }

        if use_ltx_native_audio:
            graph["3"] = {
                "class_type": "LTXVAudioVAELoader",
                "inputs": {
                    "ckpt_name": audio_vae_ckpt_name,
                },
                "_meta": {"title": "Load LTX-2.3 Audio VAE"},
            }
            graph["14"] = {
                "class_type": "LTXVEmptyLatentAudio",
                "inputs": {
                    "frames_number": frame_count,
                    "frame_rate": fps,
                    "batch_size": 1,
                    "audio_vae": ["3", 0],
                },
                "_meta": {"title": "Empty LTX-2.3 Audio Latent"},
            }
            graph["15"] = {
                "class_type": "LTXVConcatAVLatent",
                "inputs": {
                    "video_latent": stage1_video_latent_ref,
                    "audio_latent": ["14", 0],
                },
                "_meta": {"title": "Stage 1 Concatenate LTX-2.3 Video and Audio Latents"},
            }
            graph["9"] = {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["21", 0],
                    "guider": ["24", 0],
                    "sampler": ["22", 0],
                    "sigmas": ["23", 0],
                    "latent_image": ["15", 0],
                },
                "_meta": {"title": "Stage 1 Joint AV Distilled Sampler"},
            }
            graph["16"] = {
                "class_type": "LTXVSeparateAVLatent",
                "inputs": {
                    "av_latent": ["9", 0],
                },
                "_meta": {"title": "Stage 1 Separate Video and Audio Latents"},
            }
            upscale_input_ref: list[Any] = ["16", 0]
        else:
            for audio_node_id in ("3", "14", "15", "16", "17", "28", "34"):
                graph.pop(audio_node_id, None)
            graph["9"] = {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["21", 0],
                    "guider": ["24", 0],
                    "sampler": ["22", 0],
                    "sigmas": ["23", 0],
                    "latent_image": stage1_video_latent_ref,
                },
                "_meta": {"title": "Stage 1 Distilled Sampler"},
            }
            upscale_input_ref = ["9", 0]

        graph["25"] = {
            "class_type": "LatentUpscaleModelLoader",
            "inputs": {
                "model_name": LTX_UPSCALER_FILENAME,
            },
            "_meta": {"title": "Load LTX-2.3 Spatial 2x Latent Upscaler"},
        }
        graph["26"] = {
            "class_type": "LTXVLatentUpsampler",
            "inputs": {
                "samples": upscale_input_ref,
                "upscale_model": ["25", 0],
                "vae": video_vae_ref,
            },
            "_meta": {"title": "Spatial 2x Latent Upsample"},
        }

        if cleaned_start_frame is not None:
            graph["27"] = {
                "class_type": "LTXVImgToVideoInplace",
                "inputs": {
                    "vae": video_vae_ref,
                    "image": ["19", 0],
                    "latent": ["26", 0],
                    "strength": ltx_i2v_strength,
                    "bypass": False,
                },
                "_meta": {"title": "Stage 2 LTX-2.3 Image-to-Video Inplace Conditioning"},
            }
            stage2_video_latent_ref: list[Any] = ["27", 0]
        else:
            stage2_video_latent_ref = ["26", 0]

        graph["29"] = {
            "class_type": "RandomNoise",
            "inputs": {
                "noise_seed": resolved_seed,
            },
            "_meta": {"title": "Stage 2 Random Noise"},
        }
        graph["30"] = {
            "class_type": "KSamplerSelect",
            "inputs": {
                "sampler_name": "euler",
            },
            "_meta": {"title": "Stage 2 Sampler Select (Euler)"},
        }
        graph["31"] = {
            "class_type": "ManualSigmas",
            "inputs": {
                "sigmas": LTX_STAGE2_SIGMAS,
            },
            "_meta": {"title": "Stage 2 Refinement Sigma Schedule"},
        }
        graph["32"] = {
            "class_type": "CFGGuider",
            "inputs": {
                "model": model_ref,
                "positive": ["7", 0],
                "negative": ["7", 1],
                "cfg": LTX_DISTILLED_CFG,
            },
            "_meta": {"title": "Stage 2 CFG Guider"},
        }

        if use_ltx_native_audio:
            graph["28"] = {
                "class_type": "LTXVConcatAVLatent",
                "inputs": {
                    "video_latent": stage2_video_latent_ref,
                    "audio_latent": ["16", 1],
                },
                "_meta": {"title": "Stage 2 Concatenate Upscaled Video and Audio Latents"},
            }
            graph["33"] = {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["29", 0],
                    "guider": ["32", 0],
                    "sampler": ["30", 0],
                    "sigmas": ["31", 0],
                    "latent_image": ["28", 0],
                },
                "_meta": {"title": "Stage 2 HD Joint AV Refinement Sampler"},
            }
            graph["34"] = {
                "class_type": "LTXVSeparateAVLatent",
                "inputs": {
                    "av_latent": ["33", 0],
                },
                "_meta": {"title": "Stage 2 Separate Video and Audio Latents"},
            }
            graph["10"] = _build_vae_decode_node(
                samples_ref=["34", 0],
                vae_ref=video_vae_ref,
                tiled=tiled_vae_decode,
            )
            graph["17"] = {
                "class_type": "LTXVAudioVAEDecode",
                "inputs": {
                    "samples": ["34", 1],
                    "audio_vae": ["3", 0],
                },
                "_meta": {"title": "Decode LTX-2.3 Audio Latent"},
            }
            combine_inputs["audio"] = ["17", 0]
        else:
            graph["33"] = {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["29", 0],
                    "guider": ["32", 0],
                    "sampler": ["30", 0],
                    "sigmas": ["31", 0],
                    "latent_image": stage2_video_latent_ref,
                },
                "_meta": {"title": "Stage 2 HD Refinement Sampler"},
            }
            graph["10"] = _build_vae_decode_node(
                samples_ref=["33", 0],
                vae_ref=video_vae_ref,
                tiled=tiled_vae_decode,
            )

        graph["11"] = {
            "class_type": "VHS_VideoCombine",
            "inputs": combine_inputs,
            "_meta": {"title": "Combine Video and Audio (MP4)"},
        }

        output_fps, rife_multiplier = _inject_post_render_enhancements(
            graph=graph,
            decode_node_id="10",
            combine_node_id="11",
            base_fps=fps,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
            required_model_ids=required_model_ids,
        )
        output_width = hd_width * 2 if upscale_2x else hd_width
        output_height = hd_height * 2 if upscale_2x else hd_height

        audio_sig_tag = "ltx_native" if use_ltx_native_audio else "no_audio"
        audio_vae_tag = audio_vae_ckpt_name if use_ltx_native_audio else "no_audio_vae"
        cam_lora_tag = LTX_CAMERA_LORA_FILENAME if ltx_camera_lora_applied else "no_cam_lora"
        base_signature = LTX_SIGNATURE_PREFIX + "|".join(
            (
                LTX_TEMPLATE_NAME,
                primary_model_filename,
                LTX_TEXT_ENCODER_FILENAME,
                connectors_filename,
                text_encoder_device,
                video_vae_filename,
                LTX_UPSCALER_FILENAME,
                audio_vae_tag,
                audio_sig_tag,
                cam_lora_tag,
            )
        )
        model_signature = _append_post_render_signature(
            base_signature,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
        )

        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "compiler_version": "1.0",
            "template_name": LTX_TEMPLATE_NAME,
            "tier_profile": tier,
            "preset_id": preset_id,
            "engine_backend": "ltx_i2v",
            "model_signature": model_signature,
            "width": hd_width,
            "height": hd_height,
            "output_width": output_width,
            "output_height": output_height,
            "two_stage_hd": True,
            "stage1_width": stage1_width,
            "stage1_height": stage1_height,
            "stage1_sigmas": LTX_STAGE1_SIGMAS,
            "stage2_sigmas": LTX_STAGE2_SIGMAS,
            "stage1_steps": 8,
            "stage2_steps": 3,
            "fps": fps,
            "output_fps": output_fps,
            "frame_count": frame_count,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "ltx_camera_lora_applied": ltx_camera_lora_applied,
            "ltx_camera_trigger": ltx_camera_trigger,
            "ltx_camera_lora_filename": ltx_camera_lora_filename,
            "ltx_camera_lora_strength": ltx_camera_lora_strength,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "start_frame": cleaned_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "simulate_oom": simulate_oom,
        }

        resolved_params: dict[str, Any] = {
            "template_name": LTX_TEMPLATE_NAME,
            "tier_profile": tier,
            "engine_backend": "ltx_i2v",
            "quantization": quantization,
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "aspect_ratio": aspect_ratio,
            "stride": stride,
            "width": hd_width,
            "height": hd_height,
            "output_width": output_width,
            "output_height": output_height,
            "two_stage_hd": True,
            "stage1_width": stage1_width,
            "stage1_height": stage1_height,
            "stage1_sigmas": LTX_STAGE1_SIGMAS,
            "stage2_sigmas": LTX_STAGE2_SIGMAS,
            "stage1_steps": 8,
            "stage2_steps": 3,
            "fps": fps,
            "output_fps": output_fps,
            "duration_sec": duration_sec,
            "frame_count": frame_count,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "quality_mode": quality_mode,
            "speed_curve": speed_curve,
            "lens_mm": lens_mm,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "vae_decode_tile_size": TILED_DECODE_TILE_SIZE if tiled_vae_decode else None,
            "cpu_text_encoder": text_encoder_device == "cpu",
            "block_swap_blocks": spec.block_swap_blocks,
            "teacache_enabled": False,
            "use_distill_lora": False,
            "distill_lora_name": None,
            "ltx_camera_lora_applied": ltx_camera_lora_applied,
            "ltx_camera_trigger": ltx_camera_trigger,
            "ltx_camera_lora_filename": ltx_camera_lora_filename,
            "ltx_camera_lora_strength": ltx_camera_lora_strength,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "preset_id": preset_id,
            "requested_motion_intensity": requested_strength,
            "compiled_prompt": compiled_positive_prompt,
            "negative_prompt": negative_prompt,
            "start_frame_name": cleaned_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "simulate_oom": simulate_oom,
        }

        return CompiledWorkflow(
            template_name=LTX_TEMPLATE_NAME,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )

    def _compile_uni3c_3dcam(
        self,
        *,
        spec: _TierSpec,
        tier: HardwareTierId,
        params: dict[str, Any],
        visual_style: VisualStyle,
        subtle_film_grain: bool,
        preset_id: str,
        aspect_ratio: str,
        stride: int,
        width: int,
        height: int,
        fps: int,
        duration_sec: int,
        frame_count: int,
        quality_mode: str,
        speed_curve: str,
        lens_mm: int,
        clamped_strength: float,
        requested_strength: float,
        positive_prompt: str,
        negative_prompt: str,
        resolved_seed: int,
        cleaned_start_frame: str | None,
        tiled_vae_decode: bool,
        tiled_vae_encode: bool,
        upscale_2x: bool,
        interpolate_fps: int,
        audio_mode: AudioMode,
        audio_prompt: str,
        audio_negative_prompt: str,
        audio_steps: int,
        audio_cfg: float,
        enable_audio: bool,
        simulate_oom: bool,
    ) -> CompiledWorkflow:
        raw_trajectory = params.get("camera_trajectory")
        if raw_trajectory is not None and not isinstance(raw_trajectory, list):
            raise RequestValidationError("camera_trajectory must be a list of keyframe objects.")
        trajectory = build_extrinsic_trajectory(raw_trajectory, frame_count, preset_id)
        trajectory_json = json.dumps(trajectory, separators=(",", ":"))
        initial_fov_deg = float(trajectory[0]["fov_deg"])

        use_distill_lora, steps, cfg = _resolve_sampling_config(spec, quality_mode)
        graph = self._load_template(UNI3C_TEMPLATE_NAME)

        if spec.template_name == FP8_TEMPLATE_NAME:
            graph["1"]["class_type"] = "UNETLoader"
            graph["1"]["inputs"] = {
                "unet_name": spec.dit_filename,
                "weight_dtype": "default",
            }
        else:
            graph["1"]["class_type"] = "UnetLoaderGGUF"
            graph["1"]["inputs"] = {
                "unet_name": spec.dit_filename,
            }

        graph["2"]["class_type"] = "CLIPLoader"
        graph["2"]["inputs"] = {
            "clip_name": spec.clip_filename,
            "type": "wan",
            "device": spec.clip_device,
        }
        graph["3"]["class_type"] = "VAELoader"
        graph["3"]["inputs"] = {"vae_name": spec.vae_filename}
        graph["4"]["class_type"] = "CLIPVisionLoader"
        graph["4"]["inputs"] = {"clip_name": spec.clip_vision_filename}

        graph["5"]["class_type"] = "Uni3CModelLoader"
        graph["5"]["inputs"] = {
            "controlnet_name": UNI3C_MODEL_FILENAME,
        }
        graph["6"]["class_type"] = "Uni3CCameraTrajectory"
        graph["6"]["inputs"] = {
            "trajectory_json": trajectory_json,
            "fov_deg": initial_fov_deg,
            "frame_count": frame_count,
            "width": width,
            "height": height,
        }

        graph["8"]["class_type"] = "CLIPTextEncode"
        graph["8"]["inputs"] = {
            "clip": ["2", 0],
            "text": positive_prompt,
        }
        graph["9"]["class_type"] = "CLIPTextEncode"
        graph["9"]["inputs"] = {
            "clip": ["2", 0],
            "text": negative_prompt,
        }

        wan_inputs: dict[str, Any] = {
            "positive": ["8", 0],
            "negative": ["9", 0],
            "vae": ["3", 0],
            "width": width,
            "height": height,
            "length": frame_count,
            "batch_size": 1,
        }
        if use_distill_lora:
            graph["15"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": spec.distill_filename,
                    "strength_model": DISTILL_LORA_STRENGTH,
                },
                "_meta": {"title": "LightX2V Step-Distillation LoRA"},
            }
            uni3c_model_input: list[Any] = ["15", 0]
            active_distill_filename: str | None = spec.distill_filename
        else:
            graph.pop("15", None)
            uni3c_model_input = ["1", 0]
            active_distill_filename = None

        uni3c_apply_inputs: dict[str, Any] = {
            "model": uni3c_model_input,
            "uni3c_controlnet": ["5", 0],
            "camera_trajectory": ["6", 0],
            "strength": clamped_strength,
            "start_percent": 0.0,
            "end_percent": 1.0,
        }
        if cleaned_start_frame is not None:
            graph["7"] = {
                "class_type": "LoadImage",
                "inputs": {
                    "image": cleaned_start_frame,
                    "upload": "image",
                },
                "_meta": {"title": "Load Start Frame Image"},
            }
            wan_inputs["start_image"] = ["7", 0]
            uni3c_apply_inputs["start_image"] = ["7", 0]
        else:
            graph.pop("7", None)

        graph["10"]["class_type"] = "WanImageToVideo"
        graph["10"]["inputs"] = wan_inputs
        graph["11"]["class_type"] = "Uni3CApplyControl"
        graph["11"]["inputs"] = uni3c_apply_inputs

        graph["12"]["class_type"] = "KSampler"
        graph["12"]["inputs"] = {
            "model": ["11", 0],
            "positive": ["10", 0],
            "negative": ["10", 1],
            "latent_image": ["10", 2],
            "seed": resolved_seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        }

        graph["13"] = _build_vae_decode_node(
            samples_ref=["12", 0],
            vae_ref=["3", 0],
            tiled=tiled_vae_decode,
        )

        graph["14"]["class_type"] = "VHS_VideoCombine"
        graph["14"]["inputs"] = {
            "images": ["13", 0],
            "frame_rate": fps,
            "loop_count": 0,
            "filename_prefix": "rigslate_uni3c_take",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 19,
            "save_metadata": True,
            "pingpong": False,
            "save_output": True,
        }

        required_model_ids: list[str] = [
            spec.dit_model_id,
            spec.clip_model_id,
            spec.vae_model_id,
            spec.clip_vision_model_id,
            UNI3C_MODEL_ID,
        ]
        if use_distill_lora and spec.distill_model_id not in required_model_ids:
            required_model_ids.append(spec.distill_model_id)

        output_fps, rife_multiplier = _inject_post_render_enhancements(
            graph=graph,
            decode_node_id="13",
            combine_node_id="14",
            base_fps=fps,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
            required_model_ids=required_model_ids,
        )
        output_width = width * 2 if upscale_2x else width
        output_height = height * 2 if upscale_2x else height

        base_signature = UNI3C_SIGNATURE_PREFIX + "|".join(
            (
                UNI3C_TEMPLATE_NAME,
                spec.dit_filename,
                UNI3C_MODEL_FILENAME,
                spec.clip_filename,
                spec.clip_device,
                spec.vae_filename,
                active_distill_filename or "no_distill",
            )
        )
        model_signature = _append_post_render_signature(
            base_signature,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
        )

        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "compiler_version": "1.0",
            "template_name": UNI3C_TEMPLATE_NAME,
            "tier_profile": tier,
            "preset_id": preset_id,
            "engine_backend": "uni3c_3dcam",
            "model_signature": model_signature,
            "width": width,
            "height": height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": fps,
            "output_fps": output_fps,
            "frame_count": frame_count,
            "trajectory_frames": len(trajectory),
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "use_distill_lora": use_distill_lora,
            "distill_lora_name": active_distill_filename,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "start_frame": cleaned_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "simulate_oom": simulate_oom,
        }

        resolved_params: dict[str, Any] = {
            "template_name": UNI3C_TEMPLATE_NAME,
            "tier_profile": tier,
            "engine_backend": "uni3c_3dcam",
            "quantization": spec.quantization,
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "aspect_ratio": aspect_ratio,
            "stride": stride,
            "width": width,
            "height": height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": fps,
            "output_fps": output_fps,
            "duration_sec": duration_sec,
            "frame_count": frame_count,
            "trajectory_frames": len(trajectory),
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "quality_mode": quality_mode,
            "speed_curve": speed_curve,
            "lens_mm": lens_mm,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "vae_decode_tile_size": TILED_DECODE_TILE_SIZE if tiled_vae_decode else None,
            "cpu_text_encoder": spec.clip_device == "cpu",
            "block_swap_blocks": spec.block_swap_blocks,
            "teacache_enabled": spec.teacache_enabled,
            "use_distill_lora": use_distill_lora,
            "distill_lora_name": active_distill_filename,
            "preset_id": preset_id,
            "uni3c_model": UNI3C_MODEL_FILENAME,
            "control_strength": clamped_strength,
            "requested_motion_intensity": requested_strength,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "compiled_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "start_frame_name": cleaned_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "simulate_oom": simulate_oom,
        }

        return CompiledWorkflow(
            template_name=UNI3C_TEMPLATE_NAME,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )

    def _compile_recammaster_v2v(
        self,
        *,
        spec: _TierSpec,
        tier: HardwareTierId,
        params: dict[str, Any],
        visual_style: VisualStyle,
        subtle_film_grain: bool,
        preset_id: str,
        aspect_ratio: str,
        stride: int,
        width: int,
        height: int,
        fps: int,
        duration_sec: int,
        frame_count: int,
        quality_mode: str,
        speed_curve: str,
        lens_mm: int,
        clamped_strength: float,
        requested_strength: float,
        positive_prompt: str,
        negative_prompt: str,
        resolved_seed: int,
        cleaned_start_frame: str | None,
        source_video_filename: str | None,
        tiled_vae_decode: bool,
        tiled_vae_encode: bool,
        upscale_2x: bool,
        interpolate_fps: int,
        audio_mode: AudioMode,
        audio_prompt: str,
        audio_negative_prompt: str,
        audio_steps: int,
        audio_cfg: float,
        enable_audio: bool,
        simulate_oom: bool,
    ) -> CompiledWorkflow:
        raw_param_video = params.get("source_video_filename")
        if isinstance(source_video_filename, str) and source_video_filename.strip():
            raw_source_video = source_video_filename
        elif isinstance(raw_param_video, str) and raw_param_video.strip():
            raw_source_video = raw_param_video
        elif cleaned_start_frame is not None:
            raw_source_video = cleaned_start_frame
        else:
            raise RequestValidationError(
                "ReCamMaster V2V backend requires a source video filename."
            )
        cleaned_source_video = _validate_media_filename(
            raw_source_video,
            field_label="Source video filename",
        )

        raw_trajectory = params.get("camera_trajectory")
        if raw_trajectory is not None and not isinstance(raw_trajectory, list):
            raise RequestValidationError("camera_trajectory must be a list of keyframe objects.")
        trajectory = build_extrinsic_trajectory(raw_trajectory, frame_count, preset_id)
        trajectory_json = json.dumps(trajectory, separators=(",", ":"))
        initial_fov_deg = float(trajectory[0]["fov_deg"])

        if quality_mode == "high":
            steps = spec.high_steps
        elif quality_mode == "standard":
            steps = spec.standard_steps
        else:
            steps = spec.draft_steps
        cfg = QUALITY_CFG_SCALE

        graph = self._load_template(RECAMMASTER_TEMPLATE_NAME)
        graph["1"]["class_type"] = "ReCamMasterLoader"
        graph["1"]["inputs"] = {
            "model_name": RECAMMASTER_MODEL_FILENAME,
            "weight_dtype": "bf16",
        }
        graph["2"]["class_type"] = "CLIPLoader"
        graph["2"]["inputs"] = {
            "clip_name": spec.clip_filename,
            "type": "wan",
            "device": spec.clip_device,
        }
        graph["3"]["class_type"] = "VAELoader"
        graph["3"]["inputs"] = {
            "vae_name": RECAMMASTER_VAE_FILENAME,
        }
        graph["4"]["class_type"] = "VHS_LoadVideo"
        graph["4"]["inputs"] = {
            "video": cleaned_source_video,
            "force_rate": fps,
            "force_size": "Custom",
            "custom_width": width,
            "custom_height": height,
            "frame_load_cap": frame_count,
            "skip_first_frames": 0,
            "select_every_nth": 1,
        }
        graph["5"]["class_type"] = "VAEEncode"
        graph["5"]["inputs"] = {
            "pixels": ["4", 0],
            "vae": ["3", 0],
        }
        graph["6"]["class_type"] = "ReCamMasterTrajectory"
        graph["6"]["inputs"] = {
            "model": ["1", 0],
            "source_latent": ["5", 0],
            "trajectory_json": trajectory_json,
            "fov_deg": initial_fov_deg,
            "frame_count": frame_count,
            "width": width,
            "height": height,
        }
        graph["7"]["class_type"] = "CLIPTextEncode"
        graph["7"]["inputs"] = {
            "clip": ["2", 0],
            "text": positive_prompt,
        }
        graph["8"]["class_type"] = "CLIPTextEncode"
        graph["8"]["inputs"] = {
            "clip": ["2", 0],
            "text": negative_prompt,
        }
        graph["9"]["class_type"] = "KSampler"
        graph["9"]["inputs"] = {
            "model": ["6", 0],
            "positive": ["7", 0],
            "negative": ["8", 0],
            "latent_image": ["6", 1],
            "seed": resolved_seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        }

        graph["10"] = _build_vae_decode_node(
            samples_ref=["9", 0],
            vae_ref=["3", 0],
            tiled=tiled_vae_decode,
        )

        graph["11"]["class_type"] = "VHS_VideoCombine"
        graph["11"]["inputs"] = {
            "images": ["10", 0],
            "frame_rate": fps,
            "loop_count": 0,
            "filename_prefix": "rigslate_recam_take",
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 19,
            "save_metadata": True,
            "pingpong": False,
            "save_output": True,
        }

        required_model_ids: list[str] = [
            RECAMMASTER_MODEL_ID,
            spec.clip_model_id,
            RECAMMASTER_VAE_MODEL_ID,
        ]
        output_fps, rife_multiplier = _inject_post_render_enhancements(
            graph=graph,
            decode_node_id="10",
            combine_node_id="11",
            base_fps=fps,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
            required_model_ids=required_model_ids,
        )
        output_width = width * 2 if upscale_2x else width
        output_height = height * 2 if upscale_2x else height

        base_signature = RECAMMASTER_SIGNATURE_PREFIX + "|".join(
            (
                RECAMMASTER_TEMPLATE_NAME,
                RECAMMASTER_MODEL_FILENAME,
                spec.clip_filename,
                spec.clip_device,
                RECAMMASTER_VAE_FILENAME,
            )
        )
        model_signature = _append_post_render_signature(
            base_signature,
            upscale_2x=upscale_2x,
            interpolate_fps=interpolate_fps,
        )

        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "compiler_version": "1.0",
            "template_name": RECAMMASTER_TEMPLATE_NAME,
            "tier_profile": tier,
            "preset_id": preset_id,
            "engine_backend": "recammaster_v2v",
            "model_signature": model_signature,
            "width": width,
            "height": height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": fps,
            "output_fps": output_fps,
            "frame_count": frame_count,
            "trajectory_frames": len(trajectory),
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "source_video_filename": cleaned_source_video,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "start_frame": cleaned_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "simulate_oom": simulate_oom,
        }

        resolved_params: dict[str, Any] = {
            "template_name": RECAMMASTER_TEMPLATE_NAME,
            "tier_profile": tier,
            "engine_backend": "recammaster_v2v",
            "quantization": "BF16",
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "aspect_ratio": aspect_ratio,
            "stride": stride,
            "width": width,
            "height": height,
            "output_width": output_width,
            "output_height": output_height,
            "fps": fps,
            "output_fps": output_fps,
            "duration_sec": duration_sec,
            "frame_count": frame_count,
            "trajectory_frames": len(trajectory),
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "quality_mode": quality_mode,
            "speed_curve": speed_curve,
            "lens_mm": lens_mm,
            "tiled_vae_decode": tiled_vae_decode,
            "tiled_vae_encode": tiled_vae_encode,
            "vae_decode_tile_size": TILED_DECODE_TILE_SIZE if tiled_vae_decode else None,
            "cpu_text_encoder": spec.clip_device == "cpu",
            "block_swap_blocks": spec.block_swap_blocks,
            "teacache_enabled": False,
            "use_distill_lora": False,
            "distill_lora_name": None,
            "preset_id": preset_id,
            "recammaster_model": RECAMMASTER_MODEL_FILENAME,
            "source_video_filename": cleaned_source_video,
            "control_strength": clamped_strength,
            "requested_motion_intensity": requested_strength,
            "visual_style": visual_style,
            "subtle_film_grain": subtle_film_grain,
            "compiled_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "start_frame_name": cleaned_start_frame,
            "upscale_2x": upscale_2x,
            "interpolate_fps": interpolate_fps,
            "rife_multiplier": rife_multiplier,
            "audio_mode": audio_mode,
            "audio_prompt": audio_prompt,
            "audio_negative_prompt": audio_negative_prompt,
            "audio_steps": audio_steps,
            "audio_cfg": audio_cfg,
            "enable_audio": enable_audio,
            "simulate_oom": simulate_oom,
        }

        return CompiledWorkflow(
            template_name=RECAMMASTER_TEMPLATE_NAME,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )

    def compile_mmaudio_v2a(
        self,
        *,
        video_filename: str,
        duration_sec: float,
        prompt: str,
        negative_prompt: str = DEFAULT_AUDIO_NEGATIVE_PROMPT,
        seed: int = 0,
        steps: int = DEFAULT_AUDIO_STEPS,
        cfg: float = DEFAULT_AUDIO_CFG,
        tier: HardwareTierId = "tier_pro_24g",
        input_fps: int = MMAUDIO_SYNC_FPS,
        simulate_oom: bool = False,
    ) -> CompiledWorkflow:
        """Compile an MMAudio video-to-audio foley synthesis ComfyUI graph."""
        if tier not in _TIER_SPECS:
            raise RequestValidationError(f"Unsupported hardware tier profile: '{tier}'.")
        if not isinstance(video_filename, str):
            raise RequestValidationError("Video filename must be a string.")
        cleaned_video = _validate_media_filename(video_filename, field_label="Video filename")

        if isinstance(duration_sec, bool) or not math.isfinite(float(duration_sec)):
            raise RequestValidationError("Audio duration_sec must be a finite number.")
        clamped_duration = round(
            max(MIN_AUDIO_DURATION_SEC, min(MAX_AUDIO_DURATION_SEC, float(duration_sec))),
            4,
        )

        if isinstance(steps, bool):
            raise RequestValidationError("Audio steps must be an integer.")
        clamped_steps = max(MIN_AUDIO_STEPS, min(MAX_AUDIO_STEPS, int(steps)))

        if isinstance(cfg, bool) or not math.isfinite(float(cfg)):
            raise RequestValidationError("Audio cfg must be a finite number.")
        clamped_cfg = round(max(MIN_AUDIO_CFG, min(MAX_AUDIO_CFG, float(cfg))), 4)

        if isinstance(seed, bool):
            raise RequestValidationError("Audio seed must be an integer.")
        resolved_seed = max(0, int(seed))

        if isinstance(input_fps, bool):
            raise RequestValidationError("Audio input_fps must be an integer.")
        resolved_input_fps = max(8, min(60, int(input_fps)))

        resolved_prompt = (
            prompt.strip() if isinstance(prompt, str) and prompt.strip() else DEFAULT_AUDIO_PROMPT
        )
        resolved_neg = (
            negative_prompt.strip()
            if isinstance(negative_prompt, str) and negative_prompt.strip()
            else DEFAULT_AUDIO_NEGATIVE_PROMPT
        )

        graph = self._load_template(MMAUDIO_TEMPLATE_NAME)

        graph["1"]["class_type"] = "VHS_LoadVideo"
        graph["1"]["inputs"] = {
            "video": cleaned_video,
            "force_rate": resolved_input_fps,
            "custom_width": 0,
            "custom_height": 0,
            "frame_load_cap": 0,
            "skip_first_frames": 0,
            "select_every_nth": 1,
        }

        graph["2"]["class_type"] = "MMAudioModelLoader"
        graph["2"]["inputs"] = {
            "mmaudio_model": MMAUDIO_MODEL_FILENAME,
            "base_precision": "fp16",
        }

        graph["3"]["class_type"] = "MMAudioFeatureUtilsLoader"
        graph["3"]["inputs"] = {
            "vae_model": MMAUDIO_VAE_FILENAME,
            "synchformer_model": MMAUDIO_SYNCHFORMER_FILENAME,
            "clip_model": MMAUDIO_CLIP_FILENAME,
            "mode": "44k",
            "precision": "fp16",
        }

        graph["4"]["class_type"] = "MMAudioSampler"
        graph["4"]["inputs"] = {
            "mmaudio_model": ["2", 0],
            "feature_utils": ["3", 0],
            "duration": clamped_duration,
            "steps": clamped_steps,
            "cfg": clamped_cfg,
            "seed": resolved_seed,
            "prompt": resolved_prompt,
            "negative_prompt": resolved_neg,
            "mask_away_clip": False,
            "force_offload": True,
            "images": ["1", 0],
        }

        graph["5"]["class_type"] = "SaveAudio"
        graph["5"]["inputs"] = {
            "audio": ["4", 0],
            "filename_prefix": "rigslate_mmaudio",
        }

        required_model_ids: list[str] = [
            MMAUDIO_MODEL_ID,
            MMAUDIO_VAE_MODEL_ID,
            MMAUDIO_SYNCHFORMER_MODEL_ID,
            MMAUDIO_CLIP_MODEL_ID,
        ]

        # Distinct prefix forces ComfyUI /free eviction between video DiT and MMAudio passes.
        model_signature = MMAUDIO_SIGNATURE_PREFIX + "|".join(
            (
                MMAUDIO_TEMPLATE_NAME,
                MMAUDIO_MODEL_FILENAME,
                MMAUDIO_VAE_FILENAME,
                MMAUDIO_SYNCHFORMER_FILENAME,
                MMAUDIO_CLIP_FILENAME,
                "44k",
                "fp16",
            )
        )

        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "kind": "mmaudio_v2a",
            "compiler_version": "1.0",
            "template_name": MMAUDIO_TEMPLATE_NAME,
            "tier_profile": tier,
            "video_filename": cleaned_video,
            "input_fps": resolved_input_fps,
            "duration_sec": clamped_duration,
            "steps": clamped_steps,
            "cfg": clamped_cfg,
            "seed": resolved_seed,
            "prompt": resolved_prompt,
            "negative_prompt": resolved_neg,
            "simulate_oom": simulate_oom,
        }

        resolved_params: dict[str, Any] = {
            "kind": "mmaudio_v2a",
            "template_name": MMAUDIO_TEMPLATE_NAME,
            "tier_profile": tier,
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "mmaudio_model": MMAUDIO_MODEL_FILENAME,
            "vae_model": MMAUDIO_VAE_FILENAME,
            "synchformer_model": MMAUDIO_SYNCHFORMER_FILENAME,
            "clip_model": MMAUDIO_CLIP_FILENAME,
            "mode": "44k",
            "precision": "fp16",
            "video_filename": cleaned_video,
            "input_fps": resolved_input_fps,
            "duration_sec": clamped_duration,
            "steps": clamped_steps,
            "cfg": clamped_cfg,
            "seed": resolved_seed,
            "prompt": resolved_prompt,
            "negative_prompt": resolved_neg,
            "mask_away_clip": False,
            "force_offload": True,
            "simulate_oom": simulate_oom,
        }

        return CompiledWorkflow(
            template_name=MMAUDIO_TEMPLATE_NAME,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )

    def compile_acestep_music_graph(
        self,
        *,
        prompt: str,
        duration_sec: float = 20.0,
        bpm: int = 84,
        keyscale: str = DEFAULT_MUSIC_KEYSCALE,
        seed: int = 42,
        lyrics: str = DEFAULT_MUSIC_LYRICS,
        steps: int = 8,
        filename_prefix: str = "rigslate_music_score",
    ) -> CompiledWorkflow:
        """Compile an ACE-Step 1.5 Turbo AIO cinema music score ComfyUI graph."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise RequestValidationError("Music prompt must be a non-empty string.")
        cleaned_prompt = prompt.strip()

        if isinstance(duration_sec, bool):
            raise RequestValidationError("Music duration_sec must be a finite number.")
        try:
            raw_duration = float(duration_sec)
        except (TypeError, ValueError) as exc:
            raise RequestValidationError("Music duration_sec must be a finite number.") from exc
        if not math.isfinite(raw_duration):
            raise RequestValidationError("Music duration_sec must be a finite number.")
        clamped_duration = round(
            max(MIN_MUSIC_DURATION_SEC, min(MAX_MUSIC_DURATION_SEC, raw_duration)),
            4,
        )

        if isinstance(bpm, bool):
            raise RequestValidationError("Music bpm must be an integer.")
        try:
            raw_bpm = int(bpm)
        except (TypeError, ValueError) as exc:
            raise RequestValidationError("Music bpm must be an integer.") from exc
        clamped_bpm = max(MIN_MUSIC_BPM, min(MAX_MUSIC_BPM, raw_bpm))

        if isinstance(steps, bool):
            raise RequestValidationError("Music steps must be an integer.")
        try:
            raw_steps = int(steps)
        except (TypeError, ValueError) as exc:
            raise RequestValidationError("Music steps must be an integer.") from exc
        clamped_steps = max(MIN_MUSIC_STEPS, min(MAX_MUSIC_STEPS, raw_steps))

        if isinstance(seed, bool):
            raise RequestValidationError("Music seed must be an integer.")
        try:
            raw_seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise RequestValidationError("Music seed must be an integer.") from exc
        resolved_seed = max(0, raw_seed)

        if not isinstance(keyscale, str):
            raise RequestValidationError("Music keyscale must be a string.")
        resolved_keyscale = keyscale.strip() or DEFAULT_MUSIC_KEYSCALE

        if not isinstance(lyrics, str):
            raise RequestValidationError("Music lyrics must be a string.")
        resolved_lyrics = lyrics.strip() or DEFAULT_MUSIC_LYRICS

        if not isinstance(filename_prefix, str):
            raise RequestValidationError("Filename prefix must be a string.")
        cleaned_prefix = _validate_media_filename(
            filename_prefix,
            field_label="Filename prefix",
        )

        graph = self._load_template(ACESTEP15_TEMPLATE_NAME)
        nodes_by_class: dict[str, dict[str, Any]] = {}
        for node_id, node in graph.items():
            if node_id.startswith("_") or not isinstance(node, dict):
                continue
            class_type = node.get("class_type")
            inputs = node.get("inputs")
            if isinstance(class_type, str) and isinstance(inputs, dict):
                nodes_by_class[class_type] = node

        required_classes = (
            "CheckpointLoaderSimple",
            "TextEncodeAceStepAudio1.5",
            "EmptyAceStep1.5LatentAudio",
            "KSampler",
            "SaveAudio",
        )
        missing_classes = [cls for cls in required_classes if cls not in nodes_by_class]
        if missing_classes:
            raise RigSlateError(
                f"Workflow template '{ACESTEP15_TEMPLATE_NAME}' is missing required nodes: "
                f"{', '.join(missing_classes)}.",
                error_code="INVALID_WORKFLOW_TEMPLATE",
                status_code=500,
                primary_action="Inspect Engine Workflow Templates",
            )

        nodes_by_class["CheckpointLoaderSimple"]["inputs"]["ckpt_name"] = ACESTEP15_FILENAME

        text_encode_inputs = nodes_by_class["TextEncodeAceStepAudio1.5"]["inputs"]
        text_encode_inputs["tags"] = cleaned_prompt
        text_encode_inputs["lyrics"] = resolved_lyrics
        text_encode_inputs["seed"] = resolved_seed
        text_encode_inputs["bpm"] = clamped_bpm
        text_encode_inputs["duration"] = clamped_duration
        text_encode_inputs["keyscale"] = resolved_keyscale

        nodes_by_class["EmptyAceStep1.5LatentAudio"]["inputs"]["seconds"] = clamped_duration

        sampler_inputs = nodes_by_class["KSampler"]["inputs"]
        sampler_inputs["seed"] = resolved_seed
        sampler_inputs["steps"] = clamped_steps

        nodes_by_class["SaveAudio"]["inputs"]["filename_prefix"] = cleaned_prefix

        required_model_ids: list[str] = [ACESTEP15_MODEL_ID]

        # Distinct prefix forces ComfyUI /free eviction between video/foley and ACE-Step music.
        model_signature = ACESTEP15_SIGNATURE_PREFIX + "|".join(
            (
                ACESTEP15_TEMPLATE_NAME,
                ACESTEP15_MODEL_ID,
                ACESTEP15_FILENAME,
            )
        )

        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "kind": "music_acestep15",
            "compiler_version": "1.0",
            "template_name": ACESTEP15_TEMPLATE_NAME,
            "model_id": ACESTEP15_MODEL_ID,
            "model_filename": ACESTEP15_FILENAME,
            "model_signature": model_signature,
            "prompt": cleaned_prompt,
            "lyrics": resolved_lyrics,
            "duration_sec": clamped_duration,
            "bpm": clamped_bpm,
            "keyscale": resolved_keyscale,
            "seed": resolved_seed,
            "steps": clamped_steps,
            "filename_prefix": cleaned_prefix,
        }

        resolved_params: dict[str, Any] = {
            "kind": "music_acestep15",
            "template_name": ACESTEP15_TEMPLATE_NAME,
            "model_id": ACESTEP15_MODEL_ID,
            "model_filename": ACESTEP15_FILENAME,
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "prompt": cleaned_prompt,
            "lyrics": resolved_lyrics,
            "duration_sec": clamped_duration,
            "bpm": clamped_bpm,
            "keyscale": resolved_keyscale,
            "seed": resolved_seed,
            "steps": clamped_steps,
            "filename_prefix": cleaned_prefix,
        }

        return CompiledWorkflow(
            template_name=ACESTEP15_TEMPLATE_NAME,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )

    def compile_seedvr2_upscale(
        self,
        *,
        video_filename: str,
        output_resolution: Literal["1080p", "2k"],
        tier_id: HardwareTierId,
        aspect_ratio: str = "16:9",
        fps: int = 24,
        seed: int = 42,
        upscale_engine: UpscaleEngine = "seedvr2_3b",
        filename_prefix: str = "rigslate_seedvr2",
        simulate_oom: bool = False,
    ) -> CompiledWorkflow:
        """Compile a SeedVR2 temporal-consistent 1080p or 2K video upscaling ComfyUI graph."""
        if tier_id not in _TIER_SPECS:
            raise RequestValidationError(f"Unsupported hardware tier profile: '{tier_id}'.")
        if not isinstance(video_filename, str):
            raise RequestValidationError("Video filename must be a string.")
        cleaned_video = _validate_media_filename(video_filename, field_label="Video filename")

        if not isinstance(filename_prefix, str):
            raise RequestValidationError("Filename prefix must be a string.")
        cleaned_prefix = _validate_media_filename(
            filename_prefix,
            field_label="Filename prefix",
        )

        if output_resolution not in ("1080p", "2k"):
            raise RequestValidationError(
                f"Unsupported SeedVR2 output_resolution: {output_resolution!r}. "
                "Expected '1080p' or '2k'."
            )

        if output_resolution == "2k" and tier_id in _SEEDVR2_LOW_VRAM_TIERS:
            raise RequestValidationError(
                "2K (2560x1440) SeedVR2 upscaling requires a 16 GB+ GPU tier "
                "(tier_std_16g or tier_pro_24g). Select 1080p with seedvr2_3b on "
                "8 to 12 GB GPUs."
            )

        if upscale_engine not in ("seedvr2_3b", "seedvr2_7b"):
            raise RequestValidationError(
                f"Unsupported SeedVR2 upscale_engine: {upscale_engine!r}. "
                "Expected 'seedvr2_3b' or 'seedvr2_7b'."
            )

        if isinstance(fps, bool):
            raise RequestValidationError("SeedVR2 fps must be an integer.")
        resolved_fps = max(8, min(60, int(fps)))

        if isinstance(seed, bool):
            raise RequestValidationError("SeedVR2 seed must be an integer.")
        resolved_seed = max(0, int(seed))

        if upscale_engine == "seedvr2_7b" and tier_id in _SEEDVR2_HIGH_VRAM_TIERS:
            chosen_unet_filename = SEEDVR2_7B_FILENAME
            chosen_unet_model_id = SEEDVR2_7B_MODEL_ID
            effective_engine: Literal["seedvr2_3b", "seedvr2_7b"] = "seedvr2_7b"
        else:
            # Automatically fall back to SeedVR2 3B on 8 to 12 GB tiers for safe 1080p VRAM use.
            chosen_unet_filename = SEEDVR2_3B_FILENAME
            chosen_unet_model_id = SEEDVR2_3B_MODEL_ID
            effective_engine = "seedvr2_3b"

        width, height = resolve_seedvr2_dimensions(output_resolution, aspect_ratio)

        graph = self._load_template(SEEDVR2_TEMPLATE_NAME)
        required_nodes = ("1", "2", "4", "5", "9", "13")
        missing_nodes = [
            node_id
            for node_id in required_nodes
            if not isinstance(graph.get(node_id), dict)
            or not isinstance(graph[node_id].get("inputs"), dict)
        ]
        if missing_nodes:
            raise RigSlateError(
                f"Workflow template '{SEEDVR2_TEMPLATE_NAME}' is missing required SeedVR2 nodes: "
                f"{', '.join(missing_nodes)}.",
                error_code="INVALID_WORKFLOW_TEMPLATE",
                status_code=500,
                primary_action="Inspect Engine Workflow Templates",
            )

        graph["1"]["inputs"]["video"] = cleaned_video
        graph["2"]["inputs"]["width"] = width
        graph["2"]["inputs"]["height"] = height
        graph["4"]["inputs"]["vae_name"] = SEEDVR2_VAE_FILENAME
        graph["5"]["inputs"]["unet_name"] = chosen_unet_filename
        graph["9"]["inputs"]["seed"] = resolved_seed
        graph["13"]["inputs"]["frame_rate"] = resolved_fps
        graph["13"]["inputs"]["filename_prefix"] = cleaned_prefix

        required_model_ids: list[str] = [SEEDVR2_VAE_MODEL_ID, chosen_unet_model_id]

        # Distinct prefix forces ComfyUI /free eviction between video/audio models and SeedVR2.
        model_signature = SEEDVR2_SIGNATURE_PREFIX + "|".join(
            (
                SEEDVR2_TEMPLATE_NAME,
                chosen_unet_filename,
                SEEDVR2_VAE_FILENAME,
                output_resolution,
            )
        )

        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "kind": "seedvr2_upscale",
            "compiler_version": "1.0",
            "template_name": SEEDVR2_TEMPLATE_NAME,
            "tier_profile": tier_id,
            "video_filename": cleaned_video,
            "output_resolution": output_resolution,
            "upscale_engine": effective_engine,
            "requested_upscale_engine": upscale_engine,
            "seedvr2_model_id": chosen_unet_model_id,
            "seedvr2_unet_filename": chosen_unet_filename,
            "seedvr2_vae_filename": SEEDVR2_VAE_FILENAME,
            "aspect_ratio": aspect_ratio,
            "width": width,
            "height": height,
            "fps": resolved_fps,
            "seed": resolved_seed,
            "filename_prefix": cleaned_prefix,
            "color_correction_method": "lab",
            "simulate_oom": simulate_oom,
        }

        resolved_params: dict[str, Any] = {
            "kind": "seedvr2_upscale",
            "template_name": SEEDVR2_TEMPLATE_NAME,
            "tier_profile": tier_id,
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "video_filename": cleaned_video,
            "output_resolution": output_resolution,
            "upscale_engine": effective_engine,
            "requested_upscale_engine": upscale_engine,
            "seedvr2_fallback_applied": effective_engine != upscale_engine,
            "seedvr2_model_id": chosen_unet_model_id,
            "seedvr2_unet_filename": chosen_unet_filename,
            "seedvr2_vae_filename": SEEDVR2_VAE_FILENAME,
            "aspect_ratio": aspect_ratio,
            "width": width,
            "height": height,
            "fps": resolved_fps,
            "seed": resolved_seed,
            "filename_prefix": cleaned_prefix,
            "color_correction_method": "lab",
            "simulate_oom": simulate_oom,
        }

        return CompiledWorkflow(
            template_name=SEEDVR2_TEMPLATE_NAME,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )

    def compile_seedvr2_upscale_workflow(
        self,
        video_filename: str,
        output_resolution: Literal["1080p", "2k"],
        tier_id: HardwareTierId,
        aspect_ratio: str = "16:9",
        fps: int = 24,
        seed: int = 42,
        upscale_engine: UpscaleEngine = "seedvr2_3b",
        filename_prefix: str = "rigslate_seedvr2",
        simulate_oom: bool = False,
    ) -> CompiledWorkflow:
        """Alias delegating to compile_seedvr2_upscale with positional or keyword args."""
        return self.compile_seedvr2_upscale(
            video_filename=video_filename,
            output_resolution=output_resolution,
            tier_id=tier_id,
            aspect_ratio=aspect_ratio,
            fps=fps,
            seed=seed,
            upscale_engine=upscale_engine,
            filename_prefix=filename_prefix,
            simulate_oom=simulate_oom,
        )

    def compile_rife_interpolation(
        self,
        *,
        video_filename: str,
        source_fps: float = 16.0,
        target_fps: Literal[24, 48, 60] = 24,
        filename_prefix: str = "rigslate_rife",
        width: int | None = None,
        height: int | None = None,
        simulate_oom: bool = False,
    ) -> CompiledWorkflow:
        """Compile a Practical-RIFE v4.26 native ComfyUI Core frame interpolation graph."""
        if not isinstance(video_filename, str):
            raise RequestValidationError("Video filename must be a string.")
        cleaned_video = _validate_media_filename(video_filename, field_label="Video filename")

        if not isinstance(filename_prefix, str):
            raise RequestValidationError("Filename prefix must be a string.")
        cleaned_prefix = _validate_media_filename(
            filename_prefix,
            field_label="Filename prefix",
        )

        if (
            isinstance(source_fps, bool)
            or not isinstance(source_fps, (int, float))
            or not math.isfinite(float(source_fps))
            or float(source_fps) <= 0.0
        ):
            raise RequestValidationError(
                f"RIFE source_fps must be a positive finite number (got {source_fps!r})."
            )
        resolved_source_fps = float(source_fps)

        if (
            isinstance(target_fps, bool)
            or not isinstance(target_fps, int)
            or target_fps not in VALID_INTERPOLATE_FPS
        ):
            raise RequestValidationError(
                f"Unsupported RIFE target_fps: {target_fps!r}. Expected 24, 48, or 60."
            )

        resolved_width: int | None = None
        if width is not None:
            if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
                raise RequestValidationError("RIFE width must be a positive integer when provided.")
            resolved_width = width

        resolved_height: int | None = None
        if height is not None:
            if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
                raise RequestValidationError(
                    "RIFE height must be a positive integer when provided."
                )
            resolved_height = height

        multiplier = max(2, min(4, math.ceil(target_fps / resolved_source_fps)))
        raw_output_fps = round(resolved_source_fps * multiplier, 3)
        output_fps: int | float = (
            int(raw_output_fps) if raw_output_fps.is_integer() else raw_output_fps
        )

        graph = self._load_template(RIFE_TEMPLATE_NAME)
        required_nodes = ("1", "2", "3", "4")
        missing_nodes = [
            node_id
            for node_id in required_nodes
            if not isinstance(graph.get(node_id), dict)
            or not isinstance(graph[node_id].get("inputs"), dict)
        ]
        if missing_nodes:
            raise RigSlateError(
                f"Workflow template '{RIFE_TEMPLATE_NAME}' is missing required RIFE nodes: "
                f"{', '.join(missing_nodes)}.",
                error_code="INVALID_WORKFLOW_TEMPLATE",
                status_code=500,
                primary_action="Inspect Engine Workflow Templates",
            )

        graph["1"]["inputs"]["video"] = cleaned_video
        graph["2"]["inputs"]["model_name"] = RIFE_MODEL_FILENAME
        graph["3"]["inputs"]["multiplier"] = multiplier
        graph["4"]["inputs"]["frame_rate"] = output_fps
        graph["4"]["inputs"]["filename_prefix"] = cleaned_prefix

        required_model_ids: list[str] = [RIFE_MODEL_ID]
        model_signature = f"{RIFE_MODEL_ID}|{RIFE_MODEL_FILENAME}|m{multiplier}"
        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "kind": "rife_interpolation",
            "job_kind": "rife_interpolation",
            "compiler_version": "1.0",
            "template_name": RIFE_TEMPLATE_NAME,
            "video_filename": cleaned_video,
            "source_fps": resolved_source_fps,
            "target_fps": target_fps,
            "multiplier": multiplier,
            "output_fps": output_fps,
            "width": resolved_width,
            "height": resolved_height,
            "filename_prefix": cleaned_prefix,
            "rife_model_id": RIFE_MODEL_ID,
            "rife_model_filename": RIFE_MODEL_FILENAME,
            "simulate_oom": simulate_oom,
        }

        resolved_params: dict[str, Any] = {
            "kind": "rife_interpolation",
            "job_kind": "rife_interpolation",
            "template_name": RIFE_TEMPLATE_NAME,
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "video_filename": cleaned_video,
            "source_fps": resolved_source_fps,
            "target_fps": target_fps,
            "multiplier": multiplier,
            "output_fps": output_fps,
            "width": resolved_width,
            "height": resolved_height,
            "filename_prefix": cleaned_prefix,
            "rife_model_id": RIFE_MODEL_ID,
            "rife_model_filename": RIFE_MODEL_FILENAME,
            "simulate_oom": simulate_oom,
        }

        return CompiledWorkflow(
            template_name=RIFE_TEMPLATE_NAME,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )

    def compile_rife_interpolation_workflow(
        self,
        video_filename: str,
        source_fps: float = 16.0,
        target_fps: Literal[24, 48, 60] = 24,
        filename_prefix: str = "rigslate_rife",
        width: int | None = None,
        height: int | None = None,
        simulate_oom: bool = False,
    ) -> CompiledWorkflow:
        """Alias delegating to compile_rife_interpolation with positional or keyword args."""
        return self.compile_rife_interpolation(
            video_filename=video_filename,
            source_fps=source_fps,
            target_fps=target_fps,
            filename_prefix=filename_prefix,
            width=width,
            height=height,
            simulate_oom=simulate_oom,
        )

    def compile_start_frame(
        self,
        *,
        prompt: str,
        negative_prompt: str = "",
        aspect_ratio: str = "16:9",
        tier: HardwareTierId = "tier_mid_12g",
        seed: int = 0,
        character_ref_filenames: list[str] | None = None,
        identity_weight: float = 0.75,
        model_preference: StartFrameModelPreference = "auto",
        visual_style: VisualStyle = "custom_raw",
        subtle_film_grain: bool = False,
    ) -> CompiledWorkflow:
        """Compile a text-to-image start-frame workflow with optional character references."""
        spec = _TIER_SPECS.get(tier)
        if spec is None:
            raise RequestValidationError(f"Unsupported hardware tier profile: '{tier}'.")

        if model_preference not in _VALID_STARTFRAME_PREFERENCES:
            raise RequestValidationError(
                f"Unsupported start-frame model preference: '{model_preference}'."
            )

        cleaned_prompt = prompt.strip() if isinstance(prompt, str) else ""
        if not cleaned_prompt:
            raise RequestValidationError("Start-frame prompt must not be empty.")
        cleaned_negative = negative_prompt.strip() if isinstance(negative_prompt, str) else ""

        resolved_film_grain = bool(subtle_film_grain)
        compiled_prompt, compiled_negative = apply_visual_style(
            cleaned_prompt,
            cleaned_negative,
            visual_style,
            resolved_film_grain,
            use_default_negative_if_empty=False,
        )

        if isinstance(identity_weight, bool) or not math.isfinite(float(identity_weight)):
            raise RequestValidationError("Identity weight must be a finite number.")
        clamped_identity_weight = round(
            max(MIN_IDENTITY_WEIGHT, min(MAX_IDENTITY_WEIGHT, float(identity_weight))),
            4,
        )

        cleaned_refs = _validate_character_ref_filenames(character_ref_filenames)
        resolved_seed = max(0, int(seed))

        use_realvisxl = model_preference == "realvisxl_v5" or (
            model_preference == "auto" and visual_style == "live_action_realism"
        )
        use_sdxl_turbo = (not use_realvisxl) and (
            model_preference == "sdxl_turbo"
            or (model_preference == "auto" and tier == "tier_low_8g")
        )
        use_sdxl_arch = use_realvisxl or use_sdxl_turbo

        if use_realvisxl:
            template_name = REALVISXL_STARTFRAME_TEMPLATE
            model_id = STARTFRAME_REALVISXL_MODEL_ID
            model_filename = STARTFRAME_REALVISXL_FILENAME
            steps = REALVISXL_STEPS
            cfg = REALVISXL_CFG
        elif use_sdxl_turbo:
            template_name = SDXL_STARTFRAME_TEMPLATE
            model_id = STARTFRAME_SDXL_MODEL_ID
            model_filename = STARTFRAME_SDXL_FILENAME
            steps = STARTFRAME_STEPS
            cfg = STARTFRAME_CFG
        else:
            template_name = FLUX_STARTFRAME_TEMPLATE
            model_id = STARTFRAME_FLUX_MODEL_ID
            model_filename = STARTFRAME_FLUX_FILENAME
            steps = STARTFRAME_STEPS
            cfg = STARTFRAME_CFG

        width, height = _resolve_start_frame_dimensions(
            aspect_ratio=aspect_ratio,
            tier=tier,
            use_sdxl=use_sdxl_turbo,
            use_realvisxl=use_realvisxl,
        )
        tiled_vae_decode = spec.tiled_vae_decode
        clip_device = spec.clip_device
        insightface_provider = "CPU" if clip_device == "cpu" else "CUDA"

        graph = self._load_template(template_name)
        required_model_ids: list[str] = [model_id]

        if use_sdxl_arch:
            graph["1"]["inputs"]["ckpt_name"] = model_filename
            graph["2"]["inputs"]["text"] = compiled_prompt
            graph["3"]["inputs"]["text"] = compiled_negative
            graph["4"]["inputs"]["width"] = width
            graph["4"]["inputs"]["height"] = height

            sampler_model_input: list[Any] = ["1", 0]
            if cleaned_refs:
                ref_image_input = _inject_character_reference_loads(graph, cleaned_refs)
                graph["11"] = {
                    "class_type": "IPAdapterUnifiedLoaderFaceID",
                    "inputs": {
                        "model": ["1", 0],
                        "preset": "FACEID PLUS V2",
                        "lora_strength": 0.6,
                        "provider": insightface_provider,
                    },
                    "_meta": {"title": "Load IP-Adapter FaceID"},
                }
                graph["12"] = {
                    "class_type": "CLIPVisionLoader",
                    "inputs": {
                        "clip_name": STARTFRAME_CLIP_VISION_FILENAME,
                    },
                    "_meta": {"title": "Load CLIP Vision H"},
                }
                graph["13"] = {
                    "class_type": "IPAdapterInsightFaceLoader",
                    "inputs": {
                        "provider": insightface_provider,
                    },
                    "_meta": {"title": "Load InsightFace Analyzer"},
                }
                graph["30"] = {
                    "class_type": "IPAdapterApplyFaceID",
                    "inputs": {
                        "ipadapter": ["11", 1],
                        "clip_vision": ["12", 0],
                        "insightface": ["13", 0],
                        "image": ref_image_input,
                        "model": ["11", 0],
                        "weight": clamped_identity_weight,
                        "noise": 0.0,
                        "weight_type": "linear",
                        "start_at": 0.0,
                        "end_at": 1.0,
                        "faceid_v2": True,
                        "weight_v2": 1.0,
                        "unfold_batch": False,
                    },
                    "_meta": {"title": "Apply IP-Adapter FaceID Character Identity"},
                }
                sampler_model_input = ["30", 0]

            sampler_updates: dict[str, Any] = {
                "model": sampler_model_input,
                "seed": resolved_seed,
                "steps": steps,
                "cfg": cfg,
            }
            if use_realvisxl:
                sampler_updates["sampler_name"] = "dpmpp_2m"
                sampler_updates["scheduler"] = "karras"
                sampler_updates["denoise"] = 1.0
            graph["5"]["inputs"].update(sampler_updates)

            if tiled_vae_decode:
                graph["6"] = {
                    "class_type": "VAEDecodeTiled",
                    "inputs": {
                        "samples": ["5", 0],
                        "vae": ["1", 2],
                        "tile_size": TILED_DECODE_TILE_SIZE,
                        "overlap": TILED_DECODE_OVERLAP,
                        "temporal_size": TILED_DECODE_TEMPORAL_SIZE,
                        "temporal_overlap": TILED_DECODE_TEMPORAL_OVERLAP,
                    },
                    "_meta": {"title": "VAE Decode (Tiled)"},
                }
            else:
                graph["6"] = {
                    "class_type": "VAEDecode",
                    "inputs": {
                        "samples": ["5", 0],
                        "vae": ["1", 2],
                    },
                    "_meta": {"title": "VAE Decode"},
                }
        else:
            graph["1"]["class_type"] = "CheckpointLoaderSimple"
            graph["1"]["inputs"] = {"ckpt_name": model_filename}
            graph.pop("4", None)
            graph["5"]["inputs"]["clip"] = ["1", 1]
            graph["5"]["inputs"]["text"] = compiled_prompt
            graph["6"]["inputs"]["clip"] = ["1", 1]
            graph["6"]["inputs"]["text"] = compiled_negative
            graph["7"]["inputs"]["width"] = width
            graph["7"]["inputs"]["height"] = height

            sampler_model_input = ["1", 0]
            if cleaned_refs:
                ref_image_input = _inject_character_reference_loads(graph, cleaned_refs)
                graph["11"] = {
                    "class_type": "PulidFluxModelLoader",
                    "inputs": {
                        "pulid_file": PULID_FLUX_FILENAME,
                    },
                    "_meta": {"title": "Load PuLID FLUX Identity Model"},
                }
                graph["12"] = {
                    "class_type": "PulidFluxEvaClipLoader",
                    "inputs": {},
                    "_meta": {"title": "Load PuLID EVA-CLIP Vision Encoder"},
                }
                graph["13"] = {
                    "class_type": "PulidFluxInsightFaceLoader",
                    "inputs": {
                        "provider": insightface_provider,
                    },
                    "_meta": {"title": "Load InsightFace Analyzer"},
                }
                graph["30"] = {
                    "class_type": "ApplyPulidFlux",
                    "inputs": {
                        "model": ["1", 0],
                        "pulid_flux": ["11", 0],
                        "eva_clip": ["12", 0],
                        "face_analysis": ["13", 0],
                        "image": ref_image_input,
                        "weight": clamped_identity_weight,
                        "start_at": 0.0,
                        "end_at": 1.0,
                    },
                    "_meta": {"title": "Apply PuLID FLUX Character Identity"},
                }
                sampler_model_input = ["30", 0]
                required_model_ids.append(PULID_FLUX_MODEL_ID)

            graph["8"]["inputs"].update(
                {
                    "model": sampler_model_input,
                    "seed": resolved_seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                }
            )

            if tiled_vae_decode:
                graph["9"] = {
                    "class_type": "VAEDecodeTiled",
                    "inputs": {
                        "samples": ["8", 0],
                        "vae": ["1", 2],
                        "tile_size": TILED_DECODE_TILE_SIZE,
                        "overlap": TILED_DECODE_OVERLAP,
                        "temporal_size": TILED_DECODE_TEMPORAL_SIZE,
                        "temporal_overlap": TILED_DECODE_TEMPORAL_OVERLAP,
                    },
                    "_meta": {"title": "VAE Decode (Tiled)"},
                }
            else:
                graph["9"] = {
                    "class_type": "VAEDecode",
                    "inputs": {
                        "samples": ["8", 0],
                        "vae": ["1", 2],
                    },
                    "_meta": {"title": "VAE Decode"},
                }

        identity_tag = (
            PULID_FLUX_FILENAME
            if (not use_sdxl_arch and cleaned_refs)
            else ("ipadapter_faceid" if (use_sdxl_arch and cleaned_refs) else "no_identity")
        )
        # Prefix ensures start-frame signatures never collide with Wan I2V signatures,
        # triggering automatic ComfyUI /free VRAM eviction when switching pipelines.
        model_signature = STARTFRAME_SIGNATURE_PREFIX + "|".join(
            (
                template_name,
                model_id,
                model_filename,
                clip_device,
                identity_tag,
            )
        )

        workflow_hash = _compute_workflow_hash(graph)

        graph["_meta"] = {
            "compiler_version": "1.0",
            "job_kind": "start_frame",
            "template_name": template_name,
            "model_id": model_id,
            "model_signature": model_signature,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "visual_style": visual_style,
            "subtle_film_grain": resolved_film_grain,
            "prompt": compiled_prompt,
            "negative_prompt": compiled_negative,
            "compiled_prompt": compiled_prompt,
            "compiled_negative_prompt": compiled_negative,
            "aspect_ratio": aspect_ratio,
            "character_ref_filenames": list(cleaned_refs),
            "identity_weight": clamped_identity_weight,
            "tier_profile": tier,
            "tiled_vae_decode": tiled_vae_decode,
        }

        resolved_params: dict[str, Any] = {
            "job_kind": "start_frame",
            "model_id": model_id,
            "model_filename": model_filename,
            "model_preference": model_preference,
            "template_name": template_name,
            "tier_profile": tier,
            "model_signature": model_signature,
            "required_model_ids": list(required_model_ids),
            "aspect_ratio": aspect_ratio,
            "stride": 16,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "seed": resolved_seed,
            "visual_style": visual_style,
            "subtle_film_grain": resolved_film_grain,
            "prompt": compiled_prompt,
            "negative_prompt": compiled_negative,
            "compiled_prompt": compiled_prompt,
            "compiled_negative_prompt": compiled_negative,
            "character_ref_count": len(cleaned_refs),
            "character_ref_filenames": list(cleaned_refs),
            "identity_weight": clamped_identity_weight,
            "tiled_vae_decode": tiled_vae_decode,
            "vae_decode_tile_size": TILED_DECODE_TILE_SIZE if tiled_vae_decode else None,
            "cpu_text_encoder": clip_device == "cpu",
        }

        return CompiledWorkflow(
            template_name=template_name,
            graph=graph,
            workflow_hash=workflow_hash,
            resolved_params=resolved_params,
            required_model_ids=required_model_ids,
            model_signature=model_signature,
        )


def compile_seedvr2_upscale_workflow(
    video_filename: str,
    output_resolution: Literal["1080p", "2k"],
    tier_id: HardwareTierId,
    aspect_ratio: str = "16:9",
    fps: int = 24,
    seed: int = 42,
    upscale_engine: UpscaleEngine = "seedvr2_3b",
    filename_prefix: str = "rigslate_seedvr2",
    workflows_dir: Path | None = None,
    simulate_oom: bool = False,
) -> CompiledWorkflow:
    """Compile a SeedVR2 video upscaling workflow using the specified or default templates dir."""
    resolved_dir = (
        Path(workflows_dir)
        if workflows_dir is not None
        else resolve_repo_root() / "engine" / "workflows"
    )
    compiler = WorkflowCompiler(resolved_dir)
    return compiler.compile_seedvr2_upscale(
        video_filename=video_filename,
        output_resolution=output_resolution,
        tier_id=tier_id,
        aspect_ratio=aspect_ratio,
        fps=fps,
        seed=seed,
        upscale_engine=upscale_engine,
        filename_prefix=filename_prefix,
        simulate_oom=simulate_oom,
    )


def compile_rife_interpolation_workflow(
    video_filename: str,
    source_fps: float = 16.0,
    target_fps: Literal[24, 48, 60] = 24,
    filename_prefix: str = "rigslate_rife",
    workflows_dir: Path | None = None,
    width: int | None = None,
    height: int | None = None,
    simulate_oom: bool = False,
) -> CompiledWorkflow:
    """Compile a Practical-RIFE v4.26 frame interpolation workflow."""
    resolved_dir = (
        Path(workflows_dir)
        if workflows_dir is not None
        else resolve_repo_root() / "engine" / "workflows"
    )
    compiler = WorkflowCompiler(resolved_dir)
    return compiler.compile_rife_interpolation(
        video_filename=video_filename,
        source_fps=source_fps,
        target_fps=target_fps,
        filename_prefix=filename_prefix,
        width=width,
        height=height,
        simulate_oom=simulate_oom,
    )
