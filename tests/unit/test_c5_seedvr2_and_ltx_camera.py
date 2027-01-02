"""Unit and end-to-end integration tests for SeedVR2 upscaling and LTX-2.3 camera LoRA."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
from rigslate_server.compiler.workflow_compiler import (
    LTX_CAMERA_LORA_FILENAME,
    LTX_CAMERA_LORA_MAX_STRENGTH,
    LTX_CAMERA_LORA_MIN_STRENGTH,
    LTX_CAMERA_LORA_MODEL_ID,
    SEEDVR2_3B_FILENAME,
    SEEDVR2_3B_MODEL_ID,
    SEEDVR2_7B_FILENAME,
    SEEDVR2_7B_MODEL_ID,
    SEEDVR2_SIGNATURE_PREFIX,
    SEEDVR2_TEMPLATE_NAME,
    SEEDVR2_VAE_FILENAME,
    SEEDVR2_VAE_MODEL_ID,
    WorkflowCompiler,
    compile_seedvr2_upscale_workflow,
    resolve_seedvr2_dimensions,
)
from rigslate_server.config import AppConfig
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.errors import RequestValidationError
from rigslate_server.main import create_app
from rigslate_server.media.ffmpeg import detect_audio_volume, verify_video_non_black
from rigslate_server.models.registry import ModelRegistry
from rigslate_server.schemas import HardwareTierId, UpscaleEngine
from rigslate_server.security import validate_download_url, validate_weight_filename

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})

_ALL_TIERS: tuple[HardwareTierId, ...] = (
    "tier_low_8g",
    "tier_mid_12g",
    "tier_std_16g",
    "tier_pro_24g",
)
_LOW_VRAM_TIERS: tuple[HardwareTierId, ...] = ("tier_low_8g", "tier_mid_12g")
_HIGH_VRAM_TIERS: tuple[HardwareTierId, ...] = ("tier_std_16g", "tier_pro_24g")

_EXPECTED_C5_MODELS: dict[str, dict[str, Any]] = {
    "seedvr2_3b_fp8": {
        "kind": "upscaler",
        "repo_id": "Comfy-Org/SeedVR2",
        "filename": "seedvr2_3b_fp8_e4m3fn.safetensors",
        "target_subdir": "diffusion_models",
        "download_url": (
            "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/"
            "seedvr2_3b_fp8_e4m3fn.safetensors"
        ),
        "size_bytes": 3392794232,
        "sha256": "a0226eaa2c3e6f47ae5ce83225120f16479da890ced1a3bc32b1a14619787914",
        "license": "Apache-2.0",
        "min_vram_gb": 8,
    },
    "seedvr2_7b_sharp_fp8": {
        "kind": "upscaler",
        "repo_id": "Comfy-Org/SeedVR2",
        "filename": "seedvr2_7b_sharp_fp8_e4m3fn.safetensors",
        "target_subdir": "diffusion_models",
        "download_url": (
            "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/"
            "seedvr2_7b_sharp_fp8_e4m3fn.safetensors"
        ),
        "size_bytes": 8240979248,
        "sha256": "7602c5f70868d28e7730035e4e9d745b05d661c8f0a7eb758e63f9c8603596ef",
        "license": "Apache-2.0",
        "min_vram_gb": 16,
    },
    "seedvr2_ema_vae_fp16": {
        "kind": "vae",
        "repo_id": "Comfy-Org/SeedVR2",
        "filename": "seedvr2_ema_vae_fp16.safetensors",
        "target_subdir": "vae",
        "download_url": (
            "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/seedvr2_ema_vae_fp16.safetensors"
        ),
        "size_bytes": 501324814,
        "sha256": "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
        "license": "Apache-2.0",
        "min_vram_gb": 8,
    },
    "ltx23_camera_controls_lora": {
        "kind": "camera_lora",
        "repo_id": "Muapi/camera-controls-ltx-2.3",
        "filename": "camera-controls-ltx-2.3.safetensors",
        "target_subdir": "loras",
        "download_url": (
            "https://huggingface.co/Muapi/camera-controls-ltx-2.3/resolve/main/"
            "camera-controls-ltx-2.3.safetensors"
        ),
        "size_bytes": 337361064,
        "sha256": "39b91feb9b46dcbe75f6e71af4b6716a996299ad53ec27b2bf37c962fbdf2f83",
        "license": "OpenRAIL++",
        "min_vram_gb": 12,
    },
}

_SEEDVR2_NATIVE_CORE_NODES = frozenset(
    {
        "VAEEncodeTiled",
        "SeedVR2Preprocess",
        "SeedVR2TemporalChunk",
        "SeedVR2Conditioning",
        "SeedVR2TemporalMerge",
        "SeedVR2PostProcessing",
    }
)

_EXPECTED_SEEDVR2_GRAPH_NODE_CLASSES: dict[str, str] = {
    "1": "VHS_LoadVideo",
    "2": "ImageScale",
    "3": "SeedVR2Preprocess",
    "4": "VAELoader",
    "5": "UNETLoader",
    "6": "VAEEncodeTiled",
    "7": "SeedVR2TemporalChunk",
    "8": "SeedVR2Conditioning",
    "9": "KSampler",
    "10": "SeedVR2TemporalMerge",
    "11": "VAEDecodeTiled",
    "12": "SeedVR2PostProcessing",
    "13": "VHS_VideoCombine",
}

_DIRECTIONAL_LTX_PRESET_TRIGGERS: tuple[tuple[str, str], ...] = (
    ("dolly_push_in", "the camera zooms in"),
    ("dolly_pull_out", "the camera zooms out"),
    ("pan_left", "the camera pans to the left"),
    ("pan_right", "the camera pans to the right"),
    ("crane_up_reveal", "the camera tilts up"),
    ("crane_down_land", "the camera tilts down"),
)


def _load_presets_by_id(repo_root: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads((repo_root / "registry" / "presets.json").read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    return {str(entry["id"]): entry for entry in raw}


def _make_shot(
    *,
    preset_id: str = "dolly_push_in",
    prompt: str = "Rainy neon alley at midnight with wet asphalt reflections",
    negative_prompt: str = "blurry, flickering, distortion",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "shot_c5_unit",
        "preset_id": preset_id,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "params": dict(params or {}),
    }


def _expected_graph_hash(graph: dict[str, Any]) -> str:
    clean_nodes = {k: v for k, v in graph.items() if not k.startswith("_")}
    canonical = json.dumps(clean_nodes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def _poll_take_until_terminal(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    *,
    timeout_sec: float = 60.0,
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


class _RecordingSeedVR2MockAdapter(MockEngineAdapter):
    """MockEngineAdapter recording chronological submit/free_memory calls and graphs."""

    def __init__(self, *, work_dir: Path, step_delay_sec: float = 0.005) -> None:
        super().__init__(work_dir=work_dir, step_delay_sec=step_delay_sec, total_steps=3)
        self.events: list[tuple[str, Any]] = []
        self.recorded_graphs: list[tuple[str, dict[str, Any]]] = []

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        meta = graph.get("_meta", {})
        kind = meta.get("kind") if isinstance(meta, dict) else None
        if kind == "mmaudio_v2a":
            label = "mmaudio"
        elif kind == "seedvr2_upscale":
            label = "seedvr2"
        else:
            label = "video"
        self.events.append(("submit", label))
        self.recorded_graphs.append((label, graph))
        return await super().submit(graph, client_id)

    async def free_memory(self, unload_models: bool = True) -> None:
        self.events.append(("free_memory", unload_models))
        await super().free_memory(unload_models=unload_models)


class _RecordingWebSocket:
    """In-memory WebSocket double for inspecting EventHub progress broadcasts."""

    def __init__(self) -> None:
        self.accepted = False
        self.messages: list[dict[str, Any]] = []

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.messages.append(dict(payload))


def test_c5_registry_models_verified_metadata_and_ungated_urls(repo_root: Path) -> None:
    manifest = json.loads((repo_root / "registry" / "models.json").read_text(encoding="utf-8"))
    models = manifest["models"]
    assert isinstance(models, list)
    assert len(models) == 73

    raw_by_id = {str(item["model_id"]): item for item in models}
    registry = ModelRegistry(repo_root / "registry" / "models.json")
    assert len(registry.list_entries()) == 73

    for model_id, expected in _EXPECTED_C5_MODELS.items():
        assert model_id in raw_by_id, f"Missing expected model {model_id} in registry/models.json"
        raw_entry = raw_by_id[model_id]
        reg_entry = registry.get_entry(model_id)

        assert raw_entry["requires_auth"] is False
        assert reg_entry.requires_auth is False
        assert raw_entry["sha256"] == expected["sha256"]
        assert reg_entry.sha256 == expected["sha256"]
        assert _SHA256_HEX_RE.fullmatch(reg_entry.sha256) is not None
        assert raw_entry["size_bytes"] == expected["size_bytes"]
        assert reg_entry.size_bytes == expected["size_bytes"]
        assert raw_entry["kind"] == expected["kind"]
        assert raw_entry["repo_id"] == expected["repo_id"]
        assert raw_entry["filename"] == expected["filename"]
        assert validate_weight_filename(reg_entry.filename) == expected["filename"]
        assert raw_entry["target_subdir"] == expected["target_subdir"]
        assert raw_entry["license"] == expected["license"]
        assert raw_entry["min_vram_gb"] == expected["min_vram_gb"]

        assert raw_entry["download_url"] == expected["download_url"]
        assert reg_entry.download_url.startswith("https://huggingface.co/")
        assert validate_download_url(reg_entry.download_url) == expected["download_url"]
        assert len(reg_entry.mirror_urls) >= 1
        assert reg_entry.mirror_urls[0].startswith("https://hf-mirror.com/")


def test_seedvr2_workflow_template_13_nodes_and_manifest_alignment(repo_root: Path) -> None:
    template_path = repo_root / "engine" / "workflows" / SEEDVR2_TEMPLATE_NAME
    assert template_path.is_file()
    assert WorkflowCompiler.validate_template(template_path) == []

    template = json.loads(template_path.read_text(encoding="utf-8"))
    exec_nodes = {
        node_id: node
        for node_id, node in template.items()
        if not node_id.startswith("_") and isinstance(node, dict)
    }
    assert len(exec_nodes) == 13
    assert {nid: node["class_type"] for nid, node in exec_nodes.items()} == (
        _EXPECTED_SEEDVR2_GRAPH_NODE_CLASSES
    )

    assert exec_nodes["2"]["inputs"]["upscale_method"] == "lanczos"
    assert exec_nodes["2"]["inputs"]["width"] == 1920
    assert exec_nodes["2"]["inputs"]["height"] == 1080
    assert exec_nodes["4"]["inputs"]["vae_name"] == SEEDVR2_VAE_FILENAME
    assert exec_nodes["5"]["inputs"]["unet_name"] == SEEDVR2_3B_FILENAME
    assert exec_nodes["9"]["inputs"]["steps"] == 1
    assert exec_nodes["9"]["inputs"]["cfg"] == 1.0
    assert exec_nodes["9"]["inputs"]["sampler_name"] == "euler"
    assert exec_nodes["9"]["inputs"]["scheduler"] == "simple"
    assert exec_nodes["9"]["inputs"]["denoise"] == 1.0
    assert exec_nodes["12"]["inputs"]["color_correction_method"] == "lab"

    nodes_manifest = json.loads(
        (repo_root / "engine" / "nodes_manifest.json").read_text(encoding="utf-8")
    )
    core_nodes = set(nodes_manifest["comfyui"]["core_nodes"])
    assert _SEEDVR2_NATIVE_CORE_NODES.issubset(core_nodes)

    declared_nodes = set(core_nodes)
    for pack in nodes_manifest["custom_nodes"]:
        declared_nodes.update(pack["provides_nodes"])

    for node_id, class_type in _EXPECTED_SEEDVR2_GRAPH_NODE_CLASSES.items():
        assert class_type in declared_nodes, (
            f"SeedVR2 template node {node_id} ({class_type}) not declared in nodes_manifest.json"
        )

    workflows = nodes_manifest["workflows"]
    assert len(workflows) == 12
    assert SEEDVR2_TEMPLATE_NAME in workflows
    spec = workflows[SEEDVR2_TEMPLATE_NAME]
    assert spec["engine_backend"] == "upscale_seedvr2"
    assert spec["required_custom_nodes"] == ["ComfyUI-VideoHelperSuite"]
    assert len(spec["required_nodes"]) == 13
    assert set(spec["required_nodes"]) == set(_EXPECTED_SEEDVR2_GRAPH_NODE_CLASSES.values())


@pytest.mark.parametrize(
    ("output_resolution", "aspect_ratio", "expected_dims"),
    [
        ("1080p", "16:9", (1920, 1080)),
        ("1080p", "9:16", (1080, 1920)),
        ("1080p", "1:1", (1080, 1080)),
        ("1080p", "2.39:1", (1920, 804)),
        ("2k", "16:9", (2560, 1440)),
        ("2k", "9:16", (1440, 2560)),
        ("2k", "1:1", (1440, 1440)),
        ("2k", "2.39:1", (2560, 1072)),
    ],
)
def test_resolve_seedvr2_dimensions_all_eight_combinations(
    output_resolution: Literal["1080p", "2k"],
    aspect_ratio: str,
    expected_dims: tuple[int, int],
) -> None:
    assert resolve_seedvr2_dimensions(output_resolution, aspect_ratio) == expected_dims


def test_resolve_seedvr2_dimensions_rejects_unsupported_resolution() -> None:
    with pytest.raises(RequestValidationError):
        resolve_seedvr2_dimensions("720p", "16:9")  # type: ignore[arg-type]
    with pytest.raises(RequestValidationError):
        resolve_seedvr2_dimensions("4k", "16:9")  # type: ignore[arg-type]


@pytest.mark.parametrize("tier", _ALL_TIERS)
def test_compile_seedvr2_1080p_across_all_four_tiers(
    repo_root: Path,
    tier: HardwareTierId,
) -> None:
    compiled = compile_seedvr2_upscale_workflow(
        video_filename="base_take.mp4",
        output_resolution="1080p",
        tier_id=tier,
        aspect_ratio="16:9",
        fps=24,
        seed=5150,
        upscale_engine="seedvr2_3b",
        workflows_dir=repo_root / "engine" / "workflows",
    )

    graph = compiled.graph
    assert compiled.template_name == SEEDVR2_TEMPLATE_NAME
    assert _SHA256_HEX_RE.fullmatch(compiled.workflow_hash) is not None
    assert compiled.workflow_hash == _expected_graph_hash(graph)
    assert compiled.model_signature.startswith(SEEDVR2_SIGNATURE_PREFIX)
    assert compiled.required_model_ids == [SEEDVR2_VAE_MODEL_ID, SEEDVR2_3B_MODEL_ID]

    assert graph["1"]["inputs"]["video"] == "base_take.mp4"
    assert graph["2"]["inputs"]["width"] == 1920
    assert graph["2"]["inputs"]["height"] == 1080
    assert graph["4"]["inputs"]["vae_name"] == SEEDVR2_VAE_FILENAME
    assert graph["5"]["inputs"]["unet_name"] == SEEDVR2_3B_FILENAME
    assert graph["9"]["inputs"]["seed"] == 5150
    assert graph["9"]["inputs"]["steps"] == 1
    assert graph["9"]["inputs"]["cfg"] == 1.0
    assert graph["12"]["inputs"]["color_correction_method"] == "lab"
    assert graph["13"]["inputs"]["frame_rate"] == 24

    assert compiled.resolved_params["width"] == 1920
    assert compiled.resolved_params["height"] == 1080
    assert compiled.resolved_params["output_resolution"] == "1080p"
    assert compiled.resolved_params["upscale_engine"] == "seedvr2_3b"
    assert compiled.resolved_params["seedvr2_model_id"] == SEEDVR2_3B_MODEL_ID
    assert compiled.resolved_params["seedvr2_fallback_applied"] is False


@pytest.mark.parametrize("tier", _LOW_VRAM_TIERS)
def test_compile_seedvr2_7b_auto_falls_back_to_3b_on_low_vram_tiers(
    repo_root: Path,
    tier: HardwareTierId,
) -> None:
    compiled = compile_seedvr2_upscale_workflow(
        video_filename="low_vram_clip.mp4",
        output_resolution="1080p",
        tier_id=tier,
        aspect_ratio="16:9",
        fps=16,
        seed=901,
        upscale_engine="seedvr2_7b",
        workflows_dir=repo_root / "engine" / "workflows",
    )

    assert compiled.graph["2"]["inputs"]["width"] == 1920
    assert compiled.graph["2"]["inputs"]["height"] == 1080
    assert compiled.graph["4"]["inputs"]["vae_name"] == SEEDVR2_VAE_FILENAME
    assert compiled.graph["5"]["inputs"]["unet_name"] == SEEDVR2_3B_FILENAME
    assert compiled.required_model_ids == [SEEDVR2_VAE_MODEL_ID, SEEDVR2_3B_MODEL_ID]
    assert compiled.resolved_params["upscale_engine"] == "seedvr2_3b"
    assert compiled.resolved_params["requested_upscale_engine"] == "seedvr2_7b"
    assert compiled.resolved_params["seedvr2_model_id"] == SEEDVR2_3B_MODEL_ID
    assert compiled.resolved_params["seedvr2_fallback_applied"] is True


@pytest.mark.parametrize("tier", _LOW_VRAM_TIERS)
@pytest.mark.parametrize("upscale_engine", ("seedvr2_3b", "seedvr2_7b"))
def test_compile_seedvr2_2k_rejected_on_low_vram_tiers(
    repo_root: Path,
    tier: HardwareTierId,
    upscale_engine: UpscaleEngine,
) -> None:
    with pytest.raises(RequestValidationError) as exc_info:
        compile_seedvr2_upscale_workflow(
            video_filename="clip.mp4",
            output_resolution="2k",
            tier_id=tier,
            upscale_engine=upscale_engine,
            workflows_dir=repo_root / "engine" / "workflows",
        )
    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert "16 GB" in exc_info.value.message

    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]
    with pytest.raises(RequestValidationError) as i2v_exc:
        compiler.compile_i2v(
            shot=_make_shot(
                params={
                    "engine_backend": "wan22_i2v",
                    "output_resolution": "2k",
                    "upscale_engine": upscale_engine,
                }
            ),
            preset=preset,
            tier=tier,
            seed=101,
            start_frame_name="start.png",
        )
    assert i2v_exc.value.error_code == "VALIDATION_ERROR"


@pytest.mark.parametrize("tier", _HIGH_VRAM_TIERS)
def test_compile_seedvr2_2k_with_7b_sharp_on_high_vram_tiers(
    repo_root: Path,
    tier: HardwareTierId,
) -> None:
    compiled = compile_seedvr2_upscale_workflow(
        video_filename="hero_stage1.mp4",
        output_resolution="2k",
        tier_id=tier,
        aspect_ratio="16:9",
        fps=24,
        seed=777,
        upscale_engine="seedvr2_7b",
        workflows_dir=repo_root / "engine" / "workflows",
    )

    graph = compiled.graph
    assert compiled.template_name == SEEDVR2_TEMPLATE_NAME
    assert compiled.workflow_hash == _expected_graph_hash(graph)
    assert compiled.required_model_ids == [SEEDVR2_VAE_MODEL_ID, SEEDVR2_7B_MODEL_ID]

    assert graph["2"]["inputs"]["width"] == 2560
    assert graph["2"]["inputs"]["height"] == 1440
    assert graph["4"]["inputs"]["vae_name"] == SEEDVR2_VAE_FILENAME
    assert graph["5"]["inputs"]["unet_name"] == SEEDVR2_7B_FILENAME
    assert graph["9"]["inputs"]["steps"] == 1
    assert graph["9"]["inputs"]["cfg"] == 1.0
    assert graph["9"]["inputs"]["seed"] == 777
    assert graph["9"]["inputs"]["sampler_name"] == "euler"
    assert graph["9"]["inputs"]["scheduler"] == "simple"
    assert graph["9"]["inputs"]["denoise"] == 1.0
    assert graph["12"]["inputs"]["color_correction_method"] == "lab"

    assert compiled.resolved_params["width"] == 2560
    assert compiled.resolved_params["height"] == 1440
    assert compiled.resolved_params["output_resolution"] == "2k"
    assert compiled.resolved_params["upscale_engine"] == "seedvr2_7b"
    assert compiled.resolved_params["seedvr2_model_id"] == SEEDVR2_7B_MODEL_ID
    assert compiled.resolved_params["seedvr2_unet_filename"] == SEEDVR2_7B_FILENAME
    assert compiled.resolved_params["seedvr2_vae_filename"] == SEEDVR2_VAE_FILENAME
    assert compiled.resolved_params["color_correction_method"] == "lab"
    assert compiled.resolved_params["seedvr2_fallback_applied"] is False


@pytest.mark.parametrize(
    "bad_filename",
    [
        "",
        "   ",
        "../escape.mp4",
        "..\\escape.mp4",
        "nested/clip.mp4",
        "nested\\clip.mp4",
        "C:clip.mp4",
        "clip\x00.mp4",
    ],
)
def test_compile_seedvr2_rejects_path_traversal_video_filename(
    repo_root: Path,
    bad_filename: str,
) -> None:
    workflows_dir = repo_root / "engine" / "workflows"
    with pytest.raises(RequestValidationError):
        compile_seedvr2_upscale_workflow(
            video_filename=bad_filename,
            output_resolution="1080p",
            tier_id="tier_std_16g",
            workflows_dir=workflows_dir,
        )

    with pytest.raises(RequestValidationError):
        compile_seedvr2_upscale_workflow(
            video_filename="valid_clip.mp4",
            output_resolution="1080p",
            tier_id="tier_std_16g",
            filename_prefix=bad_filename,
            workflows_dir=workflows_dir,
        )


@pytest.mark.parametrize(("preset_id", "expected_trigger"), _DIRECTIONAL_LTX_PRESET_TRIGGERS)
def test_ltx_camera_lora_directional_presets_injection_wiring_and_deduplication(
    repo_root: Path,
    preset_id: str,
    expected_trigger: str,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)[preset_id]

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            preset_id=preset_id,
            prompt="Misty harbor cranes at blue hour with sodium lamps",
            params={
                "engine_backend": "ltx_i2v",
                "audio_mode": "ltx_native",
                "audio_prompt": "harbor wind and distant gulls",
                "motion_intensity": 0.9,
                "duration_sec": 3,
                "fps": 16,
            },
        ),
        preset=preset,
        tier="tier_pro_24g",
        seed=6001,
        start_frame_name="harbor.png",
    )

    graph = compiled.graph
    assert graph["35"]["class_type"] == "LoraLoaderModelOnly"
    assert graph["35"]["inputs"]["model"] == ["1", 0]
    assert graph["35"]["inputs"]["lora_name"] == LTX_CAMERA_LORA_FILENAME
    strength = float(graph["35"]["inputs"]["strength_model"])
    assert LTX_CAMERA_LORA_MIN_STRENGTH <= strength <= LTX_CAMERA_LORA_MAX_STRENGTH
    assert strength == 0.9

    assert graph["24"]["class_type"] == "CFGGuider"
    assert graph["24"]["inputs"]["model"] == ["35", 0]
    assert graph["32"]["class_type"] == "CFGGuider"
    assert graph["32"]["inputs"]["model"] == ["35", 0]

    positive_text = str(graph["5"]["inputs"]["text"])
    assert positive_text.startswith(f"{expected_trigger}, ")
    assert positive_text.lower().count(expected_trigger.lower()) == 1

    assert compiled.resolved_params["ltx_camera_lora_applied"] is True
    assert compiled.resolved_params["ltx_camera_trigger"] == expected_trigger
    assert compiled.resolved_params["ltx_camera_lora_filename"] == LTX_CAMERA_LORA_FILENAME
    assert compiled.resolved_params["ltx_camera_lora_strength"] == 0.9
    assert LTX_CAMERA_LORA_MODEL_ID in compiled.required_model_ids

    # Pre-existing trigger in user prompt must not be duplicated.
    dedup_compiled = compiler.compile_i2v(
        shot=_make_shot(
            preset_id=preset_id,
            prompt=f"{expected_trigger.capitalize()} across misty harbor cranes at dusk",
            params={
                "engine_backend": "ltx_i2v",
                "audio_mode": "off",
                "duration_sec": 3,
                "fps": 16,
            },
        ),
        preset=preset,
        tier="tier_pro_24g",
        seed=6002,
        start_frame_name="harbor.png",
    )
    dedup_text = str(dedup_compiled.graph["5"]["inputs"]["text"])
    assert dedup_text.lower().count(expected_trigger.lower()) == 1
    assert not dedup_text.lower().startswith(f"{expected_trigger}, {expected_trigger}")
    assert dedup_compiled.resolved_params["ltx_camera_lora_applied"] is True


@pytest.mark.parametrize("unmapped_preset_id", ("locked_tripod", "handheld_doc"))
def test_ltx_camera_lora_unmapped_presets_bypass_node_35(
    repo_root: Path,
    unmapped_preset_id: str,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)[unmapped_preset_id]

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            preset_id=unmapped_preset_id,
            prompt="Quiet street corner cafe in morning fog",
            params={
                "engine_backend": "ltx_i2v",
                "audio_mode": "off",
                "duration_sec": 3,
                "fps": 16,
            },
        ),
        preset=preset,
        tier="tier_std_16g",
        seed=6101,
        start_frame_name="cafe.png",
    )

    assert "35" not in compiled.graph
    assert compiled.graph["24"]["inputs"]["model"] == ["1", 0]
    assert compiled.graph["32"]["inputs"]["model"] == ["1", 0]
    assert compiled.resolved_params["ltx_camera_lora_applied"] is False
    assert compiled.resolved_params["ltx_camera_trigger"] is None
    assert compiled.resolved_params["ltx_camera_lora_filename"] is None
    assert compiled.resolved_params["ltx_camera_lora_strength"] is None
    assert LTX_CAMERA_LORA_MODEL_ID not in compiled.required_model_ids


def test_ltx_camera_lora_explicit_disable_removes_node_35_and_trigger(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["crane_up_reveal"]

    enabled = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="crane_up_reveal",
            prompt="Sunlit sandstone courtyard with olive trees",
            params={"engine_backend": "ltx_i2v", "duration_sec": 3, "fps": 16},
        ),
        preset=preset,
        tier="tier_pro_24g",
        seed=6201,
        start_frame_name="courtyard.png",
        use_ltx_camera_lora=True,
    )
    disabled_kwarg = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="crane_up_reveal",
            prompt="Sunlit sandstone courtyard with olive trees",
            params={"engine_backend": "ltx_i2v", "duration_sec": 3, "fps": 16},
        ),
        preset=preset,
        tier="tier_pro_24g",
        seed=6201,
        start_frame_name="courtyard.png",
        use_ltx_camera_lora=False,
    )
    disabled_param = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="crane_up_reveal",
            prompt="Sunlit sandstone courtyard with olive trees",
            params={
                "engine_backend": "ltx_i2v",
                "duration_sec": 3,
                "fps": 16,
                "use_ltx_camera_lora": False,
            },
        ),
        preset=preset,
        tier="tier_pro_24g",
        seed=6201,
        start_frame_name="courtyard.png",
    )

    assert enabled.resolved_params["ltx_camera_lora_applied"] is True
    for disabled in (disabled_kwarg, disabled_param):
        assert "35" not in disabled.graph
        assert disabled.graph["24"]["inputs"]["model"] == ["1", 0]
        assert disabled.graph["32"]["inputs"]["model"] == ["1", 0]
        assert disabled.resolved_params["ltx_camera_lora_applied"] is False
        assert disabled.resolved_params["ltx_camera_trigger"] is None
        assert disabled.resolved_params["ltx_camera_lora_filename"] is None
        assert "the camera tilts up" not in str(disabled.graph["5"]["inputs"]["text"]).lower()
        assert LTX_CAMERA_LORA_MODEL_ID not in disabled.required_model_ids
        assert disabled.model_signature != enabled.model_signature
        assert disabled.workflow_hash != enabled.workflow_hash


@pytest.mark.asyncio
async def test_worker_e2e_wan22_mmaudio_seedvr2_1080p_preserves_audio_and_evicts_vram(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    spy_adapter = _RecordingSeedVR2MockAdapter(
        work_dir=isolated_config.home_dir / "spy_seedvr2_1080p_engine",
        step_delay_sec=0.005,
    )
    app = create_app(config=isolated_config, adapter=spy_adapter)
    ws_recorder = _RecordingWebSocket()

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        await app.state.rigslate.hub.connect(ws_recorder)
        try:
            proj_resp = await client.post("/api/v1/projects", json={"name": "SeedVR2 1080p E2E"})
            assert proj_resp.status_code == 201
            project = proj_resp.json()
            project_id = project["id"]
            project_root = Path(project["root_dir"])

            upload_resp = await client.post(
                f"/api/v1/projects/{project_id}/assets",
                files={
                    "file": (
                        "rainy_street.png",
                        make_png_bytes(width=320, height=180, color=(40, 86, 146)),
                        "image/png",
                    )
                },
                data={"kind": "start_frame"},
            )
            assert upload_resp.status_code == 201
            start_asset_id = upload_resp.json()["id"]

            shot_resp = await client.post(
                f"/api/v1/projects/{project_id}/shots",
                json={
                    "title": "Wan 2.2 + MMAudio + SeedVR2 1080p",
                    "start_frame_asset_id": start_asset_id,
                    "prompt": "Rainy neon street with puddles reflecting storefront signage",
                    "preset_id": "dolly_push_in",
                    "params": {
                        "engine_backend": "wan22_i2v",
                        "audio_mode": "mmaudio",
                        "audio_prompt": "steady rain falling on wet city asphalt",
                        "output_resolution": "1080p",
                        "upscale_engine": "seedvr2_3b",
                        "duration_sec": 3,
                        "fps": 16,
                    },
                },
            )
            assert shot_resp.status_code == 201
            shot_id = shot_resp.json()["id"]

            render_resp = await client.post(
                f"/api/v1/shots/{shot_id}/render",
                json={"seed": 8101, "tier_override": "tier_mid_12g"},
            )
            assert render_resp.status_code == 202
            take_id = render_resp.json()["id"]

            completed = await _poll_take_until_terminal(client, shot_id, take_id)
            assert completed["status"] == "completed"
            assert completed["error_code"] is None
            assert completed["has_audio"] is True
            assert completed["audio_mean_volume_db"] is not None
            assert float(completed["audio_mean_volume_db"]) > -60.0

            resolved = completed["resolved_params"]
            assert resolved["seedvr2_applied"] is True
            assert resolved["output_resolution"] == "1080p"
            assert resolved["upscale_engine"] == "seedvr2_3b"
            assert resolved["seedvr2_model_id"] == SEEDVR2_3B_MODEL_ID
            assert resolved["upscaled_width"] == 1920
            assert resolved["upscaled_height"] == 1080
            assert _SHA256_HEX_RE.fullmatch(str(resolved["seedvr2_workflow_hash"])) is not None

            # Verify VRAM eviction occurs before MMAudio, before SeedVR2, and after SeedVR2.
            submit_labels = [arg for kind, arg in spy_adapter.events if kind == "submit"]
            assert submit_labels == ["video", "mmaudio", "seedvr2"]
            seedvr2_event_idx = spy_adapter.events.index(("submit", "seedvr2"))
            assert seedvr2_event_idx > 0
            assert spy_adapter.events[seedvr2_event_idx - 1] == ("free_memory", True)
            assert ("free_memory", True) in spy_adapter.events[seedvr2_event_idx + 1 :]

            progress_stages = [
                msg["payload"].get("stage")
                for msg in ws_recorder.messages
                if msg["type"] == "job.progress" and msg["payload"].get("take_id") == take_id
            ]
            assert "upscaling_seedvr2" in progress_stages

            mp4_path = project_root / "takes" / f"{take_id}.mp4"
            sidecar_path = project_root / "takes" / f"{take_id}.json"
            assert await asyncio.to_thread(mp4_path.is_file)
            assert await asyncio.to_thread(sidecar_path.is_file)

            probe = await asyncio.to_thread(ffprobe_inspect, mp4_path)
            video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
            audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
            assert len(video_streams) == 1
            assert video_streams[0]["codec_name"] == "h264"
            assert video_streams[0]["pix_fmt"] == "yuv420p"
            assert int(video_streams[0]["width"]) == 1920
            assert int(video_streams[0]["height"]) == 1080
            assert len(audio_streams) == 1
            assert audio_streams[0]["codec_name"] == "aac"

            audio_vol = await detect_audio_volume(mp4_path)
            assert audio_vol["has_audio"] is True
            assert audio_vol["audible"] is True
            assert audio_vol["mean_volume_db"] is not None
            assert float(audio_vol["mean_volume_db"]) > -60.0

            luma = await verify_video_non_black(mp4_path)
            assert luma["non_black"] is True

            sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
            assert sidecar["seedvr2_applied"] is True
            assert sidecar["output_resolution"] == "1080p"
            assert sidecar["has_audio"] is True
            assert sidecar["output"]["width"] == 1920
            assert sidecar["output"]["height"] == 1080
        finally:
            await app.state.rigslate.hub.disconnect(ws_recorder)


@pytest.mark.asyncio
async def test_worker_e2e_ltx_native_crane_up_seedvr2_2k_7b_preserves_audio(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    spy_adapter = _RecordingSeedVR2MockAdapter(
        work_dir=isolated_config.home_dir / "spy_seedvr2_2k_ltx_engine",
        step_delay_sec=0.005,
    )
    app = create_app(config=isolated_config, adapter=spy_adapter)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "LTX + SeedVR2 2K E2E"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        upload_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "cliffside.png",
                    make_png_bytes(width=320, height=180, color=(34, 72, 114)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert upload_resp.status_code == 201
        start_asset_id = upload_resp.json()["id"]

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "LTX-2.3 Crane Up + SeedVR2 7B 2K",
                "start_frame_asset_id": start_asset_id,
                "prompt": "Dramatic basalt sea cliffs rising into golden twilight mist",
                "preset_id": "crane_up_reveal",
                "params": {
                    "engine_backend": "ltx_i2v",
                    "audio_mode": "ltx_native",
                    "audio_prompt": "ocean surf echoing against towering basalt cliffs",
                    "output_resolution": "2k",
                    "upscale_engine": "seedvr2_7b",
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 8202, "tier_override": "tier_pro_24g"},
        )
        assert render_resp.status_code == 202
        take_id = render_resp.json()["id"]

        completed = await _poll_take_until_terminal(client, shot_id, take_id)
        assert completed["status"] == "completed"
        assert completed["error_code"] is None
        assert completed["has_audio"] is True
        assert completed["audio_mean_volume_db"] is not None
        assert float(completed["audio_mean_volume_db"]) > -60.0

        resolved = completed["resolved_params"]
        assert resolved["ltx_camera_lora_applied"] is True
        assert resolved["ltx_camera_trigger"] == "the camera tilts up"
        assert resolved["ltx_camera_lora_filename"] == LTX_CAMERA_LORA_FILENAME
        assert "the camera tilts up" in str(resolved["compiled_prompt"]).lower()
        assert resolved["seedvr2_applied"] is True
        assert resolved["output_resolution"] == "2k"
        assert resolved["upscale_engine"] == "seedvr2_7b"
        assert resolved["seedvr2_model_id"] == SEEDVR2_7B_MODEL_ID
        assert resolved["upscaled_width"] == 2560
        assert resolved["upscaled_height"] == 1440

        assert spy_adapter.events == [
            ("submit", "video"),
            ("free_memory", True),
            ("submit", "seedvr2"),
            ("free_memory", True),
        ]

        video_graph = spy_adapter.recorded_graphs[0][1]
        assert video_graph["35"]["class_type"] == "LoraLoaderModelOnly"
        assert video_graph["35"]["inputs"]["lora_name"] == LTX_CAMERA_LORA_FILENAME
        assert video_graph["24"]["inputs"]["model"] == ["35", 0]
        assert video_graph["32"]["inputs"]["model"] == ["35", 0]
        assert "the camera tilts up" in str(video_graph["5"]["inputs"]["text"]).lower()

        seedvr2_graph = spy_adapter.recorded_graphs[1][1]
        assert seedvr2_graph["2"]["inputs"]["width"] == 2560
        assert seedvr2_graph["2"]["inputs"]["height"] == 1440
        assert seedvr2_graph["5"]["inputs"]["unet_name"] == SEEDVR2_7B_FILENAME
        assert seedvr2_graph["4"]["inputs"]["vae_name"] == SEEDVR2_VAE_FILENAME
        assert seedvr2_graph["12"]["inputs"]["color_correction_method"] == "lab"

        mp4_path = project_root / "takes" / f"{take_id}.mp4"
        assert await asyncio.to_thread(mp4_path.is_file)

        probe = await asyncio.to_thread(ffprobe_inspect, mp4_path)
        video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
        audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
        assert len(video_streams) == 1
        assert video_streams[0]["codec_name"] == "h264"
        assert video_streams[0]["pix_fmt"] == "yuv420p"
        assert int(video_streams[0]["width"]) == 2560
        assert int(video_streams[0]["height"]) == 1440
        assert len(audio_streams) == 1
        assert audio_streams[0]["codec_name"] == "aac"

        audio_vol = await detect_audio_volume(mp4_path)
        assert audio_vol["has_audio"] is True
        assert audio_vol["audible"] is True
        assert audio_vol["mean_volume_db"] is not None
        assert float(audio_vol["mean_volume_db"]) > -60.0

        luma = await verify_video_non_black(mp4_path)
        assert luma["non_black"] is True


@pytest.mark.asyncio
async def test_render_api_rejects_2k_output_resolution_on_tier_mid_12g(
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
        proj_resp = await client.post("/api/v1/projects", json={"name": "SeedVR2 2K VRAM Guard"})
        assert proj_resp.status_code == 201
        project_id = proj_resp.json()["id"]

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Blocked 2K Shot on 12 GB",
                "prompt": "Rainy city overpass at midnight",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "output_resolution": "2k",
                    "upscale_engine": "seedvr2_3b",
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        for low_tier in ("tier_mid_12g", "tier_low_8g"):
            render_resp = await client.post(
                f"/api/v1/shots/{shot_id}/render",
                json={"seed": 8303, "tier_override": low_tier},
            )
            assert render_resp.status_code == 400
            body = render_resp.json()
            assert body["error_code"] == "VALIDATION_ERROR"
            assert "16 GB" in body["message"]

        takes_resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert takes_resp.status_code == 200
        assert takes_resp.json() == []
