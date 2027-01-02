"""Unit tests validating registry/presets.json, registry/models.json, and engine manifests."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rigslate_server.api.presets import load_presets_registry
from rigslate_server.schemas import CameraPresetOut
from rigslate_server.security import validate_download_url, validate_weight_filename

SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")
GIT_COMMIT_HEX_RE = re.compile(r"[0-9a-f]{40}")
EXPECTED_PRESET_CATEGORIES = {
    "push_pull": 4,
    "dolly_track": 4,
    "orbit_arc": 4,
    "crane_aerial": 4,
    "handheld_rig": 4,
    "stylized_lens": 4,
}
EXPECTED_CUSTOM_NODE_NAMES = frozenset(
    {
        "ComfyUI-GGUF",
        "ComfyUI-KJNodes",
        "ComfyUI-WanVideoWrapper",
        "ComfyUI-VideoHelperSuite",
        "ComfyUI-MMAudio",
    }
)
EXPECTED_MMAUDIO_COMMIT = "8eaeb72edc3aaf2059b57f2d96a1f6f689f19ae2"
EXPECTED_MMAUDIO_MODEL_IDS = frozenset(
    {
        "mmaudio_large_44k_v2_fp16",
        "mmaudio_vae_44k_fp16",
        "mmaudio_synchformer_fp16",
        "mmaudio_clip_vit_h_fp16",
    }
)
EXPECTED_LTX23_MODEL_IDS = frozenset(
    {
        "ltx23_distilled_fp8",
        "ltx23_distilled_gguf_q4_k_m",
        "ltx23_distilled_video_vae",
        "ltx23_distilled_audio_vae",
        "ltx23_distilled_embeddings_connectors",
        "ltx23_spatial_upscaler_x2",
        "gemma_3_12b_it_fp8_scaled",
    }
)
EXPECTED_LTX23_CORE_NODES = frozenset(
    {
        "CheckpointLoaderSimple",
        "LTXAVTextEncoderLoader",
        "LTXVAudioVAELoader",
        "LoadImage",
        "LTXVPreprocess",
        "CLIPTextEncode",
        "LTXVConditioning",
        "EmptyLTXVLatentVideo",
        "LTXVImgToVideoInplace",
        "LTXVEmptyLatentAudio",
        "LTXVConcatAVLatent",
        "RandomNoise",
        "KSamplerSelect",
        "ManualSigmas",
        "CFGGuider",
        "SamplerCustomAdvanced",
        "LTXVSeparateAVLatent",
        "LatentUpscaleModelLoader",
        "LTXVLatentUpsampler",
        "VAEDecode",
        "LTXVAudioVAEDecode",
        "VHS_VideoCombine",
    }
)
EXPECTED_SEEDVR2_CORE_NODES = frozenset(
    {
        "VAEEncodeTiled",
        "SeedVR2Preprocess",
        "SeedVR2TemporalChunk",
        "SeedVR2Conditioning",
        "SeedVR2TemporalMerge",
        "SeedVR2PostProcessing",
    }
)
EXPECTED_C5_NEW_MODEL_SPECS: dict[str, tuple[str, str, int]] = {
    "seedvr2_3b_fp8": ("upscaler", "diffusion_models", 3392794232),
    "seedvr2_7b_sharp_fp8": ("upscaler", "diffusion_models", 8240979248),
    "seedvr2_ema_vae_fp16": ("vae", "vae", 501324814),
    "ltx23_camera_controls_lora": ("camera_lora", "loras", 337361064),
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_presets_manifest_has_24_unique_valid_presets_across_6_categories(repo_root: Path) -> None:
    presets_path = repo_root / "registry" / "presets.json"
    raw_presets = _load_json(presets_path)
    assert isinstance(raw_presets, list)
    assert len(raw_presets) == 24

    validated = [CameraPresetOut.model_validate(item) for item in raw_presets]
    preset_ids = [preset.id for preset in validated]
    assert len(set(preset_ids)) == 24

    category_counts = Counter(preset.category for preset in validated)
    assert dict(category_counts) == EXPECTED_PRESET_CATEGORIES

    for preset in validated:
        assert preset.lora.model_id is not None and preset.lora.model_id.strip()
        assert preset.lora.filename is not None
        assert validate_weight_filename(preset.lora.filename) == preset.lora.filename
        assert preset.lora.min_strength <= preset.lora.default_strength <= preset.lora.max_strength

    loaded_map = load_presets_registry(repo_root / "registry")
    assert len(loaded_map) == 24
    assert set(loaded_map.keys()) == set(preset_ids)


def test_models_manifest_integrity_and_preset_lora_cross_references(repo_root: Path) -> None:
    models_manifest = _load_json(repo_root / "registry" / "models.json")
    presets_manifest = _load_json(repo_root / "registry" / "presets.json")

    assert isinstance(models_manifest, dict)
    assert models_manifest.get("schema_version") == "1.0"

    models = models_manifest.get("models")
    assert isinstance(models, list)
    assert len(models) == 73
    assert "ltx25" not in json.dumps(models_manifest).lower()

    models_by_id: dict[str, dict[str, Any]] = {}
    for entry in models:
        model_id = entry["model_id"]
        assert model_id not in models_by_id, f"Duplicate model_id: {model_id}"
        models_by_id[model_id] = entry

        assert entry["requires_auth"] is False, f"Model {model_id} must not require auth"

        filename = entry["filename"]
        assert Path(filename).suffix.lower() in {".safetensors", ".gguf", ".onnx"}
        assert validate_weight_filename(filename) == filename

        download_url = entry["download_url"]
        assert validate_download_url(download_url) == download_url

        sha256 = entry["sha256"]
        assert isinstance(sha256, str)
        assert SHA256_HEX_RE.fullmatch(sha256) is not None, f"Invalid sha256 on {model_id}"

        assert isinstance(entry["size_bytes"], int) and entry["size_bytes"] > 0
        assert isinstance(entry["license"], str) and entry["license"].strip()

    assert EXPECTED_MMAUDIO_MODEL_IDS.issubset(models_by_id.keys())
    assert EXPECTED_LTX23_MODEL_IDS.issubset(models_by_id.keys())
    assert {
        "wan_lightx2v_lightning_low_noise_lora",
        "ltx23_spatial_upscaler_x2",
        "realvisxl_v5_fp16",
    }.issubset(models_by_id.keys())
    assert models_by_id["wan_lightx2v_lightning_low_noise_lora"]["kind"] == "distill_lora"
    assert models_by_id["wan_lightx2v_lightning_low_noise_lora"]["target_subdir"] == "loras"
    assert models_by_id["ltx23_spatial_upscaler_x2"]["kind"] == "upscaler"
    assert models_by_id["ltx23_spatial_upscaler_x2"]["target_subdir"] == "latent_upscale_models"
    assert models_by_id["realvisxl_v5_fp16"]["kind"] == "image_gen"
    assert models_by_id["realvisxl_v5_fp16"]["target_subdir"] == "checkpoints"
    assert models_by_id["rife_v4"]["kind"] == "interpolator"
    assert models_by_id["rife_v4"]["filename"] == "rife_v4.26.safetensors"
    assert models_by_id["rife_v4"]["target_subdir"] == "frame_interpolation"
    for c5_id, (c5_kind, c5_subdir, c5_size) in EXPECTED_C5_NEW_MODEL_SPECS.items():
        assert c5_id in models_by_id
        c5_entry = models_by_id[c5_id]
        assert c5_entry["requires_auth"] is False
        assert SHA256_HEX_RE.fullmatch(str(c5_entry["sha256"])) is not None
        assert c5_entry["kind"] == c5_kind
        assert c5_entry["target_subdir"] == c5_subdir
        assert c5_entry["size_bytes"] == c5_size
    for mmaudio_id in EXPECTED_MMAUDIO_MODEL_IDS:
        assert models_by_id[mmaudio_id]["kind"] == "audio_gen"
        assert models_by_id[mmaudio_id]["target_subdir"] == "mmaudio"

    starter_packs = models_manifest.get("starter_packs")
    assert isinstance(starter_packs, dict)
    assert set(starter_packs.keys()) == {
        "tier_low_8g",
        "tier_mid_12g",
        "tier_std_16g",
        "tier_pro_24g",
    }
    for tier_id, pack in starter_packs.items():
        pack_model_ids = pack["model_ids"]
        assert isinstance(pack_model_ids, list) and len(pack_model_ids) > 0
        for pack_model_id in pack_model_ids:
            assert pack_model_id in models_by_id, (
                f"Starter pack {tier_id} references unknown model_id {pack_model_id}"
            )

    for preset in presets_manifest:
        lora = preset["lora"]
        lora_model_id = lora["model_id"]
        assert lora_model_id in models_by_id, (
            f"Preset {preset['id']} references missing model_id {lora_model_id}"
        )
        assert lora["filename"] == models_by_id[lora_model_id]["filename"]


def test_nodes_manifest_pins_comfyui_and_five_custom_nodes(repo_root: Path) -> None:
    manifest_path = repo_root / "engine" / "nodes_manifest.json"
    manifest_raw = manifest_path.read_text(encoding="utf-8")
    assert "LTXVAudioSynth" not in manifest_raw

    manifest = json.loads(manifest_raw)
    assert isinstance(manifest, dict)
    assert manifest.get("schema_version") == "1.0"

    comfyui = manifest["comfyui"]
    assert comfyui["repo_url"].startswith("https://github.com/")
    assert GIT_COMMIT_HEX_RE.fullmatch(comfyui["commit"]) is not None
    assert comfyui["default_bind_host"] == "127.0.0.1"
    assert comfyui["default_port"] == 8188
    assert isinstance(comfyui["core_nodes"], list) and len(comfyui["core_nodes"]) > 0

    custom_nodes = manifest["custom_nodes"]
    assert isinstance(custom_nodes, list)
    assert len(custom_nodes) == 5
    custom_nodes_by_name = {node["name"]: node for node in custom_nodes}
    custom_node_names = set(custom_nodes_by_name.keys())
    assert custom_node_names == EXPECTED_CUSTOM_NODE_NAMES

    mmaudio_pack = custom_nodes_by_name["ComfyUI-MMAudio"]
    assert mmaudio_pack["commit"] == EXPECTED_MMAUDIO_COMMIT
    assert {
        "MMAudioModelLoader",
        "MMAudioFeatureUtilsLoader",
        "MMAudioSampler",
    }.issubset(set(mmaudio_pack["provides_nodes"]))

    declared_nodes = set(comfyui["core_nodes"])
    for node in custom_nodes:
        assert node["repo_url"].startswith("https://github.com/")
        assert GIT_COMMIT_HEX_RE.fullmatch(node["commit"]) is not None
        assert node["install_subdir"].startswith("custom_nodes/")
        assert isinstance(node["license"], str) and node["license"].strip()
        assert isinstance(node["required_for_tiers"], list) and len(node["required_for_tiers"]) > 0
        assert isinstance(node["provides_nodes"], list) and len(node["provides_nodes"]) > 0
        declared_nodes.update(node["provides_nodes"])

    workflows = manifest["workflows"]
    assert isinstance(workflows, dict) and len(workflows) == 17
    assert "mmaudio_v2a.json" in workflows
    assert "ltx_i2v_fast.json" in workflows
    assert "startframe_realvisxl.json" in workflows
    assert "upscale_seedvr2.json" in workflows
    assert "music_acestep15.json" in workflows
    assert "interpolate_rife.json" in workflows
    assert "wan22_flf2v_fp8.json" in workflows
    assert "wan22_flf2v_gguf.json" in workflows
    assert "wan22_s2v_fp8.json" in workflows
    assert "wan22_s2v_gguf.json" in workflows
    assert EXPECTED_SEEDVR2_CORE_NODES.issubset(set(comfyui["core_nodes"]))

    gguf_required = set(workflows["wan22_i2v_gguf.json"]["required_nodes"])
    assert {"UnetLoaderGGUF", "CLIPLoader", "ModelSamplingSD3", "KSamplerAdvanced"}.issubset(
        gguf_required
    )
    assert "CLIPLoaderGGUF" not in gguf_required

    fp8_required = set(workflows["wan22_i2v_fp8.json"]["required_nodes"])
    assert {"UNETLoader", "CLIPLoader", "ModelSamplingSD3", "KSamplerAdvanced"}.issubset(
        fp8_required
    )

    workflows_dir = repo_root / "engine" / "workflows"
    disk_workflows = {path.name for path in workflows_dir.glob("*.json")}
    assert disk_workflows == set(workflows.keys())

    for workflow_name, spec in workflows.items():
        wf_text = (workflows_dir / workflow_name).read_text(encoding="utf-8")
        assert "LTXVAudioSynth" not in wf_text, (
            f"Legacy LTXVAudioSynth node found in workflow template {workflow_name}"
        )
        for required_pack in spec["required_custom_nodes"]:
            assert required_pack in custom_node_names, (
                f"Workflow {workflow_name} references unpinned custom node {required_pack}"
            )
        for required_node in spec["required_nodes"]:
            assert required_node in declared_nodes, (
                f"Workflow {workflow_name} requires undeclared node {required_node}"
            )

    ltx_template = _load_json(workflows_dir / "ltx_i2v_fast.json")
    ltx_class_types = {
        node["class_type"]
        for node_id, node in ltx_template.items()
        if not node_id.startswith("_") and isinstance(node, dict)
    }
    assert EXPECTED_LTX23_CORE_NODES.issubset(ltx_class_types)
    assert "LTXVAudioSynth" not in ltx_class_types
