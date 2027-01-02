"""Unit and end-to-end integration tests for FLF2V, Wan 2.2 S2V, and upgraded Film Director."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from rigslate_server.compiler.workflow_compiler import (
    FLF2V_FP8_TEMPLATE_NAME,
    FLF2V_GGUF_TEMPLATE_NAME,
    S2V_BACKEND,
    S2V_FP8_TEMPLATE_NAME,
    S2V_GGUF_TEMPLATE_NAME,
    WAN21_VAE_FILENAME,
    WAN21_VAE_MODEL_ID,
    WAN22_FLF2V_DRAFT_STEPS,
    WAN22_FLF2V_QUALITY_STEPS,
    WAN22_S2V_CFG,
    WAN22_S2V_DRAFT_STEPS,
    WAN22_S2V_FP8_FILENAME,
    WAN22_S2V_FP8_MODEL_ID,
    WAN22_S2V_FPS,
    WAN22_S2V_GGUF_FILENAME,
    WAN22_S2V_GGUF_MODEL_ID,
    WAN22_S2V_HIGH_STEPS,
    WAN22_S2V_MAX_CHUNK_FRAMES,
    WAN22_S2V_SHIFT,
    WAN22_S2V_SIGNATURE_PREFIX,
    WAN22_S2V_STANDARD_STEPS,
    WAV2VEC2_FILENAME,
    WAV2VEC2_MODEL_ID,
    WorkflowCompiler,
)
from rigslate_server.config import AppConfig
from rigslate_server.director.planner import (
    MUSIC_GEN_OVERHEAD_HIGH_VRAM_SEC,
    MUSIC_GEN_OVERHEAD_LOW_VRAM_SEC,
    VOICEOVER_SYNTHESIS_OVERHEAD_SEC,
    plan_film_storyboard,
)
from rigslate_server.engines.base import EngineEvent
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.errors import RequestValidationError
from rigslate_server.main import create_app
from rigslate_server.media.ffmpeg import (
    detect_audio_volume,
    probe_av_sync,
    verify_video_non_black,
)
from rigslate_server.media.subtitles import parse_srt
from rigslate_server.models.registry import ModelRegistry
from rigslate_server.schemas import FilmJobOut, FilmPlanOut, FilmPlanRequest, HardwareTierId
from rigslate_server.security import validate_download_url, validate_weight_filename

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})
_TERMINAL_FILM_STATUSES = frozenset({"completed", "failed", "cancelled"})

_FP8_TIERS: tuple[HardwareTierId, ...] = ("tier_std_16g", "tier_pro_24g")
_GGUF_TIERS: tuple[HardwareTierId, ...] = ("tier_low_8g", "tier_mid_12g")
_ALL_TIERS: tuple[HardwareTierId, ...] = (
    "tier_low_8g",
    "tier_mid_12g",
    "tier_std_16g",
    "tier_pro_24g",
)

_EXPECTED_C6_CORE_NODES = frozenset(
    {
        "WanFirstLastFrameToVideo",
        "AudioEncoderLoader",
        "AudioEncoderEncode",
        "WanSoundImageToVideo",
        "LoadAudio",
    }
)

_EXPECTED_FLF2V_FP8_NODES: dict[str, str] = {
    "1": "UNETLoader",
    "2": "CLIPLoader",
    "3": "VAELoader",
    "5": "LoraLoaderModelOnly",
    "6": "LoraLoaderModelOnly",
    "7": "LoadImage",
    "8": "CLIPTextEncode",
    "9": "CLIPTextEncode",
    "10": "WanFirstLastFrameToVideo",
    "11": "KSamplerAdvanced",
    "12": "VAEDecode",
    "13": "VHS_VideoCombine",
    "21": "ModelSamplingSD3",
    "22": "UNETLoader",
    "23": "LoraLoaderModelOnly",
    "24": "ModelSamplingSD3",
    "25": "KSamplerAdvanced",
    "26": "LoadImage",
}

_EXPECTED_FLF2V_GGUF_NODES: dict[str, str] = {
    **_EXPECTED_FLF2V_FP8_NODES,
    "1": "UnetLoaderGGUF",
    "12": "VAEDecodeTiled",
    "22": "UnetLoaderGGUF",
}

_EXPECTED_S2V_FP8_NODES: dict[str, str] = {
    "1": "UNETLoader",
    "2": "ModelSamplingSD3",
    "3": "CLIPLoader",
    "4": "VAELoader",
    "5": "AudioEncoderLoader",
    "6": "LoadAudio",
    "7": "AudioEncoderEncode",
    "8": "LoadImage",
    "9": "CLIPTextEncode",
    "10": "CLIPTextEncode",
    "11": "WanSoundImageToVideo",
    "12": "KSampler",
    "13": "VAEDecode",
    "14": "VHS_VideoCombine",
}

_EXPECTED_S2V_GGUF_NODES: dict[str, str] = {
    **_EXPECTED_S2V_FP8_NODES,
    "1": "UnetLoaderGGUF",
    "13": "VAEDecodeTiled",
}

_EXPECTED_S2V_MODEL_SPECS: dict[str, tuple[str, str, str]] = {
    WAV2VEC2_MODEL_ID: ("audio_gen", "audio_encoders", WAV2VEC2_FILENAME),
    WAN22_S2V_FP8_MODEL_ID: ("dit", "diffusion_models", WAN22_S2V_FP8_FILENAME),
    WAN22_S2V_GGUF_MODEL_ID: ("dit", "diffusion_models", WAN22_S2V_GGUF_FILENAME),
}


def _load_presets_by_id(repo_root: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads((repo_root / "registry" / "presets.json").read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    return {str(entry["id"]): entry for entry in raw}


def _make_shot(
    *,
    preset_id: str = "dolly_push_in",
    prompt: str = "Rainy neon alley transition between dusk and twilight",
    negative_prompt: str = "blurry, flickering, distortion",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "shot_c6_unit",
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


async def _poll_film_until_terminal(
    client: httpx.AsyncClient,
    film_id: str,
    *,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_payload: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/films/{film_id}")
        assert resp.status_code == 200
        body = dict(resp.json())
        last_payload = body
        if body.get("status") in _TERMINAL_FILM_STATUSES:
            return body
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"Film job {film_id} did not reach terminal state within {timeout_sec}s; "
        f"last={last_payload}"
    )


class _SpyMockAdapter(MockEngineAdapter):
    """MockEngineAdapter recording submitted graph kinds with optional pause gating."""

    def __init__(
        self,
        *,
        work_dir: Path,
        step_delay_sec: float = 0.005,
        total_steps: int = 3,
    ) -> None:
        super().__init__(
            work_dir=work_dir,
            step_delay_sec=step_delay_sec,
            total_steps=total_steps,
        )
        self.submitted_kinds: list[str] = []
        self.recorded_graphs: list[tuple[str, dict[str, Any]]] = []
        self.gate_started: asyncio.Event | None = None
        self.gate_release: asyncio.Event | None = None

    @staticmethod
    def _classify_graph(graph: dict[str, Any]) -> str:
        raw_meta = graph.get("_meta")
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        job_kind = meta.get("job_kind")
        kind = meta.get("kind")
        if kind == "mmaudio_v2a" or job_kind == "mmaudio_v2a":
            return "mmaudio"
        if kind == "seedvr2_upscale" or job_kind == "seedvr2_upscale":
            return "seedvr2"
        if job_kind == "start_frame":
            return "start_frame"
        if job_kind == "wan22_s2v" or meta.get("engine_backend") == S2V_BACKEND:
            return "wan22_s2v"
        if job_kind == "wan22_flf2v" or bool(meta.get("flf2v_enabled", False)):
            return "wan22_flf2v"
        return "video"

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        label = self._classify_graph(graph)
        self.submitted_kinds.append(label)
        self.recorded_graphs.append((label, graph))
        return await super().submit(graph, client_id)

    async def stream_events(self, prompt_id: str) -> AsyncIterator[EngineEvent]:
        if self.gate_started is not None:
            self.gate_started.set()
        if self.gate_release is not None:
            await self.gate_release.wait()
        async for event in super().stream_events(prompt_id):
            yield event


class _RecordingWebSocket:
    """In-memory WebSocket double capturing EventHub JSON broadcasts."""

    def __init__(self) -> None:
        self.accepted = False
        self.events: list[dict[str, Any]] = []

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.events.append(dict(payload))


def test_c6_flf2v_and_s2v_templates_manifest_and_registry_alignment(repo_root: Path) -> None:
    workflows_dir = repo_root / "engine" / "workflows"
    nodes_manifest = json.loads(
        (repo_root / "engine" / "nodes_manifest.json").read_text(encoding="utf-8")
    )

    core_nodes = set(nodes_manifest["comfyui"]["core_nodes"])
    assert _EXPECTED_C6_CORE_NODES.issubset(core_nodes)

    declared_nodes = set(core_nodes)
    for pack in nodes_manifest["custom_nodes"]:
        declared_nodes.update(pack["provides_nodes"])

    workflows = nodes_manifest["workflows"]
    assert len(workflows) == 17

    template_expectations: list[tuple[str, str, list[str], dict[str, str]]] = [
        (
            FLF2V_FP8_TEMPLATE_NAME,
            "wan22_flf2v",
            ["ComfyUI-VideoHelperSuite"],
            _EXPECTED_FLF2V_FP8_NODES,
        ),
        (
            FLF2V_GGUF_TEMPLATE_NAME,
            "wan22_flf2v",
            ["ComfyUI-GGUF", "ComfyUI-VideoHelperSuite"],
            _EXPECTED_FLF2V_GGUF_NODES,
        ),
        (
            S2V_FP8_TEMPLATE_NAME,
            "wan22_s2v",
            ["ComfyUI-VideoHelperSuite"],
            _EXPECTED_S2V_FP8_NODES,
        ),
        (
            S2V_GGUF_TEMPLATE_NAME,
            "wan22_s2v",
            ["ComfyUI-GGUF", "ComfyUI-VideoHelperSuite"],
            _EXPECTED_S2V_GGUF_NODES,
        ),
    ]

    for template_name, expected_backend, expected_packs, expected_nodes in template_expectations:
        template_path = workflows_dir / template_name
        assert template_path.is_file(), f"Missing workflow template {template_name}"
        assert WorkflowCompiler.validate_template(template_path) == []

        raw_graph = json.loads(template_path.read_text(encoding="utf-8"))
        exec_nodes = {
            nid: node
            for nid, node in raw_graph.items()
            if not nid.startswith("_") and isinstance(node, dict)
        }
        assert {nid: node["class_type"] for nid, node in exec_nodes.items()} == expected_nodes

        assert template_name in workflows
        manifest_spec = workflows[template_name]
        assert manifest_spec["engine_backend"] == expected_backend
        assert manifest_spec["required_custom_nodes"] == expected_packs
        assert set(manifest_spec["required_nodes"]) == set(expected_nodes.values())
        assert set(expected_nodes.values()).issubset(declared_nodes)

        if expected_backend == "wan22_flf2v":
            assert exec_nodes["10"]["inputs"]["start_image"] == ["7", 0]
            assert exec_nodes["10"]["inputs"]["end_image"] == ["26", 0]
        else:
            assert exec_nodes["5"]["inputs"]["audio_encoder_name"] == WAV2VEC2_FILENAME
            assert exec_nodes["7"]["inputs"] == {
                "audio_encoder": ["5", 0],
                "audio": ["6", 0],
            }
            assert exec_nodes["11"]["inputs"]["audio_encoder_output"] == ["7", 0]
            assert exec_nodes["11"]["inputs"]["ref_image"] == ["8", 0]
            assert exec_nodes["14"]["inputs"]["audio"] == ["6", 0]

    registry = ModelRegistry(repo_root / "registry" / "models.json")
    for model_id, (expected_kind, expected_subdir, expected_filename) in (
        _EXPECTED_S2V_MODEL_SPECS.items()
    ):
        entry = registry.get_entry(model_id)
        assert entry.requires_auth is False
        assert entry.kind == expected_kind
        assert entry.target_subdir == expected_subdir
        assert entry.filename == expected_filename
        assert validate_weight_filename(entry.filename) == expected_filename
        assert validate_download_url(entry.download_url) == entry.download_url
        assert _SHA256_HEX_RE.fullmatch(entry.sha256) is not None
        assert entry.size_bytes > 0


@pytest.mark.parametrize("tier", _ALL_TIERS)
def test_compile_i2v_flf2v_across_fp8_and_gguf_tiers_zero_extra_downloads(
    repo_root: Path,
    tier: HardwareTierId,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]
    shot = _make_shot(
        preset_id="dolly_push_in",
        prompt="Smooth dolly move from foggy harbor pier to glowing lighthouse door",
        params={
            "engine_backend": "wan22_i2v",
            "quality_mode": "fast_draft",
            "duration_sec": 5,
            "fps": 16,
            "aspect_ratio": "16:9",
        },
    )

    compiled = compiler.compile_i2v(
        shot=shot,
        preset=preset,
        tier=tier,
        seed=4242,
        start_frame_name="start_pier.png",
        end_frame_name="end_lighthouse.png",
    )

    is_fp8 = tier in _FP8_TIERS
    expected_template = FLF2V_FP8_TEMPLATE_NAME if is_fp8 else FLF2V_GGUF_TEMPLATE_NAME
    expected_loader = "UNETLoader" if is_fp8 else "UnetLoaderGGUF"
    expected_decode = "VAEDecode" if tier == "tier_pro_24g" else "VAEDecodeTiled"

    graph = compiled.graph
    assert compiled.template_name == expected_template
    assert compiled.workflow_hash == _expected_graph_hash(graph)
    assert graph["1"]["class_type"] == expected_loader
    assert graph["22"]["class_type"] == expected_loader
    assert graph["7"]["class_type"] == "LoadImage"
    assert graph["7"]["inputs"]["image"] == "start_pier.png"
    assert graph["26"]["class_type"] == "LoadImage"
    assert graph["26"]["inputs"]["image"] == "end_lighthouse.png"
    assert graph["10"]["class_type"] == "WanFirstLastFrameToVideo"
    assert graph["10"]["inputs"]["start_image"] == ["7", 0]
    assert graph["10"]["inputs"]["end_image"] == ["26", 0]
    assert graph["11"]["class_type"] == "KSamplerAdvanced"
    assert graph["11"]["inputs"]["steps"] == WAN22_FLF2V_DRAFT_STEPS
    assert graph["11"]["inputs"]["start_at_step"] == 0
    assert graph["11"]["inputs"]["end_at_step"] == WAN22_FLF2V_DRAFT_STEPS // 2
    assert graph["25"]["class_type"] == "KSamplerAdvanced"
    assert graph["25"]["inputs"]["start_at_step"] == WAN22_FLF2V_DRAFT_STEPS // 2
    assert graph["25"]["inputs"]["end_at_step"] == WAN22_FLF2V_DRAFT_STEPS
    assert graph["12"]["class_type"] == expected_decode
    assert graph["13"]["class_type"] == "VHS_VideoCombine"

    assert compiled.resolved_params["flf2v_enabled"] is True
    assert compiled.resolved_params["job_kind"] == "wan22_flf2v"
    assert compiled.resolved_params["start_frame_name"] == "start_pier.png"
    assert compiled.resolved_params["end_frame_name"] == "end_lighthouse.png"
    assert compiled.resolved_params["dual_expert_moe"] is True

    # Zero extra model downloads beyond Wan 2.2 MoE weights + preset camera LoRA.
    baseline_moe_tier: HardwareTierId = tier if tier != "tier_low_8g" else "tier_mid_12g"
    baseline_moe = compiler.compile_i2v(
        shot=shot,
        preset=preset,
        tier=baseline_moe_tier,
        seed=4242,
        start_frame_name="start_pier.png",
    )
    assert set(compiled.required_model_ids).issubset(set(baseline_moe.required_model_ids))
    assert all("flf2v" not in model_id for model_id in compiled.required_model_ids)
    assert WAV2VEC2_MODEL_ID not in compiled.required_model_ids
    assert WAN22_S2V_FP8_MODEL_ID not in compiled.required_model_ids
    assert WAN22_S2V_GGUF_MODEL_ID not in compiled.required_model_ids


def test_compile_i2v_flf2v_quality_mode_and_validation_guards(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]

    standard_compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": "wan22_i2v",
                "quality_mode": "standard",
                "duration_sec": 3,
                "fps": 16,
            }
        ),
        preset=preset,
        tier="tier_pro_24g",
        seed=4243,
        start_frame_name="start_a.png",
        end_frame_name="end_b.png",
    )
    assert standard_compiled.graph["11"]["inputs"]["steps"] == WAN22_FLF2V_QUALITY_STEPS
    assert standard_compiled.graph["11"]["inputs"]["end_at_step"] == WAN22_FLF2V_QUALITY_STEPS // 2
    assert standard_compiled.resolved_params["flf2v_enabled"] is True

    with pytest.raises(RequestValidationError):
        compiler.compile_i2v(
            shot=_make_shot(params={"engine_backend": "wan22_i2v"}),
            preset=preset,
            tier="tier_std_16g",
            seed=4244,
            start_frame_name=None,
            end_frame_name="end_b.png",
        )

    with pytest.raises(RequestValidationError):
        compiler.compile_i2v(
            shot=_make_shot(params={"engine_backend": "wan22_i2v"}),
            preset=preset,
            tier="tier_std_16g",
            seed=4245,
            start_frame_name="start_a.png",
            end_frame_name="../escape.png",
        )


@pytest.mark.parametrize("tier", _ALL_TIERS)
def test_compile_i2v_wan22_s2v_across_fp8_and_gguf_tiers(
    repo_root: Path,
    tier: HardwareTierId,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["locked_tripod"]
    shot = _make_shot(
        preset_id="locked_tripod",
        prompt="Close-up studio portrait speaking warmly to camera",
        params={
            "engine_backend": S2V_BACKEND,
            "quality_mode": "standard",
            "duration_sec": 5,
            "fps": 16,
            "aspect_ratio": "16:9",
        },
    )

    compiled = compiler.compile_i2v(
        shot=shot,
        preset=preset,
        tier=tier,
        seed=5151,
        start_frame_name="speaker_portrait.png",
        dialogue_audio_name="speaker_dialogue.wav",
    )

    is_fp8 = tier in _FP8_TIERS
    expected_template = S2V_FP8_TEMPLATE_NAME if is_fp8 else S2V_GGUF_TEMPLATE_NAME
    expected_loader = "UNETLoader" if is_fp8 else "UnetLoaderGGUF"
    expected_s2v_model_id = WAN22_S2V_FP8_MODEL_ID if is_fp8 else WAN22_S2V_GGUF_MODEL_ID
    expected_s2v_filename = WAN22_S2V_FP8_FILENAME if is_fp8 else WAN22_S2V_GGUF_FILENAME
    expected_decode = "VAEDecode" if tier == "tier_pro_24g" else "VAEDecodeTiled"
    expected_dims = (1024, 576) if is_fp8 else (768, 432)

    graph = compiled.graph
    assert compiled.template_name == expected_template
    assert compiled.workflow_hash == _expected_graph_hash(graph)
    assert compiled.model_signature.startswith(WAN22_S2V_SIGNATURE_PREFIX)

    assert graph["1"]["class_type"] == expected_loader
    assert graph["1"]["inputs"]["unet_name"] == expected_s2v_filename
    assert graph["2"]["class_type"] == "ModelSamplingSD3"
    assert graph["2"]["inputs"]["shift"] == WAN22_S2V_SHIFT
    assert graph["4"]["class_type"] == "VAELoader"
    assert graph["4"]["inputs"]["vae_name"] == WAN21_VAE_FILENAME
    assert graph["5"]["class_type"] == "AudioEncoderLoader"
    assert graph["5"]["inputs"]["audio_encoder_name"] == WAV2VEC2_FILENAME
    assert graph["6"]["class_type"] == "LoadAudio"
    assert graph["6"]["inputs"]["audio"] == "speaker_dialogue.wav"
    assert graph["7"]["class_type"] == "AudioEncoderEncode"
    assert graph["7"]["inputs"] == {"audio_encoder": ["5", 0], "audio": ["6", 0]}
    assert graph["8"]["class_type"] == "LoadImage"
    assert graph["8"]["inputs"]["image"] == "speaker_portrait.png"
    assert graph["11"]["class_type"] == "WanSoundImageToVideo"
    assert graph["11"]["inputs"]["audio_encoder_output"] == ["7", 0]
    assert graph["11"]["inputs"]["ref_image"] == ["8", 0]
    assert graph["11"]["inputs"]["width"] == expected_dims[0]
    assert graph["11"]["inputs"]["height"] == expected_dims[1]
    assert graph["11"]["inputs"]["length"] == WAN22_S2V_MAX_CHUNK_FRAMES
    assert graph["12"]["class_type"] == "KSampler"
    assert graph["12"]["inputs"]["steps"] == WAN22_S2V_STANDARD_STEPS
    assert graph["12"]["inputs"]["cfg"] == WAN22_S2V_CFG
    assert graph["12"]["inputs"]["seed"] == 5151
    assert graph["13"]["class_type"] == expected_decode
    assert graph["14"]["class_type"] == "VHS_VideoCombine"
    assert graph["14"]["inputs"]["images"] == ["13", 0]
    assert graph["14"]["inputs"]["audio"] == ["6", 0]
    assert graph["14"]["inputs"]["frame_rate"] == WAN22_S2V_FPS

    assert WAV2VEC2_MODEL_ID in compiled.required_model_ids
    assert expected_s2v_model_id in compiled.required_model_ids
    assert WAN21_VAE_MODEL_ID in compiled.required_model_ids

    assert compiled.resolved_params["s2v_enabled"] is True
    assert compiled.resolved_params["has_native_audio"] is True
    assert compiled.resolved_params["enable_audio"] is True
    assert compiled.resolved_params["audio_mode"] == "off"
    assert compiled.resolved_params["dialogue_audio_name"] == "speaker_dialogue.wav"
    assert compiled.resolved_params["start_frame_name"] == "speaker_portrait.png"


def test_compile_i2v_wan22_s2v_quality_steps_and_missing_input_errors(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["locked_tripod"]

    draft = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="locked_tripod",
            params={"engine_backend": S2V_BACKEND, "quality_mode": "fast_draft"},
        ),
        preset=preset,
        tier="tier_std_16g",
        seed=5152,
        start_frame_name="speaker.png",
        dialogue_audio_name="lines.wav",
    )
    high = compiler.compile_i2v(
        shot=_make_shot(
            preset_id="locked_tripod",
            params={"engine_backend": S2V_BACKEND, "quality_mode": "high"},
        ),
        preset=preset,
        tier="tier_std_16g",
        seed=5152,
        start_frame_name="speaker.png",
        dialogue_audio_name="lines.wav",
    )
    assert draft.graph["12"]["inputs"]["steps"] == WAN22_S2V_DRAFT_STEPS
    assert high.graph["12"]["inputs"]["steps"] == WAN22_S2V_HIGH_STEPS

    # Missing dialogue_audio_name must raise RequestValidationError.
    for missing_audio in (None, "", "   "):
        with pytest.raises(RequestValidationError):
            compiler.compile_i2v(
                shot=_make_shot(params={"engine_backend": S2V_BACKEND}),
                preset=preset,
                tier="tier_std_16g",
                seed=5153,
                start_frame_name="speaker.png",
                dialogue_audio_name=missing_audio,
            )

    # Missing start_frame_name must raise RequestValidationError.
    for missing_frame in (None, "", "   "):
        with pytest.raises(RequestValidationError):
            compiler.compile_i2v(
                shot=_make_shot(params={"engine_backend": S2V_BACKEND}),
                preset=preset,
                tier="tier_std_16g",
                seed=5154,
                start_frame_name=missing_frame,
                dialogue_audio_name="lines.wav",
            )

    # Path traversal in S2V media inputs must be rejected.
    with pytest.raises(RequestValidationError):
        compiler.compile_i2v(
            shot=_make_shot(params={"engine_backend": S2V_BACKEND}),
            preset=preset,
            tier="tier_mid_12g",
            seed=5155,
            start_frame_name="speaker.png",
            dialogue_audio_name="../secret.wav",
        )


@pytest.mark.asyncio
async def test_e2e_flf2v_shot_crud_active_take_delete_semantics_and_render(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    spy_adapter = _SpyMockAdapter(
        work_dir=isolated_config.home_dir / "spy_flf2v_engine",
        step_delay_sec=0.005,
        total_steps=3,
    )
    app = create_app(config=isolated_config, adapter=spy_adapter)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "FLF2V E2E Suite"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = str(project["id"])
        project_root = Path(str(project["root_dir"]))

        start_upload = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "frame_start.png",
                    make_png_bytes(width=320, height=180, color=(28, 72, 138)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert start_upload.status_code == 201
        start_asset_id = str(start_upload.json()["id"])

        end_upload = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "frame_end.png",
                    make_png_bytes(width=320, height=180, color=(198, 112, 42)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert end_upload.status_code == 201
        end_asset_id = str(end_upload.json()["id"])

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Dusk to Dawn FLF2V",
                "start_frame_asset_id": start_asset_id,
                "end_frame_asset_id": end_asset_id,
                "prompt": "Camera glides from cool blue alley into warm sunlit plaza",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "audio_mode": "off",
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_resp.status_code == 201
        shot = shot_resp.json()
        shot_id = str(shot["id"])
        assert shot["start_frame_asset_id"] == start_asset_id
        assert shot["end_frame_asset_id"] == end_asset_id

        # Clear end frame via clear_end_frame flag, then re-attach it via PATCH.
        clear_resp = await client.patch(
            f"/api/v1/shots/{shot_id}",
            json={"clear_end_frame": True},
        )
        assert clear_resp.status_code == 200
        assert clear_resp.json()["end_frame_asset_id"] is None

        reattach_resp = await client.patch(
            f"/api/v1/shots/{shot_id}",
            json={"end_frame_asset_id": end_asset_id},
        )
        assert reattach_resp.status_code == 200
        assert reattach_resp.json()["end_frame_asset_id"] == end_asset_id

        # Pause engine mid-render so active-take deletion protection is tested deterministically.
        gate_started = asyncio.Event()
        gate_release = asyncio.Event()
        spy_adapter.gate_started = gate_started
        spy_adapter.gate_release = gate_release

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 6401, "tier_override": "tier_std_16g"},
        )
        assert render_resp.status_code == 202
        take_id = str(render_resp.json()["id"])

        try:
            await asyncio.wait_for(gate_started.wait(), timeout=15.0)

            blocked_del_resp = await client.delete(
                f"/api/v1/projects/{project_id}/assets/{end_asset_id}"
            )
            assert blocked_del_resp.status_code == 409
            assert blocked_del_resp.json()["error_code"] == "CONFLICT"

            shot_while_active = await client.get(f"/api/v1/shots/{shot_id}")
            assert shot_while_active.status_code == 200
            assert shot_while_active.json()["end_frame_asset_id"] == end_asset_id
        finally:
            gate_release.set()

        completed = await _poll_take_until_terminal(client, shot_id, take_id)
        assert completed["status"] == "completed", f"Unexpected take error: {completed}"
        assert completed["error_code"] is None
        assert completed["resolved_params"]["flf2v_enabled"] is True
        assert completed["resolved_params"]["end_frame_asset_id"] == end_asset_id
        assert spy_adapter.submitted_kinds == ["wan22_flf2v"]

        submitted_graph = spy_adapter.recorded_graphs[0][1]
        assert submitted_graph["10"]["class_type"] == "WanFirstLastFrameToVideo"
        assert submitted_graph["10"]["inputs"]["start_image"] == ["7", 0]
        assert submitted_graph["10"]["inputs"]["end_image"] == ["26", 0]

        mp4_path = project_root / "takes" / f"{take_id}.mp4"
        sidecar_path = project_root / "takes" / f"{take_id}.json"
        assert await asyncio.to_thread(mp4_path.is_file)
        assert await asyncio.to_thread(sidecar_path.is_file)

        probe = await asyncio.to_thread(ffprobe_inspect, mp4_path)
        video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
        assert len(video_streams) == 1
        assert video_streams[0]["codec_name"] == "h264"
        assert video_streams[0]["pix_fmt"] == "yuv420p"

        luma = await verify_video_non_black(mp4_path)
        assert luma["non_black"] is True

        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["flf2v_enabled"] is True
        assert sidecar["end_frame_asset_id"] == end_asset_id
        assert sidecar["workflow_graph"]["10"]["class_type"] == "WanFirstLastFrameToVideo"

        # Once the take is terminal, deleting the end-frame asset succeeds and clears the shot ref.
        delete_after = await client.delete(f"/api/v1/projects/{project_id}/assets/{end_asset_id}")
        assert delete_after.status_code == 204

        shot_after_delete = await client.get(f"/api/v1/shots/{shot_id}")
        assert shot_after_delete.status_code == 200
        assert shot_after_delete.json()["end_frame_asset_id"] is None


@pytest.mark.asyncio
async def test_e2e_wan22_s2v_talking_lipsync_kokoro_audio_and_zero_mmaudio(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    spy_adapter = _SpyMockAdapter(
        work_dir=isolated_config.home_dir / "spy_s2v_engine",
        step_delay_sec=0.005,
        total_steps=3,
    )
    app = create_app(config=isolated_config, adapter=spy_adapter)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "Wan 2.2 S2V E2E"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = str(project["id"])
        project_root = Path(str(project["root_dir"]))

        portrait_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "narrator_portrait.png",
                    make_png_bytes(width=320, height=320, color=(56, 82, 118)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert portrait_resp.status_code == 201
        portrait_asset_id = str(portrait_resp.json()["id"])

        vo_resp = await client.post(
            f"/api/v1/projects/{project_id}/voiceover/synthesize",
            json={
                "script": "The horizon clears as our courier steps onto the rain-slick bridge.",
                "voice_id": "af_heart",
                "speed": 1.0,
                "title": "Speaker Line One",
            },
        )
        assert vo_resp.status_code == 201
        vo_payload = vo_resp.json()
        vo_asset_id = str(vo_payload["asset"]["id"])
        assert vo_payload["asset"]["kind"] == "voiceover"
        assert vo_payload["duration_sec"] > 0

        # Create S2V shot without dialogue_audio_asset_id: render must fail with HTTP 400.
        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Talking Courier Close-Up",
                "start_frame_asset_id": portrait_asset_id,
                "prompt": "Natural studio talking portrait with expressive eye contact",
                "preset_id": "locked_tripod",
                "params": {
                    "engine_backend": S2V_BACKEND,
                    "audio_mode": "off",
                    "duration_sec": 3,
                    "fps": 16,
                    "aspect_ratio": "1:1",
                },
            },
        )
        assert shot_resp.status_code == 201
        shot_id = str(shot_resp.json()["id"])

        missing_audio_render = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 6500, "tier_override": "tier_std_16g"},
        )
        assert missing_audio_render.status_code == 400
        assert missing_audio_render.json()["error_code"] == "VALIDATION_ERROR"

        # Non-audio asset rejected for dialogue_audio_asset_id.
        wrong_kind_patch = await client.patch(
            f"/api/v1/shots/{shot_id}",
            json={
                "params": {
                    "engine_backend": S2V_BACKEND,
                    "dialogue_audio_asset_id": portrait_asset_id,
                    "duration_sec": 3,
                    "fps": 16,
                }
            },
        )
        assert wrong_kind_patch.status_code == 400
        assert wrong_kind_patch.json()["error_code"] == "VALIDATION_ERROR"

        # Attach Kokoro dialogue_audio_asset_id (even with audio_mode='mmaudio', zero MMAudio runs).
        attach_resp = await client.patch(
            f"/api/v1/shots/{shot_id}",
            json={
                "params": {
                    "engine_backend": S2V_BACKEND,
                    "dialogue_audio_asset_id": vo_asset_id,
                    "audio_mode": "mmaudio",
                    "duration_sec": 3,
                    "fps": 16,
                    "aspect_ratio": "1:1",
                }
            },
        )
        assert attach_resp.status_code == 200
        assert attach_resp.json()["params"]["dialogue_audio_asset_id"] == vo_asset_id

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 6501, "tier_override": "tier_std_16g"},
        )
        assert render_resp.status_code == 202
        take_id = str(render_resp.json()["id"])

        completed = await _poll_take_until_terminal(client, shot_id, take_id)
        assert completed["status"] == "completed", f"Unexpected S2V take failure: {completed}"
        assert completed["error_code"] is None
        assert completed["has_audio"] is True
        assert completed["audio_mean_volume_db"] is not None
        assert float(completed["audio_mean_volume_db"]) > -45.0
        assert completed["resolved_params"]["s2v_enabled"] is True
        assert completed["resolved_params"]["dialogue_audio_asset_id"] == vo_asset_id

        # Strictly zero MMAudio passes executed for Wan 2.2 S2V.
        assert spy_adapter.submitted_kinds == ["wan22_s2v"]
        assert "mmaudio" not in spy_adapter.submitted_kinds
        s2v_graph = spy_adapter.recorded_graphs[0][1]
        assert s2v_graph["5"]["class_type"] == "AudioEncoderLoader"
        assert s2v_graph["6"]["class_type"] == "LoadAudio"
        assert s2v_graph["7"]["class_type"] == "AudioEncoderEncode"
        assert s2v_graph["11"]["class_type"] == "WanSoundImageToVideo"
        assert s2v_graph["14"]["inputs"]["audio"] == ["6", 0]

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
        assert len(audio_streams) == 1
        assert audio_streams[0]["codec_name"] == "aac"

        audio_vol = await detect_audio_volume(mp4_path)
        assert audio_vol["has_audio"] is True
        assert audio_vol["audible"] is True
        assert audio_vol["mean_volume_db"] is not None
        assert float(audio_vol["mean_volume_db"]) > -45.0

        av_sync = await probe_av_sync(mp4_path)
        assert av_sync["has_audio"] is True
        assert av_sync["av_sync_delta_ms"] is not None
        assert float(av_sync["av_sync_delta_ms"]) <= 40.0

        luma = await verify_video_non_black(mp4_path)
        assert luma["non_black"] is True

        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["s2v_enabled"] is True
        assert sidecar["dialogue_audio_asset_id"] == vo_asset_id
        assert sidecar["engine_backend"] == S2V_BACKEND
        assert sidecar["has_audio"] is True
        assert sidecar["output"]["has_audio"] is True
        assert sidecar["output"]["audio_codec"] == "aac"


@pytest.mark.asyncio
async def test_upgraded_director_plan_finishing_fields_eta_delta_and_voice_validation(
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
        proj_resp = await client.post("/api/v1/projects", json={"name": "Director Plan C6"})
        assert proj_resp.status_code == 201
        project_id = str(proj_resp.json()["id"])

        base_body: dict[str, Any] = {
            "prompt": "A lone courier crossing a rain-soaked neon bridge at dusk",
            "visual_style": "live_action_realism",
            "target_duration_sec": 10,
            "aspect_ratio": "16:9",
            "output_resolution": "720p",
            "audio_mode": "mmaudio",
            "audio_crossfade_ms": 150,
            "engine_backend": "wan22_i2v",
        }
        vo_script = "Rain falls across the glowing skyline as our courier steps forward."
        music_prompt = "Atmospheric cello and analog synth pulse in D minor"

        for tier_id, expected_music_delta in (
            ("tier_std_16g", MUSIC_GEN_OVERHEAD_HIGH_VRAM_SEC),
            ("tier_mid_12g", MUSIC_GEN_OVERHEAD_LOW_VRAM_SEC),
        ):
            baseline_resp = await client.post(
                f"/api/v1/projects/{project_id}/films/plan",
                json={**base_body, "tier_override": tier_id},
            )
            assert baseline_resp.status_code == 200
            baseline_plan = FilmPlanOut.model_validate(baseline_resp.json())

            vo_only_resp = await client.post(
                f"/api/v1/projects/{project_id}/films/plan",
                json={
                    **base_body,
                    "tier_override": tier_id,
                    "voiceover_script": vo_script,
                    "voice_id": "af_heart",
                },
            )
            assert vo_only_resp.status_code == 200
            vo_only_plan = FilmPlanOut.model_validate(vo_only_resp.json())
            assert (
                vo_only_plan.estimated_total_seconds - baseline_plan.estimated_total_seconds
                == VOICEOVER_SYNTHESIS_OVERHEAD_SEC
            )

            music_only_resp = await client.post(
                f"/api/v1/projects/{project_id}/films/plan",
                json={
                    **base_body,
                    "tier_override": tier_id,
                    "music_prompt": music_prompt,
                },
            )
            assert music_only_resp.status_code == 200
            music_only_plan = FilmPlanOut.model_validate(music_only_resp.json())
            assert (
                music_only_plan.estimated_total_seconds - baseline_plan.estimated_total_seconds
                == expected_music_delta
            )

            full_resp = await client.post(
                f"/api/v1/projects/{project_id}/films/plan",
                json={
                    **base_body,
                    "tier_override": tier_id,
                    "voiceover_script": vo_script,
                    "voice_id": "af_heart",
                    "music_prompt": music_prompt,
                    "lut_preset": "kodak_2383",
                    "subtitle_mode": "burn",
                    "delivery_aspect": "9:16",
                },
            )
            assert full_resp.status_code == 200
            full_plan = FilmPlanOut.model_validate(full_resp.json())
            assert full_plan.voiceover_script == vo_script
            assert full_plan.voice_id == "af_heart"
            assert full_plan.music_prompt == music_prompt
            assert full_plan.lut_preset == "kodak_2383"
            assert full_plan.subtitle_mode == "burn"
            assert full_plan.delivery_aspect == "9:16"
            assert (
                full_plan.estimated_total_seconds - baseline_plan.estimated_total_seconds
                == VOICEOVER_SYNTHESIS_OVERHEAD_SEC + expected_music_delta
            )

        # Invalid voice_id must be rejected with 400 when voiceover_script is provided.
        for endpoint in ("plan", "generate"):
            bad_voice_resp = await client.post(
                f"/api/v1/projects/{project_id}/films/{endpoint}",
                json={
                    **base_body,
                    "tier_override": "tier_std_16g",
                    "voiceover_script": vo_script,
                    "voice_id": "invalid_voice_narrator",
                },
            )
            assert bad_voice_resp.status_code == 400
            assert bad_voice_resp.json()["error_code"] == "VALIDATION_ERROR"

    # Also verify planner directly rejects invalid voice_id when voiceover_script is set.
    with pytest.raises(RequestValidationError):
        plan_film_storyboard(
            FilmPlanRequest(
                prompt="A lone courier crossing a rain-soaked neon bridge at dusk",
                target_duration_sec=10,
                output_resolution="720p",
                voiceover_script=vo_script,
                voice_id="nonexistent_voice_id",
            ),
            tier_id="tier_std_16g",
        )


@pytest.mark.asyncio
async def test_e2e_upgraded_director_10s_film_vo_music_lut_burned_subs_and_9_16_export(
    isolated_config: AppConfig,
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    spy_adapter = _SpyMockAdapter(
        work_dir=isolated_config.home_dir / "spy_director_c6_engine",
        step_delay_sec=0.005,
        total_steps=3,
    )
    app = create_app(config=isolated_config, adapter=spy_adapter)
    ws_recorder = _RecordingWebSocket()

    vo_script = "Rain falls across the iron bridge. Tonight the final message arrives."
    music_prompt = "Warm brooding cinematic cello and analog synth pulse in D minor"

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        await app.state.rigslate.hub.connect(ws_recorder)
        try:
            proj_resp = await client.post(
                "/api/v1/projects",
                json={"name": "Upgraded Director 9x16 E2E"},
            )
            assert proj_resp.status_code == 201
            project = proj_resp.json()
            project_id = str(project["id"])
            project_root = Path(str(project["root_dir"]))

            gen_resp = await client.post(
                f"/api/v1/projects/{project_id}/films/generate",
                json={
                    "title": "Vertical Rain Noir",
                    "prompt": "A lone courier crossing a rain-soaked neon bridge at dusk",
                    "visual_style": "live_action_realism",
                    "target_duration_sec": 10,
                    "aspect_ratio": "16:9",
                    "output_resolution": "480p",
                    "audio_mode": "mmaudio",
                    "audio_crossfade_ms": 150,
                    "engine_backend": "wan22_i2v",
                    "tier_override": "tier_mid_12g",
                    "voiceover_script": vo_script,
                    "voice_id": "af_heart",
                    "music_prompt": music_prompt,
                    "lut_preset": "kodak_2383",
                    "subtitle_mode": "burn",
                    "delivery_aspect": "9:16",
                },
            )
            assert gen_resp.status_code == 202
            queued = FilmJobOut.model_validate(gen_resp.json())
            film_id = queued.id
            assert queued.total_shots_count == 2
            assert queued.voiceover_script == vo_script
            assert queued.voice_id == "af_heart"
            assert queued.music_prompt == music_prompt
            assert queued.lut_preset == "kodak_2383"
            assert queued.subtitle_mode == "burn"
            assert queued.delivery_aspect == "9:16"

            completed_raw = await _poll_film_until_terminal(client, film_id, timeout_sec=240.0)
            completed = FilmJobOut.model_validate(completed_raw)
            assert completed.status == "completed", (
                f"Expected completed film job, got error={completed.error_message}"
            )
            assert completed.error_message is None
            assert completed.completed_shots_count == 2
            assert completed.total_shots_count == 2
            assert len(completed.shot_ids) == 2
            assert completed.final_export_asset_id is not None
            assert completed.final_export_url == (
                f"/media/{project_id}/{completed.final_export_asset_id}"
            )

            # Verify SQLite persistence of all 6 finishing fields directly in the repository.
            db_row = await app.state.rigslate.repo.get_film_job(film_id)
            assert db_row["voiceover_script"] == vo_script
            assert db_row["voice_id"] == "af_heart"
            assert db_row["music_prompt"] == music_prompt
            assert db_row["lut_preset"] == "kodak_2383"
            assert db_row["subtitle_mode"] == "burn"
            assert db_row["delivery_aspect"] == "9:16"

            # Verify auto-created voiceover, subtitle, music, and export project assets.
            assets_resp = await client.get(f"/api/v1/projects/{project_id}/assets")
            assert assets_resp.status_code == 200
            assets = assets_resp.json()
            assets_by_kind: dict[str, list[dict[str, Any]]] = {}
            for asset in assets:
                assets_by_kind.setdefault(str(asset["kind"]), []).append(asset)

            assert len(assets_by_kind.get("voiceover", [])) == 1
            assert len(assets_by_kind.get("subtitle", [])) == 1
            assert len(assets_by_kind.get("music", [])) == 1
            assert len(assets_by_kind.get("timeline_export", [])) == 1

            vo_asset = assets_by_kind["voiceover"][0]
            sub_asset = assets_by_kind["subtitle"][0]
            music_asset = assets_by_kind["music"][0]
            export_asset = assets_by_kind["timeline_export"][0]
            assert export_asset["id"] == completed.final_export_asset_id

            for created_asset in (vo_asset, sub_asset, music_asset, export_asset):
                asset_path = project_root / str(created_asset["rel_path"])
                assert await asyncio.to_thread(asset_path.is_file)

            # Probe the final exported MP4: 720x1280 (9:16), H.264 + audible AAC, tight A/V sync.
            export_mp4_path = project_root / str(export_asset["rel_path"])
            probe = await asyncio.to_thread(ffprobe_inspect, export_mp4_path)
            video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
            audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
            assert len(video_streams) == 1
            assert video_streams[0]["codec_name"] == "h264"
            assert video_streams[0]["pix_fmt"] == "yuv420p"
            assert int(video_streams[0]["width"]) == 720
            assert int(video_streams[0]["height"]) == 1280
            assert len(audio_streams) == 1
            assert audio_streams[0]["codec_name"] == "aac"

            audio_vol = await detect_audio_volume(export_mp4_path)
            assert audio_vol["has_audio"] is True
            assert audio_vol["audible"] is True
            assert audio_vol["mean_volume_db"] is not None
            assert float(audio_vol["mean_volume_db"]) > -45.0

            av_sync = await probe_av_sync(export_mp4_path)
            assert av_sync["has_audio"] is True
            assert av_sync["av_sync_delta_ms"] is not None
            assert float(av_sync["av_sync_delta_ms"]) <= 40.0

            luma = await verify_video_non_black(export_mp4_path)
            assert luma["non_black"] is True

            # Verify external .srt sidecar written alongside the export MP4.
            export_srt_path = export_mp4_path.with_suffix(".srt")
            assert await asyncio.to_thread(export_srt_path.is_file)
            srt_content = await asyncio.to_thread(export_srt_path.read_text, encoding="utf-8")
            parsed_cues = parse_srt(srt_content)
            assert len(parsed_cues) >= 2
            combined_srt_text = " ".join(cue.text for cue in parsed_cues).lower()
            assert "iron bridge" in combined_srt_text
            assert "final message" in combined_srt_text

            # Verify sidecar JSON contains all finishing fields and asset links.
            sidecar_path = export_mp4_path.with_suffix(".json")
            assert await asyncio.to_thread(sidecar_path.is_file)
            sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
            assert sidecar["film_id"] == film_id
            assert sidecar["asset_id"] == completed.final_export_asset_id
            assert sidecar["width"] == 720
            assert sidecar["height"] == 1280
            assert sidecar["lut_preset"] == "kodak_2383"
            assert sidecar["subtitle_mode"] == "burn"
            assert sidecar["delivery_aspect"] == "9:16"
            assert sidecar["has_voiceover"] is True
            assert sidecar["has_music"] is True
            assert sidecar["subtitles_burned"] is True
            assert sidecar["ducking_applied"] is True
            assert sidecar["loudness_normalized"] is True
            assert sidecar["voiceover_asset_id"] == vo_asset["id"]
            assert sidecar["music_asset_id"] == music_asset["id"]
            assert sidecar["subtitle_asset_id"] == sub_asset["id"]
            assert sidecar["srt_rel_path"] == export_srt_path.relative_to(project_root).as_posix()

            # Verify WebSocket stages emitted for VO synthesis, music generation, and export.
            film_stages = [
                ev["payload"].get("stage")
                for ev in ws_recorder.events
                if ev["type"] == "film.progress" and ev["payload"].get("film_id") == film_id
            ]
            assert "synthesizing_voiceover" in film_stages
            assert "generating_music" in film_stages
            assert "exporting_film" in film_stages
        finally:
            await app.state.rigslate.hub.disconnect(ws_recorder)
