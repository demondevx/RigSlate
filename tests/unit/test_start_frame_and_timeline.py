"""Unit tests for start-frame workflow compilation, rough-cut reel export, and M4 repository ops."""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from rigslate_server.compiler.workflow_compiler import (
    FLUX_STARTFRAME_TEMPLATE,
    PULID_FLUX_FILENAME,
    PULID_FLUX_MODEL_ID,
    SDXL_STARTFRAME_TEMPLATE,
    STARTFRAME_FLUX_FILENAME,
    STARTFRAME_FLUX_MODEL_ID,
    STARTFRAME_SDXL_FILENAME,
    STARTFRAME_SDXL_MODEL_ID,
    STARTFRAME_SIGNATURE_PREFIX,
    TILED_DECODE_OVERLAP,
    TILED_DECODE_TEMPORAL_OVERLAP,
    TILED_DECODE_TEMPORAL_SIZE,
    TILED_DECODE_TILE_SIZE,
    WorkflowCompiler,
)
from rigslate_server.db.repositories import Repository
from rigslate_server.errors import (
    ConflictError,
    RequestValidationError,
    ResourceNotFoundError,
    ResourceOwnershipError,
    RigSlateError,
)
from rigslate_server.media.ffmpeg import (
    TimelineClipSpec,
    export_rough_cut_reel,
    find_ffmpeg,
    validate_video_codec,
    verify_video_non_black,
)
from rigslate_server.schemas import HardwareTierId


def _load_presets_by_id(repo_root: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads((repo_root / "registry" / "presets.json").read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in raw}


def _parse_top_level_mp4_boxes(mp4_path: Path) -> list[tuple[str, int]]:
    """Return ordered (fourcc, byte_offset) entries for top-level ISO BMFF boxes."""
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


async def _generate_synthetic_h264_clip(
    dest_mp4: Path,
    *,
    source_filter: str,
    duration_sec: float = 1.5,
) -> Path:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH for media pipeline tests"
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        source_filter,
        "-t",
        f"{duration_sec:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest_mp4),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    assert proc.returncode == 0, f"ffmpeg clip generation failed: {stderr.decode(errors='replace')}"
    assert await asyncio.to_thread(dest_mp4.is_file)
    return dest_mp4


def test_start_frame_templates_pass_structural_validation(repo_root: Path) -> None:
    workflows_dir = repo_root / "engine" / "workflows"
    assert WorkflowCompiler.validate_template(workflows_dir / FLUX_STARTFRAME_TEMPLATE) == []
    assert WorkflowCompiler.validate_template(workflows_dir / SDXL_STARTFRAME_TEMPLATE) == []


@pytest.mark.parametrize(
    ("tier", "expected_template", "expected_model_id", "expected_loader_class", "expected_file"),
    [
        (
            "tier_low_8g",
            SDXL_STARTFRAME_TEMPLATE,
            STARTFRAME_SDXL_MODEL_ID,
            "CheckpointLoaderSimple",
            STARTFRAME_SDXL_FILENAME,
        ),
        (
            "tier_mid_12g",
            FLUX_STARTFRAME_TEMPLATE,
            STARTFRAME_FLUX_MODEL_ID,
            "CheckpointLoaderSimple",
            STARTFRAME_FLUX_FILENAME,
        ),
        (
            "tier_std_16g",
            FLUX_STARTFRAME_TEMPLATE,
            STARTFRAME_FLUX_MODEL_ID,
            "CheckpointLoaderSimple",
            STARTFRAME_FLUX_FILENAME,
        ),
        (
            "tier_pro_24g",
            FLUX_STARTFRAME_TEMPLATE,
            STARTFRAME_FLUX_MODEL_ID,
            "CheckpointLoaderSimple",
            STARTFRAME_FLUX_FILENAME,
        ),
    ],
)
def test_compile_start_frame_auto_selects_model_by_tier(
    repo_root: Path,
    tier: HardwareTierId,
    expected_template: str,
    expected_model_id: str,
    expected_loader_class: str,
    expected_file: str,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    compiled = compiler.compile_start_frame(
        prompt="Moody rain-soaked detective alley at midnight",
        negative_prompt="blurry, watermark",
        aspect_ratio="16:9",
        tier=tier,
        seed=4242,
    )

    assert compiled.template_name == expected_template
    assert compiled.resolved_params["model_id"] == expected_model_id
    assert compiled.required_model_ids == [expected_model_id]
    assert compiled.graph["1"]["class_type"] == expected_loader_class
    assert compiled.graph["1"]["inputs"]["ckpt_name"] == expected_file

    if expected_template == SDXL_STARTFRAME_TEMPLATE:
        assert compiled.graph["4"]["class_type"] == "EmptyLatentImage"
        assert compiled.graph["5"]["class_type"] == "KSampler"
        assert compiled.graph["5"]["inputs"]["seed"] == 4242
        assert compiled.graph["5"]["inputs"]["model"] == ["1", 0]
        assert compiled.graph["7"]["class_type"] == "SaveImage"
    else:
        assert "4" not in compiled.graph
        assert compiled.graph["5"]["inputs"]["clip"] == ["1", 1]
        assert compiled.graph["6"]["inputs"]["clip"] == ["1", 1]
        assert compiled.graph["7"]["class_type"] == "EmptySD3LatentImage"
        assert compiled.graph["8"]["class_type"] == "KSampler"
        assert compiled.graph["8"]["inputs"]["seed"] == 4242
        assert compiled.graph["8"]["inputs"]["model"] == ["1", 0]
        assert compiled.graph["9"]["inputs"]["vae"] == ["1", 2]
        assert compiled.graph["10"]["class_type"] == "SaveImage"

    assert "20" not in compiled.graph
    assert "30" not in compiled.graph


def test_compile_start_frame_flux_schnell_uses_bundled_checkpoint_graph(
    repo_root: Path,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    compiled = compiler.compile_start_frame(
        prompt="Wide establishing frame of a rain-slicked harbor dock at blue hour",
        negative_prompt="watermark, text",
        aspect_ratio="16:9",
        tier="tier_pro_24g",
        seed=9090,
        model_preference="flux1_schnell",
    )

    assert compiled.template_name == FLUX_STARTFRAME_TEMPLATE
    assert compiled.required_model_ids == [STARTFRAME_FLUX_MODEL_ID]

    assert compiled.graph["1"]["class_type"] == "CheckpointLoaderSimple"
    assert compiled.graph["1"]["inputs"] == {"ckpt_name": "flux1-schnell-fp8.safetensors"}
    assert "2" not in compiled.graph
    assert "3" not in compiled.graph
    assert "4" not in compiled.graph

    assert compiled.graph["5"]["class_type"] == "CLIPTextEncode"
    assert compiled.graph["5"]["inputs"]["clip"] == ["1", 1]
    assert compiled.graph["5"]["inputs"]["text"] == (
        "Wide establishing frame of a rain-slicked harbor dock at blue hour"
    )
    assert compiled.graph["6"]["class_type"] == "CLIPTextEncode"
    assert compiled.graph["6"]["inputs"]["clip"] == ["1", 1]
    assert compiled.graph["6"]["inputs"]["text"] == "watermark, text"

    assert compiled.graph["7"]["class_type"] == "EmptySD3LatentImage"
    assert compiled.graph["7"]["inputs"] == {"width": 1280, "height": 720, "batch_size": 1}

    assert compiled.graph["8"]["class_type"] == "KSampler"
    assert compiled.graph["8"]["inputs"] == {
        "model": ["1", 0],
        "positive": ["5", 0],
        "negative": ["6", 0],
        "latent_image": ["7", 0],
        "seed": 9090,
        "steps": 4,
        "cfg": 1.0,
        "sampler_name": "euler",
        "scheduler": "simple",
        "denoise": 1.0,
    }

    assert compiled.graph["9"]["class_type"] == "VAEDecode"
    assert compiled.graph["9"]["inputs"] == {"samples": ["8", 0], "vae": ["1", 2]}

    assert compiled.graph["10"]["class_type"] == "SaveImage"
    assert compiled.graph["10"]["inputs"]["images"] == ["9", 0]
    assert compiled.graph["10"]["inputs"]["filename_prefix"] == "rigslate_startframe"


def test_compile_start_frame_explicit_model_preference_overrides(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")

    sdxl_on_pro = compiler.compile_start_frame(
        prompt="Studio portrait on neutral backdrop",
        tier="tier_pro_24g",
        seed=101,
        model_preference="sdxl_turbo",
    )
    assert sdxl_on_pro.template_name == SDXL_STARTFRAME_TEMPLATE
    assert sdxl_on_pro.resolved_params["model_id"] == STARTFRAME_SDXL_MODEL_ID
    assert sdxl_on_pro.required_model_ids == [STARTFRAME_SDXL_MODEL_ID]
    assert sdxl_on_pro.graph["1"]["class_type"] == "CheckpointLoaderSimple"

    flux_on_low = compiler.compile_start_frame(
        prompt="Studio portrait on neutral backdrop",
        tier="tier_low_8g",
        seed=101,
        model_preference="flux1_schnell",
    )
    assert flux_on_low.template_name == FLUX_STARTFRAME_TEMPLATE
    assert flux_on_low.resolved_params["model_id"] == STARTFRAME_FLUX_MODEL_ID
    assert flux_on_low.required_model_ids == [STARTFRAME_FLUX_MODEL_ID]
    assert flux_on_low.graph["1"]["class_type"] == "CheckpointLoaderSimple"
    assert flux_on_low.graph["1"]["inputs"]["ckpt_name"] == STARTFRAME_FLUX_FILENAME

    with pytest.raises(RequestValidationError):
        compiler.compile_start_frame(
            prompt="Invalid model preference check",
            tier="tier_mid_12g",
            model_preference="invalid_model",  # type: ignore[arg-type]
        )

    with pytest.raises(RequestValidationError):
        compiler.compile_start_frame(
            prompt="   ",
            tier="tier_mid_12g",
        )


@pytest.mark.parametrize("ref_count", [1, 2, 3])
def test_compile_start_frame_injects_character_refs_for_flux_and_sdxl(
    repo_root: Path,
    ref_count: int,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    ref_names = [f"char_portrait_{idx + 1}.png" for idx in range(ref_count)]

    flux_compiled = compiler.compile_start_frame(
        prompt="Heroic medium shot on rainy rooftop",
        tier="tier_mid_12g",
        seed=700,
        character_ref_filenames=ref_names,
        identity_weight=0.82,
        model_preference="flux1_schnell",
    )
    assert flux_compiled.required_model_ids == [STARTFRAME_FLUX_MODEL_ID, PULID_FLUX_MODEL_ID]
    for idx, expected_name in enumerate(ref_names):
        load_node = flux_compiled.graph[str(20 + idx)]
        assert load_node["class_type"] == "LoadImage"
        assert load_node["inputs"]["image"] == expected_name

    if ref_count == 1:
        assert "25" not in flux_compiled.graph
        expected_image_ref = ["20", 0]
    else:
        for batch_idx in range(ref_count - 1):
            assert flux_compiled.graph[str(25 + batch_idx)]["class_type"] == "ImageBatch"
        expected_image_ref = [str(25 + ref_count - 2), 0]

    assert flux_compiled.graph["11"]["class_type"] == "PulidFluxModelLoader"
    assert flux_compiled.graph["11"]["inputs"]["pulid_file"] == PULID_FLUX_FILENAME
    assert flux_compiled.graph["30"]["class_type"] == "ApplyPulidFlux"
    assert flux_compiled.graph["30"]["inputs"]["image"] == expected_image_ref
    assert flux_compiled.graph["30"]["inputs"]["weight"] == 0.82
    assert flux_compiled.graph["8"]["inputs"]["model"] == ["30", 0]

    sdxl_compiled = compiler.compile_start_frame(
        prompt="Heroic medium shot on rainy rooftop",
        tier="tier_low_8g",
        seed=700,
        character_ref_filenames=ref_names,
        identity_weight=0.68,
        model_preference="sdxl_turbo",
    )
    assert sdxl_compiled.required_model_ids == [STARTFRAME_SDXL_MODEL_ID]
    assert PULID_FLUX_MODEL_ID not in sdxl_compiled.required_model_ids
    for idx, expected_name in enumerate(ref_names):
        load_node = sdxl_compiled.graph[str(20 + idx)]
        assert load_node["class_type"] == "LoadImage"
        assert load_node["inputs"]["image"] == expected_name

    assert sdxl_compiled.graph["11"]["class_type"] == "IPAdapterUnifiedLoaderFaceID"
    assert sdxl_compiled.graph["30"]["class_type"] == "IPAdapterApplyFaceID"
    assert sdxl_compiled.graph["30"]["inputs"]["image"] == expected_image_ref
    assert sdxl_compiled.graph["30"]["inputs"]["weight"] == 0.68
    assert sdxl_compiled.graph["5"]["inputs"]["model"] == ["30", 0]


@pytest.mark.parametrize(
    ("raw_weight", "expected_clamped"),
    [
        (-0.5, 0.1),
        (0.0, 0.1),
        (0.1, 0.1),
        (0.75, 0.75),
        (1.0, 1.0),
        (2.4, 1.0),
    ],
)
def test_compile_start_frame_clamps_identity_weight(
    repo_root: Path,
    raw_weight: float,
    expected_clamped: float,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")

    flux_compiled = compiler.compile_start_frame(
        prompt="Portrait in golden hour sunlight",
        tier="tier_std_16g",
        seed=15,
        character_ref_filenames=["lead.png"],
        identity_weight=raw_weight,
    )
    assert flux_compiled.resolved_params["identity_weight"] == expected_clamped
    assert flux_compiled.graph["30"]["inputs"]["weight"] == expected_clamped

    sdxl_compiled = compiler.compile_start_frame(
        prompt="Portrait in golden hour sunlight",
        tier="tier_low_8g",
        seed=15,
        character_ref_filenames=["lead.png"],
        identity_weight=raw_weight,
    )
    assert sdxl_compiled.resolved_params["identity_weight"] == expected_clamped
    assert sdxl_compiled.graph["30"]["inputs"]["weight"] == expected_clamped


@pytest.mark.parametrize(
    "bad_refs",
    [
        ["a.png", "b.png", "c.png", "d.png"],
        ["nested/portrait.png"],
        ["nested\\portrait.png"],
        ["../escape.png"],
        ["char..ref.png"],
        ["C:portrait.png"],
        [""],
        ["   "],
    ],
)
def test_compile_start_frame_rejects_excess_or_unsafe_character_refs(
    repo_root: Path,
    bad_refs: list[str],
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    with pytest.raises(RequestValidationError):
        compiler.compile_start_frame(
            prompt="Close-up on neon storefront",
            tier="tier_mid_12g",
            seed=99,
            character_ref_filenames=bad_refs,
        )


def test_compile_start_frame_model_signature_disjoint_and_hash_deterministic(
    repo_root: Path,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    dolly_preset = _load_presets_by_id(repo_root)["dolly_push_in"]
    tiers: tuple[HardwareTierId, ...] = (
        "tier_low_8g",
        "tier_mid_12g",
        "tier_std_16g",
        "tier_pro_24g",
    )

    i2v_signatures: set[str] = set()
    startframe_signatures: set[str] = set()
    shot = {
        "id": "shot_sig_check",
        "preset_id": "dolly_push_in",
        "prompt": "Mist rising over pine valley",
        "negative_prompt": "",
        "params": {"aspect_ratio": "16:9", "duration_sec": 3, "fps": 16},
    }

    for tier in tiers:
        i2v_compiled = compiler.compile_i2v(
            shot=shot,
            preset=dolly_preset,
            tier=tier,
            seed=555,
            start_frame_name="start.png",
        )
        i2v_signatures.add(i2v_compiled.model_signature)

        for pref in ("flux1_schnell", "sdxl_turbo"):
            sf_plain = compiler.compile_start_frame(
                prompt="Mist rising over pine valley",
                tier=tier,
                seed=555,
                model_preference=pref,
            )
            sf_with_ref = compiler.compile_start_frame(
                prompt="Mist rising over pine valley",
                tier=tier,
                seed=555,
                character_ref_filenames=["lead.png"],
                model_preference=pref,
            )
            assert sf_plain.model_signature.startswith(STARTFRAME_SIGNATURE_PREFIX)
            assert sf_with_ref.model_signature.startswith(STARTFRAME_SIGNATURE_PREFIX)
            assert sf_plain.model_signature != sf_with_ref.model_signature
            startframe_signatures.add(sf_plain.model_signature)
            startframe_signatures.add(sf_with_ref.model_signature)

    assert startframe_signatures.isdisjoint(i2v_signatures)

    first = compiler.compile_start_frame(
        prompt="Desert canyon twilight vista",
        negative_prompt="oversaturated",
        tier="tier_mid_12g",
        seed=8080,
        character_ref_filenames=["hero.png"],
        identity_weight=0.75,
    )
    second = compiler.compile_start_frame(
        prompt="Desert canyon twilight vista",
        negative_prompt="oversaturated",
        tier="tier_mid_12g",
        seed=8080,
        character_ref_filenames=["hero.png"],
        identity_weight=0.75,
    )
    assert first.workflow_hash == second.workflow_hash
    assert len(first.workflow_hash) == 64
    assert all(ch in "0123456789abcdef" for ch in first.workflow_hash)

    clean_nodes = {k: v for k, v in first.graph.items() if not k.startswith("_")}
    expected_hash = hashlib.sha256(
        json.dumps(clean_nodes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert first.workflow_hash == expected_hash

    diff_seed = compiler.compile_start_frame(
        prompt="Desert canyon twilight vista",
        negative_prompt="oversaturated",
        tier="tier_mid_12g",
        seed=8081,
        character_ref_filenames=["hero.png"],
        identity_weight=0.75,
    )
    assert diff_seed.workflow_hash != first.workflow_hash
    assert diff_seed.model_signature == first.model_signature


@pytest.mark.parametrize(
    ("tier", "expected_tiled"),
    [
        ("tier_low_8g", True),
        ("tier_mid_12g", True),
        ("tier_std_16g", True),
        ("tier_pro_24g", False),
    ],
)
def test_compile_start_frame_uses_tiled_vae_decode_below_24g(
    repo_root: Path,
    tier: HardwareTierId,
    expected_tiled: bool,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")

    flux = compiler.compile_start_frame(
        prompt="Harbor warehouse at blue hour",
        tier=tier,
        seed=33,
        model_preference="flux1_schnell",
    )
    sdxl = compiler.compile_start_frame(
        prompt="Harbor warehouse at blue hour",
        tier=tier,
        seed=33,
        model_preference="sdxl_turbo",
    )

    for compiled, decode_node_id in ((flux, "9"), (sdxl, "6")):
        assert compiled.resolved_params["tiled_vae_decode"] is expected_tiled
        decode_node = compiled.graph[decode_node_id]
        if expected_tiled:
            assert decode_node["class_type"] == "VAEDecodeTiled"
            assert decode_node["inputs"]["tile_size"] == TILED_DECODE_TILE_SIZE
            assert decode_node["inputs"]["overlap"] == TILED_DECODE_OVERLAP
            assert decode_node["inputs"]["temporal_size"] == TILED_DECODE_TEMPORAL_SIZE
            assert decode_node["inputs"]["temporal_overlap"] == TILED_DECODE_TEMPORAL_OVERLAP
        else:
            assert decode_node["class_type"] == "VAEDecode"
            assert "tile_size" not in decode_node["inputs"]


@pytest.mark.asyncio
async def test_export_rough_cut_reel_trims_concats_with_audio_faststart_and_non_black(
    tmp_path: Path,
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    clip_one = await _generate_synthetic_h264_clip(
        tmp_path / "clip_one.mp4",
        source_filter="testsrc2=size=320x180:rate=16",
        duration_sec=1.5,
    )
    clip_two = await _generate_synthetic_h264_clip(
        tmp_path / "clip_two.mp4",
        source_filter="smptebars=size=320x180:rate=16",
        duration_sec=1.5,
    )

    export_dir = tmp_path / "exports"
    dest_mp4 = export_dir / "rough_cut_reel.mp4"
    result = await export_rough_cut_reel(
        [
            TimelineClipSpec(source_path=clip_one, trim_in_ms=200, trim_out_ms=1000),
            TimelineClipSpec(source_path=clip_two, trim_in_ms=0, trim_out_ms=800),
        ],
        dest_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
    )

    assert Path(result["path"]) == dest_mp4
    assert await asyncio.to_thread(dest_mp4.is_file)
    assert result["has_audio"] is True
    assert result["clip_count"] == 2
    assert result["codec_name"] == "h264"
    assert [p.name for p in await asyncio.to_thread(lambda: list(export_dir.iterdir()))] == [
        "rough_cut_reel.mp4"
    ]

    probe = await asyncio.to_thread(ffprobe_inspect, dest_mp4)
    video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
    assert len(video_streams) == 1
    assert video_streams[0]["codec_name"] == "h264"
    assert video_streams[0]["pix_fmt"] == "yuv420p"
    assert int(video_streams[0]["width"]) == 640
    assert int(video_streams[0]["height"]) == 360

    assert len(audio_streams) == 1
    assert audio_streams[0]["codec_name"] == "aac"
    assert int(audio_streams[0]["channels"]) == 2
    assert int(audio_streams[0]["sample_rate"]) == 48000

    codec_info = await validate_video_codec(dest_mp4)
    assert codec_info["valid"] is True
    assert codec_info["codec_name"] == "h264"
    assert 1400 <= int(codec_info["duration_ms"]) <= 1800

    luma_info = await verify_video_non_black(dest_mp4)
    assert luma_info["non_black"] is True
    assert luma_info["frames_checked"] >= 3
    assert luma_info["mean_luma"] >= 4.0

    boxes = await asyncio.to_thread(_parse_top_level_mp4_boxes, dest_mp4)
    box_offsets = {box_type: offset for box_type, offset in boxes}
    assert "moov" in box_offsets and "mdat" in box_offsets
    assert box_offsets["moov"] < box_offsets["mdat"]


@pytest.mark.asyncio
async def test_export_rough_cut_reel_rejects_empty_invalid_trim_and_missing_source(
    tmp_path: Path,
) -> None:
    valid_clip = await _generate_synthetic_h264_clip(
        tmp_path / "valid.mp4",
        source_filter="testsrc2=size=160x96:rate=16",
        duration_sec=1.0,
    )

    with pytest.raises(RigSlateError) as empty_exc:
        await export_rough_cut_reel([], tmp_path / "empty.mp4")
    assert empty_exc.value.error_code == "INVALID_TIMELINE"

    for bad_spec in (
        TimelineClipSpec(source_path=valid_clip, trim_in_ms=500, trim_out_ms=500),
        TimelineClipSpec(source_path=valid_clip, trim_in_ms=800, trim_out_ms=300),
        TimelineClipSpec(source_path=valid_clip, trim_in_ms=-10, trim_out_ms=500),
    ):
        with pytest.raises(RigSlateError) as trim_exc:
            await export_rough_cut_reel([bad_spec], tmp_path / "bad_trim.mp4")
        assert trim_exc.value.error_code == "INVALID_TIMELINE"

    with pytest.raises(RigSlateError) as missing_exc:
        await export_rough_cut_reel(
            [TimelineClipSpec(source_path=tmp_path / "missing_clip.mp4")],
            tmp_path / "missing_out.mp4",
        )
    assert missing_exc.value.error_code == "INVALID_TIMELINE"


async def test_repository_delete_asset_enforces_ownership_active_conflict_and_clears_shots(
    repo: Repository,
    tmp_path: Path,
) -> None:
    proj_a = await repo.create_project(
        project_id="proj_del_a",
        name="Delete Asset A",
        slug="delete-asset-a",
        root_dir=str(tmp_path / "delete-asset-a"),
    )
    proj_b = await repo.create_project(
        project_id="proj_del_b",
        name="Delete Asset B",
        slug="delete-asset-b",
        root_dir=str(tmp_path / "delete-asset-b"),
    )

    asset_target = await repo.create_asset(
        asset_id="asset_target",
        project_id=proj_a["id"],
        kind="start_frame",
        rel_path="inputs/frames/target.png",
        sha256="1" * 64,
        file_size_bytes=1024,
    )
    asset_other = await repo.create_asset(
        asset_id="asset_other",
        project_id=proj_a["id"],
        kind="start_frame",
        rel_path="inputs/frames/other.png",
        sha256="2" * 64,
        file_size_bytes=1024,
    )

    shot_one = await repo.create_shot(
        shot_id="shot_ref_1",
        project_id=proj_a["id"],
        title="Referenced Shot 1",
        start_frame_asset_id=asset_target["id"],
    )
    shot_two = await repo.create_shot(
        shot_id="shot_ref_2",
        project_id=proj_a["id"],
        title="Referenced Shot 2",
        start_frame_asset_id=asset_target["id"],
    )
    shot_unrelated = await repo.create_shot(
        shot_id="shot_other",
        project_id=proj_a["id"],
        title="Unrelated Shot",
        start_frame_asset_id=asset_other["id"],
    )

    with pytest.raises(ResourceOwnershipError) as cross_exc:
        await repo.delete_asset(asset_target["id"], project_id=proj_b["id"])
    assert cross_exc.value.status_code == 403
    assert cross_exc.value.error_code == "OWNERSHIP_MISMATCH"

    with pytest.raises(ResourceNotFoundError):
        await repo.delete_asset("asset_nonexistent", project_id=proj_a["id"])

    active_take = await repo.create_take(
        take_id="take_active",
        shot_id=shot_one["id"],
        tier_profile="tier_mid_12g",
        engine_id="mock",
        seed=42,
        workflow_hash="a" * 64,
        resolved_params_json="{}",
        status="running",
    )

    with pytest.raises(ConflictError) as conflict_exc:
        await repo.delete_asset(asset_target["id"], project_id=proj_a["id"])
    assert conflict_exc.value.status_code == 409
    assert conflict_exc.value.error_code == "CONFLICT"

    assert (await repo.get_shot(shot_one["id"]))["start_frame_asset_id"] == asset_target["id"]

    await repo.update_take(active_take["id"], {"status": "completed"})

    deleted = await repo.delete_asset(asset_target["id"], project_id=proj_a["id"])
    assert deleted["id"] == asset_target["id"]

    with pytest.raises(ResourceNotFoundError):
        await repo.get_asset(asset_target["id"])

    assert (await repo.get_shot(shot_one["id"]))["start_frame_asset_id"] is None
    assert (await repo.get_shot(shot_two["id"]))["start_frame_asset_id"] is None
    assert (await repo.get_shot(shot_unrelated["id"]))["start_frame_asset_id"] == asset_other["id"]


async def test_repository_reorder_shots_persists_atomically_and_rejects_invalid_lists(
    repo: Repository,
    tmp_path: Path,
) -> None:
    proj_a = await repo.create_project(
        project_id="proj_order_a",
        name="Reorder Project A",
        slug="reorder-a",
        root_dir=str(tmp_path / "reorder-a"),
    )
    proj_b = await repo.create_project(
        project_id="proj_order_b",
        name="Reorder Project B",
        slug="reorder-b",
        root_dir=str(tmp_path / "reorder-b"),
    )

    shot_1 = await repo.create_shot(shot_id="shot_ord_1", project_id=proj_a["id"], title="Shot 1")
    shot_2 = await repo.create_shot(shot_id="shot_ord_2", project_id=proj_a["id"], title="Shot 2")
    shot_3 = await repo.create_shot(shot_id="shot_ord_3", project_id=proj_a["id"], title="Shot 3")
    shot_b = await repo.create_shot(shot_id="shot_ord_b", project_id=proj_b["id"], title="Shot B")

    reordered = await repo.reorder_shots(
        proj_a["id"],
        [shot_3["id"], shot_1["id"], shot_2["id"]],
    )
    assert [row["id"] for row in reordered] == [shot_3["id"], shot_1["id"], shot_2["id"]]
    assert [int(row["sort_order"]) for row in reordered] == [0, 1, 2]

    persisted = await repo.list_shots(proj_a["id"])
    assert [row["id"] for row in persisted] == [shot_3["id"], shot_1["id"], shot_2["id"]]
    assert [int(row["sort_order"]) for row in persisted] == [0, 1, 2]

    with pytest.raises(RequestValidationError):
        await repo.reorder_shots(proj_a["id"], [shot_1["id"], shot_1["id"], shot_2["id"]])

    with pytest.raises(RequestValidationError):
        await repo.reorder_shots(proj_a["id"], [shot_3["id"], shot_1["id"]])

    with pytest.raises(ResourceOwnershipError) as cross_exc:
        await repo.reorder_shots(proj_a["id"], [shot_3["id"], shot_1["id"], shot_b["id"]])
    assert cross_exc.value.status_code == 403

    with pytest.raises(ResourceNotFoundError):
        await repo.reorder_shots(proj_a["id"], [shot_3["id"], shot_1["id"], "shot_missing"])

    with pytest.raises(ResourceNotFoundError):
        await repo.reorder_shots("proj_missing", [shot_1["id"]])

    after_failed = await repo.list_shots(proj_a["id"])
    assert [row["id"] for row in after_failed] == [shot_3["id"], shot_1["id"], shot_2["id"]]
    assert [int(row["sort_order"]) for row in after_failed] == [0, 1, 2]
