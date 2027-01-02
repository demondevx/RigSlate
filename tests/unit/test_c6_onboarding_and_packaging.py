"""Unit and ASGI integration tests for C6-M1 prompt polish, cleanup, and Windows packaging."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from rigslate_server.config import AppConfig
from rigslate_server.director.prompt_enhancer import (
    PromptPolishResult,
    polish_cinema_prompt,
)
from rigslate_server.errors import RequestValidationError
from rigslate_server.main import create_app
from rigslate_server.models.registry import ModelRegistry
from rigslate_server.schemas import VisualStyle

_ALL_VISUAL_STYLES: tuple[VisualStyle, ...] = (
    "live_action_realism",
    "anime_2d",
    "cgi_3d",
    "cartoon_stylized",
    "custom_raw",
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _seed_installed_model(
    *,
    models_dir: Path,
    registry: ModelRegistry,
    model_id: str,
    payload: bytes,
) -> tuple[Path, dict[str, Any]]:
    entry = registry.get_entry(model_id)
    weight_path = registry.resolve_local_path(entry, models_dir)
    weight_path.parent.mkdir(parents=True, exist_ok=True)
    weight_path.write_bytes(payload)
    resolved_root = models_dir.resolve(strict=False)
    rel_path = weight_path.relative_to(resolved_root).as_posix()
    digest = hashlib.sha256(payload).hexdigest()
    record = {
        "model_id": entry.model_id,
        "kind": entry.kind,
        "filename": entry.filename,
        "local_rel_path": rel_path,
        "sha256": digest,
        "size_bytes": len(payload),
        "license": entry.license,
        "source_url": entry.download_url,
    }
    return weight_path, record


def _git(repo_dir: Path, *args: str) -> None:
    completed = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"git {' '.join(args)} failed (exit {completed.returncode}): {completed.stderr}"
    )


def _create_synthetic_release_repo(base_dir: Path, *, include_web_dist: bool = True) -> Path:
    repo_dir = base_dir / "rigslate_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)

    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.name", "RigSlate Test")
    _git(repo_dir, "config", "user.email", "test@rigslate.local")

    tracked_files: dict[str, str] = {
        "apps/server/pyproject.toml": (
            '[project]\nname = "rigslate-server"\nversion = "0.2.0"\n'
        ),
        "apps/server/rigslate_server/__init__.py": '__version__ = "0.2.0"\n',
        "Start-RigSlate.bat": "@echo off\necho RigSlate\n",
        "start-rigslate.sh": "#!/usr/bin/env bash\necho RigSlate\n",
        "README.md": "# RigSlate\n",
        # Deliberately tracked hygiene-excluded artifacts to prove strict filtering.
        "Documentation/internal_spec.md": "Internal design spec\n",
        "Documentation/nested/notes.txt": "Internal notes\n",
        ".local-state.json": '{"token": "secret"}\n',
        ".scratch/confighistory/old.json": '{"legacy": true}\n',
        ".rigslate/cache.json": '{"local": true}\n',
        ".env": "SECRET_KEY=do_not_ship\n",
        ".env.local": "LOCAL_TOKEN=do_not_ship\n",
        "rigslate.db": "sqlite-bytes",
        "apps/server/dev.db-wal": "wal-bytes",
        "data/cache.sqlite3": "sqlite3-bytes",
    }

    for rel_posix, content in tracked_files.items():
        file_path = repo_dir / Path(*rel_posix.split("/"))
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")

    _git(repo_dir, "add", "-f", ".")
    _git(repo_dir, "commit", "-m", "Seed synthetic RigSlate repo")

    if include_web_dist:
        dist_dir = repo_dir / "apps" / "web" / "dist"
        assets_dir = dist_dir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "index.html").write_text(
            "<!doctype html><html><body><div id='root'>RigSlate</div></body></html>\n",
            encoding="utf-8",
        )
        (assets_dir / "index-abc123.js").write_text(
            "console.log('rigslate-studio-bundle');\n",
            encoding="utf-8",
        )
        (assets_dir / "index-abc123.css").write_text(
            "body { background: #0f1115; }\n",
            encoding="utf-8",
        )

    return repo_dir


# ---------------------------------------------------------------------------
# 1. Local Cinema Prompt Enhancer across all 5 Visual Styles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("visual_style", _ALL_VISUAL_STYLES)
def test_polish_cinema_prompt_expands_short_prompt_for_all_styles(
    visual_style: VisualStyle,
) -> None:
    short_prompt = "  A colossal black dragon flying over a snowy pine forest  "

    result = polish_cinema_prompt(
        short_prompt,
        visual_style=visual_style,
        camera_preset_id="dolly_push_in",
        include_atmosphere=True,
    )
    repeated = polish_cinema_prompt(
        short_prompt,
        visual_style=visual_style,
        camera_preset_id="dolly_push_in",
        include_atmosphere=True,
    )

    assert isinstance(result, PromptPolishResult)
    assert result == repeated
    assert result.original_prompt == "A colossal black dragon flying over a snowy pine forest"
    assert result.visual_style == visual_style
    assert result.polished_prompt.startswith(result.original_prompt)
    assert len(result.polished_prompt) > len(result.original_prompt) + 80
    assert result.suggested_negative_prompt.strip() != ""

    lower_polished = result.polished_prompt.lower()
    lower_cues = [cue.lower() for cue in result.added_cues]

    assert "camera: dolly_push_in" in lower_cues
    assert "dolly push-in" in lower_polished
    assert any("light" in cue or "daylight" in cue for cue in lower_cues)
    assert any("motion" in cue or "physics" in cue or "flight" in cue for cue in lower_cues)
    assert any("depth" in cue or "mist" in cue for cue in lower_cues)
    assert any(word in lower_polished for word in ("light", "lighting", "daylight", "illumination"))
    assert any(word in lower_polished for word in ("motion", "wingbeat", "aerodynamics", "arcs"))
    assert any(word in lower_polished for word in ("depth", "mist", "fog", "perspective"))

    if visual_style == "custom_raw":
        assert len(result.added_cues) == 4
    else:
        assert len(result.added_cues) == 5


def test_polish_cinema_prompt_custom_raw_never_injects_anti_anime_or_anti_cgi_terms() -> None:
    plain_result = polish_cinema_prompt(
        "A train crossing a coastal bridge",
        visual_style="custom_raw",
        camera_preset_id="truck_right",
        include_atmosphere=True,
    )
    lit_result = polish_cinema_prompt(
        "A knight standing on a stone ridge at golden hour",
        visual_style="custom_raw",
        camera_preset_id=None,
        include_atmosphere=False,
    )

    forbidden_style_blocks = (
        "anime",
        "2d",
        "cel shaded",
        "cel-shaded",
        "cartoon",
        "3d",
        "cgi",
        "photorealistic",
        "live-action",
        "plastic skin",
        "hand-drawn",
    )

    for res in (plain_result, lit_result):
        neg_lower = res.suggested_negative_prompt.lower()
        pos_lower = res.polished_prompt.lower()
        for blocked_term in forbidden_style_blocks:
            assert blocked_term not in neg_lower, (
                f"custom_raw negative prompt must not include '{blocked_term}': "
                f"{res.suggested_negative_prompt}"
            )
            assert blocked_term not in pos_lower, (
                f"custom_raw polished prompt must not inject style term '{blocked_term}': "
                f"{res.polished_prompt}"
            )
        assert "blurry" in neg_lower
        assert "temporal flickering" in neg_lower
        assert "watermark" in neg_lower

    assert "coherent lighting" in plain_result.added_cues
    assert "spatial depth" in plain_result.added_cues
    assert "camera: truck_right" in plain_result.added_cues

    assert "structural framing" in lit_result.added_cues
    assert "coherent lighting" not in lit_result.added_cues
    assert "spatial depth" not in lit_result.added_cues
    assert "continuous motion" in lit_result.added_cues


def test_polish_cinema_prompt_stylized_modes_never_block_their_own_medium() -> None:
    anime_res = polish_cinema_prompt(
        "A silver train gliding across a turquoise ocean viaduct at twilight",
        visual_style="anime_2d",
        camera_preset_id="truck_right",
    )
    anime_pos = anime_res.polished_prompt.lower()
    anime_neg = anime_res.suggested_negative_prompt.lower()
    assert "2d anime" in anime_pos
    assert "cel-shaded" in anime_pos
    for own_medium_term in (
        "anime",
        "2d illustration",
        "cel shaded",
        "cel-shaded",
        "cartoon",
        "hand-drawn",
    ):
        assert own_medium_term not in anime_neg
    assert "photorealistic" in anime_neg
    assert "live-action" in anime_neg

    cgi_res = polish_cinema_prompt(
        "A futuristic rover descending a misty canyon at dawn",
        visual_style="cgi_3d",
        camera_preset_id="crane_down_land",
    )
    cgi_pos = cgi_res.polished_prompt.lower()
    cgi_neg = cgi_res.suggested_negative_prompt.lower()
    assert "3d cgi" in cgi_pos
    assert "physically based" in cgi_pos
    assert "volumetric" in cgi_pos
    for own_medium_term in ("3d render", "3d cgi", "cgi", "3d", "volumetric", "plastic skin"):
        assert own_medium_term not in cgi_neg
    assert "flat 2d sketch" in cgi_neg
    assert "low-poly" in cgi_neg

    cartoon_res = polish_cinema_prompt(
        "A playful fox leaping across sunny forest stepping stones",
        visual_style="cartoon_stylized",
        camera_preset_id="follow_behind",
    )
    cartoon_pos = cartoon_res.polished_prompt.lower()
    cartoon_neg = cartoon_res.suggested_negative_prompt.lower()
    assert "stylized" in cartoon_pos
    assert "cartoon" in cartoon_pos
    for own_medium_term in (
        "cartoon",
        "stylized",
        "cel shaded",
        "cel-shaded",
        "anime",
        "2d illustration",
    ):
        assert own_medium_term not in cartoon_neg
    assert "photorealistic" in cartoon_neg
    assert "live-action" in cartoon_neg


def test_polish_cinema_prompt_live_action_realism_35mm_optics_and_suppresses_anime_cgi() -> None:
    with_atmo = polish_cinema_prompt(
        "A wooden boat sailing across ocean waves past Mediterranean cliffs at sunset",
        visual_style="live_action_realism",
        camera_preset_id="crane_up_reveal",
        include_atmosphere=True,
    )
    without_atmo = polish_cinema_prompt(
        "A wooden boat sailing across ocean waves past Mediterranean cliffs at sunset",
        visual_style="live_action_realism",
        camera_preset_id="crane_up_reveal",
        include_atmosphere=False,
    )

    pos_lower = with_atmo.polished_prompt.lower()
    neg_lower = with_atmo.suggested_negative_prompt.lower()

    assert "35mm" in pos_lower
    assert "photorealistic live-action" in pos_lower
    assert "optical depth of field" in pos_lower
    assert "golden-hour" in pos_lower
    assert "crane" in pos_lower
    assert "35mm live-action optics & framing" in with_atmo.added_cues
    assert "golden-hour natural lighting" in with_atmo.added_cues
    assert "natural water & wind physics" in with_atmo.added_cues
    assert "golden-hour atmospheric depth" in with_atmo.added_cues

    for suppressed_term in (
        "anime",
        "2d illustration",
        "cel shaded",
        "cartoon",
        "3d render",
        "cgi",
        "plastic skin",
    ):
        assert suppressed_term in neg_lower

    assert "golden-hour atmospheric depth" not in without_atmo.added_cues
    assert len(without_atmo.polished_prompt) < len(with_atmo.polished_prompt)


def test_polish_cinema_prompt_validation_and_custom_camera_slug() -> None:
    with pytest.raises(RequestValidationError):
        polish_cinema_prompt("   \t\n  ", visual_style="live_action_realism")

    with pytest.raises(RequestValidationError):
        polish_cinema_prompt("A lighthouse", visual_style="oil_painting")  # type: ignore[arg-type]

    custom_cam = polish_cinema_prompt(
        "A lighthouse in a storm",
        visual_style="live_action_realism",
        camera_preset_id="slow_spiral_rise",
    )
    assert "camera: slow_spiral_rise" in custom_cam.added_cues
    assert "controlled slow spiral rise camera movement" in custom_cam.polished_prompt.lower()


# ---------------------------------------------------------------------------
# 2. Live FastAPI ASGI Integration Tests (Director & Model Cleanup APIs)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_director_templates_api_returns_all_three_starter_templates(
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
        response = await client.get("/api/v1/director/templates")
        assert response.status_code == 200
        payload = response.json()
        presets_cache = app.state.rigslate.presets_cache

    templates = payload.get("templates")
    assert isinstance(templates, list)
    assert len(templates) == 3

    by_id = {item["template_id"]: item for item in templates}
    assert set(by_id.keys()) == {
        "dark_fantasy_dragon",
        "mediterranean_coast",
        "anime_seaside_train",
    }

    assert by_id["dark_fantasy_dragon"]["visual_style"] == "live_action_realism"
    assert by_id["dark_fantasy_dragon"]["target_duration_sec"] == 10
    assert by_id["dark_fantasy_dragon"]["preset_id"] == "dolly_push_in"

    assert by_id["mediterranean_coast"]["visual_style"] == "live_action_realism"
    assert by_id["mediterranean_coast"]["target_duration_sec"] == 30
    assert by_id["mediterranean_coast"]["preset_id"] == "crane_up_reveal"

    assert by_id["anime_seaside_train"]["visual_style"] == "anime_2d"
    assert by_id["anime_seaside_train"]["target_duration_sec"] == 10
    assert by_id["anime_seaside_train"]["preset_id"] == "truck_right"

    for template in templates:
        assert template["title"].strip() != ""
        assert template["subtitle"].strip() != ""
        assert len(template["prompt"]) >= 80
        assert template["aspect_ratio"] == "16:9"
        assert template["audio_mode"] == "mmaudio"
        assert template["preset_id"] in presets_cache


@pytest.mark.asyncio
async def test_director_polish_prompt_api_validates_and_returns_cues(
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
        empty_resp = await client.post(
            "/api/v1/director/polish-prompt",
            json={"prompt": ""},
        )
        assert empty_resp.status_code == 422

        missing_resp = await client.post(
            "/api/v1/director/polish-prompt",
            json={},
        )
        assert missing_resp.status_code == 422

        bad_style_resp = await client.post(
            "/api/v1/director/polish-prompt",
            json={"prompt": "A snowy valley", "visual_style": "watercolor_sketch"},
        )
        assert bad_style_resp.status_code == 422

        whitespace_resp = await client.post(
            "/api/v1/director/polish-prompt",
            json={"prompt": "   \t\n  "},
        )
        assert whitespace_resp.status_code == 400
        assert whitespace_resp.json()["error_code"] == "VALIDATION_ERROR"

        realism_resp = await client.post(
            "/api/v1/director/polish-prompt",
            json={
                "prompt": "A lone samurai walking down a rain-slicked neon alley",
                "visual_style": "live_action_realism",
                "camera_preset_id": "dolly_push_in",
                "include_atmosphere": True,
            },
        )
        assert realism_resp.status_code == 200
        realism_body = realism_resp.json()
        assert (
            realism_body["original_prompt"]
            == "A lone samurai walking down a rain-slicked neon alley"
        )
        assert realism_body["visual_style"] == "live_action_realism"
        assert realism_body["polished_prompt"].startswith(realism_body["original_prompt"])
        assert "35mm" in realism_body["polished_prompt"].lower()
        assert "dolly push-in" in realism_body["polished_prompt"].lower()
        assert "anime" in realism_body["suggested_negative_prompt"].lower()
        assert "cgi" in realism_body["suggested_negative_prompt"].lower()
        assert "camera: dolly_push_in" in realism_body["added_cues"]
        assert len(realism_body["added_cues"]) == 5

        raw_resp = await client.post(
            "/api/v1/director/polish-prompt",
            json={
                "prompt": "A vintage steam locomotive crossing a canyon",
                "visual_style": "custom_raw",
                "include_atmosphere": False,
            },
        )
        assert raw_resp.status_code == 200
        raw_body = raw_resp.json()
        assert raw_body["visual_style"] == "custom_raw"
        assert "anime" not in raw_body["suggested_negative_prompt"].lower()
        assert "cgi" not in raw_body["suggested_negative_prompt"].lower()
        assert "spatial depth" not in raw_body["added_cues"]
        assert len(raw_body["added_cues"]) >= 2


@pytest.mark.asyncio
async def test_models_cleanup_unused_dry_run_and_execute_enforces_protections(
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
        state = app.state.rigslate
        # Pause the background render loop so seeded queued takes stay deterministically queued.
        await state.worker.stop()

        manager = state.model_manager
        registry = manager.registry
        models_dir = manager.models_dir

        # Mock hardware defaults to tier_mid_12g; verify active starter pack membership.
        mid_pack = registry.get_starter_pack("tier_mid_12g")
        starter_installed_ids = ("wan21_vae_fp16", "wan_lightx2v_lightning_lora")
        for mid in starter_installed_ids:
            assert mid in mid_pack.model_ids

        queued_take_model_id = "realesrgan_x4plus"
        running_take_interp_id = "rife_v4"
        running_take_lora_id = "wan_cam_dolly_in_v1"
        downloading_model_id = "sdxl_turbo_fp16"
        removable_model_ids = (
            "recammaster_wan21",
            "pulid_flux_v091",
            "wan22_ti2v_5b_gguf_q4_k_m",
        )

        for optional_id in (
            queued_take_model_id,
            running_take_interp_id,
            running_take_lora_id,
            downloading_model_id,
            *removable_model_ids,
        ):
            assert optional_id not in mid_pack.model_ids

        seeded_sizes: dict[str, int] = {
            "wan21_vae_fp16": 4096,
            "wan_lightx2v_lightning_lora": 2048,
            queued_take_model_id: 3072,
            running_take_interp_id: 2560,
            running_take_lora_id: 1536,
            downloading_model_id: 5120,
            "recammaster_wan21": 8192,
            "pulid_flux_v091": 6144,
            "wan22_ti2v_5b_gguf_q4_k_m": 10240,
        }
        seeded_paths: dict[str, Path] = {}
        for model_id, byte_size in seeded_sizes.items():
            unit = f"weight:{model_id}:".encode("ascii")
            payload = (unit * (byte_size // len(unit) + 1))[:byte_size]
            assert len(payload) == byte_size
            weight_path, record = _seed_installed_model(
                models_dir=models_dir,
                registry=registry,
                model_id=model_id,
                payload=payload,
            )
            seeded_paths[model_id] = weight_path
            await state.repo.upsert_installed_model(record)

        # Create a project + shot with queued, running, and completed takes.
        project_root = isolated_config.projects_root / "cleanup_proj"
        project_root.mkdir(parents=True, exist_ok=True)
        await state.repo.create_project(
            project_id="proj_cleanup",
            name="Cleanup Test",
            slug="cleanup-test",
            root_dir=str(project_root),
        )
        await state.repo.create_shot(
            shot_id="shot_cleanup",
            project_id="proj_cleanup",
            title="Active Shot",
            prompt="A mountain stream",
            preset_id="dolly_push_in",
        )
        await state.repo.create_take(
            take_id="take_queued",
            shot_id="shot_cleanup",
            tier_profile="tier_mid_12g",
            engine_id="mock",
            seed=101,
            workflow_hash="hash_queued",
            status="queued",
            resolved_params_json=json.dumps({"upscale_2x": True}),
        )
        await state.repo.create_take(
            take_id="take_running",
            shot_id="shot_cleanup",
            tier_profile="tier_mid_12g",
            engine_id="mock",
            seed=102,
            workflow_hash="hash_running",
            status="running",
            resolved_params_json=json.dumps(
                {
                    "interpolate_fps": 60,
                    "camera_lora_model_id": running_take_lora_id,
                }
            ),
        )
        # Completed takes must not block deletion of optional weights.
        await state.repo.create_take(
            take_id="take_completed",
            shot_id="shot_cleanup",
            tier_profile="tier_mid_12g",
            engine_id="mock",
            seed=103,
            workflow_hash="hash_completed",
            status="completed",
            resolved_params_json=json.dumps({"start_frame_model_id": "pulid_flux_v091"}),
        )

        # Mark sdxl_turbo_fp16 as actively downloading in ModelManager.
        manager._inflight_ids.add(downloading_model_id)
        manager._active_downloads[downloading_model_id] = {
            "model_id": downloading_model_id,
            "bytes_done": 1024,
            "bytes_total": seeded_sizes[downloading_model_id],
            "speed_bps": 512,
            "status": "downloading",
        }

        total_initial_bytes = sum(seeded_sizes.values())
        expected_freed_bytes = sum(seeded_sizes[mid] for mid in removable_model_ids)
        expected_remaining_bytes = total_initial_bytes - expected_freed_bytes

        try:
            initial_usage_resp = await client.get("/api/v1/models/disk-usage")
            assert initial_usage_resp.status_code == 200
            initial_usage = initial_usage_resp.json()
            assert initial_usage["total_installed_bytes"] == total_initial_bytes
            assert initial_usage["installed_model_count"] == len(seeded_sizes)

            # 1) dry_run=True previews exact removable models and freed_bytes without deleting.
            dry_resp = await client.post(
                "/api/v1/models/cleanup-unused",
                json={"dry_run": True},
            )
            assert dry_resp.status_code == 200
            dry_body = dry_resp.json()
            assert dry_body["dry_run"] is True
            assert set(dry_body["deleted_model_ids"]) == set(removable_model_ids)
            assert dry_body["freed_bytes"] == expected_freed_bytes
            assert dry_body["disk_usage"]["total_installed_bytes"] == total_initial_bytes
            assert dry_body["disk_usage"]["installed_model_count"] == len(seeded_sizes)

            dry_protected = set(dry_body["protected_model_ids"])
            assert set(mid_pack.model_ids).issubset(dry_protected)
            assert {
                queued_take_model_id,
                running_take_interp_id,
                running_take_lora_id,
                downloading_model_id,
            }.issubset(dry_protected)

            for model_id, file_path in seeded_paths.items():
                assert file_path.is_file(), f"dry_run must not delete {model_id} from disk"

            # Verify explicit tier_id override protects that tier's starter pack during preview.
            low_tier_dry = await client.post(
                "/api/v1/models/cleanup-unused",
                json={"tier_id": "tier_low_8g", "dry_run": True},
            )
            assert low_tier_dry.status_code == 200
            low_tier_body = low_tier_dry.json()
            assert "wan22_ti2v_5b_gguf_q4_k_m" in low_tier_body["protected_model_ids"]
            assert "wan22_ti2v_5b_gguf_q4_k_m" not in low_tier_body["deleted_model_ids"]

            # 2) dry_run=False deletes ONLY unused optional models and preserves all protected ones.
            exec_resp = await client.post(
                "/api/v1/models/cleanup-unused",
                json={"dry_run": False},
            )
            assert exec_resp.status_code == 200
            exec_body = exec_resp.json()
            assert exec_body["dry_run"] is False
            assert set(exec_body["deleted_model_ids"]) == set(removable_model_ids)
            assert exec_body["freed_bytes"] == expected_freed_bytes
            assert exec_body["disk_usage"]["total_installed_bytes"] == expected_remaining_bytes
            assert exec_body["disk_usage"]["installed_model_count"] == (
                len(seeded_sizes) - len(removable_model_ids)
            )

            exec_protected = set(exec_body["protected_model_ids"])
            assert set(mid_pack.model_ids).issubset(exec_protected)
            assert {
                queued_take_model_id,
                running_take_interp_id,
                running_take_lora_id,
                downloading_model_id,
            }.issubset(exec_protected)

            for removed_id in removable_model_ids:
                assert not seeded_paths[removed_id].exists(), (
                    f"Unused optional model {removed_id} must be deleted from disk"
                )
                assert await state.repo.get_installed_model(removed_id) is None

            preserved_ids = (
                *starter_installed_ids,
                queued_take_model_id,
                running_take_interp_id,
                running_take_lora_id,
                downloading_model_id,
            )
            for kept_id in preserved_ids:
                assert seeded_paths[kept_id].is_file(), (
                    f"Protected model {kept_id} must remain on disk"
                )
                assert seeded_paths[kept_id].stat().st_size == seeded_sizes[kept_id]
                assert await state.repo.get_installed_model(kept_id) is not None

            # Fresh disk-usage query matches the cleanup response payload.
            after_usage_resp = await client.get("/api/v1/models/disk-usage")
            assert after_usage_resp.status_code == 200
            assert after_usage_resp.json() == exec_body["disk_usage"]

            # Second cleanup run is a clean no-op.
            noop_resp = await client.post(
                "/api/v1/models/cleanup-unused",
                json={"dry_run": False},
            )
            assert noop_resp.status_code == 200
            noop_body = noop_resp.json()
            assert noop_body["deleted_model_ids"] == []
            assert noop_body["freed_bytes"] == 0
            assert noop_body["disk_usage"]["total_installed_bytes"] == expected_remaining_bytes
        finally:
            manager._inflight_ids.discard(downloading_model_id)
            manager._active_downloads.pop(downloading_model_id, None)


# ---------------------------------------------------------------------------
# 3. Windows All-in-One Release Bundle Builder Tests
# ---------------------------------------------------------------------------


def test_build_release_bundle_creates_clean_deterministic_zip_with_web_dist(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    script_path = repo_root / "scripts" / "build_release_bundle.py"
    assert script_path.is_file(), f"Missing release builder script: {script_path}"

    fake_repo = _create_synthetic_release_repo(tmp_path, include_web_dist=True)
    out_dir_1 = tmp_path / "release_out_1"
    out_dir_2 = tmp_path / "release_out_2"
    out_dir_dry = tmp_path / "release_out_dry"

    dry_proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--repo-root",
            str(fake_repo),
            "--output-dir",
            str(out_dir_dry),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, f"dry-run failed: {dry_proc.stderr}"
    dry_summary = json.loads(dry_proc.stdout)
    assert dry_summary["dry_run"] is True
    assert dry_summary["size_bytes"] is None
    assert dry_summary["sha256"] is None
    assert not out_dir_dry.exists()

    proc_1 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--repo-root",
            str(fake_repo),
            "--output-dir",
            str(out_dir_1),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_1.returncode == 0, f"Release build failed: {proc_1.stderr}"
    summary_1 = json.loads(proc_1.stdout)

    assert summary_1["version"] == "0.2.0"
    assert summary_1["root_folder"] == "RigSlate-v0.2.0"
    assert summary_1["includes_prebuilt_web_dist"] is True
    assert summary_1["dry_run"] is False
    assert summary_1["web_dist_file_count"] == 3
    assert summary_1["excluded_count"] >= 10
    assert isinstance(summary_1["size_bytes"], int) and summary_1["size_bytes"] > 0
    assert _SHA256_HEX_RE.fullmatch(summary_1["sha256"]) is not None

    bundle_path_1 = Path(summary_1["bundle_path"])
    assert bundle_path_1.is_file()
    assert bundle_path_1.name == "rigslate-v0.2.0-windows-all-in-one.zip"
    actual_sha256 = hashlib.sha256(bundle_path_1.read_bytes()).hexdigest()
    assert actual_sha256 == summary_1["sha256"]

    with zipfile.ZipFile(bundle_path_1, "r") as archive:
        assert archive.testzip() is None
        names = archive.namelist()

        assert "RigSlate-v0.2.0/apps/web/dist/index.html" in names
        assert "RigSlate-v0.2.0/apps/web/dist/assets/index-abc123.js" in names
        assert "RigSlate-v0.2.0/apps/web/dist/assets/index-abc123.css" in names
        assert "RigSlate-v0.2.0/Start-RigSlate.bat" in names
        assert "RigSlate-v0.2.0/start-rigslate.sh" in names

        index_html = archive.read("RigSlate-v0.2.0/apps/web/dist/index.html").decode("utf-8")
        assert "RigSlate" in index_html

        for member in names:
            assert member.startswith("RigSlate-v0.2.0/"), f"Unexpected root folder: {member}"
            rel_segments = [seg.lower() for seg in member.split("/")[1:] if seg]
            assert "documentation" not in rel_segments, f"Documentation leaked into ZIP: {member}"
            assert ".git" not in rel_segments, f".git leaked into ZIP: {member}"
            assert not any(
                seg.startswith(".") and seg not in {".gitignore", ".gitattributes", ".github"}
                for seg in rel_segments
            ), f"Hidden dotfile/dotdir leaked into ZIP: {member}"
            assert not any(seg.startswith(".env") for seg in rel_segments), (
                f".env artifact leaked into ZIP: {member}"
            )
            filename = rel_segments[-1]
            assert not filename.endswith(".db"), f"SQLite .db leaked into ZIP: {member}"
            assert ".db-" not in filename, f"SQLite WAL/SHM leaked into ZIP: {member}"
            assert ".sqlite" not in filename, f"SQLite file leaked into ZIP: {member}"

    # Shift mtimes on source files and rebuild to confirm deterministic SHA-256 reproducibility.
    for target in (
        fake_repo / "README.md",
        fake_repo / "apps" / "web" / "dist" / "index.html",
    ):
        os.utime(target, (1_700_000_000, 1_700_000_000))

    proc_2 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--repo-root",
            str(fake_repo),
            "--output-dir",
            str(out_dir_2),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_2.returncode == 0, f"Second release build failed: {proc_2.stderr}"
    summary_2 = json.loads(proc_2.stdout)
    bundle_path_2 = Path(summary_2["bundle_path"])

    assert summary_2["sha256"] == summary_1["sha256"]
    assert bundle_path_2.read_bytes() == bundle_path_1.read_bytes()


def test_build_release_bundle_fails_cleanly_when_web_dist_index_missing(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    script_path = repo_root / "scripts" / "build_release_bundle.py"
    fake_repo = _create_synthetic_release_repo(tmp_path, include_web_dist=False)
    out_dir = tmp_path / "release_out_missing"

    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--repo-root",
            str(fake_repo),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert completed.stdout.strip() == ""
    assert "ERROR:" in completed.stderr
    assert "index.html" in completed.stderr
    assert "pnpm --dir apps/web build" in completed.stderr
    assert not list(out_dir.glob("*.zip")) if out_dir.exists() else True


def test_build_release_bundle_fails_cleanly_when_web_dist_assets_empty(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    script_path = repo_root / "scripts" / "build_release_bundle.py"
    fake_repo = _create_synthetic_release_repo(tmp_path, include_web_dist=False)
    dist_dir = fake_repo / "apps" / "web" / "dist"
    (dist_dir / "assets").mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<!doctype html><html></html>", encoding="utf-8")
    out_dir = tmp_path / "release_out_empty_assets"

    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--repo-root",
            str(fake_repo),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "ERROR:" in completed.stderr
    assert "assets" in completed.stderr.lower()
    assert not list(out_dir.glob("*.zip")) if out_dir.exists() else True


# ---------------------------------------------------------------------------
# 4. Start-RigSlate.bat Contract Test
# ---------------------------------------------------------------------------


def test_start_rigslate_bat_shortcut_and_local_first_help_without_colab_promotion(
    repo_root: Path,
) -> None:
    bat_path = repo_root / "Start-RigSlate.bat"
    assert bat_path.is_file(), f"Missing Windows launcher: {bat_path}"

    bat_text = bat_path.read_text(encoding="utf-8")
    bat_lower = bat_text.lower()

    # Zero Colab / tunnel bridge promotion anywhere in the Windows launcher.
    for forbidden_term in ("colab", "ngrok", "trycloudflare", "cloudflare tunnel"):
        assert forbidden_term not in bat_lower, (
            f"Start-RigSlate.bat must not promote '{forbidden_term}'"
        )

    # --create-shortcut flag parsing, dispatch, and Windows Desktop .lnk helper.
    assert re.search(r'"!ARG1!"=="--create-shortcut"', bat_text, re.IGNORECASE) is not None
    assert 'if "!CREATE_SHORTCUT!"=="1" goto create_shortcut' in bat_text
    assert ":create_shortcut" in bat_text
    assert "RigSlate Studio.lnk" in bat_text
    assert "WScript.Shell" in bat_text
    assert "CreateShortcut" in bat_text

    # Local-PC-first help copy: --remote-url framed as an advanced option.
    help_start = bat_text.find(":show_help")
    help_end = bat_text.find(":args_done")
    assert help_start != -1 and help_end != -1 and help_start < help_end
    help_section = bat_text[help_start:help_end]

    assert "--create-shortcut" in help_section
    assert "Desktop shortcut" in help_section
    assert "--comfyui" in help_section
    assert "local ComfyUI" in help_section
    assert re.search(
        r"--remote-url[^\r\n]*Advanced:[^\r\n]*remote ComfyUI endpoint URL",
        help_section,
        re.IGNORECASE,
    ) is not None

    # On Windows hosts, execute Start-RigSlate.bat --help directly to verify live CLI output.
    if os.name == "nt":
        help_proc = subprocess.run(
            ["cmd.exe", "/c", str(bat_path), "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert help_proc.returncode == 0, f"Start-RigSlate.bat --help failed: {help_proc.stderr}"
        stdout_text = help_proc.stdout
        assert "--create-shortcut" in stdout_text
        assert "Desktop shortcut" in stdout_text
        assert re.search(
            r"--remote-url[^\r\n]*Advanced:[^\r\n]*remote ComfyUI endpoint URL",
            stdout_text,
            re.IGNORECASE,
        ) is not None
        assert "colab" not in stdout_text.lower()
        assert "ngrok" not in stdout_text.lower()
