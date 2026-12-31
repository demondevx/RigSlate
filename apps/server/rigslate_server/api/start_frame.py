"""Start-frame text-to-image generation endpoint with character reference binding."""

from __future__ import annotations

import asyncio
import logging
import random
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, status

from rigslate_server.api.deps import AppState, format_asset_out, format_shot_out, get_state
from rigslate_server.api.system import resolve_active_tier
from rigslate_server.errors import RequestValidationError, ResourceNotFoundError
from rigslate_server.media.ffmpeg import compute_sha256, probe_media, write_sidecar_json
from rigslate_server.schemas import StartFrameGenerateOut, StartFrameGenerateRequest
from rigslate_server.security import assert_within_root

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/projects", tags=["start_frame"])

_MAX_CHARACTER_REFS = 3
_MAX_SEED_INCLUSIVE = 2**31 - 1
_SYSTEM_RANDOM = random.SystemRandom()


def _resolve_root_sync(raw_project_root: str) -> Path:
    return Path(raw_project_root).resolve()


def _resolve_contained_file_sync(project_root: Path, rel_path: str) -> tuple[Path, bool]:
    resolved = assert_within_root(project_root / rel_path, project_root)
    return resolved, resolved.is_file()


def _resolve_output_and_sidecar_sync(project_root: Path, raw_output: Path) -> tuple[Path, Path]:
    output_path = assert_within_root(raw_output, project_root)
    sidecar_path = assert_within_root(output_path.with_suffix(".json"), project_root)
    return output_path, sidecar_path


def _stat_size_sync(path: Path) -> int:
    return path.stat().st_size


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Failed to remove uncommitted start-frame file", extra={"path": str(path)})


def _optional_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _optional_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


@router.post(
    "/{project_id}/start-frame/generate",
    response_model=StartFrameGenerateOut,
    status_code=status.HTTP_201_CREATED,
)
async def generate_start_frame(
    project_id: str,
    payload: StartFrameGenerateRequest,
    state: AppState = Depends(get_state),
) -> StartFrameGenerateOut:
    project = await state.repo.get_project(project_id)

    prompt = payload.prompt.strip()
    if not prompt:
        raise RequestValidationError("Start-frame prompt must not be blank.")

    if payload.shot_id is not None:
        await state.repo.get_shot(payload.shot_id, project_id=project_id)

    deduped_ref_ids = list(dict.fromkeys(payload.character_ref_asset_ids))
    if len(deduped_ref_ids) > _MAX_CHARACTER_REFS:
        raise RequestValidationError(
            f"At most {_MAX_CHARACTER_REFS} character reference assets may be provided."
        )

    project_root = await asyncio.to_thread(_resolve_root_sync, str(project["root_dir"]))
    ref_paths: list[Path] = []
    for ref_id in deduped_ref_ids:
        ref_asset = await state.repo.get_asset(ref_id, project_id=project_id)
        if str(ref_asset["kind"]) != "character_ref":
            raise RequestValidationError(
                f"Asset '{ref_id}' has kind '{ref_asset['kind']}', expected 'character_ref'."
            )
        ref_path, exists = await asyncio.to_thread(
            _resolve_contained_file_sync,
            project_root,
            str(ref_asset["rel_path"]),
        )
        if not exists:
            raise ResourceNotFoundError(
                f"Character reference asset '{ref_id}' file was not found on disk."
            )
        ref_paths.append(ref_path)

    tier = (
        payload.tier_override
        if payload.tier_override is not None
        else await resolve_active_tier(state)
    )
    seed = (
        payload.seed if payload.seed is not None else _SYSTEM_RANDOM.randint(0, _MAX_SEED_INCLUSIVE)
    )

    gen = await state.worker.execute_start_frame_generation(
        project=project,
        prompt=prompt,
        negative_prompt=payload.negative_prompt,
        aspect_ratio=payload.aspect_ratio,
        tier=tier,
        seed=seed,
        character_ref_paths=ref_paths,
        identity_weight=payload.identity_weight,
        model_preference=payload.model_preference,
        visual_style=payload.visual_style,
        subtle_film_grain=payload.subtle_film_grain,
        simulate_oom=payload.simulate_oom,
    )

    asset_id = str(gen["asset_id"])
    rel_path = str(gen["rel_path"])
    model_used = str(gen["model_used"])
    workflow_hash = str(gen["workflow_hash"])
    evicted_previous_models = bool(gen["evicted_previous_models"])

    output_path, sidecar_path = await asyncio.to_thread(
        _resolve_output_and_sidecar_sync,
        project_root,
        Path(gen["output_path"]),
    )

    try:
        probe = await probe_media(output_path)
        sha256_hex = await compute_sha256(output_path)
        file_size_bytes = await asyncio.to_thread(_stat_size_sync, output_path)

        sidecar_payload: dict[str, Any] = {
            "asset_id": asset_id,
            "project_id": project_id,
            "shot_id": payload.shot_id,
            "rel_path": rel_path,
            "sha256": sha256_hex,
            "file_size_bytes": file_size_bytes,
            "width": _optional_int(probe.get("width")),
            "height": _optional_int(probe.get("height")),
            "aspect_ratio": payload.aspect_ratio,
            "model_used": model_used,
            "tier_profile": tier,
            "seed": seed,
            "workflow_hash": workflow_hash,
            "prompt": prompt,
            "negative_prompt": payload.negative_prompt,
            "visual_style": payload.visual_style,
            "subtle_film_grain": payload.subtle_film_grain,
            "character_ref_asset_ids": deduped_ref_ids,
            "identity_weight": payload.identity_weight,
        }
        await write_sidecar_json(sidecar_path, sidecar_payload)

        asset_row = await state.repo.create_asset(
            asset_id=asset_id,
            project_id=project_id,
            kind="start_frame",
            rel_path=rel_path,
            sha256=sha256_hex,
            width=_optional_int(probe.get("width")),
            height=_optional_int(probe.get("height")),
            duration_ms=_optional_int(probe.get("duration_ms")),
            fps=_optional_float(probe.get("fps")),
            file_size_bytes=file_size_bytes,
        )
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, sidecar_path)
        await asyncio.to_thread(_unlink_quietly, output_path)
        raise

    if payload.shot_id is not None:
        shot_updates: dict[str, Any] = {"start_frame_asset_id": asset_id}
        if deduped_ref_ids:
            current_shot = await state.repo.get_shot(payload.shot_id, project_id=project_id)
            shot_out = format_shot_out(current_shot)
            updated_params = shot_out.params.model_copy(
                update={"character_ref_asset_ids": deduped_ref_ids}
            )
            shot_updates["params_json"] = updated_params.model_dump_json()
        await state.repo.update_shot(payload.shot_id, shot_updates)

    return StartFrameGenerateOut(
        asset=format_asset_out(asset_row),
        shot_id=payload.shot_id,
        model_used=model_used,
        tier_profile=tier,
        seed=seed,
        workflow_hash=workflow_hash,
        character_ref_count=len(ref_paths),
        evicted_previous_models=evicted_previous_models,
        visual_style=payload.visual_style,
        subtle_film_grain=payload.subtle_film_grain,
    )
