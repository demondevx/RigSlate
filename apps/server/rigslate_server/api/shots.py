"""Shot CRUD, take listing, and render enqueue endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel

from rigslate_server.api.deps import (
    AppState,
    format_asset_out,
    format_shot_out,
    format_take_out,
    get_state,
)
from rigslate_server.api.system import resolve_active_tier
from rigslate_server.errors import (
    ConflictError,
    InvalidPresetError,
    RequestValidationError,
    ResourceNotFoundError,
)
from rigslate_server.media.ffmpeg import (
    compute_sha256,
    export_png_sequence,
    extract_last_frame_png,
    match_frame_color_lab_async,
)
from rigslate_server.queue.worker import build_continuation_title
from rigslate_server.schemas import (
    BatchRenderOut,
    BatchRenderRequest,
    BatchRenderSkippedShot,
    HardwareTierId,
    RenderRequest,
    ShotCreate,
    ShotOut,
    ShotParams,
    ShotUpdate,
    TakeExtendOut,
    TakeExtendRequest,
    TakeOut,
)
from rigslate_server.security import assert_within_root, sanitize_filename

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["shots"])


class TakeExportRequest(BaseModel):
    format: str = "mp4"


class TakeExportOut(BaseModel):
    take_id: str
    format: str
    rel_path: str
    download_url: str
    file_size_bytes: int


MAX_BATCH_RENDER_CLIPS = 100
MAX_AUTO_EXTEND_COUNT = 36
ANCHOR_DRIFT_MATCH_STRENGTH = 0.65
_MAX_SEED_EXCLUSIVE = 2**31 - 1
_LTX_BACKEND = "ltx_i2v"
_RECAMMASTER_BACKEND = "recammaster_v2v"
_WAN22_S2V_BACKEND = "wan22_s2v"
_TRAJECTORY_BACKENDS: frozenset[str] = frozenset({"uni3c_3dcam", "recammaster_v2v"})
_IMAGE_FRAME_ASSET_KINDS: frozenset[str] = frozenset({"start_frame", "character_ref"})
_DIALOGUE_AUDIO_ASSET_KINDS: frozenset[str] = frozenset({"voiceover", "music"})
_EXTRA_OVERRIDE_KEYS: tuple[str, ...] = (
    "engine_backend",
    "visual_style",
    "subtle_film_grain",
    "audio_mode",
    "audio_prompt",
    "audio_negative_prompt",
    "audio_steps",
    "audio_cfg",
    "auto_extend_count",
    "enable_audio",
    "upscale_2x",
    "interpolate_fps",
    "crop_box",
    "camera_trajectory",
    "source_video_asset_id",
    "character_ref_asset_ids",
    "dialogue_audio_asset_id",
)


def _resolve_root_sync(raw_project_root: str) -> Path:
    return Path(raw_project_root).resolve()


def _resolve_contained_file_sync(project_root: Path, rel_path: str) -> tuple[Path, bool]:
    resolved = assert_within_root(project_root / rel_path, project_root)
    return resolved, resolved.is_file()


def _prepare_frame_path_sync(project_root: Path, rel_path: str) -> Path:
    dest_path = assert_within_root(project_root / rel_path, project_root)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    return dest_path


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Failed to remove uncommitted extracted frame", extra={"path": str(path)})


def _stat_size_sync(path: Path) -> int:
    return path.stat().st_size


def _shot_to_out(row: dict[str, Any]) -> ShotOut:
    shot_out = format_shot_out(row)
    updates: dict[str, Any] = {}
    raw_anchor = row.get("anchor_frame_asset_id")
    anchor_frame_asset_id = (
        str(raw_anchor).strip() if isinstance(raw_anchor, str) and raw_anchor.strip() else None
    )
    if shot_out.anchor_frame_asset_id != anchor_frame_asset_id:
        updates["anchor_frame_asset_id"] = anchor_frame_asset_id
    raw_end = row.get("end_frame_asset_id")
    end_frame_asset_id = (
        str(raw_end).strip() if isinstance(raw_end, str) and raw_end.strip() else None
    )
    if shot_out.end_frame_asset_id != end_frame_asset_id:
        updates["end_frame_asset_id"] = end_frame_asset_id
    if updates:
        return shot_out.model_copy(update=updates)
    return shot_out


async def _validate_end_frame_asset(
    state: AppState,
    end_frame_asset_id: str,
    project_id: str,
) -> dict[str, Any]:
    cleaned_id = end_frame_asset_id.strip()
    if not cleaned_id:
        raise RequestValidationError("End frame asset ID must not be blank.")
    asset = await state.repo.get_asset(cleaned_id, project_id=project_id)
    actual_kind = str(asset.get("kind"))
    if actual_kind not in _IMAGE_FRAME_ASSET_KINDS:
        raise RequestValidationError(
            f"Asset '{cleaned_id}' has kind '{actual_kind}', expected an image asset "
            "('start_frame' or 'character_ref') for end_frame_asset_id."
        )
    return asset


async def _validate_dialogue_audio_asset(
    state: AppState,
    dialogue_audio_asset_id: str,
    project_id: str,
) -> dict[str, Any]:
    cleaned_id = dialogue_audio_asset_id.strip()
    if not cleaned_id:
        raise RequestValidationError("Speech-to-Video dialogue audio asset ID must not be blank.")
    asset = await state.repo.get_asset(cleaned_id, project_id=project_id)
    actual_kind = str(asset.get("kind"))
    if actual_kind not in _DIALOGUE_AUDIO_ASSET_KINDS:
        raise RequestValidationError(
            f"Asset '{cleaned_id}' has kind '{actual_kind}', expected 'voiceover' or 'music' "
            "for dialogue_audio_asset_id."
        )
    return asset


async def _validate_source_video_asset(
    state: AppState,
    source_video_asset_id: str,
    project_id: str,
) -> dict[str, Any]:
    cleaned_id = source_video_asset_id.strip()
    if not cleaned_id:
        raise RequestValidationError(
            "Re-Camera mode requires a source video clip uploaded to the project."
        )
    source_video_asset = await state.repo.get_asset(cleaned_id, project_id=project_id)
    if str(source_video_asset["kind"]) != "source_video":
        raise RequestValidationError(
            f"Asset '{cleaned_id}' has kind '{source_video_asset['kind']}', "
            "expected 'source_video'."
        )
    return source_video_asset


@router.get("/projects/{project_id}/shots", response_model=list[ShotOut])
async def list_project_shots(
    project_id: str,
    state: AppState = Depends(get_state),
) -> list[ShotOut]:
    await state.repo.get_project(project_id)
    rows = await state.repo.list_shots(project_id)
    return [_shot_to_out(row) for row in rows]


async def _validate_character_ref_assets(
    state: AppState,
    ref_ids: list[str],
    project_id: str,
) -> list[str]:
    validated: list[str] = []
    seen: set[str] = set()
    for raw_id in ref_ids:
        cleaned = raw_id.strip()
        if not cleaned or cleaned in seen:
            continue
        asset = await state.repo.get_asset(cleaned, project_id=project_id)
        if str(asset.get("kind")) != "character_ref":
            raise RequestValidationError(
                f"Asset '{cleaned}' is not a character reference portrait."
            )
        seen.add(cleaned)
        validated.append(cleaned)
    return validated


@router.post(
    "/projects/{project_id}/shots",
    response_model=ShotOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_shot(
    project_id: str,
    payload: ShotCreate,
    state: AppState = Depends(get_state),
) -> ShotOut:
    cleaned_title = payload.title.strip()
    if not cleaned_title:
        raise RequestValidationError("Shot title must not be blank.")

    await state.repo.get_project(project_id)

    if payload.preset_id not in state.presets_cache:
        raise InvalidPresetError(f"Camera preset '{payload.preset_id}' was not found in registry.")

    if payload.start_frame_asset_id is not None:
        await state.repo.get_asset(payload.start_frame_asset_id, project_id=project_id)

    resolved_end_frame_asset_id: str | None = None
    if payload.end_frame_asset_id is not None:
        end_frame_asset = await _validate_end_frame_asset(
            state,
            payload.end_frame_asset_id,
            project_id,
        )
        resolved_end_frame_asset_id = str(end_frame_asset["id"])

    params_to_save = payload.params
    if params_to_save.source_video_asset_id is not None:
        source_video_asset = await _validate_source_video_asset(
            state,
            params_to_save.source_video_asset_id,
            project_id,
        )
        cleaned_source_id = str(source_video_asset["id"])
        if cleaned_source_id != params_to_save.source_video_asset_id:
            params_to_save = params_to_save.model_copy(
                update={"source_video_asset_id": cleaned_source_id}
            )
    if params_to_save.dialogue_audio_asset_id is not None:
        dialogue_audio_asset = await _validate_dialogue_audio_asset(
            state,
            params_to_save.dialogue_audio_asset_id,
            project_id,
        )
        cleaned_dialogue_id = str(dialogue_audio_asset["id"])
        if cleaned_dialogue_id != params_to_save.dialogue_audio_asset_id:
            params_to_save = params_to_save.model_copy(
                update={"dialogue_audio_asset_id": cleaned_dialogue_id}
            )
    if params_to_save.character_ref_asset_ids:
        validated_refs = await _validate_character_ref_assets(
            state,
            params_to_save.character_ref_asset_ids,
            project_id,
        )
        params_to_save = params_to_save.model_copy(
            update={"character_ref_asset_ids": validated_refs}
        )

    shot_id = f"shot_{uuid.uuid4().hex[:12]}"
    row = await state.repo.create_shot(
        shot_id=shot_id,
        project_id=project_id,
        title=cleaned_title,
        start_frame_asset_id=payload.start_frame_asset_id,
        end_frame_asset_id=resolved_end_frame_asset_id,
        prompt=payload.prompt,
        negative_prompt=payload.negative_prompt,
        preset_id=payload.preset_id,
        params_json=params_to_save.model_dump_json(),
    )
    return _shot_to_out(row)


@router.get("/shots/{shot_id}", response_model=ShotOut)
async def get_shot(
    shot_id: str,
    state: AppState = Depends(get_state),
) -> ShotOut:
    row = await state.repo.get_shot(shot_id)
    return _shot_to_out(row)


@router.patch("/shots/{shot_id}", response_model=ShotOut)
async def update_shot(
    shot_id: str,
    payload: ShotUpdate,
    state: AppState = Depends(get_state),
) -> ShotOut:
    fields_set = payload.model_fields_set
    updates: dict[str, Any] = {}
    existing_shot: dict[str, Any] | None = None

    if "title" in fields_set:
        if payload.title is None or not payload.title.strip():
            raise RequestValidationError("Shot title must not be blank.")
        updates["title"] = payload.title.strip()

    if "sort_order" in fields_set and payload.sort_order is not None:
        updates["sort_order"] = payload.sort_order

    if "start_frame_asset_id" in fields_set:
        updates["start_frame_asset_id"] = payload.start_frame_asset_id

    if payload.clear_end_frame:
        updates["end_frame_asset_id"] = None
    elif "end_frame_asset_id" in fields_set:
        if payload.end_frame_asset_id is None:
            updates["end_frame_asset_id"] = None
        else:
            existing_shot = await state.repo.get_shot(shot_id)
            end_frame_asset = await _validate_end_frame_asset(
                state,
                payload.end_frame_asset_id,
                str(existing_shot["project_id"]),
            )
            updates["end_frame_asset_id"] = str(end_frame_asset["id"])

    if "hero_take_id" in fields_set:
        updates["hero_take_id"] = payload.hero_take_id

    if "prompt" in fields_set and payload.prompt is not None:
        updates["prompt"] = payload.prompt

    if "negative_prompt" in fields_set and payload.negative_prompt is not None:
        updates["negative_prompt"] = payload.negative_prompt

    if "preset_id" in fields_set:
        if payload.preset_id is None or payload.preset_id not in state.presets_cache:
            raise InvalidPresetError(
                f"Camera preset '{payload.preset_id}' was not found in registry."
            )
        updates["preset_id"] = payload.preset_id

    if "params" in fields_set and payload.params is not None:
        params_to_save = payload.params
        if params_to_save.source_video_asset_id is not None:
            if existing_shot is None:
                existing_shot = await state.repo.get_shot(shot_id)
            source_video_asset = await _validate_source_video_asset(
                state,
                params_to_save.source_video_asset_id,
                str(existing_shot["project_id"]),
            )
            cleaned_source_id = str(source_video_asset["id"])
            if cleaned_source_id != params_to_save.source_video_asset_id:
                params_to_save = params_to_save.model_copy(
                    update={"source_video_asset_id": cleaned_source_id}
                )
        if params_to_save.dialogue_audio_asset_id is not None:
            if existing_shot is None:
                existing_shot = await state.repo.get_shot(shot_id)
            dialogue_audio_asset = await _validate_dialogue_audio_asset(
                state,
                params_to_save.dialogue_audio_asset_id,
                str(existing_shot["project_id"]),
            )
            cleaned_dialogue_id = str(dialogue_audio_asset["id"])
            if cleaned_dialogue_id != params_to_save.dialogue_audio_asset_id:
                params_to_save = params_to_save.model_copy(
                    update={"dialogue_audio_asset_id": cleaned_dialogue_id}
                )
        if params_to_save.character_ref_asset_ids:
            if existing_shot is None:
                existing_shot = await state.repo.get_shot(shot_id)
            validated_refs = await _validate_character_ref_assets(
                state,
                params_to_save.character_ref_asset_ids,
                str(existing_shot["project_id"]),
            )
            params_to_save = params_to_save.model_copy(
                update={"character_ref_asset_ids": validated_refs}
            )
        updates["params_json"] = params_to_save.model_dump_json()

    row = await state.repo.update_shot(shot_id, updates)
    return _shot_to_out(row)


@router.delete("/shots/{shot_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_shot(
    shot_id: str,
    state: AppState = Depends(get_state),
) -> Response:
    await state.repo.delete_shot(shot_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/shots/{shot_id}/takes", response_model=list[TakeOut])
async def list_shot_takes(
    shot_id: str,
    state: AppState = Depends(get_state),
) -> list[TakeOut]:
    shot = await state.repo.get_shot(shot_id)
    rows = await state.repo.list_takes_for_shot(shot_id)
    project_id = str(shot["project_id"])
    return [format_take_out(row, project_id=project_id) for row in rows]


async def _enqueue_shot_take(
    state: AppState,
    *,
    shot_row: dict[str, Any],
    seed: int | None = None,
    tier_override: HardwareTierId | None = None,
    params_override: ShotParams | None = None,
    auto_extend_count: int | None = None,
    chain_group_id: str | None = None,
    chain_index: int = 0,
    resolved_tier: HardwareTierId | None = None,
    drift_correction: dict[str, float] | None = None,
) -> TakeOut:
    shot = _shot_to_out(shot_row)

    preset = state.presets_cache.get(shot.preset_id)
    if preset is None:
        raise InvalidPresetError(f"Camera preset '{shot.preset_id}' was not found in registry.")

    if params_override is not None:
        override_updates = params_override.model_dump(exclude_unset=True)
        if "audio_mode" in override_updates and "enable_audio" not in override_updates:
            override_updates["enable_audio"] = override_updates["audio_mode"] != "off"
        elif (
            "enable_audio" in override_updates
            and "audio_mode" not in override_updates
            and not override_updates["enable_audio"]
        ):
            override_updates["audio_mode"] = "off"
        effective_params = shot.params.model_copy(update=override_updates)
    else:
        effective_params = shot.params

    if seed is not None:
        resolved_seed = seed
    elif effective_params.seed is not None:
        resolved_seed = effective_params.seed
    else:
        resolved_seed = secrets.randbelow(_MAX_SEED_EXCLUSIVE)

    if tier_override is not None:
        tier_profile = tier_override
    elif resolved_tier is not None:
        tier_profile = resolved_tier
    else:
        tier_profile = await resolve_active_tier(state)

    raw_auto_extend = (
        auto_extend_count if auto_extend_count is not None else effective_params.auto_extend_count
    )
    effective_auto_extend = max(0, min(MAX_AUTO_EXTEND_COUNT, raw_auto_extend))
    if effective_auto_extend != effective_params.auto_extend_count:
        effective_params = effective_params.model_copy(
            update={"auto_extend_count": effective_auto_extend}
        )

    effective_chain_group_id = chain_group_id
    effective_chain_index = chain_index
    if effective_auto_extend > 0 and effective_chain_group_id is None:
        effective_chain_group_id = f"chain_{uuid.uuid4().hex[:10]}"
        effective_chain_index = 0

    engine_backend = effective_params.engine_backend
    effective_audio_mode = effective_params.audio_mode
    if effective_audio_mode == "off" and effective_params.enable_audio:
        effective_audio_mode = "ltx_native" if engine_backend == _LTX_BACKEND else "mmaudio"
    if effective_audio_mode == "ltx_native" and engine_backend != _LTX_BACKEND:
        raise RequestValidationError("LTX native audio mode requires the ltx_i2v engine backend.")
    effective_enable_audio = effective_audio_mode != "off"
    if (
        effective_audio_mode != effective_params.audio_mode
        or effective_enable_audio != effective_params.enable_audio
    ):
        effective_params = effective_params.model_copy(
            update={
                "audio_mode": effective_audio_mode,
                "enable_audio": effective_enable_audio,
            }
        )

    source_video_asset_id = effective_params.source_video_asset_id
    source_video_filename: str | None = None
    start_frame_name: str | None = None
    end_frame_name: str | None = None
    dialogue_audio_asset_id = effective_params.dialogue_audio_asset_id
    dialogue_audio_name: str | None = None

    if engine_backend == _RECAMMASTER_BACKEND:
        if source_video_asset_id is None or not source_video_asset_id.strip():
            raise RequestValidationError(
                "Re-Camera mode requires a source video clip uploaded to the project."
            )
        source_video_asset = await _validate_source_video_asset(
            state,
            source_video_asset_id,
            shot.project_id,
        )
        source_video_asset_id = str(source_video_asset["id"])
        project = await state.repo.get_project(shot.project_id)
        project_root = Path(str(project["root_dir"]))
        source_video_path = await asyncio.to_thread(
            assert_within_root,
            project_root / str(source_video_asset["rel_path"]),
            project_root,
        )
        source_video_filename = source_video_path.name
    else:
        if engine_backend == _WAN22_S2V_BACKEND:
            if shot.start_frame_asset_id is None or not shot.start_frame_asset_id.strip():
                raise RequestValidationError(
                    "Wan 2.2 Speech-to-Video requires a start frame portrait image on the shot."
                )
            if dialogue_audio_asset_id is None or not dialogue_audio_asset_id.strip():
                raise RequestValidationError(
                    "Wan 2.2 Speech-to-Video requires a dialogue audio asset "
                    "(voiceover or music) in params.dialogue_audio_asset_id."
                )
        if source_video_asset_id is not None:
            source_video_asset = await _validate_source_video_asset(
                state,
                source_video_asset_id,
                shot.project_id,
            )
            source_video_asset_id = str(source_video_asset["id"])
        if shot.start_frame_asset_id is not None:
            start_asset = await state.repo.get_asset(
                shot.start_frame_asset_id,
                project_id=shot.project_id,
            )
            start_frame_name = Path(str(start_asset["rel_path"])).name
        if shot.end_frame_asset_id is not None:
            end_asset = await _validate_end_frame_asset(
                state,
                shot.end_frame_asset_id,
                shot.project_id,
            )
            end_frame_name = Path(str(end_asset["rel_path"])).name

    if dialogue_audio_asset_id is not None:
        dialogue_asset = await _validate_dialogue_audio_asset(
            state,
            dialogue_audio_asset_id,
            shot.project_id,
        )
        dialogue_audio_asset_id = str(dialogue_asset["id"])
        dialogue_audio_name = Path(str(dialogue_asset["rel_path"])).name

    if source_video_asset_id != effective_params.source_video_asset_id:
        effective_params = effective_params.model_copy(
            update={"source_video_asset_id": source_video_asset_id}
        )

    if dialogue_audio_asset_id != effective_params.dialogue_audio_asset_id:
        effective_params = effective_params.model_copy(
            update={"dialogue_audio_asset_id": dialogue_audio_asset_id}
        )

    if effective_params.character_ref_asset_ids:
        validated_char_refs = await _validate_character_ref_assets(
            state,
            effective_params.character_ref_asset_ids,
            shot.project_id,
        )
        effective_params = effective_params.model_copy(
            update={"character_ref_asset_ids": validated_char_refs}
        )

    effective_params_dict = effective_params.model_dump()
    stage1_params_dict = {
        **effective_params_dict,
        "audio_mode": effective_audio_mode,
        "enable_audio": effective_audio_mode == "ltx_native",
    }
    effective_shot = {**shot_row, "params": stage1_params_dict}
    compiled = state.compiler.compile_i2v(
        shot=effective_shot,
        preset=preset,
        tier=tier_profile,
        seed=resolved_seed,
        start_frame_name=start_frame_name,
        source_video_filename=source_video_filename,
        end_frame_name=end_frame_name,
        dialogue_audio_name=dialogue_audio_name,
    )
    workflow_hash = compiled.workflow_hash
    resolved_params = dict(compiled.resolved_params)
    resolved_params.setdefault("motion_intensity", effective_params.motion_intensity)
    resolved_params.setdefault("engine_backend", engine_backend)
    resolved_params["audio_mode"] = effective_audio_mode
    resolved_params["audio_prompt"] = effective_params.audio_prompt
    resolved_params["audio_negative_prompt"] = effective_params.audio_negative_prompt
    resolved_params["audio_steps"] = effective_params.audio_steps
    resolved_params["audio_cfg"] = effective_params.audio_cfg
    resolved_params["auto_extend_count"] = effective_auto_extend
    if effective_auto_extend > 0:
        resolved_params["chain_remaining"] = effective_auto_extend
    if drift_correction is not None:
        resolved_params["drift_correction"] = dict(drift_correction)
    resolved_params["enable_audio"] = effective_enable_audio
    resolved_params.setdefault("upscale_2x", effective_params.upscale_2x)
    resolved_params.setdefault("interpolate_fps", effective_params.interpolate_fps)
    resolved_params.setdefault("visual_style", effective_params.visual_style)
    resolved_params.setdefault("subtle_film_grain", effective_params.subtle_film_grain)
    if engine_backend in _TRAJECTORY_BACKENDS and resolved_params.get("trajectory_frames") is None:
        resolved_params["trajectory_frames"] = int(resolved_params.get("frame_count", 0))
    if engine_backend == _RECAMMASTER_BACKEND and source_video_asset_id is not None:
        resolved_params["source_video_asset_id"] = source_video_asset_id
        if source_video_filename is not None:
            resolved_params.setdefault("source_video_filename", source_video_filename)
    if shot.end_frame_asset_id is not None:
        resolved_params.setdefault("end_frame_asset_id", shot.end_frame_asset_id)
        if end_frame_name is not None:
            resolved_params.setdefault("end_frame_name", end_frame_name)
    if dialogue_audio_asset_id is not None:
        resolved_params.setdefault("dialogue_audio_asset_id", dialogue_audio_asset_id)
        if dialogue_audio_name is not None:
            resolved_params.setdefault("dialogue_audio_name", dialogue_audio_name)
    if params_override is not None:
        for key in _EXTRA_OVERRIDE_KEYS:
            resolved_params.setdefault(key, effective_params_dict.get(key))

    take_id = f"take_{uuid.uuid4().hex[:12]}"
    take_row = await state.repo.create_take(
        take_id=take_id,
        shot_id=shot.id,
        tier_profile=tier_profile,
        engine_id=state.adapter.engine_id,
        seed=resolved_seed,
        workflow_hash=workflow_hash,
        resolved_params_json=json.dumps(resolved_params),
        status="queued",
        chain_group_id=effective_chain_group_id,
        chain_index=effective_chain_index,
    )

    # Emit queued state before waking the worker so subscribers observe monotonic transitions.
    await state.hub.broadcast(
        "job.state_changed",
        {"take_id": take_id, "status": "queued"},
    )
    return format_take_out(take_row, project_id=shot.project_id)


@router.post(
    "/shots/{shot_id}/render",
    response_model=TakeOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def render_shot(
    shot_id: str,
    payload: RenderRequest | None = None,
    state: AppState = Depends(get_state),
) -> TakeOut:
    req = payload or RenderRequest()
    shot_row = await state.repo.get_shot(shot_id)
    take_out = await _enqueue_shot_take(
        state,
        shot_row=shot_row,
        seed=req.seed,
        tier_override=req.tier_override,
        params_override=req.params_override,
        auto_extend_count=req.auto_extend_count,
    )
    state.worker.notify()
    return take_out


@router.post(
    "/takes/{take_id}/extend",
    response_model=TakeExtendOut,
    status_code=status.HTTP_201_CREATED,
)
async def extend_take(
    take_id: str,
    payload: TakeExtendRequest | None = None,
    state: AppState = Depends(get_state),
) -> TakeExtendOut:
    req = payload or TakeExtendRequest()
    take = await state.repo.get_take(take_id)
    resolved_take_id = str(take["id"])
    if str(take["status"]) != "completed" or not take.get("asset_id"):
        raise ConflictError("Only completed takes with rendered video can be extended.")

    parent_shot_row = await state.repo.get_shot(str(take["shot_id"]))
    parent_shot = _shot_to_out(parent_shot_row)
    raw_anchor_id = parent_shot_row.get("anchor_frame_asset_id") or parent_shot_row.get(
        "start_frame_asset_id"
    )
    anchor_frame_asset_id = (
        str(raw_anchor_id).strip()
        if isinstance(raw_anchor_id, str) and raw_anchor_id.strip()
        else None
    )
    project_id = parent_shot.project_id
    project = await state.repo.get_project(project_id)
    asset = await state.repo.get_asset(str(take["asset_id"]), project_id=project_id)

    project_root = await asyncio.to_thread(_resolve_root_sync, str(project["root_dir"]))
    video_path, video_exists = await asyncio.to_thread(
        _resolve_contained_file_sync,
        project_root,
        str(asset["rel_path"]),
    )
    if not video_exists:
        raise ResourceNotFoundError(
            f"Rendered video file for take '{resolved_take_id}' was not found on disk."
        )

    target_preset_id = req.preset_id if req.preset_id is not None else parent_shot.preset_id
    if target_preset_id not in state.presets_cache:
        raise InvalidPresetError(f"Camera preset '{target_preset_id}' was not found in registry.")

    if req.title is not None:
        cleaned_title = req.title.strip()
        if not cleaned_title:
            raise RequestValidationError("Shot title must not be blank.")
    else:
        cleaned_title = build_continuation_title(parent_shot.title)

    clamped_auto_extend = max(0, min(MAX_AUTO_EXTEND_COUNT, req.auto_extend_count))
    child_params = parent_shot.params.model_copy(
        update={
            "seed": None,
            "crop_box": None,
            "source_video_asset_id": None,
            "dialogue_audio_asset_id": None,
            "auto_extend_count": clamped_auto_extend,
            "character_ref_asset_ids": list(parent_shot.params.character_ref_asset_ids),
            "simulate_oom": False,
        }
    )

    if req.params_override is not None:
        override_updates = req.params_override.model_dump(exclude_unset=True)
        if "audio_mode" in override_updates and "enable_audio" not in override_updates:
            override_updates["enable_audio"] = override_updates["audio_mode"] != "off"
        elif (
            "enable_audio" in override_updates
            and "audio_mode" not in override_updates
            and not override_updates["enable_audio"]
        ):
            override_updates["audio_mode"] = "off"
        child_params = child_params.model_copy(update=override_updates)
        if "auto_extend_count" in req.model_fields_set:
            child_params = child_params.model_copy(
                update={"auto_extend_count": clamped_auto_extend}
            )
    if child_params.auto_extend_count > MAX_AUTO_EXTEND_COUNT:
        child_params = child_params.model_copy(update={"auto_extend_count": MAX_AUTO_EXTEND_COUNT})

    audio_updates: dict[str, Any] = {}
    if req.audio_mode is not None:
        audio_updates["audio_mode"] = req.audio_mode
        audio_updates["enable_audio"] = req.audio_mode != "off"
    if req.audio_prompt is not None:
        audio_updates["audio_prompt"] = req.audio_prompt
    if audio_updates:
        child_params = child_params.model_copy(update=audio_updates)

    child_params = ShotParams.model_validate(child_params.model_dump())
    if child_params.audio_mode == "ltx_native" and child_params.engine_backend != _LTX_BACKEND:
        raise RequestValidationError("LTX native audio mode requires the ltx_i2v engine backend.")

    if child_params.source_video_asset_id is not None:
        source_video_asset = await _validate_source_video_asset(
            state,
            child_params.source_video_asset_id,
            project_id,
        )
        cleaned_source_id = str(source_video_asset["id"])
        if cleaned_source_id != child_params.source_video_asset_id:
            child_params = child_params.model_copy(
                update={"source_video_asset_id": cleaned_source_id}
            )

    if child_params.dialogue_audio_asset_id is not None:
        dialogue_audio_asset = await _validate_dialogue_audio_asset(
            state,
            child_params.dialogue_audio_asset_id,
            project_id,
        )
        cleaned_dialogue_id = str(dialogue_audio_asset["id"])
        if cleaned_dialogue_id != child_params.dialogue_audio_asset_id:
            child_params = child_params.model_copy(
                update={"dialogue_audio_asset_id": cleaned_dialogue_id}
            )

    if child_params.character_ref_asset_ids:
        validated_refs = await _validate_character_ref_assets(
            state,
            child_params.character_ref_asset_ids,
            project_id,
        )
        child_params = child_params.model_copy(update={"character_ref_asset_ids": validated_refs})

    frame_rel_path = f"inputs/frames/extend_{resolved_take_id}_{uuid.uuid4().hex[:8]}.png"
    dest_png = await asyncio.to_thread(
        _prepare_frame_path_sync,
        project_root,
        frame_rel_path,
    )
    frame_info = await extract_last_frame_png(video_path, dest_png)

    frame_asset_id = f"asset_{uuid.uuid4().hex[:12]}"
    drift_metrics: dict[str, float] | None = None
    try:
        if anchor_frame_asset_id is not None:
            try:
                anchor_asset: dict[str, Any] | None = await state.repo.get_asset(
                    anchor_frame_asset_id,
                    project_id=project_id,
                )
            except ResourceNotFoundError:
                anchor_asset = None
                anchor_frame_asset_id = None

            if anchor_asset is not None:
                anchor_path, anchor_exists = await asyncio.to_thread(
                    _resolve_contained_file_sync,
                    project_root,
                    str(anchor_asset["rel_path"]),
                )
                if anchor_exists:
                    drift_metrics = await match_frame_color_lab_async(
                        dest_png,
                        anchor_path,
                        dest_png,
                        strength=ANCHOR_DRIFT_MATCH_STRENGTH,
                    )

        frame_sha256 = (
            await compute_sha256(dest_png)
            if drift_metrics is not None
            else str(frame_info["sha256"])
        )
        frame_file_size_bytes = (
            await asyncio.to_thread(_stat_size_sync, dest_png)
            if drift_metrics is not None
            else int(frame_info["file_size_bytes"])
        )

        frame_asset_row = await state.repo.create_asset(
            asset_id=frame_asset_id,
            project_id=project_id,
            kind="start_frame",
            rel_path=frame_rel_path,
            sha256=frame_sha256,
            width=int(frame_info["width"]) if frame_info.get("width") is not None else None,
            height=int(frame_info["height"]) if frame_info.get("height") is not None else None,
            duration_ms=None,
            fps=None,
            file_size_bytes=frame_file_size_bytes,
        )
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, dest_png)
        raise

    child_prompt = req.prompt if req.prompt is not None else parent_shot.prompt
    child_negative_prompt = (
        req.negative_prompt if req.negative_prompt is not None else parent_shot.negative_prompt
    )
    child_shot_id = f"shot_{uuid.uuid4().hex[:12]}"
    child_shot_row = await state.repo.create_shot(
        shot_id=child_shot_id,
        project_id=project_id,
        title=cleaned_title,
        start_frame_asset_id=frame_asset_id,
        anchor_frame_asset_id=anchor_frame_asset_id,
        parent_shot_id=str(parent_shot_row["id"]),
        parent_take_id=resolved_take_id,
        prompt=child_prompt,
        negative_prompt=child_negative_prompt,
        preset_id=target_preset_id,
        params_json=child_params.model_dump_json(),
        insert_after_sort_order=int(parent_shot_row["sort_order"]),
    )

    await state.hub.broadcast(
        "shot.created",
        {
            "project_id": project_id,
            "shot_id": str(child_shot_row["id"]),
            "parent_shot_id": str(parent_shot_row["id"]),
            "parent_take_id": resolved_take_id,
            "sort_order": int(child_shot_row["sort_order"]),
        },
    )

    queued_take: TakeOut | None = None
    if req.auto_render:
        raw_chain_group = take.get("chain_group_id")
        next_chain_group_id = (
            str(raw_chain_group)
            if isinstance(raw_chain_group, str) and raw_chain_group.strip()
            else f"chain_{uuid.uuid4().hex[:10]}"
        )
        next_chain_index = int(take.get("chain_index") or 0) + 1
        queued_take = await _enqueue_shot_take(
            state,
            shot_row=child_shot_row,
            seed=req.seed,
            auto_extend_count=child_params.auto_extend_count,
            chain_group_id=next_chain_group_id,
            chain_index=next_chain_index,
            drift_correction=drift_metrics,
        )
        state.worker.notify()

    return TakeExtendOut(
        source_take_id=resolved_take_id,
        extracted_frame_asset=format_asset_out(frame_asset_row),
        shot=_shot_to_out(child_shot_row),
        queued_take=queued_take,
    )


@router.post("/projects/{project_id}/render-all", response_model=BatchRenderOut)
async def batch_render_project(
    project_id: str,
    response: Response,
    payload: BatchRenderRequest | None = None,
    state: AppState = Depends(get_state),
) -> BatchRenderOut:
    req = payload or BatchRenderRequest()
    await state.repo.get_project(project_id)
    all_shots = await state.repo.list_shots(project_id)

    selected_shot_rows: list[dict[str, Any]]
    if req.shot_ids is not None:
        if len(req.shot_ids) == 0 or len(req.shot_ids) > MAX_BATCH_RENDER_CLIPS:
            raise RequestValidationError(
                "Batch storyboard render accepts between 1 and 100 shot IDs."
            )
        selected_shot_rows = []
        seen_shot_ids: set[str] = set()
        for raw_sid in req.shot_ids:
            sid = raw_sid.strip()
            if not sid:
                raise RequestValidationError(
                    "Batch storyboard render shot_ids must not contain blank IDs."
                )
            if sid in seen_shot_ids:
                continue
            seen_shot_ids.add(sid)
            selected_shot_rows.append(await state.repo.get_shot(sid, project_id=project_id))
    else:
        if len(all_shots) > MAX_BATCH_RENDER_CLIPS:
            raise RequestValidationError(
                "Batch storyboard render supports up to 100 clips per request; specify shot_ids."
            )
        selected_shot_rows = all_shots

    queue_takes = await state.repo.list_queue_takes()
    active_shot_ids = {str(take["shot_id"]) for take in queue_takes}

    batch_tier: HardwareTierId | None = None
    if selected_shot_rows:
        batch_tier = (
            req.tier_override if req.tier_override is not None else await resolve_active_tier(state)
        )

    queued_takes: list[TakeOut] = []
    skipped_shots: list[BatchRenderSkippedShot] = []

    for shot_row in selected_shot_rows:
        shot = _shot_to_out(shot_row)
        engine_backend = shot.params.engine_backend
        effective_audio_mode = shot.params.audio_mode
        if effective_audio_mode == "off" and shot.params.enable_audio:
            effective_audio_mode = "ltx_native" if engine_backend == _LTX_BACKEND else "mmaudio"

        skip_reason: str | None = None
        if req.only_missing_hero and shot.hero_take_id is not None:
            skip_reason = "has_hero_take"
        elif req.skip_active and shot.id in active_shot_ids:
            skip_reason = "already_active"
        elif engine_backend == _RECAMMASTER_BACKEND and not (
            shot.params.source_video_asset_id and shot.params.source_video_asset_id.strip()
        ):
            skip_reason = "missing_source_video"
        elif engine_backend != _RECAMMASTER_BACKEND and not shot.start_frame_asset_id:
            skip_reason = "missing_start_frame"
        elif engine_backend == _WAN22_S2V_BACKEND and not (
            shot.params.dialogue_audio_asset_id and shot.params.dialogue_audio_asset_id.strip()
        ):
            skip_reason = "missing_dialogue_audio"
        elif effective_audio_mode == "ltx_native" and engine_backend != _LTX_BACKEND:
            skip_reason = "invalid_audio_mode"

        if skip_reason is not None:
            skipped_shots.append(
                BatchRenderSkippedShot(
                    shot_id=shot.id,
                    title=shot.title,
                    reason=skip_reason,
                )
            )
            continue

        queued_take = await _enqueue_shot_take(
            state,
            shot_row=shot_row,
            tier_override=req.tier_override,
            resolved_tier=batch_tier,
        )
        queued_takes.append(queued_take)
        active_shot_ids.add(shot.id)

    if queued_takes:
        response.status_code = status.HTTP_202_ACCEPTED
        state.worker.notify()
    else:
        response.status_code = status.HTTP_200_OK

    return BatchRenderOut(
        project_id=project_id,
        queued_count=len(queued_takes),
        skipped_count=len(skipped_shots),
        queued_takes=queued_takes,
        skipped_shots=skipped_shots,
    )


@router.post("/takes/{take_id}/export", response_model=TakeExportOut)
async def export_take(
    take_id: str,
    payload: TakeExportRequest,
    state: AppState = Depends(get_state),
) -> TakeExportOut:
    take = await state.repo.get_take(take_id)
    if take["status"] != "completed" or not take.get("asset_id"):
        raise RequestValidationError("Only completed takes with rendered video can be exported.")

    project_id = str(take["project_id"])
    project = await state.repo.get_project(project_id)
    project_root = Path(str(project["root_dir"]))
    asset = await state.repo.get_asset(str(take["asset_id"]), project_id=project_id)
    video_path = assert_within_root(project_root / str(asset["rel_path"]), project_root)

    export_format = payload.format.lower().strip()
    if export_format == "mp4":
        return TakeExportOut(
            take_id=take_id,
            format="mp4",
            rel_path=str(asset["rel_path"]),
            download_url=f"/media/{project_id}/{asset['id']}",
            file_size_bytes=int(asset["file_size_bytes"]),
        )
    if export_format != "png_sequence":
        raise RequestValidationError("Export format must be 'mp4' or 'png_sequence'.")

    if not await asyncio.to_thread(video_path.is_file):
        raise ResourceNotFoundError(
            f"Rendered video file for take '{take['id']}' was not found on disk."
        )

    exports_dir = assert_within_root(project_root / "exports", project_root)
    await asyncio.to_thread(exports_dir.mkdir, parents=True, exist_ok=True)
    zip_name = sanitize_filename(f"{take['id']}_png_sequence.zip")
    zip_path = assert_within_root(exports_dir / zip_name, exports_dir)
    await export_png_sequence(video_path, zip_path)
    zip_bytes = (await asyncio.to_thread(zip_path.stat)).st_size
    rel_path = f"exports/{zip_name}"
    export_asset_id = f"asset_{uuid.uuid4().hex[:12]}"

    zip_sha = await compute_sha256(zip_path)
    await state.repo.create_asset(
        asset_id=export_asset_id,
        project_id=project_id,
        kind="timeline_export",
        rel_path=rel_path,
        sha256=zip_sha,
        width=asset.get("width"),
        height=asset.get("height"),
        duration_ms=asset.get("duration_ms"),
        fps=asset.get("fps"),
        file_size_bytes=zip_bytes,
    )
    return TakeExportOut(
        take_id=take_id,
        format="png_sequence",
        rel_path=rel_path,
        download_url=f"/media/{project_id}/{export_asset_id}",
        file_size_bytes=zip_bytes,
    )
