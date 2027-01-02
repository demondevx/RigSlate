"""Prompt-to-Film storyboard planning and long-form film job REST API endpoints."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, status

from rigslate_server.api.deps import AppState, get_state
from rigslate_server.api.system import resolve_active_tier
from rigslate_server.compiler.workflow_compiler import build_grounded_ambient_audio_prompt
from rigslate_server.director.planner import (
    MAX_FILM_SHOTS,
    derive_film_title,
    estimate_beat_seconds,
    estimate_film_total_seconds,
    plan_film_storyboard,
    validate_film_constraints,
    validate_film_voice_id,
)
from rigslate_server.errors import (
    ConflictError,
    InvalidPresetError,
    RequestValidationError,
    ResourceNotFoundError,
)
from rigslate_server.schemas import (
    FilmGenerateRequest,
    FilmJobOut,
    FilmPlanOut,
    FilmPlanRequest,
    HardwareTierId,
    PlannedShotBeat,
)

router = APIRouter(prefix="/api/v1", tags=["films"])

_RESUMABLE_FILM_STATUSES: frozenset[str] = frozenset({"paused", "failed", "cancelled", "planned"})
_CANCELLABLE_TAKE_STATUSES: frozenset[str] = frozenset(
    {"queued", "preparing", "running", "postprocessing"}
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _clean_optional_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _parse_json_str_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item) for item in raw if item is not None]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [str(item) for item in parsed if item is not None]
    return []


def _parse_plan_beats(raw: Any) -> list[PlannedShotBeat]:
    items: list[Any]
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        items = parsed if isinstance(parsed, list) else []
    else:
        return []

    beats: list[PlannedShotBeat] = []
    for item in items:
        if isinstance(item, PlannedShotBeat):
            beats.append(item)
        elif isinstance(item, dict):
            beats.append(PlannedShotBeat.model_validate(item))
    return beats


def _format_film_job_out(row: dict[str, Any]) -> FilmJobOut:
    project_id = str(row["project_id"])
    raw_export_id = row.get("final_export_asset_id")
    final_export_asset_id = (
        str(raw_export_id).strip()
        if isinstance(raw_export_id, str) and raw_export_id.strip()
        else None
    )
    final_export_url = (
        f"/media/{project_id}/{final_export_asset_id}"
        if final_export_asset_id is not None and project_id
        else None
    )

    plan_source = row.get("plan") if "plan" in row else row.get("plan_json")
    shot_ids_source = row.get("shot_ids") if "shot_ids" in row else row.get("shot_ids_json")
    char_refs_source = (
        row.get("character_ref_asset_ids")
        if "character_ref_asset_ids" in row
        else row.get("character_ref_asset_ids_json")
    )

    raw_voice_id = row.get("voice_id")
    voice_id = (
        str(raw_voice_id).strip()
        if isinstance(raw_voice_id, str) and raw_voice_id.strip()
        else "bm_george"
    )

    return FilmJobOut.model_validate(
        {
            "id": str(row["id"]),
            "project_id": project_id,
            "title": str(row["title"]),
            "prompt": str(row["prompt"]),
            "visual_style": row["visual_style"],
            "target_duration_sec": int(row["target_duration_sec"]),
            "aspect_ratio": row["aspect_ratio"],
            "output_resolution": row.get("output_resolution"),
            "upscale_engine": row["upscale_engine"],
            "audio_mode": row["audio_mode"],
            "audio_crossfade_ms": int(row.get("audio_crossfade_ms") or 0),
            "engine_backend": row["engine_backend"],
            "character_ref_asset_ids": _parse_json_str_list(char_refs_source),
            "voiceover_script": _clean_optional_text(row.get("voiceover_script")),
            "voice_id": voice_id,
            "music_prompt": _clean_optional_text(row.get("music_prompt")),
            "lut_preset": row.get("lut_preset") or "none",
            "subtitle_mode": row.get("subtitle_mode") or "off",
            "delivery_aspect": row.get("delivery_aspect") or "source",
            "plan": _parse_plan_beats(plan_source),
            "shot_ids": _parse_json_str_list(shot_ids_source),
            "status": row["status"],
            "current_shot_index": int(row.get("current_shot_index") or 0),
            "completed_shots_count": int(row.get("completed_shots_count") or 0),
            "total_shots_count": int(row.get("total_shots_count") or 0),
            "estimated_total_seconds": int(row.get("estimated_total_seconds") or 0),
            "final_export_asset_id": final_export_asset_id,
            "final_export_url": final_export_url,
            "error_message": row.get("error_message"),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
            "completed_at": row.get("completed_at"),
        }
    )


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


async def _resolve_film_tier(
    state: AppState,
    tier_override: HardwareTierId | None,
) -> HardwareTierId:
    if tier_override is not None:
        return tier_override
    return await resolve_active_tier(state)


def _film_state_event_payload(row: dict[str, Any]) -> dict[str, Any]:
    film_id = str(row["id"])
    return {
        "film_id": film_id,
        "film_job_id": film_id,
        "project_id": str(row["project_id"]),
        "status": str(row["status"]),
        "current_shot_index": int(row.get("current_shot_index") or 0),
        "completed_shots_count": int(row.get("completed_shots_count") or 0),
        "total_shots_count": int(row.get("total_shots_count") or 0),
        "final_export_asset_id": row.get("final_export_asset_id"),
        "error_message": row.get("error_message"),
    }


def _normalize_custom_storyboard(
    *,
    payload: FilmGenerateRequest,
    tier_id: HardwareTierId,
    presets_cache: dict[str, dict[str, Any]],
) -> tuple[list[PlannedShotBeat], int]:
    raw_shots = payload.shots
    if raw_shots is None or not (1 <= len(raw_shots) <= MAX_FILM_SHOTS):
        raise RequestValidationError(
            f"Storyboard must contain between 1 and {MAX_FILM_SHOTS} shots."
        )

    normalized_beats: list[PlannedShotBeat] = []
    for idx, beat in enumerate(raw_shots):
        cleaned_prompt = beat.prompt.strip()
        if not cleaned_prompt:
            raise RequestValidationError(f"Shot {idx + 1} prompt must not be blank.")

        preset_id = beat.preset_id.strip()
        if presets_cache and preset_id not in presets_cache:
            raise InvalidPresetError(f"Camera preset '{preset_id}' was not found in registry.")

        chain_from_previous = False if idx == 0 else bool(beat.chain_from_previous)
        cleaned_title = beat.title.strip() or f"Shot {idx + 1}"
        cleaned_role = beat.beat_role.strip() or "custom_beat"

        if payload.audio_mode == "off":
            audio_prompt = ""
        elif beat.audio_prompt.strip():
            audio_prompt = beat.audio_prompt.strip()
        else:
            audio_prompt = build_grounded_ambient_audio_prompt(
                cleaned_prompt,
                payload.visual_style,
            )

        beat_eta = estimate_beat_seconds(
            tier_id=tier_id,
            engine_backend=payload.engine_backend,
            duration_sec=beat.duration_sec,
            output_resolution=payload.output_resolution,
            audio_mode=payload.audio_mode,
            upscale_engine=payload.upscale_engine,
            chain_from_previous=chain_from_previous,
        )

        normalized_beats.append(
            PlannedShotBeat(
                index=idx,
                title=cleaned_title,
                beat_role=cleaned_role,
                prompt=cleaned_prompt,
                negative_prompt=beat.negative_prompt.strip(),
                preset_id=preset_id,
                duration_sec=beat.duration_sec,
                chain_from_previous=chain_from_previous,
                audio_prompt=audio_prompt,
                estimated_seconds=beat_eta,
            )
        )

    total_eta_sec = estimate_film_total_seconds(
        normalized_beats,
        tier_id=tier_id,
        has_voiceover=_clean_optional_text(payload.voiceover_script) is not None,
        has_music=_clean_optional_text(payload.music_prompt) is not None,
    )
    return normalized_beats, total_eta_sec


@router.post(
    "/projects/{project_id}/films/plan",
    response_model=FilmPlanOut,
    status_code=status.HTTP_200_OK,
)
async def plan_film(
    project_id: str,
    payload: FilmPlanRequest,
    state: AppState = Depends(get_state),
) -> FilmPlanOut:
    await state.repo.get_project(project_id)
    validated_refs = await _validate_character_ref_assets(
        state,
        payload.character_ref_asset_ids,
        project_id,
    )
    resolved_payload = payload.model_copy(update={"character_ref_asset_ids": validated_refs})
    tier_id = await _resolve_film_tier(state, resolved_payload.tier_override)
    available_presets = set(state.presets_cache.keys()) if state.presets_cache else None
    return plan_film_storyboard(
        resolved_payload,
        tier_id=tier_id,
        available_preset_ids=available_presets,
    )


@router.post(
    "/projects/{project_id}/films/generate",
    response_model=FilmJobOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def generate_film(
    project_id: str,
    payload: FilmGenerateRequest,
    state: AppState = Depends(get_state),
) -> FilmJobOut:
    await state.repo.get_project(project_id)
    validated_refs = await _validate_character_ref_assets(
        state,
        payload.character_ref_asset_ids,
        project_id,
    )
    cleaned_prompt = payload.prompt.strip()
    if len(cleaned_prompt) < 3:
        raise RequestValidationError(
            "Film prompt must contain at least 3 non-whitespace characters."
        )

    tier_id = await _resolve_film_tier(state, payload.tier_override)
    validate_film_constraints(
        tier_id=tier_id,
        output_resolution=payload.output_resolution,
        engine_backend=payload.engine_backend,
        audio_mode=payload.audio_mode,
    )
    cleaned_voiceover_script = _clean_optional_text(payload.voiceover_script)
    cleaned_music_prompt = _clean_optional_text(payload.music_prompt)
    resolved_voice_id = validate_film_voice_id(
        payload.voice_id,
        require_known=cleaned_voiceover_script is not None,
    )

    if payload.shots is not None:
        beats, estimated_total_seconds = _normalize_custom_storyboard(
            payload=payload,
            tier_id=tier_id,
            presets_cache=state.presets_cache,
        )
        title = derive_film_title(cleaned_prompt, payload.title)
    else:
        plan_req = FilmPlanRequest(
            title=payload.title,
            prompt=cleaned_prompt,
            visual_style=payload.visual_style,
            subtle_film_grain=payload.subtle_film_grain,
            target_duration_sec=payload.target_duration_sec,
            aspect_ratio=payload.aspect_ratio,
            output_resolution=payload.output_resolution,
            upscale_engine=payload.upscale_engine,
            audio_mode=payload.audio_mode,
            audio_crossfade_ms=payload.audio_crossfade_ms,
            engine_backend=payload.engine_backend,
            character_ref_asset_ids=validated_refs,
            tier_override=payload.tier_override,
            voiceover_script=cleaned_voiceover_script,
            voice_id=resolved_voice_id,
            music_prompt=cleaned_music_prompt,
            lut_preset=payload.lut_preset,
            subtitle_mode=payload.subtitle_mode,
            delivery_aspect=payload.delivery_aspect,
        )
        available_presets = set(state.presets_cache.keys()) if state.presets_cache else None
        plan_out = plan_film_storyboard(
            plan_req,
            tier_id=tier_id,
            available_preset_ids=available_presets,
        )
        beats = plan_out.shots
        estimated_total_seconds = plan_out.estimated_total_seconds
        title = plan_out.title

    film_job_id = f"film_{uuid.uuid4().hex[:12]}"
    row = await state.repo.create_film_job(
        film_job_id=film_job_id,
        project_id=project_id,
        title=title,
        prompt=cleaned_prompt,
        visual_style=payload.visual_style,
        target_duration_sec=payload.target_duration_sec,
        aspect_ratio=payload.aspect_ratio,
        output_resolution=payload.output_resolution,
        upscale_engine=payload.upscale_engine,
        audio_mode=payload.audio_mode,
        audio_crossfade_ms=payload.audio_crossfade_ms,
        engine_backend=payload.engine_backend,
        character_ref_asset_ids=validated_refs,
        voiceover_script=cleaned_voiceover_script,
        voice_id=resolved_voice_id,
        music_prompt=cleaned_music_prompt,
        lut_preset=payload.lut_preset,
        subtitle_mode=payload.subtitle_mode,
        delivery_aspect=payload.delivery_aspect,
        plan=beats,
        shot_ids=[],
        status="queued",
        current_shot_index=0,
        completed_shots_count=0,
        total_shots_count=len(beats),
        estimated_total_seconds=estimated_total_seconds,
    )

    await state.hub.broadcast("film.state_changed", _film_state_event_payload(row))
    state.worker.notify()
    return _format_film_job_out(row)


@router.get(
    "/projects/{project_id}/films",
    response_model=list[FilmJobOut],
    status_code=status.HTTP_200_OK,
)
async def list_project_films(
    project_id: str,
    state: AppState = Depends(get_state),
) -> list[FilmJobOut]:
    await state.repo.get_project(project_id)
    rows = await state.repo.list_film_jobs(project_id)
    return [_format_film_job_out(row) for row in rows]


@router.get(
    "/films/{film_id}",
    response_model=FilmJobOut,
    status_code=status.HTTP_200_OK,
)
async def get_film(
    film_id: str,
    state: AppState = Depends(get_state),
) -> FilmJobOut:
    row = await state.repo.get_film_job(film_id)
    return _format_film_job_out(row)


@router.post(
    "/films/{film_id}/resume",
    response_model=FilmJobOut,
    status_code=status.HTTP_200_OK,
)
async def resume_film(
    film_id: str,
    state: AppState = Depends(get_state),
) -> FilmJobOut:
    row = await state.repo.get_film_job(film_id)
    current_status = str(row["status"])
    if current_status == "completed":
        raise ConflictError(f"Film job '{film_id}' is already completed and cannot be resumed.")

    if current_status in _RESUMABLE_FILM_STATUSES:
        updated = await state.repo.update_film_job(
            film_id,
            {
                "status": "queued",
                "error_message": None,
                "completed_at": None,
            },
        )
        await state.hub.broadcast("film.state_changed", _film_state_event_payload(updated))
        state.worker.notify()
        return _format_film_job_out(updated)

    state.worker.notify()
    return _format_film_job_out(row)


@router.post(
    "/films/{film_id}/cancel",
    response_model=FilmJobOut,
    status_code=status.HTTP_200_OK,
)
async def cancel_film(
    film_id: str,
    state: AppState = Depends(get_state),
) -> FilmJobOut:
    row = await state.repo.get_film_job(film_id)
    current_status = str(row["status"])
    if current_status == "completed":
        raise ConflictError(f"Film job '{film_id}' is already completed and cannot be cancelled.")

    updated = await state.repo.update_film_job(
        film_id,
        {
            "status": "cancelled",
            "completed_at": row.get("completed_at") or _utc_now_iso(),
        },
    )

    shot_ids = _parse_json_str_list(updated.get("shot_ids_json"))
    for shot_id in shot_ids:
        try:
            takes = await state.repo.list_takes_for_shot(shot_id)
        except ResourceNotFoundError:
            continue
        for take in takes:
            if str(take.get("status")) in _CANCELLABLE_TAKE_STATUSES:
                try:
                    await state.worker.cancel_take(str(take["id"]))
                except (ConflictError, ResourceNotFoundError):
                    continue

    await state.hub.broadcast("film.state_changed", _film_state_event_payload(updated))
    return _format_film_job_out(updated)
