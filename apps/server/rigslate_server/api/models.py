"""REST endpoints for model catalog status, downloads, SHA-256 verification, and deletion."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel

from rigslate_server.api.deps import AppState, get_state
from rigslate_server.config import HardwareTierId
from rigslate_server.errors import ResourceNotFoundError, RigSlateError
from rigslate_server.models.downloader import ModelManager
from rigslate_server.models.registry import (
    DiskUsageBreakdownOut,
    ModelKind,
    ModelRegistry,
    ModelStatusOut,
    StarterPackSummary,
)

router = APIRouter(prefix="/api/v1/models", tags=["models"])

_EXPLICIT_MODEL_ID_KEYS: tuple[str, ...] = (
    "model_id",
    "base_model_id",
    "dit_model_id",
    "high_noise_dit_model_id",
    "low_noise_dit_model_id",
    "vae_model_id",
    "text_encoder_model_id",
    "clip_vision_model_id",
    "lora_model_id",
    "camera_lora_model_id",
    "distill_lora_model_id",
    "high_noise_distill_lora_model_id",
    "low_noise_distill_lora_model_id",
    "upscaler_model_id",
    "latent_upscaler_model_id",
    "interpolator_model_id",
    "start_frame_model_id",
)
_EXPLICIT_MODEL_LIST_KEYS: tuple[str, ...] = (
    "model_ids",
    "required_model_ids",
    "lora_model_ids",
    "models",
)
_FILENAME_KEYS: tuple[str, ...] = (
    "lora_name",
    "unet_name",
    "high_noise_unet_name",
    "low_noise_unet_name",
    "vae_name",
    "clip_name",
    "model_name",
    "distill_lora_name",
    "high_noise_distill_lora_name",
    "low_noise_distill_lora_name",
    "latent_upscaler_name",
    "upscaler_name",
    "ckpt_name",
    "filename",
)
_CORE_RENDER_KINDS: frozenset[str] = frozenset({"dit", "vae", "text_encoder", "clip_vision"})


class ModelDownloadAcceptedOut(BaseModel):
    """Response payload returned when a model download is enqueued."""

    model_id: str
    status: str
    bytes_done: int
    bytes_total: int
    speed_bps: int


class ModelVerifyOut(BaseModel):
    """Response payload returned after verifying an installed weight's SHA-256 checksum."""

    model_id: str
    verified: bool
    sha256: str
    expected_sha256: str
    size_bytes: int
    local_rel_path: str
    verified_at: str


def _get_model_manager(state: AppState) -> ModelManager:
    manager: object = getattr(state, "model_manager", None)
    if isinstance(manager, ModelManager):
        return manager
    raise RigSlateError(
        "Model manager is not initialized on this server instance.",
        error_code="MODEL_MANAGER_UNAVAILABLE",
        status_code=503,
        primary_action="Restart Local Server",
    )


def _parse_resolved_params(raw: Any) -> dict[str, Any]:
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


def _resolve_ref_to_model_id(
    value: Any,
    *,
    valid_ids: set[str],
    id_by_filename: Mapping[str, str],
) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned in valid_ids:
        return cleaned
    return id_by_filename.get(Path(cleaned).name.lower())


def _extract_active_model_ids(
    queue_takes: list[dict[str, Any]],
    *,
    registry: ModelRegistry,
    presets_cache: Mapping[str, dict[str, Any]],
) -> set[str]:
    entries = registry.list_entries()
    entries_by_id = {entry.model_id: entry for entry in entries}
    valid_ids = set(entries_by_id.keys())
    id_by_filename = {entry.filename.lower(): entry.model_id for entry in entries}

    referenced: set[str] = set()

    for take in queue_takes:
        resolved = _parse_resolved_params(
            take.get("resolved_params")
            if take.get("resolved_params") is not None
            else take.get("resolved_params_json")
        )

        for key in _EXPLICIT_MODEL_ID_KEYS:
            matched = _resolve_ref_to_model_id(
                resolved.get(key),
                valid_ids=valid_ids,
                id_by_filename=id_by_filename,
            )
            if matched is not None:
                referenced.add(matched)

        for key in _EXPLICIT_MODEL_LIST_KEYS:
            raw_list = resolved.get(key)
            if isinstance(raw_list, list):
                for item in raw_list:
                    matched = _resolve_ref_to_model_id(
                        item,
                        valid_ids=valid_ids,
                        id_by_filename=id_by_filename,
                    )
                    if matched is not None:
                        referenced.add(matched)

        for key in _FILENAME_KEYS:
            matched = _resolve_ref_to_model_id(
                resolved.get(key),
                valid_ids=valid_ids,
                id_by_filename=id_by_filename,
            )
            if matched is not None:
                referenced.add(matched)

        preset_id = resolved.get("preset_id")
        if isinstance(preset_id, str) and preset_id:
            preset = presets_cache.get(preset_id)
            if isinstance(preset, dict):
                lora = preset.get("lora")
                if isinstance(lora, dict):
                    for lora_key in ("model_id", "filename"):
                        matched = _resolve_ref_to_model_id(
                            lora.get(lora_key),
                            valid_ids=valid_ids,
                            id_by_filename=id_by_filename,
                        )
                        if matched is not None:
                            referenced.add(matched)

        tier_profile = resolved.get("tier_profile") or take.get("tier_profile")
        if isinstance(tier_profile, str) and tier_profile:
            try:
                pack = registry.get_starter_pack(tier_profile)
            except ResourceNotFoundError:
                pack = None
            if pack is not None:
                use_distill = resolved.get("use_distill_lora", True) is not False
                engine_backend = str(resolved.get("engine_backend") or "wan22_i2v")
                for pack_model_id in pack.model_ids:
                    entry = entries_by_id.get(pack_model_id)
                    if entry is None:
                        continue
                    if pack_model_id == "uni3c_pcd_controller":
                        if engine_backend == "uni3c_3dcam":
                            referenced.add(pack_model_id)
                        continue
                    if entry.kind in _CORE_RENDER_KINDS or (
                        entry.kind == "distill_lora" and use_distill
                    ):
                        referenced.add(pack_model_id)

        engine_backend_val = str(resolved.get("engine_backend") or "")
        if engine_backend_val == "uni3c_3dcam" and "uni3c_pcd_controller" in valid_ids:
            referenced.add("uni3c_pcd_controller")
        elif engine_backend_val == "recammaster_v2v" and "recammaster_wan21" in valid_ids:
            referenced.add("recammaster_wan21")
        elif engine_backend_val == "ltx_i2v":
            for ltx_mid in (
                "ltx23_distilled_fp8",
                "ltx23_distilled_gguf_q4_k_m",
                "ltx23_distilled_video_vae",
                "ltx23_distilled_audio_vae",
                "ltx23_distilled_embeddings_connectors",
                "ltx23_spatial_upscaler_x2",
                "gemma_3_12b_it_fp8_scaled",
            ):
                if ltx_mid in valid_ids:
                    referenced.add(ltx_mid)

        if str(resolved.get("audio_mode") or "") == "mmaudio":
            for mm_mid in (
                "mmaudio_large_44k_v2_fp16",
                "mmaudio_vae_44k_fp16",
                "mmaudio_synchformer_fp16",
                "mmaudio_clip_vit_h_fp16",
            ):
                if mm_mid in valid_ids:
                    referenced.add(mm_mid)

        if resolved.get("upscale_2x") is True and "realesrgan_x4plus" in valid_ids:
            referenced.add("realesrgan_x4plus")

        raw_interp = resolved.get("interpolate_fps")
        if (
            isinstance(raw_interp, int)
            and not isinstance(raw_interp, bool)
            and raw_interp > 0
            and "rife_v4" in valid_ids
        ):
            referenced.add("rife_v4")

    return referenced


@router.get("", response_model=list[ModelStatusOut])
async def list_models(
    kind: ModelKind | None = None,
    tier: HardwareTierId | None = None,
    state: AppState = Depends(get_state),
) -> list[ModelStatusOut]:
    manager = _get_model_manager(state)
    return await manager.list_models(kind=kind, tier=tier)


@router.get("/disk-usage", response_model=DiskUsageBreakdownOut)
async def get_models_disk_usage(
    state: AppState = Depends(get_state),
) -> DiskUsageBreakdownOut:
    manager = _get_model_manager(state)
    return await manager.disk_usage()


@router.get("/starter-packs", response_model=list[StarterPackSummary])
async def get_starter_packs(
    state: AppState = Depends(get_state),
) -> list[StarterPackSummary]:
    manager = _get_model_manager(state)
    return await manager.list_starter_packs()


@router.post(
    "/{model_id}/download",
    response_model=ModelDownloadAcceptedOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def enqueue_model_download(
    model_id: str,
    state: AppState = Depends(get_state),
) -> ModelDownloadAcceptedOut:
    manager = _get_model_manager(state)
    enqueued = manager.enqueue_download(model_id)
    return ModelDownloadAcceptedOut.model_validate(enqueued)


@router.post("/{model_id}/verify", response_model=ModelVerifyOut)
async def verify_model(
    model_id: str,
    state: AppState = Depends(get_state),
) -> ModelVerifyOut:
    manager = _get_model_manager(state)
    result = await manager.verify_installed_model(model_id)
    return ModelVerifyOut.model_validate(result)


@router.delete("/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model(
    model_id: str,
    state: AppState = Depends(get_state),
) -> Response:
    manager = _get_model_manager(state)
    queue_takes = await state.repo.list_queue_takes()
    active_model_ids = _extract_active_model_ids(
        queue_takes,
        registry=manager.registry,
        presets_cache=state.presets_cache,
    )
    await manager.delete_model(model_id, active_model_ids=active_model_ids)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
