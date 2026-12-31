"""System status, hardware profiling, settings persistence, and engine controls."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, Query

from rigslate_server import __version__
from rigslate_server.api.deps import AppState, get_state
from rigslate_server.config import MODEL_CACHE_SUBDIRS, HardwareTierId, PersistedSettings
from rigslate_server.engines.base import EngineHealth
from rigslate_server.errors import PathSecurityError
from rigslate_server.hardware.profiler import TIER_PROFILES, TierExecutionProfile
from rigslate_server.hardware.profiler import probe_hardware as probe_host_hardware
from rigslate_server.schemas import (
    EngineStatusOut,
    HardwareStatusOut,
    SettingsUpdate,
    SystemStatusOut,
)
from rigslate_server.security import validate_engine_url
from rigslate_server.supervisor.comfyui_supervisor import write_extra_model_paths_yaml

router = APIRouter(prefix="/api/v1/system", tags=["system"])

_MOCK_TIER: HardwareTierId = "tier_mid_12g"
_MODEL_CACHE_SUBDIRS: tuple[str, ...] = MODEL_CACHE_SUBDIRS


async def probe_hardware(
    state: AppState,
    engine_health: EngineHealth,
) -> HardwareStatusOut:
    disk_path = Path(state.settings.projects_root)
    hardware = await probe_host_hardware(
        mock_mode=state.config.engine == "mock",
        disk_path=disk_path,
        tier_override=state.settings.hardware_tier_override,
    )
    if state.config.engine == "mock":
        vram_free_mb = max(0, hardware.vram_total_mb - engine_health.vram_used_mb)
        return hardware.model_copy(update={"vram_free_mb": vram_free_mb})
    return hardware


async def resolve_active_tier(state: AppState) -> HardwareTierId:
    """Resolve the effective hardware tier without invoking CUDA in mock mode."""
    if state.settings.hardware_tier_override is not None:
        return state.settings.hardware_tier_override
    if state.config.engine == "mock":
        return _MOCK_TIER
    health = await state.adapter.health()
    hardware = await probe_hardware(state, health)
    return hardware.active_tier


def _build_engine_status(state: AppState, health: EngineHealth) -> EngineStatusOut:
    return EngineStatusOut(
        engine_id=health.engine_id,
        connected=health.connected,
        url=health.url,
        managed=state.settings.managed_engine,
        vram_used_mb=health.vram_used_mb,
        vram_total_mb=health.vram_total_mb,
        missing_nodes=list(health.missing_nodes),
    )


async def build_system_status(state: AppState) -> SystemStatusOut:
    health = await state.adapter.health()
    hardware = await probe_hardware(state, health)
    return SystemStatusOut(
        version=__version__,
        engine=_build_engine_status(state, health),
        hardware=hardware,
        projects_root=state.settings.projects_root,
        models_dir=state.settings.models_dir,
        setup_completed=state.settings.setup_completed,
    )


def _validate_and_prepare_directory(
    raw_path: str,
    *,
    label: str,
    create_model_subdirs: bool,
) -> str:
    cleaned = raw_path.strip()
    if not cleaned or "\x00" in cleaned:
        raise PathSecurityError(
            f"{label} must be a non-empty valid local filesystem path.",
            diagnostic_detail=f"Rejected {label}: {raw_path!r}",
        )
    try:
        candidate = Path(cleaned).expanduser()
        if ".." in candidate.parts:
            raise PathSecurityError(
                f"{label} must not contain parent traversal segments.",
                diagnostic_detail=f"Rejected traversal in {label}: {raw_path!r}",
            )
        resolved = candidate.resolve(strict=False)
        if resolved.exists() and not resolved.is_dir():
            raise PathSecurityError(
                f"{label} points to a file instead of a directory.",
                diagnostic_detail=f"Path is not a directory: {resolved}",
            )
        resolved.mkdir(parents=True, exist_ok=True)
        if create_model_subdirs:
            for subdir in _MODEL_CACHE_SUBDIRS:
                (resolved / subdir).mkdir(parents=True, exist_ok=True)
    except PathSecurityError:
        raise
    except (OSError, ValueError) as exc:
        raise PathSecurityError(
            f"{label} could not be created or accessed.",
            diagnostic_detail=str(exc),
        ) from exc
    return str(resolved)


@router.get("/status", response_model=SystemStatusOut)
async def get_system_status(state: AppState = Depends(get_state)) -> SystemStatusOut:
    return await build_system_status(state)


@router.get("/tiers", response_model=list[TierExecutionProfile])
async def list_hardware_tiers() -> list[TierExecutionProfile]:
    return [
        TIER_PROFILES["tier_low_8g"],
        TIER_PROFILES["tier_mid_12g"],
        TIER_PROFILES["tier_std_16g"],
        TIER_PROFILES["tier_pro_24g"],
    ]


@router.patch("/settings", response_model=SystemStatusOut)
async def update_system_settings(
    payload: SettingsUpdate,
    state: AppState = Depends(get_state),
) -> SystemStatusOut:
    next_projects_root = state.settings.projects_root
    next_models_dir = state.settings.models_dir
    next_engine_url = state.settings.engine_url
    next_tier_override = state.settings.hardware_tier_override
    next_setup_completed = state.settings.setup_completed

    if payload.engine_url is not None:
        next_engine_url = validate_engine_url(
            payload.engine_url,
            allow_lan=state.settings.allow_lan_engine,
        )

    if payload.projects_root is not None:
        next_projects_root = await asyncio.to_thread(
            _validate_and_prepare_directory,
            payload.projects_root,
            label="projects_root",
            create_model_subdirs=False,
        )

    if payload.models_dir is not None:
        next_models_dir = await asyncio.to_thread(
            _validate_and_prepare_directory,
            payload.models_dir,
            label="models_dir",
            create_model_subdirs=True,
        )

    if payload.clear_tier_override:
        next_tier_override = None
    elif payload.hardware_tier_override is not None:
        next_tier_override = payload.hardware_tier_override

    if payload.setup_completed is not None:
        next_setup_completed = payload.setup_completed

    updated = PersistedSettings(
        projects_root=next_projects_root,
        models_dir=next_models_dir,
        engine_url=next_engine_url,
        managed_engine=state.settings.managed_engine,
        hardware_tier_override=next_tier_override,
        setup_completed=next_setup_completed,
        allow_lan_engine=state.settings.allow_lan_engine,
    )
    await asyncio.to_thread(state.config.save_persisted_settings, updated)
    state.settings = updated
    if payload.models_dir is not None:
        state.model_manager.models_dir = Path(next_models_dir)
        await asyncio.to_thread(
            write_extra_model_paths_yaml,
            Path(next_models_dir),
            state.config.home_dir / "extra_model_paths.yaml",
        )
    return await build_system_status(state)


@router.post("/engine/restart", response_model=EngineStatusOut)
async def restart_engine(state: AppState = Depends(get_state)) -> EngineStatusOut:
    if state.supervisor is not None and state.settings.managed_engine:
        await state.supervisor.restart()
    else:
        await state.adapter.free_memory(unload_models=True)
    health = await state.adapter.health()
    await state.hub.broadcast(
        "engine.health",
        {
            "connected": health.connected,
            "vram_used_mb": health.vram_used_mb,
            "vram_total_mb": health.vram_total_mb,
        },
    )
    return _build_engine_status(state, health)


@router.post("/engine/free")
async def free_engine_memory(state: AppState = Depends(get_state)) -> dict[str, bool]:
    await state.adapter.free_memory(unload_models=True)
    return {"freed": True}


@router.get("/engine/logs")
async def get_engine_logs(
    lines: int = Query(default=80, ge=1, le=500),
    state: AppState = Depends(get_state),
) -> dict[str, str]:
    if state.supervisor is not None:
        content = await asyncio.to_thread(state.supervisor.tail_logs, lines)
        return {"logs": content}
    return {"logs": f"Engine '{state.adapter.engine_id}' running in loopback session."}
