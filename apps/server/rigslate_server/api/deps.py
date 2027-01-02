"""Shared FastAPI application state and response serialization helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, cast

from fastapi import Request, WebSocket

from rigslate_server.compiler.workflow_compiler import WorkflowCompiler
from rigslate_server.config import AppConfig, PersistedSettings
from rigslate_server.db.database import Database
from rigslate_server.db.repositories import Repository
from rigslate_server.engines.base import InferenceAdapter
from rigslate_server.models.downloader import ModelManager
from rigslate_server.models.registry import ModelRegistry
from rigslate_server.queue.worker import RenderQueueWorker
from rigslate_server.schemas import AssetOut, ProjectOut, ShotOut, ShotParams, TakeOut
from rigslate_server.supervisor.comfyui_supervisor import ComfyUISupervisor
from rigslate_server.ws_hub import EventHub


@dataclass
class AppState:
    """Container attached to FastAPI app.state for request-time dependencies."""

    config: AppConfig
    settings: PersistedSettings
    db: Database
    repo: Repository
    adapter: InferenceAdapter
    hub: EventHub
    worker: RenderQueueWorker
    presets_cache: dict[str, dict[str, Any]]
    model_registry: ModelRegistry
    model_manager: ModelManager
    compiler: WorkflowCompiler
    supervisor: ComfyUISupervisor | None = None


def get_state(request: Request) -> AppState:
    return cast(AppState, request.app.state.rigslate)


def get_ws_state(websocket: WebSocket) -> AppState:
    return cast(AppState, websocket.app.state.rigslate)


def _parse_json_object(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    return {}


def format_project_out(row: dict[str, Any]) -> ProjectOut:
    return ProjectOut.model_validate(
        {
            "id": row["id"],
            "name": row["name"],
            "slug": row["slug"],
            "root_dir": row["root_dir"],
            "default_aspect_ratio": row["default_aspect_ratio"],
            "default_fps": row["default_fps"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
    )


def format_asset_out(row: dict[str, Any]) -> AssetOut:
    project_id = str(row["project_id"])
    asset_id = str(row["id"])
    return AssetOut.model_validate(
        {
            "id": asset_id,
            "project_id": project_id,
            "kind": row["kind"],
            "rel_path": row["rel_path"],
            "sha256": row["sha256"],
            "width": row.get("width"),
            "height": row.get("height"),
            "duration_ms": row.get("duration_ms"),
            "fps": row.get("fps"),
            "file_size_bytes": row["file_size_bytes"],
            "media_url": f"/media/{project_id}/{asset_id}",
            "created_at": row["created_at"],
        }
    )


def format_shot_out(row: dict[str, Any]) -> ShotOut:
    raw_params = row.get("params")
    if isinstance(raw_params, ShotParams):
        params = raw_params
    else:
        source = raw_params if raw_params is not None else row.get("params_json")
        params = ShotParams.model_validate(_parse_json_object(source))

    return ShotOut.model_validate(
        {
            "id": row["id"],
            "project_id": row["project_id"],
            "title": row["title"],
            "sort_order": row.get("sort_order", 0),
            "start_frame_asset_id": row.get("start_frame_asset_id"),
            "end_frame_asset_id": row.get("end_frame_asset_id"),
            "anchor_frame_asset_id": row.get("anchor_frame_asset_id"),
            "hero_take_id": row.get("hero_take_id"),
            "parent_shot_id": row.get("parent_shot_id"),
            "parent_take_id": row.get("parent_take_id"),
            "prompt": row.get("prompt", ""),
            "negative_prompt": row.get("negative_prompt", ""),
            "preset_id": row["preset_id"],
            "params": params,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
    )


def format_take_out(row: dict[str, Any], project_id: str | None = None) -> TakeOut:
    take_id = str(row["id"])
    resolved_project_id = project_id if project_id is not None else str(row.get("project_id") or "")
    asset_id = row.get("asset_id")
    thumbnail_rel_path = row.get("thumbnail_rel_path")

    media_url = (
        f"/media/{resolved_project_id}/{asset_id}" if asset_id and resolved_project_id else None
    )
    thumbnail_url = (
        f"/media/{resolved_project_id}/takes/{take_id}/thumbnail"
        if thumbnail_rel_path and resolved_project_id
        else None
    )

    raw_resolved = row.get("resolved_params")
    resolved_params = _parse_json_object(
        raw_resolved if raw_resolved is not None else row.get("resolved_params_json")
    )

    raw_fallback = row.get("suggested_fallback")
    if raw_fallback is None:
        raw_fallback = resolved_params.get("suggested_fallback")
    suggested_fallback = dict(raw_fallback) if isinstance(raw_fallback, dict) else None

    return TakeOut.model_validate(
        {
            "id": take_id,
            "shot_id": row["shot_id"],
            "project_id": resolved_project_id,
            "asset_id": asset_id,
            "media_url": media_url,
            "thumbnail_rel_path": thumbnail_rel_path,
            "thumbnail_url": thumbnail_url,
            "status": row["status"],
            "tier_profile": row["tier_profile"],
            "engine_id": row["engine_id"],
            "seed": row["seed"],
            "workflow_hash": row["workflow_hash"],
            "resolved_params": resolved_params,
            "error_code": row.get("error_code"),
            "error_message": row.get("error_message"),
            "suggested_fallback": suggested_fallback,
            "peak_vram_mb": row.get("peak_vram_mb"),
            "render_duration_ms": row.get("render_duration_ms"),
            "has_audio": bool(row.get("has_audio", False)),
            "audio_mean_volume_db": row.get("audio_mean_volume_db"),
            "chain_group_id": row.get("chain_group_id"),
            "chain_index": int(row.get("chain_index") or 0),
            "created_at": row["created_at"],
            "started_at": row.get("started_at"),
            "completed_at": row.get("completed_at"),
        }
    )
