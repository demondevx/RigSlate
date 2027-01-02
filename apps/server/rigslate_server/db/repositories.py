"""Typed async repository operations over the RigSlate SQLite database."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import aiosqlite
from pydantic import BaseModel

from rigslate_server.db.database import Database
from rigslate_server.errors import (
    ConflictError,
    RequestValidationError,
    ResourceNotFoundError,
    ResourceOwnershipError,
)

_SHOT_UPDATE_FIELDS: frozenset[str] = frozenset(
    {
        "title",
        "sort_order",
        "start_frame_asset_id",
        "end_frame_asset_id",
        "anchor_frame_asset_id",
        "hero_take_id",
        "parent_shot_id",
        "parent_take_id",
        "prompt",
        "negative_prompt",
        "preset_id",
        "params_json",
    }
)

_FILM_JOB_UPDATE_FIELDS: frozenset[str] = frozenset(
    {
        "title",
        "prompt",
        "visual_style",
        "target_duration_sec",
        "aspect_ratio",
        "output_resolution",
        "upscale_engine",
        "audio_mode",
        "audio_crossfade_ms",
        "engine_backend",
        "character_ref_asset_ids_json",
        "voiceover_script",
        "voice_id",
        "music_prompt",
        "lut_preset",
        "subtitle_mode",
        "delivery_aspect",
        "plan_json",
        "shot_ids_json",
        "status",
        "current_shot_index",
        "completed_shots_count",
        "total_shots_count",
        "estimated_total_seconds",
        "final_export_asset_id",
        "error_message",
        "completed_at",
    }
)

_FILM_JOB_LIST_FIELD_ALIASES: dict[str, str] = {
    "character_ref_asset_ids": "character_ref_asset_ids_json",
    "plan": "plan_json",
    "shot_ids": "shot_ids_json",
}

_TAKE_UPDATE_FIELDS: frozenset[str] = frozenset(
    {
        "asset_id",
        "thumbnail_rel_path",
        "status",
        "tier_profile",
        "engine_id",
        "seed",
        "workflow_hash",
        "resolved_params_json",
        "error_code",
        "error_message",
        "peak_vram_mb",
        "render_duration_ms",
        "has_audio",
        "audio_mean_volume_db",
        "chain_group_id",
        "chain_index",
        "started_at",
        "completed_at",
    }
)

_MODEL_REQUIRED_FIELDS: tuple[str, ...] = (
    "model_id",
    "kind",
    "filename",
    "local_rel_path",
    "sha256",
    "size_bytes",
    "license",
    "source_url",
)

_TAKE_SELECT_SQL = """
SELECT
    t.id,
    t.shot_id,
    s.project_id,
    t.asset_id,
    t.thumbnail_rel_path,
    t.status,
    t.tier_profile,
    t.engine_id,
    t.seed,
    t.workflow_hash,
    t.resolved_params_json,
    t.error_code,
    t.error_message,
    t.peak_vram_mb,
    t.render_duration_ms,
    t.has_audio,
    t.audio_mean_volume_db,
    t.chain_group_id,
    t.chain_index,
    t.created_at,
    t.started_at,
    t.completed_at
FROM takes AS t
JOIN shots AS s ON s.id = t.shot_id
"""


def _utc_now_iso() -> str:
    # Fixed microsecond precision keeps ISO-8601 strings lexicographically ordered in SQLite.
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _row_to_dict(row: aiosqlite.Row) -> dict[str, Any]:
    return dict(row)


def _optional_str(value: Any) -> str | None:
    return str(value) if value is not None else None


def _serialize_json_list(items: Sequence[Any]) -> str:
    normalized: list[Any] = [
        item.model_dump() if isinstance(item, BaseModel) else item for item in items
    ]
    return json.dumps(normalized)


def _parse_json_str_list(raw: str) -> list[str]:
    if not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]


def _parse_json_dict_list(raw: str) -> list[dict[str, Any]]:
    if not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [dict(item) for item in parsed if isinstance(item, dict)]


def _take_row_to_dict(row: aiosqlite.Row) -> dict[str, Any]:
    data = dict(row)
    data["has_audio"] = bool(data.get("has_audio", 0))
    data["chain_index"] = int(data.get("chain_index") or 0)
    return data


def _film_job_row_to_dict(row: aiosqlite.Row) -> dict[str, Any]:
    data = dict(row)
    data["target_duration_sec"] = int(data.get("target_duration_sec") or 30)
    data["audio_crossfade_ms"] = int(data.get("audio_crossfade_ms") or 0)
    data["current_shot_index"] = int(data.get("current_shot_index") or 0)
    data["completed_shots_count"] = int(data.get("completed_shots_count") or 0)
    data["total_shots_count"] = int(data.get("total_shots_count") or 0)
    data["estimated_total_seconds"] = int(data.get("estimated_total_seconds") or 0)
    data["character_ref_asset_ids_json"] = str(data.get("character_ref_asset_ids_json") or "[]")
    data["plan_json"] = str(data.get("plan_json") or "[]")
    data["shot_ids_json"] = str(data.get("shot_ids_json") or "[]")
    data["voiceover_script"] = _optional_str(data.get("voiceover_script"))
    data["voice_id"] = str(data.get("voice_id") or "bm_george")
    data["music_prompt"] = _optional_str(data.get("music_prompt"))
    data["lut_preset"] = str(data.get("lut_preset") or "none")
    data["subtitle_mode"] = str(data.get("subtitle_mode") or "off")
    data["delivery_aspect"] = str(data.get("delivery_aspect") or "source")
    return data


def _normalize_film_job_updates(updates: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in updates.items():
        if key in _FILM_JOB_LIST_FIELD_ALIASES:
            target_key = _FILM_JOB_LIST_FIELD_ALIASES[key]
            if target_key in updates:
                raise RequestValidationError(
                    f"Cannot specify both '{key}' and '{target_key}' in the same film job update."
                )
            if isinstance(value, str):
                normalized[target_key] = value
            elif isinstance(value, Sequence):
                normalized[target_key] = _serialize_json_list(value)
            else:
                raise RequestValidationError(
                    f"Film job update field '{key}' must be a list or JSON string."
                )
        else:
            normalized[key] = value

    unknown_fields = set(normalized.keys()) - _FILM_JOB_UPDATE_FIELDS
    if unknown_fields:
        joined = ", ".join(sorted(unknown_fields))
        raise RequestValidationError(f"Unsupported film job update field(s): {joined}.")
    return normalized


@dataclass(frozen=True, slots=True)
class ShotRecord:
    """Typed row representation for the shots table."""

    id: str
    project_id: str
    title: str
    sort_order: int
    start_frame_asset_id: str | None
    anchor_frame_asset_id: str | None
    hero_take_id: str | None
    parent_shot_id: str | None
    parent_take_id: str | None
    prompt: str
    negative_prompt: str
    preset_id: str
    params_json: str
    created_at: str
    updated_at: str
    end_frame_asset_id: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShotRecord:
        return cls(
            id=str(data["id"]),
            project_id=str(data["project_id"]),
            title=str(data["title"]),
            sort_order=int(data.get("sort_order") or 0),
            start_frame_asset_id=_optional_str(data.get("start_frame_asset_id")),
            end_frame_asset_id=_optional_str(data.get("end_frame_asset_id")),
            anchor_frame_asset_id=_optional_str(data.get("anchor_frame_asset_id")),
            hero_take_id=_optional_str(data.get("hero_take_id")),
            parent_shot_id=_optional_str(data.get("parent_shot_id")),
            parent_take_id=_optional_str(data.get("parent_take_id")),
            prompt=str(data.get("prompt") or ""),
            negative_prompt=str(data.get("negative_prompt") or ""),
            preset_id=str(data["preset_id"]),
            params_json=str(data.get("params_json") or "{}"),
            created_at=str(data["created_at"]),
            updated_at=str(data["updated_at"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "title": self.title,
            "sort_order": self.sort_order,
            "start_frame_asset_id": self.start_frame_asset_id,
            "end_frame_asset_id": self.end_frame_asset_id,
            "anchor_frame_asset_id": self.anchor_frame_asset_id,
            "hero_take_id": self.hero_take_id,
            "parent_shot_id": self.parent_shot_id,
            "parent_take_id": self.parent_take_id,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "preset_id": self.preset_id,
            "params_json": self.params_json,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class FilmJobRecord:
    """Typed row representation for the film_jobs table."""

    id: str
    project_id: str
    title: str
    prompt: str
    visual_style: str
    target_duration_sec: int
    aspect_ratio: str
    output_resolution: str | None
    upscale_engine: str
    audio_mode: str
    audio_crossfade_ms: int
    engine_backend: str
    character_ref_asset_ids_json: str
    plan_json: str
    shot_ids_json: str
    status: str
    current_shot_index: int
    completed_shots_count: int
    total_shots_count: int
    estimated_total_seconds: int
    final_export_asset_id: str | None
    error_message: str | None
    created_at: str
    updated_at: str
    completed_at: str | None
    voiceover_script: str | None = None
    voice_id: str = "bm_george"
    music_prompt: str | None = None
    lut_preset: str = "none"
    subtitle_mode: str = "off"
    delivery_aspect: str = "source"

    @property
    def character_ref_asset_ids(self) -> list[str]:
        return _parse_json_str_list(self.character_ref_asset_ids_json)

    @property
    def plan(self) -> list[dict[str, Any]]:
        return _parse_json_dict_list(self.plan_json)

    @property
    def shot_ids(self) -> list[str]:
        return _parse_json_str_list(self.shot_ids_json)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FilmJobRecord:
        return cls(
            id=str(data["id"]),
            project_id=str(data["project_id"]),
            title=str(data["title"]),
            prompt=str(data["prompt"]),
            visual_style=str(data.get("visual_style") or "live_action_realism"),
            target_duration_sec=int(data.get("target_duration_sec") or 30),
            aspect_ratio=str(data.get("aspect_ratio") or "16:9"),
            output_resolution=_optional_str(data.get("output_resolution")),
            upscale_engine=str(data.get("upscale_engine") or "seedvr2_3b"),
            audio_mode=str(data.get("audio_mode") or "mmaudio"),
            audio_crossfade_ms=int(data.get("audio_crossfade_ms") or 0),
            engine_backend=str(data.get("engine_backend") or "wan22_i2v"),
            character_ref_asset_ids_json=str(data.get("character_ref_asset_ids_json") or "[]"),
            plan_json=str(data.get("plan_json") or "[]"),
            shot_ids_json=str(data.get("shot_ids_json") or "[]"),
            status=str(data["status"]),
            current_shot_index=int(data.get("current_shot_index") or 0),
            completed_shots_count=int(data.get("completed_shots_count") or 0),
            total_shots_count=int(data.get("total_shots_count") or 0),
            estimated_total_seconds=int(data.get("estimated_total_seconds") or 0),
            final_export_asset_id=_optional_str(data.get("final_export_asset_id")),
            error_message=_optional_str(data.get("error_message")),
            created_at=str(data["created_at"]),
            updated_at=str(data["updated_at"]),
            completed_at=_optional_str(data.get("completed_at")),
            voiceover_script=_optional_str(data.get("voiceover_script")),
            voice_id=str(data.get("voice_id") or "bm_george"),
            music_prompt=_optional_str(data.get("music_prompt")),
            lut_preset=str(data.get("lut_preset") or "none"),
            subtitle_mode=str(data.get("subtitle_mode") or "off"),
            delivery_aspect=str(data.get("delivery_aspect") or "source"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "title": self.title,
            "prompt": self.prompt,
            "visual_style": self.visual_style,
            "target_duration_sec": self.target_duration_sec,
            "aspect_ratio": self.aspect_ratio,
            "output_resolution": self.output_resolution,
            "upscale_engine": self.upscale_engine,
            "audio_mode": self.audio_mode,
            "audio_crossfade_ms": self.audio_crossfade_ms,
            "engine_backend": self.engine_backend,
            "character_ref_asset_ids_json": self.character_ref_asset_ids_json,
            "voiceover_script": self.voiceover_script,
            "voice_id": self.voice_id,
            "music_prompt": self.music_prompt,
            "lut_preset": self.lut_preset,
            "subtitle_mode": self.subtitle_mode,
            "delivery_aspect": self.delivery_aspect,
            "plan_json": self.plan_json,
            "shot_ids_json": self.shot_ids_json,
            "status": self.status,
            "current_shot_index": self.current_shot_index,
            "completed_shots_count": self.completed_shots_count,
            "total_shots_count": self.total_shots_count,
            "estimated_total_seconds": self.estimated_total_seconds,
            "final_export_asset_id": self.final_export_asset_id,
            "error_message": self.error_message,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
        }


class Repository:
    """Data access layer for projects, assets, shots, takes, film jobs, and installed models."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def list_projects(self) -> list[dict[str, Any]]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute(
                "SELECT * FROM projects ORDER BY updated_at DESC, created_at DESC"
            )
            rows = await cursor.fetchall()
            return [_row_to_dict(row) for row in rows]

    async def create_project(
        self,
        *,
        project_id: str,
        name: str,
        slug: str,
        root_dir: str,
        default_aspect_ratio: str = "16:9",
        default_fps: int = 16,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        async with self.db.write_conn() as conn:
            try:
                await conn.execute(
                    """
                    INSERT INTO projects (
                        id,
                        name,
                        slug,
                        root_dir,
                        default_aspect_ratio,
                        default_fps,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        name,
                        slug,
                        root_dir,
                        default_aspect_ratio,
                        default_fps,
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ConflictError(
                    f"Project '{slug}' could not be created because it conflicts with an existing "
                    f"project.",
                    diagnostic_detail=str(exc),
                ) from exc

            cursor = await conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
            row = await cursor.fetchone()
            assert row is not None
            return _row_to_dict(row)

    async def get_project(self, project_id: str) -> dict[str, Any]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
            row = await cursor.fetchone()
            if row is None:
                raise ResourceNotFoundError(f"Project '{project_id}' was not found.")
            return _row_to_dict(row)

    async def delete_project(self, project_id: str) -> None:
        async with self.db.write_conn() as conn:
            cursor = await conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            if cursor.rowcount == 0:
                raise ResourceNotFoundError(f"Project '{project_id}' was not found.")

    async def create_asset(
        self,
        *,
        asset_id: str,
        project_id: str,
        kind: str,
        rel_path: str,
        sha256: str,
        width: int | None = None,
        height: int | None = None,
        duration_ms: int | None = None,
        fps: float | None = None,
        file_size_bytes: int,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        async with self.db.write_conn() as conn:
            project_cursor = await conn.execute(
                "SELECT id FROM projects WHERE id = ?", (project_id,)
            )
            if await project_cursor.fetchone() is None:
                raise ResourceNotFoundError(f"Project '{project_id}' was not found.")

            try:
                await conn.execute(
                    """
                    INSERT INTO assets (
                        id,
                        project_id,
                        kind,
                        rel_path,
                        sha256,
                        width,
                        height,
                        duration_ms,
                        fps,
                        file_size_bytes,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        asset_id,
                        project_id,
                        kind,
                        rel_path,
                        sha256,
                        width,
                        height,
                        duration_ms,
                        fps,
                        file_size_bytes,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                if "UNIQUE" in str(exc).upper():
                    raise ConflictError(
                        f"Asset '{asset_id}' already exists.",
                        diagnostic_detail=str(exc),
                    ) from exc
                raise RequestValidationError(
                    f"Asset '{asset_id}' failed constraint validation.",
                    diagnostic_detail=str(exc),
                ) from exc

            cursor = await conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,))
            row = await cursor.fetchone()
            assert row is not None
            return _row_to_dict(row)

    async def list_assets(
        self,
        project_id: str,
        kind: str | None = None,
    ) -> list[dict[str, Any]]:
        async with self.db.read_conn() as conn:
            if kind is None:
                cursor = await conn.execute(
                    """
                    SELECT * FROM assets
                    WHERE project_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    """,
                    (project_id,),
                )
            else:
                cursor = await conn.execute(
                    """
                    SELECT * FROM assets
                    WHERE project_id = ? AND kind = ?
                    ORDER BY created_at DESC, rowid DESC
                    """,
                    (project_id, kind),
                )
            rows = await cursor.fetchall()
            return [_row_to_dict(row) for row in rows]

    async def get_asset(
        self,
        asset_id: str,
        *,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,))
            row = await cursor.fetchone()
            if row is None:
                raise ResourceNotFoundError(f"Asset '{asset_id}' was not found.")
            asset = _row_to_dict(row)
            if project_id is not None and asset["project_id"] != project_id:
                raise ResourceOwnershipError(
                    f"Asset '{asset_id}' does not belong to project '{project_id}'."
                )
            return asset

    async def delete_asset(self, asset_id: str, *, project_id: str) -> dict[str, Any]:
        async with self.db.write_conn() as conn:
            cursor = await conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,))
            row = await cursor.fetchone()
            if row is None:
                raise ResourceNotFoundError(f"Asset '{asset_id}' was not found.")
            asset = _row_to_dict(row)
            if str(asset["project_id"]) != project_id:
                raise ResourceOwnershipError(
                    f"Asset '{asset_id}' does not belong to project '{project_id}'."
                )

            columns_cursor = await conn.execute("PRAGMA table_info(shots)")
            shot_columns = {str(col["name"]) for col in await columns_cursor.fetchall()}
            ref_columns = ["start_frame_asset_id"]
            if "anchor_frame_asset_id" in shot_columns:
                ref_columns.append("anchor_frame_asset_id")
            if "end_frame_asset_id" in shot_columns:
                ref_columns.append("end_frame_asset_id")

            where_refs = " OR ".join(f"s.{col} = ?" for col in ref_columns)
            active_cursor = await conn.execute(
                f"""
                SELECT t.id, t.status
                FROM takes AS t
                JOIN shots AS s ON s.id = t.shot_id
                WHERE ({where_refs})
                  AND t.status IN ('queued', 'preparing', 'running', 'postprocessing')
                LIMIT 1
                """,
                tuple(asset_id for _ in ref_columns),
            )
            active_row = await active_cursor.fetchone()
            if active_row is not None:
                raise ConflictError(
                    f"Asset '{asset_id}' cannot be deleted while take '{active_row['id']}' "
                    f"is active ({active_row['status']})."
                )

            now = _utc_now_iso()
            for col in ref_columns:
                await conn.execute(
                    f"""
                    UPDATE shots
                    SET {col} = NULL, updated_at = ?
                    WHERE project_id = ? AND {col} = ?
                    """,
                    (now, project_id, asset_id),
                )
            await conn.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
            return asset

    async def list_shots(self, project_id: str) -> list[dict[str, Any]]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute(
                """
                SELECT * FROM shots
                WHERE project_id = ?
                ORDER BY sort_order ASC, created_at ASC, rowid ASC
                """,
                (project_id,),
            )
            rows = await cursor.fetchall()
            return [_row_to_dict(row) for row in rows]

    async def create_shot(
        self,
        *,
        shot_id: str,
        project_id: str,
        title: str,
        start_frame_asset_id: str | None = None,
        end_frame_asset_id: str | None = None,
        anchor_frame_asset_id: str | None = None,
        parent_shot_id: str | None = None,
        parent_take_id: str | None = None,
        prompt: str = "",
        negative_prompt: str = "",
        preset_id: str = "dolly_push_in",
        params_json: str = "{}",
        sort_order: int | None = None,
        insert_after_sort_order: int | None = None,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        async with self.db.write_conn() as conn:
            project_cursor = await conn.execute(
                "SELECT id FROM projects WHERE id = ?", (project_id,)
            )
            if await project_cursor.fetchone() is None:
                raise ResourceNotFoundError(f"Project '{project_id}' was not found.")

            if start_frame_asset_id is not None:
                asset_cursor = await conn.execute(
                    "SELECT id, project_id FROM assets WHERE id = ?",
                    (start_frame_asset_id,),
                )
                asset_row = await asset_cursor.fetchone()
                if asset_row is None:
                    raise ResourceNotFoundError(f"Asset '{start_frame_asset_id}' was not found.")
                if str(asset_row["project_id"]) != project_id:
                    raise ResourceOwnershipError(
                        f"Asset '{start_frame_asset_id}' does not belong to project '{project_id}'."
                    )

            if end_frame_asset_id is not None:
                end_cursor = await conn.execute(
                    "SELECT id, project_id FROM assets WHERE id = ?",
                    (end_frame_asset_id,),
                )
                end_row = await end_cursor.fetchone()
                if end_row is None:
                    raise ResourceNotFoundError(f"Asset '{end_frame_asset_id}' was not found.")
                if str(end_row["project_id"]) != project_id:
                    raise ResourceOwnershipError(
                        f"Asset '{end_frame_asset_id}' does not belong to project '{project_id}'."
                    )

            if anchor_frame_asset_id is not None:
                anchor_cursor = await conn.execute(
                    "SELECT id, project_id FROM assets WHERE id = ?",
                    (anchor_frame_asset_id,),
                )
                anchor_row = await anchor_cursor.fetchone()
                if anchor_row is None:
                    raise ResourceNotFoundError(f"Asset '{anchor_frame_asset_id}' was not found.")
                if str(anchor_row["project_id"]) != project_id:
                    raise ResourceOwnershipError(
                        f"Asset '{anchor_frame_asset_id}' does not belong to project "
                        f"'{project_id}'."
                    )

            if parent_shot_id is not None:
                parent_shot_cursor = await conn.execute(
                    "SELECT id, project_id FROM shots WHERE id = ?",
                    (parent_shot_id,),
                )
                parent_shot_row = await parent_shot_cursor.fetchone()
                if parent_shot_row is None:
                    raise ResourceNotFoundError(f"Shot '{parent_shot_id}' was not found.")
                if str(parent_shot_row["project_id"]) != project_id:
                    raise ResourceOwnershipError(
                        f"Shot '{parent_shot_id}' does not belong to project '{project_id}'."
                    )

            if parent_take_id is not None:
                parent_take_cursor = await conn.execute(
                    """
                    SELECT t.id, s.project_id
                    FROM takes AS t
                    JOIN shots AS s ON s.id = t.shot_id
                    WHERE t.id = ?
                    """,
                    (parent_take_id,),
                )
                parent_take_row = await parent_take_cursor.fetchone()
                if parent_take_row is None:
                    raise ResourceNotFoundError(f"Take '{parent_take_id}' was not found.")
                if str(parent_take_row["project_id"]) != project_id:
                    raise ResourceOwnershipError(
                        f"Take '{parent_take_id}' does not belong to project '{project_id}'."
                    )

            if insert_after_sort_order is not None:
                await conn.execute(
                    """
                    UPDATE shots
                    SET sort_order = sort_order + 1
                    WHERE project_id = ? AND sort_order > ?
                    """,
                    (project_id, insert_after_sort_order),
                )
                resolved_sort_order = insert_after_sort_order + 1
            elif sort_order is not None:
                resolved_sort_order = sort_order
            else:
                order_cursor = await conn.execute(
                    "SELECT COALESCE(MAX(sort_order) + 1, 0) FROM shots WHERE project_id = ?",
                    (project_id,),
                )
                order_row = await order_cursor.fetchone()
                resolved_sort_order = int(order_row[0]) if order_row is not None else 0

            columns_cursor = await conn.execute("PRAGMA table_info(shots)")
            shot_columns = {str(col["name"]) for col in await columns_cursor.fetchall()}

            insert_cols: list[str] = [
                "id",
                "project_id",
                "title",
                "sort_order",
                "start_frame_asset_id",
            ]
            insert_vals: list[Any] = [
                shot_id,
                project_id,
                title,
                resolved_sort_order,
                start_frame_asset_id,
            ]
            if "end_frame_asset_id" in shot_columns or end_frame_asset_id is not None:
                insert_cols.append("end_frame_asset_id")
                insert_vals.append(end_frame_asset_id)
            if "anchor_frame_asset_id" in shot_columns or anchor_frame_asset_id is not None:
                insert_cols.append("anchor_frame_asset_id")
                insert_vals.append(anchor_frame_asset_id)

            insert_cols.extend(
                [
                    "hero_take_id",
                    "parent_shot_id",
                    "parent_take_id",
                    "prompt",
                    "negative_prompt",
                    "preset_id",
                    "params_json",
                    "created_at",
                    "updated_at",
                ]
            )
            insert_vals.extend(
                [
                    None,
                    parent_shot_id,
                    parent_take_id,
                    prompt,
                    negative_prompt,
                    preset_id,
                    params_json,
                    now,
                    now,
                ]
            )
            col_list = ", ".join(insert_cols)
            placeholders = ", ".join("?" for _ in insert_cols)

            try:
                await conn.execute(
                    f"INSERT INTO shots ({col_list}) VALUES ({placeholders})",
                    insert_vals,
                )
            except sqlite3.IntegrityError as exc:
                if "UNIQUE" in str(exc).upper():
                    raise ConflictError(
                        f"Shot '{shot_id}' already exists.",
                        diagnostic_detail=str(exc),
                    ) from exc
                raise RequestValidationError(
                    f"Shot '{shot_id}' failed constraint validation.",
                    diagnostic_detail=str(exc),
                ) from exc

            cursor = await conn.execute("SELECT * FROM shots WHERE id = ?", (shot_id,))
            row = await cursor.fetchone()
            assert row is not None
            return _row_to_dict(row)

    async def get_shot(
        self,
        shot_id: str,
        *,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute("SELECT * FROM shots WHERE id = ?", (shot_id,))
            row = await cursor.fetchone()
            if row is None:
                raise ResourceNotFoundError(f"Shot '{shot_id}' was not found.")
            shot = _row_to_dict(row)
            if project_id is not None and shot["project_id"] != project_id:
                raise ResourceOwnershipError(
                    f"Shot '{shot_id}' does not belong to project '{project_id}'."
                )
            return shot

    async def find_child_shot_by_parent_take(
        self,
        parent_take_id: str,
    ) -> dict[str, Any] | None:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute(
                """
                SELECT * FROM shots
                WHERE parent_take_id = ?
                ORDER BY created_at ASC, rowid ASC
                LIMIT 1
                """,
                (parent_take_id,),
            )
            row = await cursor.fetchone()
            return _row_to_dict(row) if row is not None else None

    async def _update_shot_row(
        self,
        shot_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        unknown_fields = set(updates.keys()) - _SHOT_UPDATE_FIELDS
        if unknown_fields:
            joined = ", ".join(sorted(unknown_fields))
            raise RequestValidationError(f"Unsupported shot update field(s): {joined}.")

        async with self.db.write_conn() as conn:
            shot_cursor = await conn.execute("SELECT * FROM shots WHERE id = ?", (shot_id,))
            shot_row = await shot_cursor.fetchone()
            if shot_row is None:
                return None

            shot_project_id = str(shot_row["project_id"])

            if "start_frame_asset_id" in updates and updates["start_frame_asset_id"] is not None:
                asset_id = str(updates["start_frame_asset_id"])
                asset_cursor = await conn.execute(
                    "SELECT id, project_id FROM assets WHERE id = ?",
                    (asset_id,),
                )
                asset_row = await asset_cursor.fetchone()
                if asset_row is None:
                    raise ResourceNotFoundError(f"Asset '{asset_id}' was not found.")
                if str(asset_row["project_id"]) != shot_project_id:
                    raise ResourceOwnershipError(
                        f"Asset '{asset_id}' does not belong to project '{shot_project_id}'."
                    )

            if "end_frame_asset_id" in updates and updates["end_frame_asset_id"] is not None:
                end_asset_id = str(updates["end_frame_asset_id"])
                end_cursor = await conn.execute(
                    "SELECT id, project_id FROM assets WHERE id = ?",
                    (end_asset_id,),
                )
                end_row = await end_cursor.fetchone()
                if end_row is None:
                    raise ResourceNotFoundError(f"Asset '{end_asset_id}' was not found.")
                if str(end_row["project_id"]) != shot_project_id:
                    raise ResourceOwnershipError(
                        f"Asset '{end_asset_id}' does not belong to project '{shot_project_id}'."
                    )

            if "anchor_frame_asset_id" in updates and updates["anchor_frame_asset_id"] is not None:
                anchor_asset_id = str(updates["anchor_frame_asset_id"])
                anchor_cursor = await conn.execute(
                    "SELECT id, project_id FROM assets WHERE id = ?",
                    (anchor_asset_id,),
                )
                anchor_row = await anchor_cursor.fetchone()
                if anchor_row is None:
                    raise ResourceNotFoundError(f"Asset '{anchor_asset_id}' was not found.")
                if str(anchor_row["project_id"]) != shot_project_id:
                    raise ResourceOwnershipError(
                        f"Asset '{anchor_asset_id}' does not belong to project '{shot_project_id}'."
                    )

            if "hero_take_id" in updates and updates["hero_take_id"] is not None:
                hero_take_id = str(updates["hero_take_id"])
                take_cursor = await conn.execute(
                    "SELECT id, shot_id FROM takes WHERE id = ?",
                    (hero_take_id,),
                )
                take_row = await take_cursor.fetchone()
                if take_row is None:
                    raise ResourceNotFoundError(f"Take '{hero_take_id}' was not found.")
                if str(take_row["shot_id"]) != shot_id:
                    raise ResourceOwnershipError(
                        f"Take '{hero_take_id}' does not belong to shot '{shot_id}'."
                    )

            if "parent_shot_id" in updates and updates["parent_shot_id"] is not None:
                parent_shot_id = str(updates["parent_shot_id"])
                if parent_shot_id == shot_id:
                    raise RequestValidationError(
                        "A shot cannot reference itself as parent_shot_id."
                    )
                parent_shot_cursor = await conn.execute(
                    "SELECT id, project_id FROM shots WHERE id = ?",
                    (parent_shot_id,),
                )
                parent_shot_row = await parent_shot_cursor.fetchone()
                if parent_shot_row is None:
                    raise ResourceNotFoundError(f"Shot '{parent_shot_id}' was not found.")
                if str(parent_shot_row["project_id"]) != shot_project_id:
                    raise ResourceOwnershipError(
                        f"Shot '{parent_shot_id}' does not belong to project '{shot_project_id}'."
                    )

            if "parent_take_id" in updates and updates["parent_take_id"] is not None:
                parent_take_id = str(updates["parent_take_id"])
                parent_take_cursor = await conn.execute(
                    """
                    SELECT t.id, s.project_id
                    FROM takes AS t
                    JOIN shots AS s ON s.id = t.shot_id
                    WHERE t.id = ?
                    """,
                    (parent_take_id,),
                )
                parent_take_row = await parent_take_cursor.fetchone()
                if parent_take_row is None:
                    raise ResourceNotFoundError(f"Take '{parent_take_id}' was not found.")
                if str(parent_take_row["project_id"]) != shot_project_id:
                    raise ResourceOwnershipError(
                        f"Take '{parent_take_id}' does not belong to project '{shot_project_id}'."
                    )

            if not updates:
                return _row_to_dict(shot_row)

            ordered_keys = sorted(updates.keys())
            assignments = ", ".join(f"{key} = ?" for key in ordered_keys)
            values: list[Any] = [updates[key] for key in ordered_keys]
            values.extend([_utc_now_iso(), shot_id])

            try:
                await conn.execute(
                    f"UPDATE shots SET {assignments}, updated_at = ? WHERE id = ?",
                    values,
                )
            except sqlite3.IntegrityError as exc:
                raise RequestValidationError(
                    f"Shot '{shot_id}' update failed constraint validation.",
                    diagnostic_detail=str(exc),
                ) from exc

            updated_cursor = await conn.execute("SELECT * FROM shots WHERE id = ?", (shot_id,))
            updated_row = await updated_cursor.fetchone()
            assert updated_row is not None
            return _row_to_dict(updated_row)

    async def update_shot(
        self,
        shot_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        updated = await self._update_shot_row(shot_id, updates)
        if updated is None:
            raise ResourceNotFoundError(f"Shot '{shot_id}' was not found.")
        return updated

    async def delete_shot(self, shot_id: str) -> None:
        async with self.db.write_conn() as conn:
            cursor = await conn.execute("DELETE FROM shots WHERE id = ?", (shot_id,))
            if cursor.rowcount == 0:
                raise ResourceNotFoundError(f"Shot '{shot_id}' was not found.")

    async def reorder_shots(
        self,
        project_id: str,
        shot_ids: list[str],
    ) -> list[dict[str, Any]]:
        async with self.db.write_conn() as conn:
            project_cursor = await conn.execute(
                "SELECT id FROM projects WHERE id = ?",
                (project_id,),
            )
            if await project_cursor.fetchone() is None:
                raise ResourceNotFoundError(f"Project '{project_id}' was not found.")

            seen_ids: set[str] = set()
            duplicates: list[str] = []
            for shot_id in shot_ids:
                if shot_id in seen_ids:
                    duplicates.append(shot_id)
                else:
                    seen_ids.add(shot_id)
            if duplicates:
                raise RequestValidationError(
                    f"Shot reorder list contains duplicate shot ID(s): "
                    f"{', '.join(dict.fromkeys(duplicates))}."
                )

            existing_cursor = await conn.execute(
                "SELECT id FROM shots WHERE project_id = ?",
                (project_id,),
            )
            existing_rows = await existing_cursor.fetchall()
            existing_ids = {str(row["id"]) for row in existing_rows}

            unexpected_ids = [shot_id for shot_id in shot_ids if shot_id not in existing_ids]
            if unexpected_ids:
                placeholders = ", ".join("?" for _ in unexpected_ids)
                foreign_cursor = await conn.execute(
                    f"SELECT id FROM shots WHERE id IN ({placeholders})",
                    unexpected_ids,
                )
                foreign_rows = await foreign_cursor.fetchall()
                foreign_ids = {str(row["id"]) for row in foreign_rows}
                for shot_id in unexpected_ids:
                    if shot_id in foreign_ids:
                        raise ResourceOwnershipError(
                            f"Shot '{shot_id}' does not belong to project '{project_id}'."
                        )
                raise ResourceNotFoundError(f"Shot '{unexpected_ids[0]}' was not found.")

            if seen_ids != existing_ids:
                missing_ids = sorted(existing_ids - seen_ids)
                raise RequestValidationError(
                    f"Shot reorder list must include all shots in project '{project_id}'; "
                    f"missing: {', '.join(missing_ids)}."
                )

            now = _utc_now_iso()
            await conn.executemany(
                "UPDATE shots SET sort_order = ?, updated_at = ? WHERE id = ? AND project_id = ?",
                [(index, now, shot_id, project_id) for index, shot_id in enumerate(shot_ids)],
            )

            reordered_cursor = await conn.execute(
                """
                SELECT * FROM shots
                WHERE project_id = ?
                ORDER BY sort_order ASC, created_at ASC, rowid ASC
                """,
                (project_id,),
            )
            reordered_rows = await reordered_cursor.fetchall()
            return [_row_to_dict(row) for row in reordered_rows]

    async def create_take(
        self,
        *,
        take_id: str,
        shot_id: str,
        tier_profile: str,
        engine_id: str,
        seed: int,
        workflow_hash: str,
        resolved_params_json: str,
        status: str = "queued",
        chain_group_id: str | None = None,
        chain_index: int = 0,
        has_audio: bool = False,
        audio_mean_volume_db: float | None = None,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        async with self.db.write_conn() as conn:
            shot_cursor = await conn.execute("SELECT id FROM shots WHERE id = ?", (shot_id,))
            if await shot_cursor.fetchone() is None:
                raise ResourceNotFoundError(f"Shot '{shot_id}' was not found.")

            try:
                await conn.execute(
                    """
                    INSERT INTO takes (
                        id,
                        shot_id,
                        status,
                        tier_profile,
                        engine_id,
                        seed,
                        workflow_hash,
                        resolved_params_json,
                        has_audio,
                        audio_mean_volume_db,
                        chain_group_id,
                        chain_index,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        take_id,
                        shot_id,
                        status,
                        tier_profile,
                        engine_id,
                        seed,
                        workflow_hash,
                        resolved_params_json,
                        int(bool(has_audio)),
                        audio_mean_volume_db,
                        chain_group_id,
                        chain_index,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                if "UNIQUE" in str(exc).upper():
                    raise ConflictError(
                        f"Take '{take_id}' already exists.",
                        diagnostic_detail=str(exc),
                    ) from exc
                raise RequestValidationError(
                    f"Take '{take_id}' failed constraint validation.",
                    diagnostic_detail=str(exc),
                ) from exc

            cursor = await conn.execute(f"{_TAKE_SELECT_SQL} WHERE t.id = ?", (take_id,))
            row = await cursor.fetchone()
            assert row is not None
            return _take_row_to_dict(row)

    async def get_take(
        self,
        take_id: str,
        *,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute(f"{_TAKE_SELECT_SQL} WHERE t.id = ?", (take_id,))
            row = await cursor.fetchone()
            if row is None:
                raise ResourceNotFoundError(f"Take '{take_id}' was not found.")
            take = _take_row_to_dict(row)
            if project_id is not None and take["project_id"] != project_id:
                raise ResourceOwnershipError(
                    f"Take '{take_id}' does not belong to project '{project_id}'."
                )
            return take

    async def list_takes_for_shot(self, shot_id: str) -> list[dict[str, Any]]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute(
                f"""
                {_TAKE_SELECT_SQL}
                WHERE t.shot_id = ?
                ORDER BY t.created_at DESC, t.rowid DESC
                """,
                (shot_id,),
            )
            rows = await cursor.fetchall()
            return [_take_row_to_dict(row) for row in rows]

    async def list_queue_takes(self) -> list[dict[str, Any]]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute(
                f"""
                {_TAKE_SELECT_SQL}
                WHERE t.status IN ('queued', 'preparing', 'running', 'postprocessing')
                ORDER BY t.created_at ASC, t.rowid ASC
                """
            )
            rows = await cursor.fetchall()
            return [_take_row_to_dict(row) for row in rows]

    async def claim_next_queued_take(self) -> dict[str, Any] | None:
        now = _utc_now_iso()
        async with self.db.write_conn() as conn:
            claim_cursor = await conn.execute(
                """
                UPDATE takes
                SET status = 'preparing', started_at = ?
                WHERE id = (
                    SELECT id
                    FROM takes
                    WHERE status = 'queued'
                    ORDER BY created_at ASC, rowid ASC
                    LIMIT 1
                )
                RETURNING id
                """,
                (now,),
            )
            claimed_row = await claim_cursor.fetchone()
            if claimed_row is None:
                return None

            claimed_id = str(claimed_row["id"])
            detail_cursor = await conn.execute(
                f"{_TAKE_SELECT_SQL} WHERE t.id = ?",
                (claimed_id,),
            )
            detail_row = await detail_cursor.fetchone()
            return _take_row_to_dict(detail_row) if detail_row is not None else None

    async def _update_take_row(
        self,
        take_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        unknown_fields = set(updates.keys()) - _TAKE_UPDATE_FIELDS
        if unknown_fields:
            joined = ", ".join(sorted(unknown_fields))
            raise RequestValidationError(f"Unsupported take update field(s): {joined}.")

        async with self.db.write_conn() as conn:
            existing_cursor = await conn.execute(
                f"{_TAKE_SELECT_SQL} WHERE t.id = ?",
                (take_id,),
            )
            existing_row = await existing_cursor.fetchone()
            if existing_row is None:
                return None

            take_project_id = str(existing_row["project_id"])

            if "asset_id" in updates and updates["asset_id"] is not None:
                asset_id = str(updates["asset_id"])
                asset_cursor = await conn.execute(
                    "SELECT id, project_id FROM assets WHERE id = ?",
                    (asset_id,),
                )
                asset_row = await asset_cursor.fetchone()
                if asset_row is None:
                    raise ResourceNotFoundError(f"Asset '{asset_id}' was not found.")
                if str(asset_row["project_id"]) != take_project_id:
                    raise ResourceOwnershipError(
                        f"Asset '{asset_id}' does not belong to project '{take_project_id}'."
                    )

            if not updates:
                return _take_row_to_dict(existing_row)

            ordered_keys = sorted(updates.keys())
            assignments = ", ".join(f"{key} = ?" for key in ordered_keys)
            values: list[Any] = [
                int(bool(updates[key]))
                if key == "has_audio" and updates[key] is not None
                else updates[key]
                for key in ordered_keys
            ]
            values.append(take_id)

            try:
                await conn.execute(f"UPDATE takes SET {assignments} WHERE id = ?", values)
            except sqlite3.IntegrityError as exc:
                raise RequestValidationError(
                    f"Take '{take_id}' update failed constraint validation.",
                    diagnostic_detail=str(exc),
                ) from exc

            updated_cursor = await conn.execute(
                f"{_TAKE_SELECT_SQL} WHERE t.id = ?",
                (take_id,),
            )
            updated_row = await updated_cursor.fetchone()
            assert updated_row is not None
            return _take_row_to_dict(updated_row)

    async def update_take(
        self,
        take_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        updated = await self._update_take_row(take_id, updates)
        if updated is None:
            raise ResourceNotFoundError(f"Take '{take_id}' was not found.")
        return updated

    async def reconcile_interrupted_takes(self) -> list[str]:
        """Reset in-flight takes back to queued after an unexpected process interruption."""
        async with self.db.write_conn() as conn:
            cursor = await conn.execute(
                """
                SELECT id, resolved_params_json
                FROM takes
                WHERE status IN ('preparing', 'running', 'postprocessing')
                ORDER BY created_at ASC, rowid ASC
                """
            )
            rows = await cursor.fetchall()
            if not rows:
                return []

            reconciled_ids: list[str] = []
            for row in rows:
                take_id = str(row["id"])
                raw_params = row["resolved_params_json"]
                params_dict: dict[str, Any] = {}
                if isinstance(raw_params, str) and raw_params.strip():
                    try:
                        parsed = json.loads(raw_params)
                        if isinstance(parsed, dict):
                            params_dict = parsed
                    except json.JSONDecodeError:
                        params_dict = {}
                params_dict["crash_recovered"] = True
                merged_json = json.dumps(params_dict)
                await conn.execute(
                    """
                    UPDATE takes
                    SET status = 'queued',
                        started_at = NULL,
                        resolved_params_json = ?
                    WHERE id = ?
                      AND status IN ('preparing', 'running', 'postprocessing')
                    """,
                    (merged_json, take_id),
                )
                reconciled_ids.append(take_id)
            return reconciled_ids

    async def create_film_job(
        self,
        *,
        project_id: str,
        title: str,
        prompt: str,
        film_job_id: str | None = None,
        visual_style: str = "live_action_realism",
        target_duration_sec: int = 30,
        aspect_ratio: str = "16:9",
        output_resolution: str | None = None,
        upscale_engine: str = "seedvr2_3b",
        audio_mode: str = "mmaudio",
        audio_crossfade_ms: int = 150,
        engine_backend: str = "wan22_i2v",
        character_ref_asset_ids_json: str | None = None,
        character_ref_asset_ids: Sequence[str] | None = None,
        voiceover_script: str | None = None,
        voice_id: str = "bm_george",
        music_prompt: str | None = None,
        lut_preset: str = "none",
        subtitle_mode: str = "off",
        delivery_aspect: str = "source",
        plan_json: str | None = None,
        plan: Sequence[Any] | None = None,
        shot_ids_json: str | None = None,
        shot_ids: Sequence[str] | None = None,
        status: str = "planned",
        current_shot_index: int = 0,
        completed_shots_count: int = 0,
        total_shots_count: int | None = None,
        estimated_total_seconds: int = 0,
        final_export_asset_id: str | None = None,
        error_message: str | None = None,
        completed_at: str | None = None,
    ) -> dict[str, Any]:
        resolved_id = film_job_id if film_job_id is not None else f"film_{uuid.uuid4().hex[:12]}"

        if character_ref_asset_ids_json is not None and character_ref_asset_ids is not None:
            raise RequestValidationError(
                "Cannot specify both 'character_ref_asset_ids' and 'character_ref_asset_ids_json'."
            )
        resolved_char_refs_json = (
            character_ref_asset_ids_json
            if character_ref_asset_ids_json is not None
            else _serialize_json_list(character_ref_asset_ids or [])
        )

        if plan_json is not None and plan is not None:
            raise RequestValidationError("Cannot specify both 'plan' and 'plan_json'.")
        resolved_plan_json = (
            plan_json if plan_json is not None else _serialize_json_list(plan or [])
        )

        if shot_ids_json is not None and shot_ids is not None:
            raise RequestValidationError("Cannot specify both 'shot_ids' and 'shot_ids_json'.")
        resolved_shot_ids_json = (
            shot_ids_json if shot_ids_json is not None else _serialize_json_list(shot_ids or [])
        )

        if total_shots_count is not None:
            resolved_total_shots = total_shots_count
        elif plan is not None:
            resolved_total_shots = len(plan)
        else:
            resolved_total_shots = len(_parse_json_dict_list(resolved_plan_json))

        now = _utc_now_iso()
        async with self.db.write_conn() as conn:
            project_cursor = await conn.execute(
                "SELECT id FROM projects WHERE id = ?",
                (project_id,),
            )
            if await project_cursor.fetchone() is None:
                raise ResourceNotFoundError(f"Project '{project_id}' was not found.")

            if final_export_asset_id is not None:
                asset_cursor = await conn.execute(
                    "SELECT id, project_id FROM assets WHERE id = ?",
                    (final_export_asset_id,),
                )
                asset_row = await asset_cursor.fetchone()
                if asset_row is None:
                    raise ResourceNotFoundError(f"Asset '{final_export_asset_id}' was not found.")
                if str(asset_row["project_id"]) != project_id:
                    raise ResourceOwnershipError(
                        f"Asset '{final_export_asset_id}' does not belong to project "
                        f"'{project_id}'."
                    )

            try:
                await conn.execute(
                    """
                    INSERT INTO film_jobs (
                        id,
                        project_id,
                        title,
                        prompt,
                        visual_style,
                        target_duration_sec,
                        aspect_ratio,
                        output_resolution,
                        upscale_engine,
                        audio_mode,
                        audio_crossfade_ms,
                        engine_backend,
                        character_ref_asset_ids_json,
                        voiceover_script,
                        voice_id,
                        music_prompt,
                        lut_preset,
                        subtitle_mode,
                        delivery_aspect,
                        plan_json,
                        shot_ids_json,
                        status,
                        current_shot_index,
                        completed_shots_count,
                        total_shots_count,
                        estimated_total_seconds,
                        final_export_asset_id,
                        error_message,
                        created_at,
                        updated_at,
                        completed_at
                    )
                    VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        resolved_id,
                        project_id,
                        title,
                        prompt,
                        visual_style,
                        target_duration_sec,
                        aspect_ratio,
                        output_resolution,
                        upscale_engine,
                        audio_mode,
                        audio_crossfade_ms,
                        engine_backend,
                        resolved_char_refs_json,
                        voiceover_script,
                        voice_id,
                        music_prompt,
                        lut_preset,
                        subtitle_mode,
                        delivery_aspect,
                        resolved_plan_json,
                        resolved_shot_ids_json,
                        status,
                        current_shot_index,
                        completed_shots_count,
                        resolved_total_shots,
                        estimated_total_seconds,
                        final_export_asset_id,
                        error_message,
                        now,
                        now,
                        completed_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                if "UNIQUE" in str(exc).upper():
                    raise ConflictError(
                        f"Film job '{resolved_id}' already exists.",
                        diagnostic_detail=str(exc),
                    ) from exc
                raise RequestValidationError(
                    f"Film job '{resolved_id}' failed constraint validation.",
                    diagnostic_detail=str(exc),
                ) from exc

            cursor = await conn.execute(
                "SELECT * FROM film_jobs WHERE id = ?",
                (resolved_id,),
            )
            row = await cursor.fetchone()
            assert row is not None
            return _film_job_row_to_dict(row)

    async def get_film_job(
        self,
        film_job_id: str,
        *,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute(
                "SELECT * FROM film_jobs WHERE id = ?",
                (film_job_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                raise ResourceNotFoundError(f"Film job '{film_job_id}' was not found.")
            job = _film_job_row_to_dict(row)
            if project_id is not None and job["project_id"] != project_id:
                raise ResourceOwnershipError(
                    f"Film job '{film_job_id}' does not belong to project '{project_id}'."
                )
            return job

    async def list_film_jobs(self, project_id: str) -> list[dict[str, Any]]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute(
                """
                SELECT * FROM film_jobs
                WHERE project_id = ?
                ORDER BY created_at DESC, rowid DESC
                """,
                (project_id,),
            )
            rows = await cursor.fetchall()
            return [_film_job_row_to_dict(row) for row in rows]

    async def list_resumable_film_jobs(self) -> list[dict[str, Any]]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute(
                """
                SELECT * FROM film_jobs
                WHERE status IN ('queued', 'running', 'exporting')
                ORDER BY created_at ASC, rowid ASC
                """
            )
            rows = await cursor.fetchall()
            return [_film_job_row_to_dict(row) for row in rows]

    async def reconcile_interrupted_film_jobs(self) -> list[str]:
        """Reset interrupted running or exporting film jobs back to queued on startup."""
        now = _utc_now_iso()
        async with self.db.write_conn() as conn:
            cursor = await conn.execute(
                """
                SELECT id
                FROM film_jobs
                WHERE status IN ('running', 'exporting')
                ORDER BY created_at ASC, rowid ASC
                """
            )
            rows = await cursor.fetchall()
            reconciled_ids = [str(row["id"]) for row in rows]
            if not reconciled_ids:
                return []

            placeholders = ", ".join("?" for _ in reconciled_ids)
            await conn.execute(
                f"""
                UPDATE film_jobs
                SET status = 'queued', updated_at = ?
                WHERE id IN ({placeholders})
                  AND status IN ('running', 'exporting')
                """,
                [now, *reconciled_ids],
            )
            return reconciled_ids

    async def _update_film_job_row(
        self,
        film_job_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        normalized = _normalize_film_job_updates(updates)

        async with self.db.write_conn() as conn:
            existing_cursor = await conn.execute(
                "SELECT * FROM film_jobs WHERE id = ?",
                (film_job_id,),
            )
            existing_row = await existing_cursor.fetchone()
            if existing_row is None:
                return None

            job_project_id = str(existing_row["project_id"])
            if (
                "final_export_asset_id" in normalized
                and normalized["final_export_asset_id"] is not None
            ):
                asset_id = str(normalized["final_export_asset_id"])
                asset_cursor = await conn.execute(
                    "SELECT id, project_id FROM assets WHERE id = ?",
                    (asset_id,),
                )
                asset_row = await asset_cursor.fetchone()
                if asset_row is None:
                    raise ResourceNotFoundError(f"Asset '{asset_id}' was not found.")
                if str(asset_row["project_id"]) != job_project_id:
                    raise ResourceOwnershipError(
                        f"Asset '{asset_id}' does not belong to project '{job_project_id}'."
                    )

            if not normalized:
                return _film_job_row_to_dict(existing_row)

            ordered_keys = sorted(normalized.keys())
            assignments = ", ".join(f"{key} = ?" for key in ordered_keys)
            values: list[Any] = [normalized[key] for key in ordered_keys]
            values.extend([_utc_now_iso(), film_job_id])

            try:
                await conn.execute(
                    f"UPDATE film_jobs SET {assignments}, updated_at = ? WHERE id = ?",
                    values,
                )
            except sqlite3.IntegrityError as exc:
                raise RequestValidationError(
                    f"Film job '{film_job_id}' update failed constraint validation.",
                    diagnostic_detail=str(exc),
                ) from exc

            updated_cursor = await conn.execute(
                "SELECT * FROM film_jobs WHERE id = ?",
                (film_job_id,),
            )
            updated_row = await updated_cursor.fetchone()
            assert updated_row is not None
            return _film_job_row_to_dict(updated_row)

    async def update_film_job(
        self,
        film_job_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        updated = await self._update_film_job_row(film_job_id, updates)
        if updated is None:
            raise ResourceNotFoundError(f"Film job '{film_job_id}' was not found.")
        return updated

    async def delete_film_job(self, film_job_id: str) -> bool:
        async with self.db.write_conn() as conn:
            cursor = await conn.execute(
                "DELETE FROM film_jobs WHERE id = ?",
                (film_job_id,),
            )
            return cursor.rowcount > 0

    async def list_installed_models(self) -> list[dict[str, Any]]:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute("SELECT * FROM installed_models ORDER BY model_id ASC")
            rows = await cursor.fetchall()
            return [_row_to_dict(row) for row in rows]

    async def get_installed_model(self, model_id: str) -> dict[str, Any] | None:
        async with self.db.read_conn() as conn:
            cursor = await conn.execute(
                "SELECT * FROM installed_models WHERE model_id = ?",
                (model_id,),
            )
            row = await cursor.fetchone()
            return _row_to_dict(row) if row is not None else None

    async def upsert_installed_model(self, record: Mapping[str, Any]) -> dict[str, Any]:
        missing = [field for field in _MODEL_REQUIRED_FIELDS if field not in record]
        if missing:
            raise RequestValidationError(
                f"Installed model record is missing required field(s): {', '.join(missing)}."
            )

        verified_at = record.get("verified_at") or _utc_now_iso()
        model_id = str(record["model_id"])

        async with self.db.write_conn() as conn:
            try:
                await conn.execute(
                    """
                    INSERT INTO installed_models (
                        model_id,
                        kind,
                        filename,
                        local_rel_path,
                        sha256,
                        size_bytes,
                        license,
                        source_url,
                        verified_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(model_id) DO UPDATE SET
                        kind = excluded.kind,
                        filename = excluded.filename,
                        local_rel_path = excluded.local_rel_path,
                        sha256 = excluded.sha256,
                        size_bytes = excluded.size_bytes,
                        license = excluded.license,
                        source_url = excluded.source_url,
                        verified_at = excluded.verified_at
                    """,
                    (
                        model_id,
                        record["kind"],
                        record["filename"],
                        record["local_rel_path"],
                        record["sha256"],
                        record["size_bytes"],
                        record["license"],
                        record["source_url"],
                        verified_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise RequestValidationError(
                    f"Installed model '{model_id}' failed constraint validation.",
                    diagnostic_detail=str(exc),
                ) from exc

            cursor = await conn.execute(
                "SELECT * FROM installed_models WHERE model_id = ?",
                (model_id,),
            )
            row = await cursor.fetchone()
            assert row is not None
            return _row_to_dict(row)

    async def delete_installed_model(self, model_id: str) -> bool:
        async with self.db.write_conn() as conn:
            cursor = await conn.execute(
                "DELETE FROM installed_models WHERE model_id = ?",
                (model_id,),
            )
            return cursor.rowcount > 0


class ShotRepository:
    """Typed async repository facade for shots with anchor frame and chaining helpers."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._repo = Repository(db)

    async def create(
        self,
        *,
        project_id: str,
        title: str,
        shot_id: str | None = None,
        start_frame_asset_id: str | None = None,
        end_frame_asset_id: str | None = None,
        anchor_frame_asset_id: str | None = None,
        parent_shot_id: str | None = None,
        parent_take_id: str | None = None,
        prompt: str = "",
        negative_prompt: str = "",
        preset_id: str = "dolly_push_in",
        params_json: str = "{}",
        sort_order: int | None = None,
        insert_after_sort_order: int | None = None,
    ) -> ShotRecord:
        resolved_id = shot_id if shot_id is not None else f"shot_{uuid.uuid4().hex[:12]}"
        row = await self._repo.create_shot(
            shot_id=resolved_id,
            project_id=project_id,
            title=title,
            start_frame_asset_id=start_frame_asset_id,
            end_frame_asset_id=end_frame_asset_id,
            anchor_frame_asset_id=anchor_frame_asset_id,
            parent_shot_id=parent_shot_id,
            parent_take_id=parent_take_id,
            prompt=prompt,
            negative_prompt=negative_prompt,
            preset_id=preset_id,
            params_json=params_json,
            sort_order=sort_order,
            insert_after_sort_order=insert_after_sort_order,
        )
        return ShotRecord.from_dict(row)

    async def get(
        self,
        shot_id: str,
        *,
        project_id: str | None = None,
    ) -> ShotRecord | None:
        try:
            row = await self._repo.get_shot(shot_id, project_id=project_id)
        except ResourceNotFoundError:
            return None
        return ShotRecord.from_dict(row)

    async def list_by_project(self, project_id: str) -> list[ShotRecord]:
        rows = await self._repo.list_shots(project_id)
        return [ShotRecord.from_dict(row) for row in rows]

    async def find_child_by_parent_take(self, parent_take_id: str) -> ShotRecord | None:
        row = await self._repo.find_child_shot_by_parent_take(parent_take_id)
        return ShotRecord.from_dict(row) if row is not None else None

    async def update(self, shot_id: str, **fields: Any) -> ShotRecord | None:
        row = await self._repo._update_shot_row(shot_id, fields)
        return ShotRecord.from_dict(row) if row is not None else None

    async def delete(self, shot_id: str) -> bool:
        try:
            await self._repo.delete_shot(shot_id)
        except ResourceNotFoundError:
            return False
        return True


class TakeRepository:
    """Async repository facade for takes including startup crash-recovery reconciliation."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._repo = Repository(db)

    async def create(
        self,
        *,
        shot_id: str,
        tier_profile: str,
        engine_id: str,
        seed: int,
        workflow_hash: str,
        resolved_params_json: str,
        take_id: str | None = None,
        status: str = "queued",
        chain_group_id: str | None = None,
        chain_index: int = 0,
        has_audio: bool = False,
        audio_mean_volume_db: float | None = None,
    ) -> dict[str, Any]:
        resolved_id = take_id if take_id is not None else f"take_{uuid.uuid4().hex[:12]}"
        return await self._repo.create_take(
            take_id=resolved_id,
            shot_id=shot_id,
            tier_profile=tier_profile,
            engine_id=engine_id,
            seed=seed,
            workflow_hash=workflow_hash,
            resolved_params_json=resolved_params_json,
            status=status,
            chain_group_id=chain_group_id,
            chain_index=chain_index,
            has_audio=has_audio,
            audio_mean_volume_db=audio_mean_volume_db,
        )

    async def get(
        self,
        take_id: str,
        *,
        project_id: str | None = None,
    ) -> dict[str, Any] | None:
        try:
            return await self._repo.get_take(take_id, project_id=project_id)
        except ResourceNotFoundError:
            return None

    async def list_for_shot(self, shot_id: str) -> list[dict[str, Any]]:
        return await self._repo.list_takes_for_shot(shot_id)

    async def list_queue(self) -> list[dict[str, Any]]:
        return await self._repo.list_queue_takes()

    async def claim_next_queued(self) -> dict[str, Any] | None:
        return await self._repo.claim_next_queued_take()

    async def update(self, take_id: str, **fields: Any) -> dict[str, Any] | None:
        return await self._repo._update_take_row(take_id, fields)

    async def reconcile_interrupted_takes(self) -> list[str]:
        return await self._repo.reconcile_interrupted_takes()


class FilmJobRepository:
    """Typed async repository for film_jobs persistence and crash-recovery reconciliation."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._repo = Repository(db)

    async def create(
        self,
        *,
        project_id: str,
        title: str,
        prompt: str,
        film_job_id: str | None = None,
        visual_style: str = "live_action_realism",
        target_duration_sec: int = 30,
        aspect_ratio: str = "16:9",
        output_resolution: str | None = None,
        upscale_engine: str = "seedvr2_3b",
        audio_mode: str = "mmaudio",
        audio_crossfade_ms: int = 150,
        engine_backend: str = "wan22_i2v",
        character_ref_asset_ids_json: str | None = None,
        character_ref_asset_ids: Sequence[str] | None = None,
        voiceover_script: str | None = None,
        voice_id: str = "bm_george",
        music_prompt: str | None = None,
        lut_preset: str = "none",
        subtitle_mode: str = "off",
        delivery_aspect: str = "source",
        plan_json: str | None = None,
        plan: Sequence[Any] | None = None,
        shot_ids_json: str | None = None,
        shot_ids: Sequence[str] | None = None,
        status: str = "planned",
        current_shot_index: int = 0,
        completed_shots_count: int = 0,
        total_shots_count: int | None = None,
        estimated_total_seconds: int = 0,
        final_export_asset_id: str | None = None,
        error_message: str | None = None,
        completed_at: str | None = None,
    ) -> FilmJobRecord:
        row = await self._repo.create_film_job(
            project_id=project_id,
            title=title,
            prompt=prompt,
            film_job_id=film_job_id,
            visual_style=visual_style,
            target_duration_sec=target_duration_sec,
            aspect_ratio=aspect_ratio,
            output_resolution=output_resolution,
            upscale_engine=upscale_engine,
            audio_mode=audio_mode,
            audio_crossfade_ms=audio_crossfade_ms,
            engine_backend=engine_backend,
            character_ref_asset_ids_json=character_ref_asset_ids_json,
            character_ref_asset_ids=character_ref_asset_ids,
            voiceover_script=voiceover_script,
            voice_id=voice_id,
            music_prompt=music_prompt,
            lut_preset=lut_preset,
            subtitle_mode=subtitle_mode,
            delivery_aspect=delivery_aspect,
            plan_json=plan_json,
            plan=plan,
            shot_ids_json=shot_ids_json,
            shot_ids=shot_ids,
            status=status,
            current_shot_index=current_shot_index,
            completed_shots_count=completed_shots_count,
            total_shots_count=total_shots_count,
            estimated_total_seconds=estimated_total_seconds,
            final_export_asset_id=final_export_asset_id,
            error_message=error_message,
            completed_at=completed_at,
        )
        return FilmJobRecord.from_dict(row)

    async def get(
        self,
        film_job_id: str,
        *,
        project_id: str | None = None,
    ) -> FilmJobRecord | None:
        try:
            row = await self._repo.get_film_job(film_job_id, project_id=project_id)
        except ResourceNotFoundError:
            return None
        return FilmJobRecord.from_dict(row)

    async def list_by_project(self, project_id: str) -> list[FilmJobRecord]:
        rows = await self._repo.list_film_jobs(project_id)
        return [FilmJobRecord.from_dict(row) for row in rows]

    async def list_resumable(self) -> list[FilmJobRecord]:
        rows = await self._repo.list_resumable_film_jobs()
        return [FilmJobRecord.from_dict(row) for row in rows]

    async def reconcile_interrupted_jobs(self) -> list[str]:
        return await self._repo.reconcile_interrupted_film_jobs()

    async def update(self, film_job_id: str, **fields: Any) -> FilmJobRecord | None:
        row = await self._repo._update_film_job_row(film_job_id, fields)
        return FilmJobRecord.from_dict(row) if row is not None else None

    async def delete(self, film_job_id: str) -> bool:
        return await self._repo.delete_film_job(film_job_id)
