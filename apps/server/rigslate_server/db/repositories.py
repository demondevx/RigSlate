"""Typed async repository operations over the RigSlate SQLite database."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import aiosqlite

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
        "hero_take_id",
        "parent_shot_id",
        "parent_take_id",
        "prompt",
        "negative_prompt",
        "preset_id",
        "params_json",
    }
)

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


def _take_row_to_dict(row: aiosqlite.Row) -> dict[str, Any]:
    data = dict(row)
    data["has_audio"] = bool(data.get("has_audio", 0))
    data["chain_index"] = int(data.get("chain_index") or 0)
    return data


class Repository:
    """Data access layer for projects, assets, shots, takes, and installed models."""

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

            active_cursor = await conn.execute(
                """
                SELECT t.id, t.status
                FROM takes AS t
                JOIN shots AS s ON s.id = t.shot_id
                WHERE s.start_frame_asset_id = ?
                  AND t.status IN ('queued', 'preparing', 'running', 'postprocessing')
                LIMIT 1
                """,
                (asset_id,),
            )
            active_row = await active_cursor.fetchone()
            if active_row is not None:
                raise ConflictError(
                    f"Asset '{asset_id}' cannot be deleted while take '{active_row['id']}' "
                    f"is active ({active_row['status']})."
                )

            now = _utc_now_iso()
            await conn.execute(
                """
                UPDATE shots
                SET start_frame_asset_id = NULL, updated_at = ?
                WHERE project_id = ? AND start_frame_asset_id = ?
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

            try:
                await conn.execute(
                    """
                    INSERT INTO shots (
                        id,
                        project_id,
                        title,
                        sort_order,
                        start_frame_asset_id,
                        hero_take_id,
                        parent_shot_id,
                        parent_take_id,
                        prompt,
                        negative_prompt,
                        preset_id,
                        params_json,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        shot_id,
                        project_id,
                        title,
                        resolved_sort_order,
                        start_frame_asset_id,
                        parent_shot_id,
                        parent_take_id,
                        prompt,
                        negative_prompt,
                        preset_id,
                        params_json,
                        now,
                        now,
                    ),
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

    async def update_shot(
        self,
        shot_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        unknown_fields = set(updates.keys()) - _SHOT_UPDATE_FIELDS
        if unknown_fields:
            joined = ", ".join(sorted(unknown_fields))
            raise RequestValidationError(f"Unsupported shot update field(s): {joined}.")

        async with self.db.write_conn() as conn:
            shot_cursor = await conn.execute("SELECT * FROM shots WHERE id = ?", (shot_id,))
            shot_row = await shot_cursor.fetchone()
            if shot_row is None:
                raise ResourceNotFoundError(f"Shot '{shot_id}' was not found.")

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

    async def update_take(
        self,
        take_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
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
                raise ResourceNotFoundError(f"Take '{take_id}' was not found.")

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
