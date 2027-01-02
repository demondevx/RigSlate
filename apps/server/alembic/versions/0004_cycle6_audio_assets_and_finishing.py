"""Expand assets.kind for audio and subtitles, add FLF2V end_frame and film finishing columns.

Revision ID: 0004_cycle6_audio_assets_and_finishing
Revises: 0003_cycle5_film_jobs_and_long_video
Create Date: 2026-05-01 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0004_cycle6_audio_assets_and_finishing"
down_revision: str | Sequence[str] | None = "0003_cycle5_film_jobs_and_long_video"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _rebuild_assets_table(allowed_kinds_sql: str) -> None:
    """Rebuild SQLite assets table cleanly with foreign_keys paused outside a transaction."""
    with op.get_context().autocommit_block():
        op.execute("PRAGMA foreign_keys = OFF")
        try:
            op.execute("BEGIN")
            op.execute(
                f"""
                CREATE TABLE assets_new (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL CHECK (kind IN ({allowed_kinds_sql})),
                    rel_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    width INTEGER,
                    height INTEGER,
                    duration_ms INTEGER,
                    fps REAL,
                    file_size_bytes INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            op.execute(
                """
                INSERT INTO assets_new (
                    id, project_id, kind, rel_path, sha256,
                    width, height, duration_ms, fps, file_size_bytes, created_at
                )
                SELECT
                    id, project_id, kind, rel_path, sha256,
                    width, height, duration_ms, fps, file_size_bytes, created_at
                FROM assets
                """
            )
            op.execute("DROP TABLE assets")
            op.execute("ALTER TABLE assets_new RENAME TO assets")
            op.execute("CREATE INDEX idx_assets_project_id ON assets(project_id)")
            op.execute("CREATE INDEX idx_assets_project_kind ON assets(project_id, kind)")
            op.execute("COMMIT")
        except BaseException:
            op.execute("ROLLBACK")
            raise
        finally:
            op.execute("PRAGMA foreign_keys = ON")


def upgrade() -> None:
    _rebuild_assets_table(
        "'start_frame', 'character_ref', 'source_video', 'rendered_take', "
        "'timeline_export', 'voiceover', 'music', 'subtitle'"
    )
    op.execute(
        "ALTER TABLE shots ADD COLUMN end_frame_asset_id TEXT "
        "REFERENCES assets(id) ON DELETE SET NULL"
    )
    op.execute("ALTER TABLE film_jobs ADD COLUMN voiceover_script TEXT")
    op.execute("ALTER TABLE film_jobs ADD COLUMN voice_id TEXT NOT NULL DEFAULT 'bm_george'")
    op.execute("ALTER TABLE film_jobs ADD COLUMN music_prompt TEXT")
    op.execute("ALTER TABLE film_jobs ADD COLUMN lut_preset TEXT NOT NULL DEFAULT 'none'")
    op.execute("ALTER TABLE film_jobs ADD COLUMN subtitle_mode TEXT NOT NULL DEFAULT 'off'")
    op.execute("ALTER TABLE film_jobs ADD COLUMN delivery_aspect TEXT NOT NULL DEFAULT '16:9'")


def downgrade() -> None:
    op.execute("ALTER TABLE film_jobs DROP COLUMN delivery_aspect")
    op.execute("ALTER TABLE film_jobs DROP COLUMN subtitle_mode")
    op.execute("ALTER TABLE film_jobs DROP COLUMN lut_preset")
    op.execute("ALTER TABLE film_jobs DROP COLUMN music_prompt")
    op.execute("ALTER TABLE film_jobs DROP COLUMN voice_id")
    op.execute("ALTER TABLE film_jobs DROP COLUMN voiceover_script")
    op.execute("ALTER TABLE shots DROP COLUMN end_frame_asset_id")
    op.execute("DELETE FROM assets WHERE kind IN ('voiceover', 'music', 'subtitle')")
    _rebuild_assets_table(
        "'start_frame', 'character_ref', 'source_video', 'rendered_take', 'timeline_export'"
    )
