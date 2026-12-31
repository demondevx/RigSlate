"""Add Cycle 5 film_jobs table and shot anchor_frame_asset_id for long video.

Revision ID: 0003_cycle5_film_jobs_and_long_video
Revises: 0002_cycle3_audio_and_chaining
Create Date: 2026-04-15 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0003_cycle5_film_jobs_and_long_video"
down_revision: str | Sequence[str] | None = "0002_cycle3_audio_and_chaining"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE film_jobs (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            title TEXT NOT NULL,
            prompt TEXT NOT NULL,
            visual_style TEXT NOT NULL DEFAULT 'live_action_realism',
            target_duration_sec INTEGER NOT NULL CHECK (target_duration_sec BETWEEN 5 AND 180),
            aspect_ratio TEXT NOT NULL DEFAULT '16:9',
            output_resolution TEXT,
            upscale_engine TEXT NOT NULL DEFAULT 'seedvr2_3b',
            audio_mode TEXT NOT NULL DEFAULT 'mmaudio',
            audio_crossfade_ms INTEGER NOT NULL DEFAULT 150,
            engine_backend TEXT NOT NULL DEFAULT 'wan22_i2v',
            character_ref_asset_ids_json TEXT NOT NULL DEFAULT '[]',
            plan_json TEXT NOT NULL DEFAULT '[]',
            shot_ids_json TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL CHECK (
                status IN (
                    'planned',
                    'queued',
                    'running',
                    'exporting',
                    'completed',
                    'paused',
                    'failed',
                    'cancelled'
                )
            ),
            current_shot_index INTEGER NOT NULL DEFAULT 0,
            completed_shots_count INTEGER NOT NULL DEFAULT 0,
            total_shots_count INTEGER NOT NULL DEFAULT 0,
            estimated_total_seconds INTEGER NOT NULL DEFAULT 0,
            final_export_asset_id TEXT REFERENCES assets(id) ON DELETE SET NULL,
            error_message TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT
        )
        """
    )
    op.execute("CREATE INDEX idx_film_jobs_project_status ON film_jobs(project_id, status)")
    op.execute(
        "ALTER TABLE shots ADD COLUMN anchor_frame_asset_id TEXT "
        "REFERENCES assets(id) ON DELETE SET NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_film_jobs_project_status")
    op.execute("DROP TABLE IF EXISTS film_jobs")
    op.execute("ALTER TABLE shots DROP COLUMN anchor_frame_asset_id")
