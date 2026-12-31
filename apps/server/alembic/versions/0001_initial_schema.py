"""Initial RigSlate SQLite schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-01-01 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            slug TEXT NOT NULL UNIQUE,
            root_dir TEXT NOT NULL,
            default_aspect_ratio TEXT NOT NULL DEFAULT '16:9',
            default_fps INTEGER NOT NULL DEFAULT 16,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )

    op.execute(
        """
        CREATE TABLE assets (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            kind TEXT NOT NULL CHECK (
                kind IN (
                    'start_frame',
                    'character_ref',
                    'source_video',
                    'rendered_take',
                    'timeline_export'
                )
            ),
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
        CREATE TABLE shots (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            title TEXT NOT NULL,
            sort_order INTEGER NOT NULL DEFAULT 0,
            start_frame_asset_id TEXT REFERENCES assets(id) ON DELETE SET NULL,
            hero_take_id TEXT,
            prompt TEXT NOT NULL DEFAULT '',
            negative_prompt TEXT NOT NULL DEFAULT '',
            preset_id TEXT NOT NULL,
            params_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )

    op.execute(
        """
        CREATE TABLE takes (
            id TEXT PRIMARY KEY,
            shot_id TEXT NOT NULL REFERENCES shots(id) ON DELETE CASCADE,
            asset_id TEXT REFERENCES assets(id) ON DELETE SET NULL,
            thumbnail_rel_path TEXT,
            status TEXT NOT NULL CHECK (
                status IN (
                    'queued',
                    'preparing',
                    'running',
                    'postprocessing',
                    'completed',
                    'failed',
                    'cancelled'
                )
            ),
            tier_profile TEXT NOT NULL,
            engine_id TEXT NOT NULL,
            seed INTEGER NOT NULL,
            workflow_hash TEXT NOT NULL,
            resolved_params_json TEXT NOT NULL,
            error_code TEXT,
            error_message TEXT,
            peak_vram_mb INTEGER,
            render_duration_ms INTEGER,
            created_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT
        )
        """
    )

    op.execute(
        """
        CREATE TABLE installed_models (
            model_id TEXT PRIMARY KEY,
            kind TEXT NOT NULL CHECK (
                kind IN (
                    'dit',
                    'vae',
                    'text_encoder',
                    'clip_vision',
                    'camera_lora',
                    'distill_lora',
                    'image_gen',
                    'upscaler',
                    'interpolator'
                )
            ),
            filename TEXT NOT NULL,
            local_rel_path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            license TEXT NOT NULL,
            source_url TEXT NOT NULL,
            verified_at TEXT NOT NULL
        )
        """
    )

    op.execute("CREATE INDEX idx_assets_project_id ON assets(project_id)")
    op.execute("CREATE INDEX idx_assets_project_kind ON assets(project_id, kind)")
    op.execute("CREATE INDEX idx_shots_project_id ON shots(project_id)")
    op.execute("CREATE INDEX idx_shots_start_frame_asset_id ON shots(start_frame_asset_id)")
    op.execute("CREATE INDEX idx_takes_shot_id ON takes(shot_id)")
    op.execute("CREATE INDEX idx_takes_asset_id ON takes(asset_id)")
    op.execute("CREATE INDEX idx_takes_status_created_at ON takes(status, created_at)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_takes_status_created_at")
    op.execute("DROP INDEX IF EXISTS idx_takes_asset_id")
    op.execute("DROP INDEX IF EXISTS idx_takes_shot_id")
    op.execute("DROP INDEX IF EXISTS idx_shots_start_frame_asset_id")
    op.execute("DROP INDEX IF EXISTS idx_shots_project_id")
    op.execute("DROP INDEX IF EXISTS idx_assets_project_kind")
    op.execute("DROP INDEX IF EXISTS idx_assets_project_id")
    op.execute("DROP TABLE IF EXISTS installed_models")
    op.execute("DROP TABLE IF EXISTS takes")
    op.execute("DROP TABLE IF EXISTS shots")
    op.execute("DROP TABLE IF EXISTS assets")
    op.execute("DROP TABLE IF EXISTS projects")
