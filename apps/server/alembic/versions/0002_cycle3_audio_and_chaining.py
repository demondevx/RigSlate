"""Add Cycle 3 audio synthesis and shot chaining schema extensions.

Revision ID: 0002_cycle3_audio_and_chaining
Revises: 0001_initial_schema
Create Date: 2026-04-01 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0002_cycle3_audio_and_chaining"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE installed_models_new (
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
                    'interpolator',
                    'audio_gen'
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
    op.execute(
        """
        INSERT INTO installed_models_new (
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
        SELECT
            model_id,
            kind,
            filename,
            local_rel_path,
            sha256,
            size_bytes,
            license,
            source_url,
            verified_at
        FROM installed_models
        """
    )
    op.execute("DROP TABLE installed_models")
    op.execute("ALTER TABLE installed_models_new RENAME TO installed_models")

    op.execute(
        "ALTER TABLE shots ADD COLUMN parent_shot_id TEXT REFERENCES shots(id) ON DELETE SET NULL"
    )
    op.execute(
        "ALTER TABLE shots ADD COLUMN parent_take_id TEXT REFERENCES takes(id) ON DELETE SET NULL"
    )
    op.execute("CREATE INDEX idx_shots_parent_shot_id ON shots(parent_shot_id)")

    op.execute("ALTER TABLE takes ADD COLUMN has_audio INTEGER NOT NULL DEFAULT 0")
    op.execute("ALTER TABLE takes ADD COLUMN audio_mean_volume_db REAL")
    op.execute("ALTER TABLE takes ADD COLUMN chain_group_id TEXT")
    op.execute("ALTER TABLE takes ADD COLUMN chain_index INTEGER NOT NULL DEFAULT 0")
    op.execute("CREATE INDEX idx_takes_chain_group_id ON takes(chain_group_id, chain_index)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_takes_chain_group_id")
    op.execute("ALTER TABLE takes DROP COLUMN chain_index")
    op.execute("ALTER TABLE takes DROP COLUMN chain_group_id")
    op.execute("ALTER TABLE takes DROP COLUMN audio_mean_volume_db")
    op.execute("ALTER TABLE takes DROP COLUMN has_audio")

    op.execute("DROP INDEX IF EXISTS idx_shots_parent_shot_id")
    op.execute("ALTER TABLE shots DROP COLUMN parent_take_id")
    op.execute("ALTER TABLE shots DROP COLUMN parent_shot_id")

    op.execute(
        """
        CREATE TABLE installed_models_old (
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
    op.execute(
        """
        INSERT INTO installed_models_old (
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
        SELECT
            model_id,
            kind,
            filename,
            local_rel_path,
            sha256,
            size_bytes,
            license,
            source_url,
            verified_at
        FROM installed_models
        WHERE kind != 'audio_gen'
        """
    )
    op.execute("DROP TABLE installed_models")
    op.execute("ALTER TABLE installed_models_old RENAME TO installed_models")
