"""Cycle 5 tests for long-video persistence, crash recovery, CIELAB drift, and reel A/V sync."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic import command
from alembic.config import Config as AlembicConfig
from PIL import Image, ImageDraw
from pydantic import ValidationError
from rigslate_server.compiler.workflow_compiler import WorkflowCompiler
from rigslate_server.config import AppConfig
from rigslate_server.db.database import Database
from rigslate_server.db.repositories import FilmJobRepository, Repository, ShotRepository
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.errors import (
    ConflictError,
    RequestValidationError,
    ResourceNotFoundError,
    ResourceOwnershipError,
)
from rigslate_server.main import create_app
from rigslate_server.media import ffmpeg as ffmpeg_mod
from rigslate_server.media.ffmpeg import (
    TimelineClipSpec,
    detect_audio_volume,
    ensure_project_dirs,
    export_rough_cut_reel,
    find_ffmpeg,
    match_frame_color_lab,
    match_frame_color_lab_async,
    probe_av_sync,
)
from rigslate_server.queue.worker import RenderQueueWorker
from rigslate_server.schemas import (
    FilmPlanRequest,
    PlannedShotBeat,
    RenderRequest,
    ShotParams,
    TakeExtendRequest,
)
from rigslate_server.ws_hub import EventHub

_TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})


def _glob_matching(directory: Path, pattern: str) -> list[Path]:
    return list(directory.glob(pattern))


def _is_file_sync(path: Path) -> bool:
    return path.is_file()


def _escape_ini_value(value: str) -> str:
    return value.replace("%", "%%")


def _build_alembic_config(repo_root: Path, db_path: Path) -> AlembicConfig:
    server_root = repo_root / "apps" / "server"
    cfg = AlembicConfig(str(server_root / "alembic.ini"))
    cfg.set_main_option("script_location", _escape_ini_value(str(server_root / "alembic")))
    sqlite_url = f"sqlite:///{db_path.resolve().as_posix()}"
    cfg.set_main_option("sqlalchemy.url", _escape_ini_value(sqlite_url))
    cfg.attributes["configure_logger"] = False
    return cfg


def _query_alembic_revision(db_path: Path) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT version_num FROM alembic_version;").fetchone()
    assert row is not None
    return str(row[0])


def _query_table_names(db_path: Path) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table';").fetchall()
    return {str(row[0]) for row in rows}


def _query_table_columns(db_path: Path, table_name: str) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    return {str(row[1]) for row in rows}


def _query_table_indexes(db_path: Path, table_name: str) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(f"PRAGMA index_list({table_name});").fetchall()
    return {str(row[1]) for row in rows}


def _load_presets_by_id(repo_root: Path) -> dict[str, dict[str, Any]]:
    raw: Any = json.loads((repo_root / "registry" / "presets.json").read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    return {str(item["id"]): dict(item) for item in raw}


def _create_textured_frame(
    path: Path,
    *,
    width: int = 320,
    height: int = 180,
    rgb_bias: tuple[int, int, int] = (0, 0, 0),
    contrast_scale: float = 1.0,
) -> Path:
    img = Image.new("RGB", (width, height))
    pixels = img.load()
    assert pixels is not None

    def _adjust(channel: int, bias: int) -> int:
        scaled = round((channel - 128) * contrast_scale + 128 + bias)
        return max(0, min(255, scaled))

    for y in range(height):
        for x in range(width):
            base_r = 40 + int(95 * (x / max(1, width - 1)))
            base_g = 62 + int(80 * (y / max(1, height - 1)))
            base_b = 115 + int(70 * ((width - 1 - x) / max(1, width - 1)))
            pixels[x, y] = (
                _adjust(base_r, rgb_bias[0]),
                _adjust(base_g, rgb_bias[1]),
                _adjust(base_b, rgb_bias[2]),
            )

    draw = ImageDraw.Draw(img)
    draw.rectangle(
        (width // 5, height // 5, width // 2, height - height // 5),
        fill=(
            _adjust(165, rgb_bias[0]),
            _adjust(110, rgb_bias[1]),
            _adjust(68, rgb_bias[2]),
        ),
    )
    draw.ellipse(
        (width // 2 + 12, height // 4, width - 24, height - height // 4),
        fill=(
            _adjust(55, rgb_bias[0]),
            _adjust(142, rgb_bias[1]),
            _adjust(126, rgb_bias[2]),
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


class _RecordingMockAdapter(MockEngineAdapter):
    """MockEngineAdapter subclass recording every submitted client_id."""

    def __init__(self, *, work_dir: Path, step_delay_sec: float = 0.005) -> None:
        super().__init__(work_dir=work_dir, step_delay_sec=step_delay_sec)
        self.submitted_client_ids: list[str] = []

    async def submit(self, graph: dict[str, Any], *, client_id: str) -> str:
        self.submitted_client_ids.append(client_id)
        return await super().submit(graph, client_id=client_id)


class _RecordingWebSocket:
    """Minimal WebSocket double capturing EventHub JSON envelopes."""

    def __init__(self) -> None:
        self.accepted = False
        self.events: list[dict[str, Any]] = []

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, data: dict[str, Any]) -> None:
        self.events.append(data)


async def _wait_for_take_terminal(
    repo: Repository,
    take_id: str,
    *,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_take: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        take = await repo.get_take(take_id)
        last_take = take
        if str(take["status"]) in _TERMINAL_TAKE_STATUSES:
            return take
        await asyncio.sleep(0.03)
    raise AssertionError(
        f"Take {take_id} did not reach terminal state within {timeout_sec}s; last={last_take}"
    )


async def _generate_audible_mp4(
    dest_path: Path,
    *,
    duration_sec: float = 1.0,
    fps: int = 24,
    width: int = 320,
    height: int = 180,
    freq_hz: int = 440,
    volume: float = 0.25,
    color_hex: str = "24528c",
) -> Path:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x{color_hex}:s={width}x{height}:r={fps}:d={duration_sec:.3f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq_hz}:sample_rate=48000:duration={duration_sec:.3f}",
        "-af",
        f"volume={volume:.3f},aformat=channel_layouts=stereo",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-shortest",
        str(dest_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate()
    assert proc.returncode == 0, stderr_bytes.decode("utf-8", errors="replace")
    assert await asyncio.to_thread(_is_file_sync, dest_path)
    return dest_path


@pytest.mark.asyncio
async def test_alembic_0003_roundtrip_schema_indexes_and_constraints(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "alembic_cycle5_roundtrip.db"
    alembic_cfg = _build_alembic_config(repo_root, db_path)

    # 1. Start at 0001 and verify Cycle 5 objects do not exist yet.
    await asyncio.to_thread(command.upgrade, alembic_cfg, "0001_initial_schema")
    assert _query_alembic_revision(db_path) == "0001_initial_schema"
    assert "film_jobs" not in _query_table_names(db_path)
    assert "anchor_frame_asset_id" not in _query_table_columns(db_path, "shots")

    # 2. Upgrade to 0002 and seed baseline rows that must survive 0002 -> 0003 -> 0002 -> head.
    await asyncio.to_thread(command.upgrade, alembic_cfg, "0002_cycle3_audio_and_chaining")
    assert _query_alembic_revision(db_path) == "0002_cycle3_audio_and_chaining"
    assert "film_jobs" not in _query_table_names(db_path)
    assert "anchor_frame_asset_id" not in _query_table_columns(db_path, "shots")

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            INSERT INTO projects (
                id, name, slug, root_dir, default_aspect_ratio, default_fps, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "proj_c5_mig",
                "Cycle 5 Migration Film",
                "cycle-5-migration-film",
                str(tmp_path / "cycle-5-migration-film"),
                "16:9",
                16,
                "2026-04-15T00:00:00.000000Z",
                "2026-04-15T00:00:00.000000Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO assets (
                id, project_id, kind, rel_path, sha256, width, height,
                duration_ms, fps, file_size_bytes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
            """,
            (
                "asset_anchor_01",
                "proj_c5_mig",
                "start_frame",
                "inputs/frames/anchor.png",
                "a" * 64,
                320,
                180,
                1024,
                "2026-04-15T00:00:00.000000Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO shots (
                id, project_id, title, sort_order, start_frame_asset_id,
                prompt, negative_prompt, preset_id, params_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "shot_c5_01",
                "proj_c5_mig",
                "Opening Shot",
                0,
                "asset_anchor_01",
                "Wide establishing canyon sunrise",
                "",
                "dolly_push_in",
                "{}",
                "2026-04-15T00:00:00.000000Z",
                "2026-04-15T00:00:00.000000Z",
            ),
        )
        conn.commit()

    # 3. Upgrade to 0003 and verify film_jobs table, index, anchor_frame_asset_id, and CHECKs.
    await asyncio.to_thread(command.upgrade, alembic_cfg, "0003_cycle5_film_jobs_and_long_video")
    assert _query_alembic_revision(db_path) == "0003_cycle5_film_jobs_and_long_video"
    assert "film_jobs" in _query_table_names(db_path)
    assert "idx_film_jobs_project_status" in _query_table_indexes(db_path, "film_jobs")
    assert "anchor_frame_asset_id" in _query_table_columns(db_path, "shots")

    expected_film_job_cols = {
        "id",
        "project_id",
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
        "plan_json",
        "shot_ids_json",
        "status",
        "current_shot_index",
        "completed_shots_count",
        "total_shots_count",
        "estimated_total_seconds",
        "final_export_asset_id",
        "error_message",
        "created_at",
        "updated_at",
        "completed_at",
    }
    assert expected_film_job_cols.issubset(_query_table_columns(db_path, "film_jobs"))

    insert_film_sql = """
        INSERT INTO film_jobs (
            id, project_id, title, prompt, target_duration_sec,
            status, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            "UPDATE shots SET anchor_frame_asset_id = ? WHERE id = ?",
            ("asset_anchor_01", "shot_c5_01"),
        )
        # Boundary durations 5 and 180 are accepted.
        conn.execute(
            insert_film_sql,
            (
                "film_min_5s",
                "proj_c5_mig",
                "Micro Cut",
                "Five-second establishing shot",
                5,
                "planned",
                "2026-04-15T00:00:00.000000Z",
                "2026-04-15T00:00:00.000000Z",
            ),
        )
        conn.execute(
            insert_film_sql,
            (
                "film_max_180s",
                "proj_c5_mig",
                "Three Minute Short",
                "Full three-minute narrative sequence",
                180,
                "queued",
                "2026-04-15T00:00:01.000000Z",
                "2026-04-15T00:00:01.000000Z",
            ),
        )
        conn.commit()

        # Out-of-range durations 4 and 181 must fail the CHECK constraint.
        for bad_id, bad_duration in (("film_too_short", 4), ("film_too_long", 181)):
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    insert_film_sql,
                    (
                        bad_id,
                        "proj_c5_mig",
                        "Invalid Duration",
                        "Rejected by CHECK constraint",
                        bad_duration,
                        "planned",
                        "2026-04-15T00:00:02.000000Z",
                        "2026-04-15T00:00:02.000000Z",
                    ),
                )

        # Invalid status values must fail the CHECK constraint.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                insert_film_sql,
                (
                    "film_bad_status",
                    "proj_c5_mig",
                    "Invalid Status",
                    "Rejected by status CHECK constraint",
                    30,
                    "archived",
                    "2026-04-15T00:00:03.000000Z",
                    "2026-04-15T00:00:03.000000Z",
                ),
            )

    # 4. Downgrade cleanly back to 0002 and verify Cycle 5 objects are dropped while data stays.
    await asyncio.to_thread(command.downgrade, alembic_cfg, "0002_cycle3_audio_and_chaining")
    assert _query_alembic_revision(db_path) == "0002_cycle3_audio_and_chaining"
    assert "film_jobs" not in _query_table_names(db_path)
    assert "anchor_frame_asset_id" not in _query_table_columns(db_path, "shots")
    with sqlite3.connect(db_path) as conn:
        preserved_shot = conn.execute(
            "SELECT title FROM shots WHERE id = ?",
            ("shot_c5_01",),
        ).fetchone()
        assert preserved_shot is not None
        assert preserved_shot[0] == "Opening Shot"

    # 5. Re-upgrade cleanly to head (0004) and verify all Cycle 5 objects work again.
    await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
    assert _query_alembic_revision(db_path) == "0004_cycle6_audio_assets_and_finishing"
    assert "film_jobs" in _query_table_names(db_path)
    assert "idx_film_jobs_project_status" in _query_table_indexes(db_path, "film_jobs")
    assert "anchor_frame_asset_id" in _query_table_columns(db_path, "shots")

    db = Database(db_path)
    film_repo = FilmJobRepository(db)
    re_created = await film_repo.create(
        project_id="proj_c5_mig",
        title="Restored Film Job",
        prompt="Verified after 0003 re-upgrade",
        target_duration_sec=60,
        status="queued",
    )
    assert re_created.target_duration_sec == 60
    assert re_created.status == "queued"

    shot_repo = ShotRepository(db)
    updated_shot = await shot_repo.update("shot_c5_01", anchor_frame_asset_id="asset_anchor_01")
    assert updated_shot is not None
    assert updated_shot.anchor_frame_asset_id == "asset_anchor_01"


@pytest.mark.asyncio
async def test_film_job_repository_crud_list_resumable_and_reconciliation(
    db: Database,
    repo: Repository,
    tmp_path: Path,
) -> None:
    film_repo = FilmJobRepository(db)
    proj_a = await repo.create_project(
        project_id="proj_film_a",
        name="Film A",
        slug="film-a",
        root_dir=str(tmp_path / "film-a"),
    )
    proj_b = await repo.create_project(
        project_id="proj_film_b",
        name="Film B",
        slug="film-b",
        root_dir=str(tmp_path / "film-b"),
    )
    export_asset_a = await repo.create_asset(
        asset_id="asset_export_a",
        project_id=proj_a["id"],
        kind="timeline_export",
        rel_path="exports/film_a.mp4",
        sha256="1" * 64,
        file_size_bytes=4096,
    )
    export_asset_b = await repo.create_asset(
        asset_id="asset_export_b",
        project_id=proj_b["id"],
        kind="timeline_export",
        rel_path="exports/film_b.mp4",
        sha256="2" * 64,
        file_size_bytes=4096,
    )

    beats = [
        PlannedShotBeat(
            index=0,
            title="Act 1 Opening",
            beat_role="establishing",
            prompt="Wide alpine sunrise over mist",
            preset_id="dolly_push_in",
            duration_sec=5,
            chain_from_previous=False,
            audio_prompt="wind through pines",
            estimated_seconds=45,
        ),
        PlannedShotBeat(
            index=1,
            title="Act 1 Push",
            beat_role="continuation",
            prompt="Continue gliding forward toward the cabin",
            preset_id="dolly_push_in",
            duration_sec=5,
            chain_from_previous=True,
            audio_prompt="crunching footsteps on frost",
            estimated_seconds=45,
        ),
    ]

    created = await film_repo.create(
        film_job_id="film_crud_01",
        project_id=proj_a["id"],
        title="Alpine Short",
        prompt="A quiet morning ascent to a mountain cabin",
        visual_style="live_action_realism",
        target_duration_sec=180,
        aspect_ratio="16:9",
        output_resolution="1080p",
        upscale_engine="seedvr2_3b",
        audio_mode="mmaudio",
        audio_crossfade_ms=150,
        engine_backend="wan22_i2v",
        character_ref_asset_ids=["char_ref_1"],
        plan=beats,
        shot_ids=["shot_1", "shot_2"],
        status="planned",
        estimated_total_seconds=90,
    )
    assert created.id == "film_crud_01"
    assert created.target_duration_sec == 180
    assert created.total_shots_count == 2
    assert created.character_ref_asset_ids == ["char_ref_1"]
    assert created.shot_ids == ["shot_1", "shot_2"]
    assert len(created.plan) == 2
    assert created.plan[1]["chain_from_previous"] is True

    fetched = await film_repo.get("film_crud_01", project_id=proj_a["id"])
    assert fetched == created
    assert await film_repo.get("film_missing") is None

    with pytest.raises(ResourceOwnershipError):
        await film_repo.get("film_crud_01", project_id=proj_b["id"])

    with pytest.raises(ConflictError):
        await film_repo.create(
            film_job_id="film_crud_01",
            project_id=proj_a["id"],
            title="Duplicate ID",
            prompt="Should fail on primary key conflict",
        )

    with pytest.raises(ResourceNotFoundError):
        await film_repo.create(
            project_id="proj_nonexistent",
            title="Orphan Job",
            prompt="Missing project",
        )

    with pytest.raises(RequestValidationError):
        await film_repo.create(
            project_id=proj_a["id"],
            title="Too Long",
            prompt="Duration exceeds 180 seconds",
            target_duration_sec=181,
        )

    updated = await film_repo.update(
        "film_crud_01",
        status="completed",
        current_shot_index=2,
        completed_shots_count=2,
        shot_ids=["shot_1", "shot_2", "shot_3"],
        final_export_asset_id=export_asset_a["id"],
        completed_at="2026-04-15T12:00:00.000000Z",
    )
    assert updated is not None
    assert updated.status == "completed"
    assert updated.completed_shots_count == 2
    assert updated.shot_ids == ["shot_1", "shot_2", "shot_3"]
    assert updated.final_export_asset_id == export_asset_a["id"]
    assert updated.completed_at == "2026-04-15T12:00:00.000000Z"

    with pytest.raises(ResourceOwnershipError):
        await film_repo.update("film_crud_01", final_export_asset_id=export_asset_b["id"])

    with pytest.raises(RequestValidationError):
        await film_repo.update("film_crud_01", nonexistent_field="bad")

    assert await film_repo.update("film_missing", status="paused") is None

    # Create a job in every status to verify list_by_project, list_resumable, and reconciliation.
    other_project_job = await film_repo.create(
        film_job_id="film_other_proj",
        project_id=proj_b["id"],
        title="Other Project Film",
        prompt="Isolated to project B",
        status="planned",
    )
    assert [j.id for j in await film_repo.list_by_project(proj_b["id"])] == [other_project_job.id]

    status_jobs: dict[str, Any] = {}
    for st in (
        "planned",
        "queued",
        "running",
        "exporting",
        "completed",
        "paused",
        "cancelled",
        "failed",
    ):
        status_jobs[st] = await film_repo.create(
            film_job_id=f"film_state_{st}",
            project_id=proj_a["id"],
            title=f"Job {st}",
            prompt=f"Film job in {st} state",
            status=st,
        )

    resumable_before = await film_repo.list_resumable()
    assert [job.id for job in resumable_before] == [
        "film_state_queued",
        "film_state_running",
        "film_state_exporting",
    ]

    untouched_timestamps = {
        st: status_jobs[st].updated_at
        for st in ("planned", "queued", "completed", "paused", "cancelled", "failed")
    }

    reconciled_ids = await film_repo.reconcile_interrupted_jobs()
    assert reconciled_ids == ["film_state_running", "film_state_exporting"]

    for recovered_state in ("running", "exporting"):
        recovered = await film_repo.get(f"film_state_{recovered_state}")
        assert recovered is not None
        assert recovered.status == "queued"

    for preserved_state, expected_updated_at in untouched_timestamps.items():
        preserved = await film_repo.get(f"film_state_{preserved_state}")
        assert preserved is not None
        assert preserved.status == preserved_state
        assert preserved.updated_at == expected_updated_at

    # Running reconciliation again must be a no-op once interrupted jobs are queued.
    assert await film_repo.reconcile_interrupted_jobs() == []

    # Delete behavior.
    assert await film_repo.delete("film_crud_01") is True
    assert await film_repo.delete("film_crud_01") is False
    assert await film_repo.get("film_crud_01") is None


def test_three_minute_auto_extend_and_film_duration_schema_validation() -> None:
    # 36 extensions * 5s per segment = 180s (3 minutes) ceiling.
    params_max = ShotParams(auto_extend_count=36)
    assert params_max.auto_extend_count == 36
    assert ShotParams(auto_extend_count=0).auto_extend_count == 0

    render_max = RenderRequest(auto_extend_count=36)
    assert render_max.auto_extend_count == 36
    assert RenderRequest().auto_extend_count is None

    extend_max = TakeExtendRequest(auto_extend_count=36)
    assert extend_max.auto_extend_count == 36
    assert TakeExtendRequest().auto_extend_count == 0

    for bad_value in (37, -1):
        with pytest.raises(ValidationError):
            ShotParams(auto_extend_count=bad_value)
        with pytest.raises(ValidationError):
            RenderRequest(auto_extend_count=bad_value)
        with pytest.raises(ValidationError):
            TakeExtendRequest(auto_extend_count=bad_value)

    plan_min = FilmPlanRequest(prompt="Short teaser sequence", target_duration_sec=5)
    plan_max = FilmPlanRequest(prompt="Three-minute continuous film", target_duration_sec=180)
    assert plan_min.target_duration_sec == 5
    assert plan_max.target_duration_sec == 180

    for bad_duration in (4, 181):
        with pytest.raises(ValidationError):
            FilmPlanRequest(prompt="Invalid length film", target_duration_sec=bad_duration)


@pytest.mark.asyncio
async def test_cielab_color_and_luminance_drift_matching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anchor_path = _create_textured_frame(
        tmp_path / "anchor.png",
        width=320,
        height=180,
        rgb_bias=(0, 0, 0),
        contrast_scale=1.0,
    )
    # Simulate cumulative multi-segment exposure brighten and warm color tint drift.
    drifted_path = _create_textured_frame(
        tmp_path / "drifted.png",
        width=320,
        height=180,
        rgb_bias=(48, 30, -34),
        contrast_scale=1.18,
    )

    out_default = tmp_path / "matched_default.png"
    metrics = match_frame_color_lab(drifted_path, anchor_path, out_default)
    assert metrics["strength"] == pytest.approx(0.65, abs=1e-4)
    assert metrics["delta_e_before"] > 12.0
    assert metrics["delta_e_after"] < metrics["delta_e_before"] * 0.5
    assert out_default.is_file()
    with Image.open(out_default) as matched_img:
        assert matched_img.size == (320, 180)
    assert await asyncio.to_thread(_glob_matching, tmp_path, "*.tmp.png") == []

    # Async wrapper and atomic in-place write.
    inplace_copy = tmp_path / "drifted_inplace.png"
    inplace_copy.write_bytes(drifted_path.read_bytes())
    async_metrics = await match_frame_color_lab_async(
        inplace_copy,
        anchor_path,
        inplace_copy,
        strength=0.8,
    )
    assert async_metrics["strength"] == pytest.approx(0.8, abs=1e-4)
    assert async_metrics["delta_e_after"] < async_metrics["delta_e_before"] * 0.5
    with Image.open(inplace_copy) as inplace_img:
        assert inplace_img.size == (320, 180)
    assert await asyncio.to_thread(_glob_matching, tmp_path, "*.tmp.png") == []

    # strength=0.0 must produce zero shift and preserve exact source bytes.
    out_zero = tmp_path / "matched_zero.png"
    zero_metrics = match_frame_color_lab(drifted_path, anchor_path, out_zero, strength=0.0)
    assert zero_metrics["strength"] == 0.0
    assert zero_metrics["delta_e_after"] == zero_metrics["delta_e_before"]
    assert zero_metrics["after_l_mean"] == zero_metrics["before_l_mean"]
    assert out_zero.read_bytes() == drifted_path.read_bytes()

    # Out-of-range numeric strengths clamp cleanly to [0.0, 1.0].
    out_neg = tmp_path / "matched_neg.png"
    neg_metrics = match_frame_color_lab(drifted_path, anchor_path, out_neg, strength=-0.75)
    assert neg_metrics["strength"] == 0.0
    assert neg_metrics["delta_e_after"] == neg_metrics["delta_e_before"]
    assert out_neg.read_bytes() == drifted_path.read_bytes()

    out_high = tmp_path / "matched_high.png"
    high_metrics = match_frame_color_lab(drifted_path, anchor_path, out_high, strength=2.5)
    assert high_metrics["strength"] == 1.0
    assert high_metrics["delta_e_after"] < high_metrics["delta_e_before"] * 0.5

    # Non-finite or boolean strengths must raise ValueError; missing files raise FileNotFoundError.
    for invalid_strength in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            match_frame_color_lab(drifted_path, anchor_path, out_zero, strength=invalid_strength)
    with pytest.raises(ValueError):
        match_frame_color_lab(drifted_path, anchor_path, out_zero, strength=True)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        match_frame_color_lab(tmp_path / "missing.png", anchor_path, out_zero)
    with pytest.raises(FileNotFoundError):
        match_frame_color_lab(drifted_path, tmp_path / "missing.png", out_zero)

    # Identical source and anchor yields zero Delta E.
    out_same = tmp_path / "matched_same.png"
    same_metrics = match_frame_color_lab(anchor_path, anchor_path, out_same, strength=0.65)
    assert same_metrics["delta_e_before"] == 0.0
    assert same_metrics["delta_e_after"] == 0.0

    # Verify the pure-Python CIELAB fallback achieves the same drift reduction guarantee.
    monkeypatch.setattr(ffmpeg_mod, "_get_cms_lab_transforms", lambda: None)
    out_py = tmp_path / "matched_python_fallback.png"
    py_metrics = match_frame_color_lab(drifted_path, anchor_path, out_py, strength=0.65)
    assert py_metrics["delta_e_before"] > 12.0
    assert py_metrics["delta_e_after"] < py_metrics["delta_e_before"] * 0.5
    with Image.open(out_py) as py_img:
        assert py_img.size == (320, 180)
    assert await asyncio.to_thread(_glob_matching, tmp_path, "*.tmp.png") == []


@pytest.mark.asyncio
async def test_crash_restart_worker_recovery_end_to_end(
    isolated_config: AppConfig,
    repo_root: Path,
    make_png_bytes: Callable[..., bytes],
) -> None:
    isolated_config.ensure_directories()
    db = Database(isolated_config.resolved_db_path)
    await db.initialize()
    repo = Repository(db)
    film_repo = FilmJobRepository(db)

    project_root = isolated_config.resolved_projects_root / "crash-resume-proj"
    await ensure_project_dirs(project_root)
    project = await repo.create_project(
        project_id="proj_crash_01",
        name="Crash Resume Project",
        slug="crash-resume-proj",
        root_dir=str(project_root),
    )

    start_frame_rel = "inputs/frames/opening.png"
    start_frame_path = project_root / start_frame_rel
    png_bytes = make_png_bytes(width=320, height=180, color=(48, 86, 134))
    start_frame_path.write_bytes(png_bytes)
    start_asset = await repo.create_asset(
        asset_id="asset_start_crash",
        project_id=project["id"],
        kind="start_frame",
        rel_path=start_frame_rel,
        sha256=hashlib.sha256(png_bytes).hexdigest(),
        width=320,
        height=180,
        file_size_bytes=len(png_bytes),
    )

    done_mp4_rel = "takes/take_done_prior.mp4"
    done_mp4_path = project_root / done_mp4_rel
    await _generate_audible_mp4(done_mp4_path, duration_sec=0.5)
    done_mp4_bytes = done_mp4_path.read_bytes()
    done_asset = await repo.create_asset(
        asset_id="asset_done_prior",
        project_id=project["id"],
        kind="rendered_take",
        rel_path=done_mp4_rel,
        sha256=hashlib.sha256(done_mp4_bytes).hexdigest(),
        width=320,
        height=180,
        duration_ms=500,
        fps=24.0,
        file_size_bytes=len(done_mp4_bytes),
    )

    shot_params_json = ShotParams(
        duration_sec=3,
        fps=16,
        engine_backend="wan22_i2v",
        audio_mode="off",
    ).model_dump_json()
    shot = await repo.create_shot(
        shot_id="shot_crash_01",
        project_id=project["id"],
        title="Harbor Dusk Push",
        start_frame_asset_id=start_asset["id"],
        prompt="Slow dolly push across misty harbor lights",
        preset_id="dolly_push_in",
        params_json=shot_params_json,
    )

    # Seed 1 already-completed take, 1 interrupted running take, and 1 interrupted postprocessing.
    completed_take = await repo.create_take(
        take_id="take_done_prior",
        shot_id=shot["id"],
        tier_profile="tier_mid_12g",
        engine_id="mock",
        seed=101,
        workflow_hash="1" * 64,
        resolved_params_json=json.dumps({"duration_sec": 3, "fps": 16, "marker": "untouched"}),
        status="completed",
    )
    await repo.update_take(
        completed_take["id"],
        {
            "asset_id": done_asset["id"],
            "render_duration_ms": 1234,
            "completed_at": "2026-04-15T08:00:00.000000Z",
        },
    )

    running_take = await repo.create_take(
        take_id="take_interrupted_run",
        shot_id=shot["id"],
        tier_profile="tier_mid_12g",
        engine_id="mock",
        seed=202,
        workflow_hash="2" * 64,
        resolved_params_json=json.dumps({"duration_sec": 3, "fps": 16}),
        status="running",
    )
    postproc_take = await repo.create_take(
        take_id="take_interrupted_post",
        shot_id=shot["id"],
        tier_profile="tier_mid_12g",
        engine_id="mock",
        seed=303,
        workflow_hash="3" * 64,
        resolved_params_json=json.dumps({"duration_sec": 3, "fps": 16}),
        status="postprocessing",
    )

    interrupted_film = await film_repo.create(
        film_job_id="film_interrupted_run",
        project_id=project["id"],
        title="Interrupted 3-Min Film",
        prompt="Long harbour sequence interrupted mid-render",
        target_duration_sec=60,
        status="running",
    )
    completed_film = await film_repo.create(
        film_job_id="film_already_done",
        project_id=project["id"],
        title="Completed Film",
        prompt="Already finished before crash",
        target_duration_sec=30,
        status="completed",
    )

    # Boot a fresh RenderQueueWorker against the pre-populated SQLite DB.
    presets = _load_presets_by_id(repo_root)
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    adapter = _RecordingMockAdapter(
        work_dir=isolated_config.home_dir / "crash_recovery_mock",
        step_delay_sec=0.005,
    )
    hub = EventHub()
    ws_recorder = _RecordingWebSocket()
    await hub.connect(ws_recorder)  # type: ignore[arg-type]

    worker = RenderQueueWorker(
        repo=repo,
        adapter=adapter,
        hub=hub,
        config=isolated_config,
        preset_lookup=presets.get,
        compiler=compiler,
    )

    await worker.start()
    try:
        assert worker.last_reconciled_take_ids == [
            running_take["id"],
            postproc_take["id"],
        ]
        assert completed_take["id"] not in worker.last_reconciled_take_ids
        assert worker.last_reconciled_film_job_ids == [interrupted_film.id]

        recovered_film = await film_repo.get(interrupted_film.id)
        assert recovered_film is not None
        assert recovered_film.status == "queued"

        untouched_film = await film_repo.get(completed_film.id)
        assert untouched_film is not None
        assert untouched_film.status == "completed"

        final_run = await _wait_for_take_terminal(repo, running_take["id"])
        final_post = await _wait_for_take_terminal(repo, postproc_take["id"])
        assert final_run["status"] == "completed"
        assert final_post["status"] == "completed"
        assert final_run["asset_id"] is not None
        assert final_post["asset_id"] is not None

        run_params = json.loads(str(final_run["resolved_params_json"]))
        post_params = json.loads(str(final_post["resolved_params_json"]))
        assert run_params.get("crash_recovered") is True
        assert post_params.get("crash_recovered") is True

        # Verify the previously completed take was never duplicated or re-rendered.
        still_done = await repo.get_take(completed_take["id"])
        assert still_done["status"] == "completed"
        assert still_done["asset_id"] == done_asset["id"]
        assert still_done["render_duration_ms"] == 1234
        assert still_done["completed_at"] == "2026-04-15T08:00:00.000000Z"
        done_params = json.loads(str(still_done["resolved_params_json"]))
        assert done_params.get("marker") == "untouched"
        assert "crash_recovered" not in done_params

        all_takes = await repo.list_takes_for_shot(shot["id"])
        assert len(all_takes) == 3

        assert f"rigslate-{running_take['id']}" in adapter.submitted_client_ids
        assert f"rigslate-{postproc_take['id']}" in adapter.submitted_client_ids
        assert f"rigslate-{completed_take['id']}" not in adapter.submitted_client_ids

        film_recovered_events = [ev for ev in ws_recorder.events if ev["type"] == "film.recovered"]
        assert len(film_recovered_events) == 1
        assert film_recovered_events[0]["payload"]["film_job_ids"] == [interrupted_film.id]
    finally:
        await worker.stop()


@pytest.mark.asyncio
async def test_anchor_frame_propagation_drift_metrics_and_chaining_idempotency(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
) -> None:
    adapter = _RecordingMockAdapter(
        work_dir=isolated_config.home_dir / "chain_anchor_mock",
        step_delay_sec=0.005,
    )
    app = create_app(config=isolated_config, adapter=adapter)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "Anchor Chain Test"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = str(project["id"])
        project_root = Path(str(project["root_dir"]))

        upload_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "anchor_start.png",
                    make_png_bytes(width=320, height=180, color=(28, 72, 146)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert upload_resp.status_code == 201
        anchor_asset_id = str(upload_resp.json()["id"])

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Mountain Ridge Glide",
                "start_frame_asset_id": anchor_asset_id,
                "prompt": "Continuous aerial glide along sunlit mountain ridge",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "audio_mode": "off",
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_resp.status_code == 201
        seg1_shot_id = str(shot_resp.json()["id"])

        render_resp = await client.post(
            f"/api/v1/shots/{seg1_shot_id}/render",
            json={
                "seed": 4201,
                "tier_override": "tier_mid_12g",
                "auto_extend_count": 2,
            },
        )
        assert render_resp.status_code == 202

        # Wait until all 3 chained segments exist and every take finishes cleanly.
        deadline = time.monotonic() + 45.0
        shots: list[dict[str, Any]] = []
        takes_by_shot: dict[str, list[dict[str, Any]]] = {}
        while time.monotonic() < deadline:
            shots_resp = await client.get(f"/api/v1/projects/{project_id}/shots")
            assert shots_resp.status_code == 200
            shots = shots_resp.json()
            if len(shots) == 3:
                all_done = True
                takes_by_shot = {}
                for s in shots:
                    t_resp = await client.get(f"/api/v1/shots/{s['id']}/takes")
                    assert t_resp.status_code == 200
                    t_list = t_resp.json()
                    takes_by_shot[str(s["id"])] = t_list
                    if not t_list or t_list[0]["status"] not in _TERMINAL_TAKE_STATUSES:
                        all_done = False
                if all_done:
                    break
            await asyncio.sleep(0.05)

        assert len(shots) == 3, f"Expected 3 chained shots, got {len(shots)}"
        seg1, seg2, seg3 = shots[0], shots[1], shots[2]
        take1 = takes_by_shot[str(seg1["id"])][0]
        take2 = takes_by_shot[str(seg2["id"])][0]
        take3 = takes_by_shot[str(seg3["id"])][0]

        assert take1["status"] == "completed"
        assert take2["status"] == "completed"
        assert take3["status"] == "completed"

        # Segment 2 and Segment 3 must both inherit anchor_frame_asset_id == seg1.start_frame.
        assert seg1["start_frame_asset_id"] == anchor_asset_id
        assert seg2["parent_shot_id"] == seg1["id"]
        assert seg2["parent_take_id"] == take1["id"]
        assert seg2["anchor_frame_asset_id"] == anchor_asset_id
        assert seg2["start_frame_asset_id"] != anchor_asset_id

        assert seg3["parent_shot_id"] == seg2["id"]
        assert seg3["parent_take_id"] == take2["id"]
        assert seg3["anchor_frame_asset_id"] == anchor_asset_id
        assert seg3["start_frame_asset_id"] != anchor_asset_id

        # Both chained child takes must record CIELAB drift_correction metrics.
        for child_take in (take2, take3):
            drift = child_take["resolved_params"].get("drift_correction")
            assert isinstance(drift, dict), f"Missing drift_correction in {child_take['id']}"
            assert isinstance(drift.get("delta_e_before"), (int, float))
            assert isinstance(drift.get("delta_e_after"), (int, float))
            assert float(drift["delta_e_before"]) >= 0.0
            assert float(drift["delta_e_after"]) >= 0.0
            assert drift.get("strength") == pytest.approx(0.65, abs=1e-4)

        # Re-invoking _chain_next_segment on already-extended takes must be strictly idempotent.
        state = app.state.rigslate
        seg1_row = await state.repo.get_shot(str(seg1["id"]))
        take1_row = await state.repo.get_take(str(take1["id"]))
        take1_asset = await state.repo.get_asset(str(take1["asset_id"]), project_id=project_id)
        project_row = await state.repo.get_project(project_id)
        preset = state.presets_cache[str(seg1_row["preset_id"])]
        take1_mp4 = project_root / str(take1_asset["rel_path"])

        await state.worker._chain_next_segment(
            take=take1_row,
            shot=seg1_row,
            project=project_row,
            project_root=project_root,
            preset=preset,
            final_mp4_path=take1_mp4,
            resolved_params=dict(take1["resolved_params"]),
            merged_params=dict(seg1["params"]),
            chain_remaining=2,
        )

        shots_after_retry = await state.repo.list_shots(project_id)
        assert len(shots_after_retry) == 3
        assert len(await state.repo.list_takes_for_shot(str(seg2["id"]))) == 1


@pytest.mark.asyncio
async def test_continuous_long_reel_15_clips_chunked_av_sync_and_loudness(
    tmp_path: Path,
) -> None:
    # Build 3 distinct audible source clips and assemble a 15-clip reel to cross the >12 clip
    # MKV chunking boundary in export_rough_cut_reel.
    source_clips = [
        await _generate_audible_mp4(
            tmp_path / "src_clip_0.mp4",
            duration_sec=1.0,
            fps=24,
            width=320,
            height=180,
            freq_hz=330,
            volume=0.14,
            color_hex="2a4d7a",
        ),
        await _generate_audible_mp4(
            tmp_path / "src_clip_1.mp4",
            duration_sec=1.0,
            fps=24,
            width=320,
            height=180,
            freq_hz=440,
            volume=0.35,
            color_hex="7a3d2a",
        ),
        await _generate_audible_mp4(
            tmp_path / "src_clip_2.mp4",
            duration_sec=1.0,
            fps=24,
            width=320,
            height=180,
            freq_hz=554,
            volume=0.22,
            color_hex="2a7a52",
        ),
    ]

    reel_clips = [TimelineClipSpec(source_path=source_clips[idx % 3]) for idx in range(15)]
    export_dir = tmp_path / "exports"
    dest_mp4 = export_dir / "long_reel_15_clips.mp4"

    result = await export_rough_cut_reel(
        reel_clips,
        dest_mp4,
        target_width=320,
        target_height=180,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        audio_crossfade_ms=150,
        normalize_loudness=True,
    )

    assert await asyncio.to_thread(_is_file_sync, dest_mp4)
    assert await asyncio.to_thread(_glob_matching, export_dir, "rigslate_reel_chunks_*") == []
    assert await asyncio.to_thread(_glob_matching, export_dir, "*.tmp.mp4") == []

    assert result["clip_count"] == 15
    assert result["audible_clip_count"] == 15
    assert result["has_audio"] is True
    assert result["audio_crossfade_ms"] == 150
    assert result["loudness_normalized"] is True
    assert result["av_sync_delta_ms"] is not None
    assert float(result["av_sync_delta_ms"]) <= 40.0
    assert 14000 <= int(result["duration_ms"]) <= 16000

    av_sync = await probe_av_sync(dest_mp4)
    assert av_sync["has_audio"] is True
    assert av_sync["av_sync_delta_ms"] is not None
    assert float(av_sync["av_sync_delta_ms"]) <= 40.0

    audio_info = await detect_audio_volume(dest_mp4)
    assert audio_info["has_audio"] is True
    assert audio_info["audible"] is True
    assert audio_info["codec_name"] == "aac"
    assert audio_info["sample_rate"] == 48000
    assert audio_info["channels"] == 2
    assert audio_info["mean_volume_db"] is not None
    assert float(audio_info["mean_volume_db"]) > -40.0
