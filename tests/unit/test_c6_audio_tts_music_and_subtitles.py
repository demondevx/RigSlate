"""Unit, FFmpeg, and live ASGI tests for Cycle 6 audio TTS, ACE-Step music, and subtitles."""

from __future__ import annotations

import ast
import asyncio
import json
import sqlite3
import struct
import sys
import time
import wave
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
import pytest
import yaml
from alembic import command
from alembic.config import Config as AlembicConfig
from PIL import Image
from rigslate_server.audio import kokoro_tts
from rigslate_server.audio.kokoro_tts import (
    KOKORO_SAMPLE_RATE,
    KOKORO_VOCAB,
    KOKORO_VOICES,
    load_safetensors_voice_tensor,
    phonemes_to_token_ids,
    synthesize_voiceover,
    text_to_kokoro_phonemes,
)
from rigslate_server.compiler.workflow_compiler import (
    ACESTEP15_FILENAME,
    ACESTEP15_MODEL_ID,
    ACESTEP15_SIGNATURE_PREFIX,
    ACESTEP15_TEMPLATE_NAME,
    MAX_MUSIC_BPM,
    MAX_MUSIC_DURATION_SEC,
    MAX_MUSIC_STEPS,
    MIN_MUSIC_BPM,
    MIN_MUSIC_DURATION_SEC,
    MIN_MUSIC_STEPS,
    WorkflowCompiler,
)
from rigslate_server.config import AppConfig
from rigslate_server.db.database import Database
from rigslate_server.db.repositories import Repository
from rigslate_server.errors import (
    ModelIntegrityError,
    ModelMissingError,
    RequestValidationError,
)
from rigslate_server.main import create_app
from rigslate_server.media.ffmpeg import (
    TimelineClipSpec,
    detect_audio_volume,
    export_rough_cut_reel,
    find_ffmpeg,
    probe_av_sync,
)
from rigslate_server.media.subtitles import (
    SubtitleSegment,
    format_srt,
    parse_srt,
    render_subtitle_overlay_png,
    render_title_slate_png,
    split_narration_into_sentences,
    write_srt_file,
)
from rigslate_server.supervisor.comfyui_supervisor import write_extra_model_paths_yaml

_TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})
_FORBIDDEN_GPL_AUDIO_PACKAGES = frozenset(
    {"espeak", "espeakng", "phonemizer", "cmudict", "kokoro_onnx"}
)
_EXPECTED_VOICE_IDS = frozenset(
    {"af_heart", "af_bella", "am_adam", "am_michael", "bf_emma", "bm_george"}
)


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


def _query_table_columns(db_path: Path, table_name: str) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    return {str(row[1]) for row in rows}


def _query_table_indexes(db_path: Path, table_name: str) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(f"PRAGMA index_list({table_name});").fetchall()
    return {str(row[1]) for row in rows}


def _write_safetensors_raw(path: Path, header: dict[str, Any], data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + data
    path.write_bytes(payload)
    return path


def _write_valid_voice_safetensors(
    path: Path,
    *,
    shape: tuple[int, ...] = (510, 1, 256),
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tensor = rng.uniform(-0.5, 0.5, size=shape).astype("<f4")
    raw = tensor.tobytes()
    header = {
        "voice": {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [0, len(raw)],
        }
    }
    _write_safetensors_raw(path, header, raw)
    return tensor.astype(np.float32)


def _inspect_wav_sync(wav_path: Path) -> dict[str, Any]:
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(samples * samples))) if samples.size > 0 else 0.0
    peak = float(np.max(np.abs(samples))) if samples.size > 0 else 0.0
    return {
        "channels": channels,
        "sampwidth": sampwidth,
        "framerate": framerate,
        "nframes": nframes,
        "duration_sec": nframes / float(framerate) if framerate > 0 else 0.0,
        "rms": rms,
        "peak": peak,
    }


def _read_text_sync(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _read_bytes_sync(path: Path) -> bytes:
    return path.read_bytes()


def _is_file_sync(path: Path) -> bool:
    return path.is_file()


async def _run_ffmpeg(args: list[str]) -> str:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH for media tests"
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate()
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")
    assert proc.returncode == 0, f"ffmpeg exited with code {proc.returncode}: {stderr_text}"
    return stderr_text


async def _generate_synthetic_video_with_sfx(
    dest_mp4: Path,
    *,
    color: str = "#16263b",
    duration_sec: float = 1.8,
    fps: int = 16,
    width: int = 320,
    height: int = 180,
    audio_freq_hz: int = 440,
    audio_gain_db: float = -12.0,
) -> Path:
    dest_mp4.parent.mkdir(parents=True, exist_ok=True)
    await _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={width}x{height}:r={fps}:d={duration_sec:.3f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={audio_freq_hz}:sample_rate=48000:duration={duration_sec:.3f}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            f"volume={audio_gain_db:.1f}dB,aformat=channel_layouts=stereo",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
            "-movflags",
            "+faststart",
            str(dest_mp4),
        ]
    )
    assert await asyncio.to_thread(_is_file_sync, dest_mp4)
    return dest_mp4


async def _generate_synthetic_audio_file(
    dest_path: Path,
    *,
    codec: str,
    sample_rate: int = 48000,
    channels: int = 2,
    duration_sec: float = 2.0,
    freq_hz: int = 220,
) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    await _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq_hz}:sample_rate={sample_rate}:duration={duration_sec:.3f}",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-c:a",
            codec,
            str(dest_path),
        ]
    )
    assert await asyncio.to_thread(_is_file_sync, dest_path)
    return dest_path


def _extract_frame_bottom_third_brightness_sync(frame_png: Path) -> float:
    with Image.open(frame_png) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32)
    height = arr.shape[0]
    bottom_band = arr[int(height * 0.65) :, :, :]
    return float(np.max(bottom_band))


async def _poll_take_until_terminal(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    *,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_take: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert resp.status_code == 200
        for take in resp.json():
            if take["id"] == take_id:
                last_take = take
                if take["status"] in _TERMINAL_TAKE_STATUSES:
                    return dict(take)
                break
        await asyncio.sleep(0.03)
    raise AssertionError(
        f"Take {take_id} did not reach terminal state within {timeout_sec}s; last={last_take}"
    )


# ---------------------------------------------------------------------------
# 1. ComfyUI extra_model_paths.yaml Coverage
# ---------------------------------------------------------------------------


def test_extra_model_paths_yaml_includes_frame_interpolation_and_audio_encoders(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models_store"
    dest_yaml = tmp_path / "home" / "extra_model_paths.yaml"

    written = write_extra_model_paths_yaml(models_dir, dest_yaml)
    assert written == dest_yaml
    assert dest_yaml.is_file()
    assert not dest_yaml.with_name(f"{dest_yaml.name}.tmp").exists()

    parsed = yaml.safe_load(dest_yaml.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    assert "rigslate" in parsed

    section = parsed["rigslate"]
    assert section["base_path"] == str(models_dir.resolve(strict=False))
    assert section["frame_interpolation"] == "frame_interpolation"
    assert section["audio_encoders"] == "audio_encoders"
    assert section["mmaudio"] == "mmaudio"
    assert section["diffusion_models"] == "diffusion_models"
    assert section["loras"] == "loras"
    assert section["vae"] == "vae"
    assert section["text_encoders"] == "text_encoders"


# ---------------------------------------------------------------------------
# 2. Alembic 0004 Migration on Populated SQLite Database
# ---------------------------------------------------------------------------


def _seed_populated_0003_db_sync(db_path: Path, project_root: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            INSERT INTO projects (
                id, name, slug, root_dir, default_aspect_ratio, default_fps, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "proj_c6_mig",
                "Populated Cycle 6 Migration Film",
                "populated-c6-migration-film",
                str(project_root),
                "16:9",
                16,
                "2026-04-20T00:00:00.000000Z",
                "2026-04-20T00:00:00.000000Z",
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
                "asset_start_01",
                "proj_c6_mig",
                "start_frame",
                "inputs/frames/start_01.png",
                "a" * 64,
                832,
                480,
                4096,
                "2026-04-20T00:00:00.000000Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO assets (
                id, project_id, kind, rel_path, sha256, width, height,
                duration_ms, fps, file_size_bytes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "asset_take_01",
                "proj_c6_mig",
                "rendered_take",
                "takes/take_01.mp4",
                "b" * 64,
                832,
                480,
                3000,
                16.0,
                65536,
                "2026-04-20T00:00:01.000000Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO shots (
                id, project_id, title, sort_order, start_frame_asset_id, anchor_frame_asset_id,
                prompt, negative_prompt, preset_id, params_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "shot_c6_01",
                "proj_c6_mig",
                "Harbor Establishing",
                0,
                "asset_start_01",
                "asset_start_01",
                "Misty harbor dock at sunrise",
                "",
                "dolly_push_in",
                "{}",
                "2026-04-20T00:00:00.000000Z",
                "2026-04-20T00:00:00.000000Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO takes (
                id, shot_id, tier_profile, engine_id, seed, workflow_hash,
                resolved_params_json, status, asset_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "take_c6_01",
                "shot_c6_01",
                "tier_mid_12g",
                "mock",
                1234,
                "c" * 64,
                "{}",
                "completed",
                "asset_take_01",
                "2026-04-20T00:00:01.000000Z",
            ),
        )
        conn.execute(
            "UPDATE shots SET hero_take_id = ? WHERE id = ?",
            ("take_c6_01", "shot_c6_01"),
        )
        conn.execute(
            """
            INSERT INTO film_jobs (
                id, project_id, title, prompt, target_duration_sec,
                status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "film_c6_01",
                "proj_c6_mig",
                "Harbor Short",
                "A dawn crossing across the harbor",
                30,
                "planned",
                "2026-04-20T00:00:02.000000Z",
                "2026-04-20T00:00:02.000000Z",
            ),
        )
        conn.commit()

        # Verify 0003 CHECK constraint rejects voiceover before 0004 runs.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO assets (
                    id, project_id, kind, rel_path, sha256, file_size_bytes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "asset_vo_too_early",
                    "proj_c6_mig",
                    "voiceover",
                    "inputs/audio/early.wav",
                    "d" * 64,
                    1024,
                    "2026-04-20T00:00:02.000000Z",
                ),
            )


def _verify_0004_post_upgrade_sync(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        assert fk_violations == []

        project_row = conn.execute(
            "SELECT id, name FROM projects WHERE id = ?",
            ("proj_c6_mig",),
        ).fetchone()
        assert project_row == ("proj_c6_mig", "Populated Cycle 6 Migration Film")

        shot_row = conn.execute(
            """
            SELECT id, start_frame_asset_id, hero_take_id, end_frame_asset_id
            FROM shots WHERE id = ?
            """,
            ("shot_c6_01",),
        ).fetchone()
        assert shot_row == ("shot_c6_01", "asset_start_01", "take_c6_01", None)

        take_row = conn.execute(
            "SELECT id, shot_id, asset_id, status FROM takes WHERE id = ?",
            ("take_c6_01",),
        ).fetchone()
        assert take_row == ("take_c6_01", "shot_c6_01", "asset_take_01", "completed")

        film_row = conn.execute(
            """
            SELECT voice_id, lut_preset, subtitle_mode, delivery_aspect
            FROM film_jobs WHERE id = ?
            """,
            ("film_c6_01",),
        ).fetchone()
        assert film_row == ("bm_george", "none", "off", "16:9")

        # Unknown asset kinds must still fail the CHECK constraint.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO assets (
                    id, project_id, kind, rel_path, sha256, file_size_bytes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "asset_bad_kind",
                    "proj_c6_mig",
                    "unsupported_kind",
                    "inputs/audio/bad.bin",
                    "e" * 64,
                    128,
                    "2026-04-20T00:00:03.000000Z",
                ),
            )


@pytest.mark.asyncio
async def test_alembic_0004_migrates_populated_db_and_enables_audio_and_subtitle_assets(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "alembic_c6_populated.db"
    alembic_cfg = _build_alembic_config(repo_root, db_path)

    await asyncio.to_thread(command.upgrade, alembic_cfg, "0003_cycle5_film_jobs_and_long_video")
    assert await asyncio.to_thread(_query_alembic_revision, db_path) == (
        "0003_cycle5_film_jobs_and_long_video"
    )
    await asyncio.to_thread(_seed_populated_0003_db_sync, db_path, tmp_path / "mig_proj")

    # Upgrade to 0004 / head with populated rows and active foreign-key relationships.
    await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
    assert await asyncio.to_thread(_query_alembic_revision, db_path) == (
        "0004_cycle6_audio_assets_and_finishing"
    )

    shot_cols = await asyncio.to_thread(_query_table_columns, db_path, "shots")
    assert "end_frame_asset_id" in shot_cols

    film_cols = await asyncio.to_thread(_query_table_columns, db_path, "film_jobs")
    assert {
        "voiceover_script",
        "voice_id",
        "music_prompt",
        "lut_preset",
        "subtitle_mode",
        "delivery_aspect",
    }.issubset(film_cols)

    asset_indexes = await asyncio.to_thread(_query_table_indexes, db_path, "assets")
    assert {"idx_assets_project_id", "idx_assets_project_kind"}.issubset(asset_indexes)

    await asyncio.to_thread(_verify_0004_post_upgrade_sync, db_path)

    # Insert voiceover, music, and subtitle assets via Repository against the upgraded database.
    database = Database(db_path)
    repo = Repository(database)
    vo_asset = await repo.create_asset(
        asset_id="asset_vo_01",
        project_id="proj_c6_mig",
        kind="voiceover",
        rel_path="inputs/audio/vo_01.wav",
        sha256="1" * 64,
        duration_ms=4200,
        file_size_bytes=201600,
    )
    music_asset = await repo.create_asset(
        asset_id="asset_music_01",
        project_id="proj_c6_mig",
        kind="music",
        rel_path="inputs/audio/score_01.wav",
        sha256="2" * 64,
        duration_ms=20000,
        file_size_bytes=3840000,
    )
    sub_asset = await repo.create_asset(
        asset_id="asset_sub_01",
        project_id="proj_c6_mig",
        kind="subtitle",
        rel_path="inputs/audio/vo_01.srt",
        sha256="3" * 64,
        file_size_bytes=512,
    )

    assert vo_asset["kind"] == "voiceover"
    assert music_asset["kind"] == "music"
    assert sub_asset["kind"] == "subtitle"

    all_assets = await repo.list_assets("proj_c6_mig")
    asset_kinds = {str(item["id"]): str(item["kind"]) for item in all_assets}
    assert asset_kinds == {
        "asset_start_01": "start_frame",
        "asset_take_01": "rendered_take",
        "asset_vo_01": "voiceover",
        "asset_music_01": "music",
        "asset_sub_01": "subtitle",
    }

    # Verify clean downgrade back to 0003 and re-upgrade to head preserve baseline project rows.
    await asyncio.to_thread(command.downgrade, alembic_cfg, "0003_cycle5_film_jobs_and_long_video")
    assert await asyncio.to_thread(_query_alembic_revision, db_path) == (
        "0003_cycle5_film_jobs_and_long_video"
    )
    await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
    assert await asyncio.to_thread(_query_alembic_revision, db_path) == (
        "0004_cycle6_audio_assets_and_finishing"
    )
    survived_shot = await repo.get_shot("shot_c6_01", project_id="proj_c6_mig")
    assert survived_shot["start_frame_asset_id"] == "asset_start_01"
    assert survived_shot["hero_take_id"] == "take_c6_01"


# ---------------------------------------------------------------------------
# 3. Kokoro-82M TTS: Zero GPL Imports, Lexicons, G2P, SafeTensors, CPU ONNX
# ---------------------------------------------------------------------------


def test_audio_package_has_zero_gpl_tts_imports(repo_root: Path) -> None:
    audio_dir = repo_root / "apps" / "server" / "rigslate_server" / "audio"
    py_files = sorted(audio_dir.rglob("*.py"))
    assert len(py_files) >= 2

    found_imports: set[str] = set()
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found_imports.add(alias.name.split(".")[0].lower())
            elif isinstance(node, ast.ImportFrom) and node.module:
                found_imports.add(node.module.split(".")[0].lower())
            elif isinstance(node, ast.Call):
                func_name = ""
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr
                if (
                    func_name in {"__import__", "import_module"}
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    found_imports.add(node.args[0].value.split(".")[0].lower())

    overlap = found_imports & _FORBIDDEN_GPL_AUDIO_PACKAGES
    assert overlap == set(), f"Forbidden GPL TTS packages imported in audio package: {overlap}"

    # Verify runtime sys.modules after running the G2P pipeline contains none of them either.
    text_to_kokoro_phonemes("The ancient lighthouse watches the ocean.", british=True)
    loaded_roots = {name.split(".")[0].lower() for name in sys.modules}
    assert (loaded_roots & _FORBIDDEN_GPL_AUDIO_PACKAGES) == set()


def test_kokoro_lexicons_prevocalic_the_camelcase_numbers_and_oov_fallback(
    repo_root: Path,
) -> None:
    notice_path = (
        repo_root / "apps" / "server" / "rigslate_server" / "audio" / "data" / "NOTICE.txt"
    )
    assert notice_path.is_file()
    assert "Apache License, Version 2.0" in notice_path.read_text(encoding="utf-8")

    us_gold, us_silver = kokoro_tts._load_lexicon_pair(False)
    gb_gold, gb_silver = kokoro_tts._load_lexicon_pair(True)
    assert len(us_gold) > 10_000
    assert len(us_silver) > 10_000
    assert len(gb_gold) > 10_000
    assert len(gb_silver) > 10_000

    # Prevocalic "the" before a vowel phoneme becomes /di:/ (\u00f0i\u02d0) vs /d@/ (\u00f0\u0259).
    prevoc_phon, prevoc_oov = text_to_kokoro_phonemes("the apple")
    assert prevoc_oov == []
    assert prevoc_phon.startswith("\u00f0i\u02d0 ")

    consonant_phon, consonant_oov = text_to_kokoro_phonemes("the mountain")
    assert consonant_oov == []
    assert consonant_phon.startswith("\u00f0\u0259 ")

    # CamelCase splitting: RigSlate -> Rig + Slate cleanly with zero OOV.
    rig_phon, _ = text_to_kokoro_phonemes("Rig")
    slate_phon, _ = text_to_kokoro_phonemes("Slate")
    camel_phon, camel_oov = text_to_kokoro_phonemes("RigSlate")
    assert camel_oov == []
    assert camel_phon == f"{rig_phon} {slate_phon}"
    assert all(ch in KOKORO_VOCAB for ch in camel_phon)

    # Numbers, years, ordinals, percentages, and currency expansion.
    currency_phon, currency_oov = text_to_kokoro_phonemes("$42.50")
    currency_expected, _ = text_to_kokoro_phonemes("forty two dollars and fifty cents")
    assert currency_oov == []
    assert currency_phon == currency_expected

    year_phon, year_oov = text_to_kokoro_phonemes("1984")
    year_expected, _ = text_to_kokoro_phonemes("nineteen eighty four")
    assert year_oov == []
    assert year_phon == year_expected

    ordinal_phon, ordinal_oov = text_to_kokoro_phonemes("21st")
    ordinal_expected, _ = text_to_kokoro_phonemes("twenty first")
    assert ordinal_oov == []
    assert ordinal_phon == ordinal_expected

    pct_phon, pct_oov = text_to_kokoro_phonemes("100%")
    pct_expected, _ = text_to_kokoro_phonemes("one hundred percent")
    assert pct_oov == []
    assert pct_phon == pct_expected

    # OOV grapheme fallback records OOV word and emits strictly valid Kokoro vocab tokens.
    oov_phon, oov_words = text_to_kokoro_phonemes("Zorblaxian")
    assert oov_words == ["Zorblaxian"]
    assert oov_phon.strip() != ""
    assert all(ch in KOKORO_VOCAB for ch in oov_phon)
    oov_token_ids = phonemes_to_token_ids(oov_phon)
    assert len(oov_token_ids) >= 4
    valid_ids = set(KOKORO_VOCAB.values())
    assert all(tok in valid_ids for tok in oov_token_ids)


def test_load_safetensors_voice_tensor_valid_and_rejects_malformed_inputs(
    tmp_path: Path,
) -> None:
    valid_3d_path = tmp_path / "bm_george.safetensors"
    expected_3d = _write_valid_voice_safetensors(valid_3d_path, shape=(510, 1, 256), seed=19)
    loaded_3d = load_safetensors_voice_tensor(valid_3d_path)
    assert loaded_3d.shape == (510, 1, 256)
    assert loaded_3d.dtype == np.float32
    assert np.allclose(loaded_3d, expected_3d)

    valid_2d_path = tmp_path / "af_heart_2d.safetensors"
    expected_2d = _write_valid_voice_safetensors(valid_2d_path, shape=(510, 256), seed=23)
    loaded_2d = load_safetensors_voice_tensor(valid_2d_path)
    assert loaded_2d.shape == (510, 256)
    assert loaded_2d.dtype == np.float32
    assert np.allclose(loaded_2d, expected_2d)

    with pytest.raises(FileNotFoundError):
        load_safetensors_voice_tensor(tmp_path / "does_not_exist.safetensors")

    # 1. Truncated file (< 16 bytes)
    tiny_file = tmp_path / "tiny.safetensors"
    tiny_file.write_bytes(b"short")
    with pytest.raises(ModelIntegrityError) as exc_tiny:
        load_safetensors_voice_tensor(tiny_file)
    assert exc_tiny.value.error_code == "INVALID_VOICE_TENSOR"

    # 2. Oversized header prefix (> 1 MiB safety limit)
    huge_hdr = tmp_path / "huge_hdr.safetensors"
    huge_hdr.write_bytes(struct.pack("<Q", 2_000_000) + b"{}" + b"\x00" * 32)
    with pytest.raises(ModelIntegrityError) as exc_huge:
        load_safetensors_voice_tensor(huge_hdr)
    assert exc_huge.value.error_code == "INVALID_VOICE_TENSOR"

    # 3. Malformed JSON header
    bad_json = tmp_path / "bad_json.safetensors"
    raw_bad = b"{not valid json"
    bad_json.write_bytes(struct.pack("<Q", len(raw_bad)) + raw_bad + b"\x00" * 32)
    with pytest.raises(ModelIntegrityError) as exc_json:
        load_safetensors_voice_tensor(bad_json)
    assert exc_json.value.error_code == "INVALID_VOICE_TENSOR"

    # 4. Missing 'voice' tensor key
    missing_key = _write_safetensors_raw(
        tmp_path / "missing_key.safetensors",
        {"other": {"dtype": "F32", "shape": [510, 1, 256], "data_offsets": [0, 16]}},
        b"\x00" * 16,
    )
    with pytest.raises(ModelIntegrityError) as exc_key:
        load_safetensors_voice_tensor(missing_key)
    assert exc_key.value.error_code == "INVALID_VOICE_TENSOR"

    # 5. Wrong dtype (F16 instead of F32)
    wrong_dtype = _write_safetensors_raw(
        tmp_path / "wrong_dtype.safetensors",
        {"voice": {"dtype": "F16", "shape": [2, 1, 256], "data_offsets": [0, 1024]}},
        b"\x00" * 1024,
    )
    with pytest.raises(ModelIntegrityError) as exc_dtype:
        load_safetensors_voice_tensor(wrong_dtype)
    assert exc_dtype.value.error_code == "INVALID_VOICE_TENSOR"

    # 6. Wrong shape ([510, 2, 256] and [510, 1, 128])
    for name, bad_shape in (("bad_shape_mid", [510, 2, 256]), ("bad_shape_dim", [510, 1, 128])):
        bad_bytes = 4 * int(np.prod(bad_shape))
        bad_shape_file = _write_safetensors_raw(
            tmp_path / f"{name}.safetensors",
            {"voice": {"dtype": "F32", "shape": bad_shape, "data_offsets": [0, bad_bytes]}},
            b"\x00" * 64,
        )
        with pytest.raises(ModelIntegrityError) as exc_shape:
            load_safetensors_voice_tensor(bad_shape_file)
        assert exc_shape.value.error_code == "INVALID_VOICE_TENSOR"

    # 7. Data offsets exceed actual file length
    short_data = _write_safetensors_raw(
        tmp_path / "short_data.safetensors",
        {"voice": {"dtype": "F32", "shape": [10, 1, 256], "data_offsets": [0, 10 * 256 * 4]}},
        b"\x00" * 128,
    )
    with pytest.raises(ModelIntegrityError) as exc_short:
        load_safetensors_voice_tensor(short_data)
    assert exc_short.value.error_code == "INVALID_VOICE_TENSOR"


def test_synthesize_voiceover_mock_mode_24khz_wav_and_exact_subtitle_segments(
    tmp_path: Path,
) -> None:
    script = (
        "RigSlate opens over the ocean at dawn. "
        "Tickets cost $42.50 in 1984. "
        "The camera glides forward into mist."
    )
    out_wav = tmp_path / "vo_mock.wav"
    pause_sec = 0.28

    result = synthesize_voiceover(
        script,
        voice_id="bm_george",
        models_dir=tmp_path / "empty_models",
        output_wav=out_wav,
        speed=1.0,
        pause_sec=pause_sec,
        mock_mode=True,
    )

    assert result.wav_path == out_wav
    assert out_wav.is_file()
    assert result.sample_rate == KOKORO_SAMPLE_RATE == 24000
    assert result.voice_id == "bm_george"
    assert result.model_used == "kokoro_82m_mock"
    assert result.duration_sec > 1.0
    assert result.oov_words == []

    wav_info = _inspect_wav_sync(out_wav)
    assert wav_info["channels"] == 1
    assert wav_info["sampwidth"] == 2
    assert wav_info["framerate"] == 24000
    assert wav_info["nframes"] > 24000
    assert wav_info["duration_sec"] == pytest.approx(result.duration_sec, abs=0.005)
    assert wav_info["rms"] > 0.02
    assert wav_info["peak"] > 0.1

    assert len(result.segments) == 3
    assert [seg.index for seg in result.segments] == [1, 2, 3]
    assert result.segments[0].start_sec == 0.0
    assert result.segments[0].text == "RigSlate opens over the ocean at dawn."
    assert result.segments[1].text == "Tickets cost $42.50 in 1984."
    assert result.segments[2].text == "The camera glides forward into mist."

    for prev_seg, next_seg in zip(result.segments, result.segments[1:], strict=False):
        assert prev_seg.end_sec > prev_seg.start_sec
        assert (next_seg.start_sec - prev_seg.end_sec) == pytest.approx(pause_sec, abs=0.002)

    assert result.segments[-1].end_sec == pytest.approx(result.duration_sec, abs=0.005)


def test_synthesize_voiceover_cpu_onnx_session_end_to_end_and_missing_model_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = tmp_path / "models"
    tts_dir = models_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    out_wav = tmp_path / "vo_onnx.wav"

    # 1. Missing ONNX engine raises ModelMissingError.
    with pytest.raises(ModelMissingError):
        synthesize_voiceover(
            "Testing missing model.",
            voice_id="bm_george",
            models_dir=models_dir,
            output_wav=out_wav,
            mock_mode=False,
        )

    # 2. Model present but voice pack missing raises ModelMissingError.
    model_path = tts_dir / "kokoro_82m_v1.onnx"
    model_path.write_bytes(b"fake-onnx-model-header")
    with pytest.raises(ModelMissingError):
        synthesize_voiceover(
            "Testing missing voice.",
            voice_id="bm_george",
            models_dir=models_dir,
            output_wav=out_wav,
            mock_mode=False,
        )

    # 3. Install valid SafeTensors voice embedding and mock onnxruntime.InferenceSession.
    voice_path = tts_dir / "bm_george.safetensors"
    expected_voice_tensor = _write_valid_voice_safetensors(voice_path, shape=(510, 1, 256), seed=41)

    recorded_init: list[tuple[str, list[str]]] = []
    recorded_runs: list[dict[str, Any]] = []

    class _FakeInferenceSession:
        def __init__(self, path_str: str, *, providers: list[str]) -> None:
            recorded_init.append((path_str, list(providers)))

        def get_inputs(self) -> list[Any]:
            return [
                SimpleNamespace(name="input_ids"),
                SimpleNamespace(name="style"),
                SimpleNamespace(name="speed"),
            ]

        def run(self, output_names: Any, feeds: dict[str, Any]) -> list[np.ndarray]:
            assert output_names is None
            ids = feeds["input_ids"]
            style = feeds["style"]
            speed = feeds["speed"]

            assert ids.dtype == np.int64
            assert ids.ndim == 2 and ids.shape[0] == 1
            assert int(ids[0, 0]) == 0 and int(ids[0, -1]) == 0
            token_count = int(ids.shape[1]) - 2
            assert 1 <= token_count <= 510

            expected_style = expected_voice_tensor[token_count - 1].reshape(1, 256)
            assert style.shape == (1, 256)
            assert style.dtype == np.float32
            assert np.allclose(style, expected_style)
            assert float(speed[0]) == pytest.approx(1.15, abs=1e-5)

            n_samples = 6000 + token_count * 120
            t = np.arange(n_samples, dtype=np.float32) / float(KOKORO_SAMPLE_RATE)
            waveform = (0.35 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
            recorded_runs.append({"token_count": token_count, "n_samples": n_samples})
            return [waveform]

    kokoro_tts._load_onnx_session.cache_clear()
    monkeypatch.setattr(ort, "InferenceSession", _FakeInferenceSession)
    try:
        result = synthesize_voiceover(
            "The dawn breaks over RigSlate. A quiet harbor awaits.",
            voice_id="bm_george",
            models_dir=models_dir,
            output_wav=out_wav,
            speed=1.15,
            pause_sec=0.25,
            mock_mode=False,
        )
    finally:
        kokoro_tts._load_onnx_session.cache_clear()

    assert len(recorded_init) == 1
    assert recorded_init[0] == (str(model_path), ["CPUExecutionProvider"])
    assert len(recorded_runs) == 2

    assert result.model_used == "kokoro_82m_v1.onnx"
    assert result.sample_rate == 24000
    assert result.voice_id == "bm_george"
    assert len(result.segments) == 2

    first_samples = recorded_runs[0]["n_samples"]
    second_samples = recorded_runs[1]["n_samples"]
    pause_samples = round(0.25 * 24000)
    expected_total_samples = first_samples + pause_samples + second_samples

    wav_info = _inspect_wav_sync(out_wav)
    assert wav_info["channels"] == 1
    assert wav_info["framerate"] == 24000
    assert wav_info["nframes"] == expected_total_samples
    assert wav_info["rms"] > 0.1
    assert wav_info["peak"] <= 0.95

    assert result.segments[0].start_sec == 0.0
    assert result.segments[0].end_sec == pytest.approx(first_samples / 24000.0, abs=0.001)
    assert result.segments[1].start_sec == pytest.approx(
        (first_samples + pause_samples) / 24000.0,
        abs=0.001,
    )
    assert result.segments[1].end_sec == pytest.approx(
        expected_total_samples / 24000.0,
        abs=0.001,
    )


# ---------------------------------------------------------------------------
# 4. Subtitles: SRT Roundtrip and PIL Cinema Overlays + Title Slate
# ---------------------------------------------------------------------------


def test_subtitles_srt_roundtrip_and_pil_overlays_and_title_slate(tmp_path: Path) -> None:
    segments = [
        SubtitleSegment(index=1, start_sec=0.0, end_sec=1.25, text="First line of narration."),
        SubtitleSegment(
            index=2,
            start_sec=1.53,
            end_sec=4.012,
            text="Second cue spans\ntwo clean lines.",
        ),
        SubtitleSegment(
            index=3,
            start_sec=3661.5,
            end_sec=3664.75,
            text="Hour boundary timestamp check.",
        ),
    ]

    formatted = format_srt(segments)
    assert "00:00:00,000 --> 00:00:01,250" in formatted
    assert "00:00:01,530 --> 00:00:04,012" in formatted
    assert "01:01:01,500 --> 01:01:04,750" in formatted

    parsed = parse_srt(formatted)
    assert parsed == segments

    srt_file = write_srt_file(segments, tmp_path / "captions" / "dialogue.srt")
    assert srt_file.is_file()
    assert parse_srt(srt_file.read_text(encoding="utf-8")) == segments

    # Verify parse_srt handles BOM, CRLF, dot milliseconds, and chronological sorting.
    messy_srt = (
        "\ufeff2\r\n00:00:03.200 --> 00:00:05.400\r\nLater cue.\r\n\r\n"
        "1\r\n00:00:00.500 --> 00:00:02.100\r\nEarlier cue.\r\n"
    )
    sorted_parsed = parse_srt(messy_srt)
    assert [seg.text for seg in sorted_parsed] == ["Earlier cue.", "Later cue."]
    assert [seg.index for seg in sorted_parsed] == [1, 2]

    # Verify abbreviations and decimals do not break narration splitting.
    split_result = split_narration_into_sentences(
        "Dr. Vance recorded 3.14 seconds of rain. Then silence returned!"
    )
    assert split_result == [
        "Dr. Vance recorded 3.14 seconds of rain.",
        "Then silence returned!",
    ]

    # Subtitle overlays for 16:9 landscape and 9:16 portrait canvases.
    for label, width, height in (("landscape_16_9", 1280, 720), ("portrait_9_16", 720, 1280)):
        png_path = render_subtitle_overlay_png(
            "A slow dolly glides across the neon harbor at midnight.",
            width=width,
            height=height,
            dest_png=tmp_path / f"sub_{label}.png",
        )
        assert png_path.is_file() and png_path.stat().st_size > 1024
        with Image.open(png_path) as img:
            assert img.mode == "RGBA"
            assert img.size == (width, height)
            rgba = np.asarray(img, dtype=np.uint8)
        # Top quarter must remain fully transparent; bottom third holds the pill + white text.
        assert int(np.max(rgba[: height // 4, :, 3])) == 0
        bottom_alpha = rgba[int(height * 0.65) :, :, 3]
        assert int(np.max(bottom_alpha)) == 255
        assert int(np.count_nonzero(bottom_alpha > 150)) > 5000

    # Opening / end title slate PNG in RGB mode with dark obsidian canvas and accent rule.
    for label, width, height in (("slate_16_9", 1280, 720), ("slate_9_16", 720, 1280)):
        slate_path = render_title_slate_png(
            "THE HARBOR AT DAWN",
            "Directed in RigSlate Studio",
            width=width,
            height=height,
            dest_png=tmp_path / f"{label}.png",
        )
        assert slate_path.is_file() and slate_path.stat().st_size > 1024
        with Image.open(slate_path) as img:
            assert img.mode == "RGB"
            assert img.size == (width, height)
            rgb = np.asarray(img, dtype=np.uint8)
        # Corner background is obsidian dark-room (11, 12, 16).
        assert tuple(int(v) for v in rgb[2, 2]) == (11, 12, 16)
        # Center area has bright title glyphs (> 220 luminance) and orange accent rule pixels.
        assert int(np.max(rgb)) >= 230
        accent_mask = (rgb[:, :, 0] == 224) & (rgb[:, :, 1] == 90) & (rgb[:, :, 2] == 43)
        assert int(np.count_nonzero(accent_mask)) >= 50


# ---------------------------------------------------------------------------
# 5. ACE-Step 1.5 Music Graph Compiler
# ---------------------------------------------------------------------------


def test_compile_acestep_music_graph_injection_clamping_hash_and_validation(
    repo_root: Path,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")

    compiled = compiler.compile_acestep_music_graph(
        prompt="  Atmospheric cello and warm synth pads, instrumental film score  ",
        duration_sec=24.5,
        bpm=92,
        keyscale="F minor",
        seed=777,
        lyrics="[Instrumental]",
        steps=8,
        filename_prefix="rigslate_score_scene1",
    )
    repeated = compiler.compile_acestep_music_graph(
        prompt="Atmospheric cello and warm synth pads, instrumental film score",
        duration_sec=24.5,
        bpm=92,
        keyscale="F minor",
        seed=777,
        lyrics="[Instrumental]",
        steps=8,
        filename_prefix="rigslate_score_scene1",
    )

    assert compiled.template_name == ACESTEP15_TEMPLATE_NAME
    assert compiled.required_model_ids == [ACESTEP15_MODEL_ID]
    assert compiled.model_signature.startswith(ACESTEP15_SIGNATURE_PREFIX)
    assert len(compiled.workflow_hash) == 64
    assert compiled.workflow_hash == repeated.workflow_hash

    nodes_by_class = {
        node["class_type"]: node
        for node_id, node in compiled.graph.items()
        if not node_id.startswith("_") and isinstance(node, dict)
    }
    assert nodes_by_class["CheckpointLoaderSimple"]["inputs"]["ckpt_name"] == ACESTEP15_FILENAME
    encode_inputs = nodes_by_class["TextEncodeAceStepAudio1.5"]["inputs"]
    assert (
        encode_inputs["tags"]
        == "Atmospheric cello and warm synth pads, instrumental film score"
    )
    assert encode_inputs["lyrics"] == "[Instrumental]"
    assert encode_inputs["bpm"] == 92
    assert encode_inputs["duration"] == 24.5
    assert encode_inputs["keyscale"] == "F minor"
    assert encode_inputs["seed"] == 777
    assert nodes_by_class["EmptyAceStep1.5LatentAudio"]["inputs"]["seconds"] == 24.5
    assert nodes_by_class["KSampler"]["inputs"]["seed"] == 777
    assert nodes_by_class["KSampler"]["inputs"]["steps"] == 8
    assert nodes_by_class["SaveAudio"]["inputs"]["filename_prefix"] == "rigslate_score_scene1"

    # Changing parameters produces a distinct deterministic hash.
    different_seed = compiler.compile_acestep_music_graph(
        prompt="Atmospheric cello and warm synth pads, instrumental film score",
        duration_sec=24.5,
        bpm=92,
        keyscale="F minor",
        seed=778,
    )
    assert different_seed.workflow_hash != compiled.workflow_hash

    # Bounds clamping at low and high extremes.
    low_clamped = compiler.compile_acestep_music_graph(
        prompt="Minimal solo piano",
        duration_sec=1.0,
        bpm=12,
        seed=-42,
        steps=1,
    )
    assert low_clamped.resolved_params["duration_sec"] == MIN_MUSIC_DURATION_SEC
    assert low_clamped.resolved_params["bpm"] == MIN_MUSIC_BPM
    assert low_clamped.resolved_params["steps"] == MIN_MUSIC_STEPS
    assert low_clamped.resolved_params["seed"] == 0
    assert low_clamped.graph["5"]["inputs"]["seconds"] == MIN_MUSIC_DURATION_SEC
    assert low_clamped.graph["6"]["inputs"]["steps"] == MIN_MUSIC_STEPS

    high_clamped = compiler.compile_acestep_music_graph(
        prompt="Epic symphonic brass",
        duration_sec=600.0,
        bpm=400,
        seed=99,
        steps=99,
    )
    assert high_clamped.resolved_params["duration_sec"] == MAX_MUSIC_DURATION_SEC
    assert high_clamped.resolved_params["bpm"] == MAX_MUSIC_BPM
    assert high_clamped.resolved_params["steps"] == MAX_MUSIC_STEPS
    assert high_clamped.graph["5"]["inputs"]["seconds"] == MAX_MUSIC_DURATION_SEC
    assert high_clamped.graph["6"]["inputs"]["steps"] == MAX_MUSIC_STEPS

    # Empty or whitespace-only prompts and malformed prefixes must be rejected.
    for bad_prompt in ("", "   \t\n  "):
        with pytest.raises(RequestValidationError):
            compiler.compile_acestep_music_graph(prompt=bad_prompt)

    with pytest.raises(RequestValidationError):
        compiler.compile_acestep_music_graph(
            prompt="Valid prompt",
            duration_sec=float("nan"),
        )
    with pytest.raises(RequestValidationError):
        compiler.compile_acestep_music_graph(
            prompt="Valid prompt",
            filename_prefix="../escape_prefix",
        )


# ---------------------------------------------------------------------------
# 6. Real FFmpeg 3-Stem Auto-Ducked Loudnorm Subtitled Reel Export
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ffmpeg_three_stem_reel_export_with_ducking_loudnorm_and_burned_subtitles(
    tmp_path: Path,
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    clip_a = await _generate_synthetic_video_with_sfx(
        tmp_path / "clip_a.mp4",
        color="#111824",
        duration_sec=1.8,
        fps=16,
        width=640,
        height=360,
        audio_freq_hz=330,
        audio_gain_db=-14.0,
    )
    clip_b = await _generate_synthetic_video_with_sfx(
        tmp_path / "clip_b.mp4",
        color="#141e2e",
        duration_sec=1.8,
        fps=16,
        width=640,
        height=360,
        audio_freq_hz=440,
        audio_gain_db=-14.0,
    )

    vo_wav = tmp_path / "narration.wav"
    vo_result = await asyncio.to_thread(
        synthesize_voiceover,
        "Morning light breaks over RigSlate. Silence fades into music.",
        voice_id="bm_george",
        models_dir=tmp_path / "models",
        output_wav=vo_wav,
        speed=1.1,
        mock_mode=True,
    )
    srt_text = format_srt(vo_result.segments)
    assert srt_text.strip() != ""

    music_wav = await _generate_synthetic_audio_file(
        tmp_path / "score.wav",
        codec="pcm_s16le",
        sample_rate=48000,
        channels=2,
        duration_sec=2.0,
        freq_hz=196,
    )

    dest_mp4 = tmp_path / "exports" / "three_stem_master.mp4"
    dest_srt = tmp_path / "exports" / "three_stem_master.srt"

    reel = await export_rough_cut_reel(
        [TimelineClipSpec(source_path=clip_a), TimelineClipSpec(source_path=clip_b)],
        dest_mp4,
        target_width=640,
        target_height=360,
        target_fps=24,
        include_audio_track=True,
        preserve_clip_audio=True,
        audio_crossfade_ms=150,
        normalize_loudness=True,
        voiceover_path=vo_wav,
        music_path=music_wav,
        music_gain_db=-12.0,
        sfx_gain_db=-6.0,
        ducking_db=-10.0,
        target_lufs=-16.0,
        subtitle_srt_text=srt_text,
        srt_output_path=dest_srt,
        burn_subtitles=True,
    )

    assert await asyncio.to_thread(_is_file_sync, dest_mp4)
    assert await asyncio.to_thread(_is_file_sync, dest_srt)

    assert reel["has_audio"] is True
    assert reel["has_voiceover"] is True
    assert reel["has_music"] is True
    assert reel["ducking_applied"] is True
    assert reel["loudness_normalized"] is True
    assert reel["subtitles_burned"] is True
    assert reel["srt_path"] == str(dest_srt)
    assert reel["av_sync_delta_ms"] is not None
    assert float(reel["av_sync_delta_ms"]) <= 40.0

    # Cross-check A/V sync, audio audibility, stream specs, and written SRT sidecar.
    sync_info = await probe_av_sync(dest_mp4)
    assert sync_info["has_audio"] is True
    assert sync_info["av_sync_delta_ms"] is not None
    assert float(sync_info["av_sync_delta_ms"]) <= 40.0

    vol_info = await detect_audio_volume(dest_mp4)
    assert vol_info["has_audio"] is True
    assert vol_info["audible"] is True
    assert vol_info["codec_name"] == "aac"
    assert vol_info["sample_rate"] == 48000
    assert vol_info["channels"] == 2
    assert vol_info["mean_volume_db"] is not None
    assert -30.0 <= float(vol_info["mean_volume_db"]) <= -8.0

    parsed_sidecar = parse_srt(await asyncio.to_thread(_read_text_sync, dest_srt))
    assert len(parsed_sidecar) == len(vo_result.segments)
    assert [seg.text for seg in parsed_sidecar] == [seg.text for seg in vo_result.segments]

    raw_probe = await asyncio.to_thread(ffprobe_inspect, dest_mp4)
    video_streams = [s for s in raw_probe.get("streams", []) if s.get("codec_type") == "video"]
    assert len(video_streams) == 1
    assert video_streams[0]["width"] == 640
    assert video_streams[0]["height"] == 360

    # Extract a video frame during the first subtitle cue and confirm bright burned subtitle pixels.
    sample_frame = tmp_path / "burned_frame.png"
    first_mid_sec = (vo_result.segments[0].start_sec + vo_result.segments[0].end_sec) * 0.5
    await _run_ffmpeg(
        [
            "-ss",
            f"{first_mid_sec:.3f}",
            "-i",
            str(dest_mp4),
            "-frames:v",
            "1",
            str(sample_frame),
        ]
    )
    bottom_max = await asyncio.to_thread(_extract_frame_bottom_third_brightness_sync, sample_frame)
    # Dark source background is #111824 (max channel 36); burned white subtitle glyphs are > 180.
    assert bottom_max > 180.0


# ---------------------------------------------------------------------------
# 7. Live FastAPI ASGI Integration Tests (Voices, Voiceover, Music, Assets, Timeline)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_audio_voices_and_voiceover_music_and_asset_upload_api_lifecycle(
    isolated_config: AppConfig,
    tmp_path: Path,
    make_png_bytes: Callable[..., bytes],
) -> None:
    app = create_app(config=isolated_config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        # 1. GET /api/v1/audio/voices lists all 6 voices and accurately reports install status.
        voices_resp = await client.get("/api/v1/audio/voices")
        assert voices_resp.status_code == 200
        voices_body = voices_resp.json()
        assert voices_body["default_voice_id"] == "bm_george"
        assert voices_body["engine_installed"] is False
        voices_list = voices_body["voices"]
        assert len(voices_list) == len(KOKORO_VOICES) == 6
        assert {v["voice_id"] for v in voices_list} == _EXPECTED_VOICE_IDS
        assert all(v["installed"] is False for v in voices_list)

        # Create project for audio synthesis and uploads.
        proj_resp = await client.post("/api/v1/projects", json={"name": "Cycle 6 Audio API"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        # 2. POST /api/v1/projects/{id}/voiceover/synthesize saves voiceover + subtitle assets.
        vo_resp = await client.post(
            f"/api/v1/projects/{project_id}/voiceover/synthesize",
            json={
                "script": "RigSlate enters the harbor. The lantern glows in the fog.",
                "voice_id": "af_heart",
                "speed": 1.0,
                "title": "Harbor Intro VO",
            },
        )
        assert vo_resp.status_code == 201
        vo_body = vo_resp.json()
        assert vo_body["voice_id"] == "af_heart"
        assert vo_body["model_used"] == "kokoro_82m_mock"
        assert vo_body["duration_sec"] > 0.5
        assert len(vo_body["segments"]) == 2
        assert vo_body["asset"]["kind"] == "voiceover"
        assert vo_body["asset"]["rel_path"].endswith(".wav")
        assert vo_body["srt_asset"] is not None
        assert vo_body["srt_asset"]["kind"] == "subtitle"
        assert vo_body["srt_asset"]["rel_path"].endswith(".srt")
        assert vo_body["srt_url"] == vo_body["srt_asset"]["media_url"]
        assert "00:00:00,000 -->" in vo_body["srt_text"]

        # Stream the saved .srt asset and verify exact UTF-8 text/plain Content-Type.
        srt_stream = await client.get(vo_body["srt_url"])
        assert srt_stream.status_code == 200
        assert srt_stream.headers["content-type"].lower() == "text/plain; charset=utf-8"
        assert srt_stream.text == vo_body["srt_text"]

        # Stream the saved .wav asset.
        wav_stream = await client.get(vo_body["asset"]["media_url"])
        assert wav_stream.status_code == 200
        assert wav_stream.headers["content-type"].lower() == "audio/wav"
        assert len(wav_stream.content) > 1000

        # Invalid voice_id or blank script fails with 400.
        bad_voice_resp = await client.post(
            f"/api/v1/projects/{project_id}/voiceover/synthesize",
            json={"script": "Hello world.", "voice_id": "unknown_speaker"},
        )
        assert bad_voice_resp.status_code == 400

        # 3. POST /api/v1/projects/{id}/music/generate saves 48 kHz stereo WAV in mock mode.
        music_resp = await client.post(
            f"/api/v1/projects/{project_id}/music/generate",
            json={
                "prompt": "Warm cinematic cello drone with gentle pulse",
                "duration_sec": 5.0,
                "bpm": 88,
                "keyscale": "D minor",
                "seed": 314,
                "title": "Opening Score",
            },
        )
        assert music_resp.status_code == 201
        music_body = music_resp.json()
        assert music_body["asset"]["kind"] == "music"
        assert music_body["asset"]["rel_path"].endswith(".wav")
        assert music_body["model_used"] == "mock_cinema_pad_v1"
        assert music_body["bpm"] == 88
        assert music_body["keyscale"] == "D minor"
        assert music_body["seed"] == 314
        assert music_body["duration_sec"] == pytest.approx(5.0, abs=0.1)

        music_disk_path = project_root / music_body["asset"]["rel_path"]
        music_wav_info = await asyncio.to_thread(_inspect_wav_sync, music_disk_path)
        assert music_wav_info["framerate"] == 48000
        assert music_wav_info["channels"] == 2
        assert music_wav_info["sampwidth"] == 2
        assert music_wav_info["duration_sec"] == pytest.approx(5.0, abs=0.05)
        assert music_wav_info["rms"] > 0.03

        # 4. POST /api/v1/projects/{id}/assets accepts .wav/.mp3 for audio kinds and rejects others.
        sample_wav_path = await _generate_synthetic_audio_file(
            tmp_path / "upload_vo.wav",
            codec="pcm_s16le",
            sample_rate=24000,
            channels=1,
            duration_sec=1.0,
            freq_hz=300,
        )
        sample_mp3_path = await _generate_synthetic_audio_file(
            tmp_path / "upload_score.mp3",
            codec="libmp3lame",
            sample_rate=44100,
            channels=2,
            duration_sec=1.0,
            freq_hz=260,
        )

        wav_bytes = await asyncio.to_thread(_read_bytes_sync, sample_wav_path)
        mp3_bytes = await asyncio.to_thread(_read_bytes_sync, sample_mp3_path)

        up_vo_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={"file": ("narrator_take.wav", wav_bytes, "audio/wav")},
            data={"kind": "voiceover"},
        )
        assert up_vo_resp.status_code == 201
        assert up_vo_resp.json()["kind"] == "voiceover"
        assert up_vo_resp.json()["rel_path"].startswith("inputs/audio/")

        up_music_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={"file": ("custom_bed.mp3", mp3_bytes, "audio/mpeg")},
            data={"kind": "music"},
        )
        assert up_music_resp.status_code == 201
        assert up_music_resp.json()["kind"] == "music"
        assert up_music_resp.json()["rel_path"].startswith("inputs/audio/")

        # Non-audio files (.png, .txt) must be rejected for music and voiceover kinds.
        png_bytes = make_png_bytes(width=128, height=128)
        bad_music_png = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={"file": ("poster.png", png_bytes, "image/png")},
            data={"kind": "music"},
        )
        assert bad_music_png.status_code == 400
        assert bad_music_png.json()["error_code"] == "VALIDATION_ERROR"

        bad_vo_txt = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={"file": ("notes.txt", b"not audio data", "text/plain")},
            data={"kind": "voiceover"},
        )
        assert bad_vo_txt.status_code == 400
        assert bad_vo_txt.json()["error_code"] == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_timeline_audio_assets_and_three_stem_subtitled_export_api_e2e(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
) -> None:
    app = create_app(config=isolated_config)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post(
            "/api/v1/projects",
            json={"name": "Cycle 6 Timeline 3-Stem E2E"},
        )
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        # Upload start frame, create shot with MMAudio SFX enabled, and render one take.
        frame_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "scene_start.png",
                    make_png_bytes(width=320, height=180, color=(20, 32, 48)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert frame_resp.status_code == 201
        start_asset_id = frame_resp.json()["id"]

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Opening Dock Shot",
                "start_frame_asset_id": start_asset_id,
                "prompt": "Slow push over dark harbor water at twilight",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "audio_mode": "mmaudio",
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        render_resp = await client.post(f"/api/v1/shots/{shot_id}/render", json={"seed": 505})
        assert render_resp.status_code == 202
        take_id = render_resp.json()["id"]

        finished_take = await _poll_take_until_terminal(client, shot_id, take_id)
        assert finished_take["status"] == "completed"
        assert finished_take["asset_id"] is not None

        # Synthesize voiceover and generate music score for the project.
        vo_resp = await client.post(
            f"/api/v1/projects/{project_id}/voiceover/synthesize",
            json={
                "script": "Night falls across the harbor. The camera drifts toward light.",
                "voice_id": "bm_george",
                "speed": 1.1,
                "title": "Main Narration",
            },
        )
        assert vo_resp.status_code == 201
        vo_body = vo_resp.json()
        vo_asset_id = vo_body["asset"]["id"]
        srt_text = vo_body["srt_text"]

        music_resp = await client.post(
            f"/api/v1/projects/{project_id}/music/generate",
            json={
                "prompt": "Deep ambient strings and low synth bed",
                "duration_sec": 5.0,
                "bpm": 78,
                "keyscale": "C minor",
                "seed": 808,
                "title": "Harbor Score",
            },
        )
        assert music_resp.status_code == 201
        music_asset_id = music_resp.json()["asset"]["id"]

        # GET /api/v1/projects/{id}/timeline returns audio_assets with voiceover and music.
        timeline_resp = await client.get(f"/api/v1/projects/{project_id}/timeline")
        assert timeline_resp.status_code == 200
        timeline_body = timeline_resp.json()
        audio_assets = timeline_body["audio_assets"]
        audio_by_id = {item["id"]: item["kind"] for item in audio_assets}
        assert audio_by_id == {
            vo_asset_id: "voiceover",
            music_asset_id: "music",
        }

        # POST /api/v1/projects/{id}/timeline/export produces a 3-stem auto-ducked subtitled reel.
        export_resp = await client.post(
            f"/api/v1/projects/{project_id}/timeline/export",
            json={
                "title": "Cycle 6 Final Master",
                "clips": [{"shot_id": shot_id, "take_id": take_id}],
                "fps": 24,
                "include_audio_track": True,
                "preserve_clip_audio": True,
                "audio_crossfade_ms": 0,
                "normalize_loudness": True,
                "voiceover_asset_id": vo_asset_id,
                "music_asset_id": music_asset_id,
                "music_gain_db": -12.0,
                "sfx_gain_db": -6.0,
                "ducking_db": -10.0,
                "target_lufs": -16.0,
                "subtitle_srt": srt_text,
                "burn_subtitles": True,
            },
        )
        assert export_resp.status_code == 201
        export_body = export_resp.json()

        assert export_body["has_audio"] is True
        assert export_body["has_voiceover"] is True
        assert export_body["has_music"] is True
        assert export_body["ducking_applied"] is True
        assert export_body["subtitles_burned"] is True
        assert export_body["loudness_normalized"] is True
        assert export_body["srt_url"] is not None
        assert export_body["av_sync_delta_ms"] is not None
        assert float(export_body["av_sync_delta_ms"]) <= 40.0

        # Exported SRT URL streams cleanly as text/plain; charset=utf-8.
        exported_srt_resp = await client.get(export_body["srt_url"])
        assert exported_srt_resp.status_code == 200
        assert exported_srt_resp.headers["content-type"].lower() == "text/plain; charset=utf-8"
        assert len(parse_srt(exported_srt_resp.text)) == 2

        # Exported MP4 exists on disk with audible 48 kHz stereo audio.
        exported_mp4 = project_root / export_body["asset"]["rel_path"]
        assert await asyncio.to_thread(_is_file_sync, exported_mp4)
        exported_vol = await detect_audio_volume(exported_mp4)
        assert exported_vol["has_audio"] is True
        assert exported_vol["audible"] is True
        assert exported_vol["sample_rate"] == 48000
        assert exported_vol["channels"] == 2
