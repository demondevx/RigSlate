"""Shared pytest fixtures and media helpers for RigSlate backend tests."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw
from rigslate_server.config import AppConfig
from rigslate_server.db.database import Database
from rigslate_server.db.repositories import Repository


def _create_png_bytes(
    width: int = 320,
    height: int = 180,
    color: tuple[int, int, int] = (36, 78, 142),
) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        (width // 6, height // 6, width - width // 6, height - height // 6),
        fill=(212, 168, 72),
        outline=(240, 244, 248),
        width=3,
    )
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def _probe_with_ffprobe(media_path: Path) -> dict[str, Any]:
    ffprobe_bin = shutil.which("ffprobe")
    assert ffprobe_bin is not None, "ffprobe must be available on PATH for media verification"
    result = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"ffprobe failed on {media_path}: {result.stderr}"
    parsed = json.loads(result.stdout)
    assert isinstance(parsed, dict)
    return parsed


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def make_config(tmp_path: Path, repo_root: Path) -> Callable[..., AppConfig]:
    counter = 0

    def _build(
        *,
        mock_step_delay_sec: float = 0.01,
        engine: str = "mock",
    ) -> AppConfig:
        nonlocal counter
        counter += 1
        base = tmp_path / f"env_{counter}"
        home_dir = base / "rigslate_home"
        return AppConfig(
            engine=engine,  # type: ignore[arg-type]
            home_dir=home_dir,
            projects_root=base / "projects",
            models_dir=base / "models",
            db_path=home_dir / "rigslate.db",
            repo_root=repo_root,
            mock_step_delay_sec=mock_step_delay_sec,
        )

    return _build


@pytest.fixture
def isolated_config(make_config: Callable[..., AppConfig]) -> AppConfig:
    return make_config(mock_step_delay_sec=0.01)


@pytest.fixture
async def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "test_rigslate.db")
    await database.initialize()
    return database


@pytest.fixture
async def repo(db: Database) -> Repository:
    return Repository(db)


@pytest.fixture
def make_png_bytes() -> Callable[..., bytes]:
    return _create_png_bytes


@pytest.fixture
def sample_start_frame_png(tmp_path: Path) -> Path:
    png_path = tmp_path / "start_frame.png"
    png_path.write_bytes(_create_png_bytes(width=320, height=180))
    return png_path


@pytest.fixture
def ffprobe_inspect() -> Callable[[Path], dict[str, Any]]:
    return _probe_with_ffprobe
