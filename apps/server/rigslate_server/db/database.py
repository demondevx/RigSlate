"""Async SQLite WAL database manager with programmatic Alembic migrations."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from alembic import command
from alembic.config import Config as AlembicConfig

_SERVER_ROOT = Path(__file__).resolve().parents[2]
_ALEMBIC_DIR = _SERVER_ROOT / "alembic"
_ALEMBIC_INI = _SERVER_ROOT / "alembic.ini"
_BUSY_TIMEOUT_MS = 5000
_SQLITE_TIMEOUT_SEC = _BUSY_TIMEOUT_MS / 1000.0


def _escape_ini_value(value: str) -> str:
    # Alembic uses ConfigParser interpolation, so literal '%' in paths must be doubled.
    return value.replace("%", "%%")


class Database:
    """Async SQLite connection manager enforcing WAL mode and serialized writes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._write_lock = asyncio.Lock()

    def _run_migrations(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        alembic_cfg = AlembicConfig(str(_ALEMBIC_INI)) if _ALEMBIC_INI.exists() else AlembicConfig()
        alembic_cfg.set_main_option("script_location", _escape_ini_value(str(_ALEMBIC_DIR)))
        sqlite_url = f"sqlite:///{self.db_path.resolve().as_posix()}"
        alembic_cfg.set_main_option("sqlalchemy.url", _escape_ini_value(sqlite_url))
        alembic_cfg.attributes["configure_logger"] = False
        command.upgrade(alembic_cfg, "head")

    async def initialize(self) -> None:
        """Create parent directories, run Alembic migrations, and configure WAL pragmas."""
        async with self._write_lock:
            await asyncio.to_thread(self._run_migrations)
            async with aiosqlite.connect(self.db_path, timeout=_SQLITE_TIMEOUT_SEC) as conn:
                await conn.execute("PRAGMA journal_mode = WAL;")
                await conn.execute("PRAGMA synchronous = NORMAL;")
                await conn.execute("PRAGMA foreign_keys = ON;")
                await conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS};")
                await conn.commit()

    @asynccontextmanager
    async def read_conn(self) -> AsyncIterator[aiosqlite.Connection]:
        """Yield a read-ready SQLite connection with foreign keys and busy timeout enabled."""
        async with aiosqlite.connect(self.db_path, timeout=_SQLITE_TIMEOUT_SEC) as conn:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA foreign_keys = ON;")
            await conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS};")
            yield conn

    @asynccontextmanager
    async def write_conn(self) -> AsyncIterator[aiosqlite.Connection]:
        """Yield a lock-serialized write connection that commits on exit or rolls back."""
        async with (
            self._write_lock,
            aiosqlite.connect(self.db_path, timeout=_SQLITE_TIMEOUT_SEC) as conn,
        ):
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode = WAL;")
            await conn.execute("PRAGMA synchronous = NORMAL;")
            await conn.execute("PRAGMA foreign_keys = ON;")
            await conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS};")
            try:
                yield conn
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

    async def check_wal_mode(self) -> str:
        """Return the active SQLite journal mode string."""
        async with self.read_conn() as conn:
            cursor = await conn.execute("PRAGMA journal_mode;")
            row = await cursor.fetchone()
            if row is None:
                return "unknown"
            return str(row[0]).lower()
