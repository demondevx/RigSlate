"""Runtime configuration for the RigSlate local control plane."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

EngineMode = Literal["mock", "comfyui"]
HardwareTierId = Literal["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"]

DEFAULT_HOME_DIR = Path.home() / ".rigslate"
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

MODEL_CACHE_SUBDIRS: tuple[str, ...] = (
    "checkpoints",
    "diffusion_models",
    "loras",
    "vae",
    "text_encoders",
    "clip_vision",
    "upscale_models",
    "latent_upscale_models",
    "mmaudio",
    ".downloads",
)


def is_loopback_engine_url(url: str) -> bool:
    """Return True when the given engine URL resolves to a loopback host."""
    try:
        hostname = (urlsplit(url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return hostname in _LOOPBACK_HOSTS


def resolve_repo_root() -> Path:
    """Locate the repository root containing registry/ and engine/."""
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "registry").exists() or (candidate / "apps").exists():
        return candidate
    return Path.cwd()


class PersistedSettings(BaseModel):
    """User-editable local settings stored in ~/.rigslate/config.json."""

    projects_root: str
    models_dir: str
    engine_url: str = "http://127.0.0.1:8188"
    managed_engine: bool = True
    hardware_tier_override: HardwareTierId | None = None
    setup_completed: bool = False
    allow_lan_engine: bool = False


class AppConfig(BaseSettings):
    """Environment-backed server configuration."""

    model_config = SettingsConfigDict(
        env_prefix="RIGSLATE_",
        env_file=None,
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8420
    engine: EngineMode = "mock"
    engine_url: str = "http://127.0.0.1:8188"
    home_dir: Path = Field(default_factory=lambda: DEFAULT_HOME_DIR)
    projects_root: Path | None = None
    models_dir: Path | None = None
    db_path: Path | None = None
    repo_root: Path = Field(default_factory=resolve_repo_root)
    managed_engine: bool = False
    hardware_tier_override: HardwareTierId | None = None
    allow_lan_host: bool = False
    allow_lan_engine: bool = False
    mock_step_delay_sec: float = 0.05

    @property
    def resolved_db_path(self) -> Path:
        return self.db_path if self.db_path is not None else self.home_dir / "rigslate.db"

    @property
    def resolved_projects_root(self) -> Path:
        if self.projects_root is not None:
            return self.projects_root
        return self.home_dir / "projects"

    @property
    def resolved_models_dir(self) -> Path:
        if self.models_dir is not None:
            return self.models_dir
        return self.home_dir / "models"

    @property
    def resolved_logs_dir(self) -> Path:
        return self.home_dir / "logs"

    @property
    def config_file_path(self) -> Path:
        return self.home_dir / "config.json"

    @property
    def registry_dir(self) -> Path:
        return self.repo_root / "registry"

    @property
    def engine_dir(self) -> Path:
        return self.repo_root / "engine"

    @property
    def static_web_dir(self) -> Path:
        return self.repo_root / "apps" / "web" / "dist"

    def ensure_directories(self) -> None:
        self.home_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_projects_root.mkdir(parents=True, exist_ok=True)
        self.resolved_models_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_logs_dir.mkdir(parents=True, exist_ok=True)
        for subdir in MODEL_CACHE_SUBDIRS:
            (self.resolved_models_dir / subdir).mkdir(parents=True, exist_ok=True)

    def load_persisted_settings(self) -> PersistedSettings:
        self.ensure_directories()
        if self.config_file_path.exists():
            raw = json.loads(self.config_file_path.read_text(encoding="utf-8"))
            settings = PersistedSettings.model_validate(raw)
            updates: dict[str, object] = {}
            if self.allow_lan_engine and not settings.allow_lan_engine:
                updates["allow_lan_engine"] = True
            if (
                self.engine_url != "http://127.0.0.1:8188"
                and settings.engine_url != self.engine_url
            ):
                updates["engine_url"] = self.engine_url
            effective_url = str(updates.get("engine_url", settings.engine_url))
            if not is_loopback_engine_url(effective_url) and settings.managed_engine:
                updates["managed_engine"] = False
            if updates:
                settings = settings.model_copy(update=updates)
            return settings
        effective_managed = self.managed_engine and is_loopback_engine_url(self.engine_url)
        settings = PersistedSettings(
            projects_root=str(self.resolved_projects_root),
            models_dir=str(self.resolved_models_dir),
            engine_url=self.engine_url,
            managed_engine=effective_managed,
            hardware_tier_override=self.hardware_tier_override,
            allow_lan_engine=self.allow_lan_engine,
        )
        self.save_persisted_settings(settings)
        return settings

    def save_persisted_settings(self, settings: PersistedSettings) -> None:
        self.home_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.config_file_path.with_suffix(".json.tmp")
        tmp_path.write_text(settings.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(self.config_file_path)
