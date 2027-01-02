"""Ungated open-weight model registry loader and manifest validation."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, ValidationError

from rigslate_server.config import HardwareTierId
from rigslate_server.errors import (
    ModelIntegrityError,
    PathSecurityError,
    ResourceNotFoundError,
)
from rigslate_server.security import (
    ALLOWED_DOWNLOAD_HOSTS,
    assert_within_root,
    validate_download_url,
    validate_weight_filename,
)

ModelKind = Literal[
    "dit",
    "vae",
    "text_encoder",
    "clip_vision",
    "camera_lora",
    "distill_lora",
    "image_gen",
    "audio_gen",
    "upscaler",
    "interpolator",
]

ModelInstallStatus = Literal[
    "not_installed",
    "queued",
    "downloading",
    "verifying",
    "installed",
    "corrupted",
    "failed",
]

ModelDownloadStatus = Literal[
    "queued",
    "downloading",
    "verifying",
    "completed",
    "failed",
]

# Official Hugging Face mirror hosts allowed for fallback mirror_urls under the same HTTPS policy.
_EXTRA_MIRROR_HOSTS: frozenset[str] = frozenset({"hf-mirror.com"})
ALLOWED_MIRROR_HOSTS: frozenset[str] = ALLOWED_DOWNLOAD_HOSTS | _EXTRA_MIRROR_HOSTS

_LOOPBACK_TEST_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_SHA256_LOWER_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_SUBDIR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_CONTROL_OR_WHITESPACE_RE = re.compile(r"[\x00-\x20\x7f]")
_CANONICAL_TIER_ORDER: tuple[HardwareTierId, ...] = (
    "tier_low_8g",
    "tier_mid_12g",
    "tier_std_16g",
    "tier_pro_24g",
)
MODEL_TARGET_SUBDIRS: tuple[str, ...] = (
    "checkpoints",
    "diffusion_models",
    "loras",
    "vae",
    "text_encoders",
    "clip_vision",
    "upscale_models",
    "latent_upscale_models",
    "mmaudio",
    "frame_interpolation",
    "audio_encoders",
    "tts",
)


class RegistryModelEntry(BaseModel):
    """Curated open-weight artifact specification from registry/models.json."""

    model_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=200)
    kind: ModelKind
    repo_id: str = Field(min_length=1, max_length=256)
    filename: str = Field(min_length=1, max_length=255)
    target_subdir: str = Field(min_length=1, max_length=128)
    download_url: str = Field(min_length=1)
    mirror_urls: list[str] = Field(default_factory=list)
    size_bytes: int
    sha256: str
    license: str = Field(min_length=1, max_length=128)
    requires_auth: bool = False
    min_vram_gb: int = Field(default=8, ge=0)
    tiers: list[HardwareTierId] = Field(default_factory=list)


class StarterPackSummary(BaseModel):
    """Hardware-tier starter pack bundle metadata and download budget."""

    tier_id: HardwareTierId
    name: str
    description: str
    min_vram_gb: int
    recommended_free_disk_gb: int
    model_ids: list[str] = Field(default_factory=list)
    total_size_bytes: int
    total_size_gb: float
    installed_count: int = 0
    installed_size_bytes: int = 0
    remaining_download_bytes: int = 0
    ready: bool = False


class ModelStatusOut(BaseModel):
    """Combined registry specification, on-disk install state, and transfer telemetry."""

    model_id: str
    name: str
    kind: ModelKind
    repo_id: str
    filename: str
    target_subdir: str
    download_url: str
    mirror_urls: list[str] = Field(default_factory=list)
    size_bytes: int
    sha256: str
    license: str
    requires_auth: bool = False
    min_vram_gb: int = 8
    tiers: list[HardwareTierId] = Field(default_factory=list)
    installed: bool = False
    status: ModelInstallStatus = "not_installed"
    local_rel_path: str | None = None
    installed_size_bytes: int = 0
    verified_at: str | None = None
    bytes_done: int = 0
    bytes_total: int = 0
    speed_bps: int = 0
    error_code: str | None = None
    error_message: str | None = None


class DiskUsageBreakdownOut(BaseModel):
    """Disk storage footprint for installed model weights grouped by model kind."""

    models_dir: str
    by_kind: dict[str, int] = Field(default_factory=dict)
    total_installed_bytes: int = 0
    partial_downloads_bytes: int = 0
    disk_free_bytes: int = 0
    disk_total_bytes: int = 0
    installed_model_count: int = 0


def _validate_target_subdir(target_subdir: str) -> str:
    cleaned = target_subdir.strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or _SAFE_SUBDIR_RE.fullmatch(cleaned) is None
    ):
        raise PathSecurityError(
            "Model target subdirectory must be a single safe relative folder name.",
            diagnostic_detail=f"Rejected target_subdir: {target_subdir!r}",
        )
    return cleaned


def _validate_model_id(model_id: str) -> str:
    cleaned = model_id.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or _SAFE_IDENTIFIER_RE.fullmatch(cleaned) is None
    ):
        raise PathSecurityError(
            "Model identifier contains disallowed path or control characters.",
            diagnostic_detail=f"Rejected model_id: {model_id!r}",
        )
    return cleaned


def _is_valid_loopback_test_url(raw: str) -> bool:
    if not raw or "\\" in raw or _CONTROL_OR_WHITESPACE_RE.search(raw) is not None:
        return False
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False
    if port is not None and port == 0:
        return False
    hostname = (parsed.hostname or "").lower()
    return hostname in _LOOPBACK_TEST_HOSTS


def _is_valid_extra_mirror_url(raw: str) -> bool:
    if not raw or "\\" in raw or _CONTROL_OR_WHITESPACE_RE.search(raw) is not None:
        return False
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False
    if port not in (None, 443):
        return False
    hostname = (parsed.hostname or "").lower()
    return hostname in _EXTRA_MIRROR_HOSTS


def validate_model_url(
    url: str,
    *,
    allow_mirror_host: bool = False,
    allow_local_test_url: bool = False,
) -> str:
    """Validate a model download or mirror URL against HTTPS host allowlists."""
    raw = url.strip()
    if allow_local_test_url and _is_valid_loopback_test_url(raw):
        return raw

    try:
        return validate_download_url(raw)
    except PathSecurityError:
        if allow_mirror_host and _is_valid_extra_mirror_url(raw):
            return raw
        raise


def _validate_registry_entry(
    entry: RegistryModelEntry,
    *,
    allow_local_test_urls: bool = False,
) -> RegistryModelEntry:
    model_id = _validate_model_id(entry.model_id)

    if entry.requires_auth is not False:
        raise ModelIntegrityError(
            f"Model '{model_id}' requires authentication and violates the ungated model policy.",
            error_code="GATED_MODEL_REJECTED",
            primary_action="Select an Ungated Open-Weight Model",
            diagnostic_detail=f"requires_auth={entry.requires_auth!r} on model_id={model_id!r}",
        )

    filename = validate_weight_filename(entry.filename)
    target_subdir = _validate_target_subdir(entry.target_subdir)
    download_url = validate_model_url(
        entry.download_url,
        allow_mirror_host=False,
        allow_local_test_url=allow_local_test_urls,
    )
    validated_mirrors = [
        validate_model_url(
            mirror_url,
            allow_mirror_host=True,
            allow_local_test_url=allow_local_test_urls,
        )
        for mirror_url in entry.mirror_urls
    ]

    if _SHA256_LOWER_HEX_RE.fullmatch(entry.sha256) is None:
        raise ModelIntegrityError(
            f"Model '{model_id}' has an invalid SHA-256 digest; expected 64 lowercase hex chars.",
            error_code="INVALID_CHECKSUM",
            primary_action="Repair Model Registry Manifest",
            diagnostic_detail=f"Invalid sha256={entry.sha256!r} on model_id={model_id!r}",
        )

    if entry.size_bytes <= 0:
        raise ModelIntegrityError(
            f"Model '{model_id}' must declare a positive byte size.",
            error_code="INVALID_MANIFEST",
            primary_action="Repair Model Registry Manifest",
            diagnostic_detail=f"size_bytes={entry.size_bytes} on model_id={model_id!r}",
        )

    if not entry.license.strip():
        raise ModelIntegrityError(
            f"Model '{model_id}' must declare an explicit upstream license.",
            error_code="INVALID_MANIFEST",
            primary_action="Repair Model Registry Manifest",
        )

    return entry.model_copy(
        update={
            "model_id": model_id,
            "filename": filename,
            "target_subdir": target_subdir,
            "download_url": download_url,
            "mirror_urls": validated_mirrors,
        }
    )


class ModelRegistry:
    """Validated in-memory catalog of ungated open-weight models and starter packs."""

    def __init__(
        self,
        manifest_path: Path,
        *,
        allow_local_test_urls: bool = False,
    ) -> None:
        resolved_path = manifest_path / "models.json" if manifest_path.is_dir() else manifest_path
        self.manifest_path = resolved_path
        self._entries: dict[str, RegistryModelEntry] = {}
        self._starter_packs: dict[str, StarterPackSummary] = {}

        try:
            raw_text = resolved_path.read_text(encoding="utf-8")
            raw_data = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelIntegrityError(
                f"Failed to load model registry manifest at '{resolved_path}'.",
                error_code="INVALID_MANIFEST",
                primary_action="Repair Model Registry Manifest",
                diagnostic_detail=str(exc),
            ) from exc

        if not isinstance(raw_data, dict):
            raise ModelIntegrityError(
                "Model registry manifest root must be a JSON object.",
                error_code="INVALID_MANIFEST",
                primary_action="Repair Model Registry Manifest",
            )

        self._load_mapping(raw_data, allow_local_test_urls=allow_local_test_urls)

    @classmethod
    def from_dict(
        cls,
        raw_data: Mapping[str, Any],
        *,
        allow_local_test_urls: bool = False,
    ) -> ModelRegistry:
        """Build and strictly validate a ModelRegistry from an in-memory manifest mapping."""
        instance = cls.__new__(cls)
        instance.manifest_path = Path("<memory>")
        instance._entries = {}
        instance._starter_packs = {}
        instance._load_mapping(raw_data, allow_local_test_urls=allow_local_test_urls)
        return instance

    @classmethod
    def from_entries(
        cls,
        entries: Sequence[RegistryModelEntry],
        *,
        starter_packs: Mapping[str, StarterPackSummary] | None = None,
        allow_local_test_urls: bool = False,
    ) -> ModelRegistry:
        """Build and strictly validate a ModelRegistry from model entry instances."""
        instance = cls.__new__(cls)
        instance.manifest_path = Path("<memory>")
        instance._entries = {}
        instance._starter_packs = {}
        for item in entries:
            validated = _validate_registry_entry(
                item,
                allow_local_test_urls=allow_local_test_urls,
            )
            if validated.model_id in instance._entries:
                raise ModelIntegrityError(
                    f"Duplicate model_id '{validated.model_id}' in model registry.",
                    error_code="INVALID_MANIFEST",
                    primary_action="Repair Model Registry Manifest",
                )
            instance._entries[validated.model_id] = validated

        if starter_packs is not None:
            for tier_id, pack in starter_packs.items():
                for pack_model_id in pack.model_ids:
                    if pack_model_id not in instance._entries:
                        raise ModelIntegrityError(
                            f"Starter pack '{tier_id}' references unknown model '{pack_model_id}'.",
                            error_code="INVALID_MANIFEST",
                            primary_action="Repair Model Registry Manifest",
                        )
                instance._starter_packs[tier_id] = pack.model_copy()

        return instance

    def _load_mapping(
        self,
        raw_data: Mapping[str, Any],
        *,
        allow_local_test_urls: bool,
    ) -> None:
        raw_models = raw_data.get("models")
        if not isinstance(raw_models, list):
            raise ModelIntegrityError(
                "Model registry manifest must contain a 'models' array.",
                error_code="INVALID_MANIFEST",
                primary_action="Repair Model Registry Manifest",
            )

        for index, raw_entry in enumerate(raw_models):
            if not isinstance(raw_entry, dict):
                raise ModelIntegrityError(
                    f"Model registry entry at index {index} must be a JSON object.",
                    error_code="INVALID_MANIFEST",
                    primary_action="Repair Model Registry Manifest",
                )
            try:
                parsed_entry = RegistryModelEntry.model_validate(raw_entry)
            except ValidationError as exc:
                raise ModelIntegrityError(
                    f"Model registry entry at index {index} failed schema validation.",
                    error_code="INVALID_MANIFEST",
                    primary_action="Repair Model Registry Manifest",
                    diagnostic_detail=str(exc),
                ) from exc

            validated_entry = _validate_registry_entry(
                parsed_entry,
                allow_local_test_urls=allow_local_test_urls,
            )
            if validated_entry.model_id in self._entries:
                raise ModelIntegrityError(
                    f"Duplicate model_id '{validated_entry.model_id}' in model registry.",
                    error_code="INVALID_MANIFEST",
                    primary_action="Repair Model Registry Manifest",
                )
            self._entries[validated_entry.model_id] = validated_entry

        raw_packs = raw_data.get("starter_packs", {})
        if raw_packs is None:
            raw_packs = {}
        if not isinstance(raw_packs, dict):
            raise ModelIntegrityError(
                "Model registry 'starter_packs' must be a JSON object.",
                error_code="INVALID_MANIFEST",
                primary_action="Repair Model Registry Manifest",
            )

        for tier_id, raw_pack in raw_packs.items():
            if not isinstance(raw_pack, dict):
                raise ModelIntegrityError(
                    f"Starter pack '{tier_id}' must be a JSON object.",
                    error_code="INVALID_MANIFEST",
                    primary_action="Repair Model Registry Manifest",
                )
            raw_model_ids = raw_pack.get("model_ids")
            if not isinstance(raw_model_ids, list) or not raw_model_ids:
                raise ModelIntegrityError(
                    f"Starter pack '{tier_id}' must declare a non-empty 'model_ids' list.",
                    error_code="INVALID_MANIFEST",
                    primary_action="Repair Model Registry Manifest",
                )

            pack_model_ids: list[str] = []
            computed_bytes = 0
            for pack_model_id in raw_model_ids:
                if not isinstance(pack_model_id, str) or pack_model_id not in self._entries:
                    raise ModelIntegrityError(
                        f"Starter pack '{tier_id}' references unknown model '{pack_model_id}'.",
                        error_code="INVALID_MANIFEST",
                        primary_action="Repair Model Registry Manifest",
                    )
                pack_model_ids.append(pack_model_id)
                computed_bytes += self._entries[pack_model_id].size_bytes

            raw_total = raw_pack.get("total_size_bytes")
            total_size_bytes = (
                int(raw_total)
                if isinstance(raw_total, int) and not isinstance(raw_total, bool) and raw_total > 0
                else computed_bytes
            )

            try:
                summary = StarterPackSummary.model_validate(
                    {
                        "tier_id": tier_id,
                        "name": raw_pack.get("name", tier_id),
                        "description": raw_pack.get("description", ""),
                        "min_vram_gb": raw_pack.get("min_vram_gb", 8),
                        "recommended_free_disk_gb": raw_pack.get("recommended_free_disk_gb", 25),
                        "model_ids": pack_model_ids,
                        "total_size_bytes": total_size_bytes,
                        "total_size_gb": round(total_size_bytes / (1024**3), 2),
                        "installed_count": 0,
                        "installed_size_bytes": 0,
                        "remaining_download_bytes": total_size_bytes,
                        "ready": False,
                    }
                )
            except ValidationError as exc:
                raise ModelIntegrityError(
                    f"Starter pack '{tier_id}' failed schema validation.",
                    error_code="INVALID_MANIFEST",
                    primary_action="Repair Model Registry Manifest",
                    diagnostic_detail=str(exc),
                ) from exc

            self._starter_packs[str(tier_id)] = summary

    def list_entries(
        self,
        *,
        kind: ModelKind | None = None,
        tier: HardwareTierId | None = None,
    ) -> list[RegistryModelEntry]:
        """Return validated registry model entries, optionally filtered by kind or tier."""
        results: list[RegistryModelEntry] = []
        for entry in self._entries.values():
            if kind is not None and entry.kind != kind:
                continue
            if tier is not None and tier not in entry.tiers:
                continue
            results.append(entry)
        return results

    def get_entry(self, model_id: str) -> RegistryModelEntry:
        """Look up a single registry entry by model_id or raise ResourceNotFoundError."""
        entry = self._entries.get(model_id)
        if entry is None:
            raise ResourceNotFoundError(
                f"Model '{model_id}' was not found in the RigSlate registry.",
                primary_action="Refresh Model Catalog",
            )
        return entry

    def get_starter_pack(self, tier_id: str) -> StarterPackSummary:
        """Look up the starter pack summary for a hardware tier or raise ResourceNotFoundError."""
        pack = self._starter_packs.get(tier_id)
        if pack is None:
            raise ResourceNotFoundError(
                f"Starter pack for tier '{tier_id}' was not found in the registry.",
                primary_action="Select a Supported Hardware Tier",
            )
        return pack.model_copy()

    def list_starter_packs(self) -> list[StarterPackSummary]:
        """Return starter pack summaries ordered from lowest to highest VRAM tier."""
        ordered: list[StarterPackSummary] = []
        seen: set[str] = set()
        for tier_id in _CANONICAL_TIER_ORDER:
            pack = self._starter_packs.get(tier_id)
            if pack is not None:
                ordered.append(pack.model_copy())
                seen.add(tier_id)
        for extra_tier_id in sorted(self._starter_packs.keys()):
            if extra_tier_id not in seen:
                ordered.append(self._starter_packs[extra_tier_id].model_copy())
        return ordered

    @staticmethod
    def resolve_local_path(entry: RegistryModelEntry, models_dir: Path) -> Path:
        """Resolve a model's target on-disk path strictly contained within models_dir."""
        safe_subdir = _validate_target_subdir(entry.target_subdir)
        safe_filename = validate_weight_filename(entry.filename)
        candidate = models_dir / safe_subdir / safe_filename
        return assert_within_root(candidate, models_dir)
