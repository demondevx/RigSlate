"""Unified cross-platform command-line interface for RigSlate."""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import webbrowser
from collections.abc import Coroutine, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

import httpx
import uvicorn
from pydantic import ValidationError

from rigslate_server import __version__
from rigslate_server.api.presets import load_presets_registry
from rigslate_server.config import (
    AppConfig,
    EngineMode,
    HardwareTierId,
    PersistedSettings,
)
from rigslate_server.db.database import Database
from rigslate_server.db.repositories import Repository
from rigslate_server.errors import (
    DiskLowError,
    ModelIntegrityError,
    PathSecurityError,
    ResourceNotFoundError,
    RigSlateError,
)
from rigslate_server.hardware.profiler import probe_hardware
from rigslate_server.main import create_app
from rigslate_server.media.ffmpeg import find_ffmpeg
from rigslate_server.models.downloader import ModelManager
from rigslate_server.models.registry import (
    ModelRegistry,
    RegistryModelEntry,
    StarterPackSummary,
    validate_model_url,
)
from rigslate_server.security import validate_engine_url, validate_weight_filename
from rigslate_server.supervisor.comfyui_supervisor import (
    load_nodes_manifest,
    validate_object_info,
)
from rigslate_server.ws_hub import EventHub

_T = TypeVar("_T")

SUPPORTED_TIERS: tuple[HardwareTierId, ...] = (
    "tier_low_8g",
    "tier_mid_12g",
    "tier_std_16g",
    "tier_pro_24g",
)
SUPPORTED_ENGINES: tuple[EngineMode, ...] = ("mock", "comfyui")

_BYTES_PER_GIB = 1024**3
_BYTES_PER_MIB = 1024**2
_ENGINE_PROBE_TIMEOUT_SEC = 2.0
_FFMPEG_VERSION_TIMEOUT_SEC = 2.0
_BROWSER_WAIT_TIMEOUT_SEC = 15.0
_BROWSER_POLL_INTERVAL_SEC = 0.2
_CONTROL_OR_WHITESPACE_RE = re.compile(r"[\x00-\x20\x7f]")


@dataclass(frozen=True, slots=True)
class PlannedModelDownload:
    """Validated model artifact entry within a CLI download plan."""

    model_id: str
    name: str
    kind: str
    filename: str
    target_subdir: str
    target_path: Path
    download_url: str
    mirror_urls: tuple[str, ...]
    size_bytes: int
    license: str
    requires_auth: bool
    already_present: bool
    existing_size_bytes: int


@dataclass(frozen=True, slots=True)
class DownloadPlan:
    """Resolved and policy-validated download plan for CLI dry-run or execution."""

    models_dir: Path
    tier_id: HardwareTierId | None
    pack_name: str | None
    items: tuple[PlannedModelDownload, ...]
    total_size_bytes: int
    remaining_download_bytes: int
    disk_free_bytes: int
    recommended_free_disk_gb: int | None
    has_sufficient_disk: bool
    meets_recommended_headroom: bool


def _run_async(coro: Coroutine[Any, Any, _T]) -> _T:
    """Execute an async coroutine safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def _home_prefix_variants(home_dir: Path | None = None) -> list[str]:
    home_base = home_dir if home_dir is not None else Path.home()
    home_resolved = home_base.resolve(strict=False)
    variants: list[str] = []
    for item in (home_base, home_resolved):
        for candidate in (str(item), item.as_posix()):
            cleaned = candidate.rstrip("/\\")
            if cleaned and cleaned not in variants:
                variants.append(cleaned)
    variants.sort(key=len, reverse=True)
    return variants


def redact_path(path: Path | str, *, home_dir: Path | None = None) -> str:
    """Replace the user's home directory prefix with '~' for privacy-safe diagnostics."""
    raw = str(path)
    if not raw:
        return raw

    case_insensitive = os.name == "nt"
    raw_cmp = raw.lower() if case_insensitive else raw

    for prefix in _home_prefix_variants(home_dir):
        prefix_cmp = prefix.lower() if case_insensitive else prefix
        if raw_cmp == prefix_cmp:
            return "~"
        if raw_cmp.startswith(prefix_cmp) and raw[len(prefix)] in ("/", "\\"):
            remainder = raw[len(prefix) :].replace("\\", "/")
            return f"~{remainder}"

    return raw


def redact_home_in_text(text: str, *, home_dir: Path | None = None) -> str:
    """Redact any embedded home directory path substrings from free-form diagnostic text."""
    if not text:
        return text

    flags = re.IGNORECASE if os.name == "nt" else 0
    redacted = text
    for prefix in _home_prefix_variants(home_dir):
        pattern = re.compile(
            re.escape(prefix) + r"(?=$|[/\\:\s'\"`,;)\]])",
            flags=flags,
        )
        redacted = pattern.sub("~", redacted)
    return redacted


def _read_persisted_settings_readonly(config: AppConfig) -> PersistedSettings | None:
    path = config.config_file_path
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return PersistedSettings.model_validate(raw)
    except (OSError, json.JSONDecodeError, ValidationError):
        return None


def _resolve_existing_parent(path: Path) -> Path:
    candidate = path.expanduser()
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    if candidate.exists():
        return candidate
    home = Path.home()
    return home if home.exists() else Path.cwd()


def probe_ffmpeg_version(*, timeout_sec: float = _FFMPEG_VERSION_TIMEOUT_SEC) -> str | None:
    """Return the first line of `ffmpeg -version`, or None if unavailable."""
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        return None
    try:
        result = subprocess.run(
            [ffmpeg_bin, "-version"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if result.returncode != 0 or not result.stdout:
        return None

    for line in result.stdout.splitlines():
        stripped = line.strip()
        if stripped:
            return redact_home_in_text(stripped)
    return None


def _sanitize_rejected_url(raw_url: str) -> str:
    try:
        parsed = urlsplit(raw_url.strip())
    except ValueError:
        return "<invalid-url>"
    host = parsed.hostname or "<invalid-host>"
    scheme = parsed.scheme or "http"
    port_suffix = f":{parsed.port}" if parsed.port is not None else ""
    return f"{scheme}://{host}{port_suffix}"


def _probe_engine_status(
    *,
    mode: EngineMode,
    raw_engine_url: str,
    nodes_manifest_path: Path,
    mock_mode: bool,
    check_engine: bool,
) -> dict[str, Any]:
    effective_mode: EngineMode = "mock" if mock_mode else mode

    try:
        sanitized_url = validate_engine_url(raw_engine_url, allow_lan=False)
    except PathSecurityError as exc:
        return {
            "mode": effective_mode,
            "url": _sanitize_rejected_url(raw_engine_url),
            "probed": False,
            "connected": False,
            "missing_nodes": [],
            "error": exc.message,
        }

    if mock_mode or not check_engine:
        reason = "probe skipped in mock mode" if mock_mode else "probe skipped by flag"
        return {
            "mode": effective_mode,
            "url": sanitized_url,
            "probed": False,
            "connected": False,
            "missing_nodes": [],
            "error": reason,
        }

    object_info_url = f"{sanitized_url}/object_info"
    try:
        with httpx.Client(
            timeout=_ENGINE_PROBE_TIMEOUT_SEC,
            follow_redirects=False,
        ) as client:
            response = client.get(object_info_url)
            response.raise_for_status()
            payload: Any = response.json()
    except (httpx.HTTPError, ValueError, OSError) as exc:
        return {
            "mode": effective_mode,
            "url": sanitized_url,
            "probed": True,
            "connected": False,
            "missing_nodes": [],
            "error": redact_home_in_text(f"{type(exc).__name__}: {exc}"),
        }

    if not isinstance(payload, dict):
        return {
            "mode": effective_mode,
            "url": sanitized_url,
            "probed": True,
            "connected": False,
            "missing_nodes": [],
            "error": f"Unexpected /object_info payload type: {type(payload).__name__}",
        }

    missing_nodes: list[str] = []
    manifest_error: str | None = None
    if nodes_manifest_path.is_file():
        try:
            manifest = load_nodes_manifest(nodes_manifest_path)
            missing_nodes = validate_object_info(payload, manifest)
        except (OSError, ValueError, KeyError) as exc:
            manifest_error = redact_home_in_text(f"Nodes manifest error: {exc}")

    return {
        "mode": effective_mode,
        "url": sanitized_url,
        "probed": True,
        "connected": True,
        "missing_nodes": missing_nodes,
        "error": manifest_error,
    }


def build_doctor_report(
    *,
    config: AppConfig | None = None,
    mock_mode: bool = False,
    check_engine: bool = True,
) -> dict[str, Any]:
    """Collect a structured, privacy-redacted environment diagnostics report."""
    resolved_config = config if config is not None else AppConfig()
    persisted = _read_persisted_settings_readonly(resolved_config)
    explicit_fields = resolved_config.model_fields_set

    if resolved_config.models_dir is not None:
        models_dir = resolved_config.models_dir
    elif persisted is not None:
        models_dir = Path(persisted.models_dir)
    else:
        models_dir = resolved_config.resolved_models_dir

    if resolved_config.projects_root is not None:
        projects_root = resolved_config.projects_root
    elif persisted is not None:
        projects_root = Path(persisted.projects_root)
    else:
        projects_root = resolved_config.resolved_projects_root

    if "engine_url" in explicit_fields or persisted is None:
        engine_url = resolved_config.engine_url
    else:
        engine_url = persisted.engine_url

    tier_override = (
        resolved_config.hardware_tier_override
        if resolved_config.hardware_tier_override is not None
        else (persisted.hardware_tier_override if persisted is not None else None)
    )

    hardware_status = _run_async(
        probe_hardware(
            mock_mode=mock_mode,
            disk_path=models_dir,
            tier_override=tier_override,
        )
    )
    ffmpeg_version = probe_ffmpeg_version() if hardware_status.ffmpeg_available else None

    static_ui_built = (resolved_config.static_web_dir / "index.html").is_file()

    presets_count = 0
    models_count = 0
    starter_packs_summary: list[dict[str, Any]] = []
    registry_errors: list[str] = []

    try:
        presets = load_presets_registry(
            resolved_config.registry_dir,
            custom_presets_dir=resolved_config.home_dir / "custom_presets",
        )
        presets_count = len(presets)
    except (RigSlateError, OSError, ValueError) as exc:
        registry_errors.append(redact_home_in_text(f"presets: {exc}"))

    try:
        model_registry = ModelRegistry(resolved_config.registry_dir / "models.json")
        models_count = len(model_registry.list_entries())
        starter_packs_summary = [
            {
                "tier_id": pack.tier_id,
                "name": pack.name,
                "model_count": len(pack.model_ids),
                "total_size_gb": pack.total_size_gb,
                "recommended_free_disk_gb": pack.recommended_free_disk_gb,
            }
            for pack in model_registry.list_starter_packs()
        ]
    except (RigSlateError, OSError, ValueError) as exc:
        registry_errors.append(redact_home_in_text(f"models: {exc}"))

    engine_report = _probe_engine_status(
        mode=resolved_config.engine,
        raw_engine_url=engine_url,
        nodes_manifest_path=resolved_config.engine_dir / "nodes_manifest.json",
        mock_mode=mock_mode,
        check_engine=check_engine,
    )

    registry_report: dict[str, Any] = {
        "presets_count": presets_count,
        "models_count": models_count,
        "starter_packs": starter_packs_summary,
    }
    if registry_errors:
        registry_report["errors"] = registry_errors

    paths_report = {
        "home_dir": redact_path(resolved_config.home_dir),
        "config_file": redact_path(resolved_config.config_file_path),
        "projects_root": redact_path(projects_root),
        "models_dir": redact_path(models_dir),
        "logs_dir": redact_path(resolved_config.resolved_logs_dir),
        "db_path": redact_path(resolved_config.resolved_db_path),
        "repo_root": redact_path(resolved_config.repo_root),
        "static_web_dir": redact_path(resolved_config.static_web_dir),
    }

    return {
        "rigslate_version": __version__,
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "python_version": platform.python_version(),
        "hardware": hardware_status.model_dump(),
        "ffmpeg_version": ffmpeg_version,
        "static_ui_built": static_ui_built,
        "registry": registry_report,
        "engine": engine_report,
        "paths": paths_report,
    }


def format_doctor_markdown(report: dict[str, Any]) -> str:
    """Format a doctor diagnostics report as a clean ASCII GitHub issue Markdown block."""
    os_info = report.get("os", {})
    hw = report.get("hardware", {})
    reg = report.get("registry", {})
    eng = report.get("engine", {})
    paths = report.get("paths", {})

    os_line = (
        f"{os_info.get('system', 'unknown')} "
        f"{os_info.get('release', '')} "
        f"({os_info.get('machine', 'unknown')})"
    ).strip()

    ffmpeg_available = bool(hw.get("ffmpeg_available", False))
    ffprobe_available = bool(hw.get("ffprobe_available", False))
    ffmpeg_version = report.get("ffmpeg_version")
    if ffmpeg_available and ffmpeg_version:
        ffmpeg_line = f"Available ({ffmpeg_version})"
    elif ffmpeg_available:
        ffmpeg_line = "Available"
    else:
        ffmpeg_line = "Not found"

    ffprobe_line = "Available" if ffprobe_available else "Not found"
    static_ui_line = "Yes" if report.get("static_ui_built") else "No"

    connected = bool(eng.get("connected", False))
    eng_error = eng.get("error")
    if connected:
        connected_line = "Yes"
    elif eng_error:
        connected_line = f"No ({eng_error})"
    else:
        connected_line = "No"

    missing_nodes = eng.get("missing_nodes", [])
    missing_nodes_line = ", ".join(str(n) for n in missing_nodes) if missing_nodes else "None"

    lines: list[str] = [
        "## RigSlate Environment Report",
        "",
        f"- **RigSlate Version:** {report.get('rigslate_version', 'unknown')}",
        f"- **OS:** {os_line}",
        f"- **Python:** {report.get('python_version', 'unknown')}",
        f"- **Static Web UI Built:** {static_ui_line}",
        "",
        "### Hardware",
        f"- **GPU:** {hw.get('gpu_name', 'unknown')}",
        (
            "- **VRAM (Total / Free / Effective):** "
            f"{hw.get('vram_total_mb', 0)} MB / "
            f"{hw.get('vram_free_mb', 0)} MB / "
            f"{hw.get('effective_vram_mb', 0)} MB"
        ),
        f"- **System RAM:** {hw.get('ram_total_gb', 0.0)} GB",
        f"- **Disk Free:** {hw.get('disk_free_gb', 0.0)} GB",
        f"- **Detected Tier:** `{hw.get('detected_tier', 'unknown')}`",
        f"- **Active Tier:** `{hw.get('active_tier', 'unknown')}`",
        f"- **FFmpeg:** {ffmpeg_line}",
        f"- **FFprobe:** {ffprobe_line}",
        "",
        "### Inference Engine",
        f"- **Mode:** `{eng.get('mode', 'unknown')}`",
        f"- **URL:** `{eng.get('url', 'unknown')}`",
        f"- **Connected:** {connected_line}",
        f"- **Missing Nodes:** {missing_nodes_line}",
        "",
        "### Registry",
        f"- **Presets:** {reg.get('presets_count', 0)}",
        f"- **Models:** {reg.get('models_count', 0)}",
    ]

    starter_packs = reg.get("starter_packs", [])
    if isinstance(starter_packs, list) and starter_packs:
        lines.append("- **Starter Packs:**")
        for pack in starter_packs:
            if not isinstance(pack, dict):
                continue
            tier_id = pack.get("tier_id", "unknown")
            model_count = pack.get("model_count", 0)
            total_gb = pack.get("total_size_gb", 0.0)
            rec_gb = pack.get("recommended_free_disk_gb", 0)
            lines.append(
                f"  - `{tier_id}`: {model_count} files, {total_gb:.2f} GB "
                f"(recommended free disk: {rec_gb} GB)"
            )

    reg_errors = reg.get("errors", [])
    if isinstance(reg_errors, list) and reg_errors:
        lines.append(f"- **Registry Errors:** {'; '.join(str(err) for err in reg_errors)}")

    lines.extend(
        [
            "",
            "### Paths (Redacted)",
            f"- **Home:** `{paths.get('home_dir', '~')}`",
            f"- **Config:** `{paths.get('config_file', '~/.rigslate/config.json')}`",
            f"- **Projects:** `{paths.get('projects_root', '~/.rigslate/projects')}`",
            f"- **Models:** `{paths.get('models_dir', '~/.rigslate/models')}`",
            f"- **Logs:** `{paths.get('logs_dir', '~/.rigslate/logs')}`",
            f"- **Database:** `{paths.get('db_path', '~/.rigslate/rigslate.db')}`",
            f"- **Repository:** `{paths.get('repo_root', '.')}`",
            f"- **Static Web Dir:** `{paths.get('static_web_dir', 'apps/web/dist')}`",
        ]
    )

    return "\n".join(lines)


def is_loopback_host(host: str) -> bool:
    """Return True only if host is a loopback address or localhost."""
    cleaned = host.strip()
    if not cleaned or _CONTROL_OR_WHITESPACE_RE.search(cleaned) is not None:
        return False
    unwrapped = cleaned[1:-1] if cleaned.startswith("[") and cleaned.endswith("]") else cleaned
    if unwrapped.lower() == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(unwrapped)
    except ValueError:
        return False
    return addr.is_loopback


def validate_bind_host(host: str, *, allow_lan: bool) -> str:
    """Validate server bind host, refusing non-loopback hosts unless allow_lan is True."""
    cleaned = host.strip()
    if not cleaned or _CONTROL_OR_WHITESPACE_RE.search(cleaned) is not None:
        raise PathSecurityError(
            "Bind host must be a non-empty hostname or IP address without whitespace.",
            diagnostic_detail=f"Rejected bind host: {host!r}",
        )

    if not allow_lan and not is_loopback_host(cleaned):
        raise PathSecurityError(
            f"Refusing to bind RigSlate to non-loopback host '{cleaned}' without --allow-lan. "
            "Pass --allow-lan explicitly to expose the local control plane on your network.",
            diagnostic_detail=f"Blocked non-loopback bind host {cleaned!r} with allow_lan=False",
        )
    return cleaned


def _resolve_browser_host(bind_host: str) -> tuple[str, str]:
    """Return (tcp_probe_host, browser_url_host) for a configured bind host."""
    unwrapped = (
        bind_host[1:-1] if bind_host.startswith("[") and bind_host.endswith("]") else bind_host
    )
    if unwrapped in {"0.0.0.0", "::", ""}:
        return ("127.0.0.1", "127.0.0.1")
    if unwrapped == "::1":
        return ("::1", "[::1]")
    try:
        addr = ipaddress.ip_address(unwrapped)
        if isinstance(addr, ipaddress.IPv6Address):
            return (unwrapped, f"[{unwrapped}]")
    except ValueError:
        pass
    return (unwrapped, unwrapped)


def _open_browser_when_ready(
    probe_host: str,
    port: int,
    browser_url: str,
    stop_event: threading.Event,
) -> None:
    deadline = _BROWSER_WAIT_TIMEOUT_SEC
    elapsed = 0.0
    while elapsed < deadline and not stop_event.is_set():
        try:
            with socket.create_connection((probe_host, port), timeout=0.25):
                if not stop_event.is_set():
                    webbrowser.open(browser_url)
                return
        except OSError:
            stop_event.wait(_BROWSER_POLL_INTERVAL_SEC)
            elapsed += _BROWSER_POLL_INTERVAL_SEC


def _validate_models_dir_override(raw_dir: Path) -> Path:
    raw_str = str(raw_dir).strip()
    if not raw_str or "\x00" in raw_str:
        raise PathSecurityError(
            "Models directory must be a valid local filesystem path.",
            diagnostic_detail=f"Rejected models_dir: {raw_dir!r}",
        )
    expanded = Path(raw_str).expanduser()
    if ".." in expanded.parts:
        raise PathSecurityError(
            "Models directory must not contain parent traversal segments ('..').",
            diagnostic_detail=f"Rejected traversal in models_dir: {raw_dir!r}",
        )
    resolved = expanded.resolve(strict=False)
    if resolved.exists() and not resolved.is_dir():
        raise PathSecurityError(
            f"Models directory path points to an existing file: {resolved}",
            diagnostic_detail=f"Not a directory: {resolved}",
        )
    return resolved


def _validate_planned_entry(entry: RegistryModelEntry) -> None:
    if entry.requires_auth is not False:
        raise ModelIntegrityError(
            f"Model '{entry.model_id}' requires authentication and cannot be downloaded.",
            error_code="GATED_MODEL_REJECTED",
        )
    validate_weight_filename(entry.filename)
    validate_model_url(entry.download_url, allow_mirror_host=False)
    for mirror_url in entry.mirror_urls:
        validate_model_url(mirror_url, allow_mirror_host=True)


def build_download_plan(
    *,
    registry: ModelRegistry,
    models_dir: Path,
    tier: HardwareTierId | None = None,
    model_ids: Sequence[str] = (),
) -> DownloadPlan:
    """Resolve, validate, and size-check models for a tier or explicit model IDs."""
    ordered_ids: list[str] = []
    seen: set[str] = set()
    pack: StarterPackSummary | None = None

    if tier is not None:
        pack = registry.get_starter_pack(tier)
        for pack_model_id in pack.model_ids:
            if pack_model_id not in seen:
                ordered_ids.append(pack_model_id)
                seen.add(pack_model_id)

    for raw_id in model_ids:
        cleaned_id = raw_id.strip()
        if cleaned_id and cleaned_id not in seen:
            ordered_ids.append(cleaned_id)
            seen.add(cleaned_id)

    if not ordered_ids:
        raise ValueError("Specify at least one --tier or --model target to build a download plan.")

    resolved_models_dir = _validate_models_dir_override(models_dir)
    planned_items: list[PlannedModelDownload] = []
    total_size_bytes = 0
    remaining_download_bytes = 0

    for model_id in ordered_ids:
        entry = registry.get_entry(model_id)
        _validate_planned_entry(entry)
        target_path = ModelRegistry.resolve_local_path(entry, resolved_models_dir)
        existing_size = target_path.stat().st_size if target_path.is_file() else 0
        already_present = existing_size > 0
        total_size_bytes += entry.size_bytes
        if not already_present:
            remaining_download_bytes += entry.size_bytes

        planned_items.append(
            PlannedModelDownload(
                model_id=entry.model_id,
                name=entry.name,
                kind=entry.kind,
                filename=entry.filename,
                target_subdir=entry.target_subdir,
                target_path=target_path,
                download_url=entry.download_url,
                mirror_urls=tuple(entry.mirror_urls),
                size_bytes=entry.size_bytes,
                license=entry.license,
                requires_auth=entry.requires_auth,
                already_present=already_present,
                existing_size_bytes=existing_size,
            )
        )

    probe_dir = _resolve_existing_parent(resolved_models_dir)
    try:
        disk_free_bytes = shutil.disk_usage(probe_dir).free
    except OSError:
        disk_free_bytes = 0

    recommended_free_disk_gb = pack.recommended_free_disk_gb if pack is not None else None
    has_sufficient_disk = disk_free_bytes >= remaining_download_bytes
    if recommended_free_disk_gb is not None:
        meets_recommended_headroom = disk_free_bytes >= (recommended_free_disk_gb * _BYTES_PER_GIB)
    else:
        safety_margin = min(2 * _BYTES_PER_GIB, max(0, int(remaining_download_bytes * 0.15)))
        meets_recommended_headroom = disk_free_bytes >= (remaining_download_bytes + safety_margin)

    return DownloadPlan(
        models_dir=resolved_models_dir,
        tier_id=tier,
        pack_name=pack.name if pack is not None else None,
        items=tuple(planned_items),
        total_size_bytes=total_size_bytes,
        remaining_download_bytes=remaining_download_bytes,
        disk_free_bytes=disk_free_bytes,
        recommended_free_disk_gb=recommended_free_disk_gb,
        has_sufficient_disk=has_sufficient_disk,
        meets_recommended_headroom=meets_recommended_headroom,
    )


def _format_bytes(size_bytes: int) -> str:
    if size_bytes >= _BYTES_PER_GIB:
        return f"{size_bytes / _BYTES_PER_GIB:.2f} GB"
    return f"{size_bytes / _BYTES_PER_MIB:.1f} MB"


def format_catalog_listing(registry: ModelRegistry) -> str:
    """Format starter packs and model inventory summary for `rigslate download --list`."""
    packs = registry.list_starter_packs()
    entries = registry.list_entries()

    counts_by_kind: dict[str, int] = {}
    for entry in entries:
        counts_by_kind[entry.kind] = counts_by_kind.get(entry.kind, 0) + 1

    lines: list[str] = [
        "RigSlate Ungated Model Catalog",
        "",
        "Starter Packs:",
    ]
    for pack in packs:
        lines.append(
            f"  - {pack.tier_id:<14} | {pack.name} | "
            f"{len(pack.model_ids)} files | {pack.total_size_gb:.2f} GB | "
            f"recommended free disk: {pack.recommended_free_disk_gb} GB"
        )

    lines.extend(
        [
            "",
            f"Total Registered Models: {len(entries)}",
            "Models by Kind:",
        ]
    )
    for kind in sorted(counts_by_kind):
        lines.append(f"  - {kind}: {counts_by_kind[kind]}")

    return "\n".join(lines)


def format_download_plan(plan: DownloadPlan, *, dry_run: bool) -> str:
    """Format a validated download plan for terminal output."""
    header = "RigSlate Model Download Plan (Dry Run)" if dry_run else "RigSlate Model Download Plan"
    lines: list[str] = [header]
    if plan.tier_id is not None:
        pack_label = f" ({plan.pack_name})" if plan.pack_name else ""
        lines.append(f"Target Tier: {plan.tier_id}{pack_label}")
    lines.append(f"Models Directory: {plan.models_dir}")
    lines.append(f"Planned Files: {len(plan.items)}")
    lines.append("")

    for index, item in enumerate(plan.items, start=1):
        state_label = "present on disk" if item.already_present else "to download"
        lines.append(
            f"  {index}. {item.model_id} [{item.kind}] ({_format_bytes(item.size_bytes)}, "
            f"{item.license}, {state_label})"
        )
        lines.append(f"     File: {item.target_subdir}/{item.filename}")
        lines.append(f"     URL:  {item.download_url}")
        lines.append(
            f"     Auth: requires_auth={str(item.requires_auth).lower()} "
            f"(mirrors: {len(item.mirror_urls)})"
        )

    lines.extend(
        [
            "",
            "Policy Verification: OK (all URLs ungated HTTPS, all weights .safetensors/.gguf)",
            f"Total Pack Size:    {_format_bytes(plan.total_size_bytes)}",
            f"Remaining Download: {_format_bytes(plan.remaining_download_bytes)}",
            f"Free Disk Space:    {_format_bytes(plan.disk_free_bytes)}",
        ]
    )
    if plan.recommended_free_disk_gb is not None:
        lines.append(f"Recommended Free:   {plan.recommended_free_disk_gb} GB")

    if not plan.has_sufficient_disk:
        lines.append(
            "Disk Headroom:      INSUFFICIENT (free space is below remaining download size)"
        )
    elif not plan.meets_recommended_headroom:
        lines.append("Disk Headroom:      WARNING (free space is below recommended headroom)")
    else:
        lines.append("Disk Headroom:      OK")

    if dry_run:
        lines.append("")
        lines.append("Dry run complete. No network requests were made and no files were written.")

    return "\n".join(lines)


class _CliProgressHub(EventHub):
    """EventHub adapter that prints live model download progress lines to stdout."""

    def __init__(self) -> None:
        super().__init__()
        self._last_percent: dict[str, int] = {}

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        if event_type != "download.progress":
            return
        model_id = str(payload.get("model_id", "unknown"))
        status = str(payload.get("status", "downloading"))
        bytes_done = int(payload.get("bytes_done", 0))
        bytes_total = int(payload.get("bytes_total", 0))
        speed_bps = int(payload.get("speed_bps", 0))

        if status == "downloading":
            pct = int((bytes_done * 100) / bytes_total) if bytes_total > 0 else 0
            last_pct = self._last_percent.get(model_id, -1)
            if pct >= last_pct + 5 or pct == 100:
                self._last_percent[model_id] = pct
                speed_mbps = speed_bps / _BYTES_PER_MIB
                print(
                    f"  [{model_id}] {pct:3d}% "
                    f"({_format_bytes(bytes_done)} / {_format_bytes(bytes_total)}) "
                    f"@ {speed_mbps:.1f} MB/s",
                    flush=True,
                )
        elif status == "verifying":
            print(f"  [{model_id}] Verifying SHA-256 checksum...", flush=True)
        elif status == "completed":
            print(
                f"  [{model_id}] Verified and installed ({_format_bytes(bytes_done)}).",
                flush=True,
            )
        elif status == "failed":
            print(f"  [{model_id}] Download failed.", flush=True)


async def _execute_download_plan(
    config: AppConfig,
    registry: ModelRegistry,
    plan: DownloadPlan,
) -> list[str]:
    if not plan.has_sufficient_disk:
        raise DiskLowError(
            f"Insufficient free disk space at '{plan.models_dir}': "
            f"{_format_bytes(plan.disk_free_bytes)} available, "
            f"{_format_bytes(plan.remaining_download_bytes)} required.",
        )

    effective_config = config.model_copy(update={"models_dir": plan.models_dir})
    await asyncio.to_thread(effective_config.ensure_directories)

    db = Database(effective_config.resolved_db_path)
    await db.initialize()
    repo = Repository(db)
    hub = _CliProgressHub()
    manager = ModelManager(
        registry=registry,
        repo=repo,
        hub=hub,
        models_dir=plan.models_dir,
    )

    completed_ids: list[str] = []
    try:
        for item in plan.items:
            print(f"Downloading {item.model_id} ({_format_bytes(item.size_bytes)})...", flush=True)
            status = await manager.download_model(item.model_id)
            completed_ids.append(status.model_id)
    finally:
        await manager.shutdown()

    return completed_ids


def build_default_persisted_settings(config: AppConfig) -> PersistedSettings:
    """Construct clean default persisted settings for a RigSlate home directory."""
    return PersistedSettings(
        projects_root=str(config.home_dir / "projects"),
        models_dir=str(config.home_dir / "models"),
        engine_url="http://127.0.0.1:8188",
        managed_engine=True,
        hardware_tier_override=None,
        setup_completed=False,
        allow_lan_engine=False,
    )


def reset_config(
    *,
    config: AppConfig | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Preview or apply a clean reset of ~/.rigslate/config.json without touching data dirs."""
    resolved_config = config if config is not None else AppConfig()
    config_path = resolved_config.config_file_path
    defaults = build_default_persisted_settings(resolved_config)
    defaults_dict = defaults.model_dump()

    previous_state: Literal["missing", "valid", "corrupt"] = "missing"
    changed_fields: list[str] = []

    if config_path.is_file():
        try:
            raw_existing = json.loads(config_path.read_text(encoding="utf-8"))
            existing = PersistedSettings.model_validate(raw_existing).model_dump()
            previous_state = "valid"
            changed_fields = sorted(
                key for key, value in defaults_dict.items() if existing.get(key) != value
            )
        except (OSError, json.JSONDecodeError, ValidationError):
            previous_state = "corrupt"
            changed_fields = sorted(defaults_dict.keys())
    else:
        changed_fields = sorted(defaults_dict.keys())

    if force:
        resolved_config.save_persisted_settings(defaults)

    return {
        "applied": force,
        "config_file": redact_path(config_path),
        "previous_state": previous_state,
        "changed_fields": changed_fields,
        "preserved_dirs": [
            redact_path(resolved_config.home_dir / "projects"),
            redact_path(resolved_config.home_dir / "models"),
        ],
    }


def _cmd_doctor(args: argparse.Namespace) -> int:
    config_kwargs: dict[str, Any] = {}
    if args.engine_url is not None:
        config_kwargs["engine_url"] = args.engine_url
    config = AppConfig(**config_kwargs) if config_kwargs else AppConfig()

    report = build_doctor_report(
        config=config,
        mock_mode=bool(args.mock),
        check_engine=not bool(args.no_engine_probe),
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_doctor_markdown(report))
    return 0


def _cmd_start(args: argparse.Namespace) -> int:
    try:
        validated_host = validate_bind_host(str(args.host), allow_lan=bool(args.allow_lan))
    except PathSecurityError as exc:
        print(f"Error: {exc.message}", file=sys.stderr)
        return 2

    port = int(args.port)
    if port < 1 or port > 65535:
        print(f"Error: Port must be between 1 and 65535 (got {port}).", file=sys.stderr)
        return 2

    base_config = AppConfig()
    engine_mode: EngineMode = args.engine if args.engine is not None else base_config.engine

    engine_url = base_config.engine_url
    if args.engine_url is not None:
        try:
            engine_url = validate_engine_url(
                str(args.engine_url),
                allow_lan=bool(args.allow_lan),
            )
        except PathSecurityError as exc:
            print(f"Error: {exc.message}", file=sys.stderr)
            return 2

    managed_engine = True if args.managed_engine else base_config.managed_engine
    app_config = base_config.model_copy(
        update={
            "host": validated_host,
            "port": port,
            "engine": engine_mode,
            "engine_url": engine_url,
            "managed_engine": managed_engine,
            "allow_lan_host": bool(args.allow_lan),
            "allow_lan_engine": bool(args.allow_lan) or base_config.allow_lan_engine,
        }
    )

    probe_host, browser_host = _resolve_browser_host(validated_host)
    browser_url = f"http://{browser_host}:{port}"

    print(
        f"Starting RigSlate {__version__} on http://{validated_host}:{port} (engine={engine_mode})",
        flush=True,
    )
    if args.allow_lan and not is_loopback_host(validated_host):
        print(
            "Warning: LAN host binding is enabled (--allow-lan). "
            "Ensure your firewall restricts untrusted access.",
            flush=True,
        )

    application = create_app(app_config)
    stop_event = threading.Event()
    if not args.no_browser:
        opener = threading.Thread(
            target=_open_browser_when_ready,
            args=(probe_host, port, browser_url, stop_event),
            name="rigslate-browser-open",
            daemon=True,
        )
        opener.start()

    try:
        uvicorn.run(application, host=app_config.host, port=app_config.port)
    finally:
        stop_event.set()

    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    config = AppConfig()
    try:
        registry = ModelRegistry(config.registry_dir / "models.json")
    except RigSlateError as exc:
        print(f"Error: {exc.message}", file=sys.stderr)
        return 1

    if args.list:
        print(format_catalog_listing(registry))
        return 0

    model_ids: list[str] = list(args.model or [])
    if args.tier is None and not model_ids:
        print(
            "Error: Specify --list, --tier <tier_id>, or --model <model_id>.",
            file=sys.stderr,
        )
        return 2

    persisted = _read_persisted_settings_readonly(config)
    if args.models_dir is not None:
        models_dir = Path(args.models_dir)
    elif persisted is not None:
        models_dir = Path(persisted.models_dir)
    else:
        models_dir = config.resolved_models_dir

    try:
        plan = build_download_plan(
            registry=registry,
            models_dir=models_dir,
            tier=args.tier,
            model_ids=model_ids,
        )
    except (ResourceNotFoundError, ModelIntegrityError, PathSecurityError, ValueError) as exc:
        message = exc.message if isinstance(exc, RigSlateError) else str(exc)
        print(f"Error: {message}", file=sys.stderr)
        return 1

    print(format_download_plan(plan, dry_run=bool(args.dry_run)))
    if args.dry_run:
        return 0

    try:
        completed = _run_async(_execute_download_plan(config, registry, plan))
    except KeyboardInterrupt:
        print(
            "\nDownload interrupted. Partial .part files were preserved for resume.",
            file=sys.stderr,
        )
        return 130
    except RigSlateError as exc:
        print(f"Error: {exc.message}", file=sys.stderr)
        if exc.diagnostic_detail:
            print(f"Details: {exc.diagnostic_detail}", file=sys.stderr)
        return 1

    print(f"\nCompleted {len(completed)} model download(s) with SHA-256 verification.")
    return 0


def _cmd_reset(args: argparse.Namespace) -> int:
    result = reset_config(force=bool(args.force))
    config_file = str(result["config_file"])
    previous_state = str(result["previous_state"])
    changed_fields = list(result["changed_fields"])
    preserved_dirs = list(result["preserved_dirs"])

    if not result["applied"]:
        print("RigSlate Configuration Reset (Dry-Run Preview)")
        print(f"Config File:    {config_file} (current state: {previous_state})")
        if changed_fields:
            print(f"Fields to Reset: {', '.join(changed_fields)}")
        else:
            print("Fields to Reset: none (already matches clean defaults)")
        print(f"Preserved Data: {', '.join(preserved_dirs)} (never deleted)")
        print("No changes were written. Re-run with 'rigslate reset --force' to apply.")
        return 0

    print("RigSlate Configuration Reset Complete")
    print(f"Config File:    {config_file} (previous state: {previous_state})")
    if changed_fields:
        print(f"Reset Fields:   {', '.join(changed_fields)}")
    else:
        print("Reset Fields:   clean defaults written")
    print(f"Preserved Data: {', '.join(preserved_dirs)} (untouched)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the root argparse CLI parser with start, doctor, download, and reset subcommands."""
    parser = argparse.ArgumentParser(
        prog="rigslate",
        description=(
            "RigSlate local-first camera-controlled video synthesis CLI "
            "(start, doctor, download, reset)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"rigslate {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    start_parser = subparsers.add_parser(
        "start",
        help="Start the local RigSlate FastAPI control plane server.",
    )
    start_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1; non-loopback requires --allow-lan).",
    )
    start_parser.add_argument(
        "--port",
        type=int,
        default=8420,
        help="TCP port to listen on (default: 8420).",
    )
    start_parser.add_argument(
        "--engine",
        choices=SUPPORTED_ENGINES,
        default=None,
        help="Inference engine mode: mock or comfyui (default: mock).",
    )
    start_parser.add_argument(
        "--engine-url",
        default=None,
        help="ComfyUI loopback endpoint URL (default: http://127.0.0.1:8188).",
    )
    start_parser.add_argument(
        "--managed-engine",
        action="store_true",
        help="Launch and supervise a managed local ComfyUI child process.",
    )
    start_parser.add_argument(
        "--allow-lan",
        action="store_true",
        help="Explicitly allow binding to a non-loopback LAN interface.",
    )
    start_parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the RigSlate studio URL in the default browser on startup.",
    )
    start_parser.set_defaults(handler=_cmd_start)

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Inspect hardware, FFmpeg, registry, and engine status for troubleshooting.",
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        help="Output the diagnostics report as indented JSON.",
    )
    doctor_parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock GPU hardware data and skip live engine probing.",
    )
    doctor_parser.add_argument(
        "--no-engine-probe",
        action="store_true",
        help="Skip probing GET <engine_url>/object_info.",
    )
    doctor_parser.add_argument(
        "--engine-url",
        default=None,
        help="Override the loopback ComfyUI engine URL to probe.",
    )
    doctor_parser.set_defaults(handler=_cmd_doctor)

    download_parser = subparsers.add_parser(
        "download",
        help="List, dry-run validate, or download ungated open-weight models and starter packs.",
    )
    download_parser.add_argument(
        "--tier",
        choices=SUPPORTED_TIERS,
        default=None,
        help="Download or inspect the starter pack for a hardware VRAM tier.",
    )
    download_parser.add_argument(
        "--model",
        action="append",
        metavar="MODEL_ID",
        help="Download or inspect a specific model_id from registry/models.json (repeatable).",
    )
    download_parser.add_argument(
        "--list",
        action="store_true",
        help="List all 4 starter packs and registered model counts.",
    )
    download_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate URLs, weight formats, and disk space without touching the network.",
    )
    download_parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Override the local model weights directory.",
    )
    download_parser.set_defaults(handler=_cmd_download)

    reset_parser = subparsers.add_parser(
        "reset",
        help="Reset ~/.rigslate/config.json to clean defaults without deleting projects or models.",
    )
    reset_parser.add_argument(
        "--force",
        action="store_true",
        help="Apply the configuration reset (without --force, prints a dry-run preview).",
    )
    reset_parser.set_defaults(handler=_cmd_reset)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the `rigslate` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if not callable(handler):
        parser.print_help()
        return 2
    result = handler(args)
    return int(result)


__all__ = [
    "SUPPORTED_ENGINES",
    "SUPPORTED_TIERS",
    "DownloadPlan",
    "PlannedModelDownload",
    "build_default_persisted_settings",
    "build_doctor_report",
    "build_download_plan",
    "build_parser",
    "format_catalog_listing",
    "format_doctor_markdown",
    "format_download_plan",
    "is_loopback_host",
    "main",
    "probe_ffmpeg_version",
    "redact_home_in_text",
    "redact_path",
    "reset_config",
    "validate_bind_host",
]


if __name__ == "__main__":
    raise SystemExit(main())
