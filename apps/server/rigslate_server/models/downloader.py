"""Resumable HTTP Range model downloader with SHA-256 verification and disk tracking."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import ipaddress
import logging
import os
import re
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO, Literal
from urllib.parse import urljoin, urlsplit

import httpx

from rigslate_server.config import HardwareTierId
from rigslate_server.db.repositories import Repository
from rigslate_server.errors import (
    ConflictError,
    ModelIntegrityError,
    ModelMissingError,
    PathSecurityError,
    RigSlateError,
)
from rigslate_server.models.registry import (
    DiskUsageBreakdownOut,
    ModelInstallStatus,
    ModelKind,
    ModelRegistry,
    ModelStatusOut,
    RegistryModelEntry,
    StarterPackSummary,
    validate_model_url,
)
from rigslate_server.security import assert_within_root
from rigslate_server.ws_hub import EventHub

logger = logging.getLogger(__name__)

_DOWNLOAD_EVENT_TYPE = "download.progress"
_HASH_CHUNK_BYTES = 1024 * 1024
_PROGRESS_EMIT_INTERVAL_SEC = 0.25
_MAX_REDIRECT_HOPS = 5
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_BLOCKED_REDIRECT_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home.arpa")


def _validate_redirect_target(raw_location: str, current_url: str) -> str:
    """Validate that an HTTP redirect target stays HTTPS and avoids local/private hosts."""
    resolved = urljoin(current_url, raw_location.strip())
    parsed = urlsplit(resolved)
    if parsed.scheme.lower() != "https":
        raise PathSecurityError(
            "Model download redirects must remain on HTTPS.",
            diagnostic_detail=f"Blocked redirect scheme '{parsed.scheme}' from '{current_url}'.",
        )
    if parsed.username is not None or parsed.password is not None:
        raise PathSecurityError(
            "Model download redirects must not embed credentials.",
            diagnostic_detail=f"Blocked userinfo in redirect target '{resolved}'.",
        )
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname or hostname == "localhost" or hostname.endswith(_BLOCKED_REDIRECT_SUFFIXES):
        raise PathSecurityError(
            "Model download redirects to local or internal hosts are not allowed.",
            diagnostic_detail=f"Blocked redirect host '{hostname}'.",
        )
    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        raise PathSecurityError(
            "Model download redirects to raw IP addresses are not allowed.",
            diagnostic_detail=f"Blocked redirect IP literal '{hostname}'.",
        )
    return resolved


_CONTENT_RANGE_FULL_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_CONTENT_RANGE_UNSAT_RE = re.compile(r"^bytes\s+\*/(\d+)$", re.IGNORECASE)


def _get_file_size_sync(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _is_file_sync(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _unlink_if_exists_sync(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Failed to remove file", extra={"path": str(path)})


def _open_binary_sync(path: Path, mode: Literal["wb", "ab"]) -> BinaryIO:
    return path.open(mode)


def _write_bytes_sync(handle: BinaryIO, data: bytes) -> None:
    handle.write(data)


def _hash_file_sync(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


async def _compute_file_sha256(path: Path) -> str:
    return await asyncio.to_thread(_hash_file_sync, path)


def _parse_content_length(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        parsed = int(raw.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _parse_content_range(header: str | None) -> tuple[int | None, int | None, int | None]:
    if not header:
        return (None, None, None)
    cleaned = header.strip()
    full_match = _CONTENT_RANGE_FULL_RE.fullmatch(cleaned)
    if full_match is not None:
        start = int(full_match.group(1))
        end = int(full_match.group(2))
        total_raw = full_match.group(3)
        total = None if total_raw == "*" else int(total_raw)
        return (start, end, total)

    unsat_match = _CONTENT_RANGE_UNSAT_RE.fullmatch(cleaned)
    if unsat_match is not None:
        return (None, None, int(unsat_match.group(1)))

    return (None, None, None)


def _scan_models_disk_state_sync(
    entries: list[RegistryModelEntry],
    models_dir: Path,
    installed_by_id: Mapping[str, dict[str, Any]],
) -> dict[str, tuple[bool, int, int, str | None]]:
    resolved_root = models_dir.resolve(strict=False)
    results: dict[str, tuple[bool, int, int, str | None]] = {}

    for entry in entries:
        db_row = installed_by_id.get(entry.model_id)
        if db_row is not None and isinstance(db_row.get("local_rel_path"), str):
            try:
                dest_path = assert_within_root(
                    resolved_root / db_row["local_rel_path"],
                    resolved_root,
                )
            except PathSecurityError:
                dest_path = ModelRegistry.resolve_local_path(entry, resolved_root)
        else:
            dest_path = ModelRegistry.resolve_local_path(entry, resolved_root)

        dest_exists = _is_file_sync(dest_path)
        dest_size = _get_file_size_sync(dest_path) if dest_exists else 0
        rel_path = (
            dest_path.relative_to(resolved_root).as_posix()
            if dest_exists and dest_path.is_relative_to(resolved_root)
            else None
        )

        part_path = assert_within_root(
            resolved_root / ".downloads" / f"{entry.model_id}.part",
            resolved_root,
        )
        part_size = _get_file_size_sync(part_path)
        results[entry.model_id] = (dest_exists, dest_size, part_size, rel_path)

    return results


def _compute_disk_usage_sync(
    models_dir: Path,
    installed_rows: list[dict[str, Any]],
) -> DiskUsageBreakdownOut:
    resolved_root = models_dir.resolve(strict=False)

    probe_path = resolved_root
    while not probe_path.exists() and probe_path.parent != probe_path:
        probe_path = probe_path.parent
    usage = shutil.disk_usage(probe_path)

    by_kind: dict[str, int] = {}
    total_installed_bytes = 0
    installed_model_count = 0

    for row in installed_rows:
        raw_rel = row.get("local_rel_path")
        if not isinstance(raw_rel, str) or not raw_rel.strip():
            continue
        try:
            weight_path = assert_within_root(resolved_root / raw_rel, resolved_root)
        except PathSecurityError:
            continue
        if not _is_file_sync(weight_path):
            continue
        file_size = _get_file_size_sync(weight_path)
        kind = str(row.get("kind") or "unknown")
        by_kind[kind] = by_kind.get(kind, 0) + file_size
        total_installed_bytes += file_size
        installed_model_count += 1

    partial_downloads_bytes = 0
    downloads_dir = assert_within_root(resolved_root / ".downloads", resolved_root)
    if downloads_dir.is_dir():
        for candidate in downloads_dir.iterdir():
            if candidate.is_file() and candidate.suffix == ".part":
                partial_downloads_bytes += _get_file_size_sync(candidate)

    return DiskUsageBreakdownOut(
        models_dir=str(resolved_root),
        by_kind=by_kind,
        total_installed_bytes=total_installed_bytes,
        partial_downloads_bytes=partial_downloads_bytes,
        disk_free_bytes=usage.free,
        disk_total_bytes=usage.total,
        installed_model_count=installed_model_count,
    )


class ModelManager:
    """Manages model installation state, resumable downloads, verification, and deletion."""

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        repo: Repository,
        hub: EventHub,
        models_dir: Path,
    ) -> None:
        self.registry = registry
        self.repo = repo
        self.hub = hub
        self.models_dir = models_dir
        self._active_downloads: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, asyncio.Task[ModelStatusOut]] = {}
        self._inflight_ids: set[str] = set()
        self._last_errors: dict[str, tuple[str, str]] = {}

    @property
    def active_downloads(self) -> dict[str, dict[str, Any]]:
        """Return a shallow copy of active download telemetry indexed by model_id."""
        return {model_id: dict(info) for model_id, info in self._active_downloads.items()}

    def is_downloading(self, model_id: str) -> bool:
        return model_id in self._inflight_ids

    async def shutdown(self) -> None:
        """Cancel active background download tasks cleanly while preserving .part files."""
        tasks = list(self._tasks.values())
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _resolve_part_path(self, entry: RegistryModelEntry) -> Path:
        return assert_within_root(
            self.models_dir / ".downloads" / f"{entry.model_id}.part",
            self.models_dir,
        )

    def _resolve_dest_path(
        self,
        entry: RegistryModelEntry,
        db_row: Mapping[str, Any] | None = None,
    ) -> Path:
        if db_row is not None and isinstance(db_row.get("local_rel_path"), str):
            try:
                return assert_within_root(
                    self.models_dir / db_row["local_rel_path"],
                    self.models_dir,
                )
            except PathSecurityError:
                pass
        return self.registry.resolve_local_path(entry, self.models_dir)

    def _build_status_from_snapshot(
        self,
        entry: RegistryModelEntry,
        *,
        db_row: Mapping[str, Any] | None,
        dest_exists: bool,
        dest_size: int,
        part_size: int,
        rel_path: str | None,
    ) -> ModelStatusOut:
        active = self._active_downloads.get(entry.model_id)
        last_error = self._last_errors.get(entry.model_id)
        installed = db_row is not None and dest_exists and dest_size > 0

        status: ModelInstallStatus
        bytes_done: int
        bytes_total: int
        speed_bps = 0
        error_code: str | None = None
        error_message: str | None = None

        if active is not None:
            raw_status = str(active.get("status") or "downloading")
            if raw_status == "queued":
                status = "queued"
            elif raw_status == "verifying":
                status = "verifying"
            else:
                status = "downloading"
            bytes_done = int(active.get("bytes_done", 0))
            bytes_total = int(active.get("bytes_total", entry.size_bytes))
            speed_bps = int(active.get("speed_bps", 0))
        elif installed:
            if last_error is not None and last_error[0] == "CHECKSUM_MISMATCH":
                status = "corrupted"
                error_code, error_message = last_error
            else:
                status = "installed"
            bytes_done = dest_size
            bytes_total = entry.size_bytes
        elif last_error is not None:
            status = "failed"
            error_code, error_message = last_error
            bytes_done = part_size
            bytes_total = entry.size_bytes
        else:
            status = "not_installed"
            bytes_done = part_size
            bytes_total = entry.size_bytes

        verified_at = str(db_row["verified_at"]) if installed and db_row is not None else None
        resolved_rel_path = (
            str(db_row["local_rel_path"])
            if installed and db_row is not None
            else (rel_path if installed else None)
        )

        return ModelStatusOut(
            model_id=entry.model_id,
            name=entry.name,
            kind=entry.kind,
            repo_id=entry.repo_id,
            filename=entry.filename,
            target_subdir=entry.target_subdir,
            download_url=entry.download_url,
            mirror_urls=list(entry.mirror_urls),
            size_bytes=entry.size_bytes,
            sha256=entry.sha256,
            license=entry.license,
            requires_auth=entry.requires_auth,
            min_vram_gb=entry.min_vram_gb,
            tiers=list(entry.tiers),
            installed=installed,
            status=status,
            local_rel_path=resolved_rel_path,
            installed_size_bytes=dest_size if installed else 0,
            verified_at=verified_at,
            bytes_done=bytes_done,
            bytes_total=bytes_total,
            speed_bps=speed_bps,
            error_code=error_code,
            error_message=error_message,
        )

    async def _build_single_status(self, entry: RegistryModelEntry) -> ModelStatusOut:
        db_row = await self.repo.get_installed_model(entry.model_id)
        installed_map = {entry.model_id: db_row} if db_row is not None else {}
        disk_state = await asyncio.to_thread(
            _scan_models_disk_state_sync,
            [entry],
            self.models_dir,
            installed_map,
        )
        dest_exists, dest_size, part_size, rel_path = disk_state[entry.model_id]
        return self._build_status_from_snapshot(
            entry,
            db_row=db_row,
            dest_exists=dest_exists,
            dest_size=dest_size,
            part_size=part_size,
            rel_path=rel_path,
        )

    async def list_models(
        self,
        *,
        kind: ModelKind | None = None,
        tier: HardwareTierId | None = None,
    ) -> list[ModelStatusOut]:
        """Combine registry entries with SQLite rows, real disk state, and active downloads."""
        entries = self.registry.list_entries(kind=kind, tier=tier)
        installed_rows = await self.repo.list_installed_models()
        installed_by_id = {str(row["model_id"]): row for row in installed_rows}

        disk_state = await asyncio.to_thread(
            _scan_models_disk_state_sync,
            entries,
            self.models_dir,
            installed_by_id,
        )

        results: list[ModelStatusOut] = []
        for entry in entries:
            dest_exists, dest_size, part_size, rel_path = disk_state[entry.model_id]
            results.append(
                self._build_status_from_snapshot(
                    entry,
                    db_row=installed_by_id.get(entry.model_id),
                    dest_exists=dest_exists,
                    dest_size=dest_size,
                    part_size=part_size,
                    rel_path=rel_path,
                )
            )
        return results

    async def list_starter_packs(self) -> list[StarterPackSummary]:
        """Return starter pack budgets enriched with live local installation progress."""
        models = await self.list_models()
        models_by_id = {model.model_id: model for model in models}

        enriched: list[StarterPackSummary] = []
        for pack in self.registry.list_starter_packs():
            installed_count = 0
            installed_size_bytes = 0
            remaining_bytes = 0
            for model_id in pack.model_ids:
                model_status = models_by_id.get(model_id)
                if model_status is not None and model_status.installed:
                    installed_count += 1
                    installed_size_bytes += model_status.installed_size_bytes
                elif model_status is not None:
                    remaining_bytes += model_status.size_bytes
            enriched.append(
                pack.model_copy(
                    update={
                        "installed_count": installed_count,
                        "installed_size_bytes": installed_size_bytes,
                        "remaining_download_bytes": remaining_bytes,
                        "ready": installed_count == len(pack.model_ids) and len(pack.model_ids) > 0,
                    }
                )
            )
        return enriched

    async def _emit_progress(
        self,
        *,
        model_id: str,
        bytes_done: int,
        bytes_total: int,
        speed_bps: int,
        status: str,
    ) -> None:
        payload: dict[str, Any] = {
            "model_id": model_id,
            "bytes_done": bytes_done,
            "bytes_total": bytes_total,
            "speed_bps": speed_bps,
            "status": status,
        }
        if status in {"queued", "downloading", "verifying"}:
            self._active_downloads[model_id] = dict(payload)
        await self.hub.broadcast(_DOWNLOAD_EVENT_TYPE, payload)

    async def _stream_single_url(
        self,
        *,
        entry: RegistryModelEntry,
        url: str,
        part_path: Path,
        http_client: httpx.AsyncClient,
    ) -> tuple[bool, int, int, int, str | None]:
        """Attempt to transfer or resume from one URL.

        Returns (completed, bytes_done, bytes_total, speed_bps, failure_reason).
        """
        existing_offset = await asyncio.to_thread(_get_file_size_sync, part_path)
        headers: dict[str, str] = {}
        if existing_offset > 0:
            headers["Range"] = f"bytes={existing_offset}-"

        try:
            current_url = url
            for hop in range(_MAX_REDIRECT_HOPS + 1):
                async with http_client.stream(
                    "GET",
                    current_url,
                    headers=headers,
                    follow_redirects=False,
                ) as response:
                    status_code = response.status_code

                    if status_code in _REDIRECT_STATUS_CODES:
                        location = response.headers.get("location")
                        if not location:
                            return (
                                False,
                                existing_offset,
                                entry.size_bytes,
                                0,
                                f"HTTP {status_code} redirect missing Location header from "
                                f"{current_url}",
                            )
                        if hop >= _MAX_REDIRECT_HOPS:
                            return (
                                False,
                                existing_offset,
                                entry.size_bytes,
                                0,
                                f"Exceeded {_MAX_REDIRECT_HOPS} redirects from {url}",
                            )
                        try:
                            current_url = _validate_redirect_target(location, current_url)
                        except PathSecurityError as exc:
                            return (
                                False,
                                existing_offset,
                                entry.size_bytes,
                                0,
                                f"Unsafe redirect blocked: {exc.message}",
                            )
                        continue

                    if status_code == 416:
                        _, _, cr_total = _parse_content_range(response.headers.get("content-range"))
                        if existing_offset > 0:
                            total_bytes = cr_total if cr_total is not None else existing_offset
                            return (True, existing_offset, total_bytes, 0, None)
                        return (
                            False,
                            existing_offset,
                            entry.size_bytes,
                            0,
                            f"HTTP 416 from {current_url} with empty local .part file",
                        )

                    if status_code not in {200, 206}:
                        return (
                            False,
                            existing_offset,
                            entry.size_bytes,
                            0,
                            f"HTTP {status_code} from {current_url}",
                        )

                    content_length = _parse_content_length(response.headers.get("content-length"))
                    open_mode: Literal["wb", "ab"]
                    if status_code == 206:
                        cr_start, _, cr_total = _parse_content_range(
                            response.headers.get("content-range")
                        )
                        if cr_start == 0:
                            open_mode = "wb"
                            bytes_done = 0
                        elif cr_start is None or cr_start == existing_offset:
                            open_mode = "ab"
                            bytes_done = existing_offset
                        else:
                            return (
                                False,
                                existing_offset,
                                entry.size_bytes,
                                0,
                                f"Unexpected Content-Range start {cr_start} (expected "
                                f"{existing_offset}) from {current_url}",
                            )

                        if cr_total is not None and cr_total > 0:
                            bytes_total = cr_total
                        elif content_length is not None and content_length > 0:
                            bytes_total = bytes_done + content_length
                        else:
                            bytes_total = entry.size_bytes
                    else:
                        open_mode = "wb"
                        bytes_done = 0
                        bytes_total = (
                            content_length
                            if content_length is not None and content_length > 0
                            else entry.size_bytes
                        )

                    session_start_bytes = bytes_done
                    start_monotonic = time.monotonic()
                    last_emit_at = 0.0
                    stream_received = 0
                    speed_bps = 0

                    await self._emit_progress(
                        model_id=entry.model_id,
                        bytes_done=bytes_done,
                        bytes_total=bytes_total,
                        speed_bps=0,
                        status="downloading",
                    )
                    last_emit_at = time.monotonic()

                    handle = await asyncio.to_thread(_open_binary_sync, part_path, open_mode)
                    try:
                        # Leave chunk_size unset so httpx yields received chunks without buffering,
                        # preserving every byte written to .part if the stream drops mid-transfer.
                        async for chunk in response.aiter_bytes():
                            if not chunk:
                                continue
                            await asyncio.to_thread(_write_bytes_sync, handle, chunk)
                            chunk_len = len(chunk)
                            bytes_done += chunk_len
                            stream_received += chunk_len

                            now = time.monotonic()
                            elapsed = max(now - start_monotonic, 0.001)
                            speed_bps = max(0, int((bytes_done - session_start_bytes) / elapsed))
                            self._active_downloads[entry.model_id] = {
                                "model_id": entry.model_id,
                                "bytes_done": bytes_done,
                                "bytes_total": max(bytes_total, bytes_done),
                                "speed_bps": speed_bps,
                                "status": "downloading",
                            }

                            if (now - last_emit_at) >= _PROGRESS_EMIT_INTERVAL_SEC:
                                await self._emit_progress(
                                    model_id=entry.model_id,
                                    bytes_done=bytes_done,
                                    bytes_total=max(bytes_total, bytes_done),
                                    speed_bps=speed_bps,
                                    status="downloading",
                                )
                                last_emit_at = now
                    finally:
                        await asyncio.to_thread(handle.close)

                    if content_length is not None and stream_received < content_length:
                        return (
                            False,
                            bytes_done,
                            max(bytes_total, bytes_done),
                            speed_bps,
                            f"Truncated transfer from {current_url}: received {stream_received} of "
                            f"{content_length} bytes",
                        )

                    await self._emit_progress(
                        model_id=entry.model_id,
                        bytes_done=bytes_done,
                        bytes_total=max(bytes_total, bytes_done),
                        speed_bps=speed_bps,
                        status="downloading",
                    )
                    return (True, bytes_done, max(bytes_total, bytes_done), speed_bps, None)
            return (
                False,
                existing_offset,
                entry.size_bytes,
                0,
                f"Exceeded {_MAX_REDIRECT_HOPS} redirects from {url}",
            )
        except httpx.HTTPError as exc:
            current_size = await asyncio.to_thread(_get_file_size_sync, part_path)
            logger.warning(
                "Model download stream error; preserving partial transfer for resume",
                extra={"model_id": entry.model_id, "url": url, "error": str(exc)},
            )
            return (False, current_size, entry.size_bytes, 0, f"{type(exc).__name__}: {exc}")

    async def _execute_download(
        self,
        entry: RegistryModelEntry,
        *,
        client: httpx.AsyncClient | None,
        allow_local_test_url: bool,
    ) -> ModelStatusOut:
        model_id = entry.model_id
        candidate_urls: list[str] = []
        for idx, raw_url in enumerate([entry.download_url, *entry.mirror_urls]):
            validated = validate_model_url(
                raw_url,
                allow_mirror_host=(idx > 0),
                allow_local_test_url=allow_local_test_url,
            )
            candidate_urls.append(validated)

        part_path = await asyncio.to_thread(self._resolve_part_path, entry)
        dest_path = await asyncio.to_thread(self._resolve_dest_path, entry)
        await asyncio.to_thread(part_path.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(dest_path.parent.mkdir, parents=True, exist_ok=True)

        # Skip network transfer if an intact, checksum-verified weight already exists on disk.
        if await asyncio.to_thread(_is_file_sync, dest_path):
            existing_digest = await _compute_file_sha256(dest_path)
            if existing_digest.lower() == entry.sha256.lower():
                final_size = await asyncio.to_thread(_get_file_size_sync, dest_path)
                resolved_root = await asyncio.to_thread(self.models_dir.resolve, False)
                rel_path = dest_path.relative_to(resolved_root).as_posix()
                await self.repo.upsert_installed_model(
                    {
                        "model_id": entry.model_id,
                        "kind": entry.kind,
                        "filename": entry.filename,
                        "local_rel_path": rel_path,
                        "sha256": existing_digest,
                        "size_bytes": final_size,
                        "license": entry.license,
                        "source_url": candidate_urls[0],
                    }
                )
                self._last_errors.pop(model_id, None)
                self._active_downloads.pop(model_id, None)
                await self._emit_progress(
                    model_id=model_id,
                    bytes_done=final_size,
                    bytes_total=final_size,
                    speed_bps=0,
                    status="completed",
                )
                return await self._build_single_status(entry)

        transfer_complete = False
        used_url = candidate_urls[0]
        bytes_done = await asyncio.to_thread(_get_file_size_sync, part_path)
        bytes_total = entry.size_bytes
        speed_bps = 0
        failure_reasons: list[str] = []

        async def _run_with_client(active_client: httpx.AsyncClient) -> None:
            nonlocal transfer_complete, used_url, bytes_done, bytes_total, speed_bps
            for url in candidate_urls:
                ok, done, total, speed, reason = await self._stream_single_url(
                    entry=entry,
                    url=url,
                    part_path=part_path,
                    http_client=active_client,
                )
                bytes_done = done
                bytes_total = total
                speed_bps = speed
                if ok:
                    transfer_complete = True
                    used_url = url
                    return
                if reason is not None:
                    failure_reasons.append(reason)

        if client is not None:
            await _run_with_client(client)
        else:
            timeout = httpx.Timeout(connect=30.0, read=60.0, write=30.0, pool=30.0)
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
            ) as managed_client:
                await _run_with_client(managed_client)

        if not transfer_complete:
            detail = "; ".join(failure_reasons) or "All download endpoints failed."
            message = f"Failed to download model '{model_id}' from primary and mirror URLs."
            self._last_errors[model_id] = ("DOWNLOAD_FAILED", message)
            self._active_downloads.pop(model_id, None)
            await self._emit_progress(
                model_id=model_id,
                bytes_done=bytes_done,
                bytes_total=max(bytes_total, bytes_done),
                speed_bps=0,
                status="failed",
            )
            raise RigSlateError(
                message,
                error_code="DOWNLOAD_FAILED",
                status_code=502,
                primary_action="Retry Download",
                diagnostic_detail=detail,
            )

        await self._emit_progress(
            model_id=model_id,
            bytes_done=bytes_done,
            bytes_total=max(bytes_total, bytes_done),
            speed_bps=speed_bps,
            status="verifying",
        )

        actual_sha256 = await _compute_file_sha256(part_path)
        if actual_sha256.lower() != entry.sha256.lower():
            await asyncio.to_thread(_unlink_if_exists_sync, part_path)
            message = (
                f"SHA-256 verification failed for model '{model_id}'. "
                "The corrupt partial file was deleted."
            )
            self._last_errors[model_id] = ("CHECKSUM_MISMATCH", message)
            self._active_downloads.pop(model_id, None)
            await self._emit_progress(
                model_id=model_id,
                bytes_done=0,
                bytes_total=entry.size_bytes,
                speed_bps=0,
                status="failed",
            )
            raise ModelIntegrityError(
                message,
                error_code="CHECKSUM_MISMATCH",
                primary_action="Retry Download",
                diagnostic_detail=f"expected={entry.sha256}, actual={actual_sha256}",
            )

        await asyncio.to_thread(assert_within_root, dest_path, self.models_dir)
        await asyncio.to_thread(os.replace, part_path, dest_path)

        final_size = await asyncio.to_thread(_get_file_size_sync, dest_path)
        resolved_root = await asyncio.to_thread(self.models_dir.resolve, False)
        rel_path = dest_path.relative_to(resolved_root).as_posix()

        await self.repo.upsert_installed_model(
            {
                "model_id": entry.model_id,
                "kind": entry.kind,
                "filename": entry.filename,
                "local_rel_path": rel_path,
                "sha256": actual_sha256,
                "size_bytes": final_size,
                "license": entry.license,
                "source_url": used_url,
            }
        )
        self._last_errors.pop(model_id, None)
        self._active_downloads.pop(model_id, None)
        await self._emit_progress(
            model_id=model_id,
            bytes_done=final_size,
            bytes_total=final_size,
            speed_bps=speed_bps,
            status="completed",
        )
        return await self._build_single_status(entry)

    async def download_model(
        self,
        model_id: str,
        *,
        client: httpx.AsyncClient | None = None,
        allow_local_test_url: bool = False,
    ) -> ModelStatusOut:
        """Download or resume a model weight, verify SHA-256, and register it in SQLite."""
        entry = self.registry.get_entry(model_id)

        if model_id in self._inflight_ids:
            return await self._build_single_status(entry)

        self._inflight_ids.add(model_id)
        self._last_errors.pop(model_id, None)
        self._active_downloads[model_id] = {
            "model_id": model_id,
            "bytes_done": 0,
            "bytes_total": entry.size_bytes,
            "speed_bps": 0,
            "status": "queued",
        }
        try:
            return await self._execute_download(
                entry,
                client=client,
                allow_local_test_url=allow_local_test_url,
            )
        finally:
            self._inflight_ids.discard(model_id)
            self._active_downloads.pop(model_id, None)

    async def _run_background_download(
        self,
        entry: RegistryModelEntry,
        *,
        client: httpx.AsyncClient | None = None,
        allow_local_test_url: bool = False,
    ) -> ModelStatusOut:
        model_id = entry.model_id
        try:
            return await self._execute_download(
                entry,
                client=client,
                allow_local_test_url=allow_local_test_url,
            )
        except asyncio.CancelledError:
            self._active_downloads.pop(model_id, None)
            raise
        except RigSlateError as exc:
            self._last_errors.setdefault(model_id, (exc.error_code, exc.message))
            logger.warning(
                "Background model download failed",
                extra={"model_id": model_id, "error_code": exc.error_code, "error": exc.message},
            )
            return await self._build_single_status(entry)
        except Exception as exc:
            message = f"Unexpected error downloading model '{model_id}'."
            self._last_errors[model_id] = ("DOWNLOAD_FAILED", message)
            logger.exception(
                "Unexpected error during background model download",
                extra={"model_id": model_id, "error": str(exc)},
            )
            with contextlib.suppress(Exception):
                await self._emit_progress(
                    model_id=model_id,
                    bytes_done=0,
                    bytes_total=entry.size_bytes,
                    speed_bps=0,
                    status="failed",
                )
            return await self._build_single_status(entry)
        finally:
            self._inflight_ids.discard(model_id)
            self._active_downloads.pop(model_id, None)

    def enqueue_download(
        self,
        model_id: str,
        *,
        client: httpx.AsyncClient | None = None,
        allow_local_test_url: bool = False,
    ) -> dict[str, Any]:
        """Validate model_id and start a background download task if one is not already active."""
        entry = self.registry.get_entry(model_id)

        if model_id in self._inflight_ids:
            current = self._active_downloads.get(model_id)
            if current is not None:
                return dict(current)
            return {
                "model_id": model_id,
                "status": "downloading",
                "bytes_done": 0,
                "bytes_total": entry.size_bytes,
                "speed_bps": 0,
            }

        self._inflight_ids.add(model_id)
        self._last_errors.pop(model_id, None)
        initial_state: dict[str, Any] = {
            "model_id": model_id,
            "status": "queued",
            "bytes_done": 0,
            "bytes_total": entry.size_bytes,
            "speed_bps": 0,
        }
        self._active_downloads[model_id] = dict(initial_state)

        task = asyncio.create_task(
            self._run_background_download(
                entry,
                client=client,
                allow_local_test_url=allow_local_test_url,
            ),
            name=f"rigslate-model-download-{model_id}",
        )
        self._tasks[model_id] = task

        def _cleanup_task(finished: asyncio.Task[ModelStatusOut]) -> None:
            if self._tasks.get(model_id) is finished:
                self._tasks.pop(model_id, None)
            if not finished.cancelled():
                with contextlib.suppress(Exception):
                    _ = finished.exception()

        task.add_done_callback(_cleanup_task)
        return initial_state

    async def verify_installed_model(self, model_id: str) -> dict[str, Any]:
        """Re-compute on-disk SHA-256 of an installed weight and raise on mismatch."""
        entry = self.registry.get_entry(model_id)
        db_row = await self.repo.get_installed_model(model_id)
        weight_path = await asyncio.to_thread(self._resolve_dest_path, entry, db_row)

        if not await asyncio.to_thread(_is_file_sync, weight_path):
            raise ModelMissingError(
                f"Model '{model_id}' is not installed on disk.",
                diagnostic_detail=f"Missing weight file at {weight_path}",
            )

        actual_sha256 = await _compute_file_sha256(weight_path)
        if actual_sha256.lower() != entry.sha256.lower():
            message = (
                f"Installed weight for model '{model_id}' failed SHA-256 verification. "
                "Delete or re-download this weight before rendering."
            )
            self._last_errors[model_id] = ("CHECKSUM_MISMATCH", message)
            raise ModelIntegrityError(
                message,
                error_code="CHECKSUM_MISMATCH",
                primary_action="Retry Download",
                diagnostic_detail=f"expected={entry.sha256}, actual={actual_sha256}",
            )

        self._last_errors.pop(model_id, None)
        file_size = await asyncio.to_thread(_get_file_size_sync, weight_path)
        resolved_root = await asyncio.to_thread(self.models_dir.resolve, False)
        rel_path = weight_path.relative_to(resolved_root).as_posix()
        source_url = (
            str(db_row["source_url"])
            if db_row is not None and isinstance(db_row.get("source_url"), str)
            else entry.download_url
        )

        updated_row = await self.repo.upsert_installed_model(
            {
                "model_id": entry.model_id,
                "kind": entry.kind,
                "filename": entry.filename,
                "local_rel_path": rel_path,
                "sha256": actual_sha256,
                "size_bytes": file_size,
                "license": entry.license,
                "source_url": source_url,
            }
        )

        return {
            "model_id": entry.model_id,
            "verified": True,
            "sha256": actual_sha256,
            "expected_sha256": entry.sha256,
            "size_bytes": file_size,
            "local_rel_path": rel_path,
            "verified_at": str(updated_row["verified_at"]),
        }

    async def delete_model(
        self,
        model_id: str,
        *,
        active_model_ids: set[str] | None = None,
    ) -> None:
        """Delete an installed weight file and SQLite row unless active or downloading."""
        entry = self.registry.get_entry(model_id)

        if active_model_ids and model_id in active_model_ids:
            raise ConflictError(
                f"Model '{model_id}' is referenced by an active or queued render and cannot be "
                "deleted.",
                primary_action="Wait for Active Job",
            )

        if model_id in self._inflight_ids or model_id in self._active_downloads:
            raise ConflictError(
                f"Model '{model_id}' is currently downloading and cannot be deleted.",
                primary_action="Wait for Active Download",
            )

        db_row = await self.repo.get_installed_model(model_id)
        expected_path = await asyncio.to_thread(
            self.registry.resolve_local_path,
            entry,
            self.models_dir,
        )
        part_path = await asyncio.to_thread(self._resolve_part_path, entry)

        paths_to_remove: list[Path] = [expected_path, part_path]
        if db_row is not None and isinstance(db_row.get("local_rel_path"), str):
            db_path = await asyncio.to_thread(
                assert_within_root,
                self.models_dir / db_row["local_rel_path"],
                self.models_dir,
            )
            if db_path != expected_path:
                paths_to_remove.append(db_path)

        for target in paths_to_remove:
            await asyncio.to_thread(assert_within_root, target, self.models_dir)
            await asyncio.to_thread(_unlink_if_exists_sync, target)

        await self.repo.delete_installed_model(model_id)
        self._last_errors.pop(model_id, None)

    async def disk_usage(self) -> DiskUsageBreakdownOut:
        """Compute installed model disk usage by kind along with free disk capacity."""
        installed_rows = await self.repo.list_installed_models()
        return await asyncio.to_thread(_compute_disk_usage_sync, self.models_dir, installed_rows)
