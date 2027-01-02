"""Project workspace and multipart media asset routes."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import BinaryIO

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status

from rigslate_server.api.deps import (
    AppState,
    format_asset_out,
    format_project_out,
    get_state,
)
from rigslate_server.errors import RequestValidationError
from rigslate_server.media.ffmpeg import (
    compute_sha256,
    ensure_project_dirs,
    probe_media,
    write_sidecar_json,
)
from rigslate_server.schemas import AssetKind, AssetOut, ProjectCreate, ProjectOut
from rigslate_server.security import (
    assert_within_root,
    sanitize_filename,
    slugify_project_name,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])

_UPLOAD_CHUNK_BYTES = 1024 * 1024
_MAX_SLUG_LENGTH = 64
_MAX_FILENAME_LENGTH = 255
_UPLOAD_SUBDIRS: dict[str, str] = {
    "start_frame": "inputs/frames",
    "character_ref": "inputs/characters",
    "source_video": "inputs/videos",
    "music": "inputs/audio",
    "voiceover": "inputs/audio",
}
_AUDIO_UPLOAD_KINDS: frozenset[str] = frozenset({"music", "voiceover"})
_ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".wav",
        ".mp3",
        ".flac",
        ".m4a",
        ".ogg",
        ".aac",
    }
)
_BLOCKED_UPLOAD_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".html",
        ".htm",
        ".xhtml",
        ".svg",
        ".xml",
        ".js",
        ".mjs",
        ".cjs",
        ".css",
        ".php",
        ".py",
        ".sh",
        ".bat",
        ".cmd",
        ".ps1",
        ".exe",
        ".dll",
    }
)


def _select_unique_slug(
    base_slug: str,
    existing_slugs: set[str],
    projects_root: Path,
) -> str:
    candidate = base_slug
    suffix_num = 2
    while candidate in existing_slugs or (projects_root / candidate).exists():
        suffix = f"-{suffix_num}"
        trimmed = base_slug[: _MAX_SLUG_LENGTH - len(suffix)].rstrip("-") or "project"
        candidate = f"{trimmed}{suffix}"
        suffix_num += 1
    return candidate


def _build_stored_filename(asset_id: str, safe_name: str) -> str:
    prefix = f"{asset_id}_"
    combined = f"{prefix}{safe_name}"
    if len(combined) <= _MAX_FILENAME_LENGTH:
        return combined
    parsed = Path(safe_name)
    suffix = parsed.suffix
    max_stem_len = max(1, _MAX_FILENAME_LENGTH - len(prefix) - len(suffix))
    trimmed_stem = parsed.stem[:max_stem_len].rstrip(".") or "file"
    return f"{prefix}{trimmed_stem}{suffix}"


def _remove_tree_quietly(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _remove_project_dir_if_contained(raw_project_dir: str, raw_projects_root: str) -> None:
    projects_root = Path(raw_projects_root).resolve()
    project_dir = Path(raw_project_dir).resolve()
    if project_dir != projects_root and project_dir.is_relative_to(projects_root):
        _remove_tree_quietly(project_dir)


def _prepare_projects_root(raw_projects_root: str) -> Path:
    projects_root = Path(raw_projects_root).resolve()
    projects_root.mkdir(parents=True, exist_ok=True)
    return projects_root


def _resolve_upload_paths(
    raw_project_root: str,
    subdir: str,
    stored_name: str,
    asset_id: str,
) -> tuple[Path, Path, Path]:
    project_root = Path(raw_project_root).resolve()
    target_dir = assert_within_root(project_root / subdir, project_root)
    target_path = assert_within_root(target_dir / stored_name, project_root)
    tmp_path = assert_within_root(target_dir / f".{asset_id}.upload.tmp", project_root)
    target_dir.mkdir(parents=True, exist_ok=True)
    return project_root, target_path, tmp_path


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Failed to remove temporary upload file", extra={"path": str(path)})


def _unlink_project_asset_quietly(raw_project_root: str, rel_path: str) -> None:
    project_root = Path(raw_project_root).resolve()
    asset_path = assert_within_root(project_root / rel_path, project_root)
    _unlink_quietly(asset_path)


def _write_chunk_sync(handle: BinaryIO, data: bytes) -> None:
    handle.write(data)


@router.get("", response_model=list[ProjectOut])
async def list_projects(state: AppState = Depends(get_state)) -> list[ProjectOut]:
    rows = await state.repo.list_projects()
    return [format_project_out(row) for row in rows]


@router.post("", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
async def create_project(
    payload: ProjectCreate,
    state: AppState = Depends(get_state),
) -> ProjectOut:
    cleaned_name = payload.name.strip()
    if not cleaned_name:
        raise RequestValidationError("Project name must not be blank.")

    projects_root = await asyncio.to_thread(_prepare_projects_root, state.settings.projects_root)

    existing_projects = await state.repo.list_projects()
    existing_slugs = {str(item["slug"]) for item in existing_projects}
    base_slug = slugify_project_name(cleaned_name)
    slug = await asyncio.to_thread(
        _select_unique_slug,
        base_slug,
        existing_slugs,
        projects_root,
    )

    project_dir = await asyncio.to_thread(assert_within_root, projects_root / slug, projects_root)
    project_id = f"proj_{uuid.uuid4().hex[:12]}"

    await ensure_project_dirs(project_dir)
    try:
        row = await state.repo.create_project(
            project_id=project_id,
            name=cleaned_name,
            slug=slug,
            root_dir=str(project_dir),
            default_aspect_ratio=payload.default_aspect_ratio,
            default_fps=payload.default_fps,
        )
    except Exception:
        await asyncio.to_thread(_remove_tree_quietly, project_dir)
        raise

    manifest = {
        "schema_version": "1.0",
        "id": row["id"],
        "name": row["name"],
        "slug": row["slug"],
        "default_aspect_ratio": row["default_aspect_ratio"],
        "default_fps": row["default_fps"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    await write_sidecar_json(project_dir / "project.json", manifest)
    return format_project_out(row)


@router.get("/{project_id}", response_model=ProjectOut)
async def get_project(
    project_id: str,
    state: AppState = Depends(get_state),
) -> ProjectOut:
    row = await state.repo.get_project(project_id)
    return format_project_out(row)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(
    project_id: str,
    state: AppState = Depends(get_state),
) -> Response:
    project = await state.repo.get_project(project_id)
    await state.repo.delete_project(project_id)

    await asyncio.to_thread(
        _remove_project_dir_if_contained,
        str(project["root_dir"]),
        state.settings.projects_root,
    )

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{project_id}/assets", response_model=list[AssetOut])
async def list_project_assets(
    project_id: str,
    kind: AssetKind | None = None,
    state: AppState = Depends(get_state),
) -> list[AssetOut]:
    await state.repo.get_project(project_id)
    rows = await state.repo.list_assets(project_id, kind=kind)
    return [format_asset_out(row) for row in rows]


@router.post(
    "/{project_id}/assets",
    response_model=AssetOut,
    status_code=status.HTTP_201_CREATED,
)
async def upload_project_asset(
    project_id: str,
    file: UploadFile = File(...),
    kind: AssetKind = Form("start_frame"),
    state: AppState = Depends(get_state),
) -> AssetOut:
    try:
        if kind not in _UPLOAD_SUBDIRS:
            raise RequestValidationError(f"Asset kind '{kind}' cannot be uploaded directly.")

        project = await state.repo.get_project(project_id)
        safe_name = sanitize_filename(file.filename or "")
        ext = Path(safe_name).suffix.lower()
        if ext in _BLOCKED_UPLOAD_EXTENSIONS:
            raise RequestValidationError(
                f"File extension '{ext}' is not permitted for media uploads."
            )
        if kind in _AUDIO_UPLOAD_KINDS and ext not in _ALLOWED_AUDIO_EXTENSIONS:
            allowed_list = ", ".join(sorted(_ALLOWED_AUDIO_EXTENSIONS))
            raise RequestValidationError(
                f"Audio uploads for kind '{kind}' must use one of: {allowed_list}."
            )

        asset_id = f"asset_{uuid.uuid4().hex[:12]}"
        stored_name = _build_stored_filename(asset_id, safe_name)

        project_root, target_path, tmp_path = await asyncio.to_thread(
            _resolve_upload_paths,
            str(project["root_dir"]),
            _UPLOAD_SUBDIRS[kind],
            stored_name,
            asset_id,
        )

        total_bytes = 0
        handle = await asyncio.to_thread(tmp_path.open, "wb")
        try:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                await asyncio.to_thread(_write_chunk_sync, handle, chunk)
                total_bytes += len(chunk)
        except BaseException:
            await asyncio.to_thread(handle.close)
            await asyncio.to_thread(_unlink_quietly, tmp_path)
            raise
        await asyncio.to_thread(handle.close)

        if total_bytes == 0:
            await asyncio.to_thread(_unlink_quietly, tmp_path)
            raise RequestValidationError("Uploaded file must not be empty.")

        try:
            await asyncio.to_thread(os.replace, tmp_path, target_path)
        except BaseException:
            await asyncio.to_thread(_unlink_quietly, tmp_path)
            raise

        sha256 = await compute_sha256(target_path)
        probe = await probe_media(target_path)
        rel_path = target_path.relative_to(project_root).as_posix()

        row = await state.repo.create_asset(
            asset_id=asset_id,
            project_id=project_id,
            kind=kind,
            rel_path=rel_path,
            sha256=sha256,
            width=probe.get("width"),
            height=probe.get("height"),
            duration_ms=probe.get("duration_ms"),
            fps=probe.get("fps"),
            file_size_bytes=total_bytes,
        )
        return format_asset_out(row)
    finally:
        await file.close()


@router.delete(
    "/{project_id}/assets/{asset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_project_asset(
    project_id: str,
    asset_id: str,
    state: AppState = Depends(get_state),
) -> Response:
    deleted = await state.repo.delete_asset(asset_id, project_id=project_id)
    project = await state.repo.get_project(project_id)
    await asyncio.to_thread(
        _unlink_project_asset_quietly,
        str(project["root_dir"]),
        str(deleted["rel_path"]),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
