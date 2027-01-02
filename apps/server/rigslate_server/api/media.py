"""Project media streaming routes with ownership checks and HTTP Range support."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import StreamingResponse

from rigslate_server.api.deps import AppState, get_state
from rigslate_server.errors import ResourceNotFoundError
from rigslate_server.security import assert_within_root

router = APIRouter(tags=["media"])

_STREAM_CHUNK_BYTES = 64 * 1024
_MEDIA_CONTENT_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".srt": "text/plain; charset=utf-8",
    ".zip": "application/zip",
}


def _resolve_content_type(path: Path, default: str = "application/octet-stream") -> str:
    ext = path.suffix.lower()
    if ext in _MEDIA_CONTENT_TYPES:
        return _MEDIA_CONTENT_TYPES[ext]
    return default


def _parse_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    cleaned = range_header.strip()
    if not cleaned.lower().startswith("bytes="):
        return None
    range_spec = cleaned[6:].strip()
    if not range_spec or "," in range_spec or "-" not in range_spec:
        return None
    if file_size <= 0:
        return None

    start_raw, _, end_raw = range_spec.partition("-")
    start_str = start_raw.strip()
    end_str = end_raw.strip()

    try:
        if not start_str and end_str:
            suffix_length = int(end_str)
            if suffix_length <= 0:
                return None
            start = max(0, file_size - suffix_length)
            end = file_size - 1
            return (start, end)

        if start_str and not end_str:
            start = int(start_str)
            if start < 0 or start >= file_size:
                return None
            return (start, file_size - 1)

        if start_str and end_str:
            start = int(start_str)
            end = int(end_str)
            if start < 0 or end < start or start >= file_size:
                return None
            return (start, min(end, file_size - 1))
    except ValueError:
        return None

    return None


async def _iter_file_slice(path: Path, start: int, length: int) -> AsyncIterator[bytes]:
    handle = await asyncio.to_thread(path.open, "rb")
    try:
        if start > 0:
            await asyncio.to_thread(handle.seek, start)
        remaining = length
        while remaining > 0:
            chunk = await asyncio.to_thread(handle.read, min(_STREAM_CHUNK_BYTES, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk
    finally:
        await asyncio.to_thread(handle.close)


async def _serve_file_with_range(
    file_path: Path,
    request: Request,
    *,
    default_content_type: str = "application/octet-stream",
) -> Response:
    is_file = await asyncio.to_thread(file_path.is_file)
    if not is_file:
        raise ResourceNotFoundError(f"Media file '{file_path.name}' was not found on disk.")

    stat_result = await asyncio.to_thread(file_path.stat)
    file_size = stat_result.st_size
    content_type = _resolve_content_type(file_path, default=default_content_type)
    range_header = request.headers.get("range")

    if range_header is None:
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
        }
        if content_type == "application/octet-stream":
            headers["Content-Disposition"] = f'attachment; filename="{file_path.name}"'
        return StreamingResponse(
            _iter_file_slice(file_path, 0, file_size),
            status_code=200,
            media_type=content_type,
            headers=headers,
        )

    parsed_range = _parse_byte_range(range_header, file_size)
    if parsed_range is None:
        return Response(
            status_code=416,
            headers={
                "Content-Range": f"bytes */{file_size}",
                "Accept-Ranges": "bytes",
            },
        )

    start, end = parsed_range
    slice_length = end - start + 1
    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(slice_length),
    }
    return StreamingResponse(
        _iter_file_slice(file_path, start, slice_length),
        status_code=206,
        media_type=content_type,
        headers=headers,
    )


@router.get("/media/{project_id}/takes/{take_id}/thumbnail")
async def get_take_thumbnail(
    project_id: str,
    take_id: str,
    request: Request,
    state: AppState = Depends(get_state),
) -> Response:
    project = await state.repo.get_project(project_id)
    take = await state.repo.get_take(take_id, project_id=project_id)

    thumb_rel = take.get("thumbnail_rel_path")
    if not isinstance(thumb_rel, str) or not thumb_rel.strip():
        raise ResourceNotFoundError(f"Thumbnail for take '{take_id}' is not available.")

    project_root = await asyncio.to_thread(Path(str(project["root_dir"])).resolve)
    thumb_path = await asyncio.to_thread(
        assert_within_root,
        project_root / thumb_rel,
        project_root,
    )
    return await _serve_file_with_range(
        thumb_path,
        request,
        default_content_type="image/jpeg",
    )


@router.get("/media/{project_id}/{asset_id}")
async def get_project_asset_media(
    project_id: str,
    asset_id: str,
    request: Request,
    state: AppState = Depends(get_state),
) -> Response:
    project = await state.repo.get_project(project_id)
    asset = await state.repo.get_asset(asset_id, project_id=project_id)

    project_root = await asyncio.to_thread(Path(str(project["root_dir"])).resolve)
    asset_path = await asyncio.to_thread(
        assert_within_root,
        project_root / str(asset["rel_path"]),
        project_root,
    )
    return await _serve_file_with_range(asset_path, request)
