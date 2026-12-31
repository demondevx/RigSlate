"""Camera preset registry loader, custom importer, listing, and preview streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from rigslate_server.api.deps import AppState, get_state
from rigslate_server.errors import (
    ConflictError,
    InvalidPresetError,
    ModelIntegrityError,
    PathSecurityError,
    RequestValidationError,
    ResourceNotFoundError,
)
from rigslate_server.media.ffmpeg import compute_sha256, write_sidecar_json
from rigslate_server.models.registry import ModelRegistry
from rigslate_server.schemas import (
    CameraPresetOut,
    CustomPresetImportRequest,
    CustomPresetLoraImport,
    PresetCategory,
    PresetDefaults,
    PresetLoraSpec,
    PresetReadiness,
)
from rigslate_server.security import (
    assert_within_root,
    sanitize_filename,
    validate_download_url,
    validate_weight_filename,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/presets", tags=["presets"])

_STREAM_CHUNK_BYTES = 64 * 1024
_PREVIEW_CACHE_CONTROL = "public, max-age=86400"
_CUSTOM_PRESET_SUFFIX = ".rigpreset.json"
_MAX_TRIGGER_PHRASE_LENGTH = 200
_PRESET_ID_RE = re.compile(r"[a-z0-9_]{3,48}", re.ASCII)
_SHA256_LOWER_HEX_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)


@dataclass(frozen=True, slots=True)
class _ModelInventory:
    has_base_model: bool
    installed_model_ids: frozenset[str]
    installed_lora_files: frozenset[str]


def _validate_preset_id(preset_id: str) -> str:
    if _PRESET_ID_RE.fullmatch(preset_id) is None:
        raise InvalidPresetError(
            "Preset id must be 3 to 48 characters using lowercase letters, digits, and "
            "underscores.",
            diagnostic_detail=f"Rejected preset id: {preset_id!r}",
        )
    return preset_id


def _validate_custom_lora_filename(filename: str) -> str:
    if ":" in filename:
        raise PathSecurityError(
            "LoRA filename must not contain drive letters or colons.",
            diagnostic_detail=f"Rejected LoRA filename with colon: {filename!r}",
        )
    validated = validate_weight_filename(filename)
    if Path(validated).name != validated:
        raise PathSecurityError(
            "LoRA filename must not contain path separators.",
            diagnostic_detail=f"Rejected LoRA filename: {filename!r}",
        )
    if Path(validated).suffix.lower() != ".safetensors":
        raise InvalidPresetError(
            "Custom preset LoRA filename must end with '.safetensors'.",
            diagnostic_detail=f"Rejected non-safetensors LoRA filename: {validated!r}",
        )
    return validated


def _validate_strength_bounds(lora: CustomPresetLoraImport | PresetLoraSpec) -> None:
    if not (lora.min_strength <= lora.default_strength <= lora.max_strength):
        raise RequestValidationError(
            "LoRA strength bounds must satisfy min_strength <= default_strength <= max_strength.",
            diagnostic_detail=(
                f"min={lora.min_strength}, default={lora.default_strength}, max={lora.max_strength}"
            ),
        )


def _validate_sha256_hex(raw_sha: str, *, context: str) -> str:
    normalized = raw_sha.strip().lower()
    if _SHA256_LOWER_HEX_RE.fullmatch(normalized) is None:
        raise InvalidPresetError(
            "SHA-256 checksum must be a 64-character hexadecimal string.",
            diagnostic_detail=f"Invalid sha256={raw_sha!r} ({context})",
        )
    return normalized


def _validate_trigger_phrase(raw_trigger: str) -> str:
    cleaned = raw_trigger.strip()
    if len(cleaned) > _MAX_TRIGGER_PHRASE_LENGTH:
        raise InvalidPresetError(
            f"LoRA trigger phrase must be at most {_MAX_TRIGGER_PHRASE_LENGTH} characters.",
            diagnostic_detail=f"Rejected trigger_phrase of length {len(cleaned)}",
        )
    return cleaned


def _load_custom_presets_dir(
    custom_presets_dir: Path,
    presets: dict[str, dict[str, Any]],
    builtin_ids: set[str],
) -> None:
    if not custom_presets_dir.is_dir():
        return

    custom_root = custom_presets_dir.resolve(strict=False)
    for candidate in sorted(custom_presets_dir.glob(f"*{_CUSTOM_PRESET_SUFFIX}")):
        try:
            candidate_path = assert_within_root(candidate, custom_root)
        except PathSecurityError as exc:
            logger.warning(
                "Skipping custom preset outside storage root",
                extra={"path": str(candidate), "error": str(exc)},
            )
            continue

        if not candidate_path.is_file():
            continue

        try:
            raw_item = json.loads(candidate_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Skipping unreadable custom preset file",
                extra={"path": str(candidate_path), "error": str(exc)},
            )
            continue

        if not isinstance(raw_item, dict):
            logger.warning(
                "Skipping custom preset whose root JSON value is not an object",
                extra={"path": str(candidate_path)},
            )
            continue

        normalized_raw: dict[str, Any] = {
            "description": "",
            "preview_media": "",
            "engine_compat": ["wan22_i2v"],
            "defaults": PresetDefaults().model_dump(),
            **raw_item,
            "is_custom": True,
        }
        try:
            validated = CameraPresetOut.model_validate(normalized_raw)
            _validate_preset_id(validated.id)
        except (ValidationError, InvalidPresetError) as exc:
            logger.warning(
                "Skipping invalid custom preset manifest",
                extra={"path": str(candidate_path), "error": str(exc)},
            )
            continue

        if validated.id in builtin_ids:
            logger.warning(
                "Skipping custom preset colliding with built-in preset",
                extra={"preset_id": validated.id, "path": str(candidate_path)},
            )
            continue
        if validated.id in presets:
            logger.warning(
                "Skipping duplicate custom preset",
                extra={"preset_id": validated.id, "path": str(candidate_path)},
            )
            continue

        try:
            raw_filename = validated.lora.filename or ""
            validated_filename = _validate_custom_lora_filename(raw_filename)
            _validate_strength_bounds(validated.lora)
            validated_trigger_phrase = _validate_trigger_phrase(validated.lora.trigger_phrase)

            raw_url = (validated.lora.download_url or "").strip()
            validated_url: str | None = None
            normalized_sha: str | None = None
            raw_sha = (validated.lora.sha256 or "").strip()

            if raw_url:
                validated_url = validate_download_url(raw_url)
                if not raw_sha:
                    raise InvalidPresetError(
                        "Remote custom preset requires a 64-character hex SHA-256 checksum."
                    )
                normalized_sha = _validate_sha256_hex(
                    raw_sha,
                    context=f"custom preset {validated.id!r}",
                )
            elif raw_sha:
                normalized_sha = _validate_sha256_hex(
                    raw_sha,
                    context=f"custom preset {validated.id!r}",
                )
        except (
            InvalidPresetError,
            ModelIntegrityError,
            PathSecurityError,
            RequestValidationError,
        ) as exc:
            logger.warning(
                "Skipping custom preset failing security validation",
                extra={
                    "preset_id": validated.id,
                    "path": str(candidate_path),
                    "error": str(exc),
                },
            )
            continue

        sanitized_lora = validated.lora.model_copy(
            update={
                "model_id": None,
                "filename": validated_filename,
                "download_url": validated_url,
                "sha256": normalized_sha,
                "trigger_phrase": validated_trigger_phrase,
            }
        )
        final_preset = validated.model_copy(
            update={
                "is_custom": True,
                "lora": sanitized_lora,
            }
        )
        presets[final_preset.id] = final_preset.model_dump()


def load_presets_registry(
    registry_dir: Path,
    custom_presets_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load built-in camera presets and any validated custom presets from disk."""
    presets: dict[str, dict[str, Any]] = {}
    presets_path = registry_dir / "presets.json"

    if presets_path.exists():
        try:
            raw = json.loads(presets_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InvalidPresetError(
                "Failed to read camera preset registry.",
                diagnostic_detail=str(exc),
            ) from exc

        entries: Any = raw.get("presets") if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise InvalidPresetError(
                "Camera preset registry must contain a JSON array of preset definitions."
            )

        for index, item in enumerate(entries):
            if not isinstance(item, dict):
                raise InvalidPresetError(f"Preset entry at index {index} must be a JSON object.")
            try:
                validated = CameraPresetOut.model_validate(item)
            except ValidationError as exc:
                raise InvalidPresetError(
                    f"Preset entry at index {index} failed schema validation.",
                    diagnostic_detail=str(exc),
                ) from exc
            if validated.id in presets:
                raise InvalidPresetError(
                    f"Duplicate preset id '{validated.id}' in preset registry."
                )
            cleaned_trigger_phrase = _validate_trigger_phrase(validated.lora.trigger_phrase)
            sanitized_lora = validated.lora.model_copy(
                update={"trigger_phrase": cleaned_trigger_phrase}
            )
            presets[validated.id] = validated.model_copy(
                update={"is_custom": False, "lora": sanitized_lora}
            ).model_dump()

    builtin_ids = set(presets.keys())
    if custom_presets_dir is not None:
        _load_custom_presets_dir(custom_presets_dir, presets, builtin_ids)

    return presets


def _scan_model_inventory_sync(
    model_registry: ModelRegistry,
    models_dir: Path,
    installed_rows: list[dict[str, Any]],
) -> _ModelInventory:
    resolved_root = models_dir.resolve(strict=False)
    installed_ids: set[str] = set()
    lora_files: set[str] = set()
    has_base_model = False

    for row in installed_rows:
        model_id = str(row.get("model_id") or "").strip()
        kind = str(row.get("kind") or "").strip()
        filename = str(row.get("filename") or "").strip()
        if model_id:
            installed_ids.add(model_id)
        if kind == "dit":
            has_base_model = True
        elif kind == "camera_lora" and filename:
            lora_files.add(filename)

    for entry in model_registry.list_entries():
        try:
            local_path = ModelRegistry.resolve_local_path(entry, resolved_root)
        except PathSecurityError:
            continue
        if local_path.is_file():
            installed_ids.add(entry.model_id)
            if entry.kind == "dit":
                has_base_model = True
            elif entry.kind == "camera_lora":
                lora_files.add(entry.filename)

    loras_dir = resolved_root / "loras"
    if loras_dir.is_dir():
        for candidate in loras_dir.iterdir():
            if candidate.is_file():
                lora_files.add(candidate.name)

    return _ModelInventory(
        has_base_model=has_base_model,
        installed_model_ids=frozenset(installed_ids),
        installed_lora_files=frozenset(lora_files),
    )


async def _build_model_inventory(state: AppState) -> tuple[bool, _ModelInventory]:
    is_mock = state.config.engine == "mock"
    if is_mock:
        return (
            True,
            _ModelInventory(
                has_base_model=True,
                installed_model_ids=frozenset(),
                installed_lora_files=frozenset(),
            ),
        )
    installed_models = await state.repo.list_installed_models()
    inventory = await asyncio.to_thread(
        _scan_model_inventory_sync,
        state.model_registry,
        Path(state.settings.models_dir),
        installed_models,
    )
    return (False, inventory)


def _list_preview_filenames_sync(previews_dir: Path) -> frozenset[str]:
    if not previews_dir.is_dir():
        return frozenset()
    return frozenset(
        candidate.name
        for candidate in previews_dir.iterdir()
        if candidate.is_file() and candidate.suffix.lower() == ".mp4"
    )


def _unlink_if_exists_sync(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning(
            "Failed to remove custom preset file",
            extra={"path": str(path), "error": str(exc)},
        )


def _resolve_preset_readiness(
    preset_data: dict[str, Any],
    *,
    is_mock: bool,
    inventory: _ModelInventory,
) -> PresetReadiness:
    if is_mock:
        return "ready"
    if not inventory.has_base_model:
        return "missing_base_model"

    lora = preset_data.get("lora")
    if isinstance(lora, dict):
        lora_model_id = lora.get("model_id")
        lora_filename = lora.get("filename")
        has_id = isinstance(lora_model_id, str) and bool(lora_model_id)
        has_file = isinstance(lora_filename, str) and bool(lora_filename)
        if has_id or has_file:
            if (has_id and lora_model_id in inventory.installed_model_ids) or (
                has_file and lora_filename in inventory.installed_lora_files
            ):
                return "ready"
            return "missing_lora"
    return "ready"


def _parse_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    cleaned = range_header.strip()
    if not cleaned.lower().startswith("bytes="):
        return None
    range_spec = cleaned[6:].strip()
    if not range_spec or "," in range_spec or "-" not in range_spec or file_size <= 0:
        return None

    start_raw, _, end_raw = range_spec.partition("-")
    start_str = start_raw.strip()
    end_str = end_raw.strip()

    try:
        if not start_str and end_str:
            suffix_length = int(end_str)
            if suffix_length <= 0:
                return None
            return (max(0, file_size - suffix_length), file_size - 1)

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


def _format_preset_out(
    preset_data: dict[str, Any],
    *,
    is_mock: bool,
    inventory: _ModelInventory,
    available_previews: frozenset[str],
) -> CameraPresetOut:
    preset_id = str(preset_data["id"])
    is_custom = bool(preset_data.get("is_custom", False))
    if not is_custom:
        preview_media = f"/api/v1/presets/previews/{preset_id}.mp4"
    else:
        preview_filename = f"{preset_id}.mp4"
        preview_media = (
            f"/api/v1/presets/previews/{preview_filename}"
            if preview_filename in available_previews
            else ""
        )
    readiness = _resolve_preset_readiness(
        preset_data,
        is_mock=is_mock,
        inventory=inventory,
    )
    return CameraPresetOut.model_validate(
        {
            **preset_data,
            "preview_media": preview_media,
            "readiness": readiness,
        }
    )


@router.get("", response_model=list[CameraPresetOut])
async def list_presets(
    category: PresetCategory | None = None,
    state: AppState = Depends(get_state),
) -> list[CameraPresetOut]:
    is_mock, inventory = await _build_model_inventory(state)
    previews_dir = state.config.registry_dir / "previews"
    has_custom_presets = any(
        bool(item.get("is_custom", False)) for item in state.presets_cache.values()
    )
    available_previews = (
        await asyncio.to_thread(_list_preview_filenames_sync, previews_dir)
        if has_custom_presets
        else frozenset()
    )

    results: list[CameraPresetOut] = []
    for preset_data in state.presets_cache.values():
        if category is not None and preset_data.get("category") != category:
            continue
        results.append(
            _format_preset_out(
                preset_data,
                is_mock=is_mock,
                inventory=inventory,
                available_previews=available_previews,
            )
        )
    return results


@router.post("/import", response_model=CameraPresetOut, status_code=status.HTTP_201_CREATED)
async def import_custom_preset(
    payload: CustomPresetImportRequest,
    state: AppState = Depends(get_state),
) -> CameraPresetOut:
    preset_id = _validate_preset_id(payload.id)
    cleaned_name = payload.name.strip()
    if not cleaned_name:
        raise InvalidPresetError("Preset name must not be blank.")
    cleaned_license = payload.license.strip()
    if not cleaned_license:
        raise InvalidPresetError("Preset license must not be blank.")
    cleaned_schema_version = payload.schema_version.strip()
    if not cleaned_schema_version:
        raise InvalidPresetError("Preset schema_version must not be blank.")
    cleaned_author = payload.author.strip() if payload.author is not None else None
    if cleaned_author == "":
        cleaned_author = None

    existing = state.presets_cache.get(preset_id)
    if existing is not None:
        if not bool(existing.get("is_custom", False)):
            raise ConflictError(
                f"Preset id '{preset_id}' collides with a built-in camera preset.",
                primary_action="Choose Another Preset ID",
            )
        raise ConflictError(
            f"Custom preset '{preset_id}' already exists.",
            primary_action="Choose Another Preset ID",
        )

    validated_filename = _validate_custom_lora_filename(payload.lora.filename)
    _validate_strength_bounds(payload.lora)
    cleaned_trigger_phrase = _validate_trigger_phrase(payload.lora.trigger_phrase)

    raw_download_url = (payload.lora.download_url or "").strip()
    validated_url: str | None = None
    pinned_sha256: str

    if raw_download_url:
        validated_url = validate_download_url(raw_download_url)
        raw_sha = (payload.lora.sha256 or "").strip()
        if not raw_sha:
            raise InvalidPresetError(
                "Remote custom preset imports must provide a 64-character hex SHA-256 checksum.",
                diagnostic_detail=f"Missing sha256 on remote preset {preset_id!r}",
            )
        pinned_sha256 = _validate_sha256_hex(raw_sha, context=f"remote preset {preset_id!r}")
    else:
        models_dir = Path(state.settings.models_dir)
        loras_dir = models_dir / "loras"
        lora_path = await asyncio.to_thread(
            assert_within_root,
            loras_dir / validated_filename,
            loras_dir,
        )
        exists_on_disk = await asyncio.to_thread(lora_path.is_file)
        if not exists_on_disk:
            raise ResourceNotFoundError(
                f"Local LoRA file '{validated_filename}' was not found. "
                f"Place '{validated_filename}' inside '{loras_dir}' or supply a verified "
                "download_url.",
                primary_action="Place LoRA in Models Directory",
                diagnostic_detail=f"Missing local LoRA at {lora_path}",
            )

        provided_sha_raw = (payload.lora.sha256 or "").strip()
        expected_sha: str | None = None
        if provided_sha_raw:
            expected_sha = _validate_sha256_hex(
                provided_sha_raw,
                context=f"local preset {preset_id!r}",
            )

        actual_sha = (await compute_sha256(lora_path)).lower()
        if expected_sha is not None and actual_sha != expected_sha:
            raise ModelIntegrityError(
                f"Local LoRA file '{validated_filename}' SHA-256 checksum does not match "
                "the provided digest.",
                error_code="CHECKSUM_MISMATCH",
                primary_action="Verify LoRA File Integrity",
                diagnostic_detail=f"expected={expected_sha}, actual={actual_sha}",
            )
        pinned_sha256 = actual_sha

    if preset_id in state.presets_cache:
        raise ConflictError(
            f"Preset id '{preset_id}' already exists.",
            primary_action="Choose Another Preset ID",
        )

    is_mock, inventory = await _build_model_inventory(state)
    base_preset_dict: dict[str, Any] = {
        "schema_version": cleaned_schema_version,
        "id": preset_id,
        "name": cleaned_name,
        "category": payload.category,
        "description": payload.description.strip(),
        "preview_media": "",
        "engine_compat": list(payload.engine_compat),
        "control_mode": payload.control_mode,
        "lora": {
            "model_id": None,
            "filename": validated_filename,
            "download_url": validated_url,
            "sha256": pinned_sha256,
            "default_strength": payload.lora.default_strength,
            "min_strength": payload.lora.min_strength,
            "max_strength": payload.lora.max_strength,
            "trigger_phrase": cleaned_trigger_phrase,
        },
        "prompt_directives": payload.prompt_directives.model_dump(),
        "defaults": payload.defaults.model_dump(),
        "trajectory_template": dict(payload.trajectory_template),
        "is_custom": True,
        "author": cleaned_author,
        "license": cleaned_license,
    }
    readiness = _resolve_preset_readiness(
        base_preset_dict,
        is_mock=is_mock,
        inventory=inventory,
    )
    validated_preset = CameraPresetOut.model_validate(
        {
            **base_preset_dict,
            "readiness": readiness,
        }
    )

    custom_presets_dir = state.config.home_dir / "custom_presets"
    preset_file_path = await asyncio.to_thread(
        assert_within_root,
        custom_presets_dir / f"{preset_id}{_CUSTOM_PRESET_SUFFIX}",
        custom_presets_dir,
    )
    preset_payload = validated_preset.model_dump()
    await write_sidecar_json(preset_file_path, preset_payload)
    state.presets_cache[preset_id] = preset_payload
    return validated_preset


@router.get("/previews/{filename}")
async def get_preset_preview(
    filename: str,
    request: Request,
    state: AppState = Depends(get_state),
) -> Response:
    safe_name = sanitize_filename(filename)
    if safe_name != filename or Path(safe_name).suffix.lower() != ".mp4":
        raise PathSecurityError(
            "Preset preview filename must be a clean .mp4 filename.",
            diagnostic_detail=f"Rejected preset preview filename: {filename!r}",
        )

    previews_root = state.config.registry_dir / "previews"
    preview_path = await asyncio.to_thread(
        assert_within_root,
        previews_root / safe_name,
        previews_root,
    )

    is_file = await asyncio.to_thread(preview_path.is_file)
    if not is_file:
        raise ResourceNotFoundError(f"Preset preview '{safe_name}' was not found.")

    stat_result = await asyncio.to_thread(preview_path.stat)
    file_size = stat_result.st_size
    range_header = request.headers.get("range")

    if range_header is None:
        return StreamingResponse(
            _iter_file_slice(preview_path, 0, file_size),
            status_code=200,
            media_type="video/mp4",
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
                "Cache-Control": _PREVIEW_CACHE_CONTROL,
            },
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
    return StreamingResponse(
        _iter_file_slice(preview_path, start, slice_length),
        status_code=206,
        media_type="video/mp4",
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(slice_length),
            "Cache-Control": _PREVIEW_CACHE_CONTROL,
        },
    )


@router.get("/{preset_id}", response_model=CameraPresetOut)
async def get_preset(
    preset_id: str,
    state: AppState = Depends(get_state),
) -> CameraPresetOut:
    preset_data = state.presets_cache.get(preset_id)
    if preset_data is None:
        raise ResourceNotFoundError(f"Camera preset '{preset_id}' was not found.")

    is_mock, inventory = await _build_model_inventory(state)
    available_previews = (
        await asyncio.to_thread(
            _list_preview_filenames_sync,
            state.config.registry_dir / "previews",
        )
        if bool(preset_data.get("is_custom", False))
        else frozenset()
    )
    return _format_preset_out(
        preset_data,
        is_mock=is_mock,
        inventory=inventory,
        available_previews=available_previews,
    )


@router.delete("/{preset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_custom_preset(
    preset_id: str,
    state: AppState = Depends(get_state),
) -> Response:
    preset = state.presets_cache.get(preset_id)
    if preset is None:
        raise ResourceNotFoundError(f"Camera preset '{preset_id}' was not found.")
    if not bool(preset.get("is_custom", False)):
        raise RequestValidationError("Built-in camera presets cannot be deleted.")

    _validate_preset_id(preset_id)
    custom_presets_dir = state.config.home_dir / "custom_presets"
    preset_file_path = await asyncio.to_thread(
        assert_within_root,
        custom_presets_dir / f"{preset_id}{_CUSTOM_PRESET_SUFFIX}",
        custom_presets_dir,
    )
    await asyncio.to_thread(_unlink_if_exists_sync, preset_file_path)
    state.presets_cache.pop(preset_id, None)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
