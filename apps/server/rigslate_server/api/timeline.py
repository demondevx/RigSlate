"""Rough-cut timeline state, shot reordering, and concatenated reel export routes."""

from __future__ import annotations

import asyncio
import logging
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any, TypeVar

from fastapi import APIRouter, Depends, status

from rigslate_server.api.deps import (
    AppState,
    format_asset_out,
    format_project_out,
    format_shot_out,
    format_take_out,
    get_state,
)
from rigslate_server.errors import RequestValidationError, ResourceNotFoundError
from rigslate_server.media.ffmpeg import (
    TimelineClipSpec,
    compute_sha256,
    export_rough_cut_reel,
    resolve_delivery_dimensions,
    resolve_dimensions,
    snap_to_stride,
    write_sidecar_json,
)
from rigslate_server.media.luts import list_lut_presets
from rigslate_server.schemas import (
    AssetOut,
    DeliveryAspect,
    FramingMode,
    LutPreset,
    LutPresetOut,
    ShotOut,
    ShotReorderRequest,
    TimelineExportOut,
    TimelineExportRequest,
    TimelineShotSummaryOut,
    TimelineStateOut,
    VideoTransitionType,
)
from rigslate_server.security import assert_within_root, sanitize_filename

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/projects", tags=["timeline"])
luts_router = APIRouter(prefix="/api/v1/timeline", tags=["timeline"])

_TITLE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_TITLE_SEGMENT_LENGTH = 48
_TIMELINE_AUDIO_KINDS: frozenset[str] = frozenset({"voiceover", "music"})
_HD_1080P_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "2.39:1": (1920, 804),
}
_VALID_LUT_PRESETS: tuple[LutPreset, ...] = (
    "none",
    "kodak_2383",
    "teal_orange",
    "dark_fantasy_cold",
    "anime_vivid",
    "cinema_noir",
)
_VALID_TRANSITION_TYPES: tuple[VideoTransitionType, ...] = (
    "cut",
    "dissolve",
    "dip_to_black",
    "whip",
)
_VALID_DELIVERY_ASPECTS: tuple[DeliveryAspect, ...] = (
    "source",
    "16:9",
    "2.39:1",
    "9:16",
)
_VALID_FRAMING_MODES: tuple[FramingMode, ...] = ("cover", "contain")

_LiteralT = TypeVar("_LiteralT", bound=str)


def _coerce_literal(
    raw: object,
    allowed: tuple[_LiteralT, ...],
    fallback: _LiteralT,
) -> _LiteralT:
    if isinstance(raw, str):
        for item in allowed:
            if raw == item:
                return item
    return fallback


def _clean_optional_text(raw: str | None) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    return cleaned or None


def _resolve_root_sync(raw_project_root: str) -> Path:
    return Path(raw_project_root).resolve()


def _resolve_contained_file_sync(project_root: Path, rel_path: str) -> tuple[Path, bool]:
    resolved = assert_within_root(project_root / rel_path, project_root)
    return resolved, resolved.is_file()


def _resolve_contained_path_sync(project_root: Path, candidate: Path) -> tuple[Path, bool]:
    resolved = assert_within_root(candidate, project_root)
    return resolved, resolved.is_file()


def _prepare_export_paths_sync(project_root: Path, filename: str) -> tuple[Path, Path, Path]:
    exports_dir = assert_within_root(project_root / "exports", project_root)
    exports_dir.mkdir(parents=True, exist_ok=True)
    dest_mp4 = assert_within_root(exports_dir / filename, project_root)
    sidecar_path = assert_within_root(dest_mp4.with_suffix(".json"), project_root)
    srt_path = assert_within_root(dest_mp4.with_suffix(".srt"), project_root)
    return dest_mp4, sidecar_path, srt_path


def _stat_size_sync(path: Path) -> int:
    return path.stat().st_size


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Failed to remove uncommitted timeline export file", extra={"path": str(path)})


def _sanitize_export_title(raw_title: str) -> str:
    ascii_title = unicodedata.normalize("NFKD", raw_title).encode("ascii", "ignore").decode("ascii")
    cleaned = _TITLE_TOKEN_RE.sub("_", ascii_title.strip()).strip("_-")
    trimmed = cleaned[:_MAX_TITLE_SEGMENT_LENGTH].rstrip("_-")
    return trimmed or "rough_cut"


@luts_router.get("/luts", response_model=list[LutPresetOut])
async def get_timeline_luts() -> list[LutPresetOut]:
    raw_presets = await asyncio.to_thread(list_lut_presets)
    return [LutPresetOut.model_validate(item) for item in raw_presets]


@router.get("/{project_id}/timeline", response_model=TimelineStateOut)
async def get_project_timeline(
    project_id: str,
    state: AppState = Depends(get_state),
) -> TimelineStateOut:
    project = format_project_out(await state.repo.get_project(project_id))
    shot_rows = await state.repo.list_shots(project_id)
    asset_rows = await state.repo.list_assets(project_id)

    assets_by_id: dict[str, AssetOut] = {}
    exports: list[AssetOut] = []
    audio_assets: list[AssetOut] = []
    for asset_row in asset_rows:
        asset_out = format_asset_out(asset_row)
        assets_by_id[asset_out.id] = asset_out
        if asset_out.kind == "timeline_export":
            exports.append(asset_out)
        elif asset_out.kind in _TIMELINE_AUDIO_KINDS:
            audio_assets.append(asset_out)

    shot_summaries: list[TimelineShotSummaryOut] = []
    for shot_row in shot_rows:
        shot_out = format_shot_out(shot_row)
        take_rows = await state.repo.list_takes_for_shot(shot_out.id)
        completed_takes = [
            format_take_out(take_row, project_id=project_id)
            for take_row in take_rows
            if take_row.get("status") == "completed" and take_row.get("asset_id") is not None
        ]
        hero_take = (
            next((take for take in completed_takes if take.id == shot_out.hero_take_id), None)
            if shot_out.hero_take_id is not None
            else None
        )
        start_frame_url = (
            assets_by_id[shot_out.start_frame_asset_id].media_url
            if shot_out.start_frame_asset_id is not None
            and shot_out.start_frame_asset_id in assets_by_id
            else None
        )
        shot_summaries.append(
            TimelineShotSummaryOut(
                shot=shot_out,
                hero_take=hero_take,
                completed_takes=completed_takes,
                start_frame_url=start_frame_url,
            )
        )

    return TimelineStateOut(
        project_id=project.id,
        default_aspect_ratio=project.default_aspect_ratio,
        default_fps=project.default_fps,
        shots=shot_summaries,
        exports=exports,
        audio_assets=audio_assets,
    )


async def _resolve_audio_stem_path(
    state: AppState,
    *,
    project_id: str,
    project_root: Path,
    asset_id: str | None,
    expected_kind: str,
) -> tuple[str | None, Path | None]:
    if asset_id is None:
        return None, None
    cleaned_id = asset_id.strip()
    if not cleaned_id:
        return None, None
    audio_asset = await state.repo.get_asset(cleaned_id, project_id=project_id)
    actual_kind = str(audio_asset["kind"])
    if actual_kind != expected_kind:
        raise RequestValidationError(
            f"Asset '{cleaned_id}' has kind '{actual_kind}', expected '{expected_kind}'."
        )
    resolved_path, exists = await asyncio.to_thread(
        _resolve_contained_file_sync,
        project_root,
        str(audio_asset["rel_path"]),
    )
    if not exists:
        raise ResourceNotFoundError(
            f"Audio file for {expected_kind} asset '{cleaned_id}' was not found on disk."
        )
    return cleaned_id, resolved_path


@router.patch("/{project_id}/shots/reorder", response_model=list[ShotOut])
async def reorder_project_shots(
    project_id: str,
    payload: ShotReorderRequest,
    state: AppState = Depends(get_state),
) -> list[ShotOut]:
    rows = await state.repo.reorder_shots(project_id, payload.shot_ids)
    return [format_shot_out(row) for row in rows]


@router.post(
    "/{project_id}/timeline/export",
    response_model=TimelineExportOut,
    status_code=status.HTTP_201_CREATED,
)
async def export_project_timeline(
    project_id: str,
    payload: TimelineExportRequest,
    state: AppState = Depends(get_state),
) -> TimelineExportOut:
    project = await state.repo.get_project(project_id)
    project_root = await asyncio.to_thread(_resolve_root_sync, str(project["root_dir"]))

    clip_specs: list[TimelineClipSpec] = []
    clip_manifest: list[dict[str, Any]] = []
    clip_widths: list[int] = []
    clip_heights: list[int] = []

    for clip in payload.clips:
        shot = await state.repo.get_shot(clip.shot_id, project_id=project_id)
        take = await state.repo.get_take(clip.take_id, project_id=project_id)

        if str(take["shot_id"]) != str(shot["id"]):
            raise RequestValidationError(
                f"Take '{clip.take_id}' does not belong to shot '{clip.shot_id}'."
            )
        if str(take["status"]) != "completed" or not take.get("asset_id"):
            raise RequestValidationError(
                f"Take '{clip.take_id}' must be completed with a rendered video asset."
            )
        if clip.trim_in_ms < 0:
            raise RequestValidationError(
                f"Clip for take '{clip.take_id}' has negative trim_in_ms ({clip.trim_in_ms})."
            )
        if clip.trim_out_ms is not None and clip.trim_out_ms <= clip.trim_in_ms:
            raise RequestValidationError(
                f"Clip for take '{clip.take_id}' must have trim_out_ms > trim_in_ms "
                f"({clip.trim_out_ms} <= {clip.trim_in_ms})."
            )

        take_asset = await state.repo.get_asset(str(take["asset_id"]), project_id=project_id)
        source_path, exists = await asyncio.to_thread(
            _resolve_contained_file_sync,
            project_root,
            str(take_asset["rel_path"]),
        )
        if not exists:
            raise ResourceNotFoundError(
                f"Rendered video file for take '{clip.take_id}' was not found on disk."
            )

        raw_asset_w = take_asset.get("width")
        raw_asset_h = take_asset.get("height")
        if isinstance(raw_asset_w, int) and not isinstance(raw_asset_w, bool) and raw_asset_w > 0:
            clip_widths.append(raw_asset_w)
        if isinstance(raw_asset_h, int) and not isinstance(raw_asset_h, bool) and raw_asset_h > 0:
            clip_heights.append(raw_asset_h)

        clip_specs.append(
            TimelineClipSpec(
                source_path=source_path,
                trim_in_ms=clip.trim_in_ms,
                trim_out_ms=clip.trim_out_ms,
            )
        )
        clip_manifest.append(
            {
                "shot_id": clip.shot_id,
                "take_id": clip.take_id,
                "asset_id": str(take_asset["id"]),
                "rel_path": str(take_asset["rel_path"]),
                "trim_in_ms": clip.trim_in_ms,
                "trim_out_ms": clip.trim_out_ms,
            }
        )

    voiceover_asset_id, voiceover_path = await _resolve_audio_stem_path(
        state,
        project_id=project_id,
        project_root=project_root,
        asset_id=payload.voiceover_asset_id,
        expected_kind="voiceover",
    )
    music_asset_id, music_path = await _resolve_audio_stem_path(
        state,
        project_id=project_id,
        project_root=project_root,
        asset_id=payload.music_asset_id,
        expected_kind="music",
    )

    subtitle_srt_text = _clean_optional_text(payload.subtitle_srt)
    opening_title = _clean_optional_text(payload.opening_title)
    opening_subtitle = _clean_optional_text(payload.opening_subtitle)
    end_credits = _clean_optional_text(payload.end_credits)

    default_aspect = str(project["default_aspect_ratio"])
    if max(clip_widths, default=0) >= 1920 or max(clip_heights, default=0) >= 1920:
        fallback_w, fallback_h = _HD_1080P_DIMENSIONS.get(default_aspect, (1920, 1080))
    else:
        base_w, base_h = resolve_dimensions(default_aspect, "tier_std_16g")
        fallback_w = snap_to_stride(base_w, 16)
        fallback_h = snap_to_stride(base_h, 16)

    target_w, target_h = resolve_delivery_dimensions(
        payload.delivery_aspect,
        fallback_w,
        fallback_h,
    )

    safe_title = _sanitize_export_title(payload.title)
    short_uuid = uuid.uuid4().hex[:8]
    filename = sanitize_filename(f"reel_{safe_title}_{short_uuid}.mp4")
    dest_mp4, sidecar_path, srt_output_path = await asyncio.to_thread(
        _prepare_export_paths_sync,
        project_root,
        filename,
    )

    try:
        reel_info = await export_rough_cut_reel(
            clip_specs,
            dest_mp4,
            target_width=target_w,
            target_height=target_h,
            target_fps=payload.fps,
            include_audio_track=payload.include_audio_track,
            preserve_clip_audio=payload.preserve_clip_audio,
            audio_crossfade_ms=payload.audio_crossfade_ms,
            normalize_loudness=payload.normalize_loudness,
            voiceover_path=voiceover_path,
            music_path=music_path,
            music_gain_db=payload.music_gain_db,
            sfx_gain_db=payload.sfx_gain_db,
            ducking_db=payload.ducking_db,
            target_lufs=payload.target_lufs,
            subtitle_srt_text=subtitle_srt_text,
            srt_output_path=srt_output_path if subtitle_srt_text is not None else None,
            burn_subtitles=bool(payload.burn_subtitles and subtitle_srt_text is not None),
            lut_preset=payload.lut_preset,
            transition_type=payload.transition_type,
            transition_ms=payload.transition_ms,
            opening_title=opening_title,
            opening_subtitle=opening_subtitle,
            opening_title_sec=payload.opening_title_sec,
            end_credits=end_credits,
            end_credits_sec=payload.end_credits_sec,
            delivery_aspect=payload.delivery_aspect,
            framing_mode=payload.framing_mode,
        )

        asset_id = f"asset_{uuid.uuid4().hex[:12]}"
        sha256_hex = await compute_sha256(dest_mp4)
        file_size_bytes = await asyncio.to_thread(_stat_size_sync, dest_mp4)
        rel_path = dest_mp4.relative_to(project_root).as_posix()

        out_width = int(reel_info["width"])
        out_height = int(reel_info["height"])
        out_duration_ms = int(reel_info["duration_ms"] or 0)
        out_fps = float(reel_info["fps"] or payload.fps)
        has_audio = bool(reel_info["has_audio"])
        audio_crossfade_ms = int(reel_info.get("audio_crossfade_ms", payload.audio_crossfade_ms))
        raw_mean_volume = reel_info.get("audio_mean_volume_db")
        audio_mean_volume_db = (
            float(raw_mean_volume)
            if isinstance(raw_mean_volume, (int, float)) and not isinstance(raw_mean_volume, bool)
            else None
        )
        audible_clip_count = int(reel_info.get("audible_clip_count", 0))
        raw_av_sync_delta = reel_info.get("av_sync_delta_ms")
        av_sync_delta_ms = (
            float(raw_av_sync_delta)
            if isinstance(raw_av_sync_delta, (int, float))
            and not isinstance(raw_av_sync_delta, bool)
            else None
        )
        loudness_normalized = bool(reel_info.get("loudness_normalized", False))
        has_voiceover = bool(reel_info.get("has_voiceover", voiceover_path is not None))
        has_music = bool(reel_info.get("has_music", music_path is not None))
        ducking_applied = bool(reel_info.get("ducking_applied", False))
        subtitles_burned = bool(reel_info.get("subtitles_burned", False))
        out_lut_preset = _coerce_literal(
            reel_info.get("lut_preset"),
            _VALID_LUT_PRESETS,
            payload.lut_preset,
        )
        lut_applied = bool(reel_info.get("lut_applied", False))
        out_transition_type = _coerce_literal(
            reel_info.get("transition_type"),
            _VALID_TRANSITION_TYPES,
            payload.transition_type,
        )
        raw_transition_ms = reel_info.get("transition_ms")
        out_transition_ms = (
            int(raw_transition_ms)
            if isinstance(raw_transition_ms, (int, float))
            and not isinstance(raw_transition_ms, bool)
            else payload.transition_ms
        )
        has_opening_title = bool(reel_info.get("has_opening_title", opening_title is not None))
        has_end_credits = bool(reel_info.get("has_end_credits", end_credits is not None))
        out_delivery_aspect = _coerce_literal(
            reel_info.get("delivery_aspect"),
            _VALID_DELIVERY_ASPECTS,
            payload.delivery_aspect,
        )
        out_framing_mode = _coerce_literal(
            reel_info.get("framing_mode"),
            _VALID_FRAMING_MODES,
            payload.framing_mode,
        )

        raw_srt_path = reel_info.get("srt_path")
        candidate_srt: Path | None = None
        if isinstance(raw_srt_path, Path):
            candidate_srt = raw_srt_path
        elif isinstance(raw_srt_path, str) and raw_srt_path.strip():
            candidate_srt = Path(raw_srt_path)
        elif subtitle_srt_text is not None:
            candidate_srt = srt_output_path

        srt_asset_id: str | None = None
        srt_rel_path: str | None = None
        srt_url: str | None = None
        resolved_srt_path: Path | None = None
        if candidate_srt is not None:
            checked_srt, srt_exists = await asyncio.to_thread(
                _resolve_contained_path_sync,
                project_root,
                candidate_srt,
            )
            if srt_exists:
                resolved_srt_path = checked_srt
                srt_rel_path = checked_srt.relative_to(project_root).as_posix()

        sidecar_payload: dict[str, Any] = {
            "asset_id": asset_id,
            "project_id": project_id,
            "title": payload.title.strip() or "rough_cut",
            "rel_path": rel_path,
            "sha256": sha256_hex,
            "file_size_bytes": file_size_bytes,
            "width": out_width,
            "height": out_height,
            "duration_ms": out_duration_ms,
            "fps": out_fps,
            "has_audio": has_audio,
            "preserve_clip_audio": payload.preserve_clip_audio,
            "audio_crossfade_ms": audio_crossfade_ms,
            "audio_mean_volume_db": audio_mean_volume_db,
            "audible_clip_count": audible_clip_count,
            "av_sync_delta_ms": av_sync_delta_ms,
            "loudness_normalized": loudness_normalized,
            "voiceover_asset_id": voiceover_asset_id,
            "music_asset_id": music_asset_id,
            "music_gain_db": payload.music_gain_db,
            "sfx_gain_db": payload.sfx_gain_db,
            "ducking_db": payload.ducking_db,
            "target_lufs": payload.target_lufs,
            "has_voiceover": has_voiceover,
            "has_music": has_music,
            "ducking_applied": ducking_applied,
            "subtitles_burned": subtitles_burned,
            "srt_rel_path": srt_rel_path,
            "lut_preset": out_lut_preset,
            "lut_applied": lut_applied,
            "transition_type": out_transition_type,
            "transition_ms": out_transition_ms,
            "opening_title": opening_title,
            "opening_subtitle": opening_subtitle,
            "opening_title_sec": payload.opening_title_sec,
            "end_credits": end_credits,
            "end_credits_sec": payload.end_credits_sec,
            "has_opening_title": has_opening_title,
            "has_end_credits": has_end_credits,
            "delivery_aspect": out_delivery_aspect,
            "framing_mode": out_framing_mode,
            "clip_count": len(clip_specs),
            "clips": clip_manifest,
        }
        await write_sidecar_json(sidecar_path, sidecar_payload)

        asset_row = await state.repo.create_asset(
            asset_id=asset_id,
            project_id=project_id,
            kind="timeline_export",
            rel_path=rel_path,
            sha256=sha256_hex,
            width=out_width,
            height=out_height,
            duration_ms=out_duration_ms,
            fps=out_fps,
            file_size_bytes=file_size_bytes,
        )

        if resolved_srt_path is not None and srt_rel_path is not None:
            srt_asset_id = f"asset_{uuid.uuid4().hex[:12]}"
            srt_sha256 = await compute_sha256(resolved_srt_path)
            srt_size_bytes = await asyncio.to_thread(_stat_size_sync, resolved_srt_path)
            srt_asset_row = await state.repo.create_asset(
                asset_id=srt_asset_id,
                project_id=project_id,
                kind="subtitle",
                rel_path=srt_rel_path,
                sha256=srt_sha256,
                file_size_bytes=srt_size_bytes,
            )
            srt_url = format_asset_out(srt_asset_row).media_url
    except BaseException:
        await asyncio.to_thread(_unlink_quietly, srt_output_path)
        await asyncio.to_thread(_unlink_quietly, sidecar_path)
        await asyncio.to_thread(_unlink_quietly, dest_mp4)
        raise

    asset_out = format_asset_out(asset_row)
    return TimelineExportOut(
        asset=asset_out,
        clip_count=len(clip_specs),
        total_duration_ms=out_duration_ms,
        width=out_width,
        height=out_height,
        fps=out_fps,
        has_audio=has_audio,
        audio_crossfade_ms=audio_crossfade_ms,
        audio_mean_volume_db=audio_mean_volume_db,
        audible_clip_count=audible_clip_count,
        av_sync_delta_ms=av_sync_delta_ms,
        loudness_normalized=loudness_normalized,
        download_url=f"{asset_out.media_url}?download=1",
        srt_url=srt_url,
        has_voiceover=has_voiceover,
        has_music=has_music,
        ducking_applied=ducking_applied,
        subtitles_burned=subtitles_burned,
        lut_preset=out_lut_preset,
        transition_type=out_transition_type,
        transition_ms=out_transition_ms,
        has_opening_title=has_opening_title,
        has_end_credits=has_end_credits,
        delivery_aspect=out_delivery_aspect,
        framing_mode=out_framing_mode,
    )
