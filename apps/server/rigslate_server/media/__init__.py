"""FFmpeg media utilities and project filesystem helpers."""

from __future__ import annotations

from rigslate_server.media.ffmpeg import (
    clamp_wan_frame_count,
    compute_sha256,
    crop_and_align_image,
    ensure_project_dirs,
    export_png_sequence,
    extract_poster_jpeg,
    find_ffmpeg,
    find_ffprobe,
    probe_media,
    remux_mp4_atomic,
    resolve_dimensions,
    snap_to_stride,
    validate_video_codec,
    verify_video_non_black,
    write_sidecar_json,
)

__all__ = [
    "clamp_wan_frame_count",
    "compute_sha256",
    "crop_and_align_image",
    "ensure_project_dirs",
    "export_png_sequence",
    "extract_poster_jpeg",
    "find_ffmpeg",
    "find_ffprobe",
    "probe_media",
    "remux_mp4_atomic",
    "resolve_dimensions",
    "snap_to_stride",
    "validate_video_codec",
    "verify_video_non_black",
    "write_sidecar_json",
]
