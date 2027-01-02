"""Bundled 3D film LUT catalog, allowlist path resolution, and FFmpeg escaping."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from rigslate_server.config import resolve_repo_root
from rigslate_server.errors import RequestValidationError, ResourceNotFoundError
from rigslate_server.security import assert_within_root

LutPresetId = Literal[
    "none",
    "kodak_2383",
    "teal_orange",
    "dark_fantasy_cold",
    "anime_vivid",
    "cinema_noir",
]

LUT_PRESETS: tuple[dict[str, str | None], ...] = (
    {
        "id": "none",
        "name": "None",
        "description": "Original ungraded color without a 3D film LUT pass.",
        "filename": None,
    },
    {
        "id": "kodak_2383",
        "name": "Kodak 2383 Print",
        "description": (
            "Filmic S-curve contrast with subtly cool deep shadows, warm creamy highlights, "
            "richer cinema reds and greens, and smooth highlight roll-off."
        ),
        "filename": "kodak_2383.cube",
    },
    {
        "id": "teal_orange",
        "name": "Teal & Orange",
        "description": (
            "Theatrical split tone pushing shadows and mid-lows toward cyan-teal and "
            "mid-highs toward warm amber-orange with cleanly anchored black and white points."
        ),
        "filename": "teal_orange.cube",
    },
    {
        "id": "dark_fantasy_cold",
        "name": "Dark Fantasy Cold",
        "description": (
            "Desaturated dark medieval grade with steel-blue slate shadows, cool silver "
            "highlights, and a crisp shadow lift."
        ),
        "filename": "dark_fantasy_cold.cube",
    },
    {
        "id": "anime_vivid",
        "name": "Anime Vivid",
        "description": (
            "Luma-preserving vibrance lift with luminous sky blues and clean warm highlights "
            "calibrated for 2D and cel-shaded animation."
        ),
        "filename": "anime_vivid.cube",
    },
    {
        "id": "cinema_noir",
        "name": "Cinema Noir",
        "description": (
            "High-contrast Rec.709 monochrome with a theatrical S-curve and subtle cool "
            "silver-selenium shadow toning."
        ),
        "filename": "cinema_noir.cube",
    },
)

VALID_LUT_PRESETS: frozenset[str] = frozenset(
    preset_id for preset in LUT_PRESETS if (preset_id := preset["id"]) is not None
)

_LUT_FILENAME_BY_ID: dict[str, str | None] = {
    preset_id: preset["filename"]
    for preset in LUT_PRESETS
    if (preset_id := preset["id"]) is not None
}

_ORDERED_PRESET_IDS: str = ", ".join(
    preset_id for preset in LUT_PRESETS if (preset_id := preset["id"]) is not None
)


def get_luts_dir() -> Path:
    """Resolve the bundled 3D LUT directory under the repository root."""
    return resolve_repo_root() / "assets" / "luts"


def list_lut_presets() -> list[dict[str, Any]]:
    """Return metadata and on-disk availability for every bundled LUT preset."""
    luts_dir = get_luts_dir()
    presets: list[dict[str, Any]] = []
    for preset in LUT_PRESETS:
        filename = preset["filename"]
        if filename is None:
            available = True
        else:
            candidate = assert_within_root(luts_dir / filename, luts_dir)
            available = candidate.is_file()
        presets.append(
            {
                "id": preset["id"],
                "name": preset["name"],
                "description": preset["description"],
                "available": available,
            }
        )
    return presets


def resolve_lut_path(lut_preset: str | None) -> Path | None:
    """Resolve an allowlisted LUT preset id to its verified .cube file path."""
    if lut_preset is None:
        return None

    normalized = lut_preset.strip().lower()
    if normalized in ("", "none"):
        return None

    if normalized not in VALID_LUT_PRESETS:
        raise RequestValidationError(
            f"Unsupported LUT preset '{lut_preset}'. Expected one of: {_ORDERED_PRESET_IDS}.",
            diagnostic_detail=f"Rejected non-allowlisted LUT preset: {lut_preset!r}",
        )

    filename = _LUT_FILENAME_BY_ID.get(normalized)
    if filename is None:
        return None

    luts_dir = get_luts_dir()
    resolved = assert_within_root(luts_dir / filename, luts_dir)
    if not resolved.is_file():
        raise ResourceNotFoundError(
            f"Bundled LUT asset '{filename}' for preset '{normalized}' is missing on disk.",
            diagnostic_detail=f"Expected bundled .cube file at {resolved}",
        )
    return resolved


def escape_ffmpeg_lut_path(path: Path) -> str:
    """Convert and escape a LUT path for FFmpeg lut3d=file='...' filtergraph syntax."""
    posix_path = path.resolve().as_posix()
    return (
        posix_path.replace("\\", r"\\")
        .replace(":", r"\:")
        .replace("'", r"'\\\''")
        .replace("[", r"\[")
        .replace("]", r"\]")
    )


__all__ = [
    "LUT_PRESETS",
    "VALID_LUT_PRESETS",
    "LutPresetId",
    "escape_ffmpeg_lut_path",
    "get_luts_dir",
    "list_lut_presets",
    "resolve_lut_path",
]
