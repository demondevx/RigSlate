#!/usr/bin/env python3
"""Build a self-contained Windows All-in-One Release ZIP for RigSlate.

Collects clean repository files via ``git ls-files`` plus the prebuilt Studio
web bundle under ``apps/web/dist/`` so end users can extract a single archive
and double-click ``Start-RigSlate.bat`` without Node.js or pnpm installed.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
import zipfile
from collections.abc import Sequence
from pathlib import Path

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIRNAME = "dist-release"
SERVER_PYPROJECT_REL = Path("apps") / "server" / "pyproject.toml"
WEB_DIST_REL_DIR = Path("apps") / "web" / "dist"
WEB_DIST_INDEX_REL = "apps/web/dist/index.html"
WEB_DIST_ASSETS_PREFIX = "apps/web/dist/assets/"

# Fixed deterministic ZIP timestamp (2026-01-01 00:00:00 UTC) for reproducible archives.
FIXED_ZIP_DATE_TIME = (2026, 1, 1, 0, 0, 0)
ZIP_UNIX_SYSTEM = 3
ZIP_FILE_MODE_REGULAR = 0o100644
ZIP_FILE_MODE_EXECUTABLE = 0o100755

VERSION_PATTERN = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._+-]*$")

# Strict public release hygiene exclusions (matched case-insensitively across path segments).
ALLOWED_DOT_SEGMENTS: frozenset[str] = frozenset(
    {
        ".gitignore",
        ".gitattributes",
        ".github",
        ".editorconfig",
        ".npmrc",
        ".python-version",
    }
)
EXCLUDED_PATH_SEGMENTS: frozenset[str] = frozenset(
    {
        "documentation",
        "node_modules",
        "__pycache__",
        "test-results",
        "playwright-report",
        "dist-release",
    }
)
EXCLUDED_SEGMENT_PREFIXES: tuple[str, ...] = (".env",)
EXCLUDED_FILENAME_GLOBS: tuple[str, ...] = (
    "*.db*",
    "*.sqlite*",
)


class ReleaseBundleError(RuntimeError):
    """Raised when release bundle validation or packaging fails."""


def normalize_version(raw_version: str) -> str:
    """Normalize and validate a release version string."""
    cleaned = raw_version.strip()
    if len(cleaned) >= 2 and cleaned[0] in {"v", "V"} and cleaned[1].isdigit():
        cleaned = cleaned[1:]
    if not cleaned or ".." in cleaned or not VERSION_PATTERN.fullmatch(cleaned):
        raise ReleaseBundleError(
            f"Invalid version '{raw_version}'. Expected a semver-like string such as '0.2.0'."
        )
    return cleaned


def read_project_version(repo_root: Path) -> str:
    """Read the RigSlate version from ``apps/server/pyproject.toml``."""
    pyproject_path = repo_root / SERVER_PYPROJECT_REL
    if not pyproject_path.is_file():
        raise ReleaseBundleError(
            f"Version metadata file not found: {pyproject_path}. "
            "Pass --version explicitly or run from the RigSlate repository root."
        )
    try:
        with pyproject_path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ReleaseBundleError(f"Failed to parse {pyproject_path}: {exc}") from exc

    project_section = data.get("project")
    raw_version = project_section.get("version") if isinstance(project_section, dict) else None
    if not isinstance(raw_version, str) or not raw_version.strip():
        raise ReleaseBundleError(
            f"Missing [project].version in {pyproject_path}."
        )
    return normalize_version(raw_version)


def normalize_rel_posix(raw_path: str) -> str:
    """Normalize a repository-relative path to clean POSIX form."""
    posix = raw_path.replace("\\", "/").strip()
    while posix.startswith("./"):
        posix = posix[2:]
    posix = posix.lstrip("/")
    if not posix:
        raise ReleaseBundleError("Encountered empty relative path while collecting bundle files.")
    parts = [part for part in posix.split("/") if part]
    if any(part in {".", ".."} or ":" in part for part in parts):
        raise ReleaseBundleError(f"Refusing unsafe relative path: {raw_path!r}")
    return "/".join(parts)


def is_excluded_path(rel_posix: str) -> bool:
    """Return True if ``rel_posix`` violates public release hygiene exclusions."""
    parts = [part for part in rel_posix.replace("\\", "/").split("/") if part]
    if not parts:
        return True
    for part in parts:
        lower = part.lower()
        if lower.startswith(".") and lower not in ALLOWED_DOT_SEGMENTS:
            return True
        if lower in EXCLUDED_PATH_SEGMENTS:
            return True
        if any(lower.startswith(prefix) for prefix in EXCLUDED_SEGMENT_PREFIXES):
            return True
        if any(fnmatch.fnmatch(lower, pattern) for pattern in EXCLUDED_FILENAME_GLOBS):
            return True
    return False


def collect_git_tracked_files(repo_root: Path) -> list[str]:
    """Return normalized POSIX paths of tracked files reported by ``git ls-files``."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "-z"],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ReleaseBundleError(
            "git was not found on PATH. Install Git and run from a clean Git checkout."
        ) from exc

    if completed.returncode != 0:
        stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
        raise ReleaseBundleError(
            f"git ls-files failed in {repo_root} (exit {completed.returncode}): {stderr_text}"
        )

    raw_output = completed.stdout.decode("utf-8", errors="strict")
    return [normalize_rel_posix(entry) for entry in raw_output.split("\0") if entry]


def collect_web_dist_files(repo_root: Path) -> tuple[list[str], set[str]]:
    """Validate and collect every built file under ``apps/web/dist/``."""
    resolved_root = repo_root.resolve()
    dist_dir = repo_root / WEB_DIST_REL_DIR
    index_html = dist_dir / "index.html"
    assets_dir = dist_dir / "assets"

    build_hint = (
        "Build the Studio frontend first with: "
        "pnpm --dir apps/web install && pnpm --dir apps/web build"
    )
    if not index_html.is_file() or index_html.stat().st_size == 0:
        raise ReleaseBundleError(
            f"Prebuilt Studio web UI entry point is missing or empty: {index_html}. {build_hint}"
        )
    if not assets_dir.is_dir():
        raise ReleaseBundleError(
            f"Prebuilt Studio web UI assets directory is missing: {assets_dir}. {build_hint}"
        )

    included: list[str] = []
    excluded: set[str] = set()
    for path in sorted(dist_dir.rglob("*")):
        if not path.is_file():
            continue
        resolved_file = path.resolve()
        if not resolved_file.is_relative_to(resolved_root):
            raise ReleaseBundleError(
                f"Refusing file outside repository root in apps/web/dist: {path}"
            )
        rel_posix = normalize_rel_posix(path.relative_to(repo_root).as_posix())
        if is_excluded_path(rel_posix):
            excluded.add(rel_posix)
            continue
        included.append(rel_posix)

    if WEB_DIST_INDEX_REL not in included:
        raise ReleaseBundleError(
            f"Prebuilt Studio web UI entry point was not collected: {index_html}. {build_hint}"
        )
    has_built_asset = any(path.startswith(WEB_DIST_ASSETS_PREFIX) for path in included)
    if not has_built_asset:
        raise ReleaseBundleError(
            f"No built frontend asset files found under {assets_dir}. {build_hint}"
        )

    return sorted(set(included)), excluded


def collect_bundle_entries(
    repo_root: Path,
    bundle_path: Path | None = None,
) -> tuple[list[tuple[str, Path]], list[str], int]:
    """Collect deduplicated, sorted, hygiene-filtered ``(rel_posix, abs_path)`` entries."""
    resolved_root = repo_root.resolve()
    resolved_bundle = bundle_path.resolve() if bundle_path is not None else None

    web_dist_rels, excluded_paths = collect_web_dist_files(repo_root)
    tracked_rels = collect_git_tracked_files(repo_root)

    entries_by_rel: dict[str, Path] = {}
    for rel_posix in [*tracked_rels, *web_dist_rels]:
        if is_excluded_path(rel_posix):
            excluded_paths.add(rel_posix)
            continue
        abs_path = repo_root / Path(*rel_posix.split("/"))
        if not abs_path.is_file():
            continue
        resolved_file = abs_path.resolve()
        if not resolved_file.is_relative_to(resolved_root):
            raise ReleaseBundleError(
                f"Refusing file that resolves outside repository root: {rel_posix}"
            )
        if resolved_bundle is not None and resolved_file == resolved_bundle:
            continue
        entries_by_rel[rel_posix] = abs_path

    if not entries_by_rel:
        raise ReleaseBundleError("No eligible repository files were collected for the release ZIP.")

    sorted_entries = sorted(entries_by_rel.items(), key=lambda item: item[0])
    return sorted_entries, web_dist_rels, len(excluded_paths)


def compute_file_sha256(file_path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of ``file_path``."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_release_zip(
    entries: Sequence[tuple[str, Path]],
    bundle_path: Path,
    root_folder: str,
) -> tuple[int, str]:
    """Write a deterministic ``ZIP_DEFLATED`` archive atomically and return ``(size, sha256)``."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bundle_path.with_name(f".{bundle_path.name}.tmp")
    try:
        with zipfile.ZipFile(
            tmp_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as archive:
            for rel_posix, abs_path in entries:
                arcname = f"{root_folder}/{rel_posix}"
                info = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_DATE_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = ZIP_UNIX_SYSTEM
                file_mode = (
                    ZIP_FILE_MODE_EXECUTABLE
                    if rel_posix.endswith(".sh")
                    else ZIP_FILE_MODE_REGULAR
                )
                info.external_attr = file_mode << 16
                archive.writestr(info, abs_path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)

        size_bytes = tmp_path.stat().st_size
        sha256_hex = compute_file_sha256(tmp_path)
        os.replace(tmp_path, bundle_path)
        return size_bytes, sha256_hex
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_release_bundle(
    *,
    repo_root: Path,
    output_dir: Path | None = None,
    version: str | None = None,
    dry_run: bool = False,
) -> dict[str, object]:
    """Validate inputs, collect clean release entries, and optionally write the release ZIP."""
    resolved_root = repo_root.resolve()
    resolved_version = (
        normalize_version(version)
        if version is not None
        else read_project_version(resolved_root)
    )
    resolved_output_dir = (
        output_dir.resolve()
        if output_dir is not None
        else (resolved_root / DEFAULT_OUTPUT_DIRNAME)
    )
    bundle_filename = f"rigslate-v{resolved_version}-windows-all-in-one.zip"
    bundle_path = resolved_output_dir / bundle_filename
    root_folder = f"RigSlate-v{resolved_version}"

    entries, web_dist_rels, excluded_count = collect_bundle_entries(
        resolved_root,
        bundle_path=bundle_path,
    )
    uncompressed_size_bytes = sum(abs_path.stat().st_size for _, abs_path in entries)

    size_bytes: int | None = None
    sha256_hex: str | None = None
    if not dry_run:
        size_bytes, sha256_hex = write_release_zip(entries, bundle_path, root_folder)

    return {
        "bundle_path": str(bundle_path),
        "version": resolved_version,
        "root_folder": root_folder,
        "file_count": len(entries),
        "web_dist_file_count": len(web_dist_rels),
        "uncompressed_size_bytes": uncompressed_size_bytes,
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
        "includes_prebuilt_web_dist": True,
        "dry_run": dry_run,
        "excluded_count": excluded_count,
        "web_dist_files": web_dist_rels,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the release bundle builder."""
    parser = argparse.ArgumentParser(
        description=(
            "Build a self-contained Windows All-in-One Release ZIP for RigSlate "
            "including prebuilt apps/web/dist/ assets."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for the release ZIP (default: <repo_root>/dist-release).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Override release version (default: read from apps/server/pyproject.toml).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Path to the RigSlate repository root (default: auto-detected).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all prerequisites and print the JSON manifest summary without writing disk.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for building the RigSlate Windows All-in-One Release ZIP."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = build_release_bundle(
            repo_root=args.repo_root,
            output_dir=args.output_dir,
            version=args.version,
            dry_run=args.dry_run,
        )
    except ReleaseBundleError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
