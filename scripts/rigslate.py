#!/usr/bin/env python3
"""Cross-platform launcher for the RigSlate CLI."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_server_on_path() -> None:
    server_dir = Path(__file__).resolve().parent.parent / "apps" / "server"
    server_dir_str = str(server_dir)
    if server_dir.is_dir() and server_dir_str not in sys.path:
        sys.path.insert(0, server_dir_str)


def main() -> int:
    """Delegate execution to rigslate_server.cli.main."""
    _ensure_server_on_path()
    from rigslate_server.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
