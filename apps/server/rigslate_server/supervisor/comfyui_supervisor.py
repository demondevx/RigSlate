"""ComfyUI process supervisor, extra_model_paths writer, and node validator.

Maintains strict MIT vs GPL-3.0 process isolation: ComfyUI code is never
imported or vendored. All interaction occurs via subprocess invocation of an
external ComfyUI installation and loopback HTTP endpoints (/system_stats and
/object_info).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shlex
import sys
import time
from collections.abc import Sequence
from io import BufferedWriter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import yaml

from rigslate_server.config import AppConfig, PersistedSettings
from rigslate_server.errors import EngineUnavailableError, NodeMissingError
from rigslate_server.security import validate_engine_url

logger = logging.getLogger(__name__)

DEFAULT_LOG_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_LOG_BACKUP_COUNT = 3
DEFAULT_COMFYUI_PORT = 8188
DEFAULT_STARTUP_TIMEOUT_SEC = 30.0
DEFAULT_POLL_INTERVAL_SEC = 0.5
DEFAULT_STOP_TIMEOUT_SEC = 5.0


def write_extra_model_paths_yaml(models_dir: Path, dest_path: Path) -> Path:
    """Atomically write ComfyUI extra_model_paths.yaml pointing to models_dir."""
    resolved_models_dir = Path(models_dir).expanduser().resolve(strict=False)
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, dict[str, str]] = {
        "rigslate": {
            "base_path": str(resolved_models_dir),
            "checkpoints": "checkpoints\ndiffusion_models",
            "diffusion_models": "diffusion_models",
            "unet": "diffusion_models",
            "loras": "loras",
            "vae": "vae",
            "text_encoders": "text_encoders",
            "clip": "text_encoders",
            "clip_vision": "clip_vision",
            "upscale_models": "upscale_models",
            "latent_upscale_models": "latent_upscale_models",
            "mmaudio": "mmaudio",
            "frame_interpolation": "frame_interpolation",
            "audio_encoders": "audio_encoders",
        }
    }

    serialized = yaml.safe_dump(payload, sort_keys=False)
    tmp_path = target.with_name(f"{target.name}.tmp")
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_nodes_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load and validate the pinned ComfyUI and custom nodes manifest JSON."""
    raw_text = Path(manifest_path).read_text(encoding="utf-8")
    parsed: Any = json.loads(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Nodes manifest at {manifest_path} must contain a JSON object.")
    return dict(parsed)


def validate_object_info(
    object_info: dict[str, Any],
    manifest: dict[str, Any],
    *,
    workflow_name: str | None = None,
) -> list[str]:
    """Return a sorted list of required node classes absent from /object_info."""
    available_nodes = {str(name) for name in object_info}
    required_nodes: set[str] = set()

    if workflow_name is not None:
        workflows = manifest.get("workflows")
        if not isinstance(workflows, dict):
            raise KeyError(f"Workflow '{workflow_name}' not found in nodes manifest.")
        workflow_entry: Any = workflows.get(workflow_name)
        if workflow_entry is None and not workflow_name.endswith(".json"):
            workflow_entry = workflows.get(f"{workflow_name}.json")
        if not isinstance(workflow_entry, dict):
            raise KeyError(f"Workflow '{workflow_name}' not found in nodes manifest.")
        raw_required = workflow_entry.get("required_nodes", [])
        if isinstance(raw_required, list):
            for node in raw_required:
                if isinstance(node, str) and node:
                    required_nodes.add(node)
    else:
        comfyui_section = manifest.get("comfyui")
        if isinstance(comfyui_section, dict):
            raw_core = comfyui_section.get("core_nodes", [])
            if isinstance(raw_core, list):
                for node in raw_core:
                    if isinstance(node, str) and node:
                        required_nodes.add(node)

        custom_nodes = manifest.get("custom_nodes", [])
        if isinstance(custom_nodes, list):
            for entry in custom_nodes:
                if not isinstance(entry, dict):
                    continue
                provides = entry.get("provides_nodes", [])
                if isinstance(provides, list):
                    for node in provides:
                        if isinstance(node, str) and node:
                            required_nodes.add(node)

    return sorted(node for node in required_nodes if node not in available_nodes)


def build_missing_nodes_install_command(
    missing_nodes: list[str],
    manifest: dict[str, Any],
) -> str:
    """Build plain git clone / git checkout commands for missing custom nodes."""
    cleaned_missing = sorted({node.strip() for node in missing_nodes if node and node.strip()})
    if not cleaned_missing:
        return ""

    uncovered: set[str] = set(cleaned_missing)
    commands: list[str] = []

    custom_nodes = manifest.get("custom_nodes", [])
    if isinstance(custom_nodes, list):
        for entry in custom_nodes:
            if not isinstance(entry, dict):
                continue
            provides = entry.get("provides_nodes", [])
            if not isinstance(provides, list):
                continue
            provided_set = {node for node in provides if isinstance(node, str) and node}
            matched = uncovered & provided_set
            if not matched:
                continue

            uncovered -= matched
            repo_url = str(entry.get("repo_url") or "").strip()
            commit = str(entry.get("commit") or "").strip()
            pack_name = str(entry.get("name") or entry.get("id") or "custom_node").strip()
            install_subdir = str(entry.get("install_subdir") or f"custom_nodes/{pack_name}").strip()
            requirements_file = str(entry.get("requirements_file") or "").strip()

            if not repo_url:
                continue

            cmd_parts = [f"git clone {shlex.quote(repo_url)} {shlex.quote(install_subdir)}"]
            subshell_steps: list[str] = []
            if commit:
                subshell_steps.append(f"git checkout {shlex.quote(commit)}")
            if requirements_file:
                subshell_steps.append(f"pip install -r {shlex.quote(requirements_file)}")
            if subshell_steps:
                joined_steps = " && ".join(subshell_steps)
                cmd_parts.append(f"(cd {shlex.quote(install_subdir)} && {joined_steps})")
            commands.append(" && ".join(cmd_parts))

    comfyui_section = manifest.get("comfyui")
    if uncovered and isinstance(comfyui_section, dict):
        raw_core = comfyui_section.get("core_nodes", [])
        core_set = {node for node in raw_core if isinstance(node, str) and node}
        matched_core = uncovered & core_set
        if matched_core:
            uncovered -= matched_core
            core_repo = str(comfyui_section.get("repo_url") or "").strip()
            core_commit = str(comfyui_section.get("commit") or "").strip()
            if core_repo and core_commit:
                commands.append(
                    f"git clone {shlex.quote(core_repo)} ComfyUI && "
                    f"(cd ComfyUI && git checkout {shlex.quote(core_commit)})"
                )
            elif core_commit:
                commands.append(f"git fetch && git checkout {shlex.quote(core_commit)}")

    if uncovered:
        remaining = ", ".join(sorted(uncovered))
        if commands:
            commands.append(f"# Unmapped ComfyUI nodes: {remaining}")
        else:
            commands.append(f"Install missing ComfyUI nodes: {remaining}")

    return "\n".join(commands)


def assert_workflow_nodes_available(
    object_info: dict[str, Any],
    manifest: dict[str, Any],
    workflow_name: str,
) -> None:
    """Raise NodeMissingError with install commands if required nodes are missing."""
    missing = validate_object_info(object_info, manifest, workflow_name=workflow_name)
    if not missing:
        return

    install_command = build_missing_nodes_install_command(missing, manifest)
    if len(missing) == 1:
        message = f"ComfyUI is missing required node '{missing[0]}' for workflow '{workflow_name}'."
    else:
        joined = ", ".join(missing)
        message = (
            f"ComfyUI is missing {len(missing)} required nodes for workflow "
            f"'{workflow_name}': {joined}."
        )
    raise NodeMissingError(
        message,
        diagnostic_detail=install_command or None,
    )


def rotate_log_if_needed(
    log_path: Path,
    *,
    max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
) -> bool:
    """Rotate log_path when its size meets or exceeds max_bytes."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    if backup_count < 0:
        raise ValueError("backup_count must be non-negative.")

    target = Path(log_path)
    if not target.exists():
        return False

    try:
        current_size = target.stat().st_size
    except OSError:
        return False

    if current_size < max_bytes:
        return False

    if backup_count == 0:
        target.unlink(missing_ok=True)
        return True

    for index in range(backup_count, 1, -1):
        older = target.with_name(f"{target.name}.{index - 1}")
        newer = target.with_name(f"{target.name}.{index}")
        if older.exists():
            os.replace(older, newer)

    first_backup = target.with_name(f"{target.name}.1")
    os.replace(target, first_backup)
    return True


def _resolve_python_executable(
    comfyui_dir: Path,
    python_executable: str | Path | None,
) -> str:
    if python_executable is not None:
        return str(python_executable)

    candidates = (
        comfyui_dir / ".venv" / "Scripts" / "python.exe",
        comfyui_dir / ".venv" / "bin" / "python",
        comfyui_dir / "venv" / "Scripts" / "python.exe",
        comfyui_dir / "venv" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _extract_port(engine_url: str) -> int:
    parsed = urlsplit(engine_url)
    if parsed.port is not None:
        return parsed.port
    if parsed.scheme.lower() == "https":
        return 443
    return DEFAULT_COMFYUI_PORT


class ComfyUISupervisor:
    """Supervises a managed local ComfyUI process or attaches to an external one."""

    def __init__(
        self,
        models_dir: Path,
        logs_dir: Path,
        *,
        engine_url: str = "http://127.0.0.1:8188",
        managed: bool = False,
        comfyui_dir: Path | None = None,
        python_executable: str | Path | None = None,
        extra_model_paths_file: Path | None = None,
        nodes_manifest_path: Path | None = None,
        allow_lan_engine: bool = False,
        startup_timeout_sec: float = DEFAULT_STARTUP_TIMEOUT_SEC,
        poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
        stop_timeout_sec: float = DEFAULT_STOP_TIMEOUT_SEC,
        log_max_bytes: int = DEFAULT_LOG_MAX_BYTES,
        log_backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
        extra_args: Sequence[str] = (),
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.models_dir = Path(models_dir).expanduser()
        self.logs_dir = Path(logs_dir).expanduser()
        self.managed = managed
        # Managed child processes bind strictly to loopback regardless of LAN attach flags.
        self.engine_url = validate_engine_url(
            engine_url,
            allow_lan=False if managed else allow_lan_engine,
        )
        self.port = _extract_port(self.engine_url)
        self.comfyui_dir = (
            Path(comfyui_dir).expanduser()
            if comfyui_dir is not None
            else Path.home() / ".rigslate" / "engine" / "ComfyUI"
        )
        self._python_executable_override = python_executable
        self.extra_model_paths_path = (
            Path(extra_model_paths_file).expanduser()
            if extra_model_paths_file is not None
            else self.logs_dir.parent / "extra_model_paths.yaml"
        )
        self.nodes_manifest_path = (
            Path(nodes_manifest_path).expanduser() if nodes_manifest_path is not None else None
        )
        self.log_path = self.logs_dir / "engine.log"
        self.startup_timeout_sec = startup_timeout_sec
        self.poll_interval_sec = poll_interval_sec
        self.stop_timeout_sec = stop_timeout_sec
        self.log_max_bytes = log_max_bytes
        self.log_backup_count = log_backup_count
        self.extra_args = tuple(extra_args)
        self._http_client = http_client

        self._process: asyncio.subprocess.Process | None = None
        self._log_file: BufferedWriter | None = None
        self._external_reachable: bool = False

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        *,
        settings: PersistedSettings | None = None,
    ) -> ComfyUISupervisor:
        """Build a supervisor from RigSlate runtime config and persisted settings."""
        models_dir = (
            Path(settings.models_dir) if settings is not None else config.resolved_models_dir
        )
        engine_url = settings.engine_url if settings is not None else config.engine_url
        managed = settings.managed_engine if settings is not None else config.managed_engine
        allow_lan = settings.allow_lan_engine if settings is not None else False
        return cls(
            models_dir=models_dir,
            logs_dir=config.resolved_logs_dir,
            engine_url=engine_url,
            managed=managed,
            comfyui_dir=config.home_dir / "engine" / "ComfyUI",
            extra_model_paths_file=config.home_dir / "extra_model_paths.yaml",
            nodes_manifest_path=config.engine_dir / "nodes_manifest.json",
            allow_lan_engine=allow_lan,
        )

    @property
    def is_running(self) -> bool:
        """Return True when a managed ComfyUI child process is currently alive."""
        return self._process is not None and self._process.returncode is None

    @property
    def external_reachable(self) -> bool:
        """Return whether the last external attach health probe succeeded."""
        return self._external_reachable

    @property
    def resolved_python_executable(self) -> str:
        """Return the Python executable used to launch managed ComfyUI."""
        return _resolve_python_executable(self.comfyui_dir, self._python_executable_override)

    def _open_log_handle_sync(self) -> BufferedWriter:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        rotate_log_if_needed(
            self.log_path,
            max_bytes=self.log_max_bytes,
            backup_count=self.log_backup_count,
        )
        return self.log_path.open("ab")

    def _close_log_handle(self) -> None:
        handle = self._log_file
        self._log_file = None
        if handle is not None:
            with contextlib.suppress(OSError):
                handle.flush()
            with contextlib.suppress(OSError):
                handle.close()

    async def _get_json(self, path: str, *, timeout_sec: float) -> dict[str, Any]:
        url = f"{self.engine_url}{path}"
        if self._http_client is not None:
            response = await self._http_client.get(url, timeout=timeout_sec)
        else:
            async with httpx.AsyncClient(timeout=timeout_sec, trust_env=False) as client:
                response = await client.get(url)
        response.raise_for_status()
        payload: Any = response.json()
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object from {path}, got {type(payload).__name__}.")
        return dict(payload)

    async def fetch_system_stats(self, *, timeout_sec: float = 2.0) -> dict[str, Any] | None:
        """Query ComfyUI /system_stats and return parsed JSON or None if unreachable."""
        try:
            return await self._get_json("/system_stats", timeout_sec=timeout_sec)
        except (httpx.HTTPError, ValueError):
            return None

    async def fetch_object_info(self, *, timeout_sec: float = 10.0) -> dict[str, Any]:
        """Query ComfyUI /object_info or raise EngineUnavailableError."""
        try:
            return await self._get_json("/object_info", timeout_sec=timeout_sec)
        except (httpx.HTTPError, ValueError) as exc:
            raise EngineUnavailableError(
                f"Local inference engine on {self.engine_url} is not responding.",
                diagnostic_detail=f"GET /object_info failed: {exc}",
            ) from exc

    async def validate_nodes(
        self,
        *,
        workflow_name: str | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> list[str]:
        """Query /object_info and return sorted missing node classes."""
        resolved_manifest = manifest
        if resolved_manifest is None:
            if self.nodes_manifest_path is None:
                raise ValueError("Either manifest or nodes_manifest_path must be configured.")
            resolved_manifest = await asyncio.to_thread(
                load_nodes_manifest,
                self.nodes_manifest_path,
            )
        object_info = await self.fetch_object_info()
        return validate_object_info(object_info, resolved_manifest, workflow_name=workflow_name)

    async def assert_workflow_ready(
        self,
        workflow_name: str,
        *,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        """Verify required nodes for workflow_name exist on the ComfyUI instance."""
        resolved_manifest = manifest
        if resolved_manifest is None:
            if self.nodes_manifest_path is None:
                raise ValueError("Either manifest or nodes_manifest_path must be configured.")
            resolved_manifest = await asyncio.to_thread(
                load_nodes_manifest,
                self.nodes_manifest_path,
            )
        object_info = await self.fetch_object_info()
        assert_workflow_nodes_available(object_info, resolved_manifest, workflow_name)

    async def start(self) -> None:
        """Write model path config and start managed ComfyUI or probe external engine."""
        await asyncio.to_thread(self.logs_dir.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(
            write_extra_model_paths_yaml,
            self.models_dir,
            self.extra_model_paths_path,
        )

        if not self.managed:
            stats = await self.fetch_system_stats()
            self._external_reachable = stats is not None
            if self._external_reachable:
                logger.info(
                    "Attached to external ComfyUI instance",
                    extra={"engine_url": self.engine_url},
                )
            else:
                logger.warning(
                    "External ComfyUI instance did not answer /system_stats",
                    extra={"engine_url": self.engine_url},
                )
            return

        if self.is_running:
            return

        main_py = self.comfyui_dir / "main.py"
        if not await asyncio.to_thread(main_py.is_file):
            logger.warning(
                "Managed ComfyUI entrypoint not found; skipping process launch",
                extra={"comfyui_dir": str(self.comfyui_dir), "main_py": str(main_py)},
            )
            return

        python_bin = await asyncio.to_thread(
            _resolve_python_executable,
            self.comfyui_dir,
            self._python_executable_override,
        )
        cmd = [
            python_bin,
            str(main_py),
            "--listen",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--extra-model-paths-config",
            str(self.extra_model_paths_path),
            *self.extra_args,
        ]

        log_handle = await asyncio.to_thread(self._open_log_handle_sync)
        self._log_file = log_handle
        try:
            self._process = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self.comfyui_dir),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log_handle,
                stderr=asyncio.subprocess.STDOUT,
            )
        except OSError as exc:
            self._close_log_handle()
            raise EngineUnavailableError(
                f"Failed to launch managed ComfyUI process at {self.comfyui_dir}.",
                diagnostic_detail=str(exc),
            ) from exc

        try:
            await self._wait_until_healthy()
        except BaseException:
            await self.stop()
            raise

    async def _wait_until_healthy(self) -> None:
        deadline = time.monotonic() + max(0.0, self.startup_timeout_sec)
        while True:
            proc = self._process
            if proc is None or proc.returncode is not None:
                exit_code = proc.returncode if proc is not None else None
                log_tail = await asyncio.to_thread(self.tail_logs, 40)
                detail = (
                    f"ComfyUI process exited with code {exit_code}.\n{log_tail}".strip()
                    if log_tail
                    else f"ComfyUI process exited with code {exit_code}."
                )
                raise EngineUnavailableError(
                    f"Managed ComfyUI process exited before becoming ready on {self.engine_url}.",
                    diagnostic_detail=detail,
                )

            stats = await self.fetch_system_stats()
            if stats is not None:
                logger.info(
                    "Managed ComfyUI process is ready",
                    extra={"engine_url": self.engine_url, "pid": proc.pid},
                )
                return

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                log_tail = await asyncio.to_thread(self.tail_logs, 40)
                detail = (
                    f"Timed out after {self.startup_timeout_sec:.1f}s waiting for "
                    f"/system_stats.\n{log_tail}".strip()
                    if log_tail
                    else (
                        f"Timed out after {self.startup_timeout_sec:.1f}s waiting for "
                        "/system_stats."
                    )
                )
                raise EngineUnavailableError(
                    f"Local inference engine on {self.engine_url} did not respond in time.",
                    diagnostic_detail=detail,
                )

            await asyncio.sleep(min(self.poll_interval_sec, remaining))

    async def stop(self) -> None:
        """Terminate managed ComfyUI cleanly, escalating to kill after timeout."""
        self._external_reachable = False
        proc = self._process
        self._process = None
        try:
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=self.stop_timeout_sec)
                except TimeoutError:
                    logger.warning(
                        "Managed ComfyUI did not exit after terminate; sending kill",
                        extra={"pid": proc.pid, "timeout_sec": self.stop_timeout_sec},
                    )
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(proc.wait(), timeout=self.stop_timeout_sec)
        finally:
            self._close_log_handle()

    async def restart(self) -> bool:
        """Restart the managed ComfyUI process; returns False in external attach mode."""
        if not self.managed:
            stats = await self.fetch_system_stats()
            self._external_reachable = stats is not None
            return False

        await self.stop()
        await self.start()
        return self.is_running

    def tail_logs(self, lines: int = 80) -> str:
        """Return up to the last `lines` lines from engine.log."""
        if lines <= 0:
            return ""
        if self._log_file is not None:
            with contextlib.suppress(OSError):
                self._log_file.flush()
        if not self.log_path.exists():
            return ""

        try:
            with self.log_path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                remaining = handle.tell()
                if remaining == 0:
                    return ""
                chunk_size = 8192
                chunks: list[bytes] = []
                newline_count = 0
                while remaining > 0 and newline_count <= lines:
                    read_size = min(chunk_size, remaining)
                    remaining -= read_size
                    handle.seek(remaining)
                    data = handle.read(read_size)
                    chunks.append(data)
                    newline_count += data.count(b"\n")
            raw = b"".join(reversed(chunks)).decode("utf-8", errors="replace")
        except OSError:
            return ""

        all_lines = raw.splitlines()
        return "\n".join(all_lines[-lines:])
