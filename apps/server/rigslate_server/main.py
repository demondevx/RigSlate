"""FastAPI application factory and ASGI entrypoint for RigSlate."""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.types import Scope

from rigslate_server import __version__
from rigslate_server.api import (
    audio,
    director,
    films,
    media_router,
    models_router,
    presets_router,
    projects_router,
    queue_router,
    shots_router,
    start_frame_router,
    system_router,
    timeline,
    ws_router,
)
from rigslate_server.api.deps import AppState
from rigslate_server.api.presets import load_presets_registry
from rigslate_server.compiler.workflow_compiler import WorkflowCompiler
from rigslate_server.config import AppConfig
from rigslate_server.db.database import Database
from rigslate_server.db.repositories import Repository
from rigslate_server.engines.base import InferenceAdapter
from rigslate_server.engines.comfyui_adapter import ComfyUIAdapter
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.errors import PathSecurityError, ResourceNotFoundError, RigSlateError
from rigslate_server.models.downloader import ModelManager
from rigslate_server.models.registry import ModelRegistry
from rigslate_server.queue.worker import RenderQueueWorker
from rigslate_server.security import SameOriginMiddleware, assert_within_root
from rigslate_server.supervisor.comfyui_supervisor import (
    ComfyUISupervisor,
    load_nodes_manifest,
    write_extra_model_paths_yaml,
)
from rigslate_server.ws_hub import EventHub

logger = logging.getLogger(__name__)
_RESERVED_FRONTEND_PREFIXES: frozenset[str] = frozenset({"api", "media", "ws"})
_RESERVED_FRONTEND_PATHS: frozenset[str] = frozenset({"docs", "openapi.json", "redoc"})

# Override stale Windows registry MIME entries so module scripts load under nosniff.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("application/wasm", ".wasm")


class _ContainedStaticFiles(StaticFiles):
    """StaticFiles mount enforcing root containment and structured JSON 404 responses."""

    def __init__(self, *, directory: Path) -> None:
        self._root_dir = directory.resolve()
        super().__init__(directory=self._root_dir, html=False, follow_symlink=False)

    def lookup_path(self, path: str) -> tuple[str, os.stat_result | None]:
        cleaned = path.lstrip("/\\")
        if not cleaned:
            return "", None
        if os.name == "nt" and ":" in cleaned:
            raise PathSecurityError(
                "Requested path escapes the configured storage root.",
                diagnostic_detail=f"Rejected drive-qualified asset path: {path!r}",
            )
        candidate = assert_within_root(self._root_dir / cleaned, self._root_dir)
        try:
            return str(candidate), candidate.stat()
        except (FileNotFoundError, NotADirectoryError):
            return "", None

    async def get_response(self, path: str, scope: Scope) -> Response:
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == 404:
                raise ResourceNotFoundError(
                    "Requested static asset was not found.",
                    diagnostic_detail=f"Static asset not found: {path}",
                ) from exc
            raise


def _is_reserved_frontend_path(full_path: str) -> bool:
    normalized = full_path.lstrip("/")
    if not normalized:
        return False
    first_segment = normalized.split("/", 1)[0].lower()
    if first_segment in _RESERVED_FRONTEND_PREFIXES:
        return True
    return normalized.rstrip("/").lower() in _RESERVED_FRONTEND_PATHS


def _register_static_frontend(application: FastAPI, static_dir: Path) -> None:
    """Mount the built production web bundle and SPA fallback onto the FastAPI app."""
    resolved_static_dir = static_dir.resolve()
    index_path = assert_within_root(resolved_static_dir / "index.html", resolved_static_dir)

    if not index_path.is_file():

        @application.get("/", include_in_schema=False)
        async def frontend_status() -> dict[str, Any]:
            return {
                "service": "rigslate",
                "version": __version__,
                "ui_built": False,
                "hint": (
                    "Run pnpm --dir apps/web build or use the Vite dev server on "
                    "http://127.0.0.1:3000."
                ),
            }

        return

    assets_dir = assert_within_root(resolved_static_dir / "assets", resolved_static_dir)
    if assets_dir.is_dir():
        application.mount(
            "/assets",
            _ContainedStaticFiles(directory=assets_dir),
            name="frontend-assets",
        )

    @application.get("/", include_in_schema=False)
    async def serve_frontend_index() -> FileResponse:
        if not await asyncio.to_thread(index_path.is_file):
            raise ResourceNotFoundError(
                "Frontend entry point was not found.",
                diagnostic_detail=f"Missing index.html at {index_path}",
            )
        return FileResponse(index_path, headers={"Cache-Control": "no-cache"})

    @application.get("/{full_path:path}", include_in_schema=False)
    async def serve_frontend_path(full_path: str) -> FileResponse:
        if _is_reserved_frontend_path(full_path):
            normalized_reserved = full_path.lstrip("/")
            raise ResourceNotFoundError(
                f"Route '/{normalized_reserved}' was not found.",
                diagnostic_detail=f"Unknown reserved route: /{normalized_reserved}",
            )

        if "\\" in full_path:
            raise PathSecurityError(
                "Requested static path contains an illegal path separator.",
                diagnostic_detail=f"Rejected backslash in static path: {full_path!r}",
            )

        if os.name == "nt" and ":" in full_path:
            raise PathSecurityError(
                "Requested static path escapes the configured storage root.",
                diagnostic_detail=f"Rejected drive-qualified static path: {full_path!r}",
            )

        candidate = await asyncio.to_thread(
            assert_within_root,
            resolved_static_dir / full_path,
            resolved_static_dir,
        )
        if await asyncio.to_thread(candidate.is_file):
            headers = (
                {"Cache-Control": "no-cache"}
                if candidate == index_path or candidate.suffix.lower() == ".html"
                else None
            )
            return FileResponse(candidate, headers=headers)

        suffix = Path(full_path).suffix.lower()
        if suffix in {"", ".html"}:
            if not await asyncio.to_thread(index_path.is_file):
                raise ResourceNotFoundError(
                    "Frontend entry point was not found.",
                    diagnostic_detail=f"Missing index.html at {index_path}",
                )
            return FileResponse(index_path, headers={"Cache-Control": "no-cache"})

        normalized_asset = full_path.lstrip("/")
        raise ResourceNotFoundError(
            f"Static asset '/{normalized_asset}' was not found.",
            diagnostic_detail=f"Missing static asset: /{normalized_asset}",
        )


def create_app(
    config: AppConfig | None = None,
    adapter: InferenceAdapter | None = None,
) -> FastAPI:
    """Build a configured RigSlate FastAPI application instance."""
    resolved_config = config if config is not None else AppConfig()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(resolved_config.ensure_directories)
        settings = await asyncio.to_thread(resolved_config.load_persisted_settings)

        db = Database(resolved_config.resolved_db_path)
        await db.initialize()
        repo = Repository(db)

        presets_cache = await asyncio.to_thread(
            load_presets_registry,
            resolved_config.registry_dir,
            custom_presets_dir=resolved_config.home_dir / "custom_presets",
        )
        model_registry = await asyncio.to_thread(
            ModelRegistry,
            resolved_config.registry_dir / "models.json",
        )
        nodes_manifest_path = resolved_config.engine_dir / "nodes_manifest.json"
        nodes_manifest: dict[str, Any] | None = (
            await asyncio.to_thread(load_nodes_manifest, nodes_manifest_path)
            if nodes_manifest_path.exists()
            else None
        )
        compiler = WorkflowCompiler(resolved_config.engine_dir / "workflows")
        hub = EventHub()
        model_manager = ModelManager(
            registry=model_registry,
            repo=repo,
            hub=hub,
            models_dir=Path(settings.models_dir),
        )

        supervisor: ComfyUISupervisor | None = None
        if adapter is not None:
            active_adapter: InferenceAdapter = adapter
        elif resolved_config.engine == "comfyui":
            await asyncio.to_thread(
                write_extra_model_paths_yaml,
                Path(settings.models_dir),
                resolved_config.home_dir / "extra_model_paths.yaml",
            )
            supervisor = ComfyUISupervisor.from_config(
                resolved_config,
                settings=settings,
            )
            await supervisor.start()
            active_adapter = ComfyUIAdapter(
                base_url=settings.engine_url,
                allow_lan=settings.allow_lan_engine,
                nodes_manifest=nodes_manifest,
            )
        else:
            active_adapter = MockEngineAdapter(
                work_dir=resolved_config.home_dir / "mock_engine",
                step_delay_sec=resolved_config.mock_step_delay_sec,
            )

        def lookup_preset(preset_id: str) -> dict[str, Any] | None:
            return presets_cache.get(preset_id)

        worker = RenderQueueWorker(
            repo=repo,
            adapter=active_adapter,
            hub=hub,
            config=resolved_config,
            preset_lookup=lookup_preset,
            compiler=compiler,
        )

        application.state.rigslate = AppState(
            config=resolved_config,
            settings=settings,
            db=db,
            repo=repo,
            adapter=active_adapter,
            hub=hub,
            worker=worker,
            presets_cache=presets_cache,
            model_registry=model_registry,
            model_manager=model_manager,
            compiler=compiler,
            supervisor=supervisor,
        )

        await worker.start()
        try:
            yield
        finally:
            await worker.stop()
            await model_manager.shutdown()
            if supervisor is not None:
                await supervisor.stop()

    application = FastAPI(
        title="RigSlate Local Control Plane",
        version=__version__,
        lifespan=lifespan,
    )

    application.add_middleware(SameOriginMiddleware)

    @application.exception_handler(RigSlateError)
    async def handle_rigslate_error(request: Request, exc: RigSlateError) -> JSONResponse:
        _ = request
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @application.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        _ = request
        logger.exception("Unhandled server exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_ERROR",
                "message": "An unexpected internal server error occurred.",
                "primary_action": "retry",
            },
            headers={
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
            },
        )

    @application.get("/api/v1/health", tags=["system"])
    async def health_check() -> dict[str, str]:
        return {"status": "ok"}

    application.include_router(system_router)
    application.include_router(models_router)
    application.include_router(presets_router)
    application.include_router(projects_router)
    application.include_router(start_frame_router)
    application.include_router(shots_router)
    application.include_router(audio.router)
    application.include_router(director.router)
    application.include_router(films.router)
    application.include_router(timeline.router)
    application.include_router(timeline.luts_router)
    application.include_router(queue_router)
    application.include_router(media_router)
    application.include_router(ws_router)

    _register_static_frontend(application, resolved_config.static_web_dir.resolve())

    return application


app = create_app()
