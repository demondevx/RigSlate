"""FastAPI API routers for the RigSlate local control plane."""

from rigslate_server.api.media import router as media_router
from rigslate_server.api.models import router as models_router
from rigslate_server.api.presets import router as presets_router
from rigslate_server.api.projects import router as projects_router
from rigslate_server.api.queue import router as queue_router
from rigslate_server.api.shots import router as shots_router
from rigslate_server.api.start_frame import router as start_frame_router
from rigslate_server.api.system import router as system_router
from rigslate_server.api.timeline import router as timeline_router
from rigslate_server.api.ws import router as ws_router

__all__ = [
    "media_router",
    "models_router",
    "presets_router",
    "projects_router",
    "queue_router",
    "shots_router",
    "start_frame_router",
    "system_router",
    "timeline_router",
    "ws_router",
]
