"""Abstract inference adapter protocol and structured engine event models."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class EngineHealth(BaseModel):
    """Health and VRAM telemetry reported by an inference engine adapter."""

    engine_id: str
    connected: bool
    url: str
    vram_used_mb: int = 0
    vram_total_mb: int = 0
    missing_nodes: list[str] = Field(default_factory=list)


class OutputRef(BaseModel):
    """Reference to an artifact produced by an inference engine run."""

    filename: str
    subfolder: str = ""
    kind: str = "output"
    local_path: str | None = None


class EngineEvent(BaseModel):
    """Typed progress, preview, completion, or error event from an engine run."""

    kind: Literal["stage", "progress", "preview", "completed", "error"]
    stage: str = ""
    step: int = 0
    total_steps: int = 0
    preview_jpeg_b64: str | None = None
    output_ref: OutputRef | None = None
    error_code: str | None = None
    error_message: str | None = None
    peak_vram_mb: int | None = None


@runtime_checkable
class InferenceAdapter(Protocol):
    """Protocol implemented by every local or mock inference runtime bridge."""

    engine_id: str

    async def health(self) -> EngineHealth: ...

    async def upload_image(self, path: Path) -> str: ...

    async def submit(self, graph: dict[str, Any], client_id: str) -> str: ...

    def stream_events(self, prompt_id: str) -> AsyncIterator[EngineEvent]: ...

    async def interrupt(self) -> None: ...

    async def free_memory(self, unload_models: bool = True) -> None: ...

    async def fetch_output(self, ref: OutputRef, dest: Path) -> Path: ...
