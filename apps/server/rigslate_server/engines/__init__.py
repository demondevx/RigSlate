"""Inference engine adapter abstractions and implementations."""

from rigslate_server.engines.base import (
    EngineEvent,
    EngineHealth,
    InferenceAdapter,
    OutputRef,
)
from rigslate_server.engines.comfyui_adapter import ComfyUIAdapter, is_cuda_oom_message
from rigslate_server.engines.mock_adapter import MockEngineAdapter

__all__ = [
    "ComfyUIAdapter",
    "EngineEvent",
    "EngineHealth",
    "InferenceAdapter",
    "MockEngineAdapter",
    "OutputRef",
    "is_cuda_oom_message",
]
