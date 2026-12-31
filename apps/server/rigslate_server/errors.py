"""Typed domain exceptions mapped to deterministic HTTP and UI error responses."""

from __future__ import annotations

from typing import Any


class RigSlateError(Exception):
    """Base domain exception with structured client-safe error metadata."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"
    primary_action: str = "Retry Operation"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
        primary_action: str | None = None,
        suggested_fallback: dict[str, Any] | None = None,
        diagnostic_detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        if primary_action is not None:
            self.primary_action = primary_action
        self.suggested_fallback = suggested_fallback
        self.diagnostic_detail = diagnostic_detail

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error_code": self.error_code,
            "message": self.message,
            "primary_action": self.primary_action,
        }
        if self.suggested_fallback is not None:
            payload["suggested_fallback"] = self.suggested_fallback
        if self.diagnostic_detail is not None:
            payload["diagnostic_detail"] = self.diagnostic_detail
        return payload


class EngineUnavailableError(RigSlateError):
    status_code = 503
    error_code = "ENGINE_DISCONNECTED"
    primary_action = "Restart Local Engine"


class CudaOutOfMemoryError(RigSlateError):
    status_code = 507
    error_code = "CUDA_OOM"
    primary_action = "Retry at 480p (Low-VRAM Tier)"


class ModelMissingError(RigSlateError):
    status_code = 409
    error_code = "MODEL_MISSING"
    primary_action = "Download Now"


class NodeMissingError(RigSlateError):
    status_code = 424
    error_code = "NODE_MISSING"
    primary_action = "Copy Install Command"


class DiskLowError(RigSlateError):
    status_code = 507
    error_code = "DISK_LOW"
    primary_action = "Open Storage Settings"


class ModelIntegrityError(RigSlateError):
    status_code = 422
    error_code = "CHECKSUM_MISMATCH"
    primary_action = "Retry Download"


class InvalidPresetError(RigSlateError):
    status_code = 400
    error_code = "INVALID_PRESET"
    primary_action = "Inspect Preset Manifest"


class ResourceNotFoundError(RigSlateError):
    status_code = 404
    error_code = "NOT_FOUND"
    primary_action = "Reload Project"


class ResourceOwnershipError(RigSlateError):
    status_code = 403
    error_code = "OWNERSHIP_MISMATCH"
    primary_action = "Reload Project"


class PathSecurityError(RigSlateError):
    status_code = 400
    error_code = "INVALID_PATH"
    primary_action = "Select Valid Local Path"


class ConflictError(RigSlateError):
    status_code = 409
    error_code = "CONFLICT"
    primary_action = "Wait for Active Job"


class RequestValidationError(RigSlateError):
    status_code = 400
    error_code = "VALIDATION_ERROR"
    primary_action = "Check Input Values"


class AudioSynthesisError(RigSlateError):
    status_code = 502
    error_code = "AUDIO_SYNTHESIS_FAILED"
    primary_action = "Retry Audio Pass"
