"""Production HTTP and WebSocket inference adapter for local ComfyUI runtimes."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import logging
import mimetypes
import os
import re
import struct
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, BinaryIO, NoReturn
from urllib.parse import urlencode, urlsplit, urlunsplit

import httpx
import websockets
import websockets.exceptions
from PIL import Image, UnidentifiedImageError

from rigslate_server.engines.base import EngineEvent, EngineHealth, OutputRef
from rigslate_server.errors import (
    EngineUnavailableError,
    NodeMissingError,
    RequestValidationError,
    ResourceNotFoundError,
)
from rigslate_server.security import validate_engine_url

logger = logging.getLogger(__name__)

__all__ = ["ComfyUIAdapter", "is_cuda_oom_message"]

_BYTES_PER_MIB = 1024 * 1024
_STREAM_CHUNK_BYTES = 256 * 1024
_WS_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
_BINARY_EVENT_PREVIEW_IMAGE = 1
_BINARY_EVENT_PREVIEW_WITH_METADATA = 4
_IMAGE_FORMAT_JPEG = 1
_IMAGE_FORMAT_PNG = 2
_JPEG_MAGIC = b"\xff\xd8"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_OUTPUT_BUCKETS: tuple[str, ...] = ("gifs", "videos", "audio", "images")
_VIDEO_BUCKETS: frozenset[str] = frozenset({"gifs", "videos"})
_AUDIO_BUCKETS: frozenset[str] = frozenset({"audio"})

_CUDA_OOM_MARKERS: tuple[str, ...] = (
    "outofmemoryerror",
    "cuda error: out of memory",
    "cuda out of memory",
    "hip out of memory",
    "hip error: out of memory",
)

_MISSING_NODE_ERROR_TYPES: frozenset[str] = frozenset(
    {
        "missing_node_type",
        "node_not_found",
        "unknown_node",
        "unknown_node_type",
        "invalid_node_type",
        "missing_node",
    }
)

_MISSING_NODE_TEXT_RE = re.compile(
    r"(?:cannot execute because node\b.*\bdoes not exist"
    r"|\bnode\b[^.\n]*\b(?:does not exist|not found|not installed"
    r"|is not registered|unknown|missing)\b"
    r"|\b(?:missing|unknown)\s+(?:node(?:\s+type)?|class_type)\b"
    r"|\bclass_type\b[^.\n]*\b(?:does not exist|not found|unknown|missing)\b)",
    re.IGNORECASE,
)


def is_cuda_oom_message(exc_type: str, exc_message: str) -> bool:
    """Return True when an engine exception type or message indicates GPU VRAM exhaustion."""
    combined = f"{exc_type} {exc_message}".lower()
    return any(marker in combined for marker in _CUDA_OOM_MARKERS)


def _derive_ws_base_url(http_base_url: str) -> str:
    parsed = urlsplit(http_base_url)
    ws_scheme = "wss" if parsed.scheme.lower() == "https" else "ws"
    return urlunsplit((ws_scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))


def _as_non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _collect_required_nodes(nodes_manifest: dict[str, Any]) -> set[str]:
    required: set[str] = set()

    raw_top_required = nodes_manifest.get("required_nodes")
    if isinstance(raw_top_required, list):
        for item in raw_top_required:
            if isinstance(item, str) and item.strip():
                required.add(item.strip())

    raw_workflows = nodes_manifest.get("workflows")
    if isinstance(raw_workflows, dict):
        for spec in raw_workflows.values():
            if not isinstance(spec, dict):
                continue
            wf_nodes = spec.get("required_nodes")
            if isinstance(wf_nodes, list):
                for item in wf_nodes:
                    if isinstance(item, str) and item.strip():
                        required.add(item.strip())

    if required:
        return required

    raw_comfy = nodes_manifest.get("comfyui")
    if isinstance(raw_comfy, dict):
        core_nodes = raw_comfy.get("core_nodes")
        if isinstance(core_nodes, list):
            for item in core_nodes:
                if isinstance(item, str) and item.strip():
                    required.add(item.strip())

    raw_custom = nodes_manifest.get("custom_nodes")
    if isinstance(raw_custom, list):
        for pack in raw_custom:
            if not isinstance(pack, dict):
                continue
            provided = pack.get("provides_nodes")
            if isinstance(provided, list):
                for item in provided:
                    if isinstance(item, str) and item.strip():
                        required.add(item.strip())

    return required


def _read_file_bytes_sync(path: Path) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")
    return path.read_bytes()


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Failed to clean up temporary output file", extra={"path": str(path)})


class _SyncBinaryWriter:
    """Thread-offloaded binary writer backed by an ExitStack for atomic output downloads."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._stack = contextlib.ExitStack()
        self._handle: BinaryIO | None = None

    def open(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self._stack.enter_context(self._path.open("wb"))

    def write(self, data: bytes) -> None:
        if self._handle is None:
            raise RuntimeError("Output writer is not open.")
        self._handle.write(data)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.flush()
        self._stack.close()
        self._handle = None


def _convert_image_bytes_to_jpeg_b64_sync(image_bytes: bytes) -> str | None:
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            out_buf = io.BytesIO()
            rgb_img.save(out_buf, format="JPEG", quality=80)
            return base64.b64encode(out_buf.getvalue()).decode("ascii")
    except (OSError, UnidentifiedImageError, ValueError):
        return None


async def _decode_binary_preview_b64(frame: bytes) -> str | None:
    """Parse ComfyUI's 8-byte big-endian binary preview frame into base64 JPEG."""
    if len(frame) <= 8:
        return None

    type_id, second_word = struct.unpack(">II", frame[:8])
    if type_id == _BINARY_EVENT_PREVIEW_IMAGE:
        image_format = second_word
        image_bytes = frame[8:]
        if not image_bytes:
            return None
        if image_format == _IMAGE_FORMAT_JPEG:
            if image_bytes.startswith(_PNG_MAGIC):
                return await asyncio.to_thread(_convert_image_bytes_to_jpeg_b64_sync, image_bytes)
            return base64.b64encode(image_bytes).decode("ascii")
        if image_format == _IMAGE_FORMAT_PNG:
            return await asyncio.to_thread(_convert_image_bytes_to_jpeg_b64_sync, image_bytes)
        if image_bytes.startswith(_JPEG_MAGIC):
            return base64.b64encode(image_bytes).decode("ascii")
        return await asyncio.to_thread(_convert_image_bytes_to_jpeg_b64_sync, image_bytes)

    # Newer ComfyUI builds may emit event type 4 with a length-prefixed JSON metadata header.
    if type_id == _BINARY_EVENT_PREVIEW_WITH_METADATA:
        meta_len = second_word
        payload_offset = 8 + meta_len
        if payload_offset >= len(frame):
            return None
        image_bytes = frame[payload_offset:]
        if image_bytes.startswith(_JPEG_MAGIC):
            return base64.b64encode(image_bytes).decode("ascii")
        return await asyncio.to_thread(_convert_image_bytes_to_jpeg_b64_sync, image_bytes)

    return None


def _output_priority(bucket: str, ref: OutputRef) -> tuple[int, int]:
    if bucket in _VIDEO_BUCKETS:
        bucket_rank = 2
    elif bucket in _AUDIO_BUCKETS:
        bucket_rank = 1
    else:
        bucket_rank = 0
    is_saved_output = 1 if ref.kind == "output" else 0
    return (bucket_rank, is_saved_output)


def _extract_output_from_node_dict(
    output_dict: dict[str, Any],
) -> tuple[OutputRef, tuple[int, int]] | None:
    best: tuple[OutputRef, tuple[int, int]] | None = None
    for bucket in _OUTPUT_BUCKETS:
        entries = output_dict.get(bucket)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw_filename = entry.get("filename")
            if not isinstance(raw_filename, str) or not raw_filename.strip():
                continue
            ref = OutputRef(
                filename=raw_filename.strip(),
                subfolder=str(entry.get("subfolder") or ""),
                kind=str(entry.get("type") or "output"),
            )
            priority = _output_priority(bucket, ref)
            if best is None or priority >= best[1]:
                best = (ref, priority)
    return best


def _extract_output_from_history(payload: dict[str, Any], prompt_id: str) -> OutputRef | None:
    entry: Any = payload.get(prompt_id)
    if not isinstance(entry, dict) and isinstance(payload.get("outputs"), dict):
        entry = payload
    if not isinstance(entry, dict):
        return None

    outputs = entry.get("outputs")
    if not isinstance(outputs, dict):
        return None

    best: tuple[OutputRef, tuple[int, int]] | None = None
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        candidate = _extract_output_from_node_dict(node_output)
        if candidate is None:
            continue
        if best is None or candidate[1] >= best[1]:
            best = candidate
    return best[0] if best is not None else None


def _collect_prompt_error_fragments(
    payload: dict[str, Any],
) -> tuple[list[str], bool]:
    fragments: list[str] = []
    missing_node = False

    raw_error = payload.get("error")
    if isinstance(raw_error, dict):
        err_type = str(raw_error.get("type") or "").strip()
        err_msg = str(raw_error.get("message") or "").strip()
        err_details = str(raw_error.get("details") or "").strip()
        if err_type.lower() in _MISSING_NODE_ERROR_TYPES:
            missing_node = True
        combined = " ".join(part for part in (err_type, err_msg, err_details) if part)
        if _MISSING_NODE_TEXT_RE.search(combined) is not None:
            missing_node = True
        summary = err_msg or err_type
        if err_details:
            summary = f"{summary} ({err_details})" if summary else err_details
        if summary:
            fragments.append(summary)
    elif isinstance(raw_error, str) and raw_error.strip():
        err_text = raw_error.strip()
        if _MISSING_NODE_TEXT_RE.search(err_text) is not None:
            missing_node = True
        fragments.append(err_text)

    raw_node_errors = payload.get("node_errors")
    if isinstance(raw_node_errors, dict):
        for node_id, node_info in raw_node_errors.items():
            if isinstance(node_info, str) and node_info.strip():
                if _MISSING_NODE_TEXT_RE.search(node_info) is not None:
                    missing_node = True
                fragments.append(f"Node {node_id}: {node_info.strip()}")
                continue
            if not isinstance(node_info, dict):
                continue

            class_type = str(node_info.get("class_type") or "").strip()
            node_label = f"Node {node_id} ({class_type})" if class_type else f"Node {node_id}"
            errors_list = node_info.get("errors")
            if isinstance(errors_list, list) and errors_list:
                for item in errors_list:
                    if isinstance(item, dict):
                        item_type = str(item.get("type") or "").strip()
                        item_msg = str(item.get("message") or "").strip()
                        item_details = str(item.get("details") or "").strip()
                        if item_type.lower() in _MISSING_NODE_ERROR_TYPES:
                            missing_node = True
                        combined = " ".join(
                            part for part in (item_type, item_msg, item_details) if part
                        )
                        if _MISSING_NODE_TEXT_RE.search(combined) is not None:
                            missing_node = True
                        detail_text = item_msg or item_type or "validation error"
                        if item_details:
                            detail_text = f"{detail_text}: {item_details}"
                        fragments.append(f"{node_label}: {detail_text}")
                    elif isinstance(item, str) and item.strip():
                        if _MISSING_NODE_TEXT_RE.search(item) is not None:
                            missing_node = True
                        fragments.append(f"{node_label}: {item.strip()}")
            else:
                fragments.append(f"{node_label}: validation failed")

    return fragments, missing_node


def _raise_for_prompt_rejection(
    status_code: int,
    payload: dict[str, Any] | None,
    raw_text: str,
) -> NoReturn:
    fragments: list[str] = []
    missing_node = False
    if payload is not None:
        fragments, missing_node = _collect_prompt_error_fragments(payload)

    detail = "; ".join(fragments) if fragments else raw_text.strip()
    diagnostic = (
        json.dumps(payload, sort_keys=True) if payload is not None else raw_text.strip() or None
    )

    if missing_node:
        message = (
            f"ComfyUI is missing required custom nodes: {detail}"
            if detail
            else "ComfyUI rejected the workflow because a required node type is not installed."
        )
        raise NodeMissingError(message, diagnostic_detail=diagnostic)

    if status_code >= 500 and not fragments:
        raise EngineUnavailableError(
            f"ComfyUI /prompt failed with HTTP {status_code}.",
            diagnostic_detail=diagnostic,
        )

    message = (
        f"ComfyUI rejected workflow prompt: {detail}"
        if detail
        else f"ComfyUI rejected workflow prompt (HTTP {status_code})."
    )
    raise RequestValidationError(message, diagnostic_detail=diagnostic)


def _format_execution_error_message(exc_type: str, exc_message: str) -> str:
    clean_type = exc_type.strip()
    clean_message = exc_message.strip()
    if clean_type and clean_message:
        if clean_message.lower().startswith(clean_type.lower()):
            return clean_message
        return f"{clean_type}: {clean_message}"
    if clean_message:
        return clean_message
    if clean_type:
        return clean_type
    return "ComfyUI execution failed."


class ComfyUIAdapter:
    """Loopback HTTP/WebSocket bridge conforming to the InferenceAdapter protocol."""

    engine_id: str = "comfyui"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8188",
        allow_lan: bool = False,
        timeout_sec: float = 30.0,
        ws_inactivity_timeout_sec: float = 600.0,
        nodes_manifest: dict[str, Any] | None = None,
    ) -> None:
        self.base_url: str = validate_engine_url(base_url, allow_lan=allow_lan)
        self.ws_base_url: str = _derive_ws_base_url(self.base_url)
        self.allow_lan: bool = allow_lan
        self.timeout_sec: float = timeout_sec
        self.ws_inactivity_timeout_sec: float = max(1.0, float(ws_inactivity_timeout_sec))
        self._nodes_manifest: dict[str, Any] | None = nodes_manifest
        self._object_info: dict[str, Any] | None = None
        self._prompt_client_ids: dict[str, str] = {}

    def _http_client(self) -> httpx.AsyncClient:
        # Disable environment proxies so loopback traffic never routes through an external proxy.
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_sec,
            trust_env=False,
        )

    async def get_object_info(self, *, refresh: bool = False) -> dict[str, Any]:
        """Fetch and cache ComfyUI's /object_info node registry."""
        if not refresh and self._object_info is not None:
            return self._object_info

        try:
            async with self._http_client() as client:
                response = await client.get("/object_info")
                response.raise_for_status()
                parsed = response.json()
        except httpx.RequestError as exc:
            raise EngineUnavailableError(
                f"Unable to reach ComfyUI /object_info at {self.base_url}.",
                diagnostic_detail=str(exc),
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise EngineUnavailableError(
                f"ComfyUI /object_info returned HTTP {exc.response.status_code}.",
                diagnostic_detail=exc.response.text or str(exc),
            ) from exc
        except ValueError as exc:
            raise EngineUnavailableError(
                "ComfyUI /object_info returned malformed JSON.",
                diagnostic_detail=str(exc),
            ) from exc

        if not isinstance(parsed, dict):
            raise EngineUnavailableError(
                "ComfyUI /object_info returned an unexpected payload type.",
                diagnostic_detail=f"Expected dict, got {type(parsed).__name__}.",
            )

        self._object_info = parsed
        return self._object_info

    async def health(self) -> EngineHealth:
        """Query /system_stats and optionally diff cached /object_info against nodes_manifest."""
        try:
            async with self._http_client() as client:
                response = await client.get("/system_stats")
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError, OSError):
            self._object_info = None
            return EngineHealth(
                engine_id=self.engine_id,
                connected=False,
                url=self.base_url,
            )

        vram_total_mb = 0
        vram_used_mb = 0
        if isinstance(payload, dict):
            devices = payload.get("devices")
            if isinstance(devices, list) and devices and isinstance(devices[0], dict):
                device = devices[0]
                vram_total_bytes = _as_non_negative_int(device.get("vram_total"))
                vram_free_bytes = _as_non_negative_int(device.get("vram_free"))
                vram_total_mb = vram_total_bytes // _BYTES_PER_MIB
                vram_free_mb = vram_free_bytes // _BYTES_PER_MIB
                vram_used_mb = max(0, vram_total_mb - vram_free_mb)

        missing_nodes: list[str] = []
        if self._nodes_manifest is not None:
            required_nodes = _collect_required_nodes(self._nodes_manifest)
            if required_nodes:
                try:
                    object_info = await self.get_object_info()
                    available_nodes = set(object_info.keys())
                    missing_nodes = sorted(required_nodes - available_nodes)
                except EngineUnavailableError:
                    logger.warning(
                        "Failed to validate custom nodes via /object_info during health check",
                        extra={"url": self.base_url},
                    )

        return EngineHealth(
            engine_id=self.engine_id,
            connected=True,
            url=self.base_url,
            vram_used_mb=vram_used_mb,
            vram_total_mb=vram_total_mb,
            missing_nodes=missing_nodes,
        )

    async def upload_image(self, path: Path) -> str:
        """Upload a start frame to ComfyUI's input directory via POST /upload/image."""
        source = Path(path)
        image_bytes = await asyncio.to_thread(_read_file_bytes_sync, source)
        content_type = mimetypes.guess_type(source.name)[0] or "application/octet-stream"

        try:
            async with self._http_client() as client:
                response = await client.post(
                    "/upload/image",
                    files={"image": (source.name, image_bytes, content_type)},
                    data={"type": "input", "overwrite": "true"},
                )
                response.raise_for_status()
                payload = response.json()
        except httpx.RequestError as exc:
            raise EngineUnavailableError(
                f"Failed to connect to ComfyUI at {self.base_url} while uploading image.",
                diagnostic_detail=str(exc),
            ) from exc
        except httpx.HTTPStatusError as exc:
            if 400 <= exc.response.status_code < 500:
                raise RequestValidationError(
                    f"ComfyUI rejected image upload '{source.name}' "
                    f"(HTTP {exc.response.status_code}).",
                    diagnostic_detail=exc.response.text or str(exc),
                ) from exc
            raise EngineUnavailableError(
                f"ComfyUI returned HTTP {exc.response.status_code} during image upload.",
                diagnostic_detail=exc.response.text or str(exc),
            ) from exc
        except ValueError as exc:
            raise EngineUnavailableError(
                "ComfyUI /upload/image returned malformed JSON.",
                diagnostic_detail=str(exc),
            ) from exc

        if not isinstance(payload, dict):
            raise EngineUnavailableError(
                "ComfyUI /upload/image returned an unexpected response.",
                diagnostic_detail=f"Expected dict, got {type(payload).__name__}.",
            )

        raw_name = payload.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise EngineUnavailableError(
                "ComfyUI /upload/image response omitted the uploaded filename.",
                diagnostic_detail=json.dumps(payload, sort_keys=True),
            )

        name = raw_name.strip()
        raw_subfolder = payload.get("subfolder")
        if isinstance(raw_subfolder, str):
            subfolder = raw_subfolder.replace("\\", "/").strip("/")
            if subfolder:
                return f"{subfolder}/{name}"
        return name

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        """Strip top-level '_' metadata keys and submit an executable graph to POST /prompt."""
        # Top-level metadata keys like _meta break ComfyUI prompt graph validation.
        clean_graph = {key: value for key, value in graph.items() if not str(key).startswith("_")}
        if not clean_graph:
            raise RequestValidationError("Workflow graph contains no executable nodes.")

        try:
            async with self._http_client() as client:
                response = await client.post(
                    "/prompt",
                    json={"prompt": clean_graph, "client_id": client_id},
                )
        except httpx.RequestError as exc:
            raise EngineUnavailableError(
                f"Failed to submit workflow prompt to ComfyUI at {self.base_url}.",
                diagnostic_detail=str(exc),
            ) from exc

        parsed: dict[str, Any] | None = None
        try:
            raw_json = response.json()
            if isinstance(raw_json, dict):
                parsed = raw_json
        except ValueError:
            parsed = None

        if response.status_code >= 400:
            _raise_for_prompt_rejection(response.status_code, parsed, response.text)

        if parsed is None:
            raise EngineUnavailableError(
                "ComfyUI /prompt returned malformed JSON.",
                diagnostic_detail=response.text or None,
            )

        node_errors = parsed.get("node_errors")
        if isinstance(node_errors, dict) and node_errors:
            _raise_for_prompt_rejection(response.status_code, parsed, response.text)

        raw_prompt_id = parsed.get("prompt_id")
        if not isinstance(raw_prompt_id, str) or not raw_prompt_id.strip():
            if parsed.get("error"):
                _raise_for_prompt_rejection(response.status_code, parsed, response.text)
            raise EngineUnavailableError(
                "ComfyUI /prompt response did not contain a valid prompt_id.",
                diagnostic_detail=json.dumps(parsed, sort_keys=True),
            )

        prompt_id = raw_prompt_id.strip()
        self._prompt_client_ids[prompt_id] = client_id
        return prompt_id

    async def _fetch_history_output(self, prompt_id: str) -> OutputRef | None:
        try:
            async with self._http_client() as client:
                response = await client.get(f"/history/{prompt_id}")
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError, OSError):
            logger.warning(
                "Failed to fetch ComfyUI execution history for prompt",
                extra={"prompt_id": prompt_id, "url": self.base_url},
            )
            return None

        if not isinstance(payload, dict):
            return None
        return _extract_output_from_history(payload, prompt_id)

    async def stream_events(self, prompt_id: str) -> AsyncIterator[EngineEvent]:
        """Stream typed progress, preview, completion, and error events over ComfyUI WS."""
        client_id = self._prompt_client_ids.get(prompt_id) or f"rigslate-{prompt_id}"
        ws_url = f"{self.ws_base_url}/ws?{urlencode({'clientId': client_id})}"

        active_node: str | None = None
        last_step = 0
        total_steps = 0
        collected_output: OutputRef | None = None
        collected_priority: tuple[int, int] = (-1, -1)
        ws_timed_out = False

        try:
            try:
                async with websockets.connect(
                    ws_url,
                    open_timeout=self.timeout_sec,
                    max_size=_WS_MAX_MESSAGE_BYTES,
                ) as ws:
                    # Fast GPUs or cached runs can complete before the WebSocket attaches;
                    # check /history immediately so stream_events never blocks indefinitely.
                    already_finished = await self._fetch_history_output(prompt_id)
                    if already_finished is not None:
                        yield EngineEvent(
                            kind="completed",
                            stage="completed",
                            step=last_step,
                            total_steps=total_steps,
                            output_ref=already_finished,
                        )
                        return

                    try:
                        ws_iter = ws.__aiter__()
                        while True:
                            try:
                                raw_message = await asyncio.wait_for(
                                    ws_iter.__anext__(),
                                    timeout=self.ws_inactivity_timeout_sec,
                                )
                            except StopAsyncIteration:
                                break
                            except TimeoutError:
                                ws_timed_out = True
                                logger.warning(
                                    "ComfyUI WebSocket inactivity timeout exceeded",
                                    extra={
                                        "prompt_id": prompt_id,
                                        "active_node": active_node,
                                        "timeout_sec": self.ws_inactivity_timeout_sec,
                                    },
                                )
                                break
                            if isinstance(raw_message, (bytes, bytearray, memoryview)):
                                preview_b64 = await _decode_binary_preview_b64(bytes(raw_message))
                                if preview_b64 is not None:
                                    yield EngineEvent(
                                        kind="preview",
                                        stage="sampling",
                                        step=last_step,
                                        total_steps=total_steps,
                                        preview_jpeg_b64=preview_b64,
                                    )
                                continue

                            try:
                                payload = json.loads(raw_message)
                            except json.JSONDecodeError:
                                logger.debug(
                                    "Skipping non-JSON ComfyUI WebSocket text frame",
                                    extra={"prompt_id": prompt_id},
                                )
                                continue

                            if not isinstance(payload, dict):
                                continue

                            msg_type = payload.get("type")
                            raw_data = payload.get("data")
                            data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
                            msg_prompt_id = data.get("prompt_id")

                            if msg_type == "execution_start":
                                if msg_prompt_id is not None and msg_prompt_id != prompt_id:
                                    continue
                                yield EngineEvent(
                                    kind="stage",
                                    stage="loading_model",
                                    step=0,
                                    total_steps=total_steps,
                                )
                            elif msg_type == "executing":
                                node = data.get("node")
                                if node is None:
                                    # Initial idle frames send node=None without a prompt_id.
                                    if msg_prompt_id == prompt_id:
                                        if collected_output is None:
                                            collected_output = await self._fetch_history_output(
                                                prompt_id
                                            )
                                        yield EngineEvent(
                                            kind="completed",
                                            stage="completed",
                                            step=last_step,
                                            total_steps=total_steps,
                                            output_ref=collected_output,
                                        )
                                        return
                                    continue
                                if msg_prompt_id is not None and msg_prompt_id != prompt_id:
                                    continue
                                active_node = str(node)
                            elif msg_type == "execution_success":
                                if msg_prompt_id == prompt_id:
                                    if collected_output is None:
                                        collected_output = await self._fetch_history_output(
                                            prompt_id
                                        )
                                    yield EngineEvent(
                                        kind="completed",
                                        stage="completed",
                                        step=last_step,
                                        total_steps=total_steps,
                                        output_ref=collected_output,
                                    )
                                    return
                            elif msg_type == "progress":
                                if msg_prompt_id is not None and msg_prompt_id != prompt_id:
                                    continue
                                step_val = _as_non_negative_int(data.get("value"))
                                max_val = _as_non_negative_int(data.get("max"))
                                last_step = step_val
                                total_steps = max(total_steps, max_val)
                                yield EngineEvent(
                                    kind="progress",
                                    stage="sampling",
                                    step=step_val,
                                    total_steps=max_val,
                                )
                            elif msg_type == "executed":
                                if msg_prompt_id != prompt_id:
                                    continue
                                raw_output = data.get("output")
                                if isinstance(raw_output, dict):
                                    extracted = _extract_output_from_node_dict(raw_output)
                                    if extracted is not None and extracted[1] >= collected_priority:
                                        collected_output, collected_priority = extracted
                            elif msg_type == "execution_interrupted":
                                if msg_prompt_id is not None and msg_prompt_id != prompt_id:
                                    continue
                                yield EngineEvent(
                                    kind="error",
                                    stage="sampling",
                                    step=last_step,
                                    total_steps=total_steps,
                                    error_code="CANCELLED",
                                    error_message="Render interrupted.",
                                )
                                return
                            elif msg_type == "execution_error":
                                if msg_prompt_id is not None and msg_prompt_id != prompt_id:
                                    continue
                                exc_type = str(data.get("exception_type") or "")
                                exc_message = str(data.get("exception_message") or "")
                                error_message = _format_execution_error_message(
                                    exc_type, exc_message
                                )
                                error_code = (
                                    "CUDA_OOM"
                                    if is_cuda_oom_message(exc_type, exc_message)
                                    else "ENGINE_EXECUTION_ERROR"
                                )
                                yield EngineEvent(
                                    kind="error",
                                    stage="sampling",
                                    step=last_step,
                                    total_steps=total_steps,
                                    error_code=error_code,
                                    error_message=error_message,
                                )
                                return
                            elif msg_type == "status":
                                raw_status = data.get("status")
                                status_dict = raw_status if isinstance(raw_status, dict) else data
                                raw_exec_info = status_dict.get("exec_info")
                                if isinstance(raw_exec_info, dict):
                                    queue_remaining = raw_exec_info.get("queue_remaining")
                                    if (
                                        isinstance(queue_remaining, int)
                                        and not isinstance(queue_remaining, bool)
                                        and queue_remaining == 0
                                    ):
                                        finished_output = (
                                            collected_output
                                            or await self._fetch_history_output(prompt_id)
                                        )
                                        if finished_output is not None:
                                            yield EngineEvent(
                                                kind="completed",
                                                stage="completed",
                                                step=last_step,
                                                total_steps=total_steps,
                                                output_ref=finished_output,
                                            )
                                            return
                    except websockets.exceptions.ConnectionClosed:
                        logger.warning(
                            "ComfyUI WebSocket closed before terminal event",
                            extra={"prompt_id": prompt_id, "active_node": active_node},
                        )
            except (
                OSError,
                TimeoutError,
                websockets.exceptions.WebSocketException,
            ) as exc:
                raise EngineUnavailableError(
                    f"Failed to open ComfyUI WebSocket at {self.ws_base_url}/ws.",
                    diagnostic_detail=str(exc),
                ) from exc

            # Recover completion if the WebSocket disconnected right after execution finished.
            fallback_output = collected_output or await self._fetch_history_output(prompt_id)
            if fallback_output is not None:
                yield EngineEvent(
                    kind="completed",
                    stage="completed",
                    step=last_step,
                    total_steps=total_steps,
                    output_ref=fallback_output,
                )
                return

            yield EngineEvent(
                kind="error",
                stage="sampling",
                step=last_step,
                total_steps=total_steps,
                error_code="ENGINE_TIMEOUT" if ws_timed_out else "ENGINE_DISCONNECTED",
                error_message=(
                    "ComfyUI execution timed out after "
                    f"{int(self.ws_inactivity_timeout_sec)}s of inactivity."
                    if ws_timed_out
                    else "ComfyUI WebSocket closed before execution completed."
                ),
            )
        finally:
            self._prompt_client_ids.pop(prompt_id, None)

    async def interrupt(self) -> None:
        """Request immediate cancellation of the active ComfyUI execution via POST /interrupt."""
        try:
            async with self._http_client() as client:
                response = await client.post("/interrupt")
                response.raise_for_status()
        except httpx.RequestError as exc:
            raise EngineUnavailableError(
                f"Failed to send interrupt request to ComfyUI at {self.base_url}.",
                diagnostic_detail=str(exc),
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise EngineUnavailableError(
                f"ComfyUI /interrupt returned HTTP {exc.response.status_code}.",
                diagnostic_detail=exc.response.text or str(exc),
            ) from exc

    async def free_memory(self, unload_models: bool = True) -> None:
        """Flush ComfyUI execution cache and optionally unload models via POST /free."""
        try:
            async with self._http_client() as client:
                response = await client.post(
                    "/free",
                    json={"unload_models": unload_models, "free_memory": True},
                )
                response.raise_for_status()
        except httpx.RequestError as exc:
            raise EngineUnavailableError(
                f"Failed to send /free memory request to ComfyUI at {self.base_url}.",
                diagnostic_detail=str(exc),
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise EngineUnavailableError(
                f"ComfyUI /free returned HTTP {exc.response.status_code}.",
                diagnostic_detail=exc.response.text or str(exc),
            ) from exc

    async def fetch_output(self, ref: OutputRef, dest: Path) -> Path:
        """Stream an output artifact from GET /view into <dest>.tmp and replace atomically."""
        dest_path = Path(dest)
        tmp_path = dest_path.with_name(f"{dest_path.name}.tmp")
        params = {
            "filename": ref.filename,
            "subfolder": ref.subfolder,
            "type": ref.kind,
        }

        replaced = False
        try:
            async with (
                self._http_client() as client,
                client.stream("GET", "/view", params=params) as response,
            ):
                if response.status_code == 404:
                    raise ResourceNotFoundError(
                        f"ComfyUI output artifact '{ref.filename}' was not found.",
                        diagnostic_detail=f"GET /view params={params}",
                    )
                response.raise_for_status()

                writer = _SyncBinaryWriter(tmp_path)
                await asyncio.to_thread(writer.open)
                try:
                    async for chunk in response.aiter_bytes(chunk_size=_STREAM_CHUNK_BYTES):
                        if chunk:
                            await asyncio.to_thread(writer.write, chunk)
                finally:
                    await asyncio.to_thread(writer.close)

            await asyncio.to_thread(os.replace, tmp_path, dest_path)
            replaced = True
            return dest_path
        except httpx.RequestError as exc:
            raise EngineUnavailableError(
                f"Failed to download output '{ref.filename}' from ComfyUI at {self.base_url}.",
                diagnostic_detail=str(exc),
            ) from exc
        except httpx.HTTPStatusError as exc:
            if 400 <= exc.response.status_code < 500:
                raise RequestValidationError(
                    f"ComfyUI rejected /view request for '{ref.filename}' "
                    f"(HTTP {exc.response.status_code}).",
                    diagnostic_detail=str(exc),
                ) from exc
            raise EngineUnavailableError(
                f"ComfyUI /view returned HTTP {exc.response.status_code} for '{ref.filename}'.",
                diagnostic_detail=str(exc),
            ) from exc
        finally:
            if not replaced:
                await asyncio.to_thread(_unlink_quietly, tmp_path)
