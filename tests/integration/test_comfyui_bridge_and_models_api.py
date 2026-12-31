"""Integration tests for ComfyUI bridge, node validation, models API, and exports."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import io
import re
import socket
import struct
import time
import zipfile
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket
from fastapi.responses import Response
from PIL import Image
from rigslate_server.config import AppConfig
from rigslate_server.engines.base import EngineEvent, OutputRef
from rigslate_server.engines.comfyui_adapter import ComfyUIAdapter
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.errors import NodeMissingError, ResourceNotFoundError
from rigslate_server.hardware.profiler import TierExecutionProfile
from rigslate_server.main import create_app
from rigslate_server.models.registry import (
    DiskUsageBreakdownOut,
    ModelStatusOut,
    StarterPackSummary,
)
from rigslate_server.supervisor.comfyui_supervisor import (
    ComfyUISupervisor,
    assert_workflow_nodes_available,
    load_nodes_manifest,
    validate_object_info,
    write_extra_model_paths_yaml,
)
from starlette.websockets import WebSocketDisconnect

TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})
_SHA256_LOWER_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_PNG_FRAME_NAME_RE = re.compile(r"^frame_\d{5}\.png$")


def _make_jpeg_bytes(
    width: int = 64,
    height: int = 36,
    color: tuple[int, int, int] = (188, 92, 44),
) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _decode_image_bytes(raw: bytes) -> tuple[str | None, tuple[int, int], str]:
    with Image.open(io.BytesIO(raw)) as img:
        img.load()
        return img.format, img.size, img.mode


def _inspect_png_sequence_zip(zip_bytes: bytes) -> tuple[list[str], list[tuple[int, int]]]:
    sizes: list[tuple[int, int]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r") as archive:
        bad_member = archive.testzip()
        assert bad_member is None, f"Corrupt zip entry detected: {bad_member}"
        names = archive.namelist()
        assert len(names) > 0, "PNG sequence archive must contain at least one frame"
        for name in names:
            assert _PNG_FRAME_NAME_RE.fullmatch(name) is not None, f"Unexpected member: {name}"
            frame_bytes = archive.read(name)
            fmt, size, mode = _decode_image_bytes(frame_bytes)
            assert fmt == "PNG"
            assert mode == "RGB"
            assert size[0] > 0 and size[1] > 0
            sizes.append(size)
    return names, sizes


def _build_full_object_info(manifest: dict[str, Any]) -> dict[str, Any]:
    nodes: dict[str, Any] = {}
    comfyui_section = manifest.get("comfyui", {})
    for node_name in comfyui_section.get("core_nodes", []):
        nodes[str(node_name)] = {"input": {"required": {}}}
    for pack in manifest.get("custom_nodes", []):
        for node_name in pack.get("provides_nodes", []):
            nodes[str(node_name)] = {"input": {"required": {}}}
    for spec in manifest.get("workflows", {}).values():
        for node_name in spec.get("required_nodes", []):
            nodes.setdefault(str(node_name), {"input": {"required": {}}})
    return nodes


class _SignalingServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.started_event = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.started_event.set()


@dataclass
class _FakeComfyUIState:
    object_info: dict[str, Any]
    preview_jpeg_bytes: bytes
    output_payload: bytes
    vram_total_bytes: int = 12288 * 1024 * 1024
    vram_free_bytes: int = 8192 * 1024 * 1024
    output_filename: str = "rigslate_take_00001.mp4"
    output_subfolder: str = "renders"
    next_scenario: str = "success"
    prompt_counter: int = 0
    uploaded_images: dict[str, bytes] = field(default_factory=dict)
    upload_metadata: dict[str, dict[str, str]] = field(default_factory=dict)
    submitted_prompts: list[dict[str, Any]] = field(default_factory=list)
    prompt_scenarios: dict[str, str] = field(default_factory=dict)
    completed_prompts: set[str] = field(default_factory=set)
    history_request_counts: dict[str, int] = field(default_factory=dict)
    history_request_events: dict[tuple[str, int], asyncio.Event] = field(default_factory=dict)
    client_prompt_queues: dict[str, deque[str]] = field(default_factory=dict)
    ws_client_ids: list[str] = field(default_factory=list)
    view_requests: list[dict[str, str]] = field(default_factory=list)
    interrupt_calls: int = 0
    free_requests: list[dict[str, Any]] = field(default_factory=list)

    def history_event(self, prompt_id: str, call_number: int) -> asyncio.Event:
        key = (prompt_id, call_number)
        event = self.history_request_events.get(key)
        if event is None:
            event = asyncio.Event()
            self.history_request_events[key] = event
            if self.history_request_counts.get(prompt_id, 0) >= call_number:
                event.set()
        return event


def _create_fake_comfyui_app(state: _FakeComfyUIState) -> FastAPI:
    fake_app = FastAPI(title="Fake ComfyUI Loopback")

    @fake_app.get("/system_stats")
    async def system_stats() -> dict[str, Any]:
        return {
            "system": {
                "os": "nt",
                "ram_total": 32 * 1024**3,
                "ram_free": 18 * 1024**3,
            },
            "devices": [
                {
                    "name": "cuda:0 NVIDIA GeForce RTX 4070 Ti : cudaMallocAsync",
                    "type": "cuda",
                    "index": 0,
                    "vram_total": state.vram_total_bytes,
                    "vram_free": state.vram_free_bytes,
                }
            ],
        }

    @fake_app.get("/object_info")
    async def object_info() -> dict[str, Any]:
        return state.object_info

    @fake_app.post("/upload/image")
    async def upload_image(
        image: UploadFile = File(...),
        type: str = Form("input"),
        overwrite: str = Form("true"),
    ) -> dict[str, str]:
        filename = image.filename or "upload.png"
        payload = await image.read()
        state.uploaded_images[filename] = payload
        state.upload_metadata[filename] = {
            "type": type,
            "overwrite": overwrite,
            "content_type": image.content_type or "",
        }
        return {"name": filename, "subfolder": "", "type": type}

    @fake_app.post("/prompt")
    async def submit_prompt(body: dict[str, Any]) -> dict[str, Any]:
        state.prompt_counter += 1
        prompt_id = f"fake-prompt-{state.prompt_counter:04d}"
        client_id = str(body.get("client_id") or "")
        graph = body.get("prompt")
        assert isinstance(graph, dict)

        state.submitted_prompts.append(
            {
                "prompt_id": prompt_id,
                "client_id": client_id,
                "prompt": graph,
            }
        )
        state.prompt_scenarios[prompt_id] = state.next_scenario
        if state.next_scenario == "already_completed":
            state.completed_prompts.add(prompt_id)
        state.client_prompt_queues.setdefault(client_id, deque()).append(prompt_id)
        return {"prompt_id": prompt_id, "number": state.prompt_counter, "node_errors": {}}

    @fake_app.get("/history/{prompt_id}")
    async def history(prompt_id: str) -> dict[str, Any]:
        call_num = state.history_request_counts.get(prompt_id, 0) + 1
        state.history_request_counts[prompt_id] = call_num
        is_completed = prompt_id in state.completed_prompts
        for (tracked_id, threshold), event in list(state.history_request_events.items()):
            if tracked_id == prompt_id and call_num >= threshold:
                event.set()
        if not is_completed:
            return {}
        return {
            prompt_id: {
                "outputs": {
                    "13": {
                        "gifs": [
                            {
                                "filename": state.output_filename,
                                "subfolder": state.output_subfolder,
                                "type": "output",
                            }
                        ]
                    }
                }
            }
        }

    @fake_app.get("/view")
    async def view_output(
        filename: str = Query(...),
        subfolder: str = Query(""),
        type: str = Query("output"),
    ) -> Response:
        state.view_requests.append({"filename": filename, "subfolder": subfolder, "type": type})
        if (
            filename == state.output_filename
            and subfolder == state.output_subfolder
            and type == "output"
        ):
            return Response(content=state.output_payload, media_type="video/mp4")
        raise HTTPException(status_code=404, detail="Output artifact not found")

    @fake_app.post("/interrupt")
    async def interrupt() -> dict[str, bool]:
        state.interrupt_calls += 1
        return {"interrupted": True}

    @fake_app.post("/free")
    async def free_memory(body: dict[str, Any]) -> dict[str, bool]:
        state.free_requests.append(dict(body))
        return {"freed": True}

    @fake_app.websocket("/ws")
    async def ws_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        client_id = websocket.query_params.get("clientId", "")
        state.ws_client_ids.append(client_id)

        queue = state.client_prompt_queues.get(client_id)
        if not queue:
            await websocket.close()
            return

        prompt_id = queue.popleft()
        scenario = state.prompt_scenarios.get(prompt_id, "success")

        if scenario == "already_completed":
            # Keep the socket open without emitting frames so stream_events must finish
            # via the immediate /history/{prompt_id} lookup.
            pass
        elif scenario == "status_queue_empty":
            # Synchronize on the adapter's initial pre-stream /history check before emitting
            # an idle status frame, then mark history ready before the final queue_remaining=0.
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(2.0):
                    await state.history_event(prompt_id, 1).wait()
            await websocket.send_json(
                {"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 0}}}}
            )
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(2.0):
                    await state.history_event(prompt_id, 2).wait()
            await websocket.send_json(
                {"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 1}}}}
            )
            await websocket.send_json({"type": "execution_start", "data": {"prompt_id": prompt_id}})
            await websocket.send_json(
                {"type": "progress", "data": {"prompt_id": prompt_id, "value": 1, "max": 2}}
            )
            state.completed_prompts.add(prompt_id)
            await websocket.send_json(
                {"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 0}}}}
            )
        else:
            # Wait for the adapter's initial pre-WS /history probe so normal streaming tests
            # never race ahead of the initial lookup.
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(2.0):
                    await state.history_event(prompt_id, 1).wait()

            # Initial idle frame without prompt_id and foreign prompt progress must be ignored.
            await websocket.send_json({"type": "executing", "data": {"node": None}})
            await websocket.send_json(
                {
                    "type": "progress",
                    "data": {"prompt_id": "unrelated-prompt", "value": 99, "max": 99},
                }
            )
            await websocket.send_json({"type": "execution_start", "data": {"prompt_id": prompt_id}})
            await websocket.send_json(
                {"type": "executing", "data": {"node": "11", "prompt_id": prompt_id}}
            )
            await websocket.send_json(
                {"type": "progress", "data": {"prompt_id": prompt_id, "value": 1, "max": 4}}
            )

            if scenario == "cuda_oom":
                await websocket.send_json(
                    {
                        "type": "execution_error",
                        "data": {
                            "prompt_id": prompt_id,
                            "node_id": "11",
                            "node_type": "KSampler",
                            "exception_type": "torch.cuda.OutOfMemoryError",
                            "exception_message": (
                                "CUDA out of memory. Tried to allocate 1.25 GiB on device 0."
                            ),
                        },
                    }
                )
            else:
                binary_preview = struct.pack(">II", 1, 1) + state.preview_jpeg_bytes
                await websocket.send_bytes(binary_preview)
                await websocket.send_json(
                    {"type": "progress", "data": {"prompt_id": prompt_id, "value": 2, "max": 4}}
                )
                await websocket.send_json(
                    {"type": "progress", "data": {"prompt_id": prompt_id, "value": 4, "max": 4}}
                )
                state.completed_prompts.add(prompt_id)
                await websocket.send_json(
                    {
                        "type": "executed",
                        "data": {
                            "prompt_id": prompt_id,
                            "node": "13",
                            "output": {
                                "gifs": [
                                    {
                                        "filename": state.output_filename,
                                        "subfolder": state.output_subfolder,
                                        "type": "output",
                                    }
                                ]
                            },
                        },
                    }
                )
                await websocket.send_json(
                    {"type": "executing", "data": {"node": None, "prompt_id": prompt_id}}
                )

        with contextlib.suppress(WebSocketDisconnect, TimeoutError, RuntimeError):
            async with asyncio.timeout(2.0):
                while True:
                    message = await websocket.receive()
                    if message.get("type") == "websocket.disconnect":
                        break

    return fake_app


@contextlib.asynccontextmanager
async def _run_ephemeral_fake_comfyui(
    state: _FakeComfyUIState,
) -> AsyncIterator[str]:
    fake_app = _create_fake_comfyui_app(state)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.listen(128)
    sock.setblocking(False)

    server = _SignalingServer(
        uvicorn.Config(
            app=fake_app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            access_log=False,
        )
    )
    server_task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        async with asyncio.timeout(5.0):
            await server.started_event.wait()
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await server_task
        sock.close()


async def _poll_take_until_terminal(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    *,
    timeout_sec: float = 20.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_take: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert resp.status_code == 200
        for take in resp.json():
            if take["id"] == take_id:
                last_take = take
                if take["status"] in TERMINAL_TAKE_STATUSES:
                    return take
                break
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"Take {take_id} did not reach a terminal state within {timeout_sec}s; last={last_take}"
    )


class _SpyMockAdapter(MockEngineAdapter):
    """MockEngineAdapter subclass that records free_memory and submit call chronology."""

    def __init__(self, *, work_dir: Path, step_delay_sec: float = 0.005) -> None:
        super().__init__(work_dir=work_dir, step_delay_sec=step_delay_sec, total_steps=4)
        self.free_memory_invocations: list[bool] = []
        self.event_log: list[tuple[str, Any]] = []

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        meta = graph.get("_meta", {})
        preset_id = meta.get("preset_id") if isinstance(meta, dict) else None
        self.event_log.append(("submit", preset_id))
        return await super().submit(graph, client_id)

    async def free_memory(self, unload_models: bool = True) -> None:
        self.free_memory_invocations.append(unload_models)
        self.event_log.append(("free_memory", unload_models))
        await super().free_memory(unload_models=unload_models)


def test_extra_model_paths_yaml_generation_and_atomic_update(tmp_path: Path) -> None:
    models_dir_v1 = tmp_path / "models_v1"
    models_dir_v2 = tmp_path / "models_v2"
    dest_path = tmp_path / "nested" / "extra_model_paths.yaml"

    written = write_extra_model_paths_yaml(models_dir_v1, dest_path)
    assert written == dest_path
    assert dest_path.is_file()
    assert not dest_path.with_name(f"{dest_path.name}.tmp").exists()

    parsed = yaml.safe_load(dest_path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    assert list(parsed.keys()) == ["rigslate"]
    section = parsed["rigslate"]
    assert section["base_path"] == str(models_dir_v1.resolve(strict=False))
    assert section["checkpoints"] == "checkpoints\ndiffusion_models"
    assert section["diffusion_models"] == "diffusion_models"
    assert section["unet"] == "diffusion_models"
    assert section["loras"] == "loras"
    assert section["vae"] == "vae"
    assert section["text_encoders"] == "text_encoders"
    assert section["clip"] == "text_encoders"
    assert section["clip_vision"] == "clip_vision"
    assert section["upscale_models"] == "upscale_models"
    assert section["latent_upscale_models"] == "latent_upscale_models"
    assert section["mmaudio"] == "mmaudio"

    write_extra_model_paths_yaml(models_dir_v2, dest_path)
    assert not dest_path.with_name(f"{dest_path.name}.tmp").exists()
    updated = yaml.safe_load(dest_path.read_text(encoding="utf-8"))
    assert updated["rigslate"]["base_path"] == str(models_dir_v2.resolve(strict=False))


def test_object_info_validation_and_pinned_missing_node_diagnostics(repo_root: Path) -> None:
    manifest = load_nodes_manifest(repo_root / "engine" / "nodes_manifest.json")
    full_object_info = _build_full_object_info(manifest)

    assert validate_object_info(full_object_info, manifest) == []
    assert (
        validate_object_info(
            full_object_info,
            manifest,
            workflow_name="wan22_i2v_gguf.json",
        )
        == []
    )
    assert (
        validate_object_info(
            full_object_info,
            manifest,
            workflow_name="wan22_i2v_gguf",
        )
        == []
    )
    assert_workflow_nodes_available(full_object_info, manifest, "wan22_i2v_gguf.json")

    # wan22_i2v_gguf.json uses core CLIPLoader, so absence of CLIPLoaderGGUF does not block it.
    without_clip_gguf = dict(full_object_info)
    without_clip_gguf.pop("CLIPLoaderGGUF")
    assert (
        validate_object_info(
            without_clip_gguf,
            manifest,
            workflow_name="wan22_i2v_gguf.json",
        )
        == []
    )

    partial_gguf_info = dict(full_object_info)
    partial_gguf_info.pop("UnetLoaderGGUF")
    partial_gguf_info.pop("CLIPLoader")
    partial_gguf_info.pop("VHS_VideoCombine")

    missing = validate_object_info(
        partial_gguf_info,
        manifest,
        workflow_name="wan22_i2v_gguf.json",
    )
    assert missing == ["CLIPLoader", "UnetLoaderGGUF", "VHS_VideoCombine"]

    with pytest.raises(NodeMissingError) as exc_info:
        assert_workflow_nodes_available(
            partial_gguf_info,
            manifest,
            "wan22_i2v_gguf.json",
        )

    err = exc_info.value
    assert err.error_code == "NODE_MISSING"
    assert err.status_code == 424
    assert err.diagnostic_detail is not None

    custom_by_id = {entry["id"]: entry for entry in manifest["custom_nodes"]}
    gguf_pack = custom_by_id["comfyui_gguf"]
    vhs_pack = custom_by_id["comfyui_video_helper_suite"]

    assert f"git clone {gguf_pack['repo_url']}" in err.diagnostic_detail
    assert f"git checkout {gguf_pack['commit']}" in err.diagnostic_detail
    assert f"git clone {vhs_pack['repo_url']}" in err.diagnostic_detail
    assert f"git checkout {vhs_pack['commit']}" in err.diagnostic_detail
    assert "pip install -r requirements.txt" in err.diagnostic_detail

    assert_workflow_nodes_available(full_object_info, manifest, "wan22_i2v_fp8.json")
    assert_workflow_nodes_available(full_object_info, manifest, "wan21_i2v_fp8.json")
    assert_workflow_nodes_available(full_object_info, manifest, "ltx_i2v_fast.json")
    assert_workflow_nodes_available(full_object_info, manifest, "startframe_flux_schnell.json")
    assert_workflow_nodes_available(full_object_info, manifest, "startframe_realvisxl.json")

    partial_ltx_info = dict(full_object_info)
    partial_ltx_info.pop("LTXVLatentUpsampler")
    partial_ltx_info.pop("SamplerCustomAdvanced")
    assert validate_object_info(
        partial_ltx_info,
        manifest,
        workflow_name="ltx_i2v_fast.json",
    ) == ["LTXVLatentUpsampler", "SamplerCustomAdvanced"]

    partial_fp8_info = dict(full_object_info)
    partial_fp8_info.pop("VHS_VideoCombine")
    with pytest.raises(NodeMissingError) as fp8_exc:
        assert_workflow_nodes_available(
            partial_fp8_info,
            manifest,
            "wan22_i2v_fp8.json",
        )
    assert "VHS_VideoCombine" in fp8_exc.value.message
    assert fp8_exc.value.diagnostic_detail is not None
    assert f"git clone {vhs_pack['repo_url']}" in fp8_exc.value.diagnostic_detail
    assert f"git checkout {vhs_pack['commit']}" in fp8_exc.value.diagnostic_detail

    partial_wan21_info = dict(full_object_info)
    partial_wan21_info.pop("CLIPVisionEncode")
    partial_wan21_info.pop("VHS_VideoCombine")
    assert validate_object_info(
        partial_wan21_info,
        manifest,
        workflow_name="wan21_i2v_fp8.json",
    ) == ["CLIPVisionEncode", "VHS_VideoCombine"]

    partial_uni3c_info = dict(full_object_info)
    partial_uni3c_info.pop("WanVideoSampler")
    with pytest.raises(NodeMissingError) as uni3c_exc:
        assert_workflow_nodes_available(
            partial_uni3c_info,
            manifest,
            "uni3c_3dcam.json",
        )

    wan_wrapper = custom_by_id["comfyui_wan_video_wrapper"]
    assert "WanVideoSampler" in uni3c_exc.value.message
    assert uni3c_exc.value.diagnostic_detail is not None
    assert f"git clone {wan_wrapper['repo_url']}" in uni3c_exc.value.diagnostic_detail
    assert f"git checkout {wan_wrapper['commit']}" in uni3c_exc.value.diagnostic_detail

    with pytest.raises(KeyError):
        validate_object_info(full_object_info, manifest, workflow_name="nonexistent_workflow.json")


@pytest.mark.asyncio
async def test_comfyui_adapter_loopback_http_ws_streaming_oom_and_controls(
    repo_root: Path,
    tmp_path: Path,
    sample_start_frame_png: Path,
) -> None:
    manifest_path = repo_root / "engine" / "nodes_manifest.json"
    manifest = load_nodes_manifest(manifest_path)

    partial_object_info = _build_full_object_info(manifest)
    partial_object_info.pop("UnetLoaderGGUF")
    partial_object_info.pop("VHS_VideoCombine")

    preview_jpeg = _make_jpeg_bytes(width=64, height=36)
    # Exceed ComfyUIAdapter._STREAM_CHUNK_BYTES (256 KiB) to exercise multi-chunk atomic writes.
    output_payload = b"\x00\x00\x00\x18ftypmp42" + (b"RIGSLATE_VIDEO_FRAME" * 16000)
    fake_state = _FakeComfyUIState(
        object_info=partial_object_info,
        preview_jpeg_bytes=preview_jpeg,
        output_payload=output_payload,
    )

    async with _run_ephemeral_fake_comfyui(fake_state) as base_url:
        adapter = ComfyUIAdapter(base_url=base_url, nodes_manifest=manifest)

        # 1. health() parses /system_stats VRAM and /object_info missing nodes cleanly.
        health = await adapter.health()
        assert health.engine_id == "comfyui"
        assert health.connected is True
        assert health.url == base_url
        assert health.vram_total_mb == 12288
        assert health.vram_used_mb == 4096
        assert health.missing_nodes == ["UnetLoaderGGUF", "VHS_VideoCombine"]

        # Verify supervisor external attach probes the same live loopback ComfyUI instance.
        supervisor = ComfyUISupervisor(
            models_dir=tmp_path / "models",
            logs_dir=tmp_path / "logs",
            engine_url=base_url,
            managed=False,
            nodes_manifest_path=manifest_path,
        )
        await supervisor.start()
        assert supervisor.external_reachable is True
        assert await supervisor.validate_nodes(workflow_name="wan22_i2v_gguf.json") == [
            "UnetLoaderGGUF",
            "VHS_VideoCombine",
        ]
        with pytest.raises(NodeMissingError):
            await supervisor.assert_workflow_ready("wan22_i2v_gguf.json")
        await supervisor.stop()

        # 2. upload_image() sends a real PNG via multipart POST /upload/image.
        source_png_bytes = await asyncio.to_thread(sample_start_frame_png.read_bytes)
        uploaded_name = await adapter.upload_image(sample_start_frame_png)
        assert uploaded_name == sample_start_frame_png.name
        assert fake_state.uploaded_images[uploaded_name] == source_png_bytes
        assert fake_state.upload_metadata[uploaded_name]["type"] == "input"
        assert fake_state.upload_metadata[uploaded_name]["overwrite"] == "true"
        uploaded_fmt, uploaded_size, _ = await asyncio.to_thread(
            _decode_image_bytes,
            fake_state.uploaded_images[uploaded_name],
        )
        assert uploaded_fmt == "PNG"
        assert uploaded_size == (320, 180)

        # 3. submit() strips _meta and other _-prefixed metadata keys before POST /prompt.
        workflow_graph: dict[str, Any] = {
            "_meta": {"compiler_version": "1.0", "preset_id": "dolly_push_in"},
            "_internal_trace": {"request_id": "trace-001"},
            "7": {"class_type": "LoadImage", "inputs": {"image": uploaded_name}},
            "11": {"class_type": "KSampler", "inputs": {"seed": 1337, "steps": 4}},
            "13": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["11", 0]}},
        }
        prompt_id = await adapter.submit(workflow_graph, client_id="rigslate-loopback-ok")
        assert prompt_id == "fake-prompt-0001"
        assert len(fake_state.submitted_prompts) == 1
        recorded_submission = fake_state.submitted_prompts[0]
        assert recorded_submission["client_id"] == "rigslate-loopback-ok"
        assert "_meta" not in recorded_submission["prompt"]
        assert "_internal_trace" not in recorded_submission["prompt"]
        assert set(recorded_submission["prompt"].keys()) == {"7", "11", "13"}

        # 4. stream_events() receives stage, progress, binary JPEG preview, executed, completed.
        events: list[EngineEvent] = []
        async with asyncio.timeout(5.0):
            async for event in adapter.stream_events(prompt_id):
                events.append(event)

        assert [ev.kind for ev in events] == [
            "stage",
            "progress",
            "preview",
            "progress",
            "progress",
            "completed",
        ]
        assert events[0].stage == "loading_model"
        assert events[1].step == 1 and events[1].total_steps == 4

        preview_event = events[2]
        assert preview_event.stage == "sampling"
        assert preview_event.preview_jpeg_b64 is not None
        decoded_preview = base64.b64decode(preview_event.preview_jpeg_b64)
        assert decoded_preview == preview_jpeg
        preview_fmt, preview_size, _ = await asyncio.to_thread(
            _decode_image_bytes,
            decoded_preview,
        )
        assert preview_fmt == "JPEG"
        assert preview_size == (64, 36)

        assert events[3].step == 2 and events[3].total_steps == 4
        assert events[4].step == 4 and events[4].total_steps == 4

        completed_event = events[5]
        assert completed_event.stage == "completed"
        assert completed_event.output_ref == OutputRef(
            filename="rigslate_take_00001.mp4",
            subfolder="renders",
            kind="output",
        )

        # 5. fetch_output() downloads via GET /view atomically with no leftover .tmp artifact.
        dest_file = tmp_path / "downloads" / "rendered_clip.mp4"
        fetched = await adapter.fetch_output(completed_event.output_ref, dest_file)
        assert fetched == dest_file
        assert dest_file.is_file()
        assert not dest_file.with_name(f"{dest_file.name}.tmp").exists()
        assert await asyncio.to_thread(dest_file.read_bytes) == output_payload
        assert fake_state.view_requests[-1] == {
            "filename": "rigslate_take_00001.mp4",
            "subfolder": "renders",
            "type": "output",
        }

        missing_dest = tmp_path / "downloads" / "missing_clip.mp4"
        with pytest.raises(ResourceNotFoundError):
            await adapter.fetch_output(
                OutputRef(filename="does_not_exist.mp4", subfolder="renders", kind="output"),
                missing_dest,
            )
        assert not missing_dest.exists()
        assert not missing_dest.with_name(f"{missing_dest.name}.tmp").exists()

        # 6. stream_events() maps torch.cuda.OutOfMemoryError cleanly to CUDA_OOM without hanging.
        fake_state.next_scenario = "cuda_oom"
        oom_prompt_id = await adapter.submit(workflow_graph, client_id="rigslate-loopback-oom")
        oom_events: list[EngineEvent] = []
        async with asyncio.timeout(5.0):
            async for event in adapter.stream_events(oom_prompt_id):
                oom_events.append(event)

        assert [ev.kind for ev in oom_events] == ["stage", "progress", "error"]
        oom_error = oom_events[-1]
        assert oom_error.error_code == "CUDA_OOM"
        assert oom_error.step == 1
        assert oom_error.total_steps == 4
        assert oom_error.error_message is not None
        assert "OutOfMemoryError" in oom_error.error_message
        assert "out of memory" in oom_error.error_message.lower()

        # 7. interrupt() and free_memory(unload_models=True) hit /interrupt and /free.
        await adapter.interrupt()
        assert fake_state.interrupt_calls == 1

        await adapter.free_memory(unload_models=True)
        await adapter.free_memory(unload_models=False)
        assert fake_state.free_requests == [
            {"unload_models": True, "free_memory": True},
            {"unload_models": False, "free_memory": True},
        ]


@pytest.mark.asyncio
async def test_comfyui_adapter_stream_events_fast_gpu_history_and_status_queue_empty(
    repo_root: Path,
) -> None:
    manifest = load_nodes_manifest(repo_root / "engine" / "nodes_manifest.json")
    fake_state = _FakeComfyUIState(
        object_info=_build_full_object_info(manifest),
        preview_jpeg_bytes=_make_jpeg_bytes(width=64, height=36),
        output_payload=b"\x00\x00\x00\x18ftypmp42FASTGPU",
        output_filename="rigslate_fast_00001.mp4",
        output_subfolder="renders",
    )
    workflow_graph: dict[str, Any] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux.safetensors"}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
    }
    expected_ref = OutputRef(
        filename="rigslate_fast_00001.mp4",
        subfolder="renders",
        kind="output",
    )

    async with _run_ephemeral_fake_comfyui(fake_state) as base_url:
        adapter = ComfyUIAdapter(base_url=base_url, nodes_manifest=manifest)

        # Case 1: prompt already finished in /history before WebSocket attaches.
        fake_state.next_scenario = "already_completed"
        fast_prompt_id = await adapter.submit(workflow_graph, client_id="rigslate-fast-history")
        fast_events: list[EngineEvent] = []
        async with asyncio.timeout(3.0):
            async for event in adapter.stream_events(fast_prompt_id):
                fast_events.append(event)

        assert [ev.kind for ev in fast_events] == ["completed"]
        assert fast_events[0].stage == "completed"
        assert fast_events[0].output_ref == expected_ref
        assert fake_state.history_request_counts[fast_prompt_id] == 1

        # Case 2: WebSocket emits status queue_remaining == 0 without executing(node=None).
        fake_state.next_scenario = "status_queue_empty"
        status_prompt_id = await adapter.submit(workflow_graph, client_id="rigslate-status-empty")
        status_events: list[EngineEvent] = []
        async with asyncio.timeout(3.0):
            async for event in adapter.stream_events(status_prompt_id):
                status_events.append(event)

        assert [ev.kind for ev in status_events] == ["stage", "progress", "completed"]
        assert status_events[0].stage == "loading_model"
        assert status_events[1].step == 1 and status_events[1].total_steps == 2
        assert status_events[2].stage == "completed"
        assert status_events[2].output_ref == expected_ref
        assert fake_state.history_request_counts[status_prompt_id] == 3


@pytest.mark.asyncio
async def test_system_tiers_and_models_catalog_disk_usage_and_starter_packs(
    isolated_config: AppConfig,
) -> None:
    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        # GET /api/v1/system/tiers returns all 4 canonical tier execution profiles.
        tiers_resp = await client.get("/api/v1/system/tiers")
        assert tiers_resp.status_code == 200
        tiers = [TierExecutionProfile.model_validate(item) for item in tiers_resp.json()]
        assert [tier.tier_id for tier in tiers] == [
            "tier_low_8g",
            "tier_mid_12g",
            "tier_std_16g",
            "tier_pro_24g",
        ]
        assert [tier.min_vram_gb for tier in tiers] == [8, 12, 16, 24]
        assert all(tier.tiled_vae_encode is False for tier in tiers)
        assert [tier.tiled_vae_decode for tier in tiers] == [True, True, True, False]
        assert [(tier.max_width, tier.max_height) for tier in tiers] == [
            (832, 480),
            (832, 480),
            (1280, 720),
            (1280, 720),
        ]

        # GET /api/v1/models returns validated ungated open-weight catalog.
        models_resp = await client.get("/api/v1/models")
        assert models_resp.status_code == 200
        models = [ModelStatusOut.model_validate(item) for item in models_resp.json()]
        assert len(models) >= 20
        models_by_id = {model.model_id: model for model in models}
        assert len(models_by_id) == len(models)

        for model in models:
            assert model.requires_auth is False
            assert model.download_url.startswith("https://")
            assert _SHA256_LOWER_HEX_RE.fullmatch(model.sha256) is not None
            assert model.size_bytes > 0
            assert model.license.strip() != ""
            assert model.installed is False
            assert model.status == "not_installed"

        loras_resp = await client.get("/api/v1/models", params={"kind": "camera_lora"})
        assert loras_resp.status_code == 200
        loras = [ModelStatusOut.model_validate(item) for item in loras_resp.json()]
        assert len(loras) >= 16
        assert all(item.kind == "camera_lora" for item in loras)

        low_tier_resp = await client.get("/api/v1/models", params={"tier": "tier_low_8g"})
        assert low_tier_resp.status_code == 200
        low_tier_models = [ModelStatusOut.model_validate(item) for item in low_tier_resp.json()]
        assert len(low_tier_models) > 0
        assert all("tier_low_8g" in item.tiers for item in low_tier_models)
        assert any(item.model_id == "wan22_ti2v_5b_gguf_q4_k_m" for item in low_tier_models)

        # GET /api/v1/models/disk-usage tracks real on-disk bytes including partial transfers.
        usage_resp = await client.get("/api/v1/models/disk-usage")
        assert usage_resp.status_code == 200
        usage = DiskUsageBreakdownOut.model_validate(usage_resp.json())
        assert usage.models_dir == str(isolated_config.resolved_models_dir.resolve(strict=False))
        assert usage.total_installed_bytes == 0
        assert usage.installed_model_count == 0
        assert usage.partial_downloads_bytes == 0
        assert usage.disk_total_bytes > 0
        assert 0 < usage.disk_free_bytes <= usage.disk_total_bytes

        part_file = isolated_config.resolved_models_dir / ".downloads" / "sample_resume.part"
        await asyncio.to_thread(part_file.write_bytes, b"P" * 4096)
        usage_with_part_resp = await client.get("/api/v1/models/disk-usage")
        assert usage_with_part_resp.status_code == 200
        usage_with_part = DiskUsageBreakdownOut.model_validate(usage_with_part_resp.json())
        assert usage_with_part.partial_downloads_bytes == 4096

        # GET /api/v1/models/starter-packs returns all 4 tier budgets aligned with catalog sizes.
        packs_resp = await client.get("/api/v1/models/starter-packs")
        assert packs_resp.status_code == 200
        packs = [StarterPackSummary.model_validate(item) for item in packs_resp.json()]
        assert [pack.tier_id for pack in packs] == [
            "tier_low_8g",
            "tier_mid_12g",
            "tier_std_16g",
            "tier_pro_24g",
        ]
        for pack in packs:
            assert len(pack.model_ids) > 0
            expected_bytes = sum(models_by_id[mid].size_bytes for mid in pack.model_ids)
            assert pack.total_size_bytes == expected_bytes
            assert pack.total_size_gb == round(expected_bytes / (1024**3), 2)
            assert pack.installed_count == 0
            assert pack.installed_size_bytes == 0
            assert pack.remaining_download_bytes == expected_bytes
            assert pack.ready is False
            assert pack.recommended_free_disk_gb > pack.total_size_gb


@pytest.mark.asyncio
async def test_take_export_mp4_and_png_sequence_zip(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
) -> None:
    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post(
            "/api/v1/projects",
            json={
                "name": "Export Pipeline Reel",
                "default_aspect_ratio": "16:9",
                "default_fps": 16,
            },
        )
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        upload_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={"file": ("start_frame.png", make_png_bytes(width=320, height=180), "image/png")},
            data={"kind": "start_frame"},
        )
        assert upload_resp.status_code == 201
        start_asset = upload_resp.json()

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Exportable Hero Shot",
                "start_frame_asset_id": start_asset["id"],
                "prompt": "Sunlit mountain pass sweeping along ridge",
                "preset_id": "dolly_push_in",
                "params": {"duration_sec": 3, "fps": 16},
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        render_resp = await client.post(f"/api/v1/shots/{shot_id}/render", json={"seed": 7788})
        assert render_resp.status_code == 202
        take_id = render_resp.json()["id"]

        completed_take = await _poll_take_until_terminal(client, shot_id, take_id)
        assert completed_take["status"] == "completed"
        assert completed_take["asset_id"] is not None

        # Export as MP4 and confirm download URL returns exact rendered MP4 bytes.
        mp4_export_resp = await client.post(
            f"/api/v1/takes/{take_id}/export",
            json={"format": "mp4"},
        )
        assert mp4_export_resp.status_code == 200
        mp4_export = mp4_export_resp.json()
        assert mp4_export["take_id"] == take_id
        assert mp4_export["format"] == "mp4"
        assert mp4_export["rel_path"] == f"takes/{take_id}.mp4"
        assert mp4_export["download_url"] == f"/media/{project_id}/{completed_take['asset_id']}"
        assert mp4_export["file_size_bytes"] > 0

        mp4_download = await client.get(mp4_export["download_url"])
        assert mp4_download.status_code == 200
        assert mp4_download.headers["content-type"].startswith("video/mp4")
        assert len(mp4_download.content) == mp4_export["file_size_bytes"]
        disk_mp4_bytes = await asyncio.to_thread((project_root / mp4_export["rel_path"]).read_bytes)
        assert mp4_download.content == disk_mp4_bytes

        # Export as PNG sequence and verify returned zip contains valid decoded PNG frames.
        png_export_resp = await client.post(
            f"/api/v1/takes/{take_id}/export",
            json={"format": "png_sequence"},
        )
        assert png_export_resp.status_code == 200
        png_export = png_export_resp.json()
        assert png_export["take_id"] == take_id
        assert png_export["format"] == "png_sequence"
        assert png_export["rel_path"] == f"exports/{take_id}_png_sequence.zip"
        assert png_export["download_url"].startswith(f"/media/{project_id}/asset_")
        assert png_export["file_size_bytes"] > 0

        zip_download = await client.get(png_export["download_url"])
        assert zip_download.status_code == 200
        assert len(zip_download.content) == png_export["file_size_bytes"]

        disk_zip_path = project_root / png_export["rel_path"]
        assert disk_zip_path.is_file()
        disk_zip_sha = hashlib.sha256(await asyncio.to_thread(disk_zip_path.read_bytes)).hexdigest()
        assert hashlib.sha256(zip_download.content).hexdigest() == disk_zip_sha

        frame_names, frame_sizes = await asyncio.to_thread(
            _inspect_png_sequence_zip,
            zip_download.content,
        )
        assert len(frame_names) >= 8
        assert frame_names[0] == "frame_00001.png"
        assert all(size == (832, 480) for size in frame_sizes)

        # Unsupported export format is rejected with structured validation error.
        bad_export_resp = await client.post(
            f"/api/v1/takes/{take_id}/export",
            json={"format": "avi"},
        )
        assert bad_export_resp.status_code == 400
        assert bad_export_resp.json()["error_code"] == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_consecutive_renders_switching_presets_auto_free_vram(
    isolated_config: AppConfig,
) -> None:
    spy_adapter = _SpyMockAdapter(
        work_dir=isolated_config.home_dir / "spy_mock_engine",
        step_delay_sec=0.005,
    )
    app = create_app(config=isolated_config, adapter=spy_adapter)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "VRAM Purge Verification"})
        assert proj_resp.status_code == 201
        project_id = proj_resp.json()["id"]

        shot_a_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Shot A Push-In",
                "prompt": "Neon wet street corner",
                "preset_id": "dolly_push_in",
                "params": {"duration_sec": 3, "fps": 16},
            },
        )
        assert shot_a_resp.status_code == 201
        shot_a_id = shot_a_resp.json()["id"]

        shot_b_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Shot B Orbit",
                "prompt": "Sculpture pedestal inside studio",
                "preset_id": "orbit_cw_180",
                "params": {"duration_sec": 3, "fps": 16},
            },
        )
        assert shot_b_resp.status_code == 201
        shot_b_id = shot_b_resp.json()["id"]

        # First render establishes the active model/LoRA signature without flushing VRAM.
        r1 = await client.post(f"/api/v1/shots/{shot_a_id}/render", json={"seed": 1001})
        assert r1.status_code == 202
        t1 = await _poll_take_until_terminal(client, shot_a_id, r1.json()["id"])
        assert t1["status"] == "completed"
        assert spy_adapter.free_memory_invocations == []

        # Second consecutive render with identical preset/tier keeps weights warm (no flush).
        r2 = await client.post(f"/api/v1/shots/{shot_a_id}/render", json={"seed": 1002})
        assert r2.status_code == 202
        t2 = await _poll_take_until_terminal(client, shot_a_id, r2.json()["id"])
        assert t2["status"] == "completed"
        assert spy_adapter.free_memory_invocations == []

        # Third render switches camera preset (different camera LoRA) -> auto VRAM flush.
        r3 = await client.post(f"/api/v1/shots/{shot_b_id}/render", json={"seed": 1003})
        assert r3.status_code == 202
        t3 = await _poll_take_until_terminal(client, shot_b_id, r3.json()["id"])
        assert t3["status"] == "completed"
        assert spy_adapter.free_memory_invocations == [True]

        # Fourth render switches hardware tier (different base DiT model) -> second auto flush.
        r4 = await client.post(
            f"/api/v1/shots/{shot_b_id}/render",
            json={"seed": 1004, "tier_override": "tier_low_8g"},
        )
        assert r4.status_code == 202
        t4 = await _poll_take_until_terminal(client, shot_b_id, r4.json()["id"])
        assert t4["status"] == "completed"
        assert spy_adapter.free_memory_invocations == [True, True]

        # Confirm exact chronology: each free_memory(unload_models=True) fires before new submit.
        assert spy_adapter.event_log == [
            ("submit", "dolly_push_in"),
            ("submit", "dolly_push_in"),
            ("free_memory", True),
            ("submit", "orbit_cw_180"),
            ("free_memory", True),
            ("submit", "orbit_cw_180"),
        ]
