"""Unit and end-to-end mock worker tests for Cycle 3 audio synthesis and LTX-2.3 AV pipelines."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
import socket
import sqlite3
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
import yaml
from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi import FastAPI, HTTPException, Query, WebSocket
from fastapi.responses import Response
from rigslate_server.compiler.workflow_compiler import (
    LTX_AUDIO_VAE_FILENAME,
    LTX_AUDIO_VAE_MODEL_ID,
    LTX_CAMERA_LORA_FILENAME,
    LTX_CAMERA_LORA_MODEL_ID,
    LTX_CONNECTORS_FILENAME,
    LTX_CONNECTORS_MODEL_ID,
    LTX_DEFAULT_IMG_COMPRESSION,
    LTX_DISTILLED_CFG,
    LTX_FP8_FILENAME,
    LTX_FP8_MODEL_ID,
    LTX_GGUF_FILENAME,
    LTX_GGUF_MODEL_ID,
    LTX_SIGNATURE_PREFIX,
    LTX_STAGE1_SIGMAS,
    LTX_STAGE2_SIGMAS,
    LTX_TEMPLATE_NAME,
    LTX_TEXT_ENCODER_FILENAME,
    LTX_TEXT_ENCODER_MODEL_ID,
    LTX_UPSCALER_FILENAME,
    LTX_UPSCALER_MODEL_ID,
    LTX_VIDEO_VAE_FILENAME,
    LTX_VIDEO_VAE_MODEL_ID,
    MMAUDIO_CLIP_FILENAME,
    MMAUDIO_CLIP_MODEL_ID,
    MMAUDIO_MODEL_FILENAME,
    MMAUDIO_MODEL_ID,
    MMAUDIO_SIGNATURE_PREFIX,
    MMAUDIO_SYNCHFORMER_FILENAME,
    MMAUDIO_SYNCHFORMER_MODEL_ID,
    MMAUDIO_TEMPLATE_NAME,
    MMAUDIO_VAE_FILENAME,
    MMAUDIO_VAE_MODEL_ID,
    TILED_DECODE_TILE_SIZE,
    WorkflowCompiler,
)
from rigslate_server.config import AppConfig
from rigslate_server.db.database import Database
from rigslate_server.db.repositories import Repository
from rigslate_server.engines.base import EngineEvent, OutputRef
from rigslate_server.engines.comfyui_adapter import (
    ComfyUIAdapter,
    _extract_output_from_history,
    _extract_output_from_node_dict,
)
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.errors import RequestValidationError
from rigslate_server.main import create_app
from rigslate_server.media.ffmpeg import (
    detect_audio_volume,
    find_ffmpeg,
    verify_video_non_black,
)
from rigslate_server.schemas import AudioMode, EngineBackend, HardwareTierId
from rigslate_server.supervisor.comfyui_supervisor import write_extra_model_paths_yaml
from starlette.websockets import WebSocketDisconnect

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_TERMINAL_TAKE_STATUSES = frozenset({"completed", "failed", "cancelled"})
_ALL_BACKENDS: tuple[EngineBackend, ...] = (
    "wan22_i2v",
    "wan21_i2v",
    "ltx_i2v",
    "uni3c_3dcam",
    "recammaster_v2v",
)
_NON_LTX_BACKENDS: tuple[EngineBackend, ...] = (
    "wan22_i2v",
    "wan21_i2v",
    "uni3c_3dcam",
    "recammaster_v2v",
)
_ALL_TIERS: tuple[HardwareTierId, ...] = (
    "tier_low_8g",
    "tier_mid_12g",
    "tier_std_16g",
    "tier_pro_24g",
)
_ALL_AUDIO_MODES: tuple[AudioMode, ...] = ("off", "mmaudio", "ltx_native")


def _load_presets_list(repo_root: Path) -> list[dict[str, Any]]:
    raw: Any = json.loads((repo_root / "registry" / "presets.json").read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    return list(raw)


def _load_presets_by_id(repo_root: Path) -> dict[str, dict[str, Any]]:
    return {str(item["id"]): item for item in _load_presets_list(repo_root)}


def _make_shot(
    *,
    preset_id: str = "dolly_push_in",
    prompt: str = "Rainy neon alley at midnight with puddles reflecting streetlights",
    negative_prompt: str = "blurry, flickering, distortion",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "shot_c3_audio_unit",
        "preset_id": preset_id,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "params": dict(params or {}),
    }


def _escape_ini_value(value: str) -> str:
    return value.replace("%", "%%")


def _build_alembic_config(repo_root: Path, db_path: Path) -> AlembicConfig:
    server_root = repo_root / "apps" / "server"
    alembic_ini = server_root / "alembic.ini"
    alembic_dir = server_root / "alembic"
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("script_location", _escape_ini_value(str(alembic_dir)))
    sqlite_url = f"sqlite:///{db_path.resolve().as_posix()}"
    cfg.set_main_option("sqlalchemy.url", _escape_ini_value(sqlite_url))
    cfg.attributes["configure_logger"] = False
    return cfg


def _query_table_columns(db_path: Path, table_name: str) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    return {str(row[1]) for row in rows}


def _query_table_indexes(db_path: Path, table_name: str) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(f"PRAGMA index_list({table_name});").fetchall()
    return {str(row[1]) for row in rows}


def _query_alembic_revision(db_path: Path) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT version_num FROM alembic_version;").fetchone()
    assert row is not None
    return str(row[0])


async def _poll_take_until_terminal(
    client: httpx.AsyncClient,
    shot_id: str,
    take_id: str,
    *,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_take: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
        assert resp.status_code == 200
        for take in resp.json():
            if take["id"] == take_id:
                last_take = take
                if take["status"] in _TERMINAL_TAKE_STATUSES:
                    return dict(take)
                break
        await asyncio.sleep(0.03)
    raise AssertionError(
        f"Take {take_id} did not reach terminal state within {timeout_sec}s; last={last_take}"
    )


async def _generate_synthetic_mp4_bytes(tmp_path: Path) -> bytes:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH"
    clip_path = tmp_path / "source_clip.mp4"
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x180:rate=16",
        "-t",
        "0.50",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(clip_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    assert proc.returncode == 0, f"ffmpeg clip generation failed: {stderr.decode(errors='replace')}"
    return await asyncio.to_thread(clip_path.read_bytes)


class _RecordingMockAdapter(MockEngineAdapter):
    """MockEngineAdapter that records chronological submit/free_memory interactions."""

    def __init__(self, *, work_dir: Path, step_delay_sec: float = 0.005) -> None:
        super().__init__(work_dir=work_dir, step_delay_sec=step_delay_sec, total_steps=3)
        self.events: list[tuple[str, Any]] = []

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        meta = graph.get("_meta", {})
        kind = meta.get("kind") if isinstance(meta, dict) else None
        if kind == "mmaudio_v2a":
            label = "mmaudio"
        elif kind == "rife_interpolation":
            label = "rife"
        else:
            label = "video"
        self.events.append(("submit", label))
        return await super().submit(graph, client_id)

    async def free_memory(self, unload_models: bool = True) -> None:
        self.events.append(("free_memory", unload_models))
        await super().free_memory(unload_models=unload_models)


class _RecordingWebSocket:
    """Minimal in-memory WebSocket double to inspect EventHub broadcasts."""

    def __init__(self) -> None:
        self.accepted = False
        self.messages: list[dict[str, Any]] = []

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.messages.append(dict(payload))


class _SignalingServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.started_event = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.started_event.set()


@dataclass
class _FakeAudioComfyState:
    audio_payload: bytes
    audio_filename: str = "rigslate_mmaudio_00001.flac"
    audio_subfolder: str = "audio"
    next_scenario: str = "ws_executed"
    prompt_counter: int = 0
    prompt_scenarios: dict[str, str] = field(default_factory=dict)
    completed_prompts: set[str] = field(default_factory=set)
    history_request_counts: dict[str, int] = field(default_factory=dict)
    history_request_events: dict[tuple[str, int], asyncio.Event] = field(default_factory=dict)
    client_prompt_queues: dict[str, deque[str]] = field(default_factory=dict)
    view_requests: list[dict[str, str]] = field(default_factory=list)

    def history_event(self, prompt_id: str, call_number: int) -> asyncio.Event:
        key = (prompt_id, call_number)
        event = self.history_request_events.get(key)
        if event is None:
            event = asyncio.Event()
            self.history_request_events[key] = event
            if self.history_request_counts.get(prompt_id, 0) >= call_number:
                event.set()
        return event


def _create_fake_audio_comfyui_app(state: _FakeAudioComfyState) -> FastAPI:
    fake_app = FastAPI(title="Fake ComfyUI Audio Output Loopback")

    @fake_app.post("/prompt")
    async def submit_prompt(body: dict[str, Any]) -> dict[str, Any]:
        state.prompt_counter += 1
        prompt_id = f"audio-prompt-{state.prompt_counter:04d}"
        client_id = str(body.get("client_id") or "")
        state.prompt_scenarios[prompt_id] = state.next_scenario
        if state.next_scenario == "history_completed":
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
                    "5": {
                        "audio": [
                            {
                                "filename": state.audio_filename,
                                "subfolder": state.audio_subfolder,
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
            filename == state.audio_filename
            and subfolder == state.audio_subfolder
            and type == "output"
        ):
            return Response(content=state.audio_payload, media_type="audio/flac")
        raise HTTPException(status_code=404, detail="Audio artifact not found")

    @fake_app.websocket("/ws")
    async def ws_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        client_id = websocket.query_params.get("clientId", "")
        queue = state.client_prompt_queues.get(client_id)
        if not queue:
            await websocket.close()
            return

        prompt_id = queue.popleft()
        scenario = state.prompt_scenarios.get(prompt_id, "ws_executed")

        if scenario == "ws_executed":
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(2.0):
                    await state.history_event(prompt_id, 1).wait()
            await websocket.send_json({"type": "execution_start", "data": {"prompt_id": prompt_id}})
            await websocket.send_json(
                {"type": "progress", "data": {"prompt_id": prompt_id, "value": 1, "max": 2}}
            )
            await websocket.send_json(
                {
                    "type": "executed",
                    "data": {
                        "prompt_id": prompt_id,
                        "node": "5",
                        "output": {
                            "audio": [
                                {
                                    "filename": state.audio_filename,
                                    "subfolder": state.audio_subfolder,
                                    "type": "output",
                                }
                            ]
                        },
                    },
                }
            )
            state.completed_prompts.add(prompt_id)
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
async def _run_ephemeral_fake_audio_comfyui(
    state: _FakeAudioComfyState,
) -> AsyncIterator[str]:
    fake_app = _create_fake_audio_comfyui_app(state)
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


@pytest.mark.parametrize("engine_backend", _ALL_BACKENDS)
def test_compile_mmaudio_across_all_five_engine_backends(
    repo_root: Path,
    engine_backend: EngineBackend,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]
    source_video = "source_plate.mp4" if engine_backend == "recammaster_v2v" else None
    start_frame = None if engine_backend == "recammaster_v2v" else "start_frame.png"

    stage1 = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": engine_backend,
                "audio_mode": "mmaudio",
                "audio_prompt": "heavy rainfall on wet neon street and distant thunder",
                "audio_negative_prompt": "music, narration, static",
                "audio_steps": 28,
                "audio_cfg": 5.2,
                "duration_sec": 3,
                "fps": 16,
            }
        ),
        preset=preset,
        tier="tier_mid_12g",
        seed=301,
        start_frame_name=start_frame,
        source_video_filename=source_video,
    )

    assert _SHA256_HEX_RE.fullmatch(stage1.workflow_hash) is not None
    assert stage1.resolved_params["engine_backend"] == engine_backend
    assert stage1.resolved_params["audio_mode"] == "mmaudio"
    assert stage1.resolved_params["enable_audio"] is True
    assert stage1.resolved_params["audio_steps"] == 28
    assert stage1.resolved_params["audio_cfg"] == 5.2
    stage1_serialized = json.dumps(stage1.graph)
    assert "LTXVAudioSynth" not in stage1_serialized
    assert "LTXVAudioVAEDecode" not in stage1_serialized

    stage2 = compiler.compile_mmaudio_v2a(
        video_filename=f"stage1_{engine_backend}.mp4",
        duration_sec=3.0,
        prompt="heavy rainfall on wet neon street and distant thunder",
        negative_prompt="music, narration, static",
        seed=301,
        steps=28,
        cfg=5.2,
        tier="tier_mid_12g",
    )

    assert stage2.template_name == MMAUDIO_TEMPLATE_NAME
    assert _SHA256_HEX_RE.fullmatch(stage2.workflow_hash) is not None
    assert stage2.model_signature.startswith(MMAUDIO_SIGNATURE_PREFIX)
    assert stage2.model_signature != stage1.model_signature
    assert stage2.required_model_ids == [
        MMAUDIO_MODEL_ID,
        MMAUDIO_VAE_MODEL_ID,
        MMAUDIO_SYNCHFORMER_MODEL_ID,
        MMAUDIO_CLIP_MODEL_ID,
    ]

    assert stage2.graph["1"]["class_type"] == "VHS_LoadVideo"
    assert stage2.graph["1"]["inputs"]["video"] == f"stage1_{engine_backend}.mp4"
    assert stage2.graph["2"]["class_type"] == "MMAudioModelLoader"
    assert stage2.graph["2"]["inputs"]["mmaudio_model"] == MMAUDIO_MODEL_FILENAME
    assert stage2.graph["2"]["inputs"]["base_precision"] == "fp16"
    assert stage2.graph["3"]["class_type"] == "MMAudioFeatureUtilsLoader"
    assert stage2.graph["3"]["inputs"]["vae_model"] == MMAUDIO_VAE_FILENAME
    assert stage2.graph["3"]["inputs"]["synchformer_model"] == MMAUDIO_SYNCHFORMER_FILENAME
    assert stage2.graph["3"]["inputs"]["clip_model"] == MMAUDIO_CLIP_FILENAME
    assert stage2.graph["3"]["inputs"]["mode"] == "44k"
    assert stage2.graph["3"]["inputs"]["precision"] == "fp16"
    assert stage2.graph["4"]["class_type"] == "MMAudioSampler"
    assert stage2.graph["4"]["inputs"]["mmaudio_model"] == ["2", 0]
    assert stage2.graph["4"]["inputs"]["feature_utils"] == ["3", 0]
    assert stage2.graph["4"]["inputs"]["images"] == ["1", 0]
    assert stage2.graph["4"]["inputs"]["duration"] == 3.0
    assert stage2.graph["4"]["inputs"]["steps"] == 28
    assert stage2.graph["4"]["inputs"]["cfg"] == 5.2
    assert stage2.graph["4"]["inputs"]["seed"] == 301
    assert stage2.graph["4"]["inputs"]["force_offload"] is True
    assert stage2.graph["4"]["inputs"]["mask_away_clip"] is False
    assert stage2.graph["5"]["class_type"] == "SaveAudio"
    assert stage2.graph["5"]["inputs"]["audio"] == ["4", 0]
    assert stage2.graph["5"]["inputs"]["filename_prefix"] == "rigslate_mmaudio"

    clean_nodes = {k: v for k, v in stage2.graph.items() if not k.startswith("_")}
    expected_hash = hashlib.sha256(
        json.dumps(clean_nodes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert stage2.workflow_hash == expected_hash


def test_compile_mmaudio_validation_and_clamping(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")

    clamped = compiler.compile_mmaudio_v2a(
        video_filename="clip.mp4",
        duration_sec=120.0,
        prompt="  ",
        steps=999,
        cfg=99.0,
        seed=-10,
        tier="tier_low_8g",
    )
    assert clamped.graph["4"]["inputs"]["duration"] == 30.0
    assert clamped.graph["4"]["inputs"]["steps"] == 50
    assert clamped.graph["4"]["inputs"]["cfg"] == 10.0
    assert clamped.graph["4"]["inputs"]["seed"] == 0
    assert clamped.graph["4"]["inputs"]["prompt"] != ""

    for bad_filename in ("", "../escape.mp4", "nested/clip.mp4", "nested\\clip.mp4"):
        with pytest.raises(RequestValidationError):
            compiler.compile_mmaudio_v2a(
                video_filename=bad_filename,
                duration_sec=3.0,
                prompt="wind chimes",
            )


def test_compile_mmaudio_all_24_presets_from_registry(repo_root: Path) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    presets = _load_presets_list(repo_root)
    assert len(presets) == 24

    for idx, preset in enumerate(presets):
        preset_id = str(preset["id"])
        tier = _ALL_TIERS[idx % len(_ALL_TIERS)]
        backend = _ALL_BACKENDS[idx % len(_ALL_BACKENDS)]
        source_video = "plate.mp4" if backend == "recammaster_v2v" else None
        start_frame = None if backend == "recammaster_v2v" else "opening.png"

        stage1 = compiler.compile_i2v(
            shot=_make_shot(
                preset_id=preset_id,
                prompt=f"Cinematic shot exercising preset {preset_id}",
                params={
                    "engine_backend": backend,
                    "audio_mode": "mmaudio",
                    "audio_prompt": f"foley ambience for {preset_id}",
                    "duration_sec": 3,
                    "fps": 16,
                },
            ),
            preset=preset,
            tier=tier,
            seed=4000 + idx,
            start_frame_name=start_frame,
            source_video_filename=source_video,
        )
        stage2 = compiler.compile_mmaudio_v2a(
            video_filename=f"preset_{preset_id}.mp4",
            duration_sec=3.0,
            prompt=f"foley ambience for {preset_id}",
            seed=4000 + idx,
            tier=tier,
        )

        assert _SHA256_HEX_RE.fullmatch(stage1.workflow_hash) is not None
        assert _SHA256_HEX_RE.fullmatch(stage2.workflow_hash) is not None
        assert stage1.resolved_params["preset_id"] == preset_id
        assert stage1.resolved_params["audio_mode"] == "mmaudio"
        assert stage2.model_signature.startswith(MMAUDIO_SIGNATURE_PREFIX)
        assert stage2.model_signature != stage1.model_signature
        assert "LTXVAudioSynth" not in json.dumps(stage1.graph)
        assert "LTXVAudioSynth" not in json.dumps(stage2.graph)


@pytest.mark.parametrize("tier", _ALL_TIERS)
@pytest.mark.parametrize("has_start_frame", [True, False])
@pytest.mark.parametrize("audio_mode", _ALL_AUDIO_MODES)
def test_compile_ltx_i2v_all_tiers_start_frame_and_audio_modes(
    repo_root: Path,
    tier: HardwareTierId,
    has_start_frame: bool,
    audio_mode: AudioMode,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]
    start_frame_name = "ltx_frame.png" if has_start_frame else None

    compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": "ltx_i2v",
                "audio_mode": audio_mode,
                "audio_prompt": "ocean waves crashing softly against pier pilings",
                "duration_sec": 3,
                "fps": 16,
                "aspect_ratio": "16:9",
            }
        ),
        preset=preset,
        tier=tier,
        seed=812,
        start_frame_name=start_frame_name,
    )

    graph = compiled.graph
    serialized = json.dumps(graph)
    assert "LTXVAudioSynth" not in serialized
    assert compiled.template_name == LTX_TEMPLATE_NAME
    assert compiled.model_signature.startswith(LTX_SIGNATURE_PREFIX)
    assert compiled.resolved_params["audio_mode"] == audio_mode
    assert compiled.resolved_params["enable_audio"] is (audio_mode != "off")

    use_fp8 = tier in {"tier_std_16g", "tier_pro_24g"}
    expected_stage1_dims = (640, 352) if use_fp8 else (416, 224)
    expected_hd_dims = (1280, 704) if use_fp8 else (832, 448)
    assert compiled.resolved_params["two_stage_hd"] is True
    assert (
        compiled.resolved_params["stage1_width"],
        compiled.resolved_params["stage1_height"],
    ) == expected_stage1_dims
    assert (
        compiled.resolved_params["width"],
        compiled.resolved_params["height"],
    ) == expected_hd_dims
    assert compiled.resolved_params["stage1_sigmas"] == LTX_STAGE1_SIGMAS
    assert compiled.resolved_params["stage2_sigmas"] == LTX_STAGE2_SIGMAS

    if use_fp8:
        assert graph["1"]["class_type"] == "CheckpointLoaderSimple"
        assert graph["1"]["inputs"]["ckpt_name"] == LTX_FP8_FILENAME
        assert "18" not in graph
        assert graph["2"]["class_type"] == "LTXAVTextEncoderLoader"
        assert graph["2"]["inputs"]["text_encoder"] == LTX_TEXT_ENCODER_FILENAME
        assert graph["2"]["inputs"]["ckpt_name"] == LTX_FP8_FILENAME
        assert graph["2"]["inputs"]["device"] == ("cpu" if tier == "tier_std_16g" else "default")
        assert compiled.resolved_params["quantization"] == "FP8_E4M3FN"
        expected_vae_ref = ["1", 2]
        expected_audio_vae_ckpt = LTX_FP8_FILENAME
        assert compiled.required_model_ids == [
            LTX_FP8_MODEL_ID,
            LTX_TEXT_ENCODER_MODEL_ID,
            LTX_UPSCALER_MODEL_ID,
            LTX_CAMERA_LORA_MODEL_ID,
        ]
    else:
        assert graph["1"]["class_type"] == "UnetLoaderGGUF"
        assert graph["1"]["inputs"]["unet_name"] == LTX_GGUF_FILENAME
        assert graph["18"]["class_type"] == "VAELoader"
        assert graph["18"]["inputs"]["vae_name"] == LTX_VIDEO_VAE_FILENAME
        assert graph["2"]["class_type"] == "LTXAVTextEncoderLoader"
        assert graph["2"]["inputs"]["text_encoder"] == LTX_TEXT_ENCODER_FILENAME
        assert graph["2"]["inputs"]["ckpt_name"] == LTX_CONNECTORS_FILENAME
        assert graph["2"]["inputs"]["device"] == "cpu"
        assert compiled.resolved_params["quantization"] == "Q4_K_M"
        expected_vae_ref = ["18", 0]
        expected_audio_vae_ckpt = LTX_AUDIO_VAE_FILENAME
        expected_models = [
            LTX_GGUF_MODEL_ID,
            LTX_VIDEO_VAE_MODEL_ID,
            LTX_CONNECTORS_MODEL_ID,
            LTX_TEXT_ENCODER_MODEL_ID,
            LTX_UPSCALER_MODEL_ID,
        ]
        if audio_mode == "ltx_native":
            expected_models.append(LTX_AUDIO_VAE_MODEL_ID)
        expected_models.append(LTX_CAMERA_LORA_MODEL_ID)
        assert compiled.required_model_ids == expected_models

    assert graph["35"]["class_type"] == "LoraLoaderModelOnly"
    assert graph["35"]["inputs"]["model"] == ["1", 0]
    assert graph["35"]["inputs"]["lora_name"] == LTX_CAMERA_LORA_FILENAME
    assert compiled.resolved_params["ltx_camera_lora_applied"] is True
    assert compiled.resolved_params["ltx_camera_trigger"] == "the camera zooms in"
    assert "the camera zooms in" in graph["5"]["inputs"]["text"].lower()

    assert graph["20"]["class_type"] == "EmptyLTXVLatentVideo"
    assert graph["20"]["inputs"]["width"] == expected_stage1_dims[0]
    assert graph["20"]["inputs"]["height"] == expected_stage1_dims[1]
    assert graph["20"]["inputs"]["length"] == compiled.resolved_params["frame_count"]

    if has_start_frame:
        assert graph["4"]["class_type"] == "LoadImage"
        assert graph["4"]["inputs"]["image"] == "ltx_frame.png"
        assert graph["19"]["class_type"] == "LTXVPreprocess"
        assert graph["19"]["inputs"]["image"] == ["4", 0]
        assert graph["19"]["inputs"]["img_compression"] == LTX_DEFAULT_IMG_COMPRESSION
        assert graph["8"]["class_type"] == "LTXVImgToVideoInplace"
        assert graph["8"]["inputs"]["vae"] == expected_vae_ref
        assert graph["8"]["inputs"]["image"] == ["19", 0]
        assert graph["8"]["inputs"]["latent"] == ["20", 0]
        assert graph["8"]["inputs"]["bypass"] is False
        expected_stage1_video_latent = ["8", 0]
        assert graph["27"]["class_type"] == "LTXVImgToVideoInplace"
        assert graph["27"]["inputs"]["vae"] == expected_vae_ref
        assert graph["27"]["inputs"]["image"] == ["19", 0]
        assert graph["27"]["inputs"]["latent"] == ["26", 0]
        assert graph["27"]["inputs"]["bypass"] is False
        expected_stage2_video_latent = ["27", 0]
    else:
        for start_node_id in ("4", "19", "8", "27"):
            assert start_node_id not in graph
        expected_stage1_video_latent = ["20", 0]
        expected_stage2_video_latent = ["26", 0]

    assert graph["21"]["class_type"] == "RandomNoise"
    assert graph["21"]["inputs"]["noise_seed"] == 812
    assert graph["22"]["class_type"] == "KSamplerSelect"
    assert graph["22"]["inputs"]["sampler_name"] == "euler"
    assert graph["23"]["class_type"] == "ManualSigmas"
    assert graph["23"]["inputs"]["sigmas"] == LTX_STAGE1_SIGMAS
    assert graph["24"]["class_type"] == "CFGGuider"
    assert graph["24"]["inputs"]["model"] == ["35", 0]
    assert graph["24"]["inputs"]["cfg"] == LTX_DISTILLED_CFG
    assert graph["9"]["class_type"] == "SamplerCustomAdvanced"
    assert graph["9"]["inputs"]["sigmas"] == ["23", 0]

    assert graph["25"]["class_type"] == "LatentUpscaleModelLoader"
    assert graph["25"]["inputs"]["model_name"] == LTX_UPSCALER_FILENAME
    assert graph["26"]["class_type"] == "LTXVLatentUpsampler"
    assert graph["26"]["inputs"]["upscale_model"] == ["25", 0]
    assert graph["26"]["inputs"]["vae"] == expected_vae_ref

    assert graph["29"]["class_type"] == "RandomNoise"
    assert graph["29"]["inputs"]["noise_seed"] == 812
    assert graph["30"]["class_type"] == "KSamplerSelect"
    assert graph["30"]["inputs"]["sampler_name"] == "euler"
    assert graph["31"]["class_type"] == "ManualSigmas"
    assert graph["31"]["inputs"]["sigmas"] == LTX_STAGE2_SIGMAS
    assert graph["32"]["class_type"] == "CFGGuider"
    assert graph["32"]["inputs"]["model"] == ["35", 0]
    assert graph["32"]["inputs"]["cfg"] == LTX_DISTILLED_CFG
    assert graph["33"]["class_type"] == "SamplerCustomAdvanced"
    assert graph["33"]["inputs"]["sigmas"] == ["31", 0]

    if tier == "tier_pro_24g":
        assert graph["10"]["class_type"] == "VAEDecode"
    else:
        assert graph["10"]["class_type"] == "VAEDecodeTiled"
        assert graph["10"]["inputs"]["tile_size"] == TILED_DECODE_TILE_SIZE
    assert graph["10"]["inputs"]["vae"] == expected_vae_ref

    if audio_mode == "ltx_native":
        assert (
            "audio: ocean waves crashing softly against pier pilings"
            in graph["5"]["inputs"]["text"]
        )
        assert graph["3"]["class_type"] == "LTXVAudioVAELoader"
        assert graph["3"]["inputs"]["ckpt_name"] == expected_audio_vae_ckpt
        assert graph["14"]["class_type"] == "LTXVEmptyLatentAudio"
        assert graph["14"]["inputs"]["frames_number"] == compiled.resolved_params["frame_count"]
        assert graph["14"]["inputs"]["frame_rate"] == 16
        assert graph["14"]["inputs"]["audio_vae"] == ["3", 0]
        assert graph["15"]["class_type"] == "LTXVConcatAVLatent"
        assert graph["15"]["inputs"]["video_latent"] == expected_stage1_video_latent
        assert graph["15"]["inputs"]["audio_latent"] == ["14", 0]
        assert graph["9"]["inputs"]["latent_image"] == ["15", 0]
        assert graph["16"]["class_type"] == "LTXVSeparateAVLatent"
        assert graph["16"]["inputs"]["av_latent"] == ["9", 0]
        assert graph["26"]["inputs"]["samples"] == ["16", 0]
        assert graph["28"]["class_type"] == "LTXVConcatAVLatent"
        assert graph["28"]["inputs"]["video_latent"] == expected_stage2_video_latent
        assert graph["28"]["inputs"]["audio_latent"] == ["16", 1]
        assert graph["33"]["inputs"]["latent_image"] == ["28", 0]
        assert graph["34"]["class_type"] == "LTXVSeparateAVLatent"
        assert graph["34"]["inputs"]["av_latent"] == ["33", 0]
        assert graph["10"]["inputs"]["samples"] == ["34", 0]
        assert graph["17"]["class_type"] == "LTXVAudioVAEDecode"
        assert graph["17"]["inputs"]["samples"] == ["34", 1]
        assert graph["17"]["inputs"]["audio_vae"] == ["3", 0]
        assert graph["11"]["class_type"] == "VHS_VideoCombine"
        assert graph["11"]["inputs"]["audio"] == ["17", 0]
    else:
        for audio_node_id in ("3", "14", "15", "16", "17", "28", "34"):
            assert audio_node_id not in graph
        assert graph["9"]["inputs"]["latent_image"] == expected_stage1_video_latent
        assert graph["26"]["inputs"]["samples"] == ["9", 0]
        assert graph["33"]["inputs"]["latent_image"] == expected_stage2_video_latent
        assert graph["10"]["inputs"]["samples"] == ["33", 0]
        assert "audio" not in graph["11"]["inputs"]

    bypass_compiled = compiler.compile_i2v(
        shot=_make_shot(
            params={
                "engine_backend": "ltx_i2v",
                "audio_mode": audio_mode,
                "audio_prompt": "ocean waves crashing softly against pier pilings",
                "duration_sec": 3,
                "fps": 16,
                "aspect_ratio": "16:9",
            }
        ),
        preset=preset,
        tier=tier,
        seed=812,
        start_frame_name=start_frame_name,
        use_ltx_camera_lora=False,
    )
    assert "35" not in bypass_compiled.graph
    assert bypass_compiled.graph["24"]["inputs"]["model"] == ["1", 0]
    assert bypass_compiled.graph["32"]["inputs"]["model"] == ["1", 0]
    assert bypass_compiled.resolved_params["ltx_camera_lora_applied"] is False
    assert LTX_CAMERA_LORA_MODEL_ID not in bypass_compiled.required_model_ids


@pytest.mark.parametrize("engine_backend", _NON_LTX_BACKENDS)
def test_ltx_native_rejected_on_non_ltx_engines_in_compiler(
    repo_root: Path,
    engine_backend: EngineBackend,
) -> None:
    compiler = WorkflowCompiler(repo_root / "engine" / "workflows")
    preset = _load_presets_by_id(repo_root)["dolly_push_in"]
    source_video = "plate.mp4" if engine_backend == "recammaster_v2v" else None
    start_frame = None if engine_backend == "recammaster_v2v" else "start.png"

    with pytest.raises(RequestValidationError) as exc_info:
        compiler.compile_i2v(
            shot=_make_shot(
                params={
                    "engine_backend": engine_backend,
                    "audio_mode": "ltx_native",
                }
            ),
            preset=preset,
            tier="tier_mid_12g",
            seed=901,
            start_frame_name=start_frame,
            source_video_filename=source_video,
        )

    assert exc_info.value.error_code == "VALIDATION_ERROR"
    assert "ltx_i2v" in exc_info.value.message

    with pytest.raises(RequestValidationError):
        compiler.compile_i2v(
            shot=_make_shot(
                params={
                    "engine_backend": engine_backend,
                    "audio_mode": "unsupported_mode",
                }
            ),
            preset=preset,
            tier="tier_mid_12g",
            seed=902,
            start_frame_name=start_frame,
            source_video_filename=source_video,
        )


@pytest.mark.asyncio
async def test_ltx_native_rejected_on_non_ltx_engines_in_render_api(
    isolated_config: AppConfig,
    tmp_path: Path,
) -> None:
    clip_bytes = await _generate_synthetic_mp4_bytes(tmp_path)
    app = create_app(config=isolated_config)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "Audio Mode Guard"})
        assert proj_resp.status_code == 201
        project_id = proj_resp.json()["id"]

        video_upload = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={"file": ("plate.mp4", clip_bytes, "video/mp4")},
            data={"kind": "source_video"},
        )
        assert video_upload.status_code == 201
        source_video_asset_id = video_upload.json()["id"]

        for backend in _NON_LTX_BACKENDS:
            shot_params: dict[str, Any] = {
                "engine_backend": backend,
                "duration_sec": 3,
                "fps": 16,
            }
            if backend == "recammaster_v2v":
                shot_params["source_video_asset_id"] = source_video_asset_id

            shot_resp = await client.post(
                f"/api/v1/projects/{project_id}/shots",
                json={
                    "title": f"Reject LTX Native on {backend}",
                    "prompt": "Street lamp glow in light fog",
                    "preset_id": "dolly_push_in",
                    "params": shot_params,
                },
            )
            assert shot_resp.status_code == 201
            shot_id = shot_resp.json()["id"]

            override_params = {**shot_params, "audio_mode": "ltx_native"}
            render_resp = await client.post(
                f"/api/v1/shots/{shot_id}/render",
                json={"seed": 910, "params_override": override_params},
            )
            assert render_resp.status_code == 400
            body = render_resp.json()
            assert body["error_code"] == "VALIDATION_ERROR"
            assert "ltx_i2v" in body["message"]

            takes_resp = await client.get(f"/api/v1/shots/{shot_id}/takes")
            assert takes_resp.status_code == 200
            assert takes_resp.json() == []


@pytest.mark.asyncio
async def test_comfyui_adapter_extracts_save_audio_from_audio_output_bucket(
    tmp_path: Path,
) -> None:
    audio_only_output = {
        "audio": [
            {
                "filename": "rigslate_mmaudio_00001.flac",
                "subfolder": "audio",
                "type": "output",
            }
        ]
    }
    extracted = _extract_output_from_node_dict(audio_only_output)
    assert extracted is not None
    assert extracted[0] == OutputRef(
        filename="rigslate_mmaudio_00001.flac",
        subfolder="audio",
        kind="output",
    )

    # Video outputs outrank audio, while audio outranks static preview images.
    audio_vs_image = {
        "images": [{"filename": "preview.png", "subfolder": "", "type": "temp"}],
        "audio": [{"filename": "foley.flac", "subfolder": "audio", "type": "output"}],
    }
    extracted_audio_pref = _extract_output_from_node_dict(audio_vs_image)
    assert extracted_audio_pref is not None
    assert extracted_audio_pref[0].filename == "foley.flac"

    history_payload = {
        "prompt-audio-1": {
            "outputs": {
                "5": audio_only_output,
            }
        }
    }
    hist_ref = _extract_output_from_history(history_payload, "prompt-audio-1")
    assert hist_ref == OutputRef(
        filename="rigslate_mmaudio_00001.flac",
        subfolder="audio",
        kind="output",
    )

    flac_bytes = b"fLaC\x00\x00\x00\x22" + (b"RIGSLATE_MMAUDIO_FRAME" * 2048)
    fake_state = _FakeAudioComfyState(audio_payload=flac_bytes)
    mmaudio_graph: dict[str, Any] = {
        "1": {"class_type": "VHS_LoadVideo", "inputs": {"video": "clip.mp4"}},
        "5": {"class_type": "SaveAudio", "inputs": {"audio": ["4", 0]}},
    }

    async with _run_ephemeral_fake_audio_comfyui(fake_state) as base_url:
        adapter = ComfyUIAdapter(base_url=base_url)

        # Case 1: WebSocket executed event carries SaveAudio output under "audio".
        fake_state.next_scenario = "ws_executed"
        ws_prompt_id = await adapter.submit(mmaudio_graph, client_id="rigslate-audio-ws")
        ws_events: list[EngineEvent] = []
        async with asyncio.timeout(5.0):
            async for event in adapter.stream_events(ws_prompt_id):
                ws_events.append(event)

        assert ws_events[-1].kind == "completed"
        assert ws_events[-1].output_ref == OutputRef(
            filename="rigslate_mmaudio_00001.flac",
            subfolder="audio",
            kind="output",
        )

        fetched_flac = tmp_path / "downloaded_mmaudio.flac"
        await adapter.fetch_output(ws_events[-1].output_ref, fetched_flac)
        assert await asyncio.to_thread(fetched_flac.read_bytes) == flac_bytes
        assert fake_state.view_requests[-1] == {
            "filename": "rigslate_mmaudio_00001.flac",
            "subfolder": "audio",
            "type": "output",
        }

        # Case 2: Fast completion discovered via /history/{prompt_id} audio bucket.
        fake_state.next_scenario = "history_completed"
        hist_prompt_id = await adapter.submit(mmaudio_graph, client_id="rigslate-audio-hist")
        hist_events: list[EngineEvent] = []
        async with asyncio.timeout(5.0):
            async for event in adapter.stream_events(hist_prompt_id):
                hist_events.append(event)

        assert [ev.kind for ev in hist_events] == ["completed"]
        assert hist_events[0].output_ref == OutputRef(
            filename="rigslate_mmaudio_00001.flac",
            subfolder="audio",
            kind="output",
        )


@pytest.mark.asyncio
async def test_alembic_0002_upgrade_populate_downgrade_and_reupgrade(
    repo_root: Path,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "alembic_cycle3_roundtrip.db"
    alembic_cfg = _build_alembic_config(repo_root, db_path)

    # 1. Start at revision 0001 and verify audio_gen is disallowed before 0002.
    await asyncio.to_thread(command.upgrade, alembic_cfg, "0001_initial_schema")
    assert _query_alembic_revision(db_path) == "0001_initial_schema"
    assert "parent_shot_id" not in _query_table_columns(db_path, "shots")
    assert "has_audio" not in _query_table_columns(db_path, "takes")

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO installed_models (
                    model_id, kind, filename, local_rel_path,
                    sha256, size_bytes, license, source_url, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "mmaudio_before_upgrade",
                    "audio_gen",
                    "mmaudio_large_44k_v2_fp16.safetensors",
                    "mmaudio/mmaudio_large_44k_v2_fp16.safetensors",
                    "a" * 64,
                    2061198424,
                    "MIT",
                    "https://huggingface.co/Kijai/MMAudio_safetensors",
                    "2026-04-01T00:00:00.000000Z",
                ),
            )

        conn.execute(
            """
            INSERT INTO installed_models (
                model_id, kind, filename, local_rel_path,
                sha256, size_bytes, license, source_url, verified_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "wan21_vae_fp16",
                "vae",
                "wan_2.1_vae.safetensors",
                "vae/wan_2.1_vae.safetensors",
                "b" * 64,
                253815318,
                "Apache-2.0",
                "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "2026-04-01T00:00:00.000000Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO projects (
                id, name, slug, root_dir, default_aspect_ratio, default_fps, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "proj_mig",
                "Migration Reel",
                "migration-reel",
                str(tmp_path / "migration-reel"),
                "16:9",
                16,
                "2026-04-01T00:00:00.000000Z",
                "2026-04-01T00:00:00.000000Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO shots (
                id, project_id, title, sort_order, prompt, negative_prompt,
                preset_id, params_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "shot_root",
                "proj_mig",
                "Root Shot",
                0,
                "Opening crane shot",
                "",
                "dolly_push_in",
                "{}",
                "2026-04-01T00:00:00.000000Z",
                "2026-04-01T00:00:00.000000Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO takes (
                id, shot_id, status, tier_profile, engine_id, seed,
                workflow_hash, resolved_params_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "take_root",
                "shot_root",
                "completed",
                "tier_mid_12g",
                "mock",
                100,
                "c" * 64,
                "{}",
                "2026-04-01T00:00:00.000000Z",
            ),
        )
        conn.commit()

    # 2. Upgrade to 0002, verify new schema objects, and populate Cycle 3 rows.
    await asyncio.to_thread(command.upgrade, alembic_cfg, "0002_cycle3_audio_and_chaining")
    assert _query_alembic_revision(db_path) == "0002_cycle3_audio_and_chaining"

    shot_cols = _query_table_columns(db_path, "shots")
    take_cols = _query_table_columns(db_path, "takes")
    assert {"parent_shot_id", "parent_take_id"}.issubset(shot_cols)
    assert {"has_audio", "audio_mean_volume_db", "chain_group_id", "chain_index"}.issubset(
        take_cols
    )
    assert "idx_shots_parent_shot_id" in _query_table_indexes(db_path, "shots")
    assert "idx_takes_chain_group_id" in _query_table_indexes(db_path, "takes")

    db = Database(db_path)
    repo = Repository(db)
    preserved_vae = await repo.get_installed_model("wan21_vae_fp16")
    assert preserved_vae is not None
    assert preserved_vae["kind"] == "vae"

    audio_model = await repo.upsert_installed_model(
        {
            "model_id": "mmaudio_large_44k_v2_fp16",
            "kind": "audio_gen",
            "filename": "mmaudio_large_44k_v2_fp16.safetensors",
            "local_rel_path": "mmaudio/mmaudio_large_44k_v2_fp16.safetensors",
            "sha256": "a" * 64,
            "size_bytes": 2061198424,
            "license": "MIT",
            "source_url": "https://huggingface.co/Kijai/MMAudio_safetensors",
        }
    )
    assert audio_model["kind"] == "audio_gen"

    child_shot = await repo.create_shot(
        shot_id="shot_child",
        project_id="proj_mig",
        title="Extended Child Shot",
        parent_shot_id="shot_root",
        parent_take_id="take_root",
        prompt="Continuation from last frame",
        preset_id="dolly_push_in",
    )
    assert child_shot["parent_shot_id"] == "shot_root"
    assert child_shot["parent_take_id"] == "take_root"

    child_take = await repo.create_take(
        take_id="take_child",
        shot_id="shot_child",
        tier_profile="tier_mid_12g",
        engine_id="mock",
        seed=200,
        workflow_hash="d" * 64,
        resolved_params_json="{}",
        status="completed",
        has_audio=True,
        audio_mean_volume_db=-18.5,
        chain_group_id="chain_grp_01",
        chain_index=1,
    )
    assert child_take["has_audio"] is True
    assert child_take["audio_mean_volume_db"] == -18.5
    assert child_take["chain_group_id"] == "chain_grp_01"
    assert child_take["chain_index"] == 1

    # 3. Downgrade cleanly back to 0001.
    await asyncio.to_thread(command.downgrade, alembic_cfg, "0001_initial_schema")
    assert _query_alembic_revision(db_path) == "0001_initial_schema"
    assert "parent_shot_id" not in _query_table_columns(db_path, "shots")
    assert "parent_take_id" not in _query_table_columns(db_path, "shots")
    assert "has_audio" not in _query_table_columns(db_path, "takes")
    assert "audio_mean_volume_db" not in _query_table_columns(db_path, "takes")
    assert "chain_group_id" not in _query_table_columns(db_path, "takes")
    assert "chain_index" not in _query_table_columns(db_path, "takes")
    assert "idx_shots_parent_shot_id" not in _query_table_indexes(db_path, "shots")
    assert "idx_takes_chain_group_id" not in _query_table_indexes(db_path, "takes")

    with sqlite3.connect(db_path) as conn:
        model_ids = {
            str(row[0]) for row in conn.execute("SELECT model_id FROM installed_models;").fetchall()
        }
        assert model_ids == {"wan21_vae_fp16"}
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO installed_models (
                    model_id, kind, filename, local_rel_path,
                    sha256, size_bytes, license, source_url, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "mmaudio_rejected_at_0001",
                    "audio_gen",
                    "mmaudio_vae_44k_fp16.safetensors",
                    "mmaudio/mmaudio_vae_44k_fp16.safetensors",
                    "e" * 64,
                    610966060,
                    "MIT",
                    "https://huggingface.co/Kijai/MMAudio_safetensors",
                    "2026-04-01T00:00:00.000000Z",
                ),
            )

    # 4. Re-upgrade to 0002 to verify Cycle 3 columns, then advance to head (0003).
    await asyncio.to_thread(command.upgrade, alembic_cfg, "0002_cycle3_audio_and_chaining")
    assert _query_alembic_revision(db_path) == "0002_cycle3_audio_and_chaining"
    assert {"parent_shot_id", "parent_take_id"}.issubset(_query_table_columns(db_path, "shots"))
    assert {"has_audio", "audio_mean_volume_db", "chain_group_id", "chain_index"}.issubset(
        _query_table_columns(db_path, "takes")
    )
    await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
    assert _query_alembic_revision(db_path) == "0004_cycle6_audio_assets_and_finishing"
    assert {"parent_shot_id", "parent_take_id", "anchor_frame_asset_id"}.issubset(
        _query_table_columns(db_path, "shots")
    )
    assert {"has_audio", "audio_mean_volume_db", "chain_group_id", "chain_index"}.issubset(
        _query_table_columns(db_path, "takes")
    )
    re_inserted = await repo.upsert_installed_model(
        {
            "model_id": "mmaudio_vae_44k_fp16",
            "kind": "audio_gen",
            "filename": "mmaudio_vae_44k_fp16.safetensors",
            "local_rel_path": "mmaudio/mmaudio_vae_44k_fp16.safetensors",
            "sha256": "e" * 64,
            "size_bytes": 610966060,
            "license": "MIT",
            "source_url": "https://huggingface.co/Kijai/MMAudio_safetensors",
        }
    )
    assert re_inserted["kind"] == "audio_gen"


@pytest.mark.asyncio
async def test_worker_mmaudio_wan22_e2e_vram_eviction_progress_and_audio_persistence(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    spy_adapter = _RecordingMockAdapter(
        work_dir=isolated_config.home_dir / "spy_mmaudio_engine",
        step_delay_sec=0.005,
    )
    app = create_app(config=isolated_config, adapter=spy_adapter)
    ws_recorder = _RecordingWebSocket()

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        await app.state.rigslate.hub.connect(ws_recorder)
        try:
            proj_resp = await client.post("/api/v1/projects", json={"name": "MMAudio Wan 2.2 E2E"})
            assert proj_resp.status_code == 201
            project = proj_resp.json()
            project_id = project["id"]
            project_root = Path(project["root_dir"])

            upload_resp = await client.post(
                f"/api/v1/projects/{project_id}/assets",
                files={
                    "file": (
                        "opening.png",
                        make_png_bytes(width=320, height=180, color=(42, 94, 152)),
                        "image/png",
                    )
                },
                data={"kind": "start_frame"},
            )
            assert upload_resp.status_code == 201
            start_asset_id = upload_resp.json()["id"]

            shot_resp = await client.post(
                f"/api/v1/projects/{project_id}/shots",
                json={
                    "title": "Wan 2.2 + MMAudio Foley",
                    "start_frame_asset_id": start_asset_id,
                    "prompt": "Rainy neon Tokyo alley with puddles reflecting storefront signs",
                    "preset_id": "dolly_push_in",
                    "params": {
                        "engine_backend": "wan22_i2v",
                        "audio_mode": "mmaudio",
                        "audio_prompt": "steady rain on wet pavement and distant city hum",
                        "audio_steps": 20,
                        "audio_cfg": 4.5,
                        "duration_sec": 3,
                        "fps": 16,
                    },
                },
            )
            assert shot_resp.status_code == 201
            shot_id = shot_resp.json()["id"]

            render_resp = await client.post(
                f"/api/v1/shots/{shot_id}/render",
                json={"seed": 7001, "tier_override": "tier_mid_12g"},
            )
            assert render_resp.status_code == 202
            take_id = render_resp.json()["id"]

            completed = await _poll_take_until_terminal(client, shot_id, take_id)
            assert completed["status"] == "completed"
            assert completed["error_code"] is None
            assert completed["has_audio"] is True
            assert completed["audio_mean_volume_db"] is not None
            assert float(completed["audio_mean_volume_db"]) > -60.0
            assert completed["resolved_params"]["audio_mode"] == "mmaudio"
            assert _SHA256_HEX_RE.fullmatch(
                str(completed["resolved_params"]["audio_workflow_hash"])
            )

            # Verify strict VRAM eviction chronology: free BEFORE Stage 2 AND AFTER Stage 2.
            assert spy_adapter.events == [
                ("submit", "video"),
                ("free_memory", True),
                ("submit", "mmaudio"),
                ("free_memory", True),
            ]

            progress_events = [
                msg["payload"]
                for msg in ws_recorder.messages
                if msg["type"] == "job.progress" and msg["payload"].get("take_id") == take_id
            ]
            audio_stages = [ev for ev in progress_events if ev.get("stage") == "audio_synthesis"]
            assert len(audio_stages) >= 2
            assert any(int(ev.get("step", -1)) == 0 for ev in audio_stages)
            assert any(int(ev.get("step", 0)) >= 1 for ev in audio_stages)

            completed_broadcasts = [
                msg["payload"]
                for msg in ws_recorder.messages
                if msg["type"] == "job.state_changed"
                and msg["payload"].get("take_id") == take_id
                and msg["payload"].get("status") == "completed"
            ]
            assert len(completed_broadcasts) == 1
            assert completed_broadcasts[0]["has_audio"] is True
            assert completed_broadcasts[0]["audio_mode"] == "mmaudio"
            assert float(completed_broadcasts[0]["audio_mean_volume_db"]) > -60.0

            mp4_path = project_root / "takes" / f"{take_id}.mp4"
            sidecar_path = project_root / "takes" / f"{take_id}.json"
            assert await asyncio.to_thread(mp4_path.is_file)
            assert await asyncio.to_thread(sidecar_path.is_file)

            probe = await asyncio.to_thread(ffprobe_inspect, mp4_path)
            video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
            audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
            assert len(video_streams) == 1
            assert video_streams[0]["codec_name"] == "h264"
            assert video_streams[0]["pix_fmt"] == "yuv420p"
            assert len(audio_streams) == 1
            assert audio_streams[0]["codec_name"] == "aac"
            assert int(audio_streams[0]["channels"]) == 2
            assert int(audio_streams[0]["sample_rate"]) == 48000

            audio_vol = await detect_audio_volume(mp4_path)
            assert audio_vol["has_audio"] is True
            assert audio_vol["audible"] is True
            assert audio_vol["mean_volume_db"] is not None
            assert float(audio_vol["mean_volume_db"]) > -60.0

            luma = await verify_video_non_black(mp4_path)
            assert luma["non_black"] is True

            db_take = await app.state.rigslate.repo.get_take(take_id)
            assert db_take["has_audio"] is True
            assert db_take["audio_mean_volume_db"] is not None
            assert float(db_take["audio_mean_volume_db"]) > -60.0

            sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
            assert sidecar["has_audio"] is True
            assert sidecar["audio_mode"] == "mmaudio"
            assert float(sidecar["audio_mean_volume_db"]) > -60.0
            assert sidecar["audio_codec"] == "aac"
            assert sidecar["output"]["has_audio"] is True
            assert float(sidecar["output"]["audio_mean_volume_db"]) > -60.0
            assert (
                sidecar["resolved_params"]["audio_prompt_used"]
                == "steady rain on wet pavement and distant city hum"
            )
        finally:
            await app.state.rigslate.hub.disconnect(ws_recorder)


@pytest.mark.asyncio
async def test_worker_ltx_native_audio_e2e_audible_mp4_and_persistence(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    spy_adapter = _RecordingMockAdapter(
        work_dir=isolated_config.home_dir / "spy_ltx_native_engine",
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
        proj_resp = await client.post("/api/v1/projects", json={"name": "LTX Native Audio E2E"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        upload_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "harbor.png",
                    make_png_bytes(width=320, height=180, color=(32, 74, 118)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert upload_resp.status_code == 201
        start_asset_id = upload_resp.json()["id"]

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "LTX-2.3 Native AV Take",
                "start_frame_asset_id": start_asset_id,
                "prompt": "Coastal twilight harbor with gentle swells",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "ltx_i2v",
                    "audio_mode": "ltx_native",
                    "audio_prompt": "harbor waves slapping wooden hull and distant foghorn",
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 7002, "tier_override": "tier_pro_24g"},
        )
        assert render_resp.status_code == 202
        take_id = render_resp.json()["id"]

        completed = await _poll_take_until_terminal(client, shot_id, take_id)
        assert completed["status"] == "completed"
        assert completed["error_code"] is None
        assert completed["has_audio"] is True
        assert completed["audio_mean_volume_db"] is not None
        assert float(completed["audio_mean_volume_db"]) > -60.0
        assert completed["resolved_params"]["audio_mode"] == "ltx_native"

        # Joint AV runs in a single LTX stage with no Stage 2 MMAudio pass.
        assert spy_adapter.events == [("submit", "video")]

        mp4_path = project_root / "takes" / f"{take_id}.mp4"
        sidecar_path = project_root / "takes" / f"{take_id}.json"
        probe = await asyncio.to_thread(ffprobe_inspect, mp4_path)
        video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
        audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
        assert len(video_streams) == 1
        assert video_streams[0]["codec_name"] == "h264"
        assert video_streams[0]["pix_fmt"] == "yuv420p"
        assert len(audio_streams) == 1
        assert audio_streams[0]["codec_name"] == "aac"

        audio_vol = await detect_audio_volume(mp4_path)
        assert audio_vol["has_audio"] is True
        assert audio_vol["audible"] is True
        assert audio_vol["mean_volume_db"] is not None
        assert float(audio_vol["mean_volume_db"]) > -60.0

        db_take = await app.state.rigslate.repo.get_take(take_id)
        assert db_take["has_audio"] is True
        assert float(db_take["audio_mean_volume_db"]) > -60.0

        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["has_audio"] is True
        assert sidecar["audio_mode"] == "ltx_native"
        assert float(sidecar["audio_mean_volume_db"]) > -60.0


@pytest.mark.asyncio
async def test_worker_audio_mode_off_produces_silent_video_only_mp4(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
) -> None:
    spy_adapter = _RecordingMockAdapter(
        work_dir=isolated_config.home_dir / "spy_silent_engine",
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
        proj_resp = await client.post("/api/v1/projects", json={"name": "Silent Video E2E"})
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = project["id"]
        project_root = Path(project["root_dir"])

        upload_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "silent_start.png",
                    make_png_bytes(width=320, height=180, color=(92, 68, 128)),
                    "image/png",
                )
            },
            data={"kind": "start_frame"},
        )
        assert upload_resp.status_code == 201
        start_asset_id = upload_resp.json()["id"]

        shot_resp = await client.post(
            f"/api/v1/projects/{project_id}/shots",
            json={
                "title": "Silent Video Only Take",
                "start_frame_asset_id": start_asset_id,
                "prompt": "Minimalist studio spotlight sweep across marble sculpture",
                "preset_id": "dolly_push_in",
                "params": {
                    "engine_backend": "wan22_i2v",
                    "audio_mode": "off",
                    "enable_audio": False,
                    "upscale_2x": True,
                    "interpolate_fps": 24,
                    "duration_sec": 3,
                    "fps": 16,
                },
            },
        )
        assert shot_resp.status_code == 201
        shot_id = shot_resp.json()["id"]

        render_resp = await client.post(
            f"/api/v1/shots/{shot_id}/render",
            json={"seed": 7003, "tier_override": "tier_mid_12g"},
        )
        assert render_resp.status_code == 202
        take_id = render_resp.json()["id"]

        completed = await _poll_take_until_terminal(client, shot_id, take_id)
        assert completed["status"] == "completed"
        assert completed["error_code"] is None
        assert completed["has_audio"] is False
        assert completed["audio_mean_volume_db"] is None
        assert completed["resolved_params"]["audio_mode"] == "off"
        assert ("submit", "mmaudio") not in spy_adapter.events
        assert spy_adapter.events == [
            ("submit", "video"),
            ("free_memory", True),
            ("submit", "rife"),
            ("free_memory", True),
        ]
        assert completed["resolved_params"]["rife_applied"] is True

        mp4_path = project_root / "takes" / f"{take_id}.mp4"
        sidecar_path = project_root / "takes" / f"{take_id}.json"
        probe = await asyncio.to_thread(ffprobe_inspect, mp4_path)
        video_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
        audio_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
        assert len(video_streams) == 1
        assert video_streams[0]["codec_name"] == "h264"
        assert video_streams[0]["pix_fmt"] == "yuv420p"
        assert audio_streams == []

        audio_vol = await detect_audio_volume(mp4_path)
        assert audio_vol["has_audio"] is False
        assert audio_vol["audible"] is False
        assert audio_vol["mean_volume_db"] is None

        db_take = await app.state.rigslate.repo.get_take(take_id)
        assert db_take["has_audio"] is False
        assert db_take["audio_mean_volume_db"] is None

        sidecar = json.loads(await asyncio.to_thread(sidecar_path.read_text, encoding="utf-8"))
        assert sidecar["has_audio"] is False
        assert sidecar["audio_mode"] == "off"
        assert sidecar["audio_mean_volume_db"] is None
        assert sidecar["output"]["has_audio"] is False


def test_extra_model_paths_yaml_and_app_config_mmaudio_directory(
    tmp_path: Path,
    repo_root: Path,
) -> None:
    home_dir = tmp_path / "rigslate_home"
    models_dir = tmp_path / "models_root"
    config = AppConfig(
        engine="mock",
        home_dir=home_dir,
        projects_root=tmp_path / "projects_root",
        models_dir=models_dir,
        db_path=home_dir / "rigslate.db",
        repo_root=repo_root,
    )
    config.ensure_directories()

    mmaudio_dir = config.resolved_models_dir / "mmaudio"
    assert mmaudio_dir.is_dir()

    yaml_path = home_dir / "extra_model_paths.yaml"
    write_extra_model_paths_yaml(models_dir, yaml_path)
    parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    assert parsed["rigslate"]["mmaudio"] == "mmaudio"
