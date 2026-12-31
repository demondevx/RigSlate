"""Unit and end-to-end integration tests for the Cycle 5 Prompt-to-Film Director."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest
from rigslate_server.config import AppConfig
from rigslate_server.director.planner import (
    FINAL_STITCH_OVERHEAD_SEC,
    START_FRAME_OVERHEAD_SEC,
    compute_beat_durations,
    estimate_beat_seconds,
    plan_film_storyboard,
)
from rigslate_server.engines.mock_adapter import MockEngineAdapter
from rigslate_server.errors import RequestValidationError
from rigslate_server.main import create_app
from rigslate_server.media.ffmpeg import (
    detect_audio_volume,
    ensure_project_dirs,
    find_ffmpeg,
    probe_av_sync,
    verify_video_non_black,
)
from rigslate_server.schemas import (
    FilmJobOut,
    FilmPlanOut,
    FilmPlanRequest,
    HardwareTierId,
    PlannedShotBeat,
    ShotParams,
)

_ALL_TIERS: tuple[HardwareTierId, ...] = (
    "tier_low_8g",
    "tier_mid_12g",
    "tier_std_16g",
    "tier_pro_24g",
)
_LOW_VRAM_TIERS: tuple[HardwareTierId, ...] = ("tier_low_8g", "tier_mid_12g")
_HIGH_VRAM_TIERS: tuple[HardwareTierId, ...] = ("tier_std_16g", "tier_pro_24g")
_TERMINAL_FILM_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})


def _load_registry_preset_ids(repo_root: Path) -> set[str]:
    raw: Any = json.loads((repo_root / "registry" / "presets.json").read_text(encoding="utf-8"))
    assert isinstance(raw, list)
    return {str(entry["id"]) for entry in raw}


def _write_bytes_sync(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _read_bytes_sync(path: Path) -> bytes:
    return path.read_bytes()


def _is_file_sync(path: Path) -> bool:
    return path.is_file()


class _RecordingDirectorMockAdapter(MockEngineAdapter):
    """MockEngineAdapter double recording every submitted graph kind, payload, and client_id."""

    def __init__(
        self,
        *,
        work_dir: Path,
        step_delay_sec: float = 0.005,
        total_steps: int = 3,
    ) -> None:
        super().__init__(
            work_dir=work_dir,
            step_delay_sec=step_delay_sec,
            total_steps=total_steps,
        )
        self.submitted_client_ids: list[str] = []
        self.recorded_submissions: list[tuple[str, str, dict[str, Any]]] = []

    async def submit(self, graph: dict[str, Any], client_id: str) -> str:
        raw_meta = graph.get("_meta")
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        if meta.get("job_kind") == "start_frame":
            label = "start_frame"
        elif meta.get("kind") == "mmaudio_v2a" or meta.get("job_kind") == "mmaudio_v2a":
            label = "mmaudio"
        elif meta.get("kind") == "seedvr2_upscale" or meta.get("job_kind") == "seedvr2_upscale":
            label = "seedvr2"
        else:
            label = "video"
        self.submitted_client_ids.append(client_id)
        self.recorded_submissions.append((label, client_id, graph))
        return await super().submit(graph, client_id)


class _RecordingWebSocket:
    """In-memory WebSocket double capturing EventHub JSON messages."""

    def __init__(self) -> None:
        self.accepted = False
        self.events: list[dict[str, Any]] = []

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.events.append(dict(payload))


async def _poll_film_until_terminal(
    client: httpx.AsyncClient,
    film_id: str,
    *,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_payload: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/films/{film_id}")
        assert resp.status_code == 200
        body = dict(resp.json())
        last_payload = body
        if body.get("status") in _TERMINAL_FILM_STATUSES:
            return body
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"Film job {film_id} did not reach terminal state within {timeout_sec}s; "
        f"last={last_payload}"
    )


async def _generate_audible_mp4(
    dest_path: Path,
    *,
    duration_sec: float = 1.0,
    fps: int = 24,
    width: int = 320,
    height: int = 180,
    freq_hz: int = 440,
    volume: float = 0.25,
    color_hex: str = "24528c",
) -> Path:
    ffmpeg_bin = find_ffmpeg()
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH"
    await asyncio.to_thread(dest_path.parent.mkdir, parents=True, exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x{color_hex}:s={width}x{height}:r={fps}:d={duration_sec:.3f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq_hz}:sample_rate=48000:duration={duration_sec:.3f}",
        "-af",
        f"volume={volume:.3f},aformat=channel_layouts=stereo",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-shortest",
        str(dest_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr_bytes = await proc.communicate()
    assert proc.returncode == 0, stderr_bytes.decode("utf-8", errors="replace")
    assert await asyncio.to_thread(_is_file_sync, dest_path)
    return dest_path


@pytest.mark.parametrize(
    ("target_duration_sec", "expected_durations"),
    [
        (8, [5, 3]),
        (10, [5, 5]),
        (30, [5] * 6),
        (60, [5] * 12),
        (180, [5] * 36),
    ],
)
@pytest.mark.parametrize("tier_id", _ALL_TIERS)
def test_plan_film_storyboard_durations_presets_chaining_and_determinism(
    repo_root: Path,
    target_duration_sec: int,
    expected_durations: list[int],
    tier_id: HardwareTierId,
) -> None:
    registry_preset_ids = _load_registry_preset_ids(repo_root)
    assert compute_beat_durations(target_duration_sec) == expected_durations

    request = FilmPlanRequest(
        prompt="A lone courier crossing a rain-soaked neon bridge at dusk toward a glowing tower",
        visual_style="live_action_realism",
        target_duration_sec=target_duration_sec,
        aspect_ratio="16:9",
        output_resolution="1080p",
        upscale_engine="seedvr2_3b",
        audio_mode="mmaudio",
        audio_crossfade_ms=150,
        engine_backend="wan22_i2v",
    )

    plan = plan_film_storyboard(
        request,
        tier_id=tier_id,
        available_preset_ids=registry_preset_ids,
    )
    plan_repeat = plan_film_storyboard(
        request,
        tier_id=tier_id,
        available_preset_ids=registry_preset_ids,
    )
    plan_default_presets = plan_film_storyboard(request, tier_id=tier_id)

    assert plan == plan_repeat
    assert plan == plan_default_presets
    assert plan.tier_profile == tier_id
    assert plan.target_duration_sec == target_duration_sec
    assert plan.actual_duration_sec == target_duration_sec
    assert len(plan.shots) == len(expected_durations)
    assert [beat.duration_sec for beat in plan.shots] == expected_durations
    assert [beat.index for beat in plan.shots] == list(range(len(expected_durations)))

    for beat in plan.shots:
        assert beat.preset_id in registry_preset_ids
        assert beat.prompt.strip()
        assert beat.audio_prompt.strip()
        assert beat.estimated_seconds > 0

    for prev_beat, curr_beat in zip(plan.shots, plan.shots[1:], strict=False):
        assert prev_beat.preset_id != curr_beat.preset_id

    assert plan.shots[0].chain_from_previous is False
    assert any(not beat.chain_from_previous for beat in plan.shots)
    assert any(beat.chain_from_previous for beat in plan.shots)

    if target_duration_sec == 180:
        assert plan.shots[0].title.startswith("Act 1:")
        assert plan.shots[12].title.startswith("Act 2:")
        assert plan.shots[24].title.startswith("Act 3:")

    expected_total = sum(beat.estimated_seconds for beat in plan.shots) + FINAL_STITCH_OVERHEAD_SEC
    assert plan.estimated_total_seconds == expected_total
    assert plan.estimated_minutes_label.startswith("~")


@pytest.mark.parametrize("target_duration_sec", [8, 10, 30, 60, 180])
def test_plan_film_storyboard_honest_eta_scales_monotonically_across_tiers(
    repo_root: Path,
    target_duration_sec: int,
) -> None:
    registry_preset_ids = _load_registry_preset_ids(repo_root)
    request = FilmPlanRequest(
        prompt="Slow nocturnal patrol boat gliding past misty harbor cranes",
        target_duration_sec=target_duration_sec,
        output_resolution="1080p",
        upscale_engine="seedvr2_3b",
        audio_mode="mmaudio",
        engine_backend="wan22_i2v",
    )

    eta_by_tier: dict[HardwareTierId, int] = {}
    for tier_id in _ALL_TIERS:
        plan = plan_film_storyboard(
            request,
            tier_id=tier_id,
            available_preset_ids=registry_preset_ids,
        )
        eta_by_tier[tier_id] = plan.estimated_total_seconds

    assert (
        eta_by_tier["tier_low_8g"]
        > eta_by_tier["tier_mid_12g"]
        > eta_by_tier["tier_std_16g"]
        > eta_by_tier["tier_pro_24g"]
        > 0
    )

    # Fresh cuts pay start-frame overhead while chained beats skip start-frame generation.
    fresh_cut_sec = estimate_beat_seconds(
        tier_id="tier_mid_12g",
        engine_backend="wan22_i2v",
        duration_sec=5,
        output_resolution="1080p",
        audio_mode="mmaudio",
        upscale_engine="seedvr2_3b",
        chain_from_previous=False,
    )
    chained_beat_sec = estimate_beat_seconds(
        tier_id="tier_mid_12g",
        engine_backend="wan22_i2v",
        duration_sec=5,
        output_resolution="1080p",
        audio_mode="mmaudio",
        upscale_engine="seedvr2_3b",
        chain_from_previous=True,
    )
    assert fresh_cut_sec - chained_beat_sec == START_FRAME_OVERHEAD_SEC


def test_plan_film_storyboard_2k_vram_guard_and_backend_constraints(
    repo_root: Path,
) -> None:
    registry_preset_ids = _load_registry_preset_ids(repo_root)
    request_2k = FilmPlanRequest(
        prompt="Wide aerial reveal of coastal sea cliffs under golden twilight",
        target_duration_sec=30,
        output_resolution="2k",
        upscale_engine="seedvr2_3b",
        audio_mode="mmaudio",
        engine_backend="wan22_i2v",
    )

    for low_tier in _LOW_VRAM_TIERS:
        with pytest.raises(RequestValidationError, match="16 GB"):
            plan_film_storyboard(
                request_2k,
                tier_id=low_tier,
                available_preset_ids=registry_preset_ids,
            )

    eta_2k: dict[HardwareTierId, int] = {}
    for high_tier in _HIGH_VRAM_TIERS:
        plan_2k = plan_film_storyboard(
            request_2k,
            tier_id=high_tier,
            available_preset_ids=registry_preset_ids,
        )
        plan_1080p = plan_film_storyboard(
            request_2k.model_copy(update={"output_resolution": "1080p"}),
            tier_id=high_tier,
            available_preset_ids=registry_preset_ids,
        )
        assert plan_2k.output_resolution == "2k"
        assert len(plan_2k.shots) == 6
        assert plan_2k.estimated_total_seconds > plan_1080p.estimated_total_seconds
        eta_2k[high_tier] = plan_2k.estimated_total_seconds

    assert eta_2k["tier_std_16g"] > eta_2k["tier_pro_24g"] > 0

    invalid_audio_request = FilmPlanRequest(
        prompt="Invalid native audio backend combination",
        target_duration_sec=10,
        output_resolution="720p",
        audio_mode="ltx_native",
        engine_backend="wan22_i2v",
    )
    with pytest.raises(RequestValidationError, match="ltx_i2v"):
        plan_film_storyboard(
            invalid_audio_request,
            tier_id="tier_std_16g",
            available_preset_ids=registry_preset_ids,
        )


@pytest.mark.asyncio
async def test_films_api_plan_custom_generate_list_get_and_cancel(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
) -> None:
    # Keep mock step delay long enough so cancel runs deterministically before completion.
    adapter = _RecordingDirectorMockAdapter(
        work_dir=isolated_config.home_dir / "films_api_contract_mock",
        step_delay_sec=0.2,
    )
    app = create_app(config=isolated_config, adapter=adapter)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post("/api/v1/projects", json={"name": "Director API Contract"})
        assert proj_resp.status_code == 201
        project_id = str(proj_resp.json()["id"])

        ref_resp = await client.post(
            f"/api/v1/projects/{project_id}/assets",
            files={
                "file": (
                    "lead_portrait.png",
                    make_png_bytes(width=320, height=320, color=(92, 66, 128)),
                    "image/png",
                )
            },
            data={"kind": "character_ref"},
        )
        assert ref_resp.status_code == 201
        char_ref_id = str(ref_resp.json()["id"])

        plan_resp = await client.post(
            f"/api/v1/projects/{project_id}/films/plan",
            json={
                "prompt": "A night watchman walks through a steam-filled railway depot",
                "target_duration_sec": 30,
                "output_resolution": "1080p",
                "upscale_engine": "seedvr2_3b",
                "audio_mode": "mmaudio",
                "audio_crossfade_ms": 150,
                "character_ref_asset_ids": [char_ref_id],
                "tier_override": "tier_mid_12g",
            },
        )
        assert plan_resp.status_code == 200
        plan_out = FilmPlanOut.model_validate(plan_resp.json())
        assert plan_out.tier_profile == "tier_mid_12g"
        assert plan_out.target_duration_sec == 30
        assert plan_out.actual_duration_sec == 30
        assert plan_out.estimated_total_seconds > 0
        assert plan_out.estimated_minutes_label.startswith("~")
        assert plan_out.character_ref_asset_ids == [char_ref_id]
        assert len(plan_out.shots) == 6
        assert plan_out.shots[0].chain_from_previous is False

        custom_shots = [
            {
                "index": 0,
                "title": "Depot Entry Wide",
                "beat_role": "opening_cut",
                "prompt": "Wide low-angle view of the watchman stepping beneath arched iron beams",
                "negative_prompt": "motion smear, cropped head",
                "preset_id": "low_arc_reveal",
                "duration_sec": 5,
                "chain_from_previous": False,
                "audio_prompt": "distant locomotive hiss and echoing wet footsteps",
            },
            {
                "index": 1,
                "title": "Platform Glide",
                "beat_role": "continuous_track",
                "prompt": (
                    "Continuous lateral glide following the lantern glow past vintage railcars"
                ),
                "negative_prompt": "flickering lantern, lens flare",
                "preset_id": "orbit_ccw_180",
                "duration_sec": 3,
                "chain_from_previous": True,
                "audio_prompt": "steady gravel footsteps and metallic rail resonance",
            },
            {
                "index": 2,
                "title": "Signal Tower Snap",
                "beat_role": "closing_cut",
                "prompt": "Crisp closing angle up toward the illuminated signal tower clock",
                "negative_prompt": "soft focus, distortion",
                "preset_id": "whip_pan_right",
                "duration_sec": 3,
                "chain_from_previous": False,
                "audio_prompt": "chime echo and soft night wind across steel rafters",
            },
        ]

        gen_resp = await client.post(
            f"/api/v1/projects/{project_id}/films/generate",
            json={
                "title": "Night Depot Cut",
                "prompt": "A night watchman walks through a steam-filled railway depot",
                "target_duration_sec": 11,
                "output_resolution": "1080p",
                "upscale_engine": "seedvr2_3b",
                "audio_mode": "mmaudio",
                "audio_crossfade_ms": 150,
                "character_ref_asset_ids": [char_ref_id],
                "tier_override": "tier_mid_12g",
                "shots": custom_shots,
            },
        )
        assert gen_resp.status_code == 202
        created_job = FilmJobOut.model_validate(gen_resp.json())
        film_id = created_job.id
        assert created_job.title == "Night Depot Cut"
        assert created_job.status == "queued"
        assert created_job.total_shots_count == 3
        assert created_job.character_ref_asset_ids == [char_ref_id]
        assert created_job.estimated_total_seconds > 0
        assert len(created_job.plan) == 3

        for expected_shot, saved_beat in zip(custom_shots, created_job.plan, strict=True):
            assert saved_beat.title == expected_shot["title"]
            assert saved_beat.beat_role == expected_shot["beat_role"]
            assert saved_beat.prompt == expected_shot["prompt"]
            assert saved_beat.negative_prompt == expected_shot["negative_prompt"]
            assert saved_beat.preset_id == expected_shot["preset_id"]
            assert saved_beat.duration_sec == expected_shot["duration_sec"]
            assert saved_beat.chain_from_previous is expected_shot["chain_from_previous"]
            assert saved_beat.audio_prompt == expected_shot["audio_prompt"]

        get_resp = await client.get(f"/api/v1/films/{film_id}")
        assert get_resp.status_code == 200
        fetched_job = FilmJobOut.model_validate(get_resp.json())
        assert fetched_job.id == film_id
        assert [beat.prompt for beat in fetched_job.plan] == [s["prompt"] for s in custom_shots]
        assert [beat.preset_id for beat in fetched_job.plan] == [
            s["preset_id"] for s in custom_shots
        ]
        assert [beat.chain_from_previous for beat in fetched_job.plan] == [False, True, False]

        list_resp = await client.get(f"/api/v1/projects/{project_id}/films")
        assert list_resp.status_code == 200
        listed_jobs = [FilmJobOut.model_validate(item) for item in list_resp.json()]
        assert [job.id for job in listed_jobs] == [film_id]

        cancel_resp = await client.post(f"/api/v1/films/{film_id}/cancel")
        assert cancel_resp.status_code == 200
        cancelled_job = FilmJobOut.model_validate(cancel_resp.json())
        assert cancelled_job.status == "cancelled"
        assert cancelled_job.completed_at is not None


@pytest.mark.asyncio
async def test_films_api_enforces_404_400_403_and_409_error_contracts(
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
        proj_a = (await client.post("/api/v1/projects", json={"name": "Project Alpha"})).json()
        proj_b = (await client.post("/api/v1/projects", json={"name": "Project Beta"})).json()
        project_a_id = str(proj_a["id"])
        project_b_id = str(proj_b["id"])

        png_bytes = make_png_bytes(width=320, height=180, color=(46, 98, 134))
        foreign_char_ref = (
            await client.post(
                f"/api/v1/projects/{project_b_id}/assets",
                files={"file": ("foreign_actor.png", png_bytes, "image/png")},
                data={"kind": "character_ref"},
            )
        ).json()
        wrong_kind_start_frame = (
            await client.post(
                f"/api/v1/projects/{project_a_id}/assets",
                files={"file": ("not_a_portrait.png", png_bytes, "image/png")},
                data={"kind": "start_frame"},
            )
        ).json()

        valid_plan_body: dict[str, Any] = {
            "prompt": "A wooden sailboat cutting through fog at first light",
            "target_duration_sec": 15,
            "output_resolution": "1080p",
            "tier_override": "tier_mid_12g",
        }

        # 404 on missing project and missing film routes.
        for method, url, payload in (
            ("POST", "/api/v1/projects/proj_missing_01/films/plan", valid_plan_body),
            ("POST", "/api/v1/projects/proj_missing_01/films/generate", valid_plan_body),
            ("GET", "/api/v1/projects/proj_missing_01/films", None),
            ("GET", "/api/v1/films/film_missing_01", None),
            ("POST", "/api/v1/films/film_missing_01/resume", None),
            ("POST", "/api/v1/films/film_missing_01/cancel", None),
        ):
            resp = await client.request(method, url, json=payload)
            assert resp.status_code == 404, (
                f"Expected 404 for {method} {url}, got {resp.status_code}"
            )
            assert resp.json()["error_code"] == "NOT_FOUND"

        # Cross-project character ref asset is rejected with ownership error (403), and
        # non-character_ref asset kind is rejected with validation error (400).
        for endpoint in ("plan", "generate"):
            foreign_resp = await client.post(
                f"/api/v1/projects/{project_a_id}/films/{endpoint}",
                json={
                    **valid_plan_body,
                    "character_ref_asset_ids": [foreign_char_ref["id"]],
                },
            )
            assert foreign_resp.status_code == 403
            assert foreign_resp.json()["error_code"] == "OWNERSHIP_MISMATCH"

            wrong_kind_resp = await client.post(
                f"/api/v1/projects/{project_a_id}/films/{endpoint}",
                json={
                    **valid_plan_body,
                    "character_ref_asset_ids": [wrong_kind_start_frame["id"]],
                },
            )
            assert wrong_kind_resp.status_code == 400
            assert wrong_kind_resp.json()["error_code"] == "VALIDATION_ERROR"

            # 2K on 12 GB and 8 GB tiers must fail with 400 VALIDATION_ERROR.
            for low_tier in _LOW_VRAM_TIERS:
                vram_resp = await client.post(
                    f"/api/v1/projects/{project_a_id}/films/{endpoint}",
                    json={
                        **valid_plan_body,
                        "output_resolution": "2k",
                        "tier_override": low_tier,
                    },
                )
                assert vram_resp.status_code == 400
                assert vram_resp.json()["error_code"] == "VALIDATION_ERROR"
                assert "16 GB" in vram_resp.json()["message"]

        # Unknown preset in custom shots fails with 400 INVALID_PRESET.
        bad_preset_resp = await client.post(
            f"/api/v1/projects/{project_a_id}/films/generate",
            json={
                **valid_plan_body,
                "shots": [
                    {
                        "index": 0,
                        "title": "Invalid Preset Shot",
                        "beat_role": "opening",
                        "prompt": "Wide skyline establishing beat",
                        "preset_id": "nonexistent_camera_rig",
                        "duration_sec": 5,
                        "chain_from_previous": False,
                    }
                ],
            },
        )
        assert bad_preset_resp.status_code == 400
        assert bad_preset_resp.json()["error_code"] == "INVALID_PRESET"

        # Seed a completed film job and assert 409 CONFLICT on both cancel and resume.
        completed_row = await app.state.rigslate.repo.create_film_job(
            film_job_id="film_completed_lock",
            project_id=project_a_id,
            title="Already Delivered Cut",
            prompt="Completed film job used to verify 409 immutability",
            target_duration_sec=15,
            status="completed",
            current_shot_index=3,
            completed_shots_count=3,
            total_shots_count=3,
            completed_at="2026-04-15T10:00:00.000000Z",
        )
        completed_id = str(completed_row["id"])

        for action in ("cancel", "resume"):
            conflict_resp = await client.post(f"/api/v1/films/{completed_id}/{action}")
            assert conflict_resp.status_code == 409
            assert conflict_resp.json()["error_code"] == "CONFLICT"

        check_after = await client.get(f"/api/v1/films/{completed_id}")
        assert check_after.status_code == 200
        assert check_after.json()["status"] == "completed"


@pytest.mark.asyncio
async def test_e2e_unattended_one_prompt_3_shot_film_1080p_seedvr2_mmaudio_and_cielab_chain(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
    tmp_path: Path,
) -> None:
    adapter = _RecordingDirectorMockAdapter(
        work_dir=isolated_config.home_dir / "director_e2e_mock",
        step_delay_sec=0.005,
        total_steps=3,
    )
    app = create_app(config=isolated_config, adapter=adapter)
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
            proj_resp = await client.post(
                "/api/v1/projects",
                json={"name": "One-Prompt Director 1080p E2E"},
            )
            assert proj_resp.status_code == 201
            project_id = str(proj_resp.json()["id"])

            portrait_resp = await client.post(
                f"/api/v1/projects/{project_id}/assets",
                files={
                    "file": (
                        "courier_portrait.png",
                        make_png_bytes(width=320, height=320, color=(74, 92, 138)),
                        "image/png",
                    )
                },
                data={"kind": "character_ref"},
            )
            assert portrait_resp.status_code == 201
            char_ref_asset = portrait_resp.json()
            char_ref_id = str(char_ref_asset["id"])
            char_ref_filename = Path(str(char_ref_asset["rel_path"])).name

            # 15s deterministically compiles to 3 shots: cut -> CIELAB-chained beat -> cut.
            gen_resp = await client.post(
                f"/api/v1/projects/{project_id}/films/generate",
                json={
                    "prompt": (
                        "A lone courier crossing a rain-soaked neon bridge at dusk "
                        "toward a glowing tower"
                    ),
                    "visual_style": "live_action_realism",
                    "target_duration_sec": 15,
                    "aspect_ratio": "16:9",
                    "output_resolution": "1080p",
                    "upscale_engine": "seedvr2_3b",
                    "audio_mode": "mmaudio",
                    "audio_crossfade_ms": 150,
                    "engine_backend": "wan22_i2v",
                    "character_ref_asset_ids": [char_ref_id],
                    "tier_override": "tier_mid_12g",
                },
            )
            assert gen_resp.status_code == 202
            queued_film = gen_resp.json()
            film_id = str(queued_film["id"])
            assert queued_film["total_shots_count"] == 3
            assert [beat["chain_from_previous"] for beat in queued_film["plan"]] == [
                False,
                True,
                False,
            ]

            completed_film = await _poll_film_until_terminal(client, film_id, timeout_sec=120.0)
            assert completed_film["status"] == "completed", (
                f"Expected completed film, got error={completed_film.get('error_message')}"
            )
            assert completed_film["error_message"] is None
            assert completed_film["completed_at"] is not None
            assert completed_film["completed_shots_count"] == 3
            assert completed_film["total_shots_count"] == 3
            assert completed_film["current_shot_index"] == 3
            assert len(completed_film["shot_ids"]) == 3
            assert len(set(completed_film["shot_ids"])) == 3

            export_asset_id = completed_film["final_export_asset_id"]
            export_url = completed_film["final_export_url"]
            assert isinstance(export_asset_id, str) and export_asset_id
            assert export_url == f"/media/{project_id}/{export_asset_id}"

            shots_resp = await client.get(f"/api/v1/projects/{project_id}/shots")
            assert shots_resp.status_code == 200
            shots = shots_resp.json()
            assert len(shots) == 3
            assert [shot["id"] for shot in shots] == completed_film["shot_ids"]

            hero_takes_by_index: list[dict[str, Any]] = []
            for shot in shots:
                assert shot["hero_take_id"] is not None
                assert shot["params"]["character_ref_asset_ids"] == [char_ref_id]

                takes_resp = await client.get(f"/api/v1/shots/{shot['id']}/takes")
                assert takes_resp.status_code == 200
                takes = takes_resp.json()
                assert len(takes) == 1
                hero_take = takes[0]
                assert hero_take["id"] == shot["hero_take_id"]
                assert hero_take["status"] == "completed"
                assert hero_take["has_audio"] is True
                assert hero_take["resolved_params"]["seedvr2_applied"] is True
                assert hero_take["resolved_params"]["upscaled_width"] == 1920
                assert hero_take["resolved_params"]["upscaled_height"] == 1080
                assert hero_take["resolved_params"]["audio_mode"] == "mmaudio"
                hero_takes_by_index.append(hero_take)

            shot_0, shot_1, shot_2 = shots[0], shots[1], shots[2]

            # Shot 0 is a fresh opening cut establishing the anchor frame.
            assert shot_0["parent_shot_id"] is None
            assert shot_0["parent_take_id"] is None
            assert shot_0["start_frame_asset_id"] is not None
            assert shot_0["anchor_frame_asset_id"] == shot_0["start_frame_asset_id"]

            # Shot 1 chains from Shot 0 with inherited anchor frame and CIELAB drift metrics.
            assert shot_1["parent_shot_id"] == shot_0["id"]
            assert shot_1["parent_take_id"] == shot_0["hero_take_id"]
            assert shot_1["anchor_frame_asset_id"] == shot_0["anchor_frame_asset_id"]
            assert shot_1["start_frame_asset_id"] != shot_0["start_frame_asset_id"]

            drift_correction = hero_takes_by_index[1]["resolved_params"].get("drift_correction")
            assert isinstance(drift_correction, dict)
            assert isinstance(drift_correction.get("delta_e_before"), (int, float))
            assert isinstance(drift_correction.get("delta_e_after"), (int, float))
            assert float(drift_correction["delta_e_before"]) >= 0.0
            assert float(drift_correction["delta_e_after"]) >= 0.0
            assert drift_correction.get("strength") == pytest.approx(0.65, abs=1e-4)

            # Shot 2 is a fresh cut with a new start frame and propagated character ref.
            assert shot_2["parent_shot_id"] is None
            assert shot_2["parent_take_id"] is None
            assert shot_2["start_frame_asset_id"] not in {
                shot_0["start_frame_asset_id"],
                shot_1["start_frame_asset_id"],
            }
            assert shot_2["anchor_frame_asset_id"] == shot_2["start_frame_asset_id"]

            # Start frames run only for fresh cuts (Beat 0 and Beat 2) and pass the portrait ref.
            start_frame_graphs = [
                graph for label, _, graph in adapter.recorded_submissions if label == "start_frame"
            ]
            assert len(start_frame_graphs) == 2
            for sf_graph in start_frame_graphs:
                ref_filenames = sf_graph["_meta"].get("character_ref_filenames")
                assert isinstance(ref_filenames, list)
                assert char_ref_filename in ref_filenames

            assert sum(1 for label, _, _ in adapter.recorded_submissions if label == "video") == 3
            assert sum(1 for label, _, _ in adapter.recorded_submissions if label == "mmaudio") == 3
            assert sum(1 for label, _, _ in adapter.recorded_submissions if label == "seedvr2") == 3

            film_completed_events = [
                ev
                for ev in ws_recorder.events
                if ev["type"] == "film.completed" and ev["payload"].get("film_id") == film_id
            ]
            assert len(film_completed_events) == 1
            assert film_completed_events[0]["payload"]["final_export_url"] == export_url

            # Download final stitched MP4 via public media endpoint and probe video + audio + sync.
            media_resp = await client.get(export_url)
            assert media_resp.status_code == 200
            assert media_resp.headers["content-type"] == "video/mp4"
            assert len(media_resp.content) > 0

            downloaded_mp4 = tmp_path / "e2e_final_film_1080p.mp4"
            await asyncio.to_thread(_write_bytes_sync, downloaded_mp4, media_resp.content)

            probe = await asyncio.to_thread(ffprobe_inspect, downloaded_mp4)
            video_streams = [
                stream for stream in probe.get("streams", []) if stream.get("codec_type") == "video"
            ]
            audio_streams = [
                stream for stream in probe.get("streams", []) if stream.get("codec_type") == "audio"
            ]
            assert len(video_streams) == 1
            assert video_streams[0]["codec_name"] == "h264"
            assert video_streams[0]["pix_fmt"] == "yuv420p"
            assert int(video_streams[0]["width"]) == 1920
            assert int(video_streams[0]["height"]) == 1080

            assert len(audio_streams) == 1
            assert audio_streams[0]["codec_name"] == "aac"

            audio_vol = await detect_audio_volume(downloaded_mp4)
            assert audio_vol["has_audio"] is True
            assert audio_vol["audible"] is True
            assert audio_vol["codec_name"] == "aac"
            assert audio_vol["mean_volume_db"] is not None
            assert float(audio_vol["mean_volume_db"]) > -60.0

            av_sync = await probe_av_sync(downloaded_mp4)
            assert av_sync["has_audio"] is True
            assert av_sync["av_sync_delta_ms"] is not None
            assert float(av_sync["av_sync_delta_ms"]) <= 40.0

            luma = await verify_video_non_black(downloaded_mp4)
            assert luma["non_black"] is True
        finally:
            await app.state.rigslate.hub.disconnect(ws_recorder)


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_status", ["paused", "failed", "cancelled"])
async def test_resume_paused_failed_or_cancelled_film_without_duplicating_shot_1(
    isolated_config: AppConfig,
    make_png_bytes: Callable[..., bytes],
    ffprobe_inspect: Callable[[Path], dict[str, Any]],
    tmp_path: Path,
    initial_status: Literal["paused", "failed", "cancelled"],
) -> None:
    adapter = _RecordingDirectorMockAdapter(
        work_dir=isolated_config.home_dir / f"resume_{initial_status}_mock",
        step_delay_sec=0.005,
        total_steps=3,
    )
    app = create_app(config=isolated_config, adapter=adapter)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8420",
        ) as client,
    ):
        proj_resp = await client.post(
            "/api/v1/projects",
            json={"name": f"Resume {initial_status.title()} Film"},
        )
        assert proj_resp.status_code == 201
        project = proj_resp.json()
        project_id = str(project["id"])
        project_root = Path(str(project["root_dir"]))
        await ensure_project_dirs(project_root)

        repo = app.state.rigslate.repo

        # Pre-seed Shot 1 with a real start frame and completed audible MP4 take on disk.
        sf1_rel = "inputs/frames/shot1_anchor.png"
        sf1_path = project_root / sf1_rel
        sf1_bytes = make_png_bytes(width=320, height=180, color=(42, 84, 136))
        await asyncio.to_thread(_write_bytes_sync, sf1_path, sf1_bytes)
        sf1_asset = await repo.create_asset(
            asset_id="asset_sf1_resume",
            project_id=project_id,
            kind="start_frame",
            rel_path=sf1_rel,
            sha256=hashlib.sha256(sf1_bytes).hexdigest(),
            width=320,
            height=180,
            file_size_bytes=len(sf1_bytes),
        )

        shot1_mp4_rel = "takes/take_shot1_prior.mp4"
        shot1_mp4_path = project_root / shot1_mp4_rel
        await _generate_audible_mp4(
            shot1_mp4_path,
            duration_sec=1.0,
            fps=24,
            width=832,
            height=480,
            freq_hz=330,
            color_hex="2a528a",
        )
        shot1_mp4_bytes = await asyncio.to_thread(_read_bytes_sync, shot1_mp4_path)
        shot1_mp4_asset = await repo.create_asset(
            asset_id="asset_take1_prior",
            project_id=project_id,
            kind="rendered_take",
            rel_path=shot1_mp4_rel,
            sha256=hashlib.sha256(shot1_mp4_bytes).hexdigest(),
            width=832,
            height=480,
            duration_ms=1000,
            fps=24.0,
            file_size_bytes=len(shot1_mp4_bytes),
        )

        shot1_params_json = ShotParams(
            duration_sec=3,
            aspect_ratio="16:9",
            fps=16,
            engine_backend="wan22_i2v",
            audio_mode="mmaudio",
            enable_audio=True,
            output_resolution="480p",
            upscale_engine="seedvr2_3b",
        ).model_dump_json()

        shot1_row = await repo.create_shot(
            shot_id="shot_resume_01",
            project_id=project_id,
            title="Act 1 Opening Wide",
            start_frame_asset_id=str(sf1_asset["id"]),
            anchor_frame_asset_id=str(sf1_asset["id"]),
            prompt="Opening wide harbor vista at dawn",
            preset_id="crane_up_reveal",
            params_json=shot1_params_json,
        )
        shot1_id = str(shot1_row["id"])

        prior_take = await repo.create_take(
            take_id="take_shot1_prior",
            shot_id=shot1_id,
            tier_profile="tier_mid_12g",
            engine_id="mock",
            seed=901,
            workflow_hash="a" * 64,
            resolved_params_json=json.dumps(
                {
                    "marker": "shot1_precompleted",
                    "duration_sec": 3,
                    "fps": 16,
                }
            ),
            status="completed",
            has_audio=True,
            audio_mean_volume_db=-18.0,
        )
        await repo.update_take(
            str(prior_take["id"]),
            {
                "asset_id": str(shot1_mp4_asset["id"]),
                "render_duration_ms": 4321,
                "completed_at": "2026-04-15T09:00:00.000000Z",
            },
        )
        await repo.update_shot(shot1_id, {"hero_take_id": str(prior_take["id"])})

        beats = [
            PlannedShotBeat(
                index=0,
                title="Act 1 Opening Wide",
                beat_role="establishing_wide",
                prompt="Opening wide harbor vista at dawn",
                preset_id="crane_up_reveal",
                duration_sec=3,
                chain_from_previous=False,
                audio_prompt="distant harbor foghorn and gentle waves",
                estimated_seconds=60,
            ),
            PlannedShotBeat(
                index=1,
                title="Act 2 Chained Track",
                beat_role="action_tracking",
                prompt="Continuous lateral track along the wet stone pier",
                preset_id="truck_right",
                duration_sec=3,
                chain_from_previous=True,
                audio_prompt="steady waves against stone pier and footsteps",
                estimated_seconds=52,
            ),
            PlannedShotBeat(
                index=2,
                title="Act 3 Closing Pull-Back",
                beat_role="pull_back_reveal",
                prompt="Fresh pull-back reveal over the lighthouse headland",
                preset_id="dolly_pull_out",
                duration_sec=3,
                chain_from_previous=False,
                audio_prompt="open coastal breeze and fading gull calls",
                estimated_seconds=60,
            ),
        ]

        film_id = f"film_resume_{initial_status}"
        await repo.create_film_job(
            film_job_id=film_id,
            project_id=project_id,
            title="Harbor Resume Proof",
            prompt="Dawn sequence across the coastal harbor",
            visual_style="live_action_realism",
            target_duration_sec=9,
            aspect_ratio="16:9",
            output_resolution="480p",
            upscale_engine="seedvr2_3b",
            audio_mode="mmaudio",
            audio_crossfade_ms=150,
            engine_backend="wan22_i2v",
            plan=beats,
            shot_ids=[shot1_id],
            status=initial_status,
            current_shot_index=1,
            completed_shots_count=1,
            total_shots_count=3,
            estimated_total_seconds=174,
            error_message=(
                "Simulated transient error on beat 2" if initial_status == "failed" else None
            ),
            completed_at=("2026-04-15T09:05:00.000000Z" if initial_status == "cancelled" else None),
        )

        # Resume the paused, failed, or cancelled film job via REST API.
        resume_resp = await client.post(f"/api/v1/films/{film_id}/resume")
        assert resume_resp.status_code == 200
        resumed_payload = resume_resp.json()
        assert resumed_payload["status"] == "queued"
        assert resumed_payload["error_message"] is None
        assert resumed_payload["completed_at"] is None

        completed_film = await _poll_film_until_terminal(client, film_id, timeout_sec=90.0)
        assert completed_film["status"] == "completed", (
            f"Resume failed with error={completed_film.get('error_message')}"
        )
        assert completed_film["completed_shots_count"] == 3
        assert completed_film["total_shots_count"] == 3
        assert len(completed_film["shot_ids"]) == 3
        assert completed_film["shot_ids"][0] == shot1_id
        assert completed_film["final_export_asset_id"] is not None
        assert (
            completed_film["final_export_url"]
            == f"/media/{project_id}/{completed_film['final_export_asset_id']}"
        )

        # Verify Shot 1 was NEVER re-rendered or duplicated.
        shot1_takes_resp = await client.get(f"/api/v1/shots/{shot1_id}/takes")
        assert shot1_takes_resp.status_code == 200
        shot1_takes = shot1_takes_resp.json()
        assert len(shot1_takes) == 1
        untouched_take = shot1_takes[0]
        assert untouched_take["id"] == "take_shot1_prior"
        assert untouched_take["asset_id"] == str(shot1_mp4_asset["id"])
        assert untouched_take["render_duration_ms"] == 4321
        assert untouched_take["completed_at"] == "2026-04-15T09:00:00.000000Z"
        assert untouched_take["resolved_params"]["marker"] == "shot1_precompleted"

        assert all("take_shot1_prior" not in cid for cid in adapter.submitted_client_ids)
        # Only Beat 2 needed a new start frame (Beat 0 completed, Beat 1 chained from Shot 1).
        assert sum(1 for label, _, _ in adapter.recorded_submissions if label == "start_frame") == 1
        assert sum(1 for label, _, _ in adapter.recorded_submissions if label == "video") == 2
        assert sum(1 for label, _, _ in adapter.recorded_submissions if label == "mmaudio") == 2

        # Verify Shot 2 chained off Shot 1's pre-completed take and Shot 3 rendered cleanly.
        shots_resp = await client.get(f"/api/v1/projects/{project_id}/shots")
        assert shots_resp.status_code == 200
        all_shots = shots_resp.json()
        assert len(all_shots) == 3
        assert [s["id"] for s in all_shots] == completed_film["shot_ids"]

        shot2, shot3 = all_shots[1], all_shots[2]
        assert shot2["parent_shot_id"] == shot1_id
        assert shot2["parent_take_id"] == "take_shot1_prior"
        assert shot2["anchor_frame_asset_id"] == str(sf1_asset["id"])
        assert shot2["hero_take_id"] is not None

        shot2_takes = (await client.get(f"/api/v1/shots/{shot2['id']}/takes")).json()
        assert len(shot2_takes) == 1
        assert isinstance(shot2_takes[0]["resolved_params"].get("drift_correction"), dict)

        assert shot3["parent_shot_id"] is None
        assert shot3["hero_take_id"] is not None

        # Verify exported final film streams cleanly and has valid video + audible synced audio.
        export_resp = await client.get(str(completed_film["final_export_url"]))
        assert export_resp.status_code == 200
        assert export_resp.headers["content-type"] == "video/mp4"
        resumed_mp4 = tmp_path / f"resumed_{initial_status}_film.mp4"
        await asyncio.to_thread(_write_bytes_sync, resumed_mp4, export_resp.content)

        probe = await asyncio.to_thread(ffprobe_inspect, resumed_mp4)
        video_streams = [
            stream for stream in probe.get("streams", []) if stream.get("codec_type") == "video"
        ]
        audio_streams = [
            stream for stream in probe.get("streams", []) if stream.get("codec_type") == "audio"
        ]
        assert len(video_streams) == 1
        assert video_streams[0]["codec_name"] == "h264"
        assert len(audio_streams) == 1
        assert audio_streams[0]["codec_name"] == "aac"

        audio_vol = await detect_audio_volume(resumed_mp4)
        assert audio_vol["has_audio"] is True
        assert audio_vol["audible"] is True
        assert audio_vol["mean_volume_db"] is not None
        assert float(audio_vol["mean_volume_db"]) > -60.0

        av_sync = await probe_av_sync(resumed_mp4)
        assert av_sync["has_audio"] is True
        assert av_sync["av_sync_delta_ms"] is not None
        assert float(av_sync["av_sync_delta_ms"]) <= 40.0

        # Once completed, resuming or cancelling again must fail with 409 CONFLICT.
        assert (await client.post(f"/api/v1/films/{film_id}/resume")).status_code == 409
        assert (await client.post(f"/api/v1/films/{film_id}/cancel")).status_code == 409
