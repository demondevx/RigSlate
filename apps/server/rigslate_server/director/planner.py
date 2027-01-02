"""Deterministic local cinema grammar planner and calibrated render ETA estimator."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rigslate_server.audio.kokoro_tts import KOKORO_VOICES
from rigslate_server.compiler.workflow_compiler import build_grounded_ambient_audio_prompt
from rigslate_server.errors import RequestValidationError
from rigslate_server.schemas import (
    AudioMode,
    EngineBackend,
    FilmPlanOut,
    FilmPlanRequest,
    HardwareTierId,
    OutputResolution,
    PlannedShotBeat,
    UpscaleEngine,
)

MAX_FILM_SHOTS = 36
START_FRAME_OVERHEAD_SEC = 8
FINAL_STITCH_OVERHEAD_SEC = 2
VOICEOVER_SYNTHESIS_OVERHEAD_SEC = 4
MUSIC_GEN_OVERHEAD_HIGH_VRAM_SEC = 22
MUSIC_GEN_OVERHEAD_LOW_VRAM_SEC = 45
_KNOWN_KOKORO_VOICE_IDS: frozenset[str] = frozenset(profile.voice_id for profile in KOKORO_VOICES)
_SHORT_BEAT_DURATION_SCALE = 0.65
_MAX_CORE_PROMPT_CHARS = 1600
_MAX_AUDIO_PROMPT_CHARS = 950
_MAX_TITLE_CHARS = 80
_LOW_VRAM_TIERS: frozenset[HardwareTierId] = frozenset({"tier_low_8g", "tier_mid_12g"})
_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n;]+")
_WHITESPACE_RE = re.compile(r"\s+")
_TITLE_STOP_PREFIX_RE = re.compile(
    r"^(?:a\s+cinematic\s+shot\s+of|a\s+shot\s+of|a\s+scene\s+of|film\s+about|video\s+of)\s+",
    re.IGNORECASE,
)

BeatDurationSec = Literal[3, 5]


@dataclass(frozen=True, slots=True)
class _TierTimingProfile:
    wan_5s: int
    ltx_5s: int
    mmaudio_5s: int
    seedvr2_1080p_5s: int
    seedvr2_2k_5s: int


_TIER_TIMING_PROFILES: dict[HardwareTierId, _TierTimingProfile] = {
    "tier_low_8g": _TierTimingProfile(
        wan_5s=110,
        ltx_5s=95,
        mmaudio_5s=18,
        seedvr2_1080p_5s=45,
        seedvr2_2k_5s=72,
    ),
    "tier_mid_12g": _TierTimingProfile(
        wan_5s=85,
        ltx_5s=70,
        mmaudio_5s=14,
        seedvr2_1080p_5s=35,
        seedvr2_2k_5s=56,
    ),
    "tier_std_16g": _TierTimingProfile(
        wan_5s=55,
        ltx_5s=45,
        mmaudio_5s=10,
        seedvr2_1080p_5s=25,
        seedvr2_2k_5s=40,
    ),
    "tier_pro_24g": _TierTimingProfile(
        wan_5s=32,
        ltx_5s=26,
        mmaudio_5s=8,
        seedvr2_1080p_5s=18,
        seedvr2_2k_5s=28,
    ),
}


@dataclass(frozen=True, slots=True)
class _BeatTemplate:
    title: str
    beat_role: str
    preset_id: str
    chain_from_previous: bool
    framing_prefix: str
    framing_suffix: str
    audio_cue: str
    fallback_presets: tuple[str, ...] = ()


VERIFIED_PRESET_IDS: tuple[str, ...] = (
    "crane_up_reveal",
    "dolly_push_in",
    "truck_right",
    "orbit_cw_180",
    "rack_focus_push",
    "dolly_pull_out",
    "low_arc_reveal",
    "truck_left",
    "follow_behind",
    "orbit_ccw_180",
    "pan_right",
    "crane_down_land",
)

_ESTABLISHING_PUSH_TEMPLATE = _BeatTemplate(
    title="Establishing Push-In",
    beat_role="establishing_push_in",
    preset_id="dolly_push_in",
    chain_from_previous=False,
    framing_prefix="Establishing forward dolly composition introducing the setting and subject:",
    framing_suffix="Clean spatial geography, centered focus, deliberate opening cadence.",
    audio_cue="open environmental room tone with balanced spatial depth",
    fallback_presets=("crane_up_reveal", "low_arc_reveal"),
)

_CONTINUOUS_HERO_ORBIT_TEMPLATE = _BeatTemplate(
    title="Continuous Hero Orbit",
    beat_role="continuous_hero_orbit",
    preset_id="orbit_cw_180",
    chain_from_previous=True,
    framing_prefix="Seamless curved hero orbit continuing motion around the subject:",
    framing_suffix="Preserved subject pose and wardrobe continuity, dimensional parallax.",
    audio_cue="continuous surrounding movement foley and soft air motion",
    fallback_presets=("truck_right", "orbit_ccw_180", "truck_left"),
)

_MULTI_ACT_TEMPLATES: tuple[_BeatTemplate, ...] = (
    _BeatTemplate(
        title="Establishing Wide",
        beat_role="establishing_wide",
        preset_id="crane_up_reveal",
        chain_from_previous=False,
        framing_prefix="Wide establishing perspective unveiling the full setting and scale:",
        framing_suffix="Clear environmental geography, level horizon, layered depth.",
        audio_cue="expansive wide environmental atmosphere and distant room tone",
        fallback_presets=("dolly_push_in", "low_arc_reveal"),
    ),
    _BeatTemplate(
        title="Subject Push-In",
        beat_role="subject_push_in",
        preset_id="dolly_push_in",
        chain_from_previous=False,
        framing_prefix="Medium forward framing drawing closer toward the main subject:",
        framing_suffix="Strong focal presence, clean foreground and background separation.",
        audio_cue="focused mid-range ambient sound and subtle surface foley",
        fallback_presets=("rack_focus_push", "low_arc_reveal"),
    ),
    _BeatTemplate(
        title="Action Tracking",
        beat_role="action_tracking",
        preset_id="truck_right",
        chain_from_previous=True,
        framing_prefix="Continuous lateral tracking movement staying beside the unfolding action:",
        framing_suffix="Steady parallel motion preserving posture, props, and spatial flow.",
        audio_cue="steady lateral movement foley and continuous environmental texture",
        fallback_presets=("truck_left", "follow_behind"),
    ),
    _BeatTemplate(
        title="Hero Orbit",
        beat_role="hero_orbit",
        preset_id="orbit_cw_180",
        chain_from_previous=False,
        framing_prefix="Fresh three-quarter hero angle sweeping around the subject:",
        framing_suffix="Crisp silhouette separation and three-dimensional spatial parallax.",
        audio_cue="immersive wrap-around room ambience matching subject motion",
        fallback_presets=("orbit_ccw_180", "low_arc_reveal"),
    ),
    _BeatTemplate(
        title="Dramatic Close-Up",
        beat_role="dramatic_closeup",
        preset_id="rack_focus_push",
        chain_from_previous=True,
        framing_prefix="Tight intimate close-up holding on key expression and tactile detail:",
        framing_suffix="Shallow depth isolation with smooth continuity from the prior beat.",
        audio_cue="close detailed contact foley and quiet localized air presence",
        fallback_presets=("dolly_push_in", "pan_right"),
    ),
    _BeatTemplate(
        title="Pull-Back Reveal",
        beat_role="pull_back_reveal",
        preset_id="dolly_pull_out",
        chain_from_previous=False,
        framing_prefix="Expanding backward reveal widening out to frame the broader environment:",
        framing_suffix="Balanced visual resolution anchoring subject and surroundings.",
        audio_cue="widening spatial ambience settling gently across the environment",
        fallback_presets=("crane_down_land", "crane_up_reveal"),
    ),
    _BeatTemplate(
        title="Low-Angle Rise",
        beat_role="low_angle_rise",
        preset_id="low_arc_reveal",
        chain_from_previous=False,
        framing_prefix="Low-angle rising arc looking upward to heighten dramatic scale:",
        framing_suffix="Commanding vertical composition with strong foreground depth.",
        audio_cue="resonant low-perspective environmental tone and subtle air movement",
        fallback_presets=("crane_up_reveal", "orbit_cw_180"),
    ),
    _BeatTemplate(
        title="Counter-Track Sweep",
        beat_role="counter_tracking",
        preset_id="truck_left",
        chain_from_previous=False,
        framing_prefix="Opposite-side lateral tracking angle gliding across the scene:",
        framing_suffix="Crisp multi-plane parallax and balanced horizontal framing.",
        audio_cue="directional passing ambience and measured movement foley",
        fallback_presets=("truck_right", "pan_right"),
    ),
    _BeatTemplate(
        title="Pursuit Follow",
        beat_role="pursuit_follow",
        preset_id="follow_behind",
        chain_from_previous=True,
        framing_prefix="Forward over-the-shoulder pursuit gliding steadily behind the subject:",
        framing_suffix="Unbroken forward momentum carrying motion deeper into the space.",
        audio_cue="rhythmic footsteps and forward-moving ambient surroundings",
        fallback_presets=("truck_right", "dolly_push_in"),
    ),
    _BeatTemplate(
        title="Reverse Hero Orbit",
        beat_role="reverse_orbit",
        preset_id="orbit_ccw_180",
        chain_from_previous=False,
        framing_prefix="Counter-sweeping curved hero perspective unveiling the alternate profile:",
        framing_suffix="Cohesive lighting continuity and clean central framing lock.",
        audio_cue="enveloping environmental soundscape with subtle motion shift",
        fallback_presets=("orbit_cw_180", "low_arc_reveal"),
    ),
    _BeatTemplate(
        title="Horizon Sweep",
        beat_role="horizon_pan",
        preset_id="pan_right",
        chain_from_previous=True,
        framing_prefix="Measured horizontal sweep connecting subject action to the wider backdrop:",
        framing_suffix="Locked level horizon and seamless temporal continuity.",
        audio_cue="steady environmental texture flowing smoothly across the scene",
        fallback_presets=("truck_left", "rack_focus_push"),
    ),
    _BeatTemplate(
        title="Descent Resolution",
        beat_role="descent_resolution",
        preset_id="crane_down_land",
        chain_from_previous=False,
        framing_prefix="Elevated descending composition gliding down to settle at eye level:",
        framing_suffix="Grounded closing frame bringing the sequence to a calm landing.",
        audio_cue="settling natural ambience and soft closing environmental tone",
        fallback_presets=("dolly_pull_out", "rack_focus_push"),
    ),
)

_ACT_PROGRESS_CUES: tuple[str, ...] = (
    "Opening act pacing establishing the world and character momentum.",
    "Middle act escalation deepening tension, staging, and visual energy.",
    "Final act culmination resolving the visual arc with poised clarity.",
)


def validate_film_constraints(
    *,
    tier_id: HardwareTierId,
    output_resolution: OutputResolution | None,
    engine_backend: EngineBackend,
    audio_mode: AudioMode,
) -> None:
    """Validate hardware tier VRAM and backend compatibility constraints for a film plan."""
    if output_resolution == "2k" and tier_id in _LOW_VRAM_TIERS:
        raise RequestValidationError(
            "2K (2560x1440) film rendering requires a 16 GB+ GPU tier "
            "(tier_std_16g or tier_pro_24g) or a Remote/Colab GPU. "
            "Use 1080p or 720p on 8 to 12 GB GPUs."
        )
    if audio_mode == "ltx_native" and engine_backend != "ltx_i2v":
        raise RequestValidationError("LTX native audio mode requires the ltx_i2v engine backend.")


def estimate_shot_seconds(
    tier_id: HardwareTierId,
    engine_backend: EngineBackend,
    duration_sec: int,
    output_resolution: OutputResolution | None,
    audio_mode: AudioMode,
    upscale_engine: UpscaleEngine,
) -> int:
    """Estimate calibrated render seconds for a single video shot on the target hardware tier."""
    profile = _TIER_TIMING_PROFILES[tier_id]
    base_video_sec = profile.ltx_5s if engine_backend == "ltx_i2v" else profile.wan_5s

    audio_sec = profile.mmaudio_5s if audio_mode == "mmaudio" else 0

    upscale_sec = 0
    if output_resolution == "1080p":
        upscale_base = profile.seedvr2_1080p_5s
        if upscale_engine == "realesrgan":
            upscale_sec = max(4, round(upscale_base * 0.35))
        elif upscale_engine == "seedvr2_7b":
            upscale_sec = round(upscale_base * 1.25)
        else:
            upscale_sec = upscale_base
    elif output_resolution == "2k":
        upscale_base = profile.seedvr2_2k_5s
        if upscale_engine == "realesrgan":
            upscale_sec = max(6, round(upscale_base * 0.35))
        elif upscale_engine == "seedvr2_7b":
            upscale_sec = round(upscale_base * 1.25)
        else:
            upscale_sec = upscale_base

    if duration_sec == 3:
        duration_scale = _SHORT_BEAT_DURATION_SCALE
    elif duration_sec == 5:
        duration_scale = 1.0
    else:
        duration_scale = max(0.2, duration_sec / 5.0)

    total_5s = base_video_sec + audio_sec + upscale_sec
    return max(1, round(total_5s * duration_scale))


def estimate_beat_seconds(
    *,
    tier_id: HardwareTierId,
    engine_backend: EngineBackend,
    duration_sec: int,
    output_resolution: OutputResolution | None,
    audio_mode: AudioMode,
    upscale_engine: UpscaleEngine,
    chain_from_previous: bool,
) -> int:
    """Estimate total seconds for one storyboard beat including start-frame generation on cuts."""
    render_sec = estimate_shot_seconds(
        tier_id=tier_id,
        engine_backend=engine_backend,
        duration_sec=duration_sec,
        output_resolution=output_resolution,
        audio_mode=audio_mode,
        upscale_engine=upscale_engine,
    )
    start_frame_sec = 0 if chain_from_previous else START_FRAME_OVERHEAD_SEC
    return render_sec + start_frame_sec


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def validate_film_voice_id(voice_id: str, *, require_known: bool = False) -> str:
    """Validate and normalize the Kokoro narrator voice ID for a film plan or job."""
    cleaned = voice_id.strip()
    if not cleaned:
        raise RequestValidationError("voice_id must not be blank.")
    if require_known and cleaned not in _KNOWN_KOKORO_VOICE_IDS:
        valid = ", ".join(sorted(_KNOWN_KOKORO_VOICE_IDS))
        raise RequestValidationError(f"Unsupported voice_id '{cleaned}'. Choose one of: {valid}.")
    return cleaned


def estimate_audio_post_seconds(
    *,
    tier_id: HardwareTierId,
    has_voiceover: bool = False,
    has_music: bool = False,
) -> int:
    """Estimate calibrated seconds for Kokoro CPU narration and ACE-Step music generation."""
    extra_sec = 0
    if has_voiceover:
        extra_sec += VOICEOVER_SYNTHESIS_OVERHEAD_SEC
    if has_music:
        extra_sec += (
            MUSIC_GEN_OVERHEAD_LOW_VRAM_SEC
            if tier_id in _LOW_VRAM_TIERS
            else MUSIC_GEN_OVERHEAD_HIGH_VRAM_SEC
        )
    return extra_sec


def estimate_film_total_seconds(
    beats: Sequence[PlannedShotBeat],
    *,
    tier_id: HardwareTierId = "tier_std_16g",
    has_voiceover: bool = False,
    has_music: bool = False,
) -> int:
    """Sum all beat estimates and add audio generation and final FFmpeg stitching overhead."""
    if not beats:
        return 0
    audio_extra_sec = estimate_audio_post_seconds(
        tier_id=tier_id,
        has_voiceover=has_voiceover,
        has_music=has_music,
    )
    return (
        sum(beat.estimated_seconds for beat in beats) + audio_extra_sec + FINAL_STITCH_OVERHEAD_SEC
    )


def format_eta_label(total_seconds: int) -> str:
    """Format an estimated total render duration into a human-friendly label."""
    clamped = max(0, int(total_seconds))
    if clamped < 60:
        return f"~{clamped} sec"
    total_minutes = max(1, round(clamped / 60))
    if total_minutes < 60:
        return f"~{total_minutes} min"
    hours, minutes = divmod(total_minutes, 60)
    if minutes == 0:
        return f"~{hours}h"
    return f"~{hours}h {minutes}m"


def compute_beat_durations(target_duration_sec: int) -> list[BeatDurationSec]:
    """Decompose target duration into 5s and 3s beats summing cleanly to the target."""
    if target_duration_sec < 5 or target_duration_sec > 180:
        raise RequestValidationError("target_duration_sec must be between 5 and 180 seconds.")

    if target_duration_sec == 7:
        # 7 cannot be formed as a non-negative integer combination of 3 and 5; round up to 8s.
        return [5, 3]

    remainder = target_duration_sec % 5
    if remainder == 0:
        num_3 = 0
    elif remainder == 3:
        num_3 = 1
    elif remainder == 1:
        num_3 = 2
    elif remainder == 4:
        num_3 = 3
    else:
        num_3 = 4

    num_5 = (target_duration_sec - 3 * num_3) // 5
    five_beats: list[BeatDurationSec] = [5] * num_5
    three_beats: list[BeatDurationSec] = [3] * num_3
    durations: list[BeatDurationSec] = five_beats + three_beats

    # Keep total shot count within the 36-shot maximum (e.g. 177s and 179s).
    while len(durations) > MAX_FILM_SHOTS:
        if durations.count(3) >= 2:
            durations.remove(3)
            durations.remove(3)
            durations.insert(0, 5)
        else:
            durations.pop()

    return durations


def derive_film_title(prompt: str, explicit_title: str | None = None) -> str:
    """Return the user title when provided, or derive a concise title from the film prompt."""
    if explicit_title is not None and explicit_title.strip():
        cleaned_explicit = _WHITESPACE_RE.sub(" ", explicit_title).strip()
        return cleaned_explicit[:120]

    normalized = _WHITESPACE_RE.sub(" ", prompt).strip()
    if not normalized:
        return "Untitled Film"

    first_clause = _CLAUSE_SPLIT_RE.split(normalized, maxsplit=1)[0].strip(" ,:-")
    stripped = _TITLE_STOP_PREFIX_RE.sub("", first_clause).strip(" ,:-") or first_clause
    words = [
        word.strip(" ,;:'\"()[]{}") for word in stripped.split() if word.strip(" ,;:'\"()[]{}")
    ]
    if not words:
        return "Untitled Film"

    selected: list[str] = []
    current_len = 0
    for word in words[:7]:
        addition = len(word) + (1 if selected else 0)
        if selected and current_len + addition > _MAX_TITLE_CHARS:
            break
        selected.append(word)
        current_len += addition

    if not selected:
        selected = [words[0][:_MAX_TITLE_CHARS]]

    titled_words = [
        word if (word.isupper() and len(word) > 1) else word[0].upper() + word[1:]
        for word in selected
    ]
    return " ".join(titled_words)[:_MAX_TITLE_CHARS].strip() or "Untitled Film"


def _trim_prompt_text(text: str, max_chars: int) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cutoff = cleaned.rfind(" ", 0, max_chars)
    if cutoff < max_chars // 2:
        cutoff = max_chars
    return cleaned[:cutoff].rstrip(" ,;:-")


def _select_templates_for_count(shot_count: int) -> list[_BeatTemplate]:
    if shot_count == 1:
        return [_ESTABLISHING_PUSH_TEMPLATE]
    if shot_count == 2:
        return [_ESTABLISHING_PUSH_TEMPLATE, _CONTINUOUS_HERO_ORBIT_TEMPLATE]
    if shot_count == 3:
        return [
            _MULTI_ACT_TEMPLATES[0],
            _MULTI_ACT_TEMPLATES[2],
            _MULTI_ACT_TEMPLATES[5],
        ]
    if shot_count == 4:
        return [
            _MULTI_ACT_TEMPLATES[0],
            _MULTI_ACT_TEMPLATES[1],
            _MULTI_ACT_TEMPLATES[2],
            _MULTI_ACT_TEMPLATES[5],
        ]
    if shot_count == 5:
        return [
            _MULTI_ACT_TEMPLATES[0],
            _MULTI_ACT_TEMPLATES[1],
            _MULTI_ACT_TEMPLATES[2],
            _MULTI_ACT_TEMPLATES[3],
            _MULTI_ACT_TEMPLATES[5],
        ]

    templates: list[_BeatTemplate] = []
    cycle_len = len(_MULTI_ACT_TEMPLATES)
    for idx in range(shot_count):
        templates.append(_MULTI_ACT_TEMPLATES[idx % cycle_len])
    return templates


def _resolve_beat_preset(
    template: _BeatTemplate,
    *,
    previous_preset_id: str | None,
    available_preset_ids: set[str] | None,
) -> str:
    allowed: set[str] | None = available_preset_ids if available_preset_ids else None

    preferred_candidates: list[str] = [
        template.preset_id,
        *template.fallback_presets,
        *VERIFIED_PRESET_IDS,
    ]
    if allowed is not None:
        preferred_candidates.extend(sorted(allowed))

    deduped_candidates: list[str] = []
    seen: set[str] = set()
    for candidate in preferred_candidates:
        if candidate in seen:
            continue
        if allowed is not None and candidate not in allowed:
            continue
        seen.add(candidate)
        deduped_candidates.append(candidate)

    if not deduped_candidates:
        return template.preset_id

    for candidate in deduped_candidates:
        if candidate != previous_preset_id:
            return candidate

    return deduped_candidates[0]


def _compose_beat_prompt(
    *,
    core_prompt: str,
    template: _BeatTemplate,
    act_index: int,
    include_act_cue: bool,
) -> str:
    parts = [
        f"{template.framing_prefix} {core_prompt}.",
        template.framing_suffix,
    ]
    if include_act_cue:
        parts.append(_ACT_PROGRESS_CUES[min(act_index, len(_ACT_PROGRESS_CUES) - 1)])
    return " ".join(parts)


def _compose_beat_audio_prompt(
    *,
    base_audio_prompt: str,
    audio_mode: AudioMode,
    audio_cue: str,
) -> str:
    if audio_mode == "off":
        return ""
    combined = f"{base_audio_prompt}, {audio_cue}" if audio_cue else base_audio_prompt
    return _trim_prompt_text(combined, _MAX_AUDIO_PROMPT_CHARS)


def plan_film_storyboard(
    request: FilmPlanRequest,
    tier_id: HardwareTierId,
    available_preset_ids: set[str] | None = None,
) -> FilmPlanOut:
    """Compile a single film prompt into a varied multi-shot director storyboard and ETA."""
    cleaned_prompt = _WHITESPACE_RE.sub(" ", request.prompt).strip()
    if len(cleaned_prompt) < 3:
        raise RequestValidationError(
            "Film prompt must contain at least 3 non-whitespace characters."
        )

    validate_film_constraints(
        tier_id=tier_id,
        output_resolution=request.output_resolution,
        engine_backend=request.engine_backend,
        audio_mode=request.audio_mode,
    )

    cleaned_voiceover_script = _clean_optional_text(request.voiceover_script)
    cleaned_music_prompt = _clean_optional_text(request.music_prompt)
    resolved_voice_id = validate_film_voice_id(
        request.voice_id,
        require_known=cleaned_voiceover_script is not None,
    )

    durations = compute_beat_durations(request.target_duration_sec)
    templates = _select_templates_for_count(len(durations))
    core_prompt = _trim_prompt_text(cleaned_prompt, _MAX_CORE_PROMPT_CHARS)
    base_audio_prompt = (
        build_grounded_ambient_audio_prompt(core_prompt, request.visual_style)
        if request.audio_mode != "off"
        else ""
    )

    include_act_labels = len(durations) > len(_MULTI_ACT_TEMPLATES)
    beats: list[PlannedShotBeat] = []
    previous_preset_id: str | None = None

    for idx, (duration_sec, template) in enumerate(zip(durations, templates, strict=True)):
        act_index = idx // len(_MULTI_ACT_TEMPLATES)
        chain_from_previous = False if idx == 0 else template.chain_from_previous
        preset_id = _resolve_beat_preset(
            template,
            previous_preset_id=previous_preset_id,
            available_preset_ids=available_preset_ids,
        )
        previous_preset_id = preset_id

        beat_title = (
            f"Act {act_index + 1}: {template.title}" if include_act_labels else template.title
        )
        beat_prompt = _compose_beat_prompt(
            core_prompt=core_prompt,
            template=template,
            act_index=act_index,
            include_act_cue=include_act_labels,
        )
        beat_audio_prompt = _compose_beat_audio_prompt(
            base_audio_prompt=base_audio_prompt,
            audio_mode=request.audio_mode,
            audio_cue=template.audio_cue,
        )
        beat_eta_sec = estimate_beat_seconds(
            tier_id=tier_id,
            engine_backend=request.engine_backend,
            duration_sec=duration_sec,
            output_resolution=request.output_resolution,
            audio_mode=request.audio_mode,
            upscale_engine=request.upscale_engine,
            chain_from_previous=chain_from_previous,
        )

        beats.append(
            PlannedShotBeat(
                index=idx,
                title=beat_title,
                beat_role=template.beat_role,
                prompt=beat_prompt,
                negative_prompt="",
                preset_id=preset_id,
                duration_sec=duration_sec,
                chain_from_previous=chain_from_previous,
                audio_prompt=beat_audio_prompt,
                estimated_seconds=beat_eta_sec,
            )
        )

    total_eta_sec = estimate_film_total_seconds(
        beats,
        tier_id=tier_id,
        has_voiceover=cleaned_voiceover_script is not None,
        has_music=cleaned_music_prompt is not None,
    )
    actual_duration_sec = sum(beat.duration_sec for beat in beats)
    title = derive_film_title(cleaned_prompt, request.title)

    return FilmPlanOut(
        title=title,
        prompt=cleaned_prompt,
        visual_style=request.visual_style,
        target_duration_sec=request.target_duration_sec,
        actual_duration_sec=actual_duration_sec,
        aspect_ratio=request.aspect_ratio,
        output_resolution=request.output_resolution,
        upscale_engine=request.upscale_engine,
        audio_mode=request.audio_mode,
        audio_crossfade_ms=request.audio_crossfade_ms,
        engine_backend=request.engine_backend,
        tier_profile=tier_id,
        estimated_total_seconds=total_eta_sec,
        estimated_minutes_label=format_eta_label(total_eta_sec),
        character_ref_asset_ids=list(request.character_ref_asset_ids),
        voiceover_script=cleaned_voiceover_script,
        voice_id=resolved_voice_id,
        music_prompt=cleaned_music_prompt,
        lut_preset=request.lut_preset,
        subtitle_mode=request.subtitle_mode,
        delivery_aspect=request.delivery_aspect,
        shots=beats,
    )
