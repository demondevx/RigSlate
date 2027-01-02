"""Pydantic v2 API and domain contracts shared across RigSlate backend modules."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

AspectRatio = Literal["16:9", "9:16", "1:1", "2.39:1"]
AssetKind = Literal[
    "start_frame",
    "character_ref",
    "source_video",
    "rendered_take",
    "timeline_export",
    "voiceover",
    "music",
    "subtitle",
]
TakeStatus = Literal[
    "queued",
    "preparing",
    "running",
    "postprocessing",
    "completed",
    "failed",
    "cancelled",
]
SpeedCurve = Literal["linear", "ease_in", "ease_out", "ease_in_out"]
QualityMode = Literal["fast_draft", "standard", "high"]
HardwareTierId = Literal["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"]
PresetCategory = Literal[
    "push_pull",
    "dolly_track",
    "orbit_arc",
    "crane_aerial",
    "handheld_rig",
    "stylized_lens",
]
PresetReadiness = Literal["ready", "missing_lora", "missing_base_model"]
EngineBackend = Literal[
    "wan22_i2v",
    "wan21_i2v",
    "ltx_i2v",
    "uni3c_3dcam",
    "recammaster_v2v",
    "wan22_s2v",
]
StartFrameModelPreference = Literal["auto", "realvisxl_v5", "flux1_schnell", "sdxl_turbo"]
VisualStyle = Literal[
    "live_action_realism",
    "anime_2d",
    "cgi_3d",
    "cartoon_stylized",
    "custom_raw",
]
AudioMode = Literal["off", "mmaudio", "ltx_native"]
AudioCrossfadeMs = Literal[0, 150, 300]
OutputResolution = Literal["480p", "720p", "1080p", "2k"]
UpscaleEngine = Literal["seedvr2_3b", "seedvr2_7b", "realesrgan"]
FilmJobStatus = Literal[
    "planned",
    "queued",
    "running",
    "exporting",
    "completed",
    "paused",
    "failed",
    "cancelled",
]
FilmLengthPreset = Literal[10, 30, 60, 180]
LutPreset = Literal[
    "none",
    "kodak_2383",
    "teal_orange",
    "dark_fantasy_cold",
    "anime_vivid",
    "cinema_noir",
]
VideoTransitionType = Literal["cut", "dissolve", "dip_to_black", "whip"]
SubtitleMode = Literal["off", "srt", "burn"]
DeliveryAspect = Literal["source", "16:9", "2.39:1", "9:16"]
FramingMode = Literal["cover", "contain"]


class CameraKeyframeIn(BaseModel):
    t: float = Field(ge=0.0, le=1.0)
    position: list[float] = Field(min_length=3, max_length=3)
    rotation_deg: list[float] = Field(min_length=3, max_length=3)
    fov_deg: float = Field(default=50.0, ge=15.0, le=120.0)


class ShotParams(BaseModel):
    """High-level camera and render controls authored in the Studio Inspector."""

    motion_intensity: float = Field(default=0.85, ge=0.2, le=1.5)
    speed_curve: SpeedCurve = "ease_in_out"
    lens_mm: Literal[24, 35, 50, 85] = 35
    duration_sec: Literal[3, 5] = 5
    quality_mode: QualityMode = "fast_draft"
    aspect_ratio: AspectRatio = "16:9"
    fps: int = Field(default=16, ge=8, le=60)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    engine_backend: EngineBackend = "wan22_i2v"
    visual_style: VisualStyle = "custom_raw"
    subtle_film_grain: bool = False
    audio_mode: AudioMode = "off"
    audio_prompt: str = Field(default="", max_length=1000)
    audio_negative_prompt: str = Field(
        default=(
            "music, speech, static, buzzing, harsh noise, distortion, clipping, "
            "mismatched footsteps"
        ),
        max_length=500,
    )
    audio_steps: int = Field(default=25, ge=8, le=50)
    audio_cfg: float = Field(default=4.0, ge=1.0, le=10.0)
    auto_extend_count: int = Field(default=0, ge=0, le=36)
    enable_audio: bool = False
    output_resolution: OutputResolution | None = None
    upscale_engine: UpscaleEngine = "seedvr2_3b"
    upscale_2x: bool = False
    interpolate_fps: Literal[0, 24, 48, 60] = 0
    crop_box: dict[str, float] | None = None
    camera_trajectory: list[dict[str, Any]] | None = None
    source_video_asset_id: str | None = None
    character_ref_asset_ids: list[str] = Field(default_factory=list, max_length=3)
    dialogue_audio_asset_id: str | None = None
    simulate_oom: bool = False

    @model_validator(mode="after")
    def _sync_audio_mode(self) -> ShotParams:
        if self.audio_mode != "off":
            self.enable_audio = True
        elif self.enable_audio:
            self.audio_mode = "ltx_native" if self.engine_backend == "ltx_i2v" else "mmaudio"
        return self


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    default_aspect_ratio: AspectRatio = "16:9"
    default_fps: int = Field(default=16, ge=8, le=60)


class ProjectOut(BaseModel):
    id: str
    name: str
    slug: str
    root_dir: str
    default_aspect_ratio: AspectRatio
    default_fps: int
    created_at: str
    updated_at: str


class AssetOut(BaseModel):
    id: str
    project_id: str
    kind: AssetKind
    rel_path: str
    sha256: str
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None
    fps: float | None = None
    file_size_bytes: int
    media_url: str
    created_at: str


class ShotCreate(BaseModel):
    title: str = Field(min_length=1, max_length=140)
    start_frame_asset_id: str | None = None
    end_frame_asset_id: str | None = None
    prompt: str = Field(default="", max_length=2000)
    negative_prompt: str = Field(default="", max_length=1000)
    preset_id: str = Field(default="dolly_push_in", min_length=3, max_length=48)
    params: ShotParams = Field(default_factory=ShotParams)


class ShotUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=140)
    sort_order: int | None = Field(default=None, ge=0)
    start_frame_asset_id: str | None = None
    end_frame_asset_id: str | None = None
    clear_end_frame: bool = False
    hero_take_id: str | None = None
    prompt: str | None = Field(default=None, max_length=2000)
    negative_prompt: str | None = Field(default=None, max_length=1000)
    preset_id: str | None = Field(default=None, min_length=3, max_length=48)
    params: ShotParams | None = None


class ShotOut(BaseModel):
    id: str
    project_id: str
    title: str
    sort_order: int
    start_frame_asset_id: str | None = None
    end_frame_asset_id: str | None = None
    anchor_frame_asset_id: str | None = None
    hero_take_id: str | None = None
    parent_shot_id: str | None = None
    parent_take_id: str | None = None
    prompt: str
    negative_prompt: str
    preset_id: str
    params: ShotParams
    created_at: str
    updated_at: str


class RenderRequest(BaseModel):
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    tier_override: HardwareTierId | None = None
    params_override: ShotParams | None = None
    auto_extend_count: int | None = Field(default=None, ge=0, le=36)


class TakeOut(BaseModel):
    id: str
    shot_id: str
    project_id: str
    asset_id: str | None = None
    media_url: str | None = None
    thumbnail_rel_path: str | None = None
    thumbnail_url: str | None = None
    status: TakeStatus
    tier_profile: HardwareTierId
    engine_id: str
    seed: int
    workflow_hash: str
    resolved_params: dict[str, Any]
    error_code: str | None = None
    error_message: str | None = None
    suggested_fallback: dict[str, Any] | None = None
    peak_vram_mb: int | None = None
    render_duration_ms: int | None = None
    has_audio: bool = False
    audio_mean_volume_db: float | None = None
    chain_group_id: str | None = None
    chain_index: int = 0
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None


class TakeExtendRequest(BaseModel):
    title: str | None = Field(default=None, max_length=140)
    prompt: str | None = Field(default=None, max_length=2000)
    negative_prompt: str | None = Field(default=None, max_length=1000)
    preset_id: str | None = Field(default=None, min_length=3, max_length=48)
    audio_mode: AudioMode | None = None
    audio_prompt: str | None = Field(default=None, max_length=1000)
    params_override: ShotParams | None = None
    auto_render: bool = False
    auto_extend_count: int = Field(default=0, ge=0, le=36)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class TakeExtendOut(BaseModel):
    source_take_id: str
    extracted_frame_asset: AssetOut
    shot: ShotOut
    queued_take: TakeOut | None = None


class BatchRenderRequest(BaseModel):
    shot_ids: list[str] | None = None
    only_missing_hero: bool = True
    skip_active: bool = True
    tier_override: HardwareTierId | None = None


class BatchRenderSkippedShot(BaseModel):
    shot_id: str
    title: str
    reason: str


class BatchRenderOut(BaseModel):
    project_id: str
    queued_count: int
    skipped_count: int
    queued_takes: list[TakeOut] = Field(default_factory=list)
    skipped_shots: list[BatchRenderSkippedShot] = Field(default_factory=list)


class QueueStateOut(BaseModel):
    active: TakeOut | None = None
    pending: list[TakeOut] = Field(default_factory=list)


class HardwareStatusOut(BaseModel):
    gpu_name: str
    vram_total_mb: int
    vram_free_mb: int
    effective_vram_mb: int
    ram_total_gb: float
    disk_free_gb: float
    platform: str
    detected_tier: HardwareTierId
    active_tier: HardwareTierId
    tier_overridden: bool
    ffmpeg_available: bool
    ffprobe_available: bool
    below_minimum_vram: bool = False
    minimum_vram_warning: str | None = None


class EngineStatusOut(BaseModel):
    engine_id: str
    connected: bool
    url: str
    managed: bool
    allow_lan_engine: bool = False
    vram_used_mb: int = 0
    vram_total_mb: int = 0
    missing_nodes: list[str] = Field(default_factory=list)


class SystemStatusOut(BaseModel):
    version: str
    engine: EngineStatusOut
    hardware: HardwareStatusOut
    projects_root: str
    models_dir: str
    setup_completed: bool


class SettingsUpdate(BaseModel):
    projects_root: str | None = None
    models_dir: str | None = None
    engine_url: str | None = None
    allow_lan_engine: bool | None = None
    managed_engine: bool | None = None
    hardware_tier_override: HardwareTierId | None = None
    clear_tier_override: bool = False
    setup_completed: bool | None = None


class RemoteEngineTestRequest(BaseModel):
    engine_url: str
    allow_lan_engine: bool = True


class RemoteEngineTestOut(BaseModel):
    reachable: bool
    url: str
    latency_ms: int | None = None
    gpu_name: str | None = None
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    node_count: int | None = None
    error: str | None = None


class PresetLoraSpec(BaseModel):
    model_id: str | None = None
    filename: str | None = None
    download_url: str | None = None
    sha256: str | None = None
    default_strength: float = Field(default=0.85, ge=0.0, le=2.0)
    min_strength: float = Field(default=0.3, ge=0.0, le=2.0)
    max_strength: float = Field(default=1.3, ge=0.0, le=2.0)
    trigger_phrase: str = ""


class PresetPromptDirectives(BaseModel):
    prefix: str
    suffix: str


class PresetDefaults(BaseModel):
    speed_curve: SpeedCurve = "ease_in_out"
    lens_mm: Literal[24, 35, 50, 85] = 35
    duration_sec: Literal[3, 5] = 5


class CameraPresetOut(BaseModel):
    schema_version: str = "1.0"
    id: str
    name: str
    category: PresetCategory
    description: str
    preview_media: str
    engine_compat: list[str]
    control_mode: Literal["camera_lora", "uni3c", "recammaster"] = "camera_lora"
    lora: PresetLoraSpec
    prompt_directives: PresetPromptDirectives
    defaults: PresetDefaults
    trajectory_template: dict[str, Any] = Field(default_factory=dict)
    readiness: PresetReadiness = "ready"
    is_custom: bool = False
    author: str | None = None
    license: str = "MIT"


def _default_engine_compat() -> list[EngineBackend]:
    return ["wan22_i2v"]


class CustomPresetLoraImport(BaseModel):
    filename: str = Field(min_length=1, max_length=200)
    download_url: str | None = None
    sha256: str | None = None
    default_strength: float = Field(default=0.85, ge=0.0, le=2.0)
    min_strength: float = Field(default=0.3, ge=0.0, le=2.0)
    max_strength: float = Field(default=1.3, ge=0.0, le=2.0)
    trigger_phrase: str = Field(default="", max_length=200)


class CustomPresetImportRequest(BaseModel):
    schema_version: str = Field(default="1.0", min_length=1, max_length=16)
    id: str = Field(min_length=3, max_length=48)
    name: str = Field(min_length=1, max_length=100)
    author: str | None = Field(default=None, max_length=80)
    license: str = Field(default="MIT", min_length=1, max_length=64)
    category: PresetCategory
    description: str = Field(default="", max_length=400)
    engine_compat: list[EngineBackend] = Field(
        default_factory=_default_engine_compat,
        min_length=1,
    )
    control_mode: Literal["camera_lora", "uni3c", "recammaster"] = "camera_lora"
    lora: CustomPresetLoraImport
    prompt_directives: PresetPromptDirectives
    defaults: PresetDefaults = Field(default_factory=PresetDefaults)
    trajectory_template: dict[str, Any] = Field(default_factory=dict)


class StartFrameGenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    negative_prompt: str = Field(default="", max_length=1000)
    aspect_ratio: AspectRatio = "16:9"
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    character_ref_asset_ids: list[str] = Field(default_factory=list, max_length=3)
    identity_weight: float = Field(default=0.75, ge=0.1, le=1.0)
    model_preference: StartFrameModelPreference = "auto"
    visual_style: VisualStyle = "custom_raw"
    subtle_film_grain: bool = False
    tier_override: HardwareTierId | None = None
    shot_id: str | None = None
    simulate_oom: bool = False


class StartFrameGenerateOut(BaseModel):
    asset: AssetOut
    shot_id: str | None = None
    model_used: str
    tier_profile: HardwareTierId
    seed: int
    workflow_hash: str
    character_ref_count: int
    evicted_previous_models: bool
    visual_style: VisualStyle = "custom_raw"
    subtle_film_grain: bool = False


class ShotReorderRequest(BaseModel):
    shot_ids: list[str] = Field(min_length=1, max_length=500)


class VoiceProfileOut(BaseModel):
    voice_id: str
    name: str
    accent: str
    gender: str
    style: str
    model_id: str
    installed: bool
    engine_installed: bool


class VoiceListOut(BaseModel):
    voices: list[VoiceProfileOut] = Field(default_factory=list)
    engine_installed: bool
    default_voice_id: str = "bm_george"


class SubtitleSegmentOut(BaseModel):
    index: int
    start_sec: float
    end_sec: float
    text: str


class VoiceoverSynthesizeRequest(BaseModel):
    script: str = Field(
        min_length=1,
        max_length=5000,
        validation_alias=AliasChoices("script", "text"),
    )
    voice_id: str = Field(default="bm_george", min_length=1, max_length=64)
    speed: float = Field(default=1.0, ge=0.6, le=1.5)
    title: str | None = Field(default=None, max_length=140)


class VoiceoverSynthesizeOut(BaseModel):
    asset: AssetOut
    srt_asset: AssetOut | None = None
    srt_url: str | None = None
    srt_text: str
    segments: list[SubtitleSegmentOut] = Field(default_factory=list)
    duration_sec: float
    voice_id: str
    model_used: str
    oov_words: list[str] = Field(default_factory=list)


class MusicGenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    duration_sec: float = Field(default=20.0, ge=5.0, le=180.0)
    bpm: int = Field(default=84, ge=40, le=220)
    keyscale: str = Field(default="D minor", min_length=1, max_length=32)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    title: str | None = Field(default=None, max_length=140)

    @field_validator("bpm", mode="before")
    @classmethod
    def _default_bpm_when_none(cls, value: Any) -> Any:
        return 84 if value is None else value


class MusicGenerateOut(BaseModel):
    asset: AssetOut
    duration_sec: float
    prompt: str
    bpm: int
    keyscale: str
    seed: int
    model_used: str


class LutPresetOut(BaseModel):
    id: LutPreset
    name: str
    description: str
    available: bool


class TimelineClipIn(BaseModel):
    shot_id: str = Field(min_length=1, max_length=64)
    take_id: str = Field(min_length=1, max_length=64)
    trim_in_ms: int = Field(default=0, ge=0)
    trim_out_ms: int | None = Field(default=None, gt=0)


class TimelineExportRequest(BaseModel):
    clips: list[TimelineClipIn] = Field(min_length=1, max_length=100)
    title: str = Field(default="rough_cut", min_length=1, max_length=80)
    fps: int = Field(default=24, ge=8, le=60)
    include_audio_track: bool = True
    preserve_clip_audio: bool = True
    audio_crossfade_ms: AudioCrossfadeMs = 0
    normalize_loudness: bool = True
    voiceover_asset_id: str | None = None
    music_asset_id: str | None = None
    music_gain_db: float = Field(default=-12.0, ge=-36.0, le=6.0)
    sfx_gain_db: float = Field(default=-6.0, ge=-36.0, le=6.0)
    ducking_db: float = Field(default=-10.0, ge=-24.0, le=0.0)
    target_lufs: float = Field(default=-16.0, ge=-24.0, le=-12.0)
    subtitle_srt: str | None = None
    burn_subtitles: bool = False
    lut_preset: LutPreset = "none"
    transition_type: VideoTransitionType = "cut"
    transition_ms: int = Field(default=0, ge=0, le=1000)
    opening_title: str | None = Field(default=None, max_length=120)
    opening_subtitle: str | None = Field(default=None, max_length=180)
    opening_title_sec: float = Field(default=2.5, ge=1.0, le=6.0)
    end_credits: str | None = Field(default=None, max_length=320)
    end_credits_sec: float = Field(default=3.0, ge=1.0, le=8.0)
    delivery_aspect: DeliveryAspect = "source"
    framing_mode: FramingMode = "cover"


class TimelineExportOut(BaseModel):
    asset: AssetOut
    clip_count: int
    total_duration_ms: int
    width: int
    height: int
    fps: float
    has_audio: bool
    audio_crossfade_ms: int = 0
    audio_mean_volume_db: float | None = None
    audible_clip_count: int = 0
    av_sync_delta_ms: float | None = None
    loudness_normalized: bool = False
    download_url: str
    srt_url: str | None = None
    has_voiceover: bool = False
    has_music: bool = False
    ducking_applied: bool = False
    subtitles_burned: bool = False
    lut_preset: LutPreset = "none"
    transition_type: VideoTransitionType = "cut"
    transition_ms: int = 0
    has_opening_title: bool = False
    has_end_credits: bool = False
    delivery_aspect: DeliveryAspect = "source"
    framing_mode: FramingMode = "cover"


class TimelineShotSummaryOut(BaseModel):
    shot: ShotOut
    hero_take: TakeOut | None = None
    completed_takes: list[TakeOut] = Field(default_factory=list)
    start_frame_url: str | None = None


class TimelineStateOut(BaseModel):
    project_id: str
    default_aspect_ratio: AspectRatio
    default_fps: int
    shots: list[TimelineShotSummaryOut] = Field(default_factory=list)
    exports: list[AssetOut] = Field(default_factory=list)
    audio_assets: list[AssetOut] = Field(default_factory=list)


class PlannedShotBeat(BaseModel):
    index: int = Field(ge=0)
    title: str
    beat_role: str
    prompt: str
    negative_prompt: str = ""
    preset_id: str
    duration_sec: Literal[3, 5] = 5
    chain_from_previous: bool = False
    audio_prompt: str = ""
    estimated_seconds: int = Field(default=0, ge=0)


class FilmPlanRequest(BaseModel):
    title: str | None = None
    prompt: str = Field(min_length=3, max_length=4000)
    visual_style: VisualStyle = "live_action_realism"
    subtle_film_grain: bool = False
    target_duration_sec: int = Field(default=30, ge=5, le=180)
    aspect_ratio: AspectRatio = "16:9"
    output_resolution: OutputResolution | None = "1080p"
    upscale_engine: UpscaleEngine = "seedvr2_3b"
    audio_mode: AudioMode = "mmaudio"
    audio_crossfade_ms: AudioCrossfadeMs = 150
    engine_backend: EngineBackend = "wan22_i2v"
    character_ref_asset_ids: list[str] = Field(default_factory=list, max_length=3)
    tier_override: HardwareTierId | None = None
    voiceover_script: str | None = Field(default=None, max_length=5000)
    voice_id: str = Field(default="bm_george", min_length=1, max_length=64)
    music_prompt: str | None = Field(default=None, max_length=1000)
    lut_preset: LutPreset = "none"
    subtitle_mode: SubtitleMode = "off"
    delivery_aspect: DeliveryAspect = "source"


class FilmPlanOut(BaseModel):
    title: str
    prompt: str
    visual_style: VisualStyle
    target_duration_sec: int
    actual_duration_sec: int
    aspect_ratio: AspectRatio
    output_resolution: OutputResolution | None = None
    upscale_engine: UpscaleEngine
    audio_mode: AudioMode
    audio_crossfade_ms: AudioCrossfadeMs
    engine_backend: EngineBackend
    tier_profile: HardwareTierId
    estimated_total_seconds: int
    estimated_minutes_label: str
    character_ref_asset_ids: list[str] = Field(default_factory=list)
    voiceover_script: str | None = None
    voice_id: str = "bm_george"
    music_prompt: str | None = None
    lut_preset: LutPreset = "none"
    subtitle_mode: SubtitleMode = "off"
    delivery_aspect: DeliveryAspect = "source"
    shots: list[PlannedShotBeat] = Field(default_factory=list)


class FilmGenerateRequest(FilmPlanRequest):
    shots: list[PlannedShotBeat] | None = None


class FilmJobOut(BaseModel):
    id: str
    project_id: str
    title: str
    prompt: str
    visual_style: VisualStyle
    target_duration_sec: int
    aspect_ratio: AspectRatio
    output_resolution: OutputResolution | None = None
    upscale_engine: UpscaleEngine
    audio_mode: AudioMode
    audio_crossfade_ms: AudioCrossfadeMs
    engine_backend: EngineBackend
    character_ref_asset_ids: list[str] = Field(default_factory=list)
    voiceover_script: str | None = None
    voice_id: str = "bm_george"
    music_prompt: str | None = None
    lut_preset: LutPreset = "none"
    subtitle_mode: SubtitleMode = "off"
    delivery_aspect: DeliveryAspect = "source"
    plan: list[PlannedShotBeat] = Field(default_factory=list)
    shot_ids: list[str] = Field(default_factory=list)
    status: FilmJobStatus
    current_shot_index: int = 0
    completed_shots_count: int = 0
    total_shots_count: int = 0
    estimated_total_seconds: int = 0
    final_export_asset_id: str | None = None
    final_export_url: str | None = None
    error_message: str | None = None
    created_at: str
    updated_at: str
    completed_at: str | None = None
