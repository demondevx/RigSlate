export type AspectRatio = "16:9" | "9:16" | "1:1" | "2.39:1";

export type AssetKind =
  | "start_frame"
  | "character_ref"
  | "source_video"
  | "rendered_take"
  | "timeline_export"
  | "voiceover"
  | "music"
  | "subtitle";

export type TakeStatus =
  | "queued"
  | "preparing"
  | "running"
  | "postprocessing"
  | "completed"
  | "failed"
  | "cancelled";

export type SpeedCurve = "linear" | "ease_in" | "ease_out" | "ease_in_out";

export type QualityMode = "fast_draft" | "standard" | "high";

export type HardwareTierId =
  | "tier_low_8g"
  | "tier_mid_12g"
  | "tier_std_16g"
  | "tier_pro_24g";

export type PresetCategory =
  | "push_pull"
  | "dolly_track"
  | "orbit_arc"
  | "crane_aerial"
  | "handheld_rig"
  | "stylized_lens";

export type PresetReadiness = "ready" | "missing_lora" | "missing_base_model";

export type EngineBackend =
  | "wan22_i2v"
  | "wan21_i2v"
  | "ltx_i2v"
  | "uni3c_3dcam"
  | "recammaster_v2v"
  | "wan22_s2v";

export type LensMm = 24 | 35 | 50 | 85;

export type DurationSec = 3 | 5;

export type InterpolateFps = 0 | 24 | 48 | 60;

export type PresetControlMode = "camera_lora" | "uni3c" | "recammaster";

export type StartFrameModelPreference =
  | "auto"
  | "realvisxl_v5"
  | "flux1_schnell"
  | "sdxl_turbo";

export type VisualStyle =
  | "live_action_realism"
  | "anime_2d"
  | "cgi_3d"
  | "cartoon_stylized"
  | "custom_raw";

export type AudioMode = "off" | "mmaudio" | "ltx_native";

export type AudioCrossfadeMs = 0 | 150 | 300;

export type SubtitleMode = "off" | "srt" | "burn";

export type OutputResolution = "480p" | "720p" | "1080p" | "2k";

export type UpscaleEngine = "seedvr2_3b" | "seedvr2_7b" | "realesrgan";

export type FilmJobStatus =
  | "planned"
  | "queued"
  | "running"
  | "exporting"
  | "completed"
  | "paused"
  | "failed"
  | "cancelled";

export type FilmLengthPreset = 10 | 30 | 60 | 180;

export interface PlannedShotBeat {
  index: number;
  title: string;
  beat_role: string;
  prompt: string;
  negative_prompt: string;
  preset_id: string;
  duration_sec: DurationSec;
  chain_from_previous: boolean;
  audio_prompt: string;
  estimated_seconds: number;
}

export interface FilmPlanRequest {
  title?: string | null;
  prompt: string;
  visual_style: VisualStyle;
  subtle_film_grain?: boolean;
  target_duration_sec: number;
  aspect_ratio: AspectRatio;
  output_resolution: OutputResolution | null;
  upscale_engine: UpscaleEngine;
  audio_mode: AudioMode;
  audio_crossfade_ms: AudioCrossfadeMs;
  engine_backend: EngineBackend;
  character_ref_asset_ids: string[];
  tier_override?: HardwareTierId | null;
  voiceover_script?: string | null;
  voice_id?: string;
  music_prompt?: string | null;
  lut_preset?: LutPreset;
  subtitle_mode?: SubtitleMode;
  delivery_aspect?: DeliveryAspect;
}

export interface FilmPlanOut {
  title: string;
  prompt: string;
  visual_style: VisualStyle;
  target_duration_sec: number;
  actual_duration_sec: number;
  aspect_ratio: AspectRatio;
  output_resolution: OutputResolution | null;
  upscale_engine: UpscaleEngine;
  audio_mode: AudioMode;
  audio_crossfade_ms: AudioCrossfadeMs;
  engine_backend: EngineBackend;
  tier_profile: HardwareTierId;
  estimated_total_seconds: number;
  estimated_minutes_label: string;
  character_ref_asset_ids: string[];
  shots: PlannedShotBeat[];
  voiceover_script?: string | null;
  voice_id?: string;
  music_prompt?: string | null;
  lut_preset?: LutPreset;
  subtitle_mode?: SubtitleMode;
  delivery_aspect?: DeliveryAspect;
}

export type FilmGenerateRequest = FilmPlanRequest & {
  shots?: PlannedShotBeat[] | null;
};

export interface FilmJobOut {
  id: string;
  project_id: string;
  title: string;
  prompt: string;
  visual_style: VisualStyle;
  target_duration_sec: number;
  aspect_ratio: AspectRatio;
  output_resolution: OutputResolution | null;
  upscale_engine: UpscaleEngine;
  audio_mode: AudioMode;
  audio_crossfade_ms: AudioCrossfadeMs;
  engine_backend: EngineBackend;
  character_ref_asset_ids: string[];
  plan: PlannedShotBeat[];
  shot_ids: string[];
  status: FilmJobStatus;
  current_shot_index: number;
  completed_shots_count: number;
  total_shots_count: number;
  estimated_total_seconds: number;
  final_export_asset_id: string | null;
  final_export_url: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
  voiceover_script?: string | null;
  voice_id?: string;
  music_prompt?: string | null;
  lut_preset?: LutPreset;
  subtitle_mode?: SubtitleMode;
  delivery_aspect?: DeliveryAspect;
}

export interface PromptPolishRequest {
  prompt: string;
  visual_style?: VisualStyle;
  camera_preset_id?: string | null;
}

export interface PromptPolishResponse {
  original_prompt: string;
  polished_prompt: string;
  suggested_negative_prompt: string;
  visual_style: VisualStyle;
  added_cues: string[];
}

export interface StarterTemplateItem {
  template_id: string;
  title: string;
  subtitle: string;
  prompt: string;
  visual_style: VisualStyle;
  target_duration_sec: number;
  aspect_ratio: AspectRatio;
  audio_mode: AudioMode;
  preset_id: string;
}

export interface StarterTemplatesResponse {
  templates: StarterTemplateItem[];
}

export interface ShotParams {
  motion_intensity: number;
  speed_curve: SpeedCurve;
  lens_mm: LensMm;
  duration_sec: DurationSec;
  quality_mode: QualityMode;
  aspect_ratio: AspectRatio;
  fps: number;
  seed: number | null;
  engine_backend: EngineBackend;
  visual_style?: VisualStyle;
  subtle_film_grain?: boolean;
  audio_mode?: AudioMode;
  audio_prompt?: string;
  audio_negative_prompt?: string;
  audio_steps?: number;
  audio_cfg?: number;
  auto_extend_count?: number;
  enable_audio: boolean;
  upscale_2x: boolean;
  output_resolution?: OutputResolution | null;
  upscale_engine?: UpscaleEngine;
  interpolate_fps: InterpolateFps;
  crop_box: Record<string, number> | null;
  camera_trajectory: Array<Record<string, unknown>> | null;
  source_video_asset_id: string | null;
  dialogue_audio_asset_id?: string | null;
  character_ref_asset_ids: string[];
  simulate_oom: boolean;
}

export interface ProjectCreate {
  name: string;
  default_aspect_ratio?: AspectRatio;
  default_fps?: number;
}

export interface Project {
  id: string;
  name: string;
  slug: string;
  root_dir: string;
  default_aspect_ratio: AspectRatio;
  default_fps: number;
  created_at: string;
  updated_at: string;
}

export interface Asset {
  id: string;
  project_id: string;
  kind: AssetKind;
  rel_path: string;
  sha256: string;
  width: number | null;
  height: number | null;
  duration_ms: number | null;
  fps: number | null;
  file_size_bytes: number;
  media_url: string;
  created_at: string;
}

export interface ShotCreate {
  title: string;
  start_frame_asset_id?: string | null;
  end_frame_asset_id?: string | null;
  prompt?: string;
  negative_prompt?: string;
  preset_id?: string;
  params?: Partial<ShotParams>;
}

export type ShotCreateRequest = ShotCreate;

export interface ShotUpdate {
  title?: string | null;
  sort_order?: number | null;
  start_frame_asset_id?: string | null;
  end_frame_asset_id?: string | null;
  clear_end_frame?: boolean;
  hero_take_id?: string | null;
  prompt?: string | null;
  negative_prompt?: string | null;
  preset_id?: string | null;
  params?: Partial<ShotParams> | null;
}

export type ShotUpdateRequest = ShotUpdate;

export interface Shot {
  id: string;
  project_id: string;
  title: string;
  sort_order: number;
  start_frame_asset_id: string | null;
  end_frame_asset_id?: string | null;
  hero_take_id: string | null;
  parent_shot_id?: string | null;
  parent_take_id?: string | null;
  prompt: string;
  negative_prompt: string;
  preset_id: string;
  params: ShotParams;
  created_at: string;
  updated_at: string;
}

export interface RenderRequest {
  seed?: number | null;
  tier_override?: HardwareTierId | null;
  params_override?: Partial<ShotParams> | null;
  auto_extend_count?: number | null;
}

export interface Take {
  id: string;
  shot_id: string;
  project_id: string;
  asset_id: string | null;
  media_url: string | null;
  thumbnail_rel_path: string | null;
  thumbnail_url: string | null;
  status: TakeStatus;
  tier_profile: HardwareTierId;
  engine_id: string;
  seed: number;
  workflow_hash: string;
  resolved_params: Record<string, unknown>;
  error_code: string | null;
  error_message: string | null;
  suggested_fallback: Record<string, unknown> | null;
  peak_vram_mb: number | null;
  render_duration_ms: number | null;
  has_audio?: boolean;
  audio_mean_volume_db?: number | null;
  chain_group_id?: string | null;
  chain_index?: number;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface TakeExtendRequest {
  title?: string | null;
  prompt?: string | null;
  negative_prompt?: string | null;
  preset_id?: string | null;
  audio_mode?: AudioMode | null;
  audio_prompt?: string | null;
  params_override?: Partial<ShotParams> | null;
  auto_render?: boolean;
  auto_extend_count?: number;
  seed?: number | null;
}

export interface TakeExtendResponse {
  source_take_id: string;
  extracted_frame_asset: Asset;
  shot: Shot;
  queued_take: Take | null;
}

export interface BatchRenderRequest {
  shot_ids?: string[] | null;
  only_missing_hero?: boolean;
  skip_active?: boolean;
  tier_override?: HardwareTierId | null;
}

export interface BatchRenderSkippedShot {
  shot_id: string;
  title: string;
  reason: string;
}

export interface BatchRenderResponse {
  project_id: string;
  queued_count: number;
  skipped_count: number;
  queued_takes: Take[];
  skipped_shots: BatchRenderSkippedShot[];
}

export interface QueueState {
  active: Take | null;
  pending: Take[];
}

export interface HardwareStatus {
  gpu_name: string;
  vram_total_mb: number;
  vram_free_mb: number;
  effective_vram_mb: number;
  ram_total_gb: number;
  disk_free_gb: number;
  platform: string;
  detected_tier: HardwareTierId;
  active_tier: HardwareTierId;
  tier_overridden: boolean;
  ffmpeg_available: boolean;
  ffprobe_available: boolean;
  below_minimum_vram?: boolean;
  minimum_vram_warning?: string | null;
}

export interface EngineStatus {
  engine_id: string;
  connected: boolean;
  url: string;
  managed: boolean;
  vram_used_mb: number;
  vram_total_mb: number;
  missing_nodes: string[];
  allow_lan_engine?: boolean;
}

export interface SystemStatus {
  version: string;
  engine: EngineStatus;
  hardware: HardwareStatus;
  projects_root: string;
  models_dir: string;
  setup_completed: boolean;
}

export interface SettingsUpdate {
  projects_root?: string | null;
  models_dir?: string | null;
  engine_url?: string | null;
  hardware_tier_override?: HardwareTierId | null;
  clear_tier_override?: boolean;
  setup_completed?: boolean | null;
  allow_lan_engine?: boolean;
  managed_engine?: boolean;
}

export type SettingsUpdatePayload = SettingsUpdate;

export interface RemoteEngineTestRequest {
  engine_url: string;
  allow_lan_engine?: boolean;
}

export interface RemoteEngineTestResult {
  reachable: boolean;
  url: string;
  latency_ms: number | null;
  gpu_name: string | null;
  vram_total_mb: number | null;
  vram_free_mb: number | null;
  node_count: number | null;
  error: string | null;
}

export interface DiskUsageBreakdown {
  models_dir: string;
  by_kind: Record<string, number>;
  total_installed_bytes: number;
  partial_downloads_bytes: number;
  disk_free_bytes: number;
  disk_total_bytes: number;
  installed_model_count: number;
}

export interface ModelCleanupUnusedRequest {
  tier_id?: HardwareTierId | null;
  dry_run?: boolean;
}

export interface ModelCleanupUnusedResponse {
  deleted_model_ids: string[];
  freed_bytes: number;
  protected_model_ids: string[];
  dry_run: boolean;
  disk_usage: DiskUsageBreakdown;
}

export interface PresetLoraSpec {
  model_id: string | null;
  filename: string | null;
  download_url: string | null;
  sha256: string | null;
  default_strength: number;
  min_strength: number;
  max_strength: number;
  trigger_phrase?: string;
}

export interface PresetPromptDirectives {
  prefix: string;
  suffix: string;
}

export interface PresetDefaults {
  speed_curve: SpeedCurve;
  lens_mm: LensMm;
  duration_sec: DurationSec;
}

export interface CameraPreset {
  schema_version: string;
  id: string;
  name: string;
  category: PresetCategory;
  description: string;
  preview_media: string;
  engine_compat: string[];
  control_mode: PresetControlMode;
  lora: PresetLoraSpec;
  prompt_directives: PresetPromptDirectives;
  defaults: PresetDefaults;
  trajectory_template: Record<string, unknown>;
  readiness: PresetReadiness;
  is_custom: boolean;
  author: string | null;
  license: string;
}

export interface CameraKeyframe {
  id: string;
  t: number;
  position: [number, number, number];
  rotation_deg: [number, number, number];
  fov_deg: number;
}

export interface CameraExtrinsicFrame {
  frame: number;
  t: number;
  position: [number, number, number];
  rotation_deg: [number, number, number];
  fov_deg: number;
  extrinsic_4x4: [
    [number, number, number, number],
    [number, number, number, number],
    [number, number, number, number],
    [number, number, number, number],
  ];
}

export interface CustomPresetLoraImport {
  filename: string;
  download_url?: string | null;
  sha256?: string | null;
  default_strength: number;
  min_strength: number;
  max_strength: number;
  trigger_phrase?: string;
}

export interface CustomPresetImportRequest {
  schema_version?: string;
  id: string;
  name: string;
  author?: string | null;
  license?: string;
  category: PresetCategory;
  description?: string;
  engine_compat: EngineBackend[];
  control_mode: "camera_lora" | "uni3c" | "recammaster";
  lora: CustomPresetLoraImport;
  prompt_directives: { prefix: string; suffix: string };
  defaults: { speed_curve: SpeedCurve; lens_mm: LensMm; duration_sec: DurationSec };
  trajectory_template?: Record<string, unknown>;
}

export interface StartFrameGenerateRequest {
  prompt: string;
  negative_prompt?: string;
  aspect_ratio?: AspectRatio;
  seed?: number | null;
  character_ref_asset_ids?: string[];
  identity_weight?: number;
  model_preference?: StartFrameModelPreference;
  visual_style?: VisualStyle;
  subtle_film_grain?: boolean;
  tier_override?: HardwareTierId | null;
  shot_id?: string | null;
  simulate_oom?: boolean;
}

export interface StartFrameGenerateResponse {
  asset: Asset;
  shot_id: string | null;
  model_used: string;
  tier_profile: HardwareTierId;
  seed: number;
  workflow_hash: string;
  character_ref_count: number;
  evicted_previous_models: boolean;
  visual_style?: VisualStyle;
  subtle_film_grain?: boolean;
}

export interface VoiceProfile {
  voice_id: string;
  name: string;
  accent: string;
  gender: string;
  style: string;
  model_id: string;
  installed: boolean;
  engine_installed: boolean;
}

export interface VoiceListResponse {
  voices: VoiceProfile[];
  engine_installed: boolean;
  default_voice_id: string;
}

export interface SubtitleSegment {
  index: number;
  start_sec: number;
  end_sec: number;
  text: string;
}

export interface VoiceoverSynthesizeRequest {
  script: string;
  voice_id?: string;
  speed?: number;
  title?: string | null;
}

export interface VoiceoverSynthesizeResponse {
  asset: Asset;
  srt_asset: Asset | null;
  srt_url: string | null;
  srt_text: string;
  segments: SubtitleSegment[];
  duration_sec: number;
  voice_id: string;
  model_used: string;
  oov_words: string[];
}

export interface MusicGenerateRequest {
  prompt: string;
  duration_sec?: number;
  bpm?: number;
  keyscale?: string;
  seed?: number | null;
  title?: string | null;
}

export interface MusicGenerateResponse {
  asset: Asset;
  duration_sec: number;
  prompt: string;
  bpm: number;
  keyscale: string;
  seed: number;
  model_used: string;
}

export type LutPreset =
  | "none"
  | "kodak_2383"
  | "teal_orange"
  | "dark_fantasy_cold"
  | "anime_vivid"
  | "cinema_noir";

export type VideoTransitionType = "cut" | "dissolve" | "dip_to_black" | "whip";

export type DeliveryAspect = "source" | "16:9" | "2.39:1" | "9:16";

export type FramingMode = "cover" | "contain";

export interface LutPresetInfo {
  id: LutPreset;
  name: string;
  description: string;
  available: boolean;
}

export interface TimelineClipInput {
  shot_id: string;
  take_id: string;
  trim_in_ms: number;
  trim_out_ms?: number | null;
}

export interface TimelineExportRequest {
  clips: TimelineClipInput[];
  title?: string;
  fps?: number;
  include_audio_track?: boolean;
  preserve_clip_audio?: boolean;
  audio_crossfade_ms?: AudioCrossfadeMs;
  normalize_loudness?: boolean;
  voiceover_asset_id?: string | null;
  music_asset_id?: string | null;
  music_gain_db?: number;
  sfx_gain_db?: number;
  ducking_db?: number;
  target_lufs?: number;
  subtitle_srt?: string | null;
  burn_subtitles?: boolean;
  lut_preset?: LutPreset;
  transition_type?: VideoTransitionType;
  transition_ms?: number;
  opening_title?: string | null;
  opening_subtitle?: string | null;
  opening_title_sec?: number;
  end_credits?: string | null;
  end_credits_sec?: number;
  delivery_aspect?: DeliveryAspect;
  framing_mode?: FramingMode;
}

export interface TimelineExportResponse {
  asset: Asset;
  clip_count: number;
  total_duration_ms: number;
  width: number;
  height: number;
  fps: number;
  has_audio: boolean;
  audio_crossfade_ms?: number;
  audio_mean_volume_db?: number | null;
  audible_clip_count?: number;
  av_sync_delta_ms?: number | null;
  loudness_normalized?: boolean;
  srt_url?: string | null;
  has_voiceover?: boolean;
  has_music?: boolean;
  ducking_applied?: boolean;
  subtitles_burned?: boolean;
  lut_preset?: LutPreset;
  transition_type?: VideoTransitionType;
  transition_ms?: number;
  has_opening_title?: boolean;
  has_end_credits?: boolean;
  delivery_aspect?: DeliveryAspect;
  framing_mode?: FramingMode;
  download_url: string;
}

export interface TimelineShotSummary {
  shot: Shot;
  hero_take: Take | null;
  completed_takes: Take[];
  start_frame_url: string | null;
}

export interface TimelineState {
  project_id: string;
  default_aspect_ratio: AspectRatio;
  default_fps: number;
  shots: TimelineShotSummary[];
  exports: Asset[];
  audio_assets?: Asset[];
}

export interface ApiErrorPayload {
  error_code: string;
  message: string;
  primary_action: string;
  suggested_fallback?: Record<string, unknown>;
  diagnostic_detail?: string;
}

export interface WsJobStateChangedPayload {
  take_id: string;
  shot_id?: string;
  project_id?: string;
  status: TakeStatus;
  error_code?: string | null;
  error_message?: string | null;
  primary_action?: string | null;
  suggested_fallback?: Record<string, unknown> | null;
  has_audio?: boolean;
  audio_mean_volume_db?: number | null;
}

export interface WsShotCreatedPayload {
  project_id: string;
  shot_id: string;
  parent_shot_id?: string | null;
  parent_take_id?: string | null;
  sort_order?: number;
}

export interface WsJobProgressPayload {
  take_id: string;
  shot_id?: string;
  stage: string;
  step: number;
  total_steps: number;
  eta_sec: number;
}

export interface WsJobPreviewPayload {
  take_id: string;
  format: "jpeg_base64";
  data: string;
}

export interface WsDownloadProgressPayload {
  model_id: string;
  bytes_done: number;
  bytes_total: number;
  speed_bps: number;
  status: string;
}

export interface WsEngineHealthPayload {
  connected: boolean;
  vram_used_mb: number;
  vram_total_mb: number;
}

export type WsEventEnvelope =
  | {
      type: "job.state_changed";
      payload: WsJobStateChangedPayload;
      timestamp?: string;
    }
  | {
      type: "job.progress";
      payload: WsJobProgressPayload;
      timestamp?: string;
    }
  | {
      type: "job.preview";
      payload: WsJobPreviewPayload;
      timestamp?: string;
    }
  | {
      type: "download.progress";
      payload: WsDownloadProgressPayload;
      timestamp?: string;
    }
  | {
      type: "engine.health";
      payload: WsEngineHealthPayload;
      timestamp?: string;
    }
  | {
      type: "shot.created";
      payload: WsShotCreatedPayload;
      timestamp?: string;
    };

export type WsEventType = WsEventEnvelope["type"];
