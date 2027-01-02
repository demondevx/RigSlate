import type {
  ApiErrorPayload,
  AspectRatio,
  Asset,
  AssetKind,
  AudioMode,
  CameraPreset,
  DurationSec,
  EngineBackend,
  EngineStatus,
  HardwareStatus,
  HardwareTierId,
  InterpolateFps,
  LensMm,
  OutputResolution,
  PresetCategory,
  PresetControlMode,
  PresetDefaults,
  PresetLoraSpec,
  PresetPromptDirectives,
  PresetReadiness,
  Project,
  ProjectCreate,
  QualityMode,
  QueueState,
  RemoteEngineTestRequest,
  RemoteEngineTestResult,
  RenderRequest,
  SettingsUpdate,
  SettingsUpdatePayload,
  Shot,
  ShotCreate,
  ShotParams,
  ShotUpdate,
  SpeedCurve,
  SystemStatus,
  Take,
  TakeStatus,
  UpscaleEngine,
  VisualStyle,
} from "../types/api";

const API_V1_PREFIX = "/api/v1";

const ASPECT_RATIOS: readonly AspectRatio[] = ["16:9", "9:16", "1:1", "2.39:1"];
const ASSET_KINDS: readonly AssetKind[] = [
  "start_frame",
  "character_ref",
  "source_video",
  "rendered_take",
  "timeline_export",
  "voiceover",
  "music",
  "subtitle",
];
const TAKE_STATUSES: readonly TakeStatus[] = [
  "queued",
  "preparing",
  "running",
  "postprocessing",
  "completed",
  "failed",
  "cancelled",
];
const SPEED_CURVES: readonly SpeedCurve[] = [
  "linear",
  "ease_in",
  "ease_out",
  "ease_in_out",
];
const QUALITY_MODES: readonly QualityMode[] = ["fast_draft", "standard", "high"];
const HARDWARE_TIER_IDS: readonly HardwareTierId[] = [
  "tier_low_8g",
  "tier_mid_12g",
  "tier_std_16g",
  "tier_pro_24g",
];
const PRESET_CATEGORIES: readonly PresetCategory[] = [
  "push_pull",
  "dolly_track",
  "orbit_arc",
  "crane_aerial",
  "handheld_rig",
  "stylized_lens",
];
const PRESET_READINESS_VALUES: readonly PresetReadiness[] = [
  "ready",
  "missing_lora",
  "missing_base_model",
];
const ENGINE_BACKENDS: readonly EngineBackend[] = [
  "wan22_i2v",
  "wan21_i2v",
  "ltx_i2v",
  "uni3c_3dcam",
  "recammaster_v2v",
  "wan22_s2v",
];
const LENS_MM_VALUES: readonly LensMm[] = [24, 35, 50, 85];
const DURATION_SEC_VALUES: readonly DurationSec[] = [3, 5];
const INTERPOLATE_FPS_VALUES: readonly InterpolateFps[] = [0, 24, 48, 60];
const OUTPUT_RESOLUTIONS: readonly OutputResolution[] = [
  "480p",
  "720p",
  "1080p",
  "2k",
];
const UPSCALE_ENGINES: readonly UpscaleEngine[] = [
  "seedvr2_3b",
  "seedvr2_7b",
  "realesrgan",
];
const PRESET_CONTROL_MODES: readonly PresetControlMode[] = [
  "camera_lora",
  "uni3c",
  "recammaster",
];
const AUDIO_MODES: readonly AudioMode[] = ["off", "mmaudio", "ltx_native"];
const VISUAL_STYLES: readonly VisualStyle[] = [
  "live_action_realism",
  "anime_2d",
  "cgi_3d",
  "cartoon_stylized",
  "custom_raw",
];
const DEFAULT_AUDIO_NEGATIVE_PROMPT =
  "music, speech, static, buzzing, harsh noise, distortion, clipping, mismatched footsteps";

export type TakeExportFormat = "mp4" | "png_sequence";

export interface TakeExportResult {
  take_id: string;
  format: string;
  rel_path: string;
  download_url: string;
  file_size_bytes: number;
}

export interface HardwareTierProfile {
  tier_id: HardwareTierId;
  label: string;
  min_vram_gb: number;
  min_ram_gb: number;
  default_video_model_id: string;
  quantization: string;
  max_width: number;
  max_height: number;
  draft_steps: number;
  quality_steps: number;
  tiled_vae_decode: boolean;
  tiled_vae_encode: boolean;
  cpu_text_encoder_offload: boolean;
  block_swap_count: number;
  enable_teacache: boolean;
  workflow_template: string;
  supports_uni3c: boolean;
  supports_recammaster: boolean;
}

export interface EngineLogsResult {
  logs: string;
}

export type {
  RemoteEngineTestRequest,
  RemoteEngineTestResult,
  SettingsUpdate,
  SettingsUpdatePayload,
};

export class RigSlateApiError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly primaryAction: string;
  readonly suggestedFallback?: Record<string, unknown>;
  readonly diagnosticDetail?: string;

  constructor(status: number, payload: ApiErrorPayload) {
    super(payload.message);
    this.name = "RigSlateApiError";
    this.status = status;
    this.errorCode = payload.error_code;
    this.primaryAction = payload.primary_action;
    this.suggestedFallback = payload.suggested_fallback;
    this.diagnosticDetail = payload.diagnostic_detail;
  }

  toPayload(): ApiErrorPayload {
    const payload: ApiErrorPayload = {
      error_code: this.errorCode,
      message: this.message,
      primary_action: this.primaryAction,
    };
    if (this.suggestedFallback !== undefined) {
      payload.suggested_fallback = this.suggestedFallback;
    }
    if (this.diagnosticDetail !== undefined) {
      payload.diagnostic_detail = this.diagnosticDetail;
    }
    return payload;
  }
}

export function toApiErrorPayload(error: unknown): ApiErrorPayload {
  if (error instanceof RigSlateApiError) {
    return error.toPayload();
  }
  if (error instanceof Error) {
    return {
      error_code: "CLIENT_ERROR",
      message: error.message || "Unexpected request error.",
      primary_action: "Retry Operation",
      diagnostic_detail: error.stack,
    };
  }
  return {
    error_code: "UNKNOWN_ERROR",
    message: "Unexpected error occurred.",
    primary_action: "Retry Operation",
    diagnostic_detail: String(error),
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isOneOf<T extends string | number>(
  value: unknown,
  allowed: readonly T[],
): value is T {
  for (const candidate of allowed) {
    if (value === candidate) {
      return true;
    }
  }
  return false;
}

function invalidResponseError(detail: string): RigSlateApiError {
  return new RigSlateApiError(502, {
    error_code: "INVALID_RESPONSE",
    message: "Server returned an unexpected response payload.",
    primary_action: "Reload Studio",
    diagnostic_detail: detail,
  });
}

function requireRecord(value: unknown, context: string): Record<string, unknown> {
  if (!isRecord(value)) {
    throw invalidResponseError(`Expected object for ${context}.`);
  }
  return value;
}

function readString(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): string {
  const value = obj[key];
  if (typeof value !== "string") {
    throw invalidResponseError(`Expected string at ${context}.${key}.`);
  }
  return value;
}

function readStringWithDefault(
  obj: Record<string, unknown>,
  key: string,
  fallback: string,
  context: string,
): string {
  const value = obj[key];
  if (value === undefined || value === null) {
    return fallback;
  }
  if (typeof value !== "string") {
    throw invalidResponseError(`Expected string at ${context}.${key}.`);
  }
  return value;
}

function readNullableString(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): string | null {
  const value = obj[key];
  if (value === undefined || value === null) {
    return null;
  }
  if (typeof value !== "string") {
    throw invalidResponseError(`Expected string or null at ${context}.${key}.`);
  }
  return value;
}

function readNumber(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): number {
  const value = obj[key];
  if (!isFiniteNumber(value)) {
    throw invalidResponseError(`Expected number at ${context}.${key}.`);
  }
  return value;
}

function readNumberWithDefault(
  obj: Record<string, unknown>,
  key: string,
  fallback: number,
  context: string,
): number {
  const value = obj[key];
  if (value === undefined || value === null) {
    return fallback;
  }
  if (!isFiniteNumber(value)) {
    throw invalidResponseError(`Expected number at ${context}.${key}.`);
  }
  return value;
}

function readNullableNumber(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): number | null {
  const value = obj[key];
  if (value === undefined || value === null) {
    return null;
  }
  if (!isFiniteNumber(value)) {
    throw invalidResponseError(`Expected number or null at ${context}.${key}.`);
  }
  return value;
}

function readBoolean(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): boolean {
  const value = obj[key];
  if (typeof value !== "boolean") {
    throw invalidResponseError(`Expected boolean at ${context}.${key}.`);
  }
  return value;
}

function readBooleanWithDefault(
  obj: Record<string, unknown>,
  key: string,
  fallback: boolean,
  context: string,
): boolean {
  const value = obj[key];
  if (value === undefined || value === null) {
    return fallback;
  }
  if (typeof value !== "boolean") {
    throw invalidResponseError(`Expected boolean at ${context}.${key}.`);
  }
  return value;
}

function readEnum<T extends string | number>(
  obj: Record<string, unknown>,
  key: string,
  allowed: readonly T[],
  context: string,
): T {
  const value = obj[key];
  if (!isOneOf(value, allowed)) {
    throw invalidResponseError(`Invalid enum value at ${context}.${key}.`);
  }
  return value;
}

function readEnumWithDefault<T extends string | number>(
  obj: Record<string, unknown>,
  key: string,
  allowed: readonly T[],
  fallback: T,
  context: string,
): T {
  const value = obj[key];
  if (value === undefined || value === null) {
    return fallback;
  }
  if (!isOneOf(value, allowed)) {
    throw invalidResponseError(`Invalid enum value at ${context}.${key}.`);
  }
  return value;
}

function readStringArray(
  obj: Record<string, unknown>,
  key: string,
  context: string,
  defaultEmpty = false,
): string[] {
  const value = obj[key];
  if (value === undefined && defaultEmpty) {
    return [];
  }
  if (!Array.isArray(value)) {
    throw invalidResponseError(`Expected string array at ${context}.${key}.`);
  }
  const result: string[] = [];
  for (const item of value) {
    if (typeof item !== "string") {
      throw invalidResponseError(`Expected string element in ${context}.${key}.`);
    }
    result.push(item);
  }
  return result;
}

function readNullableNumberRecord(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): Record<string, number> | null {
  const value = obj[key];
  if (value === undefined || value === null) {
    return null;
  }
  if (!isRecord(value)) {
    throw invalidResponseError(`Expected numeric record or null at ${context}.${key}.`);
  }
  const result: Record<string, number> = {};
  for (const [entryKey, entryVal] of Object.entries(value)) {
    if (!isFiniteNumber(entryVal)) {
      throw invalidResponseError(
        `Expected finite number at ${context}.${key}.${entryKey}.`,
      );
    }
    result[entryKey] = entryVal;
  }
  return result;
}

function readNullableRecordArray(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): Array<Record<string, unknown>> | null {
  const value = obj[key];
  if (value === undefined || value === null) {
    return null;
  }
  if (!Array.isArray(value)) {
    throw invalidResponseError(`Expected object array or null at ${context}.${key}.`);
  }
  const result: Array<Record<string, unknown>> = [];
  for (const item of value) {
    if (!isRecord(item)) {
      throw invalidResponseError(`Expected object element in ${context}.${key}.`);
    }
    result.push(item);
  }
  return result;
}

function readRecordWithDefault(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): Record<string, unknown> {
  const value = obj[key];
  if (value === undefined) {
    return {};
  }
  if (!isRecord(value)) {
    throw invalidResponseError(`Expected object at ${context}.${key}.`);
  }
  return value;
}

function readNullableRecord(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): Record<string, unknown> | null {
  const value = obj[key];
  if (value === undefined || value === null) {
    return null;
  }
  if (!isRecord(value)) {
    throw invalidResponseError(`Expected object or null at ${context}.${key}.`);
  }
  return value;
}

function decodeShotParams(raw: unknown): ShotParams {
  const obj = requireRecord(raw, "ShotParams");
  const params: ShotParams = {
    motion_intensity: readNumberWithDefault(obj, "motion_intensity", 0.85, "ShotParams"),
    speed_curve: readEnumWithDefault(
      obj,
      "speed_curve",
      SPEED_CURVES,
      "ease_in_out",
      "ShotParams",
    ),
    lens_mm: readEnumWithDefault(obj, "lens_mm", LENS_MM_VALUES, 35, "ShotParams"),
    duration_sec: readEnumWithDefault(
      obj,
      "duration_sec",
      DURATION_SEC_VALUES,
      5,
      "ShotParams",
    ),
    quality_mode: readEnumWithDefault(
      obj,
      "quality_mode",
      QUALITY_MODES,
      "fast_draft",
      "ShotParams",
    ),
    aspect_ratio: readEnumWithDefault(
      obj,
      "aspect_ratio",
      ASPECT_RATIOS,
      "16:9",
      "ShotParams",
    ),
    fps: readNumberWithDefault(obj, "fps", 16, "ShotParams"),
    seed: readNullableNumber(obj, "seed", "ShotParams"),
    engine_backend: readEnumWithDefault(
      obj,
      "engine_backend",
      ENGINE_BACKENDS,
      "wan22_i2v",
      "ShotParams",
    ),
    visual_style: readEnumWithDefault(
      obj,
      "visual_style",
      VISUAL_STYLES,
      "custom_raw",
      "ShotParams",
    ),
    subtle_film_grain: readBooleanWithDefault(
      obj,
      "subtle_film_grain",
      false,
      "ShotParams",
    ),
    audio_mode: readEnumWithDefault(
      obj,
      "audio_mode",
      AUDIO_MODES,
      "off",
      "ShotParams",
    ),
    audio_prompt: readStringWithDefault(obj, "audio_prompt", "", "ShotParams"),
    audio_negative_prompt: readStringWithDefault(
      obj,
      "audio_negative_prompt",
      DEFAULT_AUDIO_NEGATIVE_PROMPT,
      "ShotParams",
    ),
    audio_steps: readNumberWithDefault(obj, "audio_steps", 25, "ShotParams"),
    audio_cfg: readNumberWithDefault(obj, "audio_cfg", 4.0, "ShotParams"),
    auto_extend_count: readNumberWithDefault(
      obj,
      "auto_extend_count",
      0,
      "ShotParams",
    ),
    enable_audio: readBooleanWithDefault(obj, "enable_audio", false, "ShotParams"),
    upscale_2x: readBooleanWithDefault(obj, "upscale_2x", false, "ShotParams"),
    interpolate_fps: readEnumWithDefault(
      obj,
      "interpolate_fps",
      INTERPOLATE_FPS_VALUES,
      0,
      "ShotParams",
    ),
    crop_box: readNullableNumberRecord(obj, "crop_box", "ShotParams"),
    camera_trajectory: readNullableRecordArray(obj, "camera_trajectory", "ShotParams"),
    source_video_asset_id: readNullableString(obj, "source_video_asset_id", "ShotParams"),
    character_ref_asset_ids: readStringArray(
      obj,
      "character_ref_asset_ids",
      "ShotParams",
      true,
    ),
    simulate_oom: readBooleanWithDefault(obj, "simulate_oom", false, "ShotParams"),
  };

  if (Object.prototype.hasOwnProperty.call(obj, "output_resolution")) {
    const rawOutputResolution = obj["output_resolution"];
    if (rawOutputResolution === null) {
      params.output_resolution = null;
    } else if (rawOutputResolution !== undefined) {
      if (!isOneOf(rawOutputResolution, OUTPUT_RESOLUTIONS)) {
        throw invalidResponseError(
          "Invalid enum value at ShotParams.output_resolution.",
        );
      }
      params.output_resolution = rawOutputResolution;
    }
  }

  if (Object.prototype.hasOwnProperty.call(obj, "upscale_engine")) {
    const rawUpscaleEngine = obj["upscale_engine"];
    if (rawUpscaleEngine !== undefined && rawUpscaleEngine !== null) {
      if (!isOneOf(rawUpscaleEngine, UPSCALE_ENGINES)) {
        throw invalidResponseError(
          "Invalid enum value at ShotParams.upscale_engine.",
        );
      }
      params.upscale_engine = rawUpscaleEngine;
    }
  }

  if (obj["dialogue_audio_asset_id"] !== undefined) {
    params.dialogue_audio_asset_id = readNullableString(
      obj,
      "dialogue_audio_asset_id",
      "ShotParams",
    );
  }

  return params;
}

function serializeShotParamsPatch(
  params: Partial<ShotParams>,
): Partial<ShotParams> {
  const serialized: Partial<ShotParams> = { ...params };
  if (serialized.output_resolution === undefined) {
    delete serialized.output_resolution;
  }
  if (serialized.upscale_engine === undefined) {
    delete serialized.upscale_engine;
  }
  if (serialized.dialogue_audio_asset_id === undefined) {
    delete serialized.dialogue_audio_asset_id;
  }
  return serialized;
}

function decodeProject(raw: unknown): Project {
  const obj = requireRecord(raw, "Project");
  return {
    id: readString(obj, "id", "Project"),
    name: readString(obj, "name", "Project"),
    slug: readString(obj, "slug", "Project"),
    root_dir: readString(obj, "root_dir", "Project"),
    default_aspect_ratio: readEnum(obj, "default_aspect_ratio", ASPECT_RATIOS, "Project"),
    default_fps: readNumber(obj, "default_fps", "Project"),
    created_at: readString(obj, "created_at", "Project"),
    updated_at: readString(obj, "updated_at", "Project"),
  };
}

function decodeAsset(raw: unknown): Asset {
  const obj = requireRecord(raw, "Asset");
  return {
    id: readString(obj, "id", "Asset"),
    project_id: readString(obj, "project_id", "Asset"),
    kind: readEnum(obj, "kind", ASSET_KINDS, "Asset"),
    rel_path: readString(obj, "rel_path", "Asset"),
    sha256: readString(obj, "sha256", "Asset"),
    width: readNullableNumber(obj, "width", "Asset"),
    height: readNullableNumber(obj, "height", "Asset"),
    duration_ms: readNullableNumber(obj, "duration_ms", "Asset"),
    fps: readNullableNumber(obj, "fps", "Asset"),
    file_size_bytes: readNumber(obj, "file_size_bytes", "Asset"),
    media_url: readString(obj, "media_url", "Asset"),
    created_at: readString(obj, "created_at", "Asset"),
  };
}

function decodeShot(raw: unknown): Shot {
  const obj = requireRecord(raw, "Shot");
  const shot: Shot = {
    id: readString(obj, "id", "Shot"),
    project_id: readString(obj, "project_id", "Shot"),
    title: readString(obj, "title", "Shot"),
    sort_order: readNumber(obj, "sort_order", "Shot"),
    start_frame_asset_id: readNullableString(obj, "start_frame_asset_id", "Shot"),
    hero_take_id: readNullableString(obj, "hero_take_id", "Shot"),
    parent_shot_id: readNullableString(obj, "parent_shot_id", "Shot"),
    parent_take_id: readNullableString(obj, "parent_take_id", "Shot"),
    prompt: readString(obj, "prompt", "Shot"),
    negative_prompt: readString(obj, "negative_prompt", "Shot"),
    preset_id: readString(obj, "preset_id", "Shot"),
    params: decodeShotParams(obj["params"]),
    created_at: readString(obj, "created_at", "Shot"),
    updated_at: readString(obj, "updated_at", "Shot"),
  };
  if (obj["end_frame_asset_id"] !== undefined) {
    shot.end_frame_asset_id = readNullableString(
      obj,
      "end_frame_asset_id",
      "Shot",
    );
  }
  return shot;
}

function decodeTake(raw: unknown): Take {
  const obj = requireRecord(raw, "Take");
  return {
    id: readString(obj, "id", "Take"),
    shot_id: readString(obj, "shot_id", "Take"),
    project_id: readString(obj, "project_id", "Take"),
    asset_id: readNullableString(obj, "asset_id", "Take"),
    media_url: readNullableString(obj, "media_url", "Take"),
    thumbnail_rel_path: readNullableString(obj, "thumbnail_rel_path", "Take"),
    thumbnail_url: readNullableString(obj, "thumbnail_url", "Take"),
    status: readEnum(obj, "status", TAKE_STATUSES, "Take"),
    tier_profile: readEnum(obj, "tier_profile", HARDWARE_TIER_IDS, "Take"),
    engine_id: readString(obj, "engine_id", "Take"),
    seed: readNumber(obj, "seed", "Take"),
    workflow_hash: readString(obj, "workflow_hash", "Take"),
    resolved_params: readRecordWithDefault(obj, "resolved_params", "Take"),
    error_code: readNullableString(obj, "error_code", "Take"),
    error_message: readNullableString(obj, "error_message", "Take"),
    suggested_fallback: readNullableRecord(obj, "suggested_fallback", "Take"),
    peak_vram_mb: readNullableNumber(obj, "peak_vram_mb", "Take"),
    render_duration_ms: readNullableNumber(obj, "render_duration_ms", "Take"),
    has_audio: readBooleanWithDefault(obj, "has_audio", false, "Take"),
    audio_mean_volume_db: readNullableNumber(obj, "audio_mean_volume_db", "Take"),
    chain_group_id: readNullableString(obj, "chain_group_id", "Take"),
    chain_index: readNumberWithDefault(obj, "chain_index", 0, "Take"),
    created_at: readString(obj, "created_at", "Take"),
    started_at: readNullableString(obj, "started_at", "Take"),
    completed_at: readNullableString(obj, "completed_at", "Take"),
  };
}

function decodeQueueState(raw: unknown): QueueState {
  const obj = requireRecord(raw, "QueueState");
  const activeRaw = obj["active"];
  const active =
    activeRaw === undefined || activeRaw === null ? null : decodeTake(activeRaw);
  const pendingRaw = obj["pending"];
  let pending: Take[] = [];
  if (pendingRaw !== undefined) {
    if (!Array.isArray(pendingRaw)) {
      throw invalidResponseError("Expected array at QueueState.pending.");
    }
    pending = pendingRaw.map((entry) => decodeTake(entry));
  }
  return { active, pending };
}

function decodeHardwareStatus(raw: unknown): HardwareStatus {
  const obj = requireRecord(raw, "HardwareStatus");
  return {
    gpu_name: readString(obj, "gpu_name", "HardwareStatus"),
    vram_total_mb: readNumber(obj, "vram_total_mb", "HardwareStatus"),
    vram_free_mb: readNumber(obj, "vram_free_mb", "HardwareStatus"),
    effective_vram_mb: readNumber(obj, "effective_vram_mb", "HardwareStatus"),
    ram_total_gb: readNumber(obj, "ram_total_gb", "HardwareStatus"),
    disk_free_gb: readNumber(obj, "disk_free_gb", "HardwareStatus"),
    platform: readString(obj, "platform", "HardwareStatus"),
    detected_tier: readEnum(obj, "detected_tier", HARDWARE_TIER_IDS, "HardwareStatus"),
    active_tier: readEnum(obj, "active_tier", HARDWARE_TIER_IDS, "HardwareStatus"),
    tier_overridden: readBoolean(obj, "tier_overridden", "HardwareStatus"),
    ffmpeg_available: readBoolean(obj, "ffmpeg_available", "HardwareStatus"),
    ffprobe_available: readBoolean(obj, "ffprobe_available", "HardwareStatus"),
    below_minimum_vram: readBooleanWithDefault(
      obj,
      "below_minimum_vram",
      false,
      "HardwareStatus",
    ),
    minimum_vram_warning: readNullableString(
      obj,
      "minimum_vram_warning",
      "HardwareStatus",
    ),
  };
}

function decodeEngineStatus(raw: unknown): EngineStatus {
  const obj = requireRecord(raw, "EngineStatus");
  return {
    engine_id: readString(obj, "engine_id", "EngineStatus"),
    connected: readBoolean(obj, "connected", "EngineStatus"),
    url: readString(obj, "url", "EngineStatus"),
    managed: readBoolean(obj, "managed", "EngineStatus"),
    vram_used_mb: readNumberWithDefault(obj, "vram_used_mb", 0, "EngineStatus"),
    vram_total_mb: readNumberWithDefault(obj, "vram_total_mb", 0, "EngineStatus"),
    missing_nodes: readStringArray(obj, "missing_nodes", "EngineStatus", true),
    allow_lan_engine: readBooleanWithDefault(
      obj,
      "allow_lan_engine",
      false,
      "EngineStatus",
    ),
  };
}

function decodeSystemStatus(raw: unknown): SystemStatus {
  const obj = requireRecord(raw, "SystemStatus");
  return {
    version: readString(obj, "version", "SystemStatus"),
    engine: decodeEngineStatus(obj["engine"]),
    hardware: decodeHardwareStatus(obj["hardware"]),
    projects_root: readString(obj, "projects_root", "SystemStatus"),
    models_dir: readString(obj, "models_dir", "SystemStatus"),
    setup_completed: readBoolean(obj, "setup_completed", "SystemStatus"),
  };
}

function decodePresetLoraSpec(raw: unknown): PresetLoraSpec {
  const obj = requireRecord(raw, "PresetLoraSpec");
  const spec: PresetLoraSpec = {
    model_id: readNullableString(obj, "model_id", "PresetLoraSpec"),
    filename: readNullableString(obj, "filename", "PresetLoraSpec"),
    download_url: readNullableString(obj, "download_url", "PresetLoraSpec"),
    sha256: readNullableString(obj, "sha256", "PresetLoraSpec"),
    default_strength: readNumberWithDefault(
      obj,
      "default_strength",
      0.85,
      "PresetLoraSpec",
    ),
    min_strength: readNumberWithDefault(obj, "min_strength", 0.3, "PresetLoraSpec"),
    max_strength: readNumberWithDefault(obj, "max_strength", 1.3, "PresetLoraSpec"),
  };
  if (obj["trigger_phrase"] !== undefined) {
    spec.trigger_phrase = readStringWithDefault(
      obj,
      "trigger_phrase",
      "",
      "PresetLoraSpec",
    );
  }
  return spec;
}

function decodePresetPromptDirectives(raw: unknown): PresetPromptDirectives {
  const obj = requireRecord(raw, "PresetPromptDirectives");
  return {
    prefix: readString(obj, "prefix", "PresetPromptDirectives"),
    suffix: readString(obj, "suffix", "PresetPromptDirectives"),
  };
}

function decodePresetDefaults(raw: unknown): PresetDefaults {
  const obj = requireRecord(raw, "PresetDefaults");
  return {
    speed_curve: readEnumWithDefault(
      obj,
      "speed_curve",
      SPEED_CURVES,
      "ease_in_out",
      "PresetDefaults",
    ),
    lens_mm: readEnumWithDefault(obj, "lens_mm", LENS_MM_VALUES, 35, "PresetDefaults"),
    duration_sec: readEnumWithDefault(
      obj,
      "duration_sec",
      DURATION_SEC_VALUES,
      5,
      "PresetDefaults",
    ),
  };
}

function decodeCameraPreset(raw: unknown): CameraPreset {
  const obj = requireRecord(raw, "CameraPreset");
  return {
    schema_version: readStringWithDefault(obj, "schema_version", "1.0", "CameraPreset"),
    id: readString(obj, "id", "CameraPreset"),
    name: readString(obj, "name", "CameraPreset"),
    category: readEnum(obj, "category", PRESET_CATEGORIES, "CameraPreset"),
    description: readString(obj, "description", "CameraPreset"),
    preview_media: readString(obj, "preview_media", "CameraPreset"),
    engine_compat: readStringArray(obj, "engine_compat", "CameraPreset"),
    control_mode: readEnumWithDefault(
      obj,
      "control_mode",
      PRESET_CONTROL_MODES,
      "camera_lora",
      "CameraPreset",
    ),
    lora: decodePresetLoraSpec(obj["lora"]),
    prompt_directives: decodePresetPromptDirectives(obj["prompt_directives"]),
    defaults: decodePresetDefaults(obj["defaults"]),
    trajectory_template: readRecordWithDefault(obj, "trajectory_template", "CameraPreset"),
    readiness: readEnumWithDefault(
      obj,
      "readiness",
      PRESET_READINESS_VALUES,
      "ready",
      "CameraPreset",
    ),
    is_custom: readBooleanWithDefault(obj, "is_custom", false, "CameraPreset"),
    author: readNullableString(obj, "author", "CameraPreset"),
    license: readStringWithDefault(obj, "license", "MIT", "CameraPreset"),
  };
}

function decodeTakeExportResult(raw: unknown): TakeExportResult {
  const obj = requireRecord(raw, "TakeExportResult");
  return {
    take_id: readString(obj, "take_id", "TakeExportResult"),
    format: readString(obj, "format", "TakeExportResult"),
    rel_path: readString(obj, "rel_path", "TakeExportResult"),
    download_url: readString(obj, "download_url", "TakeExportResult"),
    file_size_bytes: readNumber(obj, "file_size_bytes", "TakeExportResult"),
  };
}

function decodeHardwareTierProfile(raw: unknown): HardwareTierProfile {
  const obj = requireRecord(raw, "HardwareTierProfile");
  return {
    tier_id: readEnum(obj, "tier_id", HARDWARE_TIER_IDS, "HardwareTierProfile"),
    label: readString(obj, "label", "HardwareTierProfile"),
    min_vram_gb: readNumber(obj, "min_vram_gb", "HardwareTierProfile"),
    min_ram_gb: readNumber(obj, "min_ram_gb", "HardwareTierProfile"),
    default_video_model_id: readString(
      obj,
      "default_video_model_id",
      "HardwareTierProfile",
    ),
    quantization: readString(obj, "quantization", "HardwareTierProfile"),
    max_width: readNumber(obj, "max_width", "HardwareTierProfile"),
    max_height: readNumber(obj, "max_height", "HardwareTierProfile"),
    draft_steps: readNumber(obj, "draft_steps", "HardwareTierProfile"),
    quality_steps: readNumber(obj, "quality_steps", "HardwareTierProfile"),
    tiled_vae_decode: readBoolean(obj, "tiled_vae_decode", "HardwareTierProfile"),
    tiled_vae_encode: readBooleanWithDefault(
      obj,
      "tiled_vae_encode",
      false,
      "HardwareTierProfile",
    ),
    cpu_text_encoder_offload: readBoolean(
      obj,
      "cpu_text_encoder_offload",
      "HardwareTierProfile",
    ),
    block_swap_count: readNumber(obj, "block_swap_count", "HardwareTierProfile"),
    enable_teacache: readBoolean(obj, "enable_teacache", "HardwareTierProfile"),
    workflow_template: readString(obj, "workflow_template", "HardwareTierProfile"),
    supports_uni3c: readBoolean(obj, "supports_uni3c", "HardwareTierProfile"),
    supports_recammaster: readBoolean(
      obj,
      "supports_recammaster",
      "HardwareTierProfile",
    ),
  };
}

function decodeEngineLogsResult(raw: unknown): EngineLogsResult {
  const obj = requireRecord(raw, "EngineLogsResult");
  return {
    logs: readString(obj, "logs", "EngineLogsResult"),
  };
}

function decodeRemoteEngineTestResult(raw: unknown): RemoteEngineTestResult {
  const obj = requireRecord(raw, "RemoteEngineTestResult");
  return {
    reachable: readBoolean(obj, "reachable", "RemoteEngineTestResult"),
    url: readString(obj, "url", "RemoteEngineTestResult"),
    latency_ms: readNullableNumber(obj, "latency_ms", "RemoteEngineTestResult"),
    gpu_name: readNullableString(obj, "gpu_name", "RemoteEngineTestResult"),
    vram_total_mb: readNullableNumber(obj, "vram_total_mb", "RemoteEngineTestResult"),
    vram_free_mb: readNullableNumber(obj, "vram_free_mb", "RemoteEngineTestResult"),
    node_count: readNullableNumber(obj, "node_count", "RemoteEngineTestResult"),
    error: readNullableString(obj, "error", "RemoteEngineTestResult"),
  };
}

function decodeArray<T>(
  raw: unknown,
  itemDecoder: (entry: unknown) => T,
  context: string,
): T[] {
  if (!Array.isArray(raw)) {
    throw invalidResponseError(`Expected array for ${context}.`);
  }
  return raw.map((entry) => itemDecoder(entry));
}

function defaultActionForStatus(status: number): string {
  if (status === 404) {
    return "Reload Project";
  }
  if (status === 400 || status === 422) {
    return "Check Input Values";
  }
  if (status === 409) {
    return "Resolve Conflict";
  }
  if (status === 503 || status === 502) {
    return "Restart Local Engine";
  }
  return "Retry Operation";
}

function parseErrorPayload(
  raw: unknown,
  status: number,
  fallbackText: string,
): ApiErrorPayload {
  if (isRecord(raw)) {
    const errorCode = raw["error_code"];
    const message = raw["message"];
    if (typeof errorCode === "string" && typeof message === "string") {
      const primaryActionRaw = raw["primary_action"];
      const payload: ApiErrorPayload = {
        error_code: errorCode,
        message,
        primary_action:
          typeof primaryActionRaw === "string" && primaryActionRaw.length > 0
            ? primaryActionRaw
            : defaultActionForStatus(status),
      };
      const suggestedFallback = raw["suggested_fallback"];
      if (isRecord(suggestedFallback)) {
        payload.suggested_fallback = suggestedFallback;
      }
      const diagnosticDetail = raw["diagnostic_detail"];
      if (typeof diagnosticDetail === "string") {
        payload.diagnostic_detail = diagnosticDetail;
      }
      return payload;
    }

    const detail = raw["detail"];
    if (isRecord(detail)) {
      return parseErrorPayload(detail, status, fallbackText);
    }
    if (typeof detail === "string" && detail.length > 0) {
      return {
        error_code:
          status === 404
            ? "NOT_FOUND"
            : status === 422
              ? "VALIDATION_ERROR"
              : `HTTP_${status}`,
        message: detail,
        primary_action: defaultActionForStatus(status),
      };
    }
    if (Array.isArray(detail)) {
      const messages: string[] = [];
      for (const item of detail) {
        if (isRecord(item) && typeof item["msg"] === "string") {
          messages.push(item["msg"]);
        }
      }
      return {
        error_code: "VALIDATION_ERROR",
        message:
          messages.length > 0 ? messages.join("; ") : "Request validation failed.",
        primary_action: "Check Input Values",
        diagnostic_detail: JSON.stringify(detail),
      };
    }
  }

  const trimmed = fallbackText.trim();
  return {
    error_code: status === 502 || status === 503 ? "ENGINE_DISCONNECTED" : `HTTP_${status}`,
    message: trimmed.length > 0 ? trimmed : `Request failed with status ${status}.`,
    primary_action: defaultActionForStatus(status),
  };
}

async function parseResponseError(response: Response): Promise<RigSlateApiError> {
  let rawText = "";
  try {
    rawText = await response.text();
  } catch {
    rawText = "";
  }

  let parsedJson: unknown = null;
  if (rawText.trim().length > 0) {
    try {
      parsedJson = JSON.parse(rawText) as unknown;
    } catch {
      parsedJson = null;
    }
  }

  const payload = parseErrorPayload(parsedJson, response.status, rawText);
  return new RigSlateApiError(response.status, payload);
}

async function executeFetch(path: string, init: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_V1_PREFIX}${path}`, init);
  } catch (error: unknown) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error;
    }
    throw new RigSlateApiError(0, {
      error_code: "SERVER_UNREACHABLE",
      message: "Unable to reach the local RigSlate server.",
      primary_action: "Check Local Server",
      diagnostic_detail: error instanceof Error ? error.message : String(error),
    });
  }

  if (!response.ok) {
    throw await parseResponseError(response);
  }
  return response;
}

async function requestJson<T>(
  path: string,
  init: RequestInit,
  decoder: (raw: unknown) => T,
): Promise<T> {
  const response = await executeFetch(path, init);
  let parsed: unknown;
  try {
    parsed = (await response.json()) as unknown;
  } catch (error: unknown) {
    throw invalidResponseError(
      error instanceof Error ? error.message : "Failed to parse JSON body.",
    );
  }
  return decoder(parsed);
}

async function requestVoid(path: string, init: RequestInit): Promise<void> {
  await executeFetch(path, init);
}

function jsonRequestInit(
  method: "POST" | "PATCH",
  body?: unknown,
  signal?: AbortSignal,
): RequestInit {
  const headers: Record<string, string> = {
    Accept: "application/json",
  };
  const init: RequestInit = { method, headers };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  if (signal !== undefined) {
    init.signal = signal;
  }
  return init;
}

function getRequestInit(signal?: AbortSignal): RequestInit {
  const init: RequestInit = {
    method: "GET",
    headers: { Accept: "application/json" },
  };
  if (signal !== undefined) {
    init.signal = signal;
  }
  return init;
}

export async function getSystemStatus(signal?: AbortSignal): Promise<SystemStatus> {
  return requestJson("/system/status", getRequestInit(signal), decodeSystemStatus);
}

export async function updateSystemSettings(
  payload: SettingsUpdate,
): Promise<SystemStatus> {
  const body: SettingsUpdate = {};
  if (payload.projects_root !== undefined) {
    body.projects_root = payload.projects_root;
  }
  if (payload.models_dir !== undefined) {
    body.models_dir = payload.models_dir;
  }
  if (payload.engine_url !== undefined) {
    body.engine_url = payload.engine_url;
  }
  if (payload.hardware_tier_override !== undefined) {
    body.hardware_tier_override = payload.hardware_tier_override;
  }
  if (payload.clear_tier_override !== undefined) {
    body.clear_tier_override = payload.clear_tier_override;
  }
  if (payload.setup_completed !== undefined) {
    body.setup_completed = payload.setup_completed;
  }
  if (payload.allow_lan_engine !== undefined) {
    body.allow_lan_engine = payload.allow_lan_engine;
  }
  if (payload.managed_engine !== undefined) {
    body.managed_engine = payload.managed_engine;
  }
  return requestJson(
    "/system/settings",
    jsonRequestInit("PATCH", body),
    decodeSystemStatus,
  );
}

export async function testEngineConnection(
  payload: RemoteEngineTestRequest,
  signal?: AbortSignal,
): Promise<RemoteEngineTestResult> {
  const body: RemoteEngineTestRequest = {
    engine_url: payload.engine_url,
  };
  if (payload.allow_lan_engine !== undefined) {
    body.allow_lan_engine = payload.allow_lan_engine;
  }
  return requestJson(
    "/system/engine/test-connection",
    jsonRequestInit("POST", body, signal),
    decodeRemoteEngineTestResult,
  );
}

export async function restartEngine(): Promise<EngineStatus> {
  return requestJson("/system/engine/restart", jsonRequestInit("POST"), (raw) => {
    if (isRecord(raw) && isRecord(raw["engine"])) {
      return decodeEngineStatus(raw["engine"]);
    }
    return decodeEngineStatus(raw);
  });
}

export async function freeEngineMemory(): Promise<{ freed: boolean }> {
  const response = await executeFetch("/system/engine/free", jsonRequestInit("POST"));
  if (response.status === 204) {
    return { freed: true };
  }
  let parsed: unknown;
  try {
    parsed = (await response.json()) as unknown;
  } catch (error: unknown) {
    throw invalidResponseError(
      error instanceof Error ? error.message : "Failed to parse JSON body.",
    );
  }
  const obj = requireRecord(parsed, "FreeEngineMemory");
  return {
    freed: readBooleanWithDefault(obj, "freed", true, "FreeEngineMemory"),
  };
}

export async function listPresets(
  category?: PresetCategory,
  signal?: AbortSignal,
): Promise<CameraPreset[]> {
  const query = category
    ? `?${new URLSearchParams({ category }).toString()}`
    : "";
  return requestJson(`/presets${query}`, getRequestInit(signal), (raw) =>
    decodeArray(raw, decodeCameraPreset, "CameraPreset[]"),
  );
}

export async function listProjects(signal?: AbortSignal): Promise<Project[]> {
  return requestJson("/projects", getRequestInit(signal), (raw) =>
    decodeArray(raw, decodeProject, "Project[]"),
  );
}

export async function createProject(payload: ProjectCreate): Promise<Project> {
  return requestJson("/projects", jsonRequestInit("POST", payload), decodeProject);
}

export async function deleteProject(projectId: string): Promise<void> {
  await requestVoid(`/projects/${encodeURIComponent(projectId)}`, {
    method: "DELETE",
    headers: { Accept: "application/json" },
  });
}

export async function listAssets(
  projectId: string,
  kind?: AssetKind,
  signal?: AbortSignal,
): Promise<Asset[]> {
  const query = kind ? `?${new URLSearchParams({ kind }).toString()}` : "";
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/assets${query}`,
    getRequestInit(signal),
    (raw) => decodeArray(raw, decodeAsset, "Asset[]"),
  );
}

export async function uploadAsset(
  projectId: string,
  file: File,
  kind: AssetKind = "start_frame",
): Promise<Asset> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("kind", kind);

  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/assets`,
    {
      method: "POST",
      headers: { Accept: "application/json" },
      body: formData,
    },
    decodeAsset,
  );
}

export async function listShots(
  projectId: string,
  signal?: AbortSignal,
): Promise<Shot[]> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/shots`,
    getRequestInit(signal),
    (raw) => decodeArray(raw, decodeShot, "Shot[]"),
  );
}

export async function createShot(
  projectId: string,
  payload: ShotCreate,
): Promise<Shot> {
  const body: ShotCreate =
    payload.params !== undefined
      ? { ...payload, params: serializeShotParamsPatch(payload.params) }
      : payload;
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/shots`,
    jsonRequestInit("POST", body),
    decodeShot,
  );
}

export async function updateShot(shotId: string, payload: ShotUpdate): Promise<Shot> {
  const body: ShotUpdate =
    payload.params !== undefined && payload.params !== null
      ? { ...payload, params: serializeShotParamsPatch(payload.params) }
      : payload;
  return requestJson(
    `/shots/${encodeURIComponent(shotId)}`,
    jsonRequestInit("PATCH", body),
    decodeShot,
  );
}

export async function deleteShot(shotId: string): Promise<void> {
  await requestVoid(`/shots/${encodeURIComponent(shotId)}`, {
    method: "DELETE",
    headers: { Accept: "application/json" },
  });
}

export async function listTakes(
  shotId: string,
  signal?: AbortSignal,
): Promise<Take[]> {
  return requestJson(
    `/shots/${encodeURIComponent(shotId)}/takes`,
    getRequestInit(signal),
    (raw) => decodeArray(raw, decodeTake, "Take[]"),
  );
}

export async function renderShot(
  shotId: string,
  payload: RenderRequest = {},
): Promise<Take> {
  const body: RenderRequest =
    payload.params_override !== undefined && payload.params_override !== null
      ? {
          ...payload,
          params_override: serializeShotParamsPatch(payload.params_override),
        }
      : payload;
  return requestJson(
    `/shots/${encodeURIComponent(shotId)}/render`,
    jsonRequestInit("POST", body),
    decodeTake,
  );
}

export async function getQueue(signal?: AbortSignal): Promise<QueueState> {
  return requestJson("/queue", getRequestInit(signal), decodeQueueState);
}

export async function cancelTake(takeId: string): Promise<Take> {
  return requestJson(
    `/takes/${encodeURIComponent(takeId)}/cancel`,
    jsonRequestInit("POST"),
    decodeTake,
  );
}

export async function exportTake(
  takeId: string,
  format: TakeExportFormat,
): Promise<TakeExportResult> {
  return requestJson(
    `/takes/${encodeURIComponent(takeId)}/export`,
    jsonRequestInit("POST", { format }),
    decodeTakeExportResult,
  );
}

export async function getHardwareTiers(
  signal?: AbortSignal,
): Promise<HardwareTierProfile[]> {
  return requestJson("/system/tiers", getRequestInit(signal), (raw) =>
    decodeArray(raw, decodeHardwareTierProfile, "HardwareTierProfile[]"),
  );
}

export async function getEngineLogs(
  lines?: number,
  signal?: AbortSignal,
): Promise<EngineLogsResult> {
  let query = "";
  if (lines !== undefined && Number.isFinite(lines)) {
    const clampedLines = Math.min(500, Math.max(1, Math.trunc(lines)));
    query = `?${new URLSearchParams({ lines: String(clampedLines) }).toString()}`;
  }
  return requestJson(
    `/system/engine/logs${query}`,
    getRequestInit(signal),
    decodeEngineLogsResult,
  );
}
