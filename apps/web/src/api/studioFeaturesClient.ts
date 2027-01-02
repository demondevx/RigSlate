import { RigSlateApiError } from "./client";
import type {
  ApiErrorPayload,
  AspectRatio,
  Asset,
  AssetKind,
  AudioMode,
  BatchRenderRequest,
  BatchRenderResponse,
  BatchRenderSkippedShot,
  DeliveryAspect,
  DurationSec,
  EngineBackend,
  FramingMode,
  HardwareTierId,
  InterpolateFps,
  LensMm,
  LutPreset,
  LutPresetInfo,
  QualityMode,
  Shot,
  ShotParams,
  SpeedCurve,
  StartFrameGenerateRequest,
  StartFrameGenerateResponse,
  Take,
  TakeExtendRequest,
  TakeExtendResponse,
  TakeStatus,
  TimelineExportRequest,
  TimelineExportResponse,
  TimelineShotSummary,
  TimelineState,
  VideoTransitionType,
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
const AUDIO_MODES: readonly AudioMode[] = ["off", "mmaudio", "ltx_native"];
const VISUAL_STYLES: readonly VisualStyle[] = [
  "live_action_realism",
  "anime_2d",
  "cgi_3d",
  "cartoon_stylized",
  "custom_raw",
];
const LUT_PRESETS: readonly LutPreset[] = [
  "none",
  "kodak_2383",
  "teal_orange",
  "dark_fantasy_cold",
  "anime_vivid",
  "cinema_noir",
];
const VIDEO_TRANSITION_TYPES: readonly VideoTransitionType[] = [
  "cut",
  "dissolve",
  "dip_to_black",
  "whip",
];
const DELIVERY_ASPECTS: readonly DeliveryAspect[] = [
  "source",
  "16:9",
  "2.39:1",
  "9:16",
];
const FRAMING_MODES: readonly FramingMode[] = ["cover", "contain"];
const DEFAULT_AUDIO_NEGATIVE_PROMPT =
  "music, speech, static, buzzing, harsh noise, distortion, clipping, mismatched footsteps";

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

function decodeOptionalArray<T>(
  raw: unknown,
  itemDecoder: (entry: unknown) => T,
  context: string,
): T[] {
  if (raw === undefined) {
    return [];
  }
  return decodeArray(raw, itemDecoder, context);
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
  if (status === 507) {
    return "Open Storage Settings";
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
    error_code:
      status === 502 || status === 503 ? "ENGINE_DISCONNECTED" : `HTTP_${status}`,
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

function deleteRequestInit(signal?: AbortSignal): RequestInit {
  const init: RequestInit = {
    method: "DELETE",
    headers: { Accept: "application/json" },
  };
  if (signal !== undefined) {
    init.signal = signal;
  }
  return init;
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
  if (obj["visual_style"] !== undefined) {
    params.visual_style = readEnumWithDefault(
      obj,
      "visual_style",
      VISUAL_STYLES,
      "custom_raw",
      "ShotParams",
    );
  }
  if (obj["subtle_film_grain"] !== undefined) {
    params.subtle_film_grain = readBooleanWithDefault(
      obj,
      "subtle_film_grain",
      false,
      "ShotParams",
    );
  }
  if (obj["audio_mode"] !== undefined) {
    params.audio_mode = readEnumWithDefault(
      obj,
      "audio_mode",
      AUDIO_MODES,
      "off",
      "ShotParams",
    );
  }
  if (obj["audio_prompt"] !== undefined) {
    params.audio_prompt = readStringWithDefault(obj, "audio_prompt", "", "ShotParams");
  }
  if (obj["audio_negative_prompt"] !== undefined) {
    params.audio_negative_prompt = readStringWithDefault(
      obj,
      "audio_negative_prompt",
      DEFAULT_AUDIO_NEGATIVE_PROMPT,
      "ShotParams",
    );
  }
  if (obj["audio_steps"] !== undefined) {
    params.audio_steps = readNumberWithDefault(obj, "audio_steps", 25, "ShotParams");
  }
  if (obj["audio_cfg"] !== undefined) {
    params.audio_cfg = readNumberWithDefault(obj, "audio_cfg", 4.0, "ShotParams");
  }
  if (obj["auto_extend_count"] !== undefined) {
    params.auto_extend_count = readNumberWithDefault(
      obj,
      "auto_extend_count",
      0,
      "ShotParams",
    );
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
    prompt: readString(obj, "prompt", "Shot"),
    negative_prompt: readString(obj, "negative_prompt", "Shot"),
    preset_id: readString(obj, "preset_id", "Shot"),
    params: decodeShotParams(obj["params"]),
    created_at: readString(obj, "created_at", "Shot"),
    updated_at: readString(obj, "updated_at", "Shot"),
  };
  if (obj["parent_shot_id"] !== undefined) {
    shot.parent_shot_id = readNullableString(obj, "parent_shot_id", "Shot");
  }
  if (obj["parent_take_id"] !== undefined) {
    shot.parent_take_id = readNullableString(obj, "parent_take_id", "Shot");
  }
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
  const take: Take = {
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
    created_at: readString(obj, "created_at", "Take"),
    started_at: readNullableString(obj, "started_at", "Take"),
    completed_at: readNullableString(obj, "completed_at", "Take"),
  };
  if (obj["has_audio"] !== undefined) {
    take.has_audio = readBooleanWithDefault(obj, "has_audio", false, "Take");
  }
  if (obj["audio_mean_volume_db"] !== undefined) {
    take.audio_mean_volume_db = readNullableNumber(obj, "audio_mean_volume_db", "Take");
  }
  if (obj["chain_group_id"] !== undefined) {
    take.chain_group_id = readNullableString(obj, "chain_group_id", "Take");
  }
  if (obj["chain_index"] !== undefined) {
    take.chain_index = readNumberWithDefault(obj, "chain_index", 0, "Take");
  }
  return take;
}

function decodeStartFrameGenerateResponse(raw: unknown): StartFrameGenerateResponse {
  const obj = requireRecord(raw, "StartFrameGenerateResponse");
  const result: StartFrameGenerateResponse = {
    asset: decodeAsset(obj["asset"]),
    shot_id: readNullableString(obj, "shot_id", "StartFrameGenerateResponse"),
    model_used: readString(obj, "model_used", "StartFrameGenerateResponse"),
    tier_profile: readEnum(
      obj,
      "tier_profile",
      HARDWARE_TIER_IDS,
      "StartFrameGenerateResponse",
    ),
    seed: readNumber(obj, "seed", "StartFrameGenerateResponse"),
    workflow_hash: readString(obj, "workflow_hash", "StartFrameGenerateResponse"),
    character_ref_count: readNumber(
      obj,
      "character_ref_count",
      "StartFrameGenerateResponse",
    ),
    evicted_previous_models: readBoolean(
      obj,
      "evicted_previous_models",
      "StartFrameGenerateResponse",
    ),
  };
  if (obj["visual_style"] !== undefined) {
    result.visual_style = readEnumWithDefault(
      obj,
      "visual_style",
      VISUAL_STYLES,
      "custom_raw",
      "StartFrameGenerateResponse",
    );
  }
  if (obj["subtle_film_grain"] !== undefined) {
    result.subtle_film_grain = readBooleanWithDefault(
      obj,
      "subtle_film_grain",
      false,
      "StartFrameGenerateResponse",
    );
  }
  return result;
}

function decodeTimelineShotSummary(raw: unknown): TimelineShotSummary {
  const obj = requireRecord(raw, "TimelineShotSummary");
  const heroTakeRaw = obj["hero_take"];
  const heroTake =
    heroTakeRaw === undefined || heroTakeRaw === null ? null : decodeTake(heroTakeRaw);
  return {
    shot: decodeShot(obj["shot"]),
    hero_take: heroTake,
    completed_takes: decodeOptionalArray(
      obj["completed_takes"],
      decodeTake,
      "TimelineShotSummary.completed_takes",
    ),
    start_frame_url: readNullableString(obj, "start_frame_url", "TimelineShotSummary"),
  };
}

function decodeTimelineState(raw: unknown): TimelineState {
  const obj = requireRecord(raw, "TimelineState");
  const result: TimelineState = {
    project_id: readString(obj, "project_id", "TimelineState"),
    default_aspect_ratio: readEnum(
      obj,
      "default_aspect_ratio",
      ASPECT_RATIOS,
      "TimelineState",
    ),
    default_fps: readNumber(obj, "default_fps", "TimelineState"),
    shots: decodeOptionalArray(
      obj["shots"],
      decodeTimelineShotSummary,
      "TimelineState.shots",
    ),
    exports: decodeOptionalArray(obj["exports"], decodeAsset, "TimelineState.exports"),
  };
  if (obj["audio_assets"] !== undefined) {
    result.audio_assets = decodeOptionalArray(
      obj["audio_assets"],
      decodeAsset,
      "TimelineState.audio_assets",
    );
  }
  return result;
}

function decodeTimelineExportResponse(raw: unknown): TimelineExportResponse {
  const obj = requireRecord(raw, "TimelineExportResponse");
  const result: TimelineExportResponse = {
    asset: decodeAsset(obj["asset"]),
    clip_count: readNumber(obj, "clip_count", "TimelineExportResponse"),
    total_duration_ms: readNumber(obj, "total_duration_ms", "TimelineExportResponse"),
    width: readNumber(obj, "width", "TimelineExportResponse"),
    height: readNumber(obj, "height", "TimelineExportResponse"),
    fps: readNumber(obj, "fps", "TimelineExportResponse"),
    has_audio: readBoolean(obj, "has_audio", "TimelineExportResponse"),
    download_url: readString(obj, "download_url", "TimelineExportResponse"),
  };
  if (obj["audio_crossfade_ms"] !== undefined) {
    result.audio_crossfade_ms = readNumberWithDefault(
      obj,
      "audio_crossfade_ms",
      0,
      "TimelineExportResponse",
    );
  }
  if (obj["audio_mean_volume_db"] !== undefined) {
    result.audio_mean_volume_db = readNullableNumber(
      obj,
      "audio_mean_volume_db",
      "TimelineExportResponse",
    );
  }
  if (obj["audible_clip_count"] !== undefined) {
    result.audible_clip_count = readNumberWithDefault(
      obj,
      "audible_clip_count",
      0,
      "TimelineExportResponse",
    );
  }
  if (obj["av_sync_delta_ms"] !== undefined) {
    result.av_sync_delta_ms = readNullableNumber(
      obj,
      "av_sync_delta_ms",
      "TimelineExportResponse",
    );
  }
  if (obj["loudness_normalized"] !== undefined) {
    result.loudness_normalized = readBooleanWithDefault(
      obj,
      "loudness_normalized",
      false,
      "TimelineExportResponse",
    );
  }
  if (obj["srt_url"] !== undefined) {
    result.srt_url = readNullableString(obj, "srt_url", "TimelineExportResponse");
  }
  if (obj["has_voiceover"] !== undefined) {
    result.has_voiceover = readBooleanWithDefault(
      obj,
      "has_voiceover",
      false,
      "TimelineExportResponse",
    );
  }
  if (obj["has_music"] !== undefined) {
    result.has_music = readBooleanWithDefault(
      obj,
      "has_music",
      false,
      "TimelineExportResponse",
    );
  }
  if (obj["ducking_applied"] !== undefined) {
    result.ducking_applied = readBooleanWithDefault(
      obj,
      "ducking_applied",
      false,
      "TimelineExportResponse",
    );
  }
  if (obj["subtitles_burned"] !== undefined) {
    result.subtitles_burned = readBooleanWithDefault(
      obj,
      "subtitles_burned",
      false,
      "TimelineExportResponse",
    );
  }
  if (obj["lut_preset"] !== undefined) {
    result.lut_preset = readEnumWithDefault(
      obj,
      "lut_preset",
      LUT_PRESETS,
      "none",
      "TimelineExportResponse",
    );
  }
  if (obj["transition_type"] !== undefined) {
    result.transition_type = readEnumWithDefault(
      obj,
      "transition_type",
      VIDEO_TRANSITION_TYPES,
      "cut",
      "TimelineExportResponse",
    );
  }
  if (obj["transition_ms"] !== undefined) {
    result.transition_ms = readNumberWithDefault(
      obj,
      "transition_ms",
      400,
      "TimelineExportResponse",
    );
  }
  if (obj["has_opening_title"] !== undefined) {
    result.has_opening_title = readBooleanWithDefault(
      obj,
      "has_opening_title",
      false,
      "TimelineExportResponse",
    );
  }
  if (obj["has_end_credits"] !== undefined) {
    result.has_end_credits = readBooleanWithDefault(
      obj,
      "has_end_credits",
      false,
      "TimelineExportResponse",
    );
  }
  if (obj["delivery_aspect"] !== undefined) {
    result.delivery_aspect = readEnumWithDefault(
      obj,
      "delivery_aspect",
      DELIVERY_ASPECTS,
      "source",
      "TimelineExportResponse",
    );
  }
  if (obj["framing_mode"] !== undefined) {
    result.framing_mode = readEnumWithDefault(
      obj,
      "framing_mode",
      FRAMING_MODES,
      "cover",
      "TimelineExportResponse",
    );
  }
  return result;
}

function decodeLutPresetInfo(raw: unknown): LutPresetInfo {
  const obj = requireRecord(raw, "LutPresetInfo");
  return {
    id: readEnum(obj, "id", LUT_PRESETS, "LutPresetInfo"),
    name: readString(obj, "name", "LutPresetInfo"),
    description: readStringWithDefault(obj, "description", "", "LutPresetInfo"),
    available: readBooleanWithDefault(obj, "available", true, "LutPresetInfo"),
  };
}

function decodeLutPresets(raw: unknown): LutPresetInfo[] {
  if (isRecord(raw)) {
    if (Array.isArray(raw["luts"])) {
      return decodeArray(raw["luts"], decodeLutPresetInfo, "LutPresetInfo[]");
    }
    if (Array.isArray(raw["presets"])) {
      return decodeArray(raw["presets"], decodeLutPresetInfo, "LutPresetInfo[]");
    }
  }
  return decodeArray(raw, decodeLutPresetInfo, "LutPresetInfo[]");
}

function decodeTakeExtendResponse(raw: unknown): TakeExtendResponse {
  const obj = requireRecord(raw, "TakeExtendResponse");
  const queuedTakeRaw = obj["queued_take"];
  const queuedTake =
    queuedTakeRaw === undefined || queuedTakeRaw === null
      ? null
      : decodeTake(queuedTakeRaw);
  return {
    source_take_id: readString(obj, "source_take_id", "TakeExtendResponse"),
    extracted_frame_asset: decodeAsset(obj["extracted_frame_asset"]),
    shot: decodeShot(obj["shot"]),
    queued_take: queuedTake,
  };
}

function decodeBatchRenderSkippedShot(raw: unknown): BatchRenderSkippedShot {
  const obj = requireRecord(raw, "BatchRenderSkippedShot");
  return {
    shot_id: readString(obj, "shot_id", "BatchRenderSkippedShot"),
    title: readString(obj, "title", "BatchRenderSkippedShot"),
    reason: readString(obj, "reason", "BatchRenderSkippedShot"),
  };
}

function decodeBatchRenderResponse(raw: unknown): BatchRenderResponse {
  const obj = requireRecord(raw, "BatchRenderResponse");
  return {
    project_id: readString(obj, "project_id", "BatchRenderResponse"),
    queued_count: readNumber(obj, "queued_count", "BatchRenderResponse"),
    skipped_count: readNumber(obj, "skipped_count", "BatchRenderResponse"),
    queued_takes: decodeOptionalArray(
      obj["queued_takes"],
      decodeTake,
      "BatchRenderResponse.queued_takes",
    ),
    skipped_shots: decodeOptionalArray(
      obj["skipped_shots"],
      decodeBatchRenderSkippedShot,
      "BatchRenderResponse.skipped_shots",
    ),
  };
}

function decodeReorderedShots(raw: unknown): Shot[] {
  if (isRecord(raw) && Array.isArray(raw["shots"])) {
    return decodeArray(raw["shots"], decodeShot, "Shot[]");
  }
  return decodeArray(raw, decodeShot, "Shot[]");
}

export async function generateStartFrame(
  projectId: string,
  payload: StartFrameGenerateRequest,
  signal?: AbortSignal,
): Promise<StartFrameGenerateResponse> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/start-frame/generate`,
    jsonRequestInit("POST", payload, signal),
    decodeStartFrameGenerateResponse,
  );
}

export async function deleteProjectAsset(
  projectId: string,
  assetId: string,
  signal?: AbortSignal,
): Promise<void> {
  await requestVoid(
    `/projects/${encodeURIComponent(projectId)}/assets/${encodeURIComponent(assetId)}`,
    deleteRequestInit(signal),
  );
}

export async function getProjectTimeline(
  projectId: string,
  signal?: AbortSignal,
): Promise<TimelineState> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/timeline`,
    getRequestInit(signal),
    decodeTimelineState,
  );
}

export async function reorderProjectShots(
  projectId: string,
  shotIds: string[],
  signal?: AbortSignal,
): Promise<Shot[]> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/shots/reorder`,
    jsonRequestInit("PATCH", { shot_ids: shotIds }, signal),
    decodeReorderedShots,
  );
}

export async function exportTimelineReel(
  projectId: string,
  payload: TimelineExportRequest,
  signal?: AbortSignal,
): Promise<TimelineExportResponse> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/timeline/export`,
    jsonRequestInit("POST", payload, signal),
    decodeTimelineExportResponse,
  );
}

export async function listLutPresets(
  signal?: AbortSignal,
): Promise<LutPresetInfo[]> {
  return requestJson(
    "/timeline/luts",
    getRequestInit(signal),
    decodeLutPresets,
  );
}

export async function extendTake(
  takeId: string,
  payload: TakeExtendRequest = {},
  signal?: AbortSignal,
): Promise<TakeExtendResponse> {
  return requestJson(
    `/takes/${encodeURIComponent(takeId)}/extend`,
    jsonRequestInit("POST", payload, signal),
    decodeTakeExtendResponse,
  );
}

export async function batchRenderProject(
  projectId: string,
  payload: BatchRenderRequest = {},
  signal?: AbortSignal,
): Promise<BatchRenderResponse> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/render-all`,
    jsonRequestInit("POST", payload, signal),
    decodeBatchRenderResponse,
  );
}

export const studioFeaturesClient = {
  generateStartFrame,
  deleteProjectAsset,
  getProjectTimeline,
  reorderProjectShots,
  exportTimelineReel,
  listLutPresets,
  extendTake,
  batchRenderProject,
} as const;
