import { RigSlateApiError } from "./client";
import type {
  ApiErrorPayload,
  AspectRatio,
  AudioCrossfadeMs,
  AudioMode,
  DeliveryAspect,
  DurationSec,
  EngineBackend,
  FilmGenerateRequest,
  FilmJobOut,
  FilmJobStatus,
  FilmPlanOut,
  FilmPlanRequest,
  HardwareTierId,
  LutPreset,
  OutputResolution,
  PlannedShotBeat,
  PromptPolishRequest,
  PromptPolishResponse,
  StarterTemplateItem,
  StarterTemplatesResponse,
  SubtitleMode,
  UpscaleEngine,
  VisualStyle,
} from "../types/api";

export type {
  PromptPolishRequest,
  PromptPolishResponse,
  StarterTemplateItem,
  StarterTemplatesResponse,
};

const API_V1_PREFIX = "/api/v1";

const ASPECT_RATIOS: readonly AspectRatio[] = ["16:9", "9:16", "1:1", "2.39:1"];
const AUDIO_MODES: readonly AudioMode[] = ["off", "mmaudio", "ltx_native"];
const AUDIO_CROSSFADE_VALUES: readonly AudioCrossfadeMs[] = [0, 150, 300];
const DURATION_SEC_VALUES: readonly DurationSec[] = [3, 5];
const ENGINE_BACKENDS: readonly EngineBackend[] = [
  "wan22_i2v",
  "wan21_i2v",
  "ltx_i2v",
  "uni3c_3dcam",
  "recammaster_v2v",
  "wan22_s2v",
];
const LUT_PRESETS: readonly LutPreset[] = [
  "none",
  "kodak_2383",
  "teal_orange",
  "dark_fantasy_cold",
  "anime_vivid",
  "cinema_noir",
];
const SUBTITLE_MODES: readonly SubtitleMode[] = ["off", "srt", "burn"];
const DELIVERY_ASPECTS: readonly DeliveryAspect[] = [
  "source",
  "16:9",
  "2.39:1",
  "9:16",
];
const HARDWARE_TIER_IDS: readonly HardwareTierId[] = [
  "tier_low_8g",
  "tier_mid_12g",
  "tier_std_16g",
  "tier_pro_24g",
];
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
const VISUAL_STYLES: readonly VisualStyle[] = [
  "live_action_realism",
  "anime_2d",
  "cgi_3d",
  "cartoon_stylized",
  "custom_raw",
];
const FILM_JOB_STATUSES: readonly FilmJobStatus[] = [
  "planned",
  "queued",
  "running",
  "exporting",
  "completed",
  "paused",
  "failed",
  "cancelled",
];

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

function readNullableEnum<T extends string | number>(
  obj: Record<string, unknown>,
  key: string,
  allowed: readonly T[],
  context: string,
): T | null {
  const value = obj[key];
  if (value === undefined || value === null) {
    return null;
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
  if (raw === undefined || raw === null) {
    return [];
  }
  return decodeArray(raw, itemDecoder, context);
}

function decodePlannedShotBeat(raw: unknown): PlannedShotBeat {
  const obj = requireRecord(raw, "PlannedShotBeat");
  return {
    index: readNumber(obj, "index", "PlannedShotBeat"),
    title: readString(obj, "title", "PlannedShotBeat"),
    beat_role: readString(obj, "beat_role", "PlannedShotBeat"),
    prompt: readString(obj, "prompt", "PlannedShotBeat"),
    negative_prompt: readStringWithDefault(
      obj,
      "negative_prompt",
      "",
      "PlannedShotBeat",
    ),
    preset_id: readString(obj, "preset_id", "PlannedShotBeat"),
    duration_sec: readEnumWithDefault(
      obj,
      "duration_sec",
      DURATION_SEC_VALUES,
      5,
      "PlannedShotBeat",
    ),
    chain_from_previous: readBooleanWithDefault(
      obj,
      "chain_from_previous",
      false,
      "PlannedShotBeat",
    ),
    audio_prompt: readStringWithDefault(obj, "audio_prompt", "", "PlannedShotBeat"),
    estimated_seconds: readNumberWithDefault(
      obj,
      "estimated_seconds",
      0,
      "PlannedShotBeat",
    ),
  };
}

function decodeFilmPlanOut(raw: unknown): FilmPlanOut {
  const obj = requireRecord(raw, "FilmPlanOut");
  const result: FilmPlanOut = {
    title: readString(obj, "title", "FilmPlanOut"),
    prompt: readString(obj, "prompt", "FilmPlanOut"),
    visual_style: readEnum(obj, "visual_style", VISUAL_STYLES, "FilmPlanOut"),
    target_duration_sec: readNumber(obj, "target_duration_sec", "FilmPlanOut"),
    actual_duration_sec: readNumber(obj, "actual_duration_sec", "FilmPlanOut"),
    aspect_ratio: readEnum(obj, "aspect_ratio", ASPECT_RATIOS, "FilmPlanOut"),
    output_resolution: readNullableEnum(
      obj,
      "output_resolution",
      OUTPUT_RESOLUTIONS,
      "FilmPlanOut",
    ),
    upscale_engine: readEnumWithDefault(
      obj,
      "upscale_engine",
      UPSCALE_ENGINES,
      "seedvr2_3b",
      "FilmPlanOut",
    ),
    audio_mode: readEnumWithDefault(
      obj,
      "audio_mode",
      AUDIO_MODES,
      "mmaudio",
      "FilmPlanOut",
    ),
    audio_crossfade_ms: readEnumWithDefault(
      obj,
      "audio_crossfade_ms",
      AUDIO_CROSSFADE_VALUES,
      150,
      "FilmPlanOut",
    ),
    engine_backend: readEnumWithDefault(
      obj,
      "engine_backend",
      ENGINE_BACKENDS,
      "wan22_i2v",
      "FilmPlanOut",
    ),
    tier_profile: readEnum(obj, "tier_profile", HARDWARE_TIER_IDS, "FilmPlanOut"),
    estimated_total_seconds: readNumber(
      obj,
      "estimated_total_seconds",
      "FilmPlanOut",
    ),
    estimated_minutes_label: readString(
      obj,
      "estimated_minutes_label",
      "FilmPlanOut",
    ),
    character_ref_asset_ids: readStringArray(
      obj,
      "character_ref_asset_ids",
      "FilmPlanOut",
      true,
    ),
    shots: decodeOptionalArray(
      obj["shots"],
      decodePlannedShotBeat,
      "FilmPlanOut.shots",
    ),
  };
  if (obj["voiceover_script"] !== undefined) {
    result.voiceover_script = readNullableString(
      obj,
      "voiceover_script",
      "FilmPlanOut",
    );
  }
  if (obj["voice_id"] !== undefined) {
    result.voice_id = readStringWithDefault(
      obj,
      "voice_id",
      "bm_george",
      "FilmPlanOut",
    );
  }
  if (obj["music_prompt"] !== undefined) {
    result.music_prompt = readNullableString(
      obj,
      "music_prompt",
      "FilmPlanOut",
    );
  }
  if (obj["lut_preset"] !== undefined) {
    result.lut_preset = readEnumWithDefault(
      obj,
      "lut_preset",
      LUT_PRESETS,
      "none",
      "FilmPlanOut",
    );
  }
  if (obj["subtitle_mode"] !== undefined) {
    result.subtitle_mode = readEnumWithDefault(
      obj,
      "subtitle_mode",
      SUBTITLE_MODES,
      "off",
      "FilmPlanOut",
    );
  }
  if (obj["delivery_aspect"] !== undefined) {
    result.delivery_aspect = readEnumWithDefault(
      obj,
      "delivery_aspect",
      DELIVERY_ASPECTS,
      "source",
      "FilmPlanOut",
    );
  }
  return result;
}

function decodeFilmJobOut(raw: unknown): FilmJobOut {
  const obj = requireRecord(raw, "FilmJobOut");
  const result: FilmJobOut = {
    id: readString(obj, "id", "FilmJobOut"),
    project_id: readString(obj, "project_id", "FilmJobOut"),
    title: readString(obj, "title", "FilmJobOut"),
    prompt: readString(obj, "prompt", "FilmJobOut"),
    visual_style: readEnum(obj, "visual_style", VISUAL_STYLES, "FilmJobOut"),
    target_duration_sec: readNumber(obj, "target_duration_sec", "FilmJobOut"),
    aspect_ratio: readEnum(obj, "aspect_ratio", ASPECT_RATIOS, "FilmJobOut"),
    output_resolution: readNullableEnum(
      obj,
      "output_resolution",
      OUTPUT_RESOLUTIONS,
      "FilmJobOut",
    ),
    upscale_engine: readEnumWithDefault(
      obj,
      "upscale_engine",
      UPSCALE_ENGINES,
      "seedvr2_3b",
      "FilmJobOut",
    ),
    audio_mode: readEnumWithDefault(
      obj,
      "audio_mode",
      AUDIO_MODES,
      "mmaudio",
      "FilmJobOut",
    ),
    audio_crossfade_ms: readEnumWithDefault(
      obj,
      "audio_crossfade_ms",
      AUDIO_CROSSFADE_VALUES,
      150,
      "FilmJobOut",
    ),
    engine_backend: readEnumWithDefault(
      obj,
      "engine_backend",
      ENGINE_BACKENDS,
      "wan22_i2v",
      "FilmJobOut",
    ),
    character_ref_asset_ids: readStringArray(
      obj,
      "character_ref_asset_ids",
      "FilmJobOut",
      true,
    ),
    plan: decodeOptionalArray(
      obj["plan"],
      decodePlannedShotBeat,
      "FilmJobOut.plan",
    ),
    shot_ids: readStringArray(obj, "shot_ids", "FilmJobOut", true),
    status: readEnum(obj, "status", FILM_JOB_STATUSES, "FilmJobOut"),
    current_shot_index: readNumberWithDefault(
      obj,
      "current_shot_index",
      0,
      "FilmJobOut",
    ),
    completed_shots_count: readNumberWithDefault(
      obj,
      "completed_shots_count",
      0,
      "FilmJobOut",
    ),
    total_shots_count: readNumberWithDefault(
      obj,
      "total_shots_count",
      0,
      "FilmJobOut",
    ),
    estimated_total_seconds: readNumberWithDefault(
      obj,
      "estimated_total_seconds",
      0,
      "FilmJobOut",
    ),
    final_export_asset_id: readNullableString(
      obj,
      "final_export_asset_id",
      "FilmJobOut",
    ),
    final_export_url: readNullableString(obj, "final_export_url", "FilmJobOut"),
    error_message: readNullableString(obj, "error_message", "FilmJobOut"),
    created_at: readString(obj, "created_at", "FilmJobOut"),
    updated_at: readString(obj, "updated_at", "FilmJobOut"),
    completed_at: readNullableString(obj, "completed_at", "FilmJobOut"),
  };
  if (obj["voiceover_script"] !== undefined) {
    result.voiceover_script = readNullableString(
      obj,
      "voiceover_script",
      "FilmJobOut",
    );
  }
  if (obj["voice_id"] !== undefined) {
    result.voice_id = readStringWithDefault(
      obj,
      "voice_id",
      "bm_george",
      "FilmJobOut",
    );
  }
  if (obj["music_prompt"] !== undefined) {
    result.music_prompt = readNullableString(
      obj,
      "music_prompt",
      "FilmJobOut",
    );
  }
  if (obj["lut_preset"] !== undefined) {
    result.lut_preset = readEnumWithDefault(
      obj,
      "lut_preset",
      LUT_PRESETS,
      "none",
      "FilmJobOut",
    );
  }
  if (obj["subtitle_mode"] !== undefined) {
    result.subtitle_mode = readEnumWithDefault(
      obj,
      "subtitle_mode",
      SUBTITLE_MODES,
      "off",
      "FilmJobOut",
    );
  }
  if (obj["delivery_aspect"] !== undefined) {
    result.delivery_aspect = readEnumWithDefault(
      obj,
      "delivery_aspect",
      DELIVERY_ASPECTS,
      "source",
      "FilmJobOut",
    );
  }
  return result;
}

function decodePromptPolishResponse(raw: unknown): PromptPolishResponse {
  const obj = requireRecord(raw, "PromptPolishResponse");
  return {
    original_prompt: readString(obj, "original_prompt", "PromptPolishResponse"),
    polished_prompt: readString(obj, "polished_prompt", "PromptPolishResponse"),
    suggested_negative_prompt: readStringWithDefault(
      obj,
      "suggested_negative_prompt",
      "",
      "PromptPolishResponse",
    ),
    visual_style: readEnum(
      obj,
      "visual_style",
      VISUAL_STYLES,
      "PromptPolishResponse",
    ),
    added_cues: readStringArray(
      obj,
      "added_cues",
      "PromptPolishResponse",
      true,
    ),
  };
}

function decodeStarterTemplateItem(raw: unknown): StarterTemplateItem {
  const obj = requireRecord(raw, "StarterTemplateItem");
  return {
    template_id: readString(obj, "template_id", "StarterTemplateItem"),
    title: readString(obj, "title", "StarterTemplateItem"),
    subtitle: readStringWithDefault(obj, "subtitle", "", "StarterTemplateItem"),
    prompt: readString(obj, "prompt", "StarterTemplateItem"),
    visual_style: readEnum(
      obj,
      "visual_style",
      VISUAL_STYLES,
      "StarterTemplateItem",
    ),
    target_duration_sec: readNumber(
      obj,
      "target_duration_sec",
      "StarterTemplateItem",
    ),
    aspect_ratio: readEnum(
      obj,
      "aspect_ratio",
      ASPECT_RATIOS,
      "StarterTemplateItem",
    ),
    audio_mode: readEnumWithDefault(
      obj,
      "audio_mode",
      AUDIO_MODES,
      "mmaudio",
      "StarterTemplateItem",
    ),
    preset_id: readString(obj, "preset_id", "StarterTemplateItem"),
  };
}

function decodeStarterTemplatesResponse(raw: unknown): StarterTemplatesResponse {
  const obj = requireRecord(raw, "StarterTemplatesResponse");
  return {
    templates: decodeArray(
      obj["templates"],
      decodeStarterTemplateItem,
      "StarterTemplatesResponse.templates",
    ),
  };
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

function postJsonRequestInit(body?: unknown, signal?: AbortSignal): RequestInit {
  const headers: Record<string, string> = {
    Accept: "application/json",
  };
  const init: RequestInit = { method: "POST", headers };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  if (signal !== undefined) {
    init.signal = signal;
  }
  return init;
}

export async function planFilm(
  projectId: string,
  payload: FilmPlanRequest,
  signal?: AbortSignal,
): Promise<FilmPlanOut> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/films/plan`,
    postJsonRequestInit(payload, signal),
    decodeFilmPlanOut,
  );
}

export async function generateFilm(
  projectId: string,
  payload: FilmGenerateRequest,
  signal?: AbortSignal,
): Promise<FilmJobOut> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/films/generate`,
    postJsonRequestInit(payload, signal),
    decodeFilmJobOut,
  );
}

export async function listProjectFilms(
  projectId: string,
  signal?: AbortSignal,
): Promise<FilmJobOut[]> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/films`,
    getRequestInit(signal),
    (raw) => decodeArray(raw, decodeFilmJobOut, "FilmJobOut[]"),
  );
}

export async function getFilmJob(
  filmId: string,
  signal?: AbortSignal,
): Promise<FilmJobOut> {
  return requestJson(
    `/films/${encodeURIComponent(filmId)}`,
    getRequestInit(signal),
    decodeFilmJobOut,
  );
}

export async function resumeFilmJob(
  filmId: string,
  signal?: AbortSignal,
): Promise<FilmJobOut> {
  return requestJson(
    `/films/${encodeURIComponent(filmId)}/resume`,
    postJsonRequestInit(undefined, signal),
    decodeFilmJobOut,
  );
}

export async function cancelFilmJob(
  filmId: string,
  signal?: AbortSignal,
): Promise<FilmJobOut> {
  return requestJson(
    `/films/${encodeURIComponent(filmId)}/cancel`,
    postJsonRequestInit(undefined, signal),
    decodeFilmJobOut,
  );
}

export async function polishPrompt(
  payload: PromptPolishRequest,
  signal?: AbortSignal,
): Promise<PromptPolishResponse> {
  return requestJson(
    "/director/polish-prompt",
    postJsonRequestInit(payload, signal),
    decodePromptPolishResponse,
  );
}

export async function listStarterTemplates(
  signal?: AbortSignal,
): Promise<StarterTemplatesResponse> {
  return requestJson(
    "/director/templates",
    getRequestInit(signal),
    decodeStarterTemplatesResponse,
  );
}
