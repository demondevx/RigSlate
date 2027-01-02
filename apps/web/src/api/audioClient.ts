import { RigSlateApiError } from "./client";
import type {
  ApiErrorPayload,
  Asset,
  AssetKind,
  MusicGenerateRequest,
  MusicGenerateResponse,
  SubtitleSegment,
  VoiceListResponse,
  VoiceProfile,
  VoiceoverSynthesizeRequest,
  VoiceoverSynthesizeResponse,
} from "../types/api";

const API_V1_PREFIX = "/api/v1";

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

export const DEFAULT_KOKORO_VOICE_ID = "bm_george";

export const DEFAULT_KOKORO_VOICES: readonly VoiceProfile[] = [
  {
    voice_id: "af_heart",
    name: "Heart",
    accent: "American English",
    gender: "Female",
    style: "Warm cinematic",
    model_id: "kokoro_voice_af_heart",
    installed: false,
    engine_installed: false,
  },
  {
    voice_id: "af_bella",
    name: "Bella",
    accent: "American English",
    gender: "Female",
    style: "Expressive storytelling",
    model_id: "kokoro_voice_af_bella",
    installed: false,
    engine_installed: false,
  },
  {
    voice_id: "am_adam",
    name: "Adam",
    accent: "American English",
    gender: "Male",
    style: "Deep trailer narrator",
    model_id: "kokoro_voice_am_adam",
    installed: false,
    engine_installed: false,
  },
  {
    voice_id: "am_michael",
    name: "Michael",
    accent: "American English",
    gender: "Male",
    style: "Crisp documentary",
    model_id: "kokoro_voice_am_michael",
    installed: false,
    engine_installed: false,
  },
  {
    voice_id: "bf_emma",
    name: "Emma",
    accent: "British English",
    gender: "Female",
    style: "Classic refined",
    model_id: "kokoro_voice_bf_emma",
    installed: false,
    engine_installed: false,
  },
  {
    voice_id: "bm_george",
    name: "George",
    accent: "British English",
    gender: "Male",
    style: "Authoritative cinema narrator",
    model_id: "kokoro_voice_bm_george",
    installed: false,
    engine_installed: false,
  },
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

function readStringArrayWithDefault(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): string[] {
  const value = obj[key];
  if (value === undefined || value === null) {
    return [];
  }
  if (!Array.isArray(value)) {
    throw invalidResponseError(`Expected string array at ${context}.${key}.`);
  }
  const items: string[] = [];
  for (const entry of value) {
    if (typeof entry !== "string") {
      throw invalidResponseError(`Expected string element in ${context}.${key}.`);
    }
    items.push(entry);
  }
  return items;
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

function decodeVoiceProfile(raw: unknown): VoiceProfile {
  const obj = requireRecord(raw, "VoiceProfile");
  const rawVoiceId = obj["voice_id"] ?? obj["id"];
  if (typeof rawVoiceId !== "string" || rawVoiceId.length === 0) {
    throw invalidResponseError("Expected non-empty string at VoiceProfile.voice_id.");
  }
  return {
    voice_id: rawVoiceId,
    name: readStringWithDefault(obj, "name", rawVoiceId, "VoiceProfile"),
    accent: readStringWithDefault(obj, "accent", "English", "VoiceProfile"),
    gender: readStringWithDefault(obj, "gender", "Neutral", "VoiceProfile"),
    style: readStringWithDefault(obj, "style", "Narration", "VoiceProfile"),
    model_id: readStringWithDefault(
      obj,
      "model_id",
      `kokoro_voice_${rawVoiceId}`,
      "VoiceProfile",
    ),
    installed: readBooleanWithDefault(obj, "installed", false, "VoiceProfile"),
    engine_installed: readBooleanWithDefault(
      obj,
      "engine_installed",
      false,
      "VoiceProfile",
    ),
  };
}

function decodeVoiceListResponse(raw: unknown): VoiceListResponse {
  if (Array.isArray(raw)) {
    const voices = raw.map((item) => decodeVoiceProfile(item));
    return {
      voices,
      engine_installed: voices.some((voice) => voice.engine_installed),
      default_voice_id: voices[0]?.voice_id ?? DEFAULT_KOKORO_VOICE_ID,
    };
  }
  const obj = requireRecord(raw, "VoiceListResponse");
  const rawVoices = obj["voices"];
  if (!Array.isArray(rawVoices)) {
    throw invalidResponseError("Expected array at VoiceListResponse.voices.");
  }
  const voices = rawVoices.map((item) => decodeVoiceProfile(item));
  return {
    voices,
    engine_installed: readBooleanWithDefault(
      obj,
      "engine_installed",
      false,
      "VoiceListResponse",
    ),
    default_voice_id: readStringWithDefault(
      obj,
      "default_voice_id",
      DEFAULT_KOKORO_VOICE_ID,
      "VoiceListResponse",
    ),
  };
}

function decodeSubtitleSegment(raw: unknown, fallbackIndex: number): SubtitleSegment {
  const obj = requireRecord(raw, "SubtitleSegment");
  const startSec = isFiniteNumber(obj["start_sec"])
    ? obj["start_sec"]
    : isFiniteNumber(obj["start_ms"])
      ? obj["start_ms"] / 1000
      : 0;
  const endSec = isFiniteNumber(obj["end_sec"])
    ? obj["end_sec"]
    : isFiniteNumber(obj["end_ms"])
      ? obj["end_ms"] / 1000
      : startSec;
  return {
    index: readNumberWithDefault(obj, "index", fallbackIndex + 1, "SubtitleSegment"),
    start_sec: startSec,
    end_sec: endSec,
    text: readStringWithDefault(obj, "text", "", "SubtitleSegment"),
  };
}

function decodeVoiceoverSynthesizeResponse(
  raw: unknown,
): VoiceoverSynthesizeResponse {
  const obj = requireRecord(raw, "VoiceoverSynthesizeResponse");
  const asset = decodeAsset(obj["asset"]);
  const srtAssetRaw = obj["srt_asset"];
  const srtAsset =
    srtAssetRaw === undefined || srtAssetRaw === null
      ? null
      : decodeAsset(srtAssetRaw);
  const srtText =
    typeof obj["srt_text"] === "string"
      ? obj["srt_text"]
      : typeof obj["subtitle_srt"] === "string"
        ? obj["subtitle_srt"]
        : typeof obj["srt"] === "string"
          ? obj["srt"]
          : "";
  const durationSec = isFiniteNumber(obj["duration_sec"])
    ? obj["duration_sec"]
    : isFiniteNumber(obj["duration_ms"])
      ? obj["duration_ms"] / 1000
      : asset.duration_ms !== null
        ? asset.duration_ms / 1000
        : 0;
  const rawSegments = obj["segments"];
  const segments = Array.isArray(rawSegments)
    ? rawSegments.map((item, idx) => decodeSubtitleSegment(item, idx))
    : [];

  return {
    asset,
    srt_asset: srtAsset,
    srt_url: readNullableString(obj, "srt_url", "VoiceoverSynthesizeResponse"),
    srt_text: srtText,
    segments,
    duration_sec: durationSec,
    voice_id: readStringWithDefault(
      obj,
      "voice_id",
      DEFAULT_KOKORO_VOICE_ID,
      "VoiceoverSynthesizeResponse",
    ),
    model_used: readStringWithDefault(
      obj,
      "model_used",
      "kokoro_82m_v1",
      "VoiceoverSynthesizeResponse",
    ),
    oov_words: readStringArrayWithDefault(
      obj,
      "oov_words",
      "VoiceoverSynthesizeResponse",
    ),
  };
}

function decodeMusicGenerateResponse(raw: unknown): MusicGenerateResponse {
  const obj = requireRecord(raw, "MusicGenerateResponse");
  const asset = decodeAsset(obj["asset"]);
  const durationSec = isFiniteNumber(obj["duration_sec"])
    ? obj["duration_sec"]
    : isFiniteNumber(obj["duration_ms"])
      ? obj["duration_ms"] / 1000
      : asset.duration_ms !== null
        ? asset.duration_ms / 1000
        : 0;
  return {
    asset,
    duration_sec: durationSec,
    prompt: readStringWithDefault(obj, "prompt", "", "MusicGenerateResponse"),
    bpm: readNumberWithDefault(obj, "bpm", 84, "MusicGenerateResponse"),
    keyscale: readStringWithDefault(
      obj,
      "keyscale",
      "D minor",
      "MusicGenerateResponse",
    ),
    seed: readNumberWithDefault(obj, "seed", 0, "MusicGenerateResponse"),
    model_used: readStringWithDefault(
      obj,
      "model_used",
      "acestep_15_turbo_aio",
      "MusicGenerateResponse",
    ),
  };
}

export async function listVoices(
  signal?: AbortSignal,
): Promise<VoiceListResponse> {
  return requestJson(
    "/audio/voices",
    getRequestInit(signal),
    decodeVoiceListResponse,
  );
}

export async function synthesizeVoiceover(
  projectId: string,
  payload: VoiceoverSynthesizeRequest,
  signal?: AbortSignal,
): Promise<VoiceoverSynthesizeResponse> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/voiceover/synthesize`,
    postJsonRequestInit(payload, signal),
    decodeVoiceoverSynthesizeResponse,
  );
}

export async function generateMusicScore(
  projectId: string,
  payload: MusicGenerateRequest,
  signal?: AbortSignal,
): Promise<MusicGenerateResponse> {
  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/music/generate`,
    postJsonRequestInit(payload, signal),
    decodeMusicGenerateResponse,
  );
}

export async function uploadProjectAudio(
  projectId: string,
  file: File,
  kind: "music" | "voiceover",
  signal?: AbortSignal,
): Promise<Asset> {
  const formData = new FormData();
  formData.append("kind", kind);
  formData.append("file", file);

  const init: RequestInit = {
    method: "POST",
    headers: { Accept: "application/json" },
    body: formData,
  };
  if (signal !== undefined) {
    init.signal = signal;
  }

  return requestJson(
    `/projects/${encodeURIComponent(projectId)}/assets`,
    init,
    decodeAsset,
  );
}

export const audioClient = {
  listVoices,
  synthesizeVoiceover,
  generateMusicScore,
  uploadProjectAudio,
} as const;
