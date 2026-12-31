import { RigSlateApiError } from "./client";
import type {
  ApiErrorPayload,
  CameraExtrinsicFrame,
  CameraKeyframe,
  CameraPreset,
  CustomPresetImportRequest,
  DurationSec,
  LensMm,
  PresetCategory,
  PresetControlMode,
  PresetDefaults,
  PresetLoraSpec,
  PresetPromptDirectives,
  PresetReadiness,
  SpeedCurve,
} from "../types/api";

const API_V1_PREFIX = "/api/v1";

const PRESET_ID_PATTERN = /^[a-z0-9_]{3,48}$/;
const SHA256_HEX_PATTERN = /^[0-9a-f]{64}$/i;
const HUGGING_FACE_URL_PREFIX = "https://huggingface.co/";
const DEG_TO_RAD = Math.PI / 180;
const TIME_EPSILON = 1e-12;

const PRESET_CATEGORIES: readonly PresetCategory[] = [
  "push_pull",
  "dolly_track",
  "orbit_arc",
  "crane_aerial",
  "handheld_rig",
  "stylized_lens",
];
const PRESET_CONTROL_MODES: readonly PresetControlMode[] = [
  "camera_lora",
  "uni3c",
  "recammaster",
];
const PRESET_READINESS_VALUES: readonly PresetReadiness[] = [
  "ready",
  "missing_lora",
  "missing_base_model",
];
const SPEED_CURVES: readonly SpeedCurve[] = [
  "linear",
  "ease_in",
  "ease_out",
  "ease_in_out",
];
const LENS_MM_VALUES: readonly LensMm[] = [24, 35, 50, 85];
const DURATION_SEC_VALUES: readonly DurationSec[] = [3, 5];

type Matrix4x4 = CameraExtrinsicFrame["extrinsic_4x4"];

interface NormalizedKeyframe {
  t: number;
  position: [number, number, number];
  rotation_deg: [number, number, number];
  fov_deg: number;
}

interface HermiteChannel {
  times: number[];
  values: number[];
  tangents: number[];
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
  if (value === undefined) {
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

function readNumberWithDefault(
  obj: Record<string, unknown>,
  key: string,
  fallback: number,
  context: string,
): number {
  const value = obj[key];
  if (value === undefined) {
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
  if (value === undefined) {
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
  if (value === undefined) {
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
): string[] {
  const value = obj[key];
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

function defaultActionForStatus(status: number): string {
  if (status === 404) {
    return "Reload Presets";
  }
  if (status === 400 || status === 422) {
    return "Check Preset Definition";
  }
  if (status === 409) {
    return "Choose Unique Preset ID";
  }
  if (status === 503 || status === 502) {
    return "Restart Local Server";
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
        primary_action: "Check Preset Definition",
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

function jsonRequestInit(
  method: "POST",
  body: unknown,
  signal?: AbortSignal,
): RequestInit {
  const init: RequestInit = {
    method,
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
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

function decodePresetLoraSpec(raw: unknown): PresetLoraSpec {
  const obj = requireRecord(raw, "PresetLoraSpec");
  return {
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
    description: readStringWithDefault(obj, "description", "", "CameraPreset"),
    preview_media: readStringWithDefault(obj, "preview_media", "", "CameraPreset"),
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

function normalizeZero(value: number): number {
  return value === 0 ? 0 : value;
}

function clampUnit(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.min(1, Math.max(0, value));
}

function finiteOrDefault(value: number, fallback: number): number {
  return Number.isFinite(value) ? value : fallback;
}

function normalizeAndSortKeyframes(
  keyframes: readonly CameraKeyframe[],
): NormalizedKeyframe[] {
  const sorted: NormalizedKeyframe[] = keyframes
    .map((keyframe) => ({
      t: clampUnit(keyframe.t),
      position: [
        finiteOrDefault(keyframe.position[0], 0),
        finiteOrDefault(keyframe.position[1], 0),
        finiteOrDefault(keyframe.position[2], 0),
      ] as [number, number, number],
      rotation_deg: [
        finiteOrDefault(keyframe.rotation_deg[0], 0),
        finiteOrDefault(keyframe.rotation_deg[1], 0),
        finiteOrDefault(keyframe.rotation_deg[2], 0),
      ] as [number, number, number],
      fov_deg: finiteOrDefault(keyframe.fov_deg, 50),
    }))
    .sort((left, right) => left.t - right.t);

  const unique: NormalizedKeyframe[] = [];
  for (const keyframe of sorted) {
    const previous = unique[unique.length - 1];
    if (previous !== undefined && Math.abs(keyframe.t - previous.t) <= TIME_EPSILON) {
      unique[unique.length - 1] = keyframe;
    } else {
      unique.push(keyframe);
    }
  }
  return unique;
}

function buildMonotoneHermiteChannel(
  times: number[],
  values: number[],
): HermiteChannel {
  const count = times.length;
  const tangents = new Array<number>(count).fill(0);
  if (count <= 2) {
    return { times, values, tangents };
  }

  const spans = new Array<number>(count - 1).fill(0);
  const slopes = new Array<number>(count - 1).fill(0);

  for (let i = 0; i < count - 1; i += 1) {
    const t0 = times[i] ?? 0;
    const t1 = times[i + 1] ?? t0;
    const v0 = values[i] ?? 0;
    const v1 = values[i + 1] ?? v0;
    const dt = t1 - t0;
    spans[i] = dt;
    slopes[i] = dt > TIME_EPSILON ? (v1 - v0) / dt : 0;
  }

  // Zero endpoint tangents ease camera motion in and out; Fritsch-Carlson interior tangents prevent overshoot.
  for (let i = 1; i < count - 1; i += 1) {
    const prevSlope = slopes[i - 1] ?? 0;
    const nextSlope = slopes[i] ?? 0;
    if (prevSlope * nextSlope <= 0) {
      tangents[i] = 0;
      continue;
    }
    const prevSpan = spans[i - 1] ?? 0;
    const nextSpan = spans[i] ?? 0;
    const w1 = 2 * nextSpan + prevSpan;
    const w2 = nextSpan + 2 * prevSpan;
    tangents[i] = (w1 + w2) / (w1 / prevSlope + w2 / nextSlope);
  }

  for (let i = 0; i < count - 1; i += 1) {
    const slope = slopes[i] ?? 0;
    if (slope === 0) {
      tangents[i] = 0;
      tangents[i + 1] = 0;
      continue;
    }
    const alpha = (tangents[i] ?? 0) / slope;
    const beta = (tangents[i + 1] ?? 0) / slope;
    const normSq = alpha * alpha + beta * beta;
    if (normSq > 9) {
      const scale = 3 / Math.sqrt(normSq);
      tangents[i] = scale * alpha * slope;
      tangents[i + 1] = scale * beta * slope;
    }
  }

  return { times, values, tangents };
}

function sampleHermiteChannel(channel: HermiteChannel, t: number): number {
  const { times, values, tangents } = channel;
  const count = times.length;
  if (count === 0) {
    return 0;
  }
  const firstTime = times[0] ?? 0;
  if (count === 1 || t <= firstTime) {
    return values[0] ?? 0;
  }
  const lastIndex = count - 1;
  const lastTime = times[lastIndex] ?? firstTime;
  if (t >= lastTime) {
    return values[lastIndex] ?? 0;
  }

  let low = 0;
  let high = lastIndex - 1;
  while (low <= high) {
    const mid = (low + high) >>> 1;
    const midTime = times[mid] ?? 0;
    const nextTime = times[mid + 1] ?? midTime;
    if (t < midTime) {
      high = mid - 1;
    } else if (t > nextTime) {
      low = mid + 1;
    } else {
      low = mid;
      break;
    }
  }

  const segIndex = Math.min(lastIndex - 1, Math.max(0, low));
  const t0 = times[segIndex] ?? 0;
  const t1 = times[segIndex + 1] ?? t0;
  const v0 = values[segIndex] ?? 0;
  const v1 = values[segIndex + 1] ?? v0;
  const span = t1 - t0;
  if (span <= TIME_EPSILON) {
    return v1;
  }

  const m0 = tangents[segIndex] ?? 0;
  const m1 = tangents[segIndex + 1] ?? 0;
  const u = (t - t0) / span;
  const u2 = u * u;
  const u3 = u2 * u;

  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;

  return h00 * v0 + h10 * span * m0 + h01 * v1 + h11 * span * m1;
}

function buildExtrinsicMatrix4x4(
  position: readonly [number, number, number],
  rotationDeg: readonly [number, number, number],
): Matrix4x4 {
  const rx = rotationDeg[0] * DEG_TO_RAD;
  const ry = rotationDeg[1] * DEG_TO_RAD;
  const rz = rotationDeg[2] * DEG_TO_RAD;

  const cx = Math.cos(rx);
  const sx = Math.sin(rx);
  const cy = Math.cos(ry);
  const sy = Math.sin(ry);
  const cz = Math.cos(rz);
  const sz = Math.sin(rz);

  // Intrinsic Euler XYZ order (R = Rx * Ry * Rz) aligns with Three.js camera orientation.
  const r00 = cy * cz;
  const r01 = -cy * sz;
  const r02 = sy;

  const r10 = cx * sz + sx * sy * cz;
  const r11 = cx * cz - sx * sy * sz;
  const r12 = -sx * cy;

  const r20 = sx * sz - cx * sy * cz;
  const r21 = sx * cz + cx * sy * sz;
  const r22 = cx * cy;

  const [tx, ty, tz] = position;

  return [
    [normalizeZero(r00), normalizeZero(r01), normalizeZero(r02), normalizeZero(tx)],
    [normalizeZero(r10), normalizeZero(r11), normalizeZero(r12), normalizeZero(ty)],
    [normalizeZero(r20), normalizeZero(r21), normalizeZero(r22), normalizeZero(tz)],
    [0, 0, 0, 1],
  ];
}

export function buildCameraTrajectoryExtrinsics(
  keyframes: readonly CameraKeyframe[],
  frameCount: number,
): CameraExtrinsicFrame[] {
  if (!Number.isFinite(frameCount)) {
    return [];
  }
  const totalFrames = Math.floor(frameCount);
  if (totalFrames <= 0 || keyframes.length === 0) {
    return [];
  }

  const normalized = normalizeAndSortKeyframes(keyframes);
  const times = normalized.map((frame) => frame.t);

  const posX = buildMonotoneHermiteChannel(
    times,
    normalized.map((frame) => frame.position[0]),
  );
  const posY = buildMonotoneHermiteChannel(
    times,
    normalized.map((frame) => frame.position[1]),
  );
  const posZ = buildMonotoneHermiteChannel(
    times,
    normalized.map((frame) => frame.position[2]),
  );

  const rotX = buildMonotoneHermiteChannel(
    times,
    normalized.map((frame) => frame.rotation_deg[0]),
  );
  const rotY = buildMonotoneHermiteChannel(
    times,
    normalized.map((frame) => frame.rotation_deg[1]),
  );
  const rotZ = buildMonotoneHermiteChannel(
    times,
    normalized.map((frame) => frame.rotation_deg[2]),
  );

  const fovChannel = buildMonotoneHermiteChannel(
    times,
    normalized.map((frame) => frame.fov_deg),
  );

  const frames: CameraExtrinsicFrame[] = [];
  for (let frame = 0; frame < totalFrames; frame += 1) {
    const t = totalFrames === 1 ? 0 : frame / (totalFrames - 1);
    const position: [number, number, number] = [
      normalizeZero(sampleHermiteChannel(posX, t)),
      normalizeZero(sampleHermiteChannel(posY, t)),
      normalizeZero(sampleHermiteChannel(posZ, t)),
    ];
    const rotationDeg: [number, number, number] = [
      normalizeZero(sampleHermiteChannel(rotX, t)),
      normalizeZero(sampleHermiteChannel(rotY, t)),
      normalizeZero(sampleHermiteChannel(rotZ, t)),
    ];
    const fovDeg = normalizeZero(sampleHermiteChannel(fovChannel, t));

    frames.push({
      frame,
      t,
      position,
      rotation_deg: rotationDeg,
      fov_deg: fovDeg,
      extrinsic_4x4: buildExtrinsicMatrix4x4(position, rotationDeg),
    });
  }

  return frames;
}

export function validateCustomPresetDraft(
  payload: CustomPresetImportRequest,
): string[] {
  const errors: string[] = [];

  if (!PRESET_ID_PATTERN.test(payload.id)) {
    errors.push(
      "Preset id must be 3 to 48 lowercase alphanumeric characters or underscores.",
    );
  }

  if (payload.name.trim().length === 0) {
    errors.push("Preset name must not be empty.");
  }

  if (payload.engine_compat.length === 0) {
    errors.push("Preset must declare at least one compatible engine backend.");
  }

  const filename = payload.lora.filename;
  const hasUnsafePathSegment =
    filename.includes("/") ||
    filename.includes("\\") ||
    filename.includes("..") ||
    filename.includes(":") ||
    filename.includes("\0");
  if (
    filename.length === 0 ||
    filename.trim() !== filename ||
    hasUnsafePathSegment ||
    !filename.endsWith(".safetensors") ||
    filename === ".safetensors"
  ) {
    errors.push(
      "LoRA filename must be a plain .safetensors filename without path separators, colons, or traversal segments.",
    );
  }

  const { min_strength, default_strength, max_strength } = payload.lora;
  const strengthsAreFinite =
    Number.isFinite(min_strength) &&
    Number.isFinite(default_strength) &&
    Number.isFinite(max_strength);

  if (!strengthsAreFinite) {
    errors.push("LoRA strength bounds must be finite numbers within [0, 2].");
  } else {
    if (
      min_strength < 0 ||
      min_strength > 2 ||
      default_strength < 0 ||
      default_strength > 2 ||
      max_strength < 0 ||
      max_strength > 2
    ) {
      errors.push("LoRA min_strength, default_strength, and max_strength must be within [0, 2].");
    }
    if (!(min_strength <= default_strength && default_strength <= max_strength)) {
      errors.push(
        "LoRA strengths must satisfy min_strength <= default_strength <= max_strength.",
      );
    }
  }

  const downloadUrl = payload.lora.download_url;
  const hasDownloadUrl =
    typeof downloadUrl === "string" && downloadUrl.trim().length > 0;
  const sha256 = payload.lora.sha256;
  const hasSha256 = typeof sha256 === "string" && sha256.trim().length > 0;

  if (hasDownloadUrl) {
    if (
      !downloadUrl.startsWith(HUGGING_FACE_URL_PREFIX) ||
      downloadUrl.trim().length <= HUGGING_FACE_URL_PREFIX.length
    ) {
      errors.push(
        "Remote LoRA download_url must start with https://huggingface.co/.",
      );
    }
    if (!hasSha256 || !SHA256_HEX_PATTERN.test(sha256)) {
      errors.push(
        "Remote LoRA presets must include a valid 64-character hexadecimal sha256 digest.",
      );
    }
  } else if (hasSha256 && !SHA256_HEX_PATTERN.test(sha256)) {
    errors.push("LoRA sha256 digest must be a 64-character hexadecimal string.");
  }

  return errors;
}

export async function importCustomPreset(
  payload: CustomPresetImportRequest,
  signal?: AbortSignal,
): Promise<CameraPreset> {
  return requestJson(
    "/presets/import",
    jsonRequestInit("POST", payload, signal),
    decodeCameraPreset,
  );
}

export async function deleteCustomPreset(
  presetId: string,
  signal?: AbortSignal,
): Promise<void> {
  await requestVoid(
    `/presets/${encodeURIComponent(presetId)}`,
    deleteRequestInit(signal),
  );
}

export const advancedControlsClient = {
  importCustomPreset,
  deleteCustomPreset,
  buildCameraTrajectoryExtrinsics,
  validateCustomPresetDraft,
} as const;
