import { RigSlateApiError } from "./client";
import type {
  ApiErrorPayload,
  DiskUsageBreakdown,
  HardwareTierId,
  ModelCleanupUnusedRequest,
  ModelCleanupUnusedResponse,
} from "../types/api";

export type {
  DiskUsageBreakdown,
  ModelCleanupUnusedRequest,
  ModelCleanupUnusedResponse,
};

const API_V1_PREFIX = "/api/v1";

export type ModelKind =
  | "dit"
  | "vae"
  | "text_encoder"
  | "clip_vision"
  | "camera_lora"
  | "distill_lora"
  | "image_gen"
  | "upscaler"
  | "interpolator"
  | "audio_gen";

export type ModelInstallStatus =
  | "not_installed"
  | "queued"
  | "downloading"
  | "verifying"
  | "installed"
  | "corrupted"
  | "failed";

export type ModelDownloadStatus =
  | "queued"
  | "downloading"
  | "verifying"
  | "completed"
  | "failed";

export interface ModelStatus {
  model_id: string;
  name: string;
  kind: ModelKind;
  repo_id: string;
  filename: string;
  target_subdir: string;
  download_url: string;
  mirror_urls: string[];
  size_bytes: number;
  sha256: string;
  license: string;
  requires_auth: boolean;
  min_vram_gb: number;
  tiers: HardwareTierId[];
  installed: boolean;
  status: ModelInstallStatus;
  local_rel_path: string | null;
  installed_size_bytes: number;
  verified_at: string | null;
  bytes_done: number;
  bytes_total: number;
  speed_bps: number;
  error_code: string | null;
  error_message: string | null;
}

export interface StarterPackSummary {
  tier_id: HardwareTierId;
  name: string;
  description: string;
  min_vram_gb: number;
  recommended_free_disk_gb: number;
  model_ids: string[];
  total_size_bytes: number;
  total_size_gb: number;
  installed_count: number;
  installed_size_bytes: number;
  remaining_download_bytes: number;
  ready: boolean;
}

export interface ModelDownloadAccepted {
  model_id: string;
  status: ModelDownloadStatus;
  bytes_done: number;
  bytes_total: number;
  speed_bps: number;
}

export interface ModelVerifyResult {
  model_id: string;
  verified: boolean;
  sha256: string;
  expected_sha256: string;
  size_bytes: number;
  local_rel_path: string;
  verified_at: string;
}

export interface ListModelsParams {
  kind?: ModelKind;
  tier?: HardwareTierId;
}

const MODEL_KINDS: readonly ModelKind[] = [
  "dit",
  "vae",
  "text_encoder",
  "clip_vision",
  "camera_lora",
  "distill_lora",
  "image_gen",
  "upscaler",
  "interpolator",
  "audio_gen",
];

const HARDWARE_TIER_IDS: readonly HardwareTierId[] = [
  "tier_low_8g",
  "tier_mid_12g",
  "tier_std_16g",
  "tier_pro_24g",
];

const MODEL_INSTALL_STATUSES: readonly ModelInstallStatus[] = [
  "not_installed",
  "queued",
  "downloading",
  "verifying",
  "installed",
  "corrupted",
  "failed",
];

const MODEL_DOWNLOAD_STATUSES: readonly ModelDownloadStatus[] = [
  "queued",
  "downloading",
  "verifying",
  "completed",
  "failed",
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isOneOf<T extends string>(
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

function readEnum<T extends string>(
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

function readEnumWithDefault<T extends string>(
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
  if ((value === undefined || value === null) && defaultEmpty) {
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

function readTierArray(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): HardwareTierId[] {
  const value = obj[key];
  if (value === undefined || value === null) {
    return [];
  }
  if (!Array.isArray(value)) {
    throw invalidResponseError(`Expected tier array at ${context}.${key}.`);
  }
  const result: HardwareTierId[] = [];
  for (const item of value) {
    if (!isOneOf(item, HARDWARE_TIER_IDS)) {
      throw invalidResponseError(`Invalid hardware tier in ${context}.${key}.`);
    }
    result.push(item);
  }
  return result;
}

function readNumberRecord(
  obj: Record<string, unknown>,
  key: string,
  context: string,
): Record<string, number> {
  const value = obj[key];
  if (value === undefined || value === null) {
    return {};
  }
  if (!isRecord(value)) {
    throw invalidResponseError(`Expected numeric record at ${context}.${key}.`);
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

function defaultActionForStatus(status: number): string {
  if (status === 404) {
    return "Refresh Model Catalog";
  }
  if (status === 400 || status === 422) {
    return "Retry Download";
  }
  if (status === 409) {
    return "Wait for Active Render";
  }
  if (status === 507) {
    return "Open Storage Settings";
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

function postRequestInit(signal?: AbortSignal): RequestInit {
  const init: RequestInit = {
    method: "POST",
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

function decodeModelStatus(raw: unknown): ModelStatus {
  const obj = requireRecord(raw, "ModelStatus");
  const modelId = readString(obj, "model_id", "ModelStatus");
  return {
    model_id: modelId,
    name: readString(obj, "name", "ModelStatus"),
    kind: readEnum(obj, "kind", MODEL_KINDS, "ModelStatus"),
    repo_id: readString(obj, "repo_id", "ModelStatus"),
    filename: readString(obj, "filename", "ModelStatus"),
    target_subdir: readString(obj, "target_subdir", "ModelStatus"),
    download_url: readString(obj, "download_url", "ModelStatus"),
    mirror_urls: readStringArray(obj, "mirror_urls", "ModelStatus", true),
    size_bytes: readNumber(obj, "size_bytes", "ModelStatus"),
    sha256: readString(obj, "sha256", "ModelStatus"),
    license: readString(obj, "license", "ModelStatus"),
    requires_auth: readBooleanWithDefault(obj, "requires_auth", false, "ModelStatus"),
    min_vram_gb: readNumberWithDefault(obj, "min_vram_gb", 8, "ModelStatus"),
    tiers: readTierArray(obj, "tiers", "ModelStatus"),
    installed: readBooleanWithDefault(obj, "installed", false, "ModelStatus"),
    status: readEnumWithDefault(
      obj,
      "status",
      MODEL_INSTALL_STATUSES,
      "not_installed",
      "ModelStatus",
    ),
    local_rel_path: readNullableString(obj, "local_rel_path", "ModelStatus"),
    installed_size_bytes: readNumberWithDefault(
      obj,
      "installed_size_bytes",
      0,
      "ModelStatus",
    ),
    verified_at: readNullableString(obj, "verified_at", "ModelStatus"),
    bytes_done: readNumberWithDefault(obj, "bytes_done", 0, "ModelStatus"),
    bytes_total: readNumberWithDefault(obj, "bytes_total", 0, "ModelStatus"),
    speed_bps: readNumberWithDefault(obj, "speed_bps", 0, "ModelStatus"),
    error_code: readNullableString(obj, "error_code", "ModelStatus"),
    error_message: readNullableString(obj, "error_message", "ModelStatus"),
  };
}

function decodeDiskUsageBreakdown(raw: unknown): DiskUsageBreakdown {
  const obj = requireRecord(raw, "DiskUsageBreakdown");
  return {
    models_dir: readString(obj, "models_dir", "DiskUsageBreakdown"),
    by_kind: readNumberRecord(obj, "by_kind", "DiskUsageBreakdown"),
    total_installed_bytes: readNumberWithDefault(
      obj,
      "total_installed_bytes",
      0,
      "DiskUsageBreakdown",
    ),
    partial_downloads_bytes: readNumberWithDefault(
      obj,
      "partial_downloads_bytes",
      0,
      "DiskUsageBreakdown",
    ),
    disk_free_bytes: readNumberWithDefault(
      obj,
      "disk_free_bytes",
      0,
      "DiskUsageBreakdown",
    ),
    disk_total_bytes: readNumberWithDefault(
      obj,
      "disk_total_bytes",
      0,
      "DiskUsageBreakdown",
    ),
    installed_model_count: readNumberWithDefault(
      obj,
      "installed_model_count",
      0,
      "DiskUsageBreakdown",
    ),
  };
}

function decodeStarterPackSummary(raw: unknown): StarterPackSummary {
  const obj = requireRecord(raw, "StarterPackSummary");
  return {
    tier_id: readEnum(obj, "tier_id", HARDWARE_TIER_IDS, "StarterPackSummary"),
    name: readString(obj, "name", "StarterPackSummary"),
    description: readStringWithDefault(obj, "description", "", "StarterPackSummary"),
    min_vram_gb: readNumber(obj, "min_vram_gb", "StarterPackSummary"),
    recommended_free_disk_gb: readNumber(
      obj,
      "recommended_free_disk_gb",
      "StarterPackSummary",
    ),
    model_ids: readStringArray(obj, "model_ids", "StarterPackSummary", true),
    total_size_bytes: readNumber(obj, "total_size_bytes", "StarterPackSummary"),
    total_size_gb: readNumber(obj, "total_size_gb", "StarterPackSummary"),
    installed_count: readNumberWithDefault(
      obj,
      "installed_count",
      0,
      "StarterPackSummary",
    ),
    installed_size_bytes: readNumberWithDefault(
      obj,
      "installed_size_bytes",
      0,
      "StarterPackSummary",
    ),
    remaining_download_bytes: readNumberWithDefault(
      obj,
      "remaining_download_bytes",
      0,
      "StarterPackSummary",
    ),
    ready: readBooleanWithDefault(obj, "ready", false, "StarterPackSummary"),
  };
}

function decodeModelDownloadAccepted(raw: unknown): ModelDownloadAccepted {
  const obj = requireRecord(raw, "ModelDownloadAccepted");
  return {
    model_id: readString(obj, "model_id", "ModelDownloadAccepted"),
    status: readEnum(
      obj,
      "status",
      MODEL_DOWNLOAD_STATUSES,
      "ModelDownloadAccepted",
    ),
    bytes_done: readNumber(obj, "bytes_done", "ModelDownloadAccepted"),
    bytes_total: readNumber(obj, "bytes_total", "ModelDownloadAccepted"),
    speed_bps: readNumber(obj, "speed_bps", "ModelDownloadAccepted"),
  };
}

function decodeModelVerifyResult(raw: unknown): ModelVerifyResult {
  const obj = requireRecord(raw, "ModelVerifyResult");
  return {
    model_id: readString(obj, "model_id", "ModelVerifyResult"),
    verified: readBoolean(obj, "verified", "ModelVerifyResult"),
    sha256: readString(obj, "sha256", "ModelVerifyResult"),
    expected_sha256: readString(obj, "expected_sha256", "ModelVerifyResult"),
    size_bytes: readNumber(obj, "size_bytes", "ModelVerifyResult"),
    local_rel_path: readString(obj, "local_rel_path", "ModelVerifyResult"),
    verified_at: readString(obj, "verified_at", "ModelVerifyResult"),
  };
}

function decodeModelCleanupUnusedResponse(
  raw: unknown,
): ModelCleanupUnusedResponse {
  const obj = requireRecord(raw, "ModelCleanupUnusedResponse");
  return {
    deleted_model_ids: readStringArray(
      obj,
      "deleted_model_ids",
      "ModelCleanupUnusedResponse",
      true,
    ),
    freed_bytes: readNumber(obj, "freed_bytes", "ModelCleanupUnusedResponse"),
    protected_model_ids: readStringArray(
      obj,
      "protected_model_ids",
      "ModelCleanupUnusedResponse",
      true,
    ),
    dry_run: readBoolean(obj, "dry_run", "ModelCleanupUnusedResponse"),
    disk_usage: decodeDiskUsageBreakdown(obj["disk_usage"]),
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

export async function listModels(
  params?: ListModelsParams,
  signal?: AbortSignal,
): Promise<ModelStatus[]> {
  const search = new URLSearchParams();
  if (params?.kind !== undefined) {
    search.set("kind", params.kind);
  }
  if (params?.tier !== undefined) {
    search.set("tier", params.tier);
  }
  const query = search.toString();
  const path = query.length > 0 ? `/models?${query}` : "/models";
  return requestJson(path, getRequestInit(signal), (raw) =>
    decodeArray(raw, decodeModelStatus, "ModelStatus[]"),
  );
}

export async function getModelDiskUsage(
  signal?: AbortSignal,
): Promise<DiskUsageBreakdown> {
  return requestJson(
    "/models/disk-usage",
    getRequestInit(signal),
    decodeDiskUsageBreakdown,
  );
}

export async function listStarterPacks(
  signal?: AbortSignal,
): Promise<StarterPackSummary[]> {
  return requestJson("/models/starter-packs", getRequestInit(signal), (raw) =>
    decodeArray(raw, decodeStarterPackSummary, "StarterPackSummary[]"),
  );
}

export async function downloadModel(
  modelId: string,
  signal?: AbortSignal,
): Promise<ModelDownloadAccepted> {
  return requestJson(
    `/models/${encodeURIComponent(modelId)}/download`,
    postRequestInit(signal),
    decodeModelDownloadAccepted,
  );
}

export async function verifyModel(
  modelId: string,
  signal?: AbortSignal,
): Promise<ModelVerifyResult> {
  return requestJson(
    `/models/${encodeURIComponent(modelId)}/verify`,
    postRequestInit(signal),
    decodeModelVerifyResult,
  );
}

export async function deleteModel(
  modelId: string,
  signal?: AbortSignal,
): Promise<void> {
  await requestVoid(
    `/models/${encodeURIComponent(modelId)}`,
    deleteRequestInit(signal),
  );
}

export async function cleanupUnusedModels(
  payload?: ModelCleanupUnusedRequest,
  signal?: AbortSignal,
): Promise<ModelCleanupUnusedResponse> {
  return requestJson(
    "/models/cleanup-unused",
    postJsonRequestInit(payload ?? {}, signal),
    decodeModelCleanupUnusedResponse,
  );
}

export const modelsClient = {
  listModels,
  getModelDiskUsage,
  listStarterPacks,
  downloadModel,
  verifyModel,
  deleteModel,
  cleanupUnusedModels,
} as const;
