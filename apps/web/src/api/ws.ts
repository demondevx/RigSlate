import type {
  TakeStatus,
  WsDownloadProgressPayload,
  WsEngineHealthPayload,
  WsEventEnvelope,
  WsJobPreviewPayload,
  WsJobProgressPayload,
  WsJobStateChangedPayload,
  WsShotCreatedPayload,
} from "../types/api";

const INITIAL_RECONNECT_DELAY_MS = 1000;
const MAX_RECONNECT_DELAY_MS = 10_000;

const TAKE_STATUSES: readonly TakeStatus[] = [
  "queued",
  "preparing",
  "running",
  "postprocessing",
  "completed",
  "failed",
  "cancelled",
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isTakeStatus(value: unknown): value is TakeStatus {
  for (const candidate of TAKE_STATUSES) {
    if (value === candidate) {
      return true;
    }
  }
  return false;
}

function parseJobStateChanged(
  payload: Record<string, unknown>,
): WsJobStateChangedPayload | null {
  const takeId = payload["take_id"];
  const status = payload["status"];
  if (typeof takeId !== "string" || !isTakeStatus(status)) {
    return null;
  }

  const parsed: WsJobStateChangedPayload = {
    take_id: takeId,
    status,
  };

  const shotId = payload["shot_id"];
  if (typeof shotId === "string") {
    parsed.shot_id = shotId;
  }
  const projectId = payload["project_id"];
  if (typeof projectId === "string") {
    parsed.project_id = projectId;
  }
  const errorCode = payload["error_code"];
  if (typeof errorCode === "string" || errorCode === null) {
    parsed.error_code = errorCode;
  }
  const errorMessage = payload["error_message"];
  if (typeof errorMessage === "string" || errorMessage === null) {
    parsed.error_message = errorMessage;
  }
  const primaryAction = payload["primary_action"];
  if (typeof primaryAction === "string" || primaryAction === null) {
    parsed.primary_action = primaryAction;
  }
  const suggestedFallback = payload["suggested_fallback"];
  if (isRecord(suggestedFallback) || suggestedFallback === null) {
    parsed.suggested_fallback = suggestedFallback;
  }
  const hasAudio = payload["has_audio"];
  if (typeof hasAudio === "boolean") {
    parsed.has_audio = hasAudio;
  }
  const audioMeanVolumeDb = payload["audio_mean_volume_db"];
  if (isFiniteNumber(audioMeanVolumeDb) || audioMeanVolumeDb === null) {
    parsed.audio_mean_volume_db = audioMeanVolumeDb;
  }

  return parsed;
}

function parseJobProgress(
  payload: Record<string, unknown>,
): WsJobProgressPayload | null {
  const takeId = payload["take_id"];
  const stage = payload["stage"];
  const step = payload["step"];
  const totalSteps = payload["total_steps"];
  const etaSec = payload["eta_sec"];

  let normalizedEtaSec = 0;
  if (etaSec === null || etaSec === undefined) {
    normalizedEtaSec = 0;
  } else if (isFiniteNumber(etaSec)) {
    normalizedEtaSec = etaSec;
  } else {
    return null;
  }

  if (
    typeof takeId !== "string" ||
    typeof stage !== "string" ||
    !isFiniteNumber(step) ||
    !isFiniteNumber(totalSteps)
  ) {
    return null;
  }

  const parsed: WsJobProgressPayload = {
    take_id: takeId,
    stage,
    step,
    total_steps: totalSteps,
    eta_sec: normalizedEtaSec,
  };

  const shotId = payload["shot_id"];
  if (typeof shotId === "string") {
    parsed.shot_id = shotId;
  }

  return parsed;
}

function parseJobPreview(
  payload: Record<string, unknown>,
): WsJobPreviewPayload | null {
  const takeId = payload["take_id"];
  const format = payload["format"];
  const data = payload["data"];
  if (
    typeof takeId !== "string" ||
    format !== "jpeg_base64" ||
    typeof data !== "string"
  ) {
    return null;
  }
  return {
    take_id: takeId,
    format,
    data,
  };
}

function parseDownloadProgress(
  payload: Record<string, unknown>,
): WsDownloadProgressPayload | null {
  const modelId = payload["model_id"];
  const bytesDone = payload["bytes_done"];
  const bytesTotal = payload["bytes_total"];
  const speedBps = payload["speed_bps"];
  const status = payload["status"];

  if (
    typeof modelId !== "string" ||
    !isFiniteNumber(bytesDone) ||
    !isFiniteNumber(bytesTotal) ||
    !isFiniteNumber(speedBps) ||
    typeof status !== "string"
  ) {
    return null;
  }

  return {
    model_id: modelId,
    bytes_done: bytesDone,
    bytes_total: bytesTotal,
    speed_bps: speedBps,
    status,
  };
}

function parseEngineHealth(
  payload: Record<string, unknown>,
): WsEngineHealthPayload | null {
  const connected = payload["connected"];
  const vramUsedMb = payload["vram_used_mb"];
  const vramTotalMb = payload["vram_total_mb"];

  if (
    typeof connected !== "boolean" ||
    !isFiniteNumber(vramUsedMb) ||
    !isFiniteNumber(vramTotalMb)
  ) {
    return null;
  }

  return {
    connected,
    vram_used_mb: vramUsedMb,
    vram_total_mb: vramTotalMb,
  };
}

function parseShotCreated(
  payload: Record<string, unknown>,
): WsShotCreatedPayload | null {
  const projectId = payload["project_id"];
  const shotId = payload["shot_id"];
  if (typeof projectId !== "string" || typeof shotId !== "string") {
    return null;
  }

  const parsed: WsShotCreatedPayload = {
    project_id: projectId,
    shot_id: shotId,
  };

  const parentShotId = payload["parent_shot_id"];
  if (typeof parentShotId === "string" || parentShotId === null) {
    parsed.parent_shot_id = parentShotId;
  }
  const parentTakeId = payload["parent_take_id"];
  if (typeof parentTakeId === "string" || parentTakeId === null) {
    parsed.parent_take_id = parentTakeId;
  }
  const sortOrder = payload["sort_order"];
  if (isFiniteNumber(sortOrder)) {
    parsed.sort_order = sortOrder;
  }

  return parsed;
}

export function parseWsEventEnvelope(raw: unknown): WsEventEnvelope | null {
  if (!isRecord(raw)) {
    return null;
  }

  const eventType =
    typeof raw["type"] === "string"
      ? raw["type"]
      : typeof raw["event"] === "string"
        ? raw["event"]
        : null;
  if (eventType === null) {
    return null;
  }

  const rawPayload = isRecord(raw["payload"])
    ? raw["payload"]
    : isRecord(raw["data"])
      ? raw["data"]
      : raw;

  const timestamp =
    typeof raw["timestamp"] === "string"
      ? raw["timestamp"]
      : typeof raw["ts"] === "string"
        ? raw["ts"]
        : undefined;

  switch (eventType) {
    case "job.state_changed": {
      const payload = parseJobStateChanged(rawPayload);
      return payload ? { type: "job.state_changed", payload, timestamp } : null;
    }
    case "job.progress": {
      const payload = parseJobProgress(rawPayload);
      return payload ? { type: "job.progress", payload, timestamp } : null;
    }
    case "job.preview": {
      const payload = parseJobPreview(rawPayload);
      return payload ? { type: "job.preview", payload, timestamp } : null;
    }
    case "download.progress": {
      const payload = parseDownloadProgress(rawPayload);
      return payload ? { type: "download.progress", payload, timestamp } : null;
    }
    case "engine.health": {
      const payload = parseEngineHealth(rawPayload);
      return payload ? { type: "engine.health", payload, timestamp } : null;
    }
    case "shot.created": {
      const payload = parseShotCreated(rawPayload);
      return payload ? { type: "shot.created", payload, timestamp } : null;
    }
    default:
      return null;
  }
}

export function buildEventsSocketUrl(): string {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const host = window.location.host || "127.0.0.1:8420";
  return `${protocol}//${host}/ws/events`;
}

export function computeReconnectDelayMs(attempt: number): number {
  const clampedAttempt = Math.max(0, Math.floor(attempt));
  return Math.min(
    INITIAL_RECONNECT_DELAY_MS * Math.pow(2, clampedAttempt),
    MAX_RECONNECT_DELAY_MS,
  );
}

export function createEventsSocket(
  onEvent: (event: WsEventEnvelope) => void,
  onConnectionChange: (connected: boolean) => void,
): () => void {
  let disposed = false;
  let socket: WebSocket | null = null;
  let reconnectTimer: ReturnType<typeof globalThis.setTimeout> | null = null;
  let reconnectAttempt = 0;

  const clearReconnectTimer = (): void => {
    if (reconnectTimer !== null) {
      globalThis.clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
  };

  const scheduleReconnect = (): void => {
    if (disposed || reconnectTimer !== null) {
      return;
    }
    const delayMs = computeReconnectDelayMs(reconnectAttempt);
    reconnectAttempt += 1;
    reconnectTimer = globalThis.setTimeout(() => {
      reconnectTimer = null;
      connect();
    }, delayMs);
  };

  const detachSocket = (target: WebSocket): void => {
    target.onopen = null;
    target.onmessage = null;
    target.onerror = null;
    target.onclose = null;
  };

  const connect = (): void => {
    if (disposed) {
      return;
    }
    clearReconnectTimer();

    let nextSocket: WebSocket;
    try {
      nextSocket = new WebSocket(buildEventsSocketUrl());
    } catch {
      onConnectionChange(false);
      scheduleReconnect();
      return;
    }

    socket = nextSocket;

    nextSocket.onopen = (): void => {
      if (disposed || socket !== nextSocket) {
        return;
      }
      reconnectAttempt = 0;
      onConnectionChange(true);
    };

    nextSocket.onmessage = (messageEvent: MessageEvent): void => {
      if (disposed || socket !== nextSocket) {
        return;
      }
      if (typeof messageEvent.data !== "string") {
        return;
      }
      let parsedJson: unknown;
      try {
        parsedJson = JSON.parse(messageEvent.data) as unknown;
      } catch {
        return;
      }
      const envelope = parseWsEventEnvelope(parsedJson);
      if (envelope !== null) {
        onEvent(envelope);
      }
    };

    nextSocket.onerror = (): void => {
      if (disposed || socket !== nextSocket) {
        return;
      }
      // Browser fires onclose after onerror; close explicitly only if still open.
      if (nextSocket.readyState === WebSocket.OPEN) {
        nextSocket.close();
      }
    };

    nextSocket.onclose = (): void => {
      if (socket === nextSocket) {
        detachSocket(nextSocket);
        socket = null;
      }
      if (disposed) {
        return;
      }
      onConnectionChange(false);
      scheduleReconnect();
    };
  };

  connect();

  return (): void => {
    if (disposed) {
      return;
    }
    disposed = true;
    clearReconnectTimer();
    if (socket !== null) {
      const current = socket;
      socket = null;
      detachSocket(current);
      if (
        current.readyState === WebSocket.CONNECTING ||
        current.readyState === WebSocket.OPEN
      ) {
        current.close();
      }
    }
    onConnectionChange(false);
  };
}
