import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  RigSlateApiError,
  getSystemStatus,
  listProjects,
  renderShot,
  testEngineConnection,
  toApiErrorPayload,
} from "../api/client";
import { computeReconnectDelayMs, parseWsEventEnvelope } from "../api/ws";
import { useStudioStore } from "../stores/studioStore";
import type { RemoteEngineTestResult, SystemStatus } from "../types/api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("api client and RigSlateApiError", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("parses structured CUDA_OOM response with suggested_fallback and diagnostic_detail", async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        {
          error_code: "CUDA_OOM",
          message: "GPU ran out of memory. VRAM cache has been cleared.",
          primary_action: "Retry at 480p (Low-VRAM Tier)",
          suggested_fallback: {
            tier_override: "tier_low_8g",
            quality_mode: "fast_draft",
          },
          diagnostic_detail:
            "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.10 GiB.",
        },
        500,
      ),
    );

    let caught: unknown = null;
    try {
      await renderShot("shot-1", { seed: 42 });
    } catch (error: unknown) {
      caught = error;
    }

    expect(caught).toBeInstanceOf(RigSlateApiError);
    if (!(caught instanceof RigSlateApiError)) {
      throw new Error("Expected RigSlateApiError");
    }

    expect(caught.status).toBe(500);
    expect(caught.errorCode).toBe("CUDA_OOM");
    expect(caught.message).toBe("GPU ran out of memory. VRAM cache has been cleared.");
    expect(caught.primaryAction).toBe("Retry at 480p (Low-VRAM Tier)");
    expect(caught.suggestedFallback).toEqual({
      tier_override: "tier_low_8g",
      quality_mode: "fast_draft",
    });
    expect(caught.diagnosticDetail).toContain("torch.cuda.OutOfMemoryError");
    expect(toApiErrorPayload(caught)).toEqual({
      error_code: "CUDA_OOM",
      message: "GPU ran out of memory. VRAM cache has been cleared.",
      primary_action: "Retry at 480p (Low-VRAM Tier)",
      suggested_fallback: {
        tier_override: "tier_low_8g",
        quality_mode: "fast_draft",
      },
      diagnostic_detail:
        "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.10 GiB.",
    });
  });

  it("parses nested FastAPI detail payloads for structured errors", async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        {
          detail: {
            error_code: "CUDA_OOM",
            message: "VRAM exhausted during VAE decode.",
            primary_action: "Retry at 480p (Low-VRAM Tier)",
            suggested_fallback: { tier_override: "tier_low_8g" },
          },
        },
        503,
      ),
    );

    await expect(renderShot("shot-2")).rejects.toMatchObject({
      name: "RigSlateApiError",
      status: 503,
      errorCode: "CUDA_OOM",
      message: "VRAM exhausted during VAE decode.",
      primaryAction: "Retry at 480p (Low-VRAM Tier)",
      suggestedFallback: { tier_override: "tier_low_8g" },
    });
  });

  it("parses ORIGIN_FORBIDDEN 403 error responses", async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        {
          error_code: "ORIGIN_FORBIDDEN",
          message: "Request origin is not permitted for the local RigSlate API.",
          primary_action: "Open RigSlate on localhost",
        },
        403,
      ),
    );

    let caught: unknown = null;
    try {
      await listProjects();
    } catch (error: unknown) {
      caught = error;
    }

    expect(caught).toBeInstanceOf(RigSlateApiError);
    if (!(caught instanceof RigSlateApiError)) {
      throw new Error("Expected RigSlateApiError");
    }

    expect(caught.status).toBe(403);
    expect(caught.errorCode).toBe("ORIGIN_FORBIDDEN");
    expect(caught.message).toBe(
      "Request origin is not permitted for the local RigSlate API.",
    );
    expect(caught.primaryAction).toBe("Open RigSlate on localhost");
  });

  it("converts network failures into SERVER_UNREACHABLE RigSlateApiError", async () => {
    fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch"));

    let caught: unknown = null;
    try {
      await getSystemStatus();
    } catch (error: unknown) {
      caught = error;
    }

    expect(caught).toBeInstanceOf(RigSlateApiError);
    if (!(caught instanceof RigSlateApiError)) {
      throw new Error("Expected RigSlateApiError");
    }

    expect(caught.status).toBe(0);
    expect(caught.errorCode).toBe("SERVER_UNREACHABLE");
    expect(caught.message).toBe("Unable to reach the local RigSlate server.");
    expect(caught.primaryAction).toBe("Check Local Server");
    expect(caught.diagnosticDetail).toBe("Failed to fetch");
  });

  it("re-throws AbortError directly without wrapping as SERVER_UNREACHABLE", async () => {
    const abortError = new DOMException("Request aborted", "AbortError");
    fetchMock.mockRejectedValueOnce(abortError);

    await expect(getSystemStatus()).rejects.toBe(abortError);
  });

  it("throws INVALID_RESPONSE when a 200 payload fails runtime decoding", async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ version: 123 }, 200));

    await expect(getSystemStatus()).rejects.toMatchObject({
      name: "RigSlateApiError",
      status: 502,
      errorCode: "INVALID_RESPONSE",
    });
  });

  it("decodes a valid SystemStatus response", async () => {
    const statusPayload: SystemStatus = {
      version: "0.2.0",
      engine: {
        engine_id: "comfyui",
        connected: true,
        url: "http://127.0.0.1:8188",
        managed: true,
        vram_used_mb: 2048,
        vram_total_mb: 12288,
        missing_nodes: [],
        allow_lan_engine: false,
      },
      hardware: {
        gpu_name: "NVIDIA RTX 4070",
        vram_total_mb: 12288,
        vram_free_mb: 10240,
        effective_vram_mb: 10444,
        ram_total_gb: 32,
        disk_free_gb: 240.5,
        platform: "win32",
        detected_tier: "tier_mid_12g",
        active_tier: "tier_mid_12g",
        tier_overridden: false,
        ffmpeg_available: true,
        ffprobe_available: true,
        below_minimum_vram: false,
        minimum_vram_warning: null,
      },
      projects_root: "C:/rigslate/projects",
      models_dir: "C:/rigslate/models",
      setup_completed: true,
    };

    fetchMock.mockResolvedValueOnce(jsonResponse(statusPayload, 200));

    const result = await getSystemStatus();
    expect(result).toEqual(statusPayload);
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/system/status",
      expect.objectContaining({ method: "GET" }),
    );
  });

  it("posts testEngineConnection and decodes reachable and unreachable RemoteEngineTestResult payloads", async () => {
    const reachablePayload: RemoteEngineTestResult = {
      reachable: true,
      url: "https://colab-gpu.trycloudflare.com",
      latency_ms: 42,
      gpu_name: "NVIDIA RTX PRO 6000",
      vram_total_mb: 98304,
      vram_free_mb: 95232,
      node_count: 148,
      error: null,
    };

    fetchMock.mockResolvedValueOnce(jsonResponse(reachablePayload, 200));

    const reachableResult = await testEngineConnection({
      engine_url: "https://colab-gpu.trycloudflare.com",
      allow_lan_engine: true,
    });
    expect(reachableResult).toEqual(reachablePayload);
    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "/api/v1/system/engine/test-connection",
      expect.objectContaining({
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          engine_url: "https://colab-gpu.trycloudflare.com",
          allow_lan_engine: true,
        }),
      }),
    );

    const unreachablePayload: RemoteEngineTestResult = {
      reachable: false,
      url: "https://offline-gpu.trycloudflare.com",
      latency_ms: null,
      gpu_name: null,
      vram_total_mb: null,
      vram_free_mb: null,
      node_count: null,
      error: "Connection timed out while probing /system_stats.",
    };

    fetchMock.mockResolvedValueOnce(jsonResponse(unreachablePayload, 200));

    const unreachableResult = await testEngineConnection({
      engine_url: "https://offline-gpu.trycloudflare.com",
      allow_lan_engine: true,
    });
    expect(unreachableResult).toEqual(unreachablePayload);
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "/api/v1/system/engine/test-connection",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({
          engine_url: "https://offline-gpu.trycloudflare.com",
          allow_lan_engine: true,
        }),
      }),
    );
  });
});

describe("WebSocket envelope parsing and reconnect backoff", () => {
  it("parses all five valid WS event envelope types", () => {
    const stateChanged = parseWsEventEnvelope({
      type: "job.state_changed",
      timestamp: "2026-01-10T12:00:00Z",
      payload: {
        take_id: "take-1",
        shot_id: "shot-1",
        project_id: "proj-1",
        status: "failed",
        error_code: "CUDA_OOM",
        error_message: "GPU ran out of memory.",
        primary_action: "Retry at 480p (Low-VRAM Tier)",
        suggested_fallback: { tier_override: "tier_low_8g" },
      },
    });
    expect(stateChanged).toEqual({
      type: "job.state_changed",
      timestamp: "2026-01-10T12:00:00Z",
      payload: {
        take_id: "take-1",
        shot_id: "shot-1",
        project_id: "proj-1",
        status: "failed",
        error_code: "CUDA_OOM",
        error_message: "GPU ran out of memory.",
        primary_action: "Retry at 480p (Low-VRAM Tier)",
        suggested_fallback: { tier_override: "tier_low_8g" },
      },
    });

    const progress = parseWsEventEnvelope({
      type: "job.progress",
      payload: {
        take_id: "take-1",
        shot_id: "shot-1",
        stage: "sampling",
        step: 12,
        total_steps: 24,
        eta_sec: 18.5,
      },
    });
    expect(progress).toEqual({
      type: "job.progress",
      timestamp: undefined,
      payload: {
        take_id: "take-1",
        shot_id: "shot-1",
        stage: "sampling",
        step: 12,
        total_steps: 24,
        eta_sec: 18.5,
      },
    });

    const preview = parseWsEventEnvelope({
      type: "job.preview",
      payload: {
        take_id: "take-1",
        format: "jpeg_base64",
        data: "/9j/4AAQSkZJRg==",
      },
    });
    expect(preview).toEqual({
      type: "job.preview",
      timestamp: undefined,
      payload: {
        take_id: "take-1",
        format: "jpeg_base64",
        data: "/9j/4AAQSkZJRg==",
      },
    });

    const download = parseWsEventEnvelope({
      type: "download.progress",
      payload: {
        model_id: "wan22_i2v_q4",
        bytes_done: 512_000,
        bytes_total: 1_024_000,
        speed_bps: 256_000,
        status: "downloading",
      },
    });
    expect(download).toEqual({
      type: "download.progress",
      timestamp: undefined,
      payload: {
        model_id: "wan22_i2v_q4",
        bytes_done: 512_000,
        bytes_total: 1_024_000,
        speed_bps: 256_000,
        status: "downloading",
      },
    });

    const engineHealth = parseWsEventEnvelope({
      event: "engine.health",
      ts: "2026-01-10T12:00:05Z",
      data: {
        connected: true,
        vram_used_mb: 4096,
        vram_total_mb: 12288,
      },
    });
    expect(engineHealth).toEqual({
      type: "engine.health",
      timestamp: "2026-01-10T12:00:05Z",
      payload: {
        connected: true,
        vram_used_mb: 4096,
        vram_total_mb: 12288,
      },
    });
  });

  it("rejects malformed WS payloads and unknown event types", () => {
    const malformedSamples: unknown[] = [
      null,
      undefined,
      "job.progress",
      42,
      [],
      {},
      { type: "unknown.event", payload: { take_id: "take-1" } },
      { type: "job.state_changed", payload: { take_id: "take-1", status: "invalid_status" } },
      { type: "job.state_changed", payload: { status: "running" } },
      {
        type: "job.progress",
        payload: {
          take_id: "take-1",
          stage: "sampling",
          step: Number.NaN,
          total_steps: 20,
          eta_sec: 10,
        },
      },
      {
        type: "job.preview",
        payload: {
          take_id: "take-1",
          format: "png_base64",
          data: "abc",
        },
      },
      {
        type: "download.progress",
        payload: {
          model_id: "wan22",
          bytes_done: "500",
          bytes_total: 1000,
          speed_bps: 100,
          status: "downloading",
        },
      },
      {
        type: "engine.health",
        payload: {
          connected: "yes",
          vram_used_mb: 1000,
          vram_total_mb: 12288,
        },
      },
    ];

    for (const sample of malformedSamples) {
      expect(parseWsEventEnvelope(sample)).toBeNull();
    }
  });

  it("computes bounded exponential reconnect delays", () => {
    expect(computeReconnectDelayMs(-3)).toBe(1000);
    expect(computeReconnectDelayMs(0)).toBe(1000);
    expect(computeReconnectDelayMs(1)).toBe(2000);
    expect(computeReconnectDelayMs(1.9)).toBe(2000);
    expect(computeReconnectDelayMs(2)).toBe(4000);
    expect(computeReconnectDelayMs(3)).toBe(8000);
    expect(computeReconnectDelayMs(4)).toBe(10_000);
    expect(computeReconnectDelayMs(12)).toBe(10_000);
  });
});

describe("useStudioStore", () => {
  beforeEach(() => {
    useStudioStore.getState().resetStudioState();
  });

  afterEach(() => {
    useStudioStore.getState().resetStudioState();
  });

  it("cascades resets across project, shot, and take selections only on change", () => {
    const store = useStudioStore.getState();
    store.setActiveProjectId("proj-1");
    store.setActiveShotId("shot-1");
    store.setActiveTakeId("take-1");

    expect(useStudioStore.getState()).toMatchObject({
      activeProjectId: "proj-1",
      activeShotId: "shot-1",
      activeTakeId: "take-1",
    });

    // Re-selecting the active project or shot keeps downstream selections intact.
    useStudioStore.getState().setActiveProjectId("proj-1");
    useStudioStore.getState().setActiveShotId("shot-1");
    expect(useStudioStore.getState()).toMatchObject({
      activeProjectId: "proj-1",
      activeShotId: "shot-1",
      activeTakeId: "take-1",
    });

    useStudioStore.getState().setActiveShotId("shot-2");
    expect(useStudioStore.getState()).toMatchObject({
      activeProjectId: "proj-1",
      activeShotId: "shot-2",
      activeTakeId: null,
    });

    useStudioStore.getState().setActiveTakeId("take-2");
    useStudioStore.getState().setActiveProjectId("proj-2");
    expect(useStudioStore.getState()).toMatchObject({
      activeProjectId: "proj-2",
      activeShotId: null,
      activeTakeId: null,
    });
  });

  it("updates liveProgressByTake and normalizes job.preview base64 JPEG data URLs", () => {
    const { handleWsEvent } = useStudioStore.getState();

    handleWsEvent({
      type: "job.progress",
      payload: {
        take_id: "take-10",
        shot_id: "shot-1",
        stage: "sampling",
        step: 5,
        total_steps: 20,
        eta_sec: 32,
      },
    });

    expect(useStudioStore.getState().liveProgressByTake["take-10"]).toEqual({
      stage: "sampling",
      step: 5,
      totalSteps: 20,
      etaSec: 32,
    });

    handleWsEvent({
      type: "job.preview",
      payload: {
        take_id: "take-10",
        format: "jpeg_base64",
        data: "/9j/4AAQSkZJRgABAQ==",
      },
    });
    expect(useStudioStore.getState().livePreviewByTake["take-10"]).toBe(
      "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ==",
    );

    handleWsEvent({
      type: "job.preview",
      payload: {
        take_id: "take-11",
        format: "jpeg_base64",
        data: "data:image/jpeg;base64,ALREADY_PREFIXED",
      },
    });
    expect(useStudioStore.getState().livePreviewByTake["take-11"]).toBe(
      "data:image/jpeg;base64,ALREADY_PREFIXED",
    );

    handleWsEvent({
      type: "job.state_changed",
      payload: {
        take_id: "take-10",
        status: "postprocessing",
      },
    });
    expect(useStudioStore.getState().liveProgressByTake["take-10"]?.stage).toBe(
      "postprocessing",
    );
    expect(useStudioStore.getState().livePreviewByTake["take-10"]).toBe(
      "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ==",
    );
  });

  it("clears live state on completed/failed and surfaces activeError on failed", () => {
    const { handleWsEvent } = useStudioStore.getState();

    handleWsEvent({
      type: "job.progress",
      payload: {
        take_id: "take-a",
        stage: "sampling",
        step: 10,
        total_steps: 20,
        eta_sec: 12,
      },
    });
    handleWsEvent({
      type: "job.preview",
      payload: {
        take_id: "take-a",
        format: "jpeg_base64",
        data: "QUJD",
      },
    });
    handleWsEvent({
      type: "job.progress",
      payload: {
        take_id: "take-b",
        stage: "sampling",
        step: 3,
        total_steps: 20,
        eta_sec: 45,
      },
    });
    handleWsEvent({
      type: "job.preview",
      payload: {
        take_id: "take-b",
        format: "jpeg_base64",
        data: "REVF",
      },
    });

    handleWsEvent({
      type: "job.state_changed",
      payload: {
        take_id: "take-a",
        status: "completed",
      },
    });

    expect(useStudioStore.getState().liveProgressByTake["take-a"]).toBeUndefined();
    expect(useStudioStore.getState().livePreviewByTake["take-a"]).toBeUndefined();
    expect(useStudioStore.getState().liveProgressByTake["take-b"]).toBeDefined();
    expect(useStudioStore.getState().activeError).toBeNull();

    handleWsEvent({
      type: "job.state_changed",
      payload: {
        take_id: "take-b",
        status: "failed",
        error_code: "CUDA_OOM",
        suggested_fallback: { tier_override: "tier_low_8g" },
      },
    });

    expect(useStudioStore.getState().liveProgressByTake["take-b"]).toBeUndefined();
    expect(useStudioStore.getState().livePreviewByTake["take-b"]).toBeUndefined();
    expect(useStudioStore.getState().activeError).toEqual({
      error_code: "CUDA_OOM",
      message: "GPU ran out of memory. VRAM cache has been cleared.",
      primary_action: "Retry at 480p (Low-VRAM Tier)",
      suggested_fallback: { tier_override: "tier_low_8g" },
    });

    useStudioStore.getState().clearError();
    expect(useStudioStore.getState().activeError).toBeNull();
  });

  it("toggles left and right workspace panes independently", () => {
    expect(useStudioStore.getState().leftPaneOpen).toBe(true);
    expect(useStudioStore.getState().rightPaneOpen).toBe(true);

    useStudioStore.getState().toggleLeftPane();
    expect(useStudioStore.getState().leftPaneOpen).toBe(false);
    expect(useStudioStore.getState().rightPaneOpen).toBe(true);

    useStudioStore.getState().toggleRightPane();
    expect(useStudioStore.getState().leftPaneOpen).toBe(false);
    expect(useStudioStore.getState().rightPaneOpen).toBe(false);

    useStudioStore.getState().toggleLeftPane();
    useStudioStore.getState().toggleRightPane();
    expect(useStudioStore.getState().leftPaneOpen).toBe(true);
    expect(useStudioStore.getState().rightPaneOpen).toBe(true);
  });
});
