import { QueryClient, notifyManager } from "@tanstack/react-query";
import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { useStudioStore } from "../stores/studioStore";
import type {
  Asset,
  CameraPreset,
  Project,
  QueueState,
  RenderRequest,
  Shot,
  ShotUpdate,
  SystemStatus,
  Take,
  WsEventEnvelope,
} from "../types/api";

class MockWebSocket {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSING = 2;
  static readonly CLOSED = 3;
  static instances: MockWebSocket[] = [];

  readonly url: string;
  readyState: number = MockWebSocket.CONNECTING;
  onopen: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  close(): void {
    this.readyState = MockWebSocket.CLOSED;
  }

  emitOpen(): void {
    this.readyState = MockWebSocket.OPEN;
    this.onopen?.(new Event("open"));
  }

  emitEnvelope(envelope: WsEventEnvelope): void {
    this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(envelope) }));
  }
}

interface RecordedRequest {
  method: string;
  path: string;
  body: unknown;
}

interface MockStudioOptions {
  failFirstRenderWithOom?: boolean;
}

function createFixtures(): {
  systemStatus: SystemStatus;
  projects: Project[];
  assets: Asset[];
  shots: Shot[];
  takes: Take[];
  presets: CameraPreset[];
  queue: QueueState;
} {
  const systemStatus: SystemStatus = {
    version: "0.1.0",
    engine: {
      engine_id: "comfyui",
      connected: true,
      url: "http://127.0.0.1:8188",
      managed: true,
      vram_used_mb: 2048,
      vram_total_mb: 12288,
      missing_nodes: [],
    },
    hardware: {
      gpu_name: "NVIDIA RTX 4070",
      vram_total_mb: 12288,
      vram_free_mb: 10240,
      effective_vram_mb: 10444,
      ram_total_gb: 32,
      disk_free_gb: 312.4,
      platform: "win32",
      detected_tier: "tier_mid_12g",
      active_tier: "tier_mid_12g",
      tier_overridden: false,
      ffmpeg_available: true,
      ffprobe_available: true,
    },
    projects_root: "C:/rigslate/projects",
    models_dir: "C:/rigslate/models",
    setup_completed: true,
  };

  const projects: Project[] = [
    {
      id: "proj-1",
      name: "Neon Alley Reel",
      slug: "neon-alley-reel",
      root_dir: "C:/rigslate/projects/neon-alley-reel",
      default_aspect_ratio: "16:9",
      default_fps: 16,
      created_at: "2026-01-10T10:00:00Z",
      updated_at: "2026-01-10T10:00:00Z",
    },
  ];

  const assets: Asset[] = [
    {
      id: "asset-frame-1",
      project_id: "proj-1",
      kind: "start_frame",
      rel_path: "assets/alley_start.png",
      sha256: "a".repeat(64),
      width: 1280,
      height: 720,
      duration_ms: null,
      fps: null,
      file_size_bytes: 245_760,
      media_url: "/media/proj-1/alley_start.png",
      created_at: "2026-01-10T10:01:00Z",
    },
  ];

  const shots: Shot[] = [
    {
      id: "shot-1",
      project_id: "proj-1",
      title: "Shot 01 - Alley Push",
      sort_order: 0,
      start_frame_asset_id: "asset-frame-1",
      hero_take_id: null,
      prompt: "Wet cobblestone alley under sodium streetlamps",
      negative_prompt: "",
      preset_id: "dolly_push_in",
      params: {
        motion_intensity: 0.85,
        speed_curve: "ease_in_out",
        lens_mm: 35,
        duration_sec: 5,
        quality_mode: "fast_draft",
        aspect_ratio: "16:9",
        fps: 16,
        seed: null,
        engine_backend: "wan22_i2v",
        enable_audio: false,
        upscale_2x: false,
        interpolate_fps: 0,
        crop_box: null,
        camera_trajectory: null,
        source_video_asset_id: null,
        character_ref_asset_ids: [],
        simulate_oom: false,
      },
      created_at: "2026-01-10T10:02:00Z",
      updated_at: "2026-01-10T10:02:00Z",
    },
  ];

  const presets: CameraPreset[] = [
    {
      schema_version: "1.0",
      id: "dolly_push_in",
      name: "Dolly Push-In",
      category: "push_pull",
      description: "Smooth forward track toward subject center",
      preview_media: "previews/dolly_push_in.mp4",
      engine_compat: ["wan22_i2v"],
      control_mode: "camera_lora",
      lora: {
        model_id: "wan_cam_dolly_in_v1",
        filename: "wan_cam_dolly_in_v1.safetensors",
        download_url: null,
        sha256: null,
        default_strength: 0.85,
        min_strength: 0.3,
        max_strength: 1.3,
      },
      prompt_directives: {
        prefix: "smooth cinema dolly push-in",
        suffix: "steady track rail motion",
      },
      defaults: {
        speed_curve: "ease_in_out",
        lens_mm: 35,
        duration_sec: 5,
      },
      trajectory_template: { type: "linear_z" },
      readiness: "ready",
      is_custom: false,
      author: null,
      license: "MIT",
    },
    {
      schema_version: "1.0",
      id: "crash_zoom_in",
      name: "Crash Zoom In",
      category: "push_pull",
      description: "Rapid optical zoom punch into subject detail",
      preview_media: "previews/crash_zoom_in.mp4",
      engine_compat: ["wan22_i2v"],
      control_mode: "camera_lora",
      lora: {
        model_id: "wan_cam_crash_zoom_in_v1",
        filename: "wan_cam_crash_zoom_in_v1.safetensors",
        download_url: null,
        sha256: null,
        default_strength: 1.1,
        min_strength: 0.5,
        max_strength: 1.5,
      },
      prompt_directives: {
        prefix: "fast aggressive optical crash zoom",
        suffix: "crisp final focus",
      },
      defaults: {
        speed_curve: "ease_in",
        lens_mm: 50,
        duration_sec: 3,
      },
      trajectory_template: { type: "optical_zoom" },
      readiness: "ready",
      is_custom: false,
      author: null,
      license: "MIT",
    },
    {
      schema_version: "1.0",
      id: "orbit_360",
      name: "Orbit 360",
      category: "orbit_arc",
      description: "Continuous circular arc around central subject",
      preview_media: "previews/orbit_360.mp4",
      engine_compat: ["wan22_i2v"],
      control_mode: "camera_lora",
      lora: {
        model_id: "wan_cam_orbit_360_v1",
        filename: "wan_cam_orbit_360_v1.safetensors",
        download_url: null,
        sha256: null,
        default_strength: 0.9,
        min_strength: 0.3,
        max_strength: 1.3,
      },
      prompt_directives: {
        prefix: "smooth 360 degree cinema orbit",
        suffix: "consistent subject center",
      },
      defaults: {
        speed_curve: "linear",
        lens_mm: 35,
        duration_sec: 5,
      },
      trajectory_template: { type: "arc_360" },
      readiness: "ready",
      is_custom: false,
      author: null,
      license: "MIT",
    },
    {
      schema_version: "1.0",
      id: "crane_boom_up",
      name: "Crane Boom Up",
      category: "crane_aerial",
      description: "Vertical jib ascent revealing scene geography",
      preview_media: "previews/crane_boom_up.mp4",
      engine_compat: ["wan22_i2v"],
      control_mode: "camera_lora",
      lora: {
        model_id: "wan_cam_crane_up_v1",
        filename: "wan_cam_crane_up_v1.safetensors",
        download_url: null,
        sha256: null,
        default_strength: 0.8,
        min_strength: 0.3,
        max_strength: 1.3,
      },
      prompt_directives: {
        prefix: "vertical crane boom ascent",
        suffix: "smooth elevation gain",
      },
      defaults: {
        speed_curve: "ease_out",
        lens_mm: 24,
        duration_sec: 5,
      },
      trajectory_template: { type: "vertical_boom" },
      readiness: "missing_lora",
      is_custom: false,
      author: null,
      license: "MIT",
    },
  ];

  return {
    systemStatus,
    projects,
    assets,
    shots,
    takes: [],
    presets,
    queue: { active: null, pending: [] },
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function setupMockStudioServer(options: MockStudioOptions = {}) {
  const state = createFixtures();
  const requests: RecordedRequest[] = [];
  let renderAttempts = 0;
  let updateCounter = 0;

  const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
    const rawUrl = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const url = new URL(rawUrl, "http://127.0.0.1:3000");
    const method = (init?.method ?? "GET").toUpperCase();

    let parsedBody: unknown = undefined;
    if (typeof init?.body === "string" && init.body.length > 0) {
      parsedBody = JSON.parse(init.body) as unknown;
    }

    requests.push({ method, path: url.pathname, body: parsedBody });

    if (method === "GET" && url.pathname === "/api/v1/system/status") {
      return jsonResponse(state.systemStatus);
    }

    if (method === "GET" && url.pathname === "/api/v1/presets") {
      return jsonResponse(state.presets);
    }

    if (method === "GET" && url.pathname === "/api/v1/projects") {
      return jsonResponse(state.projects);
    }

    if (method === "GET" && url.pathname === "/api/v1/projects/proj-1/shots") {
      return jsonResponse(state.shots);
    }

    if (method === "GET" && url.pathname === "/api/v1/projects/proj-1/assets") {
      return jsonResponse(state.assets);
    }

    if (method === "GET" && url.pathname === "/api/v1/shots/shot-1/takes") {
      return jsonResponse(state.takes);
    }

    if (method === "GET" && url.pathname === "/api/v1/queue") {
      return jsonResponse(state.queue);
    }

    if (method === "PATCH" && url.pathname === "/api/v1/shots/shot-1") {
      const target = state.shots[0];
      if (!target) {
        return jsonResponse(
          { error_code: "NOT_FOUND", message: "Shot not found", primary_action: "Reload" },
          404,
        );
      }
      const patch = (parsedBody ?? {}) as ShotUpdate;
      updateCounter += 1;
      const updatedShot: Shot = {
        ...target,
        title: patch.title ?? target.title,
        prompt: patch.prompt ?? target.prompt,
        preset_id: patch.preset_id ?? target.preset_id,
        hero_take_id: patch.hero_take_id !== undefined ? patch.hero_take_id : target.hero_take_id,
        start_frame_asset_id:
          patch.start_frame_asset_id !== undefined
            ? patch.start_frame_asset_id
            : target.start_frame_asset_id,
        params: patch.params ? { ...target.params, ...patch.params } : target.params,
        updated_at: `2026-01-10T10:02:${String(updateCounter).padStart(2, "0")}Z`,
      };
      state.shots[0] = updatedShot;
      return jsonResponse(updatedShot);
    }

    if (method === "POST" && url.pathname === "/api/v1/shots/shot-1/render") {
      renderAttempts += 1;
      if (options.failFirstRenderWithOom && renderAttempts === 1) {
        return jsonResponse(
          {
            error_code: "CUDA_OOM",
            message: "GPU ran out of memory. VRAM cache has been cleared.",
            primary_action: "Retry at 480p (Low-VRAM Tier)",
            suggested_fallback: { tier_override: "tier_low_8g" },
            diagnostic_detail:
              'Traceback (most recent call last):\n  File "runner.py", line 142, in execute\nRuntimeError: CUDA out of memory. Tried to allocate 2.40 GiB.',
          },
          500,
        );
      }

      const payload = (parsedBody ?? {}) as RenderRequest;
      const activeShot = state.shots[0];
      const createdTake: Take = {
        id: `take-${renderAttempts}`,
        shot_id: "shot-1",
        project_id: "proj-1",
        asset_id: null,
        media_url: null,
        thumbnail_rel_path: null,
        thumbnail_url: null,
        status: "queued",
        tier_profile: payload.tier_override ?? "tier_mid_12g",
        engine_id: "comfyui",
        seed: payload.seed ?? 9001,
        workflow_hash: "b".repeat(64),
        resolved_params: {
          ...(activeShot?.params ?? {}),
          ...(payload.params_override ?? {}),
        },
        error_code: null,
        error_message: null,
        suggested_fallback: null,
        peak_vram_mb: null,
        render_duration_ms: null,
        created_at: "2026-01-10T10:05:00Z",
        started_at: null,
        completed_at: null,
      };
      state.takes = [createdTake, ...state.takes];
      return jsonResponse(createdTake, 202);
    }

    return jsonResponse(
      {
        error_code: "NOT_FOUND",
        message: `Unhandled mock route: ${method} ${url.pathname}`,
        primary_action: "Reload",
      },
      404,
    );
  });

  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, requests, state };
}

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
}

describe("App and StudioShell integration and accessibility", () => {
  let queryClient: QueryClient;
  let consoleErrorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    MockWebSocket.instances = [];
    vi.stubGlobal("WebSocket", MockWebSocket);
    notifyManager.setNotifyFunction((callback) => {
      act(callback);
    });
    useStudioStore.getState().resetStudioState();
    queryClient = createTestQueryClient();
    consoleErrorSpy = vi.spyOn(console, "error");
  });

  afterEach(() => {
    try {
      cleanup();
      queryClient.clear();
      useStudioStore.getState().resetStudioState();
      expect(consoleErrorSpy).not.toHaveBeenCalled();
    } finally {
      notifyManager.setNotifyFunction((callback) => {
        callback();
      });
      consoleErrorSpy.mockRestore();
      vi.unstubAllGlobals();
    }
  });

  it("renders dark-room top bar, 12.0 GB hardware pill, workspace tabs, and 3-pane workspace", async () => {
    setupMockStudioServer();
    const user = userEvent.setup();

    render(<App queryClient={queryClient} />);

    expect(screen.getByText("RigSlate")).toBeInTheDocument();

    const projectSelect = screen.getByLabelText("Active project");
    await waitFor(() => {
      expect(projectSelect).toHaveValue("proj-1");
    });

    const hardwarePill = screen.getByRole("button", { name: /NVIDIA RTX 4070/i });
    expect(hardwarePill).toHaveTextContent("2.0 / 12.0 GB");

    const workspaceTabs = screen.getByRole("tablist", { name: "Workspace views" });
    expect(within(workspaceTabs).getByRole("tab", { name: "Studio" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(within(workspaceTabs).getByRole("tab", { name: "Timeline" })).toHaveAttribute(
      "aria-selected",
      "false",
    );
    expect(within(workspaceTabs).getByRole("tab", { name: "Models" })).toHaveAttribute(
      "aria-selected",
      "false",
    );

    const leftPane = screen.getByRole("complementary", { name: "Shots and camera presets" });
    const stageSection = screen.getByRole("region", {
      name: "Center stage viewport and take bin",
    });
    const inspectorPane = screen.getByRole("complementary", {
      name: "Shot parameters inspector",
    });

    expect(await within(leftPane).findByText("Shot 01 - Alley Push")).toBeInTheDocument();
    expect(
      await within(stageSection).findByAltText("Shot 01 - Alley Push start frame"),
    ).toBeInTheDocument();
    expect(within(stageSection).getByText("Take Bin")).toBeInTheDocument();
    expect(
      within(inspectorPane).getByRole("button", { name: /Render Take/i }),
    ).toBeEnabled();

    await user.click(within(leftPane).getByRole("button", { name: /^Presets/i }));
    expect(within(leftPane).getByRole("button", { name: /Dolly Push-In/i })).toBeInTheDocument();
    expect(within(leftPane).getByRole("button", { name: /Crash Zoom In/i })).toBeInTheDocument();
    expect(within(leftPane).getByRole("button", { name: /Orbit 360/i })).toBeInTheDocument();
    expect(within(leftPane).getByRole("button", { name: /Crane Boom Up/i })).toBeInTheDocument();
  });

  it("switches left pane to Presets, filters by Push / Pull, and selects a camera preset", async () => {
    const { requests } = setupMockStudioServer();
    const user = userEvent.setup();

    render(<App queryClient={queryClient} />);

    const leftPane = screen.getByRole("complementary", { name: "Shots and camera presets" });
    await within(leftPane).findByText("Shot 01 - Alley Push");

    await user.click(within(leftPane).getByRole("button", { name: /^Presets/i }));

    const categoryGroup = within(leftPane).getByRole("group", {
      name: "Camera preset categories",
    });
    const pushPullButton = within(categoryGroup).getByRole("button", { name: "Push / Pull" });
    await user.click(pushPullButton);

    expect(pushPullButton).toHaveAttribute("aria-pressed", "true");
    expect(within(leftPane).getByRole("button", { name: /Dolly Push-In/i })).toBeInTheDocument();
    expect(within(leftPane).getByRole("button", { name: /Crash Zoom In/i })).toBeInTheDocument();
    expect(within(leftPane).queryByRole("button", { name: /Orbit 360/i })).not.toBeInTheDocument();
    expect(
      within(leftPane).queryByRole("button", { name: /Crane Boom Up/i }),
    ).not.toBeInTheDocument();

    const crashZoomButton = within(leftPane).getByRole("button", { name: /Crash Zoom In/i });
    await user.click(crashZoomButton);

    await waitFor(() => {
      const patchCall = requests.find(
        (req) => req.method === "PATCH" && req.path === "/api/v1/shots/shot-1",
      );
      expect(patchCall).toBeDefined();
      expect(patchCall?.body).toMatchObject({
        preset_id: "crash_zoom_in",
        params: {
          motion_intensity: 1.1,
          speed_curve: "ease_in",
          lens_mm: 50,
          duration_sec: 3,
        },
      });
    });

    const inspectorPane = screen.getByRole("complementary", {
      name: "Shot parameters inspector",
    });
    const lensGroup = within(inspectorPane).getByRole("group", { name: "Focal lens" });
    const durationGroup = within(inspectorPane).getByRole("group", { name: "Duration" });

    expect(within(lensGroup).getByRole("button", { name: "50mm" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(within(durationGroup).getByRole("button", { name: "3s" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("triggers POST /api/v1/shots/{id}/render with updated shot parameters on Render Take", async () => {
    const { requests } = setupMockStudioServer();
    const user = userEvent.setup();

    render(<App queryClient={queryClient} />);

    const renderButton = screen.getByRole("button", { name: /Render Take/i });
    await waitFor(() => {
      expect(renderButton).toBeEnabled();
    });

    const promptInput = screen.getByRole("textbox", { name: "Subject Motion" });
    await user.clear(promptInput);
    await user.type(promptInput, "Rain sweeps across wet neon cobblestones");

    await user.selectOptions(screen.getByLabelText("Speed Curve"), "linear");

    const lensGroup = screen.getByRole("group", { name: "Focal lens" });
    await user.click(within(lensGroup).getByRole("button", { name: "85mm" }));

    const qualityGroup = screen.getByRole("group", { name: "Quality mode" });
    await user.click(within(qualityGroup).getByRole("button", { name: "Standard" }));

    const seedInput = screen.getByLabelText("Seed");
    await user.type(seedInput, "1337");

    await user.click(renderButton);

    await waitFor(() => {
      const renderCall = requests.find(
        (req) => req.method === "POST" && req.path === "/api/v1/shots/shot-1/render",
      );
      expect(renderCall).toBeDefined();
      expect(renderCall?.body).toMatchObject({
        seed: 1337,
        tier_override: null,
        params_override: {
          speed_curve: "linear",
          lens_mm: 85,
          quality_mode: "standard",
          seed: 1337,
        },
      });
    });

    const patchCall = requests.find(
      (req) => req.method === "PATCH" && req.path === "/api/v1/shots/shot-1",
    );
    expect(patchCall?.body).toMatchObject({
      prompt: "Rain sweeps across wet neon cobblestones",
    });

    expect(await screen.findByText("Seed 1337")).toBeInTheDocument();
  });

  it("renders plain actionable CUDA_OOM ErrorBanner and hides traceback until Diagnostic Details is expanded", async () => {
    const { requests } = setupMockStudioServer({ failFirstRenderWithOom: true });
    const user = userEvent.setup();

    render(<App queryClient={queryClient} />);

    const renderButton = screen.getByRole("button", { name: /Render Take/i });
    await waitFor(() => {
      expect(renderButton).toBeEnabled();
    });

    await user.click(renderButton);

    const alertBanner = await screen.findByRole("alert");
    expect(within(alertBanner).getByText("CUDA_OOM")).toBeInTheDocument();
    expect(
      within(alertBanner).getByText("GPU ran out of memory. VRAM cache has been cleared."),
    ).toBeInTheDocument();
    expect(
      within(alertBanner).getByRole("button", { name: "Retry at 480p (Low-VRAM Tier)" }),
    ).toBeInTheDocument();

    expect(
      screen.queryByText(/Traceback \(most recent call last\)/i),
    ).not.toBeInTheDocument();
    expect(screen.queryByText(/RuntimeError: CUDA out of memory/i)).not.toBeInTheDocument();

    const detailsToggle = within(alertBanner).getByRole("button", {
      name: "Diagnostic Details",
    });
    expect(detailsToggle).toHaveAttribute("aria-expanded", "false");

    await user.click(detailsToggle);
    expect(detailsToggle).toHaveAttribute("aria-expanded", "true");
    expect(
      within(alertBanner).getByText(/Traceback \(most recent call last\)/i),
    ).toBeInTheDocument();
    expect(
      within(alertBanner).getByRole("button", { name: "Copy Diagnostic Details" }),
    ).toBeInTheDocument();

    await user.click(
      within(alertBanner).getByRole("button", { name: "Retry at 480p (Low-VRAM Tier)" }),
    );

    await waitFor(() => {
      const renderCalls = requests.filter(
        (req) => req.method === "POST" && req.path === "/api/v1/shots/shot-1/render",
      );
      expect(renderCalls).toHaveLength(2);
      expect(renderCalls[1]?.body).toMatchObject({
        tier_override: "tier_low_8g",
        params_override: {
          quality_mode: "fast_draft",
          simulate_oom: false,
        },
      });
    });
  });

  it("exposes accessible labels, button names, dialogs, workspace tabs, and live WS telemetry", async () => {
    setupMockStudioServer();
    const user = userEvent.setup();

    render(<App queryClient={queryClient} />);

    await waitFor(() => {
      expect(screen.getByLabelText("Active project")).toHaveValue("proj-1");
    });

    expect(screen.getByRole("textbox", { name: "Subject Motion" })).toBeInTheDocument();
    expect(screen.getByLabelText("Subject Motion", { selector: "textarea" })).toBeInTheDocument();
    expect(screen.getByLabelText("Motion Intensity")).toBeInTheDocument();
    expect(screen.getByLabelText("Speed Curve")).toBeInTheDocument();
    expect(screen.getByLabelText("Seed")).toBeInTheDocument();
    expect(screen.getByLabelText("Upload start frame image")).toBeInTheDocument();

    expect(screen.getByRole("button", { name: /New Project/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Randomize seed" })).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Toggle left shots and presets pane" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Toggle right shot inspector pane" }),
    ).toBeInTheDocument();

    const ws = MockWebSocket.instances[0];
    expect(ws).toBeDefined();
    act(() => {
      ws?.emitOpen();
      ws?.emitEnvelope({
        type: "engine.health",
        payload: {
          connected: true,
          vram_used_mb: 6144,
          vram_total_mb: 12288,
        },
      });
    });

    const hardwarePill = screen.getByRole("button", { name: /NVIDIA RTX 4070/i });
    expect(hardwarePill).toHaveTextContent("6.0 / 12.0 GB");

    await user.click(hardwarePill);
    const diagnosticsDialog = screen.getByRole("dialog", {
      name: "Hardware and engine diagnostics",
    });
    expect(
      within(diagnosticsDialog).getByRole("button", { name: /Flush VRAM Cache/i }),
    ).toBeInTheDocument();
    expect(
      within(diagnosticsDialog).getByRole("button", { name: /Restart Engine/i }),
    ).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(
      screen.queryByRole("dialog", { name: "Hardware and engine diagnostics" }),
    ).not.toBeInTheDocument();

    const workspaceTabs = screen.getByRole("tablist", { name: "Workspace views" });
    await user.click(within(workspaceTabs).getByRole("tab", { name: "Timeline" }));
    expect(screen.getByRole("heading", { name: "Rough-Cut Shot Assembly" })).toBeInTheDocument();

    await user.click(within(workspaceTabs).getByRole("tab", { name: "Models" }));
    expect(
      screen.getByRole("heading", { name: "Camera Preset Weight Readiness" }),
    ).toBeInTheDocument();
  });
});
