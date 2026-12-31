import {
  QueryClient,
  QueryClientProvider,
  notifyManager,
} from "@tanstack/react-query";
import {
  act,
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { RigSlateApiError } from "../api/client";
import { getFilmJob, planFilm } from "../api/filmsClient";
import { PromptToFilmModal } from "../components/director/PromptToFilmModal";
import { StudioTopBar } from "../components/layout/StudioTopBar";
import type {
  Asset,
  CameraPreset,
  FilmGenerateRequest,
  FilmJobOut,
  FilmPlanOut,
  HardwareTierId,
  PlannedShotBeat,
  Project,
  SystemStatus,
} from "../types/api";

interface RecordedHttpCall {
  method: string;
  path: string;
  body: unknown;
}

const PROJECT_ID = "proj-film-1";
const FILM_JOB_ID = "film-job-101";
const FINAL_EXPORT_URL = "/media/proj-film-1/exports/midnight_rain_pursuit.mp4";
const SINGLE_PROMPT =
  "A lone courier walks through rain-slicked Tokyo alleys at midnight, pauses as headlights sweep past, then sprints across an elevated bridge.";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
}

function renderWithQueryClient(ui: ReactElement, queryClient: QueryClient) {
  return render(
    <QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>,
  );
}

function makeProject(overrides: Partial<Project> = {}): Project {
  return {
    id: PROJECT_ID,
    name: "Midnight Rain Reel",
    slug: "midnight-rain-reel",
    root_dir: "D:/RigSlate/projects/midnight-rain-reel",
    default_aspect_ratio: "16:9",
    default_fps: 24,
    created_at: "2026-05-10T10:00:00Z",
    updated_at: "2026-05-10T10:00:00Z",
    ...overrides,
  };
}

function makeSystemStatus(
  tier: HardwareTierId = "tier_mid_12g",
  overrides: { tierOverridden?: boolean } = {},
): SystemStatus {
  const gpuByTier: Record<
    HardwareTierId,
    { name: string; vramMb: number }
  > = {
    tier_low_8g: { name: "NVIDIA GeForce RTX 3060 8GB", vramMb: 8192 },
    tier_mid_12g: { name: "NVIDIA GeForce RTX 4070", vramMb: 12288 },
    tier_std_16g: { name: "NVIDIA GeForce RTX 4080", vramMb: 16384 },
    tier_pro_24g: { name: "NVIDIA GeForce RTX 4090", vramMb: 24576 },
  };
  const gpu = gpuByTier[tier];

  return {
    version: "0.2.0",
    engine: {
      engine_id: "comfyui",
      connected: true,
      url: "http://127.0.0.1:8188",
      managed: true,
      vram_used_mb: 2048,
      vram_total_mb: gpu.vramMb,
      missing_nodes: [],
      allow_lan_engine: false,
    },
    hardware: {
      gpu_name: gpu.name,
      vram_total_mb: gpu.vramMb,
      vram_free_mb: gpu.vramMb - 2048,
      effective_vram_mb: Math.round(gpu.vramMb * 0.85),
      ram_total_gb: 32,
      disk_free_gb: 240.5,
      platform: "win32",
      detected_tier: tier,
      active_tier: tier,
      tier_overridden: overrides.tierOverridden ?? false,
      ffmpeg_available: true,
      ffprobe_available: true,
      below_minimum_vram: false,
      minimum_vram_warning: null,
    },
    projects_root: "D:/RigSlate/projects",
    models_dir: "D:/RigSlate/models",
    setup_completed: true,
  };
}

function makeCameraPresets(): CameraPreset[] {
  const baseLora = {
    model_id: "wan_cam_lora_v1",
    filename: "wan_cam_lora_v1.safetensors",
    download_url: "https://huggingface.co/example/wan_cam_lora_v1.safetensors",
    sha256: "a".repeat(64),
    default_strength: 0.85,
    min_strength: 0.3,
    max_strength: 1.3,
  };

  return [
    {
      schema_version: "1.0",
      id: "dolly_push_in",
      name: "Dolly Push-In",
      category: "push_pull",
      description: "Steady forward camera push toward subject.",
      preview_media: "/media/previews/dolly_push_in.mp4",
      engine_compat: ["wan22_i2v", "ltx_i2v"],
      control_mode: "camera_lora",
      lora: baseLora,
      prompt_directives: {
        prefix: "cinematic dolly push-in",
        suffix: "steady horizon",
      },
      defaults: { speed_curve: "ease_in_out", lens_mm: 35, duration_sec: 5 },
      trajectory_template: {},
      readiness: "ready",
      is_custom: false,
      author: null,
      license: "MIT",
    },
    {
      schema_version: "1.0",
      id: "truck_left",
      name: "Truck Left",
      category: "dolly_track",
      description: "Lateral camera tracking move to the left.",
      preview_media: "/media/previews/truck_left.mp4",
      engine_compat: ["wan22_i2v", "ltx_i2v"],
      control_mode: "camera_lora",
      lora: baseLora,
      prompt_directives: {
        prefix: "smooth lateral truck left",
        suffix: "parallax foreground",
      },
      defaults: { speed_curve: "linear", lens_mm: 35, duration_sec: 5 },
      trajectory_template: {},
      readiness: "ready",
      is_custom: false,
      author: null,
      license: "MIT",
    },
    {
      schema_version: "1.0",
      id: "crane_up_reveal",
      name: "Crane Up Reveal",
      category: "crane_aerial",
      description: "Rising crane ascent revealing urban skyline.",
      preview_media: "/media/previews/crane_up_reveal.mp4",
      engine_compat: ["wan22_i2v", "ltx_i2v"],
      control_mode: "camera_lora",
      lora: baseLora,
      prompt_directives: {
        prefix: "rising crane reveal",
        suffix: "expansive skyline",
      },
      defaults: { speed_curve: "ease_out", lens_mm: 24, duration_sec: 5 },
      trajectory_template: {},
      readiness: "ready",
      is_custom: false,
      author: null,
      license: "MIT",
    },
    {
      schema_version: "1.0",
      id: "handheld_doc",
      name: "Handheld Documentary",
      category: "handheld_rig",
      description: "Organic shoulder-mounted camera follow.",
      preview_media: "/media/previews/handheld_doc.mp4",
      engine_compat: ["wan22_i2v", "ltx_i2v"],
      control_mode: "camera_lora",
      lora: baseLora,
      prompt_directives: {
        prefix: "handheld documentary follow",
        suffix: "natural breathing motion",
      },
      defaults: { speed_curve: "linear", lens_mm: 50, duration_sec: 5 },
      trajectory_template: {},
      readiness: "ready",
      is_custom: false,
      author: null,
      license: "MIT",
    },
  ];
}

function makeCharacterRef(id: string, filename: string): Asset {
  return {
    id,
    project_id: PROJECT_ID,
    kind: "character_ref",
    rel_path: `assets/refs/${filename}`,
    sha256: "c".repeat(64),
    width: 768,
    height: 1024,
    duration_ms: null,
    fps: null,
    file_size_bytes: 245760,
    media_url: `/media/${PROJECT_ID}/assets/refs/${filename}`,
    created_at: "2026-05-10T09:00:00Z",
  };
}

function makePlannedShots(): PlannedShotBeat[] {
  return [
    {
      index: 0,
      title: "Shot 01 - Alley Establishing",
      beat_role: "establishing",
      prompt: "Wide shot of rain-soaked Tokyo alley at midnight with neon puddles.",
      negative_prompt: "anime, cartoon, cgi",
      preset_id: "dolly_push_in",
      duration_sec: 5,
      chain_from_previous: false,
      audio_prompt: "Steady rain on wet asphalt, distant neon buzz",
      estimated_seconds: 40,
    },
    {
      index: 1,
      title: "Shot 02 - Courier Entrance",
      beat_role: "introduction",
      prompt: "Medium tracking shot of the lone courier adjusting a wet jacket hood.",
      negative_prompt: "anime, cartoon, cgi",
      preset_id: "truck_left",
      duration_sec: 5,
      chain_from_previous: true,
      audio_prompt: "Footsteps splashing through shallow puddles",
      estimated_seconds: 40,
    },
    {
      index: 2,
      title: "Shot 03 - Headlight Sweep",
      beat_role: "escalation",
      prompt: "Close-up of the courier freezing as warm sodium headlights cross their face.",
      negative_prompt: "anime, cartoon, cgi",
      preset_id: "handheld_doc",
      duration_sec: 5,
      chain_from_previous: false,
      audio_prompt: "Approaching car engine rumble and tire hiss on wet road",
      estimated_seconds: 40,
    },
    {
      index: 3,
      title: "Shot 04 - Alleyway Sprint",
      beat_role: "action",
      prompt: "Courier breaks into a sprint past steaming street vents and shuttered stalls.",
      negative_prompt: "anime, cartoon, cgi",
      preset_id: "dolly_push_in",
      duration_sec: 5,
      chain_from_previous: true,
      audio_prompt: "Rapid running footsteps and heavy breathing in rain",
      estimated_seconds: 40,
    },
    {
      index: 4,
      title: "Shot 05 - Bridge Ascent",
      beat_role: "climax",
      prompt: "Courier climbs steel stairs onto an elevated pedestrian overpass in downpour.",
      negative_prompt: "anime, cartoon, cgi",
      preset_id: "truck_left",
      duration_sec: 5,
      chain_from_previous: true,
      audio_prompt: "Metal staircase clatter and wind gusts overhead",
      estimated_seconds: 40,
    },
    {
      index: 5,
      title: "Shot 06 - Skyline Horizon",
      beat_role: "resolution",
      prompt: "Crane reveal rising behind the courier overlooking the glowing Tokyo skyline.",
      negative_prompt: "anime, cartoon, cgi",
      preset_id: "crane_up_reveal",
      duration_sec: 5,
      chain_from_previous: false,
      audio_prompt: "City ambience, distant train horn, rainfall softening",
      estimated_seconds: 40,
    },
  ];
}

function makeFilmPlan(overrides: Partial<FilmPlanOut> = {}): FilmPlanOut {
  return {
    title: "Midnight Rain Pursuit",
    prompt: SINGLE_PROMPT,
    visual_style: "live_action_realism",
    target_duration_sec: 30,
    actual_duration_sec: 30,
    aspect_ratio: "16:9",
    output_resolution: "1080p",
    upscale_engine: "seedvr2_3b",
    audio_mode: "mmaudio",
    audio_crossfade_ms: 150,
    engine_backend: "wan22_i2v",
    tier_profile: "tier_mid_12g",
    estimated_total_seconds: 240,
    estimated_minutes_label: "~4 min",
    character_ref_asset_ids: [],
    shots: makePlannedShots(),
    ...overrides,
  };
}

function makeFilmJob(overrides: Partial<FilmJobOut> = {}): FilmJobOut {
  const plan = overrides.plan ?? makePlannedShots();
  return {
    id: FILM_JOB_ID,
    project_id: PROJECT_ID,
    title: "Midnight Rain Pursuit",
    prompt: SINGLE_PROMPT,
    visual_style: "live_action_realism",
    target_duration_sec: 30,
    aspect_ratio: "16:9",
    output_resolution: "1080p",
    upscale_engine: "seedvr2_3b",
    audio_mode: "mmaudio",
    audio_crossfade_ms: 150,
    engine_backend: "wan22_i2v",
    character_ref_asset_ids: [],
    plan,
    shot_ids: plan.map((_, idx) => `shot-film-${idx + 1}`),
    status: "running",
    current_shot_index: 2,
    completed_shots_count: 2,
    total_shots_count: plan.length,
    estimated_total_seconds: 240,
    final_export_asset_id: null,
    final_export_url: null,
    error_message: null,
    created_at: "2026-05-10T10:15:00Z",
    updated_at: "2026-05-10T10:16:00Z",
    completed_at: null,
    ...overrides,
  };
}

interface MockFilmServerOptions {
  initialFilms?: FilmJobOut[];
  planResponse?: FilmPlanOut;
  planErrorStatus?: number;
  planErrorBody?: Record<string, unknown>;
}

function setupMockFilmServer(options: MockFilmServerOptions = {}) {
  const calls: RecordedHttpCall[] = [];
  const filmsList: FilmJobOut[] = [...(options.initialFilms ?? [])];
  let currentJob: FilmJobOut | null = filmsList[0] ?? null;
  let nextPollCompleted = false;

  const setCompleteOnNextPoll = (value: boolean) => {
    nextPollCompleted = value;
  };

  const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
    const rawUrl =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.href
          : input.url;
    const url = new URL(rawUrl, "http://127.0.0.1:3000");
    const method = (init?.method ?? "GET").toUpperCase();
    const parsedBody =
      typeof init?.body === "string" && init.body.length > 0
        ? (JSON.parse(init.body) as unknown)
        : undefined;

    calls.push({ method, path: url.pathname, body: parsedBody });

    if (method === "GET" && url.pathname === `/api/v1/projects/${PROJECT_ID}/films`) {
      return jsonResponse(filmsList, 200);
    }

    if (
      method === "POST" &&
      url.pathname === `/api/v1/projects/${PROJECT_ID}/films/plan`
    ) {
      if (options.planErrorStatus && options.planErrorBody) {
        return jsonResponse(options.planErrorBody, options.planErrorStatus);
      }
      return jsonResponse(options.planResponse ?? makeFilmPlan(), 200);
    }

    if (
      method === "POST" &&
      url.pathname === `/api/v1/projects/${PROJECT_ID}/films/generate`
    ) {
      const request = parsedBody as FilmGenerateRequest;
      const submittedShots = request.shots ?? makePlannedShots();
      currentJob = makeFilmJob({
        title: request.title ?? "Midnight Rain Pursuit",
        prompt: request.prompt,
        visual_style: request.visual_style,
        target_duration_sec: request.target_duration_sec,
        aspect_ratio: request.aspect_ratio,
        output_resolution: request.output_resolution,
        upscale_engine: request.upscale_engine,
        audio_mode: request.audio_mode,
        audio_crossfade_ms: request.audio_crossfade_ms,
        engine_backend: request.engine_backend,
        character_ref_asset_ids: request.character_ref_asset_ids,
        plan: submittedShots,
        shot_ids: submittedShots.map((_, idx) => `shot-film-${idx + 1}`),
        status: "running",
        current_shot_index: 2,
        completed_shots_count: 2,
        total_shots_count: submittedShots.length,
      });
      return jsonResponse(currentJob, 200);
    }

    if (method === "GET" && url.pathname === `/api/v1/films/${FILM_JOB_ID}`) {
      if (!currentJob) {
        return jsonResponse(
          { error_code: "NOT_FOUND", message: "Film job not found." },
          404,
        );
      }
      if (nextPollCompleted) {
        currentJob = {
          ...currentJob,
          status: "completed",
          current_shot_index: currentJob.total_shots_count,
          completed_shots_count: currentJob.total_shots_count,
          final_export_asset_id: "asset-film-export-101",
          final_export_url: FINAL_EXPORT_URL,
          updated_at: "2026-05-10T10:20:00Z",
          completed_at: "2026-05-10T10:20:00Z",
        };
      }
      return jsonResponse(currentJob, 200);
    }

    if (
      method === "POST" &&
      url.pathname === `/api/v1/films/${FILM_JOB_ID}/cancel`
    ) {
      if (!currentJob) {
        return jsonResponse(
          { error_code: "NOT_FOUND", message: "Film job not found." },
          404,
        );
      }
      currentJob = {
        ...currentJob,
        status: "cancelled",
        updated_at: "2026-05-10T10:17:00Z",
      };
      return jsonResponse(currentJob, 200);
    }

    if (
      method === "POST" &&
      url.pathname === `/api/v1/films/${FILM_JOB_ID}/resume`
    ) {
      if (!currentJob) {
        return jsonResponse(
          { error_code: "NOT_FOUND", message: "Film job not found." },
          404,
        );
      }
      currentJob = {
        ...currentJob,
        status: "running",
        current_shot_index: 4,
        completed_shots_count: 4,
        updated_at: "2026-05-10T10:18:00Z",
      };
      return jsonResponse(currentJob, 200);
    }

    return jsonResponse(
      {
        error_code: "NOT_FOUND",
        message: `Unhandled route ${method} ${url.pathname}`,
      },
      404,
    );
  });

  vi.stubGlobal("fetch", fetchMock);
  return { calls, fetchMock, setCompleteOnNextPoll };
}

describe("Cycle 5 Prompt-to-Film Director UI Flow", () => {
  let consoleErrorSpy: ReturnType<typeof vi.spyOn>;
  let originalScrollToDescriptor: PropertyDescriptor | undefined;
  let activeQueryClients: QueryClient[] = [];

  function trackQueryClient(): QueryClient {
    const client = createTestQueryClient();
    activeQueryClients.push(client);
    return client;
  }

  beforeEach(() => {
    activeQueryClients = [];
    notifyManager.setNotifyFunction((callback) => {
      act(callback);
    });
    originalScrollToDescriptor = Object.getOwnPropertyDescriptor(
      HTMLElement.prototype,
      "scrollTo",
    );
    Object.defineProperty(HTMLElement.prototype, "scrollTo", {
      configurable: true,
      writable: true,
      value: vi.fn(),
    });
    consoleErrorSpy = vi.spyOn(console, "error");
  });

  afterEach(() => {
    try {
      cleanup();
      for (const client of activeQueryClients) {
        client.clear();
      }
      activeQueryClients = [];
      expect(consoleErrorSpy).not.toHaveBeenCalled();
    } finally {
      notifyManager.setNotifyFunction((callback) => {
        callback();
      });
      if (originalScrollToDescriptor) {
        Object.defineProperty(
          HTMLElement.prototype,
          "scrollTo",
          originalScrollToDescriptor,
        );
      } else {
        Reflect.deleteProperty(HTMLElement.prototype, "scrollTo");
      }
      consoleErrorSpy.mockRestore();
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
    }
  });

  describe("Step 1: Director Brief", () => {
    it("renders title, prompt, length presets, visual style, output resolutions, audio mode, and character references", () => {
      setupMockFilmServer();
      const queryClient = trackQueryClient();
      const refs = [
        makeCharacterRef("ref-courier", "lead_courier.png"),
        makeCharacterRef("ref-driver", "taxi_driver.jpg"),
      ];

      renderWithQueryClient(
        <PromptToFilmModal
          open={true}
          onClose={vi.fn()}
          projectId={PROJECT_ID}
          projectName="Midnight Rain Reel"
          presets={makeCameraPresets()}
          systemStatus={makeSystemStatus("tier_mid_12g")}
          characterRefs={refs}
          onUploadCharacterRef={vi.fn()}
        />,
        queryClient,
      );

      expect(
        screen.getByRole("dialog", { name: "Prompt-to-Film Director" }),
      ).toBeInTheDocument();

      expect(screen.getByTestId("director-title-input")).toBeInTheDocument();
      expect(screen.getByTestId("director-prompt-input")).toBeInTheDocument();

      expect(screen.getByTestId("director-length-10")).toHaveTextContent("10s");
      expect(screen.getByTestId("director-length-30")).toHaveTextContent("30s");
      expect(screen.getByTestId("director-length-60")).toHaveTextContent(
        "1 min",
      );
      expect(screen.getByTestId("director-length-180")).toHaveTextContent(
        "3 min",
      );

      const styleSelect = screen.getByTestId(
        "director-style-select",
      ) as HTMLSelectElement;
      expect(
        within(styleSelect)
          .getAllByRole("option")
          .map((opt) => opt.textContent),
      ).toEqual([
        "Live-Action Realism",
        "Anime / 2D",
        "3D CGI",
        "Cartoon / Stylized",
        "Custom / Raw",
      ]);

      expect(screen.getByTestId("director-resolution-480p")).toHaveTextContent(
        "480p",
      );
      expect(screen.getByTestId("director-resolution-720p")).toHaveTextContent(
        "720p",
      );
      expect(screen.getByTestId("director-resolution-1080p")).toHaveTextContent(
        "1080p",
      );
      expect(screen.getByTestId("director-resolution-2k")).toHaveTextContent(
        "2K",
      );

      const audioSelect = screen.getByTestId(
        "director-audio-select",
      ) as HTMLSelectElement;
      expect(
        within(audioSelect)
          .getAllByRole("option")
          .map((opt) => opt.textContent),
      ).toEqual(["MMAudio SFX", "LTX Native AV", "Off"]);

      const charRefSection = screen.getByRole("region", {
        name: "Character continuity references",
      });
      expect(within(charRefSection).getByText("lead_courier")).toBeInTheDocument();
      expect(within(charRefSection).getByText("taxi_driver")).toBeInTheDocument();
      expect(
        within(charRefSection).getByRole("button", { name: "Upload Portrait" }),
      ).toBeInTheDocument();

      expect(screen.getByTestId("director-plan-btn")).toBeDisabled();
    });

    it("disables 2K output resolution on tier_mid_12g and enables 2K with SeedVR2 7B on tier_pro_24g", async () => {
      const user = userEvent.setup();
      setupMockFilmServer();
      const queryClient = trackQueryClient();
      const presets = makeCameraPresets();

      const { rerender } = renderWithQueryClient(
        <PromptToFilmModal
          open={true}
          onClose={vi.fn()}
          projectId={PROJECT_ID}
          presets={presets}
          systemStatus={makeSystemStatus("tier_mid_12g")}
          characterRefs={[]}
          onUploadCharacterRef={vi.fn()}
        />,
        queryClient,
      );

      const twoKBtnMid = screen.getByTestId("director-resolution-2k");
      expect(twoKBtnMid).toBeDisabled();
      expect(twoKBtnMid).toHaveAttribute(
        "title",
        "2K requires 16 GB+ VRAM tier or Remote/Colab GPU",
      );

      const upscalerSelectMid = screen.getByLabelText(
        "Temporal Upscaler",
      ) as HTMLSelectElement;
      const seedvr7bOptionMid = within(upscalerSelectMid).getByRole("option", {
        name: /SeedVR2 7B Sharp FP8/i,
      }) as HTMLOptionElement;
      expect(seedvr7bOptionMid.disabled).toBe(true);

      rerender(
        <QueryClientProvider client={queryClient}>
          <PromptToFilmModal
            open={true}
            onClose={vi.fn()}
            projectId={PROJECT_ID}
            presets={presets}
            systemStatus={makeSystemStatus("tier_pro_24g")}
            characterRefs={[]}
            onUploadCharacterRef={vi.fn()}
          />
        </QueryClientProvider>,
      );

      const twoKBtnPro = screen.getByTestId("director-resolution-2k");
      expect(twoKBtnPro).toBeEnabled();

      await user.click(twoKBtnPro);
      expect(twoKBtnPro).toHaveAttribute("aria-pressed", "true");

      const upscalerSelectPro = screen.getByLabelText(
        "Temporal Upscaler",
      ) as HTMLSelectElement;
      expect(upscalerSelectPro.value).toBe("seedvr2_7b");
    });

    it("submits POST /api/v1/projects/{id}/films/plan with exact payload for 30s Live-Action Realism 1080p MMAudio SFX", async () => {
      const user = userEvent.setup();
      const { calls } = setupMockFilmServer();
      const queryClient = trackQueryClient();
      const refs = [makeCharacterRef("ref-courier", "lead_courier.png")];

      renderWithQueryClient(
        <PromptToFilmModal
          open={true}
          onClose={vi.fn()}
          projectId={PROJECT_ID}
          presets={makeCameraPresets()}
          systemStatus={makeSystemStatus("tier_mid_12g")}
          characterRefs={refs}
          onUploadCharacterRef={vi.fn()}
        />,
        queryClient,
      );

      await user.type(
        screen.getByTestId("director-title-input"),
        "Midnight Rain Pursuit",
      );
      await user.type(screen.getByTestId("director-prompt-input"), SINGLE_PROMPT);

      await user.click(screen.getByTestId("director-length-30"));
      await user.selectOptions(
        screen.getByTestId("director-style-select"),
        "live_action_realism",
      );
      await user.click(screen.getByTestId("director-resolution-1080p"));
      await user.selectOptions(
        screen.getByTestId("director-audio-select"),
        "mmaudio",
      );

      const charRefCheckbox = screen.getByRole("checkbox", {
        name: /lead_courier/i,
      });
      await user.click(charRefCheckbox);
      expect(charRefCheckbox).toBeChecked();

      const planBtn = screen.getByTestId("director-plan-btn");
      expect(planBtn).toBeEnabled();
      await user.click(planBtn);

      await waitFor(() => {
        const planCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === `/api/v1/projects/${PROJECT_ID}/films/plan`,
        );
        expect(planCall).toBeDefined();
        expect(planCall?.body).toEqual({
          title: "Midnight Rain Pursuit",
          prompt: SINGLE_PROMPT,
          visual_style: "live_action_realism",
          subtle_film_grain: false,
          target_duration_sec: 30,
          aspect_ratio: "16:9",
          output_resolution: "1080p",
          upscale_engine: "seedvr2_3b",
          audio_mode: "mmaudio",
          audio_crossfade_ms: 150,
          engine_backend: "wan22_i2v",
          character_ref_asset_ids: ["ref-courier"],
        });
      });

      expect(screen.getByTestId("director-eta-banner")).toBeInTheDocument();
    });

    it("enforces max 3 character references, handles portrait upload, and coordinates audio/engine options", async () => {
      const user = userEvent.setup();
      setupMockFilmServer();
      const queryClient = trackQueryClient();
      const refs = [
        makeCharacterRef("ref-1", "hero_a.png"),
        makeCharacterRef("ref-2", "hero_b.png"),
        makeCharacterRef("ref-3", "hero_c.png"),
        makeCharacterRef("ref-4", "hero_d.png"),
      ];
      const onUploadCharacterRef = vi.fn(async (file: File) =>
        makeCharacterRef("ref-uploaded", file.name),
      );

      renderWithQueryClient(
        <PromptToFilmModal
          open={true}
          onClose={vi.fn()}
          projectId={PROJECT_ID}
          presets={makeCameraPresets()}
          systemStatus={makeSystemStatus("tier_pro_24g")}
          characterRefs={refs}
          onUploadCharacterRef={onUploadCharacterRef}
        />,
        queryClient,
      );

      await user.click(screen.getByRole("checkbox", { name: /hero_a/i }));
      await user.click(screen.getByRole("checkbox", { name: /hero_b/i }));
      await user.click(screen.getByRole("checkbox", { name: /hero_c/i }));

      const fourthCheckbox = screen.getByRole("checkbox", { name: /hero_d/i });
      expect(fourthCheckbox).toBeDisabled();

      await user.selectOptions(
        screen.getByTestId("director-audio-select"),
        "ltx_native",
      );
      expect(
        (screen.getByTestId("director-engine-select") as HTMLSelectElement).value,
      ).toBe("ltx_i2v");

      await user.selectOptions(screen.getByTestId("director-audio-select"), "off");
      expect(screen.getByTestId("director-crossfade-select")).toBeDisabled();

      const fileInput = screen.getByLabelText(
        "Upload character continuity portrait",
      ) as HTMLInputElement;
      const portraitFile = new File(["portrait-bytes"], "new_actor.png", {
        type: "image/png",
      });
      await user.upload(fileInput, portraitFile);

      await waitFor(() => {
        expect(onUploadCharacterRef).toHaveBeenCalledWith(portraitFile);
      });
    });
  });

  describe("Step 2: Editable Storyboard and Honest ETA", () => {
    it("displays director-eta-banner, allows editing shot prompt, camera preset, and chaining toggles, and submits edited shots verbatim", async () => {
      const user = userEvent.setup();
      const { calls } = setupMockFilmServer();
      const queryClient = trackQueryClient();
      const initialPlan = makeFilmPlan();

      renderWithQueryClient(
        <PromptToFilmModal
          open={true}
          onClose={vi.fn()}
          projectId={PROJECT_ID}
          presets={makeCameraPresets()}
          systemStatus={makeSystemStatus("tier_mid_12g")}
          characterRefs={[]}
          onUploadCharacterRef={vi.fn()}
        />,
        queryClient,
      );

      await user.type(screen.getByTestId("director-prompt-input"), SINGLE_PROMPT);
      await user.click(screen.getByTestId("director-plan-btn"));

      const etaBanner = await screen.findByTestId("director-eta-banner");
      expect(etaBanner).toHaveTextContent("Midnight Rain Pursuit");
      expect(etaBanner).toHaveTextContent("6 shots / 30s");
      expect(etaBanner).toHaveTextContent("Mid VRAM (12 GB)");
      expect(etaBanner).toHaveTextContent("~4 min");
      expect(etaBanner).toHaveTextContent("1080p (SeedVR2 3B)");
      expect(etaBanner).toHaveTextContent(
        "MMAudio SFX / 150ms crossfade / -18 LUFS",
      );

      const card0 = screen.getByTestId("director-shot-card-0");
      const card1 = screen.getByTestId("director-shot-card-1");
      const card2 = screen.getByTestId("director-shot-card-2");
      expect(card0).toHaveTextContent("Opening Establishing Frame");
      expect(card1).toBeInTheDocument();
      expect(card2).toBeInTheDocument();

      // Edit shot 1 prompt, switch camera preset, and toggle Chain -> Fresh Cut
      const shot1Prompt = screen.getByTestId("director-shot-prompt-1");
      await user.clear(shot1Prompt);
      const editedShot1Prompt =
        "Low-angle Steadicam following the courier under flickering kanji signage.";
      await user.type(shot1Prompt, editedShot1Prompt);

      const shot1Preset = screen.getByTestId("director-shot-preset-1");
      await user.selectOptions(shot1Preset, "crane_up_reveal");
      expect((shot1Preset as HTMLSelectElement).value).toBe("crane_up_reveal");

      const shot1ChainBtn = screen.getByTestId("director-shot-chain-1");
      const shot1FreshBtn = screen.getByTestId("director-shot-fresh-1");
      expect(shot1ChainBtn).toHaveTextContent("Chain from Last Frame (CIELAB)");
      expect(shot1FreshBtn).toHaveTextContent("Fresh Cut + Character Ref");
      expect(shot1ChainBtn).toHaveAttribute("aria-pressed", "true");
      expect(shot1FreshBtn).toHaveAttribute("aria-pressed", "false");

      await user.click(shot1FreshBtn);
      expect(shot1FreshBtn).toHaveAttribute("aria-pressed", "true");
      expect(shot1ChainBtn).toHaveAttribute("aria-pressed", "false");

      // Toggle shot 2 in the opposite direction: Fresh Cut -> Chain from Last Frame (CIELAB)
      const shot2ChainBtn = screen.getByTestId("director-shot-chain-2");
      const shot2FreshBtn = screen.getByTestId("director-shot-fresh-2");
      expect(shot2FreshBtn).toHaveAttribute("aria-pressed", "true");
      expect(shot2ChainBtn).toHaveAttribute("aria-pressed", "false");

      await user.click(shot2ChainBtn);
      expect(shot2ChainBtn).toHaveAttribute("aria-pressed", "true");
      expect(shot2FreshBtn).toHaveAttribute("aria-pressed", "false");

      const generateBtn = screen.getByTestId("director-generate-btn");
      expect(generateBtn).toHaveTextContent("Generate Full Film");
      await user.click(generateBtn);

      const expectedShots: PlannedShotBeat[] = initialPlan.shots.map(
        (shot, index) => {
          if (index === 1) {
            return {
              ...shot,
              prompt: editedShot1Prompt,
              preset_id: "crane_up_reveal",
              chain_from_previous: false,
            };
          }
          if (index === 2) {
            return {
              ...shot,
              chain_from_previous: true,
            };
          }
          return { ...shot };
        },
      );

      await waitFor(() => {
        const generateCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === `/api/v1/projects/${PROJECT_ID}/films/generate`,
        );
        expect(generateCall).toBeDefined();
        expect(generateCall?.body).toEqual({
          title: "Midnight Rain Pursuit",
          prompt: SINGLE_PROMPT,
          visual_style: "live_action_realism",
          subtle_film_grain: false,
          target_duration_sec: 30,
          aspect_ratio: "16:9",
          output_resolution: "1080p",
          upscale_engine: "seedvr2_3b",
          audio_mode: "mmaudio",
          audio_crossfade_ms: 150,
          engine_backend: "wan22_i2v",
          character_ref_asset_ids: [],
          shots: expectedShots,
        });
      });
    });

    it("supports adding and removing shot beats and updates storyboard totals before generation", async () => {
      const user = userEvent.setup();
      const { calls } = setupMockFilmServer();
      const queryClient = trackQueryClient();

      renderWithQueryClient(
        <PromptToFilmModal
          open={true}
          onClose={vi.fn()}
          projectId={PROJECT_ID}
          presets={makeCameraPresets()}
          systemStatus={makeSystemStatus("tier_mid_12g")}
          characterRefs={[]}
          onUploadCharacterRef={vi.fn()}
        />,
        queryClient,
      );

      await user.type(screen.getByTestId("director-prompt-input"), SINGLE_PROMPT);
      await user.click(screen.getByTestId("director-plan-btn"));

      const etaBanner = await screen.findByTestId("director-eta-banner");
      expect(etaBanner).toHaveTextContent("6 shots / 30s");

      await user.click(screen.getByTestId("director-add-shot-btn"));
      expect(screen.getByTestId("director-shot-card-6")).toBeInTheDocument();
      expect(etaBanner).toHaveTextContent("7 shots / 35s");

      await user.click(screen.getByRole("button", { name: "Remove shot 6" }));
      expect(screen.queryByTestId("director-shot-card-6")).not.toBeInTheDocument();
      expect(etaBanner).toHaveTextContent("6 shots / 30s");

      await user.click(screen.getByTestId("director-generate-btn"));

      await waitFor(() => {
        const generateCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === `/api/v1/projects/${PROJECT_ID}/films/generate`,
        );
        expect(generateCall).toBeDefined();
        const submitted = generateCall?.body as FilmGenerateRequest;
        expect(submitted.shots).toHaveLength(6);
        expect(submitted.shots?.map((s) => s.index)).toEqual([0, 1, 2, 3, 4, 5]);
        expect(submitted.shots?.[5]?.beat_role).toBe("continuation");
      });
    });
  });

  describe("Step 3: Live Progress, Cancel/Resume, and Final Film Player", () => {
    it("displays live shot progress, handles cancel and resume endpoints, and renders inline final video player with download link upon completion", async () => {
      const user = userEvent.setup();
      const { calls, setCompleteOnNextPoll } = setupMockFilmServer();
      const queryClient = trackQueryClient();
      const onFilmActivity = vi.fn<
        (event: "started" | "completed" | "resumed", job: FilmJobOut) => void
      >();
      const onOpenShotsInStudio = vi.fn<(job: FilmJobOut) => void>();

      renderWithQueryClient(
        <PromptToFilmModal
          open={true}
          onClose={vi.fn()}
          projectId={PROJECT_ID}
          presets={makeCameraPresets()}
          systemStatus={makeSystemStatus("tier_mid_12g")}
          characterRefs={[]}
          onUploadCharacterRef={vi.fn()}
          onFilmActivity={onFilmActivity}
          onOpenShotsInStudio={onOpenShotsInStudio}
        />,
        queryClient,
      );

      await user.type(screen.getByTestId("director-prompt-input"), SINGLE_PROMPT);
      await user.click(screen.getByTestId("director-plan-btn"));
      await screen.findByTestId("director-eta-banner");
      await user.click(screen.getByTestId("director-generate-btn"));

      // Live progress view
      const stageBadge = await screen.findByTestId("director-stage-badge");
      expect(stageBadge).toHaveTextContent("Rendering Shot 3 of 6");
      expect(screen.getByText(/2 \/ 6 shots completed/i)).toBeInTheDocument();

      const progressBar = screen.getByRole("progressbar", {
        name: "Film generation progress",
      });
      expect(progressBar).toHaveAttribute("aria-valuenow", "2");
      expect(progressBar).toHaveAttribute("aria-valuemax", "6");

      expect(onFilmActivity).toHaveBeenCalledWith(
        "started",
        expect.objectContaining({ id: FILM_JOB_ID, status: "running" }),
      );

      // Cancel running film job
      const cancelBtn = screen.getByTestId("director-cancel-btn");
      expect(cancelBtn).toHaveTextContent("Cancel Film");
      expect(screen.queryByTestId("director-resume-btn")).not.toBeInTheDocument();

      await user.click(cancelBtn);

      await waitFor(() => {
        expect(
          calls.some(
            (call) =>
              call.method === "POST" &&
              call.path === `/api/v1/films/${FILM_JOB_ID}/cancel`,
          ),
        ).toBe(true);
      });

      expect(screen.getByTestId("director-stage-badge")).toHaveTextContent(
        "Cancelled",
      );
      expect(screen.queryByTestId("director-cancel-btn")).not.toBeInTheDocument();

      const resumeBtn = screen.getByTestId("director-resume-btn");
      expect(resumeBtn).toHaveTextContent("Resume Film");

      // Resume cancelled film job
      await user.click(resumeBtn);

      await waitFor(() => {
        expect(
          calls.some(
            (call) =>
              call.method === "POST" &&
              call.path === `/api/v1/films/${FILM_JOB_ID}/resume`,
          ),
        ).toBe(true);
      });

      expect(screen.getByTestId("director-stage-badge")).toHaveTextContent(
        "Rendering Shot 5 of 6",
      );
      expect(screen.getByText(/4 \/ 6 shots completed/i)).toBeInTheDocument();
      expect(screen.getByTestId("director-cancel-btn")).toBeInTheDocument();
      expect(onFilmActivity).toHaveBeenCalledWith(
        "resumed",
        expect.objectContaining({ id: FILM_JOB_ID, status: "running" }),
      );

      // Advance backend job to completed so the next live poll transitions to player
      setCompleteOnNextPoll(true);

      const finalVideo = (await screen.findByTestId(
        "director-final-video",
        {},
        { timeout: 4500 },
      )) as HTMLVideoElement;
      expect(finalVideo.tagName).toBe("VIDEO");
      expect(finalVideo).toHaveAttribute("src", FINAL_EXPORT_URL);
      expect(finalVideo).toHaveAttribute("controls");

      expect(screen.getByTestId("director-stage-badge")).toHaveTextContent(
        "Completed",
      );
      expect(screen.getByText(/6 \/ 6 shots completed/i)).toBeInTheDocument();

      const downloadLink = screen.getByTestId("director-download-link");
      expect(downloadLink).toHaveTextContent("Download Final Film MP4");
      expect(downloadLink).toHaveAttribute("href", FINAL_EXPORT_URL);
      expect(downloadLink).toHaveAttribute(
        "download",
        "midnight_rain_pursuit.mp4",
      );

      expect(onFilmActivity).toHaveBeenCalledWith(
        "completed",
        expect.objectContaining({
          id: FILM_JOB_ID,
          status: "completed",
          final_export_url: FINAL_EXPORT_URL,
        }),
      );

      await user.click(screen.getByTestId("director-open-studio-btn"));
      expect(onOpenShotsInStudio).toHaveBeenCalledWith(
        expect.objectContaining({
          id: FILM_JOB_ID,
          status: "completed",
          final_export_url: FINAL_EXPORT_URL,
        }),
      );
    });

    it("opens completed films from Project Film History and displays server errors cleanly on plan failure", async () => {
      const user = userEvent.setup();
      const completedFilm = makeFilmJob({
        id: FILM_JOB_ID,
        title: "Harbour Dawn Sequence",
        status: "completed",
        completed_shots_count: 6,
        total_shots_count: 6,
        final_export_asset_id: "asset-film-export-101",
        final_export_url: FINAL_EXPORT_URL,
        completed_at: "2026-05-10T10:20:00Z",
      });

      setupMockFilmServer({
        initialFilms: [completedFilm],
        planErrorStatus: 422,
        planErrorBody: {
          error_code: "INVALID_DURATION",
          message: "Target duration exceeds active tier limit.",
          primary_action: "Check Input Values",
        },
      });
      const queryClient = trackQueryClient();

      renderWithQueryClient(
        <PromptToFilmModal
          open={true}
          onClose={vi.fn()}
          projectId={PROJECT_ID}
          presets={makeCameraPresets()}
          systemStatus={makeSystemStatus("tier_mid_12g")}
          characterRefs={[]}
          onUploadCharacterRef={vi.fn()}
        />,
        queryClient,
      );

      // Verify structured error banner stays on Step 1 when /films/plan fails
      await user.type(screen.getByTestId("director-prompt-input"), SINGLE_PROMPT);
      await user.click(screen.getByTestId("director-plan-btn"));

      expect(
        await screen.findByText("Target duration exceeds active tier limit."),
      ).toBeInTheDocument();
      expect(
        screen.queryByTestId("director-eta-banner"),
      ).not.toBeInTheDocument();

      // Verify Project Film History strip opens completed film directly into the video player
      const historyRegion = await screen.findByRole("region", {
        name: "Recent film productions",
      });
      expect(
        within(historyRegion).getByText("Harbour Dawn Sequence"),
      ).toBeInTheDocument();

      await user.click(within(historyRegion).getByRole("button", { name: "Watch" }));

      const video = await screen.findByTestId("director-final-video");
      expect(video).toHaveAttribute("src", FINAL_EXPORT_URL);
      expect(screen.getByTestId("director-download-link")).toHaveAttribute(
        "download",
        "harbour_dawn_sequence.mp4",
      );
    });
  });

  describe("Top Bar Trigger (StudioTopBar)", () => {
    it("renders topbar-prompt-to-film-btn enabled when a project is active and invokes onOpenPromptToFilm", async () => {
      const user = userEvent.setup();
      const onOpenPromptToFilm = vi.fn();

      render(
        <StudioTopBar
          projects={[makeProject()]}
          activeProjectId={PROJECT_ID}
          onSelectProject={vi.fn()}
          onCreateProject={vi.fn()}
          activeTab="studio"
          onSelectTab={vi.fn()}
          leftPaneOpen={true}
          rightPaneOpen={true}
          onToggleLeftPane={vi.fn()}
          onToggleRightPane={vi.fn()}
          systemStatus={makeSystemStatus("tier_mid_12g")}
          onChangeTierOverride={vi.fn()}
          onFlushVram={vi.fn()}
          onRestartEngine={vi.fn()}
          onOpenSetupWizard={vi.fn()}
          onOpenPromptToFilm={onOpenPromptToFilm}
        />,
      );

      const triggerBtn = screen.getByTestId("topbar-prompt-to-film-btn");
      expect(triggerBtn).toBeEnabled();
      expect(triggerBtn).toHaveTextContent("Prompt-to-Film");
      expect(triggerBtn).toHaveAttribute(
        "title",
        "Plan and render a multi-shot film from a single prompt",
      );

      await user.click(triggerBtn);
      expect(onOpenPromptToFilm).toHaveBeenCalledTimes(1);
    });

    it("disables topbar-prompt-to-film-btn when no project is active", async () => {
      const user = userEvent.setup();
      const onOpenPromptToFilm = vi.fn();

      render(
        <StudioTopBar
          projects={[]}
          activeProjectId={null}
          onSelectProject={vi.fn()}
          onCreateProject={vi.fn()}
          activeTab="studio"
          onSelectTab={vi.fn()}
          leftPaneOpen={true}
          rightPaneOpen={true}
          onToggleLeftPane={vi.fn()}
          onToggleRightPane={vi.fn()}
          systemStatus={makeSystemStatus("tier_mid_12g")}
          onChangeTierOverride={vi.fn()}
          onFlushVram={vi.fn()}
          onRestartEngine={vi.fn()}
          onOpenSetupWizard={vi.fn()}
          onOpenPromptToFilm={onOpenPromptToFilm}
        />,
      );

      const triggerBtn = screen.getByTestId("topbar-prompt-to-film-btn");
      expect(triggerBtn).toBeDisabled();
      expect(triggerBtn).toHaveAttribute(
        "title",
        "Select or create a project to use Prompt-to-Film",
      );

      await user.click(triggerBtn);
      expect(onOpenPromptToFilm).not.toHaveBeenCalled();
    });
  });

  describe("filmsClient response validation", () => {
    it("rejects malformed film plan and film job payloads with INVALID_RESPONSE", async () => {
      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(
          jsonResponse({
            ...makeFilmPlan(),
            visual_style: "unsupported_style",
          }),
        )
        .mockResolvedValueOnce(
          jsonResponse({
            ...makeFilmJob(),
            status: "unknown_status",
          }),
        );
      vi.stubGlobal("fetch", fetchMock);

      await expect(
        planFilm(PROJECT_ID, {
          prompt: SINGLE_PROMPT,
          visual_style: "live_action_realism",
          target_duration_sec: 30,
          aspect_ratio: "16:9",
          output_resolution: "1080p",
          upscale_engine: "seedvr2_3b",
          audio_mode: "mmaudio",
          audio_crossfade_ms: 150,
          engine_backend: "wan22_i2v",
          character_ref_asset_ids: [],
        }),
      ).rejects.toSatisfy(
        (error: unknown) =>
          error instanceof RigSlateApiError &&
          error.errorCode === "INVALID_RESPONSE",
      );

      await expect(getFilmJob(FILM_JOB_ID)).rejects.toSatisfy(
        (error: unknown) =>
          error instanceof RigSlateApiError &&
          error.errorCode === "INVALID_RESPONSE",
      );
    });
  });
});
