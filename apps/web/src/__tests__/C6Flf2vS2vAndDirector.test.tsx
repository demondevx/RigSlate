import {
  QueryClient,
  QueryClientProvider,
  notifyManager,
} from "@tanstack/react-query";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { type ReactElement, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  RigSlateApiError,
  createShot,
  listShots,
  updateShot,
} from "../api/client";
import {
  generateFilm,
  getFilmJob,
  planFilm,
} from "../api/filmsClient";
import {
  extendTake,
  getProjectTimeline,
} from "../api/studioFeaturesClient";
import { PromptToFilmModal } from "../components/director/PromptToFilmModal";
import {
  ShotInspector,
  type ShotInspectorProps,
} from "../components/inspector/ShotInspector";
import { StageViewport } from "../components/stage/StageViewport";
import type {
  Asset,
  CameraPreset,
  FilmGenerateRequest,
  FilmJobOut,
  FilmPlanOut,
  FilmPlanRequest,
  HardwareTierId,
  PlannedShotBeat,
  Shot,
  ShotParams,
  SystemStatus,
  Take,
  TimelineState,
  VoiceoverSynthesizeResponse,
} from "../types/api";

interface RecordedHttpCall {
  method: string;
  path: string;
  body: unknown;
}

const PROJECT_ID = "proj-c6-m4";
const FILM_JOB_ID = "film-job-c6-m4";
const SINGLE_PROMPT =
  "A lone navigator steps onto a rain-slicked harbor pier at dawn as lighthouse beams sweep through coastal fog.";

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

function makeAsset(overrides: Partial<Asset> = {}): Asset {
  return {
    id: "asset-sf-1",
    project_id: PROJECT_ID,
    kind: "start_frame",
    rel_path: "frames/start_frame_a.png",
    sha256: "a".repeat(64),
    width: 1280,
    height: 720,
    duration_ms: null,
    fps: null,
    file_size_bytes: 512_000,
    media_url: `/media/${PROJECT_ID}/frames/start_frame_a.png`,
    created_at: "2026-06-22T10:00:00Z",
    ...overrides,
  };
}

function makeEndFrameAsset(overrides: Partial<Asset> = {}): Asset {
  return makeAsset({
    id: "asset-ef-1",
    kind: "start_frame",
    rel_path: "frames/harbour_end_b.png",
    width: 1280,
    height: 720,
    media_url: `/media/${PROJECT_ID}/frames/harbour_end_b.png`,
    ...overrides,
  });
}

function makeVoiceoverAsset(overrides: Partial<Asset> = {}): Asset {
  return makeAsset({
    id: "asset-vo-1",
    kind: "voiceover",
    rel_path: "audio/vo_harbour_line.wav",
    width: null,
    height: null,
    duration_ms: 4200,
    fps: null,
    file_size_bytes: 196_000,
    media_url: `/media/${PROJECT_ID}/audio/vo_harbour_line.wav`,
    ...overrides,
  });
}

function makeMusicAsset(overrides: Partial<Asset> = {}): Asset {
  return makeAsset({
    id: "asset-music-1",
    kind: "music",
    rel_path: "audio/harbour_score.wav",
    width: null,
    height: null,
    duration_ms: 15000,
    fps: null,
    file_size_bytes: 640_000,
    media_url: `/media/${PROJECT_ID}/audio/harbour_score.wav`,
    ...overrides,
  });
}

function makeShotParams(overrides: Partial<ShotParams> = {}): ShotParams {
  return {
    motion_intensity: 0.85,
    speed_curve: "ease_in_out",
    lens_mm: 35,
    duration_sec: 5,
    quality_mode: "standard",
    aspect_ratio: "16:9",
    fps: 16,
    seed: null,
    engine_backend: "wan22_i2v",
    audio_mode: "mmaudio",
    audio_prompt: "Rain on weathered dock planks",
    auto_extend_count: 0,
    enable_audio: true,
    upscale_2x: false,
    interpolate_fps: 0,
    crop_box: null,
    camera_trajectory: null,
    source_video_asset_id: null,
    dialogue_audio_asset_id: null,
    character_ref_asset_ids: [],
    simulate_oom: false,
    ...overrides,
  };
}

function makeShot(overrides: Partial<Shot> = {}): Shot {
  return {
    id: "shot-c6-1",
    project_id: PROJECT_ID,
    title: "Shot 01 - Dockside Dialogue",
    sort_order: 0,
    start_frame_asset_id: "asset-sf-1",
    end_frame_asset_id: null,
    hero_take_id: null,
    parent_shot_id: null,
    parent_take_id: null,
    prompt: "Slow dolly push-in on the navigator speaking near the fog-draped pier",
    negative_prompt: "",
    preset_id: "dolly_push_in",
    params: makeShotParams(),
    created_at: "2026-06-22T10:00:00Z",
    updated_at: "2026-06-22T10:00:00Z",
    ...overrides,
  };
}

function makeTake(overrides: Partial<Take> = {}): Take {
  return {
    id: "take-c6-1",
    shot_id: "shot-c6-1",
    project_id: PROJECT_ID,
    asset_id: "asset-take-1",
    media_url: `/media/${PROJECT_ID}/takes/take-c6-1.mp4`,
    thumbnail_rel_path: "takes/take-c6-1.jpg",
    thumbnail_url: `/media/${PROJECT_ID}/takes/take-c6-1.jpg`,
    status: "completed",
    tier_profile: "tier_std_16g",
    engine_id: "comfyui",
    seed: 44219,
    workflow_hash: "b".repeat(64),
    resolved_params: {
      duration_sec: 5,
      fps: 16,
      audio_mode: "mmaudio",
      has_audio: true,
    },
    error_code: null,
    error_message: null,
    suggested_fallback: null,
    peak_vram_mb: 11_400,
    render_duration_ms: 26_200,
    has_audio: true,
    audio_mean_volume_db: -18.2,
    chain_group_id: null,
    chain_index: 0,
    created_at: "2026-06-22T10:05:00Z",
    started_at: "2026-06-22T10:05:02Z",
    completed_at: "2026-06-22T10:05:28Z",
    ...overrides,
  };
}

function makePreset(overrides: Partial<CameraPreset> = {}): CameraPreset {
  return {
    schema_version: "1.0",
    id: "dolly_push_in",
    name: "Dolly Push-In",
    category: "push_pull",
    description: "Steady forward camera push toward subject.",
    preview_media: "/media/previews/dolly_push_in.mp4",
    engine_compat: ["wan22_i2v", "ltx_i2v"],
    control_mode: "camera_lora",
    lora: {
      model_id: "wan_cam_dolly_in_v1",
      filename: "wan_cam_dolly_in_v1.safetensors",
      download_url: "https://huggingface.co/example/wan_cam_dolly_in_v1.safetensors",
      sha256: "c".repeat(64),
      default_strength: 0.85,
      min_strength: 0.3,
      max_strength: 1.3,
    },
    prompt_directives: {
      prefix: "cinematic dolly push-in",
      suffix: "steady rail movement",
    },
    defaults: {
      speed_curve: "ease_in_out",
      lens_mm: 35,
      duration_sec: 5,
    },
    trajectory_template: {},
    readiness: "ready",
    is_custom: false,
    author: null,
    license: "MIT",
    ...overrides,
  };
}

function makeSystemStatus(tier: HardwareTierId = "tier_std_16g"): SystemStatus {
  const gpuByTier: Record<HardwareTierId, { name: string; vramMb: number }> = {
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
      disk_free_gb: 240.0,
      platform: "win32",
      detected_tier: tier,
      active_tier: tier,
      tier_overridden: false,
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

function makePlannedShots(): PlannedShotBeat[] {
  return [
    {
      index: 0,
      title: "Shot 01 - Pier Establishing",
      beat_role: "establishing",
      prompt: "Wide crane shot descending toward a rain-slicked harbor pier at dawn.",
      negative_prompt: "anime, cartoon, cgi",
      preset_id: "dolly_push_in",
      duration_sec: 5,
      chain_from_previous: false,
      audio_prompt: "Harbor waves against pilings, distant foghorn",
      estimated_seconds: 35,
    },
    {
      index: 1,
      title: "Shot 02 - Lighthouse Horizon",
      beat_role: "resolution",
      prompt: "Medium push-in as the navigator watches the lighthouse beam sweep through fog.",
      negative_prompt: "anime, cartoon, cgi",
      preset_id: "dolly_push_in",
      duration_sec: 5,
      chain_from_previous: true,
      audio_prompt: "Soft coastal breeze and steady rainfall",
      estimated_seconds: 35,
    },
  ];
}

function makeFilmPlan(overrides: Partial<FilmPlanOut> = {}): FilmPlanOut {
  return {
    title: "Harbour Dawn",
    prompt: SINGLE_PROMPT,
    visual_style: "live_action_realism",
    target_duration_sec: 30,
    actual_duration_sec: 10,
    aspect_ratio: "16:9",
    output_resolution: "1080p",
    upscale_engine: "seedvr2_3b",
    audio_mode: "mmaudio",
    audio_crossfade_ms: 150,
    engine_backend: "wan22_i2v",
    tier_profile: "tier_std_16g",
    estimated_total_seconds: 70,
    estimated_minutes_label: "~1 min",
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
    title: "Harbour Dawn",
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
    current_shot_index: 0,
    completed_shots_count: 1,
    total_shots_count: plan.length,
    estimated_total_seconds: 70,
    final_export_asset_id: null,
    final_export_url: null,
    error_message: null,
    created_at: "2026-06-22T10:15:00Z",
    updated_at: "2026-06-22T10:16:00Z",
    completed_at: null,
    ...overrides,
  };
}

function makeInspectorProps(
  overrides: Partial<ShotInspectorProps> = {},
): ShotInspectorProps {
  const shot = overrides.shot === undefined ? makeShot() : overrides.shot;
  const params = overrides.params ?? shot?.params ?? makeShotParams();
  return {
    shot,
    preset: makePreset(),
    hasStartFrame: true,
    isRendering: false,
    isSaving: false,
    prompt: shot?.prompt ?? "",
    negativePrompt: shot?.negative_prompt ?? "",
    params,
    seedLocked: false,
    onPromptChange: vi.fn(),
    onNegativePromptChange: vi.fn(),
    onParamsChange: vi.fn(),
    onToggleSeedLock: vi.fn(),
    onRandomizeSeed: vi.fn(),
    onOpenPresets: vi.fn(),
    onRender: vi.fn(),
    onRerollAndRender: vi.fn(),
    onDuplicateShot: vi.fn(),
    onDownloadLoraAndRender: vi.fn(),
    activeTierId: "tier_std_16g",
    projectId: PROJECT_ID,
    ...overrides,
  };
}

interface StatefulInspectorHarnessProps {
  initialParams?: Partial<ShotParams>;
  hasStartFrame?: boolean;
  audioAssets?: readonly Asset[];
  onParamsChangeSpy?: (patch: Partial<ShotParams>) => void;
  onRenderSpy?: () => void;
  onUploadDialogueAudioSpy?: (file: File) => void;
  onVoiceoverSynthesizedSpy?: (asset: Asset) => void;
}

function StatefulShotInspectorHarness({
  initialParams,
  hasStartFrame = true,
  audioAssets = [],
  onParamsChangeSpy,
  onRenderSpy,
  onUploadDialogueAudioSpy,
  onVoiceoverSynthesizedSpy,
}: StatefulInspectorHarnessProps) {
  const [params, setParams] = useState<ShotParams>(() =>
    makeShotParams(initialParams),
  );
  const shot = makeShot({ params });

  const handleParamsChange = (patch: Partial<ShotParams>) => {
    onParamsChangeSpy?.(patch);
    setParams((prev) => ({ ...prev, ...patch }));
  };

  return (
    <ShotInspector
      {...makeInspectorProps({
        shot,
        params,
        hasStartFrame,
        audioAssets,
        onParamsChange: handleParamsChange,
        onRender: onRenderSpy ?? vi.fn(),
        onUploadDialogueAudio: onUploadDialogueAudioSpy,
        onVoiceoverSynthesized: onVoiceoverSynthesizedSpy,
      })}
    />
  );
}

function setupMockDirectorServer() {
  const calls: RecordedHttpCall[] = [];
  let currentJob: FilmJobOut | null = null;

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
      return jsonResponse([], 200);
    }

    if (
      method === "POST" &&
      url.pathname === `/api/v1/projects/${PROJECT_ID}/films/plan`
    ) {
      const req = parsedBody as FilmPlanRequest;
      const planOut: FilmPlanOut = makeFilmPlan({
        title: req.title ?? "Harbour Dawn",
        prompt: req.prompt,
        visual_style: req.visual_style,
        target_duration_sec: req.target_duration_sec,
        aspect_ratio: req.aspect_ratio,
        output_resolution: req.output_resolution,
        upscale_engine: req.upscale_engine,
        audio_mode: req.audio_mode,
        audio_crossfade_ms: req.audio_crossfade_ms,
        engine_backend: req.engine_backend,
        character_ref_asset_ids: req.character_ref_asset_ids,
        voiceover_script: req.voiceover_script,
        voice_id: req.voice_id,
        music_prompt: req.music_prompt,
        lut_preset: req.lut_preset,
        subtitle_mode: req.subtitle_mode,
        delivery_aspect: req.delivery_aspect,
      });
      return jsonResponse(planOut, 200);
    }

    if (
      method === "POST" &&
      url.pathname === `/api/v1/projects/${PROJECT_ID}/films/generate`
    ) {
      const req = parsedBody as FilmGenerateRequest;
      const submittedShots = req.shots ?? makePlannedShots();
      currentJob = makeFilmJob({
        title: req.title ?? "Harbour Dawn",
        prompt: req.prompt,
        visual_style: req.visual_style,
        target_duration_sec: req.target_duration_sec,
        aspect_ratio: req.aspect_ratio,
        output_resolution: req.output_resolution,
        upscale_engine: req.upscale_engine,
        audio_mode: req.audio_mode,
        audio_crossfade_ms: req.audio_crossfade_ms,
        engine_backend: req.engine_backend,
        character_ref_asset_ids: req.character_ref_asset_ids,
        plan: submittedShots,
        shot_ids: submittedShots.map((_, idx) => `shot-film-${idx + 1}`),
        total_shots_count: submittedShots.length,
        status: "running",
        voiceover_script: req.voiceover_script,
        voice_id: req.voice_id,
        music_prompt: req.music_prompt,
        lut_preset: req.lut_preset,
        subtitle_mode: req.subtitle_mode,
        delivery_aspect: req.delivery_aspect,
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
  return { calls, fetchMock };
}

describe("C6-M4 FLF2V, Wan 2.2 S2V Lip-Sync, and Director Finishing Suite", () => {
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

  describe("ShotInspector FLF2V End Frame controls", () => {
    it("is visible for wan22_i2v, invokes onUploadEndFrame on file upload, and is hidden for wan22_s2v and ltx_i2v", async () => {
      const onUploadEndFrame = vi.fn();
      const baseShot = makeShot({
        params: makeShotParams({ engine_backend: "wan22_i2v" }),
      });

      const { rerender } = render(
        <ShotInspector
          {...makeInspectorProps({
            shot: baseShot,
            params: baseShot.params,
            endFrameAsset: null,
            onUploadEndFrame,
            onClearEndFrame: vi.fn(),
          })}
        />,
      );

      const flf2vSection = screen.getByTestId("inspector-flf2v-section");
      expect(flf2vSection).toBeInTheDocument();
      expect(
        within(flf2vSection).getByTestId("inspector-flf2v-status"),
      ).toHaveTextContent("Optional");
      expect(
        within(flf2vSection).getByRole("button", { name: "Set End Frame" }),
      ).toBeEnabled();

      const fileInput = within(flf2vSection).getByLabelText(
        "Upload end frame image",
      ) as HTMLInputElement;
      const endFrameFile = new File(["png-bytes"], "end_frame_b.png", {
        type: "image/png",
      });
      fireEvent.change(fileInput, { target: { files: [endFrameFile] } });

      expect(onUploadEndFrame).toHaveBeenCalledTimes(1);
      expect(onUploadEndFrame).toHaveBeenCalledWith(endFrameFile);

      const s2vParams = makeShotParams({ engine_backend: "wan22_s2v" });
      rerender(
        <ShotInspector
          {...makeInspectorProps({
            shot: makeShot({ params: s2vParams }),
            params: s2vParams,
            endFrameAsset: null,
            onUploadEndFrame,
            onClearEndFrame: vi.fn(),
          })}
        />,
      );

      expect(
        screen.queryByTestId("inspector-flf2v-section"),
      ).not.toBeInTheDocument();

      const ltxParams = makeShotParams({ engine_backend: "ltx_i2v" });
      rerender(
        <ShotInspector
          {...makeInspectorProps({
            shot: makeShot({ params: ltxParams }),
            params: ltxParams,
            endFrameAsset: null,
            onUploadEndFrame,
            onClearEndFrame: vi.fn(),
          })}
        />,
      );

      expect(
        screen.queryByTestId("inspector-flf2v-section"),
      ).not.toBeInTheDocument();
    });

    it("shows Active: Frame A -> B badge, thumbnail preview, Replace End Frame, and calls onClearEndFrame on Clear", async () => {
      const user = userEvent.setup();
      const onUploadEndFrame = vi.fn();
      const onClearEndFrame = vi.fn();
      const endFrameAsset = makeEndFrameAsset();
      const shot = makeShot({
        end_frame_asset_id: endFrameAsset.id,
        params: makeShotParams({ engine_backend: "wan22_i2v" }),
      });

      render(
        <ShotInspector
          {...makeInspectorProps({
            shot,
            params: shot.params,
            endFrameAsset,
            onUploadEndFrame,
            onClearEndFrame,
          })}
        />,
      );

      const flf2vSection = screen.getByTestId("inspector-flf2v-section");
      expect(
        within(flf2vSection).getByTestId("inspector-flf2v-status"),
      ).toHaveTextContent("Active: Frame A -> B");

      const previewImg = within(flf2vSection).getByRole("img", {
        name: `${shot.title} end frame`,
      }) as HTMLImageElement;
      expect(previewImg).toHaveAttribute("src", endFrameAsset.media_url);
      expect(
        within(flf2vSection).getByText("harbour_end_b.png"),
      ).toBeInTheDocument();
      expect(within(flf2vSection).getByText("1280 x 720")).toBeInTheDocument();

      expect(
        within(flf2vSection).getByRole("button", { name: "Replace End Frame" }),
      ).toBeEnabled();

      const replacementFile = new File(["jpg-bytes"], "harbour_end_v2.jpg", {
        type: "image/jpeg",
      });
      const fileInput = within(flf2vSection).getByLabelText(
        "Upload end frame image",
      ) as HTMLInputElement;
      fireEvent.change(fileInput, { target: { files: [replacementFile] } });
      expect(onUploadEndFrame).toHaveBeenCalledTimes(1);
      expect(onUploadEndFrame).toHaveBeenCalledWith(replacementFile);

      const clearBtn = within(flf2vSection).getByRole("button", {
        name: "Clear",
      });
      await user.click(clearBtn);
      expect(onClearEndFrame).toHaveBeenCalledTimes(1);
    });
  });

  describe("StageViewport FLF2V End Frame badge", () => {
    it("renders Frame A -> Frame B (FLF2V) badge with End Frame thumbnail and invokes onClearEndFrame when Remove is clicked", async () => {
      const user = userEvent.setup();
      const onClearEndFrame = vi.fn();
      const onUploadEndFrame = vi.fn();
      const shot = makeShot({ end_frame_asset_id: "asset-ef-1" });
      const startFrameAsset = makeAsset();
      const endFrameUrl = `/media/${PROJECT_ID}/frames/harbour_end_b.png`;

      render(
        <StageViewport
          shot={shot}
          presetName="Dolly Push-In"
          aspectRatio="16:9"
          startFrameAsset={startFrameAsset}
          takes={[]}
          selectedTake={null}
          compareMode="off"
          onCompareModeChange={vi.fn()}
          cropperOpen={false}
          onCropperOpenChange={vi.fn()}
          onApplyCrop={vi.fn()}
          onResetCrop={vi.fn()}
          onUploadStartFrame={vi.fn()}
          endFrameUrl={endFrameUrl}
          onUploadEndFrame={onUploadEndFrame}
          onClearEndFrame={onClearEndFrame}
        />,
      );

      const badge = screen.getByTestId("stage-flf2v-badge");
      expect(badge).toBeInTheDocument();
      expect(
        within(badge).getByText("Frame A -> Frame B (FLF2V)"),
      ).toBeInTheDocument();
      expect(within(badge).getByText("Frame B")).toBeInTheDocument();

      const thumbnail = within(badge).getByRole("img", {
        name: `${shot.title} end frame`,
      }) as HTMLImageElement;
      expect(thumbnail).toHaveAttribute("src", endFrameUrl);

      const replaceInput = screen.getByLabelText(
        "Replace stage end frame image",
      ) as HTMLInputElement;
      const updatedFile = new File(["webp-bytes"], "harbour_end_new.webp", {
        type: "image/webp",
      });
      fireEvent.change(replaceInput, { target: { files: [updatedFile] } });
      expect(onUploadEndFrame).toHaveBeenCalledTimes(1);
      expect(onUploadEndFrame).toHaveBeenCalledWith(updatedFile);

      const removeBtn = within(badge).getByRole("button", {
        name: "Remove end frame",
      });
      await user.click(removeBtn);
      expect(onClearEndFrame).toHaveBeenCalledTimes(1);
    });

    it("does not render stage-flf2v-badge when endFrameUrl is null or while the start-frame cropper is open", () => {
      const shot = makeShot();
      const startFrameAsset = makeAsset();

      const { rerender } = render(
        <StageViewport
          shot={shot}
          aspectRatio="16:9"
          startFrameAsset={startFrameAsset}
          takes={[]}
          selectedTake={null}
          compareMode="off"
          onCompareModeChange={vi.fn()}
          cropperOpen={false}
          onCropperOpenChange={vi.fn()}
          onApplyCrop={vi.fn()}
          onResetCrop={vi.fn()}
          onUploadStartFrame={vi.fn()}
          endFrameUrl={null}
          onClearEndFrame={vi.fn()}
        />,
      );

      expect(screen.queryByTestId("stage-flf2v-badge")).not.toBeInTheDocument();

      rerender(
        <StageViewport
          shot={shot}
          aspectRatio="16:9"
          startFrameAsset={startFrameAsset}
          takes={[]}
          selectedTake={null}
          compareMode="off"
          onCompareModeChange={vi.fn()}
          cropperOpen={true}
          onCropperOpenChange={vi.fn()}
          onApplyCrop={vi.fn()}
          onResetCrop={vi.fn()}
          onUploadStartFrame={vi.fn()}
          endFrameUrl={`/media/${PROJECT_ID}/frames/harbour_end_b.png`}
          onClearEndFrame={vi.fn()}
        />,
      );

      expect(screen.queryByTestId("stage-flf2v-badge")).not.toBeInTheDocument();
    });
  });

  describe("ShotInspector Wan 2.2 S2V Talking Lip-Sync controls", () => {
    it("reveals inspector-s2v-section with Required badge and disables Render when switching to wan22_s2v without dialogue audio", async () => {
      const user = userEvent.setup();
      const onParamsChangeSpy = vi.fn();

      render(
        <StatefulShotInspectorHarness
          initialParams={{
            engine_backend: "wan22_i2v",
            dialogue_audio_asset_id: null,
          }}
          hasStartFrame={true}
          onParamsChangeSpy={onParamsChangeSpy}
        />,
      );

      expect(
        screen.queryByTestId("inspector-s2v-section"),
      ).not.toBeInTheDocument();
      const renderBtn = screen.getByRole("button", { name: /Render Take/i });
      expect(renderBtn).toBeEnabled();

      const backendSelect = screen.getByLabelText(
        "Inference Engine Backend",
      ) as HTMLSelectElement;
      await user.selectOptions(backendSelect, "wan22_s2v");

      expect(onParamsChangeSpy).toHaveBeenCalledWith({
        engine_backend: "wan22_s2v",
      });
      expect(backendSelect.value).toBe("wan22_s2v");
      expect(
        screen.queryByTestId("inspector-flf2v-section"),
      ).not.toBeInTheDocument();

      const s2vSection = screen.getByTestId("inspector-s2v-section");
      expect(s2vSection).toBeInTheDocument();
      expect(
        within(s2vSection).getByTestId("inspector-s2v-status"),
      ).toHaveTextContent("Required");

      expect(screen.getByRole("button", { name: /Render Take/i })).toBeDisabled();
      expect(
        screen.getByRole("button", { name: /Re-roll & Render/i }),
      ).toBeDisabled();
      expect(
        screen.getByText(
          "Attach or synthesize a dialogue track to render lip-sync.",
        ),
      ).toBeInTheDocument();
    });

    it("selects a project voiceover track from Dialogue Audio Track, invokes onParamsChange, renders audio preview, and unlocks Render", async () => {
      const user = userEvent.setup();
      const onParamsChangeSpy = vi.fn();
      const onRenderSpy = vi.fn();
      const onUploadDialogueAudioSpy = vi.fn();
      const voiceoverAsset = makeVoiceoverAsset();
      const musicAsset = makeMusicAsset();
      const unrelatedStartFrame = makeAsset({ id: "asset-sf-ignore" });

      render(
        <StatefulShotInspectorHarness
          initialParams={{
            engine_backend: "wan22_s2v",
            dialogue_audio_asset_id: null,
          }}
          hasStartFrame={true}
          audioAssets={[voiceoverAsset, musicAsset, unrelatedStartFrame]}
          onParamsChangeSpy={onParamsChangeSpy}
          onRenderSpy={onRenderSpy}
          onUploadDialogueAudioSpy={onUploadDialogueAudioSpy}
        />,
      );

      const s2vSection = screen.getByTestId("inspector-s2v-section");
      const audioSelect = within(s2vSection).getByLabelText(
        "Dialogue Audio Track",
      ) as HTMLSelectElement;
      expect(audioSelect).toBe(
        within(s2vSection).getByTestId("inspector-s2v-audio-select"),
      );
      expect(Array.from(audioSelect.options).map((o) => o.value)).toEqual([
        "",
        voiceoverAsset.id,
        musicAsset.id,
      ]);
      expect(
        within(s2vSection).queryByTestId("inspector-s2v-audio-preview"),
      ).not.toBeInTheDocument();

      await user.selectOptions(audioSelect, voiceoverAsset.id);

      expect(onParamsChangeSpy).toHaveBeenCalledWith({
        dialogue_audio_asset_id: voiceoverAsset.id,
      });
      expect(
        within(s2vSection).getByTestId("inspector-s2v-status"),
      ).toHaveTextContent("Attached");

      const audioPreview = within(s2vSection).getByTestId(
        "inspector-s2v-audio-preview",
      ) as HTMLAudioElement;
      expect(audioPreview).toHaveAttribute("src", voiceoverAsset.media_url);
      expect(
        screen.queryByText(
          "Attach or synthesize a dialogue track to render lip-sync.",
        ),
      ).not.toBeInTheDocument();

      const renderBtn = screen.getByRole("button", { name: /Render Take/i });
      expect(renderBtn).toBeEnabled();
      await user.click(renderBtn);
      expect(onRenderSpy).toHaveBeenCalledTimes(1);

      const uploadInput = within(s2vSection).getByLabelText(
        "Upload dialogue audio file",
      ) as HTMLInputElement;
      const dialogueFile = new File(["wav-bytes"], "custom_dialogue.wav", {
        type: "audio/wav",
      });
      fireEvent.change(uploadInput, { target: { files: [dialogueFile] } });
      expect(onUploadDialogueAudioSpy).toHaveBeenCalledTimes(1);
      expect(onUploadDialogueAudioSpy).toHaveBeenCalledWith(dialogueFile);

      await user.selectOptions(audioSelect, "");
      expect(onParamsChangeSpy).toHaveBeenCalledWith({
        dialogue_audio_asset_id: null,
      });
      expect(screen.getByRole("button", { name: /Render Take/i })).toBeDisabled();
    });

    it("auto-selects inline synthesized voiceover when wan22_s2v is active and unlocks Render", async () => {
      const user = userEvent.setup();
      const synthAsset = makeVoiceoverAsset({
        id: "asset-vo-synth-1",
        rel_path: "audio/vo_synth_1.wav",
        media_url: `/media/${PROJECT_ID}/audio/vo_synth_1.wav`,
      });
      const synthResponse: VoiceoverSynthesizeResponse = {
        asset: synthAsset,
        srt_asset: null,
        srt_url: null,
        srt_text:
          "1\n00:00:00,000 --> 00:00:03,500\nHold steady on the harbor line.",
        segments: [
          {
            index: 1,
            start_sec: 0,
            end_sec: 3.5,
            text: "Hold steady on the harbor line.",
          },
        ],
        duration_sec: 3.5,
        voice_id: "af_heart",
        model_used: "kokoro_82m_v1",
        oov_words: [],
      };

      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse(synthResponse, 200));
      vi.stubGlobal("fetch", fetchMock);

      const onParamsChangeSpy = vi.fn();
      const onVoiceoverSynthesizedSpy = vi.fn();

      render(
        <StatefulShotInspectorHarness
          initialParams={{
            engine_backend: "wan22_s2v",
            dialogue_audio_asset_id: null,
          }}
          hasStartFrame={true}
          onParamsChangeSpy={onParamsChangeSpy}
          onVoiceoverSynthesizedSpy={onVoiceoverSynthesizedSpy}
        />,
      );

      expect(screen.getByRole("button", { name: /Render Take/i })).toBeDisabled();

      await user.selectOptions(
        screen.getByTestId("inspector-voiceover-voice-select"),
        "af_heart",
      );
      fireEvent.change(
        screen.getByTestId("inspector-voiceover-line-input"),
        { target: { value: "Hold steady on the harbor line." } },
      );
      await user.click(screen.getByTestId("inspector-synthesize-line-btn"));

      await waitFor(() => {
        expect(onVoiceoverSynthesizedSpy).toHaveBeenCalledWith(synthAsset);
        expect(onParamsChangeSpy).toHaveBeenCalledWith({
          dialogue_audio_asset_id: synthAsset.id,
        });
      });

      const useLipSyncBtn = await screen.findByTestId(
        "inspector-vo-use-lipsync-btn",
      );
      expect(useLipSyncBtn).toHaveTextContent("Use for Lip-Sync");
      expect(useLipSyncBtn).toHaveAttribute("aria-pressed", "true");
      expect(screen.getByTestId("inspector-s2v-status")).toHaveTextContent(
        "Attached",
      );
      expect(
        screen.getByRole("button", { name: /Render Take/i }),
      ).toBeEnabled();
    });

    it("assigns a previously synthesized voiceover via inspector-vo-use-lipsync-btn after switching to wan22_s2v and unlocks Render", async () => {
      const user = userEvent.setup();
      const synthAsset = makeVoiceoverAsset({
        id: "asset-vo-synth-2",
        rel_path: "audio/vo_synth_2.wav",
        media_url: `/media/${PROJECT_ID}/audio/vo_synth_2.wav`,
      });
      const synthResponse: VoiceoverSynthesizeResponse = {
        asset: synthAsset,
        srt_asset: null,
        srt_url: null,
        srt_text:
          "1\n00:00:00,000 --> 00:00:02,800\nSet course before sunrise.",
        segments: [
          {
            index: 1,
            start_sec: 0,
            end_sec: 2.8,
            text: "Set course before sunrise.",
          },
        ],
        duration_sec: 2.8,
        voice_id: "bm_george",
        model_used: "kokoro_82m_v1",
        oov_words: [],
      };

      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse(synthResponse, 200));
      vi.stubGlobal("fetch", fetchMock);

      const onParamsChangeSpy = vi.fn();
      render(
        <StatefulShotInspectorHarness
          initialParams={{
            engine_backend: "wan22_i2v",
            dialogue_audio_asset_id: null,
          }}
          hasStartFrame={true}
          onParamsChangeSpy={onParamsChangeSpy}
        />,
      );

      fireEvent.change(
        screen.getByTestId("inspector-voiceover-line-input"),
        { target: { value: "Set course before sunrise." } },
      );
      await user.click(screen.getByTestId("inspector-synthesize-line-btn"));

      await waitFor(() => {
        expect(screen.getByTestId("inspector-voiceover-status")).toBeInTheDocument();
      });
      expect(onParamsChangeSpy).not.toHaveBeenCalledWith({
        dialogue_audio_asset_id: synthAsset.id,
      });

      await user.selectOptions(
        screen.getByLabelText("Inference Engine Backend"),
        "wan22_s2v",
      );
      expect(screen.getByRole("button", { name: /Render Take/i })).toBeDisabled();

      const assignBtn = screen.getByTestId("inspector-vo-use-lipsync-btn");
      expect(assignBtn).toHaveAttribute("aria-pressed", "false");
      await user.click(assignBtn);

      expect(onParamsChangeSpy).toHaveBeenCalledWith({
        dialogue_audio_asset_id: synthAsset.id,
      });
      expect(assignBtn).toHaveAttribute("aria-pressed", "true");
      expect(screen.getByTestId("inspector-s2v-status")).toHaveTextContent(
        "Attached",
      );
      expect(
        screen.getByRole("button", { name: /Render Take/i }),
      ).toBeEnabled();
    });
  });

  describe("PromptToFilmModal Audio, Look & Delivery controls", () => {
    it("sends all 6 finishing fields on planFilm and generateFilm and renders storyboard and progress finishing pills", async () => {
      const user = userEvent.setup();
      const { calls } = setupMockDirectorServer();
      const queryClient = trackQueryClient();

      renderWithQueryClient(
        <PromptToFilmModal
          open={true}
          onClose={vi.fn()}
          projectId={PROJECT_ID}
          projectName="Harbour Dawn Project"
          presets={[makePreset()]}
          systemStatus={makeSystemStatus("tier_std_16g")}
          characterRefs={[]}
          onUploadCharacterRef={vi.fn()}
        />,
        queryClient,
      );

      fireEvent.change(screen.getByTestId("director-title-input"), {
        target: { value: "Harbour Dawn" },
      });
      fireEvent.change(screen.getByTestId("director-prompt-input"), {
        target: { value: SINGLE_PROMPT },
      });

      const finishingSection = screen.getByTestId("director-finishing-section");
      expect(within(finishingSection).getByText("Optional")).toBeInTheDocument();

      const voiceoverInput = screen.getByLabelText("Film Voiceover Script");
      const voiceSelect = screen.getByLabelText(
        "Film Narrator Voice",
      ) as HTMLSelectElement;
      const musicInput = screen.getByLabelText("Film Music Prompt");
      const lutSelect = screen.getByLabelText(
        "Film Look LUT",
      ) as HTMLSelectElement;
      const subtitlesGroup = screen.getByRole("group", {
        name: "Film Subtitles Mode",
      });
      const deliveryAspectSelect = screen.getByLabelText(
        "Film Delivery Aspect",
      ) as HTMLSelectElement;

      const voiceoverScriptText =
        "Before the tide turns, the lighthouse remembers every departing ship.";
      const musicPromptText = "Sparse piano and cello drone";

      fireEvent.change(voiceoverInput, {
        target: { value: voiceoverScriptText },
      });
      await user.selectOptions(voiceSelect, "af_heart");
      fireEvent.change(musicInput, {
        target: { value: musicPromptText },
      });
      await user.selectOptions(lutSelect, "kodak_2383");

      const burnedInBtn = within(subtitlesGroup).getByRole("button", {
        name: "Burned In",
      });
      await user.click(burnedInBtn);
      expect(burnedInBtn).toHaveAttribute("aria-pressed", "true");

      await user.selectOptions(deliveryAspectSelect, "9:16");

      expect(within(finishingSection).getByText("5 active")).toBeInTheDocument();

      await user.click(screen.getByTestId("director-plan-btn"));

      await waitFor(() => {
        const planCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === `/api/v1/projects/${PROJECT_ID}/films/plan`,
        );
        expect(planCall).toBeDefined();
        expect(planCall?.body).toMatchObject({
          title: "Harbour Dawn",
          prompt: SINGLE_PROMPT,
          voiceover_script: voiceoverScriptText,
          voice_id: "af_heart",
          music_prompt: musicPromptText,
          lut_preset: "kodak_2383",
          subtitle_mode: "burn",
          delivery_aspect: "9:16",
        });
      });

      const storyboardPills = await screen.findByTestId(
        "director-storyboard-finishing-pills",
      );
      expect(
        within(storyboardPills).getByText("Voiceover: Heart"),
      ).toBeInTheDocument();
      expect(
        within(storyboardPills).getByText(`Music: ${musicPromptText}`),
      ).toBeInTheDocument();
      expect(
        within(storyboardPills).getByText("LUT: Kodak 2383 Print"),
      ).toBeInTheDocument();
      expect(
        within(storyboardPills).getByText("Subtitles: Burned In"),
      ).toBeInTheDocument();
      expect(
        within(storyboardPills).getByText("Delivery: 9:16 Vertical Reels"),
      ).toBeInTheDocument();

      await user.click(screen.getByTestId("director-generate-btn"));

      await waitFor(() => {
        const generateCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === `/api/v1/projects/${PROJECT_ID}/films/generate`,
        );
        expect(generateCall).toBeDefined();
        expect(generateCall?.body).toMatchObject({
          title: "Harbour Dawn",
          prompt: SINGLE_PROMPT,
          voiceover_script: voiceoverScriptText,
          voice_id: "af_heart",
          music_prompt: musicPromptText,
          lut_preset: "kodak_2383",
          subtitle_mode: "burn",
          delivery_aspect: "9:16",
        });
      });

      const progressPills = await screen.findByTestId(
        "director-progress-finishing-pills",
      );
      expect(
        within(progressPills).getByText("Voiceover: Heart"),
      ).toBeInTheDocument();
      expect(
        within(progressPills).getByText(`Music: ${musicPromptText}`),
      ).toBeInTheDocument();
      expect(
        within(progressPills).getByText("LUT: Kodak 2383 Print"),
      ).toBeInTheDocument();
      expect(
        within(progressPills).getByText("Subtitles: Burned In"),
      ).toBeInTheDocument();
      expect(
        within(progressPills).getByText("Delivery: 9:16 Vertical Reels"),
      ).toBeInTheDocument();
    });

    it("omits default finishing fields from planFilm and hides finishing pill containers when left unset", async () => {
      const user = userEvent.setup();
      const { calls } = setupMockDirectorServer();
      const queryClient = trackQueryClient();

      renderWithQueryClient(
        <PromptToFilmModal
          open={true}
          onClose={vi.fn()}
          projectId={PROJECT_ID}
          presets={[makePreset()]}
          systemStatus={makeSystemStatus("tier_std_16g")}
          characterRefs={[]}
          onUploadCharacterRef={vi.fn()}
        />,
        queryClient,
      );

      // Verify collapsible Audio, Look & Delivery section toggle works cleanly
      const finishingToggle = screen.getByRole("button", {
        name: /Audio, Look & Delivery/i,
      });
      expect(finishingToggle).toHaveAttribute("aria-expanded", "true");
      await user.click(finishingToggle);
      expect(finishingToggle).toHaveAttribute("aria-expanded", "false");
      expect(
        screen.queryByLabelText("Film Voiceover Script"),
      ).not.toBeInTheDocument();
      await user.click(finishingToggle);
      expect(finishingToggle).toHaveAttribute("aria-expanded", "true");
      expect(screen.getByLabelText("Film Voiceover Script")).toBeInTheDocument();

      fireEvent.change(screen.getByTestId("director-prompt-input"), {
        target: { value: SINGLE_PROMPT },
      });
      await user.click(screen.getByTestId("director-plan-btn"));

      await waitFor(() => {
        const planCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === `/api/v1/projects/${PROJECT_ID}/films/plan`,
        );
        expect(planCall).toBeDefined();
        const body = planCall?.body as Record<string, unknown>;
        expect(body).not.toHaveProperty("voiceover_script");
        expect(body).not.toHaveProperty("voice_id");
        expect(body).not.toHaveProperty("music_prompt");
        expect(body).not.toHaveProperty("lut_preset");
        expect(body).not.toHaveProperty("subtitle_mode");
        expect(body).not.toHaveProperty("delivery_aspect");
      });

      expect(screen.getByTestId("director-eta-banner")).toBeInTheDocument();
      expect(
        screen.queryByTestId("director-storyboard-finishing-pills"),
      ).not.toBeInTheDocument();
    });
  });

  describe("API decoders for FLF2V, Wan 2.2 S2V, and Director finishing fields", () => {
    it("client.ts decodes and serializes wan22_s2v, end_frame_asset_id, and dialogue_audio_asset_id cleanly and rejects invalid types", async () => {
      const s2vShotRaw = makeShot({
        id: "shot-s2v-1",
        end_frame_asset_id: "asset-ef-9",
        params: makeShotParams({
          engine_backend: "wan22_s2v",
          dialogue_audio_asset_id: "asset-vo-9",
        }),
      });
      const clearedShotRaw = makeShot({
        id: "shot-s2v-1",
        end_frame_asset_id: null,
        params: makeShotParams({
          engine_backend: "wan22_i2v",
          dialogue_audio_asset_id: null,
        }),
      });
      const omittedShotRaw = {
        ...makeShot({ id: "shot-legacy-1" }),
        params: {
          ...makeShotParams({ engine_backend: "wan22_i2v" }),
        },
      };
      delete (omittedShotRaw as Partial<Shot>).end_frame_asset_id;
      delete (omittedShotRaw.params as Partial<ShotParams>)
        .dialogue_audio_asset_id;

      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse(s2vShotRaw, 201))
        .mockResolvedValueOnce(jsonResponse(clearedShotRaw, 200))
        .mockResolvedValueOnce(jsonResponse([omittedShotRaw], 200))
        .mockResolvedValueOnce(
          jsonResponse(
            { ...s2vShotRaw, end_frame_asset_id: 12345 },
            200,
          ),
        )
        .mockResolvedValueOnce(
          jsonResponse(
            {
              ...s2vShotRaw,
              params: {
                ...s2vShotRaw.params,
                dialogue_audio_asset_id: 99,
              },
            },
            200,
          ),
        );
      vi.stubGlobal("fetch", fetchMock);

      const created = await createShot(PROJECT_ID, {
        title: "Talking Shot",
        start_frame_asset_id: "asset-sf-1",
        end_frame_asset_id: "asset-ef-9",
        params: {
          engine_backend: "wan22_s2v",
          dialogue_audio_asset_id: "asset-vo-9",
        },
      });
      expect(created.end_frame_asset_id).toBe("asset-ef-9");
      expect(created.params.engine_backend).toBe("wan22_s2v");
      expect(created.params.dialogue_audio_asset_id).toBe("asset-vo-9");

      const [, createInit] = fetchMock.mock.calls[0] ?? [];
      expect(JSON.parse(String(createInit?.body))).toMatchObject({
        end_frame_asset_id: "asset-ef-9",
        params: {
          engine_backend: "wan22_s2v",
          dialogue_audio_asset_id: "asset-vo-9",
        },
      });

      const updated = await updateShot("shot-s2v-1", {
        clear_end_frame: true,
        params: {
          engine_backend: "wan22_i2v",
          dialogue_audio_asset_id: null,
        },
      });
      expect(updated.end_frame_asset_id).toBeNull();
      expect(updated.params.dialogue_audio_asset_id).toBeNull();

      const [, updateInit] = fetchMock.mock.calls[1] ?? [];
      expect(JSON.parse(String(updateInit?.body))).toMatchObject({
        clear_end_frame: true,
        params: {
          engine_backend: "wan22_i2v",
          dialogue_audio_asset_id: null,
        },
      });

      const legacyShots = await listShots(PROJECT_ID);
      expect(legacyShots).toHaveLength(1);
      expect(legacyShots[0]?.end_frame_asset_id).toBeUndefined();
      expect(legacyShots[0]?.params.dialogue_audio_asset_id).toBeUndefined();

      const badEndFrameErr = await updateShot("shot-s2v-1", {}).catch(
        (err: unknown) => err,
      );
      expect(badEndFrameErr).toBeInstanceOf(RigSlateApiError);
      expect(badEndFrameErr).toMatchObject({
        status: 502,
        errorCode: "INVALID_RESPONSE",
      });

      const badDialogueErr = await updateShot("shot-s2v-1", {}).catch(
        (err: unknown) => err,
      );
      expect(badDialogueErr).toBeInstanceOf(RigSlateApiError);
      expect(badDialogueErr).toMatchObject({
        status: 502,
        errorCode: "INVALID_RESPONSE",
      });
    });

    it("studioFeaturesClient.ts decodes wan22_s2v, end_frame_asset_id, and dialogue_audio_asset_id in timeline and extendTake responses", async () => {
      const s2vShot = makeShot({
        id: "shot-tl-s2v",
        end_frame_asset_id: "asset-ef-tl",
        params: makeShotParams({
          engine_backend: "wan22_s2v",
          dialogue_audio_asset_id: "asset-vo-tl",
        }),
      });
      const take = makeTake({ shot_id: s2vShot.id });
      const timelinePayload: TimelineState = {
        project_id: PROJECT_ID,
        default_aspect_ratio: "16:9",
        default_fps: 24,
        shots: [
          {
            shot: s2vShot,
            hero_take: take,
            completed_takes: [take],
            start_frame_url: `/media/${PROJECT_ID}/frames/start_frame_a.png`,
          },
        ],
        exports: [],
        audio_assets: [makeVoiceoverAsset({ id: "asset-vo-tl" })],
      };

      const extendPayload = {
        source_take_id: take.id,
        extracted_frame_asset: makeAsset({ id: "asset-extracted-1" }),
        shot: makeShot({
          id: "shot-extended-1",
          end_frame_asset_id: null,
          params: makeShotParams({
            engine_backend: "wan22_s2v",
            dialogue_audio_asset_id: "asset-vo-tl",
          }),
        }),
        queued_take: null,
      };

      const invalidTimelinePayload = {
        ...timelinePayload,
        shots: [
          {
            ...timelinePayload.shots[0],
            shot: {
              ...s2vShot,
              params: {
                ...s2vShot.params,
                engine_backend: "invalid_backend",
              },
            },
          },
        ],
      };

      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse(timelinePayload, 200))
        .mockResolvedValueOnce(jsonResponse(extendPayload, 200))
        .mockResolvedValueOnce(jsonResponse(invalidTimelinePayload, 200));
      vi.stubGlobal("fetch", fetchMock);

      const timeline = await getProjectTimeline(PROJECT_ID);
      expect(timeline.shots[0]?.shot.end_frame_asset_id).toBe("asset-ef-tl");
      expect(timeline.shots[0]?.shot.params.engine_backend).toBe("wan22_s2v");
      expect(timeline.shots[0]?.shot.params.dialogue_audio_asset_id).toBe(
        "asset-vo-tl",
      );

      const extended = await extendTake(take.id);
      expect(extended.shot.end_frame_asset_id).toBeNull();
      expect(extended.shot.params.engine_backend).toBe("wan22_s2v");
      expect(extended.shot.params.dialogue_audio_asset_id).toBe("asset-vo-tl");

      const invalidErr = await getProjectTimeline(PROJECT_ID).catch(
        (err: unknown) => err,
      );
      expect(invalidErr).toBeInstanceOf(RigSlateApiError);
      expect(invalidErr).toMatchObject({
        status: 502,
        errorCode: "INVALID_RESPONSE",
      });
    });

    it("filmsClient.ts decodes wan22_s2v and all 6 Director finishing fields, applies null defaults, preserves omitted keys, and rejects invalid enums", async () => {
      const fullPlan = makeFilmPlan({
        engine_backend: "wan22_s2v",
        voiceover_script: "Dawn breaks over the empty pier.",
        voice_id: "af_heart",
        music_prompt: "Warm acoustic cello",
        lut_preset: "kodak_2383",
        subtitle_mode: "burn",
        delivery_aspect: "9:16",
      });
      const nullDefaultsJob = {
        ...makeFilmJob({ engine_backend: "wan22_s2v" }),
        voiceover_script: null,
        voice_id: null,
        music_prompt: null,
        lut_preset: null,
        subtitle_mode: null,
        delivery_aspect: null,
      };
      const omittedFinishingJob = makeFilmJob();
      delete omittedFinishingJob.voiceover_script;
      delete omittedFinishingJob.voice_id;
      delete omittedFinishingJob.music_prompt;
      delete omittedFinishingJob.lut_preset;
      delete omittedFinishingJob.subtitle_mode;
      delete omittedFinishingJob.delivery_aspect;

      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse(fullPlan, 200))
        .mockResolvedValueOnce(
          jsonResponse(
            makeFilmJob({
              engine_backend: "wan22_s2v",
              voiceover_script: "Dawn breaks over the empty pier.",
              voice_id: "af_heart",
              music_prompt: "Warm acoustic cello",
              lut_preset: "kodak_2383",
              subtitle_mode: "burn",
              delivery_aspect: "9:16",
            }),
            200,
          ),
        )
        .mockResolvedValueOnce(jsonResponse(nullDefaultsJob, 200))
        .mockResolvedValueOnce(jsonResponse(omittedFinishingJob, 200))
        .mockResolvedValueOnce(
          jsonResponse({ ...fullPlan, lut_preset: "invalid_lut" }, 200),
        )
        .mockResolvedValueOnce(
          jsonResponse({ ...fullPlan, subtitle_mode: "vtt" }, 200),
        )
        .mockResolvedValueOnce(
          jsonResponse({ ...fullPlan, delivery_aspect: "4:3" }, 200),
        );
      vi.stubGlobal("fetch", fetchMock);

      const baseReq: FilmPlanRequest = {
        title: "Harbour Dawn",
        prompt: SINGLE_PROMPT,
        visual_style: "live_action_realism",
        target_duration_sec: 30,
        aspect_ratio: "16:9",
        output_resolution: "1080p",
        upscale_engine: "seedvr2_3b",
        audio_mode: "mmaudio",
        audio_crossfade_ms: 150,
        engine_backend: "wan22_s2v",
        character_ref_asset_ids: [],
        voiceover_script: "Dawn breaks over the empty pier.",
        voice_id: "af_heart",
        music_prompt: "Warm acoustic cello",
        lut_preset: "kodak_2383",
        subtitle_mode: "burn",
        delivery_aspect: "9:16",
      };

      const decodedPlan = await planFilm(PROJECT_ID, baseReq);
      expect(decodedPlan.engine_backend).toBe("wan22_s2v");
      expect(decodedPlan.voiceover_script).toBe("Dawn breaks over the empty pier.");
      expect(decodedPlan.voice_id).toBe("af_heart");
      expect(decodedPlan.music_prompt).toBe("Warm acoustic cello");
      expect(decodedPlan.lut_preset).toBe("kodak_2383");
      expect(decodedPlan.subtitle_mode).toBe("burn");
      expect(decodedPlan.delivery_aspect).toBe("9:16");

      const decodedJob = await generateFilm(PROJECT_ID, {
        ...baseReq,
        shots: makePlannedShots(),
      });
      expect(decodedJob.engine_backend).toBe("wan22_s2v");
      expect(decodedJob.voiceover_script).toBe("Dawn breaks over the empty pier.");
      expect(decodedJob.voice_id).toBe("af_heart");
      expect(decodedJob.music_prompt).toBe("Warm acoustic cello");
      expect(decodedJob.lut_preset).toBe("kodak_2383");
      expect(decodedJob.subtitle_mode).toBe("burn");
      expect(decodedJob.delivery_aspect).toBe("9:16");

      const decodedNullDefaults = await getFilmJob(FILM_JOB_ID);
      expect(decodedNullDefaults.engine_backend).toBe("wan22_s2v");
      expect(decodedNullDefaults.voiceover_script).toBeNull();
      expect(decodedNullDefaults.voice_id).toBe("bm_george");
      expect(decodedNullDefaults.music_prompt).toBeNull();
      expect(decodedNullDefaults.lut_preset).toBe("none");
      expect(decodedNullDefaults.subtitle_mode).toBe("off");
      expect(decodedNullDefaults.delivery_aspect).toBe("source");

      const decodedOmitted = await getFilmJob(FILM_JOB_ID);
      expect(decodedOmitted.voiceover_script).toBeUndefined();
      expect(decodedOmitted.voice_id).toBeUndefined();
      expect(decodedOmitted.music_prompt).toBeUndefined();
      expect(decodedOmitted.lut_preset).toBeUndefined();
      expect(decodedOmitted.subtitle_mode).toBeUndefined();
      expect(decodedOmitted.delivery_aspect).toBeUndefined();

      for (let i = 0; i < 3; i += 1) {
        const err = await planFilm(PROJECT_ID, baseReq).catch(
          (caught: unknown) => caught,
        );
        expect(err).toBeInstanceOf(RigSlateApiError);
        expect(err).toMatchObject({
          status: 502,
          errorCode: "INVALID_RESPONSE",
        });
      }
    });
  });
});
