import { QueryClient, QueryClientProvider, notifyManager } from "@tanstack/react-query";
import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  DiskUsageBreakdown,
  ModelCleanupUnusedRequest,
  ModelCleanupUnusedResponse,
  ModelStatus,
  StarterPackSummary,
} from "../api/modelsClient";
import { StudioShell } from "../components/layout/StudioShell";
import { ModelManagerView } from "../components/models/ModelManagerView";
import { SetupWizardModal } from "../components/models/SetupWizardModal";
import {
  WELCOME_STARTER_TEMPLATES,
  WelcomeHero,
  type WelcomeHeroLaunchPayload,
} from "../components/stage/WelcomeHero";
import { useStudioStore } from "../stores/studioStore";
import type {
  CameraPreset,
  Project,
  PromptPolishRequest,
  PromptPolishResponse,
  SettingsUpdate,
  SystemStatus,
} from "../types/api";

interface RecordedHttpCall {
  method: string;
  path: string;
  body: unknown;
}

const ONBOARDING_DISMISSED_KEY = "rigslate.onboarding.dismissed.v03";
const GIB = 1024 * 1024 * 1024;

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
  return render(<QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>);
}

function makeReadyPreset(): CameraPreset {
  return {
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
  };
}

function makeLocal16GbStatus(overrides: Partial<SystemStatus> = {}): SystemStatus {
  const base: SystemStatus = {
    version: "0.3.0",
    engine: {
      engine_id: "comfyui",
      connected: true,
      url: "http://127.0.0.1:8188",
      managed: true,
      vram_used_mb: 2048,
      vram_total_mb: 16384,
      missing_nodes: [],
      allow_lan_engine: false,
    },
    hardware: {
      gpu_name: "NVIDIA GeForce RTX 4080",
      vram_total_mb: 16384,
      vram_free_mb: 14336,
      effective_vram_mb: 13926,
      ram_total_gb: 32,
      disk_free_gb: 180.0,
      platform: "win32",
      detected_tier: "tier_std_16g",
      active_tier: "tier_std_16g",
      tier_overridden: false,
      ffmpeg_available: true,
      ffprobe_available: true,
      below_minimum_vram: false,
      minimum_vram_warning: null,
    },
    projects_root: "C:\\RigSlateProjects",
    models_dir: "C:\\RigSlateModels",
    setup_completed: true,
  };

  return {
    ...base,
    ...overrides,
    engine: {
      ...base.engine,
      ...(overrides.engine ?? {}),
    },
    hardware: {
      ...base.hardware,
      ...(overrides.hardware ?? {}),
    },
  };
}

function makeEmptyProject(): Project {
  return {
    id: "proj-c6-1",
    name: "First Local Cinema",
    slug: "first-local-cinema",
    root_dir: "C:\\RigSlateProjects\\first-local-cinema",
    default_aspect_ratio: "16:9",
    default_fps: 16,
    created_at: "2026-06-01T10:00:00Z",
    updated_at: "2026-06-01T10:00:00Z",
  };
}

interface C6MockOptions {
  initialStatus?: SystemStatus;
  installedModelIds?: readonly string[];
  diskFreeBytes?: number;
  diskTotalBytes?: number;
  diskFreeByModelsDir?: Record<string, number>;
  projects?: Project[];
  polishedResponse?: Partial<PromptPolishResponse>;
}

function computeStarterPacks(models: readonly ModelStatus[]): StarterPackSummary[] {
  const byId = new Map(models.map((model) => [model.model_id, model]));

  const buildPack = (
    tier_id: StarterPackSummary["tier_id"],
    name: string,
    description: string,
    min_vram_gb: number,
    recommended_free_disk_gb: number,
    model_ids: string[],
  ): StarterPackSummary => {
    let total_size_bytes = 0;
    let installed_count = 0;
    let installed_size_bytes = 0;
    for (const id of model_ids) {
      const model = byId.get(id);
      if (!model) {
        continue;
      }
      total_size_bytes += model.size_bytes;
      if (model.installed) {
        installed_count += 1;
        installed_size_bytes += model.size_bytes;
      }
    }
    return {
      tier_id,
      name,
      description,
      min_vram_gb,
      recommended_free_disk_gb,
      model_ids,
      total_size_bytes,
      total_size_gb: Number((total_size_bytes / GIB).toFixed(2)),
      installed_count,
      installed_size_bytes,
      remaining_download_bytes: Math.max(0, total_size_bytes - installed_size_bytes),
      ready: model_ids.length > 0 && installed_count === model_ids.length,
    };
  };

  return [
    buildPack(
      "tier_low_8g",
      "8 GB Low-VRAM Pack (480p)",
      "Wan 2.2 5B Q4 with UMT5-XXL FP8 and 3D VAE for 8-10 GB GPUs.",
      8,
      15,
      ["wan22_i2v_5b_q4", "umt5_xxl_fp8", "wan21_vae_bf16"],
    ),
    buildPack(
      "tier_std_16g",
      "16 GB Standard Pack (720p)",
      "Wan 2.2 14B FP8 with UMT5-XXL FP8, 3D VAE, and Dolly LoRA.",
      16,
      32,
      ["wan22_i2v_14b_fp8", "umt5_xxl_fp8", "wan21_vae_bf16", "wan_cam_dolly_in_v1"],
    ),
  ];
}

function computeDiskUsage(
  models: readonly ModelStatus[],
  modelsDir: string,
  diskFreeBytes: number,
  diskTotalBytes: number,
): DiskUsageBreakdown {
  const byKind: Record<string, number> = {};
  let totalInstalledBytes = 0;
  let installedModelCount = 0;

  for (const model of models) {
    if (model.installed) {
      const size = model.installed_size_bytes || model.size_bytes;
      totalInstalledBytes += size;
      installedModelCount += 1;
      byKind[model.kind] = (byKind[model.kind] ?? 0) + size;
    }
  }

  return {
    models_dir: modelsDir,
    by_kind: byKind,
    total_installed_bytes: totalInstalledBytes,
    partial_downloads_bytes: 0,
    disk_free_bytes: diskFreeBytes,
    disk_total_bytes: diskTotalBytes,
    installed_model_count: installedModelCount,
  };
}

function setupC6MockServer(options: C6MockOptions = {}) {
  let statusState: SystemStatus = options.initialStatus ?? makeLocal16GbStatus();
  let diskFreeBytes = options.diskFreeBytes ?? statusState.hardware.disk_free_gb * GIB;
  const diskTotalBytes = options.diskTotalBytes ?? 500 * GIB;
  const diskFreeByModelsDir = options.diskFreeByModelsDir ?? {};
  const projectsState: Project[] = [...(options.projects ?? [makeEmptyProject()])];
  const presetsState: CameraPreset[] = [makeReadyPreset()];
  const calls: RecordedHttpCall[] = [];

  const installedSet = new Set(options.installedModelIds ?? []);
  const makeModel = (
    model_id: string,
    name: string,
    kind: ModelStatus["kind"],
    filename: string,
    size_bytes: number,
    min_vram_gb: number,
    tiers: ModelStatus["tiers"],
  ): ModelStatus => {
    const installed = installedSet.has(model_id);
    return {
      model_id,
      name,
      kind,
      repo_id: "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
      filename,
      target_subdir: kind === "camera_lora" ? "loras" : "diffusion_models",
      download_url: `https://huggingface.co/example/${filename}`,
      mirror_urls: [],
      size_bytes,
      sha256: "b".repeat(64),
      license: "Apache-2.0",
      requires_auth: false,
      min_vram_gb,
      tiers,
      installed,
      status: installed ? "installed" : "not_installed",
      local_rel_path: installed ? `${kind}/${filename}` : null,
      installed_size_bytes: installed ? size_bytes : 0,
      verified_at: installed ? "2026-06-01T10:00:00Z" : null,
      bytes_done: installed ? size_bytes : 0,
      bytes_total: size_bytes,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    };
  };

  let modelsState: ModelStatus[] = [
    makeModel(
      "wan22_i2v_5b_q4",
      "Wan 2.2 5B I2V Q4_K_M",
      "dit",
      "wan22_i2v_5b_q4_k_m.gguf",
      3.5 * GIB,
      8,
      ["tier_low_8g"],
    ),
    makeModel(
      "wan22_i2v_14b_fp8",
      "Wan 2.2 14B I2V FP8",
      "dit",
      "wan22_i2v_14b_fp8.safetensors",
      6.0 * GIB,
      16,
      ["tier_std_16g", "tier_pro_24g"],
    ),
    makeModel(
      "umt5_xxl_fp8",
      "UMT5-XXL Text Encoder FP8",
      "text_encoder",
      "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
      2.0 * GIB,
      8,
      ["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
    ),
    makeModel(
      "wan21_vae_bf16",
      "Wan 2.1 3D VAE BF16",
      "vae",
      "wan_2.1_vae.safetensors",
      0.5 * GIB,
      8,
      ["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
    ),
    makeModel(
      "wan_cam_dolly_in_v1",
      "Dolly Push-In Camera LoRA",
      "camera_lora",
      "wan_cam_dolly_in_v1.safetensors",
      0.25 * GIB,
      8,
      ["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
    ),
    makeModel(
      "mmaudio_large_v2",
      "MMAudio Large V2 Foley",
      "audio_gen",
      "mmaudio_large_44k_v2.safetensors",
      2.0 * GIB,
      8,
      ["tier_std_16g", "tier_pro_24g"],
    ),
  ];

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

    if (method === "GET" && url.pathname === "/api/v1/system/status") {
      return jsonResponse(statusState);
    }

    if (method === "PATCH" && url.pathname === "/api/v1/system/settings") {
      const patch = (parsedBody ?? {}) as SettingsUpdate;
      const nextModelsDir = patch.models_dir ?? statusState.models_dir;
      if (patch.models_dir && patch.models_dir in diskFreeByModelsDir) {
        diskFreeBytes = diskFreeByModelsDir[patch.models_dir] ?? diskFreeBytes;
      }
      const nextTier = patch.clear_tier_override
        ? statusState.hardware.detected_tier
        : (patch.hardware_tier_override ?? statusState.hardware.active_tier);

      statusState = {
        ...statusState,
        projects_root: patch.projects_root ?? statusState.projects_root,
        models_dir: nextModelsDir,
        setup_completed:
          patch.setup_completed !== undefined && patch.setup_completed !== null
            ? patch.setup_completed
            : statusState.setup_completed,
        engine: {
          ...statusState.engine,
          url: patch.engine_url ?? statusState.engine.url,
          allow_lan_engine:
            patch.allow_lan_engine !== undefined
              ? patch.allow_lan_engine
              : statusState.engine.allow_lan_engine,
          managed:
            patch.managed_engine !== undefined
              ? patch.managed_engine
              : statusState.engine.managed,
        },
        hardware: {
          ...statusState.hardware,
          active_tier: nextTier,
          tier_overridden: nextTier !== statusState.hardware.detected_tier,
          disk_free_gb: Number((diskFreeBytes / GIB).toFixed(1)),
        },
      };
      return jsonResponse(statusState);
    }

    if (method === "GET" && url.pathname === "/api/v1/presets") {
      return jsonResponse(presetsState);
    }

    if (method === "GET" && url.pathname === "/api/v1/projects") {
      return jsonResponse(projectsState);
    }

    if (method === "POST" && url.pathname === "/api/v1/projects") {
      const body = (parsedBody ?? {}) as { name?: string };
      const created: Project = {
        id: `proj-created-${projectsState.length + 1}`,
        name: body.name?.trim() || "First Local Film",
        slug: "first-local-film",
        root_dir: "C:\\RigSlateProjects\\first-local-film",
        default_aspect_ratio: "16:9",
        default_fps: 16,
        created_at: "2026-06-01T10:05:00Z",
        updated_at: "2026-06-01T10:05:00Z",
      };
      projectsState.unshift(created);
      return jsonResponse(created, 201);
    }

    if (method === "GET" && /^\/api\/v1\/projects\/[^/]+\/shots$/.test(url.pathname)) {
      return jsonResponse([]);
    }

    if (method === "GET" && /^\/api\/v1\/projects\/[^/]+\/assets$/.test(url.pathname)) {
      return jsonResponse([]);
    }

    if (method === "GET" && /^\/api\/v1\/projects\/[^/]+\/films$/.test(url.pathname)) {
      return jsonResponse([]);
    }

    if (method === "GET" && url.pathname === "/api/v1/queue") {
      return jsonResponse({ active: null, pending: [] });
    }

    if (method === "GET" && url.pathname === "/api/v1/models") {
      return jsonResponse(modelsState);
    }

    if (method === "GET" && url.pathname === "/api/v1/models/disk-usage") {
      return jsonResponse(
        computeDiskUsage(modelsState, statusState.models_dir, diskFreeBytes, diskTotalBytes),
      );
    }

    if (method === "GET" && url.pathname === "/api/v1/models/starter-packs") {
      return jsonResponse(computeStarterPacks(modelsState));
    }

    const downloadMatch = /^\/api\/v1\/models\/([^/]+)\/download$/.exec(url.pathname);
    if (method === "POST" && downloadMatch && downloadMatch[1]) {
      const modelId = decodeURIComponent(downloadMatch[1]);
      const target = modelsState.find((model) => model.model_id === modelId);
      return jsonResponse(
        {
          model_id: modelId,
          status: "queued",
          bytes_done: 0,
          bytes_total: target?.size_bytes ?? 1024,
          speed_bps: 0,
        },
        202,
      );
    }

    if (method === "POST" && url.pathname === "/api/v1/models/cleanup-unused") {
      const req = (parsedBody ?? {}) as ModelCleanupUnusedRequest;
      const packs = computeStarterPacks(modelsState);
      const targetTier = req.tier_id ?? statusState.hardware.active_tier;
      const activePack = packs.find((pack) => pack.tier_id === targetTier) ?? packs[0];
      const protectedIds = activePack ? [...activePack.model_ids] : [];
      const protectedSet = new Set(protectedIds);

      const removable = modelsState.filter(
        (model) => model.installed && !protectedSet.has(model.model_id),
      );
      const deletedIds = removable.map((model) => model.model_id);
      const freedBytes = removable.reduce(
        (sum, model) => sum + (model.installed_size_bytes || model.size_bytes),
        0,
      );
      const dryRun = Boolean(req.dry_run);

      if (!dryRun && deletedIds.length > 0) {
        const deletedSet = new Set(deletedIds);
        modelsState = modelsState.map((model) =>
          deletedSet.has(model.model_id)
            ? {
                ...model,
                installed: false,
                status: "not_installed",
                local_rel_path: null,
                installed_size_bytes: 0,
                verified_at: null,
                bytes_done: 0,
              }
            : model,
        );
        diskFreeBytes += freedBytes;
        statusState = {
          ...statusState,
          hardware: {
            ...statusState.hardware,
            disk_free_gb: Number((diskFreeBytes / GIB).toFixed(1)),
          },
        };
      }

      const response: ModelCleanupUnusedResponse = {
        deleted_model_ids: deletedIds,
        freed_bytes: freedBytes,
        protected_model_ids: protectedIds,
        dry_run: dryRun,
        disk_usage: computeDiskUsage(
          modelsState,
          statusState.models_dir,
          diskFreeBytes,
          diskTotalBytes,
        ),
      };
      return jsonResponse(response);
    }

    if (method === "POST" && url.pathname === "/api/v1/director/polish-prompt") {
      const req = (parsedBody ?? {}) as PromptPolishRequest;
      const response: PromptPolishResponse = {
        original_prompt: req.prompt,
        polished_prompt:
          options.polishedResponse?.polished_prompt ??
          `${req.prompt} Shot on 35mm cinema optics with layered twilight rim lighting and atmospheric haze.`,
        suggested_negative_prompt:
          options.polishedResponse?.suggested_negative_prompt ??
          "blurry, muddy contrast, warped lines",
        visual_style: options.polishedResponse?.visual_style ?? req.visual_style ?? "live_action_realism",
        added_cues: options.polishedResponse?.added_cues ?? [
          "35mm cinema optics",
          "Twilight rim lighting",
          "Atmospheric depth haze",
        ],
      };
      return jsonResponse(response);
    }

    return jsonResponse(
      {
        error_code: "NOT_FOUND",
        message: `Unhandled route ${method} ${url.pathname}`,
        primary_action: "Reload",
      },
      404,
    );
  });

  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, calls };
}

describe("C6-M1 Local-PC-First Onboarding, WelcomeHero Director, and Disk Manager", () => {
  let consoleErrorSpy: ReturnType<typeof vi.spyOn>;
  let originalScrollIntoViewDescriptor: PropertyDescriptor | undefined;

  beforeEach(() => {
    window.localStorage.clear();
    useStudioStore.getState().resetStudioState();
    notifyManager.setNotifyFunction((callback) => {
      act(callback);
    });
    originalScrollIntoViewDescriptor = Object.getOwnPropertyDescriptor(
      HTMLElement.prototype,
      "scrollIntoView",
    );
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", {
      configurable: true,
      writable: true,
      value: vi.fn(),
    });
    consoleErrorSpy = vi.spyOn(console, "error");
  });

  afterEach(() => {
    try {
      cleanup();
      window.localStorage.clear();
      useStudioStore.getState().resetStudioState();
      expect(consoleErrorSpy).not.toHaveBeenCalled();
    } finally {
      notifyManager.setNotifyFunction((callback) => {
        callback();
      });
      if (originalScrollIntoViewDescriptor) {
        Object.defineProperty(
          HTMLElement.prototype,
          "scrollIntoView",
          originalScrollIntoViewDescriptor,
        );
      } else {
        Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
      }
      consoleErrorSpy.mockRestore();
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
    }
  });

  describe("StudioShell first-run auto-popup onboarding", () => {
    it("auto-opens SetupWizardModal when active starter pack has 0 installed files and persists dismissal on Explore in Preview Mode", async () => {
      const user = userEvent.setup();
      setupC6MockServer({
        initialStatus: makeLocal16GbStatus({ setup_completed: true }),
        installedModelIds: [],
      });
      const queryClient = createTestQueryClient();

      expect(window.localStorage.getItem(ONBOARDING_DISMISSED_KEY)).toBeNull();

      renderWithQueryClient(<StudioShell />, queryClient);

      const dialog = await screen.findByRole("dialog", {
        name: "Workstation Hardware & Storage Setup",
      });
      expect(within(dialog).getByText("First-Run Local Setup")).toBeInTheDocument();

      const exploreBtn = within(dialog).getByRole("button", {
        name: "Explore in Preview Mode",
      });
      await user.click(exploreBtn);

      await waitFor(() => {
        expect(
          screen.queryByRole("dialog", {
            name: "Workstation Hardware & Storage Setup",
          }),
        ).not.toBeInTheDocument();
      });

      expect(window.localStorage.getItem(ONBOARDING_DISMISSED_KEY)).toBe("1");
      expect(
        screen.getByText(/Exploring in Preview Mode\. Open Setup anytime/i),
      ).toBeInTheDocument();
    });

    it("does not auto-open SetupWizardModal when dismissal flag is already present in localStorage", async () => {
      window.localStorage.setItem(ONBOARDING_DISMISSED_KEY, "1");
      setupC6MockServer({
        initialStatus: makeLocal16GbStatus({ setup_completed: true }),
        installedModelIds: [],
      });
      const queryClient = createTestQueryClient();

      renderWithQueryClient(<StudioShell />, queryClient);

      expect(await screen.findByTestId("welcome-hero")).toBeInTheDocument();
      expect(
        screen.queryByRole("dialog", {
          name: "Workstation Hardware & Storage Setup",
        }),
      ).not.toBeInTheDocument();
    });
  });

  describe("SetupWizardModal local-PC-first flow", () => {
    it("renders Local GPU card, Models Drive disk meter, inline folder switcher, 1-click starter pack download, and collapsed remote section with zero Colab copy", async () => {
      const user = userEvent.setup();
      const targetModelsDir = "D:\\RigSlateModels";
      const status = makeLocal16GbStatus({
        models_dir: "C:\\RigSlateModels",
        hardware: {
          ...makeLocal16GbStatus().hardware,
          disk_free_gb: 180.0,
        },
      });
      const { calls } = setupC6MockServer({
        initialStatus: status,
        installedModelIds: [],
        diskFreeBytes: 180 * GIB,
        diskFreeByModelsDir: {
          [targetModelsDir]: 420 * GIB,
        },
      });
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <SetupWizardModal open={true} systemStatus={status} isFirstRunAutoPopup={true} />,
        queryClient,
      );

      const dialog = screen.getByRole("dialog", {
        name: "Workstation Hardware & Storage Setup",
      });

      // Local GPU card telemetry
      expect(
        within(dialog).getByText("1. Local GPU Status & Execution Tier"),
      ).toBeInTheDocument();
      expect(within(dialog).getByText("NVIDIA GeForce RTX 4080")).toBeInTheDocument();
      expect(within(dialog).getByText("16.0 GB / 13.6 GB")).toBeInTheDocument();
      expect(within(dialog).getByText("32.0 GB RAM")).toBeInTheDocument();
      expect(within(dialog).getByText("FFmpeg Ready")).toBeInTheDocument();

      // Models Drive free disk space meter
      expect(within(dialog).getByText("Models Drive Free Disk Space")).toBeInTheDocument();
      expect(
        await within(dialog).findByText("180.0 GiB free - Drive Ready"),
      ).toBeInTheDocument();
      expect(
        within(dialog).getByRole("progressbar", {
          name: "Starter pack disk budget on active Models drive",
        }),
      ).toBeInTheDocument();

      // Advanced Remote ComfyUI accordion starts collapsed with zero Colab references
      const remoteAccordion = within(dialog).getByRole("button", {
        name: /Advanced: Remote ComfyUI Endpoint/i,
      });
      expect(remoteAccordion).toHaveAttribute("aria-expanded", "false");
      expect(
        within(dialog).queryByLabelText(/Remote ComfyUI Endpoint URL/i),
      ).not.toBeInTheDocument();
      expect(dialog.textContent ?? "").not.toMatch(/colab/i);

      // Expand and re-collapse to confirm zero Colab copy inside accordion body too
      await user.click(remoteAccordion);
      expect(remoteAccordion).toHaveAttribute("aria-expanded", "true");
      expect(dialog.textContent ?? "").not.toMatch(/colab/i);
      await user.click(remoteAccordion);
      expect(remoteAccordion).toHaveAttribute("aria-expanded", "false");

      // Inline Models folder switcher calls PATCH /api/v1/system/settings with models_dir
      const modelsDirInput = within(dialog).getByLabelText("Model Cache Directory");
      await user.clear(modelsDirInput);
      await user.type(modelsDirInput, targetModelsDir);
      await user.click(within(dialog).getByRole("button", { name: "Apply Folder" }));

      await waitFor(() => {
        const patchCall = calls.find(
          (call) => call.method === "PATCH" && call.path === "/api/v1/system/settings",
        );
        expect(patchCall).toBeDefined();
        expect(patchCall?.body).toEqual({ models_dir: targetModelsDir });
      });

      expect(
        await within(dialog).findByText(
          "Models folder set to D:\\RigSlateModels (420.0 GiB free).",
        ),
      ).toBeInTheDocument();
      expect(
        await within(dialog).findByText("420.0 GiB free - Drive Ready"),
      ).toBeInTheDocument();

      // 1-click Download Starter Pack for My GPU queues every missing starter pack model
      const downloadStarterBtn = within(dialog).getByRole("button", {
        name: /Download Starter Pack for My GPU \(8\.75 GiB\)/i,
      });
      await user.click(downloadStarterBtn);

      await waitFor(() => {
        const downloadPaths = calls
          .filter((call) => call.method === "POST" && call.path.endsWith("/download"))
          .map((call) => call.path);
        expect(downloadPaths).toEqual([
          "/api/v1/models/wan22_i2v_14b_fp8/download",
          "/api/v1/models/umt5_xxl_fp8/download",
          "/api/v1/models/wan21_vae_bf16/download",
          "/api/v1/models/wan_cam_dolly_in_v1/download",
        ]);
      });

      expect(
        await within(dialog).findByText(
          /Queued 4 files for 16 GB Standard Pack \(720p\)\./i,
        ),
      ).toBeInTheDocument();
    });
  });

  describe("WelcomeHero templates, Prompt Polish, and PromptToFilmModal prefill", () => {
    it("renders 3 starter templates, populates prompt and visual style, polishes prompt with cues, and reverts to original", async () => {
      const user = userEvent.setup();
      const animeTemplate = WELCOME_STARTER_TEMPLATES[2];
      expect(animeTemplate).toBeDefined();
      if (!animeTemplate) {
        return;
      }

      const polishedText =
        "Theatrical 2D cel-shaded anime film scene of a sleek silver commuter train gliding across a turquoise ocean viaduct at twilight with crisp reflections and parallax evening clouds.";
      const { calls } = setupC6MockServer({
        polishedResponse: {
          polished_prompt: polishedText,
          visual_style: "anime_2d",
          added_cues: [
            "Crisp cel-shaded reflections",
            "Twilight parallax clouds",
            "Steady truck-right camera rail",
          ],
        },
      });

      const onPlanAndDirect = vi.fn<(payload: WelcomeHeroLaunchPayload) => void>();

      render(
        <WelcomeHero
          onPlanAndDirect={onPlanAndDirect}
          onUploadStartFrame={vi.fn()}
          onOpenGpuSetup={vi.fn()}
          activeTierLabel="Standard 16 GB (720p)"
          engineModeLabel="Local ComfyUI"
        />,
      );

      // All 3 one-click starter templates are rendered
      const templatesGroup = screen.getByRole("group", {
        name: "One-click starter templates",
      });
      const templateButtons = within(templatesGroup).getAllByRole("button");
      expect(templateButtons).toHaveLength(3);
      expect(within(templatesGroup).getByText("Dark Fantasy Dragon")).toBeInTheDocument();
      expect(within(templatesGroup).getByText("Mediterranean Coastline")).toBeInTheDocument();
      expect(within(templatesGroup).getByText("Anime Seaside Train")).toBeInTheDocument();

      // Clicking Anime Seaside Train fills prompt and switches visual style to anime_2d
      await user.click(screen.getByTestId("welcome-hero-template-anime_seaside_train"));

      const promptInput = screen.getByTestId("welcome-hero-prompt-input");
      expect(promptInput).toHaveValue(animeTemplate.prompt);
      expect(screen.getByTestId("welcome-hero-style-anime_2d")).toHaveAttribute(
        "aria-pressed",
        "true",
      );
      expect(screen.getByTestId("welcome-hero-style-live_action_realism")).toHaveAttribute(
        "aria-pressed",
        "false",
      );

      // Clicking Polish Prompt calls POST /api/v1/director/polish-prompt and renders added cues
      await user.click(screen.getByTestId("welcome-hero-polish-btn"));

      await waitFor(() => {
        const polishCall = calls.find(
          (call) =>
            call.method === "POST" && call.path === "/api/v1/director/polish-prompt",
        );
        expect(polishCall).toBeDefined();
        expect(polishCall?.body).toEqual({
          prompt: animeTemplate.prompt,
          visual_style: "anime_2d",
          camera_preset_id: "truck_right",
        });
      });

      await waitFor(() => {
        expect(promptInput).toHaveValue(polishedText);
      });

      const polishResultBox = screen.getByTestId("welcome-hero-polish-result");
      expect(within(polishResultBox).getByText("Cinematography cues added")).toBeInTheDocument();
      expect(within(polishResultBox).getByText("Crisp cel-shaded reflections")).toBeInTheDocument();
      expect(within(polishResultBox).getByText("Twilight parallax clouds")).toBeInTheDocument();
      expect(
        within(polishResultBox).getByText("Steady truck-right camera rail"),
      ).toBeInTheDocument();

      // Clicking Revert restores the original prompt and clears the cues banner
      await user.click(screen.getByTestId("welcome-hero-polish-revert-btn"));
      expect(promptInput).toHaveValue(animeTemplate.prompt);
      expect(screen.queryByTestId("welcome-hero-polish-result")).not.toBeInTheDocument();

      // Clicking Plan & Direct Film invokes callback with prompt and visual style
      await user.click(screen.getByTestId("welcome-hero-direct-btn"));
      expect(onPlanAndDirect).toHaveBeenCalledWith({
        prompt: animeTemplate.prompt,
        visualStyle: "anime_2d",
        title: "Anime Seaside Train",
        targetDurationSec: 10,
      });
    });

    it("launches PromptToFilmModal prefilled with the selected WelcomeHero prompt and visual style inside StudioShell", async () => {
      const user = userEvent.setup();
      window.localStorage.setItem(ONBOARDING_DISMISSED_KEY, "1");

      const animeTemplate = WELCOME_STARTER_TEMPLATES[2];
      expect(animeTemplate).toBeDefined();
      if (!animeTemplate) {
        return;
      }

      setupC6MockServer({
        initialStatus: makeLocal16GbStatus({ setup_completed: true }),
        installedModelIds: [
          "wan22_i2v_14b_fp8",
          "umt5_xxl_fp8",
          "wan21_vae_bf16",
          "wan_cam_dolly_in_v1",
        ],
        projects: [makeEmptyProject()],
      });
      const queryClient = createTestQueryClient();

      renderWithQueryClient(<StudioShell />, queryClient);

      const hero = await screen.findByTestId("welcome-hero");
      await user.click(within(hero).getByTestId("welcome-hero-template-anime_seaside_train"));
      await user.click(within(hero).getByTestId("welcome-hero-direct-btn"));

      const filmDialog = await screen.findByRole("dialog", {
        name: "Prompt-to-Film Director",
      });

      expect(within(filmDialog).getByTestId("director-prompt-input")).toHaveValue(
        animeTemplate.prompt,
      );
      expect(within(filmDialog).getByTestId("director-style-select")).toHaveValue("anime_2d");
      expect(within(filmDialog).getByTestId("director-title-input")).toHaveValue(
        "Anime Seaside Train",
      );
      expect(within(filmDialog).getByTestId("director-length-10")).toHaveAttribute(
        "aria-pressed",
        "true",
      );
    });
  });

  describe("ModelManagerView disk meter, folder switcher, and Delete Unused Models cleanup", () => {
    it("displays free disk space meter, low-disk badge, and updates drive via inline Models folder switcher", async () => {
      const user = userEvent.setup();
      const targetDir = "E:\\FastNVMe\\RigSlateModels";
      const lowDiskStatus = makeLocal16GbStatus({
        models_dir: "C:\\RigSlateModels",
        hardware: {
          ...makeLocal16GbStatus().hardware,
          disk_free_gb: 12.0,
        },
      });
      const { calls } = setupC6MockServer({
        initialStatus: lowDiskStatus,
        installedModelIds: [
          "wan22_i2v_14b_fp8",
          "umt5_xxl_fp8",
          "wan21_vae_bf16",
          "wan_cam_dolly_in_v1",
        ],
        diskFreeBytes: 12 * GIB,
        diskTotalBytes: 256 * GIB,
        diskFreeByModelsDir: {
          [targetDir]: 240 * GIB,
        },
      });
      const queryClient = createTestQueryClient();

      renderWithQueryClient(<ModelManagerView systemStatus={lowDiskStatus} />, queryClient);

      // Low-disk warning badge and disk space meter
      expect(await screen.findByText("Low Disk (< 25 GB free)")).toBeInTheDocument();
      const diskMeter = screen.getByRole("progressbar", {
        name: "Models drive disk space meter",
      });
      expect(diskMeter).toBeInTheDocument();
      expect(screen.getByText("12.00 GB free")).toBeInTheDocument();
      expect(screen.getByText("Available: 12.00 GB")).toBeInTheDocument();

      // Inline Models folder switcher calls PATCH /api/v1/system/settings with models_dir
      const modelsDirInput = screen.getByLabelText("Models Cache Dir");
      await user.clear(modelsDirInput);
      await user.type(modelsDirInput, targetDir);
      await user.click(screen.getByRole("button", { name: "Apply Folder" }));

      await waitFor(() => {
        const patchCall = calls.find(
          (call) => call.method === "PATCH" && call.path === "/api/v1/system/settings",
        );
        expect(patchCall).toBeDefined();
        expect(patchCall?.body).toEqual({ models_dir: targetDir });
      });

      expect(
        await screen.findByText(`Models folder switched to ${targetDir}.`),
      ).toBeInTheDocument();

      await waitFor(() => {
        expect(screen.getByText("240.00 GB free")).toBeInTheDocument();
        expect(screen.queryByText("Low Disk (< 25 GB free)")).not.toBeInTheDocument();
      });
    });

    it("runs Delete Unused Models inline dry-run confirmation and executes cleanup with dry_run: false", async () => {
      const user = userEvent.setup();
      const status = makeLocal16GbStatus({
        hardware: {
          ...makeLocal16GbStatus().hardware,
          disk_free_gb: 18.0,
        },
      });
      const { calls } = setupC6MockServer({
        initialStatus: status,
        installedModelIds: [
          "wan22_i2v_14b_fp8",
          "umt5_xxl_fp8",
          "wan21_vae_bf16",
          "wan_cam_dolly_in_v1",
          "wan22_i2v_5b_q4",
          "mmaudio_large_v2",
        ],
        diskFreeBytes: 18 * GIB,
        diskTotalBytes: 256 * GIB,
      });
      const queryClient = createTestQueryClient();

      renderWithQueryClient(<ModelManagerView systemStatus={status} />, queryClient);

      const deleteUnusedBtn = await screen.findByRole("button", {
        name: "Delete Unused Models (2)",
      });
      expect(screen.getByText("Low Disk (< 25 GB free)")).toBeInTheDocument();

      await user.click(deleteUnusedBtn);

      // Dry-run request runs immediately on opening the inline confirmation region
      await waitFor(() => {
        const dryRunCall = calls.find(
          (call) =>
            call.method === "POST" && call.path === "/api/v1/models/cleanup-unused",
        );
        expect(dryRunCall).toBeDefined();
        expect(dryRunCall?.body).toEqual({
          tier_id: "tier_std_16g",
          dry_run: true,
        });
      });

      const confirmRegion = screen.getByRole("region", {
        name: "Delete unused models confirmation",
      });
      expect(
        await within(confirmRegion).findByText(
          "Remove 2 unused optional models and reclaim 5.50 GB?",
        ),
      ).toBeInTheDocument();
      expect(within(confirmRegion).getByText("4 protected")).toBeInTheDocument();
      expect(within(confirmRegion).getByText("Wan 2.2 5B I2V Q4_K_M")).toBeInTheDocument();
      expect(within(confirmRegion).getByText("MMAudio Large V2 Foley")).toBeInTheDocument();

      // Confirm deletion sends POST /api/v1/models/cleanup-unused with dry_run: false
      await user.click(
        within(confirmRegion).getByRole("button", {
          name: "Confirm Delete (5.50 GB)",
        }),
      );

      await waitFor(() => {
        const executeCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === "/api/v1/models/cleanup-unused" &&
            (call.body as ModelCleanupUnusedRequest | undefined)?.dry_run === false,
        );
        expect(executeCall).toBeDefined();
        expect(executeCall?.body).toEqual({
          tier_id: "tier_std_16g",
          dry_run: false,
        });
      });

      expect(
        await screen.findByText(
          "Removed 2 unused optional models and reclaimed 5.50 GB. Active starter pack weights preserved.",
        ),
      ).toBeInTheDocument();

      // Inline confirmation closes and disk/count UI reflects updated state
      await waitFor(() => {
        expect(
          screen.queryByRole("region", {
            name: "Delete unused models confirmation",
          }),
        ).not.toBeInTheDocument();
      });

      expect(await screen.findByText("23.50 GB free")).toBeInTheDocument();
      expect(
        screen.getByRole("button", { name: "Delete Unused Models" }),
      ).toBeInTheDocument();
      expect(
        screen.getByRole("button", { name: "Recommended Pack Ready" }),
      ).toBeDisabled();
    });
  });
});
