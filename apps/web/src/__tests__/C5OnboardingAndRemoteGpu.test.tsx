import { QueryClient, QueryClientProvider, notifyManager } from "@tanstack/react-query";
import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  DiskUsageBreakdown,
  ModelStatus,
  StarterPackSummary,
} from "../api/modelsClient";
import { StudioTopBar } from "../components/layout/StudioTopBar";
import { ModelManagerView } from "../components/models/ModelManagerView";
import { SetupWizardModal } from "../components/models/SetupWizardModal";
import type {
  Project,
  RemoteEngineTestRequest,
  RemoteEngineTestResult,
  SettingsUpdate,
  SystemStatus,
} from "../types/api";

interface RecordedHttpCall {
  method: string;
  path: string;
  body: unknown;
}

const REMOTE_COLAB_URL = "https://colab-gpu.trycloudflare.com";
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

function makeProject(): Project {
  return {
    id: "proj-c5-1",
    name: "Remote GPU Studio Test",
    slug: "remote-gpu-studio-test",
    root_dir: "D:/RigSlate/projects/remote-gpu-studio-test",
    default_aspect_ratio: "16:9",
    default_fps: 24,
    created_at: "2026-05-01T10:00:00Z",
    updated_at: "2026-05-01T10:00:00Z",
  };
}

function makeGtx1660TiStatus(overrides: Partial<SystemStatus> = {}): SystemStatus {
  const base: SystemStatus = {
    version: "0.2.0",
    engine: {
      engine_id: "comfyui",
      connected: true,
      url: "http://127.0.0.1:8188",
      managed: true,
      vram_used_mb: 1024,
      vram_total_mb: 6144,
      missing_nodes: [],
      allow_lan_engine: false,
    },
    hardware: {
      gpu_name: "NVIDIA GeForce GTX 1660 Ti",
      vram_total_mb: 6144,
      vram_free_mb: 5120,
      effective_vram_mb: 5222,
      ram_total_gb: 16,
      disk_free_gb: 120.0,
      platform: "win32",
      detected_tier: "tier_low_8g",
      active_tier: "tier_low_8g",
      tier_overridden: false,
      ffmpeg_available: true,
      ffprobe_available: true,
      below_minimum_vram: true,
      minimum_vram_warning:
        "Local video rendering requires at least 8 GB VRAM. Detected NVIDIA GeForce GTX 1660 Ti (6.0 GB) is below the 8 GB minimum.",
    },
    projects_root: "D:/RigSlate/projects",
    models_dir: "D:/RigSlate/models",
    setup_completed: false,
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

function make16GbWorkstationStatus(overrides: Partial<SystemStatus> = {}): SystemStatus {
  const base: SystemStatus = {
    version: "0.2.0",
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
    projects_root: "D:/RigSlate/projects",
    models_dir: "D:/RigSlate/models",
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

interface CatalogFixtureOptions {
  installedModelIds?: readonly string[];
  diskFreeBytes?: number;
}

function makeCatalogFixtures(options: CatalogFixtureOptions = {}): {
  models: ModelStatus[];
  diskUsage: DiskUsageBreakdown;
  starterPacks: StarterPackSummary[];
} {
  const installedSet = new Set(options.installedModelIds ?? ["wan21_vae_bf16"]);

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
      sha256: "a".repeat(64),
      license: "Apache-2.0",
      requires_auth: false,
      min_vram_gb,
      tiers,
      installed,
      status: installed ? "installed" : "not_installed",
      local_rel_path: installed ? `${kind}/${filename}` : null,
      installed_size_bytes: installed ? size_bytes : 0,
      verified_at: installed ? "2026-05-01T10:00:00Z" : null,
      bytes_done: installed ? size_bytes : 0,
      bytes_total: size_bytes,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    };
  };

  const models: ModelStatus[] = [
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
  ];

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

    const remaining_download_bytes = Math.max(0, total_size_bytes - installed_size_bytes);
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
      remaining_download_bytes,
      ready: model_ids.length > 0 && installed_count === model_ids.length,
    };
  };

  const starterPacks: StarterPackSummary[] = [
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

  const byKind: Record<string, number> = {};
  let totalInstalledBytes = 0;
  let installedModelCount = 0;
  for (const model of models) {
    if (model.installed) {
      totalInstalledBytes += model.size_bytes;
      installedModelCount += 1;
      byKind[model.kind] = (byKind[model.kind] ?? 0) + model.size_bytes;
    }
  }

  const diskUsage: DiskUsageBreakdown = {
    models_dir: "D:/RigSlate/models",
    by_kind: byKind,
    total_installed_bytes: totalInstalledBytes,
    partial_downloads_bytes: 0,
    disk_free_bytes: options.diskFreeBytes ?? 120 * GIB,
    disk_total_bytes: 500 * GIB,
    installed_model_count: installedModelCount,
  };

  return { models, diskUsage, starterPacks };
}

interface MockServerOptions extends CatalogFixtureOptions {
  initialStatus: SystemStatus;
  remoteTestResult?: RemoteEngineTestResult;
}

function setupC5ApiMock(options: MockServerOptions) {
  const catalog = makeCatalogFixtures(options);
  let statusState = options.initialStatus;
  const calls: RecordedHttpCall[] = [];

  const defaultRemoteTestResult: RemoteEngineTestResult =
    options.remoteTestResult ?? {
      reachable: true,
      url: REMOTE_COLAB_URL,
      latency_ms: 42,
      gpu_name: "NVIDIA RTX PRO 6000",
      vram_total_mb: 98304,
      vram_free_mb: 95232,
      node_count: 148,
      error: null,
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

    if (method === "GET" && url.pathname === "/api/v1/system/status") {
      return jsonResponse(statusState);
    }

    if (method === "POST" && url.pathname === "/api/v1/system/engine/test-connection") {
      const request = (parsedBody ?? {}) as RemoteEngineTestRequest;
      return jsonResponse({
        ...defaultRemoteTestResult,
        url: request.engine_url || defaultRemoteTestResult.url,
      });
    }

    if (method === "PATCH" && url.pathname === "/api/v1/system/settings") {
      const patch = (parsedBody ?? {}) as SettingsUpdate;
      const nextTier = patch.clear_tier_override
        ? statusState.hardware.detected_tier
        : (patch.hardware_tier_override ?? statusState.hardware.active_tier);
      statusState = {
        ...statusState,
        projects_root: patch.projects_root ?? statusState.projects_root,
        models_dir: patch.models_dir ?? statusState.models_dir,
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
        },
      };
      return jsonResponse(statusState);
    }

    if (method === "GET" && url.pathname === "/api/v1/models") {
      return jsonResponse(catalog.models);
    }

    if (method === "GET" && url.pathname === "/api/v1/models/disk-usage") {
      return jsonResponse(catalog.diskUsage);
    }

    if (method === "GET" && url.pathname === "/api/v1/models/starter-packs") {
      return jsonResponse(catalog.starterPacks);
    }

    const downloadMatch = /^\/api\/v1\/models\/([^/]+)\/download$/.exec(url.pathname);
    if (method === "POST" && downloadMatch && downloadMatch[1]) {
      const modelId = decodeURIComponent(downloadMatch[1]);
      const target = catalog.models.find((model) => model.model_id === modelId);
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
  return { fetchMock, calls, catalog };
}

describe("Cycle 5 Onboarding, Remote GPU Connect, and Recommended Starter Packs", () => {
  let consoleErrorSpy: ReturnType<typeof vi.spyOn>;
  let originalScrollIntoViewDescriptor: PropertyDescriptor | undefined;

  beforeEach(() => {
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

  describe("SetupWizardModal below-8-GB GPU guidance and Remote / Colab GPU flow", () => {
    it("shows the under-8-GB warning alert for a 6 GB GTX 1660 Ti, focuses remote URL input, tests connection, and saves remote GPU settings", async () => {
      const user = userEvent.setup();
      const status = makeGtx1660TiStatus();
      const { calls } = setupC5ApiMock({ initialStatus: status });
      const queryClient = createTestQueryClient();
      const onComplete = vi.fn<(updated: SystemStatus) => void>();
      const onClose = vi.fn();

      renderWithQueryClient(
        <SetupWizardModal
          open={true}
          systemStatus={status}
          onComplete={onComplete}
          onClose={onClose}
        />,
        queryClient,
      );

      const dialog = screen.getByRole("dialog", {
        name: "Workstation Hardware & Storage Setup",
      });

      const belowMinAlert = within(dialog).getByRole("alert");
      expect(
        within(belowMinAlert).getByText("Local GPU Below 8 GB VRAM Minimum"),
      ).toBeInTheDocument();
      expect(belowMinAlert).toHaveTextContent("NVIDIA GeForce GTX 1660 Ti");
      expect(belowMinAlert).toHaveTextContent("below the 8 GB minimum");

      const connectRemoteBtn = within(belowMinAlert).getByRole("button", {
        name: "Connect Remote / Colab GPU",
      });
      const mockPreviewBtn = within(belowMinAlert).getByRole("button", {
        name: "Switch to Mock Preview Mode",
      });
      expect(connectRemoteBtn).toBeInTheDocument();
      expect(mockPreviewBtn).toBeInTheDocument();

      // Collapse the Remote / Colab section first to verify the alert CTA expands and focuses it.
      const remoteSectionToggle = within(dialog).getByRole("button", {
        name: /Remote \/ Colab GPU Connect/i,
      });
      expect(remoteSectionToggle).toHaveAttribute("aria-expanded", "true");
      await user.click(remoteSectionToggle);
      expect(remoteSectionToggle).toHaveAttribute("aria-expanded", "false");

      await user.click(connectRemoteBtn);
      expect(remoteSectionToggle).toHaveAttribute("aria-expanded", "true");

      const remoteUrlInput = within(dialog).getByLabelText("Remote ComfyUI Endpoint URL");
      await waitFor(() => {
        expect(remoteUrlInput).toHaveFocus();
      });

      await user.clear(remoteUrlInput);
      await user.type(remoteUrlInput, REMOTE_COLAB_URL);

      const allowLanCheckbox = within(dialog).getByRole("checkbox", {
        name: /Allow non-loopback \/ remote GPU URL/i,
      });
      expect(allowLanCheckbox).toBeChecked();

      await user.click(within(dialog).getByRole("button", { name: "Test Connection" }));

      await waitFor(() => {
        const testCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === "/api/v1/system/engine/test-connection",
        );
        expect(testCall).toBeDefined();
        expect(testCall?.body).toEqual({
          engine_url: REMOTE_COLAB_URL,
          allow_lan_engine: true,
        });
      });

      expect(await within(dialog).findByText("Engine Reachable")).toBeInTheDocument();
      expect(within(dialog).getByText("42 ms")).toBeInTheDocument();
      expect(within(dialog).getByText(/NVIDIA RTX PRO 6000/i)).toBeInTheDocument();
      expect(within(dialog).getByText(/96\.0 GB VRAM/i)).toBeInTheDocument();
      expect(within(dialog).getByText(/148 nodes/i)).toBeInTheDocument();

      await user.click(
        within(dialog).getByRole("button", { name: "Save & Connect Remote GPU" }),
      );

      await waitFor(() => {
        const patchCall = calls.find(
          (call) => call.method === "PATCH" && call.path === "/api/v1/system/settings",
        );
        expect(patchCall).toBeDefined();
        expect(patchCall?.body).toMatchObject({
          engine_url: REMOTE_COLAB_URL,
          allow_lan_engine: true,
          managed_engine: false,
          setup_completed: true,
        });
      });

      expect(onComplete).toHaveBeenCalledWith(
        expect.objectContaining({
          setup_completed: true,
          engine: expect.objectContaining({
            url: REMOTE_COLAB_URL,
            allow_lan_engine: true,
            managed: false,
          }),
        }),
      );
      expect(onClose).toHaveBeenCalledTimes(1);
    });

    it("switches directly to Mock Preview Mode from the under-8-GB alert", async () => {
      const user = userEvent.setup();
      const status = makeGtx1660TiStatus();
      const { calls } = setupC5ApiMock({ initialStatus: status });
      const queryClient = createTestQueryClient();
      const onComplete = vi.fn<(updated: SystemStatus) => void>();

      renderWithQueryClient(
        <SetupWizardModal open={true} systemStatus={status} onComplete={onComplete} />,
        queryClient,
      );

      const alert = screen.getByRole("alert");
      await user.click(
        within(alert).getByRole("button", { name: "Switch to Mock Preview Mode" }),
      );

      await waitFor(() => {
        const patchCall = calls.find(
          (call) => call.method === "PATCH" && call.path === "/api/v1/system/settings",
        );
        expect(patchCall).toBeDefined();
        expect(patchCall?.body).toMatchObject({
          managed_engine: false,
          allow_lan_engine: false,
          setup_completed: true,
        });
      });

      expect(onComplete).toHaveBeenCalledTimes(1);
    });
  });

  describe("SetupWizardModal Section 3 1-click Download Recommended Pack", () => {
    it("shows a pre-flight low-disk warning when disk_free_gb is below pack size and queues only missing starter pack models on confirmation", async () => {
      const user = userEvent.setup();
      const lowDiskStatus = makeGtx1660TiStatus({
        hardware: {
          ...makeGtx1660TiStatus().hardware,
          disk_free_gb: 3.5,
        },
      });
      const { calls } = setupC5ApiMock({
        initialStatus: lowDiskStatus,
        installedModelIds: ["wan21_vae_bf16"],
        diskFreeBytes: 3.5 * GIB,
      });
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <SetupWizardModal open={true} systemStatus={lowDiskStatus} />,
        queryClient,
      );

      const dialog = screen.getByRole("dialog", {
        name: "Workstation Hardware & Storage Setup",
      });

      expect(
        await within(dialog).findByText(
          /Low disk space: current volume reports 3\.5 GiB free, which is less than the 6\.00 GiB starter pack size\./i,
        ),
      ).toBeInTheDocument();

      const downloadPackBtn = within(dialog).getByRole("button", {
        name: "Download Recommended Pack for My GPU",
      });
      await user.click(downloadPackBtn);

      // First click triggers confirmation gate without queuing downloads yet.
      const downloadAnywayBtn = within(dialog).getByRole("button", {
        name: "Download Anyway",
      });
      expect(downloadAnywayBtn).toBeInTheDocument();
      expect(
        calls.filter((call) => call.path.endsWith("/download")),
      ).toHaveLength(0);

      await user.click(downloadAnywayBtn);

      await waitFor(() => {
        const downloadPaths = calls
          .filter((call) => call.method === "POST" && call.path.endsWith("/download"))
          .map((call) => call.path);
        expect(downloadPaths).toEqual([
          "/api/v1/models/wan22_i2v_5b_q4/download",
          "/api/v1/models/umt5_xxl_fp8/download",
        ]);
      });

      expect(
        await within(dialog).findByText(
          /Queued 2 files for 8 GB Low-VRAM Pack \(480p\)\./i,
        ),
      ).toBeInTheDocument();
    });
  });

  describe("StudioTopBar Engine Diagnostics Popover", () => {
    it("displays Under 8 GB Min badge, exposes Remote / Colab GPU Connect inputs, and invokes test and save callbacks", async () => {
      const user = userEvent.setup();
      const status = makeGtx1660TiStatus();
      const testResult: RemoteEngineTestResult = {
        reachable: true,
        url: REMOTE_COLAB_URL,
        latency_ms: 38,
        gpu_name: "NVIDIA RTX PRO 6000",
        vram_total_mb: 98304,
        vram_free_mb: 94208,
        node_count: 148,
        error: null,
      };

      const onTestEngineConnection = vi.fn<
        (payload: RemoteEngineTestRequest) => Promise<RemoteEngineTestResult>
      >(async () => testResult);
      const onSaveRemoteEngine = vi.fn<
        (payload: SettingsUpdate) => Promise<SystemStatus>
      >(async (payload) => ({
        ...status,
        engine: {
          ...status.engine,
          url: payload.engine_url ?? status.engine.url,
          allow_lan_engine: payload.allow_lan_engine ?? true,
          managed: payload.managed_engine ?? false,
        },
      }));

      render(
        <StudioTopBar
          projects={[makeProject()]}
          activeProjectId="proj-c5-1"
          onSelectProject={vi.fn()}
          onCreateProject={vi.fn()}
          activeTab="studio"
          onSelectTab={vi.fn()}
          leftPaneOpen={true}
          rightPaneOpen={true}
          onToggleLeftPane={vi.fn()}
          onToggleRightPane={vi.fn()}
          systemStatus={status}
          onChangeTierOverride={vi.fn()}
          onFlushVram={vi.fn()}
          onRestartEngine={vi.fn()}
          onOpenSetupWizard={vi.fn()}
          onTestEngineConnection={onTestEngineConnection}
          onSaveRemoteEngine={onSaveRemoteEngine}
        />,
      );

      const hardwarePill = screen.getByRole("button", {
        name: /NVIDIA GeForce GTX 1660 Ti/i,
      });
      await user.click(hardwarePill);

      const popover = screen.getByRole("dialog", {
        name: "Hardware and engine diagnostics",
      });

      expect(within(popover).getByText("Engine Diagnostics")).toBeInTheDocument();
      expect(within(popover).getByText("Under 8 GB Min")).toBeInTheDocument();
      expect(
        within(popover).getByText(/Local GPU is under 8 GB VRAM\./i),
      ).toBeInTheDocument();

      const remoteUrlInput = within(popover).getByLabelText(
        "ComfyUI URL (Colab, Tunnel, or LAN)",
      );
      await user.clear(remoteUrlInput);
      await user.type(remoteUrlInput, REMOTE_COLAB_URL);

      const allowLanCheckbox = within(popover).getByRole("checkbox", {
        name: "Allow non-loopback / remote GPU URL",
      });
      expect(allowLanCheckbox).toBeChecked();

      await user.click(within(popover).getByRole("button", { name: "Test Connection" }));

      await waitFor(() => {
        expect(onTestEngineConnection).toHaveBeenCalledWith({
          engine_url: REMOTE_COLAB_URL,
          allow_lan_engine: true,
        });
      });

      expect(await within(popover).findByText("Reachable")).toBeInTheDocument();
      expect(within(popover).getByText("38 ms")).toBeInTheDocument();
      expect(within(popover).getByText(/NVIDIA RTX PRO 6000/i)).toBeInTheDocument();
      expect(within(popover).getByText(/96\.0 GB VRAM/i)).toBeInTheDocument();
      expect(within(popover).getByText(/148 nodes/i)).toBeInTheDocument();

      await user.click(within(popover).getByRole("button", { name: "Save & Connect" }));

      await waitFor(() => {
        expect(onSaveRemoteEngine).toHaveBeenCalledWith({
          engine_url: REMOTE_COLAB_URL,
          allow_lan_engine: true,
          managed_engine: false,
        });
      });
    });
  });

  describe("ModelManagerView Recommended Pack for My GPU card", () => {
    it("displays active tier starter pack details and queues missing models on 1-click download", async () => {
      const user = userEvent.setup();
      const status = make16GbWorkstationStatus();
      const { calls } = setupC5ApiMock({
        initialStatus: status,
        installedModelIds: ["umt5_xxl_fp8", "wan21_vae_bf16"],
        diskFreeBytes: 180 * GIB,
      });
      const queryClient = createTestQueryClient();

      renderWithQueryClient(<ModelManagerView systemStatus={status} />, queryClient);

      const recommendedCard = await screen.findByRole("region", {
        name: "Recommended Pack for My GPU",
      });

      expect(within(recommendedCard).getByText("Standard 16 GB")).toBeInTheDocument();
      expect(
        within(recommendedCard).getByText(
          /Active tier bundle: 16 GB Standard Pack \(720p\) \(4 files, 8\.75 GiB total\)/i,
        ),
      ).toBeInTheDocument();
      expect(
        within(recommendedCard).getByText("Cached: 2 / 4 files"),
      ).toBeInTheDocument();

      const downloadBtn = within(recommendedCard).getByRole("button", {
        name: "Download Recommended Pack for My GPU",
      });
      expect(downloadBtn).toBeEnabled();

      await user.click(downloadBtn);

      await waitFor(() => {
        const downloadPaths = calls
          .filter((call) => call.method === "POST" && call.path.endsWith("/download"))
          .map((call) => call.path);
        expect(downloadPaths).toEqual([
          "/api/v1/models/wan22_i2v_14b_fp8/download",
          "/api/v1/models/wan_cam_dolly_in_v1/download",
        ]);
      });

      expect(
        await screen.findByText(/Queued 2 weights for 16 GB Standard Pack \(720p\)\./i),
      ).toBeInTheDocument();
    });

    it("shows Recommended Pack Ready when all active tier starter pack models are installed", async () => {
      const status = make16GbWorkstationStatus();
      setupC5ApiMock({
        initialStatus: status,
        installedModelIds: [
          "wan22_i2v_14b_fp8",
          "umt5_xxl_fp8",
          "wan21_vae_bf16",
          "wan_cam_dolly_in_v1",
        ],
        diskFreeBytes: 180 * GIB,
      });
      const queryClient = createTestQueryClient();

      renderWithQueryClient(<ModelManagerView systemStatus={status} />, queryClient);

      const recommendedCard = await screen.findByRole("region", {
        name: "Recommended Pack for My GPU",
      });

      expect(
        within(recommendedCard).getByText("Cached: 4 / 4 files"),
      ).toBeInTheDocument();

      const readyButton = within(recommendedCard).getByRole("button", {
        name: "Recommended Pack Ready",
      });
      expect(readyButton).toBeDisabled();
    });
  });
});
