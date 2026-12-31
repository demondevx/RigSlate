import { QueryClient, QueryClientProvider, notifyManager } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { type ReactElement, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  DiskUsageBreakdown,
  ModelStatus,
  StarterPackSummary,
} from "../api/modelsClient";
import { parseWsEventEnvelope } from "../api/ws";
import { ShotInspector } from "../components/inspector/ShotInspector";
import { ModelManagerView } from "../components/models/ModelManagerView";
import { StageViewport } from "../components/stage/StageViewport";
import { type RestoredTakeSettings, TakeBin } from "../components/stage/TakeBin";
import { RoughCutTimeline } from "../components/timeline/RoughCutTimeline";
import type {
  Asset,
  BatchRenderResponse,
  CameraPreset,
  HardwareTierId,
  Shot,
  ShotParams,
  SystemStatus,
  Take,
  TimelineExportRequest,
  TimelineExportResponse,
  TimelineState,
} from "../types/api";

interface RecordedHttpCall {
  method: string;
  path: string;
  body: unknown;
}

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
    audio_mode: "off",
    audio_prompt: "",
    auto_extend_count: 0,
    enable_audio: false,
    upscale_2x: false,
    interpolate_fps: 0,
    crop_box: null,
    camera_trajectory: null,
    source_video_asset_id: null,
    character_ref_asset_ids: [],
    simulate_oom: false,
    ...overrides,
  };
}

function makeShot(overrides: Partial<Shot> = {}): Shot {
  return {
    id: "shot-c3-1",
    project_id: "proj-c3",
    title: "Shot 01 - Rain Alley Push",
    sort_order: 0,
    start_frame_asset_id: "asset-sf-1",
    hero_take_id: "take-c3-1",
    prompt: "Camera glides forward through rain-soaked neon corridor",
    negative_prompt: "",
    preset_id: "dolly_push_in",
    params: makeShotParams(),
    created_at: "2026-03-10T10:00:00Z",
    updated_at: "2026-03-10T10:00:00Z",
    ...overrides,
  };
}

function makePreset(overrides: Partial<CameraPreset> = {}): CameraPreset {
  return {
    schema_version: "1.0",
    id: "dolly_push_in",
    name: "Dolly Push-In",
    category: "push_pull",
    description: "Forward camera dolly push toward subject.",
    preview_media: "/media/previews/dolly_push_in.mp4",
    engine_compat: ["wan22_i2v", "ltx_i2v"],
    control_mode: "camera_lora",
    lora: {
      model_id: "wan_cam_dolly_in_v1",
      filename: "wan_cam_dolly_in_v1.safetensors",
      download_url: "https://huggingface.co/example/wan_cam_dolly_in_v1.safetensors",
      sha256: "a".repeat(64),
      default_strength: 0.85,
      min_strength: 0.3,
      max_strength: 1.3,
    },
    prompt_directives: {
      prefix: "cinematic dolly push-in",
      suffix: "steady horizon",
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

function makeAsset(overrides: Partial<Asset> = {}): Asset {
  return {
    id: "asset-sf-1",
    project_id: "proj-c3",
    kind: "start_frame",
    rel_path: "assets/start_frames/frame_01.png",
    sha256: "a".repeat(64),
    width: 1280,
    height: 720,
    duration_ms: null,
    fps: null,
    file_size_bytes: 512_000,
    media_url: "/media/proj-c3/start_frames/frame_01.png",
    created_at: "2026-03-10T10:00:00Z",
    ...overrides,
  };
}

function makeTake(overrides: Partial<Take> = {}): Take {
  return {
    id: "take-c3-1",
    shot_id: "shot-c3-1",
    project_id: "proj-c3",
    asset_id: "asset-take-1",
    media_url: "/media/proj-c3/takes/take-c3-1.mp4",
    thumbnail_rel_path: "takes/take-c3-1.jpg",
    thumbnail_url: "/media/proj-c3/takes/take-c3-1.jpg",
    status: "completed",
    tier_profile: "tier_std_16g",
    engine_id: "comfyui",
    seed: 55101,
    workflow_hash: "b".repeat(64),
    resolved_params: {
      preset_id: "dolly_push_in",
      prompt: "Camera glides forward through rain-soaked neon corridor",
      requested_motion_intensity: 0.85,
      lens_mm: 35,
      speed_curve: "ease_in_out",
      quality_mode: "standard",
      duration_sec: 5,
      aspect_ratio: "16:9",
      fps: 16,
      audio_mode: "off",
    },
    error_code: null,
    error_message: null,
    suggested_fallback: null,
    peak_vram_mb: 10_240,
    render_duration_ms: 34_200,
    has_audio: false,
    audio_mean_volume_db: null,
    chain_group_id: null,
    chain_index: 0,
    created_at: "2026-03-10T10:05:00Z",
    started_at: "2026-03-10T10:05:02Z",
    completed_at: "2026-03-10T10:05:36Z",
    ...overrides,
  };
}

function makeSystemStatus(overrides: Partial<SystemStatus> = {}): SystemStatus {
  return {
    version: "0.3.0",
    engine: {
      engine_id: "comfyui",
      connected: true,
      url: "http://127.0.0.1:8188",
      managed: true,
      vram_used_mb: 2048,
      vram_total_mb: 16_384,
      missing_nodes: [],
    },
    hardware: {
      gpu_name: "NVIDIA RTX 4080",
      vram_total_mb: 16_384,
      vram_free_mb: 14_336,
      effective_vram_mb: 13_926,
      ram_total_gb: 32,
      disk_free_gb: 240.0,
      platform: "win32",
      detected_tier: "tier_std_16g",
      active_tier: "tier_std_16g",
      tier_overridden: false,
      ffmpeg_available: true,
      ffprobe_available: true,
    },
    projects_root: "D:/RigSlate/projects",
    models_dir: "D:/RigSlate/models",
    setup_completed: true,
    ...overrides,
  };
}

function makeAudioTimelineState(): TimelineState {
  const shot1 = makeShot({
    id: "shot-1",
    title: "Shot 01 - Rain Alley",
    sort_order: 0,
    hero_take_id: "take-1a",
    params: makeShotParams({
      duration_sec: 5,
      audio_mode: "mmaudio",
      enable_audio: true,
    }),
  });
  const take1a = makeTake({
    id: "take-1a",
    shot_id: "shot-1",
    seed: 11101,
    has_audio: true,
    audio_mean_volume_db: -18.4,
    media_url: "/media/proj-c3/takes/take-1a.mp4",
    thumbnail_url: "/media/proj-c3/takes/take-1a.jpg",
    resolved_params: {
      duration_sec: 5,
      fps: 16,
      audio_mode: "mmaudio",
      has_audio: true,
    },
  });

  const shot2 = makeShot({
    id: "shot-2",
    title: "Shot 02 - Silent Corridor",
    sort_order: 1,
    hero_take_id: "take-2a",
    params: makeShotParams({
      duration_sec: 3,
      audio_mode: "off",
      enable_audio: false,
    }),
  });
  const take2a = makeTake({
    id: "take-2a",
    shot_id: "shot-2",
    seed: 22201,
    has_audio: false,
    audio_mean_volume_db: null,
    media_url: "/media/proj-c3/takes/take-2a.mp4",
    thumbnail_url: "/media/proj-c3/takes/take-2a.jpg",
    resolved_params: {
      duration_sec: 3,
      fps: 16,
      audio_mode: "off",
      has_audio: false,
    },
  });

  const shot3 = makeShot({
    id: "shot-3",
    title: "Shot 03 - Unrendered Rooftop",
    sort_order: 2,
    hero_take_id: null,
    params: makeShotParams({ duration_sec: 5 }),
  });

  return {
    project_id: "proj-c3",
    default_aspect_ratio: "16:9",
    default_fps: 24,
    shots: [
      {
        shot: shot1,
        hero_take: take1a,
        completed_takes: [take1a],
        start_frame_url: "/media/proj-c3/start_frames/sf-1.png",
      },
      {
        shot: shot2,
        hero_take: take2a,
        completed_takes: [take2a],
        start_frame_url: "/media/proj-c3/start_frames/sf-2.png",
      },
      {
        shot: shot3,
        hero_take: null,
        completed_takes: [],
        start_frame_url: "/media/proj-c3/start_frames/sf-3.png",
      },
    ],
    exports: [],
  };
}

function makeModelCatalogWithAudio(): {
  models: ModelStatus[];
  diskUsage: DiskUsageBreakdown;
  starterPacks: StarterPackSummary[];
} {
  const models: ModelStatus[] = [
    {
      model_id: "wan22_i2v_14b_q5",
      name: "Wan 2.2 14B I2V Q5_K_M",
      kind: "dit",
      repo_id: "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
      filename: "wan22_i2v_14b_q5_k_m.gguf",
      target_subdir: "diffusion_models",
      download_url: "https://huggingface.co/example/wan22_i2v_14b_q5_k_m.gguf",
      mirror_urls: [],
      size_bytes: 5_368_709_120,
      sha256: "1".repeat(64),
      license: "Apache-2.0",
      requires_auth: false,
      min_vram_gb: 12,
      tiers: ["tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
      installed: true,
      status: "installed",
      local_rel_path: "diffusion_models/wan22_i2v_14b_q5_k_m.gguf",
      installed_size_bytes: 5_368_709_120,
      verified_at: "2026-03-01T10:00:00Z",
      bytes_done: 5_368_709_120,
      bytes_total: 5_368_709_120,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    },
    {
      model_id: "wan_cam_dolly_in_v1",
      name: "Dolly Push-In Camera LoRA",
      kind: "camera_lora",
      repo_id: "RigSlate/Wan-Camera-LoRAs",
      filename: "wan_cam_dolly_in_v1.safetensors",
      target_subdir: "loras",
      download_url: "https://huggingface.co/example/wan_cam_dolly_in_v1.safetensors",
      mirror_urls: [],
      size_bytes: 195_035_136,
      sha256: "2".repeat(64),
      license: "MIT",
      requires_auth: false,
      min_vram_gb: 8,
      tiers: ["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
      installed: true,
      status: "installed",
      local_rel_path: "loras/wan_cam_dolly_in_v1.safetensors",
      installed_size_bytes: 195_035_136,
      verified_at: "2026-03-01T10:02:00Z",
      bytes_done: 195_035_136,
      bytes_total: 195_035_136,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    },
    {
      model_id: "mmaudio_large_44k_v2",
      name: "MMAudio Large 44kHz v2",
      kind: "audio_gen",
      repo_id: "Kijai/MMAudio_safetensors",
      filename: "mmaudio_large_44k_v2_fp16.safetensors",
      target_subdir: "mmaudio",
      download_url: "https://huggingface.co/example/mmaudio_large_44k_v2_fp16.safetensors",
      mirror_urls: [],
      size_bytes: 1_288_490_189,
      sha256: "3".repeat(64),
      license: "MIT",
      requires_auth: false,
      min_vram_gb: 8,
      tiers: ["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
      installed: true,
      status: "installed",
      local_rel_path: "mmaudio/mmaudio_large_44k_v2_fp16.safetensors",
      installed_size_bytes: 1_288_490_189,
      verified_at: "2026-03-01T10:05:00Z",
      bytes_done: 1_288_490_189,
      bytes_total: 1_288_490_189,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    },
    {
      model_id: "mmaudio_synchformer_fp16",
      name: "MMAudio Synchformer Visual Encoder",
      kind: "audio_gen",
      repo_id: "Kijai/MMAudio_safetensors",
      filename: "mmaudio_synchformer_fp16.safetensors",
      target_subdir: "mmaudio",
      download_url: "https://huggingface.co/example/mmaudio_synchformer_fp16.safetensors",
      mirror_urls: [],
      size_bytes: 472_000_000,
      sha256: "4".repeat(64),
      license: "MIT",
      requires_auth: false,
      min_vram_gb: 8,
      tiers: ["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
      installed: false,
      status: "not_installed",
      local_rel_path: null,
      installed_size_bytes: 0,
      verified_at: null,
      bytes_done: 0,
      bytes_total: 472_000_000,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    },
  ];

  const diskUsage: DiskUsageBreakdown = {
    models_dir: "D:/RigSlate/models",
    by_kind: {
      dit: 5_368_709_120,
      camera_lora: 195_035_136,
      audio_gen: 1_288_490_189,
    },
    total_installed_bytes: 5_368_709_120 + 195_035_136 + 1_288_490_189,
    partial_downloads_bytes: 0,
    disk_free_bytes: 257_698_037_760,
    disk_total_bytes: 536_870_912_000,
    installed_model_count: 3,
  };

  const starterPacks: StarterPackSummary[] = [
    {
      tier_id: "tier_std_16g",
      name: "Standard 16 GB Pack",
      description: "720p I2V backbone plus synchronized audio weights.",
      min_vram_gb: 16,
      recommended_free_disk_gb: 30,
      model_ids: ["wan22_i2v_14b_q5", "mmaudio_large_44k_v2"],
      total_size_bytes: 5_368_709_120 + 1_288_490_189,
      total_size_gb: 6.2,
      installed_count: 2,
      installed_size_bytes: 5_368_709_120 + 1_288_490_189,
      remaining_download_bytes: 0,
      ready: true,
    },
  ];

  return { models, diskUsage, starterPacks };
}

function ShotInspectorHarness({
  initialParams,
  activeTierId = "tier_std_16g",
  onParamsPatch,
}: {
  initialParams?: Partial<ShotParams>;
  activeTierId?: HardwareTierId;
  onParamsPatch: (patch: Partial<ShotParams>) => void;
}) {
  const [params, setParams] = useState<ShotParams>(() =>
    makeShotParams(initialParams),
  );
  const [prompt, setPrompt] = useState("Neon street dolly push in rain");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [seedLocked, setSeedLocked] = useState(false);

  return (
    <ShotInspector
      shot={makeShot({ params })}
      preset={makePreset()}
      hasStartFrame={true}
      isRendering={false}
      isSaving={false}
      prompt={prompt}
      negativePrompt={negativePrompt}
      params={params}
      seedLocked={seedLocked}
      onPromptChange={setPrompt}
      onNegativePromptChange={setNegativePrompt}
      onParamsChange={(patch) => {
        onParamsPatch(patch);
        setParams((current) => ({ ...current, ...patch }));
      }}
      onToggleSeedLock={() => setSeedLocked((prev) => !prev)}
      onRandomizeSeed={vi.fn()}
      onOpenPresets={vi.fn()}
      onRender={vi.fn()}
      onRerollAndRender={vi.fn()}
      onDuplicateShot={vi.fn()}
      onDownloadLoraAndRender={vi.fn()}
      activeTierId={activeTierId}
    />
  );
}

describe("Cycle 3 Synchronized Audio and Shot Chaining Suite", () => {
  let consoleErrorSpy: ReturnType<typeof vi.spyOn>;
  let originalScrollToDescriptor: PropertyDescriptor | undefined;

  beforeEach(() => {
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

  describe("ShotInspector", () => {
    it("renders universal Audio Mode controls for non-LTX engines, enables MMAudio SFX with Sound / Audio Prompt, and falls back from LTX Native AV on backend switch", async () => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

      render(<ShotInspectorHarness onParamsPatch={onParamsPatch} />);

      const audioGroup = screen.getByRole("group", {
        name: "Audio synthesis mode",
      });
      const offButton = within(audioGroup).getByRole("button", { name: "Off" });
      const mmaudioButton = within(audioGroup).getByRole("button", {
        name: "MMAudio SFX",
      });
      const ltxNativeButton = within(audioGroup).getByRole("button", {
        name: "LTX Native AV",
      });

      expect(offButton).toBeEnabled();
      expect(offButton).toHaveAttribute("aria-pressed", "true");
      expect(mmaudioButton).toBeEnabled();
      expect(mmaudioButton).toHaveAttribute("aria-pressed", "false");
      expect(ltxNativeButton).toBeDisabled();
      expect(
        screen.queryByLabelText("Sound / Audio Prompt"),
      ).not.toBeInTheDocument();

      await user.click(mmaudioButton);
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        audio_mode: "mmaudio",
        enable_audio: true,
      });
      expect(mmaudioButton).toHaveAttribute("aria-pressed", "true");

      const audioPromptTextarea = screen.getByLabelText("Sound / Audio Prompt");
      expect(audioPromptTextarea).toBeInTheDocument();
      await user.type(audioPromptTextarea, "Rain on wet asphalt");
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        audio_prompt: "Rain on wet asphalt",
      });

      const backendSelect = screen.getByLabelText(
        "Inference Engine Backend",
      ) as HTMLSelectElement;
      await user.selectOptions(backendSelect, "ltx_i2v");
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        engine_backend: "ltx_i2v",
      });
      expect(ltxNativeButton).toBeEnabled();

      await user.click(ltxNativeButton);
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        audio_mode: "ltx_native",
        enable_audio: true,
      });
      expect(ltxNativeButton).toHaveAttribute("aria-pressed", "true");

      await user.selectOptions(backendSelect, "wan22_i2v");
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        engine_backend: "wan22_i2v",
        audio_mode: "mmaudio",
        enable_audio: true,
      });
      expect(mmaudioButton).toHaveAttribute("aria-pressed", "true");
      expect(ltxNativeButton).toBeDisabled();
    });

    it("emits auto_extend_count values 0, 1, 2, 5 for 1x/2x/3x/6x controls and updates chained duration readout", async () => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

      render(
        <ShotInspectorHarness
          initialParams={{ duration_sec: 5, auto_extend_count: 0 }}
          onParamsPatch={onParamsPatch}
        />,
      );

      const extendGroup = screen.getByRole("group", {
        name: "Auto-extend sequence length",
      });
      const btn1x = within(extendGroup).getByRole("button", { name: "1x" });
      const btn2x = within(extendGroup).getByRole("button", { name: "2x" });
      const btn3x = within(extendGroup).getByRole("button", { name: "3x" });
      const btn6x = within(extendGroup).getByRole("button", { name: "6x" });

      expect(btn1x).toHaveAttribute("aria-pressed", "true");
      expect(screen.getByText("Single clip")).toBeInTheDocument();

      await user.click(btn2x);
      expect(onParamsPatch).toHaveBeenLastCalledWith({ auto_extend_count: 1 });
      expect(btn2x).toHaveAttribute("aria-pressed", "true");
      expect(screen.getByText("~10s chained")).toBeInTheDocument();

      await user.click(btn3x);
      expect(onParamsPatch).toHaveBeenLastCalledWith({ auto_extend_count: 2 });
      expect(btn3x).toHaveAttribute("aria-pressed", "true");
      expect(screen.getByText("~15s chained")).toBeInTheDocument();

      await user.click(btn6x);
      expect(onParamsPatch).toHaveBeenLastCalledWith({ auto_extend_count: 5 });
      expect(btn6x).toHaveAttribute("aria-pressed", "true");
      expect(screen.getByText("~30s chained")).toBeInTheDocument();

      await user.click(btn1x);
      expect(onParamsPatch).toHaveBeenLastCalledWith({ auto_extend_count: 0 });
      expect(btn1x).toHaveAttribute("aria-pressed", "true");
      expect(screen.getByText("Single clip")).toBeInTheDocument();
    });
  });

  describe("StageViewport", () => {
    it("renders mute toggle, volume slider, audio badges (SFX/LTX AV/Silent), and 1-click Extend Shot invoking onExtendTake", async () => {
      const user = userEvent.setup();
      const onExtendTake = vi.fn<(take: Take) => void>();

      const sfxTake = makeTake({
        id: "take-sfx",
        has_audio: true,
        resolved_params: { duration_sec: 5, fps: 16, audio_mode: "mmaudio" },
      });
      const ltxTake = makeTake({
        id: "take-ltx",
        has_audio: true,
        resolved_params: { duration_sec: 5, fps: 16, audio_mode: "ltx_native" },
      });
      const silentTake = makeTake({
        id: "take-silent",
        has_audio: false,
        resolved_params: { duration_sec: 5, fps: 16, audio_mode: "off" },
      });

      const shot = makeShot({ hero_take_id: sfxTake.id });
      const startFrame = makeAsset();

      const { rerender } = render(
        <StageViewport
          shot={shot}
          presetName="Dolly Push-In"
          aspectRatio="16:9"
          startFrameAsset={startFrame}
          takes={[sfxTake, ltxTake, silentTake]}
          selectedTake={sfxTake}
          compareMode="off"
          onCompareModeChange={vi.fn()}
          cropperOpen={false}
          onCropperOpenChange={vi.fn()}
          onApplyCrop={vi.fn()}
          onResetCrop={vi.fn()}
          onUploadStartFrame={vi.fn()}
          onExtendTake={onExtendTake}
        />,
      );

      expect(screen.getByText("SFX")).toBeInTheDocument();

      const muteButton = screen.getByRole("button", { name: "Mute take audio" });
      expect(muteButton).toHaveAttribute("aria-pressed", "false");

      const volumeSlider = screen.getByRole("slider", {
        name: "Take audio volume",
      }) as HTMLInputElement;
      expect(volumeSlider.value).toBe("0.85");

      await user.click(muteButton);
      const unmuteButton = screen.getByRole("button", {
        name: "Unmute take audio",
      });
      expect(unmuteButton).toHaveAttribute("aria-pressed", "true");

      await user.click(unmuteButton);
      expect(
        screen.getByRole("button", { name: "Mute take audio" }),
      ).toHaveAttribute("aria-pressed", "false");

      fireEvent.change(volumeSlider, { target: { value: "0.4" } });
      expect(volumeSlider.value).toBe("0.4");

      const extendButton = screen.getByRole("button", {
        name: "Continue from Last Frame (Extend Shot)",
      });
      expect(extendButton).toHaveTextContent("Extend Shot");
      await user.click(extendButton);
      expect(onExtendTake).toHaveBeenCalledTimes(1);
      expect(onExtendTake).toHaveBeenCalledWith(sfxTake);

      rerender(
        <StageViewport
          shot={shot}
          presetName="Dolly Push-In"
          aspectRatio="16:9"
          startFrameAsset={startFrame}
          takes={[sfxTake, ltxTake, silentTake]}
          selectedTake={ltxTake}
          compareMode="off"
          onCompareModeChange={vi.fn()}
          cropperOpen={false}
          onCropperOpenChange={vi.fn()}
          onApplyCrop={vi.fn()}
          onResetCrop={vi.fn()}
          onUploadStartFrame={vi.fn()}
          onExtendTake={onExtendTake}
        />,
      );
      expect(screen.getByText("LTX AV")).toBeInTheDocument();

      rerender(
        <StageViewport
          shot={shot}
          presetName="Dolly Push-In"
          aspectRatio="16:9"
          startFrameAsset={startFrame}
          takes={[sfxTake, ltxTake, silentTake]}
          selectedTake={silentTake}
          compareMode="off"
          onCompareModeChange={vi.fn()}
          cropperOpen={false}
          onCropperOpenChange={vi.fn()}
          onApplyCrop={vi.fn()}
          onResetCrop={vi.fn()}
          onUploadStartFrame={vi.fn()}
          onExtendTake={onExtendTake}
        />,
      );
      expect(screen.getByText("Silent")).toBeInTheDocument();
    });
  });

  describe("TakeBin", () => {
    it("displays SFX/AV audio badges only for audible takes, triggers onExtendTake, and restores audio and autoExtendCount settings", async () => {
      const user = userEvent.setup();
      const onExtendTake = vi.fn<(take: Take) => void>();
      const onRestoreSettings = vi.fn<
        (take: Take, settings: RestoredTakeSettings) => void
      >();

      const sfxTake = makeTake({
        id: "take-bin-sfx",
        seed: 301,
        has_audio: true,
        resolved_params: {
          preset_id: "dolly_push_in",
          prompt: "Neon corridor walk",
          requested_motion_intensity: 0.9,
          lens_mm: 35,
          speed_curve: "ease_in_out",
          quality_mode: "standard",
          duration_sec: 5,
          aspect_ratio: "16:9",
          audio_mode: "mmaudio",
          audio_prompt: "Rain on wet pavement and low synth hum",
          auto_extend_count: 2,
        },
      });
      const ltxTake = makeTake({
        id: "take-bin-ltx",
        seed: 302,
        has_audio: true,
        resolved_params: {
          preset_id: "orbit_360",
          prompt: "Orbital reveal",
          lens_mm: 50,
          speed_curve: "linear",
          quality_mode: "high",
          duration_sec: 5,
          aspect_ratio: "16:9",
          audio_mode: "ltx_native",
          audio_prompt: "Ambient wind gust",
          auto_extend_count: 1,
        },
      });
      const silentTake = makeTake({
        id: "take-bin-silent",
        seed: 303,
        has_audio: false,
        resolved_params: {
          preset_id: "dolly_push_in",
          prompt: "Quiet room",
          lens_mm: 35,
          speed_curve: "ease_in_out",
          quality_mode: "fast_draft",
          duration_sec: 3,
          aspect_ratio: "16:9",
        },
      });

      render(
        <TakeBin
          takes={[sfxTake, ltxTake, silentTake]}
          shotTitle="Shot 01 - Rain Alley"
          selectedTakeId={sfxTake.id}
          heroTakeId={sfxTake.id}
          onSelectTake={vi.fn()}
          onToggleHero={vi.fn()}
          onSetCompareB={vi.fn()}
          onRestoreSettings={onRestoreSettings}
          onExtendTake={onExtendTake}
        />,
      );

      const sfxCard = screen.getByRole("article", { name: "Take T03" });
      const ltxCard = screen.getByRole("article", { name: "Take T02" });
      const silentCard = screen.getByRole("article", { name: "Take T01" });

      expect(
        within(sfxCard).getByLabelText("Take has synchronized audio"),
      ).toHaveTextContent("SFX");
      expect(
        within(ltxCard).getByLabelText("Take has synchronized audio"),
      ).toHaveTextContent("AV");
      expect(
        within(silentCard).queryByLabelText("Take has synchronized audio"),
      ).not.toBeInTheDocument();

      await user.click(
        within(sfxCard).getByRole("button", {
          name: "Continue from last frame of T03",
        }),
      );
      expect(onExtendTake).toHaveBeenCalledTimes(1);
      expect(onExtendTake).toHaveBeenCalledWith(sfxTake);

      await user.click(
        within(sfxCard).getByRole("button", {
          name: "Restore settings from T03",
        }),
      );
      expect(onRestoreSettings).toHaveBeenCalledWith(
        sfxTake,
        expect.objectContaining({
          seed: 301,
          audioMode: "mmaudio",
          audioPrompt: "Rain on wet pavement and low synth hum",
          autoExtendCount: 2,
        }),
      );

      await user.click(
        within(silentCard).getByRole("button", {
          name: "Restore settings from T01",
        }),
      );
      const silentCall = onRestoreSettings.mock.calls[1];
      expect(silentCall).toBeDefined();
      if (silentCall) {
        expect(silentCall[1].audioMode).toBeUndefined();
        expect(silentCall[1].audioPrompt).toBeUndefined();
        expect(silentCall[1].autoExtendCount).toBeUndefined();
      }
    });
  });

  describe("RoughCutTimeline", () => {
    it("renders real-audio mixing controls, Audio/Silent badges, Batch Render Storyboard notice, and exports with audio_crossfade_ms 300", async () => {
      const user = userEvent.setup();
      const calls: RecordedHttpCall[] = [];
      let timelineState = makeAudioTimelineState();

      const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
        const rawUrl =
          typeof input === "string"
            ? input
            : input instanceof URL
              ? input.href
              : input.url;
        const url = new URL(rawUrl, "http://127.0.0.1:3000");
        const method = (init?.method ?? "GET").toUpperCase();
        const body =
          typeof init?.body === "string" && init.body.length > 0
            ? (JSON.parse(init.body) as unknown)
            : undefined;
        calls.push({ method, path: url.pathname, body });

        if (method === "GET" && url.pathname === "/api/v1/projects/proj-c3/timeline") {
          return jsonResponse(timelineState);
        }

        if (method === "POST" && url.pathname === "/api/v1/projects/proj-c3/render-all") {
          const response: BatchRenderResponse = {
            project_id: "proj-c3",
            queued_count: 1,
            skipped_count: 2,
            queued_takes: [
              makeTake({
                id: "take-batch-3",
                shot_id: "shot-3",
                status: "queued",
                media_url: null,
              }),
            ],
            skipped_shots: [
              { shot_id: "shot-1", title: "Shot 01 - Rain Alley", reason: "has_hero" },
              { shot_id: "shot-2", title: "Shot 02 - Silent Corridor", reason: "has_hero" },
            ],
          };
          return jsonResponse(response, 202);
        }

        if (
          method === "POST" &&
          url.pathname === "/api/v1/projects/proj-c3/timeline/export"
        ) {
          const request = body as TimelineExportRequest;
          const exportAsset = makeAsset({
            id: "export-c3-1",
            kind: "timeline_export",
            rel_path: "exports/c3_mix.mp4",
            width: 1280,
            height: 720,
            duration_ms: 8000,
            fps: request.fps ?? 24,
            file_size_bytes: 4_100_000,
            media_url: "/media/proj-c3/exports/c3_mix.mp4",
          });
          timelineState = {
            ...timelineState,
            exports: [exportAsset, ...timelineState.exports],
          };
          const exportResponse: TimelineExportResponse = {
            asset: exportAsset,
            clip_count: request.clips.length,
            total_duration_ms: 8000,
            width: 1280,
            height: 720,
            fps: request.fps ?? 24,
            has_audio: request.include_audio_track ?? true,
            audio_crossfade_ms: request.audio_crossfade_ms ?? 150,
            audible_clip_count: 1,
            audio_mean_volume_db: -18.4,
            download_url: exportAsset.media_url,
          };
          return jsonResponse(exportResponse, 201);
        }

        return jsonResponse(
          { error_code: "NOT_FOUND", message: `Unhandled ${method} ${url.pathname}` },
          404,
        );
      });
      vi.stubGlobal("fetch", fetchMock);

      const queryClient = createTestQueryClient();
      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-c3"
          projectName="Cycle 3 Audio Cut"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      const sequenceList = await screen.findByRole("list", {
        name: "Rough-cut storyboard shot sequence",
      });
      const cards = within(sequenceList).getAllByRole("listitem");
      expect(cards).toHaveLength(3);
      const firstCard = cards[0];
      const secondCard = cards[1];
      if (!firstCard || !secondCard) {
        throw new Error("Expected first and second storyboard shot cards");
      }

      expect(within(firstCard).getByText("Audio")).toBeInTheDocument();
      expect(within(secondCard).getByText("Silent")).toBeInTheDocument();

      const mixCheckbox = screen.getByRole("checkbox", {
        name: "Mix real clip audio (auto-pad silent cuts)",
      }) as HTMLInputElement;
      expect(mixCheckbox.checked).toBe(true);

      const crossfadeSelect = screen.getByRole("combobox", {
        name: "Audio crossfade duration",
      }) as HTMLSelectElement;
      expect(crossfadeSelect.value).toBe("150");
      expect(
        Array.from(crossfadeSelect.options).map((option) => option.value),
      ).toEqual(["0", "150", "300"]);

      const batchButton = screen.getByRole("button", {
        name: "Batch render unrendered storyboard shots",
      });
      expect(batchButton).toHaveTextContent("Batch Render Storyboard");
      await user.click(batchButton);

      await waitFor(() => {
        expect(
          screen.getByText("Queued 1 shot in FIFO render queue (2 skipped)."),
        ).toBeInTheDocument();
      });
      expect(calls).toContainEqual({
        method: "POST",
        path: "/api/v1/projects/proj-c3/render-all",
        body: {
          only_missing_hero: true,
          skip_active: true,
        },
      });

      await user.selectOptions(crossfadeSelect, "300");
      expect(crossfadeSelect.value).toBe("300");

      await user.click(
        screen.getByRole("button", { name: "Export Rough-Cut Reel" }),
      );

      await waitFor(() => {
        expect(
          screen.getByText("Rough-cut reel exported and loaded into preview"),
        ).toBeInTheDocument();
      });

      const exportCall = calls.find(
        (call) =>
          call.method === "POST" &&
          call.path === "/api/v1/projects/proj-c3/timeline/export",
      );
      expect(exportCall).toEqual({
        method: "POST",
        path: "/api/v1/projects/proj-c3/timeline/export",
        body: {
          clips: [
            {
              shot_id: "shot-1",
              take_id: "take-1a",
              trim_in_ms: 0,
              trim_out_ms: 5000,
            },
            {
              shot_id: "shot-2",
              take_id: "take-2a",
              trim_in_ms: 0,
              trim_out_ms: 3000,
            },
          ],
          title: "rough_cut",
          fps: 24,
          include_audio_track: true,
          preserve_clip_audio: true,
          audio_crossfade_ms: 300,
          normalize_loudness: true,
        },
      });

      expect(screen.getAllByText("Real Audio Mix").length).toBeGreaterThan(0);
      expect(screen.getAllByText("300 ms XFade").length).toBeGreaterThan(0);
    });
  });

  describe("ModelManagerView", () => {
    it("renders Audio Models tab, filters to audio_gen models when selected, and shows Audio & Foley in disk usage breakdown", async () => {
      const user = userEvent.setup();
      const fixtures = makeModelCatalogWithAudio();

      const fetchMock = vi.fn<typeof fetch>(async (input) => {
        const rawUrl =
          typeof input === "string"
            ? input
            : input instanceof URL
              ? input.href
              : input.url;
        const url = new URL(rawUrl, "http://127.0.0.1:3000");

        if (url.pathname === "/api/v1/models") {
          return jsonResponse(fixtures.models);
        }
        if (url.pathname === "/api/v1/models/disk-usage") {
          return jsonResponse(fixtures.diskUsage);
        }
        if (url.pathname === "/api/v1/models/starter-packs") {
          return jsonResponse(fixtures.starterPacks);
        }
        return jsonResponse(
          { error_code: "NOT_FOUND", message: `Unhandled ${url.pathname}` },
          404,
        );
      });
      vi.stubGlobal("fetch", fetchMock);

      const queryClient = createTestQueryClient();
      renderWithQueryClient(
        <ModelManagerView systemStatus={makeSystemStatus()} />,
        queryClient,
      );

      const modelsList = await screen.findByRole("list", {
        name: "Registered models",
      });
      expect(within(modelsList).getAllByRole("listitem")).toHaveLength(4);

      expect(screen.getByText("Audio & Foley")).toBeInTheDocument();
      const breakdownBar = screen.getByRole("img", {
        name: /Audio & Foley/i,
      });
      expect(breakdownBar).toBeInTheDocument();

      const audioTab = screen.getByRole("tab", { name: /Audio Models/i });
      expect(audioTab).toHaveAttribute("aria-selected", "false");

      await user.click(audioTab);
      expect(audioTab).toHaveAttribute("aria-selected", "true");

      const filteredItems = within(modelsList).getAllByRole("listitem");
      expect(filteredItems).toHaveLength(2);
      expect(
        within(modelsList).getByText("MMAudio Large 44kHz v2"),
      ).toBeInTheDocument();
      expect(
        within(modelsList).getByText("MMAudio Synchformer Visual Encoder"),
      ).toBeInTheDocument();
      expect(
        within(modelsList).queryByText("Wan 2.2 14B I2V Q5_K_M"),
      ).not.toBeInTheDocument();
      expect(
        within(modelsList).queryByText("Dolly Push-In Camera LoRA"),
      ).not.toBeInTheDocument();
    });
  });

  describe("ws.ts parseWsEventEnvelope", () => {
    it("accepts job.progress with eta_sec null or omitted and preserves finite eta_sec", () => {
      const nullEtaEvent = parseWsEventEnvelope({
        type: "job.progress",
        payload: {
          take_id: "take-audio-1",
          shot_id: "shot-1",
          stage: "audio_synthesis",
          step: 12,
          total_steps: 25,
          eta_sec: null,
        },
        timestamp: "2026-03-10T11:00:00Z",
      });

      expect(nullEtaEvent).toEqual({
        type: "job.progress",
        payload: {
          take_id: "take-audio-1",
          shot_id: "shot-1",
          stage: "audio_synthesis",
          step: 12,
          total_steps: 25,
          eta_sec: 0,
        },
        timestamp: "2026-03-10T11:00:00Z",
      });

      const missingEtaEvent = parseWsEventEnvelope({
        type: "job.progress",
        payload: {
          take_id: "take-audio-1",
          stage: "sampling",
          step: 4,
          total_steps: 20,
        },
      });
      expect(missingEtaEvent).toEqual({
        type: "job.progress",
        payload: {
          take_id: "take-audio-1",
          stage: "sampling",
          step: 4,
          total_steps: 20,
          eta_sec: 0,
        },
        timestamp: undefined,
      });

      const numericEtaEvent = parseWsEventEnvelope({
        type: "job.progress",
        payload: {
          take_id: "take-audio-1",
          stage: "sampling",
          step: 10,
          total_steps: 20,
          eta_sec: 14.5,
        },
      });
      expect(numericEtaEvent).toEqual({
        type: "job.progress",
        payload: {
          take_id: "take-audio-1",
          stage: "sampling",
          step: 10,
          total_steps: 20,
          eta_sec: 14.5,
        },
        timestamp: undefined,
      });

      expect(
        parseWsEventEnvelope({
          type: "job.progress",
          payload: {
            take_id: "take-audio-1",
            stage: "sampling",
            step: 10,
            total_steps: 20,
            eta_sec: "invalid",
          },
        }),
      ).toBeNull();
    });

    it("parses shot.created events cleanly with full and minimal fields and rejects malformed payloads", () => {
      const fullEvent = parseWsEventEnvelope({
        type: "shot.created",
        payload: {
          project_id: "proj-c3",
          shot_id: "shot-chain-2",
          parent_shot_id: "shot-chain-1",
          parent_take_id: "take-chain-1",
          sort_order: 2,
        },
        timestamp: "2026-03-10T11:05:00Z",
      });

      expect(fullEvent).toEqual({
        type: "shot.created",
        payload: {
          project_id: "proj-c3",
          shot_id: "shot-chain-2",
          parent_shot_id: "shot-chain-1",
          parent_take_id: "take-chain-1",
          sort_order: 2,
        },
        timestamp: "2026-03-10T11:05:00Z",
      });

      const minimalEvent = parseWsEventEnvelope({
        type: "shot.created",
        payload: {
          project_id: "proj-c3",
          shot_id: "shot-chain-3",
        },
      });
      expect(minimalEvent).toEqual({
        type: "shot.created",
        payload: {
          project_id: "proj-c3",
          shot_id: "shot-chain-3",
        },
        timestamp: undefined,
      });

      expect(
        parseWsEventEnvelope({
          type: "shot.created",
          payload: {
            project_id: "proj-c3",
          },
        }),
      ).toBeNull();
    });
  });
});
