import { QueryClient, QueryClientProvider, notifyManager } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { type ReactElement, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  DiskUsageBreakdown,
  ModelStatus,
  ModelVerifyResult,
  StarterPackSummary,
} from "../api/modelsClient";
import { ShotInspector } from "../components/inspector/ShotInspector";
import { ModelManagerView } from "../components/models/ModelManagerView";
import { SetupWizardModal } from "../components/models/SetupWizardModal";
import { CameraPresetBrowser } from "../components/presets/CameraPresetBrowser";
import { ErrorRecoveryBanner } from "../components/queue/ErrorRecoveryBanner";
import { RenderQueueBar } from "../components/queue/RenderQueueBar";
import { StartFrameCropper } from "../components/stage/StartFrameCropper";
import { StageViewport } from "../components/stage/StageViewport";
import { TakeBin } from "../components/stage/TakeBin";
import {
  type CompareViewMode,
  TakeCompareViewport,
} from "../components/stage/TakeCompareViewport";
import {
  type StudioShortcutHandlers,
  useStudioShortcuts,
} from "../hooks/useStudioShortcuts";
import { useStudioStore } from "../stores/studioStore";
import type {
  AspectRatio,
  Asset,
  CameraPreset,
  HardwareTierId,
  PresetCategory,
  SettingsUpdate,
  Shot,
  ShotParams,
  SystemStatus,
  Take,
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
    ...overrides,
  };
}

function makeShot(overrides: Partial<Shot> = {}): Shot {
  return {
    id: "shot-1",
    project_id: "proj-1",
    title: "Shot 01 - Rain Street",
    sort_order: 0,
    start_frame_asset_id: "asset-1",
    hero_take_id: null,
    prompt: "Neon signage reflected on wet asphalt",
    negative_prompt: "",
    preset_id: "dolly_push_in",
    params: makeShotParams(),
    created_at: "2026-01-15T10:00:00Z",
    updated_at: "2026-01-15T10:00:00Z",
    ...overrides,
  };
}

function makeAsset(overrides: Partial<Asset> = {}): Asset {
  return {
    id: "asset-1",
    project_id: "proj-1",
    kind: "start_frame",
    rel_path: "assets/frame_01.png",
    sha256: "a".repeat(64),
    width: 1280,
    height: 720,
    duration_ms: null,
    fps: null,
    file_size_bytes: 512_000,
    media_url: "/media/proj-1/frame_01.png",
    created_at: "2026-01-15T10:00:00Z",
    ...overrides,
  };
}

function makeTake(overrides: Partial<Take> = {}): Take {
  return {
    id: "take-1",
    shot_id: "shot-1",
    project_id: "proj-1",
    asset_id: "asset-take-1",
    media_url: "/media/proj-1/takes/take-1.mp4",
    thumbnail_rel_path: "takes/take-1.jpg",
    thumbnail_url: "/media/proj-1/takes/take-1.jpg",
    status: "completed",
    tier_profile: "tier_std_16g",
    engine_id: "comfyui",
    seed: 101,
    workflow_hash: "b".repeat(64),
    resolved_params: {
      preset_id: "dolly_push_in",
      prompt: "Neon signage reflected on wet asphalt",
      requested_motion_intensity: 0.85,
      lens_mm: 35,
      speed_curve: "ease_in_out",
      quality_mode: "standard",
      duration_sec: 5,
      aspect_ratio: "16:9",
      fps: 16,
      steps: 20,
    },
    error_code: null,
    error_message: null,
    suggested_fallback: null,
    peak_vram_mb: 9800,
    render_duration_ms: 42_500,
    created_at: "2026-01-15T10:05:00Z",
    started_at: "2026-01-15T10:05:01Z",
    completed_at: "2026-01-15T10:05:44Z",
    ...overrides,
  };
}

function makePreset(overrides: Partial<CameraPreset> = {}): CameraPreset {
  return {
    schema_version: "1.0",
    id: "dolly_push_in",
    name: "Dolly Push-In",
    category: "push_pull",
    description: "Smooth forward rail push toward the subject",
    preview_media: "previews/dolly_push_in.mp4",
    engine_compat: ["wan22_i2v"],
    control_mode: "camera_lora",
    lora: {
      model_id: "wan_cam_dolly_in_v1",
      filename: "wan_cam_dolly_in_v1.safetensors",
      download_url: "https://huggingface.co/example/dolly_in.safetensors",
      sha256: "c".repeat(64),
      default_strength: 0.85,
      min_strength: 0.3,
      max_strength: 1.3,
    },
    prompt_directives: {
      prefix: "smooth cinema dolly push-in",
      suffix: "steady rail track",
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
    license: "Apache-2.0",
    ...overrides,
  };
}

function makeSystemStatus(overrides: Partial<SystemStatus> = {}): SystemStatus {
  return {
    version: "0.2.0",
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
      disk_free_gb: 185.5,
      platform: "win32",
      detected_tier: "tier_mid_12g",
      active_tier: "tier_mid_12g",
      tier_overridden: false,
      ffmpeg_available: true,
      ffprobe_available: true,
    },
    projects_root: "D:/RigSlate/projects",
    models_dir: "D:/RigSlate/models",
    setup_completed: false,
    ...overrides,
  };
}

function makeSixCategoryPresets(): CameraPreset[] {
  return [
    makePreset({
      id: "dolly_push_in",
      name: "Dolly Push-In",
      category: "push_pull",
      description: "Steady forward dolly push into subject",
      preview_media: "previews/dolly_push_in.mp4",
      readiness: "ready",
    }),
    makePreset({
      id: "lateral_track_left",
      name: "Lateral Track Left",
      category: "dolly_track",
      description: "Parallel tracking glide across foreground parallax",
      preview_media: "previews/lateral_track_left.mp4",
      readiness: "ready",
    }),
    makePreset({
      id: "orbit_360",
      name: "Orbit 360",
      category: "orbit_arc",
      description: "Continuous circular arc around central subject",
      preview_media: "previews/orbit_360.mp4",
      readiness: "missing_lora",
      lora: {
        model_id: "wan_cam_orbit_360_v1",
        filename: "wan_cam_orbit_360_v1.safetensors",
        download_url: "https://huggingface.co/example/orbit_360.safetensors",
        sha256: "d".repeat(64),
        default_strength: 0.9,
        min_strength: 0.3,
        max_strength: 1.3,
      },
    }),
    makePreset({
      id: "crane_boom_up",
      name: "Crane Boom Up",
      category: "crane_aerial",
      description: "Vertical jib ascent revealing street layout",
      preview_media: "previews/crane_boom_up.mp4",
      readiness: "missing_lora",
    }),
    makePreset({
      id: "handheld_verite",
      name: "Handheld Verite",
      category: "handheld_rig",
      description: "Organic shoulder-mounted camera drift",
      preview_media: "previews/handheld_verite.mp4",
      readiness: "ready",
    }),
    makePreset({
      id: "dutch_tilt_roll",
      name: "Dutch Tilt Roll",
      category: "stylized_lens",
      description: "Gradual canted horizon roll with 24mm distortion",
      preview_media: "previews/dutch_tilt_roll.mp4",
      defaults: { speed_curve: "ease_in", lens_mm: 24, duration_sec: 3 },
      readiness: "ready",
    }),
  ];
}

function makeModelCatalogFixtures(): {
  models: ModelStatus[];
  diskUsage: DiskUsageBreakdown;
  starterPacks: StarterPackSummary[];
} {
  const models: ModelStatus[] = [
    {
      model_id: "wan22_i2v_5b_q4",
      name: "Wan 2.2 5B I2V Q4_K_M",
      kind: "dit",
      repo_id: "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
      filename: "wan22_i2v_5b_q4_k_m.gguf",
      target_subdir: "diffusion_models",
      download_url: "https://huggingface.co/example/wan22_i2v_5b_q4_k_m.gguf",
      mirror_urls: [],
      size_bytes: 3_758_096_384,
      sha256: "1".repeat(64),
      license: "Apache-2.0",
      requires_auth: false,
      min_vram_gb: 8,
      tiers: ["tier_low_8g"],
      installed: false,
      status: "not_installed",
      local_rel_path: null,
      installed_size_bytes: 0,
      verified_at: null,
      bytes_done: 0,
      bytes_total: 3_758_096_384,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    },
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
      sha256: "2".repeat(64),
      license: "Apache-2.0",
      requires_auth: false,
      min_vram_gb: 12,
      tiers: ["tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
      installed: true,
      status: "installed",
      local_rel_path: "diffusion_models/wan22_i2v_14b_q5_k_m.gguf",
      installed_size_bytes: 5_368_709_120,
      verified_at: "2026-01-14T12:00:00Z",
      bytes_done: 5_368_709_120,
      bytes_total: 5_368_709_120,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    },
    {
      model_id: "umt5_xxl_fp8",
      name: "UMT5-XXL Text Encoder FP8",
      kind: "text_encoder",
      repo_id: "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
      filename: "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
      target_subdir: "text_encoders",
      download_url: "https://huggingface.co/example/umt5_xxl_fp8.safetensors",
      mirror_urls: [],
      size_bytes: 2_147_483_648,
      sha256: "3".repeat(64),
      license: "Apache-2.0",
      requires_auth: false,
      min_vram_gb: 8,
      tiers: ["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
      installed: true,
      status: "installed",
      local_rel_path: "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
      installed_size_bytes: 2_147_483_648,
      verified_at: "2026-01-14T12:05:00Z",
      bytes_done: 2_147_483_648,
      bytes_total: 2_147_483_648,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    },
    {
      model_id: "wan21_vae_bf16",
      name: "Wan 2.1 3D VAE BF16",
      kind: "vae",
      repo_id: "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
      filename: "wan_2.1_vae.safetensors",
      target_subdir: "vae",
      download_url: "https://huggingface.co/example/wan_2.1_vae.safetensors",
      mirror_urls: [],
      size_bytes: 536_870_912,
      sha256: "4".repeat(64),
      license: "Apache-2.0",
      requires_auth: false,
      min_vram_gb: 8,
      tiers: ["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
      installed: true,
      status: "installed",
      local_rel_path: "vae/wan_2.1_vae.safetensors",
      installed_size_bytes: 536_870_912,
      verified_at: "2026-01-14T12:06:00Z",
      bytes_done: 536_870_912,
      bytes_total: 536_870_912,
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
      sha256: "5".repeat(64),
      license: "MIT",
      requires_auth: false,
      min_vram_gb: 8,
      tiers: ["tier_low_8g", "tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
      installed: true,
      status: "installed",
      local_rel_path: "loras/wan_cam_dolly_in_v1.safetensors",
      installed_size_bytes: 195_035_136,
      verified_at: "2026-01-14T12:07:00Z",
      bytes_done: 195_035_136,
      bytes_total: 195_035_136,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    },
    {
      model_id: "wan_cam_orbit_360_v1",
      name: "Orbit 360 Camera LoRA",
      kind: "camera_lora",
      repo_id: "RigSlate/Wan-Camera-LoRAs",
      filename: "wan_cam_orbit_360_v1.safetensors",
      target_subdir: "loras",
      download_url: "https://huggingface.co/example/wan_cam_orbit_360_v1.safetensors",
      mirror_urls: [],
      size_bytes: 209_715_200,
      sha256: "6".repeat(64),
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
      bytes_total: 209_715_200,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    },
    {
      model_id: "flux_schnell_q4",
      name: "Start-Frame Generator Q4",
      kind: "image_gen",
      repo_id: "Comfy-Org/StartFrame-Open",
      filename: "start_frame_gen_q4.gguf",
      target_subdir: "diffusion_models",
      download_url: "https://huggingface.co/example/start_frame_gen_q4.gguf",
      mirror_urls: [],
      size_bytes: 1_073_741_824,
      sha256: "7".repeat(64),
      license: "Apache-2.0",
      requires_auth: false,
      min_vram_gb: 8,
      tiers: ["tier_mid_12g", "tier_std_16g", "tier_pro_24g"],
      installed: false,
      status: "not_installed",
      local_rel_path: null,
      installed_size_bytes: 0,
      verified_at: null,
      bytes_done: 0,
      bytes_total: 1_073_741_824,
      speed_bps: 0,
      error_code: null,
      error_message: null,
    },
  ];

  const diskUsage: DiskUsageBreakdown = {
    models_dir: "D:/RigSlate/models",
    by_kind: {
      dit: 5_368_709_120,
      text_encoder: 2_147_483_648,
      vae: 536_870_912,
      camera_lora: 195_035_136,
    },
    total_installed_bytes: 8_248_098_816,
    partial_downloads_bytes: 134_217_728,
    disk_free_bytes: 161_061_273_600,
    disk_total_bytes: 536_870_912_000,
    installed_model_count: 4,
  };

  const starterPacks: StarterPackSummary[] = [
    {
      tier_id: "tier_low_8g",
      name: "8 GB Low-VRAM Pack (480p)",
      description: "Wan 2.2 5B Q4 with UMT5-XXL FP8 and 3D VAE for 8-10 GB GPUs.",
      min_vram_gb: 8,
      recommended_free_disk_gb: 15,
      model_ids: ["wan22_i2v_5b_q4", "umt5_xxl_fp8", "wan21_vae_bf16"],
      total_size_bytes: 6_442_450_944,
      total_size_gb: 6.0,
      installed_count: 2,
      installed_size_bytes: 2_684_354_560,
      remaining_download_bytes: 3_758_096_384,
      ready: false,
    },
    {
      tier_id: "tier_mid_12g",
      name: "12 GB Mid-VRAM Pack (480p)",
      description: "Wan 2.2 14B Q5_K_M with UMT5-XXL FP8, 3D VAE, and Dolly LoRA.",
      min_vram_gb: 12,
      recommended_free_disk_gb: 24,
      model_ids: ["wan22_i2v_14b_q5", "umt5_xxl_fp8", "wan21_vae_bf16", "wan_cam_dolly_in_v1"],
      total_size_bytes: 8_248_098_816,
      total_size_gb: 7.68,
      installed_count: 4,
      installed_size_bytes: 8_248_098_816,
      remaining_download_bytes: 0,
      ready: true,
    },
    {
      tier_id: "tier_std_16g",
      name: "16 GB Standard Pack (720p)",
      description: "720p Wan 2.2 14B FP8 base stack with camera LoRAs.",
      min_vram_gb: 16,
      recommended_free_disk_gb: 32,
      model_ids: ["wan22_i2v_14b_q5", "umt5_xxl_fp8", "wan21_vae_bf16", "wan_cam_orbit_360_v1"],
      total_size_bytes: 8_262_778_880,
      total_size_gb: 7.7,
      installed_count: 3,
      installed_size_bytes: 8_053_063_680,
      remaining_download_bytes: 209_715_200,
      ready: false,
    },
    {
      tier_id: "tier_pro_24g",
      name: "24 GB+ Pro Pack (720p+)",
      description: "Full 720p+ Wan 2.2 stack plus auxiliary start-frame generator.",
      min_vram_gb: 24,
      recommended_free_disk_gb: 48,
      model_ids: ["wan22_i2v_14b_q5", "umt5_xxl_fp8", "wan21_vae_bf16", "flux_schnell_q4"],
      total_size_bytes: 9_126_805_504,
      total_size_gb: 8.5,
      installed_count: 3,
      installed_size_bytes: 8_053_063_680,
      remaining_download_bytes: 1_073_741_824,
      ready: false,
    },
  ];

  return { models, diskUsage, starterPacks };
}

function setupModelsApiMock(initialStatus?: SystemStatus) {
  const catalog = makeModelCatalogFixtures();
  let statusState = initialStatus ?? makeSystemStatus();
  const calls: RecordedHttpCall[] = [];

  const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
    const rawUrl =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.href
          : input.url;
    const url = new URL(rawUrl, "http://127.0.0.1:3000");
    const method = (init?.method ?? "GET").toUpperCase();
    let parsedBody: unknown = undefined;
    if (typeof init?.body === "string" && init.body.length > 0) {
      parsedBody = JSON.parse(init.body) as unknown;
    }

    calls.push({ method, path: url.pathname, body: parsedBody });

    if (method === "GET" && url.pathname === "/api/v1/system/status") {
      return jsonResponse(statusState);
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

    const verifyMatch = /^\/api\/v1\/models\/([^/]+)\/verify$/.exec(url.pathname);
    if (method === "POST" && verifyMatch && verifyMatch[1]) {
      const modelId = decodeURIComponent(verifyMatch[1]);
      const found = catalog.models.find((m) => m.model_id === modelId);
      const result: ModelVerifyResult = {
        model_id: modelId,
        verified: true,
        sha256: found?.sha256 ?? "f".repeat(64),
        expected_sha256: found?.sha256 ?? "f".repeat(64),
        size_bytes: found?.size_bytes ?? 1024,
        local_rel_path: found?.local_rel_path ?? `models/${modelId}`,
        verified_at: "2026-01-15T12:00:00Z",
      };
      return jsonResponse(result);
    }

    const deleteMatch = /^\/api\/v1\/models\/([^/]+)$/.exec(url.pathname);
    if (method === "DELETE" && deleteMatch && deleteMatch[1]) {
      const modelId = decodeURIComponent(deleteMatch[1]);
      const target = catalog.models.find((m) => m.model_id === modelId);
      if (target) {
        target.installed = false;
        target.status = "not_installed";
        target.installed_size_bytes = 0;
        target.local_rel_path = null;
      }
      return new Response(null, { status: 204 });
    }

    const downloadMatch = /^\/api\/v1\/models\/([^/]+)\/download$/.exec(url.pathname);
    if (method === "POST" && downloadMatch && downloadMatch[1]) {
      const modelId = decodeURIComponent(downloadMatch[1]);
      const target = catalog.models.find((m) => m.model_id === modelId);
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

describe("M3 Studio Features QA Suite", () => {
  let consoleErrorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    notifyManager.setNotifyFunction((callback) => {
      act(callback);
    });
    useStudioStore.getState().resetStudioState();
    consoleErrorSpy = vi.spyOn(console, "error");
  });

  afterEach(() => {
    try {
      cleanup();
      useStudioStore.getState().resetStudioState();
      expect(consoleErrorSpy).not.toHaveBeenCalled();
    } finally {
      notifyManager.setNotifyFunction((callback) => {
        callback();
      });
      consoleErrorSpy.mockRestore();
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
    }
  });

  describe("CameraPresetBrowser", () => {
    it("renders All + 6 categories, filters by category and search, shows green vs amber readiness, plays/pauses on hover, and selects presets", async () => {
      const user = userEvent.setup();
      const presets = makeSixCategoryPresets();
      const onSelectPreset = vi.fn<(preset: CameraPreset) => void>();
      const onSelectCategory = vi.fn<(category: PresetCategory | "all") => void>();

      const playSpy = vi.spyOn(HTMLMediaElement.prototype, "play");
      const pauseSpy = vi.spyOn(HTMLMediaElement.prototype, "pause");

      function BrowserHarness() {
        const [category, setCategory] = useState<PresetCategory | "all">("all");
        const [selectedId, setSelectedId] = useState("dolly_push_in");
        return (
          <CameraPresetBrowser
            presets={presets}
            selectedPresetId={selectedId}
            selectedCategory={category}
            onSelectCategory={(next) => {
              onSelectCategory(next);
              setCategory(next);
            }}
            onSelectPreset={(preset) => {
              onSelectPreset(preset);
              setSelectedId(preset.id);
            }}
          />
        );
      }

      render(<BrowserHarness />);

      const categoryGroup = screen.getByRole("group", { name: "Camera preset categories" });
      const expectedCategoryLabels = [
        "All",
        "Push / Pull",
        "Dolly / Track",
        "Orbit / Arc",
        "Crane / Aerial",
        "Handheld / Rig",
        "Stylized / Lens",
      ];
      for (const label of expectedCategoryLabels) {
        expect(within(categoryGroup).getByRole("button", { name: label })).toBeInTheDocument();
      }
      expect(within(categoryGroup).getAllByRole("button")).toHaveLength(7);

      const readyCard = screen.getByRole("button", { name: /Dolly Push-In/i });
      const missingCard = screen.getByRole("button", { name: /Orbit 360/i });

      const readyDot = within(readyCard).getByLabelText("Camera LoRA cached locally");
      expect(readyDot).toHaveClass("bg-[#3FB97C]");

      const missingDot = within(missingCard).getByLabelText("Requires Camera LoRA download");
      expect(missingDot).toHaveClass("bg-[#E2A93B]");

      const previewVideo = readyCard.querySelector("video");
      expect(previewVideo).not.toBeNull();
      if (!previewVideo) {
        throw new Error("Expected video preview element inside preset card");
      }

      fireEvent.mouseEnter(readyCard);
      expect(playSpy).toHaveBeenCalledTimes(1);
      expect(previewVideo.muted).toBe(true);
      expect(within(readyCard).getByText("Playing")).toBeInTheDocument();

      previewVideo.currentTime = 2.75;
      const pauseCallsBeforeLeave = pauseSpy.mock.calls.length;
      fireEvent.mouseLeave(readyCard);
      expect(pauseSpy.mock.calls.length).toBeGreaterThan(pauseCallsBeforeLeave);
      expect(previewVideo.currentTime).toBe(0);
      expect(within(readyCard).getByText("Hover preview")).toBeInTheDocument();

      await user.click(within(categoryGroup).getByRole("button", { name: "Orbit / Arc" }));
      expect(onSelectCategory).toHaveBeenCalledWith("orbit_arc");
      expect(screen.getByRole("button", { name: /Orbit 360/i })).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /Dolly Push-In/i })).not.toBeInTheDocument();

      await user.click(within(categoryGroup).getByRole("button", { name: "All" }));

      const searchInput = screen.getByRole("searchbox", { name: "Filter camera presets" });
      await user.type(searchInput, "dutch");
      expect(screen.getByRole("button", { name: /Dutch Tilt Roll/i })).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /Dolly Push-In/i })).not.toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: /Dutch Tilt Roll/i }));
      expect(onSelectPreset).toHaveBeenCalledWith(
        expect.objectContaining({ id: "dutch_tilt_roll", category: "stylized_lens" }),
      );

      await user.click(screen.getByRole("button", { name: "Clear preset search" }));
      expect(screen.getByRole("button", { name: /Dolly Push-In/i })).toBeInTheDocument();
    });
  });

  describe("StartFrameCropper", () => {
    it("renders locked aspect ratios, adjusts crop sliders, and emits normalized [0..1] crop_box", async () => {
      const user = userEvent.setup();
      const onAspectRatioChange = vi.fn<(ratio: AspectRatio) => void>();
      const onApplyCrop = vi.fn();
      const onResetCrop = vi.fn();
      const onClose = vi.fn();

      render(
        <StartFrameCropper
          imageUrl="/media/proj-1/frame_01.png"
          imageWidth={1280}
          imageHeight={720}
          aspectRatio="16:9"
          onAspectRatioChange={onAspectRatioChange}
          onApplyCrop={onApplyCrop}
          onResetCrop={onResetCrop}
          onClose={onClose}
        />,
      );

      const ratioGroup = screen.getByRole("group", { name: "Crop aspect ratio lock" });
      const expectedRatios: AspectRatio[] = ["16:9", "9:16", "1:1", "2.39:1"];
      for (const ratio of expectedRatios) {
        expect(within(ratioGroup).getByRole("button", { name: ratio })).toBeInTheDocument();
      }
      expect(within(ratioGroup).getByRole("button", { name: "16:9" })).toHaveAttribute(
        "aria-pressed",
        "true",
      );

      await user.click(within(ratioGroup).getByRole("button", { name: "9:16" }));
      expect(onAspectRatioChange).toHaveBeenCalledWith("9:16");

      await user.click(within(ratioGroup).getByRole("button", { name: "2.39:1" }));
      expect(onAspectRatioChange).toHaveBeenCalledWith("2.39:1");

      await user.click(within(ratioGroup).getByRole("button", { name: "1:1" }));
      expect(onAspectRatioChange).toHaveBeenCalledWith("1:1");
      expect(within(ratioGroup).getByRole("button", { name: "1:1" })).toHaveAttribute(
        "aria-pressed",
        "true",
      );

      const zoomSlider = screen.getByRole("slider", { name: "Crop zoom level" });
      const xSlider = screen.getByRole("slider", { name: "Crop horizontal offset X" });
      const ySlider = screen.getByRole("slider", { name: "Crop vertical offset Y" });

      fireEvent.change(zoomSlider, { target: { value: "2" } });
      fireEvent.change(xSlider, { target: { value: "25" } });
      fireEvent.change(ySlider, { target: { value: "75" } });

      await user.click(screen.getByRole("button", { name: "Apply Crop" }));

      expect(onApplyCrop).toHaveBeenCalledTimes(1);
      const emittedBox = onApplyCrop.mock.calls[0]?.[0] as {
        x: number;
        y: number;
        width: number;
        height: number;
      };
      expect(emittedBox).toBeDefined();
      expect(emittedBox.x).toBeGreaterThanOrEqual(0);
      expect(emittedBox.y).toBeGreaterThanOrEqual(0);
      expect(emittedBox.width).toBeGreaterThan(0);
      expect(emittedBox.height).toBeGreaterThan(0);
      expect(emittedBox.x + emittedBox.width).toBeLessThanOrEqual(1.0001);
      expect(emittedBox.y + emittedBox.height).toBeLessThanOrEqual(1.0001);
      expect(emittedBox.width).toBeCloseTo(0.2813, 3);
      expect(emittedBox.height).toBeCloseTo(0.5, 3);
      expect(emittedBox.x).toBeCloseTo(0.1797, 3);
      expect(emittedBox.y).toBeCloseTo(0.375, 3);

      await user.click(screen.getByRole("button", { name: "Reset Crop" }));
      expect(onResetCrop).toHaveBeenCalledTimes(1);
      expect(zoomSlider).toHaveValue("1");
    });
  });

  describe("TakeCompareViewport", () => {
    it("toggles Wipe Split and Side-by-Side modes, adjusts 5..95 split slider, syncs play/pause and frame stepping, and switches Take B", async () => {
      const user = userEvent.setup();
      const takeA = makeTake({
        id: "take-a",
        seed: 1001,
        media_url: "/media/proj-1/takes/take-a.mp4",
      });
      const takeB = makeTake({
        id: "take-b",
        seed: 2002,
        media_url: "/media/proj-1/takes/take-b.mp4",
      });
      const takeC = makeTake({
        id: "take-c",
        seed: 3003,
        media_url: "/media/proj-1/takes/take-c.mp4",
      });

      const onModeChange = vi.fn<(mode: CompareViewMode) => void>();
      const onSplitPositionChange = vi.fn<(position: number) => void>();
      const onSelectTakeB = vi.fn<(takeId: string) => void>();
      const onExit = vi.fn();

      const playSpy = vi.spyOn(HTMLMediaElement.prototype, "play");
      const pauseSpy = vi.spyOn(HTMLMediaElement.prototype, "pause");

      function CompareHarness() {
        const [mode, setMode] = useState<CompareViewMode>("wipe");
        const [split, setSplit] = useState<number>(50);
        const [selectedTakeBId, setSelectedTakeBId] = useState<string>(takeB.id);
        const resolvedTakeB = [takeB, takeC].find((t) => t.id === selectedTakeBId) ?? takeB;

        return (
          <TakeCompareViewport
            takeA={takeA}
            takeB={resolvedTakeB}
            availableTakes={[takeA, takeB, takeC]}
            mode={mode}
            splitPosition={split}
            onSplitPositionChange={(pos) => {
              onSplitPositionChange(pos);
              setSplit(pos);
            }}
            onModeChange={(nextMode) => {
              onModeChange(nextMode);
              setMode(nextMode);
            }}
            onSelectTakeB={(id) => {
              onSelectTakeB(id);
              setSelectedTakeBId(id);
            }}
            onExit={onExit}
            takeLabels={{ "take-a": "T03", "take-b": "T02", "take-c": "T01" }}
            fps={16}
          />
        );
      }

      const { container } = render(<CompareHarness />);

      const splitSlider = screen.getByRole("slider", { name: "A/B wipe split position" });
      expect(splitSlider).toHaveAttribute("min", "5");
      expect(splitSlider).toHaveAttribute("max", "95");
      expect(splitSlider).toHaveValue("50");

      fireEvent.change(splitSlider, { target: { value: "72" } });
      expect(onSplitPositionChange).toHaveBeenCalledWith(72);
      expect(splitSlider).toHaveValue("72");
      expect(splitSlider).toHaveAttribute("aria-valuetext", "72%");

      const wipeVideos = container.querySelectorAll("video");
      expect(wipeVideos).toHaveLength(2);
      expect(wipeVideos[1]?.style.clipPath).toBe("inset(0 28% 0 0)");

      await user.click(screen.getByRole("button", { name: "Play comparison playback" }));
      expect(playSpy).toHaveBeenCalledTimes(2);

      const pauseBeforeClick = pauseSpy.mock.calls.length;
      await user.click(screen.getByRole("button", { name: "Pause comparison playback" }));
      expect(pauseSpy.mock.calls.length - pauseBeforeClick).toBe(2);

      await user.click(screen.getByRole("button", { name: "Step forward 1 frame" }));
      await user.click(screen.getByRole("button", { name: "Step forward 1 frame" }));
      expect(wipeVideos[0]?.currentTime).toBeCloseTo(2 / 16, 4);
      expect(wipeVideos[1]?.currentTime).toBeCloseTo(2 / 16, 4);

      await user.click(screen.getByRole("button", { name: "Step backward 1 frame" }));
      expect(wipeVideos[0]?.currentTime).toBeCloseTo(1 / 16, 4);
      expect(wipeVideos[1]?.currentTime).toBeCloseTo(1 / 16, 4);

      await user.click(screen.getByRole("button", { name: "Side-by-Side" }));
      expect(onModeChange).toHaveBeenCalledWith("side_by_side");
      expect(
        screen.queryByRole("slider", { name: "A/B wipe split position" }),
      ).not.toBeInTheDocument();
      const sbsVideos = container.querySelectorAll("video");
      expect(sbsVideos).toHaveLength(2);

      const takeBSelect = screen.getByLabelText("Select Take B");
      await user.selectOptions(takeBSelect, "take-c");
      expect(onSelectTakeB).toHaveBeenCalledWith("take-c");
      expect(screen.getByText("Seed 3003")).toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: "Wipe Split" }));
      expect(onModeChange).toHaveBeenCalledWith("wipe");
      expect(
        screen.getByRole("slider", { name: "A/B wipe split position" }),
      ).toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: /Exit A\/B/i }));
      expect(onExit).toHaveBeenCalledTimes(1);
    });
  });

  describe("StageViewport", () => {
    it("opens StartFrameCropper on Crop Frame and renders TakeCompareViewport when compareMode is active", async () => {
      const user = userEvent.setup();
      const shot = makeShot();
      const startFrame = makeAsset();
      const takeA = makeTake({ id: "take-a", seed: 111 });
      const takeB = makeTake({ id: "take-b", seed: 222 });
      const onCropperOpenChange = vi.fn();
      const onCompareModeChange = vi.fn();

      const { rerender } = render(
        <StageViewport
          shot={shot}
          presetName="Dolly Push-In"
          aspectRatio="16:9"
          startFrameAsset={startFrame}
          takes={[takeA, takeB]}
          selectedTake={takeA}
          compareMode="off"
          onCompareModeChange={onCompareModeChange}
          cropperOpen={false}
          onCropperOpenChange={onCropperOpenChange}
          onApplyCrop={vi.fn()}
          onResetCrop={vi.fn()}
          onUploadStartFrame={vi.fn()}
        />,
      );

      await user.click(screen.getByRole("button", { name: /Crop Frame/i }));
      expect(onCropperOpenChange).toHaveBeenCalledWith(true);

      rerender(
        <StageViewport
          shot={shot}
          presetName="Dolly Push-In"
          aspectRatio="16:9"
          startFrameAsset={startFrame}
          takes={[takeA, takeB]}
          selectedTake={takeA}
          compareMode="off"
          onCompareModeChange={onCompareModeChange}
          cropperOpen={true}
          onCropperOpenChange={onCropperOpenChange}
          onApplyCrop={vi.fn()}
          onResetCrop={vi.fn()}
          onUploadStartFrame={vi.fn()}
        />,
      );
      expect(
        screen.getByRole("region", { name: "Start frame aspect ratio cropper" }),
      ).toBeInTheDocument();

      rerender(
        <StageViewport
          shot={shot}
          presetName="Dolly Push-In"
          aspectRatio="16:9"
          startFrameAsset={startFrame}
          takes={[takeA, takeB]}
          selectedTake={takeA}
          compareMode="wipe"
          compareTakeB={takeB}
          onCompareModeChange={onCompareModeChange}
          cropperOpen={false}
          onCropperOpenChange={onCropperOpenChange}
          onApplyCrop={vi.fn()}
          onResetCrop={vi.fn()}
          onUploadStartFrame={vi.fn()}
        />,
      );
      expect(
        screen.getByRole("region", { name: "Synchronized A/B take comparison" }),
      ).toBeInTheDocument();
    });
  });

  describe("TakeBin", () => {
    it("renders filmstrip takes, toggles Hero star, sets Compare B, and restores exact shot parameters", async () => {
      const user = userEvent.setup();
      const takeNewest = makeTake({
        id: "take-newest",
        seed: 404,
        render_duration_ms: 38_200,
        resolved_params: {
          preset_id: "dolly_push_in",
          prompt: "Steady dolly down rainy alley",
          requested_motion_intensity: 0.7,
          lens_mm: 35,
          speed_curve: "linear",
          quality_mode: "standard",
          duration_sec: 5,
          aspect_ratio: "16:9",
        },
      });
      const takeOlder = makeTake({
        id: "take-older",
        seed: 808,
        render_duration_ms: 51_000,
        resolved_params: {
          preset_id: "orbit_360",
          prompt: "Golden hour mist drifting over wet basalt rocks",
          requested_motion_intensity: 1.15,
          lens_mm: 85,
          speed_curve: "ease_out",
          quality_mode: "high",
          duration_sec: 3,
          aspect_ratio: "2.39:1",
        },
      });

      const onSelectTake = vi.fn();
      const onToggleHero = vi.fn();
      const onSetCompareB = vi.fn();
      const onRestoreSettings = vi.fn();

      const { rerender } = render(
        <TakeBin
          takes={[takeNewest, takeOlder]}
          shotTitle="Shot 01 - Rain Street"
          selectedTakeId={takeNewest.id}
          heroTakeId={null}
          compareTakeBId={null}
          compareActive={false}
          onSelectTake={onSelectTake}
          onToggleHero={onToggleHero}
          onSetCompareB={onSetCompareB}
          onRestoreSettings={onRestoreSettings}
        />,
      );

      const cardT02 = screen.getByRole("article", { name: "Take T02" });
      const cardT01 = screen.getByRole("article", { name: "Take T01" });
      expect(within(cardT02).getByText("Seed 404")).toBeInTheDocument();
      expect(within(cardT01).getByText("Seed 808")).toBeInTheDocument();

      const heroButtonT02 = within(cardT02).getByRole("button", { name: "Mark T02 as Hero" });
      await user.click(heroButtonT02);
      expect(onToggleHero).toHaveBeenCalledWith(takeNewest);

      rerender(
        <TakeBin
          takes={[takeNewest, takeOlder]}
          shotTitle="Shot 01 - Rain Street"
          selectedTakeId={takeNewest.id}
          heroTakeId={takeNewest.id}
          compareTakeBId={takeOlder.id}
          compareActive={true}
          onSelectTake={onSelectTake}
          onToggleHero={onToggleHero}
          onSetCompareB={onSetCompareB}
          onRestoreSettings={onRestoreSettings}
        />,
      );
      expect(
        within(cardT02).getByRole("button", { name: "T02 is Hero take" }),
      ).toHaveAttribute("aria-pressed", "true");

      expect(
        within(cardT02).getByRole("button", { name: "Compare T02 as Take B" }),
      ).toBeDisabled();
      const compareButtonT01 = within(cardT01).getByRole("button", {
        name: "Compare T01 as Take B",
      });
      expect(compareButtonT01).toBeEnabled();
      await user.click(compareButtonT01);
      expect(onSetCompareB).toHaveBeenCalledWith(takeOlder);

      const restoreButtonT01 = within(cardT01).getByRole("button", {
        name: "Restore settings from T01",
      });
      await user.click(restoreButtonT01);
      expect(onRestoreSettings).toHaveBeenCalledTimes(1);
      expect(onRestoreSettings).toHaveBeenCalledWith(takeOlder, {
        seed: 808,
        presetId: "orbit_360",
        prompt: "Golden hour mist drifting over wet basalt rocks",
        motionIntensity: 1.15,
        lensMm: 85,
        speedCurve: "ease_out",
        qualityMode: "high",
        durationSec: 3,
        aspectRatio: "2.39:1",
      });
    });
  });

  describe("ShotInspector", () => {
    it("displays amber Download Camera LoRA button for missing_lora presets and wires Re-roll Seed, Duplicate Shot, and Render Take callbacks", async () => {
      const user = userEvent.setup();
      const shot = makeShot({ preset_id: "orbit_360" });
      const missingLoraPreset = makePreset({
        id: "orbit_360",
        name: "Orbit 360",
        category: "orbit_arc",
        readiness: "missing_lora",
        lora: {
          model_id: "wan_cam_orbit_360_v1",
          filename: "wan_cam_orbit_360_v1.safetensors",
          download_url: "https://huggingface.co/example/orbit_360.safetensors",
          sha256: "d".repeat(64),
          default_strength: 0.9,
          min_strength: 0.3,
          max_strength: 1.3,
        },
      });

      const onRender = vi.fn();
      const onRerollAndRender = vi.fn();
      const onDuplicateShot = vi.fn();
      const onDownloadLoraAndRender = vi.fn();

      const { rerender } = render(
        <ShotInspector
          shot={shot}
          preset={missingLoraPreset}
          hasStartFrame={true}
          isRendering={false}
          isSaving={false}
          prompt={shot.prompt}
          negativePrompt=""
          params={shot.params}
          seedLocked={false}
          onPromptChange={vi.fn()}
          onNegativePromptChange={vi.fn()}
          onParamsChange={vi.fn()}
          onToggleSeedLock={vi.fn()}
          onRandomizeSeed={vi.fn()}
          onOpenPresets={vi.fn()}
          onRender={onRender}
          onRerollAndRender={onRerollAndRender}
          onDuplicateShot={onDuplicateShot}
          onDownloadLoraAndRender={onDownloadLoraAndRender}
          loraSizeMb={186}
        />,
      );

      const amberCta = screen.getByRole("button", {
        name: "Download Camera LoRA (186 MB) & Render",
      });
      expect(amberCta).toBeInTheDocument();
      expect(amberCta).toHaveClass("bg-[#E2A93B]");
      await user.click(amberCta);
      expect(onDownloadLoraAndRender).toHaveBeenCalledTimes(1);

      await user.click(screen.getByRole("button", { name: /Re-roll & Render/i }));
      expect(onRerollAndRender).toHaveBeenCalledTimes(1);

      await user.click(screen.getByRole("button", { name: /Duplicate Shot/i }));
      expect(onDuplicateShot).toHaveBeenCalledTimes(1);

      await user.click(screen.getByRole("button", { name: /Render Take/i }));
      expect(onRender).toHaveBeenCalledTimes(1);

      rerender(
        <ShotInspector
          shot={shot}
          preset={{ ...missingLoraPreset, readiness: "ready" }}
          hasStartFrame={true}
          isRendering={false}
          isSaving={false}
          prompt={shot.prompt}
          negativePrompt=""
          params={shot.params}
          seedLocked={false}
          onPromptChange={vi.fn()}
          onNegativePromptChange={vi.fn()}
          onParamsChange={vi.fn()}
          onToggleSeedLock={vi.fn()}
          onRandomizeSeed={vi.fn()}
          onOpenPresets={vi.fn()}
          onRender={onRender}
          onRerollAndRender={onRerollAndRender}
          onDuplicateShot={onDuplicateShot}
          onDownloadLoraAndRender={onDownloadLoraAndRender}
        />,
      );
      expect(
        screen.queryByRole("button", { name: /Download Camera LoRA/i }),
      ).not.toBeInTheDocument();
    });
  });

  describe("RenderQueueBar", () => {
    it("renders active progress summary, expands Queue Drawer with active and pending cards, and invokes onCancelTake", async () => {
      const user = userEvent.setup();
      const activeTake = makeTake({
        id: "take-active",
        shot_id: "shot-1",
        status: "running",
        seed: 555,
        tier_profile: "tier_std_16g",
        media_url: null,
      });
      const pendingTake1 = makeTake({
        id: "take-pending-1",
        shot_id: "shot-2",
        status: "queued",
        seed: 777,
        tier_profile: "tier_mid_12g",
        media_url: null,
      });
      const pendingTake2 = makeTake({
        id: "take-pending-2",
        shot_id: "shot-3",
        status: "queued",
        seed: 888,
        tier_profile: "tier_low_8g",
        media_url: null,
      });

      const onCancelTake = vi.fn<(takeId: string) => void>();

      render(
        <RenderQueueBar
          activeTake={activeTake}
          pendingTakes={[pendingTake1, pendingTake2]}
          liveProgress={{ stage: "sampling", step: 10, totalSteps: 20, etaSec: 45 }}
          wsConnected={true}
          engineId="comfyui"
          shotTitleById={{
            "shot-1": "Shot 01",
            "shot-2": "Shot 02",
            "shot-3": "Shot 03",
          }}
          takeNumberById={{
            "take-active": 2,
            "take-pending-1": 1,
            "take-pending-2": 3,
          }}
          elapsedSecondsOverride={30}
          onCancelTake={onCancelTake}
        />,
      );

      expect(
        screen.getByText("Rendering Shot 01 / Take 2 - Step 10/20 (00:30 elapsed, ~00:45 left)"),
      ).toBeInTheDocument();

      const barProgress = screen.getByRole("progressbar", { name: "Render queue progress" });
      expect(barProgress).toHaveAttribute("aria-valuenow", "50");

      const queueToggle = screen.getByRole("button", { name: /Queue \(3\)/i });
      expect(queueToggle).toHaveAttribute("aria-expanded", "false");
      await user.click(queueToggle);
      expect(queueToggle).toHaveAttribute("aria-expanded", "true");

      const drawer = screen.getByRole("region", { name: "Render Queue Drawer" });
      expect(within(drawer).getByText("Active Job")).toBeInTheDocument();
      expect(within(drawer).getByText("1 active")).toBeInTheDocument();
      expect(within(drawer).getByText("2 pending")).toBeInTheDocument();
      expect(within(drawer).getByText("Shot 01 / Take 2")).toBeInTheDocument();
      expect(within(drawer).getByText("Shot 02 / Take 1")).toBeInTheDocument();
      expect(within(drawer).getByText("Shot 03 / Take 3")).toBeInTheDocument();

      const pendingItems = within(drawer).getAllByRole("listitem");
      expect(pendingItems).toHaveLength(2);
      const firstPendingItem = pendingItems[0];
      if (!firstPendingItem) {
        throw new Error("Expected first pending queue item");
      }
      await user.click(within(firstPendingItem).getByRole("button", { name: "Cancel" }));
      expect(onCancelTake).toHaveBeenCalledWith("take-pending-1");

      const drawerCancelButtons = within(drawer).getAllByRole("button", { name: "Cancel" });
      const activeCancelButton = drawerCancelButtons[0];
      if (!activeCancelButton) {
        throw new Error("Expected active job cancel button");
      }
      await user.click(activeCancelButton);
      expect(onCancelTake).toHaveBeenCalledWith("take-active");

      await user.keyboard("{Escape}");
      expect(
        screen.queryByRole("region", { name: "Render Queue Drawer" }),
      ).not.toBeInTheDocument();
    });
  });

  describe("ErrorRecoveryBanner", () => {
    it("handles all 6 documented error codes with plain messages, primary recovery actions, and collapsible Diagnostic Details", async () => {
      const user = userEvent.setup();
      const writeTextMock = vi.fn<(text: string) => Promise<void>>().mockResolvedValue(undefined);
      Object.defineProperty(navigator, "clipboard", {
        configurable: true,
        value: { writeText: writeTextMock },
      });

      const onRetryLowerTier = vi.fn();
      const onRestartEngine = vi.fn();
      const onOpenModels = vi.fn();
      const onCopyInstallCommand = vi.fn();
      const onOpenStorageSettings = vi.fn();
      const onRetryDownload = vi.fn();
      const onDismiss = vi.fn();

      const cases: ReadonlyArray<{
        code: string;
        input: {
          error_code: string;
          message?: string;
          primary_action?: string;
          suggested_fallback?: Record<string, unknown>;
          diagnostic_detail?: string;
        };
        expectedMessage: string;
        expectedActionLabel: string;
        expectedDiagnosticSnippet: string;
        assertCallback: () => void;
      }> = [
        {
          code: "CUDA_OOM",
          input: {
            error_code: "CUDA_OOM",
            message:
              'Traceback (most recent call last):\n  File "runner.py", line 88\nRuntimeError: CUDA out of memory',
            suggested_fallback: { tier_override: "tier_low_8g" },
            diagnostic_detail:
              'Traceback (most recent call last):\n  File "runner.py", line 88\nRuntimeError: CUDA out of memory',
          },
          expectedMessage:
            "GPU ran out of memory at 720p (Standard). VRAM cache has been cleared.",
          expectedActionLabel: "Retry at 480p (Low-VRAM Tier)",
          expectedDiagnosticSnippet: "RuntimeError: CUDA out of memory",
          assertCallback: () => {
            expect(onRetryLowerTier).toHaveBeenCalledWith("tier_low_8g", {
              tier_override: "tier_low_8g",
            });
          },
        },
        {
          code: "ENGINE_DISCONNECTED",
          input: {
            error_code: "ENGINE_DISCONNECTED",
            diagnostic_detail: "ConnectionRefusedError: [WinError 10061] 127.0.0.1:8188",
          },
          expectedMessage: "Local inference engine on 127.0.0.1:8188 is not responding.",
          expectedActionLabel: "Restart Local Engine",
          expectedDiagnosticSnippet: "WinError 10061",
          assertCallback: () => {
            expect(onRestartEngine).toHaveBeenCalledTimes(1);
          },
        },
        {
          code: "MODEL_MISSING",
          input: {
            error_code: "MODEL_MISSING",
            primary_action: "Download Now (186 MB)",
            suggested_fallback: {
              model_id: "wan_cam_orbit_360_v1",
              filename: "wan_cam_orbit_360_v1.safetensors",
            },
            diagnostic_detail: "Missing file D:/RigSlate/models/loras/wan_cam_orbit_360_v1.safetensors",
          },
          expectedMessage:
            "Required model or camera LoRA wan_cam_orbit_360_v1.safetensors is not downloaded.",
          expectedActionLabel: "Download Now (186 MB)",
          expectedDiagnosticSnippet: "Missing file D:/RigSlate/models/loras",
          assertCallback: () => {
            expect(onOpenModels).toHaveBeenCalledWith("wan_cam_orbit_360_v1");
          },
        },
        {
          code: "NODE_MISSING",
          input: {
            error_code: "NODE_MISSING",
            suggested_fallback: {
              missing_node: "WanVideoWrapper",
              install_command: "git clone https://github.com/kijai/ComfyUI-WanVideoWrapper",
            },
            diagnostic_detail: "git clone https://github.com/kijai/ComfyUI-WanVideoWrapper",
          },
          expectedMessage: "External ComfyUI is missing required node WanVideoWrapper.",
          expectedActionLabel: "Copy Install Command",
          expectedDiagnosticSnippet: "ComfyUI-WanVideoWrapper",
          assertCallback: () => {
            expect(onCopyInstallCommand).toHaveBeenCalledWith(
              "git clone https://github.com/kijai/ComfyUI-WanVideoWrapper",
            );
          },
        },
        {
          code: "DISK_LOW",
          input: {
            error_code: "DISK_LOW",
            diagnostic_detail: "Free space 1.2 GB below 2.0 GB safety threshold",
          },
          expectedMessage:
            "Less than 2 GB free on project drive. Free space or change storage path.",
          expectedActionLabel: "Open Storage Settings",
          expectedDiagnosticSnippet: "below 2.0 GB safety threshold",
          assertCallback: () => {
            expect(onOpenStorageSettings).toHaveBeenCalledTimes(1);
          },
        },
        {
          code: "CHECKSUM_MISMATCH",
          input: {
            error_code: "CHECKSUM_MISMATCH",
            suggested_fallback: { model_id: "wan22_i2v_5b_q4" },
            diagnostic_detail: "expected=aaaa actual=bbbb",
          },
          expectedMessage:
            "Downloaded weight failed SHA-256 verification and was discarded.",
          expectedActionLabel: "Retry Download",
          expectedDiagnosticSnippet: "expected=aaaa actual=bbbb",
          assertCallback: () => {
            expect(onRetryDownload).toHaveBeenCalledWith("wan22_i2v_5b_q4");
          },
        },
      ];

      for (const testCase of cases) {
        const { unmount } = render(
          <ErrorRecoveryBanner
            error={testCase.input}
            onRetryLowerTier={onRetryLowerTier}
            onRestartEngine={onRestartEngine}
            onOpenModels={onOpenModels}
            onCopyInstallCommand={onCopyInstallCommand}
            onOpenStorageSettings={onOpenStorageSettings}
            onRetryDownload={onRetryDownload}
            onDismiss={onDismiss}
          />,
        );

        const alert = screen.getByRole("alert");
        expect(within(alert).getByText(testCase.code)).toBeInTheDocument();
        expect(within(alert).getByText(testCase.expectedMessage)).toBeInTheDocument();

        const detailsButton = within(alert).getByRole("button", { name: "Diagnostic Details" });
        expect(detailsButton).toHaveAttribute("aria-expanded", "false");
        expect(
          within(alert).queryByText(new RegExp(testCase.expectedDiagnosticSnippet)),
        ).not.toBeInTheDocument();

        await user.click(detailsButton);
        expect(detailsButton).toHaveAttribute("aria-expanded", "true");
        expect(
          within(alert).getByText(new RegExp(testCase.expectedDiagnosticSnippet)),
        ).toBeInTheDocument();

        await user.click(detailsButton);
        expect(detailsButton).toHaveAttribute("aria-expanded", "false");

        const primaryButton = within(alert).getByRole("button", {
          name: testCase.expectedActionLabel,
        });
        await user.click(primaryButton);
        await waitFor(() => {
          testCase.assertCallback();
        });

        unmount();
      }
    });
  });

  describe("SetupWizardModal", () => {
    it("renders detected hardware and VRAM, shows amber VRAM Warning when overriding higher tier, lists Starter Pack files, and saves setup_completed: true", async () => {
      const user = userEvent.setup();
      const status = makeSystemStatus({ setup_completed: false });
      const { calls } = setupModelsApiMock(status);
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
      expect(within(dialog).getByText("NVIDIA RTX 4070")).toBeInTheDocument();
      expect(within(dialog).getByText("12.0 GB / 10.2 GB")).toBeInTheDocument();
      expect(within(dialog).getByText("32.0 GB RAM")).toBeInTheDocument();
      expect(within(dialog).getByText("FFmpeg Ready")).toBeInTheDocument();

      const packList = await within(dialog).findByRole("list", { name: "Starter pack files" });
      expect(within(packList).getByText("Wan 2.2 14B I2V Q5_K_M")).toBeInTheDocument();
      expect(within(packList).getByText("wan22_i2v_14b_q5_k_m.gguf")).toBeInTheDocument();
      expect(within(packList).getByText("5.00 GiB")).toBeInTheDocument();

      expect(
        within(dialog).queryByText(/VRAM Warning: Selected tier exceeds detected GPU budget/i),
      ).not.toBeInTheDocument();

      const tierSelect = within(dialog).getByLabelText("Execution Tier Profile");
      await user.selectOptions(tierSelect, "tier_pro_24g" satisfies HardwareTierId);

      const vramWarning = within(dialog).getByRole("alert");
      expect(vramWarning).toHaveTextContent(
        "VRAM Warning: Selected tier exceeds detected GPU budget",
      );
      expect(vramWarning).toHaveClass("border-l-[#E2A93B]");

      expect(
        await within(dialog).findByText("24 GB+ Pro Pack (720p+)"),
      ).toBeInTheDocument();
      expect(within(dialog).getByText("Start-Frame Generator Q4")).toBeInTheDocument();

      await user.click(within(dialog).getByRole("button", { name: "Save & Open Studio" }));

      await waitFor(() => {
        const patchCall = calls.find(
          (call) => call.method === "PATCH" && call.path === "/api/v1/system/settings",
        );
        expect(patchCall).toBeDefined();
        expect(patchCall?.body).toMatchObject({
          projects_root: "D:/RigSlate/projects",
          models_dir: "D:/RigSlate/models",
          hardware_tier_override: "tier_pro_24g",
          setup_completed: true,
        });
      });

      expect(onComplete).toHaveBeenCalledWith(
        expect.objectContaining({
          setup_completed: true,
          hardware: expect.objectContaining({
            active_tier: "tier_pro_24g",
            tier_overridden: true,
          }),
        }),
      );
      expect(onClose).toHaveBeenCalledTimes(1);
    });
  });

  describe("ModelManagerView", () => {
    it("renders Disk Usage Breakdown, 4 Starter Packs, kind filters, live WS progress bar, and Verify SHA-256 / Delete confirmation", async () => {
      const user = userEvent.setup();
      const status = makeSystemStatus({ setup_completed: true });
      const { calls } = setupModelsApiMock(status);
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <ModelManagerView
          systemStatus={status}
          downloadProgressByModel={{
            wan_cam_orbit_360_v1: {
              bytesDone: 104_857_600,
              bytesTotal: 209_715_200,
              speedBps: 26_214_400,
              status: "downloading",
            },
          }}
        />,
        queryClient,
      );

      expect(await screen.findByText("Disk Usage Breakdown")).toBeInTheDocument();
      const totalInstalledCard = (await screen.findByText("4 weights cached")).parentElement;
      if (!totalInstalledCard) {
        throw new Error("Expected Total Installed summary card");
      }
      expect(within(totalInstalledCard).getByText("7.68 GB")).toBeInTheDocument();
      expect(screen.getByText("150.00 GB")).toBeInTheDocument();
      expect(screen.getByText("128.0 MB")).toBeInTheDocument();
      expect(
        screen.getByRole("img", { name: /Installed disk usage breakdown:/i }),
      ).toBeInTheDocument();

      expect(screen.getByText("8 GB Low-VRAM Pack (480p)")).toBeInTheDocument();
      expect(screen.getByText("12 GB Mid-VRAM Pack (480p)")).toBeInTheDocument();
      expect(screen.getByText("16 GB Standard Pack (720p)")).toBeInTheDocument();
      expect(screen.getByText("24 GB+ Pro Pack (720p+)")).toBeInTheDocument();

      const liveProgressBar = screen.getByRole("progressbar", {
        name: "Orbit 360 Camera LoRA download progress",
      });
      expect(liveProgressBar).toHaveAttribute("aria-valuenow", "50");
      expect(screen.getByText("25.0 MB/s")).toBeInTheDocument();
      expect(screen.getByText("100.0 MB / 200.0 MB")).toBeInTheDocument();

      const filterTabs = screen.getByRole("tablist", { name: "Filter models by kind" });
      await user.click(within(filterTabs).getByRole("tab", { name: /Camera LoRAs/i }));
      const modelList = screen.getByRole("list", { name: "Registered models" });
      expect(within(modelList).getAllByRole("listitem")).toHaveLength(2);
      expect(within(modelList).getByText("Dolly Push-In Camera LoRA")).toBeInTheDocument();
      expect(within(modelList).getByText("Orbit 360 Camera LoRA")).toBeInTheDocument();

      await user.click(within(filterTabs).getByRole("tab", { name: /Video Backbones/i }));
      expect(within(modelList).getAllByRole("listitem")).toHaveLength(2);
      expect(within(modelList).getByText("Wan 2.2 14B I2V Q5_K_M")).toBeInTheDocument();

      await user.click(within(filterTabs).getByRole("tab", { name: /Text \/ VAE/i }));
      expect(within(modelList).getAllByRole("listitem")).toHaveLength(2);
      expect(within(modelList).getByText("UMT5-XXL Text Encoder FP8")).toBeInTheDocument();

      await user.click(within(filterTabs).getByRole("tab", { name: /Image \/ Aux/i }));
      expect(within(modelList).getAllByRole("listitem")).toHaveLength(1);
      expect(within(modelList).getByText("Start-Frame Generator Q4")).toBeInTheDocument();

      await user.click(within(filterTabs).getByRole("tab", { name: /^All/i }));
      expect(within(modelList).getAllByRole("listitem")).toHaveLength(7);

      const wan14bRow = within(modelList)
        .getByText("Wan 2.2 14B I2V Q5_K_M")
        .closest("li");
      if (!wan14bRow) {
        throw new Error("Expected Wan 2.2 14B list item");
      }
      await user.click(within(wan14bRow).getByRole("button", { name: "Verify SHA-256" }));

      await waitFor(() => {
        expect(
          calls.some(
            (call) =>
              call.method === "POST" && call.path === "/api/v1/models/wan22_i2v_14b_q5/verify",
          ),
        ).toBe(true);
      });
      expect(
        await screen.findByText("SHA-256 verified for wan22_i2v_14b_q5."),
      ).toBeInTheDocument();

      const dollyLoraRow = within(modelList)
        .getByText("Dolly Push-In Camera LoRA")
        .closest("li");
      if (!dollyLoraRow) {
        throw new Error("Expected Dolly Push-In Camera LoRA list item");
      }

      await user.click(within(dollyLoraRow).getByRole("button", { name: "Delete" }));
      expect(
        calls.some(
          (call) =>
            call.method === "DELETE" && call.path === "/api/v1/models/wan_cam_dolly_in_v1",
        ),
      ).toBe(false);

      await user.click(within(dollyLoraRow).getByRole("button", { name: "Cancel" }));
      expect(within(dollyLoraRow).getByRole("button", { name: "Delete" })).toBeInTheDocument();

      await user.click(within(dollyLoraRow).getByRole("button", { name: "Delete" }));
      await user.click(within(dollyLoraRow).getByRole("button", { name: "Confirm Delete" }));

      await waitFor(() => {
        expect(
          calls.some(
            (call) =>
              call.method === "DELETE" && call.path === "/api/v1/models/wan_cam_dolly_in_v1",
          ),
        ).toBe(true);
      });
      expect(
        await screen.findByText("Removed local weight wan_cam_dolly_in_v1."),
      ).toBeInTheDocument();
    });
  });

  describe("useStudioShortcuts", () => {
    it("fires all 8 studio shortcuts outside inputs and suppresses non-Ctrl/Cmd shortcuts inside textarea while keeping Ctrl+Enter active", () => {
      const handlers: Required<Omit<StudioShortcutHandlers, "enabled">> = {
        onTogglePlay: vi.fn(),
        onStepFrame: vi.fn(),
        onQueueRender: vi.fn(),
        onRerollRender: vi.fn(),
        onToggleCompare: vi.fn(),
        onMarkHeroTake: vi.fn(),
        onToggleLeftPane: vi.fn(),
        onToggleRightPane: vi.fn(),
        onSelectTakeIndex: vi.fn(),
      };

      function ShortcutHarness() {
        useStudioShortcuts(handlers);
        return (
          <div>
            <button type="button">Stage Focus Target</button>
            <textarea aria-label="Prompt editor" />
          </div>
        );
      }

      render(<ShortcutHarness />);

      const stageButton = screen.getByRole("button", { name: "Stage Focus Target" });
      stageButton.focus();

      fireEvent.keyDown(stageButton, { key: " ", code: "Space" });
      expect(handlers.onTogglePlay).toHaveBeenCalledTimes(1);

      fireEvent.keyDown(stageButton, { key: "ArrowLeft" });
      fireEvent.keyDown(stageButton, { key: "ArrowRight" });
      expect(handlers.onStepFrame).toHaveBeenNthCalledWith(1, -1);
      expect(handlers.onStepFrame).toHaveBeenNthCalledWith(2, 1);

      fireEvent.keyDown(stageButton, { key: "Enter", ctrlKey: true });
      expect(handlers.onQueueRender).toHaveBeenCalledTimes(1);

      fireEvent.keyDown(stageButton, { key: "R", shiftKey: true });
      expect(handlers.onRerollRender).toHaveBeenCalledTimes(1);

      fireEvent.keyDown(stageButton, { key: "c" });
      expect(handlers.onToggleCompare).toHaveBeenCalledTimes(1);

      fireEvent.keyDown(stageButton, { key: "h" });
      expect(handlers.onMarkHeroTake).toHaveBeenCalledTimes(1);

      fireEvent.keyDown(stageButton, { key: "[" });
      fireEvent.keyDown(stageButton, { key: "]" });
      expect(handlers.onToggleLeftPane).toHaveBeenCalledTimes(1);
      expect(handlers.onToggleRightPane).toHaveBeenCalledTimes(1);

      for (let digit = 1; digit <= 9; digit += 1) {
        fireEvent.keyDown(stageButton, { key: String(digit) });
      }
      expect(handlers.onSelectTakeIndex).toHaveBeenCalledTimes(9);
      for (let index = 0; index < 9; index += 1) {
        expect(handlers.onSelectTakeIndex).toHaveBeenNthCalledWith(index + 1, index);
      }

      vi.clearAllMocks();

      const promptTextarea = screen.getByRole("textbox", { name: "Prompt editor" });
      promptTextarea.focus();

      fireEvent.keyDown(promptTextarea, { key: " ", code: "Space" });
      fireEvent.keyDown(promptTextarea, { key: "ArrowLeft" });
      fireEvent.keyDown(promptTextarea, { key: "ArrowRight" });
      fireEvent.keyDown(promptTextarea, { key: "R", shiftKey: true });
      fireEvent.keyDown(promptTextarea, { key: "c" });
      fireEvent.keyDown(promptTextarea, { key: "h" });
      fireEvent.keyDown(promptTextarea, { key: "[" });
      fireEvent.keyDown(promptTextarea, { key: "]" });
      for (let digit = 1; digit <= 9; digit += 1) {
        fireEvent.keyDown(promptTextarea, { key: String(digit) });
      }

      expect(handlers.onTogglePlay).not.toHaveBeenCalled();
      expect(handlers.onStepFrame).not.toHaveBeenCalled();
      expect(handlers.onRerollRender).not.toHaveBeenCalled();
      expect(handlers.onToggleCompare).not.toHaveBeenCalled();
      expect(handlers.onMarkHeroTake).not.toHaveBeenCalled();
      expect(handlers.onToggleLeftPane).not.toHaveBeenCalled();
      expect(handlers.onToggleRightPane).not.toHaveBeenCalled();
      expect(handlers.onSelectTakeIndex).not.toHaveBeenCalled();

      fireEvent.keyDown(promptTextarea, { key: "Enter", ctrlKey: true });
      fireEvent.keyDown(promptTextarea, { key: "Enter", metaKey: true });
      expect(handlers.onQueueRender).toHaveBeenCalledTimes(2);
    });

    it("falls back to studioStore toggles for c, [, and ] when custom handlers are omitted", () => {
      function StoreFallbackHarness() {
        useStudioShortcuts({});
        return <div tabIndex={0}>Canvas</div>;
      }

      render(<StoreFallbackHarness />);
      const canvas = screen.getByText("Canvas");
      canvas.focus();

      expect(useStudioStore.getState().compareMode).toBe("off");
      expect(useStudioStore.getState().leftPaneOpen).toBe(true);
      expect(useStudioStore.getState().rightPaneOpen).toBe(true);

      fireEvent.keyDown(canvas, { key: "c" });
      expect(useStudioStore.getState().compareMode).toBe("wipe");

      fireEvent.keyDown(canvas, { key: "[" });
      expect(useStudioStore.getState().leftPaneOpen).toBe(false);

      fireEvent.keyDown(canvas, { key: "]" });
      expect(useStudioStore.getState().rightPaneOpen).toBe(false);
    });
  });
});
