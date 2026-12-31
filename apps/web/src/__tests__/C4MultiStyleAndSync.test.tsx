import { QueryClient, QueryClientProvider, notifyManager } from "@tanstack/react-query";
import { act, cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { type ReactElement, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ShotInspector } from "../components/inspector/ShotInspector";
import { StartFrameStudioModal } from "../components/stage/StartFrameStudioModal";
import { RoughCutTimeline } from "../components/timeline/RoughCutTimeline";
import type {
  Asset,
  CameraPreset,
  HardwareTierId,
  Shot,
  ShotParams,
  StartFrameGenerateResponse,
  Take,
  TimelineExportRequest,
  TimelineExportResponse,
  TimelineState,
  VisualStyle,
} from "../types/api";

interface RecordedHttpCall {
  method: string;
  path: string;
  body: unknown;
}

const ALL_VISUAL_STYLES: ReadonlyArray<VisualStyle> = [
  "live_action_realism",
  "anime_2d",
  "cgi_3d",
  "cartoon_stylized",
  "custom_raw",
];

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
    visual_style: "custom_raw",
    subtle_film_grain: false,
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
    id: "shot-c4-1",
    project_id: "proj-c4",
    title: "Shot 01 - Rain Street Reveal",
    sort_order: 0,
    start_frame_asset_id: "asset-sf-c4-1",
    hero_take_id: "take-c4-1",
    prompt: "Close-up of courier stepping under wet neon awning at dusk",
    negative_prompt: "",
    preset_id: "dolly_push_in",
    params: makeShotParams(),
    created_at: "2026-04-01T10:00:00Z",
    updated_at: "2026-04-01T10:00:00Z",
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
    id: "asset-sf-c4-1",
    project_id: "proj-c4",
    kind: "start_frame",
    rel_path: "assets/start_frames/sf_c4_01.png",
    sha256: "a".repeat(64),
    width: 1280,
    height: 720,
    duration_ms: null,
    fps: null,
    file_size_bytes: 820_000,
    media_url: "/media/proj-c4/start_frames/sf_c4_01.png",
    created_at: "2026-04-01T10:00:00Z",
    ...overrides,
  };
}

function makeTake(overrides: Partial<Take> = {}): Take {
  return {
    id: "take-c4-1",
    shot_id: "shot-c4-1",
    project_id: "proj-c4",
    asset_id: "asset-take-c4-1",
    media_url: "/media/proj-c4/takes/take-c4-1.mp4",
    thumbnail_rel_path: "takes/take-c4-1.jpg",
    thumbnail_url: "/media/proj-c4/takes/take-c4-1.jpg",
    status: "completed",
    tier_profile: "tier_std_16g",
    engine_id: "comfyui",
    seed: 88421,
    workflow_hash: "b".repeat(64),
    resolved_params: {
      duration_sec: 5,
      fps: 24,
      audio_mode: "mmaudio",
      has_audio: true,
    },
    error_code: null,
    error_message: null,
    suggested_fallback: null,
    peak_vram_mb: 11_200,
    render_duration_ms: 42_500,
    has_audio: true,
    audio_mean_volume_db: -18.0,
    chain_group_id: null,
    chain_index: 0,
    created_at: "2026-04-01T10:05:00Z",
    started_at: "2026-04-01T10:05:02Z",
    completed_at: "2026-04-01T10:05:44Z",
    ...overrides,
  };
}

function makeStartFrameResponse(
  overrides: Partial<StartFrameGenerateResponse> = {},
): StartFrameGenerateResponse {
  return {
    asset: makeAsset({
      id: "asset-sf-realvis-1",
      rel_path: "assets/start_frames/realvis_01.png",
      width: 1280,
      height: 720,
      media_url: "/media/proj-c4/start_frames/realvis_01.png",
    }),
    shot_id: "shot-c4-1",
    model_used: "realvisxl_v5_fp16",
    tier_profile: "tier_std_16g",
    seed: 314159,
    workflow_hash: "c".repeat(64),
    character_ref_count: 0,
    evicted_previous_models: true,
    visual_style: "live_action_realism",
    subtle_film_grain: true,
    ...overrides,
  };
}

function makeSyncTimelineState(): TimelineState {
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
    seed: 40101,
    has_audio: true,
    audio_mean_volume_db: -18.2,
    media_url: "/media/proj-c4/takes/take-1a.mp4",
    thumbnail_url: "/media/proj-c4/takes/take-1a.jpg",
  });

  const shot2 = makeShot({
    id: "shot-2",
    title: "Shot 02 - Rooftop Bridge",
    sort_order: 1,
    hero_take_id: "take-2a",
    params: makeShotParams({
      duration_sec: 3,
      audio_mode: "ltx_native",
      enable_audio: true,
      engine_backend: "ltx_i2v",
    }),
  });
  const take2a = makeTake({
    id: "take-2a",
    shot_id: "shot-2",
    seed: 40202,
    has_audio: true,
    audio_mean_volume_db: -17.6,
    media_url: "/media/proj-c4/takes/take-2a.mp4",
    thumbnail_url: "/media/proj-c4/takes/take-2a.jpg",
    resolved_params: {
      duration_sec: 3,
      fps: 24,
      audio_mode: "ltx_native",
      has_audio: true,
    },
  });

  return {
    project_id: "proj-c4",
    default_aspect_ratio: "16:9",
    default_fps: 24,
    shots: [
      {
        shot: shot1,
        hero_take: take1a,
        completed_takes: [take1a],
        start_frame_url: "/media/proj-c4/start_frames/sf-1.png",
      },
      {
        shot: shot2,
        hero_take: take2a,
        completed_takes: [take2a],
        start_frame_url: "/media/proj-c4/start_frames/sf-2.png",
      },
    ],
    exports: [],
  };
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
  const [prompt, setPrompt] = useState("Camera tracks courier along rain-slick street");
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

describe("Cycle 4 Multi-Style Controls and Timeline Audio Sync Suite", () => {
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

  describe("StartFrameStudioModal", () => {
    it("renders all 5 Visual Style radio buttons with aria-checked toggling and gates subtle film grain to live_action_realism only", async () => {
      const user = userEvent.setup();

      render(
        <StartFrameStudioModal
          open={true}
          onClose={vi.fn()}
          projectId="proj-c4"
          activeShot={makeShot()}
          activeTier="tier_std_16g"
          defaultAspectRatio="16:9"
          characterRefs={[]}
          onUploadCharacterRef={vi.fn(async () => makeAsset())}
          onDeleteCharacterRef={vi.fn(async () => undefined)}
          onStartFrameGenerated={vi.fn()}
        />,
      );

      const styleGroup = screen.getByTestId("startframe-visual-style-group");
      expect(styleGroup).toHaveAttribute("role", "radiogroup");

      for (const styleValue of ALL_VISUAL_STYLES) {
        const radio = screen.getByTestId(`startframe-style-${styleValue}`);
        expect(radio).toHaveAttribute("role", "radio");
        expect(radio).toHaveAttribute(
          "aria-checked",
          styleValue === "custom_raw" ? "true" : "false",
        );
      }

      expect(
        screen.queryByTestId("startframe-film-grain-toggle"),
      ).not.toBeInTheDocument();

      await user.click(screen.getByTestId("startframe-style-live_action_realism"));
      expect(
        screen.getByTestId("startframe-style-live_action_realism"),
      ).toHaveAttribute("aria-checked", "true");
      expect(screen.getByTestId("startframe-style-custom_raw")).toHaveAttribute(
        "aria-checked",
        "false",
      );

      const filmGrainToggle = screen.getByTestId(
        "startframe-film-grain-toggle",
      ) as HTMLInputElement;
      expect(filmGrainToggle).toBeInTheDocument();
      expect(filmGrainToggle.checked).toBe(false);

      await user.click(filmGrainToggle);
      expect(filmGrainToggle.checked).toBe(true);

      await user.click(screen.getByTestId("startframe-style-anime_2d"));
      expect(screen.getByTestId("startframe-style-anime_2d")).toHaveAttribute(
        "aria-checked",
        "true",
      );
      expect(
        screen.getByTestId("startframe-style-live_action_realism"),
      ).toHaveAttribute("aria-checked", "false");
      expect(
        screen.queryByTestId("startframe-film-grain-toggle"),
      ).not.toBeInTheDocument();

      await user.click(screen.getByTestId("startframe-style-cgi_3d"));
      expect(screen.getByTestId("startframe-style-cgi_3d")).toHaveAttribute(
        "aria-checked",
        "true",
      );
      expect(
        screen.queryByTestId("startframe-film-grain-toggle"),
      ).not.toBeInTheDocument();

      await user.click(screen.getByTestId("startframe-style-cartoon_stylized"));
      expect(
        screen.getByTestId("startframe-style-cartoon_stylized"),
      ).toHaveAttribute("aria-checked", "true");
      expect(
        screen.queryByTestId("startframe-film-grain-toggle"),
      ).not.toBeInTheDocument();

      await user.click(screen.getByTestId("startframe-style-custom_raw"));
      expect(screen.getByTestId("startframe-style-custom_raw")).toHaveAttribute(
        "aria-checked",
        "true",
      );
      expect(
        screen.queryByTestId("startframe-film-grain-toggle"),
      ).not.toBeInTheDocument();
    });

    it("includes realvisxl_v5 in Model Engine dropdown and shows Auto RealVisXL V5.0 hint only when auto and live_action_realism are active", async () => {
      const user = userEvent.setup();

      render(
        <StartFrameStudioModal
          open={true}
          onClose={vi.fn()}
          projectId="proj-c4"
          activeShot={makeShot()}
          activeTier="tier_std_16g"
          defaultAspectRatio="16:9"
          characterRefs={[]}
          onUploadCharacterRef={vi.fn(async () => makeAsset())}
          onDeleteCharacterRef={vi.fn(async () => undefined)}
          onStartFrameGenerated={vi.fn()}
        />,
      );

      const modelSelect = screen.getByLabelText("Model Engine") as HTMLSelectElement;
      expect(modelSelect.value).toBe("auto");

      const realVisOption = within(modelSelect).getByRole("option", {
        name: "RealVisXL V5.0 (Photorealism)",
      }) as HTMLOptionElement;
      expect(realVisOption.value).toBe("realvisxl_v5");

      expect(
        screen.queryByText(
          "Auto selects RealVisXL V5.0 for photorealistic 35mm stills.",
        ),
      ).not.toBeInTheDocument();

      await user.click(screen.getByTestId("startframe-style-live_action_realism"));

      const hint = screen.getByTestId("startframe-auto-realvis-hint");
      expect(hint).toHaveTextContent(
        "Auto selects RealVisXL V5.0 for photorealistic 35mm stills.",
      );

      await user.selectOptions(modelSelect, "realvisxl_v5");
      expect(modelSelect.value).toBe("realvisxl_v5");
      expect(
        screen.queryByTestId("startframe-auto-realvis-hint"),
      ).not.toBeInTheDocument();

      await user.selectOptions(modelSelect, "auto");
      expect(screen.getByTestId("startframe-auto-realvis-hint")).toBeInTheDocument();

      await user.click(screen.getByTestId("startframe-style-anime_2d"));
      expect(
        screen.queryByTestId("startframe-auto-realvis-hint"),
      ).not.toBeInTheDocument();
    });

    it("submits exact visual_style, subtle_film_grain, and model_preference in generateStartFrame requests", async () => {
      const user = userEvent.setup();
      const recordedCalls: RecordedHttpCall[] = [];
      let callIndex = 0;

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
        recordedCalls.push({ method, path: url.pathname, body });

        if (
          method === "POST" &&
          url.pathname === "/api/v1/projects/proj-c4/start-frame/generate"
        ) {
          callIndex += 1;
          if (callIndex === 1) {
            return jsonResponse(
              makeStartFrameResponse({
                model_used: "realvisxl_v5_fp16",
                visual_style: "live_action_realism",
                subtle_film_grain: true,
              }),
              200,
            );
          }
          return jsonResponse(
            makeStartFrameResponse({
              model_used: "flux1_schnell_fp8",
              visual_style: "anime_2d",
              subtle_film_grain: false,
            }),
            200,
          );
        }

        return jsonResponse(
          { error_code: "NOT_FOUND", message: "Unexpected route" },
          404,
        );
      });
      vi.stubGlobal("fetch", fetchMock);

      const onStartFrameGenerated = vi.fn<(result: StartFrameGenerateResponse) => void>();

      render(
        <StartFrameStudioModal
          open={true}
          onClose={vi.fn()}
          projectId="proj-c4"
          activeShot={makeShot()}
          activeTier="tier_std_16g"
          defaultAspectRatio="16:9"
          characterRefs={[]}
          onUploadCharacterRef={vi.fn(async () => makeAsset())}
          onDeleteCharacterRef={vi.fn(async () => undefined)}
          onStartFrameGenerated={onStartFrameGenerated}
        />,
      );

      await user.click(screen.getByTestId("startframe-style-live_action_realism"));
      await user.click(screen.getByTestId("startframe-film-grain-toggle"));
      await user.selectOptions(screen.getByLabelText("Model Engine"), "realvisxl_v5");
      await user.click(screen.getByRole("button", { name: "Generate Start Frame" }));

      await waitFor(() => {
        expect(onStartFrameGenerated).toHaveBeenCalledTimes(1);
      });

      expect(recordedCalls[0]).toEqual({
        method: "POST",
        path: "/api/v1/projects/proj-c4/start-frame/generate",
        body: {
          prompt: "Close-up of courier stepping under wet neon awning at dusk",
          negative_prompt: "",
          aspect_ratio: "16:9",
          seed: null,
          character_ref_asset_ids: [],
          identity_weight: 0.75,
          model_preference: "realvisxl_v5",
          visual_style: "live_action_realism",
          subtle_film_grain: true,
          shot_id: "shot-c4-1",
        },
      });
      expect(screen.getByText("RealVisXL V5.0")).toBeInTheDocument();

      // Switch to anime_2d and auto model; subtle_film_grain must normalize to false
      await user.click(screen.getByTestId("startframe-style-anime_2d"));
      await user.selectOptions(screen.getByLabelText("Model Engine"), "auto");
      await user.click(screen.getByRole("button", { name: "Generate Start Frame" }));

      await waitFor(() => {
        expect(onStartFrameGenerated).toHaveBeenCalledTimes(2);
      });

      expect(recordedCalls[1]).toEqual({
        method: "POST",
        path: "/api/v1/projects/proj-c4/start-frame/generate",
        body: {
          prompt: "Close-up of courier stepping under wet neon awning at dusk",
          negative_prompt: "",
          aspect_ratio: "16:9",
          seed: null,
          character_ref_asset_ids: [],
          identity_weight: 0.75,
          model_preference: "auto",
          visual_style: "anime_2d",
          subtle_film_grain: false,
          shot_id: "shot-c4-1",
        },
      });
    });
  });

  describe("ShotInspector", () => {
    it("exposes all 5 visual styles, patches visual_style, and gates inspector-film-grain-toggle to live_action_realism", async () => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

      render(<ShotInspectorHarness onParamsPatch={onParamsPatch} />);

      const styleSelect = screen.getByTestId(
        "inspector-visual-style-select",
      ) as HTMLSelectElement;
      expect(styleSelect.value).toBe("custom_raw");
      expect(Array.from(styleSelect.options).map((opt) => opt.value)).toEqual([
        "live_action_realism",
        "anime_2d",
        "cgi_3d",
        "cartoon_stylized",
        "custom_raw",
      ]);

      expect(
        screen.queryByTestId("inspector-film-grain-toggle"),
      ).not.toBeInTheDocument();

      await user.selectOptions(styleSelect, "live_action_realism");
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        visual_style: "live_action_realism",
      });

      const grainToggle = screen.getByTestId(
        "inspector-film-grain-toggle",
      ) as HTMLInputElement;
      expect(grainToggle).toBeInTheDocument();
      expect(grainToggle.checked).toBe(false);

      await user.click(grainToggle);
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        subtle_film_grain: true,
      });
      expect(grainToggle.checked).toBe(true);

      await user.click(grainToggle);
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        subtle_film_grain: false,
      });
      expect(grainToggle.checked).toBe(false);

      for (const nonRealismStyle of [
        "anime_2d",
        "cgi_3d",
        "cartoon_stylized",
        "custom_raw",
      ] as const) {
        await user.selectOptions(styleSelect, nonRealismStyle);
        expect(onParamsPatch).toHaveBeenLastCalledWith({
          visual_style: nonRealismStyle,
        });
        expect(
          screen.queryByTestId("inspector-film-grain-toggle"),
        ).not.toBeInTheDocument();
      }
    });

    it("lists updated Wan 2.2 Dual-Expert MoE and LTX-2.3 2-Stage HD Native AV labels and shows grounded ambient sound helper copy", async () => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

      render(<ShotInspectorHarness onParamsPatch={onParamsPatch} />);

      const backendSelect = screen.getByLabelText(
        "Inference Engine Backend",
      ) as HTMLSelectElement;

      const wanOption = within(backendSelect).getByRole("option", {
        name: "Wan 2.2 Dual-Expert MoE (720p)",
      }) as HTMLOptionElement;
      expect(wanOption.value).toBe("wan22_i2v");

      const ltxOption = within(backendSelect).getByRole("option", {
        name: "LTX-2.3 2-Stage HD Native AV",
      }) as HTMLOptionElement;
      expect(ltxOption.value).toBe("ltx_i2v");

      const audioGroup = screen.getByRole("group", {
        name: "Audio synthesis mode",
      });
      await user.click(within(audioGroup).getByRole("button", { name: "MMAudio SFX" }));

      expect(
        screen.getByText(
          /Leave blank to generate grounded ambient sound matched to on-screen motion \(24 fps MMAudio \/ 2-stage LTX-2\.3\)\./i,
        ),
      ).toBeInTheDocument();
    });
  });

  describe("RoughCutTimeline", () => {
    it("defaults timeline-normalize-loudness-toggle to true, toggles normalize_loudness in export payload, and displays Loudness Normalized and A/V Sync badges", async () => {
      const user = userEvent.setup();
      const calls: RecordedHttpCall[] = [];
      let timelineState = makeSyncTimelineState();
      let exportCount = 0;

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

        if (method === "GET" && url.pathname === "/api/v1/projects/proj-c4/timeline") {
          return jsonResponse(timelineState);
        }

        if (
          method === "POST" &&
          url.pathname === "/api/v1/projects/proj-c4/timeline/export"
        ) {
          exportCount += 1;
          const request = body as TimelineExportRequest;
          const exportAsset = makeAsset({
            id: `export-c4-${exportCount}`,
            kind: "timeline_export",
            rel_path: `exports/sync_cut_${exportCount}.mp4`,
            width: 1280,
            height: 720,
            duration_ms: 8000,
            fps: request.fps ?? 24,
            file_size_bytes: 4_500_000,
            media_url: `/media/proj-c4/exports/sync_cut_${exportCount}.mp4`,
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
            audible_clip_count: 2,
            audio_mean_volume_db: -18.0,
            loudness_normalized: Boolean(request.normalize_loudness),
            av_sync_delta_ms: request.normalize_loudness ? 18 : 62,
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
          projectId="proj-c4"
          projectName="Cycle 4 Sync Cut"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      await screen.findByRole("list", {
        name: "Rough-cut storyboard shot sequence",
      });

      const loudnessToggle = screen.getByTestId(
        "timeline-normalize-loudness-toggle",
      ) as HTMLInputElement;
      expect(loudnessToggle.checked).toBe(true);
      expect(
        screen.getByText("Balances volume across cuts before crossfading."),
      ).toBeInTheDocument();

      await user.click(
        screen.getByRole("button", { name: "Export Rough-Cut Reel" }),
      );

      const loudnessBadge = await screen.findByTestId(
        "timeline-export-loudness-badge",
      );
      expect(loudnessBadge).toHaveTextContent("Loudness Normalized");

      const avSyncBadge = screen.getByTestId("timeline-export-avsync-badge");
      expect(avSyncBadge).toHaveTextContent("A/V Sync 18ms");

      const exportCallsFirst = calls.filter(
        (call) =>
          call.method === "POST" &&
          call.path === "/api/v1/projects/proj-c4/timeline/export",
      );
      expect(exportCallsFirst).toHaveLength(1);
      expect(exportCallsFirst[0]?.body).toEqual(
        expect.objectContaining({
          include_audio_track: true,
          preserve_clip_audio: true,
          normalize_loudness: true,
        }),
      );

      await user.click(loudnessToggle);
      expect(loudnessToggle.checked).toBe(false);

      await user.click(
        screen.getByRole("button", { name: "Export Rough-Cut Reel" }),
      );

      await waitFor(() => {
        expect(
          screen.getByTestId("timeline-export-avsync-badge"),
        ).toHaveTextContent("A/V Sync 62ms");
      });

      expect(
        screen.queryByTestId("timeline-export-loudness-badge"),
      ).not.toBeInTheDocument();

      const exportCallsAll = calls.filter(
        (call) =>
          call.method === "POST" &&
          call.path === "/api/v1/projects/proj-c4/timeline/export",
      );
      expect(exportCallsAll).toHaveLength(2);
      expect(exportCallsAll[1]?.body).toEqual(
        expect.objectContaining({
          include_audio_track: true,
          preserve_clip_audio: true,
          normalize_loudness: false,
        }),
      );
    });
  });
});
