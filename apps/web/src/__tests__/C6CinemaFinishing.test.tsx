import { QueryClient, QueryClientProvider, notifyManager } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_KOKORO_VOICE_ID } from "../api/audioClient";
import { RigSlateApiError } from "../api/client";
import {
  exportTimelineReel,
  listLutPresets,
  studioFeaturesClient,
} from "../api/studioFeaturesClient";
import { ShotInspector } from "../components/inspector/ShotInspector";
import { RoughCutTimeline } from "../components/timeline/RoughCutTimeline";
import type {
  Asset,
  CameraPreset,
  LutPresetInfo,
  Shot,
  ShotParams,
  Take,
  TimelineExportRequest,
  TimelineExportResponse,
  TimelineState,
  VoiceListResponse,
  VoiceProfile,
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

function makeSixVoices(): VoiceProfile[] {
  return [
    {
      voice_id: "af_heart",
      name: "Heart",
      accent: "American English",
      gender: "Female",
      style: "Warm cinematic",
      model_id: "kokoro_voice_af_heart",
      installed: true,
      engine_installed: true,
    },
    {
      voice_id: "af_bella",
      name: "Bella",
      accent: "American English",
      gender: "Female",
      style: "Expressive storytelling",
      model_id: "kokoro_voice_af_bella",
      installed: true,
      engine_installed: true,
    },
    {
      voice_id: "am_adam",
      name: "Adam",
      accent: "American English",
      gender: "Male",
      style: "Deep trailer narrator",
      model_id: "kokoro_voice_am_adam",
      installed: true,
      engine_installed: true,
    },
    {
      voice_id: "am_michael",
      name: "Michael",
      accent: "American English",
      gender: "Male",
      style: "Crisp documentary",
      model_id: "kokoro_voice_am_michael",
      installed: true,
      engine_installed: true,
    },
    {
      voice_id: "bf_emma",
      name: "Emma",
      accent: "British English",
      gender: "Female",
      style: "Classic refined",
      model_id: "kokoro_voice_bf_emma",
      installed: true,
      engine_installed: true,
    },
    {
      voice_id: "bm_george",
      name: "George",
      accent: "British English",
      gender: "Male",
      style: "Authoritative cinema narrator",
      model_id: "kokoro_voice_bm_george",
      installed: true,
      engine_installed: true,
    },
  ];
}

function makeLutPresets(): LutPresetInfo[] {
  return [
    {
      id: "none",
      name: "None (Original)",
      description: "Preserve original render color without a 3D LUT grade.",
      available: true,
    },
    {
      id: "kodak_2383",
      name: "Kodak 2383 Print",
      description: "35mm Kodak 2383 print emulation with warm highlights and rich blacks.",
      available: true,
    },
    {
      id: "teal_orange",
      name: "Teal & Orange",
      description: "Split-tone grade balancing cyan shadows against warm skin tones.",
      available: true,
    },
    {
      id: "dark_fantasy_cold",
      name: "Dark Fantasy Cold",
      description: "Cool slate midtones and deep moody shadow contrast.",
      available: true,
    },
    {
      id: "anime_vivid",
      name: "Anime Vivid",
      description: "High clarity saturation tuned for stylized 2D animation.",
      available: true,
    },
    {
      id: "cinema_noir",
      name: "Cinema Noir",
      description: "High-contrast monochrome print grade with soft highlight rolloff.",
      available: true,
    },
  ];
}

function makeAsset(overrides: Partial<Asset> = {}): Asset {
  return {
    id: "asset-c6-fin-1",
    project_id: "proj-c6-finishing",
    kind: "timeline_export",
    rel_path: "exports/rough_cut.mp4",
    sha256: "a".repeat(64),
    width: 1280,
    height: 720,
    duration_ms: 8000,
    fps: 24,
    file_size_bytes: 5_242_880,
    media_url: "/media/proj-c6-finishing/exports/rough_cut.mp4",
    created_at: "2026-06-20T12:00:00Z",
    ...overrides,
  };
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
    audio_prompt: "Distant foghorn over calm water",
    auto_extend_count: 0,
    enable_audio: true,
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
    id: "shot-fin-1",
    project_id: "proj-c6-finishing",
    title: "Shot 01 - Dockside Arrival",
    sort_order: 0,
    start_frame_asset_id: "asset-sf-1",
    hero_take_id: "take-fin-1",
    prompt: "Slow crane descent toward a rain-slicked harbor pier at twilight",
    negative_prompt: "",
    preset_id: "dolly_push_in",
    params: makeShotParams(),
    created_at: "2026-06-20T10:00:00Z",
    updated_at: "2026-06-20T10:00:00Z",
    ...overrides,
  };
}

function makeTake(overrides: Partial<Take> = {}): Take {
  return {
    id: "take-fin-1",
    shot_id: "shot-fin-1",
    project_id: "proj-c6-finishing",
    asset_id: "asset-take-fin-1",
    media_url: "/media/proj-c6-finishing/takes/take-fin-1.mp4",
    thumbnail_rel_path: "takes/take-fin-1.jpg",
    thumbnail_url: "/media/proj-c6-finishing/takes/take-fin-1.jpg",
    status: "completed",
    tier_profile: "tier_std_16g",
    engine_id: "comfyui",
    seed: 55102,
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
    peak_vram_mb: 11_200,
    render_duration_ms: 28_400,
    has_audio: true,
    audio_mean_volume_db: -18.4,
    chain_group_id: null,
    chain_index: 0,
    created_at: "2026-06-20T10:05:00Z",
    started_at: "2026-06-20T10:05:02Z",
    completed_at: "2026-06-20T10:05:30Z",
    ...overrides,
  };
}

function makePreset(overrides: Partial<CameraPreset> = {}): CameraPreset {
  return {
    schema_version: "1.0",
    id: "dolly_push_in",
    name: "Dolly Push-In",
    category: "push_pull",
    description: "Forward dolly push toward subject.",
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

function makeTimelineState(): TimelineState {
  const shot1 = makeShot({
    id: "shot-1",
    title: "Shot 01 - Harbour Fog",
    sort_order: 0,
    hero_take_id: "take-1",
    params: makeShotParams({ duration_sec: 5 }),
  });
  const take1 = makeTake({
    id: "take-1",
    shot_id: "shot-1",
    seed: 3101,
    has_audio: true,
    media_url: "/media/proj-c6-finishing/takes/take-1.mp4",
    thumbnail_url: "/media/proj-c6-finishing/takes/take-1.jpg",
    resolved_params: { duration_sec: 5, fps: 16, audio_mode: "mmaudio", has_audio: true },
  });

  const shot2 = makeShot({
    id: "shot-2",
    title: "Shot 02 - Lighthouse Cut",
    sort_order: 1,
    hero_take_id: "take-2",
    params: makeShotParams({ duration_sec: 3 }),
  });
  const take2 = makeTake({
    id: "take-2",
    shot_id: "shot-2",
    seed: 3202,
    has_audio: true,
    media_url: "/media/proj-c6-finishing/takes/take-2.mp4",
    thumbnail_url: "/media/proj-c6-finishing/takes/take-2.jpg",
    resolved_params: { duration_sec: 3, fps: 16, audio_mode: "mmaudio", has_audio: true },
  });

  return {
    project_id: "proj-c6-finishing",
    default_aspect_ratio: "16:9",
    default_fps: 24,
    shots: [
      {
        shot: shot1,
        hero_take: take1,
        completed_takes: [take1],
        start_frame_url: "/media/proj-c6-finishing/start_frames/sf-1.png",
      },
      {
        shot: shot2,
        hero_take: take2,
        completed_takes: [take2],
        start_frame_url: "/media/proj-c6-finishing/start_frames/sf-2.png",
      },
    ],
    exports: [],
    audio_assets: [],
  };
}

function makeRawExportPayload(
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    asset: makeAsset(),
    clip_count: 2,
    total_duration_ms: 8000,
    width: 1280,
    height: 720,
    fps: 24,
    has_audio: true,
    audio_crossfade_ms: 150,
    audio_mean_volume_db: -18.0,
    audible_clip_count: 2,
    av_sync_delta_ms: 6,
    loudness_normalized: true,
    download_url: "/media/proj-c6-finishing/exports/rough_cut.mp4",
    ...overrides,
  };
}

function setupCinemaFinishingTimelineMock(initialTimeline: TimelineState) {
  let timelineState: TimelineState = structuredClone(initialTimeline);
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
    const parsedBody =
      typeof init?.body === "string" && init.body.length > 0
        ? (JSON.parse(init.body) as unknown)
        : undefined;

    calls.push({ method, path: url.pathname, body: parsedBody });

    if (method === "GET" && url.pathname === "/api/v1/audio/voices") {
      const payload: VoiceListResponse = {
        voices: makeSixVoices(),
        engine_installed: true,
        default_voice_id: DEFAULT_KOKORO_VOICE_ID,
      };
      return jsonResponse(payload);
    }

    if (method === "GET" && url.pathname === "/api/v1/timeline/luts") {
      return jsonResponse({ luts: makeLutPresets() });
    }

    if (
      method === "GET" &&
      /^\/api\/v1\/projects\/[^/]+\/timeline$/.test(url.pathname)
    ) {
      return jsonResponse(timelineState);
    }

    if (
      method === "POST" &&
      /^\/api\/v1\/projects\/[^/]+\/timeline\/export$/.test(url.pathname)
    ) {
      const req = (parsedBody ?? {}) as TimelineExportRequest;
      const totalDurationMs = req.clips.reduce((acc, clip) => {
        const endMs = clip.trim_out_ms ?? 5000;
        return acc + Math.max(0, endMs - clip.trim_in_ms);
      }, 0);
      const isVertical = req.delivery_aspect === "9:16";
      const width = isVertical ? 720 : 1280;
      const height = isVertical ? 1280 : 720;
      const exportAsset = makeAsset({
        id: `export-${timelineState.exports.length + 1}`,
        rel_path: `exports/${req.title ?? "rough_cut"}.mp4`,
        width,
        height,
        duration_ms: totalDurationMs,
        fps: req.fps ?? 24,
        media_url: `/media/proj-c6-finishing/exports/${req.title ?? "rough_cut"}.mp4`,
      });
      timelineState = {
        ...timelineState,
        exports: [exportAsset, ...timelineState.exports],
      };

      const exportResponse: TimelineExportResponse = {
        asset: exportAsset,
        clip_count: req.clips.length,
        total_duration_ms: totalDurationMs,
        width,
        height,
        fps: req.fps ?? 24,
        has_audio: true,
        audio_crossfade_ms: req.audio_crossfade_ms ?? 150,
        audio_mean_volume_db: -18.0,
        audible_clip_count: req.clips.length,
        av_sync_delta_ms: 9,
        loudness_normalized: Boolean(req.normalize_loudness),
        lut_preset: req.lut_preset ?? "none",
        transition_type: req.transition_type ?? "cut",
        transition_ms: req.transition_ms ?? 400,
        has_opening_title: Boolean(req.opening_title && req.opening_title.trim().length > 0),
        has_end_credits: Boolean(req.end_credits && req.end_credits.trim().length > 0),
        delivery_aspect: req.delivery_aspect ?? "source",
        framing_mode: req.framing_mode ?? "cover",
        download_url: exportAsset.media_url,
      };
      return jsonResponse(exportResponse, 201);
    }

    return jsonResponse(
      {
        error_code: "NOT_FOUND",
        message: `Unhandled route ${method} ${url.pathname}`,
        primary_action: "Reload Studio",
      },
      404,
    );
  });

  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, calls };
}

describe("C6-M3 Cinema Finishing and Practical-RIFE v4.26 Suite", () => {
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

  describe("studioFeaturesClient cinema finishing contracts", () => {
    it("listLutPresets calls GET /api/v1/timeline/luts and decodes luts, presets, and bare array payloads with defaults", async () => {
      const expectedPresets = makeLutPresets();
      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse({ luts: expectedPresets }))
        .mockResolvedValueOnce(
          jsonResponse({
            presets: [{ id: "kodak_2383", name: "Kodak 2383 Print" }],
          }),
        )
        .mockResolvedValueOnce(
          jsonResponse([
            {
              id: "cinema_noir",
              name: "Cinema Noir",
              description: "Monochrome grade",
              available: false,
            },
          ]),
        );
      vi.stubGlobal("fetch", fetchMock);

      const fromLutsEnvelope = await listLutPresets();
      expect(fetchMock).toHaveBeenCalledTimes(1);
      const [firstUrl, firstInit] = fetchMock.mock.calls[0] ?? [];
      expect(firstUrl).toBe("/api/v1/timeline/luts");
      expect(firstInit?.method).toBe("GET");
      expect(fromLutsEnvelope).toHaveLength(6);
      expect(fromLutsEnvelope.map((item) => item.id)).toEqual([
        "none",
        "kodak_2383",
        "teal_orange",
        "dark_fantasy_cold",
        "anime_vivid",
        "cinema_noir",
      ]);
      expect(studioFeaturesClient.listLutPresets).toBe(listLutPresets);

      const fromPresetsEnvelope = await listLutPresets();
      expect(fromPresetsEnvelope).toEqual([
        {
          id: "kodak_2383",
          name: "Kodak 2383 Print",
          description: "",
          available: true,
        },
      ]);

      const fromBareArray = await listLutPresets();
      expect(fromBareArray).toEqual([
        {
          id: "cinema_noir",
          name: "Cinema Noir",
          description: "Monochrome grade",
          available: false,
        },
      ]);
    });

    it("listLutPresets rejects invalid LUT preset IDs with a 502 INVALID_RESPONSE RigSlateApiError", async () => {
      const fetchMock = vi.fn<typeof fetch>(async () =>
        jsonResponse({
          luts: [
            {
              id: "unregistered_lut",
              name: "Unknown Grade",
              description: "Invalid enum id",
              available: true,
            },
          ],
        }),
      );
      vi.stubGlobal("fetch", fetchMock);

      const caught = await listLutPresets().catch((err: unknown) => err);
      expect(caught).toBeInstanceOf(RigSlateApiError);
      expect(caught).toMatchObject({
        name: "RigSlateApiError",
        status: 502,
        errorCode: "INVALID_RESPONSE",
      });
    });

    it("exportTimelineReel sends finishing fields and decodeTimelineExportResponse decodes all finishing metadata", async () => {
      const rawResponse = makeRawExportPayload({
        width: 720,
        height: 1280,
        lut_preset: "kodak_2383",
        transition_type: "dissolve",
        transition_ms: 600,
        has_opening_title: true,
        has_end_credits: true,
        delivery_aspect: "9:16",
        framing_mode: "contain",
      });
      const fetchMock = vi.fn<typeof fetch>(async () => jsonResponse(rawResponse, 201));
      vi.stubGlobal("fetch", fetchMock);

      const requestPayload: TimelineExportRequest = {
        clips: [
          { shot_id: "shot-1", take_id: "take-1", trim_in_ms: 0, trim_out_ms: 5000 },
          { shot_id: "shot-2", take_id: "take-2", trim_in_ms: 0, trim_out_ms: 3000 },
        ],
        title: "harbour_master",
        fps: 24,
        lut_preset: "kodak_2383",
        transition_type: "dissolve",
        transition_ms: 600,
        delivery_aspect: "9:16",
        framing_mode: "contain",
        opening_title: "HARBOUR NOCTURNE",
        opening_subtitle: "Directed by Elena Vance",
        opening_title_sec: 3,
        end_credits: "Written and Directed by Elena Vance",
        end_credits_sec: 4,
      };

      const decoded = await exportTimelineReel("proj/cinema", requestPayload);

      expect(fetchMock).toHaveBeenCalledTimes(1);
      const [calledUrl, calledInit] = fetchMock.mock.calls[0] ?? [];
      expect(calledUrl).toBe("/api/v1/projects/proj%2Fcinema/timeline/export");
      expect(calledInit?.method).toBe("POST");
      expect(JSON.parse(String(calledInit?.body))).toEqual(requestPayload);
      expect(studioFeaturesClient.exportTimelineReel).toBe(exportTimelineReel);

      expect(decoded.lut_preset).toBe("kodak_2383");
      expect(decoded.transition_type).toBe("dissolve");
      expect(decoded.transition_ms).toBe(600);
      expect(decoded.has_opening_title).toBe(true);
      expect(decoded.has_end_credits).toBe(true);
      expect(decoded.delivery_aspect).toBe("9:16");
      expect(decoded.framing_mode).toBe("contain");
      expect(decoded.width).toBe(720);
      expect(decoded.height).toBe(1280);
    });

    it("decodeTimelineExportResponse preserves omitted fields, applies null defaults, and rejects invalid finishing enums", async () => {
      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse(makeRawExportPayload(), 201))
        .mockResolvedValueOnce(
          jsonResponse(
            makeRawExportPayload({
              lut_preset: null,
              transition_type: null,
              transition_ms: null,
              has_opening_title: null,
              has_end_credits: null,
              delivery_aspect: null,
              framing_mode: null,
            }),
            201,
          ),
        )
        .mockResolvedValueOnce(
          jsonResponse(makeRawExportPayload({ lut_preset: "bad_lut" }), 201),
        )
        .mockResolvedValueOnce(
          jsonResponse(makeRawExportPayload({ transition_type: "star_wipe" }), 201),
        )
        .mockResolvedValueOnce(
          jsonResponse(makeRawExportPayload({ delivery_aspect: "4:3" }), 201),
        )
        .mockResolvedValueOnce(
          jsonResponse(makeRawExportPayload({ framing_mode: "stretch" }), 201),
        );
      vi.stubGlobal("fetch", fetchMock);

      const minimalPayload: TimelineExportRequest = {
        clips: [{ shot_id: "shot-1", take_id: "take-1", trim_in_ms: 0, trim_out_ms: 5000 }],
      };

      const omittedResult = await exportTimelineReel("proj-c6-finishing", minimalPayload);
      expect(omittedResult.lut_preset).toBeUndefined();
      expect(omittedResult.transition_type).toBeUndefined();
      expect(omittedResult.transition_ms).toBeUndefined();
      expect(omittedResult.has_opening_title).toBeUndefined();
      expect(omittedResult.has_end_credits).toBeUndefined();
      expect(omittedResult.delivery_aspect).toBeUndefined();
      expect(omittedResult.framing_mode).toBeUndefined();

      const nullDefaultsResult = await exportTimelineReel(
        "proj-c6-finishing",
        minimalPayload,
      );
      expect(nullDefaultsResult.lut_preset).toBe("none");
      expect(nullDefaultsResult.transition_type).toBe("cut");
      expect(nullDefaultsResult.transition_ms).toBe(400);
      expect(nullDefaultsResult.has_opening_title).toBe(false);
      expect(nullDefaultsResult.has_end_credits).toBe(false);
      expect(nullDefaultsResult.delivery_aspect).toBe("source");
      expect(nullDefaultsResult.framing_mode).toBe("cover");

      for (let i = 0; i < 4; i += 1) {
        const err = await exportTimelineReel(
          "proj-c6-finishing",
          minimalPayload,
        ).catch((caught: unknown) => caught);
        expect(err).toBeInstanceOf(RigSlateApiError);
        expect(err).toMatchObject({
          status: 502,
          errorCode: "INVALID_RESPONSE",
        });
      }
    });
  });

  describe("RoughCutTimeline Cinema Finishing panel and export workflow", () => {
    it("renders Film Look (3D LUT), Cut Transition, Delivery Framing, and Titles & End Credits controls with accessible labels and collapsible toggle", async () => {
      const user = userEvent.setup();
      const { calls } = setupCinemaFinishingTimelineMock(makeTimelineState());
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-c6-finishing"
          projectName="Harbour Nocturne"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      const panel = await screen.findByTestId("timeline-cinema-finishing-panel");
      expect(within(panel).getByText("Cinema Finishing")).toBeInTheDocument();

      await waitFor(() => {
        expect(
          calls.some(
            (call) =>
              call.method === "GET" && call.path === "/api/v1/timeline/luts",
          ),
        ).toBe(true);
      });

      const lutSelect = within(panel).getByLabelText(
        "Film Look 3D LUT",
      ) as HTMLSelectElement;
      expect(lutSelect).toBe(within(panel).getByTestId("timeline-lut-select"));
      expect(lutSelect.value).toBe("none");
      expect(Array.from(lutSelect.options).map((o) => o.value)).toEqual([
        "none",
        "kodak_2383",
        "teal_orange",
        "dark_fantasy_cold",
        "anime_vivid",
        "cinema_noir",
      ]);

      const transitionSelect = within(panel).getByLabelText(
        "Cut Transition",
      ) as HTMLSelectElement;
      expect(transitionSelect).toBe(
        within(panel).getByTestId("timeline-transition-select"),
      );
      expect(transitionSelect.value).toBe("cut");
      expect(Array.from(transitionSelect.options).map((o) => o.textContent)).toEqual([
        "Hard Cut",
        "Cross Dissolve",
        "Dip to Black",
        "Whip Pan",
      ]);
      expect(
        within(panel).queryByTestId("timeline-transition-ms-select"),
      ).not.toBeInTheDocument();

      const aspectGroup = within(panel).getByRole("group", {
        name: "Delivery Framing Aspect",
      });
      expect(aspectGroup).toBe(
        within(panel).getByTestId("timeline-delivery-aspect-group"),
      );
      expect(
        within(aspectGroup).getByRole("button", { name: "Source" }),
      ).toHaveAttribute("aria-pressed", "true");
      expect(
        within(aspectGroup).getByRole("button", { name: "16:9" }),
      ).toHaveAttribute("aria-pressed", "false");
      expect(
        within(aspectGroup).getByRole("button", { name: "2.39:1 Scope" }),
      ).toHaveAttribute("aria-pressed", "false");
      expect(
        within(aspectGroup).getByRole("button", { name: "9:16 Reels" }),
      ).toHaveAttribute("aria-pressed", "false");
      expect(
        within(panel).queryByTestId("timeline-framing-mode-group"),
      ).not.toBeInTheDocument();

      const openingTitleInput = within(panel).getByLabelText(
        "Opening Title",
      ) as HTMLInputElement;
      const openingSubtitleInput = within(panel).getByLabelText(
        "Opening Subtitle",
      ) as HTMLInputElement;
      const endCreditsInput = within(panel).getByLabelText(
        "End Credits",
      ) as HTMLTextAreaElement;
      expect(openingTitleInput.value).toBe("");
      expect(openingSubtitleInput.value).toBe("");
      expect(endCreditsInput.value).toBe("");

      // Selecting kodak_2383 surfaces the description returned by GET /api/v1/timeline/luts
      await user.selectOptions(lutSelect, "kodak_2383");
      expect(
        within(panel).getByText(
          "35mm Kodak 2383 print emulation with warm highlights and rich blacks.",
        ),
      ).toBeInTheDocument();

      // Panel toggle collapses and re-expands cleanly
      const toggleBtn = within(panel).getByTestId(
        "timeline-cinema-finishing-toggle",
      );
      expect(toggleBtn).toHaveAttribute("aria-expanded", "true");
      await user.click(toggleBtn);
      expect(toggleBtn).toHaveAttribute("aria-expanded", "false");
      expect(
        within(panel).queryByTestId("timeline-lut-select"),
      ).not.toBeInTheDocument();
      await user.click(toggleBtn);
      expect(toggleBtn).toHaveAttribute("aria-expanded", "true");
      expect(within(panel).getByTestId("timeline-lut-select")).toBeInTheDocument();
    });

    it("submits selected 3D LUT, dissolve 600ms transition, 9:16 letterbox framing, and titles & credits on export and renders all five finishing badges", async () => {
      const user = userEvent.setup();
      const { calls } = setupCinemaFinishingTimelineMock(makeTimelineState());
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-c6-finishing"
          projectName="Harbour Nocturne"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      const panel = await screen.findByTestId("timeline-cinema-finishing-panel");

      // Select Kodak 2383 LUT
      const lutSelect = within(panel).getByTestId(
        "timeline-lut-select",
      ) as HTMLSelectElement;
      await user.selectOptions(lutSelect, "kodak_2383");
      expect(lutSelect.value).toBe("kodak_2383");

      // Select Cross Dissolve -> reveals Transition Duration -> select 600 ms
      const transitionSelect = within(panel).getByTestId(
        "timeline-transition-select",
      ) as HTMLSelectElement;
      await user.selectOptions(transitionSelect, "dissolve");
      expect(transitionSelect.value).toBe("dissolve");

      const transitionMsSelect = within(panel).getByLabelText(
        "Transition Duration",
      ) as HTMLSelectElement;
      expect(transitionMsSelect).toBe(
        within(panel).getByTestId("timeline-transition-ms-select"),
      );
      expect(transitionMsSelect.value).toBe("400");
      await user.selectOptions(transitionMsSelect, "600");
      expect(transitionMsSelect.value).toBe("600");

      // Select 9:16 delivery framing -> reveals Framing Fit -> choose contain (Letterbox)
      const reelsAspectBtn = within(panel).getByTestId(
        "timeline-delivery-aspect-9_16",
      );
      await user.click(reelsAspectBtn);
      expect(reelsAspectBtn).toHaveAttribute("aria-pressed", "true");

      const framingGroup = within(panel).getByRole("group", {
        name: "Framing Fit",
      });
      const fillBtn = within(framingGroup).getByTestId(
        "timeline-framing-mode-cover",
      );
      const letterboxBtn = within(framingGroup).getByTestId(
        "timeline-framing-mode-contain",
      );
      expect(fillBtn).toHaveAttribute("aria-pressed", "true");
      expect(letterboxBtn).toHaveAttribute("aria-pressed", "false");

      await user.click(letterboxBtn);
      expect(letterboxBtn).toHaveAttribute("aria-pressed", "true");
      expect(fillBtn).toHaveAttribute("aria-pressed", "false");
      expect(
        within(panel).getByText(
          "Preserves the full source image with matte bars as needed.",
        ),
      ).toBeInTheDocument();

      // Enter Opening Title, Opening Subtitle, and End Credits
      fireEvent.change(
        within(panel).getByTestId("timeline-opening-title-input"),
        { target: { value: "  HARBOUR NOCTURNE  " } },
      );
      fireEvent.change(
        within(panel).getByTestId("timeline-opening-subtitle-input"),
        { target: { value: "  A Short Film by Studio RigSlate  " } },
      );
      fireEvent.change(
        within(panel).getByTestId("timeline-end-credits-input"),
        { target: { value: "  Directed by Elena Vance\nScore by Studio Ensemble  " } },
      );

      // Verify summary pills in Cinema Finishing header reflect active selections
      expect(within(panel).getByText("Cross Dissolve 600ms")).toBeInTheDocument();
      expect(within(panel).getByText("9:16 Letterbox")).toBeInTheDocument();
      expect(within(panel).getByText("Titles")).toBeInTheDocument();

      // Click Export Rough-Cut Reel
      await user.click(
        screen.getByRole("button", { name: "Export Rough-Cut Reel" }),
      );

      await waitFor(() => {
        const exportCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === "/api/v1/projects/proj-c6-finishing/timeline/export",
        );
        expect(exportCall).toBeDefined();
        expect(exportCall?.body).toMatchObject({
          lut_preset: "kodak_2383",
          transition_type: "dissolve",
          transition_ms: 600,
          delivery_aspect: "9:16",
          framing_mode: "contain",
          opening_title: "HARBOUR NOCTURNE",
          opening_subtitle: "A Short Film by Studio RigSlate",
          end_credits: "Directed by Elena Vance\nScore by Studio Ensemble",
        });
      });

      // Verify all five completed export banner finishing badges
      const lutBadge = await screen.findByTestId("timeline-export-lut-badge");
      expect(lutBadge).toHaveTextContent("LUT: Kodak 2383 Print");

      const transitionBadge = screen.getByTestId(
        "timeline-export-transition-badge",
      );
      expect(transitionBadge).toHaveTextContent("Cross Dissolve 600ms");

      const aspectBadge = screen.getByTestId("timeline-export-aspect-badge");
      expect(aspectBadge).toHaveTextContent("9:16 Letterbox");

      const titleBadge = screen.getByTestId("timeline-export-title-badge");
      expect(titleBadge).toHaveTextContent("Opening Title");

      const creditsBadge = screen.getByTestId("timeline-export-credits-badge");
      expect(creditsBadge).toHaveTextContent("End Credits");
    });

    it("submits cover framing mode for 9:16 delivery and renders Fill aspect badge without title badges when titles are blank", async () => {
      const user = userEvent.setup();
      const { calls } = setupCinemaFinishingTimelineMock(makeTimelineState());
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-c6-finishing"
          projectName="Harbour Nocturne"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      const panel = await screen.findByTestId("timeline-cinema-finishing-panel");

      await user.selectOptions(
        within(panel).getByTestId("timeline-lut-select"),
        "teal_orange",
      );
      await user.selectOptions(
        within(panel).getByTestId("timeline-transition-select"),
        "whip",
      );
      await user.selectOptions(
        within(panel).getByTestId("timeline-transition-ms-select"),
        "250",
      );
      await user.click(within(panel).getByTestId("timeline-delivery-aspect-9_16"));
      await user.click(within(panel).getByTestId("timeline-framing-mode-cover"));

      await user.click(
        screen.getByRole("button", { name: "Export Rough-Cut Reel" }),
      );

      await waitFor(() => {
        const exportCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === "/api/v1/projects/proj-c6-finishing/timeline/export",
        );
        expect(exportCall).toBeDefined();
        const body = exportCall?.body as Record<string, unknown>;
        expect(body).toMatchObject({
          lut_preset: "teal_orange",
          transition_type: "whip",
          transition_ms: 250,
          delivery_aspect: "9:16",
          framing_mode: "cover",
        });
        expect(body).not.toHaveProperty("opening_title");
        expect(body).not.toHaveProperty("opening_subtitle");
        expect(body).not.toHaveProperty("end_credits");
      });

      expect(await screen.findByTestId("timeline-export-lut-badge")).toHaveTextContent(
        "LUT: Teal & Orange",
      );
      expect(
        screen.getByTestId("timeline-export-transition-badge"),
      ).toHaveTextContent("Whip Pan 250ms");
      expect(
        screen.getByTestId("timeline-export-aspect-badge"),
      ).toHaveTextContent("9:16 Fill");
      expect(
        screen.queryByTestId("timeline-export-title-badge"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("timeline-export-credits-badge"),
      ).not.toBeInTheDocument();
    });

    it("omits optional finishing keys and hides finishing badges when Cinema Finishing remains at default settings", async () => {
      const user = userEvent.setup();
      const { calls } = setupCinemaFinishingTimelineMock(makeTimelineState());
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-c6-finishing"
          projectName="Harbour Nocturne"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      await screen.findByTestId("timeline-cinema-finishing-panel");

      await user.click(
        screen.getByRole("button", { name: "Export Rough-Cut Reel" }),
      );

      await waitFor(() => {
        const exportCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === "/api/v1/projects/proj-c6-finishing/timeline/export",
        );
        expect(exportCall).toBeDefined();
        const body = exportCall?.body as Record<string, unknown>;
        expect(body).not.toHaveProperty("lut_preset");
        expect(body).not.toHaveProperty("transition_type");
        expect(body).not.toHaveProperty("transition_ms");
        expect(body).not.toHaveProperty("delivery_aspect");
        expect(body).not.toHaveProperty("framing_mode");
        expect(body).not.toHaveProperty("opening_title");
        expect(body).not.toHaveProperty("opening_subtitle");
        expect(body).not.toHaveProperty("end_credits");
      });

      expect(
        await screen.findByText(
          "Rough-cut reel exported and loaded into preview",
        ),
      ).toBeInTheDocument();
      expect(
        screen.queryByTestId("timeline-export-lut-badge"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("timeline-export-transition-badge"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("timeline-export-aspect-badge"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("timeline-export-title-badge"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("timeline-export-credits-badge"),
      ).not.toBeInTheDocument();
    });
  });

  describe("ShotInspector Practical-RIFE v4.26 frame interpolation controls", () => {
    it("displays RIFE v4.26 fps options and helper caption and invokes onParamsChange for 24, 48, 60, and 0 fps", async () => {
      const user = userEvent.setup();
      const onParamsChange = vi.fn();
      const shot = makeShot({
        params: makeShotParams({ interpolate_fps: 0 }),
      });

      const { rerender } = render(
        <ShotInspector
          shot={shot}
          preset={makePreset()}
          hasStartFrame={true}
          isRendering={false}
          isSaving={false}
          prompt={shot.prompt}
          negativePrompt=""
          params={shot.params}
          seedLocked={false}
          onPromptChange={vi.fn()}
          onNegativePromptChange={vi.fn()}
          onParamsChange={onParamsChange}
          onToggleSeedLock={vi.fn()}
          onRandomizeSeed={vi.fn()}
          onOpenPresets={vi.fn()}
          onRender={vi.fn()}
          onRerollAndRender={vi.fn()}
          onDuplicateShot={vi.fn()}
          onDownloadLoraAndRender={vi.fn()}
          activeTierId="tier_std_16g"
          projectId="proj-c6-finishing"
        />,
      );

      const postRenderSection = screen.getByRole("region", {
        name: "Post-Render Enhancement",
      });
      expect(
        within(postRenderSection).getByText("Practical-RIFE v4.26"),
      ).toBeInTheDocument();
      expect(
        within(postRenderSection).queryByText("Active"),
      ).not.toBeInTheDocument();

      const rifeSelect = within(postRenderSection).getByLabelText(
        "Frame Interpolation",
      ) as HTMLSelectElement;
      expect(rifeSelect).toBeEnabled();
      expect(rifeSelect.value).toBe("0");

      const optionSpecs = Array.from(rifeSelect.options).map((option) => ({
        value: option.value,
        label: option.textContent,
      }));
      expect(optionSpecs).toEqual([
        { value: "0", label: "Off (Native FPS)" },
        { value: "24", label: "24 fps Cinema (RIFE v4.26)" },
        { value: "48", label: "48 fps HFR (RIFE v4.26)" },
        { value: "60", label: "60 fps Smooth (RIFE v4.26)" },
      ]);

      const rifeHelper = within(postRenderSection).getByTestId(
        "inspector-rife-helper",
      );
      expect(rifeHelper).toHaveTextContent(
        "Practical-RIFE v4.26 runs as a VRAM-flushed post-pass while preserving synchronized audio.",
      );
      expect(rifeSelect).toHaveAttribute("aria-describedby", rifeHelper.id);

      await user.selectOptions(rifeSelect, "24");
      expect(onParamsChange).toHaveBeenCalledWith({ interpolate_fps: 24 });

      await user.selectOptions(rifeSelect, "48");
      expect(onParamsChange).toHaveBeenCalledWith({ interpolate_fps: 48 });

      await user.selectOptions(rifeSelect, "60");
      expect(onParamsChange).toHaveBeenCalledWith({ interpolate_fps: 60 });

      const updatedParams = makeShotParams({ interpolate_fps: 60 });
      rerender(
        <ShotInspector
          shot={{ ...shot, params: updatedParams }}
          preset={makePreset()}
          hasStartFrame={true}
          isRendering={false}
          isSaving={false}
          prompt={shot.prompt}
          negativePrompt=""
          params={updatedParams}
          seedLocked={false}
          onPromptChange={vi.fn()}
          onNegativePromptChange={vi.fn()}
          onParamsChange={onParamsChange}
          onToggleSeedLock={vi.fn()}
          onRandomizeSeed={vi.fn()}
          onOpenPresets={vi.fn()}
          onRender={vi.fn()}
          onRerollAndRender={vi.fn()}
          onDuplicateShot={vi.fn()}
          onDownloadLoraAndRender={vi.fn()}
          activeTierId="tier_std_16g"
          projectId="proj-c6-finishing"
        />,
      );

      expect(rifeSelect.value).toBe("60");
      expect(within(postRenderSection).getByText("Active")).toBeInTheDocument();

      await user.selectOptions(rifeSelect, "0");
      expect(onParamsChange).toHaveBeenCalledWith({ interpolate_fps: 0 });
    });

    it("disables the Practical-RIFE v4.26 selector when no shot is selected", () => {
      render(
        <ShotInspector
          shot={null}
          preset={null}
          hasStartFrame={false}
          isRendering={false}
          isSaving={false}
          prompt=""
          negativePrompt=""
          params={makeShotParams({ interpolate_fps: 0 })}
          seedLocked={false}
          onPromptChange={vi.fn()}
          onNegativePromptChange={vi.fn()}
          onParamsChange={vi.fn()}
          onToggleSeedLock={vi.fn()}
          onRandomizeSeed={vi.fn()}
          onOpenPresets={vi.fn()}
          onRender={vi.fn()}
          onRerollAndRender={vi.fn()}
          onDuplicateShot={vi.fn()}
          onDownloadLoraAndRender={vi.fn()}
          activeTierId="tier_std_16g"
          projectId={null}
        />,
      );

      const rifeSelect = screen.getByLabelText(
        "Frame Interpolation",
      ) as HTMLSelectElement;
      expect(rifeSelect).toBeDisabled();
      expect(screen.getByTestId("inspector-rife-helper")).toBeInTheDocument();
    });
  });
});
