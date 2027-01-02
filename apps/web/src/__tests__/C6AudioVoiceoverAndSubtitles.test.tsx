import { QueryClient, QueryClientProvider, notifyManager } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  DEFAULT_KOKORO_VOICE_ID,
  audioClient,
  generateMusicScore,
  listVoices,
  synthesizeVoiceover,
  uploadProjectAudio,
} from "../api/audioClient";
import { RigSlateApiError } from "../api/client";
import { ShotInspector } from "../components/inspector/ShotInspector";
import { RoughCutTimeline } from "../components/timeline/RoughCutTimeline";
import type {
  Asset,
  CameraPreset,
  MusicGenerateRequest,
  MusicGenerateResponse,
  Shot,
  ShotParams,
  Take,
  TimelineExportRequest,
  TimelineExportResponse,
  TimelineState,
  VoiceListResponse,
  VoiceProfile,
  VoiceoverSynthesizeRequest,
  VoiceoverSynthesizeResponse,
} from "../types/api";

interface RecordedHttpCall {
  method: string;
  path: string;
  body: unknown;
  formData?: FormData;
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

function makeSixVoices(engineInstalled = true): VoiceProfile[] {
  return [
    {
      voice_id: "af_heart",
      name: "Heart",
      accent: "American English",
      gender: "Female",
      style: "Warm cinematic",
      model_id: "kokoro_voice_af_heart",
      installed: engineInstalled,
      engine_installed: engineInstalled,
    },
    {
      voice_id: "af_bella",
      name: "Bella",
      accent: "American English",
      gender: "Female",
      style: "Expressive storytelling",
      model_id: "kokoro_voice_af_bella",
      installed: engineInstalled,
      engine_installed: engineInstalled,
    },
    {
      voice_id: "am_adam",
      name: "Adam",
      accent: "American English",
      gender: "Male",
      style: "Deep trailer narrator",
      model_id: "kokoro_voice_am_adam",
      installed: engineInstalled,
      engine_installed: engineInstalled,
    },
    {
      voice_id: "am_michael",
      name: "Michael",
      accent: "American English",
      gender: "Male",
      style: "Crisp documentary",
      model_id: "kokoro_voice_am_michael",
      installed: engineInstalled,
      engine_installed: engineInstalled,
    },
    {
      voice_id: "bf_emma",
      name: "Emma",
      accent: "British English",
      gender: "Female",
      style: "Classic refined",
      model_id: "kokoro_voice_bf_emma",
      installed: engineInstalled,
      engine_installed: engineInstalled,
    },
    {
      voice_id: "bm_george",
      name: "George",
      accent: "British English",
      gender: "Male",
      style: "Authoritative cinema narrator",
      model_id: "kokoro_voice_bm_george",
      installed: engineInstalled,
      engine_installed: engineInstalled,
    },
  ];
}

function makeAsset(overrides: Partial<Asset> = {}): Asset {
  return {
    id: "asset-c6-1",
    project_id: "proj-c6-audio",
    kind: "voiceover",
    rel_path: "audio/voiceover/narration_01.wav",
    sha256: "a".repeat(64),
    width: null,
    height: null,
    duration_ms: 4200,
    fps: null,
    file_size_bytes: 201_600,
    media_url: "/media/proj-c6-audio/audio/voiceover/narration_01.wav",
    created_at: "2026-06-15T12:00:00Z",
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
    audio_prompt: "Rain on wet cobblestones",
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
    id: "shot-c6-1",
    project_id: "proj-c6-audio",
    title: "Shot 01 - Harbour Fog Opening",
    sort_order: 0,
    start_frame_asset_id: "asset-sf-1",
    hero_take_id: "take-c6-1",
    prompt: "Slow dolly push through lantern-lit harbor fog at dawn",
    negative_prompt: "",
    preset_id: "dolly_push_in",
    params: makeShotParams(),
    created_at: "2026-06-15T10:00:00Z",
    updated_at: "2026-06-15T10:00:00Z",
    ...overrides,
  };
}

function makeTake(overrides: Partial<Take> = {}): Take {
  return {
    id: "take-c6-1",
    shot_id: "shot-c6-1",
    project_id: "proj-c6-audio",
    asset_id: "asset-take-1",
    media_url: "/media/proj-c6-audio/takes/take-c6-1.mp4",
    thumbnail_rel_path: "takes/take-c6-1.jpg",
    thumbnail_url: "/media/proj-c6-audio/takes/take-c6-1.jpg",
    status: "completed",
    tier_profile: "tier_std_16g",
    engine_id: "comfyui",
    seed: 77401,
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
    peak_vram_mb: 10_800,
    render_duration_ms: 31_500,
    has_audio: true,
    audio_mean_volume_db: -19.2,
    chain_group_id: null,
    chain_index: 0,
    created_at: "2026-06-15T10:05:00Z",
    started_at: "2026-06-15T10:05:02Z",
    completed_at: "2026-06-15T10:05:34Z",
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

function makeSampleSrtText(): string {
  return [
    "1",
    "00:00:00,000 --> 00:00:02,100",
    "Fog drifts across the harbor pier.",
    "",
    "2",
    "00:00:02,100 --> 00:00:04,200",
    "Every lantern marks the final ferry.",
  ].join("\n");
}

function makeVoiceoverResponse(
  overrides: Partial<VoiceoverSynthesizeResponse> = {},
): VoiceoverSynthesizeResponse {
  const voiceAsset = makeAsset({
    id: "asset-vo-1",
    kind: "voiceover",
    rel_path: "audio/voiceover/harbour_narration.wav",
    duration_ms: 4200,
    media_url: "/media/proj-c6-audio/audio/voiceover/harbour_narration.wav",
  });
  const srtAsset = makeAsset({
    id: "asset-srt-1",
    kind: "subtitle",
    rel_path: "audio/subtitles/harbour_narration.srt",
    duration_ms: null,
    file_size_bytes: 256,
    media_url: "/media/proj-c6-audio/audio/subtitles/harbour_narration.srt",
  });
  return {
    asset: voiceAsset,
    srt_asset: srtAsset,
    srt_url: srtAsset.media_url,
    srt_text: makeSampleSrtText(),
    segments: [
      {
        index: 1,
        start_sec: 0,
        end_sec: 2.1,
        text: "Fog drifts across the harbor pier.",
      },
      {
        index: 2,
        start_sec: 2.1,
        end_sec: 4.2,
        text: "Every lantern marks the final ferry.",
      },
    ],
    duration_sec: 4.2,
    voice_id: "af_bella",
    model_used: "kokoro_82m_v1",
    oov_words: [],
    ...overrides,
  };
}

function makeMusicResponse(
  overrides: Partial<MusicGenerateResponse> = {},
): MusicGenerateResponse {
  return {
    asset: makeAsset({
      id: "asset-music-gen-1",
      kind: "music",
      rel_path: "audio/music/acestep_noir_pulse.wav",
      duration_ms: 8000,
      file_size_bytes: 1_411_200,
      media_url: "/media/proj-c6-audio/audio/music/acestep_noir_pulse.wav",
    }),
    duration_sec: 8.0,
    prompt: "Brooding cello pulse with distant rain pads",
    bpm: 86,
    keyscale: "D minor",
    seed: 90210,
    model_used: "acestep_15_turbo_aio",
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
    seed: 1001,
    has_audio: true,
    media_url: "/media/proj-c6-audio/takes/take-1.mp4",
    thumbnail_url: "/media/proj-c6-audio/takes/take-1.jpg",
    resolved_params: { duration_sec: 5, fps: 16, audio_mode: "mmaudio", has_audio: true },
  });

  const shot2 = makeShot({
    id: "shot-2",
    title: "Shot 02 - Lighthouse Cut",
    sort_order: 1,
    hero_take_id: "take-2",
    params: makeShotParams({ duration_sec: 3, audio_mode: "off", enable_audio: false }),
  });
  const take2 = makeTake({
    id: "take-2",
    shot_id: "shot-2",
    seed: 2002,
    has_audio: false,
    media_url: "/media/proj-c6-audio/takes/take-2.mp4",
    thumbnail_url: "/media/proj-c6-audio/takes/take-2.jpg",
    resolved_params: { duration_sec: 3, fps: 16, audio_mode: "off", has_audio: false },
  });

  return {
    project_id: "proj-c6-audio",
    default_aspect_ratio: "16:9",
    default_fps: 24,
    shots: [
      {
        shot: shot1,
        hero_take: take1,
        completed_takes: [take1],
        start_frame_url: "/media/proj-c6-audio/start_frames/sf-1.png",
      },
      {
        shot: shot2,
        hero_take: take2,
        completed_takes: [take2],
        start_frame_url: "/media/proj-c6-audio/start_frames/sf-2.png",
      },
    ],
    exports: [],
    audio_assets: [],
  };
}

function setupThreeStemTimelineMock(initialTimeline: TimelineState) {
  let timelineState: TimelineState = structuredClone(initialTimeline);
  const calls: RecordedHttpCall[] = [];
  let uploadCounter = 0;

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
    let formData: FormData | undefined = undefined;
    if (init?.body instanceof FormData) {
      formData = init.body;
    } else if (typeof init?.body === "string" && init.body.length > 0) {
      parsedBody = JSON.parse(init.body) as unknown;
    }

    calls.push({ method, path: url.pathname, body: parsedBody, formData });

    if (method === "GET" && url.pathname === "/api/v1/audio/voices") {
      const payload: VoiceListResponse = {
        voices: makeSixVoices(true),
        engine_installed: true,
        default_voice_id: DEFAULT_KOKORO_VOICE_ID,
      };
      return jsonResponse(payload);
    }

    if (
      method === "GET" &&
      /^\/api\/v1\/projects\/[^/]+\/timeline$/.test(url.pathname)
    ) {
      return jsonResponse(timelineState);
    }

    if (
      method === "POST" &&
      /^\/api\/v1\/projects\/[^/]+\/voiceover\/synthesize$/.test(url.pathname)
    ) {
      const req = (parsedBody ?? {}) as VoiceoverSynthesizeRequest;
      const response = makeVoiceoverResponse({
        voice_id: req.voice_id ?? DEFAULT_KOKORO_VOICE_ID,
      });
      timelineState = {
        ...timelineState,
        audio_assets: [
          response.asset,
          ...(timelineState.audio_assets ?? []).filter(
            (item) => item.id !== response.asset.id,
          ),
        ],
      };
      return jsonResponse(response, 201);
    }

    if (
      method === "POST" &&
      /^\/api\/v1\/projects\/[^/]+\/music\/generate$/.test(url.pathname)
    ) {
      const req = (parsedBody ?? {}) as MusicGenerateRequest;
      const response = makeMusicResponse({
        prompt: req.prompt,
        duration_sec: req.duration_sec ?? 8.0,
      });
      timelineState = {
        ...timelineState,
        audio_assets: [
          response.asset,
          ...(timelineState.audio_assets ?? []).filter(
            (item) => item.id !== response.asset.id,
          ),
        ],
      };
      return jsonResponse(response, 201);
    }

    if (
      method === "POST" &&
      /^\/api\/v1\/projects\/[^/]+\/assets$/.test(url.pathname)
    ) {
      uploadCounter += 1;
      const kind = String(formData?.get("kind") ?? "music") as Asset["kind"];
      const uploadedEntry = formData?.get("file");
      const filename =
        uploadedEntry instanceof File ? uploadedEntry.name : `track_${uploadCounter}.mp3`;
      const uploadedAsset = makeAsset({
        id: `asset-music-upload-${uploadCounter}`,
        kind,
        rel_path: `audio/music/${filename}`,
        duration_ms: 14_500,
        file_size_bytes: 512_000,
        media_url: `/media/proj-c6-audio/audio/music/${filename}`,
      });
      timelineState = {
        ...timelineState,
        audio_assets: [
          uploadedAsset,
          ...(timelineState.audio_assets ?? []).filter(
            (item) => item.id !== uploadedAsset.id,
          ),
        ],
      };
      return jsonResponse(uploadedAsset, 201);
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
      const exportAsset = makeAsset({
        id: `export-${timelineState.exports.length + 1}`,
        kind: "timeline_export",
        rel_path: `exports/${req.title ?? "rough_cut"}.mp4`,
        width: 1280,
        height: 720,
        duration_ms: totalDurationMs,
        fps: req.fps ?? 24,
        file_size_bytes: 4_194_304,
        media_url: `/media/proj-c6-audio/exports/${req.title ?? "rough_cut"}.mp4`,
      });
      timelineState = {
        ...timelineState,
        exports: [exportAsset, ...timelineState.exports],
      };

      const hasVoiceover = Boolean(req.voiceover_asset_id);
      const hasMusic = Boolean(req.music_asset_id);
      const hasSubtitles = Boolean(req.subtitle_srt && req.subtitle_srt.trim().length > 0);
      const duckingApplied =
        hasVoiceover && hasMusic && typeof req.ducking_db === "number" && req.ducking_db < 0;

      const exportResponse: TimelineExportResponse = {
        asset: exportAsset,
        clip_count: req.clips.length,
        total_duration_ms: totalDurationMs,
        width: 1280,
        height: 720,
        fps: req.fps ?? 24,
        has_audio: true,
        audio_crossfade_ms: req.audio_crossfade_ms ?? 150,
        audio_mean_volume_db: -16.1,
        audible_clip_count: 1,
        av_sync_delta_ms: 8,
        loudness_normalized: Boolean(req.normalize_loudness),
        srt_url: hasSubtitles
          ? `/media/proj-c6-audio/exports/${req.title ?? "rough_cut"}.srt`
          : null,
        has_voiceover: hasVoiceover,
        has_music: hasMusic,
        ducking_applied: duckingApplied,
        subtitles_burned: Boolean(req.burn_subtitles && hasSubtitles),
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

describe("C6-M2 Audio Voiceover, Background Music, and Subtitles Suite", () => {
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

  describe("audioClient", () => {
    it("listVoices calls GET /api/v1/audio/voices and decodes 6 voices, engine_installed, and default_voice_id", async () => {
      const expectedVoices = makeSixVoices(true);
      const fetchMock = vi.fn<typeof fetch>(async () =>
        jsonResponse({
          voices: expectedVoices,
          engine_installed: true,
          default_voice_id: "bm_george",
        }),
      );
      vi.stubGlobal("fetch", fetchMock);

      const result = await listVoices();

      expect(fetchMock).toHaveBeenCalledTimes(1);
      const [calledUrl, calledInit] = fetchMock.mock.calls[0] ?? [];
      expect(calledUrl).toBe("/api/v1/audio/voices");
      expect(calledInit?.method).toBe("GET");

      expect(result.voices).toHaveLength(6);
      expect(result.voices.map((v) => v.voice_id)).toEqual([
        "af_heart",
        "af_bella",
        "am_adam",
        "am_michael",
        "bf_emma",
        "bm_george",
      ]);
      expect(result.engine_installed).toBe(true);
      expect(result.default_voice_id).toBe("bm_george");
      expect(audioClient.listVoices).toBe(listVoices);
    });

    it("synthesizeVoiceover posts to /api/v1/projects/{id}/voiceover/synthesize and decodes asset, srt_asset, srt_url, srt_text, segments, and duration_sec", async () => {
      const payload = makeVoiceoverResponse({
        voice_id: "am_adam",
        duration_sec: 4.2,
      });
      const fetchMock = vi.fn<typeof fetch>(async () => jsonResponse(payload, 201));
      vi.stubGlobal("fetch", fetchMock);

      const result = await synthesizeVoiceover("proj/alpha", {
        script: "Fog drifts across the harbor pier. Every lantern marks the final ferry.",
        voice_id: "am_adam",
        speed: 1.0,
        title: "Harbour Intro",
      });

      expect(fetchMock).toHaveBeenCalledTimes(1);
      const [calledUrl, calledInit] = fetchMock.mock.calls[0] ?? [];
      expect(calledUrl).toBe("/api/v1/projects/proj%2Falpha/voiceover/synthesize");
      expect(calledInit?.method).toBe("POST");
      expect(JSON.parse(String(calledInit?.body))).toEqual({
        script: "Fog drifts across the harbor pier. Every lantern marks the final ferry.",
        voice_id: "am_adam",
        speed: 1.0,
        title: "Harbour Intro",
      });

      expect(result.asset.id).toBe("asset-vo-1");
      expect(result.asset.kind).toBe("voiceover");
      expect(result.srt_asset).not.toBeNull();
      expect(result.srt_asset?.id).toBe("asset-srt-1");
      expect(result.srt_asset?.kind).toBe("subtitle");
      expect(result.srt_url).toBe(
        "/media/proj-c6-audio/audio/subtitles/harbour_narration.srt",
      );
      expect(result.srt_text).toContain("00:00:00,000 --> 00:00:02,100");
      expect(result.segments).toHaveLength(2);
      expect(result.segments[0]).toEqual({
        index: 1,
        start_sec: 0,
        end_sec: 2.1,
        text: "Fog drifts across the harbor pier.",
      });
      expect(result.duration_sec).toBe(4.2);
      expect(result.voice_id).toBe("am_adam");
    });

    it("generateMusicScore posts to /api/v1/projects/{id}/music/generate and decodes asset, duration_sec, bpm, and keyscale", async () => {
      const payload = makeMusicResponse({
        duration_sec: 16.5,
        bpm: 92,
        keyscale: "A minor",
      });
      const fetchMock = vi.fn<typeof fetch>(async () => jsonResponse(payload, 201));
      vi.stubGlobal("fetch", fetchMock);

      const result = await generateMusicScore("proj-c6-audio", {
        prompt: "Minimalist analog synth bed with warm strings",
        duration_sec: 16,
        bpm: 92,
        keyscale: "A minor",
      });

      expect(fetchMock).toHaveBeenCalledTimes(1);
      const [calledUrl, calledInit] = fetchMock.mock.calls[0] ?? [];
      expect(calledUrl).toBe("/api/v1/projects/proj-c6-audio/music/generate");
      expect(calledInit?.method).toBe("POST");
      expect(JSON.parse(String(calledInit?.body))).toEqual({
        prompt: "Minimalist analog synth bed with warm strings",
        duration_sec: 16,
        bpm: 92,
        keyscale: "A minor",
      });

      expect(result.asset.id).toBe("asset-music-gen-1");
      expect(result.asset.kind).toBe("music");
      expect(result.duration_sec).toBe(16.5);
      expect(result.bpm).toBe(92);
      expect(result.keyscale).toBe("A minor");
    });

    it("uploadProjectAudio sends multipart FormData with kind='music' and file to POST /api/v1/projects/{id}/assets", async () => {
      const uploadedAsset = makeAsset({
        id: "asset-music-mp3",
        kind: "music",
        rel_path: "audio/music/harbour_theme.mp3",
        duration_ms: 21_000,
        file_size_bytes: 640_000,
        media_url: "/media/proj-c6-audio/audio/music/harbour_theme.mp3",
      });
      const fetchMock = vi.fn<typeof fetch>(async () =>
        jsonResponse(uploadedAsset, 201),
      );
      vi.stubGlobal("fetch", fetchMock);

      const mp3File = new File(["mock-mp3-data"], "harbour_theme.mp3", {
        type: "audio/mpeg",
      });
      const result = await uploadProjectAudio("proj-c6-audio", mp3File, "music");

      expect(fetchMock).toHaveBeenCalledTimes(1);
      const [calledUrl, calledInit] = fetchMock.mock.calls[0] ?? [];
      expect(calledUrl).toBe("/api/v1/projects/proj-c6-audio/assets");
      expect(calledInit?.method).toBe("POST");
      expect(calledInit?.body).toBeInstanceOf(FormData);

      const sentForm = calledInit?.body as FormData;
      expect(sentForm.get("kind")).toBe("music");
      const sentFile = sentForm.get("file");
      expect(sentFile).toBeInstanceOf(File);
      expect((sentFile as File).name).toBe("harbour_theme.mp3");

      expect(result.id).toBe("asset-music-mp3");
      expect(result.kind).toBe("music");
      expect(result.media_url).toBe(
        "/media/proj-c6-audio/audio/music/harbour_theme.mp3",
      );
    });

    it("surfaces structured RigSlateApiError when audio endpoints return an HTTP error", async () => {
      const fetchMock = vi.fn<typeof fetch>(async () =>
        jsonResponse(
          {
            error_code: "KOKORO_NOT_INSTALLED",
            message: "Kokoro-82M weights are not installed locally.",
            primary_action: "Open Model Manager",
          },
          503,
        ),
      );
      vi.stubGlobal("fetch", fetchMock);

      await expect(
        synthesizeVoiceover("proj-c6-audio", {
          script: "Test line",
          voice_id: "bm_george",
        }),
      ).rejects.toMatchObject({
        name: "RigSlateApiError",
        status: 503,
        errorCode: "KOKORO_NOT_INSTALLED",
        primaryAction: "Open Model Manager",
      });

      const caught = await synthesizeVoiceover("proj-c6-audio", {
        script: "Test line",
      }).catch((err: unknown) => err);
      expect(caught).toBeInstanceOf(RigSlateApiError);
    });
  });

  describe("RoughCutTimeline 3-Stem Sound Mix and Subtitles workflow", () => {
    it("synthesizes voiceover with timed SRT, generates ACE-Step music, imports local mp3, and exports with full 3-stem mix, auto-ducking, loudness target, and burned subtitles", async () => {
      const user = userEvent.setup();
      const { calls } = setupThreeStemTimelineMock(makeTimelineState());
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-c6-audio"
          projectName="Harbour Nocturne"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      // Verify 3-Stem panel renders and can toggle closed and open cleanly
      const threeStemPanel = await screen.findByTestId("timeline-three-stem-panel");
      const panelToggle = within(threeStemPanel).getByTestId(
        "timeline-three-stem-toggle",
      );
      expect(panelToggle).toHaveAttribute("aria-expanded", "true");
      await user.click(panelToggle);
      expect(panelToggle).toHaveAttribute("aria-expanded", "false");
      expect(
        within(threeStemPanel).queryByTestId("timeline-voice-select"),
      ).not.toBeInTheDocument();
      await user.click(panelToggle);
      expect(panelToggle).toHaveAttribute("aria-expanded", "true");

      // Wait for GET /audio/voices to populate narrator voices
      const voiceSelect = within(threeStemPanel).getByTestId(
        "timeline-voice-select",
      ) as HTMLSelectElement;
      await waitFor(() => {
        expect(voiceSelect.options).toHaveLength(6);
      });

      // Step 1: Select narrator voice, enter script, click Synthesize Voiceover
      await user.selectOptions(voiceSelect, "af_bella");
      expect(voiceSelect.value).toBe("af_bella");

      const scriptInput = within(threeStemPanel).getByTestId(
        "timeline-voiceover-script",
      ) as HTMLTextAreaElement;
      const synthBtn = within(threeStemPanel).getByTestId(
        "timeline-synthesize-voiceover-btn",
      );
      expect(synthBtn).toBeDisabled();

      fireEvent.change(scriptInput, {
        target: {
          value:
            "Fog drifts across the harbor pier. Every lantern marks the final ferry.",
        },
      });
      expect(synthBtn).toBeEnabled();

      await user.click(synthBtn);

      await waitFor(() => {
        const voCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === "/api/v1/projects/proj-c6-audio/voiceover/synthesize",
        );
        expect(voCall).toBeDefined();
        expect(voCall?.body).toEqual({
          script:
            "Fog drifts across the harbor pier. Every lantern marks the final ferry.",
          voice_id: "af_bella",
        });
      });

      // Audio preview renders and SRT textarea populates cleanly
      const voAudioPreview = await within(threeStemPanel).findByTestId(
        "timeline-voiceover-audio-preview",
      );
      expect(voAudioPreview.tagName).toBe("AUDIO");
      expect(voAudioPreview).toHaveAttribute(
        "src",
        "/media/proj-c6-audio/audio/voiceover/harbour_narration.wav",
      );

      const srtTextarea = within(threeStemPanel).getByTestId(
        "timeline-subtitle-srt-textarea",
      ) as HTMLTextAreaElement;
      expect(srtTextarea.value).toBe(makeSampleSrtText());
      expect(within(threeStemPanel).getByText("VO Ready")).toBeInTheDocument();
      expect(within(threeStemPanel).getByText("SRT Ready")).toBeInTheDocument();

      // Step 2: Enter music prompt and click Generate Score (ACE-Step 1.5)
      const musicPromptInput = within(threeStemPanel).getByTestId(
        "timeline-music-prompt",
      ) as HTMLInputElement;
      const generateMusicBtn = within(threeStemPanel).getByTestId(
        "timeline-generate-music-btn",
      );
      expect(generateMusicBtn).toBeDisabled();

      fireEvent.change(musicPromptInput, {
        target: {
          value: "Brooding cello pulse with distant rain pads",
        },
      });
      expect(generateMusicBtn).toBeEnabled();
      await user.click(generateMusicBtn);

      await waitFor(() => {
        const musicCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === "/api/v1/projects/proj-c6-audio/music/generate",
        );
        expect(musicCall).toBeDefined();
        expect(musicCall?.body).toEqual({
          prompt: "Brooding cello pulse with distant rain pads",
          duration_sec: 8,
        });
      });

      const musicAssetSelect = within(threeStemPanel).getByTestId(
        "timeline-music-asset-select",
      ) as HTMLSelectElement;
      await waitFor(() => {
        expect(musicAssetSelect.value).toBe("asset-music-gen-1");
      });
      const generatedMusicPreview = await within(threeStemPanel).findByTestId(
        "timeline-music-audio-preview",
      );
      expect(generatedMusicPreview).toHaveAttribute(
        "src",
        "/media/proj-c6-audio/audio/music/acestep_noir_pulse.wav",
      );

      // Step 3: Upload a local .mp3 via timeline-import-music-input
      const importMusicInput = within(threeStemPanel).getByTestId(
        "timeline-import-music-input",
      ) as HTMLInputElement;
      const localMp3 = new File(["id3-audio-payload"], "harbour_score.mp3", {
        type: "audio/mpeg",
      });
      await user.upload(importMusicInput, localMp3);

      await waitFor(() => {
        const uploadCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === "/api/v1/projects/proj-c6-audio/assets",
        );
        expect(uploadCall).toBeDefined();
        expect(uploadCall?.formData).toBeInstanceOf(FormData);
        expect(uploadCall?.formData?.get("kind")).toBe("music");
        const uploadedFile = uploadCall?.formData?.get("file");
        expect(uploadedFile).toBeInstanceOf(File);
        expect((uploadedFile as File).name).toBe("harbour_score.mp3");
      });

      await waitFor(() => {
        expect(musicAssetSelect.value).toBe("asset-music-upload-1");
      });
      expect(
        within(threeStemPanel).getByTestId("timeline-music-audio-preview"),
      ).toHaveAttribute(
        "src",
        "/media/proj-c6-audio/audio/music/harbour_score.mp3",
      );

      // Step 4: Select Auto-Ducking (-10 dB), Loudness (-16 LUFS), toggle Burn-In Subtitles, adjust music gain, and Export
      const musicGainSlider = within(threeStemPanel).getByTestId(
        "timeline-music-gain-slider",
      ) as HTMLInputElement;
      fireEvent.change(musicGainSlider, { target: { value: "-14" } });
      expect(musicGainSlider.value).toBe("-14");

      const duckingSelect = within(threeStemPanel).getByTestId(
        "timeline-ducking-select",
      ) as HTMLSelectElement;
      await user.selectOptions(duckingSelect, "-8");
      await user.selectOptions(duckingSelect, "-10");
      expect(duckingSelect.value).toBe("-10");

      const targetLufsSelect = within(threeStemPanel).getByTestId(
        "timeline-target-lufs-select",
      ) as HTMLSelectElement;
      await user.selectOptions(targetLufsSelect, "-16");
      expect(targetLufsSelect.value).toBe("-16");
      expect(
        screen.getByText("Normalize clip loudness (-16 LUFS)"),
      ).toBeInTheDocument();

      const burnSubtitlesToggle = within(threeStemPanel).getByTestId(
        "timeline-burn-subtitles-toggle",
      ) as HTMLInputElement;
      expect(burnSubtitlesToggle.checked).toBe(false);
      await user.click(burnSubtitlesToggle);
      expect(burnSubtitlesToggle.checked).toBe(true);

      const exportBtn = screen.getByRole("button", {
        name: "Export Rough-Cut Reel",
      });
      await user.click(exportBtn);

      await waitFor(() => {
        const exportCall = calls.find(
          (call) =>
            call.method === "POST" &&
            call.path === "/api/v1/projects/proj-c6-audio/timeline/export",
        );
        expect(exportCall).toBeDefined();
        expect(exportCall?.body).toMatchObject({
          voiceover_asset_id: "asset-vo-1",
          music_asset_id: "asset-music-upload-1",
          music_gain_db: -14,
          ducking_db: -10,
          target_lufs: -16,
          subtitle_srt: makeSampleSrtText(),
          burn_subtitles: true,
        });
      });

      // Verify post-export Voiceover, Music, Auto-Ducked, Subtitles badges and Download .srt link
      const voiceoverBadge = await screen.findByTestId(
        "timeline-export-voiceover-badge",
      );
      expect(voiceoverBadge).toHaveTextContent("Voiceover");

      const musicBadge = screen.getByTestId("timeline-export-music-badge");
      expect(musicBadge).toHaveTextContent("Music");

      const duckedBadge = screen.getByTestId("timeline-export-ducked-badge");
      expect(duckedBadge).toHaveTextContent("Auto-Ducked");

      const subtitlesBadge = screen.getByTestId(
        "timeline-export-subtitles-badge",
      );
      expect(subtitlesBadge).toHaveTextContent("Subtitles");

      const downloadSrtLink = screen.getByTestId("timeline-download-srt-link");
      expect(downloadSrtLink).toHaveTextContent("Download .srt");
      expect(downloadSrtLink).toHaveAttribute(
        "href",
        "/media/proj-c6-audio/exports/rough_cut.srt",
      );
      expect(downloadSrtLink).toHaveAttribute("download", "rough_cut.srt");
    });

    it("lists pre-existing project audio_assets for voiceover and music selection and supports clearing manual SRT captions", async () => {
      const user = userEvent.setup();
      const baseTimeline = makeTimelineState();
      const existingVoiceover = makeAsset({
        id: "asset-vo-existing",
        kind: "voiceover",
        rel_path: "audio/voiceover/director_vo_take2.wav",
        duration_ms: 5100,
        media_url: "/media/proj-c6-audio/audio/voiceover/director_vo_take2.wav",
      });
      const existingMusic = makeAsset({
        id: "asset-music-existing",
        kind: "music",
        rel_path: "audio/music/ambient_bed.mp3",
        duration_ms: 19_000,
        media_url: "/media/proj-c6-audio/audio/music/ambient_bed.mp3",
      });
      baseTimeline.audio_assets = [existingVoiceover, existingMusic];

      setupThreeStemTimelineMock(baseTimeline);
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-c6-audio"
          projectName="Harbour Nocturne"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      const threeStemPanel = await screen.findByTestId("timeline-three-stem-panel");
      const voSelect = within(threeStemPanel).getByTestId(
        "timeline-voiceover-asset-select",
      ) as HTMLSelectElement;
      const musicSelect = within(threeStemPanel).getByTestId(
        "timeline-music-asset-select",
      ) as HTMLSelectElement;

      await user.selectOptions(voSelect, "asset-vo-existing");
      expect(voSelect.value).toBe("asset-vo-existing");
      expect(
        within(threeStemPanel).getByTestId("timeline-voiceover-audio-preview"),
      ).toHaveAttribute(
        "src",
        "/media/proj-c6-audio/audio/voiceover/director_vo_take2.wav",
      );

      await user.selectOptions(musicSelect, "asset-music-existing");
      expect(musicSelect.value).toBe("asset-music-existing");
      expect(
        within(threeStemPanel).getByTestId("timeline-music-audio-preview"),
      ).toHaveAttribute(
        "src",
        "/media/proj-c6-audio/audio/music/ambient_bed.mp3",
      );

      const srtTextarea = within(threeStemPanel).getByTestId(
        "timeline-subtitle-srt-textarea",
      ) as HTMLTextAreaElement;
      fireEvent.change(srtTextarea, {
        target: { value: makeSampleSrtText() },
      });
      expect(srtTextarea.value).toBe(makeSampleSrtText());
      expect(within(threeStemPanel).getByText("SRT Ready")).toBeInTheDocument();

      await user.click(within(threeStemPanel).getByRole("button", { name: "Clear" }));
      expect(srtTextarea.value).toBe("");
      expect(within(threeStemPanel).queryByText("SRT Ready")).not.toBeInTheDocument();
    });
  });

  describe("ShotInspector Voiceover Narration sub-panel", () => {
    it("renders inspector-voiceover-panel when projectId is present, synthesizes a line via POST /voiceover/synthesize, and displays inline audio preview and status readout", async () => {
      const user = userEvent.setup();
      const recordedCalls: RecordedHttpCall[] = [];
      const synthResponse = makeVoiceoverResponse({
        asset: makeAsset({
          id: "asset-shot-vo-1",
          kind: "voiceover",
          rel_path: "audio/voiceover/shot_01_line.wav",
          duration_ms: 3400,
          media_url: "/media/proj-c6-audio/audio/voiceover/shot_01_line.wav",
        }),
        duration_sec: 3.4,
        voice_id: "bf_emma",
      });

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
          url.pathname === "/api/v1/projects/proj-c6-audio/voiceover/synthesize"
        ) {
          return jsonResponse(synthResponse, 201);
        }
        return jsonResponse(
          { error_code: "NOT_FOUND", message: "Unexpected route", primary_action: "Close" },
          404,
        );
      });
      vi.stubGlobal("fetch", fetchMock);

      const shot = makeShot({
        id: "shot-c6-1",
        project_id: "proj-c6-audio",
        title: "Shot 01 - Harbour Fog Opening",
      });

      render(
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
          onParamsChange={vi.fn()}
          onToggleSeedLock={vi.fn()}
          onRandomizeSeed={vi.fn()}
          onOpenPresets={vi.fn()}
          onRender={vi.fn()}
          onRerollAndRender={vi.fn()}
          onDuplicateShot={vi.fn()}
          onDownloadLoraAndRender={vi.fn()}
          activeTierId="tier_std_16g"
          projectId="proj-c6-audio"
        />,
      );

      const voPanel = screen.getByTestId("inspector-voiceover-panel");
      expect(voPanel).toBeInTheDocument();
      expect(
        within(voPanel).getByText("Voiceover Narration (Kokoro-82M CPU)"),
      ).toBeInTheDocument();

      const voiceSelect = within(voPanel).getByTestId(
        "inspector-voiceover-voice-select",
      ) as HTMLSelectElement;
      expect(voiceSelect.options).toHaveLength(6);
      expect(voiceSelect.value).toBe(DEFAULT_KOKORO_VOICE_ID);
      await user.selectOptions(voiceSelect, "bf_emma");
      expect(voiceSelect.value).toBe("bf_emma");

      const lineInput = within(voPanel).getByTestId(
        "inspector-voiceover-line-input",
      ) as HTMLInputElement;
      const synthesizeBtn = within(voPanel).getByTestId(
        "inspector-synthesize-line-btn",
      );
      expect(synthesizeBtn).toBeDisabled();

      fireEvent.change(lineInput, {
        target: { value: "We depart before the tide turns." },
      });
      expect(synthesizeBtn).toBeEnabled();

      await user.click(synthesizeBtn);

      await waitFor(() => {
        expect(recordedCalls).toHaveLength(1);
        expect(recordedCalls[0]).toEqual({
          method: "POST",
          path: "/api/v1/projects/proj-c6-audio/voiceover/synthesize",
          body: {
            script: "We depart before the tide turns.",
            voice_id: "bf_emma",
            title: "Shot 01 - Harbour Fog Opening",
          },
        });
      });

      const statusReadout = await within(voPanel).findByTestId(
        "inspector-voiceover-status",
      );
      expect(statusReadout).toHaveTextContent("Ready (3.4s | bf_emma)");

      const audioPreview = within(voPanel).getByTestId(
        "inspector-voiceover-audio-preview",
      );
      expect(audioPreview.tagName).toBe("AUDIO");
      expect(audioPreview).toHaveAttribute(
        "src",
        "/media/proj-c6-audio/audio/voiceover/shot_01_line.wav",
      );
      expect(audioPreview).toHaveAttribute("controls");
    });

    it("disables voiceover controls when projectId is null and surfaces synthesis error alerts cleanly", async () => {
      const user = userEvent.setup();
      const fetchMock = vi.fn<typeof fetch>(async () =>
        jsonResponse(
          {
            error_code: "VOICEOVER_ENGINE_MISSING",
            message: "Install Kokoro-82M before synthesizing narration.",
            primary_action: "Open Model Manager",
          },
          503,
        ),
      );
      vi.stubGlobal("fetch", fetchMock);

      const shot = makeShot();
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
          onParamsChange={vi.fn()}
          onToggleSeedLock={vi.fn()}
          onRandomizeSeed={vi.fn()}
          onOpenPresets={vi.fn()}
          onRender={vi.fn()}
          onRerollAndRender={vi.fn()}
          onDuplicateShot={vi.fn()}
          onDownloadLoraAndRender={vi.fn()}
          projectId={null}
        />,
      );

      const voPanel = screen.getByTestId("inspector-voiceover-panel");
      expect(
        within(voPanel).getByTestId("inspector-voiceover-voice-select"),
      ).toBeDisabled();
      expect(
        within(voPanel).getByTestId("inspector-voiceover-line-input"),
      ).toBeDisabled();
      expect(
        within(voPanel).getByTestId("inspector-synthesize-line-btn"),
      ).toBeDisabled();
      expect(
        within(voPanel).getByText(
          "Select a project shot to synthesize CPU voiceover narration.",
        ),
      ).toBeInTheDocument();

      rerender(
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
          onParamsChange={vi.fn()}
          onToggleSeedLock={vi.fn()}
          onRandomizeSeed={vi.fn()}
          onOpenPresets={vi.fn()}
          onRender={vi.fn()}
          onRerollAndRender={vi.fn()}
          onDuplicateShot={vi.fn()}
          onDownloadLoraAndRender={vi.fn()}
          projectId="proj-c6-audio"
        />,
      );

      fireEvent.change(
        within(voPanel).getByTestId("inspector-voiceover-line-input"),
        { target: { value: "Testing error path." } },
      );
      await user.click(
        within(voPanel).getByTestId("inspector-synthesize-line-btn"),
      );

      const alert = await within(voPanel).findByRole("alert");
      expect(alert).toHaveTextContent(
        "Install Kokoro-82M before synthesizing narration.",
      );
      expect(
        within(voPanel).queryByTestId("inspector-voiceover-audio-preview"),
      ).not.toBeInTheDocument();
    });
  });
});
