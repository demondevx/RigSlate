import { QueryClient, QueryClientProvider, notifyManager } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { type ReactElement, useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { RigSlateApiError } from "../api/client";
import {
  deleteProjectAsset,
  exportTimelineReel,
  generateStartFrame,
  getProjectTimeline,
  reorderProjectShots,
} from "../api/studioFeaturesClient";
import { CharacterRefBank } from "../components/stage/CharacterRefBank";
import { StartFrameStudioModal } from "../components/stage/StartFrameStudioModal";
import { RoughCutTimeline } from "../components/timeline/RoughCutTimeline";
import type {
  Asset,
  Shot,
  ShotParams,
  StartFrameGenerateResponse,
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
    project_id: "proj-m4",
    title: "Shot 01 - Alley Entry",
    sort_order: 0,
    start_frame_asset_id: "asset-sf-1",
    hero_take_id: "take-1a",
    prompt: "Detective steps into rain-soaked neon alley, 35mm cinema framing",
    negative_prompt: "",
    preset_id: "dolly_push_in",
    params: makeShotParams(),
    created_at: "2026-02-01T10:00:00Z",
    updated_at: "2026-02-01T10:00:00Z",
    ...overrides,
  };
}

function makeAsset(overrides: Partial<Asset> = {}): Asset {
  return {
    id: "asset-1",
    project_id: "proj-m4",
    kind: "character_ref",
    rel_path: "assets/characters/alice_front.png",
    sha256: "a".repeat(64),
    width: 1024,
    height: 1024,
    duration_ms: null,
    fps: null,
    file_size_bytes: 420_000,
    media_url: "/media/proj-m4/characters/alice_front.png",
    created_at: "2026-02-01T09:30:00Z",
    ...overrides,
  };
}

function makeTake(overrides: Partial<Take> = {}): Take {
  return {
    id: "take-1a",
    shot_id: "shot-1",
    project_id: "proj-m4",
    asset_id: "asset-take-1a",
    media_url: "/media/proj-m4/takes/take-1a.mp4",
    thumbnail_rel_path: "takes/take-1a.jpg",
    thumbnail_url: "/media/proj-m4/takes/take-1a.jpg",
    status: "completed",
    tier_profile: "tier_std_16g",
    engine_id: "comfyui",
    seed: 10101,
    workflow_hash: "b".repeat(64),
    resolved_params: {
      duration_sec: 5,
      fps: 16,
      aspect_ratio: "16:9",
      steps: 20,
    },
    error_code: null,
    error_message: null,
    suggested_fallback: null,
    peak_vram_mb: 10240,
    render_duration_ms: 38_400,
    created_at: "2026-02-01T10:10:00Z",
    started_at: "2026-02-01T10:10:02Z",
    completed_at: "2026-02-01T10:10:40Z",
    ...overrides,
  };
}

function makeStartFrameResponse(
  overrides: Partial<StartFrameGenerateResponse> = {},
): StartFrameGenerateResponse {
  return {
    asset: makeAsset({
      id: "asset-sf-gen-1",
      kind: "start_frame",
      rel_path: "assets/start_frames/sf_001.png",
      width: 1344,
      height: 576,
      file_size_bytes: 980_000,
      media_url: "/media/proj-m4/start_frames/sf_001.png",
    }),
    shot_id: "shot-1",
    model_used: "flux1_schnell_fp8",
    tier_profile: "tier_std_16g",
    seed: 424242,
    workflow_hash: "c".repeat(64),
    character_ref_count: 2,
    evicted_previous_models: true,
    ...overrides,
  };
}

function makeFourCharacterRefs(): Asset[] {
  return [
    makeAsset({
      id: "ref-1",
      rel_path: "assets/characters/alice_front.png",
      width: 1024,
      height: 1024,
      media_url: "/media/proj-m4/characters/alice_front.png",
    }),
    makeAsset({
      id: "ref-2",
      rel_path: "assets/characters/bob_profile.webp",
      width: 768,
      height: 1024,
      media_url: "/media/proj-m4/characters/bob_profile.webp",
    }),
    makeAsset({
      id: "ref-3",
      rel_path: "assets/characters/carol_studio.jpg",
      width: 800,
      height: 600,
      media_url: "/media/proj-m4/characters/carol_studio.jpg",
    }),
    makeAsset({
      id: "ref-4",
      rel_path: "assets/characters/dave_closeup.png",
      width: null,
      height: null,
      media_url: "/media/proj-m4/characters/dave_closeup.png",
    }),
  ];
}

function makePopulatedTimelineState(): TimelineState {
  const shot1 = makeShot({
    id: "shot-1",
    title: "Shot 01 - Alley Entry",
    sort_order: 0,
    hero_take_id: "take-1a",
    params: makeShotParams({ duration_sec: 5, lens_mm: 35, aspect_ratio: "16:9" }),
  });
  const take1a = makeTake({
    id: "take-1a",
    shot_id: "shot-1",
    seed: 10101,
    media_url: "/media/proj-m4/takes/take-1a.mp4",
    thumbnail_url: "/media/proj-m4/takes/take-1a.jpg",
    resolved_params: { duration_sec: 5, fps: 16 },
  });
  const take1b = makeTake({
    id: "take-1b",
    shot_id: "shot-1",
    seed: 10102,
    media_url: "/media/proj-m4/takes/take-1b.mp4",
    thumbnail_url: "/media/proj-m4/takes/take-1b.jpg",
    resolved_params: { duration_sec: 3, fps: 16 },
  });

  const shot2 = makeShot({
    id: "shot-2",
    title: "Shot 02 - Rooftop Leap",
    sort_order: 1,
    hero_take_id: "take-2a",
    params: makeShotParams({ duration_sec: 3, lens_mm: 24, aspect_ratio: "16:9" }),
  });
  const take2a = makeTake({
    id: "take-2a",
    shot_id: "shot-2",
    seed: 20201,
    tier_profile: "tier_mid_12g",
    media_url: "/media/proj-m4/takes/take-2a.mp4",
    thumbnail_url: "/media/proj-m4/takes/take-2a.jpg",
    resolved_params: { duration_sec: 3, fps: 16 },
  });

  const shot3 = makeShot({
    id: "shot-3",
    title: "Shot 03 - Neon Finale",
    sort_order: 2,
    hero_take_id: null,
    params: makeShotParams({ duration_sec: 5, lens_mm: 50, aspect_ratio: "16:9" }),
  });

  return {
    project_id: "proj-m4",
    default_aspect_ratio: "16:9",
    default_fps: 24,
    shots: [
      {
        shot: shot1,
        hero_take: take1a,
        completed_takes: [take1a, take1b],
        start_frame_url: "/media/proj-m4/start_frames/sf-1.png",
      },
      {
        shot: shot2,
        hero_take: take2a,
        completed_takes: [take2a],
        start_frame_url: "/media/proj-m4/start_frames/sf-2.png",
      },
      {
        shot: shot3,
        hero_take: null,
        completed_takes: [],
        start_frame_url: "/media/proj-m4/start_frames/sf-3.png",
      },
    ],
    exports: [],
  };
}

function setupTimelineApiMock(initialTimeline: TimelineState) {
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
    let parsedBody: unknown = undefined;
    if (typeof init?.body === "string" && init.body.length > 0) {
      parsedBody = JSON.parse(init.body) as unknown;
    }

    calls.push({ method, path: url.pathname, body: parsedBody });

    const timelineMatch = /^\/api\/v1\/projects\/([^/]+)\/timeline$/.exec(url.pathname);
    if (method === "GET" && timelineMatch) {
      return jsonResponse(timelineState);
    }

    const reorderMatch = /^\/api\/v1\/projects\/([^/]+)\/shots\/reorder$/.exec(url.pathname);
    if (method === "PATCH" && reorderMatch) {
      const payload = parsedBody as { shot_ids?: string[] } | undefined;
      const requestedOrder = payload?.shot_ids ?? [];
      const byId = new Map(timelineState.shots.map((entry) => [entry.shot.id, entry]));
      const nextEntries = requestedOrder
        .map((id, idx) => {
          const found = byId.get(id);
          if (!found) {
            return null;
          }
          return {
            ...found,
            shot: {
              ...found.shot,
              sort_order: idx,
            },
          };
        })
        .filter((entry): entry is NonNullable<typeof entry> => entry !== null);

      timelineState = {
        ...timelineState,
        shots: nextEntries,
      };
      return jsonResponse(nextEntries.map((entry) => entry.shot));
    }

    const exportMatch = /^\/api\/v1\/projects\/([^/]+)\/timeline\/export$/.exec(url.pathname);
    if (method === "POST" && exportMatch && exportMatch[1]) {
      const projectId = decodeURIComponent(exportMatch[1]);
      const request = parsedBody as TimelineExportRequest;
      const totalDurationMs = request.clips.reduce((acc, clip) => {
        const endMs = clip.trim_out_ms ?? 5000;
        return acc + Math.max(0, endMs - clip.trim_in_ms);
      }, 0);
      const slugTitle = (request.title ?? "rough_cut")
        .trim()
        .replace(/[^a-zA-Z0-9_-]+/g, "_");
      const filename = `${slugTitle || "rough_cut"}.mp4`;
      const exportAsset = makeAsset({
        id: `export-${timelineState.exports.length + 1}`,
        project_id: projectId,
        kind: "timeline_export",
        rel_path: `exports/${filename}`,
        width: 1280,
        height: 720,
        duration_ms: totalDurationMs,
        fps: request.fps ?? 24,
        file_size_bytes: 3_145_728,
        media_url: `/media/${projectId}/exports/${filename}`,
        created_at: "2026-02-01T12:00:00Z",
      });

      timelineState = {
        ...timelineState,
        exports: [exportAsset, ...timelineState.exports],
      };

      const exportResponse: TimelineExportResponse = {
        asset: exportAsset,
        clip_count: request.clips.length,
        total_duration_ms: totalDurationMs,
        width: 1280,
        height: 720,
        fps: request.fps ?? 24,
        has_audio: request.include_audio_track ?? true,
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

describe("M4 Start-Frame Studio and Rough-Cut Timeline QA Suite", () => {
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

  describe("CharacterRefBank", () => {
    it("renders empty state when characterRefs is empty and triggers onUploadRef on portrait selection", async () => {
      const user = userEvent.setup();
      const onToggleSelectRef = vi.fn<(assetId: string) => void>();
      const onUploadRef = vi.fn<(file: File) => void>();
      const onDeleteRef = vi.fn<(assetId: string) => void>();
      const onIdentityWeightChange = vi.fn<(weight: number) => void>();

      render(
        <CharacterRefBank
          characterRefs={[]}
          selectedRefIds={[]}
          onToggleSelectRef={onToggleSelectRef}
          onUploadRef={onUploadRef}
          onDeleteRef={onDeleteRef}
          identityWeight={0.75}
          onIdentityWeightChange={onIdentityWeightChange}
        />,
      );

      expect(
        screen.getByRole("heading", { name: "Character Reference Bank" }),
      ).toBeInTheDocument();
      expect(screen.getByText("0 / 3 active")).toBeInTheDocument();
      expect(screen.getByText("No character references yet")).toBeInTheDocument();

      const weightSlider = screen.getByLabelText("Identity Weight");
      expect(weightSlider).toBeDisabled();
      expect(
        screen.getByText(/Bind at least one character portrait above/i),
      ).toBeInTheDocument();

      const fileInput = screen.getByLabelText(
        "Upload character reference portrait",
      ) as HTMLInputElement;
      const inputClickSpy = vi.spyOn(fileInput, "click");

      await user.click(screen.getByRole("button", { name: "Upload Portrait" }));
      expect(inputClickSpy).toHaveBeenCalledTimes(1);

      const portraitFile = new File(["png-bytes"], "heroine_face.png", {
        type: "image/png",
      });
      await user.upload(fileInput, portraitFile);

      expect(onUploadRef).toHaveBeenCalledTimes(1);
      expect(onUploadRef).toHaveBeenCalledWith(portraitFile);
      expect(fileInput.value).toBe("");
    });

    it("enforces maxSelection=3 while allowing deselection, updates identityWeight, and triggers onDeleteRef", async () => {
      const user = userEvent.setup();
      const refs = makeFourCharacterRefs();
      const onToggleSelectRef = vi.fn<(assetId: string) => void>();
      const onUploadRef = vi.fn<(file: File) => void>();
      const onDeleteRef = vi.fn<(assetId: string) => void>();
      const onIdentityWeightChange = vi.fn<(weight: number) => void>();

      function CharacterRefHarness() {
        const [selectedIds, setSelectedIds] = useState<string[]>([]);
        const [weight, setWeight] = useState<number>(0.75);

        return (
          <CharacterRefBank
            characterRefs={refs}
            selectedRefIds={selectedIds}
            onToggleSelectRef={(assetId) => {
              onToggleSelectRef(assetId);
              setSelectedIds((current) => {
                if (current.includes(assetId)) {
                  return current.filter((id) => id !== assetId);
                }
                if (current.length >= 3) {
                  return current;
                }
                return [...current, assetId];
              });
            }}
            onUploadRef={onUploadRef}
            onDeleteRef={onDeleteRef}
            identityWeight={weight}
            onIdentityWeightChange={(nextWeight) => {
              onIdentityWeightChange(nextWeight);
              setWeight(nextWeight);
            }}
            maxSelection={3}
          />
        );
      }

      render(<CharacterRefHarness />);

      const portraitList = screen.getByRole("list", {
        name: "Character reference portraits",
      });
      const cards = within(portraitList).getAllByRole("listitem");
      expect(cards).toHaveLength(4);

      expect(screen.getByAltText("Character reference alice_front")).toHaveAttribute(
        "src",
        "/media/proj-m4/characters/alice_front.png",
      );
      expect(screen.getByText("1024 x 1024")).toBeInTheDocument();
      expect(screen.getByText("--")).toBeInTheDocument();

      const btnAlice = screen.getByRole("button", {
        name: /^Character reference alice_front/i,
      });
      const btnBob = screen.getByRole("button", {
        name: /^Character reference bob_profile/i,
      });
      const btnCarol = screen.getByRole("button", {
        name: /^Character reference carol_studio/i,
      });
      const btnDave = screen.getByRole("button", {
        name: /^Character reference dave_closeup/i,
      });

      await user.click(btnAlice);
      await user.click(btnBob);
      await user.click(btnCarol);

      expect(onToggleSelectRef.mock.calls.map(([id]) => id)).toEqual([
        "ref-1",
        "ref-2",
        "ref-3",
      ]);
      expect(screen.getByText("3 / 3 active")).toBeInTheDocument();
      expect(btnAlice).toHaveAttribute("aria-pressed", "true");
      expect(btnBob).toHaveAttribute("aria-pressed", "true");
      expect(btnCarol).toHaveAttribute("aria-pressed", "true");

      expect(btnDave).toBeDisabled();
      expect(btnDave).toHaveAttribute("aria-pressed", "false");
      expect(screen.getByText("Limit reached")).toBeInTheDocument();
      const limitNotice = screen.getByText(
        "Maximum of 3 character references bound. Deselect an active portrait to bind another.",
      );
      expect(limitNotice.closest('[role="status"]')).not.toBeNull();

      expect(btnAlice).toBeEnabled();
      expect(btnBob).toBeEnabled();
      expect(btnCarol).toBeEnabled();

      const weightSlider = screen.getByLabelText("Identity Weight") as HTMLInputElement;
      expect(weightSlider).toBeEnabled();
      expect(weightSlider.value).toBe("0.75");

      fireEvent.change(weightSlider, { target: { value: "0.9" } });
      expect(onIdentityWeightChange).toHaveBeenCalledWith(0.9);
      expect(screen.getByText("0.90")).toBeInTheDocument();

      await user.click(btnBob);
      expect(onToggleSelectRef).toHaveBeenLastCalledWith("ref-2");
      expect(btnBob).toHaveAttribute("aria-pressed", "false");
      expect(screen.getByText("2 / 3 active")).toBeInTheDocument();
      expect(btnDave).toBeEnabled();
      expect(screen.queryByText("Limit reached")).not.toBeInTheDocument();

      await user.click(btnDave);
      expect(onToggleSelectRef).toHaveBeenLastCalledWith("ref-4");
      expect(btnDave).toHaveAttribute("aria-pressed", "true");
      expect(screen.getByText("3 / 3 active")).toBeInTheDocument();
      expect(btnBob).toBeDisabled();

      await user.click(
        screen.getByRole("button", { name: "Delete character reference alice_front" }),
      );
      expect(onDeleteRef).toHaveBeenCalledTimes(1);
      expect(onDeleteRef).toHaveBeenCalledWith("ref-1");
    });
  });

  describe("StartFrameStudioModal", () => {
    it("renders dialog controls, collapsible negative prompt, seed randomizer, and embedded CharacterRefBank", async () => {
      const user = userEvent.setup();
      const activeShot = makeShot();
      const characterRefs = makeFourCharacterRefs().slice(0, 2);

      const { rerender } = render(
        <StartFrameStudioModal
          open={false}
          onClose={vi.fn()}
          projectId="proj-m4"
          activeShot={activeShot}
          activeTier="tier_mid_12g"
          defaultAspectRatio="16:9"
          characterRefs={characterRefs}
          onUploadCharacterRef={vi.fn(async () => makeAsset())}
          onDeleteCharacterRef={vi.fn(async () => undefined)}
          onStartFrameGenerated={vi.fn()}
        />,
      );
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

      rerender(
        <StartFrameStudioModal
          open={true}
          onClose={vi.fn()}
          projectId="proj-m4"
          activeShot={activeShot}
          activeTier="tier_mid_12g"
          defaultAspectRatio="16:9"
          characterRefs={characterRefs}
          onUploadCharacterRef={vi.fn(async () => makeAsset())}
          onDeleteCharacterRef={vi.fn(async () => undefined)}
          onStartFrameGenerated={vi.fn()}
        />,
      );

      const dialog = screen.getByRole("dialog", { name: "Local Start-Frame Studio" });
      expect(dialog).toHaveAttribute("aria-modal", "true");
      expect(within(dialog).getByText("12 GB Tier")).toBeInTheDocument();
      expect(within(dialog).getByText(activeShot.title)).toBeInTheDocument();

      const promptInput = within(dialog).getByLabelText(/Scene Prompt/i) as HTMLTextAreaElement;
      expect(promptInput.value).toBe(activeShot.prompt);

      const negativeToggle = within(dialog).getByRole("button", {
        name: /Negative Prompt/i,
      });
      expect(negativeToggle).toHaveAttribute("aria-expanded", "false");
      expect(within(dialog).queryByLabelText("Elements to exclude")).not.toBeInTheDocument();

      await user.click(negativeToggle);
      expect(negativeToggle).toHaveAttribute("aria-expanded", "true");
      const negativeTextarea = within(dialog).getByLabelText(
        "Elements to exclude",
      ) as HTMLTextAreaElement;
      await user.type(negativeTextarea, "blurry faces, watermark");
      expect(negativeTextarea.value).toBe("blurry faces, watermark");
      expect(within(negativeToggle).getByText("Set")).toBeInTheDocument();

      const aspectSelect = within(dialog).getByLabelText("Aspect Ratio") as HTMLSelectElement;
      expect(aspectSelect.value).toBe("16:9");
      expect(Array.from(aspectSelect.options).map((opt) => opt.value)).toEqual([
        "16:9",
        "9:16",
        "1:1",
        "2.39:1",
      ]);

      const modelSelect = within(dialog).getByLabelText("Model Engine") as HTMLSelectElement;
      expect(modelSelect.value).toBe("auto");
      expect(Array.from(modelSelect.options).map((opt) => opt.value)).toEqual([
        "auto",
        "realvisxl_v5",
        "flux1_schnell",
        "sdxl_turbo",
      ]);

      const seedInput = within(dialog).getByLabelText("Seed (Optional)") as HTMLInputElement;
      expect(seedInput.value).toBe("");
      await user.click(within(dialog).getByRole("button", { name: "Randomize seed" }));
      const randomizedSeed = Number.parseInt(seedInput.value, 10);
      expect(Number.isInteger(randomizedSeed)).toBe(true);
      expect(randomizedSeed).toBeGreaterThanOrEqual(1);
      expect(randomizedSeed).toBeLessThanOrEqual(2_147_483_647);

      expect(
        within(dialog).getByRole("heading", { name: "Character Reference Bank" }),
      ).toBeInTheDocument();
      expect(within(dialog).getByText("alice_front")).toBeInTheDocument();
      expect(within(dialog).getByText("bob_profile")).toBeInTheDocument();
    });

    it("displays amber VRAM warning when selecting flux1_schnell on tier_low_8g and lets user switch back to sdxl_turbo", async () => {
      const user = userEvent.setup();

      render(
        <StartFrameStudioModal
          open={true}
          onClose={vi.fn()}
          projectId="proj-m4"
          activeShot={makeShot()}
          activeTier="tier_low_8g"
          defaultAspectRatio="16:9"
          characterRefs={[]}
          onUploadCharacterRef={vi.fn(async () => makeAsset())}
          onDeleteCharacterRef={vi.fn(async () => undefined)}
          onStartFrameGenerated={vi.fn()}
        />,
      );

      expect(screen.getByText("8 GB Tier")).toBeInTheDocument();
      expect(
        screen.getByText(/Active tier: Low VRAM \(8 GB\) -> SDXL Turbo FP16/i),
      ).toBeInTheDocument();
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();

      const modelSelect = screen.getByLabelText("Model Engine") as HTMLSelectElement;
      await user.selectOptions(modelSelect, "flux1_schnell");

      const warningBanner = screen.getByRole("alert");
      expect(warningBanner).toHaveTextContent(
        "VRAM Warning: FLUX.1-schnell FP8 requires 12 GB+ VRAM",
      );
      expect(warningBanner).toHaveTextContent("Low VRAM (8 GB)");
      expect(warningBanner.className).toContain("border-l-[#E2A93B]");

      await user.click(within(warningBanner).getByRole("button", { name: "Use SDXL Turbo" }));

      expect(modelSelect.value).toBe("sdxl_turbo");
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
      expect(
        screen.getByText(/manual override: SDXL Turbo FP16/i),
      ).toBeInTheDocument();
    });

    it("submits start-frame generation payload, invokes onStartFrameGenerated, and renders still preview with model and VRAM eviction badges", async () => {
      const user = userEvent.setup();
      const recordedCalls: RecordedHttpCall[] = [];
      const mockResponse = makeStartFrameResponse({
        shot_id: "shot-1",
        model_used: "flux1_schnell_fp8",
        tier_profile: "tier_std_16g",
        seed: 424242,
        character_ref_count: 2,
        evicted_previous_models: true,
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
          url.pathname === "/api/v1/projects/proj-m4/start-frame/generate"
        ) {
          return jsonResponse(mockResponse, 200);
        }
        return jsonResponse(
          { error_code: "NOT_FOUND", message: "Unexpected route", primary_action: "Close" },
          404,
        );
      });
      vi.stubGlobal("fetch", fetchMock);

      const onStartFrameGenerated = vi.fn<(result: StartFrameGenerateResponse) => void>();
      const onClose = vi.fn();
      const activeShot = makeShot({ id: "shot-1", title: "Shot 01 - Alley Entry" });
      const characterRefs = makeFourCharacterRefs().slice(0, 2);

      render(
        <StartFrameStudioModal
          open={true}
          onClose={onClose}
          projectId="proj-m4"
          activeShot={activeShot}
          activeTier="tier_std_16g"
          defaultAspectRatio="16:9"
          characterRefs={characterRefs}
          onUploadCharacterRef={vi.fn(async () => makeAsset())}
          onDeleteCharacterRef={vi.fn(async () => undefined)}
          onStartFrameGenerated={onStartFrameGenerated}
        />,
      );

      const promptInput = screen.getByLabelText(/Scene Prompt/i);
      await user.clear(promptInput);
      await user.type(promptInput, "Anamorphic close-up of detective under flickering neon");

      await user.click(screen.getByRole("button", { name: /Negative Prompt/i }));
      await user.type(screen.getByLabelText("Elements to exclude"), "extra limbs, text");

      await user.selectOptions(screen.getByLabelText("Aspect Ratio"), "2.39:1");
      await user.selectOptions(screen.getByLabelText("Model Engine"), "flux1_schnell");
      await user.type(screen.getByLabelText("Seed (Optional)"), "424242");

      await user.click(
        screen.getByRole("button", { name: /^Character reference alice_front/i }),
      );
      await user.click(
        screen.getByRole("button", { name: /^Character reference bob_profile/i }),
      );

      const weightSlider = screen.getByLabelText("Identity Weight");
      fireEvent.change(weightSlider, { target: { value: "0.85" } });

      await user.click(screen.getByRole("button", { name: "Generate Start Frame" }));

      await waitFor(() => {
        expect(onStartFrameGenerated).toHaveBeenCalledTimes(1);
      });

      expect(recordedCalls).toHaveLength(1);
      expect(recordedCalls[0]).toEqual({
        method: "POST",
        path: "/api/v1/projects/proj-m4/start-frame/generate",
        body: {
          prompt: "Anamorphic close-up of detective under flickering neon",
          negative_prompt: "extra limbs, text",
          aspect_ratio: "2.39:1",
          seed: 424242,
          character_ref_asset_ids: ["ref-1", "ref-2"],
          identity_weight: 0.85,
          model_preference: "flux1_schnell",
          visual_style: "custom_raw",
          subtle_film_grain: false,
          shot_id: "shot-1",
        },
      });
      expect(onStartFrameGenerated).toHaveBeenCalledWith(mockResponse);

      expect(
        screen.getByRole("heading", { name: "Start Frame Applied to Shot 01 - Alley Entry" }),
      ).toBeInTheDocument();
      const previewImg = screen.getByAltText("Generated start frame (1344 x 576)");
      expect(previewImg).toHaveAttribute("src", "/media/proj-m4/start_frames/sf_001.png");

      expect(screen.getByText("VRAM Evicted")).toBeInTheDocument();
      expect(screen.getByText("FLUX.1-schnell FP8")).toBeInTheDocument();
      expect(screen.getByText("flux1_schnell_fp8")).toBeInTheDocument();
      expect(screen.getByText("1344 x 576")).toBeInTheDocument();
      expect(screen.getByText("424242")).toBeInTheDocument();
      expect(screen.getByText("2 refs")).toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: /Use on Stage & Close/i }));
      expect(onClose).toHaveBeenCalledTimes(1);
    });

    it("surfaces structured CUDA_OOM failure in ErrorBanner with collapsible diagnostics and recovers on SDXL Turbo retry", async () => {
      const user = userEvent.setup();
      const recordedBodies: unknown[] = [];
      let callCount = 0;

      const fallbackSuccess = makeStartFrameResponse({
        model_used: "sdxl_turbo_fp16",
        tier_profile: "tier_low_8g",
        seed: 777111,
        character_ref_count: 0,
        evicted_previous_models: false,
      });

      const fetchMock = vi.fn<typeof fetch>(async (_input, init) => {
        callCount += 1;
        const body =
          typeof init?.body === "string" && init.body.length > 0
            ? (JSON.parse(init.body) as unknown)
            : undefined;
        recordedBodies.push(body);

        if (callCount === 1) {
          return jsonResponse(
            {
              error_code: "CUDA_OOM",
              message: "GPU ran out of memory while loading FLUX.1-schnell FP8.",
              primary_action: "Retry with SDXL Turbo",
              suggested_fallback: {
                model_preference: "sdxl_turbo",
                tier_override: "tier_low_8g",
              },
              diagnostic_detail:
                "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.40 GiB.",
            },
            507,
          );
        }

        return jsonResponse(fallbackSuccess, 200);
      });
      vi.stubGlobal("fetch", fetchMock);

      const onStartFrameGenerated = vi.fn<(result: StartFrameGenerateResponse) => void>();

      render(
        <StartFrameStudioModal
          open={true}
          onClose={vi.fn()}
          projectId="proj-m4"
          activeShot={makeShot()}
          activeTier="tier_mid_12g"
          defaultAspectRatio="16:9"
          characterRefs={[]}
          onUploadCharacterRef={vi.fn(async () => makeAsset())}
          onDeleteCharacterRef={vi.fn(async () => undefined)}
          onStartFrameGenerated={onStartFrameGenerated}
        />,
      );

      await user.click(screen.getByRole("button", { name: "Generate Start Frame" }));

      const alertBanner = await screen.findByRole("alert");
      expect(within(alertBanner).getByText("CUDA_OOM")).toBeInTheDocument();
      expect(
        within(alertBanner).getByText(
          "GPU ran out of memory while loading FLUX.1-schnell FP8.",
        ),
      ).toBeInTheDocument();
      expect(onStartFrameGenerated).not.toHaveBeenCalled();

      const diagToggle = within(alertBanner).getByRole("button", {
        name: "Diagnostic Details",
      });
      expect(diagToggle).toHaveAttribute("aria-expanded", "false");
      expect(
        screen.queryByText(/torch\.cuda\.OutOfMemoryError/i),
      ).not.toBeInTheDocument();

      await user.click(diagToggle);
      expect(diagToggle).toHaveAttribute("aria-expanded", "true");
      expect(
        within(alertBanner).getByText(
          /torch\.cuda\.OutOfMemoryError: CUDA out of memory\. Tried to allocate 2\.40 GiB\./i,
        ),
      ).toBeInTheDocument();

      await user.click(
        within(alertBanner).getByRole("button", {
          name: "Retry with SDXL Turbo (8 GB Safe)",
        }),
      );

      await waitFor(() => {
        expect(onStartFrameGenerated).toHaveBeenCalledTimes(1);
      });

      expect(recordedBodies).toHaveLength(2);
      expect(recordedBodies[1]).toEqual(
        expect.objectContaining({
          model_preference: "sdxl_turbo",
          tier_override: "tier_low_8g",
        }),
      );
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
      expect(screen.getByText("VRAM Retained")).toBeInTheDocument();
      expect(screen.getByText("sdxl_turbo_fp16")).toBeInTheDocument();
    });
  });

  describe("RoughCutTimeline", () => {
    it("fetches project timeline and renders ordered shots with Hero Take badges, playable count, and total duration", async () => {
      const user = userEvent.setup();
      const { calls } = setupTimelineApiMock(makePopulatedTimelineState());
      const onInspectShotInStudio = vi.fn<(shotId: string, takeId?: string | null) => void>();
      const onOpenStudio = vi.fn();
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-m4"
          projectName="Noir Chase"
          onInspectShotInStudio={onInspectShotInStudio}
          onOpenStudio={onOpenStudio}
        />,
        queryClient,
      );

      const sequenceList = await screen.findByRole("list", {
        name: "Rough-cut storyboard shot sequence",
      });

      expect(calls).toContainEqual({
        method: "GET",
        path: "/api/v1/projects/proj-m4/timeline",
        body: undefined,
      });

      expect(screen.getByText("Noir Chase")).toBeInTheDocument();
      expect(screen.getByText("3 shots")).toBeInTheDocument();
      expect(screen.getByText("2 / 3 playable clips")).toBeInTheDocument();
      expect(screen.getByText("8.0s total")).toBeInTheDocument();
      expect(screen.getByText("16:9 @ 24 fps")).toBeInTheDocument();

      const items = within(sequenceList).getAllByRole("listitem");
      expect(items).toHaveLength(3);

      const firstItem = items[0];
      const secondItem = items[1];
      const thirdItem = items[2];
      if (!firstItem || !secondItem || !thirdItem) {
        throw new Error("Expected 3 timeline shot cards");
      }

      expect(within(firstItem).getByText("#01")).toBeInTheDocument();
      expect(within(firstItem).getByText("Shot 01 - Alley Entry")).toBeInTheDocument();
      expect(within(firstItem).getByText("Hero Locked")).toBeInTheDocument();

      expect(within(secondItem).getByText("#02")).toBeInTheDocument();
      expect(within(secondItem).getByText("Shot 02 - Rooftop Leap")).toBeInTheDocument();
      expect(within(secondItem).getByText("Hero Locked")).toBeInTheDocument();

      expect(within(thirdItem).getByText("#03")).toBeInTheDocument();
      expect(within(thirdItem).getByText("Shot 03 - Neon Finale")).toBeInTheDocument();
      expect(within(thirdItem).getByText("Needs Render")).toBeInTheDocument();
      expect(
        within(thirdItem).getByLabelText("Include Shot 03 - Neon Finale in reel"),
      ).toBeDisabled();

      await user.click(within(firstItem).getByRole("button", { name: "Inspect in Studio" }));
      expect(onInspectShotInStudio).toHaveBeenCalledWith("shot-1", "take-1a");

      await user.click(within(thirdItem).getByRole("button", { name: "Open in Studio" }));
      expect(onInspectShotInStudio).toHaveBeenCalledWith("shot-3", null);
    });

    it("reorders shots via Move earlier/later buttons and calls PATCH /shots/reorder", async () => {
      const user = userEvent.setup();
      const { calls } = setupTimelineApiMock(makePopulatedTimelineState());
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-m4"
          projectName="Noir Chase"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      const sequenceList = await screen.findByRole("list", {
        name: "Rough-cut storyboard shot sequence",
      });

      const moveFirstEarlier = screen.getByRole("button", {
        name: "Move Shot 01 - Alley Entry earlier",
      });
      const moveFirstLater = screen.getByRole("button", {
        name: "Move Shot 01 - Alley Entry later",
      });
      const moveLastLater = screen.getByRole("button", {
        name: "Move Shot 03 - Neon Finale later",
      });

      expect(moveFirstEarlier).toBeDisabled();
      expect(moveFirstLater).toBeEnabled();
      expect(moveLastLater).toBeDisabled();

      await user.click(moveFirstLater);

      await waitFor(() => {
        const orderedHeadings = within(sequenceList)
          .getAllByRole("heading", { level: 3 })
          .map((heading) => heading.textContent);
        expect(orderedHeadings).toEqual([
          "Shot 02 - Rooftop Leap",
          "Shot 01 - Alley Entry",
          "Shot 03 - Neon Finale",
        ]);
      });

      expect(calls).toContainEqual({
        method: "PATCH",
        path: "/api/v1/projects/proj-m4/shots/reorder",
        body: { shot_ids: ["shot-2", "shot-1", "shot-3"] },
      });

      await user.click(
        screen.getByRole("button", { name: "Move Shot 01 - Alley Entry earlier" }),
      );

      await waitFor(() => {
        const orderedHeadings = within(sequenceList)
          .getAllByRole("heading", { level: 3 })
          .map((heading) => heading.textContent);
        expect(orderedHeadings).toEqual([
          "Shot 01 - Alley Entry",
          "Shot 02 - Rooftop Leap",
          "Shot 03 - Neon Finale",
        ]);
      });

      expect(calls).toContainEqual({
        method: "PATCH",
        path: "/api/v1/projects/proj-m4/shots/reorder",
        body: { shot_ids: ["shot-1", "shot-2", "shot-3"] },
      });
    });

    it("adjusts per-clip Trim In and Trim Out sliders with clamping preventing trimInMs >= trimOutMs and updates durations live", async () => {
      const user = userEvent.setup();
      setupTimelineApiMock(makePopulatedTimelineState());
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-m4"
          projectName="Noir Chase"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      await screen.findByRole("list", {
        name: "Rough-cut storyboard shot sequence",
      });

      const trimInSlider = screen.getByLabelText(
        "Trim In for Shot 01 - Alley Entry",
      ) as HTMLInputElement;
      const trimOutSlider = screen.getByLabelText(
        "Trim Out for Shot 01 - Alley Entry",
      ) as HTMLInputElement;

      expect(trimInSlider.value).toBe("0");
      expect(trimOutSlider.value).toBe("5000");
      expect(screen.getByText("8.0s total")).toBeInTheDocument();

      fireEvent.change(trimInSlider, { target: { value: "1000" } });
      fireEvent.change(trimOutSlider, { target: { value: "3500" } });

      expect(trimInSlider.value).toBe("1000");
      expect(trimOutSlider.value).toBe("3500");
      expect(screen.getByText("5.5s total")).toBeInTheDocument();
      expect(screen.getByText(/2 included in export \| 5\.5s trimmed duration/i)).toBeInTheDocument();

      // Attempting to push Trim Out below or equal to Trim In clamps to Trim In + 200ms.
      fireEvent.change(trimOutSlider, { target: { value: "500" } });
      expect(Number(trimInSlider.value)).toBe(1000);
      expect(Number(trimOutSlider.value)).toBe(1200);
      expect(Number(trimInSlider.value)).toBeLessThan(Number(trimOutSlider.value));
      expect(screen.getByText("3.2s total")).toBeInTheDocument();

      // Pushing Trim In past Trim Out pushes Trim Out forward by the 200ms minimum gap.
      fireEvent.change(trimInSlider, { target: { value: "2500" } });
      expect(Number(trimInSlider.value)).toBe(2500);
      expect(Number(trimOutSlider.value)).toBe(2700);
      expect(Number(trimInSlider.value)).toBeLessThan(Number(trimOutSlider.value));

      // Pushing Trim In to the end clamps at maxDurationMs - 200ms (4800ms) with Trim Out at 5000ms.
      fireEvent.change(trimInSlider, { target: { value: "5000" } });
      expect(Number(trimInSlider.value)).toBe(4800);
      expect(Number(trimOutSlider.value)).toBe(5000);
      expect(Number(trimInSlider.value)).toBeLessThan(Number(trimOutSlider.value));

      const shot1Card = trimInSlider.closest("article");
      if (!shot1Card) {
        throw new Error("Expected shot card article container");
      }
      await user.click(within(shot1Card).getByRole("button", { name: "Reset Trim" }));
      expect(trimInSlider.value).toBe("0");
      expect(trimOutSlider.value).toBe("5000");
      expect(screen.getByText("8.0s total")).toBeInTheDocument();
    });

    it("exports rough-cut reel with exact ordered trimmed clips, shows Download Reel MP4 link, and loads reel into inline video preview", async () => {
      const user = userEvent.setup();
      const { calls } = setupTimelineApiMock(makePopulatedTimelineState());
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-m4"
          projectName="Noir Chase"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={vi.fn()}
        />,
        queryClient,
      );

      await screen.findByRole("list", {
        name: "Rough-cut storyboard shot sequence",
      });

      const titleInput = screen.getByLabelText("Reel Title");
      await user.clear(titleInput);
      await user.type(titleInput, "Director Cut 01");
      await user.selectOptions(screen.getByLabelText("Target FPS"), "30");

      const mixAudioCheckbox = screen.getByRole("checkbox", {
        name: "Mix real clip audio (auto-pad silent cuts)",
      }) as HTMLInputElement;
      expect(mixAudioCheckbox.checked).toBe(true);

      fireEvent.change(screen.getByLabelText("Trim In for Shot 01 - Alley Entry"), {
        target: { value: "500" },
      });
      fireEvent.change(screen.getByLabelText("Trim Out for Shot 01 - Alley Entry"), {
        target: { value: "4200" },
      });
      fireEvent.change(screen.getByLabelText("Trim In for Shot 02 - Rooftop Leap"), {
        target: { value: "200" },
      });
      fireEvent.change(screen.getByLabelText("Trim Out for Shot 02 - Rooftop Leap"), {
        target: { value: "2800" },
      });

      expect(screen.getByText("6.3s total")).toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: "Export Rough-Cut Reel" }));

      const statusBanner = await screen.findByRole("status");
      expect(statusBanner).toHaveTextContent(
        "Rough-cut reel exported and loaded into preview",
      );
      expect(within(statusBanner).getByText("6.3s")).toBeInTheDocument();
      expect(within(statusBanner).getByText("1280 x 720")).toBeInTheDocument();
      expect(within(statusBanner).getByText("30 fps")).toBeInTheDocument();
      expect(within(statusBanner).getByText("2 clips")).toBeInTheDocument();
      expect(within(statusBanner).getByText("Real Audio Mix")).toBeInTheDocument();

      const downloadLink = within(statusBanner).getByRole("link", {
        name: "Download Reel MP4",
      });
      expect(downloadLink).toHaveAttribute(
        "href",
        "/media/proj-m4/exports/Director_Cut_01.mp4",
      );
      expect(downloadLink).toHaveAttribute("download", "Director_Cut_01.mp4");

      const exportCall = calls.find(
        (call) =>
          call.method === "POST" &&
          call.path === "/api/v1/projects/proj-m4/timeline/export",
      );
      expect(exportCall).toEqual({
        method: "POST",
        path: "/api/v1/projects/proj-m4/timeline/export",
        body: {
          clips: [
            {
              shot_id: "shot-1",
              take_id: "take-1a",
              trim_in_ms: 500,
              trim_out_ms: 4200,
            },
            {
              shot_id: "shot-2",
              take_id: "take-2a",
              trim_in_ms: 200,
              trim_out_ms: 2800,
            },
          ],
          title: "Director Cut 01",
          fps: 30,
          include_audio_track: true,
          preserve_clip_audio: true,
          audio_crossfade_ms: 150,
          normalize_loudness: true,
        },
      });

      const previewVideo = document.querySelector("video");
      expect(previewVideo).not.toBeNull();
      expect(previewVideo).toHaveAttribute(
        "src",
        "/media/proj-m4/exports/Director_Cut_01.mp4",
      );
      expect(previewVideo).toHaveAttribute("controls");
      expect(screen.getByText("Exported Reel")).toBeInTheDocument();

      // Wait for invalidated timeline refetch to populate the exported reels history list.
      const exportsList = await screen.findByRole("list", {
        name: "Exported rough-cut reels",
      });
      expect(within(exportsList).getByText("Director_Cut_01.mp4")).toBeInTheDocument();
      expect(within(exportsList).getByText("Playing in Preview")).toBeInTheDocument();
    });

    it("renders empty state when project has zero shots and invokes onOpenStudio on Open Studio click", async () => {
      const user = userEvent.setup();
      setupTimelineApiMock({
        project_id: "proj-empty",
        default_aspect_ratio: "16:9",
        default_fps: 24,
        shots: [],
        exports: [],
      });
      const onOpenStudio = vi.fn();
      const queryClient = createTestQueryClient();

      renderWithQueryClient(
        <RoughCutTimeline
          projectId="proj-empty"
          projectName="Empty Project"
          onInspectShotInStudio={vi.fn()}
          onOpenStudio={onOpenStudio}
        />,
        queryClient,
      );

      expect(await screen.findByText("No shots in project timeline")).toBeInTheDocument();
      expect(screen.getByText("0 shots")).toBeInTheDocument();
      expect(screen.getByText("0 / 0 playable clips")).toBeInTheDocument();
      expect(
        screen.getByRole("button", { name: "Export Rough-Cut Reel" }),
      ).toBeDisabled();

      await user.click(screen.getByRole("button", { name: "Open Studio" }));
      expect(onOpenStudio).toHaveBeenCalledTimes(1);
    });
  });

  describe("studioFeaturesClient", () => {
    it("generateStartFrame decodes valid payload and wraps structured 5xx errors in RigSlateApiError", async () => {
      const expectedResponse = makeStartFrameResponse();
      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse(expectedResponse, 200))
        .mockResolvedValueOnce(
          jsonResponse(
            {
              error_code: "CUDA_OOM",
              message: "Insufficient VRAM to execute start-frame workflow.",
              primary_action: "Switch to SDXL Turbo",
              suggested_fallback: { model_preference: "sdxl_turbo" },
              diagnostic_detail: "CUDA OOM allocating 2048 MiB",
            },
            507,
          ),
        )
        .mockResolvedValueOnce(jsonResponse({ invalid: true }, 200));

      vi.stubGlobal("fetch", fetchMock);

      const result = await generateStartFrame("proj/alpha", {
        prompt: "Rainy neon street",
        aspect_ratio: "16:9",
        character_ref_asset_ids: ["ref-1"],
        identity_weight: 0.8,
        model_preference: "flux1_schnell",
        shot_id: "shot-1",
      });
      expect(result).toEqual(expectedResponse);
      expect(fetchMock).toHaveBeenNthCalledWith(
        1,
        "/api/v1/projects/proj%2Falpha/start-frame/generate",
        expect.objectContaining({ method: "POST" }),
      );

      let caughtOom: unknown;
      try {
        await generateStartFrame("proj-m4", { prompt: "Rainy neon street" });
      } catch (error) {
        caughtOom = error;
      }
      expect(caughtOom).toBeInstanceOf(RigSlateApiError);
      if (caughtOom instanceof RigSlateApiError) {
        expect(caughtOom.status).toBe(507);
        expect(caughtOom.errorCode).toBe("CUDA_OOM");
        expect(caughtOom.message).toBe(
          "Insufficient VRAM to execute start-frame workflow.",
        );
        expect(caughtOom.primaryAction).toBe("Switch to SDXL Turbo");
        expect(caughtOom.suggestedFallback).toEqual({
          model_preference: "sdxl_turbo",
        });
        expect(caughtOom.diagnosticDetail).toBe("CUDA OOM allocating 2048 MiB");
      }

      await expect(
        generateStartFrame("proj-m4", { prompt: "Rainy neon street" }),
      ).rejects.toMatchObject({
        name: "RigSlateApiError",
        status: 502,
        errorCode: "INVALID_RESPONSE",
      });
    });

    it("deleteProjectAsset handles 204 deletion and wraps structured 404/409 errors in RigSlateApiError", async () => {
      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(new Response(null, { status: 204 }))
        .mockResolvedValueOnce(
          jsonResponse(
            {
              error_code: "ASSET_IN_USE",
              message: "Asset is currently referenced by an active shot.",
              primary_action: "Unbind Asset First",
            },
            409,
          ),
        );

      vi.stubGlobal("fetch", fetchMock);

      await expect(deleteProjectAsset("proj-m4", "ref 1")).resolves.toBeUndefined();
      expect(fetchMock).toHaveBeenNthCalledWith(
        1,
        "/api/v1/projects/proj-m4/assets/ref%201",
        expect.objectContaining({ method: "DELETE" }),
      );

      let caughtConflict: unknown;
      try {
        await deleteProjectAsset("proj-m4", "ref-1");
      } catch (error) {
        caughtConflict = error;
      }
      expect(caughtConflict).toBeInstanceOf(RigSlateApiError);
      if (caughtConflict instanceof RigSlateApiError) {
        expect(caughtConflict.status).toBe(409);
        expect(caughtConflict.errorCode).toBe("ASSET_IN_USE");
        expect(caughtConflict.message).toBe(
          "Asset is currently referenced by an active shot.",
        );
        expect(caughtConflict.primaryAction).toBe("Unbind Asset First");
      }
    });

    it("getProjectTimeline decodes TimelineState and wraps 404 and network errors in RigSlateApiError", async () => {
      const fixtureTimeline = makePopulatedTimelineState();
      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse(fixtureTimeline, 200))
        .mockResolvedValueOnce(
          jsonResponse(
            {
              detail: {
                error_code: "PROJECT_NOT_FOUND",
                message: "Project missing-proj was not found.",
                primary_action: "Select Another Project",
              },
            },
            404,
          ),
        )
        .mockRejectedValueOnce(new TypeError("Failed to fetch"));

      vi.stubGlobal("fetch", fetchMock);

      const timeline = await getProjectTimeline("proj-m4");
      expect(timeline).toEqual(fixtureTimeline);
      expect(fetchMock).toHaveBeenNthCalledWith(
        1,
        "/api/v1/projects/proj-m4/timeline",
        expect.objectContaining({ method: "GET" }),
      );

      await expect(getProjectTimeline("missing-proj")).rejects.toMatchObject({
        name: "RigSlateApiError",
        status: 404,
        errorCode: "PROJECT_NOT_FOUND",
        message: "Project missing-proj was not found.",
        primaryAction: "Select Another Project",
      });

      await expect(getProjectTimeline("proj-m4")).rejects.toMatchObject({
        name: "RigSlateApiError",
        status: 0,
        errorCode: "SERVER_UNREACHABLE",
      });
    });

    it("reorderProjectShots decodes array or enveloped shot lists and wraps 422 validation errors in RigSlateApiError", async () => {
      const shot1 = makeShot({ id: "shot-1", sort_order: 0 });
      const shot2 = makeShot({ id: "shot-2", sort_order: 1, title: "Shot 02" });
      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse([shot2, shot1], 200))
        .mockResolvedValueOnce(jsonResponse({ shots: [shot1, shot2] }, 200))
        .mockResolvedValueOnce(
          jsonResponse(
            {
              detail: [{ msg: "shot_ids must include every shot in the project" }],
            },
            422,
          ),
        );

      vi.stubGlobal("fetch", fetchMock);

      const reorderedDirect = await reorderProjectShots("proj-m4", ["shot-2", "shot-1"]);
      expect(reorderedDirect.map((s) => s.id)).toEqual(["shot-2", "shot-1"]);
      expect(fetchMock).toHaveBeenNthCalledWith(
        1,
        "/api/v1/projects/proj-m4/shots/reorder",
        expect.objectContaining({
          method: "PATCH",
          body: JSON.stringify({ shot_ids: ["shot-2", "shot-1"] }),
        }),
      );

      const reorderedWrapped = await reorderProjectShots("proj-m4", ["shot-1", "shot-2"]);
      expect(reorderedWrapped.map((s) => s.id)).toEqual(["shot-1", "shot-2"]);

      let caughtValidation: unknown;
      try {
        await reorderProjectShots("proj-m4", ["shot-1"]);
      } catch (error) {
        caughtValidation = error;
      }
      expect(caughtValidation).toBeInstanceOf(RigSlateApiError);
      if (caughtValidation instanceof RigSlateApiError) {
        expect(caughtValidation.status).toBe(422);
        expect(caughtValidation.errorCode).toBe("VALIDATION_ERROR");
        expect(caughtValidation.message).toBe(
          "shot_ids must include every shot in the project",
        );
        expect(caughtValidation.primaryAction).toBe("Check Input Values");
      }
    });

    it("exportTimelineReel decodes TimelineExportResponse and wraps 500 FFmpeg errors in RigSlateApiError", async () => {
      const exportResponse: TimelineExportResponse = {
        asset: makeAsset({
          id: "export-9",
          kind: "timeline_export",
          rel_path: "exports/final_cut.mp4",
          width: 1280,
          height: 720,
          duration_ms: 7200,
          fps: 24,
          file_size_bytes: 2_800_000,
          media_url: "/media/proj-m4/exports/final_cut.mp4",
        }),
        clip_count: 2,
        total_duration_ms: 7200,
        width: 1280,
        height: 720,
        fps: 24,
        has_audio: true,
        download_url: "/media/proj-m4/exports/final_cut.mp4",
      };

      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(jsonResponse(exportResponse, 201))
        .mockResolvedValueOnce(
          jsonResponse(
            {
              error_code: "FFMPEG_EXPORT_FAILED",
              message: "FFmpeg failed to concatenate timeline clips.",
              primary_action: "Inspect FFmpeg Logs",
              diagnostic_detail: "ffmpeg exited with code 1: invalid trim interval",
            },
            500,
          ),
        );

      vi.stubGlobal("fetch", fetchMock);

      const requestPayload: TimelineExportRequest = {
        clips: [
          { shot_id: "shot-1", take_id: "take-1a", trim_in_ms: 0, trim_out_ms: 4200 },
          { shot_id: "shot-2", take_id: "take-2a", trim_in_ms: 0, trim_out_ms: 3000 },
        ],
        title: "final_cut",
        fps: 24,
        include_audio_track: true,
      };

      const exported = await exportTimelineReel("proj-m4", requestPayload);
      expect(exported).toEqual(exportResponse);
      expect(fetchMock).toHaveBeenNthCalledWith(
        1,
        "/api/v1/projects/proj-m4/timeline/export",
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify(requestPayload),
        }),
      );

      let caughtExportError: unknown;
      try {
        await exportTimelineReel("proj-m4", requestPayload);
      } catch (error) {
        caughtExportError = error;
      }
      expect(caughtExportError).toBeInstanceOf(RigSlateApiError);
      if (caughtExportError instanceof RigSlateApiError) {
        expect(caughtExportError.status).toBe(500);
        expect(caughtExportError.errorCode).toBe("FFMPEG_EXPORT_FAILED");
        expect(caughtExportError.message).toBe(
          "FFmpeg failed to concatenate timeline clips.",
        );
        expect(caughtExportError.primaryAction).toBe("Inspect FFmpeg Logs");
        expect(caughtExportError.diagnosticDetail).toBe(
          "ffmpeg exited with code 1: invalid trim interval",
        );
      }
    });
  });
});
