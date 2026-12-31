import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { RigSlateApiError, renderShot, updateShot } from "../api/client";
import { ShotInspector } from "../components/inspector/ShotInspector";
import type {
  CameraPreset,
  HardwareTierId,
  Shot,
  ShotParams,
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
    output_resolution: null,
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
    id: "shot-c5-1",
    project_id: "proj-c5",
    title: "Shot 01 - Harbour Crane Reveal",
    sort_order: 0,
    start_frame_asset_id: "asset-sf-c5-1",
    hero_take_id: null,
    prompt: "Slow coastal fog drifting across moored steel hull at dawn",
    negative_prompt: "",
    preset_id: "dolly_push_in",
    params: makeShotParams(),
    created_at: "2026-04-02T10:00:00Z",
    updated_at: "2026-04-02T10:00:00Z",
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

function makeTake(overrides: Partial<Take> = {}): Take {
  return {
    id: "take-c5-1",
    shot_id: "shot-c5-1",
    project_id: "proj-c5",
    asset_id: "asset-take-c5-1",
    media_url: "/media/proj-c5/takes/take-c5-1.mp4",
    thumbnail_rel_path: "takes/take-c5-1.jpg",
    thumbnail_url: "/media/proj-c5/takes/take-c5-1.jpg",
    status: "queued",
    tier_profile: "tier_std_16g",
    engine_id: "comfyui",
    seed: 102938,
    workflow_hash: "b".repeat(64),
    resolved_params: {
      output_resolution: "1080p",
      upscale_engine: "seedvr2_3b",
    },
    error_code: null,
    error_message: null,
    suggested_fallback: null,
    peak_vram_mb: null,
    render_duration_ms: null,
    has_audio: false,
    audio_mean_volume_db: null,
    chain_group_id: null,
    chain_index: 0,
    created_at: "2026-04-02T10:05:00Z",
    started_at: null,
    completed_at: null,
    ...overrides,
  };
}

interface ShotInspectorHarnessProps {
  initialParams?: Partial<ShotParams>;
  activeTierId?: HardwareTierId;
  presetId?: string;
  presetName?: string;
  onParamsPatch: (patch: Partial<ShotParams>) => void;
}

function ShotInspectorHarness({
  initialParams,
  activeTierId = "tier_std_16g",
  presetId = "dolly_push_in",
  presetName = "Dolly Push-In",
  onParamsPatch,
}: ShotInspectorHarnessProps) {
  const [params, setParams] = useState<ShotParams>(() =>
    makeShotParams(initialParams),
  );
  const [prompt, setPrompt] = useState(
    "Slow coastal fog drifting across moored steel hull at dawn",
  );
  const [negativePrompt, setNegativePrompt] = useState("");
  const [seedLocked, setSeedLocked] = useState(false);

  return (
    <ShotInspector
      shot={makeShot({ preset_id: presetId, params })}
      preset={makePreset({ id: presetId, name: presetName })}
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

describe("Cycle 5 SeedVR2 Upscaling, Output Resolution, and LTX-2.3 Camera LoRA Suite", () => {
  let consoleErrorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    consoleErrorSpy = vi.spyOn(console, "error");
  });

  afterEach(() => {
    try {
      cleanup();
      expect(consoleErrorSpy).not.toHaveBeenCalled();
    } finally {
      consoleErrorSpy.mockRestore();
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
    }
  });

  describe("ShotInspector Output Resolution and SeedVR2 Upscaler Controls", () => {
    it("renders Native, 480p, 720p, 1080p, and 2K resolution options", () => {
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

      render(
        <ShotInspectorHarness
          activeTierId="tier_std_16g"
          onParamsPatch={onParamsPatch}
        />,
      );

      const group = screen.getByTestId("inspector-output-resolution-group");
      expect(group).toHaveAttribute("role", "group");

      const buttons = within(group).getAllByRole("button");
      expect(buttons.map((button) => button.textContent)).toEqual([
        "Native",
        "480p",
        "720p",
        "1080p",
        "2K",
      ]);

      expect(screen.getByTestId("inspector-resolution-native")).toHaveAttribute(
        "aria-pressed",
        "true",
      );
      expect(
        screen.queryByTestId("inspector-upscale-engine-select"),
      ).not.toBeInTheDocument();
    });

    it.each<HardwareTierId>(["tier_mid_12g", "tier_low_8g"])(
      "caps 2K on %s, enforces SeedVR2 3B below 16 GB, and updates render summary to 1080p",
      async (tierId) => {
        const user = userEvent.setup();
        const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

        render(
          <ShotInspectorHarness
            activeTierId={tierId}
            onParamsPatch={onParamsPatch}
          />,
        );

        const twoKButton = screen.getByTestId("inspector-resolution-2k");
        expect(twoKButton).toBeDisabled();
        expect(twoKButton).toHaveAttribute(
          "title",
          "2K requires 16 GB+ VRAM tier or Remote/Colab GPU",
        );

        const capNote = screen.getByTestId("inspector-resolution-2k-cap-note");
        expect(capNote).toHaveTextContent(
          "2K requires 16 GB+ VRAM tier or Remote/Colab GPU",
        );

        const summary = screen.getByLabelText("Output summary");
        expect(summary).toHaveTextContent("480p");

        await user.click(screen.getByTestId("inspector-resolution-1080p"));
        expect(onParamsPatch).toHaveBeenLastCalledWith({
          output_resolution: "1080p",
        });

        expect(screen.getByTestId("inspector-resolution-1080p")).toHaveAttribute(
          "aria-pressed",
          "true",
        );
        expect(screen.getByTestId("inspector-resolution-guidance")).toHaveTextContent(
          /SeedVR2 3B temporal video upscale/i,
        );

        const upscalerSelect = screen.getByTestId(
          "inspector-upscale-engine-select",
        ) as HTMLSelectElement;
        expect(upscalerSelect.value).toBe("seedvr2_3b");

        const seedvr3bOption = within(upscalerSelect).getByRole("option", {
          name: "SeedVR2 3B FP8",
        }) as HTMLOptionElement;
        const seedvr7bOption = within(upscalerSelect).getByRole("option", {
          name: "SeedVR2 7B Sharp FP8",
        }) as HTMLOptionElement;
        const realesrganOption = within(upscalerSelect).getByRole("option", {
          name: "Real-ESRGAN x4plus",
        }) as HTMLOptionElement;

        expect(seedvr3bOption.disabled).toBe(false);
        expect(seedvr7bOption.disabled).toBe(true);
        expect(realesrganOption.disabled).toBe(false);

        expect(summary).toHaveTextContent("1080p");

        await user.selectOptions(upscalerSelect, "realesrgan");
        expect(onParamsPatch).toHaveBeenLastCalledWith({
          upscale_engine: "realesrgan",
        });

        await user.click(screen.getByTestId("inspector-resolution-native"));
        expect(onParamsPatch).toHaveBeenLastCalledWith({
          output_resolution: null,
        });
        expect(
          screen.queryByTestId("inspector-upscale-engine-select"),
        ).not.toBeInTheDocument();
        expect(summary).toHaveTextContent("480p");
      },
    );

    it("downgrades an inherited seedvr2_7b selection to seedvr2_3b when choosing 1080p on tier_mid_12g", async () => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

      render(
        <ShotInspectorHarness
          activeTierId="tier_mid_12g"
          initialParams={{ upscale_engine: "seedvr2_7b" }}
          onParamsPatch={onParamsPatch}
        />,
      );

      await user.click(screen.getByTestId("inspector-resolution-1080p"));
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        output_resolution: "1080p",
        upscale_engine: "seedvr2_3b",
      });

      const upscalerSelect = screen.getByTestId(
        "inspector-upscale-engine-select",
      ) as HTMLSelectElement;
      expect(upscalerSelect.value).toBe("seedvr2_3b");
    });

    it.each<{ tierId: HardwareTierId; initialSummaryRes: string }>([
      { tierId: "tier_pro_24g", initialSummaryRes: "720p+" },
      { tierId: "tier_std_16g", initialSummaryRes: "720p" },
    ])(
      "enables 2K and SeedVR2 7B Sharp FP8 on $tierId and updates render summary to 2K",
      async ({ tierId, initialSummaryRes }) => {
        const user = userEvent.setup();
        const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

        render(
          <ShotInspectorHarness
            activeTierId={tierId}
            onParamsPatch={onParamsPatch}
          />,
        );

        expect(
          screen.queryByTestId("inspector-resolution-2k-cap-note"),
        ).not.toBeInTheDocument();

        const twoKButton = screen.getByTestId("inspector-resolution-2k");
        expect(twoKButton).toBeEnabled();

        const summary = screen.getByLabelText("Output summary");
        expect(summary).toHaveTextContent(initialSummaryRes);

        await user.click(twoKButton);
        expect(onParamsPatch).toHaveBeenLastCalledWith({
          output_resolution: "2k",
        });

        expect(twoKButton).toHaveAttribute("aria-pressed", "true");
        expect(screen.getByTestId("inspector-resolution-guidance")).toHaveTextContent(
          /SeedVR2 7B Sharp 2560x1440 upscale/i,
        );
        expect(summary).toHaveTextContent("2K");

        const upscalerSelect = screen.getByTestId(
          "inspector-upscale-engine-select",
        ) as HTMLSelectElement;
        expect(upscalerSelect.value).toBe("seedvr2_7b");

        const seedvr7bOption = within(upscalerSelect).getByRole("option", {
          name: "SeedVR2 7B Sharp FP8",
        }) as HTMLOptionElement;
        expect(seedvr7bOption.disabled).toBe(false);

        await user.selectOptions(upscalerSelect, "seedvr2_3b");
        expect(onParamsPatch).toHaveBeenLastCalledWith({
          upscale_engine: "seedvr2_3b",
        });

        await user.selectOptions(upscalerSelect, "seedvr2_7b");
        expect(onParamsPatch).toHaveBeenLastCalledWith({
          upscale_engine: "seedvr2_7b",
        });
        expect(upscalerSelect.value).toBe("seedvr2_7b");

        await user.click(screen.getByTestId("inspector-resolution-720p"));
        expect(onParamsPatch).toHaveBeenLastCalledWith({
          output_resolution: "720p",
        });
        expect(
          screen.queryByTestId("inspector-upscale-engine-select"),
        ).not.toBeInTheDocument();
        expect(summary).toHaveTextContent("720p");
      },
    );
  });

  describe("ShotInspector LTX-2.3 Camera Control LoRA Badge", () => {
    it.each<{ presetId: string; presetName: string; expectedBadge: string }>([
      {
        presetId: "dolly_push_in",
        presetName: "Dolly Push-In",
        expectedBadge: "LTX-2.3 Camera LoRA: Zoom In",
      },
      {
        presetId: "truck_left",
        presetName: "Truck Left",
        expectedBadge: "LTX-2.3 Camera LoRA: Pan Left",
      },
      {
        presetId: "arc_orbit_left",
        presetName: "Arc Orbit Left",
        expectedBadge: "LTX-2.3 Camera LoRA: Pan Left",
      },
      {
        presetId: "crane_up_reveal",
        presetName: "Crane Up Reveal",
        expectedBadge: "LTX-2.3 Camera LoRA: Tilt Up",
      },
      {
        presetId: "handheld_doc",
        presetName: "Handheld Documentary",
        expectedBadge: "LTX-2.3 Camera: Prompt-Guided",
      },
      {
        presetId: "static_lock",
        presetName: "Static Lock-Off",
        expectedBadge: "LTX-2.3 Camera: Prompt-Guided",
      },
    ])(
      "displays $expectedBadge for preset $presetId when engine_backend is ltx_i2v",
      ({ presetId, presetName, expectedBadge }) => {
        render(
          <ShotInspectorHarness
            presetId={presetId}
            presetName={presetName}
            initialParams={{ engine_backend: "ltx_i2v" }}
            onParamsPatch={vi.fn()}
          />,
        );

        const badge = screen.getByTestId("inspector-ltx-camera-lora-badge");
        expect(badge).toHaveTextContent(expectedBadge);
      },
    );

    it("hides the LTX-2.3 Camera LoRA badge on wan22_i2v and toggles visibility when switching backend", async () => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

      render(
        <ShotInspectorHarness
          presetId="dolly_push_in"
          presetName="Dolly Push-In"
          initialParams={{ engine_backend: "wan22_i2v" }}
          onParamsPatch={onParamsPatch}
        />,
      );

      expect(
        screen.queryByTestId("inspector-ltx-camera-lora-badge"),
      ).not.toBeInTheDocument();

      const backendSelect = screen.getByLabelText("Inference Engine Backend");
      await user.selectOptions(backendSelect, "ltx_i2v");

      expect(screen.getByTestId("inspector-ltx-camera-lora-badge")).toHaveTextContent(
        "LTX-2.3 Camera LoRA: Zoom In",
      );

      await user.selectOptions(backendSelect, "wan22_i2v");
      expect(
        screen.queryByTestId("inspector-ltx-camera-lora-badge"),
      ).not.toBeInTheDocument();
    });
  });

  describe("API Client output_resolution and upscale_engine Serialization and Decoding", () => {
    it("serializes and decodes output_resolution and upscale_engine cleanly in updateShot and renderShot", async () => {
      const recordedCalls: RecordedHttpCall[] = [];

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

        if (method === "PATCH" && url.pathname === "/api/v1/shots/shot-c5-1") {
          const patchBody = body as { params?: Partial<ShotParams> };
          return jsonResponse(
            makeShot({
              params: makeShotParams({
                output_resolution: patchBody.params?.output_resolution ?? null,
                upscale_engine: patchBody.params?.upscale_engine,
              }),
            }),
            200,
          );
        }

        if (
          method === "POST" &&
          url.pathname === "/api/v1/shots/shot-c5-1/render"
        ) {
          const renderBody = body as { params_override?: Partial<ShotParams> };
          return jsonResponse(
            makeTake({
              resolved_params: {
                output_resolution:
                  renderBody.params_override?.output_resolution ?? null,
                upscale_engine:
                  renderBody.params_override?.upscale_engine ?? "seedvr2_3b",
              },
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

      const updatedShot = await updateShot("shot-c5-1", {
        params: {
          output_resolution: "1080p",
          upscale_engine: "seedvr2_3b",
        },
      });

      expect(recordedCalls[0]).toEqual({
        method: "PATCH",
        path: "/api/v1/shots/shot-c5-1",
        body: {
          params: {
            output_resolution: "1080p",
            upscale_engine: "seedvr2_3b",
          },
        },
      });
      expect(updatedShot.params.output_resolution).toBe("1080p");
      expect(updatedShot.params.upscale_engine).toBe("seedvr2_3b");

      const resetShot = await updateShot("shot-c5-1", {
        params: {
          output_resolution: null,
          upscale_engine: undefined,
        },
      });

      expect(recordedCalls[1]).toEqual({
        method: "PATCH",
        path: "/api/v1/shots/shot-c5-1",
        body: {
          params: {
            output_resolution: null,
          },
        },
      });
      expect(resetShot.params.output_resolution).toBeNull();
      expect(resetShot.params.upscale_engine).toBeUndefined();

      const renderedTake1080p = await renderShot("shot-c5-1", {
        params_override: {
          output_resolution: "1080p",
          upscale_engine: "seedvr2_3b",
        },
      });

      expect(recordedCalls[2]).toEqual({
        method: "POST",
        path: "/api/v1/shots/shot-c5-1/render",
        body: {
          params_override: {
            output_resolution: "1080p",
            upscale_engine: "seedvr2_3b",
          },
        },
      });
      expect(renderedTake1080p.resolved_params).toEqual({
        output_resolution: "1080p",
        upscale_engine: "seedvr2_3b",
      });

      const renderedTake2k = await renderShot("shot-c5-1", {
        params_override: {
          output_resolution: "2k",
          upscale_engine: "seedvr2_7b",
        },
      });

      expect(recordedCalls[3]).toEqual({
        method: "POST",
        path: "/api/v1/shots/shot-c5-1/render",
        body: {
          params_override: {
            output_resolution: "2k",
            upscale_engine: "seedvr2_7b",
          },
        },
      });
      expect(renderedTake2k.resolved_params).toEqual({
        output_resolution: "2k",
        upscale_engine: "seedvr2_7b",
      });
    });

    it("rejects invalid output_resolution or upscale_engine values during response decoding", async () => {
      const fetchMock = vi.fn<typeof fetch>()
        .mockResolvedValueOnce(
          jsonResponse(
            {
              ...makeShot(),
              params: {
                ...makeShotParams(),
                output_resolution: "8k",
              },
            },
            200,
          ),
        )
        .mockResolvedValueOnce(
          jsonResponse(
            {
              ...makeShot(),
              params: {
                ...makeShotParams(),
                output_resolution: "1080p",
                upscale_engine: "invalid_engine",
              },
            },
            200,
          ),
        );
      vi.stubGlobal("fetch", fetchMock);

      await expect(
        updateShot("shot-c5-1", { params: { output_resolution: "1080p" } }),
      ).rejects.toSatisfy(
        (error: unknown) =>
          error instanceof RigSlateApiError &&
          error.errorCode === "INVALID_RESPONSE",
      );

      await expect(
        updateShot("shot-c5-1", { params: { upscale_engine: "seedvr2_3b" } }),
      ).rejects.toSatisfy(
        (error: unknown) =>
          error instanceof RigSlateApiError &&
          error.errorCode === "INVALID_RESPONSE",
      );
    });
  });
});
