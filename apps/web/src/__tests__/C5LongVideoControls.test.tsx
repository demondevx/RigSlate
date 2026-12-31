import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ShotInspector } from "../components/inspector/ShotInspector";
import type {
  CameraPreset,
  HardwareTierId,
  Shot,
  ShotParams,
} from "../types/api";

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
    id: "shot-c5-long-1",
    project_id: "proj-c5-long",
    title: "Shot 01 - Continuous Corridor Track",
    sort_order: 0,
    start_frame_asset_id: "asset-sf-c5-long-1",
    hero_take_id: null,
    prompt: "Steady dolly push down a rain-lit station platform at night",
    negative_prompt: "",
    preset_id: "dolly_push_in",
    params: makeShotParams(),
    created_at: "2026-04-05T10:00:00Z",
    updated_at: "2026-04-05T10:00:00Z",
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
      download_url:
        "https://huggingface.co/example/wan_cam_dolly_in_v1.safetensors",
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

interface ShotInspectorHarnessProps {
  initialParams?: Partial<ShotParams>;
  activeTierId?: HardwareTierId;
  onParamsPatch: (patch: Partial<ShotParams>) => void;
}

function ShotInspectorHarness({
  initialParams,
  activeTierId = "tier_std_16g",
  onParamsPatch,
}: ShotInspectorHarnessProps) {
  const [params, setParams] = useState<ShotParams>(() =>
    makeShotParams(initialParams),
  );
  const [prompt, setPrompt] = useState(
    "Steady dolly push down a rain-lit station platform at night",
  );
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

describe("Cycle 5 Long-Video Auto-Extend Controls", () => {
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

  it("renders all 6 Auto-Extend Sequence buttons (1x, 2x, 3x, 6x, 12x, 36x) inside inspector-auto-extend-group", () => {
    const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

    render(
      <ShotInspectorHarness
        initialParams={{ duration_sec: 5, auto_extend_count: 0 }}
        onParamsPatch={onParamsPatch}
      />,
    );

    const group = screen.getByTestId("inspector-auto-extend-group");
    expect(group).toHaveAttribute("role", "group");
    expect(group).toHaveAttribute("aria-label", "Auto-extend sequence length");

    const buttons = within(group).getAllByRole("button");
    expect(buttons).toHaveLength(6);
    expect(buttons.map((button) => button.textContent)).toEqual([
      "1x",
      "2x",
      "3x",
      "6x",
      "12x (1 min)",
      "36x (3 min)",
    ]);

    const expectedTestIds = [
      "inspector-auto-extend-1x",
      "inspector-auto-extend-2x",
      "inspector-auto-extend-3x",
      "inspector-auto-extend-6x",
      "inspector-auto-extend-12x",
      "inspector-auto-extend-36x",
    ];
    for (const testId of expectedTestIds) {
      const btn = within(group).getByTestId(testId);
      expect(btn).toBeEnabled();
      expect(btn).toHaveAttribute(
        "aria-pressed",
        testId === "inspector-auto-extend-1x" ? "true" : "false",
      );
    }

    expect(screen.getByTestId("inspector-auto-extend-summary")).toHaveTextContent(
      "Single clip",
    );
    expect(
      screen.queryByTestId("inspector-drift-guard-note"),
    ).not.toBeInTheDocument();
  });

  it("emits auto_extend_count: 11 when clicking 12x, updates summary to ~1m 00s chained at 5s, and renders drift guard note", async () => {
    const user = userEvent.setup();
    const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

    render(
      <ShotInspectorHarness
        initialParams={{ duration_sec: 5, auto_extend_count: 0 }}
        onParamsPatch={onParamsPatch}
      />,
    );

    const group = screen.getByTestId("inspector-auto-extend-group");
    const button12x = within(group).getByTestId("inspector-auto-extend-12x");

    await user.click(button12x);

    expect(onParamsPatch).toHaveBeenCalledTimes(1);
    expect(onParamsPatch).toHaveBeenLastCalledWith({ auto_extend_count: 11 });
    expect(button12x).toHaveAttribute("aria-pressed", "true");
    expect(
      within(group).getByTestId("inspector-auto-extend-1x"),
    ).toHaveAttribute("aria-pressed", "false");

    expect(screen.getByTestId("inspector-auto-extend-summary")).toHaveTextContent(
      "~1m 00s chained",
    );

    const driftNote = screen.getByTestId("inspector-drift-guard-note");
    expect(driftNote).toHaveTextContent(/CIELAB color drift control/i);
    expect(driftNote).toHaveTextContent(/crash-resume checkpointing/i);

    expect(screen.getByLabelText("Output summary")).toHaveTextContent("12x");
  });

  it("emits auto_extend_count: 35 when clicking 36x, formats summary for 5s and 3s durations, and renders drift guard note", async () => {
    const user = userEvent.setup();
    const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

    render(
      <ShotInspectorHarness
        initialParams={{ duration_sec: 5, auto_extend_count: 0 }}
        onParamsPatch={onParamsPatch}
      />,
    );

    const group = screen.getByTestId("inspector-auto-extend-group");
    const button36x = within(group).getByTestId("inspector-auto-extend-36x");

    await user.click(button36x);

    expect(onParamsPatch).toHaveBeenLastCalledWith({ auto_extend_count: 35 });
    expect(button36x).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("inspector-auto-extend-summary")).toHaveTextContent(
      "~3m 00s chained",
    );

    const driftNote = screen.getByTestId("inspector-drift-guard-note");
    expect(driftNote).toHaveTextContent(/CIELAB color drift control/i);
    expect(driftNote).toHaveTextContent(/crash-resume checkpointing/i);
    expect(screen.getByLabelText("Output summary")).toHaveTextContent("36x");

    const durationGroup = screen.getByRole("group", { name: "Duration" });
    await user.click(within(durationGroup).getByRole("button", { name: "3s" }));

    expect(onParamsPatch).toHaveBeenLastCalledWith({ duration_sec: 3 });
    expect(screen.getByTestId("inspector-auto-extend-summary")).toHaveTextContent(
      "~1m 48s chained",
    );
    expect(screen.getByTestId("inspector-drift-guard-note")).toBeInTheDocument();
  });

  it("emits auto_extend_count: 35 and displays ~1m 48s chained when clicking 36x starting at 3s duration", async () => {
    const user = userEvent.setup();
    const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

    render(
      <ShotInspectorHarness
        initialParams={{ duration_sec: 3, auto_extend_count: 0 }}
        onParamsPatch={onParamsPatch}
      />,
    );

    const group = screen.getByTestId("inspector-auto-extend-group");
    const button36x = within(group).getByTestId("inspector-auto-extend-36x");

    await user.click(button36x);

    expect(onParamsPatch).toHaveBeenLastCalledWith({ auto_extend_count: 35 });
    expect(screen.getByTestId("inspector-auto-extend-summary")).toHaveTextContent(
      "~1m 48s chained",
    );
    expect(screen.getByTestId("inspector-drift-guard-note")).toHaveTextContent(
      /CIELAB color drift control/i,
    );
  });

  it.each<{ initialCount: number; activeTestId: string; initialSummary: string }>([
    {
      initialCount: 11,
      activeTestId: "inspector-auto-extend-12x",
      initialSummary: "~1m 00s chained",
    },
    {
      initialCount: 35,
      activeTestId: "inspector-auto-extend-36x",
      initialSummary: "~3m 00s chained",
    },
  ])(
    "emits auto_extend_count: 0 when clicking 1x from count $initialCount, resets summary to Single clip, and hides drift guard note",
    async ({ initialCount, activeTestId, initialSummary }) => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

      render(
        <ShotInspectorHarness
          initialParams={{ duration_sec: 5, auto_extend_count: initialCount }}
          onParamsPatch={onParamsPatch}
        />,
      );

      const group = screen.getByTestId("inspector-auto-extend-group");
      const activeButton = within(group).getByTestId(activeTestId);
      const button1x = within(group).getByTestId("inspector-auto-extend-1x");

      expect(activeButton).toHaveAttribute("aria-pressed", "true");
      expect(
        screen.getByTestId("inspector-auto-extend-summary"),
      ).toHaveTextContent(initialSummary);
      expect(
        screen.getByTestId("inspector-drift-guard-note"),
      ).toBeInTheDocument();

      await user.click(button1x);

      expect(onParamsPatch).toHaveBeenCalledTimes(1);
      expect(onParamsPatch).toHaveBeenLastCalledWith({ auto_extend_count: 0 });
      expect(button1x).toHaveAttribute("aria-pressed", "true");
      expect(activeButton).toHaveAttribute("aria-pressed", "false");
      expect(
        screen.getByTestId("inspector-auto-extend-summary"),
      ).toHaveTextContent("Single clip");
      expect(
        screen.queryByTestId("inspector-drift-guard-note"),
      ).not.toBeInTheDocument();
      expect(screen.getByLabelText("Output summary")).not.toHaveTextContent(
        `${initialCount + 1}x`,
      );
    },
  );
});
