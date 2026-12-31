import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  buildCameraTrajectoryExtrinsics,
  deleteCustomPreset,
  importCustomPreset,
  validateCustomPresetDraft,
} from "../api/advancedControlsClient";
import { RigSlateApiError } from "../api/client";
import { ShotInspector } from "../components/inspector/ShotInspector";
import { CameraPresetBrowser } from "../components/presets/CameraPresetBrowser";
import { ImportPresetModal } from "../components/presets/ImportPresetModal";
import { CameraPath3DEditor } from "../components/stage/CameraPath3DEditor";
import type {
  Asset,
  CameraExtrinsicFrame,
  CameraKeyframe,
  CameraPreset,
  CustomPresetImportRequest,
  HardwareTierId,
  PresetCategory,
  Shot,
  ShotParams,
} from "../types/api";

interface RecordedHttpCall {
  method: string;
  path: string;
  body: unknown;
}

const VALID_SHA256 =
  "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const VALID_HF_URL =
  "https://huggingface.co/rigslate-community/camera-loras/resolve/main/wan_cam_corridor.safetensors";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function requireItem<T>(items: readonly T[], index: number, label: string): T {
  const item = items[index];
  if (item === undefined) {
    throw new Error(`Expected ${label} at index ${index}`);
  }
  return item;
}

function assertValidExtrinsicMatrix(
  frame: CameraExtrinsicFrame,
  tolerance = 1e-6,
): void {
  const m = frame.extrinsic_4x4;

  expect(m[3]).toEqual([0, 0, 0, 1]);

  expect(m[0][3]).toBeCloseTo(frame.position[0], 6);
  expect(m[1][3]).toBeCloseTo(frame.position[1], 6);
  expect(m[2][3]).toBeCloseTo(frame.position[2], 6);

  const det =
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
    m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  expect(Math.abs(det - 1)).toBeLessThan(tolerance);

  const rot: readonly [
    readonly [number, number, number],
    readonly [number, number, number],
    readonly [number, number, number],
  ] = [
    [m[0][0], m[0][1], m[0][2]],
    [m[1][0], m[1][1], m[1][2]],
    [m[2][0], m[2][1], m[2][2]],
  ];

  for (let row = 0; row < 3; row += 1) {
    for (let col = 0; col < 3; col += 1) {
      let dot = 0;
      for (let k = 0; k < 3; k += 1) {
        const rowVec = requireItem(rot, k, "rotation row");
        dot += requireItem(rowVec, row, "rot[k][row]") * requireItem(rowVec, col, "rot[k][col]");
      }
      const expected = row === col ? 1 : 0;
      expect(Math.abs(dot - expected)).toBeLessThan(tolerance);
    }
  }
}

function makeCustomPresetDraft(
  overrides: Partial<CustomPresetImportRequest> = {},
): CustomPresetImportRequest {
  return {
    schema_version: "1.0",
    id: "steadicam_corridor_follow",
    name: "Steadicam Corridor Follow",
    author: "Studio DP",
    license: "MIT",
    category: "dolly_track",
    description: "Smooth forward corridor tracking rig with level horizon.",
    engine_compat: ["wan22_i2v"],
    control_mode: "camera_lora",
    lora: {
      filename: "wan_cam_corridor.safetensors",
      download_url: VALID_HF_URL,
      sha256: VALID_SHA256,
      default_strength: 0.85,
      min_strength: 0.3,
      max_strength: 1.3,
    },
    prompt_directives: {
      prefix: "smooth steadicam corridor follow shot",
      suffix: "steady gimbal horizon, natural depth parallax",
    },
    defaults: {
      speed_curve: "ease_in_out",
      lens_mm: 35,
      duration_sec: 5,
    },
    trajectory_template: {},
    ...overrides,
  };
}

function makeCameraPreset(overrides: Partial<CameraPreset> = {}): CameraPreset {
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
      model_id: "lora_dolly_push",
      filename: "wan_cam_dolly_push.safetensors",
      download_url: VALID_HF_URL,
      sha256: VALID_SHA256,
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
    id: "shot-m5-1",
    project_id: "proj-m5",
    title: "Shot 01 - Neon Crossing",
    sort_order: 0,
    start_frame_asset_id: "asset-sf-1",
    hero_take_id: null,
    prompt: "Subject walks across wet asphalt under sodium streetlamps",
    negative_prompt: "",
    preset_id: "dolly_push_in",
    params: makeShotParams(),
    created_at: "2026-03-01T10:00:00Z",
    updated_at: "2026-03-01T10:00:00Z",
    ...overrides,
  };
}

function makeSourceVideoAsset(overrides: Partial<Asset> = {}): Asset {
  return {
    id: "asset-vid-1",
    project_id: "proj-m5",
    kind: "source_video",
    rel_path: "assets/source_videos/alley_tracking_raw.mp4",
    sha256: "b".repeat(64),
    width: 1280,
    height: 720,
    duration_ms: 4500,
    fps: 24,
    file_size_bytes: 5_242_880,
    media_url: "/media/proj-m5/source_videos/alley_tracking_raw.mp4",
    created_at: "2026-03-01T10:05:00Z",
    ...overrides,
  };
}

describe("M5 Advanced Controls Frontend QA Suite", () => {
  let consoleErrorSpy: ReturnType<typeof vi.spyOn>;
  let originalScrollToDescriptor: PropertyDescriptor | undefined;

  beforeEach(() => {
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

  describe("advancedControlsClient and 6-DoF camera math", () => {
    it("generates exact frameCount frames with smooth interpolation, orthonormal rotations, and homogeneous bottom row", () => {
      const keyframes: CameraKeyframe[] = [
        {
          id: "kf-end",
          t: 1.0,
          position: [2.4, 1.2, 1.6],
          rotation_deg: [-18, 45, 12],
          fov_deg: 40,
        },
        {
          id: "kf-start",
          t: 0.0,
          position: [-2.4, -0.6, 4.0],
          rotation_deg: [12, -45, -10],
          fov_deg: 60,
        },
        {
          id: "kf-mid",
          t: 0.5,
          position: [0.0, 0.4, 2.8],
          rotation_deg: [-4, 0, 2],
          fov_deg: 50,
        },
      ];

      const frames = buildCameraTrajectoryExtrinsics(keyframes, 49);
      expect(frames).toHaveLength(49);

      const first = requireItem(frames, 0, "first frame");
      const mid = requireItem(frames, 24, "mid frame");
      const last = requireItem(frames, 48, "last frame");

      expect(first.frame).toBe(0);
      expect(first.t).toBe(0);
      expect(first.position).toEqual([-2.4, -0.6, 4.0]);
      expect(first.rotation_deg).toEqual([12, -45, -10]);
      expect(first.fov_deg).toBeCloseTo(60, 6);

      expect(mid.frame).toBe(24);
      expect(mid.t).toBeCloseTo(0.5, 6);
      expect(mid.position[0]).toBeCloseTo(0.0, 6);
      expect(mid.position[1]).toBeCloseTo(0.4, 6);
      expect(mid.position[2]).toBeCloseTo(2.8, 6);
      expect(mid.rotation_deg[0]).toBeCloseTo(-4, 6);
      expect(mid.rotation_deg[1]).toBeCloseTo(0, 6);
      expect(mid.rotation_deg[2]).toBeCloseTo(2, 6);
      expect(mid.fov_deg).toBeCloseTo(50, 6);

      expect(last.frame).toBe(48);
      expect(last.t).toBe(1);
      expect(last.position).toEqual([2.4, 1.2, 1.6]);
      expect(last.rotation_deg).toEqual([-18, 45, 12]);
      expect(last.fov_deg).toBeCloseTo(40, 6);

      let prevX = -Infinity;
      let prevZ = Infinity;
      let prevYaw = -Infinity;
      let prevFov = Infinity;

      for (let i = 0; i < frames.length; i += 1) {
        const frame = requireItem(frames, i, "sampled frame");
        expect(frame.frame).toBe(i);
        expect(frame.t).toBeCloseTo(i / 48, 6);

        // Monotone channels must progress smoothly without overshoot
        expect(frame.position[0]).toBeGreaterThanOrEqual(prevX - 1e-9);
        expect(frame.position[2]).toBeLessThanOrEqual(prevZ + 1e-9);
        expect(frame.rotation_deg[1]).toBeGreaterThanOrEqual(prevYaw - 1e-9);
        expect(frame.fov_deg).toBeLessThanOrEqual(prevFov + 1e-9);

        prevX = frame.position[0];
        prevZ = frame.position[2];
        prevYaw = frame.rotation_deg[1];
        prevFov = frame.fov_deg;

        assertValidExtrinsicMatrix(frame);
      }

      expect(buildCameraTrajectoryExtrinsics(keyframes, 1)).toHaveLength(1);
      expect(buildCameraTrajectoryExtrinsics(keyframes, 0)).toEqual([]);
      expect(buildCameraTrajectoryExtrinsics([], 49)).toEqual([]);
      expect(buildCameraTrajectoryExtrinsics(keyframes, Number.NaN)).toEqual([]);
    });

    it("validates custom preset drafts across valid remote, valid local, and invalid security edge cases", () => {
      const validRemote = makeCustomPresetDraft();
      expect(validateCustomPresetDraft(validRemote)).toEqual([]);

      const validRemoteUpperHex = makeCustomPresetDraft({
        lora: {
          ...validRemote.lora,
          sha256: VALID_SHA256.toUpperCase(),
        },
      });
      expect(validateCustomPresetDraft(validRemoteUpperHex)).toEqual([]);

      const validLocal = makeCustomPresetDraft({
        lora: {
          filename: "local_studio_dolly.safetensors",
          download_url: null,
          sha256: null,
          default_strength: 0.8,
          min_strength: 0.2,
          max_strength: 1.4,
        },
      });
      expect(validateCustomPresetDraft(validLocal)).toEqual([]);

      // Invalid IDs
      for (const badId of ["ab", "UpperCase_1", "hyphen-id", "has space", "a".repeat(49)]) {
        const issues = validateCustomPresetDraft(makeCustomPresetDraft({ id: badId }));
        expect(issues.some((msg) => msg.includes("Preset id"))).toBe(true);
      }

      // Non-.safetensors filenames
      for (const badName of ["cam_lora.pt", "cam_lora.ckpt", ".safetensors", "", " cam.safetensors "]) {
        const issues = validateCustomPresetDraft(
          makeCustomPresetDraft({
            lora: { ...validRemote.lora, filename: badName },
          }),
        );
        expect(issues.some((msg) => msg.includes(".safetensors"))).toBe(true);
      }

      // Path traversal and path separator attempts
      for (const unsafePath of [
        "../x.safetensors",
        "subdir/x.safetensors",
        "subdir\\x.safetensors",
        "C:x.safetensors",
        "x\0.safetensors",
      ]) {
        const issues = validateCustomPresetDraft(
          makeCustomPresetDraft({
            lora: { ...validRemote.lora, filename: unsafePath },
          }),
        );
        expect(issues.some((msg) => msg.includes("traversal"))).toBe(true);
      }

      // Inverted and out-of-range LoRA strengths
      const invertedMinDefault = validateCustomPresetDraft(
        makeCustomPresetDraft({
          lora: {
            ...validRemote.lora,
            min_strength: 1.0,
            default_strength: 0.8,
            max_strength: 1.2,
          },
        }),
      );
      expect(
        invertedMinDefault.some((msg) =>
          msg.includes("min_strength <= default_strength <= max_strength"),
        ),
      ).toBe(true);

      const invertedDefaultMax = validateCustomPresetDraft(
        makeCustomPresetDraft({
          lora: {
            ...validRemote.lora,
            min_strength: 0.2,
            default_strength: 1.4,
            max_strength: 1.1,
          },
        }),
      );
      expect(
        invertedDefaultMax.some((msg) =>
          msg.includes("min_strength <= default_strength <= max_strength"),
        ),
      ).toBe(true);

      const outOfBoundsStrength = validateCustomPresetDraft(
        makeCustomPresetDraft({
          lora: {
            ...validRemote.lora,
            min_strength: -0.1,
            default_strength: 0.85,
            max_strength: 2.5,
          },
        }),
      );
      expect(
        outOfBoundsStrength.some((msg) => msg.includes("within [0, 2]")),
      ).toBe(true);

      // Non-HuggingFace remote URLs
      for (const badUrl of [
        "https://example.com/weights/lora.safetensors",
        "http://huggingface.co/org/repo/resolve/main/lora.safetensors",
        "https://huggingface.co/",
      ]) {
        const issues = validateCustomPresetDraft(
          makeCustomPresetDraft({
            lora: { ...validRemote.lora, download_url: badUrl },
          }),
        );
        expect(
          issues.some((msg) => msg.includes("https://huggingface.co/")),
        ).toBe(true);
      }

      // Missing, short, or non-hex SHA-256 on remote URLs
      for (const badSha of [null, "", "deadbeef1234", "g".repeat(64)]) {
        const issues = validateCustomPresetDraft(
          makeCustomPresetDraft({
            lora: { ...validRemote.lora, sha256: badSha },
          }),
        );
        expect(issues.some((msg) => msg.includes("64-character hexadecimal sha256"))).toBe(
          true,
        );
      }
    });

    it("imports and deletes custom presets via fetch and decodes structured RigSlateApiError payloads", async () => {
      const recordedCalls: RecordedHttpCall[] = [];
      const importedPreset = makeCameraPreset({
        id: "steadicam_corridor_follow",
        name: "Steadicam Corridor Follow",
        category: "dolly_track",
        is_custom: true,
        author: "Studio DP",
      });

      let importBehavior: "ok" | "conflict" | "validation_array" | "malformed" | "network" =
        "ok";
      let deleteBehavior: "ok" | "forbidden" = "ok";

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

        if (method === "POST" && url.pathname === "/api/v1/presets/import") {
          if (importBehavior === "network") {
            throw new TypeError("Failed to fetch");
          }
          if (importBehavior === "conflict") {
            return jsonResponse(
              {
                error_code: "PRESET_CONFLICT",
                message: "Preset id 'steadicam_corridor_follow' already exists.",
                primary_action: "Choose Unique Preset ID",
                diagnostic_detail: "Duplicate id in custom registry",
              },
              409,
            );
          }
          if (importBehavior === "validation_array") {
            return jsonResponse(
              {
                detail: [
                  { loc: ["body", "lora", "sha256"], msg: "String should have at least 64 characters" },
                ],
              },
              422,
            );
          }
          if (importBehavior === "malformed") {
            return jsonResponse({ id: "bad", category: "unknown_cat" }, 200);
          }
          return jsonResponse(importedPreset, 201);
        }

        if (method === "DELETE" && url.pathname.startsWith("/api/v1/presets/")) {
          if (deleteBehavior === "forbidden") {
            return jsonResponse(
              {
                detail: {
                  error_code: "BUILTIN_PRESET_PROTECTED",
                  message: "Built-in camera presets cannot be deleted.",
                  primary_action: "Select a Custom Preset",
                },
              },
              403,
            );
          }
          return new Response(null, { status: 204 });
        }

        return jsonResponse(
          { error_code: "NOT_FOUND", message: "Not found", primary_action: "Reload" },
          404,
        );
      });

      vi.stubGlobal("fetch", fetchMock);

      const draft = makeCustomPresetDraft();
      const created = await importCustomPreset(draft);
      expect(created.id).toBe("steadicam_corridor_follow");
      expect(created.is_custom).toBe(true);
      expect(created.author).toBe("Studio DP");
      expect(recordedCalls[0]).toEqual({
        method: "POST",
        path: "/api/v1/presets/import",
        body: draft,
      });

      importBehavior = "conflict";
      await expect(importCustomPreset(draft)).rejects.toSatisfy((err: unknown) => {
        expect(err).toBeInstanceOf(RigSlateApiError);
        const apiErr = err as RigSlateApiError;
        expect(apiErr.status).toBe(409);
        expect(apiErr.errorCode).toBe("PRESET_CONFLICT");
        expect(apiErr.message).toContain("already exists");
        expect(apiErr.primaryAction).toBe("Choose Unique Preset ID");
        expect(apiErr.diagnosticDetail).toBe("Duplicate id in custom registry");
        return true;
      });

      importBehavior = "validation_array";
      await expect(importCustomPreset(draft)).rejects.toSatisfy((err: unknown) => {
        expect(err).toBeInstanceOf(RigSlateApiError);
        const apiErr = err as RigSlateApiError;
        expect(apiErr.status).toBe(422);
        expect(apiErr.errorCode).toBe("VALIDATION_ERROR");
        expect(apiErr.message).toContain("at least 64 characters");
        return true;
      });

      importBehavior = "malformed";
      await expect(importCustomPreset(draft)).rejects.toSatisfy((err: unknown) => {
        expect(err).toBeInstanceOf(RigSlateApiError);
        const apiErr = err as RigSlateApiError;
        expect(apiErr.status).toBe(502);
        expect(apiErr.errorCode).toBe("INVALID_RESPONSE");
        return true;
      });

      importBehavior = "network";
      await expect(importCustomPreset(draft)).rejects.toSatisfy((err: unknown) => {
        expect(err).toBeInstanceOf(RigSlateApiError);
        const apiErr = err as RigSlateApiError;
        expect(apiErr.status).toBe(0);
        expect(apiErr.errorCode).toBe("SERVER_UNREACHABLE");
        return true;
      });

      await expect(
        deleteCustomPreset("steadicam_corridor_follow"),
      ).resolves.toBeUndefined();
      const deleteCall = recordedCalls.find(
        (call) =>
          call.method === "DELETE" &&
          call.path === "/api/v1/presets/steadicam_corridor_follow",
      );
      expect(deleteCall).toBeDefined();

      deleteBehavior = "forbidden";
      await expect(deleteCustomPreset("dolly_push_in")).rejects.toSatisfy(
        (err: unknown) => {
          expect(err).toBeInstanceOf(RigSlateApiError);
          const apiErr = err as RigSlateApiError;
          expect(apiErr.status).toBe(403);
          expect(apiErr.errorCode).toBe("BUILTIN_PRESET_PROTECTED");
          expect(apiErr.message).toContain("cannot be deleted");
          return true;
        },
      );
    });
  });

  describe("CameraPath3DEditor", () => {
    it("opens cleanly in jsdom with 2D SVG schematic fallback and unmounts without console errors", async () => {
      const user = userEvent.setup();
      const onClose = vi.fn();
      const onApplyTrajectory = vi.fn();

      const { rerender, unmount } = render(
        <CameraPath3DEditor
          open={false}
          onClose={onClose}
          startFrameUrl="/media/proj-m5/start_frames/sf-1.png"
          frameCount={49}
          targetBackend="uni3c_3dcam"
          onApplyTrajectory={onApplyTrajectory}
        />,
      );

      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

      rerender(
        <CameraPath3DEditor
          open={true}
          onClose={onClose}
          startFrameUrl="/media/proj-m5/start_frames/sf-1.png"
          frameCount={49}
          targetBackend="uni3c_3dcam"
          onApplyTrajectory={onApplyTrajectory}
        />,
      );

      const dialog = screen.getByRole("dialog", { name: "3D Camera Path Editor" });
      expect(dialog).toHaveAttribute("aria-modal", "true");
      expect(within(dialog).getByText("2D Schematic Fallback")).toBeInTheDocument();
      expect(
        within(dialog).getAllByText("Uni3C 3D Path (Layer 2)").length,
      ).toBeGreaterThanOrEqual(1);
      expect(within(dialog).getByText("49f")).toBeInTheDocument();

      const svg = within(dialog).getByRole("img", {
        name: "Interactive 3D camera trajectory schematic preview",
      });
      expect(svg.tagName.toLowerCase()).toBe("svg");
      expect(svg.querySelector("path")).not.toBeNull();

      await user.click(
        within(dialog).getByRole("button", { name: "Play trajectory preview" }),
      );
      expect(
        within(dialog).getByRole("button", { name: "Pause trajectory preview" }),
      ).toBeInTheDocument();

      unmount();
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });

    it("exercises path templates, keyframe add/remove, 6-DoF sliders, scrub preview, and emits exact uni3c_3dcam extrinsics", async () => {
      const user = userEvent.setup();
      const onClose = vi.fn();
      const onApplyTrajectory = vi.fn<
        (
          extrinsics: CameraExtrinsicFrame[],
          targetBackend: "uni3c_3dcam" | "recammaster_v2v",
        ) => void
      >();

      render(
        <CameraPath3DEditor
          open={true}
          onClose={onClose}
          startFrameUrl={null}
          frameCount={49}
          targetBackend="uni3c_3dcam"
          onApplyTrajectory={onApplyTrajectory}
        />,
      );

      const dialog = screen.getByRole("dialog", { name: "3D Camera Path Editor" });

      const dollyBtn = within(dialog).getByRole("button", { name: "Dolly Push" });
      const arcOrbitBtn = within(dialog).getByRole("button", { name: "Arc Orbit 90" });
      const craneRiseBtn = within(dialog).getByRole("button", { name: "Crane Rise" });

      expect(dollyBtn).toHaveAttribute("aria-pressed", "true");
      expect(within(dialog).getByText("3 / 6")).toBeInTheDocument();

      // Switch to Arc Orbit 90 template
      await user.click(arcOrbitBtn);
      expect(arcOrbitBtn).toHaveAttribute("aria-pressed", "true");
      expect(dollyBtn).toHaveAttribute("aria-pressed", "false");

      const posXSlider = within(dialog).getByLabelText("Position X") as HTMLInputElement;
      const posYSlider = within(dialog).getByLabelText("Position Y") as HTMLInputElement;
      const pitchSlider = within(dialog).getByLabelText("Pitch") as HTMLInputElement;
      const yawSlider = within(dialog).getByLabelText("Yaw") as HTMLInputElement;
      const fovSlider = within(dialog).getByLabelText("FOV") as HTMLInputElement;

      expect(Number.parseFloat(posXSlider.value)).toBeCloseTo(-2.4, 2);
      expect(Number.parseFloat(yawSlider.value)).toBeCloseTo(-45, 1);
      expect(Number.parseFloat(fovSlider.value)).toBeCloseTo(48, 1);

      // Switch to Crane Rise template
      await user.click(craneRiseBtn);
      expect(craneRiseBtn).toHaveAttribute("aria-pressed", "true");
      expect(arcOrbitBtn).toHaveAttribute("aria-pressed", "false");
      expect(Number.parseFloat(posYSlider.value)).toBeCloseTo(-0.9, 2);
      expect(Number.parseFloat(pitchSlider.value)).toBeCloseTo(12, 1);
      expect(Number.parseFloat(fovSlider.value)).toBeCloseTo(50, 1);

      // Add keyframes up to maximum (6)
      const addKeyframeBtn = within(dialog).getByRole("button", {
        name: "+ Add Keyframe",
      });
      const removeKeyframeBtn = within(dialog).getByRole("button", { name: "Remove" });

      await user.click(addKeyframeBtn);
      expect(within(dialog).getByText("4 / 6")).toBeInTheDocument();
      expect(craneRiseBtn).toHaveAttribute("aria-pressed", "false");

      await user.click(addKeyframeBtn);
      await user.click(addKeyframeBtn);
      expect(within(dialog).getByText("6 / 6")).toBeInTheDocument();
      expect(addKeyframeBtn).toBeDisabled();

      // Remove keyframes down to minimum (2)
      await user.click(removeKeyframeBtn);
      expect(within(dialog).getByText("5 / 6")).toBeInTheDocument();
      expect(addKeyframeBtn).toBeEnabled();

      await user.click(removeKeyframeBtn);
      await user.click(removeKeyframeBtn);
      await user.click(removeKeyframeBtn);
      expect(within(dialog).getByText("2 / 6")).toBeInTheDocument();
      expect(removeKeyframeBtn).toBeDisabled();

      // Select start keyframe and adjust 6-DoF sliders (X, Yaw, FOV)
      const keyframeGroup = within(dialog).getByRole("group", {
        name: "Trajectory keyframes",
      });
      const startKfBtn = within(keyframeGroup).getByRole("button", {
        name: /Start t=0\.00/i,
      });
      await user.click(startKfBtn);
      expect(startKfBtn).toHaveAttribute("aria-pressed", "true");

      fireEvent.change(posXSlider, { target: { value: "1.5" } });
      fireEvent.change(yawSlider, { target: { value: "30" } });
      fireEvent.change(fovSlider, { target: { value: "65" } });

      expect(within(dialog).getByText("+1.5 m")).toBeInTheDocument();
      expect(within(dialog).getByText("+30 deg")).toBeInTheDocument();
      expect(within(dialog).getByText("65 deg")).toBeInTheDocument();

      // Exercise Scrub Preview slider
      const scrubSlider = within(dialog).getByRole("slider", {
        name: "Scrub camera path preview",
      }) as HTMLInputElement;
      expect(within(dialog).getByText("Frame 1 / 49")).toBeInTheDocument();
      expect(within(dialog).getByText("0%")).toBeInTheDocument();

      fireEvent.change(scrubSlider, { target: { value: "50" } });
      expect(within(dialog).getByText("Frame 25 / 49")).toBeInTheDocument();
      expect(within(dialog).getByText("50%")).toBeInTheDocument();

      fireEvent.change(scrubSlider, { target: { value: "100" } });
      expect(within(dialog).getByText("Frame 49 / 49")).toBeInTheDocument();
      expect(within(dialog).getByText("100%")).toBeInTheDocument();

      // Apply 3D Path and verify emitted extrinsics
      await user.click(within(dialog).getByRole("button", { name: "Apply 3D Path" }));

      expect(onApplyTrajectory).toHaveBeenCalledTimes(1);
      expect(onClose).toHaveBeenCalledTimes(1);

      const firstCall = onApplyTrajectory.mock.calls[0];
      expect(firstCall).toBeDefined();
      if (!firstCall) {
        return;
      }
      const [emittedFrames, emittedBackend] = firstCall;
      expect(emittedBackend).toBe("uni3c_3dcam");
      expect(emittedFrames).toHaveLength(49);

      const frame0 = requireItem(emittedFrames, 0, "emitted frame 0");
      expect(frame0.position[0]).toBeCloseTo(1.5, 4);
      expect(frame0.rotation_deg[1]).toBeCloseTo(30, 4);
      expect(frame0.fov_deg).toBeCloseTo(65, 4);

      for (const frame of emittedFrames) {
        assertValidExtrinsicMatrix(frame);
      }
    });

    it("hydrates initialTrajectory and emits exact frameCount extrinsics for recammaster_v2v", async () => {
      const user = userEvent.setup();
      const onClose = vi.fn();
      const onApplyTrajectory = vi.fn<
        (
          extrinsics: CameraExtrinsicFrame[],
          targetBackend: "uni3c_3dcam" | "recammaster_v2v",
        ) => void
      >();

      const initialTrajectory: Record<string, unknown>[] = [
        { t: 0, position: [-1.2, 0.5, 3.6], rotation_deg: [5, -20, 0], fov_deg: 52 },
        { t: 1, position: [1.8, -0.3, 2.0], rotation_deg: [-10, 25, 6], fov_deg: 44 },
      ];

      render(
        <CameraPath3DEditor
          open={true}
          onClose={onClose}
          startFrameUrl={null}
          frameCount={81}
          initialTrajectory={initialTrajectory}
          targetBackend="recammaster_v2v"
          onApplyTrajectory={onApplyTrajectory}
        />,
      );

      const dialog = screen.getByRole("dialog", { name: "3D Camera Path Editor" });
      expect(
        within(dialog).getAllByText("ReCamMaster Re-Camera (Layer 3)").length,
      ).toBeGreaterThanOrEqual(1);
      expect(within(dialog).getByText("81f")).toBeInTheDocument();

      const posXSlider = within(dialog).getByLabelText("Position X") as HTMLInputElement;
      const yawSlider = within(dialog).getByLabelText("Yaw") as HTMLInputElement;
      expect(Number.parseFloat(posXSlider.value)).toBeCloseTo(-1.2, 2);
      expect(Number.parseFloat(yawSlider.value)).toBeCloseTo(-20, 1);

      await user.click(within(dialog).getByRole("button", { name: "Apply 3D Path" }));

      expect(onApplyTrajectory).toHaveBeenCalledTimes(1);
      const firstCall = onApplyTrajectory.mock.calls[0];
      expect(firstCall).toBeDefined();
      if (!firstCall) {
        return;
      }
      const [emittedFrames, emittedBackend] = firstCall;
      expect(emittedBackend).toBe("recammaster_v2v");
      expect(emittedFrames).toHaveLength(81);

      const startFrame = requireItem(emittedFrames, 0, "recammaster start frame");
      const endFrame = requireItem(emittedFrames, 80, "recammaster end frame");
      expect(startFrame.position).toEqual([-1.2, 0.5, 3.6]);
      expect(endFrame.position).toEqual([1.8, -0.3, 2.0]);
      assertValidExtrinsicMatrix(startFrame);
      assertValidExtrinsicMatrix(endFrame);
    });
  });

  describe("ImportPresetModal and CameraPresetBrowser custom presets", () => {
    it("keeps submit disabled until a valid 64-hex SHA-256 is provided, then submits POST /api/v1/presets/import", async () => {
      const user = userEvent.setup();
      const recordedCalls: RecordedHttpCall[] = [];
      const importedResponse = makeCameraPreset({
        id: "steadicam_corridor_follow",
        name: "Steadicam Corridor Follow",
        category: "dolly_track",
        is_custom: true,
        author: "Studio DP",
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

        if (method === "POST" && url.pathname === "/api/v1/presets/import") {
          return jsonResponse(importedResponse, 201);
        }
        return jsonResponse(
          { error_code: "NOT_FOUND", message: "Unexpected route", primary_action: "Close" },
          404,
        );
      });
      vi.stubGlobal("fetch", fetchMock);

      const onClose = vi.fn();
      const onPresetImported = vi.fn<(preset: CameraPreset) => void>();

      render(
        <ImportPresetModal
          open={true}
          onClose={onClose}
          onPresetImported={onPresetImported}
        />,
      );

      const dialog = screen.getByRole("dialog", {
        name: "Import Custom Camera Preset",
      });
      const submitBtn = within(dialog).getByRole("button", {
        name: "Import Custom Preset",
      });
      expect(submitBtn).toBeDisabled();

      await user.type(
        within(dialog).getByLabelText(/^Preset ID/i),
        "steadicam_corridor_follow",
      );
      await user.type(
        within(dialog).getByLabelText(/^Display Name/i),
        "Steadicam Corridor Follow",
      );
      await user.type(within(dialog).getByLabelText("Author"), "Studio DP");
      await user.type(
        within(dialog).getByLabelText(/^LoRA Filename \(\.safetensors\)/i),
        "wan_cam_corridor.safetensors",
      );
      await user.type(within(dialog).getByLabelText(/^Download URL/i), VALID_HF_URL);

      // Short SHA-256 keeps submit disabled and checklist reports the missing checksum
      const shaInput = within(dialog).getByLabelText(/^SHA-256 Checksum/i);
      await user.type(shaInput, "deadbeef");
      expect(within(dialog).getByText("8 / 64 hex")).toBeInTheDocument();
      expect(submitBtn).toBeDisabled();
      expect(
        within(dialog).getByText(/valid 64-character hexadecimal sha256 digest/i),
      ).toBeInTheDocument();

      // Provide complete 64-hex SHA-256 to satisfy live validation checklist
      await user.clear(shaInput);
      await user.type(shaInput, VALID_SHA256);

      expect(within(dialog).getByText("64 / 64 hex")).toBeInTheDocument();
      expect(within(dialog).getByText("Schema Valid")).toBeInTheDocument();
      expect(submitBtn).toBeEnabled();

      await user.click(submitBtn);

      await waitFor(() => {
        expect(onPresetImported).toHaveBeenCalledTimes(1);
      });
      expect(onPresetImported).toHaveBeenCalledWith(importedResponse);
      expect(onClose).toHaveBeenCalledTimes(1);
      expect(recordedCalls).toHaveLength(1);
      expect(recordedCalls[0]?.method).toBe("POST");
      expect(recordedCalls[0]?.path).toBe("/api/v1/presets/import");
    });

    it("loads a .rigpreset.json file into form fields, switches Remote and Local LoRA modes, and renders 409 Conflict in ErrorBanner", async () => {
      const user = userEvent.setup();
      const recordedCalls: RecordedHttpCall[] = [];
      let nextStatus: 201 | 409 = 409;

      const localImportedPreset = makeCameraPreset({
        id: "handheld_corridor_rig",
        name: "Handheld Corridor Rig",
        category: "handheld_rig",
        is_custom: true,
        author: "Camera Op",
        lora: {
          model_id: null,
          filename: "wan_cam_handheld_corridor.safetensors",
          download_url: null,
          sha256: null,
          default_strength: 0.9,
          min_strength: 0.4,
          max_strength: 1.2,
        },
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

        if (method === "POST" && url.pathname === "/api/v1/presets/import") {
          if (nextStatus === 409) {
            return jsonResponse(
              {
                error_code: "PRESET_CONFLICT",
                message: "Custom preset 'handheld_corridor_rig' already exists.",
                primary_action: "Choose Unique Preset ID",
                diagnostic_detail: "Conflict on preset id handheld_corridor_rig",
              },
              409,
            );
          }
          return jsonResponse(localImportedPreset, 201);
        }

        return jsonResponse(
          { error_code: "NOT_FOUND", message: "Not found", primary_action: "Close" },
          404,
        );
      });
      vi.stubGlobal("fetch", fetchMock);

      const onClose = vi.fn();
      const onPresetImported = vi.fn<(preset: CameraPreset) => void>();

      render(
        <ImportPresetModal
          open={true}
          onClose={onClose}
          onPresetImported={onPresetImported}
        />,
      );

      const dialog = screen.getByRole("dialog", {
        name: "Import Custom Camera Preset",
      });
      const fileInput = within(dialog).getByLabelText(
        "Load rigpreset JSON file",
      ) as HTMLInputElement;

      // Load a valid .rigpreset.json file
      const rigpresetManifest = makeCustomPresetDraft({
        id: "handheld_corridor_rig",
        name: "Handheld Corridor Rig",
        author: "Camera Op",
        category: "handheld_rig",
        lora: {
          filename: "wan_cam_handheld_corridor.safetensors",
          download_url: VALID_HF_URL,
          sha256: VALID_SHA256,
          default_strength: 0.9,
          min_strength: 0.4,
          max_strength: 1.2,
        },
        prompt_directives: {
          prefix: "handheld corridor tracking",
          suffix: "organic shoulder micro-motion",
        },
        defaults: {
          speed_curve: "linear",
          lens_mm: 24,
          duration_sec: 3,
        },
      });
      const presetFile = new File(
        [JSON.stringify(rigpresetManifest)],
        "handheld_corridor_rig.rigpreset.json",
        { type: "application/json" },
      );

      await user.upload(fileInput, presetFile);

      await waitFor(() => {
        expect(
          within(dialog).getByText("Loaded handheld_corridor_rig.rigpreset.json"),
        ).toBeInTheDocument();
      });

      expect(
        (within(dialog).getByLabelText(/^Preset ID/i) as HTMLInputElement).value,
      ).toBe("handheld_corridor_rig");
      expect(
        (within(dialog).getByLabelText(/^Display Name/i) as HTMLInputElement).value,
      ).toBe("Handheld Corridor Rig");
      expect(
        (
          within(dialog).getByLabelText(
            /^LoRA Filename \(\.safetensors\)/i,
          ) as HTMLInputElement
        ).value,
      ).toBe("wan_cam_handheld_corridor.safetensors");
      expect(
        (within(dialog).getByLabelText(/^Download URL/i) as HTMLInputElement).value,
      ).toBe(VALID_HF_URL);
      expect(
        (within(dialog).getByLabelText(/^SHA-256 Checksum/i) as HTMLInputElement)
          .value,
      ).toBe(VALID_SHA256);
      expect(
        (within(dialog).getByLabelText("Prompt Prefix") as HTMLInputElement).value,
      ).toBe("handheld corridor tracking");
      expect(
        (within(dialog).getByLabelText("Lens Default") as HTMLSelectElement).value,
      ).toBe("24");
      expect(within(dialog).getByText("Schema Valid")).toBeInTheDocument();

      // Submit while server returns 409 Conflict -> ErrorBanner renders error without closing modal
      const submitBtn = within(dialog).getByRole("button", {
        name: "Import Custom Preset",
      });
      await user.click(submitBtn);

      const alertBanner = await within(dialog).findByRole("alert");
      expect(alertBanner).toHaveTextContent("PRESET_CONFLICT");
      expect(alertBanner).toHaveTextContent(
        "Custom preset 'handheld_corridor_rig' already exists.",
      );
      expect(onPresetImported).not.toHaveBeenCalled();
      expect(onClose).not.toHaveBeenCalled();

      await user.click(
        within(alertBanner).getByRole("button", { name: "Diagnostic Details" }),
      );
      expect(alertBanner).toHaveTextContent(
        "Conflict on preset id handheld_corridor_rig",
      );

      // Switch to Local LoRA mode and verify URL/SHA inputs are hidden and submit succeeds with null URL/SHA
      const localModeBtn = within(dialog).getByRole("button", {
        name: "Local LoRA in models/loras/",
      });
      const remoteModeBtn = within(dialog).getByRole("button", {
        name: "Remote Hugging Face URL",
      });

      await user.click(localModeBtn);
      expect(localModeBtn).toHaveAttribute("aria-pressed", "true");
      expect(remoteModeBtn).toHaveAttribute("aria-pressed", "false");
      expect(within(dialog).queryByLabelText(/^Download URL/i)).not.toBeInTheDocument();
      expect(
        within(dialog).queryByLabelText(/^SHA-256 Checksum/i),
      ).not.toBeInTheDocument();
      expect(within(dialog).getByRole("note")).toHaveTextContent("models/loras/");

      nextStatus = 201;
      await user.click(submitBtn);

      await waitFor(() => {
        expect(onPresetImported).toHaveBeenCalledTimes(1);
      });
      expect(onPresetImported).toHaveBeenCalledWith(localImportedPreset);
      expect(onClose).toHaveBeenCalledTimes(1);

      const localSubmitCall = recordedCalls[1];
      expect(localSubmitCall).toBeDefined();
      const submittedBody = localSubmitCall?.body as CustomPresetImportRequest | undefined;
      expect(submittedBody?.lora.download_url).toBeNull();
      expect(submittedBody?.lora.sha256).toBeNull();
      expect(submittedBody?.lora.filename).toBe(
        "wan_cam_handheld_corridor.safetensors",
      );
    });

    it("CameraPresetBrowser displays Import button, Custom badge, and delete button only on custom presets", async () => {
      const user = userEvent.setup();
      const builtInPush = makeCameraPreset({
        id: "dolly_push_in",
        name: "Dolly Push-In",
        is_custom: false,
      });
      const builtInOrbit = makeCameraPreset({
        id: "orbit_arc_left",
        name: "Orbit Arc Left",
        category: "orbit_arc",
        is_custom: false,
      });
      const customPreset = makeCameraPreset({
        id: "steadicam_corridor_follow",
        name: "Steadicam Corridor Follow",
        category: "dolly_track",
        is_custom: true,
        author: "Studio DP",
      });

      const onSelectCategory = vi.fn<(cat: PresetCategory | "all") => void>();
      const onSelectPreset = vi.fn<(preset: CameraPreset) => void>();
      const onOpenImportPreset = vi.fn();
      const onDeleteCustomPreset = vi.fn<(preset: CameraPreset) => void>();

      const { rerender } = render(
        <CameraPresetBrowser
          presets={[builtInPush, builtInOrbit, customPreset]}
          selectedPresetId="dolly_push_in"
          selectedCategory="all"
          onSelectCategory={onSelectCategory}
          onSelectPreset={onSelectPreset}
          onOpenImportPreset={onOpenImportPreset}
          onDeleteCustomPreset={onDeleteCustomPreset}
        />,
      );

      const importBtn = screen.getByRole("button", { name: "Import custom preset" });
      expect(importBtn).toHaveTextContent("Import");
      await user.click(importBtn);
      expect(onOpenImportPreset).toHaveBeenCalledTimes(1);

      // Custom badge appears only on the single custom preset
      expect(screen.getAllByText("Custom")).toHaveLength(1);
      expect(screen.getByText("by Studio DP")).toBeInTheDocument();

      // Built-in presets never render a delete button
      expect(
        screen.queryByRole("button", { name: "Delete custom preset Dolly Push-In" }),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByRole("button", { name: "Delete custom preset Orbit Arc Left" }),
      ).not.toBeInTheDocument();

      // Custom preset renders its delete button and triggers onDeleteCustomPreset
      const deleteCustomBtn = screen.getByRole("button", {
        name: "Delete custom preset Steadicam Corridor Follow",
      });
      await user.click(deleteCustomBtn);
      expect(onDeleteCustomPreset).toHaveBeenCalledTimes(1);
      expect(onDeleteCustomPreset).toHaveBeenCalledWith(customPreset);

      // Deleting state disables the custom delete button with aria-busy
      rerender(
        <CameraPresetBrowser
          presets={[builtInPush, builtInOrbit, customPreset]}
          selectedPresetId="dolly_push_in"
          selectedCategory="all"
          onSelectCategory={onSelectCategory}
          onSelectPreset={onSelectPreset}
          onOpenImportPreset={onOpenImportPreset}
          onDeleteCustomPreset={onDeleteCustomPreset}
          deletingPresetId={customPreset.id}
        />,
      );

      const busyDeleteBtn = screen.getByRole("button", {
        name: "Delete custom preset Steadicam Corridor Follow",
      });
      expect(busyDeleteBtn).toBeDisabled();
      expect(busyDeleteBtn).toHaveAttribute("aria-busy", "true");
    });
  });

  describe("ShotInspector M5 Advanced Controls", () => {
    interface InspectorHarnessProps {
      initialParams?: Partial<ShotParams>;
      hasStartFrame?: boolean;
      activeTierId?: HardwareTierId;
      sourceVideoAsset?: Asset | null;
      onParamsPatch: (patch: Partial<ShotParams>) => void;
      onOpen3DCameraEditor: (targetBackend: "uni3c_3dcam" | "recammaster_v2v") => void;
      onUploadSourceVideo: (file: File) => void;
      onRender: () => void;
    }

    function ShotInspectorHarness({
      initialParams,
      hasStartFrame = true,
      activeTierId = "tier_mid_12g",
      sourceVideoAsset = null,
      onParamsPatch,
      onOpen3DCameraEditor,
      onUploadSourceVideo,
      onRender,
    }: InspectorHarnessProps) {
      const [params, setParams] = useState<ShotParams>(() =>
        makeShotParams(initialParams),
      );
      const [prompt, setPrompt] = useState("Camera glides across neon street");
      const [negativePrompt, setNegativePrompt] = useState("");
      const [seedLocked, setSeedLocked] = useState(false);

      const shot = makeShot({
        start_frame_asset_id: hasStartFrame ? "asset-sf-1" : null,
        params,
      });

      return (
        <ShotInspector
          shot={shot}
          preset={makeCameraPreset()}
          hasStartFrame={hasStartFrame}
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
          onRender={onRender}
          onRerollAndRender={vi.fn()}
          onDuplicateShot={vi.fn()}
          onDownloadLoraAndRender={vi.fn()}
          sourceVideoAsset={sourceVideoAsset}
          onUploadSourceVideo={onUploadSourceVideo}
          onOpen3DCameraEditor={onOpen3DCameraEditor}
          activeTierId={activeTierId}
        />
      );
    }

    it("switches backend to ltx_i2v showing LTX-2.3 2-Stage HD Native AV option, universal Audio Mode controls, and 32px stride badge", async () => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

      render(
        <ShotInspectorHarness
          activeTierId="tier_std_16g"
          onParamsPatch={onParamsPatch}
          onOpen3DCameraEditor={vi.fn()}
          onUploadSourceVideo={vi.fn()}
          onRender={vi.fn()}
        />,
      );

      const backendSelect = screen.getByLabelText(
        "Inference Engine Backend",
      ) as HTMLSelectElement;
      expect(backendSelect.value).toBe("wan22_i2v");
      expect(screen.queryByText("32px stride")).not.toBeInTheDocument();

      const ltxOption = within(backendSelect).getByRole("option", {
        name: "LTX-2.3 2-Stage HD Native AV",
      }) as HTMLOptionElement;
      expect(ltxOption.value).toBe("ltx_i2v");

      const audioModeGroup = screen.getByRole("group", {
        name: "Audio synthesis mode",
      });
      const offBtn = within(audioModeGroup).getByRole("button", { name: "Off" });
      const mmaudioBtn = within(audioModeGroup).getByRole("button", {
        name: "MMAudio SFX",
      });
      const ltxNativeBtn = within(audioModeGroup).getByRole("button", {
        name: "LTX Native AV",
      });

      expect(offBtn).toHaveAttribute("aria-pressed", "true");
      expect(mmaudioBtn).toBeEnabled();
      expect(ltxNativeBtn).toBeDisabled();

      await user.selectOptions(backendSelect, "ltx_i2v");
      expect(onParamsPatch).toHaveBeenCalledWith({ engine_backend: "ltx_i2v" });
      expect(screen.getByText("32px stride")).toBeInTheDocument();
      expect(ltxNativeBtn).toBeEnabled();

      await user.click(ltxNativeBtn);
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        audio_mode: "ltx_native",
        enable_audio: true,
      });
      expect(ltxNativeBtn).toHaveAttribute("aria-pressed", "true");

      await user.click(mmaudioBtn);
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        audio_mode: "mmaudio",
        enable_audio: true,
      });
      expect(mmaudioBtn).toHaveAttribute("aria-pressed", "true");

      await user.click(offBtn);
      expect(onParamsPatch).toHaveBeenLastCalledWith({
        audio_mode: "off",
        enable_audio: false,
      });
      expect(offBtn).toHaveAttribute("aria-pressed", "true");

      expect(
        screen.queryByRole("button", { name: "Edit 3D Camera Path" }),
      ).not.toBeInTheDocument();
    });

    it("switches backend to uni3c_3dcam showing amber VRAM notice on tier_mid_12g and opening 3D camera editor", async () => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();
      const onOpen3DCameraEditor = vi.fn<
        (targetBackend: "uni3c_3dcam" | "recammaster_v2v") => void
      >();

      const { rerender } = render(
        <ShotInspectorHarness
          activeTierId="tier_mid_12g"
          onParamsPatch={onParamsPatch}
          onOpen3DCameraEditor={onOpen3DCameraEditor}
          onUploadSourceVideo={vi.fn()}
          onRender={vi.fn()}
        />,
      );

      const backendSelect = screen.getByLabelText(
        "Inference Engine Backend",
      ) as HTMLSelectElement;
      await user.selectOptions(backendSelect, "uni3c_3dcam");

      expect(onParamsPatch).toHaveBeenCalledWith({ engine_backend: "uni3c_3dcam" });

      const vramNoticeText = screen.getByText(/recommends 16-24 GB\+ VRAM/i);
      const vramNotice = vramNoticeText.closest('[role="status"]');
      expect(vramNotice).not.toBeNull();
      expect(vramNotice).toHaveTextContent("Uni3C 3D Camera Path");
      expect(vramNotice).toHaveTextContent("12 GB");
      expect(vramNotice?.className).toContain("border-l-[#E2A93B]");

      expect(screen.getByText("Default preset trajectory")).toBeInTheDocument();

      const edit3DBtn = screen.getByRole("button", { name: "Edit 3D Camera Path" });
      await user.click(edit3DBtn);
      expect(onOpen3DCameraEditor).toHaveBeenCalledTimes(1);
      expect(onOpen3DCameraEditor).toHaveBeenCalledWith("uni3c_3dcam");

      // On 16 GB+ tier, amber VRAM notice is not shown
      rerender(
        <ShotInspectorHarness
          activeTierId="tier_std_16g"
          onParamsPatch={onParamsPatch}
          onOpen3DCameraEditor={onOpen3DCameraEditor}
          onUploadSourceVideo={vi.fn()}
          onRender={vi.fn()}
        />,
      );
      expect(screen.queryByText(/recommends 16-24 GB\+ VRAM/i)).not.toBeInTheDocument();
    });

    it("switches backend to recammaster_v2v, uploads source video, and gates Render on sourceVideoAsset even with hasStartFrame=false", async () => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();
      const onOpen3DCameraEditor = vi.fn<
        (targetBackend: "uni3c_3dcam" | "recammaster_v2v") => void
      >();
      const onUploadSourceVideo = vi.fn<(file: File) => void>();
      const onRender = vi.fn();

      const { rerender } = render(
        <ShotInspectorHarness
          initialParams={{ engine_backend: "recammaster_v2v" }}
          hasStartFrame={false}
          activeTierId="tier_pro_24g"
          sourceVideoAsset={null}
          onParamsPatch={onParamsPatch}
          onOpen3DCameraEditor={onOpen3DCameraEditor}
          onUploadSourceVideo={onUploadSourceVideo}
          onRender={onRender}
        />,
      );

      expect(screen.getByText("Source Video Clip")).toBeInTheDocument();
      expect(screen.getByText("Required")).toBeInTheDocument();
      expect(
        screen.getByText(
          "Upload a source video clip to enable Re-Camera rendering.",
        ),
      ).toBeInTheDocument();

      const renderBtn = screen.getByRole("button", { name: /Render Take/i });
      expect(renderBtn).toBeDisabled();

      await user.click(screen.getByRole("button", { name: "Edit 3D Camera Path" }));
      expect(onOpen3DCameraEditor).toHaveBeenCalledWith("recammaster_v2v");

      const videoInput = screen.getByLabelText(
        "Upload source video for Re-Camera",
      ) as HTMLInputElement;
      const inputClickSpy = vi.spyOn(videoInput, "click");
      await user.click(screen.getByRole("button", { name: "Upload Source Video" }));
      expect(inputClickSpy).toHaveBeenCalledTimes(1);

      const videoFile = new File(["mp4-binary"], "alley_tracking_raw.mp4", {
        type: "video/mp4",
      });
      await user.upload(videoInput, videoFile);
      expect(onUploadSourceVideo).toHaveBeenCalledTimes(1);
      expect(onUploadSourceVideo).toHaveBeenCalledWith(videoFile);

      // Attach sourceVideoAsset while keeping hasStartFrame=false -> Render enables
      const attachedVideo = makeSourceVideoAsset();
      rerender(
        <ShotInspectorHarness
          initialParams={{ engine_backend: "recammaster_v2v" }}
          hasStartFrame={false}
          activeTierId="tier_pro_24g"
          sourceVideoAsset={attachedVideo}
          onParamsPatch={onParamsPatch}
          onOpen3DCameraEditor={onOpen3DCameraEditor}
          onUploadSourceVideo={onUploadSourceVideo}
          onRender={onRender}
        />,
      );

      expect(screen.getByText("Attached")).toBeInTheDocument();
      expect(screen.getByText("alley_tracking_raw.mp4")).toBeInTheDocument();
      expect(screen.getByText("1280 x 720")).toBeInTheDocument();
      expect(screen.getByText("4.5s")).toBeInTheDocument();
      expect(
        screen.getByRole("button", { name: "Replace Video" }),
      ).toBeInTheDocument();

      const enabledRenderBtn = screen.getByRole("button", {
        name: /Render Take/i,
      });
      expect(enabledRenderBtn).toBeEnabled();
      await user.click(enabledRenderBtn);
      expect(onRender).toHaveBeenCalledTimes(1);
    });

    it("toggles 2x spatial upscale and updates RIFE frame interpolation with exact onParamsChange patches", async () => {
      const user = userEvent.setup();
      const onParamsPatch = vi.fn<(patch: Partial<ShotParams>) => void>();

      render(
        <ShotInspectorHarness
          activeTierId="tier_std_16g"
          onParamsPatch={onParamsPatch}
          onOpen3DCameraEditor={vi.fn()}
          onUploadSourceVideo={vi.fn()}
          onRender={vi.fn()}
        />,
      );

      const upscaleCheckbox = screen.getByRole("checkbox", {
        name: "Enable 2x spatial upscale",
      }) as HTMLInputElement;
      const interpSelect = screen.getByLabelText(
        "Frame Interpolation",
      ) as HTMLSelectElement;

      expect(upscaleCheckbox.checked).toBe(false);
      expect(interpSelect.value).toBe("0");
      expect(screen.queryByText("Active")).not.toBeInTheDocument();

      await user.click(upscaleCheckbox);
      expect(onParamsPatch).toHaveBeenLastCalledWith({ upscale_2x: true });
      expect(upscaleCheckbox.checked).toBe(true);
      expect(screen.getByText("Active")).toBeInTheDocument();

      await user.selectOptions(interpSelect, "48");
      expect(onParamsPatch).toHaveBeenLastCalledWith({ interpolate_fps: 48 });
      expect(interpSelect.value).toBe("48");

      await user.selectOptions(interpSelect, "60");
      expect(onParamsPatch).toHaveBeenLastCalledWith({ interpolate_fps: 60 });

      await user.click(upscaleCheckbox);
      expect(onParamsPatch).toHaveBeenLastCalledWith({ upscale_2x: false });
      expect(upscaleCheckbox.checked).toBe(false);
    });
  });
});
