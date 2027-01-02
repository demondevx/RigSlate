import {
  AlertTriangle,
  Box,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Film,
  Image as ImageIcon,
  Layers,
  Loader2,
  Lock,
  Mic,
  Play,
  RotateCcw,
  Shuffle,
  SlidersHorizontal,
  Unlock,
  Upload,
  Volume2,
  X,
} from "lucide-react";
import {
  type ChangeEvent,
  type KeyboardEvent,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  DEFAULT_KOKORO_VOICES,
  DEFAULT_KOKORO_VOICE_ID,
  synthesizeVoiceover,
} from "../../api/audioClient";
import { toApiErrorPayload } from "../../api/client";
import type {
  AspectRatio,
  Asset,
  AudioMode,
  CameraPreset,
  DurationSec,
  EngineBackend,
  HardwareTierId,
  InterpolateFps,
  LensMm,
  OutputResolution,
  PresetCategory,
  QualityMode,
  Shot,
  ShotParams,
  SpeedCurve,
  UpscaleEngine,
  VisualStyle,
  VoiceoverSynthesizeResponse,
} from "../../types/api";

export interface ShotInspectorProps {
  shot: Shot | null;
  preset: CameraPreset | null;
  hasStartFrame: boolean;
  isRendering: boolean;
  isSaving: boolean;
  prompt: string;
  negativePrompt: string;
  params: ShotParams;
  seedLocked: boolean;
  onPromptChange: (value: string) => void;
  onNegativePromptChange: (value: string) => void;
  onParamsChange: (patch: Partial<ShotParams>) => void;
  onToggleSeedLock: () => void;
  onRandomizeSeed: () => void;
  onOpenPresets: () => void;
  onRender: () => void;
  onRerollAndRender: () => void;
  onDuplicateShot: () => void;
  onDownloadLoraAndRender: () => void;
  loraSizeMb?: number | null;
  loraSizeBytes?: number | null;
  isDownloadingLora?: boolean;
  activeTierLabel?: string;
  sourceVideoAsset?: Asset | null;
  uploadingSourceVideo?: boolean;
  onUploadSourceVideo?: (file: File) => void;
  endFrameAsset?: Asset | null;
  uploadingEndFrame?: boolean;
  onUploadEndFrame?: (file: File) => void;
  onClearEndFrame?: () => void;
  audioAssets?: readonly Asset[];
  uploadingDialogueAudio?: boolean;
  onUploadDialogueAudio?: (file: File) => void;
  onVoiceoverSynthesized?: (asset: Asset) => void;
  onOpen3DCameraEditor?: (targetBackend: "uni3c_3dcam" | "recammaster_v2v") => void;
  activeTierId?: HardwareTierId;
  projectId?: string | null;
  className?: string;
}

const MAX_SEED_VALUE = 2_147_483_647;
const MIN_MOTION_INTENSITY = 0.2;
const MAX_MOTION_INTENSITY = 1.5;

const VISUAL_STYLE_OPTIONS: ReadonlyArray<{
  value: VisualStyle;
  label: string;
  hint: string;
}> = [
  {
    value: "live_action_realism",
    label: "Live-Action Realism",
    hint: "35mm optics, natural skin & textures; filters out anime and CGI.",
  },
  {
    value: "anime_2d",
    label: "Anime / 2D Illustration",
    hint: "Cel-shaded 2D anime art direction; never blocks anime styling.",
  },
  {
    value: "cgi_3d",
    label: "3D Animation / CGI",
    hint: "Feature CGI shaders and volumetric lighting; preserves 3D rendering.",
  },
  {
    value: "cartoon_stylized",
    label: "Cartoon / Stylized",
    hint: "Bold illustrated shapes and stylized color palette.",
  },
  {
    value: "custom_raw",
    label: "Custom / Raw (No Hidden Filters)",
    hint: "Zero hidden style prompts or hidden negative filters.",
  },
];

const ENGINE_BACKEND_OPTIONS: ReadonlyArray<{
  value: EngineBackend;
  label: string;
}> = [
  { value: "wan22_i2v", label: "Wan 2.2 Dual-Expert MoE (720p)" },
  { value: "wan22_s2v", label: "Wan 2.2 S2V (Talking Lip-Sync)" },
  { value: "wan21_i2v", label: "Wan 2.1 14B 720p" },
  { value: "ltx_i2v", label: "LTX-2.3 2-Stage HD Native AV" },
  { value: "uni3c_3dcam", label: "Uni3C 3D Camera Path" },
  { value: "recammaster_v2v", label: "ReCamMaster V2V" },
];

const AUDIO_MODE_OPTIONS: ReadonlyArray<{
  value: AudioMode;
  label: string;
  title: string;
}> = [
  {
    value: "off",
    label: "Off",
    title: "Render silent video without synthesized audio",
  },
  {
    value: "mmaudio",
    label: "MMAudio SFX",
    title: "Universal MMAudio Foley and SFX across all 24 camera presets",
  },
  {
    value: "ltx_native",
    label: "LTX Native AV",
    title: "Native joint audio+video when LTX-2.3 backend is active",
  },
];

const AUTO_EXTEND_OPTIONS: ReadonlyArray<{
  count: number;
  label: string;
  title: string;
}> = [
  { count: 0, label: "1x", title: "Single clip without chaining" },
  { count: 1, label: "2x", title: "2 chained segments" },
  { count: 2, label: "3x", title: "3 chained segments" },
  { count: 5, label: "6x", title: "6 chained segments" },
  {
    count: 11,
    label: "12x (1 min)",
    title: "12 chained segments (~1 min continuous at 5s)",
  },
  {
    count: 35,
    label: "36x (3 min)",
    title: "36 chained segments (~3 min continuous at 5s)",
  },
];

const INTERPOLATE_FPS_OPTIONS: ReadonlyArray<{
  value: InterpolateFps;
  label: string;
}> = [
  { value: 0, label: "Off (Native FPS)" },
  { value: 24, label: "24 fps Cinema (RIFE v4.26)" },
  { value: 48, label: "48 fps HFR (RIFE v4.26)" },
  { value: 60, label: "60 fps Smooth (RIFE v4.26)" },
];

const SPEED_CURVE_OPTIONS: ReadonlyArray<{ value: SpeedCurve; label: string }> = [
  { value: "linear", label: "Linear" },
  { value: "ease_in", label: "Ease-In" },
  { value: "ease_out", label: "Ease-Out" },
  { value: "ease_in_out", label: "Ease-In-Out" },
];

const LENS_OPTIONS: ReadonlyArray<{ value: LensMm; label: string; title: string }> = [
  { value: 24, label: "24mm", title: "24mm Wide" },
  { value: 35, label: "35mm", title: "35mm Standard" },
  { value: 50, label: "50mm", title: "50mm Normal" },
  { value: 85, label: "85mm", title: "85mm Telephoto" },
];

const ASPECT_RATIO_OPTIONS: ReadonlyArray<AspectRatio> = [
  "16:9",
  "9:16",
  "1:1",
  "2.39:1",
];

const DURATION_OPTIONS: ReadonlyArray<DurationSec> = [3, 5];

const QUALITY_OPTIONS: ReadonlyArray<{ value: QualityMode; label: string }> = [
  { value: "fast_draft", label: "Fast Draft" },
  { value: "standard", label: "Standard" },
  { value: "high", label: "High" },
];

const OUTPUT_RESOLUTION_OPTIONS: ReadonlyArray<{
  value: OutputResolution | null;
  key: string;
  label: string;
  title: string;
}> = [
  {
    value: null,
    key: "native",
    label: "Native",
    title: "Use active hardware tier default resolution",
  },
  {
    value: "480p",
    key: "480p",
    label: "480p",
    title: "Render at 480p native resolution",
  },
  {
    value: "720p",
    key: "720p",
    label: "720p",
    title: "Render at 720p HD resolution",
  },
  {
    value: "1080p",
    key: "1080p",
    label: "1080p",
    title: "1080p Full HD via SeedVR2 temporal video upscale",
  },
  {
    value: "2k",
    key: "2k",
    label: "2K",
    title: "2K (2560x1440) via SeedVR2 7B Sharp upscale",
  },
];

const UPSCALE_ENGINE_OPTIONS: ReadonlyArray<{
  value: UpscaleEngine;
  label: string;
}> = [
  { value: "seedvr2_3b", label: "SeedVR2 3B FP8" },
  { value: "seedvr2_7b", label: "SeedVR2 7B Sharp FP8" },
  { value: "realesrgan", label: "Real-ESRGAN x4plus" },
];

const LTX_CAMERA_LORA_DIRECTION_BY_PRESET: Readonly<Record<string, string>> = {
  dolly_push_in: "Zoom In",
  slow_push_in: "Zoom In",
  crash_zoom_in: "Zoom In",
  dolly_zoom_vertigo: "Zoom In",
  vertigo_dolly_zoom: "Zoom In",
  rack_focus_push: "Zoom In",
  follow_behind: "Zoom In",
  macro_push_in: "Zoom In",
  dolly_pull_out: "Zoom Out",
  pull_back_reveal: "Zoom Out",
  crash_zoom_out: "Zoom Out",
  overhead_godseye: "Zoom Out",
  pan_left: "Pan Left",
  truck_left: "Pan Left",
  whip_pan_left: "Pan Left",
  arc_orbit_left: "Pan Left",
  orbit_cw_180: "Pan Left",
  orbit_360_left: "Pan Left",
  orbit_360_hero: "Pan Left",
  bullet_time_freeze: "Pan Left",
  pan_right: "Pan Right",
  truck_right: "Pan Right",
  whip_pan_right: "Pan Right",
  arc_orbit_right: "Pan Right",
  orbit_ccw_180: "Pan Right",
  orbit_360_right: "Pan Right",
  crane_up_reveal: "Tilt Up",
  low_arc_reveal: "Tilt Up",
  tilt_up: "Tilt Up",
  pedestal_up: "Tilt Up",
  jib_up_reveal: "Tilt Up",
  low_angle_rise: "Tilt Up",
  crane_down_land: "Tilt Down",
  fpv_dive: "Tilt Down",
  tilt_down: "Tilt Down",
  pedestal_down: "Tilt Down",
  birds_eye_descend: "Tilt Down",
  overhead_drop: "Tilt Down",
};

const TWO_K_TIER_CAP_NOTICE =
  "2K requires 16 GB+ VRAM tier or Remote/Colab GPU";

const PRESET_CATEGORY_LABELS: Record<PresetCategory, string> = {
  push_pull: "Push / Pull",
  dolly_track: "Dolly / Track",
  orbit_arc: "Orbit / Arc",
  crane_aerial: "Crane / Aerial",
  handheld_rig: "Handheld / Rig",
  stylized_lens: "Stylized / Lens",
};

const TIER_SUMMARY_META: Record<
  HardwareTierId,
  { resolution: string; shortLabel: string }
> = {
  tier_low_8g: { resolution: "480p", shortLabel: "Low 8 GB" },
  tier_mid_12g: { resolution: "480p", shortLabel: "Mid 12 GB" },
  tier_std_16g: { resolution: "720p", shortLabel: "Std 16 GB" },
  tier_pro_24g: { resolution: "720p+", shortLabel: "Pro 24 GB+" },
};

// Preserve native OS dropdown chrome on select controls for consistent accessibility.
const NATIVE_SELECT_CLASSES = [
  "min-h-[44px] sm:min-h-[36px] w-full min-w-0 rounded-xl border border-white/[0.07] bg-[#0B0C10]",
  "px-3 py-1.5 text-xs text-[#F2F4F8] transition-colors [color-scheme:dark]",
  "enabled:hover:border-white/[0.15] enabled:hover:bg-[#0E1016]",
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
  "disabled:cursor-not-allowed disabled:opacity-45",
].join(" ");

const SEGMENT_TRACK_CLASSES =
  "rounded-xl border border-white/[0.06] bg-[#0B0C10] p-1";

const SECONDARY_ACTION_CLASSES = [
  "inline-flex min-h-[42px] sm:min-h-[36px] items-center justify-center gap-1.5 rounded-xl",
  "border border-white/[0.07] bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-[#D8DDE7]",
  "transition-colors select-none",
  "enabled:hover:border-white/[0.14] enabled:hover:bg-white/[0.08] enabled:hover:text-[#F2F4F8]",
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
  "disabled:cursor-not-allowed disabled:opacity-45",
].join(" ");

function isSpeedCurve(value: string): value is SpeedCurve {
  return SPEED_CURVE_OPTIONS.some((option) => option.value === value);
}

function isAspectRatio(value: string): value is AspectRatio {
  return ASPECT_RATIO_OPTIONS.some((ratio) => ratio === value);
}

function isEngineBackend(value: string): value is EngineBackend {
  return ENGINE_BACKEND_OPTIONS.some((option) => option.value === value);
}

function isVisualStyle(value: string): value is VisualStyle {
  return VISUAL_STYLE_OPTIONS.some((option) => option.value === value);
}

function isInterpolateFps(value: number): value is InterpolateFps {
  return INTERPOLATE_FPS_OPTIONS.some((option) => option.value === value);
}

function isUpscaleEngine(value: string): value is UpscaleEngine {
  return UPSCALE_ENGINE_OPTIONS.some((option) => option.value === value);
}

function resolveLtxCameraLoraDirection(presetId: string): string | null {
  if (!presetId) {
    return null;
  }
  return Object.prototype.hasOwnProperty.call(
    LTX_CAMERA_LORA_DIRECTION_BY_PRESET,
    presetId,
  )
    ? (LTX_CAMERA_LORA_DIRECTION_BY_PRESET[presetId] ?? null)
    : null;
}

function formatOutputResolutionLabel(resolution: OutputResolution): string {
  return resolution === "2k" ? "2K" : resolution;
}

function resolvePreviewUrl(previewMedia: string | undefined): string {
  const trimmed = previewMedia?.trim() ?? "";
  if (!trimmed) {
    return "";
  }
  if (
    trimmed.startsWith("/") ||
    trimmed.startsWith("http://") ||
    trimmed.startsWith("https://") ||
    trimmed.startsWith("data:") ||
    trimmed.startsWith("blob:")
  ) {
    return trimmed;
  }
  return `/${trimmed}`;
}

function extractFilename(relPath: string, fallback = "source_video.mp4"): string {
  const segments = relPath.split(/[\\/]/);
  const last = segments[segments.length - 1]?.trim();
  return last && last.length > 0 ? last : fallback;
}

function formatAssetResolution(
  width: number | null,
  height: number | null,
): string {
  if (
    typeof width === "number" &&
    typeof height === "number" &&
    Number.isFinite(width) &&
    Number.isFinite(height) &&
    width > 0 &&
    height > 0
  ) {
    return `${Math.round(width)} x ${Math.round(height)}`;
  }
  return "Unknown resolution";
}

function formatDurationMs(durationMs: number | null): string {
  if (
    typeof durationMs === "number" &&
    Number.isFinite(durationMs) &&
    durationMs > 0
  ) {
    return `${(durationMs / 1000).toFixed(1)}s`;
  }
  return "--";
}

function resolveDownloadSizeMb(
  loraSizeMb?: number | null,
  loraSizeBytes?: number | null,
): number | null {
  if (
    typeof loraSizeMb === "number" &&
    Number.isFinite(loraSizeMb) &&
    loraSizeMb > 0
  ) {
    return Math.round(loraSizeMb);
  }
  if (
    typeof loraSizeBytes === "number" &&
    Number.isFinite(loraSizeBytes) &&
    loraSizeBytes > 0
  ) {
    return Math.max(1, Math.round(loraSizeBytes / (1024 * 1024)));
  }
  return null;
}

function resolveOutputSummary(
  activeTierId: HardwareTierId | undefined,
  activeTierLabel: string | undefined,
  outputResolution: OutputResolution | null | undefined,
): {
  resolution: string;
  nativeResolution: string;
  tierText: string | null;
  isUpscaled: boolean;
} {
  let nativeResolution = "480p";
  let tierText: string | null = null;

  if (activeTierId && activeTierId in TIER_SUMMARY_META) {
    const meta = TIER_SUMMARY_META[activeTierId];
    nativeResolution = meta.resolution;
    tierText = meta.shortLabel;
  } else if (activeTierLabel) {
    const normalized = activeTierLabel.toLowerCase();
    nativeResolution = normalized.includes("720p+")
      ? "720p+"
      : normalized.includes("720p")
        ? "720p"
        : "480p";
    const cleanedTier = activeTierLabel.replace(/\s*\([^)]*\)\s*/g, "").trim();
    tierText = cleanedTier || activeTierLabel;
  }

  if (outputResolution) {
    return {
      resolution: formatOutputResolutionLabel(outputResolution),
      nativeResolution,
      tierText,
      isUpscaled: outputResolution === "1080p" || outputResolution === "2k",
    };
  }

  return {
    resolution: nativeResolution,
    nativeResolution,
    tierText,
    isUpscaled: false,
  };
}

export function ShotInspector({
  shot,
  preset,
  hasStartFrame,
  isRendering,
  isSaving,
  prompt,
  negativePrompt,
  params,
  seedLocked,
  onPromptChange,
  onNegativePromptChange,
  onParamsChange,
  onToggleSeedLock,
  onRandomizeSeed,
  onOpenPresets,
  onRender,
  onRerollAndRender,
  onDuplicateShot,
  onDownloadLoraAndRender,
  loraSizeMb,
  loraSizeBytes,
  isDownloadingLora = false,
  activeTierLabel,
  sourceVideoAsset = null,
  uploadingSourceVideo = false,
  onUploadSourceVideo,
  endFrameAsset = null,
  uploadingEndFrame = false,
  onUploadEndFrame,
  onClearEndFrame,
  audioAssets = [],
  uploadingDialogueAudio = false,
  onUploadDialogueAudio,
  onVoiceoverSynthesized,
  onOpen3DCameraEditor,
  activeTierId,
  projectId,
  className = "",
}: ShotInspectorProps) {
  const baseId = useId();
  const subjectHeadingId = `${baseId}-subject-heading`;
  const promptId = `${baseId}-prompt`;
  const negativeToggleId = `${baseId}-negative-toggle`;
  const negativePanelId = `${baseId}-negative-panel`;
  const negativePromptId = `${baseId}-negative-prompt`;
  const visualStyleHeadingId = `${baseId}-visual-style-heading`;
  const visualStyleId = `${baseId}-visual-style`;
  const subtleFilmGrainId = `${baseId}-subtle-film-grain`;
  const cameraHeadingId = `${baseId}-camera-heading`;
  const engineHeadingId = `${baseId}-engine-heading`;
  const engineBackendId = `${baseId}-engine-backend`;
  const dialogueAudioSelectId = `${baseId}-dialogue-audio-select`;
  const audioHeadingId = `${baseId}-audio-heading`;
  const audioPromptId = `${baseId}-audio-prompt`;
  const voVoiceSelectId = `${baseId}-vo-voice-select`;
  const voLineInputId = `${baseId}-vo-line-input`;
  const motionIntensityId = `${baseId}-motion-intensity`;
  const speedCurveId = `${baseId}-speed-curve`;
  const outputHeadingId = `${baseId}-output-heading`;
  const aspectRatioId = `${baseId}-aspect-ratio`;
  const upscaleEngineId = `${baseId}-upscale-engine`;
  const seedInputId = `${baseId}-seed`;
  const upscale2xId = `${baseId}-upscale-2x`;
  const interpolateFpsId = `${baseId}-interpolate-fps`;
  const interpolateFpsHelperId = `${baseId}-interpolate-fps-helper`;

  const sourceVideoInputRef = useRef<HTMLInputElement | null>(null);
  const endFrameInputRef = useRef<HTMLInputElement | null>(null);
  const dialogueAudioInputRef = useRef<HTMLInputElement | null>(null);
  const voAbortRef = useRef<AbortController | null>(null);
  const engineBackendRef = useRef<EngineBackend>(params.engine_backend);
  engineBackendRef.current = params.engine_backend;

  const [negativeOpen, setNegativeOpen] = useState<boolean>(
    () => negativePrompt.trim().length > 0,
  );
  const [failedPreviewUrl, setFailedPreviewUrl] = useState<string | null>(null);
  const [voVoiceId, setVoVoiceId] = useState<string>(DEFAULT_KOKORO_VOICE_ID);
  const [voLine, setVoLine] = useState<string>("");
  const [voSynthesizing, setVoSynthesizing] = useState<boolean>(false);
  const [voResult, setVoResult] = useState<VoiceoverSynthesizeResponse | null>(
    null,
  );
  const [voError, setVoError] = useState<string | null>(null);

  const effectiveProjectId =
    projectId !== undefined ? projectId : (shot?.project_id ?? null);

  useEffect(() => {
    voAbortRef.current?.abort();
    voAbortRef.current = null;
    setVoSynthesizing(false);
    setVoResult(null);
    setVoError(null);
  }, [shot?.id, effectiveProjectId]);

  useEffect(() => {
    return () => {
      voAbortRef.current?.abort();
      voAbortRef.current = null;
    };
  }, []);

  const controlsDisabled = shot === null;
  const isWan22I2v = params.engine_backend === "wan22_i2v";
  const isWan22S2v = params.engine_backend === "wan22_s2v";
  const isRecamMaster = params.engine_backend === "recammaster_v2v";
  const isAdvanced3DBackend =
    params.engine_backend === "uni3c_3dcam" ||
    params.engine_backend === "recammaster_v2v";
  const isLowOrMidTier =
    activeTierId === "tier_low_8g" || activeTierId === "tier_mid_12g";
  const showAdvancedVramNotice = isAdvanced3DBackend && isLowOrMidTier;
  const hasSourceVideo = Boolean(
    sourceVideoAsset || params.source_video_asset_id,
  );
  const selectedDialogueAudioId = params.dialogue_audio_asset_id ?? "";
  const hasDialogueAudio = selectedDialogueAudioId.length > 0;
  const canRender =
    shot !== null &&
    !isRendering &&
    (isRecamMaster
      ? hasSourceVideo
      : isWan22S2v
        ? hasStartFrame && hasDialogueAudio
        : hasStartFrame);

  const availableDialogueAudioAssets = useMemo(() => {
    const seen = new Set<string>();
    const list: Asset[] = [];
    if (voResult?.asset && !seen.has(voResult.asset.id)) {
      seen.add(voResult.asset.id);
      list.push(voResult.asset);
    }
    for (const asset of audioAssets) {
      if (
        (asset.kind === "voiceover" || asset.kind === "music") &&
        !seen.has(asset.id)
      ) {
        seen.add(asset.id);
        list.push(asset);
      }
    }
    return list;
  }, [audioAssets, voResult]);

  const selectedDialogueAsset = useMemo(
    () =>
      selectedDialogueAudioId
        ? (availableDialogueAudioAssets.find(
            (asset) => asset.id === selectedDialogueAudioId,
          ) ?? null)
        : null,
    [availableDialogueAudioAssets, selectedDialogueAudioId],
  );
  const hasUnknownSelectedDialogueId =
    selectedDialogueAudioId.length > 0 && selectedDialogueAsset === null;
  const hasNegativePrompt = negativePrompt.trim().length > 0;
  const trajectoryFrameCount = Array.isArray(params.camera_trajectory)
    ? params.camera_trajectory.length
    : 0;
  const hasCustomTrajectory = trajectoryFrameCount > 0;
  const hasPostRenderEnhancement =
    Boolean(params.upscale_2x) || params.interpolate_fps > 0;

  const rawVisualStyle = params.visual_style ?? shot?.params.visual_style;
  const visualStyle: VisualStyle =
    typeof rawVisualStyle === "string" && isVisualStyle(rawVisualStyle)
      ? rawVisualStyle
      : "custom_raw";

  const subtleFilmGrain = Boolean(
    params.subtle_film_grain ?? shot?.params.subtle_film_grain ?? false,
  );

  const activeVisualStyleHint =
    VISUAL_STYLE_OPTIONS.find((option) => option.value === visualStyle)?.hint ??
    "Zero hidden style prompts or hidden negative filters.";

  const audioMode: AudioMode =
    params.audio_mode ??
    (params.enable_audio
      ? params.engine_backend === "ltx_i2v"
        ? "ltx_native"
        : "mmaudio"
      : "off");

  const autoExtendCount =
    typeof params.auto_extend_count === "number" &&
    Number.isInteger(params.auto_extend_count) &&
    params.auto_extend_count >= 0
      ? params.auto_extend_count
      : 0;

  const chainedTotalSeconds = (autoExtendCount + 1) * params.duration_sec;
  const autoExtendSummary =
    autoExtendCount === 0
      ? "Single clip"
      : chainedTotalSeconds >= 60
        ? `~${Math.floor(chainedTotalSeconds / 60)}m ${String(chainedTotalSeconds % 60).padStart(2, "0")}s chained`
        : `~${chainedTotalSeconds}s chained`;

  const presetNeedsDownload =
    preset !== null &&
    (preset.readiness === "missing_lora" ||
      preset.readiness === "missing_base_model");

  const resolvedSizeMb = resolveDownloadSizeMb(loraSizeMb, loraSizeBytes);
  const downloadCtaLabel =
    resolvedSizeMb !== null
      ? `Download Camera LoRA (${resolvedSizeMb} MB) & Render`
      : "Download Camera LoRA & Render";

  const clampedMotionIntensity = Math.min(
    MAX_MOTION_INTENSITY,
    Math.max(MIN_MOTION_INTENSITY, params.motion_intensity),
  );

  const previewUrl = resolvePreviewUrl(preset?.preview_media);
  const hasPreviewError = Boolean(previewUrl) && failedPreviewUrl === previewUrl;
  const presetDisplayName = preset?.name ?? shot?.preset_id ?? "None selected";
  const readinessDotClass =
    preset === null
      ? "bg-[#7E8594]"
      : preset.readiness === "ready"
        ? "bg-[#3FB97C]"
        : "bg-[#E2A93B]";
  const readinessStatusLabel =
    preset === null
      ? "No rig"
      : preset.readiness === "ready"
        ? "Ready"
        : "LoRA needed";

  const outputSummary = resolveOutputSummary(
    activeTierId,
    activeTierLabel,
    params.output_resolution,
  );
  const selectedOutputResolution: OutputResolution | null =
    params.output_resolution ?? null;
  const showUpscalerModelSelect =
    selectedOutputResolution === "1080p" || selectedOutputResolution === "2k";
  const defaultUpscaleEngine: UpscaleEngine =
    selectedOutputResolution === "2k" && !isLowOrMidTier
      ? "seedvr2_7b"
      : "seedvr2_3b";
  const effectiveUpscaleEngine: UpscaleEngine =
    params.upscale_engine &&
    !(isLowOrMidTier && params.upscale_engine === "seedvr2_7b")
      ? params.upscale_engine
      : defaultUpscaleEngine;
  const activePresetId = preset?.id ?? shot?.preset_id ?? "";
  const ltxCameraDirection =
    params.engine_backend === "ltx_i2v"
      ? resolveLtxCameraLoraDirection(activePresetId)
      : null;

  const handleTextareaKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && canRender) {
      event.preventDefault();
      event.stopPropagation();
      onRender();
    }
  };

  const handleMotionIntensityChange = (event: ChangeEvent<HTMLInputElement>) => {
    const parsed = Number.parseFloat(event.target.value);
    if (Number.isFinite(parsed)) {
      onParamsChange({ motion_intensity: parsed });
    }
  };

  const handleSpeedCurveChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const value = event.target.value;
    if (isSpeedCurve(value)) {
      onParamsChange({ speed_curve: value });
    }
  };

  const handleAspectRatioChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const value = event.target.value;
    if (isAspectRatio(value)) {
      onParamsChange({ aspect_ratio: value });
    }
  };

  const handleSeedInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const trimmed = event.target.value.trim();
    if (trimmed.length === 0) {
      onParamsChange({ seed: null });
      return;
    }
    const parsed = Number.parseInt(trimmed, 10);
    if (Number.isFinite(parsed) && parsed >= 0) {
      onParamsChange({ seed: Math.min(parsed, MAX_SEED_VALUE) });
    }
  };

  const handleEngineBackendChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const value = event.target.value;
    if (isEngineBackend(value)) {
      if (value !== "ltx_i2v" && audioMode === "ltx_native") {
        onParamsChange({
          engine_backend: value,
          audio_mode: "mmaudio",
          enable_audio: true,
        });
      } else {
        onParamsChange({ engine_backend: value });
      }
    }
  };

  const handleAudioModeChange = (nextMode: AudioMode) => {
    if (nextMode === "ltx_native" && params.engine_backend !== "ltx_i2v") {
      return;
    }
    onParamsChange({
      audio_mode: nextMode,
      enable_audio: nextMode !== "off",
    });
  };

  const handleOpen3DCameraEditor = () => {
    if (
      params.engine_backend === "uni3c_3dcam" ||
      params.engine_backend === "recammaster_v2v"
    ) {
      onOpen3DCameraEditor?.(params.engine_backend);
    }
  };

  const handleTriggerSourceVideoUpload = () => {
    sourceVideoInputRef.current?.click();
  };

  const handleSourceVideoFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      onUploadSourceVideo?.(file);
    }
    event.target.value = "";
  };

  const handleTriggerEndFrameUpload = () => {
    endFrameInputRef.current?.click();
  };

  const handleEndFrameFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      onUploadEndFrame?.(file);
    }
    event.target.value = "";
  };

  const handleTriggerDialogueAudioUpload = () => {
    dialogueAudioInputRef.current?.click();
  };

  const handleDialogueAudioFileChange = (
    event: ChangeEvent<HTMLInputElement>,
  ) => {
    const file = event.target.files?.[0];
    if (file) {
      onUploadDialogueAudio?.(file);
    }
    event.target.value = "";
  };

  const handleDialogueAudioSelectChange = (
    event: ChangeEvent<HTMLSelectElement>,
  ) => {
    const value = event.target.value;
    onParamsChange({ dialogue_audio_asset_id: value.length > 0 ? value : null });
  };

  const handleUpscaleChange = (event: ChangeEvent<HTMLInputElement>) => {
    onParamsChange({ upscale_2x: event.target.checked });
  };

  const handleVisualStyleChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const value = event.target.value;
    if (isVisualStyle(value)) {
      onParamsChange({ visual_style: value });
    }
  };

  const handleSubtleFilmGrainChange = (event: ChangeEvent<HTMLInputElement>) => {
    onParamsChange({ subtle_film_grain: event.target.checked });
  };

  const handleInterpolateFpsChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const parsed = Number.parseInt(event.target.value, 10);
    if (isInterpolateFps(parsed)) {
      onParamsChange({ interpolate_fps: parsed });
    }
  };

  const handleOutputResolutionChange = (
    nextResolution: OutputResolution | null,
  ) => {
    if (nextResolution === "2k" && isLowOrMidTier) {
      return;
    }
    if (
      nextResolution === "1080p" &&
      isLowOrMidTier &&
      params.upscale_engine === "seedvr2_7b"
    ) {
      onParamsChange({
        output_resolution: nextResolution,
        upscale_engine: "seedvr2_3b",
      });
      return;
    }
    onParamsChange({ output_resolution: nextResolution });
  };

  const handleUpscaleEngineChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const value = event.target.value;
    if (isUpscaleEngine(value)) {
      if (value === "seedvr2_7b" && isLowOrMidTier) {
        return;
      }
      onParamsChange({ upscale_engine: value });
    }
  };

  const handleSynthesizeLine = async () => {
    const trimmed = voLine.trim();
    if (!effectiveProjectId || trimmed.length === 0 || voSynthesizing) {
      return;
    }
    voAbortRef.current?.abort();
    const controller = new AbortController();
    voAbortRef.current = controller;
    setVoSynthesizing(true);
    setVoError(null);
    try {
      const response = await synthesizeVoiceover(
        effectiveProjectId,
        {
          script: trimmed,
          voice_id: voVoiceId,
          title: shot?.title ?? null,
        },
        controller.signal,
      );
      if (!controller.signal.aborted) {
        setVoResult(response);
        onVoiceoverSynthesized?.(response.asset);
        if (engineBackendRef.current === "wan22_s2v") {
          onParamsChange({ dialogue_audio_asset_id: response.asset.id });
        }
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      if (!controller.signal.aborted) {
        setVoError(toApiErrorPayload(error).message);
      }
    } finally {
      if (voAbortRef.current === controller) {
        voAbortRef.current = null;
      }
      if (!controller.signal.aborted) {
        setVoSynthesizing(false);
      }
    }
  };

  return (
    <div
      className={[
        "flex h-full min-h-0 flex-col bg-[#111318]",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-white/[0.06] px-3.5 py-2.5">
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-xs font-semibold tracking-tight text-[#F2F4F8]">
            Shot Inspector
          </h2>
          <p className="mt-0.5 truncate text-[11px] leading-tight text-[#8E95A4]">
            {shot ? shot.title : "No active shot"}
          </p>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {isSaving ? (
            <span
              aria-live="polite"
              className="inline-flex items-center gap-1.5 rounded-full bg-white/[0.06] px-2 py-0.5 text-[11px] font-medium text-[#C8CEDB]"
            >
              <Loader2 className="h-3 w-3 animate-spin text-[#E05A2B]" aria-hidden="true" />
              <span>Saving</span>
            </span>
          ) : (
            <SlidersHorizontal
              className="h-3.5 w-3.5 text-[#7E8594]"
              aria-hidden="true"
            />
          )}
        </div>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto px-3.5 py-3.5">
        <section aria-label="Active camera rig" className="space-y-0">
          <div className="group overflow-hidden rounded-xl border border-white/[0.07] bg-[#171A21]">
            <div className="relative h-[108px] w-full overflow-hidden bg-[#0B0C10]">
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top_right,rgba(224,90,43,0.22),transparent_58%),linear-gradient(145deg,#1D212B_0%,#0E1015_100%)]"
              />

              {previewUrl && !hasPreviewError && (
                <video
                  muted
                  loop
                  playsInline
                  preload="metadata"
                  src={previewUrl}
                  aria-hidden="true"
                  onError={() => setFailedPreviewUrl(previewUrl)}
                  onLoadedData={(event) => {
                    const video = event.currentTarget;
                    video.muted = true;
                    // Start muted loop only after media data loads so non-media test runtimes stay silent.
                    const playPromise = video.play();
                    if (
                      playPromise !== undefined &&
                      typeof playPromise.catch === "function"
                    ) {
                      playPromise.catch(() => {});
                    }
                  }}
                  className="absolute inset-0 h-full w-full object-cover opacity-70 transition-transform duration-500 group-hover:scale-[1.03]"
                />
              )}

              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#111318] via-[#111318]/65 to-[#0B0C10]/25"
              />

              <div className="absolute inset-x-3 top-2.5 flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-[#0B0C10]/70 px-2 py-0.5 text-[10px] font-medium text-[#D8DDE7] backdrop-blur-sm">
                  <span
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${readinessDotClass}`}
                    aria-hidden="true"
                  />
                  <span>{readinessStatusLabel}</span>
                </span>

                <button
                  type="button"
                  onClick={onOpenPresets}
                  title="Open camera preset library"
                  className={[
                    "inline-flex min-h-[28px] items-center rounded-full border border-white/[0.12] bg-[#0B0C10]/70 px-2.5 text-[11px] font-medium text-[#F2F4F8]",
                    "backdrop-blur-sm transition-colors hover:border-white/[0.24] hover:bg-[#1E222D]/90",
                    "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                  ].join(" ")}
                >
                  Change
                </button>
              </div>

              <div className="absolute inset-x-3 bottom-2.5 flex items-end justify-between gap-2">
                <div className="min-w-0 flex-1">
                  <p className="truncate text-[14px] font-semibold leading-tight tracking-tight text-[#F2F4F8]">
                    {presetDisplayName}
                  </p>
                  <p className="mt-0.5 flex items-center gap-1.5 truncate text-[11px] text-[#A6AEBD]">
                    <span className="truncate">
                      {preset ? PRESET_CATEGORY_LABELS[preset.category] : "Camera preset"}
                    </span>
                    <span className="text-white/25" aria-hidden="true">
                      &middot;
                    </span>
                    <span className="font-mono-tabular shrink-0 text-[#D8DDE7]">
                      {params.lens_mm}mm
                    </span>
                  </p>
                </div>
              </div>
            </div>

            {presetNeedsDownload && preset && (
              <div className="space-y-2 border-t border-[#E2A93B]/25 bg-[#E2A93B]/[0.07] px-3 py-2.5">
                <p className="text-[11px] leading-snug text-[#F0C05E]">
                  {preset.readiness === "missing_lora"
                    ? preset.lora.filename
                      ? `Camera LoRA ${preset.lora.filename} is not cached locally.`
                      : "Required camera LoRA is not cached locally."
                    : "Base inference weights required by this preset are not cached locally."}
                </p>
                <button
                  type="button"
                  disabled={isRendering || isDownloadingLora}
                  aria-busy={isDownloadingLora || undefined}
                  onClick={onDownloadLoraAndRender}
                  className={[
                    "inline-flex min-h-[40px] sm:min-h-[36px] w-full items-center justify-center gap-1.5 rounded-lg px-3 py-2",
                    "bg-[#E2A93B] text-xs font-semibold leading-tight text-[#0E0F12] transition-colors",
                    "enabled:hover:bg-[#EBB852] enabled:active:bg-[#D29A2E]",
                    "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F2F4F8]",
                    "disabled:cursor-not-allowed disabled:opacity-50",
                  ].join(" ")}
                >
                  {isDownloadingLora ? (
                    <Loader2
                      className="h-3.5 w-3.5 shrink-0 animate-spin"
                      aria-hidden="true"
                    />
                  ) : (
                    <Download
                      className="h-3.5 w-3.5 shrink-0"
                      aria-hidden="true"
                    />
                  )}
                  <span>{downloadCtaLabel}</span>
                </button>
              </div>
            )}
          </div>
        </section>

        <section aria-labelledby={subjectHeadingId} className="space-y-2">
          <label
            id={subjectHeadingId}
            htmlFor={promptId}
            className="block text-xs font-medium text-[#9CA3B2]"
          >
            Subject Motion
          </label>

          <div className="rounded-xl border border-white/[0.07] bg-[#0B0C10] transition-colors focus-within:border-[#E05A2B]/60">
            <textarea
              id={promptId}
              rows={3}
              value={prompt}
              disabled={controlsDisabled}
              onChange={(event) => onPromptChange(event.target.value)}
              onKeyDown={handleTextareaKeyDown}
              placeholder="Describe subject movement, atmosphere, and lighting continuity..."
              className={[
                "min-h-[82px] w-full resize-y rounded-t-xl bg-transparent px-3 pt-2.5 pb-1",
                "text-xs leading-relaxed text-[#F2F4F8] placeholder:text-[#8E96A8]",
                "focus-visible:outline-2 focus-visible:outline-[#E05A2B]",
                "disabled:cursor-not-allowed disabled:opacity-45",
              ].join(" ")}
            />
            <div className="flex items-center justify-end px-3 pt-0.5 pb-2">
              <span className="font-mono-tabular text-[10px] text-[#788090]">
                {prompt.length} chars
              </span>
            </div>
          </div>

          <div className="space-y-1.5">
            <button
              id={negativeToggleId}
              type="button"
              aria-expanded={negativeOpen}
              aria-controls={negativePanelId}
              disabled={controlsDisabled}
              onClick={() => setNegativeOpen((open) => !open)}
              className={[
                "flex min-h-[34px] w-full items-center justify-between gap-2 rounded-lg px-1 py-1 text-left",
                "text-xs font-medium text-[#8E95A4] transition-colors",
                "enabled:hover:text-[#F2F4F8]",
                "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                "disabled:cursor-not-allowed disabled:opacity-45",
              ].join(" ")}
            >
              <span className="flex items-center gap-1.5">
                {negativeOpen ? (
                  <ChevronDown className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                )}
                <span>Negative Prompt</span>
              </span>
              {hasNegativePrompt && (
                <span className="font-mono-tabular rounded-full bg-white/[0.06] px-2 py-0.5 text-[10px] font-medium text-[#C8CEDB]">
                  Set
                </span>
              )}
            </button>

            {negativeOpen && (
              <div
                id={negativePanelId}
                role="region"
                aria-labelledby={negativeToggleId}
              >
                <label htmlFor={negativePromptId} className="sr-only">
                  Negative Prompt
                </label>
                <textarea
                  id={negativePromptId}
                  rows={2}
                  value={negativePrompt}
                  disabled={controlsDisabled}
                  onChange={(event) => onNegativePromptChange(event.target.value)}
                  onKeyDown={handleTextareaKeyDown}
                  placeholder="Artifacts to suppress (flicker, morphing, camera jitter, distortion)..."
                  className={[
                    "min-h-[62px] w-full resize-y rounded-xl border border-white/[0.07] bg-[#0B0C10] px-3 py-2",
                    "text-xs leading-relaxed text-[#F2F4F8] placeholder:text-[#687080]",
                    "transition-colors enabled:hover:border-white/[0.14] focus:border-[#E05A2B]/60",
                    "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                    "disabled:cursor-not-allowed disabled:opacity-45",
                  ].join(" ")}
                />
              </div>
            )}
          </div>
        </section>

        <section
          aria-labelledby={visualStyleHeadingId}
          className="space-y-2.5 border-t border-white/[0.06] pt-4"
        >
          <div className="space-y-1.5">
            <label
              id={visualStyleHeadingId}
              htmlFor={visualStyleId}
              className="block text-xs font-medium text-[#9CA3B2]"
            >
              Visual Style
            </label>
            <select
              id={visualStyleId}
              data-testid="inspector-visual-style-select"
              value={visualStyle}
              disabled={controlsDisabled}
              onChange={handleVisualStyleChange}
              className={NATIVE_SELECT_CLASSES}
            >
              {VISUAL_STYLE_OPTIONS.map((option) => (
                <option
                  key={option.value}
                  value={option.value}
                  className="bg-[#171A21] text-[#F2F4F8]"
                >
                  {option.label}
                </option>
              ))}
            </select>
            <p className="text-[11px] leading-snug text-[#9CA3B2]">
              {activeVisualStyleHint}
            </p>
          </div>

          {visualStyle === "live_action_realism" && (
            <label
              htmlFor={subtleFilmGrainId}
              className={[
                "flex min-h-[44px] sm:min-h-[40px] items-center justify-between gap-2 rounded-xl border border-white/[0.06] bg-[#0B0C10] px-3 py-2",
                "text-xs text-[#F2F4F8] transition-colors",
                controlsDisabled
                  ? "cursor-not-allowed opacity-45"
                  : "cursor-pointer hover:border-white/[0.14]",
              ].join(" ")}
            >
              <span className="min-w-0 select-none">
                <span className="block font-medium leading-tight">
                  Subtle 35mm Film Grain
                </span>
                <span className="block text-[10px] text-[#9CA3B2]">
                  Adds fine 35mm texture to live-action renders
                </span>
              </span>
              <input
                id={subtleFilmGrainId}
                type="checkbox"
                data-testid="inspector-film-grain-toggle"
                aria-label="Subtle 35mm Film Grain"
                checked={subtleFilmGrain}
                disabled={controlsDisabled}
                onChange={handleSubtleFilmGrainChange}
                className={[
                  "h-4 w-4 shrink-0 cursor-pointer rounded border-white/20 bg-[#171A21] accent-[#E5A00D]",
                  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                  "disabled:cursor-not-allowed",
                ].join(" ")}
              />
            </label>
          )}
        </section>

        <section
          aria-labelledby={cameraHeadingId}
          className="space-y-3.5 border-t border-white/[0.06] pt-4"
        >
          <h3
            id={cameraHeadingId}
            className="text-xs font-medium text-[#9CA3B2]"
          >
            Camera Optics &amp; Motion
          </h3>

          <div className="space-y-1">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor={motionIntensityId} className="text-xs text-[#D8DDE7]">
                Motion Intensity
              </label>
              <output
                htmlFor={motionIntensityId}
                className="font-mono-tabular rounded-md bg-white/[0.05] px-1.5 py-0.5 text-[11px] font-medium text-[#F2F4F8]"
              >
                {params.motion_intensity.toFixed(2)}
              </output>
            </div>
            <input
              id={motionIntensityId}
              type="range"
              min={MIN_MOTION_INTENSITY}
              max={MAX_MOTION_INTENSITY}
              step={0.05}
              value={clampedMotionIntensity}
              disabled={controlsDisabled}
              onChange={handleMotionIntensityChange}
              className={[
                "min-h-[36px] sm:min-h-[30px] w-full cursor-pointer accent-[#E05A2B]",
                "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                "disabled:cursor-not-allowed disabled:opacity-45",
              ].join(" ")}
            />
            <div className="font-mono-tabular flex justify-between text-[10px] text-[#788090]">
              <span>0.20 Subtle</span>
              <span>1.50 Dynamic</span>
            </div>
          </div>

          <div className="space-y-1.5">
            <label htmlFor={speedCurveId} className="block text-xs text-[#D8DDE7]">
              Speed Curve
            </label>
            <select
              id={speedCurveId}
              value={params.speed_curve}
              disabled={controlsDisabled}
              onChange={handleSpeedCurveChange}
              className={NATIVE_SELECT_CLASSES}
            >
              {SPEED_CURVE_OPTIONS.map((option) => (
                <option
                  key={option.value}
                  value={option.value}
                  className="bg-[#171A21] text-[#F2F4F8]"
                >
                  {option.label}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5">
            <span className="block text-xs text-[#D8DDE7]">Focal Lens</span>
            <div
              role="group"
              aria-label="Focal lens"
              className={`grid grid-cols-4 gap-1 ${SEGMENT_TRACK_CLASSES}`}
            >
              {LENS_OPTIONS.map((lens) => {
                const selected = params.lens_mm === lens.value;
                return (
                  <button
                    key={lens.value}
                    type="button"
                    title={lens.title}
                    disabled={controlsDisabled}
                    aria-pressed={selected}
                    onClick={() => onParamsChange({ lens_mm: lens.value })}
                    className={[
                      "font-mono-tabular min-h-[38px] sm:min-h-[32px] rounded-lg text-xs font-medium transition-colors",
                      "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                      "disabled:cursor-not-allowed disabled:opacity-45",
                      selected
                        ? "bg-[#222631] text-[#F2F4F8] shadow-sm"
                        : "bg-transparent text-[#8E95A4] enabled:hover:bg-white/[0.04] enabled:hover:text-[#ECEEF2]",
                    ].join(" ")}
                  >
                    {lens.label}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        <section
          aria-labelledby={outputHeadingId}
          className="space-y-3.5 border-t border-white/[0.06] pt-4"
        >
          <h3
            id={outputHeadingId}
            className="text-xs font-medium text-[#9CA3B2]"
          >
            Output &amp; Timing
          </h3>

          <div className="grid grid-cols-2 gap-2.5">
            <div className="space-y-1.5">
              <label htmlFor={aspectRatioId} className="block text-xs text-[#D8DDE7]">
                Aspect Ratio
              </label>
              <select
                id={aspectRatioId}
                value={params.aspect_ratio}
                disabled={controlsDisabled}
                onChange={handleAspectRatioChange}
                className={`font-mono-tabular ${NATIVE_SELECT_CLASSES}`}
              >
                {ASPECT_RATIO_OPTIONS.map((ratio) => (
                  <option
                    key={ratio}
                    value={ratio}
                    className="bg-[#171A21] text-[#F2F4F8]"
                  >
                    {ratio}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <span className="block text-xs text-[#D8DDE7]">Duration</span>
              <div
                role="group"
                aria-label="Duration"
                className={`grid grid-cols-2 gap-1 ${SEGMENT_TRACK_CLASSES}`}
              >
                {DURATION_OPTIONS.map((sec) => {
                  const selected = params.duration_sec === sec;
                  return (
                    <button
                      key={sec}
                      type="button"
                      disabled={controlsDisabled}
                      aria-pressed={selected}
                      onClick={() => onParamsChange({ duration_sec: sec })}
                      className={[
                        "font-mono-tabular min-h-[32px] sm:min-h-[26px] rounded-lg text-xs font-medium transition-colors",
                        "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                        "disabled:cursor-not-allowed disabled:opacity-45",
                        selected
                          ? "bg-[#222631] text-[#F2F4F8] shadow-sm"
                          : "bg-transparent text-[#8E95A4] enabled:hover:bg-white/[0.04] enabled:hover:text-[#ECEEF2]",
                      ].join(" ")}
                    >
                      {sec}s
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="block text-xs text-[#D8DDE7]">
                Output Resolution
              </span>
              <span className="font-mono-tabular rounded-full bg-white/[0.06] px-2 py-0.5 text-[10px] font-medium text-[#A6AEBD]">
                {selectedOutputResolution === null
                  ? `Tier: ${outputSummary.nativeResolution}`
                  : selectedOutputResolution === "1080p"
                    ? "FHD Upscale"
                    : selectedOutputResolution === "2k"
                      ? "QHD Upscale"
                      : "Override"}
              </span>
            </div>

            <div
              role="group"
              aria-label="Output resolution"
              data-testid="inspector-output-resolution-group"
              className={`grid grid-cols-5 gap-1 ${SEGMENT_TRACK_CLASSES}`}
            >
              {OUTPUT_RESOLUTION_OPTIONS.map((option) => {
                const selected = selectedOutputResolution === option.value;
                const isCapped2k = option.value === "2k" && isLowOrMidTier;
                const optionDisabled = controlsDisabled || isCapped2k;
                return (
                  <button
                    key={option.key}
                    type="button"
                    data-testid={`inspector-resolution-${option.key}`}
                    title={isCapped2k ? TWO_K_TIER_CAP_NOTICE : option.title}
                    disabled={optionDisabled}
                    aria-pressed={selected}
                    onClick={() => handleOutputResolutionChange(option.value)}
                    className={[
                      "font-mono-tabular min-h-[38px] sm:min-h-[32px] whitespace-nowrap rounded-lg px-1 text-[11px] font-medium transition-colors",
                      "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                      "disabled:cursor-not-allowed disabled:opacity-40",
                      selected
                        ? option.value === "1080p" || option.value === "2k"
                          ? "bg-[#222631] text-[#F2F4F8] ring-1 ring-[#E05A2B]/45 shadow-sm"
                          : "bg-[#222631] text-[#F2F4F8] shadow-sm"
                        : "bg-transparent text-[#8E95A4] enabled:hover:bg-white/[0.04] enabled:hover:text-[#ECEEF2]",
                    ].join(" ")}
                  >
                    {option.label}
                  </button>
                );
              })}
            </div>

            {selectedOutputResolution === "1080p" && (
              <p
                data-testid="inspector-resolution-guidance"
                className="text-[11px] leading-snug text-[#9CA3B2]"
              >
                SeedVR2 3B temporal video upscale after VRAM flush (works on 8
                GB+ tiers, preserves synced audio).
              </p>
            )}

            {selectedOutputResolution === "2k" && (
              <p
                data-testid="inspector-resolution-guidance"
                className="text-[11px] leading-snug text-[#9CA3B2]"
              >
                SeedVR2 7B Sharp 2560x1440 upscale (requires 16 GB+ GPU tier or
                Remote/Colab GPU).
              </p>
            )}

            {isLowOrMidTier && (
              <p
                data-testid="inspector-resolution-2k-cap-note"
                className="text-[11px] leading-snug text-[#8E95A4]"
              >
                {TWO_K_TIER_CAP_NOTICE}
              </p>
            )}

            {showUpscalerModelSelect && (
              <div className="space-y-1.5 pt-1">
                <label
                  htmlFor={upscaleEngineId}
                  className="block text-xs text-[#D8DDE7]"
                >
                  Upscaler Model
                </label>
                <select
                  id={upscaleEngineId}
                  data-testid="inspector-upscale-engine-select"
                  aria-label="Upscaler Model"
                  value={effectiveUpscaleEngine}
                  disabled={controlsDisabled}
                  onChange={handleUpscaleEngineChange}
                  className={NATIVE_SELECT_CLASSES}
                >
                  {UPSCALE_ENGINE_OPTIONS.map((option) => {
                    const optionDisabled =
                      option.value === "seedvr2_7b" && isLowOrMidTier;
                    return (
                      <option
                        key={option.value}
                        value={option.value}
                        disabled={optionDisabled}
                        className="bg-[#171A21] text-[#F2F4F8]"
                      >
                        {option.label}
                      </option>
                    );
                  })}
                </select>
              </div>
            )}
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="block text-xs text-[#D8DDE7]">
                Auto-Extend Sequence
              </span>
              <span
                data-testid="inspector-auto-extend-summary"
                className="font-mono-tabular text-[11px] text-[#9CA3B2]"
              >
                {autoExtendSummary}
              </span>
            </div>
            <div
              role="group"
              aria-label="Auto-extend sequence length"
              data-testid="inspector-auto-extend-group"
              className={`grid grid-cols-3 gap-1 ${SEGMENT_TRACK_CLASSES}`}
            >
              {AUTO_EXTEND_OPTIONS.map((option) => {
                const selected = autoExtendCount === option.count;
                const isLongForm = option.count >= 11;
                return (
                  <button
                    key={option.count}
                    type="button"
                    data-testid={`inspector-auto-extend-${option.count + 1}x`}
                    title={option.title}
                    disabled={controlsDisabled}
                    aria-pressed={selected}
                    onClick={() =>
                      onParamsChange({ auto_extend_count: option.count })
                    }
                    className={[
                      "font-mono-tabular min-h-[44px] sm:min-h-[32px] whitespace-nowrap rounded-lg px-1.5 text-[11px] font-medium transition-colors",
                      "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                      "disabled:cursor-not-allowed disabled:opacity-45",
                      selected
                        ? isLongForm
                          ? "bg-[#222631] text-[#F2F4F8] ring-1 ring-[#E05A2B]/45 shadow-sm"
                          : "bg-[#222631] text-[#F2F4F8] shadow-sm"
                        : "bg-transparent text-[#8E95A4] enabled:hover:bg-white/[0.04] enabled:hover:text-[#ECEEF2]",
                    ].join(" ")}
                  >
                    {option.label}
                  </button>
                );
              })}
            </div>

            {autoExtendCount >= 1 && (
              <p
                data-testid="inspector-drift-guard-note"
                className="rounded-lg border border-white/[0.06] bg-[#0B0C10]/80 px-2.5 py-1.5 text-[11px] leading-snug text-[#9CA3B2]"
              >
                CIELAB color drift control + crash-resume checkpointing enabled
                across chained segments.
              </p>
            )}
          </div>

          <div className="space-y-1.5">
            <span className="block text-xs text-[#D8DDE7]">Quality</span>
            <div
              role="group"
              aria-label="Quality mode"
              className={`grid grid-cols-3 gap-1 ${SEGMENT_TRACK_CLASSES}`}
            >
              {QUALITY_OPTIONS.map((mode) => {
                const selected = params.quality_mode === mode.value;
                return (
                  <button
                    key={mode.value}
                    type="button"
                    disabled={controlsDisabled}
                    aria-pressed={selected}
                    onClick={() => onParamsChange({ quality_mode: mode.value })}
                    className={[
                      "min-h-[38px] sm:min-h-[32px] whitespace-nowrap rounded-lg px-1.5 text-[11px] font-medium transition-colors",
                      "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                      "disabled:cursor-not-allowed disabled:opacity-45",
                      selected
                        ? "bg-[#222631] text-[#F2F4F8] shadow-sm"
                        : "bg-transparent text-[#8E95A4] enabled:hover:bg-white/[0.04] enabled:hover:text-[#ECEEF2]",
                    ].join(" ")}
                  >
                    {mode.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor={seedInputId} className="block text-xs text-[#D8DDE7]">
                Seed
              </label>
              {seedLocked && (
                <span className="font-mono-tabular rounded-full bg-[#E2A93B]/15 px-2 py-0.5 text-[10px] font-medium text-[#F0C05E]">
                  Locked
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              <input
                id={seedInputId}
                type="number"
                inputMode="numeric"
                min={0}
                max={MAX_SEED_VALUE}
                step={1}
                disabled={controlsDisabled}
                value={params.seed !== null ? String(params.seed) : ""}
                onChange={handleSeedInputChange}
                placeholder="Random"
                className={[
                  "font-mono-tabular min-h-[42px] sm:min-h-[36px] min-w-0 flex-1 rounded-xl border bg-[#0B0C10] px-3 text-xs text-[#F2F4F8] placeholder:text-[#687080]",
                  "transition-colors enabled:hover:border-white/[0.15]",
                  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                  "disabled:cursor-not-allowed disabled:opacity-45",
                  seedLocked ? "border-[#E2A93B]/55" : "border-white/[0.07]",
                ].join(" ")}
              />

              <button
                type="button"
                disabled={controlsDisabled}
                aria-pressed={seedLocked}
                aria-label={seedLocked ? "Unlock seed" : "Lock seed"}
                title={
                  seedLocked
                    ? "Seed locked across renders"
                    : "Lock seed across renders"
                }
                onClick={onToggleSeedLock}
                className={[
                  "inline-flex min-h-[42px] min-w-[42px] sm:min-h-[36px] sm:min-w-[36px] shrink-0 items-center justify-center rounded-xl border transition-colors",
                  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                  "disabled:cursor-not-allowed disabled:opacity-45",
                  seedLocked
                    ? "border-[#E2A93B]/50 bg-[#E2A93B]/15 text-[#F0C05E] enabled:hover:bg-[#E2A93B]/25"
                    : "border-white/[0.07] bg-white/[0.04] text-[#8E95A4] enabled:hover:border-white/[0.14] enabled:hover:bg-white/[0.08] enabled:hover:text-[#F2F4F8]",
                ].join(" ")}
              >
                {seedLocked ? (
                  <Lock className="h-3.5 w-3.5" aria-hidden="true" />
                ) : (
                  <Unlock className="h-3.5 w-3.5" aria-hidden="true" />
                )}
              </button>

              <button
                type="button"
                disabled={controlsDisabled}
                onClick={onRandomizeSeed}
                aria-label="Randomize seed"
                className={`${SECONDARY_ACTION_CLASSES} shrink-0 px-2.5`}
              >
                <Shuffle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>Randomize</span>
              </button>
            </div>
          </div>
        </section>

        <section
          aria-labelledby={engineHeadingId}
          className="space-y-3.5 border-t border-white/[0.06] pt-4"
        >
          <h3
            id={engineHeadingId}
            className="text-xs font-medium text-[#9CA3B2]"
          >
            Engine &amp; Camera Control
          </h3>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={engineBackendId}
                className="block text-xs text-[#D8DDE7]"
              >
                Inference Backend
              </label>
              {params.engine_backend === "ltx_i2v" && (
                <span className="font-mono-tabular rounded-full bg-white/[0.06] px-2 py-0.5 text-[10px] font-medium text-[#C8CEDB]">
                  32px stride
                </span>
              )}
            </div>
            <select
              id={engineBackendId}
              aria-label="Inference Engine Backend"
              value={params.engine_backend}
              disabled={controlsDisabled}
              onChange={handleEngineBackendChange}
              className={NATIVE_SELECT_CLASSES}
            >
              {ENGINE_BACKEND_OPTIONS.map((option) => (
                <option
                  key={option.value}
                  value={option.value}
                  className="bg-[#171A21] text-[#F2F4F8]"
                >
                  {option.label}
                </option>
              ))}
            </select>

            {params.engine_backend === "ltx_i2v" && (
              <div className="pt-1">
                <span
                  data-testid="inspector-ltx-camera-lora-badge"
                  className={[
                    "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium",
                    ltxCameraDirection !== null
                      ? "border-emerald-500/25 bg-emerald-500/15 text-emerald-300"
                      : "border-slate-500/25 bg-slate-500/15 text-slate-300",
                  ].join(" ")}
                >
                  <span
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                      ltxCameraDirection !== null
                        ? "bg-emerald-400"
                        : "bg-slate-400"
                    }`}
                    aria-hidden="true"
                  />
                  <span>
                    {ltxCameraDirection !== null
                      ? `LTX-2.3 Camera LoRA: ${ltxCameraDirection}`
                      : "LTX-2.3 Camera: Prompt-Guided"}
                  </span>
                </span>
              </div>
            )}
          </div>

          {isWan22I2v && (
            <div
              data-testid="inspector-flf2v-section"
              className="space-y-2.5 rounded-xl border border-white/[0.06] bg-[#0B0C10]/85 p-3"
            >
              <input
                ref={endFrameInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp"
                aria-label="Upload end frame image"
                tabIndex={-1}
                disabled={controlsDisabled || uploadingEndFrame}
                onChange={handleEndFrameFileChange}
                className="sr-only"
              />

              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex min-w-0 items-center gap-1.5 text-xs font-medium text-[#D8DDE7]">
                  <ImageIcon
                    className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]"
                    aria-hidden="true"
                  />
                  <span className="truncate">End Frame (FLF2V)</span>
                </span>
                <span
                  data-testid="inspector-flf2v-status"
                  className={[
                    "inline-flex shrink-0 items-center gap-1.5 rounded-full px-2 py-0.5 text-[10px] font-medium",
                    endFrameAsset
                      ? "bg-[#3FB97C]/15 text-[#6FD9A1]"
                      : "bg-white/[0.06] text-[#A6AEBD]",
                  ].join(" ")}
                >
                  {endFrameAsset && (
                    <span
                      className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#3FB97C]"
                      aria-hidden="true"
                    />
                  )}
                  <span>
                    {endFrameAsset ? "Active: Frame A -> B" : "Optional"}
                  </span>
                </span>
              </div>

              {endFrameAsset ? (
                <div className="space-y-2">
                  <div className="flex items-center gap-2.5 rounded-xl border border-white/[0.06] bg-[#111318] p-2">
                    <img
                      src={endFrameAsset.media_url}
                      alt={shot ? `${shot.title} end frame` : "Shot end frame"}
                      className="h-12 w-20 shrink-0 rounded-lg bg-[#08090C] object-cover ring-1 ring-white/[0.08]"
                    />
                    <div className="min-w-0 flex-1">
                      <p
                        className="truncate text-xs font-medium text-[#F2F4F8]"
                        title={extractFilename(
                          endFrameAsset.rel_path,
                          "end_frame.png",
                        )}
                      >
                        {extractFilename(endFrameAsset.rel_path, "end_frame.png")}
                      </p>
                      <p className="font-mono-tabular mt-0.5 text-[11px] text-[#8E95A4]">
                        {formatAssetResolution(
                          endFrameAsset.width,
                          endFrameAsset.height,
                        )}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={controlsDisabled || uploadingEndFrame}
                      aria-busy={uploadingEndFrame || undefined}
                      onClick={handleTriggerEndFrameUpload}
                      className={`${SECONDARY_ACTION_CLASSES} min-h-[44px] sm:min-h-[36px] flex-1`}
                    >
                      {uploadingEndFrame ? (
                        <Loader2
                          className="h-3.5 w-3.5 shrink-0 animate-spin"
                          aria-hidden="true"
                        />
                      ) : (
                        <Upload
                          className="h-3.5 w-3.5 shrink-0"
                          aria-hidden="true"
                        />
                      )}
                      <span>Replace End Frame</span>
                    </button>

                    <button
                      type="button"
                      disabled={controlsDisabled || uploadingEndFrame}
                      onClick={() => onClearEndFrame?.()}
                      className={[
                        "inline-flex min-h-[44px] sm:min-h-[36px] shrink-0 items-center justify-center gap-1 rounded-xl",
                        "border border-white/[0.07] bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-[#D8DDE7]",
                        "transition-colors select-none",
                        "enabled:hover:border-[#E04F5F]/40 enabled:hover:bg-[#E04F5F]/12 enabled:hover:text-[#F48C98]",
                        "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                        "disabled:cursor-not-allowed disabled:opacity-45",
                      ].join(" ")}
                    >
                      <X className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      <span>Clear</span>
                    </button>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={controlsDisabled || uploadingEndFrame}
                  aria-busy={uploadingEndFrame || undefined}
                  onClick={handleTriggerEndFrameUpload}
                  className={`${SECONDARY_ACTION_CLASSES} min-h-[44px] sm:min-h-[36px] w-full`}
                >
                  {uploadingEndFrame ? (
                    <Loader2
                      className="h-3.5 w-3.5 shrink-0 animate-spin"
                      aria-hidden="true"
                    />
                  ) : (
                    <Upload
                      className="h-3.5 w-3.5 shrink-0"
                      aria-hidden="true"
                    />
                  )}
                  <span>Set End Frame</span>
                </button>
              )}

              <p className="text-[11px] leading-snug text-[#9CA3B2]">
                Transition smoothly from Start Frame A to End Frame B using Wan
                2.2 Dual-Expert MoE (0 GB extra download).
              </p>
            </div>
          )}

          {isWan22S2v && (
            <div
              data-testid="inspector-s2v-section"
              className="space-y-2.5 rounded-xl border border-white/[0.06] bg-[#0B0C10]/85 p-3"
            >
              <input
                ref={dialogueAudioInputRef}
                type="file"
                accept="audio/wav,audio/mpeg,audio/mp3,.wav,.mp3"
                aria-label="Upload dialogue audio file"
                tabIndex={-1}
                disabled={controlsDisabled || uploadingDialogueAudio}
                onChange={handleDialogueAudioFileChange}
                className="sr-only"
              />

              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex min-w-0 items-center gap-1.5 text-xs font-medium text-[#D8DDE7]">
                  <Mic
                    className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]"
                    aria-hidden="true"
                  />
                  <span className="truncate">Dialogue Lip-Sync Audio</span>
                </span>
                <span
                  data-testid="inspector-s2v-status"
                  className={[
                    "inline-flex shrink-0 items-center gap-1.5 rounded-full px-2 py-0.5 text-[10px] font-medium",
                    hasDialogueAudio
                      ? "bg-[#3FB97C]/15 text-[#6FD9A1]"
                      : "bg-[#E2A93B]/15 text-[#F0C05E]",
                  ].join(" ")}
                >
                  <span
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                      hasDialogueAudio ? "bg-[#3FB97C]" : "bg-[#E2A93B]"
                    }`}
                    aria-hidden="true"
                  />
                  <span>{hasDialogueAudio ? "Attached" : "Required"}</span>
                </span>
              </div>

              <div className="space-y-1.5">
                <label
                  htmlFor={dialogueAudioSelectId}
                  className="block text-[11px] text-[#9CA3B2]"
                >
                  Dialogue Audio Track
                </label>
                <select
                  id={dialogueAudioSelectId}
                  data-testid="inspector-s2v-audio-select"
                  aria-label="Dialogue Audio Track"
                  value={selectedDialogueAudioId}
                  disabled={controlsDisabled || uploadingDialogueAudio}
                  onChange={handleDialogueAudioSelectChange}
                  className={NATIVE_SELECT_CLASSES}
                >
                  <option value="" className="bg-[#171A21] text-[#9CA3B2]">
                    Select dialogue track...
                  </option>
                  {hasUnknownSelectedDialogueId && (
                    <option
                      value={selectedDialogueAudioId}
                      className="bg-[#171A21] text-[#F2F4F8]"
                    >
                      {`Attached track (${selectedDialogueAudioId})`}
                    </option>
                  )}
                  {availableDialogueAudioAssets.map((asset) => {
                    const fileLabel = extractFilename(
                      asset.rel_path,
                      "dialogue_track.wav",
                    );
                    const kindLabel =
                      asset.kind === "voiceover" ? "Voiceover" : "Music";
                    const durLabel =
                      asset.duration_ms !== null && asset.duration_ms > 0
                        ? ` | ${formatDurationMs(asset.duration_ms)}`
                        : "";
                    return (
                      <option
                        key={asset.id}
                        value={asset.id}
                        className="bg-[#171A21] text-[#F2F4F8]"
                      >
                        {`${fileLabel} (${kindLabel}${durLabel})`}
                      </option>
                    );
                  })}
                </select>
              </div>

              {selectedDialogueAsset && (
                <audio
                  data-testid="inspector-s2v-audio-preview"
                  controls
                  preload="metadata"
                  src={selectedDialogueAsset.media_url}
                  className="h-9 w-full max-w-full"
                />
              )}

              <button
                type="button"
                disabled={controlsDisabled || uploadingDialogueAudio}
                aria-busy={uploadingDialogueAudio || undefined}
                onClick={handleTriggerDialogueAudioUpload}
                className={`${SECONDARY_ACTION_CLASSES} min-h-[44px] sm:min-h-[36px] w-full`}
              >
                {uploadingDialogueAudio ? (
                  <Loader2
                    className="h-3.5 w-3.5 shrink-0 animate-spin"
                    aria-hidden="true"
                  />
                ) : (
                  <Upload
                    className="h-3.5 w-3.5 shrink-0"
                    aria-hidden="true"
                  />
                )}
                <span>Upload Dialogue WAV/MP3</span>
              </button>

              <p className="text-[11px] leading-snug text-[#9CA3B2]">
                Select a project voiceover or upload a WAV/MP3 track to drive
                talking-character lip-sync.
              </p>
            </div>
          )}

          {showAdvancedVramNotice && (
            <div
              role="status"
              aria-live="polite"
              className="flex items-start gap-2 rounded-lg border-l-2 border-l-[#E2A93B] bg-[#E2A93B]/[0.08] px-3 py-2"
            >
              <AlertTriangle
                className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#E2A93B]"
                aria-hidden="true"
              />
              <p className="text-[11px] leading-snug text-[#F0C05E]">
                {params.engine_backend === "uni3c_3dcam"
                  ? "Uni3C 3D Camera Path"
                  : "ReCamMaster V2V"}{" "}
                recommends 16-24 GB+ VRAM. Active tier is{" "}
                {activeTierId === "tier_low_8g" ? "8 GB" : "12 GB"}; renders may
                offload or exceed VRAM headroom.
              </p>
            </div>
          )}

          {isAdvanced3DBackend && (
            <div className="space-y-2 pt-0.5">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#D8DDE7]">
                  <Box
                    className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]"
                    aria-hidden="true"
                  />
                  <span>3D Camera Path</span>
                </span>
                <span
                  className={[
                    "font-mono-tabular rounded-full px-2 py-0.5 text-[10px] font-medium",
                    hasCustomTrajectory
                      ? "bg-[#3FB97C]/15 text-[#6FD9A1]"
                      : "bg-white/[0.06] text-[#A6AEBD]",
                  ].join(" ")}
                >
                  {hasCustomTrajectory ? "Custom" : "Default"}
                </span>
              </div>

              <p className="font-mono-tabular text-[11px] text-[#8E95A4]">
                {hasCustomTrajectory
                  ? `${trajectoryFrameCount} 6-DoF frames configured`
                  : "Default preset trajectory"}
              </p>

              <button
                type="button"
                disabled={controlsDisabled}
                onClick={handleOpen3DCameraEditor}
                className={`${SECONDARY_ACTION_CLASSES} w-full`}
              >
                <Box className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]" aria-hidden="true" />
                <span>Edit 3D Camera Path</span>
              </button>
            </div>
          )}

          {isRecamMaster && (
            <div className="space-y-2 pt-0.5">
              <input
                ref={sourceVideoInputRef}
                type="file"
                accept="video/mp4,video/webm,video/quicktime"
                aria-label="Upload source video for Re-Camera"
                tabIndex={-1}
                disabled={controlsDisabled || uploadingSourceVideo}
                onChange={handleSourceVideoFileChange}
                className="sr-only"
              />

              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#D8DDE7]">
                  <Film
                    className="h-3.5 w-3.5 shrink-0 text-[#8E95A4]"
                    aria-hidden="true"
                  />
                  <span>Source Video Clip</span>
                </span>
                <span
                  className={[
                    "inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[10px] font-medium",
                    sourceVideoAsset
                      ? "bg-[#3FB97C]/15 text-[#6FD9A1]"
                      : "bg-[#E2A93B]/15 text-[#F0C05E]",
                  ].join(" ")}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      sourceVideoAsset ? "bg-[#3FB97C]" : "bg-[#E2A93B]"
                    }`}
                    aria-hidden="true"
                  />
                  <span>{sourceVideoAsset ? "Attached" : "Required"}</span>
                </span>
              </div>

              {sourceVideoAsset ? (
                <div className="space-y-2">
                  <div className="space-y-1 rounded-xl border border-white/[0.06] bg-[#0B0C10] px-3 py-2">
                    <p
                      className="truncate text-xs font-medium text-[#F2F4F8]"
                      title={extractFilename(sourceVideoAsset.rel_path)}
                    >
                      {extractFilename(sourceVideoAsset.rel_path)}
                    </p>
                    <div className="font-mono-tabular flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-[#8E95A4]">
                      <span>
                        {formatAssetResolution(
                          sourceVideoAsset.width,
                          sourceVideoAsset.height,
                        )}
                      </span>
                      <span aria-hidden="true">/</span>
                      <span>
                        {formatDurationMs(sourceVideoAsset.duration_ms)}
                      </span>
                    </div>
                  </div>

                  <button
                    type="button"
                    disabled={controlsDisabled || uploadingSourceVideo}
                    aria-busy={uploadingSourceVideo || undefined}
                    onClick={handleTriggerSourceVideoUpload}
                    className={`${SECONDARY_ACTION_CLASSES} w-full`}
                  >
                    {uploadingSourceVideo ? (
                      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" aria-hidden="true" />
                    ) : (
                      <Upload className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    )}
                    <span>Replace Video</span>
                  </button>
                </div>
              ) : (
                <div className="space-y-2">
                  <p className="text-[11px] leading-snug text-[#8E95A4]">
                    Upload an MP4, MOV, or WebM clip to re-film along your 3D
                    camera trajectory.
                  </p>
                  <button
                    type="button"
                    disabled={controlsDisabled || uploadingSourceVideo}
                    aria-busy={uploadingSourceVideo || undefined}
                    onClick={handleTriggerSourceVideoUpload}
                    className={`${SECONDARY_ACTION_CLASSES} w-full`}
                  >
                    {uploadingSourceVideo ? (
                      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" aria-hidden="true" />
                    ) : (
                      <Upload className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    )}
                    <span>Upload Source Video</span>
                  </button>
                </div>
              )}
            </div>
          )}
        </section>

        <section
          aria-labelledby={audioHeadingId}
          className="space-y-2.5 border-t border-white/[0.06] pt-4"
        >
          <div className="flex items-center justify-between gap-2">
            <h3
              id={audioHeadingId}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[#9CA3B2]"
            >
              <Volume2
                className="h-3.5 w-3.5 shrink-0 text-[#8E95A4]"
                aria-hidden="true"
              />
              <span>Synchronized Audio</span>
            </h3>
            {audioMode !== "off" && (
              <span className="font-mono-tabular rounded-full bg-[#E05A2B]/15 px-2 py-0.5 text-[10px] font-medium text-[#F59B7A]">
                {audioMode === "ltx_native" ? "LTX AV" : "SFX"}
              </span>
            )}
          </div>

          <div
            role="group"
            aria-label="Audio synthesis mode"
            className={`grid grid-cols-3 gap-1 ${SEGMENT_TRACK_CLASSES}`}
          >
            {AUDIO_MODE_OPTIONS.map((option) => {
              const selected = audioMode === option.value;
              const optionDisabled =
                controlsDisabled ||
                (option.value === "ltx_native" && params.engine_backend !== "ltx_i2v");
              return (
                <button
                  key={option.value}
                  type="button"
                  title={option.title}
                  disabled={optionDisabled}
                  aria-pressed={selected}
                  onClick={() => handleAudioModeChange(option.value)}
                  className={[
                    "min-h-[44px] sm:min-h-[32px] whitespace-nowrap rounded-lg px-1.5 text-[11px] font-medium transition-colors",
                    "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                    "disabled:cursor-not-allowed disabled:opacity-40",
                    selected
                      ? option.value === "off"
                        ? "bg-[#222631] text-[#F2F4F8] shadow-sm"
                        : "bg-[#222631] text-[#F2F4F8] ring-1 ring-[#E05A2B]/45 shadow-sm"
                      : "bg-transparent text-[#8E95A4] enabled:hover:bg-white/[0.04] enabled:hover:text-[#ECEEF2]",
                  ].join(" ")}
                >
                  {option.label}
                </button>
              );
            })}
          </div>

          {params.engine_backend !== "ltx_i2v" && (
            <p className="text-[11px] leading-snug text-[#8E95A4]">
              MMAudio Foley works on all 24 presets. Switch backend to LTX-2.3 for Native AV.
            </p>
          )}

          {audioMode !== "off" && (
            <div className="space-y-1.5 pt-0.5">
              <label
                htmlFor={audioPromptId}
                className="block text-xs text-[#D8DDE7]"
              >
                Sound / Audio Prompt
              </label>
              <textarea
                id={audioPromptId}
                rows={2}
                value={params.audio_prompt ?? ""}
                disabled={controlsDisabled}
                onChange={(event) =>
                  onParamsChange({ audio_prompt: event.target.value })
                }
                onKeyDown={handleTextareaKeyDown}
                placeholder="Rain on wet asphalt, distant sirens, footsteps... (optional)"
                className={[
                  "min-h-[62px] w-full resize-y rounded-xl border border-white/[0.07] bg-[#0B0C10] px-3 py-2",
                  "text-xs leading-relaxed text-[#F2F4F8] placeholder:text-[#687080]",
                  "transition-colors enabled:hover:border-white/[0.14] focus:border-[#E05A2B]/60",
                  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                  "disabled:cursor-not-allowed disabled:opacity-45",
                ].join(" ")}
              />
              <p className="text-[11px] leading-snug text-[#9CA3B2]">
                Leave blank to generate grounded ambient sound matched to on-screen motion
                (24 fps MMAudio / 2-stage LTX-2.3).
              </p>
            </div>
          )}

          {/* COMPACT VOICEOVER NARRATION SUB-PANEL (KOKORO-82M CPU) */}
          <div
            data-testid="inspector-voiceover-panel"
            className="space-y-2.5 rounded-xl border border-white/[0.06] bg-[#0B0C10]/85 p-3"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex min-w-0 items-center gap-1.5 text-[11px] font-semibold text-[#F2F4F8]">
                <Mic
                  className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]"
                  aria-hidden="true"
                />
                <span className="truncate">
                  Voiceover Narration (Kokoro-82M CPU)
                </span>
              </span>
              {voResult && (
                <span className="font-mono-tabular shrink-0 rounded-full bg-[#3FB97C]/15 px-2 py-0.5 text-[10px] font-medium text-[#A7E6C4]">
                  {formatDurationMs(
                    voResult.duration_sec > 0
                      ? Math.round(voResult.duration_sec * 1000)
                      : voResult.asset.duration_ms,
                  )}
                </span>
              )}
            </div>

            <div className="space-y-1">
              <label
                htmlFor={voVoiceSelectId}
                className="block text-[11px] text-[#9CA3B2]"
              >
                Narrator Voice
              </label>
              <select
                id={voVoiceSelectId}
                data-testid="inspector-voiceover-voice-select"
                aria-label="Voiceover narrator voice"
                value={voVoiceId}
                disabled={controlsDisabled || !effectiveProjectId || voSynthesizing}
                onChange={(event) => setVoVoiceId(event.target.value)}
                className={NATIVE_SELECT_CLASSES}
              >
                {DEFAULT_KOKORO_VOICES.map((voice) => (
                  <option
                    key={voice.voice_id}
                    value={voice.voice_id}
                    className="bg-[#171A21] text-[#F2F4F8]"
                  >
                    {`${voice.name} (${voice.accent} ${voice.gender})`}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1">
              <label
                htmlFor={voLineInputId}
                className="block text-[11px] text-[#9CA3B2]"
              >
                Narration Line
              </label>
              <input
                id={voLineInputId}
                data-testid="inspector-voiceover-line-input"
                type="text"
                value={voLine}
                disabled={controlsDisabled || !effectiveProjectId || voSynthesizing}
                onChange={(event) => setVoLine(event.target.value)}
                placeholder="Type a spoken narration line for this shot..."
                className={[
                  "min-h-[44px] sm:min-h-[36px] w-full min-w-0 rounded-xl border border-white/[0.07] bg-[#111318] px-3 py-1.5",
                  "text-xs text-[#F2F4F8] placeholder:text-[#7C8496] transition-colors",
                  "enabled:hover:border-white/[0.15] focus:border-[#E05A2B]/60",
                  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                  "disabled:cursor-not-allowed disabled:opacity-45",
                ].join(" ")}
              />
            </div>

            <button
              type="button"
              data-testid="inspector-synthesize-line-btn"
              disabled={
                controlsDisabled ||
                !effectiveProjectId ||
                voLine.trim().length === 0 ||
                voSynthesizing
              }
              aria-busy={voSynthesizing || undefined}
              onClick={() => {
                void handleSynthesizeLine();
              }}
              className={[
                "inline-flex min-h-[44px] sm:min-h-[34px] w-full items-center justify-center gap-1.5 rounded-xl border",
                "border-[#E05A2B]/40 bg-[#E05A2B]/14 px-3 py-1.5 text-xs font-medium text-[#F5B197]",
                "transition-colors select-none",
                "enabled:hover:border-[#E05A2B]/70 enabled:hover:bg-[#E05A2B]/22 enabled:hover:text-white",
                "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                "disabled:cursor-not-allowed disabled:opacity-45",
              ].join(" ")}
            >
              {voSynthesizing ? (
                <Loader2
                  className="h-3.5 w-3.5 shrink-0 animate-spin"
                  aria-hidden="true"
                />
              ) : (
                <Mic className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              )}
              <span>{voSynthesizing ? "Synthesizing..." : "Synthesize Line"}</span>
            </button>

            {voError && (
              <p
                role="alert"
                className="rounded-lg border border-[#E04F5F]/35 bg-[#1F1115] px-2.5 py-1.5 text-[11px] leading-snug text-[#F48C98]"
              >
                {voError}
              </p>
            )}

            {voResult && (
              <div className="space-y-1.5 pt-0.5">
                <p
                  data-testid="inspector-voiceover-status"
                  aria-live="polite"
                  className="font-mono-tabular text-[11px] text-[#A7E6C4]"
                >
                  Ready (
                  {formatDurationMs(
                    voResult.duration_sec > 0
                      ? Math.round(voResult.duration_sec * 1000)
                      : voResult.asset.duration_ms,
                  )}{" "}
                  | {voResult.voice_id})
                </p>
                <audio
                  data-testid="inspector-voiceover-audio-preview"
                  controls
                  preload="metadata"
                  src={voResult.asset.media_url}
                  className="h-9 w-full max-w-full"
                />
                {isWan22S2v && (
                  <button
                    type="button"
                    data-testid="inspector-vo-use-lipsync-btn"
                    aria-pressed={
                      params.dialogue_audio_asset_id === voResult.asset.id
                    }
                    disabled={controlsDisabled}
                    onClick={() =>
                      onParamsChange({
                        dialogue_audio_asset_id: voResult.asset.id,
                      })
                    }
                    className={[
                      "inline-flex min-h-[44px] sm:min-h-[34px] w-full items-center justify-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition-colors",
                      "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                      "disabled:cursor-not-allowed disabled:opacity-45",
                      params.dialogue_audio_asset_id === voResult.asset.id
                        ? "border-[#3FB97C]/40 bg-[#3FB97C]/15 text-[#A7E6C4]"
                        : "border-[#E05A2B]/40 bg-[#E05A2B]/14 text-[#F5B197] enabled:hover:border-[#E05A2B]/70 enabled:hover:bg-[#E05A2B]/22 enabled:hover:text-white",
                    ].join(" ")}
                  >
                    <span>Use for Lip-Sync</span>
                  </button>
                )}
              </div>
            )}

            {!effectiveProjectId && (
              <p className="text-[11px] leading-snug text-[#8E95A4]">
                Select a project shot to synthesize CPU voiceover narration.
              </p>
            )}
          </div>
        </section>

        <section
          aria-label="Post-Render Enhancement"
          className="space-y-3 border-t border-white/[0.06] pt-4"
        >
          <div className="flex items-center justify-between gap-2">
            <h4 className="inline-flex items-center gap-1.5 text-xs font-medium text-[#9CA3B2]">
              <Layers
                className="h-3.5 w-3.5 shrink-0 text-[#8E95A4]"
                aria-hidden="true"
              />
              <span>Post-Render Enhancement</span>
            </h4>
            {hasPostRenderEnhancement && (
              <span className="font-mono-tabular rounded-full bg-[#E05A2B]/15 px-2 py-0.5 text-[10px] font-medium text-[#F59B7A]">
                Active
              </span>
            )}
          </div>

          <label
            htmlFor={upscale2xId}
            className={[
              "flex min-h-[44px] sm:min-h-[40px] items-center justify-between gap-2 rounded-xl border border-white/[0.06] bg-[#0B0C10] px-3 py-2",
              "text-xs text-[#F2F4F8] transition-colors",
              controlsDisabled
                ? "cursor-not-allowed opacity-45"
                : "cursor-pointer hover:border-white/[0.14]",
            ].join(" ")}
          >
            <span className="min-w-0 select-none">
              <span className="block font-medium leading-tight">
                2x Spatial Upscale
              </span>
              <span className="block text-[10px] text-[#7E8594]">
                Real-ESRGAN
              </span>
            </span>
            <input
              id={upscale2xId}
              type="checkbox"
              aria-label="Enable 2x spatial upscale"
              checked={params.upscale_2x}
              disabled={controlsDisabled}
              onChange={handleUpscaleChange}
              className={[
                "h-4 w-4 shrink-0 cursor-pointer rounded border-white/20 bg-[#171A21] accent-[#E05A2B]",
                "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                "disabled:cursor-not-allowed",
              ].join(" ")}
            />
          </label>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={interpolateFpsId}
                className="block text-xs text-[#D8DDE7]"
              >
                Frame Interpolation
              </label>
              <span className="font-mono-tabular shrink-0 rounded-full bg-white/[0.06] px-2 py-0.5 text-[10px] font-medium text-[#A6AEBD]">
                Practical-RIFE v4.26
              </span>
            </div>
            <select
              id={interpolateFpsId}
              aria-label="Frame Interpolation"
              aria-describedby={interpolateFpsHelperId}
              value={String(params.interpolate_fps)}
              disabled={controlsDisabled}
              onChange={handleInterpolateFpsChange}
              className={`font-mono-tabular ${NATIVE_SELECT_CLASSES}`}
            >
              {INTERPOLATE_FPS_OPTIONS.map((option) => (
                <option
                  key={option.value}
                  value={String(option.value)}
                  className="bg-[#171A21] text-[#F2F4F8]"
                >
                  {option.label}
                </option>
              ))}
            </select>
            <p
              id={interpolateFpsHelperId}
              data-testid="inspector-rife-helper"
              className="text-[11px] leading-snug text-[#9CA3B2]"
            >
              Practical-RIFE v4.26 runs as a VRAM-flushed post-pass while
              preserving synchronized audio.
            </p>
          </div>
        </section>
      </div>

      <div
        aria-label="Output summary"
        className="font-mono-tabular flex shrink-0 flex-wrap items-center justify-center gap-x-2 gap-y-1 border-t border-white/[0.06] bg-[#0D0F14] px-3.5 py-2 text-[11px] text-[#9CA3B2]"
      >
        <span
          className={
            outputSummary.isUpscaled
              ? "font-semibold text-[#F59B7A]"
              : "font-medium text-[#ECEEF2]"
          }
        >
          {outputSummary.resolution}
        </span>
        <span className="text-white/20" aria-hidden="true">
          &middot;
        </span>
        <span>{params.aspect_ratio}</span>
        <span className="text-white/20" aria-hidden="true">
          &middot;
        </span>
        <span>{params.duration_sec}s</span>
        {autoExtendCount > 0 && (
          <>
            <span className="text-white/20" aria-hidden="true">
              &middot;
            </span>
            <span className="text-[#F59B7A]">{autoExtendCount + 1}x</span>
          </>
        )}
        {audioMode !== "off" && (
          <>
            <span className="text-white/20" aria-hidden="true">
              &middot;
            </span>
            <span className="text-[#F59B7A]">
              {audioMode === "ltx_native" ? "LTX AV" : "SFX"}
            </span>
          </>
        )}
        {outputSummary.tierText && (
          <>
            <span className="text-white/20" aria-hidden="true">
              &middot;
            </span>
            <span className="truncate">{outputSummary.tierText}</span>
          </>
        )}
      </div>

      <div className="shrink-0 space-y-2 border-t border-white/[0.06] bg-[#111318]/95 p-3.5">
        <div className="grid grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)] gap-2">
          <button
            type="button"
            disabled={!canRender}
            onClick={onRerollAndRender}
            className="inline-flex min-h-[38px] min-w-0 items-center justify-center gap-1.5 rounded-xl border border-white/[0.07] bg-white/[0.04] px-2.5 text-[11px] font-medium whitespace-nowrap text-[#D8DDE7] transition-colors enabled:hover:border-white/[0.14] enabled:hover:bg-white/[0.08] enabled:hover:text-[#F2F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:cursor-not-allowed disabled:opacity-45"
          >
            <RotateCcw className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span className="truncate">Re-roll &amp; Render</span>
            <kbd className="font-mono-tabular shrink-0 rounded bg-white/[0.06] px-1 py-0.5 text-[9px] font-normal leading-none text-[#8E95A4]">
              Shift+R
            </kbd>
          </button>

          <button
            type="button"
            disabled={controlsDisabled || isSaving}
            onClick={onDuplicateShot}
            aria-label="Duplicate Shot"
            title="Duplicate Shot"
            className="inline-flex min-h-[38px] min-w-0 items-center justify-center gap-1.5 rounded-xl border border-white/[0.07] bg-white/[0.04] px-2.5 text-[11px] font-medium whitespace-nowrap text-[#D8DDE7] transition-colors enabled:hover:border-white/[0.14] enabled:hover:bg-white/[0.08] enabled:hover:text-[#F2F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:cursor-not-allowed disabled:opacity-45"
          >
            <Copy className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Duplicate</span>
          </button>
        </div>

        <button
          type="button"
          disabled={!canRender}
          aria-busy={isRendering || undefined}
          onClick={onRender}
          className={[
            "inline-flex h-11 w-full items-center justify-center gap-2 rounded-xl px-4",
            "bg-[#E05A2B] text-[13px] font-semibold text-white",
            "shadow-[0_6px_20px_rgba(224,90,43,0.28)] transition-all select-none",
            "enabled:hover:bg-[#EC6A3D] enabled:active:bg-[#C94E23]",
            "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F2F4F8]",
            "disabled:cursor-not-allowed disabled:opacity-45 disabled:shadow-none",
          ].join(" ")}
        >
          {isRendering ? (
            <Loader2 className="h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
          ) : (
            <Play className="h-4 w-4 shrink-0" aria-hidden="true" />
          )}
          <span>Render Take</span>
          <kbd className="font-mono-tabular rounded-md border border-white/20 bg-black/20 px-1.5 py-0.5 text-[10px] font-medium leading-none text-white/90">
            Ctrl+Enter
          </kbd>
        </button>

        {shot === null ? (
          <p className="text-center text-[11px] text-[#8E95A4]">
            Create or select a shot to queue renders.
          </p>
        ) : isRecamMaster && !hasSourceVideo ? (
          <p className="text-center text-[11px] text-[#8E95A4]">
            Upload a source video clip to enable Re-Camera rendering.
          </p>
        ) : isWan22S2v && !hasDialogueAudio ? (
          <p className="text-center text-[11px] text-[#8E95A4]">
            Attach or synthesize a dialogue track to render lip-sync.
          </p>
        ) : !isRecamMaster && !hasStartFrame ? (
          <p className="text-center text-[11px] text-[#8E95A4]">
            Upload a start frame in the Center Stage to enable rendering.
          </p>
        ) : null}
      </div>
    </div>
  );
}
