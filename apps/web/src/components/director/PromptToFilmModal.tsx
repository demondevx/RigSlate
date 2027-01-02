import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowLeft,
  Captions,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clapperboard,
  Clock,
  Download,
  Film,
  History,
  Link2,
  Loader2,
  Mic,
  Music,
  Palette,
  Play,
  Plus,
  Ratio,
  RotateCcw,
  Scissors,
  SlidersHorizontal,
  Square,
  Trash2,
  Upload,
  UserRound,
  Volume2,
  Wand2,
  X,
} from "lucide-react";
import type React from "react";
import {
  type ChangeEvent,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import { RigSlateApiError } from "../../api/client";
import {
  cancelFilmJob,
  generateFilm,
  getFilmJob,
  listProjectFilms,
  planFilm,
  polishPrompt,
  resumeFilmJob,
} from "../../api/filmsClient";
import type {
  AspectRatio,
  Asset,
  AudioCrossfadeMs,
  AudioMode,
  CameraPreset,
  DeliveryAspect,
  DurationSec,
  EngineBackend,
  FilmGenerateRequest,
  FilmJobOut,
  FilmJobStatus,
  FilmLengthPreset,
  FilmPlanOut,
  FilmPlanRequest,
  HardwareTierId,
  LutPreset,
  OutputResolution,
  PlannedShotBeat,
  PromptPolishResponse,
  SubtitleMode,
  SystemStatus,
  UpscaleEngine,
  VisualStyle,
} from "../../types/api";
import { Badge, type BadgeTone } from "../ui/Badge";
import { Button } from "../ui/Button";
import { ErrorBanner } from "../ui/ErrorBanner";

export interface PromptToFilmModalProps {
  open: boolean;
  onClose: () => void;
  projectId: string | null;
  projectName?: string | null;
  defaultAspectRatio?: AspectRatio;
  initialPrompt?: string;
  initialVisualStyle?: VisualStyle;
  initialTitle?: string;
  initialTargetDurationSec?: FilmLengthPreset;
  presets: readonly CameraPreset[];
  systemStatus: SystemStatus | null;
  characterRefs: readonly Asset[];
  onUploadCharacterRef: (file: File) => Promise<Asset>;
  onFilmActivity?: (
    event: "started" | "completed" | "resumed",
    job: FilmJobOut,
  ) => void;
  onOpenShotsInStudio?: (job: FilmJobOut) => void;
}

type ModalStep = "brief" | "storyboard" | "progress";

interface ModalErrorState {
  errorCode: string;
  message: string;
  primaryAction?: string;
  diagnosticDetails?: string | Record<string, unknown>;
}

const MAX_TITLE_LENGTH = 120;
const MAX_PROMPT_LENGTH = 4000;
const MAX_POLISH_INPUT_LENGTH = 2000;
const MAX_VOICEOVER_LENGTH = 4000;
const MAX_MUSIC_PROMPT_LENGTH = 500;
const MIN_PROMPT_LENGTH = 3;
const MAX_CHARACTER_REFS = 3;
const FILM_POLL_INTERVAL_MS = 1500;
const DEFAULT_NARRATOR_VOICE_ID = "bm_george";
const TWO_K_DISABLED_TOOLTIP =
  "2K requires 16 GB+ VRAM tier or Remote/Colab GPU";

interface FilmFinishingSnapshot {
  voiceover_script?: string | null;
  voice_id?: string;
  music_prompt?: string | null;
  lut_preset?: LutPreset;
  subtitle_mode?: SubtitleMode;
  delivery_aspect?: DeliveryAspect;
}

interface FinishingSummaryPill {
  key: "voiceover" | "music" | "lut" | "subtitles" | "delivery";
  label: string;
  title?: string;
  tone: BadgeTone;
}

const LENGTH_PRESETS: ReadonlyArray<{
  value: FilmLengthPreset;
  label: string;
  shotsHint: string;
}> = [
  { value: 10, label: "10s", shotsHint: "2 beats" },
  { value: 30, label: "30s", shotsHint: "6 beats" },
  { value: 60, label: "1 min", shotsHint: "12 beats" },
  { value: 180, label: "3 min", shotsHint: "36 beats" },
];

const VISUAL_STYLE_OPTIONS: ReadonlyArray<{
  value: VisualStyle;
  label: string;
  hint: string;
}> = [
  {
    value: "live_action_realism",
    label: "Live-Action Realism",
    hint: "35mm optics, natural skin and textures; excludes anime and CGI artifacts.",
  },
  {
    value: "anime_2d",
    label: "Anime / 2D",
    hint: "Cel-shaded 2D anime linework and dramatic painted lighting.",
  },
  {
    value: "cgi_3d",
    label: "3D CGI",
    hint: "Feature-grade CGI shading, physically based lighting, and rich depth.",
  },
  {
    value: "cartoon_stylized",
    label: "Cartoon / Stylized",
    hint: "Expressive illustrated shapes and stylized production design.",
  },
  {
    value: "custom_raw",
    label: "Custom / Raw",
    hint: "Direct prompt execution without hidden style directives.",
  },
];

const RESOLUTION_OPTIONS: ReadonlyArray<{
  value: OutputResolution;
  label: string;
  hint: string;
}> = [
  { value: "480p", label: "480p", hint: "Fast 480p native render" },
  { value: "720p", label: "720p", hint: "720p HD output" },
  {
    value: "1080p",
    label: "1080p",
    hint: "1080p Full HD via SeedVR2 temporal upscale",
  },
  {
    value: "2k",
    label: "2K",
    hint: "2K (2560x1440) via SeedVR2 7B Sharp upscale",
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

const ASPECT_RATIO_OPTIONS: ReadonlyArray<{
  value: AspectRatio;
  label: string;
}> = [
  { value: "16:9", label: "16:9 (Widescreen)" },
  { value: "9:16", label: "9:16 (Vertical)" },
  { value: "1:1", label: "1:1 (Square)" },
  { value: "2.39:1", label: "2.39:1 (Anamorphic)" },
];

const DIRECTOR_ENGINE_OPTIONS: ReadonlyArray<{
  value: EngineBackend;
  label: string;
}> = [
  { value: "wan22_i2v", label: "Wan 2.2 Dual-Expert MoE" },
  { value: "ltx_i2v", label: "LTX-2.3 Native AV" },
];

const AUDIO_MODE_OPTIONS: ReadonlyArray<{
  value: AudioMode;
  label: string;
}> = [
  { value: "mmaudio", label: "MMAudio SFX" },
  { value: "ltx_native", label: "LTX Native AV" },
  { value: "off", label: "Off" },
];

const AUDIO_CROSSFADE_OPTIONS: ReadonlyArray<{
  value: AudioCrossfadeMs;
  label: string;
}> = [
  { value: 0, label: "0ms (Hard Cut)" },
  { value: 150, label: "150ms" },
  { value: 300, label: "300ms" },
];

const NARRATOR_VOICE_OPTIONS: ReadonlyArray<{
  value: string;
  label: string;
  shortLabel: string;
}> = [
  {
    value: "bm_george",
    label: "George (British Male, Cinema Narrator)",
    shortLabel: "George",
  },
  {
    value: "af_heart",
    label: "Heart (American Female, Warm Cinematic)",
    shortLabel: "Heart",
  },
  {
    value: "af_bella",
    label: "Bella (American Female, Storytelling)",
    shortLabel: "Bella",
  },
  {
    value: "am_adam",
    label: "Adam (American Male, Deep Trailer)",
    shortLabel: "Adam",
  },
  {
    value: "am_michael",
    label: "Michael (American Male, Documentary)",
    shortLabel: "Michael",
  },
  {
    value: "bf_emma",
    label: "Emma (British Female, Classic Refined)",
    shortLabel: "Emma",
  },
];

const LUT_PRESET_OPTIONS: ReadonlyArray<{
  value: LutPreset;
  label: string;
}> = [
  { value: "none", label: "None (Original)" },
  { value: "kodak_2383", label: "Kodak 2383 Print" },
  { value: "teal_orange", label: "Teal & Orange" },
  { value: "dark_fantasy_cold", label: "Dark Fantasy Cold" },
  { value: "anime_vivid", label: "Anime Vivid" },
  { value: "cinema_noir", label: "Cinema Noir" },
];

const SUBTITLE_MODE_OPTIONS: ReadonlyArray<{
  value: SubtitleMode;
  label: string;
}> = [
  { value: "off", label: "Off" },
  { value: "srt", label: "SRT File" },
  { value: "burn", label: "Burned In" },
];

const DELIVERY_ASPECT_OPTIONS: ReadonlyArray<{
  value: DeliveryAspect;
  label: string;
}> = [
  { value: "source", label: "Match Shot Aspect" },
  { value: "16:9", label: "16:9 Widescreen" },
  { value: "2.39:1", label: "2.39:1 Anamorphic" },
  { value: "9:16", label: "9:16 Vertical Reels" },
];

const TIER_LABELS: Record<HardwareTierId, { label: string; shortLabel: string }> =
  {
    tier_low_8g: { label: "Low VRAM (8 GB)", shortLabel: "8 GB Tier" },
    tier_mid_12g: { label: "Mid VRAM (12 GB)", shortLabel: "12 GB Tier" },
    tier_std_16g: { label: "Standard VRAM (16 GB)", shortLabel: "16 GB Tier" },
    tier_pro_24g: { label: "Pro VRAM (24 GB+)", shortLabel: "24 GB+ Tier" },
  };

const NATIVE_SELECT_CLASSES = [
  "min-h-[44px] sm:min-h-[36px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#0B0C10]",
  "px-2.5 py-1.5 text-xs font-medium text-[#ECEEF2] transition-colors [color-scheme:dark]",
  "enabled:hover:border-white/[0.16] enabled:hover:bg-[#14171F]",
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
  "disabled:cursor-not-allowed disabled:opacity-45",
].join(" ");

function isVisualStyle(value: string): value is VisualStyle {
  return VISUAL_STYLE_OPTIONS.some((option) => option.value === value);
}

function isAspectRatio(value: string): value is AspectRatio {
  return ASPECT_RATIO_OPTIONS.some((option) => option.value === value);
}

function isDirectorEngine(value: string): value is EngineBackend {
  return DIRECTOR_ENGINE_OPTIONS.some((option) => option.value === value);
}

function isAudioMode(value: string): value is AudioMode {
  return AUDIO_MODE_OPTIONS.some((option) => option.value === value);
}

function isAudioCrossfadeMs(value: number): value is AudioCrossfadeMs {
  return value === 0 || value === 150 || value === 300;
}

function isUpscaleEngine(value: string): value is UpscaleEngine {
  return UPSCALE_ENGINE_OPTIONS.some((option) => option.value === value);
}

function isLutPreset(value: string): value is LutPreset {
  return LUT_PRESET_OPTIONS.some((option) => option.value === value);
}

function isDeliveryAspect(value: string): value is DeliveryAspect {
  return DELIVERY_ASPECT_OPTIONS.some((option) => option.value === value);
}

function getNarratorVoiceShortLabel(voiceId: string | undefined): string {
  const target = voiceId ?? DEFAULT_NARRATOR_VOICE_ID;
  const matched = NARRATOR_VOICE_OPTIONS.find((opt) => opt.value === target);
  return matched ? matched.shortLabel : target;
}

function getLutPresetLabel(lutPreset: LutPreset): string {
  const matched = LUT_PRESET_OPTIONS.find((opt) => opt.value === lutPreset);
  return matched ? matched.label : lutPreset;
}

function getSubtitleModeLabel(mode: SubtitleMode): string {
  const matched = SUBTITLE_MODE_OPTIONS.find((opt) => opt.value === mode);
  return matched ? matched.label : mode;
}

function getDeliveryAspectLabel(aspect: DeliveryAspect): string {
  const matched = DELIVERY_ASPECT_OPTIONS.find((opt) => opt.value === aspect);
  return matched ? matched.label : aspect;
}

function buildFinishingSummaryPills(
  snapshot: FilmFinishingSnapshot,
): FinishingSummaryPill[] {
  const pills: FinishingSummaryPill[] = [];

  const trimmedVoiceover = (snapshot.voiceover_script ?? "").trim();
  if (trimmedVoiceover.length > 0) {
    const voiceLabel = getNarratorVoiceShortLabel(snapshot.voice_id);
    pills.push({
      key: "voiceover",
      label: `Voiceover: ${voiceLabel}`,
      title: trimmedVoiceover,
      tone: "accent",
    });
  }

  const trimmedMusic = (snapshot.music_prompt ?? "").trim();
  if (trimmedMusic.length > 0) {
    const compactMusic =
      trimmedMusic.length > 32
        ? `${trimmedMusic.slice(0, 29).trimEnd()}...`
        : trimmedMusic;
    pills.push({
      key: "music",
      label: `Music: ${compactMusic}`,
      title: trimmedMusic,
      tone: "accent",
    });
  }

  if (snapshot.lut_preset && snapshot.lut_preset !== "none") {
    pills.push({
      key: "lut",
      label: `LUT: ${getLutPresetLabel(snapshot.lut_preset)}`,
      tone: "neutral",
    });
  }

  if (snapshot.subtitle_mode && snapshot.subtitle_mode !== "off") {
    pills.push({
      key: "subtitles",
      label: `Subtitles: ${getSubtitleModeLabel(snapshot.subtitle_mode)}`,
      tone: "neutral",
    });
  }

  if (snapshot.delivery_aspect && snapshot.delivery_aspect !== "source") {
    pills.push({
      key: "delivery",
      label: `Delivery: ${getDeliveryAspectLabel(snapshot.delivery_aspect)}`,
      tone: "neutral",
    });
  }

  return pills;
}

function renderFinishingPillIcon(
  key: FinishingSummaryPill["key"],
): React.JSX.Element {
  switch (key) {
    case "voiceover":
      return <Mic className="h-3 w-3 shrink-0" aria-hidden="true" />;
    case "music":
      return <Music className="h-3 w-3 shrink-0" aria-hidden="true" />;
    case "lut":
      return <Palette className="h-3 w-3 shrink-0" aria-hidden="true" />;
    case "subtitles":
      return <Captions className="h-3 w-3 shrink-0" aria-hidden="true" />;
    case "delivery":
      return <Ratio className="h-3 w-3 shrink-0" aria-hidden="true" />;
  }
}

function isActiveFilmStatus(status: FilmJobStatus): boolean {
  return status === "queued" || status === "running" || status === "exporting";
}

function isResumableFilmStatus(status: FilmJobStatus): boolean {
  return status === "paused" || status === "failed" || status === "cancelled";
}

function extractFilenameStem(relPath: string, fallbackId: string): string {
  const normalized = relPath.replace(/\\/g, "/");
  const segments = normalized.split("/");
  const basename = segments[segments.length - 1] ?? "";
  const stem = basename.replace(/\.[^/.]+$/, "").trim();
  if (stem.length > 0) {
    return stem;
  }
  const shortId = fallbackId.trim().slice(0, 8);
  return shortId.length > 0 ? `portrait_${shortId}` : "portrait";
}

function formatDurationCompact(totalSeconds: number): string {
  const safe = Math.max(0, Math.round(totalSeconds));
  if (safe < 60) {
    return `${safe}s`;
  }
  const minutes = Math.floor(safe / 60);
  const remainder = safe % 60;
  if (remainder === 0) {
    return `${minutes}m`;
  }
  return `${minutes}m ${remainder}s`;
}

function formatEtaSeconds(totalSeconds: number): string {
  const safe = Math.max(0, Math.round(totalSeconds));
  if (safe < 60) {
    return `~${safe} sec`;
  }
  const minutes = Math.round(safe / 60);
  if (minutes < 60) {
    return `~${minutes} min`;
  }
  const hours = Math.floor(minutes / 60);
  const remMinutes = minutes % 60;
  return remMinutes === 0 ? `~${hours} hr` : `~${hours} hr ${remMinutes} min`;
}

function formatResolutionSummary(
  resolution: OutputResolution | null,
  upscaleEngine: UpscaleEngine,
): string {
  if (!resolution) {
    return "Native tier resolution";
  }
  const resLabel = resolution === "2k" ? "2K" : resolution;
  if (resolution === "1080p" || resolution === "2k") {
    const engineLabel =
      upscaleEngine === "seedvr2_7b"
        ? "SeedVR2 7B"
        : upscaleEngine === "realesrgan"
          ? "Real-ESRGAN"
          : "SeedVR2 3B";
    return `${resLabel} (${engineLabel})`;
  }
  return `${resLabel} native`;
}

function formatAudioPipelineSummary(
  audioMode: AudioMode,
  crossfadeMs: AudioCrossfadeMs,
): string {
  if (audioMode === "off") {
    return "Silent (Audio Off)";
  }
  const engine = audioMode === "ltx_native" ? "LTX Native AV" : "MMAudio SFX";
  return `${engine} / ${crossfadeMs}ms crossfade / -18 LUFS`;
}

function formatFilmStageBadge(job: FilmJobOut): {
  label: string;
  tone: BadgeTone;
} {
  switch (job.status) {
    case "queued":
      return { label: "Queued", tone: "accent" };
    case "running": {
      const total = Math.max(1, job.total_shots_count || job.plan.length);
      const current = Math.min(total, Math.max(1, job.current_shot_index + 1));
      return { label: `Rendering Shot ${current} of ${total}`, tone: "accent" };
    }
    case "exporting":
      return { label: "Exporting Final Film (-18 LUFS)", tone: "accent" };
    case "completed":
      return { label: "Completed", tone: "ready" };
    case "paused":
      return { label: "Paused", tone: "warn" };
    case "cancelled":
      return { label: "Cancelled", tone: "warn" };
    case "failed":
      return { label: "Failed", tone: "error" };
    default:
      return { label: "Planned", tone: "neutral" };
  }
}

function normalizeModalError(
  error: unknown,
  fallbackMessage: string,
): ModalErrorState {
  if (error instanceof RigSlateApiError) {
    return {
      errorCode: error.errorCode,
      message: error.message || fallbackMessage,
      primaryAction: error.primaryAction || "Dismiss",
      diagnosticDetails: error.diagnosticDetail ?? {
        error_code: error.errorCode,
        status: error.status,
        message: error.message,
      },
    };
  }
  if (error instanceof Error) {
    return {
      errorCode: "FILM_DIRECTOR_ERROR",
      message: error.message || fallbackMessage,
      primaryAction: "Dismiss",
      diagnosticDetails: error.stack ?? error.message,
    };
  }
  return {
    errorCode: "FILM_DIRECTOR_ERROR",
    message: fallbackMessage,
    primaryAction: "Dismiss",
    diagnosticDetails: String(error),
  };
}

function slugifyFilename(title: string): string {
  const cleaned = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return cleaned.length > 0 ? `${cleaned}.mp4` : "rigslate_film.mp4";
}

export function PromptToFilmModal({
  open,
  onClose,
  projectId,
  projectName = null,
  defaultAspectRatio = "16:9",
  initialPrompt,
  initialVisualStyle,
  initialTitle,
  initialTargetDurationSec,
  presets,
  systemStatus,
  characterRefs,
  onUploadCharacterRef,
  onFilmActivity,
  onOpenShotsInStudio,
}: PromptToFilmModalProps): React.JSX.Element | null {
  const queryClient = useQueryClient();
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const descriptionId = `${baseId}-description`;
  const filmTitleInputId = `${baseId}-film-title`;
  const promptInputId = `${baseId}-prompt`;
  const styleSelectId = `${baseId}-style`;
  const filmGrainId = `${baseId}-film-grain`;
  const upscaleEngineId = `${baseId}-upscale-engine`;
  const aspectSelectId = `${baseId}-aspect`;
  const engineSelectId = `${baseId}-engine`;
  const audioSelectId = `${baseId}-audio`;
  const crossfadeSelectId = `${baseId}-crossfade`;
  const finishingPanelId = `${baseId}-finishing-panel`;
  const voiceoverScriptId = `${baseId}-voiceover-script`;
  const narratorVoiceId = `${baseId}-narrator-voice`;
  const musicPromptId = `${baseId}-music-prompt`;
  const lutSelectId = `${baseId}-lut-preset`;
  const deliveryAspectId = `${baseId}-delivery-aspect`;

  const dialogRef = useRef<HTMLDivElement | null>(null);
  const scrollBodyRef = useRef<HTMLDivElement | null>(null);
  const charRefFileInputRef = useRef<HTMLInputElement | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const polishAbortRef = useRef<AbortController | null>(null);
  const wasOpenRef = useRef<boolean>(false);
  const notifiedCompletedIdsRef = useRef<Set<string>>(new Set());
  const submittedFinishingByJobIdRef = useRef<
    Record<string, FilmFinishingSnapshot>
  >({});

  const [step, setStep] = useState<ModalStep>("brief");
  const [title, setTitle] = useState<string>("");
  const [prompt, setPrompt] = useState<string>("");
  const [targetDurationSec, setTargetDurationSec] =
    useState<FilmLengthPreset>(30);
  const [visualStyle, setVisualStyle] =
    useState<VisualStyle>("live_action_realism");
  const [subtleFilmGrain, setSubtleFilmGrain] = useState<boolean>(false);
  const [outputResolution, setOutputResolution] =
    useState<OutputResolution>("1080p");
  const [upscaleEngine, setUpscaleEngine] =
    useState<UpscaleEngine>("seedvr2_3b");
  const [aspectRatio, setAspectRatio] =
    useState<AspectRatio>(defaultAspectRatio);
  const [engineBackend, setEngineBackend] =
    useState<EngineBackend>("wan22_i2v");
  const [audioMode, setAudioMode] = useState<AudioMode>("mmaudio");
  const [audioCrossfadeMs, setAudioCrossfadeMs] =
    useState<AudioCrossfadeMs>(150);
  const [selectedRefIds, setSelectedRefIds] = useState<string[]>([]);
  const [finishingExpanded, setFinishingExpanded] = useState<boolean>(true);
  const [voiceoverScript, setVoiceoverScript] = useState<string>("");
  const [voiceId, setVoiceId] = useState<string>(DEFAULT_NARRATOR_VOICE_ID);
  const [musicPrompt, setMusicPrompt] = useState<string>("");
  const [lutPreset, setLutPreset] = useState<LutPreset>("none");
  const [subtitleMode, setSubtitleMode] = useState<SubtitleMode>("off");
  const [deliveryAspect, setDeliveryAspect] =
    useState<DeliveryAspect>("source");

  const [plan, setPlan] = useState<FilmPlanOut | null>(null);
  const [editableShots, setEditableShots] = useState<PlannedShotBeat[]>([]);
  const [shotsModified, setShotsModified] = useState<boolean>(false);
  const [activeFilmId, setActiveFilmId] = useState<string | null>(null);
  const [activeFilmFallback, setActiveFilmFallback] =
    useState<FilmJobOut | null>(null);

  const [isPlanning, setIsPlanning] = useState<boolean>(false);
  const [isPolishing, setIsPolishing] = useState<boolean>(false);
  const [polishResult, setPolishResult] = useState<PromptPolishResponse | null>(
    null,
  );
  const [polishError, setPolishError] = useState<string | null>(null);
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [isCancelling, setIsCancelling] = useState<boolean>(false);
  const [isResuming, setIsResuming] = useState<boolean>(false);
  const [uploadingRef, setUploadingRef] = useState<boolean>(false);
  const [errorState, setErrorState] = useState<ModalErrorState | null>(null);

  const activeTierId: HardwareTierId =
    systemStatus?.hardware.active_tier ?? "tier_mid_12g";
  const isTwoKDisabled =
    activeTierId === "tier_low_8g" || activeTierId === "tier_mid_12g";
  const effectiveOutputResolution: OutputResolution =
    isTwoKDisabled && outputResolution === "2k" ? "1080p" : outputResolution;
  const effectiveUpscaleEngine: UpscaleEngine =
    isTwoKDisabled && upscaleEngine === "seedvr2_7b"
      ? "seedvr2_3b"
      : upscaleEngine;

  const availableRefIds = useMemo(
    () => new Set(characterRefs.map((asset) => asset.id)),
    [characterRefs],
  );

  const effectiveSelectedRefIds = useMemo(() => {
    if (availableRefIds.size === 0) {
      return selectedRefIds.slice(0, MAX_CHARACTER_REFS);
    }
    return selectedRefIds
      .filter((id) => availableRefIds.has(id))
      .slice(0, MAX_CHARACTER_REFS);
  }, [availableRefIds, selectedRefIds]);

  const projectFilmsQuery = useQuery({
    queryKey: ["films", projectId],
    queryFn: ({ signal }) => listProjectFilms(projectId ?? "", signal),
    enabled: open && Boolean(projectId),
    staleTime: 0,
  });

  const activeFilmQuery = useQuery({
    queryKey: ["film-job", activeFilmId],
    queryFn: ({ signal }) => getFilmJob(activeFilmId ?? "", signal),
    enabled: open && step === "progress" && Boolean(activeFilmId),
    staleTime: 0,
    refetchInterval: (query) => {
      const currentStatus =
        query.state.data?.status ?? activeFilmFallback?.status;
      if (currentStatus && isActiveFilmStatus(currentStatus)) {
        return FILM_POLL_INTERVAL_MS;
      }
      return false;
    },
  });

  const activeFilmJob = activeFilmQuery.data ?? activeFilmFallback;
  const recentFilms = useMemo(
    () => projectFilmsQuery.data ?? [],
    [projectFilmsQuery.data],
  );

  useEffect(() => {
    if (!open) {
      wasOpenRef.current = false;
      polishAbortRef.current?.abort();
      polishAbortRef.current = null;
      setIsPolishing(false);
      return;
    }
    if (wasOpenRef.current) {
      return;
    }
    wasOpenRef.current = true;
    setErrorState(null);
    setPolishError(null);
    setPolishResult(null);
    setAspectRatio(defaultAspectRatio);
    if (initialPrompt !== undefined) {
      setPrompt(initialPrompt);
      if (initialPrompt.trim().length > 0) {
        setStep("brief");
      }
    }
    if (initialVisualStyle !== undefined) {
      setVisualStyle(initialVisualStyle);
    }
    if (initialTitle !== undefined) {
      setTitle(initialTitle);
    }
    if (initialTargetDurationSec !== undefined) {
      setTargetDurationSec(initialTargetDurationSec);
    }
  }, [
    open,
    defaultAspectRatio,
    initialPrompt,
    initialVisualStyle,
    initialTitle,
    initialTargetDurationSec,
  ]);

  useEffect(() => {
    if (!open) {
      return;
    }
    dialogRef.current?.focus();
  }, [open]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
      polishAbortRef.current?.abort();
      polishAbortRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!activeFilmJob) {
      return;
    }
    if (
      activeFilmJob.status === "completed" &&
      !notifiedCompletedIdsRef.current.has(activeFilmJob.id)
    ) {
      notifiedCompletedIdsRef.current.add(activeFilmJob.id);
      void queryClient.invalidateQueries({ queryKey: ["films"] });
      void queryClient.invalidateQueries({ queryKey: ["shots"] });
      void queryClient.invalidateQueries({ queryKey: ["takes"] });
      void queryClient.invalidateQueries({ queryKey: ["assets"] });
      void queryClient.invalidateQueries({ queryKey: ["timeline"] });
      void queryClient.invalidateQueries({ queryKey: ["queue"] });
      onFilmActivity?.("completed", activeFilmJob);
    }
  }, [activeFilmJob, onFilmActivity, queryClient]);

  const isBusyMutation =
    isPlanning || isPolishing || isGenerating || isCancelling || isResuming;

  const handleRequestClose = useCallback(() => {
    if (isPlanning || isGenerating) {
      return;
    }
    onClose();
  }, [isGenerating, isPlanning, onClose]);

  useEffect(() => {
    if (!open) {
      return;
    }

    const handleWindowKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      handleRequestClose();
    };

    window.addEventListener("keydown", handleWindowKeyDown, true);
    return () => {
      window.removeEventListener("keydown", handleWindowKeyDown, true);
    };
  }, [open, handleRequestClose]);

  const handleDialogKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      handleRequestClose();
      return;
    }

    if (event.key === "Tab" && dialogRef.current) {
      const focusables = dialogRef.current.querySelectorAll<HTMLElement>(
        'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
      );
      if (focusables.length === 0) {
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (!first || !last) {
        return;
      }
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
  };

  const buildPlanRequestPayload = useCallback((): FilmPlanRequest => {
    const trimmedTitle = title.trim();
    const payload: FilmPlanRequest = {
      title: trimmedTitle.length > 0 ? trimmedTitle : null,
      prompt: prompt.trim(),
      visual_style: visualStyle,
      subtle_film_grain:
        visualStyle === "live_action_realism" ? subtleFilmGrain : false,
      target_duration_sec: targetDurationSec,
      aspect_ratio: aspectRatio,
      output_resolution: effectiveOutputResolution,
      upscale_engine: effectiveUpscaleEngine,
      audio_mode: audioMode,
      audio_crossfade_ms: audioMode === "off" ? 0 : audioCrossfadeMs,
      engine_backend: engineBackend,
      character_ref_asset_ids: effectiveSelectedRefIds,
    };
    if (systemStatus?.hardware.tier_overridden) {
      payload.tier_override = systemStatus.hardware.active_tier;
    }
    const trimmedVoiceover = voiceoverScript.trim();
    if (trimmedVoiceover.length > 0) {
      payload.voiceover_script = trimmedVoiceover;
      payload.voice_id = voiceId;
    }
    const trimmedMusic = musicPrompt.trim();
    if (trimmedMusic.length > 0) {
      payload.music_prompt = trimmedMusic;
    }
    if (lutPreset !== "none") {
      payload.lut_preset = lutPreset;
    }
    if (subtitleMode !== "off") {
      payload.subtitle_mode = subtitleMode;
    }
    if (deliveryAspect !== "source") {
      payload.delivery_aspect = deliveryAspect;
    }
    return payload;
  }, [
    aspectRatio,
    audioCrossfadeMs,
    audioMode,
    deliveryAspect,
    effectiveOutputResolution,
    effectiveSelectedRefIds,
    effectiveUpscaleEngine,
    engineBackend,
    lutPreset,
    musicPrompt,
    prompt,
    subtitleMode,
    subtleFilmGrain,
    systemStatus?.hardware.active_tier,
    systemStatus?.hardware.tier_overridden,
    targetDurationSec,
    title,
    visualStyle,
    voiceId,
    voiceoverScript,
  ]);

  const handlePolishPrompt = async () => {
    const trimmed = prompt.trim();
    if (trimmed.length < MIN_PROMPT_LENGTH || isPlanning || isPolishing) {
      return;
    }

    polishAbortRef.current?.abort();
    const controller = new AbortController();
    polishAbortRef.current = controller;

    setPolishError(null);
    setIsPolishing(true);
    try {
      const result = await polishPrompt(
        {
          prompt: trimmed.slice(0, MAX_POLISH_INPUT_LENGTH),
          visual_style: visualStyle,
        },
        controller.signal,
      );
      if (controller.signal.aborted) {
        return;
      }
      setPrompt(result.polished_prompt.slice(0, MAX_PROMPT_LENGTH));
      setPolishResult(result);
    } catch (error: unknown) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      setPolishError(
        normalizeModalError(error, "Unable to polish film prompt.").message,
      );
    } finally {
      if (polishAbortRef.current === controller) {
        polishAbortRef.current = null;
      }
      setIsPolishing(false);
    }
  };

  const handleRevertPolish = () => {
    if (!polishResult) {
      return;
    }
    setPrompt(polishResult.original_prompt);
    setPolishResult(null);
    setPolishError(null);
  };

  const handlePlanSubmit = async (event?: FormEvent<HTMLFormElement>) => {
    event?.preventDefault();
    if (!projectId) {
      setErrorState({
        errorCode: "NO_ACTIVE_PROJECT",
        message: "Select or create a project before planning a film.",
        primaryAction: "Dismiss",
      });
      return;
    }
    const cleanedPrompt = prompt.trim();
    if (cleanedPrompt.length < MIN_PROMPT_LENGTH) {
      setErrorState({
        errorCode: "VALIDATION_ERROR",
        message:
          "Enter a film prompt (at least 3 characters) to plan a storyboard.",
        primaryAction: "Dismiss",
      });
      return;
    }

    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setErrorState(null);
    setIsPlanning(true);
    try {
      const result = await planFilm(
        projectId,
        buildPlanRequestPayload(),
        controller.signal,
      );
      if (controller.signal.aborted) {
        return;
      }
      setPlan(result);
      setEditableShots(result.shots.map((beat) => ({ ...beat })));
      setShotsModified(false);
      setStep("storyboard");
      scrollBodyRef.current?.scrollTo({ top: 0, behavior: "smooth" });
    } catch (error: unknown) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      setErrorState(
        normalizeModalError(error, "Unable to plan multi-shot storyboard."),
      );
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setIsPlanning(false);
    }
  };

  const handleGenerateFilm = async () => {
    if (!projectId || !plan || editableShots.length === 0 || isGenerating) {
      return;
    }

    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    const normalizedShots: PlannedShotBeat[] = editableShots.map(
      (shot, index) => ({
        ...shot,
        index,
        title:
          shot.title.trim() || `Shot ${String(index + 1).padStart(2, "0")}`,
        prompt: shot.prompt.trim() || plan.prompt,
        chain_from_previous: index === 0 ? false : shot.chain_from_previous,
      }),
    );

    const requestPayload: FilmGenerateRequest = {
      ...buildPlanRequestPayload(),
      title: title.trim() || plan.title,
      shots: normalizedShots,
    };

    setErrorState(null);
    setIsGenerating(true);
    try {
      const job = await generateFilm(
        projectId,
        requestPayload,
        controller.signal,
      );
      if (controller.signal.aborted) {
        return;
      }
      submittedFinishingByJobIdRef.current[job.id] = {
        voiceover_script: requestPayload.voiceover_script,
        voice_id: requestPayload.voice_id,
        music_prompt: requestPayload.music_prompt,
        lut_preset: requestPayload.lut_preset,
        subtitle_mode: requestPayload.subtitle_mode,
        delivery_aspect: requestPayload.delivery_aspect,
      };
      setActiveFilmId(job.id);
      setActiveFilmFallback(job);
      queryClient.setQueryData(["film-job", job.id], job);
      setStep("progress");
      void queryClient.invalidateQueries({ queryKey: ["films", projectId] });
      void queryClient.invalidateQueries({ queryKey: ["shots", projectId] });
      void queryClient.invalidateQueries({ queryKey: ["queue"] });
      onFilmActivity?.("started", job);
      scrollBodyRef.current?.scrollTo({ top: 0, behavior: "smooth" });
    } catch (error: unknown) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      setErrorState(
        normalizeModalError(error, "Unable to launch film generation job."),
      );
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setIsGenerating(false);
    }
  };

  const handleCancelFilm = async () => {
    if (!activeFilmJob || isCancelling) {
      return;
    }
    setErrorState(null);
    setIsCancelling(true);
    try {
      const updated = await cancelFilmJob(activeFilmJob.id);
      setActiveFilmFallback(updated);
      queryClient.setQueryData(["film-job", updated.id], updated);
      void queryClient.invalidateQueries({ queryKey: ["films", projectId] });
      void queryClient.invalidateQueries({ queryKey: ["queue"] });
    } catch (error: unknown) {
      setErrorState(
        normalizeModalError(error, "Unable to cancel film generation."),
      );
    } finally {
      setIsCancelling(false);
    }
  };

  const handleResumeFilm = async () => {
    if (!activeFilmJob || isResuming) {
      return;
    }
    setErrorState(null);
    setIsResuming(true);
    try {
      const updated = await resumeFilmJob(activeFilmJob.id);
      notifiedCompletedIdsRef.current.delete(updated.id);
      setActiveFilmFallback(updated);
      queryClient.setQueryData(["film-job", updated.id], updated);
      void queryClient.invalidateQueries({ queryKey: ["films", projectId] });
      void queryClient.invalidateQueries({ queryKey: ["queue"] });
      onFilmActivity?.("resumed", updated);
    } catch (error: unknown) {
      setErrorState(
        normalizeModalError(error, "Unable to resume film generation."),
      );
    } finally {
      setIsResuming(false);
    }
  };

  const handleOpenExistingFilm = (job: FilmJobOut) => {
    setErrorState(null);
    setActiveFilmId(job.id);
    setActiveFilmFallback(job);
    queryClient.setQueryData(["film-job", job.id], job);
    if (job.status === "completed") {
      notifiedCompletedIdsRef.current.add(job.id);
    }
    setStep("progress");
    scrollBodyRef.current?.scrollTo({ top: 0, behavior: "smooth" });
  };

  const handleToggleCharacterRef = (assetId: string) => {
    setSelectedRefIds((current) => {
      if (current.includes(assetId)) {
        return current.filter((id) => id !== assetId);
      }
      if (current.length >= MAX_CHARACTER_REFS) {
        return current;
      }
      return [...current, assetId];
    });
  };

  const handleUploadCharacterRefFile = async (
    event: ChangeEvent<HTMLInputElement>,
  ) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) {
      return;
    }
    setErrorState(null);
    setUploadingRef(true);
    try {
      const uploaded = await onUploadCharacterRef(file);
      setSelectedRefIds((current) => {
        if (
          current.includes(uploaded.id) ||
          current.length >= MAX_CHARACTER_REFS
        ) {
          return current;
        }
        return [...current, uploaded.id];
      });
    } catch (error: unknown) {
      setErrorState(
        normalizeModalError(
          error,
          "Unable to upload character continuity portrait.",
        ),
      );
    } finally {
      setUploadingRef(false);
    }
  };

  const handleUpdateShot = (
    index: number,
    patch: Partial<PlannedShotBeat>,
  ) => {
    setShotsModified(true);
    setEditableShots((current) =>
      current.map((shot, i) => {
        if (i !== index) {
          return shot;
        }
        let nextEstimated = shot.estimated_seconds;
        if (
          patch.duration_sec !== undefined &&
          patch.duration_sec !== shot.duration_sec &&
          shot.estimated_seconds > 0
        ) {
          nextEstimated = Math.max(
            5,
            Math.round(
              (shot.estimated_seconds * patch.duration_sec) / shot.duration_sec,
            ),
          );
        }
        return {
          ...shot,
          ...patch,
          estimated_seconds: patch.estimated_seconds ?? nextEstimated,
        };
      }),
    );
  };

  const handleAddShot = () => {
    setShotsModified(true);
    setEditableShots((current) => {
      const nextIndex = current.length;
      const defaultPresetId = presets[0]?.id ?? "dolly_push_in";
      const averageEstimated =
        current.length > 0
          ? Math.round(
              current.reduce((acc, item) => acc + item.estimated_seconds, 0) /
                current.length,
            )
          : 45;
      const lastShot = current[current.length - 1];
      const newBeat: PlannedShotBeat = {
        index: nextIndex,
        title: `Shot ${String(nextIndex + 1).padStart(2, "0")} - Continuation`,
        beat_role: "continuation",
        prompt: lastShot?.prompt ?? plan?.prompt ?? prompt.trim(),
        negative_prompt: lastShot?.negative_prompt ?? "",
        preset_id: lastShot?.preset_id ?? defaultPresetId,
        duration_sec: 5,
        chain_from_previous: nextIndex > 0,
        audio_prompt:
          audioMode !== "off" ? (lastShot?.audio_prompt ?? "") : "",
        estimated_seconds: Math.max(10, averageEstimated),
      };
      return [...current, newBeat];
    });
  };

  const handleRemoveShot = (index: number) => {
    setShotsModified(true);
    setEditableShots((current) => {
      if (current.length <= 1) {
        return current;
      }
      return current
        .filter((_, i) => i !== index)
        .map((beat, newIndex) => ({
          ...beat,
          index: newIndex,
          chain_from_previous:
            newIndex === 0 ? false : beat.chain_from_previous,
        }));
    });
  };

  const handleOpenShotsInStudioClick = () => {
    if (!activeFilmJob) {
      onClose();
      return;
    }
    void queryClient.invalidateQueries({ queryKey: ["shots"] });
    void queryClient.invalidateQueries({ queryKey: ["takes"] });
    void queryClient.invalidateQueries({ queryKey: ["assets"] });
    void queryClient.invalidateQueries({ queryKey: ["films"] });
    if (onOpenShotsInStudio) {
      onOpenShotsInStudio(activeFilmJob);
    } else {
      onClose();
    }
  };

  const storyboardDurationSec = useMemo(
    () => editableShots.reduce((sum, beat) => sum + beat.duration_sec, 0),
    [editableShots],
  );

  const storyboardEtaLabel = useMemo(() => {
    if (!plan) {
      return "";
    }
    if (!shotsModified) {
      return plan.estimated_minutes_label;
    }
    const totalEstSeconds = editableShots.reduce(
      (sum, beat) => sum + beat.estimated_seconds,
      0,
    );
    return formatEtaSeconds(totalEstSeconds);
  }, [editableShots, plan, shotsModified]);

  const activeStyleHint =
    VISUAL_STYLE_OPTIONS.find((option) => option.value === visualStyle)?.hint ??
    "";

  const activeFinishingCount = useMemo(() => {
    let count = 0;
    if (voiceoverScript.trim().length > 0) count += 1;
    if (musicPrompt.trim().length > 0) count += 1;
    if (lutPreset !== "none") count += 1;
    if (subtitleMode !== "off") count += 1;
    if (deliveryAspect !== "source") count += 1;
    return count;
  }, [deliveryAspect, lutPreset, musicPrompt, subtitleMode, voiceoverScript]);

  const storyboardFinishingPills = useMemo(() => {
    if (!plan) {
      return [];
    }
    const trimmedVo = voiceoverScript.trim();
    const trimmedMusic = musicPrompt.trim();
    return buildFinishingSummaryPills({
      voiceover_script:
        plan.voiceover_script !== undefined
          ? plan.voiceover_script
          : trimmedVo.length > 0
            ? trimmedVo
            : null,
      voice_id: plan.voice_id ?? voiceId,
      music_prompt:
        plan.music_prompt !== undefined
          ? plan.music_prompt
          : trimmedMusic.length > 0
            ? trimmedMusic
            : null,
      lut_preset: plan.lut_preset ?? lutPreset,
      subtitle_mode: plan.subtitle_mode ?? subtitleMode,
      delivery_aspect: plan.delivery_aspect ?? deliveryAspect,
    });
  }, [
    deliveryAspect,
    lutPreset,
    musicPrompt,
    plan,
    subtitleMode,
    voiceId,
    voiceoverScript,
  ]);

  const progressFinishingPills = useMemo(() => {
    if (!activeFilmJob) {
      return [];
    }
    const fallback = submittedFinishingByJobIdRef.current[activeFilmJob.id];
    return buildFinishingSummaryPills({
      voiceover_script:
        activeFilmJob.voiceover_script !== undefined
          ? activeFilmJob.voiceover_script
          : fallback?.voiceover_script,
      voice_id: activeFilmJob.voice_id ?? fallback?.voice_id,
      music_prompt:
        activeFilmJob.music_prompt !== undefined
          ? activeFilmJob.music_prompt
          : fallback?.music_prompt,
      lut_preset: activeFilmJob.lut_preset ?? fallback?.lut_preset,
      subtitle_mode: activeFilmJob.subtitle_mode ?? fallback?.subtitle_mode,
      delivery_aspect:
        activeFilmJob.delivery_aspect ?? fallback?.delivery_aspect,
    });
  }, [activeFilmJob]);

  const canPlan =
    projectId !== null &&
    prompt.trim().length >= MIN_PROMPT_LENGTH &&
    !isPlanning &&
    !isPolishing &&
    !uploadingRef;

  const progressStats = useMemo(() => {
    if (!activeFilmJob) {
      return { completed: 0, total: 1, percent: 0 };
    }
    const total = Math.max(
      1,
      activeFilmJob.total_shots_count || activeFilmJob.plan.length,
    );
    const completed = Math.min(
      total,
      Math.max(0, activeFilmJob.completed_shots_count),
    );
    if (activeFilmJob.status === "completed") {
      return { completed: total, total, percent: 100 };
    }
    if (activeFilmJob.status === "exporting") {
      return { completed, total, percent: 95 };
    }
    const percent = Math.min(94, Math.round((completed / total) * 100));
    return { completed, total, percent };
  }, [activeFilmJob]);

  if (!open) {
    return null;
  }

  const stageBadge = activeFilmJob
    ? formatFilmStageBadge(activeFilmJob)
    : { label: "Queued", tone: "accent" as BadgeTone };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#050608]/85 p-2.5 backdrop-blur-md sm:p-6"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) {
          handleRequestClose();
        }
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={descriptionId}
        tabIndex={-1}
        onKeyDown={handleDialogKeyDown}
        className="flex max-h-[92vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#111318] text-[#ECEEF2] shadow-2xl outline-none"
      >
        {/* MODAL HEADER */}
        <header className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] bg-[#111318] px-4 py-3.5 sm:px-5">
          <div className="flex min-w-0 flex-wrap items-center gap-2.5">
            <span className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[#E05A2B]/40 bg-[#E05A2B]/14 text-[#E05A2B]">
              <Clapperboard className="h-4 w-4" aria-hidden="true" />
            </span>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h2
                  id={titleId}
                  className="truncate text-sm font-semibold tracking-[-0.01em] text-[#ECEEF2]"
                >
                  Prompt-to-Film Director
                </h2>
                <Badge
                  tone="neutral"
                  mono
                  className="rounded-full border-white/[0.08] bg-white/[0.04] text-[#C8CEDB]"
                >
                  {TIER_LABELS[activeTierId].shortLabel}
                </Badge>
                {projectName && (
                  <Badge
                    tone="accent"
                    className="max-w-[180px] rounded-full border-[#E05A2B]/35 bg-[#E05A2B]/12"
                  >
                    <span className="truncate">{projectName}</span>
                  </Badge>
                )}
              </div>
              <p
                id={descriptionId}
                className="mt-0.5 truncate text-[11px] text-[#9CA3B2]"
              >
                Plan, customize, and render a multi-shot film with synced audio
                and final MP4 export.
              </p>
            </div>
          </div>

          <Button
            variant="ghost"
            size="sm"
            onClick={handleRequestClose}
            disabled={isPlanning || isGenerating}
            aria-label="Close Prompt-to-Film Director"
            className="min-h-[44px] min-w-[44px] shrink-0 rounded-lg px-2 text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2] sm:min-h-[32px] sm:min-w-[32px]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </Button>
        </header>

        {/* STEP RAIL */}
        <nav
          aria-label="Prompt-to-Film workflow steps"
          className="grid shrink-0 grid-cols-3 gap-1 border-b border-white/[0.06] bg-[#0B0C10] px-4 py-2 sm:px-5"
        >
          {(
            [
              { id: "brief", num: "1", label: "Director Brief" },
              { id: "storyboard", num: "2", label: "Storyboard & ETA" },
              { id: "progress", num: "3", label: "Production & Player" },
            ] as ReadonlyArray<{ id: ModalStep; num: string; label: string }>
          ).map((item) => {
            const isCurrent = step === item.id;
            const isClickable =
              !isBusyMutation &&
              (item.id === "brief" ||
                (item.id === "storyboard" && plan !== null) ||
                (item.id === "progress" && activeFilmJob !== null));
            return (
              <button
                key={item.id}
                type="button"
                disabled={!isClickable}
                aria-current={isCurrent ? "step" : undefined}
                onClick={() => {
                  if (isClickable) {
                    setErrorState(null);
                    setStep(item.id);
                  }
                }}
                className={[
                  "flex min-h-[36px] min-w-0 items-center justify-center gap-2 rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors",
                  isCurrent
                    ? "border-[#E05A2B]/55 bg-[#E05A2B]/14 text-[#F2F4F8]"
                    : isClickable
                      ? "border-transparent bg-transparent text-[#9CA3B2] hover:bg-white/[0.04] hover:text-[#ECEEF2]"
                      : "cursor-default border-transparent bg-transparent text-[#687083]",
                ].join(" ")}
              >
                <span
                  className={[
                    "font-mono-tabular inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px]",
                    isCurrent
                      ? "bg-[#E05A2B] text-white"
                      : "border border-white/[0.12] bg-[#14171E] text-[#9CA3B2]",
                  ].join(" ")}
                >
                  {item.num}
                </span>
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* SCROLLABLE BODY */}
        <div
          ref={scrollBodyRef}
          className="min-h-0 flex-1 overflow-x-hidden overflow-y-auto p-4 sm:p-5"
        >
          {projectId === null && (
            <div
              role="status"
              className="mb-4 flex items-start gap-2.5 rounded-xl border border-[#E2A93B]/35 bg-[#1E1910] px-3.5 py-2.5 text-xs text-[#F0C05E]"
            >
              <AlertTriangle
                className="mt-0.5 h-4 w-4 shrink-0 text-[#E2A93B]"
                aria-hidden="true"
              />
              <span>
                Select or create a project before planning a Prompt-to-Film
                production.
              </span>
            </div>
          )}

          {errorState && (
            <div className="mb-4">
              <ErrorBanner
                errorCode={errorState.errorCode}
                message={errorState.message}
                primaryAction={errorState.primaryAction}
                onAction={() => setErrorState(null)}
                onDismiss={() => setErrorState(null)}
                diagnosticDetails={errorState.diagnosticDetails}
              />
            </div>
          )}

          {/* STEP 1: DIRECTOR BRIEF */}
          {step === "brief" && (
            <form
              id={`${baseId}-brief-form`}
              onSubmit={(event) => {
                void handlePlanSubmit(event);
              }}
              className="space-y-4"
              noValidate
            >
              {/* Recent / Active Film History Strip */}
              {recentFilms.length > 0 && (
                <section
                  aria-label="Recent film productions"
                  className="rounded-xl border border-white/[0.08] bg-[#0B0C10] p-3.5"
                >
                  <div className="mb-2.5 flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.08em] text-[#C8CEDB]">
                      <History
                        className="h-3.5 w-3.5 text-[#E05A2B]"
                        aria-hidden="true"
                      />
                      <span>Project Film History</span>
                    </div>
                    <Badge tone="neutral" mono>
                      {recentFilms.length}{" "}
                      {recentFilms.length === 1 ? "film" : "films"}
                    </Badge>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {recentFilms.slice(0, 4).map((job) => {
                      const badge = formatFilmStageBadge(job);
                      return (
                        <div
                          key={job.id}
                          className="flex min-w-0 items-center justify-between gap-2.5 rounded-lg border border-white/[0.07] bg-[#111318] px-3 py-2"
                        >
                          <div className="min-w-0 flex-1">
                            <p className="truncate text-xs font-medium text-[#F2F4F8]">
                              {job.title}
                            </p>
                            <div className="mt-1 flex flex-wrap items-center gap-1.5">
                              <Badge tone={badge.tone} dot>
                                {badge.label}
                              </Badge>
                              <span className="font-mono-tabular text-[11px] text-[#9CA3B2]">
                                {job.completed_shots_count}/
                                {job.total_shots_count} shots
                              </span>
                            </div>
                          </div>
                          <Button
                            variant="secondary"
                            size="sm"
                            onClick={() => handleOpenExistingFilm(job)}
                            className="shrink-0 rounded-lg"
                          >
                            {job.status === "completed" ? "Watch" : "Open"}
                          </Button>
                        </div>
                      );
                    })}
                  </div>
                </section>
              )}

              <div className="grid min-w-0 grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,0.85fr)]">
                {/* LEFT COLUMN: Story Prompt + Length + Resolution */}
                <div className="min-w-0 space-y-4">
                  <div className="space-y-3 rounded-xl border border-white/[0.08] bg-[#0B0C10] p-4">
                    <div className="space-y-1.5">
                      <label
                        htmlFor={filmTitleInputId}
                        className="block text-[11px] font-semibold uppercase tracking-[0.08em] text-[#C8CEDB]"
                      >
                        Film Title (Optional)
                      </label>
                      <input
                        id={filmTitleInputId}
                        data-testid="director-title-input"
                        type="text"
                        maxLength={MAX_TITLE_LENGTH}
                        value={title}
                        disabled={isPlanning}
                        onChange={(event) => setTitle(event.target.value)}
                        placeholder="Midnight Rain Pursuit"
                        className="min-h-[44px] sm:min-h-[36px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#111318] px-3 text-xs text-[#ECEEF2] placeholder:text-[#7D8596] transition-colors enabled:hover:border-white/[0.16] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:opacity-45"
                      />
                    </div>

                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <label
                          htmlFor={promptInputId}
                          className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]"
                        >
                          Film Premise & Visual Direction
                          <span
                            className="ml-1 text-[#E05A2B]"
                            aria-hidden="true"
                          >
                            *
                          </span>
                        </label>
                        <div className="flex items-center gap-2">
                          <span className="font-mono-tabular text-[11px] text-[#7D8596]">
                            {prompt.length} / {MAX_PROMPT_LENGTH}
                          </span>
                          <Button
                            type="button"
                            variant="secondary"
                            size="sm"
                            data-testid="director-polish-btn"
                            loading={isPolishing}
                            disabled={
                              isPlanning ||
                              isPolishing ||
                              prompt.trim().length < MIN_PROMPT_LENGTH
                            }
                            onClick={() => {
                              void handlePolishPrompt();
                            }}
                            leftIcon={
                              <Wand2
                                className="h-3.5 w-3.5"
                                aria-hidden="true"
                              />
                            }
                            className="min-h-[44px] sm:min-h-[30px] rounded-lg border-white/[0.10] bg-[#171A21] text-[#F2F4F8] enabled:hover:border-[#E05A2B]/45 enabled:hover:bg-[#1E222C]"
                          >
                            Polish Prompt
                          </Button>
                        </div>
                      </div>
                      <textarea
                        id={promptInputId}
                        data-testid="director-prompt-input"
                        rows={5}
                        required
                        maxLength={MAX_PROMPT_LENGTH}
                        value={prompt}
                        disabled={isPlanning || isPolishing}
                        onChange={(event) => {
                          setPrompt(event.target.value);
                          if (polishError) {
                            setPolishError(null);
                          }
                        }}
                        placeholder="Describe your story arc, protagonist, setting, lighting, and atmosphere. Example: A lone courier walks through rain-slicked Tokyo alleys at midnight, stops as sodium headlights sweep past, then sprints across an elevated pedestrian bridge overlooking the glowing skyline."
                        className="min-h-[124px] w-full min-w-0 resize-y rounded-xl border border-white/[0.08] bg-[#111318] px-3.5 py-2.5 text-xs leading-relaxed text-[#ECEEF2] placeholder:text-[#7D8596] transition-colors enabled:hover:border-white/[0.16] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:opacity-45"
                      />

                      {polishError && (
                        <div
                          role="alert"
                          className="flex items-start gap-2 rounded-lg border border-[#E04F5F]/35 bg-[#1C1215] px-3 py-2 text-xs text-[#F8A5AE]"
                        >
                          <AlertTriangle
                            className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#E04F5F]"
                            aria-hidden="true"
                          />
                          <span className="min-w-0 break-words">
                            {polishError}
                          </span>
                        </div>
                      )}

                      {polishResult && (
                        <div
                          data-testid="director-polish-result"
                          role="status"
                          aria-live="polite"
                          className="flex flex-col gap-2 rounded-xl border border-[#3FB97C]/25 bg-[#0E1713] px-3 py-2.5 sm:flex-row sm:items-center sm:justify-between"
                        >
                          <div className="min-w-0 space-y-1.5">
                            <div className="flex flex-wrap items-center gap-2">
                              <Badge
                                tone="ready"
                                dot
                                data-testid="director-polish-cues-badge"
                              >
                                {polishResult.added_cues.length > 0
                                  ? `${polishResult.added_cues.length} ${
                                      polishResult.added_cues.length === 1
                                        ? "cue"
                                        : "cues"
                                    } added`
                                  : "Prompt polished"}
                              </Badge>
                              <span className="text-[11px] text-[#9FD6B9]">
                                Cinematography polish applied
                              </span>
                            </div>
                            {polishResult.added_cues.length > 0 && (
                              <div className="flex flex-wrap gap-1.5">
                                {polishResult.added_cues.map((cue, index) => (
                                  <span
                                    key={`${cue}-${index}`}
                                    className="inline-flex max-w-full items-center rounded-md border border-[#3FB97C]/22 bg-[#3FB97C]/10 px-2 py-0.5 text-[11px] font-medium text-[#C8F3DC]"
                                  >
                                    {cue}
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>

                          <Button
                            type="button"
                            variant="ghost"
                            size="sm"
                            data-testid="director-polish-revert-btn"
                            aria-label="Revert to original prompt"
                            onClick={handleRevertPolish}
                            leftIcon={
                              <RotateCcw
                                className="h-3.5 w-3.5"
                                aria-hidden="true"
                              />
                            }
                            className="min-h-[44px] sm:min-h-[30px] shrink-0 rounded-lg border border-white/[0.10] bg-[#14171E] text-[#F2F4F8] enabled:hover:bg-[#1E222D]"
                          >
                            Revert
                          </Button>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Target Length Segmented Selector */}
                  <div className="space-y-3 rounded-xl border border-white/[0.08] bg-[#0B0C10] p-4">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]">
                        Target Film Length
                      </span>
                      <span className="font-mono-tabular text-[11px] text-[#9CA3B2]">
                        {targetDurationSec === 10
                          ? "10 seconds"
                          : targetDurationSec === 30
                            ? "30 seconds"
                            : targetDurationSec === 60
                              ? "1 minute"
                              : "3 minutes"}
                      </span>
                    </div>
                    <div
                      role="group"
                      aria-label="Target film length"
                      className="grid grid-cols-2 gap-2 sm:grid-cols-4"
                    >
                      {LENGTH_PRESETS.map((preset) => {
                        const selected = targetDurationSec === preset.value;
                        return (
                          <button
                            key={preset.value}
                            type="button"
                            data-testid={`director-length-${preset.value}`}
                            aria-pressed={selected}
                            disabled={isPlanning}
                            onClick={() => setTargetDurationSec(preset.value)}
                            className={[
                              "flex min-h-[44px] flex-col items-center justify-center rounded-lg border px-2.5 py-1.5 text-center transition-colors",
                              "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                              "disabled:cursor-not-allowed disabled:opacity-45",
                              selected
                                ? "border-[#E05A2B] bg-[#E05A2B]/16 text-[#FFFFFF]"
                                : "border-white/[0.08] bg-[#111318] text-[#B5BCCB] hover:border-white/[0.16] hover:text-[#F2F4F8]",
                            ].join(" ")}
                          >
                            <span className="text-xs font-semibold">
                              {preset.label}
                            </span>
                            <span className="font-mono-tabular text-[10px] text-[#9CA3B2]">
                              {preset.shotsHint}
                            </span>
                          </button>
                        );
                      })}
                    </div>

                    {/* Output Resolution Segmented Selector */}
                    <div className="space-y-2 border-t border-white/[0.06] pt-3">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]">
                          Output Resolution
                        </span>
                        <span className="font-mono-tabular text-[11px] text-[#9CA3B2]">
                          {formatResolutionSummary(
                            effectiveOutputResolution,
                            effectiveUpscaleEngine,
                          )}
                        </span>
                      </div>

                      <div
                        role="group"
                        aria-label="Output resolution"
                        className="grid grid-cols-4 gap-1.5"
                      >
                        {RESOLUTION_OPTIONS.map((option) => {
                          const isTwoK = option.value === "2k";
                          const disabled =
                            isPlanning || (isTwoK && isTwoKDisabled);
                          const selected =
                            effectiveOutputResolution === option.value;
                          return (
                            <button
                              key={option.value}
                              type="button"
                              data-testid={`director-resolution-${option.value}`}
                              aria-pressed={selected}
                              disabled={disabled}
                              title={
                                isTwoK && isTwoKDisabled
                                  ? TWO_K_DISABLED_TOOLTIP
                                  : option.hint
                              }
                              onClick={() => {
                                setOutputResolution(option.value);
                                if (option.value === "2k" && !isTwoKDisabled) {
                                  setUpscaleEngine("seedvr2_7b");
                                }
                              }}
                              className={[
                                "min-h-[44px] sm:min-h-[36px] rounded-lg border px-2 text-xs font-semibold transition-colors",
                                "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                                "disabled:cursor-not-allowed disabled:opacity-40",
                                selected
                                  ? "border-[#E05A2B] bg-[#E05A2B]/16 text-[#FFFFFF]"
                                  : "border-white/[0.08] bg-[#111318] text-[#B5BCCB] enabled:hover:border-white/[0.16] enabled:hover:text-[#F2F4F8]",
                              ].join(" ")}
                            >
                              {option.label}
                            </button>
                          );
                        })}
                      </div>

                      {isTwoKDisabled && (
                        <p className="text-[11px] text-[#9CA3B2]">
                          {TWO_K_DISABLED_TOOLTIP}.
                        </p>
                      )}

                      {(effectiveOutputResolution === "1080p" ||
                        effectiveOutputResolution === "2k") && (
                        <div className="space-y-1 pt-1">
                          <label
                            htmlFor={upscaleEngineId}
                            className="block text-[11px] font-medium text-[#9CA3B2]"
                          >
                            Temporal Upscaler
                          </label>
                          <select
                            id={upscaleEngineId}
                            value={effectiveUpscaleEngine}
                            disabled={isPlanning}
                            onChange={(event) => {
                              const nextVal = event.target.value;
                              if (isUpscaleEngine(nextVal)) {
                                setUpscaleEngine(nextVal);
                              }
                            }}
                            className={NATIVE_SELECT_CLASSES}
                          >
                            {UPSCALE_ENGINE_OPTIONS.map((opt) => {
                              const optionDisabled =
                                opt.value === "seedvr2_7b" && isTwoKDisabled;
                              return (
                                <option
                                  key={opt.value}
                                  value={opt.value}
                                  disabled={optionDisabled}
                                  className="bg-[#111318] text-[#ECEEF2]"
                                >
                                  {optionDisabled
                                    ? `${opt.label} (16 GB+ VRAM)`
                                    : opt.label}
                                </option>
                              );
                            })}
                          </select>
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {/* RIGHT COLUMN: Style, Engine, Audio, Character Refs */}
                <div className="min-w-0 space-y-4">
                  <div className="space-y-3 rounded-xl border border-white/[0.08] bg-[#0B0C10] p-4">
                    <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]">
                      <SlidersHorizontal
                        className="h-3.5 w-3.5 text-[#E05A2B]"
                        aria-hidden="true"
                      />
                      <span>Look, Engine & Audio Pipeline</span>
                    </div>

                    <div className="space-y-1.5">
                      <label
                        htmlFor={styleSelectId}
                        className="block text-xs font-medium text-[#C8CEDB]"
                      >
                        Visual Style
                      </label>
                      <select
                        id={styleSelectId}
                        data-testid="director-style-select"
                        value={visualStyle}
                        disabled={isPlanning}
                        onChange={(event) => {
                          const nextVal = event.target.value;
                          if (isVisualStyle(nextVal)) {
                            setVisualStyle(nextVal);
                          }
                        }}
                        className={NATIVE_SELECT_CLASSES}
                      >
                        {VISUAL_STYLE_OPTIONS.map((option) => (
                          <option
                            key={option.value}
                            value={option.value}
                            className="bg-[#111318] text-[#ECEEF2]"
                          >
                            {option.label}
                          </option>
                        ))}
                      </select>
                      <p className="text-[11px] leading-snug text-[#8C93A3]">
                        {activeStyleHint}
                      </p>
                    </div>

                    {visualStyle === "live_action_realism" && (
                      <label
                        htmlFor={filmGrainId}
                        className="flex min-h-[40px] cursor-pointer items-center justify-between gap-2.5 rounded-lg border border-white/[0.07] bg-[#111318] px-3 py-2 text-xs text-[#ECEEF2]"
                      >
                        <span>Subtle 35mm film grain</span>
                        <input
                          id={filmGrainId}
                          data-testid="director-film-grain-checkbox"
                          type="checkbox"
                          checked={subtleFilmGrain}
                          disabled={isPlanning}
                          onChange={(event) =>
                            setSubtleFilmGrain(event.target.checked)
                          }
                          className="h-4 w-4 shrink-0 rounded border-white/20 bg-[#0B0C10] accent-[#E05A2B]"
                        />
                      </label>
                    )}

                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div className="min-w-0 space-y-1">
                        <label
                          htmlFor={aspectSelectId}
                          className="block text-xs font-medium text-[#C8CEDB]"
                        >
                          Aspect Ratio
                        </label>
                        <select
                          id={aspectSelectId}
                          data-testid="director-aspect-select"
                          value={aspectRatio}
                          disabled={isPlanning}
                          onChange={(event) => {
                            const nextVal = event.target.value;
                            if (isAspectRatio(nextVal)) {
                              setAspectRatio(nextVal);
                            }
                          }}
                          className={`font-mono-tabular ${NATIVE_SELECT_CLASSES}`}
                        >
                          {ASPECT_RATIO_OPTIONS.map((option) => (
                            <option
                              key={option.value}
                              value={option.value}
                              className="bg-[#111318] text-[#ECEEF2]"
                            >
                              {option.label}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="min-w-0 space-y-1">
                        <label
                          htmlFor={engineSelectId}
                          className="block text-xs font-medium text-[#C8CEDB]"
                        >
                          Video Engine
                        </label>
                        <select
                          id={engineSelectId}
                          data-testid="director-engine-select"
                          value={engineBackend}
                          disabled={isPlanning}
                          onChange={(event) => {
                            const nextVal = event.target.value;
                            if (isDirectorEngine(nextVal)) {
                              setEngineBackend(nextVal);
                              if (nextVal !== "ltx_i2v" && audioMode === "ltx_native") {
                                setAudioMode("mmaudio");
                              }
                            }
                          }}
                          className={NATIVE_SELECT_CLASSES}
                        >
                          {DIRECTOR_ENGINE_OPTIONS.map((option) => (
                            <option
                              key={option.value}
                              value={option.value}
                              className="bg-[#111318] text-[#ECEEF2]"
                            >
                              {option.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div className="min-w-0 space-y-1">
                        <label
                          htmlFor={audioSelectId}
                          className="block text-xs font-medium text-[#C8CEDB]"
                        >
                          Audio Pipeline
                        </label>
                        <select
                          id={audioSelectId}
                          data-testid="director-audio-select"
                          value={audioMode}
                          disabled={isPlanning}
                          onChange={(event) => {
                            const nextVal = event.target.value;
                            if (isAudioMode(nextVal)) {
                              setAudioMode(nextVal);
                              if (nextVal === "ltx_native") {
                                setEngineBackend("ltx_i2v");
                              }
                            }
                          }}
                          className={NATIVE_SELECT_CLASSES}
                        >
                          {AUDIO_MODE_OPTIONS.map((option) => (
                            <option
                              key={option.value}
                              value={option.value}
                              className="bg-[#111318] text-[#ECEEF2]"
                            >
                              {option.label}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="min-w-0 space-y-1">
                        <label
                          htmlFor={crossfadeSelectId}
                          className="block text-xs font-medium text-[#C8CEDB]"
                        >
                          Audio Crossfade
                        </label>
                        <select
                          id={crossfadeSelectId}
                          data-testid="director-crossfade-select"
                          value={audioCrossfadeMs}
                          disabled={isPlanning || audioMode === "off"}
                          onChange={(event) => {
                            const parsed = Number.parseInt(
                              event.target.value,
                              10,
                            );
                            if (isAudioCrossfadeMs(parsed)) {
                              setAudioCrossfadeMs(parsed);
                            }
                          }}
                          className={`font-mono-tabular ${NATIVE_SELECT_CLASSES}`}
                        >
                          {AUDIO_CROSSFADE_OPTIONS.map((option) => (
                            <option
                              key={option.value}
                              value={option.value}
                              className="bg-[#111318] text-[#ECEEF2]"
                            >
                              {option.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>
                  </div>

                  {/* Character Continuity References */}
                  <section
                    aria-label="Character continuity references"
                    className="space-y-3 rounded-xl border border-white/[0.08] bg-[#0B0C10] p-4"
                  >
                    <input
                      ref={charRefFileInputRef}
                      type="file"
                      accept="image/png,image/jpeg,image/webp"
                      aria-label="Upload character continuity portrait"
                      tabIndex={-1}
                      disabled={
                        isPlanning || uploadingRef || projectId === null
                      }
                      onChange={(event) => {
                        void handleUploadCharacterRefFile(event);
                      }}
                      className="sr-only"
                    />

                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]">
                            Character Continuity References
                          </h3>
                          <Badge
                            tone={
                              effectiveSelectedRefIds.length > 0
                                ? "accent"
                                : "neutral"
                            }
                            mono
                          >
                            {effectiveSelectedRefIds.length} /{" "}
                            {MAX_CHARACTER_REFS}
                          </Badge>
                        </div>
                        <p className="mt-0.5 text-[11px] text-[#8C93A3]">
                          Optional face or character portraits carried across
                          fresh-cut shots.
                        </p>
                      </div>

                      <Button
                        variant="secondary"
                        size="sm"
                        loading={uploadingRef}
                        disabled={
                          isPlanning || uploadingRef || projectId === null
                        }
                        onClick={() => charRefFileInputRef.current?.click()}
                        leftIcon={
                          <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                        }
                        className="shrink-0 rounded-lg"
                      >
                        Upload Portrait
                      </Button>
                    </div>

                    {characterRefs.length === 0 ? (
                      <div className="flex items-center gap-2.5 rounded-lg border border-dashed border-white/[0.1] bg-[#111318]/70 px-3 py-3 text-[11px] text-[#8C93A3]">
                        <UserRound
                          className="h-4 w-4 shrink-0 text-[#687083]"
                          aria-hidden="true"
                        />
                        <span>
                          No character portraits uploaded yet. Upload up to 3
                          portraits to lock subject identity across cuts.
                        </span>
                      </div>
                    ) : (
                      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                        {characterRefs.map((asset) => {
                          const checked = effectiveSelectedRefIds.includes(
                            asset.id,
                          );
                          const limitReached =
                            effectiveSelectedRefIds.length >=
                            MAX_CHARACTER_REFS;
                          const checkboxDisabled =
                            isPlanning || (!checked && limitReached);
                          const label = extractFilenameStem(
                            asset.rel_path,
                            asset.id,
                          );
                          return (
                            <label
                              key={asset.id}
                              className={[
                                "flex min-w-0 cursor-pointer flex-col overflow-hidden rounded-lg border transition-colors",
                                checked
                                  ? "border-[#E05A2B]/80 bg-[#14171F]"
                                  : "border-white/[0.08] bg-[#111318] hover:border-white/[0.16]",
                                checkboxDisabled
                                  ? "cursor-not-allowed opacity-50"
                                  : "",
                              ].join(" ")}
                            >
                              <div className="relative aspect-[4/3] w-full overflow-hidden bg-[#08090C]">
                                <img
                                  src={asset.media_url}
                                  alt={`Character reference ${label}`}
                                  className="h-full w-full object-cover object-top"
                                />
                              </div>
                              <div className="flex items-center gap-2 px-2 py-1.5">
                                <input
                                  type="checkbox"
                                  checked={checked}
                                  disabled={checkboxDisabled}
                                  onChange={() =>
                                    handleToggleCharacterRef(asset.id)
                                  }
                                  className="h-3.5 w-3.5 shrink-0 rounded border-white/20 bg-[#0B0C10] accent-[#E05A2B]"
                                />
                                <span
                                  title={label}
                                  className="truncate text-[11px] font-medium text-[#ECEEF2]"
                                >
                                  {label}
                                </span>
                              </div>
                            </label>
                          );
                        })}
                      </div>
                    )}
                  </section>
                </div>
              </div>

              {/* Audio, Look & Delivery Finishing Section */}
              <section
                aria-label="Audio, Look and Delivery"
                data-testid="director-finishing-section"
                className="overflow-hidden rounded-xl border border-white/[0.08] bg-[#0B0C10]"
              >
                <button
                  type="button"
                  aria-expanded={finishingExpanded}
                  aria-controls={finishingPanelId}
                  onClick={() => setFinishingExpanded((prev) => !prev)}
                  className="flex min-h-[44px] w-full items-center justify-between gap-3 px-4 py-2.5 text-left transition-colors hover:bg-white/[0.03] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#E05A2B]"
                >
                  <div className="flex min-w-0 flex-wrap items-center gap-2">
                    <Mic
                      className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]"
                      aria-hidden="true"
                    />
                    <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]">
                      Audio, Look &amp; Delivery
                    </span>
                    <Badge
                      tone={activeFinishingCount > 0 ? "accent" : "neutral"}
                      mono={activeFinishingCount > 0}
                    >
                      {activeFinishingCount > 0
                        ? `${activeFinishingCount} active`
                        : "Optional"}
                    </Badge>
                  </div>
                  <div className="flex shrink-0 items-center gap-2 text-[11px] text-[#9CA3B2]">
                    <span className="hidden sm:inline">
                      Voiceover, Score, 3D LUT, Subtitles &amp; Aspect
                    </span>
                    {finishingExpanded ? (
                      <ChevronUp className="h-4 w-4" aria-hidden="true" />
                    ) : (
                      <ChevronDown className="h-4 w-4" aria-hidden="true" />
                    )}
                  </div>
                </button>

                {finishingExpanded && (
                  <div
                    id={finishingPanelId}
                    className="space-y-3.5 border-t border-white/[0.06] px-4 py-3.5"
                  >
                    <div className="grid min-w-0 grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,0.6fr)]">
                      <div className="min-w-0 space-y-1.5">
                        <div className="flex items-center justify-between gap-2">
                          <label
                            htmlFor={voiceoverScriptId}
                            className="block text-xs font-medium text-[#C8CEDB]"
                          >
                            Voiceover Narration
                          </label>
                          {voiceoverScript.length > 0 && (
                            <span className="font-mono-tabular text-[11px] text-[#9CA3B2]">
                              {voiceoverScript.length} / {MAX_VOICEOVER_LENGTH}
                            </span>
                          )}
                        </div>
                        <textarea
                          id={voiceoverScriptId}
                          data-testid="director-voiceover-script"
                          aria-label="Film Voiceover Script"
                          rows={2}
                          maxLength={MAX_VOICEOVER_LENGTH}
                          value={voiceoverScript}
                          disabled={isPlanning}
                          onChange={(event) =>
                            setVoiceoverScript(event.target.value)
                          }
                          placeholder="Optional narrator voiceover script (synthesized locally with Kokoro-82M)..."
                          className="min-h-[76px] w-full min-w-0 resize-y rounded-lg border border-white/[0.08] bg-[#111318] px-3 py-2 text-xs leading-relaxed text-[#ECEEF2] placeholder:text-[#8C93A3] transition-colors enabled:hover:border-white/[0.16] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:opacity-45"
                        />
                      </div>

                      <div className="min-w-0 space-y-1.5">
                        <label
                          htmlFor={narratorVoiceId}
                          className="block text-xs font-medium text-[#C8CEDB]"
                        >
                          Narrator Voice
                        </label>
                        <select
                          id={narratorVoiceId}
                          data-testid="director-voice-select"
                          aria-label="Film Narrator Voice"
                          value={voiceId}
                          disabled={isPlanning}
                          onChange={(event) => setVoiceId(event.target.value)}
                          className={NATIVE_SELECT_CLASSES}
                        >
                          {NARRATOR_VOICE_OPTIONS.map((option) => (
                            <option
                              key={option.value}
                              value={option.value}
                              className="bg-[#111318] text-[#ECEEF2]"
                            >
                              {option.label}
                            </option>
                          ))}
                        </select>
                        <p className="text-[11px] leading-snug text-[#9CA3B2]">
                          Local Kokoro-82M narration mixed with automatic music
                          ducking.
                        </p>
                      </div>
                    </div>

                    <div className="min-w-0 space-y-1.5">
                      <label
                        htmlFor={musicPromptId}
                        className="block text-xs font-medium text-[#C8CEDB]"
                      >
                        Background Music Score
                      </label>
                      <input
                        id={musicPromptId}
                        data-testid="director-music-prompt"
                        aria-label="Film Music Prompt"
                        type="text"
                        maxLength={MAX_MUSIC_PROMPT_LENGTH}
                        value={musicPrompt}
                        disabled={isPlanning}
                        onChange={(event) => setMusicPrompt(event.target.value)}
                        placeholder="Optional ACE-Step instrumental score prompt, e.g. subtle piano and cello..."
                        className="min-h-[44px] sm:min-h-[36px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#111318] px-3 text-xs text-[#ECEEF2] placeholder:text-[#8C93A3] transition-colors enabled:hover:border-white/[0.16] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:opacity-45"
                      />
                    </div>

                    <div className="grid min-w-0 grid-cols-1 gap-3 md:grid-cols-3">
                      <div className="min-w-0 space-y-1.5">
                        <label
                          htmlFor={lutSelectId}
                          className="block text-xs font-medium text-[#C8CEDB]"
                        >
                          Film Look (3D LUT)
                        </label>
                        <select
                          id={lutSelectId}
                          data-testid="director-lut-select"
                          aria-label="Film Look LUT"
                          value={lutPreset}
                          disabled={isPlanning}
                          onChange={(event) => {
                            const nextVal = event.target.value;
                            if (isLutPreset(nextVal)) {
                              setLutPreset(nextVal);
                            }
                          }}
                          className={NATIVE_SELECT_CLASSES}
                        >
                          {LUT_PRESET_OPTIONS.map((option) => (
                            <option
                              key={option.value}
                              value={option.value}
                              className="bg-[#111318] text-[#ECEEF2]"
                            >
                              {option.label}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="min-w-0 space-y-1.5">
                        <span className="block text-xs font-medium text-[#C8CEDB]">
                          Subtitles
                        </span>
                        <div
                          role="group"
                          aria-label="Film Subtitles Mode"
                          className="grid grid-cols-3 gap-1.5"
                        >
                          {SUBTITLE_MODE_OPTIONS.map((option) => {
                            const selected = subtitleMode === option.value;
                            return (
                              <button
                                key={option.value}
                                type="button"
                                data-testid={`director-subtitle-${option.value}`}
                                aria-pressed={selected}
                                disabled={isPlanning}
                                onClick={() => setSubtitleMode(option.value)}
                                className={[
                                  "min-h-[44px] sm:min-h-[36px] min-w-0 truncate rounded-lg border px-2 text-xs font-semibold transition-colors",
                                  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                                  "disabled:cursor-not-allowed disabled:opacity-45",
                                  selected
                                    ? "border-[#E05A2B] bg-[#E05A2B]/16 text-[#FFFFFF]"
                                    : "border-white/[0.08] bg-[#111318] text-[#B5BCCB] enabled:hover:border-white/[0.16] enabled:hover:text-[#F2F4F8]",
                                ].join(" ")}
                              >
                                {option.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div className="min-w-0 space-y-1.5">
                        <label
                          htmlFor={deliveryAspectId}
                          className="block text-xs font-medium text-[#C8CEDB]"
                        >
                          Delivery Aspect
                        </label>
                        <select
                          id={deliveryAspectId}
                          data-testid="director-delivery-aspect-select"
                          aria-label="Film Delivery Aspect"
                          value={deliveryAspect}
                          disabled={isPlanning}
                          onChange={(event) => {
                            const nextVal = event.target.value;
                            if (isDeliveryAspect(nextVal)) {
                              setDeliveryAspect(nextVal);
                            }
                          }}
                          className={NATIVE_SELECT_CLASSES}
                        >
                          {DELIVERY_ASPECT_OPTIONS.map((option) => (
                            <option
                              key={option.value}
                              value={option.value}
                              className="bg-[#111318] text-[#ECEEF2]"
                            >
                              {option.label}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>
                  </div>
                )}
              </section>
            </form>
          )}

          {/* STEP 2: EDITABLE MULTI-SHOT STORYBOARD & HONEST ETA */}
          {step === "storyboard" && plan && (
            <div className="space-y-4">
              {/* Honest ETA & Pipeline Banner */}
              <section
                data-testid="director-eta-banner"
                aria-label="Storyboard render estimate and pipeline summary"
                className="rounded-xl border border-[#E05A2B]/35 bg-[#0B0C10] p-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-3">
                  <div className="min-w-0">
                    <h3 className="truncate text-sm font-semibold text-[#F2F4F8]">
                      {title.trim() || plan.title}
                    </h3>
                    <p className="mt-0.5 text-[11px] text-[#9CA3B2]">
                      Review and refine each shot beat before launching full
                      multi-shot rendering.
                    </p>
                  </div>
                  <Badge tone="accent" mono>
                    <Clock className="h-3 w-3" aria-hidden="true" />
                    <span>Est. {storyboardEtaLabel}</span>
                  </Badge>
                </div>

                <dl className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-5">
                  <div className="min-w-0">
                    <dt className="text-[10px] font-medium uppercase tracking-[0.08em] text-[#7D8596]">
                      Shots / Length
                    </dt>
                    <dd className="font-mono-tabular mt-0.5 text-xs font-semibold text-[#F2F4F8]">
                      {editableShots.length} shots /{" "}
                      {formatDurationCompact(storyboardDurationSec)}
                    </dd>
                  </div>

                  <div className="min-w-0">
                    <dt className="text-[10px] font-medium uppercase tracking-[0.08em] text-[#7D8596]">
                      Active GPU Tier
                    </dt>
                    <dd className="mt-0.5 truncate text-xs font-semibold text-[#F2F4F8]">
                      {TIER_LABELS[plan.tier_profile].label}
                    </dd>
                  </div>

                  <div className="min-w-0">
                    <dt className="text-[10px] font-medium uppercase tracking-[0.08em] text-[#7D8596]">
                      Estimated Render
                    </dt>
                    <dd className="font-mono-tabular mt-0.5 text-xs font-semibold text-[#F8B49B]">
                      {storyboardEtaLabel}
                    </dd>
                  </div>

                  <div className="min-w-0">
                    <dt className="text-[10px] font-medium uppercase tracking-[0.08em] text-[#7D8596]">
                      Resolution
                    </dt>
                    <dd className="font-mono-tabular mt-0.5 truncate text-xs font-semibold text-[#F2F4F8]">
                      {formatResolutionSummary(
                        plan.output_resolution,
                        plan.upscale_engine,
                      )}
                    </dd>
                  </div>

                  <div className="min-w-0">
                    <dt className="text-[10px] font-medium uppercase tracking-[0.08em] text-[#7D8596]">
                      Audio Master
                    </dt>
                    <dd className="mt-0.5 truncate text-xs font-semibold text-[#F2F4F8]">
                      {formatAudioPipelineSummary(
                        plan.audio_mode,
                        plan.audio_crossfade_ms,
                      )}
                    </dd>
                  </div>
                </dl>

                {storyboardFinishingPills.length > 0 && (
                  <div
                    data-testid="director-storyboard-finishing-pills"
                    className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-white/[0.06] pt-3"
                  >
                    {storyboardFinishingPills.map((pill) => (
                      <Badge
                        key={pill.key}
                        tone={pill.tone}
                        title={pill.title}
                        className="max-w-full overflow-hidden"
                      >
                        {renderFinishingPillIcon(pill.key)}
                        <span className="truncate">{pill.label}</span>
                      </Badge>
                    ))}
                  </div>
                )}
              </section>

              {/* Shot Cards Header */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#C8CEDB]">
                  Storyboard Beats ({editableShots.length})
                </h3>
                <Button
                  variant="secondary"
                  size="sm"
                  data-testid="director-add-shot-btn"
                  disabled={isGenerating}
                  onClick={handleAddShot}
                  leftIcon={<Plus className="h-3.5 w-3.5" aria-hidden="true" />}
                  className="rounded-lg"
                >
                  Add Shot
                </Button>
              </div>

              {/* Editable Shot Cards */}
              <div className="space-y-3">
                {editableShots.map((beat, index) => {
                  const presetInList = presets.some(
                    (preset) => preset.id === beat.preset_id,
                  );
                  return (
                    <article
                      key={`beat-${index}`}
                      data-testid={`director-shot-card-${index}`}
                      className="rounded-xl border border-white/[0.08] bg-[#0B0C10] p-3.5"
                    >
                      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-2.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <Badge tone="accent" mono>
                            Beat {index + 1}
                          </Badge>
                          <Badge tone="neutral">{beat.beat_role}</Badge>
                          {beat.estimated_seconds > 0 && (
                            <span className="font-mono-tabular text-[11px] text-[#9CA3B2]">
                              ~{beat.estimated_seconds}s render
                            </span>
                          )}
                        </div>

                        <button
                          type="button"
                          aria-label={`Remove shot ${index + 1}`}
                          disabled={editableShots.length <= 1 || isGenerating}
                          onClick={() => handleRemoveShot(index)}
                          className="inline-flex min-h-[32px] items-center gap-1 rounded-lg border border-white/[0.08] bg-[#14171E] px-2.5 text-[11px] font-medium text-[#9CA3B2] transition-colors enabled:hover:border-[#E04F5F]/45 enabled:hover:bg-[#E04F5F]/14 enabled:hover:text-[#F8A5AE] disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          <Trash2 className="h-3 w-3" aria-hidden="true" />
                          <span>Remove</span>
                        </button>
                      </div>

                      <div className="grid min-w-0 grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,0.75fr)]">
                        <div className="min-w-0 space-y-2.5">
                          <div className="space-y-1">
                            <label
                              htmlFor={`${baseId}-shot-title-${index}`}
                              className="block text-[11px] font-medium text-[#9CA3B2]"
                            >
                              Shot Title
                            </label>
                            <input
                              id={`${baseId}-shot-title-${index}`}
                              data-testid={`director-shot-title-${index}`}
                              type="text"
                              value={beat.title}
                              disabled={isGenerating}
                              onChange={(event) =>
                                handleUpdateShot(index, {
                                  title: event.target.value,
                                })
                              }
                              className="min-h-[36px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#111318] px-2.5 text-xs text-[#F2F4F8] focus-visible:outline-2 focus-visible:outline-[#E05A2B] disabled:opacity-45"
                            />
                          </div>

                          <div className="space-y-1">
                            <label
                              htmlFor={`${baseId}-shot-prompt-${index}`}
                              className="block text-[11px] font-medium text-[#9CA3B2]"
                            >
                              Shot Prompt
                            </label>
                            <textarea
                              id={`${baseId}-shot-prompt-${index}`}
                              data-testid={`director-shot-prompt-${index}`}
                              rows={2}
                              value={beat.prompt}
                              disabled={isGenerating}
                              onChange={(event) =>
                                handleUpdateShot(index, {
                                  prompt: event.target.value,
                                })
                              }
                              className="min-h-[62px] w-full min-w-0 resize-y rounded-lg border border-white/[0.08] bg-[#111318] px-2.5 py-1.5 text-xs leading-relaxed text-[#F2F4F8] focus-visible:outline-2 focus-visible:outline-[#E05A2B] disabled:opacity-45"
                            />
                          </div>

                          {plan.audio_mode !== "off" && (
                            <div className="space-y-1">
                              <label
                                htmlFor={`${baseId}-shot-audio-${index}`}
                                className="flex items-center gap-1.5 text-[11px] font-medium text-[#9CA3B2]"
                              >
                                <Volume2
                                  className="h-3 w-3 text-[#E05A2B]"
                                  aria-hidden="true"
                                />
                                <span>Audio Prompt</span>
                              </label>
                              <input
                                id={`${baseId}-shot-audio-${index}`}
                                data-testid={`director-shot-audio-${index}`}
                                type="text"
                                value={beat.audio_prompt}
                                disabled={isGenerating}
                                onChange={(event) =>
                                  handleUpdateShot(index, {
                                    audio_prompt: event.target.value,
                                  })
                                }
                                placeholder="Rain on wet asphalt, distant traffic hum, footsteps"
                                className="min-h-[36px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#111318] px-2.5 text-xs text-[#F2F4F8] placeholder:text-[#687083] focus-visible:outline-2 focus-visible:outline-[#E05A2B] disabled:opacity-45"
                              />
                            </div>
                          )}
                        </div>

                        <div className="min-w-0 space-y-2.5">
                          <div className="space-y-1">
                            <label
                              htmlFor={`${baseId}-shot-preset-${index}`}
                              className="block text-[11px] font-medium text-[#9CA3B2]"
                            >
                              Camera Preset
                            </label>
                            <select
                              id={`${baseId}-shot-preset-${index}`}
                              data-testid={`director-shot-preset-${index}`}
                              value={beat.preset_id}
                              disabled={isGenerating}
                              onChange={(event) =>
                                handleUpdateShot(index, {
                                  preset_id: event.target.value,
                                })
                              }
                              className={NATIVE_SELECT_CLASSES}
                            >
                              {!presetInList && (
                                <option
                                  value={beat.preset_id}
                                  className="bg-[#111318] text-[#ECEEF2]"
                                >
                                  {beat.preset_id}
                                </option>
                              )}
                              {presets.map((preset) => (
                                <option
                                  key={preset.id}
                                  value={preset.id}
                                  className="bg-[#111318] text-[#ECEEF2]"
                                >
                                  {preset.name}
                                </option>
                              ))}
                            </select>
                          </div>

                          <div className="space-y-1">
                            <label
                              htmlFor={`${baseId}-shot-duration-${index}`}
                              className="block text-[11px] font-medium text-[#9CA3B2]"
                            >
                              Duration
                            </label>
                            <select
                              id={`${baseId}-shot-duration-${index}`}
                              data-testid={`director-shot-duration-${index}`}
                              value={beat.duration_sec}
                              disabled={isGenerating}
                              onChange={(event) => {
                                const parsed = Number.parseInt(
                                  event.target.value,
                                  10,
                                );
                                const nextDur: DurationSec =
                                  parsed === 3 ? 3 : 5;
                                handleUpdateShot(index, {
                                  duration_sec: nextDur,
                                });
                              }}
                              className={`font-mono-tabular ${NATIVE_SELECT_CLASSES}`}
                            >
                              <option
                                value={3}
                                className="bg-[#111318] text-[#ECEEF2]"
                              >
                                3s
                              </option>
                              <option
                                value={5}
                                className="bg-[#111318] text-[#ECEEF2]"
                              >
                                5s
                              </option>
                            </select>
                          </div>

                          <div className="space-y-1">
                            <span className="block text-[11px] font-medium text-[#9CA3B2]">
                              Transition Mode
                            </span>
                            {index === 0 ? (
                              <div className="flex min-h-[36px] items-center gap-1.5 rounded-lg border border-white/[0.06] bg-[#111318] px-2.5 text-[11px] text-[#9CA3B2]">
                                <Film
                                  className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]"
                                  aria-hidden="true"
                                />
                                <span className="truncate">
                                  Opening Establishing Frame
                                </span>
                              </div>
                            ) : (
                              <div
                                role="group"
                                aria-label={`Shot ${index + 1} transition mode`}
                                className="grid grid-cols-2 gap-1.5"
                              >
                                <button
                                  type="button"
                                  data-testid={`director-shot-fresh-${index}`}
                                  aria-pressed={!beat.chain_from_previous}
                                  disabled={isGenerating}
                                  onClick={() =>
                                    handleUpdateShot(index, {
                                      chain_from_previous: false,
                                    })
                                  }
                                  className={[
                                    "flex min-h-[36px] items-center justify-center gap-1 rounded-lg border px-2 text-[11px] font-medium transition-colors",
                                    !beat.chain_from_previous
                                      ? "border-[#E05A2B] bg-[#E05A2B]/16 text-[#FFFFFF]"
                                      : "border-white/[0.08] bg-[#111318] text-[#9CA3B2] hover:text-[#ECEEF2]",
                                  ].join(" ")}
                                >
                                  <Scissors
                                    className="h-3 w-3 shrink-0"
                                    aria-hidden="true"
                                  />
                                  <span className="truncate">
                                    Fresh Cut + Character Ref
                                  </span>
                                </button>
                                <button
                                  type="button"
                                  data-testid={`director-shot-chain-${index}`}
                                  aria-pressed={beat.chain_from_previous}
                                  disabled={isGenerating}
                                  onClick={() =>
                                    handleUpdateShot(index, {
                                      chain_from_previous: true,
                                    })
                                  }
                                  className={[
                                    "flex min-h-[36px] items-center justify-center gap-1 rounded-lg border px-2 text-[11px] font-medium transition-colors",
                                    beat.chain_from_previous
                                      ? "border-[#E05A2B] bg-[#E05A2B]/16 text-[#FFFFFF]"
                                      : "border-white/[0.08] bg-[#111318] text-[#9CA3B2] hover:text-[#ECEEF2]",
                                  ].join(" ")}
                                >
                                  <Link2
                                    className="h-3 w-3 shrink-0"
                                    aria-hidden="true"
                                  />
                                  <span className="truncate">
                                    Chain from Last Frame (CIELAB)
                                  </span>
                                </button>
                              </div>
                            )}
                          </div>
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            </div>
          )}

          {/* STEP 3: LIVE GENERATION PROGRESS & FINAL FILM PLAYER */}
          {step === "progress" && activeFilmJob && (
            <div className="space-y-4">
              <section
                aria-label="Film generation status"
                className="rounded-xl border border-white/[0.08] bg-[#0B0C10] p-4"
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="truncate text-sm font-semibold text-[#F2F4F8]">
                        {activeFilmJob.title}
                      </h3>
                      <Badge
                        tone={stageBadge.tone}
                        dot
                        data-testid="director-stage-badge"
                      >
                        {stageBadge.label}
                      </Badge>
                    </div>
                    <p className="font-mono-tabular text-[11px] text-[#9CA3B2]">
                      {progressStats.completed} / {progressStats.total} shots
                      completed /{" "}
                      {formatResolutionSummary(
                        activeFilmJob.output_resolution,
                        activeFilmJob.upscale_engine,
                      )}{" "}
                      /{" "}
                      {formatAudioPipelineSummary(
                        activeFilmJob.audio_mode,
                        activeFilmJob.audio_crossfade_ms,
                      )}
                    </p>
                    {progressFinishingPills.length > 0 && (
                      <div
                        data-testid="director-progress-finishing-pills"
                        className="flex flex-wrap items-center gap-1.5 pt-1"
                      >
                        {progressFinishingPills.map((pill) => (
                          <Badge
                            key={pill.key}
                            tone={pill.tone}
                            title={pill.title}
                            className="max-w-full overflow-hidden"
                          >
                            {renderFinishingPillIcon(pill.key)}
                            <span className="truncate">{pill.label}</span>
                          </Badge>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {isActiveFilmStatus(activeFilmJob.status) && (
                      <Button
                        variant="danger"
                        size="sm"
                        data-testid="director-cancel-btn"
                        loading={isCancelling}
                        onClick={() => {
                          void handleCancelFilm();
                        }}
                        leftIcon={
                          <Square className="h-3 w-3" aria-hidden="true" />
                        }
                        className="rounded-lg"
                      >
                        Cancel Film
                      </Button>
                    )}

                    {isResumableFilmStatus(activeFilmJob.status) && (
                      <Button
                        variant="primary"
                        size="sm"
                        data-testid="director-resume-btn"
                        loading={isResuming}
                        onClick={() => {
                          void handleResumeFilm();
                        }}
                        leftIcon={
                          <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                        }
                        className="rounded-lg"
                      >
                        Resume Film
                      </Button>
                    )}
                  </div>
                </div>

                {/* Progress Bar */}
                <div className="mt-4 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="flex items-center gap-1.5 text-[#C8CEDB]">
                      {isActiveFilmStatus(activeFilmJob.status) ? (
                        <Loader2
                          className="h-3.5 w-3.5 animate-spin text-[#E05A2B]"
                          aria-hidden="true"
                        />
                      ) : activeFilmJob.status === "completed" ? (
                        <CheckCircle2
                          className="h-3.5 w-3.5 text-[#3FB97C]"
                          aria-hidden="true"
                        />
                      ) : null}
                      <span>{stageBadge.label}</span>
                    </span>
                    <span className="font-mono-tabular text-[#9CA3B2]">
                      {progressStats.percent}%
                    </span>
                  </div>
                  <div
                    role="progressbar"
                    aria-label="Film generation progress"
                    aria-valuemin={0}
                    aria-valuemax={progressStats.total}
                    aria-valuenow={progressStats.completed}
                    className="h-2 w-full overflow-hidden rounded-full bg-white/[0.08]"
                  >
                    <div
                      className={[
                        "h-full rounded-full transition-all duration-300",
                        activeFilmJob.status === "completed"
                          ? "bg-[#3FB97C]"
                          : activeFilmJob.status === "failed"
                            ? "bg-[#E04F5F]"
                            : activeFilmJob.status === "cancelled" ||
                                activeFilmJob.status === "paused"
                              ? "bg-[#E2A93B]"
                              : "bg-[#E05A2B]",
                      ].join(" ")}
                      style={{ width: `${progressStats.percent}%` }}
                    />
                  </div>
                </div>

                {activeFilmJob.error_message && (
                  <div
                    role="alert"
                    className="mt-3 flex items-start gap-2 rounded-lg border border-[#E04F5F]/35 bg-[#161114] px-3 py-2 text-xs text-[#F8A5AE]"
                  >
                    <AlertTriangle
                      className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#E04F5F]"
                      aria-hidden="true"
                    />
                    <span className="break-words">
                      {activeFilmJob.error_message}
                    </span>
                  </div>
                )}
              </section>

              {/* Completed Final Film Player */}
              {activeFilmJob.status === "completed" &&
                activeFilmJob.final_export_url && (
                  <section
                    aria-label="Completed film player"
                    className="overflow-hidden rounded-xl border border-[#3FB97C]/35 bg-[#08090C]"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] bg-[#0B0C10] px-4 py-2.5">
                      <div className="flex items-center gap-2">
                        <CheckCircle2
                          className="h-4 w-4 text-[#3FB97C]"
                          aria-hidden="true"
                        />
                        <span className="text-xs font-semibold text-[#F2F4F8]">
                          Final Film Ready
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <a
                          href={activeFilmJob.final_export_url}
                          download={slugifyFilename(activeFilmJob.title)}
                          data-testid="director-download-link"
                          className="inline-flex min-h-[36px] items-center justify-center gap-1.5 rounded-lg border border-white/[0.1] bg-[#14171F] px-3 text-xs font-medium text-[#F2F4F8] transition-colors hover:border-white/[0.18] hover:bg-[#1C202B]"
                        >
                          <Download
                            className="h-3.5 w-3.5"
                            aria-hidden="true"
                          />
                          <span>Download Final Film MP4</span>
                        </a>
                        <Button
                          variant="primary"
                          size="sm"
                          data-testid="director-open-studio-btn"
                          onClick={handleOpenShotsInStudioClick}
                          leftIcon={
                            <Film className="h-3.5 w-3.5" aria-hidden="true" />
                          }
                          className="rounded-lg"
                        >
                          Open Shots in Studio
                        </Button>
                      </div>
                    </div>

                    <div className="flex justify-center bg-black p-3">
                      <video
                        data-testid="director-final-video"
                        controls
                        playsInline
                        src={activeFilmJob.final_export_url}
                        className="max-h-[420px] w-full rounded-lg bg-black"
                      />
                    </div>
                  </section>
                )}

              {/* Shot-by-Shot Beat Breakdown */}
              {activeFilmJob.plan.length > 0 && (
                <section
                  aria-label="Shot rendering checklist"
                  className="rounded-xl border border-white/[0.08] bg-[#0B0C10] p-4"
                >
                  <h4 className="mb-2.5 text-[11px] font-semibold uppercase tracking-[0.08em] text-[#C8CEDB]">
                    Shot Queue Breakdown
                  </h4>
                  <ol className="space-y-2">
                    {activeFilmJob.plan.map((beat, idx) => {
                      const isDone =
                        activeFilmJob.status === "completed" ||
                        idx < activeFilmJob.completed_shots_count;
                      const isCurrent =
                        activeFilmJob.status === "running" &&
                        idx === activeFilmJob.current_shot_index;
                      return (
                        <li
                          key={`progress-beat-${beat.index}-${idx}`}
                          className={[
                            "flex min-w-0 items-center justify-between gap-2.5 rounded-lg border px-3 py-2 text-xs",
                            isCurrent
                              ? "border-[#E05A2B]/55 bg-[#E05A2B]/10"
                              : isDone
                                ? "border-[#3FB97C]/25 bg-[#111318]"
                                : "border-white/[0.06] bg-[#111318]/60",
                          ].join(" ")}
                        >
                          <div className="flex min-w-0 items-center gap-2">
                            {isDone ? (
                              <CheckCircle2
                                className="h-3.5 w-3.5 shrink-0 text-[#3FB97C]"
                                aria-hidden="true"
                              />
                            ) : isCurrent ? (
                              <Loader2
                                className="h-3.5 w-3.5 shrink-0 animate-spin text-[#E05A2B]"
                                aria-hidden="true"
                              />
                            ) : (
                              <span className="font-mono-tabular inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full border border-white/[0.14] text-[10px] text-[#7D8596]">
                                {idx + 1}
                              </span>
                            )}
                            <span className="truncate font-medium text-[#F2F4F8]">
                              {beat.title}
                            </span>
                          </div>
                          <div className="flex shrink-0 items-center gap-2">
                            <span className="font-mono-tabular text-[11px] text-[#9CA3B2]">
                              {beat.duration_sec}s
                            </span>
                            <Badge
                              tone={
                                isDone
                                  ? "ready"
                                  : isCurrent
                                    ? "accent"
                                    : "neutral"
                              }
                            >
                              {isDone
                                ? "Done"
                                : isCurrent
                                  ? "Rendering"
                                  : "Pending"}
                            </Badge>
                          </div>
                        </li>
                      );
                    })}
                  </ol>
                </section>
              )}
            </div>
          )}
        </div>

        {/* MODAL FOOTER */}
        <footer className="flex shrink-0 flex-col-reverse gap-2 border-t border-white/[0.08] bg-[#0B0C10] px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-5">
          {step === "brief" && (
            <>
              <p className="font-mono-tabular truncate text-[11px] text-[#8C93A3]">
                {formatDurationCompact(targetDurationSec)} /{" "}
                {formatResolutionSummary(
                  effectiveOutputResolution,
                  effectiveUpscaleEngine,
                )}{" "}
                / {aspectRatio}
              </p>
              <div className="flex flex-col-reverse gap-2 sm:flex-row sm:items-center">
                <Button
                  variant="secondary"
                  size="md"
                  disabled={isPlanning}
                  onClick={handleRequestClose}
                  className="rounded-lg"
                >
                  Cancel
                </Button>
                <Button
                  type="submit"
                  form={`${baseId}-brief-form`}
                  variant="primary"
                  size="md"
                  data-testid="director-plan-btn"
                  loading={isPlanning}
                  disabled={!canPlan}
                  leftIcon={
                    <Clapperboard className="h-4 w-4" aria-hidden="true" />
                  }
                  className="rounded-lg"
                >
                  Plan Multi-Shot Storyboard
                </Button>
              </div>
            </>
          )}

          {step === "storyboard" && (
            <>
              <Button
                variant="secondary"
                size="md"
                data-testid="director-back-btn"
                disabled={isGenerating}
                onClick={() => {
                  setErrorState(null);
                  setStep("brief");
                }}
                leftIcon={
                  <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                }
                className="rounded-lg"
              >
                Back to Brief
              </Button>
              <div className="flex flex-col-reverse gap-2 sm:flex-row sm:items-center">
                <Button
                  variant="secondary"
                  size="md"
                  disabled={isGenerating}
                  onClick={handleRequestClose}
                  className="rounded-lg"
                >
                  Cancel
                </Button>
                <Button
                  variant="primary"
                  size="md"
                  data-testid="director-generate-btn"
                  loading={isGenerating}
                  disabled={editableShots.length === 0 || isGenerating}
                  onClick={() => {
                    void handleGenerateFilm();
                  }}
                  leftIcon={<Play className="h-4 w-4" aria-hidden="true" />}
                  className="rounded-lg"
                >
                  Generate Full Film
                </Button>
              </div>
            </>
          )}

          {step === "progress" && (
            <>
              <Button
                variant="secondary"
                size="md"
                disabled={isBusyMutation}
                onClick={() => {
                  setErrorState(null);
                  setStep("brief");
                }}
                leftIcon={
                  <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                }
                className="rounded-lg"
              >
                New Film Brief
              </Button>
              <div className="flex flex-col-reverse gap-2 sm:flex-row sm:items-center">
                {activeFilmJob && activeFilmJob.shot_ids.length > 0 && (
                  <Button
                    variant="secondary"
                    size="md"
                    onClick={handleOpenShotsInStudioClick}
                    leftIcon={<Film className="h-4 w-4" aria-hidden="true" />}
                    className="rounded-lg"
                  >
                    Open Shots in Studio
                  </Button>
                )}
                <Button
                  variant="primary"
                  size="md"
                  onClick={handleRequestClose}
                  className="rounded-lg"
                >
                  Close
                </Button>
              </div>
            </>
          )}
        </footer>
      </div>
    </div>
  );
}
