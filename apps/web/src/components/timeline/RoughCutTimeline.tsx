import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clapperboard,
  Download,
  ExternalLink,
  Film,
  Image as ImageIcon,
  Layers,
  Play,
  RotateCcw,
  Scissors,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import type React from "react";
import {
  type ChangeEvent,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import { toApiErrorPayload } from "../../api/client";
import {
  batchRenderProject,
  exportTimelineReel,
  getProjectTimeline,
  reorderProjectShots,
} from "../../api/studioFeaturesClient";
import type {
  ApiErrorPayload,
  Asset,
  AudioCrossfadeMs,
  HardwareTierId,
  Shot,
  Take,
  TimelineClipInput,
  TimelineExportRequest,
  TimelineExportResponse,
  TimelineShotSummary,
} from "../../types/api";
import { Button } from "../ui/Button";
import { EmptyState } from "../ui/EmptyState";
import { ErrorBanner } from "../ui/ErrorBanner";

export interface RoughCutTimelineProps {
  projectId: string | null;
  projectName: string | null;
  onInspectShotInStudio: (shotId: string, takeId?: string | null) => void;
  onOpenStudio: () => void;
}

type ExportFps = 16 | 24 | 30;

interface ShotTimelineOverride {
  selectedTakeId?: string;
  includeInReel?: boolean;
  trimInMs?: number;
  trimOutMs?: number;
}

interface ResolvedTimelineShot {
  summary: TimelineShotSummary;
  shot: Shot;
  availableTakes: Take[];
  selectedTake: Take | null;
  isHeroSelected: boolean;
  hasPlayableTake: boolean;
  hasAudio: boolean;
  includeInReel: boolean;
  maxDurationMs: number;
  trimInMs: number;
  trimOutMs: number;
  trimmedDurationMs: number;
  isTrimmed: boolean;
  thumbnailUrl: string | null;
}

interface PreviewMedia {
  id: string;
  kind: "export" | "clip" | "frame";
  title: string;
  subtitle: string;
  videoUrl: string | null;
  posterUrl: string | null;
  downloadUrl: string | null;
  downloadFilename: string | null;
  metaBadges: string[];
  trimInSec: number | null;
  trimOutSec: number | null;
}

const MIN_TRIM_GAP_MS = 200;
const TRIM_STEP_MS = 100;
const MIN_CLIP_DURATION_MS = 400;
const DEFAULT_CLIP_DURATION_MS = 5000;
const MAX_REEL_TITLE_LENGTH = 80;

const EXPORT_FPS_OPTIONS: ReadonlyArray<{ value: ExportFps; label: string }> = [
  { value: 16, label: "16 fps (Native)" },
  { value: 24, label: "24 fps (Cinema)" },
  { value: 30, label: "30 fps (Smooth)" },
];

const AUDIO_CROSSFADE_OPTIONS: ReadonlyArray<{
  value: AudioCrossfadeMs;
  label: string;
}> = [
  { value: 0, label: "0 ms (Hard Cut)" },
  { value: 150, label: "150 ms (Smooth Cut)" },
  { value: 300, label: "300 ms (Cinema Blend)" },
];

const TIER_SHORT_LABELS: Record<HardwareTierId, string> = {
  tier_low_8g: "Low 8 GB",
  tier_mid_12g: "Mid 12 GB",
  tier_std_16g: "Standard 16 GB",
  tier_pro_24g: "Pro 24 GB+",
};

const NATIVE_SELECT_CLASSES = [
  "min-h-[44px] sm:min-h-[36px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#0B0C10]",
  "px-3 py-1.5 text-xs text-[#ECEEF2] transition-colors [color-scheme:dark]",
  "enabled:hover:border-white/[0.16] enabled:hover:bg-[#101218]",
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
  "disabled:cursor-not-allowed disabled:opacity-45",
].join(" ");

const TEXT_INPUT_CLASSES = [
  "min-h-[44px] sm:min-h-[36px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#0B0C10]",
  "px-3 py-1.5 text-xs text-[#ECEEF2] placeholder:text-[#6E7585] transition-colors",
  "enabled:hover:border-white/[0.16] enabled:hover:bg-[#101218]",
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
  "disabled:cursor-not-allowed disabled:opacity-45",
].join(" ");

function isExportFps(value: number | undefined | null): value is ExportFps {
  return value === 16 || value === 24 || value === 30;
}

function isAudioCrossfadeMs(
  value: number | undefined | null,
): value is AudioCrossfadeMs {
  return value === 0 || value === 150 || value === 300;
}

function takeHasRealAudio(take: Take | null): boolean {
  if (!take) {
    return false;
  }
  if (take.has_audio === true) {
    return true;
  }
  if (take.resolved_params["has_audio"] === true) {
    return true;
  }
  const audioMode = take.resolved_params["audio_mode"];
  if (
    typeof audioMode === "string" &&
    audioMode.length > 0 &&
    audioMode !== "off"
  ) {
    return true;
  }
  return false;
}

function snapToStep(value: number, step: number): number {
  return Math.round(value / step) * step;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function formatSeconds(ms: number): string {
  const safeMs = Number.isFinite(ms) ? Math.max(0, ms) : 0;
  return `${(safeMs / 1000).toFixed(1)}s`;
}

function formatFps(fps: number): string {
  if (!Number.isFinite(fps) || fps <= 0) {
    return "24";
  }
  return Number.isInteger(fps) ? String(fps) : fps.toFixed(1);
}

function formatBytes(bytes: number): string {
  const safe = Number.isFinite(bytes) ? Math.max(0, bytes) : 0;
  if (safe < 1024) {
    return `${Math.round(safe)} B`;
  }
  if (safe < 1024 * 1024) {
    return `${(safe / 1024).toFixed(1)} KB`;
  }
  if (safe < 1024 * 1024 * 1024) {
    return `${(safe / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${(safe / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatTimestamp(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  const year = parsed.getFullYear();
  const month = String(parsed.getMonth() + 1).padStart(2, "0");
  const day = String(parsed.getDate()).padStart(2, "0");
  const hours = String(parsed.getHours()).padStart(2, "0");
  const minutes = String(parsed.getMinutes()).padStart(2, "0");
  return `${year}-${month}-${day} ${hours}:${minutes}`;
}

function extractFilename(relPath: string, fallback: string): string {
  const segments = relPath.split(/[\\/]/);
  const last = segments[segments.length - 1]?.trim();
  return last && last.length > 0 ? last : fallback;
}

function sanitizeDownloadTitle(title: string): string {
  const cleaned = title
    .trim()
    .replace(/[^a-zA-Z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return cleaned.length > 0 ? cleaned : "rough_cut";
}

function readPositiveNumber(
  record: Record<string, unknown>,
  key: string,
): number | null {
  const value = record[key];
  if (typeof value === "number" && Number.isFinite(value) && value > 0) {
    return value;
  }
  return null;
}

function resolveClipMaxDurationMs(shot: Shot, take: Take | null): number {
  if (take) {
    const resolvedDurationMs = readPositiveNumber(
      take.resolved_params,
      "duration_ms",
    );
    if (resolvedDurationMs !== null) {
      return Math.max(
        MIN_CLIP_DURATION_MS,
        snapToStep(resolvedDurationMs, TRIM_STEP_MS),
      );
    }
    const resolvedDurationSec = readPositiveNumber(
      take.resolved_params,
      "duration_sec",
    );
    if (resolvedDurationSec !== null) {
      return Math.max(
        MIN_CLIP_DURATION_MS,
        snapToStep(resolvedDurationSec * 1000, TRIM_STEP_MS),
      );
    }
  }
  if (
    Number.isFinite(shot.params.duration_sec) &&
    shot.params.duration_sec > 0
  ) {
    return Math.max(
      MIN_CLIP_DURATION_MS,
      snapToStep(shot.params.duration_sec * 1000, TRIM_STEP_MS),
    );
  }
  return DEFAULT_CLIP_DURATION_MS;
}

function collectAvailableTakes(summary: TimelineShotSummary): Take[] {
  const seen = new Set<string>();
  const takes: Take[] = [];
  if (summary.hero_take) {
    seen.add(summary.hero_take.id);
    takes.push(summary.hero_take);
  }
  for (const take of summary.completed_takes) {
    if (!seen.has(take.id)) {
      seen.add(take.id);
      takes.push(take);
    }
  }
  return takes;
}

function formatTakeOptionLabel(
  take: Take,
  index: number,
  heroTakeId: string | null,
): string {
  const isHero = heroTakeId !== null && take.id === heroTakeId;
  const prefix = isHero ? "* Hero" : `Take ${index + 1}`;
  const tierLabel = TIER_SHORT_LABELS[take.tier_profile];
  return `${prefix} | Seed ${take.seed} | ${tierLabel}`;
}

function buildExportAssetPreview(asset: Asset): PreviewMedia {
  const filename = extractFilename(asset.rel_path, `${asset.id}.mp4`);
  const metaBadges: string[] = [];
  if (asset.duration_ms !== null && asset.duration_ms > 0) {
    metaBadges.push(formatSeconds(asset.duration_ms));
  }
  if (asset.width !== null && asset.height !== null) {
    metaBadges.push(`${asset.width} x ${asset.height}`);
  }
  if (asset.fps !== null && asset.fps > 0) {
    metaBadges.push(`${formatFps(asset.fps)} fps`);
  }
  metaBadges.push(formatBytes(asset.file_size_bytes));
  return {
    id: `export:${asset.id}`,
    kind: "export",
    title: filename,
    subtitle: `Exported rough-cut reel (${formatTimestamp(asset.created_at)})`,
    videoUrl: asset.media_url,
    posterUrl: null,
    downloadUrl: asset.media_url,
    downloadFilename: filename,
    metaBadges,
    trimInSec: null,
    trimOutSec: null,
  };
}

function buildExportResponsePreview(
  result: TimelineExportResponse,
  fallbackTitle: string,
): PreviewMedia {
  const filename = extractFilename(
    result.asset.rel_path,
    `${sanitizeDownloadTitle(fallbackTitle)}.mp4`,
  );
  const metaBadges: string[] = [
    formatSeconds(result.total_duration_ms),
    `${result.width} x ${result.height}`,
    `${formatFps(result.fps)} fps`,
    result.has_audio ? "Real Audio Mix" : "Video Only",
  ];
  if (
    result.has_audio &&
    typeof result.audio_crossfade_ms === "number" &&
    result.audio_crossfade_ms > 0
  ) {
    metaBadges.push(`${result.audio_crossfade_ms} ms XFade`);
  }
  if (
    result.has_audio &&
    typeof result.audible_clip_count === "number" &&
    result.audible_clip_count > 0
  ) {
    metaBadges.push(
      `${result.audible_clip_count}/${result.clip_count} audible`,
    );
  }
  if (
    result.has_audio &&
    typeof result.audio_mean_volume_db === "number" &&
    Number.isFinite(result.audio_mean_volume_db)
  ) {
    metaBadges.push(`${result.audio_mean_volume_db.toFixed(1)} dB`);
  }
  return {
    id: `export:${result.asset.id}`,
    kind: "export",
    title: filename,
    subtitle: `Newly exported rough-cut reel (${result.clip_count} ${
      result.clip_count === 1 ? "clip" : "clips"
    })`,
    videoUrl: result.download_url,
    posterUrl: null,
    downloadUrl: result.download_url,
    downloadFilename: filename,
    metaBadges,
    trimInSec: null,
    trimOutSec: null,
  };
}

function buildShotClipPreview(
  item: ResolvedTimelineShot,
  sequenceIndex: number,
): PreviewMedia {
  const seqLabel = `#${String(sequenceIndex + 1).padStart(2, "0")}`;
  if (item.selectedTake && item.selectedTake.media_url) {
    const badges = [
      formatSeconds(item.trimmedDurationMs),
      `Seed ${item.selectedTake.seed}`,
      TIER_SHORT_LABELS[item.selectedTake.tier_profile],
      item.hasAudio ? "Audio" : "Silent",
    ];
    if (item.isTrimmed) {
      badges.push(
        `Trim ${formatSeconds(item.trimInMs)} - ${formatSeconds(item.trimOutMs)}`,
      );
    }
    return {
      id: `clip:${item.shot.id}:${item.selectedTake.id}`,
      kind: "clip",
      title: `${seqLabel} ${item.shot.title}`,
      subtitle: item.isHeroSelected
        ? "Locked Hero Take clip"
        : "Selected draft take clip",
      videoUrl: item.selectedTake.media_url,
      posterUrl: item.thumbnailUrl,
      downloadUrl: item.selectedTake.media_url,
      downloadFilename: `${sanitizeDownloadTitle(item.shot.title)}_${item.selectedTake.id}.mp4`,
      metaBadges: badges,
      trimInSec: item.trimInMs / 1000,
      trimOutSec: item.trimOutMs / 1000,
    };
  }
  return {
    id: `frame:${item.shot.id}`,
    kind: "frame",
    title: `${seqLabel} ${item.shot.title}`,
    subtitle: "Start frame still (render a take in Studio for video playback)",
    videoUrl: null,
    posterUrl: item.thumbnailUrl,
    downloadUrl: null,
    downloadFilename: null,
    metaBadges: ["Start Frame", `${item.shot.params.duration_sec}s target`],
    trimInSec: null,
    trimOutSec: null,
  };
}

function TimelineLoadingSkeleton() {
  return (
    <div
      role="status"
      aria-label="Loading rough-cut timeline"
      className="w-full min-w-0 space-y-5"
    >
      <div className="overflow-hidden rounded-2xl border border-white/[0.06] bg-[#111318]">
        <div className="flex flex-col gap-3 border-b border-white/[0.06] px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between sm:px-5">
          <div className="space-y-2">
            <div className="h-4 w-52 animate-pulse rounded bg-white/[0.07]" />
            <div className="h-3 w-72 max-w-full animate-pulse rounded bg-white/[0.04]" />
          </div>
          <div className="flex flex-wrap gap-3">
            <div className="h-4 w-16 animate-pulse rounded bg-white/[0.05]" />
            <div className="h-4 w-28 animate-pulse rounded bg-white/[0.05]" />
            <div className="h-4 w-20 animate-pulse rounded bg-white/[0.05]" />
          </div>
        </div>
        <div className="grid grid-cols-1 gap-3 bg-[#0E1015]/60 px-4 py-3 sm:grid-cols-2 sm:px-5 lg:grid-cols-4">
          <div className="h-9 animate-pulse rounded-lg bg-[#0B0C10]" />
          <div className="h-9 animate-pulse rounded-lg bg-[#0B0C10]" />
          <div className="h-9 animate-pulse rounded-lg bg-[#0B0C10]" />
          <div className="h-9 animate-pulse rounded-lg bg-white/[0.07]" />
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_336px]">
        <div className="overflow-hidden rounded-2xl border border-white/[0.06] bg-[#08090C] p-3">
          <div className="aspect-video max-h-[340px] w-full animate-pulse rounded-xl bg-[#111318]" />
        </div>
        <div className="rounded-2xl border border-white/[0.06] bg-[#111318] p-4">
          <div className="h-4 w-32 animate-pulse rounded bg-white/[0.07]" />
          <div className="mt-4 space-y-3">
            <div className="h-16 animate-pulse rounded-xl bg-white/[0.04]" />
            <div className="h-16 animate-pulse rounded-xl bg-white/[0.04]" />
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {[0, 1, 2].map((idx) => (
          <div
            key={idx}
            className="overflow-hidden rounded-2xl border border-white/[0.07] bg-[#14171E]"
          >
            <div className="aspect-video w-full animate-pulse bg-[#08090C]" />
            <div className="space-y-3 p-3.5">
              <div className="h-4 w-2/3 animate-pulse rounded bg-white/[0.07]" />
              <div className="h-9 w-full animate-pulse rounded-lg bg-[#0B0C10]" />
              <div className="h-24 w-full animate-pulse rounded-xl bg-[#0B0C10]" />
              <div className="h-8 w-full animate-pulse rounded-lg bg-white/[0.05]" />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export function RoughCutTimeline({
  projectId,
  projectName,
  onInspectShotInStudio,
  onOpenStudio,
}: RoughCutTimelineProps): React.JSX.Element {
  const queryClient = useQueryClient();
  const baseId = useId();
  const titleInputId = `${baseId}-reel-title`;
  const fpsSelectId = `${baseId}-export-fps`;
  const audioCrossfadeSelectId = `${baseId}-audio-crossfade`;
  const audioCheckboxId = `${baseId}-include-audio`;
  const normalizeLoudnessCheckboxId = `${baseId}-normalize-loudness`;
  const normalizeLoudnessHelperId = `${baseId}-normalize-loudness-helper`;
  const exportsHistoryId = `${baseId}-exports-history`;

  const [overridesByShotId, setOverridesByShotId] = useState<
    Record<string, ShotTimelineOverride>
  >({});
  const [reelTitle, setReelTitle] = useState<string>("rough_cut");
  const [userFpsOverride, setUserFpsOverride] = useState<ExportFps | null>(
    null,
  );
  const [includeAudioTrack, setIncludeAudioTrack] = useState<boolean>(true);
  const [audioCrossfadeMs, setAudioCrossfadeMs] =
    useState<AudioCrossfadeMs>(150);
  const [normalizeLoudness, setNormalizeLoudness] = useState<boolean>(true);
  const [actionError, setActionError] = useState<ApiErrorPayload | null>(null);
  const [batchRenderNotice, setBatchRenderNotice] = useState<string | null>(
    null,
  );
  const [lastExportResult, setLastExportResult] =
    useState<TimelineExportResponse | null>(null);
  const [activePreview, setActivePreview] = useState<PreviewMedia | null>(null);
  const [historyExpanded, setHistoryExpanded] = useState<boolean>(true);

  const previewVideoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    setOverridesByShotId({});
    setReelTitle("rough_cut");
    setUserFpsOverride(null);
    setIncludeAudioTrack(true);
    setAudioCrossfadeMs(150);
    setNormalizeLoudness(true);
    setActionError(null);
    setBatchRenderNotice(null);
    setLastExportResult(null);
    setActivePreview(null);
    setHistoryExpanded(true);
  }, [projectId]);

  const timelineQuery = useQuery({
    queryKey: ["timeline", projectId],
    queryFn: ({ signal }) => getProjectTimeline(projectId ?? "", signal),
    enabled: Boolean(projectId),
  });

  const timeline = timelineQuery.data ?? null;

  const exportFps: ExportFps = useMemo(() => {
    if (userFpsOverride !== null) {
      return userFpsOverride;
    }
    if (isExportFps(timeline?.default_fps)) {
      return timeline.default_fps;
    }
    return 24;
  }, [userFpsOverride, timeline?.default_fps]);

  const resolvedShots = useMemo<ResolvedTimelineShot[]>(() => {
    if (!timeline) {
      return [];
    }
    return timeline.shots.map((summary) => {
      const { shot } = summary;
      const availableTakes = collectAvailableTakes(summary);
      const override = overridesByShotId[shot.id];
      const defaultTake = summary.hero_take ?? availableTakes[0] ?? null;

      let selectedTake = defaultTake;
      if (override?.selectedTakeId) {
        const matched = availableTakes.find(
          (take) => take.id === override.selectedTakeId,
        );
        if (matched) {
          selectedTake = matched;
        }
      }

      const maxDurationMs = resolveClipMaxDurationMs(shot, selectedTake);
      const maxTrimIn = Math.max(0, maxDurationMs - MIN_TRIM_GAP_MS);
      const rawTrimIn = override?.trimInMs ?? 0;
      const trimInMs = clamp(snapToStep(rawTrimIn, TRIM_STEP_MS), 0, maxTrimIn);
      const rawTrimOut = override?.trimOutMs ?? maxDurationMs;
      const trimOutMs = clamp(
        snapToStep(rawTrimOut, TRIM_STEP_MS),
        trimInMs + MIN_TRIM_GAP_MS,
        maxDurationMs,
      );

      const hasPlayableTake = selectedTake !== null;
      const hasAudio = takeHasRealAudio(selectedTake);
      const includeInReel = hasPlayableTake
        ? (override?.includeInReel ?? true)
        : false;
      const heroTakeId = summary.hero_take?.id ?? shot.hero_take_id;
      const isHeroSelected =
        selectedTake !== null &&
        heroTakeId !== null &&
        selectedTake.id === heroTakeId;
      const trimmedDurationMs = Math.max(0, trimOutMs - trimInMs);
      const isTrimmed = trimInMs > 0 || trimOutMs < maxDurationMs;
      const thumbnailUrl =
        selectedTake?.thumbnail_url ?? summary.start_frame_url;

      return {
        summary,
        shot,
        availableTakes,
        selectedTake,
        isHeroSelected,
        hasPlayableTake,
        hasAudio,
        includeInReel,
        maxDurationMs,
        trimInMs,
        trimOutMs,
        trimmedDurationMs,
        isTrimmed,
        thumbnailUrl,
      };
    });
  }, [timeline, overridesByShotId]);

  const playableClipCount = useMemo(
    () => resolvedShots.filter((item) => item.hasPlayableTake).length,
    [resolvedShots],
  );

  const includedShots = useMemo(
    () =>
      resolvedShots.filter(
        (item): item is ResolvedTimelineShot & { selectedTake: Take } =>
          item.includeInReel && item.selectedTake !== null,
      ),
    [resolvedShots],
  );

  const totalTrimmedDurationMs = useMemo(
    () => includedShots.reduce((sum, item) => sum + item.trimmedDurationMs, 0),
    [includedShots],
  );

  const exportsList = useMemo(
    () => timeline?.exports ?? [],
    [timeline?.exports],
  );

  const defaultPreview = useMemo<PreviewMedia | null>(() => {
    if (exportsList.length > 0) {
      const latest = exportsList[0];
      if (latest) {
        return buildExportAssetPreview(latest);
      }
    }
    const firstPlayableIndex = resolvedShots.findIndex(
      (item) =>
        item.selectedTake !== null && Boolean(item.selectedTake.media_url),
    );
    if (firstPlayableIndex >= 0) {
      const target = resolvedShots[firstPlayableIndex];
      if (target) {
        return buildShotClipPreview(target, firstPlayableIndex);
      }
    }
    return null;
  }, [exportsList, resolvedShots]);

  const currentPreview = activePreview ?? defaultPreview;

  const reorderMutation = useMutation({
    mutationFn: (variables: { targetProjectId: string; nextOrder: string[] }) =>
      reorderProjectShots(variables.targetProjectId, variables.nextOrder),
    onSuccess: (_reordered, variables) => {
      setActionError(null);
      void queryClient.invalidateQueries({
        queryKey: ["timeline", variables.targetProjectId],
      });
      void queryClient.invalidateQueries({
        queryKey: ["shots", variables.targetProjectId],
      });
    },
    onError: (error) => {
      setActionError(toApiErrorPayload(error));
    },
  });

  const exportMutation = useMutation({
    mutationFn: (variables: {
      targetProjectId: string;
      payload: TimelineExportRequest;
    }) => exportTimelineReel(variables.targetProjectId, variables.payload),
    onSuccess: (result, variables) => {
      setActionError(null);
      setLastExportResult(result);
      setHistoryExpanded(true);
      setActivePreview(
        buildExportResponsePreview(
          result,
          variables.payload.title ?? "rough_cut",
        ),
      );
      void queryClient.invalidateQueries({
        queryKey: ["timeline", variables.targetProjectId],
      });
    },
    onError: (error) => {
      setActionError(toApiErrorPayload(error));
    },
  });

  const batchRenderMutation = useMutation({
    mutationFn: (targetProjectId: string) =>
      batchRenderProject(targetProjectId, {
        only_missing_hero: true,
        skip_active: true,
      }),
    onSuccess: (result, targetProjectId) => {
      setActionError(null);
      if (result.queued_count > 0) {
        const shotWord = result.queued_count === 1 ? "shot" : "shots";
        const skippedSuffix =
          result.skipped_count > 0
            ? ` (${result.skipped_count} skipped)`
            : "";
        setBatchRenderNotice(
          `Queued ${result.queued_count} ${shotWord} in FIFO render queue${skippedSuffix}.`,
        );
      } else {
        setBatchRenderNotice(
          "All eligible storyboard shots already have hero takes.",
        );
      }
      void queryClient.invalidateQueries({ queryKey: ["queue"] });
      void queryClient.invalidateQueries({
        queryKey: ["timeline", targetProjectId],
      });
    },
    onError: (error) => {
      setBatchRenderNotice(null);
      setActionError(toApiErrorPayload(error));
    },
  });

  const handleMoveShot = useCallback(
    (index: number, direction: -1 | 1) => {
      if (!projectId || !timeline) {
        return;
      }
      const targetIndex = index + direction;
      if (targetIndex < 0 || targetIndex >= timeline.shots.length) {
        return;
      }
      const nextOrder = timeline.shots.map((entry) => entry.shot.id);
      const currentId = nextOrder[index];
      const swapId = nextOrder[targetIndex];
      if (!currentId || !swapId) {
        return;
      }
      nextOrder[index] = swapId;
      nextOrder[targetIndex] = currentId;
      reorderMutation.mutate({ targetProjectId: projectId, nextOrder });
    },
    [projectId, timeline, reorderMutation],
  );

  const handleTakeSelectChange = useCallback(
    (item: ResolvedTimelineShot, nextTakeId: string) => {
      const nextTake =
        item.availableTakes.find((candidate) => candidate.id === nextTakeId) ??
        null;
      const nextMaxMs = resolveClipMaxDurationMs(item.shot, nextTake);
      setOverridesByShotId((prev) => ({
        ...prev,
        [item.shot.id]: {
          ...prev[item.shot.id],
          selectedTakeId: nextTakeId,
          trimInMs: 0,
          trimOutMs: nextMaxMs,
        },
      }));
    },
    [],
  );

  const handleToggleInclude = useCallback(
    (shotId: string, include: boolean) => {
      setOverridesByShotId((prev) => ({
        ...prev,
        [shotId]: {
          ...prev[shotId],
          includeInReel: include,
        },
      }));
    },
    [],
  );

  const handleTrimInChange = useCallback(
    (shotId: string, maxDurationMs: number, rawValue: number) => {
      if (!Number.isFinite(rawValue)) {
        return;
      }
      const maxTrimIn = Math.max(0, maxDurationMs - MIN_TRIM_GAP_MS);
      const nextIn = clamp(snapToStep(rawValue, TRIM_STEP_MS), 0, maxTrimIn);
      setOverridesByShotId((prev) => {
        const current = prev[shotId];
        const currentOut = current?.trimOutMs ?? maxDurationMs;
        const nextOut = clamp(
          Math.max(currentOut, nextIn + MIN_TRIM_GAP_MS),
          nextIn + MIN_TRIM_GAP_MS,
          maxDurationMs,
        );
        return {
          ...prev,
          [shotId]: {
            ...current,
            trimInMs: nextIn,
            trimOutMs: nextOut,
          },
        };
      });
    },
    [],
  );

  const handleTrimOutChange = useCallback(
    (shotId: string, maxDurationMs: number, rawValue: number) => {
      if (!Number.isFinite(rawValue)) {
        return;
      }
      setOverridesByShotId((prev) => {
        const current = prev[shotId];
        const maxTrimIn = Math.max(0, maxDurationMs - MIN_TRIM_GAP_MS);
        const currentIn = clamp(
          snapToStep(current?.trimInMs ?? 0, TRIM_STEP_MS),
          0,
          maxTrimIn,
        );
        const minTrimOut = Math.min(maxDurationMs, currentIn + MIN_TRIM_GAP_MS);
        const nextOut = clamp(
          snapToStep(rawValue, TRIM_STEP_MS),
          minTrimOut,
          maxDurationMs,
        );
        return {
          ...prev,
          [shotId]: {
            ...current,
            trimInMs: currentIn,
            trimOutMs: nextOut,
          },
        };
      });
    },
    [],
  );

  const handleResetTrim = useCallback((item: ResolvedTimelineShot) => {
    setOverridesByShotId((prev) => ({
      ...prev,
      [item.shot.id]: {
        ...prev[item.shot.id],
        trimInMs: 0,
        trimOutMs: item.maxDurationMs,
      },
    }));
  }, []);

  const handleExportReel = useCallback(() => {
    if (!projectId || includedShots.length === 0) {
      return;
    }
    const clips: TimelineClipInput[] = includedShots.map((item) => ({
      shot_id: item.shot.id,
      take_id: item.selectedTake.id,
      trim_in_ms: item.trimInMs,
      trim_out_ms: item.trimOutMs,
    }));
    const trimmedTitle =
      reelTitle.trim().slice(0, MAX_REEL_TITLE_LENGTH) || "rough_cut";
    exportMutation.mutate({
      targetProjectId: projectId,
      payload: {
        clips,
        title: trimmedTitle,
        fps: exportFps,
        include_audio_track: includeAudioTrack,
        preserve_clip_audio: includeAudioTrack,
        audio_crossfade_ms: includeAudioTrack ? audioCrossfadeMs : 0,
        normalize_loudness: includeAudioTrack ? normalizeLoudness : false,
      },
    });
  }, [
    projectId,
    includedShots,
    reelTitle,
    exportFps,
    includeAudioTrack,
    audioCrossfadeMs,
    normalizeLoudness,
    exportMutation,
  ]);

  const handleBatchRenderStoryboard = useCallback(() => {
    if (!projectId || resolvedShots.length === 0) {
      return;
    }
    batchRenderMutation.mutate(projectId);
  }, [projectId, resolvedShots.length, batchRenderMutation]);

  const handleFpsSelectChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const parsed = Number.parseInt(event.target.value, 10);
    if (isExportFps(parsed)) {
      setUserFpsOverride(parsed);
    }
  };

  const handleAudioCrossfadeChange = (
    event: ChangeEvent<HTMLSelectElement>,
  ) => {
    const parsed = Number.parseInt(event.target.value, 10);
    if (isAudioCrossfadeMs(parsed)) {
      setAudioCrossfadeMs(parsed);
    }
  };

  const handlePreviewVideoLoadedMetadata = () => {
    const video = previewVideoRef.current;
    if (
      video &&
      currentPreview?.kind === "clip" &&
      currentPreview.trimInSec !== null &&
      currentPreview.trimInSec > 0
    ) {
      if (
        !Number.isFinite(video.duration) ||
        currentPreview.trimInSec < video.duration
      ) {
        video.currentTime = currentPreview.trimInSec;
      }
    }
  };

  const handlePreviewVideoTimeUpdate = () => {
    const video = previewVideoRef.current;
    if (
      video &&
      currentPreview?.kind === "clip" &&
      currentPreview.trimOutSec !== null &&
      video.currentTime >= currentPreview.trimOutSec
    ) {
      video.pause();
      video.currentTime = currentPreview.trimInSec ?? 0;
    }
  };

  if (!projectId) {
    return (
      <section className="w-full min-w-0 max-w-full space-y-5">
        <div className="rounded-2xl border border-white/[0.06] bg-[#111318] px-4 py-4 sm:px-5">
          <h1 className="text-sm font-semibold tracking-[-0.01em] text-[#ECEEF2]">
            Rough-Cut Storyboard Timeline
          </h1>
          <p className="mt-1 text-xs text-[#8B92A2]">
            Select or create a project in Studio to sequence shots, set In/Out
            trims, and stitch an FFmpeg rough-cut MP4 reel.
          </p>
        </div>

        <EmptyState
          icon={<Film className="h-5 w-5" />}
          title="No active project selected"
          description="Open the Studio workspace to create a project and render takes before assembling a rough-cut timeline."
          actionLabel="Open Studio"
          onAction={onOpenStudio}
          className="rounded-2xl border-white/[0.08] bg-[#111318]"
        />
      </section>
    );
  }

  if (timelineQuery.isPending && !timeline) {
    return <TimelineLoadingSkeleton />;
  }

  const fetchErrorPayload = timelineQuery.isError
    ? toApiErrorPayload(timelineQuery.error)
    : null;

  const canExportReel =
    playableClipCount > 0 &&
    includedShots.length > 0 &&
    !exportMutation.isPending;

  const canBatchRender =
    Boolean(projectId) &&
    resolvedShots.length > 0 &&
    !batchRenderMutation.isPending;

  const playableDotClass =
    resolvedShots.length > 0 && playableClipCount === resolvedShots.length
      ? "bg-[#3FB97C]"
      : playableClipCount > 0
        ? "bg-[#E2A93B]"
        : "bg-[#6E7585]";

  const renderExportsHistoryPanel = () => (
    <aside
      aria-label="Exported reels history"
      className="flex min-w-0 flex-col overflow-hidden rounded-2xl border border-white/[0.06] bg-[#111318]"
    >
      <div className="flex items-center justify-between gap-2 border-b border-white/[0.06] px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2.5">
          <h2 className="truncate text-xs font-semibold tracking-[0.01em] text-[#ECEEF2]">
            Exported Rough-Cut Reels
          </h2>
          <span className="font-mono-tabular shrink-0 text-[11px] text-[#8B92A2]">
            {exportsList.length} saved
          </span>
        </div>

        <button
          type="button"
          aria-expanded={historyExpanded}
          aria-controls={exportsHistoryId}
          aria-label={
            historyExpanded
              ? "Collapse exported reels history"
              : "Expand exported reels history"
          }
          onClick={() => setHistoryExpanded((open) => !open)}
          className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-lg text-[#8B92A2] transition-colors hover:bg-white/[0.05] hover:text-[#ECEEF2] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[30px] sm:min-w-[30px]"
        >
          {historyExpanded ? (
            <ChevronDown className="h-4 w-4" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-4 w-4" aria-hidden="true" />
          )}
        </button>
      </div>

      {historyExpanded && (
        <div id={exportsHistoryId} className="min-w-0 flex-1">
          {exportsList.length === 0 ? (
            <div className="flex h-full min-h-[156px] flex-col items-center justify-center px-5 py-6 text-center">
              <div
                className="mb-2.5 flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.07] bg-[#0B0C10] text-[#7D8596]"
                aria-hidden="true"
              >
                <Film className="h-4 w-4" />
              </div>
              <p className="text-xs font-medium text-[#D5DAE5]">
                No exported reels yet
              </p>
              <p className="mt-1 max-w-[230px] text-[11px] leading-relaxed text-[#7D8596]">
                Arrange shots and trim points below, then export an FFmpeg MP4
                reel from the command strip.
              </p>
            </div>
          ) : (
            <ul
              aria-label="Exported rough-cut reels"
              className="divide-y divide-white/[0.05] lg:max-h-[420px] lg:overflow-y-auto"
            >
              {exportsList.map((exportAsset) => {
                const filename = extractFilename(
                  exportAsset.rel_path,
                  `${exportAsset.id}.mp4`,
                );
                const isActiveExport =
                  currentPreview?.id === `export:${exportAsset.id}`;

                return (
                  <li
                    key={exportAsset.id}
                    className={[
                      "flex flex-col gap-2.5 px-4 py-3 transition-colors",
                      isActiveExport
                        ? "border-l-2 border-l-[#E05A2B] bg-[#171B24]"
                        : "hover:bg-white/[0.025]",
                    ].join(" ")}
                  >
                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <Film
                          className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]"
                          aria-hidden="true"
                        />
                        <span
                          title={filename}
                          className="min-w-0 flex-1 truncate text-xs font-medium text-[#ECEEF2]"
                        >
                          {filename}
                        </span>
                        {isActiveExport && (
                          <span className="shrink-0 rounded-md border border-[#E05A2B]/35 bg-[#E05A2B]/12 px-1.5 py-0.5 text-[10px] font-medium text-[#F59B7A]">
                            Playing in Preview
                          </span>
                        )}
                      </div>

                      <div className="font-mono-tabular flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] text-[#8B92A2]">
                        <span>
                          {exportAsset.duration_ms !== null &&
                          exportAsset.duration_ms > 0
                            ? formatSeconds(exportAsset.duration_ms)
                            : "--"}
                        </span>
                        {exportAsset.width !== null &&
                          exportAsset.height !== null && (
                            <span>
                              {exportAsset.width} x {exportAsset.height}
                            </span>
                          )}
                        {exportAsset.fps !== null && exportAsset.fps > 0 && (
                          <span>{formatFps(exportAsset.fps)} fps</span>
                        )}
                        <span>{formatBytes(exportAsset.file_size_bytes)}</span>
                        <span className="text-[#6E7585]">
                          {formatTimestamp(exportAsset.created_at)}
                        </span>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() =>
                          setActivePreview(buildExportAssetPreview(exportAsset))
                        }
                        className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#0B0C10] px-2.5 py-1.5 text-xs font-medium text-[#D5DAE5] transition-colors hover:border-white/[0.16] hover:bg-[#191D26] hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[32px] sm:flex-initial"
                      >
                        <Play className="h-3 w-3 shrink-0" aria-hidden="true" />
                        <span>Preview</span>
                      </button>
                      <a
                        href={exportAsset.media_url}
                        download={filename}
                        className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#0B0C10] px-2.5 py-1.5 text-xs font-medium text-[#D5DAE5] transition-colors hover:border-white/[0.16] hover:bg-[#191D26] hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[32px] sm:flex-initial"
                      >
                        <Download
                          className="h-3 w-3 shrink-0"
                          aria-hidden="true"
                        />
                        <span>Download MP4</span>
                      </a>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </aside>
  );

  return (
    <section
      aria-label="Rough-Cut Storyboard Timeline"
      className="w-full min-w-0 max-w-full space-y-5"
    >
      {/* DARK-ROOM COMMAND STRIP & INLINE EXPORT TOOLBAR */}
      <header className="overflow-hidden rounded-2xl border border-white/[0.06] bg-[#111318]">
        <div className="flex flex-col gap-3 border-b border-white/[0.06] bg-[#111318] px-4 py-3.5 sm:px-5 lg:flex-row lg:items-center lg:justify-between">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
              <h1 className="text-sm font-semibold tracking-[-0.01em] text-[#ECEEF2]">
                Rough-Cut Storyboard Timeline
              </h1>
              {projectName && (
                <>
                  <span
                    aria-hidden="true"
                    className="h-3.5 w-px bg-white/[0.12]"
                  />
                  <span className="min-w-0 truncate text-[13px] font-medium text-[#C8CEDB]">
                    {projectName}
                  </span>
                </>
              )}
            </div>
            <p className="mt-0.5 text-xs text-[#8B92A2]">
              Sequence takes, dial In/Out trims, and stitch a rough-cut FFmpeg
              MP4 reel.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <div className="font-mono-tabular flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs">
              <span className="text-[#C8CEDB]">{resolvedShots.length} shots</span>
              <span
                aria-hidden="true"
                className="hidden h-3.5 w-px bg-white/[0.10] sm:inline-block"
              />
              <span className="inline-flex items-center gap-1.5 text-[#C8CEDB]">
                <span
                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${playableDotClass}`}
                  aria-hidden="true"
                />
                <span>
                  {playableClipCount} / {resolvedShots.length} playable clips
                </span>
              </span>
              <span
                aria-hidden="true"
                className="hidden h-3.5 w-px bg-white/[0.10] sm:inline-block"
              />
              <span className="font-semibold text-[#F59B7A]">
                {formatSeconds(totalTrimmedDurationMs)} total
              </span>
              {timeline && (
                <>
                  <span
                    aria-hidden="true"
                    className="hidden h-3.5 w-px bg-white/[0.10] sm:inline-block"
                  />
                  <span className="text-[#8B92A2]">
                    {timeline.default_aspect_ratio} @ {exportFps} fps
                  </span>
                </>
              )}
            </div>

            <Button
              variant="secondary"
              size="sm"
              loading={batchRenderMutation.isPending}
              disabled={!canBatchRender}
              onClick={handleBatchRenderStoryboard}
              aria-label="Batch render unrendered storyboard shots"
              leftIcon={<Layers className="h-3.5 w-3.5" aria-hidden="true" />}
              className="min-h-[44px] whitespace-nowrap rounded-lg border-white/[0.10] bg-[#0B0C10] px-3 text-[#ECEEF2] enabled:hover:border-white/[0.18] enabled:hover:bg-[#191D26] sm:min-h-[32px]"
            >
              Batch Render Storyboard
            </Button>
          </div>
        </div>

        <div className="bg-[#0D0F14]/70 px-4 py-3.5 sm:px-5">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-[minmax(0,1fr)_152px_186px] xl:grid-cols-[minmax(0,1fr)_152px_186px_minmax(0,1.25fr)_auto] xl:items-end">
            <div className="min-w-0 space-y-1.5">
              <label
                htmlFor={titleInputId}
                className="block text-[11px] font-medium text-[#8B92A2]"
              >
                Reel Title
              </label>
              <input
                id={titleInputId}
                type="text"
                value={reelTitle}
                maxLength={MAX_REEL_TITLE_LENGTH}
                placeholder="rough_cut"
                onChange={(event) => setReelTitle(event.target.value)}
                className={TEXT_INPUT_CLASSES}
              />
            </div>

            <div className="min-w-0 space-y-1.5">
              <label
                htmlFor={fpsSelectId}
                className="block text-[11px] font-medium text-[#8B92A2]"
              >
                Target FPS
              </label>
              <select
                id={fpsSelectId}
                value={exportFps}
                onChange={handleFpsSelectChange}
                style={{ colorScheme: "dark" }}
                className={NATIVE_SELECT_CLASSES}
              >
                {EXPORT_FPS_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="min-w-0 space-y-1.5">
              <label
                htmlFor={audioCrossfadeSelectId}
                className="block text-[11px] font-medium text-[#8B92A2]"
              >
                Audio Crossfade
              </label>
              <select
                id={audioCrossfadeSelectId}
                value={audioCrossfadeMs}
                disabled={!includeAudioTrack}
                onChange={handleAudioCrossfadeChange}
                aria-label="Audio crossfade duration"
                style={{ colorScheme: "dark" }}
                className={NATIVE_SELECT_CLASSES}
              >
                {AUDIO_CROSSFADE_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex min-w-0 items-end lg:col-span-2 xl:col-span-1">
              <label
                htmlFor={audioCheckboxId}
                className="inline-flex min-h-[44px] w-full cursor-pointer items-center gap-2.5 rounded-lg border border-white/[0.08] bg-[#0B0C10] px-3 py-1.5 text-xs text-[#D5DAE5] transition-colors hover:border-white/[0.16] hover:bg-[#101218] sm:min-h-[36px]"
              >
                <input
                  id={audioCheckboxId}
                  type="checkbox"
                  checked={includeAudioTrack}
                  onChange={(event) =>
                    setIncludeAudioTrack(event.target.checked)
                  }
                  className="h-4 w-4 shrink-0 rounded border-white/20 bg-[#08090C] accent-[#E05A2B]"
                />
                <span className="min-w-0 leading-snug">
                  Mix real clip audio (auto-pad silent cuts)
                </span>
              </label>
            </div>

            <div className="flex items-end sm:col-span-2 lg:col-span-1">
              <Button
                variant="primary"
                size="md"
                fullWidth
                loading={exportMutation.isPending}
                disabled={!canExportReel}
                onClick={handleExportReel}
                leftIcon={
                  <Clapperboard className="h-4 w-4" aria-hidden="true" />
                }
                className="min-h-[44px] rounded-lg border-[#E05A2B] bg-[#E05A2B] px-4 shadow-[0_1px_0_rgba(255,255,255,0.14)_inset,0_8px_20px_-8px_rgba(224,90,43,0.65)] sm:min-h-[36px] xl:w-auto xl:whitespace-nowrap"
              >
                Export Rough-Cut Reel
              </Button>
            </div>
          </div>

          {includeAudioTrack && (
            <div className="mt-3 flex min-w-0 flex-col gap-1 rounded-xl border border-white/[0.06] bg-[#0B0C10] px-3 py-1 transition-colors hover:border-white/[0.14] focus-within:border-[#E05A2B]/60 sm:flex-row sm:items-center sm:justify-between sm:gap-3">
              <label
                htmlFor={normalizeLoudnessCheckboxId}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-2.5 text-xs font-medium text-[#ECEEF2]"
              >
                <input
                  id={normalizeLoudnessCheckboxId}
                  data-testid="timeline-normalize-loudness-toggle"
                  type="checkbox"
                  checked={normalizeLoudness}
                  aria-describedby={normalizeLoudnessHelperId}
                  onChange={(event) =>
                    setNormalizeLoudness(event.target.checked)
                  }
                  className="h-4 w-4 shrink-0 rounded border-white/20 bg-[#08090C] accent-[#E05A2B] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]"
                />
                <span className="min-w-0 leading-snug">
                  Normalize clip loudness (-18 LUFS)
                </span>
              </label>
              <p
                id={normalizeLoudnessHelperId}
                className="min-w-0 pb-1.5 pl-6 text-[11px] leading-snug text-[#9AA0AE] sm:pb-0 sm:pl-0 sm:text-right"
              >
                Balances volume across cuts before crossfading.
              </p>
            </div>
          )}

          {playableClipCount === 0 && resolvedShots.length > 0 && (
            <p className="mt-2.5 flex items-center gap-2 text-xs text-[#F0C05E]">
              <span
                className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#E2A93B]"
                aria-hidden="true"
              />
              <span>
                Render at least one completed take in Studio to enable rough-cut
                reel export.
              </span>
            </p>
          )}
          {playableClipCount > 0 && includedShots.length === 0 && (
            <p className="mt-2.5 flex items-center gap-2 text-xs text-[#F0C05E]">
              <span
                className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#E2A93B]"
                aria-hidden="true"
              />
              <span>
                Select at least one playable shot in the sequence below to
                export a rough-cut reel.
              </span>
            </p>
          )}
        </div>
      </header>

      {/* FETCH ERROR BANNER */}
      {fetchErrorPayload && (
        <ErrorBanner
          errorCode={fetchErrorPayload.error_code}
          message={fetchErrorPayload.message}
          primaryAction="Retry Timeline"
          onAction={() => {
            void timelineQuery.refetch();
          }}
          diagnosticDetails={fetchErrorPayload.diagnostic_detail}
          className="rounded-2xl"
        />
      )}

      {/* REORDER / EXPORT ERROR BANNER */}
      {actionError && (
        <ErrorBanner
          errorCode={actionError.error_code}
          message={actionError.message}
          primaryAction={actionError.primary_action}
          onAction={() => setActionError(null)}
          onDismiss={() => setActionError(null)}
          diagnosticDetails={actionError.diagnostic_detail}
          className="rounded-2xl"
        />
      )}

      {/* BATCH RENDER STATUS NOTICE */}
      {batchRenderNotice && (
        <div
          role="status"
          aria-live="polite"
          className="flex items-center justify-between gap-3 rounded-2xl border border-[#3FB97C]/30 bg-[#0E1814] px-4 py-3 text-[#ECEEF2]"
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <CheckCircle2
              className="h-4 w-4 shrink-0 text-[#3FB97C]"
              aria-hidden="true"
            />
            <p className="min-w-0 text-xs font-medium text-[#ECEEF2]">
              {batchRenderNotice}
            </p>
          </div>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setBatchRenderNotice(null)}
            aria-label="Dismiss batch render status"
            className="min-h-[44px] min-w-[44px] shrink-0 rounded-lg px-2 sm:min-h-[30px] sm:min-w-[30px]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </Button>
        </div>
      )}

      {/* EXPORT SUCCESS CONFIRMATION STRIP */}
      {lastExportResult && (
        <div
          role="status"
          aria-live="polite"
          className="rounded-2xl border border-[#3FB97C]/30 bg-[#0E1814] px-4 py-3.5 text-[#ECEEF2]"
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex min-w-0 items-start gap-3">
              <CheckCircle2
                className="mt-0.5 h-4 w-4 shrink-0 text-[#3FB97C]"
                aria-hidden="true"
              />
              <div className="min-w-0 space-y-1.5">
                <p className="text-[13px] font-medium text-[#ECEEF2]">
                  Rough-cut reel exported and loaded into preview
                </p>
                <div className="font-mono-tabular flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[11px] text-[#B8C4BC]">
                  <span className="font-semibold text-[#6FD9A1]">
                    {formatSeconds(lastExportResult.total_duration_ms)}
                  </span>
                  <span aria-hidden="true" className="text-white/20">
                    /
                  </span>
                  <span>
                    {lastExportResult.width} x {lastExportResult.height}
                  </span>
                  <span aria-hidden="true" className="text-white/20">
                    /
                  </span>
                  <span>{formatFps(lastExportResult.fps)} fps</span>
                  <span aria-hidden="true" className="text-white/20">
                    /
                  </span>
                  <span>
                    {lastExportResult.clip_count}{" "}
                    {lastExportResult.clip_count === 1 ? "clip" : "clips"}
                  </span>
                  <span aria-hidden="true" className="text-white/20">
                    /
                  </span>
                  <span className="inline-flex items-center gap-1 text-[#C8E9D5]">
                    {lastExportResult.has_audio ? (
                      <>
                        <Volume2 className="h-3 w-3" aria-hidden="true" />
                        <span>Real Audio Mix</span>
                      </>
                    ) : (
                      <>
                        <VolumeX className="h-3 w-3" aria-hidden="true" />
                        <span>Video Only</span>
                      </>
                    )}
                  </span>
                  {lastExportResult.has_audio &&
                    typeof lastExportResult.audio_crossfade_ms === "number" &&
                    lastExportResult.audio_crossfade_ms > 0 && (
                      <>
                        <span aria-hidden="true" className="text-white/20">
                          /
                        </span>
                        <span className="text-[#C8E9D5]">
                          {lastExportResult.audio_crossfade_ms} ms XFade
                        </span>
                      </>
                    )}
                  {lastExportResult.has_audio &&
                    typeof lastExportResult.audible_clip_count === "number" &&
                    lastExportResult.audible_clip_count > 0 && (
                      <>
                        <span aria-hidden="true" className="text-white/20">
                          /
                        </span>
                        <span>
                          {lastExportResult.audible_clip_count}/
                          {lastExportResult.clip_count} audible
                        </span>
                      </>
                    )}
                  {lastExportResult.has_audio &&
                    typeof lastExportResult.audio_mean_volume_db === "number" &&
                    Number.isFinite(lastExportResult.audio_mean_volume_db) && (
                      <>
                        <span aria-hidden="true" className="text-white/20">
                          /
                        </span>
                        <span>
                          {lastExportResult.audio_mean_volume_db.toFixed(1)} dB
                        </span>
                      </>
                    )}
                </div>
                {(lastExportResult.loudness_normalized === true ||
                  (typeof lastExportResult.av_sync_delta_ms === "number" &&
                    Number.isFinite(lastExportResult.av_sync_delta_ms))) && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                    {lastExportResult.loudness_normalized === true && (
                      <span
                        data-testid="timeline-export-loudness-badge"
                        className="inline-flex items-center rounded-md border border-[#3FB97C]/35 bg-[#3FB97C]/12 px-2 py-0.5 text-[11px] font-medium leading-4 text-[#A7E6C4]"
                      >
                        Loudness Normalized
                      </span>
                    )}
                    {typeof lastExportResult.av_sync_delta_ms === "number" &&
                      Number.isFinite(lastExportResult.av_sync_delta_ms) && (
                        <span
                          data-testid="timeline-export-avsync-badge"
                          className={[
                            "font-mono-tabular inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium leading-4",
                            Math.abs(lastExportResult.av_sync_delta_ms) <= 45
                              ? "border-white/[0.12] bg-white/[0.05] text-[#D5DAE5]"
                              : "border-[#E2A93B]/35 bg-[#E2A93B]/12 text-[#F4CE7C]",
                          ].join(" ")}
                        >
                          {`A/V Sync ${Math.round(lastExportResult.av_sync_delta_ms)}ms`}
                        </span>
                      )}
                  </div>
                )}
              </div>
            </div>

            <div className="flex shrink-0 flex-wrap items-center gap-2">
              <a
                href={lastExportResult.download_url}
                download={extractFilename(
                  lastExportResult.asset.rel_path,
                  `${sanitizeDownloadTitle(reelTitle)}.mp4`,
                )}
                className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-lg border border-[#E05A2B] bg-[#E05A2B] px-3.5 py-1.5 text-xs font-medium leading-none text-[#FFFFFF] transition-colors hover:border-[#C94E23] hover:bg-[#C94E23] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#ECEEF2] sm:min-h-[34px]"
              >
                <Download className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>Download Reel MP4</span>
              </a>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setLastExportResult(null)}
                aria-label="Dismiss export banner"
                className="min-h-[44px] min-w-[44px] rounded-lg px-2 sm:min-h-[34px] sm:min-w-[34px]"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* EMPTY STATE WHEN NO SHOTS EXIST */}
      {timeline && resolvedShots.length === 0 ? (
        <div className="space-y-5">
          <EmptyState
            icon={<Film className="h-5 w-5" />}
            title="No shots in project timeline"
            description="Create shots and render completed takes in the Studio workspace to sequence and export a rough-cut reel."
            actionLabel="Open Studio"
            onAction={onOpenStudio}
            className="rounded-2xl border-white/[0.08] bg-[#111318]"
          />
          {renderExportsHistoryPanel()}
        </div>
      ) : timeline ? (
        <>
          {/* MASTER REEL PREVIEW MONITOR + EXPORTED REELS DOCK */}
          <div
            className={[
              "grid grid-cols-1 gap-4",
              historyExpanded ? "lg:grid-cols-[minmax(0,1fr)_336px]" : "",
            ]
              .filter(Boolean)
              .join(" ")}
          >
            <div className="flex min-w-0 flex-col overflow-hidden rounded-2xl border border-white/[0.06] bg-[#08090C]">
              {/* MONITOR TOP BEZEL */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] bg-[#111318] px-4 py-2.5">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-semibold tracking-[0.01em] text-[#ECEEF2]">
                      Master Reel Preview
                    </span>
                    {currentPreview && (
                      <span
                        className={[
                          "inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] font-medium leading-4",
                          currentPreview.kind === "export"
                            ? "border-[#3FB97C]/30 bg-[#3FB97C]/10 text-[#6FD9A1]"
                            : currentPreview.kind === "clip"
                              ? "border-[#E05A2B]/35 bg-[#E05A2B]/12 text-[#F59B7A]"
                              : "border-white/[0.10] bg-white/[0.04] text-[#9AA0AE]",
                        ].join(" ")}
                      >
                        {currentPreview.kind === "export"
                          ? "Exported Reel"
                          : currentPreview.kind === "clip"
                            ? "Clip Preview"
                            : "Start Frame"}
                      </span>
                    )}
                  </div>
                  <p className="mt-0.5 truncate text-[11px] text-[#8B92A2]">
                    {currentPreview
                      ? `${currentPreview.title} - ${currentPreview.subtitle}`
                      : "Select a shot below or export a reel to inspect playback"}
                  </p>
                </div>

                {currentPreview && currentPreview.downloadUrl && (
                  <a
                    href={currentPreview.downloadUrl}
                    download={currentPreview.downloadFilename ?? "rough_cut.mp4"}
                    className="inline-flex min-h-[44px] shrink-0 items-center justify-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#0B0C10] px-3 py-1.5 text-xs font-medium leading-none text-[#D5DAE5] transition-colors hover:border-white/[0.18] hover:bg-[#191D26] hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[30px]"
                  >
                    <Download
                      className="h-3.5 w-3.5 shrink-0"
                      aria-hidden="true"
                    />
                    <span>Download</span>
                  </a>
                )}
              </div>

              {/* OBSIDIAN SCREENING WELL */}
              <div className="flex flex-1 items-center justify-center bg-[#08090C] p-2.5 sm:p-3.5">
                <div className="w-full overflow-hidden rounded-xl bg-[#050608] ring-1 ring-white/[0.05]">
                  {currentPreview?.videoUrl ? (
                    <video
                      key={currentPreview.videoUrl}
                      ref={previewVideoRef}
                      src={currentPreview.videoUrl}
                      poster={currentPreview.posterUrl ?? undefined}
                      controls
                      playsInline
                      preload="metadata"
                      onLoadedMetadata={handlePreviewVideoLoadedMetadata}
                      onTimeUpdate={handlePreviewVideoTimeUpdate}
                      className="mx-auto block max-h-[390px] w-full bg-[#050608] object-contain"
                    />
                  ) : currentPreview?.posterUrl ? (
                    <div className="relative flex max-h-[340px] items-center justify-center bg-[#050608]">
                      <img
                        src={currentPreview.posterUrl}
                        alt={currentPreview.title}
                        className="max-h-[340px] w-full object-contain"
                      />
                    </div>
                  ) : (
                    <div className="flex min-h-[220px] flex-col items-center justify-center gap-2 px-5 py-10 text-center">
                      <div
                        className="flex h-10 w-10 items-center justify-center rounded-xl border border-white/[0.07] bg-[#0E1015] text-[#7D8596]"
                        aria-hidden="true"
                      >
                        <Film className="h-5 w-5" />
                      </div>
                      <p className="text-xs font-medium text-[#D5DAE5]">
                        No playable clip selected yet
                      </p>
                      <p className="max-w-md text-[11px] leading-relaxed text-[#7D8596]">
                        Select any rendered shot frame below to scrub it here,
                        or export a rough-cut reel to screen the stitched cut.
                      </p>
                    </div>
                  )}
                </div>
              </div>

              {/* MONITOR TELEMETRY FOOTER */}
              {currentPreview && currentPreview.metaBadges.length > 0 && (
                <div className="font-mono-tabular flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-white/[0.06] bg-[#0C0E13] px-4 py-2 text-[11px] text-[#8B92A2]">
                  {currentPreview.metaBadges.map((label, metaIndex) => (
                    <span key={label} className="inline-flex items-center gap-3">
                      {metaIndex > 0 && (
                        <span
                          aria-hidden="true"
                          className="h-3 w-px bg-white/[0.10]"
                        />
                      )}
                      <span>{label}</span>
                    </span>
                  ))}
                </div>
              )}
            </div>

            {renderExportsHistoryPanel()}
          </div>

          {/* STORYBOARD FILMSTRIP SEQUENCE */}
          <div className="space-y-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2 px-0.5">
              <div className="flex items-baseline gap-2.5">
                <h2 className="text-xs font-semibold tracking-[0.02em] text-[#ECEEF2]">
                  Storyboard Sequence
                </h2>
                <span className="font-mono-tabular text-[11px] text-[#7D8596]">
                  {resolvedShots.length}{" "}
                  {resolvedShots.length === 1 ? "Shot" : "Shots"}
                </span>
              </div>
              <span className="font-mono-tabular text-xs text-[#9AA0AE]">
                {includedShots.length} included in export |{" "}
                {formatSeconds(totalTrimmedDurationMs)} trimmed duration
              </span>
            </div>

            {/* PROPORTIONAL CUT OVERVIEW STRIP */}
            {includedShots.length > 0 && totalTrimmedDurationMs > 0 && (
              <div
                aria-hidden="true"
                className="flex h-2 w-full gap-1 overflow-hidden rounded-full bg-[#0B0C10] p-0.5 ring-1 ring-white/[0.06]"
              >
                {includedShots.map((item) => {
                  const isPreviewingBar =
                    currentPreview !== null &&
                    currentPreview.id ===
                      `clip:${item.shot.id}:${item.selectedTake.id}`;
                  const proportion =
                    (item.trimmedDurationMs / totalTrimmedDurationMs) * 100;
                  return (
                    <span
                      key={item.shot.id}
                      style={{ width: `${Math.max(2, proportion)}%` }}
                      className={[
                        "h-full rounded-full transition-all duration-150",
                        isPreviewingBar ? "bg-[#E05A2B]" : "bg-white/[0.22]",
                      ].join(" ")}
                    />
                  );
                })}
              </div>
            )}

            <ol
              aria-label="Rough-cut storyboard shot sequence"
              className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3"
            >
              {resolvedShots.map((item, index) => {
                const { shot, selectedTake, availableTakes } = item;
                const sequenceNumber = `#${String(index + 1).padStart(2, "0")}`;
                const takeSelectId = `${baseId}-take-${shot.id}`;
                const includeCheckboxId = `${baseId}-include-${shot.id}`;
                const trimInId = `${baseId}-trim-in-${shot.id}`;
                const trimOutId = `${baseId}-trim-out-${shot.id}`;
                const heroTakeId =
                  item.summary.hero_take?.id ?? shot.hero_take_id;
                const trimStartPercent =
                  item.maxDurationMs > 0
                    ? (item.trimInMs / item.maxDurationMs) * 100
                    : 0;
                const trimWidthPercent =
                  item.maxDurationMs > 0
                    ? (item.trimmedDurationMs / item.maxDurationMs) * 100
                    : 100;
                const isPreviewingThisShot =
                  currentPreview !== null &&
                  (currentPreview.id ===
                    `clip:${shot.id}:${selectedTake?.id ?? ""}` ||
                    currentPreview.id === `frame:${shot.id}`);

                return (
                  <li key={shot.id} className="min-w-0">
                    <article
                      className={[
                        "flex h-full min-w-0 flex-col overflow-hidden rounded-2xl border bg-[#14171E] transition-colors",
                        isPreviewingThisShot
                          ? "border-[#E05A2B]/85 ring-1 ring-[#E05A2B]/25"
                          : item.includeInReel
                            ? "border-white/[0.07] hover:border-white/[0.14]"
                            : "border-white/[0.05] opacity-75 hover:border-white/[0.12]",
                      ].join(" ")}
                    >
                      {/* 16:9 FILMSTRIP POSTER / VIDEO PREVIEW */}
                      <button
                        type="button"
                        onClick={() =>
                          setActivePreview(buildShotClipPreview(item, index))
                        }
                        aria-label={`Preview ${shot.title}`}
                        className="group relative flex aspect-video w-full items-center justify-center overflow-hidden bg-[#08090C] text-left focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#E05A2B]"
                      >
                        {item.thumbnailUrl ? (
                          <img
                            src={item.thumbnailUrl}
                            alt={`${shot.title} preview frame`}
                            className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                          />
                        ) : (
                          <div className="flex flex-col items-center gap-1.5 text-[#7D8596]">
                            <ImageIcon
                              className="h-5 w-5"
                              aria-hidden="true"
                            />
                            <span className="text-[11px]">
                              No preview frame
                            </span>
                          </div>
                        )}

                        <span
                          aria-hidden="true"
                          className="pointer-events-none absolute inset-x-0 bottom-0 h-14 bg-gradient-to-t from-[#08090C]/85 via-[#08090C]/30 to-transparent"
                        />

                        {/* FLOATING SEQUENCE INDEX CHIP */}
                        <span className="font-mono-tabular absolute left-2.5 top-2.5 rounded-md border border-white/[0.12] bg-[#08090C]/85 px-2 py-0.5 text-[11px] font-semibold tracking-tight text-[#ECEEF2] backdrop-blur-sm">
                          {sequenceNumber}
                        </span>

                        {/* SUBTLE HERO LOCKED / NEEDS RENDER INDICATOR */}
                        <span className="absolute right-2.5 top-2.5 inline-flex items-center gap-1.5 rounded-md border border-white/[0.10] bg-[#08090C]/85 px-2 py-0.5 text-[11px] font-medium backdrop-blur-sm">
                          <span
                            className={[
                              "h-1.5 w-1.5 shrink-0 rounded-full",
                              item.isHeroSelected
                                ? "bg-[#3FB97C]"
                                : item.hasPlayableTake
                                  ? "bg-[#E05A2B]"
                                  : "bg-[#E2A93B]",
                            ].join(" ")}
                            aria-hidden="true"
                          />
                          <span
                            className={
                              item.isHeroSelected
                                ? "text-[#A7E6C4]"
                                : item.hasPlayableTake
                                  ? "text-[#F5B197]"
                                  : "text-[#F4CE7C]"
                            }
                          >
                            {item.isHeroSelected
                              ? "Hero Locked"
                              : item.hasPlayableTake
                                ? "Draft Take"
                                : "Needs Render"}
                          </span>
                        </span>

                        {/* SUBTLE OPTICS METADATA */}
                        <span className="font-mono-tabular absolute bottom-2.5 left-2.5 rounded-md bg-[#08090C]/75 px-1.5 py-0.5 text-[10px] text-[#C8CEDB]">
                          {shot.params.lens_mm}mm / {shot.params.aspect_ratio}
                        </span>

                        {/* FLOATING DURATION TIMECODE */}
                        {item.hasPlayableTake && (
                          <span className="font-mono-tabular absolute bottom-2.5 right-2.5 rounded-md bg-[#08090C]/85 px-2 py-0.5 text-[11px] font-medium text-[#ECEEF2] ring-1 ring-white/[0.08]">
                            {formatSeconds(item.trimmedDurationMs)}
                          </span>
                        )}

                        {item.selectedTake?.media_url && (
                          <span
                            aria-hidden="true"
                            className="absolute inset-0 flex items-center justify-center bg-[#08090C]/0 transition-colors group-hover:bg-[#08090C]/30"
                          >
                            <span className="flex h-10 w-10 items-center justify-center rounded-full border border-white/25 bg-[#08090C]/75 text-[#ECEEF2] opacity-80 transition-all group-hover:scale-105 group-hover:border-[#E05A2B] group-hover:bg-[#E05A2B]/90 group-hover:opacity-100">
                              <Play className="ml-0.5 h-4 w-4" />
                            </span>
                          </span>
                        )}
                      </button>

                      {/* TITLE & REORDER PILL CONTROLS */}
                      <div className="flex items-center justify-between gap-2.5 border-b border-white/[0.06] px-3.5 py-3">
                        <h3
                          title={shot.title}
                          className="min-w-0 flex-1 truncate text-[13px] font-semibold tracking-[-0.01em] text-[#ECEEF2]"
                        >
                          {shot.title}
                        </h3>

                        <div className="flex shrink-0 items-center gap-1">
                          <button
                            type="button"
                            disabled={index === 0 || reorderMutation.isPending}
                            onClick={() => handleMoveShot(index, -1)}
                            aria-label={`Move ${shot.title} earlier`}
                            className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full border border-white/[0.08] bg-[#0B0C10] text-[#C8CEDB] transition-colors enabled:hover:border-white/[0.18] enabled:hover:bg-[#1B1F29] enabled:hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:cursor-not-allowed disabled:opacity-35 sm:min-h-[30px] sm:min-w-[30px]"
                          >
                            <ArrowLeft
                              className="h-3.5 w-3.5"
                              aria-hidden="true"
                            />
                          </button>
                          <button
                            type="button"
                            disabled={
                              index === resolvedShots.length - 1 ||
                              reorderMutation.isPending
                            }
                            onClick={() => handleMoveShot(index, 1)}
                            aria-label={`Move ${shot.title} later`}
                            className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full border border-white/[0.08] bg-[#0B0C10] text-[#C8CEDB] transition-colors enabled:hover:border-white/[0.18] enabled:hover:bg-[#1B1F29] enabled:hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:cursor-not-allowed disabled:opacity-35 sm:min-h-[30px] sm:min-w-[30px]"
                          >
                            <ArrowRight
                              className="h-3.5 w-3.5"
                              aria-hidden="true"
                            />
                          </button>
                        </div>
                      </div>

                      {/* CARD EDITORIAL CONTROLS */}
                      <div className="flex flex-1 flex-col justify-between gap-3 p-3.5">
                        <div className="min-w-0 space-y-3">
                          <div className="flex items-center justify-between gap-2">
                            <label
                              htmlFor={includeCheckboxId}
                              className={[
                                "inline-flex min-h-[44px] items-center gap-2 text-xs sm:min-h-[28px]",
                                item.hasPlayableTake
                                  ? "cursor-pointer text-[#D5DAE5]"
                                  : "cursor-not-allowed text-[#7D8596]/70",
                              ].join(" ")}
                            >
                              <input
                                id={includeCheckboxId}
                                type="checkbox"
                                checked={item.includeInReel}
                                disabled={!item.hasPlayableTake}
                                onChange={(event) =>
                                  handleToggleInclude(
                                    shot.id,
                                    event.target.checked,
                                  )
                                }
                                aria-label={`Include ${shot.title} in reel`}
                                className="h-4 w-4 shrink-0 rounded border-white/20 bg-[#0B0C10] accent-[#E05A2B]"
                              />
                              <span>Include in Reel</span>
                            </label>

                            <div className="flex flex-wrap items-center gap-1.5">
                              {item.isTrimmed && (
                                <span className="font-mono-tabular text-[11px] text-[#F59B7A]">
                                  Trimmed
                                </span>
                              )}
                              <span
                                className={[
                                  "inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-medium leading-4",
                                  item.hasAudio
                                    ? "border-[#3FB97C]/30 bg-[#3FB97C]/10 text-[#6FD9A1]"
                                    : "border-white/[0.08] bg-[#0B0C10] text-[#8B92A2]",
                                ].join(" ")}
                              >
                                {item.hasAudio ? (
                                  <>
                                    <Volume2
                                      className="h-3 w-3 shrink-0"
                                      aria-hidden="true"
                                    />
                                    <span>Audio</span>
                                  </>
                                ) : (
                                  <>
                                    <VolumeX
                                      className="h-3 w-3 shrink-0"
                                      aria-hidden="true"
                                    />
                                    <span>Silent</span>
                                  </>
                                )}
                              </span>
                            </div>
                          </div>

                          {/* TAKE SELECTOR OR RENDER PROMPT */}
                          {availableTakes.length > 1 ? (
                            <div className="min-w-0 space-y-1.5">
                              <label
                                htmlFor={takeSelectId}
                                className="block text-[11px] font-medium text-[#8B92A2]"
                              >
                                Take Selection ({availableTakes.length}{" "}
                                completed)
                              </label>
                              <select
                                id={takeSelectId}
                                value={selectedTake?.id ?? ""}
                                onChange={(event) =>
                                  handleTakeSelectChange(
                                    item,
                                    event.target.value,
                                  )
                                }
                                style={{ colorScheme: "dark" }}
                                aria-label={`Select take for ${shot.title}`}
                                className={NATIVE_SELECT_CLASSES}
                              >
                                {availableTakes.map((take, takeIdx) => (
                                  <option key={take.id} value={take.id}>
                                    {formatTakeOptionLabel(
                                      take,
                                      takeIdx,
                                      heroTakeId,
                                    )}
                                  </option>
                                ))}
                              </select>
                            </div>
                          ) : availableTakes.length === 1 && selectedTake ? (
                            <div className="font-mono-tabular truncate rounded-lg border border-white/[0.06] bg-[#0B0C10] px-2.5 py-2 text-[11px] text-[#C8CEDB]">
                              {formatTakeOptionLabel(
                                selectedTake,
                                0,
                                heroTakeId,
                              )}
                            </div>
                          ) : (
                            <div className="space-y-2.5 rounded-xl border border-[#E2A93B]/25 bg-[#E2A93B]/[0.07] p-3">
                              <div className="flex items-start gap-2 text-xs text-[#F0C05E]">
                                <AlertTriangle
                                  className="mt-0.5 h-3.5 w-3.5 shrink-0"
                                  aria-hidden="true"
                                />
                                <p className="leading-snug">
                                  No completed takes yet. Render a take in
                                  Studio to include this shot in the rough-cut
                                  reel.
                                </p>
                              </div>
                              <Button
                                variant="secondary"
                                size="sm"
                                fullWidth
                                onClick={() =>
                                  onInspectShotInStudio(shot.id, null)
                                }
                                className="rounded-lg border-white/[0.10] bg-[#0B0C10] hover:bg-[#191D26]"
                              >
                                Open in Studio
                              </Button>
                            </div>
                          )}

                          {/* RECESSED TRIM IN / TRIM OUT RANGE CONTROLS */}
                          {selectedTake && (
                            <div className="space-y-2.5 rounded-xl border border-white/[0.06] bg-[#0B0C10] p-3">
                              <div className="flex items-center justify-between gap-2">
                                <div className="flex items-center gap-1.5">
                                  <Scissors
                                    className="h-3.5 w-3.5 text-[#7D8596]"
                                    aria-hidden="true"
                                  />
                                  <span className="text-[11px] font-medium text-[#9AA0AE]">
                                    Trim Range
                                  </span>
                                </div>
                                <span
                                  className={[
                                    "font-mono-tabular text-[11px] font-semibold",
                                    item.isTrimmed
                                      ? "text-[#F59B7A]"
                                      : "text-[#C8CEDB]",
                                  ].join(" ")}
                                >
                                  {formatSeconds(item.trimInMs)} -{" "}
                                  {formatSeconds(item.trimOutMs)} (
                                  {formatSeconds(item.trimmedDurationMs)})
                                </span>
                              </div>

                              {/* VISUAL TRIM RANGE BAR */}
                              <div
                                aria-hidden="true"
                                className="relative h-2 w-full overflow-hidden rounded-full bg-[#171A22] ring-1 ring-white/[0.06]"
                              >
                                <div
                                  className="absolute inset-y-0 rounded-full bg-[#E05A2B]"
                                  style={{
                                    left: `${trimStartPercent}%`,
                                    width: `${Math.max(2, trimWidthPercent)}%`,
                                  }}
                                />
                              </div>

                              <div className="space-y-2">
                                <div className="space-y-0.5">
                                  <div className="flex items-center justify-between text-[11px]">
                                    <label
                                      htmlFor={trimInId}
                                      className="text-[#8B92A2]"
                                    >
                                      Trim In
                                    </label>
                                    <span className="font-mono-tabular font-medium text-[#ECEEF2]">
                                      {formatSeconds(item.trimInMs)}
                                    </span>
                                  </div>
                                  <input
                                    id={trimInId}
                                    type="range"
                                    min={0}
                                    max={Math.max(
                                      0,
                                      item.maxDurationMs - MIN_TRIM_GAP_MS,
                                    )}
                                    step={TRIM_STEP_MS}
                                    value={item.trimInMs}
                                    aria-label={`Trim In for ${shot.title}`}
                                    onChange={(event) =>
                                      handleTrimInChange(
                                        shot.id,
                                        item.maxDurationMs,
                                        Number.parseInt(event.target.value, 10),
                                      )
                                    }
                                    className="h-11 w-full cursor-pointer accent-[#E05A2B] sm:h-5"
                                  />
                                </div>

                                <div className="space-y-0.5">
                                  <div className="flex items-center justify-between text-[11px]">
                                    <label
                                      htmlFor={trimOutId}
                                      className="text-[#8B92A2]"
                                    >
                                      Trim Out
                                    </label>
                                    <span className="font-mono-tabular font-medium text-[#ECEEF2]">
                                      {formatSeconds(item.trimOutMs)}
                                    </span>
                                  </div>
                                  <input
                                    id={trimOutId}
                                    type="range"
                                    min={Math.min(
                                      item.maxDurationMs,
                                      item.trimInMs + MIN_TRIM_GAP_MS,
                                    )}
                                    max={item.maxDurationMs}
                                    step={TRIM_STEP_MS}
                                    value={item.trimOutMs}
                                    aria-label={`Trim Out for ${shot.title}`}
                                    onChange={(event) =>
                                      handleTrimOutChange(
                                        shot.id,
                                        item.maxDurationMs,
                                        Number.parseInt(event.target.value, 10),
                                      )
                                    }
                                    className="h-11 w-full cursor-pointer accent-[#E05A2B] sm:h-5"
                                  />
                                </div>
                              </div>
                            </div>
                          )}
                        </div>

                        {/* QUIET FOOTER ACTIONS */}
                        <div className="mt-auto flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-2.5">
                          {selectedTake && (
                            <button
                              type="button"
                              disabled={!item.isTrimmed}
                              onClick={() => handleResetTrim(item)}
                              className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-[#8B92A2] transition-colors enabled:hover:bg-white/[0.05] enabled:hover:text-[#ECEEF2] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:cursor-not-allowed disabled:opacity-35 sm:min-h-[32px]"
                            >
                              <RotateCcw
                                className="h-3 w-3 shrink-0"
                                aria-hidden="true"
                              />
                              <span>Reset Trim</span>
                            </button>
                          )}

                          <button
                            type="button"
                            onClick={() =>
                              onInspectShotInStudio(
                                shot.id,
                                selectedTake?.id ?? null,
                              )
                            }
                            className={[
                              "inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-lg border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-xs font-medium text-[#D5DAE5] transition-colors hover:border-white/[0.16] hover:bg-white/[0.07] hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[32px]",
                              selectedTake ? "ml-auto" : "w-full",
                            ].join(" ")}
                          >
                            <span>Inspect in Studio</span>
                            <ExternalLink
                              className="h-3 w-3 shrink-0"
                              aria-hidden="true"
                            />
                          </button>
                        </div>
                      </div>
                    </article>
                  </li>
                );
              })}
            </ol>
          </div>
        </>
      ) : null}
    </section>
  );
}
