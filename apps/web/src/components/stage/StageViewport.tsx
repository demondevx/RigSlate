import {
  Crop,
  Download,
  Eye,
  EyeOff,
  FastForward,
  Image as ImageIcon,
  Images,
  Pause,
  Play,
  SkipBack,
  SkipForward,
  Sparkles,
  SplitSquareHorizontal,
  Star,
  Upload,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import {
  type ChangeEvent,
  type DragEvent,
  type Ref,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";
import type { CompareMode, LiveTakeProgress } from "../../stores/studioStore";
import type { AspectRatio, Asset, HardwareTierId, Shot, Take } from "../../types/api";
import { Button } from "../ui/Button";
import { type NormalizedCropBox, StartFrameCropper } from "./StartFrameCropper";
import {
  TakeCompareViewport,
  type TakeCompareViewportHandle,
} from "./TakeCompareViewport";

export type StageCompareMode = CompareMode;
export type StageViewMode = "take" | "start_frame";
export type TakeExportFormat = "mp4" | "png_sequence";
type FramingGuideMode = "clean" | "thirds" | "scope" | "safe";

export interface StageViewportHandle {
  togglePlayPause: () => void;
  stepFrame: (delta: -1 | 1) => void;
}

export interface StageViewportProps {
  shot: Shot | null;
  presetName?: string | null;
  aspectRatio: AspectRatio;
  startFrameAsset: Asset | null;
  takes: Take[];
  selectedTake: Take | null;
  compareMode: StageCompareMode;
  compareTakeB?: Take | null;
  compareSplitPosition?: number;
  onCompareSplitPositionChange?: (position: number) => void;
  onCompareModeChange: (mode: StageCompareMode) => void;
  onSelectCompareTakeB?: (takeId: string) => void;
  viewMode?: StageViewMode;
  onViewModeChange?: (mode: StageViewMode) => void;
  cropperOpen: boolean;
  onCropperOpenChange: (open: boolean) => void;
  onAspectRatioChange?: (aspectRatio: AspectRatio) => void;
  onApplyCrop: (cropBox: NormalizedCropBox) => void;
  onResetCrop: () => void;
  savingCrop?: boolean;
  onUploadStartFrame: (file: File) => void;
  uploadingStartFrame?: boolean;
  onGenerateStartFrame?: () => void;
  endFrameUrl?: string | null;
  onUploadEndFrame?: (file: File) => void;
  onClearEndFrame?: () => void;
  onToggleHero?: (take: Take) => void;
  onExtendTake?: (take: Take) => void;
  extendingTake?: boolean;
  onExportTake?: (take: Take, format: TakeExportFormat) => void;
  exportingFormat?: TakeExportFormat | null;
  runningTake?: Take | null;
  liveProgress?: LiveTakeProgress | null;
  livePreviewUrl?: string | null;
  watchLive?: boolean;
  onWatchLiveChange?: (watching: boolean) => void;
  onCancelTake?: (takeId: string) => void;
  cancellingTake?: boolean;
  ref?: Ref<StageViewportHandle>;
  className?: string;
}

const TIER_LABELS: Record<HardwareTierId, string> = {
  tier_low_8g: "8 GB 480p",
  tier_mid_12g: "12 GB 480p",
  tier_std_16g: "16 GB 720p",
  tier_pro_24g: "24 GB+ 720p+",
};

const ASPECT_RATIO_NUMERIC: Record<AspectRatio, number> = {
  "16:9": 16 / 9,
  "9:16": 9 / 16,
  "1:1": 1,
  "2.39:1": 2.39,
};

const FRAMING_GUIDE_OPTIONS: ReadonlyArray<{ id: FramingGuideMode; label: string }> = [
  { id: "clean", label: "Clean" },
  { id: "thirds", label: "3rds" },
  { id: "scope", label: "2.39:1" },
  { id: "safe", label: "Safe" },
];

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.min(max, Math.max(min, value));
}

function formatTimecode(seconds: number): string {
  const safe = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
  const totalTenths = Math.round(safe * 10);
  const mins = Math.floor(totalTenths / 600);
  const remTenths = totalTenths % 600;
  const secs = Math.floor(remTenths / 10);
  const tenths = remTenths % 10;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

function formatEtaSeconds(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) {
    return "00:00";
  }
  const rounded = Math.round(seconds);
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function formatDurationMs(durationMs: number | null | undefined): string {
  if (durationMs === null || durationMs === undefined || durationMs <= 0) {
    return "--";
  }
  return `${(durationMs / 1000).toFixed(1)}s`;
}

function formatTakeStatusLabel(status: Take["status"]): string {
  switch (status) {
    case "queued":
      return "Queued";
    case "preparing":
      return "Preparing";
    case "running":
      return "Rendering";
    case "postprocessing":
      return "Encoding";
    case "completed":
      return "Completed";
    case "failed":
      return "Failed";
    case "cancelled":
      return "Cancelled";
  }
}

function readNumericParam(take: Take | null, key: string, fallback: number): number {
  if (!take) {
    return fallback;
  }
  const raw = take.resolved_params[key];
  if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) {
    return raw;
  }
  return fallback;
}

function safePlayVideo(video: HTMLVideoElement | null): void {
  if (!video || typeof video.play !== "function") {
    return;
  }
  const maybePromise = video.play();
  if (maybePromise !== undefined && typeof maybePromise.catch === "function") {
    void maybePromise.catch(() => {
      // Headless environments and autoplay policies can reject programmatic play.
    });
  }
}

function safePauseVideo(video: HTMLVideoElement | null): void {
  if (!video || typeof video.pause !== "function") {
    return;
  }
  video.pause();
}

function ViewfinderOverlay({ mode }: { mode: FramingGuideMode }) {
  if (mode === "clean") {
    return null;
  }

  return (
    <div aria-hidden="true" className="pointer-events-none absolute inset-0 z-10 overflow-hidden">
      <svg
        viewBox="0 0 1600 900"
        preserveAspectRatio="none"
        className="h-full w-full"
      >
        {mode === "thirds" && (
          <>
            <line
              x1="533.33"
              y1="0"
              x2="533.33"
              y2="900"
              stroke="rgba(255,255,255,0.22)"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
            <line
              x1="1066.67"
              y1="0"
              x2="1066.67"
              y2="900"
              stroke="rgba(255,255,255,0.22)"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
            <line
              x1="0"
              y1="300"
              x2="1600"
              y2="300"
              stroke="rgba(255,255,255,0.22)"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
            <line
              x1="0"
              y1="600"
              x2="1600"
              y2="600"
              stroke="rgba(255,255,255,0.22)"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
          </>
        )}

        {mode === "scope" && (
          <>
            {/* 2.39:1 matte inside a 16:9 frame leaves 12.81% letterbox bars top and bottom. */}
            <rect x="0" y="0" width="1600" height="115.3" fill="rgba(5,6,8,0.62)" />
            <rect x="0" y="784.7" width="1600" height="115.3" fill="rgba(5,6,8,0.62)" />
            <line
              x1="0"
              y1="115.3"
              x2="1600"
              y2="115.3"
              stroke="rgba(255,255,255,0.28)"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
            <line
              x1="0"
              y1="784.7"
              x2="1600"
              y2="784.7"
              stroke="rgba(255,255,255,0.28)"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
          </>
        )}

        {mode === "safe" && (
          <>
            {/* Action-safe 90% perimeter */}
            <rect
              x="80"
              y="45"
              width="1440"
              height="810"
              fill="none"
              stroke="rgba(255,255,255,0.12)"
              strokeWidth="1"
              vectorEffect="non-scaling-stroke"
            />
            <path
              d="M80 95 V45 H155 M1445 45 H1520 V95 M80 805 V855 H155 M1445 855 H1520 V805"
              fill="none"
              stroke="rgba(255,255,255,0.42)"
              strokeWidth="1.5"
              vectorEffect="non-scaling-stroke"
            />

            {/* Title-safe 80% perimeter */}
            <rect
              x="160"
              y="90"
              width="1280"
              height="720"
              fill="none"
              stroke="rgba(255,255,255,0.18)"
              strokeWidth="1"
              strokeDasharray="6 6"
              vectorEffect="non-scaling-stroke"
            />
            <path
              d="M160 132 V90 H224 M1376 90 H1440 V132 M160 768 V810 H224 M1376 810 H1440 V768"
              fill="none"
              stroke="rgba(224,90,43,0.62)"
              strokeWidth="1.5"
              vectorEffect="non-scaling-stroke"
            />
          </>
        )}
      </svg>

      {(mode === "thirds" || mode === "safe") && (
        <svg
          width="24"
          height="24"
          viewBox="0 0 24 24"
          className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2"
        >
          <line x1="12" y1="3" x2="12" y2="9" stroke="rgba(255,255,255,0.4)" strokeWidth="1" />
          <line x1="12" y1="15" x2="12" y2="21" stroke="rgba(255,255,255,0.4)" strokeWidth="1" />
          <line x1="3" y1="12" x2="9" y2="12" stroke="rgba(255,255,255,0.4)" strokeWidth="1" />
          <line x1="15" y1="12" x2="21" y2="12" stroke="rgba(255,255,255,0.4)" strokeWidth="1" />
          <circle cx="12" cy="12" r="1.2" fill="rgba(255,255,255,0.45)" />
        </svg>
      )}

      {mode === "scope" && (
        <span className="font-mono-tabular absolute right-3 top-2 text-[10px] tracking-wider text-white/45">
          2.39:1 SCOPE
        </span>
      )}

      {mode === "safe" && (
        <span className="font-mono-tabular absolute bottom-2 right-3 text-[10px] tracking-wider text-white/45">
          90% ACTION / 80% TITLE
        </span>
      )}
    </div>
  );
}

export function StageViewport({
  shot,
  presetName,
  aspectRatio,
  startFrameAsset,
  takes,
  selectedTake,
  compareMode,
  compareTakeB,
  compareSplitPosition,
  onCompareSplitPositionChange,
  onCompareModeChange,
  onSelectCompareTakeB,
  viewMode,
  onViewModeChange,
  cropperOpen,
  onCropperOpenChange,
  onAspectRatioChange,
  onApplyCrop,
  onResetCrop,
  savingCrop = false,
  onUploadStartFrame,
  uploadingStartFrame = false,
  onGenerateStartFrame,
  endFrameUrl = null,
  onUploadEndFrame,
  onClearEndFrame,
  onToggleHero,
  onExtendTake,
  extendingTake = false,
  onExportTake,
  exportingFormat = null,
  runningTake = null,
  liveProgress = null,
  livePreviewUrl = null,
  watchLive,
  onWatchLiveChange,
  onCancelTake,
  cancellingTake = false,
  ref,
  className = "",
}: StageViewportProps) {
  const [internalViewMode, setInternalViewMode] = useState<StageViewMode>("take");
  const [internalWatchLive, setInternalWatchLive] = useState<boolean>(false);
  const [framingGuide, setFramingGuide] = useState<FramingGuideMode>("clean");
  const [isDragActive, setIsDragActive] = useState<boolean>(false);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [metadataDuration, setMetadataDuration] = useState<number>(0);
  const [isMuted, setIsMuted] = useState<boolean>(false);
  const [volume, setVolume] = useState<number>(0.85);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const endFrameInputRef = useRef<HTMLInputElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const compareRef = useRef<TakeCompareViewportHandle | null>(null);

  const effectiveViewMode = viewMode ?? internalViewMode;
  const effectiveWatchLive = watchLive ?? internalWatchLive;

  const setViewModeSafe = useCallback(
    (nextMode: StageViewMode) => {
      if (viewMode === undefined) {
        setInternalViewMode(nextMode);
      }
      onViewModeChange?.(nextMode);
    },
    [onViewModeChange, viewMode],
  );

  const setWatchLiveSafe = useCallback(
    (nextWatching: boolean) => {
      if (watchLive === undefined) {
        setInternalWatchLive(nextWatching);
      }
      onWatchLiveChange?.(nextWatching);
    },
    [onWatchLiveChange, watchLive],
  );

  const takeLabels = useMemo(() => {
    const labels: Record<string, string> = {};
    takes.forEach((take, index) => {
      const takeNumber = takes.length - index;
      labels[take.id] = `T${String(takeNumber).padStart(2, "0")}`;
    });
    return labels;
  }, [takes]);

  const completedTakes = useMemo(
    () => takes.filter((take) => take.status === "completed" && Boolean(take.media_url)),
    [takes],
  );

  const comparePair = useMemo<{ takeA: Take; takeB: Take } | null>(() => {
    if (compareMode === "off" || completedTakes.length < 2) {
      return null;
    }
    const primary =
      selectedTake && selectedTake.status === "completed" && selectedTake.media_url
        ? selectedTake
        : completedTakes[0];
    if (!primary) {
      return null;
    }
    const secondary =
      compareTakeB &&
      compareTakeB.status === "completed" &&
      compareTakeB.media_url &&
      compareTakeB.id !== primary.id
        ? compareTakeB
        : completedTakes.find((candidate) => candidate.id !== primary.id);
    if (!secondary) {
      return null;
    }
    return { takeA: primary, takeB: secondary };
  }, [compareMode, compareTakeB, completedTakes, selectedTake]);

  const isCompareActive = comparePair !== null;
  const isCropperActive = !isCompareActive && cropperOpen && Boolean(startFrameAsset);
  const showCompletedVideo =
    !isCompareActive &&
    !isCropperActive &&
    effectiveViewMode === "take" &&
    selectedTake?.status === "completed" &&
    Boolean(selectedTake.media_url);
  const showWatchLiveFrame =
    Boolean(runningTake) && effectiveWatchLive && Boolean(livePreviewUrl);
  const showEndFramePip =
    !isCompareActive &&
    !isCropperActive &&
    !showWatchLiveFrame &&
    Boolean(endFrameUrl);

  const effectiveFps = useMemo(
    () => readNumericParam(selectedTake, "fps", shot?.params.fps ?? 16),
    [selectedTake, shot?.params.fps],
  );

  const fallbackDuration = useMemo(
    () => readNumericParam(selectedTake, "duration_sec", shot?.params.duration_sec ?? 5),
    [selectedTake, shot?.params.duration_sec],
  );

  const effectiveDuration = metadataDuration > 0 ? metadataDuration : fallbackDuration;

  const [prevSelectedTakeId, setPrevSelectedTakeId] = useState<string | null>(
    selectedTake?.id ?? null,
  );
  const currentSelectedTakeId = selectedTake?.id ?? null;
  if (currentSelectedTakeId !== prevSelectedTakeId) {
    setPrevSelectedTakeId(currentSelectedTakeId);
    setIsPlaying(false);
    setCurrentTime(0);
    setMetadataDuration(0);
  }

  useEffect(() => {
    const video = videoRef.current;
    return () => {
      safePauseVideo(video);
    };
  }, [currentSelectedTakeId, showCompletedVideo]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) {
      return;
    }
    try {
      video.muted = isMuted;
      video.volume = clamp(volume, 0, 1);
    } catch {
      // Headless or restricted media runtimes may reject audio property assignments.
    }
  }, [isMuted, volume, currentSelectedTakeId, showCompletedVideo]);

  useEffect(() => {
    if (!isPlaying || !showCompletedVideo) {
      return;
    }
    let frameId = 0;
    const tick = () => {
      const video = videoRef.current;
      if (video) {
        setCurrentTime(video.currentTime);
      }
      frameId = window.requestAnimationFrame(tick);
    };
    frameId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(frameId);
    };
  }, [isPlaying, showCompletedVideo]);

  const seekSingleVideo = useCallback(
    (targetSeconds: number) => {
      const clamped = clamp(targetSeconds, 0, effectiveDuration);
      setCurrentTime(clamped);
      if (videoRef.current) {
        videoRef.current.currentTime = clamped;
      }
    },
    [effectiveDuration],
  );

  const toggleSinglePlayPause = useCallback(() => {
    const video = videoRef.current;
    if (!video || !showCompletedVideo) {
      return;
    }
    if (isPlaying) {
      safePauseVideo(video);
      setIsPlaying(false);
      return;
    }
    if (effectiveDuration > 0 && video.currentTime >= effectiveDuration - 0.05) {
      video.currentTime = 0;
      setCurrentTime(0);
    }
    safePlayVideo(video);
    setIsPlaying(true);
  }, [effectiveDuration, isPlaying, showCompletedVideo]);

  const stepSingleFrame = useCallback(
    (delta: -1 | 1) => {
      const video = videoRef.current;
      if (!video || !showCompletedVideo) {
        return;
      }
      safePauseVideo(video);
      setIsPlaying(false);
      const nextTime = video.currentTime + delta * (1 / effectiveFps);
      seekSingleVideo(nextTime);
    },
    [effectiveFps, seekSingleVideo, showCompletedVideo],
  );

  useImperativeHandle(
    ref,
    () => ({
      togglePlayPause: () => {
        if (isCompareActive && compareRef.current) {
          compareRef.current.togglePlayPause();
          return;
        }
        toggleSinglePlayPause();
      },
      stepFrame: (delta: -1 | 1) => {
        if (isCompareActive && compareRef.current) {
          compareRef.current.stepFrame(delta);
          return;
        }
        stepSingleFrame(delta);
      },
    }),
    [isCompareActive, stepSingleFrame, toggleSinglePlayPause],
  );

  const handleFileInputChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      if (file) {
        onUploadStartFrame(file);
      }
      event.target.value = "";
    },
    [onUploadStartFrame],
  );

  const handleEndFrameInputChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      if (file) {
        onUploadEndFrame?.(file);
      }
      event.target.value = "";
    },
    [onUploadEndFrame],
  );

  const handleDragOver = useCallback((event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
    setIsDragActive(true);
  }, []);

  const handleDragLeave = useCallback((event: DragEvent<HTMLDivElement>) => {
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
      return;
    }
    setIsDragActive(false);
  }, []);

  const handleDrop = useCallback(
    (event: DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      setIsDragActive(false);
      const file = event.dataTransfer.files?.[0];
      if (file && file.type.startsWith("image/")) {
        onUploadStartFrame(file);
      }
    },
    [onUploadStartFrame],
  );

  const activeJobTotalSteps = liveProgress?.totalSteps ?? 0;
  const activeJobCurrentStep = liveProgress?.step ?? 0;
  const activeJobPercent =
    activeJobTotalSteps > 0
      ? clamp(Math.round((activeJobCurrentStep / activeJobTotalSteps) * 100), 4, 100)
      : 12;

  const isHeroTake = Boolean(shot && selectedTake && shot.hero_take_id === selectedTake.id);
  const canCompare = completedTakes.length >= 2;
  const hasCropApplied = Boolean(shot?.params.crop_box);
  const monitorRatio = ASPECT_RATIO_NUMERIC[aspectRatio] ?? 16 / 9;

  const selectedAudioMode = selectedTake?.resolved_params?.["audio_mode"];
  const takeHasAudio = Boolean(
    selectedTake?.has_audio ||
      (typeof selectedAudioMode === "string" && selectedAudioMode !== "off") ||
      selectedTake?.resolved_params?.["has_audio"] === true,
  );
  const audioBadgeLabel = takeHasAudio
    ? selectedAudioMode === "ltx_native"
      ? "LTX AV"
      : selectedAudioMode === "mmaudio"
        ? "SFX"
        : "Audio"
    : "Silent";

  const handleToggleMute = useCallback(() => {
    setIsMuted((prevMuted) => {
      if (prevMuted && volume === 0) {
        setVolume(0.85);
      }
      return !prevMuted;
    });
  }, [volume]);

  const handleVolumeChange = useCallback((event: ChangeEvent<HTMLInputElement>) => {
    const nextVolume = clamp(Number.parseFloat(event.target.value), 0, 1);
    setVolume(nextVolume);
    if (nextVolume === 0) {
      setIsMuted(true);
    } else {
      setIsMuted(false);
    }
  }, []);

  return (
    <div
      className={[
        "flex min-h-[280px] flex-1 flex-col justify-between bg-[#08090C] lg:min-h-0 lg:overflow-y-auto",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        aria-label="Upload start frame image"
        onChange={handleFileInputChange}
        className="sr-only"
      />
      {onUploadEndFrame && (
        <input
          ref={endFrameInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          aria-label="Replace stage end frame image"
          onChange={handleEndFrameInputChange}
          className="sr-only"
        />
      )}

      {/* Slim, Quiet Top Stage HUD Bar */}
      <div className="relative z-20 flex shrink-0 flex-wrap items-center justify-between gap-2 px-4 py-2">
        <div className="flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-1">
          <h1 className="truncate text-[13px] font-medium tracking-[-0.01em] text-[#F2F4F8]">
            {shot ? shot.title : "Studio Stage"}
          </h1>
          {presetName && (
            <span className="inline-flex items-center gap-1.5 text-xs text-[#9CA3B2]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#E05A2B]" aria-hidden="true" />
              <span className="truncate">{presetName}</span>
            </span>
          )}
          <span className="font-mono-tabular text-[11px] text-[#9CA3B2]">{aspectRatio}</span>
          {hasCropApplied && (
            <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[#6FD9A1]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#3FB97C]" aria-hidden="true" />
              Cropped
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!isCompareActive && !isCropperActive && (
            <div
              role="group"
              aria-label="Framing guides"
              className="inline-flex items-center rounded-lg bg-[#111318] p-0.5 ring-1 ring-white/[0.07]"
            >
              {FRAMING_GUIDE_OPTIONS.map((option) => {
                const active = framingGuide === option.id;
                return (
                  <button
                    key={option.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() =>
                      setFramingGuide((current) =>
                        current === option.id && option.id !== "clean" ? "clean" : option.id,
                      )
                    }
                    className={[
                      "font-mono-tabular min-h-[44px] sm:min-h-[28px] rounded-md px-2 text-[11px] font-medium transition-colors",
                      active
                        ? "bg-[#20242E] text-[#F2F4F8] shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                        : "text-[#9CA3B2] hover:text-[#F2F4F8]",
                    ].join(" ")}
                  >
                    {option.label}
                  </button>
                );
              })}
            </div>
          )}

          {startFrameAsset && !isCompareActive && (
            <div className="flex flex-wrap items-center gap-1">
              <Button
                variant="ghost"
                size="sm"
                onClick={() => {
                  if (
                    effectiveViewMode === "start_frame" &&
                    !cropperOpen &&
                    selectedTake?.status === "completed" &&
                    Boolean(selectedTake.media_url)
                  ) {
                    setViewModeSafe("take");
                    return;
                  }
                  onCropperOpenChange(false);
                  setViewModeSafe("start_frame");
                }}
                className={
                  effectiveViewMode === "start_frame" && !cropperOpen
                    ? "rounded-lg bg-white/[0.08] text-[#ECEEF2] hover:bg-white/[0.12]"
                    : "rounded-lg text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2]"
                }
                leftIcon={<ImageIcon className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Start Frame
              </Button>

              {onGenerateStartFrame && (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={onGenerateStartFrame}
                  className="rounded-lg text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2]"
                  leftIcon={<Sparkles className="h-3.5 w-3.5" aria-hidden="true" />}
                >
                  Generate Start Frame
                </Button>
              )}

              <Button
                variant="ghost"
                size="sm"
                aria-pressed={cropperOpen}
                onClick={() => {
                  setViewModeSafe("start_frame");
                  onCropperOpenChange(!cropperOpen);
                }}
                className={
                  cropperOpen
                    ? "rounded-lg bg-[#E05A2B]/18 text-[#F59B7A] ring-1 ring-[#E05A2B]/40 hover:bg-[#E05A2B]/25"
                    : "rounded-lg text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2]"
                }
                leftIcon={<Crop className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Crop Frame
              </Button>

              <Button
                variant="ghost"
                size="sm"
                loading={uploadingStartFrame}
                onClick={() => fileInputRef.current?.click()}
                className="rounded-lg text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2]"
                leftIcon={<Upload className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Replace Frame
              </Button>
            </div>
          )}
        </div>
      </div>

      {/* Primary Cinema Monitor Canvas */}
      <div className="relative flex min-h-0 flex-1 flex-col px-4 pb-2.5">
        {isCompareActive && comparePair ? (
          <TakeCompareViewport
            ref={compareRef}
            takeA={comparePair.takeA}
            takeB={comparePair.takeB}
            availableTakes={completedTakes}
            mode={compareMode === "side_by_side" ? "side_by_side" : "wipe"}
            splitPosition={compareSplitPosition}
            onSplitPositionChange={onCompareSplitPositionChange}
            onModeChange={(nextMode) => onCompareModeChange(nextMode)}
            onSelectTakeB={onSelectCompareTakeB}
            onExit={() => onCompareModeChange("off")}
            takeLabels={takeLabels}
            fps={shot?.params.fps}
          />
        ) : isCropperActive && startFrameAsset ? (
          <StartFrameCropper
            imageUrl={startFrameAsset.media_url}
            imageAlt={shot ? `${shot.title} start frame` : "Shot start frame"}
            imageWidth={startFrameAsset.width}
            imageHeight={startFrameAsset.height}
            aspectRatio={aspectRatio}
            initialCropBox={shot?.params.crop_box ?? null}
            onAspectRatioChange={onAspectRatioChange}
            onApplyCrop={onApplyCrop}
            onResetCrop={onResetCrop}
            onClose={() => onCropperOpenChange(false)}
            saving={savingCrop}
          />
        ) : (
          <div className="flex min-h-0 flex-1 flex-col justify-between gap-2.5">
            {/* Open Obsidian Monitor Stage & Drag-Drop Intake */}
            <div
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              className={[
                "relative z-10 flex aspect-video min-h-[190px] w-full flex-1 items-center justify-center overflow-hidden rounded-xl transition-colors [container-type:size] lg:aspect-auto",
                isDragActive ? "bg-[#E05A2B]/[0.07] ring-1 ring-[#E05A2B]/60" : "",
              ]
                .filter(Boolean)
                .join(" ")}
            >
              {showWatchLiveFrame && livePreviewUrl ? (
                <div
                  className="relative flex items-center justify-center overflow-hidden rounded-xl bg-black shadow-[0_24px_64px_rgba(0,0,0,0.65)] ring-1 ring-white/[0.08]"
                  style={{
                    aspectRatio: String(monitorRatio),
                    width: `min(100cqw, calc(100cqh * ${monitorRatio}))`,
                    height: `min(100cqh, calc(100cqw / ${monitorRatio}))`,
                  }}
                >
                  <img
                    src={livePreviewUrl}
                    alt="Live sampling preview frame"
                    className="h-full w-full object-contain"
                  />
                  <ViewfinderOverlay mode={framingGuide} />
                  <div className="pointer-events-none absolute left-3 top-3 z-20 inline-flex items-center gap-1.5 rounded-full bg-black/75 px-2.5 py-1 text-[11px] font-medium text-[#F59B7A] ring-1 ring-[#E05A2B]/40 backdrop-blur-md">
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#E05A2B]" />
                    Live Preview
                  </div>
                </div>
              ) : showCompletedVideo && selectedTake?.media_url ? (
                <div
                  className="relative flex items-center justify-center overflow-hidden rounded-xl bg-black shadow-[0_24px_64px_rgba(0,0,0,0.65)] ring-1 ring-white/[0.08]"
                  style={{
                    aspectRatio: String(monitorRatio),
                    width: `min(100cqw, calc(100cqh * ${monitorRatio}))`,
                    height: `min(100cqh, calc(100cqw / ${monitorRatio}))`,
                  }}
                >
                  <video
                    key={selectedTake.id}
                    ref={videoRef}
                    playsInline
                    preload="auto"
                    src={selectedTake.media_url}
                    poster={selectedTake.thumbnail_url ?? undefined}
                    onClick={toggleSinglePlayPause}
                    onLoadedMetadata={() => {
                      const dur = videoRef.current?.duration ?? 0;
                      if (Number.isFinite(dur) && dur > 0) {
                        setMetadataDuration(dur);
                      }
                    }}
                    onTimeUpdate={() => {
                      if (videoRef.current) {
                        setCurrentTime(videoRef.current.currentTime);
                      }
                    }}
                    onEnded={() => setIsPlaying(false)}
                    className="h-full w-full cursor-pointer bg-black object-contain"
                  />
                  <ViewfinderOverlay mode={framingGuide} />
                </div>
              ) : startFrameAsset ? (
                <div
                  className="relative flex items-center justify-center overflow-hidden rounded-xl bg-black shadow-[0_24px_64px_rgba(0,0,0,0.65)] ring-1 ring-white/[0.08]"
                  style={{
                    aspectRatio: String(monitorRatio),
                    width: `min(100cqw, calc(100cqh * ${monitorRatio}))`,
                    height: `min(100cqh, calc(100cqw / ${monitorRatio}))`,
                  }}
                >
                  <img
                    src={startFrameAsset.media_url}
                    alt={shot ? `${shot.title} start frame` : "Shot start frame"}
                    className="h-full w-full object-contain"
                  />
                  <ViewfinderOverlay mode={framingGuide} />
                  {startFrameAsset.width && startFrameAsset.height && (
                    <span
                      className={[
                        "font-mono-tabular pointer-events-none absolute bottom-2.5 z-20 rounded-md bg-black/70 px-2 py-0.5 text-[11px] text-[#D7DCE6] ring-1 ring-white/[0.1] backdrop-blur-md",
                        showEndFramePip ? "left-2.5" : "right-2.5",
                      ].join(" ")}
                    >
                      {startFrameAsset.width} x {startFrameAsset.height}
                    </span>
                  )}
                </div>
              ) : (
                <div
                  className={[
                    "flex w-full max-w-lg flex-col items-center justify-center rounded-2xl border border-dashed px-7 py-10 text-center transition-colors",
                    isDragActive
                      ? "border-[#E05A2B] bg-[#E05A2B]/[0.08]"
                      : "border-white/[0.12] bg-[#111318]/70 hover:border-[#E05A2B]/50",
                  ].join(" ")}
                >
                  <div className="mb-4 flex items-center justify-center -space-x-2" aria-hidden="true">
                    <div className="flex h-11 w-11 items-center justify-center rounded-full bg-[#181B23] text-[#9AA0AE] ring-1 ring-white/[0.09]">
                      <Upload className="h-5 w-5" />
                    </div>
                    <div className="flex h-11 w-11 items-center justify-center rounded-full bg-[#1D212B] text-[#ECEEF2] ring-1 ring-white/[0.12]">
                      <ImageIcon className="h-5 w-5" />
                    </div>
                  </div>
                  <h2 className="text-[15px] font-medium tracking-[-0.01em] text-[#ECEEF2]">
                    Drop a start frame onto the stage
                  </h2>
                  <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-[#8C93A2]">
                    Upload a PNG, JPG, or WebP still frame or synthesize one locally to match your{" "}
                    {aspectRatio} frame lock.
                  </p>
                  <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
                    <Button
                      variant="primary"
                      size="md"
                      loading={uploadingStartFrame}
                      onClick={() => fileInputRef.current?.click()}
                      className="rounded-lg"
                      leftIcon={<Upload className="h-4 w-4" aria-hidden="true" />}
                    >
                      Upload Start Frame
                    </Button>
                    {onGenerateStartFrame && (
                      <Button
                        variant="secondary"
                        size="md"
                        onClick={onGenerateStartFrame}
                        className="rounded-lg border-white/[0.1] bg-[#191D26] hover:bg-[#222734]"
                        leftIcon={<Sparkles className="h-4 w-4" aria-hidden="true" />}
                      >
                        Generate Start Frame
                      </Button>
                    )}
                  </div>
                </div>
              )}

              {/* FLF2V End Frame B Picture-in-Picture Badge */}
              {showEndFramePip && endFrameUrl && (
                <div
                  data-testid="stage-flf2v-badge"
                  className={[
                    "absolute right-3 z-20 flex max-w-[calc(100%-1.5rem)] flex-col gap-1.5 rounded-xl border border-white/[0.12] bg-[#111318]/92 p-2 shadow-[0_14px_36px_rgba(0,0,0,0.72)] backdrop-blur-md",
                    runningTake ? "bottom-20" : "bottom-3",
                  ].join(" ")}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex min-w-0 items-center gap-1.5 text-[10px] font-semibold tracking-tight text-[#F2F4F8]">
                      <span
                        className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#E05A2B]"
                        aria-hidden="true"
                      />
                      <span className="truncate">
                        Frame A -&gt; Frame B (FLF2V)
                      </span>
                    </span>
                    {onClearEndFrame && (
                      <button
                        type="button"
                        onClick={onClearEndFrame}
                        aria-label="Remove end frame"
                        title="Remove end frame"
                        className="inline-flex min-h-[44px] sm:min-h-[24px] shrink-0 items-center gap-1 rounded-md border border-white/[0.08] bg-white/[0.04] px-1.5 text-[10px] font-medium text-[#C8CEDB] transition-colors hover:border-[#E04F5F]/45 hover:bg-[#E04F5F]/15 hover:text-[#F48C98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]"
                      >
                        <X className="h-3 w-3 shrink-0" aria-hidden="true" />
                        <span>Remove</span>
                      </button>
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    <div className="relative h-14 w-24 shrink-0 overflow-hidden rounded-lg bg-[#08090C] ring-1 ring-white/[0.1]">
                      <img
                        src={endFrameUrl}
                        alt={shot ? `${shot.title} end frame` : "Shot end frame"}
                        className="h-full w-full object-cover"
                      />
                      <span className="font-mono-tabular pointer-events-none absolute bottom-1 left-1 rounded bg-black/75 px-1 py-0.5 text-[9px] font-medium text-[#F2F4F8]">
                        Frame B
                      </span>
                    </div>

                    {onUploadEndFrame && (
                      <button
                        type="button"
                        onClick={() => endFrameInputRef.current?.click()}
                        aria-label="Replace end frame"
                        className="inline-flex min-h-[44px] sm:min-h-[30px] items-center justify-center gap-1 rounded-lg border border-white/[0.08] bg-[#171A21] px-2.5 text-[11px] font-medium text-[#D8DDE7] transition-colors hover:border-white/[0.16] hover:bg-[#20242E] hover:text-[#F2F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]"
                      >
                        <Upload className="h-3 w-3 shrink-0" aria-hidden="true" />
                        <span>Replace</span>
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Subtle Non-Blocking Live Render Progress Dock */}
              {runningTake && (
                <div
                  role="status"
                  aria-live="polite"
                  className="absolute inset-x-2 bottom-2 z-20 mx-auto max-w-3xl rounded-xl border border-white/[0.09] bg-[#111318]/92 px-3.5 py-2.5 shadow-[0_14px_40px_rgba(0,0,0,0.65)] backdrop-blur-md"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2.5">
                      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#F59B7A]">
                        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#E05A2B]" />
                        {liveProgress?.stage ?? formatTakeStatusLabel(runningTake.status)}
                      </span>
                      <span className="font-mono-tabular text-xs font-medium text-[#ECEEF2]">
                        {activeJobTotalSteps > 0
                          ? `Step ${activeJobCurrentStep} / ${activeJobTotalSteps}`
                          : "Preparing workflow"}
                      </span>
                      <span className="font-mono-tabular text-xs text-[#8A909E]">
                        ETA {formatEtaSeconds(liveProgress?.etaSec)}
                      </span>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      <Button
                        variant={effectiveWatchLive ? "primary" : "secondary"}
                        size="sm"
                        aria-pressed={effectiveWatchLive}
                        onClick={() => setWatchLiveSafe(!effectiveWatchLive)}
                        className="rounded-lg"
                        leftIcon={
                          effectiveWatchLive ? (
                            <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
                          ) : (
                            <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                          )
                        }
                      >
                        Watch Live
                      </Button>

                      {onCancelTake && (
                        <Button
                          variant="danger"
                          size="sm"
                          loading={cancellingTake}
                          onClick={() => onCancelTake(runningTake.id)}
                          className="rounded-lg"
                        >
                          Cancel
                        </Button>
                      )}
                    </div>
                  </div>
                  <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-white/[0.08]">
                    <div
                      className="h-full rounded-full bg-[#E05A2B] transition-all duration-200"
                      style={{ width: `${activeJobPercent}%` }}
                    />
                  </div>
                </div>
              )}
            </div>

            {/* Floating Sleek Dark-Room Transport & Action Dock */}
            {showCompletedVideo && selectedTake && (
              <div className="rounded-xl border border-white/[0.07] bg-[#111318]/95 px-3.5 py-2.5 shadow-[0_12px_32px_rgba(0,0,0,0.45)] backdrop-blur-md">
                <input
                  type="range"
                  aria-label="Take playback scrubber"
                  aria-valuetext={`${formatTimecode(currentTime)} of ${formatTimecode(effectiveDuration)}`}
                  min={0}
                  max={effectiveDuration}
                  step={Number((1 / effectiveFps).toFixed(4))}
                  value={clamp(currentTime, 0, effectiveDuration)}
                  onChange={(event) => seekSingleVideo(Number(event.target.value))}
                  className="h-1.5 w-full cursor-pointer rounded-full bg-white/[0.1] accent-[#E05A2B]"
                />

                <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                  {/* Playback Controls & Tabular Timecode */}
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={toggleSinglePlayPause}
                      aria-label={isPlaying ? "Pause take" : "Play take"}
                      title="Play / Pause (Space)"
                      className="rounded-lg border-white/[0.08] bg-[#1A1E27] hover:bg-[#232836]"
                      leftIcon={
                        isPlaying ? (
                          <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                        ) : (
                          <Play className="h-3.5 w-3.5" aria-hidden="true" />
                        )
                      }
                    >
                      {isPlaying ? "Pause" : "Play"}
                    </Button>

                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => stepSingleFrame(-1)}
                      aria-label="Step backward 1 frame"
                      title="Step backward 1 frame (Left)"
                      className="rounded-lg text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2]"
                      leftIcon={<SkipBack className="h-3.5 w-3.5" aria-hidden="true" />}
                    >
                      -1f
                    </Button>

                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => stepSingleFrame(1)}
                      aria-label="Step forward 1 frame"
                      title="Step forward 1 frame (Right)"
                      className="rounded-lg text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2]"
                      rightIcon={<SkipForward className="h-3.5 w-3.5" aria-hidden="true" />}
                    >
                      +1f
                    </Button>

                    <span className="font-mono-tabular px-1.5 text-xs text-[#ECEEF2]">
                      {formatTimecode(currentTime)} / {formatTimecode(effectiveDuration)}
                    </span>

                    <span
                      className="hidden h-3.5 w-px bg-white/[0.08] sm:inline-block"
                      aria-hidden="true"
                    />

                    {/* Synchronized Audio Controls */}
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        aria-pressed={isMuted}
                        aria-label={isMuted ? "Unmute take audio" : "Mute take audio"}
                        title={isMuted ? "Unmute take audio" : "Mute take audio"}
                        onClick={handleToggleMute}
                        className={[
                          "inline-flex min-h-[44px] min-w-[44px] sm:min-h-[30px] sm:min-w-[30px] items-center justify-center rounded-lg border transition-colors",
                          "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                          isMuted
                            ? "border-white/[0.08] bg-white/[0.06] text-[#9AA0AE] hover:text-[#ECEEF2]"
                            : "border-white/[0.08] bg-[#1A1E27] text-[#ECEEF2] hover:bg-[#232836]",
                        ].join(" ")}
                      >
                        {isMuted || volume === 0 ? (
                          <VolumeX className="h-3.5 w-3.5" aria-hidden="true" />
                        ) : (
                          <Volume2 className="h-3.5 w-3.5 text-[#E05A2B]" aria-hidden="true" />
                        )}
                      </button>

                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={volume}
                        aria-label="Take audio volume"
                        aria-valuetext={
                          isMuted ? "Muted" : `${Math.round(volume * 100)} percent`
                        }
                        onChange={handleVolumeChange}
                        className="min-h-[44px] sm:min-h-[28px] w-16 sm:w-20 cursor-pointer accent-[#E05A2B] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]"
                      />

                      <span
                        className={[
                          "font-mono-tabular inline-flex items-center rounded-md px-1.5 py-0.5 text-[10px] font-medium",
                          takeHasAudio
                            ? "bg-[#E05A2B]/15 text-[#F59B7A] ring-1 ring-[#E05A2B]/35"
                            : "bg-white/[0.04] text-[#8A909E] ring-1 ring-white/[0.06]",
                        ].join(" ")}
                      >
                        {audioBadgeLabel}
                      </span>
                    </div>

                    <span
                      className="hidden h-3.5 w-px bg-white/[0.08] sm:inline-block"
                      aria-hidden="true"
                    />

                    <span className="font-mono-tabular hidden text-[11px] text-[#8A909E] sm:inline">
                      Seed {selectedTake.seed}
                    </span>
                    <span className="font-mono-tabular hidden text-[11px] text-[#6E7585] lg:inline">
                      {formatDurationMs(selectedTake.render_duration_ms)} /{" "}
                      {TIER_LABELS[selectedTake.tier_profile] ?? selectedTake.tier_profile}
                    </span>
                  </div>

                  {/* A/B Compare, Hero Toggle, Extend Shot, and Export Pills */}
                  <div className="flex flex-wrap items-center gap-1.5">
                    {onExtendTake && (
                      <Button
                        variant="ghost"
                        size="sm"
                        loading={extendingTake}
                        aria-label="Continue from Last Frame (Extend Shot)"
                        title="Continue from Last Frame"
                        onClick={() => onExtendTake(selectedTake)}
                        className="rounded-lg bg-[#E05A2B]/15 text-[#F59B7A] ring-1 ring-[#E05A2B]/35 hover:bg-[#E05A2B]/24 hover:text-[#FFD6C6]"
                        leftIcon={<FastForward className="h-3.5 w-3.5" aria-hidden="true" />}
                      >
                        Extend Shot
                      </Button>
                    )}

                    <Button
                      variant="ghost"
                      size="sm"
                      disabled={!canCompare}
                      aria-label="Toggle A/B take comparison"
                      aria-pressed={false}
                      title={
                        canCompare
                          ? "Compare takes side-by-side or wipe split (C)"
                          : "Render at least 2 completed takes to compare"
                      }
                      onClick={() => onCompareModeChange("wipe")}
                      className="rounded-lg bg-white/[0.04] text-[#D1D6E0] hover:bg-white/[0.09] hover:text-[#ECEEF2]"
                      leftIcon={<SplitSquareHorizontal className="h-3.5 w-3.5" aria-hidden="true" />}
                    >
                      A/B
                    </Button>

                    {onToggleHero && (
                      <Button
                        variant="ghost"
                        size="sm"
                        aria-pressed={isHeroTake}
                        aria-label={isHeroTake ? "Hero take selected" : "Mark take as Hero"}
                        title="Mark Hero Take (H)"
                        onClick={() => onToggleHero(selectedTake)}
                        className={
                          isHeroTake
                            ? "rounded-lg bg-[#E2A93B]/15 text-[#F0C05E] ring-1 ring-[#E2A93B]/35 hover:bg-[#E2A93B]/22"
                            : "rounded-lg bg-white/[0.04] text-[#D1D6E0] hover:bg-white/[0.09] hover:text-[#ECEEF2]"
                        }
                        leftIcon={
                          <Star
                            className={[
                              "h-3.5 w-3.5",
                              isHeroTake ? "fill-[#E2A93B] text-[#E2A93B]" : "",
                            ].join(" ")}
                            aria-hidden="true"
                          />
                        }
                      >
                        Hero
                      </Button>
                    )}

                    {onExportTake && (
                      <>
                        <Button
                          variant="ghost"
                          size="sm"
                          loading={exportingFormat === "mp4"}
                          disabled={exportingFormat !== null && exportingFormat !== "mp4"}
                          onClick={() => onExportTake(selectedTake, "mp4")}
                          className="rounded-lg bg-white/[0.05] text-[#ECEEF2] hover:bg-white/[0.11]"
                          leftIcon={<Download className="h-3.5 w-3.5" aria-hidden="true" />}
                        >
                          Export MP4
                        </Button>

                        <Button
                          variant="ghost"
                          size="sm"
                          loading={exportingFormat === "png_sequence"}
                          disabled={exportingFormat !== null && exportingFormat !== "png_sequence"}
                          onClick={() => onExportTake(selectedTake, "png_sequence")}
                          className="rounded-lg bg-white/[0.04] text-[#C8CEDB] hover:bg-white/[0.1] hover:text-[#ECEEF2]"
                          leftIcon={<Images className="h-3.5 w-3.5" aria-hidden="true" />}
                        >
                          Export PNG Seq
                        </Button>
                      </>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
