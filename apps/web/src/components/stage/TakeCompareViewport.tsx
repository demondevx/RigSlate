import {
  Columns2,
  MoveHorizontal,
  Pause,
  Play,
  SkipBack,
  SkipForward,
  SplitSquareHorizontal,
  X,
} from "lucide-react";
import {
  type PointerEvent,
  type Ref,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";
import type { HardwareTierId, Take } from "../../types/api";
import { Button } from "../ui/Button";

export type CompareViewMode = "wipe" | "side_by_side";

export interface TakeCompareViewportHandle {
  togglePlayPause: () => void;
  stepFrame: (delta: -1 | 1) => void;
}

export interface TakeCompareViewportProps {
  takeA: Take;
  takeB: Take;
  availableTakes?: Take[];
  mode: CompareViewMode;
  splitPosition?: number;
  onSplitPositionChange?: (position: number) => void;
  onModeChange: (mode: CompareViewMode) => void;
  onSelectTakeB?: (takeId: string) => void;
  onExit: () => void;
  takeLabels?: Record<string, string>;
  fps?: number;
  ref?: Ref<TakeCompareViewportHandle>;
  className?: string;
}

const SHORT_TIER_LABELS: Record<HardwareTierId, string> = {
  tier_low_8g: "8G 480p",
  tier_mid_12g: "12G 480p",
  tier_std_16g: "16G 720p",
  tier_pro_24g: "24G 720p+",
};

const MIN_SPLIT = 5;
const MAX_SPLIT = 95;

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

function readNumericParam(take: Take, key: string, fallback: number): number {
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

export function TakeCompareViewport({
  takeA,
  takeB,
  availableTakes,
  mode,
  splitPosition,
  onSplitPositionChange,
  onModeChange,
  onSelectTakeB,
  onExit,
  takeLabels,
  fps,
  ref,
  className = "",
}: TakeCompareViewportProps) {
  const [internalSplit, setInternalSplit] = useState<number>(50);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [metadataDuration, setMetadataDuration] = useState<number>(0);
  const [isDraggingSplit, setIsDraggingSplit] = useState<boolean>(false);

  const wipeStageRef = useRef<HTMLDivElement | null>(null);
  const videoARef = useRef<HTMLVideoElement | null>(null);
  const videoBRef = useRef<HTMLVideoElement | null>(null);
  const activePointerIdRef = useRef<number | null>(null);
  const lastTimeRef = useRef<number>(0);

  const effectiveSplit = clamp(
    splitPosition !== undefined ? splitPosition : internalSplit,
    MIN_SPLIT,
    MAX_SPLIT,
  );

  const effectiveFps = useMemo(() => {
    if (fps !== undefined && Number.isFinite(fps) && fps > 0) {
      return fps;
    }
    return readNumericParam(takeA, "fps", 16);
  }, [fps, takeA]);

  const fallbackDuration = useMemo(
    () =>
      Math.max(
        readNumericParam(takeA, "duration_sec", 5),
        readNumericParam(takeB, "duration_sec", 5),
      ),
    [takeA, takeB],
  );

  const effectiveDuration = metadataDuration > 0 ? metadataDuration : fallbackDuration;

  const selectableTakes = useMemo(() => {
    const source = availableTakes ?? [takeA, takeB];
    const completed = source.filter(
      (take) => take.status === "completed" && Boolean(take.media_url) && take.id !== takeA.id,
    );
    if (!completed.some((take) => take.id === takeB.id)) {
      completed.unshift(takeB);
    }
    return completed;
  }, [availableTakes, takeA, takeB]);

  const updateSplit = useCallback(
    (nextPosition: number) => {
      const clamped = clamp(Math.round(nextPosition), MIN_SPLIT, MAX_SPLIT);
      if (splitPosition === undefined) {
        setInternalSplit(clamped);
      }
      onSplitPositionChange?.(clamped);
    },
    [onSplitPositionChange, splitPosition],
  );

  const syncSeek = useCallback(
    (targetSeconds: number) => {
      const clamped = clamp(targetSeconds, 0, effectiveDuration);
      lastTimeRef.current = clamped;
      setCurrentTime(clamped);

      const videoA = videoARef.current;
      const videoB = videoBRef.current;
      if (videoA) {
        videoA.currentTime = clamped;
      }
      if (videoB) {
        videoB.currentTime = clamped;
      }
    },
    [effectiveDuration],
  );

  const togglePlayPause = useCallback(() => {
    const videoA = videoARef.current;
    const videoB = videoBRef.current;
    if (!videoA && !videoB) {
      return;
    }

    if (isPlaying) {
      safePauseVideo(videoA);
      safePauseVideo(videoB);
      setIsPlaying(false);
      return;
    }

    let startAt = lastTimeRef.current;
    if (effectiveDuration > 0 && startAt >= effectiveDuration - 0.05) {
      startAt = 0;
    }
    if (videoA) {
      videoA.currentTime = startAt;
    }
    if (videoB) {
      videoB.currentTime = startAt;
    }
    lastTimeRef.current = startAt;
    setCurrentTime(startAt);
    safePlayVideo(videoA);
    safePlayVideo(videoB);
    setIsPlaying(true);
  }, [effectiveDuration, isPlaying]);

  const stepFrame = useCallback(
    (delta: -1 | 1) => {
      safePauseVideo(videoARef.current);
      safePauseVideo(videoBRef.current);
      setIsPlaying(false);

      const frameDuration = 1 / effectiveFps;
      const baseTime = videoARef.current?.currentTime ?? lastTimeRef.current;
      syncSeek(baseTime + delta * frameDuration);
    },
    [effectiveFps, syncSeek],
  );

  useImperativeHandle(
    ref,
    () => ({
      togglePlayPause,
      stepFrame,
    }),
    [stepFrame, togglePlayPause],
  );

  // Pause both video tracks on unmount or mode/take switches to avoid leaked playback.
  useEffect(() => {
    const videoA = videoARef.current;
    const videoB = videoBRef.current;
    const restoreTime = clamp(lastTimeRef.current, 0, fallbackDuration);
    if (videoA && Number.isFinite(restoreTime)) {
      videoA.currentTime = restoreTime;
    }
    if (videoB && Number.isFinite(restoreTime)) {
      videoB.currentTime = restoreTime;
    }
    return () => {
      safePauseVideo(videoA);
      safePauseVideo(videoB);
    };
  }, [mode, takeA.id, takeB.id, fallbackDuration]);

  // Keep scrubber smooth and re-align Take B if media playback clocks drift apart.
  useEffect(() => {
    if (!isPlaying) {
      return;
    }
    let frameId = 0;
    const tick = () => {
      const videoA = videoARef.current;
      const videoB = videoBRef.current;
      if (videoA) {
        const tA = videoA.currentTime;
        lastTimeRef.current = tA;
        setCurrentTime(tA);
        if (videoB && Math.abs(videoB.currentTime - tA) > 0.12) {
          videoB.currentTime = tA;
        }
      }
      frameId = window.requestAnimationFrame(tick);
    };
    frameId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(frameId);
    };
  }, [isPlaying]);

  const handleMetadataLoaded = useCallback(() => {
    const durA = videoARef.current?.duration ?? 0;
    const durB = videoBRef.current?.duration ?? 0;
    const resolvedA = Number.isFinite(durA) && durA > 0 ? durA : 0;
    const resolvedB = Number.isFinite(durB) && durB > 0 ? durB : 0;
    const maxDur = Math.max(resolvedA, resolvedB);
    if (maxDur > 0) {
      setMetadataDuration(maxDur);
    }
  }, []);

  const handlePrimaryTimeUpdate = useCallback(() => {
    const videoA = videoARef.current;
    const videoB = videoBRef.current;
    if (!videoA) {
      return;
    }
    const nextTime = videoA.currentTime;
    lastTimeRef.current = nextTime;
    setCurrentTime(nextTime);
    if (videoB && Math.abs(videoB.currentTime - nextTime) > 0.15) {
      videoB.currentTime = nextTime;
    }
  }, []);

  const handlePlaybackEnded = useCallback(() => {
    safePauseVideo(videoARef.current);
    safePauseVideo(videoBRef.current);
    setIsPlaying(false);
  }, []);

  const updateSplitFromClientX = useCallback(
    (clientX: number) => {
      const stage = wipeStageRef.current;
      if (!stage) {
        return;
      }
      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0) {
        return;
      }
      const ratioPct = ((clientX - rect.left) / rect.width) * 100;
      updateSplit(ratioPct);
    },
    [updateSplit],
  );

  const handleDividerPointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      event.preventDefault();
      activePointerIdRef.current = event.pointerId;
      if (typeof event.currentTarget.setPointerCapture === "function") {
        event.currentTarget.setPointerCapture(event.pointerId);
      }
      setIsDraggingSplit(true);
      updateSplitFromClientX(event.clientX);
    },
    [updateSplitFromClientX],
  );

  const handleDividerPointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (activePointerIdRef.current !== event.pointerId) {
        return;
      }
      updateSplitFromClientX(event.clientX);
    },
    [updateSplitFromClientX],
  );

  const handleDividerPointerUp = useCallback((event: PointerEvent<HTMLDivElement>) => {
    if (activePointerIdRef.current !== event.pointerId) {
      return;
    }
    if (
      typeof event.currentTarget.hasPointerCapture === "function" &&
      event.currentTarget.hasPointerCapture(event.pointerId)
    ) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    activePointerIdRef.current = null;
    setIsDraggingSplit(false);
  }, []);

  const takeALabel = takeLabels?.[takeA.id];
  const takeBLabel = takeLabels?.[takeB.id];
  const takeATier = SHORT_TIER_LABELS[takeA.tier_profile] ?? takeA.tier_profile;
  const takeBTier = SHORT_TIER_LABELS[takeB.tier_profile] ?? takeB.tier_profile;

  return (
    <div
      role="region"
      aria-label="Synchronized A/B take comparison"
      className={[
        "flex h-full min-h-0 w-full flex-col justify-between gap-2.5 bg-[#08090C]",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      {/* Comparison Monitor Stage */}
      {mode === "wipe" ? (
        <div className="flex min-h-[220px] flex-1 flex-col gap-2.5">
          <div
            ref={wipeStageRef}
            className="relative flex min-h-[220px] flex-1 items-center justify-center overflow-hidden rounded-xl bg-black shadow-[0_24px_64px_rgba(0,0,0,0.65)] ring-1 ring-white/[0.08] select-none"
          >
            {/* Bottom layer: Take B (visible on right of wipe divider) */}
            <video
              key={`wipe-b-${takeB.id}`}
              ref={videoBRef}
              playsInline
              muted
              preload="auto"
              src={takeB.media_url ?? undefined}
              poster={takeB.thumbnail_url ?? undefined}
              onLoadedMetadata={handleMetadataLoaded}
              className="absolute inset-0 h-full w-full object-contain"
            />

            {/* Top layer: Take A (clipped to left of wipe divider at identical dimensions) */}
            <video
              key={`wipe-a-${takeA.id}`}
              ref={videoARef}
              playsInline
              preload="auto"
              src={takeA.media_url ?? undefined}
              poster={takeA.thumbnail_url ?? undefined}
              onLoadedMetadata={handleMetadataLoaded}
              onTimeUpdate={handlePrimaryTimeUpdate}
              onEnded={handlePlaybackEnded}
              className="absolute inset-0 h-full w-full object-contain"
              style={{ clipPath: `inset(0 ${100 - effectiveSplit}% 0 0)` }}
            />

            {/* Take A Floating Telemetry Pill */}
            <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-1.5 rounded-lg bg-[#0A0C10]/80 px-2.5 py-1 text-[11px] ring-1 ring-[#E05A2B]/50 backdrop-blur-md">
              <span className="font-semibold text-[#F59B7A]">
                {takeALabel ? `Take A (${takeALabel})` : "Take A"}
              </span>
              <span className="font-mono-tabular text-[#ECEEF2]">Seed {takeA.seed}</span>
              <span className="font-mono-tabular text-[#8A909E]">{takeATier}</span>
            </div>

            {/* Take B Floating Telemetry Pill */}
            <div className="pointer-events-none absolute right-3 top-3 flex items-center gap-1.5 rounded-lg bg-[#0A0C10]/80 px-2.5 py-1 text-[11px] ring-1 ring-white/[0.12] backdrop-blur-md">
              <span className="font-semibold text-[#ECEEF2]">
                {takeBLabel ? `Take B (${takeBLabel})` : "Take B"}
              </span>
              <span className="font-mono-tabular text-[#ECEEF2]">Seed {takeB.seed}</span>
              <span className="font-mono-tabular text-[#8A909E]">{takeBTier}</span>
            </div>

            {/* Refined Draggable A/B Wipe Handle */}
            <div
              role="presentation"
              onPointerDown={handleDividerPointerDown}
              onPointerMove={handleDividerPointerMove}
              onPointerUp={handleDividerPointerUp}
              onPointerCancel={handleDividerPointerUp}
              className={[
                "absolute inset-y-0 z-10 flex w-9 -translate-x-1/2 items-center justify-center touch-none",
                isDraggingSplit ? "cursor-grabbing" : "cursor-ew-resize",
              ].join(" ")}
              style={{ left: `${effectiveSplit}%` }}
            >
              <div className="h-full w-[1.5px] bg-[#E05A2B] shadow-[0_0_12px_rgba(224,90,43,0.65)]" />
              <div
                className={[
                  "absolute flex h-9 w-9 items-center justify-center rounded-full ring-2 ring-[#E05A2B] shadow-[0_6px_22px_rgba(0,0,0,0.7)] transition-transform duration-100",
                  isDraggingSplit
                    ? "scale-105 bg-[#E05A2B] text-[#FFFFFF]"
                    : "bg-[#111318]/92 text-[#ECEEF2] backdrop-blur-md",
                ].join(" ")}
              >
                <MoveHorizontal className="h-4 w-4" aria-hidden="true" />
              </div>
            </div>
          </div>

          {/* Accessible Wipe Position Slider (5%..95%) */}
          <div className="flex items-center gap-3 rounded-xl border border-white/[0.06] bg-[#111318]/90 px-3.5 py-1.5 backdrop-blur-md">
            <span className="shrink-0 text-[11px] font-medium text-[#8A909E]">Wipe Split</span>
            <input
              type="range"
              aria-label="A/B wipe split position"
              aria-valuetext={`${effectiveSplit}%`}
              min={MIN_SPLIT}
              max={MAX_SPLIT}
              step={1}
              value={effectiveSplit}
              onChange={(event) => updateSplit(Number(event.target.value))}
              className="h-1.5 w-full cursor-pointer rounded-full bg-white/[0.1] accent-[#E05A2B]"
            />
            <span className="font-mono-tabular w-9 shrink-0 text-right text-[11px] text-[#ECEEF2]">
              {effectiveSplit}%
            </span>
          </div>
        </div>
      ) : (
        <div className="grid min-h-[220px] flex-1 grid-cols-1 gap-3 md:grid-cols-2">
          {/* Side-by-Side Pane A */}
          <div className="relative flex min-h-[180px] items-center justify-center overflow-hidden rounded-xl bg-black shadow-[0_20px_48px_rgba(0,0,0,0.55)] ring-1 ring-[#E05A2B]/45">
            <video
              key={`sbs-a-${takeA.id}`}
              ref={videoARef}
              playsInline
              preload="auto"
              src={takeA.media_url ?? undefined}
              poster={takeA.thumbnail_url ?? undefined}
              onLoadedMetadata={handleMetadataLoaded}
              onTimeUpdate={handlePrimaryTimeUpdate}
              onEnded={handlePlaybackEnded}
              className="h-full max-h-[50vh] w-full object-contain"
            />
            <div className="pointer-events-none absolute left-2.5 top-2.5 flex items-center gap-1.5 rounded-lg bg-[#0A0C10]/80 px-2.5 py-1 text-[11px] ring-1 ring-[#E05A2B]/50 backdrop-blur-md">
              <span className="font-semibold text-[#F59B7A]">
                {takeALabel ? `Take A (${takeALabel})` : "Take A"}
              </span>
              <span className="font-mono-tabular text-[#ECEEF2]">Seed {takeA.seed}</span>
              <span className="font-mono-tabular text-[#8A909E]">{takeATier}</span>
            </div>
          </div>

          {/* Side-by-Side Pane B */}
          <div className="relative flex min-h-[180px] items-center justify-center overflow-hidden rounded-xl bg-black shadow-[0_20px_48px_rgba(0,0,0,0.55)] ring-1 ring-white/[0.08]">
            <video
              key={`sbs-b-${takeB.id}`}
              ref={videoBRef}
              playsInline
              muted
              preload="auto"
              src={takeB.media_url ?? undefined}
              poster={takeB.thumbnail_url ?? undefined}
              onLoadedMetadata={handleMetadataLoaded}
              className="h-full max-h-[50vh] w-full object-contain"
            />
            <div className="pointer-events-none absolute left-2.5 top-2.5 flex items-center gap-1.5 rounded-lg bg-[#0A0C10]/80 px-2.5 py-1 text-[11px] ring-1 ring-white/[0.12] backdrop-blur-md">
              <span className="font-semibold text-[#ECEEF2]">
                {takeBLabel ? `Take B (${takeBLabel})` : "Take B"}
              </span>
              <span className="font-mono-tabular text-[#ECEEF2]">Seed {takeB.seed}</span>
              <span className="font-mono-tabular text-[#8A909E]">{takeBTier}</span>
            </div>
          </div>
        </div>
      )}

      {/* Floating Translucent Synchronized Transport Dock */}
      <div className="rounded-xl border border-white/[0.07] bg-[#111318]/95 px-3.5 py-2.5 shadow-[0_12px_32px_rgba(0,0,0,0.45)] backdrop-blur-md">
        <input
          type="range"
          aria-label="Synchronized A/B playback scrubber"
          aria-valuetext={`${formatTimecode(currentTime)} of ${formatTimecode(effectiveDuration)}`}
          min={0}
          max={effectiveDuration}
          step={Number((1 / effectiveFps).toFixed(4))}
          value={clamp(currentTime, 0, effectiveDuration)}
          onChange={(event) => syncSeek(Number(event.target.value))}
          className="h-1.5 w-full cursor-pointer rounded-full bg-white/[0.1] accent-[#E05A2B]"
        />

        <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
          {/* Transport Playback & Frame Step Controls */}
          <div className="flex flex-wrap items-center gap-1.5">
            <Button
              variant="secondary"
              size="sm"
              onClick={togglePlayPause}
              aria-label={isPlaying ? "Pause comparison playback" : "Play comparison playback"}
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
              onClick={() => stepFrame(-1)}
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
              onClick={() => stepFrame(1)}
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
          </div>

          {/* Recessed Segmented Mode Switch, Native Take B Selector & Exit A/B */}
          <div className="flex flex-wrap items-center gap-2">
            <div
              role="group"
              aria-label="Comparison layout mode"
              className="inline-flex rounded-lg bg-[#0A0B0F] p-0.5 ring-1 ring-white/[0.07]"
            >
              <button
                type="button"
                aria-pressed={mode === "wipe"}
                onClick={() => onModeChange("wipe")}
                className={[
                  "inline-flex min-h-[44px] sm:min-h-[30px] items-center gap-1.5 rounded-md px-2.5 text-[11px] font-medium transition-colors",
                  mode === "wipe"
                    ? "bg-[#1E222B] text-[#ECEEF2] ring-1 ring-[#E05A2B]/55 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                    : "text-[#8A909E] hover:text-[#ECEEF2]",
                ].join(" ")}
              >
                <SplitSquareHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Wipe Split</span>
              </button>
              <button
                type="button"
                aria-pressed={mode === "side_by_side"}
                onClick={() => onModeChange("side_by_side")}
                className={[
                  "inline-flex min-h-[44px] sm:min-h-[30px] items-center gap-1.5 rounded-md px-2.5 text-[11px] font-medium transition-colors",
                  mode === "side_by_side"
                    ? "bg-[#1E222B] text-[#ECEEF2] ring-1 ring-[#E05A2B]/55 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                    : "text-[#8A909E] hover:text-[#ECEEF2]",
                ].join(" ")}
              >
                <Columns2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Side-by-Side</span>
              </button>
            </div>

            {onSelectTakeB && selectableTakes.length > 0 && (
              <select
                aria-label="Select Take B"
                value={takeB.id}
                onChange={(event) => onSelectTakeB(event.target.value)}
                className="font-mono-tabular min-h-[44px] sm:min-h-[34px] rounded-lg border border-white/[0.1] bg-[#181B22] px-2.5 py-1 text-xs text-[#ECEEF2] transition-colors hover:border-white/[0.2]"
              >
                {selectableTakes.map((candidate) => {
                  const label = takeLabels?.[candidate.id];
                  return (
                    <option
                      key={candidate.id}
                      value={candidate.id}
                      className="bg-[#111318] text-[#ECEEF2]"
                    >
                      {label ? `B: ${label} (Seed ${candidate.seed})` : `B: Seed ${candidate.seed}`}
                    </option>
                  );
                })}
              </select>
            )}

            <Button
              variant="secondary"
              size="sm"
              onClick={onExit}
              className="rounded-lg border-white/[0.08] bg-[#1A1E27] hover:bg-[#232836]"
              leftIcon={<X className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Exit A/B
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
