import {
  FastForward,
  Loader2,
  RotateCcw,
  SplitSquareHorizontal,
  Star,
  Video,
  Volume2,
} from "lucide-react";
import { useMemo } from "react";
import type {
  AspectRatio,
  AudioMode,
  DurationSec,
  LensMm,
  QualityMode,
  SpeedCurve,
  Take,
} from "../../types/api";

export interface RestoredTakeSettings {
  seed: number;
  presetId: string | null;
  prompt: string | null;
  motionIntensity: number | null;
  lensMm: LensMm | null;
  speedCurve: SpeedCurve | null;
  qualityMode: QualityMode | null;
  durationSec: DurationSec | null;
  aspectRatio: AspectRatio | null;
  audioMode?: AudioMode | null;
  audioPrompt?: string | null;
  autoExtendCount?: number | null;
}

export interface TakeBinProps {
  takes: Take[];
  shotTitle?: string | null;
  selectedTakeId: string | null;
  heroTakeId: string | null;
  compareTakeBId?: string | null;
  compareActive?: boolean;
  onSelectTake: (take: Take) => void;
  onToggleHero: (take: Take) => void;
  onSetCompareB: (take: Take) => void;
  onRestoreSettings: (take: Take, settings: RestoredTakeSettings) => void;
  onExtendTake?: (take: Take) => void;
  extendingTakeId?: string | null;
  className?: string;
}

const VALID_LENSES: readonly LensMm[] = [24, 35, 50, 85];
const VALID_CURVES: readonly SpeedCurve[] = ["linear", "ease_in", "ease_out", "ease_in_out"];
const VALID_QUALITY_MODES: readonly QualityMode[] = ["fast_draft", "standard", "high"];
const VALID_DURATIONS: readonly DurationSec[] = [3, 5];
const VALID_ASPECT_RATIOS: readonly AspectRatio[] = ["16:9", "9:16", "1:1", "2.39:1"];
const VALID_AUDIO_MODES: readonly AudioMode[] = ["off", "mmaudio", "ltx_native"];

function isOneOf<T extends string | number>(value: unknown, allowed: readonly T[]): value is T {
  for (const item of allowed) {
    if (value === item) {
      return true;
    }
  }
  return false;
}

function readOptionalString(record: Record<string, unknown>, key: string): string | null {
  const val = record[key];
  return typeof val === "string" && val.trim().length > 0 ? val : null;
}

function readOptionalNumber(record: Record<string, unknown>, key: string): number | null {
  const val = record[key];
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function extractRestoredSettings(take: Take): RestoredTakeSettings {
  const rp = take.resolved_params;

  const rawPrompt =
    typeof rp["prompt"] === "string"
      ? rp["prompt"]
      : typeof rp["compiled_prompt"] === "string"
        ? rp["compiled_prompt"]
        : null;

  const rawIntensity =
    readOptionalNumber(rp, "requested_motion_intensity") ??
    readOptionalNumber(rp, "motion_intensity") ??
    readOptionalNumber(rp, "lora_strength");

  const rawLens = rp["lens_mm"];
  const rawCurve = rp["speed_curve"];
  const rawQuality = rp["quality_mode"];
  const rawDuration = rp["duration_sec"];
  const rawAspect = rp["aspect_ratio"];

  const settings: RestoredTakeSettings = {
    seed: take.seed,
    presetId: readOptionalString(rp, "preset_id"),
    prompt: rawPrompt,
    motionIntensity: rawIntensity,
    lensMm: isOneOf(rawLens, VALID_LENSES) ? rawLens : null,
    speedCurve: isOneOf(rawCurve, VALID_CURVES) ? rawCurve : null,
    qualityMode: isOneOf(rawQuality, VALID_QUALITY_MODES) ? rawQuality : null,
    durationSec: isOneOf(rawDuration, VALID_DURATIONS) ? rawDuration : null,
    aspectRatio: isOneOf(rawAspect, VALID_ASPECT_RATIOS) ? rawAspect : null,
  };

  const rawAudioMode = rp["audio_mode"];
  if (isOneOf(rawAudioMode, VALID_AUDIO_MODES)) {
    settings.audioMode = rawAudioMode;
  } else if (typeof rp["enable_audio"] === "boolean") {
    settings.audioMode = rp["enable_audio"]
      ? rp["engine_backend"] === "ltx_i2v"
        ? "ltx_native"
        : "mmaudio"
      : "off";
  }

  if (typeof rp["audio_prompt"] === "string") {
    settings.audioPrompt = rp["audio_prompt"];
  }

  const rawAutoExtend = readOptionalNumber(rp, "auto_extend_count");
  if (rawAutoExtend !== null && Number.isInteger(rawAutoExtend) && rawAutoExtend >= 0) {
    settings.autoExtendCount = rawAutoExtend;
  }

  return settings;
}

function getStatusDotClass(status: Take["status"]): string {
  switch (status) {
    case "completed":
      return "bg-[#3FB97C]";
    case "failed":
      return "bg-[#E04F5F]";
    case "running":
    case "postprocessing":
      return "bg-[#E05A2B] animate-pulse";
    case "queued":
    case "preparing":
      return "bg-[#E2A93B]";
    case "cancelled":
      return "bg-[#7A8191]";
  }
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

function formatQualityLabel(take: Take): string {
  const mode = take.resolved_params["quality_mode"];
  switch (mode) {
    case "fast_draft":
      return "Draft";
    case "standard":
      return "Standard";
    case "high":
      return "High";
    default:
      return "Draft";
  }
}

function formatDurationMs(durationMs: number | null | undefined): string {
  if (durationMs === null || durationMs === undefined || durationMs <= 0) {
    return "--";
  }
  return `${(durationMs / 1000).toFixed(1)}s`;
}

export function TakeBin({
  takes,
  shotTitle,
  selectedTakeId,
  heroTakeId,
  compareTakeBId = null,
  compareActive = false,
  onSelectTake,
  onToggleHero,
  onSetCompareB,
  onRestoreSettings,
  onExtendTake,
  extendingTakeId = null,
  className = "",
}: TakeBinProps) {
  const completedCount = useMemo(
    () => takes.filter((take) => take.status === "completed" && Boolean(take.media_url)).length,
    [takes],
  );

  return (
    <section
      aria-label="Take Bin"
      className={[
        "flex shrink-0 flex-col border-t border-white/[0.06] bg-[#0D0E12] px-4 py-3",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      {/* Slim Filmstrip Header */}
      <div className="mb-2.5 flex shrink-0 items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <h3 className="truncate text-[11px] font-semibold uppercase tracking-[0.08em] text-[#D7DCE6]">
            Take Bin
          </h3>
          <span className="font-mono-tabular rounded-full bg-white/[0.06] px-1.5 py-0.5 text-[10px] font-medium leading-none text-[#9AA0AE]">
            {takes.length}
          </span>
          {shotTitle && (
            <span className="hidden truncate text-[11px] text-[#707787] sm:inline">
              {shotTitle}
            </span>
          )}
        </div>

        <span className="font-mono-tabular hidden text-[10px] text-[#666D7D] lg:inline">
          1-9 Jump / H Hero / C Compare
        </span>
      </div>

      {/* Horizontal Cinema Filmstrip */}
      <div className="flex min-h-0 items-stretch gap-3 overflow-x-auto overflow-y-hidden pb-0.5">
        {takes.length === 0 ? (
          <div className="flex min-h-[60px] w-full items-center justify-center rounded-xl border border-dashed border-white/[0.08] bg-[#111318]/65 px-4 py-3 text-xs text-[#8A909E]">
            <span>
              No rendered takes for this shot yet. Upload a start frame and click Render Take.
            </span>
          </div>
        ) : (
          takes.map((take, index) => {
            const takeNumber = takes.length - index;
            const takeCode = `T${String(takeNumber).padStart(2, "0")}`;
            const isPrimary = take.id === selectedTakeId;
            const isHero = take.id === heroTakeId;
            const isCompareB = compareActive && take.id === compareTakeBId;
            const isCompleted = take.status === "completed" && Boolean(take.media_url);
            const canSetCompareB = isCompleted && completedCount >= 2 && !isPrimary;
            const qualityLabel = formatQualityLabel(take);
            const statusLabel = formatTakeStatusLabel(take.status);
            const rawAudioMode = take.resolved_params["audio_mode"];
            const hasAudio = Boolean(
              take.has_audio ||
                take.resolved_params["has_audio"] === true ||
                (typeof rawAudioMode === "string" && rawAudioMode !== "off"),
            );
            const audioBadgeText = rawAudioMode === "ltx_native" ? "AV" : "SFX";
            const isExtendingThisTake = extendingTakeId === take.id;

            return (
              <article
                key={take.id}
                aria-label={`Take ${takeCode}`}
                className={[
                  "group flex w-[252px] shrink-0 flex-col overflow-hidden rounded-xl border bg-[#151820] transition-all duration-150",
                  isPrimary
                    ? "border-[#E05A2B]/80 ring-1 ring-[#E05A2B] shadow-[0_10px_28px_rgba(0,0,0,0.45)]"
                    : isCompareB
                      ? "border-[#3FB97C]/70 ring-1 ring-[#3FB97C]/55"
                      : "border-white/[0.06] hover:border-white/[0.14] hover:bg-[#181C26]",
                ].join(" ")}
              >
                {/* 16:9 Cinema Thumbnail */}
                <button
                  type="button"
                  onClick={() => onSelectTake(take)}
                  aria-pressed={isPrimary}
                  aria-label={`Select ${takeCode} as primary take`}
                  className="relative aspect-video w-full overflow-hidden bg-[#08090C] text-left focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#E05A2B]"
                >
                  {take.thumbnail_url ? (
                    <img
                      src={take.thumbnail_url}
                      alt={`Take ${takeCode} poster`}
                      className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                    />
                  ) : take.media_url ? (
                    <video
                      muted
                      playsInline
                      preload="metadata"
                      src={take.media_url}
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center">
                      <Video className="h-5 w-5 text-[#5D6373]" aria-hidden="true" />
                    </div>
                  )}

                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/70 via-transparent to-black/30"
                  />

                  {/* Top-Left Floating Take Code & Status Dot */}
                  <div className="absolute left-2 top-2 flex items-center gap-1.5 rounded-md bg-black/70 px-1.5 py-0.5 backdrop-blur-md ring-1 ring-white/[0.1]">
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${getStatusDotClass(take.status)}`}
                      title={statusLabel}
                      aria-hidden="true"
                    />
                    <span className="font-mono-tabular text-[10px] font-semibold tracking-wide text-[#ECEEF2]">
                      {takeCode}
                    </span>
                  </div>

                  {/* Top-Right Floating Audio, Hero, and A|B Badges */}
                  <div className="absolute right-2 top-2 flex items-center gap-1">
                    {hasAudio && (
                      <span
                        aria-label="Take has synchronized audio"
                        title={
                          rawAudioMode === "ltx_native"
                            ? "LTX Native Audio+Video"
                            : "MMAudio Synchronized SFX"
                        }
                        className="font-mono-tabular inline-flex h-5 items-center gap-1 rounded-md bg-black/75 px-1.5 text-[10px] font-semibold text-[#F59B7A] ring-1 ring-[#E05A2B]/45 backdrop-blur-md"
                      >
                        <Volume2
                          className="h-2.5 w-2.5 shrink-0 text-[#E05A2B]"
                          aria-hidden="true"
                        />
                        <span>{audioBadgeText}</span>
                      </span>
                    )}
                    {isHero && (
                      <span
                        aria-hidden="true"
                        className="inline-flex h-5 items-center gap-0.5 rounded-md bg-black/70 px-1.5 text-[10px] font-semibold text-[#F0C05E] ring-1 ring-[#E2A93B]/45 backdrop-blur-md"
                      >
                        <Star className="h-2.5 w-2.5 fill-[#E2A93B] text-[#E2A93B]" />
                      </span>
                    )}
                    {compareActive && (isPrimary || isCompareB) && (
                      <span
                        className={[
                          "font-mono-tabular rounded-md px-1.5 py-0.5 text-[10px] font-semibold shadow-sm",
                          isPrimary
                            ? "bg-[#E05A2B] text-[#FFFFFF]"
                            : "bg-[#3FB97C] text-[#08090C]",
                        ].join(" ")}
                      >
                        {isPrimary ? "A" : "B"}
                      </span>
                    )}
                  </div>

                  {/* Bottom Subtle Status & Quality Telemetry */}
                  <div className="absolute inset-x-2 bottom-1.5 flex items-center justify-between gap-1">
                    <span className="text-[10px] font-medium text-white/80 drop-shadow-sm">
                      {take.status === "completed" ? qualityLabel : statusLabel}
                    </span>
                    <span className="font-mono-tabular text-[10px] text-white/75 drop-shadow-sm">
                      {formatDurationMs(take.render_duration_ms)}
                    </span>
                  </div>
                </button>

                {/* Sleek Compact Footer */}
                <div className="flex flex-col gap-1.5 px-2 py-2">
                  <div className="flex items-center justify-between gap-2 px-0.5">
                    <span className="font-mono-tabular truncate text-[11px] font-medium text-[#ECEEF2]">
                      Seed {take.seed}
                    </span>
                    <span className="font-mono-tabular shrink-0 text-[10px] text-[#7A8191]">
                      {formatDurationMs(take.render_duration_ms)}
                    </span>
                  </div>

                  <div className="flex items-center justify-between gap-1">
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        disabled={!isCompleted}
                        aria-pressed={isHero}
                        aria-label={
                          isHero ? `${takeCode} is Hero take` : `Mark ${takeCode} as Hero`
                        }
                        title="Toggle Hero Take (H)"
                        onClick={() => onToggleHero(take)}
                        className={[
                          "inline-flex min-h-[44px] sm:min-h-[28px] items-center gap-1 rounded-md px-1.5 text-[10px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:cursor-not-allowed disabled:opacity-35",
                          isHero
                            ? "bg-[#E2A93B]/18 text-[#F0C05E] ring-1 ring-[#E2A93B]/40"
                            : "bg-white/[0.04] text-[#9AA0AE] hover:bg-white/[0.1] hover:text-[#ECEEF2]",
                        ].join(" ")}
                      >
                        <Star
                          className={[
                            "h-3 w-3",
                            isHero ? "fill-[#E2A93B] text-[#E2A93B]" : "",
                          ].join(" ")}
                          aria-hidden="true"
                        />
                        <span>H</span>
                      </button>

                      <button
                        type="button"
                        disabled={!canSetCompareB}
                        aria-pressed={isCompareB}
                        aria-label={`Compare ${takeCode} as Take B`}
                        title={
                          canSetCompareB
                            ? "Set as Compare Take B (A|B)"
                            : isPrimary
                              ? "Already active as Take A"
                              : "Requires at least 2 completed takes"
                        }
                        onClick={() => onSetCompareB(take)}
                        className={[
                          "inline-flex min-h-[44px] sm:min-h-[28px] items-center gap-1 rounded-md px-1.5 text-[10px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:cursor-not-allowed disabled:opacity-35",
                          isCompareB
                            ? "bg-[#E05A2B]/20 text-[#F59B7A] ring-1 ring-[#E05A2B]/50"
                            : "bg-white/[0.04] text-[#9AA0AE] hover:bg-white/[0.1] hover:text-[#ECEEF2]",
                        ].join(" ")}
                      >
                        <SplitSquareHorizontal className="h-3 w-3" aria-hidden="true" />
                        <span>A|B</span>
                      </button>

                      <button
                        type="button"
                        disabled={!isCompleted || isExtendingThisTake}
                        aria-busy={isExtendingThisTake || undefined}
                        aria-label={`Continue from last frame of ${takeCode}`}
                        title="Continue from Last Frame"
                        onClick={() => onExtendTake?.(take)}
                        className="inline-flex min-h-[44px] sm:min-h-[28px] items-center gap-1 rounded-md bg-[#E05A2B]/14 px-1.5 text-[10px] font-medium whitespace-nowrap text-[#F59B7A] ring-1 ring-[#E05A2B]/30 transition-colors hover:bg-[#E05A2B]/24 hover:text-[#FFD6C6] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:cursor-not-allowed disabled:opacity-35"
                      >
                        {isExtendingThisTake ? (
                          <Loader2
                            className="h-3 w-3 shrink-0 animate-spin"
                            aria-hidden="true"
                          />
                        ) : (
                          <FastForward className="h-3 w-3 shrink-0" aria-hidden="true" />
                        )}
                        <span>Extend</span>
                      </button>
                    </div>

                    <button
                      type="button"
                      onClick={() => onRestoreSettings(take, extractRestoredSettings(take))}
                      aria-label={`Restore settings from ${takeCode}`}
                      title={`Restore settings from ${takeCode}`}
                      className="inline-flex min-h-[44px] sm:min-h-[28px] items-center gap-1 rounded-md bg-white/[0.04] px-1.5 text-[10px] font-medium whitespace-nowrap text-[#C8CEDB] transition-colors hover:bg-white/[0.1] hover:text-[#ECEEF2] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]"
                    >
                      <RotateCcw className="h-3 w-3 shrink-0 text-[#8A909E]" aria-hidden="true" />
                      <span>Restore</span>
                    </button>
                  </div>
                </div>
              </article>
            );
          })
        )}
      </div>
    </section>
  );
}
