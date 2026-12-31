import {
  Activity,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Layers,
  Loader2,
  X,
} from "lucide-react";
import { useEffect, useId, useState } from "react";
import type { LiveTakeProgress } from "../../stores/studioStore";
import type { HardwareTierId, Take } from "../../types/api";

export interface RenderQueueBarProps {
  activeTake: Take | null;
  pendingTakes: readonly Take[];
  liveProgress?: LiveTakeProgress | null;
  wsConnected?: boolean;
  engineId?: string;
  shotTitleById?: Readonly<Record<string, string>>;
  takeNumberById?: Readonly<Record<string, number>>;
  elapsedSecondsOverride?: number | null;
  onCancelTake: (takeId: string) => void;
  cancellingTakeId?: string | null;
  isCancelling?: boolean;
  defaultDrawerOpen?: boolean;
  className?: string;
}

const TIER_LABELS: Record<HardwareTierId, string> = {
  tier_low_8g: "Low-VRAM 8 GB (480p)",
  tier_mid_12g: "Mid 12 GB (480p)",
  tier_std_16g: "Standard 16 GB (720p)",
  tier_pro_24g: "Pro 24 GB+ (720p+)",
};

type PillTone = "neutral" | "ready" | "warn" | "error" | "accent";

const PILL_TONE_CLASSES: Record<PillTone, string> = {
  neutral: "border-white/[0.08] bg-white/[0.04] text-[#C8CEDB]",
  ready: "border-[#3FB97C]/30 bg-[#3FB97C]/12 text-[#6FD9A1]",
  warn: "border-[#E2A93B]/30 bg-[#E2A93B]/12 text-[#F0C05E]",
  error: "border-[#E04F5F]/35 bg-[#E04F5F]/14 text-[#F799A4]",
  accent: "border-[#E05A2B]/35 bg-[#E05A2B]/14 text-[#F59B7A]",
};

const PILL_DOT_CLASSES: Record<PillTone, string> = {
  neutral: "bg-[#9CA3B2]",
  ready: "bg-[#3FB97C]",
  warn: "bg-[#E2A93B]",
  error: "bg-[#E04F5F]",
  accent: "bg-[#E05A2B]",
};

function formatClockDuration(totalSeconds: number): string {
  const safeSeconds = Math.max(0, Math.round(totalSeconds));
  const hours = Math.floor(safeSeconds / 3600);
  const minutes = Math.floor((safeSeconds % 3600) / 60);
  const seconds = safeSeconds % 60;
  const mm = String(minutes).padStart(2, "0");
  const ss = String(seconds).padStart(2, "0");
  if (hours > 0) {
    return `${String(hours).padStart(2, "0")}:${mm}:${ss}`;
  }
  return `${mm}:${ss}`;
}

function parseTimestampMs(isoValue: string | null | undefined): number | null {
  if (!isoValue) {
    return null;
  }
  const parsed = Date.parse(isoValue);
  return Number.isFinite(parsed) ? parsed : null;
}

function getStatusTone(status: Take["status"]): PillTone {
  switch (status) {
    case "completed":
      return "ready";
    case "failed":
      return "error";
    case "running":
    case "postprocessing":
      return "accent";
    case "queued":
    case "preparing":
      return "warn";
    case "cancelled":
      return "neutral";
  }
}

function getStatusLabel(status: Take["status"]): string {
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

function getActiveVerb(status: Take["status"], stage: string | undefined): string {
  if (status === "postprocessing" || stage === "postprocessing" || stage === "encoding") {
    return "Encoding";
  }
  if (status === "preparing" || stage === "preparing" || stage === "loading_model") {
    return "Preparing";
  }
  if (status === "queued") {
    return "Queued";
  }
  return "Rendering";
}

function resolveShotTitle(
  shotId: string,
  shotTitleById?: Readonly<Record<string, string>>,
): string {
  const mapped = shotTitleById?.[shotId]?.trim();
  if (mapped && mapped.length > 0) {
    return mapped;
  }
  return `Shot ${shotId.slice(0, 6)}`;
}

function resolveTakeLabel(
  takeId: string,
  takeNumberById?: Readonly<Record<string, number>>,
): string {
  const takeNumber = takeNumberById?.[takeId];
  if (typeof takeNumber === "number" && Number.isFinite(takeNumber) && takeNumber > 0) {
    return `Take ${takeNumber}`;
  }
  return "Take";
}

function resolveTotalSteps(
  take: Take,
  liveProgress?: LiveTakeProgress | null,
): number {
  if (liveProgress && Number.isFinite(liveProgress.totalSteps) && liveProgress.totalSteps > 0) {
    return Math.round(liveProgress.totalSteps);
  }
  const paramSteps = take.resolved_params["steps"];
  if (typeof paramSteps === "number" && Number.isFinite(paramSteps) && paramSteps > 0) {
    return Math.round(paramSteps);
  }
  return 0;
}

function computeProgressPercent(
  status: Take["status"],
  step: number,
  totalSteps: number,
): number {
  if (status === "postprocessing") {
    return 95;
  }
  if (totalSteps > 0) {
    return Math.max(0, Math.min(100, Math.round((step / totalSteps) * 100)));
  }
  if (status === "preparing") {
    return 8;
  }
  if (status === "queued") {
    return 4;
  }
  return 12;
}

function buildActiveSummaryText(params: {
  take: Take;
  shotTitle: string;
  takeLabel: string;
  liveProgress?: LiveTakeProgress | null;
  elapsedSeconds: number;
}): string {
  const { take, shotTitle, takeLabel, liveProgress, elapsedSeconds } = params;
  const verb = getActiveVerb(take.status, liveProgress?.stage);
  const totalSteps = resolveTotalSteps(take, liveProgress);
  const currentStep =
    liveProgress && Number.isFinite(liveProgress.step)
      ? Math.max(0, Math.round(liveProgress.step))
      : 0;

  const stepSegment =
    totalSteps > 0
      ? `Step ${currentStep}/${totalSteps}`
      : getStatusLabel(take.status);

  const etaSec = liveProgress?.etaSec;
  const hasEta = typeof etaSec === "number" && Number.isFinite(etaSec) && etaSec >= 0;
  const timingSegment = hasEta
    ? `(${formatClockDuration(elapsedSeconds)} elapsed, ~${formatClockDuration(etaSec)} left)`
    : `(${formatClockDuration(elapsedSeconds)} elapsed)`;

  return `${verb} ${shotTitle} / ${takeLabel} - ${stepSegment} ${timingSegment}`;
}

function TelemetryStatusPill({
  tone,
  label,
  dot = false,
  pulse = false,
  mono = false,
}: {
  tone: PillTone;
  label: string;
  dot?: boolean;
  pulse?: boolean;
  mono?: boolean;
}) {
  return (
    <span
      className={[
        "inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium leading-4 whitespace-nowrap select-none",
        PILL_TONE_CLASSES[tone],
        mono ? "font-mono-tabular" : "",
      ]
        .filter(Boolean)
        .join(" ")}
    >
      {dot && (
        <span className="relative flex h-1.5 w-1.5 shrink-0 items-center justify-center" aria-hidden="true">
          {pulse && (
            <span
              className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-65 ${PILL_DOT_CLASSES[tone]}`}
            />
          )}
          <span className={`relative inline-flex h-1.5 w-1.5 rounded-full ${PILL_DOT_CLASSES[tone]}`} />
        </span>
      )}
      {label}
    </span>
  );
}

function CancelPillButton({
  loading,
  onClick,
}: {
  loading: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      disabled={loading}
      aria-busy={loading || undefined}
      onClick={onClick}
      className="inline-flex h-6 shrink-0 items-center justify-center gap-1 rounded-full border border-[#E04F5F]/35 bg-[#E04F5F]/12 px-2.5 text-[11px] font-medium leading-none text-[#F5A3AC] transition-colors hover:border-[#E04F5F]/65 hover:bg-[#E04F5F]/22 hover:text-[#FFFFFF] active:bg-[#E04F5F]/30 disabled:cursor-not-allowed disabled:opacity-45 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E04F5F]"
    >
      {loading && <Loader2 className="h-3 w-3 shrink-0 animate-spin" aria-hidden="true" />}
      <span>Cancel</span>
    </button>
  );
}

function LiveWsDot({ connected }: { connected: boolean }) {
  return (
    <span
      className="relative flex h-2 w-2 shrink-0 items-center justify-center"
      aria-hidden="true"
    >
      {connected && (
        <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[#3FB97C]/60" />
      )}
      <span
        className={[
          "relative inline-flex h-1.5 w-1.5 rounded-full",
          connected ? "bg-[#3FB97C]" : "bg-[#E2A93B]",
        ].join(" ")}
      />
    </span>
  );
}

export function RenderQueueBar({
  activeTake,
  pendingTakes,
  liveProgress = null,
  wsConnected = false,
  engineId,
  shotTitleById,
  takeNumberById,
  elapsedSecondsOverride = null,
  onCancelTake,
  cancellingTakeId = null,
  isCancelling = false,
  defaultDrawerOpen = false,
  className = "",
}: RenderQueueBarProps) {
  const [drawerOpen, setDrawerOpen] = useState(defaultDrawerOpen);
  const [clockState, setClockState] = useState<{
    takeId: string | null;
    fallbackStartMs: number;
    nowMs: number;
  }>(() => {
    const now = Date.now();
    return {
      takeId: activeTake?.id ?? null,
      fallbackStartMs: now,
      nowMs: now,
    };
  });
  const drawerId = useId();

  const activeTakeId = activeTake?.id ?? null;

  useEffect(() => {
    if (!activeTakeId || elapsedSecondsOverride !== null) {
      return;
    }
    const startNow = Date.now();
    setClockState((prev) => ({
      takeId: activeTakeId,
      fallbackStartMs: prev.takeId === activeTakeId ? prev.fallbackStartMs : startNow,
      nowMs: startNow,
    }));
    const intervalId = window.setInterval(() => {
      setClockState((prev) => ({
        ...prev,
        nowMs: Date.now(),
      }));
    }, 1000);
    return () => {
      window.clearInterval(intervalId);
    };
  }, [activeTakeId, elapsedSecondsOverride]);

  useEffect(() => {
    if (!drawerOpen) {
      return;
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setDrawerOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [drawerOpen]);

  let elapsedSeconds = 0;
  if (elapsedSecondsOverride !== null && Number.isFinite(elapsedSecondsOverride)) {
    elapsedSeconds = Math.max(0, Math.round(elapsedSecondsOverride));
  } else if (activeTake) {
    const startedMs = parseTimestampMs(activeTake.started_at);
    if (startedMs !== null) {
      elapsedSeconds = Math.max(0, Math.floor((clockState.nowMs - startedMs) / 1000));
    } else if (
      typeof activeTake.render_duration_ms === "number" &&
      Number.isFinite(activeTake.render_duration_ms) &&
      activeTake.render_duration_ms >= 0
    ) {
      elapsedSeconds = Math.round(activeTake.render_duration_ms / 1000);
    } else if (clockState.takeId === activeTake.id) {
      elapsedSeconds = Math.max(
        0,
        Math.floor((clockState.nowMs - clockState.fallbackStartMs) / 1000),
      );
    }
  }

  const totalQueuedCount = (activeTake ? 1 : 0) + pendingTakes.length;

  const activeShotTitle = activeTake
    ? resolveShotTitle(activeTake.shot_id, shotTitleById)
    : "";
  const activeTakeLabel = activeTake
    ? resolveTakeLabel(activeTake.id, takeNumberById)
    : "";
  const activeTotalSteps = activeTake ? resolveTotalSteps(activeTake, liveProgress) : 0;
  const activeCurrentStep =
    liveProgress && Number.isFinite(liveProgress.step)
      ? Math.max(0, Math.round(liveProgress.step))
      : 0;
  const activeProgressPercent = activeTake
    ? computeProgressPercent(activeTake.status, activeCurrentStep, activeTotalSteps)
    : 0;

  const activeSummaryText = activeTake
    ? buildActiveSummaryText({
        take: activeTake,
        shotTitle: activeShotTitle,
        takeLabel: activeTakeLabel,
        liveProgress,
        elapsedSeconds,
      })
    : "";

  const isTakeCancelPending = (takeId: string): boolean => {
    if (cancellingTakeId !== null) {
      return cancellingTakeId === takeId;
    }
    return Boolean(isCancelling && activeTake?.id === takeId);
  };

  const queueToggleButton = (
    <button
      type="button"
      aria-expanded={drawerOpen}
      aria-controls={drawerId}
      onClick={() => setDrawerOpen((open) => !open)}
      className={[
        "inline-flex min-h-[44px] sm:min-h-[26px] sm:h-6 shrink-0 items-center gap-1.5 rounded-full border px-2.5 text-[11px] font-medium leading-none transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
        drawerOpen
          ? "border-[#E05A2B]/45 bg-[#E05A2B]/15 text-[#F59B7A]"
          : "border-white/[0.08] bg-white/[0.04] text-[#C8CEDB] hover:border-white/[0.16] hover:bg-white/[0.08] hover:text-[#ECEEF2]",
      ].join(" ")}
    >
      <span className="font-mono-tabular">Queue ({totalQueuedCount})</span>
      {drawerOpen ? (
        <ChevronDown className="h-3 w-3 shrink-0 opacity-75" aria-hidden="true" />
      ) : (
        <ChevronUp className="h-3 w-3 shrink-0 opacity-75" aria-hidden="true" />
      )}
    </button>
  );

  return (
    <footer
      className={[
        "relative z-30 w-full max-w-full shrink-0 border-t border-white/[0.06] bg-[#0D0E12]",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      {activeTake && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 top-0 h-[2px] overflow-hidden bg-white/[0.04]"
        >
          <div
            className="h-full bg-[#E05A2B] shadow-[0_0_8px_rgba(224,90,43,0.45)] transition-[width] duration-300 ease-out"
            style={{ width: `${activeProgressPercent}%` }}
          />
        </div>
      )}

      {drawerOpen && (
        <section
          id={drawerId}
          aria-label="Render Queue Drawer"
          className="absolute inset-x-2 bottom-full z-40 max-h-[65vh] overflow-x-hidden overflow-y-auto rounded-t-2xl border border-white/[0.08] bg-[#14171E]/95 shadow-2xl backdrop-blur-xl sm:inset-x-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] bg-white/[0.02] px-4 py-2.5">
            <div className="flex min-w-0 flex-wrap items-center gap-2">
              <Layers className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]" aria-hidden="true" />
              <h2 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]">
                Render Queue
              </h2>
              {activeTake && (
                <TelemetryStatusPill tone="accent" label="1 active" dot mono />
              )}
              <TelemetryStatusPill
                tone="neutral"
                label={`${pendingTakes.length} pending`}
                mono
              />
              <TelemetryStatusPill
                tone={wsConnected ? "ready" : "warn"}
                label={wsConnected ? "Live WS" : "Polling"}
                dot
                pulse={wsConnected}
                mono
              />
              {engineId && (
                <span className="font-mono-tabular hidden text-[11px] text-[#6E7687] sm:inline">
                  Engine: {engineId}
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={() => setDrawerOpen(false)}
              aria-label="Close render queue drawer"
              className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-transparent text-[#9CA3B2] transition-colors hover:border-white/[0.08] hover:bg-white/[0.06] hover:text-[#ECEEF2] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>

          <div className="space-y-3.5 p-4">
            {!activeTake && pendingTakes.length === 0 ? (
              <div className="flex flex-col items-center justify-center rounded-xl border border-white/[0.06] bg-[#0D0E12]/60 px-6 py-7 text-center">
                <div className="mb-2.5 flex h-9 w-9 items-center justify-center rounded-full border border-[#3FB97C]/25 bg-[#3FB97C]/10">
                  <CheckCircle2 className="h-4 w-4 text-[#3FB97C]" aria-hidden="true" />
                </div>
                <h3 className="text-xs font-semibold text-[#ECEEF2]">Render Queue Idle</h3>
                <p className="mt-1 max-w-sm text-xs leading-relaxed text-[#9CA3B2]">
                  No active or pending jobs in the serial GPU queue. Queue a take from the Shot
                  Inspector to start rendering.
                </p>
              </div>
            ) : (
              <>
                {activeTake && (
                  <div className="space-y-2.5 rounded-xl border border-[#E05A2B]/30 bg-[#E05A2B]/[0.05] px-3.5 py-3">
                    <div className="flex flex-wrap items-start justify-between gap-2.5">
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#F59B7A]">
                            Active Job
                          </span>
                          <TelemetryStatusPill
                            tone={getStatusTone(activeTake.status)}
                            label={getStatusLabel(activeTake.status)}
                            dot
                          />
                          {liveProgress?.stage && (
                            <span className="font-mono-tabular text-[11px] text-[#9CA3B2]">
                              {liveProgress.stage}
                            </span>
                          )}
                        </div>
                        <p className="truncate text-xs font-semibold text-[#ECEEF2]">
                          {activeShotTitle} / {activeTakeLabel}
                        </p>
                      </div>

                      <CancelPillButton
                        loading={isTakeCancelPending(activeTake.id)}
                        onClick={() => onCancelTake(activeTake.id)}
                      />
                    </div>

                    <div
                      role="progressbar"
                      aria-label="Active job render progress"
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={activeProgressPercent}
                      className="h-1 w-full overflow-hidden rounded-full bg-white/[0.08]"
                    >
                      <div
                        className="h-full rounded-full bg-[#E05A2B] transition-[width] duration-300 ease-out"
                        style={{ width: `${activeProgressPercent}%` }}
                      />
                    </div>

                    <div className="font-mono-tabular flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[#9CA3B2]">
                      <span className="text-[#ECEEF2]">
                        {activeTotalSteps > 0
                          ? `Step ${activeCurrentStep}/${activeTotalSteps}`
                          : getStatusLabel(activeTake.status)}
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <Clock className="h-3 w-3 shrink-0 text-[#6E7687]" aria-hidden="true" />
                        {formatClockDuration(elapsedSeconds)} elapsed
                        {typeof liveProgress?.etaSec === "number" &&
                        Number.isFinite(liveProgress.etaSec) &&
                        liveProgress.etaSec >= 0
                          ? `, ~${formatClockDuration(liveProgress.etaSec)} left`
                          : ""}
                      </span>
                      <span>Seed {activeTake.seed}</span>
                      <span>{TIER_LABELS[activeTake.tier_profile]}</span>
                    </div>
                  </div>
                )}

                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2 px-0.5">
                    <h3 className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#9CA3B2]">
                      Pending Jobs
                    </h3>
                    <span className="font-mono-tabular text-[11px] text-[#6E7687]">
                      {pendingTakes.length} queued
                    </span>
                  </div>

                  {pendingTakes.length === 0 ? (
                    <p className="rounded-xl border border-white/[0.06] bg-[#0D0E12]/50 px-3.5 py-2.5 text-xs text-[#9CA3B2]">
                      No pending jobs waiting behind the active render.
                    </p>
                  ) : (
                    <ol className="divide-y divide-white/[0.06] overflow-hidden rounded-xl border border-white/[0.06] bg-[#0D0E12]/55">
                      {pendingTakes.map((take, index) => {
                        const shotTitle = resolveShotTitle(take.shot_id, shotTitleById);
                        const takeLabel = resolveTakeLabel(take.id, takeNumberById);
                        return (
                          <li
                            key={take.id}
                            className="flex flex-wrap items-center justify-between gap-3 px-3.5 py-2.5 transition-colors hover:bg-white/[0.025]"
                          >
                            <div className="min-w-0 flex-1 space-y-1">
                              <div className="flex min-w-0 flex-wrap items-center gap-2">
                                <span className="font-mono-tabular shrink-0 text-[11px] text-[#6E7687]">
                                  #{index + 1}
                                </span>
                                <span className="min-w-0 truncate text-xs font-medium text-[#ECEEF2]">
                                  {shotTitle} / {takeLabel}
                                </span>
                                <TelemetryStatusPill
                                  tone={getStatusTone(take.status)}
                                  label={getStatusLabel(take.status)}
                                  dot
                                />
                              </div>
                              <div className="font-mono-tabular flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] text-[#9CA3B2]">
                                <span>Seed {take.seed}</span>
                                <span>{TIER_LABELS[take.tier_profile]}</span>
                              </div>
                            </div>

                            <CancelPillButton
                              loading={isTakeCancelPending(take.id)}
                              onClick={() => onCancelTake(take.id)}
                            />
                          </li>
                        );
                      })}
                    </ol>
                  )}
                </div>
              </>
            )}
          </div>
        </section>
      )}

      <div className="flex min-h-[38px] items-center px-3 py-1 sm:h-[38px] sm:px-4 sm:py-0">
        {activeTake ? (
          <div className="flex w-full flex-wrap items-center justify-between gap-x-3 gap-y-1.5 sm:flex-nowrap">
            <div className="flex min-w-0 flex-1 items-center gap-2">
              <LiveWsDot connected={wsConnected} />
              <Activity className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]" aria-hidden="true" />
              <span
                title={activeSummaryText}
                className="font-mono-tabular min-w-0 truncate text-xs text-[#ECEEF2]"
              >
                {activeSummaryText}
              </span>
            </div>

            <div className="flex w-full items-center gap-2.5 sm:w-auto sm:shrink-0">
              <div className="flex min-w-0 flex-1 items-center gap-2 sm:flex-none">
                <div
                  role="progressbar"
                  aria-label="Render queue progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={activeProgressPercent}
                  className="h-1 min-w-0 flex-1 overflow-hidden rounded-full bg-white/[0.08] sm:w-24 sm:flex-none md:w-28"
                >
                  <div
                    className="h-full rounded-full bg-[#E05A2B] transition-[width] duration-300 ease-out"
                    style={{ width: `${activeProgressPercent}%` }}
                  />
                </div>
                <span className="font-mono-tabular hidden text-[11px] text-[#9CA3B2] md:inline">
                  {activeProgressPercent}%
                </span>
              </div>

              {queueToggleButton}

              <CancelPillButton
                loading={isTakeCancelPending(activeTake.id)}
                onClick={() => onCancelTake(activeTake.id)}
              />
            </div>
          </div>
        ) : (
          <div className="flex w-full flex-wrap items-center justify-between gap-2 sm:flex-nowrap">
            <div className="flex min-w-0 flex-1 items-center gap-2">
              <LiveWsDot connected={wsConnected} />
              <span className="font-mono-tabular min-w-0 truncate text-xs text-[#9CA3B2]">
                Render Queue Idle | {pendingTakes.length} pending |{" "}
                {wsConnected ? "Live WS" : "Polling"}
              </span>
            </div>

            <div className="flex shrink-0 items-center gap-2.5">
              {engineId && (
                <span className="font-mono-tabular hidden text-[11px] text-[#6E7687] md:inline">
                  Engine: {engineId}
                </span>
              )}
              {queueToggleButton}
            </div>
          </div>
        )}
      </div>
    </footer>
  );
}
