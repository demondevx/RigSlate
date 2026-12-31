import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clapperboard,
  Cloud,
  Film,
  HardDrive,
  Layers,
  PanelLeft,
  PanelRight,
  Plug,
  Plus,
  RefreshCw,
  RotateCcw,
  Settings,
  Terminal,
  X,
} from "lucide-react";
import {
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";
import type { StudioTab } from "../../stores/studioStore";
import type {
  HardwareTierId,
  Project,
  RemoteEngineTestRequest,
  RemoteEngineTestResult,
  SettingsUpdate,
  SystemStatus,
  WsEngineHealthPayload,
} from "../../types/api";
import { Badge, type BadgeTone } from "../ui/Badge";
import { Button } from "../ui/Button";

export interface StudioTopBarProps {
  projects: readonly Project[];
  activeProjectId: string | null;
  onSelectProject: (projectId: string | null) => void;
  onCreateProject: (name: string) => void | Promise<unknown>;
  isCreatingProject?: boolean;
  showNewProjectForm?: boolean;
  onToggleNewProjectForm?: (open: boolean) => void;

  activeTab: StudioTab;
  onSelectTab: (tab: StudioTab) => void;
  leftPaneOpen: boolean;
  rightPaneOpen: boolean;
  onToggleLeftPane: () => void;
  onToggleRightPane: () => void;

  systemStatus?: SystemStatus | null;
  engineHealth?: WsEngineHealthPayload | null;
  wsConnected?: boolean;
  tierOverride?: HardwareTierId | null;
  onChangeTierOverride: (tier: HardwareTierId | null) => void;
  isUpdatingTierOverride?: boolean;
  engineLogs?: string | readonly string[] | null;
  isLoadingEngineLogs?: boolean;
  onRefreshLogs?: () => void;
  onFlushVram: () => void;
  isFlushingVram?: boolean;
  onRestartEngine: () => void;
  isRestartingEngine?: boolean;
  onOpenSetupWizard: () => void;
  onOpenPromptToFilm?: () => void;
  onTestEngineConnection?: (
    payload: RemoteEngineTestRequest,
  ) => Promise<RemoteEngineTestResult>;
  isTestingEngineConnection?: boolean;
  onSaveRemoteEngine?: (payload: SettingsUpdate) => Promise<SystemStatus>;
  isSavingRemoteEngine?: boolean;
  hardwareNotice?: string | null;
  onClearHardwareNotice?: () => void;
  onDiagnosticsOpenChange?: (open: boolean) => void;
}

const WORKSPACE_TABS: ReadonlyArray<{
  id: StudioTab;
  label: string;
  icon: typeof Camera;
}> = [
  { id: "studio", label: "Studio", icon: Camera },
  { id: "timeline", label: "Timeline", icon: Film },
  { id: "models", label: "Models", icon: Layers },
];

const TIER_PROFILE_LABELS: Record<HardwareTierId, string> = {
  tier_low_8g: "8 GB Low (480p)",
  tier_mid_12g: "12 GB Mid (480p)",
  tier_std_16g: "16 GB Standard (720p)",
  tier_pro_24g: "24 GB+ Pro (720p+)",
};

const TIER_OVERRIDE_OPTIONS: ReadonlyArray<{
  value: "" | HardwareTierId;
  label: string;
}> = [
  { value: "", label: "Auto" },
  { value: "tier_low_8g", label: "8 GB Low" },
  { value: "tier_mid_12g", label: "12 GB Mid" },
  { value: "tier_std_16g", label: "16 GB Standard" },
  { value: "tier_pro_24g", label: "24 GB+ Pro" },
];

const HIGH_VRAM_THRESHOLD = 0.85;
const MINIMUM_LOCAL_VRAM_MB = 8192;
const DEFAULT_LOCAL_ENGINE_URL = "http://127.0.0.1:8188";

function isLoopbackEngineUrl(raw: string): boolean {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return true;
  }
  try {
    const parsed = new URL(trimmed);
    const host = parsed.hostname.toLowerCase();
    return host === "127.0.0.1" || host === "localhost" || host === "::1" || host === "[::1]";
  } catch {
    return false;
  }
}

function validateRemoteUrlInput(raw: string): string | null {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return "Enter an engine URL.";
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return "URL must start with http:// or https://.";
    }
    if (!parsed.hostname) {
      return "URL must include a valid hostname.";
    }
    return null;
  } catch {
    return "Enter a valid http:// or https:// URL.";
  }
}

function isHardwareTierId(value: string): value is HardwareTierId {
  return (
    value === "tier_low_8g" ||
    value === "tier_mid_12g" ||
    value === "tier_std_16g" ||
    value === "tier_pro_24g"
  );
}

function formatGb(mb: number): string {
  return (Math.max(0, mb) / 1024).toFixed(1);
}

function normalizeEngineLogs(
  logs: string | readonly string[] | null | undefined,
): string {
  if (typeof logs === "string") {
    return logs.trim();
  }
  if (Array.isArray(logs)) {
    return logs.join("\n").trim();
  }
  return "";
}

function RigSlateMark() {
  return (
    <span
      className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[#14171E] ring-1 ring-inset ring-white/[0.08]"
      aria-hidden="true"
    >
      <svg
        viewBox="0 0 24 24"
        width="17"
        height="17"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className="h-[17px] w-[17px]"
      >
        <circle
          cx="12"
          cy="12"
          r="8.75"
          stroke="#F2F4F8"
          strokeOpacity="0.88"
          strokeWidth="1.35"
        />
        <path
          d="M12 3.6L14.9 8.6M19.3 7.8L13.5 10.7M19.3 16.2L13.5 13.3M12 20.4L9.1 15.4M4.7 16.2L10.5 13.3M4.7 7.8L10.5 10.7"
          stroke="#9CA3B2"
          strokeOpacity="0.72"
          strokeWidth="1.2"
          strokeLinecap="round"
        />
        <circle
          cx="12"
          cy="12"
          r="3.2"
          fill="#08090C"
          stroke="#E05A2B"
          strokeWidth="1.4"
        />
        <circle cx="12" cy="12" r="1.15" fill="#E05A2B" />
      </svg>
    </span>
  );
}

export function StudioTopBar({
  projects,
  activeProjectId,
  onSelectProject,
  onCreateProject,
  isCreatingProject = false,
  showNewProjectForm,
  onToggleNewProjectForm,
  activeTab,
  onSelectTab,
  leftPaneOpen,
  rightPaneOpen,
  onToggleLeftPane,
  onToggleRightPane,
  systemStatus = null,
  engineHealth = null,
  wsConnected,
  tierOverride,
  onChangeTierOverride,
  isUpdatingTierOverride = false,
  engineLogs = null,
  isLoadingEngineLogs = false,
  onRefreshLogs,
  onFlushVram,
  isFlushingVram = false,
  onRestartEngine,
  isRestartingEngine = false,
  onOpenSetupWizard,
  onOpenPromptToFilm,
  onTestEngineConnection,
  isTestingEngineConnection = false,
  onSaveRemoteEngine,
  isSavingRemoteEngine = false,
  hardwareNotice = null,
  onClearHardwareNotice,
  onDiagnosticsOpenChange,
}: StudioTopBarProps) {
  const [internalNewProjectOpen, setInternalNewProjectOpen] = useState(false);
  const [newProjectName, setNewProjectName] = useState("");
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);
  const [logsExpanded, setLogsExpanded] = useState(true);
  const [remoteExpanded, setRemoteExpanded] = useState(false);
  const [remoteUrlDraft, setRemoteUrlDraft] = useState(DEFAULT_LOCAL_ENGINE_URL);
  const [allowLanDraft, setAllowLanDraft] = useState(false);
  const [remoteTestResult, setRemoteTestResult] =
    useState<RemoteEngineTestResult | null>(null);
  const [remoteError, setRemoteError] = useState<string | null>(null);

  const diagnosticsContainerRef = useRef<HTMLDivElement | null>(null);
  const hardwarePillRef = useRef<HTMLButtonElement | null>(null);
  const tabRefs = useRef<Partial<Record<StudioTab, HTMLButtonElement | null>>>({});

  const tierSelectId = useId();
  const logPanelId = useId();
  const remotePanelId = useId();
  const remoteUrlInputId = useId();
  const remoteAllowLanId = useId();

  const isControlledProjectForm = showNewProjectForm !== undefined;
  const newProjectFormOpen = isControlledProjectForm
    ? showNewProjectForm
    : internalNewProjectOpen;

  const setNewProjectFormOpen = useCallback(
    (open: boolean) => {
      if (!isControlledProjectForm) {
        setInternalNewProjectOpen(open);
      }
      onToggleNewProjectForm?.(open);
      if (!open) {
        setNewProjectName("");
      }
    },
    [isControlledProjectForm, onToggleNewProjectForm],
  );

  useEffect(() => {
    if (!newProjectFormOpen) {
      setNewProjectName("");
    }
  }, [newProjectFormOpen]);

  const setDiagnosticsPopoverOpen = useCallback(
    (open: boolean) => {
      setDiagnosticsOpen(open);
      onDiagnosticsOpenChange?.(open);
      if (open) {
        const currentUrl = systemStatus?.engine.url || DEFAULT_LOCAL_ENGINE_URL;
        const belowMin = Boolean(
          systemStatus &&
            (systemStatus.hardware.below_minimum_vram ||
              (systemStatus.hardware.vram_total_mb > 0 &&
                systemStatus.hardware.vram_total_mb < MINIMUM_LOCAL_VRAM_MB)),
        );
        const currentAllowLan = Boolean(systemStatus?.engine.allow_lan_engine);
        setRemoteUrlDraft(currentUrl);
        setAllowLanDraft(currentAllowLan || !isLoopbackEngineUrl(currentUrl));
        setRemoteExpanded(belowMin || currentAllowLan);
        setRemoteTestResult(null);
        setRemoteError(null);
      }
    },
    [onDiagnosticsOpenChange, systemStatus],
  );

  useEffect(() => {
    if (!diagnosticsOpen) {
      return;
    }

    const handleOutsideMouseDown = (event: MouseEvent) => {
      if (
        diagnosticsContainerRef.current &&
        event.target instanceof Node &&
        !diagnosticsContainerRef.current.contains(event.target)
      ) {
        setDiagnosticsPopoverOpen(false);
      }
    };

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setDiagnosticsPopoverOpen(false);
        hardwarePillRef.current?.focus();
      }
    };

    document.addEventListener("mousedown", handleOutsideMouseDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleOutsideMouseDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [diagnosticsOpen, setDiagnosticsPopoverOpen]);

  const engineConnected =
    engineHealth?.connected ?? systemStatus?.engine.connected ?? false;
  const vramUsedMb =
    engineHealth?.vram_used_mb ?? systemStatus?.engine.vram_used_mb ?? 0;
  const vramTotalMb =
    (engineHealth && engineHealth.vram_total_mb > 0
      ? engineHealth.vram_total_mb
      : 0) ||
    (systemStatus && systemStatus.engine.vram_total_mb > 0
      ? systemStatus.engine.vram_total_mb
      : 0) ||
    systemStatus?.hardware.vram_total_mb ||
    0;

  const vramRatio = vramTotalMb > 0 ? vramUsedMb / vramTotalMb : 0;
  const vramPercent = Math.min(100, Math.max(0, Math.round(vramRatio * 100)));
  const isVramWarn = engineConnected && vramRatio > HIGH_VRAM_THRESHOLD;

  const gpuName = systemStatus?.hardware.gpu_name ?? "Local GPU";
  const detectedTierId = systemStatus?.hardware.detected_tier ?? "tier_mid_12g";
  const activeTierId = systemStatus?.hardware.active_tier ?? detectedTierId;
  const resolvedTierOverride: HardwareTierId | null =
    tierOverride !== undefined
      ? tierOverride
      : systemStatus?.hardware.tier_overridden
        ? systemStatus.hardware.active_tier
        : null;
  const tierSelectValue = resolvedTierOverride ?? "";

  const statusDotClass = !engineConnected
    ? "bg-[#E04F5F] shadow-[0_0_6px_rgba(224,79,95,0.5)]"
    : isVramWarn
      ? "bg-[#E2A93B] shadow-[0_0_6px_rgba(226,169,59,0.5)]"
      : "bg-[#3FB97C] shadow-[0_0_6px_rgba(63,185,124,0.5)]";

  const vramBarClass = !engineConnected
    ? "bg-[#E04F5F]"
    : isVramWarn
      ? "bg-[#E2A93B]"
      : "bg-[#3FB97C]";

  const vramTextClass = !engineConnected
    ? "text-[#F799A4]"
    : isVramWarn
      ? "text-[#F0C05E]"
      : "text-[#9CA3B2]";

  const statusBadgeTone: BadgeTone = !engineConnected
    ? "error"
    : isVramWarn
      ? "warn"
      : "ready";

  const statusBadgeLabel = !engineConnected
    ? "Offline"
    : isVramWarn
      ? "High VRAM"
      : "Connected";

  const diskFreeGb = systemStatus?.hardware.disk_free_gb;
  const diskLow = diskFreeGb !== undefined && diskFreeGb < 2;
  const diskWarn = diskFreeGb !== undefined && diskFreeGb >= 2 && diskFreeGb < 10;

  const ffmpegReady = systemStatus?.hardware.ffmpeg_available ?? false;
  const ffprobeReady = systemStatus?.hardware.ffprobe_available ?? false;
  const missingNodes = systemStatus?.engine.missing_nodes ?? [];
  const normalizedLogs = normalizeEngineLogs(engineLogs);
  const setupIncomplete = systemStatus !== null && !systemStatus.setup_completed;
  const isBelowMinimumVram = Boolean(
    systemStatus &&
      (systemStatus.hardware.below_minimum_vram ||
        (systemStatus.hardware.vram_total_mb > 0 &&
          systemStatus.hardware.vram_total_mb < MINIMUM_LOCAL_VRAM_MB)),
  );

  const handleTestRemoteUrl = async () => {
    if (!onTestEngineConnection) {
      return;
    }
    setRemoteError(null);
    const urlError = validateRemoteUrlInput(remoteUrlDraft);
    if (urlError) {
      setRemoteTestResult(null);
      setRemoteError(urlError);
      return;
    }
    const trimmed = remoteUrlDraft.trim();
    const requiresLan = !isLoopbackEngineUrl(trimmed);
    const effectiveAllowLan = allowLanDraft || requiresLan;
    if (requiresLan && !allowLanDraft) {
      setAllowLanDraft(true);
    }
    try {
      const result = await onTestEngineConnection({
        engine_url: trimmed,
        allow_lan_engine: effectiveAllowLan,
      });
      setRemoteTestResult(result);
    } catch (error: unknown) {
      setRemoteTestResult(null);
      setRemoteError(
        error instanceof Error ? error.message : "Failed to test remote engine connection.",
      );
    }
  };

  const handleSaveRemoteUrl = async () => {
    if (!onSaveRemoteEngine) {
      return;
    }
    setRemoteError(null);
    const urlError = validateRemoteUrlInput(remoteUrlDraft);
    if (urlError) {
      setRemoteError(urlError);
      return;
    }
    const trimmed = remoteUrlDraft.trim();
    const nonLoopback = !isLoopbackEngineUrl(trimmed);
    const effectiveAllowLan = allowLanDraft || nonLoopback;
    if (nonLoopback && !allowLanDraft) {
      setAllowLanDraft(true);
    }
    try {
      await onSaveRemoteEngine({
        engine_url: trimmed,
        allow_lan_engine: effectiveAllowLan,
        managed_engine: !effectiveAllowLan && !nonLoopback,
      });
      setRemoteError(null);
    } catch (error: unknown) {
      setRemoteError(
        error instanceof Error ? error.message : "Failed to save engine endpoint.",
      );
    }
  };

  const handleProjectFormSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const trimmed = newProjectName.trim();
    if (!trimmed || isCreatingProject) {
      return;
    }

    const result = onCreateProject(trimmed);
    if (!isControlledProjectForm) {
      void Promise.resolve(result)
        .then(() => {
          setNewProjectName("");
          setInternalNewProjectOpen(false);
        })
        .catch(() => {
          // Keep draft open so the user can retry after a creation error.
        });
    }
  };

  const handleTabKeyDown = (
    event: ReactKeyboardEvent<HTMLButtonElement>,
    currentIndex: number,
  ) => {
    let nextIndex: number | null = null;
    if (event.key === "ArrowRight") {
      nextIndex = (currentIndex + 1) % WORKSPACE_TABS.length;
    } else if (event.key === "ArrowLeft") {
      nextIndex =
        (currentIndex - 1 + WORKSPACE_TABS.length) % WORKSPACE_TABS.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = WORKSPACE_TABS.length - 1;
    }

    if (nextIndex === null) {
      return;
    }
    const nextTab = WORKSPACE_TABS[nextIndex];
    if (!nextTab) {
      return;
    }
    event.preventDefault();
    onSelectTab(nextTab.id);
    tabRefs.current[nextTab.id]?.focus();
  };

  return (
    <header className="relative z-30 w-full max-w-full border-b border-white/[0.06] bg-[#0D0E12]/95 backdrop-blur-md">
      <div className="flex flex-col gap-2 px-2.5 py-2 lg:h-[52px] lg:flex-row lg:flex-nowrap lg:items-center lg:justify-between lg:gap-2.5 lg:px-3.5 lg:py-0 xl:grid xl:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] xl:gap-3 xl:px-4">
        {/* LEFT CLUSTER: Brand Mark, Project Selector, New Project */}
        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2 lg:flex-nowrap lg:justify-start">
          <div className="flex shrink-0 items-center gap-2">
            <RigSlateMark />
            <span className="text-[13px] font-semibold tracking-[-0.01em] text-[#F2F4F8]">
              RigSlate
            </span>
          </div>

          <span
            className="hidden h-4 w-px shrink-0 bg-white/[0.08] sm:block"
            aria-hidden="true"
          />

          <div className="flex min-w-0 max-w-full flex-1 flex-wrap items-center gap-1.5 lg:flex-initial lg:flex-nowrap">
            <label htmlFor="project-select" className="sr-only">
              Active project
            </label>
            <div className="min-w-0 flex-1 sm:w-40 sm:flex-initial lg:w-32 xl:w-48">
              <select
                id="project-select"
                aria-label="Active project"
                value={activeProjectId ?? ""}
                onChange={(event) => {
                  const nextId = event.target.value || null;
                  onSelectProject(nextId);
                }}
                disabled={projects.length === 0}
                className="min-h-[44px] sm:min-h-[32px] w-full truncate rounded-lg border border-transparent bg-white/[0.03] px-2.5 py-1 text-xs font-medium text-[#F2F4F8] transition-colors hover:border-white/[0.08] hover:bg-white/[0.06] focus-visible:outline-2 focus-visible:outline-[#E05A2B] disabled:opacity-50"
              >
                {projects.length === 0 ? (
                  <option value="" className="bg-[#14171E] text-[#9CA3B2]">
                    No projects
                  </option>
                ) : (
                  projects.map((project) => (
                    <option
                      key={project.id}
                      value={project.id}
                      className="bg-[#14171E] text-[#F2F4F8]"
                    >
                      {project.name}
                    </option>
                  ))
                )}
              </select>
            </div>

            {!newProjectFormOpen ? (
              <button
                type="button"
                onClick={() => setNewProjectFormOpen(true)}
                className="inline-flex min-h-[44px] sm:min-h-[32px] shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-transparent bg-transparent px-2.5 text-xs font-medium text-[#9CA3B2] transition-colors hover:bg-white/[0.06] hover:text-[#F2F4F8]"
              >
                <Plus className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>New Project</span>
              </button>
            ) : (
              <form
                onSubmit={handleProjectFormSubmit}
                className="flex w-full min-w-0 items-center gap-1.5 sm:w-auto"
              >
                <label htmlFor="new-project-name" className="sr-only">
                  New project name
                </label>
                <input
                  id="new-project-name"
                  type="text"
                  value={newProjectName}
                  onChange={(event) => setNewProjectName(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Escape") {
                      event.preventDefault();
                      setNewProjectFormOpen(false);
                    }
                  }}
                  placeholder="Project name"
                  autoFocus
                  className="min-h-[44px] sm:min-h-[32px] min-w-0 flex-1 rounded-lg border border-[#E05A2B]/65 bg-[#08090C] px-2.5 text-xs text-[#F2F4F8] placeholder:text-[#9CA3B2]/70 focus-visible:outline-2 focus-visible:outline-[#E05A2B] sm:w-32 sm:flex-none xl:w-40"
                />
                <Button
                  type="submit"
                  variant="primary"
                  size="sm"
                  loading={isCreatingProject}
                  disabled={newProjectName.trim().length === 0}
                  className="rounded-lg sm:min-h-[32px]"
                >
                  Create
                </Button>
                <button
                  type="button"
                  onClick={() => setNewProjectFormOpen(false)}
                  aria-label="Cancel new project"
                  className="inline-flex min-h-[44px] min-w-[44px] sm:min-h-[32px] sm:min-w-[32px] shrink-0 items-center justify-center rounded-lg text-[#9CA3B2] transition-colors hover:bg-white/[0.06] hover:text-[#F2F4F8]"
                >
                  <X className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </form>
            )}
          </div>
        </div>

        {/* CENTER CLUSTER: Floating Segmented Workspace Switcher */}
        <div className="flex w-full min-w-0 items-center justify-center lg:w-auto xl:justify-self-center">
          <nav
            aria-label="Workspace views"
            role="tablist"
            className="grid w-full grid-cols-3 items-center gap-0.5 rounded-xl border border-white/[0.06] bg-[#14171E] p-1 lg:inline-flex lg:w-auto"
          >
            {WORKSPACE_TABS.map(({ id, label, icon: Icon }, index) => {
              const isSelected = activeTab === id;
              return (
                <button
                  key={id}
                  ref={(node) => {
                    tabRefs.current[id] = node;
                  }}
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  tabIndex={isSelected ? 0 : -1}
                  onClick={() => onSelectTab(id)}
                  onKeyDown={(event) => handleTabKeyDown(event, index)}
                  className={[
                    "inline-flex min-h-[44px] sm:min-h-[30px] items-center justify-center gap-1.5 rounded-lg px-2.5 xl:px-3 text-xs font-medium transition-all duration-150",
                    isSelected
                      ? "bg-[#222631] text-[#F2F4F8] shadow-[0_1px_2px_rgba(0,0,0,0.45),inset_0_1px_0_rgba(255,255,255,0.06)]"
                      : "text-[#9CA3B2] hover:bg-white/[0.04] hover:text-[#F2F4F8]",
                  ].join(" ")}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span className="truncate">{label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        {/* RIGHT CLUSTER: Prompt-to-Film, Pane Toggles, Setup, Compact Hardware Telemetry Pill */}
        <div className="flex w-full min-w-0 items-center justify-between gap-1.5 lg:w-auto lg:justify-end">
          <button
            type="button"
            data-testid="topbar-prompt-to-film-btn"
            disabled={!activeProjectId || !onOpenPromptToFilm}
            onClick={() => onOpenPromptToFilm?.()}
            title={
              activeProjectId
                ? "Plan and render a multi-shot film from a single prompt"
                : "Select or create a project to use Prompt-to-Film"
            }
            className="inline-flex min-h-[44px] sm:min-h-[32px] shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-[#E05A2B]/45 bg-[#E05A2B]/14 px-2.5 text-xs font-medium text-[#F8B49B] transition-colors enabled:hover:border-[#E05A2B]/75 enabled:hover:bg-[#E05A2B]/24 enabled:hover:text-[#FFFFFF] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] disabled:cursor-not-allowed disabled:opacity-45"
          >
            <Clapperboard
              className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]"
              aria-hidden="true"
            />
            <span>Prompt-to-Film</span>
          </button>

          {activeTab === "studio" && (
            <div className="hidden shrink-0 items-center gap-0.5 rounded-lg border border-white/[0.06] bg-[#14171E] p-0.5 lg:inline-flex">
              <button
                type="button"
                onClick={onToggleLeftPane}
                aria-label="Toggle left shots and presets pane"
                aria-pressed={leftPaneOpen}
                title="Toggle Left Pane ([)"
                className={[
                  "inline-flex h-7 w-7 items-center justify-center rounded-md transition-colors",
                  leftPaneOpen
                    ? "bg-[#222631] text-[#F2F4F8]"
                    : "text-[#9CA3B2] hover:bg-white/[0.05] hover:text-[#F2F4F8]",
                ].join(" ")}
              >
                <PanelLeft className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={onToggleRightPane}
                aria-label="Toggle right shot inspector pane"
                aria-pressed={rightPaneOpen}
                title="Toggle Right Inspector (])"
                className={[
                  "inline-flex h-7 w-7 items-center justify-center rounded-md transition-colors",
                  rightPaneOpen
                    ? "bg-[#222631] text-[#F2F4F8]"
                    : "text-[#9CA3B2] hover:bg-white/[0.05] hover:text-[#F2F4F8]",
                ].join(" ")}
              >
                <PanelRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              </button>
            </div>
          )}

          <button
            type="button"
            onClick={onOpenSetupWizard}
            title="Open Setup Wizard"
            className="relative inline-flex min-h-[44px] sm:min-h-[32px] shrink-0 items-center justify-center gap-1.5 rounded-lg border border-transparent px-2.5 text-xs font-medium text-[#9CA3B2] transition-colors hover:bg-white/[0.06] hover:text-[#F2F4F8]"
          >
            <Settings className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Setup</span>
            {setupIncomplete && (
              <span
                className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#E05A2B]"
                aria-hidden="true"
              />
            )}
          </button>

          <div
            ref={diagnosticsContainerRef}
            className="min-w-0 flex-1 sm:relative lg:flex-initial"
          >
            <button
              ref={hardwarePillRef}
              type="button"
              aria-expanded={diagnosticsOpen}
              aria-haspopup="dialog"
              onClick={() => {
                onClearHardwareNotice?.();
                setDiagnosticsPopoverOpen(!diagnosticsOpen);
              }}
              className="inline-flex min-h-[44px] sm:min-h-[32px] w-full max-w-full items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-[#14171E] px-2.5 text-xs transition-colors hover:border-white/[0.14] hover:bg-[#1B1F29] lg:w-auto lg:justify-start"
            >
              <span className="flex min-w-0 items-center gap-2">
                <span
                  className={`h-2 w-2 shrink-0 rounded-full ${statusDotClass}`}
                  aria-hidden="true"
                />
                <span className="min-w-0 truncate font-medium text-[#F2F4F8] lg:max-w-[88px] xl:max-w-[116px] 2xl:max-w-[148px]">
                  {gpuName}
                </span>
              </span>
              <span className="flex shrink-0 items-center gap-2">
                <span
                  className="hidden h-3 w-px bg-white/[0.08] sm:inline-block"
                  aria-hidden="true"
                />
                <span className={`font-mono-tabular shrink-0 text-[11px] ${vramTextClass}`}>
                  {formatGb(vramUsedMb)} / {formatGb(vramTotalMb)} GB
                </span>
                <span
                  className="h-1.5 w-6 shrink-0 overflow-hidden rounded-full bg-white/[0.08]"
                  aria-hidden="true"
                >
                  <span
                    className={`block h-full rounded-full transition-all duration-200 ${vramBarClass}`}
                    style={{ width: `${vramPercent}%` }}
                  />
                </span>
                <ChevronDown
                  className={[
                    "h-3.5 w-3.5 shrink-0 text-[#9CA3B2] transition-transform duration-150",
                    diagnosticsOpen ? "rotate-180" : "",
                  ].join(" ")}
                  aria-hidden="true"
                />
              </span>
            </button>

            {diagnosticsOpen && (
              <div
                role="dialog"
                aria-label="Hardware and engine diagnostics"
                className="absolute inset-x-2.5 top-full z-50 mt-2 max-h-[calc(100dvh-5rem)] overflow-y-auto rounded-xl border border-white/[0.08] bg-[#14171E] p-4 shadow-2xl shadow-black/75 sm:inset-x-auto sm:right-0 sm:w-[376px]"
              >
                <div className="flex items-start justify-between gap-2 border-b border-white/[0.06] pb-3">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="text-xs font-semibold uppercase tracking-[0.07em] text-[#F2F4F8]">
                        Engine Diagnostics
                      </h2>
                      <Badge tone={statusBadgeTone} dot>
                        {statusBadgeLabel}
                      </Badge>
                      {isBelowMinimumVram && (
                        <Badge tone="warn">Under 8 GB Min</Badge>
                      )}
                    </div>
                    <p className="mt-1 truncate text-xs font-medium text-[#9CA3B2]">
                      {gpuName}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setDiagnosticsPopoverOpen(false);
                      hardwarePillRef.current?.focus();
                    }}
                    aria-label="Close diagnostics"
                    className="inline-flex h-9 w-9 sm:h-7 sm:w-7 shrink-0 items-center justify-center rounded-lg text-[#9CA3B2] transition-colors hover:bg-white/[0.06] hover:text-[#F2F4F8]"
                  >
                    <X className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>

                <div className="mt-3 rounded-lg border border-white/[0.06] bg-[#0B0C10] p-3">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="text-[#9CA3B2]">VRAM Utilization</span>
                    <span className={`font-mono-tabular ${vramTextClass}`}>
                      {formatGb(vramUsedMb)} / {formatGb(vramTotalMb)} GB ({vramPercent}%)
                    </span>
                  </div>
                  <div
                    className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]"
                    role="progressbar"
                    aria-label="GPU VRAM usage"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={vramPercent}
                  >
                    <div
                      className={`h-full rounded-full transition-all duration-200 ${vramBarClass}`}
                      style={{ width: `${vramPercent}%` }}
                    />
                  </div>
                </div>

                <div className="mt-3 space-y-2.5 border-b border-white/[0.06] pb-3">
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="text-[#9CA3B2]">Active Tier Profile</span>
                    <span className="flex items-center gap-1.5 font-mono-tabular text-right text-[#F2F4F8]">
                      <span>{TIER_PROFILE_LABELS[activeTierId]}</span>
                      {resolvedTierOverride !== null && (
                        <Badge tone="accent">Manual</Badge>
                      )}
                    </span>
                  </div>

                  <div className="flex items-center justify-between gap-2 text-xs">
                    <label htmlFor={tierSelectId} className="shrink-0 text-[#9CA3B2]">
                      Tier Override
                    </label>
                    <div className="w-44 max-w-full">
                      <select
                        id={tierSelectId}
                        aria-label="Tier Override"
                        value={tierSelectValue}
                        disabled={isUpdatingTierOverride}
                        onChange={(event) => {
                          const selected = event.target.value;
                          onChangeTierOverride(
                            isHardwareTierId(selected) ? selected : null,
                          );
                        }}
                        className="min-h-[44px] sm:min-h-[32px] w-full rounded-lg border border-white/[0.08] bg-[#171A21] px-2.5 py-1 text-xs font-medium text-[#F2F4F8] transition-colors hover:border-white/[0.15] focus-visible:outline-2 focus-visible:outline-[#E05A2B] disabled:opacity-50"
                      >
                        {TIER_OVERRIDE_OPTIONS.map((option) => (
                          <option
                            key={option.value || "auto"}
                            value={option.value}
                            className="bg-[#171A21] text-[#F2F4F8]"
                          >
                            {option.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>

                <dl className="mt-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <dt className="text-[#9CA3B2]">FFmpeg Pipeline</dt>
                    <dd className="flex items-center gap-1.5 font-mono-tabular text-[#F2F4F8]">
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          ffmpegReady ? "bg-[#3FB97C]" : "bg-[#E04F5F]"
                        }`}
                        aria-hidden="true"
                      />
                      <span>
                        {ffmpegReady
                          ? ffprobeReady
                            ? "FFmpeg Ready"
                            : "FFmpeg Ready (No FFprobe)"
                          : "FFmpeg Missing"}
                      </span>
                    </dd>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <dt className="flex items-center gap-1.5 text-[#9CA3B2]">
                      <HardDrive className="h-3 w-3 shrink-0" aria-hidden="true" />
                      <span>Disk Free</span>
                    </dt>
                    <dd
                      className={[
                        "font-mono-tabular",
                        diskLow
                          ? "text-[#F799A4]"
                          : diskWarn
                            ? "text-[#F0C05E]"
                            : "text-[#F2F4F8]",
                      ].join(" ")}
                    >
                      {diskFreeGb !== undefined
                        ? `${diskFreeGb.toFixed(1)} GB free`
                        : "Checking..."}
                    </dd>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <dt className="text-[#9CA3B2]">System RAM</dt>
                    <dd className="font-mono-tabular text-[#F2F4F8]">
                      {systemStatus
                        ? `${systemStatus.hardware.ram_total_gb.toFixed(0)} GB`
                        : "Checking..."}
                    </dd>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <dt className="shrink-0 text-[#9CA3B2]">Engine Endpoint</dt>
                    <dd
                      title={systemStatus?.engine.url ?? DEFAULT_LOCAL_ENGINE_URL}
                      className="font-mono-tabular min-w-0 truncate text-right text-[#F2F4F8]"
                    >
                      {systemStatus?.engine.url ?? DEFAULT_LOCAL_ENGINE_URL}
                    </dd>
                  </div>

                  {wsConnected !== undefined && (
                    <div className="flex items-center justify-between gap-2">
                      <dt className="text-[#9CA3B2]">Event Stream</dt>
                      <dd className="font-mono-tabular text-[#F2F4F8]">
                        {wsConnected ? "Live WebSocket" : "Polling Fallback"}
                      </dd>
                    </div>
                  )}
                </dl>

                {isBelowMinimumVram && (
                  <div className="mt-3 flex items-start gap-2 rounded-lg border border-[#E2A93B]/35 bg-[#1E1910] px-3 py-2 text-[11px] leading-relaxed text-[#F0C05E]">
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>
                      Local GPU is under 8 GB VRAM. Connect a Remote / Colab GPU below or switch to
                      Mock Preview via Setup Wizard.
                    </span>
                  </div>
                )}

                {/* Compact Remote / Colab GPU Connect Panel */}
                <div className="mt-3 rounded-lg border border-white/[0.06] bg-[#0B0C10]">
                  <button
                    type="button"
                    aria-expanded={remoteExpanded}
                    aria-controls={remotePanelId}
                    onClick={() => setRemoteExpanded((open) => !open)}
                    className="flex min-h-[44px] sm:min-h-[34px] w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-xs font-medium text-[#F2F4F8] transition-colors hover:text-white"
                  >
                    <span className="flex min-w-0 items-center gap-1.5">
                      {remoteExpanded ? (
                        <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[#9CA3B2]" aria-hidden="true" />
                      ) : (
                        <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#9CA3B2]" aria-hidden="true" />
                      )}
                      <Cloud className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]" aria-hidden="true" />
                      <span className="truncate">Remote / Colab GPU Connect</span>
                    </span>
                    {systemStatus?.engine.allow_lan_engine && (
                      <Badge tone="accent">Remote</Badge>
                    )}
                  </button>

                  {remoteExpanded && (
                    <div
                      id={remotePanelId}
                      className="space-y-2.5 border-t border-white/[0.06] p-2.5"
                    >
                      <div className="space-y-1">
                        <label
                          htmlFor={remoteUrlInputId}
                          className="block text-[11px] font-medium text-[#9CA3B2]"
                        >
                          ComfyUI URL (Colab, Tunnel, or LAN)
                        </label>
                        <input
                          id={remoteUrlInputId}
                          type="url"
                          value={remoteUrlDraft}
                          onChange={(event) => {
                            const nextUrl = event.target.value;
                            setRemoteUrlDraft(nextUrl);
                            setRemoteTestResult(null);
                            setRemoteError(null);
                            if (
                              nextUrl.trim().length > 0 &&
                              /^https?:\/\//i.test(nextUrl.trim()) &&
                              !isLoopbackEngineUrl(nextUrl)
                            ) {
                              setAllowLanDraft(true);
                            }
                          }}
                          placeholder="https://xxxx.trycloudflare.com"
                          className="font-mono-tabular min-h-[40px] sm:min-h-[32px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#14171E] px-2.5 text-[11px] text-[#F2F4F8] placeholder:text-[#687083] focus:border-[#E05A2B]/65"
                        />
                      </div>

                      <label
                        htmlFor={remoteAllowLanId}
                        className="flex min-h-[36px] sm:min-h-[26px] cursor-pointer items-center gap-2 text-[11px] text-[#C8CEDB]"
                      >
                        <input
                          id={remoteAllowLanId}
                          type="checkbox"
                          checked={allowLanDraft}
                          onChange={(event) => {
                            setAllowLanDraft(event.target.checked);
                            setRemoteTestResult(null);
                            setRemoteError(null);
                          }}
                          className="h-3.5 w-3.5 shrink-0 rounded border-white/20 bg-[#14171E] accent-[#E05A2B]"
                        />
                        <span>Allow non-loopback / remote GPU URL</span>
                      </label>

                      <div className="grid grid-cols-2 gap-1.5">
                        <Button
                          variant="secondary"
                          size="sm"
                          loading={isTestingEngineConnection}
                          disabled={!onTestEngineConnection || isSavingRemoteEngine}
                          onClick={() => {
                            void handleTestRemoteUrl();
                          }}
                          leftIcon={<Plug className="h-3 w-3" aria-hidden="true" />}
                          className="rounded-lg border-white/[0.08] bg-[#171A21] text-[#F2F4F8] hover:border-white/[0.15] hover:bg-[#20242E]"
                        >
                          Test Connection
                        </Button>
                        <Button
                          variant="primary"
                          size="sm"
                          loading={isSavingRemoteEngine}
                          disabled={!onSaveRemoteEngine || isTestingEngineConnection}
                          onClick={() => {
                            void handleSaveRemoteUrl();
                          }}
                          className="rounded-lg"
                        >
                          Save & Connect
                        </Button>
                      </div>

                      {remoteTestResult && (
                        <div
                          role="status"
                          aria-live="polite"
                          className={[
                            "rounded-lg border px-2.5 py-2 text-[11px]",
                            remoteTestResult.reachable
                              ? "border-[#3FB97C]/30 bg-[#3FB97C]/10 text-[#E5F7EE]"
                              : "border-[#E04F5F]/35 bg-[#E04F5F]/10 text-[#F799A4]",
                          ].join(" ")}
                        >
                          {remoteTestResult.reachable ? (
                            <div className="space-y-0.5">
                              <div className="flex items-center justify-between gap-1.5 font-medium text-[#6FD9A1]">
                                <span className="inline-flex items-center gap-1">
                                  <CheckCircle2 className="h-3 w-3 shrink-0" aria-hidden="true" />
                                  <span>Reachable</span>
                                </span>
                                {remoteTestResult.latency_ms !== null && (
                                  <span className="font-mono-tabular">
                                    {remoteTestResult.latency_ms} ms
                                  </span>
                                )}
                              </div>
                              <p className="font-mono-tabular break-words text-[10px] text-[#E5F7EE]">
                                {remoteTestResult.gpu_name ?? "Remote GPU"}
                                {remoteTestResult.vram_total_mb !== null
                                  ? ` / ${formatGb(remoteTestResult.vram_total_mb)} GB VRAM`
                                  : ""}
                                {remoteTestResult.node_count !== null
                                  ? ` / ${remoteTestResult.node_count} nodes`
                                  : ""}
                              </p>
                            </div>
                          ) : (
                            <span className="break-words">
                              {remoteTestResult.error ?? "Remote engine is not reachable."}
                            </span>
                          )}
                        </div>
                      )}

                      {remoteError && (
                        <p
                          role="status"
                          className="rounded-lg border border-[#E04F5F]/35 bg-[#E04F5F]/10 px-2.5 py-1.5 text-[11px] text-[#F799A4]"
                        >
                          {remoteError}
                        </p>
                      )}
                    </div>
                  )}
                </div>

                {missingNodes.length > 0 && (
                  <div className="mt-3 rounded-lg border border-[#E2A93B]/30 bg-[#E2A93B]/10 px-3 py-2 text-[11px] text-[#F0C05E]">
                    Missing custom nodes: {missingNodes.join(", ")}
                  </div>
                )}

                <div className="mt-3 rounded-lg border border-white/[0.06] bg-[#0B0C10]">
                  <div className="flex items-center justify-between gap-2 px-2.5 py-1.5">
                    <button
                      type="button"
                      aria-expanded={logsExpanded}
                      aria-controls={logPanelId}
                      onClick={() => setLogsExpanded((open) => !open)}
                      className="inline-flex min-h-[44px] sm:min-h-[30px] items-center gap-1.5 text-xs font-medium text-[#F2F4F8] transition-colors hover:text-white"
                    >
                      {logsExpanded ? (
                        <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[#9CA3B2]" aria-hidden="true" />
                      ) : (
                        <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#9CA3B2]" aria-hidden="true" />
                      )}
                      <Terminal className="h-3.5 w-3.5 shrink-0 text-[#9CA3B2]" aria-hidden="true" />
                      <span>Engine Log Tail</span>
                    </button>

                    <Button
                      variant="ghost"
                      size="sm"
                      disabled={!onRefreshLogs || isLoadingEngineLogs}
                      onClick={() => {
                        setLogsExpanded(true);
                        onRefreshLogs?.();
                      }}
                      leftIcon={
                        <RefreshCw
                          className={[
                            "h-3 w-3",
                            isLoadingEngineLogs ? "animate-spin" : "",
                          ].join(" ")}
                          aria-hidden="true"
                        />
                      }
                      className="rounded-lg text-[#9CA3B2] hover:bg-white/[0.06] hover:text-[#F2F4F8]"
                    >
                      Refresh Logs
                    </Button>
                  </div>

                  {logsExpanded && (
                    <div id={logPanelId} className="border-t border-white/[0.06] p-2.5">
                      <pre className="font-mono-tabular max-h-32 overflow-y-auto whitespace-pre-wrap break-words text-[11px] leading-relaxed text-[#9CA3B2]">
                        {isLoadingEngineLogs && normalizedLogs.length === 0
                          ? "Loading engine logs..."
                          : normalizedLogs.length > 0
                            ? normalizedLogs
                            : "No engine log output available."}
                      </pre>
                    </div>
                  )}
                </div>

                {hardwareNotice && (
                  <p
                    role="status"
                    className="mt-3 rounded-lg border border-[#3FB97C]/30 bg-[#3FB97C]/10 px-3 py-2 text-[11px] text-[#6FD9A1]"
                  >
                    {hardwareNotice}
                  </p>
                )}

                <div className="mt-3.5 space-y-2 border-t border-white/[0.06] pt-3.5">
                  <div className="grid grid-cols-2 gap-2">
                    <Button
                      variant="secondary"
                      size="sm"
                      loading={isFlushingVram}
                      onClick={onFlushVram}
                      leftIcon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
                      className="rounded-lg border-white/[0.08] bg-[#171A21] text-[#F2F4F8] hover:border-white/[0.15] hover:bg-[#20242E]"
                    >
                      Flush VRAM Cache
                    </Button>
                    <Button
                      variant="secondary"
                      size="sm"
                      loading={isRestartingEngine}
                      onClick={onRestartEngine}
                      leftIcon={<RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />}
                      className="rounded-lg border-white/[0.08] bg-[#171A21] text-[#F2F4F8] hover:border-white/[0.15] hover:bg-[#20242E]"
                    >
                      Restart Engine
                    </Button>
                  </div>
                  <Button
                    variant="secondary"
                    size="sm"
                    fullWidth
                    onClick={() => {
                      setDiagnosticsPopoverOpen(false);
                      onOpenSetupWizard();
                    }}
                    leftIcon={<Settings className="h-3.5 w-3.5" aria-hidden="true" />}
                    className="rounded-lg border-white/[0.08] bg-[#171A21] text-[#F2F4F8] hover:border-white/[0.15] hover:bg-[#20242E]"
                  >
                    Setup Wizard
                  </Button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
