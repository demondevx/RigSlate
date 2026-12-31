import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cloud,
  Cpu,
  Download,
  Film,
  FolderOpen,
  HardDrive,
  Package,
  Plug,
  Server,
  X,
} from "lucide-react";
import {
  type KeyboardEvent as ReactKeyboardEvent,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  RigSlateApiError,
  getSystemStatus,
  testEngineConnection,
  updateSystemSettings,
} from "../../api/client";
import {
  type ModelStatus,
  downloadModel,
  listModels,
  listStarterPacks,
} from "../../api/modelsClient";
import type {
  HardwareTierId,
  RemoteEngineTestRequest,
  RemoteEngineTestResult,
  SettingsUpdate,
  SystemStatus,
} from "../../types/api";
import { Button } from "../ui/Button";
import { ErrorBanner } from "../ui/ErrorBanner";

export interface SetupWizardModalProps {
  open: boolean;
  onClose?: () => void;
  onComplete?: (updatedStatus: SystemStatus) => void;
  systemStatus?: SystemStatus | null;
  allowDismiss?: boolean;
}

interface TierOptionMeta {
  id: HardwareTierId;
  rank: number;
  label: string;
  minVramGb: number;
  resolution: string;
  quantization: string;
  summary: string;
}

interface UiErrorState {
  errorCode: string;
  message: string;
  primaryAction?: string;
  diagnosticDetails?: string | Record<string, unknown>;
}

type SetupEngineMode = "local" | "remote" | "mock";

const DEFAULT_LOCAL_ENGINE_URL = "http://127.0.0.1:8188";
const MINIMUM_LOCAL_VRAM_MB = 8192;
const BYTES_PER_MIB = 1024 * 1024;
const BYTES_PER_GIB = 1024 * 1024 * 1024;

const TIER_META_BY_ID: Record<HardwareTierId, TierOptionMeta> = {
  tier_low_8g: {
    id: "tier_low_8g",
    rank: 0,
    label: "Low VRAM (8-10 GB)",
    minVramGb: 8,
    resolution: "480p (832x480)",
    quantization: "GGUF Q4_K_M",
    summary: "Wan 2.2 5B with CPU text offload and tiled VAE decode",
  },
  tier_mid_12g: {
    id: "tier_mid_12g",
    rank: 1,
    label: "Mid VRAM (11-15 GB)",
    minVramGb: 12,
    resolution: "480p (832x480)",
    quantization: "GGUF Q5_K_M",
    summary: "Wan 2.2 14B quantized with block swap and TeaCache",
  },
  tier_std_16g: {
    id: "tier_std_16g",
    rank: 2,
    label: "Standard VRAM (16-20 GB)",
    minVramGb: 16,
    resolution: "720p (1280x720)",
    quantization: "FP8 E4M3FN",
    summary: "Wan 2.2 14B FP8 with tiled VAE decode and Uni3C support",
  },
  tier_pro_24g: {
    id: "tier_pro_24g",
    rank: 3,
    label: "Pro VRAM (24 GB+)",
    minVramGb: 24,
    resolution: "720p+ (1280x720)",
    quantization: "FP8 / BF16",
    summary: "Full-res Wan 2.2 14B, Uni3C, ReCamMaster, Upscaler, and RIFE",
  },
};

const TIER_OPTIONS: readonly TierOptionMeta[] = [
  TIER_META_BY_ID.tier_low_8g,
  TIER_META_BY_ID.tier_mid_12g,
  TIER_META_BY_ID.tier_std_16g,
  TIER_META_BY_ID.tier_pro_24g,
];

function formatVramGbFromMb(mb: number): string {
  return (Math.max(0, mb) / 1024).toFixed(1);
}

function formatGiB(bytes: number): string {
  const safe = Math.max(0, Number.isFinite(bytes) ? bytes : 0);
  if (safe < BYTES_PER_GIB) {
    return `${(safe / BYTES_PER_MIB).toFixed(0)} MiB`;
  }
  return `${(safe / BYTES_PER_GIB).toFixed(2)} GiB`;
}

function formatLicenseLabel(license: string): string {
  if (license === "Apache-2.0") {
    return "Apache 2.0";
  }
  return license;
}

function validateStoragePath(raw: string, label: string): string | null {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return `${label} cannot be empty.`;
  }
  const segments = trimmed.split(/[\\/]+/);
  if (segments.includes("..")) {
    return `${label} cannot contain parent directory traversal (..).`;
  }
  return null;
}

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

function validateEngineUrlInput(raw: string): string | null {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return "Engine URL cannot be empty.";
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return "Engine URL must start with http:// or https://.";
    }
    if (!parsed.hostname) {
      return "Engine URL must include a valid host.";
    }
    return null;
  } catch {
    return "Enter a valid engine URL starting with http:// or https://.";
  }
}

function deriveInitialEngineMode(status: SystemStatus): SetupEngineMode {
  if (status.engine.engine_id === "mock") {
    return "mock";
  }
  if (status.engine.allow_lan_engine || !isLoopbackEngineUrl(status.engine.url)) {
    return "remote";
  }
  return "local";
}

function checkBelowMinimumVram(status: SystemStatus | null): boolean {
  if (!status) {
    return false;
  }
  const { hardware } = status;
  return Boolean(
    hardware.below_minimum_vram ||
      (hardware.vram_total_mb > 0 && hardware.vram_total_mb < MINIMUM_LOCAL_VRAM_MB),
  );
}

function normalizeError(error: unknown): UiErrorState {
  if (error instanceof RigSlateApiError) {
    return {
      errorCode: error.errorCode,
      message: error.message,
      primaryAction: error.primaryAction || "Check Settings",
      diagnosticDetails: error.diagnosticDetail ?? {
        error_code: error.errorCode,
        status: error.status,
        message: error.message,
      },
    };
  }
  if (error instanceof Error) {
    return {
      errorCode: "SETUP_FAILED",
      message: error.message,
      primaryAction: "Retry",
      diagnosticDetails: error.stack ?? error.message,
    };
  }
  return {
    errorCode: "SETUP_FAILED",
    message: "Unable to save workstation setup.",
    primaryAction: "Retry",
  };
}

export function SetupWizardModal({
  open,
  onClose,
  onComplete,
  systemStatus: externalSystemStatus,
  allowDismiss,
}: SetupWizardModalProps) {
  const queryClient = useQueryClient();
  const titleId = useId();
  const descriptionId = useId();
  const remotePanelId = useId();
  const remoteUrlId = useId();
  const allowLanCheckboxId = useId();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const remoteSectionRef = useRef<HTMLElement | null>(null);
  const remoteUrlInputRef = useRef<HTMLInputElement | null>(null);
  const initializedForOpenRef = useRef(false);

  const [selectedTier, setSelectedTier] = useState<HardwareTierId>("tier_mid_12g");
  const [projectsRoot, setProjectsRoot] = useState("");
  const [modelsDir, setModelsDir] = useState("");
  const [engineMode, setEngineMode] = useState<SetupEngineMode>("local");
  const [engineUrl, setEngineUrl] = useState(DEFAULT_LOCAL_ENGINE_URL);
  const [allowLanEngine, setAllowLanEngine] = useState(false);
  const [remoteSectionExpanded, setRemoteSectionExpanded] = useState(false);
  const [engineSettingsEdited, setEngineSettingsEdited] = useState(false);
  const [connectionTestResult, setConnectionTestResult] =
    useState<RemoteEngineTestResult | null>(null);
  const [connectionTestError, setConnectionTestError] = useState<string | null>(null);
  const [confirmLowDiskDownload, setConfirmLowDiskDownload] = useState(false);
  const [bannerError, setBannerError] = useState<UiErrorState | null>(null);
  const [downloadNotice, setDownloadNotice] = useState<string | null>(null);
  const [downloadingPack, setDownloadingPack] = useState(false);

  const systemStatusQuery = useQuery({
    queryKey: ["system-status"],
    queryFn: ({ signal }) => getSystemStatus(signal),
    enabled: open && externalSystemStatus === undefined,
  });

  const starterPacksQuery = useQuery({
    queryKey: ["models", "starter-packs"],
    queryFn: ({ signal }) => listStarterPacks(signal),
    enabled: open,
  });

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: ({ signal }) => listModels(undefined, signal),
    enabled: open,
  });

  const effectiveSystemStatus = externalSystemStatus ?? systemStatusQuery.data ?? null;
  const canDismiss = allowDismiss ?? Boolean(onClose);

  useEffect(() => {
    if (!open) {
      initializedForOpenRef.current = false;
      setBannerError(null);
      setDownloadNotice(null);
      setConnectionTestResult(null);
      setConnectionTestError(null);
      setConfirmLowDiskDownload(false);
      setEngineSettingsEdited(false);
      return;
    }

    if (effectiveSystemStatus && !initializedForOpenRef.current) {
      const initialMode = deriveInitialEngineMode(effectiveSystemStatus);
      const belowMin = checkBelowMinimumVram(effectiveSystemStatus);
      setSelectedTier(effectiveSystemStatus.hardware.active_tier);
      setProjectsRoot(effectiveSystemStatus.projects_root);
      setModelsDir(effectiveSystemStatus.models_dir);
      setEngineMode(initialMode);
      setEngineUrl(effectiveSystemStatus.engine.url || DEFAULT_LOCAL_ENGINE_URL);
      setAllowLanEngine(
        Boolean(effectiveSystemStatus.engine.allow_lan_engine) ||
          initialMode === "remote",
      );
      setRemoteSectionExpanded(
        belowMin ||
          Boolean(effectiveSystemStatus.engine.allow_lan_engine) ||
          initialMode === "remote",
      );
      setEngineSettingsEdited(false);
      setConnectionTestResult(null);
      setConnectionTestError(null);
      setConfirmLowDiskDownload(false);
      initializedForOpenRef.current = true;
    }
  }, [open, effectiveSystemStatus]);

  useEffect(() => {
    if (!open) {
      return;
    }
    dialogRef.current?.focus();
  }, [open]);

  const modelsById = useMemo(() => {
    const map = new Map<string, ModelStatus>();
    for (const model of modelsQuery.data ?? []) {
      map.set(model.model_id, model);
    }
    return map;
  }, [modelsQuery.data]);

  const selectedPack = useMemo(() => {
    const packs = starterPacksQuery.data ?? [];
    return packs.find((pack) => pack.tier_id === selectedTier) ?? null;
  }, [starterPacksQuery.data, selectedTier]);

  const selectedPackModels = useMemo(() => {
    if (!selectedPack) {
      return [];
    }
    return selectedPack.model_ids.map((id) => ({
      modelId: id,
      model: modelsById.get(id) ?? null,
    }));
  }, [selectedPack, modelsById]);

  const testConnectionMutation = useMutation({
    mutationFn: (payload: RemoteEngineTestRequest) => testEngineConnection(payload),
    onSuccess: (result) => {
      setConnectionTestError(null);
      setConnectionTestResult(result);
    },
    onError: (error) => {
      setConnectionTestResult(null);
      setConnectionTestError(normalizeError(error).message);
    },
  });

  const saveSettingsMutation = useMutation({
    mutationFn: (payload: SettingsUpdate) => updateSystemSettings(payload),
    onSuccess: (updatedStatus) => {
      setBannerError(null);
      void queryClient.invalidateQueries({ queryKey: ["system-status"] });
      void queryClient.invalidateQueries({ queryKey: ["models"] });
      void queryClient.invalidateQueries({ queryKey: ["presets"] });
      onComplete?.(updatedStatus);
      onClose?.();
    },
    onError: (error) => {
      setBannerError(normalizeError(error));
    },
  });

  if (!open) {
    return null;
  }

  const hardware = effectiveSystemStatus?.hardware ?? null;
  const isBelowMinimumVram = checkBelowMinimumVram(effectiveSystemStatus);
  const detectedTier: HardwareTierId = hardware?.detected_tier ?? "tier_low_8g";
  const detectedTierMeta = TIER_META_BY_ID[detectedTier];
  const selectedTierMeta = TIER_META_BY_ID[selectedTier];
  const isOverridingAboveDetected =
    hardware !== null && selectedTierMeta.rank > detectedTierMeta.rank;
  const isOverridingTier = hardware !== null && selectedTier !== detectedTier;
  const hasWddmHeadroom =
    hardware !== null &&
    hardware.vram_total_mb > 0 &&
    hardware.effective_vram_mb < hardware.vram_total_mb;

  const packTotalGiBNum = selectedPack
    ? selectedPack.total_size_bytes > 0
      ? selectedPack.total_size_bytes / BYTES_PER_GIB
      : selectedPack.total_size_gb
    : null;
  const packTotalGiB = packTotalGiBNum !== null ? packTotalGiBNum.toFixed(2) : null;
  const diskBelowPackSize =
    hardware !== null &&
    packTotalGiBNum !== null &&
    hardware.disk_free_gb < packTotalGiBNum;
  const diskBelowRecommended =
    hardware !== null &&
    selectedPack !== null &&
    hardware.disk_free_gb < selectedPack.recommended_free_disk_gb;

  const belowMinimumWarningCopy =
    hardware?.minimum_vram_warning && hardware.minimum_vram_warning.trim().length > 0
      ? hardware.minimum_vram_warning
      : hardware && hardware.vram_total_mb > 0
        ? `Local video rendering requires at least 8 GB VRAM. Detected ${hardware.gpu_name} (${formatVramGbFromMb(hardware.vram_total_mb)} GB) may run slowly or hit CUDA_OOM locally. Switch to Mock Preview Mode or connect a Remote / Colab GPU.`
        : "Local video rendering requires at least 8 GB VRAM. No 8 GB+ local CUDA GPU was detected. Switch to Mock Preview Mode or connect a Remote / Colab GPU.";

  const missingPackModelIds = selectedPack
    ? selectedPack.model_ids.filter((id) => {
        const model = modelsById.get(id);
        if (!model) {
          return true;
        }
        return (
          !model.installed &&
          model.status !== "queued" &&
          model.status !== "downloading" &&
          model.status !== "verifying"
        );
      })
    : [];

  const activePackDownloadCount = selectedPack
    ? selectedPack.model_ids.filter((id) => {
        const model = modelsById.get(id);
        return (
          model?.status === "queued" ||
          model?.status === "downloading" ||
          model?.status === "verifying"
        );
      }).length
    : 0;

  const buildValidatedPaths = (): { projectsRoot: string; modelsDir: string } | null => {
    const projectsErr = validateStoragePath(projectsRoot, "Projects Directory");
    if (projectsErr) {
      setBannerError({
        errorCode: "INVALID_PATH",
        message: projectsErr,
        primaryAction: "Fix Path",
      });
      return null;
    }
    const modelsErr = validateStoragePath(modelsDir, "Model Cache Directory");
    if (modelsErr) {
      setBannerError({
        errorCode: "INVALID_PATH",
        message: modelsErr,
        primaryAction: "Fix Path",
      });
      return null;
    }
    return {
      projectsRoot: projectsRoot.trim(),
      modelsDir: modelsDir.trim(),
    };
  };

  const handleSelectEngineMode = (nextMode: SetupEngineMode) => {
    setEngineMode(nextMode);
    setEngineSettingsEdited(true);
    setConnectionTestResult(null);
    setConnectionTestError(null);
    if (nextMode === "remote") {
      setAllowLanEngine(true);
      setRemoteSectionExpanded(true);
    } else if (nextMode === "local") {
      setAllowLanEngine(false);
      if (!isLoopbackEngineUrl(engineUrl)) {
        setEngineUrl(DEFAULT_LOCAL_ENGINE_URL);
      }
    } else {
      setAllowLanEngine(false);
    }
  };

  const handleFocusRemoteGpuSection = () => {
    setRemoteSectionExpanded(true);
    setEngineMode("remote");
    setAllowLanEngine(true);
    setEngineSettingsEdited(true);
    requestAnimationFrame(() => {
      remoteSectionRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
      remoteUrlInputRef.current?.focus();
    });
  };

  const handleSwitchToMockPreview = () => {
    setBannerError(null);
    const payload: SettingsUpdate = {
      managed_engine: false,
      allow_lan_engine: false,
      setup_completed: true,
    };
    const trimmedProjects = projectsRoot.trim();
    const trimmedModels = modelsDir.trim();
    if (
      trimmedProjects.length > 0 &&
      validateStoragePath(trimmedProjects, "Projects Directory") === null
    ) {
      payload.projects_root = trimmedProjects;
    }
    if (
      trimmedModels.length > 0 &&
      validateStoragePath(trimmedModels, "Model Cache Directory") === null
    ) {
      payload.models_dir = trimmedModels;
    }
    saveSettingsMutation.mutate(payload);
  };

  const handleTestRemoteConnection = () => {
    setConnectionTestError(null);
    const urlError = validateEngineUrlInput(engineUrl);
    if (urlError) {
      setConnectionTestResult(null);
      setConnectionTestError(urlError);
      return;
    }
    const trimmedUrl = engineUrl.trim();
    const requiresLan = !isLoopbackEngineUrl(trimmedUrl);
    const effectiveAllowLan = allowLanEngine || requiresLan;
    if (requiresLan && !allowLanEngine) {
      setAllowLanEngine(true);
    }
    testConnectionMutation.mutate({
      engine_url: trimmedUrl,
      allow_lan_engine: effectiveAllowLan,
    });
  };

  const handleSaveAndConnectRemote = () => {
    setBannerError(null);
    const paths = buildValidatedPaths();
    if (!paths) {
      return;
    }
    const urlError = validateEngineUrlInput(engineUrl);
    if (urlError) {
      setConnectionTestError(urlError);
      setBannerError({
        errorCode: "INVALID_ENGINE_URL",
        message: urlError,
        primaryAction: "Check Engine URL",
      });
      return;
    }
    const trimmedUrl = engineUrl.trim();
    const payload: SettingsUpdate = {
      projects_root: paths.projectsRoot,
      models_dir: paths.modelsDir,
      engine_url: trimmedUrl,
      allow_lan_engine: true,
      managed_engine: false,
      hardware_tier_override: isOverridingTier ? selectedTier : null,
      setup_completed: true,
    };
    if (!isOverridingTier) {
      payload.clear_tier_override = true;
    }
    saveSettingsMutation.mutate(payload);
  };

  const handleSaveAndOpen = () => {
    setBannerError(null);
    const paths = buildValidatedPaths();
    if (!paths) {
      return;
    }

    const payload: SettingsUpdate = {
      projects_root: paths.projectsRoot,
      models_dir: paths.modelsDir,
      hardware_tier_override: isOverridingTier ? selectedTier : null,
      setup_completed: true,
    };
    if (!isOverridingTier) {
      payload.clear_tier_override = true;
    }

    if (engineMode === "remote") {
      const urlError = validateEngineUrlInput(engineUrl);
      if (urlError) {
        setConnectionTestError(urlError);
        setBannerError({
          errorCode: "INVALID_ENGINE_URL",
          message: urlError,
          primaryAction: "Check Engine URL",
        });
        return;
      }
      const trimmedUrl = engineUrl.trim();
      payload.engine_url = trimmedUrl;
      payload.allow_lan_engine = allowLanEngine || !isLoopbackEngineUrl(trimmedUrl);
      payload.managed_engine = false;
    } else if (engineMode === "mock" && engineSettingsEdited) {
      payload.managed_engine = false;
      payload.allow_lan_engine = false;
    } else if (engineMode === "local" && engineSettingsEdited) {
      const trimmedUrl = engineUrl.trim() || DEFAULT_LOCAL_ENGINE_URL;
      const urlError = validateEngineUrlInput(trimmedUrl);
      if (urlError) {
        setConnectionTestError(urlError);
        setBannerError({
          errorCode: "INVALID_ENGINE_URL",
          message: urlError,
          primaryAction: "Check Engine URL",
        });
        return;
      }
      payload.engine_url = trimmedUrl;
      payload.allow_lan_engine = false;
      payload.managed_engine = true;
    }

    saveSettingsMutation.mutate(payload);
  };

  const handleDownloadStarterPack = async (bypassDiskGate = false) => {
    if (!selectedPack || missingPackModelIds.length === 0) {
      return;
    }
    if (diskBelowPackSize && !bypassDiskGate) {
      setConfirmLowDiskDownload(true);
      return;
    }
    setConfirmLowDiskDownload(false);
    setBannerError(null);
    setDownloadNotice(null);

    const paths = buildValidatedPaths();
    if (!paths) {
      return;
    }

    setDownloadingPack(true);
    try {
      // Persist edited storage paths before queuing downloads so weights write to the chosen drive.
      const pathsChanged =
        effectiveSystemStatus !== null &&
        (paths.modelsDir !== effectiveSystemStatus.models_dir ||
          paths.projectsRoot !== effectiveSystemStatus.projects_root);

      if (pathsChanged) {
        const preSavePayload: SettingsUpdate = {
          projects_root: paths.projectsRoot,
          models_dir: paths.modelsDir,
          hardware_tier_override: isOverridingTier ? selectedTier : null,
        };
        if (!isOverridingTier) {
          preSavePayload.clear_tier_override = true;
        }
        await updateSystemSettings(preSavePayload);
        void queryClient.invalidateQueries({ queryKey: ["system-status"] });
      }

      let queuedCount = 0;
      let firstError: unknown = null;
      for (const modelId of missingPackModelIds) {
        try {
          await downloadModel(modelId);
          queuedCount += 1;
        } catch (error: unknown) {
          if (firstError === null) {
            firstError = error;
          }
        }
      }

      void queryClient.invalidateQueries({ queryKey: ["models"] });
      if (queuedCount > 0) {
        setDownloadNotice(
          `Queued ${queuedCount} ${
            queuedCount === 1 ? "file" : "files"
          } for ${selectedPack.name}. You can open the studio while transfers finish in the background.`,
        );
      }
      if (firstError !== null) {
        setBannerError(normalizeError(firstError));
      }
    } catch (error: unknown) {
      setBannerError(normalizeError(error));
    } finally {
      setDownloadingPack(false);
    }
  };

  const handleDialogKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape" && canDismiss && onClose) {
      event.stopPropagation();
      onClose();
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

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#050608]/85 p-3 backdrop-blur-md sm:p-6"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && canDismiss && onClose) {
          onClose();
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
        className="flex max-h-[92vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#111318] text-[#F2F4F8] shadow-2xl shadow-black/70 outline-none"
      >
        {/* Modal Header */}
        <header className="flex shrink-0 items-start justify-between gap-4 border-b border-white/[0.06] bg-[#0D0F14]/90 px-5 py-4 sm:px-6">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2.5">
              <h2
                id={titleId}
                className="text-sm font-semibold tracking-[-0.01em] text-[#F2F4F8]"
              >
                Workstation Hardware & Storage Setup
              </h2>
              <span className="font-mono-tabular inline-flex items-center rounded-full border border-white/[0.08] bg-white/[0.04] px-2.5 py-0.5 text-[10px] font-medium uppercase tracking-[0.06em] text-[#949BAE]">
                {engineMode === "remote"
                  ? "Remote / Colab GPU"
                  : engineMode === "mock"
                    ? "Mock Preview"
                    : "Local Only"}
              </span>
            </div>
            <p id={descriptionId} className="mt-1 text-xs leading-relaxed text-[#949BAE]">
              Confirm detected GPU execution tier, local storage directories, and starter weight
              budget before downloading any files.
            </p>
          </div>

          {canDismiss && onClose && (
            <Button
              variant="ghost"
              size="sm"
              onClick={onClose}
              aria-label="Close setup wizard"
              className="min-w-[44px] sm:min-w-[34px] shrink-0 rounded-xl px-2 text-[#949BAE] enabled:hover:bg-white/[0.08] enabled:hover:text-[#F2F4F8]"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </Button>
          )}
        </header>

        {/* Scrollable 3-Section Body */}
        <div className="flex-1 space-y-5 overflow-y-auto overflow-x-hidden p-5 sm:p-6">
          {bannerError && (
            <ErrorBanner
              errorCode={bannerError.errorCode}
              message={bannerError.message}
              primaryAction={bannerError.primaryAction}
              onAction={() => setBannerError(null)}
              onDismiss={() => setBannerError(null)}
              diagnosticDetails={bannerError.diagnosticDetails}
              className="rounded-xl"
            />
          )}

          {downloadNotice && (
            <div
              role="status"
              aria-live="polite"
              className="flex items-start gap-2.5 rounded-xl border border-[#3FB97C]/25 bg-[#3FB97C]/[0.08] px-4 py-3 text-xs text-[#E5F7EE]"
            >
              <CheckCircle2
                className="mt-0.5 h-4 w-4 shrink-0 text-[#3FB97C]"
                aria-hidden="true"
              />
              <span>{downloadNotice}</span>
            </div>
          )}

          {/* Below-8-GB GPU Guidance Banner */}
          {isBelowMinimumVram && hardware && (
            <div
              role="alert"
              className="space-y-3 rounded-2xl border border-[#E2A93B]/40 border-l-[3px] border-l-[#E2A93B] bg-[#1E1910] p-4 text-xs"
            >
              <div className="flex items-start gap-2.5">
                <AlertTriangle
                  className="mt-0.5 h-4 w-4 shrink-0 text-[#E2A93B]"
                  aria-hidden="true"
                />
                <div className="min-w-0 space-y-1">
                  <p className="font-semibold text-[#F4CA6E]">
                    Local GPU Below 8 GB VRAM Minimum
                  </p>
                  <p className="leading-relaxed text-[#E5E8F0]">
                    {belowMinimumWarningCopy}
                  </p>
                </div>
              </div>

              <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center">
                <Button
                  variant="primary"
                  size="sm"
                  onClick={handleFocusRemoteGpuSection}
                  leftIcon={<Cloud className="h-3.5 w-3.5" aria-hidden="true" />}
                  className="w-full rounded-xl sm:w-auto"
                >
                  Connect Remote / Colab GPU
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  loading={saveSettingsMutation.isPending}
                  onClick={handleSwitchToMockPreview}
                  className="w-full rounded-xl border-[#E2A93B]/30 bg-[#0B0C10]/80 text-[#F2F4F8] enabled:hover:border-[#E2A93B]/50 enabled:hover:bg-[#14171E] sm:w-auto"
                >
                  Switch to Mock Preview Mode
                </Button>
              </div>
            </div>
          )}

          {/* Section 1: Detected Hardware & Execution Tier */}
          <section
            aria-labelledby="setup-section-hardware"
            className="space-y-4 rounded-2xl border border-white/[0.06] bg-[#151821] p-4 sm:p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-[#E05A2B]" aria-hidden="true" />
                <h3
                  id="setup-section-hardware"
                  className="text-xs font-semibold uppercase tracking-[0.07em] text-[#F2F4F8]"
                >
                  1. Detected Hardware & Execution Tier
                </h3>
              </div>
              {hardware && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#3FB97C]/25 bg-[#3FB97C]/10 px-2.5 py-0.5 text-[11px] font-medium text-[#6FD9A1]">
                  <span className="h-1.5 w-1.5 rounded-full bg-[#3FB97C]" aria-hidden="true" />
                  Recommended: {detectedTierMeta.label}
                </span>
              )}
            </div>

            {hardware ? (
              <div className="grid grid-cols-1 divide-y divide-white/[0.06] overflow-hidden rounded-xl border border-white/[0.06] bg-[#0B0C10] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x">
                <div className="min-w-0 px-3.5 py-3 sm:border-b sm:border-r sm:border-white/[0.06] lg:border-b-0 lg:border-r-0">
                  <span className="block text-[10px] font-medium uppercase tracking-[0.06em] text-[#7D8599]">
                    GPU Device
                  </span>
                  <p
                    className="mt-1 truncate text-xs font-semibold text-[#F2F4F8]"
                    title={hardware.gpu_name}
                  >
                    {hardware.gpu_name}
                  </p>
                  <p className="mt-0.5 font-mono-tabular text-[11px] text-[#949BAE]">
                    {hardware.platform}
                  </p>
                </div>

                <div className="min-w-0 px-3.5 py-3 sm:border-b sm:border-white/[0.06] lg:border-b-0">
                  <span className="block text-[10px] font-medium uppercase tracking-[0.06em] text-[#7D8599]">
                    VRAM Total / Effective
                  </span>
                  <p className="mt-1 font-mono-tabular text-xs font-semibold text-[#F2F4F8]">
                    {formatVramGbFromMb(hardware.vram_total_mb)} GB /{" "}
                    {formatVramGbFromMb(hardware.effective_vram_mb)} GB
                  </p>
                  <p className="mt-0.5 text-[11px] text-[#949BAE]">
                    {hasWddmHeadroom ? "15% WDDM headroom" : "Direct VRAM budget"}
                  </p>
                </div>

                <div className="min-w-0 px-3.5 py-3 sm:border-r sm:border-white/[0.06] lg:border-r-0">
                  <span className="block text-[10px] font-medium uppercase tracking-[0.06em] text-[#7D8599]">
                    Host Memory
                  </span>
                  <p className="mt-1 font-mono-tabular text-xs font-semibold text-[#F2F4F8]">
                    {hardware.ram_total_gb.toFixed(1)} GB RAM
                  </p>
                  <p className="mt-0.5 font-mono-tabular text-[11px] text-[#949BAE]">
                    {hardware.disk_free_gb.toFixed(1)} GB disk free
                  </p>
                </div>

                <div className="min-w-0 px-3.5 py-3">
                  <span className="block text-[10px] font-medium uppercase tracking-[0.06em] text-[#7D8599]">
                    Media Toolchain
                  </span>
                  <div className="mt-1 flex items-center gap-1.5 text-xs font-semibold">
                    <span
                      className={`h-2 w-2 shrink-0 rounded-full ${
                        hardware.ffmpeg_available ? "bg-[#3FB97C]" : "bg-[#E2A93B]"
                      }`}
                      aria-hidden="true"
                    />
                    <span
                      className={
                        hardware.ffmpeg_available ? "text-[#6FD9A1]" : "text-[#F0C05E]"
                      }
                    >
                      {hardware.ffmpeg_available ? "FFmpeg Ready" : "FFmpeg Missing"}
                    </span>
                  </div>
                  <p className="mt-0.5 flex items-center gap-1 text-[11px] text-[#949BAE]">
                    <Film className="h-3 w-3 shrink-0" aria-hidden="true" />
                    <span>{hardware.ffprobe_available ? "FFprobe detected" : "FFprobe missing"}</span>
                  </p>
                </div>
              </div>
            ) : (
              <div className="rounded-xl border border-white/[0.06] bg-[#0B0C10] px-4 py-3 text-xs text-[#949BAE]">
                Probing local GPU, system RAM, disk headroom, and FFmpeg status...
              </div>
            )}

            {/* Manual Tier Override Native Select */}
            <div className="space-y-2 pt-0.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label
                  htmlFor="setup-tier-override"
                  className="text-xs font-medium text-[#E5E8F0]"
                >
                  Execution Tier Profile
                </label>
                <span className="font-mono-tabular text-[11px] text-[#949BAE]">
                  {selectedTierMeta.resolution} / {selectedTierMeta.quantization}
                </span>
              </div>

              <select
                id="setup-tier-override"
                value={selectedTier}
                onChange={(event) => {
                  setSelectedTier(event.target.value as HardwareTierId);
                  setDownloadNotice(null);
                  setConfirmLowDiskDownload(false);
                }}
                className="min-h-[44px] sm:min-h-[40px] w-full rounded-xl border border-white/[0.08] bg-[#0B0C10] px-3.5 py-2 text-xs font-medium text-[#F2F4F8] transition-colors hover:border-white/[0.16] focus:border-[#E05A2B]/65"
              >
                {TIER_OPTIONS.map((option) => (
                  <option
                    key={option.id}
                    value={option.id}
                    className="bg-[#111318] text-[#F2F4F8]"
                  >
                    {option.label}
                    {option.id === detectedTier ? " (Recommended)" : ""} - {option.resolution} (
                    {option.quantization})
                  </option>
                ))}
              </select>

              <p className="text-[11px] text-[#949BAE]">{selectedTierMeta.summary}.</p>

              {/* Visible Amber VRAM Warning When Overriding Above Detected Tier */}
              {isOverridingAboveDetected && hardware && (
                <div
                  role="alert"
                  className="flex items-start gap-2.5 rounded-xl border border-[#E2A93B]/35 border-l-[3px] border-l-[#E2A93B] bg-[#1E1910] px-3.5 py-3 text-xs"
                >
                  <AlertTriangle
                    className="mt-0.5 h-4 w-4 shrink-0 text-[#E2A93B]"
                    aria-hidden="true"
                  />
                  <div className="min-w-0 space-y-0.5">
                    <p className="font-semibold text-[#F0C05E]">
                      VRAM Warning: Selected tier exceeds detected GPU budget
                    </p>
                    <p className="leading-relaxed text-[#E5E8F0]/90">
                      {selectedTierMeta.label} expects at least {selectedTierMeta.minVramGb} GB
                      VRAM, above your detected {detectedTierMeta.label} profile (
                      {formatVramGbFromMb(hardware.effective_vram_mb)} GB effective VRAM). Renders
                      may trigger CUDA_OOM unless you revert to the recommended tier.
                    </p>
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Remote / Colab GPU Connect Section */}
          <section
            ref={remoteSectionRef}
            aria-labelledby="setup-section-remote-gpu"
            className="overflow-hidden rounded-2xl border border-white/[0.06] bg-[#151821]"
          >
            <button
              type="button"
              aria-expanded={remoteSectionExpanded}
              aria-controls={remotePanelId}
              onClick={() => setRemoteSectionExpanded((expanded) => !expanded)}
              className="flex min-h-[48px] w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-white/[0.02] sm:px-5"
            >
              <div className="flex min-w-0 items-center gap-2">
                {remoteSectionExpanded ? (
                  <ChevronDown
                    className="h-4 w-4 shrink-0 text-[#949BAE]"
                    aria-hidden="true"
                  />
                ) : (
                  <ChevronRight
                    className="h-4 w-4 shrink-0 text-[#949BAE]"
                    aria-hidden="true"
                  />
                )}
                <Cloud className="h-4 w-4 shrink-0 text-[#E05A2B]" aria-hidden="true" />
                <h3
                  id="setup-section-remote-gpu"
                  className="truncate text-xs font-semibold uppercase tracking-[0.07em] text-[#F2F4F8]"
                >
                  Remote / Colab GPU Connect
                </h3>
              </div>

              <span className="font-mono-tabular shrink-0 rounded-full border border-white/[0.08] bg-[#0B0C10] px-2.5 py-0.5 text-[11px] text-[#949BAE]">
                {engineMode === "remote"
                  ? "Remote ComfyUI"
                  : engineMode === "mock"
                    ? "Mock Preview"
                    : "Local ComfyUI"}
              </span>
            </button>

            {remoteSectionExpanded && (
              <div
                id={remotePanelId}
                className="space-y-4 border-t border-white/[0.06] p-4 sm:p-5"
              >
                <div className="space-y-2">
                  <span className="block text-xs font-medium text-[#E5E8F0]">
                    Engine Mode
                  </span>
                  <div
                    role="group"
                    aria-label="Inference engine mode"
                    className="grid grid-cols-1 gap-1.5 rounded-xl border border-white/[0.06] bg-[#0B0C10] p-1 sm:grid-cols-3"
                  >
                    {(
                      [
                        { id: "local", label: "Local ComfyUI" },
                        { id: "remote", label: "Remote / Colab ComfyUI" },
                        { id: "mock", label: "Mock Preview" },
                      ] as ReadonlyArray<{ id: SetupEngineMode; label: string }>
                    ).map((option) => {
                      const active = engineMode === option.id;
                      return (
                        <button
                          key={option.id}
                          type="button"
                          aria-pressed={active}
                          onClick={() => handleSelectEngineMode(option.id)}
                          className={[
                            "min-h-[44px] sm:min-h-[34px] rounded-lg px-3 text-xs font-medium transition-all",
                            active
                              ? "bg-[#222631] text-[#F2F4F8] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)] ring-1 ring-[#E05A2B]/40"
                              : "text-[#949BAE] hover:bg-white/[0.04] hover:text-[#F2F4F8]",
                          ].join(" ")}
                        >
                          {option.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {engineMode === "mock" ? (
                  <div className="rounded-xl border border-white/[0.06] bg-[#0B0C10] px-3.5 py-3 text-xs leading-relaxed text-[#C7CCD9]">
                    {effectiveSystemStatus?.engine.engine_id === "mock"
                      ? "Mock Preview mode is active for this session. You can test shots, camera presets, timeline assembly, and simulated renders without a GPU."
                      : "Selecting Mock Preview disables local ComfyUI auto-start and lets you open Studio immediately. To run simulated preview renders on a machine without an 8 GB GPU, start RigSlate with rigslate --engine mock."}
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="min-w-0 space-y-1.5">
                      <label
                        htmlFor={remoteUrlId}
                        className="block text-xs font-medium text-[#E5E8F0]"
                      >
                        {engineMode === "remote"
                          ? "Remote ComfyUI Endpoint URL"
                          : "Local ComfyUI Endpoint URL"}
                      </label>
                      <input
                        ref={remoteUrlInputRef}
                        id={remoteUrlId}
                        type="url"
                        value={engineUrl}
                        onChange={(event) => {
                          const nextUrl = event.target.value;
                          setEngineUrl(nextUrl);
                          setEngineSettingsEdited(true);
                          setConnectionTestResult(null);
                          setConnectionTestError(null);
                          if (
                            nextUrl.trim().length > 0 &&
                            /^https?:\/\//i.test(nextUrl.trim()) &&
                            !isLoopbackEngineUrl(nextUrl)
                          ) {
                            setAllowLanEngine(true);
                            setEngineMode("remote");
                          }
                        }}
                        placeholder="https://your-colab-tunnel.trycloudflare.com"
                        className="font-mono-tabular min-h-[44px] sm:min-h-[40px] w-full min-w-0 rounded-xl border border-white/[0.08] bg-[#0B0C10] px-3.5 text-xs text-[#F2F4F8] placeholder:text-[#687083] transition-colors hover:border-white/[0.16] focus:border-[#E05A2B]/65"
                      />
                      <p className="text-[11px] text-[#949BAE]">
                        Point to a Google Colab Cloudflare tunnel, LAN workstation, or RunPod ComfyUI URL.
                      </p>
                    </div>

                    <label
                      htmlFor={allowLanCheckboxId}
                      className="flex min-h-[44px] sm:min-h-[32px] cursor-pointer items-center gap-2.5 text-xs text-[#E5E8F0]"
                    >
                      <input
                        id={allowLanCheckboxId}
                        type="checkbox"
                        checked={allowLanEngine}
                        onChange={(event) => {
                          const checked = event.target.checked;
                          setAllowLanEngine(checked);
                          setEngineSettingsEdited(true);
                          setConnectionTestResult(null);
                          setConnectionTestError(null);
                          if (checked) {
                            setEngineMode("remote");
                          }
                        }}
                        className="h-4 w-4 shrink-0 rounded border-white/20 bg-[#0B0C10] accent-[#E05A2B]"
                      />
                      <span className="min-w-0">
                        Allow non-loopback / remote GPU URL (
                        <code className="font-mono-tabular text-[11px] text-[#C7CCD9]">
                          allow_lan_engine
                        </code>
                        )
                      </span>
                    </label>

                    <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center">
                      <Button
                        variant="secondary"
                        size="sm"
                        loading={testConnectionMutation.isPending}
                        onClick={handleTestRemoteConnection}
                        leftIcon={<Plug className="h-3.5 w-3.5" aria-hidden="true" />}
                        className="w-full rounded-xl border-white/[0.10] bg-[#0B0C10] text-[#F2F4F8] enabled:hover:border-white/[0.18] enabled:hover:bg-[#1A1E28] sm:w-auto"
                      >
                        Test Connection
                      </Button>

                      {engineMode === "remote" && (
                        <Button
                          variant="primary"
                          size="sm"
                          loading={saveSettingsMutation.isPending}
                          disabled={downloadingPack}
                          onClick={handleSaveAndConnectRemote}
                          leftIcon={<Server className="h-3.5 w-3.5" aria-hidden="true" />}
                          className="w-full rounded-xl sm:w-auto"
                        >
                          Save & Connect Remote GPU
                        </Button>
                      )}
                    </div>

                    {connectionTestResult && (
                      <div
                        role="status"
                        aria-live="polite"
                        className={[
                          "rounded-xl border px-3.5 py-2.5 text-xs",
                          connectionTestResult.reachable
                            ? "border-[#3FB97C]/30 bg-[#3FB97C]/[0.08] text-[#E5F7EE]"
                            : "border-[#E04F5F]/35 bg-[#E04F5F]/10 text-[#F799A4]",
                        ].join(" ")}
                      >
                        {connectionTestResult.reachable ? (
                          <div className="space-y-1">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="inline-flex items-center gap-1.5 font-semibold text-[#6FD9A1]">
                                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                                <span>Engine Reachable</span>
                              </span>
                              {connectionTestResult.latency_ms !== null && (
                                <span className="font-mono-tabular text-[11px] text-[#6FD9A1]">
                                  {connectionTestResult.latency_ms} ms
                                </span>
                              )}
                            </div>
                            <p className="font-mono-tabular break-words text-[11px] text-[#E5F7EE]">
                              {connectionTestResult.gpu_name ?? "Remote ComfyUI GPU"}
                              {connectionTestResult.vram_total_mb !== null
                                ? ` / ${formatVramGbFromMb(connectionTestResult.vram_total_mb)} GB VRAM${
                                    connectionTestResult.vram_free_mb !== null
                                      ? ` (${formatVramGbFromMb(connectionTestResult.vram_free_mb)} GB free)`
                                      : ""
                                  }`
                                : ""}
                              {connectionTestResult.node_count !== null
                                ? ` / ${connectionTestResult.node_count} nodes`
                                : ""}
                            </p>
                          </div>
                        ) : (
                          <div className="flex items-start gap-2">
                            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                            <span className="break-words">
                              {connectionTestResult.error ??
                                "Unable to reach ComfyUI at the specified endpoint."}
                            </span>
                          </div>
                        )}
                      </div>
                    )}

                    {connectionTestError && (
                      <div
                        role="status"
                        aria-live="polite"
                        className="flex items-start gap-2 rounded-xl border border-[#E04F5F]/35 bg-[#E04F5F]/10 px-3.5 py-2.5 text-xs text-[#F799A4]"
                      >
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span className="break-words">{connectionTestError}</span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>

          {/* Section 2: Local Storage Paths */}
          <section
            aria-labelledby="setup-section-storage"
            className="space-y-3.5 rounded-2xl border border-white/[0.06] bg-[#151821] p-4 sm:p-5"
          >
            <div className="flex items-center gap-2">
              <FolderOpen className="h-4 w-4 text-[#3FB97C]" aria-hidden="true" />
              <h3
                id="setup-section-storage"
                className="text-xs font-semibold uppercase tracking-[0.07em] text-[#F2F4F8]"
              >
                2. Local Storage Paths
              </h3>
            </div>

            <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
              <div className="min-w-0 space-y-1.5">
                <label
                  htmlFor="setup-projects-dir"
                  className="block text-xs font-medium text-[#E5E8F0]"
                >
                  Projects Directory
                </label>
                <input
                  id="setup-projects-dir"
                  type="text"
                  value={projectsRoot}
                  onChange={(event) => setProjectsRoot(event.target.value)}
                  placeholder="D:/RigSlate/projects"
                  className="font-mono-tabular min-h-[44px] sm:min-h-[40px] w-full min-w-0 rounded-xl border border-white/[0.08] bg-[#0B0C10] px-3.5 text-xs text-[#F2F4F8] placeholder:text-[#687083] transition-colors hover:border-white/[0.16] focus:border-[#E05A2B]/65"
                />
                <p className="text-[11px] text-[#949BAE]">
                  Stores portable shot folders, start frames, and rendered MP4 takes.
                </p>
              </div>

              <div className="min-w-0 space-y-1.5">
                <label
                  htmlFor="setup-models-dir"
                  className="block text-xs font-medium text-[#E5E8F0]"
                >
                  Model Cache Directory
                </label>
                <input
                  id="setup-models-dir"
                  type="text"
                  value={modelsDir}
                  onChange={(event) => setModelsDir(event.target.value)}
                  placeholder="D:/RigSlate/models"
                  className="font-mono-tabular min-h-[44px] sm:min-h-[40px] w-full min-w-0 rounded-xl border border-white/[0.08] bg-[#0B0C10] px-3.5 text-xs text-[#F2F4F8] placeholder:text-[#687083] transition-colors hover:border-white/[0.16] focus:border-[#E05A2B]/65"
                />
                <p className="text-[11px] text-[#949BAE]">
                  Point to a secondary SSD or NVMe drive for multi-gigabyte model weights.
                </p>
              </div>
            </div>
          </section>

          {/* Section 3: Starter Pack Summary */}
          <section
            aria-labelledby="setup-section-starter-pack"
            className="space-y-3.5 rounded-2xl border border-white/[0.06] bg-[#151821] p-4 sm:p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Package className="h-4 w-4 text-[#E2A93B]" aria-hidden="true" />
                <h3
                  id="setup-section-starter-pack"
                  className="text-xs font-semibold uppercase tracking-[0.07em] text-[#F2F4F8]"
                >
                  3. Starter Pack Summary
                </h3>
              </div>

              {selectedPack && packTotalGiB !== null && (
                <div className="flex flex-wrap items-center gap-2.5 font-mono-tabular text-[11px]">
                  <span className="rounded-full border border-[#E05A2B]/30 bg-[#E05A2B]/10 px-2.5 py-0.5 font-medium text-[#F59B7A]">
                    {packTotalGiB} GiB total
                  </span>
                  <span
                    className={[
                      "rounded-full border px-2.5 py-0.5",
                      diskBelowRecommended
                        ? "border-[#E2A93B]/35 bg-[#E2A93B]/10 text-[#F0C05E]"
                        : "border-white/[0.08] bg-white/[0.03] text-[#949BAE]",
                    ].join(" ")}
                  >
                    Rec. {selectedPack.recommended_free_disk_gb} GiB free
                  </span>
                </div>
              )}
            </div>

            {starterPacksQuery.isLoading ? (
              <div className="rounded-xl border border-white/[0.06] bg-[#0B0C10] px-4 py-3 text-xs text-[#949BAE]">
                Loading starter pack file manifest for {selectedTierMeta.label}...
              </div>
            ) : selectedPack ? (
              <div className="space-y-3">
                <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
                  <p className="text-xs font-semibold text-[#F2F4F8]">{selectedPack.name}</p>
                  <span className="font-mono-tabular text-[11px] text-[#949BAE]">
                    {selectedPack.model_ids.length} files / zero bytes downloaded until confirmed
                  </span>
                </div>

                <p className="text-[11px] leading-relaxed text-[#949BAE]">
                  {selectedPack.description}
                </p>

                {/* Pre-flight Disk Space Check */}
                {diskBelowPackSize && hardware && packTotalGiB !== null ? (
                  <div
                    role="status"
                    className="flex items-start gap-2.5 rounded-xl border border-[#E04F5F]/35 bg-[#201216] px-3.5 py-2.5 text-xs text-[#F799A4]"
                  >
                    <HardDrive className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>
                      Low disk space: current volume reports {hardware.disk_free_gb.toFixed(1)} GiB
                      free, which is less than the {packTotalGiB} GiB starter pack size. Free space
                      or change the Model Cache Directory before downloading.
                    </span>
                  </div>
                ) : diskBelowRecommended && hardware ? (
                  <div
                    role="status"
                    className="flex items-start gap-2.5 rounded-xl border border-[#E2A93B]/30 bg-[#1E1910] px-3.5 py-2.5 text-xs text-[#F0C05E]"
                  >
                    <HardDrive className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>
                      Current volume reports {hardware.disk_free_gb.toFixed(1)} GiB free, below the
                      recommended {selectedPack.recommended_free_disk_gb} GiB headroom. Consider
                      pointing the Model Cache Directory to another drive.
                    </span>
                  </div>
                ) : null}

                {/* 1-Click Download Recommended Pack Action Strip */}
                <div className="flex flex-col gap-3 rounded-xl border border-white/[0.07] bg-[#0B0C10] px-3.5 py-3 sm:flex-row sm:items-center sm:justify-between">
                  <div className="min-w-0 space-y-0.5">
                    <p className="text-xs font-semibold text-[#F2F4F8]">
                      1-Click Recommended Weights ({selectedTierMeta.label})
                    </p>
                    <p className="font-mono-tabular text-[11px] text-[#949BAE]">
                      {selectedPack.model_ids.length} files / {packTotalGiB ?? selectedPack.total_size_gb.toFixed(2)} GiB total
                      {hardware ? ` / ${hardware.disk_free_gb.toFixed(1)} GiB free` : ""}
                    </p>
                  </div>

                  {confirmLowDiskDownload ? (
                    <div className="flex flex-wrap items-center gap-2">
                      <Button
                        variant="danger"
                        size="sm"
                        loading={downloadingPack}
                        onClick={() => {
                          void handleDownloadStarterPack(true);
                        }}
                        className="rounded-xl"
                      >
                        Download Anyway
                      </Button>
                      <Button
                        variant="secondary"
                        size="sm"
                        onClick={() => setConfirmLowDiskDownload(false)}
                        className="rounded-xl border-white/[0.10] bg-white/[0.04] text-[#F2F4F8]"
                      >
                        Cancel
                      </Button>
                    </div>
                  ) : (
                    <Button
                      variant={missingPackModelIds.length > 0 ? "primary" : "secondary"}
                      size="sm"
                      loading={downloadingPack}
                      disabled={
                        missingPackModelIds.length === 0 ||
                        saveSettingsMutation.isPending
                      }
                      onClick={() => {
                        void handleDownloadStarterPack();
                      }}
                      leftIcon={
                        missingPackModelIds.length === 0 && activePackDownloadCount === 0 ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-[#3FB97C]" aria-hidden="true" />
                        ) : (
                          <Download className="h-3.5 w-3.5" aria-hidden="true" />
                        )
                      }
                      className="w-full shrink-0 rounded-xl text-center leading-snug sm:w-auto"
                    >
                      {missingPackModelIds.length === 0
                        ? activePackDownloadCount > 0
                          ? `Downloading (${activePackDownloadCount})...`
                          : "Starter Pack Ready"
                        : "Download Recommended Pack for My GPU"}
                    </Button>
                  )}
                </div>

                <ul
                  aria-label="Starter pack files"
                  className="divide-y divide-white/[0.05] overflow-hidden rounded-xl border border-white/[0.06] bg-[#0B0C10]"
                >
                  {selectedPackModels.map(({ modelId, model }) => {
                    const isDownloading =
                      model?.status === "downloading" || model?.status === "queued";
                    const statusDotClass = model?.installed
                      ? "bg-[#3FB97C]"
                      : isDownloading
                        ? "bg-[#E05A2B]"
                        : "bg-[#687083]";
                    const statusTextClass = model?.installed
                      ? "text-[#6FD9A1]"
                      : isDownloading
                        ? "text-[#F59B7A]"
                        : "text-[#949BAE]";

                    return (
                      <li
                        key={modelId}
                        className="flex flex-col gap-1.5 px-3.5 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-3"
                      >
                        <div className="min-w-0">
                          <p className="truncate text-xs font-medium text-[#F2F4F8]">
                            {model ? model.name : modelId}
                          </p>
                          {model && (
                            <p className="font-mono-tabular break-all text-[11px] text-[#7D8599]">
                              {model.filename}
                            </p>
                          )}
                        </div>

                        <div className="flex shrink-0 flex-wrap items-center gap-3.5 text-xs">
                          {model && (
                            <span className="text-[11px] text-[#949BAE]">
                              {formatLicenseLabel(model.license)}
                            </span>
                          )}
                          <span className="font-mono-tabular font-medium text-[#E5E8F0]">
                            {model ? formatGiB(model.size_bytes) : "--"}
                          </span>
                          <span className="inline-flex items-center gap-1.5 text-[11px] font-medium">
                            <span
                              className={`h-1.5 w-1.5 shrink-0 rounded-full ${statusDotClass}`}
                              aria-hidden="true"
                            />
                            <span className={statusTextClass}>
                              {model?.installed
                                ? "Installed"
                                : isDownloading
                                  ? "Downloading"
                                  : "Pending"}
                            </span>
                          </span>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </div>
            ) : (
              <div className="rounded-xl border border-white/[0.06] bg-[#0B0C10] px-4 py-3 text-xs text-[#949BAE]">
                No starter pack metadata available for {selectedTierMeta.label}. You can still save
                settings and manage weights from the Models tab.
              </div>
            )}
          </section>
        </div>

        {/* Sticky Modal Footer */}
        <footer className="flex shrink-0 flex-col-reverse gap-2.5 border-t border-white/[0.06] bg-[#0D0F14]/90 px-5 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div className="min-w-0 text-[11px] text-[#949BAE]">
            {engineMode === "remote"
              ? "Saving applies your Remote / Colab ComfyUI endpoint and opens Studio."
              : engineMode === "mock"
                ? "Saving stores your local paths and opens Studio in preview mode."
                : "Model downloads remain optional until you click Download."}
          </div>

          <Button
            variant="primary"
            size="md"
            loading={saveSettingsMutation.isPending}
            disabled={downloadingPack || systemStatusQuery.isLoading}
            onClick={handleSaveAndOpen}
            className="w-full shrink-0 rounded-xl border-[#E05A2B] bg-[#E05A2B] px-5 font-semibold text-white shadow-lg shadow-[#E05A2B]/25 enabled:hover:border-[#EA6536] enabled:hover:bg-[#EA6536] enabled:active:bg-[#C94E23] sm:w-auto"
          >
            Save & Open Studio
          </Button>
        </footer>
      </div>
    </div>
  );
}
