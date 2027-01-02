import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  Eye,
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
  getModelDiskUsage,
  listModels,
  listStarterPacks,
} from "../../api/modelsClient";
import type { ModelDownloadProgress as StoreModelDownloadProgress } from "../../stores/studioStore";
import type {
  HardwareTierId,
  RemoteEngineTestRequest,
  RemoteEngineTestResult,
  SettingsUpdate,
  SystemStatus,
  WsDownloadProgressPayload,
} from "../../types/api";
import { Button } from "../ui/Button";
import { ErrorBanner } from "../ui/ErrorBanner";

export type SetupModelDownloadProgress =
  | StoreModelDownloadProgress
  | (Pick<WsDownloadProgressPayload, "bytes_done" | "bytes_total" | "speed_bps" | "status"> & {
      model_id?: string;
    });

export interface SetupWizardModalProps {
  open: boolean;
  onClose?: () => void;
  onComplete?: (updatedStatus: SystemStatus) => void;
  systemStatus?: SystemStatus | null;
  allowDismiss?: boolean;
  isFirstRunAutoPopup?: boolean;
  onExplorePreview?: () => void;
  downloadProgressByModel?: Record<string, SetupModelDownloadProgress>;
}

interface OptionalSystemStorage {
  models_free_gb?: number | null;
  models_total_gb?: number | null;
  projects_free_gb?: number | null;
  models_dir?: string | null;
}

type SystemStatusWithStorage = SystemStatus & {
  storage?: OptionalSystemStorage | null;
};

interface TierOptionMeta {
  id: HardwareTierId;
  rank: number;
  label: string;
  shortVram: string;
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

interface ResolvedPackFileProgress {
  statusLabel: string;
  tone: "ready" | "accent" | "warn" | "error" | "neutral";
  isInstalled: boolean;
  isActive: boolean;
  isPartial: boolean;
  bytesDone: number;
  bytesTotal: number;
  percent: number;
  speedBps: number;
  phase: "queued" | "downloading" | "verifying" | null;
}

type SetupEngineMode = "local" | "remote" | "mock";
type DiskBudgetTone = "green" | "amber" | "red";

const DEFAULT_LOCAL_ENGINE_URL = "http://127.0.0.1:8188";
const MINIMUM_LOCAL_VRAM_MB = 8192;
const HEALTHY_FREE_DISK_GB = 25;
const BYTES_PER_MIB = 1024 * 1024;
const BYTES_PER_GIB = 1024 * 1024 * 1024;
const EMPTY_PROGRESS_MAP: Record<string, SetupModelDownloadProgress> = {};

const TIER_META_BY_ID: Record<HardwareTierId, TierOptionMeta> = {
  tier_low_8g: {
    id: "tier_low_8g",
    rank: 0,
    label: "Low VRAM (8-10 GB)",
    shortVram: "8 GB",
    minVramGb: 8,
    resolution: "480p (832x480)",
    quantization: "GGUF Q4_K_M",
    summary: "Wan 2.2 5B with CPU text offload and tiled VAE decode",
  },
  tier_mid_12g: {
    id: "tier_mid_12g",
    rank: 1,
    label: "Mid VRAM (11-15 GB)",
    shortVram: "12 GB",
    minVramGb: 12,
    resolution: "480p (832x480)",
    quantization: "GGUF Q5_K_M",
    summary: "Wan 2.2 14B quantized with block swap and TeaCache",
  },
  tier_std_16g: {
    id: "tier_std_16g",
    rank: 2,
    label: "Standard VRAM (16-20 GB)",
    shortVram: "16 GB",
    minVramGb: 16,
    resolution: "720p (1280x720)",
    quantization: "FP8 E4M3FN",
    summary: "Wan 2.2 14B FP8 with tiled VAE decode and Uni3C support",
  },
  tier_pro_24g: {
    id: "tier_pro_24g",
    rank: 3,
    label: "Pro VRAM (24 GB+)",
    shortVram: "24 GB+",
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

function formatSpeedMbps(speedBps: number): string {
  const safe = Math.max(0, Number.isFinite(speedBps) ? speedBps : 0);
  const mbps = safe / BYTES_PER_MIB;
  if (mbps > 0 && mbps < 0.1) {
    return `${mbps.toFixed(2)} MB/s`;
  }
  return `${mbps.toFixed(1)} MB/s`;
}

function formatLicenseLabel(license: string): string {
  if (license === "Apache-2.0") {
    return "Apache 2.0";
  }
  return license;
}

function normalizeDirPath(raw: string): string {
  return raw.trim().replace(/[\\/]+/g, "/").replace(/\/+$/, "").toLowerCase();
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

function normalizeProgressEntry(entry: SetupModelDownloadProgress | undefined) {
  if (!entry) {
    return undefined;
  }
  if ("bytesDone" in entry) {
    return {
      bytesDone: entry.bytesDone,
      bytesTotal: entry.bytesTotal,
      speedBps: entry.speedBps,
      status: entry.status,
    };
  }
  return {
    bytesDone: entry.bytes_done,
    bytesTotal: entry.bytes_total,
    speedBps: entry.speed_bps,
    status: entry.status,
  };
}

function resolvePackFileProgress(
  model: ModelStatus | null,
  rawProgress: SetupModelDownloadProgress | undefined,
): ResolvedPackFileProgress {
  const ws = normalizeProgressEntry(rawProgress);
  const modelSize = model?.size_bytes ?? 0;

  if (ws && (ws.status === "queued" || ws.status === "downloading" || ws.status === "verifying")) {
    const bytesTotal = ws.bytesTotal > 0 ? ws.bytesTotal : modelSize;
    const bytesDone = Math.max(0, ws.bytesDone);
    const percent =
      ws.status === "verifying"
        ? 100
        : bytesTotal > 0
          ? Math.min(100, Math.round((bytesDone / bytesTotal) * 100))
          : 0;
    return {
      statusLabel:
        ws.status === "queued"
          ? "Queued"
          : ws.status === "verifying"
            ? "Verifying"
            : "Downloading",
      tone: ws.status === "queued" ? "warn" : "accent",
      isInstalled: false,
      isActive: true,
      isPartial: false,
      bytesDone,
      bytesTotal,
      percent,
      speedBps: ws.speedBps,
      phase: ws.status,
    };
  }

  if (ws && ws.status === "completed") {
    const total = ws.bytesTotal > 0 ? ws.bytesTotal : modelSize;
    return {
      statusLabel: "Installed",
      tone: "ready",
      isInstalled: true,
      isActive: false,
      isPartial: false,
      bytesDone: total,
      bytesTotal: total,
      percent: 100,
      speedBps: 0,
      phase: null,
    };
  }

  if (
    model &&
    (model.status === "queued" || model.status === "downloading" || model.status === "verifying")
  ) {
    const bytesTotal = model.bytes_total > 0 ? model.bytes_total : model.size_bytes;
    const bytesDone = Math.max(0, model.bytes_done);
    const percent =
      model.status === "verifying"
        ? 100
        : bytesTotal > 0
          ? Math.min(100, Math.round((bytesDone / bytesTotal) * 100))
          : 0;
    return {
      statusLabel:
        model.status === "queued"
          ? "Queued"
          : model.status === "verifying"
            ? "Verifying"
            : "Downloading",
      tone: model.status === "queued" ? "warn" : "accent",
      isInstalled: false,
      isActive: true,
      isPartial: false,
      bytesDone,
      bytesTotal,
      percent,
      speedBps: model.speed_bps,
      phase: model.status,
    };
  }

  if (model && (model.installed || model.status === "installed")) {
    const total = model.installed_size_bytes || model.size_bytes;
    return {
      statusLabel: "Installed",
      tone: "ready",
      isInstalled: true,
      isActive: false,
      isPartial: false,
      bytesDone: total,
      bytesTotal: model.size_bytes,
      percent: 100,
      speedBps: 0,
      phase: null,
    };
  }

  const partialBytes =
    ws && ws.status === "failed" && ws.bytesDone > 0 ? ws.bytesDone : (model?.bytes_done ?? 0);
  const hasPartial = modelSize > 0 && partialBytes > 0 && partialBytes < modelSize;

  if (model?.status === "failed" || ws?.status === "failed") {
    const percent =
      modelSize > 0 ? Math.min(99, Math.round((partialBytes / modelSize) * 100)) : 0;
    return {
      statusLabel: hasPartial ? "Partial" : "Failed",
      tone: hasPartial ? "warn" : "error",
      isInstalled: false,
      isActive: false,
      isPartial: hasPartial,
      bytesDone: partialBytes,
      bytesTotal: modelSize,
      percent,
      speedBps: 0,
      phase: null,
    };
  }

  if (hasPartial) {
    const percent = Math.min(99, Math.round((partialBytes / modelSize) * 100));
    return {
      statusLabel: "Partial",
      tone: "warn",
      isInstalled: false,
      isActive: false,
      isPartial: true,
      bytesDone: partialBytes,
      bytesTotal: modelSize,
      percent,
      speedBps: 0,
      phase: null,
    };
  }

  return {
    statusLabel: "Pending",
    tone: "neutral",
    isInstalled: false,
    isActive: false,
    isPartial: false,
    bytesDone: 0,
    bytesTotal: modelSize,
    percent: 0,
    speedBps: 0,
    phase: null,
  };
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
  isFirstRunAutoPopup = false,
  onExplorePreview,
  downloadProgressByModel = EMPTY_PROGRESS_MAP,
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

  const [localUpdatedStatus, setLocalUpdatedStatus] = useState<SystemStatus | null>(null);
  const [selectedTier, setSelectedTier] = useState<HardwareTierId>("tier_mid_12g");
  const [projectsRoot, setProjectsRoot] = useState("");
  const [modelsDir, setModelsDir] = useState("");
  const [folderNotice, setFolderNotice] = useState<string | null>(null);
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

  const hasActiveWsDownload = useMemo(() => {
    for (const entry of Object.values(downloadProgressByModel)) {
      if (
        entry.status === "queued" ||
        entry.status === "downloading" ||
        entry.status === "verifying"
      ) {
        return true;
      }
    }
    return false;
  }, [downloadProgressByModel]);

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: ({ signal }) => listModels(undefined, signal),
    enabled: open,
    refetchInterval: (query) => {
      const hasServerTransfer = (query.state.data ?? []).some(
        (m) => m.status === "queued" || m.status === "downloading" || m.status === "verifying",
      );
      return hasServerTransfer || hasActiveWsDownload || downloadingPack ? 2_500 : false;
    },
  });

  const diskUsageQuery = useQuery({
    queryKey: ["models", "disk-usage"],
    queryFn: ({ signal }) => getModelDiskUsage(signal),
    enabled: open,
    retry: false,
    refetchInterval: hasActiveWsDownload ? 5_000 : false,
  });

  const effectiveSystemStatus =
    localUpdatedStatus ?? externalSystemStatus ?? systemStatusQuery.data ?? null;
  const canDismiss = allowDismiss ?? Boolean(onClose);

  useEffect(() => {
    if (!open) {
      initializedForOpenRef.current = false;
      setLocalUpdatedStatus(null);
      setBannerError(null);
      setDownloadNotice(null);
      setFolderNotice(null);
      setConnectionTestResult(null);
      setConnectionTestError(null);
      setConfirmLowDiskDownload(false);
      setEngineSettingsEdited(false);
      return;
    }

    if (effectiveSystemStatus && !initializedForOpenRef.current) {
      const initialMode = deriveInitialEngineMode(effectiveSystemStatus);
      const isRemoteAlreadyActive =
        Boolean(effectiveSystemStatus.engine.allow_lan_engine) || initialMode === "remote";
      setSelectedTier(effectiveSystemStatus.hardware.active_tier);
      setProjectsRoot(effectiveSystemStatus.projects_root);
      setModelsDir(effectiveSystemStatus.models_dir);
      setEngineMode(initialMode);
      setEngineUrl(effectiveSystemStatus.engine.url || DEFAULT_LOCAL_ENGINE_URL);
      setAllowLanEngine(isRemoteAlreadyActive);
      // Keep Remote ComfyUI tucked inside the collapsed Advanced accordion unless remote is already active.
      setRemoteSectionExpanded(isRemoteAlreadyActive);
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
    return selectedPack.model_ids.map((id) => {
      const model = modelsById.get(id) ?? null;
      const progress = resolvePackFileProgress(model, downloadProgressByModel[id]);
      return {
        modelId: id,
        model,
        progress,
      };
    });
  }, [selectedPack, modelsById, downloadProgressByModel]);

  const applyModelsFolderMutation = useMutation({
    mutationFn: (nextModelsDir: string) =>
      updateSystemSettings({
        models_dir: nextModelsDir,
      }),
    onSuccess: async (updatedStatus) => {
      setBannerError(null);
      setLocalUpdatedStatus(updatedStatus);
      setModelsDir(updatedStatus.models_dir);
      setConfirmLowDiskDownload(false);
      queryClient.setQueryData(["system-status"], updatedStatus);
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["system-status"] }),
        queryClient.invalidateQueries({ queryKey: ["models", "disk-usage"] }),
        queryClient.invalidateQueries({ queryKey: ["models"] }),
        queryClient.invalidateQueries({ queryKey: ["models", "starter-packs"] }),
        queryClient.invalidateQueries({ queryKey: ["presets"] }),
      ]);
      const refreshedDisk = await diskUsageQuery.refetch();
      const updatedWithStorage = updatedStatus as SystemStatusWithStorage;
      const refreshedFreeGb =
        refreshedDisk.data &&
        normalizeDirPath(refreshedDisk.data.models_dir) ===
          normalizeDirPath(updatedStatus.models_dir)
          ? refreshedDisk.data.disk_free_bytes / BYTES_PER_GIB
          : typeof updatedWithStorage.storage?.models_free_gb === "number" &&
              Number.isFinite(updatedWithStorage.storage.models_free_gb)
            ? updatedWithStorage.storage.models_free_gb
            : updatedStatus.hardware.disk_free_gb;
      setFolderNotice(
        `Models folder set to ${updatedStatus.models_dir} (${refreshedFreeGb.toFixed(1)} GiB free).`,
      );
    },
    onError: (error) => {
      setFolderNotice(null);
      setBannerError(normalizeError(error));
    },
  });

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
  const statusWithStorage = effectiveSystemStatus as SystemStatusWithStorage | null;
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

  const activeModelsDir = effectiveSystemStatus?.models_dir ?? diskUsageQuery.data?.models_dir ?? "";
  const diskUsageData = diskUsageQuery.data;
  const diskUsageMatchesActiveDir =
    diskUsageData !== undefined &&
    activeModelsDir.length > 0 &&
    normalizeDirPath(diskUsageData.models_dir) === normalizeDirPath(activeModelsDir);

  const storageModelsFreeGb =
    typeof statusWithStorage?.storage?.models_free_gb === "number" &&
    Number.isFinite(statusWithStorage.storage.models_free_gb)
      ? statusWithStorage.storage.models_free_gb
      : null;

  const modelsDriveFreeGb: number | null =
    diskUsageData !== undefined && (diskUsageMatchesActiveDir || storageModelsFreeGb === null)
      ? diskUsageData.disk_free_bytes / BYTES_PER_GIB
      : storageModelsFreeGb !== null
        ? storageModelsFreeGb
        : hardware !== null
          ? hardware.disk_free_gb
          : null;

  const modelsDriveTotalGb: number | null =
    diskUsageData !== undefined && diskUsageData.disk_total_bytes > 0
      ? diskUsageData.disk_total_bytes / BYTES_PER_GIB
      : typeof statusWithStorage?.storage?.models_total_gb === "number" &&
          Number.isFinite(statusWithStorage.storage.models_total_gb)
        ? statusWithStorage.storage.models_total_gb
        : null;

  const packTotalBytes = selectedPack
    ? selectedPack.total_size_bytes > 0
      ? selectedPack.total_size_bytes
      : selectedPackModels.reduce((sum, item) => sum + (item.model?.size_bytes ?? 0), 0)
    : 0;
  const packTotalGiBNum = selectedPack
    ? packTotalBytes > 0
      ? packTotalBytes / BYTES_PER_GIB
      : selectedPack.total_size_gb
    : null;
  const packTotalGiB = packTotalGiBNum !== null ? packTotalGiBNum.toFixed(2) : null;

  const packInstalledCount = selectedPackModels.filter((item) => item.progress.isInstalled).length;
  const activePackDownloadCount = selectedPackModels.filter((item) => item.progress.isActive).length;

  const missingPackModelIds = selectedPackModels
    .filter((item) => !item.progress.isInstalled && !item.progress.isActive)
    .map((item) => item.modelId);

  const remainingDownloadBytes = selectedPackModels.reduce((sum, item) => {
    if (item.progress.isInstalled) {
      return sum;
    }
    const size = item.model?.size_bytes ?? item.progress.bytesTotal;
    return sum + Math.max(0, size - item.progress.bytesDone);
  }, 0);
  const remainingDownloadGiB = remainingDownloadBytes / BYTES_PER_GIB;

  const transferredPackBytes = selectedPackModels.reduce((sum, item) => {
    const size = item.model?.size_bytes ?? item.progress.bytesTotal;
    if (item.progress.isInstalled) {
      return sum + size;
    }
    return sum + Math.min(item.progress.bytesDone, size);
  }, 0);

  const overallPackPercent =
    selectedPackModels.length > 0 && packInstalledCount === selectedPackModels.length
      ? 100
      : packTotalBytes > 0
        ? Math.min(100, Math.round((transferredPackBytes / packTotalBytes) * 100))
        : 0;

  const diskBelowPackSize =
    modelsDriveFreeGb !== null &&
    packTotalGiBNum !== null &&
    modelsDriveFreeGb < packTotalGiBNum;
  const diskBelowRecommended =
    modelsDriveFreeGb !== null &&
    selectedPack !== null &&
    modelsDriveFreeGb < selectedPack.recommended_free_disk_gb;

  const diskBudgetTone: DiskBudgetTone = diskBelowPackSize
    ? "red"
    : diskBelowRecommended ||
        (modelsDriveFreeGb !== null && modelsDriveFreeGb < HEALTHY_FREE_DISK_GB)
      ? "amber"
      : "green";

  const budgetBarFillPct =
    modelsDriveFreeGb !== null && packTotalGiBNum !== null && modelsDriveFreeGb > 0
      ? Math.min(100, Math.round((packTotalGiBNum / modelsDriveFreeGb) * 100))
      : diskBelowPackSize
        ? 100
        : 0;

  const modelsDirChanged =
    modelsDir.trim().length > 0 &&
    normalizeDirPath(modelsDir) !== normalizeDirPath(activeModelsDir);

  const ctaSizeGiB =
    packInstalledCount > 0 && remainingDownloadGiB > 0
      ? remainingDownloadGiB.toFixed(2)
      : (packTotalGiB ?? selectedPack?.total_size_gb.toFixed(2) ?? "0.00");

  const belowMinimumWarningCopy =
    hardware?.minimum_vram_warning && hardware.minimum_vram_warning.trim().length > 0
      ? hardware.minimum_vram_warning
      : hardware && hardware.vram_total_mb > 0
        ? `Local video rendering requires at least 8 GB VRAM. Detected ${hardware.gpu_name} (${formatVramGbFromMb(hardware.vram_total_mb)} GB) is below the 8 GB minimum. Explore in Preview Mode without a GPU, or connect an existing ComfyUI host under Advanced.`
        : "Local video rendering requires at least 8 GB VRAM. No 8 GB+ local GPU was detected. Explore in Preview Mode without a GPU, or connect an existing ComfyUI host under Advanced.";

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

  const handleApplyModelsFolder = () => {
    setBannerError(null);
    setFolderNotice(null);
    const modelsErr = validateStoragePath(modelsDir, "Model Cache Directory");
    if (modelsErr) {
      setBannerError({
        errorCode: "INVALID_PATH",
        message: modelsErr,
        primaryAction: "Fix Path",
      });
      return;
    }
    applyModelsFolderMutation.mutate(modelsDir.trim());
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

  const handleExplorePreview = () => {
    setBannerError(null);
    if (onExplorePreview) {
      onExplorePreview();
      return;
    }
    handleSwitchToMockPreview();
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
        const updated = await updateSystemSettings(preSavePayload);
        setLocalUpdatedStatus(updated);
        queryClient.setQueryData(["system-status"], updated);
        void queryClient.invalidateQueries({ queryKey: ["system-status"] });
        void queryClient.invalidateQueries({ queryKey: ["models", "disk-usage"] });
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
      void queryClient.invalidateQueries({ queryKey: ["models", "starter-packs"] });
      if (queuedCount > 0) {
        setDownloadNotice(
          `Queued ${queuedCount} ${
            queuedCount === 1 ? "file" : "files"
          } for ${selectedPack.name}. Resumable progress updates live below while you stay here or open Studio.`,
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

  const budgetToneStyles: Record<
    DiskBudgetTone,
    { badge: string; dot: string; bar: string; label: string }
  > = {
    green: {
      badge: "border-[#3FB97C]/30 bg-[#3FB97C]/10 text-[#6FD9A1]",
      dot: "bg-[#3FB97C]",
      bar: "bg-[#3FB97C]",
      label: "Drive Ready",
    },
    amber: {
      badge: "border-[#E2A93B]/35 bg-[#E2A93B]/10 text-[#F0C05E]",
      dot: "bg-[#E2A93B]",
      bar: "bg-[#E2A93B]",
      label: "Tight Headroom",
    },
    red: {
      badge: "border-[#E04F5F]/40 bg-[#E04F5F]/15 text-[#F799A4]",
      dot: "bg-[#E04F5F]",
      bar: "bg-[#E04F5F]",
      label: "Insufficient Space",
    },
  };

  const activeBudgetStyle = budgetToneStyles[diskBudgetTone];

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
        className="flex max-h-[92vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#12141A] text-[#F2F4F8] shadow-2xl shadow-black/75 outline-none"
      >
        {/* Modal Header */}
        <header className="flex shrink-0 items-start justify-between gap-4 border-b border-white/[0.07] bg-[#0B0C10]/95 px-5 py-4 sm:px-6">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2
                id={titleId}
                className="text-sm font-semibold tracking-[-0.01em] text-[#F2F4F8]"
              >
                Workstation Hardware & Storage Setup
              </h2>
              {isFirstRunAutoPopup && (
                <span className="font-mono-tabular inline-flex items-center rounded-full border border-[#E05A2B]/40 bg-[#E05A2B]/15 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-[0.06em] text-[#F59B7A]">
                  First-Run Local Setup
                </span>
              )}
              <span className="font-mono-tabular inline-flex items-center rounded-full border border-white/[0.09] bg-white/[0.04] px-2.5 py-0.5 text-[10px] font-medium uppercase tracking-[0.06em] text-[#B5BCCB]">
                {engineMode === "remote"
                  ? "Remote ComfyUI"
                  : engineMode === "mock"
                    ? "Preview Mode"
                    : "Local PC"}
              </span>
            </div>
            <p id={descriptionId} className="mt-1 text-xs leading-relaxed text-[#A3AAB9]">
              {isFirstRunAutoPopup
                ? "Confirm your local GPU tier, pick your Models drive, and download the starter pack for offline rendering, or explore immediately in Preview Mode."
                : "Confirm detected local GPU tier, Models folder drive space, and starter pack weight budget before downloading files."}
            </p>
          </div>

          {canDismiss && onClose && (
            <Button
              variant="ghost"
              size="sm"
              onClick={onClose}
              aria-label="Close setup wizard"
              className="min-h-[44px] min-w-[44px] shrink-0 rounded-xl px-2 text-[#A3AAB9] enabled:hover:bg-white/[0.08] enabled:hover:text-[#F2F4F8] sm:min-h-[34px] sm:min-w-[34px]"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </Button>
          )}
        </header>

        {/* Scrollable Local-PC-First Onboarding Body */}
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
              className="flex items-start gap-2.5 rounded-xl border border-[#3FB97C]/30 bg-[#3FB97C]/[0.09] px-4 py-3 text-xs text-[#E5F7EE]"
            >
              <CheckCircle2
                className="mt-0.5 h-4 w-4 shrink-0 text-[#3FB97C]"
                aria-hidden="true"
              />
              <span>{downloadNotice}</span>
            </div>
          )}

          {/* Below-8-GB Local Hardware Warning Banner */}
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
                  loading={saveSettingsMutation.isPending}
                  onClick={handleExplorePreview}
                  leftIcon={<Eye className="h-3.5 w-3.5" aria-hidden="true" />}
                  className="w-full rounded-xl sm:w-auto"
                >
                  Explore in Preview Mode
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleFocusRemoteGpuSection}
                  leftIcon={<Server className="h-3.5 w-3.5" aria-hidden="true" />}
                  className="w-full rounded-xl border-[#E2A93B]/35 bg-[#0B0C10]/85 text-[#F2F4F8] enabled:hover:border-[#E2A93B]/55 enabled:hover:bg-[#171A22] sm:w-auto"
                >
                  Configure Remote ComfyUI
                </Button>
              </div>
            </div>
          )}

          {/* Section 1: Local GPU Status Card & Live Models Drive Free Space */}
          <section
            aria-labelledby="setup-section-hardware"
            className="space-y-4 rounded-2xl border border-white/[0.07] bg-[#171A22] p-4 sm:p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-[#E05A2B]" aria-hidden="true" />
                <h3
                  id="setup-section-hardware"
                  className="text-xs font-semibold uppercase tracking-[0.07em] text-[#F2F4F8]"
                >
                  1. Local GPU Status & Execution Tier
                </h3>
              </div>
              {hardware && (
                <span
                  className={[
                    "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium",
                    isBelowMinimumVram
                      ? "border-[#E2A93B]/35 bg-[#E2A93B]/10 text-[#F0C05E]"
                      : "border-[#3FB97C]/30 bg-[#3FB97C]/10 text-[#6FD9A1]",
                  ].join(" ")}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      isBelowMinimumVram ? "bg-[#E2A93B]" : "bg-[#3FB97C]"
                    }`}
                    aria-hidden="true"
                  />
                  {isBelowMinimumVram
                    ? "Below 8 GB Min (Preview Recommended)"
                    : `Recommended: ${detectedTierMeta.label}`}
                </span>
              )}
            </div>

            {hardware ? (
              <div className="grid grid-cols-1 divide-y divide-white/[0.06] overflow-hidden rounded-xl border border-white/[0.07] bg-[#0B0C10] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x">
                <div className="min-w-0 px-3.5 py-3 sm:border-b sm:border-r sm:border-white/[0.06] lg:border-b-0 lg:border-r-0">
                  <span className="block text-[10px] font-medium uppercase tracking-[0.06em] text-[#8E96AA]">
                    Detected GPU
                  </span>
                  <p
                    className="mt-1 truncate text-xs font-semibold text-[#F2F4F8]"
                    title={hardware.gpu_name}
                  >
                    {hardware.gpu_name}
                  </p>
                  <p className="mt-0.5 font-mono-tabular text-[11px] text-[#A3AAB9]">
                    {hardware.platform} / {detectedTierMeta.shortVram} tier
                  </p>
                </div>

                <div className="min-w-0 px-3.5 py-3 sm:border-b sm:border-white/[0.06] lg:border-b-0">
                  <span className="block text-[10px] font-medium uppercase tracking-[0.06em] text-[#8E96AA]">
                    VRAM Total / Effective
                  </span>
                  <p className="mt-1 font-mono-tabular text-xs font-semibold text-[#F2F4F8]">
                    {formatVramGbFromMb(hardware.vram_total_mb)} GB /{" "}
                    {formatVramGbFromMb(hardware.effective_vram_mb)} GB
                  </p>
                  <p className="mt-0.5 font-mono-tabular text-[11px] text-[#A3AAB9]">
                    {formatVramGbFromMb(hardware.vram_free_mb)} GB free
                    {hasWddmHeadroom ? " / WDDM headroom" : ""}
                  </p>
                </div>

                <div className="min-w-0 px-3.5 py-3 sm:border-r sm:border-white/[0.06] lg:border-r-0">
                  <span className="block text-[10px] font-medium uppercase tracking-[0.06em] text-[#8E96AA]">
                    Host Memory
                  </span>
                  <p className="mt-1 font-mono-tabular text-xs font-semibold text-[#F2F4F8]">
                    {hardware.ram_total_gb.toFixed(1)} GB RAM
                  </p>
                  <p className="mt-0.5 font-mono-tabular text-[11px] text-[#A3AAB9]">
                    {modelsDriveFreeGb !== null
                      ? `${modelsDriveFreeGb.toFixed(1)} GiB drive free`
                      : `${hardware.disk_free_gb.toFixed(1)} GB disk free`}
                  </p>
                </div>

                <div className="min-w-0 px-3.5 py-3">
                  <span className="block text-[10px] font-medium uppercase tracking-[0.06em] text-[#8E96AA]">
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
                  <p className="mt-0.5 flex items-center gap-1 text-[11px] text-[#A3AAB9]">
                    <Film className="h-3 w-3 shrink-0" aria-hidden="true" />
                    <span>{hardware.ffprobe_available ? "FFprobe detected" : "FFprobe missing"}</span>
                  </p>
                </div>
              </div>
            ) : (
              <div className="rounded-xl border border-white/[0.06] bg-[#0B0C10] px-4 py-3 text-xs text-[#A3AAB9]">
                Probing local GPU, system RAM, Models drive space, and FFmpeg status...
              </div>
            )}

            {/* Live Models Drive Free Disk Space Indicator */}
            <div
              aria-label="Models drive free disk space"
              className="space-y-2.5 rounded-xl border border-white/[0.07] bg-[#0B0C10] px-3.5 py-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <HardDrive className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]" aria-hidden="true" />
                  <span className="text-xs font-semibold text-[#F2F4F8]">
                    Models Drive Free Disk Space
                  </span>
                </div>
                <span
                  className={[
                    "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono-tabular text-[11px] font-medium",
                    activeBudgetStyle.badge,
                  ].join(" ")}
                >
                  <span
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${activeBudgetStyle.dot}`}
                    aria-hidden="true"
                  />
                  <span>
                    {modelsDriveFreeGb !== null
                      ? `${modelsDriveFreeGb.toFixed(1)} GiB free - ${activeBudgetStyle.label}`
                      : "Checking drive..."}
                  </span>
                </span>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tabular text-[11px] text-[#A3AAB9]">
                <span className="min-w-0 break-all">
                  Active path: {activeModelsDir || "Default Models folder"}
                </span>
                {packTotalGiB !== null && selectedPack && (
                  <span className="shrink-0 text-[#D4D9E5]">
                    Starter pack: {packTotalGiB} GiB (rec. {selectedPack.recommended_free_disk_gb} GiB free)
                  </span>
                )}
              </div>

              <div className="space-y-1">
                <div
                  role="progressbar"
                  aria-label="Starter pack disk budget on active Models drive"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={budgetBarFillPct}
                  className="h-2 w-full overflow-hidden rounded-full bg-white/[0.07]"
                >
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${activeBudgetStyle.bar}`}
                    style={{ width: `${Math.max(budgetBarFillPct, packTotalGiBNum ? 4 : 0)}%` }}
                  />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tabular text-[10px] text-[#8E96AA]">
                  <span>
                    {modelsDriveTotalGb !== null
                      ? `Drive capacity: ${modelsDriveTotalGb.toFixed(0)} GiB volume`
                      : "Local volume budget"}
                  </span>
                  <span>
                    {diskBelowPackSize
                      ? "Switch Models folder to a drive with more space below"
                      : diskBelowRecommended
                        ? "Fits pack, below recommended render workspace headroom"
                        : "Plenty of room for starter pack weights and local takes"}
                  </span>
                </div>
              </div>
            </div>

            {/* Manual Tier Override Native Select */}
            <div className="space-y-2 pt-0.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label
                  htmlFor="setup-tier-override"
                  className="text-xs font-medium text-[#E5E8F0]"
                >
                  Execution Tier Profile
                </label>
                <span className="font-mono-tabular text-[11px] text-[#A3AAB9]">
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
                className="min-h-[44px] w-full rounded-xl border border-white/[0.09] bg-[#0B0C10] px-3.5 py-2 text-xs font-medium text-[#F2F4F8] transition-colors hover:border-white/[0.18] focus-visible:border-[#E05A2B]/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[40px]"
              >
                {TIER_OPTIONS.map((option) => (
                  <option
                    key={option.id}
                    value={option.id}
                    className="bg-[#12141A] text-[#F2F4F8]"
                  >
                    {option.label}
                    {option.id === detectedTier ? " (Recommended)" : ""} - {option.resolution} (
                    {option.quantization})
                  </option>
                ))}
              </select>

              <p className="text-[11px] text-[#A3AAB9]">{selectedTierMeta.summary}.</p>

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

          {/* Section 2: Inline Models Folder / Drive Switcher */}
          <section
            aria-labelledby="setup-section-storage"
            className="space-y-4 rounded-2xl border border-white/[0.07] bg-[#171A22] p-4 sm:p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <FolderOpen className="h-4 w-4 text-[#3FB97C]" aria-hidden="true" />
                <h3
                  id="setup-section-storage"
                  className="text-xs font-semibold uppercase tracking-[0.07em] text-[#F2F4F8]"
                >
                  2. Models Folder & Drive Switcher
                </h3>
              </div>
              {folderNotice && (
                <span
                  role="status"
                  aria-live="polite"
                  className="font-mono-tabular text-[11px] font-medium text-[#6FD9A1]"
                >
                  {folderNotice}
                </span>
              )}
            </div>

            <div className="space-y-3.5">
              {/* Primary Models Drive Switcher Row */}
              <div className="min-w-0 space-y-1.5">
                <label
                  htmlFor="setup-models-dir"
                  className="block text-xs font-medium text-[#E5E8F0]"
                >
                  Model Cache Directory
                </label>
                <div className="flex flex-col gap-2 sm:flex-row sm:items-stretch">
                  <input
                    id="setup-models-dir"
                    type="text"
                    value={modelsDir}
                    onChange={(event) => {
                      setModelsDir(event.target.value);
                      setFolderNotice(null);
                    }}
                    placeholder="D:\RigSlateModels"
                    className="font-mono-tabular min-h-[44px] w-full min-w-0 flex-1 rounded-xl border border-white/[0.09] bg-[#0B0C10] px-3.5 text-xs text-[#F2F4F8] placeholder:text-[#7E869A] transition-colors hover:border-white/[0.18] focus-visible:border-[#E05A2B]/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[40px]"
                  />
                  <Button
                    variant={modelsDirChanged ? "primary" : "secondary"}
                    size="sm"
                    loading={applyModelsFolderMutation.isPending}
                    disabled={modelsDir.trim().length === 0 || saveSettingsMutation.isPending}
                    onClick={handleApplyModelsFolder}
                    leftIcon={<HardDrive className="h-3.5 w-3.5" aria-hidden="true" />}
                    className="w-full shrink-0 rounded-xl sm:w-auto"
                  >
                    Apply Folder
                  </Button>
                </div>
                <p className="text-[11px] text-[#A3AAB9]">
                  Switch to a secondary SSD or NVMe drive (for example{" "}
                  <code className="font-mono-tabular text-[#D4D9E5]">D:\RigSlateModels</code>) and
                  click Apply Folder to re-check free disk space immediately.
                </p>
              </div>

              {/* Projects Root Directory */}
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
                  placeholder="D:\RigSlateProjects"
                  className="font-mono-tabular min-h-[44px] w-full min-w-0 rounded-xl border border-white/[0.09] bg-[#0B0C10] px-3.5 text-xs text-[#F2F4F8] placeholder:text-[#7E869A] transition-colors hover:border-white/[0.18] focus-visible:border-[#E05A2B]/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[40px]"
                />
                <p className="text-[11px] text-[#A3AAB9]">
                  Stores portable shot folders, start frames, and rendered MP4 takes locally.
                </p>
              </div>
            </div>
          </section>

          {/* Section 3: 1-Click Starter Pack Download with Live Per-File Progress */}
          <section
            aria-labelledby="setup-section-starter-pack"
            className="space-y-3.5 rounded-2xl border border-white/[0.07] bg-[#171A22] p-4 sm:p-5"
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
                <div className="flex flex-wrap items-center gap-2 font-mono-tabular text-[11px]">
                  <span className="rounded-full border border-[#E05A2B]/35 bg-[#E05A2B]/12 px-2.5 py-0.5 font-medium text-[#F59B7A]">
                    {packTotalGiB} GiB total
                  </span>
                  <span
                    className={[
                      "rounded-full border px-2.5 py-0.5",
                      diskBelowRecommended
                        ? "border-[#E2A93B]/35 bg-[#E2A93B]/10 text-[#F0C05E]"
                        : "border-white/[0.09] bg-white/[0.04] text-[#B5BCCB]",
                    ].join(" ")}
                  >
                    Rec. {selectedPack.recommended_free_disk_gb} GiB free
                  </span>
                </div>
              )}
            </div>

            {starterPacksQuery.isLoading ? (
              <div className="rounded-xl border border-white/[0.06] bg-[#0B0C10] px-4 py-3 text-xs text-[#A3AAB9]">
                Loading starter pack file manifest for {selectedTierMeta.label}...
              </div>
            ) : selectedPack ? (
              <div className="space-y-3">
                <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
                  <p className="text-xs font-semibold text-[#F2F4F8]">{selectedPack.name}</p>
                  <span className="font-mono-tabular text-[11px] text-[#A3AAB9]">
                    {packInstalledCount} / {selectedPack.model_ids.length} files cached / resumable
                    HTTP downloads
                  </span>
                </div>

                <p className="text-[11px] leading-relaxed text-[#A3AAB9]">
                  {selectedPack.description}
                </p>

                {/* Pre-flight Disk Space Validation */}
                {diskBelowPackSize && modelsDriveFreeGb !== null && packTotalGiB !== null ? (
                  <div
                    role="status"
                    className="flex items-start gap-2.5 rounded-xl border border-[#E04F5F]/40 bg-[#201216] px-3.5 py-2.5 text-xs text-[#F799A4]"
                  >
                    <HardDrive className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>
                      Low disk space: current volume reports {modelsDriveFreeGb.toFixed(1)} GiB
                      free, which is less than the {packTotalGiB} GiB starter pack size. Free space
                      or switch your Model Cache Directory above before downloading.
                    </span>
                  </div>
                ) : diskBelowRecommended && modelsDriveFreeGb !== null ? (
                  <div
                    role="status"
                    className="flex items-start gap-2.5 rounded-xl border border-[#E2A93B]/35 bg-[#1E1910] px-3.5 py-2.5 text-xs text-[#F0C05E]"
                  >
                    <HardDrive className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>
                      Current drive reports {modelsDriveFreeGb.toFixed(1)} GiB free, below the
                      recommended {selectedPack.recommended_free_disk_gb} GiB headroom. Consider
                      switching the Model Cache Directory to another drive above.
                    </span>
                  </div>
                ) : null}

                {/* 1-Click Download Starter Pack Action Strip */}
                <div className="space-y-3 rounded-xl border border-[#E05A2B]/25 bg-[#0B0C10] px-3.5 py-3">
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <div className="min-w-0 space-y-0.5">
                      <p className="text-xs font-semibold text-[#F2F4F8]">
                        1-Click Local Starter Pack ({selectedTierMeta.shortVram} Tier)
                      </p>
                      <p className="font-mono-tabular text-[11px] text-[#A3AAB9]">
                        {selectedPack.model_ids.length} files /{" "}
                        {packTotalGiB ?? selectedPack.total_size_gb.toFixed(2)} GiB total
                        {modelsDriveFreeGb !== null
                          ? ` / ${modelsDriveFreeGb.toFixed(1)} GiB free`
                          : ""}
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
                          className="rounded-xl border-white/[0.12] bg-white/[0.05] text-[#F2F4F8]"
                        >
                          Cancel
                        </Button>
                      </div>
                    ) : (
                      <Button
                        variant={missingPackModelIds.length > 0 ? "primary" : "secondary"}
                        size="sm"
                        loading={downloadingPack || activePackDownloadCount > 0}
                        disabled={
                          missingPackModelIds.length === 0 || saveSettingsMutation.isPending
                        }
                        onClick={() => {
                          void handleDownloadStarterPack();
                        }}
                        leftIcon={
                          missingPackModelIds.length === 0 && activePackDownloadCount === 0 ? (
                            <CheckCircle2
                              className="h-3.5 w-3.5 text-[#3FB97C]"
                              aria-hidden="true"
                            />
                          ) : (
                            <Download className="h-3.5 w-3.5" aria-hidden="true" />
                          )
                        }
                        className="w-full shrink-0 rounded-xl text-center leading-snug sm:w-auto"
                      >
                        {missingPackModelIds.length === 0
                          ? activePackDownloadCount > 0
                            ? `Downloading Starter Pack (${activePackDownloadCount})...`
                            : "Starter Pack Ready"
                          : `Download Starter Pack for My GPU (${ctaSizeGiB} GiB)`}
                      </Button>
                    )}
                  </div>

                  {(activePackDownloadCount > 0 || packInstalledCount > 0) && (
                    <div className="space-y-1">
                      <div className="flex items-center justify-between font-mono-tabular text-[10px] text-[#A3AAB9]">
                        <span>
                          Overall pack readiness: {packInstalledCount} /{" "}
                          {selectedPack.model_ids.length} files
                        </span>
                        <span>{overallPackPercent}%</span>
                      </div>
                      <div
                        role="progressbar"
                        aria-label="Starter pack overall download progress"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={overallPackPercent}
                        className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]"
                      >
                        <div
                          className={[
                            "h-full rounded-full transition-all duration-300",
                            overallPackPercent >= 100 ? "bg-[#3FB97C]" : "bg-[#E05A2B]",
                          ].join(" ")}
                          style={{ width: `${overallPackPercent}%` }}
                        />
                      </div>
                    </div>
                  )}
                </div>

                {/* Per-File Resumable Download Manifest & Live Progress */}
                <ul
                  aria-label="Starter pack files"
                  className="divide-y divide-white/[0.05] overflow-hidden rounded-xl border border-white/[0.07] bg-[#0B0C10]"
                >
                  {selectedPackModels.map(({ modelId, model, progress }) => {
                    const statusDotClass =
                      progress.tone === "ready"
                        ? "bg-[#3FB97C]"
                        : progress.tone === "accent"
                          ? "bg-[#E05A2B]"
                          : progress.tone === "warn"
                            ? "bg-[#E2A93B]"
                            : progress.tone === "error"
                              ? "bg-[#E04F5F]"
                              : "bg-[#687083]";
                    const statusTextClass =
                      progress.tone === "ready"
                        ? "text-[#6FD9A1]"
                        : progress.tone === "accent"
                          ? "text-[#F59B7A]"
                          : progress.tone === "warn"
                            ? "text-[#F0C05E]"
                            : progress.tone === "error"
                              ? "text-[#F799A4]"
                              : "text-[#A3AAB9]";

                    return (
                      <li key={modelId} className="space-y-2 px-3.5 py-2.5">
                        <div className="flex flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between sm:gap-3">
                          <div className="min-w-0">
                            <p className="truncate text-xs font-medium text-[#F2F4F8]">
                              {model ? model.name : modelId}
                            </p>
                            {model && (
                              <p className="font-mono-tabular break-all text-[11px] text-[#8E96AA]">
                                {model.filename}
                              </p>
                            )}
                          </div>

                          <div className="flex shrink-0 flex-wrap items-center gap-3 text-xs">
                            {model && (
                              <span className="text-[11px] text-[#A3AAB9]">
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
                              <span className={statusTextClass}>{progress.statusLabel}</span>
                            </span>
                          </div>
                        </div>

                        {(progress.isActive || progress.isPartial) && (
                          <div className="space-y-1">
                            <div
                              role="progressbar"
                              aria-label={`${model ? model.name : modelId} download progress`}
                              aria-valuemin={0}
                              aria-valuemax={100}
                              aria-valuenow={progress.percent}
                              className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]"
                            >
                              <div
                                className={[
                                  "h-full rounded-full transition-all duration-200",
                                  progress.isPartial ? "bg-[#E2A93B]" : "bg-[#E05A2B]",
                                ].join(" ")}
                                style={{ width: `${progress.percent}%` }}
                              />
                            </div>
                            <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tabular text-[10px] text-[#A3AAB9]">
                              <span>
                                {formatGiB(progress.bytesDone)} / {formatGiB(progress.bytesTotal)}
                              </span>
                              <span>
                                {progress.phase === "verifying"
                                  ? "Verifying SHA-256"
                                  : progress.phase === "downloading" && progress.speedBps > 0
                                    ? `${progress.percent}% - ${formatSpeedMbps(progress.speedBps)}`
                                    : progress.isPartial
                                      ? `${progress.percent}% - Resumable`
                                      : `${progress.percent}%`}
                              </span>
                            </div>
                          </div>
                        )}
                      </li>
                    );
                  })}
                </ul>
              </div>
            ) : (
              <div className="rounded-xl border border-white/[0.06] bg-[#0B0C10] px-4 py-3 text-xs text-[#A3AAB9]">
                No starter pack metadata available for {selectedTierMeta.label}. You can still save
                settings and manage weights from the Models tab.
              </div>
            )}
          </section>

          {/* Collapsed Advanced Accordion: Remote ComfyUI Endpoint */}
          <section
            ref={remoteSectionRef}
            aria-labelledby="setup-section-remote-gpu"
            className="overflow-hidden rounded-2xl border border-white/[0.06] bg-[#141720]"
          >
            <button
              type="button"
              aria-expanded={remoteSectionExpanded}
              aria-controls={remotePanelId}
              onClick={() => setRemoteSectionExpanded((expanded) => !expanded)}
              className="flex min-h-[48px] w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-white/[0.03] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#E05A2B] sm:px-5"
            >
              <div className="flex min-w-0 items-center gap-2">
                {remoteSectionExpanded ? (
                  <ChevronDown
                    className="h-4 w-4 shrink-0 text-[#A3AAB9]"
                    aria-hidden="true"
                  />
                ) : (
                  <ChevronRight
                    className="h-4 w-4 shrink-0 text-[#A3AAB9]"
                    aria-hidden="true"
                  />
                )}
                <Server className="h-4 w-4 shrink-0 text-[#A3AAB9]" aria-hidden="true" />
                <h3
                  id="setup-section-remote-gpu"
                  className="truncate text-xs font-semibold tracking-[0.02em] text-[#D4D9E5]"
                >
                  Advanced: Remote ComfyUI Endpoint
                </h3>
              </div>

              <span className="font-mono-tabular shrink-0 rounded-full border border-white/[0.08] bg-[#0B0C10] px-2.5 py-0.5 text-[11px] text-[#A3AAB9]">
                {engineMode === "remote" ? "Remote Active" : "Optional"}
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
                    className="grid grid-cols-1 gap-1.5 rounded-xl border border-white/[0.07] bg-[#0B0C10] p-1 sm:grid-cols-3"
                  >
                    {(
                      [
                        { id: "local", label: "Local ComfyUI" },
                        { id: "remote", label: "Remote ComfyUI" },
                        { id: "mock", label: "Preview Mode" },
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
                            "min-h-[44px] rounded-lg px-3 text-xs font-medium transition-all focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[34px]",
                            active
                              ? "bg-[#222631] text-[#F2F4F8] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)] ring-1 ring-[#E05A2B]/45"
                              : "text-[#A3AAB9] hover:bg-white/[0.05] hover:text-[#F2F4F8]",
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
                      ? "Preview Mode is active for this session. You can organize shots, camera presets, and rough-cut timelines without local GPU rendering."
                      : "Selecting Preview Mode skips local ComfyUI startup so you can explore the studio immediately without downloading weights."}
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
                        placeholder="http://192.168.1.50:8188"
                        className="font-mono-tabular min-h-[44px] w-full min-w-0 rounded-xl border border-white/[0.09] bg-[#0B0C10] px-3.5 text-xs text-[#F2F4F8] placeholder:text-[#7E869A] transition-colors hover:border-white/[0.18] focus-visible:border-[#E05A2B]/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[40px]"
                      />
                      <p className="text-[11px] text-[#A3AAB9]">
                        Optional: point to an existing ComfyUI server on your local network or
                        secondary workstation.
                      </p>
                    </div>

                    <label
                      htmlFor={allowLanCheckboxId}
                      className="flex min-h-[44px] cursor-pointer items-center gap-2.5 text-xs text-[#E5E8F0] sm:min-h-[32px]"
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
                        className="h-4 w-4 shrink-0 rounded border-white/20 bg-[#0B0C10] accent-[#E05A2B] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]"
                      />
                      <span className="min-w-0">
                        Allow non-loopback / remote GPU URL (
                        <code className="font-mono-tabular text-[11px] text-[#D4D9E5]">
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
                        className="w-full rounded-xl border-white/[0.12] bg-[#0B0C10] text-[#F2F4F8] enabled:hover:border-white/[0.20] enabled:hover:bg-[#1A1E28] sm:w-auto"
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
                            ? "border-[#3FB97C]/35 bg-[#3FB97C]/[0.09] text-[#E5F7EE]"
                            : "border-[#E04F5F]/40 bg-[#E04F5F]/12 text-[#F799A4]",
                        ].join(" ")}
                      >
                        {connectionTestResult.reachable ? (
                          <div className="space-y-1">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="inline-flex items-center gap-1.5 font-semibold text-[#6FD9A1]">
                                <CheckCircle2
                                  className="h-3.5 w-3.5 shrink-0"
                                  aria-hidden="true"
                                />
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
                            <AlertTriangle
                              className="mt-0.5 h-3.5 w-3.5 shrink-0"
                              aria-hidden="true"
                            />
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
                        className="flex items-start gap-2 rounded-xl border border-[#E04F5F]/40 bg-[#E04F5F]/12 px-3.5 py-2.5 text-xs text-[#F799A4]"
                      >
                        <AlertTriangle
                          className="mt-0.5 h-3.5 w-3.5 shrink-0"
                          aria-hidden="true"
                        />
                        <span className="break-words">{connectionTestError}</span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>
        </div>

        {/* Sticky Modal Footer */}
        <footer className="flex shrink-0 flex-col gap-2.5 border-t border-white/[0.07] bg-[#0B0C10]/95 px-5 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <Button
            variant="secondary"
            size="md"
            loading={saveSettingsMutation.isPending && !onExplorePreview}
            disabled={downloadingPack}
            onClick={handleExplorePreview}
            leftIcon={<Eye className="h-3.5 w-3.5" aria-hidden="true" />}
            className="w-full shrink-0 rounded-xl border-white/[0.10] bg-[#171A22] text-[#E5E8F0] enabled:hover:border-white/[0.18] enabled:hover:bg-[#1E222D] sm:w-auto"
          >
            Explore in Preview Mode
          </Button>

          <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:gap-3">
            <span className="hidden text-[11px] text-[#A3AAB9] md:inline">
              {engineMode === "remote"
                ? "Applies remote ComfyUI endpoint and opens Studio."
                : "Downloads stay optional until you click Download."}
            </span>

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
          </div>
        </footer>
      </div>
    </div>
  );
}
