import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  FolderOpen,
  HardDrive,
  Layers,
  Package,
  RefreshCw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
  X,
} from "lucide-react";
import { type FormEvent, useEffect, useMemo, useRef, useState } from "react";
import {
  RigSlateApiError,
  getSystemStatus,
  updateSystemSettings,
} from "../../api/client";
import {
  type DiskUsageBreakdown,
  type ModelCleanupUnusedResponse,
  type ModelKind,
  type ModelStatus,
  type ModelVerifyResult,
  type StarterPackSummary,
  cleanupUnusedModels,
  deleteModel,
  downloadModel,
  getModelDiskUsage,
  listModels,
  listStarterPacks,
  verifyModel,
} from "../../api/modelsClient";
import type { ModelDownloadProgress as StoreModelDownloadProgress } from "../../stores/studioStore";
import type {
  HardwareTierId,
  SystemStatus,
  WsDownloadProgressPayload,
} from "../../types/api";
import { Button } from "../ui/Button";
import { EmptyState } from "../ui/EmptyState";
import { ErrorBanner } from "../ui/ErrorBanner";

export type ModelDownloadProgress =
  | StoreModelDownloadProgress
  | (Pick<WsDownloadProgressPayload, "bytes_done" | "bytes_total" | "speed_bps" | "status"> & {
      model_id?: string;
    });

export interface ModelManagerViewProps {
  downloadProgressByModel?: Record<string, ModelDownloadProgress>;
  systemStatus?: SystemStatus | null;
  onOpenSetupWizard?: () => void;
  onSettingsUpdated?: (status: SystemStatus) => void;
  className?: string;
}

type KindFilterTab =
  | "all"
  | "video_backbones"
  | "camera_loras"
  | "text_vae"
  | "audio"
  | "image_aux";
type StatusTone = "neutral" | "ready" | "warn" | "error" | "accent";

interface UiErrorState {
  errorCode: string;
  message: string;
  primaryAction?: string;
  diagnosticDetails?: string | Record<string, unknown>;
}

interface ResolvedModelState {
  badgeLabel: string;
  badgeTone: StatusTone;
  isActiveTransfer: boolean;
  isInstalled: boolean;
  isPartial: boolean;
  isCorrupted: boolean;
  bytesDone: number;
  bytesTotal: number;
  percent: number;
  speedBps: number;
  transferPhase: "queued" | "downloading" | "verifying" | null;
}

const BYTES_PER_KB = 1024;
const BYTES_PER_MB = 1024 * 1024;
const BYTES_PER_GB = 1024 * 1024 * 1024;
const LOW_DISK_WARN_BYTES = 25 * BYTES_PER_GB;
const CRITICAL_DISK_BYTES = 2 * BYTES_PER_GB;

const FILTER_TABS: ReadonlyArray<{ id: KindFilterTab; label: string }> = [
  { id: "all", label: "All" },
  { id: "video_backbones", label: "Video Backbones" },
  { id: "camera_loras", label: "Camera LoRAs" },
  { id: "text_vae", label: "Text / VAE" },
  { id: "audio", label: "Audio Models" },
  { id: "image_aux", label: "Image / Aux" },
];

const TIER_ORDER_RANK: Record<HardwareTierId, number> = {
  tier_low_8g: 0,
  tier_mid_12g: 1,
  tier_std_16g: 2,
  tier_pro_24g: 3,
};

const TIER_SHORT_LABELS: Record<HardwareTierId, string> = {
  tier_low_8g: "Low 8 GB",
  tier_mid_12g: "Mid 12 GB",
  tier_std_16g: "Standard 16 GB",
  tier_pro_24g: "Pro 24 GB+",
};

const STATUS_DOT_CLASSES: Record<StatusTone, string> = {
  neutral: "bg-[#687083]",
  ready: "bg-[#3FB97C]",
  warn: "bg-[#E2A93B]",
  error: "bg-[#E04F5F]",
  accent: "bg-[#E05A2B]",
};

const STATUS_TEXT_CLASSES: Record<StatusTone, string> = {
  neutral: "text-[#A3AAB9]",
  ready: "text-[#6FD9A1]",
  warn: "text-[#F0C05E]",
  error: "text-[#F799A4]",
  accent: "text-[#F59B7A]",
};

const KIND_DISPLAY_META: Record<
  string,
  { label: string; shortLabel: string; barColor: string }
> = {
  dit: { label: "Video Backbones", shortLabel: "DiT", barColor: "#E05A2B" },
  text_encoder: { label: "Text Encoders", shortLabel: "Text Enc", barColor: "#5B8DEF" },
  vae: { label: "3D VAEs", shortLabel: "VAE", barColor: "#3FB97C" },
  clip_vision: { label: "CLIP Vision", shortLabel: "CLIP", barColor: "#4CC3C8" },
  camera_lora: { label: "Camera LoRAs", shortLabel: "Cam LoRA", barColor: "#E2A93B" },
  distill_lora: { label: "Distill LoRAs", shortLabel: "Distill", barColor: "#B07CE8" },
  image_gen: { label: "Start-Frame Gen", shortLabel: "Image Gen", barColor: "#EC7CA8" },
  audio_gen: { label: "Audio & Foley", shortLabel: "Audio", barColor: "#D97757" },
  upscaler: { label: "Upscalers", shortLabel: "Upscaler", barColor: "#7AA874" },
  interpolator: { label: "Interpolators", shortLabel: "RIFE", barColor: "#8B95A5" },
};

const KIND_BREAKDOWN_ORDER: readonly ModelKind[] = [
  "dit",
  "text_encoder",
  "vae",
  "clip_vision",
  "camera_lora",
  "distill_lora",
  "image_gen",
  "audio_gen",
  "upscaler",
  "interpolator",
];

function formatBytes(bytes: number): string {
  const safe = Math.max(0, Number.isFinite(bytes) ? bytes : 0);
  if (safe === 0) {
    return "0 B";
  }
  if (safe < BYTES_PER_KB) {
    return `${Math.round(safe)} B`;
  }
  if (safe < BYTES_PER_MB) {
    return `${(safe / BYTES_PER_KB).toFixed(1)} KB`;
  }
  if (safe < BYTES_PER_GB) {
    return `${(safe / BYTES_PER_MB).toFixed(1)} MB`;
  }
  return `${(safe / BYTES_PER_GB).toFixed(2)} GB`;
}

function formatSpeedMbps(speedBps: number): string {
  const safe = Math.max(0, Number.isFinite(speedBps) ? speedBps : 0);
  const mbps = safe / BYTES_PER_MB;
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

function matchesKindFilter(kind: ModelKind, filter: KindFilterTab): boolean {
  switch (filter) {
    case "all":
      return true;
    case "video_backbones":
      return kind === "dit";
    case "camera_loras":
      return kind === "camera_lora";
    case "text_vae":
      return kind === "text_encoder" || kind === "vae" || kind === "clip_vision";
    case "audio":
      return kind === "audio_gen";
    case "image_aux":
      return (
        kind === "distill_lora" ||
        kind === "image_gen" ||
        kind === "upscaler" ||
        kind === "interpolator"
      );
  }
}

function normalizeError(error: unknown, fallbackAction = "Retry Operation"): UiErrorState {
  if (error instanceof RigSlateApiError) {
    return {
      errorCode: error.errorCode,
      message: error.message,
      primaryAction: error.primaryAction || fallbackAction,
      diagnosticDetails: error.diagnosticDetail ?? {
        error_code: error.errorCode,
        status: error.status,
        message: error.message,
      },
    };
  }
  if (error instanceof Error) {
    return {
      errorCode: "REQUEST_FAILED",
      message: error.message,
      primaryAction: fallbackAction,
      diagnosticDetails: error.stack ?? error.message,
    };
  }
  return {
    errorCode: "REQUEST_FAILED",
    message: "An unexpected model management error occurred.",
    primaryAction: fallbackAction,
  };
}

interface NormalizedDownloadProgress {
  bytesDone: number;
  bytesTotal: number;
  speedBps: number;
  status: string;
}

function normalizeDownloadProgress(
  entry: ModelDownloadProgress | undefined,
): NormalizedDownloadProgress | undefined {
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

function resolveModelState(
  model: ModelStatus,
  rawWsProgress: ModelDownloadProgress | undefined,
): ResolvedModelState {
  const wsProgress = normalizeDownloadProgress(rawWsProgress);
  const activeWsStatus = wsProgress?.status;
  if (
    wsProgress &&
    (activeWsStatus === "queued" ||
      activeWsStatus === "downloading" ||
      activeWsStatus === "verifying")
  ) {
    const bytesTotal = wsProgress.bytesTotal > 0 ? wsProgress.bytesTotal : model.size_bytes;
    const bytesDone = Math.max(0, wsProgress.bytesDone);
    const percent =
      activeWsStatus === "verifying"
        ? 100
        : bytesTotal > 0
          ? Math.min(100, Math.round((bytesDone / bytesTotal) * 100))
          : 0;
    return {
      badgeLabel:
        activeWsStatus === "queued"
          ? "Queued"
          : activeWsStatus === "verifying"
            ? "Verifying"
            : "Downloading",
      badgeTone: activeWsStatus === "queued" ? "warn" : "accent",
      isActiveTransfer: true,
      isInstalled: false,
      isPartial: false,
      isCorrupted: false,
      bytesDone,
      bytesTotal,
      percent,
      speedBps: wsProgress.speedBps,
      transferPhase: activeWsStatus,
    };
  }

  if (wsProgress && activeWsStatus === "completed") {
    const total = wsProgress.bytesTotal > 0 ? wsProgress.bytesTotal : model.size_bytes;
    return {
      badgeLabel: "Installed",
      badgeTone: "ready",
      isActiveTransfer: false,
      isInstalled: true,
      isPartial: false,
      isCorrupted: false,
      bytesDone: total,
      bytesTotal: total,
      percent: 100,
      speedBps: 0,
      transferPhase: null,
    };
  }

  if (
    model.status === "queued" ||
    model.status === "downloading" ||
    model.status === "verifying"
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
      badgeLabel:
        model.status === "queued"
          ? "Queued"
          : model.status === "verifying"
            ? "Verifying"
            : "Downloading",
      badgeTone: model.status === "queued" ? "warn" : "accent",
      isActiveTransfer: true,
      isInstalled: false,
      isPartial: false,
      isCorrupted: false,
      bytesDone,
      bytesTotal,
      percent,
      speedBps: model.speed_bps,
      transferPhase: model.status,
    };
  }

  if (model.status === "corrupted") {
    return {
      badgeLabel: "Corrupted",
      badgeTone: "error",
      isActiveTransfer: false,
      isInstalled: model.installed,
      isPartial: false,
      isCorrupted: true,
      bytesDone: model.installed_size_bytes,
      bytesTotal: model.size_bytes,
      percent: 100,
      speedBps: 0,
      transferPhase: null,
    };
  }

  if (model.installed || model.status === "installed") {
    return {
      badgeLabel: "Installed",
      badgeTone: "ready",
      isActiveTransfer: false,
      isInstalled: true,
      isPartial: false,
      isCorrupted: false,
      bytesDone: model.installed_size_bytes || model.size_bytes,
      bytesTotal: model.size_bytes,
      percent: 100,
      speedBps: 0,
      transferPhase: null,
    };
  }

  const partialBytes =
    wsProgress && activeWsStatus === "failed" && wsProgress.bytesDone > 0
      ? wsProgress.bytesDone
      : model.bytes_done;
  const hasPartialBytes = partialBytes > 0 && partialBytes < model.size_bytes;

  if (model.status === "failed" || activeWsStatus === "failed") {
    const percent =
      model.size_bytes > 0 ? Math.min(99, Math.round((partialBytes / model.size_bytes) * 100)) : 0;
    return {
      badgeLabel: hasPartialBytes ? "Partial" : "Failed",
      badgeTone: hasPartialBytes ? "warn" : "error",
      isActiveTransfer: false,
      isInstalled: false,
      isPartial: hasPartialBytes,
      isCorrupted: false,
      bytesDone: partialBytes,
      bytesTotal: model.size_bytes,
      percent,
      speedBps: 0,
      transferPhase: null,
    };
  }

  if (hasPartialBytes) {
    const percent =
      model.size_bytes > 0 ? Math.min(99, Math.round((partialBytes / model.size_bytes) * 100)) : 0;
    return {
      badgeLabel: "Partial",
      badgeTone: "warn",
      isActiveTransfer: false,
      isInstalled: false,
      isPartial: true,
      isCorrupted: false,
      bytesDone: partialBytes,
      bytesTotal: model.size_bytes,
      percent,
      speedBps: 0,
      transferPhase: null,
    };
  }

  return {
    badgeLabel: "Not Installed",
    badgeTone: "neutral",
    isActiveTransfer: false,
    isInstalled: false,
    isPartial: false,
    isCorrupted: false,
    bytesDone: 0,
    bytesTotal: model.size_bytes,
    percent: 0,
    speedBps: 0,
    transferPhase: null,
  };
}

function getKindMeta(kind: string): { label: string; shortLabel: string; barColor: string } {
  const known = KIND_DISPLAY_META[kind];
  if (known) {
    return known;
  }
  return {
    label: kind.replace(/_/g, " "),
    shortLabel: kind,
    barColor: "#6B7280",
  };
}

function buildDiskSegments(diskUsage: DiskUsageBreakdown | undefined): Array<{
  kind: string;
  label: string;
  bytes: number;
  percent: number;
  barColor: string;
}> {
  if (!diskUsage) {
    return [];
  }
  const totalBytes = Math.max(0, diskUsage.total_installed_bytes);
  const byKind = diskUsage.by_kind;
  const orderedKinds: string[] = [];

  for (const kind of KIND_BREAKDOWN_ORDER) {
    if ((byKind[kind] ?? 0) > 0) {
      orderedKinds.push(kind);
    }
  }
  for (const extraKind of Object.keys(byKind)) {
    if (!orderedKinds.includes(extraKind) && (byKind[extraKind] ?? 0) > 0) {
      orderedKinds.push(extraKind);
    }
  }

  return orderedKinds.map((kind) => {
    const bytes = byKind[kind] ?? 0;
    const meta = getKindMeta(kind);
    const percent = totalBytes > 0 ? (bytes / totalBytes) * 100 : 0;
    return {
      kind,
      label: meta.label,
      bytes,
      percent,
      barColor: meta.barColor,
    };
  });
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

const EMPTY_PROGRESS_MAP: Record<string, ModelDownloadProgress> = {};

export function ModelManagerView({
  downloadProgressByModel = EMPTY_PROGRESS_MAP,
  systemStatus: externalSystemStatus,
  onOpenSetupWizard,
  onSettingsUpdated,
  className = "",
}: ModelManagerViewProps) {
  const queryClient = useQueryClient();

  const [localUpdatedStatus, setLocalUpdatedStatus] = useState<SystemStatus | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [activeFilter, setActiveFilter] = useState<KindFilterTab>("all");
  const [modelsDirDraft, setModelsDirDraft] = useState("");
  const [projectsRootDraft, setProjectsRootDraft] = useState("");
  const [pathsDirty, setPathsDirty] = useState(false);
  const [pathsNotice, setPathsNotice] = useState<string | null>(null);
  const [bannerError, setBannerError] = useState<UiErrorState | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [cleanupPanelOpen, setCleanupPanelOpen] = useState(false);
  const [cleanupPreview, setCleanupPreview] = useState<ModelCleanupUnusedResponse | null>(null);
  const [pendingDownloadIds, setPendingDownloadIds] = useState<Record<string, boolean>>({});
  const [pendingVerifyIds, setPendingVerifyIds] = useState<Record<string, boolean>>({});
  const [pendingDeleteIds, setPendingDeleteIds] = useState<Record<string, boolean>>({});
  const [verifiedByModel, setVerifiedByModel] = useState<Record<string, ModelVerifyResult>>({});
  const [activePackDownloadTier, setActivePackDownloadTier] = useState<HardwareTierId | null>(null);
  const [downloadingAllCameraLoras, setDownloadingAllCameraLoras] = useState(false);
  const [confirmLowDiskRecommended, setConfirmLowDiskRecommended] = useState(false);

  const prevWsStatusesRef = useRef<Record<string, string>>({});

  const systemStatusQuery = useQuery({
    queryKey: ["system-status"],
    queryFn: ({ signal }) => getSystemStatus(signal),
    enabled: externalSystemStatus === undefined,
  });

  useEffect(() => {
    setLocalUpdatedStatus(null);
  }, [externalSystemStatus]);

  const effectiveSystemStatus =
    localUpdatedStatus ?? externalSystemStatus ?? systemStatusQuery.data ?? null;

  const hasActiveWsDownload = useMemo(() => {
    for (const progress of Object.values(downloadProgressByModel)) {
      if (
        progress.status === "queued" ||
        progress.status === "downloading" ||
        progress.status === "verifying"
      ) {
        return true;
      }
    }
    return false;
  }, [downloadProgressByModel]);

  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: ({ signal }) => listModels(undefined, signal),
    refetchInterval: (query) => {
      const hasServerTransfer = (query.state.data ?? []).some(
        (m) => m.status === "queued" || m.status === "downloading" || m.status === "verifying",
      );
      return hasServerTransfer || hasActiveWsDownload ? 4_000 : false;
    },
  });

  const diskUsageQuery = useQuery({
    queryKey: ["models", "disk-usage"],
    queryFn: ({ signal }) => getModelDiskUsage(signal),
    refetchInterval: hasActiveWsDownload ? 6_000 : false,
  });

  const starterPacksQuery = useQuery({
    queryKey: ["models", "starter-packs"],
    queryFn: ({ signal }) => listStarterPacks(signal),
    refetchInterval: hasActiveWsDownload ? 6_000 : false,
  });

  const models = useMemo(() => modelsQuery.data ?? [], [modelsQuery.data]);
  const diskUsage = diskUsageQuery.data;
  const starterPacks = useMemo(() => {
    const raw = starterPacksQuery.data ?? [];
    return [...raw].sort(
      (a, b) => TIER_ORDER_RANK[a.tier_id] - TIER_ORDER_RANK[b.tier_id],
    );
  }, [starterPacksQuery.data]);

  const resolvedModelsDir = effectiveSystemStatus?.models_dir ?? diskUsage?.models_dir ?? "";
  const resolvedProjectsRoot = effectiveSystemStatus?.projects_root ?? "";

  useEffect(() => {
    if (!pathsDirty) {
      setModelsDirDraft(resolvedModelsDir);
      setProjectsRootDraft(resolvedProjectsRoot);
    }
  }, [pathsDirty, resolvedModelsDir, resolvedProjectsRoot]);

  // Refetch catalog, disk usage, and preset readiness when a WS transfer reaches a terminal state.
  useEffect(() => {
    const prevStatuses = prevWsStatusesRef.current;
    let shouldInvalidate = false;
    const nextStatuses: Record<string, string> = {};

    for (const [modelId, progress] of Object.entries(downloadProgressByModel)) {
      nextStatuses[modelId] = progress.status;
      const prevStatus = prevStatuses[modelId];
      if (
        (progress.status === "completed" || progress.status === "failed") &&
        prevStatus !== progress.status
      ) {
        shouldInvalidate = true;
      }
    }

    prevWsStatusesRef.current = nextStatuses;
    if (shouldInvalidate) {
      void queryClient.invalidateQueries({ queryKey: ["models"] });
      void queryClient.invalidateQueries({ queryKey: ["presets"] });
    }
  }, [downloadProgressByModel, queryClient]);

  const invalidateModelCaches = () => {
    void queryClient.invalidateQueries({ queryKey: ["models"] });
    void queryClient.invalidateQueries({ queryKey: ["models", "disk-usage"] });
    void queryClient.invalidateQueries({ queryKey: ["models", "starter-packs"] });
    void queryClient.invalidateQueries({ queryKey: ["presets"] });
  };

  const applyModelsDirMutation = useMutation({
    mutationFn: (modelsDir: string) =>
      updateSystemSettings({
        models_dir: modelsDir,
      }),
    onSuccess: (updatedStatus) => {
      setBannerError(null);
      setLocalUpdatedStatus(updatedStatus);
      setModelsDirDraft(updatedStatus.models_dir);
      setPathsDirty(
        normalizeDirPath(projectsRootDraft) !== normalizeDirPath(updatedStatus.projects_root),
      );
      setCleanupPanelOpen(false);
      setCleanupPreview(null);
      setPathsNotice(`Models folder switched to ${updatedStatus.models_dir}.`);
      onSettingsUpdated?.(updatedStatus);
      queryClient.setQueryData(["system-status"], updatedStatus);
      void queryClient.invalidateQueries({ queryKey: ["system-status"] });
      invalidateModelCaches();
    },
    onError: (error) => {
      setPathsNotice(null);
      setBannerError(normalizeError(error, "Check Models Folder"));
    },
  });

  const saveStoragePathsMutation = useMutation({
    mutationFn: (payload: { models_dir: string; projects_root: string }) =>
      updateSystemSettings({
        models_dir: payload.models_dir,
        projects_root: payload.projects_root,
      }),
    onSuccess: (updatedStatus) => {
      setBannerError(null);
      setLocalUpdatedStatus(updatedStatus);
      setPathsDirty(false);
      setModelsDirDraft(updatedStatus.models_dir);
      setProjectsRootDraft(updatedStatus.projects_root);
      setCleanupPanelOpen(false);
      setCleanupPreview(null);
      setPathsNotice("Storage paths updated.");
      onSettingsUpdated?.(updatedStatus);
      queryClient.setQueryData(["system-status"], updatedStatus);
      void queryClient.invalidateQueries({ queryKey: ["system-status"] });
      invalidateModelCaches();
    },
    onError: (error) => {
      setPathsNotice(null);
      setBannerError(normalizeError(error, "Check Storage Paths"));
    },
  });

  const cleanupDryRunMutation = useMutation({
    mutationFn: (tierId: HardwareTierId | null) =>
      cleanupUnusedModels({
        tier_id: tierId,
        dry_run: true,
      }),
    onSuccess: (result) => {
      setCleanupPreview(result);
    },
    onError: () => {
      // Fallback to local calculation if dry-run preview endpoint is unavailable.
      setCleanupPreview(null);
    },
  });

  const cleanupExecuteMutation = useMutation({
    mutationFn: (tierId: HardwareTierId | null) =>
      cleanupUnusedModels({
        tier_id: tierId,
        dry_run: false,
      }),
    onSuccess: (result) => {
      setBannerError(null);
      setCleanupPanelOpen(false);
      setCleanupPreview(null);
      queryClient.setQueryData(["models", "disk-usage"], result.disk_usage);
      const removedCount = result.deleted_model_ids.length;
      if (removedCount > 0) {
        setActionNotice(
          `Removed ${removedCount} unused optional ${
            removedCount === 1 ? "model" : "models"
          } and reclaimed ${formatBytes(result.freed_bytes)}. Active starter pack weights preserved.`,
        );
      } else {
        setActionNotice(
          "No unused optional models were removed. Active starter pack weights remain protected.",
        );
      }
      void queryClient.invalidateQueries({ queryKey: ["system-status"] });
      invalidateModelCaches();
    },
    onError: (error) => {
      setBannerError(normalizeError(error, "Wait for Active Render"));
    },
  });

  const downloadSingleMutation = useMutation({
    mutationFn: (modelId: string) => downloadModel(modelId),
    onMutate: (modelId) => {
      setBannerError(null);
      setPendingDownloadIds((prev) => ({ ...prev, [modelId]: true }));
    },
    onSuccess: (_accepted, modelId) => {
      setActionNotice(`Queued download for ${modelId}.`);
      invalidateModelCaches();
    },
    onError: (error) => {
      setBannerError(normalizeError(error, "Retry Download"));
    },
    onSettled: (_data, _error, modelId) => {
      setPendingDownloadIds((prev) => {
        const next = { ...prev };
        delete next[modelId];
        return next;
      });
    },
  });

  const verifySingleMutation = useMutation({
    mutationFn: (modelId: string) => verifyModel(modelId),
    onMutate: (modelId) => {
      setBannerError(null);
      setPendingVerifyIds((prev) => ({ ...prev, [modelId]: true }));
    },
    onSuccess: (result) => {
      setVerifiedByModel((prev) => ({ ...prev, [result.model_id]: result }));
      if (result.verified) {
        setActionNotice(`SHA-256 verified for ${result.model_id}.`);
      } else {
        setBannerError({
          errorCode: "CHECKSUM_MISMATCH",
          message: `SHA-256 verification failed for ${result.model_id}.`,
          primaryAction: "Retry Download",
          diagnosticDetails: {
            expected_sha256: result.expected_sha256,
            actual_sha256: result.sha256,
          },
        });
      }
      invalidateModelCaches();
    },
    onError: (error) => {
      setBannerError(normalizeError(error, "Retry Download"));
      invalidateModelCaches();
    },
    onSettled: (_data, _error, modelId) => {
      setPendingVerifyIds((prev) => {
        const next = { ...prev };
        delete next[modelId];
        return next;
      });
    },
  });

  const deleteSingleMutation = useMutation({
    mutationFn: (modelId: string) => deleteModel(modelId),
    onMutate: (modelId) => {
      setBannerError(null);
      setPendingDeleteIds((prev) => ({ ...prev, [modelId]: true }));
    },
    onSuccess: (_void, modelId) => {
      setConfirmDeleteId((current) => (current === modelId ? null : current));
      setVerifiedByModel((prev) => {
        const next = { ...prev };
        delete next[modelId];
        return next;
      });
      setActionNotice(`Removed local weight ${modelId}.`);
      invalidateModelCaches();
    },
    onError: (error) => {
      setBannerError(normalizeError(error, "Wait for Active Render"));
    },
    onSettled: (_data, _error, modelId) => {
      setPendingDeleteIds((prev) => {
        const next = { ...prev };
        delete next[modelId];
        return next;
      });
    },
  });

  const modelsById = useMemo(() => {
    const map = new Map<string, ModelStatus>();
    for (const model of models) {
      map.set(model.model_id, model);
    }
    return map;
  }, [models]);

  const resolvedStateByModel = useMemo(() => {
    const map = new Map<string, ResolvedModelState>();
    for (const model of models) {
      map.set(model.model_id, resolveModelState(model, downloadProgressByModel[model.model_id]));
    }
    return map;
  }, [models, downloadProgressByModel]);

  const cameraLoraModels = useMemo(
    () => models.filter((model) => model.kind === "camera_lora"),
    [models],
  );

  const cameraLoraSummary = useMemo(() => {
    let installedCount = 0;
    let remainingBytes = 0;
    let totalBytes = 0;
    const missingIds: string[] = [];

    for (const lora of cameraLoraModels) {
      totalBytes += lora.size_bytes;
      const state = resolvedStateByModel.get(lora.model_id);
      if (state?.isInstalled) {
        installedCount += 1;
      } else {
        remainingBytes += lora.size_bytes;
        if (!state?.isActiveTransfer) {
          missingIds.push(lora.model_id);
        }
      }
    }

    return {
      totalCount: cameraLoraModels.length,
      installedCount,
      remainingBytes,
      totalBytes,
      missingIds,
      allReady: cameraLoraModels.length > 0 && installedCount === cameraLoraModels.length,
    };
  }, [cameraLoraModels, resolvedStateByModel]);

  const filterCounts = useMemo(() => {
    const counts: Record<KindFilterTab, number> = {
      all: models.length,
      video_backbones: 0,
      camera_loras: 0,
      text_vae: 0,
      audio: 0,
      image_aux: 0,
    };
    for (const model of models) {
      if (matchesKindFilter(model.kind, "video_backbones")) {
        counts.video_backbones += 1;
      }
      if (matchesKindFilter(model.kind, "camera_loras")) {
        counts.camera_loras += 1;
      }
      if (matchesKindFilter(model.kind, "text_vae")) {
        counts.text_vae += 1;
      }
      if (matchesKindFilter(model.kind, "audio")) {
        counts.audio += 1;
      }
      if (matchesKindFilter(model.kind, "image_aux")) {
        counts.image_aux += 1;
      }
    }
    return counts;
  }, [models]);

  const filteredModels = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    return models.filter((model) => {
      if (!matchesKindFilter(model.kind, activeFilter)) {
        return false;
      }
      if (query.length === 0) {
        return true;
      }
      return (
        model.name.toLowerCase().includes(query) ||
        model.filename.toLowerCase().includes(query) ||
        model.model_id.toLowerCase().includes(query) ||
        model.repo_id.toLowerCase().includes(query) ||
        model.license.toLowerCase().includes(query) ||
        formatLicenseLabel(model.license).toLowerCase().includes(query)
      );
    });
  }, [models, activeFilter, searchQuery]);

  const diskSegments = useMemo(() => buildDiskSegments(diskUsage), [diskUsage]);

  const handleApplyModelsFolder = () => {
    setPathsNotice(null);
    const modelsErr = validateStoragePath(modelsDirDraft, "Models Cache Dir");
    if (modelsErr) {
      setBannerError({
        errorCode: "INVALID_PATH",
        message: modelsErr,
        primaryAction: "Check Models Folder",
      });
      return;
    }
    applyModelsDirMutation.mutate(modelsDirDraft.trim());
  };

  const handleSaveStoragePaths = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setPathsNotice(null);
    const modelsErr = validateStoragePath(modelsDirDraft, "Models Cache Dir");
    if (modelsErr) {
      setBannerError({
        errorCode: "INVALID_PATH",
        message: modelsErr,
        primaryAction: "Check Storage Paths",
      });
      return;
    }
    const projectsErr = validateStoragePath(projectsRootDraft, "Projects Root Dir");
    if (projectsErr) {
      setBannerError({
        errorCode: "INVALID_PATH",
        message: projectsErr,
        primaryAction: "Check Storage Paths",
      });
      return;
    }
    saveStoragePathsMutation.mutate({
      models_dir: modelsDirDraft.trim(),
      projects_root: projectsRootDraft.trim(),
    });
  };

  const enqueueBatchDownloads = async (modelIds: string[], label: string) => {
    if (modelIds.length === 0) {
      return;
    }
    setBannerError(null);
    let queuedCount = 0;
    let firstError: unknown = null;

    for (const modelId of modelIds) {
      try {
        await downloadModel(modelId);
        queuedCount += 1;
      } catch (error: unknown) {
        if (firstError === null) {
          firstError = error;
        }
      }
    }

    invalidateModelCaches();
    if (queuedCount > 0) {
      setActionNotice(
        `Queued ${queuedCount} ${queuedCount === 1 ? "weight" : "weights"} for ${label}.`,
      );
    }
    if (firstError !== null) {
      setBannerError(normalizeError(firstError, "Retry Download"));
    }
  };

  const handleDownloadStarterPack = async (pack: StarterPackSummary) => {
    const missingIds = pack.model_ids.filter((id) => {
      const state = resolvedStateByModel.get(id);
      if (state) {
        return !state.isInstalled && !state.isActiveTransfer;
      }
      const model = modelsById.get(id);
      return model ? !model.installed : true;
    });
    if (missingIds.length === 0) {
      return;
    }
    setActivePackDownloadTier(pack.tier_id);
    try {
      await enqueueBatchDownloads(missingIds, pack.name);
    } finally {
      setActivePackDownloadTier(null);
    }
  };

  const handleDownloadAllCameraPresets = async () => {
    if (cameraLoraSummary.missingIds.length === 0) {
      return;
    }
    setDownloadingAllCameraLoras(true);
    try {
      await enqueueBatchDownloads(cameraLoraSummary.missingIds, "Camera Preset LoRAs");
    } finally {
      setDownloadingAllCameraLoras(false);
    }
  };

  const handleRefreshAll = () => {
    setBannerError(null);
    void queryClient.invalidateQueries({ queryKey: ["models"] });
    void queryClient.invalidateQueries({ queryKey: ["system-status"] });
    void queryClient.invalidateQueries({ queryKey: ["presets"] });
  };

  const queryError =
    modelsQuery.error ?? diskUsageQuery.error ?? starterPacksQuery.error ?? null;
  const displayedError =
    bannerError ?? (queryError ? normalizeError(queryError, "Refresh Catalog") : null);

  const activeTierId = effectiveSystemStatus?.hardware.active_tier ?? null;
  const detectedTierId = effectiveSystemStatus?.hardware.detected_tier ?? null;
  const installedBytes = diskUsage?.total_installed_bytes ?? 0;
  const freeDiskBytes = diskUsage?.disk_free_bytes ?? 0;
  const totalDiskBytes = diskUsage?.disk_total_bytes ?? 0;
  const isLowDiskWarning = diskUsage !== undefined && freeDiskBytes < LOW_DISK_WARN_BYTES;
  const isCriticalDiskWarning = diskUsage !== undefined && freeDiskBytes < CRITICAL_DISK_BYTES;
  const freeDiskTone: StatusTone =
    diskUsage === undefined
      ? "neutral"
      : isCriticalDiskWarning
        ? "error"
        : isLowDiskWarning
          ? "warn"
          : "ready";

  const diskMeterMetrics = useMemo(() => {
    if (!diskUsage) {
      return {
        installedPct: 0,
        otherUsedPct: 0,
        usedTotalPct: 0,
        otherUsedBytes: 0,
      };
    }
    if (totalDiskBytes > 0) {
      const usedBytes = Math.max(0, totalDiskBytes - freeDiskBytes);
      const otherUsedBytes = Math.max(0, usedBytes - installedBytes);
      const installedPct = Math.min(100, (installedBytes / totalDiskBytes) * 100);
      const otherUsedPct = Math.min(100 - installedPct, (otherUsedBytes / totalDiskBytes) * 100);
      return {
        installedPct,
        otherUsedPct,
        usedTotalPct: Math.min(100, Math.round((usedBytes / totalDiskBytes) * 100)),
        otherUsedBytes,
      };
    }
    const denominator = installedBytes + freeDiskBytes;
    const installedPct = denominator > 0 ? Math.min(100, (installedBytes / denominator) * 100) : 0;
    return {
      installedPct,
      otherUsedPct: 0,
      usedTotalPct: Math.round(installedPct),
      otherUsedBytes: 0,
    };
  }, [diskUsage, freeDiskBytes, installedBytes, totalDiskBytes]);

  const recommendedPack = useMemo(() => {
    if (starterPacks.length === 0) {
      return null;
    }
    const targetTier = activeTierId ?? detectedTierId ?? "tier_low_8g";
    return (
      starterPacks.find((pack) => pack.tier_id === targetTier) ??
      starterPacks[0] ??
      null
    );
  }, [activeTierId, detectedTierId, starterPacks]);

  const protectedStarterModelIds = useMemo(() => {
    const ids = new Set<string>(recommendedPack?.model_ids ?? []);
    if (cleanupPreview) {
      for (const id of cleanupPreview.protected_model_ids) {
        ids.add(id);
      }
    }
    return ids;
  }, [cleanupPreview, recommendedPack]);

  const localUnusedSummary = useMemo(() => {
    const removableModels: ModelStatus[] = [];
    let reclaimableBytes = 0;

    for (const model of models) {
      const state = resolvedStateByModel.get(model.model_id);
      const isInstalled = state ? state.isInstalled : model.installed;
      const isBusy = state?.isActiveTransfer ?? false;
      if (isInstalled && !isBusy && !protectedStarterModelIds.has(model.model_id)) {
        removableModels.push(model);
        reclaimableBytes += model.installed_size_bytes || model.size_bytes;
      }
    }

    return {
      removableModels,
      removableIds: removableModels.map((model) => model.model_id),
      reclaimableBytes,
      protectedCount: protectedStarterModelIds.size,
    };
  }, [models, protectedStarterModelIds, resolvedStateByModel]);

  const resolvedCleanupSummary = useMemo(() => {
    if (cleanupPreview) {
      return {
        modelIds: cleanupPreview.deleted_model_ids,
        count: cleanupPreview.deleted_model_ids.length,
        freedBytes: cleanupPreview.freed_bytes,
        protectedCount: cleanupPreview.protected_model_ids.length,
      };
    }
    return {
      modelIds: localUnusedSummary.removableIds,
      count: localUnusedSummary.removableIds.length,
      freedBytes: localUnusedSummary.reclaimableBytes,
      protectedCount: localUnusedSummary.protectedCount,
    };
  }, [cleanupPreview, localUnusedSummary]);

  const recommendedPackStats = useMemo(() => {
    if (!recommendedPack) {
      return null;
    }
    const installedCount =
      models.length > 0
        ? recommendedPack.model_ids.reduce((count, id) => {
            const state = resolvedStateByModel.get(id);
            return count + (state?.isInstalled ? 1 : 0);
          }, 0)
        : recommendedPack.installed_count;
    const activeDownloads = recommendedPack.model_ids.filter(
      (id) => resolvedStateByModel.get(id)?.isActiveTransfer === true,
    ).length;
    const missingIds = recommendedPack.model_ids.filter((id) => {
      const state = resolvedStateByModel.get(id);
      if (state) {
        return !state.isInstalled && !state.isActiveTransfer;
      }
      const model = modelsById.get(id);
      return model ? !model.installed : true;
    });
    const isReady =
      models.length > 0
        ? recommendedPack.model_ids.length > 0 &&
          installedCount === recommendedPack.model_ids.length
        : recommendedPack.ready;
    const totalBytes =
      recommendedPack.total_size_bytes > 0
        ? recommendedPack.total_size_bytes
        : recommendedPack.model_ids.reduce(
            (sum, id) => sum + (modelsById.get(id)?.size_bytes ?? 0),
            0,
          );
    const totalGiB =
      totalBytes > 0 ? totalBytes / BYTES_PER_GB : recommendedPack.total_size_gb;
    const remainingBytes =
      models.length > 0
        ? recommendedPack.model_ids.reduce((sum, id) => {
            const state = resolvedStateByModel.get(id);
            const model = modelsById.get(id);
            if (state?.isInstalled || !model) {
              return sum;
            }
            return sum + model.size_bytes;
          }, 0)
        : recommendedPack.remaining_download_bytes;
    const remainingGiB = remainingBytes / BYTES_PER_GB;
    const freeDiskGb =
      diskUsage !== undefined
        ? diskUsage.disk_free_bytes / BYTES_PER_GB
        : (effectiveSystemStatus?.hardware.disk_free_gb ?? null);
    const diskBelowPackSize =
      freeDiskGb !== null && !isReady && freeDiskGb < Math.max(remainingGiB, 0.01);
    const diskBelowRecommended =
      freeDiskGb !== null &&
      !isReady &&
      freeDiskGb < recommendedPack.recommended_free_disk_gb;

    return {
      installedCount,
      activeDownloads,
      missingIds,
      isReady,
      totalGiB,
      remainingBytes,
      remainingGiB,
      freeDiskGb,
      diskBelowPackSize,
      diskBelowRecommended,
    };
  }, [
    diskUsage,
    effectiveSystemStatus?.hardware.disk_free_gb,
    models.length,
    modelsById,
    recommendedPack,
    resolvedStateByModel,
  ]);

  const recommendedPackTierId = recommendedPack?.tier_id ?? null;

  useEffect(() => {
    setConfirmLowDiskRecommended(false);
  }, [recommendedPackTierId]);

  const handleOpenCleanupConfirmation = () => {
    setBannerError(null);
    if (cleanupPanelOpen) {
      setCleanupPanelOpen(false);
      setCleanupPreview(null);
      return;
    }
    setCleanupPanelOpen(true);
    setCleanupPreview(null);
    cleanupDryRunMutation.mutate(activeTierId ?? detectedTierId);
  };

  const handleDownloadRecommendedPack = async (bypassDiskWarning = false) => {
    if (!recommendedPack || !recommendedPackStats) {
      return;
    }
    if (recommendedPackStats.missingIds.length === 0) {
      return;
    }
    if (recommendedPackStats.diskBelowPackSize && !bypassDiskWarning) {
      setConfirmLowDiskRecommended(true);
      return;
    }
    setConfirmLowDiskRecommended(false);
    await handleDownloadStarterPack(recommendedPack);
  };

  const modelsDirModified =
    modelsDirDraft.trim().length > 0 &&
    normalizeDirPath(modelsDirDraft) !== normalizeDirPath(resolvedModelsDir);

  return (
    <section
      aria-label="Model Manager"
      className={[
        "min-w-0 max-w-full overflow-x-hidden bg-[#0B0C10] text-[#F2F4F8]",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <div className="mx-auto w-full max-w-6xl space-y-6">
        {/* Editorial Studio Header */}
        <header className="flex flex-col gap-4 border-b border-white/[0.07] pb-5 sm:flex-row sm:items-end sm:justify-between">
          <div className="min-w-0 space-y-1.5">
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="text-lg font-semibold tracking-[-0.02em] text-[#F2F4F8]">
                Model & Weight Manager
              </h1>
              <span className="font-mono-tabular inline-flex items-center rounded-full border border-white/[0.09] bg-white/[0.04] px-2.5 py-0.5 text-[11px] text-[#A3AAB9]">
                .safetensors / .gguf only
              </span>
              {effectiveSystemStatus && (
                <span className="font-mono-tabular inline-flex items-center gap-1.5 rounded-full border border-[#E05A2B]/35 bg-[#E05A2B]/12 px-2.5 py-0.5 text-[11px] font-medium text-[#F59B7A]">
                  <span className="h-1.5 w-1.5 rounded-full bg-[#E05A2B]" aria-hidden="true" />
                  {TIER_SHORT_LABELS[effectiveSystemStatus.hardware.active_tier]}
                </span>
              )}
            </div>
            <p className="max-w-2xl text-xs leading-relaxed text-[#A3AAB9]">
              Ungated public Hugging Face open-weight downloads with HTTP Range resume, SHA-256
              checksum verification, drive switching, and one-click disk cleanup.
            </p>
          </div>

          <div className="flex shrink-0 flex-wrap items-center gap-2">
            {onOpenSetupWizard && (
              <Button
                variant="secondary"
                size="sm"
                onClick={onOpenSetupWizard}
                leftIcon={<SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />}
                className="rounded-xl border-white/[0.09] bg-[#171A22] text-[#E5E8F0] enabled:hover:border-white/[0.16] enabled:hover:bg-[#1E222D]"
              >
                Hardware Setup
              </Button>
            )}
            <Button
              variant="secondary"
              size="sm"
              onClick={handleRefreshAll}
              loading={
                modelsQuery.isFetching ||
                diskUsageQuery.isFetching ||
                starterPacksQuery.isFetching
              }
              leftIcon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
              className="rounded-xl border-white/[0.09] bg-[#171A22] text-[#E5E8F0] enabled:hover:border-white/[0.16] enabled:hover:bg-[#1E222D]"
            >
              Refresh
            </Button>
          </div>
        </header>

        {/* Action Feedback & Error Banner */}
        {displayedError && (
          <ErrorBanner
            errorCode={displayedError.errorCode}
            message={displayedError.message}
            primaryAction={displayedError.primaryAction}
            onAction={handleRefreshAll}
            onDismiss={bannerError ? () => setBannerError(null) : undefined}
            diagnosticDetails={displayedError.diagnosticDetails}
            className="rounded-2xl"
          />
        )}

        {actionNotice && (
          <div
            role="status"
            aria-live="polite"
            className="flex items-center justify-between gap-3 rounded-xl border border-[#3FB97C]/30 bg-[#3FB97C]/[0.09] px-4 py-2.5 text-xs text-[#E5F7EE]"
          >
            <div className="flex min-w-0 items-center gap-2.5">
              <CheckCircle2
                className="h-4 w-4 shrink-0 text-[#3FB97C]"
                aria-hidden="true"
              />
              <span className="break-words">{actionNotice}</span>
            </div>
            <button
              type="button"
              onClick={() => setActionNotice(null)}
              aria-label="Dismiss notification"
              className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-lg text-[#A3AAB9] transition-colors hover:bg-white/[0.08] hover:text-[#F2F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[28px] sm:min-w-[28px]"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        )}

        {/* Recommended Pack for My GPU Action Card */}
        {recommendedPack && recommendedPackStats && (
          <section
            aria-label="Recommended Pack for My GPU"
            className="relative overflow-hidden rounded-2xl border border-[#E05A2B]/35 bg-[#12141A] p-5"
          >
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-[#E05A2B] via-[#E05A2B]/70 to-transparent"
            />
            <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
              <div className="min-w-0 space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <Cpu className="h-4 w-4 shrink-0 text-[#E05A2B]" aria-hidden="true" />
                  <h2 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#F2F4F8]">
                    Recommended Pack for My GPU
                  </h2>
                  <span className="font-mono-tabular inline-flex items-center rounded-full border border-[#E05A2B]/35 bg-[#E05A2B]/12 px-2.5 py-0.5 text-[11px] font-medium text-[#F59B7A]">
                    {TIER_SHORT_LABELS[recommendedPack.tier_id]}
                  </span>
                </div>

                <p className="text-xs leading-relaxed text-[#E5E8F0]">
                  Active tier bundle: {recommendedPack.name} ({recommendedPack.model_ids.length}{" "}
                  files, {recommendedPackStats.totalGiB.toFixed(2)} GiB total)
                </p>

                <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 font-mono-tabular text-[11px]">
                  <span className="text-[#A3AAB9]">
                    Cached: {recommendedPackStats.installedCount} / {recommendedPack.model_ids.length} files
                  </span>
                  {recommendedPackStats.freeDiskGb !== null && (
                    <span
                      className={
                        recommendedPackStats.diskBelowPackSize
                          ? "text-[#F799A4]"
                          : recommendedPackStats.diskBelowRecommended
                            ? "text-[#F0C05E]"
                            : "text-[#6FD9A1]"
                      }
                    >
                      Disk: {recommendedPackStats.freeDiskGb.toFixed(1)} GiB free (rec.{" "}
                      {recommendedPack.recommended_free_disk_gb} GiB)
                    </span>
                  )}
                  {!recommendedPackStats.isReady && recommendedPackStats.remainingBytes > 0 && (
                    <span className="text-[#D4D9E5]">
                      Remaining: {recommendedPackStats.remainingGiB.toFixed(2)} GiB
                    </span>
                  )}
                </div>

                {recommendedPackStats.diskBelowPackSize &&
                  recommendedPackStats.freeDiskGb !== null && (
                    <div
                      role="alert"
                      className="flex items-start gap-2 rounded-xl border border-[#E04F5F]/40 bg-[#201216] px-3 py-2 text-[11px] text-[#F799A4]"
                    >
                      <AlertTriangle
                        className="mt-0.5 h-3.5 w-3.5 shrink-0"
                        aria-hidden="true"
                      />
                      <span>
                        Pre-flight disk check: {recommendedPackStats.freeDiskGb.toFixed(1)} GiB free
                        is below the {recommendedPackStats.remainingGiB.toFixed(2)} GiB required for
                        missing pack files. Free disk space or switch Models Cache Dir below before
                        downloading.
                      </span>
                    </div>
                  )}

                {!recommendedPackStats.diskBelowPackSize &&
                  recommendedPackStats.diskBelowRecommended &&
                  recommendedPackStats.freeDiskGb !== null && (
                    <div
                      role="status"
                      className="flex items-start gap-2 rounded-xl border border-[#E2A93B]/35 bg-[#1E1910] px-3 py-2 text-[11px] text-[#F0C05E]"
                    >
                      <HardDrive
                        className="mt-0.5 h-3.5 w-3.5 shrink-0"
                        aria-hidden="true"
                      />
                      <span>
                        Disk headroom notice: {recommendedPackStats.freeDiskGb.toFixed(1)} GiB free
                        is below the recommended {recommendedPack.recommended_free_disk_gb} GiB
                        workspace buffer.
                      </span>
                    </div>
                  )}
              </div>

              <div className="flex shrink-0 flex-col gap-2 sm:flex-row sm:items-center">
                {confirmLowDiskRecommended ? (
                  <>
                    <Button
                      variant="danger"
                      size="md"
                      loading={activePackDownloadTier === recommendedPack.tier_id}
                      onClick={() => {
                        void handleDownloadRecommendedPack(true);
                      }}
                      className="w-full rounded-xl sm:w-auto"
                    >
                      Download Anyway
                    </Button>
                    <Button
                      variant="secondary"
                      size="md"
                      onClick={() => setConfirmLowDiskRecommended(false)}
                      className="w-full rounded-xl border-white/[0.12] bg-white/[0.05] text-[#F2F4F8] sm:w-auto"
                    >
                      Cancel
                    </Button>
                  </>
                ) : (
                  <Button
                    variant={recommendedPackStats.isReady ? "secondary" : "primary"}
                    size="md"
                    loading={
                      activePackDownloadTier === recommendedPack.tier_id ||
                      recommendedPackStats.activeDownloads > 0
                    }
                    disabled={
                      recommendedPackStats.isReady ||
                      recommendedPackStats.missingIds.length === 0
                    }
                    onClick={() => {
                      void handleDownloadRecommendedPack();
                    }}
                    leftIcon={
                      recommendedPackStats.isReady ? (
                        <CheckCircle2 className="h-4 w-4 text-[#3FB97C]" aria-hidden="true" />
                      ) : (
                        <Download className="h-4 w-4" aria-hidden="true" />
                      )
                    }
                    className="w-full shrink-0 rounded-xl text-center leading-snug sm:w-auto"
                  >
                    {recommendedPackStats.isReady
                      ? "Recommended Pack Ready"
                      : recommendedPackStats.activeDownloads > 0
                        ? `Downloading (${recommendedPackStats.activeDownloads})...`
                        : "Download Recommended Pack for My GPU"}
                  </Button>
                )}
              </div>
            </div>
          </section>
        )}

        {/* Unified Model Disk Manager: Disk Space Meter, Cleanup, Breakdown & Drive Switcher */}
        <div className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#12141A]">
          <div className="flex flex-col gap-3 border-b border-white/[0.07] px-5 py-4 lg:flex-row lg:items-center lg:justify-between">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#F2F4F8]">
                  Disk Usage Breakdown
                </h2>
                {isCriticalDiskWarning ? (
                  <span
                    role="status"
                    className="inline-flex items-center gap-1.5 rounded-full border border-[#E04F5F]/45 bg-[#E04F5F]/15 px-2.5 py-0.5 font-mono-tabular text-[11px] font-medium text-[#F799A4]"
                  >
                    <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
                    <span>Critical Disk (&lt; 2 GB free)</span>
                  </span>
                ) : isLowDiskWarning ? (
                  <span
                    role="status"
                    className="inline-flex items-center gap-1.5 rounded-full border border-[#E2A93B]/40 bg-[#E2A93B]/12 px-2.5 py-0.5 font-mono-tabular text-[11px] font-medium text-[#F0C05E]"
                  >
                    <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
                    <span>Low Disk (&lt; 25 GB free)</span>
                  </span>
                ) : null}
              </div>
              <p className="mt-0.5 text-xs text-[#A3AAB9]">
                Active Models drive meter, weight footprint by category, and one-click cleanup
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="font-mono-tabular inline-flex items-center gap-2 rounded-full border border-white/[0.08] bg-[#0B0C10] px-3 py-1.5 text-xs">
                <span
                  className={`h-2 w-2 shrink-0 rounded-full ${STATUS_DOT_CLASSES[freeDiskTone]}`}
                  aria-hidden="true"
                />
                <span className={STATUS_TEXT_CLASSES[freeDiskTone]}>
                  {diskUsage ? `${formatBytes(freeDiskBytes)} free` : "Checking disk..."}
                </span>
              </div>

              <Button
                variant={localUnusedSummary.removableIds.length > 0 ? "danger" : "secondary"}
                size="sm"
                aria-expanded={cleanupPanelOpen}
                loading={cleanupDryRunMutation.isPending}
                onClick={handleOpenCleanupConfirmation}
                leftIcon={<Trash2 className="h-3.5 w-3.5" aria-hidden="true" />}
                className="rounded-xl"
              >
                Delete Unused Models
                {localUnusedSummary.removableIds.length > 0
                  ? ` (${localUnusedSummary.removableIds.length})`
                  : ""}
              </Button>
            </div>
          </div>

          {/* Inline Delete Unused Models Confirmation Bar */}
          {cleanupPanelOpen && (
            <div
              role="region"
              aria-label="Delete unused models confirmation"
              className="border-b border-white/[0.07] bg-[#1A1519] px-5 py-4"
            >
              <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
                <div className="min-w-0 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <Trash2 className="h-4 w-4 shrink-0 text-[#F799A4]" aria-hidden="true" />
                    <p className="text-xs font-semibold text-[#F2F4F8]">
                      {cleanupDryRunMutation.isPending
                        ? "Scanning installed optional models outside your active starter pack..."
                        : resolvedCleanupSummary.count > 0
                          ? `Remove ${resolvedCleanupSummary.count} unused optional ${
                              resolvedCleanupSummary.count === 1 ? "model" : "models"
                            } and reclaim ${formatBytes(resolvedCleanupSummary.freedBytes)}?`
                          : "No unused optional models found on disk"}
                    </p>
                  </div>

                  <p className="text-[11px] leading-relaxed text-[#C7CCD9]">
                    {resolvedCleanupSummary.count > 0 ? (
                      <>
                        Active tier starter pack weights (
                        <span className="font-mono-tabular text-[#6FD9A1]">
                          {resolvedCleanupSummary.protectedCount} protected
                        </span>
                        ) will not be deleted.
                      </>
                    ) : (
                      <>
                        All currently cached weights belong to your active tier starter pack (
                        <span className="font-mono-tabular text-[#6FD9A1]">
                          {resolvedCleanupSummary.protectedCount} protected
                        </span>
                        ).
                      </>
                    )}
                  </p>

                  {resolvedCleanupSummary.count > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                      {resolvedCleanupSummary.modelIds.slice(0, 6).map((modelId) => {
                        const match = modelsById.get(modelId);
                        return (
                          <span
                            key={modelId}
                            className="font-mono-tabular inline-flex items-center rounded-md border border-[#E04F5F]/30 bg-[#0B0C10]/80 px-2 py-0.5 text-[10px] text-[#F799A4]"
                          >
                            {match ? match.name : modelId}
                          </span>
                        );
                      })}
                      {resolvedCleanupSummary.modelIds.length > 6 && (
                        <span className="font-mono-tabular text-[10px] text-[#A3AAB9]">
                          +{resolvedCleanupSummary.modelIds.length - 6} more
                        </span>
                      )}
                    </div>
                  )}
                </div>

                <div className="flex shrink-0 flex-wrap items-center gap-2">
                  {resolvedCleanupSummary.count > 0 && (
                    <Button
                      variant="danger"
                      size="sm"
                      loading={cleanupExecuteMutation.isPending}
                      disabled={cleanupDryRunMutation.isPending}
                      onClick={() => cleanupExecuteMutation.mutate(activeTierId ?? detectedTierId)}
                      className="rounded-xl"
                    >
                      Confirm Delete ({formatBytes(resolvedCleanupSummary.freedBytes)})
                    </Button>
                  )}
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={cleanupExecuteMutation.isPending}
                    onClick={() => {
                      setCleanupPanelOpen(false);
                      setCleanupPreview(null);
                    }}
                    className="rounded-xl border-white/[0.12] bg-[#0B0C10] text-[#F2F4F8]"
                  >
                    Cancel
                  </Button>
                </div>
              </div>
            </div>
          )}

          {/* Active Models Drive Disk Space Meter */}
          <div className="space-y-2.5 border-b border-white/[0.06] bg-[#151821] px-5 py-4">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex min-w-0 items-center gap-2">
                <HardDrive className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]" aria-hidden="true" />
                <span className="font-semibold text-[#F2F4F8]">Models Drive Disk Space Meter</span>
                {resolvedModelsDir && (
                  <span className="font-mono-tabular hidden truncate text-[11px] text-[#A3AAB9] sm:inline">
                    ({resolvedModelsDir})
                  </span>
                )}
              </div>
              <span className="font-mono-tabular text-[11px] text-[#D4D9E5]">
                {diskUsage
                  ? `${formatBytes(installedBytes)} models / ${formatBytes(freeDiskBytes)} available`
                  : "Measuring active Models drive..."}
              </span>
            </div>

            <div
              role="progressbar"
              aria-label="Models drive disk space meter"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={diskMeterMetrics.usedTotalPct}
              className="flex h-3 w-full overflow-hidden rounded-full bg-[#0B0C10] p-[2px] ring-1 ring-inset ring-white/[0.08]"
            >
              {diskMeterMetrics.installedPct > 0 && (
                <div
                  title={`Installed models: ${formatBytes(installedBytes)}`}
                  style={{ width: `${Math.max(diskMeterMetrics.installedPct, 2)}%` }}
                  className="h-full rounded-l-full bg-[#E05A2B] transition-all duration-300"
                />
              )}
              {diskMeterMetrics.otherUsedPct > 0 && (
                <div
                  title={`Other drive files: ${formatBytes(diskMeterMetrics.otherUsedBytes)}`}
                  style={{ width: `${diskMeterMetrics.otherUsedPct}%` }}
                  className={[
                    "h-full bg-[#333A4D] transition-all duration-300",
                    diskMeterMetrics.installedPct === 0 ? "rounded-l-full" : "",
                  ].join(" ")}
                />
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-1.5 font-mono-tabular text-[11px] text-[#A3AAB9]">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-[#E05A2B]" aria-hidden="true" />
                  <span>Installed: {diskUsage ? formatBytes(installedBytes) : "--"}</span>
                </span>
                {diskUsage && totalDiskBytes > 0 && (
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-2 w-2 rounded-full bg-[#333A4D]" aria-hidden="true" />
                    <span>Other files: {formatBytes(diskMeterMetrics.otherUsedBytes)}</span>
                  </span>
                )}
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className={`h-2 w-2 rounded-full ${STATUS_DOT_CLASSES[freeDiskTone]}`}
                    aria-hidden="true"
                  />
                  <span className={STATUS_TEXT_CLASSES[freeDiskTone]}>
                    Available: {diskUsage ? formatBytes(freeDiskBytes) : "--"}
                  </span>
                </span>
              </div>
              {diskUsage && totalDiskBytes > 0 && (
                <span>{diskMeterMetrics.usedTotalPct}% volume used</span>
              )}
            </div>
          </div>

          {/* 3-Column Dark-Room Telemetry Band */}
          <div className="grid grid-cols-1 divide-y divide-white/[0.06] border-b border-white/[0.06] md:grid-cols-3 md:divide-x md:divide-y-0">
            <div className="px-5 py-4">
              <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.06em] text-[#A3AAB9]">
                <HardDrive className="h-3.5 w-3.5 text-[#E05A2B]" aria-hidden="true" />
                <span>Total Installed</span>
              </div>
              <p className="mt-2 font-mono-tabular text-2xl font-semibold tracking-[-0.02em] text-[#F2F4F8]">
                {diskUsage ? formatBytes(diskUsage.total_installed_bytes) : "--"}
              </p>
              <p className="mt-1 font-mono-tabular text-xs text-[#A3AAB9]">
                {diskUsage
                  ? `${diskUsage.installed_model_count} ${
                      diskUsage.installed_model_count === 1 ? "weight" : "weights"
                    } cached`
                  : "Scanning cache..."}
              </p>
            </div>

            <div className="px-5 py-4">
              <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.06em] text-[#A3AAB9]">
                <Layers className="h-3.5 w-3.5 text-[#3FB97C]" aria-hidden="true" />
                <span>Free Disk Space</span>
              </div>
              <p className="mt-2 font-mono-tabular text-2xl font-semibold tracking-[-0.02em] text-[#F2F4F8]">
                {diskUsage ? formatBytes(freeDiskBytes) : "--"}
              </p>
              <p className="mt-1 font-mono-tabular text-xs text-[#A3AAB9]">
                {diskUsage && totalDiskBytes > 0
                  ? `of ${formatBytes(totalDiskBytes)} volume`
                  : "Local filesystem volume"}
              </p>
            </div>

            <div className="px-5 py-4">
              <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.06em] text-[#A3AAB9]">
                <Download className="h-3.5 w-3.5 text-[#E2A93B]" aria-hidden="true" />
                <span>Partial Downloads</span>
              </div>
              <p className="mt-2 font-mono-tabular text-2xl font-semibold tracking-[-0.02em] text-[#F2F4F8]">
                {diskUsage ? formatBytes(diskUsage.partial_downloads_bytes) : "--"}
              </p>
              <p className="mt-1 text-xs text-[#A3AAB9]">Resumable .part transfer cache</p>
            </div>
          </div>

          {/* Crisp Storage Allocation Bar */}
          <div className="space-y-3 px-5 py-4">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-[#E5E8F0]">Usage by Model Kind</span>
              <span className="font-mono-tabular text-[11px] text-[#A3AAB9]">
                {diskSegments.length > 0
                  ? `${diskSegments.length} active categories`
                  : "No installed weights on disk"}
              </span>
            </div>

            <div
              className="flex h-2.5 w-full gap-[2px] overflow-hidden rounded-full bg-[#0B0C10] p-[2px] ring-1 ring-inset ring-white/[0.07]"
              role="img"
              aria-label={
                diskSegments.length > 0
                  ? `Installed disk usage breakdown: ${diskSegments
                      .map((seg) => `${seg.label} ${formatBytes(seg.bytes)}`)
                      .join(", ")}`
                  : "No installed weights on disk"
              }
            >
              {diskSegments.length > 0 ? (
                diskSegments.map((segment) => (
                  <div
                    key={segment.kind}
                    title={`${segment.label}: ${formatBytes(segment.bytes)} (${segment.percent.toFixed(1)}%)`}
                    style={{
                      width: `${Math.max(segment.percent, 2)}%`,
                      backgroundColor: segment.barColor,
                    }}
                    className="h-full rounded-full transition-all duration-200"
                  />
                ))
              ) : (
                <div className="h-full w-full rounded-full bg-white/[0.05]" />
              )}
            </div>

            {diskSegments.length > 0 && (
              <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-0.5">
                {diskSegments.map((segment) => (
                  <div
                    key={segment.kind}
                    className="flex min-w-0 items-center gap-2 text-xs"
                  >
                    <span
                      className="h-2 w-2 shrink-0 rounded-full"
                      style={{ backgroundColor: segment.barColor }}
                      aria-hidden="true"
                    />
                    <span className="text-[#C7CCD9]">{segment.label}</span>
                    <span className="font-mono-tabular text-[11px] text-[#A3AAB9]">
                      {formatBytes(segment.bytes)}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Inline Models Folder / Drive Switcher & Custom Storage Paths */}
          <form
            onSubmit={handleSaveStoragePaths}
            className="space-y-4 border-t border-white/[0.07] bg-[#0E1016] px-5 py-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <FolderOpen className="h-3.5 w-3.5 text-[#E05A2B]" aria-hidden="true" />
                <h3 className="text-[11px] font-semibold uppercase tracking-[0.07em] text-[#E5E8F0]">
                  Models Folder / Drive Switcher
                </h3>
              </div>
              {pathsNotice && (
                <span className="text-xs font-medium text-[#6FD9A1]" role="status">
                  {pathsNotice}
                </span>
              )}
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div className="min-w-0 space-y-1.5">
                <label
                  htmlFor="model-manager-models-dir"
                  className="block text-xs font-medium text-[#D4D9E5]"
                >
                  Models Cache Dir
                </label>
                <div className="flex flex-col gap-2 sm:flex-row sm:items-stretch">
                  <input
                    id="model-manager-models-dir"
                    type="text"
                    value={modelsDirDraft}
                    onChange={(event) => {
                      setModelsDirDraft(event.target.value);
                      setPathsDirty(true);
                      setPathsNotice(null);
                    }}
                    placeholder="D:\RigSlateModels"
                    className="font-mono-tabular min-h-[44px] w-full min-w-0 flex-1 rounded-xl border border-white/[0.09] bg-[#0B0C10] px-3.5 text-xs text-[#F2F4F8] placeholder:text-[#7E869A] transition-colors hover:border-white/[0.16] focus-visible:border-[#E05A2B]/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[38px]"
                  />
                  <Button
                    variant={modelsDirModified ? "primary" : "secondary"}
                    size="sm"
                    loading={applyModelsDirMutation.isPending}
                    disabled={modelsDirDraft.trim().length === 0 || saveStoragePathsMutation.isPending}
                    onClick={handleApplyModelsFolder}
                    leftIcon={<HardDrive className="h-3.5 w-3.5" aria-hidden="true" />}
                    className="w-full shrink-0 rounded-xl sm:w-auto"
                  >
                    Apply Folder
                  </Button>
                </div>
              </div>

              <div className="min-w-0 space-y-1.5">
                <label
                  htmlFor="model-manager-projects-root"
                  className="block text-xs font-medium text-[#D4D9E5]"
                >
                  Projects Root Dir
                </label>
                <input
                  id="model-manager-projects-root"
                  type="text"
                  value={projectsRootDraft}
                  onChange={(event) => {
                    setProjectsRootDraft(event.target.value);
                    setPathsDirty(true);
                    setPathsNotice(null);
                  }}
                  placeholder="D:\RigSlateProjects"
                  className="font-mono-tabular min-h-[44px] w-full min-w-0 rounded-xl border border-white/[0.09] bg-[#0B0C10] px-3.5 text-xs text-[#F2F4F8] placeholder:text-[#7E869A] transition-colors hover:border-white/[0.16] focus-visible:border-[#E05A2B]/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[38px]"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-0.5">
              <p className="text-[11px] text-[#A3AAB9]">
                Move your model library to a secondary SSD or NVMe (for example{" "}
                <code className="font-mono-tabular text-[#D4D9E5]">D:\RigSlateModels</code>) to
                free OS drive space and refresh live disk availability immediately.
              </p>
              <div className="flex flex-wrap items-center gap-2">
                {pathsDirty && (
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => {
                      setModelsDirDraft(resolvedModelsDir);
                      setProjectsRootDraft(resolvedProjectsRoot);
                      setPathsDirty(false);
                      setPathsNotice(null);
                    }}
                    className="rounded-xl text-[#A3AAB9] enabled:hover:bg-white/[0.06] enabled:hover:text-[#F2F4F8]"
                  >
                    Reset
                  </Button>
                )}
                <Button
                  type="submit"
                  variant="secondary"
                  size="sm"
                  loading={saveStoragePathsMutation.isPending}
                  disabled={!pathsDirty}
                  className="rounded-xl border-white/[0.10] bg-white/[0.05] text-[#F2F4F8] enabled:hover:border-white/[0.18] enabled:hover:bg-white/[0.09]"
                >
                  Save Storage Paths
                </Button>
              </div>
            </div>
          </form>
        </div>

        {/* Hardware Tier Starter Packs Surface */}
        <div className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#12141A]">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-5 py-4">
            <div className="min-w-0">
              <h2 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#F2F4F8]">
                Hardware Tier Starter Packs
              </h2>
              <p className="mt-0.5 text-xs text-[#A3AAB9]">
                Pre-sized base weight bundles with exact download sizes shown before transfer
              </p>
            </div>
            <span className="font-mono-tabular text-xs text-[#A3AAB9]">
              {starterPacks.length || 4} tiers
            </span>
          </div>

          <div className="space-y-4 p-5">
            {/* Camera Preset Bulk Pack Strip */}
            <div className="flex flex-col gap-3 rounded-xl border border-white/[0.07] bg-[#0B0C10] px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2.5">
                  <span
                    className={`h-2 w-2 shrink-0 rounded-full ${
                      cameraLoraSummary.allReady ? "bg-[#3FB97C]" : "bg-[#E2A93B]"
                    }`}
                    aria-hidden="true"
                  />
                  <span className="text-xs font-semibold text-[#F2F4F8]">
                    Camera Motion LoRA Pack
                  </span>
                  <span className="font-mono-tabular text-[11px] text-[#A3AAB9]">
                    {cameraLoraSummary.installedCount} / {cameraLoraSummary.totalCount || 24} cached
                  </span>
                </div>
                <p className="mt-1 font-mono-tabular text-[11px] text-[#A3AAB9]">
                  {cameraLoraSummary.allReady
                    ? `All ${cameraLoraSummary.totalCount} camera preset LoRAs are verified locally (${formatBytes(
                        cameraLoraSummary.totalBytes,
                      )}).`
                    : `${formatBytes(cameraLoraSummary.remainingBytes)} remaining across uninstalled camera presets.`}
                </p>
              </div>

              <Button
                variant="secondary"
                size="sm"
                loading={downloadingAllCameraLoras}
                disabled={cameraLoraSummary.allReady || cameraLoraSummary.missingIds.length === 0}
                onClick={() => {
                  void handleDownloadAllCameraPresets();
                }}
                leftIcon={
                  cameraLoraSummary.allReady ? (
                    <CheckCircle2 className="h-3.5 w-3.5 text-[#3FB97C]" aria-hidden="true" />
                  ) : (
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  )
                }
                className="w-full shrink-0 rounded-xl border-white/[0.10] bg-[#171A22] text-[#F2F4F8] enabled:hover:border-white/[0.18] enabled:hover:bg-[#1E222D] sm:w-auto"
              >
                {cameraLoraSummary.allReady
                  ? "All 24 Camera Presets Installed"
                  : "Download All 24 Camera Presets"}
              </Button>
            </div>

            {starterPacksQuery.isLoading ? (
              <EmptyState
                loading
                compact
                title="Loading starter packs"
                description="Calculating hardware tier weight budgets and local cache state."
                className="rounded-xl border-white/[0.07] bg-[#171A22]"
              />
            ) : starterPacks.length === 0 ? (
              <EmptyState
                icon={<Package className="h-5 w-5" />}
                compact
                title="No starter packs registered"
                description="Refresh the model catalog to load hardware tier packs."
                actionLabel="Refresh Catalog"
                onAction={handleRefreshAll}
                className="rounded-xl border-white/[0.07] bg-[#171A22]"
              />
            ) : (
              <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-4">
                {starterPacks.map((pack) => {
                  const isActiveTier = activeTierId === pack.tier_id;
                  const isDetectedTier = detectedTierId === pack.tier_id;
                  const isHighlightedTier = isActiveTier || isDetectedTier;

                  const liveInstalledCount = pack.model_ids.reduce((count, id) => {
                    const state = resolvedStateByModel.get(id);
                    return count + (state?.isInstalled ? 1 : 0);
                  }, 0);
                  const liveActiveDownloads = pack.model_ids.filter(
                    (id) => resolvedStateByModel.get(id)?.isActiveTransfer === true,
                  ).length;
                  const effectiveInstalledCount =
                    models.length > 0 ? liveInstalledCount : pack.installed_count;
                  const effectiveReady =
                    models.length > 0
                      ? pack.model_ids.length > 0 &&
                        effectiveInstalledCount === pack.model_ids.length
                      : pack.ready;
                  const liveRemainingBytes =
                    models.length > 0
                      ? pack.model_ids.reduce((sum, id) => {
                          const state = resolvedStateByModel.get(id);
                          const model = modelsById.get(id);
                          if (state?.isInstalled || !model) {
                            return sum;
                          }
                          return sum + model.size_bytes;
                        }, 0)
                      : pack.remaining_download_bytes;

                  const liveTransferredBytes =
                    models.length > 0
                      ? pack.model_ids.reduce((sum, id) => {
                          const state = resolvedStateByModel.get(id);
                          const model = modelsById.get(id);
                          if (state?.isInstalled) {
                            return sum + (model?.size_bytes ?? state.bytesTotal);
                          }
                          if (state && (state.isActiveTransfer || state.isPartial)) {
                            const limit = model?.size_bytes ?? state.bytesTotal;
                            return sum + Math.min(state.bytesDone, limit);
                          }
                          return sum;
                        }, 0)
                      : pack.installed_size_bytes;

                  const packTotalBytes =
                    pack.total_size_bytes > 0
                      ? pack.total_size_bytes
                      : pack.model_ids.reduce(
                          (sum, id) => sum + (modelsById.get(id)?.size_bytes ?? 0),
                          0,
                        );

                  const packProgressPct = effectiveReady
                    ? 100
                    : packTotalBytes > 0
                      ? Math.min(100, Math.round((liveTransferredBytes / packTotalBytes) * 100))
                      : pack.model_ids.length > 0
                        ? Math.round((effectiveInstalledCount / pack.model_ids.length) * 100)
                        : 0;

                  const isBusy =
                    activePackDownloadTier === pack.tier_id || liveActiveDownloads > 0;

                  return (
                    <article
                      key={pack.tier_id}
                      className={[
                        "relative flex min-w-0 flex-col justify-between gap-4 overflow-hidden rounded-2xl border bg-[#171A22] p-4 transition-colors",
                        isActiveTier
                          ? "border-[#E05A2B]/40"
                          : "border-white/[0.08] hover:border-white/[0.14]",
                      ].join(" ")}
                    >
                      {isHighlightedTier && (
                        <div
                          aria-hidden="true"
                          className={[
                            "pointer-events-none absolute inset-x-0 top-0 h-[2px]",
                            isActiveTier
                              ? "bg-gradient-to-r from-[#E05A2B] via-[#E05A2B] to-[#E05A2B]/35"
                              : "bg-[#E05A2B]/55",
                          ].join(" ")}
                        />
                      )}

                      <div className="space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span
                            className={[
                              "font-mono-tabular text-[11px] font-semibold uppercase tracking-[0.06em]",
                              isActiveTier ? "text-[#F59B7A]" : "text-[#A3AAB9]",
                            ].join(" ")}
                          >
                            {TIER_SHORT_LABELS[pack.tier_id]}
                          </span>
                          {isDetectedTier ? (
                            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#6FD9A1]">
                              <span
                                className="h-1.5 w-1.5 rounded-full bg-[#3FB97C]"
                                aria-hidden="true"
                              />
                              Recommended
                            </span>
                          ) : isActiveTier ? (
                            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#F59B7A]">
                              <span
                                className="h-1.5 w-1.5 rounded-full bg-[#E05A2B]"
                                aria-hidden="true"
                              />
                              Active
                            </span>
                          ) : null}
                        </div>

                        <div className="space-y-1">
                          <h3 className="text-[13px] font-semibold leading-snug text-[#F2F4F8]">
                            {pack.name}
                          </h3>
                          <p className="text-[11px] leading-relaxed text-[#A3AAB9]">
                            {pack.description}
                          </p>
                        </div>

                        {/* Clean Tabular File & GB Metadata */}
                        <div className="grid grid-cols-2 gap-3 border-y border-white/[0.06] py-2.5 font-mono-tabular">
                          <div>
                            <span className="block text-[10px] uppercase tracking-[0.06em] text-[#8E96AA]">
                              Pack Size
                            </span>
                            <span className="mt-0.5 block text-xs font-semibold text-[#F2F4F8]">
                              {pack.total_size_gb.toFixed(2)} GB
                            </span>
                          </div>
                          <div>
                            <span className="block text-[10px] uppercase tracking-[0.06em] text-[#8E96AA]">
                              Rec. Free
                            </span>
                            <span className="mt-0.5 block text-xs font-semibold text-[#F2F4F8]">
                              {pack.recommended_free_disk_gb} GB
                            </span>
                          </div>
                        </div>

                        {/* Crisp Download Progress Rail */}
                        <div className="space-y-1.5">
                          <div className="flex items-center justify-between gap-2 font-mono-tabular text-[11px] text-[#A3AAB9]">
                            <span>
                              {effectiveInstalledCount} / {pack.model_ids.length} files cached
                            </span>
                            <span>
                              {effectiveReady
                                ? "Ready"
                                : liveRemainingBytes > 0
                                  ? `${formatBytes(liveRemainingBytes)} left`
                                  : `${packProgressPct}%`}
                            </span>
                          </div>
                          <div
                            aria-hidden="true"
                            className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.07]"
                          >
                            <div
                              className={[
                                "h-full rounded-full transition-all duration-300",
                                effectiveReady
                                  ? "bg-[#3FB97C]"
                                  : liveActiveDownloads > 0 || isActiveTier
                                    ? "bg-[#E05A2B]"
                                    : "bg-white/35",
                              ].join(" ")}
                              style={{ width: `${packProgressPct}%` }}
                            />
                          </div>
                        </div>
                      </div>

                      <Button
                        variant={isActiveTier && !effectiveReady ? "primary" : "secondary"}
                        size="sm"
                        fullWidth
                        loading={isBusy}
                        disabled={effectiveReady}
                        onClick={() => {
                          void handleDownloadStarterPack(pack);
                        }}
                        leftIcon={
                          effectiveReady ? (
                            <CheckCircle2 className="h-3.5 w-3.5 text-[#3FB97C]" aria-hidden="true" />
                          ) : (
                            <Download className="h-3.5 w-3.5" aria-hidden="true" />
                          )
                        }
                        className={[
                          "rounded-xl",
                          isActiveTier && !effectiveReady
                            ? "shadow-sm shadow-[#E05A2B]/25"
                            : "border-white/[0.09] bg-white/[0.05] text-[#E5E8F0] enabled:hover:border-white/[0.16] enabled:hover:bg-white/[0.09]",
                        ].join(" ")}
                      >
                        {effectiveReady
                          ? "Starter Pack Installed"
                          : liveActiveDownloads > 0
                            ? `Downloading (${liveActiveDownloads})...`
                            : "Download Starter Pack"}
                      </Button>
                    </article>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Filterable Model Registry Surface */}
        <div className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#12141A]">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-5 py-4">
            <div className="min-w-0">
              <h2 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#F2F4F8]">
                Model Registry
              </h2>
              <p className="mt-0.5 text-xs text-[#A3AAB9]">
                Verify SHA-256 integrity, monitor active transfers, or remove unused local weights
              </p>
            </div>
            <span className="font-mono-tabular text-xs text-[#A3AAB9]">
              {filteredModels.length} / {models.length} models
            </span>
          </div>

          {/* Search & Kind Filter Tabs */}
          <div className="border-b border-white/[0.06] bg-[#0E1016] px-5 py-3.5">
            <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
              <div
                role="tablist"
                aria-label="Filter models by kind"
                className="inline-flex flex-wrap items-center gap-1 rounded-xl border border-white/[0.07] bg-[#0B0C10] p-1"
              >
                {FILTER_TABS.map((tab) => {
                  const selected = activeFilter === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      role="tab"
                      aria-selected={selected}
                      onClick={() => setActiveFilter(tab.id)}
                      className={[
                        "inline-flex min-h-[44px] items-center gap-1.5 rounded-lg px-3 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[32px]",
                        selected
                          ? "bg-[#1A1E28] text-[#F2F4F8] ring-1 ring-white/[0.10]"
                          : "text-[#A3AAB9] hover:text-[#F2F4F8]",
                      ].join(" ")}
                    >
                      <span>{tab.label}</span>
                      <span
                        className={[
                          "font-mono-tabular text-[11px]",
                          selected ? "text-[#F59B7A]" : "text-[#8E96AA]",
                        ].join(" ")}
                      >
                        {filterCounts[tab.id]}
                      </span>
                    </button>
                  );
                })}
              </div>

              <div className="relative w-full min-w-0 lg:w-72">
                <Search
                  className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#8E96AA]"
                  aria-hidden="true"
                />
                <input
                  type="search"
                  value={searchQuery}
                  onChange={(event) => setSearchQuery(event.target.value)}
                  aria-label="Search models by name, filename, or license"
                  placeholder="Search name, .safetensors, .gguf..."
                  className="min-h-[44px] w-full min-w-0 rounded-xl border border-white/[0.08] bg-[#0B0C10] pl-9 pr-8 text-xs text-[#F2F4F8] placeholder:text-[#7E869A] transition-colors hover:border-white/[0.15] focus-visible:border-[#E05A2B]/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[36px]"
                />
                {searchQuery.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setSearchQuery("")}
                    aria-label="Clear search"
                    className="absolute right-1.5 top-1/2 inline-flex min-h-[36px] min-w-[36px] -translate-y-1/2 items-center justify-center rounded-lg text-[#A3AAB9] hover:text-[#F2F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] sm:min-h-[26px] sm:min-w-[26px]"
                  >
                    <X className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
          </div>

          {/* Low-Noise Hairline Model Registry Rows */}
          {modelsQuery.isLoading ? (
            <div className="p-5">
              <EmptyState
                loading
                title="Loading model registry"
                description="Reading local weight inventory and verified SHA-256 metadata."
                className="rounded-xl border-white/[0.07] bg-[#171A22]"
              />
            </div>
          ) : filteredModels.length === 0 ? (
            <div className="p-5">
              <EmptyState
                icon={<Search className="h-5 w-5" />}
                title="No matching models"
                description="Adjust your search query or switch category tabs to view all registered weights."
                actionLabel="Clear Filters"
                actionVariant="secondary"
                onAction={() => {
                  setSearchQuery("");
                  setActiveFilter("all");
                }}
                className="rounded-xl border-white/[0.07] bg-[#171A22]"
              />
            </div>
          ) : (
            <div>
              {/* Desktop Column Header */}
              <div
                className="hidden border-b border-white/[0.06] px-5 py-2.5 text-[10px] font-medium uppercase tracking-[0.08em] text-[#8E96AA] lg:grid lg:grid-cols-[minmax(0,2.25fr)_minmax(0,0.75fr)_minmax(0,0.65fr)_minmax(0,0.75fr)_minmax(0,1.25fr)_minmax(0,1.5fr)] lg:items-center lg:gap-4"
                aria-hidden="true"
              >
                <span>Model & Artifact</span>
                <span>Kind</span>
                <span>Size</span>
                <span>License</span>
                <span>Status</span>
                <span className="text-right">Actions</span>
              </div>

              <ul className="divide-y divide-white/[0.05]" aria-label="Registered models">
                {filteredModels.map((model) => {
                  const state =
                    resolvedStateByModel.get(model.model_id) ??
                    resolveModelState(model, downloadProgressByModel[model.model_id]);
                  const kindMeta = getKindMeta(model.kind);
                  const isProtectedStarter = protectedStarterModelIds.has(model.model_id);
                  const isDownloadPending = Boolean(pendingDownloadIds[model.model_id]);
                  const isVerifyPending = Boolean(pendingVerifyIds[model.model_id]);
                  const isDeletePending = Boolean(pendingDeleteIds[model.model_id]);
                  const verifyResult = verifiedByModel[model.model_id];
                  const isConfirmingDelete = confirmDeleteId === model.model_id;

                  return (
                    <li
                      key={model.model_id}
                      className="grid grid-cols-1 gap-3 px-5 py-3.5 transition-colors hover:bg-white/[0.02] lg:grid-cols-[minmax(0,2.25fr)_minmax(0,0.75fr)_minmax(0,0.65fr)_minmax(0,0.75fr)_minmax(0,1.25fr)_minmax(0,1.5fr)] lg:items-center lg:gap-4"
                    >
                      {/* Model Name & Artifact Filename */}
                      <div className="min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="break-words text-[13px] font-medium text-[#F2F4F8]">
                            {model.name}
                          </span>
                          {isProtectedStarter && (
                            <span
                              title="Included in active tier starter pack and protected from Delete Unused Models"
                              className="inline-flex items-center gap-1 rounded-full border border-[#3FB97C]/30 bg-[#3FB97C]/10 px-2 py-0.5 text-[10px] font-medium text-[#6FD9A1]"
                            >
                              <ShieldCheck className="h-3 w-3 shrink-0" aria-hidden="true" />
                              <span>Starter Protected</span>
                            </span>
                          )}
                        </div>
                        <p className="font-mono-tabular break-all text-[11px] text-[#A3AAB9]">
                          {model.filename}
                        </p>
                        <p className="font-mono-tabular truncate text-[10px] text-[#8E96AA]">
                          {model.repo_id}
                        </p>

                        {verifyResult && (
                          <p
                            className={[
                              "font-mono-tabular flex items-center gap-1.5 text-[11px]",
                              verifyResult.verified ? "text-[#6FD9A1]" : "text-[#F799A4]",
                            ].join(" ")}
                          >
                            {verifyResult.verified ? (
                              <ShieldCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                            ) : (
                              <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                            )}
                            <span className="truncate">
                              {verifyResult.verified
                                ? `SHA-256 verified: ${verifyResult.sha256.slice(0, 16)}`
                                : "SHA-256 mismatch detected"}
                            </span>
                          </p>
                        )}

                        {model.error_message && (
                          <p className="flex items-start gap-1.5 text-[11px] text-[#F799A4]">
                            <AlertTriangle
                              className="mt-0.5 h-3.5 w-3.5 shrink-0"
                              aria-hidden="true"
                            />
                            <span className="break-words">{model.error_message}</span>
                          </p>
                        )}
                      </div>

                      {/* Kind & Minimum VRAM */}
                      <div className="flex flex-wrap items-center justify-between gap-2 lg:block">
                        <span className="text-[11px] text-[#8E96AA] lg:hidden">Kind</span>
                        <div className="flex items-center gap-1.5 text-xs text-[#C7CCD9]">
                          <span
                            className="h-1.5 w-1.5 shrink-0 rounded-full"
                            style={{ backgroundColor: kindMeta.barColor }}
                            aria-hidden="true"
                          />
                          <span>{kindMeta.shortLabel}</span>
                        </div>
                        <span className="font-mono-tabular hidden text-[10px] text-[#8E96AA] lg:mt-0.5 lg:block">
                          Min {model.min_vram_gb} GB VRAM
                        </span>
                      </div>

                      {/* Exact Size */}
                      <div className="flex flex-wrap items-center justify-between gap-2 lg:block">
                        <span className="text-[11px] text-[#8E96AA] lg:hidden">Size</span>
                        <span className="font-mono-tabular text-xs font-medium text-[#E5E8F0]">
                          {formatBytes(model.size_bytes)}
                        </span>
                      </div>

                      {/* Upstream License */}
                      <div className="flex flex-wrap items-center justify-between gap-2 lg:block">
                        <span className="text-[11px] text-[#8E96AA] lg:hidden">License</span>
                        <span className="text-xs text-[#A3AAB9]">
                          {formatLicenseLabel(model.license)}
                        </span>
                      </div>

                      {/* Readiness Dot & Live Transfer Progress */}
                      <div className="min-w-0 space-y-1.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="inline-flex items-center gap-2 text-xs font-medium">
                            <span
                              className={`h-2 w-2 shrink-0 rounded-full ${STATUS_DOT_CLASSES[state.badgeTone]}`}
                              aria-hidden="true"
                            />
                            <span className={STATUS_TEXT_CLASSES[state.badgeTone]}>
                              {state.badgeLabel}
                            </span>
                          </span>
                          {state.isActiveTransfer && state.transferPhase === "downloading" && (
                            <span className="font-mono-tabular text-[11px] font-medium text-[#F2F4F8]">
                              {formatSpeedMbps(state.speedBps)}
                            </span>
                          )}
                        </div>

                        {(state.isActiveTransfer || state.isPartial) && (
                          <div className="space-y-1">
                            <div
                              role="progressbar"
                              aria-label={`${model.name} download progress`}
                              aria-valuemin={0}
                              aria-valuemax={100}
                              aria-valuenow={state.percent}
                              className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]"
                            >
                              <div
                                className={[
                                  "h-full rounded-full transition-all duration-200",
                                  state.isPartial ? "bg-[#E2A93B]" : "bg-[#E05A2B]",
                                ].join(" ")}
                                style={{ width: `${state.percent}%` }}
                              />
                            </div>
                            <div className="font-mono-tabular flex flex-wrap items-center justify-between gap-1 text-[10px] text-[#A3AAB9]">
                              <span>
                                {formatBytes(state.bytesDone)} / {formatBytes(state.bytesTotal)}
                              </span>
                              <span>
                                {state.transferPhase === "verifying"
                                  ? "Verifying SHA-256"
                                  : `${state.percent}%`}
                              </span>
                            </div>
                          </div>
                        )}
                      </div>

                      {/* Sleek Inline Action Pills */}
                      <div className="flex flex-wrap items-center gap-1.5 lg:justify-end">
                        {!state.isInstalled && (
                          <Button
                            variant={state.isPartial ? "primary" : "secondary"}
                            size="sm"
                            loading={isDownloadPending || state.isActiveTransfer}
                            disabled={state.isActiveTransfer}
                            onClick={() => downloadSingleMutation.mutate(model.model_id)}
                            leftIcon={<Download className="h-3.5 w-3.5" aria-hidden="true" />}
                            className={[
                              "rounded-full px-3",
                              state.isPartial
                                ? ""
                                : "border-white/[0.10] bg-white/[0.05] text-[#F2F4F8] enabled:hover:border-white/[0.18] enabled:hover:bg-white/[0.10]",
                            ].join(" ")}
                          >
                            {state.isActiveTransfer
                              ? state.badgeLabel
                              : state.isPartial
                                ? "Resume"
                                : "Download"}
                          </Button>
                        )}

                        {(state.isInstalled || state.isCorrupted) && !isConfirmingDelete && (
                          <>
                            <Button
                              variant="secondary"
                              size="sm"
                              loading={isVerifyPending}
                              disabled={isDeletePending}
                              onClick={() => verifySingleMutation.mutate(model.model_id)}
                              leftIcon={<ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />}
                              className="rounded-full border-white/[0.10] bg-white/[0.05] px-3 text-[#E5E8F0] enabled:hover:border-white/[0.18] enabled:hover:bg-white/[0.10]"
                            >
                              Verify SHA-256
                            </Button>
                            <Button
                              variant="ghost"
                              size="sm"
                              disabled={isVerifyPending || isDeletePending}
                              onClick={() => setConfirmDeleteId(model.model_id)}
                              leftIcon={<Trash2 className="h-3.5 w-3.5" aria-hidden="true" />}
                              className="rounded-full px-2.5 text-[#F799A4] enabled:hover:bg-[#E04F5F]/15 enabled:hover:text-[#F799A4]"
                            >
                              Delete
                            </Button>
                          </>
                        )}

                        {isConfirmingDelete && (
                          <div className="flex flex-wrap items-center gap-1.5">
                            <Button
                              variant="danger"
                              size="sm"
                              loading={isDeletePending}
                              onClick={() => deleteSingleMutation.mutate(model.model_id)}
                              className="rounded-full px-3"
                            >
                              Confirm Delete
                            </Button>
                            <Button
                              variant="secondary"
                              size="sm"
                              disabled={isDeletePending}
                              onClick={() => setConfirmDeleteId(null)}
                              className="rounded-full border-white/[0.10] bg-white/[0.05] px-3 text-[#E5E8F0] enabled:hover:border-white/[0.18] enabled:hover:bg-white/[0.10]"
                            >
                              Cancel
                            </Button>
                          </div>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
