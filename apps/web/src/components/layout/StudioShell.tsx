import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Camera,
  CheckCircle2,
  Clapperboard,
  Download,
  Film,
  Image as ImageIcon,
  Loader2,
  Plus,
  Star,
  X,
} from "lucide-react";
import {
  type FormEvent,
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { deleteCustomPreset } from "../../api/advancedControlsClient";
import { uploadProjectAudio } from "../../api/audioClient";
import {
  RigSlateApiError,
  type TakeExportFormat,
  cancelTake,
  createProject,
  createShot,
  exportTake,
  freeEngineMemory,
  getEngineLogs,
  getQueue,
  getSystemStatus,
  listAssets,
  listPresets,
  listProjects,
  listShots,
  listTakes,
  renderShot,
  restartEngine,
  testEngineConnection,
  updateShot,
  updateSystemSettings,
  uploadAsset,
} from "../../api/client";
import {
  downloadModel,
  listModels,
  listStarterPacks,
} from "../../api/modelsClient";
import { deleteProjectAsset, extendTake } from "../../api/studioFeaturesClient";
import { useStudioShortcuts } from "../../hooks/useStudioShortcuts";
import { type CompareMode, useStudioStore } from "../../stores/studioStore";
import type {
  AspectRatio,
  Asset,
  CameraExtrinsicFrame,
  CameraPreset,
  FilmJobOut,
  FilmLengthPreset,
  HardwareTierId,
  PresetCategory,
  Project,
  RemoteEngineTestRequest,
  SettingsUpdate,
  Shot,
  ShotParams,
  StartFrameGenerateResponse,
  Take,
  VisualStyle,
} from "../../types/api";
import { PromptToFilmModal } from "../director/PromptToFilmModal";
import { ShotInspector } from "../inspector/ShotInspector";
import { ModelManagerView } from "../models/ModelManagerView";
import { SetupWizardModal } from "../models/SetupWizardModal";
import { CameraPresetBrowser } from "../presets/CameraPresetBrowser";
import { ImportPresetModal } from "../presets/ImportPresetModal";
import {
  ErrorRecoveryBanner,
  type RecoveryErrorInput,
} from "../queue/ErrorRecoveryBanner";
import { RenderQueueBar } from "../queue/RenderQueueBar";
import {
  StageViewport,
  type StageViewMode,
  type StageViewportHandle,
} from "../stage/StageViewport";
import type { NormalizedCropBox } from "../stage/StartFrameCropper";
import { StartFrameStudioModal } from "../stage/StartFrameStudioModal";
import { type RestoredTakeSettings, TakeBin } from "../stage/TakeBin";
import {
  WelcomeHero,
  type WelcomeHeroLaunchPayload,
} from "../stage/WelcomeHero";
import { RoughCutTimeline } from "../timeline/RoughCutTimeline";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { EmptyState } from "../ui/EmptyState";
import { StudioTopBar } from "./StudioTopBar";

const LazyCameraPath3DEditor = lazy(
  () => import("../stage/CameraPath3DEditor"),
);

type LeftPaneTab = "shots" | "presets";
type MobilePaneTab = "browser" | "stage" | "inspector";

interface UiErrorState {
  errorCode: string;
  message: string;
  primaryAction?: string;
  suggestedFallback?: Record<string, unknown> | null;
  diagnosticDetails?: string | Record<string, unknown>;
  sourceTakeId?: string;
}

interface InspectorDraft {
  prompt: string;
  negativePrompt: string;
  presetId: string;
  params: ShotParams;
}

interface PendingLoraRender {
  modelId: string;
  shotId: string | null;
}

interface PromptToFilmPrefill {
  prompt: string;
  visualStyle: VisualStyle;
  title: string;
  targetDurationSec?: FilmLengthPreset;
}

const ONBOARDING_DISMISSED_STORAGE_KEY = "rigslate.onboarding.dismissed.v03";
const MAX_SEED_VALUE = 2_147_483_647;

const VALID_VISUAL_STYLES: readonly VisualStyle[] = [
  "live_action_realism",
  "anime_2d",
  "cgi_3d",
  "cartoon_stylized",
  "custom_raw",
];

const DEFAULT_SHOT_PARAMS: ShotParams = {
  motion_intensity: 0.85,
  speed_curve: "ease_in_out",
  lens_mm: 35,
  duration_sec: 5,
  quality_mode: "fast_draft",
  aspect_ratio: "16:9",
  fps: 16,
  seed: null,
  engine_backend: "wan22_i2v",
  visual_style: "custom_raw",
  subtle_film_grain: false,
  enable_audio: false,
  audio_mode: "off",
  audio_prompt: "",
  audio_negative_prompt:
    "music, speech, static, buzzing, harsh noise, distortion, clipping, mismatched footsteps",
  audio_steps: 25,
  audio_cfg: 4.0,
  auto_extend_count: 0,
  upscale_2x: false,
  interpolate_fps: 0,
  crop_box: null,
  camera_trajectory: null,
  source_video_asset_id: null,
  character_ref_asset_ids: [],
  simulate_oom: false,
};

const TIER_LABELS: Record<HardwareTierId, string> = {
  tier_low_8g: "Low-VRAM 8 GB (480p)",
  tier_mid_12g: "Mid 12 GB (480p)",
  tier_std_16g: "Standard 16 GB (720p)",
  tier_pro_24g: "Pro 24 GB+ (720p+)",
};

const CATEGORY_LABEL_MAP: Record<PresetCategory, string> = {
  push_pull: "Push / Pull",
  dolly_track: "Dolly / Track",
  orbit_arc: "Orbit / Arc",
  crane_aerial: "Crane / Aerial",
  handheld_rig: "Handheld / Rig",
  stylized_lens: "Stylized / Lens",
};

function isActiveTakeStatus(status: Take["status"]): boolean {
  return (
    status === "queued" ||
    status === "preparing" ||
    status === "running" ||
    status === "postprocessing"
  );
}

function generateRandomSeed(): number {
  return Math.floor(Math.random() * (MAX_SEED_VALUE - 1)) + 1;
}

function normalizeError(error: unknown): UiErrorState {
  if (error instanceof RigSlateApiError) {
    return {
      errorCode: error.errorCode,
      message: error.message,
      primaryAction: error.primaryAction,
      suggestedFallback: error.suggestedFallback,
      diagnosticDetails: error.diagnosticDetail ?? {
        error_code: error.errorCode,
        status: error.status,
        message: error.message,
        suggested_fallback: error.suggestedFallback,
      },
    };
  }
  if (error instanceof Error) {
    return {
      errorCode: "REQUEST_FAILED",
      message: error.message,
      primaryAction: "Retry Operation",
      diagnosticDetails: error.stack ?? error.message,
    };
  }
  return {
    errorCode: "REQUEST_FAILED",
    message: "An unexpected studio error occurred.",
    primaryAction: "Dismiss",
  };
}

function buildDraftFromShot(
  shot: Shot | null,
  fallbackAspect: AspectRatio,
  fallbackFps: number,
): InspectorDraft {
  if (!shot) {
    return {
      prompt: "",
      negativePrompt: "",
      presetId: "dolly_push_in",
      params: {
        ...DEFAULT_SHOT_PARAMS,
        aspect_ratio: fallbackAspect,
        fps: fallbackFps,
      },
    };
  }
  return {
    prompt: shot.prompt,
    negativePrompt: shot.negative_prompt,
    presetId: shot.preset_id,
    params: { ...DEFAULT_SHOT_PARAMS, ...shot.params },
  };
}

function getPreviewDataUrl(rawData: string | undefined): string | null {
  if (!rawData) {
    return null;
  }
  if (rawData.startsWith("data:image/")) {
    return rawData;
  }
  return `data:image/jpeg;base64,${rawData}`;
}

function formatPrimaryActionForCode(errorCode: string): string {
  switch (errorCode) {
    case "CUDA_OOM":
      return "Retry at 480p (Low-VRAM Tier)";
    case "ENGINE_DISCONNECTED":
      return "Restart Local Engine";
    case "MODEL_MISSING":
      return "Download Now";
    case "NODE_MISSING":
      return "Copy Install Command";
    case "DISK_LOW":
      return "Open Storage Settings";
    case "CHECKSUM_MISMATCH":
      return "Retry Download";
    default:
      return "Retry Render";
  }
}

function buildDuplicateShotTitle(
  sourceTitle: string,
  existingShots: readonly Shot[],
): string {
  const existingTitles = new Set(existingShots.map((item) => item.title.toLowerCase()));
  const base = sourceTitle.replace(/\s+\(Copy(?:\s+\d+)?\)$/i, "").trim() || sourceTitle;
  let candidate = `${base} (Copy)`;
  let counter = 2;
  while (existingTitles.has(candidate.toLowerCase())) {
    candidate = `${base} (Copy ${counter})`;
    counter += 1;
  }
  return candidate;
}

function readOnboardingDismissed(): boolean {
  try {
    return window.localStorage.getItem(ONBOARDING_DISMISSED_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

function persistOnboardingDismissed(): void {
  try {
    window.localStorage.setItem(ONBOARDING_DISMISSED_STORAGE_KEY, "1");
  } catch {
    // Ignore storage quota or private-mode access errors.
  }
}

function deriveProjectNameFromPrompt(rawPrompt: string): string {
  const normalized = rawPrompt.trim().replace(/\s+/g, " ");
  if (normalized.length === 0) {
    return "First Local Film";
  }
  const words = normalized.split(" ").slice(0, 5).join(" ");
  const cleaned = words.replace(/[^a-zA-Z0-9\s-]/g, "").trim();
  if (cleaned.length < 2) {
    return "First Local Film";
  }
  return cleaned.slice(0, 48);
}

function triggerBrowserDownload(downloadUrl: string, suggestedFilename: string): void {
  const anchor = document.createElement("a");
  anchor.href = downloadUrl;
  anchor.download = suggestedFilename;
  anchor.rel = "noopener";
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
}

export function StudioShell() {
  const queryClient = useQueryClient();

  const activeWorkspaceTab = useStudioStore((s) => s.activeTab);
  const setActiveWorkspaceTab = useStudioStore((s) => s.setActiveTab);
  const selectedProjectId = useStudioStore((s) => s.activeProjectId);
  const setSelectedProjectId = useStudioStore((s) => s.setActiveProjectId);
  const selectedShotId = useStudioStore((s) => s.activeShotId);
  const setSelectedShotId = useStudioStore((s) => s.setActiveShotId);
  const selectedTakeId = useStudioStore((s) => s.activeTakeId);
  const setSelectedTakeId = useStudioStore((s) => s.setActiveTakeId);
  const selectedPresetCategory = useStudioStore((s) => s.selectedCategory);
  const setSelectedPresetCategory = useStudioStore((s) => s.setSelectedCategory);
  const leftPaneOpen = useStudioStore((s) => s.leftPaneOpen);
  const toggleLeftPane = useStudioStore((s) => s.toggleLeftPane);
  const rightPaneOpen = useStudioStore((s) => s.rightPaneOpen);
  const toggleRightPane = useStudioStore((s) => s.toggleRightPane);
  const wsConnected = useStudioStore((s) => s.wsConnected);
  const liveProgressByTake = useStudioStore((s) => s.liveProgressByTake);
  const livePreviewByTake = useStudioStore((s) => s.livePreviewByTake);
  const engineHealth = useStudioStore((s) => s.liveEngineHealth);
  const storeActiveError = useStudioStore((s) => s.activeError);
  const clearStoreError = useStudioStore((s) => s.clearError);
  const compareMode = useStudioStore((s) => s.compareMode);
  const setCompareMode = useStudioStore((s) => s.setCompareMode);
  const compareTakeBId = useStudioStore((s) => s.compareTakeBId);
  const setCompareTakeBId = useStudioStore((s) => s.setCompareTakeBId);
  const compareSplitPercent = useStudioStore((s) => s.compareSplitPercent);
  const setCompareSplitPercent = useStudioStore((s) => s.setCompareSplitPercent);
  const watchLiveEnabled = useStudioStore((s) => s.watchLiveEnabled);
  const setWatchLiveEnabled = useStudioStore((s) => s.setWatchLiveEnabled);
  const setupWizardOpen = useStudioStore((s) => s.setupWizardOpen);
  const setSetupWizardOpen = useStudioStore((s) => s.setSetupWizardOpen);
  const cropperOpen = useStudioStore((s) => s.cropperOpen);
  const setCropperOpen = useStudioStore((s) => s.setCropperOpen);
  const downloadProgressByModel = useStudioStore((s) => s.downloadProgressByModel);

  const [activeLeftTab, setActiveLeftTab] = useState<LeftPaneTab>("shots");
  const [mobilePane, setMobilePane] = useState<MobilePaneTab>("stage");
  const [showNewProjectForm, setShowNewProjectForm] = useState(false);
  const [showNewShotForm, setShowNewShotForm] = useState(false);
  const [newShotTitle, setNewShotTitle] = useState("");
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);
  const [hardwareNotice, setHardwareNotice] = useState<string | null>(null);
  const [stageNotice, setStageNotice] = useState<string | null>(null);
  const [stageMode, setStageMode] = useState<StageViewMode>("take");
  const [startFrameModalOpen, setStartFrameModalOpen] = useState(false);
  const [promptToFilmModalOpen, setPromptToFilmModalOpen] = useState(false);
  const [promptToFilmPrefill, setPromptToFilmPrefill] =
    useState<PromptToFilmPrefill | null>(null);
  const [launchingHeroFilm, setLaunchingHeroFilm] = useState(false);
  const [importPresetModalOpen, setImportPresetModalOpen] = useState(false);
  const [cameraEditorTarget, setCameraEditorTarget] = useState<
    "uni3c_3dcam" | "recammaster_v2v" | null
  >(null);
  const [seedLocked, setSeedLocked] = useState(false);
  const [wizardDismissed, setWizardDismissed] = useState<boolean>(() =>
    readOnboardingDismissed(),
  );
  const [apiError, setApiError] = useState<UiErrorState | null>(null);
  const [dismissedFailedTakeId, setDismissedFailedTakeId] = useState<string | null>(null);
  const [pendingLoraRender, setPendingLoraRender] = useState<PendingLoraRender | null>(null);
  const [draft, setDraft] = useState<InspectorDraft>(() =>
    buildDraftFromShot(null, "16:9", 16),
  );
  const [draftDirty, setDraftDirty] = useState(false);

  const stageRef = useRef<StageViewportHandle | null>(null);
  const lastSyncedShotKeyRef = useRef<string>("");
  const pendingStartFrameShotIdRef = useRef<string | null>(null);

  const systemStatusQuery = useQuery({
    queryKey: ["system-status"],
    queryFn: ({ signal }) => getSystemStatus(signal),
    refetchInterval: 15_000,
  });

  const presetsQuery = useQuery({
    queryKey: ["presets"],
    queryFn: ({ signal }) => listPresets(undefined, signal),
  });

  const projectsQuery = useQuery({
    queryKey: ["projects"],
    queryFn: ({ signal }) => listProjects(signal),
  });

  const engineLogsQuery = useQuery({
    queryKey: ["engine-logs"],
    queryFn: ({ signal }) => getEngineLogs(120, signal),
    enabled: diagnosticsOpen,
    retry: false,
  });

  const systemStatus = systemStatusQuery.data ?? null;

  const starterPacksQuery = useQuery({
    queryKey: ["models", "starter-packs"],
    queryFn: ({ signal }) => listStarterPacks(signal),
    enabled: Boolean(systemStatus),
    retry: false,
  });

  const projects = useMemo(() => projectsQuery.data ?? [], [projectsQuery.data]);
  const presets = useMemo(() => presetsQuery.data ?? [], [presetsQuery.data]);

  const effectiveProjectId = useMemo(() => {
    if (selectedProjectId && projects.some((project) => project.id === selectedProjectId)) {
      return selectedProjectId;
    }
    return projects[0]?.id ?? null;
  }, [projects, selectedProjectId]);

  const activeProject = useMemo(
    () => projects.find((project) => project.id === effectiveProjectId) ?? null,
    [projects, effectiveProjectId],
  );

  useEffect(() => {
    if (effectiveProjectId !== selectedProjectId) {
      setSelectedProjectId(effectiveProjectId);
    }
  }, [effectiveProjectId, selectedProjectId, setSelectedProjectId]);

  const shotsQuery = useQuery({
    queryKey: ["shots", effectiveProjectId],
    queryFn: ({ signal }) => listShots(effectiveProjectId ?? "", signal),
    enabled: Boolean(effectiveProjectId),
  });

  const assetsQuery = useQuery({
    queryKey: ["assets", effectiveProjectId],
    queryFn: ({ signal }) => listAssets(effectiveProjectId ?? "", undefined, signal),
    enabled: Boolean(effectiveProjectId),
  });

  const shots = useMemo(() => shotsQuery.data ?? [], [shotsQuery.data]);
  const assets = useMemo(() => assetsQuery.data ?? [], [assetsQuery.data]);
  const characterRefAssets = useMemo(
    () => assets.filter((asset) => asset.kind === "character_ref"),
    [assets],
  );
  const audioAssets = useMemo(
    () =>
      assets.filter(
        (asset) => asset.kind === "voiceover" || asset.kind === "music",
      ),
    [assets],
  );

  const effectiveShotId = useMemo(() => {
    if (selectedShotId && shots.some((shot) => shot.id === selectedShotId)) {
      return selectedShotId;
    }
    return shots[0]?.id ?? null;
  }, [shots, selectedShotId]);

  const activeShot = useMemo(
    () => shots.find((shot) => shot.id === effectiveShotId) ?? null,
    [shots, effectiveShotId],
  );

  useEffect(() => {
    if (effectiveShotId !== selectedShotId) {
      setSelectedShotId(effectiveShotId);
    }
  }, [effectiveShotId, selectedShotId, setSelectedShotId]);

  const takesQuery = useQuery({
    queryKey: ["takes", effectiveShotId],
    queryFn: ({ signal }) => listTakes(effectiveShotId ?? "", signal),
    enabled: Boolean(effectiveShotId),
  });

  const queueQuery = useQuery({
    queryKey: ["queue"],
    queryFn: ({ signal }) => getQueue(signal),
    refetchInterval: (query) => {
      const state = query.state.data;
      if (state?.active || (state?.pending && state.pending.length > 0)) {
        return 3_000;
      }
      return 12_000;
    },
  });

  const takes = useMemo(() => takesQuery.data ?? [], [takesQuery.data]);
  const queueState = queueQuery.data;

  const activePreset = useMemo(
    () => presets.find((preset) => preset.id === draft.presetId) ?? presets[0] ?? null,
    [presets, draft.presetId],
  );

  const needsPresetModelInfo =
    activePreset !== null && activePreset.readiness !== "ready";

  const presetModelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: ({ signal }) => listModels(undefined, signal),
    enabled: needsPresetModelInfo,
    retry: false,
  });

  const matchedPresetLoraModel = useMemo(() => {
    const loraModelId = activePreset?.lora.model_id;
    if (!loraModelId) {
      return null;
    }
    return (
      (presetModelsQuery.data ?? []).find((model) => model.model_id === loraModelId) ??
      null
    );
  }, [activePreset, presetModelsQuery.data]);

  const effectiveTakeId = useMemo(() => {
    if (selectedTakeId && takes.some((take) => take.id === selectedTakeId)) {
      return selectedTakeId;
    }
    if (activeShot?.hero_take_id && takes.some((take) => take.id === activeShot.hero_take_id)) {
      return activeShot.hero_take_id;
    }
    const latestCompleted = takes.find((take) => take.status === "completed");
    if (latestCompleted) {
      return latestCompleted.id;
    }
    return takes[0]?.id ?? null;
  }, [takes, selectedTakeId, activeShot]);

  const selectedTake = useMemo(
    () => takes.find((take) => take.id === effectiveTakeId) ?? null,
    [takes, effectiveTakeId],
  );

  useEffect(() => {
    if (effectiveTakeId !== selectedTakeId) {
      setSelectedTakeId(effectiveTakeId);
    }
  }, [effectiveTakeId, selectedTakeId, setSelectedTakeId]);

  useEffect(() => {
    const fallbackAspect = activeProject?.default_aspect_ratio ?? "16:9";
    const fallbackFps = activeProject?.default_fps ?? 16;
    const nextShotKey = activeShot
      ? `${activeShot.id}:${activeShot.updated_at}`
      : `none:${fallbackAspect}:${fallbackFps}`;
    if (lastSyncedShotKeyRef.current === nextShotKey) {
      return;
    }
    const previousShotId = lastSyncedShotKeyRef.current.split(":")[0];
    const nextShotId = activeShot?.id ?? "none";
    lastSyncedShotKeyRef.current = nextShotKey;
    setDraft(buildDraftFromShot(activeShot, fallbackAspect, fallbackFps));
    setDraftDirty(false);
    if (previousShotId !== nextShotId) {
      if (pendingStartFrameShotIdRef.current === nextShotId) {
        pendingStartFrameShotIdRef.current = null;
        setStageMode("start_frame");
      } else {
        setStageMode("take");
      }
      setSeedLocked(false);
      setDismissedFailedTakeId(null);
    }
  }, [activeShot, activeProject?.default_aspect_ratio, activeProject?.default_fps]);

  const createProjectMutation = useMutation({
    mutationFn: (name: string) =>
      createProject({
        name,
        default_aspect_ratio: "16:9",
        default_fps: 16,
      }),
    onSuccess: (created) => {
      setApiError(null);
      setShowNewProjectForm(false);
      queryClient.setQueryData<Project[]>(["projects"], (previous) => {
        if (!previous) {
          return [created];
        }
        if (previous.some((item) => item.id === created.id)) {
          return previous;
        }
        return [created, ...previous];
      });
      setSelectedProjectId(created.id);
      void queryClient.invalidateQueries({ queryKey: ["projects"] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const createShotMutation = useMutation({
    mutationFn: (payload: {
      projectId: string;
      title: string;
      presetId?: string;
      startFrameAssetId?: string | null;
      prompt?: string;
      negativePrompt?: string;
      params?: Partial<ShotParams>;
    }) =>
      createShot(payload.projectId, {
        title: payload.title,
        preset_id: payload.presetId ?? "dolly_push_in",
        start_frame_asset_id: payload.startFrameAssetId ?? null,
        prompt: payload.prompt ?? "",
        negative_prompt: payload.negativePrompt ?? "",
        params: {
          ...DEFAULT_SHOT_PARAMS,
          aspect_ratio: activeProject?.default_aspect_ratio ?? "16:9",
          fps: activeProject?.default_fps ?? 16,
          ...(payload.params ?? {}),
        },
      }),
    onSuccess: (created) => {
      setApiError(null);
      setNewShotTitle("");
      setShowNewShotForm(false);
      setSelectedShotId(created.id);
      void queryClient.invalidateQueries({ queryKey: ["shots", created.project_id] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const updateShotMutation = useMutation({
    mutationFn: (variables: {
      shotId: string;
      payload: Parameters<typeof updateShot>[1];
    }) => updateShot(variables.shotId, variables.payload),
    onSuccess: (updated) => {
      setApiError(null);
      setDraftDirty(false);
      void queryClient.invalidateQueries({ queryKey: ["shots", updated.project_id] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const updateCropMutation = useMutation({
    mutationFn: (variables: {
      shotId: string;
      params: ShotParams;
      closeAfter?: boolean;
    }) => updateShot(variables.shotId, { params: variables.params }),
    onSuccess: (updated, variables) => {
      setApiError(null);
      setDraftDirty(false);
      if (variables.closeAfter) {
        setCropperOpen(false);
      }
      setStageNotice(
        variables.params.crop_box
          ? "Start frame crop saved to shot."
          : "Start frame crop reset.",
      );
      void queryClient.invalidateQueries({ queryKey: ["shots", updated.project_id] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const uploadStartFrameMutation = useMutation({
    mutationFn: async (file: File) => {
      let targetProjectId = effectiveProjectId;
      if (!targetProjectId) {
        const createdProject = await createProject({
          name: "Untitled Reel",
          default_aspect_ratio: "16:9",
          default_fps: 16,
        });
        targetProjectId = createdProject.id;
        queryClient.setQueryData<Project[]>(["projects"], (previous) => {
          if (!previous) {
            return [createdProject];
          }
          if (previous.some((item) => item.id === createdProject.id)) {
            return previous;
          }
          return [createdProject, ...previous];
        });
        setSelectedProjectId(createdProject.id);
        void queryClient.invalidateQueries({ queryKey: ["projects"] });
      }

      const uploaded = await uploadAsset(targetProjectId, file, "start_frame");

      if (activeShot && activeShot.project_id === targetProjectId) {
        const nextStyle: VisualStyle =
          draft.params.visual_style ?? activeShot.params.visual_style ?? "custom_raw";
        const nextGrain =
          draft.params.subtle_film_grain ?? activeShot.params.subtle_film_grain ?? false;
        const styleChanged =
          nextStyle !== (activeShot.params.visual_style ?? "custom_raw") ||
          nextGrain !== (activeShot.params.subtle_film_grain ?? false);
        await updateShot(activeShot.id, {
          start_frame_asset_id: uploaded.id,
          ...(styleChanged
            ? {
                params: {
                  ...DEFAULT_SHOT_PARAMS,
                  ...activeShot.params,
                  ...draft.params,
                  visual_style: nextStyle,
                  subtle_film_grain: nextGrain,
                },
              }
            : {}),
        });
      } else {
        const nextIndex = shots.length + 1;
        const createdShot = await createShot(targetProjectId, {
          title: `Shot ${String(nextIndex).padStart(2, "0")}`,
          preset_id: draft.presetId || "dolly_push_in",
          start_frame_asset_id: uploaded.id,
          prompt: draft.prompt,
          negative_prompt: draft.negativePrompt,
          params: {
            ...DEFAULT_SHOT_PARAMS,
            ...draft.params,
          },
        });
        setSelectedShotId(createdShot.id);
      }

      return { targetProjectId, uploaded };
    },
    onSuccess: ({ targetProjectId }) => {
      setApiError(null);
      setCropperOpen(false);
      setCompareMode("off");
      setStageMode("start_frame");
      void queryClient.invalidateQueries({ queryKey: ["assets", targetProjectId] });
      void queryClient.invalidateQueries({ queryKey: ["shots", targetProjectId] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const uploadCharacterRefMutation = useMutation({
    mutationFn: async (file: File) => {
      if (!effectiveProjectId) {
        throw new Error(
          "Select or create a project before uploading a character reference.",
        );
      }
      return uploadAsset(effectiveProjectId, file, "character_ref");
    },
    onSuccess: (uploaded) => {
      void queryClient.invalidateQueries({
        queryKey: ["assets", uploaded.project_id],
      });
    },
  });

  const deleteCharacterRefMutation = useMutation({
    mutationFn: async (assetId: string) => {
      if (!effectiveProjectId) {
        throw new Error(
          "Select or create a project before deleting a character reference.",
        );
      }
      const targetProjectId = effectiveProjectId;
      await deleteProjectAsset(targetProjectId, assetId);
      return targetProjectId;
    },
    onSuccess: (targetProjectId) => {
      void queryClient.invalidateQueries({
        queryKey: ["assets", targetProjectId],
      });
      void queryClient.invalidateQueries({
        queryKey: ["shots", targetProjectId],
      });
    },
  });

  const uploadSourceVideoMutation = useMutation({
    mutationFn: async (file: File) => {
      if (!effectiveProjectId) {
        throw new Error(
          "Select or create a project before uploading a source video.",
        );
      }
      const uploaded = await uploadAsset(
        effectiveProjectId,
        file,
        "source_video",
      );
      return { projectId: effectiveProjectId, uploaded };
    },
    onSuccess: ({ projectId, uploaded }) => {
      setApiError(null);
      const nextParams: ShotParams = {
        ...(activeShot?.params ?? DEFAULT_SHOT_PARAMS),
        ...draft.params,
        source_video_asset_id: uploaded.id,
      };
      setDraft((prev) => ({
        ...prev,
        params: {
          ...prev.params,
          source_video_asset_id: uploaded.id,
        },
      }));
      setDraftDirty(true);

      if (activeShot) {
        updateShotMutation.mutate({
          shotId: activeShot.id,
          payload: {
            prompt: draft.prompt,
            negative_prompt: draft.negativePrompt,
            preset_id: draft.presetId,
            params: nextParams,
          },
        });
      }

      queryClient.setQueryData<Asset[]>(["assets", projectId], (previous) => {
        if (!previous) {
          return [uploaded];
        }
        if (previous.some((item) => item.id === uploaded.id)) {
          return previous;
        }
        return [...previous, uploaded];
      });
      void queryClient.invalidateQueries({ queryKey: ["assets", projectId] });
      void queryClient.invalidateQueries({ queryKey: ["shots", projectId] });
      const filename = uploaded.rel_path.split(/[\\/]/).pop() || "source video";
      setStageNotice(`Attached source video (${filename}) for Re-Camera.`);
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const uploadEndFrameMutation = useMutation({
    mutationFn: async (file: File) => {
      if (!effectiveProjectId || !activeShot) {
        throw new Error(
          "Select or create a shot before uploading an end frame.",
        );
      }
      const uploaded = await uploadAsset(
        effectiveProjectId,
        file,
        "start_frame",
      );
      const updatedShot = await updateShot(activeShot.id, {
        end_frame_asset_id: uploaded.id,
      });
      return { projectId: effectiveProjectId, uploaded, updatedShot };
    },
    onSuccess: ({ projectId, uploaded, updatedShot }) => {
      setApiError(null);
      queryClient.setQueryData<Asset[]>(["assets", projectId], (previous) => {
        if (!previous) {
          return [uploaded];
        }
        if (previous.some((item) => item.id === uploaded.id)) {
          return previous;
        }
        return [...previous, uploaded];
      });
      queryClient.setQueryData<Shot[]>(["shots", projectId], (previous) => {
        if (!previous) {
          return [updatedShot];
        }
        return previous.map((item) =>
          item.id === updatedShot.id ? updatedShot : item,
        );
      });
      void queryClient.invalidateQueries({ queryKey: ["assets", projectId] });
      void queryClient.invalidateQueries({ queryKey: ["shots", projectId] });
      setStageNotice("Attached End Frame B for FLF2V transition.");
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const clearEndFrameMutation = useMutation({
    mutationFn: async () => {
      if (!activeShot) {
        throw new Error("Select a shot before clearing its end frame.");
      }
      return updateShot(activeShot.id, { clear_end_frame: true });
    },
    onSuccess: (updatedShot) => {
      setApiError(null);
      queryClient.setQueryData<Shot[]>(
        ["shots", updatedShot.project_id],
        (previous) => {
          if (!previous) {
            return [updatedShot];
          }
          return previous.map((item) =>
            item.id === updatedShot.id ? updatedShot : item,
          );
        },
      );
      void queryClient.invalidateQueries({
        queryKey: ["shots", updatedShot.project_id],
      });
      setStageNotice("Cleared End Frame B from shot.");
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const uploadDialogueAudioMutation = useMutation({
    mutationFn: async (file: File) => {
      if (!effectiveProjectId) {
        throw new Error(
          "Select or create a project before uploading dialogue audio.",
        );
      }
      const uploaded = await uploadProjectAudio(
        effectiveProjectId,
        file,
        "voiceover",
      );
      return { projectId: effectiveProjectId, uploaded };
    },
    onSuccess: ({ projectId, uploaded }) => {
      setApiError(null);
      const nextParams: ShotParams = {
        ...(activeShot?.params ?? DEFAULT_SHOT_PARAMS),
        ...draft.params,
        dialogue_audio_asset_id: uploaded.id,
      };
      setDraft((prev) => ({
        ...prev,
        params: {
          ...prev.params,
          dialogue_audio_asset_id: uploaded.id,
        },
      }));
      setDraftDirty(true);

      if (activeShot) {
        updateShotMutation.mutate({
          shotId: activeShot.id,
          payload: {
            prompt: draft.prompt,
            negative_prompt: draft.negativePrompt,
            preset_id: draft.presetId,
            params: nextParams,
          },
        });
      }

      queryClient.setQueryData<Asset[]>(["assets", projectId], (previous) => {
        if (!previous) {
          return [uploaded];
        }
        if (previous.some((item) => item.id === uploaded.id)) {
          return previous;
        }
        return [...previous, uploaded];
      });
      void queryClient.invalidateQueries({ queryKey: ["assets", projectId] });
      void queryClient.invalidateQueries({ queryKey: ["shots", projectId] });
      const filename =
        uploaded.rel_path.split(/[\\/]/).pop() || "dialogue audio";
      setStageNotice(`Attached dialogue track (${filename}) for lip-sync.`);
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const deleteCustomPresetMutation = useMutation({
    mutationFn: (preset: CameraPreset) => deleteCustomPreset(preset.id),
    onSuccess: (_data, deletedPreset) => {
      setApiError(null);
      void queryClient.invalidateQueries({ queryKey: ["presets"] });
      if (draft.presetId === deletedPreset.id) {
        const fallbackPresetId = "dolly_push_in";
        setDraft((prev) => ({
          ...prev,
          presetId: fallbackPresetId,
        }));
        setDraftDirty(true);
        if (activeShot) {
          updateShotMutation.mutate({
            shotId: activeShot.id,
            payload: {
              prompt: draft.prompt,
              negative_prompt: draft.negativePrompt,
              preset_id: fallbackPresetId,
              params: {
                ...activeShot.params,
                ...draft.params,
              },
            },
          });
        }
      }
      setStageNotice(`Deleted custom preset "${deletedPreset.name}".`);
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const renderShotMutation = useMutation({
    mutationFn: async (options?: {
      tierOverride?: HardwareTierId;
      paramsOverride?: ShotParams;
      seedOverride?: number | null;
      persistBeforeRender?: boolean;
    }) => {
      if (!activeShot) {
        throw new Error("Select or create a shot before starting a render.");
      }

      const baseParams: ShotParams = options?.paramsOverride ?? {
        ...activeShot.params,
        ...draft.params,
      };
      const resolvedSeed =
        options?.seedOverride !== undefined ? options.seedOverride : baseParams.seed;
      const resolvedParams: ShotParams = {
        ...baseParams,
        seed: resolvedSeed,
      };

      const shouldPersist =
        options?.persistBeforeRender ?? (draftDirty || !options?.paramsOverride);

      if (shouldPersist) {
        await updateShot(activeShot.id, {
          prompt: draft.prompt,
          negative_prompt: draft.negativePrompt,
          preset_id: draft.presetId,
          params: resolvedParams,
        });
      }

      return renderShot(activeShot.id, {
        seed: resolvedSeed,
        tier_override: options?.tierOverride ?? null,
        params_override: resolvedParams,
      });
    },
    onSuccess: (createdTake) => {
      setApiError(null);
      clearStoreError();
      setDismissedFailedTakeId(null);
      setDraftDirty(false);
      setCropperOpen(false);
      setSelectedTakeId(createdTake.id);
      setStageMode("take");
      setMobilePane("stage");
      void queryClient.invalidateQueries({ queryKey: ["takes", createdTake.shot_id] });
      void queryClient.invalidateQueries({ queryKey: ["queue"] });
      void queryClient.invalidateQueries({ queryKey: ["shots", createdTake.project_id] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const cancelTakeMutation = useMutation({
    mutationFn: (takeId: string) => cancelTake(takeId),
    onSuccess: (cancelled) => {
      setApiError(null);
      void queryClient.invalidateQueries({ queryKey: ["queue"] });
      void queryClient.invalidateQueries({ queryKey: ["takes", cancelled.shot_id] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const exportTakeMutation = useMutation({
    mutationFn: (variables: { takeId: string; format: TakeExportFormat }) =>
      exportTake(variables.takeId, variables.format),
    onSuccess: (result) => {
      setApiError(null);
      const filenameFromPath = result.rel_path.split(/[\\/]/).pop();
      const fallbackExt = result.format === "png_sequence" ? "zip" : "mp4";
      const filename =
        filenameFromPath && filenameFromPath.trim().length > 0
          ? filenameFromPath
          : `${result.take_id}.${fallbackExt}`;
      triggerBrowserDownload(result.download_url, filename);
      setStageNotice(
        result.format === "png_sequence"
          ? `Exported PNG sequence (${filename}).`
          : `Exported MP4 clip (${filename}).`,
      );
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const extendTakeMutation = useMutation({
    mutationFn: (take: Take) => extendTake(take.id, { auto_render: false }),
    onSuccess: (created) => {
      setApiError(null);
      pendingStartFrameShotIdRef.current = created.shot.id;
      void queryClient.invalidateQueries({
        queryKey: ["shots", created.shot.project_id],
      });
      void queryClient.invalidateQueries({
        queryKey: ["assets", created.shot.project_id],
      });
      void queryClient.invalidateQueries({
        queryKey: ["timeline", created.shot.project_id],
      });
      setCropperOpen(false);
      setCompareMode("off");
      setSelectedShotId(created.shot.id);
      setStageMode("start_frame");
      setStageNotice(
        "Extracted last frame and created linked continuation shot.",
      );
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const downloadLoraMutation = useMutation({
    mutationFn: (modelId: string) => downloadModel(modelId),
    onSuccess: (accepted, modelId) => {
      setApiError(null);
      void queryClient.invalidateQueries({ queryKey: ["models"] });
      void queryClient.invalidateQueries({ queryKey: ["presets"] });

      if (accepted.status === "completed") {
        setPendingLoraRender(null);
        if (activeShot && startFrameAsset && !renderShotMutation.isPending) {
          setStageNotice(`Camera LoRA ${modelId} ready. Queuing render take.`);
          renderShotMutation.mutate(undefined);
        } else {
          setStageNotice(
            `Camera LoRA ${modelId} installed. Upload a start frame to render.`,
          );
        }
        return;
      }

      setPendingLoraRender({ modelId, shotId: activeShot?.id ?? null });
      setStageNotice(
        activeShot && startFrameAsset
          ? `Downloading Camera LoRA (${modelId}). Render will start automatically once verified.`
          : `Downloading Camera LoRA (${modelId}). Upload a start frame to render when ready.`,
      );
    },
    onError: (error) => {
      setPendingLoraRender(null);
      setApiError(normalizeError(error));
    },
  });

  const updateTierOverrideMutation = useMutation({
    mutationFn: (tier: HardwareTierId | null) =>
      updateSystemSettings(
        tier
          ? { hardware_tier_override: tier }
          : { hardware_tier_override: null, clear_tier_override: true },
      ),
    onSuccess: (updatedStatus, tier) => {
      setApiError(null);
      queryClient.setQueryData(["system-status"], updatedStatus);
      setHardwareNotice(
        tier
          ? `Execution tier set to ${TIER_LABELS[tier]}.`
          : "Execution tier reset to automatic detection.",
      );
      void queryClient.invalidateQueries({ queryKey: ["system-status"] });
      void queryClient.invalidateQueries({ queryKey: ["presets"] });
      void queryClient.invalidateQueries({ queryKey: ["models"] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const flushVramMutation = useMutation({
    mutationFn: freeEngineMemory,
    onSuccess: () => {
      setApiError(null);
      setHardwareNotice("VRAM cache cleared.");
      void queryClient.invalidateQueries({ queryKey: ["system-status"] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const restartEngineMutation = useMutation({
    mutationFn: restartEngine,
    onSuccess: () => {
      setApiError(null);
      clearStoreError();
      setHardwareNotice("Local inference engine restarted.");
      void queryClient.invalidateQueries({ queryKey: ["system-status"] });
      void queryClient.invalidateQueries({ queryKey: ["queue"] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const testEngineConnectionMutation = useMutation({
    mutationFn: (payload: RemoteEngineTestRequest) =>
      testEngineConnection(payload),
  });

  const saveRemoteEngineMutation = useMutation({
    mutationFn: (payload: SettingsUpdate) => updateSystemSettings(payload),
    onSuccess: (updatedStatus) => {
      setApiError(null);
      clearStoreError();
      queryClient.setQueryData(["system-status"], updatedStatus);
      setHardwareNotice(
        updatedStatus.engine.allow_lan_engine
          ? `Connected to remote engine at ${updatedStatus.engine.url}.`
          : `Engine endpoint updated to ${updatedStatus.engine.url}.`,
      );
      void queryClient.invalidateQueries({ queryKey: ["system-status"] });
      void queryClient.invalidateQueries({ queryKey: ["models"] });
      void queryClient.invalidateQueries({ queryKey: ["presets"] });
    },
    onError: (error) => {
      setApiError(normalizeError(error));
    },
  });

  const assetById = useMemo(() => {
    const map = new Map<string, (typeof assets)[number]>();
    for (const asset of assets) {
      map.set(asset.id, asset);
    }
    return map;
  }, [assets]);

  const startFrameAsset = useMemo(() => {
    if (!activeShot?.start_frame_asset_id) {
      return null;
    }
    return assetById.get(activeShot.start_frame_asset_id) ?? null;
  }, [activeShot, assetById]);

  const endFrameAsset = useMemo(() => {
    if (!activeShot?.end_frame_asset_id) {
      return null;
    }
    return assetById.get(activeShot.end_frame_asset_id) ?? null;
  }, [activeShot, assetById]);

  const endFrameUrl = endFrameAsset?.media_url ?? null;

  const sourceVideoAsset = useMemo(() => {
    if (!draft.params.source_video_asset_id) {
      return null;
    }
    return assetById.get(draft.params.source_video_asset_id) ?? null;
  }, [assetById, draft.params.source_video_asset_id]);

  const hasRenderInput =
    draft.params.engine_backend === "recammaster_v2v"
      ? Boolean(sourceVideoAsset || draft.params.source_video_asset_id)
      : draft.params.engine_backend === "wan22_s2v"
        ? Boolean(startFrameAsset) &&
          Boolean(draft.params.dialogue_audio_asset_id)
        : Boolean(startFrameAsset);

  const completedTakes = useMemo(
    () => takes.filter((take) => take.status === "completed" && Boolean(take.media_url)),
    [takes],
  );

  const effectiveCompareTakeB = useMemo(() => {
    if (completedTakes.length < 2) {
      return null;
    }
    const primaryId =
      selectedTake && selectedTake.status === "completed" && selectedTake.media_url
        ? selectedTake.id
        : (completedTakes[0]?.id ?? null);
    if (compareTakeBId && compareTakeBId !== primaryId) {
      const explicit = completedTakes.find((take) => take.id === compareTakeBId);
      if (explicit) {
        return explicit;
      }
    }
    return completedTakes.find((take) => take.id !== primaryId) ?? null;
  }, [compareTakeBId, completedTakes, selectedTake]);

  const activeShotRunningTake = useMemo(() => {
    if (queueState?.active && queueState.active.shot_id === activeShot?.id) {
      return queueState.active;
    }
    return takes.find((take) => isActiveTakeStatus(take.status)) ?? null;
  }, [queueState, activeShot, takes]);

  const activeQueueTake = queueState?.active ?? activeShotRunningTake ?? null;
  const activeStageProgress = activeShotRunningTake
    ? liveProgressByTake[activeShotRunningTake.id]
    : undefined;
  const activeQueueProgress = activeQueueTake
    ? liveProgressByTake[activeQueueTake.id]
    : undefined;
  const activeStagePreviewUrl = activeShotRunningTake
    ? getPreviewDataUrl(livePreviewByTake[activeShotRunningTake.id])
    : null;

  // Automatically kick off queued render once a requested Camera LoRA finishes downloading.
  useEffect(() => {
    if (!pendingLoraRender) {
      return;
    }
    const progress = downloadProgressByModel[pendingLoraRender.modelId];
    if (!progress) {
      return;
    }
    if (progress.status === "completed") {
      const targetShotId = pendingLoraRender.shotId;
      setPendingLoraRender(null);
      void queryClient.invalidateQueries({ queryKey: ["models"] });
      void queryClient.invalidateQueries({ queryKey: ["presets"] });
      if (
        activeShot &&
        activeShot.id === targetShotId &&
        startFrameAsset &&
        !renderShotMutation.isPending
      ) {
        setStageNotice("Camera LoRA verified locally. Queued render take.");
        renderShotMutation.mutate(undefined);
      } else {
        setStageNotice("Camera LoRA verified locally.");
      }
    } else if (progress.status === "failed") {
      const failedModelId = pendingLoraRender.modelId;
      setPendingLoraRender(null);
      setApiError({
        errorCode: "MODEL_MISSING",
        message: `Camera LoRA download failed for ${failedModelId}.`,
        primaryAction: "Download Now",
        suggestedFallback: { model_id: failedModelId },
      });
    }
  }, [
    activeShot,
    downloadProgressByModel,
    pendingLoraRender,
    queryClient,
    renderShotMutation,
    startFrameAsset,
  ]);

  const isPendingPresetLoraDownloading = useMemo(() => {
    const loraModelId = activePreset?.lora.model_id;
    if (!loraModelId) {
      return false;
    }
    const wsProgress = downloadProgressByModel[loraModelId];
    if (
      wsProgress &&
      (wsProgress.status === "queued" ||
        wsProgress.status === "downloading" ||
        wsProgress.status === "verifying")
    ) {
      return true;
    }
    return pendingLoraRender?.modelId === loraModelId;
  }, [activePreset, downloadProgressByModel, pendingLoraRender]);

  const storeBannerError = useMemo<UiErrorState | null>(() => {
    if (!storeActiveError) {
      return null;
    }
    return {
      errorCode: storeActiveError.error_code,
      message: storeActiveError.message,
      primaryAction:
        storeActiveError.primary_action ||
        formatPrimaryActionForCode(storeActiveError.error_code),
      suggestedFallback: storeActiveError.suggested_fallback ?? null,
      diagnosticDetails: storeActiveError.diagnostic_detail ?? {
        error_code: storeActiveError.error_code,
        message: storeActiveError.message,
        suggested_fallback: storeActiveError.suggested_fallback,
      },
    };
  }, [storeActiveError]);

  const failedTakeBanner = useMemo<UiErrorState | null>(() => {
    const failedTake =
      selectedTake?.status === "failed"
        ? selectedTake
        : (takes.find((take) => take.status === "failed") ?? null);
    if (!failedTake || failedTake.id === dismissedFailedTakeId) {
      return null;
    }
    const code = failedTake.error_code ?? "RENDER_FAILED";
    return {
      errorCode: code,
      message:
        failedTake.error_message ??
        "Render failed before completion. Inspect diagnostic details and retry.",
      primaryAction: formatPrimaryActionForCode(code),
      suggestedFallback: failedTake.suggested_fallback,
      diagnosticDetails: {
        take_id: failedTake.id,
        shot_id: failedTake.shot_id,
        error_code: code,
        error_message: failedTake.error_message,
        tier_profile: failedTake.tier_profile,
        suggested_fallback: failedTake.suggested_fallback,
      },
      sourceTakeId: failedTake.id,
    };
  }, [selectedTake, takes, dismissedFailedTakeId]);

  const queryErrorBanner = useMemo<UiErrorState | null>(() => {
    const firstQueryError =
      systemStatusQuery.error ??
      projectsQuery.error ??
      presetsQuery.error ??
      shotsQuery.error ??
      takesQuery.error ??
      queueQuery.error;
    return firstQueryError ? normalizeError(firstQueryError) : null;
  }, [
    systemStatusQuery.error,
    projectsQuery.error,
    presetsQuery.error,
    shotsQuery.error,
    takesQuery.error,
    queueQuery.error,
  ]);

  const activeBannerError =
    apiError ?? storeBannerError ?? failedTakeBanner ?? queryErrorBanner;

  const recoveryBannerInput = useMemo<RecoveryErrorInput | null>(() => {
    if (!activeBannerError) {
      return null;
    }
    return {
      error_code: activeBannerError.errorCode,
      message: activeBannerError.message,
      primary_action: activeBannerError.primaryAction ?? null,
      suggested_fallback: activeBannerError.suggestedFallback ?? null,
      diagnostic_detail: activeBannerError.diagnosticDetails ?? null,
    };
  }, [activeBannerError]);

  const activeTierId: HardwareTierId =
    systemStatus?.hardware.active_tier ?? "tier_mid_12g";

  const activeTierStarterPack = useMemo(() => {
    const packs = starterPacksQuery.data;
    if (!packs || packs.length === 0 || !systemStatus) {
      return null;
    }
    return (
      packs.find((pack) => pack.tier_id === systemStatus.hardware.active_tier) ??
      null
    );
  }, [starterPacksQuery.data, systemStatus]);

  const needsStarterPackOnboarding = Boolean(
    activeTierStarterPack &&
      activeTierStarterPack.installed_count === 0 &&
      !activeTierStarterPack.ready,
  );

  const autoOpenSetupWizard = Boolean(
    systemStatus &&
      !wizardDismissed &&
      (!systemStatus.setup_completed || needsStarterPackOnboarding),
  );
  const isSetupWizardVisible = setupWizardOpen || autoOpenSetupWizard;
  const isFirstRunAutoPopup = autoOpenSetupWizard && !setupWizardOpen;

  const handleCloseSetupWizard = useCallback(() => {
    persistOnboardingDismissed();
    setWizardDismissed(true);
    setSetupWizardOpen(false);
  }, [setSetupWizardOpen]);

  const handleExplorePreview = useCallback(() => {
    persistOnboardingDismissed();
    setWizardDismissed(true);
    setSetupWizardOpen(false);
    setStageNotice(
      "Exploring in Preview Mode. Open Setup anytime to download local GPU weights.",
    );
  }, [setSetupWizardOpen]);

  const handlePlanAndDirectFromHero = useCallback(
    async (launchPayload: WelcomeHeroLaunchPayload) => {
      if (launchingHeroFilm) {
        return;
      }
      setApiError(null);
      setLaunchingHeroFilm(true);
      try {
        if (!effectiveProjectId) {
          const projectName =
            launchPayload.title.trim() ||
            deriveProjectNameFromPrompt(launchPayload.prompt);
          await createProjectMutation.mutateAsync(projectName);
        }

        setPromptToFilmPrefill({
          prompt: launchPayload.prompt,
          visualStyle: launchPayload.visualStyle,
          title: launchPayload.title,
          targetDurationSec: launchPayload.targetDurationSec,
        });
        setPromptToFilmModalOpen(true);
      } catch (error: unknown) {
        setApiError(normalizeError(error));
      } finally {
        setLaunchingHeroFilm(false);
      }
    },
    [createProjectMutation, effectiveProjectId, launchingHeroFilm],
  );

  const handleGenerateStartFrameFromHero = useCallback(async () => {
    if (launchingHeroFilm) {
      return;
    }
    setApiError(null);
    if (!effectiveProjectId) {
      setLaunchingHeroFilm(true);
      try {
        await createProjectMutation.mutateAsync("First Local Film");
      } catch (error: unknown) {
        setApiError(normalizeError(error));
        return;
      } finally {
        setLaunchingHeroFilm(false);
      }
    }
    setStartFrameModalOpen(true);
  }, [createProjectMutation, effectiveProjectId, launchingHeroFilm]);

  const handleSelectPreset = useCallback(
    (preset: CameraPreset) => {
      const nextParams: ShotParams = {
        ...(activeShot?.params ?? DEFAULT_SHOT_PARAMS),
        ...draft.params,
        motion_intensity: preset.lora.default_strength,
        speed_curve: preset.defaults.speed_curve,
        lens_mm: preset.defaults.lens_mm,
        duration_sec: preset.defaults.duration_sec,
      };

      setDraft((prev) => ({
        ...prev,
        presetId: preset.id,
        params: nextParams,
      }));
      setDraftDirty(true);

      if (activeShot) {
        updateShotMutation.mutate({
          shotId: activeShot.id,
          payload: {
            prompt: draft.prompt,
            negative_prompt: draft.negativePrompt,
            preset_id: preset.id,
            params: nextParams,
          },
        });
      }
    },
    [activeShot, draft, updateShotMutation],
  );

  const handleToggleHeroTake = useCallback(
    (take: Take) => {
      if (!activeShot || take.status !== "completed") {
        return;
      }
      const nextHeroId = activeShot.hero_take_id === take.id ? null : take.id;
      updateShotMutation.mutate({
        shotId: activeShot.id,
        payload: { hero_take_id: nextHeroId },
      });
    },
    [activeShot, updateShotMutation],
  );

  const handleCompareModeChange = useCallback(
    (nextMode: CompareMode) => {
      if (nextMode === "off") {
        setCompareMode("off");
        return;
      }
      if (completedTakes.length < 2) {
        return;
      }
      const primary =
        selectedTake && selectedTake.status === "completed" && selectedTake.media_url
          ? selectedTake
          : completedTakes[0];
      if (!primary) {
        return;
      }
      if (primary.id !== effectiveTakeId) {
        setSelectedTakeId(primary.id);
      }
      const existingB = completedTakes.find(
        (candidate) => candidate.id === compareTakeBId && candidate.id !== primary.id,
      );
      const nextB =
        existingB ?? completedTakes.find((candidate) => candidate.id !== primary.id);
      if (nextB) {
        setCompareTakeBId(nextB.id);
      }
      setCropperOpen(false);
      setStageMode("take");
      setCompareMode(nextMode);
    },
    [
      compareTakeBId,
      completedTakes,
      effectiveTakeId,
      selectedTake,
      setCompareMode,
      setCompareTakeBId,
      setCropperOpen,
      setSelectedTakeId,
    ],
  );

  const handleToggleCompareShortcut = useCallback(() => {
    if (compareMode !== "off") {
      setCompareMode("off");
      return;
    }
    handleCompareModeChange("wipe");
  }, [compareMode, handleCompareModeChange, setCompareMode]);

  const handleSelectTakeFromBin = useCallback(
    (take: Take) => {
      if (compareMode !== "off" && take.id === effectiveCompareTakeB?.id) {
        const alternateB = completedTakes.find((candidate) => candidate.id !== take.id);
        setCompareTakeBId(alternateB?.id ?? null);
      }
      setSelectedTakeId(take.id);
      setStageMode("take");
    },
    [
      compareMode,
      completedTakes,
      effectiveCompareTakeB?.id,
      setCompareTakeBId,
      setSelectedTakeId,
    ],
  );

  const handleSetCompareB = useCallback(
    (take: Take) => {
      if (take.status !== "completed" || !take.media_url || completedTakes.length < 2) {
        return;
      }
      if (
        !selectedTake ||
        selectedTake.status !== "completed" ||
        !selectedTake.media_url ||
        selectedTake.id === take.id
      ) {
        const primaryCandidate = completedTakes.find((item) => item.id !== take.id);
        if (primaryCandidate) {
          setSelectedTakeId(primaryCandidate.id);
        }
      }
      setCompareTakeBId(take.id);
      setCropperOpen(false);
      setStageMode("take");
      if (compareMode === "off") {
        setCompareMode("wipe");
      }
    },
    [
      compareMode,
      completedTakes,
      selectedTake,
      setCompareMode,
      setCompareTakeBId,
      setCropperOpen,
      setSelectedTakeId,
    ],
  );

  const handleRestoreTakeSettings = useCallback(
    (take: Take, settings: RestoredTakeSettings) => {
      const matchedPresetId =
        settings.presetId && presets.some((preset) => preset.id === settings.presetId)
          ? settings.presetId
          : draft.presetId;
      const nextPrompt = settings.prompt ?? draft.prompt;
      const resolvedAudioMode =
        settings.audioMode !== undefined && settings.audioMode !== null
          ? settings.audioMode
          : (draft.params.audio_mode ?? "off");
      const rawVisualStyle = take.resolved_params["visual_style"];
      const restoredVisualStyle: VisualStyle =
        typeof rawVisualStyle === "string" &&
        (VALID_VISUAL_STYLES as readonly string[]).includes(rawVisualStyle)
          ? (rawVisualStyle as VisualStyle)
          : (draft.params.visual_style ?? "custom_raw");
      const rawSubtleFilmGrain = take.resolved_params["subtle_film_grain"];
      const restoredSubtleFilmGrain: boolean =
        typeof rawSubtleFilmGrain === "boolean"
          ? rawSubtleFilmGrain
          : (draft.params.subtle_film_grain ?? false);
      const nextParams: ShotParams = {
        ...(activeShot?.params ?? DEFAULT_SHOT_PARAMS),
        ...draft.params,
        seed: settings.seed,
        motion_intensity: settings.motionIntensity ?? draft.params.motion_intensity,
        lens_mm: settings.lensMm ?? draft.params.lens_mm,
        speed_curve: settings.speedCurve ?? draft.params.speed_curve,
        quality_mode: settings.qualityMode ?? draft.params.quality_mode,
        duration_sec: settings.durationSec ?? draft.params.duration_sec,
        aspect_ratio: settings.aspectRatio ?? draft.params.aspect_ratio,
        visual_style: restoredVisualStyle,
        subtle_film_grain: restoredSubtleFilmGrain,
        audio_mode: resolvedAudioMode,
        enable_audio:
          settings.audioMode !== undefined && settings.audioMode !== null
            ? settings.audioMode !== "off"
            : draft.params.enable_audio,
        audio_prompt:
          settings.audioPrompt !== undefined && settings.audioPrompt !== null
            ? settings.audioPrompt
            : (draft.params.audio_prompt ?? ""),
        auto_extend_count:
          settings.autoExtendCount !== undefined && settings.autoExtendCount !== null
            ? settings.autoExtendCount
            : (draft.params.auto_extend_count ?? 0),
      };

      setDraft((prev) => ({
        ...prev,
        prompt: nextPrompt,
        presetId: matchedPresetId,
        params: nextParams,
      }));
      setDraftDirty(true);
      setStageNotice(`Restored inspector settings from Seed ${settings.seed}.`);

      if (activeShot) {
        updateShotMutation.mutate({
          shotId: activeShot.id,
          payload: {
            prompt: nextPrompt,
            negative_prompt: draft.negativePrompt,
            preset_id: matchedPresetId,
            params: nextParams,
          },
        });
      }
    },
    [activeShot, draft, presets, updateShotMutation],
  );

  const handleApplyCrop = useCallback(
    (cropBox: NormalizedCropBox) => {
      const nextParams: ShotParams = {
        ...(activeShot?.params ?? DEFAULT_SHOT_PARAMS),
        ...draft.params,
        crop_box: cropBox,
      };
      setDraft((prev) => ({ ...prev, params: nextParams }));
      if (activeShot) {
        updateCropMutation.mutate({
          shotId: activeShot.id,
          params: nextParams,
          closeAfter: true,
        });
      } else {
        setCropperOpen(false);
      }
    },
    [activeShot, draft.params, setCropperOpen, updateCropMutation],
  );

  const handleResetCrop = useCallback(() => {
    const nextParams: ShotParams = {
      ...(activeShot?.params ?? DEFAULT_SHOT_PARAMS),
      ...draft.params,
      crop_box: null,
    };
    setDraft((prev) => ({ ...prev, params: nextParams }));
    if (activeShot) {
      updateCropMutation.mutate({
        shotId: activeShot.id,
        params: nextParams,
        closeAfter: false,
      });
    }
  }, [activeShot, draft.params, updateCropMutation]);

  const handleApplyCameraTrajectory = useCallback(
    (
      extrinsics: CameraExtrinsicFrame[],
      targetBackend: "uni3c_3dcam" | "recammaster_v2v",
    ) => {
      const serializedTrajectory: Array<Record<string, unknown>> =
        extrinsics.map((frame) => ({ ...frame }));
      const nextParams: ShotParams = {
        ...(activeShot?.params ?? DEFAULT_SHOT_PARAMS),
        ...draft.params,
        camera_trajectory: serializedTrajectory,
        engine_backend: targetBackend,
      };

      setDraft((prev) => ({
        ...prev,
        params: nextParams,
      }));
      setDraftDirty(true);
      setCameraEditorTarget(null);

      if (activeShot) {
        updateShotMutation.mutate({
          shotId: activeShot.id,
          payload: {
            prompt: draft.prompt,
            negative_prompt: draft.negativePrompt,
            preset_id: draft.presetId,
            params: nextParams,
          },
        });
      }

      const backendLabel =
        targetBackend === "recammaster_v2v"
          ? "ReCamMaster Re-Camera"
          : "Uni3C 3D Camera Path";
      setStageNotice(
        `Applied ${serializedTrajectory.length}-frame 3D camera trajectory for ${backendLabel}.`,
      );
    },
    [activeShot, draft, updateShotMutation],
  );

  const handleUploadEndFrame = useCallback(
    (file: File) => {
      uploadEndFrameMutation.mutate(file);
    },
    [uploadEndFrameMutation],
  );

  const handleClearEndFrame = useCallback(() => {
    clearEndFrameMutation.mutate();
  }, [clearEndFrameMutation]);

  const handleUploadDialogueAudio = useCallback(
    (file: File) => {
      uploadDialogueAudioMutation.mutate(file);
    },
    [uploadDialogueAudioMutation],
  );

  const handleVoiceoverSynthesized = useCallback(
    (asset: Asset) => {
      const targetProjectId = effectiveProjectId ?? asset.project_id;
      if (!targetProjectId) {
        return;
      }
      queryClient.setQueryData<Asset[]>(
        ["assets", targetProjectId],
        (previous) => {
          if (!previous) {
            return [asset];
          }
          if (previous.some((item) => item.id === asset.id)) {
            return previous;
          }
          return [...previous, asset];
        },
      );
      void queryClient.invalidateQueries({
        queryKey: ["assets", targetProjectId],
      });
    },
    [effectiveProjectId, queryClient],
  );

  const handleRenderClick = useCallback(() => {
    if (!activeShot || !hasRenderInput || renderShotMutation.isPending) {
      return;
    }
    renderShotMutation.mutate(undefined);
  }, [activeShot, hasRenderInput, renderShotMutation]);

  const handleRerollAndRender = useCallback(() => {
    if (!activeShot || !hasRenderInput || renderShotMutation.isPending) {
      return;
    }
    const nextSeed = generateRandomSeed();
    const nextParams: ShotParams = {
      ...activeShot.params,
      ...draft.params,
      seed: nextSeed,
    };
    setDraft((prev) => ({ ...prev, params: nextParams }));
    setDraftDirty(true);
    renderShotMutation.mutate({
      seedOverride: nextSeed,
      paramsOverride: nextParams,
      persistBeforeRender: true,
    });
  }, [activeShot, draft.params, hasRenderInput, renderShotMutation]);

  const handleDuplicateShot = useCallback(() => {
    if (!activeShot || !effectiveProjectId || createShotMutation.isPending) {
      return;
    }
    const duplicateTitle = buildDuplicateShotTitle(activeShot.title, shots);
    createShotMutation.mutate(
      {
        projectId: effectiveProjectId,
        title: duplicateTitle,
        presetId: draft.presetId,
        startFrameAssetId: activeShot.start_frame_asset_id,
        prompt: draft.prompt,
        negativePrompt: draft.negativePrompt,
        params: {
          ...activeShot.params,
          ...draft.params,
        },
      },
      {
        onSuccess: (created) => {
          setStageNotice(`Duplicated shot as ${created.title}.`);
        },
      },
    );
  }, [activeShot, createShotMutation, draft, effectiveProjectId, shots]);

  const handleDownloadLoraAndRender = useCallback(() => {
    if (!activePreset) {
      return;
    }
    if (
      activePreset.readiness === "missing_base_model" ||
      !activePreset.lora.model_id
    ) {
      setActiveWorkspaceTab("models");
      setStageNotice(
        "Install the required base model Starter Pack in Models before rendering this preset.",
      );
      return;
    }
    downloadLoraMutation.mutate(activePreset.lora.model_id);
  }, [activePreset, downloadLoraMutation, setActiveWorkspaceTab]);

  const handleToggleSeedLock = useCallback(() => {
    setSeedLocked((locked) => {
      if (!locked && draft.params.seed === null) {
        const seedToLock = selectedTake?.seed ?? generateRandomSeed();
        setDraft((prev) => ({
          ...prev,
          params: { ...prev.params, seed: seedToLock },
        }));
        setDraftDirty(true);
      }
      return !locked;
    });
  }, [draft.params.seed, selectedTake?.seed]);

  const handleRandomizeSeed = useCallback(() => {
    const nextSeed = generateRandomSeed();
    setDraft((prev) => ({
      ...prev,
      params: { ...prev.params, seed: nextSeed },
    }));
    setDraftDirty(true);
  }, []);

  const handleRetryLowerTier = useCallback(
    (
      fallbackTier: HardwareTierId,
      suggestedFallback?: Record<string, unknown> | null,
    ) => {
      if (!activeShot) {
        return;
      }
      const suggestedDuration = suggestedFallback?.["duration_sec"];
      const resolvedDuration: ShotParams["duration_sec"] =
        suggestedDuration === 3 || suggestedDuration === 5
          ? suggestedDuration
          : draft.params.duration_sec;

      renderShotMutation.mutate({
        tierOverride: fallbackTier,
        paramsOverride: {
          ...activeShot.params,
          ...draft.params,
          duration_sec: resolvedDuration,
          quality_mode: "fast_draft",
          simulate_oom: false,
        },
        persistBeforeRender: false,
      });
    },
    [activeShot, draft.params, renderShotMutation],
  );

  const handleRetryModelDownload = useCallback(
    (modelId?: string) => {
      setApiError(null);
      clearStoreError();
      if (modelId) {
        void downloadModel(modelId)
          .then(() => {
            setStageNotice(`Retrying download for ${modelId}.`);
            void queryClient.invalidateQueries({ queryKey: ["models"] });
          })
          .catch((error: unknown) => {
            setApiError(normalizeError(error));
          });
      }
      setActiveWorkspaceTab("models");
    },
    [clearStoreError, queryClient, setActiveWorkspaceTab],
  );

  const handleFallbackErrorAction = useCallback(() => {
    if (activeBannerError?.sourceTakeId && activeShot && hasRenderInput) {
      renderShotMutation.mutate(undefined);
      return;
    }
    setApiError(null);
    clearStoreError();
    void queryClient.invalidateQueries();
  }, [
    activeBannerError,
    activeShot,
    clearStoreError,
    hasRenderInput,
    queryClient,
    renderShotMutation,
  ]);

  const handleDismissBanner = useCallback(() => {
    if (apiError) {
      setApiError(null);
      return;
    }
    if (storeActiveError) {
      clearStoreError();
      return;
    }
    if (failedTakeBanner?.sourceTakeId) {
      setDismissedFailedTakeId(failedTakeBanner.sourceTakeId);
    }
  }, [apiError, storeActiveError, clearStoreError, failedTakeBanner]);

  const startFrameModalActiveShot = useMemo<Shot | null>(() => {
    if (!activeShot) {
      return null;
    }
    return {
      ...activeShot,
      params: {
        ...DEFAULT_SHOT_PARAMS,
        ...activeShot.params,
        visual_style:
          draft.params.visual_style ??
          activeShot.params.visual_style ??
          "custom_raw",
        subtle_film_grain:
          draft.params.subtle_film_grain ??
          activeShot.params.subtle_film_grain ??
          false,
      },
    };
  }, [activeShot, draft.params.visual_style, draft.params.subtle_film_grain]);

  const handleStartFrameGenerated = useCallback(
    (result: StartFrameGenerateResponse) => {
      const targetProjectId = effectiveProjectId ?? result.asset.project_id;
      const targetShot =
        (result.shot_id
          ? (shots.find((shot) => shot.id === result.shot_id) ?? null)
          : null) ?? activeShot;

      const resolvedVisualStyle: VisualStyle =
        result.visual_style ??
        draft.params.visual_style ??
        targetShot?.params.visual_style ??
        "custom_raw";
      const resolvedSubtleFilmGrain: boolean =
        result.subtle_film_grain ??
        draft.params.subtle_film_grain ??
        targetShot?.params.subtle_film_grain ??
        false;

      setDraft((prev) => ({
        ...prev,
        params: {
          ...prev.params,
          visual_style: resolvedVisualStyle,
          subtle_film_grain: resolvedSubtleFilmGrain,
        },
      }));

      setCropperOpen(false);
      setCompareMode("off");
      setStageMode("start_frame");
      setStageNotice(
        `Generated start frame via ${result.model_used} (Seed ${result.seed}).`,
      );

      void queryClient.invalidateQueries({
        queryKey: ["assets", targetProjectId],
      });
      void queryClient.invalidateQueries({
        queryKey: ["timeline", targetProjectId],
      });

      if (targetShot) {
        const currentShotStyle = targetShot.params.visual_style ?? "custom_raw";
        const currentShotGrain = targetShot.params.subtle_film_grain ?? false;
        const styleChanged =
          (result.visual_style !== undefined &&
            resolvedVisualStyle !== currentShotStyle) ||
          (result.subtle_film_grain !== undefined &&
            resolvedSubtleFilmGrain !== currentShotGrain);
        const needsStartFrameBinding = result.shot_id !== targetShot.id;

        if (styleChanged || needsStartFrameBinding) {
          void (async () => {
            try {
              const latestShots = await listShots(targetProjectId);
              const freshShot =
                latestShots.find((shot) => shot.id === targetShot.id) ??
                targetShot;
              const mergedParams: ShotParams = {
                ...DEFAULT_SHOT_PARAMS,
                ...freshShot.params,
                ...(draftDirty ? draft.params : {}),
                character_ref_asset_ids:
                  freshShot.params.character_ref_asset_ids,
                visual_style: resolvedVisualStyle,
                subtle_film_grain: resolvedSubtleFilmGrain,
              };
              const updatedShot = await updateShot(freshShot.id, {
                ...(needsStartFrameBinding
                  ? { start_frame_asset_id: result.asset.id }
                  : {}),
                params: mergedParams,
              });
              queryClient.setQueryData<Shot[]>(
                ["shots", targetProjectId],
                (previous) => {
                  const base = previous ?? latestShots;
                  return base.map((item) =>
                    item.id === updatedShot.id ? updatedShot : item,
                  );
                },
              );
              setDraftDirty(false);
            } catch (error: unknown) {
              setApiError(normalizeError(error));
            } finally {
              void queryClient.invalidateQueries({
                queryKey: ["shots", targetProjectId],
              });
              void queryClient.invalidateQueries({
                queryKey: ["timeline", targetProjectId],
              });
            }
          })();
        } else {
          void queryClient.invalidateQueries({
            queryKey: ["shots", targetProjectId],
          });
        }
      } else if (targetProjectId) {
        createShotMutation.mutate(
          {
            projectId: targetProjectId,
            title: `Shot ${String(shots.length + 1).padStart(2, "0")}`,
            presetId: draft.presetId || "dolly_push_in",
            startFrameAssetId: result.asset.id,
            prompt: draft.prompt,
            negativePrompt: draft.negativePrompt,
            params: {
              ...DEFAULT_SHOT_PARAMS,
              ...draft.params,
              visual_style: resolvedVisualStyle,
              subtle_film_grain: resolvedSubtleFilmGrain,
            },
          },
          {
            onSuccess: (created) => {
              pendingStartFrameShotIdRef.current = created.id;
              setStageMode("start_frame");
              void queryClient.invalidateQueries({
                queryKey: ["timeline", targetProjectId],
              });
            },
          },
        );
      } else {
        void queryClient.invalidateQueries({
          queryKey: ["shots", targetProjectId],
        });
      }
    },
    [
      activeShot,
      createShotMutation,
      draft.negativePrompt,
      draft.params,
      draft.presetId,
      draft.prompt,
      draftDirty,
      effectiveProjectId,
      queryClient,
      setCompareMode,
      setCropperOpen,
      shots,
    ],
  );

  const handleCreateShotSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!effectiveProjectId) {
      return;
    }
    const trimmed =
      newShotTitle.trim() || `Shot ${String(shots.length + 1).padStart(2, "0")}`;
    createShotMutation.mutate({
      projectId: effectiveProjectId,
      title: trimmed,
      presetId: draft.presetId || "dolly_push_in",
      params: {
        visual_style: draft.params.visual_style ?? "custom_raw",
        subtle_film_grain: draft.params.subtle_film_grain ?? false,
      },
    });
  };

  useStudioShortcuts({
    enabled:
      activeWorkspaceTab === "studio" &&
      !isSetupWizardVisible &&
      !startFrameModalOpen &&
      !promptToFilmModalOpen &&
      !importPresetModalOpen &&
      cameraEditorTarget === null,
    onTogglePlay: () => {
      stageRef.current?.togglePlayPause();
    },
    onStepFrame: (delta) => {
      stageRef.current?.stepFrame(delta);
    },
    onQueueRender: () => {
      handleRenderClick();
    },
    onRerollRender: () => {
      handleRerollAndRender();
    },
    onToggleCompare: () => {
      handleToggleCompareShortcut();
    },
    onMarkHeroTake: () => {
      if (selectedTake && selectedTake.status === "completed") {
        handleToggleHeroTake(selectedTake);
      }
    },
    onToggleLeftPane: () => {
      toggleLeftPane();
    },
    onToggleRightPane: () => {
      toggleRightPane();
    },
    onSelectTakeIndex: (index) => {
      const targetTake = takes[index];
      if (targetTake) {
        handleSelectTakeFromBin(targetTake);
      }
    },
  });

  const desktopGridColumns = useMemo(() => {
    const columns: string[] = [];
    if (leftPaneOpen) {
      columns.push("292px");
    }
    columns.push("minmax(0, 1fr)");
    if (rightPaneOpen) {
      columns.push("336px");
    }
    return columns.join(" ");
  }, [leftPaneOpen, rightPaneOpen]);

  const shotTitleById = useMemo<Record<string, string>>(() => {
    const map: Record<string, string> = {};
    for (const shot of shots) {
      map[shot.id] = shot.title;
    }
    return map;
  }, [shots]);

  const takeNumberById = useMemo<Record<string, number>>(() => {
    const map: Record<string, number> = {};
    takes.forEach((take, index) => {
      map[take.id] = takes.length - index;
    });
    return map;
  }, [takes]);

  const readyPresetCount = useMemo(
    () => presets.filter((preset) => preset.readiness === "ready").length,
    [presets],
  );

  const isInitialStageLoading =
    projectsQuery.isLoading ||
    (Boolean(effectiveProjectId) &&
      (shotsQuery.isLoading || assetsQuery.isLoading));

  const hasAnyPopulatedShot = useMemo(
    () =>
      shots.some(
        (shot) => Boolean(shot.start_frame_asset_id) || Boolean(shot.hero_take_id),
      ),
    [shots],
  );

  const hasActiveShotContent = Boolean(
    activeShot &&
      (activeShot.start_frame_asset_id ||
        startFrameAsset ||
        takes.length > 0 ||
        activeShotRunningTake ||
        draft.params.source_video_asset_id),
  );

  const showWelcomeHero =
    !isInitialStageLoading &&
    (!effectiveProjectId ||
      shots.length === 0 ||
      (!hasAnyPopulatedShot && !hasActiveShotContent && !takesQuery.isLoading));

  const engineModeLabel = systemStatus
    ? systemStatus.engine.allow_lan_engine
      ? "Remote GPU"
      : systemStatus.engine.engine_id === "mock"
        ? "Preview Mode"
        : "Local ComfyUI"
    : null;

  return (
    <div className="flex min-h-dvh w-full max-w-full flex-col overflow-x-hidden bg-[#08090C] text-[#F2F4F8] lg:h-dvh lg:overflow-hidden">
      <StudioTopBar
        projects={projects}
        activeProjectId={effectiveProjectId}
        onSelectProject={(projectId) => {
          setSelectedProjectId(projectId);
        }}
        onCreateProject={(name) => createProjectMutation.mutateAsync(name)}
        isCreatingProject={createProjectMutation.isPending}
        showNewProjectForm={showNewProjectForm}
        onToggleNewProjectForm={setShowNewProjectForm}
        activeTab={activeWorkspaceTab}
        onSelectTab={setActiveWorkspaceTab}
        leftPaneOpen={leftPaneOpen}
        rightPaneOpen={rightPaneOpen}
        onToggleLeftPane={toggleLeftPane}
        onToggleRightPane={toggleRightPane}
        systemStatus={systemStatus}
        engineHealth={engineHealth}
        wsConnected={wsConnected}
        tierOverride={
          systemStatus?.hardware.tier_overridden
            ? systemStatus.hardware.active_tier
            : null
        }
        onChangeTierOverride={(tier) => updateTierOverrideMutation.mutate(tier)}
        isUpdatingTierOverride={updateTierOverrideMutation.isPending}
        engineLogs={engineLogsQuery.data?.logs ?? null}
        isLoadingEngineLogs={engineLogsQuery.isFetching}
        onRefreshLogs={() => {
          void engineLogsQuery.refetch();
        }}
        onFlushVram={() => flushVramMutation.mutate()}
        isFlushingVram={flushVramMutation.isPending}
        onRestartEngine={() => restartEngineMutation.mutate()}
        isRestartingEngine={restartEngineMutation.isPending}
        onOpenSetupWizard={() => setSetupWizardOpen(true)}
        onOpenPromptToFilm={() => {
          setPromptToFilmPrefill(null);
          setPromptToFilmModalOpen(true);
        }}
        onTestEngineConnection={(payload) =>
          testEngineConnectionMutation.mutateAsync(payload)
        }
        isTestingEngineConnection={testEngineConnectionMutation.isPending}
        onSaveRemoteEngine={(payload) =>
          saveRemoteEngineMutation.mutateAsync(payload)
        }
        isSavingRemoteEngine={saveRemoteEngineMutation.isPending}
        hardwareNotice={hardwareNotice}
        onClearHardwareNotice={() => setHardwareNotice(null)}
        onDiagnosticsOpenChange={setDiagnosticsOpen}
      />

      {/* STUDIO WORKSPACE TAB */}
      {activeWorkspaceTab === "studio" && (
        <>
          {/* Mobile / Tablet Pane Switcher (< lg) */}
          <div className="shrink-0 border-b border-white/[0.06] bg-[#0D0E12] px-2.5 py-2 lg:hidden">
            <div
              role="tablist"
              aria-label="Studio mobile panes"
              className="grid grid-cols-3 gap-1 rounded-xl border border-white/[0.06] bg-[#14171E] p-1"
            >
              {(
                [
                  { id: "browser", label: "Shots & Presets" },
                  { id: "stage", label: "Stage" },
                  { id: "inspector", label: "Inspector" },
                ] as ReadonlyArray<{ id: MobilePaneTab; label: string }>
              ).map(({ id, label }) => {
                const active = mobilePane === id;
                return (
                  <button
                    key={id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setMobilePane(id)}
                    className={[
                      "min-h-[44px] truncate rounded-lg px-2 text-xs font-medium transition-all duration-150",
                      active
                        ? "bg-[#222631] text-[#F2F4F8] shadow-[0_1px_2px_rgba(0,0,0,0.45),inset_0_1px_0_rgba(255,255,255,0.06)]"
                        : "text-[#9CA3B2] hover:text-[#F2F4F8]",
                    ].join(" ")}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          </div>

          <main
            className="flex min-h-0 min-w-0 flex-1 flex-col overflow-x-hidden bg-[#08090C] lg:grid lg:overflow-hidden"
            style={{ gridTemplateColumns: desktopGridColumns }}
          >
            {/* LEFT DOCK: Shots & Camera Presets */}
            <aside
              aria-label="Shots and camera presets"
              className={[
                "min-w-0 flex-col overflow-hidden bg-[#111318] lg:min-h-0 lg:border-r lg:border-white/[0.06]",
                mobilePane === "browser" ? "flex" : "hidden",
                leftPaneOpen ? "lg:flex" : "lg:hidden",
              ].join(" ")}
            >
              <div className="shrink-0 px-3 pt-3 pb-2">
                <div className="grid grid-cols-2 gap-1 rounded-xl border border-white/[0.06] bg-[#0B0C10] p-1">
                  <button
                    type="button"
                    onClick={() => setActiveLeftTab("shots")}
                    aria-pressed={activeLeftTab === "shots"}
                    className={[
                      "flex min-h-[44px] lg:min-h-[32px] items-center justify-center gap-1.5 rounded-lg px-2.5 text-xs font-medium transition-all duration-150",
                      activeLeftTab === "shots"
                        ? "bg-[#20242E] text-[#F2F4F8] shadow-[0_1px_2px_rgba(0,0,0,0.45),inset_0_1px_0_rgba(255,255,255,0.06)]"
                        : "text-[#9CA3B2] hover:bg-white/[0.04] hover:text-[#F2F4F8]",
                    ].join(" ")}
                  >
                    <Film className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>Shots</span>
                    <span
                      className={[
                        "font-mono-tabular text-[11px]",
                        activeLeftTab === "shots"
                          ? "text-[#F2F4F8]/70"
                          : "text-[#9CA3B2]/70",
                      ].join(" ")}
                    >
                      {shots.length}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveLeftTab("presets")}
                    aria-pressed={activeLeftTab === "presets"}
                    className={[
                      "flex min-h-[44px] lg:min-h-[32px] items-center justify-center gap-1.5 rounded-lg px-2.5 text-xs font-medium transition-all duration-150",
                      activeLeftTab === "presets"
                        ? "bg-[#20242E] text-[#F2F4F8] shadow-[0_1px_2px_rgba(0,0,0,0.45),inset_0_1px_0_rgba(255,255,255,0.06)]"
                        : "text-[#9CA3B2] hover:bg-white/[0.04] hover:text-[#F2F4F8]",
                    ].join(" ")}
                  >
                    <Camera className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>Presets</span>
                    <span
                      className={[
                        "font-mono-tabular text-[11px]",
                        activeLeftTab === "presets"
                          ? "text-[#F2F4F8]/70"
                          : "text-[#9CA3B2]/70",
                      ].join(" ")}
                    >
                      {presets.length}
                    </span>
                  </button>
                </div>
              </div>

              {activeLeftTab === "shots" ? (
                <div className="flex min-h-0 flex-1 flex-col">
                  <div className="flex shrink-0 items-center justify-between gap-2 px-3 pt-1 pb-2.5">
                    <div className="min-w-0 flex-1">
                      <h2 className="truncate text-[11px] font-semibold uppercase tracking-[0.08em] text-[#9CA3B2]">
                        Project Shots
                      </h2>
                      <p className="mt-0.5 truncate text-[11px] text-[#9CA3B2]/70">
                        {activeProject ? activeProject.name : "No active project"}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={!effectiveProjectId}
                      aria-expanded={showNewShotForm}
                      onClick={() => setShowNewShotForm((open) => !open)}
                      className="inline-flex min-h-[44px] sm:min-h-[30px] shrink-0 items-center justify-center gap-1 rounded-lg border border-white/[0.08] bg-[#171A21] px-2.5 text-xs font-medium text-[#F2F4F8] transition-colors hover:border-white/[0.15] hover:bg-[#20242E] disabled:cursor-not-allowed disabled:opacity-45"
                    >
                      <Plus
                        className="h-3.5 w-3.5 shrink-0 text-[#E05A2B]"
                        aria-hidden="true"
                      />
                      <span>New Shot</span>
                    </button>
                  </div>

                  {showNewShotForm && effectiveProjectId && (
                    <form
                      onSubmit={handleCreateShotSubmit}
                      className="mx-3 mb-2.5 space-y-2 rounded-xl border border-white/[0.08] bg-[#171A21] p-2.5"
                    >
                      <label
                        htmlFor="new-shot-title"
                        className="block text-[11px] font-medium text-[#9CA3B2]"
                      >
                        Shot Title
                      </label>
                      <input
                        id="new-shot-title"
                        type="text"
                        value={newShotTitle}
                        onChange={(event) => setNewShotTitle(event.target.value)}
                        placeholder={`Shot ${String(shots.length + 1).padStart(2, "0")}`}
                        autoFocus
                        className="min-h-[44px] sm:min-h-[34px] w-full rounded-lg border border-white/[0.08] bg-[#08090C] px-2.5 text-xs text-[#F2F4F8] placeholder:text-[#9CA3B2]/65 focus:border-[#E05A2B]/65 focus-visible:outline-2 focus-visible:outline-[#E05A2B]"
                      />
                      <div className="flex items-center gap-1.5">
                        <Button
                          type="submit"
                          variant="primary"
                          size="sm"
                          loading={createShotMutation.isPending}
                          fullWidth
                          className="rounded-lg"
                        >
                          Add Shot
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => {
                            setShowNewShotForm(false);
                            setNewShotTitle("");
                          }}
                          className="rounded-lg text-[#9CA3B2] hover:bg-white/[0.06] hover:text-[#F2F4F8]"
                        >
                          Cancel
                        </Button>
                      </div>
                    </form>
                  )}

                  <div className="min-h-0 flex-1 space-y-1.5 overflow-y-auto px-3 pb-3">
                    {!effectiveProjectId ? (
                      <EmptyState
                        compact
                        icon={<Clapperboard className="h-4 w-4" />}
                        title="No project selected"
                        description="Create a local project to organize shots, start frames, and rendered takes."
                        actionLabel="Create Project"
                        onAction={() => setShowNewProjectForm(true)}
                      />
                    ) : shots.length === 0 ? (
                      <EmptyState
                        compact
                        icon={<Film className="h-4 w-4" />}
                        title="No shots yet"
                        description="Add a shot or drop a start frame on the stage to begin camera blocking."
                        actionLabel="Create Shot 01"
                        onAction={() =>
                          createShotMutation.mutate({
                            projectId: effectiveProjectId,
                            title: "Shot 01",
                            presetId: "dolly_push_in",
                            params: {
                              visual_style:
                                draft.params.visual_style ?? "custom_raw",
                              subtle_film_grain:
                                draft.params.subtle_film_grain ?? false,
                            },
                          })
                        }
                      />
                    ) : (
                      shots.map((shot) => {
                        const isSelected = shot.id === effectiveShotId;
                        const presetMatch = presets.find((p) => p.id === shot.preset_id);
                        const shotFrame = shot.start_frame_asset_id
                          ? assetById.get(shot.start_frame_asset_id)
                          : null;

                        return (
                          <button
                            key={shot.id}
                            type="button"
                            onClick={() => {
                              setSelectedShotId(shot.id);
                              setMobilePane("stage");
                            }}
                            className={[
                              "group relative flex min-h-[64px] w-full items-center gap-3 overflow-hidden rounded-xl p-2 text-left transition-all duration-150",
                              isSelected
                                ? "bg-[#1C2029] text-[#F2F4F8] ring-1 ring-inset ring-white/[0.08]"
                                : "bg-transparent text-[#F2F4F8] hover:bg-[#171A21]",
                            ].join(" ")}
                          >
                            {isSelected && (
                              <span
                                className="absolute inset-y-2 left-0 w-[2px] rounded-r-full bg-[#E05A2B]"
                                aria-hidden="true"
                              />
                            )}
                            <div className="relative flex h-12 w-[76px] shrink-0 items-center justify-center overflow-hidden rounded-lg bg-[#08090C] ring-1 ring-inset ring-white/[0.07]">
                              {shotFrame ? (
                                <img
                                  src={shotFrame.media_url}
                                  alt=""
                                  className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                                />
                              ) : (
                                <ImageIcon
                                  className="h-4 w-4 text-[#9CA3B2]/50"
                                  aria-hidden="true"
                                />
                              )}
                            </div>
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center justify-between gap-1.5">
                                <span
                                  className={[
                                    "truncate text-xs font-medium",
                                    isSelected ? "text-[#F2F4F8]" : "text-[#F2F4F8]/90",
                                  ].join(" ")}
                                >
                                  {shot.title}
                                </span>
                                <div className="flex shrink-0 items-center gap-1">
                                  {shot.parent_take_id && (
                                    <span
                                      title="Linked continuation shot from parent take"
                                      className="font-mono-tabular rounded-full bg-white/[0.06] px-1.5 py-0.5 text-[9px] font-medium text-[#C8CEDB] ring-1 ring-white/[0.08]"
                                    >
                                      Chained
                                    </span>
                                  )}
                                  {shot.hero_take_id && (
                                    <Star
                                      className="h-3.5 w-3.5 shrink-0 fill-[#E2A93B] text-[#E2A93B]"
                                      aria-label="Hero take assigned"
                                    />
                                  )}
                                </div>
                              </div>
                              <div className="mt-1 flex items-center justify-between gap-2 text-[11px] text-[#9CA3B2]">
                                <span className="truncate">
                                  {presetMatch?.name ?? shot.preset_id}
                                </span>
                                <span className="font-mono-tabular shrink-0 text-[#9CA3B2]/80">
                                  {shot.params.duration_sec}s
                                </span>
                              </div>
                            </div>
                          </button>
                        );
                      })
                    )}
                  </div>
                </div>
              ) : (
                <CameraPresetBrowser
                  presets={presets}
                  selectedPresetId={draft.presetId}
                  selectedCategory={selectedPresetCategory}
                  onSelectCategory={setSelectedPresetCategory}
                  onSelectPreset={handleSelectPreset}
                  loading={presetsQuery.isLoading}
                  onOpenImportPreset={() => setImportPresetModalOpen(true)}
                  onDeleteCustomPreset={(preset) =>
                    deleteCustomPresetMutation.mutate(preset)
                  }
                  deletingPresetId={
                    deleteCustomPresetMutation.isPending
                      ? (deleteCustomPresetMutation.variables?.id ?? null)
                      : null
                  }
                />
              )}
            </aside>

            {/* CENTER STAGE: Error Recovery + StageViewport + TakeBin */}
            <section
              aria-label="Center stage viewport and take bin"
              className={[
                "min-w-0 flex-1 flex-col overflow-x-hidden bg-[#08090C] lg:min-h-0 lg:overflow-hidden",
                mobilePane === "stage" ? "flex" : "hidden lg:flex",
              ].join(" ")}
            >
              {recoveryBannerInput && (
                <div className="shrink-0 border-b border-white/[0.06] bg-[#0D0E12] p-3">
                  <ErrorRecoveryBanner
                    error={recoveryBannerInput}
                    onRetryLowerTier={handleRetryLowerTier}
                    onRestartEngine={() => restartEngineMutation.mutate()}
                    onOpenModels={() => {
                      setApiError(null);
                      clearStoreError();
                      setActiveWorkspaceTab("models");
                    }}
                    onCopyInstallCommand={() => {
                      setStageNotice(
                        "Custom node install command copied to clipboard.",
                      );
                    }}
                    onOpenStorageSettings={() => {
                      setSetupWizardOpen(true);
                    }}
                    onRetryDownload={handleRetryModelDownload}
                    onFallbackAction={handleFallbackErrorAction}
                    onDismiss={handleDismissBanner}
                    actionDisabled={
                      renderShotMutation.isPending || restartEngineMutation.isPending
                    }
                  />
                </div>
              )}

              {stageNotice && (
                <div
                  role="status"
                  aria-live="polite"
                  className="flex shrink-0 items-center justify-between gap-2 border-b border-[#3FB97C]/25 bg-[#0F1A15] px-3.5 py-2 text-xs text-[#F2F4F8]"
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <CheckCircle2
                      className="h-3.5 w-3.5 shrink-0 text-[#3FB97C]"
                      aria-hidden="true"
                    />
                    <span className="truncate">{stageNotice}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setStageNotice(null)}
                    aria-label="Dismiss status notice"
                    className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-[#9CA3B2] transition-colors hover:bg-white/[0.06] hover:text-[#F2F4F8]"
                  >
                    <X className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              )}

              {showWelcomeHero ? (
                <WelcomeHero
                  onPlanAndDirect={handlePlanAndDirectFromHero}
                  launchingFilm={
                    launchingHeroFilm || createProjectMutation.isPending
                  }
                  onUploadStartFrame={(file) =>
                    uploadStartFrameMutation.mutate(file)
                  }
                  uploadingStartFrame={uploadStartFrameMutation.isPending}
                  onOpenGpuSetup={() => setSetupWizardOpen(true)}
                  onGenerateStartFrame={() => {
                    void handleGenerateStartFrameFromHero();
                  }}
                  activeTierLabel={TIER_LABELS[activeTierId] ?? activeTierId}
                  engineModeLabel={engineModeLabel}
                />
              ) : (
                <>
                  <StageViewport
                    ref={stageRef}
                    shot={activeShot}
                    presetName={activePreset?.name ?? activeShot?.preset_id ?? null}
                    aspectRatio={draft.params.aspect_ratio}
                    startFrameAsset={startFrameAsset}
                    takes={takes}
                    selectedTake={selectedTake}
                    compareMode={compareMode}
                    compareTakeB={effectiveCompareTakeB}
                    compareSplitPosition={compareSplitPercent}
                    onCompareSplitPositionChange={setCompareSplitPercent}
                    onCompareModeChange={handleCompareModeChange}
                    onSelectCompareTakeB={(takeId) => setCompareTakeBId(takeId)}
                    viewMode={stageMode}
                    onViewModeChange={setStageMode}
                    cropperOpen={cropperOpen}
                    onCropperOpenChange={setCropperOpen}
                    onAspectRatioChange={(nextRatio) => {
                      setDraft((prev) => ({
                        ...prev,
                        params: { ...prev.params, aspect_ratio: nextRatio },
                      }));
                      setDraftDirty(true);
                    }}
                    onApplyCrop={handleApplyCrop}
                    onResetCrop={handleResetCrop}
                    savingCrop={updateCropMutation.isPending}
                    onUploadStartFrame={(file) =>
                      uploadStartFrameMutation.mutate(file)
                    }
                    uploadingStartFrame={uploadStartFrameMutation.isPending}
                    onGenerateStartFrame={() => setStartFrameModalOpen(true)}
                    endFrameUrl={endFrameUrl}
                    onUploadEndFrame={handleUploadEndFrame}
                    onClearEndFrame={handleClearEndFrame}
                    onToggleHero={handleToggleHeroTake}
                    onExtendTake={(take) => extendTakeMutation.mutate(take)}
                    extendingTake={extendTakeMutation.isPending}
                    onExportTake={(take, format) =>
                      exportTakeMutation.mutate({ takeId: take.id, format })
                    }
                    exportingFormat={
                      exportTakeMutation.isPending
                        ? exportTakeMutation.variables.format
                        : null
                    }
                    runningTake={activeShotRunningTake}
                    liveProgress={activeStageProgress ?? null}
                    livePreviewUrl={activeStagePreviewUrl}
                    watchLive={watchLiveEnabled}
                    onWatchLiveChange={setWatchLiveEnabled}
                    onCancelTake={(takeId) => cancelTakeMutation.mutate(takeId)}
                    cancellingTake={
                      cancelTakeMutation.isPending &&
                      cancelTakeMutation.variables === activeShotRunningTake?.id
                    }
                  />

                  <TakeBin
                    takes={takes}
                    shotTitle={activeShot?.title ?? null}
                    selectedTakeId={effectiveTakeId}
                    heroTakeId={activeShot?.hero_take_id ?? null}
                    compareTakeBId={effectiveCompareTakeB?.id ?? null}
                    compareActive={compareMode !== "off"}
                    onSelectTake={handleSelectTakeFromBin}
                    onToggleHero={handleToggleHeroTake}
                    onSetCompareB={handleSetCompareB}
                    onRestoreSettings={handleRestoreTakeSettings}
                    onExtendTake={(take) => extendTakeMutation.mutate(take)}
                    extendingTakeId={
                      extendTakeMutation.isPending
                        ? (extendTakeMutation.variables?.id ?? null)
                        : null
                    }
                  />
                </>
              )}
            </section>

            {/* RIGHT DOCK: Shot Inspector */}
            <aside
              aria-label="Shot parameters inspector"
              className={[
                "min-w-0 flex-col overflow-hidden bg-[#111318] lg:min-h-0 lg:border-l lg:border-white/[0.06]",
                mobilePane === "inspector" ? "flex" : "hidden",
                rightPaneOpen ? "lg:flex" : "lg:hidden",
              ].join(" ")}
            >
              <ShotInspector
                shot={activeShot}
                preset={activePreset}
                hasStartFrame={Boolean(startFrameAsset)}
                isRendering={renderShotMutation.isPending}
                isSaving={
                  updateShotMutation.isPending || updateCropMutation.isPending
                }
                prompt={draft.prompt}
                negativePrompt={draft.negativePrompt}
                params={draft.params}
                seedLocked={seedLocked}
                onPromptChange={(value) => {
                  setDraft((prev) => ({ ...prev, prompt: value }));
                  setDraftDirty(true);
                }}
                onNegativePromptChange={(value) => {
                  setDraft((prev) => ({ ...prev, negativePrompt: value }));
                  setDraftDirty(true);
                }}
                onParamsChange={(patch) => {
                  setDraft((prev) => ({
                    ...prev,
                    params: { ...prev.params, ...patch },
                  }));
                  setDraftDirty(true);
                }}
                onToggleSeedLock={handleToggleSeedLock}
                onRandomizeSeed={handleRandomizeSeed}
                onOpenPresets={() => {
                  setActiveLeftTab("presets");
                  if (!leftPaneOpen) {
                    toggleLeftPane();
                  }
                  setMobilePane("browser");
                }}
                onRender={handleRenderClick}
                onRerollAndRender={handleRerollAndRender}
                onDuplicateShot={handleDuplicateShot}
                onDownloadLoraAndRender={handleDownloadLoraAndRender}
                loraSizeBytes={matchedPresetLoraModel?.size_bytes ?? null}
                isDownloadingLora={
                  downloadLoraMutation.isPending || isPendingPresetLoraDownloading
                }
                activeTierLabel={TIER_LABELS[activeTierId] ?? activeTierId}
                sourceVideoAsset={sourceVideoAsset}
                uploadingSourceVideo={uploadSourceVideoMutation.isPending}
                onUploadSourceVideo={(file) =>
                  uploadSourceVideoMutation.mutate(file)
                }
                endFrameAsset={endFrameAsset}
                uploadingEndFrame={uploadEndFrameMutation.isPending}
                onUploadEndFrame={handleUploadEndFrame}
                onClearEndFrame={handleClearEndFrame}
                audioAssets={audioAssets}
                uploadingDialogueAudio={uploadDialogueAudioMutation.isPending}
                onUploadDialogueAudio={handleUploadDialogueAudio}
                onVoiceoverSynthesized={handleVoiceoverSynthesized}
                onOpen3DCameraEditor={(backend) =>
                  setCameraEditorTarget(backend)
                }
                activeTierId={activeTierId}
                projectId={effectiveProjectId}
              />
            </aside>
          </main>
        </>
      )}

      {/* TIMELINE WORKSPACE TAB */}
      {activeWorkspaceTab === "timeline" && (
        <main className="min-w-0 flex-1 overflow-x-hidden overflow-y-auto bg-[#08090C] p-3 sm:p-5">
          <div className="mx-auto max-w-6xl">
            <RoughCutTimeline
              projectId={effectiveProjectId}
              projectName={activeProject?.name ?? null}
              onInspectShotInStudio={(shotId, takeId) => {
                setSelectedShotId(shotId);
                if (takeId) {
                  setSelectedTakeId(takeId);
                  setStageMode("take");
                }
                setActiveWorkspaceTab("studio");
              }}
              onOpenStudio={() => setActiveWorkspaceTab("studio")}
            />
            <h2 className="sr-only">Rough-Cut Shot Assembly</h2>
          </div>
        </main>
      )}

      {/* MODELS WORKSPACE TAB */}
      {activeWorkspaceTab === "models" && (
        <main className="min-w-0 flex-1 overflow-x-hidden overflow-y-auto bg-[#08090C] p-3 sm:p-5">
          <div className="mx-auto max-w-6xl space-y-5">
            <ModelManagerView
              downloadProgressByModel={downloadProgressByModel}
              systemStatus={systemStatus}
              onOpenSetupWizard={() => setSetupWizardOpen(true)}
              onSettingsUpdated={(updatedStatus) => {
                queryClient.setQueryData(["system-status"], updatedStatus);
              }}
            />

            {/* Camera Preset Weight Readiness Matrix */}
            <section className="overflow-hidden rounded-2xl border border-white/[0.06] bg-[#111318]">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-5 py-4">
                <div className="min-w-0">
                  <h2 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#F2F4F8]">
                    Camera Preset Weight Readiness
                  </h2>
                  <p className="mt-1 text-xs text-[#9CA3B2]">
                    Local safe-format (.safetensors / .gguf) readiness across registered camera presets
                  </p>
                </div>
                <Badge
                  tone={readyPresetCount === presets.length ? "ready" : "warn"}
                  mono
                >
                  {readyPresetCount} / {presets.length} ready
                </Badge>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full min-w-[620px] border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-white/[0.06] bg-[#0D0E12]/60 text-[11px] uppercase tracking-[0.07em] text-[#9CA3B2]/85">
                      <th className="px-5 py-2.5 font-medium">Preset</th>
                      <th className="px-4 py-2.5 font-medium">Category</th>
                      <th className="px-4 py-2.5 font-medium">LoRA Artifact</th>
                      <th className="px-4 py-2.5 font-medium">Strength</th>
                      <th className="px-4 py-2.5 font-medium">License</th>
                      <th className="px-5 py-2.5 font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05]">
                    {presets.map((preset) => {
                      const loraId = preset.lora.model_id;
                      const isMissingLora =
                        preset.readiness === "missing_lora" && Boolean(loraId);
                      return (
                        <tr
                          key={preset.id}
                          className="transition-colors hover:bg-white/[0.025]"
                        >
                          <td className="px-5 py-3 font-medium text-[#F2F4F8]">
                            {preset.name}
                          </td>
                          <td className="px-4 py-3 text-[#9CA3B2]">
                            {CATEGORY_LABEL_MAP[preset.category]}
                          </td>
                          <td className="font-mono-tabular px-4 py-3 text-[11px] text-[#9CA3B2]">
                            {loraId ?? preset.lora.filename ?? "prompt-guided"}
                          </td>
                          <td className="font-mono-tabular px-4 py-3 text-[#F2F4F8]">
                            {preset.lora.default_strength.toFixed(2)}
                          </td>
                          <td className="px-4 py-3 text-[#9CA3B2]">{preset.license}</td>
                          <td className="px-5 py-3">
                            <div className="flex items-center gap-2">
                              <Badge
                                tone={preset.readiness === "ready" ? "ready" : "warn"}
                                dot
                              >
                                {preset.readiness === "ready"
                                  ? "Ready"
                                  : "Download Required"}
                              </Badge>
                              {isMissingLora && loraId && (
                                <Button
                                  variant="secondary"
                                  size="sm"
                                  loading={
                                    downloadLoraMutation.isPending &&
                                    downloadLoraMutation.variables === loraId
                                  }
                                  onClick={() => downloadLoraMutation.mutate(loraId)}
                                  leftIcon={
                                    <Download
                                      className="h-3 w-3"
                                      aria-hidden="true"
                                    />
                                  }
                                  className="rounded-lg border-white/[0.08] bg-[#171A21] text-[#F2F4F8] hover:border-white/[0.15] hover:bg-[#20242E]"
                                >
                                  Download
                                </Button>
                              )}
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        </main>
      )}

      {/* BOTTOM RENDER QUEUE BAR */}
      <RenderQueueBar
        activeTake={activeQueueTake}
        pendingTakes={queueState?.pending ?? []}
        liveProgress={activeQueueProgress ?? null}
        wsConnected={wsConnected}
        engineId={systemStatus?.engine.engine_id}
        shotTitleById={shotTitleById}
        takeNumberById={takeNumberById}
        onCancelTake={(takeId) => cancelTakeMutation.mutate(takeId)}
        cancellingTakeId={
          cancelTakeMutation.isPending ? cancelTakeMutation.variables : null
        }
        isCancelling={cancelTakeMutation.isPending}
      />

      {/* FIRST-RUN / HARDWARE SETUP WIZARD MODAL */}
      <SetupWizardModal
        open={isSetupWizardVisible}
        onClose={handleCloseSetupWizard}
        onComplete={(updatedStatus) => {
          persistOnboardingDismissed();
          setWizardDismissed(true);
          setSetupWizardOpen(false);
          queryClient.setQueryData(["system-status"], updatedStatus);
          void queryClient.invalidateQueries({ queryKey: ["system-status"] });
          void queryClient.invalidateQueries({ queryKey: ["models"] });
          void queryClient.invalidateQueries({ queryKey: ["presets"] });
          if (updatedStatus.engine.allow_lan_engine) {
            setStageNotice(
              `Connected to remote GPU engine at ${updatedStatus.engine.url}.`,
            );
          } else if (updatedStatus.engine.engine_id === "mock") {
            setStageNotice("Studio opened in Mock Preview mode.");
          }
        }}
        systemStatus={systemStatus}
        allowDismiss
        isFirstRunAutoPopup={isFirstRunAutoPopup}
        onExplorePreview={handleExplorePreview}
        downloadProgressByModel={downloadProgressByModel}
      />

      {/* LOCAL START-FRAME STUDIO MODAL */}
      <StartFrameStudioModal
        open={startFrameModalOpen}
        onClose={() => setStartFrameModalOpen(false)}
        projectId={effectiveProjectId}
        activeShot={startFrameModalActiveShot}
        activeTier={activeTierId}
        defaultAspectRatio={draft.params.aspect_ratio}
        characterRefs={characterRefAssets}
        onUploadCharacterRef={async (file) =>
          uploadCharacterRefMutation.mutateAsync(file)
        }
        onDeleteCharacterRef={async (assetId) => {
          await deleteCharacterRefMutation.mutateAsync(assetId);
        }}
        onStartFrameGenerated={handleStartFrameGenerated}
      />

      {/* PROMPT-TO-FILM DIRECTOR MODAL */}
      <PromptToFilmModal
        open={promptToFilmModalOpen}
        onClose={() => {
          setPromptToFilmModalOpen(false);
          setPromptToFilmPrefill(null);
        }}
        projectId={effectiveProjectId}
        projectName={activeProject?.name ?? null}
        defaultAspectRatio={
          activeProject?.default_aspect_ratio ?? draft.params.aspect_ratio
        }
        initialPrompt={promptToFilmPrefill?.prompt}
        initialVisualStyle={promptToFilmPrefill?.visualStyle}
        initialTitle={promptToFilmPrefill?.title}
        initialTargetDurationSec={promptToFilmPrefill?.targetDurationSec}
        presets={presets}
        systemStatus={systemStatus}
        characterRefs={characterRefAssets}
        onUploadCharacterRef={async (file) =>
          uploadCharacterRefMutation.mutateAsync(file)
        }
        onFilmActivity={(event: "started" | "completed" | "resumed", job: FilmJobOut) => {
          void queryClient.invalidateQueries({ queryKey: ["shots"] });
          void queryClient.invalidateQueries({ queryKey: ["takes"] });
          void queryClient.invalidateQueries({ queryKey: ["assets"] });
          void queryClient.invalidateQueries({ queryKey: ["films"] });
          void queryClient.invalidateQueries({ queryKey: ["timeline"] });
          void queryClient.invalidateQueries({ queryKey: ["queue"] });
          if (event === "started") {
            setStageNotice(
              `Started Prompt-to-Film job "${job.title}" (${job.total_shots_count} shots).`,
            );
          } else if (event === "resumed") {
            setStageNotice(`Resumed Prompt-to-Film job "${job.title}".`);
          } else if (event === "completed") {
            setStageNotice(
              `Completed Prompt-to-Film export "${job.title}".`,
            );
          }
        }}
        onOpenShotsInStudio={(job: FilmJobOut) => {
          void queryClient.invalidateQueries({ queryKey: ["shots"] });
          void queryClient.invalidateQueries({ queryKey: ["takes"] });
          void queryClient.invalidateQueries({ queryKey: ["assets"] });
          void queryClient.invalidateQueries({ queryKey: ["films"] });
          void queryClient.invalidateQueries({ queryKey: ["timeline"] });
          const firstShotId = job.shot_ids[0];
          if (firstShotId) {
            setSelectedShotId(firstShotId);
          }
          setActiveWorkspaceTab("studio");
          setPromptToFilmModalOpen(false);
        }}
      />

      {/* CUSTOM CAMERA PRESET IMPORT MODAL */}
      <ImportPresetModal
        open={importPresetModalOpen}
        onClose={() => setImportPresetModalOpen(false)}
        onPresetImported={(preset) => {
          queryClient.setQueryData<CameraPreset[]>(["presets"], (previous) => {
            if (!previous) {
              return [preset];
            }
            const filtered = previous.filter((item) => item.id !== preset.id);
            return [...filtered, preset];
          });
          void queryClient.invalidateQueries({ queryKey: ["presets"] });
          handleSelectPreset(preset);
          setStageNotice(`Imported custom camera preset "${preset.name}".`);
        }}
      />

      {/* LAZY-LOADED 3D CAMERA PATH EDITOR MODAL */}
      {cameraEditorTarget !== null && (
        <Suspense
          fallback={
            <div
              role="status"
              aria-live="polite"
              className="fixed inset-0 z-50 flex items-center justify-center bg-[#08090C]/80 p-4 backdrop-blur-xs"
            >
              <div className="flex items-center gap-2.5 rounded-xl border border-white/[0.08] bg-[#14171E] px-4 py-3 text-xs font-medium text-[#F2F4F8] shadow-2xl">
                <Loader2
                  className="h-4 w-4 animate-spin text-[#E05A2B]"
                  aria-hidden="true"
                />
                <span>Loading 3D Camera Path Editor...</span>
              </div>
            </div>
          }
        >
          <LazyCameraPath3DEditor
            open={true}
            onClose={() => setCameraEditorTarget(null)}
            startFrameUrl={startFrameAsset?.media_url ?? null}
            frameCount={Math.max(
              17,
              draft.params.duration_sec * draft.params.fps + 1,
            )}
            initialTrajectory={draft.params.camera_trajectory ?? null}
            targetBackend={cameraEditorTarget}
            onApplyTrajectory={handleApplyCameraTrajectory}
          />
        </Suspense>
      )}
    </div>
  );
}
