import { create } from "zustand";
import type {
  ApiErrorPayload,
  PresetCategory,
  WsEngineHealthPayload,
  WsEventEnvelope,
} from "../types/api";

export type StudioTab = "studio" | "timeline" | "models";

export type CompareMode = "off" | "wipe" | "side_by_side";

export interface LiveTakeProgress {
  stage: string;
  step: number;
  totalSteps: number;
  etaSec: number;
}

export interface ModelDownloadProgress {
  bytesDone: number;
  bytesTotal: number;
  speedBps: number;
  status: string;
}

export interface StudioState {
  activeTab: StudioTab;
  activeProjectId: string | null;
  activeShotId: string | null;
  activeTakeId: string | null;
  selectedCategory: PresetCategory | "all";
  leftPaneOpen: boolean;
  rightPaneOpen: boolean;
  wsConnected: boolean;
  liveProgressByTake: Record<string, LiveTakeProgress>;
  livePreviewByTake: Record<string, string>;
  liveEngineHealth: WsEngineHealthPayload | null;
  activeError: ApiErrorPayload | null;
  compareMode: CompareMode;
  compareTakeBId: string | null;
  compareSplitPercent: number;
  watchLiveEnabled: boolean;
  queueDrawerOpen: boolean;
  setupWizardOpen: boolean;
  cropperOpen: boolean;
  downloadProgressByModel: Record<string, ModelDownloadProgress>;
}

export interface StudioActions {
  setActiveTab: (tab: StudioTab) => void;
  setActiveProjectId: (projectId: string | null) => void;
  setActiveShotId: (shotId: string | null) => void;
  setActiveTakeId: (takeId: string | null) => void;
  setSelectedCategory: (category: PresetCategory | "all") => void;
  toggleLeftPane: () => void;
  toggleRightPane: () => void;
  setLeftPaneOpen: (open: boolean) => void;
  setRightPaneOpen: (open: boolean) => void;
  setWsConnected: (connected: boolean) => void;
  handleWsEvent: (event: WsEventEnvelope) => void;
  clearTakeLiveState: (takeId: string) => void;
  setActiveError: (error: ApiErrorPayload | null) => void;
  clearError: () => void;
  setCompareMode: (mode: CompareMode) => void;
  toggleCompareMode: () => void;
  setCompareTakeBId: (takeId: string | null) => void;
  setCompareSplitPercent: (percent: number) => void;
  setWatchLiveEnabled: (enabled: boolean) => void;
  setQueueDrawerOpen: (open: boolean) => void;
  setSetupWizardOpen: (open: boolean) => void;
  setCropperOpen: (open: boolean) => void;
  clearDownloadProgress: (modelId?: string) => void;
  resetStudioState: () => void;
}

export type StudioStore = StudioState & StudioActions;

const MIN_COMPARE_SPLIT_PERCENT = 5;
const MAX_COMPARE_SPLIT_PERCENT = 95;
const DEFAULT_COMPARE_SPLIT_PERCENT = 50;

const INITIAL_STUDIO_STATE: StudioState = {
  activeTab: "studio",
  activeProjectId: null,
  activeShotId: null,
  activeTakeId: null,
  selectedCategory: "all",
  leftPaneOpen: true,
  rightPaneOpen: true,
  wsConnected: false,
  liveProgressByTake: {},
  livePreviewByTake: {},
  liveEngineHealth: null,
  activeError: null,
  compareMode: "off",
  compareTakeBId: null,
  compareSplitPercent: DEFAULT_COMPARE_SPLIT_PERCENT,
  watchLiveEnabled: true,
  queueDrawerOpen: false,
  setupWizardOpen: false,
  cropperOpen: false,
  downloadProgressByModel: {},
};

function clampCompareSplitPercent(value: number): number {
  if (!Number.isFinite(value)) {
    return DEFAULT_COMPARE_SPLIT_PERCENT;
  }
  return Math.min(
    MAX_COMPARE_SPLIT_PERCENT,
    Math.max(MIN_COMPARE_SPLIT_PERCENT, value),
  );
}

const DEFAULT_ERROR_COPY: Record<string, { message: string; primaryAction: string }> = {
  CUDA_OOM: {
    message: "GPU ran out of memory. VRAM cache has been cleared.",
    primaryAction: "Retry at 480p (Low-VRAM Tier)",
  },
  ENGINE_DISCONNECTED: {
    message: "Local inference engine on 127.0.0.1:8188 is not responding.",
    primaryAction: "Restart Local Engine",
  },
  MODEL_MISSING: {
    message: "Required model or camera LoRA weight is not downloaded.",
    primaryAction: "Download Now",
  },
  NODE_MISSING: {
    message: "External ComfyUI is missing a required custom node.",
    primaryAction: "Copy Install Command",
  },
  DISK_LOW: {
    message: "Less than 2 GB free on project drive. Free space or change storage path.",
    primaryAction: "Open Storage Settings",
  },
  CHECKSUM_MISMATCH: {
    message: "Downloaded weight failed SHA-256 verification and was discarded.",
    primaryAction: "Retry Download",
  },
  AUDIO_SYNTHESIS_FAILED: {
    message: "Synchronized audio synthesis failed during postprocessing.",
    primaryAction: "Retry Audio Pass",
  },
  EXTEND_FRAME_FAILED: {
    message: "Failed to extract the final frame to create the continuation shot.",
    primaryAction: "Retry Extend Take",
  },
};

function buildJobFailureError(
  errorCode: string,
  errorMessage?: string,
  primaryAction?: string,
  suggestedFallback?: Record<string, unknown>,
): ApiErrorPayload {
  const defaults = DEFAULT_ERROR_COPY[errorCode];
  const payload: ApiErrorPayload = {
    error_code: errorCode,
    message:
      errorMessage && errorMessage.trim().length > 0
        ? errorMessage
        : (defaults?.message ?? "Render job failed."),
    primary_action:
      primaryAction && primaryAction.trim().length > 0
        ? primaryAction
        : (defaults?.primaryAction ?? "Retry Render"),
  };
  if (suggestedFallback !== undefined) {
    payload.suggested_fallback = suggestedFallback;
  }
  return payload;
}

function omitKey<T>(record: Record<string, T>, key: string): Record<string, T> {
  if (!(key in record)) {
    return record;
  }
  const next: Record<string, T> = {};
  for (const [entryKey, entryValue] of Object.entries(record)) {
    if (entryKey !== key) {
      next[entryKey] = entryValue;
    }
  }
  return next;
}

export const useStudioStore = create<StudioStore>()((set) => ({
  ...INITIAL_STUDIO_STATE,

  setActiveTab: (tab) => set({ activeTab: tab }),

  setActiveProjectId: (projectId) =>
    set((state) => {
      if (state.activeProjectId === projectId) {
        return state;
      }
      return {
        activeProjectId: projectId,
        activeShotId: null,
        activeTakeId: null,
        compareMode: "off",
        compareTakeBId: null,
        cropperOpen: false,
      };
    }),

  setActiveShotId: (shotId) =>
    set((state) => {
      if (state.activeShotId === shotId) {
        return state;
      }
      return {
        activeShotId: shotId,
        activeTakeId: null,
        compareMode: "off",
        compareTakeBId: null,
        cropperOpen: false,
      };
    }),

  setActiveTakeId: (takeId) => set({ activeTakeId: takeId }),

  setSelectedCategory: (category) => set({ selectedCategory: category }),

  toggleLeftPane: () => set((state) => ({ leftPaneOpen: !state.leftPaneOpen })),

  toggleRightPane: () => set((state) => ({ rightPaneOpen: !state.rightPaneOpen })),

  setLeftPaneOpen: (open) => set({ leftPaneOpen: open }),

  setRightPaneOpen: (open) => set({ rightPaneOpen: open }),

  setWsConnected: (connected) => set({ wsConnected: connected }),

  handleWsEvent: (event) => {
    switch (event.type) {
      case "job.progress": {
        const { take_id, stage, step, total_steps, eta_sec } = event.payload;
        set((state) => ({
          liveProgressByTake: {
            ...state.liveProgressByTake,
            [take_id]: {
              stage,
              step,
              totalSteps: total_steps,
              etaSec: eta_sec,
            },
          },
        }));
        break;
      }
      case "job.preview": {
        const { take_id, data } = event.payload;
        const dataUrl = data.startsWith("data:")
          ? data
          : `data:image/jpeg;base64,${data}`;
        set((state) => ({
          livePreviewByTake: {
            ...state.livePreviewByTake,
            [take_id]: dataUrl,
          },
        }));
        break;
      }
      case "job.state_changed": {
        const {
          take_id,
          status,
          error_code,
          error_message,
          primary_action,
          suggested_fallback,
        } = event.payload;
        const isTerminal =
          status === "completed" || status === "failed" || status === "cancelled";

        set((state) => {
          let nextProgress = state.liveProgressByTake;
          let nextPreview = state.livePreviewByTake;

          if (isTerminal) {
            nextProgress = omitKey(state.liveProgressByTake, take_id);
            nextPreview = omitKey(state.livePreviewByTake, take_id);
          } else {
            const existing = state.liveProgressByTake[take_id];
            if (existing !== undefined) {
              nextProgress = {
                ...state.liveProgressByTake,
                [take_id]: {
                  ...existing,
                  stage: status,
                },
              };
            }
          }

          let nextError = state.activeError;
          if (status === "failed" && error_code) {
            nextError = buildJobFailureError(
              error_code,
              error_message ?? undefined,
              primary_action ?? undefined,
              suggested_fallback ?? undefined,
            );
          }

          return {
            liveProgressByTake: nextProgress,
            livePreviewByTake: nextPreview,
            activeError: nextError,
          };
        });
        break;
      }
      case "engine.health": {
        set({ liveEngineHealth: event.payload });
        break;
      }
      case "download.progress": {
        const { model_id, bytes_done, bytes_total, speed_bps, status } = event.payload;
        set((state) => ({
          downloadProgressByModel: {
            ...state.downloadProgressByModel,
            [model_id]: {
              bytesDone: bytes_done,
              bytesTotal: bytes_total,
              speedBps: speed_bps,
              status,
            },
          },
        }));
        break;
      }
      case "shot.created": {
        break;
      }
    }
  },

  clearTakeLiveState: (takeId) =>
    set((state) => ({
      liveProgressByTake: omitKey(state.liveProgressByTake, takeId),
      livePreviewByTake: omitKey(state.livePreviewByTake, takeId),
    })),

  setActiveError: (error) => set({ activeError: error }),

  clearError: () => set({ activeError: null }),

  setCompareMode: (mode) => set({ compareMode: mode }),

  toggleCompareMode: () =>
    set((state) => ({
      compareMode: state.compareMode === "off" ? "wipe" : "off",
    })),

  setCompareTakeBId: (takeId) => set({ compareTakeBId: takeId }),

  setCompareSplitPercent: (percent) =>
    set({ compareSplitPercent: clampCompareSplitPercent(percent) }),

  setWatchLiveEnabled: (enabled) => set({ watchLiveEnabled: enabled }),

  setQueueDrawerOpen: (open) => set({ queueDrawerOpen: open }),

  setSetupWizardOpen: (open) => set({ setupWizardOpen: open }),

  setCropperOpen: (open) => set({ cropperOpen: open }),

  clearDownloadProgress: (modelId) =>
    set((state) => ({
      downloadProgressByModel:
        typeof modelId === "string"
          ? omitKey(state.downloadProgressByModel, modelId)
          : {},
    })),

  resetStudioState: () =>
    set({
      ...INITIAL_STUDIO_STATE,
      liveProgressByTake: {},
      livePreviewByTake: {},
      downloadProgressByModel: {},
    }),
}));
