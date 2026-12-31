import {
  AlertTriangle,
  Aperture,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Image as ImageIcon,
  Loader2,
  RefreshCw,
  Shuffle,
  X,
} from "lucide-react";
import type React from "react";
import {
  type ChangeEvent,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import { RigSlateApiError } from "../../api/client";
import { generateStartFrame } from "../../api/studioFeaturesClient";
import type {
  AspectRatio,
  Asset,
  HardwareTierId,
  Shot,
  StartFrameGenerateRequest,
  StartFrameGenerateResponse,
  StartFrameModelPreference,
  VisualStyle,
} from "../../types/api";
import { Badge } from "../ui/Badge";
import { Button } from "../ui/Button";
import { ErrorBanner } from "../ui/ErrorBanner";
import { CharacterRefBank } from "./CharacterRefBank";

export interface StartFrameStudioModalProps {
  open: boolean;
  onClose: () => void;
  projectId: string | null;
  activeShot: Shot | null;
  activeTier: HardwareTierId;
  defaultAspectRatio: AspectRatio;
  characterRefs: Asset[];
  onUploadCharacterRef: (file: File) => Promise<Asset>;
  onDeleteCharacterRef: (assetId: string) => Promise<void>;
  onStartFrameGenerated: (result: StartFrameGenerateResponse) => void;
}

interface ModalErrorState {
  errorCode: string;
  message: string;
  primaryAction?: string;
  diagnosticDetails?: string | Record<string, unknown>;
  kind: "generate" | "asset";
}

interface TierDisplayMeta {
  label: string;
  shortLabel: string;
  autoModelLabel: string;
  isLowVram: boolean;
}

const MAX_PROMPT_LENGTH = 2000;
const MAX_NEGATIVE_PROMPT_LENGTH = 1000;
const MAX_SEED_VALUE = 2_147_483_647;
const MAX_CHARACTER_REFS = 3;
const MIN_IDENTITY_WEIGHT = 0.1;
const MAX_IDENTITY_WEIGHT = 1.0;
const DEFAULT_IDENTITY_WEIGHT = 0.75;

const ASPECT_RATIO_OPTIONS: ReadonlyArray<{
  value: AspectRatio;
  label: string;
}> = [
  { value: "16:9", label: "16:9 (Widescreen)" },
  { value: "9:16", label: "9:16 (Vertical)" },
  { value: "1:1", label: "1:1 (Square)" },
  { value: "2.39:1", label: "2.39:1 (Anamorphic)" },
];

const VISUAL_STYLE_OPTIONS: ReadonlyArray<{
  value: VisualStyle;
  label: string;
  hint: string;
}> = [
  {
    value: "live_action_realism",
    label: "Live-Action Realism",
    hint: "35mm optics, natural skin & textures; filters out anime and CGI",
  },
  {
    value: "anime_2d",
    label: "Anime / 2D",
    hint: "Cel-shaded 2D anime art direction; never blocks anime styling",
  },
  {
    value: "cgi_3d",
    label: "3D Animation / CGI",
    hint: "Feature CGI shaders and volumetric lighting; preserves 3D rendering",
  },
  {
    value: "cartoon_stylized",
    label: "Cartoon / Stylized",
    hint: "Bold illustrated shapes and stylized color palette",
  },
  {
    value: "custom_raw",
    label: "Custom / Raw",
    hint: "Zero hidden style prompts or hidden negative filters",
  },
];

const MODEL_ENGINE_OPTIONS: ReadonlyArray<{
  value: StartFrameModelPreference;
  label: string;
}> = [
  { value: "auto", label: "Auto (Recommended)" },
  { value: "realvisxl_v5", label: "RealVisXL V5.0 (Photorealism)" },
  { value: "flux1_schnell", label: "FLUX.1-schnell (FP8)" },
  { value: "sdxl_turbo", label: "SDXL Turbo (Low VRAM)" },
];

const TIER_META: Record<HardwareTierId, TierDisplayMeta> = {
  tier_low_8g: {
    label: "Low VRAM (8 GB)",
    shortLabel: "8 GB Tier",
    autoModelLabel: "SDXL Turbo FP16",
    isLowVram: true,
  },
  tier_mid_12g: {
    label: "Mid VRAM (12 GB)",
    shortLabel: "12 GB Tier",
    autoModelLabel: "FLUX.1-schnell FP8",
    isLowVram: false,
  },
  tier_std_16g: {
    label: "Standard VRAM (16 GB)",
    shortLabel: "16 GB Tier",
    autoModelLabel: "FLUX.1-schnell FP8",
    isLowVram: false,
  },
  tier_pro_24g: {
    label: "Pro VRAM (24 GB+)",
    shortLabel: "24 GB+ Tier",
    autoModelLabel: "FLUX.1-schnell FP8",
    isLowVram: false,
  },
};

const NATIVE_SELECT_CLASSES = [
  "min-h-[44px] sm:min-h-[36px] w-full min-w-0 rounded-lg border border-white/[0.08] bg-[#0B0C10]",
  "px-2.5 py-1.5 text-xs font-medium text-[#ECEEF2] transition-colors",
  "enabled:hover:border-white/[0.16] enabled:hover:bg-[#14171F]",
  "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
  "disabled:cursor-not-allowed disabled:opacity-45",
].join(" ");

function isAspectRatio(value: string): value is AspectRatio {
  return ASPECT_RATIO_OPTIONS.some((option) => option.value === value);
}

function isStartFrameModelPreference(
  value: string,
): value is StartFrameModelPreference {
  return MODEL_ENGINE_OPTIONS.some((option) => option.value === value);
}

function isVisualStyle(value: string): value is VisualStyle {
  return VISUAL_STYLE_OPTIONS.some((option) => option.value === value);
}

function resolveInitialVisualStyle(activeShot: Shot | null): VisualStyle {
  const candidate = activeShot?.params?.visual_style;
  if (typeof candidate === "string" && isVisualStyle(candidate)) {
    return candidate;
  }
  return "custom_raw";
}

function resolveInitialSubtleFilmGrain(activeShot: Shot | null): boolean {
  return Boolean(activeShot?.params?.subtle_film_grain);
}

function clampIdentityWeight(value: number): number {
  if (!Number.isFinite(value)) {
    return DEFAULT_IDENTITY_WEIGHT;
  }
  const clamped = Math.min(
    MAX_IDENTITY_WEIGHT,
    Math.max(MIN_IDENTITY_WEIGHT, value),
  );
  return Math.round(clamped * 100) / 100;
}

function parseSeedInput(raw: string): number | null {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return null;
  }
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isFinite(parsed) || parsed < 0) {
    return null;
  }
  return Math.min(parsed, MAX_SEED_VALUE);
}

function generateRandomSeed(): number {
  return Math.floor(Math.random() * MAX_SEED_VALUE) + 1;
}

function resolveInitialSelectedRefs(
  activeShot: Shot | null,
  characterRefs: Asset[],
): string[] {
  const shotRefs = activeShot?.params.character_ref_asset_ids ?? [];
  if (shotRefs.length === 0) {
    return [];
  }
  const availableIds = new Set(characterRefs.map((asset) => asset.id));
  const unique: string[] = [];
  for (const id of shotRefs) {
    if (
      (availableIds.size === 0 || availableIds.has(id)) &&
      !unique.includes(id)
    ) {
      unique.push(id);
      if (unique.length >= MAX_CHARACTER_REFS) {
        break;
      }
    }
  }
  return unique;
}

function formatModelLabel(modelUsed: string): string {
  const lower = modelUsed.toLowerCase();
  if (lower.includes("realvis")) {
    return "RealVisXL V5.0";
  }
  if (lower.includes("flux")) {
    return "FLUX.1-schnell FP8";
  }
  if (lower.includes("sdxl")) {
    return "SDXL Turbo FP16";
  }
  return modelUsed;
}

function formatDimensions(width: number | null, height: number | null): string {
  if (
    typeof width === "number" &&
    typeof height === "number" &&
    Number.isFinite(width) &&
    Number.isFinite(height) &&
    width > 0 &&
    height > 0
  ) {
    return `${Math.round(width)} x ${Math.round(height)}`;
  }
  return "Unknown";
}

function formatCharacterRefCount(count: number): string {
  if (count === 1) {
    return "1 ref";
  }
  return `${count} refs`;
}

function normalizeModalError(
  error: unknown,
  kind: "generate" | "asset",
  fallbackMessage: string,
): ModalErrorState {
  if (error instanceof RigSlateApiError) {
    const isOom = error.errorCode === "CUDA_OOM";
    return {
      errorCode: error.errorCode,
      message: error.message || fallbackMessage,
      primaryAction: isOom
        ? "Retry with SDXL Turbo (8 GB Safe)"
        : error.primaryAction || (kind === "generate" ? "Retry Generation" : "Dismiss"),
      diagnosticDetails: error.diagnosticDetail ?? {
        error_code: error.errorCode,
        status: error.status,
        message: error.message,
        ...(error.suggestedFallback
          ? { suggested_fallback: error.suggestedFallback }
          : {}),
      },
      kind,
    };
  }

  if (error instanceof Error) {
    const plainMessage =
      error.message.trim().length > 0 ? error.message.trim() : fallbackMessage;
    return {
      errorCode:
        kind === "generate"
          ? "START_FRAME_GENERATION_FAILED"
          : "CHARACTER_REF_FAILED",
      message: plainMessage,
      primaryAction: kind === "generate" ? "Retry Generation" : "Dismiss",
      diagnosticDetails: {
        name: error.name,
        message: plainMessage,
        ...(error.stack ? { stack: error.stack } : {}),
      },
      kind,
    };
  }

  return {
    errorCode:
      kind === "generate"
        ? "START_FRAME_GENERATION_FAILED"
        : "CHARACTER_REF_FAILED",
    message: fallbackMessage,
    primaryAction: kind === "generate" ? "Retry Generation" : "Dismiss",
    diagnosticDetails: String(error),
    kind,
  };
}

export function StartFrameStudioModal({
  open,
  onClose,
  projectId,
  activeShot,
  activeTier,
  defaultAspectRatio,
  characterRefs,
  onUploadCharacterRef,
  onDeleteCharacterRef,
  onStartFrameGenerated,
}: StartFrameStudioModalProps): React.JSX.Element | null {
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const descriptionId = `${baseId}-description`;
  const formId = `${baseId}-form`;
  const promptId = `${baseId}-prompt`;
  const negativeToggleId = `${baseId}-negative-toggle`;
  const negativePanelId = `${baseId}-negative-panel`;
  const negativePromptId = `${baseId}-negative-prompt`;
  const aspectRatioId = `${baseId}-aspect-ratio`;
  const modelEngineId = `${baseId}-model-engine`;
  const visualStyleHeadingId = `${baseId}-visual-style-heading`;
  const filmGrainId = `${baseId}-film-grain`;
  const seedInputId = `${baseId}-seed`;
  const previewHeadingId = `${baseId}-preview-heading`;

  const dialogRef = useRef<HTMLDivElement | null>(null);
  const scrollBodyRef = useRef<HTMLDivElement | null>(null);
  const promptTextareaRef = useRef<HTMLTextAreaElement | null>(null);
  const styleRadioRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const abortControllerRef = useRef<AbortController | null>(null);
  const wasOpenRef = useRef<boolean>(false);
  const lastOpenShotIdRef = useRef<string | null | undefined>(
    open ? (activeShot?.id ?? null) : undefined,
  );

  const [prompt, setPrompt] = useState<string>(() => activeShot?.prompt ?? "");
  const [negativePrompt, setNegativePrompt] = useState<string>(
    () => activeShot?.negative_prompt ?? "",
  );
  const [negativeOpen, setNegativeOpen] = useState<boolean>(false);
  const [visualStyle, setVisualStyle] = useState<VisualStyle>(() =>
    resolveInitialVisualStyle(activeShot),
  );
  const [subtleFilmGrain, setSubtleFilmGrain] = useState<boolean>(() =>
    resolveInitialSubtleFilmGrain(activeShot),
  );
  const [aspectRatio, setAspectRatio] = useState<AspectRatio>(
    () => activeShot?.params.aspect_ratio ?? defaultAspectRatio,
  );
  const [modelPreference, setModelPreference] =
    useState<StartFrameModelPreference>("auto");
  const [seedInput, setSeedInput] = useState<string>("");
  const [selectedRefIds, setSelectedRefIds] = useState<string[]>(() =>
    resolveInitialSelectedRefs(activeShot, characterRefs),
  );
  const [identityWeight, setIdentityWeight] = useState<number>(
    DEFAULT_IDENTITY_WEIGHT,
  );

  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [uploadingRef, setUploadingRef] = useState<boolean>(false);
  const [deletingAssetId, setDeletingAssetId] = useState<string | null>(null);
  const [errorState, setErrorState] = useState<ModalErrorState | null>(null);
  const [generatedResult, setGeneratedResult] =
    useState<StartFrameGenerateResponse | null>(null);

  const availableRefIds = useMemo(
    () => new Set(characterRefs.map((asset) => asset.id)),
    [characterRefs],
  );

  const effectiveSelectedRefIds = useMemo(() => {
    if (availableRefIds.size === 0) {
      return selectedRefIds.slice(0, MAX_CHARACTER_REFS);
    }
    return selectedRefIds
      .filter((id) => availableRefIds.has(id))
      .slice(0, MAX_CHARACTER_REFS);
  }, [availableRefIds, selectedRefIds]);

  const tierInfo = TIER_META[activeTier];
  const activeVisualStyleHint =
    VISUAL_STYLE_OPTIONS.find((option) => option.value === visualStyle)?.hint ??
    "Zero hidden style prompts or hidden negative filters";
  const showAutoRealVisHint =
    modelPreference === "auto" && visualStyle === "live_action_realism";
  const resolvedAutoModelLabel = showAutoRealVisHint
    ? "RealVisXL V5.0"
    : tierInfo.autoModelLabel;
  const showLowVramFluxWarning =
    activeTier === "tier_low_8g" && modelPreference === "flux1_schnell";
  const resolvedEngineDisplay =
    modelPreference === "auto"
      ? resolvedAutoModelLabel
      : modelPreference === "realvisxl_v5"
        ? "RealVisXL V5.0"
        : modelPreference === "flux1_schnell"
          ? "FLUX.1-schnell FP8"
          : "SDXL Turbo FP16";

  const hasNegativePrompt = negativePrompt.trim().length > 0;
  const trimmedPrompt = prompt.trim();
  const canGenerate =
    projectId !== null &&
    trimmedPrompt.length > 0 &&
    !isGenerating &&
    !uploadingRef &&
    deletingAssetId === null;

  useEffect(() => {
    if (!open) {
      wasOpenRef.current = false;
      return;
    }

    if (wasOpenRef.current) {
      return;
    }
    wasOpenRef.current = true;

    const currentShotId = activeShot?.id ?? null;
    const shotChanged = lastOpenShotIdRef.current !== currentShotId;
    lastOpenShotIdRef.current = currentShotId;

    setErrorState(null);
    setGeneratedResult(null);
    setNegativeOpen(false);

    if (shotChanged) {
      setPrompt(activeShot?.prompt ?? "");
      setNegativePrompt(activeShot?.negative_prompt ?? "");
      setVisualStyle(resolveInitialVisualStyle(activeShot));
      setSubtleFilmGrain(resolveInitialSubtleFilmGrain(activeShot));
      setAspectRatio(activeShot?.params.aspect_ratio ?? defaultAspectRatio);
      setSelectedRefIds(resolveInitialSelectedRefs(activeShot, characterRefs));
      setSeedInput("");
      setIdentityWeight(DEFAULT_IDENTITY_WEIGHT);
      setModelPreference("auto");
    } else {
      setPrompt((current) =>
        current.trim().length === 0 ? (activeShot?.prompt ?? "") : current,
      );
      setSelectedRefIds((current) =>
        current.length === 0
          ? resolveInitialSelectedRefs(activeShot, characterRefs)
          : current,
      );
    }
  }, [open, activeShot, defaultAspectRatio, characterRefs]);

  useEffect(() => {
    if (!open) {
      return;
    }
    dialogRef.current?.focus();
  }, [open]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
    };
  }, []);

  const handleRequestClose = useCallback(() => {
    if (isGenerating) {
      return;
    }
    onClose();
  }, [isGenerating, onClose]);

  useEffect(() => {
    if (!open) {
      return;
    }

    const handleWindowKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      if (!isGenerating) {
        onClose();
      }
    };

    window.addEventListener("keydown", handleWindowKeyDown, true);
    return () => {
      window.removeEventListener("keydown", handleWindowKeyDown, true);
    };
  }, [open, isGenerating, onClose]);

  const handleDialogKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      handleRequestClose();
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

  const handleToggleSelectRef = useCallback((assetId: string) => {
    setSelectedRefIds((current) => {
      if (current.includes(assetId)) {
        return current.filter((id) => id !== assetId);
      }
      if (current.length >= MAX_CHARACTER_REFS) {
        return current;
      }
      return [...current, assetId];
    });
  }, []);

  const handleUploadRef = useCallback(
    async (file: File) => {
      setErrorState(null);
      setUploadingRef(true);
      try {
        const uploaded = await onUploadCharacterRef(file);
        setSelectedRefIds((current) => {
          if (current.includes(uploaded.id) || current.length >= MAX_CHARACTER_REFS) {
            return current;
          }
          return [...current, uploaded.id];
        });
      } catch (error: unknown) {
        setErrorState(
          normalizeModalError(
            error,
            "asset",
            "Unable to upload character reference portrait.",
          ),
        );
      } finally {
        setUploadingRef(false);
      }
    },
    [onUploadCharacterRef],
  );

  const handleDeleteRef = useCallback(
    async (assetId: string) => {
      setErrorState(null);
      setDeletingAssetId(assetId);
      try {
        await onDeleteCharacterRef(assetId);
        setSelectedRefIds((current) => current.filter((id) => id !== assetId));
      } catch (error: unknown) {
        setErrorState(
          normalizeModalError(
            error,
            "asset",
            "Unable to delete character reference portrait.",
          ),
        );
      } finally {
        setDeletingAssetId(null);
      }
    },
    [onDeleteCharacterRef],
  );

  const handleIdentityWeightChange = useCallback((weight: number) => {
    setIdentityWeight(clampIdentityWeight(weight));
  }, []);

  const handleAspectRatioChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const nextValue = event.target.value;
    if (isAspectRatio(nextValue)) {
      setAspectRatio(nextValue);
    }
  };

  const handleModelPreferenceChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const nextValue = event.target.value;
    if (isStartFrameModelPreference(nextValue)) {
      setModelPreference(nextValue);
    }
  };

  const handleVisualStyleKeyDown = (
    event: ReactKeyboardEvent<HTMLButtonElement>,
    index: number,
  ) => {
    if (isGenerating) {
      return;
    }
    let nextIndex: number | null = null;
    if (event.key === "ArrowRight" || event.key === "ArrowDown") {
      nextIndex = (index + 1) % VISUAL_STYLE_OPTIONS.length;
    } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
      nextIndex =
        (index - 1 + VISUAL_STYLE_OPTIONS.length) % VISUAL_STYLE_OPTIONS.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = VISUAL_STYLE_OPTIONS.length - 1;
    }
    if (nextIndex !== null) {
      const nextOption = VISUAL_STYLE_OPTIONS[nextIndex];
      if (nextOption) {
        event.preventDefault();
        setVisualStyle(nextOption.value);
        styleRadioRefs.current[nextIndex]?.focus();
      }
    }
  };

  const handleSeedInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const raw = event.target.value.trim();
    if (raw.length === 0) {
      setSeedInput("");
      return;
    }
    const parsed = Number.parseInt(raw, 10);
    if (Number.isFinite(parsed) && parsed >= 0) {
      setSeedInput(String(Math.min(parsed, MAX_SEED_VALUE)));
    }
  };

  const handleRandomizeSeed = () => {
    setSeedInput(String(generateRandomSeed()));
  };

  const executeGeneration = useCallback(
    async (overrides?: {
      model_preference?: StartFrameModelPreference;
      tier_override?: HardwareTierId | null;
    }) => {
      if (projectId === null) {
        setErrorState({
          errorCode: "NO_ACTIVE_PROJECT",
          message: "Create or select a project before generating a start frame.",
          primaryAction: "Dismiss",
          kind: "asset",
        });
        return;
      }

      const cleanedPrompt = prompt.trim();
      if (cleanedPrompt.length === 0) {
        setErrorState({
          errorCode: "VALIDATION_ERROR",
          message: "Enter a scene prompt describing the start frame to generate.",
          primaryAction: "Dismiss",
          kind: "asset",
        });
        promptTextareaRef.current?.focus();
        return;
      }

      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setErrorState(null);
      setIsGenerating(true);

      const resolvedPreference = overrides?.model_preference ?? modelPreference;
      const resolvedSubtleFilmGrain =
        visualStyle === "live_action_realism" ? subtleFilmGrain : false;
      const payload: StartFrameGenerateRequest = {
        prompt: cleanedPrompt,
        negative_prompt: negativePrompt.trim(),
        aspect_ratio: aspectRatio,
        seed: parseSeedInput(seedInput),
        character_ref_asset_ids: effectiveSelectedRefIds,
        identity_weight: clampIdentityWeight(identityWeight),
        model_preference: resolvedPreference,
        visual_style: visualStyle,
        subtle_film_grain: resolvedSubtleFilmGrain,
        shot_id: activeShot?.id ?? null,
      };

      if (overrides?.tier_override !== undefined) {
        payload.tier_override = overrides.tier_override;
      }

      try {
        const result = await generateStartFrame(
          projectId,
          payload,
          controller.signal,
        );
        if (controller.signal.aborted) {
          return;
        }
        setGeneratedResult(result);
        onStartFrameGenerated(result);
        scrollBodyRef.current?.scrollTo({ top: 0, behavior: "smooth" });
      } catch (error: unknown) {
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        setErrorState(
          normalizeModalError(
            error,
            "generate",
            "Local start-frame generation failed.",
          ),
        );
        scrollBodyRef.current?.scrollTo({ top: 0, behavior: "smooth" });
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        setIsGenerating(false);
      }
    },
    [
      activeShot?.id,
      aspectRatio,
      effectiveSelectedRefIds,
      identityWeight,
      modelPreference,
      negativePrompt,
      onStartFrameGenerated,
      projectId,
      prompt,
      seedInput,
      subtleFilmGrain,
      visualStyle,
    ],
  );

  const handleFormSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canGenerate) {
      return;
    }
    void executeGeneration();
  };

  const handlePromptKeyDown = (
    event: ReactKeyboardEvent<HTMLTextAreaElement>,
  ) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && canGenerate) {
      event.preventDefault();
      event.stopPropagation();
      void executeGeneration();
    }
  };

  const handleErrorAction = () => {
    if (!errorState) {
      return;
    }
    if (errorState.kind !== "generate") {
      setErrorState(null);
      return;
    }
    if (errorState.errorCode === "CUDA_OOM") {
      setModelPreference("sdxl_turbo");
      void executeGeneration({
        model_preference: "sdxl_turbo",
        tier_override: "tier_low_8g",
      });
      return;
    }
    void executeGeneration();
  };

  const handleGenerateAnother = () => {
    setGeneratedResult(null);
    setErrorState(null);
    if (seedInput.trim().length > 0) {
      setSeedInput(String(generateRandomSeed()));
    }
    promptTextareaRef.current?.focus();
  };

  if (!open) {
    return null;
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#050608]/85 p-2.5 backdrop-blur-md sm:p-6"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !isGenerating) {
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
        className="flex max-h-[92vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#111318] text-[#ECEEF2] shadow-2xl outline-none"
      >
        <header className="flex shrink-0 items-center justify-between gap-3 border-b border-white/[0.06] bg-[#111318] px-4 py-3.5 sm:px-5">
          <div className="flex min-w-0 flex-wrap items-center gap-2.5">
            <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[#E5A00D]/30 bg-[#E5A00D]/12 text-[#E5A00D]">
              <Aperture className="h-3.5 w-3.5" aria-hidden="true" />
            </span>
            <h2
              id={titleId}
              className="truncate text-sm font-semibold tracking-[-0.01em] text-[#ECEEF2]"
            >
              Local Start-Frame Studio
            </h2>
            <Badge
              tone="neutral"
              mono
              className="rounded-full border-white/[0.08] bg-white/[0.04] text-[#C8CEDB]"
            >
              {tierInfo.shortLabel}
            </Badge>
            {activeShot && (
              <Badge
                tone="accent"
                className="max-w-[200px] rounded-full border-[#E05A2B]/35 bg-[#E05A2B]/12"
              >
                <span className="truncate">{activeShot.title}</span>
              </Badge>
            )}
            <p id={descriptionId} className="sr-only">
              Generate a reference start frame locally with optional character identity locking
              before animating camera motion.
            </p>
          </div>

          <Button
            variant="ghost"
            size="sm"
            onClick={handleRequestClose}
            disabled={isGenerating}
            aria-label="Close start-frame studio"
            className="min-h-[44px] min-w-[44px] shrink-0 rounded-lg px-2 text-[#9AA0AE] hover:bg-white/[0.06] hover:text-[#ECEEF2] sm:min-h-[32px] sm:min-w-[32px]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </Button>
        </header>

        <div
          ref={scrollBodyRef}
          className="min-h-0 flex-1 overflow-x-hidden overflow-y-auto"
        >
          {(projectId === null || errorState !== null) && (
            <div className="space-y-3 border-b border-white/[0.06] px-4 py-3.5 sm:px-5">
              {projectId === null && (
                <div
                  role="status"
                  className="flex items-start gap-2.5 rounded-xl border border-[#E2A93B]/35 bg-[#1E1910] px-3.5 py-2.5 text-xs text-[#F0C05E]"
                >
                  <AlertTriangle
                    className="mt-0.5 h-4 w-4 shrink-0 text-[#E2A93B]"
                    aria-hidden="true"
                  />
                  <span>
                    Select or create a project before generating a local start frame.
                  </span>
                </div>
              )}

              {errorState && (
                <ErrorBanner
                  errorCode={errorState.errorCode}
                  message={errorState.message}
                  primaryAction={errorState.primaryAction}
                  onAction={handleErrorAction}
                  actionDisabled={isGenerating}
                  onDismiss={() => setErrorState(null)}
                  diagnosticDetails={errorState.diagnosticDetails}
                />
              )}
            </div>
          )}

          <form
            id={formId}
            onSubmit={handleFormSubmit}
            className="grid min-w-0 grid-cols-1 lg:grid-cols-[minmax(0,1.08fr)_minmax(0,0.92fr)]"
            noValidate
          >
            <div className="min-w-0 space-y-4 p-4 sm:p-5 lg:border-r lg:border-white/[0.06]">
              {isGenerating && generatedResult && (
                <div
                  role="status"
                  aria-live="polite"
                  className="flex items-start gap-3 rounded-xl border border-[#E05A2B]/40 border-l-[3px] border-l-[#E05A2B] bg-[#0B0C10] px-3.5 py-3"
                >
                  <Loader2
                    className="mt-0.5 h-4 w-4 shrink-0 animate-spin text-[#E05A2B]"
                    aria-hidden="true"
                  />
                  <div className="min-w-0 space-y-1">
                    <p className="text-xs font-semibold text-[#ECEEF2]">
                      Generating start frame locally... VRAM will be freed for video sampling.
                    </p>
                    <p className="font-mono-tabular text-[11px] text-[#8C93A3]">
                      {aspectRatio} / {resolvedEngineDisplay} /{" "}
                      {formatCharacterRefCount(effectiveSelectedRefIds.length)}
                    </p>
                  </div>
                </div>
              )}

              {generatedResult ? (
                <section
                  aria-labelledby={previewHeadingId}
                  className="min-w-0 overflow-hidden rounded-xl border border-[#3FB97C]/35 bg-[#08090C]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] bg-[#0B0C10] px-3.5 py-2.5">
                    <div className="flex min-w-0 items-center gap-2">
                      <CheckCircle2
                        className="h-4 w-4 shrink-0 text-[#3FB97C]"
                        aria-hidden="true"
                      />
                      <h3
                        id={previewHeadingId}
                        className="truncate text-xs font-semibold tracking-[0.01em] text-[#ECEEF2]"
                      >
                        {activeShot
                          ? `Start Frame Applied to ${activeShot.title}`
                          : "Start Frame Generated"}
                      </h3>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      {generatedResult.evicted_previous_models ? (
                        <Badge
                          tone="ready"
                          dot
                          title="Previous GPU models were evicted from VRAM to maintain memory headroom"
                          className="rounded-full"
                        >
                          VRAM Evicted
                        </Badge>
                      ) : (
                        <Badge
                          tone="neutral"
                          className="rounded-full border-white/[0.08] bg-white/[0.04]"
                        >
                          VRAM Retained
                        </Badge>
                      )}
                      <Badge
                        tone="neutral"
                        mono
                        className="rounded-full border-white/[0.08] bg-white/[0.04] text-[#9AA0AE]"
                      >
                        {TIER_META[generatedResult.tier_profile].shortLabel}
                      </Badge>
                    </div>
                  </div>

                  <div className="relative flex aspect-video w-full items-center justify-center bg-[#08090C] p-3">
                    <img
                      src={generatedResult.asset.media_url}
                      alt={`Generated start frame (${formatDimensions(
                        generatedResult.asset.width,
                        generatedResult.asset.height,
                      )})`}
                      className="max-h-full max-w-full rounded-lg object-contain"
                    />
                  </div>

                  <dl className="grid grid-cols-2 divide-y divide-white/[0.06] border-t border-white/[0.06] bg-[#0B0C10] sm:grid-cols-4 sm:divide-x sm:divide-y-0">
                    <div className="min-w-0 px-3 py-2.5">
                      <dt className="text-[10px] font-medium uppercase tracking-[0.08em] text-[#7D8596]">
                        Model
                      </dt>
                      <dd
                        className="mt-0.5 truncate text-xs font-semibold text-[#ECEEF2]"
                        title={generatedResult.model_used}
                      >
                        {formatModelLabel(generatedResult.model_used)}
                      </dd>
                      {formatModelLabel(generatedResult.model_used) !==
                        generatedResult.model_used && (
                        <dd className="font-mono-tabular truncate text-[10px] text-[#8C93A3]">
                          {generatedResult.model_used}
                        </dd>
                      )}
                    </div>

                    <div className="min-w-0 px-3 py-2.5">
                      <dt className="text-[10px] font-medium uppercase tracking-[0.08em] text-[#7D8596]">
                        Dimensions
                      </dt>
                      <dd className="font-mono-tabular mt-0.5 truncate text-xs font-semibold text-[#ECEEF2]">
                        {formatDimensions(
                          generatedResult.asset.width,
                          generatedResult.asset.height,
                        )}
                      </dd>
                    </div>

                    <div className="min-w-0 px-3 py-2.5">
                      <dt className="text-[10px] font-medium uppercase tracking-[0.08em] text-[#7D8596]">
                        Seed
                      </dt>
                      <dd className="font-mono-tabular mt-0.5 truncate text-xs font-semibold text-[#ECEEF2]">
                        {generatedResult.seed}
                      </dd>
                    </div>

                    <div className="min-w-0 px-3 py-2.5">
                      <dt className="text-[10px] font-medium uppercase tracking-[0.08em] text-[#7D8596]">
                        Character Refs
                      </dt>
                      <dd className="font-mono-tabular mt-0.5 truncate text-xs font-semibold text-[#ECEEF2]">
                        {formatCharacterRefCount(generatedResult.character_ref_count)}
                      </dd>
                    </div>
                  </dl>

                  <div className="flex flex-col-reverse gap-2 border-t border-white/[0.06] bg-[#0B0C10]/80 px-3.5 py-2.5 sm:flex-row sm:items-center sm:justify-end">
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={isGenerating}
                      onClick={handleGenerateAnother}
                      leftIcon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
                      className="rounded-lg border-white/[0.1] bg-[#14171F] hover:border-white/[0.18] hover:bg-[#1C202B]"
                    >
                      Generate Another
                    </Button>
                    <Button
                      variant="primary"
                      size="sm"
                      disabled={isGenerating}
                      onClick={handleRequestClose}
                      leftIcon={<ImageIcon className="h-3.5 w-3.5" aria-hidden="true" />}
                      className="rounded-lg"
                    >
                      Use on Stage &amp; Close
                    </Button>
                  </div>
                </section>
              ) : (
                <div className="relative flex aspect-video w-full flex-col items-center justify-center overflow-hidden rounded-xl border border-white/[0.08] bg-[#08090C] p-6 text-center">
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute left-3.5 top-3.5 h-3 w-3 border-l border-t border-white/[0.14]"
                  />
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute right-3.5 top-3.5 h-3 w-3 border-r border-t border-white/[0.14]"
                  />
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute bottom-3.5 left-3.5 h-3 w-3 border-b border-l border-white/[0.14]"
                  />
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute bottom-3.5 right-3.5 h-3 w-3 border-b border-r border-white/[0.14]"
                  />

                  <span className="font-mono-tabular pointer-events-none absolute left-3.5 top-3.5 ml-3 mt-1 rounded-full border border-white/[0.08] bg-[#111318]/80 px-2 py-0.5 text-[10px] text-[#8C93A3]">
                    {aspectRatio}
                  </span>

                  {isGenerating ? (
                    <div
                      role="status"
                      aria-live="polite"
                      className="flex max-w-sm flex-col items-center gap-3"
                    >
                      <div className="flex h-11 w-11 items-center justify-center rounded-full border border-[#E05A2B]/35 bg-[#E05A2B]/12">
                        <Loader2
                          className="h-5 w-5 animate-spin text-[#E05A2B]"
                          aria-hidden="true"
                        />
                      </div>
                      <div className="space-y-1">
                        <p className="text-xs font-semibold text-[#ECEEF2]">
                          Generating start frame locally... VRAM will be freed for video sampling.
                        </p>
                        <p className="font-mono-tabular text-[11px] text-[#8C93A3]">
                          {aspectRatio} / {resolvedEngineDisplay} /{" "}
                          {formatCharacterRefCount(effectiveSelectedRefIds.length)}
                        </p>
                      </div>
                    </div>
                  ) : (
                    <div className="flex max-w-xs flex-col items-center gap-2.5">
                      <div
                        className="flex h-11 w-11 items-center justify-center rounded-full border border-white/[0.08] bg-white/[0.03] text-[#7D8596]"
                        aria-hidden="true"
                      >
                        <ImageIcon className="h-4.5 w-4.5" />
                      </div>
                      <div className="space-y-1">
                        <p className="text-xs font-medium text-[#C8CEDB]">
                          Start-Frame Preview Stage
                        </p>
                        <p className="text-[11px] leading-relaxed text-[#7D8596]">
                          Synthesized stills render here at full framing with seed and VRAM
                          telemetry.
                        </p>
                      </div>
                    </div>
                  )}
                </div>
              )}

              <CharacterRefBank
                characterRefs={characterRefs}
                selectedRefIds={effectiveSelectedRefIds}
                onToggleSelectRef={handleToggleSelectRef}
                onUploadRef={handleUploadRef}
                onDeleteRef={handleDeleteRef}
                identityWeight={identityWeight}
                onIdentityWeightChange={handleIdentityWeightChange}
                uploading={uploadingRef}
                deletingAssetId={deletingAssetId}
                disabled={isGenerating || projectId === null}
                maxSelection={MAX_CHARACTER_REFS}
              />
            </div>

            <div className="min-w-0 divide-y divide-white/[0.06] border-t border-white/[0.06] lg:border-t-0">
              <section className="min-w-0 space-y-3 p-4 sm:p-5">
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <label
                      htmlFor={promptId}
                      className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]"
                    >
                      Scene Prompt
                      <span className="ml-1 text-[#E05A2B]" aria-hidden="true">
                        *
                      </span>
                    </label>
                    <span
                      className={[
                        "font-mono-tabular text-[11px]",
                        prompt.length >= MAX_PROMPT_LENGTH
                          ? "text-[#F0C05E]"
                          : "text-[#7D8596]",
                      ].join(" ")}
                    >
                      {prompt.length} / {MAX_PROMPT_LENGTH} chars
                    </span>
                  </div>

                  <textarea
                    ref={promptTextareaRef}
                    id={promptId}
                    rows={4}
                    required
                    maxLength={MAX_PROMPT_LENGTH}
                    value={prompt}
                    disabled={isGenerating}
                    onChange={(event) => setPrompt(event.target.value)}
                    onKeyDown={handlePromptKeyDown}
                    placeholder="Describe framing, subject, wardrobe, lighting, lens character, and environment..."
                    className={[
                      "min-h-[104px] w-full min-w-0 resize-y rounded-xl border border-white/[0.08] bg-[#0B0C10] px-3.5 py-2.5",
                      "text-xs leading-relaxed text-[#ECEEF2] placeholder:text-[#7D8596]",
                      "transition-colors enabled:hover:border-white/[0.16]",
                      "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                      "disabled:cursor-not-allowed disabled:opacity-45",
                    ].join(" ")}
                  />
                </div>

                <div className="rounded-xl border border-white/[0.07] bg-[#0B0C10]/75">
                  <button
                    id={negativeToggleId}
                    type="button"
                    aria-expanded={negativeOpen}
                    aria-controls={negativePanelId}
                    disabled={isGenerating}
                    onClick={() => setNegativeOpen((prev) => !prev)}
                    className={[
                      "flex min-h-[44px] w-full items-center justify-between gap-2 rounded-xl px-3 py-1.5 text-left sm:min-h-[34px]",
                      "text-[11px] font-medium text-[#9AA0AE] transition-colors",
                      "enabled:hover:bg-white/[0.04] enabled:hover:text-[#ECEEF2]",
                      "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                      "disabled:cursor-not-allowed disabled:opacity-45",
                    ].join(" ")}
                  >
                    <span className="flex items-center gap-1.5">
                      {negativeOpen ? (
                        <ChevronDown
                          className="h-3.5 w-3.5 shrink-0"
                          aria-hidden="true"
                        />
                      ) : (
                        <ChevronRight
                          className="h-3.5 w-3.5 shrink-0"
                          aria-hidden="true"
                        />
                      )}
                      <span>Negative Prompt</span>
                    </span>
                    {hasNegativePrompt && (
                      <Badge
                        tone="neutral"
                        mono
                        className="rounded-full border-white/[0.08] bg-white/[0.05]"
                      >
                        Set
                      </Badge>
                    )}
                  </button>

                  {negativeOpen && (
                    <div
                      id={negativePanelId}
                      role="region"
                      aria-labelledby={negativeToggleId}
                      className="space-y-1.5 border-t border-white/[0.06] p-3"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <label
                          htmlFor={negativePromptId}
                          className="text-[11px] font-medium text-[#8C93A3]"
                        >
                          Elements to exclude
                        </label>
                        <span className="font-mono-tabular text-[10px] text-[#7D8596]">
                          {negativePrompt.length} / {MAX_NEGATIVE_PROMPT_LENGTH}
                        </span>
                      </div>
                      <textarea
                        id={negativePromptId}
                        rows={2}
                        maxLength={MAX_NEGATIVE_PROMPT_LENGTH}
                        value={negativePrompt}
                        disabled={isGenerating}
                        onChange={(event) => setNegativePrompt(event.target.value)}
                        onKeyDown={handlePromptKeyDown}
                        placeholder="Artifacts to avoid (blur, extra fingers, distorted face, text watermark, oversaturation)..."
                        className={[
                          "min-h-[64px] w-full min-w-0 resize-y rounded-lg border border-white/[0.08] bg-[#08090C] px-3 py-2",
                          "text-xs leading-relaxed text-[#ECEEF2] placeholder:text-[#7D8596]",
                          "transition-colors enabled:hover:border-white/[0.16]",
                          "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                          "disabled:cursor-not-allowed disabled:opacity-45",
                        ].join(" ")}
                      />
                    </div>
                  )}
                </div>
              </section>

              <section
                aria-labelledby={visualStyleHeadingId}
                className="min-w-0 space-y-3 p-4 sm:p-5"
              >
                <div className="space-y-1.5">
                  <span
                    id={visualStyleHeadingId}
                    className="block text-[11px] font-semibold uppercase tracking-[0.08em] text-[#ECEEF2]"
                  >
                    Visual Style
                  </span>

                  <div
                    role="radiogroup"
                    aria-label="Visual Style"
                    data-testid="startframe-visual-style-group"
                    className="grid grid-cols-2 gap-1.5"
                  >
                    {VISUAL_STYLE_OPTIONS.map((option, index) => {
                      const selected = visualStyle === option.value;
                      const isLastOdd = index === VISUAL_STYLE_OPTIONS.length - 1;
                      return (
                        <button
                          key={option.value}
                          ref={(node) => {
                            styleRadioRefs.current[index] = node;
                          }}
                          type="button"
                          role="radio"
                          aria-checked={selected}
                          tabIndex={selected ? 0 : -1}
                          data-testid={`startframe-style-${option.value}`}
                          disabled={isGenerating}
                          onClick={() => setVisualStyle(option.value)}
                          onKeyDown={(event) => handleVisualStyleKeyDown(event, index)}
                          className={[
                            "flex min-h-[44px] sm:min-h-[36px] min-w-0 items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-xs font-medium transition-colors",
                            "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                            "disabled:cursor-not-allowed disabled:opacity-45",
                            isLastOdd ? "col-span-2" : "",
                            selected
                              ? "border-[#E5A00D]/65 bg-[#E5A00D]/14 text-[#F2F4F8] shadow-sm"
                              : "border-white/[0.08] bg-[#0B0C10] text-[#B5BCCB] enabled:hover:border-white/[0.16] enabled:hover:bg-[#14171F] enabled:hover:text-[#ECEEF2]",
                          ]
                            .filter(Boolean)
                            .join(" ")}
                        >
                          <span
                            aria-hidden="true"
                            className={[
                              "h-2 w-2 shrink-0 rounded-full border transition-colors",
                              selected
                                ? "border-[#E5A00D] bg-[#E5A00D]"
                                : "border-white/25 bg-transparent",
                            ].join(" ")}
                          />
                          <span className="truncate">{option.label}</span>
                        </button>
                      );
                    })}
                  </div>

                  <p className="text-[11px] leading-relaxed text-[#9AA0AE]">
                    {activeVisualStyleHint}
                  </p>
                </div>

                {visualStyle === "live_action_realism" && (
                  <label
                    htmlFor={filmGrainId}
                    className={[
                      "flex min-h-[44px] sm:min-h-[38px] items-center justify-between gap-3 rounded-xl border border-white/[0.08] bg-[#0B0C10] px-3 py-2 text-xs text-[#ECEEF2] transition-colors",
                      isGenerating
                        ? "cursor-not-allowed opacity-45"
                        : "cursor-pointer hover:border-white/[0.16] hover:bg-[#14171F]",
                    ].join(" ")}
                  >
                    <span className="min-w-0 select-none">
                      <span className="block font-medium leading-tight">
                        Subtle 35mm Film Grain
                      </span>
                      <span className="mt-0.5 block text-[11px] leading-snug text-[#9AA0AE]">
                        Adds light photochemical grain to photorealistic stills
                      </span>
                    </span>
                    <input
                      id={filmGrainId}
                      type="checkbox"
                      data-testid="startframe-film-grain-toggle"
                      aria-label="Subtle 35mm Film Grain"
                      checked={subtleFilmGrain}
                      disabled={isGenerating}
                      onChange={(event) => setSubtleFilmGrain(event.target.checked)}
                      className={[
                        "h-4 w-4 shrink-0 cursor-pointer rounded border-white/20 bg-[#171A21] accent-[#E5A00D]",
                        "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]",
                        "disabled:cursor-not-allowed",
                      ].join(" ")}
                    />
                  </label>
                )}
              </section>

              <section className="min-w-0 space-y-3.5 p-4 sm:p-5">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="min-w-0 space-y-1.5">
                    <label
                      htmlFor={aspectRatioId}
                      className="block text-xs font-medium text-[#C8CEDB]"
                    >
                      Aspect Ratio
                    </label>
                    <select
                      id={aspectRatioId}
                      value={aspectRatio}
                      disabled={isGenerating}
                      onChange={handleAspectRatioChange}
                      style={{ colorScheme: "dark" }}
                      className={`font-mono-tabular ${NATIVE_SELECT_CLASSES}`}
                    >
                      {ASPECT_RATIO_OPTIONS.map((option) => (
                        <option
                          key={option.value}
                          value={option.value}
                          className="bg-[#111318] text-[#ECEEF2]"
                        >
                          {option.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="min-w-0 space-y-1.5">
                    <label
                      htmlFor={modelEngineId}
                      className="block text-xs font-medium text-[#C8CEDB]"
                    >
                      Model Engine
                    </label>
                    <select
                      id={modelEngineId}
                      value={modelPreference}
                      disabled={isGenerating}
                      onChange={handleModelPreferenceChange}
                      style={{ colorScheme: "dark" }}
                      className={NATIVE_SELECT_CLASSES}
                    >
                      {MODEL_ENGINE_OPTIONS.map((option) => (
                        <option
                          key={option.value}
                          value={option.value}
                          className="bg-[#111318] text-[#ECEEF2]"
                        >
                          {option.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {showAutoRealVisHint && (
                  <p
                    data-testid="startframe-auto-realvis-hint"
                    className="rounded-lg border border-[#E5A00D]/30 bg-[#E5A00D]/[0.08] px-3 py-2 text-[11px] font-medium leading-snug text-[#F3C65F]"
                  >
                    Auto selects RealVisXL V5.0 for photorealistic 35mm stills.
                  </p>
                )}

                <div className="flex flex-wrap items-start gap-2.5 rounded-xl border border-white/[0.06] bg-[#0B0C10]/80 px-3 py-2.5 text-[11px] leading-relaxed text-[#9AA0AE]">
                  <Cpu
                    className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#8C93A3]"
                    aria-hidden="true"
                  />
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <p>
                      8 GB GPUs automatically select SDXL Turbo FP16 while 12 GB+ GPUs select
                      FLUX.1-schnell FP8.
                    </p>
                    <p className="font-mono-tabular text-[#C8CEDB]">
                      Active tier: {tierInfo.label}
                      {modelPreference === "auto"
                        ? ` -> ${resolvedAutoModelLabel}`
                        : ` (manual override: ${resolvedEngineDisplay})`}
                    </p>
                  </div>
                </div>

                {showLowVramFluxWarning && (
                  <div
                    role="alert"
                    className="flex flex-col gap-2.5 rounded-xl border border-[#E2A93B]/40 border-l-[3px] border-l-[#E2A93B] bg-[#1E1910] px-3.5 py-3 text-xs sm:flex-row sm:items-start sm:justify-between"
                  >
                    <div className="flex min-w-0 items-start gap-2.5">
                      <AlertTriangle
                        className="mt-0.5 h-4 w-4 shrink-0 text-[#E2A93B]"
                        aria-hidden="true"
                      />
                      <div className="min-w-0 space-y-0.5">
                        <p className="font-semibold text-[#F0C05E]">
                          VRAM Warning: FLUX.1-schnell FP8 requires 12 GB+ VRAM
                        </p>
                        <p className="leading-relaxed text-[#ECEEF2]/90">
                          Your active hardware tier is Low VRAM (8 GB). Running FLUX.1-schnell FP8
                          may exceed available GPU memory and trigger CUDA_OOM. Use Auto
                          (Recommended) or SDXL Turbo (Low VRAM) for reliable local generation.
                        </p>
                      </div>
                    </div>

                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={isGenerating}
                      onClick={() => setModelPreference("sdxl_turbo")}
                      className="shrink-0 rounded-lg border-white/[0.12] bg-[#14171F] hover:bg-[#1C202B]"
                    >
                      Use SDXL Turbo
                    </Button>
                  </div>
                )}

                <div className="space-y-1.5">
                  <label
                    htmlFor={seedInputId}
                    className="block text-xs font-medium text-[#C8CEDB]"
                  >
                    Seed (Optional)
                  </label>
                  <div className="flex items-center gap-2">
                    <input
                      id={seedInputId}
                      type="number"
                      inputMode="numeric"
                      min={0}
                      max={MAX_SEED_VALUE}
                      step={1}
                      disabled={isGenerating}
                      value={seedInput}
                      onChange={handleSeedInputChange}
                      placeholder="Random"
                      className={[
                        "font-mono-tabular min-h-[44px] min-w-0 flex-1 rounded-lg border border-white/[0.08] bg-[#0B0C10] px-3 text-xs text-[#ECEEF2] placeholder:text-[#7D8596] sm:min-h-[36px]",
                        "transition-colors enabled:hover:border-white/[0.16]",
                        "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B] focus-visible:ring-1 focus-visible:ring-[#ECEEF2]",
                        "disabled:cursor-not-allowed disabled:opacity-45",
                      ].join(" ")}
                    />
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={isGenerating}
                      onClick={handleRandomizeSeed}
                      aria-label="Randomize seed"
                      leftIcon={<Shuffle className="h-3.5 w-3.5" aria-hidden="true" />}
                      className="shrink-0 rounded-lg border-white/[0.1] bg-[#14171F] hover:border-white/[0.18] hover:bg-[#1C202B]"
                    >
                      Randomize
                    </Button>
                  </div>
                  <p className="text-[11px] text-[#7D8596]">
                    Leave blank for a random seed, or set an integer from 0 to 2147483647 to
                    reproduce framing.
                  </p>
                </div>
              </section>
            </div>
          </form>
        </div>

        <footer className="flex shrink-0 flex-col-reverse gap-2 border-t border-white/[0.06] bg-[#0B0C10] px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-5">
          <p className="font-mono-tabular truncate text-[11px] text-[#8C93A3]">
            {resolvedEngineDisplay} / {aspectRatio} /{" "}
            {formatCharacterRefCount(effectiveSelectedRefIds.length)}
          </p>

          <div className="flex flex-col-reverse gap-2 sm:flex-row sm:items-center">
            <Button
              variant="secondary"
              size="md"
              disabled={isGenerating}
              onClick={handleRequestClose}
              className="rounded-lg border-white/[0.1] bg-[#14171F] hover:border-white/[0.18] hover:bg-[#1C202B]"
            >
              {generatedResult ? "Done / Close" : "Cancel"}
            </Button>

            <Button
              type="submit"
              form={formId}
              variant="primary"
              size="md"
              loading={isGenerating}
              disabled={!canGenerate}
              leftIcon={<Camera className="h-4 w-4" aria-hidden="true" />}
              className="rounded-lg"
            >
              Generate Start Frame
            </Button>
          </div>
        </footer>
      </div>
    </div>
  );
}
