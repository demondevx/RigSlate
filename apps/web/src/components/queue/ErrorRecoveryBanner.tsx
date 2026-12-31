import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  X,
} from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import type { HardwareTierId } from "../../types/api";

export interface RecoveryErrorInput {
  error_code: string;
  message?: string | null;
  primary_action?: string | null;
  suggested_fallback?: Record<string, unknown> | null;
  diagnostic_detail?: string | Record<string, unknown> | null;
}

export interface ErrorRecoveryBannerProps {
  error: RecoveryErrorInput;
  onRetryLowerTier?: (
    fallbackTier: HardwareTierId,
    suggestedFallback?: Record<string, unknown> | null,
  ) => void;
  onRestartEngine?: () => void;
  onOpenModels?: (modelId?: string) => void;
  onCopyInstallCommand?: (command: string) => void;
  onOpenStorageSettings?: () => void;
  onRetryDownload?: (modelId?: string) => void;
  onFallbackAction?: () => void;
  onDismiss?: () => void;
  actionDisabled?: boolean;
  className?: string;
}

type KnownRecoveryCode =
  | "CUDA_OOM"
  | "ENGINE_DISCONNECTED"
  | "MODEL_MISSING"
  | "NODE_MISSING"
  | "DISK_LOW"
  | "CHECKSUM_MISMATCH"
  | "PRESET_CONFLICT";

const VALID_TIERS: readonly HardwareTierId[] = [
  "tier_low_8g",
  "tier_mid_12g",
  "tier_std_16g",
  "tier_pro_24g",
];

const ENGINE_DISCONNECTED_MESSAGE =
  "Local inference engine on 127.0.0.1:8188 is not responding.";
const DISK_LOW_MESSAGE =
  "Less than 2 GB free on project drive. Free space or change storage path.";
const CHECKSUM_MISMATCH_MESSAGE =
  "Downloaded weight failed SHA-256 verification and was discarded.";
const CUDA_OOM_FALLBACK_MESSAGE =
  "GPU ran out of memory at 720p (Standard). VRAM cache has been cleared.";
const PRESET_CONFLICT_FALLBACK_MESSAGE =
  "A custom camera preset with this identifier already exists. Choose a unique preset ID.";

function isHardwareTierId(value: unknown): value is HardwareTierId {
  for (const tier of VALID_TIERS) {
    if (value === tier) {
      return true;
    }
  }
  return false;
}

function readNonEmptyString(value: unknown): string | null {
  if (typeof value !== "string") {
    return null;
  }
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function looksLikeRawTraceback(text: string): boolean {
  return (
    text.includes("Traceback (most recent call last)") ||
    /^\s*File ".*", line \d+/m.test(text) ||
    /\b(?:RuntimeError|ValueError|OSError|KeyError|TypeError):\s/.test(text)
  );
}

function extractFallbackTier(
  suggestedFallback: Record<string, unknown> | null | undefined,
): HardwareTierId {
  if (!suggestedFallback) {
    return "tier_low_8g";
  }
  const candidates = [
    suggestedFallback["tier_override"],
    suggestedFallback["tier_profile"],
    suggestedFallback["next_tier"],
  ];
  for (const candidate of candidates) {
    if (isHardwareTierId(candidate)) {
      return candidate;
    }
  }
  return "tier_low_8g";
}

function extractModelId(
  suggestedFallback: Record<string, unknown> | null | undefined,
): string | undefined {
  if (!suggestedFallback) {
    return undefined;
  }
  return (
    readNonEmptyString(suggestedFallback["model_id"]) ??
    readNonEmptyString(suggestedFallback["filename"]) ??
    undefined
  );
}

function extractInstallCommand(error: RecoveryErrorInput, fallbackMessage: string): string {
  if (typeof error.diagnostic_detail === "string") {
    const trimmed = error.diagnostic_detail.trim();
    if (trimmed.length > 0) {
      return trimmed;
    }
  } else if (error.diagnostic_detail && typeof error.diagnostic_detail === "object") {
    const fromDiagnostic =
      readNonEmptyString(error.diagnostic_detail["install_command"]) ??
      readNonEmptyString(error.diagnostic_detail["command"]);
    if (fromDiagnostic) {
      return fromDiagnostic;
    }
  }

  const fromFallback =
    readNonEmptyString(error.suggested_fallback?.["install_command"]) ??
    readNonEmptyString(error.suggested_fallback?.["command"]);
  if (fromFallback) {
    return fromFallback;
  }

  return fallbackMessage;
}

function resolvePlainMessage(error: RecoveryErrorInput): string {
  const rawMessage = readNonEmptyString(error.message);
  const safeRawMessage =
    rawMessage && !looksLikeRawTraceback(rawMessage) ? rawMessage : null;

  switch (error.error_code as KnownRecoveryCode | string) {
    case "CUDA_OOM":
      return safeRawMessage ?? CUDA_OOM_FALLBACK_MESSAGE;

    case "ENGINE_DISCONNECTED":
      return ENGINE_DISCONNECTED_MESSAGE;

    case "MODEL_MISSING": {
      if (safeRawMessage) {
        return safeRawMessage;
      }
      const missingName =
        readNonEmptyString(error.suggested_fallback?.["filename"]) ??
        readNonEmptyString(error.suggested_fallback?.["model_id"]);
      if (missingName) {
        return `Required model or camera LoRA ${missingName} is not downloaded.`;
      }
      return "Required model or camera LoRA weight is not downloaded.";
    }

    case "NODE_MISSING": {
      if (safeRawMessage) {
        return safeRawMessage;
      }
      const missingNode =
        readNonEmptyString(error.suggested_fallback?.["missing_node"]) ??
        readNonEmptyString(error.suggested_fallback?.["node"]);
      if (missingNode) {
        return `External ComfyUI is missing required node ${missingNode}.`;
      }
      return "External ComfyUI is missing a required custom node.";
    }

    case "DISK_LOW":
      return DISK_LOW_MESSAGE;

    case "CHECKSUM_MISMATCH":
      return CHECKSUM_MISMATCH_MESSAGE;

    case "PRESET_CONFLICT":
      return safeRawMessage ?? PRESET_CONFLICT_FALLBACK_MESSAGE;

    default:
      return (
        safeRawMessage ??
        "An unexpected studio error occurred. Inspect diagnostic details and retry."
      );
  }
}

function buildDiagnosticDetails(
  error: RecoveryErrorInput,
  resolvedMessage: string,
): string | Record<string, unknown> {
  const rawMessage = readNonEmptyString(error.message);
  const detail = error.diagnostic_detail;

  if (typeof detail === "string" && detail.trim().length > 0) {
    const trimmedDetail = detail.trim();
    if (
      rawMessage &&
      rawMessage !== resolvedMessage &&
      !trimmedDetail.includes(rawMessage)
    ) {
      return `${rawMessage}\n${trimmedDetail}`;
    }
    return trimmedDetail;
  }

  if (detail && typeof detail === "object") {
    if (rawMessage && rawMessage !== resolvedMessage && !("raw_message" in detail)) {
      return {
        ...detail,
        raw_message: rawMessage,
      };
    }
    return detail;
  }

  const payload: Record<string, unknown> = {
    error_code: error.error_code,
    message: rawMessage ?? resolvedMessage,
  };
  if (error.suggested_fallback) {
    payload["suggested_fallback"] = error.suggested_fallback;
  }
  return payload;
}

function serializeDiagnostics(
  errorCode: string,
  message: string,
  diagnosticDetails: string | Record<string, unknown>,
): string {
  if (typeof diagnosticDetails === "string" && diagnosticDetails.trim().length > 0) {
    return diagnosticDetails;
  }
  if (diagnosticDetails && typeof diagnosticDetails === "object") {
    return JSON.stringify(diagnosticDetails, null, 2);
  }
  return JSON.stringify({ error_code: errorCode, message }, null, 2);
}

export function ErrorRecoveryBanner({
  error,
  onRetryLowerTier,
  onRestartEngine,
  onOpenModels,
  onCopyInstallCommand,
  onOpenStorageSettings,
  onRetryDownload,
  onFallbackAction,
  onDismiss,
  actionDisabled = false,
  className = "",
}: ErrorRecoveryBannerProps) {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [installCopyStatus, setInstallCopyStatus] = useState<
    "idle" | "copied" | "failed"
  >("idle");
  const [diagnosticCopyStatus, setDiagnosticCopyStatus] = useState<
    "idle" | "copied" | "failed"
  >("idle");
  const installCopyTimerRef = useRef<number | null>(null);
  const diagnosticCopyTimerRef = useRef<number | null>(null);
  const mountedRef = useRef(true);
  const drawerId = useId();

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (installCopyTimerRef.current !== null) {
        window.clearTimeout(installCopyTimerRef.current);
        installCopyTimerRef.current = null;
      }
      if (diagnosticCopyTimerRef.current !== null) {
        window.clearTimeout(diagnosticCopyTimerRef.current);
        diagnosticCopyTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    setInstallCopyStatus("idle");
    setDiagnosticCopyStatus("idle");
    if (installCopyTimerRef.current !== null) {
      window.clearTimeout(installCopyTimerRef.current);
      installCopyTimerRef.current = null;
    }
    if (diagnosticCopyTimerRef.current !== null) {
      window.clearTimeout(diagnosticCopyTimerRef.current);
      diagnosticCopyTimerRef.current = null;
    }
  }, [error.error_code, error.diagnostic_detail]);

  const resolvedMessage = resolvePlainMessage(error);
  const diagnosticDetails = buildDiagnosticDetails(error, resolvedMessage);
  const formattedDiagnostics = serializeDiagnostics(
    error.error_code,
    resolvedMessage,
    diagnosticDetails,
  );
  const modelId = extractModelId(error.suggested_fallback);

  const handleCopyNodeCommand = () => {
    const installCommand = extractInstallCommand(error, resolvedMessage);
    if (installCopyTimerRef.current !== null) {
      window.clearTimeout(installCopyTimerRef.current);
      installCopyTimerRef.current = null;
    }

    const writeAndNotify = async () => {
      let copied = false;
      try {
        if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
          await navigator.clipboard.writeText(installCommand);
          copied = true;
        }
      } catch {
        copied = false;
      }

      if (mountedRef.current) {
        setInstallCopyStatus(copied ? "copied" : "failed");
      }

      onCopyInstallCommand?.(installCommand);

      if (mountedRef.current) {
        installCopyTimerRef.current = window.setTimeout(() => {
          if (mountedRef.current) {
            setInstallCopyStatus("idle");
          }
          installCopyTimerRef.current = null;
        }, 2000);
      }
    };

    void writeAndNotify();
  };

  const handleCopyDiagnostics = async () => {
    if (diagnosticCopyTimerRef.current !== null) {
      window.clearTimeout(diagnosticCopyTimerRef.current);
      diagnosticCopyTimerRef.current = null;
    }

    let copied = false;
    try {
      if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(formattedDiagnostics);
        copied = true;
      }
    } catch {
      copied = false;
    }

    if (!mountedRef.current) {
      return;
    }

    setDiagnosticCopyStatus(copied ? "copied" : "failed");
    diagnosticCopyTimerRef.current = window.setTimeout(() => {
      if (mountedRef.current) {
        setDiagnosticCopyStatus("idle");
      }
      diagnosticCopyTimerRef.current = null;
    }, 2000);
  };

  let primaryActionLabel: string | undefined;
  let primaryActionHandler: (() => void) | undefined;

  switch (error.error_code as KnownRecoveryCode | string) {
    case "CUDA_OOM": {
      const fallbackTier = extractFallbackTier(error.suggested_fallback);
      const suggestedLabel = readNonEmptyString(error.suggested_fallback?.["label"]);
      primaryActionLabel = suggestedLabel ?? "Retry at 480p (Low-VRAM Tier)";
      primaryActionHandler = onRetryLowerTier
        ? () => onRetryLowerTier(fallbackTier, error.suggested_fallback)
        : undefined;
      break;
    }

    case "ENGINE_DISCONNECTED": {
      primaryActionLabel = "Restart Local Engine";
      primaryActionHandler = onRestartEngine;
      break;
    }

    case "MODEL_MISSING": {
      const incomingAction = readNonEmptyString(error.primary_action);
      primaryActionLabel =
        incomingAction && incomingAction.startsWith("Download Now")
          ? incomingAction
          : "Download Now";
      primaryActionHandler = onOpenModels ? () => onOpenModels(modelId) : undefined;
      break;
    }

    case "NODE_MISSING": {
      primaryActionLabel =
        installCopyStatus === "copied"
          ? "Copied Install Command"
          : installCopyStatus === "failed"
            ? "Copy Failed"
            : "Copy Install Command";
      primaryActionHandler = handleCopyNodeCommand;
      break;
    }

    case "DISK_LOW": {
      primaryActionLabel = "Open Storage Settings";
      primaryActionHandler = onOpenStorageSettings;
      break;
    }

    case "CHECKSUM_MISMATCH": {
      primaryActionLabel = "Retry Download";
      primaryActionHandler = onRetryDownload ? () => onRetryDownload(modelId) : undefined;
      break;
    }

    case "PRESET_CONFLICT": {
      primaryActionLabel =
        readNonEmptyString(error.primary_action) ?? "Choose Unique Preset ID";
      primaryActionHandler = onFallbackAction;
      break;
    }

    default: {
      primaryActionLabel = readNonEmptyString(error.primary_action) ?? "Retry Operation";
      primaryActionHandler = onFallbackAction;
      break;
    }
  }

  return (
    <div
      role="alert"
      className={[
        "rounded-xl border border-[#E04F5F]/35 border-l-2 border-l-[#E04F5F] bg-[#191215] px-4 py-3 text-[#ECEEF2] shadow-[0_8px_24px_rgba(0,0,0,0.32)]",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex min-w-0 flex-1 items-start gap-3">
          <span
            className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[#E04F5F]/25 bg-[#E04F5F]/12"
            aria-hidden="true"
          >
            <AlertTriangle className="h-3.5 w-3.5 text-[#E04F5F]" />
          </span>

          <div className="min-w-0 flex-1 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono-tabular inline-flex items-center gap-1.5 rounded-full border border-[#E04F5F]/35 bg-[#E04F5F]/14 px-2 py-0.5 text-[11px] font-medium leading-4 tracking-[0.02em] text-[#F799A4]">
                <span
                  className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#E04F5F]"
                  aria-hidden="true"
                />
                {error.error_code}
              </span>
            </div>
            <p className="text-[13px] font-medium leading-snug text-[#ECEEF2] break-words">
              {resolvedMessage}
            </p>
          </div>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2 sm:flex-nowrap">
          {primaryActionLabel && primaryActionHandler && (
            <button
              type="button"
              onClick={primaryActionHandler}
              disabled={actionDisabled}
              className="inline-flex min-h-[34px] items-center justify-center rounded-lg border border-[#E05A2B] bg-[#E05A2B] px-3 py-1.5 text-xs font-medium leading-none text-[#FFFFFF] shadow-[0_1px_8px_rgba(224,90,43,0.28)] transition-colors hover:border-[#EA6B3E] hover:bg-[#D45124] active:bg-[#BC451C] disabled:cursor-not-allowed disabled:opacity-45 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#ECEEF2]"
            >
              {primaryActionLabel}
            </button>
          )}
          {onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              aria-label="Dismiss error"
              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-transparent text-[#9CA3B2] transition-colors hover:border-white/[0.08] hover:bg-white/[0.06] hover:text-[#ECEEF2] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
        </div>
      </div>

      <div className="mt-3 border-t border-white/[0.07] pt-2">
        <button
          type="button"
          aria-expanded={detailsOpen}
          aria-controls={drawerId}
          onClick={() => setDetailsOpen((open) => !open)}
          className="inline-flex items-center gap-1.5 rounded-md px-1.5 py-1 text-xs font-medium text-[#9CA3B2] transition-colors hover:bg-white/[0.04] hover:text-[#ECEEF2] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]"
        >
          {detailsOpen ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          )}
          <span>Diagnostic Details</span>
        </button>

        {detailsOpen && (
          <div
            id={drawerId}
            className="mt-2 overflow-hidden rounded-lg border border-white/[0.07] bg-[#0B0C10]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] bg-white/[0.02] px-3 py-1.5">
              <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#9CA3B2]">
                Diagnostic Output
              </span>
              <button
                type="button"
                onClick={() => {
                  void handleCopyDiagnostics();
                }}
                className="inline-flex items-center gap-1.5 rounded-md border border-white/[0.08] bg-white/[0.04] px-2.5 py-1 text-[11px] font-medium text-[#D1D5DF] transition-colors hover:border-white/[0.15] hover:bg-white/[0.08] hover:text-[#ECEEF2] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]"
              >
                {diagnosticCopyStatus === "copied" ? (
                  <Check className="h-3 w-3 shrink-0 text-[#3FB97C]" aria-hidden="true" />
                ) : (
                  <Copy className="h-3 w-3 shrink-0" aria-hidden="true" />
                )}
                <span>
                  {diagnosticCopyStatus === "copied"
                    ? "Copied Diagnostic Details"
                    : diagnosticCopyStatus === "failed"
                      ? "Copy Failed"
                      : "Copy Diagnostic Details"}
                </span>
              </button>
            </div>
            <pre className="font-mono-tabular max-h-48 overflow-auto px-3 py-2.5 text-xs leading-relaxed text-[#9CA3B2] whitespace-pre-wrap break-words">
              {formattedDiagnostics}
            </pre>
            <span className="sr-only" aria-live="polite">
              {diagnosticCopyStatus === "copied"
                ? "Diagnostic details copied to clipboard."
                : diagnosticCopyStatus === "failed"
                  ? "Unable to copy diagnostic details to clipboard."
                  : ""}
            </span>
          </div>
        )}
      </div>

      {error.error_code === "NODE_MISSING" && (
        <span className="sr-only" aria-live="polite">
          {installCopyStatus === "copied"
            ? "Install command copied to clipboard."
            : installCopyStatus === "failed"
              ? "Unable to copy install command to clipboard."
              : ""}
        </span>
      )}
    </div>
  );
}
