import { AlertTriangle, Check, ChevronDown, ChevronRight, Copy, X } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { Badge } from "./Badge";
import { Button } from "./Button";

export type KnownErrorCode =
  | "CUDA_OOM"
  | "ENGINE_DISCONNECTED"
  | "MODEL_MISSING"
  | "NODE_MISSING"
  | "DISK_LOW"
  | "CHECKSUM_MISMATCH";

export type ErrorCode = KnownErrorCode | (string & {});

export interface ErrorBannerProps {
  errorCode: ErrorCode;
  message: string;
  primaryAction?: string;
  onAction?: () => void;
  actionDisabled?: boolean;
  onDismiss?: () => void;
  diagnosticDetails?: string | Record<string, unknown>;
  className?: string;
}

function serializeDiagnostics(
  errorCode: string,
  message: string,
  diagnosticDetails?: string | Record<string, unknown>,
): string {
  if (typeof diagnosticDetails === "string" && diagnosticDetails.trim().length > 0) {
    return diagnosticDetails;
  }
  if (diagnosticDetails && typeof diagnosticDetails === "object") {
    return JSON.stringify(diagnosticDetails, null, 2);
  }
  return JSON.stringify({ error_code: errorCode, message }, null, 2);
}

export function ErrorBanner({
  errorCode,
  message,
  primaryAction,
  onAction,
  actionDisabled = false,
  onDismiss,
  diagnosticDetails,
  className = "",
}: ErrorBannerProps) {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [copyStatus, setCopyStatus] = useState<"idle" | "copied" | "failed">("idle");
  const resetTimerRef = useRef<number | null>(null);
  const drawerId = useId();

  const formattedDiagnostics = serializeDiagnostics(errorCode, message, diagnosticDetails);

  useEffect(() => {
    return () => {
      if (resetTimerRef.current !== null) {
        window.clearTimeout(resetTimerRef.current);
      }
    };
  }, []);

  const handleCopyDiagnostics = async () => {
    if (resetTimerRef.current !== null) {
      window.clearTimeout(resetTimerRef.current);
    }

    try {
      if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(formattedDiagnostics);
        setCopyStatus("copied");
      } else {
        setCopyStatus("failed");
      }
    } catch {
      setCopyStatus("failed");
    }

    resetTimerRef.current = window.setTimeout(() => {
      setCopyStatus("idle");
      resetTimerRef.current = null;
    }, 2000);
  };

  return (
    <div
      role="alert"
      className={[
        "overflow-hidden rounded-xl border border-[#E04F5F]/35 bg-[#161114] text-[#F2F4F8] shadow-[inset_0_1px_0_rgba(224,79,95,0.12)]",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <div className="flex flex-col gap-3 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex min-w-0 items-start gap-2.5">
          <AlertTriangle
            className="mt-0.5 h-4 w-4 shrink-0 text-[#E04F5F]"
            aria-hidden="true"
          />
          <div className="min-w-0 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone="error" mono>
                {errorCode}
              </Badge>
            </div>
            <p className="text-[13px] font-medium leading-snug text-[#F2F4F8] break-words">
              {message}
            </p>
          </div>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2 sm:flex-nowrap">
          {primaryAction && onAction && (
            <Button
              variant="primary"
              size="sm"
              onClick={onAction}
              disabled={actionDisabled}
            >
              {primaryAction}
            </Button>
          )}
          {onDismiss && (
            <Button
              variant="ghost"
              size="sm"
              onClick={onDismiss}
              aria-label="Dismiss error"
              className="min-w-[44px] sm:min-w-[36px] px-2"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </Button>
          )}
        </div>
      </div>

      <div className="border-t border-white/[0.06] bg-[#0D0E12]/65 px-4 py-1.5">
        <button
          type="button"
          aria-expanded={detailsOpen}
          aria-controls={drawerId}
          onClick={() => setDetailsOpen((open) => !open)}
          className="inline-flex min-h-[44px] sm:min-h-[28px] items-center gap-1.5 rounded-md px-1 text-xs font-medium text-[#9CA3B2] transition-colors hover:text-[#F2F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E05A2B]"
        >
          {detailsOpen ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          )}
          <span>Diagnostic Details</span>
        </button>

        {detailsOpen && (
          <div id={drawerId} className="mt-2 space-y-2 pb-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] font-medium tracking-[0.02em] text-[#7C8496]">
                Diagnostic Output
              </span>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => {
                  void handleCopyDiagnostics();
                }}
                leftIcon={
                  copyStatus === "copied" ? (
                    <Check className="h-3.5 w-3.5 text-[#3FB97C]" aria-hidden="true" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  )
                }
              >
                {copyStatus === "copied"
                  ? "Copied Diagnostic Details"
                  : copyStatus === "failed"
                    ? "Copy Failed"
                    : "Copy Diagnostic Details"}
              </Button>
            </div>
            <pre className="font-mono-tabular max-h-48 overflow-auto rounded-lg border border-white/[0.07] bg-[#08090C] p-3 text-xs leading-relaxed text-[#9CA3B2] whitespace-pre-wrap break-words">
              {formattedDiagnostics}
            </pre>
            <span className="sr-only" aria-live="polite">
              {copyStatus === "copied"
                ? "Diagnostic details copied to clipboard."
                : copyStatus === "failed"
                  ? "Unable to copy diagnostic details to clipboard."
                  : ""}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
