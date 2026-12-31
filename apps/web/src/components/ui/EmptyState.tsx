import { Loader2 } from "lucide-react";
import type { ReactNode } from "react";
import { Button, type ButtonVariant } from "./Button";

export interface EmptyStateProps {
  icon?: ReactNode;
  title: string;
  description?: string;
  actionLabel?: string;
  onAction?: () => void;
  actionVariant?: ButtonVariant;
  action?: ReactNode;
  loading?: boolean;
  compact?: boolean;
  className?: string;
}

export function EmptyState({
  icon,
  title,
  description,
  actionLabel,
  onAction,
  actionVariant = "primary",
  action,
  loading = false,
  compact = false,
  className = "",
}: EmptyStateProps) {
  const renderedIcon =
    icon ??
    (loading ? (
      <Loader2 className="h-5 w-5 animate-spin text-[#E05A2B]" aria-hidden="true" />
    ) : null);

  const bracketSize = compact ? "h-2.5 w-2.5" : "h-3.5 w-3.5";

  return (
    <div
      role={loading ? "status" : undefined}
      aria-busy={loading || undefined}
      className={[
        "relative flex flex-col items-center justify-center rounded-xl border border-white/[0.05] bg-[#0D0E12]/80 text-center",
        compact ? "px-5 py-6" : "px-8 py-10",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute left-2.5 top-2.5 ${bracketSize} rounded-tl-[2px] border-l-[1.5px] border-t-[1.5px] border-white/[0.18]`}
      />
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute right-2.5 top-2.5 ${bracketSize} rounded-tr-[2px] border-r-[1.5px] border-t-[1.5px] border-white/[0.18]`}
      />
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute bottom-2.5 left-2.5 ${bracketSize} rounded-bl-[2px] border-b-[1.5px] border-l-[1.5px] border-white/[0.18]`}
      />
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute bottom-2.5 right-2.5 ${bracketSize} rounded-br-[2px] border-b-[1.5px] border-r-[1.5px] border-white/[0.18]`}
      />

      {renderedIcon && (
        <div
          className="mb-3.5 flex h-10 w-10 items-center justify-center rounded-lg border border-white/[0.07] bg-white/[0.03] text-[#9CA3B2]"
          aria-hidden="true"
        >
          {renderedIcon}
        </div>
      )}

      <h3 className="text-sm font-medium tracking-[-0.01em] text-[#F2F4F8]">{title}</h3>

      {description && (
        <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-[#9CA3B2]">
          {description}
        </p>
      )}

      {(action || (actionLabel && onAction)) && (
        <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
          {action ??
            (actionLabel && onAction ? (
              <Button variant={actionVariant} size="sm" onClick={onAction}>
                {actionLabel}
              </Button>
            ) : null)}
        </div>
      )}
    </div>
  );
}
