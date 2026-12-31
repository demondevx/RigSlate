import { Loader2 } from "lucide-react";
import type { ComponentPropsWithRef, ReactNode } from "react";

export type ButtonVariant = "primary" | "secondary" | "ghost" | "danger";
export type ButtonSize = "sm" | "md";

export interface ButtonProps extends ComponentPropsWithRef<"button"> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  loading?: boolean;
  fullWidth?: boolean;
  leftIcon?: ReactNode;
  rightIcon?: ReactNode;
}

const VARIANT_CLASSES: Record<ButtonVariant, string> = {
  primary:
    "border border-[#E05A2B] bg-[#E05A2B] text-[#FFFFFF] shadow-[inset_0_1px_0_rgba(255,255,255,0.18),0_1px_2px_rgba(0,0,0,0.4)] enabled:hover:bg-[#EC6A3D] enabled:hover:border-[#EC6A3D] enabled:active:bg-[#C94E23] focus-visible:outline-[#E05A2B]",
  secondary:
    "border border-white/[0.08] bg-white/[0.05] text-[#F2F4F8] shadow-[inset_0_1px_0_rgba(255,255,255,0.04)] enabled:hover:bg-white/[0.09] enabled:hover:border-white/[0.14] enabled:active:bg-white/[0.12] focus-visible:outline-[#E05A2B]",
  ghost:
    "border border-transparent bg-transparent text-[#9CA3B2] enabled:hover:bg-white/[0.06] enabled:hover:text-[#F2F4F8] enabled:active:bg-white/[0.09] focus-visible:outline-[#E05A2B]",
  danger:
    "border border-[#E04F5F]/35 bg-[#E04F5F]/16 text-[#F8A5AE] enabled:hover:bg-[#E04F5F]/24 enabled:hover:border-[#E04F5F]/55 enabled:hover:text-[#FFD4D9] enabled:active:bg-[#E04F5F]/32 focus-visible:outline-[#E04F5F]",
};

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: "min-h-[44px] sm:min-h-[36px] px-3 py-1.5 text-xs gap-1.5",
  md: "min-h-[44px] sm:min-h-[36px] px-4 py-2 text-[13px] gap-2",
};

export function Button({
  variant = "secondary",
  size = "md",
  loading = false,
  fullWidth = false,
  leftIcon,
  rightIcon,
  disabled,
  type = "button",
  className = "",
  children,
  ...props
}: ButtonProps) {
  const isDisabled = Boolean(disabled || loading);

  return (
    <button
      type={type}
      disabled={isDisabled}
      aria-busy={loading || undefined}
      className={[
        "inline-flex items-center justify-center rounded-lg font-medium leading-none select-none transition-all duration-150",
        "focus-visible:outline-2 focus-visible:outline-offset-2",
        "disabled:cursor-not-allowed disabled:opacity-45",
        VARIANT_CLASSES[variant],
        SIZE_CLASSES[size],
        fullWidth ? "w-full" : "",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      {...props}
    >
      {loading ? (
        <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" aria-hidden="true" />
      ) : (
        leftIcon && <span className="inline-flex shrink-0 items-center">{leftIcon}</span>
      )}
      {children}
      {!loading && rightIcon && (
        <span className="inline-flex shrink-0 items-center">{rightIcon}</span>
      )}
    </button>
  );
}
