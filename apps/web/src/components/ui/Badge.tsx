import type { HTMLAttributes } from "react";

export type BadgeTone = "neutral" | "ready" | "warn" | "error" | "accent";

export interface BadgeProps extends HTMLAttributes<HTMLSpanElement> {
  tone?: BadgeTone;
  dot?: boolean;
  mono?: boolean;
}

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral: "border-white/[0.07] bg-white/[0.04] text-[#C8CEDB]",
  ready: "border-[#3FB97C]/22 bg-[#3FB97C]/12 text-[#6EE0A5]",
  warn: "border-[#E2A93B]/24 bg-[#E2A93B]/12 text-[#F2C76B]",
  error: "border-[#E04F5F]/26 bg-[#E04F5F]/12 text-[#F79BA5]",
  accent: "border-[#E05A2B]/28 bg-[#E05A2B]/14 text-[#F8A384]",
};

const DOT_CLASSES: Record<BadgeTone, string> = {
  neutral: "bg-[#9CA3B2]",
  ready: "bg-[#3FB97C]",
  warn: "bg-[#E2A93B]",
  error: "bg-[#E04F5F]",
  accent: "bg-[#E05A2B]",
};

export function Badge({
  tone = "neutral",
  dot = false,
  mono = false,
  className = "",
  children,
  ...props
}: BadgeProps) {
  return (
    <span
      className={[
        "inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] font-medium leading-4 tracking-[0.01em] whitespace-nowrap select-none",
        TONE_CLASSES[tone],
        mono ? "font-mono-tabular" : "",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      {...props}
    >
      {dot && (
        <span
          className={`h-1.5 w-1.5 shrink-0 rounded-full ${DOT_CLASSES[tone]}`}
          aria-hidden="true"
        />
      )}
      {children}
    </span>
  );
}
