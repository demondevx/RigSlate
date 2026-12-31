import type { ReactNode } from "react";

export interface PanelHeaderProps {
  title: string;
  subtitle?: string;
  badge?: ReactNode;
  actions?: ReactNode;
  as?: "h2" | "h3" | "h4" | "div";
  bordered?: boolean;
  className?: string;
}

export function PanelHeader({
  title,
  subtitle,
  badge,
  actions,
  as = "h2",
  bordered = true,
  className = "",
}: PanelHeaderProps) {
  const HeadingTag = as;

  return (
    <div
      className={[
        "flex items-center justify-between gap-2 bg-transparent px-3.5 py-2.5",
        bordered ? "border-b border-white/[0.06]" : "",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <div className="min-w-0 flex-1">
        <div className="flex min-w-0 items-center gap-2">
          <HeadingTag className="truncate text-[13px] font-medium tracking-[-0.01em] text-[#F2F4F8]">
            {title}
          </HeadingTag>
          {badge && <div className="shrink-0">{badge}</div>}
        </div>
        {subtitle && (
          <p className="mt-0.5 truncate text-[11px] leading-snug text-[#9CA3B2]">
            {subtitle}
          </p>
        )}
      </div>

      {actions && (
        <div className="flex shrink-0 items-center gap-1.5">{actions}</div>
      )}
    </div>
  );
}
