import type { ReactNode } from "react";

interface CollapsibleDrawerProps {
  open: boolean;
  onToggle: () => void;
  title: string;
  subtitle?: string;
  badge?: ReactNode;
  children: ReactNode;
  className?: string;
}

export function CollapsibleDrawer({
  open,
  onToggle,
  title,
  subtitle,
  badge,
  children,
  className = "",
}: CollapsibleDrawerProps) {
  return (
    <div
      className={`rounded-2xl border ${className}`.trim()}
      style={{
        background: "var(--glass-card-bg)",
        borderColor: "var(--border-subtle)",
      }}
    >
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full cursor-pointer items-center justify-between gap-3 px-3.5 py-2.5 text-left"
      >
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span
              className="font-display text-xs font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              {title}
            </span>
            {badge}
          </div>
          {subtitle && (
            <p className="mt-0.5 truncate text-[11px]" style={{ color: "var(--text-muted)" }}>
              {subtitle}
            </p>
          )}
        </div>
        <svg
          viewBox="0 0 20 20"
          className="h-4 w-4 shrink-0 transition-transform duration-150"
          style={{
            color: "var(--text-muted)",
            transform: open ? "rotate(180deg)" : "rotate(0deg)",
          }}
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M5 7.5L10 12.5L15 7.5" />
        </svg>
      </button>

      <div className="accordion-grid" data-open={open ? "true" : "false"}>
        <div className="accordion-inner">
          <div
            className="border-t px-3.5 py-3"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            {children}
          </div>
        </div>
      </div>
    </div>
  );
}
