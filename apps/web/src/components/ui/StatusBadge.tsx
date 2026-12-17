import type { ReactNode } from "react";

export type BadgeTone = "ok" | "warn" | "critical" | "accent" | "neutral";

interface StatusBadgeProps {
  tone?: BadgeTone;
  pulse?: boolean;
  title?: string;
  className?: string;
  children: ReactNode;
}

const TONE_STYLE: Record<BadgeTone, { background: string; color: string; border: string }> = {
  ok: {
    background: "var(--accent-cyan-soft-bg)",
    color: "var(--accent-cyan)",
    border: "1px solid var(--border-subtle)",
  },
  warn: {
    background: "var(--accent-indigo-soft-bg)",
    color: "var(--accent-indigo)",
    border: "1px solid var(--border-accent)",
  },
  critical: {
    background: "var(--inverse-bg)",
    color: "var(--inverse-fg)",
    border: "1px solid var(--inverse-border)",
  },
  accent: {
    background: "var(--accent-soft-bg)",
    color: "var(--accent-blue)",
    border: "1px solid var(--border-subtle)",
  },
  neutral: {
    background: "var(--glass-track-bg)",
    color: "var(--text-secondary)",
    border: "1px solid var(--border-subtle)",
  },
};

export function StatusBadge({
  tone = "neutral",
  pulse = false,
  title,
  className = "",
  children,
}: StatusBadgeProps) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 font-mono-tabular text-[10px] font-semibold ${className}`.trim()}
      style={TONE_STYLE[tone]}
    >
      {tone === "critical" && (
        <svg
          viewBox="0 0 12 12"
          className="h-2.5 w-2.5 shrink-0"
          fill="currentColor"
          aria-hidden="true"
        >
          <polygon points="3.6,0.8 8.4,0.8 11.2,3.6 11.2,8.4 8.4,11.2 3.6,11.2 0.8,8.4 0.8,3.6" />
        </svg>
      )}
      {pulse && tone === "ok" && <span className="pulse-dot" />}
      {pulse && tone === "warn" && <span className="pulse-dot-warn" />}
      {children}
    </span>
  );
}
