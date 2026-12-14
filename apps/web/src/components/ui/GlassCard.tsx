import type { HTMLAttributes, ReactNode } from "react";

interface GlassCardProps extends HTMLAttributes<HTMLDivElement> {
  variant?: "panel" | "card" | "active";
  accentBar?: boolean;
  padding?: "none" | "sm" | "md" | "lg";
  children: ReactNode;
}

const VARIANT_CLASS: Record<NonNullable<GlassCardProps["variant"]>, string> = {
  panel: "glass-panel rounded-2xl",
  card: "glass-card rounded-2xl",
  active: "glass-card-active rounded-2xl",
};

const PADDING_CLASS: Record<NonNullable<GlassCardProps["padding"]>, string> = {
  none: "",
  sm: "p-3",
  md: "p-4",
  lg: "p-5",
};

export function GlassCard({
  variant = "card",
  accentBar = false,
  padding = "md",
  className = "",
  children,
  ...rest
}: GlassCardProps) {
  return (
    <div
      className={`${VARIANT_CLASS[variant]} ${accentBar ? "" : PADDING_CLASS[padding]} ${className}`.trim()}
      {...rest}
    >
      {accentBar && <div className="top-accent-bar" />}
      {accentBar ? <div className={PADDING_CLASS[padding]}>{children}</div> : children}
    </div>
  );
}
