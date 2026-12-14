import type { ButtonHTMLAttributes, ReactNode } from "react";

interface StudioButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "inverse" | "ghost";
  size?: "xs" | "sm" | "md";
  children: ReactNode;
}

const VARIANT_CLASS: Record<NonNullable<StudioButtonProps["variant"]>, string> = {
  primary: "btn-gemini-shimmer",
  secondary: "btn-expressive",
  inverse: "btn-inverse",
  ghost:
    "inline-flex items-center justify-center gap-1.5 rounded-lg border border-transparent text-[var(--text-secondary)] transition-colors hover:bg-[var(--glass-card-hover-bg)] hover:text-[var(--text-strong)] active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-45 cursor-pointer",
};

const SIZE_CLASS: Record<NonNullable<StudioButtonProps["size"]>, string> = {
  xs: "h-7 px-2.5 text-[11px]",
  sm: "h-8 px-3 text-xs",
  md: "h-9 px-4 text-xs",
};

export function StudioButton({
  variant = "secondary",
  size = "sm",
  type = "button",
  className = "",
  children,
  ...rest
}: StudioButtonProps) {
  return (
    <button
      type={type}
      className={`${VARIANT_CLASS[variant]} ${SIZE_CLASS[size]} ${className}`.trim()}
      {...rest}
    >
      {children}
    </button>
  );
}
