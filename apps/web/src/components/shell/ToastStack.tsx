import { StudioButton } from "../ui/StudioButton";

export interface ToastItem {
  id: string;
  title: string;
  detail?: string;
  tone?: "ok" | "warn" | "critical";
}

interface ToastStackProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastStack({ toasts, onDismiss }: ToastStackProps) {
  if (toasts.length === 0) return null;

  return (
    <div
      className="pointer-events-none fixed right-5 bottom-5 z-50 flex w-full max-w-sm flex-col gap-2"
      aria-live="polite"
    >
      {toasts.map((toast) => {
        const isCritical = toast.tone === "critical";
        const isWarn = toast.tone === "warn";
        return (
          <div
            key={toast.id}
            className="glass-panel toast-enter pointer-events-auto rounded-2xl"
            style={
              isCritical
                ? {
                    borderColor: "var(--inverse-border)",
                  }
                : undefined
            }
          >
            <div className="top-accent-bar" />
            <div className="flex items-start justify-between gap-3 px-4 py-3">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span
                    className="inline-block h-2 w-2 shrink-0 rounded-full"
                    style={{
                      background: isCritical
                        ? "var(--inverse-bg)"
                        : isWarn
                        ? "var(--accent-indigo)"
                        : "var(--accent-cyan)",
                    }}
                  />
                  <p
                    className="font-display truncate text-xs font-semibold"
                    style={{ color: "var(--text-strong)" }}
                  >
                    {toast.title}
                  </p>
                </div>
                {toast.detail && (
                  <p
                    className="mt-1 text-[11px] leading-snug"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    {toast.detail}
                  </p>
                )}
              </div>
              <StudioButton
                variant="secondary"
                size="xs"
                onClick={() => onDismiss(toast.id)}
                className="h-6 px-2 text-[10px]"
              >
                Cerrar
              </StudioButton>
            </div>
          </div>
        );
      })}
    </div>
  );
}
