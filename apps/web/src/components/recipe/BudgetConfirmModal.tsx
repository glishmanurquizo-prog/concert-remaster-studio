import type { BatchEstimateResponse } from "../../types/studio";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";

export const BREAKDOWN_PROVIDER_LABELS: Record<string, { label: string; tag: string }> = {
  modal: { label: "Modal", tag: "MOD" },
  lightning: { label: "Lightning AI", tag: "LGT" },
  cerebrium: { label: "Cerebrium", tag: "CRB" },
  daytona: { label: "Daytona CPU", tag: "DAY" },
  deepgram: { label: "Deepgram", tag: "DGP" },
  unassigned: { label: "Sin asignar", tag: "N/A" },
};

interface BudgetConfirmModalProps {
  reasons: string[];
  requiresAck: boolean;
  launching: boolean;
  providerBreakdown?: BatchEstimateResponse["provider_breakdown"];
  onCancel: () => void;
  onConfirmOverride: () => void;
}

export function BudgetConfirmModal({
  reasons,
  requiresAck,
  launching,
  providerBreakdown,
  onCancel,
  onConfirmOverride,
}: BudgetConfirmModalProps) {
  const breakdownEntries = providerBreakdown
    ? Object.entries(providerBreakdown)
    : [];

  return (
    <div
      className="studio-scrim fixed inset-0 z-50 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="budget-confirm-title"
    >
      <div className="glass-panel lock-shake w-full max-w-md rounded-3xl">
        <div className="top-accent-bar-modal" />
        <div className="p-6">
          <div className="flex items-center justify-between gap-2">
            <h3
              id="budget-confirm-title"
              className="font-display text-base font-bold"
              style={{ color: "var(--text-strong)" }}
            >
              Confirmación Presupuestaria
            </h3>
            <StatusBadge tone="warn">409 GUARD</StatusBadge>
          </div>

          <div className="mt-4 space-y-2 text-xs">
            {reasons.map((r, i) => (
              <p
                key={i}
                className="rounded-2xl p-3"
                style={{
                  background: "var(--glass-card-active-bg)",
                  border: "1px solid var(--glass-card-active-border)",
                  color: "var(--text-primary)",
                }}
              >
                {r}
              </p>
            ))}
          </div>

          {breakdownEntries.length > 0 && (
            <div
              className="mt-4 space-y-1.5 border-t pt-3"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <span
                className="font-display text-[11px] font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                Desglose por proveedor
              </span>
              {breakdownEntries.map(([pid, entry]) => {
                const meta = BREAKDOWN_PROVIDER_LABELS[pid] ?? {
                  label: pid,
                  tag: pid.slice(0, 3).toUpperCase(),
                };
                return (
                  <div
                    key={pid}
                    className="flex items-center justify-between rounded-xl px-3 py-1.5 font-mono-tabular text-[11px]"
                    style={{
                      background: "var(--glass-card-bg)",
                      border: "1px solid var(--border-subtle)",
                    }}
                  >
                    <span style={{ color: "var(--text-strong)" }}>
                      [{meta.tag}] {meta.label}
                    </span>
                    <span style={{ color: "var(--accent-cyan)" }}>
                      ${Number(entry.estimated_usd ?? 0).toFixed(4)} USD
                    </span>
                  </div>
                );
              })}
            </div>
          )}

          <div className="mt-5 flex justify-end gap-2.5">
            <StudioButton variant="secondary" size="md" onClick={onCancel}>
              Cancelar
            </StudioButton>
            {requiresAck && (
              <StudioButton
                variant="primary"
                size="md"
                disabled={launching}
                onClick={onConfirmOverride}
              >
                {launching ? "Confirmando..." : "Confirmar Override"}
              </StudioButton>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
