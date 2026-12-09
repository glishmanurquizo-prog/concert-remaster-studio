import type { KillSwitchReport } from "../types/studio";

interface KillSwitchModalProps {
  report: KillSwitchReport | null;
  killSwitchFrozen: boolean;
  resetError?: string;
  onClose: () => void;
  onResetQueue: () => Promise<void>;
}

export function KillSwitchModal({
  report,
  killSwitchFrozen,
  resetError,
  onClose,
  onResetQueue,
}: KillSwitchModalProps) {
  if (!report) return null;

  const shouldShake = killSwitchFrozen || !report.verified_zero || Boolean(resetError);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: "var(--modal-scrim)", backdropFilter: "blur(10px)" }}
    >
      <div
        className={`glass-panel w-full max-w-lg rounded-3xl ${
          shouldShake ? "lock-shake" : "section-enter"
        }`}
      >
        <div className="top-accent-bar-modal" />
        <div className="p-6">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3
                className="font-display text-base font-bold"
                style={{ color: "var(--text-strong)" }}
              >
                Parada Cloud de Emergencia (4 Etapas)
              </h3>
              <p className="mt-0.5 text-xs" style={{ color: "var(--text-secondary)" }}>
                Verificacion determinista de contenedores en Modal Starter.
              </p>
            </div>
            <span
              className="rounded-full px-3 py-1 font-mono-tabular text-xs font-bold"
              style={{
                background: report.verified_zero
                  ? "var(--accent-cyan-soft-bg)"
                  : "var(--inverse-bg)",
                color: report.verified_zero ? "var(--accent-cyan)" : "var(--inverse-fg)",
                border: "1px solid var(--border-accent)",
              }}
            >
              live_containers == {report.live_containers}
            </span>
          </div>

          <p className="mt-3 text-xs leading-relaxed" style={{ color: "var(--text-primary)" }}>
            {report.telemetry_message}
          </p>

          <div className="mt-4 space-y-2">
            {report.stages.map((s) => (
              <div key={s.stage} className="glass-card rounded-2xl px-3.5 py-2.5 text-xs">
                <div className="flex items-center justify-between font-mono-tabular">
                  <span className="font-semibold" style={{ color: "var(--text-strong)" }}>
                    Etapa {s.stage}: {s.name}
                  </span>
                  <span
                    className="rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase"
                    style={{
                      background:
                        s.status === "ok"
                          ? "var(--accent-cyan-soft-bg)"
                          : "var(--accent-indigo-soft-bg)",
                      color:
                        s.status === "ok" ? "var(--accent-cyan)" : "var(--accent-indigo)",
                    }}
                  >
                    {s.status}
                  </span>
                </div>
                <p className="mt-1 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                  {s.detail}
                </p>
              </div>
            ))}
          </div>

          {resetError && (
            <div
              className="lock-shake mt-3 rounded-2xl p-3 text-xs"
              style={{
                background: "var(--accent-indigo-soft-bg)",
                border: "1px solid var(--border-accent)",
                color: "var(--text-strong)",
              }}
            >
              {resetError}
            </div>
          )}

          <div className="mt-5 flex justify-end gap-2.5">
            {killSwitchFrozen && report.verified_zero && (
              <button
                type="button"
                onClick={onResetQueue}
                className="btn-gemini-shimmer h-10 px-4 text-xs"
              >
                Descongelar Cola Local
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              className="btn-expressive h-10 px-4 text-xs"
            >
              Cerrar
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
