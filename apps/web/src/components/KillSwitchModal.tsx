import type { KillSwitchReport } from "../types/studio";

interface KillSwitchModalProps {
  report: KillSwitchReport | null;
  killSwitchFrozen: boolean;
  resetError?: string;
  onClose: () => void;
  onResetQueue: () => Promise<void>;
}

const EXTERNAL_PROVIDER_LABELS: Record<string, { label: string; tag: string }> = {
  lightning: { label: "Lightning AI", tag: "LGT" },
  cerebrium: { label: "Cerebrium", tag: "CRB" },
  daytona: { label: "Daytona", tag: "DAY" },
  nebius_strict_delete: { label: "Nebius", tag: "NEB" },
};

export function KillSwitchModal({
  report,
  killSwitchFrozen,
  resetError,
  onClose,
  onResetQueue,
}: KillSwitchModalProps) {
  if (!report) return null;

  const shouldShake = killSwitchFrozen || !report.verified_zero || Boolean(resetError);
  const externalStages = report.stages.filter(
    (s) => s.name in EXTERNAL_PROVIDER_LABELS
  );
  const modalOk = report.live_containers === 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: "var(--modal-scrim)", backdropFilter: "blur(10px)" }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="killswitch-modal-title"
        className={`glass-panel w-full max-w-xl rounded-3xl ${
          shouldShake ? "lock-shake" : "section-enter"
        }`}
      >
        <div className="top-accent-bar-modal" />
        <div className="p-6">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3
                id="killswitch-modal-title"
                className="font-display text-base font-bold"
                style={{ color: "var(--text-strong)" }}
              >
                Parada Cloud Unificada (Multi-Proveedor)
              </h3>
              <p className="mt-0.5 text-xs" style={{ color: "var(--text-secondary)" }}>
                Verificacion determinista de apagado a cero en Modal y proveedores externos activos.
              </p>
            </div>
            <span
              className="shrink-0 rounded-full px-3 py-1 font-mono-tabular text-xs font-bold"
              style={{
                background: report.verified_zero
                  ? "var(--accent-cyan-soft-bg)"
                  : "var(--inverse-bg)",
                color: report.verified_zero ? "var(--accent-cyan)" : "var(--inverse-fg)",
                border: "1px solid var(--border-accent)",
              }}
            >
              {report.verified_zero
                ? "verified_zero == true"
                : `live_containers == ${report.live_containers}`}
            </span>
          </div>

          {/* Audited Providers Summary Strip */}
          <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
            <div className="glass-card rounded-2xl px-3 py-2 text-xs">
              <div className="flex items-center justify-between font-mono-tabular text-[10px]">
                <span className="font-bold" style={{ color: "var(--accent-blue)" }}>
                  [MOD]
                </span>
                <span
                  style={{
                    color: modalOk ? "var(--accent-cyan)" : "var(--accent-indigo)",
                  }}
                >
                  {modalOk ? "0 vivos" : `${report.live_containers} vivos`}
                </span>
              </div>
              <div
                className="mt-0.5 font-display text-[11px] font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                Modal
              </div>
            </div>

            {externalStages.map((st) => {
              const meta = EXTERNAL_PROVIDER_LABELS[st.name] ?? {
                label: st.name,
                tag: st.name.slice(0, 3).toUpperCase(),
              };
              const isOk = st.status === "ok";
              return (
                <div
                  key={st.stage}
                  className="glass-card rounded-2xl px-3 py-2 text-xs"
                  title={st.detail}
                >
                  <div className="flex items-center justify-between font-mono-tabular text-[10px]">
                    <span className="font-bold" style={{ color: "var(--accent-blue)" }}>
                      [{meta.tag}]
                    </span>
                    <span
                      style={{
                        color: isOk ? "var(--accent-cyan)" : "var(--accent-indigo)",
                      }}
                    >
                      {isOk ? "0 vivos" : "REVISAR"}
                    </span>
                  </div>
                  <div
                    className="mt-0.5 truncate font-display text-[11px] font-semibold"
                    style={{ color: "var(--text-strong)" }}
                  >
                    {meta.label}
                  </div>
                </div>
              );
            })}
          </div>

          <p className="mt-3 text-xs leading-relaxed" style={{ color: "var(--text-primary)" }}>
            {report.telemetry_message}
          </p>

          {!report.verified_zero && (
            <div
              className="mt-3 rounded-2xl p-3 text-xs leading-relaxed"
              style={{
                background: "var(--accent-indigo-soft-bg)",
                border: "1px solid var(--border-accent)",
                color: "var(--text-strong)",
              }}
            >
              Desbloqueo de cola bloqueado: no se pudo confirmar cero recursos vivos en todos los proveedores auditados (verifica instancias residuales o el Token de cuenta de servicio de Cerebrium en Boveda).
            </div>
          )}

          <div className="mt-4 max-h-56 space-y-2 overflow-y-auto pr-1">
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
            {killSwitchFrozen && (
              <button
                type="button"
                disabled={!report.verified_zero}
                onClick={onResetQueue}
                title={
                  report.verified_zero
                    ? "Descongelar cola local tras confirmar cero recursos vivos"
                    : "Bloqueado hasta verificar cero recursos vivos en todos los proveedores"
                }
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
