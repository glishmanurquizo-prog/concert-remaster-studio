import { useEffect } from "react";
import type { KillSwitchReport } from "../../types/studio";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";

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

const CORE_FOUR_STAGES = [
  { num: 1, title: "Congelar Cola" },
  { num: 2, title: "Cancelar Llamadas" },
  { num: 3, title: "Detener Apps" },
  { num: 4, title: "Verificar Cero" },
] as const;

export function KillSwitchModal({
  report,
  killSwitchFrozen,
  resetError,
  onClose,
  onResetQueue,
}: KillSwitchModalProps) {
  useEffect(() => {
    if (!report) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [report, onClose]);

  if (!report) return null;

  const shouldShake = killSwitchFrozen || !report.verified_zero || Boolean(resetError);
  const externalStages = report.stages.filter((s) => s.name in EXTERNAL_PROVIDER_LABELS);
  const modalOk = report.live_containers === 0;

  return (
    <div
      className="studio-scrim fixed inset-0 z-50 flex items-center justify-center p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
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
          {/* Header */}
          <div className="flex items-start justify-between gap-3">
            <div>
              <h3
                id="killswitch-modal-title"
                className="font-display text-base font-bold"
                style={{ color: "var(--text-strong)" }}
              >
                Parada Cloud Unificada (4 Etapas)
              </h3>
              <p className="mt-0.5 text-xs" style={{ color: "var(--text-secondary)" }}>
                Verificación determinista de apagado a cero en Modal y proveedores externos activos.
              </p>
            </div>
            <StatusBadge tone={report.verified_zero ? "ok" : "critical"}>
              {report.verified_zero
                ? "live_containers == 0"
                : `live_containers == ${report.live_containers}`}
            </StatusBadge>
          </div>

          {/* 4-Stage Visual Progress Strip */}
          <div
            className="mt-4 grid grid-cols-2 gap-1.5 sm:grid-cols-4"
            aria-label="Indicador de las 4 etapas de parada"
          >
            {CORE_FOUR_STAGES.map((st) => {
              const matched = report.stages.find((s) => s.stage === st.num);
              const isOk = matched ? matched.status === "ok" : report.verified_zero;
              const isWarn = matched?.status === "warn";
              const isErr = matched?.status === "error" || (st.num === 4 && !report.verified_zero);
              return (
                <div
                  key={st.num}
                  className="rounded-xl px-2.5 py-2 font-mono-tabular"
                  style={{
                    background: isErr
                      ? "var(--inverse-bg)"
                      : isWarn
                      ? "var(--accent-indigo-soft-bg)"
                      : isOk
                      ? "var(--accent-cyan-soft-bg)"
                      : "var(--glass-track-bg)",
                    border: isErr
                      ? "1px solid var(--inverse-border)"
                      : isWarn
                      ? "1px solid var(--border-accent)"
                      : "1px solid var(--border-subtle)",
                    color: isErr
                      ? "var(--inverse-fg)"
                      : isWarn
                      ? "var(--accent-indigo)"
                      : isOk
                      ? "var(--accent-cyan)"
                      : "var(--text-muted)",
                  }}
                >
                  <div className="flex items-center justify-between text-[9px] font-bold">
                    <span>ETAPA 0{st.num}</span>
                    <span>{isErr ? "LOCK" : isWarn ? "WARN" : "OK"}</span>
                  </div>
                  <div
                    className="mt-0.5 truncate font-display text-[11px] font-semibold"
                    style={{ color: isErr ? "var(--inverse-fg)" : "var(--text-strong)" }}
                  >
                    {st.title}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Audited Providers Summary Strip */}
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            <div className="glass-card rounded-xl px-3 py-2 text-xs">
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
                  className="glass-card rounded-xl px-3 py-2 text-xs"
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

          {/* Fail-Closed Lock Notice vs Verified Zero Confirmation */}
          {!report.verified_zero ? (
            <div
              className="mt-3 flex items-start gap-2.5 rounded-2xl p-3 text-xs leading-relaxed"
              style={{
                background: "var(--inverse-bg)",
                border: "1px solid var(--inverse-border)",
                color: "var(--inverse-fg)",
              }}
            >
              <svg
                viewBox="0 0 16 16"
                className="mt-0.5 h-4 w-4 shrink-0"
                fill="currentColor"
                aria-hidden="true"
              >
                <polygon points="4.8,1 11.2,1 15,4.8 15,11.2 11.2,15 4.8,15 1,11.2 1,4.8" />
              </svg>
              <div>
                <strong className="font-display">Bloqueo Fail-Closed activo:</strong> no se permite
                descongelar la cola mientras <code>verified_zero === false</code>. Verifica
                instancias residuales o el Token de cuenta de servicio de Cerebrium en Bóveda.
              </div>
            </div>
          ) : (
            <div
              className="mt-3 rounded-2xl px-3.5 py-2.5 font-mono-tabular text-[11px]"
              style={{
                background: "var(--accent-cyan-soft-bg)",
                border: "1px solid var(--border-subtle)",
                color: "var(--accent-cyan)",
              }}
            >
              Confirmado: live_containers === 0 en todos los proveedores auditados (
              {report.elapsed_s.toFixed(1)}s).
            </div>
          )}

          {/* Detailed Stage Audit Log */}
          <div className="mt-3 max-h-48 space-y-2 overflow-y-auto pr-1">
            {report.stages.map((s) => (
              <div key={s.stage} className="glass-card rounded-xl px-3 py-2 text-xs">
                <div className="flex items-center justify-between font-mono-tabular">
                  <span className="font-semibold" style={{ color: "var(--text-strong)" }}>
                    Etapa {s.stage}: {s.name}
                  </span>
                  <StatusBadge
                    tone={s.status === "ok" ? "ok" : s.status === "error" ? "critical" : "warn"}
                  >
                    {s.status.toUpperCase()}
                  </StatusBadge>
                </div>
                <p className="mt-1 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                  {s.detail}
                </p>
              </div>
            ))}
          </div>

          {resetError && (
            <div
              className="lock-shake mt-3 rounded-xl p-3 text-xs"
              style={{
                background: "var(--accent-indigo-soft-bg)",
                border: "1px solid var(--border-accent)",
                color: "var(--text-strong)",
              }}
            >
              {resetError}
            </div>
          )}

          <div className="mt-5 flex justify-end gap-2">
            {killSwitchFrozen && (
              <StudioButton
                variant="primary"
                size="md"
                disabled={!report.verified_zero}
                onClick={() => void onResetQueue()}
                title={
                  report.verified_zero
                    ? "Descongelar cola local tras confirmar live_containers === 0"
                    : "Bloqueado (fail-closed) hasta verificar live_containers === 0"
                }
              >
                {report.verified_zero
                  ? "Descongelar Cola Local"
                  : "Desbloqueo Bloqueado (Fail-Closed)"}
              </StudioButton>
            )}
            <StudioButton variant="secondary" size="md" onClick={onClose}>
              Cerrar
            </StudioButton>
          </div>
        </div>
      </div>
    </div>
  );
}
