import type {
  GpuSlotSnapshot,
  GpuSmokeTestResult,
  StudioOpsMap,
} from "../../types/studio";
import { StatusBadge } from "../ui/StatusBadge";

interface GpuSlotsMatrixProps {
  slots: GpuSlotSnapshot[];
  killSwitchFrozen: boolean;
  studioOps: StudioOpsMap;
}

function resolveSlotProviderTag(role?: string | null): string | null {
  if (!role) return null;
  const match = role.match(/\[(MOD|LGT|CRB|DAY|DGP)\]/i);
  return match ? match[1].toUpperCase() : null;
}

function formatChrono(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function phaseDisplay(phase?: string | null): string {
  if (!phase) return "EN COLA";
  return phase.replace(/_/g, " ");
}

export function GpuSlotsMatrix({
  slots,
  killSwitchFrozen,
  studioOps,
}: GpuSlotsMatrixProps) {
  const showDiagnostics =
    studioOps.gpu_smoke_test.status !== "idle" ||
    studioOps.sync_weights.status === "error" ||
    studioOps.redeploy.status === "error";

  const smokeResult =
    studioOps.gpu_smoke_test.result &&
    typeof (studioOps.gpu_smoke_test.result as GpuSmokeTestResult).engines === "object"
      ? (studioOps.gpu_smoke_test.result as GpuSmokeTestResult)
      : null;

  return (
    <div className="space-y-4">
      {/* GPU Preflight 5-Engine Diagnostics (when active or errored) */}
      {showDiagnostics && (
        <div className="glass-panel exec-stagger-2 rounded-2xl p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {studioOps.gpu_smoke_test.status === "running" && !killSwitchFrozen ? (
                <span className="pulse-dot" />
              ) : (
                <span className="pulse-dot-idle" />
              )}
              <h2
                className="font-display text-xs font-semibold uppercase tracking-wider"
                style={{ color: "var(--text-strong)" }}
              >
                Auto-Diagnóstico Silicio GPU Real (5 Motores Blackwell)
              </h2>
            </div>
            <span
              className="font-mono-tabular text-[11px]"
              style={{
                color:
                  studioOps.gpu_smoke_test.status === "ok"
                    ? "var(--accent-cyan)"
                    : studioOps.gpu_smoke_test.status === "error"
                    ? "var(--accent-indigo)"
                    : "var(--text-secondary)",
              }}
            >
              {studioOps.gpu_smoke_test.message ||
                studioOps.sync_weights.error ||
                studioOps.redeploy.error ||
                ""}
            </span>
          </div>

          {smokeResult && (
            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-5">
              {Object.entries(smokeResult.engines).map(([key, eng]) => {
                const ok = eng.status === "PASS";
                return (
                  <div
                    key={key}
                    className={`rounded-xl p-3 font-mono-tabular ${
                      ok ? "glass-card" : "glass-card-active"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className="truncate text-[11px] font-semibold"
                        style={{ color: "var(--text-strong)" }}
                        title={eng.label || key}
                      >
                        {eng.label || key}
                      </span>
                      <StatusBadge tone={ok ? "ok" : "critical"}>{eng.status}</StatusBadge>
                    </div>
                    <div className="mt-1 text-[10px]" style={{ color: "var(--text-muted)" }}>
                      {eng.elapsed_ms.toFixed(1)} ms · {eng.backend}
                    </div>
                    {eng.error && (
                      <div
                        className="mt-1.5 break-words text-[10px]"
                        style={{ color: "var(--accent-indigo)" }}
                      >
                        {eng.error}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {studioOps.gpu_smoke_test.status === "error" &&
            studioOps.gpu_smoke_test.error &&
            !smokeResult && (
              <div
                className="mt-2 rounded-xl p-2.5 font-mono-tabular text-[11px]"
                style={{
                  background: "var(--accent-indigo-soft-bg)",
                  border: "1px solid var(--border-accent)",
                  color: "var(--text-strong)",
                }}
              >
                {studioOps.gpu_smoke_test.error}
              </div>
            )}
        </div>
      )}

      {/* 10 GPU Slots Grid (S01-S09 VSR + S10 Hot Seal) */}
      <div className="glass-panel exec-stagger-2 rounded-2xl p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2
            className="font-display text-sm font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            Cuadrícula GPU (9 VSR + 1 Hot Seal)
          </h2>
          <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
            RTX-PRO-6000 Blackwell · sondeo automático 3s
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-5 xl:grid-cols-10">
          {slots.map((slot) => {
            const isRemoteGpu =
              (slot.status === "running" || slot.status === "sealing") &&
              Boolean(slot.modal_call_id);
            const isLocalUpload = slot.status === "uploading";
            const slotProviderTag = resolveSlotProviderTag(slot.role);

            return (
              <div
                key={slot.slot_index}
                className={`rounded-xl p-2.5 font-mono-tabular ${
                  isRemoteGpu || isLocalUpload ? "glass-card-active" : "glass-card"
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <div className="flex items-center gap-1">
                    <span
                      className="text-xs font-bold"
                      style={{
                        color: isRemoteGpu
                          ? "var(--accent-cyan)"
                          : isLocalUpload
                          ? "var(--accent-indigo)"
                          : "var(--text-strong)",
                      }}
                    >
                      S{String(slot.slot_index).padStart(2, "0")}
                    </span>
                    {slotProviderTag && (
                      <span
                        className="rounded px-1 text-[9px] font-bold"
                        style={{
                          background: "var(--accent-soft-bg)",
                          color: "var(--accent-blue)",
                        }}
                      >
                        [{slotProviderTag}]
                      </span>
                    )}
                  </div>
                  {isRemoteGpu && !killSwitchFrozen ? (
                    <span className="pulse-dot" />
                  ) : (
                    <span className="pulse-dot-idle" />
                  )}
                </div>

                <div
                  className="mt-1.5 truncate text-[10px] font-medium"
                  style={{
                    color: isRemoteGpu
                      ? "var(--accent-cyan)"
                      : isLocalUpload
                      ? "var(--accent-indigo)"
                      : "var(--text-secondary)",
                  }}
                  title={isLocalUpload ? "SUBIENDO VOLUME (LOCAL) · 0 GPUs Cloud" : undefined}
                >
                  {isLocalUpload
                    ? "SUBIENDO LOCAL"
                    : isRemoteGpu
                    ? phaseDisplay(slot.phase || (slot.slot_index === 10 ? "SEAL" : "VSR 3B"))
                    : slot.slot_index === 10
                    ? "Hot Seal"
                    : "VSR 3B"}
                </div>

                <div className="mt-0.5 truncate text-[10px]" style={{ color: "var(--text-muted)" }}>
                  {isLocalUpload
                    ? `${formatChrono(slot.elapsed_sec || 0)} · local`
                    : isRemoteGpu
                    ? `${formatChrono(slot.elapsed_sec || 0)} · s${slot.segment_index ?? 0}`
                    : slot.status}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
