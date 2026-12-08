import type { KillSwitchReport } from "../types/studio";

interface KillSwitchModalProps {
  report: KillSwitchReport | null;
  killSwitchFrozen: boolean;
  resetError: string;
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

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4">
      <div className="w-full max-w-lg rounded-md border border-rose-700 bg-[#10141c] p-5 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <h3 className="text-sm font-bold uppercase tracking-wider text-rose-300">
            Reporte Kill-Switch Global (4 Etapas)
          </h3>
          <span
            className={`rounded px-2 py-0.5 font-mono-tabular text-xs font-bold ${
              report.verified_zero
                ? "bg-emerald-950 text-emerald-300"
                : "bg-rose-950 text-rose-300"
            }`}
          >
            {report.verified_zero || report.live_containers > 0
              ? `Contenedores: ${report.live_containers}` : "Contenedores sin verificar"}
          </span>
        </div>

        <p className="mt-3 text-xs text-slate-200">{report.telemetry_message}</p>

        <div className="mt-3 space-y-2">
          {report.stages.map((s) => (
            <div
              key={s.stage}
              className="rounded border border-slate-800 bg-[#0b0e14] px-3 py-2 text-xs"
            >
              <div className="flex items-center justify-between font-mono-tabular">
                <span className="font-semibold text-slate-200">
                  Etapa {s.stage}: {s.name}
                </span>
                <span
                  className={
                    s.status === "ok"
                      ? "text-emerald-400"
                      : s.status === "warn"
                      ? "text-amber-400"
                      : "text-rose-400"
                  }
                >
                  {s.status.toUpperCase()}
                </span>
              </div>
              <p className="mt-0.5 text-[11px] text-slate-400">{s.detail}</p>
            </div>
          ))}
        </div>

        {resetError && <p role="alert" className="mt-3 text-xs text-rose-300">{resetError}</p>}
        <div className="mt-4 flex justify-end gap-2">
          {killSwitchFrozen && report.verified_zero && (
            <button
              type="button"
              onClick={onResetQueue}
              className="cursor-pointer rounded border border-amber-600 bg-amber-600/20 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-600/30"
            >
              Descongelar Cola Local
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            className="cursor-pointer rounded border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
          >
            Cerrar
          </button>
        </div>
      </div>
    </div>
  );
}
