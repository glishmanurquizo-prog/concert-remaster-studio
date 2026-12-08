import type { CloudStatusSnapshot, HealthStatus, KillSwitchReport } from "../types/studio";

interface TopBarProps {
  health: HealthStatus | null;
  cloud: CloudStatusSnapshot | null;
  wsConnected: boolean;
  killBusy: boolean;
  lastKillReport: KillSwitchReport | null;
  onOpenVault: () => void;
  onTriggerKillSwitch: () => void;
}

export function TopBar({
  health,
  cloud,
  wsConnected,
  killBusy,
  lastKillReport,
  onOpenVault,
  onTriggerKillSwitch,
}: TopBarProps) {
  const liveContainers = cloud?.live_containers ?? null;
  const maxContainers = cloud?.max_containers ?? 10;
  const spentToday = cloud?.spent_today_usd ?? 0;
  const maxDaily = cloud?.max_daily_usd ?? 25;
  const isFrozen = cloud?.kill_switch_frozen || health?.kill_switch_frozen || false;

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-[#0c0f15]/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-3 px-4 py-2.5">
        <div className="flex items-center gap-3">
          <div className="h-7 w-1.5 rounded-xs bg-amber-500" />
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-wider text-slate-100 uppercase">
                Concert Remaster Studio
              </h1>
              <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono-tabular text-[11px] text-amber-400">
                v2.0
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Masterizacion Forense 10-bit Oklab / Blackwell RTX-PRO-6000
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          {/* Backend / SQLite WAL badge */}
          <div className="flex items-center gap-2 rounded border border-slate-800 bg-[#121620] px-2.5 py-1.5">
            <span
              className={`h-2 w-2 rounded-full ${
                health?.status === "ok" ? "bg-emerald-500" : "bg-rose-500"
              }`}
            />
            <span className="text-slate-400">API / SQLite</span>
            <span className="font-mono-tabular font-medium text-slate-200 uppercase">
              {health ? health.db_mode : "OFFLINE"}
            </span>
            <span
              className={`ml-1 rounded px-1 py-0.5 text-[10px] font-medium ${
                wsConnected
                  ? "bg-emerald-950/80 text-emerald-300"
                  : "bg-slate-800 text-slate-400"
              }`}
            >
              {wsConnected ? "WS VIVO" : "WS RECON"}
            </span>
          </div>

          {/* Live containers counter */}
          <div className="flex items-center gap-2 rounded border border-slate-800 bg-[#121620] px-2.5 py-1.5">
            <span className="text-slate-400">Contenedores</span>
            <span
              className={`font-mono-tabular font-semibold ${
                liveContainers === 0 ? "text-emerald-400" : "text-amber-400"
              }`}
            >
              {liveContainers === null ? "Sin verificar" : `${liveContainers}/${maxContainers}`}
            </span>
            {lastKillReport?.verified_zero && (
              <span className="rounded bg-emerald-950 px-1.5 py-0.5 font-mono-tabular text-[10px] text-emerald-300">
                live_containers == 0
              </span>
            )}
          </div>

          {/* Cycle Spend */}
          <div className="flex items-center gap-2 rounded border border-slate-800 bg-[#121620] px-2.5 py-1.5">
            <span className="text-slate-400">Gasto Dia</span>
            <span className="font-mono-tabular font-semibold text-slate-100">
              ${spentToday.toFixed(4)}
            </span>
            <span className="font-mono-tabular text-[11px] text-slate-500">
              / ${maxDaily.toFixed(2)} USD
            </span>
          </div>

          {/* Vault button */}
          <button
            type="button"
            onClick={onOpenVault}
            className="cursor-pointer rounded border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500 hover:bg-slate-800"
          >
            Boveda DPAPI
          </button>

          {/* Kill-Switch */}
          <button
            type="button"
            disabled={killBusy}
            onClick={onTriggerKillSwitch}
            title="Paro de emergencia en 4 etapas (Ctrl+Shift+K)"
            className={`cursor-pointer rounded border px-3.5 py-1.5 text-xs font-bold tracking-wide uppercase transition ${
              isFrozen
                ? "border-rose-500 bg-rose-700 text-white hover:bg-rose-600"
                : "border-rose-700 bg-rose-950/90 text-rose-200 hover:border-rose-500 hover:bg-rose-800 hover:text-white"
            } disabled:opacity-50`}
          >
            {killBusy ? "Deteniendo..." : "Kill-Switch (Ctrl+Shift+K)"}
          </button>
        </div>
      </div>
    </header>
  );
}
