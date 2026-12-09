import type { CloudStatusSnapshot, HealthStatus, KillSwitchReport } from "../types/studio";

interface TopBarProps {
  health: HealthStatus | null;
  cloud: CloudStatusSnapshot | null;
  wsConnected: boolean;
  killBusy: boolean;
  theme: "dark" | "light";
  lastKillReport: KillSwitchReport | null;
  onToggleTheme: () => void;
  onToggleMobileNav: () => void;
  onOpenVault: () => void;
  onTriggerKillSwitch: () => void;
}

export function TopBar({
  health,
  cloud,
  wsConnected,
  killBusy,
  theme,
  lastKillReport,
  onToggleTheme,
  onToggleMobileNav,
  onOpenVault,
  onTriggerKillSwitch,
}: TopBarProps) {
  const liveContainers = cloud?.live_containers ?? null;
  const maxContainers = cloud?.max_containers ?? 10;
  const spentToday = cloud?.spent_today_usd ?? 0;
  const maxDaily = cloud?.max_daily_usd ?? 25;
  const isFrozen = Boolean(cloud?.kill_switch_frozen || health?.kill_switch_frozen);
  const apiReady = health?.status === "ok";

  return (
    <header className="glass-nav sticky top-3 z-30 flex flex-wrap items-center justify-between gap-3 rounded-3xl px-4 py-2.5">
      {/* Left: Mobile Nav Toggle + Compact Live Telemetry Pills */}
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={onToggleMobileNav}
          aria-label="Abrir menu lateral"
          className="btn-expressive h-9 w-9 p-0 lg:hidden"
        >
          <svg
            viewBox="0 0 24 24"
            className="h-4 w-4"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
          >
            <path d="M4 7h16M4 12h16M4 17h16" />
          </svg>
        </button>

        {/* Live API WAL + WS Status Pill */}
        <div className="status-pill text-xs">
          <span className={apiReady && wsConnected ? "pulse-dot" : "pulse-dot-idle"} />
          <span style={{ color: "var(--text-secondary)" }}>API</span>
          <span
            className="font-mono-tabular font-semibold uppercase"
            style={{ color: "var(--text-strong)" }}
          >
            {apiReady ? health.db_mode : "OFFLINE"}
          </span>
          <span className="mx-0.5" style={{ color: "var(--border-strong)" }}>
            ·
          </span>
          <span
            className="font-mono-tabular text-[11px]"
            style={{ color: wsConnected ? "var(--accent-cyan)" : "var(--text-muted)" }}
          >
            {wsConnected ? "WS activo" : "Reconectando"}
          </span>
        </div>

        {/* GPU Containers Counter */}
        <div className="status-pill text-xs">
          <span style={{ color: "var(--text-secondary)" }}>GPUs</span>
          <span
            className="font-mono-tabular font-semibold"
            style={{
              color:
                liveContainers !== null && liveContainers > 0
                  ? "var(--accent-cyan)"
                  : "var(--text-strong)",
            }}
          >
            {liveContainers === null ? `0/${maxContainers}` : `${liveContainers}/${maxContainers}`}
          </span>
          {lastKillReport?.verified_zero && (
            <span
              className="rounded-full px-1.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
              style={{
                background: "var(--accent-cyan-soft-bg)",
                color: "var(--accent-cyan)",
              }}
            >
              0 vivos
            </span>
          )}
        </div>

        {/* Daily Spend */}
        <div className="status-pill hidden text-xs sm:inline-flex">
          <span style={{ color: "var(--text-secondary)" }}>Gasto</span>
          <span
            className="font-mono-tabular font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            ${spentToday.toFixed(4)}
          </span>
          <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
            / ${maxDaily.toFixed(2)}
          </span>
        </div>
      </div>

      {/* Right: Theme Toggle, Vault DPAPI, Inverse-Contrast Kill-Switch */}
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={onToggleTheme}
          title={theme === "dark" ? "Cambiar a Modo Claro Ejecutivo" : "Cambiar a Modo Oscuro"}
          aria-label="Cambiar tema visual"
          className="btn-expressive h-9 px-3 text-xs"
        >
          {theme === "dark" ? (
            <svg
              viewBox="0 0 24 24"
              className="h-4 w-4"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <circle cx="12" cy="12" r="4" />
              <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
            </svg>
          ) : (
            <svg
              viewBox="0 0 24 24"
              className="h-4 w-4"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79z" />
            </svg>
          )}
          <span className="hidden xl:inline">{theme === "dark" ? "Claro" : "Oscuro"}</span>
        </button>

        <button
          type="button"
          onClick={onOpenVault}
          className="btn-expressive h-9 px-3.5 text-xs"
        >
          <svg
            viewBox="0 0 24 24"
            className="h-3.5 w-3.5"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.9"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <rect x="4" y="11" width="16" height="10" rx="2" />
            <path d="M8 11V7a4 4 0 0 1 8 0v4" />
          </svg>
          Boveda
        </button>

        <button
          type="button"
          disabled={killBusy}
          onClick={onTriggerKillSwitch}
          title="Parada de emergencia Cloud en 4 etapas (Ctrl+Shift+K)"
          className="btn-inverse h-9 px-3.5 text-xs"
        >
          <svg
            viewBox="0 0 24 24"
            className="h-3.5 w-3.5"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.1"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2" />
            <rect x="9" y="9" width="6" height="6" fill="currentColor" stroke="none" />
          </svg>
          <span>{killBusy ? "Deteniendo..." : isFrozen ? "Cola Congelada" : "Parada Cloud"}</span>
          <span className="hidden rounded-md border border-current/25 px-1.5 py-0.5 font-mono-tabular text-[10px] opacity-80 sm:inline">
            Ctrl+Shift+K
          </span>
        </button>
      </div>
    </header>
  );
}
