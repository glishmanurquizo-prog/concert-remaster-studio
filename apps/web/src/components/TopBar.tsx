import { useEffect, useRef, useState } from "react";
import type {
  CloudStatusSnapshot,
  HealthStatus,
  KillSwitchReport,
  StudioOpsMap,
} from "../types/studio";

interface TopBarProps {
  health: HealthStatus | null;
  cloud: CloudStatusSnapshot | null;
  wsConnected: boolean;
  killBusy: boolean;
  theme: "dark" | "light";
  isElectron?: boolean;
  lastKillReport: KillSwitchReport | null;
  studioOps: StudioOpsMap;
  onToggleTheme: () => void;
  onToggleMobileNav: () => void;
  onOpenVault: () => void;
  onRefreshStatus: () => Promise<void>;
  onRedeployModal: () => Promise<void>;
  onSyncWeights: () => Promise<void>;
  onRunGpuSmokeTest: () => Promise<void>;
  onOpenMonitor: () => void;
  onTriggerKillSwitch: () => void;
}

export function TopBar({
  health,
  cloud,
  wsConnected,
  killBusy,
  theme,
  isElectron = false,
  lastKillReport,
  studioOps,
  onToggleTheme,
  onToggleMobileNav,
  onOpenVault,
  onRefreshStatus,
  onRedeployModal,
  onSyncWeights,
  onRunGpuSmokeTest,
  onOpenMonitor,
  onTriggerKillSwitch,
}: TopBarProps) {
  const [statusMenuOpen, setStatusMenuOpen] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const statusMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!statusMenuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (statusMenuRef.current && !statusMenuRef.current.contains(e.target as Node)) {
        setStatusMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setStatusMenuOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [statusMenuOpen]);
  const liveContainers = cloud?.live_containers ?? null;
  const maxContainers = cloud?.max_containers ?? 10;
  const spentToday = cloud?.spent_today_usd ?? 0;
  const maxDaily = cloud?.max_daily_usd ?? 25;
  const isFrozen = Boolean(cloud?.kill_switch_frozen || health?.kill_switch_frozen);
  const apiReady = health?.status === "ok";
  const anyOpRunning =
    studioOps.redeploy.status === "running" ||
    studioOps.sync_weights.status === "running" ||
    studioOps.gpu_smoke_test.status === "running";
  const anyOpError =
    studioOps.redeploy.status === "error" ||
    studioOps.sync_weights.status === "error" ||
    studioOps.gpu_smoke_test.status === "error";

  return (
    <header
      className="studio-titlebar desktop-drag-region z-40 flex min-h-[46px] shrink-0 items-center justify-between gap-2 px-3 py-1.5"
      style={isElectron ? { paddingRight: "144px" } : undefined}
    >
      {/* Left: Brand Identity + Mobile Nav Toggle + Live Telemetry Pills */}
      <div className="flex min-w-0 items-center gap-2">
        <button
          type="button"
          onClick={onToggleMobileNav}
          aria-label="Abrir menu lateral"
          className="btn-expressive desktop-no-drag h-8 w-8 p-0 lg:hidden"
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

        {/* Integrated Window Title Brand (draggable) */}
        <div className="flex shrink-0 items-center gap-2 pr-2 lg:w-[214px] lg:border-r" style={{ borderColor: "var(--border-subtle)" }}>
          <img
            src="/studio-logo.svg"
            alt="Concert Remaster Studio v2.0"
            className="h-6 w-6 shrink-0 select-none"
            draggable={false}
          />
          <span
            className="font-display hidden truncate text-[13px] font-bold tracking-tight sm:inline"
            style={{ color: "var(--text-strong)" }}
          >
            Concert Remaster
          </span>
          <span className="gemini-gradient-badge hidden md:inline-flex">v2.0</span>
        </div>

        {/* Live API WAL + WS Status Pill */}
        <div className="status-pill desktop-no-drag h-7 py-0 text-[11px]">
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
        <div className="status-pill desktop-no-drag h-7 py-0 text-[11px]">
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
          {lastKillReport && (
            <span
              className="rounded-full px-1.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
              style={{
                background: lastKillReport.verified_zero
                  ? "var(--accent-cyan-soft-bg)"
                  : "var(--accent-indigo-soft-bg)",
                color: lastKillReport.verified_zero
                  ? "var(--accent-cyan)"
                  : "var(--accent-indigo)",
              }}
              title={lastKillReport.telemetry_message}
            >
              {lastKillReport.verified_zero ? "0 vivos" : "Sin verificar"}
            </span>
          )}
        </div>

        {/* Daily Spend */}
        <div className="status-pill desktop-no-drag hidden h-7 py-0 text-[11px] xl:inline-flex">
          <span style={{ color: "var(--text-secondary)" }}>Gasto</span>
          <span
            className="font-mono-tabular font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            ${spentToday.toFixed(4)}
          </span>
          <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
            / ${maxDaily.toFixed(2)}
          </span>
        </div>
      </div>

      {/* Right: Studio Status/Update Menu, Theme Toggle, Vault DPAPI, Kill-Switch */}
      <div className="desktop-no-drag relative flex shrink-0 items-center gap-1.5">
        <div className="relative" ref={statusMenuRef}>
          <button
            type="button"
            onClick={() => setStatusMenuOpen((prev) => !prev)}
            title="Estado del estudio y herramientas Cloud (sin terminal)"
            aria-label="Estado y actualizacion del estudio"
            className="btn-expressive h-8 gap-1.5 rounded-lg px-2.5 text-xs"
          >
            <span
              className={
                anyOpRunning || refreshing
                  ? "pulse-dot"
                  : apiReady && !anyOpError
                  ? "pulse-dot"
                  : "pulse-dot-idle"
              }
            />
            <span className="hidden 2xl:inline">
              {anyOpRunning ? "Actualizando" : anyOpError ? "Revisar Estado" : "Estado"}
            </span>
            <span className="font-mono-tabular text-[10px] opacity-80">
              v{health?.version || "2.0"}
            </span>
          </button>

          {statusMenuOpen && (
            <div
              className="glass-panel desktop-no-drag absolute right-0 mt-2 w-72 rounded-2xl p-3 shadow-xl"
              style={{ zIndex: 60 }}
            >
              <div className="flex items-center justify-between border-b pb-2" style={{ borderColor: "var(--border-subtle)" }}>
                <span className="font-display text-xs font-semibold" style={{ color: "var(--text-strong)" }}>
                  Cabina de Control
                </span>
                <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
                  {apiReady ? "Servicio activo" : "Sin conexion"}
                </span>
              </div>

              <div className="mt-2 space-y-1.5">
                <button
                  type="button"
                  disabled={refreshing}
                  onClick={async () => {
                    setRefreshing(true);
                    try {
                      await onRefreshStatus();
                    } finally {
                      setRefreshing(false);
                      setStatusMenuOpen(false);
                    }
                  }}
                  className="btn-expressive h-8 w-full justify-between px-3 text-xs"
                >
                  <span>{refreshing ? "Refrescando..." : "Actualizar estado local y Cloud"}</span>
                  <span className="font-mono-tabular text-[10px] opacity-70">SYNC</span>
                </button>

                <button
                  type="button"
                  disabled={studioOps.redeploy.status === "running"}
                  onClick={() => {
                    setStatusMenuOpen(false);
                    onOpenMonitor();
                    void onRedeployModal();
                  }}
                  className="btn-expressive h-8 w-full justify-between px-3 text-xs"
                >
                  <span>Redesplegar Modal</span>
                  <span className="font-mono-tabular text-[10px] uppercase opacity-75">
                    {studioOps.redeploy.status === "idle" ? "LISTO" : studioOps.redeploy.status}
                  </span>
                </button>

                <button
                  type="button"
                  disabled={isFrozen || studioOps.sync_weights.status === "running"}
                  onClick={() => {
                    setStatusMenuOpen(false);
                    onOpenMonitor();
                    void onSyncWeights();
                  }}
                  className="btn-expressive h-8 w-full justify-between px-3 text-xs"
                >
                  <span>Sincronizar Pesos Cloud</span>
                  <span className="font-mono-tabular text-[10px] opacity-75">$0.00</span>
                </button>

                <button
                  type="button"
                  disabled={isFrozen || studioOps.gpu_smoke_test.status === "running"}
                  onClick={() => {
                    setStatusMenuOpen(false);
                    onOpenMonitor();
                    void onRunGpuSmokeTest();
                  }}
                  className="btn-gemini-shimmer h-8 w-full justify-between px-3 text-xs"
                >
                  <span>Test GPU Real (10s)</span>
                  <span className="font-mono-tabular text-[10px] opacity-85">~$0.01</span>
                </button>
              </div>
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onToggleTheme}
          title={theme === "dark" ? "Cambiar a Modo Claro Ejecutivo" : "Cambiar a Modo Oscuro"}
          aria-label="Cambiar tema visual"
          className="btn-expressive h-8 rounded-lg px-2.5 text-xs"
        >
          {theme === "dark" ? (
            <svg
              viewBox="0 0 24 24"
              className="h-3.5 w-3.5"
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
              className="h-3.5 w-3.5"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79z" />
            </svg>
          )}
          <span className="hidden 2xl:inline">{theme === "dark" ? "Claro" : "Oscuro"}</span>
        </button>

        <button
          type="button"
          onClick={onOpenVault}
          className="btn-expressive h-8 rounded-lg px-3 text-xs"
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
          className="btn-inverse h-8 rounded-lg px-3 text-xs"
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
          <span className="hidden rounded border border-current/25 px-1.5 py-0.5 font-mono-tabular text-[10px] opacity-80 xl:inline">
            Ctrl+Shift+K
          </span>
        </button>
      </div>
    </header>
  );
}
