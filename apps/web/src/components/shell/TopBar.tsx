import { useMultiCloudSummary } from "../../hooks/useMultiCloudSummary";
import type {
  CloudProviderState,
  CloudStatusSnapshot,
  HealthStatus,
  KillSwitchReport,
} from "../../types/studio";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";

interface TopBarProps {
  health: HealthStatus | null;
  cloud: CloudStatusSnapshot | null;
  cloudProviders?: CloudProviderState[];
  wsConnected: boolean;
  killBusy: boolean;
  theme: "dark" | "light";
  isElectron?: boolean;
  lastKillReport: KillSwitchReport | null;
  onToggleTheme: () => void;
  onToggleMobileNav: () => void;
  onOpenCommandPalette: () => void;
  onOpenVault: () => void;
  onOpenVaultProviders: () => void;
  onTriggerKillSwitch: () => void;
}

export function TopBar({
  health,
  cloud,
  cloudProviders = [],
  wsConnected,
  killBusy,
  theme,
  isElectron = false,
  lastKillReport,
  onToggleTheme,
  onToggleMobileNav,
  onOpenCommandPalette,
  onOpenVault,
  onOpenVaultProviders,
  onTriggerKillSwitch,
}: TopBarProps) {
  const summary = useMultiCloudSummary(cloudProviders);

  const liveContainers = cloud?.live_containers ?? 0;
  const maxContainers = cloud?.max_containers ?? 10;
  const isFrozen = Boolean(cloud?.kill_switch_frozen || health?.kill_switch_frozen);
  const apiReady = health?.status === "ok";
  const hasActiveGpus = liveContainers > 0;

  return (
    <header
      className="studio-titlebar desktop-drag-region z-40 flex min-h-[48px] shrink-0 items-center justify-between gap-2 px-3 py-1.5"
      style={isElectron ? { paddingRight: "144px" } : undefined}
    >
      {/* Left: Brand Identity + Unified Telemetry Pill */}
      <div className="flex min-w-0 items-center gap-2.5">
        <StudioButton
          variant="secondary"
          size="sm"
          onClick={onToggleMobileNav}
          aria-label="Abrir menú lateral"
          className="desktop-no-drag h-8 w-8 px-0 lg:hidden"
        >
          <svg
            viewBox="0 0 24 24"
            className="h-4 w-4"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            aria-hidden="true"
          >
            <path d="M4 7h16M4 12h16M4 17h16" />
          </svg>
        </StudioButton>

        {/* Window Brand (Draggable) */}
        <div
          className="flex shrink-0 items-center gap-2 pr-2 lg:w-[214px] lg:border-r"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <img
            src="/studio-logo.svg"
            alt="Concert Remaster Studio v3.0"
            className="h-6 w-6 shrink-0 select-none"
            draggable={false}
          />
          <span
            className="font-display hidden truncate text-[13px] font-bold tracking-tight sm:inline"
            style={{ color: "var(--text-strong)" }}
          >
            Concert Remaster
          </span>
          <span className="gemini-gradient-badge hidden md:inline-flex">v3.0</span>
        </div>

        {/* Unified Telemetry Pill (tabular-nums) */}
        <div
          className="status-pill desktop-no-drag h-8 gap-2 py-0 text-[11px]"
          title={
            apiReady
              ? `API ${health?.db_mode ?? "WAL"} · ${wsConnected ? "WebSocket activo" : "Reconectando WS"}`
              : "Backend local sin conexión"
          }
        >
          {/* Connection status dot: static when idle (0% CPU), pulses only with active GPUs */}
          <span className="inline-flex items-center gap-1.5">
            {hasActiveGpus && !isFrozen ? (
              <span className="pulse-dot" />
            ) : (
              <span
                className="inline-block h-1.5 w-1.5 rounded-full"
                style={{
                  background:
                    apiReady && wsConnected ? "var(--accent-cyan)" : "var(--text-muted)",
                }}
              />
            )}
            <span
              className="font-mono-tabular hidden text-[10px] font-semibold uppercase sm:inline"
              style={{
                color: apiReady && wsConnected ? "var(--text-secondary)" : "var(--text-muted)",
              }}
            >
              {apiReady && wsConnected ? "WS" : "OFF"}
            </span>
          </span>

          <span style={{ color: "var(--border-strong)" }} aria-hidden="true">
            ·
          </span>

          {/* Active GPUs */}
          <span className="inline-flex items-center gap-1 font-mono-tabular">
            <span style={{ color: "var(--text-muted)" }}>GPUs</span>
            <span
              className="font-semibold"
              style={{
                color: isFrozen
                  ? "var(--text-strong)"
                  : hasActiveGpus
                  ? "var(--accent-cyan)"
                  : "var(--text-strong)",
              }}
            >
              {liveContainers}/{maxContainers}
            </span>
          </span>

          <span
            className="hidden sm:inline"
            style={{ color: "var(--border-strong)" }}
            aria-hidden="true"
          >
            ·
          </span>

          {/* Usable Multi-Cloud GPU Balance */}
          <button
            type="button"
            onClick={onOpenVaultProviders}
            className="hidden cursor-pointer items-center gap-1 font-mono-tabular transition-colors hover:opacity-90 sm:inline-flex"
            title="Abrir Saldos y Vencimientos Multi-Cloud en Bóveda"
          >
            <span style={{ color: "var(--text-muted)" }}>Saldo útil</span>
            <span className="font-semibold" style={{ color: "var(--text-strong)" }}>
              ${summary.usableGpuBalanceUsd.toFixed(2)}
            </span>
          </button>

          {/* Discreet Multi-Cloud Alert Chip (<=14d or >=85% cap) */}
          {summary.alertCount > 0 && (
            <>
              <span
                className="hidden md:inline"
                style={{ color: "var(--border-strong)" }}
                aria-hidden="true"
              >
                ·
              </span>
              <button
                type="button"
                onClick={onOpenVaultProviders}
                title={summary.alerts.map((a) => a.label).join(" · ")}
                className="hidden cursor-pointer items-center md:inline-flex"
              >
                <StatusBadge tone={summary.hasCriticalExpired ? "critical" : "warn"}>
                  {summary.alertCount} aviso{summary.alertCount > 1 ? "s" : ""}
                </StatusBadge>
              </button>
            </>
          )}

          {/* Post Kill-Switch Verification Chip */}
          {lastKillReport && (
            <StatusBadge
              tone={lastKillReport.verified_zero ? "ok" : "critical"}
              title={lastKillReport.telemetry_message}
            >
              {lastKillReport.verified_zero ? "0 vivos" : "Sin verificar"}
            </StatusBadge>
          )}
        </div>
      </div>

      {/* Right: Command Palette (Ctrl+K), Theme Toggle (150ms), Vault, Kill-Switch */}
      <div className="desktop-no-drag flex shrink-0 items-center gap-1.5">
        <StudioButton
          variant="secondary"
          size="sm"
          onClick={onOpenCommandPalette}
          title="Abrir Paleta de Comandos (Ctrl+K)"
          aria-label="Abrir Paleta de Comandos"
          className="px-2.5"
        >
          <svg
            viewBox="0 0 24 24"
            className="h-3.5 w-3.5"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.9"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <circle cx="11" cy="11" r="7" />
            <path d="M20 20l-3.5-3.5" />
          </svg>
          <span className="hidden xl:inline">Comandos</span>
          <span className="kbd-chip">Ctrl+K</span>
        </StudioButton>

        <StudioButton
          variant="secondary"
          size="sm"
          onClick={onToggleTheme}
          title={theme === "dark" ? "Cambiar a Modo Claro Ejecutivo" : "Cambiar a Modo Oscuro"}
          aria-label="Cambiar tema visual"
          className="px-2.5"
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
              aria-hidden="true"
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
              aria-hidden="true"
            >
              <path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79z" />
            </svg>
          )}
          <span className="hidden 2xl:inline">{theme === "dark" ? "Claro" : "Oscuro"}</span>
        </StudioButton>

        <StudioButton variant="secondary" size="sm" onClick={onOpenVault}>
          <svg
            viewBox="0 0 24 24"
            className="h-3.5 w-3.5"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.9"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <rect x="4" y="11" width="16" height="10" rx="2" />
            <path d="M8 11V7a4 4 0 0 1 8 0v4" />
          </svg>
          <span>Bóveda</span>
        </StudioButton>

        <StudioButton
          variant="inverse"
          size="sm"
          disabled={killBusy}
          onClick={onTriggerKillSwitch}
          title="Parada de emergencia Cloud en 4 etapas (Ctrl+Shift+K)"
        >
          <svg
            viewBox="0 0 24 24"
            className="h-3.5 w-3.5"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.1"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2" />
            <rect x="9" y="9" width="6" height="6" fill="currentColor" stroke="none" />
          </svg>
          <span>
            {killBusy ? "Deteniendo..." : isFrozen ? "Cola Congelada" : "Parada Cloud"}
          </span>
          <span className="hidden rounded border border-current/25 px-1.5 py-0.5 font-mono-tabular text-[10px] opacity-80 xl:inline">
            Ctrl+Shift+K
          </span>
        </StudioButton>
      </div>
    </header>
  );
}
