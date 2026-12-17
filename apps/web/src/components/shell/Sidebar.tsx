import { useMultiCloudSummary } from "../../hooks/useMultiCloudSummary";
import type { CloudProviderState } from "../../types/studio";
import { StatusBadge } from "../ui/StatusBadge";

export type StudioSection = "library" | "mastering" | "monitor" | "qa";

interface SidebarProps {
  activeSection: StudioSection;
  assetCount: number;
  selectedCount: number;
  hasActiveBatch: boolean;
  qaReadyCount: number;
  cloudProviders?: CloudProviderState[];
  killSwitchFrozen?: boolean;
  mobileOpen: boolean;
  onSelectSection: (section: StudioSection) => void;
  onCloseMobile: () => void;
}

export function Sidebar({
  activeSection,
  assetCount,
  selectedCount,
  hasActiveBatch,
  qaReadyCount,
  cloudProviders = [],
  killSwitchFrozen = false,
  mobileOpen,
  onSelectSection,
  onCloseMobile,
}: SidebarProps) {
  const summary = useMultiCloudSummary(cloudProviders);
  const enabledGpuCount = summary.enabledGpuProviders.length;
  const routingActive = enabledGpuCount > 1;

  const handleNav = (section: StudioSection) => {
    onSelectSection(section);
    onCloseMobile();
  };

  return (
    <>
      {mobileOpen && (
        <div
          onClick={onCloseMobile}
          className="studio-scrim fixed inset-0 z-40 lg:hidden"
        />
      )}

      <aside
        className={`studio-sidebar-rail fixed inset-y-0 top-[48px] left-0 z-50 flex w-[228px] shrink-0 flex-col justify-between p-3 transition-transform duration-200 lg:static lg:top-auto lg:z-20 lg:h-full lg:translate-x-0 ${
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="space-y-4">
          <nav className="space-y-1" aria-label="Navegación de estudio">
            <div
              className="px-2 pb-1.5 text-[10px] font-semibold uppercase tracking-widest"
              style={{ color: "var(--text-muted)" }}
            >
              Cabina de Estudio
            </div>

            <button
              type="button"
              onClick={() => handleNav("library")}
              className={`nav-item ${activeSection === "library" ? "nav-active-glow" : ""}`}
            >
              <span className="flex min-w-0 items-center gap-2.5 text-[13px] font-medium">
                <svg
                  viewBox="0 0 24 24"
                  className="h-4 w-4 shrink-0"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M4 6h16M4 12h16M4 18h10" />
                </svg>
                <span className="truncate">Biblioteca</span>
              </span>
              <span className="flex shrink-0 items-center gap-1.5 font-mono-tabular text-[11px]">
                {selectedCount > 0 ? (
                  <StatusBadge tone="accent">{selectedCount} sel</StatusBadge>
                ) : (
                  <span style={{ color: "var(--text-muted)" }}>{assetCount}</span>
                )}
                <span className="kbd-chip hidden xl:inline-flex">Alt+1</span>
              </span>
            </button>

            <button
              type="button"
              onClick={() => handleNav("mastering")}
              className={`nav-item ${activeSection === "mastering" ? "nav-active-glow" : ""}`}
            >
              <span className="flex min-w-0 items-center gap-2.5 text-[13px] font-medium">
                <svg
                  viewBox="0 0 24 24"
                  className="h-4 w-4 shrink-0"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M12 3v18M5 8v8M19 8v8M8.5 5.5v13M15.5 5.5v13" />
                </svg>
                <span className="truncate">Masterización</span>
              </span>
              <span className="kbd-chip hidden shrink-0 xl:inline-flex">Alt+2</span>
            </button>

            <button
              type="button"
              onClick={() => handleNav("monitor")}
              className={`nav-item ${activeSection === "monitor" ? "nav-active-glow" : ""}`}
            >
              <span className="flex min-w-0 items-center gap-2.5 text-[13px] font-medium">
                <svg
                  viewBox="0 0 24 24"
                  className="h-4 w-4 shrink-0"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <rect x="3" y="4" width="18" height="12" rx="2" />
                  <path d="M8 20h8M12 16v4" />
                </svg>
                <span className="truncate">Monitor en Vivo</span>
              </span>
              <span className="flex shrink-0 items-center gap-1.5">
                {hasActiveBatch && !killSwitchFrozen && (
                  <span className="pulse-dot" title="Lote activo" />
                )}
                <span className="kbd-chip hidden xl:inline-flex">Alt+3</span>
              </span>
            </button>

            <button
              type="button"
              onClick={() => handleNav("qa")}
              className={`nav-item ${activeSection === "qa" ? "nav-active-glow" : ""}`}
            >
              <span className="flex min-w-0 items-center gap-2.5 text-[13px] font-medium">
                <svg
                  viewBox="0 0 24 24"
                  className="h-4 w-4 shrink-0"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M12 3v18M4 7h6v10H4zM14 7h6v10h-6z" />
                </svg>
                <span className="truncate">QA y Visor A/B</span>
              </span>
              <span className="flex shrink-0 items-center gap-1.5">
                {qaReadyCount > 0 && <StatusBadge tone="ok">{qaReadyCount}</StatusBadge>}
                <span className="kbd-chip hidden xl:inline-flex">Alt+4</span>
              </span>
            </button>
          </nav>
        </div>

        {/* Bottom Routing & Engine Summary (0% CPU at idle) */}
        <div className="glass-card rounded-2xl p-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {hasActiveBatch && !killSwitchFrozen ? (
                <span className="pulse-dot" />
              ) : (
                <span
                  className="inline-block h-1.5 w-1.5 rounded-full"
                  style={{
                    background: killSwitchFrozen
                      ? "var(--inverse-bg)"
                      : routingActive
                      ? "var(--accent-cyan)"
                      : "var(--accent-blue)",
                  }}
                />
              )}
              <span
                className="font-mono-tabular text-[11px] font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                {killSwitchFrozen
                  ? "COLA CONGELADA"
                  : routingActive
                  ? "Multi-Cloud"
                  : "Modal Starter"}
              </span>
            </div>
            <span
              className="font-mono-tabular text-[10px] font-semibold"
              style={{ color: "var(--accent-cyan)" }}
            >
              {enabledGpuCount || 1} GPU{enabledGpuCount === 1 || enabledGpuCount === 0 ? "" : "s"}
            </span>
          </div>
          <p className="mt-1 font-mono-tabular text-[10px]" style={{ color: "var(--text-secondary)" }}>
            SeedVR2-3B · Oklab 10-bit
          </p>
          <p className="mt-0.5 font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
            Blackwell sm_120 · BT.709 tv
          </p>
        </div>
      </aside>
    </>
  );
}
