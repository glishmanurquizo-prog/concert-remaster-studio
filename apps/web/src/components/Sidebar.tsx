export type StudioSection = "library" | "mastering" | "monitor" | "qa";

interface SidebarProps {
  activeSection: StudioSection;
  assetCount: number;
  selectedCount: number;
  hasActiveBatch: boolean;
  qaReadyCount: number;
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
  mobileOpen,
  onSelectSection,
  onCloseMobile,
}: SidebarProps) {
  const handleNav = (section: StudioSection) => {
    onSelectSection(section);
    onCloseMobile();
  };

  return (
    <>
      {mobileOpen && (
        <div
          onClick={onCloseMobile}
          className="fixed inset-0 z-40 lg:hidden"
          style={{ background: "var(--modal-scrim)" }}
        />
      )}

      <aside
        className={`studio-sidebar-rail fixed inset-y-0 top-[46px] left-0 z-50 flex w-[228px] shrink-0 flex-col justify-between p-3.5 transition-transform duration-300 lg:static lg:top-auto lg:z-20 lg:h-full lg:translate-x-0 ${
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="space-y-4">
          {/* Primary Navigation */}
          <nav className="space-y-1" aria-label="Navegacion de estudio">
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
              <span className="flex items-center gap-2.5 text-[13px] font-medium">
                <svg
                  viewBox="0 0 24 24"
                  className="h-4 w-4 shrink-0"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <path d="M4 6h16M4 12h16M4 18h10" />
                </svg>
                Biblioteca
              </span>
              <span className="flex items-center gap-1 font-mono-tabular text-[11px]">
                {selectedCount > 0 && (
                  <span
                    className="rounded-full px-1.5 py-0.5 text-[10px] font-semibold"
                    style={{
                      background: "var(--accent-soft-bg)",
                      color: "var(--accent-blue)",
                    }}
                  >
                    {selectedCount} sel
                  </span>
                )}
                <span style={{ color: "var(--text-muted)" }}>{assetCount}</span>
              </span>
            </button>

            <button
              type="button"
              onClick={() => handleNav("mastering")}
              className={`nav-item ${activeSection === "mastering" ? "nav-active-glow" : ""}`}
            >
              <span className="flex items-center gap-2.5 text-[13px] font-medium">
                <svg
                  viewBox="0 0 24 24"
                  className="h-4 w-4 shrink-0"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <path d="M12 3v18M5 8v8M19 8v8M8.5 5.5v13M15.5 5.5v13" />
                </svg>
                Masterizacion
              </span>
            </button>

            <button
              type="button"
              onClick={() => handleNav("monitor")}
              className={`nav-item ${activeSection === "monitor" ? "nav-active-glow" : ""}`}
            >
              <span className="flex items-center gap-2.5 text-[13px] font-medium">
                <svg
                  viewBox="0 0 24 24"
                  className="h-4 w-4 shrink-0"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <rect x="3" y="4" width="18" height="12" rx="2" />
                  <path d="M8 20h8M12 16v4" />
                </svg>
                Monitor en Vivo
              </span>
              {hasActiveBatch && <span className="pulse-dot" title="Lote activo" />}
            </button>

            <button
              type="button"
              onClick={() => handleNav("qa")}
              className={`nav-item ${activeSection === "qa" ? "nav-active-glow" : ""}`}
            >
              <span className="flex items-center gap-2.5 text-[13px] font-medium">
                <svg
                  viewBox="0 0 24 24"
                  className="h-4 w-4 shrink-0"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <path d="M12 3v18M4 7h6v10H4zM14 7h6v10h-6z" />
                </svg>
                QA y Visor A/B
              </span>
              {qaReadyCount > 0 && (
                <span
                  className="rounded-full px-1.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
                  style={{
                    background: "var(--accent-cyan-soft-bg)",
                    color: "var(--accent-cyan)",
                  }}
                >
                  {qaReadyCount}
                </span>
              )}
            </button>
          </nav>
        </div>

        {/* Bottom Engine Summary */}
        <div className="glass-card rounded-2xl p-3">
          <div className="flex items-center gap-2">
            <span className="pulse-dot" />
            <span
              className="font-mono-tabular text-[11px] font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              RTX-PRO-6000
            </span>
          </div>
          <p className="mt-1 font-mono-tabular text-[10px]" style={{ color: "var(--text-secondary)" }}>
            SeedVR2-3B · Oklab 10-bit
          </p>
          <p className="mt-0.5 font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
            sm_120 · BT.709 1-1-1 tv
          </p>
        </div>
      </aside>
    </>
  );
}
