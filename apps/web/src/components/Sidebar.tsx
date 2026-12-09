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
        className={`glass-nav fixed inset-y-3 left-3 z-50 flex w-[240px] flex-col justify-between rounded-3xl p-4 transition-transform duration-300 lg:sticky lg:top-3 lg:z-20 lg:h-[calc(100vh-24px)] lg:translate-x-0 ${
          mobileOpen ? "translate-x-0" : "-translate-x-[272px]"
        }`}
      >
        <div className="space-y-6">
          {/* Brand Header + Mini Spinning Orbital Orb */}
          <div className="flex items-center gap-3 px-1 pt-1">
            <div className="relative flex h-10 w-10 shrink-0 items-center justify-center">
              <svg
                viewBox="0 0 48 48"
                className="orb-aura-spin h-10 w-10"
                aria-hidden="true"
              >
                <defs>
                  <linearGradient id="brandOrbGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stopColor="#3b82f6" />
                    <stop offset="50%" stopColor="#6366f1" />
                    <stop offset="100%" stopColor="#38bdf8" />
                  </linearGradient>
                </defs>
                <circle
                  cx="24"
                  cy="24"
                  r="19"
                  fill="none"
                  stroke="url(#brandOrbGrad)"
                  strokeWidth="1.75"
                  strokeDasharray="64 26"
                  strokeLinecap="round"
                />
                <circle
                  cx="24"
                  cy="24"
                  r="13"
                  fill="none"
                  stroke="url(#brandOrbGrad)"
                  strokeOpacity="0.45"
                  strokeWidth="1.25"
                  strokeDasharray="32 18"
                />
              </svg>
              <div
                className="absolute h-4 w-4 rounded-full"
                style={{
                  background: "linear-gradient(135deg, #38bdf8 0%, #3b82f6 55%, #6366f1 100%)",
                  boxShadow: "0 0 14px rgba(56, 189, 248, 0.55)",
                }}
              />
            </div>

            <div className="min-w-0">
              <div className="flex items-center gap-1.5">
                <span
                  className="font-display truncate text-sm font-bold tracking-tight"
                  style={{ color: "var(--text-strong)" }}
                >
                  Concert Remaster
                </span>
                <span className="gemini-gradient-badge">v2.0</span>
              </div>
              <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-muted)" }}>
                Cabina de Estudio
              </p>
            </div>
          </div>

          {/* Primary Navigation */}
          <nav className="space-y-1.5" aria-label="Navegacion de estudio">
            <div
              className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-widest"
              style={{ color: "var(--text-muted)" }}
            >
              Flujo de Trabajo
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
