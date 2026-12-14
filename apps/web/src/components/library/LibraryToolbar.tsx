import { useState, type FormEvent } from "react";
import type { DriveStatusResponse, TrafficLight } from "../../types/studio";
import { GlassCard } from "../ui/GlassCard";
import { StudioButton } from "../ui/StudioButton";

export type LibrarySourceTab = "local" | "gdrive";
export type TrafficFilter = "ALL" | TrafficLight;

interface LibraryToolbarProps {
  sourceTab: LibrarySourceTab;
  onChangeSourceTab: (tab: LibrarySourceTab) => void;
  assetCount: number;
  selectedCount: number;
  busy: boolean;
  driveStatus: DriveStatusResponse | null;
  trafficFilter: TrafficFilter;
  onChangeTrafficFilter: (filter: TrafficFilter) => void;
  trafficCounts: {
    all: number;
    verde: number;
    amarillo: number;
    rojo: number;
  };
  onPickNative: (mode: "files" | "folder") => Promise<void>;
  onScanManualPaths: (paths: string[]) => Promise<void>;
  onRescanLibrary: () => Promise<void>;
  onClearSelection: () => void;
  onClearLibrary: () => Promise<void>;
}

export function LibraryToolbar({
  sourceTab,
  onChangeSourceTab,
  assetCount,
  selectedCount,
  busy,
  driveStatus,
  trafficFilter,
  onChangeTrafficFilter,
  trafficCounts,
  onPickNative,
  onScanManualPaths,
  onRescanLibrary,
  onClearSelection,
  onClearLibrary,
}: LibraryToolbarProps) {
  const [manualPath, setManualPath] = useState("");
  const [confirmClearLibrary, setConfirmClearLibrary] = useState(false);

  const handleManualSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = manualPath.trim();
    if (!trimmed) return;
    await onScanManualPaths([trimmed]);
    setManualPath("");
  };

  return (
    <GlassCard variant="panel" accentBar padding="lg" className="exec-stagger-1">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1
            className="font-display text-xl font-bold tracking-tight"
            style={{ color: "var(--text-strong)" }}
          >
            Biblioteca de Conciertos
          </h1>
          <p className="mt-1 text-xs" style={{ color: "var(--text-secondary)" }}>
            Ingesta directa desde SSD local o staging reanudable desde Google Drive vía rclone.
          </p>
        </div>

        <div className="segmented-track" role="tablist" aria-label="Origen de medios">
          <button
            type="button"
            role="tab"
            aria-selected={sourceTab === "local"}
            onClick={() => onChangeSourceTab("local")}
            className={`segmented-item ${
              sourceTab === "local" ? "segmented-item-active" : ""
            }`}
          >
            Disco Local ({assetCount})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={sourceTab === "gdrive"}
            onClick={() => onChangeSourceTab("gdrive")}
            className={`segmented-item flex items-center gap-1.5 ${
              sourceTab === "gdrive" ? "segmented-item-active" : ""
            }`}
          >
            <span
              className={
                driveStatus?.remote_reachable ? "pulse-dot" : "pulse-dot-idle"
              }
            />
            Google Drive (En Vivo)
          </button>
        </div>
      </div>

      {sourceTab === "local" && (
        <div className="mt-4 space-y-3.5">
          {/* Primary Native Pickers + Maintenance Actions */}
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <StudioButton
                variant="primary"
                size="md"
                disabled={busy}
                onClick={() => void onPickNative("files")}
              >
                <svg
                  viewBox="0 0 24 24"
                  className="h-3.5 w-3.5"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <polyline points="14 2 14 8 20 8" />
                  <line x1="12" y1="18" x2="12" y2="12" />
                  <line x1="9" y1="15" x2="15" y2="15" />
                </svg>
                Añadir videos
              </StudioButton>

              <StudioButton
                variant="secondary"
                size="md"
                disabled={busy}
                onClick={() => void onPickNative("folder")}
              >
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
                  <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
                </svg>
                Añadir carpeta
              </StudioButton>

              <StudioButton
                variant="secondary"
                size="md"
                disabled={busy || assetCount === 0}
                onClick={() => void onRescanLibrary()}
                title="Re-ejecutar ffprobe sobre las rutas registradas"
              >
                {busy ? "Escaneando..." : "Re-escanear"}
              </StudioButton>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <StudioButton
                variant="secondary"
                size="md"
                disabled={selectedCount === 0}
                onClick={onClearSelection}
              >
                Limpiar selección ({selectedCount})
              </StudioButton>

              {!confirmClearLibrary ? (
                <StudioButton
                  variant="secondary"
                  size="md"
                  disabled={busy || assetCount === 0}
                  onClick={() => setConfirmClearLibrary(true)}
                  title="Quita registros de SQLite sin borrar archivos originales en disco"
                >
                  Vaciar biblioteca
                </StudioButton>
              ) : (
                <div
                  className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1"
                  style={{
                    background: "var(--accent-indigo-soft-bg)",
                    border: "1px solid var(--border-accent)",
                  }}
                >
                  <span
                    className="text-[11px] font-medium"
                    style={{ color: "var(--text-strong)" }}
                  >
                    Solo SQLite · ¿Confirmar?
                  </span>
                  <StudioButton
                    variant="primary"
                    size="xs"
                    disabled={busy}
                    onClick={async () => {
                      setConfirmClearLibrary(false);
                      await onClearLibrary();
                    }}
                  >
                    Sí, vaciar
                  </StudioButton>
                  <StudioButton
                    variant="secondary"
                    size="xs"
                    onClick={() => setConfirmClearLibrary(false)}
                  >
                    Cancelar
                  </StudioButton>
                </div>
              )}
            </div>
          </div>

          {/* Manual Path Scan Dropzone */}
          <form
            onSubmit={handleManualSubmit}
            className="studio-dropzone flex flex-wrap items-center gap-3 rounded-2xl p-2.5"
          >
            <div
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl"
              style={{
                background: "var(--accent-soft-bg)",
                color: "var(--accent-blue)",
              }}
            >
              <svg
                viewBox="0 0 24 24"
                className="h-4 w-4"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
            </div>

            <input
              type="text"
              value={manualPath}
              onChange={(e) => setManualPath(e.target.value)}
              placeholder="Pegar ruta local de video o carpeta (ej. D:\Conciertos\DVD_01\track01.vob)..."
              aria-label="Ruta local de video o carpeta"
              className="studio-input min-w-[240px] flex-1 font-mono-tabular text-xs"
            />

            <StudioButton
              type="submit"
              variant="secondary"
              size="md"
              disabled={busy || !manualPath.trim()}
            >
              {busy ? "Analizando..." : "Escanear ruta"}
            </StudioButton>
          </form>

          {/* Traffic Light Filters (Cool Spectrum) */}
          {assetCount > 0 && (
            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
              <div className="segmented-track" role="group" aria-label="Filtro por semáforo ADR-04">
                {(
                  [
                    { id: "ALL", label: `Todos (${trafficCounts.all})` },
                    { id: "VERDE", label: `Listo (${trafficCounts.verde})` },
                    { id: "AMARILLO", label: `Requiere Premaster (${trafficCounts.amarillo})` },
                    { id: "ROJO", label: `Bloqueado (${trafficCounts.rojo})` },
                  ] as const
                ).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onChangeTrafficFilter(item.id)}
                    className={`segmented-item px-2.5 py-1 text-[11px] font-mono-tabular ${
                      trafficFilter === item.id ? "segmented-item-active" : ""
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
              <span
                className="font-mono-tabular text-[11px]"
                style={{ color: "var(--text-muted)" }}
              >
                Semáforo Listo para IA (ADR-04) · lectura local nativa
              </span>
            </div>
          )}
        </div>
      )}
    </GlassCard>
  );
}
