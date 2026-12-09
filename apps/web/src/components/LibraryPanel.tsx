import { useState } from "react";
import type { MediaAsset, TrafficLight } from "../types/studio";

interface LibraryPanelProps {
  assets: MediaAsset[];
  selectedIds: string[];
  busy: boolean;
  onPickNative: (mode: "files" | "folder") => Promise<void>;
  onScanManualPaths: (paths: string[]) => Promise<void>;
  onToggleSelect: (id: string) => void;
  onSelectAll: (ids: string[]) => void;
  onDeleteAsset: (id: string) => Promise<void>;
  onContinueToMastering: () => void;
}

function formatDuration(sec: number): string {
  const total = Math.max(0, Math.round(sec));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatFpsShort(num: number, den: number): string {
  if (!den) return "29.97 fps";
  return `${(num / den).toFixed(2)} fps`;
}

function trafficMeta(light: TrafficLight): {
  label: string;
  bg: string;
  color: string;
  border: string;
} {
  switch (light) {
    case "VERDE":
      return {
        label: "LISTO",
        bg: "var(--accent-cyan-soft-bg)",
        color: "var(--accent-cyan)",
        border: "var(--border-accent)",
      };
    case "AMARILLO":
      return {
        label: "PREMASTER",
        bg: "var(--accent-indigo-soft-bg)",
        color: "var(--accent-indigo)",
        border: "var(--border-strong)",
      };
    case "ROJO":
      return {
        label: "REVISAR",
        bg: "var(--glass-track-bg)",
        color: "var(--text-secondary)",
        border: "var(--border-strong)",
      };
  }
}

export function LibraryPanel({
  assets,
  selectedIds,
  busy,
  onPickNative,
  onScanManualPaths,
  onToggleSelect,
  onSelectAll,
  onDeleteAsset,
  onContinueToMastering,
}: LibraryPanelProps) {
  const [manualPath, setManualPath] = useState("");
  const allSelected = assets.length > 0 && selectedIds.length === assets.length;

  const handleManualSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = manualPath.trim();
    if (!trimmed) return;
    await onScanManualPaths([trimmed]);
    setManualPath("");
  };

  return (
    <div className="section-enter space-y-5 pb-20">
      {/* Header + Native Picker Actions */}
      <div className="glass-panel exec-stagger-1 rounded-3xl">
        <div className="top-accent-bar" />
        <div className="flex flex-wrap items-center justify-between gap-4 p-6">
          <div>
            <h1
              className="font-display text-2xl font-bold tracking-tight"
              style={{ color: "var(--text-strong)" }}
            >
              Biblioteca de Conciertos
            </h1>
            <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
              Ingesta directa desde disco local con analisis ffprobe y particionado exacto 600f + 8f.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              disabled={busy}
              onClick={() => onPickNative("files")}
              className="btn-expressive h-10 px-4 text-xs"
            >
              <svg
                viewBox="0 0 24 24"
                className="h-4 w-4"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                <polyline points="14 2 14 8 20 8" />
                <line x1="12" y1="18" x2="12" y2="12" />
                <line x1="9" y1="15" x2="15" y2="15" />
              </svg>
              Agregar archivos
            </button>

            <button
              type="button"
              disabled={busy}
              onClick={() => onPickNative("folder")}
              className="btn-expressive h-10 px-4 text-xs"
            >
              <svg
                viewBox="0 0 24 24"
                className="h-4 w-4"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
              </svg>
              Agregar carpeta
            </button>
          </div>
        </div>

        {/* Dashed Dropzone / Local Path Input */}
        <div className="px-6 pb-6">
          <form
            onSubmit={handleManualSubmit}
            className="studio-dropzone flex flex-wrap items-center gap-3 rounded-2xl p-3"
          >
            <div
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl"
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
              className="studio-input min-w-[240px] flex-1 font-mono-tabular text-xs"
            />

            <button
              type="submit"
              disabled={busy || !manualPath.trim()}
              className="btn-expressive h-10 px-4 text-xs"
            >
              {busy ? "Analizando..." : "Escanear ruta"}
            </button>
          </form>
        </div>
      </div>

      {/* Asset List Header */}
      <div className="exec-stagger-2 flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="flex items-center gap-3">
          <span
            className="font-display text-xs font-semibold uppercase tracking-wider"
            style={{ color: "var(--text-secondary)" }}
          >
            Activos registrados ({assets.length})
          </span>
          {assets.length > 0 && (
            <button
              type="button"
              onClick={() =>
                onSelectAll(allSelected ? [] : assets.map((a) => a.id))
              }
              className="text-xs font-medium transition hover:underline"
              style={{ color: "var(--accent-blue)" }}
            >
              {allSelected ? "Deseleccionar todos" : "Seleccionar todos"}
            </button>
          )}
        </div>
        <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
          Sin transferencia HTTP · lectura local nativa
        </span>
      </div>

      {/* Asset Cards */}
      {assets.length === 0 ? (
        <div className="glass-panel exec-stagger-3 rounded-3xl px-6 py-14 text-center">
          <p className="font-display text-base font-semibold" style={{ color: "var(--text-strong)" }}>
            Tu biblioteca esta vacia
          </p>
          <p className="mx-auto mt-1.5 max-w-md text-xs" style={{ color: "var(--text-secondary)" }}>
            Agrega archivos o una carpeta desde Windows para inspeccionar resolucion, cadencia racional,
            geometria SAR/DAR y calcular los segmentos de 600 cuadros.
          </p>
        </div>
      ) : (
        <div className="exec-stagger-3 grid gap-3">
          {assets.map((asset) => {
            const selected = selectedIds.includes(asset.id);
            const meta = trafficMeta(asset.ai_traffic_light);

            return (
              <div
                key={asset.id}
                onClick={() => onToggleSelect(asset.id)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onToggleSelect(asset.id);
                  }
                }}
                className={`cursor-pointer rounded-2xl p-4 ${
                  selected ? "glass-card-active" : "glass-card"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  {/* Selection indicator + filename */}
                  <div className="flex min-w-0 flex-1 items-center gap-3.5">
                    <div
                      className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md border transition"
                      style={{
                        borderColor: selected ? "var(--accent-blue)" : "var(--border-strong)",
                        background: selected ? "var(--accent-blue)" : "transparent",
                        color: "#ffffff",
                      }}
                    >
                      {selected && (
                        <svg
                          viewBox="0 0 24 24"
                          className="h-3.5 w-3.5"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="3"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        >
                          <polyline points="20 6 9 17 4 12" />
                        </svg>
                      )}
                    </div>

                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className="font-display truncate text-sm font-semibold"
                          style={{ color: "var(--text-strong)" }}
                          title={asset.file_path}
                        >
                          {asset.filename}
                        </span>
                        <span
                          title={asset.ai_notes}
                          className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
                          style={{
                            background: meta.bg,
                            color: meta.color,
                            border: `1px solid ${meta.border}`,
                          }}
                        >
                          {meta.label}
                        </span>
                      </div>

                      <div className="mt-2 flex flex-wrap items-center gap-1.5 font-mono-tabular text-[11px]">
                        {[
                          `${asset.width}x${asset.height}`,
                          formatFpsShort(asset.fps_num, asset.fps_den),
                          `SAR ${asset.sar}`,
                          formatDuration(asset.duration_s),
                          `${asset.segment_count_600f} segs`,
                        ].map((chip) => (
                          <span
                            key={chip}
                            className="rounded-full px-2.5 py-0.5"
                            style={{
                              background: "var(--glass-track-bg)",
                              color: "var(--text-secondary)",
                              border: "1px solid var(--border-subtle)",
                            }}
                          >
                            {chip}
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>

                  {/* Secondary Remove Action */}
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      void onDeleteAsset(asset.id);
                    }}
                    className="btn-expressive h-8 px-3 text-[11px]"
                  >
                    Quitar
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Floating Bottom Selection Action Bar */}
      {selectedIds.length > 0 && (
        <div className="fixed right-5 bottom-5 left-5 z-30 flex justify-center lg:left-[264px]">
          <div
            className="glass-nav flex w-full max-w-2xl flex-wrap items-center justify-between gap-3 rounded-3xl px-5 py-3"
            style={{ boxShadow: "var(--rim-top), var(--shadow-float)" }}
          >
            <div className="flex items-center gap-3">
              <span className="pulse-dot" />
              <span className="text-xs font-medium" style={{ color: "var(--text-strong)" }}>
                {selectedIds.length}{" "}
                {selectedIds.length === 1 ? "cancion seleccionada" : "canciones seleccionadas"}
              </span>
              <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                Listas para receta y calculo FinOps
              </span>
            </div>

            <button
              type="button"
              onClick={onContinueToMastering}
              className="btn-gemini-shimmer h-10 px-5 text-xs"
            >
              <span>Continuar a Masterizacion</span>
              <span aria-hidden="true">-&gt;</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
