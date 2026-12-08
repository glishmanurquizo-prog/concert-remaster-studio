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
}

function formatDuration(sec: number): string {
  const total = Math.max(0, Math.round(sec));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function trafficBadgeClass(light: TrafficLight): string {
  switch (light) {
    case "VERDE":
      return "border-emerald-700/80 bg-emerald-950/80 text-emerald-300";
    case "AMARILLO":
      return "border-amber-700/80 bg-amber-950/80 text-amber-300";
    case "ROJO":
      return "border-rose-700/80 bg-rose-950/80 text-rose-300";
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
    <section className="rounded-md border border-slate-800 bg-[#10141c]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
        <div>
          <h2 className="text-xs font-semibold tracking-wider text-slate-200 uppercase">
            Panel 1 — Biblioteca e Ingesta Local (ffprobe)
          </h2>
          <p className="text-[11px] text-slate-400">
            Lectura directa desde disco local sin transferencia HTTP; segmentacion 600f + 8f.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={() => onPickNative("files")}
            className="cursor-pointer rounded border border-amber-600/70 bg-amber-600/15 px-3 py-1.5 text-xs font-medium text-amber-200 transition hover:bg-amber-600/25 disabled:opacity-50"
          >
            Seleccionar Archivos (Windows)
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => onPickNative("folder")}
            className="cursor-pointer rounded border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500 hover:bg-slate-800 disabled:opacity-50"
          >
            Seleccionar Carpeta
          </button>
        </div>
      </div>

      <form
        onSubmit={handleManualSubmit}
        className="flex flex-wrap items-center gap-2 border-b border-slate-800/70 bg-[#0d1118] px-4 py-2"
      >
        <input
          type="text"
          value={manualPath}
          onChange={(e) => setManualPath(e.target.value)}
          placeholder="Ruta local directa (ej. D:\Conciertos\DVD_01\track01.vob)..."
          className="min-w-[260px] flex-1 rounded border border-slate-800 bg-[#090c11] px-2.5 py-1.5 font-mono-tabular text-xs text-slate-200 placeholder:text-slate-500 focus:border-amber-500/70 focus:outline-none"
        />
        <button
          type="submit"
          disabled={busy || !manualPath.trim()}
          className="cursor-pointer rounded border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-40"
        >
          {busy ? "Analizando..." : "Escanear Ruta"}
        </button>
      </form>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 bg-[#0d1118] text-[11px] uppercase text-slate-400">
            <tr>
              <th className="w-9 px-3 py-2">
                <input
                  type="checkbox"
                  checked={allSelected}
                  onChange={() =>
                    onSelectAll(allSelected ? [] : assets.map((a) => a.id))
                  }
                  aria-label="Seleccionar todos"
                  className="accent-amber-500"
                />
              </th>
              <th className="px-3 py-2">Archivo</th>
              <th className="px-3 py-2">Resolucion</th>
              <th className="px-3 py-2">FPS Racional</th>
              <th className="px-3 py-2">SAR / DAR</th>
              <th className="px-3 py-2">Duracion</th>
              <th className="px-3 py-2">Seg. 600f</th>
              <th className="px-3 py-2">Semaforo IA</th>
              <th className="px-3 py-2 text-right">Accion</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {assets.length === 0 ? (
              <tr>
                <td colSpan={9} className="px-4 py-8 text-center text-slate-500">
                  Sin activos en biblioteca. Use el selector nativo de Windows o escanee una ruta local.
                </td>
              </tr>
            ) : (
              assets.map((asset) => {
                const checked = selectedIds.includes(asset.id);
                return (
                  <tr
                    key={asset.id}
                    className={`transition ${
                      checked ? "bg-amber-950/20" : "hover:bg-slate-900/50"
                    }`}
                  >
                    <td className="px-3 py-2">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => onToggleSelect(asset.id)}
                        className="accent-amber-500"
                      />
                    </td>
                    <td className="max-w-[260px] px-3 py-2">
                      <div className="truncate font-medium text-slate-100" title={asset.file_path}>
                        {asset.filename}
                      </div>
                      <div className="truncate font-mono-tabular text-[10px] text-slate-500">
                        {asset.codec_name} / {asset.pix_fmt} / audio:{asset.audio_codec}
                      </div>
                    </td>
                    <td className="px-3 py-2 font-mono-tabular text-slate-200">
                      {asset.width}x{asset.height}
                    </td>
                    <td className="px-3 py-2 font-mono-tabular text-slate-200">
                      {asset.fps_display}
                    </td>
                    <td className="px-3 py-2 font-mono-tabular text-slate-300">
                      {asset.sar} / {asset.dar}
                    </td>
                    <td className="px-3 py-2 font-mono-tabular text-slate-200">
                      {formatDuration(asset.duration_s)}
                    </td>
                    <td className="px-3 py-2 font-mono-tabular text-amber-300">
                      {asset.segment_count_600f}
                    </td>
                    <td className="px-3 py-2">
                      <span
                        title={asset.ai_notes}
                        className={`inline-block rounded border px-2 py-0.5 font-mono-tabular text-[10px] font-semibold ${trafficBadgeClass(
                          asset.ai_traffic_light
                        )}`}
                      >
                        {asset.ai_traffic_light}
                      </span>
                      <div className="mt-0.5 max-w-[240px] truncate text-[10px] text-slate-400" title={asset.ai_notes}>
                        {asset.ai_notes}
                      </div>
                    </td>
                    <td className="px-3 py-2 text-right">
                      <button
                        type="button"
                        onClick={() => onDeleteAsset(asset.id)}
                        className="cursor-pointer rounded border border-slate-800 px-2 py-1 text-[11px] text-slate-400 transition hover:border-rose-700 hover:text-rose-300"
                      >
                        Quitar
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
