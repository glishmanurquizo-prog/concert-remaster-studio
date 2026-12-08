import { useMemo, useState } from "react";
import type {
  BatchDetail,
  GpuSlotSnapshot,
  LogEntry,
  LogTag,
} from "../types/studio";

interface MonitorPanelProps {
  slots: GpuSlotSnapshot[];
  batches: BatchDetail[];
  logs: LogEntry[];
  killSwitchFrozen: boolean;
  onResumeBatch: (batchId: string) => Promise<void>;
}

const LOG_TAGS: LogTag[] = ["TODOS", "STAGE-1", "GPU", "STAGE-3", "QA", "KILLSWITCH"];

function slotStyle(status: string): string {
  switch (status) {
    case "running":
      return "border-amber-500/80 bg-amber-950/35 text-amber-200";
    case "sealing":
      return "border-cyan-500/80 bg-cyan-950/35 text-cyan-200";
    case "frozen":
      return "border-rose-700/80 bg-rose-950/40 text-rose-300";
    default:
      return "border-slate-800 bg-[#0c1017] text-slate-400";
  }
}

export function MonitorPanel({
  slots,
  batches,
  logs,
  killSwitchFrozen,
  onResumeBatch,
}: MonitorPanelProps) {
  const [activeTag, setActiveTag] = useState<LogTag>("TODOS");
  const [resumingId, setResumingId] = useState<string | null>(null);

  const filteredLogs = useMemo(() => {
    const base =
      activeTag === "TODOS"
        ? logs
        : logs.filter((l) => l.tag.toUpperCase() === activeTag);
    return base.slice(-250);
  }, [logs, activeTag]);

  const handleResume = async (batchId: string) => {
    setResumingId(batchId);
    try {
      await onResumeBatch(batchId);
    } finally {
      setResumingId(null);
    }
  };

  return (
    <section className="rounded-md border border-slate-800 bg-[#10141c]">
      <div className="border-b border-slate-800 px-4 py-3">
        <h2 className="text-xs font-semibold tracking-wider text-slate-200 uppercase">
          Panel 3 — Monitor en Vivo (9+1 Slots GPU / Progreso / Consola WebSocket)
        </h2>
        <p className="text-[11px] text-slate-400">
          Reconciliacion duradera por modal_call_id y replay automatico de eventos app_events.
        </p>
      </div>

      <div className="space-y-4 p-4">
        {/* 9+1 GPU Slot Grid */}
        <div>
          <div className="mb-2 flex items-center justify-between text-[11px] uppercase text-slate-400">
            <span>Cuadricula de Slots Modal Starter (9 Stage-2 + 1 Hot RTX Seal)</span>
            <span className="font-mono-tabular">
              Activos: {slots.filter((s) => s.status === "running" || s.status === "sealing").length}/10
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-5 lg:grid-cols-10">
            {slots.map((slot) => (
              <div
                key={slot.slot_index}
                className={`rounded border p-2 font-mono-tabular text-[11px] ${slotStyle(
                  slot.status
                )}`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-bold">S{String(slot.slot_index).padStart(2, "0")}</span>
                  <span className="text-[10px] uppercase">{slot.status}</span>
                </div>
                <div className="mt-1 truncate text-[10px] opacity-80">{slot.role}</div>
                <div className="truncate text-[10px] opacity-65">
                  {slot.segment_index !== null ? `seg_${String(slot.segment_index).padStart(4, "0")}` : slot.gpu}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="grid gap-4 lg:grid-cols-12">
          {/* Batch & Song progress */}
          <div className="rounded border border-slate-800 bg-[#0b0f16] p-3 lg:col-span-6">
            <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Lotes y Progreso por Cancion / Segmento
            </div>
            {batches.length === 0 ? (
              <p className="py-6 text-center text-xs text-slate-500">
                Sin lotes activos o historicos en SQLite WAL.
              </p>
            ) : (
              <div className="max-h-[300px] space-y-2.5 overflow-y-auto pr-1">
                {batches.map((batch) => (
                  <div
                    key={batch.id}
                    className="rounded border border-slate-800 bg-[#111620] p-2.5 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <span className="font-semibold text-slate-100">{batch.name}</span>
                        <span className="ml-2 font-mono-tabular text-[10px] text-slate-500">
                          {batch.id}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="rounded border border-slate-700 px-1.5 py-0.5 font-mono-tabular text-[10px] uppercase text-amber-300">
                          {batch.status}
                        </span>
                        <button
                          type="button"
                          disabled={killSwitchFrozen || resumingId === batch.id}
                          onClick={() => handleResume(batch.id)}
                          className="cursor-pointer rounded border border-slate-600 bg-slate-800 px-2 py-0.5 text-[11px] text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                        >
                          {resumingId === batch.id ? "Reconciliando..." : "Reanudar"}
                        </button>
                      </div>
                    </div>

                    <div className="mt-1 flex gap-3 font-mono-tabular text-[10px] text-slate-400">
                      <span>Est: ${batch.estimated_usd.toFixed(4)}</span>
                      <span>Real: ${batch.actual_usd.toFixed(4)}</span>
                      <span>Tope: ${batch.max_usd_cap.toFixed(2)}</span>
                    </div>

                    <div className="mt-2 space-y-1.5">
                      {batch.songs.map((song) => {
                        const pct =
                          song.total_segments > 0
                            ? Math.round((song.completed_segments / song.total_segments) * 100)
                            : 0;
                        return (
                          <div key={song.id} className="rounded bg-[#0a0d13] p-1.5">
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="truncate text-slate-200">
                                {song.filename || song.asset_id}
                              </span>
                              <span className="font-mono-tabular text-[10px] text-slate-400">
                                {song.completed_segments}/{song.total_segments} seg ({pct}%)
                              </span>
                            </div>
                            <div className="mt-1 h-1.5 w-full overflow-hidden rounded bg-slate-800">
                              <div
                                className="h-full bg-amber-500 transition-all"
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Filterable Live WebSocket Console */}
          <div className="flex flex-col rounded border border-slate-800 bg-[#080a0f] lg:col-span-6">
            <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-slate-800 bg-[#0d1118] px-3 py-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Consola de Telemetria
              </span>
              <div className="flex flex-wrap gap-1">
                {LOG_TAGS.map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    onClick={() => setActiveTag(tag)}
                    className={`cursor-pointer rounded px-2 py-0.5 font-mono-tabular text-[10px] transition ${
                      activeTag === tag
                        ? "bg-amber-500 font-bold text-slate-950"
                        : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                    }`}
                  >
                    {tag}
                  </button>
                ))}
              </div>
            </div>

            <div className="h-[300px] overflow-y-auto p-2.5 font-mono-tabular text-[11px] leading-relaxed">
              {filteredLogs.length === 0 ? (
                <div className="py-8 text-center text-slate-600">
                  Sin eventos registrados para el filtro {activeTag}.
                </div>
              ) : (
                filteredLogs.map((entry) => (
                  <div key={entry.seq} className="flex gap-2 border-b border-slate-900/80 py-0.5">
                    <span className="shrink-0 text-slate-600">
                      #{String(entry.seq).padStart(4, "0")}
                    </span>
                    <span
                      className={`shrink-0 font-semibold ${
                        entry.tag === "KILLSWITCH"
                          ? "text-rose-400"
                          : entry.tag === "GPU"
                          ? "text-amber-400"
                          : "text-cyan-400"
                      }`}
                    >
                      [{entry.tag}]
                    </span>
                    <span className="break-all text-slate-300">{entry.message}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
