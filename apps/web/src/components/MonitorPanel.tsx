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

export function MonitorPanel({
  slots,
  batches,
  logs,
  killSwitchFrozen,
  onResumeBatch,
}: MonitorPanelProps) {
  const [activeTag, setActiveTag] = useState<LogTag>("TODOS");
  const [resumingId, setResumingId] = useState<string | null>(null);

  const activeSlotsCount = slots.filter(
    (s) => s.status === "running" || s.status === "sealing"
  ).length;
  const activeBatch = batches[0] ?? null;
  const isRunning = activeSlotsCount > 0 || activeBatch?.status === "running";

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
    <div className="section-enter space-y-5">
      {/* Hero Orbital 3D Scene + Active Batch Header */}
      <div className="glass-panel exec-stagger-1 rounded-3xl">
        <div className="top-accent-bar" />
        <div className="flex flex-wrap items-center justify-between gap-6 p-6">
          <div className="flex items-center gap-5">
            {/* Subtle 3D Orbital Core SVG */}
            <div
              className={`gate-3d-enter relative flex h-24 w-24 shrink-0 items-center justify-center ${
                isRunning ? "orbital-active" : ""
              }`}
            >
              <svg
                viewBox="0 0 120 120"
                className="core-float-3d h-24 w-24"
                aria-hidden="true"
              >
                <defs>
                  <linearGradient id="orbitGradA" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stopColor="#38bdf8" />
                    <stop offset="50%" stopColor="#3b82f6" />
                    <stop offset="100%" stopColor="#6366f1" />
                  </linearGradient>
                  <linearGradient id="orbitGradB" x1="100%" y1="0%" x2="0%" y2="100%">
                    <stop offset="0%" stopColor="#8ab4f8" />
                    <stop offset="100%" stopColor="#7dd3fc" />
                  </linearGradient>
                </defs>

                {/* Outer Orbital Ring (26s) */}
                <g className="orbital-ring-3">
                  <circle
                    cx="60"
                    cy="60"
                    r="52"
                    fill="none"
                    stroke="url(#orbitGradA)"
                    strokeOpacity={isRunning ? "0.65" : "0.28"}
                    strokeWidth="1.2"
                    strokeDasharray="12 10"
                  />
                </g>

                {/* Middle Orbital Ring (18s) */}
                <g className="orbital-ring-2">
                  <ellipse
                    cx="60"
                    cy="60"
                    rx="42"
                    ry="24"
                    fill="none"
                    stroke="url(#orbitGradB)"
                    strokeOpacity={isRunning ? "0.8" : "0.35"}
                    strokeWidth="1.4"
                    className={isRunning ? "neural-pulse-stroke" : ""}
                  />
                </g>

                {/* Inner Orbital Ring (12s) */}
                <g className="orbital-ring-1">
                  <ellipse
                    cx="60"
                    cy="60"
                    rx="24"
                    ry="42"
                    fill="none"
                    stroke="url(#orbitGradA)"
                    strokeOpacity={isRunning ? "0.85" : "0.4"}
                    strokeWidth="1.4"
                  />
                </g>

                {/* Luminous Center Core */}
                <circle
                  cx="60"
                  cy="60"
                  r={isRunning ? "12" : "9"}
                  fill="url(#orbitGradA)"
                  fillOpacity={isRunning ? "0.92" : "0.65"}
                />
                <circle cx="60" cy="60" r="4" fill="#ffffff" fillOpacity="0.9" />
              </svg>
            </div>

            <div>
              <div className="flex flex-wrap items-center gap-2.5">
                <h1
                  className="font-display text-2xl font-bold tracking-tight"
                  style={{ color: "var(--text-strong)" }}
                >
                  Monitor en Vivo
                </h1>
                <span className="status-pill font-mono-tabular text-[11px]">
                  <span className={isRunning ? "pulse-dot" : "pulse-dot-idle"} />
                  <span style={{ color: "var(--text-strong)" }}>
                    {killSwitchFrozen
                      ? "COLA CONGELADA"
                      : isRunning
                      ? "INFERENCIA ACTIVA"
                      : "EN REPOSO"}
                  </span>
                </span>
              </div>

              <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
                {activeBatch
                  ? `Ultimo lote: ${activeBatch.name} (${activeBatch.id}) · Estado ${activeBatch.status.toUpperCase()}`
                  : "Sin lotes despachados aun. Inicia una masterizacion o canario desde Receta."}
              </p>

              <div className="mt-2 flex flex-wrap gap-3 font-mono-tabular text-xs">
                <span style={{ color: "var(--accent-blue)" }}>
                  Slots activos: {activeSlotsCount}/10
                </span>
                <span style={{ color: "var(--text-muted)" }}>
                  Eventos en consola: {logs.length}
                </span>
              </div>
            </div>
          </div>

          {activeBatch && (
            <button
              type="button"
              disabled={killSwitchFrozen || resumingId === activeBatch.id}
              onClick={() => handleResume(activeBatch.id)}
              className="btn-expressive h-10 px-4 text-xs"
            >
              {resumingId === activeBatch.id ? "Reconciliando..." : "Reanudar y Sincronizar"}
            </button>
          )}
        </div>
      </div>

      {/* 10 GPU Slots Compact Grid (S01-S09 VSR + S10 Hot Seal) */}
      <div className="glass-panel exec-stagger-2 rounded-3xl p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2
            className="font-display text-sm font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            Cuadricula GPU Modal Starter (9 VSR + 1 Hot Seal)
          </h2>
          <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
            RTX-PRO-6000 Blackwell · scaledown 5s
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5 xl:grid-cols-10">
          {slots.map((slot) => {
            const busy = slot.status === "running" || slot.status === "sealing";
            return (
              <div
                key={slot.slot_index}
                className={`rounded-2xl p-3 font-mono-tabular ${
                  busy ? "glass-card-active" : "glass-card"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span
                    className="text-xs font-bold"
                    style={{ color: busy ? "var(--accent-blue)" : "var(--text-strong)" }}
                  >
                    S{String(slot.slot_index).padStart(2, "0")}
                  </span>
                  <span className={busy ? "pulse-dot" : "pulse-dot-idle"} />
                </div>
                <div
                  className="mt-1.5 truncate text-[10px] font-medium"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {slot.slot_index === 10 ? "Hot Seal" : "VSR 3B"}
                </div>
                <div className="mt-0.5 truncate text-[10px]" style={{ color: "var(--text-muted)" }}>
                  {slot.segment_index !== null
                    ? `seg_${String(slot.segment_index).padStart(4, "0")}`
                    : slot.status}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Progress Cards & Segmented Telemetry Console */}
      <div className="exec-stagger-3 grid gap-5 lg:grid-cols-12">
        {/* Batch & Song Progress */}
        <div className="glass-panel rounded-3xl p-5 lg:col-span-6">
          <div className="mb-3 flex items-center justify-between">
            <h2
              className="font-display text-sm font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              Progreso por Lote y Cancion
            </h2>
            <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
              SQLite WAL
            </span>
          </div>

          {batches.length === 0 ? (
            <div className="py-12 text-center text-xs" style={{ color: "var(--text-muted)" }}>
              No hay lotes registrados todavia.
            </div>
          ) : (
            <div className="max-h-[360px] space-y-3 overflow-y-auto pr-1">
              {batches.map((batch) => (
                <div key={batch.id} className="glass-card rounded-2xl p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div
                        className="font-display truncate text-sm font-semibold"
                        style={{ color: "var(--text-strong)" }}
                      >
                        {batch.name}
                      </div>
                      <div
                        className="font-mono-tabular text-[10px]"
                        style={{ color: "var(--text-muted)" }}
                      >
                        {batch.id} · Est ${batch.estimated_usd.toFixed(4)} · Real $
                        {batch.actual_usd.toFixed(4)}
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <span
                        className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[10px] font-semibold uppercase"
                        style={{
                          background: "var(--accent-soft-bg)",
                          color: "var(--accent-blue)",
                        }}
                      >
                        {batch.status}
                      </span>
                      <button
                        type="button"
                        disabled={killSwitchFrozen || resumingId === batch.id}
                        onClick={() => handleResume(batch.id)}
                        className="btn-expressive h-7 px-2.5 text-[11px]"
                      >
                        {resumingId === batch.id ? "..." : "Reanudar"}
                      </button>
                    </div>
                  </div>

                  <div className="mt-3 space-y-2">
                    {batch.songs.map((song) => {
                      const pct =
                        song.total_segments > 0
                          ? Math.round((song.completed_segments / song.total_segments) * 100)
                          : 0;
                      return (
                        <div
                          key={song.id}
                          className="rounded-xl p-2.5"
                          style={{
                            background: "var(--glass-track-bg)",
                            border: "1px solid var(--border-subtle)",
                          }}
                        >
                          <div className="flex items-center justify-between gap-2 text-xs">
                            <span
                              className="truncate font-medium"
                              style={{ color: "var(--text-strong)" }}
                            >
                              {song.filename || song.asset_id}
                            </span>
                            <span
                              className="shrink-0 font-mono-tabular text-[11px]"
                              style={{ color: "var(--accent-cyan)" }}
                            >
                              {song.completed_segments}/{song.total_segments} ({pct}%)
                            </span>
                          </div>
                          <div
                            className="mt-2 h-1.5 w-full overflow-hidden rounded-full"
                            style={{ background: "var(--border-subtle)" }}
                          >
                            <div
                              className="h-full rounded-full transition-all duration-300"
                              style={{
                                width: `${pct}%`,
                                background:
                                  "linear-gradient(90deg, #3b82f6 0%, #6366f1 55%, #38bdf8 100%)",
                              }}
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

        {/* Filterable Live WebSocket Telemetry Console */}
        <div className="glass-panel flex flex-col rounded-3xl p-5 lg:col-span-6">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2
              className="font-display text-sm font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              Consola de Telemetria
            </h2>

            <div className="segmented-track flex-wrap">
              {LOG_TAGS.map((tag) => (
                <button
                  key={tag}
                  type="button"
                  onClick={() => setActiveTag(tag)}
                  className={`segmented-item px-2.5 py-1 font-mono-tabular text-[10px] ${
                    activeTag === tag ? "segmented-item-active" : ""
                  }`}
                >
                  {tag}
                </button>
              ))}
            </div>
          </div>

          <div className="console-surface h-[360px] overflow-y-auto rounded-2xl p-3 font-mono-tabular text-[11px] leading-relaxed">
            {filteredLogs.length === 0 ? (
              <div className="py-12 text-center" style={{ color: "var(--text-muted)" }}>
                Sin eventos registrados para el filtro {activeTag}.
              </div>
            ) : (
              filteredLogs.map((entry) => (
                <div
                  key={entry.seq}
                  className="flex gap-2 border-b py-1"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  <span className="shrink-0" style={{ color: "var(--text-muted)" }}>
                    #{String(entry.seq).padStart(4, "0")}
                  </span>
                  <span
                    className="shrink-0 font-semibold"
                    style={{
                      color:
                        entry.tag === "GPU"
                          ? "var(--accent-cyan)"
                          : entry.tag === "KILLSWITCH"
                          ? "var(--accent-indigo)"
                          : "var(--accent-blue)",
                    }}
                  >
                    [{entry.tag}]
                  </span>
                  <span className="break-all" style={{ color: "var(--text-primary)" }}>
                    {entry.message}
                  </span>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
