import { useEffect, useMemo, useRef, useState } from "react";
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
  liveContainers: number | null;
  killSwitchFrozen: boolean;
  onResumeBatch: (batchId: string) => Promise<void>;
  onRetryBatch: (batchId: string) => Promise<void>;
  onDeleteBatch: (batchId: string, force?: boolean) => Promise<void>;
  onClearStuckBatches: () => Promise<void>;
  onClearLogs: () => Promise<void>;
  onClearViewerCache: () => Promise<void>;
  onRefreshCloudStatus: () => Promise<void>;
  onRedeployModal: () => Promise<void>;
  onRevealPath: (localPath: string) => Promise<void>;
  onOpenQA?: (songId: string) => void;
}

const LOG_TAGS: LogTag[] = ["TODOS", "STAGE-1", "GPU", "STAGE-3", "QA", "KILLSWITCH"];

function formatChrono(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function phaseDisplay(phase?: string | null): string {
  if (!phase) return "EN COLA";
  return phase.replace(/_/g, " ");
}

export function MonitorPanel({
  slots,
  batches,
  logs,
  liveContainers,
  killSwitchFrozen,
  onResumeBatch,
  onRetryBatch,
  onDeleteBatch,
  onClearStuckBatches,
  onClearLogs,
  onClearViewerCache,
  onRefreshCloudStatus,
  onRedeployModal,
  onRevealPath,
  onOpenQA,
}: MonitorPanelProps) {
  const [activeTag, setActiveTag] = useState<LogTag>("TODOS");
  const [resumingId, setResumingId] = useState<string | null>(null);
  const [confirmDeleteBatchId, setConfirmDeleteBatchId] = useState<string | null>(null);
  const [deletingBatchId, setDeletingBatchId] = useState<string | null>(null);
  const [opBusy, setOpBusy] = useState<string | null>(null);
  const [confirmClearFinished, setConfirmClearFinished] = useState(false);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const consoleEndRef = useRef<HTMLDivElement | null>(null);

  // Only count slots that have a real remote modal_call_id (never local SUBIENDO_VOLUME)
  const activeSlotsCount = slots.filter(
    (s) => (s.status === "running" || s.status === "sealing") && Boolean(s.modal_call_id)
  ).length;
  const uploadingLocal = slots.some((s) => s.status === "uploading");
  const activeBatch = batches[0] ?? null;
  const hasZeroLiveContainers = liveContainers === null || liveContainers === 0;
  const hasClearableBatches = batches.some((b) => {
    const st = b.status.toLowerCase();
    const isInactive = !["running", "queued", "resuming"].includes(st);
    const isStuckLocal = ["running", "queued", "resuming"].includes(st) && hasZeroLiveContainers;
    return isInactive || isStuckLocal;
  });
  const isRunning = activeSlotsCount > 0 || uploadingLocal || activeBatch?.status === "running";

  // 1-second live chronometer tick while jobs are running
  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [isRunning]);

  const filteredLogs = useMemo(() => {
    const base =
      activeTag === "TODOS"
        ? logs
        : logs.filter((l) => l.tag.toUpperCase() === activeTag);
    return base.slice(-250);
  }, [logs, activeTag]);

  // Smooth auto-scroll on telemetry console when new WebSocket lines arrive
  useEffect(() => {
    consoleEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [filteredLogs.length]);

  const computeBatchElapsed = (batch: BatchDetail): number => {
    if (typeof batch.elapsed_sec === "number" && batch.elapsed_sec > 0) {
      return batch.elapsed_sec;
    }
    if (batch.status !== "running") return 0;
    const createdMs = Date.parse(batch.created_at);
    if (Number.isNaN(createdMs)) return 0;
    return Math.max(0, (nowMs - createdMs) / 1000);
  };

  const handleResume = async (batchId: string) => {
    setResumingId(batchId);
    try {
      await onResumeBatch(batchId);
    } finally {
      setResumingId(null);
    }
  };

  const handleRetry = async (batchId: string) => {
    setResumingId(batchId);
    try {
      await onRetryBatch(batchId);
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
                      : activeBatch?.status === "failed"
                      ? "FAILED"
                      : isRunning
                      ? phaseDisplay(activeBatch?.live_phase || "INFERENCIA_VSR")
                      : activeBatch?.status === "done"
                      ? "COMPLETADO"
                      : "EN REPOSO"}
                  </span>
                </span>
                {activeBatch && activeBatch.status === "running" && (
                  <span
                    className="rounded-full px-2.5 py-0.5 font-mono-tabular text-xs font-semibold"
                    style={{
                      background: "var(--accent-soft-bg)",
                      color: "var(--accent-cyan)",
                    }}
                  >
                    {formatChrono(computeBatchElapsed(activeBatch))}
                  </span>
                )}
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
            <div className="flex flex-wrap items-center gap-2">
              {activeBatch.status === "failed" && (
                <button
                  type="button"
                  disabled={killSwitchFrozen || resumingId === activeBatch.id}
                  onClick={() => handleRetry(activeBatch.id)}
                  className="btn-gemini-shimmer h-10 px-4 text-xs"
                >
                  {resumingId === activeBatch.id ? "Relanzando..." : "Reintentar Lote"}
                </button>
              )}
              <button
                type="button"
                disabled={killSwitchFrozen || resumingId === activeBatch.id}
                onClick={() => handleResume(activeBatch.id)}
                className="btn-expressive h-10 px-4 text-xs"
              >
                {resumingId === activeBatch.id ? "Reconciliando..." : "Reanudar y Sincronizar"}
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Cockpit Operational Toolbar */}
      <div className="glass-panel exec-stagger-2 flex flex-wrap items-center justify-between gap-2.5 rounded-3xl px-5 py-3.5">
        <span
          className="font-display text-xs font-semibold uppercase tracking-wider"
          style={{ color: "var(--text-secondary)" }}
        >
          Herramientas Operativas de Cabina
        </span>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={opBusy !== null}
            onClick={async () => {
              setOpBusy("cloud");
              try {
                await onRefreshCloudStatus();
              } finally {
                setOpBusy(null);
              }
            }}
            className="btn-expressive h-8 px-3 text-xs"
          >
            {opBusy === "cloud" ? "Consultando..." : "Refrescar estado Cloud"}
          </button>

          <button
            type="button"
            disabled={opBusy !== null}
            onClick={async () => {
              setOpBusy("redeploy");
              try {
                await onRedeployModal();
              } finally {
                setOpBusy(null);
              }
            }}
            className="btn-expressive h-8 px-3 text-xs"
            title="Corta colas activas limpiamente y redespliega core/vsr_cloud/modal_app.py en Modal"
          >
            {opBusy === "redeploy" ? "Redesplegando..." : "Redesplegar Modal"}
          </button>

          <button
            type="button"
            disabled={opBusy !== null || logs.length === 0}
            onClick={async () => {
              setOpBusy("logs");
              try {
                await onClearLogs();
              } finally {
                setOpBusy(null);
              }
            }}
            className="btn-expressive h-8 px-3 text-xs"
          >
            Limpiar consola
          </button>

          <button
            type="button"
            disabled={opBusy !== null}
            onClick={async () => {
              setOpBusy("cache");
              try {
                await onClearViewerCache();
              } finally {
                setOpBusy(null);
              }
            }}
            className="btn-expressive h-8 px-3 text-xs"
          >
            Limpiar cache A/B
          </button>

          {!confirmClearFinished ? (
            <button
              type="button"
              disabled={opBusy !== null || !hasClearableBatches}
              onClick={() => setConfirmClearFinished(true)}
              className="btn-expressive h-8 px-3 text-xs"
              title="Limpia lotes inactivos y colgados sin contenedores vivos en Modal"
            >
              Limpiar cola / inactivos
            </button>
          ) : (
            <div
              className="inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1"
              style={{
                background: "var(--accent-indigo-soft-bg)",
                border: "1px solid var(--border-accent)",
              }}
            >
              <span className="text-[11px] font-medium" style={{ color: "var(--text-strong)" }}>
                ¿Limpiar cola e inactivos?
              </span>
              <button
                type="button"
                disabled={opBusy !== null}
                onClick={async () => {
                  setConfirmClearFinished(false);
                  setOpBusy("batches");
                  try {
                    await onClearStuckBatches();
                  } finally {
                    setOpBusy(null);
                  }
                }}
                className="btn-gemini-shimmer h-6 px-2.5 text-[10px]"
              >
                Si
              </button>
              <button
                type="button"
                onClick={() => setConfirmClearFinished(false)}
                className="btn-expressive h-6 px-2 text-[10px]"
              >
                No
              </button>
            </div>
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
            RTX-PRO-6000 Blackwell · sondeo automatico 3s
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5 xl:grid-cols-10">
          {slots.map((slot) => {
            const isRemoteGpu =
              (slot.status === "running" || slot.status === "sealing") &&
              Boolean(slot.modal_call_id);
            const isLocalUpload = slot.status === "uploading";
            return (
              <div
                key={slot.slot_index}
                className={`rounded-2xl p-3 font-mono-tabular ${
                  isRemoteGpu || isLocalUpload ? "glass-card-active" : "glass-card"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span
                    className="text-xs font-bold"
                    style={{
                      color: isRemoteGpu
                        ? "var(--accent-blue)"
                        : isLocalUpload
                        ? "var(--accent-indigo)"
                        : "var(--text-strong)",
                    }}
                  >
                    S{String(slot.slot_index).padStart(2, "0")}
                  </span>
                  <span className={isRemoteGpu ? "pulse-dot" : "pulse-dot-idle"} />
                </div>
                <div
                  className="mt-1.5 truncate text-[10px] font-medium"
                  style={{
                    color: isRemoteGpu
                      ? "var(--accent-cyan)"
                      : isLocalUpload
                      ? "var(--accent-indigo)"
                      : "var(--text-secondary)",
                  }}
                  title={isLocalUpload ? "SUBIENDO VOLUME (LOCAL) · 0 GPUs Modal" : undefined}
                >
                  {isLocalUpload
                    ? "SUBIENDO VOLUME (LOCAL)"
                    : isRemoteGpu
                    ? phaseDisplay(slot.phase || (slot.slot_index === 10 ? "SEAL" : "VSR 3B"))
                    : slot.slot_index === 10
                    ? "Hot Seal"
                    : "VSR 3B"}
                </div>
                <div className="mt-0.5 truncate text-[10px]" style={{ color: "var(--text-muted)" }}>
                  {isLocalUpload
                    ? `${formatChrono(slot.elapsed_sec || 0)} · local`
                    : isRemoteGpu
                    ? `${formatChrono(slot.elapsed_sec || 0)} · s${slot.segment_index ?? 0}`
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
            <div className="max-h-[380px] space-y-3 overflow-y-auto pr-1">
              {batches.map((batch) => {
                const batchRunning = batch.status === "running";
                const batchFailed = batch.status === "failed";
                return (
                  <div
                    key={batch.id}
                    className={`rounded-2xl p-4 ${
                      batchRunning ? "glass-card-active" : "glass-card"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className="font-display truncate text-sm font-semibold"
                            style={{ color: "var(--text-strong)" }}
                          >
                            {batch.name}
                          </span>
                          {batchRunning && (
                            <span
                              className="rounded-full px-2 py-0.5 font-mono-tabular text-[10px] font-semibold"
                              style={{
                                background: "var(--accent-cyan-soft-bg)",
                                color: "var(--accent-cyan)",
                              }}
                            >
                              {phaseDisplay(batch.live_phase)} ·{" "}
                              {formatChrono(computeBatchElapsed(batch))}
                            </span>
                          )}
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
                            background: batchFailed
                              ? "var(--accent-indigo-soft-bg)"
                              : "var(--accent-soft-bg)",
                            color: batchFailed ? "var(--accent-indigo)" : "var(--accent-blue)",
                            border: batchFailed ? "1px solid var(--border-accent)" : "none",
                          }}
                        >
                          {batch.status}
                        </span>
                        <button
                          type="button"
                          disabled={killSwitchFrozen || resumingId === batch.id}
                          onClick={() =>
                            batchFailed ? handleRetry(batch.id) : handleResume(batch.id)
                          }
                          className={
                            batchFailed
                              ? "btn-gemini-shimmer h-7 px-3 text-[11px]"
                              : "btn-expressive h-7 px-2.5 text-[11px]"
                          }
                        >
                          {resumingId === batch.id
                            ? "..."
                            : batchFailed
                            ? "Reintentar"
                            : "Reanudar"}
                        </button>
                        <button
                          type="button"
                          disabled={deletingBatchId === batch.id}
                          onClick={() =>
                            setConfirmDeleteBatchId((prev) =>
                              prev === batch.id ? null : batch.id
                            )
                          }
                          className="btn-expressive h-7 px-2.5 text-[11px]"
                          title="Cancelar y eliminar lote de la cola SQLite (archivos en disco intactos)"
                        >
                          {["running", "queued", "resuming"].includes(batch.status.toLowerCase())
                            ? "Cancelar y eliminar"
                            : "Quitar / Cancelar"}
                        </button>
                      </div>
                    </div>

                    {confirmDeleteBatchId === batch.id && (
                      <div
                        className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl px-3 py-2"
                        style={{
                          background: "var(--accent-indigo-soft-bg)",
                          border: "1px solid var(--border-accent)",
                        }}
                      >
                        <span className="text-[11px] font-medium" style={{ color: "var(--text-strong)" }}>
                          ¿Eliminar este lote de la cola?
                        </span>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={deletingBatchId === batch.id}
                            onClick={async () => {
                              setDeletingBatchId(batch.id);
                              try {
                                await onDeleteBatch(batch.id, true);
                              } finally {
                                setDeletingBatchId(null);
                                setConfirmDeleteBatchId(null);
                              }
                            }}
                            className="btn-gemini-shimmer h-6 px-3 text-[10px]"
                          >
                            {deletingBatchId === batch.id ? "..." : "Si"}
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteBatchId(null)}
                            className="btn-expressive h-6 px-2.5 text-[10px]"
                          >
                            No
                          </button>
                        </div>
                      </div>
                    )}

                    {batchFailed && batch.error_message && (
                      <div
                        className="mt-2.5 rounded-xl p-2.5 font-mono-tabular text-[11px]"
                        style={{
                          background: "var(--accent-indigo-soft-bg)",
                          border: "1px solid var(--border-accent)",
                          color: "var(--text-strong)",
                        }}
                      >
                        {batch.error_message}
                      </div>
                    )}

                    <div className="mt-3 space-y-2">
                      {batch.songs.map((song) => {
                        const pct =
                          song.total_segments > 0
                            ? Math.round((song.completed_segments / song.total_segments) * 100)
                            : 0;
                        const songRunning = song.status === "running" || batchRunning;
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
                                className={`h-full rounded-full transition-all duration-300 ${
                                  songRunning && pct < 100 ? "running-shimmer-bar" : ""
                                }`}
                                style={{
                                  width: `${songRunning && pct === 0 ? 35 : pct}%`,
                                  background:
                                    songRunning && pct < 100
                                      ? undefined
                                      : "linear-gradient(90deg, #3b82f6 0%, #6366f1 55%, #38bdf8 100%)",
                                }}
                              />
                            </div>

                            {song.telemetry &&
                              (song.telemetry.vae_accel_mode !== undefined ||
                                song.telemetry.vae_decoder_backend !== undefined ||
                                song.telemetry.rife_backend !== undefined ||
                                song.telemetry.mega_cache_hit !== undefined ||
                                song.telemetry.nvcodec_zero_copy_active !== undefined ||
                                typeof song.telemetry.vae_encode_s === "number") && (
                                <div
                                  className="mt-2 grid grid-cols-2 gap-1.5 rounded-lg p-2 font-mono-tabular text-[10px] sm:grid-cols-4"
                                  style={{
                                    background: "var(--glass-card-bg)",
                                    border: "1px solid var(--border-subtle)",
                                  }}
                                >
                                  <div>
                                    <span style={{ color: "var(--text-muted)" }}>VAE Accel: </span>
                                    <span style={{ color: "var(--accent-cyan)" }}>
                                      {String(song.telemetry.vae_accel_mode ?? "N/A")}
                                    </span>
                                  </div>
                                  <div>
                                    <span style={{ color: "var(--text-muted)" }}>Decoder: </span>
                                    <span style={{ color: "var(--accent-blue)" }}>
                                      {String(song.telemetry.vae_decoder_backend ?? batch.vae_decoder_backend ?? "compiled_graph")}
                                    </span>
                                  </div>
                                  <div>
                                    <span style={{ color: "var(--text-muted)" }}>Cloud / RIFE: </span>
                                    <span style={{ color: "var(--text-strong)" }}>
                                      {String(song.telemetry.cloud_provider ?? batch.cloud_provider ?? "modal")}
                                      {song.telemetry.rife_backend
                                        ? ` · ${String(song.telemetry.rife_backend)}`
                                        : song.telemetry.mega_cache_hit
                                        ? " · HIT"
                                        : " · COLD"}
                                    </span>
                                  </div>
                                  <div>
                                    <span style={{ color: "var(--text-muted)" }}>Enc/DiT/Dec: </span>
                                    <span style={{ color: "var(--text-strong)" }}>
                                      {typeof song.telemetry.vae_encode_s === "number"
                                        ? `${song.telemetry.vae_encode_s.toFixed(1)}s`
                                        : "-"}
                                      /
                                      {typeof song.telemetry.dit_s === "number"
                                        ? `${song.telemetry.dit_s.toFixed(1)}s`
                                        : "-"}
                                      /
                                      {typeof song.telemetry.vae_decode_s === "number"
                                        ? `${song.telemetry.vae_decode_s.toFixed(1)}s`
                                        : "-"}
                                    </span>
                                  </div>
                                </div>
                              )}

                            {song.status === "done" && song.output_mp4_path && (
                              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
                                <span
                                  className="min-w-0 flex-1 truncate font-mono-tabular text-[10px]"
                                  style={{ color: "var(--accent-cyan)" }}
                                  title={song.output_mp4_path}
                                >
                                  {song.output_mp4_path}
                                </span>
                                {onOpenQA && (
                                  <button
                                    type="button"
                                    onClick={() => onOpenQA(song.id)}
                                    className="btn-gemini-shimmer h-7 shrink-0 px-2.5 text-[11px]"
                                  >
                                    QA A/B
                                  </button>
                                )}
                                <button
                                  type="button"
                                  onClick={() => void onRevealPath(song.output_mp4_path!)}
                                  className="btn-expressive h-7 shrink-0 px-2.5 text-[11px]"
                                >
                                  Abrir carpeta
                                </button>
                              </div>
                            )}

                            {song.status === "failed" && song.error_message && !batch.error_message && (
                              <p
                                className="mt-2 font-mono-tabular text-[10px]"
                                style={{ color: "var(--accent-indigo)" }}
                              >
                                {song.error_message}
                              </p>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Filterable Live WebSocket Telemetry Console with Smooth Auto-Scroll */}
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

          <div className="console-surface h-[380px] overflow-y-auto rounded-2xl p-3 font-mono-tabular text-[11px] leading-relaxed">
            {filteredLogs.length === 0 ? (
              <div className="py-12 text-center" style={{ color: "var(--text-muted)" }}>
                Sin eventos registrados para el filtro {activeTag}.
              </div>
            ) : (
              <>
                {filteredLogs.map((entry) => (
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
                ))}
                <div ref={consoleEndRef} />
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
