import { useState } from "react";
import type { BatchDetail, LogEntry, SiliconTelemetry } from "../../types/studio";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";

interface BatchProgressListProps {
  batches: BatchDetail[];
  logs: LogEntry[];
  nowMs: number;
  killSwitchFrozen: boolean;
  onResumeBatch: (batchId: string) => Promise<void>;
  onRetryBatch: (batchId: string) => Promise<void>;
  onDeleteBatch: (batchId: string, force?: boolean) => Promise<void>;
  onRevealPath: (localPath: string) => Promise<void>;
  onOpenQA?: (songId: string) => void;
}

const PROVIDER_SHORT_TAG: Record<string, string> = {
  modal: "MOD",
  lightning: "LGT",
  cerebrium: "CRB",
  daytona: "DAY",
  deepgram: "DGP",
};

const PIPELINE_PHASES = [
  { id: "stage1", label: "Stage 1" },
  { id: "encode", label: "Encode" },
  { id: "dit", label: "DiT" },
  { id: "decode", label: "Decode" },
  { id: "post3d", label: "3D/SPAN" },
  { id: "audio_qa", label: "Audio/QA" },
] as const;

type PipelinePhaseStatus = "pending" | "active" | "done" | "failed";

function resolveProviderTag(providerId?: string | null): string | null {
  if (!providerId) return null;
  const key = providerId.toLowerCase();
  return PROVIDER_SHORT_TAG[key] ?? providerId.slice(0, 3).toUpperCase();
}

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

function formatDecoderBackendLabel(
  telemetry?: SiliconTelemetry,
  batchRequested?: string | null
): string {
  if (telemetry?.vae_decoder_backend_display) {
    return String(telemetry.vae_decoder_backend_display);
  }
  const requested = String(
    telemetry?.vae_decoder_backend_requested ?? batchRequested ?? "compiled_graph"
  );
  const rawExecuted = telemetry?.vae_decoder_backend ?? telemetry?.vae_accel_mode ?? requested;
  let executed = String(rawExecuted);
  const hasGraphs =
    Array.isArray(telemetry?.graphs_captured) && telemetry.graphs_captured.length > 0;
  if (
    executed === "compiled_graph" &&
    (telemetry?.vae_accel_mode === "compiled" || telemetry?.vae_accel_mode === "eager") &&
    !hasGraphs &&
    !telemetry?.trt_psnr_db
  ) {
    executed = String(telemetry.vae_accel_mode);
  }
  if (requested && executed && requested !== executed) {
    return `${requested} -> ${executed}`;
  }
  return executed || requested;
}

function resolveBatchPhaseSteps(
  batch: BatchDetail,
  logs: LogEntry[],
  isLatestActive: boolean
): Array<{ id: string; label: string; status: PipelinePhaseStatus; detail?: string }> {
  const st = batch.status.toLowerCase();
  const primaryTel = batch.songs.find((s) => s.telemetry)?.telemetry;
  const timings: Record<string, string | undefined> = {
    encode:
      typeof primaryTel?.vae_encode_s === "number"
        ? `${primaryTel.vae_encode_s.toFixed(1)}s`
        : undefined,
    dit: typeof primaryTel?.dit_s === "number" ? `${primaryTel.dit_s.toFixed(1)}s` : undefined,
    decode:
      typeof primaryTel?.vae_decode_s === "number"
        ? `${primaryTel.vae_decode_s.toFixed(1)}s`
        : undefined,
    post3d:
      typeof primaryTel?.nvenc_s === "number"
        ? `${primaryTel.nvenc_s.toFixed(1)}s`
        : typeof primaryTel?.lane3_nvenc_s === "number"
        ? `${primaryTel.lane3_nvenc_s.toFixed(1)}s`
        : undefined,
  };

  if (st === "done") {
    return PIPELINE_PHASES.map((p) => ({
      id: p.id,
      label: p.label,
      status: "done" as const,
      detail: timings[p.id],
    }));
  }

  let activeIdx = 0;
  const phase = (batch.live_phase || "").toUpperCase();
  if (phase.includes("AUDIO") || phase.includes("DESCARGANDO") || phase.includes("SELLANDO")) {
    activeIdx = 5;
  } else if (phase.includes("CARRIL3") || phase.includes("3D") || phase.includes("NVENC")) {
    activeIdx = 4;
  } else if (phase.includes("DECODE")) {
    activeIdx = 3;
  } else if (phase.includes("DIT")) {
    activeIdx = 2;
  } else if (phase.includes("ENCODE")) {
    activeIdx = 1;
  } else if (phase.includes("INFERENCIA")) {
    activeIdx = 1;
    if (isLatestActive) {
      const recent = logs.slice(-80);
      for (let i = recent.length - 1; i >= 0; i -= 1) {
        const msg = recent[i].message;
        if (
          msg.includes("[AUDIO-MASTER]") ||
          msg.includes("Auditoria QA") ||
          msg.includes("[DESCARGANDO_MASTER]")
        ) {
          activeIdx = 5;
          break;
        }
        if (
          msg.includes("[Oklab+NVENC]") ||
          msg.includes("[Carril 3]") ||
          msg.includes("[SPAN]") ||
          msg.includes("[ADR-09")
        ) {
          activeIdx = 4;
          break;
        }
        if (msg.includes("[VAEDecode]")) {
          activeIdx = 3;
          break;
        }
        if (msg.includes("[DiT]")) {
          activeIdx = 2;
          break;
        }
        if (msg.includes("[VAEEncode]")) {
          activeIdx = 1;
          break;
        }
      }
    }
  } else if (
    phase.includes("SUBIENDO") ||
    phase.includes("DESPACHADO") ||
    phase.includes("ARRANCANDO")
  ) {
    activeIdx = 0;
  }

  if (typeof primaryTel?.nvenc_s === "number") activeIdx = Math.max(activeIdx, 5);
  else if (typeof primaryTel?.vae_decode_s === "number") activeIdx = Math.max(activeIdx, 4);
  else if (typeof primaryTel?.dit_s === "number") activeIdx = Math.max(activeIdx, 3);
  else if (typeof primaryTel?.vae_encode_s === "number") activeIdx = Math.max(activeIdx, 2);

  if (st === "failed") {
    return PIPELINE_PHASES.map((p, idx) => ({
      id: p.id,
      label: p.label,
      status: idx < activeIdx ? "done" : idx === activeIdx ? "failed" : "pending",
      detail: timings[p.id],
    }));
  }

  if (st === "queued") {
    return PIPELINE_PHASES.map((p, idx) => ({
      id: p.id,
      label: p.label,
      status: idx === 0 ? "active" : "pending",
      detail: timings[p.id],
    }));
  }

  return PIPELINE_PHASES.map((p, idx) => ({
    id: p.id,
    label: p.label,
    status: idx < activeIdx ? "done" : idx === activeIdx ? "active" : "pending",
    detail: timings[p.id],
  }));
}

export function BatchProgressList({
  batches,
  logs,
  nowMs,
  killSwitchFrozen,
  onResumeBatch,
  onRetryBatch,
  onDeleteBatch,
  onRevealPath,
  onOpenQA,
}: BatchProgressListProps) {
  const [resumingId, setResumingId] = useState<string | null>(null);
  const [confirmDeleteBatchId, setConfirmDeleteBatchId] = useState<string | null>(null);
  const [deletingBatchId, setDeletingBatchId] = useState<string | null>(null);

  const activeBatch = batches[0] ?? null;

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
    <div className="glass-panel rounded-2xl p-4 lg:col-span-6">
      <div className="mb-3 flex items-center justify-between">
        <h2
          className="font-display text-sm font-semibold"
          style={{ color: "var(--text-strong)" }}
        >
          Progreso por Lote y Canción
        </h2>
        <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
          SQLite WAL
        </span>
      </div>

      {batches.length === 0 ? (
        <div className="py-12 text-center text-xs" style={{ color: "var(--text-muted)" }}>
          No hay lotes registrados todavía.
        </div>
      ) : (
        <div className="max-h-[420px] space-y-3 overflow-y-auto pr-1">
          {batches.map((batch) => {
            const batchRunning = batch.status === "running";
            const batchFailed = batch.status === "failed";
            const batchDone = batch.status === "done";

            return (
              <div
                key={batch.id}
                className={`rounded-2xl p-3.5 ${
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
                        <StatusBadge tone="ok" pulse={!killSwitchFrozen}>
                          {phaseDisplay(batch.live_phase)} ·{" "}
                          {formatChrono(computeBatchElapsed(batch))}
                        </StatusBadge>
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

                  <div className="flex items-center gap-1.5">
                    <StatusBadge
                      tone={batchFailed ? "critical" : batchDone ? "ok" : "accent"}
                    >
                      {batch.status.toUpperCase()}
                    </StatusBadge>
                    <StudioButton
                      variant={batchFailed ? "primary" : "secondary"}
                      size="xs"
                      disabled={killSwitchFrozen || resumingId === batch.id}
                      onClick={() =>
                        void (batchFailed ? handleRetry(batch.id) : handleResume(batch.id))
                      }
                    >
                      {resumingId === batch.id
                        ? "..."
                        : batchFailed
                        ? "Reintentar"
                        : "Reanudar"}
                    </StudioButton>
                    <StudioButton
                      variant="secondary"
                      size="xs"
                      disabled={deletingBatchId === batch.id}
                      onClick={() =>
                        setConfirmDeleteBatchId((prev) =>
                          prev === batch.id ? null : batch.id
                        )
                      }
                      title="Cancelar y eliminar lote de la cola SQLite (archivos en disco intactos)"
                    >
                      {["running", "queued", "resuming"].includes(batch.status.toLowerCase())
                        ? "Cancelar"
                        : "Quitar"}
                    </StudioButton>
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
                    <span
                      className="text-[11px] font-medium"
                      style={{ color: "var(--text-strong)" }}
                    >
                      ¿Eliminar este lote de la cola?
                    </span>
                    <div className="flex items-center gap-1.5">
                      <StudioButton
                        variant="primary"
                        size="xs"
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
                        className="h-6 px-2.5 text-[10px]"
                      >
                        {deletingBatchId === batch.id ? "..." : "Sí"}
                      </StudioButton>
                      <StudioButton
                        variant="secondary"
                        size="xs"
                        onClick={() => setConfirmDeleteBatchId(null)}
                        className="h-6 px-2.5 text-[10px]"
                      >
                        No
                      </StudioButton>
                    </div>
                  </div>
                )}

                {batchFailed && batch.error_message && (
                  <div
                    className="selectable-text mt-2.5 rounded-xl p-2.5 font-mono-tabular text-[11px]"
                    style={{
                      background: "var(--inverse-bg)",
                      color: "var(--inverse-fg)",
                      border: "1px solid var(--inverse-border)",
                    }}
                  >
                    {batch.error_message}
                  </div>
                )}

                {/* 6-Phase Visual Pipeline Stepper (100% Cool Spectrum) */}
                <div
                  className="mt-3 grid grid-cols-3 gap-1.5 sm:grid-cols-6"
                  aria-label="Fases de procesamiento del lote"
                >
                  {resolveBatchPhaseSteps(
                    batch,
                    logs,
                    activeBatch?.id === batch.id
                  ).map((step, idx) => {
                    const isDone = step.status === "done";
                    const isActive = step.status === "active";
                    const isErr = step.status === "failed";
                    return (
                      <div
                        key={step.id}
                        className="flex flex-col items-center justify-center rounded-xl px-1.5 py-2 text-center font-mono-tabular"
                        style={{
                          background: isDone
                            ? "var(--accent-cyan-soft-bg)"
                            : isActive
                            ? "var(--accent-soft-bg)"
                            : isErr
                            ? "var(--inverse-bg)"
                            : "var(--glass-track-bg)",
                          border: isActive
                            ? "1px solid var(--accent-blue)"
                            : isDone
                            ? "1px solid var(--glass-card-active-border)"
                            : isErr
                            ? "1px solid var(--inverse-border)"
                            : "1px solid var(--border-subtle)",
                        }}
                        title={
                          step.detail
                            ? `${step.label}: ${step.detail}`
                            : `${step.label} (${step.status})`
                        }
                      >
                        <div className="flex items-center gap-1">
                          {isActive && !killSwitchFrozen ? (
                            <span className="pulse-dot" />
                          ) : (
                            <span
                              className="text-[8px] font-bold opacity-80"
                              style={{
                                color: isDone
                                  ? "var(--accent-cyan)"
                                  : isErr
                                  ? "var(--inverse-fg)"
                                  : "var(--text-muted)",
                              }}
                            >
                              0{idx + 1}
                            </span>
                          )}
                          <span
                            className="text-[10px] font-semibold tracking-tight"
                            style={{
                              color: isDone
                                ? "var(--accent-cyan)"
                                : isActive
                                ? "var(--text-strong)"
                                : isErr
                                ? "var(--inverse-fg)"
                                : "var(--text-muted)",
                            }}
                          >
                            {step.label}
                          </span>
                        </div>
                        <span
                          className="mt-0.5 text-[9px]"
                          style={{
                            color: isDone
                              ? "var(--accent-cyan)"
                              : isActive
                              ? "var(--accent-blue)"
                              : isErr
                              ? "var(--inverse-fg)"
                              : "var(--text-muted)",
                          }}
                        >
                          {step.detail ??
                            (isDone
                              ? "OK"
                              : isActive
                              ? "ACTIVO"
                              : isErr
                              ? "ERROR"
                              : "PEND")}
                        </span>
                      </div>
                    );
                  })}
                </div>

                {/* Songs List */}
                <div className="mt-3 space-y-2">
                  {batch.songs.map((song) => {
                    const pct =
                      song.total_segments > 0
                        ? Math.round((song.completed_segments / song.total_segments) * 100)
                        : 0;
                    const songRunning =
                      (song.status === "running" || batchRunning) && !killSwitchFrozen;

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
                          <div className="flex min-w-0 items-center gap-1.5">
                            <span
                              className="truncate font-medium"
                              style={{ color: "var(--text-strong)" }}
                            >
                              {song.filename || song.asset_id}
                            </span>
                            {Array.from(
                              new Set(
                                (song.segments ?? [])
                                  .map((seg) => resolveProviderTag(seg.provider_id))
                                  .filter((t): t is string => Boolean(t))
                              )
                            ).map((tag) => (
                              <span
                                key={tag}
                                className="shrink-0 rounded px-1.5 py-0.5 font-mono-tabular text-[9px] font-bold"
                                style={{
                                  background: "var(--accent-soft-bg)",
                                  color: "var(--accent-blue)",
                                }}
                              >
                                [{tag}]
                              </span>
                            ))}
                            {batch.cpu_offload_mode === "daytona" && (
                              <span
                                className="shrink-0 rounded px-1.5 py-0.5 font-mono-tabular text-[9px] font-bold"
                                style={{
                                  background: "var(--accent-cyan-soft-bg)",
                                  color: "var(--accent-cyan)",
                                }}
                              >
                                [DAY]
                              </span>
                            )}
                          </div>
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
                            className={`h-full rounded-full transition-[width] duration-200 ${
                              songRunning && pct < 100 ? "running-shimmer-bar" : ""
                            }`}
                            style={{
                              width: `${songRunning && pct === 0 ? 35 : pct}%`,
                              background:
                                songRunning && pct < 100
                                  ? undefined
                                  : "linear-gradient(90deg, #2563eb 0%, #4f46e5 55%, #38bdf8 100%)",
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
                              <div
                                title={
                                  song.telemetry.trt_fallback_reason ||
                                  song.telemetry.vae_accel_fallback_reason ||
                                  undefined
                                }
                              >
                                <span style={{ color: "var(--text-muted)" }}>Decoder: </span>
                                <span style={{ color: "var(--accent-blue)" }}>
                                  {formatDecoderBackendLabel(
                                    song.telemetry,
                                    batch.vae_decoder_backend
                                  )}
                                </span>
                              </div>
                              <div>
                                <span style={{ color: "var(--text-muted)" }}>Cloud / RIFE: </span>
                                <span style={{ color: "var(--text-strong)" }}>
                                  {String(
                                    song.telemetry.cloud_provider ??
                                      batch.cloud_provider ??
                                      "modal"
                                  )}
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
                              className="selectable-text min-w-0 flex-1 truncate font-mono-tabular text-[10px]"
                              style={{ color: "var(--accent-cyan)" }}
                              title={song.output_mp4_path}
                            >
                              {song.output_mp4_path}
                            </span>
                            {onOpenQA && (
                              <StudioButton
                                variant="primary"
                                size="xs"
                                onClick={() => onOpenQA(song.id)}
                                className="shrink-0"
                              >
                                QA A/B
                              </StudioButton>
                            )}
                            <StudioButton
                              variant="secondary"
                              size="xs"
                              onClick={() => void onRevealPath(song.output_mp4_path!)}
                              className="shrink-0"
                            >
                              Abrir carpeta
                            </StudioButton>
                          </div>
                        )}

                        {song.status === "failed" &&
                          song.error_message &&
                          !batch.error_message && (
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
  );
}
