import { useState } from "react";
import type { BatchDetail } from "../../types/studio";
import { GlassCard } from "../ui/GlassCard";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";

interface BatchQueueListProps {
  batches: BatchDetail[];
  onDeleteBatch: (batchId: string, force?: boolean) => Promise<void>;
  onClearBatchHistory: () => Promise<void>;
}

export function BatchQueueList({
  batches,
  onDeleteBatch,
  onClearBatchHistory,
}: BatchQueueListProps) {
  const [deletingBatchId, setDeletingBatchId] = useState<string | null>(null);
  const [confirmDeleteBatchId, setConfirmDeleteBatchId] = useState<string | null>(null);
  const [confirmClearHistory, setConfirmClearHistory] = useState(false);

  const hasInactiveBatches = batches.some(
    (b) => !["running", "queued", "resuming"].includes(b.status.toLowerCase())
  );

  return (
    <GlassCard variant="panel" padding="lg">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2
            className="font-display text-sm font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            Cola de Lotes ({batches.length})
          </h2>
          <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
            Elimina lotes finalizados o fallidos sin borrar videos originales.
          </p>
        </div>

        {hasInactiveBatches &&
          (!confirmClearHistory ? (
            <StudioButton
              variant="secondary"
              size="xs"
              onClick={() => setConfirmClearHistory(true)}
            >
              Limpiar historial
            </StudioButton>
          ) : (
            <div
              className="inline-flex items-center gap-1.5 rounded-xl px-2 py-1"
              style={{
                background: "var(--accent-indigo-soft-bg)",
                border: "1px solid var(--border-accent)",
              }}
            >
              <span
                className="text-[10px] font-medium"
                style={{ color: "var(--text-strong)" }}
              >
                ¿Purgar inactivos?
              </span>
              <StudioButton
                variant="primary"
                size="xs"
                onClick={async () => {
                  setConfirmClearHistory(false);
                  await onClearBatchHistory();
                }}
              >
                Sí
              </StudioButton>
              <StudioButton
                variant="secondary"
                size="xs"
                onClick={() => setConfirmClearHistory(false)}
              >
                No
              </StudioButton>
            </div>
          ))}
      </div>

      {batches.length === 0 ? (
        <div
          className="rounded-2xl p-4 text-center text-xs"
          style={{
            background: "var(--glass-card-bg)",
            border: "1px solid var(--border-subtle)",
            color: "var(--text-muted)",
          }}
        >
          Sin lotes en cola ni historial todavía.
        </div>
      ) : (
        <div className="max-h-[260px] space-y-2 overflow-y-auto pr-1">
          {batches.slice(0, 12).map((b) => {
            const isActive = ["running", "queued", "resuming"].includes(
              b.status.toLowerCase()
            );
            return (
              <div
                key={b.id}
                className="glass-card space-y-2 rounded-2xl px-3 py-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span
                        className="truncate font-display text-xs font-semibold"
                        style={{ color: "var(--text-strong)" }}
                      >
                        {b.name}
                      </span>
                      <StatusBadge tone={isActive ? "ok" : "neutral"} pulse={isActive}>
                        {b.status.toUpperCase()}
                      </StatusBadge>
                    </div>
                    <div
                      className="mt-0.5 truncate font-mono-tabular text-[10px]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      {b.id} · ${b.actual_usd.toFixed(4)} USD · {b.songs.length} pista(s)
                    </div>
                  </div>
                  <StudioButton
                    variant="secondary"
                    size="xs"
                    disabled={deletingBatchId === b.id}
                    title="Cancelar y eliminar lote de la cola SQLite (videos intactos en disco)"
                    onClick={() =>
                      setConfirmDeleteBatchId((prev) => (prev === b.id ? null : b.id))
                    }
                  >
                    {deletingBatchId === b.id
                      ? "..."
                      : isActive
                      ? "Cancelar y eliminar"
                      : "Quitar"}
                  </StudioButton>
                </div>

                {confirmDeleteBatchId === b.id && (
                  <div
                    className="flex flex-wrap items-center justify-between gap-2 rounded-xl px-2.5 py-1.5"
                    style={{
                      background: "var(--accent-indigo-soft-bg)",
                      border: "1px solid var(--border-accent)",
                    }}
                  >
                    <span
                      className="text-[10px] font-medium"
                      style={{ color: "var(--text-strong)" }}
                    >
                      ¿Eliminar este lote de la cola?
                    </span>
                    <div className="flex items-center gap-1.5">
                      <StudioButton
                        variant="primary"
                        size="xs"
                        disabled={deletingBatchId === b.id}
                        onClick={async () => {
                          setDeletingBatchId(b.id);
                          try {
                            await onDeleteBatch(b.id, true);
                          } finally {
                            setDeletingBatchId(null);
                            setConfirmDeleteBatchId(null);
                          }
                        }}
                      >
                        Sí
                      </StudioButton>
                      <StudioButton
                        variant="secondary"
                        size="xs"
                        onClick={() => setConfirmDeleteBatchId(null)}
                      >
                        No
                      </StudioButton>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </GlassCard>
  );
}
