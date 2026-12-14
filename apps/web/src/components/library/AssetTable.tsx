import { useState } from "react";
import type {
  MediaAsset,
  PremasterJobStatus,
  PremasterMode,
  TrafficLight,
} from "../../types/studio";
import { GlassCard } from "../ui/GlassCard";
import { StatusBadge, type BadgeTone } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";
import type { TrafficFilter } from "./LibraryToolbar";

interface AssetTableProps {
  assets: MediaAsset[];
  totalAssetCount: number;
  selectedIds: string[];
  trafficFilter: TrafficFilter;
  premasterProgress?: PremasterJobStatus | null;
  onToggleSelect: (id: string) => void;
  onSelectAll: (ids: string[]) => void;
  onResetFilter: () => void;
  onDeleteAsset: (id: string) => Promise<void>;
  onProbeCadence?: (assetId: string) => Promise<void>;
  onStartPremaster?: (assetId: string, mode: PremasterMode) => Promise<void>;
  onCancelPremaster?: (jobId: string) => Promise<void>;
  onSwitchToDrive: () => void;
}

const PREMASTER_MODE_OPTIONS: Array<{ value: PremasterMode; label: string }> = [
  { value: "standard_2997p", label: "Estándar 29.97p" },
  { value: "ivtc_23976p", label: "IVTC 23.976p (-20%)" },
  { value: "hero_5994p", label: "Hero 59.94p" },
];

function formatDuration(sec: number): string {
  const total = Math.max(0, Math.round(sec));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatFpsRational(num: number, den: number): string {
  if (!den) return "30000/1001 (29.97 fps)";
  return `${num}/${den} (${(num / den).toFixed(2)} fps)`;
}

function trafficBadgeMeta(light: TrafficLight): { label: string; tone: BadgeTone } {
  switch (light) {
    case "VERDE":
      return { label: "Listo", tone: "ok" };
    case "AMARILLO":
      return { label: "Requiere Premaster", tone: "warn" };
    case "ROJO":
      return { label: "Bloqueado", tone: "critical" };
  }
}

export function AssetTable({
  assets,
  totalAssetCount,
  selectedIds,
  trafficFilter,
  premasterProgress,
  onToggleSelect,
  onSelectAll,
  onResetFilter,
  onDeleteAsset,
  onProbeCadence,
  onStartPremaster,
  onCancelPremaster,
  onSwitchToDrive,
}: AssetTableProps) {
  const [premasterModeByAsset, setPremasterModeByAsset] = useState<
    Record<string, PremasterMode>
  >({});
  const [probingAssetId, setProbingAssetId] = useState<string | null>(null);
  const [launchingPremasterId, setLaunchingPremasterId] = useState<string | null>(null);

  const visibleIds = assets.map((a) => a.id);
  const allVisibleSelected =
    visibleIds.length > 0 && visibleIds.every((id) => selectedIds.includes(id));

  const handleToggleAllVisible = () => {
    if (allVisibleSelected) {
      const visibleSet = new Set(visibleIds);
      onSelectAll(selectedIds.filter((id) => !visibleSet.has(id)));
    } else {
      onSelectAll(Array.from(new Set([...selectedIds, ...visibleIds])));
    }
  };

  return (
    <div className="space-y-3">
      {/* Live Premaster 10-bit WebSocket Progress */}
      {premasterProgress &&
        (premasterProgress.status === "running" ||
          premasterProgress.status === "failed") && (
          <GlassCard variant="active" padding="md">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2">
                <span
                  className={
                    premasterProgress.status === "running"
                      ? "pulse-dot"
                      : "pulse-dot-warn"
                  }
                />
                <span
                  className="font-display font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Premaster 10-bit ADR-04: {premasterProgress.filename}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <span
                  className="font-mono-tabular text-[11px]"
                  style={{ color: "var(--accent-cyan)" }}
                >
                  {premasterProgress.percent}% · {premasterProgress.stage}
                </span>
                {premasterProgress.status === "running" && onCancelPremaster && (
                  <StudioButton
                    variant="secondary"
                    size="xs"
                    disabled={premasterProgress.stage === "cancelling"}
                    onClick={() => void onCancelPremaster(premasterProgress.job_id)}
                  >
                    {premasterProgress.stage === "cancelling"
                      ? "Cancelando..."
                      : "Cancelar premaster"}
                  </StudioButton>
                )}
              </div>
            </div>
            <p
              className="mt-1 text-[11px]"
              style={{ color: "var(--text-secondary)" }}
            >
              {premasterProgress.message}
            </p>
            <div
              className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full"
              style={{ background: "var(--border-subtle)" }}
            >
              <div
                className="running-shimmer-bar h-full w-full origin-left rounded-full transition-transform duration-300"
                style={{
                  transform: `scaleX(${Math.max(0.05, Math.min(1, premasterProgress.percent / 100))})`,
                }}
              />
            </div>
          </GlassCard>
        )}

      {/* List Header */}
      <div className="exec-stagger-2 flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="flex items-center gap-3">
          <span
            className="font-display text-xs font-semibold uppercase tracking-wider"
            style={{ color: "var(--text-secondary)" }}
          >
            Activos registrados ({assets.length}
            {trafficFilter !== "ALL" ? ` de ${totalAssetCount}` : ""})
          </span>
          {assets.length > 0 && (
            <button
              type="button"
              onClick={handleToggleAllVisible}
              className="cursor-pointer text-xs font-medium hover:underline"
              style={{ color: "var(--accent-blue)" }}
            >
              {allVisibleSelected ? "Deseleccionar visibles" : "Seleccionar visibles"}
            </button>
          )}
        </div>
        {selectedIds.length > 0 && (
          <span
            className="font-mono-tabular text-[11px]"
            style={{ color: "var(--accent-cyan)" }}
          >
            {selectedIds.length} seleccionados para lote
          </span>
        )}
      </div>

      {/* Empty States */}
      {totalAssetCount === 0 ? (
        <GlassCard variant="panel" padding="lg" className="exec-stagger-3 py-12 text-center">
          <p
            className="font-display text-base font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            Tu biblioteca está vacía
          </p>
          <p
            className="mx-auto mt-1.5 max-w-md text-xs"
            style={{ color: "var(--text-secondary)" }}
          >
            Añade archivos o carpetas locales con el selector nativo de Windows, o abre Google
            Drive (En Vivo) para traer premasters y DVDs directo a tu SSD local.
          </p>
          <div className="mt-4 flex justify-center">
            <StudioButton variant="secondary" size="sm" onClick={onSwitchToDrive}>
              Explorar Google Drive (rclone)
            </StudioButton>
          </div>
        </GlassCard>
      ) : assets.length === 0 ? (
        <GlassCard variant="panel" padding="lg" className="py-10 text-center">
          <p
            className="font-display text-sm font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            Sin activos en este filtro de semáforo
          </p>
          <div className="mt-3 flex justify-center">
            <StudioButton variant="secondary" size="sm" onClick={onResetFilter}>
              Mostrar todos ({totalAssetCount})
            </StudioButton>
          </div>
        </GlassCard>
      ) : (
        /* Dense Technical Asset Rows */
        <div className="exec-stagger-3 space-y-2.5">
          {assets.map((asset) => {
            const selected = selectedIds.includes(asset.id);
            const traffic = trafficBadgeMeta(asset.ai_traffic_light);
            const defaultPremasterMode: PremasterMode = asset.cadence_type?.includes(
              "telecine"
            )
              ? "ivtc_23976p"
              : "standard_2997p";
            const chosenMode = premasterModeByAsset[asset.id] || defaultPremasterMode;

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
                className={`cursor-pointer rounded-2xl px-4 py-3.5 ${
                  selected ? "glass-card-active" : "glass-card"
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex min-w-0 flex-1 items-start gap-3">
                    {/* Selection Checkbox */}
                    <div
                      className="mt-0.5 flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded-md border"
                      style={{
                        borderColor: selected
                          ? "var(--accent-blue)"
                          : "var(--border-strong)",
                        background: selected ? "var(--accent-blue)" : "transparent",
                        color: "#ffffff",
                      }}
                    >
                      {selected && (
                        <svg
                          viewBox="0 0 24 24"
                          className="h-3 w-3"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="3"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          aria-hidden="true"
                        >
                          <polyline points="20 6 9 17 4 12" />
                        </svg>
                      )}
                    </div>

                    <div className="min-w-0 flex-1">
                      {/* Title + Traffic Light + Cadence + Source Badges */}
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className="selectable-text font-display truncate text-sm font-semibold"
                          style={{ color: "var(--text-strong)" }}
                          title={asset.file_path}
                        >
                          {asset.filename}
                        </span>
                        <StatusBadge tone={traffic.tone} title={asset.ai_notes}>
                          {traffic.label}
                        </StatusBadge>
                        {asset.cadence_label && (
                          <StatusBadge
                            tone="accent"
                            title={`Cadencia ADR-04: ${asset.cadence_type || asset.cadence_label}`}
                          >
                            {asset.cadence_label}
                          </StatusBadge>
                        )}
                        {asset.source_type === "GDRIVE_RCLONE" && (
                          <StatusBadge
                            tone="accent"
                            title={asset.remote_path || "Google Drive"}
                          >
                            GDRIVE · SSD LOCAL
                          </StatusBadge>
                        )}
                      </div>

                      {/* Technical Metadata Strip (JetBrains Mono tabular-nums) */}
                      <div className="mt-2 flex flex-wrap items-center gap-1.5 font-mono-tabular text-[11px]">
                        {[
                          `${asset.width}x${asset.height}`,
                          formatFpsRational(asset.fps_num, asset.fps_den),
                          `SAR ${asset.sar} · DAR ${asset.dar}`,
                          formatDuration(asset.duration_s),
                          `${asset.segment_count_600f} segs (600f)`,
                        ].map((chip) => (
                          <span
                            key={chip}
                            className="rounded-md px-2 py-0.5"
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

                      {asset.ai_notes && (
                        <p
                          className="mt-1.5 text-[11px] leading-snug"
                          style={{ color: "var(--text-muted)" }}
                        >
                          {asset.ai_notes}
                        </p>
                      )}

                      {/* Inline Premaster 10-bit Action Strip (when AMARILLO) */}
                      {asset.ai_traffic_light === "AMARILLO" && onStartPremaster && (
                        <div
                          className="mt-2.5 flex flex-wrap items-center gap-2 rounded-xl p-2"
                          style={{
                            background: "var(--glass-track-bg)",
                            border: "1px solid var(--border-subtle)",
                          }}
                          onClick={(e) => e.stopPropagation()}
                        >
                          <select
                            aria-label="Modo de premaster"
                            value={chosenMode}
                            onChange={(e) =>
                              setPremasterModeByAsset((prev) => ({
                                ...prev,
                                [asset.id]: e.target.value as PremasterMode,
                              }))
                            }
                            className="studio-input h-8 w-auto min-w-[175px] py-0 font-mono-tabular text-[11px]"
                          >
                            {PREMASTER_MODE_OPTIONS.map((opt) => (
                              <option key={opt.value} value={opt.value}>
                                {opt.label}
                              </option>
                            ))}
                          </select>
                          <StudioButton
                            variant="primary"
                            size="sm"
                            disabled={launchingPremasterId === asset.id}
                            onClick={async (e) => {
                              e.stopPropagation();
                              setLaunchingPremasterId(asset.id);
                              try {
                                await onStartPremaster(asset.id, chosenMode);
                              } finally {
                                setLaunchingPremasterId(null);
                              }
                            }}
                          >
                            {launchingPremasterId === asset.id
                              ? "Generando..."
                              : "Generar Premaster 10-bit ($0.00)"}
                          </StudioButton>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Row Actions */}
                  <div className="flex shrink-0 items-center gap-1.5">
                    {onProbeCadence && (
                      <StudioButton
                        variant="secondary"
                        size="sm"
                        disabled={probingAssetId === asset.id}
                        onClick={async (e) => {
                          e.stopPropagation();
                          setProbingAssetId(asset.id);
                          try {
                            await onProbeCadence(asset.id);
                          } finally {
                            setProbingAssetId(null);
                          }
                        }}
                        title="Ejecutar diagnóstico forense de cadencia ADR-04 (Capas 1-3)"
                      >
                        {probingAssetId === asset.id ? "Analizando..." : "Cadencia"}
                      </StudioButton>
                    )}
                    <StudioButton
                      variant="secondary"
                      size="sm"
                      onClick={(e) => {
                        e.stopPropagation();
                        void onDeleteAsset(asset.id);
                      }}
                    >
                      Quitar
                    </StudioButton>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
