import { useMemo, useState } from "react";
import {
  computeProviderCapRatio,
  useMultiCloudSummary,
} from "../../hooks/useMultiCloudSummary";
import type {
  BatchDetail,
  CloudProviderState,
  GpuSlotSnapshot,
  LogEntry,
  LogTag,
  MultiCloudProviderId,
} from "../../types/studio";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";

type NodeVisualState = "idle" | "processing" | "preemption" | "warning" | "frozen";

interface MultiCloudBrainGraphProps {
  slots: GpuSlotSnapshot[];
  batches: BatchDetail[];
  logs: LogEntry[];
  cloudProviders: CloudProviderState[];
  killSwitchFrozen: boolean;
  onFilterLogs: (tag: LogTag) => void;
  onGoToLibrary: () => void;
  onGoToQA: () => void;
  onOpenVaultProviders: (focusProvider?: MultiCloudProviderId) => void;
  onOpenVaultS3: () => void;
  onRefreshCloudStatus: () => Promise<void>;
}

interface GpuNodeConfig {
  id: MultiCloudProviderId;
  name: string;
  tag: string;
  spec: string;
  y: number;
  centerY: number;
}

const GPU_NODES: GpuNodeConfig[] = [
  { id: "modal", name: "Modal", tag: "MOD", spec: "RTX PRO 6000 · 2.5x", y: 18, centerY: 50 },
  {
    id: "lightning",
    name: "Lightning AI",
    tag: "LGT",
    spec: "RTX PRO 6000 · 2.5x",
    y: 98,
    centerY: 130,
  },
  { id: "cerebrium", name: "Cerebrium", tag: "CRB", spec: "L40S · 2.0x", y: 178, centerY: 210 },
];

function edgeClass(state: NodeVisualState): string {
  switch (state) {
    case "processing":
      return "neural-edge-active";
    case "preemption":
    case "warning":
      return "neural-edge-warn";
    case "frozen":
      return "neural-edge-frozen";
    default:
      return "neural-edge-idle";
  }
}

function edgeStroke(state: NodeVisualState): string {
  switch (state) {
    case "processing":
      return "var(--accent-cyan)";
    case "preemption":
    case "warning":
      return "var(--accent-indigo)";
    case "frozen":
      return "var(--text-muted)";
    default:
      return "var(--border-strong)";
  }
}

function nodeBorderStroke(state: NodeVisualState): string {
  switch (state) {
    case "processing":
      return "var(--accent-cyan)";
    case "preemption":
    case "warning":
      return "var(--accent-indigo)";
    case "frozen":
      return "var(--inverse-border)";
    default:
      return "var(--border-strong)";
  }
}

function onNodeKeyDown(e: React.KeyboardEvent, handler: () => void) {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    handler();
  }
}

export function MultiCloudBrainGraph({
  slots,
  batches,
  logs,
  cloudProviders,
  killSwitchFrozen,
  onFilterLogs,
  onGoToLibrary,
  onGoToQA,
  onOpenVaultProviders,
  onOpenVaultS3,
  onRefreshCloudStatus,
}: MultiCloudBrainGraphProps) {
  const [brainDrawerOpen, setBrainDrawerOpen] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const summary = useMultiCloudSummary(cloudProviders);

  const activeBatch = batches[0] ?? null;

  const topology = useMemo(() => {
    const activeSlots = slots.filter(
      (s) => (s.status === "running" || s.status === "sealing") && Boolean(s.modal_call_id)
    );
    const uploading = slots.some((s) => s.status === "uploading");
    const isRunning = activeSlots.length > 0 || uploading || activeBatch?.status === "running";

    // Detect preemption / retry hints in recent telemetry logs
    const recentLogs = logs.slice(-40);
    const hasPreemption = recentLogs.some((l) =>
      /preempt|reintent|fallback|retry|spot/i.test(l.message)
    );

    const activeProviderIds = new Set<string>();
    for (const s of activeSlots) {
      const m = s.role?.match(/\[(MOD|LGT|CRB)\]/i);
      if (m) {
        const tag = m[1].toUpperCase();
        if (tag === "MOD") activeProviderIds.add("modal");
        if (tag === "LGT") activeProviderIds.add("lightning");
        if (tag === "CRB") activeProviderIds.add("cerebrium");
      } else {
        activeProviderIds.add("modal");
      }
    }
    if (activeBatch?.status === "running" && activeProviderIds.size === 0) {
      activeProviderIds.add("modal");
    }

    const resolveGpuState = (id: MultiCloudProviderId): NodeVisualState => {
      if (killSwitchFrozen) return "frozen";
      const p = summary.byId[id];
      if (activeProviderIds.has(id)) {
        return hasPreemption ? "preemption" : "processing";
      }
      if (p?.enabled) {
        const capRatio = computeProviderCapRatio(p);
        const expiring =
          p.expired || (p.days_to_expiration !== null && p.days_to_expiration <= 14);
        if (expiring || capRatio >= 0.85) return "warning";
      }
      return "idle";
    };

    const gpuStates: Record<MultiCloudProviderId, NodeVisualState> = {
      modal: resolveGpuState("modal"),
      lightning: resolveGpuState("lightning"),
      cerebrium: resolveGpuState("cerebrium"),
      daytona: "idle",
      deepgram: "idle",
    };

    const brainState: NodeVisualState = killSwitchFrozen
      ? "frozen"
      : isRunning
      ? hasPreemption
        ? "preemption"
        : "processing"
      : summary.alertCount > 0
      ? "warning"
      : "idle";

    const ingestState: NodeVisualState = killSwitchFrozen
      ? "frozen"
      : uploading || activeBatch?.live_phase?.toUpperCase().includes("SUBIENDO")
      ? "processing"
      : "idle";

    const s3State: NodeVisualState = killSwitchFrozen
      ? "frozen"
      : isRunning
      ? "processing"
      : "idle";

    const masterState: NodeVisualState = killSwitchFrozen
      ? "frozen"
      : activeBatch?.live_phase?.toUpperCase().includes("SELLANDO") ||
        activeBatch?.live_phase?.toUpperCase().includes("AUDIO") ||
        activeBatch?.live_phase?.toUpperCase().includes("DESCARGANDO")
      ? "processing"
      : "idle";

    const daytonaEnabled = Boolean(summary.byId.daytona?.enabled);
    const deepgramEnabled = Boolean(summary.byId.deepgram?.enabled);
    const hasQaReady = batches.some((b) => b.songs.some((s) => Boolean(s.output_mp4_path)));

    return {
      activeSlotsCount: activeSlots.length,
      isRunning,
      hasPreemption,
      gpuStates,
      brainState,
      ingestState,
      s3State,
      masterState,
      daytonaEnabled,
      deepgramEnabled,
      hasQaReady,
    };
  }, [slots, batches, activeBatch, logs, killSwitchFrozen, summary]);

  const statusSummaryLabel = killSwitchFrozen
    ? "CONGELADO (KILL-SWITCH)"
    : topology.brainState === "processing"
    ? `PROCESANDO · ${topology.activeSlotsCount} GPU${topology.activeSlotsCount === 1 ? "" : "S"}`
    : topology.brainState === "preemption"
    ? "PREEMPTION / REINTENTO"
    : topology.brainState === "warning"
    ? `ALERTA FINOPS (${summary.alertCount})`
    : "EN REPOSO · 0% CPU";

  const statusSummaryTone = killSwitchFrozen
    ? "critical"
    : topology.brainState === "processing"
    ? "ok"
    : topology.brainState === "preemption" || topology.brainState === "warning"
    ? "warn"
    : "neutral";

  return (
    <section
      aria-label="Topología Neuronal Multi-Cloud"
      className="glass-panel exec-stagger-1 rounded-2xl"
    >
      <div className="top-accent-bar" />
      <div className="px-4 pt-3 pb-3">
        {/* Top Micro-Header */}
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <h2
              className="font-display text-xs font-bold uppercase tracking-wider"
              style={{ color: "var(--text-strong)" }}
            >
              Cerebro Enrutador Multi-Cloud
            </h2>
            <StatusBadge
              tone={statusSummaryTone}
              pulse={topology.brainState === "processing"}
            >
              {statusSummaryLabel}
            </StatusBadge>
            <span
              className="hidden font-mono-tabular text-[11px] sm:inline"
              style={{ color: "var(--text-muted)" }}
            >
              Saldo GPU útil: ${summary.usableGpuBalanceUsd.toFixed(2)}
            </span>
          </div>

          <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
            Clic en cualquier nodo para inspeccionar o filtrar telemetría
          </span>
        </div>

        {/* Full-Width Interactive SVG Topology (960x260) */}
        <div className="w-full overflow-x-auto">
          <svg
            viewBox="0 0 960 260"
            className="h-[248px] w-full min-w-[740px] select-none"
            role="img"
            aria-label="Diagrama interactivo de enrutamiento Multi-Cloud: Ingesta, Cerebro Enrutador, GPUs Modal, Lightning AI y Cerebrium, Puente S3 y Master 10-bit con Deepgram"
          >
            <defs>
              <linearGradient id="crsBrainGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="var(--accent-cyan)" />
                <stop offset="55%" stopColor="var(--accent-blue)" />
                <stop offset="100%" stopColor="var(--accent-indigo)" />
              </linearGradient>
            </defs>

            {/* === CONNECTING NEURAL EDGES === */}
            {/* Col 1 (Ingesta) -> Col 2 (Cerebro) */}
            <path
              d="M 176 130 C 198 130, 212 130, 232 130"
              fill="none"
              stroke={edgeStroke(topology.ingestState === "idle" ? topology.brainState : topology.ingestState)}
              strokeWidth={topology.isRunning ? 2.2 : 1.5}
              strokeOpacity={topology.isRunning ? 0.95 : 0.6}
              className={edgeClass(topology.ingestState === "idle" ? topology.brainState : topology.ingestState)}
            />

            {/* Col 2 (Cerebro) -> Col 3 (3 GPU Lanes) & Col 3 -> Col 4 (Puente S3) */}
            {GPU_NODES.map((gpu) => {
              const st = topology.gpuStates[gpu.id];
              const p = summary.byId[gpu.id];
              const isEnabled = p ? p.enabled : gpu.id === "modal";
              const stroke = edgeStroke(st);
              const cls = edgeClass(st);
              const opacity = st === "processing" ? 0.95 : isEnabled ? 0.65 : 0.3;

              return (
                <g key={`edges-${gpu.id}`}>
                  <path
                    d={`M 348 130 C 378 130, 382 ${gpu.centerY}, 412 ${gpu.centerY}`}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={st === "processing" ? 2.2 : 1.4}
                    strokeOpacity={opacity}
                    className={cls}
                  />
                  <path
                    d={`M 608 ${gpu.centerY} C 634 ${gpu.centerY}, 636 130, 662 130`}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={st === "processing" ? 2.2 : 1.4}
                    strokeOpacity={opacity}
                    className={cls}
                  />
                </g>
              );
            })}

            {/* Col 4a (Puente S3) -> Col 4b (Master 10-bit + Deepgram) */}
            <path
              d="M 782 130 C 794 130, 800 130, 812 130"
              fill="none"
              stroke={edgeStroke(topology.masterState === "idle" ? topology.s3State : topology.masterState)}
              strokeWidth={topology.masterState === "processing" ? 2.2 : 1.5}
              strokeOpacity={topology.s3State === "processing" ? 0.9 : 0.6}
              className={edgeClass(topology.masterState === "idle" ? topology.s3State : topology.masterState)}
            />

            {/* === COLUMN 1: INGESTA (LOCAL / DAYTONA CPU) === */}
            <g
              role="button"
              tabIndex={0}
              className="cursor-pointer outline-none"
              onClick={() => {
                onFilterLogs("STAGE-1");
                if (!topology.isRunning) onGoToLibrary();
              }}
              onKeyDown={(e) =>
                onNodeKeyDown(e, () => {
                  onFilterLogs("STAGE-1");
                  if (!topology.isRunning) onGoToLibrary();
                })
              }
            >
              <title>Ingesta Stage 1 — Clic para filtrar STAGE-1 o abrir Biblioteca</title>
              <rect
                x="16"
                y="84"
                width="160"
                height="92"
                rx="14"
                fill="var(--glass-card-bg)"
                stroke={nodeBorderStroke(topology.ingestState)}
                strokeWidth="1.4"
              />
              <text
                x="30"
                y="108"
                fill="var(--text-muted)"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fontWeight="600"
              >
                STAGE-1 · INGESTA
              </text>
              <text
                x="30"
                y="128"
                fill="var(--text-strong)"
                fontSize="13"
                fontFamily="var(--font-display)"
                fontWeight="700"
              >
                Ingesta CPU
              </text>
              <text
                x="30"
                y="146"
                fill="var(--text-secondary)"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
              >
                {topology.daytonaEnabled ? "Local / Daytona CPU" : "Local · VapourSynth"}
              </text>
              <text
                x="30"
                y="164"
                fill={
                  topology.ingestState === "processing"
                    ? "var(--accent-cyan)"
                    : "var(--text-muted)"
                }
                fontSize="9.5"
                fontFamily="var(--font-mono)"
              >
                {topology.ingestState === "processing"
                  ? "Subiendo segmentos..."
                  : "Biblioteca / STAGE-1"}
              </text>
            </g>

            {/* === COLUMN 2: CEREBRO ENRUTADOR (CENTRAL HUB) === */}
            <g
              role="button"
              tabIndex={0}
              className="cursor-pointer outline-none"
              onClick={() => setBrainDrawerOpen((prev) => !prev)}
              onKeyDown={(e) => onNodeKeyDown(e, () => setBrainDrawerOpen((prev) => !prev))}
            >
              <title>Cerebro Enrutador — Clic para desplegar desglose FinOps inline</title>
              {/* Outer Halo Ring */}
              <circle
                cx="290"
                cy="130"
                r="58"
                fill="var(--glass-card-bg)"
                stroke={nodeBorderStroke(topology.brainState)}
                strokeWidth="1.6"
              />
              {/* Inner Dashed Ring (Rotates ONLY when processing) */}
              <circle
                cx="290"
                cy="130"
                r="47"
                fill="none"
                stroke="url(#crsBrainGrad)"
                strokeWidth="1.6"
                strokeDasharray="10 8"
                strokeOpacity={topology.brainState === "processing" ? 0.95 : 0.45}
                className={
                  topology.brainState === "processing"
                    ? "brain-core-ring-active"
                    : "brain-core-ring-idle"
                }
              />
              {/* Center Core Emblem */}
              <circle
                cx="290"
                cy="108"
                r="6"
                fill={
                  killSwitchFrozen
                    ? "var(--inverse-bg)"
                    : topology.brainState === "processing"
                    ? "var(--accent-cyan)"
                    : topology.brainState === "warning" || topology.brainState === "preemption"
                    ? "var(--accent-indigo)"
                    : "var(--accent-blue)"
                }
              />
              <text
                x="290"
                y="130"
                textAnchor="middle"
                fill="var(--text-strong)"
                fontSize="11.5"
                fontFamily="var(--font-display)"
                fontWeight="700"
              >
                Cerebro
              </text>
              <text
                x="290"
                y="144"
                textAnchor="middle"
                fill="var(--text-secondary)"
                fontSize="10"
                fontFamily="var(--font-mono)"
              >
                Enrutador
              </text>
              <text
                x="290"
                y="160"
                textAnchor="middle"
                fill="var(--accent-cyan)"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fontWeight="600"
              >
                {summary.enabledGpuProviders.length || 1} carril
                {summary.enabledGpuProviders.length === 1 ||
                summary.enabledGpuProviders.length === 0
                  ? ""
                  : "es"}
              </text>
            </g>

            {/* === COLUMN 3: 3 GPU PROVIDERS === */}
            {GPU_NODES.map((gpu) => {
              const p = summary.byId[gpu.id];
              const st = topology.gpuStates[gpu.id];
              const enabled = p ? p.enabled : gpu.id === "modal";
              const remaining = p ? p.credits_remaining_usd : 0;
              const capRatio = p ? Math.round(computeProviderCapRatio(p) * 100) : 0;
              const expiringText = p?.expired
                ? "VENCIDO"
                : p?.days_to_expiration !== null && p?.days_to_expiration !== undefined
                ? `${p.days_to_expiration}d`
                : null;
              const isAlert =
                Boolean(p?.enabled) &&
                (Boolean(p?.expired) ||
                  (p?.days_to_expiration !== null &&
                    p?.days_to_expiration !== undefined &&
                    p.days_to_expiration <= 14) ||
                  capRatio >= 85);

              return (
                <g
                  key={gpu.id}
                  role="button"
                  tabIndex={0}
                  className="cursor-pointer outline-none"
                  onClick={() => {
                    onFilterLogs("GPU");
                    onOpenVaultProviders(gpu.id);
                  }}
                  onKeyDown={(e) =>
                    onNodeKeyDown(e, () => {
                      onFilterLogs("GPU");
                      onOpenVaultProviders(gpu.id);
                    })
                  }
                >
                  <title>{`${gpu.name} (${gpu.spec}) — Clic para abrir Saldos en Bóveda y filtrar GPU`}</title>
                  <rect
                    x="412"
                    y={gpu.y}
                    width="196"
                    height="64"
                    rx="12"
                    fill={
                      st === "processing"
                        ? "var(--glass-card-active-bg)"
                        : "var(--glass-card-bg)"
                    }
                    stroke={nodeBorderStroke(st)}
                    strokeWidth={st === "processing" || isAlert ? "1.6" : "1.2"}
                    opacity={enabled ? 1 : 0.62}
                  />
                  {/* Tag + Name */}
                  <text
                    x="424"
                    y={gpu.y + 20}
                    fill="var(--accent-blue)"
                    fontSize="9.5"
                    fontFamily="var(--font-mono)"
                    fontWeight="700"
                  >
                    [{gpu.tag}]
                  </text>
                  <text
                    x="458"
                    y={gpu.y + 20}
                    fill="var(--text-strong)"
                    fontSize="12"
                    fontFamily="var(--font-display)"
                    fontWeight="700"
                  >
                    {gpu.name}
                  </text>
                  {/* Right Status Pill */}
                  <text
                    x="596"
                    y={gpu.y + 20}
                    textAnchor="end"
                    fill={
                      killSwitchFrozen
                        ? "var(--text-strong)"
                        : st === "processing"
                        ? "var(--accent-cyan)"
                        : isAlert
                        ? "var(--accent-indigo)"
                        : "var(--text-muted)"
                    }
                    fontSize="9.5"
                    fontFamily="var(--font-mono)"
                    fontWeight="600"
                  >
                    {killSwitchFrozen
                      ? "CONGELADO"
                      : st === "processing"
                      ? "ACTIVO"
                      : st === "preemption"
                      ? "REINTENTO"
                      : !enabled
                      ? "INACTIVO"
                      : p?.expired
                      ? "VENCIDO"
                      : capRatio >= 85
                      ? `TOPE ${capRatio}%`
                      : "LISTO"}
                  </text>

                  {/* Spec line */}
                  <text
                    x="424"
                    y={gpu.y + 38}
                    fill="var(--text-secondary)"
                    fontSize="10"
                    fontFamily="var(--font-mono)"
                  >
                    {gpu.spec}
                  </text>

                  {/* Balance + Expiry */}
                  <text
                    x="424"
                    y={gpu.y + 54}
                    fill="var(--text-strong)"
                    fontSize="10"
                    fontFamily="var(--font-mono)"
                    fontWeight="600"
                  >
                    ${remaining.toFixed(2)}
                  </text>
                  {expiringText && (
                    <text
                      x="596"
                      y={gpu.y + 54}
                      textAnchor="end"
                      fill={isAlert ? "var(--accent-indigo)" : "var(--text-muted)"}
                      fontSize="9.5"
                      fontFamily="var(--font-mono)"
                    >
                      {expiringText}
                    </text>
                  )}
                </g>
              );
            })}

            {/* === COLUMN 4A: PUENTE S3 (UPCLOUD / R2) === */}
            <g
              role="button"
              tabIndex={0}
              className="cursor-pointer outline-none"
              onClick={onOpenVaultS3}
              onKeyDown={(e) => onNodeKeyDown(e, onOpenVaultS3)}
            >
              <title>Puente S3 (UpCloud / R2) — Clic para abrir credenciales S3 en Bóveda</title>
              <rect
                x="662"
                y="84"
                width="120"
                height="92"
                rx="14"
                fill="var(--glass-card-bg)"
                stroke={nodeBorderStroke(topology.s3State)}
                strokeWidth="1.4"
              />
              <text
                x="674"
                y="108"
                fill="var(--text-muted)"
                fontSize="9"
                fontFamily="var(--font-mono)"
                fontWeight="600"
              >
                PUENTE S3
              </text>
              <text
                x="674"
                y="128"
                fill="var(--text-strong)"
                fontSize="12.5"
                fontFamily="var(--font-display)"
                fontWeight="700"
              >
                UpCloud / R2
              </text>
              <text
                x="674"
                y="146"
                fill="var(--text-secondary)"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
              >
                Artefactos P010
              </text>
              <text
                x="674"
                y="164"
                fill="var(--accent-blue)"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
              >
                Credenciales S3
              </text>
            </g>

            {/* === COLUMN 4B: MASTER 10-BIT + DEEPGRAM .SRT === */}
            <g
              role="button"
              tabIndex={0}
              className="cursor-pointer outline-none"
              onClick={() => {
                onFilterLogs("STAGE-3");
                if (topology.hasQaReady) onGoToQA();
              }}
              onKeyDown={(e) =>
                onNodeKeyDown(e, () => {
                  onFilterLogs("STAGE-3");
                  if (topology.hasQaReady) onGoToQA();
                })
              }
            >
              <title>Master 10-bit + Deepgram .SRT — Clic para ir a QA o filtrar STAGE-3</title>
              <rect
                x="812"
                y="84"
                width="134"
                height="92"
                rx="14"
                fill="var(--glass-card-bg)"
                stroke={nodeBorderStroke(topology.masterState)}
                strokeWidth="1.4"
              />
              <text
                x="824"
                y="108"
                fill="var(--text-muted)"
                fontSize="9"
                fontFamily="var(--font-mono)"
                fontWeight="600"
              >
                STAGE-3 · SELLADO
              </text>
              <text
                x="824"
                y="128"
                fill="var(--text-strong)"
                fontSize="12.5"
                fontFamily="var(--font-display)"
                fontWeight="700"
              >
                Master 10-bit
              </text>
              <text
                x="824"
                y="146"
                fill="var(--text-secondary)"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
              >
                {topology.deepgramEnabled ? "+ Deepgram .SRT" : "FLAC + AAC · QA"}
              </text>
              <text
                x="824"
                y="164"
                fill={topology.hasQaReady ? "var(--accent-cyan)" : "var(--text-muted)"}
                fontSize="9.5"
                fontFamily="var(--font-mono)"
              >
                {topology.hasQaReady ? "Abrir Visor QA" : "Filtrar STAGE-3"}
              </text>
            </g>
          </svg>
        </div>

        {/* Inline Compact Breakdown Drawer (toggled by clicking Cerebro Enrutador) */}
        <div className="accordion-grid" data-open={brainDrawerOpen ? "true" : "false"}>
          <div className="accordion-inner">
            <div
              className="mt-2.5 flex flex-wrap items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-xs"
              style={{
                background: "var(--glass-card-bg)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <div className="flex flex-wrap items-center gap-2">
                {cloudProviders.length === 0 ? (
                  <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                    Sin proveedores registrados en FinOps.
                  </span>
                ) : (
                  cloudProviders.map((p) => {
                    const capPct = Math.round(computeProviderCapRatio(p) * 100);
                    const expiring =
                      p.expired || (p.days_to_expiration !== null && p.days_to_expiration <= 14);
                    const tone = !p.enabled
                      ? "neutral"
                      : p.expired
                      ? "critical"
                      : expiring || capPct >= 85
                      ? "warn"
                      : "ok";
                    return (
                      <button
                        key={p.provider_id}
                        type="button"
                        onClick={() => onOpenVaultProviders(p.provider_id)}
                        className="cursor-pointer"
                      >
                        <StatusBadge tone={tone}>
                          {p.provider_id.toUpperCase()} · ${p.credits_remaining_usd.toFixed(2)}
                          {p.days_to_expiration !== null ? ` · ${p.days_to_expiration}d` : ""}
                        </StatusBadge>
                      </button>
                    );
                  })
                )}
              </div>

              <div className="flex items-center gap-2">
                <StudioButton
                  variant="secondary"
                  size="xs"
                  disabled={refreshing}
                  onClick={async () => {
                    setRefreshing(true);
                    try {
                      await onRefreshCloudStatus();
                    } finally {
                      setRefreshing(false);
                    }
                  }}
                >
                  {refreshing ? "Refrescando..." : "Refrescar Cloud"}
                </StudioButton>
                <StudioButton
                  variant="secondary"
                  size="xs"
                  onClick={() => onOpenVaultProviders()}
                >
                  Saldos y Vencimientos
                </StudioButton>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
