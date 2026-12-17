import { useEffect, useState } from "react";
import type {
  BatchDetail,
  CloudProviderState,
  GpuSlotSnapshot,
  LogEntry,
  LogTag,
  MultiCloudProviderId,
  StudioOpsMap,
  StudioOpSnapshot,
} from "../../types/studio";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";
import { BatchProgressList } from "./BatchProgressList";
import { GpuSlotsMatrix } from "./GpuSlotsMatrix";
import { MultiCloudBrainGraph } from "./MultiCloudBrainGraph";
import { TelemetryConsole } from "./TelemetryConsole";

interface MonitorPanelProps {
  slots: GpuSlotSnapshot[];
  batches: BatchDetail[];
  logs: LogEntry[];
  cloudProviders: CloudProviderState[];
  liveContainers: number | null;
  killSwitchFrozen: boolean;
  studioOps: StudioOpsMap;
  onOpenVaultProviders: (focusProvider?: MultiCloudProviderId) => void;
  onOpenVaultS3: () => void;
  onGoToLibrary: () => void;
  onResumeBatch: (batchId: string) => Promise<void>;
  onRetryBatch: (batchId: string) => Promise<void>;
  onDeleteBatch: (batchId: string, force?: boolean) => Promise<void>;
  onClearStuckBatches: () => Promise<void>;
  onClearLogs: () => Promise<void>;
  onClearViewerCache: () => Promise<void>;
  onRefreshCloudStatus: () => Promise<void>;
  onRedeployModal: () => Promise<void>;
  onSyncWeights: () => Promise<void>;
  onRunGpuSmokeTest: () => Promise<void>;
  onRevealPath: (localPath: string) => Promise<void>;
  onOpenQA?: (songId: string) => void;
  onGoToQA: () => void;
}

function opStatusBadge(
  op?: StudioOpSnapshot
): { text: string; tone: "ok" | "critical" | "accent" } | null {
  if (!op || op.status === "idle") return null;
  if (op.status === "running") return { text: "ACTIVO", tone: "accent" };
  if (op.status === "ok") return { text: "OK", tone: "ok" };
  return { text: "ERROR", tone: "critical" };
}

export function MonitorPanel({
  slots,
  batches,
  logs,
  cloudProviders,
  liveContainers,
  killSwitchFrozen,
  studioOps,
  onOpenVaultProviders,
  onOpenVaultS3,
  onGoToLibrary,
  onResumeBatch,
  onRetryBatch,
  onDeleteBatch,
  onClearStuckBatches,
  onClearLogs,
  onClearViewerCache,
  onRefreshCloudStatus,
  onRedeployModal,
  onSyncWeights,
  onRunGpuSmokeTest,
  onRevealPath,
  onOpenQA,
  onGoToQA,
}: MonitorPanelProps) {
  const [activeTag, setActiveTag] = useState<LogTag>("TODOS");
  const [opBusy, setOpBusy] = useState<string | null>(null);
  const [confirmClearFinished, setConfirmClearFinished] = useState(false);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const activeSlotsCount = slots.filter(
    (s) => (s.status === "running" || s.status === "sealing") && Boolean(s.modal_call_id)
  ).length;
  const uploadingLocal = slots.some((s) => s.status === "uploading");
  const activeBatch = batches[0] ?? null;
  const hasZeroLiveContainers = liveContainers === null || liveContainers === 0;
  const hasClearableBatches = batches.some((b) => {
    const st = b.status.toLowerCase();
    const isInactive = !["running", "queued", "resuming"].includes(st);
    const isStuckLocal =
      ["running", "queued", "resuming"].includes(st) && hasZeroLiveContainers;
    return isInactive || isStuckLocal;
  });
  const isRunning =
    (activeSlotsCount > 0 || uploadingLocal || activeBatch?.status === "running") &&
    !killSwitchFrozen;

  // 1-second chronometer tick strictly when active (0% CPU at idle)
  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [isRunning]);

  const redeployBadge = opStatusBadge(studioOps.redeploy);
  const syncBadge = opStatusBadge(studioOps.sync_weights);
  const smokeBadge = opStatusBadge(studioOps.gpu_smoke_test);

  return (
    <div className="section-enter space-y-4">
      {/* Compact Header & Consolidated Maintenance Toolbar (Zero duplicates with TopBar) */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1
            className="font-display text-xl font-bold tracking-tight"
            style={{ color: "var(--text-strong)" }}
          >
            Monitor en Vivo
          </h1>
          <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
            {activeBatch
              ? `Último lote: ${activeBatch.name} (${activeBatch.id}) · Estado ${activeBatch.status.toUpperCase()}`
              : "Sin lotes despachados aún. Inicia una masterización o canario desde Masterización."}
          </p>
        </div>

        {/* Single Consolidated Cockpit Maintenance Group */}
        <div className="flex flex-wrap items-center gap-1.5">
          <StudioButton
            variant="secondary"
            size="sm"
            disabled={opBusy !== null}
            onClick={async () => {
              setOpBusy("cloud");
              try {
                await onRefreshCloudStatus();
              } finally {
                setOpBusy(null);
              }
            }}
          >
            {opBusy === "cloud" ? "Consultando..." : "Refrescar Cloud"}
          </StudioButton>

          <StudioButton
            variant="secondary"
            size="sm"
            disabled={opBusy !== null || studioOps.redeploy.status === "running"}
            onClick={async () => {
              setOpBusy("redeploy");
              try {
                await onRedeployModal();
              } finally {
                setOpBusy(null);
              }
            }}
            title="Corta colas activas limpiamente y redespliega core/vsr_cloud/modal_app.py"
          >
            <span>
              {studioOps.redeploy.status === "running" || opBusy === "redeploy"
                ? "Redesplegando..."
                : "Redesplegar Modal"}
            </span>
            {redeployBadge && <StatusBadge tone={redeployBadge.tone}>{redeployBadge.text}</StatusBadge>}
          </StudioButton>

          <StudioButton
            variant="secondary"
            size="sm"
            disabled={
              killSwitchFrozen ||
              opBusy !== null ||
              studioOps.sync_weights.status === "running"
            }
            onClick={async () => {
              setOpBusy("sync_weights");
              try {
                await onSyncWeights();
              } finally {
                setOpBusy(null);
              }
            }}
            title="Ejecuta stage0_sync_weights en contenedor CPU ($0.00) y verifica hashes SHA-256 en /cache"
          >
            <span>
              {studioOps.sync_weights.status === "running" || opBusy === "sync_weights"
                ? "Sincronizando..."
                : "Sincronizar Pesos"}
            </span>
            <span className="font-mono-tabular text-[10px] opacity-75">$0.00</span>
            {syncBadge && <StatusBadge tone={syncBadge.tone}>{syncBadge.text}</StatusBadge>}
          </StudioButton>

          <StudioButton
            variant="primary"
            size="sm"
            disabled={
              killSwitchFrozen ||
              opBusy !== null ||
              studioOps.gpu_smoke_test.status === "running"
            }
            onClick={async () => {
              setOpBusy("gpu_smoke_test");
              try {
                await onRunGpuSmokeTest();
              } finally {
                setOpBusy(null);
              }
            }}
            title="Ejecuta gpu_preflight_smoke_test (8f 320x240) en RTX-PRO-6000 verificando los 5 motores reales (~10s / ~$0.01)"
          >
            <span>
              {studioOps.gpu_smoke_test.status === "running" || opBusy === "gpu_smoke_test"
                ? "Probando GPU..."
                : "Test GPU Real"}
            </span>
            <span className="font-mono-tabular text-[10px] opacity-85">~$0.01</span>
            {smokeBadge && <StatusBadge tone={smokeBadge.tone}>{smokeBadge.text}</StatusBadge>}
          </StudioButton>

          <StudioButton
            variant="secondary"
            size="sm"
            disabled={opBusy !== null || logs.length === 0}
            onClick={async () => {
              setOpBusy("logs");
              try {
                await onClearLogs();
              } finally {
                setOpBusy(null);
              }
            }}
          >
            Limpiar consola
          </StudioButton>

          <StudioButton
            variant="secondary"
            size="sm"
            disabled={opBusy !== null}
            onClick={async () => {
              setOpBusy("cache");
              try {
                await onClearViewerCache();
              } finally {
                setOpBusy(null);
              }
            }}
          >
            Limpiar caché A/B
          </StudioButton>

          {!confirmClearFinished ? (
            <StudioButton
              variant="secondary"
              size="sm"
              disabled={opBusy !== null || !hasClearableBatches}
              onClick={() => setConfirmClearFinished(true)}
              title="Limpia lotes inactivos y colgados sin contenedores vivos en Modal"
            >
              Limpiar cola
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
                ¿Limpiar cola?
              </span>
              <StudioButton
                variant="primary"
                size="xs"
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
                className="h-6 px-2.5 text-[10px]"
              >
                Sí
              </StudioButton>
              <StudioButton
                variant="secondary"
                size="xs"
                onClick={() => setConfirmClearFinished(false)}
                className="h-6 px-2 text-[10px]"
              >
                No
              </StudioButton>
            </div>
          )}
        </div>
      </div>

      {/* 1. Full-Width Multi-Cloud Neural Brain Topology Strip (~250-260px) */}
      <MultiCloudBrainGraph
        slots={slots}
        batches={batches}
        logs={logs}
        cloudProviders={cloudProviders}
        killSwitchFrozen={killSwitchFrozen}
        onFilterLogs={setActiveTag}
        onGoToLibrary={onGoToLibrary}
        onGoToQA={onGoToQA}
        onOpenVaultProviders={onOpenVaultProviders}
        onOpenVaultS3={onOpenVaultS3}
        onRefreshCloudStatus={onRefreshCloudStatus}
      />

      {/* 2. 10 GPU Slots Matrix + 5-Engine Diagnostics */}
      <GpuSlotsMatrix
        slots={slots}
        killSwitchFrozen={killSwitchFrozen}
        studioOps={studioOps}
      />

      {/* 3. Batch Progress & Filterable Telemetry Console */}
      <div className="exec-stagger-3 grid gap-4 lg:grid-cols-12">
        <BatchProgressList
          batches={batches}
          logs={logs}
          nowMs={nowMs}
          killSwitchFrozen={killSwitchFrozen}
          onResumeBatch={onResumeBatch}
          onRetryBatch={onRetryBatch}
          onDeleteBatch={onDeleteBatch}
          onRevealPath={onRevealPath}
          onOpenQA={onOpenQA}
        />
        <TelemetryConsole
          logs={logs}
          activeBatch={activeBatch}
          activeTag={activeTag}
          onChangeTag={setActiveTag}
        />
      </div>
    </div>
  );
}
