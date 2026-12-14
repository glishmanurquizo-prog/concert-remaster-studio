import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { LibraryPanel } from "./components/library/LibraryPanel";
import { QAViewerPanel } from "./components/qa/QAViewerPanel";
import { RecipePanel } from "./components/recipe/RecipePanel";
import { KillSwitchModal } from "./components/modals/KillSwitchModal";
import {
  VaultModal,
  type CredentialGroup,
  type VaultMainTab,
} from "./components/modals/VaultModal";
import { MonitorPanel } from "./components/monitor/MonitorPanel";
import { Sidebar, type StudioSection } from "./components/shell/Sidebar";
import { ToastStack, type ToastItem } from "./components/shell/ToastStack";
import { TopBar } from "./components/shell/TopBar";
import { CommandPalette, type CommandAction } from "./components/ui/CommandPalette";
import { useStudioShortcuts } from "./hooks/useStudioShortcuts";
import {
  ApiError,
  apiRequest,
  buildWebSocketUrl,
  fetchCloudProviders,
  initSessionToken,
  updateCloudProvider,
  updateVaultCredentials,
} from "./lib/api";
import type {
  AudioProfile,
  BatchDetail,
  BatchEstimateResponse,
  CinemaFinishApiPreset,
  CinemaFinishOverrides,
  CloudProvider,
  CloudProviderState,
  CloudProviderUpdatePayload,
  CloudStatusSnapshot,
  CpuOffloadMode,
  CustomCinemaFinishPreset,
  DriveStageProgress,
  DriveStageResponse,
  HealthStatus,
  IntelligenceLevel,
  KillSwitchReport,
  LogEntry,
  MasteringConfigValues,
  MediaAsset,
  MultiCloudProviderId,
  PremasterJobStatus,
  PremasterMode,
  PresetRecord,
  RoutingMode,
  SavedMasteringConfig,
  StudioEvent,
  StudioOpsMap,
  StudioOpSnapshot,
  TemporalPolicy,
  VaeAccelMode,
  VaeDecoderBackend,
  VaultStatusResponse,
  VsrRoutingMode,
} from "./types/studio";

const THEME_STORAGE_KEY = "crs_studio_theme";

const DEFAULT_STUDIO_OPS: StudioOpsMap = {
  redeploy: { op: "redeploy", status: "idle", message: "" },
  sync_weights: { op: "sync_weights", status: "idle", message: "" },
  gpu_smoke_test: { op: "gpu_smoke_test", status: "idle", message: "" },
};

export function App() {
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    return saved === "light" ? "light" : "dark";
  });

  const [activeSection, setActiveSection] = useState<StudioSection>("library");
  const [qaSongId, setQaSongId] = useState<string | null>(null);
  const [zenMode, setZenMode] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);

  const handleSelectSection = useCallback((section: StudioSection) => {
    if (section !== "qa") {
      setZenMode(false);
    }
    setActiveSection(section);
  }, []);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [cloud, setCloud] = useState<CloudStatusSnapshot | null>(null);
  const [assets, setAssets] = useState<MediaAsset[]>([]);
  const [selectedAssetIds, setSelectedAssetIds] = useState<string[]>([]);
  const [presets, setPresets] = useState<PresetRecord[]>([]);
  const [factoryFinishPresets, setFactoryFinishPresets] = useState<CinemaFinishApiPreset[]>([]);
  const [customFinishPresets, setCustomFinishPresets] = useState<CustomCinemaFinishPreset[]>([]);
  const [masteringConfigs, setMasteringConfigs] = useState<SavedMasteringConfig[]>([]);
  const [batches, setBatches] = useState<BatchDetail[]>([]);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [vaultStatus, setVaultStatus] = useState<VaultStatusResponse | null>(null);
  const [cloudProviders, setCloudProviders] = useState<CloudProviderState[]>([]);
  const [driveStageProgress, setDriveStageProgress] = useState<DriveStageProgress | null>(null);
  const [premasterProgress, setPremasterProgress] = useState<PremasterJobStatus | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const [wsConnected, setWsConnected] = useState(false);
  const [libraryBusy, setLibraryBusy] = useState(false);
  const [killBusy, setKillBusy] = useState(false);
  const [vaultOpen, setVaultOpen] = useState(false);
  const [vaultInitialTab, setVaultInitialTab] = useState<VaultMainTab>("credentials");
  const [vaultInitialGroup, setVaultInitialGroup] = useState<CredentialGroup>("modal");
  const [vaultFocusProvider, setVaultFocusProvider] = useState<MultiCloudProviderId | null>(null);
  const [killModalReport, setKillModalReport] = useState<KillSwitchReport | null>(null);
  const [lastKillReport, setLastKillReport] = useState<KillSwitchReport | null>(null);
  const [killResetError, setKillResetError] = useState("");
  const [studioOps, setStudioOps] = useState<StudioOpsMap>(DEFAULT_STUDIO_OPS);

  const lastSeqRef = useRef<number>(0);

  const pushToast = useCallback((title: string, detail?: string) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { id, title, detail }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4200);
  }, []);

  // Sync HTML .dark class and Electron titleBarOverlay with theme state
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    localStorage.setItem(THEME_STORAGE_KEY, theme);
    window.crsDesktop?.setTheme(theme);
  }, [theme]);

  const handleToggleTheme = useCallback(() => {
    const root = document.documentElement;
    root.classList.add("theme-switching");
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
    window.setTimeout(() => {
      root.classList.remove("theme-switching");
    }, 160);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [h, c, a, p, b, v, fp, ops, mcfgs, cp] = await Promise.all([
        apiRequest<HealthStatus>("/api/health"),
        apiRequest<CloudStatusSnapshot>("/api/cloud/status"),
        apiRequest<MediaAsset[]>("/api/library/assets"),
        apiRequest<PresetRecord[]>("/api/presets"),
        apiRequest<BatchDetail[]>("/api/batches"),
        apiRequest<VaultStatusResponse>("/api/vault/credentials"),
        apiRequest<CinemaFinishApiPreset[]>("/api/cinema-finish/presets"),
        apiRequest<StudioOpsMap>("/api/studio/ops-status").catch(() => null),
        apiRequest<SavedMasteringConfig[]>("/api/mastering-configs").catch(() => []),
        fetchCloudProviders().catch(() => []),
      ]);
      setHealth(h);
      setCloud(c);
      setAssets(a);
      setPresets(p);
      setBatches(b);
      setVaultStatus(v);
      setCloudProviders(Array.isArray(cp) ? cp : []);
      if (ops) {
        setStudioOps((prev) => ({ ...prev, ...ops }));
      }
      setFactoryFinishPresets(fp.filter((item) => !item.is_custom));
      setCustomFinishPresets(
        fp.filter((item): item is CustomCinemaFinishPreset => Boolean(item.is_custom && item.preset_id))
      );
      setMasteringConfigs(Array.isArray(mcfgs) ? mcfgs : []);
    } catch {
      // Backend still starting or unreachable
    }
  }, []);

  const handleSaveCustomFinishPreset = useCallback(
    async (payload: {
      name: string;
      base_preset: string;
      overrides: CinemaFinishOverrides;
      allow_overwrite?: boolean;
    }): Promise<CustomCinemaFinishPreset> => {
      const saved = await apiRequest<CustomCinemaFinishPreset>("/api/cinema-finish/presets", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setCustomFinishPresets((items) => [saved, ...items.filter((item) => item.preset_id !== saved.preset_id)]);
      pushToast(
        "Perfil de Acabado Cine guardado",
        `"${saved.name}" disponible en Visor A/B y Masterización.`
      );
      return saved;
    },
    [pushToast]
  );

  const handleDeleteCustomFinishPreset = useCallback(
    async (presetId: string): Promise<void> => {
      await apiRequest(`/api/cinema-finish/presets/${encodeURIComponent(presetId)}`, {
        method: "DELETE",
      });
      setCustomFinishPresets((items) => items.filter((item) => item.preset_id !== presetId));
      pushToast("Perfil eliminado", "Perfil personalizado removido de SQLite.");
    },
    [pushToast]
  );

  const handleSaveMasteringConfig = useCallback(
    async (payload: {
      name: string;
      config: MasteringConfigValues;
      allow_overwrite?: boolean;
    }): Promise<SavedMasteringConfig> => {
      const saved = await apiRequest<SavedMasteringConfig>("/api/mastering-configs", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setMasteringConfigs((items) => [saved, ...items.filter((item) => item.config_id !== saved.config_id)]);
      pushToast("Configuración guardada", `"${saved.name}" lista en Configuraciones Guardadas.`);
      return saved;
    },
    [pushToast]
  );

  const handleDeleteMasteringConfig = useCallback(
    async (configId: string): Promise<void> => {
      await apiRequest(`/api/mastering-configs/${encodeURIComponent(configId)}`, {
        method: "DELETE",
      });
      setMasteringConfigs((items) => items.filter((item) => item.config_id !== configId));
      pushToast("Configuración eliminada", "Configuración de Masterización eliminada de SQLite.");
    },
    [pushToast]
  );

  // Boot token capture + initial data load
  useEffect(() => {
    initSessionToken();
    refreshAll();
    const timer = window.setInterval(() => {
      apiRequest<HealthStatus>("/api/health").then(setHealth).catch(() => {});
      apiRequest<CloudStatusSnapshot>("/api/cloud/status").then(setCloud).catch(() => {});
    }, 5000);
    return () => window.clearInterval(timer);
  }, [refreshAll]);

  // Persistent WebSocket with last_seq replay
  useEffect(() => {
    let closed = false;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(buildWebSocketUrl(lastSeqRef.current));
      ws.onopen = () => setWsConnected(true);
      ws.onclose = () => {
        setWsConnected(false);
        if (!closed) {
          reconnectTimer = window.setTimeout(connect, 2000);
        }
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data)) as StudioEvent;
          if (typeof msg.seq === "number" && msg.seq > lastSeqRef.current) {
            lastSeqRef.current = msg.seq;
          }
          if (msg.type === "log.line") {
            const p = msg.payload;
            const rawMessage =
              p.message ?? p.detail ?? p.error ?? p.text ?? p.reason ?? "";
            setLogs((prev) => [
              ...prev.slice(-499),
              {
                seq: msg.seq,
                tag: String(p.tag || msg.tag || "SYSTEM"),
                level: String(p.level || "INFO"),
                message: String(rawMessage),
                created_at: msg.created_at,
              },
            ]);
          } else if (msg.type === "batch.progress") {
            const updated = msg.payload as unknown as BatchDetail;
            setBatches((prev) => {
              const idx = prev.findIndex((b) => b.id === updated.id);
              if (idx === -1) return [updated, ...prev];
              const copy = [...prev];
              copy[idx] = updated;
              return copy;
            });
            if (updated.status === "done") {
              apiRequest<CloudStatusSnapshot>("/api/cloud/status").then(setCloud).catch(() => {});
            }
          } else if (msg.type === "gpu.slots") {
            const slots = (msg.payload.slots ?? []) as CloudStatusSnapshot["slots"];
            const liveContainers =
              typeof msg.payload.live_containers === "number"
                ? msg.payload.live_containers
                : undefined;
            setCloud((prev) =>
              prev
                ? {
                    ...prev,
                    slots,
                    live_containers:
                      liveContainers !== undefined ? liveContainers : prev.live_containers,
                  }
                : prev
            );
          } else if (msg.type === "cost.tick") {
            const liveContainers =
              typeof msg.payload.live_containers === "number"
                ? msg.payload.live_containers
                : undefined;
            const spentToday =
              typeof msg.payload.spent_today_usd === "number"
                ? msg.payload.spent_today_usd
                : undefined;
            setCloud((prev) =>
              prev
                ? {
                    ...prev,
                    live_containers:
                      liveContainers !== undefined ? liveContainers : prev.live_containers,
                    spent_today_usd:
                      spentToday !== undefined ? spentToday : prev.spent_today_usd,
                  }
                : prev
            );
          } else if (msg.type === "drive.stage.progress") {
            setDriveStageProgress(msg.payload as unknown as DriveStageProgress);
          } else if (msg.type === "premaster.progress") {
            const pStatus = msg.payload as unknown as PremasterJobStatus;
            setPremasterProgress(pStatus);
            if (pStatus.status === "done") {
              apiRequest<MediaAsset[]>("/api/library/assets").then(setAssets).catch(() => {});
            }
          } else if (msg.type === "console.cleared") {
            setLogs([]);
          } else if (msg.type === "studio.op.status") {
            const snap = msg.payload as unknown as StudioOpSnapshot;
            if (snap && snap.op) {
              setStudioOps((prev) => ({
                ...prev,
                [snap.op]: snap,
              }));
            }
          } else if (msg.type === "killswitch.status") {
            const report = msg.payload as unknown as KillSwitchReport;
            setLastKillReport(report);
            setCloud((prev) =>
              prev
                ? {
                    ...prev,
                    live_containers:
                      report.verified_zero || report.live_containers > 0
                        ? report.live_containers
                        : null,
                    kill_switch_frozen: true,
                  }
                : prev
            );
          }
        } catch {
          // ignore malformed frames
        }
      };
    };

    connect();
    return () => {
      closed = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  const handleTriggerKillSwitch = useCallback(async () => {
    setKillBusy(true);
    setKillResetError("");
    try {
      const report = await apiRequest<KillSwitchReport>("/api/cloud/kill-switch", {
        method: "POST",
      });
      setLastKillReport(report);
      setKillModalReport(report);
      pushToast(
        report.verified_zero ? "Parada Cloud confirmada" : "Alerta en Parada Cloud",
        `live_containers == ${report.live_containers}`
      );
      await refreshAll();
    } finally {
      setKillBusy(false);
    }
  }, [refreshAll, pushToast]);

  const qaReadyCount = batches.reduce(
    (sum, b) => sum + b.songs.filter((s) => Boolean(s.output_mp4_path || s.output_mkv_path)).length,
    0
  );

  // Global shortcuts: Ctrl+K, Ctrl+Shift+K, Alt+1..4, F (QA Zen Mode)
  useStudioShortcuts({
    activeSection,
    killBusy,
    onToggleCommandPalette: () => setCommandPaletteOpen((prev) => !prev),
    onTriggerKillSwitch: () => {
      void handleTriggerKillSwitch();
    },
    onSelectSection: handleSelectSection,
    onToggleZenQA: () => {
      if (qaReadyCount > 0) {
        setZenMode((prev) => !prev);
      }
    },
  });

  const handlePickNative = async (mode: "files" | "folder") => {
    setLibraryBusy(true);
    try {
      const picked = await apiRequest<{ cancelled: boolean; paths: string[] }>(
        "/api/fs/pick",
        {
          method: "POST",
          body: JSON.stringify({ mode }),
        }
      );
      if (!picked.cancelled && picked.paths.length > 0) {
        const scanned = await apiRequest<MediaAsset[]>("/api/library/scan", {
          method: "POST",
          body: JSON.stringify({ paths: picked.paths }),
        });
        setAssets(scanned);
        pushToast("Biblioteca actualizada", `${scanned.length} activos indexados con ffprobe.`);
      }
    } finally {
      setLibraryBusy(false);
    }
  };

  const handleScanManualPaths = async (paths: string[]) => {
    setLibraryBusy(true);
    try {
      const scanned = await apiRequest<MediaAsset[]>("/api/library/scan", {
        method: "POST",
        body: JSON.stringify({ paths }),
      });
      setAssets(scanned);
      pushToast("Escaneo completado", `${scanned.length} activos listos en biblioteca.`);
    } finally {
      setLibraryBusy(false);
    }
  };

  const handleStageDriveFiles = async (remotePaths: string[]): Promise<DriveStageResponse> => {
    setLibraryBusy(true);
    try {
      const result = await apiRequest<DriveStageResponse>("/api/library/drive/stage", {
        method: "POST",
        body: JSON.stringify({ remote_paths: remotePaths }),
      });
      const updatedAssets = await apiRequest<MediaAsset[]>("/api/library/assets");
      setAssets(updatedAssets);
      if (result.staged_assets.length > 0) {
        const newIds = result.staged_assets.map((a) => a.id);
        setSelectedAssetIds((prev) => Array.from(new Set([...prev, ...newIds])));
        pushToast(
          "Staging completado",
          `${result.staged_assets.length} archivo(s) listos en Biblioteca local.`
        );
      }
      return result;
    } finally {
      setLibraryBusy(false);
    }
  };

  const handleProbeCadence = async (assetId: string) => {
    try {
      const res = await apiRequest<{
        asset_id: string;
        plan: { cadence_label: string; ai_readiness: string };
      }>(`/api/library/assets/${encodeURIComponent(assetId)}/probe-cadence`, {
        method: "POST",
        body: JSON.stringify({}),
      });
      await refreshAll();
      pushToast(
        "Diagnóstico forense ADR-04",
        `[${res.plan.ai_readiness}] Cadencia: ${res.plan.cadence_label}`
      );
    } catch (error) {
      pushToast(
        "Error en diagnóstico de cadencia",
        error instanceof ApiError ? error.message : "No se pudo analizar el activo."
      );
    }
  };

  const handleStartPremaster = async (assetId: string, mode: PremasterMode) => {
    try {
      const job = await apiRequest<PremasterJobStatus>(
        `/api/library/assets/${encodeURIComponent(assetId)}/premaster`,
        {
          method: "POST",
          body: JSON.stringify({ mode }),
        }
      );
      setPremasterProgress((prev) => prev?.job_id === job.job_id ? prev : job);
      pushToast(
        "Premaster 10-bit iniciado ($0.00)",
        `${job.filename} · modo ${mode}`
      );
    } catch (error) {
      pushToast(
        "No se pudo iniciar Premaster",
        error instanceof ApiError ? error.message : "Verifica vspipe y ffmpeg locales."
      );
    }
  };

  const handleCancelPremaster = async (jobId: string) => {
    try {
      const job = await apiRequest<PremasterJobStatus>(
        `/api/library/premaster/jobs/${encodeURIComponent(jobId)}/cancel`,
        { method: "POST" }
      );
      setPremasterProgress((prev) => prev?.job_id === jobId && prev.status !== "running" ? prev : job);
    } catch (error) {
      pushToast("No se pudo cancelar el premaster", error instanceof ApiError ? error.message : "Error local.");
    }
  };

  const handleDeleteAsset = async (id: string) => {
    try {
      await apiRequest(`/api/library/songs/${encodeURIComponent(id)}`, {
        method: "DELETE",
      });
      setAssets((prev) => prev.filter((a) => a.id !== id));
      setSelectedAssetIds((prev) => prev.filter((x) => x !== id));
      pushToast("Registro quitado", "Canción removida de la biblioteca (archivo intacto en disco).");
    } catch (error) {
      pushToast(
        "No se pudo quitar",
        error instanceof ApiError ? error.message : "Activo protegido por lote activo."
      );
    }
  };

  const handleRescanLibrary = async () => {
    const paths = Array.from(
      new Set(
        assets
          .map((a) => a.staged_local_path || a.file_path)
          .filter((p): p is string => Boolean(p && p.trim()))
      )
    );
    if (paths.length === 0) {
      await refreshAll();
      pushToast("Biblioteca sincronizada", "Sin rutas locales para re-escanear.");
      return;
    }
    setLibraryBusy(true);
    try {
      const scanned = await apiRequest<MediaAsset[]>("/api/library/scan", {
        method: "POST",
        body: JSON.stringify({ paths }),
      });
      setAssets(scanned);
      pushToast("Biblioteca re-escaneada", `${scanned.length} activos verificados con ffprobe.`);
    } finally {
      setLibraryBusy(false);
    }
  };

  const handleClearLibrary = async () => {
    setLibraryBusy(true);
    try {
      const res = await apiRequest<{
        cleared: boolean;
        deleted_assets: number;
      }>("/api/library/clear", { method: "POST" });
      await refreshAll();
      setSelectedAssetIds([]);
      pushToast(
        "Biblioteca depurada",
        `${res.deleted_assets} registro(s) removidos de SQLite.`
      );
    } catch (error) {
      pushToast(
        "Error limpiando biblioteca",
        error instanceof ApiError ? error.message : "Operación interrumpida."
      );
    } finally {
      setLibraryBusy(false);
    }
  };

  const handleDeleteBatch = async (batchId: string, force = false) => {
    try {
      const qs = force ? "?force=true" : "";
      await apiRequest(`/api/batches/${encodeURIComponent(batchId)}${qs}`, {
        method: "DELETE",
      });
      await refreshAll();
      pushToast(
        force ? "Lote cancelado y eliminado" : "Lote eliminado",
        `Lote ${batchId} removido de la cola SQLite (videos intactos en disco).`
      );
    } catch (error) {
      pushToast(
        "Lote protegido",
        error instanceof ApiError ? error.message : "No se pudo eliminar el lote."
      );
    }
  };

  const handleClearStuckBatches = async () => {
    try {
      const res = await apiRequest<{
        cleared: boolean;
        cleared_stuck_batches: string[];
        deleted_inactive_batches: number;
        kept_live_batches: string[];
      }>("/api/batches/clear-stuck", { method: "POST" });
      await refreshAll();
      const total = res.cleared_stuck_batches.length + res.deleted_inactive_batches;
      pushToast(
        "Cola depurada",
        `${total} lote(s) eliminados (${res.kept_live_batches.length} activos con GPU viva protegidos).`
      );
    } catch (error) {
      pushToast(
        "Error limpiando cola",
        error instanceof ApiError ? error.message : "No se pudo depurar la cola."
      );
    }
  };

  const handleClearBatchHistory = async () => {
    try {
      const res = await apiRequest<{
        cleared: boolean;
        deleted_batches: number;
      }>("/api/batches/clear-history", { method: "POST" });
      await refreshAll();
      pushToast(
        "Historial de cola purgado",
        `${res.deleted_batches} lote(s) eliminados.`
      );
    } catch (error) {
      pushToast(
        "Error limpiando historial",
        error instanceof ApiError ? error.message : "No se pudo purgar el historial."
      );
    }
  };

  const handleClearMonitorLogs = async () => {
    try {
      const res = await apiRequest<{ cleared: boolean; deleted_events: number }>(
        "/api/monitor/logs/clear",
        { method: "POST" }
      );
      setLogs([]);
      pushToast("Consola limpiada", `${res.deleted_events} evento(s) históricos purgados.`);
    } catch (error) {
      pushToast(
        "Error limpiando consola",
        error instanceof ApiError ? error.message : "No se pudieron limpiar los logs."
      );
    }
  };

  const handleClearViewerCache = async (songId?: string) => {
    try {
      const qs = songId ? `?song_id=${encodeURIComponent(songId)}` : "";
      const res = await apiRequest<{
        cleared: boolean;
        removed_entries?: { total?: number };
      }>(`/api/viewer/cache/clear${qs}`, { method: "POST" });
      pushToast(
        "Caché A/B purgada",
        `${res.removed_entries?.total ?? 0} entrada(s) WebP/RGB removidas de RAM.`
      );
    } catch (error) {
      pushToast(
        "Error purgando caché A/B",
        error instanceof ApiError ? error.message : "No se pudo purgar la caché."
      );
    }
  };

  const handleRefreshCloudStatus = async () => {
    try {
      const status = await apiRequest<CloudStatusSnapshot>("/api/cloud/status?live=true");
      setCloud(status);
      pushToast(
        "Estado Cloud sincronizado",
        `Contenedores vivos: ${status.live_containers ?? "N/A"} · ${status.app_name}`
      );
    } catch (error) {
      pushToast(
        "Error refrescando Cloud",
        error instanceof ApiError ? error.message : "No se pudo consultar Modal."
      );
    }
  };

  const handleRedeployModal = async () => {
    try {
      const snap = await apiRequest<StudioOpSnapshot>("/api/studio/redeploy-modal", {
        method: "POST",
      });
      setStudioOps((prev) => ({ ...prev, redeploy: snap }));
      pushToast(
        "Redespliegue Modal iniciado",
        "Progreso en vivo transmitido a la Consola de Telemetría."
      );
    } catch (error) {
      pushToast(
        "Error redesplegando Modal",
        error instanceof ApiError ? error.message : "No se pudo redesplegar Modal."
      );
    }
  };

  const handleSyncWeights = async () => {
    try {
      const snap = await apiRequest<StudioOpSnapshot>("/api/studio/sync-weights", {
        method: "POST",
      });
      setStudioOps((prev) => ({ ...prev, sync_weights: snap }));
      pushToast(
        "Sincronización de pesos iniciada ($0.00)",
        "Verificando SeedVR2, SPAN 2x, 3D y RIFE v4.25 en /cache."
      );
    } catch (error) {
      pushToast(
        "Error sincronizando pesos",
        error instanceof ApiError ? error.message : "No se pudo iniciar stage0_sync_weights."
      );
    }
  };

  const handleRunGpuSmokeTest = async () => {
    try {
      const snap = await apiRequest<StudioOpSnapshot>("/api/studio/gpu-smoke-test", {
        method: "POST",
      });
      setStudioOps((prev) => ({ ...prev, gpu_smoke_test: snap }));
      pushToast(
        "Test GPU Real iniciado (~$0.01)",
        "Certificando 5 motores en RTX-PRO-6000 (8f 320x240)..."
      );
    } catch (error) {
      pushToast(
        "Error iniciando Test GPU Real",
        error instanceof ApiError ? error.message : "No se pudo lanzar gpu_preflight_smoke_test."
      );
    }
  };

  const handleDeleteQAEntry = async (songId: string) => {
    try {
      await apiRequest(`/api/qa/${encodeURIComponent(songId)}`, { method: "DELETE" });
      await refreshAll();
      if (qaSongId === songId) {
        setQaSongId(null);
      }
      pushToast("Entrada QA despejada", "Registro QA removido sin borrar archivos de video.");
    } catch (error) {
      pushToast(
        "No se pudo quitar de QA",
        error instanceof ApiError ? error.message : "Operación bloqueada."
      );
    }
  };

  const handleEstimate = useCallback(
    async (payload: {
      asset_ids: string[];
      preset_id: string;
      temporal_policy: TemporalPolicy;
      enable_rife_vfi: boolean;
      max_usd_cap: number;
      cinema_finish_preset: string;
      cinema_finish_overrides?: CinemaFinishOverrides;
      intelligence_level?: IntelligenceLevel;
      audio_profile?: AudioProfile;
      vsr_routing_mode?: VsrRoutingMode;
      vae_accel_mode?: VaeAccelMode;
      cloud_provider?: CloudProvider;
      routing_mode?: RoutingMode;
      cpu_offload_mode?: CpuOffloadMode;
      vae_decoder_backend?: VaeDecoderBackend;
    }) => {
      return apiRequest<BatchEstimateResponse>("/api/batches/estimate", {
        method: "POST",
        body: JSON.stringify(payload),
      });
    },
    []
  );

  const handleLaunchBatch = async (payload: {
    name: string;
    asset_ids: string[];
    preset_id: string;
    temporal_policy: TemporalPolicy;
    enable_rife_vfi: boolean;
    max_usd_cap: number;
    budget_override_ack: boolean;
    dispatch_cloud: boolean;
    canary_start_sec: number;
    cinema_finish_preset: string;
    cinema_finish_overrides?: CinemaFinishOverrides;
    intelligence_level?: IntelligenceLevel;
    audio_profile?: AudioProfile;
    vsr_routing_mode?: VsrRoutingMode;
    vae_accel_mode?: VaeAccelMode;
    cloud_provider?: CloudProvider;
    routing_mode?: RoutingMode;
    cpu_offload_mode?: CpuOffloadMode;
    vae_decoder_backend?: VaeDecoderBackend;
  }) => {
    const created = await apiRequest<BatchDetail>("/api/batches", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    await refreshAll();
    pushToast("Lote enviado", `${created.name} (${created.id}) en seguimiento.`);
    setActiveSection("monitor");
  };

  const handleAudioOnlyRemux = async (payload: {
    asset_ids: string[];
    audio_profile: AudioProfile;
    name: string;
  }) => {
    const res = await apiRequest<{
      batch: BatchDetail;
      audio_sync_results: Array<{ offset_ms: number; drift_ms: number; status: string }>;
      cost_usd: number;
    }>("/api/batches/audio-only-remux", {
      method: "POST",
      body: JSON.stringify({
        asset_ids: payload.asset_ids,
        audio_profile: payload.audio_profile,
        deliverables: ["mkv_flac", "mp4_aac"],
        name: payload.name,
      }),
    });
    await refreshAll();
    const first = res.audio_sync_results[0];
    const syncInfo = first
      ? `GCC-PHAT ${first.offset_ms >= 0 ? "+" : ""}${first.offset_ms.toFixed(2)} ms (${first.status})`
      : "Completado";
    pushToast(
      "Solo Audio + Remux ($0.00)",
      `${res.batch.name} · ${syncInfo}`
    );
  };

  const handleResumeBatch = async (batchId: string) => {
    await apiRequest(`/api/batches/${encodeURIComponent(batchId)}/resume`, {
      method: "POST",
    });
    await refreshAll();
    pushToast("Reconciliación completada", `Lote ${batchId} sincronizado con Modal.`);
  };

  const handleRetryBatch = async (batchId: string) => {
    await apiRequest(`/api/batches/${encodeURIComponent(batchId)}/retry`, {
      method: "POST",
    });
    await refreshAll();
    pushToast(
      "Lote relanzado",
      `Reintentando ${batchId} reutilizando SSD local y Volume v2.`
    );
  };

  const handleRevealPath = async (localPath: string) => {
    try {
      await apiRequest("/api/fs/reveal", {
        method: "POST",
        body: JSON.stringify({ path: localPath }),
      });
    } catch (error) {
      pushToast(
        "No se pudo abrir carpeta",
        error instanceof ApiError ? error.message : "Ruta inaccesible."
      );
    }
  };

  const handleResetKillSwitch = async () => {
    setKillResetError("");
    try {
      await apiRequest("/api/cloud/kill-switch/reset", { method: "POST" });
      setKillModalReport(null);
      setLastKillReport(null);
      await refreshAll();
      pushToast("Cola descongelada", "Lista para nuevos despachos en Modal.");
    } catch (error) {
      setKillResetError(
        error instanceof ApiError ? error.message : "No se pudo descongelar la cola."
      );
    }
  };

  const openVault = useCallback(
    (tab: VaultMainTab = "credentials", group: CredentialGroup = "modal", focus?: MultiCloudProviderId) => {
      setVaultInitialTab(tab);
      setVaultInitialGroup(group);
      setVaultFocusProvider(focus ?? null);
      setVaultOpen(true);
    },
    []
  );

  const isElectron = Boolean(window.crsDesktop?.isElectron);
  const isFrozen = Boolean(cloud?.kill_switch_frozen || health?.kill_switch_frozen);
  const hasActiveBatch = batches.some((b) => b.status === "running" || b.status === "queued");
  const isZenActive = activeSection === "qa" && zenMode;

  const commandActions = useMemo<CommandAction[]>(
    () => [
      {
        id: "nav-library",
        title: "Ir a Biblioteca",
        subtitle: "Ingesta local, Google Drive y premaster 10-bit",
        category: "Navegación",
        shortcut: "Alt+1",
        keywords: ["library", "ingesta", "dvd", "drive"],
        onExecute: () => setActiveSection("library"),
      },
      {
        id: "nav-mastering",
        title: "Ir a Masterización",
        subtitle: "Receta SeedVR2, Acabado Cine, audio y presupuesto",
        category: "Navegación",
        shortcut: "Alt+2",
        keywords: ["receta", "mastering", "preset", "audio"],
        onExecute: () => setActiveSection("mastering"),
      },
      {
        id: "nav-monitor",
        title: "Ir a Monitor en Vivo",
        subtitle: "Cerebro Multi-Cloud, cuadrícula GPU y consola de telemetría",
        category: "Navegación",
        shortcut: "Alt+3",
        keywords: ["monitor", "gpu", "cerebro", "telemetria", "logs"],
        onExecute: () => setActiveSection("monitor"),
      },
      {
        id: "nav-qa",
        title: "Ir a QA y Visor A/B",
        subtitle: "Inspección cuadro a cuadro, auditoría de cortes y subtítulos",
        category: "Navegación",
        shortcut: "Alt+4",
        keywords: ["qa", "visor", "ab", "mpv", "srt"],
        onExecute: () => handleSelectSection("qa"),
      },
      {
        id: "qa-zen",
        title: zenMode ? "Salir de Modo Zen (Visor A/B)" : "Activar Modo Zen en Visor A/B",
        subtitle: "Expande el lienzo 10-bit al 100% ocultando barras laterales",
        category: "Navegación",
        shortcut: "F",
        keywords: ["zen", "pantalla", "completa", "visor", "qa"],
        disabled: qaReadyCount === 0,
        onExecute: () => {
          setActiveSection("qa");
          setZenMode((prev) => !prev);
        },
      },
      {
        id: "vault-credentials",
        title: "Abrir Bóveda DPAPI (Credenciales)",
        subtitle: "Modal, Lightning AI, Cerebrium, UpCloud S3, Daytona y Deepgram",
        category: "Cloud y FinOps",
        keywords: ["vault", "boveda", "tokens", "secretos", "s3"],
        onExecute: () => openVault("credentials", "modal"),
      },
      {
        id: "vault-providers",
        title: "Abrir Saldos y Vencimientos Multi-Cloud",
        subtitle: "Créditos disponibles, topes duros y fechas de expiración",
        category: "Cloud y FinOps",
        keywords: ["saldos", "finops", "creditos", "vencimientos", "tope"],
        onExecute: () => openVault("providers"),
      },
      {
        id: "op-refresh-cloud",
        title: "Refrescar estado Cloud",
        subtitle: "Consultar contenedores activos y sincronizar estado local",
        category: "Operaciones",
        keywords: ["sync", "refresh", "modal", "contenedores"],
        onExecute: () => {
          void handleRefreshCloudStatus();
          void refreshAll();
        },
      },
      {
        id: "op-sync-weights",
        title: "Sincronizar Pesos Cloud ($0.00)",
        subtitle: "Verificar SeedVR2, SPAN 2x, 3D y RIFE v4.25 en /cache",
        category: "Operaciones",
        keywords: ["pesos", "weights", "stage0", "cache"],
        disabled: isFrozen || studioOps.sync_weights.status === "running",
        onExecute: () => {
          setActiveSection("monitor");
          void handleSyncWeights();
        },
      },
      {
        id: "op-gpu-smoke",
        title: "Ejecutar Test GPU Real (~$0.01)",
        subtitle: "Certificar los 5 motores reales en RTX-PRO-6000 (10s)",
        category: "Operaciones",
        keywords: ["smoke", "test", "gpu", "preflight", "blackwell"],
        disabled: isFrozen || studioOps.gpu_smoke_test.status === "running",
        onExecute: () => {
          setActiveSection("monitor");
          void handleRunGpuSmokeTest();
        },
      },
      {
        id: "sys-theme",
        title: theme === "dark" ? "Cambiar a Modo Claro Ejecutivo" : "Cambiar a Modo Oscuro",
        subtitle: "Transición limpia de 150ms",
        category: "Sistema",
        keywords: ["tema", "theme", "claro", "oscuro", "dark", "light"],
        onExecute: handleToggleTheme,
      },
      {
        id: "sys-killswitch",
        title: "Parada Cloud de Emergencia (Kill-Switch)",
        subtitle: "Congelar cola y verificar live_containers === 0 en 4 etapas",
        category: "Sistema",
        shortcut: "Ctrl+Shift+K",
        tone: "critical",
        keywords: ["kill", "parada", "emergencia", "detener", "congelar"],
        disabled: killBusy,
        onExecute: () => {
          void handleTriggerKillSwitch();
        },
      },
    ],
    [
      handleSelectSection,
      isFrozen,
      killBusy,
      openVault,
      qaReadyCount,
      refreshAll,
      studioOps.gpu_smoke_test.status,
      studioOps.sync_weights.status,
      theme,
      zenMode,
      handleToggleTheme,
      handleTriggerKillSwitch,
    ]
  );

  return (
    <div className="relative h-screen w-screen overflow-hidden">
      {/* 4 Ambient Cool Radial Orbs (Zero blur filter) */}
      <div className="ambient-backdrop" aria-hidden="true">
        <div className="ambient-orb ambient-orb-1" />
        <div className="ambient-orb ambient-orb-2" />
        <div className="ambient-orb ambient-orb-3" />
        <div className="ambient-orb ambient-orb-4" />
      </div>

      {/* Native Post-Production Cabin Shell: Integrated Full-Bleed TitleBar + Docked Rail + Workspace */}
      <div className="relative z-10 flex h-screen w-screen flex-col overflow-hidden">
        {!isZenActive && (
          <TopBar
            health={health}
            cloud={cloud}
            cloudProviders={cloudProviders}
            wsConnected={wsConnected}
            killBusy={killBusy}
            theme={theme}
            isElectron={isElectron}
            lastKillReport={lastKillReport}
            onToggleTheme={handleToggleTheme}
            onToggleMobileNav={() => setMobileNavOpen((prev) => !prev)}
            onOpenCommandPalette={() => setCommandPaletteOpen(true)}
            onOpenVault={() => openVault("credentials", "modal")}
            onOpenVaultProviders={() => openVault("providers")}
            onTriggerKillSwitch={handleTriggerKillSwitch}
          />
        )}

        <div className="flex min-h-0 flex-1 overflow-hidden">
          {!isZenActive && (
            <Sidebar
              activeSection={activeSection}
              assetCount={assets.length}
              selectedCount={selectedAssetIds.length}
              hasActiveBatch={hasActiveBatch}
              qaReadyCount={qaReadyCount}
              cloudProviders={cloudProviders}
              killSwitchFrozen={isFrozen}
              mobileOpen={mobileNavOpen}
              onSelectSection={handleSelectSection}
              onCloseMobile={() => setMobileNavOpen(false)}
            />
          )}

          <main
            className={
              isZenActive
                ? "min-h-0 min-w-0 flex-1 overflow-hidden"
                : "min-h-0 min-w-0 flex-1 overflow-y-auto px-5 pt-4 pb-8"
            }
          >
            <div className={isZenActive ? "h-full w-full" : "mx-auto w-full max-w-[1840px]"}>
            {activeSection === "library" && (
              <LibraryPanel
                key="section-library"
                assets={assets}
                selectedIds={selectedAssetIds}
                busy={libraryBusy}
                driveStageProgress={driveStageProgress}
                premasterProgress={premasterProgress}
                onPickNative={handlePickNative}
                onScanManualPaths={handleScanManualPaths}
                onStageDriveFiles={handleStageDriveFiles}
                onToggleSelect={(id) =>
                  setSelectedAssetIds((prev) =>
                    prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
                  )
                }
                onSelectAll={setSelectedAssetIds}
                onDeleteAsset={handleDeleteAsset}
                onRescanLibrary={handleRescanLibrary}
                onClearLibrary={handleClearLibrary}
                onProbeCadence={handleProbeCadence}
                onStartPremaster={handleStartPremaster}
                onCancelPremaster={handleCancelPremaster}
                onContinueToMastering={() => setActiveSection("mastering")}
              />
            )}

            {activeSection === "mastering" && (
              <RecipePanel
                key="section-mastering"
                presets={presets}
                customFinishPresets={customFinishPresets}
                masteringConfigs={masteringConfigs}
                assets={assets}
                batches={batches}
                selectedAssetIds={selectedAssetIds}
                killSwitchFrozen={isFrozen}
                onEstimate={handleEstimate}
                onLaunchBatch={handleLaunchBatch}
                onAudioOnlyRemux={handleAudioOnlyRemux}
                onDeleteBatch={handleDeleteBatch}
                onClearBatchHistory={handleClearBatchHistory}
                onDeleteCustomFinishPreset={handleDeleteCustomFinishPreset}
                onSaveCustomFinishPreset={handleSaveCustomFinishPreset}
                onSaveMasteringConfig={handleSaveMasteringConfig}
                onDeleteMasteringConfig={handleDeleteMasteringConfig}
                onGoToLibrary={() => setActiveSection("library")}
              />
            )}

            {activeSection === "monitor" && (
              <MonitorPanel
                key="section-monitor"
                slots={cloud?.slots ?? []}
                batches={batches}
                logs={logs}
                cloudProviders={cloudProviders}
                liveContainers={cloud?.live_containers ?? null}
                killSwitchFrozen={isFrozen}
                studioOps={studioOps}
                onOpenVaultProviders={(focusProvider) =>
                  openVault("providers", "modal", focusProvider)
                }
                onOpenVaultS3={() => openVault("credentials", "upcloud_s3")}
                onGoToLibrary={() => setActiveSection("library")}
                onResumeBatch={handleResumeBatch}
                onRetryBatch={handleRetryBatch}
                onDeleteBatch={handleDeleteBatch}
                onClearStuckBatches={handleClearStuckBatches}
                onClearLogs={handleClearMonitorLogs}
                onClearViewerCache={() => handleClearViewerCache()}
                onRefreshCloudStatus={handleRefreshCloudStatus}
                onRedeployModal={handleRedeployModal}
                onSyncWeights={handleSyncWeights}
                onRunGpuSmokeTest={handleRunGpuSmokeTest}
                onRevealPath={handleRevealPath}
                onOpenQA={(songId) => {
                  setQaSongId(songId);
                  setActiveSection("qa");
                }}
                onGoToQA={() => setActiveSection("qa")}
              />
            )}

            {activeSection === "qa" && (
              <QAViewerPanel
                key="section-qa"
                batches={batches}
                initialSongId={qaSongId}
                factoryFinishPresets={factoryFinishPresets}
                customFinishPresets={customFinishPresets}
                zenMode={isZenActive}
                onToggleZenMode={() => setZenMode((prev) => !prev)}
                onExitZenMode={() => setZenMode(false)}
                onSaveCustomFinishPreset={handleSaveCustomFinishPreset}
                onDeleteCustomFinishPreset={handleDeleteCustomFinishPreset}
                onDeleteQAEntry={handleDeleteQAEntry}
                onRevealPath={handleRevealPath}
                onGoToMonitor={() => handleSelectSection("monitor")}
                onGoToMastering={() => handleSelectSection("mastering")}
              />
            )}
            </div>
          </main>
        </div>
      </div>

      {/* Command Palette (Ctrl+K, instant 0ms) */}
      <CommandPalette
        open={commandPaletteOpen}
        actions={commandActions}
        onClose={() => setCommandPaletteOpen(false)}
      />

      {/* Modals & Toasts */}
      <VaultModal
        open={vaultOpen}
        initialTab={vaultInitialTab}
        initialGroup={vaultInitialGroup}
        focusProvider={vaultFocusProvider}
        status={vaultStatus}
        providers={cloudProviders}
        onClose={() => setVaultOpen(false)}
        onSave={async (updates) => {
          const updated = await updateVaultCredentials(
            updates as Record<string, string | null | undefined>
          );
          setVaultStatus(updated);
          await refreshAll();
          pushToast("Bóveda actualizada", "Credenciales cifradas con DPAPI + Fernet.");
        }}
        onSaveProvider={async (
          providerId: MultiCloudProviderId,
          payload: CloudProviderUpdatePayload
        ) => {
          const updated = await updateCloudProvider(providerId, payload);
          setCloudProviders((prev) =>
            prev.map((item) =>
              item.provider_id === updated.provider_id ? updated : item
            )
          );
          pushToast(
            "Proveedor actualizado",
            `${providerId.toUpperCase()} guardado en SQLite FinOps.`
          );
          return updated;
        }}
        onTestModal={async (payload) =>
          apiRequest<{ ok: boolean; source: string; detail: string }>(
            "/api/vault/test-modal",
            {
              method: "POST",
              body: JSON.stringify(payload),
            }
          )
        }
      />

      <KillSwitchModal
        resetError={killResetError}
        report={killModalReport}
        killSwitchFrozen={isFrozen}
        onClose={() => setKillModalReport(null)}
        onResetQueue={handleResetKillSwitch}
      />

      <ToastStack
        toasts={toasts}
        onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))}
      />
    </div>
  );
}
