import { useCallback, useEffect, useRef, useState } from "react";
import { KillSwitchModal } from "./components/KillSwitchModal";
import { LibraryPanel } from "./components/LibraryPanel";
import { MonitorPanel } from "./components/MonitorPanel";
import { QAViewerPanel } from "./components/QAViewerPanel";
import { RecipePanel } from "./components/RecipePanel";
import { Sidebar, type StudioSection } from "./components/Sidebar";
import { ToastStack, type ToastItem } from "./components/ToastStack";
import { TopBar } from "./components/TopBar";
import { VaultModal } from "./components/VaultModal";
import { ApiError, apiRequest, buildWebSocketUrl, initSessionToken } from "./lib/api";
import type {
  AudioProfile,
  BatchDetail,
  BatchEstimateResponse,
  CinemaFinishApiPreset,
  CinemaFinishOverrides,
  CinemaFinishPresetName,
  CloudProvider,
  CloudStatusSnapshot,
  CustomCinemaFinishPreset,
  DriveStageProgress,
  DriveStageResponse,
  HealthStatus,
  IntelligenceLevel,
  KillSwitchReport,
  LogEntry,
  MediaAsset,
  PremasterJobStatus,
  PremasterMode,
  PresetRecord,
  StudioEvent,
  TemporalPolicy,
  VaeAccelMode,
  VaeDecoderBackend,
  VaultStatusResponse,
  VsrRoutingMode,
} from "./types/studio";

const THEME_STORAGE_KEY = "crs_studio_theme";

export function App() {
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    return saved === "light" ? "light" : "dark";
  });
  const [themeTransitioning, setThemeTransitioning] = useState(false);

  const [activeSection, setActiveSection] = useState<StudioSection>("library");
  const [qaSongId, setQaSongId] = useState<string | null>(null);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [cloud, setCloud] = useState<CloudStatusSnapshot | null>(null);
  const [assets, setAssets] = useState<MediaAsset[]>([]);
  const [selectedAssetIds, setSelectedAssetIds] = useState<string[]>([]);
  const [presets, setPresets] = useState<PresetRecord[]>([]);
  const [factoryFinishPresets, setFactoryFinishPresets] = useState<CinemaFinishApiPreset[]>([]);
  const [customFinishPresets, setCustomFinishPresets] = useState<CustomCinemaFinishPreset[]>([]);
  const [batches, setBatches] = useState<BatchDetail[]>([]);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [vaultStatus, setVaultStatus] = useState<VaultStatusResponse | null>(null);
  const [driveStageProgress, setDriveStageProgress] = useState<DriveStageProgress | null>(null);
  const [premasterProgress, setPremasterProgress] = useState<PremasterJobStatus | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const [wsConnected, setWsConnected] = useState(false);
  const [libraryBusy, setLibraryBusy] = useState(false);
  const [killBusy, setKillBusy] = useState(false);
  const [vaultOpen, setVaultOpen] = useState(false);
  const [killModalReport, setKillModalReport] = useState<KillSwitchReport | null>(null);
  const [lastKillReport, setLastKillReport] = useState<KillSwitchReport | null>(null);
  const [killResetError, setKillResetError] = useState("");

  const lastSeqRef = useRef<number>(0);

  const pushToast = useCallback((title: string, detail?: string) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { id, title, detail }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4200);
  }, []);

  // Sync HTML .dark class with theme state
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    localStorage.setItem(THEME_STORAGE_KEY, theme);
  }, [theme]);

  const handleToggleTheme = useCallback(() => {
    setThemeTransitioning(true);
    window.setTimeout(() => {
      setTheme((prev) => (prev === "dark" ? "light" : "dark"));
    }, 150);
    window.setTimeout(() => {
      setThemeTransitioning(false);
    }, 360);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [h, c, a, p, b, v, fp] = await Promise.all([
        apiRequest<HealthStatus>("/api/health"),
        apiRequest<CloudStatusSnapshot>("/api/cloud/status"),
        apiRequest<MediaAsset[]>("/api/library/assets"),
        apiRequest<PresetRecord[]>("/api/presets"),
        apiRequest<BatchDetail[]>("/api/batches"),
        apiRequest<VaultStatusResponse>("/api/vault/credentials"),
        apiRequest<CinemaFinishApiPreset[]>("/api/cinema-finish/presets"),
      ]);
      setHealth(h);
      setCloud(c);
      setAssets(a);
      setPresets(p);
      setBatches(b);
      setVaultStatus(v);
      setFactoryFinishPresets(fp.filter((item) => !item.is_custom));
      setCustomFinishPresets(
        fp.filter((item): item is CustomCinemaFinishPreset => Boolean(item.is_custom && item.preset_id))
      );
    } catch {
      // Backend still starting or unreachable
    }
  }, []);

  const handleSaveCustomFinishPreset = useCallback(
    async (payload: {
      name: string;
      base_preset: CinemaFinishPresetName;
      overrides: CinemaFinishOverrides;
    }): Promise<CustomCinemaFinishPreset> => {
      const saved = await apiRequest<CustomCinemaFinishPreset>("/api/cinema-finish/presets", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setCustomFinishPresets((items) => [saved, ...items.filter((item) => item.preset_id !== saved.preset_id)]);
      pushToast(
        "Perfil de Acabado Cine guardado",
        `"${saved.name}" disponible en Visor A/B y Masterizacion.`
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
            setLogs((prev) => [
              ...prev.slice(-499),
              {
                seq: msg.seq,
                tag: String(p.tag || msg.tag || "SYSTEM"),
                level: String(p.level || "INFO"),
                message: String(p.message || ""),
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

  // Global Kill-Switch hotkey: Ctrl+Shift+K
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (!killBusy) {
          void handleTriggerKillSwitch();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [killBusy, handleTriggerKillSwitch]);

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
        "Diagnostico forense ADR-04",
        `[${res.plan.ai_readiness}] Cadencia: ${res.plan.cadence_label}`
      );
    } catch (error) {
      pushToast(
        "Error en diagnostico de cadencia",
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
      pushToast("Registro quitado", "Cancion removida de la biblioteca (archivo intacto en disco).");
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
        error instanceof ApiError ? error.message : "Operacion interrumpida."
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
      pushToast("Consola limpiada", `${res.deleted_events} evento(s) historicos purgados.`);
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
        "Cache A/B purgada",
        `${res.removed_entries?.total ?? 0} entrada(s) WebP/RGB removidas de RAM.`
      );
    } catch (error) {
      pushToast(
        "Error purgando cache A/B",
        error instanceof ApiError ? error.message : "No se pudo purgar la cache."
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
      const res = await apiRequest<{
        deployed: boolean;
        app_name: string;
        drain?: { canceled_batches_count?: number; modal_calls_canceled?: number };
      }>("/api/cloud/redeploy", { method: "POST" });
      const canceledBatches = res.drain?.canceled_batches_count ?? 0;
      const canceledCalls = res.drain?.modal_calls_canceled ?? 0;
      pushToast(
        "Modal redesplegado",
        `${res.app_name} activo (${canceledBatches} lotes cortados, ${canceledCalls} calls canceladas).`
      );
    } catch (error) {
      pushToast(
        "Error redesplegando Modal",
        error instanceof ApiError ? error.message : "No se pudo redesplegar Modal."
      );
    } finally {
      await refreshAll();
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
        error instanceof ApiError ? error.message : "Operacion bloqueada."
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
    pushToast("Reconciliacion completada", `Lote ${batchId} sincronizado con Modal.`);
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

  const isFrozen = Boolean(cloud?.kill_switch_frozen || health?.kill_switch_frozen);
  const hasActiveBatch = batches.some((b) => b.status === "running" || b.status === "queued");
  const qaReadyCount = batches.reduce(
    (sum, b) => sum + b.songs.filter((s) => Boolean(s.output_mp4_path)).length,
    0
  );

  return (
    <div className="relative min-h-screen">
      {/* 4 Blurred Ambient Cool Orbs */}
      <div className="ambient-backdrop" aria-hidden="true">
        <div className="ambient-orb ambient-orb-1" />
        <div className="ambient-orb ambient-orb-2" />
        <div className="ambient-orb ambient-orb-3" />
        <div className="ambient-orb ambient-orb-4" />
      </div>

      {/* Smooth Theme Blur Transition Overlay */}
      <div
        id="theme-transition-overlay"
        className={themeTransitioning ? "is-transitioning" : ""}
        aria-hidden="true"
      />

      {/* Studio Cabin Shell: Fixed Viewport Height + Contained Scroll Below TopBar */}
      <div className="relative z-10 mx-auto flex h-screen max-w-[1680px] gap-4 overflow-hidden p-3">
        <Sidebar
          activeSection={activeSection}
          assetCount={assets.length}
          selectedCount={selectedAssetIds.length}
          hasActiveBatch={hasActiveBatch}
          qaReadyCount={qaReadyCount}
          mobileOpen={mobileNavOpen}
          onSelectSection={setActiveSection}
          onCloseMobile={() => setMobileNavOpen(false)}
        />

        <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-4 overflow-hidden">
          <TopBar
            health={health}
            cloud={cloud}
            wsConnected={wsConnected}
            killBusy={killBusy}
            theme={theme}
            lastKillReport={lastKillReport}
            onToggleTheme={handleToggleTheme}
            onToggleMobileNav={() => setMobileNavOpen((prev) => !prev)}
            onOpenVault={() => setVaultOpen(true)}
            onTriggerKillSwitch={handleTriggerKillSwitch}
          />

          <main className="min-h-0 flex-1 overflow-y-auto px-0.5 pt-1 pr-1 pb-6">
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
                onGoToLibrary={() => setActiveSection("library")}
              />
            )}

            {activeSection === "monitor" && (
              <MonitorPanel
                key="section-monitor"
                slots={cloud?.slots ?? []}
                batches={batches}
                logs={logs}
                liveContainers={cloud?.live_containers ?? null}
                killSwitchFrozen={isFrozen}
                onResumeBatch={handleResumeBatch}
                onRetryBatch={handleRetryBatch}
                onDeleteBatch={handleDeleteBatch}
                onClearStuckBatches={handleClearStuckBatches}
                onClearLogs={handleClearMonitorLogs}
                onClearViewerCache={() => handleClearViewerCache()}
                onRefreshCloudStatus={handleRefreshCloudStatus}
                onRedeployModal={handleRedeployModal}
                onRevealPath={handleRevealPath}
                onOpenQA={(songId) => {
                  setQaSongId(songId);
                  setActiveSection("qa");
                }}
              />
            )}

            {activeSection === "qa" && (
              <QAViewerPanel
                key="section-qa"
                batches={batches}
                initialSongId={qaSongId}
                factoryFinishPresets={factoryFinishPresets}
                customFinishPresets={customFinishPresets}
                onSaveCustomFinishPreset={handleSaveCustomFinishPreset}
                onDeleteCustomFinishPreset={handleDeleteCustomFinishPreset}
                onDeleteQAEntry={handleDeleteQAEntry}
                onRevealPath={handleRevealPath}
                onGoToMonitor={() => setActiveSection("monitor")}
              />
            )}
          </main>
        </div>
      </div>

      {/* Modals & Toasts */}
      <VaultModal
        open={vaultOpen}
        status={vaultStatus}
        onClose={() => setVaultOpen(false)}
        onSave={async (updates) => {
          const updated = await apiRequest<VaultStatusResponse>("/api/vault/credentials", {
            method: "PUT",
            body: JSON.stringify(updates),
          });
          setVaultStatus(updated);
          await refreshAll();
          pushToast("Boveda actualizada", "Credenciales cifradas con DPAPI + Fernet.");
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
