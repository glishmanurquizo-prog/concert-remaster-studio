import { useCallback, useEffect, useRef, useState } from "react";
import { KillSwitchModal } from "./components/KillSwitchModal";
import { LibraryPanel } from "./components/LibraryPanel";
import { MonitorPanel } from "./components/MonitorPanel";
import { RecipePanel } from "./components/RecipePanel";
import { TopBar } from "./components/TopBar";
import { VaultModal } from "./components/VaultModal";
import { ApiError, apiRequest, buildWebSocketUrl, initSessionToken } from "./lib/api";
import type {
  BatchDetail,
  BatchEstimateResponse,
  CloudStatusSnapshot,
  HealthStatus,
  KillSwitchReport,
  LogEntry,
  MediaAsset,
  PresetRecord,
  StudioEvent,
  TemporalPolicy,
  VaultStatusResponse,
} from "./types/studio";

export function App() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [cloud, setCloud] = useState<CloudStatusSnapshot | null>(null);
  const [assets, setAssets] = useState<MediaAsset[]>([]);
  const [selectedAssetIds, setSelectedAssetIds] = useState<string[]>([]);
  const [presets, setPresets] = useState<PresetRecord[]>([]);
  const [batches, setBatches] = useState<BatchDetail[]>([]);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [vaultStatus, setVaultStatus] = useState<VaultStatusResponse | null>(null);

  const [wsConnected, setWsConnected] = useState(false);
  const [libraryBusy, setLibraryBusy] = useState(false);
  const [killBusy, setKillBusy] = useState(false);
  const [vaultOpen, setVaultOpen] = useState(false);
  const [killModalReport, setKillModalReport] = useState<KillSwitchReport | null>(null);
  const [lastKillReport, setLastKillReport] = useState<KillSwitchReport | null>(null);
  const [killResetError, setKillResetError] = useState("");

  const lastSeqRef = useRef<number>(0);

  const refreshAll = useCallback(async () => {
    try {
      const [h, c, a, p, b, v] = await Promise.all([
        apiRequest<HealthStatus>("/api/health"),
        apiRequest<CloudStatusSnapshot>("/api/cloud/status"),
        apiRequest<MediaAsset[]>("/api/library/assets"),
        apiRequest<PresetRecord[]>("/api/presets"),
        apiRequest<BatchDetail[]>("/api/batches"),
        apiRequest<VaultStatusResponse>("/api/vault/credentials"),
      ]);
      setHealth(h);
      setCloud(c);
      setAssets(a);
      setPresets(p);
      setBatches(b);
      setVaultStatus(v);
    } catch {
      // Backend still starting or unreachable
    }
  }, []);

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
          } else if (msg.type === "gpu.slots") {
            const slots = (msg.payload.slots ?? []) as CloudStatusSnapshot["slots"];
            setCloud((prev) => (prev ? { ...prev, slots } : prev));
          } else if (msg.type === "killswitch.status") {
            const report = msg.payload as unknown as KillSwitchReport;
            setLastKillReport(report);
            setCloud((prev) =>
              prev
                ? {
                    ...prev,
                    live_containers: report.verified_zero || report.live_containers > 0
                      ? report.live_containers : null,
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
    try {
      const report = await apiRequest<KillSwitchReport>("/api/cloud/kill-switch", {
        method: "POST",
      });
      setLastKillReport(report);
      setKillModalReport(report);
      await refreshAll();
    } finally {
      setKillBusy(false);
    }
  }, [refreshAll]);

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
    } finally {
      setLibraryBusy(false);
    }
  };

  const handleDeleteAsset = async (id: string) => {
    await apiRequest(`/api/library/assets/${encodeURIComponent(id)}`, {
      method: "DELETE",
    });
    setAssets((prev) => prev.filter((a) => a.id !== id));
    setSelectedAssetIds((prev) => prev.filter((x) => x !== id));
  };

  const handleEstimate = useCallback(
    async (payload: {
      asset_ids: string[];
      preset_id: string;
      temporal_policy: TemporalPolicy;
      enable_rife_vfi: boolean;
      max_usd_cap: number;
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
  }) => {
    await apiRequest<BatchDetail>("/api/batches", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    await refreshAll();
  };

  const handleResumeBatch = async (batchId: string) => {
    await apiRequest(`/api/batches/${encodeURIComponent(batchId)}/resume`, {
      method: "POST",
    });
    await refreshAll();
  };

  const handleResetKillSwitch = async () => {
    setKillResetError("");
    try {
      await apiRequest("/api/cloud/kill-switch/reset", { method: "POST" });
      setKillModalReport(null);
      setLastKillReport(null);
      await refreshAll();
    } catch (error) {
      setKillResetError(error instanceof ApiError ? error.message : "No se pudo descongelar la cola.");
    }
  };

  return (
    <div className="min-h-screen bg-[#090b0f] text-slate-200">
      <TopBar
        health={health}
        cloud={cloud}
        wsConnected={wsConnected}
        killBusy={killBusy}
        lastKillReport={lastKillReport}
        onOpenVault={() => setVaultOpen(true)}
        onTriggerKillSwitch={handleTriggerKillSwitch}
      />

      <main className="mx-auto max-w-[1680px] space-y-4 p-4">
        <LibraryPanel
          assets={assets}
          selectedIds={selectedAssetIds}
          busy={libraryBusy}
          onPickNative={handlePickNative}
          onScanManualPaths={handleScanManualPaths}
          onToggleSelect={(id) =>
            setSelectedAssetIds((prev) =>
              prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
            )
          }
          onSelectAll={setSelectedAssetIds}
          onDeleteAsset={handleDeleteAsset}
        />

        <RecipePanel
          presets={presets}
          selectedAssetIds={selectedAssetIds}
          killSwitchFrozen={Boolean(cloud?.kill_switch_frozen || health?.kill_switch_frozen)}
          onEstimate={handleEstimate}
          onLaunchBatch={handleLaunchBatch}
        />

        <MonitorPanel
          slots={cloud?.slots ?? []}
          batches={batches}
          logs={logs}
          killSwitchFrozen={Boolean(cloud?.kill_switch_frozen || health?.kill_switch_frozen)}
          onResumeBatch={handleResumeBatch}
        />
      </main>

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
        killSwitchFrozen={Boolean(cloud?.kill_switch_frozen || health?.kill_switch_frozen)}
        onClose={() => setKillModalReport(null)}
        onResetQueue={handleResetKillSwitch}
      />
    </div>
  );
}
