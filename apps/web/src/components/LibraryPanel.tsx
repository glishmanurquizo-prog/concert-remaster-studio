import { useCallback, useEffect, useMemo, useState } from "react";
import { apiRequest } from "../lib/api";
import type {
  DriveBrowseResponse,
  DriveCategory,
  DriveStageProgress,
  DriveStageResponse,
  DriveStatusResponse,
  MediaAsset,
  PremasterJobStatus,
  PremasterMode,
  TrafficLight,
} from "../types/studio";

interface LibraryPanelProps {
  assets: MediaAsset[];
  selectedIds: string[];
  busy: boolean;
  driveStageProgress: DriveStageProgress | null;
  premasterProgress?: PremasterJobStatus | null;
  onPickNative: (mode: "files" | "folder") => Promise<void>;
  onScanManualPaths: (paths: string[]) => Promise<void>;
  onStageDriveFiles: (remotePaths: string[]) => Promise<DriveStageResponse>;
  onToggleSelect: (id: string) => void;
  onSelectAll: (ids: string[]) => void;
  onDeleteAsset: (id: string) => Promise<void>;
  onRescanLibrary: () => Promise<void>;
  onClearLibrary: () => Promise<void>;
  onProbeCadence?: (assetId: string) => Promise<void>;
  onStartPremaster?: (assetId: string, mode: PremasterMode) => Promise<void>;
  onCancelPremaster?: (jobId: string) => Promise<void>;
  onContinueToMastering: () => void;
}

type LibrarySourceTab = "local" | "gdrive";
type DriveFilterMode = "ALL" | "PREMASTER" | "RAW_DVD";

function formatDuration(sec: number): string {
  const total = Math.max(0, Math.round(sec));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatFpsShort(num: number, den: number): string {
  if (!den) return "29.97 fps";
  return `${(num / den).toFixed(2)} fps`;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val.toFixed(idx >= 2 ? 2 : 0)} ${units[idx]}`;
}

function formatModDate(raw: string): string {
  if (!raw) return "--";
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return raw.slice(0, 10);
  return d.toISOString().slice(0, 10);
}

function trafficMeta(light: TrafficLight): {
  label: string;
  bg: string;
  color: string;
  border: string;
} {
  switch (light) {
    case "VERDE":
      return {
        label: "Listo",
        bg: "var(--accent-cyan-soft-bg)",
        color: "var(--accent-cyan)",
        border: "var(--border-accent)",
      };
    case "AMARILLO":
      return {
        label: "Requiere Premaster",
        bg: "var(--accent-indigo-soft-bg)",
        color: "var(--accent-indigo)",
        border: "var(--border-strong)",
      };
    case "ROJO":
      return {
        label: "Bloqueado",
        bg: "var(--glass-track-bg)",
        color: "var(--text-secondary)",
        border: "var(--border-strong)",
      };
  }
}

const PREMASTER_MODE_OPTIONS: Array<{ value: PremasterMode; label: string }> = [
  { value: "standard_2997p", label: "Estandar 29.97p" },
  { value: "ivtc_23976p", label: "IVTC 23.976p (-20%)" },
  { value: "hero_5994p", label: "Hero 59.94p" },
];

function driveCategoryChip(cat: DriveCategory): {
  label: string;
  bg: string;
  color: string;
} {
  switch (cat) {
    case "PREMASTER":
      return {
        label: "PREMASTER",
        bg: "var(--accent-cyan-soft-bg)",
        color: "var(--accent-cyan)",
      };
    case "RAW_DVD":
      return {
        label: "DVD CRUDO",
        bg: "var(--accent-soft-bg)",
        color: "var(--accent-blue)",
      };
    case "MASTER_DONE":
      return {
        label: "REMASTERIZADO",
        bg: "var(--accent-indigo-soft-bg)",
        color: "var(--accent-indigo)",
      };
    default:
      return {
        label: "ARCHIVO",
        bg: "var(--glass-track-bg)",
        color: "var(--text-muted)",
      };
  }
}

export function LibraryPanel({
  assets,
  selectedIds,
  busy,
  driveStageProgress,
  premasterProgress,
  onPickNative,
  onScanManualPaths,
  onStageDriveFiles,
  onToggleSelect,
  onSelectAll,
  onDeleteAsset,
  onRescanLibrary,
  onClearLibrary,
  onProbeCadence,
  onStartPremaster,
  onCancelPremaster,
  onContinueToMastering,
}: LibraryPanelProps) {
  const [sourceTab, setSourceTab] = useState<LibrarySourceTab>("local");
  const [manualPath, setManualPath] = useState("");
  const [confirmClearLibrary, setConfirmClearLibrary] = useState(false);
  const [premasterModeByAsset, setPremasterModeByAsset] = useState<Record<string, PremasterMode>>({});
  const [probingAssetId, setProbingAssetId] = useState<string | null>(null);
  const [launchingPremasterId, setLaunchingPremasterId] = useState<string | null>(null);

  // Google Drive live browser state
  const [driveStatus, setDriveStatus] = useState<DriveStatusResponse | null>(null);
  const [drivePath, setDrivePath] = useState("REMASTERS");
  const [driveData, setDriveData] = useState<DriveBrowseResponse | null>(null);
  const [driveLoading, setDriveLoading] = useState(false);
  const [driveError, setDriveError] = useState<string | null>(null);
  const [driveFilter, setDriveFilter] = useState<DriveFilterMode>("ALL");
  const [selectedDrivePaths, setSelectedDrivePaths] = useState<string[]>([]);
  const [stagingBusy, setStagingBusy] = useState(false);

  const allSelected = assets.length > 0 && selectedIds.length === assets.length;

  const loadDriveFolder = useCallback(async (targetPath: string) => {
    setDriveLoading(true);
    setDriveError(null);
    try {
      const [status, browse] = await Promise.all([
        apiRequest<DriveStatusResponse>("/api/drive/status"),
        apiRequest<DriveBrowseResponse>(
          `/api/drive/browse?path=${encodeURIComponent(targetPath)}`
        ),
      ]);
      setDriveStatus(status);
      setDriveData(browse);
      setDrivePath(browse.current_path);
      setSelectedDrivePaths([]);
    } catch (err) {
      const st = await apiRequest<DriveStatusResponse>("/api/drive/status").catch(() => null);
      if (st) setDriveStatus(st);
      setDriveError(
        err instanceof Error ? err.message : "No se pudo consultar Google Drive via rclone."
      );
    } finally {
      setDriveLoading(false);
    }
  }, []);

  useEffect(() => {
    if (sourceTab === "gdrive" && !driveData && !driveLoading && !driveError) {
      void loadDriveFolder(drivePath);
    }
  }, [sourceTab, driveData, driveLoading, driveError, drivePath, loadDriveFolder]);

  const filteredDriveFiles = useMemo(() => {
    const files = driveData?.files ?? [];
    if (driveFilter === "ALL") return files;
    return files.filter((f) => f.category === driveFilter);
  }, [driveData, driveFilter]);

  const handleManualSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = manualPath.trim();
    if (!trimmed) return;
    await onScanManualPaths([trimmed]);
    setManualPath("");
  };

  const handleToggleDriveFile = (remotePath: string) => {
    setSelectedDrivePaths((prev) =>
      prev.includes(remotePath)
        ? prev.filter((p) => p !== remotePath)
        : [...prev, remotePath]
    );
  };

  const handleStageSelected = async () => {
    if (selectedDrivePaths.length === 0) return;
    setStagingBusy(true);
    try {
      const res = await onStageDriveFiles(selectedDrivePaths);
      setSelectedDrivePaths([]);
      if (res.staged_assets.length > 0) {
        setSourceTab("local");
      }
      await loadDriveFolder(drivePath);
    } finally {
      setStagingBusy(false);
    }
  };

  return (
    <div className="section-enter space-y-5 pb-20">
      {/* Header + Segmented Source Switcher */}
      <div className="glass-panel exec-stagger-1 rounded-3xl">
        <div className="top-accent-bar" />
        <div className="flex flex-wrap items-center justify-between gap-4 p-6">
          <div>
            <h1
              className="font-display text-2xl font-bold tracking-tight"
              style={{ color: "var(--text-strong)" }}
            >
              Biblioteca de Conciertos
            </h1>
            <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
              Ingesta directa desde SSD local o staging en vivo desde Google Drive via rclone.
            </p>
          </div>

          <div className="segmented-track">
            <button
              type="button"
              onClick={() => setSourceTab("local")}
              className={`segmented-item ${
                sourceTab === "local" ? "segmented-item-active" : ""
              }`}
            >
              Disco Local ({assets.length})
            </button>
            <button
              type="button"
              onClick={() => setSourceTab("gdrive")}
              className={`segmented-item flex items-center gap-1.5 ${
                sourceTab === "gdrive" ? "segmented-item-active" : ""
              }`}
            >
              <span
                className={
                  driveStatus?.remote_reachable ? "pulse-dot" : "pulse-dot-idle"
                }
              />
              Google Drive (En Vivo)
            </button>
          </div>
        </div>

        {/* Local Tab Controls — Compact Cockpit Action Bar */}
        {sourceTab === "local" && (
          <div className="space-y-4 px-6 pb-6">
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onPickNative("files")}
                  className="btn-gemini-shimmer h-9 px-3.5 text-xs"
                >
                  <svg
                    viewBox="0 0 24 24"
                    className="h-3.5 w-3.5"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                    <polyline points="14 2 14 8 20 8" />
                    <line x1="12" y1="18" x2="12" y2="12" />
                    <line x1="9" y1="15" x2="15" y2="15" />
                  </svg>
                  Anadir videos
                </button>

                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onPickNative("folder")}
                  className="btn-expressive h-9 px-3.5 text-xs"
                >
                  <svg
                    viewBox="0 0 24 24"
                    className="h-3.5 w-3.5"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
                  </svg>
                  Anadir carpeta
                </button>

                <button
                  type="button"
                  disabled={busy || assets.length === 0}
                  onClick={() => void onRescanLibrary()}
                  className="btn-expressive h-9 px-3.5 text-xs"
                  title="Re-ejecutar ffprobe sobre las rutas registradas"
                >
                  {busy ? "Escaneando..." : "Re-escanear"}
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={selectedIds.length === 0}
                  onClick={() => onSelectAll([])}
                  className="btn-expressive h-9 px-3 text-xs"
                >
                  Limpiar seleccion ({selectedIds.length})
                </button>

                {!confirmClearLibrary ? (
                  <button
                    type="button"
                    disabled={busy || assets.length === 0}
                    onClick={() => setConfirmClearLibrary(true)}
                    className="btn-expressive h-9 px-3 text-xs"
                    title="Quita registros de SQLite sin borrar archivos originales en disco"
                  >
                    Vaciar biblioteca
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
                      Solo SQLite · Confirmar?
                    </span>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={async () => {
                        setConfirmClearLibrary(false);
                        await onClearLibrary();
                      }}
                      className="btn-gemini-shimmer h-7 px-2.5 text-[11px]"
                    >
                      Si, vaciar
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmClearLibrary(false)}
                      className="btn-expressive h-7 px-2 text-[11px]"
                    >
                      Cancelar
                    </button>
                  </div>
                )}
              </div>
            </div>

            <form
              onSubmit={handleManualSubmit}
              className="studio-dropzone flex flex-wrap items-center gap-3 rounded-2xl p-3"
            >
              <div
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl"
                style={{
                  background: "var(--accent-soft-bg)",
                  color: "var(--accent-blue)",
                }}
              >
                <svg
                  viewBox="0 0 24 24"
                  className="h-4 w-4"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.9"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
              </div>

              <input
                type="text"
                value={manualPath}
                onChange={(e) => setManualPath(e.target.value)}
                placeholder="Pegar ruta local de video o carpeta (ej. D:\Conciertos\DVD_01\track01.vob)..."
                className="studio-input min-w-[240px] flex-1 font-mono-tabular text-xs"
              />

              <button
                type="submit"
                disabled={busy || !manualPath.trim()}
                className="btn-expressive h-10 px-4 text-xs"
              >
                {busy ? "Analizando..." : "Escanear ruta"}
              </button>
            </form>
          </div>
        )}

        {/* Google Drive Live Browser Toolbar */}
        {sourceTab === "gdrive" && (
          <div className="space-y-4 px-6 pb-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <div className="status-pill font-mono-tabular text-xs">
                  <span
                    className={
                      driveStatus?.remote_reachable ? "pulse-dot" : "pulse-dot-idle"
                    }
                  />
                  <span style={{ color: "var(--text-strong)" }}>
                    {driveStatus?.remote_name || "gdrive"}:{drivePath || "/"}
                  </span>
                </div>

                {driveData?.parent_path !== null && driveData?.parent_path !== undefined && (
                  <button
                    type="button"
                    disabled={driveLoading}
                    onClick={() => void loadDriveFolder(driveData.parent_path || "")}
                    className="btn-expressive h-9 px-3 text-xs"
                  >
                    Subir nivel
                  </button>
                )}

                <button
                  type="button"
                  disabled={driveLoading}
                  onClick={() => void loadDriveFolder(drivePath)}
                  className="btn-expressive h-9 px-3.5 text-xs"
                >
                  {driveLoading ? "Consultando..." : "Actualizar"}
                </button>
              </div>

              {/* Quick Category Filter */}
              <div className="segmented-track">
                {(
                  [
                    { id: "ALL", label: "Todos" },
                    { id: "PREMASTER", label: "Solo PREMASTER" },
                    { id: "RAW_DVD", label: "DVD Crudo" },
                  ] as const
                ).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setDriveFilter(item.id)}
                    className={`segmented-item px-3 py-1 text-[11px] ${
                      driveFilter === item.id ? "segmented-item-active" : ""
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Live Staging Progress Bar */}
            {driveStageProgress && driveStageProgress.status !== "done" && (
              <div className="glass-card-active rounded-2xl p-4">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="pulse-dot" />
                    <span
                      className="font-display font-semibold"
                      style={{ color: "var(--text-strong)" }}
                    >
                      {driveStageProgress.status === "scanning"
                        ? `Analizando con ffprobe: ${driveStageProgress.filename}`
                        : `Descargando desde Drive: ${driveStageProgress.filename}`}
                    </span>
                  </div>
                  <span
                    className="font-mono-tabular text-[11px]"
                    style={{ color: "var(--accent-cyan)" }}
                  >
                    {driveStageProgress.percent}%
                    {driveStageProgress.speed ? ` · ${driveStageProgress.speed}` : ""}
                    {driveStageProgress.eta ? ` · ETA ${driveStageProgress.eta}` : ""}
                  </span>
                </div>
                <div
                  className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full"
                  style={{ background: "var(--border-subtle)" }}
                >
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${Math.max(4, driveStageProgress.percent)}%`,
                      background:
                        "linear-gradient(90deg, #3b82f6 0%, #6366f1 55%, #38bdf8 100%)",
                    }}
                  />
                </div>
              </div>
            )}

            {driveError && (
              <div
                className="rounded-2xl p-3.5 text-xs"
                style={{
                  background: "var(--accent-indigo-soft-bg)",
                  border: "1px solid var(--border-accent)",
                  color: "var(--text-strong)",
                }}
              >
                <div className="font-semibold">Conector rclone no disponible</div>
                <p className="mt-1" style={{ color: "var(--text-secondary)" }}>
                  {driveError}
                </p>
                {driveStatus && (
                  <p className="mt-1 font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                    {driveStatus.detail}
                  </p>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* LOCAL TAB CONTENT */}
      {sourceTab === "local" && (
        <>
          <div className="exec-stagger-2 flex flex-wrap items-center justify-between gap-2 px-1">
            <div className="flex items-center gap-3">
              <span
                className="font-display text-xs font-semibold uppercase tracking-wider"
                style={{ color: "var(--text-secondary)" }}
              >
                Activos registrados ({assets.length})
              </span>
              {assets.length > 0 && (
                <button
                  type="button"
                  onClick={() =>
                    onSelectAll(allSelected ? [] : assets.map((a) => a.id))
                  }
                  className="text-xs font-medium transition hover:underline"
                  style={{ color: "var(--accent-blue)" }}
                >
                  {allSelected ? "Deseleccionar todos" : "Seleccionar todos"}
                </button>
              )}
            </div>
            <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
              Semaforo Listo para IA (ADR-04) · lectura local nativa
            </span>
          </div>

          {premasterProgress && (premasterProgress.status === "running" || premasterProgress.status === "failed") && (
            <div className="glass-card-active rounded-2xl p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <span className="pulse-dot" />
                  <span className="font-display font-semibold" style={{ color: "var(--text-strong)" }}>
                    Premaster 10-bit ADR-04: {premasterProgress.filename}
                  </span>
                </div>
                <span className="font-mono-tabular text-[11px]" style={{ color: "var(--accent-cyan)" }}>
                  {premasterProgress.percent}% · {premasterProgress.stage}
                </span>
              </div>
              <p className="mt-1 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                {premasterProgress.message}
              </p>
              {premasterProgress.status === "running" && onCancelPremaster && (
                <button
                  type="button"
                  className="btn-secondary mt-2"
                  disabled={premasterProgress.stage === "cancelling"}
                  onClick={() => void onCancelPremaster(premasterProgress.job_id)}
                >
                  Cancelar premaster
                </button>
              )}
              <div
                className="mt-2 h-1.5 w-full overflow-hidden rounded-full"
                style={{ background: "var(--border-subtle)" }}
              >
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${Math.max(5, premasterProgress.percent)}%`,
                    background: "linear-gradient(90deg, #3b82f6 0%, #6366f1 55%, #38bdf8 100%)",
                  }}
                />
              </div>
            </div>
          )}

          {assets.length === 0 ? (
            <div className="glass-panel exec-stagger-3 rounded-3xl px-6 py-14 text-center">
              <p
                className="font-display text-base font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                Tu biblioteca esta vacia
              </p>
              <p
                className="mx-auto mt-1.5 max-w-md text-xs"
                style={{ color: "var(--text-secondary)" }}
              >
                Agrega archivos locales o cambia a la pestana Google Drive (En Vivo) para traer
                premasters y DVDs directo a tu SSD local.
              </p>
            </div>
          ) : (
            <div className="exec-stagger-3 grid gap-3">
              {assets.map((asset) => {
                const selected = selectedIds.includes(asset.id);
                const meta = trafficMeta(asset.ai_traffic_light);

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
                    className={`cursor-pointer rounded-2xl p-4 ${
                      selected ? "glass-card-active" : "glass-card"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex min-w-0 flex-1 items-center gap-3.5">
                        <div
                          className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md border transition"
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
                              className="h-3.5 w-3.5"
                              fill="none"
                              stroke="currentColor"
                              strokeWidth="3"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            >
                              <polyline points="20 6 9 17 4 12" />
                            </svg>
                          )}
                        </div>

                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span
                              className="selectable-text font-display truncate text-sm font-semibold"
                              style={{ color: "var(--text-strong)" }}
                              title={asset.file_path}
                            >
                              {asset.filename}
                            </span>
                            <span
                              title={asset.ai_notes}
                              className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
                              style={{
                                background: meta.bg,
                                color: meta.color,
                                border: `1px solid ${meta.border}`,
                              }}
                            >
                              {meta.label}
                            </span>
                            {asset.cadence_label && (
                              <span
                                title={`Cadencia ADR-04: ${asset.cadence_type || asset.cadence_label}`}
                                className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
                                style={{
                                  background: "var(--accent-soft-bg)",
                                  color: "var(--accent-blue)",
                                  border: "1px solid var(--border-subtle)",
                                }}
                              >
                                {asset.cadence_label}
                              </span>
                            )}
                            {asset.source_type === "GDRIVE_RCLONE" && (
                              <span
                                title={asset.remote_path || "Google Drive"}
                                className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
                                style={{
                                  background: "var(--accent-soft-bg)",
                                  color: "var(--accent-blue)",
                                  border: "1px solid var(--border-accent)",
                                }}
                              >
                                GDRIVE · SSD LOCAL
                              </span>
                            )}
                          </div>

                          <div className="mt-2 flex flex-wrap items-center gap-1.5 font-mono-tabular text-[11px]">
                            {[
                              `${asset.width}x${asset.height}`,
                              formatFpsShort(asset.fps_num, asset.fps_den),
                              `SAR ${asset.sar}`,
                              formatDuration(asset.duration_s),
                              `${asset.segment_count_600f} segs`,
                            ].map((chip) => (
                              <span
                                key={chip}
                                className="rounded-full px-2.5 py-0.5"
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
                                value={
                                  premasterModeByAsset[asset.id] ||
                                  (asset.cadence_type?.includes("telecine")
                                    ? "ivtc_23976p"
                                    : "standard_2997p")
                                }
                                onChange={(e) =>
                                  setPremasterModeByAsset((prev) => ({
                                    ...prev,
                                    [asset.id]: e.target.value as PremasterMode,
                                  }))
                                }
                                className="studio-input h-8 w-auto min-w-[165px] py-0 font-mono-tabular text-[11px]"
                              >
                                {PREMASTER_MODE_OPTIONS.map((opt) => (
                                  <option key={opt.value} value={opt.value}>
                                    {opt.label}
                                  </option>
                                ))}
                              </select>
                              <button
                                type="button"
                                disabled={launchingPremasterId === asset.id}
                                onClick={async (e) => {
                                  e.stopPropagation();
                                  const chosenMode =
                                    premasterModeByAsset[asset.id] ||
                                    (asset.cadence_type?.includes("telecine")
                                      ? "ivtc_23976p"
                                      : "standard_2997p");
                                  setLaunchingPremasterId(asset.id);
                                  try {
                                    await onStartPremaster(asset.id, chosenMode);
                                  } finally {
                                    setLaunchingPremasterId(null);
                                  }
                                }}
                                className="btn-gemini-shimmer h-8 px-3 text-[11px]"
                              >
                                {launchingPremasterId === asset.id
                                  ? "Generando..."
                                  : "Generar Premaster 10-bit ($0.00)"}
                              </button>
                            </div>
                          )}
                        </div>
                      </div>

                      <div className="flex items-center gap-1.5">
                        {onProbeCadence && (
                          <button
                            type="button"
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
                            className="btn-expressive h-8 px-2.5 text-[11px]"
                            title="Ejecutar diagnostico forense de cadencia ADR-04 (Capas 1-3)"
                          >
                            {probingAssetId === asset.id ? "..." : "Cadencia"}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            void onDeleteAsset(asset.id);
                          }}
                          className="btn-expressive h-8 px-3 text-[11px]"
                        >
                          Quitar
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {selectedIds.length > 0 && (
            <div className="fixed right-5 bottom-5 left-5 z-30 flex justify-center lg:left-[264px]">
              <div
                className="glass-nav flex w-full max-w-2xl flex-wrap items-center justify-between gap-3 rounded-3xl px-5 py-3"
                style={{ boxShadow: "var(--rim-top), var(--shadow-float)" }}
              >
                <div className="flex items-center gap-3">
                  <span className="pulse-dot" />
                  <span className="text-xs font-medium" style={{ color: "var(--text-strong)" }}>
                    {selectedIds.length}{" "}
                    {selectedIds.length === 1
                      ? "cancion seleccionada"
                      : "canciones seleccionadas"}
                  </span>
                  <span
                    className="font-mono-tabular text-[11px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Listas para receta y calculo FinOps
                  </span>
                </div>

                <button
                  type="button"
                  onClick={onContinueToMastering}
                  className="btn-gemini-shimmer h-10 px-5 text-xs"
                >
                  <span>Continuar a Masterizacion</span>
                  <span aria-hidden="true">-&gt;</span>
                </button>
              </div>
            </div>
          )}
        </>
      )}

      {/* GOOGLE DRIVE LIVE TAB CONTENT */}
      {sourceTab === "gdrive" && (
        <div className="exec-stagger-2 space-y-4">
          {/* Subfolders */}
          {driveData && driveData.folders.length > 0 && (
            <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
              {driveData.folders.map((folder) => (
                <button
                  key={folder.remote_path}
                  type="button"
                  onClick={() => void loadDriveFolder(folder.remote_path)}
                  className="glass-card flex cursor-pointer items-center justify-between gap-3 rounded-2xl p-3.5 text-left"
                >
                  <div className="flex min-w-0 items-center gap-3">
                    <div
                      className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl"
                      style={{
                        background: "var(--accent-soft-bg)",
                        color: "var(--accent-blue)",
                      }}
                    >
                      <svg
                        viewBox="0 0 24 24"
                        className="h-4 w-4"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.8"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      >
                        <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
                      </svg>
                    </div>
                    <div className="min-w-0">
                      <div
                        className="font-display truncate text-xs font-semibold"
                        style={{ color: "var(--text-strong)" }}
                      >
                        {folder.name}
                      </div>
                      <div
                        className="font-mono-tabular text-[10px]"
                        style={{ color: "var(--text-muted)" }}
                      >
                        Carpeta remota
                      </div>
                    </div>
                  </div>
                  <span className="font-mono-tabular text-xs" style={{ color: "var(--text-muted)" }}>
                    -&gt;
                  </span>
                </button>
              ))}
            </div>
          )}

          {/* Remote Files */}
          {filteredDriveFiles.length === 0 && !driveLoading ? (
            <div className="glass-panel rounded-3xl px-6 py-12 text-center text-xs">
              <p className="font-display text-sm font-semibold" style={{ color: "var(--text-strong)" }}>
                Sin archivos visibles en {drivePath || "/"}
              </p>
              <p className="mt-1" style={{ color: "var(--text-secondary)" }}>
                Ajusta el filtro rapido o navega a una subcarpeta de REMASTERS.
              </p>
            </div>
          ) : (
            <div className="grid gap-3">
              {filteredDriveFiles.map((file) => {
                const checked = selectedDrivePaths.includes(file.remote_path);
                const chip = driveCategoryChip(file.category);
                return (
                  <div
                    key={file.remote_path}
                    onClick={() => handleToggleDriveFile(file.remote_path)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        handleToggleDriveFile(file.remote_path);
                      }
                    }}
                    className={`cursor-pointer rounded-2xl p-4 ${
                      checked ? "glass-card-active" : "glass-card"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex min-w-0 flex-1 items-center gap-3.5">
                        <div
                          className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md border transition"
                          style={{
                            borderColor: checked
                              ? "var(--accent-blue)"
                              : "var(--border-strong)",
                            background: checked ? "var(--accent-blue)" : "transparent",
                            color: "#ffffff",
                          }}
                        >
                          {checked && (
                            <svg
                              viewBox="0 0 24 24"
                              className="h-3.5 w-3.5"
                              fill="none"
                              stroke="currentColor"
                              strokeWidth="3"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            >
                              <polyline points="20 6 9 17 4 12" />
                            </svg>
                          )}
                        </div>

                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span
                              className="font-display truncate text-sm font-semibold"
                              style={{ color: "var(--text-strong)" }}
                            >
                              {file.name}
                            </span>
                            <span
                              className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
                              style={{ background: chip.bg, color: chip.color }}
                            >
                              {chip.label}
                            </span>
                            {file.staged_local && (
                              <span
                                className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
                                style={{
                                  background: "var(--accent-cyan-soft-bg)",
                                  color: "var(--accent-cyan)",
                                  border: "1px solid var(--border-accent)",
                                }}
                              >
                                EN SSD LOCAL
                              </span>
                            )}
                          </div>

                          <div className="mt-1.5 flex flex-wrap gap-2 font-mono-tabular text-[11px]">
                            <span style={{ color: "var(--text-secondary)" }}>
                              {formatBytes(file.size_bytes)}
                            </span>
                            <span style={{ color: "var(--text-muted)" }}>
                              Modificado: {formatModDate(file.mod_time)}
                            </span>
                            <span className="truncate" style={{ color: "var(--text-muted)" }}>
                              {file.remote_path}
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Floating Bottom Staging CTA */}
          {selectedDrivePaths.length > 0 && (
            <div className="fixed right-5 bottom-5 left-5 z-30 flex justify-center lg:left-[264px]">
              <div
                className="glass-nav flex w-full max-w-2xl flex-wrap items-center justify-between gap-3 rounded-3xl px-5 py-3"
                style={{ boxShadow: "var(--rim-top), var(--shadow-float)" }}
              >
                <div className="flex items-center gap-3">
                  <span className="pulse-dot" />
                  <span className="text-xs font-medium" style={{ color: "var(--text-strong)" }}>
                    {selectedDrivePaths.length}{" "}
                    {selectedDrivePaths.length === 1
                      ? "archivo remoto seleccionado"
                      : "archivos remotos seleccionados"}
                  </span>
                </div>

                <button
                  type="button"
                  disabled={stagingBusy}
                  onClick={() => void handleStageSelected()}
                  className="btn-gemini-shimmer h-10 px-5 text-xs"
                >
                  {stagingBusy
                    ? "Descargando y analizando..."
                    : "Traer a Biblioteca (Staging)"}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
