import { useMemo, useState } from "react";
import type {
  DriveBrowseResponse,
  DriveCategory,
  DriveStageProgress,
  DriveStatusResponse,
} from "../../types/studio";
import { GlassCard } from "../ui/GlassCard";
import { StatusBadge, type BadgeTone } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";

type DriveFilterMode = "ALL" | "PREMASTER" | "RAW_DVD";

interface DriveBrowserDrawerProps {
  driveStatus: DriveStatusResponse | null;
  drivePath: string;
  driveData: DriveBrowseResponse | null;
  driveLoading: boolean;
  driveError: string | null;
  driveStageProgress: DriveStageProgress | null;
  selectedDrivePaths: string[];
  stagingBusy: boolean;
  onLoadFolder: (targetPath: string) => Promise<void>;
  onToggleDriveFile: (remotePath: string) => void;
  onStageSelected: () => Promise<void>;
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

function driveCategoryMeta(cat: DriveCategory): { label: string; tone: BadgeTone } {
  switch (cat) {
    case "PREMASTER":
      return { label: "PREMASTER", tone: "ok" };
    case "RAW_DVD":
      return { label: "DVD CRUDO", tone: "accent" };
    case "MASTER_DONE":
      return { label: "REMASTERIZADO", tone: "warn" };
    default:
      return { label: "ARCHIVO", tone: "neutral" };
  }
}

export function DriveBrowserDrawer({
  driveStatus,
  drivePath,
  driveData,
  driveLoading,
  driveError,
  driveStageProgress,
  selectedDrivePaths,
  stagingBusy,
  onLoadFolder,
  onToggleDriveFile,
  onStageSelected,
}: DriveBrowserDrawerProps) {
  const [driveFilter, setDriveFilter] = useState<DriveFilterMode>("ALL");

  const filteredDriveFiles = useMemo(() => {
    const files = driveData?.files ?? [];
    if (driveFilter === "ALL") return files;
    return files.filter((f) => f.category === driveFilter);
  }, [driveData, driveFilter]);

  return (
    <div className="exec-stagger-2 space-y-4">
      {/* Drive Navigation & Filter Bar */}
      <GlassCard variant="card" padding="md">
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

            {driveData?.parent_path !== null &&
              driveData?.parent_path !== undefined && (
                <StudioButton
                  variant="secondary"
                  size="sm"
                  disabled={driveLoading}
                  onClick={() => void onLoadFolder(driveData.parent_path || "")}
                >
                  Subir nivel
                </StudioButton>
              )}

            <StudioButton
              variant="secondary"
              size="sm"
              disabled={driveLoading}
              onClick={() => void onLoadFolder(drivePath)}
            >
              {driveLoading ? "Consultando..." : "Actualizar"}
            </StudioButton>
          </div>

          <div className="segmented-track" role="group" aria-label="Filtro de archivos en Drive">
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
          <div
            className="mt-3.5 rounded-xl p-3.5"
            style={{
              background: "var(--glass-card-active-bg)",
              border: "1px solid var(--border-accent)",
            }}
          >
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
                className="running-shimmer-bar h-full w-full origin-left rounded-full transition-transform duration-300"
                style={{
                  transform: `scaleX(${Math.max(0.04, Math.min(1, driveStageProgress.percent / 100))})`,
                }}
              />
            </div>
          </div>
        )}

        {/* rclone Error Banner */}
        {driveError && (
          <div
            className="mt-3.5 rounded-xl p-3.5 text-xs"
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
              <p
                className="mt-1 font-mono-tabular text-[11px]"
                style={{ color: "var(--text-muted)" }}
              >
                {driveStatus.detail}
              </p>
            )}
          </div>
        )}
      </GlassCard>

      {/* Subfolders Grid */}
      {driveData && driveData.folders.length > 0 && (
        <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
          {driveData.folders.map((folder) => (
            <button
              key={folder.remote_path}
              type="button"
              onClick={() => void onLoadFolder(folder.remote_path)}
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
                    aria-hidden="true"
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
              <svg
                viewBox="0 0 20 20"
                className="h-4 w-4 shrink-0"
                style={{ color: "var(--text-muted)" }}
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M7.5 5L12.5 10L7.5 15" />
              </svg>
            </button>
          ))}
        </div>
      )}

      {/* Remote Files */}
      {filteredDriveFiles.length === 0 && !driveLoading ? (
        <GlassCard variant="panel" padding="lg" className="py-12 text-center text-xs">
          <p
            className="font-display text-sm font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            Sin archivos visibles en {drivePath || "/"}
          </p>
          <p className="mt-1" style={{ color: "var(--text-secondary)" }}>
            Ajusta el filtro rápido o navega a una subcarpeta de REMASTERS.
          </p>
        </GlassCard>
      ) : (
        <div className="space-y-2.5">
          {filteredDriveFiles.map((file) => {
            const checked = selectedDrivePaths.includes(file.remote_path);
            const chip = driveCategoryMeta(file.category);

            return (
              <div
                key={file.remote_path}
                onClick={() => onToggleDriveFile(file.remote_path)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onToggleDriveFile(file.remote_path);
                  }
                }}
                className={`cursor-pointer rounded-2xl px-4 py-3.5 ${
                  checked ? "glass-card-active" : "glass-card"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex min-w-0 flex-1 items-center gap-3">
                    <div
                      className="flex h-4.5 w-4.5 shrink-0 items-center justify-center rounded-md border"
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
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className="font-display truncate text-sm font-semibold"
                          style={{ color: "var(--text-strong)" }}
                        >
                          {file.name}
                        </span>
                        <StatusBadge tone={chip.tone}>{chip.label}</StatusBadge>
                        {file.staged_local && (
                          <StatusBadge tone="ok">EN SSD LOCAL</StatusBadge>
                        )}
                      </div>

                      <div className="mt-1.5 flex flex-wrap gap-3 font-mono-tabular text-[11px]">
                        <span style={{ color: "var(--text-secondary)" }}>
                          {formatBytes(file.size_bytes)}
                        </span>
                        <span style={{ color: "var(--text-muted)" }}>
                          Modificado: {formatModDate(file.mod_time)}
                        </span>
                        <span
                          className="truncate"
                          style={{ color: "var(--text-muted)" }}
                        >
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
        <div className="sticky bottom-3 z-30 flex justify-center pt-2">
          <div
            className="glass-nav flex w-full max-w-2xl flex-wrap items-center justify-between gap-3 rounded-2xl px-5 py-3"
            style={{ boxShadow: "var(--rim-top), var(--shadow-float)" }}
          >
            <div className="flex items-center gap-2.5">
              <span className="pulse-dot" />
              <span
                className="text-xs font-medium"
                style={{ color: "var(--text-strong)" }}
              >
                {selectedDrivePaths.length}{" "}
                {selectedDrivePaths.length === 1
                  ? "archivo remoto seleccionado"
                  : "archivos remotos seleccionados"}
              </span>
            </div>

            <StudioButton
              variant="primary"
              size="md"
              disabled={stagingBusy}
              onClick={() => void onStageSelected()}
            >
              {stagingBusy
                ? "Descargando y analizando..."
                : "Traer a Biblioteca (Staging)"}
            </StudioButton>
          </div>
        </div>
      )}
    </div>
  );
}
