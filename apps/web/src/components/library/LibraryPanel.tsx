import { useCallback, useEffect, useMemo, useState } from "react";
import { apiRequest } from "../../lib/api";
import type {
  DriveBrowseResponse,
  DriveStageProgress,
  DriveStageResponse,
  DriveStatusResponse,
  MediaAsset,
  PremasterJobStatus,
  PremasterMode,
} from "../../types/studio";
import { StudioButton } from "../ui/StudioButton";
import { AssetTable } from "./AssetTable";
import { DriveBrowserDrawer } from "./DriveBrowserDrawer";
import {
  LibraryToolbar,
  type LibrarySourceTab,
  type TrafficFilter,
} from "./LibraryToolbar";

export interface LibraryPanelProps {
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
  const [trafficFilter, setTrafficFilter] = useState<TrafficFilter>("ALL");

  // Google Drive live browser state
  const [driveStatus, setDriveStatus] = useState<DriveStatusResponse | null>(null);
  const [drivePath, setDrivePath] = useState("REMASTERS");
  const [driveData, setDriveData] = useState<DriveBrowseResponse | null>(null);
  const [driveLoading, setDriveLoading] = useState(false);
  const [driveError, setDriveError] = useState<string | null>(null);
  const [selectedDrivePaths, setSelectedDrivePaths] = useState<string[]>([]);
  const [stagingBusy, setStagingBusy] = useState(false);

  const trafficCounts = useMemo(
    () => ({
      all: assets.length,
      verde: assets.filter((a) => a.ai_traffic_light === "VERDE").length,
      amarillo: assets.filter((a) => a.ai_traffic_light === "AMARILLO").length,
      rojo: assets.filter((a) => a.ai_traffic_light === "ROJO").length,
    }),
    [assets]
  );

  const filteredAssets = useMemo(() => {
    if (trafficFilter === "ALL") return assets;
    return assets.filter((a) => a.ai_traffic_light === trafficFilter);
  }, [assets, trafficFilter]);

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
      const st = await apiRequest<DriveStatusResponse>("/api/drive/status").catch(
        () => null
      );
      if (st) setDriveStatus(st);
      setDriveError(
        err instanceof Error
          ? err.message
          : "No se pudo consultar Google Drive vía rclone."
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
    <div className="section-enter space-y-4 pb-20">
      <LibraryToolbar
        sourceTab={sourceTab}
        onChangeSourceTab={setSourceTab}
        assetCount={assets.length}
        selectedCount={selectedIds.length}
        busy={busy}
        driveStatus={driveStatus}
        trafficFilter={trafficFilter}
        onChangeTrafficFilter={setTrafficFilter}
        trafficCounts={trafficCounts}
        onPickNative={onPickNative}
        onScanManualPaths={onScanManualPaths}
        onRescanLibrary={onRescanLibrary}
        onClearSelection={() => onSelectAll([])}
        onClearLibrary={onClearLibrary}
      />

      {sourceTab === "local" && (
        <>
          <AssetTable
            assets={filteredAssets}
            totalAssetCount={assets.length}
            selectedIds={selectedIds}
            trafficFilter={trafficFilter}
            premasterProgress={premasterProgress}
            onToggleSelect={onToggleSelect}
            onSelectAll={onSelectAll}
            onResetFilter={() => setTrafficFilter("ALL")}
            onDeleteAsset={onDeleteAsset}
            onProbeCadence={onProbeCadence}
            onStartPremaster={onStartPremaster}
            onCancelPremaster={onCancelPremaster}
            onSwitchToDrive={() => setSourceTab("gdrive")}
          />

          {/* Floating Bottom Selection CTA */}
          {selectedIds.length > 0 && (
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
                    {selectedIds.length}{" "}
                    {selectedIds.length === 1
                      ? "canción seleccionada"
                      : "canciones seleccionadas"}
                  </span>
                  <span
                    className="hidden font-mono-tabular text-[11px] sm:inline"
                    style={{ color: "var(--text-muted)" }}
                  >
                    · Listas para receta y cálculo FinOps
                  </span>
                </div>

                <StudioButton
                  variant="primary"
                  size="md"
                  onClick={onContinueToMastering}
                >
                  <span>Continuar a Masterización</span>
                  <svg
                    viewBox="0 0 20 20"
                    className="h-3.5 w-3.5"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <path d="M4 10h12M11 5l5 5-5 5" />
                  </svg>
                </StudioButton>
              </div>
            </div>
          )}
        </>
      )}

      {sourceTab === "gdrive" && (
        <DriveBrowserDrawer
          driveStatus={driveStatus}
          drivePath={drivePath}
          driveData={driveData}
          driveLoading={driveLoading}
          driveError={driveError}
          driveStageProgress={driveStageProgress}
          selectedDrivePaths={selectedDrivePaths}
          stagingBusy={stagingBusy}
          onLoadFolder={loadDriveFolder}
          onToggleDriveFile={handleToggleDriveFile}
          onStageSelected={handleStageSelected}
        />
      )}
    </div>
  );
}
