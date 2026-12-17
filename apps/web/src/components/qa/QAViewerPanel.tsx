import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiRequest } from "../../lib/api";
import {
  CINEMA_FINISH_PRESETS,
  type BatchDetail,
  type CinemaFinishApiPreset,
  type CinemaFinishOverrides,
  type CinemaFinishPresetName,
  type CustomCinemaFinishPreset,
  type IntelligenceLevel,
  type QAClickableAlert,
  type QAReport,
  type SongRecord,
} from "../../types/studio";
import { GlassCard } from "../ui/GlassCard";
import { StudioButton } from "../ui/StudioButton";
import { ForensicAuditPanel } from "./ForensicAuditPanel";
import { LiveFinishLab } from "./LiveFinishLab";
import {
  formatTimecodeMs,
  type InspectorTab,
  type LabNumericParams,
  type LabPreviewConfig,
  type TrackSource,
} from "./qaTypes";
import {
  SplitWipeCanvas,
  type SplitWipeCanvasHandle,
} from "./SplitWipeCanvas";
import { SubtitlesPanel } from "./SubtitlesPanel";

const ARCHIVAL_BYPASS_PRESET_NAME = "Archival Puro (Bypass 100%)";

interface CompletedSongOption {
  song: SongRecord;
  batch: BatchDetail;
  label: string;
  isCanary: boolean;
  canaryStartSec: number;
}

export interface QAViewerPanelProps {
  batches: BatchDetail[];
  initialSongId?: string | null;
  factoryFinishPresets: CinemaFinishApiPreset[];
  customFinishPresets: CustomCinemaFinishPreset[];
  zenMode: boolean;
  onToggleZenMode: () => void;
  onExitZenMode: () => void;
  onSaveCustomFinishPreset: (payload: {
    name: string;
    base_preset: CinemaFinishPresetName;
    overrides: CinemaFinishOverrides;
  }) => Promise<CustomCinemaFinishPreset>;
  onDeleteCustomFinishPreset: (presetId: string) => Promise<void>;
  onDeleteQAEntry: (songId: string) => Promise<void>;
  onRevealPath: (localPath: string) => Promise<void>;
  onGoToMonitor: () => void;
  onGoToMastering: () => void;
}

const DEFAULT_LAB_NUMERIC: LabNumericParams = {
  cas_sharpness: 0.48,
  soft_toe: 0.003,
  filmic_contrast: 1.07,
  temperature: 0.0,
  oklab_vibrance: 0.12,
  grain_strength_luma: 0.011,
  halation_strength: 0.05,
  lut_blend: 0.0,
  dehaze_strength: 0.26,
  glow_shield: 0.75,
  skin_recovery: 0.28,
  depth_sculpt: 0.3,
};

export function QAViewerPanel({
  batches,
  initialSongId,
  factoryFinishPresets,
  customFinishPresets,
  zenMode,
  onToggleZenMode,
  onExitZenMode,
  onSaveCustomFinishPreset,
  onDeleteCustomFinishPreset,
  onDeleteQAEntry,
  onRevealPath,
  onGoToMonitor,
  onGoToMastering,
}: QAViewerPanelProps) {
  const completedSongs = useMemo<CompletedSongOption[]>(() => {
    const items: CompletedSongOption[] = [];
    for (const batch of batches) {
      const isCanary = batch.preset_id === "canary-129f";
      for (const song of batch.songs) {
        if (song.output_mp4_path || song.output_mkv_path) {
          items.push({
            song,
            batch,
            label: song.filename || song.asset_id,
            isCanary,
            canaryStartSec: Number(song.canary_start_sec ?? 0),
          });
        }
      }
    }
    return items;
  }, [batches]);

  const [selectedSongId, setSelectedSongId] = useState<string>(() => {
    if (
      initialSongId &&
      completedSongs.some((item) => item.song.id === initialSongId)
    ) {
      return initialSongId;
    }
    return completedSongs[0]?.song.id ?? "";
  });

  useEffect(() => {
    if (
      initialSongId &&
      completedSongs.some((item) => item.song.id === initialSongId)
    ) {
      setSelectedSongId(initialSongId);
      return;
    }
    if (
      completedSongs.length > 0 &&
      !completedSongs.some((item) => item.song.id === selectedSongId)
    ) {
      setSelectedSongId(completedSongs[0].song.id);
    }
  }, [initialSongId, completedSongs, selectedSongId]);

  const activeEntry = useMemo(
    () => completedSongs.find((item) => item.song.id === selectedSongId) ?? null,
    [completedSongs, selectedSongId]
  );

  // If no completed songs exist, ensure Zen mode is exited
  useEffect(() => {
    if (completedSongs.length === 0 && zenMode) {
      onExitZenMode();
    }
  }, [completedSongs.length, zenMode, onExitZenMode]);

  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("audit");
  const [qaReport, setQaReport] = useState<QAReport | null>(null);
  const [qaLoading, setQaLoading] = useState(false);
  const [qaError, setQaError] = useState<string | null>(null);

  const [trackA, setTrackA] = useState<TrackSource>("premaster");
  const [trackB, setTrackB] = useState<TrackSource>("master");
  const [activeFrame, setActiveFrame] = useState(0);
  const [cacheBuster, setCacheBuster] = useState(0);
  const [refreshingViewer, setRefreshingViewer] = useState(false);
  const [confirmRemoveQA, setConfirmRemoveQA] = useState(false);

  // Live Cinema Finish Lab state
  const [labConfig, setLabConfig] = useState<LabPreviewConfig>({
    ...DEFAULT_LAB_NUMERIC,
    preset: "Micro-Detalle CAS + Cine",
    intelligence_level: "analytic_v1",
    debug_mask: false,
  });
  const [labBaseline, setLabBaseline] = useState<LabNumericParams>(DEFAULT_LAB_NUMERIC);
  const [labSelectedCustomId, setLabSelectedCustomId] = useState<string | null>(null);
  const [labSelectedLabel, setLabSelectedLabel] = useState<string>(
    "Micro-Detalle CAS + Cine"
  );
  const [labDepthBackend, setLabDepthBackend] = useState<string>("analytic_v1");
  const [labBusy, setLabBusy] = useState(false);
  const [labError, setLabError] = useState<string | null>(null);

  const canvasHandleRef = useRef<SplitWipeCanvasHandle | null>(null);
  const qaRequestRef = useRef(0);
  const selectedSongRef = useRef(selectedSongId);

  const cinemaTrackVisible = trackA === "cinema_finish" || trackB === "cinema_finish";

  const ensureCinemaTrackVisible = useCallback(() => {
    if (trackA === "cinema_finish") return;
    setTrackB((prevB) => (prevB === "cinema_finish" ? prevB : "cinema_finish"));
  }, [trackA]);

  const labDirty = useMemo(() => {
    return (
      Math.abs(labConfig.cas_sharpness - labBaseline.cas_sharpness) > 1e-5 ||
      Math.abs(labConfig.soft_toe - labBaseline.soft_toe) > 1e-6 ||
      Math.abs(labConfig.filmic_contrast - labBaseline.filmic_contrast) > 1e-5 ||
      Math.abs(labConfig.temperature - labBaseline.temperature) > 1e-5 ||
      Math.abs(labConfig.oklab_vibrance - labBaseline.oklab_vibrance) > 1e-5 ||
      Math.abs(labConfig.grain_strength_luma - labBaseline.grain_strength_luma) > 1e-6 ||
      Math.abs(labConfig.halation_strength - labBaseline.halation_strength) > 1e-5 ||
      Math.abs(labConfig.lut_blend - labBaseline.lut_blend) > 1e-5 ||
      Math.abs(labConfig.dehaze_strength - labBaseline.dehaze_strength) > 1e-5 ||
      Math.abs(labConfig.glow_shield - labBaseline.glow_shield) > 1e-5 ||
      Math.abs(labConfig.skin_recovery - labBaseline.skin_recovery) > 1e-5 ||
      Math.abs(labConfig.depth_sculpt - labBaseline.depth_sculpt) > 1e-5
    );
  }, [labConfig, labBaseline]);

  const resolveFactoryDefaults = useCallback(
    (presetName: CinemaFinishPresetName) => {
      const spec =
        CINEMA_FINISH_PRESETS.find((p) => p.name === presetName) ??
        CINEMA_FINISH_PRESETS[0];
      const apiPreset = factoryFinishPresets.find(
        (p) => p.preset_name === spec.name || p.name === spec.name
      );
      const pick = (key: keyof LabNumericParams): number => {
        const apiVal = apiPreset?.[key];
        return typeof apiVal === "number" ? apiVal : spec.defaults[key];
      };
      return {
        name: spec.name,
        intelligence_level: spec.intelligence_level ?? "analytic_v1",
        values: {
          cas_sharpness: pick("cas_sharpness"),
          soft_toe: pick("soft_toe"),
          filmic_contrast: pick("filmic_contrast"),
          temperature: pick("temperature"),
          oklab_vibrance: pick("oklab_vibrance"),
          grain_strength_luma: pick("grain_strength_luma"),
          halation_strength: pick("halation_strength"),
          lut_blend: pick("lut_blend"),
          dehaze_strength: pick("dehaze_strength"),
          glow_shield: pick("glow_shield"),
          skin_recovery: pick("skin_recovery"),
          depth_sculpt: pick("depth_sculpt"),
        },
      };
    },
    [factoryFinishPresets]
  );

  const applyLabPreset = useCallback(
    (presetName: CinemaFinishPresetName, autoShow = true) => {
      const resolved = resolveFactoryDefaults(presetName);
      setLabConfig((prev) => ({
        ...prev,
        ...resolved.values,
        preset: resolved.name,
        intelligence_level: resolved.intelligence_level,
      }));
      setLabSelectedCustomId(null);
      setLabSelectedLabel(resolved.name);
      setLabBaseline(resolved.values);
      if (autoShow) ensureCinemaTrackVisible();
    },
    [resolveFactoryDefaults, ensureCinemaTrackVisible]
  );

  const applyCustomPreset = useCallback(
    (custom: CustomCinemaFinishPreset, autoShow = true) => {
      const base = resolveFactoryDefaults(custom.base_preset);
      const ov = custom.overrides || {};
      const pick = (key: keyof LabNumericParams): number => {
        if (typeof ov[key] === "number") return ov[key] as number;
        if (typeof custom[key] === "number") return custom[key] as number;
        return base.values[key];
      };
      const nextVals: LabNumericParams = {
        cas_sharpness: pick("cas_sharpness"),
        soft_toe: pick("soft_toe"),
        filmic_contrast: pick("filmic_contrast"),
        temperature: pick("temperature"),
        oklab_vibrance: pick("oklab_vibrance"),
        grain_strength_luma: pick("grain_strength_luma"),
        halation_strength: pick("halation_strength"),
        lut_blend: pick("lut_blend"),
        dehaze_strength: pick("dehaze_strength"),
        glow_shield: pick("glow_shield"),
        skin_recovery: pick("skin_recovery"),
        depth_sculpt: pick("depth_sculpt"),
      };
      setLabConfig((prev) => ({
        ...prev,
        ...nextVals,
        preset: base.name,
        intelligence_level:
          ov.intelligence_level ??
          custom.intelligence_level ??
          base.intelligence_level,
      }));
      setLabSelectedCustomId(custom.preset_id);
      setLabSelectedLabel(custom.name);
      setLabBaseline(nextVals);
      if (autoShow) ensureCinemaTrackVisible();
    },
    [resolveFactoryDefaults, ensureCinemaTrackVisible]
  );

  useEffect(() => {
    if (
      labSelectedCustomId &&
      !customFinishPresets.some((p) => p.preset_id === labSelectedCustomId)
    ) {
      applyLabPreset("Micro-Detalle CAS + Cine", false);
    }
  }, [labSelectedCustomId, customFinishPresets, applyLabPreset]);

  const handleSaveProfile = useCallback(
    async (targetName: string) => {
      const numericValues: LabNumericParams = {
        cas_sharpness: Number(labConfig.cas_sharpness.toFixed(4)),
        soft_toe: Number(labConfig.soft_toe.toFixed(5)),
        filmic_contrast: Number(labConfig.filmic_contrast.toFixed(4)),
        temperature: Number(labConfig.temperature.toFixed(4)),
        oklab_vibrance: Number(labConfig.oklab_vibrance.toFixed(4)),
        grain_strength_luma: Number(labConfig.grain_strength_luma.toFixed(4)),
        halation_strength: Number(labConfig.halation_strength.toFixed(4)),
        lut_blend: Number(labConfig.lut_blend.toFixed(4)),
        dehaze_strength: Number(labConfig.dehaze_strength.toFixed(4)),
        glow_shield: Number(labConfig.glow_shield.toFixed(4)),
        skin_recovery: Number(labConfig.skin_recovery.toFixed(4)),
        depth_sculpt: Number(labConfig.depth_sculpt.toFixed(4)),
      };
      const saved = await onSaveCustomFinishPreset({
        name: targetName,
        base_preset: labConfig.preset,
        overrides: {
          ...numericValues,
          intelligence_level: labConfig.intelligence_level,
        },
      });
      setLabSelectedCustomId(saved.preset_id);
      setLabSelectedLabel(saved.name);
      setLabBaseline(numericValues);
    },
    [labConfig, onSaveCustomFinishPreset]
  );

  const loadQaReport = useCallback(async (songId: string, force = false) => {
    if (!songId) return;
    const request = ++qaRequestRef.current;
    setQaLoading(true);
    setQaError(null);
    try {
      const url = `/api/qa/${encodeURIComponent(songId)}/report${
        force ? "?force=true" : ""
      }`;
      const report = await apiRequest<QAReport>(url);
      if (request !== qaRequestRef.current) return;
      setQaReport(report);
      setActiveFrame((prev) =>
        Math.min(prev, Math.max(0, (report.atoms.nb_read_packets || 1) - 1))
      );
    } catch (err) {
      if (request !== qaRequestRef.current) return;
      setQaError(
        err instanceof Error ? err.message : "No se pudo generar el reporte QA."
      );
      setQaReport(null);
    } finally {
      if (request === qaRequestRef.current) setQaLoading(false);
    }
  }, []);

  useEffect(() => {
    selectedSongRef.current = selectedSongId;
    qaRequestRef.current += 1;
    setQaReport(null);
    if (!selectedSongId) {
      setQaLoading(false);
      return;
    }
    setActiveFrame(0);
    void loadQaReport(selectedSongId, false);
    return () => {
      selectedSongRef.current = "";
      qaRequestRef.current += 1;
    };
  }, [selectedSongId, loadQaReport]);

  const handleRefreshViewerFull = useCallback(async () => {
    if (!selectedSongId) return;
    setRefreshingViewer(true);
    try {
      await apiRequest(
        `/api/viewer/cache/clear?song_id=${encodeURIComponent(selectedSongId)}`,
        { method: "POST" }
      );
      if (selectedSongRef.current !== selectedSongId) return;
      canvasHandleRef.current?.clearLocalCacheKeepingDisplayed();
      setCacheBuster((prev) => prev + 1);
      await loadQaReport(selectedSongId, true);
    } finally {
      setRefreshingViewer(false);
    }
  }, [selectedSongId, loadQaReport]);

  const totalFrames = Math.max(1, qaReport?.atoms.nb_read_packets ?? 129);
  const fpsFloat =
    qaReport?.atoms.fps_float && qaReport.atoms.fps_float > 0
      ? qaReport.atoms.fps_float
      : 30000 / 1001;
  const canaryOffsetSec =
    qaReport?.canary_start_sec ?? activeEntry?.canaryStartSec ?? 0;

  // Keyboard frame-stepping (ArrowLeft / ArrowRight, Shift = ±10f) + Esc to exit Zen
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && zenMode) {
        e.preventDefault();
        onExitZenMode();
        return;
      }
      const target = e.target as HTMLElement | null;
      if (target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        const step = e.shiftKey ? 10 : 1;
        setActiveFrame((prev) => Math.max(0, prev - step));
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        const step = e.shiftKey ? 10 : 1;
        setActiveFrame((prev) => Math.min(totalFrames - 1, prev + step));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [totalFrames, zenMode, onExitZenMode]);

  const appliedFinishProfileName = useMemo<string | null>(() => {
    const candidates = [
      qaReport?.telemetry?.cinema_finish_profile_name,
      qaReport?.telemetry?.cinema_finish_preset,
      activeEntry?.song.telemetry?.cinema_finish_profile_name,
      activeEntry?.song.telemetry?.cinema_finish_preset,
      activeEntry?.batch.cinema_finish_preset,
    ];
    for (const candidate of candidates) {
      if (typeof candidate !== "string") continue;
      const trimmed = candidate.trim();
      if (!trimmed) continue;
      const customMatch = customFinishPresets.find(
        (p) => p.preset_id === trimmed || p.name === trimmed
      );
      const resolved = customMatch ? customMatch.name : trimmed;
      if (resolved === ARCHIVAL_BYPASS_PRESET_NAME) return null;
      return resolved;
    }
    return null;
  }, [qaReport, activeEntry, customFinishPresets]);

  const masterTrackLabel = appliedFinishProfileName
    ? `Master 10-bit · ${appliedFinishProfileName}`
    : "Master SeedVR2 (Sin acabado extra)";

  const alerts = qaReport?.alerts ?? [];

  const handleJumpToAlert = useCallback(
    (alert: QAClickableAlert) => {
      const clamped = Math.max(0, Math.min(totalFrames - 1, alert.frame));
      setActiveFrame(clamped);
    },
    [totalFrames]
  );

  const handleJumpNextSeam = useCallback(() => {
    if (alerts.length === 0) return;
    const sorted = [...alerts].sort((a, b) => a.frame - b.frame);
    const next = sorted.find((a) => a.frame > activeFrame) ?? sorted[0];
    handleJumpToAlert(next);
  }, [alerts, activeFrame, handleJumpToAlert]);

  // Empty State
  if (completedSongs.length === 0) {
    return (
      <div className="section-enter space-y-4">
        <GlassCard variant="panel" accentBar padding="md">
          <div className="flex items-center gap-2.5">
            <h1
              className="font-display text-lg font-bold tracking-tight"
              style={{ color: "var(--text-strong)" }}
            >
              Laboratorio QA y Visor A/B
            </h1>
            <span className="gemini-gradient-badge">EXP-06 · ADR-09</span>
          </div>
        </GlassCard>

        <GlassCard variant="panel" padding="lg" className="py-12 text-center">
          <div
            className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl"
            style={{
              background: "var(--accent-soft-bg)",
              color: "var(--accent-blue)",
              border: "1px solid var(--border-accent)",
            }}
          >
            <svg
              viewBox="0 0 24 24"
              className="h-6 w-6"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M12 3v18M4 7h6v10H4zM14 7h6v10h-6z" />
            </svg>
          </div>
          <h2
            className="font-display mt-4 text-lg font-bold"
            style={{ color: "var(--text-strong)" }}
          >
            Sin masters descargados para inspección
          </h2>
          <p
            className="mx-auto mt-1.5 max-w-md text-xs leading-relaxed"
            style={{ color: "var(--text-secondary)" }}
          >
            Cuando completes un Canario 129f o una masterización 10-bit en Modal y se descargue
            el MP4 sellado, aparecerá aquí listo para auditoría QA, Acabado Cine en vivo y
            subtítulos Deepgram Nova-3.
          </p>
          <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
            <StudioButton variant="primary" size="md" onClick={onGoToMonitor}>
              Ir al Monitor en Vivo
            </StudioButton>
            <StudioButton variant="secondary" size="md" onClick={onGoToMastering}>
              Configurar Masterización
            </StudioButton>
          </div>
        </GlassCard>
      </div>
    );
  }

  // Zen Mode: render only SplitWipeCanvas full-screen
  if (zenMode) {
    return (
      <SplitWipeCanvas
        songId={selectedSongId}
        activeFrame={activeFrame}
        totalFrames={totalFrames}
        fpsFloat={fpsFloat}
        canaryOffsetSec={canaryOffsetSec}
        cacheBuster={cacheBuster}
        refreshingViewer={refreshingViewer}
        masterTrackLabel={masterTrackLabel}
        trackA={trackA}
        trackB={trackB}
        onChangeTrackA={setTrackA}
        onChangeTrackB={setTrackB}
        onChangeFrame={setActiveFrame}
        labConfig={labConfig}
        labDirty={labDirty}
        labSelectedLabel={labSelectedLabel}
        onLabBusyChange={setLabBusy}
        onLabErrorChange={setLabError}
        onDepthBackendChange={setLabDepthBackend}
        alerts={alerts}
        onJumpNextSeam={handleJumpNextSeam}
        zenMode={true}
        onToggleZenMode={onToggleZenMode}
        canvasHandleRef={canvasHandleRef}
      />
    );
  }

  return (
    <div className="section-enter space-y-3.5">
      {/* Compact Single-Line QA Cockpit Header */}
      <GlassCard variant="panel" accentBar padding="sm" className="exec-stagger-1">
        <div className="flex flex-wrap items-center justify-between gap-2.5 px-1">
          <div className="flex items-center gap-2.5">
            <h1
              className="font-display text-lg font-bold tracking-tight"
              style={{ color: "var(--text-strong)" }}
            >
              Laboratorio QA y Visor A/B
            </h1>
            <span className="gemini-gradient-badge">EXP-06 · ADR-09</span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Seleccionar canción completada para QA"
              value={selectedSongId}
              onChange={(e) => {
                setConfirmRemoveQA(false);
                setSelectedSongId(e.target.value);
              }}
              className="studio-input h-8 min-w-[200px] max-w-[320px] py-1 text-xs font-medium"
            >
              {completedSongs.map((item) => (
                <option key={item.song.id} value={item.song.id}>
                  {item.label} · {item.isCanary ? "Canario 129f" : "Master"}
                  {item.canaryStartSec > 0
                    ? ` (${formatTimecodeMs(item.canaryStartSec)})`
                    : ""}{" "}
                  · {item.batch.name}
                </option>
              ))}
            </select>

            <StudioButton
              variant="primary"
              size="sm"
              disabled={refreshingViewer || !selectedSongId}
              onClick={() => void handleRefreshViewerFull()}
              title="Purga caché RAM del servidor y recarga A + B atómicamente junto con el semáforo QA"
            >
              {refreshingViewer ? "Actualizando..." : "Actualizar A+B"}
            </StudioButton>

            <StudioButton
              variant="secondary"
              size="sm"
              disabled={qaLoading || !selectedSongId}
              onClick={() => void loadQaReport(selectedSongId, true)}
            >
              {qaLoading ? "Auditando..." : "Re-auditar QA"}
            </StudioButton>

            <StudioButton
              variant="secondary"
              size="sm"
              onClick={onToggleZenMode}
              title="Expandir visor 10-bit a pantalla completa (Atajo: F)"
            >
              Modo Zen [F]
            </StudioButton>

            {activeEntry?.song.output_mp4_path && (
              <StudioButton
                variant="secondary"
                size="sm"
                onClick={() => void onRevealPath(activeEntry.song.output_mp4_path!)}
              >
                Abrir carpeta
              </StudioButton>
            )}

            {!confirmRemoveQA ? (
              <StudioButton
                variant="secondary"
                size="sm"
                disabled={!selectedSongId}
                onClick={() => setConfirmRemoveQA(true)}
                title="Despeja esta entrega del selector QA sin borrar los videos de disco"
              >
                Quitar
              </StudioButton>
            ) : (
              <div
                className="inline-flex items-center gap-1.5 rounded-xl px-2 py-0.5"
                style={{
                  background: "var(--accent-indigo-soft-bg)",
                  border: "1px solid var(--border-accent)",
                }}
              >
                <span
                  className="text-[11px] font-medium"
                  style={{ color: "var(--text-strong)" }}
                >
                  ¿Quitar?
                </span>
                <StudioButton
                  variant="primary"
                  size="xs"
                  onClick={async () => {
                    const target = selectedSongId;
                    setConfirmRemoveQA(false);
                    if (target) await onDeleteQAEntry(target);
                  }}
                >
                  Sí
                </StudioButton>
                <StudioButton
                  variant="secondary"
                  size="xs"
                  onClick={() => setConfirmRemoveQA(false)}
                >
                  No
                </StudioButton>
              </div>
            )}
          </div>
        </div>
      </GlassCard>

      {/* Main 2-Column Layout: Left (8/12) Canvas + Right (4/12) 3-Tab Inspector */}
      <div className="grid items-start gap-4 xl:grid-cols-12">
        <div className="exec-stagger-2 xl:col-span-8">
          <SplitWipeCanvas
            songId={selectedSongId}
            activeFrame={activeFrame}
            totalFrames={totalFrames}
            fpsFloat={fpsFloat}
            canaryOffsetSec={canaryOffsetSec}
            cacheBuster={cacheBuster}
            refreshingViewer={refreshingViewer}
            masterTrackLabel={masterTrackLabel}
            trackA={trackA}
            trackB={trackB}
            onChangeTrackA={setTrackA}
            onChangeTrackB={setTrackB}
            onChangeFrame={setActiveFrame}
            labConfig={labConfig}
            labDirty={labDirty}
            labSelectedLabel={labSelectedLabel}
            onLabBusyChange={setLabBusy}
            onLabErrorChange={setLabError}
            onDepthBackendChange={setLabDepthBackend}
            alerts={alerts}
            onJumpNextSeam={handleJumpNextSeam}
            zenMode={false}
            onToggleZenMode={onToggleZenMode}
            canvasHandleRef={canvasHandleRef}
          />
        </div>

        {/* Right Inspector Panel with 3 Tabs */}
        <div className="exec-stagger-3 xl:col-span-4">
          <GlassCard variant="panel" padding="md" className="space-y-3.5">
            <div
              className="segmented-track grid w-full grid-cols-3"
              role="tablist"
              aria-label="Inspector QA"
            >
              {(
                [
                  { id: "audit" as InspectorTab, label: "Auditoría" },
                  { id: "finish_lab" as InspectorTab, label: "Acabado Cine" },
                  { id: "subtitles" as InspectorTab, label: "Subtítulos" },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={inspectorTab === tab.id}
                  onClick={() => setInspectorTab(tab.id)}
                  className={`segmented-item px-2 py-1.5 text-[11px] font-semibold ${
                    inspectorTab === tab.id ? "segmented-item-active" : ""
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {inspectorTab === "audit" && (
              <ForensicAuditPanel
                qaReport={qaReport}
                qaLoading={qaLoading}
                qaError={qaError}
                activeFrame={activeFrame}
                song={activeEntry?.song ?? null}
                batch={activeEntry?.batch ?? null}
                onJumpToAlert={handleJumpToAlert}
              />
            )}

            {inspectorTab === "finish_lab" && (
              <LiveFinishLab
                config={labConfig}
                labDirty={labDirty}
                labSelectedCustomId={labSelectedCustomId}
                labSelectedLabel={labSelectedLabel}
                labDepthBackend={labDepthBackend}
                labBusy={labBusy}
                labError={labError}
                cinemaTrackVisible={cinemaTrackVisible}
                customFinishPresets={customFinishPresets}
                onApplyFactoryPreset={(name) => applyLabPreset(name, true)}
                onApplyCustomPreset={(custom) => applyCustomPreset(custom, true)}
                onUpdateNumericParam={(key, val) =>
                  setLabConfig((prev) => ({ ...prev, [key]: val }))
                }
                onChangeIntelligenceLevel={(lvl: IntelligenceLevel) =>
                  setLabConfig((prev) => ({ ...prev, intelligence_level: lvl }))
                }
                onToggleDebugMask={() =>
                  setLabConfig((prev) => {
                    const next = !prev.debug_mask;
                    if (next) ensureCinemaTrackVisible();
                    return { ...prev, debug_mask: next };
                  })
                }
                onResetPreset={() => {
                  const activeCustom = labSelectedCustomId
                    ? customFinishPresets.find(
                        (c) => c.preset_id === labSelectedCustomId
                      )
                    : null;
                  if (activeCustom) {
                    applyCustomPreset(activeCustom, true);
                  } else {
                    applyLabPreset(labConfig.preset, true);
                  }
                  setLabConfig((prev) => ({ ...prev, debug_mask: false }));
                }}
                onRefineFull={() => canvasHandleRef.current?.scheduleFullRefine()}
                onSliderRelease={() =>
                  canvasHandleRef.current?.handleSliderRelease()
                }
                onSaveProfile={handleSaveProfile}
                onDeleteCustomPreset={async (presetId) => {
                  try {
                    await onDeleteCustomFinishPreset(presetId);
                  } catch (err) {
                    setLabError(
                      err instanceof Error
                        ? err.message
                        : "No se pudo eliminar el perfil."
                    );
                  }
                }}
                onEnsureCinemaVisible={ensureCinemaTrackVisible}
              />
            )}

            {inspectorTab === "subtitles" && (
              <SubtitlesPanel
                songId={selectedSongId || null}
                onRevealPath={onRevealPath}
              />
            )}
          </GlassCard>
        </div>
      </div>
    </div>
  );
}
