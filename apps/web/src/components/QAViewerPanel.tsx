import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  apiFetchBlob,
  apiFetchBlobWithHeaders,
  apiRequest,
  fetchSongSubtitles,
  generateSongSubtitles,
} from "../lib/api";
import {
  CINEMA_FINISH_PRESETS,
  type AudioSyncReport,
  type BatchDetail,
  type CinemaFinishApiPreset,
  type CinemaFinishOverrides,
  type CinemaFinishPresetName,
  type CustomCinemaFinishPreset,
  type IntelligenceLevel,
  type MpvActionResult,
  type QAClickableAlert,
  type QAReport,
  type QAVerdict,
  type SongRecord,
  type SongSubtitlesResponse,
} from "../types/studio";

type ViewMode = "split" | "side_by_side" | "diff_x4";
type LoupeZoom = 0 | 2 | 4;
type TrackSource = "premaster" | "master" | "cinema_finish";
type PreviewQuality = "fast" | "full";
type LabTab = "inteligencia_3d" | "color_cine" | "detalle_grano" | "todos";

interface CommittedPair {
  songId: string;
  frame: number;
  trackA: TrackSource;
  trackB: TrackSource;
  bmpA: ImageBitmap | null;
  bmpB: ImageBitmap | null;
  ownedA: boolean;
  ownedB: boolean;
}

const ARCHIVAL_BYPASS_PRESET_NAME = "Archival Puro (Bypass 100%)";

interface CompletedSongOption {
  song: SongRecord;
  batch: BatchDetail;
  label: string;
  isCanary: boolean;
  canaryStartSec: number;
}

interface QAViewerPanelProps {
  batches: BatchDetail[];
  initialSongId?: string | null;
  factoryFinishPresets: CinemaFinishApiPreset[];
  customFinishPresets: CustomCinemaFinishPreset[];
  onSaveCustomFinishPreset: (payload: {
    name: string;
    base_preset: CinemaFinishPresetName;
    overrides: CinemaFinishOverrides;
  }) => Promise<CustomCinemaFinishPreset>;
  onDeleteCustomFinishPreset: (presetId: string) => Promise<void>;
  onDeleteQAEntry: (songId: string) => Promise<void>;
  onRevealPath: (localPath: string) => Promise<void>;
  onGoToMonitor: () => void;
}

function formatTimecodeMs(seconds: number): string {
  const safe = Math.max(0, seconds);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  const whole = Math.floor(rem);
  const ms = Math.round((rem - whole) * 1000);
  return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${String(
    Math.min(999, ms)
  ).padStart(3, "0")}`;
}

function verdictStyle(verdict: QAVerdict): {
  bg: string;
  fg: string;
  border: string;
  label: string;
} {
  if (verdict === "PASS") {
    return {
      bg: "var(--accent-cyan-soft-bg)",
      fg: "var(--accent-cyan)",
      border: "var(--glass-card-active-border)",
      label: "PASS · CERTIFICADO",
    };
  }
  if (verdict === "WARN") {
    return {
      bg: "var(--accent-indigo-soft-bg)",
      fg: "var(--accent-indigo)",
      border: "var(--border-accent)",
      label: "WARN · REVISION",
    };
  }
  return {
    bg: "var(--inverse-bg)",
    fg: "var(--inverse-fg)",
    border: "var(--inverse-border)",
    label: "FAIL · BLOQUEADO",
  };
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let val = bytes;
  let u = 0;
  while (val >= 1024 && u < units.length - 1) {
    val /= 1024;
    u += 1;
  }
  return `${val.toFixed(u >= 2 ? 2 : 0)} ${units[u]}`;
}

const DEPTH_BACKEND_SHORT_LABELS: Record<string, string> = {
  video_depth_anything_small_fp16: "Depth-Small FP16",
  video_depth_anything_small_fp32: "Depth-Small FP32",
  video_depth_anything_small_onnx: "Depth-Small ONNX",
  birefnet_lite_matting: "BiRefNet Lite",
  birefnet_lite_matting_onnx: "BiRefNet ONNX",
  yunet_mit: "YuNet",
  bisenet_mit: "BiSeNet",
  yunet_bisenet_mit: "YuNet+BiSeNet",
  onnx_depth_v2_small: "Depth-V2 ONNX",
  onnx_modnet: "MODNet ONNX",
  modnet: "MODNet",
  analytic_v1: "Analitico v1",
};

function formatDepthBackendLabel(raw: string): string {
  const cleaned = raw.trim();
  if (!cleaned) return "N/A";
  if (DEPTH_BACKEND_SHORT_LABELS[cleaned]) {
    return DEPTH_BACKEND_SHORT_LABELS[cleaned];
  }
  return cleaned
    .split("+")
    .map((part) => {
      const key = part.trim();
      return DEPTH_BACKEND_SHORT_LABELS[key] ?? key;
    })
    .join(" + ");
}

export function QAViewerPanel({
  batches,
  initialSongId,
  factoryFinishPresets,
  customFinishPresets,
  onSaveCustomFinishPreset,
  onDeleteCustomFinishPreset,
  onDeleteQAEntry,
  onRevealPath,
  onGoToMonitor,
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
    if (initialSongId && completedSongs.some((item) => item.song.id === initialSongId)) {
      return initialSongId;
    }
    return completedSongs[0]?.song.id ?? "";
  });

  useEffect(() => {
    if (initialSongId && completedSongs.some((item) => item.song.id === initialSongId)) {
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

  const [qaReport, setQaReport] = useState<QAReport | null>(null);
  const [qaLoading, setQaLoading] = useState(false);
  const [qaError, setQaError] = useState<string | null>(null);

  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [trackA, setTrackA] = useState<TrackSource>("premaster");
  const [trackB, setTrackB] = useState<TrackSource>("master");
  const [splitRatio, setSplitRatio] = useState<number>(0.5);
  const [loupeZoom, setLoupeZoom] = useState<LoupeZoom>(2);
  const [loupePos, setLoupePos] = useState<{ x: number; y: number } | null>(null);
  const [loupePinned, setLoupePinned] = useState(false);

  const [activeFrame, setActiveFrame] = useState(0);
  const [cacheBuster, setCacheBuster] = useState(0);
  const [refreshingViewer, setRefreshingViewer] = useState(false);
  const [confirmRemoveQA, setConfirmRemoveQA] = useState(false);
  const [frameBusy, setFrameBusy] = useState(false);
  const [frameError, setFrameError] = useState<string | null>(null);
  const [premasterMissing, setPremasterMissing] = useState(false);

  const [mpvStatus, setMpvStatus] = useState<MpvActionResult | null>(null);
  const [mpvBusy, setMpvBusy] = useState(false);

  // On-demand Deepgram Nova-3 Subtitles (.SRT / .VTT)
  const [subtitles, setSubtitles] = useState<SongSubtitlesResponse | null>(null);
  const [subtitleLang, setSubtitleLang] = useState<"es" | "multi">("es");
  const [subtitlesLoading, setSubtitlesLoading] = useState(false);
  const [subtitlesBusy, setSubtitlesBusy] = useState(false);
  const [subtitlesError, setSubtitlesError] = useState<string | null>(null);

  useEffect(() => {
    const songId = activeEntry?.song.id;
    if (!songId) {
      setSubtitles(null);
      setSubtitlesError(null);
      return;
    }
    let cancelled = false;
    setSubtitlesLoading(true);
    setSubtitlesError(null);
    fetchSongSubtitles(songId)
      .then((res) => {
        if (cancelled) return;
        setSubtitles(res);
      })
      .catch(() => {
        if (cancelled) return;
        setSubtitles(null);
      })
      .finally(() => {
        if (!cancelled) setSubtitlesLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeEntry?.song.id]);

  const handleGenerateSubtitles = async () => {
    if (!activeEntry?.song.id) return;
    setSubtitlesBusy(true);
    setSubtitlesError(null);
    try {
      const res = await generateSongSubtitles(activeEntry.song.id, {
        language: subtitleLang,
        model: "nova-3",
        formats: ["srt", "vtt"],
      });
      setSubtitles(res);
    } catch (err) {
      if (err instanceof ApiError) {
        setSubtitlesError(err.message);
      } else {
        setSubtitlesError("No se pudieron generar los subtitulos con Deepgram Nova-3.");
      }
    } finally {
      setSubtitlesBusy(false);
    }
  };

  // Live ADR-08 + ADR-09 Cinema Finish Lab ($0.00 local preview)
  const [labTab, setLabTab] = useState<LabTab>("inteligencia_3d");
  const [labPreset, setLabPreset] = useState<CinemaFinishPresetName>(
    "Micro-Detalle CAS + Cine"
  );
  const [labSelectedCustomId, setLabSelectedCustomId] = useState<string | null>(null);
  const [labSelectedLabel, setLabSelectedLabel] = useState<string>("Micro-Detalle CAS + Cine");
  const [labCas, setLabCas] = useState<number>(0.48);
  const [labSoftToe, setLabSoftToe] = useState<number>(0.003);
  const [labContrast, setLabContrast] = useState<number>(1.07);
  const [labTemperature, setLabTemperature] = useState<number>(0.0);
  const [labVibrance, setLabVibrance] = useState<number>(0.12);
  const [labGrain, setLabGrain] = useState<number>(0.011);
  const [labHalation, setLabHalation] = useState<number>(0.05);
  const [labLutBlend, setLabLutBlend] = useState<number>(0.0);
  const [labDehaze, setLabDehaze] = useState<number>(0.26);
  const [labGlowShield, setLabGlowShield] = useState<number>(0.75);
  const [labSkinRecovery, setLabSkinRecovery] = useState<number>(0.28);
  const [labDepthSculpt, setLabDepthSculpt] = useState<number>(0.3);
  const [labBaseline, setLabBaseline] = useState({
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
  });
  const [labDebugMask, setLabDebugMask] = useState<boolean>(false);
  const [labIntelligenceLevel, setLabIntelligenceLevel] = useState<IntelligenceLevel>("analytic_v1");
  const [labDepthBackend, setLabDepthBackend] = useState<string>("analytic_v1");
  const [labBusy, setLabBusy] = useState<boolean>(false);
  const [labError, setLabError] = useState<string | null>(null);
  const [labRenderedQuality, setLabRenderedQuality] = useState<PreviewQuality>("fast");
  const [labRenderMs, setLabRenderMs] = useState<number | null>(null);

  // Inline custom preset save state
  const [saveDialogOpen, setSaveDialogOpen] = useState<boolean>(false);
  const [saveNameInput, setSaveNameInput] = useState<string>("");
  const [saveBusy, setSaveBusy] = useState<boolean>(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  const labDirty = useMemo(() => {
    return (
      Math.abs(labCas - labBaseline.cas_sharpness) > 1e-5 ||
      Math.abs(labSoftToe - labBaseline.soft_toe) > 1e-6 ||
      Math.abs(labContrast - labBaseline.filmic_contrast) > 1e-5 ||
      Math.abs(labTemperature - labBaseline.temperature) > 1e-5 ||
      Math.abs(labVibrance - labBaseline.oklab_vibrance) > 1e-5 ||
      Math.abs(labGrain - labBaseline.grain_strength_luma) > 1e-6 ||
      Math.abs(labHalation - labBaseline.halation_strength) > 1e-5 ||
      Math.abs(labLutBlend - labBaseline.lut_blend) > 1e-5 ||
      Math.abs(labDehaze - labBaseline.dehaze_strength) > 1e-5 ||
      Math.abs(labGlowShield - labBaseline.glow_shield) > 1e-5 ||
      Math.abs(labSkinRecovery - labBaseline.skin_recovery) > 1e-5 ||
      Math.abs(labDepthSculpt - labBaseline.depth_sculpt) > 1e-5
    );
  }, [
    labCas,
    labSoftToe,
    labContrast,
    labTemperature,
    labVibrance,
    labGrain,
    labHalation,
    labLutBlend,
    labDehaze,
    labGlowShield,
    labSkinRecovery,
    labDepthSculpt,
    labBaseline,
  ]);

  const cinemaTrackVisible = trackA === "cinema_finish" || trackB === "cinema_finish";

  const ensureCinemaTrackVisible = useCallback(() => {
    if (trackA === "cinema_finish") return;
    setTrackB((prevB) => {
      if (prevB === "cinema_finish") return prevB;
      return "cinema_finish";
    });
  }, [trackA]);

  const resolveFactoryDefaults = useCallback(
    (presetName: CinemaFinishPresetName) => {
      const spec =
        CINEMA_FINISH_PRESETS.find((p) => p.name === presetName) ?? CINEMA_FINISH_PRESETS[0];
      const apiPreset = factoryFinishPresets.find(
        (p) => p.preset_name === spec.name || p.name === spec.name
      );
      return {
        name: spec.name,
        values: {
          cas_sharpness:
            typeof apiPreset?.cas_sharpness === "number"
              ? apiPreset.cas_sharpness
              : spec.defaults.cas_sharpness,
          soft_toe:
            typeof apiPreset?.soft_toe === "number"
              ? apiPreset.soft_toe
              : spec.defaults.soft_toe,
          filmic_contrast:
            typeof apiPreset?.filmic_contrast === "number"
              ? apiPreset.filmic_contrast
              : spec.defaults.filmic_contrast,
          temperature:
            typeof apiPreset?.temperature === "number"
              ? apiPreset.temperature
              : spec.defaults.temperature,
          oklab_vibrance:
            typeof apiPreset?.oklab_vibrance === "number"
              ? apiPreset.oklab_vibrance
              : spec.defaults.oklab_vibrance,
          grain_strength_luma:
            typeof apiPreset?.grain_strength_luma === "number"
              ? apiPreset.grain_strength_luma
              : spec.defaults.grain_strength_luma,
          halation_strength:
            typeof apiPreset?.halation_strength === "number"
              ? apiPreset.halation_strength
              : spec.defaults.halation_strength,
          lut_blend:
            typeof apiPreset?.lut_blend === "number"
              ? apiPreset.lut_blend
              : spec.defaults.lut_blend,
          dehaze_strength:
            typeof apiPreset?.dehaze_strength === "number"
              ? apiPreset.dehaze_strength
              : spec.defaults.dehaze_strength,
          glow_shield:
            typeof apiPreset?.glow_shield === "number"
              ? apiPreset.glow_shield
              : spec.defaults.glow_shield,
          skin_recovery:
            typeof apiPreset?.skin_recovery === "number"
              ? apiPreset.skin_recovery
              : spec.defaults.skin_recovery,
          depth_sculpt:
            typeof apiPreset?.depth_sculpt === "number"
              ? apiPreset.depth_sculpt
              : spec.defaults.depth_sculpt,
        },
      };
    },
    [factoryFinishPresets]
  );

  const applyLabPreset = useCallback(
    (presetName: CinemaFinishPresetName, autoShow = true) => {
      const resolved = resolveFactoryDefaults(presetName);
      const v = resolved.values;
      setLabPreset(resolved.name);
      setLabSelectedCustomId(null);
      setLabSelectedLabel(resolved.name);
      setLabCas(v.cas_sharpness);
      setLabSoftToe(v.soft_toe);
      setLabContrast(v.filmic_contrast);
      setLabTemperature(v.temperature);
      setLabVibrance(v.oklab_vibrance);
      setLabGrain(v.grain_strength_luma);
      setLabHalation(v.halation_strength);
      setLabLutBlend(v.lut_blend);
      setLabDehaze(v.dehaze_strength);
      setLabGlowShield(v.glow_shield);
      setLabSkinRecovery(v.skin_recovery);
      setLabDepthSculpt(v.depth_sculpt);
      const specMatch = CINEMA_FINISH_PRESETS.find((p) => p.name === resolved.name);
      setLabIntelligenceLevel(specMatch?.intelligence_level ?? "analytic_v1");
      setLabBaseline(v);
      setSaveDialogOpen(false);
      setSaveError(null);
      if (autoShow) {
        ensureCinemaTrackVisible();
      }
    },
    [resolveFactoryDefaults, ensureCinemaTrackVisible]
  );

  const applyCustomPreset = useCallback(
    (custom: CustomCinemaFinishPreset, autoShow = true) => {
      const base = resolveFactoryDefaults(custom.base_preset);
      const ov = custom.overrides || {};
      const next = {
        cas_sharpness:
          typeof ov.cas_sharpness === "number"
            ? ov.cas_sharpness
            : typeof custom.cas_sharpness === "number"
            ? custom.cas_sharpness
            : base.values.cas_sharpness,
        soft_toe:
          typeof ov.soft_toe === "number"
            ? ov.soft_toe
            : typeof custom.soft_toe === "number"
            ? custom.soft_toe
            : base.values.soft_toe,
        filmic_contrast:
          typeof ov.filmic_contrast === "number"
            ? ov.filmic_contrast
            : typeof custom.filmic_contrast === "number"
            ? custom.filmic_contrast
            : base.values.filmic_contrast,
        temperature:
          typeof ov.temperature === "number"
            ? ov.temperature
            : typeof custom.temperature === "number"
            ? custom.temperature
            : base.values.temperature,
        oklab_vibrance:
          typeof ov.oklab_vibrance === "number"
            ? ov.oklab_vibrance
            : typeof custom.oklab_vibrance === "number"
            ? custom.oklab_vibrance
            : base.values.oklab_vibrance,
        grain_strength_luma:
          typeof ov.grain_strength_luma === "number"
            ? ov.grain_strength_luma
            : typeof custom.grain_strength_luma === "number"
            ? custom.grain_strength_luma
            : base.values.grain_strength_luma,
        halation_strength:
          typeof ov.halation_strength === "number"
            ? ov.halation_strength
            : typeof custom.halation_strength === "number"
            ? custom.halation_strength
            : base.values.halation_strength,
        lut_blend:
          typeof ov.lut_blend === "number"
            ? ov.lut_blend
            : typeof custom.lut_blend === "number"
            ? custom.lut_blend
            : base.values.lut_blend,
        dehaze_strength:
          typeof ov.dehaze_strength === "number"
            ? ov.dehaze_strength
            : typeof custom.dehaze_strength === "number"
            ? custom.dehaze_strength
            : base.values.dehaze_strength,
        glow_shield:
          typeof ov.glow_shield === "number"
            ? ov.glow_shield
            : typeof custom.glow_shield === "number"
            ? custom.glow_shield
            : base.values.glow_shield,
        skin_recovery:
          typeof ov.skin_recovery === "number"
            ? ov.skin_recovery
            : typeof custom.skin_recovery === "number"
            ? custom.skin_recovery
            : base.values.skin_recovery,
        depth_sculpt:
          typeof ov.depth_sculpt === "number"
            ? ov.depth_sculpt
            : typeof custom.depth_sculpt === "number"
            ? custom.depth_sculpt
            : base.values.depth_sculpt,
      };
      setLabPreset(base.name);
      setLabSelectedCustomId(custom.preset_id);
      setLabSelectedLabel(custom.name);
      setLabCas(next.cas_sharpness);
      setLabSoftToe(next.soft_toe);
      setLabContrast(next.filmic_contrast);
      setLabTemperature(next.temperature);
      setLabVibrance(next.oklab_vibrance);
      setLabGrain(next.grain_strength_luma);
      setLabHalation(next.halation_strength);
      setLabLutBlend(next.lut_blend);
      setLabDehaze(next.dehaze_strength);
      setLabGlowShield(next.glow_shield);
      setLabSkinRecovery(next.skin_recovery);
      setLabDepthSculpt(next.depth_sculpt);
      const baseSpec = CINEMA_FINISH_PRESETS.find((p) => p.name === base.name);
      setLabIntelligenceLevel(
        ov.intelligence_level ?? custom.intelligence_level ?? baseSpec?.intelligence_level ?? "analytic_v1"
      );
      setLabBaseline(next);
      setSaveDialogOpen(false);
      setSaveError(null);
      if (autoShow) {
        ensureCinemaTrackVisible();
      }
    },
    [resolveFactoryDefaults, ensureCinemaTrackVisible]
  );

  useEffect(() => {
    if (labSelectedCustomId && !customFinishPresets.some((p) => p.preset_id === labSelectedCustomId)) {
      applyLabPreset("Micro-Detalle CAS + Cine", false);
    }
  }, [labSelectedCustomId, customFinishPresets, applyLabPreset]);

  const handleSaveProfile = useCallback(
    async (explicitName?: string) => {
      const targetName = (explicitName ?? saveNameInput).trim();
      if (!targetName) {
        setSaveError("Escribe un nombre para el perfil (ej. Soda Live Cine).");
        return;
      }
      setSaveBusy(true);
      setSaveError(null);
      try {
        const currentValues = {
          intelligence_level: labIntelligenceLevel,
          cas_sharpness: Number(labCas.toFixed(4)),
          soft_toe: Number(labSoftToe.toFixed(5)),
          filmic_contrast: Number(labContrast.toFixed(4)),
          temperature: Number(labTemperature.toFixed(4)),
          oklab_vibrance: Number(labVibrance.toFixed(4)),
          grain_strength_luma: Number(labGrain.toFixed(4)),
          halation_strength: Number(labHalation.toFixed(4)),
          lut_blend: Number(labLutBlend.toFixed(4)),
          dehaze_strength: Number(labDehaze.toFixed(4)),
          glow_shield: Number(labGlowShield.toFixed(4)),
          skin_recovery: Number(labSkinRecovery.toFixed(4)),
          depth_sculpt: Number(labDepthSculpt.toFixed(4)),
        };
        const saved = await onSaveCustomFinishPreset({
          name: targetName,
          base_preset: labPreset,
          overrides: currentValues,
        });
        setLabSelectedCustomId(saved.preset_id);
        setLabSelectedLabel(saved.name);
        const { intelligence_level: _savedIntel, ...numericBaseline } = currentValues;
        void _savedIntel;
        setLabBaseline(numericBaseline);
        setSaveDialogOpen(false);
        setSaveNameInput("");
      } catch (err) {
        setSaveError(
          err instanceof Error ? err.message : "No se pudo guardar el perfil personalizado."
        );
      } finally {
        setSaveBusy(false);
      }
    },
    [
      saveNameInput,
      labCas,
      labSoftToe,
      labContrast,
      labTemperature,
      labVibrance,
      labGrain,
      labHalation,
      labLutBlend,
      labDehaze,
      labGlowShield,
      labSkinRecovery,
      labDepthSculpt,
      labIntelligenceLevel,
      labPreset,
      onSaveCustomFinishPreset,
    ]
  );

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingSplitRef = useRef(false);
  const pointerDownRef = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const bitmapCacheRef = useRef<Map<string, ImageBitmap>>(new Map());
  const pairGenerationRef = useRef<number>(0);
  const committedPairRef = useRef<CommittedPair>({
    songId: "",
    frame: -1,
    trackA: "premaster",
    trackB: "master",
    bmpA: null,
    bmpB: null,
    ownedA: false,
    ownedB: false,
  });

  // Non-aborting throttled preview queue refs (only updates cinema track on same committed song/frame)
  const previewInFlightRef = useRef<boolean>(false);
  const previewPendingRef = useRef<{
    url: string;
    quality: PreviewQuality;
    songId: string;
    frame: number;
    pairGen: number;
  } | null>(null);
  const previewLastCompletedUrlRef = useRef<string>("");
  const previewThrottleTimerRef = useRef<number | null>(null);
  const previewLastDispatchMonoRef = useRef<number>(0);
  const previewEpochRef = useRef<number>(0);
  const previewAbortRef = useRef<AbortController | null>(null);

  const totalFrames = Math.max(1, qaReport?.atoms.nb_read_packets ?? 129);
  const fpsFloat = qaReport?.atoms.fps_float && qaReport.atoms.fps_float > 0
    ? qaReport.atoms.fps_float
    : 30000 / 1001;
  const currentPtsSec = activeFrame / fpsFloat;
  const canaryOffsetSec = qaReport?.canary_start_sec ?? activeEntry?.canaryStartSec ?? 0;

  // Cleanup cached & owned ImageBitmaps on unmount
  useEffect(() => {
    const cache = bitmapCacheRef.current;
    return () => {
      const committed = committedPairRef.current;
      if (committed.ownedA && committed.bmpA) {
        committed.bmpA.close();
      }
      if (committed.ownedB && committed.bmpB && committed.bmpB !== committed.bmpA) {
        committed.bmpB.close();
      }
      committed.bmpA = null;
      committed.bmpB = null;
      for (const bmp of cache.values()) {
        bmp.close();
      }
      cache.clear();
    };
  }, []);

  const qaRequestRef = useRef(0);
  const selectedSongRef = useRef(selectedSongId);
  const loadQaReport = useCallback(async (songId: string, force = false) => {
    if (!songId) return;
    const request = ++qaRequestRef.current;
    setQaLoading(true);
    setQaError(null);
    try {
      const url = `/api/qa/${encodeURIComponent(songId)}/report${force ? "?force=true" : ""}`;
      const report = await apiRequest<QAReport>(url);
      if (request !== qaRequestRef.current) return;
      setQaReport(report);
      setActiveFrame((prev) =>
        Math.min(prev, Math.max(0, (report.atoms.nb_read_packets || 1) - 1))
      );
    } catch (err) {
      if (request !== qaRequestRef.current) return;
      setQaError(err instanceof Error ? err.message : "No se pudo generar el reporte QA.");
      setQaReport(null);
    } finally {
      if (request === qaRequestRef.current) setQaLoading(false);
    }
  }, []);

  // Load QA report & check mpv status when selected song changes
  useEffect(() => {
    selectedSongRef.current = selectedSongId;
    qaRequestRef.current += 1;
    setQaReport(null);
    if (!selectedSongId) {
      setQaLoading(false);
      setMpvStatus(null);
      return;
    }
    setActiveFrame(0);
    setPremasterMissing(false);
    setLoupePinned(false);
    void loadQaReport(selectedSongId, false);
    let current = true;
    apiRequest<MpvActionResult>(`/api/viewer/${encodeURIComponent(selectedSongId)}/mpv`, {
      method: "POST",
      body: JSON.stringify({ action: "status" }),
    })
      .then((status) => { if (current) setMpvStatus(status); })
      .catch(() => { if (current) setMpvStatus(null); });
    return () => {
      current = false;
      selectedSongRef.current = "";
      qaRequestRef.current += 1;
    };
  }, [selectedSongId, loadQaReport]);

  const fetchStaticBitmap = useCallback(
    async (
      songId: string,
      track: "master" | "premaster",
      frame: number,
      cb: number,
      signal: AbortSignal
    ): Promise<ImageBitmap | null> => {
      const key = `${songId}:${track}:${frame}:${cb}`;
      const cache = bitmapCacheRef.current;
      const existing = cache.get(key);
      if (existing) {
        cache.delete(key);
        cache.set(key, existing);
        return existing;
      }
      const cbParam = cb > 0 ? `&cb=${cb}` : "";
      const blob = await apiFetchBlob(
        `/api/viewer/${encodeURIComponent(songId)}/frame?track=${track}&frame=${frame}${cbParam}`,
        signal
      );
      const bmp = await createImageBitmap(blob);
      if (signal.aborted) {
        bmp.close();
        return null;
      }
      cache.set(key, bmp);
      while (cache.size > 64) {
        const oldestKey = cache.keys().next().value;
        if (!oldestKey) break;
        const oldest = cache.get(oldestKey);
        if (
          oldest &&
          oldest !== committedPairRef.current.bmpA &&
          oldest !== committedPairRef.current.bmpB
        ) {
          oldest.close();
          cache.delete(oldestKey);
        } else {
          break;
        }
      }
      return bmp;
    },
    []
  );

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
      if (resolved === ARCHIVAL_BYPASS_PRESET_NAME) {
        return null;
      }
      return resolved;
    }
    return null;
  }, [qaReport, activeEntry, customFinishPresets]);

  const masterTrackLabel = appliedFinishProfileName
    ? `Master 10-bit · ${appliedFinishProfileName}`
    : "Master SeedVR2 (Sin acabado extra)";

  const trackSourceOptions = useMemo<
    { value: TrackSource; label: string; shortLabel: string }[]
  >(
    () => [
      { value: "premaster", label: "Original Premaster", shortLabel: "Premaster" },
      { value: "master", label: masterTrackLabel, shortLabel: masterTrackLabel },
      { value: "cinema_finish", label: "Acabado Cine ($0.00)", shortLabel: "Acabado Cine ($0.00)" },
    ],
    [masterTrackLabel]
  );

  const formatTrackBadge = useCallback(
    (side: "A" | "B", source: TrackSource): string => {
      if (source === "premaster") {
        return premasterMissing
          ? `${side} · Premaster no disponible localmente`
          : `${side} · Original Premaster (zscale)`;
      }
      if (source === "master") {
        return `${side} · ${masterTrackLabel}`;
      }
      if (labDebugMask) {
        return `${side} · Mascara Dual C1 ($0.00)`;
      }
      const qualTag = labRenderedQuality === "full" ? "1:1" : "900px";
      const profileTag = labDirty ? "Personalizado · Sin guardar" : labSelectedLabel;
      return `${side} · Acabado Cine ($0.00 · ${qualTag}) · ${profileTag}`;
    },
    [premasterMissing, masterTrackLabel, labDebugMask, labRenderedQuality, labDirty, labSelectedLabel]
  );

  const renderMainCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const { bmpA, bmpB } = committedPairRef.current;
    const anchor = bmpB || bmpA;
    if (!canvas) return;
    if (!anchor) {
      canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }

    const w = Math.max(bmpA?.width ?? 0, bmpB?.width ?? 0, anchor.width);
    const h = Math.max(bmpA?.height ?? 0, bmpB?.height ?? 0, anchor.height);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext("2d", { willReadFrequently: viewMode === "diff_x4" });
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, w, h);

    if (viewMode === "split") {
      if (bmpB) {
        ctx.drawImage(bmpB, 0, 0, w, h);
      } else {
        ctx.fillStyle = "#0b101d";
        ctx.fillRect(0, 0, w, h);
      }
      const splitX = Math.round(w * splitRatio);
      if (bmpA) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, splitX, h);
        ctx.clip();
        ctx.drawImage(bmpA, 0, 0, w, h);
        ctx.restore();
      }
      // Luminous cool cyan/blue divider hairline
      ctx.save();
      ctx.shadowColor = "rgba(56, 189, 248, 0.85)";
      ctx.shadowBlur = 12;
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = Math.max(2, Math.round(w / 600));
      ctx.beginPath();
      ctx.moveTo(splitX + 0.5, 0);
      ctx.lineTo(splitX + 0.5, h);
      ctx.stroke();
      ctx.restore();
    } else if (viewMode === "side_by_side") {
      const halfW = Math.floor(w / 2);
      if (bmpA) {
        ctx.drawImage(bmpA, 0, 0, bmpA.width, bmpA.height, 0, 0, halfW, h);
      } else {
        ctx.fillStyle = "#0b101d";
        ctx.fillRect(0, 0, halfW, h);
      }
      if (bmpB) {
        ctx.drawImage(bmpB, 0, 0, bmpB.width, bmpB.height, halfW, 0, w - halfW, h);
      } else {
        ctx.fillStyle = "#0b101d";
        ctx.fillRect(halfW, 0, w - halfW, h);
      }
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(halfW + 0.5, 0);
      ctx.lineTo(halfW + 0.5, h);
      ctx.stroke();
    } else if (viewMode === "diff_x4") {
      if (!bmpA || !bmpB) {
        if (bmpB || bmpA) ctx.drawImage((bmpB || bmpA)!, 0, 0, w, h);
      } else {
        const offA = document.createElement("canvas");
        offA.width = w;
        offA.height = h;
        const ctxA = offA.getContext("2d", { willReadFrequently: true });
        const offB = document.createElement("canvas");
        offB.width = w;
        offB.height = h;
        const ctxB = offB.getContext("2d", { willReadFrequently: true });
        if (ctxA && ctxB) {
          ctxA.imageSmoothingEnabled = false;
          ctxB.imageSmoothingEnabled = false;
          ctxA.drawImage(bmpA, 0, 0, w, h);
          ctxB.drawImage(bmpB, 0, 0, w, h);
          const imgA = ctxA.getImageData(0, 0, w, h);
          const imgB = ctxB.getImageData(0, 0, w, h);
          const out = ctx.createImageData(w, h);
          const dA = imgA.data;
          const dB = imgB.data;
          const dO = out.data;
          for (let i = 0; i < dA.length; i += 4) {
            const dr = Math.abs(dB[i] - dA[i]);
            const dg = Math.abs(dB[i + 1] - dA[i + 1]);
            const db = Math.abs(dB[i + 2] - dA[i + 2]);
            const mag = Math.min(255, Math.round(((dr + dg + db) / 3) * 4));
            // Cool blue-cyan-ice amplified residual palette (zero warm colors)
            dO[i] = Math.min(255, Math.round(mag * 0.48));
            dO[i + 1] = Math.min(255, Math.round(mag * 0.84));
            dO[i + 2] = Math.min(255, Math.round(24 + mag * 0.96));
            dO[i + 3] = 255;
          }
          ctx.putImageData(out, 0, 0);
        }
      }
    }
  }, [viewMode, splitRatio]);

  const renderLoupe = useCallback(() => {
    const loupeCanvas = loupeCanvasRef.current;
    const { bmpA, bmpB } = committedPairRef.current;
    const anchor = bmpB || bmpA;
    if (!loupeCanvas || loupeZoom === 0 || !loupePos) return;
    if (!anchor) {
      loupeCanvas.getContext("2d")?.clearRect(0, 0, loupeCanvas.width, loupeCanvas.height);
      return;
    }

    const lSize = 216;
    if (loupeCanvas.width !== lSize || loupeCanvas.height !== lSize) {
      loupeCanvas.width = lSize;
      loupeCanvas.height = lSize;
    }
    const ctx = loupeCanvas.getContext("2d");
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, lSize, lSize);

    const refW = Math.max(bmpA?.width ?? 0, bmpB?.width ?? 0, anchor.width);
    const refH = Math.max(bmpA?.height ?? 0, bmpB?.height ?? 0, anchor.height);
    const srcW = lSize / loupeZoom;
    const srcH = lSize / loupeZoom;
    const sx = Math.max(0, Math.min(refW - srcW, loupePos.x * refW - srcW / 2));
    const sy = Math.max(0, Math.min(refH - srcH, loupePos.y * refH - srcH / 2));

    const drawNormalizedCrop = (bmp: ImageBitmap) => {
      const rx = bmp.width / refW;
      const ry = bmp.height / refH;
      ctx.drawImage(bmp, sx * rx, sy * ry, srcW * rx, srcH * ry, 0, 0, lSize, lSize);
    };

    if (viewMode === "diff_x4" && canvasRef.current) {
      ctx.drawImage(canvasRef.current, sx, sy, srcW, srcH, 0, 0, lSize, lSize);
    } else {
      if (bmpB) {
        drawNormalizedCrop(bmpB);
      } else {
        ctx.fillStyle = "#0b101d";
        ctx.fillRect(0, 0, lSize, lSize);
      }
      if (bmpA) {
        const half = Math.floor(lSize / 2);
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, half, lSize);
        ctx.clip();
        drawNormalizedCrop(bmpA);
        ctx.restore();

        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(half + 0.5, 0);
        ctx.lineTo(half + 0.5, lSize);
        ctx.stroke();
      }
    }

    // Precision crosshair center
    ctx.strokeStyle = "rgba(125, 211, 252, 0.7)";
    ctx.lineWidth = 1;
    const c = lSize / 2;
    ctx.beginPath();
    ctx.moveTo(c - 8, c);
    ctx.lineTo(c + 8, c);
    ctx.moveTo(c, c - 8);
    ctx.lineTo(c, c + 8);
    ctx.stroke();
  }, [loupeZoom, loupePos, viewMode]);

  const redrawRef = useRef({ renderMainCanvas, renderLoupe });
  useEffect(() => {
    redrawRef.current = { renderMainCanvas, renderLoupe };
  }, [renderMainCanvas, renderLoupe]);

  const buildPreviewFinishUrl = useCallback(
    (quality: PreviewQuality, cbOverride?: number): string | null => {
      if (!selectedSongId) return null;
      const cbVal = cbOverride ?? cacheBuster;
      const params = new URLSearchParams({
        frame: String(activeFrame),
        preset: labPreset,
        quality,
        cas_sharpness: labCas.toFixed(4),
        soft_toe: labSoftToe.toFixed(5),
        filmic_contrast: labContrast.toFixed(4),
        temperature: labTemperature.toFixed(4),
        oklab_vibrance: labVibrance.toFixed(4),
        grain_strength_luma: labGrain.toFixed(4),
        halation_strength: labHalation.toFixed(4),
        lut_blend: labLutBlend.toFixed(4),
        dehaze_strength: labDehaze.toFixed(4),
        glow_shield: labGlowShield.toFixed(4),
        skin_recovery: labSkinRecovery.toFixed(4),
        depth_sculpt: labDepthSculpt.toFixed(4),
        intelligence_level: labIntelligenceLevel,
        debug_mask: labDebugMask ? "true" : "false",
      });
      if (cbVal > 0) {
        params.set("cb", String(cbVal));
      }
      return `/api/viewer/${encodeURIComponent(selectedSongId)}/preview-finish?${params.toString()}`;
    },
    [
      selectedSongId,
      activeFrame,
      cacheBuster,
      labPreset,
      labCas,
      labSoftToe,
      labContrast,
      labTemperature,
      labVibrance,
      labGrain,
      labHalation,
      labLutBlend,
      labDehaze,
      labGlowShield,
      labSkinRecovery,
      labDepthSculpt,
      labIntelligenceLevel,
      labDebugMask,
    ]
  );

  const buildPreviewUrlRef = useRef(buildPreviewFinishUrl);
  useEffect(() => {
    buildPreviewUrlRef.current = buildPreviewFinishUrl;
  }, [buildPreviewFinishUrl]);

  const loupeZoomRef = useRef(loupeZoom);
  useEffect(() => {
    loupeZoomRef.current = loupeZoom;
  }, [loupeZoom]);

  // Live slider updater: ONLY swaps cinema_finish track when response matches committed (songId, frame, pairGen)
  const pumpPreviewQueue = useCallback(() => {
    if (previewInFlightRef.current || previewThrottleTimerRef.current !== null) return;
    const nextReq = previewPendingRef.current;
    if (!nextReq) return;
    previewPendingRef.current = null;
    if (
      nextReq.url === previewLastCompletedUrlRef.current &&
      committedPairRef.current.songId === nextReq.songId &&
      committedPairRef.current.frame === nextReq.frame
    ) {
      setLabBusy(false);
      return;
    }

    const epoch = previewEpochRef.current;
    const controller = new AbortController();
    previewAbortRef.current = controller;
    previewInFlightRef.current = true;
    previewLastDispatchMonoRef.current = performance.now();
    setLabBusy(true);
    setLabError(null);
    const t0 = performance.now();

    apiFetchBlobWithHeaders(nextReq.url, controller.signal)
      .then(async ({ blob, headers }) => {
        const backendHdr = headers.get("X-Depth-Backend");
        if (backendHdr) {
          setLabDepthBackend(backendHdr);
        }
        return createImageBitmap(blob);
      })
      .then((bmp) => {
        const committed = committedPairRef.current;
        const stale =
          controller.signal.aborted ||
          previewEpochRef.current !== epoch ||
          pairGenerationRef.current !== nextReq.pairGen ||
          committed.songId !== nextReq.songId ||
          committed.frame !== nextReq.frame;
        if (stale) {
          bmp.close();
          return;
        }
        const prevA = committed.bmpA;
        const prevB = committed.bmpB;
        const prevOwnedA = committed.ownedA;
        const prevOwnedB = committed.ownedB;
        let used = false;
        if (committed.trackA === "cinema_finish") {
          committed.bmpA = bmp;
          committed.ownedA = true;
          used = true;
        }
        if (committed.trackB === "cinema_finish") {
          committed.bmpB = bmp;
          committed.ownedB = true;
          used = true;
        }
        if (!used) {
          bmp.close();
          return;
        }
        if (prevOwnedA && prevA && prevA !== committed.bmpA && prevA !== committed.bmpB) {
          prevA.close();
        }
        if (prevOwnedB && prevB && prevB !== prevA && prevB !== committed.bmpA && prevB !== committed.bmpB) {
          prevB.close();
        }
        previewLastCompletedUrlRef.current = nextReq.url;
        setLabRenderedQuality(nextReq.quality);
        setLabRenderMs(Math.round(performance.now() - t0));
        redrawRef.current.renderMainCanvas();
        redrawRef.current.renderLoupe();
      })
      .catch((err) => {
        if (controller.signal.aborted || previewEpochRef.current !== epoch) return;
        setLabError(
          err instanceof Error
            ? err.message
            : "No se pudo calcular la vista previa de Acabado Cine."
        );
      })
      .finally(() => {
        if (previewEpochRef.current !== epoch) return;
        previewAbortRef.current = null;
        previewInFlightRef.current = false;
        if (previewPendingRef.current) {
          pumpPreviewQueue();
        } else {
          setLabBusy(false);
        }
      });
  }, []);

  const schedulePreviewFetch = useCallback(
    (quality: PreviewQuality, immediate = false) => {
      if (!selectedSongId || !cinemaTrackVisible) return;
      const committed = committedPairRef.current;
      // Strict guard: never run slider-only updates while an atomic pair swap is still pending for another frame/song
      if (committed.songId !== selectedSongId || committed.frame !== activeFrame ||
          committed.trackA !== trackA || committed.trackB !== trackB) {
        return;
      }
      const url = buildPreviewFinishUrl(quality);
      if (!url) return;
      previewPendingRef.current = {
        url,
        quality,
        songId: selectedSongId,
        frame: activeFrame,
        pairGen: pairGenerationRef.current,
      };

      if (previewThrottleTimerRef.current !== null) {
        window.clearTimeout(previewThrottleTimerRef.current);
        previewThrottleTimerRef.current = null;
      }

      if (immediate) {
        pumpPreviewQueue();
        return;
      }

      const elapsedSinceLast = performance.now() - previewLastDispatchMonoRef.current;
      const waitMs = Math.max(0, 180 - elapsedSinceLast);
      if (waitMs === 0) {
        pumpPreviewQueue();
      } else {
        previewThrottleTimerRef.current = window.setTimeout(() => {
          previewThrottleTimerRef.current = null;
          pumpPreviewQueue();
        }, waitMs);
      }
    },
    [selectedSongId, activeFrame, trackA, trackB, cinemaTrackVisible, buildPreviewFinishUrl, pumpPreviewQueue]
  );

  // Trigger throttled live slider update ONLY on same committed (songId, frame) when sliders move
  useEffect(() => {
    if (!selectedSongId || !cinemaTrackVisible) {
      setLabBusy(false);
      return;
    }
    schedulePreviewFetch("fast", false);
  }, [
    selectedSongId,
    activeFrame,
    cinemaTrackVisible,
    labPreset,
    labCas,
    labSoftToe,
    labContrast,
    labTemperature,
    labVibrance,
    labGrain,
    labHalation,
    labLutBlend,
    labDehaze,
    labGlowShield,
    labSkinRecovery,
    labDepthSculpt,
    labIntelligenceLevel,
    labDebugMask,
    schedulePreviewFetch,
  ]);

  const handleSliderRelease = useCallback(() => {
    if (cinemaTrackVisible && loupeZoom > 0) {
      schedulePreviewFetch("full", true);
    }
  }, [cinemaTrackVisible, loupeZoom, schedulePreviewFetch]);

  const [committedTracks, setCommittedTracks] = useState({ trackA, trackB });

  // ATOMIC DUAL-TRACK SWAP: always fetches Track A & Track B concurrently via Promise.all
  // and replaces both halves in a single paint cycle — canvas NEVER shows mismatched frames/songs.
  useEffect(() => {
    pairGenerationRef.current += 1;
    const gen = pairGenerationRef.current;

    // Cancel any in-flight slider preview from previous generation
    previewEpochRef.current += 1;
    previewPendingRef.current = null;
    previewAbortRef.current?.abort();
    previewAbortRef.current = null;
    previewInFlightRef.current = false;
    if (previewThrottleTimerRef.current !== null) {
      window.clearTimeout(previewThrottleTimerRef.current);
      previewThrottleTimerRef.current = null;
    }

    if (!selectedSongId) {
      const prev = committedPairRef.current;
      if (prev.ownedA && prev.bmpA) prev.bmpA.close();
      if (prev.ownedB && prev.bmpB && prev.bmpB !== prev.bmpA) prev.bmpB.close();
      committedPairRef.current = {
        songId: "",
        frame: -1,
        trackA,
        trackB,
        bmpA: null,
        bmpB: null,
        ownedA: false,
        ownedB: false,
      };
      setFrameBusy(false);
      redrawRef.current.renderMainCanvas();
      redrawRef.current.renderLoupe();
      return;
    }

    const controller = new AbortController();
    setFrameBusy(true);
    setLabBusy(false);
    setFrameError(null);
    setLabError(null);

    const loadSingleTrack = async (
      source: TrackSource
    ): Promise<{ bmp: ImageBitmap | null; owned: boolean; url?: string; quality?: PreviewQuality; ms?: number }> => {
      if (source === "master" || source === "premaster") {
        const bmp = await fetchStaticBitmap(
          selectedSongId,
          source,
          activeFrame,
          cacheBuster,
          controller.signal
        );
        return { bmp, owned: false };
      }
      const qual: PreviewQuality = loupeZoomRef.current > 0 ? "full" : "fast";
      const url = buildPreviewUrlRef.current(qual, cacheBuster);
      if (!url) return { bmp: null, owned: false };
      const t0 = performance.now();
      const blob = await apiFetchBlob(url, controller.signal);
      const bmp = await createImageBitmap(blob);
      if (controller.signal.aborted) {
        bmp.close();
        return { bmp: null, owned: false };
      }
      return { bmp, owned: true, url, quality: qual, ms: Math.round(performance.now() - t0) };
    };

    const run = async () => {
      const uniqueSources = trackA === trackB ? [trackA] : [trackA, trackB];
      const settled = await Promise.allSettled(uniqueSources.map((src) => loadSingleTrack(src)));

      const resA = settled[0];
      const resB = trackA === trackB ? settled[0] : settled[1];

      const closeIfOwned = (r: PromiseSettledResult<{ bmp: ImageBitmap | null; owned: boolean }>) => {
        if (r.status === "fulfilled" && r.value.owned && r.value.bmp) {
          r.value.bmp.close();
        }
      };

      if (controller.signal.aborted || pairGenerationRef.current !== gen) {
        closeIfOwned(resA);
        if (resB !== resA) closeIfOwned(resB);
        return;
      }

      const bmpA = resA.status === "fulfilled" ? resA.value.bmp : null;
      const ownedA = resA.status === "fulfilled" ? resA.value.owned : false;
      const bmpB = resB.status === "fulfilled" ? resB.value.bmp : null;
      const ownedB = resB.status === "fulfilled" ? resB.value.owned : false;

      if (trackA === "premaster" || trackB === "premaster") {
        const preRes = trackA === "premaster" ? resA : resB;
        setPremasterMissing(preRes.status === "rejected" || !preRes.value.bmp);
      }

      const errors: string[] = [];
      if (resA.status === "rejected" && trackA !== "premaster") {
        errors.push(resA.reason instanceof Error ? resA.reason.message : "Error cargando Pista A.");
      }
      if (resB !== resA && resB.status === "rejected" && trackB !== "premaster") {
        errors.push(resB.reason instanceof Error ? resB.reason.message : "Error cargando Pista B.");
      }
      if (errors.length > 0) {
        closeIfOwned(resA);
        if (resB !== resA) closeIfOwned(resB);
        setFrameError(errors.join(" · "));
        setFrameBusy(false);
        return;
      }

      const cinemaRes =
        trackA === "cinema_finish" ? resA : trackB === "cinema_finish" ? resB : null;
      if (cinemaRes && cinemaRes.status === "fulfilled" && cinemaRes.value.url) {
        previewLastCompletedUrlRef.current = cinemaRes.value.url;
        if (cinemaRes.value.quality) setLabRenderedQuality(cinemaRes.value.quality);
        if (typeof cinemaRes.value.ms === "number") setLabRenderMs(cinemaRes.value.ms);
      }

      // Atomic commit of BOTH halves at once, then close replaced owned bitmaps safely
      const prev = committedPairRef.current;
      committedPairRef.current = {
        songId: selectedSongId,
        frame: activeFrame,
        trackA,
        trackB,
        bmpA,
        bmpB,
        ownedA,
        ownedB,
      };
      setCommittedTracks({ trackA, trackB });
      if (prev.ownedA && prev.bmpA && prev.bmpA !== bmpA && prev.bmpA !== bmpB) {
        prev.bmpA.close();
      }
      if (
        prev.ownedB &&
        prev.bmpB &&
        prev.bmpB !== prev.bmpA &&
        prev.bmpB !== bmpA &&
        prev.bmpB !== bmpB
      ) {
        prev.bmpB.close();
      }

      redrawRef.current.renderMainCanvas();
      redrawRef.current.renderLoupe();
      setFrameBusy(false);
      setLabBusy(false);

      if (cinemaRes?.status === "fulfilled" && cinemaRes.value.quality) {
        const quality = cinemaRes.value.quality;
        const latestUrl = buildPreviewUrlRef.current(quality, cacheBuster);
        if (latestUrl && latestUrl !== cinemaRes.value.url) {
          previewPendingRef.current = {
            url: latestUrl, quality, songId: selectedSongId, frame: activeFrame, pairGen: gen,
          };
          pumpPreviewQueue();
        }
      }
    };

    void run();

    return () => {
      controller.abort();
    };
  }, [selectedSongId, activeFrame, trackA, trackB, cacheBuster, fetchStaticBitmap, pumpPreviewQueue]);

  const handleRefreshViewerFull = useCallback(async () => {
    if (!selectedSongId) return;
    setRefreshingViewer(true);
    try {
      await apiRequest(`/api/viewer/cache/clear?song_id=${encodeURIComponent(selectedSongId)}`, {
        method: "POST",
      });
      if (selectedSongRef.current !== selectedSongId) return;
      // Keep displayed buffers alive until the replacement pair is ready.
      const cache = bitmapCacheRef.current;
      const { bmpA, bmpB } = committedPairRef.current;
      for (const [k, bmp] of Array.from(cache.entries())) {
        if (bmp !== bmpA && bmp !== bmpB) {
          bmp.close();
          cache.delete(k);
        }
      }
      previewLastCompletedUrlRef.current = "";
      setCacheBuster((prev) => prev + 1);
      await loadQaReport(selectedSongId, true);
    } catch (err) {
      setFrameError(err instanceof Error ? err.message : "No se pudo actualizar el visor.");
    } finally {
      setRefreshingViewer(false);
    }
  }, [selectedSongId, loadQaReport]);

  useEffect(() => {
    renderMainCanvas();
    renderLoupe();
  }, [renderMainCanvas, renderLoupe]);

  // Keyboard frame-stepping (ArrowLeft / ArrowRight, Shift = ±10f)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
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
  }, [totalFrames]);

  const updatePointerCoords = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    if (pointerDownRef.current) {
      const dx = Math.abs(e.clientX - pointerDownRef.current.x);
      const dy = Math.abs(e.clientY - pointerDownRef.current.y);
      if (dx > 4 || dy > 4) {
        pointerDownRef.current.moved = true;
      }
    }
    if (draggingSplitRef.current && viewMode === "split") {
      setSplitRatio(nx);
    }
    if (!loupePinned) {
      setLoupePos({ x: nx, y: ny });
    }
  };

  const handleMpvAction = async (action: "open" | "seek" | "pause") => {
    if (!selectedSongId) return;
    setMpvBusy(true);
    try {
      const res = await apiRequest<MpvActionResult>(
        `/api/viewer/${encodeURIComponent(selectedSongId)}/mpv`,
        {
          method: "POST",
          body: JSON.stringify({ action, pts_s: currentPtsSec }),
        }
      );
      setMpvStatus(res);
    } catch (err) {
      setMpvStatus({
        mpv_available: false,
        ok: false,
        action,
        pipe_name: "\\\\.\\pipe\\crs-mpv-studio",
        detail: err instanceof ApiError ? err.message : "Error comunicando con mpv.",
      });
    } finally {
      setMpvBusy(false);
    }
  };

  const handleJumpToAlert = (alert: QAClickableAlert) => {
    const clamped = Math.max(0, Math.min(totalFrames - 1, alert.frame));
    setActiveFrame(clamped);
  };

  const vStyle = qaReport ? verdictStyle(qaReport.verdict) : null;
  const peakRam = qaReport?.telemetry?.peak_host_ram_gib;
  const peakVram = qaReport?.telemetry?.peak_vram_gb;
  const reportActualUsd =
    typeof qaReport?.telemetry?.actual_usd === "number" ? qaReport.telemetry.actual_usd : null;
  const songActualUsd =
    typeof activeEntry?.song.actual_usd === "number" ? activeEntry.song.actual_usd : null;
  const batchActualUsd =
    typeof activeEntry?.batch.actual_usd === "number" ? activeEntry.batch.actual_usd : null;
  const actualUsd =
    reportActualUsd !== null && reportActualUsd > 0
      ? reportActualUsd
      : songActualUsd !== null && songActualUsd > 0
      ? songActualUsd
      : batchActualUsd !== null && batchActualUsd > 0
      ? batchActualUsd
      : reportActualUsd ?? songActualUsd ?? batchActualUsd;
  const vaeAccelMode = qaReport?.telemetry?.vae_accel_mode;
  const megaCacheHit = qaReport?.telemetry?.mega_cache_hit;
  const nvcodecZeroCopy = qaReport?.telemetry?.nvcodec_zero_copy_active;
  const vaeEncodeSec = qaReport?.telemetry?.vae_encode_s;
  const ditSec = qaReport?.telemetry?.dit_s;
  const vaeDecodeSec = qaReport?.telemetry?.vae_decode_s;
  const nvencSec = qaReport?.telemetry?.nvenc_s;
  const effectiveScale = qaReport?.telemetry?.effective_scale_mode;
  const qaIntelligenceLevel = qaReport?.telemetry?.intelligence_level;
  const qaDepthBackend = qaReport?.telemetry?.depth_backend;
  const hasSiliconMetrics =
    vaeAccelMode !== undefined ||
    megaCacheHit !== undefined ||
    nvcodecZeroCopy !== undefined ||
    qaIntelligenceLevel !== undefined ||
    qaDepthBackend !== undefined ||
    typeof vaeEncodeSec === "number" ||
    typeof ditSec === "number" ||
    typeof vaeDecodeSec === "number";

  return (
    <div className="section-enter space-y-3.5">
      {/* Compact Single-Line QA Cockpit Header */}
      <div className="glass-panel exec-stagger-1 rounded-2xl">
        <div className="top-accent-bar" />
        <div className="flex flex-wrap items-center justify-between gap-2.5 px-4 py-2.5">
          <div className="flex items-center gap-2.5">
            <h1
              className="font-display text-lg font-bold tracking-tight"
              style={{ color: "var(--text-strong)" }}
            >
              Laboratorio QA y Visor A/B
            </h1>
            <span className="gemini-gradient-badge">EXP-06 · ADR-09</span>
          </div>

          {completedSongs.length > 0 && (
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Seleccionar cancion completada para QA"
                value={selectedSongId}
                onChange={(e) => {
                  setConfirmRemoveQA(false);
                  setSelectedSongId(e.target.value);
                }}
                className="studio-input h-9 min-w-[220px] max-w-[340px] py-1 text-xs font-medium"
              >
                {completedSongs.map((item) => (
                  <option key={item.song.id} value={item.song.id}>
                    {item.label} · {item.isCanary ? "Canario 129f" : "Master"}
                    {item.canaryStartSec > 0 ? ` (${formatTimecodeMs(item.canaryStartSec)})` : ""} ·{" "}
                    {item.batch.name}
                  </option>
                ))}
              </select>

              <button
                type="button"
                disabled={refreshingViewer || !selectedSongId}
                onClick={() => void handleRefreshViewerFull()}
                className="btn-gemini-shimmer h-9 px-3 text-xs"
                title="Purga cache RAM del servidor y recarga A + B atomicamente junto con el semaforo QA"
              >
                {refreshingViewer ? "Actualizando..." : "Actualizar Visor (A+B)"}
              </button>

              <button
                type="button"
                disabled={qaLoading || !selectedSongId}
                onClick={() => void loadQaReport(selectedSongId, true)}
                className="btn-expressive h-9 px-3 text-xs"
              >
                {qaLoading ? "Auditando..." : "Re-auditar QA"}
              </button>

              {activeEntry?.song.output_mp4_path && (
                <button
                  type="button"
                  onClick={() => void onRevealPath(activeEntry.song.output_mp4_path!)}
                  className="btn-expressive h-9 px-3 text-xs"
                >
                  Abrir carpeta
                </button>
              )}

              {!confirmRemoveQA ? (
                <button
                  type="button"
                  disabled={!selectedSongId}
                  onClick={() => setConfirmRemoveQA(true)}
                  className="btn-expressive h-9 px-3 text-xs"
                  title="Despeja esta entrega del selector QA sin borrar los videos de disco"
                >
                  Quitar de QA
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
                    Quitar?
                  </span>
                  <button
                    type="button"
                    onClick={async () => {
                      const target = selectedSongId;
                      setConfirmRemoveQA(false);
                      if (target) {
                        await onDeleteQAEntry(target);
                      }
                    }}
                    className="btn-gemini-shimmer h-7 px-2.5 text-[11px]"
                  >
                    Si
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmRemoveQA(false)}
                    className="btn-expressive h-7 px-2 text-[11px]"
                  >
                    No
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {completedSongs.length === 0 ? (
        <div className="glass-panel exec-stagger-2 rounded-3xl p-10 text-center">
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
            >
              <path d="M12 3v18M4 7h6v10H4zM14 7h6v10h-6z" />
            </svg>
          </div>
          <h2
            className="font-display mt-4 text-lg font-bold"
            style={{ color: "var(--text-strong)" }}
          >
            Sin masters descargados para inspeccion
          </h2>
          <p className="mx-auto mt-1.5 max-w-md text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
            Cuando completes un Canario 129f o una masterizacion 10-bit en Modal y se descargue el MP4 sellado, aparecera aqui listo para auditoria QA y comparacion A/B.
          </p>
          <button
            type="button"
            onClick={onGoToMonitor}
            className="btn-gemini-shimmer mt-5 h-10 px-5 text-xs"
          >
            Ir al Monitor en Vivo
          </button>
        </div>
      ) : (
        <div className="grid items-start gap-4 xl:grid-cols-12">
          {/* Left Column (9/12): Maximized Interactive Split-Wipe A/B Canvas + Loupe + Scrubber */}
          <div className="exec-stagger-2 space-y-3.5 xl:col-span-9">
            <div className="glass-panel rounded-2xl p-3.5">
              {/* Viewer Toolbar */}
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5">
                {/* View Mode Segmented Tabs */}
                <div className="segmented-track">
                  {(
                    [
                      { id: "split", label: "Split-Wipe" },
                      { id: "side_by_side", label: "Lado a Lado" },
                      { id: "diff_x4", label: "Diferencia (Diff x4)" },
                    ] as const
                  ).map((mode) => (
                    <button
                      key={mode.id}
                      type="button"
                      onClick={() => setViewMode(mode.id)}
                      className={`segmented-item ${
                        viewMode === mode.id ? "segmented-item-active" : ""
                      }`}
                    >
                      {mode.label}
                    </button>
                  ))}
                </div>

                {/* Synchronized Loupe Controls + mpv 10-bit */}
                <div className="flex flex-wrap items-center gap-2">
                  <div className="segmented-track">
                    {(
                      [
                        { zoom: 0, label: "Lupa Off" },
                        { zoom: 2, label: "200%" },
                        { zoom: 4, label: "400%" },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.zoom}
                        type="button"
                        onClick={() => {
                        setLoupeZoom(opt.zoom);
                        if (opt.zoom > 0 && cinemaTrackVisible) {
                          schedulePreviewFetch("full", true);
                        }
                      }}
                        className={`segmented-item px-2.5 py-1 font-mono-tabular text-[11px] ${
                          loupeZoom === opt.zoom ? "segmented-item-active" : ""
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>

                  {mpvStatus?.mpv_available ? (
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={mpvBusy}
                        onClick={() => void handleMpvAction("open")}
                        className="btn-gemini-shimmer h-8 px-3 text-[11px]"
                      >
                        Abrir en mpv 10-bit
                      </button>
                      <button
                        type="button"
                        disabled={mpvBusy}
                        onClick={() => void handleMpvAction("seek")}
                        title="Sincronizar cuadro actual en mpv"
                        className="btn-expressive h-8 px-2.5 font-mono-tabular text-[11px]"
                      >
                        Sync PTS
                      </button>
                    </div>
                  ) : (
                    <span
                      title={
                        mpvStatus?.detail ||
                        "Instala mpv.exe en PATH para habilitar reproduccion nativa 10-bit."
                      }
                      className="status-pill font-mono-tabular text-[10px]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      mpv 10-bit no detectado
                    </span>
                  )}
                </div>
              </div>

              {/* Free A vs. B Comparator Bar: 3 Quick Presets + Independent Track A / Track B Selectors */}
              <div
                className="mb-3 space-y-2.5 rounded-2xl p-3"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {(
                      [
                        {
                          label: "Premaster vs. Master",
                          a: "premaster" as TrackSource,
                          b: "master" as TrackSource,
                        },
                        {
                          label: "Master vs. Acabado Cine",
                          a: "master" as TrackSource,
                          b: "cinema_finish" as TrackSource,
                        },
                        {
                          label: "Premaster vs. Acabado Cine",
                          a: "premaster" as TrackSource,
                          b: "cinema_finish" as TrackSource,
                        },
                      ] as const
                    ).map((quick) => {
                      const active = trackA === quick.a && trackB === quick.b;
                      return (
                        <button
                          key={quick.label}
                          type="button"
                          onClick={() => {
                            setTrackA(quick.a);
                            setTrackB(quick.b);
                          }}
                          className={`cursor-pointer rounded-xl px-2.5 py-1.5 text-[11px] font-semibold transition-all ${
                            active ? "btn-gemini-shimmer" : "btn-expressive"
                          }`}
                        >
                          {quick.label}
                        </button>
                      );
                    })}
                  </div>

                  {cinemaTrackVisible && (
                    <div className="flex items-center gap-2">
                      <span
                        className="font-mono-tabular text-[10px]"
                        style={{ color: "var(--accent-cyan)" }}
                      >
                        {labRenderedQuality === "full"
                          ? "1:1 Lossless"
                          : "Rapido 900px"}
                        {labRenderMs !== null ? ` · ${labRenderMs} ms` : ""}
                      </span>
                      <button
                        type="button"
                        disabled={labBusy}
                        onClick={() => schedulePreviewFetch("full", true)}
                        className="btn-expressive h-7 px-2.5 text-[11px] font-semibold"
                        title="Renderizar vista previa a resolucion completa 1:1 en WebP Lossless"
                      >
                        Refinar 1:1
                      </button>
                    </div>
                  )}
                </div>

                <div className="grid gap-2 sm:grid-cols-2">
                  <label className="flex items-center gap-2">
                    <span
                      className="shrink-0 font-mono-tabular text-[10px] font-semibold uppercase tracking-wide"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      Pista A (Izquierda)
                    </span>
                    <select
                      aria-label="Pista A (Izquierda)"
                      value={trackA}
                      onChange={(e) => setTrackA(e.target.value as TrackSource)}
                      className="studio-input h-8 flex-1 py-1 text-[11px] font-medium"
                    >
                      {trackSourceOptions.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="flex items-center gap-2">
                    <span
                      className="shrink-0 font-mono-tabular text-[10px] font-semibold uppercase tracking-wide"
                      style={{ color: "var(--accent-cyan)" }}
                    >
                      Pista B (Derecha)
                    </span>
                    <select
                      aria-label="Pista B (Derecha)"
                      value={trackB}
                      onChange={(e) => setTrackB(e.target.value as TrackSource)}
                      className="studio-input h-8 flex-1 py-1 text-[11px] font-medium"
                    >
                      {trackSourceOptions.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
              </div>

              {/* Interactive Canvas Stage (Maximized Viewport Fit) */}
              <div
                className="relative aspect-[3/2] max-h-[68vh] w-full select-none overflow-hidden rounded-xl"
                style={{
                  background: "var(--glass-console-bg)",
                  border: "1px solid var(--border-subtle)",
                  cursor:
                    viewMode === "split" ? "ew-resize" : loupeZoom > 0 ? "crosshair" : "default",
                }}
                onPointerDown={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                  const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
                  pointerDownRef.current = { x: e.clientX, y: e.clientY, moved: false };
                  if (viewMode === "split") {
                    draggingSplitRef.current = true;
                    e.currentTarget.setPointerCapture(e.pointerId);
                    if (Math.abs(nx - splitRatio) <= 0.08) {
                      setSplitRatio(nx);
                    }
                  } else if (loupeZoom > 0) {
                    setLoupePos({ x: nx, y: ny });
                  }
                }}
                onPointerMove={updatePointerCoords}
                onPointerUp={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                  const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
                  const wasClick = pointerDownRef.current && !pointerDownRef.current.moved;
                  draggingSplitRef.current = false;
                  pointerDownRef.current = null;
                  if (wasClick && loupeZoom > 0) {
                    setLoupePos({ x: nx, y: ny });
                    setLoupePinned((prev) => !prev);
                  }
                }}
                onPointerLeave={() => {
                  draggingSplitRef.current = false;
                  pointerDownRef.current = null;
                  if (!loupePinned) {
                    setLoupePos(null);
                  }
                }}
              >
                <canvas
                  ref={canvasRef}
                  className="h-full w-full object-contain"
                  style={{ imageRendering: "pixelated" }}
                />

                {/* Top Corner Labels */}
                <div className="pointer-events-none absolute inset-x-3 top-3 flex items-center justify-between gap-2">
                  <span
                    className="rounded-full px-2.5 py-1 font-mono-tabular text-[10px] font-semibold backdrop-blur-md"
                    style={{
                      background: "rgba(7, 9, 15, 0.74)",
                      color: "#e6e9f2",
                      border: "1px solid rgba(138, 180, 248, 0.35)",
                    }}
                  >
                    {viewMode === "diff_x4"
                      ? `RESIDUAL |B - A| x4`
                      : formatTrackBadge("A", committedTracks.trackA)}
                  </span>

                  <span
                    className="rounded-full px-2.5 py-1 font-mono-tabular text-[10px] font-semibold backdrop-blur-md"
                    style={{
                      background: "rgba(7, 9, 15, 0.74)",
                      color: "#7dd3fc",
                      border: "1px solid rgba(56, 189, 248, 0.48)",
                    }}
                  >
                    {formatTrackBadge("B", committedTracks.trackB)}
                  </span>
                </div>

                {/* Draggable Split Handle Pill */}
                {viewMode === "split" && (
                  <div
                    className="pointer-events-none absolute top-1/2 -translate-x-1/2 -translate-y-1/2"
                    style={{ left: `${splitRatio * 100}%` }}
                  >
                    <div
                      className="flex h-10 w-6 items-center justify-center rounded-full"
                      style={{
                        background: "rgba(11, 16, 29, 0.88)",
                        border: "1.5px solid #38bdf8",
                        boxShadow: "0 0 18px rgba(56, 189, 248, 0.65)",
                        color: "#7dd3fc",
                      }}
                    >
                      <svg
                        viewBox="0 0 24 24"
                        className="h-3.5 w-3.5"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      >
                        <path d="M9 7l-4 5 4 5M15 7l4 5-4 5" />
                      </svg>
                    </div>
                  </div>
                )}

                {/* Synchronized 200% / 400% Magnifier Overlay */}
                {loupeZoom > 0 && loupePos && (
                  <div
                    className="pointer-events-none absolute bottom-3 right-3 overflow-hidden rounded-2xl"
                    style={{
                      width: "216px",
                      background: "rgba(7, 9, 15, 0.92)",
                      border: "1.5px solid rgba(56, 189, 248, 0.65)",
                      boxShadow: "0 18px 42px -12px rgba(2, 132, 199, 0.55)",
                    }}
                  >
                    <div
                      className="flex items-center justify-between px-2.5 py-1 font-mono-tabular text-[10px]"
                      style={{
                        background: "rgba(13, 17, 27, 0.95)",
                        borderBottom: "1px solid rgba(255, 255, 255, 0.10)",
                        color: "#7dd3fc",
                      }}
                    >
                      <span>
                        Lupa {loupeZoom * 100}% {loupePinned ? "· Fija" : "· Cursor"}
                      </span>
                      <span style={{ color: "#9aa0b4" }}>A | B</span>
                    </div>
                    <canvas
                      ref={loupeCanvasRef}
                      className="block h-[216px] w-[216px]"
                      style={{ imageRendering: "pixelated" }}
                    />
                  </div>
                )}

                {(frameBusy || labBusy || refreshingViewer) && (
                  <div
                    className="pointer-events-none absolute bottom-3 left-3 flex items-center gap-2 rounded-full px-3 py-1 font-mono-tabular text-[10px] backdrop-blur-md"
                    style={{
                      background: "rgba(7, 9, 15, 0.84)",
                      color: "#7dd3fc",
                      border: "1px solid rgba(56, 189, 248, 0.42)",
                    }}
                  >
                    <span className="pulse-dot" />
                    <span>
                      {refreshingViewer || frameBusy
                        ? "Sincronizando par A+B (swap atomico)..."
                        : "Renderizando Acabado Cine ($0.00)..."}
                    </span>
                  </div>
                )}
              </div>

              {frameError && (
                <div
                  className="mt-3 rounded-2xl p-3 font-mono-tabular text-xs"
                  style={{
                    background: "var(--accent-indigo-soft-bg)",
                    border: "1px solid var(--border-accent)",
                    color: "var(--text-strong)",
                  }}
                >
                  {frameError}
                </div>
              )}

              {/* Frame Scrubber & Stepper Controls */}
              <div className="mt-4 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tabular text-xs">
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => setActiveFrame((prev) => Math.max(0, prev - 10))}
                      className="btn-expressive h-8 px-2.5 text-[11px]"
                    >
                      -10f
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveFrame((prev) => Math.max(0, prev - 1))}
                      className="btn-expressive h-8 px-3 text-xs font-semibold"
                      title="Cuadro anterior (Flecha Izquierda)"
                    >
                      &larr;
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setActiveFrame((prev) => Math.min(totalFrames - 1, prev + 1))
                      }
                      className="btn-expressive h-8 px-3 text-xs font-semibold"
                      title="Cuadro siguiente (Flecha Derecha)"
                    >
                      &rarr;
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setActiveFrame((prev) => Math.min(totalFrames - 1, prev + 10))
                      }
                      className="btn-expressive h-8 px-2.5 text-[11px]"
                    >
                      +10f
                    </button>
                    {viewMode === "split" && (
                      <button
                        type="button"
                        onClick={() => setSplitRatio(0.5)}
                        className="btn-expressive h-8 px-2.5 text-[11px]"
                      >
                        50/50
                      </button>
                    )}
                    {loupePinned && (
                      <button
                        type="button"
                        onClick={() => setLoupePinned(false)}
                        className="btn-expressive h-8 px-2.5 text-[11px]"
                      >
                        Soltar lupa
                      </button>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="font-semibold" style={{ color: "var(--text-strong)" }}>
                      Frame {activeFrame + 1} / {totalFrames}
                    </span>
                    <span style={{ color: "var(--accent-cyan)" }}>
                      {formatTimecodeMs(currentPtsSec)}
                    </span>
                    {canaryOffsetSec > 0 && (
                      <span
                        className="rounded-full px-2 py-0.5 text-[10px]"
                        style={{
                          background: "var(--accent-soft-bg)",
                          color: "var(--accent-blue)",
                        }}
                      >
                        Origen {formatTimecodeMs(canaryOffsetSec + currentPtsSec)}
                      </span>
                    )}
                  </div>
                </div>

                <input
                  type="range"
                  aria-label="Selector de fotograma"
                  min={0}
                  max={Math.max(0, totalFrames - 1)}
                  value={activeFrame}
                  onChange={(e) => setActiveFrame(Number(e.target.value))}
                  className="w-full cursor-pointer accent-blue-500"
                />

                <div
                  className="flex flex-wrap items-center justify-between text-[11px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  <span>
                    Atajos: Flechas &larr; / &rarr; cuadro a cuadro (Shift &plusmn;10f) · Clic en imagen para fijar lupa
                  </span>
                  {mpvStatus?.detail && (
                    <span className="font-mono-tabular" style={{ color: "var(--accent-cyan)" }}>
                      {mpvStatus.detail}
                    </span>
                  )}
                </div>
              </div>
            </div>

            {/* Compact Live Cinema Finish Lab ($0.00 local preview) */}
            <div className="glass-panel rounded-3xl p-5">
              <div className="flex flex-wrap items-center justify-between gap-2.5">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2
                      className="font-display text-sm font-semibold"
                      style={{ color: "var(--text-strong)" }}
                    >
                      Laboratorio de Acabado Cine (Vista Previa en Vivo $0.00)
                    </h2>
                    <span className="gemini-gradient-badge">ADR-08/09 · EAGER FP32</span>
                    {labDirty && (
                      <span
                        className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
                        style={{
                          background: "var(--accent-indigo-soft-bg)",
                          color: "var(--accent-indigo)",
                          border: "1px solid var(--border-accent)",
                        }}
                      >
                        Personalizado · Sin guardar
                      </span>
                    )}
                  </div>
                  <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                    Simula los 5 perfiles cerrados o guarda tus propios ajustes personalizados en SQLite para Masterizacion.
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {labDirty && (
                    <button
                      type="button"
                      onClick={() => {
                        setSaveNameInput(labSelectedCustomId ? labSelectedLabel : "");
                        setSaveDialogOpen((prev) => !prev);
                        setSaveError(null);
                      }}
                      className="btn-gemini-shimmer h-8 px-3 text-[11px] font-semibold"
                    >
                      Guardar perfil...
                    </button>
                  )}

                  <div className="flex items-center gap-2 rounded-2xl px-3 py-1.5" style={{ background: "var(--glass-card-bg)", border: "1px solid var(--border-subtle)" }}>
                    <span className="text-[11px] font-medium" style={{ color: "var(--text-strong)" }}>
                      Ver Mascara Dual
                    </span>
                    <button
                      type="button"
                      role="switch"
                      aria-label="Ver Mascara Dual"
                      aria-checked={labDebugMask}
                      data-checked={labDebugMask ? "true" : "false"}
                      onClick={() => {
                        setLabDebugMask((prev) => {
                          const next = !prev;
                          if (next) ensureCinemaTrackVisible();
                          return next;
                        });
                      }}
                      className="studio-switch"
                    >
                      <span className="studio-switch-thumb" />
                    </button>
                  </div>

                  <button
                    type="button"
                    onClick={() => {
                      const activeCustom = labSelectedCustomId
                        ? customFinishPresets.find((c) => c.preset_id === labSelectedCustomId)
                        : null;
                      if (activeCustom) {
                        applyCustomPreset(activeCustom, true);
                      } else {
                        applyLabPreset(labPreset, true);
                      }
                      setLabDebugMask(false);
                    }}
                    className="btn-expressive h-8 px-3 text-[11px]"
                  >
                    Restablecer preset
                  </button>

                  <button
                    type="button"
                    disabled={labBusy || !cinemaTrackVisible}
                    onClick={() => schedulePreviewFetch("full", true)}
                    className="btn-expressive h-8 px-3 text-[11px] font-semibold"
                  >
                    Refinar 1:1
                  </button>
                </div>
              </div>

              {/* Inline Custom Profile Save Bar */}
              {saveDialogOpen && (
                <div
                  className="mt-3 rounded-2xl p-3"
                  style={{
                    background: "var(--glass-card-active-bg)",
                    border: "1px solid var(--glass-card-active-border)",
                  }}
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <input
                      type="text"
                      aria-label="Nombre del perfil personalizado"
                      value={saveNameInput}
                      onChange={(e) => setSaveNameInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault();
                          void handleSaveProfile();
                        }
                      }}
                      placeholder="Nombre del perfil (ej. Soda Live Cine)"
                      className="studio-input h-8 min-w-[200px] flex-1 text-xs"
                    />
                    <button
                      type="button"
                      disabled={saveBusy}
                      onClick={() => void handleSaveProfile()}
                      className="btn-gemini-shimmer h-8 px-3 text-[11px]"
                    >
                      {saveBusy ? "Guardando..." : "Guardar"}
                    </button>
                    <button
                      type="button"
                      disabled={saveBusy}
                      onClick={() => void handleSaveProfile("Personalizado")}
                      className="btn-expressive h-8 px-2.5 text-[11px]"
                    >
                      Guardar como &quot;Personalizado&quot;
                    </button>
                    <button
                      type="button"
                      disabled={saveBusy}
                      onClick={() => {
                        setSaveDialogOpen(false);
                        setSaveError(null);
                      }}
                      className="btn-expressive h-8 px-2.5 text-[11px]"
                    >
                      Cancelar
                    </button>
                  </div>
                  {saveError && (
                    <p
                      className="mt-1.5 font-mono-tabular text-[11px]"
                      style={{ color: "var(--accent-indigo)" }}
                    >
                      {saveError}
                    </p>
                  )}
                </div>
              )}

              {/* 5 Closed Factory Presets + Saved Custom Profiles + Personalizado Pill */}
              <div className="mt-3 flex flex-wrap items-center gap-1.5">
                {CINEMA_FINISH_PRESETS.map((profile) => {
                  const selected =
                    !labDirty && !labSelectedCustomId && labPreset === profile.name;
                  return (
                    <button
                      key={profile.name}
                      type="button"
                      onClick={() => applyLabPreset(profile.name, true)}
                      className={`cursor-pointer rounded-xl px-2.5 py-1 text-[11px] font-medium transition-all ${
                        selected ? "btn-gemini-shimmer" : "btn-expressive"
                      }`}
                    >
                      {profile.name}
                    </button>
                  );
                })}

                {customFinishPresets.map((custom) => {
                  const selected = !labDirty && labSelectedCustomId === custom.preset_id;
                  return (
                    <div key={custom.preset_id} className="inline-flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => applyCustomPreset(custom, true)}
                        className={`cursor-pointer rounded-xl px-2.5 py-1 text-[11px] font-medium transition-all ${
                          selected ? "btn-gemini-shimmer" : "btn-expressive"
                        }`}
                        title={`Perfil guardado (base: ${custom.base_preset})`}
                      >
                        {custom.name}
                      </button>
                      <button
                        type="button"
                        aria-label={`Eliminar perfil ${custom.name}`}
                        title={`Eliminar ${custom.name}`}
                        onClick={async () => {
                          try {
                            await onDeleteCustomFinishPreset(custom.preset_id);
                          } catch (err) {
                            setLabError(err instanceof Error ? err.message : "No se pudo eliminar el perfil.");
                          }
                        }}
                        className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-lg font-mono-tabular text-[10px]"
                        style={{
                          background: "var(--glass-card-bg)",
                          border: "1px solid var(--border-subtle)",
                          color: "var(--text-muted)",
                        }}
                      >
                        x
                      </button>
                    </div>
                  );
                })}

                {/* Dedicated Personalizado Pill */}
                <button
                  type="button"
                  onClick={() => {
                    const savedPersonalizado = customFinishPresets.find(
                      (c) => c.name.toLowerCase() === "personalizado"
                    );
                    if (!labDirty && savedPersonalizado) {
                      applyCustomPreset(savedPersonalizado, true);
                    } else {
                      ensureCinemaTrackVisible();
                      setSaveDialogOpen((prev) => !prev);
                    }
                  }}
                  className={`cursor-pointer rounded-xl px-2.5 py-1 text-[11px] font-semibold transition-all ${
                    labDirty ? "btn-gemini-shimmer" : "btn-expressive"
                  }`}
                >
                  {labDirty ? "Personalizado *" : "Personalizado"}
                </button>
              </div>

              {/* 3 Clean Category Tabs + ADR-09 Level Selector + Ver Todos */}
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                <div className="segmented-track">
                  {(
                    [
                      { id: "analytic_v1" as IntelligenceLevel, label: "Nivel 1 Analitico" },
                      { id: "neural_3d_v2" as IntelligenceLevel, label: "Nivel 2 Cine 3D" },
                      { id: "span_ultra" as IntelligenceLevel, label: "Nivel 3 Ultra SPAN+3D" },
                    ] as const
                  ).map((lvl) => (
                    <button
                      key={lvl.id}
                      type="button"
                      onClick={() => {
                        ensureCinemaTrackVisible();
                        setLabIntelligenceLevel(lvl.id);
                      }}
                      className={`segmented-item px-2.5 py-1 text-[11px] ${
                        labIntelligenceLevel === lvl.id ? "segmented-item-active" : ""
                      }`}
                    >
                      {lvl.label}
                    </button>
                  ))}
                </div>
                <span
                  className="max-w-full break-all font-mono-tabular text-[10px]"
                  style={{ color: "var(--accent-cyan)" }}
                  title={labDepthBackend}
                >
                  Motor 3D: {formatDepthBackendLabel(labDepthBackend)} · Nivel: {labIntelligenceLevel}
                </span>
              </div>

              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="segmented-track">
                  {(
                    [
                      { id: "inteligencia_3d" as LabTab, label: "Inteligencia 3D" },
                      { id: "color_cine" as LabTab, label: "Color y Cine" },
                      { id: "detalle_grano" as LabTab, label: "Detalle y Grano" },
                      { id: "todos" as LabTab, label: "Ver todos" },
                    ] as const
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setLabTab(tab.id)}
                      className={`segmented-item px-3 py-1 text-[11px] ${
                        labTab === tab.id ? "segmented-item-active" : ""
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
                <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
                  {labTab === "inteligencia_3d"
                    ? "ADR-09 Nivel 1/2/3 · Dehaze / Glow Shield / Piel / 3D"
                    : labTab === "color_cine"
                    ? "Etalonaje FP32 · AgX / CAT16 / LUT 2383"
                    : labTab === "detalle_grano"
                    ? "CAS + Grano 35mm Philox"
                    : "Todos los controles ADR-08 + ADR-09"}
                </span>
              </div>

              {/* Compact Tabbed Calibration Sliders */}
              <div className="mt-2.5 grid grid-cols-2 gap-2.5 lg:grid-cols-3">
                {[
                  {
                    id: "lab-dehaze",
                    group: "inteligencia_3d" as LabTab,
                    label: "Desempanado Humo (Dehaze Inteligente)",
                    value: labDehaze,
                    min: 0,
                    max: 0.85,
                    step: 0.01,
                    fmt: (v: number) => v.toFixed(2),
                    onChange: setLabDehaze,
                  },
                  {
                    id: "lab-glow-shield",
                    group: "inteligencia_3d" as LabTab,
                    label: "Escudo Focos (Glow Shield)",
                    value: labGlowShield,
                    min: 0,
                    max: 1.0,
                    step: 0.02,
                    fmt: (v: number) => v.toFixed(2),
                    onChange: setLabGlowShield,
                  },
                  {
                    id: "lab-skin",
                    group: "inteligencia_3d" as LabTab,
                    label: "Recuperacion Piel (CAT16)",
                    value: labSkinRecovery,
                    min: 0,
                    max: 0.75,
                    step: 0.01,
                    fmt: (v: number) => v.toFixed(2),
                    onChange: setLabSkinRecovery,
                  },
                  {
                    id: "lab-sculpt",
                    group: "inteligencia_3d" as LabTab,
                    label: "Escultura 3D (Sujeto/Fondo)",
                    value: labDepthSculpt,
                    min: 0,
                    max: 1.0,
                    step: 0.02,
                    fmt: (v: number) => v.toFixed(2),
                    onChange: setLabDepthSculpt,
                  },
                  {
                    id: "lab-contrast",
                    group: "color_cine" as LabTab,
                    label: "Contraste Filmico",
                    value: labContrast,
                    min: 0.9,
                    max: 1.25,
                    step: 0.01,
                    fmt: (v: number) => `${v.toFixed(2)}x`,
                    onChange: setLabContrast,
                  },
                  {
                    id: "lab-temp",
                    group: "color_cine" as LabTab,
                    label: "Temperatura (CAT16)",
                    value: labTemperature,
                    min: -0.5,
                    max: 0.5,
                    step: 0.02,
                    fmt: (v: number) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2)),
                    onChange: setLabTemperature,
                  },
                  {
                    id: "lab-vibrance",
                    group: "color_cine" as LabTab,
                    label: "Vibrance (OkLCh)",
                    value: labVibrance,
                    min: -0.25,
                    max: 0.35,
                    step: 0.01,
                    fmt: (v: number) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2)),
                    onChange: setLabVibrance,
                  },
                  {
                    id: "lab-soft-toe",
                    group: "color_cine" as LabTab,
                    label: "Limpieza Humo (Soft-Toe)",
                    value: labSoftToe,
                    min: 0,
                    max: 0.008,
                    step: 0.0005,
                    fmt: (v: number) => v.toFixed(4),
                    onChange: setLabSoftToe,
                  },
                  {
                    id: "lab-halation",
                    group: "color_cine" as LabTab,
                    label: "Halacion Lineal",
                    value: labHalation,
                    min: 0,
                    max: 0.5,
                    step: 0.01,
                    fmt: (v: number) => v.toFixed(2),
                    onChange: setLabHalation,
                  },
                  {
                    id: "lab-lut",
                    group: "color_cine" as LabTab,
                    label: "Mezcla LUT 2383",
                    value: labLutBlend,
                    min: 0,
                    max: 1,
                    step: 0.01,
                    fmt: (v: number) => v.toFixed(2),
                    onChange: setLabLutBlend,
                  },
                  {
                    id: "lab-cas",
                    group: "detalle_grano" as LabTab,
                    label: "Micro-Detalle CAS",
                    value: labCas,
                    min: 0,
                    max: 0.85,
                    step: 0.01,
                    fmt: (v: number) => v.toFixed(2),
                    onChange: setLabCas,
                  },
                  {
                    id: "lab-grain",
                    group: "detalle_grano" as LabTab,
                    label: "Grano 35mm",
                    value: labGrain,
                    min: 0,
                    max: 0.03,
                    step: 0.001,
                    fmt: (v: number) => v.toFixed(3),
                    onChange: setLabGrain,
                  },
                ]
                  .filter((slider) => labTab === "todos" || slider.group === labTab)
                  .map((slider) => (
                  <div key={slider.id} className="glass-card rounded-2xl px-3 py-2">
                    <div className="mb-1 flex items-center justify-between gap-2">
                      <label
                        htmlFor={slider.id}
                        className="text-[11px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        {slider.label}
                      </label>
                      <span
                        className="font-mono-tabular text-[11px] font-semibold"
                        style={{ color: "var(--accent-cyan)" }}
                      >
                        {slider.fmt(slider.value)}
                      </span>
                    </div>
                    <input
                      id={slider.id}
                      type="range"
                      min={slider.min}
                      max={slider.max}
                      step={slider.step}
                      value={slider.value}
                      onChange={(e) => {
                        ensureCinemaTrackVisible();
                        slider.onChange(Number(e.target.value));
                      }}
                      onPointerUp={handleSliderRelease}
                      onKeyUp={handleSliderRelease}
                      className="w-full cursor-pointer accent-blue-500"
                    />
                  </div>
                ))}
              </div>

              {labError && (
                <div
                  className="mt-3 rounded-2xl p-3 font-mono-tabular text-xs"
                  style={{
                    background: "var(--accent-indigo-soft-bg)",
                    border: "1px solid var(--border-accent)",
                    color: "var(--text-strong)",
                  }}
                >
                  {labError}
                </div>
              )}
            </div>
          </div>

          {/* Right Column (3/12): Compact QA Traffic Light Verdict, Metadata, RAM/VRAM & Clickable Alerts */}
          <div className="exec-stagger-3 space-y-3.5 xl:col-span-3">
            {/* QA Verdict Card */}
            <div className="glass-panel rounded-2xl p-4">
              <div className="flex items-center justify-between gap-2">
                <h2
                  className="font-display text-sm font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Semaforo QA Forense
                </h2>
                {qaReport && (
                  <span
                    className="font-mono-tabular text-[10px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    exit {qaReport.exit_code} · {qaReport.elapsed_s.toFixed(2)}s
                  </span>
                )}
              </div>

              {qaLoading && !qaReport ? (
                <div className="py-8 text-center font-mono-tabular text-xs" style={{ color: "var(--accent-cyan)" }}>
                  Ejecutando mp4_atoms + SeamAuditor + VisualMetrics...
                </div>
              ) : qaError ? (
                <div
                  className="mt-3 rounded-2xl p-3 text-xs"
                  style={{
                    background: "var(--accent-indigo-soft-bg)",
                    border: "1px solid var(--border-accent)",
                    color: "var(--text-strong)",
                  }}
                >
                  {qaError}
                </div>
              ) : qaReport && vStyle ? (
                <div className="mt-3 space-y-4">
                  {/* Verdict Banner (strictly cool spectrum) */}
                  <div
                    className="flex items-center justify-between rounded-2xl px-4 py-3"
                    style={{
                      background: vStyle.bg,
                      border: `1px solid ${vStyle.border}`,
                      color: vStyle.fg,
                    }}
                  >
                    <div>
                      <div className="font-display text-base font-extrabold tracking-tight">
                        {vStyle.label}
                      </div>
                      <div className="mt-0.5 font-mono-tabular text-[10px] opacity-85">
                        {qaReport.atoms.codec_name.toUpperCase()} {qaReport.atoms.profile} ·{" "}
                        {formatBytes(qaReport.atoms.file_size_bytes)}
                      </div>
                    </div>
                    <span className="font-mono-tabular text-xs font-bold">
                      {qaReport.atoms.nb_read_packets}f
                    </span>
                  </div>

                  {/* Bitstream & BT.709 10-bit Specs */}
                  <div className="grid grid-cols-2 gap-2">
                    {[
                      {
                        label: "Resolucion",
                        val: `${qaReport.atoms.width}x${qaReport.atoms.height}`,
                      },
                      {
                        label: "Formato Pixel",
                        val: qaReport.atoms.pix_fmt,
                      },
                      {
                        label: "Color VUI/NCLC",
                        val: `${qaReport.atoms.color_primaries} ${qaReport.atoms.color_range}`,
                      },
                      {
                        label: "SAR / DAR",
                        val: `${qaReport.atoms.sar} · ${qaReport.atoms.dar || "N/A"}`,
                      },
                      {
                        label: "Cadencia CFR",
                        val: `${qaReport.atoms.r_frame_rate} (${qaReport.atoms.is_cfr ? "CFR" : "VFR"})`,
                      },
                      {
                        label: "Faststart MP4",
                        val:
                          qaReport.atoms.iso_bmff.moov_before_mdat === null
                            ? qaReport.atoms.container_format
                            : qaReport.atoms.iso_bmff.moov_before_mdat
                            ? "moov < mdat"
                            : "mdat < moov",
                      },
                      {
                        label: "FFT 2D (2.o pico)",
                        val: `${qaReport.visual.fft_hpr_nyq_diag_db_2nd_max.toFixed(2)} dB`,
                      },
                      {
                        label: "Piso negro p05",
                        val: qaReport.visual.black_floor_p05.toFixed(4),
                      },
                    ].map((item) => (
                      <div key={item.label} className="glass-card rounded-2xl p-2.5">
                        <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                          {item.label}
                        </div>
                        <div
                          className="mt-0.5 truncate font-mono-tabular text-xs font-semibold"
                          style={{ color: "var(--text-strong)" }}
                          title={item.val}
                        >
                          {item.val}
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Hardware Peaks & Real Cost */}
                  <div
                    className="grid grid-cols-3 gap-2 border-t pt-3"
                    style={{ borderColor: "var(--border-subtle)" }}
                  >
                    <div className="glass-card rounded-2xl p-2.5">
                      <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                        Pico RAM
                      </div>
                      <div
                        className="mt-0.5 font-mono-tabular text-xs font-semibold"
                        style={{ color: "var(--accent-blue)" }}
                      >
                        {typeof peakRam === "number" ? `${peakRam.toFixed(2)} GiB` : "N/A"}
                      </div>
                    </div>
                    <div className="glass-card rounded-2xl p-2.5">
                      <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                        Pico VRAM
                      </div>
                      <div
                        className="mt-0.5 font-mono-tabular text-xs font-semibold"
                        style={{ color: "var(--accent-cyan)" }}
                      >
                        {typeof peakVram === "number" ? `${peakVram.toFixed(2)} GB` : "N/A"}
                      </div>
                    </div>
                    <div className="glass-card rounded-2xl p-2.5">
                      <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                        Costo Real
                      </div>
                      <div
                        className="mt-0.5 font-mono-tabular text-xs font-semibold"
                        style={{ color: "var(--text-strong)" }}
                      >
                        {typeof actualUsd === "number" ? `$${actualUsd.toFixed(4)}` : "$0.0000"}
                      </div>
                    </div>
                  </div>

                  {hasSiliconMetrics && (
                    <div
                      className="rounded-2xl p-3"
                      style={{
                        background: "var(--glass-card-bg)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
                      <div className="mb-2 flex items-center justify-between gap-2">
                        <span
                          className="font-display text-xs font-semibold"
                          style={{ color: "var(--text-strong)" }}
                        >
                          Aceleracion de Silicio (ADR-10)
                        </span>
                        {typeof effectiveScale === "string" && (
                          <span
                            className="font-mono-tabular text-[10px] font-semibold"
                            style={{ color: "var(--accent-cyan)" }}
                          >
                            Escala {effectiveScale}
                          </span>
                        )}
                      </div>
                      <div className="grid grid-cols-2 gap-2 font-mono-tabular text-[11px]">
                        <div>
                          <span style={{ color: "var(--text-muted)" }}>VAE Accel: </span>
                          <span style={{ color: "var(--accent-cyan)" }}>
                            {typeof vaeAccelMode === "string" ? vaeAccelMode : "N/A"}
                          </span>
                        </div>
                        <div>
                          <span style={{ color: "var(--text-muted)" }}>Mega-Cache: </span>
                          <span style={{ color: "var(--text-strong)" }}>
                            {megaCacheHit === true ? "HIT" : megaCacheHit === false ? "COLD" : "N/A"}
                          </span>
                        </div>
                        <div>
                          <span style={{ color: "var(--text-muted)" }}>Zero-Copy NVENC: </span>
                          <span style={{ color: "var(--accent-blue)" }}>
                            {nvcodecZeroCopy === true
                              ? "PyNvVideoCodec"
                              : nvcodecZeroCopy === false
                              ? "Fallback Pinned p6"
                              : "N/A"}
                          </span>
                        </div>
                        <div>
                          <span style={{ color: "var(--text-muted)" }}>Encode/DiT/Decode: </span>
                          <span style={{ color: "var(--text-strong)" }}>
                            {typeof vaeEncodeSec === "number" ? `${vaeEncodeSec.toFixed(2)}s` : "-"} /{" "}
                            {typeof ditSec === "number" ? `${ditSec.toFixed(2)}s` : "-"} /{" "}
                            {typeof vaeDecodeSec === "number" ? `${vaeDecodeSec.toFixed(2)}s` : "-"}
                          </span>
                        </div>
                        {typeof nvencSec === "number" && (
                          <div className="col-span-2">
                            <span style={{ color: "var(--text-muted)" }}>Carril 3 NVENC: </span>
                            <span style={{ color: "var(--text-strong)" }}>
                              {nvencSec.toFixed(2)}s
                            </span>
                          </div>
                        )}
                        {typeof qaIntelligenceLevel === "string" && (
                          <div>
                            <span style={{ color: "var(--text-muted)" }}>ADR-09 Nivel: </span>
                            <span style={{ color: "var(--accent-cyan)" }}>{qaIntelligenceLevel}</span>
                          </div>
                        )}
                        {typeof qaDepthBackend === "string" && (
                          <div className="col-span-2 min-w-0">
                            <span style={{ color: "var(--text-muted)" }}>Depth Backend: </span>
                            <span
                              className="break-all"
                              style={{ color: "var(--text-strong)" }}
                              title={qaDepthBackend}
                            >
                              {formatDepthBackendLabel(qaDepthBackend)}
                            </span>
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  {(qaReport.vfi || qaReport.atoms.fps_float >= 50) && (
                    <div
                      className="mt-3 rounded-2xl p-3"
                      style={{
                        background: "var(--glass-card-bg)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
                      <div className="mb-2 flex items-center justify-between gap-2">
                        <span
                          className="font-display text-xs font-semibold"
                          style={{ color: "var(--text-strong)" }}
                        >
                          Auditor VFI RIFE v4.25 (59.94p)
                        </span>
                        <span
                          className="font-mono-tabular text-[10px] font-bold"
                          style={{
                            color: qaReport.vfi?.passed
                              ? "var(--accent-cyan)"
                              : "var(--accent-indigo)",
                          }}
                        >
                          {qaReport.vfi ? qaReport.vfi.status : "59.94p"}
                        </span>
                      </div>
                      {qaReport.vfi ? (
                        <div className="grid grid-cols-2 gap-2 font-mono-tabular text-[11px]">
                          <div>
                            <span style={{ color: "var(--text-muted)" }}>False Freeze: </span>
                            <span
                              style={{
                                color:
                                  qaReport.vfi.false_freeze_pct < 0.8
                                    ? "var(--accent-cyan)"
                                    : "var(--accent-indigo)",
                              }}
                            >
                              {qaReport.vfi.false_freeze_pct.toFixed(2)}% (&lt;0.8%)
                            </span>
                          </div>
                          <div>
                            <span style={{ color: "var(--text-muted)" }}>Linear Blend: </span>
                            <span
                              style={{
                                color:
                                  qaReport.vfi.linear_blend_pct < 0.5
                                    ? "var(--accent-cyan)"
                                    : "var(--accent-indigo)",
                              }}
                            >
                              {qaReport.vfi.linear_blend_pct.toFixed(2)}% (&lt;0.5%)
                            </span>
                          </div>
                          <div>
                            <span style={{ color: "var(--text-muted)" }}>FLASH / CUT: </span>
                            <span style={{ color: "var(--text-strong)" }}>
                              {qaReport.vfi.flash_count} / {qaReport.vfi.cut_count}
                            </span>
                          </div>
                          <div>
                            <span style={{ color: "var(--text-muted)" }}>WHIP / INTERP: </span>
                            <span style={{ color: "var(--text-strong)" }}>
                              {qaReport.vfi.whip_pan_count} / {qaReport.vfi.interpolate_count}
                            </span>
                          </div>
                        </div>
                      ) : (
                        <div className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                          Esperando vfi_decisions.json para auditar tripletas 59.94p.
                        </div>
                      )}
                    </div>
                  )}

                  {(() => {
                    const audioSync: AudioSyncReport | null =
                      qaReport.audio_sync ??
                      (qaReport.telemetry &&
                      typeof qaReport.telemetry.audio_sync === "object" &&
                      qaReport.telemetry.audio_sync !== null
                        ? (qaReport.telemetry.audio_sync as AudioSyncReport)
                        : null);
                    if (!audioSync) return null;
                    return (
                    <div
                      className="mt-3 rounded-2xl p-3"
                      style={{
                        background: "var(--glass-card-bg)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
                      <div className="mb-2 flex items-center justify-between gap-2">
                        <span
                          className="font-display text-xs font-semibold"
                          style={{ color: "var(--text-strong)" }}
                        >
                          Audio & Sincronia (ADR-05)
                        </span>
                        <span
                          className="font-mono-tabular text-[10px] font-bold"
                          style={{
                            color: audioSync.passed
                              ? "var(--accent-cyan)"
                              : "var(--accent-indigo)",
                          }}
                        >
                          {audioSync.status} · {audioSync.profile_effective}
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-2 font-mono-tabular text-[11px]">
                        <div>
                          <span style={{ color: "var(--text-muted)" }}>LUFS FLAC / AAC: </span>
                          <span style={{ color: "var(--text-strong)" }}>
                            {audioSync.mkv_flac_path ? audioSync.archival_lufs.toFixed(2) : "—"} /{" "}
                            {audioSync.mp4_aac_path ? audioSync.lossy_lufs.toFixed(2) : "—"}
                          </span>
                        </div>
                        <div>
                          <span style={{ color: "var(--text-muted)" }}>True Peak FLAC / AAC: </span>
                          <span style={{ color: "var(--text-strong)" }}>
                            {audioSync.mkv_flac_path ? audioSync.archival_true_peak_dbtp.toFixed(2) : "—"} /{" "}
                            {audioSync.mp4_aac_path ? audioSync.lossy_true_peak_dbtp.toFixed(2) : "—"} dBTP
                          </span>
                        </div>
                        <div>
                          <span style={{ color: "var(--text-muted)" }}>GCC-PHAT: </span>
                          <span style={{ color: "var(--text-strong)" }}>
                            {audioSync.offset_ms >= 0 ? "+" : ""}
                            {audioSync.offset_ms.toFixed(2)} ms
                          </span>
                        </div>
                        <div>
                          <span style={{ color: "var(--text-muted)" }}>Deriva: </span>
                          <span style={{ color: "var(--text-strong)" }}>
                            {audioSync.drift_ms >= 0 ? "+" : ""}
                            {audioSync.drift_ms.toFixed(2)} ms
                          </span>
                        </div>
                      </div>
                    </div>
                    );
                  })()}
                </div>
              ) : null}
            </div>

            {/* Clickable Alerts & Segment Seams List */}
            <div className="glass-panel rounded-3xl p-5">
              <div className="mb-3 flex items-center justify-between">
                <h2
                  className="font-display text-sm font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Alertas y Costuras Clicables
                </h2>
                <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                  {qaReport ? `${qaReport.alerts.length} items` : "0 items"}
                </span>
              </div>

              {!qaReport || qaReport.alerts.length === 0 ? (
                <div
                  className="rounded-2xl p-4 text-center text-xs"
                  style={{
                    background: "var(--glass-card-bg)",
                    border: "1px solid var(--border-subtle)",
                    color: "var(--text-secondary)",
                  }}
                >
                  Cero anomalias detectadas en bitstream, FFT 2D, humo oscuro y fronteras de segmento.
                </div>
              ) : (
                <div className="max-h-[300px] space-y-2 overflow-y-auto pr-1">
                  {qaReport.alerts.map((alert) => {
                    const st = verdictStyle(alert.status);
                    const isCurrent = alert.frame === activeFrame;
                    return (
                      <button
                        key={alert.id}
                        type="button"
                        onClick={() => handleJumpToAlert(alert)}
                        className={`w-full cursor-pointer rounded-2xl p-3 text-left ${
                          isCurrent ? "glass-card-active" : "glass-card"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span
                            className="font-display text-xs font-semibold"
                            style={{ color: "var(--text-strong)" }}
                          >
                            {alert.title}
                          </span>
                          <span
                            className="rounded-full px-2 py-0.5 font-mono-tabular text-[10px] font-semibold"
                            style={{
                              background: st.bg,
                              color: st.fg,
                              border: `1px solid ${st.border}`,
                            }}
                          >
                            {alert.status} · f{alert.frame}
                          </span>
                        </div>
                        <p
                          className="mt-1 text-[11px] leading-relaxed"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {alert.detail}
                        </p>
                        <div
                          className="mt-1.5 flex flex-wrap gap-3 font-mono-tabular text-[10px]"
                          style={{ color: "var(--accent-cyan)" }}
                        >
                          <span>PTS {formatTimecodeMs(alert.timestamp_sec)}</span>
                          {typeof alert.delta_luma === "number" && (
                            <span>dL {alert.delta_luma.toFixed(4)}</span>
                          )}
                          {typeof alert.delta_chroma === "number" && (
                            <span>dC {alert.delta_chroma.toFixed(4)}</span>
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Deepgram Nova-3 Synchronized Subtitles (.SRT / .VTT) */}
            <div className="glass-panel rounded-3xl p-5">
              <div className="mb-3 flex items-center justify-between gap-2">
                <div>
                  <h2
                    className="font-display text-sm font-semibold"
                    style={{ color: "var(--text-strong)" }}
                  >
                    Subtitulos · Deepgram Nova-3
                  </h2>
                  <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                    Transcripcion sincronizada bajo demanda sobre el audio masterizado.
                  </p>
                </div>
                <span
                  className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[10px] font-semibold uppercase"
                  style={{
                    background:
                      subtitles?.status === "ready"
                        ? "var(--accent-cyan-soft-bg)"
                        : "var(--glass-track-bg)",
                    color:
                      subtitles?.status === "ready"
                        ? "var(--accent-cyan)"
                        : "var(--text-muted)",
                  }}
                >
                  {subtitlesBusy
                    ? "Generando"
                    : subtitlesLoading
                    ? "Cargando"
                    : subtitles?.status === "ready"
                    ? "Listo"
                    : "Pendiente"}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="segmented-track">
                  {(
                    [
                      { value: "es", label: "Espanol (es)" },
                      { value: "multi", label: "Multilingue (multi)" },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      disabled={subtitlesBusy}
                      onClick={() => setSubtitleLang(opt.value)}
                      className={`segmented-item px-2.5 py-1 text-[11px] ${
                        subtitleLang === opt.value ? "segmented-item-active" : ""
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  disabled={subtitlesBusy || !activeEntry}
                  onClick={() => void handleGenerateSubtitles()}
                  className="btn-gemini-shimmer h-8 px-3.5 text-xs"
                >
                  {subtitlesBusy ? "Transcribiendo..." : "Generar .SRT / .VTT"}
                </button>
              </div>

              {subtitlesError && (
                <div
                  className="mt-3 rounded-2xl p-3 text-xs leading-relaxed"
                  style={{
                    background: "var(--accent-indigo-soft-bg)",
                    border: "1px solid var(--border-accent)",
                    color: "var(--text-strong)",
                  }}
                >
                  {subtitlesError}
                </div>
              )}

              {subtitles?.status === "ready" && (
                <div className="mt-3 space-y-2 text-xs">
                  <div className="grid grid-cols-3 gap-2 font-mono-tabular">
                    <div className="glass-card rounded-xl px-2.5 py-2">
                      <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                        Bloques
                      </div>
                      <div className="mt-0.5 font-semibold" style={{ color: "var(--text-strong)" }}>
                        {subtitles.segment_count ?? "--"}
                      </div>
                    </div>
                    <div className="glass-card rounded-xl px-2.5 py-2">
                      <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                        Idioma
                      </div>
                      <div className="mt-0.5 font-semibold" style={{ color: "var(--text-strong)" }}>
                        {subtitles.language ?? subtitleLang}
                      </div>
                    </div>
                    <div className="glass-card rounded-xl px-2.5 py-2">
                      <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                        Costo USD
                      </div>
                      <div className="mt-0.5 font-semibold" style={{ color: "var(--accent-cyan)" }}>
                        {typeof subtitles.estimated_usd === "number"
                          ? `$${subtitles.estimated_usd.toFixed(4)}`
                          : "--"}
                      </div>
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    {subtitles.srt_path && (
                      <div className="glass-card flex items-center justify-between gap-2 rounded-xl px-3 py-2">
                        <div className="min-w-0">
                          <span
                            className="mr-2 font-mono-tabular text-[10px] font-bold"
                            style={{ color: "var(--accent-cyan)" }}
                          >
                            .SRT
                          </span>
                          <span
                            className="selectable-text truncate font-mono-tabular text-[10px]"
                            style={{ color: "var(--text-secondary)" }}
                            title={subtitles.srt_path}
                          >
                            {subtitles.srt_path}
                          </span>
                        </div>
                        <button
                          type="button"
                          onClick={() => void onRevealPath(subtitles.srt_path!)}
                          className="btn-expressive h-6 shrink-0 px-2 text-[10px]"
                        >
                          Abrir
                        </button>
                      </div>
                    )}

                    {subtitles.vtt_path && (
                      <div className="glass-card flex items-center justify-between gap-2 rounded-xl px-3 py-2">
                        <div className="min-w-0">
                          <span
                            className="mr-2 font-mono-tabular text-[10px] font-bold"
                            style={{ color: "var(--accent-cyan)" }}
                          >
                            .VTT
                          </span>
                          <span
                            className="selectable-text truncate font-mono-tabular text-[10px]"
                            style={{ color: "var(--text-secondary)" }}
                            title={subtitles.vtt_path}
                          >
                            {subtitles.vtt_path}
                          </span>
                        </div>
                        <button
                          type="button"
                          onClick={() => void onRevealPath(subtitles.vtt_path!)}
                          className="btn-expressive h-6 shrink-0 px-2 text-[10px]"
                        >
                          Abrir
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
