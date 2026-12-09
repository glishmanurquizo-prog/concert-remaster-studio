import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, apiFetchBlob, apiRequest } from "../lib/api";
import {
  CINEMA_FINISH_PRESETS,
  type BatchDetail,
  type CinemaFinishPresetName,
  type MpvActionResult,
  type QAClickableAlert,
  type QAReport,
  type QAVerdict,
  type SongRecord,
} from "../types/studio";

type ViewMode = "split" | "side_by_side" | "diff_x4";
type LoupeZoom = 0 | 2 | 4;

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

export function QAViewerPanel({
  batches,
  initialSongId,
  onRevealPath,
  onGoToMonitor,
}: QAViewerPanelProps) {
  const completedSongs = useMemo<CompletedSongOption[]>(() => {
    const items: CompletedSongOption[] = [];
    for (const batch of batches) {
      const isCanary = batch.preset_id === "canary-129f";
      for (const song of batch.songs) {
        if (song.output_mp4_path) {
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
  const [splitRatio, setSplitRatio] = useState<number>(0.5);
  const [loupeZoom, setLoupeZoom] = useState<LoupeZoom>(2);
  const [loupePos, setLoupePos] = useState<{ x: number; y: number } | null>(null);
  const [loupePinned, setLoupePinned] = useState(false);

  const [activeFrame, setActiveFrame] = useState(0);
  const [frameBusy, setFrameBusy] = useState(false);
  const [frameError, setFrameError] = useState<string | null>(null);
  const [premasterMissing, setPremasterMissing] = useState(false);

  const [mpvStatus, setMpvStatus] = useState<MpvActionResult | null>(null);
  const [mpvBusy, setMpvBusy] = useState(false);

  // Live ADR-08 Cinema Finish Lab ($0.00 local preview)
  const [labPreset, setLabPreset] = useState<CinemaFinishPresetName>(
    "Archival Puro (Bypass 100%)"
  );
  const [labCas, setLabCas] = useState<number>(0.0);
  const [labSoftToe, setLabSoftToe] = useState<number>(0.0);
  const [labContrast, setLabContrast] = useState<number>(1.0);
  const [labTemperature, setLabTemperature] = useState<number>(0.0);
  const [labVibrance, setLabVibrance] = useState<number>(0.0);
  const [labGrain, setLabGrain] = useState<number>(0.0);
  const [labDebugMask, setLabDebugMask] = useState<boolean>(false);
  const [labBusy, setLabBusy] = useState<boolean>(false);
  const [labError, setLabError] = useState<string | null>(null);

  const labActive = useMemo(() => {
    if (labDebugMask) return true;
    if (labPreset !== "Archival Puro (Bypass 100%)") return true;
    return (
      labCas > 0.0001 ||
      labSoftToe > 0.00001 ||
      Math.abs(labContrast - 1.0) > 0.0001 ||
      Math.abs(labTemperature) > 0.0001 ||
      Math.abs(labVibrance) > 0.0001 ||
      labGrain > 0.0001
    );
  }, [labPreset, labCas, labSoftToe, labContrast, labTemperature, labVibrance, labGrain, labDebugMask]);

  const applyLabPreset = useCallback((presetName: CinemaFinishPresetName) => {
    const spec =
      CINEMA_FINISH_PRESETS.find((p) => p.name === presetName) ?? CINEMA_FINISH_PRESETS[0];
    setLabPreset(spec.name);
    setLabCas(spec.defaults.cas_sharpness);
    setLabSoftToe(spec.defaults.soft_toe);
    setLabContrast(spec.defaults.filmic_contrast);
    setLabTemperature(spec.defaults.temperature);
    setLabVibrance(spec.defaults.oklab_vibrance);
    setLabGrain(spec.defaults.grain_strength_luma);
  }, []);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingSplitRef = useRef(false);
  const pointerDownRef = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const bitmapCacheRef = useRef<Map<string, ImageBitmap>>(new Map());
  const currentBitmapsRef = useRef<{
    master: ImageBitmap | null;
    premaster: ImageBitmap | null;
    finishPreview: ImageBitmap | null;
  }>({ master: null, premaster: null, finishPreview: null });

  const totalFrames = Math.max(1, qaReport?.atoms.nb_read_packets ?? 129);
  const fpsFloat = qaReport?.atoms.fps_float && qaReport.atoms.fps_float > 0
    ? qaReport.atoms.fps_float
    : 30000 / 1001;
  const currentPtsSec = activeFrame / fpsFloat;
  const canaryOffsetSec = qaReport?.canary_start_sec ?? activeEntry?.canaryStartSec ?? 0;

  // Cleanup cached ImageBitmaps on unmount
  useEffect(() => {
    const cache = bitmapCacheRef.current;
    const current = currentBitmapsRef.current;
    return () => {
      for (const bmp of cache.values()) {
        bmp.close();
      }
      cache.clear();
      if (current.finishPreview) {
        current.finishPreview.close();
        current.finishPreview = null;
      }
    };
  }, []);

  const loadQaReport = useCallback(async (songId: string, force = false) => {
    if (!songId) return;
    setQaLoading(true);
    setQaError(null);
    try {
      const url = `/api/qa/${encodeURIComponent(songId)}/report${force ? "?force=true" : ""}`;
      const report = await apiRequest<QAReport>(url);
      setQaReport(report);
      setActiveFrame((prev) =>
        Math.min(prev, Math.max(0, (report.atoms.nb_read_packets || 1) - 1))
      );
    } catch (err) {
      setQaError(err instanceof Error ? err.message : "No se pudo generar el reporte QA.");
      setQaReport(null);
    } finally {
      setQaLoading(false);
    }
  }, []);

  // Load QA report & check mpv status when selected song changes
  useEffect(() => {
    if (!selectedSongId) {
      setQaReport(null);
      setMpvStatus(null);
      return;
    }
    setActiveFrame(0);
    setPremasterMissing(false);
    setLoupePinned(false);
    void loadQaReport(selectedSongId, false);
    apiRequest<MpvActionResult>(`/api/viewer/${encodeURIComponent(selectedSongId)}/mpv`, {
      method: "POST",
      body: JSON.stringify({ action: "status" }),
    })
      .then(setMpvStatus)
      .catch(() => setMpvStatus(null));
  }, [selectedSongId, loadQaReport]);

  const fetchBitmap = useCallback(
    async (
      songId: string,
      track: "master" | "premaster",
      frame: number,
      signal: AbortSignal
    ): Promise<ImageBitmap | null> => {
      const key = `${songId}:${track}:${frame}`;
      const cache = bitmapCacheRef.current;
      const existing = cache.get(key);
      if (existing) {
        // Refresh LRU position
        cache.delete(key);
        cache.set(key, existing);
        return existing;
      }
      const blob = await apiFetchBlob(
        `/api/viewer/${encodeURIComponent(songId)}/frame?track=${track}&frame=${frame}`,
        signal
      );
      const bmp = await createImageBitmap(blob);
      cache.set(key, bmp);
      while (cache.size > 64) {
        const oldestKey = cache.keys().next().value;
        if (!oldestKey) break;
        const oldest = cache.get(oldestKey);
        if (
          oldest &&
          oldest !== currentBitmapsRef.current.master &&
          oldest !== currentBitmapsRef.current.premaster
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

  const renderMainCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const master =
      (labActive && currentBitmapsRef.current.finishPreview) ||
      currentBitmapsRef.current.master;
    const premaster = currentBitmapsRef.current.premaster;
    if (!canvas || !master) return;

    const w = master.width;
    const h = master.height;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext("2d", { willReadFrequently: viewMode === "diff_x4" });
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, w, h);

    if (viewMode === "split") {
      // Right: Master SeedVR2 Oklab 10-bit
      ctx.drawImage(master, 0, 0, w, h);
      const splitX = Math.round(w * splitRatio);
      if (premaster) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, splitX, h);
        ctx.clip();
        ctx.drawImage(premaster, 0, 0, w, h);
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
      if (premaster) {
        ctx.drawImage(premaster, 0, 0, premaster.width, premaster.height, 0, 0, halfW, h);
      } else {
        ctx.fillStyle = "#0b101d";
        ctx.fillRect(0, 0, halfW, h);
      }
      ctx.drawImage(master, 0, 0, master.width, master.height, halfW, 0, w - halfW, h);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(halfW + 0.5, 0);
      ctx.lineTo(halfW + 0.5, h);
      ctx.stroke();
    } else if (viewMode === "diff_x4") {
      if (!premaster) {
        ctx.drawImage(master, 0, 0, w, h);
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
          ctxA.drawImage(premaster, 0, 0, w, h);
          ctxB.drawImage(master, 0, 0, w, h);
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
  }, [viewMode, splitRatio, labActive]);

  const renderLoupe = useCallback(() => {
    const loupeCanvas = loupeCanvasRef.current;
    const master =
      (labActive && currentBitmapsRef.current.finishPreview) ||
      currentBitmapsRef.current.master;
    const premaster = currentBitmapsRef.current.premaster;
    if (!loupeCanvas || !master || loupeZoom === 0 || !loupePos) return;

    const lSize = 216;
    if (loupeCanvas.width !== lSize || loupeCanvas.height !== lSize) {
      loupeCanvas.width = lSize;
      loupeCanvas.height = lSize;
    }
    const ctx = loupeCanvas.getContext("2d");
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, lSize, lSize);

    const srcW = lSize / loupeZoom;
    const srcH = lSize / loupeZoom;
    const sx = Math.max(0, Math.min(master.width - srcW, loupePos.x * master.width - srcW / 2));
    const sy = Math.max(0, Math.min(master.height - srcH, loupePos.y * master.height - srcH / 2));

    if (viewMode === "diff_x4" && canvasRef.current) {
      ctx.drawImage(canvasRef.current, sx, sy, srcW, srcH, 0, 0, lSize, lSize);
    } else {
      // Draw synchronized A (left half) vs B (right half) right inside the magnifier
      ctx.drawImage(master, sx, sy, srcW, srcH, 0, 0, lSize, lSize);
      if (premaster) {
        const half = Math.floor(lSize / 2);
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, half, lSize);
        ctx.clip();
        ctx.drawImage(premaster, sx, sy, srcW, srcH, 0, 0, lSize, lSize);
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
  }, [loupeZoom, loupePos, viewMode, labActive]);

  // Live Cinema Finish Preview ($0.00 local GPU/CPU) -> Side B canvas
  useEffect(() => {
    if (!selectedSongId || !labActive) {
      if (currentBitmapsRef.current.finishPreview) {
        currentBitmapsRef.current.finishPreview.close();
        currentBitmapsRef.current.finishPreview = null;
      }
      setLabBusy(false);
      setLabError(null);
      renderMainCanvas();
      renderLoupe();
      return;
    }

    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setLabBusy(true);
      setLabError(null);
      const params = new URLSearchParams({
        frame: String(activeFrame),
        preset: labPreset,
        cas_sharpness: labCas.toFixed(4),
        soft_toe: labSoftToe.toFixed(5),
        contrast: labContrast.toFixed(4),
        temperature: labTemperature.toFixed(4),
        vibrance: labVibrance.toFixed(4),
        grain: labGrain.toFixed(4),
        debug_mask: labDebugMask ? "true" : "false",
      });

      apiFetchBlob(
        `/api/viewer/${encodeURIComponent(selectedSongId)}/preview-finish?${params.toString()}`,
        controller.signal
      )
        .then((blob) => createImageBitmap(blob))
        .then((bmp) => {
          if (controller.signal.aborted) {
            bmp.close();
            return;
          }
          if (currentBitmapsRef.current.finishPreview) {
            currentBitmapsRef.current.finishPreview.close();
          }
          currentBitmapsRef.current.finishPreview = bmp;
          renderMainCanvas();
          renderLoupe();
        })
        .catch((err) => {
          if (controller.signal.aborted) return;
          setLabError(
            err instanceof Error
              ? err.message
              : "No se pudo calcular la vista previa de Acabado Cine."
          );
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setLabBusy(false);
          }
        });
    }, 110);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [
    selectedSongId,
    activeFrame,
    labActive,
    labPreset,
    labCas,
    labSoftToe,
    labContrast,
    labTemperature,
    labVibrance,
    labGrain,
    labDebugMask,
    renderMainCanvas,
    renderLoupe,
  ]);

  // Fetch Master + Premaster WebP Lossless bitmaps whenever song or frame changes
  useEffect(() => {
    if (!selectedSongId) return;
    const controller = new AbortController();
    setFrameBusy(true);
    setFrameError(null);

    Promise.allSettled([
      fetchBitmap(selectedSongId, "master", activeFrame, controller.signal),
      fetchBitmap(selectedSongId, "premaster", activeFrame, controller.signal),
    ])
      .then(([masterRes, premasterRes]) => {
        if (controller.signal.aborted) return;

        if (masterRes.status === "fulfilled" && masterRes.value) {
          currentBitmapsRef.current.master = masterRes.value;
        } else {
          const reason =
            masterRes.status === "rejected" ? masterRes.reason : "Cuadro Master vacio";
          setFrameError(
            reason instanceof Error ? reason.message : "Error decodificando cuadro Master."
          );
        }

        if (premasterRes.status === "fulfilled" && premasterRes.value) {
          currentBitmapsRef.current.premaster = premasterRes.value;
          setPremasterMissing(false);
        } else {
          currentBitmapsRef.current.premaster = null;
          setPremasterMissing(true);
        }

        renderMainCanvas();
        renderLoupe();
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setFrameBusy(false);
        }
      });

    return () => controller.abort();
  }, [selectedSongId, activeFrame, fetchBitmap, renderMainCanvas, renderLoupe]);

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
  const actualUsd = qaReport?.telemetry?.actual_usd;

  return (
    <div className="section-enter space-y-5">
      {/* Header & Completed Song Selector */}
      <div className="glass-panel exec-stagger-1 rounded-3xl">
        <div className="top-accent-bar" />
        <div className="flex flex-wrap items-center justify-between gap-4 p-5">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h1
                className="font-display text-2xl font-bold tracking-tight"
                style={{ color: "var(--text-strong)" }}
              >
                Laboratorio QA y Visor A/B
              </h1>
              <span className="gemini-gradient-badge">EXP-06 · 10-BIT</span>
            </div>
            <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
              Inspeccion cuadro a cuadro WebP Lossless con zscale BT.601/BT.709, lupa sincronizada y semaforo forense.
            </p>
          </div>

          {completedSongs.length > 0 && (
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Seleccionar cancion completada para QA"
                value={selectedSongId}
                onChange={(e) => setSelectedSongId(e.target.value)}
                className="studio-input min-w-[260px] max-w-[380px] text-xs font-medium"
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
        <div className="grid items-start gap-5 xl:grid-cols-12">
          {/* Left Column (8/12): Interactive Split-Wipe A/B Canvas + Loupe + Scrubber */}
          <div className="exec-stagger-2 space-y-4 xl:col-span-8">
            <div className="glass-panel rounded-3xl p-4">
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
                        onClick={() => setLoupeZoom(opt.zoom)}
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

              {/* Interactive Canvas Stage */}
              <div
                className="relative aspect-[3/2] w-full select-none overflow-hidden rounded-2xl"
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
                      ? "RESIDUAL |Master - Premaster| x4"
                      : premasterMissing
                      ? "Premaster no disponible localmente"
                      : "A · Original Premaster (zscale bicubic)"}
                  </span>

                  <span
                    className="rounded-full px-2.5 py-1 font-mono-tabular text-[10px] font-semibold backdrop-blur-md"
                    style={{
                      background: "rgba(7, 9, 15, 0.74)",
                      color: "#7dd3fc",
                      border: "1px solid rgba(56, 189, 248, 0.48)",
                    }}
                  >
                    {labActive
                      ? labDebugMask
                        ? "B · Mascara Dual C1 (Vista Previa $0.00)"
                        : `B · Acabado Cine ($0.00) · ${labPreset}`
                      : "B · Master SeedVR2 Oklab 10-bit"}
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

                {(frameBusy || labBusy) && (
                  <div
                    className="pointer-events-none absolute bottom-3 left-3 rounded-full px-3 py-1 font-mono-tabular text-[10px]"
                    style={{
                      background: "rgba(7, 9, 15, 0.82)",
                      color: "#7dd3fc",
                      border: "1px solid rgba(56, 189, 248, 0.35)",
                    }}
                  >
                    {labBusy ? "Renderizando Acabado Cine ($0.00)..." : "Decodificando WebP Lossless..."}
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
                    <span className="gemini-gradient-badge">ADR-08 · EAGER FP32</span>
                  </div>
                  <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                    Simula los 5 perfiles cerrados y sliders sobre el fotograma actual en CPU/GPU local sin gastar en Modal.
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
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
                      onClick={() => setLabDebugMask((prev) => !prev)}
                      className="studio-switch"
                    >
                      <span className="studio-switch-thumb" />
                    </button>
                  </div>

                  <button
                    type="button"
                    onClick={() => {
                      applyLabPreset(labPreset);
                      setLabDebugMask(false);
                    }}
                    className="btn-expressive h-8 px-3 text-[11px]"
                  >
                    Restablecer preset
                  </button>
                </div>
              </div>

              {/* 5 Closed Presets Selector Pills */}
              <div className="mt-3.5 flex flex-wrap gap-1.5">
                {CINEMA_FINISH_PRESETS.map((profile) => {
                  const selected = labPreset === profile.name;
                  return (
                    <button
                      key={profile.name}
                      type="button"
                      onClick={() => applyLabPreset(profile.name)}
                      className={`cursor-pointer rounded-xl px-3 py-1.5 text-[11px] font-medium transition-all ${
                        selected ? "btn-gemini-shimmer" : "btn-expressive"
                      }`}
                    >
                      {profile.name}
                    </button>
                  );
                })}
              </div>

              {/* 6 Live Calibration Sliders */}
              <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {[
                  {
                    id: "lab-cas",
                    label: "Micro-Detalle (CAS)",
                    value: labCas,
                    min: 0,
                    max: 0.85,
                    step: 0.01,
                    fmt: (v: number) => v.toFixed(2),
                    onChange: setLabCas,
                  },
                  {
                    id: "lab-soft-toe",
                    label: "Limpieza Humo (Soft-Toe)",
                    value: labSoftToe,
                    min: 0,
                    max: 0.008,
                    step: 0.0005,
                    fmt: (v: number) => v.toFixed(4),
                    onChange: setLabSoftToe,
                  },
                  {
                    id: "lab-contrast",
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
                    label: "Temperatura",
                    value: labTemperature,
                    min: -0.5,
                    max: 0.5,
                    step: 0.02,
                    fmt: (v: number) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2)),
                    onChange: setLabTemperature,
                  },
                  {
                    id: "lab-vibrance",
                    label: "Vibrance",
                    value: labVibrance,
                    min: -0.25,
                    max: 0.35,
                    step: 0.01,
                    fmt: (v: number) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2)),
                    onChange: setLabVibrance,
                  },
                  {
                    id: "lab-grain",
                    label: "Grano 35mm",
                    value: labGrain,
                    min: 0,
                    max: 0.03,
                    step: 0.001,
                    fmt: (v: number) => v.toFixed(3),
                    onChange: setLabGrain,
                  },
                ].map((slider) => (
                  <div key={slider.id} className="glass-card rounded-2xl p-3">
                    <div className="mb-1.5 flex items-center justify-between gap-2">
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
                      onChange={(e) => slider.onChange(Number(e.target.value))}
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

          {/* Right Column (4/12): QA Traffic Light Verdict, Metadata, RAM/VRAM & Clickable Alerts */}
          <div className="exec-stagger-3 space-y-4 xl:col-span-4">
            {/* QA Verdict Card */}
            <div className="glass-panel rounded-3xl p-5">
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
          </div>
        </div>
      )}
    </div>
  );
}
