import {
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type ForwardedRef,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  ApiError,
  apiFetchBlob,
  apiFetchBlobWithHeaders,
  apiRequest,
} from "../../lib/api";
import type { MpvActionResult, QAClickableAlert } from "../../types/studio";
import { GlassCard } from "../ui/GlassCard";
import { StudioButton } from "../ui/StudioButton";
import {
  formatTimecodeMs,
  type LabPreviewConfig,
  type LoupeZoom,
  type PreviewQuality,
  type TrackSource,
  type ViewMode,
} from "./qaTypes";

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

export interface SplitWipeCanvasHandle {
  scheduleFullRefine: () => void;
  handleSliderRelease: () => void;
  clearLocalCacheKeepingDisplayed: () => void;
}

interface SplitWipeCanvasProps {
  songId: string;
  activeFrame: number;
  totalFrames: number;
  fpsFloat: number;
  canaryOffsetSec: number;
  cacheBuster: number;
  refreshingViewer: boolean;
  masterTrackLabel: string;
  trackA: TrackSource;
  trackB: TrackSource;
  onChangeTrackA: (track: TrackSource) => void;
  onChangeTrackB: (track: TrackSource) => void;
  onChangeFrame: (frame: number | ((prev: number) => number)) => void;
  labConfig: LabPreviewConfig;
  labDirty: boolean;
  labSelectedLabel: string;
  onLabBusyChange: (busy: boolean) => void;
  onLabErrorChange: (error: string | null) => void;
  onDepthBackendChange: (backend: string) => void;
  alerts: QAClickableAlert[];
  onJumpNextSeam: () => void;
  zenMode: boolean;
  onToggleZenMode: () => void;
  canvasHandleRef: ForwardedRef<SplitWipeCanvasHandle>;
}

export function SplitWipeCanvas({
  songId,
  activeFrame,
  totalFrames,
  fpsFloat,
  canaryOffsetSec,
  cacheBuster,
  refreshingViewer,
  masterTrackLabel,
  trackA,
  trackB,
  onChangeTrackA,
  onChangeTrackB,
  onChangeFrame,
  labConfig,
  labDirty,
  labSelectedLabel,
  onLabBusyChange,
  onLabErrorChange,
  onDepthBackendChange,
  alerts,
  onJumpNextSeam,
  zenMode,
  onToggleZenMode,
  canvasHandleRef,
}: SplitWipeCanvasProps) {
  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [splitRatio, setSplitRatio] = useState<number>(0.5);
  const [loupeZoom, setLoupeZoom] = useState<LoupeZoom>(2);
  const [loupePos, setLoupePos] = useState<{ x: number; y: number } | null>(null);
  const [loupePinned, setLoupePinned] = useState(false);

  const [frameBusy, setFrameBusy] = useState(false);
  const [labBusyLocal, setLabBusyLocal] = useState(false);
  const [frameError, setFrameError] = useState<string | null>(null);
  const [premasterMissing, setPremasterMissing] = useState(false);
  const [labRenderedQuality, setLabRenderedQuality] = useState<PreviewQuality>("fast");
  const [labRenderMs, setLabRenderMs] = useState<number | null>(null);
  const [committedTracks, setCommittedTracks] = useState({ trackA, trackB });

  const [mpvStatus, setMpvStatus] = useState<MpvActionResult | null>(null);
  const [mpvBusy, setMpvBusy] = useState(false);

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

  const cinemaTrackVisible = trackA === "cinema_finish" || trackB === "cinema_finish";
  const currentPtsSec = activeFrame / fpsFloat;

  const setLabBusy = useCallback(
    (busy: boolean) => {
      setLabBusyLocal(busy);
      onLabBusyChange(busy);
    },
    [onLabBusyChange]
  );

  // Reset per-song state & query mpv status when song changes
  useEffect(() => {
    setPremasterMissing(false);
    setLoupePinned(false);
    if (!songId) {
      setMpvStatus(null);
      return;
    }
    let current = true;
    apiRequest<MpvActionResult>(`/api/viewer/${encodeURIComponent(songId)}/mpv`, {
      method: "POST",
      body: JSON.stringify({ action: "status" }),
    })
      .then((status) => {
        if (current) setMpvStatus(status);
      })
      .catch(() => {
        if (current) setMpvStatus(null);
      });
    return () => {
      current = false;
    };
  }, [songId]);

  // Cleanup cached & owned ImageBitmaps on unmount
  useEffect(() => {
    const cache = bitmapCacheRef.current;
    return () => {
      const committed = committedPairRef.current;
      if (committed.ownedA && committed.bmpA) committed.bmpA.close();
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

  const fetchStaticBitmap = useCallback(
    async (
      targetSongId: string,
      track: "master" | "premaster",
      frame: number,
      cb: number,
      signal: AbortSignal
    ): Promise<ImageBitmap | null> => {
      const key = `${targetSongId}:${track}:${frame}:${cb}`;
      const cache = bitmapCacheRef.current;
      const existing = cache.get(key);
      if (existing) {
        cache.delete(key);
        cache.set(key, existing);
        return existing;
      }
      const cbParam = cb > 0 ? `&cb=${cb}` : "";
      const blob = await apiFetchBlob(
        `/api/viewer/${encodeURIComponent(targetSongId)}/frame?track=${track}&frame=${frame}${cbParam}`,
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

  const trackSourceOptions = useMemo<
    Array<{ value: TrackSource; label: string }>
  >(
    () => [
      { value: "premaster", label: "Original Premaster" },
      { value: "master", label: masterTrackLabel },
      { value: "cinema_finish", label: "Acabado Cine ($0.00)" },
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
      if (labConfig.debug_mask) {
        return `${side} · Máscara Dual C1 ($0.00)`;
      }
      const qualTag = labRenderedQuality === "full" ? "1:1" : "900px";
      const profileTag = labDirty ? "Personalizado · Sin guardar" : labSelectedLabel;
      return `${side} · Acabado Cine ($0.00 · ${qualTag}) · ${profileTag}`;
    },
    [
      premasterMissing,
      masterTrackLabel,
      labConfig.debug_mask,
      labRenderedQuality,
      labDirty,
      labSelectedLabel,
    ]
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
      if (!songId) return null;
      const cbVal = cbOverride ?? cacheBuster;
      const params = new URLSearchParams({
        frame: String(activeFrame),
        preset: labConfig.preset,
        quality,
        cas_sharpness: labConfig.cas_sharpness.toFixed(4),
        soft_toe: labConfig.soft_toe.toFixed(5),
        filmic_contrast: labConfig.filmic_contrast.toFixed(4),
        temperature: labConfig.temperature.toFixed(4),
        oklab_vibrance: labConfig.oklab_vibrance.toFixed(4),
        grain_strength_luma: labConfig.grain_strength_luma.toFixed(4),
        halation_strength: labConfig.halation_strength.toFixed(4),
        lut_blend: labConfig.lut_blend.toFixed(4),
        dehaze_strength: labConfig.dehaze_strength.toFixed(4),
        glow_shield: labConfig.glow_shield.toFixed(4),
        skin_recovery: labConfig.skin_recovery.toFixed(4),
        depth_sculpt: labConfig.depth_sculpt.toFixed(4),
        intelligence_level: labConfig.intelligence_level,
        debug_mask: labConfig.debug_mask ? "true" : "false",
      });
      if (cbVal > 0) params.set("cb", String(cbVal));
      return `/api/viewer/${encodeURIComponent(songId)}/preview-finish?${params.toString()}`;
    },
    [songId, activeFrame, cacheBuster, labConfig]
  );

  const buildPreviewUrlRef = useRef(buildPreviewFinishUrl);
  useEffect(() => {
    buildPreviewUrlRef.current = buildPreviewFinishUrl;
  }, [buildPreviewFinishUrl]);

  const loupeZoomRef = useRef(loupeZoom);
  useEffect(() => {
    loupeZoomRef.current = loupeZoom;
  }, [loupeZoom]);

  // Isolated cinema_finish track updater during live sliders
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
    onLabErrorChange(null);
    const t0 = performance.now();

    apiFetchBlobWithHeaders(nextReq.url, controller.signal)
      .then(async ({ blob, headers }) => {
        const backendHdr = headers.get("X-Depth-Backend");
        if (backendHdr) onDepthBackendChange(backendHdr);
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
        if (
          prevOwnedA &&
          prevA &&
          prevA !== committed.bmpA &&
          prevA !== committed.bmpB
        ) {
          prevA.close();
        }
        if (
          prevOwnedB &&
          prevB &&
          prevB !== prevA &&
          prevB !== committed.bmpA &&
          prevB !== committed.bmpB
        ) {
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
        onLabErrorChange(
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
  }, [setLabBusy, onLabErrorChange, onDepthBackendChange]);

  const schedulePreviewFetch = useCallback(
    (quality: PreviewQuality, immediate = false) => {
      if (!songId || !cinemaTrackVisible) return;
      const committed = committedPairRef.current;
      if (
        committed.songId !== songId ||
        committed.frame !== activeFrame ||
        committed.trackA !== trackA ||
        committed.trackB !== trackB
      ) {
        return;
      }
      const url = buildPreviewFinishUrl(quality);
      if (!url) return;
      previewPendingRef.current = {
        url,
        quality,
        songId,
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
    [songId, activeFrame, trackA, trackB, cinemaTrackVisible, buildPreviewFinishUrl, pumpPreviewQueue]
  );

  // Trigger throttled slider preview on same committed (songId, frame)
  useEffect(() => {
    if (!songId || !cinemaTrackVisible) {
      setLabBusy(false);
      return;
    }
    schedulePreviewFetch("fast", false);
  }, [songId, activeFrame, cinemaTrackVisible, labConfig, schedulePreviewFetch, setLabBusy]);

  useImperativeHandle(
    canvasHandleRef,
    () => ({
      scheduleFullRefine: () => schedulePreviewFetch("full", true),
      handleSliderRelease: () => {
        if (cinemaTrackVisible && loupeZoom > 0) {
          schedulePreviewFetch("full", true);
        }
      },
      clearLocalCacheKeepingDisplayed: () => {
        const cache = bitmapCacheRef.current;
        const { bmpA, bmpB } = committedPairRef.current;
        for (const [k, bmp] of Array.from(cache.entries())) {
          if (bmp !== bmpA && bmp !== bmpB) {
            bmp.close();
            cache.delete(k);
          }
        }
        previewLastCompletedUrlRef.current = "";
      },
    }),
    [schedulePreviewFetch, cinemaTrackVisible, loupeZoom]
  );

  // ATOMIC DUAL-TRACK SWAP (Promise.allSettled + pairGenerationRef + committedPairRef)
  useEffect(() => {
    pairGenerationRef.current += 1;
    const gen = pairGenerationRef.current;

    previewEpochRef.current += 1;
    previewPendingRef.current = null;
    previewAbortRef.current?.abort();
    previewAbortRef.current = null;
    previewInFlightRef.current = false;
    if (previewThrottleTimerRef.current !== null) {
      window.clearTimeout(previewThrottleTimerRef.current);
      previewThrottleTimerRef.current = null;
    }

    if (!songId) {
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
    onLabErrorChange(null);

    const loadSingleTrack = async (
      source: TrackSource
    ): Promise<{
      bmp: ImageBitmap | null;
      owned: boolean;
      url?: string;
      quality?: PreviewQuality;
      ms?: number;
    }> => {
      if (source === "master" || source === "premaster") {
        const bmp = await fetchStaticBitmap(
          songId,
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
      return {
        bmp,
        owned: true,
        url,
        quality: qual,
        ms: Math.round(performance.now() - t0),
      };
    };

    const run = async () => {
      const uniqueSources = trackA === trackB ? [trackA] : [trackA, trackB];
      const settled = await Promise.allSettled(
        uniqueSources.map((src) => loadSingleTrack(src))
      );

      const resA = settled[0];
      const resB = trackA === trackB ? settled[0] : settled[1];

      const closeIfOwned = (
        r: PromiseSettledResult<{ bmp: ImageBitmap | null; owned: boolean }>
      ) => {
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
        errors.push(
          resA.reason instanceof Error
            ? resA.reason.message
            : "Error cargando Pista A."
        );
      }
      if (resB !== resA && resB.status === "rejected" && trackB !== "premaster") {
        errors.push(
          resB.reason instanceof Error
            ? resB.reason.message
            : "Error cargando Pista B."
        );
      }
      if (errors.length > 0) {
        closeIfOwned(resA);
        if (resB !== resA) closeIfOwned(resB);
        setFrameError(errors.join(" · "));
        setFrameBusy(false);
        return;
      }

      const cinemaRes =
        trackA === "cinema_finish"
          ? resA
          : trackB === "cinema_finish"
          ? resB
          : null;
      if (cinemaRes && cinemaRes.status === "fulfilled" && cinemaRes.value.url) {
        previewLastCompletedUrlRef.current = cinemaRes.value.url;
        if (cinemaRes.value.quality) setLabRenderedQuality(cinemaRes.value.quality);
        if (typeof cinemaRes.value.ms === "number") setLabRenderMs(cinemaRes.value.ms);
      }

      const prev = committedPairRef.current;
      committedPairRef.current = {
        songId,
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
            url: latestUrl,
            quality,
            songId,
            frame: activeFrame,
            pairGen: gen,
          };
          pumpPreviewQueue();
        }
      }
    };

    void run();

    return () => {
      controller.abort();
    };
  }, [
    songId,
    activeFrame,
    trackA,
    trackB,
    cacheBuster,
    fetchStaticBitmap,
    pumpPreviewQueue,
    setLabBusy,
    onLabErrorChange,
  ]);

  useEffect(() => {
    renderMainCanvas();
    renderLoupe();
  }, [renderMainCanvas, renderLoupe, zenMode]);

  const updatePointerCoords = (e: ReactPointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    if (pointerDownRef.current) {
      const dx = Math.abs(e.clientX - pointerDownRef.current.x);
      const dy = Math.abs(e.clientY - pointerDownRef.current.y);
      if (dx > 4 || dy > 4) pointerDownRef.current.moved = true;
    }
    if (draggingSplitRef.current && viewMode === "split") {
      setSplitRatio(nx);
    }
    if (!loupePinned) {
      setLoupePos({ x: nx, y: ny });
    }
  };

  const handleMpvAction = async (action: "open" | "seek" | "pause") => {
    if (!songId) return;
    setMpvBusy(true);
    try {
      const res = await apiRequest<MpvActionResult>(
        `/api/viewer/${encodeURIComponent(songId)}/mpv`,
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

  const canvasStage = (
    <div
      className={
        zenMode
          ? "relative h-full w-full select-none overflow-hidden"
          : "relative aspect-[3/2] max-h-[68vh] w-full select-none overflow-hidden rounded-xl"
      }
      style={{
        background: "var(--glass-console-bg)",
        border: zenMode ? "none" : "1px solid var(--border-subtle)",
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
          if (Math.abs(nx - splitRatio) <= 0.08) setSplitRatio(nx);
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
        if (!loupePinned) setLoupePos(null);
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
            background: "rgba(7, 9, 15, 0.78)",
            color: "#e6e9f2",
            border: "1px solid rgba(138, 180, 248, 0.35)",
          }}
        >
          {viewMode === "diff_x4"
            ? "RESIDUAL |B - A| x4"
            : formatTrackBadge("A", committedTracks.trackA)}
        </span>

        <span
          className="rounded-full px-2.5 py-1 font-mono-tabular text-[10px] font-semibold backdrop-blur-md"
          style={{
            background: "rgba(7, 9, 15, 0.78)",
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
              aria-hidden="true"
            >
              <path d="M9 7l-4 5 4 5M15 7l4 5-4 5" />
            </svg>
          </div>
        </div>
      )}

      {/* Synchronized 200% / 400% Magnifier Overlay */}
      {loupeZoom > 0 && loupePos && (
        <div
          className={`pointer-events-none absolute right-3 overflow-hidden rounded-2xl ${
            zenMode ? "bottom-20" : "bottom-3"
          }`}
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

      {/* Syncing Pill */}
      {(frameBusy || labBusyLocal || refreshingViewer) && (
        <div
          className={`pointer-events-none absolute left-3 flex items-center gap-2 rounded-full px-3 py-1 font-mono-tabular text-[10px] backdrop-blur-md ${
            zenMode ? "bottom-20" : "bottom-3"
          }`}
          style={{
            background: "rgba(7, 9, 15, 0.84)",
            color: "#7dd3fc",
            border: "1px solid rgba(56, 189, 248, 0.42)",
          }}
        >
          <span className="pulse-dot" />
          <span>
            {refreshingViewer || frameBusy
              ? "Sincronizando par A+B (swap atómico)..."
              : "Renderizando Acabado Cine ($0.00)..."}
          </span>
        </div>
      )}
    </div>
  );

  // ZEN MODE: Full-viewport 10-bit Canvas + Floating Minimalist Bottom Bar
  if (zenMode) {
    return (
      <div
        className="fixed inset-0 z-40 flex flex-col"
        style={{ background: "var(--glass-console-bg)" }}
      >
        <div className="relative min-h-0 flex-1">{canvasStage}</div>

        {/* Floating Minimalist Zen Control Bar */}
        <div className="pointer-events-none fixed inset-x-4 bottom-4 z-50 flex justify-center">
          <div
            className="glass-nav pointer-events-auto flex w-full max-w-5xl flex-wrap items-center justify-between gap-2.5 rounded-2xl px-4 py-2.5"
            style={{ boxShadow: "var(--rim-top), var(--shadow-float)" }}
          >
            {/* Frame Scrubbing */}
            <div className="flex min-w-[200px] flex-1 items-center gap-2">
              <StudioButton
                variant="secondary"
                size="xs"
                onClick={() => onChangeFrame((prev) => Math.max(0, prev - 1))}
                title="Fotograma anterior (←)"
              >
                ←
              </StudioButton>
              <StudioButton
                variant="secondary"
                size="xs"
                onClick={() =>
                  onChangeFrame((prev) => Math.min(totalFrames - 1, prev + 1))
                }
                title="Fotograma siguiente (→)"
              >
                →
              </StudioButton>
              <input
                type="range"
                aria-label="Selector de fotograma en Modo Zen"
                min={0}
                max={Math.max(0, totalFrames - 1)}
                value={activeFrame}
                onChange={(e) => onChangeFrame(Number(e.target.value))}
                className="min-w-[100px] flex-1 cursor-pointer accent-blue-500"
              />
              <span
                className="shrink-0 font-mono-tabular text-[11px] font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                f{activeFrame + 1}/{totalFrames} · {formatTimecodeMs(currentPtsSec)}
              </span>
            </div>

            {/* Split / Diff + Zoom + Seam Jump + Exit Zen */}
            <div className="flex flex-wrap items-center gap-1.5">
              <div className="segmented-track">
                {(
                  [
                    { id: "split", label: "Split" },
                    { id: "diff_x4", label: "Diff" },
                  ] as const
                ).map((mode) => (
                  <button
                    key={mode.id}
                    type="button"
                    onClick={() => setViewMode(mode.id)}
                    className={`segmented-item px-2 py-0.5 text-[11px] ${
                      viewMode === mode.id ? "segmented-item-active" : ""
                    }`}
                  >
                    {mode.label}
                  </button>
                ))}
              </div>

              <div className="segmented-track">
                {(
                  [
                    { zoom: 0, label: "100%" },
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
                    className={`segmented-item px-2 py-0.5 font-mono-tabular text-[11px] ${
                      loupeZoom === opt.zoom ? "segmented-item-active" : ""
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              {alerts.length > 0 && (
                <StudioButton
                  variant="secondary"
                  size="xs"
                  onClick={onJumpNextSeam}
                  title="Saltar a la siguiente costura o alerta QA"
                >
                  Siguiente costura
                </StudioButton>
              )}

              <StudioButton variant="inverse" size="xs" onClick={onToggleZenMode}>
                Salir Zen [F / Esc]
              </StudioButton>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // NORMAL MODE: Viewer Card + Track Selectors + Scrubber
  return (
    <GlassCard variant="panel" padding="md">
      {/* Viewer Mode, Zoom & mpv IPC Toolbar */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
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

        <div className="flex flex-wrap items-center gap-2">
          <div className="segmented-track" role="group" aria-label="Zoom de lupa">
            {(
              [
                { zoom: 0, label: "100%" },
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
              <StudioButton
                variant="primary"
                size="xs"
                disabled={mpvBusy}
                onClick={() => void handleMpvAction("open")}
              >
                Abrir en mpv 10-bit
              </StudioButton>
              <StudioButton
                variant="secondary"
                size="xs"
                disabled={mpvBusy}
                onClick={() => void handleMpvAction("seek")}
                title="Sincronizar cuadro actual en mpv"
                className="font-mono-tabular"
              >
                Sync PTS
              </StudioButton>
            </div>
          ) : (
            <span
              title={
                mpvStatus?.detail ||
                "Instala mpv.exe en PATH para habilitar reproducción nativa 10-bit."
              }
              className="status-pill font-mono-tabular text-[10px]"
              style={{ color: "var(--text-muted)" }}
            >
              mpv 10-bit no detectado
            </span>
          )}
        </div>
      </div>

      {/* Free A vs. B Comparator Bar */}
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
                <StudioButton
                  key={quick.label}
                  variant={active ? "primary" : "secondary"}
                  size="xs"
                  onClick={() => {
                    onChangeTrackA(quick.a);
                    onChangeTrackB(quick.b);
                  }}
                >
                  {quick.label}
                </StudioButton>
              );
            })}
          </div>

          {cinemaTrackVisible && (
            <div className="flex items-center gap-2">
              <span
                className="font-mono-tabular text-[10px]"
                style={{ color: "var(--accent-cyan)" }}
              >
                {labRenderedQuality === "full" ? "1:1 Lossless" : "Rápido 900px"}
                {labRenderMs !== null ? ` · ${labRenderMs} ms` : ""}
              </span>
              <StudioButton
                variant="secondary"
                size="xs"
                disabled={labBusyLocal}
                onClick={() => schedulePreviewFetch("full", true)}
                title="Renderizar vista previa a resolución completa 1:1 en WebP Lossless"
              >
                Refinar 1:1
              </StudioButton>
            </div>
          )}
        </div>

        <div className="grid gap-2 sm:grid-cols-2">
          <label className="flex items-center gap-2">
            <span
              className="shrink-0 font-mono-tabular text-[10px] font-semibold uppercase tracking-wide"
              style={{ color: "var(--text-secondary)" }}
            >
              Pista A
            </span>
            <select
              aria-label="Pista A (Izquierda)"
              value={trackA}
              onChange={(e) => onChangeTrackA(e.target.value as TrackSource)}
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
              Pista B
            </span>
            <select
              aria-label="Pista B (Derecha)"
              value={trackB}
              onChange={(e) => onChangeTrackB(e.target.value as TrackSource)}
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

      {/* Main 10-bit Canvas */}
      {canvasStage}

      {frameError && (
        <div
          className="mt-3 rounded-xl p-3 font-mono-tabular text-xs"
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
      <div className="mt-3.5 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tabular text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <StudioButton
              variant="secondary"
              size="xs"
              onClick={() => onChangeFrame((prev) => Math.max(0, prev - 10))}
            >
              -10f
            </StudioButton>
            <StudioButton
              variant="secondary"
              size="xs"
              onClick={() => onChangeFrame((prev) => Math.max(0, prev - 1))}
              title="Cuadro anterior (Flecha Izquierda)"
            >
              ←
            </StudioButton>
            <StudioButton
              variant="secondary"
              size="xs"
              onClick={() =>
                onChangeFrame((prev) => Math.min(totalFrames - 1, prev + 1))
              }
              title="Cuadro siguiente (Flecha Derecha)"
            >
              →
            </StudioButton>
            <StudioButton
              variant="secondary"
              size="xs"
              onClick={() =>
                onChangeFrame((prev) => Math.min(totalFrames - 1, prev + 10))
              }
            >
              +10f
            </StudioButton>
            {viewMode === "split" && (
              <StudioButton
                variant="secondary"
                size="xs"
                onClick={() => setSplitRatio(0.5)}
              >
                50/50
              </StudioButton>
            )}
            {loupePinned && (
              <StudioButton
                variant="secondary"
                size="xs"
                onClick={() => setLoupePinned(false)}
              >
                Soltar lupa
              </StudioButton>
            )}
            {alerts.length > 0 && (
              <StudioButton
                variant="secondary"
                size="xs"
                onClick={onJumpNextSeam}
              >
                Siguiente costura
              </StudioButton>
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
          onChange={(e) => onChangeFrame(Number(e.target.value))}
          className="w-full cursor-pointer accent-blue-500"
        />

        <div
          className="flex flex-wrap items-center justify-between gap-2 text-[11px]"
          style={{ color: "var(--text-muted)" }}
        >
          <span>
            Atajos: ← / → cuadro a cuadro (Shift ±10f) · F Modo Zen · Clic en imagen para fijar lupa
          </span>
          {mpvStatus?.detail && (
            <span className="font-mono-tabular" style={{ color: "var(--accent-cyan)" }}>
              {mpvStatus.detail}
            </span>
          )}
        </div>
      </div>
    </GlassCard>
  );
}
