import type {
  CinemaFinishPresetName,
  IntelligenceLevel,
} from "../../types/studio";

export type ViewMode = "split" | "side_by_side" | "diff_x4";
export type LoupeZoom = 0 | 2 | 4;
export type TrackSource = "premaster" | "master" | "cinema_finish";
export type PreviewQuality = "fast" | "full";
export type LabTab = "inteligencia_3d" | "color_cine" | "detalle_grano" | "todos";
export type InspectorTab = "audit" | "finish_lab" | "subtitles";

export interface LabNumericParams {
  cas_sharpness: number;
  soft_toe: number;
  filmic_contrast: number;
  temperature: number;
  oklab_vibrance: number;
  grain_strength_luma: number;
  halation_strength: number;
  lut_blend: number;
  dehaze_strength: number;
  glow_shield: number;
  skin_recovery: number;
  depth_sculpt: number;
}

export interface LabPreviewConfig extends LabNumericParams {
  preset: CinemaFinishPresetName;
  intelligence_level: IntelligenceLevel;
  debug_mask: boolean;
}

export function formatTimecodeMs(seconds: number): string {
  const safe = Math.max(0, seconds);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  const whole = Math.floor(rem);
  const ms = Math.round((rem - whole) * 1000);
  return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${String(
    Math.min(999, ms)
  ).padStart(3, "0")}`;
}

export function formatBytes(bytes: number): string {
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
  analytic_v1: "Analítico v1",
};

export function formatDepthBackendLabel(raw: string): string {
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
