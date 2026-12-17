export type TrafficLight = "VERDE" | "AMARILLO" | "ROJO";

export type AiReadinessLight = "GREEN" | "AMBER" | "RED";

export type PremasterMode = "standard_2997p" | "ivtc_23976p" | "hero_5994p";

export interface PremasterJobStatus {
  job_id: string;
  asset_id: string;
  filename: string;
  mode: PremasterMode;
  codec: string;
  status: "running" | "done" | "failed" | "cancelled";
  percent: number;
  stage: string;
  message: string;
  premaster_asset_id?: string | null;
  premaster_path?: string | null;
  plan_path?: string | null;
  post_seedvr2_unpad?: Record<string, number> | null;
  error?: string | null;
}

export interface StudioToolAvailability {
  available: boolean;
  path?: string | null;
  version?: string | null;
}

export type TemporalPolicy = "29.97p" | "23.976p" | "59.94p_hero_2x";

export type VsrRoutingMode = "fixed_2_5x" | "adaptive_2x_2_5x" | "fixed_2_0x";

export type VaeAccelMode = "compiled_graph" | "compiled" | "eager";

export type VaeDecoderBackend = "compiled_graph" | "tensorrt_fp16";

export type CloudProvider = "modal" | "nebius_ondemand" | "nebius_spot_capped";

export type MultiCloudProviderId =
  | "modal"
  | "lightning"
  | "cerebrium"
  | "daytona"
  | "deepgram";

export type RoutingMode = "modal_only" | "multicloud";

export type CpuOffloadMode = "local" | "daytona";

export interface CloudProviderState {
  provider_id: MultiCloudProviderId;
  enabled: boolean;
  credits_total_usd: number;
  credits_used_usd: number;
  credits_remaining_usd: number;
  hard_cap_usd: number;
  expires_at: string | null;
  days_to_expiration: number | null;
  expired: boolean;
  max_concurrency: number;
  gpu_model: string;
  vram_gb: number;
  priority_override: number | null;
  configured: boolean;
}

export interface CloudProviderUpdatePayload {
  enabled?: boolean;
  credits_total_usd?: number;
  hard_cap_usd?: number;
  expires_at?: string | null;
  max_concurrency?: number;
  priority_override?: number | null;
}

export interface ProviderBreakdownEntry {
  segments?: number;
  estimated_usd: number;
  disk_gib?: number;
  seconds_per_stage?: number;
  alerts: string[];
}

export interface SubtitleGenerateRequest {
  language: string;
  model?: "nova-3";
  formats?: Array<"srt" | "vtt">;
}

export interface SongSubtitlesResponse {
  song_id: string;
  status: "ready" | "missing";
  srt_path: string | null;
  vtt_path: string | null;
  duration_sec?: number;
  estimated_usd?: number;
  segment_count?: number;
  language?: string;
}

export interface CloudProviderQuote {
  provider: CloudProvider;
  label: string;
  estimated_usd: number;
  buffered_usd: number;
  hourly_rate_usd: number;
  egress_usd: number;
  savings_vs_modal_usd: number;
  savings_vs_modal_pct: number;
}

export interface CloudArbitrageComparison {
  selected_provider: CloudProvider;
  recommended_provider: CloudProvider;
  recommendation_reason: string;
  song_count: number;
  is_canary: boolean;
  modal: CloudProviderQuote;
  nebius_ondemand: CloudProviderQuote;
  nebius_spot_capped: CloudProviderQuote;
}

export interface SiliconTelemetry {
  vae_accel_mode?: VaeAccelMode | string;
  vae_accel_requested?: VaeAccelMode | string;
  vae_accel_fallback_reason?: string | null;
  graphs_captured?: string[];
  vae_decoder_backend?: VaeDecoderBackend | string;
  vae_decoder_backend_requested?: VaeDecoderBackend | string;
  vae_decoder_backend_display?: string;
  trt_version?: string;
  trt_psnr_db?: number | null;
  trt_fallback_reason?: string | null;
  mega_cache_hit?: boolean;
  mega_cache_key?: string;
  mega_cache_saved?: boolean;
  nvcodec_zero_copy_active?: boolean;
  nvcodec_encoder_backend?: string;
  nvcodec_fallback_reason?: string | null;
  vae_encode_s?: number;
  dit_s?: number;
  vae_decode_s?: number;
  nvenc_s?: number;
  lane1_prefetch_s?: number;
  lane2_gpu_s?: number;
  lane3_nvenc_s?: number;
  lane3_commit_s?: number;
  peak_vram_gb?: number;
  peak_host_ram_gib?: number;
  vsr_routing_mode?: VsrRoutingMode | string;
  effective_scale_mode?: string;
  work_resolution?: string;
  output_resolution?: string;
  upscale_2x_backend?: string;
  intelligence_level?: IntelligenceLevel | string;
  depth_backend?: string;
  enable_rife?: boolean;
  rife_backend?: string | null;
  finishing_fallback_reason?: string | null;
  vfi_decisions_relpath?: string | null;
  vfi_summary?: Record<string, unknown> | null;
  cloud_provider?: CloudProvider | string;
}

export type CinemaFinishPresetName =
  | "Archival Puro (Bypass 100%)"
  | "Archival Anti-Banding"
  | "Micro-Detalle CAS + Cine"
  | "Cine Orgánico + Grano 35mm"
  | "Remate IA SPAN + Cine";

export type IntelligenceLevel = "off" | "analytic_v1" | "neural_3d_v2" | "span_ultra";

export interface CinemaFinishOverrides {
  intelligence_level?: IntelligenceLevel;
  cas_sharpness?: number;
  soft_toe?: number;
  filmic_contrast?: number;
  temperature?: number;
  oklab_vibrance?: number;
  grain_strength_luma?: number;
  halation_strength?: number;
  lut_blend?: number;
  dehaze_strength?: number;
  glow_shield?: number;
  skin_recovery?: number;
  depth_sculpt?: number;
}

export interface CinemaFinishApiPreset {
  preset_id: string | null;
  name: string;
  preset_name: string;
  base_preset: CinemaFinishPresetName;
  overrides: CinemaFinishOverrides;
  is_custom: boolean;
  created_at?: string;
  updated_at?: string;
  intelligence_level?: IntelligenceLevel;
  cas_sharpness?: number;
  soft_toe?: number;
  filmic_contrast?: number;
  temperature?: number;
  oklab_vibrance?: number;
  grain_strength_luma?: number;
  halation_strength?: number;
  lut_blend?: number;
  dehaze_strength?: number;
  glow_shield?: number;
  skin_recovery?: number;
  depth_sculpt?: number;
}

export interface CustomCinemaFinishPreset extends CinemaFinishApiPreset {
  preset_id: string;
  is_custom: true;
}

export interface MasteringConfigValues {
  preset_id: string;
  cinema_finish_preset: string;
  intelligence_level: IntelligenceLevel;
  vsr_routing_mode: VsrRoutingMode;
  cloud_provider: CloudProvider;
  routing_mode?: RoutingMode;
  cpu_offload_mode?: CpuOffloadMode;
  vae_decoder_backend: VaeDecoderBackend;
  audio_profile: AudioProfile;
  temporal_policy: TemporalPolicy;
  enable_rife_vfi: boolean;
  vae_accel_mode: VaeAccelMode;
  max_usd_cap: number;
  batch_name: string;
  dispatch_cloud: boolean;
}

export interface SavedMasteringConfig {
  config_id: string;
  name: string;
  config: MasteringConfigValues;
  created_at: string;
  updated_at: string;
}

export interface CinemaFinishPresetSpec {
  name: CinemaFinishPresetName;
  badge: string;
  adr09Badges?: string[];
  summary: string;
  recommended?: boolean;
  intelligence_level: IntelligenceLevel;
  defaults: {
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
  };
}

export const CINEMA_FINISH_PRESETS: CinemaFinishPresetSpec[] = [
  {
    name: "Archival Puro (Bypass 100%)",
    badge: "BYPASS · 0 BIT",
    summary: "Salida Oklab Anti-Deriva intacta bit-a-bit sin etalonaje, inteligencia 3D ni grano.",
    intelligence_level: "off",
    defaults: {
      cas_sharpness: 0.0,
      soft_toe: 0.0,
      filmic_contrast: 1.0,
      temperature: 0.0,
      oklab_vibrance: 0.0,
      grain_strength_luma: 0.0,
      halation_strength: 0.0,
      lut_blend: 0.0,
      dehaze_strength: 0.0,
      glow_shield: 0.0,
      skin_recovery: 0.0,
      depth_sculpt: 0.0,
    },
  },
  {
    name: "Archival Anti-Banding",
    badge: "CAS 0.15 · DITHER",
    summary: "Soft-Toe 0.0020, AgX 15% y micro-grano fino 0.005 anti-banding sin modificacion 3D.",
    intelligence_level: "off",
    defaults: {
      cas_sharpness: 0.15,
      soft_toe: 0.002,
      filmic_contrast: 1.0,
      temperature: 0.0,
      oklab_vibrance: 0.0,
      grain_strength_luma: 0.005,
      halation_strength: 0.0,
      lut_blend: 0.0,
      dehaze_strength: 0.0,
      glow_shield: 0.0,
      skin_recovery: 0.0,
      depth_sculpt: 0.0,
    },
  },
  {
    name: "Micro-Detalle CAS + Cine",
    badge: "RECOMENDADO",
    adr09Badges: ["ADR-09 3D"],
    summary: "Nivel 1 (Dehaze 0.26 · Piel 0.28 · 3D 0.30) + LCE/CAS, AgX 35% y Vision3 250D.",
    recommended: true,
    intelligence_level: "analytic_v1",
    defaults: {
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
    },
  },
  {
    name: "Cine Orgánico + Grano 35mm",
    badge: "LUT 2383 · 500T",
    adr09Badges: ["ADR-09 3D"],
    summary: "Nivel 1 (Dehaze 0.36 · Piel 0.35 · 3D 0.42) + Halacion 0.10, LUT 2383 35% y grano 500T.",
    intelligence_level: "analytic_v1",
    defaults: {
      cas_sharpness: 0.22,
      soft_toe: 0.0035,
      filmic_contrast: 1.08,
      temperature: 0.0,
      oklab_vibrance: 0.0,
      grain_strength_luma: 0.016,
      halation_strength: 0.1,
      lut_blend: 0.35,
      dehaze_strength: 0.36,
      glow_shield: 0.8,
      skin_recovery: 0.35,
      depth_sculpt: 0.42,
    },
  },
  {
    name: "Remate IA SPAN + Cine",
    badge: "SPAN 2X · 35%",
    adr09Badges: ["ADR-09 3D", "SPAN 2x"],
    summary: "SPAN 2x ch48 + Nivel 1 (Dehaze 0.32 · Piel 0.35 · 3D 0.40) con damping 0.55.",
    intelligence_level: "span_ultra",
    defaults: {
      cas_sharpness: 0.48,
      soft_toe: 0.003,
      filmic_contrast: 1.07,
      temperature: 0.0,
      oklab_vibrance: 0.12,
      grain_strength_luma: 0.011,
      halation_strength: 0.05,
      lut_blend: 0.0,
      dehaze_strength: 0.32,
      glow_shield: 0.78,
      skin_recovery: 0.35,
      depth_sculpt: 0.4,
    },
  },
];

export type LogTag = "TODOS" | "STAGE-1" | "GPU" | "STAGE-3" | "QA" | "KILLSWITCH" | "SYSTEM";

export interface HealthStatus {
  status: string;
  service: string;
  version: string;
  db_mode: string;
  db_path: string;
  kill_switch_frozen: boolean;
  uptime_s: number;
  tools?: Record<string, StudioToolAvailability>;
}

export interface MediaAsset {
  id: string;
  file_path: string;
  filename: string;
  duration_s: number;
  width: number;
  height: number;
  fps_num: number;
  fps_den: number;
  fps_display: string;
  sar: string;
  dar: string;
  pix_fmt: string;
  codec_name: string;
  audio_codec: string;
  audio_channels: number;
  total_frames: number;
  segment_count_600f: number;
  ai_traffic_light: TrafficLight;
  ai_readiness?: AiReadinessLight;
  ai_notes: string;
  cadence_type?: string;
  cadence_label?: string;
  premaster_plan_path?: string | null;
  post_seedvr2_unpad?: Record<string, number>;
  source_type?: "LOCAL" | "GDRIVE_RCLONE";
  remote_path?: string | null;
  staged_local_path?: string | null;
  scanned_at: string;
}

export type DriveCategory = "PREMASTER" | "MASTER_DONE" | "RAW_DVD" | "OTHER";

export interface DriveStatusResponse {
  rclone_installed: boolean;
  rclone_path: string | null;
  remote_name: string;
  base_folder: string;
  remote_reachable: boolean;
  staging_dir: string;
  detail: string;
}

export interface DriveFolderEntry {
  name: string;
  remote_path: string;
  mod_time: string;
}

export interface DriveFileEntry {
  name: string;
  remote_path: string;
  size_bytes: number;
  mod_time: string;
  category: DriveCategory;
  staged_local: boolean;
  staged_local_path: string | null;
}

export interface DriveBrowseResponse {
  remote_name: string;
  current_path: string;
  parent_path: string | null;
  folders: DriveFolderEntry[];
  files: DriveFileEntry[];
}

export interface DriveStageResponse {
  staged_assets: MediaAsset[];
  failed: Array<{ remote_path: string; error: string }>;
}

export interface DriveStageProgress {
  remote_path: string;
  filename: string;
  percent: number;
  speed: string;
  eta: string;
  status: "downloading" | "scanning" | "done" | "error";
  local_path?: string;
  asset_id?: string;
  error?: string;
}

export interface PresetRecord {
  id: string;
  name: string;
  description: string;
  is_builtin: boolean;
  config: Record<string, unknown>;
}

export interface CostEstimate {
  song_count: number;
  total_video_minutes: number;
  stage1_usd: number;
  stage2_gpu_usd: number;
  stage2_cpu_ram_usd: number;
  boot_overhead_usd?: number;
  boot_amortization_savings_usd?: number;
  vfi_usd: number;
  seal_usd: number;
  estimated_usd: number;
  buffered_usd: number;
  safety_margin: number;
  projected_volume_gib: number;
  rate_card_source: string;
}

export interface BatchEstimateResponse {
  allowed: boolean;
  http_status: number;
  reasons: string[];
  estimate: CostEstimate;
  spent_today_usd: number;
  max_usd_cap: number;
  max_daily_usd: number;
  eta_seconds: number;
  preset_mode: string;
  cinema_finish_preset?: string;
  cinema_finish_base_preset?: CinemaFinishPresetName;
  cinema_finish_overrides?: CinemaFinishOverrides;
  intelligence_level?: IntelligenceLevel;
  enable_rife_vfi?: boolean;
  vsr_routing_mode?: VsrRoutingMode;
  vae_accel_mode?: VaeAccelMode;
  cloud_provider?: CloudProvider;
  routing_mode?: RoutingMode;
  cpu_offload_mode?: CpuOffloadMode;
  projected_mix?: boolean;
  provider_breakdown?: Record<string, ProviderBreakdownEntry>;
  vae_decoder_backend?: VaeDecoderBackend;
  cloud_comparison?: CloudArbitrageComparison;
  routing_savings_pct?: number;
}

export interface SegmentRecord {
  id: string;
  song_id: string;
  batch_id: string;
  segment_index: number;
  status: string;
  slot_index: number | null;
  modal_call_id: string | null;
  worker_gpu: string | null;
  useful_frames: number;
  provider_id?: string | null;
  provider_run_id?: string | null;
}

export interface SongRecord {
  id: string;
  batch_id: string;
  asset_id: string;
  filename: string | null;
  status: string;
  temporal_policy: string;
  enable_rife_vfi: number;
  total_segments: number;
  completed_segments: number;
  estimated_usd: number;
  actual_usd: number;
  output_mkv_path?: string | null;
  output_mp4_path?: string | null;
  canary_start_sec?: number;
  qa_report_path?: string | null;
  error_message?: string | null;
  telemetry?: SiliconTelemetry & Record<string, unknown>;
  segments: SegmentRecord[];
}

export interface BatchDetail {
  id: string;
  name: string;
  preset_id: string | null;
  status: string;
  max_usd_cap: number;
  estimated_usd: number;
  buffered_usd: number;
  actual_usd: number;
  budget_override_ack: number;
  kill_switch_frozen: number;
  created_at: string;
  live_phase?: string | null;
  elapsed_sec?: number;
  error_message?: string | null;
  cinema_finish_preset?: string;
  cinema_finish_overrides?: CinemaFinishOverrides;
  intelligence_level?: IntelligenceLevel;
  enable_rife_vfi?: boolean;
  vsr_routing_mode?: VsrRoutingMode;
  vae_accel_mode?: VaeAccelMode;
  cloud_provider?: CloudProvider;
  routing_mode?: RoutingMode;
  cpu_offload_mode?: CpuOffloadMode;
  vae_decoder_backend?: VaeDecoderBackend;
  songs: SongRecord[];
}

export interface GpuSlotSnapshot {
  slot_index: number;
  role: string;
  gpu: string;
  status: string;
  batch_id: string | null;
  song_id: string | null;
  segment_index: number | null;
  modal_call_id: string | null;
  phase?: string | null;
  elapsed_sec?: number;
}

export interface CloudStatusSnapshot {
  app_name: string;
  live_containers: number | null;
  max_containers: number;
  kill_switch_frozen: boolean;
  spent_today_usd: number;
  max_daily_usd: number;
  rate_card_source: string;
  modal_auth_source: string;
  slots: GpuSlotSnapshot[];
}

export interface KillSwitchStage {
  stage: number;
  name: string;
  status: "ok" | "warn" | "error";
  detail: string;
}

export interface KillSwitchReport {
  verified_zero: boolean;
  live_containers: number;
  nebius_live_instances?: number;
  remaining_container_ids: string[];
  cancelled_call_ids: string[];
  stopped_container_ids: string[];
  nebius_deleted_instance_ids?: string[];
  nebius_deleted_disk_ids?: string[];
  nebius_actions?: string[];
  stages: KillSwitchStage[];
  elapsed_s: number;
  telemetry_message: string;
}

export interface MaskedCredentialItem {
  key: string;
  configured: boolean;
  masked_suffix: string;
}

export interface VaultStatusResponse {
  vault_exists: boolean;
  encryption_mode: string;
  credentials: Record<string, MaskedCredentialItem>;
  modal_fallback_toml: boolean;
}

export interface StudioEvent {
  seq: number;
  type: string;
  tag: string;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface LogEntry {
  seq: number;
  tag: string;
  level: string;
  message: string;
  created_at: string;
}

export type QAVerdict = "PASS" | "WARN" | "FAIL";

export interface QAAtomCheck {
  name: string;
  status: QAVerdict;
  expected: string;
  actual: string;
  detail: string;
}

export interface QAIsoBmffLayout {
  is_mp4: boolean;
  top_level_boxes: string[];
  moov_offset: number | null;
  mdat_offset: number | null;
  moov_before_mdat: boolean | null;
}

export interface Mp4AtomsReport {
  file_path: string;
  container_format: string;
  file_size_bytes: number;
  status: QAVerdict;
  width: number;
  height: number;
  codec_name: string;
  profile: string;
  pix_fmt: string;
  color_primaries: string;
  color_trc: string;
  color_space: string;
  color_range: string;
  sar: string;
  dar: string;
  r_frame_rate: string;
  avg_frame_rate: string;
  fps_float: number;
  is_cfr: boolean;
  nb_read_packets: number;
  expected_frames: number | null;
  duration_s: number;
  corrupt_packets: number;
  zero_size_packets: number;
  iso_bmff: QAIsoBmffLayout;
  checks: QAAtomCheck[];
}

export interface SeamAlert {
  frame: number;
  pair_label: string;
  timestamp_sec: number;
  delta_luma: number;
  delta_chroma: number;
  z_score: number;
  status: QAVerdict;
  message: string;
}

export interface SeamAuditReport {
  status: QAVerdict;
  segment_size: number;
  seams_checked: number;
  max_delta_luma: number;
  max_delta_chroma: number;
  alerts: SeamAlert[];
}

export interface VisualAlert {
  frame: number;
  timestamp_sec: number;
  category: string;
  status: QAVerdict;
  metric_value: number;
  message: string;
}

export interface VisualMetricsReport {
  status: QAVerdict;
  sampled_frames: number;
  black_frames_detected: number;
  frozen_pairs_detected: number;
  mean_luma: number;
  std_luma: number;
  black_floor_p05: number;
  fft_hpr_nyq_diag_db_2nd_max: number;
  fft_hpr_per_frame: Array<{ frame: number; hpr_nyq_diag_db: number }>;
  alerts: VisualAlert[];
}

export interface QAClickableAlert {
  id: string;
  frame: number;
  timestamp_sec: number;
  category: string;
  status: QAVerdict;
  title: string;
  detail: string;
  delta_luma?: number | null;
  delta_chroma?: number | null;
  metric_value?: number | null;
}

export type AudioProfile = "purista" | "dsp_clasico" | "hibrido_ia";

export type AudioDeliverable = "mkv_flac" | "mp4_aac";

export interface AudioSyncReport {
  profile_requested: AudioProfile;
  profile_effective: AudioProfile;
  fallback_reason?: string | null;
  archival_lufs: number;
  archival_true_peak_dbtp: number;
  lossy_lufs: number;
  lossy_true_peak_dbtp: number;
  tpdf_dither_applied: boolean;
  offset_ms: number;
  drift_ms: number;
  passed: boolean;
  status: string;
  mkv_flac_path?: string | null;
  mp4_aac_path?: string | null;
  notes?: string[];
}

export interface VfiAuditAlert {
  frame: number;
  timestamp_sec: number;
  category: "vfi_false_freeze" | "vfi_linear_blend";
  status: QAVerdict;
  metric_value: number;
  message: string;
}

export interface VfiAuditReport {
  status: QAVerdict;
  passed: boolean;
  total_pairs: number;
  evaluated_pairs: number;
  false_freeze_count: number;
  false_freeze_pct: number;
  linear_blend_count: number;
  linear_blend_pct: number;
  flash_count: number;
  cut_count: number;
  whip_pan_count: number;
  interpolate_count: number;
  excluded_legit_holds: number;
  decisions_path?: string | null;
  alerts: VfiAuditAlert[];
}

export interface QAReport {
  schema_version: string;
  generated_at: string;
  song_id: string | null;
  batch_id: string | null;
  video_path: string;
  premaster_path: string | null;
  report_path: string;
  canary_start_sec: number;
  verdict: QAVerdict;
  exit_code: number;
  elapsed_s: number;
  atoms: Mp4AtomsReport;
  seams: SeamAuditReport;
  visual: VisualMetricsReport;
  vfi?: VfiAuditReport | null;
  telemetry: Record<string, unknown>;
  audio_sync?: AudioSyncReport | null;
  alerts: QAClickableAlert[];
}

export type StudioOpState = "idle" | "running" | "ok" | "error";

export interface GpuSmokeEngineResult {
  label: string;
  status: "PASS" | "FAIL";
  elapsed_ms: number;
  backend: string;
  detail: string;
  error?: string | null;
}

export interface GpuSmokeTestResult {
  status: "PASS" | "FAIL";
  passed: boolean;
  device: string;
  gpu_name: string;
  sm_arch: string;
  frames: number;
  width: number;
  height: number;
  elapsed_ms: number;
  wall_elapsed_s?: number;
  engines: Record<string, GpuSmokeEngineResult>;
}

export interface StudioOpSnapshot {
  op: "redeploy" | "sync_weights" | "gpu_smoke_test";
  status: StudioOpState;
  job_id?: string | null;
  message: string;
  result?: Record<string, unknown> | GpuSmokeTestResult | null;
  error?: string | null;
  updated_at?: string | null;
}

export interface StudioOpsMap {
  redeploy: StudioOpSnapshot;
  sync_weights: StudioOpSnapshot;
  gpu_smoke_test: StudioOpSnapshot;
}

export interface MpvActionResult {
  mpv_available: boolean;
  ok: boolean;
  action: "open" | "seek" | "pause" | "status";
  pipe_name: string;
  mpv_path?: string | null;
  detail: string;
}
