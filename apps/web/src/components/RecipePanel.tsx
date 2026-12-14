import { useEffect, useState } from "react";
import { ApiError } from "../lib/api";
import {
  CINEMA_FINISH_PRESETS,
  type AudioProfile,
  type BatchDetail,
  type BatchEstimateResponse,
  type CinemaFinishOverrides,
  type CloudProvider,
  type CpuOffloadMode,
  type CustomCinemaFinishPreset,
  type IntelligenceLevel,
  type MasteringConfigValues,
  type MediaAsset,
  type PresetRecord,
  type RoutingMode,
  type SavedMasteringConfig,
  type TemporalPolicy,
  type VaeAccelMode,
  type VaeDecoderBackend,
  type VsrRoutingMode,
} from "../types/studio";

interface RecipePanelProps {
  presets: PresetRecord[];
  customFinishPresets: CustomCinemaFinishPreset[];
  masteringConfigs: SavedMasteringConfig[];
  assets: MediaAsset[];
  batches: BatchDetail[];
  selectedAssetIds: string[];
  killSwitchFrozen: boolean;
  onEstimate: (payload: {
    asset_ids: string[];
    preset_id: string;
    temporal_policy: TemporalPolicy;
    enable_rife_vfi: boolean;
    max_usd_cap: number;
    cinema_finish_preset: string;
    cinema_finish_overrides?: CinemaFinishOverrides;
    intelligence_level?: IntelligenceLevel;
    audio_profile?: AudioProfile;
    vsr_routing_mode?: VsrRoutingMode;
    vae_accel_mode?: VaeAccelMode;
    cloud_provider?: CloudProvider;
    routing_mode?: RoutingMode;
    cpu_offload_mode?: CpuOffloadMode;
    vae_decoder_backend?: VaeDecoderBackend;
  }) => Promise<BatchEstimateResponse>;
  onLaunchBatch: (payload: {
    name: string;
    asset_ids: string[];
    preset_id: string;
    temporal_policy: TemporalPolicy;
    enable_rife_vfi: boolean;
    max_usd_cap: number;
    budget_override_ack: boolean;
    dispatch_cloud: boolean;
    canary_start_sec: number;
    cinema_finish_preset: string;
    cinema_finish_overrides?: CinemaFinishOverrides;
    intelligence_level?: IntelligenceLevel;
    audio_profile?: AudioProfile;
    vsr_routing_mode?: VsrRoutingMode;
    vae_accel_mode?: VaeAccelMode;
    cloud_provider?: CloudProvider;
    routing_mode?: RoutingMode;
    cpu_offload_mode?: CpuOffloadMode;
    vae_decoder_backend?: VaeDecoderBackend;
  }) => Promise<void>;
  onAudioOnlyRemux: (payload: {
    asset_ids: string[];
    audio_profile: AudioProfile;
    name: string;
  }) => Promise<void>;
  onDeleteBatch: (batchId: string, force?: boolean) => Promise<void>;
  onClearBatchHistory: () => Promise<void>;
  onDeleteCustomFinishPreset: (presetId: string) => Promise<void>;
  onSaveCustomFinishPreset: (payload: {
    name: string;
    base_preset: string;
    overrides: CinemaFinishOverrides;
    allow_overwrite?: boolean;
  }) => Promise<CustomCinemaFinishPreset>;
  onSaveMasteringConfig: (payload: {
    name: string;
    config: MasteringConfigValues;
    allow_overwrite?: boolean;
  }) => Promise<SavedMasteringConfig>;
  onDeleteMasteringConfig: (configId: string) => Promise<void>;
  onGoToLibrary: () => void;
}

const CANARY_START_PRESETS: { label: string; seconds: number }[] = [
  { label: "00:00", seconds: 0 },
  { label: "00:45", seconds: 45 },
  { label: "01:30", seconds: 90 },
  { label: "02:30", seconds: 150 },
];

function formatMmSs(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function parseTimecodeToSeconds(input: string): number | null {
  const trimmed = input.trim();
  if (!trimmed) return 0;
  if (/^\d+(\.\d+)?$/.test(trimmed)) {
    const val = Number(trimmed);
    return Number.isFinite(val) && val >= 0 ? val : null;
  }
  const parts = trimmed.split(":");
  if (parts.length === 2) {
    const mins = Number(parts[0]);
    const secs = Number(parts[1]);
    if (
      Number.isFinite(mins) &&
      Number.isFinite(secs) &&
      mins >= 0 &&
      secs >= 0 &&
      secs < 60
    ) {
      return mins * 60 + secs;
    }
    return null;
  }
  if (parts.length === 3) {
    const hrs = Number(parts[0]);
    const mins = Number(parts[1]);
    const secs = Number(parts[2]);
    if (
      Number.isFinite(hrs) &&
      Number.isFinite(mins) &&
      Number.isFinite(secs) &&
      hrs >= 0 &&
      mins >= 0 &&
      mins < 60 &&
      secs >= 0 &&
      secs < 60
    ) {
      return hrs * 3600 + mins * 60 + secs;
    }
    return null;
  }
  return null;
}

const TEMPORAL_OPTIONS: { value: TemporalPolicy; label: string; hint: string }[] = [
  { value: "29.97p", label: "29.97p", hint: "Estandar 1.0x" },
  { value: "23.976p", label: "23.976p IVTC", hint: "-20% USD" },
  { value: "59.94p_hero_2x", label: "59.94p Hero", hint: "Nativo 2x" },
];

const AUDIO_PROFILE_OPTIONS: Array<{
  value: AudioProfile;
  label: string;
  hint: string;
}> = [
  { value: "purista", label: "Perfil A · Purista", hint: "Bit-exact · Bypass dinamico" },
  { value: "dsp_clasico", label: "Perfil B · DSP Clasico", hint: "28 Hz HPF · TP 4x · 24-bit TPDF" },
  { value: "hibrido_ia", label: "Perfil C · Hibrido IA", hint: "Opt-in BS-RoFormer (fallback B)" },
];

const VSR_ROUTING_OPTIONS: Array<{
  value: VsrRoutingMode;
  label: string;
  badge: string;
  hint: string;
}> = [
  {
    value: "fixed_2_5x",
    label: "2.5x Nativo (Maxima Pureza)",
    badge: "1800x1200 · 640x960",
    hint: "Lienzo nativo 2.5x en todos los planos con paridad bit-a-bit de referencia.",
  },
  {
    value: "adaptive_2x_2_5x",
    label: "Adaptativo 2.0x/2.5x (-20% a -35% tiempo/USD)",
    badge: "FASE A+ · CORTE REAL",
    hint: "Enruta humo oscuro/planos abiertos a 2.0x (1440x960 -> 1800x1200) y rostros/textura a 2.5x.",
  },
];

const VAE_ACCEL_OPTIONS: Array<{
  value: VaeAccelMode;
  label: string;
  hint: string;
}> = [
  { value: "eager", label: "eager", hint: "Recomendado · Nativo sin overhead (~135s)" },
  { value: "compiled", label: "compiled", hint: "Opcional · torch.compile 29 submodulos (~152s)" },
  { value: "compiled_graph", label: "compiled_graph", hint: "Opcional · Compile + Grafos INIT/ACTIVE" },
];

const VAE_DECODER_BACKEND_OPTIONS: Array<{
  value: VaeDecoderBackend;
  label: string;
  badge: string;
  hint: string;
}> = [
  {
    value: "compiled_graph",
    label: "Nativo ComfyUI (Eager)",
    badge: "RECOMENDADO · RAPIDO",
    hint: "Flujo nativo ComfyUI FP16 sin overhead de 29 submodulos compilados (usa VAE_ACCEL_MODE).",
  },
  {
    value: "tensorrt_fp16",
    label: "TensorRT 10.15.1.29 FP16 (Experimental)",
    badge: "EXPERIMENTAL · ONNX",
    hint: "Experimental: exporta ONNX opset=17 (solo Decoder) con compuerta PSNR >= 58 dB y respaldo a compiled.",
  },
];

const CLOUD_PROVIDER_OPTIONS: Array<{
  value: CloudProvider;
  label: string;
  badge: string;
  hint: string;
}> = [
  {
    value: "modal",
    label: "Modal Serverless",
    badge: "ZERO-IDLE · <10 PISTAS",
    hint: "RTX-PRO-6000 scaledown=5s. Carril recomendado para canarios y lotes cortos.",
  },
  {
    value: "nebius_ondemand",
    label: "Nebius On-Demand + R2",
    badge: "$1.80/H ALL-IN",
    hint: "gpu-rtx6000-a dedicado sin preempción y $0.00 egress con Cloudflare R2.",
  },
  {
    value: "nebius_spot_capped",
    label: "Nebius Spot Acotado + R2",
    badge: "<= $1.35/H · >=10 PISTAS",
    hint: "SpotPricingPolicy con techo <= $1.35/h, checkpoint SIGTERM en R2 y DELETE estricto.",
  },
];

const ROUTING_MODE_OPTIONS: Array<{
  value: RoutingMode;
  label: string;
  badge: string;
  hint: string;
}> = [
  {
    value: "modal_only",
    label: "Modal unico (Default)",
    badge: "MODAL RTX PRO 6000",
    hint: "Ejecucion determinista exclusiva en Modal Starter sin reparto externo.",
  },
  {
    value: "multicloud",
    label: "Multi-Cloud",
    badge: "2.5x RTX PRO 6000 · 2.0x Cerebrium L40S",
    hint: "Enruta segmentos segun saldo, vencimiento y escala (Modal, Lightning AI, Cerebrium).",
  },
];

const CPU_OFFLOAD_OPTIONS: Array<{
  value: CpuOffloadMode;
  label: string;
  badge: string;
  hint: string;
}> = [
  {
    value: "local",
    label: "Laptop local (8 GB)",
    badge: "$0.00 CPU LOCAL",
    hint: "Stage 1, Stage 3, Audio y QA ejecutados en la estacion Windows local.",
  },
  {
    value: "daytona",
    label: "Daytona Remoto",
    badge: "8 vCPU · 16 GB RAM",
    hint: "Descarga Stage 1 / Stage 3 + Audio + QA a sandbox CPU remoto (solo lotes de produccion).",
  },
];

const BREAKDOWN_PROVIDER_LABELS: Record<string, { label: string; tag: string }> = {
  modal: { label: "Modal", tag: "MOD" },
  lightning: { label: "Lightning AI", tag: "LGT" },
  cerebrium: { label: "Cerebrium", tag: "CRB" },
  daytona: { label: "Daytona CPU", tag: "DAY" },
  deepgram: { label: "Deepgram", tag: "DGP" },
  unassigned: { label: "Sin asignar", tag: "N/A" },
};

const INTELLIGENCE_LEVEL_OPTIONS: Array<{
  value: IntelligenceLevel;
  label: string;
  hint: string;
}> = [
  { value: "analytic_v1", label: "Nivel 1 Analitico", hint: "0 pesos extra · Rapido" },
  { value: "neural_3d_v2", label: "Nivel 2 Cine 3D", hint: "Depth-Small FP16 + BiRefNet + YuNet/BiSeNet" },
  { value: "span_ultra", label: "Nivel 3 Master Ultra", hint: "Cine 3D + SPAN 2x ch48" },
];

type NewProfileKey =
  | "cas_sharpness"
  | "filmic_contrast"
  | "grain_strength_luma"
  | "dehaze_strength"
  | "skin_recovery"
  | "depth_sculpt";

const NEW_PROFILE_FIELDS: Array<{
  key: NewProfileKey;
  label: string;
  min: number;
  max: number;
  step: number;
}> = [
  { key: "cas_sharpness", label: "CAS", min: 0, max: 1, step: 0.01 },
  { key: "filmic_contrast", label: "Contraste", min: 0.5, max: 1.6, step: 0.01 },
  { key: "grain_strength_luma", label: "Grano", min: 0, max: 0.05, step: 0.001 },
  { key: "dehaze_strength", label: "Dehaze", min: 0, max: 0.85, step: 0.01 },
  { key: "skin_recovery", label: "Piel", min: 0, max: 0.75, step: 0.01 },
  { key: "depth_sculpt", label: "3D", min: 0, max: 1, step: 0.01 },
];

const INTELLIGENCE_LEVEL_LABELS: Record<IntelligenceLevel, string> = {
  off: "Bypass (Nivel 0)",
  analytic_v1: "Nivel 1 Analitico",
  neural_3d_v2: "Nivel 2 Cine 3D",
  span_ultra: "Nivel 3 Master Ultra (SPAN+3D)",
};

function profileDefaultsFor(
  base: string,
  customs: CustomCinemaFinishPreset[]
): Record<NewProfileKey, number> {
  const custom = customs.find((c) => c.preset_id === base);
  const factoryName = custom ? custom.base_preset : base;
  const spec = CINEMA_FINISH_PRESETS.find((p) => p.name === factoryName) ?? CINEMA_FINISH_PRESETS[2];
  const out = {} as Record<NewProfileKey, number>;
  for (const f of NEW_PROFILE_FIELDS) {
    const fromCustom = custom ? (custom.overrides?.[f.key] ?? custom[f.key]) : undefined;
    out[f.key] = typeof fromCustom === "number" ? fromCustom : spec.defaults[f.key];
  }
  return out;
}

function profileLevelFor(base: string, customs: CustomCinemaFinishPreset[]): IntelligenceLevel {
  const custom = customs.find((c) => c.preset_id === base);
  if (custom) {
    return (custom.overrides?.intelligence_level ?? custom.intelligence_level ?? "off") as IntelligenceLevel;
  }
  return CINEMA_FINISH_PRESETS.find((p) => p.name === base)?.intelligence_level ?? "off";
}

const LAST_MASTERING_CONFIG_STORAGE_KEY = "crs.mastering.last_config.v1";

function loadStoredMasteringConfig(): Partial<MasteringConfigValues> {
  try {
    const raw = window.localStorage.getItem(LAST_MASTERING_CONFIG_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? (parsed as Partial<MasteringConfigValues>) : {};
  } catch {
    return {};
  }
}

export function RecipePanel({
  presets,
  customFinishPresets,
  masteringConfigs,
  assets,
  batches,
  selectedAssetIds,
  killSwitchFrozen,
  onEstimate,
  onLaunchBatch,
  onAudioOnlyRemux,
  onDeleteBatch,
  onClearBatchHistory,
  onDeleteCustomFinishPreset,
  onSaveCustomFinishPreset,
  onSaveMasteringConfig,
  onDeleteMasteringConfig,
  onGoToLibrary,
}: RecipePanelProps) {
  const [initialStored] = useState<Partial<MasteringConfigValues>>(() => loadStoredMasteringConfig());
  const [presetId, setPresetId] = useState(
    () => initialStored.preset_id || "archival-45m-oklab-10bit"
  );
  const [cinemaFinishPreset, setCinemaFinishPreset] = useState<string>(
    () => initialStored.cinema_finish_preset || "Micro-Detalle CAS + Cine"
  );
  const [cinemaFinishOverrides, setCinemaFinishOverrides] = useState<
    CinemaFinishOverrides | undefined
  >(undefined);
  const [intelligenceLevel, setIntelligenceLevel] = useState<IntelligenceLevel>(
    () => initialStored.intelligence_level || "analytic_v1"
  );
  const [deletingCustomId, setDeletingCustomId] = useState<string | null>(null);
  const [newProfileOpen, setNewProfileOpen] = useState(false);
  const [newProfileBase, setNewProfileBase] = useState<string>("Micro-Detalle CAS + Cine");
  const [newProfileName, setNewProfileName] = useState("");
  const [newProfileLevel, setNewProfileLevel] = useState<IntelligenceLevel>("analytic_v1");
  const [newProfileVals, setNewProfileVals] = useState<Record<NewProfileKey, number>>(
    () => profileDefaultsFor("Micro-Detalle CAS + Cine", [])
  );
  const [newProfileBusy, setNewProfileBusy] = useState(false);
  const [newProfileError, setNewProfileError] = useState<string | null>(null);
  const [profileNotice, setProfileNotice] = useState<string | null>(null);
  const [saveConfigOpen, setSaveConfigOpen] = useState(false);
  const [saveConfigName, setSaveConfigName] = useState("");
  const [saveConfigBusy, setSaveConfigBusy] = useState(false);
  const [saveConfigError, setSaveConfigError] = useState<string | null>(null);
  const [configNotice, setConfigNotice] = useState<string | null>(null);
  const [deletingConfigId, setDeletingConfigId] = useState<string | null>(null);
  const [deletingBatchId, setDeletingBatchId] = useState<string | null>(null);
  const [confirmDeleteBatchId, setConfirmDeleteBatchId] = useState<string | null>(null);
  const [confirmClearHistory, setConfirmClearHistory] = useState(false);
  const [batchName, setBatchName] = useState(
    () => initialStored.batch_name || "Concierto Master 10-bit"
  );
  const [temporalPolicy, setTemporalPolicy] = useState<TemporalPolicy>(
    () => initialStored.temporal_policy || "29.97p"
  );
  const [vsrRoutingMode, setVsrRoutingMode] = useState<VsrRoutingMode>(
    () => initialStored.vsr_routing_mode || "fixed_2_5x"
  );
  const [vaeAccelMode, setVaeAccelMode] = useState<VaeAccelMode>(
    () => initialStored.vae_accel_mode || "eager"
  );
  const [cloudProvider, setCloudProvider] = useState<CloudProvider>(
    () => initialStored.cloud_provider || "modal"
  );
  const [routingMode, setRoutingMode] = useState<RoutingMode>(
    () => (initialStored.routing_mode === "multicloud" ? "multicloud" : "modal_only")
  );
  const [cpuOffloadMode, setCpuOffloadMode] = useState<CpuOffloadMode>(
    () => (initialStored.cpu_offload_mode === "daytona" ? "daytona" : "local")
  );
  const [vaeDecoderBackend, setVaeDecoderBackend] = useState<VaeDecoderBackend>(
    () => initialStored.vae_decoder_backend || "compiled_graph"
  );
  const [audioProfile, setAudioProfile] = useState<AudioProfile>(
    () => initialStored.audio_profile || "purista"
  );
  const [audioRemuxBusy, setAudioRemuxBusy] = useState(false);
  const [rifeRequested, setEnableRife] = useState(() => Boolean(initialStored.enable_rife_vfi));
  const enableRife = rifeRequested && temporalPolicy !== "59.94p_hero_2x";
  const [maxUsdCap, setMaxUsdCap] = useState(() =>
    typeof initialStored.max_usd_cap === "number" && initialStored.max_usd_cap > 0
      ? initialStored.max_usd_cap
      : 10.0
  );
  const [dispatchCloud, setDispatchCloud] = useState(() => Boolean(initialStored.dispatch_cloud));
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [canaryStartInput, setCanaryStartInput] = useState("00:00");
  const [canaryStartSec, setCanaryStartSec] = useState(0);

  const [estimate, setEstimate] = useState<BatchEstimateResponse | null>(null);
  const [estError, setEstError] = useState<string | null>(null);
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);

  const [overrideModal, setOverrideModal] = useState<{
    reasons: string[];
    requiresAck: boolean;
  } | null>(null);

  useEffect(() => {
    const exists = CINEMA_FINISH_PRESETS.some((p) => p.name === cinemaFinishPreset)
      || customFinishPresets.some((p) => p.preset_id === cinemaFinishPreset);
    if (!exists) {
      setCinemaFinishPreset("Micro-Detalle CAS + Cine");
      setCinemaFinishOverrides(undefined);
    }
  }, [cinemaFinishPreset, customFinishPresets]);

  // Auto-persist last used Mastering configuration to localStorage for instant restore on relaunch
  useEffect(() => {
    try {
      const snapshot: MasteringConfigValues = {
        preset_id: presetId,
        cinema_finish_preset: cinemaFinishPreset,
        intelligence_level: intelligenceLevel,
        vsr_routing_mode: vsrRoutingMode,
        cloud_provider: cloudProvider,
        routing_mode: routingMode,
        cpu_offload_mode: cpuOffloadMode,
        vae_decoder_backend: vaeDecoderBackend,
        audio_profile: audioProfile,
        temporal_policy: temporalPolicy,
        enable_rife_vfi: rifeRequested,
        vae_accel_mode: vaeAccelMode,
        max_usd_cap: maxUsdCap,
        batch_name: batchName,
        dispatch_cloud: dispatchCloud,
      };
      window.localStorage.setItem(LAST_MASTERING_CONFIG_STORAGE_KEY, JSON.stringify(snapshot));
    } catch {
      // Ignore storage quota / private mode restrictions
    }
  }, [
    presetId,
    cinemaFinishPreset,
    intelligenceLevel,
    vsrRoutingMode,
    cloudProvider,
    routingMode,
    cpuOffloadMode,
    vaeDecoderBackend,
    audioProfile,
    temporalPolicy,
    rifeRequested,
    vaeAccelMode,
    maxUsdCap,
    batchName,
    dispatchCloud,
  ]);

  const applySavedMasteringConfig = (entry: SavedMasteringConfig) => {
    const cfg = entry.config;
    if (cfg.preset_id) setPresetId(cfg.preset_id);
    const finishValid =
      CINEMA_FINISH_PRESETS.some((p) => p.name === cfg.cinema_finish_preset) ||
      customFinishPresets.some((p) => p.preset_id === cfg.cinema_finish_preset);
    setCinemaFinishPreset(finishValid ? cfg.cinema_finish_preset : "Micro-Detalle CAS + Cine");
    setCinemaFinishOverrides(undefined);
    if (cfg.intelligence_level) setIntelligenceLevel(cfg.intelligence_level);
    if (cfg.vsr_routing_mode) setVsrRoutingMode(cfg.vsr_routing_mode);
    if (cfg.cloud_provider) setCloudProvider(cfg.cloud_provider);
    setRoutingMode(cfg.routing_mode === "multicloud" ? "multicloud" : "modal_only");
    setCpuOffloadMode(cfg.cpu_offload_mode === "daytona" ? "daytona" : "local");
    if (cfg.vae_decoder_backend) setVaeDecoderBackend(cfg.vae_decoder_backend);
    if (cfg.audio_profile) setAudioProfile(cfg.audio_profile);
    if (cfg.temporal_policy) setTemporalPolicy(cfg.temporal_policy);
    setEnableRife(Boolean(cfg.enable_rife_vfi));
    if (cfg.vae_accel_mode) setVaeAccelMode(cfg.vae_accel_mode);
    if (typeof cfg.max_usd_cap === "number" && cfg.max_usd_cap > 0) setMaxUsdCap(cfg.max_usd_cap);
    if (cfg.batch_name) setBatchName(cfg.batch_name);
    setDispatchCloud(Boolean(cfg.dispatch_cloud));
    setSaveConfigError(null);
    setConfigNotice(
      finishValid
        ? `Configuracion "${entry.name}" aplicada.`
        : `Configuracion "${entry.name}" aplicada (perfil cine borrado -> Micro-Detalle CAS + Cine).`
    );
  };

  const finishLabel = customFinishPresets.find((p) => p.preset_id === cinemaFinishPreset)?.name ?? cinemaFinishPreset;
  const selectedPreset = presets.find((p) => p.id === presetId);
  const isCanary = selectedPreset?.config?.mode === "canary_129f";
  const selectedAssets = assets.filter((a) => selectedAssetIds.includes(a.id));
  const primaryCanaryAsset = selectedAssets[0] ?? null;
  const parsedCanarySec = parseTimecodeToSeconds(canaryStartInput);
  const canaryStartInvalid =
    isCanary &&
    (parsedCanarySec === null ||
      (primaryCanaryAsset !== null &&
        primaryCanaryAsset.duration_s > 0 &&
        parsedCanarySec >= primaryCanaryAsset.duration_s));
  const totalSegments = isCanary
    ? 1
    : selectedAssets.reduce((sum, a) => sum + Math.max(1, a.segment_count_600f), 0);

  useEffect(() => {
    if (isCanary) {
      setMaxUsdCap(0.4);
    } else if (maxUsdCap === 0.4) {
      setMaxUsdCap(10.0);
    }
  }, [isCanary, maxUsdCap]);

  useEffect(() => {
    let active = true;
    if (!isCanary && selectedAssetIds.length === 0) {
      setEstimate(null);
      setEstError(null);
      return;
    }

    onEstimate({
      asset_ids: selectedAssetIds,
      preset_id: presetId,
      temporal_policy: temporalPolicy,
      enable_rife_vfi: enableRife,
      max_usd_cap: maxUsdCap,
      cinema_finish_preset: cinemaFinishPreset,
      cinema_finish_overrides: cinemaFinishOverrides,
      intelligence_level: intelligenceLevel,
      audio_profile: audioProfile,
      vsr_routing_mode: vsrRoutingMode,
      vae_accel_mode: vaeAccelMode,
      cloud_provider: cloudProvider,
      routing_mode: routingMode,
      cpu_offload_mode: cpuOffloadMode,
      vae_decoder_backend: vaeDecoderBackend,
    })
      .then((res) => {
        if (!active) return;
        setEstimate(res);
        setEstError(null);
      })
      .catch((err) => {
        if (!active) return;
        setEstError(err instanceof Error ? err.message : "Error en pre-calculo FinOps");
      });

    return () => {
      active = false;
    };
  }, [
    selectedAssetIds,
    presetId,
    temporalPolicy,
    enableRife,
    maxUsdCap,
    cinemaFinishPreset,
    cinemaFinishOverrides,
    intelligenceLevel,
    audioProfile,
    vsrRoutingMode,
    vaeAccelMode,
    cloudProvider,
    routingMode,
    cpuOffloadMode,
    vaeDecoderBackend,
    isCanary,
    onEstimate,
  ]);

  const submitBatch = async (budgetOverrideAck: boolean) => {
    setLaunching(true);
    setLaunchError(null);
    try {
      await onLaunchBatch({
        name: batchName,
        asset_ids: selectedAssetIds,
        preset_id: presetId,
        temporal_policy: temporalPolicy,
        enable_rife_vfi: enableRife,
        max_usd_cap: maxUsdCap,
        budget_override_ack: budgetOverrideAck,
        dispatch_cloud: dispatchCloud,
        canary_start_sec: isCanary ? canaryStartSec : 0,
        cinema_finish_preset: cinemaFinishPreset,
        cinema_finish_overrides: cinemaFinishOverrides,
        intelligence_level: intelligenceLevel,
        audio_profile: audioProfile,
        vsr_routing_mode: vsrRoutingMode,
        vae_accel_mode: vaeAccelMode,
        cloud_provider: cloudProvider,
        routing_mode: routingMode,
        cpu_offload_mode: cpuOffloadMode,
        vae_decoder_backend: vaeDecoderBackend,
      });
      setOverrideModal(null);
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        const code = String(err.body.code ?? "");
        if (code === "BUDGET_EXCEEDED") {
          setOverrideModal({
            reasons: Array.isArray(err.body.reasons)
              ? (err.body.reasons as string[])
              : [err.message],
            requiresAck: Boolean(err.body.requires_override_ack),
          });
        } else {
          setLaunchError(err.message);
        }
      } else if (err instanceof ApiError) {
        const detail =
          typeof err.body?.detail === "string" && err.body.detail.trim()
            ? err.body.detail
            : err.message;
        setLaunchError(detail);
      } else {
        setLaunchError(err instanceof Error ? err.message : "No se pudo iniciar la masterizacion");
      }
    } finally {
      setLaunching(false);
    }
  };

  return (
    <div className="section-enter space-y-5">
      {/* Section Header */}
      <div className="exec-stagger-1 flex flex-wrap items-end justify-between gap-3 px-1">
        <div>
          <h1
            className="font-display text-2xl font-bold tracking-tight"
            style={{ color: "var(--text-strong)" }}
          >
            Receta de Masterizacion
          </h1>
          <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
            Configura el motor SeedVR2 10-bit Oklab y revisa la proyeccion FinOps antes de lanzar.
          </p>
        </div>

        <button
          type="button"
          onClick={onGoToLibrary}
          className="btn-expressive h-9 px-3.5 text-xs"
        >
          {selectedAssetIds.length > 0
            ? `${selectedAssetIds.length} seleccionados · Cambiar`
            : "Elegir canciones en Biblioteca"}
        </button>
      </div>

      {/* Compact Saved Mastering Configurations Bar */}
      <div className="glass-panel exec-stagger-1 rounded-3xl px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className="font-display text-xs font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              Configuraciones Guardadas
            </span>
            <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
              Memoria automatica activa · {masteringConfigs.length} guardadas
            </span>
          </div>

          <button
            type="button"
            onClick={() => {
              setSaveConfigOpen((prev) => !prev);
              setSaveConfigError(null);
              setConfigNotice(null);
            }}
            className="btn-gemini-shimmer h-7 px-3 text-[11px]"
          >
            {saveConfigOpen ? "Cerrar" : "Guardar config actual"}
          </button>
        </div>

        {masteringConfigs.length > 0 && (
          <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
            {masteringConfigs.map((entry) => (
              <div
                key={entry.config_id}
                className="inline-flex items-center gap-1 rounded-xl px-2.5 py-1"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <button
                  type="button"
                  onClick={() => applySavedMasteringConfig(entry)}
                  className="cursor-pointer font-display text-[11px] font-semibold"
                  style={{ color: "var(--text-strong)" }}
                  title={`Aplicar "${entry.name}" (${entry.config.temporal_policy} · ${entry.config.vsr_routing_mode} · ${entry.config.vae_accel_mode})`}
                >
                  {entry.name}
                </button>
                <button
                  type="button"
                  disabled={deletingConfigId === entry.config_id}
                  onClick={async () => {
                    setDeletingConfigId(entry.config_id);
                    setSaveConfigError(null);
                    try {
                      await onDeleteMasteringConfig(entry.config_id);
                      setConfigNotice(`Configuracion "${entry.name}" eliminada.`);
                    } catch (err) {
                      setSaveConfigError(
                        err instanceof Error ? err.message : "No se pudo eliminar la configuracion."
                      );
                    } finally {
                      setDeletingConfigId(null);
                    }
                  }}
                  className="ml-0.5 cursor-pointer px-1 font-mono-tabular text-[10px]"
                  style={{ color: "var(--text-muted)" }}
                  title="Eliminar configuracion guardada"
                >
                  {deletingConfigId === entry.config_id ? "..." : "x"}
                </button>
              </div>
            ))}
          </div>
        )}

        {saveConfigOpen && (
          <div className="mt-2.5 flex flex-wrap items-center gap-2">
            <input
              type="text"
              maxLength={80}
              value={saveConfigName}
              placeholder="Ej. Produccion Soda 60p"
              onChange={(e) => setSaveConfigName(e.target.value)}
              className="studio-input max-w-xs flex-1 text-xs"
            />
            <button
              type="button"
              disabled={saveConfigBusy}
              onClick={async () => {
                const clean = saveConfigName.trim();
                if (!clean) {
                  setSaveConfigError("Escribe un nombre para guardar la configuracion.");
                  return;
                }
                setSaveConfigBusy(true);
                setSaveConfigError(null);
                try {
                  const saved = await onSaveMasteringConfig({
                    name: clean,
                    config: {
                      preset_id: presetId,
                      cinema_finish_preset: cinemaFinishPreset,
                      intelligence_level: intelligenceLevel,
                      vsr_routing_mode: vsrRoutingMode,
                      cloud_provider: cloudProvider,
                      routing_mode: routingMode,
                      cpu_offload_mode: cpuOffloadMode,
                      vae_decoder_backend: vaeDecoderBackend,
                      audio_profile: audioProfile,
                      temporal_policy: temporalPolicy,
                      enable_rife_vfi: rifeRequested,
                      vae_accel_mode: vaeAccelMode,
                      max_usd_cap: maxUsdCap,
                      batch_name: batchName,
                      dispatch_cloud: dispatchCloud,
                    },
                  });
                  setConfigNotice(`Configuracion "${saved.name}" guardada.`);
                  setSaveConfigName("");
                  setSaveConfigOpen(false);
                } catch (err) {
                  setSaveConfigError(
                    err instanceof Error ? err.message : "No se pudo guardar la configuracion."
                  );
                } finally {
                  setSaveConfigBusy(false);
                }
              }}
              className="btn-gemini-shimmer h-8 px-3.5 text-xs"
            >
              {saveConfigBusy ? "Guardando..." : "Guardar"}
            </button>
            <button
              type="button"
              onClick={() => {
                setSaveConfigOpen(false);
                setSaveConfigError(null);
              }}
              className="btn-expressive h-8 px-3 text-xs"
            >
              Cancelar
            </button>
          </div>
        )}

        {saveConfigError && (
          <p
            role="alert"
            className="mt-2 rounded-xl px-3 py-1.5 text-[11px] font-semibold"
            style={{
              background: "rgba(239,68,68,0.12)",
              color: "#ef4444",
              border: "1px solid rgba(239,68,68,0.45)",
            }}
          >
            {saveConfigError}
          </p>
        )}

        {configNotice && (
          <p
            role="status"
            className="mt-2 rounded-xl px-3 py-1.5 text-[11px] font-semibold"
            style={{
              background: "var(--accent-cyan-soft-bg)",
              color: "var(--accent-cyan)",
            }}
          >
            {configNotice}
          </p>
        )}
      </div>

      {/* 2-Column 7 / 5 Layout */}
      <div className="grid items-start gap-5 lg:grid-cols-12">
        {/* Left Column (7/12): Preset Cards, Temporal Segmented Tabs, RIFE Switch, Advanced Accordion */}
        <div className="exec-stagger-2 space-y-5 lg:col-span-7">
          {/* Selectable Preset Cards */}
          <div className="glass-panel rounded-3xl p-5">
            <div className="mb-3 flex items-center justify-between">
              <h2
                className="font-display text-sm font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                Perfil de Procesamiento
              </h2>
              <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                Blackwell sm_120
              </span>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              {presets.map((preset) => {
                const active = preset.id === presetId;
                const modeLabel =
                  preset.config?.mode === "canary_129f" ? "129f · 360s" : "45M · 10-bit";
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => setPresetId(preset.id)}
                    className={`cursor-pointer rounded-2xl p-4 text-left ${
                      active ? "glass-card-active" : "glass-card"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span
                        className="font-display text-sm font-semibold"
                        style={{ color: "var(--text-strong)" }}
                      >
                        {preset.name}
                      </span>
                      <span
                        className="shrink-0 rounded-full px-2 py-0.5 font-mono-tabular text-[10px] font-medium"
                        style={{
                          background: active
                            ? "var(--accent-soft-bg)"
                            : "var(--glass-track-bg)",
                          color: active ? "var(--accent-blue)" : "var(--text-secondary)",
                        }}
                      >
                        {modeLabel}
                      </span>
                    </div>
                    <p
                      className="mt-2 line-clamp-3 text-xs leading-relaxed"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {preset.description}
                    </p>
                  </button>
                );
              })}
            </div>

            {isCanary && (
              <div
                className="mt-4 rounded-2xl p-4"
                style={{
                  background: "var(--glass-card-active-bg)",
                  border: "1px solid var(--glass-card-active-border)",
                }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <label
                      htmlFor="canary-start-mmss"
                      className="font-display text-xs font-semibold"
                      style={{ color: "var(--text-strong)" }}
                    >
                      Inicio del Canario (MM:SS)
                    </label>
                    <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                      Extrae 129 cuadros CFR exactos (4.30 s) a partir de este instante del origen.
                    </p>
                  </div>
                  <span
                    className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[11px] font-semibold"
                    style={{
                      background: "var(--accent-cyan-soft-bg)",
                      color: "var(--accent-cyan)",
                    }}
                  >
                    {parsedCanarySec !== null ? `${parsedCanarySec.toFixed(1)} s` : "Formato invalido"}
                    {primaryCanaryAsset && primaryCanaryAsset.duration_s > 0
                      ? ` / ${formatMmSs(primaryCanaryAsset.duration_s)}`
                      : ""}
                  </span>
                </div>

                <div className="mt-3 flex flex-wrap items-center gap-2.5">
                  <input
                    id="canary-start-mmss"
                    type="text"
                    value={canaryStartInput}
                    placeholder="01:30"
                    onChange={(e) => {
                      const raw = e.target.value;
                      setCanaryStartInput(raw);
                      const parsed = parseTimecodeToSeconds(raw);
                      if (parsed !== null) {
                        setCanaryStartSec(parsed);
                      }
                    }}
                    className="studio-input w-28 font-mono-tabular text-xs font-semibold"
                  />

                  <div className="flex flex-wrap items-center gap-1.5">
                    {CANARY_START_PRESETS.map((preset) => {
                      const activePreset = parsedCanarySec === preset.seconds;
                      const exceeds =
                        primaryCanaryAsset !== null &&
                        primaryCanaryAsset.duration_s > 0 &&
                        preset.seconds >= primaryCanaryAsset.duration_s;
                      return (
                        <button
                          key={preset.label}
                          type="button"
                          disabled={exceeds}
                          onClick={() => {
                            setCanaryStartInput(preset.label);
                            setCanaryStartSec(preset.seconds);
                          }}
                          className={`rounded-xl px-2.5 py-1.5 font-mono-tabular text-[11px] font-semibold transition-all ${
                            activePreset ? "btn-gemini-shimmer" : "btn-expressive"
                          }`}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {canaryStartInvalid && (
                  <p
                    className="mt-2 font-mono-tabular text-[11px]"
                    style={{ color: "var(--accent-indigo)" }}
                  >
                    {parsedCanarySec === null
                      ? "Ingresa un tiempo valido en formato MM:SS (ej. 01:30)."
                      : "El instante elegido excede la duracion total del video seleccionado."}
                  </p>
                )}
              </div>
            )}
          </div>

          {/* ADR-08 Cinema Finish 10-bit Selector (5 Closed Studio Profiles) */}
          <div className="glass-panel rounded-3xl p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2
                  className="font-display text-sm font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Acabado Cinematografico (ADR-08 / ADR-09)
                </h2>
                <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                  Streaming GPU FP32 (lotes &le; 8f, &lt; 1.8 GB VRAM) con inteligencia 3D y SPAN 2x calibrados.
                </p>
              </div>
              <span className="gemini-gradient-badge">5 PERFILES · ADR-09</span>
            </div>

            <div className="grid gap-2.5 sm:grid-cols-2">
              {CINEMA_FINISH_PRESETS.map((profile) => {
                const active = cinemaFinishPreset === profile.name;
                return (
                  <button
                    key={profile.name}
                    type="button"
                    onClick={() => {
                      setCinemaFinishPreset(profile.name);
                      setCinemaFinishOverrides(undefined);
                      setIntelligenceLevel(profile.intelligence_level);
                    }}
                    className={`cursor-pointer rounded-2xl p-3.5 text-left transition-all ${
                      active ? "glass-card-active" : "glass-card"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span
                        className="font-display text-xs font-semibold leading-snug"
                        style={{ color: "var(--text-strong)" }}
                      >
                        {profile.name}
                      </span>
                      <span
                        className="shrink-0 rounded-full px-2 py-0.5 font-mono-tabular text-[9px] font-semibold"
                        style={{
                          background: active
                            ? "var(--accent-cyan-soft-bg)"
                            : profile.recommended
                            ? "var(--accent-soft-bg)"
                            : "var(--glass-track-bg)",
                          color: active
                            ? "var(--accent-cyan)"
                            : profile.recommended
                            ? "var(--accent-blue)"
                            : "var(--text-muted)",
                        }}
                      >
                        {profile.badge}
                      </span>
                    </div>
                    {profile.adr09Badges && profile.adr09Badges.length > 0 && (
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {profile.adr09Badges.map((tag) => (
                          <span
                            key={tag}
                            className="rounded-full px-2 py-0.5 font-mono-tabular text-[9px] font-semibold"
                            style={{
                              background:
                                tag === "SPAN 2x"
                                  ? "var(--accent-indigo-soft-bg)"
                                  : "var(--accent-cyan-soft-bg)",
                              color:
                                tag === "SPAN 2x"
                                  ? "var(--accent-indigo)"
                                  : "var(--accent-cyan)",
                              border: "1px solid var(--border-accent)",
                            }}
                          >
                            {tag}
                          </span>
                        ))}
                      </div>
                    )}
                    <p
                      className="mt-1.5 text-[11px] leading-relaxed"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {profile.summary}
                    </p>
                  </button>
                );
              })}
            </div>

            {/* ADR-09 Intelligence Level Selector (Nivel 1 / Nivel 2 Cine 3D / Nivel 3 Ultra SPAN+3D) */}
            <div
              className="mt-4 border-t pt-4"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span
                  className="font-display text-xs font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Nivel de Inteligencia 3D (ADR-09)
                </span>
                <span className="font-mono-tabular text-[10px]" style={{ color: "var(--accent-cyan)" }}>
                  {INTELLIGENCE_LEVEL_LABELS[intelligenceLevel]}
                </span>
              </div>
              <div className="segmented-track grid w-full grid-cols-1 gap-1 sm:grid-cols-3">
                {INTELLIGENCE_LEVEL_OPTIONS.map((opt) => {
                  const active = intelligenceLevel === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => setIntelligenceLevel(opt.value)}
                      className={`segmented-item flex flex-col items-center px-2 py-2 text-center ${
                        active ? "segmented-item-active" : ""
                      }`}
                    >
                      <span className="font-display text-xs font-semibold">{opt.label}</span>
                      <span
                        className="mt-0.5 font-mono-tabular text-[10px]"
                        style={{
                          color: active ? "var(--accent-cyan)" : "var(--text-muted)",
                        }}
                      >
                        {opt.hint}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Saved User Custom Cinema Finish Presets */}
            <div
              className="mt-4 border-t pt-4"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <div className="mb-2.5 flex items-center justify-between gap-2">
                <span
                  className="font-display text-xs font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Mis Perfiles Personalizados
                </span>
                <span
                  className="font-mono-tabular text-[10px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  {customFinishPresets.length} guardados
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setNewProfileOpen((prev) => !prev);
                    setNewProfileError(null);
                    setProfileNotice(null);
                  }}
                  className="btn-gemini-shimmer h-7 px-3 text-[11px]"
                >
                  {newProfileOpen ? "Cerrar" : "+ Nuevo perfil"}
                </button>
              </div>

              {profileNotice && (
                <p
                  role="status"
                  className="mb-2.5 rounded-2xl px-3.5 py-2 text-[11px] font-semibold"
                  style={{
                    background: "var(--accent-cyan-soft-bg)",
                    color: "var(--accent-cyan)",
                    border: "1px solid var(--border-accent)",
                  }}
                >
                  {profileNotice}
                </p>
              )}

              {newProfileOpen && (
                <div
                  className="mb-3 space-y-3 rounded-2xl p-3.5"
                  style={{
                    background: "var(--glass-card-bg)",
                    border: "1px solid var(--border-subtle)",
                  }}
                >
                  <div className="grid gap-2.5 sm:grid-cols-2">
                    <label className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
                      Perfil base
                      <select
                        value={newProfileBase}
                        onChange={(e) => {
                          const base = e.target.value;
                          setNewProfileBase(base);
                          setNewProfileVals(profileDefaultsFor(base, customFinishPresets));
                          setNewProfileLevel(profileLevelFor(base, customFinishPresets));
                        }}
                        className="studio-input mt-1 text-xs"
                      >
                        {CINEMA_FINISH_PRESETS.map((p) => (
                          <option key={p.name} value={p.name}>
                            {p.name}
                          </option>
                        ))}
                        {customFinishPresets.map((c) => (
                          <option key={c.preset_id} value={c.preset_id}>
                            {c.name} (duplicar)
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
                      Nombre
                      <input
                        type="text"
                        maxLength={80}
                        value={newProfileName}
                        placeholder="Ej. Soda Live Cine"
                        onChange={(e) => setNewProfileName(e.target.value)}
                        className="studio-input mt-1 text-xs"
                      />
                    </label>
                  </div>

                  <label className="block text-[11px]" style={{ color: "var(--text-secondary)" }}>
                    Nivel 3D / SPAN
                    <select
                      value={newProfileLevel}
                      onChange={(e) => setNewProfileLevel(e.target.value as IntelligenceLevel)}
                      className="studio-input mt-1 text-xs"
                    >
                      {INTELLIGENCE_LEVEL_OPTIONS.map((o) => (
                        <option key={o.value} value={o.value}>
                          {o.label} · {o.hint}
                        </option>
                      ))}
                      <option value="off">Bypass (Nivel 0)</option>
                    </select>
                  </label>

                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                    {NEW_PROFILE_FIELDS.map((f) => (
                      <label key={f.key} className="text-[10px]" style={{ color: "var(--text-secondary)" }}>
                        {f.label} ({f.min}–{f.max})
                        <input
                          type="number"
                          step={f.step}
                          min={f.min}
                          max={f.max}
                          value={newProfileVals[f.key]}
                          onChange={(e) =>
                            setNewProfileVals((prev) => ({
                              ...prev,
                              [f.key]: Number(e.target.value),
                            }))
                          }
                          className="studio-input mt-1 font-mono-tabular text-xs"
                        />
                      </label>
                    ))}
                  </div>

                  {newProfileError && (
                    <p
                      role="alert"
                      className="rounded-xl px-3 py-2 text-[11px] font-semibold"
                      style={{
                        background: "rgba(239,68,68,0.12)",
                        color: "#ef4444",
                        border: "1px solid rgba(239,68,68,0.45)",
                      }}
                    >
                      {newProfileError}
                    </p>
                  )}

                  <div className="flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => setNewProfileOpen(false)}
                      className="btn-expressive h-8 px-3 text-xs"
                    >
                      Cancelar
                    </button>
                    <button
                      type="button"
                      disabled={newProfileBusy}
                      onClick={async () => {
                        const name = newProfileName.trim();
                        if (!name) {
                          setNewProfileError("Escribe un nombre para el perfil.");
                          return;
                        }
                        setNewProfileBusy(true);
                        setNewProfileError(null);
                        try {
                          const saved = await onSaveCustomFinishPreset({
                            name,
                            base_preset: newProfileBase,
                            overrides: { ...newProfileVals, intelligence_level: newProfileLevel },
                            allow_overwrite: false,
                          });
                          setCinemaFinishPreset(saved.preset_id);
                          setCinemaFinishOverrides(undefined);
                          setIntelligenceLevel(saved.intelligence_level ?? newProfileLevel);
                          setProfileNotice(`Perfil "${saved.name}" guardado y seleccionado.`);
                          setNewProfileOpen(false);
                          setNewProfileName("");
                        } catch (err) {
                          setNewProfileError(
                            err instanceof Error ? err.message : "No se pudo guardar el perfil."
                          );
                        } finally {
                          setNewProfileBusy(false);
                        }
                      }}
                      className="btn-gemini-shimmer h-8 px-4 text-xs"
                    >
                      {newProfileBusy ? "Guardando..." : "Guardar perfil"}
                    </button>
                  </div>
                </div>
              )}

              {customFinishPresets.length === 0 ? (
                <p
                  className="rounded-2xl px-3.5 py-2.5 text-[11px]"
                  style={{
                    background: "var(--glass-card-bg)",
                    border: "1px solid var(--border-subtle)",
                    color: "var(--text-secondary)",
                  }}
                >
                  Ajusta cualquier slider en el Laboratorio de Acabado Cine del Visor A/B y pulsa Guardar perfil para reutilizarlo aqui en 1 clic.
                </p>
              ) : (
                <div className="grid gap-2.5 sm:grid-cols-2">
                  {customFinishPresets.map((custom) => {
                    const active = cinemaFinishPreset === custom.preset_id;
                    const ov = custom.overrides || {};
                    const casVal = ov.cas_sharpness ?? custom.cas_sharpness;
                    const conVal = ov.filmic_contrast ?? custom.filmic_contrast;
                    const grnVal = ov.grain_strength_luma ?? custom.grain_strength_luma;
                    const dhVal = ov.dehaze_strength ?? custom.dehaze_strength;
                    const skVal = ov.skin_recovery ?? custom.skin_recovery;
                    const scVal = ov.depth_sculpt ?? custom.depth_sculpt;
                    return (
                      <div
                        key={custom.preset_id}
                        className={`rounded-2xl p-3.5 transition-all ${
                          active ? "glass-card-active" : "glass-card"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <button
                            type="button"
                            onClick={() => {
                              setCinemaFinishPreset(custom.preset_id);
                              setCinemaFinishOverrides(undefined);
                              const base = CINEMA_FINISH_PRESETS.find((profile) => profile.name === custom.base_preset);
                              setIntelligenceLevel(custom.intelligence_level ?? base?.intelligence_level ?? "off");
                            }}
                            className="min-w-0 flex-1 cursor-pointer text-left"
                          >
                            <div className="flex items-center gap-1.5">
                              <span
                                className="font-display truncate text-xs font-semibold"
                                style={{ color: "var(--text-strong)" }}
                              >
                                {custom.name}
                              </span>
                              <span
                                className="shrink-0 rounded-full px-1.5 py-0.5 font-mono-tabular text-[9px] font-semibold"
                                style={{
                                  background: "var(--accent-cyan-soft-bg)",
                                  color: "var(--accent-cyan)",
                                }}
                              >
                                PERSONALIZADO
                              </span>
                            </div>
                            <p
                              className="mt-1 truncate text-[10px]"
                              style={{ color: "var(--text-muted)" }}
                            >
                              Base: {custom.base_preset}
                            </p>
                            <div
                              className="mt-1.5 flex flex-wrap gap-2 font-mono-tabular text-[10px]"
                              style={{ color: "var(--text-secondary)" }}
                            >
                              {typeof casVal === "number" && <span>CAS {casVal.toFixed(2)}</span>}
                              {typeof conVal === "number" && <span>Ctr {conVal.toFixed(2)}x</span>}
                              {typeof grnVal === "number" && <span>Grano {grnVal.toFixed(3)}</span>}
                              {typeof dhVal === "number" && dhVal > 0 && <span>Dehaze {dhVal.toFixed(2)}</span>}
                              {typeof skVal === "number" && skVal > 0 && <span>Piel {skVal.toFixed(2)}</span>}
                              {typeof scVal === "number" && scVal > 0 && <span>3D {scVal.toFixed(2)}</span>}
                            </div>
                          </button>

                          <button
                            type="button"
                            disabled={deletingCustomId === custom.preset_id}
                            onClick={async () => {
                              setDeletingCustomId(custom.preset_id);
                              try {
                                await onDeleteCustomFinishPreset(custom.preset_id);
                              } catch (err) {
                                setEstError(err instanceof Error ? err.message : "No se pudo eliminar el perfil.");
                              } finally {
                                setDeletingCustomId(null);
                              }
                            }}
                            title="Eliminar perfil personalizado"
                            className="btn-expressive h-7 shrink-0 px-2 text-[10px]"
                          >
                            {deletingCustomId === custom.preset_id ? "..." : "Eliminar"}
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>

          {/* ADR-10 VSR Adaptive Routing Selector (2.5x Native vs Adaptive 2.0x/2.5x) */}
          <div className="glass-panel rounded-3xl p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2
                  className="font-display text-sm font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Enrutamiento VSR (ADR-10)
                </h2>
                <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                  Aceleracion Fase A+ en fronteras de corte real de camara con salida uniforme 1800x1200.
                </p>
              </div>
              <span className="gemini-gradient-badge">ADR-10 · BLACKWELL</span>
            </div>

            <div className="grid gap-2.5 sm:grid-cols-2">
              {VSR_ROUTING_OPTIONS.map((opt) => {
                const active = vsrRoutingMode === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setVsrRoutingMode(opt.value)}
                    className={`cursor-pointer rounded-2xl p-3.5 text-left transition-all ${
                      active ? "glass-card-active" : "glass-card"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span
                        className="font-display text-xs font-semibold leading-snug"
                        style={{ color: "var(--text-strong)" }}
                      >
                        {opt.label}
                      </span>
                      <span
                        className="shrink-0 rounded-full px-2 py-0.5 font-mono-tabular text-[9px] font-semibold"
                        style={{
                          background: active
                            ? "var(--accent-cyan-soft-bg)"
                            : "var(--glass-track-bg)",
                          color: active ? "var(--accent-cyan)" : "var(--text-muted)",
                        }}
                      >
                        {opt.badge}
                      </span>
                    </div>
                    <p
                      className="mt-1.5 text-[11px] leading-relaxed"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {opt.hint}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* ADR-10 Phase B & C: Cloud Arbitrage Backend + VAE Decoder Backend */}
          <div className="glass-panel rounded-3xl p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2
                  className="font-display text-sm font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Backend Cloud (ADR-10 Fase C) y VAE Decoder (Fase B)
                </h2>
                <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                  Modal para ejecutar lotes. Comparativa Nebius + Cloudflare R2 para archivos de más de 10 horas.
                </p>
              </div>
              <span className="gemini-gradient-badge">
                {(estimate?.cloud_comparison?.recommended_provider ?? "modal") === "modal"
                  ? "RECOMENDADO: MODAL"
                  : "COTIZACIÓN: NEBIUS + R2"}
              </span>
            </div>

            <div className="grid gap-2.5 sm:grid-cols-3">
              {CLOUD_PROVIDER_OPTIONS.map((opt) => {
                const active = cloudProvider === opt.value;
                const isRecommended =
                  (estimate?.cloud_comparison?.recommended_provider ?? "modal") === opt.value;
                const quote =
                  opt.value === "modal"
                    ? estimate?.cloud_comparison?.modal
                    : opt.value === "nebius_ondemand"
                    ? estimate?.cloud_comparison?.nebius_ondemand
                    : estimate?.cloud_comparison?.nebius_spot_capped;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setCloudProvider(opt.value)}
                    className={`cursor-pointer rounded-2xl p-3.5 text-left transition-all ${
                      active ? "glass-card-active" : "glass-card"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-1.5">
                      <span
                        className="font-display text-xs font-semibold leading-snug"
                        style={{ color: "var(--text-strong)" }}
                      >
                        {opt.label}
                      </span>
                      {isRecommended && (
                        <span
                          className="shrink-0 rounded-full px-1.5 py-0.5 font-mono-tabular text-[8px] font-semibold"
                          style={{
                            background: "var(--accent-cyan-soft-bg)",
                            color: "var(--accent-cyan)",
                          }}
                        >
                          OPT
                        </span>
                      )}
                    </div>
                    <div
                      className="mt-1 font-mono-tabular text-[10px] font-semibold"
                      style={{ color: active ? "var(--accent-cyan)" : "var(--accent-blue)" }}
                    >
                      {quote ? `$${quote.estimated_usd.toFixed(4)} USD` : opt.badge}
                    </div>
                    <p
                      className="mt-1 text-[10px] leading-relaxed"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {opt.hint}
                    </p>
                  </button>
                );
              })}
            </div>

            {estimate?.cloud_comparison && (
              <div
                className="mt-3 rounded-2xl px-3.5 py-2.5 text-[11px]"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                  color: "var(--text-secondary)",
                }}
              >
                {estimate.cloud_comparison.recommendation_reason}
              </div>
            )}

            {/* Multi-Cloud GPU Routing & CPU Offload Selectors (Opt-in, safe defaults) */}
            <div
              className="mt-4 grid gap-4 border-t pt-4 lg:grid-cols-2"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <div>
                <div className="mb-2 flex items-center justify-between gap-2">
                  <span
                    className="font-display text-xs font-semibold"
                    style={{ color: "var(--text-strong)" }}
                  >
                    Enrutamiento GPU
                  </span>
                  <span
                    className="font-mono-tabular text-[10px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {routingMode === "multicloud" ? "Router Multi-Cloud" : "Default Modal"}
                  </span>
                </div>
                <div className="grid gap-2">
                  {ROUTING_MODE_OPTIONS.map((opt) => {
                    const active = routingMode === opt.value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        onClick={() => setRoutingMode(opt.value)}
                        className={`cursor-pointer rounded-2xl p-3 text-left transition-all ${
                          active ? "glass-card-active" : "glass-card"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span
                            className="font-display text-xs font-semibold"
                            style={{ color: "var(--text-strong)" }}
                          >
                            {opt.label}
                          </span>
                          <span
                            className="font-mono-tabular text-[9px] font-semibold"
                            style={{ color: active ? "var(--accent-cyan)" : "var(--accent-blue)" }}
                          >
                            {opt.badge}
                          </span>
                        </div>
                        <p
                          className="mt-1 text-[10px] leading-relaxed"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {opt.hint}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <div className="mb-2 flex items-center justify-between gap-2">
                  <span
                    className="font-display text-xs font-semibold"
                    style={{ color: "var(--text-strong)" }}
                  >
                    Procesamiento CPU (Stage 1 / Stage 3 + Audio + QA)
                  </span>
                  <span
                    className="font-mono-tabular text-[10px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {cpuOffloadMode === "daytona" ? "Remoto Daytona" : "Local"}
                  </span>
                </div>
                <div className="grid gap-2">
                  {CPU_OFFLOAD_OPTIONS.map((opt) => {
                    const active = cpuOffloadMode === opt.value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        onClick={() => setCpuOffloadMode(opt.value)}
                        className={`cursor-pointer rounded-2xl p-3 text-left transition-all ${
                          active ? "glass-card-active" : "glass-card"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span
                            className="font-display text-xs font-semibold"
                            style={{ color: "var(--text-strong)" }}
                          >
                            {opt.label}
                          </span>
                          <span
                            className="font-mono-tabular text-[9px] font-semibold"
                            style={{ color: active ? "var(--accent-cyan)" : "var(--accent-blue)" }}
                          >
                            {opt.badge}
                          </span>
                        </div>
                        <p
                          className="mt-1 text-[10px] leading-relaxed"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {opt.hint}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <div
              className="mt-4 border-t pt-4"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span
                  className="font-display text-xs font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  VAE Decoder Backend (ADR-10 Fase B)
                </span>
                <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
                  Encoder fijo en Fase A compilada · Reversion instantanea
                </span>
              </div>
              <div className="grid gap-2.5 sm:grid-cols-2">
                {VAE_DECODER_BACKEND_OPTIONS.map((opt) => {
                  const active = vaeDecoderBackend === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => setVaeDecoderBackend(opt.value)}
                      className={`cursor-pointer rounded-2xl p-3 text-left transition-all ${
                        active ? "glass-card-active" : "glass-card"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <span
                          className="font-display text-xs font-semibold"
                          style={{ color: "var(--text-strong)" }}
                        >
                          {opt.label}
                        </span>
                        <span
                          className="shrink-0 rounded-full px-2 py-0.5 font-mono-tabular text-[9px] font-semibold"
                          style={{
                            background: active
                              ? "var(--accent-cyan-soft-bg)"
                              : "var(--glass-track-bg)",
                            color: active ? "var(--accent-cyan)" : "var(--text-muted)",
                          }}
                        >
                          {opt.badge}
                        </span>
                      </div>
                      <p
                        className="mt-1 text-[10px] leading-relaxed"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        {opt.hint}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* ADR-05 Concert Audio Profile Selector */}
          <div className="glass-panel rounded-3xl p-5">
            <div className="mb-2.5 flex items-center justify-between gap-2">
              <label
                className="font-display text-sm font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                Perfil de Audio (ADR-05)
              </label>
              <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                48 kHz f32 · MKV FLAC 24-bit + MP4 AAC 320k
              </span>
            </div>

            <div className="segmented-track grid w-full grid-cols-1 gap-1 sm:grid-cols-3">
              {AUDIO_PROFILE_OPTIONS.map((opt) => {
                const active = audioProfile === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setAudioProfile(opt.value)}
                    className={`segmented-item flex flex-col items-center px-2 py-2 text-center ${
                      active ? "segmented-item-active" : ""
                    }`}
                  >
                    <span className="font-display text-xs font-semibold">{opt.label}</span>
                    <span
                      className="mt-0.5 font-mono-tabular text-[10px]"
                      style={{
                        color: active ? "var(--accent-cyan)" : "var(--text-muted)",
                      }}
                    >
                      {opt.hint}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Temporal Policy & RIFE Switch */}
          <div className="glass-panel rounded-3xl p-5">
            <div className="space-y-5">
              <div>
                <div className="mb-2.5 flex items-center justify-between">
                  <label
                    className="font-display text-sm font-semibold"
                    style={{ color: "var(--text-strong)" }}
                  >
                    Politica Temporal
                  </label>
                  <span className="font-mono-tabular text-[11px]" style={{ color: "var(--text-muted)" }}>
                    CFR racional exacto
                  </span>
                </div>

                <div className="segmented-track grid w-full grid-cols-3">
                  {TEMPORAL_OPTIONS.map((opt) => {
                    const active = temporalPolicy === opt.value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        disabled={isCanary}
                        onClick={() => setTemporalPolicy(opt.value)}
                        className={`segmented-item flex flex-col items-center py-2 ${
                          active ? "segmented-item-active" : ""
                        }`}
                      >
                        <span className="font-display text-xs font-semibold">{opt.label}</span>
                        <span
                          className="font-mono-tabular text-[10px]"
                          style={{
                            color: active ? "var(--accent-cyan)" : "var(--text-muted)",
                          }}
                        >
                          {opt.hint}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* RIFE 36x20 Switch */}
              <div
                className="flex items-center justify-between gap-4 rounded-2xl p-3.5"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div>
                  <div
                    className="font-display text-xs font-semibold"
                    style={{ color: "var(--text-strong)" }}
                  >
                    Interpolacion RIFE v4.25 (59.94 fps)
                  </div>
                  <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                    Interpolación con detector anti-flash. El monitor muestra el motor utilizado.
                  </p>
                </div>

                <button
                  type="button"
                  role="switch"
                  aria-checked={enableRife}
                  disabled={temporalPolicy === "59.94p_hero_2x"}
                  data-checked={enableRife ? "true" : "false"}
                  onClick={() => setEnableRife((prev) => !prev)}
                  className="studio-switch"
                >
                  <span className="studio-switch-thumb" />
                </button>
              </div>
            </div>
          </div>

          {/* CSS Grid Accordion (0fr -> 1fr): Advanced & Safety Parameters */}
          <div className="glass-panel rounded-3xl">
            <button
              type="button"
              onClick={() => setAdvancedOpen((prev) => !prev)}
              aria-expanded={advancedOpen}
              className="flex w-full cursor-pointer items-center justify-between px-5 py-4 text-left"
            >
              <div>
                <div
                  className="font-display text-sm font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Parametros avanzados y seguridad
                </div>
                <p className="mt-0.5 text-xs" style={{ color: "var(--text-muted)" }}>
                  Nombre de lote, tope presupuestario USD y despacho Modal Function.spawn().
                </p>
              </div>

              <span
                className="flex h-8 w-8 items-center justify-center rounded-xl transition-transform duration-300"
                style={{
                  background: "var(--glass-track-bg)",
                  color: "var(--text-secondary)",
                  transform: advancedOpen ? "rotate(180deg)" : "rotate(0deg)",
                }}
              >
                <svg
                  viewBox="0 0 24 24"
                  className="h-4 w-4"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <polyline points="6 9 12 15 18 9" />
                </svg>
              </span>
            </button>

            <div className="accordion-grid" data-open={advancedOpen ? "true" : "false"}>
              <div className="accordion-inner">
                <div
                  className="space-y-4 border-t px-5 py-4"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  <div className="grid gap-4 sm:grid-cols-2">
                    <div>
                      <label
                        className="mb-1.5 block text-[11px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        Nombre del lote
                      </label>
                      <input
                        type="text"
                        value={batchName}
                        onChange={(e) => setBatchName(e.target.value)}
                        className="studio-input text-xs"
                      />
                    </div>

                    <div>
                      <label
                        className="mb-1.5 block text-[11px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        Tope del lote (max_usd_cap)
                      </label>
                      <input
                        type="number"
                        step="0.10"
                        min="0.05"
                        value={maxUsdCap}
                        onChange={(e) => setMaxUsdCap(Number(e.target.value) || 0.05)}
                        className="studio-input font-mono-tabular text-xs"
                      />
                    </div>
                  </div>

                  <div>
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <label
                        className="text-[11px] font-medium"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        Aceleracion Causal 3D VAE (VAE_ACCEL_MODE)
                      </label>
                      <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
                        Mega-Cache + Grafos CUDA INIT/ACTIVE
                      </span>
                    </div>
                    <div className="segmented-track grid w-full grid-cols-1 gap-1 sm:grid-cols-3">
                      {VAE_ACCEL_OPTIONS.map((opt) => {
                        const active = vaeAccelMode === opt.value;
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            onClick={() => setVaeAccelMode(opt.value)}
                            className={`segmented-item flex flex-col items-center px-2 py-1.5 text-center ${
                              active ? "segmented-item-active" : ""
                            }`}
                          >
                            <span className="font-mono-tabular text-[11px] font-semibold">{opt.label}</span>
                            <span
                              className="mt-0.5 text-[9px]"
                              style={{ color: active ? "var(--accent-cyan)" : "var(--text-muted)" }}
                            >
                              {opt.hint}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div
                    className="flex items-center justify-between gap-4 rounded-2xl p-3.5"
                    style={{
                      background: "var(--glass-card-bg)",
                      border: "1px solid var(--border-subtle)",
                    }}
                  >
                    <div>
                      <div
                        className="font-display text-xs font-semibold"
                        style={{ color: "var(--text-strong)" }}
                      >
                        Despachar en Modal Cloud (Function.spawn)
                      </div>
                      <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
                        Sube el video real al Volume v2 y ejecuta en RTX-PRO-6000 persistiendo modal_call_id.
                      </p>
                    </div>

                    <button
                      type="button"
                      role="switch"
                      aria-checked={dispatchCloud}
                      data-checked={dispatchCloud ? "true" : "false"}
                      onClick={() => setDispatchCloud((prev) => !prev)}
                      className="studio-switch"
                    >
                      <span className="studio-switch-thumb" />
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right Column (5/12): Sticky Compact FinOps Projection + Batch Queue with History Controls */}
        <div className="exec-stagger-3 space-y-4 lg:sticky lg:top-2 lg:col-span-5">
          <div className="glass-panel rounded-3xl">
            <div className="top-accent-bar" />
            <div className="space-y-3.5 p-5">
              <div className="flex items-center justify-between">
                <span
                  className="font-display text-xs font-semibold uppercase tracking-wider"
                  style={{ color: "var(--accent-blue)" }}
                >
                  Proyeccion FinOps
                </span>
                <span
                  className="rounded-full px-2.5 py-0.5 font-mono-tabular text-[10px]"
                  style={{
                    background: "var(--accent-soft-bg)",
                    color: "var(--accent-blue)",
                  }}
                >
                  {isCanary ? "Canario 129f" : `${selectedAssetIds.length} canciones`}
                </span>
              </div>

              <div
                className="space-y-1.5 rounded-2xl p-3 text-xs"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span style={{ color: "var(--text-secondary)" }}>Acabado Cine (ADR-08)</span>
                  <span
                    className="truncate text-right font-mono-tabular font-semibold"
                    style={{ color: "var(--accent-cyan)" }}
                    title={finishLabel}
                  >
                    {finishLabel}
                  </span>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <span style={{ color: "var(--text-secondary)" }}>Nivel Inteligencia (ADR-09)</span>
                  <span
                    className="truncate text-right font-mono-tabular font-semibold"
                    style={{ color: "var(--accent-cyan)" }}
                  >
                    {INTELLIGENCE_LEVEL_LABELS[intelligenceLevel]}
                  </span>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <span style={{ color: "var(--text-secondary)" }}>Interpolacion RIFE v4.25</span>
                  <span
                    className="truncate text-right font-mono-tabular font-semibold"
                    style={{
                      color: enableRife ? "var(--accent-cyan)" : "var(--text-muted)",
                    }}
                  >
                    {enableRife ? "Activa · 2× FPS del origen" : "Desactivada"}
                  </span>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <span style={{ color: "var(--text-secondary)" }}>Enrutamiento VSR (ADR-10)</span>
                  <span
                    className="truncate text-right font-mono-tabular font-semibold"
                    style={{
                      color:
                        vsrRoutingMode === "adaptive_2x_2_5x"
                          ? "var(--accent-cyan)"
                          : "var(--text-strong)",
                    }}
                  >
                    {vsrRoutingMode === "adaptive_2x_2_5x"
                      ? `Adaptativo 2.0x/2.5x (-${estimate?.routing_savings_pct ?? 27}% GPU)`
                      : "2.5x Nativo (1800x1200)"}
                  </span>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <span style={{ color: "var(--text-secondary)" }}>Backend Cloud / Decoder</span>
                  <span
                    className="truncate text-right font-mono-tabular font-semibold"
                    style={{ color: "var(--accent-cyan)" }}
                  >
                    {cloudProvider === "modal"
                      ? "Modal"
                      : cloudProvider === "nebius_ondemand"
                      ? "Nebius $1.80/h + R2"
                      : "Nebius Spot <=$1.35/h + R2"}{" "}
                    · {vaeDecoderBackend === "tensorrt_fp16" ? "TRT 10.15.1.29 (Experimental)" : "Compiled (Fase A)"}
                  </span>
                </div>
              </div>

              {estError && (
                <div
                  className="selectable-text rounded-2xl p-3 text-xs"
                  style={{
                    background: "var(--accent-indigo-soft-bg)",
                    border: "1px solid var(--border-accent)",
                    color: "var(--text-strong)",
                  }}
                >
                  {estError}
                </div>
              )}

              {!estimate && !estError ? (
                <div className="py-4 text-center">
                  <p
                    className="font-display font-mono-tabular text-3xl font-bold tracking-tight"
                    style={{ color: "var(--text-muted)" }}
                  >
                    $0.0000
                  </p>
                  <p className="mt-1.5 text-xs" style={{ color: "var(--text-secondary)" }}>
                    Selecciona al menos una cancion en Biblioteca o elige Canario 129f para proyectar USD y ETA.
                  </p>
                </div>
              ) : estimate ? (
                <>
                  {/* Hero Cost Readout */}
                  <div>
                    <div className="flex items-baseline gap-2">
                      <span
                        className="font-display font-mono-tabular text-3xl font-extrabold tracking-tight"
                        style={{ color: "var(--text-strong)" }}
                      >
                        ${estimate.estimate.estimated_usd.toFixed(4)}
                      </span>
                      <span
                        className="font-mono-tabular text-xs font-medium"
                        style={{ color: "var(--text-muted)" }}
                      >
                        USD est.
                      </span>
                    </div>
                    <p
                      className="mt-0.5 font-mono-tabular text-[11px]"
                      style={{ color: "var(--accent-cyan)" }}
                    >
                      Guarda 1.15x: ${estimate.estimate.buffered_usd.toFixed(4)} USD · Tope $
                      {estimate.max_usd_cap.toFixed(2)}
                    </p>
                  </div>

                  {/* Clean Breakdown Grid */}
                  <div className="grid grid-cols-2 gap-2">
                    {[
                      {
                        label: "Canciones",
                        val: String(estimate.estimate.song_count),
                      },
                      {
                        label: "Segmentos 600f",
                        val: String(totalSegments),
                      },
                      {
                        label: "ETA estimada",
                        val: `${Math.round(estimate.eta_seconds)} s`,
                      },
                      {
                        label: "Volumen v2",
                        val: `${estimate.estimate.projected_volume_gib.toFixed(1)} GiB`,
                      },
                    ].map((stat) => (
                      <div key={stat.label} className="glass-card rounded-xl px-3 py-2">
                        <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                          {stat.label}
                        </div>
                        <div
                          className="mt-0.5 font-mono-tabular text-sm font-semibold"
                          style={{ color: "var(--text-strong)" }}
                        >
                          {stat.val}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div
                    className="space-y-1.5 border-t pt-3 font-mono-tabular text-xs"
                    style={{ borderColor: "var(--border-subtle)" }}
                  >
                    <div className="flex justify-between">
                      <span style={{ color: "var(--text-secondary)" }}>Stage 1 + Stage 2 GPU</span>
                      <span style={{ color: "var(--text-strong)" }}>
                        $
                        {(
                          estimate.estimate.stage1_usd +
                          estimate.estimate.stage2_gpu_usd +
                          estimate.estimate.stage2_cpu_ram_usd +
                          (estimate.estimate.boot_overhead_usd ?? 0)
                        ).toFixed(4)}
                      </span>
                    </div>
                    {(estimate.estimate.boot_amortization_savings_usd ?? 0) > 0.0001 && (
                      <div className="flex justify-between">
                        <span style={{ color: "var(--accent-cyan)" }}>
                          Ahorro amortizacion lote ({estimate.estimate.song_count} pistas)
                        </span>
                        <span className="font-semibold" style={{ color: "var(--accent-cyan)" }}>
                          -${(estimate.estimate.boot_amortization_savings_usd ?? 0).toFixed(4)}
                        </span>
                      </div>
                    )}
                    <div className="flex justify-between">
                      <span style={{ color: "var(--text-secondary)" }}>RIFE VFI + Hot RTX Seal</span>
                      <span style={{ color: "var(--text-strong)" }}>
                        ${(estimate.estimate.vfi_usd + estimate.estimate.seal_usd).toFixed(4)}
                      </span>
                    </div>
                  </div>

                  {estimate.provider_breakdown &&
                    Object.keys(estimate.provider_breakdown).length > 0 && (
                      <div
                        className="space-y-2 border-t pt-3 text-xs"
                        style={{ borderColor: "var(--border-subtle)" }}
                      >
                        <div className="flex items-center justify-between">
                          <span
                            className="font-display text-[11px] font-semibold"
                            style={{ color: "var(--text-strong)" }}
                          >
                            Desglose Multi-Cloud
                          </span>
                          <span
                            className="font-mono-tabular text-[10px]"
                            style={{ color: "var(--text-muted)" }}
                          >
                            {routingMode === "multicloud" ? "Router activo" : "CPU offload"}
                          </span>
                        </div>
                        <div className="space-y-1.5">
                          {Object.entries(estimate.provider_breakdown).map(
                            ([pid, entry]) => {
                              const meta = BREAKDOWN_PROVIDER_LABELS[pid] ?? {
                                label: pid,
                                tag: pid.slice(0, 3).toUpperCase(),
                              };
                              const segInfo =
                                typeof entry.segments === "number"
                                  ? `${entry.segments} seg`
                                  : entry.disk_gib
                                  ? `${entry.disk_gib} GiB · CPU`
                                  : "CPU";
                              return (
                                <div
                                  key={pid}
                                  className="glass-card rounded-xl px-2.5 py-2"
                                >
                                  <div className="flex items-center justify-between gap-2 font-mono-tabular text-[11px]">
                                    <div className="flex items-center gap-1.5">
                                      <span
                                        className="rounded px-1 py-0.5 text-[9px] font-bold"
                                        style={{
                                          background: "var(--accent-soft-bg)",
                                          color: "var(--accent-blue)",
                                        }}
                                      >
                                        [{meta.tag}]
                                      </span>
                                      <span style={{ color: "var(--text-strong)" }}>
                                        {meta.label}
                                      </span>
                                    </div>
                                    <div className="flex items-center gap-2">
                                      <span style={{ color: "var(--text-muted)" }}>
                                        {segInfo}
                                      </span>
                                      <span
                                        className="font-semibold"
                                        style={{ color: "var(--accent-cyan)" }}
                                      >
                                        ${Number(entry.estimated_usd ?? 0).toFixed(4)}
                                      </span>
                                    </div>
                                  </div>
                                  {Array.isArray(entry.alerts) &&
                                    entry.alerts.length > 0 && (
                                      <div
                                        className="mt-1 text-[10px] leading-snug"
                                        style={{ color: "var(--accent-indigo)" }}
                                      >
                                        {entry.alerts.join(" · ")}
                                      </div>
                                    )}
                                </div>
                              );
                            }
                          )}
                        </div>
                      </div>
                    )}

                  {!estimate.allowed && (
                    <div
                      className="rounded-2xl p-3 text-xs"
                      style={{
                        background: "var(--accent-indigo-soft-bg)",
                        border: "1px solid var(--border-accent)",
                        color: "var(--text-strong)",
                      }}
                    >
                      {estimate.reasons.join(" ")}
                    </div>
                  )}
                </>
              ) : null}

              {launchError && (
                <div
                  className="lock-shake rounded-2xl p-3 text-xs"
                  style={{
                    background: "var(--accent-indigo-soft-bg)",
                    border: "1px solid var(--border-accent)",
                    color: "var(--text-strong)",
                  }}
                >
                  {launchError}
                </div>
              )}

              <button
                type="button"
                disabled={
                  launching ||
                  killSwitchFrozen ||
                  canaryStartInvalid ||
                  (!isCanary && selectedAssetIds.length === 0)
                }
                onClick={() => submitBatch(false)}
                className="btn-gemini-shimmer h-12 w-full text-sm"
              >
                {killSwitchFrozen
                  ? "Cola congelada por Parada Cloud"
                  : launching
                  ? "Validando y preparando lote..."
                  : isCanary
                  ? "Iniciar Canario 129f"
                  : "Iniciar Masterizacion"}
              </button>

              <button
                type="button"
                disabled={audioRemuxBusy || launching || selectedAssetIds.length === 0}
                onClick={async () => {
                  setAudioRemuxBusy(true);
                  setLaunchError(null);
                  try {
                    await onAudioOnlyRemux({
                      asset_ids: selectedAssetIds,
                      audio_profile: audioProfile,
                      name: `${batchName} · Audio+Remux`,
                    });
                  } catch (err) {
                    setLaunchError(
                      err instanceof Error
                        ? err.message
                        : "Error ejecutando Solo Audio + Remux."
                    );
                  } finally {
                    setAudioRemuxBusy(false);
                  }
                }}
                className="btn-expressive h-10 w-full text-xs font-semibold"
                title="Procesa audio (ADR-05), genera .mkv FLAC 24-bit + .mp4 AAC 320k y certifica sincronia GCC-PHAT localmente sin gastar GPU Modal"
              >
                {audioRemuxBusy
                  ? "Masterizando audio y verificando GCC-PHAT..."
                  : "Solo Audio + Remux ($0.00)"}
              </button>
            </div>
          </div>

          {/* Right Column Lower Card: Batch Queue & History Cleanup */}
          <div className="glass-panel rounded-3xl p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2
                  className="font-display text-sm font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Cola de Lotes ({batches.length})
                </h2>
                <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                  Elimina lotes finalizados o fallidos sin borrar videos originales.
                </p>
              </div>

              {batches.some(
                (b) => !["running", "queued", "resuming"].includes(b.status.toLowerCase())
              ) && (
                !confirmClearHistory ? (
                  <button
                    type="button"
                    onClick={() => setConfirmClearHistory(true)}
                    className="btn-expressive h-8 px-2.5 text-[11px]"
                  >
                    Limpiar historial de cola
                  </button>
                ) : (
                  <div
                    className="inline-flex items-center gap-1.5 rounded-xl px-2 py-1"
                    style={{
                      background: "var(--accent-indigo-soft-bg)",
                      border: "1px solid var(--border-accent)",
                    }}
                  >
                    <span className="text-[10px] font-medium" style={{ color: "var(--text-strong)" }}>
                      Purgar inactivos?
                    </span>
                    <button
                      type="button"
                      onClick={async () => {
                        setConfirmClearHistory(false);
                        await onClearBatchHistory();
                      }}
                      className="btn-gemini-shimmer h-6 px-2.5 text-[10px]"
                    >
                      Si
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmClearHistory(false)}
                      className="btn-expressive h-6 px-2 text-[10px]"
                    >
                      No
                    </button>
                  </div>
                )
              )}
            </div>

            {batches.length === 0 ? (
              <div
                className="rounded-2xl p-4 text-center text-xs"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                  color: "var(--text-muted)",
                }}
              >
                Sin lotes en cola ni historial todavia.
              </div>
            ) : (
              <div className="max-h-[260px] space-y-2 overflow-y-auto pr-1">
                {batches.slice(0, 12).map((b) => {
                  const isActive = ["running", "queued", "resuming"].includes(
                    b.status.toLowerCase()
                  );
                  return (
                    <div
                      key={b.id}
                      className="glass-card space-y-2 rounded-2xl px-3 py-2.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-2">
                            <span
                              className="truncate font-display text-xs font-semibold"
                              style={{ color: "var(--text-strong)" }}
                            >
                              {b.name}
                            </span>
                            <span
                              className="shrink-0 rounded-full px-2 py-0.5 font-mono-tabular text-[9px] font-semibold uppercase"
                              style={{
                                background: isActive
                                  ? "var(--accent-cyan-soft-bg)"
                                  : "var(--glass-track-bg)",
                                color: isActive ? "var(--accent-cyan)" : "var(--text-secondary)",
                              }}
                            >
                              {b.status}
                            </span>
                          </div>
                          <div
                            className="mt-0.5 truncate font-mono-tabular text-[10px]"
                            style={{ color: "var(--text-muted)" }}
                          >
                            {b.id} · ${b.actual_usd.toFixed(4)} USD · {b.songs.length} pista(s)
                          </div>
                        </div>
                        <button
                          type="button"
                          disabled={deletingBatchId === b.id}
                          title="Cancelar y eliminar lote de la cola SQLite (videos intactos en disco)"
                          onClick={() =>
                            setConfirmDeleteBatchId((prev) => (prev === b.id ? null : b.id))
                          }
                          className="btn-expressive h-7 shrink-0 px-2.5 text-[10px]"
                        >
                          {deletingBatchId === b.id
                            ? "..."
                            : isActive
                            ? "Cancelar y eliminar"
                            : "Quitar / Cancelar"}
                        </button>
                      </div>

                      {confirmDeleteBatchId === b.id && (
                        <div
                          className="flex flex-wrap items-center justify-between gap-2 rounded-xl px-2.5 py-1.5"
                          style={{
                            background: "var(--accent-indigo-soft-bg)",
                            border: "1px solid var(--border-accent)",
                          }}
                        >
                          <span
                            className="text-[10px] font-medium"
                            style={{ color: "var(--text-strong)" }}
                          >
                            ¿Eliminar este lote de la cola?
                          </span>
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              disabled={deletingBatchId === b.id}
                              onClick={async () => {
                                setDeletingBatchId(b.id);
                                try {
                                  await onDeleteBatch(b.id, true);
                                } finally {
                                  setDeletingBatchId(null);
                                  setConfirmDeleteBatchId(null);
                                }
                              }}
                              className="btn-gemini-shimmer h-6 px-2.5 text-[10px]"
                            >
                              Si
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteBatchId(null)}
                              className="btn-expressive h-6 px-2 text-[10px]"
                            >
                              No
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Mandatory 409 Conflict Budget Override Modal */}
      {overrideModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          style={{ background: "var(--modal-scrim)", backdropFilter: "blur(10px)" }}
        >
          <div className="glass-panel lock-shake w-full max-w-md rounded-3xl">
            <div className="top-accent-bar-modal" />
            <div className="p-6">
              <div className="flex items-center justify-between gap-2">
                <h3
                  className="font-display text-base font-bold"
                  style={{ color: "var(--text-strong)" }}
                >
                  Confirmacion Presupuestaria
                </h3>
                <span className="gemini-gradient-badge">409 GUARD</span>
              </div>

              <div className="mt-4 space-y-2 text-xs">
                {overrideModal.reasons.map((r, i) => (
                  <p
                    key={i}
                    className="rounded-2xl p-3"
                    style={{
                      background: "var(--glass-card-active-bg)",
                      border: "1px solid var(--glass-card-active-border)",
                      color: "var(--text-primary)",
                    }}
                  >
                    {r}
                  </p>
                ))}
              </div>

              <div className="mt-5 flex justify-end gap-2.5">
                <button
                  type="button"
                  onClick={() => setOverrideModal(null)}
                  className="btn-expressive h-10 px-4 text-xs"
                >
                  Cancelar
                </button>
                {overrideModal.requiresAck && (
                  <button
                    type="button"
                    disabled={launching}
                    onClick={() => submitBatch(true)}
                    className="btn-gemini-shimmer h-10 px-4 text-xs"
                  >
                    Confirmar Override
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
