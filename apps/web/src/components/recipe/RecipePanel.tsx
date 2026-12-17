import { useEffect, useState } from "react";
import { ApiError } from "../../lib/api";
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
} from "../../types/studio";
import { GlassCard } from "../ui/GlassCard";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";
import { BatchQueueList } from "./BatchQueueList";
import {
  BREAKDOWN_PROVIDER_LABELS,
  BudgetConfirmModal,
} from "./BudgetConfirmModal";
import {
  CinemaFinishPicker,
  INTELLIGENCE_LEVEL_LABELS,
} from "./CinemaFinishPicker";
import { CloudRoutingDrawer } from "./CloudRoutingDrawer";
import {
  parseTimecodeToSeconds,
  RecipeCoreSection,
} from "./RecipeCoreSection";

export interface RecipePanelProps {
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

const LAST_MASTERING_CONFIG_STORAGE_KEY = "crs.mastering.last_config.v1";

function loadStoredMasteringConfig(): Partial<MasteringConfigValues> {
  try {
    const raw = window.localStorage.getItem(LAST_MASTERING_CONFIG_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object"
      ? (parsed as Partial<MasteringConfigValues>)
      : {};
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
  const [initialStored] = useState<Partial<MasteringConfigValues>>(() =>
    loadStoredMasteringConfig()
  );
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

  // Saved configs bar state
  const [saveConfigOpen, setSaveConfigOpen] = useState(false);
  const [saveConfigName, setSaveConfigName] = useState("");
  const [saveConfigBusy, setSaveConfigBusy] = useState(false);
  const [saveConfigError, setSaveConfigError] = useState<string | null>(null);
  const [configNotice, setConfigNotice] = useState<string | null>(null);
  const [deletingConfigId, setDeletingConfigId] = useState<string | null>(null);

  // Recipe parameters (clean fallbacks for older saved presets)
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
  const [routingMode, setRoutingMode] = useState<RoutingMode>(() =>
    initialStored.routing_mode === "multicloud" ? "multicloud" : "modal_only"
  );
  const [cpuOffloadMode, setCpuOffloadMode] = useState<CpuOffloadMode>(() =>
    initialStored.cpu_offload_mode === "daytona" ? "daytona" : "local"
  );
  const [vaeDecoderBackend, setVaeDecoderBackend] = useState<VaeDecoderBackend>(
    () => initialStored.vae_decoder_backend || "compiled_graph"
  );
  const [audioProfile, setAudioProfile] = useState<AudioProfile>(
    () => initialStored.audio_profile || "purista"
  );
  const [audioRemuxBusy, setAudioRemuxBusy] = useState(false);
  const [rifeRequested, setEnableRife] = useState(() =>
    Boolean(initialStored.enable_rife_vfi)
  );
  const enableRife = rifeRequested && temporalPolicy !== "59.94p_hero_2x";
  const [maxUsdCap, setMaxUsdCap] = useState(() =>
    typeof initialStored.max_usd_cap === "number" && initialStored.max_usd_cap > 0
      ? initialStored.max_usd_cap
      : 10.0
  );
  const [dispatchCloud, setDispatchCloud] = useState(() =>
    Boolean(initialStored.dispatch_cloud)
  );
  const [canaryStartInput, setCanaryStartInput] = useState("00:00");
  const [canaryStartSec, setCanaryStartSec] = useState(0);

  // Estimation & Launch state
  const [estimate, setEstimate] = useState<BatchEstimateResponse | null>(null);
  const [estError, setEstError] = useState<string | null>(null);
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);
  const [overrideModal, setOverrideModal] = useState<{
    reasons: string[];
    requiresAck: boolean;
  } | null>(null);

  useEffect(() => {
    const exists =
      CINEMA_FINISH_PRESETS.some((p) => p.name === cinemaFinishPreset) ||
      customFinishPresets.some((p) => p.preset_id === cinemaFinishPreset);
    if (!exists) {
      setCinemaFinishPreset("Micro-Detalle CAS + Cine");
      setCinemaFinishOverrides(undefined);
    }
  }, [cinemaFinishPreset, customFinishPresets]);

  // Auto-persist last used Mastering configuration to localStorage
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
      window.localStorage.setItem(
        LAST_MASTERING_CONFIG_STORAGE_KEY,
        JSON.stringify(snapshot)
      );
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
    setCinemaFinishPreset(
      finishValid ? cfg.cinema_finish_preset : "Micro-Detalle CAS + Cine"
    );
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
    if (typeof cfg.max_usd_cap === "number" && cfg.max_usd_cap > 0) {
      setMaxUsdCap(cfg.max_usd_cap);
    }
    if (cfg.batch_name) setBatchName(cfg.batch_name);
    setDispatchCloud(Boolean(cfg.dispatch_cloud));
    setSaveConfigError(null);
    setConfigNotice(
      finishValid
        ? `Configuración "${entry.name}" aplicada.`
        : `Configuración "${entry.name}" aplicada (perfil cine borrado → Micro-Detalle CAS + Cine).`
    );
  };

  const finishLabel =
    customFinishPresets.find((p) => p.preset_id === cinemaFinishPreset)?.name ??
    cinemaFinishPreset;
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
        setEstError(err instanceof Error ? err.message : "Error en precálculo FinOps");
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
        setLaunchError(
          err instanceof Error ? err.message : "No se pudo iniciar la masterización"
        );
      }
    } finally {
      setLaunching(false);
    }
  };

  const handleRunAudioOnlyRemux = async () => {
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
        err instanceof Error ? err.message : "Error ejecutando Solo Audio + Remux."
      );
    } finally {
      setAudioRemuxBusy(false);
    }
  };

  const launchDisabled =
    launching ||
    killSwitchFrozen ||
    canaryStartInvalid ||
    (!isCanary && selectedAssetIds.length === 0);

  return (
    <div className="section-enter space-y-4 pb-4">
      {/* Header */}
      <div className="exec-stagger-1 flex flex-wrap items-end justify-between gap-3 px-1">
        <div>
          <h1
            className="font-display text-xl font-bold tracking-tight"
            style={{ color: "var(--text-strong)" }}
          >
            Receta de Masterización
          </h1>
          <p className="mt-1 text-xs" style={{ color: "var(--text-secondary)" }}>
            Configura SeedVR2 10-bit Oklab, enrutamiento GPU/CPU y proyección FinOps antes de despachar.
          </p>
        </div>

        <StudioButton variant="secondary" size="md" onClick={onGoToLibrary}>
          {selectedAssetIds.length > 0
            ? `${selectedAssetIds.length} seleccionados · Cambiar`
            : "Elegir canciones en Biblioteca"}
        </StudioButton>
      </div>

      {/* Saved Mastering Configurations Bar */}
      <GlassCard variant="panel" padding="md" className="exec-stagger-1">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className="font-display text-xs font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              Configuraciones Guardadas
            </span>
            <span
              className="font-mono-tabular text-[10px]"
              style={{ color: "var(--text-muted)" }}
            >
              Memoria automática activa · {masteringConfigs.length} guardadas
            </span>
          </div>

          <StudioButton
            variant="primary"
            size="xs"
            onClick={() => {
              setSaveConfigOpen((prev) => !prev);
              setSaveConfigError(null);
              setConfigNotice(null);
            }}
          >
            {saveConfigOpen ? "Cerrar" : "Guardar config actual"}
          </StudioButton>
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
                      setConfigNotice(`Configuración "${entry.name}" eliminada.`);
                    } catch (err) {
                      setSaveConfigError(
                        err instanceof Error
                          ? err.message
                          : "No se pudo eliminar la configuración."
                      );
                    } finally {
                      setDeletingConfigId(null);
                    }
                  }}
                  className="ml-0.5 cursor-pointer px-1 font-mono-tabular text-[10px]"
                  style={{ color: "var(--text-muted)" }}
                  title="Eliminar configuración guardada"
                  aria-label={`Eliminar configuración ${entry.name}`}
                >
                  {deletingConfigId === entry.config_id ? "..." : "×"}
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
              placeholder="Ej. Producción Soda 60p"
              onChange={(e) => setSaveConfigName(e.target.value)}
              className="studio-input max-w-xs flex-1 text-xs"
            />
            <StudioButton
              variant="primary"
              size="sm"
              disabled={saveConfigBusy}
              onClick={async () => {
                const clean = saveConfigName.trim();
                if (!clean) {
                  setSaveConfigError("Escribe un nombre para guardar la configuración.");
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
                  setConfigNotice(`Configuración "${saved.name}" guardada.`);
                  setSaveConfigName("");
                  setSaveConfigOpen(false);
                } catch (err) {
                  setSaveConfigError(
                    err instanceof Error
                      ? err.message
                      : "No se pudo guardar la configuración."
                  );
                } finally {
                  setSaveConfigBusy(false);
                }
              }}
            >
              {saveConfigBusy ? "Guardando..." : "Guardar"}
            </StudioButton>
            <StudioButton
              variant="secondary"
              size="sm"
              onClick={() => {
                setSaveConfigOpen(false);
                setSaveConfigError(null);
              }}
            >
              Cancelar
            </StudioButton>
          </div>
        )}

        {saveConfigError && (
          <p
            role="alert"
            className="mt-2 rounded-xl px-3 py-1.5 text-[11px] font-semibold"
            style={{
              background: "var(--inverse-bg)",
              color: "var(--inverse-fg)",
              border: "1px solid var(--inverse-border)",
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
      </GlassCard>

      {/* Main 2-Column Layout (7 / 5) */}
      <div className="grid items-start gap-4 lg:grid-cols-12">
        {/* Left Column (7/12): Daily Core, Cinema Finish, Collapsible Technical Drawer */}
        <div className="exec-stagger-2 space-y-4 lg:col-span-7">
          <RecipeCoreSection
            presets={presets}
            presetId={presetId}
            onChangePresetId={setPresetId}
            isCanary={isCanary}
            primaryCanaryAsset={primaryCanaryAsset}
            canaryStartInput={canaryStartInput}
            parsedCanarySec={parsedCanarySec}
            canaryStartInvalid={canaryStartInvalid}
            onChangeCanaryStart={(raw, parsedSec) => {
              setCanaryStartInput(raw);
              if (parsedSec !== null) setCanaryStartSec(parsedSec);
            }}
            audioProfile={audioProfile}
            onChangeAudioProfile={setAudioProfile}
            temporalPolicy={temporalPolicy}
            onChangeTemporalPolicy={setTemporalPolicy}
            enableRife={enableRife}
            onToggleRife={() => setEnableRife((prev) => !prev)}
            routingMode={routingMode}
            onChangeRoutingMode={setRoutingMode}
            cpuOffloadMode={cpuOffloadMode}
            onChangeCpuOffloadMode={setCpuOffloadMode}
          />

          <CinemaFinishPicker
            cinemaFinishPreset={cinemaFinishPreset}
            intelligenceLevel={intelligenceLevel}
            customFinishPresets={customFinishPresets}
            onSelectFactoryPreset={(name, level) => {
              setCinemaFinishPreset(name);
              setCinemaFinishOverrides(undefined);
              setIntelligenceLevel(level);
            }}
            onSelectCustomPreset={(custom) => {
              setCinemaFinishPreset(custom.preset_id);
              setCinemaFinishOverrides(undefined);
              const base = CINEMA_FINISH_PRESETS.find(
                (p) => p.name === custom.base_preset
              );
              setIntelligenceLevel(
                custom.intelligence_level ?? base?.intelligence_level ?? "off"
              );
            }}
            onChangeIntelligenceLevel={setIntelligenceLevel}
            onSaveCustomFinishPreset={onSaveCustomFinishPreset}
            onDeleteCustomFinishPreset={onDeleteCustomFinishPreset}
            onError={setEstError}
          />

          <CloudRoutingDrawer
            cloudProvider={cloudProvider}
            onChangeCloudProvider={setCloudProvider}
            vsrRoutingMode={vsrRoutingMode}
            onChangeVsrRoutingMode={setVsrRoutingMode}
            vaeDecoderBackend={vaeDecoderBackend}
            onChangeVaeDecoderBackend={setVaeDecoderBackend}
            vaeAccelMode={vaeAccelMode}
            onChangeVaeAccelMode={setVaeAccelMode}
            cpuOffloadMode={cpuOffloadMode}
            batchName={batchName}
            onChangeBatchName={setBatchName}
            maxUsdCap={maxUsdCap}
            onChangeMaxUsdCap={setMaxUsdCap}
            dispatchCloud={dispatchCloud}
            onToggleDispatchCloud={() => setDispatchCloud((prev) => !prev)}
            estimate={estimate}
          />
        </div>

        {/* Right Column (5/12): FinOps Projection & Batch Queue */}
        <div className="exec-stagger-3 space-y-4 lg:sticky lg:top-2 lg:col-span-5">
          <GlassCard variant="panel" accentBar padding="lg" className="space-y-3.5">
            <div className="flex items-center justify-between gap-2">
              <span
                className="font-display text-xs font-semibold uppercase tracking-wider"
                style={{ color: "var(--accent-blue)" }}
              >
                Proyección FinOps
              </span>
              <StatusBadge tone="accent">
                {isCanary ? "Canario 129f" : `${selectedAssetIds.length} canciones`}
              </StatusBadge>
            </div>

            {/* Active Recipe Telemetry Summary */}
            <div
              className="space-y-1.5 rounded-2xl p-3 text-xs"
              style={{
                background: "var(--glass-card-bg)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div className="flex items-center justify-between gap-2">
                <span style={{ color: "var(--text-secondary)" }}>Acabado Cine</span>
                <span
                  className="truncate text-right font-mono-tabular font-semibold"
                  style={{ color: "var(--accent-cyan)" }}
                  title={finishLabel}
                >
                  {finishLabel}
                </span>
              </div>

              <div className="flex items-center justify-between gap-2">
                <span style={{ color: "var(--text-secondary)" }}>Inteligencia 3D</span>
                <span
                  className="truncate text-right font-mono-tabular font-semibold"
                  style={{ color: "var(--accent-cyan)" }}
                >
                  {INTELLIGENCE_LEVEL_LABELS[intelligenceLevel]}
                </span>
              </div>

              <div className="flex items-center justify-between gap-2">
                <span style={{ color: "var(--text-secondary)" }}>RIFE v4.25</span>
                <span
                  className="truncate text-right font-mono-tabular font-semibold"
                  style={{
                    color: enableRife ? "var(--accent-cyan)" : "var(--text-muted)",
                  }}
                >
                  {enableRife ? "Activa · 2× FPS origen" : "Desactivada"}
                </span>
              </div>

              <div className="flex items-center justify-between gap-2">
                <span style={{ color: "var(--text-secondary)" }}>GPU / CPU</span>
                <span
                  className="truncate text-right font-mono-tabular font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  {routingMode === "multicloud" ? "Multi-Cloud" : "Modal Único"} ·{" "}
                  {cpuOffloadMode === "daytona" ? "Daytona" : "Local 8 GB"}
                </span>
              </div>

              <div className="flex items-center justify-between gap-2">
                <span style={{ color: "var(--text-secondary)" }}>VSR / VAE</span>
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
                    ? `Adaptativo (-${estimate?.routing_savings_pct ?? 27}%)`
                    : "2.5x Nativo"}{" "}
                  · {vaeAccelMode}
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
                <p
                  className="mt-1.5 text-xs"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Selecciona al menos una canción en Biblioteca o elige Canario 129f para proyectar USD y ETA.
                </p>
              </div>
            ) : estimate ? (
              <>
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

                {/* Compact Metric Grid */}
                <div className="grid grid-cols-2 gap-2">
                  {[
                    { label: "Canciones", val: String(estimate.estimate.song_count) },
                    { label: "Segmentos 600f", val: String(totalSegments) },
                    { label: "ETA estimada", val: `${Math.round(estimate.eta_seconds)} s` },
                    {
                      label: "Volumen v2",
                      val: `${estimate.estimate.projected_volume_gib.toFixed(1)} GiB`,
                    },
                  ].map((stat) => (
                    <div
                      key={stat.label}
                      className="rounded-xl px-3 py-2"
                      style={{
                        background: "var(--glass-card-bg)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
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
                    <span style={{ color: "var(--text-secondary)" }}>
                      Stage 1 + Stage 2 GPU
                    </span>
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
                        Ahorro amortización lote ({estimate.estimate.song_count} pistas)
                      </span>
                      <span
                        className="font-semibold"
                        style={{ color: "var(--accent-cyan)" }}
                      >
                        -${(estimate.estimate.boot_amortization_savings_usd ?? 0).toFixed(4)}
                      </span>
                    </div>
                  )}
                  <div className="flex justify-between">
                    <span style={{ color: "var(--text-secondary)" }}>
                      RIFE VFI + Hot RTX Seal
                    </span>
                    <span style={{ color: "var(--text-strong)" }}>
                      ${(estimate.estimate.vfi_usd + estimate.estimate.seal_usd).toFixed(4)}
                    </span>
                  </div>
                </div>

                {/* Multi-Cloud Provider Breakdown */}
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
                                className="rounded-xl px-2.5 py-2"
                                style={{
                                  background: "var(--glass-card-bg)",
                                  border: "1px solid var(--border-subtle)",
                                }}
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
                  background: "var(--inverse-bg)",
                  border: "1px solid var(--inverse-border)",
                  color: "var(--inverse-fg)",
                }}
              >
                {launchError}
              </div>
            )}
          </GlassCard>

          <BatchQueueList
            batches={batches}
            onDeleteBatch={onDeleteBatch}
            onClearBatchHistory={onClearBatchHistory}
          />
        </div>
      </div>

      {/* Always-Visible Sticky Action Footer */}
      <div className="sticky bottom-3 z-30 flex justify-center pt-2">
        <div
          className="glass-nav flex w-full flex-wrap items-center justify-between gap-3 rounded-2xl px-5 py-3"
          style={{ boxShadow: "var(--rim-top), var(--shadow-float)" }}
        >
          <div className="flex flex-wrap items-center gap-3">
            <StatusBadge tone={selectedAssetIds.length > 0 || isCanary ? "ok" : "neutral"}>
              {isCanary
                ? "Canario 129f"
                : `${selectedAssetIds.length} ${
                    selectedAssetIds.length === 1 ? "canción" : "canciones"
                  }`}
            </StatusBadge>
            <div className="flex items-baseline gap-2 font-mono-tabular">
              <span
                className="text-sm font-bold"
                style={{ color: "var(--text-strong)" }}
              >
                ${(estimate?.estimate.estimated_usd ?? 0).toFixed(4)} USD
              </span>
              <span className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                · ETA {estimate ? `${Math.round(estimate.eta_seconds)} s` : "--"}
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <StudioButton
              variant="secondary"
              size="md"
              disabled={audioRemuxBusy || launching || selectedAssetIds.length === 0}
              onClick={() => void handleRunAudioOnlyRemux()}
              title="Procesa audio (ADR-05), genera .mkv FLAC 24-bit + .mp4 AAC 320k y certifica sincronía GCC-PHAT localmente sin gastar GPU Modal"
            >
              {audioRemuxBusy
                ? "Masterizando audio..."
                : "Solo Audio + Remux ($0.00)"}
            </StudioButton>

            <StudioButton
              variant="primary"
              size="md"
              disabled={launchDisabled}
              onClick={() => void submitBatch(false)}
            >
              {killSwitchFrozen
                ? "Cola congelada por Parada Cloud"
                : launching
                ? "Validando y preparando lote..."
                : isCanary
                ? "Iniciar Canario 129f"
                : "Iniciar Masterización"}
            </StudioButton>
          </div>
        </div>
      </div>

      {/* 409 Conflict Budget Override Modal */}
      {overrideModal && (
        <BudgetConfirmModal
          reasons={overrideModal.reasons}
          requiresAck={overrideModal.requiresAck}
          launching={launching}
          providerBreakdown={estimate?.provider_breakdown}
          onCancel={() => setOverrideModal(null)}
          onConfirmOverride={() => void submitBatch(true)}
        />
      )}
    </div>
  );
}
