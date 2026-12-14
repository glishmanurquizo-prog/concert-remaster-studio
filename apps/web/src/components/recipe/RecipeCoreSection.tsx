import type {
  AudioProfile,
  CpuOffloadMode,
  MediaAsset,
  PresetRecord,
  RoutingMode,
  TemporalPolicy,
} from "../../types/studio";
import { GlassCard } from "../ui/GlassCard";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";

interface RecipeCoreSectionProps {
  presets: PresetRecord[];
  presetId: string;
  onChangePresetId: (id: string) => void;
  isCanary: boolean;
  primaryCanaryAsset: MediaAsset | null;
  canaryStartInput: string;
  parsedCanarySec: number | null;
  canaryStartInvalid: boolean;
  onChangeCanaryStart: (raw: string, parsedSec: number | null) => void;
  audioProfile: AudioProfile;
  onChangeAudioProfile: (profile: AudioProfile) => void;
  temporalPolicy: TemporalPolicy;
  onChangeTemporalPolicy: (policy: TemporalPolicy) => void;
  enableRife: boolean;
  onToggleRife: () => void;
  routingMode: RoutingMode;
  onChangeRoutingMode: (mode: RoutingMode) => void;
  cpuOffloadMode: CpuOffloadMode;
  onChangeCpuOffloadMode: (mode: CpuOffloadMode) => void;
}

const CANARY_START_PRESETS: Array<{ label: string; seconds: number }> = [
  { label: "00:00", seconds: 0 },
  { label: "00:45", seconds: 45 },
  { label: "01:30", seconds: 90 },
  { label: "02:30", seconds: 150 },
];

const TEMPORAL_OPTIONS: Array<{ value: TemporalPolicy; label: string; hint: string }> = [
  { value: "29.97p", label: "29.97p", hint: "Estándar 1.0x" },
  { value: "23.976p", label: "23.976p IVTC", hint: "-20% USD" },
  { value: "59.94p_hero_2x", label: "59.94p Hero", hint: "Nativo 2x" },
];

const AUDIO_PROFILE_OPTIONS: Array<{
  value: AudioProfile;
  label: string;
  hint: string;
}> = [
  { value: "purista", label: "Perfil A · Purista", hint: "Bit-exact · Bypass dinámico" },
  { value: "dsp_clasico", label: "Perfil B · DSP Clásico", hint: "28 Hz HPF · TP 4x · 24-bit TPDF" },
  { value: "hibrido_ia", label: "Perfil C · Híbrido IA", hint: "Opt-in BS-RoFormer (fallback B)" },
];

const ROUTING_MODE_OPTIONS: Array<{
  value: RoutingMode;
  label: string;
  badge: string;
  hint: string;
}> = [
  {
    value: "modal_only",
    label: "Modal Único",
    badge: "MODAL RTX PRO 6000",
    hint: "Ejecución determinista exclusiva en Modal Starter sin reparto externo.",
  },
  {
    value: "multicloud",
    label: "Multi-Cloud",
    badge: "2.5x RTX PRO 6000 · 2.0x L40S",
    hint: "Enruta segmentos según saldo, vencimiento y escala (Modal, Lightning AI, Cerebrium).",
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
    hint: "Stage 1, Stage 3, Audio y QA ejecutados en la estación Windows local.",
  },
  {
    value: "daytona",
    label: "Daytona Remoto",
    badge: "8 vCPU · 16 GB RAM",
    hint: "Descarga Stage 1 / Stage 3 + Audio + QA a sandbox CPU remoto (lotes de producción).",
  },
];

function formatMmSs(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function parseTimecodeToSeconds(input: string): number | null {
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

export function RecipeCoreSection({
  presets,
  presetId,
  onChangePresetId,
  isCanary,
  primaryCanaryAsset,
  canaryStartInput,
  parsedCanarySec,
  canaryStartInvalid,
  onChangeCanaryStart,
  audioProfile,
  onChangeAudioProfile,
  temporalPolicy,
  onChangeTemporalPolicy,
  enableRife,
  onToggleRife,
  routingMode,
  onChangeRoutingMode,
  cpuOffloadMode,
  onChangeCpuOffloadMode,
}: RecipeCoreSectionProps) {
  return (
    <div className="space-y-4">
      {/* 1. Base Preset Selector */}
      <GlassCard variant="panel" padding="lg">
        <div className="mb-3 flex items-center justify-between gap-2">
          <h2
            className="font-display text-sm font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            Perfil de Procesamiento
          </h2>
          <span
            className="font-mono-tabular text-[11px]"
            style={{ color: "var(--text-muted)" }}
          >
            Blackwell sm_120
          </span>
        </div>

        <div className="grid gap-2.5 sm:grid-cols-2">
          {presets.map((preset) => {
            const active = preset.id === presetId;
            const modeLabel =
              preset.config?.mode === "canary_129f" ? "129f · 360s" : "45M · 10-bit";
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => onChangePresetId(preset.id)}
                className={`cursor-pointer rounded-2xl p-3.5 text-left ${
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
                  <StatusBadge tone={active ? "accent" : "neutral"}>
                    {modeLabel}
                  </StatusBadge>
                </div>
                <p
                  className="mt-1.5 line-clamp-3 text-xs leading-relaxed"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {preset.description}
                </p>
              </button>
            );
          })}
        </div>

        {/* Canary 129f Start Offset */}
        {isCanary && (
          <div
            className="mt-3.5 rounded-2xl p-3.5"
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
                <p
                  className="mt-0.5 text-[11px]"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Extrae 129 cuadros CFR exactos (4.30 s) a partir de este instante del origen.
                </p>
              </div>
              <StatusBadge tone={parsedCanarySec !== null ? "ok" : "warn"}>
                {parsedCanarySec !== null ? `${parsedCanarySec.toFixed(1)} s` : "Formato inválido"}
                {primaryCanaryAsset && primaryCanaryAsset.duration_s > 0
                  ? ` / ${formatMmSs(primaryCanaryAsset.duration_s)}`
                  : ""}
              </StatusBadge>
            </div>

            <div className="mt-2.5 flex flex-wrap items-center gap-2">
              <input
                id="canary-start-mmss"
                type="text"
                value={canaryStartInput}
                placeholder="01:30"
                onChange={(e) => {
                  const raw = e.target.value;
                  onChangeCanaryStart(raw, parseTimecodeToSeconds(raw));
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
                    <StudioButton
                      key={preset.label}
                      variant={activePreset ? "primary" : "secondary"}
                      size="xs"
                      disabled={exceeds}
                      onClick={() => onChangeCanaryStart(preset.label, preset.seconds)}
                      className="font-mono-tabular"
                    >
                      {preset.label}
                    </StudioButton>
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
                  ? "Ingresa un tiempo válido en formato MM:SS (ej. 01:30)."
                  : "El instante elegido excede la duración total del video seleccionado."}
              </p>
            )}
          </div>
        )}
      </GlassCard>

      {/* 2. Daily Cloud Routing (GPU & CPU — Always visible per Decision #2) */}
      <GlassCard variant="panel" padding="lg">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2
              className="font-display text-sm font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              Enrutamiento GPU y Procesamiento CPU
            </h2>
            <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
              Selección diaria de ejecución GPU (Modal Único vs. Multi-Cloud) y carga CPU local o Daytona.
            </p>
          </div>
          <StatusBadge tone={routingMode === "multicloud" ? "ok" : "accent"}>
            {routingMode === "multicloud" ? "MULTI-CLOUD" : "MODAL ÚNICO"} ·{" "}
            {cpuOffloadMode === "daytona" ? "DAYTONA" : "LOCAL 8 GB"}
          </StatusBadge>
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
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
                    onClick={() => onChangeRoutingMode(opt.value)}
                    className={`cursor-pointer rounded-2xl p-3 text-left ${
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
                        style={{
                          color: active ? "var(--accent-cyan)" : "var(--accent-blue)",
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

          <div>
            <div className="mb-2 flex items-center justify-between gap-2">
              <span
                className="font-display text-xs font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                Procesamiento CPU (Stage 1 / 3 + Audio + QA)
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
                    onClick={() => onChangeCpuOffloadMode(opt.value)}
                    className={`cursor-pointer rounded-2xl p-3 text-left ${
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
                        style={{
                          color: active ? "var(--accent-cyan)" : "var(--accent-blue)",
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
      </GlassCard>

      {/* 3. Audio Profile (ADR-05) & Temporal Policy + RIFE v4.25 */}
      <GlassCard variant="panel" padding="lg" className="space-y-4">
        <div>
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span
              className="font-display text-sm font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              Perfil de Audio (ADR-05)
            </span>
            <span
              className="font-mono-tabular text-[11px]"
              style={{ color: "var(--text-muted)" }}
            >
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
                  onClick={() => onChangeAudioProfile(opt.value)}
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

        <div
          className="space-y-3.5 border-t pt-4"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <div>
            <div className="mb-2 flex items-center justify-between">
              <span
                className="font-display text-sm font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                Política Temporal
              </span>
              <span
                className="font-mono-tabular text-[11px]"
                style={{ color: "var(--text-muted)" }}
              >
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
                    onClick={() => onChangeTemporalPolicy(opt.value)}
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

          {/* RIFE v4.25 Switch */}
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
                Interpolación RIFE v4.25 (59.94 fps)
              </div>
              <p
                className="mt-0.5 text-[11px]"
                style={{ color: "var(--text-secondary)" }}
              >
                Interpolación con detector anti-flash (2x exacto). El monitor muestra el motor utilizado.
              </p>
            </div>

            <button
              type="button"
              role="switch"
              aria-label="Activar interpolación RIFE v4.25 a 59.94 fps"
              aria-checked={enableRife}
              disabled={temporalPolicy === "59.94p_hero_2x"}
              data-checked={enableRife ? "true" : "false"}
              onClick={onToggleRife}
              className="studio-switch"
            >
              <span className="studio-switch-thumb" />
            </button>
          </div>
        </div>
      </GlassCard>
    </div>
  );
}
