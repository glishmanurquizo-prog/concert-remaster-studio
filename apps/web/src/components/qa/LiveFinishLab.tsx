import { useState } from "react";
import {
  CINEMA_FINISH_PRESETS,
  type CinemaFinishPresetName,
  type CustomCinemaFinishPreset,
  type IntelligenceLevel,
} from "../../types/studio";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";
import {
  formatDepthBackendLabel,
  type LabNumericParams,
  type LabPreviewConfig,
  type LabTab,
} from "./qaTypes";

interface LiveFinishLabProps {
  config: LabPreviewConfig;
  labDirty: boolean;
  labSelectedCustomId: string | null;
  labSelectedLabel: string;
  labDepthBackend: string;
  labBusy: boolean;
  labError: string | null;
  cinemaTrackVisible: boolean;
  customFinishPresets: CustomCinemaFinishPreset[];
  onApplyFactoryPreset: (presetName: CinemaFinishPresetName) => void;
  onApplyCustomPreset: (custom: CustomCinemaFinishPreset) => void;
  onUpdateNumericParam: <K extends keyof LabNumericParams>(key: K, value: number) => void;
  onChangeIntelligenceLevel: (level: IntelligenceLevel) => void;
  onToggleDebugMask: () => void;
  onResetPreset: () => void;
  onRefineFull: () => void;
  onSliderRelease: () => void;
  onSaveProfile: (name: string) => Promise<void>;
  onDeleteCustomPreset: (presetId: string) => Promise<void>;
  onEnsureCinemaVisible: () => void;
}

export function LiveFinishLab({
  config,
  labDirty,
  labSelectedCustomId,
  labSelectedLabel,
  labDepthBackend,
  labBusy,
  labError,
  cinemaTrackVisible,
  customFinishPresets,
  onApplyFactoryPreset,
  onApplyCustomPreset,
  onUpdateNumericParam,
  onChangeIntelligenceLevel,
  onToggleDebugMask,
  onResetPreset,
  onRefineFull,
  onSliderRelease,
  onSaveProfile,
  onDeleteCustomPreset,
  onEnsureCinemaVisible,
}: LiveFinishLabProps) {
  const [labTab, setLabTab] = useState<LabTab>("inteligencia_3d");
  const [saveDialogOpen, setSaveDialogOpen] = useState(false);
  const [saveNameInput, setSaveNameInput] = useState("");
  const [saveBusy, setSaveBusy] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  const handleSave = async (explicitName?: string) => {
    const targetName = (explicitName ?? saveNameInput).trim();
    if (!targetName) {
      setSaveError("Escribe un nombre para el perfil (ej. Soda Live Cine).");
      return;
    }
    setSaveBusy(true);
    setSaveError(null);
    try {
      await onSaveProfile(targetName);
      setSaveDialogOpen(false);
      setSaveNameInput("");
    } catch (err) {
      setSaveError(
        err instanceof Error ? err.message : "No se pudo guardar el perfil personalizado."
      );
    } finally {
      setSaveBusy(false);
    }
  };

  const sliders: Array<{
    id: string;
    key: keyof LabNumericParams;
    group: LabTab;
    label: string;
    min: number;
    max: number;
    step: number;
    fmt: (v: number) => string;
  }> = [
    {
      id: "lab-dehaze",
      key: "dehaze_strength",
      group: "inteligencia_3d",
      label: "Desempañado Humo (Dehaze)",
      min: 0,
      max: 0.85,
      step: 0.01,
      fmt: (v) => v.toFixed(2),
    },
    {
      id: "lab-glow-shield",
      key: "glow_shield",
      group: "inteligencia_3d",
      label: "Escudo Focos (Glow Shield)",
      min: 0,
      max: 1.0,
      step: 0.02,
      fmt: (v) => v.toFixed(2),
    },
    {
      id: "lab-skin",
      key: "skin_recovery",
      group: "inteligencia_3d",
      label: "Recuperación Piel (CAT16)",
      min: 0,
      max: 0.75,
      step: 0.01,
      fmt: (v) => v.toFixed(2),
    },
    {
      id: "lab-sculpt",
      key: "depth_sculpt",
      group: "inteligencia_3d",
      label: "Escultura 3D (Sujeto/Fondo)",
      min: 0,
      max: 1.0,
      step: 0.02,
      fmt: (v) => v.toFixed(2),
    },
    {
      id: "lab-contrast",
      key: "filmic_contrast",
      group: "color_cine",
      label: "Contraste Fílmico",
      min: 0.9,
      max: 1.25,
      step: 0.01,
      fmt: (v) => `${v.toFixed(2)}x`,
    },
    {
      id: "lab-temp",
      key: "temperature",
      group: "color_cine",
      label: "Temperatura (CAT16)",
      min: -0.5,
      max: 0.5,
      step: 0.02,
      fmt: (v) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2)),
    },
    {
      id: "lab-vibrance",
      key: "oklab_vibrance",
      group: "color_cine",
      label: "Vibrance (OkLCh)",
      min: -0.25,
      max: 0.35,
      step: 0.01,
      fmt: (v) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2)),
    },
    {
      id: "lab-soft-toe",
      key: "soft_toe",
      group: "color_cine",
      label: "Limpieza Humo (Soft-Toe)",
      min: 0,
      max: 0.008,
      step: 0.0005,
      fmt: (v) => v.toFixed(4),
    },
    {
      id: "lab-halation",
      key: "halation_strength",
      group: "color_cine",
      label: "Halación Lineal",
      min: 0,
      max: 0.5,
      step: 0.01,
      fmt: (v) => v.toFixed(2),
    },
    {
      id: "lab-lut",
      key: "lut_blend",
      group: "color_cine",
      label: "Mezcla LUT 2383",
      min: 0,
      max: 1,
      step: 0.01,
      fmt: (v) => v.toFixed(2),
    },
    {
      id: "lab-cas",
      key: "cas_sharpness",
      group: "detalle_grano",
      label: "Micro-Detalle CAS",
      min: 0,
      max: 0.85,
      step: 0.01,
      fmt: (v) => v.toFixed(2),
    },
    {
      id: "lab-grain",
      key: "grain_strength_luma",
      group: "detalle_grano",
      label: "Grano 35mm",
      min: 0,
      max: 0.03,
      step: 0.001,
      fmt: (v) => v.toFixed(3),
    },
  ];

  const visibleSliders = sliders.filter(
    (slider) => labTab === "todos" || slider.group === labTab
  );

  return (
    <div className="space-y-3.5">
      {/* Header & Quick Actions */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <h2
            className="font-display text-xs font-semibold uppercase tracking-wider"
            style={{ color: "var(--text-secondary)" }}
          >
            Acabado Cine ($0.00)
          </h2>
          {labDirty && <StatusBadge tone="warn">Sin guardar</StatusBadge>}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {labDirty && (
            <StudioButton
              variant="primary"
              size="xs"
              onClick={() => {
                setSaveNameInput(labSelectedCustomId ? labSelectedLabel : "");
                setSaveDialogOpen((prev) => !prev);
                setSaveError(null);
              }}
            >
              Guardar perfil...
            </StudioButton>
          )}
          <StudioButton variant="secondary" size="xs" onClick={onResetPreset}>
            Restablecer
          </StudioButton>
          <StudioButton
            variant="secondary"
            size="xs"
            disabled={labBusy || !cinemaTrackVisible}
            onClick={onRefineFull}
          >
            Refinar 1:1
          </StudioButton>
        </div>
      </div>

      {/* Debug Dual Mask Toggle */}
      <div
        className="flex items-center justify-between gap-2 rounded-xl px-3 py-2"
        style={{
          background: "var(--glass-card-bg)",
          border: "1px solid var(--border-subtle)",
        }}
      >
        <div>
          <span
            className="text-[11px] font-medium"
            style={{ color: "var(--text-strong)" }}
          >
            Ver Máscara Dual
          </span>
          <span
            className="ml-2 font-mono-tabular text-[10px]"
            style={{ color: "var(--accent-cyan)" }}
            title={labDepthBackend}
          >
            {formatDepthBackendLabel(labDepthBackend)}
          </span>
        </div>
        <button
          type="button"
          role="switch"
          aria-label="Ver Máscara Dual"
          aria-checked={config.debug_mask}
          data-checked={config.debug_mask ? "true" : "false"}
          onClick={onToggleDebugMask}
          className="studio-switch"
        >
          <span className="studio-switch-thumb" />
        </button>
      </div>

      {/* Inline Save Custom Profile Dialog */}
      {saveDialogOpen && (
        <div
          className="space-y-2 rounded-xl p-3"
          style={{
            background: "var(--glass-card-active-bg)",
            border: "1px solid var(--glass-card-active-border)",
          }}
        >
          <input
            type="text"
            aria-label="Nombre del perfil personalizado"
            value={saveNameInput}
            onChange={(e) => setSaveNameInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                void handleSave();
              }
            }}
            placeholder="Nombre del perfil (ej. Soda Live Cine)"
            className="studio-input h-8 text-xs"
          />
          <div className="flex flex-wrap items-center gap-1.5">
            <StudioButton
              variant="primary"
              size="xs"
              disabled={saveBusy}
              onClick={() => void handleSave()}
            >
              {saveBusy ? "Guardando..." : "Guardar"}
            </StudioButton>
            <StudioButton
              variant="secondary"
              size="xs"
              disabled={saveBusy}
              onClick={() => void handleSave("Personalizado")}
            >
              Como &quot;Personalizado&quot;
            </StudioButton>
            <StudioButton
              variant="secondary"
              size="xs"
              disabled={saveBusy}
              onClick={() => {
                setSaveDialogOpen(false);
                setSaveError(null);
              }}
            >
              Cancelar
            </StudioButton>
          </div>
          {saveError && (
            <p
              className="font-mono-tabular text-[10px]"
              style={{ color: "var(--accent-indigo)" }}
            >
              {saveError}
            </p>
          )}
        </div>
      )}

      {/* Factory + Custom Presets */}
      <div className="flex flex-wrap items-center gap-1.5">
        {CINEMA_FINISH_PRESETS.map((profile) => {
          const selected =
            !labDirty && !labSelectedCustomId && config.preset === profile.name;
          return (
            <StudioButton
              key={profile.name}
              variant={selected ? "primary" : "secondary"}
              size="xs"
              onClick={() => onApplyFactoryPreset(profile.name)}
            >
              {profile.name}
            </StudioButton>
          );
        })}

        {customFinishPresets.map((custom) => {
          const selected = !labDirty && labSelectedCustomId === custom.preset_id;
          return (
            <div key={custom.preset_id} className="inline-flex items-center gap-1">
              <StudioButton
                variant={selected ? "primary" : "secondary"}
                size="xs"
                onClick={() => onApplyCustomPreset(custom)}
                title={`Perfil guardado (base: ${custom.base_preset})`}
              >
                {custom.name}
              </StudioButton>
              <button
                type="button"
                aria-label={`Eliminar perfil ${custom.name}`}
                title={`Eliminar ${custom.name}`}
                onClick={() => void onDeleteCustomPreset(custom.preset_id)}
                className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-lg font-mono-tabular text-[10px]"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                  color: "var(--text-muted)",
                }}
              >
                ×
              </button>
            </div>
          );
        })}

        <StudioButton
          variant={labDirty ? "primary" : "secondary"}
          size="xs"
          onClick={() => {
            const savedPersonalizado = customFinishPresets.find(
              (c) => c.name.toLowerCase() === "personalizado"
            );
            if (!labDirty && savedPersonalizado) {
              onApplyCustomPreset(savedPersonalizado);
            } else {
              onEnsureCinemaVisible();
              setSaveDialogOpen((prev) => !prev);
            }
          }}
        >
          {labDirty ? "Personalizado *" : "Personalizado"}
        </StudioButton>
      </div>

      {/* ADR-09 Intelligence Level */}
      <div className="segmented-track grid w-full grid-cols-3">
        {(
          [
            { id: "analytic_v1" as IntelligenceLevel, label: "N1 Analítico" },
            { id: "neural_3d_v2" as IntelligenceLevel, label: "N2 Cine 3D" },
            { id: "span_ultra" as IntelligenceLevel, label: "N3 Ultra SPAN" },
          ] as const
        ).map((lvl) => (
          <button
            key={lvl.id}
            type="button"
            onClick={() => {
              onEnsureCinemaVisible();
              onChangeIntelligenceLevel(lvl.id);
            }}
            className={`segmented-item px-2 py-1 text-[10px] ${
              config.intelligence_level === lvl.id ? "segmented-item-active" : ""
            }`}
          >
            {lvl.label}
          </button>
        ))}
      </div>

      {/* 4 Category Tabs */}
      <div className="segmented-track grid w-full grid-cols-2 gap-1 sm:grid-cols-4">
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
            className={`segmented-item px-2 py-1 text-[10px] ${
              labTab === tab.id ? "segmented-item-active" : ""
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Sliders */}
      <div className="max-h-[380px] space-y-2 overflow-y-auto pr-1">
        {visibleSliders.map((slider) => {
          const val = config[slider.key];
          return (
            <div
              key={slider.id}
              className="rounded-xl px-3 py-2"
              style={{
                background: "var(--glass-card-bg)",
                border: "1px solid var(--border-subtle)",
              }}
            >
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
                  {slider.fmt(val)}
                </span>
              </div>
              <input
                id={slider.id}
                type="range"
                min={slider.min}
                max={slider.max}
                step={slider.step}
                value={val}
                onChange={(e) => {
                  onEnsureCinemaVisible();
                  onUpdateNumericParam(slider.key, Number(e.target.value));
                }}
                onPointerUp={onSliderRelease}
                onKeyUp={onSliderRelease}
                className="w-full cursor-pointer accent-blue-500"
              />
            </div>
          );
        })}
      </div>

      {labError && (
        <div
          className="rounded-xl p-2.5 font-mono-tabular text-[11px]"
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
  );
}
