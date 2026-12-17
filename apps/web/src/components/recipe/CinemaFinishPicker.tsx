import { useState } from "react";
import {
  CINEMA_FINISH_PRESETS,
  type CinemaFinishOverrides,
  type CustomCinemaFinishPreset,
  type IntelligenceLevel,
} from "../../types/studio";
import { GlassCard } from "../ui/GlassCard";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";

interface CinemaFinishPickerProps {
  cinemaFinishPreset: string;
  intelligenceLevel: IntelligenceLevel;
  customFinishPresets: CustomCinemaFinishPreset[];
  onSelectFactoryPreset: (presetName: string, level: IntelligenceLevel) => void;
  onSelectCustomPreset: (preset: CustomCinemaFinishPreset) => void;
  onChangeIntelligenceLevel: (level: IntelligenceLevel) => void;
  onSaveCustomFinishPreset: (payload: {
    name: string;
    base_preset: string;
    overrides: CinemaFinishOverrides;
    allow_overwrite?: boolean;
  }) => Promise<CustomCinemaFinishPreset>;
  onDeleteCustomFinishPreset: (presetId: string) => Promise<void>;
  onError?: (msg: string) => void;
}

export const INTELLIGENCE_LEVEL_LABELS: Record<IntelligenceLevel, string> = {
  off: "Bypass (Nivel 0)",
  analytic_v1: "Nivel 1 Analítico",
  neural_3d_v2: "Nivel 2 Cine 3D",
  span_ultra: "Nivel 3 Master Ultra (SPAN+3D)",
};

const INTELLIGENCE_LEVEL_OPTIONS: Array<{
  value: IntelligenceLevel;
  label: string;
  hint: string;
}> = [
  { value: "analytic_v1", label: "Nivel 1 Analítico", hint: "0 pesos extra · Rápido" },
  { value: "neural_3d_v2", label: "Nivel 2 Cine 3D", hint: "Depth-Small FP16 + BiRefNet" },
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

function profileDefaultsFor(
  base: string,
  customs: CustomCinemaFinishPreset[]
): Record<NewProfileKey, number> {
  const custom = customs.find((c) => c.preset_id === base);
  const factoryName = custom ? custom.base_preset : base;
  const spec =
    CINEMA_FINISH_PRESETS.find((p) => p.name === factoryName) ??
    CINEMA_FINISH_PRESETS[2];
  const out = {} as Record<NewProfileKey, number>;
  for (const f of NEW_PROFILE_FIELDS) {
    const fromCustom = custom ? (custom.overrides?.[f.key] ?? custom[f.key]) : undefined;
    out[f.key] = typeof fromCustom === "number" ? fromCustom : spec.defaults[f.key];
  }
  return out;
}

function profileLevelFor(
  base: string,
  customs: CustomCinemaFinishPreset[]
): IntelligenceLevel {
  const custom = customs.find((c) => c.preset_id === base);
  if (custom) {
    return (custom.overrides?.intelligence_level ??
      custom.intelligence_level ??
      "off") as IntelligenceLevel;
  }
  return CINEMA_FINISH_PRESETS.find((p) => p.name === base)?.intelligence_level ?? "off";
}

export function CinemaFinishPicker({
  cinemaFinishPreset,
  intelligenceLevel,
  customFinishPresets,
  onSelectFactoryPreset,
  onSelectCustomPreset,
  onChangeIntelligenceLevel,
  onSaveCustomFinishPreset,
  onDeleteCustomFinishPreset,
  onError,
}: CinemaFinishPickerProps) {
  const [deletingCustomId, setDeletingCustomId] = useState<string | null>(null);
  const [newProfileOpen, setNewProfileOpen] = useState(false);
  const [newProfileBase, setNewProfileBase] = useState<string>("Micro-Detalle CAS + Cine");
  const [newProfileName, setNewProfileName] = useState("");
  const [newProfileLevel, setNewProfileLevel] = useState<IntelligenceLevel>("analytic_v1");
  const [newProfileVals, setNewProfileVals] = useState<Record<NewProfileKey, number>>(() =>
    profileDefaultsFor("Micro-Detalle CAS + Cine", [])
  );
  const [newProfileBusy, setNewProfileBusy] = useState(false);
  const [newProfileError, setNewProfileError] = useState<string | null>(null);
  const [profileNotice, setProfileNotice] = useState<string | null>(null);

  return (
    <GlassCard variant="panel" padding="lg">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2
            className="font-display text-sm font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            Acabado Cinematográfico (ADR-08 / ADR-09)
          </h2>
          <p className="mt-0.5 text-[11px]" style={{ color: "var(--text-secondary)" }}>
            Streaming GPU FP32 (lotes ≤ 8f, &lt; 1.8 GB VRAM) con inteligencia 3D y SPAN 2x calibrados.
          </p>
        </div>
        <span className="gemini-gradient-badge">5 PERFILES · ADR-09</span>
      </div>

      {/* Factory Profiles */}
      <div className="grid gap-2.5 sm:grid-cols-2">
        {CINEMA_FINISH_PRESETS.map((profile) => {
          const active = cinemaFinishPreset === profile.name;
          return (
            <button
              key={profile.name}
              type="button"
              onClick={() => onSelectFactoryPreset(profile.name, profile.intelligence_level)}
              className={`cursor-pointer rounded-2xl p-3.5 text-left ${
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
                <StatusBadge
                  tone={active ? "ok" : profile.recommended ? "accent" : "neutral"}
                >
                  {profile.badge}
                </StatusBadge>
              </div>
              {profile.adr09Badges && profile.adr09Badges.length > 0 && (
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {profile.adr09Badges.map((tag) => (
                    <StatusBadge
                      key={tag}
                      tone={tag === "SPAN 2x" ? "warn" : "ok"}
                    >
                      {tag}
                    </StatusBadge>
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

      {/* ADR-09 Intelligence Level */}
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
          <span
            className="font-mono-tabular text-[10px]"
            style={{ color: "var(--accent-cyan)" }}
          >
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
                onClick={() => onChangeIntelligenceLevel(opt.value)}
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

      {/* Custom Cinema Finish Presets */}
      <div
        className="mt-4 border-t pt-4"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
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
          </div>
          <StudioButton
            variant="primary"
            size="xs"
            onClick={() => {
              setNewProfileOpen((prev) => !prev);
              setNewProfileError(null);
              setProfileNotice(null);
            }}
          >
            {newProfileOpen ? "Cerrar editor" : "+ Nuevo perfil"}
          </StudioButton>
        </div>

        {profileNotice && (
          <p
            role="status"
            className="mb-2.5 rounded-xl px-3 py-2 text-[11px] font-semibold"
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
                <label
                  key={f.key}
                  className="text-[10px]"
                  style={{ color: "var(--text-secondary)" }}
                >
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
                  background: "var(--inverse-bg)",
                  color: "var(--inverse-fg)",
                  border: "1px solid var(--inverse-border)",
                }}
              >
                {newProfileError}
              </p>
            )}

            <div className="flex justify-end gap-2">
              <StudioButton
                variant="secondary"
                size="sm"
                onClick={() => setNewProfileOpen(false)}
              >
                Cancelar
              </StudioButton>
              <StudioButton
                variant="primary"
                size="sm"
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
                    onSelectCustomPreset(saved);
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
              >
                {newProfileBusy ? "Guardando..." : "Guardar perfil"}
              </StudioButton>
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
            Ajusta cualquier slider en el Laboratorio de Acabado Cine del Visor A/B y pulsa
            Guardar perfil para reutilizarlo aquí en 1 clic.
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
                  className={`rounded-2xl p-3.5 ${
                    active ? "glass-card-active" : "glass-card"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => onSelectCustomPreset(custom)}
                      className="min-w-0 flex-1 cursor-pointer text-left"
                    >
                      <div className="flex items-center gap-1.5">
                        <span
                          className="font-display truncate text-xs font-semibold"
                          style={{ color: "var(--text-strong)" }}
                        >
                          {custom.name}
                        </span>
                        <StatusBadge tone="ok">PERSONALIZADO</StatusBadge>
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
                        {typeof dhVal === "number" && dhVal > 0 && (
                          <span>Dehaze {dhVal.toFixed(2)}</span>
                        )}
                        {typeof skVal === "number" && skVal > 0 && (
                          <span>Piel {skVal.toFixed(2)}</span>
                        )}
                        {typeof scVal === "number" && scVal > 0 && (
                          <span>3D {scVal.toFixed(2)}</span>
                        )}
                      </div>
                    </button>

                    <StudioButton
                      variant="secondary"
                      size="xs"
                      disabled={deletingCustomId === custom.preset_id}
                      onClick={async () => {
                        setDeletingCustomId(custom.preset_id);
                        try {
                          await onDeleteCustomFinishPreset(custom.preset_id);
                        } catch (err) {
                          onError?.(
                            err instanceof Error
                              ? err.message
                              : "No se pudo eliminar el perfil."
                          );
                        } finally {
                          setDeletingCustomId(null);
                        }
                      }}
                      title="Eliminar perfil personalizado"
                    >
                      {deletingCustomId === custom.preset_id ? "..." : "Eliminar"}
                    </StudioButton>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </GlassCard>
  );
}
