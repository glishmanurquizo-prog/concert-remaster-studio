import { useEffect, useState } from "react";
import { ApiError } from "../lib/api";
import type {
  BatchEstimateResponse,
  PresetRecord,
  TemporalPolicy,
} from "../types/studio";

interface RecipePanelProps {
  presets: PresetRecord[];
  selectedAssetIds: string[];
  killSwitchFrozen: boolean;
  onEstimate: (payload: {
    asset_ids: string[];
    preset_id: string;
    temporal_policy: TemporalPolicy;
    enable_rife_vfi: boolean;
    max_usd_cap: number;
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
  }) => Promise<void>;
}

export function RecipePanel({
  presets,
  selectedAssetIds,
  killSwitchFrozen,
  onEstimate,
  onLaunchBatch,
}: RecipePanelProps) {
  const [presetId, setPresetId] = useState("archival-45m-oklab-10bit");
  const [batchName, setBatchName] = useState("Concierto Master 10-bit");
  const [temporalPolicy, setTemporalPolicy] = useState<TemporalPolicy>("29.97p");
  const [enableRife, setEnableRife] = useState(false);
  const [maxUsdCap, setMaxUsdCap] = useState(10.0);
  const [dispatchCloud, setDispatchCloud] = useState(false);

  const [estimate, setEstimate] = useState<BatchEstimateResponse | null>(null);
  const [estError, setEstError] = useState<string | null>(null);
  const [launching, setLaunching] = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);

  // Mandatory 409 Conflict budget override modal state
  const [overrideModal, setOverrideModal] = useState<{
    reasons: string[];
    requiresAck: boolean;
  } | null>(null);

  const selectedPreset = presets.find((p) => p.id === presetId);
  const isCanary = selectedPreset?.config?.mode === "canary_129f";

  useEffect(() => {
    if (isCanary) {
      setMaxUsdCap(0.4);
    } else if (maxUsdCap === 0.4) {
      setMaxUsdCap(10.0);
    }
  }, [isCanary]);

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
    })
      .then((res) => {
        if (!active) return;
        setEstimate(res);
        setEstError(null);
      })
      .catch((err) => {
        if (!active) return;
        setEstError(err instanceof Error ? err.message : "Error de calculo FinOps");
      });

    return () => {
      active = false;
    };
  }, [selectedAssetIds, presetId, temporalPolicy, enableRife, maxUsdCap, isCanary, onEstimate]);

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
      } else {
        setLaunchError(err instanceof Error ? err.message : "Error iniciando lote");
      }
    } finally {
      setLaunching(false);
    }
  };

  return (
    <section className="rounded-md border border-slate-800 bg-[#10141c]">
      <div className="border-b border-slate-800 px-4 py-3">
        <h2 className="text-xs font-semibold tracking-wider text-slate-200 uppercase">
          Panel 2 — Receta de Masterizacion y Pre-Calculadora FinOps
        </h2>
        <p className="text-[11px] text-slate-400">
          Tarifa local verificada RTX-PRO-6000 ($0.000942/s) con guarda obligatoria 1.15x.
        </p>
      </div>

      <div className="grid gap-4 p-4 lg:grid-cols-12">
        {/* Recipe controls */}
        <div className="space-y-3 lg:col-span-7">
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-[11px] uppercase text-slate-400">
                Nombre del Lote
              </label>
              <input
                type="text"
                value={batchName}
                onChange={(e) => setBatchName(e.target.value)}
                className="w-full rounded border border-slate-700 bg-[#090c11] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-[11px] uppercase text-slate-400">
                Preset de Estudio
              </label>
              <select
                value={presetId}
                onChange={(e) => setPresetId(e.target.value)}
                className="w-full rounded border border-slate-700 bg-[#090c11] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
              >
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {selectedPreset && (
            <p className="rounded border border-slate-800/80 bg-[#0b0e14] px-3 py-2 text-[11px] text-slate-400">
              {selectedPreset.description}
            </p>
          )}

          <div className="grid gap-3 sm:grid-cols-3">
            <div>
              <label className="mb-1 block text-[11px] uppercase text-slate-400">
                Politica Temporal
              </label>
              <select
                value={temporalPolicy}
                disabled={isCanary}
                onChange={(e) => setTemporalPolicy(e.target.value as TemporalPolicy)}
                className="w-full rounded border border-slate-700 bg-[#090c11] px-2.5 py-1.5 text-xs text-slate-100 disabled:opacity-50"
              >
                <option value="29.97p">29.97p Estandar (1.0x)</option>
                <option value="23.976p">23.976p IVTC (-20% USD)</option>
                <option value="59.94p_hero_2x">59.94p Hero 2x (Nativo)</option>
              </select>
            </div>

            <div>
              <label className="mb-1 block text-[11px] uppercase text-slate-400">
                Tope Lote (max_usd_cap)
              </label>
              <input
                type="number"
                step="0.10"
                min="0.05"
                value={maxUsdCap}
                onChange={(e) => setMaxUsdCap(Number(e.target.value) || 0.05)}
                className="w-full rounded border border-slate-700 bg-[#090c11] px-2.5 py-1.5 font-mono-tabular text-xs text-slate-100"
              />
            </div>

            <div className="flex flex-col justify-end gap-1.5">
              <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={enableRife}
                  disabled={isCanary || temporalPolicy === "59.94p_hero_2x"}
                  onChange={(e) => setEnableRife(e.target.checked)}
                  className="accent-amber-500"
                />
                RIFE v4.25 TRT (59.94p)
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={dispatchCloud}
                  onChange={(e) => setDispatchCloud(e.target.checked)}
                  className="accent-amber-500"
                />
                Despachar Function.spawn() Modal
              </label>
            </div>
          </div>
        </div>

        {/* Live Pre-Calculator Box */}
        <div className="flex flex-col justify-between rounded border border-slate-800 bg-[#0b0f16] p-3.5 lg:col-span-5">
          <div>
            <div className="mb-2 flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Proyeccion FinOps en Tiempo Real
              </span>
              <span className="font-mono-tabular text-[11px] text-slate-500">
                {isCanary ? "Canario 129f" : `${selectedAssetIds.length} seleccionados`}
              </span>
            </div>

            {estError && (
              <div className="rounded border border-rose-800 bg-rose-950/60 p-2 text-xs text-rose-200">
                {estError}
              </div>
            )}

            {!estimate && !estError && (
              <p className="py-4 text-xs text-slate-500">
                Seleccione canciones en Panel 1 o elija el preset Canario 129f para proyectar USD y ETA.
              </p>
            )}

            {estimate && (
              <div className="space-y-1.5 font-mono-tabular text-xs">
                <div className="flex justify-between text-slate-400">
                  <span>Stage 1 + Stage 2 GPU/CPU</span>
                  <span className="text-slate-200">
                    $
                    {(
                      estimate.estimate.stage1_usd +
                      estimate.estimate.stage2_gpu_usd +
                      estimate.estimate.stage2_cpu_ram_usd
                    ).toFixed(4)}
                  </span>
                </div>
                <div className="flex justify-between text-slate-400">
                  <span>RIFE VFI + Hot RTX Seal</span>
                  <span className="text-slate-200">
                    ${(estimate.estimate.vfi_usd + estimate.estimate.seal_usd).toFixed(4)}
                  </span>
                </div>
                <div className="flex justify-between border-t border-slate-800 pt-1.5 text-slate-200">
                  <span>Estimado Base</span>
                  <span className="font-semibold">${estimate.estimate.estimated_usd.toFixed(4)} USD</span>
                </div>
                <div className="flex justify-between text-amber-300">
                  <span>Con Margen Guarda (1.15x)</span>
                  <span className="font-bold">${estimate.estimate.buffered_usd.toFixed(4)} USD</span>
                </div>
                <div className="flex justify-between text-slate-400">
                  <span>ETA Estimada / Volumen v2</span>
                  <span>
                    {Math.round(estimate.eta_seconds)}s / {estimate.estimate.projected_volume_gib.toFixed(1)} GiB
                  </span>
                </div>
                {!estimate.allowed && (
                  <div className="mt-2 rounded border border-amber-700/80 bg-amber-950/50 p-2 font-sans text-[11px] text-amber-200">
                    {estimate.reasons.join(" ")}
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="mt-3 space-y-2">
            {launchError && (
              <div className="rounded border border-rose-800 bg-rose-950/70 p-2 text-xs text-rose-200">
                {launchError}
              </div>
            )}
            <button
              type="button"
              disabled={
                launching ||
                killSwitchFrozen ||
                (!isCanary && selectedAssetIds.length === 0)
              }
              onClick={() => submitBatch(false)}
              className="w-full cursor-pointer rounded bg-amber-500 px-3 py-2 text-xs font-bold uppercase tracking-wider text-slate-950 transition hover:bg-amber-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {killSwitchFrozen
                ? "Cola Congelada por Kill-Switch"
                : launching
                ? "Validando y Creando Lote..."
                : isCanary
                ? "Lanzar Canario 129f"
                : "Iniciar Lote de Masterizacion"}
            </button>
          </div>
        </div>
      </div>

      {/* Mandatory 409 Budget Override Confirmation Modal */}
      {overrideModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="w-full max-w-md rounded-md border border-amber-600/80 bg-[#121620] p-5 shadow-2xl">
            <h3 className="text-sm font-bold uppercase tracking-wider text-amber-300">
              Confirmacion Presupuestaria Obligatoria (409 Conflict)
            </h3>
            <div className="mt-3 space-y-2 text-xs text-slate-300">
              {overrideModal.reasons.map((r, i) => (
                <p key={i} className="rounded border border-amber-900/70 bg-amber-950/40 p-2">
                  {r}
                </p>
              ))}
            </div>
            <div className="mt-4 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setOverrideModal(null)}
                className="cursor-pointer rounded border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
              >
                Cancelar
              </button>
              {overrideModal.requiresAck && (
                <button
                  type="button"
                  disabled={launching}
                  onClick={() => submitBatch(true)}
                  className="cursor-pointer rounded bg-amber-500 px-3 py-1.5 text-xs font-bold text-slate-950 hover:bg-amber-400"
                >
                  Confirmar Override (budget_override_ack)
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
