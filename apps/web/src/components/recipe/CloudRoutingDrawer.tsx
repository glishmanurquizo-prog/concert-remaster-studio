import { useState } from "react";
import type {
  BatchEstimateResponse,
  CloudProvider,
  CpuOffloadMode,
  VaeAccelMode,
  VaeDecoderBackend,
  VsrRoutingMode,
} from "../../types/studio";
import { CollapsibleDrawer } from "../ui/CollapsibleDrawer";
import { StatusBadge } from "../ui/StatusBadge";

interface CloudRoutingDrawerProps {
  cloudProvider: CloudProvider;
  onChangeCloudProvider: (provider: CloudProvider) => void;
  vsrRoutingMode: VsrRoutingMode;
  onChangeVsrRoutingMode: (mode: VsrRoutingMode) => void;
  vaeDecoderBackend: VaeDecoderBackend;
  onChangeVaeDecoderBackend: (backend: VaeDecoderBackend) => void;
  vaeAccelMode: VaeAccelMode;
  onChangeVaeAccelMode: (mode: VaeAccelMode) => void;
  cpuOffloadMode: CpuOffloadMode;
  batchName: string;
  onChangeBatchName: (name: string) => void;
  maxUsdCap: number;
  onChangeMaxUsdCap: (cap: number) => void;
  dispatchCloud: boolean;
  onToggleDispatchCloud: () => void;
  estimate: BatchEstimateResponse | null;
}

const VSR_ROUTING_OPTIONS: Array<{
  value: VsrRoutingMode;
  label: string;
  badge: string;
  hint: string;
}> = [
  {
    value: "fixed_2_5x",
    label: "2.5x Nativo (Máxima Pureza)",
    badge: "1800x1200 · 640x960",
    hint: "Lienzo nativo 2.5x en todos los planos con paridad bit-a-bit de referencia.",
  },
  {
    value: "adaptive_2x_2_5x",
    label: "Adaptativo 2.0x/2.5x (-20% a -35% tiempo/USD)",
    badge: "FASE A+ · CORTE REAL",
    hint: "Enruta humo oscuro/planos abiertos a 2.0x (1440x960 → 1800x1200) y rostros/textura a 2.5x.",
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

const VAE_DECODER_BACKEND_OPTIONS: Array<{
  value: VaeDecoderBackend;
  label: string;
  badge: string;
  hint: string;
}> = [
  {
    value: "compiled_graph",
    label: "Nativo ComfyUI (Eager)",
    badge: "RECOMENDADO · RÁPIDO",
    hint: "Flujo nativo ComfyUI FP16 sin overhead de 29 submódulos compilados (usa VAE_ACCEL_MODE).",
  },
  {
    value: "tensorrt_fp16",
    label: "TensorRT 10.15.1.29 FP16 (Experimental)",
    badge: "EXPERIMENTAL · ONNX",
    hint: "Exporta ONNX opset=17 (solo Decoder) con compuerta PSNR >= 58 dB y respaldo a compiled.",
  },
];

const VAE_ACCEL_OPTIONS: Array<{
  value: VaeAccelMode;
  label: string;
  hint: string;
}> = [
  { value: "eager", label: "eager", hint: "Recomendado · Nativo sin overhead (~135s)" },
  { value: "compiled", label: "compiled", hint: "Opcional · torch.compile 29 submódulos" },
  { value: "compiled_graph", label: "compiled_graph", hint: "Opcional · Compile + Grafos CUDA" },
];

export function CloudRoutingDrawer({
  cloudProvider,
  onChangeCloudProvider,
  vsrRoutingMode,
  onChangeVsrRoutingMode,
  vaeDecoderBackend,
  onChangeVaeDecoderBackend,
  vaeAccelMode,
  onChangeVaeAccelMode,
  cpuOffloadMode,
  batchName,
  onChangeBatchName,
  maxUsdCap,
  onChangeMaxUsdCap,
  dispatchCloud,
  onToggleDispatchCloud,
  estimate,
}: CloudRoutingDrawerProps) {
  const [open, setOpen] = useState(false);

  const providerSummary =
    cloudProvider === "modal"
      ? "Modal Serverless"
      : cloudProvider === "nebius_ondemand"
      ? "Nebius On-Demand"
      : "Nebius Spot";
  const vsrSummary =
    vsrRoutingMode === "adaptive_2x_2_5x" ? "Adaptativo 2.0x/2.5x" : "2.5x Nativo";
  const cpuSummary = cpuOffloadMode === "daytona" ? "Daytona CPU" : "Local CPU";
  const accelSummary =
    vaeAccelMode === "eager"
      ? "Eager"
      : vaeAccelMode === "compiled"
      ? "Compiled"
      : "Compiled Graph";

  const compactSummary = `${providerSummary} · ${vsrSummary} · ${cpuSummary} · ${accelSummary}`;

  return (
    <CollapsibleDrawer
      open={open}
      onToggle={() => setOpen((prev) => !prev)}
      title="Parámetros avanzados de nube, VAE y guardias"
      subtitle={compactSummary}
      badge={<StatusBadge tone="neutral">ADR-10</StatusBadge>}
    >
      <div className="space-y-5">
        {/* Batch Name & Hard Budget Cap */}
        <div className="grid gap-3.5 sm:grid-cols-2">
          <label className="block">
            <span
              className="mb-1.5 block text-[11px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              Nombre del lote
            </span>
            <input
              type="text"
              value={batchName}
              onChange={(e) => onChangeBatchName(e.target.value)}
              className="studio-input text-xs"
            />
          </label>

          <label className="block">
            <span
              className="mb-1.5 block text-[11px] font-medium"
              style={{ color: "var(--text-secondary)" }}
            >
              Tope del lote (max_usd_cap)
            </span>
            <input
              type="number"
              step="0.10"
              min="0.05"
              value={maxUsdCap}
              onChange={(e) => onChangeMaxUsdCap(Number(e.target.value) || 0.05)}
              className="studio-input font-mono-tabular text-xs"
            />
          </label>
        </div>

        {/* VSR Adaptive Routing (ADR-10 Phase A+) */}
        <div>
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span
              className="font-display text-xs font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              Enrutamiento VSR (ADR-10 Fase A+)
            </span>
            <span
              className="font-mono-tabular text-[10px]"
              style={{ color: "var(--text-muted)" }}
            >
              Salida uniforme 1800x1200
            </span>
          </div>
          <div className="grid gap-2.5 sm:grid-cols-2">
            {VSR_ROUTING_OPTIONS.map((opt) => {
              const active = vsrRoutingMode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => onChangeVsrRoutingMode(opt.value)}
                  className={`cursor-pointer rounded-2xl p-3 text-left ${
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
                    <StatusBadge tone={active ? "ok" : "neutral"}>
                      {opt.badge}
                    </StatusBadge>
                  </div>
                  <p
                    className="mt-1.5 text-[10px] leading-relaxed"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    {opt.hint}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Legacy Cloud Backend Arbitrage (Modal vs Nebius) */}
        <div>
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span
              className="font-display text-xs font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              Backend Cloud legado (ADR-10 Fase C)
            </span>
            <StatusBadge tone="accent">
              {(estimate?.cloud_comparison?.recommended_provider ?? "modal") === "modal"
                ? "RECOMENDADO: MODAL"
                : "COTIZACIÓN: NEBIUS + R2"}
            </StatusBadge>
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
                  onClick={() => onChangeCloudProvider(opt.value)}
                  className={`cursor-pointer rounded-2xl p-3 text-left ${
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
                    {isRecommended && <StatusBadge tone="ok">OPT</StatusBadge>}
                  </div>
                  <div
                    className="mt-1 font-mono-tabular text-[10px] font-semibold"
                    style={{
                      color: active ? "var(--accent-cyan)" : "var(--accent-blue)",
                    }}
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
            <p
              className="mt-2 rounded-xl px-3 py-2 text-[11px]"
              style={{
                background: "var(--glass-track-bg)",
                color: "var(--text-secondary)",
              }}
            >
              {estimate.cloud_comparison.recommendation_reason}
            </p>
          )}
        </div>

        {/* VAE Decoder Backend */}
        <div>
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span
              className="font-display text-xs font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              VAE Decoder Backend (ADR-10 Fase B)
            </span>
            <span
              className="font-mono-tabular text-[10px]"
              style={{ color: "var(--text-muted)" }}
            >
              Reversión instantánea
            </span>
          </div>
          <div className="grid gap-2.5 sm:grid-cols-2">
            {VAE_DECODER_BACKEND_OPTIONS.map((opt) => {
              const active = vaeDecoderBackend === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => onChangeVaeDecoderBackend(opt.value)}
                  className={`cursor-pointer rounded-2xl p-3 text-left ${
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
                    <StatusBadge tone={active ? "ok" : "neutral"}>
                      {opt.badge}
                    </StatusBadge>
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

        {/* VAE_ACCEL_MODE */}
        <div>
          <div className="mb-2 flex items-center justify-between gap-2">
            <span
              className="font-display text-xs font-semibold"
              style={{ color: "var(--text-strong)" }}
            >
              Aceleración Causal 3D VAE (VAE_ACCEL_MODE)
            </span>
            <span
              className="font-mono-tabular text-[10px]"
              style={{ color: "var(--text-muted)" }}
            >
              Mega-Cache + Grafos CUDA
            </span>
          </div>
          <div className="segmented-track grid w-full grid-cols-1 gap-1 sm:grid-cols-3">
            {VAE_ACCEL_OPTIONS.map((opt) => {
              const active = vaeAccelMode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => onChangeVaeAccelMode(opt.value)}
                  className={`segmented-item flex flex-col items-center px-2 py-1.5 text-center ${
                    active ? "segmented-item-active" : ""
                  }`}
                >
                  <span className="font-mono-tabular text-[11px] font-semibold">
                    {opt.label}
                  </span>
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

        {/* Dispatch Modal Cloud Switch */}
        <div
          className="flex items-center justify-between gap-4 rounded-2xl p-3.5"
          style={{
            background: "var(--glass-track-bg)",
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
            aria-label="Despachar en Modal Cloud"
            aria-checked={dispatchCloud}
            data-checked={dispatchCloud ? "true" : "false"}
            onClick={onToggleDispatchCloud}
            className="studio-switch"
          >
            <span className="studio-switch-thumb" />
          </button>
        </div>
      </div>
    </CollapsibleDrawer>
  );
}
