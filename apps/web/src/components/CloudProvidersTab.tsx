import { useEffect, useState } from "react";
import type {
  CloudProviderState,
  CloudProviderUpdatePayload,
  MultiCloudProviderId,
} from "../types/studio";

interface CloudProvidersTabProps {
  providers: CloudProviderState[];
  onSaveProvider: (
    providerId: MultiCloudProviderId,
    payload: CloudProviderUpdatePayload
  ) => Promise<CloudProviderState>;
}

interface ProviderDraft {
  enabled: boolean;
  credits_total_usd: string;
  hard_cap_usd: string;
  expires_date: string;
  max_concurrency: string;
  priority_override: string;
}

const PROVIDER_ORDER: MultiCloudProviderId[] = [
  "modal",
  "lightning",
  "cerebrium",
  "daytona",
  "deepgram",
];

const PROVIDER_META: Record<
  MultiCloudProviderId,
  { name: string; tag: string; role: string }
> = {
  modal: {
    name: "Modal",
    tag: "MOD",
    role: "RTX PRO 6000 · Carril base",
  },
  lightning: {
    name: "Lightning AI",
    tag: "LGT",
    role: "RTX PRO 6000 · 2.5x",
  },
  cerebrium: {
    name: "Cerebrium",
    tag: "CRB",
    role: "L40S 48 GB · 2.0x adaptativo",
  },
  daytona: {
    name: "Daytona",
    tag: "DAY",
    role: "CPU 8 vCPU / 16 GB · Stage 1/3",
  },
  deepgram: {
    name: "Deepgram",
    tag: "DGP",
    role: "Nova-3 · Subtitulos SRT/VTT",
  },
};

function isoToDateInput(iso: string | null): string {
  if (!iso) return "";
  const match = iso.match(/^(\d{4}-\d{2}-\d{2})/);
  return match ? match[1] : "";
}

function dateInputToIso(dateStr: string): string | null {
  const trimmed = dateStr.trim();
  if (!trimmed) return null;
  if (/^\d{4}-\d{2}-\d{2}$/.test(trimmed)) {
    return `${trimmed}T23:59:59Z`;
  }
  return trimmed;
}

function buildDraft(p: CloudProviderState): ProviderDraft {
  return {
    enabled: Boolean(p.enabled),
    credits_total_usd: String(Number(p.credits_total_usd ?? 0)),
    hard_cap_usd: String(Number(p.hard_cap_usd ?? 0)),
    expires_date: isoToDateInput(p.expires_at),
    max_concurrency: String(Math.max(1, Math.trunc(p.max_concurrency ?? 1))),
    priority_override:
      p.priority_override === null || p.priority_override === undefined
        ? ""
        : String(p.priority_override),
  };
}

export function CloudProvidersTab({
  providers,
  onSaveProvider,
}: CloudProvidersTabProps) {
  const [drafts, setDrafts] = useState<Record<string, ProviderDraft>>({});
  const [savingId, setSavingId] = useState<MultiCloudProviderId | null>(null);
  const [feedbackById, setFeedbackById] = useState<
    Record<string, { ok: boolean; text: string }>
  >({});

  useEffect(() => {
    const next: Record<string, ProviderDraft> = {};
    for (const p of providers) {
      next[p.provider_id] = buildDraft(p);
    }
    setDrafts(next);
  }, [providers]);

  const ordered = PROVIDER_ORDER.map((id) =>
    providers.find((p) => p.provider_id === id)
  ).filter((p): p is CloudProviderState => Boolean(p));

  const updateField = (
    id: MultiCloudProviderId,
    patch: Partial<ProviderDraft>
  ) => {
    setDrafts((prev) => ({
      ...prev,
      [id]: { ...(prev[id] ?? {
        enabled: false,
        credits_total_usd: "0",
        hard_cap_usd: "0",
        expires_date: "",
        max_concurrency: "1",
        priority_override: "",
      }), ...patch },
    }));
  };

  const handleSave = async (provider: CloudProviderState) => {
    const id = provider.provider_id;
    const draft = drafts[id];
    if (!draft) return;

    const total = Number(draft.credits_total_usd);
    const hardCap = Number(draft.hard_cap_usd);
    const concurrency = Number.parseInt(draft.max_concurrency, 10);
    const priorityRaw = draft.priority_override.trim();
    const priority =
      priorityRaw === "" ? null : Number.parseInt(priorityRaw, 10);

    if (!Number.isFinite(total) || total < 0) {
      setFeedbackById((prev) => ({
        ...prev,
        [id]: { ok: false, text: "Saldo total invalido (>= 0)." },
      }));
      return;
    }
    if (!Number.isFinite(hardCap) || hardCap < 0) {
      setFeedbackById((prev) => ({
        ...prev,
        [id]: { ok: false, text: "Tope duro invalido (>= 0)." },
      }));
      return;
    }
    if (!Number.isInteger(concurrency) || concurrency < 1) {
      setFeedbackById((prev) => ({
        ...prev,
        [id]: { ok: false, text: "Concurrencia debe ser un entero >= 1." },
      }));
      return;
    }
    if (priority !== null && !Number.isInteger(priority)) {
      setFeedbackById((prev) => ({
        ...prev,
        [id]: { ok: false, text: "Prioridad debe ser un entero o vacio." },
      }));
      return;
    }

    setSavingId(id);
    setFeedbackById((prev) => {
      const copy = { ...prev };
      delete copy[id];
      return copy;
    });

    try {
      await onSaveProvider(id, {
        enabled: draft.enabled,
        credits_total_usd: total,
        hard_cap_usd: hardCap,
        expires_at: dateInputToIso(draft.expires_date),
        max_concurrency: concurrency,
        priority_override: priority,
      });
      setFeedbackById((prev) => ({
        ...prev,
        [id]: { ok: true, text: "Politica FinOps guardada en SQLite." },
      }));
    } catch (err) {
      setFeedbackById((prev) => ({
        ...prev,
        [id]: {
          ok: false,
          text:
            err instanceof Error
              ? err.message
              : "No se pudo guardar el proveedor.",
        },
      }));
    } finally {
      setSavingId(null);
    }
  };

  if (ordered.length === 0) {
    return (
      <div
        className="glass-card mt-4 rounded-2xl p-4 text-xs"
        style={{ color: "var(--text-secondary)" }}
      >
        Sin registros de proveedores en `/api/cloud/providers`. Verifica la conexion con el backend local.
      </div>
    );
  }

  return (
    <div className="mt-4 max-h-[58vh] space-y-3 overflow-y-auto pr-1">
      {ordered.map((provider) => {
        const id = provider.provider_id;
        const meta = PROVIDER_META[id];
        const draft = drafts[id] ?? buildDraft(provider);
        const capReference =
          provider.hard_cap_usd > 0
            ? provider.hard_cap_usd
            : provider.credits_total_usd;
        const usedRatio =
          capReference > 0
            ? Math.min(100, Math.max(0, (provider.credits_used_usd / capReference) * 100))
            : 0;
        const expiringSoon =
          provider.expired ||
          (provider.days_to_expiration !== null &&
            provider.days_to_expiration <= 14);
        const fb = feedbackById[id];

        return (
          <div key={id} className="glass-card rounded-2xl p-3.5 text-xs">
            {/* Header Row */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2">
                <span
                  className="rounded-md px-1.5 py-0.5 font-mono-tabular text-[10px] font-bold"
                  style={{
                    background: "var(--accent-soft-bg)",
                    color: "var(--accent-blue)",
                    border: "1px solid var(--border-accent)",
                  }}
                >
                  [{meta.tag}]
                </span>
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span
                      className="font-display text-xs font-bold"
                      style={{ color: "var(--text-strong)" }}
                    >
                      {meta.name}
                    </span>
                    <span
                      className="rounded-full px-2 py-0.5 font-mono-tabular text-[10px]"
                      style={{
                        background: provider.configured
                          ? "var(--accent-cyan-soft-bg)"
                          : "var(--glass-track-bg)",
                        color: provider.configured
                          ? "var(--accent-cyan)"
                          : "var(--text-muted)",
                      }}
                    >
                      {provider.configured ? "Secreto OK" : "Sin secreto"}
                    </span>
                    {expiringSoon && (
                      <span
                        className="rounded-full px-2 py-0.5 font-mono-tabular text-[10px] font-semibold"
                        style={{
                          background: provider.expired
                            ? "var(--inverse-bg)"
                            : "var(--accent-indigo-soft-bg)",
                          color: provider.expired
                            ? "var(--inverse-fg)"
                            : "var(--accent-indigo)",
                          border: "1px solid var(--border-accent)",
                        }}
                      >
                        {provider.expired
                          ? "Vencido"
                          : `Vence en ${provider.days_to_expiration}d`}
                      </span>
                    )}
                    {!expiringSoon && provider.days_to_expiration !== null && (
                      <span
                        className="rounded-full px-2 py-0.5 font-mono-tabular text-[10px]"
                        style={{
                          background: "var(--glass-track-bg)",
                          color: "var(--text-secondary)",
                        }}
                      >
                        {provider.days_to_expiration}d restantes
                      </span>
                    )}
                  </div>
                  <div
                    className="text-[11px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {provider.gpu_model
                      ? `${provider.gpu_model}${provider.vram_gb ? ` · ${provider.vram_gb} GB` : ""}`
                      : meta.role}
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <span
                  className="font-mono-tabular text-[11px]"
                  style={{
                    color: draft.enabled
                      ? "var(--accent-cyan)"
                      : "var(--text-muted)",
                  }}
                >
                  {draft.enabled ? "Activo" : "Deshabilitado"}
                </span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={draft.enabled}
                  aria-label={`Activar o deshabilitar ${meta.name}`}
                  data-checked={draft.enabled ? "true" : "false"}
                  onClick={() => updateField(id, { enabled: !draft.enabled })}
                  className="studio-switch"
                >
                  <span className="studio-switch-thumb" />
                </button>
              </div>
            </div>

            {/* Credit Consumption Bar */}
            <div className="mt-3">
              <div className="flex items-center justify-between font-mono-tabular text-[10px]">
                <span style={{ color: "var(--text-secondary)" }}>
                  Usado ${provider.credits_used_usd.toFixed(2)} · Tope $
                  {provider.hard_cap_usd.toFixed(2)}
                </span>
                <span style={{ color: "var(--text-strong)" }}>
                  Restante ${provider.credits_remaining_usd.toFixed(2)} / $
                  {provider.credits_total_usd.toFixed(2)}
                </span>
              </div>
              <div
                className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full"
                style={{ background: "var(--glass-track-bg)" }}
              >
                <div
                  className="h-full rounded-full transition-all duration-200"
                  style={{
                    width: `${usedRatio}%`,
                    background:
                      usedRatio >= 85
                        ? "var(--accent-indigo)"
                        : "linear-gradient(90deg, var(--accent-blue) 0%, var(--accent-cyan) 100%)",
                  }}
                />
              </div>
            </div>

            {/* Direct Edit Grid */}
            <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-5">
              <div>
                <label
                  htmlFor={`cp-total-${id}`}
                  className="mb-1 block text-[10px] font-medium"
                  style={{ color: "var(--text-muted)" }}
                >
                  Saldo total ($)
                </label>
                <input
                  id={`cp-total-${id}`}
                  type="number"
                  min={0}
                  step="0.5"
                  value={draft.credits_total_usd}
                  onChange={(e) =>
                    updateField(id, { credits_total_usd: e.target.value })
                  }
                  className="studio-input h-8 px-2 py-1 font-mono-tabular text-[11px]"
                />
              </div>

              <div>
                <label
                  htmlFor={`cp-cap-${id}`}
                  className="mb-1 block text-[10px] font-medium"
                  style={{ color: "var(--text-muted)" }}
                >
                  Tope duro ($)
                </label>
                <input
                  id={`cp-cap-${id}`}
                  type="number"
                  min={0}
                  step="0.5"
                  value={draft.hard_cap_usd}
                  onChange={(e) =>
                    updateField(id, { hard_cap_usd: e.target.value })
                  }
                  className="studio-input h-8 px-2 py-1 font-mono-tabular text-[11px]"
                />
              </div>

              <div>
                <label
                  htmlFor={`cp-exp-${id}`}
                  className="mb-1 block text-[10px] font-medium"
                  style={{ color: "var(--text-muted)" }}
                >
                  Vencimiento
                </label>
                <input
                  id={`cp-exp-${id}`}
                  type="date"
                  value={draft.expires_date}
                  onChange={(e) =>
                    updateField(id, { expires_date: e.target.value })
                  }
                  className="studio-input h-8 px-2 py-1 font-mono-tabular text-[11px]"
                />
              </div>

              <div>
                <label
                  htmlFor={`cp-conc-${id}`}
                  className="mb-1 block text-[10px] font-medium"
                  style={{ color: "var(--text-muted)" }}
                >
                  Concurrencia
                </label>
                <input
                  id={`cp-conc-${id}`}
                  type="number"
                  min={1}
                  step={1}
                  value={draft.max_concurrency}
                  onChange={(e) =>
                    updateField(id, { max_concurrency: e.target.value })
                  }
                  className="studio-input h-8 px-2 py-1 font-mono-tabular text-[11px]"
                />
              </div>

              <div>
                <label
                  htmlFor={`cp-prio-${id}`}
                  className="mb-1 block text-[10px] font-medium"
                  style={{ color: "var(--text-muted)" }}
                >
                  Prioridad
                </label>
                <input
                  id={`cp-prio-${id}`}
                  type="number"
                  step={1}
                  placeholder="Auto"
                  value={draft.priority_override}
                  onChange={(e) =>
                    updateField(id, { priority_override: e.target.value })
                  }
                  className="studio-input h-8 px-2 py-1 font-mono-tabular text-[11px]"
                />
              </div>
            </div>

            <div className="mt-2.5 flex items-center justify-between gap-2">
              <span
                className="text-[11px]"
                style={{
                  color: fb
                    ? fb.ok
                      ? "var(--accent-cyan)"
                      : "var(--accent-indigo)"
                    : "var(--text-muted)",
                }}
              >
                {fb ? fb.text : "Cambios guardados por proveedor via PUT /api/cloud/providers."}
              </span>
              <button
                type="button"
                disabled={savingId === id}
                onClick={() => void handleSave(provider)}
                className="btn-expressive h-8 px-3 text-[11px]"
              >
                {savingId === id ? "Guardando..." : "Guardar"}
              </button>
            </div>
          </div>
        );
      })}
    </div>
  );
}
