import { useEffect, useState } from "react";
import { CloudProvidersTab } from "./CloudProvidersTab";
import type {
  CloudProviderState,
  CloudProviderUpdatePayload,
  MultiCloudProviderId,
  VaultStatusResponse,
} from "../types/studio";

export type VaultMainTab = "credentials" | "providers";

type CredentialGroup =
  | "modal"
  | "lightning"
  | "cerebrium"
  | "upcloud_s3"
  | "daytona"
  | "deepgram"
  | "legacy";

export interface VaultSavePayload {
  MODAL_TOKEN_ID?: string;
  MODAL_TOKEN_SECRET?: string;
  HF_TOKEN?: string;
  LIGHTNING_USER_ID?: string;
  LIGHTNING_API_KEY?: string;
  CEREBRIUM_API_KEY?: string;
  CEREBRIUM_SERVICE_ACCOUNT_TOKEN?: string;
  UPCLOUD_S3_ACCESS_KEY_ID?: string;
  UPCLOUD_S3_SECRET_ACCESS_KEY?: string;
  DAYTONA_API_KEY?: string;
  DEEPGRAM_API_KEY?: string;
  NEBIUS_API_KEY?: string;
  NEBIUS_PROJECT_ID?: string;
  R2_ACCOUNT_ID?: string;
  R2_ACCESS_KEY_ID?: string;
  R2_SECRET_ACCESS_KEY?: string;
  R2_BUCKET?: string;
}

interface VaultModalProps {
  open: boolean;
  initialTab?: VaultMainTab;
  status: VaultStatusResponse | null;
  providers: CloudProviderState[];
  onClose: () => void;
  onSave: (payload: VaultSavePayload) => Promise<void>;
  onSaveProvider: (
    providerId: MultiCloudProviderId,
    payload: CloudProviderUpdatePayload
  ) => Promise<CloudProviderState>;
  onTestModal: (payload: {
    token_id?: string;
    token_secret?: string;
  }) => Promise<{ ok: boolean; source: string; detail: string }>;
}

interface FieldSpec {
  key: keyof VaultSavePayload;
  label: string;
  placeholder: string;
  type: "password" | "text";
  badge?: string;
}

const GROUP_META: Array<{ id: CredentialGroup; label: string }> = [
  { id: "modal", label: "Modal / HF" },
  { id: "lightning", label: "Lightning AI" },
  { id: "cerebrium", label: "Cerebrium" },
  { id: "upcloud_s3", label: "UpCloud S3" },
  { id: "daytona", label: "Daytona" },
  { id: "deepgram", label: "Deepgram" },
  { id: "legacy", label: "Nebius / R2" },
];

const GROUP_FIELDS: Record<CredentialGroup, FieldSpec[]> = {
  modal: [
    { key: "MODAL_TOKEN_ID", label: "MODAL_TOKEN_ID", placeholder: "ak-...", type: "password" },
    { key: "MODAL_TOKEN_SECRET", label: "MODAL_TOKEN_SECRET", placeholder: "as-...", type: "password" },
    { key: "HF_TOKEN", label: "HF_TOKEN (Opcional)", placeholder: "hf_...", type: "password" },
  ],
  lightning: [
    { key: "LIGHTNING_USER_ID", label: "LIGHTNING_USER_ID", placeholder: "usr_...", type: "text" },
    { key: "LIGHTNING_API_KEY", label: "LIGHTNING_API_KEY", placeholder: "Clave API de Lightning AI", type: "password" },
  ],
  cerebrium: [
    { key: "CEREBRIUM_API_KEY", label: "CEREBRIUM_API_KEY", placeholder: "Clave de inferencia Cerebrium", type: "password" },
    {
      key: "CEREBRIUM_SERVICE_ACCOUNT_TOKEN",
      label: "CEREBRIUM_SERVICE_ACCOUNT_TOKEN",
      placeholder: "Token de cuenta de servicio (Kill-Switch verificable)",
      type: "password",
      badge: "Requerido para Kill-Switch",
    },
  ],
  upcloud_s3: [
    { key: "UPCLOUD_S3_ACCESS_KEY_ID", label: "UPCLOUD_S3_ACCESS_KEY_ID", placeholder: "Access key S3", type: "password" },
    { key: "UPCLOUD_S3_SECRET_ACCESS_KEY", label: "UPCLOUD_S3_SECRET_ACCESS_KEY", placeholder: "Secret key S3", type: "password" },
  ],
  daytona: [
    { key: "DAYTONA_API_KEY", label: "DAYTONA_API_KEY", placeholder: "Clave API de Daytona", type: "password" },
  ],
  deepgram: [
    { key: "DEEPGRAM_API_KEY", label: "DEEPGRAM_API_KEY", placeholder: "Clave API de Deepgram Nova-3", type: "password" },
  ],
  legacy: [
    { key: "NEBIUS_API_KEY", label: "NEBIUS_API_KEY", placeholder: "nb-...", type: "password" },
    { key: "NEBIUS_PROJECT_ID", label: "NEBIUS_PROJECT_ID", placeholder: "project-e00...", type: "text" },
    { key: "R2_ACCOUNT_ID", label: "R2_ACCOUNT_ID", placeholder: "Account ID Cloudflare (32 chars)", type: "text" },
    { key: "R2_BUCKET", label: "R2_BUCKET", placeholder: "concert-remaster-work", type: "text" },
    { key: "R2_ACCESS_KEY_ID", label: "R2_ACCESS_KEY_ID", placeholder: "r2_...", type: "password" },
    { key: "R2_SECRET_ACCESS_KEY", label: "R2_SECRET_ACCESS_KEY", placeholder: "Secreto S3 Cloudflare R2", type: "password" },
  ],
};

const GROUP_ENV_NOTES: Partial<Record<CredentialGroup, string>> = {
  lightning:
    "Configuracion no secreta leida por entorno: LIGHTNING_TEAMSPACE y LIGHTNING_IMAGE.",
  cerebrium:
    "Configuracion no secreta leida por entorno: CEREBRIUM_ENDPOINT (URL de la aplicacion). El token de cuenta de servicio es obligatorio para verificar apagado a cero en Kill-Switch.",
  upcloud_s3:
    "La boveda cifra solo claves S3. El backend lee endpoint y bucket por entorno: S3_ENDPOINT_URL, S3_BUCKET y S3_REGION (con STUDIO_ARTIFACT_STORE=upcloud_s3).",
  daytona:
    "Variable opcional no secreta leida por entorno: DAYTONA_IMAGE.",
};

export function VaultModal({
  open,
  initialTab = "credentials",
  status,
  providers,
  onClose,
  onSave,
  onSaveProvider,
  onTestModal,
}: VaultModalProps) {
  const [mainTab, setMainTab] = useState<VaultMainTab>(initialTab);
  const [activeGroup, setActiveGroup] = useState<CredentialGroup>("modal");
  const [draftValues, setDraftValues] = useState<Partial<Record<keyof VaultSavePayload, string>>>({});
  const [busy, setBusy] = useState(false);
  const [deletingKey, setDeletingKey] = useState<string | null>(null);
  const [shakeKey, setShakeKey] = useState(0);
  const [testResult, setTestResult] = useState<{
    ok: boolean;
    detail: string;
  } | null>(null);

  useEffect(() => {
    if (open) {
      setMainTab(initialTab);
      setTestResult(null);
    }
  }, [open, initialTab]);

  if (!open) return null;

  const activeFields = GROUP_FIELDS[activeGroup];
  const hasAnyDraft = Object.values(draftValues).some((v) => Boolean(v && v.trim()));

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setTestResult(null);
    try {
      const updates: VaultSavePayload = {};
      for (const [k, raw] of Object.entries(draftValues)) {
        const trimmed = (raw ?? "").trim();
        if (trimmed) {
          updates[k as keyof VaultSavePayload] = trimmed;
        }
      }
      await onSave(updates);
      setDraftValues({});
    } catch {
      setShakeKey((k) => k + 1);
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteSecret = async (key: keyof VaultSavePayload) => {
    setDeletingKey(key);
    setTestResult(null);
    try {
      await onSave({ [key]: "" });
    } catch {
      setShakeKey((k) => k + 1);
    } finally {
      setDeletingKey(null);
    }
  };

  const handleTest = async () => {
    setBusy(true);
    setTestResult(null);
    try {
      const res = await onTestModal({
        token_id: draftValues.MODAL_TOKEN_ID?.trim() || undefined,
        token_secret: draftValues.MODAL_TOKEN_SECRET?.trim() || undefined,
      });
      setTestResult({ ok: res.ok, detail: res.detail });
      if (!res.ok) setShakeKey((k) => k + 1);
    } catch (err) {
      setShakeKey((k) => k + 1);
      setTestResult({
        ok: false,
        detail: err instanceof Error ? err.message : "Error de autenticacion Modal",
      });
    } finally {
      setBusy(false);
    }
  };

  const expiringCount = providers.filter(
    (p) => p.enabled && (p.expired || (p.days_to_expiration !== null && p.days_to_expiration <= 14))
  ).length;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: "var(--modal-scrim)", backdropFilter: "blur(10px)" }}
    >
      <div
        key={shakeKey}
        role="dialog"
        aria-modal="true"
        aria-labelledby="vault-modal-title"
        className={`glass-panel w-full max-w-2xl rounded-3xl ${
          shakeKey > 0 ? "lock-shake" : "section-enter"
        }`}
      >
        <div className="top-accent-bar-modal" />
        <div className="p-6">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h3
                id="vault-modal-title"
                className="font-display text-base font-bold"
                style={{ color: "var(--text-strong)" }}
              >
                Boveda DPAPI y FinOps Multi-Cloud
              </h3>
              <p className="mt-0.5 text-xs" style={{ color: "var(--text-secondary)" }}>
                Secretos cifrados en vault.enc (solo sufijo enmascarado en GET) y control de saldos y vencimientos.
              </p>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="btn-expressive h-8 px-3 text-xs"
            >
              Cerrar
            </button>
          </div>

          {/* Primary 2-Tab Navigation */}
          <div className="segmented-track mt-4 grid w-full grid-cols-2 gap-1">
            <button
              type="button"
              onClick={() => {
                setMainTab("credentials");
                setTestResult(null);
              }}
              className={`segmented-item flex items-center justify-center gap-2 py-2 ${
                mainTab === "credentials" ? "segmented-item-active" : ""
              }`}
            >
              <span className="font-display text-xs font-semibold">
                Credenciales (DPAPI)
              </span>
            </button>

            <button
              type="button"
              onClick={() => {
                setMainTab("providers");
                setTestResult(null);
              }}
              className={`segmented-item flex items-center justify-center gap-2 py-2 ${
                mainTab === "providers" ? "segmented-item-active" : ""
              }`}
            >
              <span className="font-display text-xs font-semibold">
                Saldos y Vencimientos
              </span>
              {expiringCount > 0 && (
                <span
                  className="rounded-full px-1.5 py-0.5 font-mono-tabular text-[10px] font-semibold"
                  style={{
                    background: "var(--accent-indigo-soft-bg)",
                    color: "var(--accent-indigo)",
                  }}
                >
                  {expiringCount} aviso{expiringCount > 1 ? "s" : ""}
                </span>
              )}
            </button>
          </div>

          {mainTab === "providers" ? (
            <CloudProvidersTab
              providers={providers}
              onSaveProvider={onSaveProvider}
            />
          ) : (
            <>
              {/* Provider Credential Group Selector */}
              <div className="mt-4 flex flex-wrap gap-1.5">
                {GROUP_META.map((group) => {
                  const active = activeGroup === group.id;
                  const keys = GROUP_FIELDS[group.id];
                  const configuredCount = keys.filter(
                    (f) => status?.credentials?.[f.key]?.configured
                  ).length;
                  return (
                    <button
                      key={group.id}
                      type="button"
                      onClick={() => {
                        setActiveGroup(group.id);
                        setTestResult(null);
                      }}
                      className={`segmented-item flex items-center gap-1.5 px-2.5 py-1.5 text-[11px] ${
                        active ? "segmented-item-active" : ""
                      }`}
                    >
                      <span>{group.label}</span>
                      <span
                        className="font-mono-tabular text-[10px]"
                        style={{
                          color:
                            configuredCount > 0
                              ? "var(--accent-cyan)"
                              : "var(--text-muted)",
                        }}
                      >
                        {configuredCount}/{keys.length}
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Masked Status Cards for Active Group */}
              <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                {activeFields.map((field) => {
                  const item = status?.credentials?.[field.key];
                  const configured = Boolean(item?.configured);
                  return (
                    <div
                      key={field.key}
                      className="glass-card rounded-2xl p-3 text-xs"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className="truncate font-mono-tabular text-[10px]"
                          style={{ color: "var(--text-muted)" }}
                        >
                          {field.key}
                        </span>
                        {configured && (
                          <button
                            type="button"
                            disabled={deletingKey === field.key || busy}
                            onClick={() => void handleDeleteSecret(field.key)}
                            className="rounded-md px-1.5 py-0.5 text-[10px] font-medium transition-colors"
                            style={{
                              background: "var(--glass-track-bg)",
                              color: "var(--text-secondary)",
                            }}
                            title={`Eliminar ${field.key} de la boveda`}
                          >
                            {deletingKey === field.key ? "..." : "Eliminar"}
                          </button>
                        )}
                      </div>
                      <div className="mt-1 flex items-center justify-between">
                        <span
                          className="font-medium"
                          style={{
                            color: configured
                              ? "var(--accent-cyan)"
                              : "var(--text-muted)",
                          }}
                        >
                          {configured ? "Configurado" : "Pendiente"}
                        </span>
                        <span
                          className="font-mono-tabular text-[11px]"
                          style={{ color: "var(--text-strong)" }}
                        >
                          {item?.masked_suffix || "--"}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>

              {activeGroup === "modal" && status?.modal_fallback_toml && (
                <div
                  className="mt-3 rounded-2xl px-3.5 py-2 text-[11px]"
                  style={{
                    background: "var(--accent-soft-bg)",
                    border: "1px solid var(--border-subtle)",
                    color: "var(--text-primary)",
                  }}
                >
                  Respaldo ~/.modal.toml detectado para autenticacion local automatica.
                </div>
              )}

              {GROUP_ENV_NOTES[activeGroup] && (
                <div
                  className="mt-3 rounded-2xl px-3.5 py-2 text-[11px] leading-relaxed"
                  style={{
                    background: "var(--glass-card-bg)",
                    border: "1px solid var(--border-subtle)",
                    color: "var(--text-secondary)",
                  }}
                >
                  {GROUP_ENV_NOTES[activeGroup]}
                </div>
              )}

              <form onSubmit={handleSave} className="mt-4 space-y-3 text-xs">
                <div
                  className={
                    activeFields.length > 3
                      ? "grid gap-3 sm:grid-cols-2"
                      : "space-y-3"
                  }
                >
                  {activeFields.map((field) => (
                    <div key={field.key}>
                      <div className="mb-1 flex items-center justify-between gap-2">
                        <label
                          htmlFor={`vault-field-${field.key}`}
                          className="block text-[11px] font-medium"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {field.label}
                        </label>
                        {field.badge && (
                          <span
                            className="rounded-full px-2 py-0.5 font-mono-tabular text-[10px] font-semibold"
                            style={{
                              background: "var(--accent-indigo-soft-bg)",
                              color: "var(--accent-indigo)",
                            }}
                          >
                            {field.badge}
                          </span>
                        )}
                      </div>
                      <input
                        id={`vault-field-${field.key}`}
                        type={field.type}
                        value={draftValues[field.key] ?? ""}
                        onChange={(e) =>
                          setDraftValues((prev) => ({
                            ...prev,
                            [field.key]: e.target.value,
                          }))
                        }
                        placeholder={field.placeholder}
                        autoComplete="off"
                        className="studio-input font-mono-tabular text-xs"
                      />
                    </div>
                  ))}
                </div>

                {testResult && (
                  <div
                    className="rounded-2xl p-3 text-xs"
                    style={{
                      background: testResult.ok
                        ? "var(--accent-cyan-soft-bg)"
                        : "var(--accent-indigo-soft-bg)",
                      border: "1px solid var(--border-accent)",
                      color: "var(--text-strong)",
                    }}
                  >
                    {testResult.detail}
                  </div>
                )}

                <div className="flex justify-end gap-2.5 pt-2">
                  {activeGroup === "modal" && (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={handleTest}
                      className="btn-expressive h-10 px-4 text-xs"
                    >
                      Probar Conexion Modal
                    </button>
                  )}
                  <button
                    type="submit"
                    disabled={busy || !hasAnyDraft}
                    className="btn-gemini-shimmer h-10 px-4 text-xs"
                  >
                    Guardar Cifrado
                  </button>
                </div>
              </form>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
