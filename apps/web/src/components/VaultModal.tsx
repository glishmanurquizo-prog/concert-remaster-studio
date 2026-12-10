import { useState } from "react";
import type { VaultStatusResponse } from "../types/studio";

type VaultTab = "modal" | "nebius" | "r2";

export interface VaultSavePayload {
  MODAL_TOKEN_ID?: string;
  MODAL_TOKEN_SECRET?: string;
  HF_TOKEN?: string;
  NEBIUS_API_KEY?: string;
  NEBIUS_PROJECT_ID?: string;
  R2_ACCOUNT_ID?: string;
  R2_ACCESS_KEY_ID?: string;
  R2_SECRET_ACCESS_KEY?: string;
  R2_BUCKET?: string;
}

interface VaultModalProps {
  open: boolean;
  status: VaultStatusResponse | null;
  onClose: () => void;
  onSave: (payload: VaultSavePayload) => Promise<void>;
  onTestModal: (payload: {
    token_id?: string;
    token_secret?: string;
  }) => Promise<{ ok: boolean; source: string; detail: string }>;
}

const TAB_KEYS: Record<VaultTab, string[]> = {
  modal: ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_TOKEN"],
  nebius: ["NEBIUS_API_KEY", "NEBIUS_PROJECT_ID"],
  r2: ["R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"],
};

const TAB_LABELS: Array<{ id: VaultTab; label: string; hint: string }> = [
  { id: "modal", label: "Modal / HF", hint: "Carril principal" },
  { id: "nebius", label: "Nebius AI Cloud", hint: "Fase C · RTX 6000" },
  { id: "r2", label: "Cloudflare R2", hint: "$0.00 egress" },
];

export function VaultModal({
  open,
  status,
  onClose,
  onSave,
  onTestModal,
}: VaultModalProps) {
  const [activeTab, setActiveTab] = useState<VaultTab>("modal");
  const [tokenId, setTokenId] = useState("");
  const [tokenSecret, setTokenSecret] = useState("");
  const [hfToken, setHfToken] = useState("");
  const [nebiusApiKey, setNebiusApiKey] = useState("");
  const [nebiusProjectId, setNebiusProjectId] = useState("");
  const [r2AccountId, setR2AccountId] = useState("");
  const [r2AccessKeyId, setR2AccessKeyId] = useState("");
  const [r2SecretAccessKey, setR2SecretAccessKey] = useState("");
  const [r2Bucket, setR2Bucket] = useState("");
  const [busy, setBusy] = useState(false);
  const [shakeKey, setShakeKey] = useState(0);
  const [testResult, setTestResult] = useState<{
    ok: boolean;
    detail: string;
  } | null>(null);

  if (!open) return null;

  const hasAnyDraft = Boolean(
    tokenId.trim() ||
      tokenSecret.trim() ||
      hfToken.trim() ||
      nebiusApiKey.trim() ||
      nebiusProjectId.trim() ||
      r2AccountId.trim() ||
      r2AccessKeyId.trim() ||
      r2SecretAccessKey.trim() ||
      r2Bucket.trim()
  );

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setTestResult(null);
    try {
      const updates: VaultSavePayload = {};
      if (tokenId.trim()) updates.MODAL_TOKEN_ID = tokenId.trim();
      if (tokenSecret.trim()) updates.MODAL_TOKEN_SECRET = tokenSecret.trim();
      if (hfToken.trim()) updates.HF_TOKEN = hfToken.trim();
      if (nebiusApiKey.trim()) updates.NEBIUS_API_KEY = nebiusApiKey.trim();
      if (nebiusProjectId.trim()) updates.NEBIUS_PROJECT_ID = nebiusProjectId.trim();
      if (r2AccountId.trim()) updates.R2_ACCOUNT_ID = r2AccountId.trim();
      if (r2AccessKeyId.trim()) updates.R2_ACCESS_KEY_ID = r2AccessKeyId.trim();
      if (r2SecretAccessKey.trim()) updates.R2_SECRET_ACCESS_KEY = r2SecretAccessKey.trim();
      if (r2Bucket.trim()) updates.R2_BUCKET = r2Bucket.trim();
      await onSave(updates);
      setTokenId("");
      setTokenSecret("");
      setHfToken("");
      setNebiusApiKey("");
      setNebiusProjectId("");
      setR2AccountId("");
      setR2AccessKeyId("");
      setR2SecretAccessKey("");
      setR2Bucket("");
    } catch {
      setShakeKey((k) => k + 1);
    } finally {
      setBusy(false);
    }
  };

  const handleTest = async () => {
    setBusy(true);
    setTestResult(null);
    try {
      const res = await onTestModal({
        token_id: tokenId.trim() || undefined,
        token_secret: tokenSecret.trim() || undefined,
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

  const tabCredList = TAB_KEYS[activeTab]
    .map((key) => status?.credentials?.[key])
    .filter((item): item is NonNullable<typeof item> => Boolean(item));

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: "var(--modal-scrim)", backdropFilter: "blur(10px)" }}
    >
      <div
        key={shakeKey}
        className={`glass-panel w-full max-w-xl rounded-3xl ${
          shakeKey > 0 ? "lock-shake" : "section-enter"
        }`}
      >
        <div className="top-accent-bar-modal" />
        <div className="p-6">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h3
                className="font-display text-base font-bold"
                style={{ color: "var(--text-strong)" }}
              >
                Boveda Cifrada Windows DPAPI + Fernet
              </h3>
              <p className="mt-0.5 text-xs" style={{ color: "var(--text-secondary)" }}>
                Credenciales cifradas en vault.enc; inyeccion exclusiva por env= y enmascarado estricto en GET.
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

          {/* Provider Tabs */}
          <div className="segmented-track mt-4 grid w-full grid-cols-3 gap-1">
            {TAB_LABELS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => {
                    setActiveTab(tab.id);
                    setTestResult(null);
                  }}
                  className={`segmented-item flex flex-col items-center px-2 py-1.5 text-center ${
                    active ? "segmented-item-active" : ""
                  }`}
                >
                  <span className="font-display text-xs font-semibold">{tab.label}</span>
                  <span
                    className="mt-0.5 font-mono-tabular text-[9px]"
                    style={{ color: active ? "var(--accent-cyan)" : "var(--text-muted)" }}
                  >
                    {tab.hint}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Masked Status Cards for Active Provider */}
          <div className="mt-4 grid grid-cols-2 gap-2.5">
            {tabCredList.map((item) => (
              <div key={item.key} className="glass-card rounded-2xl p-3 text-xs">
                <div
                  className="font-mono-tabular text-[10px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  {item.key}
                </div>
                <div className="mt-1 flex items-center justify-between">
                  <span
                    className="font-medium"
                    style={{
                      color: item.configured ? "var(--accent-cyan)" : "var(--text-muted)",
                    }}
                  >
                    {item.configured ? "Configurado" : "Pendiente"}
                  </span>
                  <span
                    className="font-mono-tabular text-[11px]"
                    style={{ color: "var(--text-strong)" }}
                  >
                    {item.masked_suffix || "--"}
                  </span>
                </div>
              </div>
            ))}
          </div>

          {activeTab === "modal" && status?.modal_fallback_toml && (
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

          <form onSubmit={handleSave} className="mt-4 space-y-3 text-xs">
            {activeTab === "modal" && (
              <>
                <div>
                  <label
                    className="mb-1 block text-[11px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    MODAL_TOKEN_ID
                  </label>
                  <input
                    type="password"
                    value={tokenId}
                    onChange={(e) => setTokenId(e.target.value)}
                    placeholder="ak-..."
                    autoComplete="off"
                    className="studio-input font-mono-tabular text-xs"
                  />
                </div>

                <div>
                  <label
                    className="mb-1 block text-[11px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    MODAL_TOKEN_SECRET
                  </label>
                  <input
                    type="password"
                    value={tokenSecret}
                    onChange={(e) => setTokenSecret(e.target.value)}
                    placeholder="as-..."
                    autoComplete="off"
                    className="studio-input font-mono-tabular text-xs"
                  />
                </div>

                <div>
                  <label
                    className="mb-1 block text-[11px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    HF_TOKEN (Opcional)
                  </label>
                  <input
                    type="password"
                    value={hfToken}
                    onChange={(e) => setHfToken(e.target.value)}
                    placeholder="hf_..."
                    autoComplete="off"
                    className="studio-input font-mono-tabular text-xs"
                  />
                </div>
              </>
            )}

            {activeTab === "nebius" && (
              <>
                <div>
                  <label
                    className="mb-1 block text-[11px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    NEBIUS_API_KEY
                  </label>
                  <input
                    type="password"
                    value={nebiusApiKey}
                    onChange={(e) => setNebiusApiKey(e.target.value)}
                    placeholder="nb-..."
                    autoComplete="off"
                    className="studio-input font-mono-tabular text-xs"
                  />
                </div>

                <div>
                  <label
                    className="mb-1 block text-[11px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    NEBIUS_PROJECT_ID
                  </label>
                  <input
                    type="text"
                    value={nebiusProjectId}
                    onChange={(e) => setNebiusProjectId(e.target.value)}
                    placeholder="project-e00..."
                    autoComplete="off"
                    className="studio-input font-mono-tabular text-xs"
                  />
                </div>

                <div
                  className="rounded-2xl px-3.5 py-2 text-[11px]"
                  style={{
                    background: "var(--glass-card-bg)",
                    border: "1px solid var(--border-subtle)",
                    color: "var(--text-secondary)",
                  }}
                >
                  Politica ADR-10 Fase C: gpu-rtx6000-a (Ubuntu 24.04 CUDA 13.0), Spot acotado &lt;= $1.35/h y DELETE estricto en Kill-Switch.
                </div>
              </>
            )}

            {activeTab === "r2" && (
              <>
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label
                      className="mb-1 block text-[11px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      R2_ACCOUNT_ID
                    </label>
                    <input
                      type="text"
                      value={r2AccountId}
                      onChange={(e) => setR2AccountId(e.target.value)}
                      placeholder="32-char Cloudflare account ID"
                      autoComplete="off"
                      className="studio-input font-mono-tabular text-xs"
                    />
                  </div>
                  <div>
                    <label
                      className="mb-1 block text-[11px] font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      R2_BUCKET
                    </label>
                    <input
                      type="text"
                      value={r2Bucket}
                      onChange={(e) => setR2Bucket(e.target.value)}
                      placeholder="concert-remaster-work"
                      autoComplete="off"
                      className="studio-input font-mono-tabular text-xs"
                    />
                  </div>
                </div>

                <div>
                  <label
                    className="mb-1 block text-[11px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    R2_ACCESS_KEY_ID
                  </label>
                  <input
                    type="password"
                    value={r2AccessKeyId}
                    onChange={(e) => setR2AccessKeyId(e.target.value)}
                    placeholder="r2_..."
                    autoComplete="off"
                    className="studio-input font-mono-tabular text-xs"
                  />
                </div>

                <div>
                  <label
                    className="mb-1 block text-[11px] font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    R2_SECRET_ACCESS_KEY
                  </label>
                  <input
                    type="password"
                    value={r2SecretAccessKey}
                    onChange={(e) => setR2SecretAccessKey(e.target.value)}
                    placeholder="Secreto S3 Cloudflare R2"
                    autoComplete="off"
                    className="studio-input font-mono-tabular text-xs"
                  />
                </div>
              </>
            )}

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
              {activeTab === "modal" && (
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
        </div>
      </div>
    </div>
  );
}
