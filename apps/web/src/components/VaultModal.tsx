import { useState } from "react";
import type { VaultStatusResponse } from "../types/studio";

interface VaultModalProps {
  open: boolean;
  status: VaultStatusResponse | null;
  onClose: () => void;
  onSave: (payload: {
    MODAL_TOKEN_ID?: string;
    MODAL_TOKEN_SECRET?: string;
    HF_TOKEN?: string;
  }) => Promise<void>;
  onTestModal: (payload: {
    token_id?: string;
    token_secret?: string;
  }) => Promise<{ ok: boolean; source: string; detail: string }>;
}

export function VaultModal({
  open,
  status,
  onClose,
  onSave,
  onTestModal,
}: VaultModalProps) {
  const [tokenId, setTokenId] = useState("");
  const [tokenSecret, setTokenSecret] = useState("");
  const [hfToken, setHfToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [shakeKey, setShakeKey] = useState(0);
  const [testResult, setTestResult] = useState<{
    ok: boolean;
    detail: string;
  } | null>(null);

  if (!open) return null;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setTestResult(null);
    try {
      const updates: Record<string, string> = {};
      if (tokenId.trim()) updates.MODAL_TOKEN_ID = tokenId.trim();
      if (tokenSecret.trim()) updates.MODAL_TOKEN_SECRET = tokenSecret.trim();
      if (hfToken.trim()) updates.HF_TOKEN = hfToken.trim();
      await onSave(updates);
      setTokenId("");
      setTokenSecret("");
      setHfToken("");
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

  const credList = status ? Object.values(status.credentials) : [];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: "var(--modal-scrim)", backdropFilter: "blur(10px)" }}
    >
      <div
        key={shakeKey}
        className={`glass-panel w-full max-w-lg rounded-3xl ${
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
                Credenciales cifradas en vault.enc; nunca expuestas en texto plano ni en logs.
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

          <div className="mt-4 grid grid-cols-2 gap-2.5">
            {credList.map((item) => (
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

          {status?.modal_fallback_toml && (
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
              <button
                type="button"
                disabled={busy}
                onClick={handleTest}
                className="btn-expressive h-10 px-4 text-xs"
              >
                Probar Conexion Modal
              </button>
              <button
                type="submit"
                disabled={busy || (!tokenId.trim() && !tokenSecret.trim() && !hfToken.trim())}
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
