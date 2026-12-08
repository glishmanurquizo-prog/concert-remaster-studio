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
    } catch (err) {
      setTestResult({
        ok: false,
        detail: err instanceof Error ? err.message : "Error de prueba Modal",
      });
    } finally {
      setBusy(false);
    }
  };

  const credList = status ? Object.values(status.credentials) : [];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
      <div className="w-full max-w-lg rounded-md border border-slate-700 bg-[#10141c] shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div>
            <h3 className="text-sm font-bold uppercase tracking-wider text-slate-100">
              Boveda Local Cifrada (Windows DPAPI + Fernet)
            </h3>
            <p className="text-[11px] text-slate-400">
              Secretos cifrados en vault.enc; nunca se exponen en texto plano ni en logs.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="cursor-pointer rounded border border-slate-700 px-2 py-1 text-xs text-slate-400 hover:text-white"
          >
            Cerrar
          </button>
        </div>

        <div className="space-y-4 p-5">
          <div className="grid grid-cols-2 gap-2">
            {credList.map((item) => (
              <div
                key={item.key}
                className="rounded border border-slate-800 bg-[#0b0e14] p-2.5 text-xs"
              >
                <div className="font-mono-tabular text-[10px] text-slate-400">{item.key}</div>
                <div className="mt-1 flex items-center justify-between">
                  <span
                    className={`font-semibold ${
                      item.configured ? "text-emerald-400" : "text-slate-500"
                    }`}
                  >
                    {item.configured ? "Configurado" : "No configurado"}
                  </span>
                  <span className="font-mono-tabular text-[11px] text-slate-300">
                    {item.masked_suffix || "--"}
                  </span>
                </div>
              </div>
            ))}
          </div>

          {status?.modal_fallback_toml && (
            <div className="rounded border border-slate-800 bg-slate-900/60 px-3 py-2 text-[11px] text-slate-300">
              Respaldo detectado en ~/.modal.toml (se usara si la boveda Modal esta vacia).
            </div>
          )}

          <form onSubmit={handleSave} className="space-y-3 text-xs">
            <div>
              <label className="mb-1 block text-[11px] uppercase text-slate-400">
                MODAL_TOKEN_ID
              </label>
              <input
                type="password"
                value={tokenId}
                onChange={(e) => setTokenId(e.target.value)}
                placeholder="ak-..."
                autoComplete="off"
                className="w-full rounded border border-slate-700 bg-[#090c11] px-2.5 py-1.5 font-mono-tabular text-slate-100"
              />
            </div>

            <div>
              <label className="mb-1 block text-[11px] uppercase text-slate-400">
                MODAL_TOKEN_SECRET
              </label>
              <input
                type="password"
                value={tokenSecret}
                onChange={(e) => setTokenSecret(e.target.value)}
                placeholder="as-..."
                autoComplete="off"
                className="w-full rounded border border-slate-700 bg-[#090c11] px-2.5 py-1.5 font-mono-tabular text-slate-100"
              />
            </div>

            <div>
              <label className="mb-1 block text-[11px] uppercase text-slate-400">
                HF_TOKEN (Opcional)
              </label>
              <input
                type="password"
                value={hfToken}
                onChange={(e) => setHfToken(e.target.value)}
                placeholder="hf_..."
                autoComplete="off"
                className="w-full rounded border border-slate-700 bg-[#090c11] px-2.5 py-1.5 font-mono-tabular text-slate-100"
              />
            </div>

            {testResult && (
              <div
                className={`rounded border p-2.5 text-xs ${
                  testResult.ok
                    ? "border-emerald-700 bg-emerald-950/60 text-emerald-200"
                    : "border-rose-700 bg-rose-950/60 text-rose-200"
                }`}
              >
                {testResult.detail}
              </div>
            )}

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                disabled={busy}
                onClick={handleTest}
                className="cursor-pointer rounded border border-slate-600 bg-slate-800 px-3 py-1.5 font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
              >
                Probar Conexion Modal
              </button>
              <button
                type="submit"
                disabled={busy || (!tokenId.trim() && !tokenSecret.trim() && !hfToken.trim())}
                className="cursor-pointer rounded bg-amber-500 px-4 py-1.5 font-bold text-slate-950 hover:bg-amber-400 disabled:opacity-40"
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
