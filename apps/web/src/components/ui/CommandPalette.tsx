import { useEffect, useMemo, useRef, useState } from "react";

export interface CommandAction {
  id: string;
  title: string;
  subtitle?: string;
  category: "Navegación" | "Cloud y FinOps" | "Operaciones" | "Sistema";
  shortcut?: string;
  keywords?: string[];
  tone?: "default" | "critical";
  disabled?: boolean;
  onExecute: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  actions: CommandAction[];
  onClose: () => void;
}

function normalizeText(value: string): string {
  return value
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");
}

function fuzzyScore(query: string, target: string): number {
  if (!query) return 1;
  const q = normalizeText(query);
  const t = normalizeText(target);
  const directIdx = t.indexOf(q);
  if (directIdx !== -1) {
    return 100 - directIdx;
  }
  let qi = 0;
  let score = 0;
  for (let ti = 0; ti < t.length && qi < q.length; ti += 1) {
    if (t[ti] === q[qi]) {
      score += 2;
      qi += 1;
    }
  }
  return qi === q.length ? score : 0;
}

export function CommandPalette({ open, actions, onClose }: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setQuery("");
    setSelectedIndex(0);
    inputRef.current?.focus();
  }, [open]);

  const filtered = useMemo(() => {
    const trimmed = query.trim();
    if (!trimmed) return actions;
    return actions
      .map((action) => {
        const haystack = [
          action.title,
          action.subtitle ?? "",
          action.category,
          ...(action.keywords ?? []),
        ].join(" ");
        return { action, score: fuzzyScore(trimmed, haystack) };
      })
      .filter((item) => item.score > 0)
      .sort((a, b) => b.score - a.score)
      .map((item) => item.action);
  }, [actions, query]);

  useEffect(() => {
    if (selectedIndex >= filtered.length) {
      setSelectedIndex(0);
    }
  }, [filtered.length, selectedIndex]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key === "ArrowDown") {
        e.preventDefault();
        setSelectedIndex((prev) => (filtered.length === 0 ? 0 : (prev + 1) % filtered.length));
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        setSelectedIndex((prev) =>
          filtered.length === 0 ? 0 : (prev - 1 + filtered.length) % filtered.length
        );
        return;
      }
      if (e.key === "Enter" && filtered[selectedIndex] && !filtered[selectedIndex].disabled) {
        e.preventDefault();
        const chosen = filtered[selectedIndex];
        onClose();
        chosen.onExecute();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, filtered, selectedIndex, onClose]);

  // Instant 0ms open/close — no entrance or exit animations
  if (!open) return null;

  return (
    <div
      className="studio-scrim fixed inset-0 z-50 flex items-start justify-center px-4 pt-[12vh]"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Paleta de Comandos"
        className="glass-popover w-full max-w-xl overflow-hidden rounded-2xl"
      >
        <div className="top-accent-bar" />
        <div
          className="flex items-center gap-2.5 border-b px-4 py-3"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <svg
            viewBox="0 0 24 24"
            className="h-4 w-4 shrink-0"
            style={{ color: "var(--accent-cyan)" }}
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <circle cx="11" cy="11" r="7" />
            <path d="M20 20l-3.5-3.5" />
          </svg>
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedIndex(0);
            }}
            placeholder="Buscar vista, proveedor, bóveda o acción de cabina..."
            className="w-full bg-transparent text-xs outline-none"
            style={{ color: "var(--text-strong)" }}
          />
          <span className="kbd-chip shrink-0">ESC</span>
        </div>

        <div className="max-h-[340px] overflow-y-auto p-2">
          {filtered.length === 0 ? (
            <div className="py-10 text-center text-xs" style={{ color: "var(--text-muted)" }}>
              Sin comandos coincidentes para &ldquo;{query}&rdquo;.
            </div>
          ) : (
            <ul className="space-y-1" role="listbox">
              {filtered.map((action, idx) => {
                const isSelected = idx === selectedIndex;
                const isCritical = action.tone === "critical";
                return (
                  <li key={action.id} role="option" aria-selected={isSelected}>
                    <button
                      type="button"
                      disabled={action.disabled}
                      onMouseEnter={() => setSelectedIndex(idx)}
                      onClick={() => {
                        onClose();
                        action.onExecute();
                      }}
                      className="flex w-full cursor-pointer items-center justify-between gap-3 rounded-xl px-3 py-2 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-45"
                      style={{
                        background: isSelected
                          ? isCritical
                            ? "var(--inverse-bg)"
                            : "var(--glass-card-active-bg)"
                          : "transparent",
                        border: isSelected
                          ? isCritical
                            ? "1px solid var(--inverse-border)"
                            : "1px solid var(--glass-card-active-border)"
                          : "1px solid transparent",
                        color:
                          isSelected && isCritical
                            ? "var(--inverse-fg)"
                            : "var(--text-strong)",
                      }}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="font-display truncate text-xs font-semibold">
                            {action.title}
                          </span>
                          <span
                            className="rounded px-1.5 py-0.5 font-mono-tabular text-[9px] uppercase"
                            style={{
                              background:
                                isSelected && isCritical
                                  ? "rgba(128,128,128,0.22)"
                                  : "var(--glass-track-bg)",
                              color:
                                isSelected && isCritical
                                  ? "var(--inverse-fg)"
                                  : "var(--text-muted)",
                            }}
                          >
                            {action.category}
                          </span>
                        </div>
                        {action.subtitle && (
                          <p
                            className="mt-0.5 truncate text-[11px]"
                            style={{
                              color:
                                isSelected && isCritical
                                  ? "var(--inverse-fg)"
                                  : "var(--text-muted)",
                              opacity: isSelected && isCritical ? 0.82 : 1,
                            }}
                          >
                            {action.subtitle}
                          </p>
                        )}
                      </div>

                      {action.shortcut && (
                        <span className="kbd-chip shrink-0">{action.shortcut}</span>
                      )}
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <div
          className="flex items-center justify-between border-t px-4 py-2 font-mono-tabular text-[10px]"
          style={{
            borderColor: "var(--border-subtle)",
            color: "var(--text-muted)",
          }}
        >
          <span>Flechas para navegar · Enter para ejecutar</span>
          <span>Cabina v3</span>
        </div>
      </div>
    </div>
  );
}
