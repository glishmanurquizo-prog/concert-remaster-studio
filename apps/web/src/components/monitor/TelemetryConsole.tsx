import { useEffect, useMemo, useRef } from "react";
import type { BatchDetail, LogEntry, LogTag } from "../../types/studio";

interface TelemetryConsoleProps {
  logs: LogEntry[];
  activeBatch: BatchDetail | null;
  activeTag: LogTag;
  onChangeTag: (tag: LogTag) => void;
}

const LOG_TAGS: LogTag[] = [
  "TODOS",
  "STAGE-1",
  "GPU",
  "STAGE-3",
  "QA",
  "KILLSWITCH",
  "SYSTEM",
];

const ANSI_ESCAPE_RE = /\u001b\[[0-9;?]*[ -/]*[@-~]/g;
const NOISE_ONLY_LOG_RE = /^[\s^~`|\\/_=*.-]+$/;

function logTagColor(tag: string): string {
  switch (tag.toUpperCase()) {
    case "STAGE-1":
      return "var(--log-stage1)";
    case "GPU":
      return "var(--log-gpu)";
    case "STAGE-3":
      return "var(--log-stage3)";
    case "QA":
      return "var(--log-qa)";
    case "KILLSWITCH":
      return "var(--log-killswitch)";
    default:
      return "var(--log-system)";
  }
}

function logMessageColor(level: string, tag: string): string {
  const lv = level.toUpperCase();
  if (lv === "ERROR") return "var(--log-error)";
  if (lv === "WARN" || lv === "WARNING") return "var(--log-warn)";
  if (tag.toUpperCase() === "KILLSWITCH") return "var(--log-killswitch)";
  return "var(--text-primary)";
}

function resolveTelemetryLogMessage(
  entry: LogEntry,
  activeBatch: BatchDetail | null
): string | null {
  const raw = typeof entry.message === "string" ? entry.message : String(entry.message ?? "");
  const cleaned = raw
    .replace(ANSI_ESCAPE_RE, "")
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !NOISE_ONLY_LOG_RE.test(line))
    .join(" · ");

  if (cleaned.length > 0) return cleaned;

  if (entry.level.toUpperCase() === "ERROR") {
    if (activeBatch?.error_message) {
      return `[ERROR] ${activeBatch.error_message}`;
    }
    return `[${entry.tag}] Error en ejecución remota del segmento.`;
  }

  return null;
}

export function TelemetryConsole({
  logs,
  activeBatch,
  activeTag,
  onChangeTag,
}: TelemetryConsoleProps) {
  const consoleEndRef = useRef<HTMLDivElement | null>(null);

  const filteredLogs = useMemo(() => {
    const base =
      activeTag === "TODOS"
        ? logs
        : logs.filter((l) => l.tag.toUpperCase() === activeTag);
    const normalized: Array<LogEntry & { displayMessage: string }> = [];
    for (const entry of base) {
      const displayMessage = resolveTelemetryLogMessage(entry, activeBatch);
      if (displayMessage !== null) {
        normalized.push({ ...entry, displayMessage });
      }
    }
    return normalized.slice(-250);
  }, [logs, activeTag, activeBatch]);

  useEffect(() => {
    consoleEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [filteredLogs.length]);

  return (
    <div className="glass-panel flex flex-col rounded-2xl p-4 lg:col-span-6">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h2
            className="font-display text-sm font-semibold"
            style={{ color: "var(--text-strong)" }}
          >
            Consola de Telemetría
          </h2>
          <span className="font-mono-tabular text-[10px]" style={{ color: "var(--text-muted)" }}>
            ({filteredLogs.length})
          </span>
        </div>

        <div className="segmented-track flex-wrap">
          {LOG_TAGS.map((tag) => (
            <button
              key={tag}
              type="button"
              onClick={() => onChangeTag(tag)}
              className={`segmented-item px-2 py-1 font-mono-tabular text-[10px] ${
                activeTag === tag ? "segmented-item-active" : ""
              }`}
            >
              {tag}
            </button>
          ))}
        </div>
      </div>

      <div className="console-surface selectable-text h-[420px] overflow-y-auto rounded-xl p-3 font-mono-tabular text-[11px] leading-relaxed">
        {filteredLogs.length === 0 ? (
          <div className="py-12 text-center" style={{ color: "var(--text-muted)" }}>
            Sin eventos registrados para el filtro {activeTag}.
          </div>
        ) : (
          <>
            {filteredLogs.map((entry) => {
              const tagColor = logTagColor(entry.tag);
              const msgColor = logMessageColor(entry.level, entry.tag);
              const isError = entry.level.toUpperCase() === "ERROR";
              return (
                <div
                  key={entry.seq}
                  className="flex items-start gap-2 border-b px-1.5 py-1.5"
                  style={{
                    borderColor: "var(--border-subtle)",
                    background: isError ? "var(--log-error-bg)" : "transparent",
                  }}
                >
                  <span className="shrink-0 opacity-75" style={{ color: "var(--text-muted)" }}>
                    #{String(entry.seq).padStart(4, "0")}
                  </span>
                  <span
                    className="shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold tracking-tight"
                    style={{
                      color: tagColor,
                      background: "var(--glass-track-bg)",
                      border: "1px solid var(--border-subtle)",
                    }}
                  >
                    {entry.tag}
                  </span>
                  <span
                    className="min-w-0 flex-1 whitespace-pre-wrap break-words font-medium"
                    style={{ color: msgColor }}
                  >
                    {entry.displayMessage}
                  </span>
                </div>
              );
            })}
            <div ref={consoleEndRef} />
          </>
        )}
      </div>
    </div>
  );
}
