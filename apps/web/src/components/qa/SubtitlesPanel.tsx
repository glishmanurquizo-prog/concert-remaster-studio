import { useEffect, useState } from "react";
import {
  ApiError,
  fetchSongSubtitles,
  generateSongSubtitles,
} from "../../lib/api";
import type { SongSubtitlesResponse } from "../../types/studio";
import { StatusBadge } from "../ui/StatusBadge";
import { StudioButton } from "../ui/StudioButton";

interface SubtitlesPanelProps {
  songId: string | null;
  onRevealPath: (localPath: string) => Promise<void>;
}

export function SubtitlesPanel({ songId, onRevealPath }: SubtitlesPanelProps) {
  const [subtitles, setSubtitles] = useState<SongSubtitlesResponse | null>(null);
  const [subtitleLang, setSubtitleLang] = useState<"es" | "multi">("es");
  const [subtitlesLoading, setSubtitlesLoading] = useState(false);
  const [subtitlesBusy, setSubtitlesBusy] = useState(false);
  const [subtitlesError, setSubtitlesError] = useState<string | null>(null);

  useEffect(() => {
    if (!songId) {
      setSubtitles(null);
      setSubtitlesError(null);
      return;
    }
    let cancelled = false;
    setSubtitlesLoading(true);
    setSubtitlesError(null);
    fetchSongSubtitles(songId)
      .then((res) => {
        if (!cancelled) setSubtitles(res);
      })
      .catch(() => {
        if (!cancelled) setSubtitles(null);
      })
      .finally(() => {
        if (!cancelled) setSubtitlesLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [songId]);

  const handleGenerateSubtitles = async () => {
    if (!songId) return;
    setSubtitlesBusy(true);
    setSubtitlesError(null);
    try {
      const res = await generateSongSubtitles(songId, {
        language: subtitleLang,
        model: "nova-3",
        formats: ["srt", "vtt"],
      });
      setSubtitles(res);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 409) {
          setSubtitlesError(
            err.message || "Audio masterizado no disponible o tarea en conflicto (409)."
          );
        } else if (err.status === 502 || err.status === 503) {
          setSubtitlesError(
            err.message ||
              `Servicio Deepgram temporalmente no disponible (${err.status}). Verifica DEEPGRAM_API_KEY en Bóveda.`
          );
        } else {
          setSubtitlesError(err.message);
        }
      } else {
        setSubtitlesError(
          "No se pudieron generar los subtítulos con Deepgram Nova-3."
        );
      }
    } finally {
      setSubtitlesBusy(false);
    }
  };

  return (
    <div className="space-y-3.5">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h2
            className="font-display text-xs font-semibold uppercase tracking-wider"
            style={{ color: "var(--text-secondary)" }}
          >
            Subtítulos · Deepgram Nova-3
          </h2>
          <p
            className="mt-0.5 text-[11px]"
            style={{ color: "var(--text-muted)" }}
          >
            Transcripción sincronizada bajo demanda sobre el audio masterizado.
          </p>
        </div>
        <StatusBadge
          tone={
            subtitlesBusy
              ? "accent"
              : subtitles?.status === "ready"
              ? "ok"
              : "neutral"
          }
          pulse={subtitlesBusy}
        >
          {subtitlesBusy
            ? "GENERANDO"
            : subtitlesLoading
            ? "CARGANDO"
            : subtitles?.status === "ready"
            ? "LISTO"
            : "PENDIENTE"}
        </StatusBadge>
      </div>

      {/* Language Selector + Generate Button */}
      <div className="space-y-2.5">
        <div
          className="segmented-track grid w-full grid-cols-2"
          role="group"
          aria-label="Idioma de transcripción"
        >
          {(
            [
              { value: "es", label: "Español (es)" },
              { value: "multi", label: "Multilingüe (multi)" },
            ] as const
          ).map((opt) => (
            <button
              key={opt.value}
              type="button"
              disabled={subtitlesBusy}
              onClick={() => setSubtitleLang(opt.value)}
              className={`segmented-item px-2.5 py-1.5 text-[11px] ${
                subtitleLang === opt.value ? "segmented-item-active" : ""
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <StudioButton
          variant="primary"
          size="md"
          disabled={subtitlesBusy || !songId}
          onClick={() => void handleGenerateSubtitles()}
          className="w-full"
        >
          {subtitlesBusy ? "Transcribiendo con Nova-3..." : "Generar .SRT / .VTT"}
        </StudioButton>
      </div>

      {subtitlesError && (
        <div
          role="alert"
          className="rounded-xl p-3 text-xs leading-relaxed"
          style={{
            background: "var(--accent-indigo-soft-bg)",
            border: "1px solid var(--border-accent)",
            color: "var(--text-strong)",
          }}
        >
          {subtitlesError}
        </div>
      )}

      {subtitles?.status === "ready" && (
        <div className="space-y-2.5 text-xs">
          <div className="grid grid-cols-3 gap-2 font-mono-tabular">
            <div
              className="rounded-xl px-2.5 py-2"
              style={{
                background: "var(--glass-card-bg)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                Bloques
              </div>
              <div
                className="mt-0.5 font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                {subtitles.segment_count ?? "--"}
              </div>
            </div>
            <div
              className="rounded-xl px-2.5 py-2"
              style={{
                background: "var(--glass-card-bg)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                Idioma
              </div>
              <div
                className="mt-0.5 font-semibold"
                style={{ color: "var(--text-strong)" }}
              >
                {subtitles.language ?? subtitleLang}
              </div>
            </div>
            <div
              className="rounded-xl px-2.5 py-2"
              style={{
                background: "var(--glass-card-bg)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                Costo USD
              </div>
              <div
                className="mt-0.5 font-semibold"
                style={{ color: "var(--accent-cyan)" }}
              >
                {typeof subtitles.estimated_usd === "number"
                  ? `$${subtitles.estimated_usd.toFixed(4)}`
                  : "--"}
              </div>
            </div>
          </div>

          <div className="space-y-1.5">
            {subtitles.srt_path && (
              <div
                className="flex items-center justify-between gap-2 rounded-xl px-3 py-2"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="min-w-0 flex-1">
                  <span
                    className="mr-2 font-mono-tabular text-[10px] font-bold"
                    style={{ color: "var(--accent-cyan)" }}
                  >
                    .SRT
                  </span>
                  <span
                    className="selectable-text truncate font-mono-tabular text-[10px]"
                    style={{ color: "var(--text-secondary)" }}
                    title={subtitles.srt_path}
                  >
                    {subtitles.srt_path}
                  </span>
                </div>
                <StudioButton
                  variant="secondary"
                  size="xs"
                  onClick={() => void onRevealPath(subtitles.srt_path!)}
                >
                  Abrir
                </StudioButton>
              </div>
            )}

            {subtitles.vtt_path && (
              <div
                className="flex items-center justify-between gap-2 rounded-xl px-3 py-2"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="min-w-0 flex-1">
                  <span
                    className="mr-2 font-mono-tabular text-[10px] font-bold"
                    style={{ color: "var(--accent-cyan)" }}
                  >
                    .VTT
                  </span>
                  <span
                    className="selectable-text truncate font-mono-tabular text-[10px]"
                    style={{ color: "var(--text-secondary)" }}
                    title={subtitles.vtt_path}
                  >
                    {subtitles.vtt_path}
                  </span>
                </div>
                <StudioButton
                  variant="secondary"
                  size="xs"
                  onClick={() => void onRevealPath(subtitles.vtt_path!)}
                >
                  Abrir
                </StudioButton>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
