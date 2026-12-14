import type {
  AudioSyncReport,
  BatchDetail,
  QAClickableAlert,
  QAReport,
  QAVerdict,
  SongRecord,
} from "../../types/studio";
import { StatusBadge, type BadgeTone } from "../ui/StatusBadge";
import {
  formatBytes,
  formatDepthBackendLabel,
  formatTimecodeMs,
} from "./qaTypes";

interface ForensicAuditPanelProps {
  qaReport: QAReport | null;
  qaLoading: boolean;
  qaError: string | null;
  activeFrame: number;
  song: SongRecord | null;
  batch: BatchDetail | null;
  onJumpToAlert: (alert: QAClickableAlert) => void;
}

function verdictMeta(verdict: QAVerdict): {
  bg: string;
  fg: string;
  border: string;
  label: string;
  tone: BadgeTone;
} {
  if (verdict === "PASS") {
    return {
      bg: "var(--accent-cyan-soft-bg)",
      fg: "var(--accent-cyan)",
      border: "var(--glass-card-active-border)",
      label: "PASS · CERTIFICADO",
      tone: "ok",
    };
  }
  if (verdict === "WARN") {
    return {
      bg: "var(--accent-indigo-soft-bg)",
      fg: "var(--accent-indigo)",
      border: "var(--border-accent)",
      label: "WARN · REVISIÓN",
      tone: "warn",
    };
  }
  return {
    bg: "var(--inverse-bg)",
    fg: "var(--inverse-fg)",
    border: "var(--inverse-border)",
    label: "FAIL · BLOQUEADO",
    tone: "critical",
  };
}

export function ForensicAuditPanel({
  qaReport,
  qaLoading,
  qaError,
  activeFrame,
  song,
  batch,
  onJumpToAlert,
}: ForensicAuditPanelProps) {
  const vMeta = qaReport ? verdictMeta(qaReport.verdict) : null;
  const peakRam = qaReport?.telemetry?.peak_host_ram_gib;
  const peakVram = qaReport?.telemetry?.peak_vram_gb;
  const reportActualUsd =
    typeof qaReport?.telemetry?.actual_usd === "number"
      ? qaReport.telemetry.actual_usd
      : null;
  const songActualUsd =
    typeof song?.actual_usd === "number" ? song.actual_usd : null;
  const batchActualUsd =
    typeof batch?.actual_usd === "number" ? batch.actual_usd : null;
  const actualUsd =
    reportActualUsd !== null && reportActualUsd > 0
      ? reportActualUsd
      : songActualUsd !== null && songActualUsd > 0
      ? songActualUsd
      : batchActualUsd !== null && batchActualUsd > 0
      ? batchActualUsd
      : reportActualUsd ?? songActualUsd ?? batchActualUsd;

  const vaeAccelMode = qaReport?.telemetry?.vae_accel_mode;
  const megaCacheHit = qaReport?.telemetry?.mega_cache_hit;
  const nvcodecZeroCopy = qaReport?.telemetry?.nvcodec_zero_copy_active;
  const vaeEncodeSec = qaReport?.telemetry?.vae_encode_s;
  const ditSec = qaReport?.telemetry?.dit_s;
  const vaeDecodeSec = qaReport?.telemetry?.vae_decode_s;
  const nvencSec = qaReport?.telemetry?.nvenc_s;
  const effectiveScale = qaReport?.telemetry?.effective_scale_mode;
  const qaIntelligenceLevel = qaReport?.telemetry?.intelligence_level;
  const qaDepthBackend = qaReport?.telemetry?.depth_backend;
  const hasSiliconMetrics =
    vaeAccelMode !== undefined ||
    megaCacheHit !== undefined ||
    nvcodecZeroCopy !== undefined ||
    qaIntelligenceLevel !== undefined ||
    qaDepthBackend !== undefined ||
    typeof vaeEncodeSec === "number" ||
    typeof ditSec === "number" ||
    typeof vaeDecodeSec === "number";

  const audioSync: AudioSyncReport | null =
    qaReport?.audio_sync ??
    (qaReport?.telemetry &&
    typeof qaReport.telemetry.audio_sync === "object" &&
    qaReport.telemetry.audio_sync !== null
      ? (qaReport.telemetry.audio_sync as AudioSyncReport)
      : null);

  return (
    <div className="space-y-4">
      {/* Semáforo QA Forense */}
      <div>
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <h2
            className="font-display text-xs font-semibold uppercase tracking-wider"
            style={{ color: "var(--text-secondary)" }}
          >
            Semáforo QA Forense
          </h2>
          {qaReport && (
            <span
              className="font-mono-tabular text-[10px]"
              style={{ color: "var(--text-muted)" }}
            >
              exit {qaReport.exit_code} · {qaReport.elapsed_s.toFixed(2)}s
            </span>
          )}
        </div>

        {qaLoading && !qaReport ? (
          <div
            className="py-8 text-center font-mono-tabular text-xs"
            style={{ color: "var(--accent-cyan)" }}
          >
            Ejecutando mp4_atoms + SeamAuditor + VisualMetrics...
          </div>
        ) : qaError ? (
          <div
            className="rounded-2xl p-3 text-xs"
            style={{
              background: "var(--accent-indigo-soft-bg)",
              border: "1px solid var(--border-accent)",
              color: "var(--text-strong)",
            }}
          >
            {qaError}
          </div>
        ) : qaReport && vMeta ? (
          <div className="space-y-3">
            {/* Verdict Banner */}
            <div
              className="flex items-center justify-between rounded-2xl px-3.5 py-2.5"
              style={{
                background: vMeta.bg,
                border: `1px solid ${vMeta.border}`,
                color: vMeta.fg,
              }}
            >
              <div>
                <div className="font-display text-sm font-extrabold tracking-tight">
                  {vMeta.label}
                </div>
                <div className="mt-0.5 font-mono-tabular text-[10px] opacity-85">
                  {qaReport.atoms.codec_name.toUpperCase()} {qaReport.atoms.profile} ·{" "}
                  {formatBytes(qaReport.atoms.file_size_bytes)}
                </div>
              </div>
              <span className="font-mono-tabular text-xs font-bold">
                {qaReport.atoms.nb_read_packets}f
              </span>
            </div>

            {/* Bitstream & Colorimetry Grid */}
            <div className="grid grid-cols-2 gap-2">
              {[
                {
                  label: "Resolución",
                  val: `${qaReport.atoms.width}x${qaReport.atoms.height}`,
                },
                {
                  label: "Formato Píxel",
                  val: qaReport.atoms.pix_fmt,
                },
                {
                  label: "Color VUI/NCLC",
                  val: `${qaReport.atoms.color_primaries} ${qaReport.atoms.color_range}`,
                },
                {
                  label: "SAR / DAR",
                  val: `${qaReport.atoms.sar} · ${qaReport.atoms.dar || "N/A"}`,
                },
                {
                  label: "Cadencia CFR",
                  val: `${qaReport.atoms.r_frame_rate} (${
                    qaReport.atoms.is_cfr ? "CFR" : "VFR"
                  })`,
                },
                {
                  label: "Faststart MP4",
                  val:
                    qaReport.atoms.iso_bmff.moov_before_mdat === null
                      ? qaReport.atoms.container_format
                      : qaReport.atoms.iso_bmff.moov_before_mdat
                      ? "moov < mdat"
                      : "mdat < moov",
                },
                {
                  label: "FFT 2D (2.º pico)",
                  val: `${qaReport.visual.fft_hpr_nyq_diag_db_2nd_max.toFixed(2)} dB`,
                },
                {
                  label: "Piso negro p05",
                  val: qaReport.visual.black_floor_p05.toFixed(4),
                },
              ].map((item) => (
                <div
                  key={item.label}
                  className="rounded-xl p-2"
                  style={{
                    background: "var(--glass-card-bg)",
                    border: "1px solid var(--border-subtle)",
                  }}
                >
                  <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                    {item.label}
                  </div>
                  <div
                    className="mt-0.5 truncate font-mono-tabular text-[11px] font-semibold"
                    style={{ color: "var(--text-strong)" }}
                    title={item.val}
                  >
                    {item.val}
                  </div>
                </div>
              ))}
            </div>

            {/* Hardware Peaks & Actual Cost */}
            <div className="grid grid-cols-3 gap-2">
              <div
                className="rounded-xl p-2"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                  Pico RAM
                </div>
                <div
                  className="mt-0.5 font-mono-tabular text-xs font-semibold"
                  style={{ color: "var(--accent-blue)" }}
                >
                  {typeof peakRam === "number" ? `${peakRam.toFixed(2)} GiB` : "N/A"}
                </div>
              </div>
              <div
                className="rounded-xl p-2"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                  Pico VRAM
                </div>
                <div
                  className="mt-0.5 font-mono-tabular text-xs font-semibold"
                  style={{ color: "var(--accent-cyan)" }}
                >
                  {typeof peakVram === "number" ? `${peakVram.toFixed(2)} GB` : "N/A"}
                </div>
              </div>
              <div
                className="rounded-xl p-2"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                  Costo Real
                </div>
                <div
                  className="mt-0.5 font-mono-tabular text-xs font-semibold"
                  style={{ color: "var(--text-strong)" }}
                >
                  {typeof actualUsd === "number"
                    ? `$${actualUsd.toFixed(4)}`
                    : "$0.0000"}
                </div>
              </div>
            </div>

            {/* Silicon Metrics (ADR-10) */}
            {hasSiliconMetrics && (
              <div
                className="rounded-xl p-2.5"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="mb-1.5 flex items-center justify-between gap-2">
                  <span
                    className="font-display text-[11px] font-semibold"
                    style={{ color: "var(--text-strong)" }}
                  >
                    Aceleración de Silicio (ADR-10)
                  </span>
                  {typeof effectiveScale === "string" && (
                    <span
                      className="font-mono-tabular text-[10px] font-semibold"
                      style={{ color: "var(--accent-cyan)" }}
                    >
                      Escala {effectiveScale}
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-1.5 font-mono-tabular text-[10px]">
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>VAE: </span>
                    <span style={{ color: "var(--accent-cyan)" }}>
                      {typeof vaeAccelMode === "string" ? vaeAccelMode : "N/A"}
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>Mega-Cache: </span>
                    <span style={{ color: "var(--text-strong)" }}>
                      {megaCacheHit === true
                        ? "HIT"
                        : megaCacheHit === false
                        ? "COLD"
                        : "N/A"}
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>Zero-Copy: </span>
                    <span style={{ color: "var(--accent-blue)" }}>
                      {nvcodecZeroCopy === true
                        ? "PyNvVideoCodec"
                        : nvcodecZeroCopy === false
                        ? "Pinned p6"
                        : "N/A"}
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>Enc/DiT/Dec: </span>
                    <span style={{ color: "var(--text-strong)" }}>
                      {typeof vaeEncodeSec === "number"
                        ? `${vaeEncodeSec.toFixed(1)}s`
                        : "-"}{" "}
                      /{" "}
                      {typeof ditSec === "number" ? `${ditSec.toFixed(1)}s` : "-"} /{" "}
                      {typeof vaeDecodeSec === "number"
                        ? `${vaeDecodeSec.toFixed(1)}s`
                        : "-"}
                    </span>
                  </div>
                  {typeof nvencSec === "number" && (
                    <div className="col-span-2">
                      <span style={{ color: "var(--text-muted)" }}>Carril 3 NVENC: </span>
                      <span style={{ color: "var(--text-strong)" }}>
                        {nvencSec.toFixed(2)}s
                      </span>
                    </div>
                  )}
                  {typeof qaIntelligenceLevel === "string" && (
                    <div>
                      <span style={{ color: "var(--text-muted)" }}>ADR-09: </span>
                      <span style={{ color: "var(--accent-cyan)" }}>
                        {qaIntelligenceLevel}
                      </span>
                    </div>
                  )}
                  {typeof qaDepthBackend === "string" && (
                    <div className="col-span-2 min-w-0">
                      <span style={{ color: "var(--text-muted)" }}>Depth: </span>
                      <span
                        className="break-all"
                        style={{ color: "var(--text-strong)" }}
                        title={qaDepthBackend}
                      >
                        {formatDepthBackendLabel(qaDepthBackend)}
                      </span>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* VFI RIFE v4.25 Auditor */}
            {(qaReport.vfi || qaReport.atoms.fps_float >= 50) && (
              <div
                className="rounded-xl p-2.5"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="mb-1.5 flex items-center justify-between gap-2">
                  <span
                    className="font-display text-[11px] font-semibold"
                    style={{ color: "var(--text-strong)" }}
                  >
                    Auditor VFI RIFE v4.25 (59.94p)
                  </span>
                  <StatusBadge tone={qaReport.vfi?.passed ? "ok" : "warn"}>
                    {qaReport.vfi ? qaReport.vfi.status : "59.94p"}
                  </StatusBadge>
                </div>
                {qaReport.vfi ? (
                  <div className="grid grid-cols-2 gap-1.5 font-mono-tabular text-[10px]">
                    <div>
                      <span style={{ color: "var(--text-muted)" }}>False Freeze: </span>
                      <span
                        style={{
                          color:
                            qaReport.vfi.false_freeze_pct < 0.8
                              ? "var(--accent-cyan)"
                              : "var(--accent-indigo)",
                        }}
                      >
                        {qaReport.vfi.false_freeze_pct.toFixed(2)}%
                      </span>
                    </div>
                    <div>
                      <span style={{ color: "var(--text-muted)" }}>Linear Blend: </span>
                      <span
                        style={{
                          color:
                            qaReport.vfi.linear_blend_pct < 0.5
                              ? "var(--accent-cyan)"
                              : "var(--accent-indigo)",
                        }}
                      >
                        {qaReport.vfi.linear_blend_pct.toFixed(2)}%
                      </span>
                    </div>
                    <div>
                      <span style={{ color: "var(--text-muted)" }}>FLASH / CUT: </span>
                      <span style={{ color: "var(--text-strong)" }}>
                        {qaReport.vfi.flash_count} / {qaReport.vfi.cut_count}
                      </span>
                    </div>
                    <div>
                      <span style={{ color: "var(--text-muted)" }}>WHIP / INTERP: </span>
                      <span style={{ color: "var(--text-strong)" }}>
                        {qaReport.vfi.whip_pan_count} / {qaReport.vfi.interpolate_count}
                      </span>
                    </div>
                  </div>
                ) : (
                  <div
                    className="font-mono-tabular text-[10px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Esperando vfi_decisions.json para auditar tripletas 59.94p.
                  </div>
                )}
              </div>
            )}

            {/* Audio & Sync (ADR-05) */}
            {audioSync && (
              <div
                className="rounded-xl p-2.5"
                style={{
                  background: "var(--glass-card-bg)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="mb-1.5 flex items-center justify-between gap-2">
                  <span
                    className="font-display text-[11px] font-semibold"
                    style={{ color: "var(--text-strong)" }}
                  >
                    Audio y Sincronía (ADR-05)
                  </span>
                  <StatusBadge tone={audioSync.passed ? "ok" : "warn"}>
                    {audioSync.status} · {audioSync.profile_effective}
                  </StatusBadge>
                </div>
                <div className="grid grid-cols-2 gap-1.5 font-mono-tabular text-[10px]">
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>LUFS FLAC/AAC: </span>
                    <span style={{ color: "var(--text-strong)" }}>
                      {audioSync.mkv_flac_path
                        ? audioSync.archival_lufs.toFixed(2)
                        : "—"}{" "}
                      /{" "}
                      {audioSync.mp4_aac_path ? audioSync.lossy_lufs.toFixed(2) : "—"}
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>True Peak: </span>
                    <span style={{ color: "var(--text-strong)" }}>
                      {audioSync.mkv_flac_path
                        ? audioSync.archival_true_peak_dbtp.toFixed(2)
                        : "—"}{" "}
                      /{" "}
                      {audioSync.mp4_aac_path
                        ? audioSync.lossy_true_peak_dbtp.toFixed(2)
                        : "—"}{" "}
                      dBTP
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>GCC-PHAT: </span>
                    <span style={{ color: "var(--text-strong)" }}>
                      {audioSync.offset_ms >= 0 ? "+" : ""}
                      {audioSync.offset_ms.toFixed(2)} ms
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>Deriva: </span>
                    <span style={{ color: "var(--text-strong)" }}>
                      {audioSync.drift_ms >= 0 ? "+" : ""}
                      {audioSync.drift_ms.toFixed(2)} ms
                    </span>
                  </div>
                </div>
              </div>
            )}
          </div>
        ) : null}
      </div>

      {/* Clickable Alerts & Seams Table */}
      <div
        className="border-t pt-3.5"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <div className="mb-2 flex items-center justify-between">
          <h3
            className="font-display text-xs font-semibold uppercase tracking-wider"
            style={{ color: "var(--text-secondary)" }}
          >
            Alertas y Costuras Clicables
          </h3>
          <span
            className="font-mono-tabular text-[10px]"
            style={{ color: "var(--text-muted)" }}
          >
            {qaReport ? `${qaReport.alerts.length} ítems` : "0 ítems"}
          </span>
        </div>

        {!qaReport || qaReport.alerts.length === 0 ? (
          <div
            className="rounded-xl p-3 text-center text-[11px]"
            style={{
              background: "var(--glass-card-bg)",
              border: "1px solid var(--border-subtle)",
              color: "var(--text-secondary)",
            }}
          >
            Cero anomalías detectadas en bitstream, FFT 2D, humo oscuro y fronteras de segmento.
          </div>
        ) : (
          <div className="max-h-[300px] space-y-2 overflow-y-auto pr-1">
            {qaReport.alerts.map((alert) => {
              const st = verdictMeta(alert.status);
              const isCurrent = alert.frame === activeFrame;
              return (
                <button
                  key={alert.id}
                  type="button"
                  onClick={() => onJumpToAlert(alert)}
                  className={`w-full cursor-pointer rounded-xl p-2.5 text-left ${
                    isCurrent ? "glass-card-active" : "glass-card"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className="font-display text-xs font-semibold"
                      style={{ color: "var(--text-strong)" }}
                    >
                      {alert.title}
                    </span>
                    <StatusBadge tone={st.tone}>
                      {alert.status} · f{alert.frame}
                    </StatusBadge>
                  </div>
                  <p
                    className="mt-1 text-[11px] leading-snug"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    {alert.detail}
                  </p>
                  <div
                    className="mt-1 flex flex-wrap gap-3 font-mono-tabular text-[10px]"
                    style={{ color: "var(--accent-cyan)" }}
                  >
                    <span>PTS {formatTimecodeMs(alert.timestamp_sec)}</span>
                    {typeof alert.delta_luma === "number" && (
                      <span>dL {alert.delta_luma.toFixed(4)}</span>
                    )}
                    {typeof alert.delta_chroma === "number" && (
                      <span>dC {alert.delta_chroma.toFixed(4)}</span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
