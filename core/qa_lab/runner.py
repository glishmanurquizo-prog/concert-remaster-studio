"""QA Lab Runner orchestrating Level 1 Fast Gate checks and persisting ``qa_report.json`` (ADR-06)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.qa_lab.detectors import (
    SeamAuditor,
    SeamAuditReport,
    VisualMetrics,
    VisualMetricsReport,
)
from core.qa_lab.mp4_atoms import Mp4AtomsReport, _parse_fraction_safe, audit_mp4_atoms
from core.qa_lab.temporal_vfi import (
    VfiAuditReport,
    VfiTemporalAuditor,
    discover_vfi_decisions_path,
)

QAStatus = Literal["PASS", "WARN", "FAIL"]


class QAClickableAlert(BaseModel):
    """Unified clickable alert jumping directly to ``frame`` in the A/B Viewer."""

    id: str
    frame: int
    timestamp_sec: float
    category: str
    status: QAStatus
    title: str
    detail: str
    delta_luma: float | None = None
    delta_chroma: float | None = None
    metric_value: float | None = None


class QAReport(BaseModel):
    """Consolidated QA Lab report persisted as ``qa_report.json`` beside the output video."""

    schema_version: str = "2.1"
    generated_at: str
    song_id: str | None = None
    batch_id: str | None = None
    video_path: str
    premaster_path: str | None = None
    report_path: str
    canary_start_sec: float = 0.0
    verdict: QAStatus
    exit_code: int  # 0=PASS, 2=WARN, 1=FAIL (ADR-06)
    elapsed_s: float
    atoms: Mp4AtomsReport
    seams: SeamAuditReport
    visual: VisualMetricsReport
    vfi: VfiAuditReport | None = None
    audio_sync: dict[str, Any] | None = None
    telemetry: dict[str, Any] = Field(default_factory=dict)
    alerts: list[QAClickableAlert] = Field(default_factory=list)


def _atomic_write_json(dest_path: Path, payload: dict[str, Any]) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=dest_path.parent,
        prefix=f".{dest_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(raw)
            tmp.close()
            if tmp_path.stat().st_size != len(raw):
                raise OSError(f"Escritura atomica incompleta para {dest_path}")
            os.replace(tmp_path, dest_path)
        finally:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
    return dest_path


def _combine_verdict(*statuses: QAStatus) -> tuple[QAStatus, int]:
    if "FAIL" in statuses:
        return "FAIL", 1
    if "WARN" in statuses:
        return "WARN", 2
    return "PASS", 0


class QALabRunner:
    """Orchestrates ``mp4_atoms`` + ``SeamAuditor`` + ``VisualMetrics`` -> ``qa_report.json``."""

    def __init__(
        self,
        *,
        seam_auditor: SeamAuditor | None = None,
        visual_metrics: VisualMetrics | None = None,
        vfi_auditor: VfiTemporalAuditor | None = None,
    ) -> None:
        self.seam_auditor = seam_auditor or SeamAuditor()
        self.visual_metrics = visual_metrics or VisualMetrics()
        self.vfi_auditor = vfi_auditor or VfiTemporalAuditor()

    def run(
        self,
        video_path: Path,
        *,
        song_id: str | None = None,
        batch_id: str | None = None,
        premaster_path: Path | None = None,
        expected_width: int | None = 1800,
        expected_height: int | None = 1200,
        expected_frames: int | None = None,
        expected_sar: str | None = None,
        expected_dar: str | None = None,
        require_10bit_bt709: bool = True,
        canary_start_sec: float = 0.0,
        telemetry: dict[str, Any] | None = None,
        report_path: Path | None = None,
        also_write_folder_report: bool = False,
        boundary_frames: list[int] | None = None,
        vfi_decisions_path: Path | None = None,
    ) -> QAReport:
        """Execute Level 1 Fast Gate QA audit and write ``qa_report.json`` atomically."""
        t0 = time.monotonic()
        vpath = Path(video_path)
        dest_report = Path(report_path) if report_path is not None else (vpath.parent / "qa_report.json")

        atoms = audit_mp4_atoms(
            vpath,
            expected_width=expected_width,
            expected_height=expected_height,
            expected_frames=expected_frames,
            expected_sar=expected_sar,
            expected_dar=expected_dar,
            require_10bit_bt709=require_10bit_bt709,
        )

        fps: Fraction = _parse_fraction_safe(atoms.r_frame_rate)
        seams = self.seam_auditor.audit(
            vpath,
            total_frames=atoms.nb_read_packets,
            fps=fps,
            boundary_frames=boundary_frames,
            premaster_path=premaster_path,
            canary_start_sec=canary_start_sec,
        )
        visual = self.visual_metrics.fast_gate(
            vpath,
            total_frames=atoms.nb_read_packets,
            fps=fps,
            premaster_path=premaster_path,
            canary_start_sec=canary_start_sec,
        )

        # ADR-02 <-> ADR-06 VFI Triplet Audit when clip is 59.94p (>=50 fps) or vfi_decisions.json exists
        resolved_vfi_decisions = vfi_decisions_path or discover_vfi_decisions_path(vpath)
        vfi_report: VfiAuditReport | None = None
        if float(fps) >= 50.0 or resolved_vfi_decisions is not None:
            vfi_report = self.vfi_auditor.audit_video(
                vpath,
                decisions_path=resolved_vfi_decisions,
            )

        statuses: list[QAStatus] = [atoms.status, seams.status, visual.status]
        if vfi_report is not None:
            statuses.append(vfi_report.status)
        verdict, exit_code = _combine_verdict(*statuses)

        alerts: list[QAClickableAlert] = []
        seq = 1
        for chk in atoms.checks:
            if chk.status != "PASS":
                alerts.append(
                    QAClickableAlert(
                        id=f"atom-{seq}",
                        frame=0,
                        timestamp_sec=0.0,
                        category="mp4_atoms",
                        status=chk.status,
                        title=f"Bitstream: {chk.name}",
                        detail=chk.detail or f"Esperado {chk.expected}, actual {chk.actual}",
                    )
                )
                seq += 1

        for seam in seams.alerts:
            alerts.append(
                QAClickableAlert(
                    id=f"seam-{seam.frame}",
                    frame=seam.frame,
                    timestamp_sec=seam.timestamp_sec,
                    category="seam",
                    status=seam.status,
                    title=f"Costura {seam.pair_label}",
                    detail=seam.message,
                    delta_luma=seam.delta_luma,
                    delta_chroma=seam.delta_chroma,
                )
            )

        for va in visual.alerts:
            alerts.append(
                QAClickableAlert(
                    id=f"vis-{va.category}-{va.frame}-{seq}",
                    frame=va.frame,
                    timestamp_sec=va.timestamp_sec,
                    category=va.category,
                    status=va.status,
                    title=f"Visual: {va.category}",
                    detail=va.message,
                    metric_value=va.metric_value,
                )
            )
            seq += 1

        if vfi_report is not None:
            for vfi_al in vfi_report.alerts:
                alerts.append(
                    QAClickableAlert(
                        id=f"vfi-{vfi_al.category}-{vfi_al.frame}-{seq}",
                        frame=vfi_al.frame,
                        timestamp_sec=vfi_al.timestamp_sec,
                        category=vfi_al.category,
                        status=vfi_al.status,
                        title=f"VFI 59.94p: {vfi_al.category}",
                        detail=vfi_al.message,
                        metric_value=vfi_al.metric_value,
                    )
                )
                seq += 1

        # Sort alerts: FAIL first, then WARN, then PASS, ordered by frame
        sev_rank = {"FAIL": 0, "WARN": 1, "PASS": 2}
        alerts.sort(key=lambda a: (sev_rank.get(a.status, 2), a.frame))

        tel_dict = dict(telemetry or {})
        raw_audio_sync = tel_dict.get("audio_sync")
        audio_sync_payload = raw_audio_sync if isinstance(raw_audio_sync, dict) else None

        report = QAReport(
            generated_at=datetime.now(UTC).isoformat(),
            song_id=song_id,
            batch_id=batch_id,
            video_path=str(vpath),
            premaster_path=str(premaster_path) if premaster_path else None,
            report_path=str(dest_report),
            canary_start_sec=round(float(canary_start_sec), 6),
            verdict=verdict,
            exit_code=exit_code,
            elapsed_s=round(time.monotonic() - t0, 3),
            atoms=atoms,
            seams=seams,
            visual=visual,
            vfi=vfi_report,
            audio_sync=audio_sync_payload,
            telemetry=tel_dict,
            alerts=alerts,
        )

        report_dict = report.model_dump()
        _atomic_write_json(dest_report, report_dict)
        if also_write_folder_report:
            folder_default = vpath.parent / "qa_report.json"
            if folder_default.resolve() != dest_report.resolve():
                _atomic_write_json(folder_default, report_dict)
        return report
