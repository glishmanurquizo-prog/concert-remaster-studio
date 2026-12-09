"""Automated QA Lab & Dual-Path A/B Viewer package (ADR-06 / ADR-07)."""

from core.qa_lab.detectors import (
    SeamAlert,
    SeamAuditor,
    SeamAuditReport,
    VisualAlert,
    VisualMetrics,
    VisualMetricsReport,
    compute_checkerboard_hpr_db,
)
from core.qa_lab.frame_extractor import (
    FrameExtractor,
    SourceColorMeta,
    build_zscale_rgb_filter,
    probe_source_color_meta,
)
from core.qa_lab.mp4_atoms import (
    AtomCheck,
    IsoBmffLayout,
    Mp4AtomsReport,
    audit_mp4_atoms,
    inspect_iso_bmff_boxes,
)
from core.qa_lab.mpv_ipc import (
    DEFAULT_MPV_PIPE,
    MpvActionResult,
    MpvIpcController,
    find_mpv_executable,
)
from core.qa_lab.runner import QAClickableAlert, QALabRunner, QAReport

__all__ = [
    "AtomCheck",
    "DEFAULT_MPV_PIPE",
    "FrameExtractor",
    "IsoBmffLayout",
    "Mp4AtomsReport",
    "MpvActionResult",
    "MpvIpcController",
    "QAClickableAlert",
    "QALabRunner",
    "QAReport",
    "SeamAlert",
    "SeamAuditReport",
    "SeamAuditor",
    "SourceColorMeta",
    "VisualAlert",
    "VisualMetrics",
    "VisualMetricsReport",
    "audit_mp4_atoms",
    "build_zscale_rgb_filter",
    "compute_checkerboard_hpr_db",
    "find_mpv_executable",
    "inspect_iso_bmff_boxes",
    "probe_source_color_meta",
]
