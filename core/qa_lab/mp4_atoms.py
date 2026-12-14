"""ISO BMFF container atom & ffprobe structural verifier for Concert Remaster Studio (ADR-06).

Zero external Python dependencies beyond stdlib + pydantic. Verifies sealed ``.mp4``/``.mkv``
masters against ADR-02 / ADR-06 invariants:
- Exact resolution (default ``1800x1200``)
- 10-bit pixel format ``yuv420p10le``
- Explicit BT.709 ``1-1-1 tv`` VUI + NCLC signaling
- Exact packet count (``ffprobe -count_packets`` == ``expected_frames``)
- Cloned ``SAR``/``DAR`` and CFR consistency
- Absence of corrupt or zero-byte video packets
- ``moov < mdat`` faststart atom layout for ISO BMFF ``.mp4`` containers
"""

from __future__ import annotations

import contextlib
import json
import struct
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.process_utils import hidden_subprocess_kwargs

QAStatus = Literal["PASS", "WARN", "FAIL"]


class AtomCheck(BaseModel):
    """Individual structural validation check."""

    name: str
    status: QAStatus
    expected: str
    actual: str
    detail: str = ""


class IsoBmffLayout(BaseModel):
    """Top-level ISO BMFF box order parsed directly from an ``.mp4`` file."""

    is_mp4: bool = False
    top_level_boxes: list[str] = Field(default_factory=list)
    moov_offset: int | None = None
    mdat_offset: int | None = None
    moov_before_mdat: bool | None = None


class Mp4AtomsReport(BaseModel):
    """Complete structural & bitstream audit report for a sealed ``.mp4`` or ``.mkv``."""

    file_path: str
    container_format: str
    file_size_bytes: int
    status: QAStatus
    width: int
    height: int
    codec_name: str
    profile: str
    pix_fmt: str
    color_primaries: str
    color_trc: str
    color_space: str
    color_range: str
    sar: str
    dar: str
    r_frame_rate: str
    avg_frame_rate: str
    fps_float: float
    is_cfr: bool
    nb_read_packets: int
    expected_frames: int | None = None
    duration_s: float
    corrupt_packets: int = 0
    zero_size_packets: int = 0
    iso_bmff: IsoBmffLayout = Field(default_factory=IsoBmffLayout)
    checks: list[AtomCheck] = Field(default_factory=list)


def inspect_iso_bmff_boxes(video_path: Path) -> IsoBmffLayout:
    """Parse top-level ISO BMFF atoms in pure Python to verify ``moov < mdat`` faststart."""
    if video_path.suffix.lower() not in {".mp4", ".m4v", ".mov"} or not video_path.is_file():
        return IsoBmffLayout(is_mp4=False)

    file_size = video_path.stat().st_size
    boxes: list[str] = []
    moov_offset: int | None = None
    mdat_offset: int | None = None

    with video_path.open("rb") as fh:
        offset = 0
        # Guard against malformed loops with a generous box cap
        for _ in range(512):
            if offset + 8 > file_size:
                break
            fh.seek(offset)
            header = fh.read(8)
            if len(header) < 8:
                break
            size32, box_type_bytes = struct.unpack(">I4s", header)
            box_type = box_type_bytes.decode("latin-1", errors="replace")

            if size32 == 1:
                ext = fh.read(8)
                if len(ext) < 8:
                    break
                box_size = struct.unpack(">Q", ext)[0]
                if box_size < 16:
                    break
            elif size32 == 0:
                box_size = file_size - offset
            else:
                box_size = size32
                if box_size < 8:
                    break

            boxes.append(box_type)
            if box_type == "moov" and moov_offset is None:
                moov_offset = offset
            elif box_type == "mdat" and mdat_offset is None:
                mdat_offset = offset

            next_offset = offset + box_size
            if next_offset <= offset:
                break
            offset = next_offset

    moov_before = (
        (moov_offset < mdat_offset)
        if (moov_offset is not None and mdat_offset is not None)
        else None
    )
    return IsoBmffLayout(
        is_mp4=True,
        top_level_boxes=boxes,
        moov_offset=moov_offset,
        mdat_offset=mdat_offset,
        moov_before_mdat=moov_before,
    )


def _parse_fraction_safe(raw: str, fallback: Fraction = Fraction(30000, 1001)) -> Fraction:
    try:
        if "/" in raw:
            num_s, den_s = raw.split("/", 1)
            num, den = int(num_s), int(den_s)
            if num > 0 and den > 0:
                return Fraction(num, den)
        val = float(raw)
        if val > 0:
            return Fraction(val).limit_denominator(10000)
    except Exception:
        pass
    return fallback


def _scan_video_packet_integrity(video_path: Path) -> tuple[int, int, int]:
    """Scan packet flags and byte sizes via ``ffprobe`` without full frame decode.

    Returns ``(packet_count, corrupt_packets, zero_size_packets)``.
    """
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=flags,size",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe packet scan failed for {video_path}: {proc.stderr.strip()}")

    pkt_count = 0
    corrupt = 0
    zero_size = 0
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        pkt_count += 1
        parts = line.split(",")
        # ffprobe outputs columns in requested order (size, flags or flags, size depending on build)
        size_val: int | None = None
        flags_val = ""
        for part in parts:
            tok = part.strip()
            if tok.isdigit():
                size_val = int(tok)
            else:
                flags_val = tok
        if size_val is not None and size_val <= 0:
            zero_size += 1
        if "C" in flags_val:
            corrupt += 1
    return pkt_count, corrupt, zero_size


def _parse_aspect_fraction(raw: str | None) -> Fraction | None:
    """Parse ``num:den`` or ``num/den`` aspect ratio into a positive reduced ``Fraction``."""
    if not raw:
        return None
    cleaned = str(raw).strip()
    if cleaned in ("", "N/A", "0:1", "0/1", "0:0", "0/0"):
        return None
    norm = cleaned.replace(":", "/")
    if "/" in norm:
        parts = norm.split("/", 1)
        try:
            num, den = int(parts[0]), int(parts[1])
            if num > 0 and den > 0:
                return Fraction(num, den)
        except ValueError:
            return None
    return None


def _worst_status(statuses: list[QAStatus]) -> QAStatus:
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def audit_mp4_atoms(
    video_path: Path,
    *,
    expected_width: int | None = 1800,
    expected_height: int | None = 1200,
    expected_frames: int | None = None,
    expected_sar: str | None = None,
    expected_dar: str | None = None,
    require_10bit_bt709: bool = True,
) -> Mp4AtomsReport:
    """Run structural ``ffprobe`` + ISO BMFF verification on a sealed master video."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video de salida no encontrado para auditoria QA: {path}")

    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            (
                "stream=codec_name,profile,width,height,pix_fmt,"
                "color_primaries,color_transfer,color_space,color_range,"
                "sample_aspect_ratio,display_aspect_ratio,r_frame_rate,avg_frame_rate,"
                "nb_read_packets,duration"
                ":format=format_name,duration,size"
            ),
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe fallo para {path}: {proc.stderr.strip()}")

    payload: dict[str, Any] = json.loads(proc.stdout or "{}")
    streams = payload.get("streams", [])
    if not streams:
        raise RuntimeError(f"No se encontro stream de video en {path}")

    s = streams[0]
    fmt = payload.get("format", {})

    width = int(s.get("width") or 0)
    height = int(s.get("height") or 0)
    codec_name = str(s.get("codec_name") or "unknown")
    profile = str(s.get("profile") or "unknown")
    pix_fmt = str(s.get("pix_fmt") or "unknown")
    color_primaries = str(s.get("color_primaries") or "unknown")
    color_trc = str(s.get("color_transfer") or "unknown")
    color_space = str(s.get("color_space") or "unknown")
    color_range = str(s.get("color_range") or "unknown")
    sar = str(s.get("sample_aspect_ratio") or "1:1")
    dar = str(s.get("display_aspect_ratio") or "")
    r_fps_raw = str(s.get("r_frame_rate") or "30000/1001")
    avg_fps_raw = str(s.get("avg_frame_rate") or r_fps_raw)
    nb_read_packets = int(s.get("nb_read_packets") or 0)
    file_size = int(fmt.get("size") or path.stat().st_size)

    r_fps = _parse_fraction_safe(r_fps_raw)
    avg_fps = _parse_fraction_safe(avg_fps_raw, fallback=r_fps)
    fps_float = float(r_fps)
    is_cfr = abs(float(r_fps) - float(avg_fps)) <= 0.05

    duration_s = 0.0
    for cand in (s.get("duration"), fmt.get("duration")):
        if cand is not None and str(cand) not in ("", "N/A"):
            with contextlib.suppress(ValueError, TypeError):
                val = float(cand)
                if val > 0:
                    duration_s = val
                    break
    if duration_s <= 0.0 and nb_read_packets > 0 and fps_float > 0:
        duration_s = nb_read_packets / fps_float

    scanned_pkts, corrupt_pkts, zero_size_pkts = _scan_video_packet_integrity(path)
    if nb_read_packets == 0 and scanned_pkts > 0:
        nb_read_packets = scanned_pkts

    iso_bmff = inspect_iso_bmff_boxes(path)
    checks: list[AtomCheck] = []

    # 1. Exact resolution check
    if expected_width is not None and expected_height is not None:
        res_ok = width == expected_width and height == expected_height
        checks.append(
            AtomCheck(
                name="resolution",
                status="PASS" if res_ok else "FAIL",
                expected=f"{expected_width}x{expected_height}",
                actual=f"{width}x{height}",
                detail="Resolucion exacta del lienzo Master."
                if res_ok
                else f"Resolucion difiere del objetivo ({width}x{height} != {expected_width}x{expected_height}).",
            )
        )
    else:
        checks.append(
            AtomCheck(
                name="resolution",
                status="PASS" if (width > 0 and height > 0) else "FAIL",
                expected=">0x>0",
                actual=f"{width}x{height}",
            )
        )

    # 2. 10-bit pixel format
    if require_10bit_bt709:
        pix_ok = pix_fmt == "yuv420p10le"
        checks.append(
            AtomCheck(
                name="pixel_format_10bit",
                status="PASS" if pix_ok else "FAIL",
                expected="yuv420p10le",
                actual=pix_fmt,
                detail="Flujo 10-bit end-to-end verificado."
                if pix_ok
                else f"Formato de pixel invalido: {pix_fmt} (esperado yuv420p10le).",
            )
        )

        # 3. BT.709 1-1-1 tv VUI + NCLC
        vui_ok = (
            color_primaries == "bt709"
            and color_trc == "bt709"
            and color_space == "bt709"
            and color_range == "tv"
        )
        checks.append(
            AtomCheck(
                name="bt709_vui_nclc",
                status="PASS" if vui_ok else "FAIL",
                expected="bt709/bt709/bt709 tv",
                actual=f"{color_primaries}/{color_trc}/{color_space} {color_range}",
                detail="Senalizacion BT.709 1-1-1 tv valida."
                if vui_ok
                else "Falta senalizacion explicita BT.709 1-1-1 tv en VUI/NCLC.",
            )
        )

    # 4. Exact packet count (nb_read_packets)
    if expected_frames is not None:
        pkt_ok = nb_read_packets == expected_frames
        checks.append(
            AtomCheck(
                name="packet_count",
                status="PASS" if pkt_ok else "FAIL",
                expected=str(expected_frames),
                actual=str(nb_read_packets),
                detail="Conteo exacto de cuadros verificado con ffprobe -count_packets."
                if pkt_ok
                else f"Conteo de paquetes difiere: {nb_read_packets} != {expected_frames}.",
            )
        )
    else:
        checks.append(
            AtomCheck(
                name="packet_count",
                status="PASS" if nb_read_packets > 0 else "FAIL",
                expected=">0",
                actual=str(nb_read_packets),
            )
        )

    # 5. CFR timing check
    checks.append(
        AtomCheck(
            name="cfr_timing",
            status="PASS" if is_cfr else "WARN",
            expected=r_fps_raw,
            actual=avg_fps_raw,
            detail="Cadencia CFR constante confirmada."
            if is_cfr
            else f"Posible deriva VFR: r_frame_rate={r_fps_raw} vs avg={avg_fps_raw}.",
        )
    )

    # 6. SAR / DAR validity & rational cloning check
    actual_sar_f = _parse_aspect_fraction(sar)
    derived_dar = (
        Fraction(width, height) * actual_sar_f
        if width > 0 and height > 0 and actual_sar_f is not None
        else None
    )
    declared_dar = _parse_aspect_fraction(dar)
    actual_dar_f = declared_dar or derived_dar
    exp_sar_f = _parse_aspect_fraction(expected_sar)
    exp_dar_f = _parse_aspect_fraction(expected_dar)

    inconsistent = declared_dar is not None and derived_dar is not None and declared_dar != derived_dar
    if actual_sar_f is None or actual_dar_f is None or inconsistent:
        sar_status: QAStatus = "FAIL"
    elif exp_dar_f is not None:
        sar_status = "PASS" if actual_dar_f == exp_dar_f else "WARN"
    else:
        sar_status = "WARN" if exp_sar_f is not None and actual_sar_f != exp_sar_f else "PASS"
    checks.append(
        AtomCheck(
            name="sar_dar",
            status=sar_status,
            expected=f"SAR={expected_sar or 'valid'} DAR={expected_dar or 'valid'}",
            actual=f"SAR={sar} DAR={dar or 'N/A'}",
            detail="Relacion de aspecto SAR/DAR valida."
            if sar_status == "PASS"
            else "SAR/DAR difiere del origen o no esta declarado.",
        )
    )

    # 7. Corrupt / zero-size packets
    integrity_ok = corrupt_pkts == 0 and zero_size_pkts == 0
    checks.append(
        AtomCheck(
            name="packet_integrity",
            status="PASS" if integrity_ok else "FAIL",
            expected="0 corrupt, 0 empty",
            actual=f"{corrupt_pkts} corrupt, {zero_size_pkts} empty",
            detail="Cero paquetes corruptos o vacios detectados."
            if integrity_ok
            else f"Se detectaron {corrupt_pkts} paquetes corruptos y {zero_size_pkts} vacios.",
        )
    )

    # 8. MP4 faststart (moov < mdat)
    if iso_bmff.is_mp4 and iso_bmff.moov_before_mdat is not None:
        checks.append(
            AtomCheck(
                name="mp4_faststart_moov",
                status="PASS" if iso_bmff.moov_before_mdat else "WARN",
                expected="moov < mdat",
                actual="moov < mdat" if iso_bmff.moov_before_mdat else "mdat < moov",
                detail="Atomo moov al inicio (+faststart)."
                if iso_bmff.moov_before_mdat
                else "Atomo moov posterior a mdat (sin +faststart).",
            )
        )

    overall = _worst_status([c.status for c in checks])
    return Mp4AtomsReport(
        file_path=str(path),
        container_format=str(fmt.get("format_name") or path.suffix.lstrip(".")),
        file_size_bytes=file_size,
        status=overall,
        width=width,
        height=height,
        codec_name=codec_name,
        profile=profile,
        pix_fmt=pix_fmt,
        color_primaries=color_primaries,
        color_trc=color_trc,
        color_space=color_space,
        color_range=color_range,
        sar=sar,
        dar=dar,
        r_frame_rate=r_fps_raw,
        avg_frame_rate=avg_fps_raw,
        fps_float=round(fps_float, 6),
        is_cfr=is_cfr,
        nb_read_packets=nb_read_packets,
        expected_frames=expected_frames,
        duration_s=round(duration_s, 3),
        corrupt_packets=corrupt_pkts,
        zero_size_packets=zero_size_pkts,
        iso_bmff=iso_bmff,
        checks=checks,
    )
