"""ADR-04 16-bit Internal DVD NTSC Premaster VapourSynth Pipeline (Chain C / D).

Executed via ``vspipe -c y4m premaster.vpy - --arg plan_path=/path/to/premaster_plan.json``.

Hard ADR-04 Bans Enforced:
- ZERO ``havsfunc`` (uses ``vs-jetpack`` ``vsdeinterlace.QTempGaussMC``).
- ZERO ``estdif`` or slow neural deinterlacers.
- ZERO aggressive grain flattening (BM3D / SCUNet) or pre-sharpening before SeedVR2.
- Mandatory SD->HD color matrix conversion ``SMPTE 170M (BT.601) -> BT.709`` in 16-bit
  via ``zimg`` with ``dither_type="error_diffusion"`` to ``YUV420P10``.
"""

from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path
from typing import Any

import vapoursynth as vs  # type: ignore[import-not-found]

core = vs.core


def _load_plan() -> dict[str, Any]:
    raw_path = globals().get("plan_path") or os.environ.get("CRS_PREMASTER_PLAN_PATH") or ""
    if not raw_path:
        raise RuntimeError("Falta plan_path o CRS_PREMASTER_PLAN_PATH para premaster.vpy.")
    return json.loads(Path(str(raw_path)).read_text(encoding="utf-8"))


def _apply_mirror_pad(clip: vs.VideoNode, left: int, right: int, top: int, bottom: int) -> vs.VideoNode:
    """Apply sacrificable reflection padding to reach exact mod-32/mod-64 static TRT geometry."""
    out = clip
    if left > 0:
        l_strip = core.std.FlipHorizontal(core.std.Crop(out, right=out.width - left))
        out = core.std.StackHorizontal([l_strip, out])
    if right > 0:
        r_strip = core.std.FlipHorizontal(core.std.Crop(out, left=out.width - right))
        out = core.std.StackHorizontal([out, r_strip])
    if top > 0:
        t_strip = core.std.FlipVertical(core.std.Crop(out, bottom=out.height - top))
        out = core.std.StackVertical([t_strip, out])
    if bottom > 0:
        b_strip = core.std.FlipVertical(core.std.Crop(out, top=out.height - bottom))
        out = core.std.StackVertical([out, b_strip])
    return out


def _run_qtgmc_jetpack(
    clip: vs.VideoNode,
    *,
    tff: bool,
    fps_divisor: int,
) -> vs.VideoNode:
    """Run ``vs-jetpack`` ``QTempGaussMC`` (``LosslessMode.PRESHARPEN``, ``SourceMatch=1``, ``tr=1``, ``sharpen=0.0``)."""
    from vsdeinterlace import QTempGaussMC  # type: ignore[import-not-found]

    out = (
        QTempGaussMC()
        .prefilter(tr=1)
        .analyze(force_tr=1)
        .denoise(tr=1)
        .basic(tr=1)
        .source_match(iterations=1)
        .lossless(mode=QTempGaussMC.LosslessMode.PRESHARPEN)
        .sharpen(strength=0.0)
        .final(tr=1)
        .motion_blur(fps_divisor=fps_divisor)
        .deinterlace(clip, tff=tff)
    )
    return out


def _apply_cadence_restoration(clip: vs.VideoNode, plan: dict[str, Any]) -> vs.VideoNode:
    method = str(plan.get("deinterlace_method") or "none")
    tff = str(plan.get("field_order") or "TFF").upper() != "BFF"
    order_int = 1 if tff else 0

    if method in ("none", "bestsource_rff_off"):
        return clip

    if method == "vivtc_nnedi3":
        matched = core.vivtc.VFM(clip, order=order_int, mode=1, cthresh=9)
        if hasattr(core, "znedi3"):
            deint = core.znedi3.nnedi3(clip, field=order_int)
            matched = core.std.FrameEval(
                matched,
                lambda n, f: deint if f.props.get("_Combed", 0) else matched,
                prop_src=matched,
            )
        return core.vivtc.VDecimate(matched, cycle=5)

    if method in ("qtgmc_srestore_25p", "qtgmc_srestore_23976p"):
        bobbed = _run_qtgmc_jetpack(clip, tff=tff, fps_divisor=1)
        frate = 25.0 if method == "qtgmc_srestore_25p" else (24000.0 / 1001.0)
        try:
            from srestore import sRestoreMUVs  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("La cadencia entremezclada requiere el modulo independiente srestore.") from exc
        return sRestoreMUVs(bobbed, frate=frate)

    if method == "qtgmc_hero_5994p":
        return _run_qtgmc_jetpack(clip, tff=tff, fps_divisor=1)

    return _run_qtgmc_jetpack(clip, tff=tff, fps_divisor=2)


def _apply_surgical_cleanup_16bit(clip: vs.VideoNode, profile: str) -> vs.VideoNode:
    """16-bit internal surgical cleanup (Chain C / Chain D) preserving organic concert grain."""
    out = clip
    if profile == "full_dpir":
        # Chain D (< 4.2 Mbps): vsmlrt.DPIR TRT FP16 clamped strictly to strength <= 8.0
        try:
            from vsmlrt import DPIR, Backend  # type: ignore[import-not-found]

            dpir_strength = min(8.0, 7.5)
            rgb = core.resize.Bicubic(out, format=vs.RGBS, matrix_in_s="170m")
            cleaned_rgb = DPIR(rgb, strength=dpir_strength, model=0, backend=Backend.TRT(fp16=True))
            out = core.resize.Bicubic(cleaned_rgb, format=vs.YUV420P16, matrix_s="170m")
        except Exception:
            try:
                from vsdeblock import deblock_qed  # type: ignore[import-not-found]

                out = deblock_qed(out, quant1=20, quant2=24)
            except Exception:
                pass
    elif profile == "balanced":
        try:
            from vsdeblock import deblock_qed  # type: ignore[import-not-found]

            out = deblock_qed(out, quant1=16, quant2=20)
        except Exception:
            pass
        try:
            from vsdehalo import fine_dehalo  # type: ignore[import-not-found]

            out = fine_dehalo(out, rx=2.0, ry=2.0, darkstr=0.0, brightstr=0.6)
        except Exception:
            pass

    # Masked debanding (FDoG + adg_mask) with dynamic_grain=True across all profiles
    try:
        from vsmasktools import FDoG, adg_mask  # type: ignore[import-not-found]

        edge_mask = FDoG().edgemask(out)
        luma_mask = adg_mask(out, luma_scaling=8.0)
        detail_mask = core.std.Expr([edge_mask, luma_mask], "x y max")
    except Exception:
        detail_mask = None

    debanded = out
    if hasattr(core, "placebo") and hasattr(core.placebo, "Deband"):
        debanded = core.placebo.Deband(out, iterations=2, threshold=3.0, radius=12.0, grain=4.0)
    elif hasattr(core, "neo_f3kdb"):
        debanded = core.neo_f3kdb.Deband(
            out, range=15, y=36, cb=28, cr=28, grainy=24, grainc=16, dynamic_grain=True
        )

    if detail_mask is not None:
        return core.std.MaskedMerge(debanded, out, detail_mask)
    return debanded


def build_premaster_clip(plan: dict[str, Any]) -> vs.VideoNode:
    """Build complete ADR-04 16-bit internal -> 10-bit BT.709 premaster clip."""
    source_path = str(plan["source_path"])
    deint_method = str(plan.get("deinterlace_method") or "none")
    use_rff = deint_method != "bestsource_rff_off"

    # 1. BestSource exact frame-accurate source
    clip = core.bs.VideoSource(source=source_path, rff=use_rff)

    # 2. Optional vapoursynth-composite dot-crawl restore STRICTLY BEFORE deinterlacing
    if bool(plan.get("enable_composite_restore", False)) and hasattr(core, "composite"):
        clip = core.composite.Restore(clip, standard="ntsc")

    # 3. Cadence restoration (IVTC / QTempGaussMC / sRestore)
    clip = _apply_cadence_restoration(clip, plan)

    # 4. Promote to 16-bit internal processing
    clip = core.resize.Point(clip, format=vs.YUV420P16)

    # 5. Overscan crop + optional bbmod + sacrificable mirror_pad to fixed mod-32/mod-64 canvas
    geom = plan.get("geometry") or {}
    crop = geom.get("overscan_crop") or {}
    c_l, c_r = int(crop.get("left", 0)), int(crop.get("right", 0))
    c_t, c_b = int(crop.get("top", 0)), int(crop.get("bottom", 0))
    if any(v > 0 for v in (c_l, c_r, c_t, c_b)):
        clip = core.std.Crop(clip, left=c_l, right=c_r, top=c_t, bottom=c_b)

    if bool(plan.get("enable_bbmod", False)):
        try:
            from vsrgtools import bbmod  # type: ignore[import-not-found]

            clip = bbmod(clip, left=2, right=2, top=2, bottom=2)
        except Exception:
            pass

    mpad = geom.get("mirror_pad") or {}
    clip = _apply_mirror_pad(
        clip,
        left=int(mpad.get("left", 0)),
        right=int(mpad.get("right", 0)),
        top=int(mpad.get("top", 0)),
        bottom=int(mpad.get("bottom", 0)),
    )

    # 6. Surgical 16-bit cleanup (minimal / balanced / full_dpir)
    clip = _apply_surgical_cleanup_16bit(clip, str(plan.get("cleanup_profile") or "balanced"))

    # 7. Mandatory SD->HD color matrix SMPTE 170M (BT.601) -> BT.709 in 16-bit with zimg error_diffusion
    src_matrix = str(plan.get("source_matrix") or "170m")
    clip = core.resize.Spline36(
        clip,
        format=vs.YUV420P10,
        matrix_in_s=src_matrix,
        matrix_s="709",
        transfer_in_s="601" if src_matrix == "170m" else "709",
        transfer_s="709",
        primaries_in_s="170m" if src_matrix == "170m" else "709",
        primaries_s="709",
        range_in_s="limited",
        range_s="limited",
        dither_type="error_diffusion",
    )

    # 8. Stamp exact rational SAR and explicit BT.709 1-1-1 limited TV frame properties
    out_sar_raw = str(geom.get("out_sar") or "1:1").replace(":", "/")
    sar_frac = Fraction(out_sar_raw) if "/" in out_sar_raw else Fraction(1, 1)
    clip = core.std.SetFrameProps(
        clip,
        _SARNum=int(sar_frac.numerator),
        _SARDen=int(sar_frac.denominator),
        _Matrix=1,
        _Transfer=1,
        _Primaries=1,
        _ColorRange=1,
    )
    fps_num = int(plan.get("target_fps_num") or 30000)
    fps_den = int(plan.get("target_fps_den") or 1001)
    if Fraction(clip.fps_num, clip.fps_den) != Fraction(fps_num, fps_den):
        raise RuntimeError("La restauracion de cadencia no produjo la tasa del plan.")
    return clip


_PLAN = _load_plan()
build_premaster_clip(_PLAN).set_output()
