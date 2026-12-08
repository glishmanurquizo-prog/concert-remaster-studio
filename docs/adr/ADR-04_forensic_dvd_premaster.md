# ADR-04: Ingesta y Premastering Forense de Conciertos DVD NTSC (core/ingest_premaster/)
- **Fecha:** Diciembre 2026
- **Estado:** Arbitrado y Sellado para Producción v2.0

## 1. Decisión Ganadora
- **Diagnóstico automático de 3 capas (`cadence_probe.py`):** (1) `ffprobe` (`repeat_pict` RFF >= 98%, `SAR/DAR`, colorimetría) + (2) `ffmpeg idet` multi-ventana + (3) VapourSynth (`VFM _Combed` + `VDecimate dryrun` + Bob MD/FD + detección multi-toma de overscan) -> emite `premaster_plan.json`.
- **Política Temporal Arbitrada (Calidad vs Presupuesto):**
  - **Soft/Hard Telecine (`23.976p`):** SIEMPRE `BestSource(rff=False)` o `VIVTC` + fallback NNEDI3 -> enviar `23.976p` limpio a SeedVR2 (**ahorro automático `-20%` en Modal**).
  - **Field-Blended (PAL->NTSC):** `QTempGaussMC(tr=1)` + `sRestore`/`deblendS` (`25p` o `23.976p`).
  - **29.97i Real (cámara TV/video):**
    - *Modo Estándar (Default):* `QTempGaussMC` (`fps_divisor=2` -> `29.97p`) -> SeedVR2 -> `RIFE v4.25 TRT` a `59.94p` (evita duplicar factura Modal).
    - *Modo Hero 2x (Opt-in explícito):* `QTempGaussMC` (`fps_divisor=1` -> `59.94p` nativo) -> SeedVR2 omitiendo RIFE (doble costo Modal, máxima pureza temporal para canciones emblemáticas).
- **Cadena Premaster GPU por defecto (`Cadena C`, 16-bit interno, ~41.5 s / 3 min):** `BestSource` -> (`vapoursynth-composite` SOLO si hay *dot crawl*, antes de desentrelazar) -> `vs-jetpack QTempGaussMC` (`nnedi3vk/vszipcu` + `MVUtensils`, `LosslessMode.PRESHARPEN`, `SourceMatch=1`, `tr=1`, `sharpen=0.0`) -> `deblock_qed` suave (o `vsmlrt.DPIR` TRT FP16 `str<=8` en `Cadena D` para DVDs <4.2 Mbps) -> `fine_dehalo` condicional -> `placebo_deband`/`neo_f3kdb` (`dynamic_grain=True`) enmascarado con `FDoG + adg_mask`.
- **Overscan y Geometría compatible con TensorRT estático (Estrategia C):** Recorte limpio del overscan negro + **`mirror_pad` sacrificable a lienzo fijo mod-32/mod-64** (manteniendo geometría constante para los tiles `2x2` de SeedVR2/TRT) + `post_seedvr2_unpad` exacto registrado en el manifiesto.
- **Matriz SD -> HD obligatoria:** Conversión `SMPTE 170M (BT.601) -> BT.709` en 16-bit con `zimg` (`error_diffusion`) + entrega del Premaster en 10-bit (`x264 10-bit CRF 10` o `FFV1 10-bit`), leído en Stage 1 vía pipe `ffmpeg zscale -> rgb48le / uint16` (jamás `cv2.VideoCapture` 8-bit).

## 2. Opciones Descartadas (Prohibidas)
- `havsfunc.QTGMC` CPU-only (7–15 min y roturas HBD tras refactor `vs-jetpack`).
- `estdif` (aliasing) y desentrelazadores neurales `DeF/DfConvEkSA` (5–6 fps en RTX 4090).
- Planchar grano natural con BM3D/SCUNet agresivo o pre-enfocar con USM/CAS antes de SeedVR2.
- Recortes de resolución variable (`1760/1776/1792`) sin `mirror_pad` si hay engines TensorRT fijos.