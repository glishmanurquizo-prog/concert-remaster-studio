# ADR-06: Laboratorio QA Automatizado y Certificación de Masters (core/qa_lab/)
- **Fecha:** Diciembre 2026
- **Estado:** Arbitrado y Sellado para Producción v2.0

## 1. Decisión Ganadora
- **Arquitectura en 2 Niveles (`qa_report.json` + `contact_sheet_ab.webp` + `qa_report.html`):**
  - **Nivel 1 — Fast Gate (< 5 s, obligatorio en el 100% de canciones):**
    1. *Bitstream & Contenedor (`mp4_atoms.py` + `ffprobe`):* Zero-decode ISO BMFF (`moov < mdat`, `stts` CFR puro, `stsz` conteo exacto `N` o `2N`, `Main 10`, `yuv420p10le`, VUI+NCLC `BT.709 1-1-1 tv`, `SAR/DAR` contra manifiesto, `|dur_v - dur_a| <= 50 ms`). **FAIL bloqueante**.
    2. *Detector Negro/NaN (Issue #17014):* Pre-cribado `stsz` (< 1 ms) + verificación de píxel contra Premaster. **FAIL bloqueante**.
    3. *Seam Inspector (`600k-1 | 600k` y `1200k-2 | 1200k` en 59.94p):* Ventana 21f vía NVDEC (`TorchCodec 1.0` / FFmpeg) + `DISOpticalFlow FAST` + Z-score MAD en color/entropía/flujo + persistencia escalón (inmune a cortes reales y flashes).
    4. *Anti-Checkerboard FFT 2D inmune a Overscan:* Recorte activo `p95 + 16 px`, Laplaciano `ksize=1`, ventana Hann 2D, `rfft2(1024x1024)` sobre 6 cuadros estratégicos evaluando el **2.º valor más alto** (`HPR_nyq_diag < 15 dB` PASS, `> 26 dB` FAIL).
    5. *Evidencia Visual A/B:* Hoja de contacto de **8 slots** con zoom 200% (`2` rostros `YuNet`, humo oscuro, estrobo, frontera `599|600`, peor costura, `2` anomalías/detalle final).
  - **Nivel 2 — Auditoría Profunda (~16–25 s, en canarios y auto-escalado ante WARN):**
    6. *Fidelidad de compresión:* **`FFVship` backend CUDA obligatorio** (`SSIMULACRA2` + `CVVDP` en ventanas direccionadas con `--start/--end`), **`libvmaf` 10-bit** (`vmaf_v1.0.16_hfr_3d0h` con respaldo automático a `vmaf_v0.6.1` + `CAMBI`) y `vf_xpsnr`.
    7. *Shimmer en humo (`LCH-TWR`):* Residual de warping bidireccional con 2.ª derivada temporal Weber (`< 45` PASS, `>= 85` FAIL, inmune a flashes).
    8. *Auditor VFI RIFE 2x:* Escaneo NVDEC `360x240` cruzado con **`vfi_decisions.json`** de `ADR-02` (excluye holds legítimos de 1 cuadro en estrobos con `|ΔL| > 0.25`; alerta si `false_freeze_pct >= 0.8%` o `linear_blend_pct >= 0.5%`).
    9. *Triaje NR-VQA (`DOVER-Mobile` + `topiq_nr-face`):* Estrictamente `advisory_only: true` (**nunca puede disparar FAIL**, basado en `QoMEX 2026`).

## 2. Opciones Descartadas (Prohibidas)
- Backend Vulkan de `Vship 5.1.1` (bug que infla SSIMULACRA2 hasta +17 pts).
- Recortes `-c copy` para alimentar métricas de referencia (desfase de *lead frames* en `ffms2`).
- Rechazar automáticamente SeedVR2 usando NR-VQA sin referencia.