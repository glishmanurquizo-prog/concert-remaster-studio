# ADR-02: Pipeline 10-bit End-to-End, Colorimetría Oklab, VFI 59.94 fps y Codificación NVENC
- **Fecha:** Diciembre 2026
- **Estado:** Sellado para Producción v2.0

## 1. Decisión Ganadora
- **10-bit End-to-End real:**
  - Salida del VAE en `FP16`/`FP32` (PROHIBIDO `BF16` en salida VAE/color por ULP 1.71x–3.42x más grueso que 10-bit TV).
  - Referencia cromática escalada retenida en `FP16` (reemplaza `ref_useful_u8`).
  - Empaquetado GPU directo `RGB FP32 -> P010LE (val_10bit << 6)` con **dithering Bayer 8x8** (±0.5 LSB) -> intermedio Stage 2 en **`hevc_nvenc -profile:v main10 -pix_fmt p010le -rc constqp -qp 7 -bf 0`** directo en GPU (elimina `libx264` 8-bit CPU y reduce banding RMS en 27.3x).
- **Colorimetría y Costuras:** **Oklab FP32** + **Filtro Bilateral Temporal FIR (`R=8`)** consciente de cortes sobre el solape real de `8` cuadros (corrige desvío azul->púrpura de CIELAB a `0.00°`, reduce bombeo 4.2x y empata fronteras `599|600` con error `0.00e+00`).
- **Codificación Master Final (Stage 3):** **`hevc_nvenc` Main10 (`p010le`)**, `-preset p7 -tune hq -multipass fullres -bf 3 -b_ref_mode middle -rc-lookahead 32 -spatial-aq 1 -aq-strength 8 -temporal-aq 0` (`45 Mbps` @ 29.97p / `60 Mbps` @ 59.94p), VUI y NCLC explícitos **BT.709 `1-1-1` tv** (`-bsf:v hevc_metadata=...` + `-movflags +write_colr+faststart`), clonado exacto `SAR/DAR`, sin `-shortest` en video.
- **VFI 59.94 fps (`60000/1001` exacto):** **`Practical-RIFE v4.25`** compilado a **TensorRT FP16 (`batch_size=4..8`)** + transporte zero-copy **`PyNvVideoCodec 2.2.4` (`P010 -> VRAM -> P010`)**, con **Detector Blindado de 4 Señales** (`INTERPOLATE`, `WHIP_PAN [scale=0.5]`, `FLASH [Hold/Dup]`, `CUT [Hard Dup]`). `BiM-VFI` queda solo como modo quirúrgico opcional en Blackwell para tramos extremos.

## 2. Opciones Descartadas (Prohibidas)
- `-spatial-aq 1` + `-temporal-aq 1` simultáneos (conflicto de bits según NVIDIA SDK 13.1).
- `-tune uhq` en Blackwell (lava grano fino y bugs EOF/10-bit).
- `av1_nvenc` para Master Archival (sin soporte nativo en Premiere 26.x y peor retención de grano).
- `RIFE v4.26 heavy` (artefactos en baquetas/guitarras), modelos VFI de difusión (alucinan trastes/dedos) y suavizado Savitzky-Golay/EMA en color (destruye flashes).

## 3. Contrato Compartido con EXP-06 (QA)
- El motor VFI exporta obligatoriamente `vfi_decisions.json` registrando por cuadro el estado (`FLASH`, `CUT`, `WHIP_PAN`, `INTERPOLATE`) para que `core/qa_lab/temporal_vfi.py` no penalice holds legítimos de 1 cuadro en estrobos como `false_freeze_pct`.
- Decorador obligatorio en helpers CUDA: `@torch.no_grad()` (nunca `@torch.inference_mode()`).