# ADR-05: Ingeniería de Audio en Conciertos y Sincronía A/V Broadcast (core/audio_master/)
- **Fecha:** Diciembre 2026
- **Estado:** Sellado para Producción v2.0

## 1. Decisión Ganadora
- **Ingesta segura obligatoria:** Inyectar **`-drc_scale 0` antes de `-i`** en toda decodificación AC-3/DVD; alinear offset `audio_start_time - video_start_time` a `PTS = 0`; operar todo el procesamiento interno en **`float32` a `48 kHz`** y cuantizar a 24 bits con dither TPDF solo al exportar.
- **Downmix 5.1 -> 2.0 inteligente:** Evaluar RMS de canales `SL/SR` (soportando `5.1` y `5.1(side)`), descartar LFE por defecto (ITU-R BS.775-4) y atenuar traseros si el público/reverb excede `-6 dB` frente al frente.
- **Enrutamiento de 3 Perfiles por Evidencia Acústica (`analyzer.py` + `router.py`):**
  - **Perfil A (Purista Bit-Exact):** Default cuando no hay clipping ni defectos graves; cero alteración espectral/dinámica.
  - **Perfil B (DSP Clásico — 5–15 s CPU):** DC offset + HPF Butterworth fase mínima 28 Hz (`12 dB/oct`) -> `adeclip method=save` (si `clipped_runs >= 5`) -> HPF 90 Hz solo en Side (M/S) si fase `< 120 Hz` es `< +0.30` -> EQ suave `Spotify Pedalboard` (±2 dB máx.) -> compresor condicional (`attack=30 ms`, GR <= 2 dB) -> ganancia lineal medida por `ebur128=peak=true` + **`Pedalboard BrickwallLimiter(true_peak=True)` 4x** (`-1.0 dBTP` archivo / `-1.5 dBTP` lossy).
  - **Perfil C (Híbrido IA Diferencial — Opt-in / casos degradados):** Puente SoX VHQ `48 <-> 44.1 kHz` -> `BS-RoFormer-SW` (6 stems) + especialistas en vivo (`mel_band_roformer_crowd`, `DeReverb anvuew`, `SCNet XL IHF`) -> **recombinación diferencial en fase cero (`sosfiltfilt`)** preservando el residual exacto `R_48k` (±1.5 a ±3.5 dB). BWE apagado por defecto; solo `Apollo` (`f_cut` 13–16.5 kHz) o `UniverSR` (`f_cut < 13 kHz`) con cruce `LR4`.
- **Doble Entregable por Prohibición de `elst` en YouTube:**
  1. **Archivo Maestro / Subida YouTube:** `.mkv` con **`FLAC 24-bit / 48 kHz`** (`-cues_to_front 1`) o `.mov` con `LPCM 24-bit` -> **0 muestras de priming y 0 `elst`**.
  2. **Distribución Universal:** `.mp4` con **`AAC-LC 320k CBR / 48 kHz`** (`FFmpeg 9.1 NMR` con 21.33 ms priming, o `libfdk_aac -cutoff 18000` si FFmpeg <= 9.0) + `elst` + `-movflags +faststart`.
- **Certificación de Sincronía (`sync_verifier.py`):** Test de impulso de Dirac + correlación **GCC-PHAT** en 3 ventanas (Inicio/Centro/Fin). Criterio bloqueante: **`|offset_ms| < 5.0`** y **`|drift_ms| < 1.0`**.

## 2. Opciones Descartadas (Prohibidas)
- Decodificar AC-3 sin `-drc_scale 0`.
- Usar FFmpeg `loudnorm` como limitador final (revierte silenciosamente a compresión dinámica).
- Modelos BWE de habla (`NovaSR`, `LavaSR v2`, `AP-BWE`) y `AudioSR` en música en vivo.
- Recombinar stems IA en bruto sin residual `R_48k` ni fase lineal.