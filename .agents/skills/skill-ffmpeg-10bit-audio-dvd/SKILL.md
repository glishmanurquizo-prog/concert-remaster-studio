---
name: skill-ffmpeg-10bit-audio-dvd
description: Use when building or editing core/ingest_premaster/, core/color_and_vfi/, or core/audio_master/ (VapourSynth DVD premaster, Oklab 10-bit P010LE, NVENC HEVC, RIFE v4.25 TRT, or concert audio mastering/sync).
---
# Skill: DVD Premaster, 10-bit Oklab, VFI 59.94 fps & Concert Audio (`ADR-02`, `ADR-04`, `ADR-05`)

## DVD Premaster (`core/ingest_premaster/`)
- Run 3-layer `cadence_probe.py` (ffprobe RFF + ffmpeg `idet` + VapourSynth `VFM/VDecimate/Bob` + overscan) -> `premaster_plan.json`.
- Telecine `23.976p` -> always IVTC (`BestSource(rff=False)` or `VIVTC` + NNEDI3 fallback) to save 20% Modal cost.
- `29.97i` real -> default `vs-jetpack QTempGaussMC` (`nnedi3vk/vszipcu` + `MVUtensils`, `PRESHARPEN`, `SourceMatch=1`, `tr=1`, `sharpen=0.0`, `fps_divisor=2` -> `29.97p`); `fps_divisor=1` (`59.94p`) only in explicit Hero 2x mode.
- Overscan: crop black bars + sacrificable `mirror_pad` to fixed mod-32/mod-64 canvas (record `post_seedvr2_unpad` in manifest).
- Color matrix: convert `SMPTE 170M (BT.601) -> BT.709` in 16-bit (`zimg`, `error_diffusion`). Read 10-bit inputs in Stage 1 via FFmpeg `zscale -> rgb48le` (never `cv2.VideoCapture`).

## 10-bit Color, NVENC & VFI (`core/color_and_vfi/`)
- Keep VAE output in `FP16/FP32` (never `BF16`), reference in `FP16`, run **Oklab FP32 + Bilateral Temporal FIR (`R=8`)** across the 8-frame overlap, apply Bayer 8x8 dither (±0.5 LSB), pack `P010LE` (`val_10bit << 6`) on GPU.
- Stage 2 intermediate: `hevc_nvenc -profile:v main10 -pix_fmt p010le -rc constqp -qp 7 -bf 0`.
- Stage 3 master: `hevc_nvenc -profile:v main10 -pix_fmt p010le -preset p7 -tune hq -multipass fullres -bf 3 -b_ref_mode middle -rc-lookahead 32 -spatial-aq 1 -aq-strength 8 -temporal-aq 0 -tag:v hvc1` (`45M` 30p / `60M` 60p), explicit BT.709 `1-1-1 tv` VUI+NCLC, cloned `SAR/DAR`, NO `-shortest`, NO `-tune uhq`.
- VFI: `Practical-RIFE v4.25` TensorRT FP16 (`BS=4..8`) + `PyNvVideoCodec 2.2.4` zero-copy P010 + 4-signal anti-flash classifier; output exact `2*N` frames at `60000/1001` and write `vfi_decisions.json`.

## Concert Audio (`core/audio_master/`)
- Always pass `-drc_scale 0` BEFORE `-i` for AC-3/DVD. Process internally in `float32` 48 kHz.
- Profiles A (Purista), B (DSP: 28 Hz HPF + `adeclip method=save` + M/S 90 Hz + Pedalboard EQ + `ebur128` linear gain + `BrickwallLimiter` 4x True Peak; never `loudnorm`), C (BS-RoFormer-SW differential zero-phase recombination `sosfiltfilt` preserving `R_48k`; ban speech BWE models).
- Dual delivery: `.mkv` with `FLAC 24-bit/48 kHz` (0 priming, 0 `elst` for YouTube/Archive) + `.mp4` with `AAC-LC 320k` (`FFmpeg 9.1 NMR` or `libfdk_aac -cutoff 18000`) + `+faststart`. Verify `|offset| < 5.0 ms` and `|drift| < 1.0 ms` via GCC-PHAT.