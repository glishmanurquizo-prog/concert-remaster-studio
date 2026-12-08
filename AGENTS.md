# AGENTS.md — Concert Remaster Studio (Rules for Codex)

## Core Architecture
- Source of truth: `docs/adr/ADR-01.md` through `ADR-07.md`. Never violate an ADR.
- Stack: Python 3.12 (`uv`), PyTorch `cu130` (CUDA 13.0), Modal SDK (RTX-PRO-6000 Blackwell `sm_120`), VapourSynth `vs-jetpack`, FastAPI + SQLite WAL + React 19/Vite.
- Code/symbols/comments in English; UI labels & console telemetry in technical Spanish without emojis.

## Hard Silicon & Pipeline Bans (NEVER VIOLATE)
- BANNED: `--fast fp16_accumulation` globally (causes DiT black screen, Issue #17014). Enable `comfy_kitchen.fp16_conv3d` ONLY in VAE Decode (and Encode on `sm_120` only if canary-approved).
- BANNED: `--disable-cuda-malloc`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `torch.backends.cudnn.benchmark = True`, `torch.inference_mode()` (use `torch.set_grad_enabled(False)` + `torch.no_grad()`).
- BANNED: `SageAttention` 2.2/3 on `sm_120`, `Untiled` VAE, CUDA MPS multi-worker/GPU, `-tune uhq`, `-spatial-aq 1` combined with `-temporal-aq 1`, `-shortest` on video streams, `cv2.VideoCapture` on 10-bit streams, `loudnorm` as limiter, AC-3 decode without `-drc_scale 0`.
- BANNED: `vol.reload()` inside active concurrent Stage 2 workers; Modal Sandboxes/non-preemptible or region pinning.

## Mandatory Invariants
- Video timing: exact rational `fractions.Fraction` CFR (`30000/1001` -> `60000/1001`); Stage 1 chunks = `600` useful frames + `8f` real exterior overlap (`prepend=4` on seg_00) + `4n+1` law; DiT window = `317f` (`80` latents, overlap `5`).
- 10-bit end-to-end: VAE out `FP16/FP32` (never `BF16`) -> `Oklab FP32` + Bilateral Temporal FIR `R=8` (ref `FP16`) -> Bayer 8x8 dither -> GPU `p010le` -> `hevc_nvenc` Main10 `constqp QP=7 -bf 0` -> Master `45M` (30p) / `60M` (60p) `p7 -tune hq -multipass fullres -spatial-aq 1 -aq-strength 8 -temporal-aq 0` with explicit BT.709 `1-1-1 tv` VUI+NCLC and cloned `SAR/DAR`.
- VFI (`RIFE v4.25` TRT FP16 `BS=4..8` + `PyNvVideoCodec` P010): must emit `2*N` exact frames and write `vfi_decisions.json` for `core/qa_lab/`.
- Audio: `float32` 48 kHz internal; dual output (`.mkv` FLAC 24-bit zero-priming + `.mp4` AAC-LC 320k `+faststart`); sync verified `< 5 ms` offset / `< 1 ms` drift via GCC-PHAT.
- Cloud/Local safety: atomic writes (`.tmp` -> verify -> `os.replace`); SQLite WAL `BEGIN IMMEDIATE`; Windows Job Object `KILL_ON_JOB_CLOSE`; Kill-Switch verifies `live_containers == 0`; never log secrets.

## Verification & Style
- Run `pytest` on every touched module; verify exact packet counts with `ffprobe -count_packets` in media tests.
- Keep diffs surgical, typed (`pydantic` v2 / `dataclasses`), and strictly within the requested module.