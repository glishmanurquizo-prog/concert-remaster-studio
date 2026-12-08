---
name: skill-modal-finops-qa
description: Use when building or editing Modal deployment, Zero-Idle 3-lane worker orchestration, FinOps budget guards, Kill-Switch, or core/qa_lab/ automated QA modules.
---
# Skill: Modal Serverless, FinOps & Automated QA Lab (`ADR-03`, `ADR-06`)

## Modal Deployment & Zero-Idle Rules
- Use durable `App.deploy()` + `Function.spawn()` (persist `modal_call_id` in SQLite; reconcile with `FunctionCall.from_id()` + `Volume.listdir()`). Never rely on blocking `app.run()` / `starmap()` from the local studio app.
- Mount `seedvr2-cache-v2` as `read_only()` in Stage 2; NEVER call `vol.reload()` mid-wave inside concurrent workers.
- Worker spec: `gpu="RTX-PRO-6000"`, `cpu=(2.0, 4.0)`, `memory=(16384, 24576)`, `scaledown_window=5`, `enable_memory_snapshot=True` (CPU snapshot only; NO GPU snapshot), `NVIDIA_DRIVER_CAPABILITIES=compute,video,utility`.
- Stage 3 sealing: primary `Hot RTX Seal` on warm workers (0 s Pending); fallback `gpu=["L4", "A10", "T4", "L40S"]` (never `"A10G"`).
- Pin exact ComfyUI commit SHA in `versions.lock.json` and run AST build smoke test verifying `vae.py` symbols and `hevc_nvenc`.
- FinOps: `budget_guard.py` blocks if `est_usd * 1.15 > max_usd_cap` or rolling Volume > `850 GiB`. Avoid Sandboxes/non-preemptible (`3x`) and region pinning (`1.15x–1.75x`).

## QA Lab (`core/qa_lab/`)
- Level 1 Fast Gate (< 5 s, mandatory): pure-Python ISO BMFF atom parser (`mp4_atoms.py`: `moov<mdat`, `stts` pure CFR, `stsz` exact packets + <1 ms black/NaN screen), `ffprobe` VUI/NCLC/SAR/DAR, Seam Inspector (`600k-1|600k` and `1200k-2|1200k` via DISOpticalFlow + MAD Z-score), FFT 2D anti-checkerboard immune to overscan (`p95+16px`, 2nd highest of 6 frames), 8-slot A/B contact sheet (`YuNet` zoom 200%).
- Level 2 Deep Audit (~16–25 s): `FFVship` **CUDA backend ONLY** (ban Vulkan Vship 5.1.1; ban `-c copy` trims), `libvmaf` 10-bit (fallback `vmaf_v0.6.1`), `LCH-TWR` shimmer detector, VFI triplet auditor reading `vfi_decisions.json`, NR-VQA strictly `advisory_only: true`.
- Exit codes: `0=PASS`, `2=WARN`, `1=FAIL`.