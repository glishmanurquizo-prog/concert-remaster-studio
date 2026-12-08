---
name: skill-blackwell-seedvr2
description: Use when building or editing core/vsr_cloud/ SeedVR2 inference, VAE 3D patches, 2x2 static tiling, TensorRT engines, or GPU memory management on Blackwell (RTX-PRO-6000 sm_120 / B200 sm_100).
---
# Skill: SeedVR2 Blackwell Acceleration (`ADR-01`)

## Mandatory Runtime Setup
- PyTorch `cu130` (CUDA 13.0), ComfyUI pinned to exact SHA in `versions.lock.json`, `comfy-kitchen[cublas] >= 0.2.42`.
- Keep VAE (`seedvr2_ema_vae_fp16.safetensors`) and DiT (`seedvr2_3b_mxfp8.safetensors`) permanently resident in VRAM (`mm.load_models_gpu([vae.patcher, dit])`).
- CLI args: `["main.py", "--highvram", "--dont-upcast-attention", "--fast", "cublas_ops", "--reserve-vram", "2.0", "--temp-directory", "/tmp/comfy_temp"]`.
- Env: `SEEDVR2_BATCHED_SDPA=1`, `NVIDIA_TF32_OVERRIDE=1`, `TORCH_CUDNN_V8_API_ENABLED=1`, `TORCH_CUDNN_SDP_ENABLED=1`, `CUDA_MODULE_LOADING=LAZY`.

## Strict Guards
- NEVER use `--fast fp16_accumulation` globally (DiT black screen Issue #17014).
- NEVER use `--disable-cuda-malloc`, `expandable_segments:True`, `cudnn.benchmark = True`, `torch.inference_mode()`, `SageAttention 2.2/3` on `sm_120`, or `Untiled` VAE.
- NEVER monkey-patch `InflatedCausalConv3d.forward` bypassing `CausalMemoryCache`; toggle `comfy.ldm.seedvr.vae._fp16_accumulate_wanted`, `_offload_caches_for`, `SEEDVR2_MAX_SLICE_LATENTS`, `SEEDVR2_VAE_CACHE_QUANT_BYTES`, `mm.intermediate_device`, and `vae.output_device` per phase with `try/finally` restoration and OOM fallback.

## Tiling & TensorRT Contract
- Phase 1: static `2x2` rectangular tile grid (`640x960` mod-64 for `1800x1200`, clamped to exact fixed size at borders) so only 1 spatial shape exists.
- Phase 2 (TRT): `TensorRT-RTX 1.5` (`sm_120` Decode only) / `TensorRT 10.x` (`sm_100` Enc+Dec), single static `set_input_shape` once, dedicated `IExecutionContext` + `torch.cuda.Stream`, mandatory dummy warmup, `GroupNorm` and `conv_out` locked to FP32.
- DiT chunking: `317` frames (`80` latents), overlap `5` latents (exact 2 passes per 600f segment, linear crossfade in FP32).