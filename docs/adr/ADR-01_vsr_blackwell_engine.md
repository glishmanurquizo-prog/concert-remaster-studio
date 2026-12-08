# ADR-01: Motor VSR Principal y Aceleración de Silicio Blackwell (sm_120 / sm_100)
- **Fecha:** Diciembre 2026
- **Estado:** Aprobado para Canario -> Producción v2.0

## 1. Decisión Ganadora
- **Motor VSR único de producción:** `Comfy-Org/SeedVR2` nativo en ComfyUI (commit SHA fijado en `versions.lock.json`) sobre `PyTorch cu130` (CUDA 13.0) y `comfy-kitchen[cublas] >= 0.2.42`.
- **Pesos bloqueados:** `seedvr2_3b_mxfp8.safetensors` (3.56 GB) + `seedvr2_ema_vae_fp16.safetensors` (478 MB), mantenidos residentes en VRAM (~3.80 GB) durante toda la ola.
- **DiT bloqueado:** `SEEDVR2_BATCHED_SDPA=1`, `--fast cublas_ops`, bloques exactos de `317f` (`80` latentes, solape `5` latentes -> 2 pasadas por segmento de 600f), `steps=1`, `cfg=1.0`, `euler/simple`.
- **VAE Fase 1 (inmediata):** Cuadrícula rectangular uniforme `2x2` = **4 tiles de forma estática única** (`640x960` mod-64 para `1800x1200`), `_offload_caches_for=False`, `SEEDVR2_VAE_CACHE_QUANT_BYTES=1<<40`, `memory_limit=inf`, `gpu_storage=cuda:0`, `slice=8` (`sm_120`) / `12` (`sm_100`), `comfy_kitchen.fp16_conv3d` **solo en VAEDecode** (y en VAEEncode únicamente en `sm_120` tras validar PSNR y velocidad en Canario; nunca en `B200` donde frenó +23%).
- **VAE Fase 2 (techo FP16):** Engine estático TensorRT persistido en Volume v2 (`TensorRT-RTX 1.5` en `sm_120` solo VAEDecode; `TensorRT 10.x` en `sm_100` Encode+Decode) con forma fija única, `IExecutionContext` y CUDA stream dedicados, warmup obligatorio y `GroupNorm` + `conv_out` bloqueados en FP32 (`OBEY_PRECISION_CONSTRAINTS`).
- **Perfil opcional (requiere A/B visual):** Híbrido `2.0x` (`1440x960`) + `2xLiveActionV1_SPAN` con máscara de luma/varianza para proteger humo y negros.

## 2. Opciones Descartadas (Prohibidas)
- **SageAttention 2.2 / `int8_attention` en `sm_120`:** Cuelgues reproducibles del motor GPU bajo IMMA sostenido.
- **SageAttention 3 (FP4):** Bug TMA #382 en `sm_120` y degradación de piel para <2.5% de ahorro global.
- **FlashAttention-4 en `sm_120`:** Imposible por hardware (exige TMEM/`tcgen05` exclusivo de `sm_100`).
- **VAE Untiled:** Cayó a `44.76 dB` PSNR por OOM parciales de asignador vs `65.52 dB` en tiled.
- **Sustitutos VSR en solitario (`RelayVSR`, `SwiftVR`, `FlashVSR+`, `ReCaVSR`, `ema_vae_distill`):** Ninguno iguala a SeedVR2-3B en rostros DVD 480p bajo estrobos sin parpadeo o pérdida de frecuencias altas.

## 3. Guardas Obligatorias de Silicio
- PROHIBIDO `--fast fp16_accumulation` global (pantalla negra DiT, Issue #17014).
- PROHIBIDO `--disable-cuda-malloc` y `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- OBLIGATORIO `torch.backends.cudnn.benchmark = False` y `torch.set_grad_enabled(False)` + `torch.no_grad()` (PROHIBIDO `torch.inference_mode()`).
- PROHIBIDO reescribir `InflatedCausalConv3d.forward` saltándose su padding causal interno y `CausalMemoryCache`.

## 4. Prueba Canario Obligatoria (< $0.40)
- Comparar `Tiled 768` vs `2x2` (`640x960`) y `fp16_conv3d` en Encode sobre `RTX-PRO-6000` (129f reales): aprobar solo si `PSNR >= 58 dB` y reducción real `>= 10%`.