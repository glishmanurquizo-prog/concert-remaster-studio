# ADR-10: Arbitraje de Aceleración de Silicio VAE en Blackwell (`sm_120`) y Nube
- **Fecha:** Diciembre 2026
- **Estado:** Fase A Sellada para Producción v2.0 (Rectificación Parcial de `ADR-01`)

## 1. Rectificación de `ADR-01`
- **Descartado `TensorRT-RTX 1.5` sobre PyTorch `cu130`:** la integración directa de `TensorRT-RTX 1.5` con wheels PyTorch CUDA 13.0 en contenedores gVisor `sm_120` presenta incompatibilidades de runtime/ABI y riesgo operacional inaceptable frente a la ganancia real. Se descarta para la rama de producción v2.0.
- Se adopta una estrategia escalonada en **3 Fases** priorizando estabilidad, cero regresión de calidad y `scaledown_window=5`.

## 2. Estrategia Escalonada (Fases A, B y C)

### 2.1 Fase A — Aceleración Nativa Segura en Blackwell (Activa en v2.0)
Sin alterar la matemática de `CausalMemoryCache` ni introducir compiladores frágiles:
1. **Short-Batch Pad & Crop a rebanadas causales exactas `slice=8` (`pad_frames_to_causal_slice8`):**
   - El VAE causal 3D de SeedVR2 procesa rebanadas de `max_slice=8` latentes (`29 + 32*(S-1)` cuadros: `29, 61, 93, 125, 157, ..., 605`).
   - Replicar el último cuadro hasta la longitud alineada exacta `29 + 32*(S-1)` antes de `VAEEncodeTiled` y recortar exactamente a `n_in` tras `VAEDecodeTiled` evita colas cortas irregulares que disparan recompilación de kernels cuDNN/cublas en `sm_120`.
2. **Supresión de sub-divisiones internas `VAE_CONV_MAX_MEM = float("inf")` (`SeedVR#54`):**
   - Dentro de `configure_vae_phase(..., gpu_storage=True)`, los módulos `InflatedCausalConv3d` del VAE elevan temporalmente `memory_limit = float("inf")` (con restauración garantizada en `try/finally`), aprovechando los `96 GB GDDR7` de RTX PRO 6000 para eliminar particionado interno superfluo de convoluciones 3D.
3. **Mezcla coseno `tiled_vae` 100% residente en VRAM + Caché Persistente:**
   - Durante `configure_vae_phase(gpu_storage=True)`, `mm.intermediate_device()` y `vae.output_device` permanecen fijados en `cuda:0` para evitar viajes CPU/PCIe durante el *blending* coseno `2×2`.
   - Variables de entorno Blackwell activas en contenedor:
     * `CUDNN_CUDA_GRAPH_RETENTION=none`
     * `TORCHINDUCTOR_FX_GRAPH_CACHE=1`
     * `TORCHINDUCTOR_AUTOGRAD_CACHE=1`
     * Directorio de caché persistido en Volume v2 (`/work/.inductor_cache`).
4. **Transporte `PyNvVideoCodec 2.2.4`:** mantenido como estándar zero-copy `P010 -> VRAM -> P010` para la ruta VFI `RIFE v4.25`.

### 2.2 Fase B — TensorRT Estándar Solo Decoder (Planificada)
- Cuando se habilite compilación estática en producción, utilizar exclusivamente **`TensorRT 10.15.1.29` (`opset=17`)** solo en el **VAE Decoder** (`sm_120`), manteniendo `GroupNorm` y `conv_out` bloqueados en FP32.

### 2.3 Fase C — Arbitraje de Infraestructura Cloud (Planificada)
- Para lotes masivos de archivo (> 10 horas continuas), arbitraje opcional hacia **Nebius (Blackwell/H200)** + **Cloudflare R2** (cero egresos), conservando **Modal Serverless Zero-Idle (`scaledown_window=5`)** como carril principal interactivo del estudio.

## 3. Prohibiciones Innegociables Preservadas
- PROHIBIDO `--fast fp16_accumulation` global, `--disable-cuda-malloc`, `expandable_segments:True`, `cudnn.benchmark = True`, `@torch.inference_mode()`, `SageAttention 2.2/3` en `sm_120`, `-tune uhq`, y `vol.reload()` en workers concurrentes.
