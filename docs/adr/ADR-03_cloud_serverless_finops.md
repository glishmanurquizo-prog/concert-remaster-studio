# ADR-03: Infraestructura Cloud Serverless, Pipelining Zero-Idle y FinOps
- **Fecha:** Diciembre 2026
- **Estado:** Arbitrado y Sellado para Producción v2.0

## 1. Decisión Ganadora
- **Nube primaria (<100 canciones/mes):** **Modal.com** sobre **`RTX-PRO-6000`** (`sm_120`, 96 GB GDDR7, 4x NVENC 9.ª gen) con tarifa viva dic. 2026 (`$0.000942/s` GPU).
- **Nube secundaria de arbitraje (>100 canciones/mes sostenidas):** Adaptador opcional **Nebius AI Cloud On-Demand** (`$1.80/h` all-in, `$0` egress -> `$0.33–$0.40/min`).
- **NVENC nativo en Modal (`gVisor nvproxy`):** Declarar `NVIDIA_DRIVER_CAPABILITIES=compute,video,utility` y binario FFmpeg alineado con `nv-codec-headers 13.0/13.1`.
- **Arquitectura Zero-Idle de 3 Carriles dentro de cada worker:**
  - Carril 1 (Prefetch CPU a `/tmp` + decodificación `uint8` acotada `max_queue_size=1`).
  - Carril 2 (Inferencia GPU: pre-escalado por streaming sin materializar `15.5 GB` `float32` en host -> VAE `2x2` -> DiT `317f` -> Oklab FIR `R=8` -> RIFE TRT opcional -> `p010le`).
  - Carril 3 (NVENC ASIC en paralelo + commit atómico `/tmp -> Volume v2` + `seg_XXXX.done.json`).
- **Recursos optimizados por worker:** `cpu=(2.0, 4.0)`, `memory=(16384, 24576)` (`-5.7%` a `-7.3%` costo contenedor), `scaledown_window=5`, **CPU Memory Snapshots** activados (`enable_memory_snapshot=True`).
- **Eliminación de los 6 min Pending de Stage 3:**
  - **Ruta primaria:** **Hot RTX Seal** en las últimas RTX-PRO-6000 calientes (0 s Pending, calidad NVENC Blackwell 9.ª gen, libera el 10.º cupo Starter).
  - **Ruta secundaria:** Fallback multi-GPU `gpu=["L4", "A10", "T4", "L40S"]` (nunca `"A10G"`).
- **VFI 59.94 fps:** Integrado en Stage 2 sobre la RTX caliente (`+$0.020–$0.037/min`, 1 sola codificación HEVC 10-bit); Colab Pro L4 queda solo como adaptador opcional de Fase 3 para gastar los 74 CU ya pagados.
- **Reproducibilidad y Durabilidad:** Despliegue persistente **`App.deploy()` + `Function.spawn()`** (con persistencia de `modal_call_id`), pinning exacto de commit SHA de ComfyUI en `versions.lock.json` y smoke test AST en build-time sobre `comfy/ldm/seedvr/vae.py`.

## 2. Opciones Descartadas (Prohibidas)
- **CUDA MPS (2 workers/GPU):** Encarece `+11.4% a +21.6%` por contención en L2 (128 MB) y duplicación CPU/RAM.
- **GPU Memory Snapshots:** Experimentales e incompatibles con pipelines video/NVENC.
- **Regresiones bloqueadas del EXP-03 original:** PROHIBIDO reducir el solape de Stage 1 a `1f` (se mantiene **8 cuadros reales + `prepend_frames=4` + `4n+1`**) y PROHIBIDO encoger el bloque DiT a `21–41f` (se mantiene **`317f` = 80 latentes**).
- **Llamar `vol.reload()` a mitad de ola:** Vacía descriptores abiertos en hilos concurrentes.
- **Multiplicadores ocultos Modal:** PROHIBIDO usar Sandboxes/non-preemptible (`3x` CPU/RAM) o region pinning (`1.15x–1.75x`).

## 3. FinOps y Contención
- `ops/budget_guard.py` obligatorio pre-vuelo (bloquea si `est_usd * 1.15 > max_usd_cap` o si Volume v2 proyectado supera `850 GiB` de `1,024 GiB` gratis).