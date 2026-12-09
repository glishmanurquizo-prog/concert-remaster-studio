# ADR-08: Acabado Cinematográfico Post-VSR en 10-bit (`core/color_and_vfi/cinema_finish.py`)
- **Fecha:** Diciembre 2026
- **Estado:** Arbitrado y Sellado para Producción v2.0

## 1. Decisión Ganadora

### 1.1 Ubicación Exacta en la Tubería GPU FP32 (Sin Romper Oklab ni RIFE)
- **Ruta nativa `29.97 fps` (`30000/1001`):**
  `SeedVR2-3B MXFP8 -> Oklab Anti-Deriva (FIR R=8) -> [Paso 1: Micro-Detalle Enmascarado + Temporal HP Damping] -> [Paso 2: Grading Fílmico FP32 / LUT 3D Tetraédrica] -> [Paso 3: Síntesis Física de Grano 35mm] -> Bayer 8x8 Dither -> P010LE -> hevc_nvenc Main10 BT.709 (1-1-1 tv)`.
- **Ruta interpolada `59.94 fps` (`60000/1001`) — Regla Estricta Post-RIFE:**
  `SeedVR2-3B MXFP8 -> Oklab Anti-Deriva (FIR R=8) -> [Paso 1: Micro-Detalle Enmascarado] -> [Paso 2: Grading Fílmico FP32 / LUT 3D] -> [RIFE v4.25 TRT FP16 29.97 -> 59.94 fps] -> [Paso 3: Síntesis Física de Grano 35mm @ 59.94 fps (escala 0.85x)] -> Bayer 8x8 Dither -> P010LE -> hevc_nvenc Main10`.
- El grano fílmico **nunca** se inyecta antes de `RIFE v4.25`; en rutas VFI se desactiva en Stage 2 (`apply_grain=False`) y se sintetiza tras la interpolación a `59.94 fps` con `is_vfi_60fps=True` (factor de amplitud `0.85x`).

### 1.2 Streaming de Ventana Deslizante `O(1)` VRAM (`batch_size <= 8`)
- Prohibido materializar los `600` cuadros completos de un segmento en VRAM FP32 (`31.10 GB` a `1800x1200`).
- `CinemaFinishPipeline` e `iter_cinema_finish_stream()` operan estrictamente en **streaming por micro-lotes (`batch_size <= 8`)** con pico de trabajo `< 1.8 GB` VRAM, conectados entre `Oklab Anti-Deriva (FIR R=8)` y `rgb_fp32_to_p010le_gpu` en modo **eager FP32** (sin sobrecoste de compilación Inductor y con compatibilidad CUDA + CPU fallback para el Visor A/B local).
- El filtro bilateral temporal de 3 tomas (`t-1, t, t+1`) mantiene un buffer deslizante de 1 cuadro previo y 1 cuadro futuro, consumiendo 1 cuadro del solape real de `8f` de Stage 2 antes de recortar a los `600` cuadros útiles, garantizando costura `0.00` en fronteras `599|600`.
- Decorador obligatorio en toda función PyTorch: `@torch.no_grad()` (PROHIBIDO `@torch.inference_mode()`).

### 1.3 Paso 1 — Micro-Detalle Enmascarado sin Shimmer
- **Máscara dual suave $C^1$ (`compute_dual_detail_mask`):**
  - Compuerta de humo/sombras en luminancia BT.709: `smoothstep(mask_luma_low, mask_luma_high, Y)` con rango por defecto `[0.12, 0.24]` (ganancia `< 0.02` en humo oscuro `Y = 0.06`).
  - Protección de focos/LEDs: `1 - smoothstep(0.88, 0.98, Y)` (atenúa drásticamente en `Y = 0.96`).
  - Compuerta de varianza local `7x7`: $\sigma^2 / (\sigma^2 + \tau_{\text{var}})$ para evitar amplificar fondos lisos.
- **Estándar analítico por defecto:**
  - `guided_filter_lce`: Guided Filter auto-guiado $O(N)$ en luz lineal BT.1886 ($\gamma = 2.4$) mediante box filters separables (`avg_pool2d`), sin inversión de gradiente.
  - `fidelityfx_cas_linear`: AMD FidelityFX CAS en luz lineal con límite anti-halo estricto (`overshoot <= 0.005` en borde escalonado).
- **Remate neuronal ligero (opt-in):**
  - `SPAN` (`enable_neural_detail=True`, `neural_hp_blend=0.35`) inyectando exclusivamente su residuo pasa-altos a través de la máscara dual y el damping temporal; si no se inyecta `neural_detail_fn`, cae limpia y automáticamente al camino analítico LCE+CAS.
- **Amortiguación temporal bilateral (`apply_temporal_hp_damping`):**
  - Filtro bilateral temporal de 3 tomas (`t-1, t, t+1`) sobre el residuo pasa-altos con apertura instantánea ante cortes y estrobos (`MAD_global >= scene_cut_mad_thresh`, por defecto `0.08`).

### 1.4 Paso 2 — Grafo de Etalonaje Fílmico FP32 (8 Etapas)
1. `BT.1886 EOTF` ($\gamma = 2.4$).
2. `Soft-Toe` cuadrático: $f(x) = \frac{x^2}{x + t}(1 + t)$ ($t \in [0.0020, 0.0035]$) para limpiar pedestal `7.5 IRE` y humo lavado sin aplastar negros ni mover el blanco unitario.
3. `CAT16` (adaptación cromática para Temperatura / Tinte preservando luminancia).
4. `ASC CDL` (`slope`, `offset`, `power`) sobre conformador cuasi-logarítmico `ACEScct`.
5. `Halación lineal` opcional en focos de alta intensidad (dispersión gaussiana rojo-ámbar en luz lineal).
6. `AgX Rec.709 Inset` (15%–35%) + contraste en pivote `0.18` + hombro hiperbólico `Michaelis-Menten` + `Outset parcial` (70%–85%) para desaturar núcleos LED azules/magentas hacia el blanco sin recorte neón.
7. `OkLCh Saturation/Vibrance` con muesca protectora de piel (`h ~ 0.80 rad` / `~46 deg`).
8. `Inv BT.1886` ($\gamma = 1/2.4$) -> `CubeLUT3D` con **interpolación tetraédrica real (6 casos Sakamoto)** garantizando eje neutro exacto (`error < 1e-6`), más generador determinista integrado `CubeLUT3D.create_builtin_film_2383(size=33)` (`film_2383_rec709`) y soporte para archivos `.cube` personalizados.

### 1.5 Paso 3 — Síntesis Física de Grano 35mm (Post-RIFE)
- Generador determinista Philox (`torch.Generator`) por fotograma.
- Envolvente Beta en campana sobre `Oklab L` ($\alpha = 1.6, \beta = 1.4$): pico en tonos medios (`L = 0.533`), cae al `17.2%` en humo (`L = 0.10`) y al `6.1%` (`< 10%`) en sombras (`L = 0.05`).
- Correlación espacial gaussiana separable L2-normalizada (`sigma_px = 0.60..0.82 px`) para sobrevivir a la compresión VP9/AV1 de YouTube.
- Componente cromática ECN-2 sutil (`grain_chroma_ratio = 0.00..0.14`) y atenuación `0.85x` cuando `is_vfi_60fps=True`.

### 1.6 Los 5 Perfiles Cerrados de Estudio (`STUDIO_PRESETS`)

| # | Perfil | LCE | CAS / Blend | Soft-Toe | Contraste | AgX Inset | Vibrance | Halación | LUT 3D | Grano Luma / Sigma / Chroma | Notas |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `Archival Puro (Bypass 100%)` | `0.00` | `0.00` / `-` | `0.0000` | `1.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.000` / `-` / `0.00` | Bypass bit-a-bit (`torch.equal`) |
| 2 | `Archival Anti-Banding` | `0.00` | `0.15` / `0.85` | `0.0020` | `1.00` | `0.15` | `0.00` | `0.00` | `0.00` | `0.005` / `0.60` / `0.00` | Limpieza sutil anti-banding |
| 3 | `Micro-Detalle CAS + Cine` *(Default recomendado)* | `0.28` | `0.48` / `0.85` | `0.0030` | `1.07` | `0.35` | `0.12` | `0.05` | `0.00` | `0.011` / `0.70` / `0.10` | Balance producción conciertos |
| 4 | `Cine Orgánico + Grano 35mm` | `0.16` | `0.22` / `0.85` | `0.0035` | `1.08` | `0.30` | `0.00` | `0.10` | `0.35` (`film_2383_rec709`) | `0.016` / `0.82` / `0.14` | Estética 35mm Vision3 500T |
| 5 | `Remate IA SPAN + Cine` | `0.28` | `0.48` / `0.85` | `0.0030` | `1.07` | `0.35` | `0.12` | `0.05` | `0.00` | `0.011` / `0.70` / `0.10` | `enable_neural_detail=True`, `neural_hp_blend=0.35`, `temporal_hp_damping=0.55` (fallback analítico limpio) |

## 2. Opciones Descartadas y Prohibiciones Duras
- **PROHIBIDO** `-tune uhq` en cualquier comando `hevc_nvenc` (su filtro temporal integrado lava el grano 35mm sintetizado y genera regresiones en 10-bit).
- **PROHIBIDO** inyectar grano 35mm **antes** de `RIFE v4.25` (corrompe flujo óptico y reduce `std` en cuadros impares en `-29.3%`, provocando parpadeo a `29.97 Hz`).
- **PROHIBIDO** `@torch.inference_mode()` (incompatibilidad con tensores de ComfyUI; usar exclusivamente `@torch.no_grad()`).
- **PROHIBIDO** reservar `600` cuadros completos en VRAM FP32 (`31.1 GB`); todo el pipeline debe correr en streaming `batch_size <= 8` (`< 1.8 GB` VRAM).
- **PROHIBIDO** ruido blanco sin correlación (`torch.randn` crudo o `FFmpeg noise`), `4x-ClearRealityV1` y `BF16` en el trayecto de color 10-bit.

## 3. Contrato Compartido con Modal, FastAPI y Visor A/B
- `core/color_and_vfi/cinema_finish.py` expone `CinemaFinishConfig`, `STUDIO_PRESETS`, `CubeLUT3D`, `CinemaFinishPipeline`, `iter_cinema_finish_stream()` y `preview_single_frame(..., return_debug_mask=False)`.
- `core/vsr_cloud/modal_app.py` acepta `cinema_finish_preset` y `cinema_finish_overrides` en `run_seedvr2_video_inference`, `SeedVR2Worker.process_segment` y `canary_129f`, ejecutando el acabado en streaming justo tras Oklab Anti-Deriva y antes de `rgb_fp32_to_p010le_gpu`.
- `apps/api/` propaga `cinema_finish_preset` y `cinema_finish_overrides` en `POST /api/batches/estimate` y `POST /api/batches`, y expone `GET /api/viewer/{song_id}/preview-finish` devolviendo `image/webp` lossless en tiempo real (`$0.00`, sin tocar Modal).
- `apps/web/` integra el selector de 5 perfiles en `RecipePanel.tsx` y el **Laboratorio de Acabado Cine (Vista Previa en Vivo $0.00)** en `QAViewerPanel.tsx`.
