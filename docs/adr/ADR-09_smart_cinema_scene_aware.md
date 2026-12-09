# ADR-09: Acabado Cinematográfico Inteligente Consciente de Escena (`core/color_and_vfi/smart_cinema.py`)
- **Fecha:** Diciembre 2026
- **Estado:** Arbitrado y Sellado para Producción v2.0 (Nivel 1 + Nivel 2 `SPAN 2x`)

## 1. Decisión Ganadora

### 1.1 Arquitectura de 3 Niveles (`SmartCinemaConfig`)
`SmartCinemaConfig` extiende `CinemaFinishConfig` (`ADR-08`) manteniendo streaming en micro-lotes (`batch_size <= 8`, `< 1.8 GB` VRAM, eager FP32/FP16) y decorador obligatorio `@torch.no_grad()` (PROHIBIDO `@torch.inference_mode()`):
- **Nivel 0 (`intelligence_level="off"`):** Bypass inteligente — delega exactamente al pipeline analítico `ADR-08` (y `Archival Puro (Bypass 100%)` permanece bit-a-bit idéntico).
- **Nivel 1 (`intelligence_level="analytic_v1"` — 0 pesos extra):**
  1. **Guided Concert Dehaze con *Glow Shield* (`DepthGuidedConcertDehazer`):** opera en luz lineal BT.1886 FP32. Estima el velo atmosférico en tonos medios (`Y in [0.20, 0.65]`) mediante estimación por bloque suavizada con filtro guiado (descartando DCP monocanal ingenuo que oscurece escenarios con luz azul/magenta). Protege haces de luz volumétricos y focos saturados mediante *Glow Shield* (`dehaze_strength: 0.0..0.85`, `glow_shield: 0.0..1.0`), limpiando humo lavado sin virar el tono ni aplastar negros.
  2. **Escultura 3D Sombras/Especulares:** profundiza fondo y humo de baja estructura (`bg_depth_ev` acotado en `[-0.25, 0.0]`) y esculpe relieve en sujeto y tonos medios (`fg_sculpt_ev` acotado en `[0.0, +0.22]`), protegiendo reflejos especulares metálicos (platillos, herrajes, cuerdas) mediante `specular_protect`.
  3. **Recuperación Parcial de Piel (`CAT16 D <= 0.55` + `OkLCh`):** detecta regiones faciales/piel mediante compuerta cromática-luminosa en `OkLCh` (tolerando desplazamiento hacia magenta/azul por reflectores de concierto) y aplica adaptación cromática parcial `CAT16` acotada a `D <= 0.55` (`skin_recovery: 0.0..0.75`) para rescatar naturalidad sin neutralizar la atmósfera del escenario.
  4. **Estabilizador Editorial Temporal (`Hampel + FIR R=8`):** filtra por ventana temporal los parámetros escalares estimados por cuadro (velo/iluminante) usando detector de atípicos Hampel + FIR bilateral `R=8` con apertura instantánea ante cortes de cámara y estrobos (`MAD_global >= 0.08`), garantizando cero *flicker*.
- **Nivel 2 (`intelligence_level="span_ultra"` — Nivel 1 + `2xSPAN_ch48_clean` Real):**
  - Motor `Span2xDetailRefiner`: red **SPAN 2x** (`48` canales, `6` bloques `SPAB`) cargada desde `2xSPAN_ch48_clean.safetensors` (`oylo-io/2xSPAN_ch48_clean`, licencia comercial limpia **`Apache-2.0`**, `~0.82 MB`).
  - Ejecución en FP16 (GPU) / FP32 (CPU) por mosaicos `640×640` con ventana coseno 2D (cero costuras entre tiles), bajada antialiasada a resolución nativa e inyección **exclusiva del residuo pasa-altos** (`25%–40%`) filtrado por la máscara dual `ADR-08` (atenuado en humo oscuro y focos).
  - Degradación segura: si los pesos no están presentes en disco local, degrada automáticamente al camino analítico LCE+CAS registrando aviso en telemetría sin abortar el flujo.
- **Nivel 3 (Futuro opt-in):** segmentación semántica de sujeto/fondo y relighting neuronal dedicado.

### 1.2 Preservación de Cadena 10-bit End-to-End
- El dithering **Bayer 8×8** (±0.5 LSB), el empaquetado `P010LE` y el sellado `hevc_nvenc Main10 BT.709 (1-1-1 tv)` sin `-tune uhq` de `ADR-02` y `ADR-08` se preservan sin alteraciones.

## 2. Opciones Descartadas y Lista Negra Legal
- **PROHIBIDO** Dark Channel Prior (DCP) monocanal ingenuo sobre conciertos (colapsa canales azules/magentas y crea halos en haces volumétricos).
- **PROHIBIDO** descargar o distribuir pesos con licencias **`CC-BY-NC`**, **`GPL-3.0`** o **`AGPL-3.0`** en `stage0_sync_weights` (bloqueo duro en código antes de cualquier descarga).
- **PROHIBIDO** `@torch.inference_mode()`, `BF16` en el trayecto de color y materializar más de `8` cuadros FP32 en VRAM.
