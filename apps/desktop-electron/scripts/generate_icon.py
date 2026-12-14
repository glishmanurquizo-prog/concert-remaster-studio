"""Generate multi-resolution HD Windows studio icon (256x256 down to 16x16)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw

ICON_SIZES: tuple[tuple[int, int], ...] = (
    (16, 16),
    (24, 24),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
)


def _lerp_color(
    c1: tuple[int, int, int, int],
    c2: tuple[int, int, int, int],
    t: float,
) -> tuple[int, int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
        int(round(c1[3] + (c2[3] - c1[3]) * t)),
    )


def render_studio_icon_master(size: int = 1024) -> Image.Image:
    """Render 4x supersampled obsidian optical studio emblem matching studio-logo.svg."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    s = size / 64.0

    # Base obsidian rounded tile (#090D16)
    pad = int(round(2 * s))
    radius = int(round(16 * s))
    draw.rounded_rectangle(
        (pad, pad, size - pad, size - pad),
        radius=radius,
        fill=(9, 13, 22, 255),
    )

    # Subtle radial glow inside tile
    glow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow_layer)
    cx = cy = size / 2.0
    max_r = 24 * s
    for step in range(28, 0, -1):
        frac = step / 28.0
        r = max_r * frac
        alpha = int(round((1.0 - frac) ** 1.7 * 72))
        col = _lerp_color((56, 189, 248, alpha), (99, 102, 241, alpha), frac)
        gdraw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
    img.alpha_composite(glow_layer)
    draw = ImageDraw.Draw(img)

    # Crisp perimeter rim
    rim_pad = int(round(3 * s))
    draw.rounded_rectangle(
        (rim_pad, rim_pad, size - rim_pad, size - rim_pad),
        radius=int(round(15 * s)),
        outline=(56, 189, 248, 128),
        width=max(2, int(round(1.6 * s))),
    )

    # Outer segmented optical lens ring (4 calibrated arcs)
    outer_r = 21.5 * s
    outer_box = (cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r)
    arc_width = max(4, int(round(2.7 * s)))
    arc_specs = (
        (-24, 52, (56, 189, 248, 255)),
        (68, 142, (59, 130, 246, 255)),
        (158, 232, (99, 102, 241, 255)),
        (248, 322, (56, 189, 248, 245)),
    )
    for start_deg, end_deg, color in arc_specs:
        draw.arc(outer_box, start=start_deg, end=end_deg, fill=color, width=arc_width)

    # Inner shutter iris ring
    inner_r = 15.5 * s
    inner_box = (cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r)
    draw.ellipse(inner_box, outline=(96, 165, 250, 170), width=max(2, int(round(1.5 * s))))

    # Optical calibration ticks (N, S, E, W)
    tick_w = max(2, int(round(1.6 * s)))
    tick_col = (125, 211, 252, 200)
    draw.line((11.5 * s, 32 * s, 15.2 * s, 32 * s), fill=tick_col, width=tick_w)
    draw.line((48.8 * s, 32 * s, 52.5 * s, 32 * s), fill=tick_col, width=tick_w)
    draw.line((32 * s, 11.5 * s, 32 * s, 15.2 * s), fill=tick_col, width=tick_w)
    draw.line((32 * s, 48.8 * s, 32 * s, 52.5 * s), fill=tick_col, width=tick_w)

    # Precision 5-bar studio mastering waveform inside aperture
    bars = (
        (21.5, 28.8, 2.8, 6.4, (186, 230, 253, 215)),
        (26.1, 24.2, 2.8, 15.6, (56, 189, 248, 245)),
        (30.6, 20.0, 2.8, 24.0, (224, 242, 254, 255)),
        (35.1, 24.8, 2.8, 14.4, (56, 189, 248, 245)),
        (39.7, 28.4, 2.8, 7.2, (129, 140, 248, 225)),
    )
    for bx, by, bw, bh, color in bars:
        x0 = bx * s
        y0 = by * s
        x1 = (bx + bw) * s
        y1 = (by + bh) * s
        r = max(2, int(math.floor((bw * s) / 2.0)))
        draw.rounded_rectangle((x0, y0, x1, y1), radius=r, fill=color)

    return img


def generate_icon_ico(output_path: Path) -> Path:
    """Save multi-resolution .ico (256x256 down to 16x16) plus 256px PNG preview."""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    master = render_studio_icon_master(1024)
    img_256 = master.resize((256, 256), Image.Resampling.LANCZOS)
    img_256.save(output_path, format="ICO", sizes=list(ICON_SIZES))

    png_path = output_path.with_suffix(".png")
    img_256.save(png_path, format="PNG")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Concert Remaster Studio HD .ico")
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[1] / "build" / "icon.ico"),
        help="Destination path for multi-resolution icon.ico",
    )
    args = parser.parse_args()
    out = generate_icon_ico(Path(args.output))
    print(f"[ICON] Generado icono multi-resolucion: {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
