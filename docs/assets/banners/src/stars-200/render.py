#!/usr/bin/env python3
"""Render the 200-star celebration banners in docs/assets/banners/.

    python3 docs/assets/banners/src/stars-200/render.py
    python3 docs/assets/banners/src/stars-200/render.py --regen-shader
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent.parent
COUNT = 200
POSTERS = ("prism-pearl", "prism-light", "prism-dark")


def generate_mother_of_pearl_shader(out_path: Path, width: int = 2560, height: int = 1280) -> None:
    """Generate the procedural thin-film Mother-of-Pearl iridescence background plate."""
    y_grid, x_grid = np.mgrid[0:height, 0:width].astype(np.float32)
    u = x_grid / width
    v = y_grid / height
    dist_star = np.hypot((u - 0.58) * 2.0, v - 0.36)

    def noise2d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ix = np.floor(x).astype(np.int32)
        iy = np.floor(y).astype(np.int32)
        fx = x - ix
        fy = y - iy
        ux = fx * fx * (3.0 - 2.0 * fx)
        uy = fy * fy * (3.0 - 2.0 * fy)

        def h(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            s = np.sin(a * 127.1 + b * 311.7) * 43758.5453123
            return s - np.floor(s)

        a = h(ix, iy)
        b = h(ix + 1, iy)
        c = h(ix, iy + 1)
        e = h(ix + 1, iy + 1)
        return a + (b - a) * ux + (c - a) * uy + (a - b - c + e) * ux * uy

    f_lo = np.zeros_like(u)
    amp = 0.5
    nx, ny = u * 2.6, v * 2.6
    for _ in range(4):
        f_lo += amp * noise2d(nx, ny)
        nx = nx * 2.02 + 13.7
        ny = ny * 2.02 + 7.3
        amp *= 0.5

    t = f_lo * 4.2 + u * 1.8 - v * 1.2
    env = np.exp(-((dist_star * 0.78) ** 2)) * 0.85 + 0.15
    r = 244 + np.sin(t * 2.2) * 11 * env - np.clip(np.cos(t * 1.7), 0, 1) * 32 * env
    g = 246 + np.sin(t * 2.2 + 1.2) * 9 * env - np.clip(np.cos(t * 1.7), 0, 1) * 16 * env
    b = 254 + np.sin(t * 2.2 + 2.4) * 4 * env

    rgb = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    Image.fromarray(rgb, "RGB").save(out_path, "PNG")
    print(f"wrote {out_path.name} ({width}x{height})")


def find_chrome(explicit: str | None) -> str:
    candidates = [explicit] if explicit else [
        "google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for name in candidates:
        path = shutil.which(name) or (name if name and Path(name).exists() else None)
        if path:
            return path
    sys.exit("Chrome or Chromium not found; pass --chrome PATH")


def render(chrome: str, names: tuple[str, ...]) -> None:
    for name in names:
        out = OUT_DIR / f"stars-{COUNT}-{name}.png"
        subprocess.run(
            [
                chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                "--window-size=1280,640", "--force-device-scale-factor=2",
                "--virtual-time-budget=10000", f"--screenshot={out}",
                (HERE / f"{name}.html").as_uri(),
            ],
            check=True, capture_output=True,
        )
        print(f"wrote {out.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regen-shader", action="store_true", help="regenerate assets/bg-mother-of-pearl.png first")
    parser.add_argument("--chrome", help="path to Chrome or Chromium binary")
    parser.add_argument("names", nargs="*", metavar="NAME", help=f"posters to render (default: {', '.join(POSTERS)})")
    args = parser.parse_args()
    unknown = sorted(set(args.names) - set(POSTERS))
    if unknown:
        parser.error(f"unknown poster(s): {', '.join(unknown)}")
    shader_path = HERE / "assets" / "bg-mother-of-pearl.png"
    if args.regen_shader or not shader_path.exists():
        generate_mother_of_pearl_shader(shader_path)
    render(find_chrome(args.chrome), tuple(args.names) or POSTERS)


if __name__ == "__main__":
    main()
