#!/usr/bin/env python3
"""Render the GitHub-star celebration images in docs/assets/banners/.

Each HTML file in this directory is one 1280x640 poster. This script screenshots
every poster with headless Chrome at 2x and writes stars-<count>-<name>.png next to
the other banners.

    python3 docs/assets/banners/src/stars/render.py            # use the saved star data
    python3 docs/assets/banners/src/stars/render.py --refresh  # refetch it with gh first

The charts (curve, tiles-chart, tiles-chart-ko, thesis-chart) read assets/star-hours.js.
The headline "100", the "0100 STAR" badge, and "@e100" are written into the HTML, and
tiles.html draws a fixed pixel "100", so a new milestone needs those edited by hand.
Fonts load from Google Fonts and jsDelivr, so rendering needs network access.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent.parent
REPO = "minpeter/agent-iphone"
COUNT = 100
POSTERS = ("curve", "tiles", "thesis", "fingertip", "tiles-chart", "tiles-chart-ko", "thesis-chart")


def _gh(*args: str) -> str:
    return subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True).stdout


def _parse(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.strip().replace("Z", "+00:00"))


def refresh_star_data() -> None:
    """Rewrite assets/star-hours.js: hours from repo creation to each of the first COUNT stars."""
    created = _parse(_gh(f"repos/{REPO}", "--jq", ".created_at"))
    stamps = _gh(
        "-H", "Accept: application/vnd.github.star+json", "--paginate",
        f"repos/{REPO}/stargazers?per_page=100", "--jq", ".[].starred_at",
    ).split()
    starred = sorted(_parse(s) for s in stamps)[:COUNT]
    if len(starred) < COUNT:
        sys.exit(f"only {len(starred)} stargazers listed; need {COUNT}")
    hours = [round((t - created).total_seconds() / 3600, 3) for t in starred]
    (HERE / "assets" / "star-hours.js").write_text(f"window.STAR_HOURS={json.dumps(hours)};\n")
    print(f"star #{COUNT} at {starred[-1].isoformat()} (+{hours[-1]:.1f}h)")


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
        print(f"wrote {out.relative_to(OUT_DIR.parents[2])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="refetch starred_at timestamps with gh first")
    parser.add_argument("--chrome", help="path to a Chrome or Chromium binary")
    parser.add_argument("names", nargs="*", metavar="NAME", help=f"posters to render (default: all of {', '.join(POSTERS)})")
    args = parser.parse_args()
    unknown = sorted(set(args.names) - set(POSTERS))
    if unknown:
        parser.error(f"unknown poster(s): {', '.join(unknown)}")
    if args.refresh:
        refresh_star_data()
    render(find_chrome(args.chrome), tuple(args.names) or POSTERS)


if __name__ == "__main__":
    main()
