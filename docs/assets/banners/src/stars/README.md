# Star celebration images

Sources for `docs/assets/banners/stars-100-*.png`. Each HTML file is one 1280×640 poster, rendered at 2× to a 2560×1280 PNG.

| Poster | Output |
| --- | --- |
| `curve.html` | `stars-100-curve.png`: cumulative stars over time |
| `tiles-chart.html` | `stars-100-tiles-chart.png`: one tile per star, stacked by hour |
| `tiles-chart-ko.html` | `stars-100-tiles-chart-ko.png`: Korean version of the tile chart |
| `thesis-chart.html` | `stars-100-thesis-chart.png`: lilac card with a small curve |
| `tiles.html` | `stars-100-tiles.png`: pixel "100" made of 100 tiles |
| `thesis.html` | `stars-100-thesis.png`: lilac card |
| `fingertip.html` | `stars-100-fingertip.png`: a finger pressing the "100" |

## Regenerate

```bash
python3 docs/assets/banners/src/stars/render.py              # all posters, saved data
python3 docs/assets/banners/src/stars/render.py --refresh    # refetch star data with gh first
python3 docs/assets/banners/src/stars/render.py curve        # one poster
```

You need Chrome or Chromium (`--chrome PATH` if it isn't on `PATH`). Rendering also needs network access, because fonts load from Google Fonts and jsDelivr. `--refresh` needs an authenticated `gh`.

## Data

`assets/star-hours.js` lists, for each of the first 100 stargazers, the hours from repo creation (2026-12-04 10:03:51 UTC) to their `starred_at` time. The 100th star arrived at +29.5 h. The stargazers API lists only people who still star the repo, so anyone who starred and later unstarred is missing.

## Reusing for another milestone

The charts read the data file. The headline "100", the `0100 STAR` badge, `@e100`, and the 29.5 h label in `thesis-chart.html` are written into the HTML. `tiles.html` draws a fixed pixel "100", and `tiles-chart*.html` expect exactly 100 stars with at most 12 per hour. Change `COUNT` in `render.py` and edit those spots.

`assets/finger.webp` is a gpt-image-2 photo, cut out and cleaned up by hand.
