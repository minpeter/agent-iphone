# 200-Star Celebration Images

Sources for `docs/assets/banners/stars-200-prism-*.png`. Each HTML file is one 1280×640 poster, rendered at 2× DPR to a 2560×1280 PNG.

| Poster | Output |
| --- | --- |
| `prism-pearl.html` | `stars-200-prism-pearl.png`: Mother-of-Pearl thin-film iridescence shader + 3-layer optical prism sandwich |
| `prism-light.html` | `stars-200-prism-light.png`: Pure gallery white edition |
| `prism-dark.html` | `stars-200-prism-dark.png`: Dark obsidian edition |

## Regenerate

```bash
python3 docs/assets/banners/src/stars-200/render.py
python3 docs/assets/banners/src/stars-200/render.py --regen-shader
```

`assets/prism-hero-original.png` is a cleanly matted dichroic cobalt-and-amber crystal star cutout. `assets/bg-mother-of-pearl.png` is generated procedurally by `render.py --regen-shader`.
