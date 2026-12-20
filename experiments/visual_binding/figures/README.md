# Polished figures

Figures made for presentation and embedding. Raw result plots stay with their runs under `../results/`.

| Folder | Source data | Exports |
|---|---|---|
| [`angular-control/`](angular-control/) | `../results/2026-12-16-angular-control/` | `angular-sweep.{png,pdf}`, `scene-handovers.{png,pdf}` |
| [`field-experiments/`](field-experiments/) | `../results/2026-12-16-field-experiments/` | `field-decomposition.{png,pdf}`, `ray-distance.{png,pdf}` |
| [`shared-key-fields/`](shared-key-fields/) | `../results/2026-12-16-shared-key-fields/` | `shared-key-fields.{png,pdf}` (landscape, `WIDTH=1760`) |

Shared pieces: `vendor/` (offline KaTeX, D3 and fonts, with sources and licenses below), `export.js` (the page hook `render.sh` reads), `render.sh` (offline PNG and PDF export), and [`NOTES.md`](NOTES.md) (pitfalls and self-checks).

```sh
experiments/visual_binding/figures/render.sh angular-control/angular-sweep.html angular-control/scene-handovers.html
```

## Vendored files

Fetched 2026-12-17.

| Path | Source | License |
|---|---|---|
| `vendor/katex/` | npm `katex@0.16.11`: `dist/katex.min.js`, `katex.min.css` (trimmed to woff2 sources), woff2 fonts | MIT, `vendor/katex/LICENSE` |
| `vendor/d3/` | npm `d3@7.9.0`: `dist/d3.min.js` | ISC, `vendor/d3/LICENSE` |
| `vendor/fonts/` | Google Fonts: Newsreader and Schibsted Grotesk, Latin subsets | SIL Open Font License 1.1 |
