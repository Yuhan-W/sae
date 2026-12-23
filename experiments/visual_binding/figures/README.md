# Polished figures

Figures made for presentation and embedding. Result plots live under `../results/`. The exports column lists render targets, including local builds. The paper uses the selected PDFs in [the report](../../../reports/spatial-representations/figures/).

| Folder | Source data | Exports |
|---|---|---|
| [`angular-control/`](angular-control/) | `../results/2026-12-16-angular-control/` | `angular-sweep.{png,pdf}`, `scene-handovers.{png,pdf}` |
| [`field-experiments/`](field-experiments/) | `../results/2026-12-16-field-experiments/` | `field-decomposition.{png,pdf}`, `ray-distance.{png,pdf}` |
| [`init-addresses/`](init-addresses/) | `../results/initialization/` | `init-addresses.{png,pdf}` (landscape, `WIDTH=1480`) |
| [`laplace-modes/`](laplace-modes/) | `../results/qwen2-laplace/`, `../results/llava-ab/` | `laplace-modes.{png,pdf}` (landscape, `WIDTH=1760`) |
| [`overview/`](overview/) | `output/binding_circuit/overview-scenes/` (local, not in git) | `overview.{png,pdf}` (landscape, `WIDTH=1550`) |
| [`circuit-overview/`](circuit-overview/) | `output/binding_circuit/overview-scenes/` (local, not in git) | `overview.{png,pdf}` (`WIDTH=1920`) |
| [`method-overview/`](method-overview/) (paper Figure 1) | the same scenes and `output/binding_circuit/functional-geometry/` (local, not in git) | `method-overview.{png,pdf}` (`WIDTH=1920`), `paper.{png,pdf}` (`WIDTH=1812`) |
| [`qk-geometry/`](qk-geometry/) | `../results/joint-modes/`, local trajectory caches | `qk-geometry.{png,pdf}` (`WIDTH=1920`) |
| [`training-keys/`](training-keys/) | local trajectory caches | `training-keys.{png,pdf}` (`WIDTH=1752`) |
| [`qk-pairing/`](qk-pairing/) | `../results/functional-geometry/`, `../results/spectral-filter/`, `../results/llava-ab/`, local caches | `qk-pairing.{png,pdf}` (`WIDTH=1300`) |
| [`address-cutoffs/`](address-cutoffs/) | `../results/address-cutoffs/` | `address-cutoffs.{png,pdf}` (`WIDTH=1920`) |
| [`position-readers/`](position-readers/) | `init-addresses/data.js` | `position-readers.{png,pdf}` (`WIDTH=1920`), `paper.{png,pdf}` (`WIDTH=1824`) |
| [`photo-prediction/`](photo-prediction/) | `../results/natural-p2/`, local activations in `tmp/p2` | `photo-prediction.{png,pdf}` (`WIDTH=1920`) |
| [`photo-stability/`](photo-stability/) | `../results/kernel-transfer/`, `../results/natural-pilot/` | `photo-stability.{png,pdf}` (`WIDTH=1920`) |
| [`coordinate-pairing/`](coordinate-pairing/) | `init-addresses/data.js`, `../results/init-kernels/` | `coordinate-pairing.{png,pdf}` (`WIDTH=1920`) |
| [`kernel-views/`](kernel-views/) | `kernel-atlas/data.js`, `../results/init-kernels/` | `kernel-views.{png,pdf}` (`WIDTH=1920`) |
| [`query-card/`](query-card/) | `output/binding_circuit/overview-scenes/` (local, not in git) | `query-card.{png,pdf}` (standalone card, `WIDTH=1920`) |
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
