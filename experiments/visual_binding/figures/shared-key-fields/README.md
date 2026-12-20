# Shared key fields figure

Source: [`../../results/2026-12-16-shared-key-fields/`](../../results/2026-12-16-shared-key-fields/) (read-only), produced by `shared_key_fields.py` and `analyze_shared_key_fields.py`.

| Page | Claim | Data |
|---|---|---|
| `shared-key-fields.html` (landscape, 1760 px) | About a quarter (24.6%) of the centered late-layer key energy is the same in every layout. That shared part is low-rank (90% in 14 modes; top 8 hold 80%) and repeats across two independent blocks (mean-field cosine 0.992; held-out top-8 coverage 80%). The layout-dependent part is spread (90% in 185 modes; held-out top 8 cover 15%). Across parts the top-8 subspaces overlap little: shared on varying 5.0%, varying on shared 12%, against 3.1% for a random 8-dimensional subspace. | `summary.json`; `fields.npz` (`singular`, `modes`, `share`, `cosine`); `block0.json` (example layout); raw `output/binding_circuit/balanced-key-fields/block{0,1}.npz` for the coverage matrix |

Rebuild:

```sh
python3 prepare_data.py
WIDTH=1760 ../render.sh shared-key-fields/shared-key-fields.html
```

`prepare_data.py` recomputes shares, rank-90 and top-8 values from `fields.npz` and asserts they match `summary.json`. It rebuilds the held-out coverage matrix from the raw per-block Grams with the same decomposition as `analyze_shared_key_fields.py` and asserts that its three saved cells (shared→shared, varying→varying, shared→varying) match `fields.npz` and `summary.json`. SHA-256 hashes of all inputs, including the raw blocks, are in `DATA.inputs`.

New to this figure, not in the run outputs:
- Varying top-8 modes on the other block's shared part: 12.2% (range 5.8–29.6% over groups), averaged over both directions. The run saved the other three cells only.
- Per-group ranges for all four coverage cells.
- The chance level 8/255 = 3.1%: the expected coverage of a random 8-dimensional subspace of the centered 255-dimensional patch space.

Conventions:
- Shared part navy `#22406b`, layout-dependent part amber `#c2852b`.
- Signed modes use a violet–green diverging ramp (`#4f2d7f`, `#a990c9`, `#f6f5f3`, `#7fc0a8`, `#136650`, Lab interpolation). Each mode is divided by its 98th-percentile absolute entry and clipped to ±1, so the strongest few patches saturate (for shared modes, mostly the right-hand column) and interior structure stays visible. The sign convention (largest entry positive) is for display only.
- Newsreader for the title, Schibsted Grotesk elsewhere, KaTeX for the lede formula.

Not shown:
- Modes of the other 47 layer–KV groups and of each block separately. Near-tied modes are not individually stable, so the mode shapes illustrate one group.
- Mean singular-value spectra (in the run's `spectrum.png`) and the per-layer shared share as a chart (its 22–29% range is stated in the text).
- One layout's per-patch departure from the mean field (`example_delta_norm`). Patch centering spreads local changes over all patches, so this map is hard to read as localization.
