# Object addresses at random initialization and after training

Source: [`../../results/initialization/`](../../results/initialization/README.md) (read-only), produced by `llava/compare_init.py`. `prepare_data.py` copies the drawn values into `data.js` with SHA-256 hashes of the eight JSON inputs and asserts the seed-averaged correlations in the run README (to within 0.001; the README rounds .1335 to .134).

| Panel | What it shows |
|---|---|
| Rows | K: K-only ridge address from object keys after the current layer's rotation (`ridge`). ΔQ: natural address, last prompt token query differences reading the same keys (`natural`). |
| Columns | Random initialization (draw 1, `init0`, seed 2026122201) and trained, for Qwen2-VL and LLaVA-1.5. |
| Grey underlay | Trained LLaVA only: K-only ridge address before rotation (`ridge_pre`), on the same scale as the coloured lattice. For Qwen the two are nearly identical (x .99 / .99) and the underlay is omitted. |
| Numbers | Off-axis Pearson correlation with physical x and y (64 sites). Under random initialization, the range over all three draws; trained, the single value. |

Rebuild:

```sh
python3 prepare_data.py
WIDTH=1480 ../render.sh init-addresses/init-addresses.html
```

Suggested caption:

> **Two-dimensional object addresses emerge with training.** A moving object's key is read by a ridge fit (K) or by the change in the question token's query (ΔQ), both after the current layer's rotation, on 64 held-out off-axis positions. At random initialization the keys carry a nearly one-dimensional row code that the query does not read consistently: its correlation with y has a random sign across draws. Trained keys form a two-dimensional lattice that the query reads. In LLaVA the current 1D rotation folds the horizontal axis of the key lattice (grey: before rotation), yet the query change still recovers it. Random draws are architectural references, not training history; the models also differ in encoder, tokenization, positional scheme and training data.

Conventions:
- One draw is shown by a fixed rule (the first seed); `init1` and `init2` belong in the appendix. Their lattices are in `../../results/initialization/addresses.png`.
- Lattices keep the run's conventions: mean over 16 held-out assignments, equal scaling on both axes, no rotation or sign adjustment, image y downward. Each panel is scaled to its own largest coordinate (with the underlay, the largest of both).
- Colour is a bivariate position key, corners `#2d3a8c` (top left), `#1b998b` (top right), `#c8553d` (bottom left), `#e3b23c` (bottom right), blended in Lab, drawn once at the top left as a small lattice. Nodes take their position's colour; each edge joins grid neighbours and takes the Lab midpoint of its two ends. Edges in the two initial LLaVA panels are at 45% opacity so the tangle stays legible. The underlay is `#d6dade`.
- Each pair of panels sits side by side under one header, "random initialization → trained"; there is no arrow column. Correlations sit inside each panel at the bottom left.
- Schibsted Grotesk for text, KaTeX for K and ΔQ.

Not shown: pre-rotation addresses other than the trained LLaVA underlay, four-feature energy, x–y cosine, axis singular-value ratios, Q–K pairing, hit counts and the even-grid check. All are in the run JSONs and `rotation.png`.
