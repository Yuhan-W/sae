# Pairing and gain (Figure 4 draft)

Do queries and keys vary along the same spatial functions, and do keys amplify that variation? No new model runs.

```sh
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python experiments/visual_binding/figures/qk-pairing/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh qk-pairing/qk-pairing.html
```

- **a.** The score of a query with the object at one position against the object key at every other position, after removing row and column means. Cells give the share of that energy (squared scores, summed over heads and 16 held-out assignments) carried by each pair of functions; shares under 1% are left blank. Here k is the key of the moving object after RoPE, pooled over its patches (kappa(t) in the paper), one row per image. It is not F_I. The sixteen pairs cover 95% (Qwen) and 88% (LLaVA) after training, and about 16% and 10% at initialization, so most of the initial energy lies outside these functions.
- Row labels appear once per model and column labels once for both models. All four matrices share the same order.
- Initial matrices average three seeds. Diagonal by seed: .092, .079, .083 (Qwen); .044, .052, .044 (LLaVA). The LLaVA initial matrices are new here, computed from the local cache. The same code reproduces the archived trained matrix.
- LLaVA's pairing is uneven: y holds 59%, x 20%, both squares together 3%.
- **b.** Within each head, rank the eigenvectors of the held-out score Gram by decreasing gain. Pool energies over heads and four motion directions before normalizing each cumulative curve by its own total. Solid lines show motion, dashed lines the isotropic expectation at matched energy per head. At rank eight the query baseline is 8/128. The score baseline accounts for the operator spectrum. Horizontal position uses log rank.
- **c.** For natural switches, project the observed query change onto the four-dimensional referent span fitted on other layouts. Compare score and source Fisher gains with the Euclidean orthogonal remainder. Bars start at zero and the gray bar is the orthogonal remainder, the unit of gain. The dark lines show archived 95% percentile intervals from 3,000 bootstrap draws over 24 layouts, holding fits fixed. The two sources are `spectral-filter/orthogonal.json` and `llava-ab/switch.json`.

`paper.html` is generated for `reports/visual-addressing/draft.tex`; edit `qk-pairing.html` and rebuild from `figures/`:

```sh
sed 's/<body>/<body class="paper">/' qk-pairing/qk-pairing.html > qk-pairing/paper.html
WIDTH=1824 ./render.sh qk-pairing/paper.html
cp qk-pairing/paper.pdf ../../../reports/visual-addressing/figures/qk-pairing.pdf
```
