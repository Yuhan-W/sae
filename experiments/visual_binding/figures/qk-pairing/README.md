# Spectral alignment and gain (appendix)

Do visual keys amplify spatial variation in queries? No new model runs.

```sh
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python experiments/visual_binding/figures/qk-pairing/prepare_data.py
WIDTH=1300 experiments/visual_binding/figures/render.sh qk-pairing/qk-pairing.html
```

- The pairing matrices are drawn in `../coordinate-pairing`. `data.js` keeps the separately computed copies (query rows, key columns), which match the transposed values there.
- **a.** Within each head, rank the eigenvectors of the held-out score Gram by decreasing gain. Pool energies over heads and four motion directions before normalizing each cumulative curve by its own total. Solid lines show motion, dashed lines the isotropic expectation at matched energy per head. At rank eight the query baseline is 8/128. The score baseline accounts for the operator spectrum. Horizontal position uses log rank.
- **b.** For natural switches, project the observed query change onto the four-dimensional referent span fitted on other layouts. Compare score and source Fisher gains with the Euclidean orthogonal remainder. Bars start at zero and the gray bar is the orthogonal remainder, the unit of gain. The dark lines show archived 95% percentile intervals from 3,000 bootstrap draws over 24 layouts, holding fits fixed. The two sources are `spectral-filter/orthogonal.json` and `llava-ab/switch.json`.

`paper.html` is generated for `reports/spatial-representations/draft.tex`; edit `qk-pairing.html` and rebuild from `figures/`:

```sh
sed 's/<body>/<body class="paper">/' qk-pairing/qk-pairing.html > qk-pairing/paper.html
WIDTH=1204 ./render.sh qk-pairing/paper.html
cp qk-pairing/paper.pdf ../../../reports/spatial-representations/figures/qk-pairing.pdf
```
