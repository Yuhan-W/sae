# Addresses, coverage and pairing of position functions

Figure 2, Section 4.2. No new model runs.

```sh
.venv/bin/python experiments/visual_binding/figures/coordinate-pairing/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh coordinate-pairing/coordinate-pairing.html
```

- All panels use the moving object, whose keys after RoPE are pooled over its mask in a separate render at each of 81 positions (the trajectory operator $T_\sigma$). The page loads `../mode-steering/figure.css` first.
- **Panel a** copies the query-difference lattices from `../init-addresses/data.js`. Correlations use 64 held-out off-axis sites. Seed 1 is drawn for the random network, with the range over three seeds below it. Vertical correlation varies widely between seeds. Lattices are scaled to fit, so their sizes do not compare.
- **Panel b** splits the share captured by $x, y, x^2, y^2$ by axis: horizontal sums $x$ and $x^2$, vertical sums $y$ and $y^2$. Keys are projected along object position $t$, queries and scores along target position $p$. Squared norms are pooled over heads and the 16 test assignments. Scores cross all 16 × 16 pairs.
- **Panel c** projects both axes of $C_{\tau,\tau}$, within assignments, onto the same functions. Shares are relative to all double-centered energy. Cells below 1% are blank. Function names appear once: columns above the first card, rows left of each random matrix. Rows are object functions and columns target functions, as in the definition of $C$; `../qk-pairing` shows the transpose.
- Random networks in panels b and c average the shares of three seeds. Seeds differ by at most 4.4 points in any bar.
- Shares in panel c carry no sign. Panel a tests orientation.
- The functions were chosen from the donor query components (Section 4.2). Each is centered and scaled on the grid, stated once in the text, so the squares carry no extra mark here or in any other figure.
- `prepare_data.py` checks coverage and diagonal shares against the values in the draft.

`paper.html` is generated for `reports/spatial-representations/draft.tex`; edit `coordinate-pairing.html` and rebuild from `figures/`:

```sh
sed 's/<body>/<body class="paper">/' coordinate-pairing/coordinate-pairing.html > coordinate-pairing/paper.html
WIDTH=1824 ./render.sh coordinate-pairing/paper.html
cp coordinate-pairing/paper.pdf ../../../reports/spatial-representations/figures/coordinate-pairing.pdf
```
