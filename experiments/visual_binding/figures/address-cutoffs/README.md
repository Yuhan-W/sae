# Effective addresses by smoothness cutoff (Figure 6)

How does the position read by query changes unfold as smoothness modes are added (Section 5.1)? No new model runs. Numbers come from [address-cutoffs](../../results/address-cutoffs/README.md).

```sh
.venv/bin/python experiments/visual_binding/figures/address-cutoffs/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh address-cutoffs/address-cutoffs.html
```

- Each lattice is the mean address over 16 held-out assignments, read by the four-site query differences after projection onto the first k smoothness modes of each head, with no rescaling. The keys are those of the moving object after RoPE. "all 128" is the trained lattice of `../training-keys`.
- Colors mark object position as in `../coordinate-pairing`. The key is not repeated here, so the caption refers to it.
- One scale per model across cutoffs. Scales differ between models, so sizes do not compare across them. Lattices share a vertical origin within a model and are centered horizontally in their column.
- `r_x` is the signed correlation between horizontal address and position, pooled over the 64 off-axis sites of the 16 assignments. The script recomputes both correlations and checks them against the archive. Vertical correlations are at least .98 in every lattice shown.
- Correlation recovers before magnitude. In LLaVA the horizontal slope is 7% of its full value at 8 modes, 68% at 12 and 88% at 16.
- Not shown: the Motion reader (same contrast, .377 to .958 between 8 and 16 modes in LLaVA), slopes, axis balance and the comparison with steering. Steering used other images and another observable, so this figure does not show mediation.

`paper.html` is generated for `reports/spatial-representations/draft.tex`; edit `address-cutoffs.html` and rebuild from `figures/`:

```sh
sed 's/<body>/<body class="paper">/' address-cutoffs/address-cutoffs.html > address-cutoffs/paper.html
WIDTH=1824 ./render.sh address-cutoffs/paper.html
cp address-cutoffs/paper.pdf ../../../reports/spatial-representations/figures/address-cutoffs.pdf
```
