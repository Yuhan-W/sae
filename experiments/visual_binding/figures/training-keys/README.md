# Keys before and after training (Figure 3 draft)

Random initialization against the trained checkpoint. No new model runs.

```sh
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python experiments/visual_binding/figures/training-keys/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh training-keys/training-keys.html
```

- **a.** PCA of object-key trajectories before RoPE, fitted on 8 donor assignments and applied to 16 held-out ones, as in `../qk-geometry`. Keys are pooled over the moving object. Percentages are held-out variance; order comes from the donors, so a later component can hold slightly more (Qwen initialization, 2% then 3%).
- Horizontal position from the leading components, held-out R²: at most .005 from eight components in all six random draws; .976 (Qwen) and .920 (LLaVA) from four components after training. Vertical position is at least .96 from four components everywhere. This describes the leading components, not every direction of the key space.
- **b.** The natural-query address of `../init-addresses`: query differences read keys after RoPE. Lattices are copied, not refit. Correlations use 64 held-out off-axis sites.
- Each lattice is scaled to fit. Before training the raw addresses are far smaller: the largest coordinate is .001 against 3.6 in Qwen, and .13 against 19 in LLaVA, in grid steps. Sizes in the figure therefore do not compare.
- Seed 0 is drawn; ranges cover three draws. Vertical correlation is unstable across draws (−.08 to .88 and −.61 to .56), so the drawn lattice is one example. In LLaVA, components 3 and 4 also change between draws.
- Random draws initialize the whole network, including the vision encoder. The comparison shows the total effect of training and does not say which stage or component produced it.
- The checkerboards in LLaVA are probably patch phase (one step is 1.5 patches). This was not tested.
- These are principal components ordered by variance. They are neither the gain nor the smoothness modes of the paper, which are defined per head on the keys of a fixed image.

`paper.html` is generated for `reports/visual-addressing/draft.tex`; edit `training-keys.html` and rebuild from `figures/`:

```sh
sed 's/<body>/<body class="paper">/' training-keys/training-keys.html > training-keys/paper.html
WIDTH=1824 ./render.sh training-keys/paper.html
cp training-keys/paper.pdf ../../../reports/visual-addressing/figures/training-keys.pdf
```
