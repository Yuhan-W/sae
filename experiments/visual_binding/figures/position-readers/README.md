# Position read by a probe and by query differences (appendix, Figure 8)

Can a probe read a position that the model's own queries read differently (Section 4.2)? No new model runs. Values come from `../init-addresses/data.js`, which checks them against [`../../results/initialization/`](../../results/initialization/README.md). It replaced the six-row plate `reader-comparison.pdf` in the draft.

```sh
# from experiments/visual_binding/figures
WIDTH=1920 ./render.sh position-readers/position-readers.html
sed 's/<body>/<body class="paper">/' position-readers/position-readers.html > position-readers/paper.html
WIDTH=1824 ./render.sh position-readers/paper.html
cp position-readers/paper.pdf ../../../reports/spatial-representations/figures/position-readers.pdf
```

- "probe" is ridge regression from the moving object's keys to its coordinates, fitted separately before and after the current rotary operation at the four axial donor sites. "query" applies the last prompt token's query differences at the same sites to the keys after rotation.
- Each lattice is the mean over 16 held-out assignments, scaled to fit with equal axes and no rotation or sign change. Sizes do not compare. Colors mark object position as in `../coordinate-pairing`.
- `r_x` is the off-axis correlation with horizontal position (64 sites). For the random network the first seed is drawn, with the range over three seeds. Vertical correlations are at least .95 in every lattice shown.
- The query lattices repeat the trained ones in `../coordinate-pairing`, so that the readers can be compared on the same keys.
- Not shown: the random probe before rotation (`r_x` .11 to .15 in Qwen, .03 to .05 in LLaVA) and random query differences, which are in Figure 2(a).
