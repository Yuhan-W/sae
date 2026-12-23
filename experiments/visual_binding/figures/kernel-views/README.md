# Two views of a spatial response kernel

Figure 3, Section 4.3. No new model runs. The checked-in assets suffice for rendering. To refresh them, first generate the [local atlas data](../kernel-atlas/README.md).

```sh
.venv/bin/python experiments/visual_binding/figures/kernel-views/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh kernel-views/kernel-views.html
```

- The page loads `../mode-steering/figure.css` first, so it shares the grid, cards and type of Figures 5 and 6.
- Symbols follow Section 3.1 of the draft. Panel a shows $S_I$, centered over patches and targets, and averaged over trajectories and heads. Panels b and c use the crossed scores $C_{\sigma,\tau}$, over all 16 × 16 pairs of query and object trajectories, with squared energies summed over heads and pairs. The modes are eigenvectors of their position Gram, not the fixed functions $\Phi$.
- **Panel a** uses the LLaVA kernel for COCO train2017 image 330500 from `../kernel-atlas/data.js`: 81 target positions by 576 patches, averaged over 16 held-out motion trajectories and all heads in blocks 20–31. The photograph supplies keys only. No target object is present at the marked places.
- The nine places are the ends and middle of the motion grid, at 25, 50 and 75% of the padded image. They fall on token corners, so the matching patch is the token below and to the right. They were fixed by this rule, not chosen by appearance.
- Both blocks share one scale, the 98th percentile of absolute scores over the full kernel. Field tiles are cropped to the photograph. Tuning tiles span only the motion grid, the middle half of the padded image, so their extent differs from that of the fields.
- The outlined cell is one matrix entry, with the target at the upper right and the patch at the middle right.
- The 96% is the share of the displayed mean kernel captured by the four standardized functions, over all patches including padding. It suppresses differences between trajectories. The first held-out trajectory alone gives 87%. The four-term reconstruction is in the appendix.
- Across patches in this image, the horizontal slope correlates with horizontal patch position at .73 and the vertical slope with vertical position at .82. This describes one photograph.
- **Panels b and c** use the trajectory operator $T_\sigma$, whose keys are pooled over the object at each position, from `../../results/init-kernels/`. Their percentages do not compare directly with panel a.
- Panel b shows seed 1 as the random network. Mode signs are arbitrary; gradients are drawn rising to the right or the top. Height and color are scaled within each mode.
- Panel c sums eigenvalues of the held-out position Gram, so each curve is the best possible coverage at that rank. All three seeds are drawn.

`paper.html` is generated for `reports/spatial-representations/draft.tex`: the same page with class `paper` (larger text, no outer margin).

```sh
cd experiments/visual_binding/figures
sed 's/<body>/<body class="paper">/' kernel-views/kernel-views.html > kernel-views/paper.html
WIDTH=1824 ./render.sh kernel-views/paper.html
cp kernel-views/paper.pdf ../../../reports/spatial-representations/figures/kernel-views.pdf
```
