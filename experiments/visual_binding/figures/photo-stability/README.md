# From synthetic scenes to photographs

Figure 4, Section 5.1. No new model runs.

```sh
.venv/bin/python experiments/visual_binding/figures/photo-stability/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh photo-stability/photo-stability.html
```

- Motion queries are fixed throughout. Only the keys change. The 48 COCO photographs are the exploratory pilot sample. No answers were steered on them.
- **Panel a** (`results/kernel-transfer`): share of score energy, pooled over heads and 16 held-out trajectories, captured on each photograph by four position functions. Blue uses functions learned once on synthetic donor scenes. Gray refits the best four on that photograph, an in-sample optimum. Numbers give means. The largest gap on one photograph is .35 points in Qwen and .52 in LLaVA. The axis starts at 92%.
- **Panel b** (`results/natural-pilot`): share of score energy of the linear horizontal and vertical motion directions at each smoothness mode, summed over heads. Synthetic modes use the eight motion donors, photo modes use all 48 photographs. The two sets are estimated separately, so mode 5 on photographs and mode 5 on synthetic scenes are different directions. Labels mark the largest share.
- Vertical scales differ between the horizontal and vertical columns and are shared by both models. Modes 17 to 128 are not drawn. In Qwen they hold 14–15% under photo keys and 27–35% under synthetic keys. In LLaVA they hold 7–11% and 10–18%.
- Shading marks modes 9 to 16, the range between the cutoffs 8 and 16 in `../mode-steering`.
- The photo spectrum pools all photographs, so it has no per-photo spread. In two halves with disjoint noun combinations the horizontal LLaVA peak falls at modes 5 and 4.
- Not drawn: the centered squares. Their peaks move from modes 2 and 2 to 6 and 5 in Qwen, and from 9 and 2 to 6 and 2 in LLaVA.
- `prepare_data.py` checks means, gaps and peaks against the values in the draft, and the synthetic spectrum against the archived Laplace runs.

`paper.html` is generated for `reports/spatial-representations/draft.tex`; edit `photo-stability.html` and rebuild from `figures/`:

```sh
sed 's/<body>/<body class="paper">/' photo-stability/photo-stability.html > photo-stability/paper.html
WIDTH=1824 ./render.sh photo-stability/paper.html
cp photo-stability/paper.pdf ../../../reports/spatial-representations/figures/photo-stability.pdf
```
