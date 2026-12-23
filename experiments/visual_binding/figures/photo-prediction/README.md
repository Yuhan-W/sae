# Predicting a change of referent on photographs

Figure 6, Section 6.1.

```sh
export PYTHONPATH=tmp/natural/deps:.
.venv/bin/python experiments/visual_binding/figures/photo-prediction/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh photo-prediction/photo-prediction.html
```

- The page loads `../mode-steering/figure.css` first, so both figures share one grid, card style and type. A change there also changes this figure.
- Rates come from [the confirmation set](../../results/natural-p2/README.md). The script recomputes the four rates in panel a from the cached activations in `tmp/p2` and checks them, the pair means and the energy split against the archive.
- **Panel a** shows confirmation pair 1 (COCO train2017 images 330500 and 383209) in LLaVA. We chose it because it matches the example in the introduction. Its paired advantage is 47.8 points, against a mean of 44.0. In Qwen it is 15.7, against 21.1.
- Maps sum centered score changes over all heads in blocks 20–31. The three maps of a row share one scale, the 98th percentile of the actual change, so the predictions look pale. The rates below them use conditional attention computed per head, averaged over both question directions. They do not describe the summed maps.
- "Other layout" replaces the displacement with the one from the other photograph. Keys and source query stay the same.
- Gray padding is cropped from the photographs and maps. Outlines are COCO annotations (`outlines.json`).
- **Panel b** has one dot per pair and layout, averaged over its two photographs. Zero means copying the source attention. Shading marks predictions better than that. Vertical offsets only separate dots.
- **Panel c** splits centered score energy, unlike the attention rates elsewhere in the figure. "Best fit" uses the best four coefficients for each image, given the observed change. It is an in-sample ceiling, not a prediction. The part outside may still contain spatial structure.

`paper.html` is generated for `reports/spatial-representations/draft.tex`: the same page with class `paper` (larger text, no outer margin).

```sh
cd experiments/visual_binding/figures
sed 's/<body>/<body class="paper">/' photo-prediction/photo-prediction.html > photo-prediction/paper.html
WIDTH=1824 ./render.sh photo-prediction/paper.html
cp photo-prediction/paper.pdf ../../../reports/spatial-representations/figures/photo-prediction.pdf
```
