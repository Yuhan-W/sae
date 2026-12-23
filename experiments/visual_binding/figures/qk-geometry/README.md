# Query and key geometry (Figure 2 draft)

How the last token's query and the moving object's key vary with object position in the trained checkpoints. No new model runs.

```sh
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python experiments/visual_binding/figures/qk-geometry/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh qk-geometry/qk-geometry.html
```

- **a.** PCA on trajectories centered per scene, heads concatenated, fitted on 8 donor assignments and applied to 16 held-out ones. Queries are after RoPE. Keys are pooled over the moving object's patches, so they are not the whole image. The percentage under a surface is the held-out variance of its three components. Single components are drawn only in `../training-keys`, to avoid showing the trained key maps twice. The four-function fractions of the same arrays match the paper (.909 and .808 for queries, .939 for Qwen keys).
- Surfaces are mean held-out coordinates in the first three components. Each is rotated or reflected rigidly toward a common view and scaled on its own, so shapes compare and sizes do not. Gray is a projection onto a floor, for depth only. Three components hold 55 to 81% of the variance.
- LLaVA keys after RoPE: horizontal position is absent from the leading components (R² 0.00 from the first four) but readable from the first eight (R² .89). Do not write that the information is lost. Natural query differences read it at r = .935.
- LLaVA key component 4 before RoPE repeats poorly across scenes (repeatable fraction .30). Its checkerboard (drawn in `../training-keys`) is probably patch phase: one step is 1.5 LLaVA patches. This was not tested.
- **b.** Score components: the joint modes from `results/joint-modes`, not refit. They diagonalize query covariance under the mean key Gram; percentages are donor score energy. Top: coefficient by object position. Bottom: score field on held-out mean keys. Five modes are shown because Qwen needs the fifth to cover the four functions (weakest canonical cosine .416 with four, .968 with five).
- Map signs are arbitrary and set toward the best-matching function. Each map has its own scale. Curved components are expected for smooth one-dimensional variation and do not by themselves show a spatial code.

`paper.html` is generated for `reports/spatial-representations/draft.tex`; edit `qk-geometry.html` and rebuild from `figures/`:

```sh
sed 's/<body>/<body class="paper">/' qk-geometry/qk-geometry.html > qk-geometry/paper.html
WIDTH=1824 ./render.sh qk-geometry/paper.html
cp qk-geometry/paper.pdf ../../../reports/spatial-representations/figures/qk-geometry.pdf
```
