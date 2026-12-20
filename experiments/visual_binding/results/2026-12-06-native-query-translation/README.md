# Native query geometry under fixed-identity object translation

Moving the queried object produces a consistently signed displacement in the frozen query plane. The magnitude is smaller than predicted by the original fit, and the full query moves substantially outside the plane.

![Measured projected query increments and off-plane residuals](query-increments.png)

Each open circle is the endpoint of one measured projected increment after moving the queried object. Each colored arrow averages the same starting cell across 16 scene groups. The six starts are ordered by row and then column for rightward moves, and by column and then row for downward moves. The dashed arrow is the unscaled frozen prediction. Positive vertical coefficients point down, as in image coordinates. Residual dots represent the RMS across six starts within a scene group. Their vertical jitter is for visibility. Diamonds show the pooled RMS.

## Stimuli and measurements

The experiment uses Qwen2-VL-7B-Instruct at revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`. The 16 new groups use seed `20261208`. Each group appears in two distractor layouts with the same four shapes, colors and background. One object visits the nine points of a 3 × 3 grid at coordinates −0.5625, 0 and +0.5625 grid steps on each axis. Adjacent positions differ by 84 pixels in the 448 × 448 image. In each layout the remaining three objects stay fixed. The first layout places them along the perimeter, and the second distributes them across three sides. The distractor arrangements cycle through four rotations.

Two shape-to-color prompts are applied to every image. One names the moving object and one names the same stationary object across all nine positions. The second provides a same-image control for changes unrelated to querying the mover. All 288 images were evaluated with both prompts. Candidate-constrained native top-1 was correct on all 576 questions.

For each prompt, stack the natural final-token, pre-mRoPE queries from all 28 heads at layers 16–27 into a column vector \(q(p)\in\mathbb R^{43{,}008}\). For each of six rightward and six downward adjacent steps per layout and group, compare \(\Delta q=q(p+g)-q(p)\) with the prediction \(\widehat A g\). The axes \(\widehat A\) were frozen from the December 5 fit, with SHA-256 `bfedc3f5c87ab8fa12ae6cd2f6d98e14b06f579962fdd8c470f496bca71ded65`. The previously calibrated steering operator uses \(2\widehat A g\) and is scored separately.

The projected coefficients are \(c=\widehat A^+\Delta q\). Divide them by the physical step length and compare with the appropriate unit vector. The projection is \(\widehat A c\). Plane energy pools squared projection norms over squared full increment norms. Relative RMSE normalizes the RMS prediction error by RMS \(\lVert\Delta q\rVert_2\), so values below 1 improve on predicting no change. Attention progress averages the forward displacement of the image-conditioned patch-attention centroid divided by the object step. Confidence intervals resample scene groups within each layout, preserving the six repeated starts.

## Native geometry

| Layout | Step | Mean aligned gain (95% scene bootstrap) | Other-coordinate gain | Plane energy | Full-query relative RMSE |
|---|---|---:|---:|---:|---:|
| Perimeter | Right | 0.60 [0.53, 0.67] | −0.09 | 32.4% | 0.94 |
| Perimeter | Down | 0.62 [0.47, 0.77] | −0.26 | 50.1% | 0.92 |
| Irregular | Right | 0.63 [0.59, 0.68] | +0.06 | 31.1% | 0.90 |
| Irregular | Down | 0.54 [0.50, 0.59] | −0.10 | 30.7% | 0.97 |

The two query axes are oblique. The aligned coefficient has the expected sign in 384/384 measured moves when the prompt names the mover. With the same images and the stationary-object prompt, mean aligned gains range from −0.17 to −0.10, with positive signs in 36/384 moves. Forward attention-centroid progress averages 40–49% of the physical step when querying the mover and −6% to −3% when querying the stationary object.

The downward aligned gain varies with the starting cell (0.36–0.77 across the twelve layout-specific start means). The frozen unscaled map predicts the sign consistently, yet has a full-query relative RMSE of 0.90–0.97. The calibrated steering scale has a relative RMSE of 1.39–1.67. These results support target-dependent, directional correspondence within the plane. A fixed additive translation of the entire query remains a poor quantitative description at this step size. Two layouts share the same scene groups, and all observations concern one checkpoint and marked synthetic scenes.

[Native geometry run](https://modal.com/apps/cnwangyuhan/main/ap-cKJiEaioLNirBwlpo7meXE) · [Geometry metrics](metrics.json)

## Functional transfer on fixed receiver images

For each group and layout, select one rightward and one downward step by cycling over the six starting cells. The 64 receiver images contain two independently colored objects at the corresponding origin and destination. Each receiver uses the two colors absent from its donor. The origin shape matches the donor's queried shape, and the destination has a different shape. The fixed receiver prompt asks for the origin shape's color. Each condition changes the late visual scores at the final prompt token using the existing image-only query transfer. The receiver's keys and values remain live. Self-Q reproduces the unedited receiver logits exactly.

| Source query | Destination top-1 | Destination top-1 on native switches | Mean destination − origin margin | Mean absolute margin error vs. native end | Attention TV vs. native end |
|---|---:|---:|---:|---:|---:|
| Receiver self-Q | 0/64 | 0/22 | −7.63 | 6.41 | 0.095 |
| Native start | 0/64 | 0/22 | −4.05 | 2.83 | 0.039 |
| Native end | 22/64 | 22/22 | −1.22 | 0.00 | 0.000 |
| Native start + frozen prediction | 30/64 | 18/22 | −0.06 | 1.66 | 0.024 |
| Native start + calibrated steering edit | 57/64 | 22/22 | +2.69 | 3.93 | 0.055 |
| Native start + projected measured increment | 15/64 | 15/22 | −1.72 | 0.81 | 0.018 |

The switch subset contains the receiver trials in which the native start picks the origin and the native end picks the destination. Attention total variation (TV) compares full-row distributions collapsed to 256 image patches and one non-image bin after averaging the recorded heads and layers.

The frozen prediction improves agreement with the native endpoint relative to the native start in both mean absolute margin error and attention TV. It also induces 12 additional destination choices among the 42 native non-switch trials, while missing four native switches. The calibrated edit redirects more trials and produces a larger deviation from the native-end readout. Projecting the **measured** native increment onto the plane gives the closest average match among the tested direction-based edits, although it loses seven native destination wins. Native-end transfer itself switches only 22/64 trials. The receiver assay therefore supports partial functional overlap in this setting, with room for the receiver's native state and the off-plane increment to matter.

[Fixed receiver run](https://modal.com/apps/cnwangyuhan/main/ap-r7HorJIkfhyURxwhHStyWh) · [Transfer metrics](transfer-metrics.json)

## Reproduction

Run from the repository root with the saved December 5 fit and its reference JSON in `output/binding_circuit`.

```bash
modal run -m experiments.visual_binding.steering.native_query_translation
modal run -m experiments.visual_binding.steering.native_query_translation::transfer
python -m experiments.visual_binding.steering.analyze_native_query_translation \
  output/binding_circuit/native-query-translation \
  experiments/visual_binding/results/2026-12-06-native-query-translation
```

The local run directory holds the frozen axes, manifest, full queries, logits, patch attention, masks and receiver-transfer outputs.
