# Overview figure

One scene and two routes to another object in Qwen2-VL-7B: we add a query edit, or only the question changes. The figure explains the two questions of the paper. It is a single example and carries no success rate.

Source: `output/binding_circuit/overview-scenes/` (local). Scenes come from `transfer/overview_scenes.py`, model outputs from `transfer/overview_collect.py`, and the 12-scene check from `transfer/overview_check.py`. `data.js` stores every plotted value and the SHA-256 of each input.

```sh
.venv/bin/python experiments/visual_binding/figures/overview/prepare_data.py
WIDTH=1550 experiments/visual_binding/figures/render.sh overview/overview.html
```

Suggested caption:

> **Two routes to the same place.** Qwen2-VL-7B is asked for the color of the cube. (a) Addressability: the question stays the same and an edit Δq, fitted to the motion of objects in other images, is added to the query. Its horizontal and vertical parts each raise the scores of two objects; together they single out the pyramid. (b) Native use: only one word of the question changes, and the model's own score change has a similar shape. Attention moves to the pyramid and the answer becomes green in both cases. Each score map has its own color scale, so compare shapes and not strengths. The edit also contains two smaller quadratic parts that are not drawn.

Layout: an HTML grid with one SVG per map. All maps are the same 16 × 16 token lattice; the starting scene spans both routes, and the edit field sits directly above the model's own change because that comparison is the point of the figure. Color belongs to the data and the answers; panels have no backgrounds, shadows or rounded corners.

What is drawn:
- Attention: mean over the 336 heads of blocks 16–27 at the last prompt token, on the 16 × 16 visual tokens. All three scenes share one scale (opacity 0.84 · (a / max)^0.55). The maximum is in the edited scene; the unedited maxima are 27% and 32% of it.
- Score maps: scores centered over visual tokens within each head, then summed over heads. Each map is divided by its own 98.5th-percentile absolute value and clipped.
- The first ≈ stands for the omitted quadratic terms. RMS of the four parts of the edit field: x 555, y 458, x² 104, y² 42.
- The second ≈ is a comparison of shape. The spatial correlation of the two maps is 0.97 in this scene, and the edit field is 2.3 times as strong as the model's own change (RMS 815 and 362).
- The outlines on the score maps mark the objects; they are projected from the Blender meshes. Inner edges are traced by hand on scene 00.

Scope: scene 00 was fixed as the example before collection. The command norm (300) and quadratic weight (0.25) come from the earlier cardinal calibration and were not tuned here. In the 12 scenes the edit toward the pyramid gives the pyramid's color 12/12 times; edits toward the sphere and cylinder at the same norm give 6/12 and 1/12, so the caption should not claim control to arbitrary positions. LLaVA-1.5 answers the unedited cube question incorrectly in scene 00 and is not shown.
