# Method overview (Figure 1)

Panel a builds a spatial response kernel: queries recorded while one object moves, scored against the keys of another, fixed image. The same image then receives an edited query (b) or a changed question (c). It replaces `../circuit-overview` in the paper, whose left half explains a circuit that the draft no longer discusses. Panels b and c reuse that folder's score maps, scene and attention.

```sh
# from the repository root
blender -b --python-exit-code 1 -P experiments/visual_binding/transfer/token_scenes.py -- experiments/visual_binding/figures/method-overview/positions.png
PYTHONPATH=. .venv/bin/python experiments/visual_binding/figures/method-overview/prepare_data.py
cd experiments/visual_binding/figures
WIDTH=1920 ./render.sh method-overview/method-overview.html
sed 's/<body>/<body class="paper">/' method-overview/method-overview.html > method-overview/paper.html
WIDTH=1812 ./render.sh method-overview/paper.html
cp method-overview/paper.pdf ../../../reports/spatial-representations/figures/overview.pdf
```

- No new model run. Queries are the archived Qwen2-VL motion queries (`functional-geometry/paired-trained.npz`) and keys are those stored for overview scene 00. `prepare_data.py` checks that the keys reproduce a recorded score field.
- The left canvas is a drawing of the recorded positions, not a model input. The archived images are flat, show one star at a time and contain three more shapes. Positions are to scale and dots mark the 9 × 9 grid, but the star is enlarged. The four stars are at (−4, −4), (4, −4), (−4, 4) and (4, 4).
- The queries come from assignment 607, one of the eight donors used to fit the motion directions, chosen because its moving object is a blue star. In all eight donor scenes the four targets give the highest mean score to the cube, sphere, cylinder and pyramid, in that order. The script asserts this.
- For p₃ the lead is small in this scene: 148 on the cylinder and 128 on the pyramid.
- `S_I` follows Eq. 2 of the draft: patches are centered within each head and the mean query over the 81 positions is removed. Maps sum the 336 heads of blocks 16–27 and share one scale. "Favors" compares mean scores on the four objects, not all patches.
- Attention in b and c is the measured attention of `../circuit-overview` over a paler copy of the scene. Opacity is 0.92 × (value / largest patch)^0.8, scaled per scene, so blue shows where, not how much, across scenes.
- `Δq` in panel b is the full applied edit, including two smaller quadratic parts that are not drawn; hence ≈. It is fitted on the full motion grid of the donors. Every map in b has its own scale. The first two maps in c share one. See `../circuit-overview/README.md`.
- One scene, for illustration.
