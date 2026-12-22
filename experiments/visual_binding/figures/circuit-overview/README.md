# Circuit overview

A 16:9 overview (1920 × 1080). The left half is the short circuit; the right half shows Addressability (a) and Native use (b) in the same columns. The tags a and b mark where each question intervenes in the circuit.

```sh
.venv/bin/python experiments/visual_binding/figures/circuit-overview/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh circuit-overview/overview.html
```

`paper.html` is the version used in `reports/visual-addressing/draft.tex`: the same page with class `paper`, which enlarges the text by about 15% and removes the outer margin (rules at the end of `figure.css`). It is generated, so edit `overview.html` and rebuild. At a 5.5 in text width most small text is about 5 pt.

```sh
cd experiments/visual_binding/figures
sed 's/<body>/<body class="paper">/' circuit-overview/overview.html > circuit-overview/paper.html
WIDTH=1812 ./render.sh circuit-overview/paper.html
cp circuit-overview/paper.pdf ../../../reports/visual-addressing/figures/overview.pdf
```

- Design follows `output/binding_circuit/slide1/slide.html` (rows, layer bands, colors, line weights, callout cards). Each card sits on the path it describes; `figure.js` measures the cards and ends the lines at their edges. The relay bar chart, single-head maps, formulas and patching counts are left out. The font is the vendored Schibsted Grotesk, because Inter is not vendored.
- Scene and attention: scene 00 of `output/binding_circuit/overview-scenes/` (local), Qwen2-VL-7B, cube question. Blue is the last token's attention, mean over the 336 heads of blocks 16–27, opacity 0.75 × (value / largest patch)^0.8. Each scene uses its own largest patch: the edited run peaks 3.7 times higher than the unedited one, so blue shows where, not how much, across scenes.
- The circuit itself (selection at layer 15, relay in layers 16–21, Q·K routing, V readout) was established by patching on the slide 1 scenes. It was not retested on this scene.
- The cube row stops at the relay for clarity; that token's stream continues in the model. Layers 0–14 are not drawn.
- The card shadow is a stack of unblurred layers. A blurred `box-shadow` turned into gray boxes in the macOS rendering of the PDF.
- Addressability uses the recorded edit toward the pyramid: "What color is the cube?" stays, and only the last token's queries in blocks 16–27 change. The answer Green is the recorded output.
- `Δq_x` and `Δq_y` are the linear parts of the edit. Their directions were fitted by regressing the last token's query on object position as an object moved over a 9 × 9 grid in separate, simple images; `Δq` sets how far to go along each. Only q is edited; the score maps are the consequence, computed with the scene's own k. Map titles name the vector whose scores are drawn.
- Score maps are head-centered changes in Q·K summed over the 336 heads, each on its own scale (98th-percentile absolute value, power 1.3), over a gray copy of the scene. `Δq` is the full applied edit, including two smaller quadratic parts that are not drawn; hence ≈.
- "The right side" and "the bottom" summarize trends, not every token. "The pyramid scores highest" compares the mean change on the four objects (`prepare_data.py` prints them).
- Native use compares the recorded runs "What color is the pyramid?" and "What color is the cube?" with no edit. `q_pyramid` and `q_cube` label the head-centered Q·K scores of the two runs, summed over heads, on one shared scale; `Δq_model` is exactly their difference, on its own scale. The first two show scores and the rest of the maps show changes. Empty patches that score high in both runs, such as the upper right corner, mostly cancel. "A pattern close to our Δq" rests on its spatial correlation with the full edit, 0.97 in this scene. The model's own change is weaker: about 0.4 times on the pyramid. Its answer is also Green.
- This is one scene. It illustrates the question and is not evidence of control toward any position.

Suggested caption:

> **Setting and questions.** Left: how Qwen2-VL-7B answers a question about a picture, traced by activation patching. The referring word selects an object, the last token takes the selection over, its query q is compared with the image keys k, and the values v return the color. Right: the two questions we ask about q. **(a) Addressability.** We keep the question and add Δq, a displacement fitted on other images; Δq also contains two smaller quadratic terms that are not drawn. **(b) Native use.** We change one word and compare the model's own displacement with ours. Each gray and orange map is the score field F_I u of the vector u in its title, where F_I applies the centered image keys, summed over the heads of layers 16–27. Blue is attention. Colors are scaled per map (q_pyramid and q_cube share a scale), so they show where and not how much. One scene, for illustration.

The legend writes F_I q for the general case; for a displacement it is F_I Δq.
