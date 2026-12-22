# Query page

A web page that explains where the query sits in the model, as background for the two questions of the project. This is the static first screen: the original question only. Open `index.html` in a browser; the folder is self-contained (the font is a copy from `../vendor/fonts/`).

```sh
.venv/bin/python experiments/visual_binding/figures/query-page/prepare_data.py
```

What it shows:
- The two columns start at the word "cube" and at the empty answer slot (the final prompt token). Time runs down through the 28 decoder layers, numbered from 0. `page.js` measures the columns from the text.
- The scene is scene 00 of `output/binding_circuit/overview-scenes/` (local). Each patch is lit by the attention it gets from the answer slot, averaged over the 336 heads of layers 16–27, divided by the largest patch, power 0.7. Bright empty patches near the corners are real. Unread patches are dimmed and the floor lighting is removed so that the scene joins the page; the model saw the original render.
- `provenance.json` records the answer, the brightest patches and the input hashes.

Scope:
- The circuit (selection at layer 15, relay in layers 16–21, query-key routing and value readout later) comes from activation patching on other scenes, summarized in `output/binding_circuit/slide1/`. It is background here, and was not retested on this scene or shown for LLaVA.
- "Brighter" follows attention, which is the softmax of the match scores within each head, not the raw score.
- When edited queries or other questions are added, all scenes must share one brightness scale.
