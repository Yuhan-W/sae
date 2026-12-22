# Query card

A standalone landscape card (1920 × 1080) that explains the mechanism and the two questions, for a reader who has not seen the project. It replaces nothing in the paper; the more compact version is [`../overview/`](../overview/).

Source: scene 00 of `output/binding_circuit/overview-scenes/` (local), Qwen2-VL-7B. See [`../overview/README.md`](../overview/README.md) for how the scene, edit strength and 12-scene check were set.

```sh
.venv/bin/python experiments/visual_binding/figures/query-card/prepare_data.py
WIDTH=1920 experiments/visual_binding/figures/render.sh query-card/query-card.html
```

Conventions:
- Violet is our intervention, dark ink is the model on its own.
- Beams connect a query to the 10 patches with the most attention (mean over the 336 heads of blocks 16–27). They hold 43%, 70% and 44% of the image attention for the original, pushed and new query. Width and patch tint share one scale. Beams to empty corner patches are real and are kept.
- In the small scenes a patch keeps its color where the move raises its score (positive part of the head-summed, head-centered score change, divided by the map's 95th-percentile absolute value, power 0.6). Losses are not distinguished from no change. Each map has its own scale, so they show where and not how much.
- The first ≈ stands for two smaller quadratic parts of the push that are not drawn.
- "Both land on the pyramid" and the answer "Green" hold for both routes in this scene. The spatial correlation of our push and the model's own move is 0.97 here. The card is one example and is not evidence of control to arbitrary positions.
- Presentation only: the floor lighting is divided out and shadows fade before the frame, so the objects stand on the card. The model saw the original square render.
