# Frozen spatial query axes in Blender tabletop scenes

## Design

This pilot transfers the existing Qwen2-VL-7B-Instruct query axes and scale 2 to 12 matched scene groups. The four quadrant signs each occur three times. The grid 2D arm uses the original renderer. The flat 2D arm removes its grid lines. The Blender arm uses the same object identities, color labels and projected centers, rendered with a 39-degree orthographic camera tilt from overhead, roundovers, two area lights and a matte desktop. Blender 5.3.0 renders the 448 × 448 inputs using Cycles. The 3D arm jointly changes the silhouette, shading, and background. It tests rendering transfer under matched screen geometry.

For each scene, the image and center shape-to-color question stay fixed during editing. The diagonal sweep uses fractions 0, 0.25, 0.5, 0.75 and 1 of the original scale-2 edit. Full horizontal and vertical edits and whole-query transfers provide comparisons. Steering hits compare all six candidate color logits. Margin compares the intended color with the strongest other color present. Object attention is full-row mass in the rendered object footprint, averaged across the 12 edited layers and heads. The steering benchmark checks that zero replacement exactly reproduces native candidate logits.

A separate layout uses the same objects and three images in which the queried object moves diagonally in two equal steps. Other objects and the prompt stay fixed. The shift of the other queried, stationary object supplies a control. Regress each adjacent native query difference onto the original frozen axes using their pseudoinverse. Gain divides each coefficient by the signed physical step along that coordinate. Bootstrap intervals resample the 12 paired groups. The same group can contribute both motion steps.

## Results

All ordinary fixed-image questions are correct (48/48 per rendering) and all full-query transplant controls reach the intended object (36/36 per rendering).

| Rendering | Diagonal | Horizontal | Vertical | Diagonal destination attention, no edit → full edit | Mover steps with both signs correct |
|---|---:|---:|---:|---:|---:|
| Grid 2D | 11/12 | 8/12 | 10/12 | 0.43% → 20.81% | 24/24 |
| Flat 2D | 11/12 | 9/12 | 10/12 | 0.42% → 20.93% | 24/24 |
| Blender 3D | 12/12 | 9/12 | 6/12 | 0.58% → 19.65% | 24/24 |

The Blender-minus-flat paired difference in endpoint attention is −1.28 percentage points (95% scene bootstrap [−4.20, +1.85]). The mean diagonal margin gain is +20.85 logits in Blender and +18.33 in flat 2D. Horizontal top-1 is identical. Vertical top-1 is lower in Blender despite similar mean vertical margin gain (+14.01 versus +13.66).

The stationary control has both expected signs on 1/24 adjacent Blender moves and 0/24 flat moves. The corresponding mover gains along the frozen axes are (0.62, 0.44) in Blender versus (0.70, 0.56) in flat 2D. The paired Blender-minus-flat changes are −0.080 [−0.168, −0.014] and −0.128 [−0.186, −0.075]. The plane captures 31.7% of the squared mover-query increment in Blender versus 34.6% in flat 2D. The pilot supports transfer of diagonal steering and directional native tracking to this renderer. It also shows smaller native gains and a reduction in vertical top-1. The group count and bundled rendering changes limit conclusions about equivalence and any individual visual attribute.

![Frozen diagonal steering in three matched renderings](render-comparison.png)

[Modal run](https://modal.com/apps/cnwangyuhan/main/ap-6tveeeLEMTfNLLUPOVwN5Q) · [Metrics](metrics.json)

## Reproduction

Run from the repository root with Blender on PATH and the previous fit under `output/binding_circuit`. Use `--reuse-renders` to reuse the saved 48 rendered frames. The source file for the first scene is saved as `output/binding_circuit/blender-spatial-transfer/renders/00-steer.blend`.

```bash
modal run -m experiments.visual_binding.transfer.spatial_render_transfer
python -m experiments.visual_binding.transfer.analyze_spatial_render_transfer \
  --output experiments/visual_binding/results/2026-12-06-blender-spatial-transfer
```
