# Frozen spatial interventions on familiar tabletop objects

This transfer pilot uses 12 Blender scenes with a mug, toy car, watering can and camera. Scene 0 is the presentation example with a blue mug and a purple camera at the diagonal target. The other scenes permute colors and positions. The four diagonal signs are balanced. The 39-degree orthographic camera and lighting follow the geometric Blender pilot. The procedural models share a maximum projected extent of 82 pixels on the 448 × 448 model input. Each bounding box is centered at the designated screen position. Rendering produces 12 fixed layouts and 36 images of a single object moving between three diagonal positions. The projected masks exclude shadows.

The original checkpoint, L16–27 query axes, edit scale 2, and layer and head masks remain frozen. The full-query transplant and exact zero replacement are retained. For ordinary binding ablation, compare each native target query with the center query on the same image and apply the matched L17–27 subtraction protocol. For L15, reuse the previous upstream directions and scale 4. Write at the last token of the referring expression, including the final token of the two-word category “watering can”. This is a direct frozen edit transfer to unseen object categories. The pilot does not estimate a new L15 position representation. Prompt forwards are separate when text token lengths differ, so no image positions are misaligned by padding.

The full, planar and orthogonal components of each native center-to-target query difference are also transferred into the same center prompt and image. This within-image assay uses a different source contrast from the earlier fixed-receiver motion experiment. Downstream subtractions after the L15 write use the same frozen plane and layerwise norm-matched control as before.

## Results

Ordinary fixed-scene queries are correct on 48/48 questions. The full-query transplant selects the intended destination on all 36 moves.

| Frozen intervention | Horizontal | Vertical | Diagonal |
|---|---:|---:|---:|
| Full query-plane steering | 5/12 | 8/12 | 12/12 |
| L18–24 query-plane steering | 2/12 | 7/12 | 12/12 |
| Outside L18–24 | 0/12 | 0/12 | 0/12 |
| Top-84-head query-plane steering | 2/12 | 7/12 | 10/12 |
| Frozen L15 two-coordinate write | 2/12 | 5/12 | 10/12 |

The diagonal destination's mean attention mass increases from 0.53% to 16.95%. The moving-object query has the expected sign on both axes for 24/24 paired steps, versus 1/24 when the question names a stationary object. The frozen plane captures 34.8% of the moving query's squared increment. Subtracting the planar component during ordinary inference redirects six answers to the center and reduces the mean target-minus-center margin from +14.84 to +5.95. The matched measured and random complements retain 36/36 correct answers and leave mean margins of +12.59 and +14.16.

The L18–24 mask retains 74–76% of full steering margin gain. The top 84 heads retain 75–78%, exceeding all three layer-matched random allocations in all three mean margins. The frozen L15 edit produces the expected signs in the downstream query on 12/12 trials per direction. Of its 17 correct redirects, 1 survives downstream plane subtraction and 13 survive matched residual subtraction.

The native component split is less uniform across directions. On diagonals, adding the in-plane component gains 17.00 logits and yields 7/12 hits. Adding the full complement gains 6.50 logits and yields 0/12 hits. On horizontal moves, the complement gains 15.08 logits and yields 6/12 hits, exceeding the in-plane gain of 8.92 logits and 3/12 hits. The fixed receiver and ordinary subtraction results establish a role for the frozen plane under this domain change. Its relative importance depends on the direction and the query contrast.

[Modal run](https://modal.com/apps/cnwangyuhan/main/ap-JeuGRhNC90uEq6pc2V23vv) · [Metrics](metrics.json)

## Reproduction

Run from the repository root. The previous frozen query and L15 axis artifacts must be available under `output/binding_circuit`.

```bash
modal run -m experiments.visual_binding.transfer.household_spatial_transfer
python -m experiments.visual_binding.transfer.analyze_household_spatial_transfer
```

The run directory `output/binding_circuit/household-spatial-transfer` holds the Blender source scene, rendered inputs and projected masks, full query and logit measurements, and the demonstration frame.
