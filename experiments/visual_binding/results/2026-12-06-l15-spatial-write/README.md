# Two-coordinate L15 write for visual binding

Can a two-coordinate edit at the L15 referring word redirect an otherwise ordinary receiver? This study uses the same checkpoint and downstream axes as the [ordinary binding ablation](../2026-12-06-native-binding-ablation/README.md).

## Design

Fit two least-squares directions on 24 groups. Each group has the same prompt, queried shape and object properties across five images. The queried object visits the center and four unit cardinal positions. Three distractors stay fixed near the corners. Fit on within-group centered coordinates and referring-token residuals. Use eight independent receiver groups with horizontal and vertical destinations to select one scale from 0.5, 1, 2 and 4 by candidate top-1, breaking ties by mean destination-minus-origin margin. This stage does not use diagonal targets. Use 24 further groups for the joint assessment, with all four signs balanced and three destinations on each scene.

In each receiver, ask the same center-object question for every edit. Add the scaled linear combination of the two fitted directions to the referring-word residual at the output of L15. The later layers run normally for the main write and positive control. The rank-one control uses the leading singular component and matches the write norm separately for each displacement. For the full L15 control, use a donor image that places the same queried shape at the intended destination. The donor palette excludes both the receiver origin and destination colors. Copy only the referring-word residual into the original receiver. The comparison tests whether that L15 site can drive the target behavior under a natural donor transplant.

For the downstream tests, first measure the query difference from the ordinary center forward to the planar L15 write. During a second run under the same L15 write, subtract its projected part from the live final-token visual query in L17–27. The matched control subtracts a norm-matched vector from the observed difference in each layer's local orthogonal complement. Use the same frozen downstream plane as the ordinary ablation, restricted to L17–27 when constructing the edits. Report geometric readouts in the original L16–27 plane. Scene bootstrap intervals preserve all three correlated directions.

## Results

All 72 ordinary receiver trials read the center color. Calibration selected scale 4, the highest tested scale, with 6/16 cardinal hits. The lower scales had no cardinal hits. The held-out edit gave encouraging directional control and incomplete retargeting.

| Intervention | Horizontal | Vertical | Held-out diagonal | Mean destination − origin margin (H / V / D) |
|---|---:|---:|---:|---:|
| Ordinary center prompt | 0/24 | 0/24 | 0/24 | −8.65 / −9.21 / −9.77 |
| Two-coordinate L15 write | 3/24 | 9/24 | 15/24 | −3.09 / +0.25 / +1.98 |
| Norm-matched rank-one L15 write | 0/24 | 6/24 | 4/24 | −6.33 / −0.23 / −1.54 |
| Full L15 donor transplant | 19/24 | 14/24 | 23/24 | +2.07 / +1.14 / +3.97 |
| Two-coordinate write, subtract downstream plane | 0/24 | 2/24 | 2/24 | −4.78 / −4.39 / −3.53 |
| Two-coordinate write, subtract downstream matched residual | 2/24 | 8/24 | 14/24 | −3.15 / −0.34 / +1.51 |

The main planar write shifts the corresponding signed downstream Q coordinate in all 24 scenes per cardinal direction and both signed coordinates in all 24 diagonal scenes. The mean coordinate along the intended axis is 0.60 for horizontal and 0.75 for vertical. The diagonal gives 0.54 and 0.72 on the two signed coordinates. Compared with rank one, the largest gain in target wins is on the diagonal. Destinations remain the top answer in 4/27 initially successful planar writes after subtracting the downstream plane, and in 23/27 after the matched residual subtraction. The matched subtraction also yields one new destination win.

These outcomes show that a fitted two-coordinate intervention at L15 can drive the late spatial query plane and change binding in some held-out scenes. Horizontal retargeting remains particularly weak even though the full L15 donor can drive it. The highest tested scale was chosen on held-out cardinal calibration, so the dose required here is an intervention parameter. A native two-dimensional L15 state, or precise two-coordinate control across directions, remains open. The easier diagonal targets and synthetic layouts also constrain what can be inferred about joint coordinate control.

[Completed GPU run](https://modal.com/apps/cnwangyuhan/main/ap-f0L8o0KXxn4SPkHUqbQTWU) · [Metrics](metrics.json)

## Reproduction

Use the saved original downstream spatial axes and reference. Run from the repository root.

```bash
modal run -m experiments.visual_binding.steering.l15_spatial_write
python -m experiments.visual_binding.steering.analyze_l15_spatial_write \
  output/binding_circuit/l15-spatial-write.json.gz \
  experiments/visual_binding/results/2026-12-06-l15-spatial-write/metrics.json
```
