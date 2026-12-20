# Angular control with two frozen directions

Qwen2-VL-7B-Instruct, revision eed13092ef92e448dd6875b2a00151bd3f7db0ac. Seeds 2026121602 (balanced layouts) and 2026121603 (steering). The balanced inputs and steering tests use different scene distributions.

## Shared response

For each direction, rotate its pre-mRoPE blocks into the final prompt frame. Apply each block to the corresponding group of centered, rotated keys. Sum squared responses over patches and heads after averaging over 512 layouts, then divide by the sum of the per-layout squared responses averaged over layouts. For an SVD band, pool the numerator and denominator over unit directions. Random ranges use 32 Gaussian draws preserving every head norm. The maps average signed responses across heads for visualization only. Both balanced blocks give correlations above .99 between corresponding mean maps. This measures a stable component under layout changes with fixed objects and background. It does not establish causal mediation.

![Field responses](fields.png)

## Interventions

Fit on grid groups 0–23. For each signed cardinal move, average the sign-corrected L21 final-token residual difference or the sign-corrected gradient of the destination-minus-center late visual score contrast. Normalize each mean direction. Only cardinal labels enter fitting and calibration. A diagonal distractor is present in the grid. Groups 24–35 select the method and scale by six-color wins and then margin against the best alternative. Both methods won 15/24 at norm 48. Gradient won the margin tie-break. Test inputs use the same frozen pair, adding one vector to the final prompt token after L21. No test mask, answer, donor or gradient enters the write. Multi-layer Q uses the archived coordinate axes, with scale 2 on the grid. Diagonal grid edits are signed sums. The random control uses a seeded residual pair matched to each single-write norm.

For angular tests the grid lines are removed. Three objects of nominal radius 21 pixels share an orbital radius of 164 pixels. Coordinates are rounded to pixels. The center prompt stays fixed. Both methods use signed cosine and sine coefficients for the quadrant, normalizing the resulting edit to a fixed norm within each method (48 for L21, twice RMS axis length for Q). Six-color top-1 is evaluated against the label at each commanded physical angle. Grid and angular tests reuse assignments. Separate sets of 24 groups cover all quadrants. The 17 commands in each sweep are repeated measures. No images repeat within a given task across splits.

![Angular response](angles.png)

## Full forward results

| Task | Multi-layer Q | One L21 write | All three Q | All three L21 |
|---|---:|---:|---:|---:|
| Grid | 124/144 | 119/144 | 32/48 | 25/48 |
| 30° spacing | 88/144 | 85/144 | 6/48 | 6/48 |
| 20° spacing | 73/144 | 74/144 | 4/48 | 1/48 |

All native questions were correct. Both zero edits reproduce all six logits exactly at matched batch size. Random L21 edits hit zero requested targets. Crossover measures the low-minus-high color margin at the low command minus the same margin at the high command. Middle peak measures the middle color relative to the average endpoint logit at the middle command minus its average relative advantage at the two endpoint commands. Intervals resample whole scene groups 5,000 times. Oracle coverage allows a different command for each target after seeing the sweep. It is an upper bound for this sampled command set. A follow-up remapping (5°, 40°, 85°) was chosen after inspecting the first 24 groups. Only the second set evaluates it out of sample.

The primary files are full.json and full{36,60}_gap*.json, collected on H100 with full decoder replay. The A100 prefix replay pilot (behavior.json, gap*.json) used a single-row reference, with maximum zero-edit deviation 1.625 logits on Q. The first grid set gave 23/24 single-write diagonals in the pilot and 21/24 in full replay. GPU and batching both changed. The two passes reuse the same first 24 groups.

## Reproduction from the repository root

Use the project environment, Modal model cache and original axes and SVD basis specified by the SHA-256 checks in the analysis. The first three commands launch GPU work. The plotter uses the local data-visualization skill.

```sh
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/key_fields/shared_key_fields.py::channels
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/addressing/angular_control.py::main
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/addressing/angular_control.py::check
.venv/bin/python -m experiments.visual_binding.addressing.analyze_angular_control
```
