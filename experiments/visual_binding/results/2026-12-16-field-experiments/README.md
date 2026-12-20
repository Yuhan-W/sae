# Which spatial edits transfer across layouts?

A frozen query edit is reusable across scenes even when the score pattern it produces depends strongly on the locations of the objects. A separate scan of the frozen L21 plane shows a large difference between choosing a direction and selecting a distance.

## Score interventions

For each head, let the columns of K be rotated visual keys and let F be the patch-centered transpose of K divided by √128. For a fixed rotated query edit u, the centered score change is F u. The shared part uses the mean F over 512 independently collected balanced images. The remainder uses the receiver F minus that mean. This definition gives exact addition in score space. It does not imply semantic separation or additive logit effects.

The first 24 groups gave 62/72 grid hits for both full and centered edits. Shared alone gave 1/72, residual alone 56/72 and shared plus a patch permutation of the residual 10/72. The paired margin gain from adding shared to residual averaged 1.17 logits [0.66, 1.68] on grids and 0.14 [−0.11, 0.42] at 20° spacing. Margin is target minus strongest alternative among six colors. Every arm replays absolute visual scores from the center prompt plus its own increment on the final prompt token in L16–27. Text logits and values remain live.

The follow-up matched the shared field to the receiver's centered edit norm over all heads and patches, giving 28/72 grid hits, versus 62/72 for the centered edit and 58/72 for residual alone. Estimating a common field within the grid generator, averaging over quadrants, gave 3/72. The mean field depends on the image distribution. The balanced set used small objects and a plain background. The grid uses larger objects and grid lines.

![Field and query controls](effects.png)

A third block holds the donor's shape, palette and background fixed and mirrors only the positions through the image center. The same receiver command is projected onto the two donor key arrays. Both conditions replace the image-conditional distribution while retaining native visual mass per layer and head. The change applies to the receiver's values. A same-layout donor gave 60/72 grid hits and 33/72 angular hits, versus 0/72 for both opposite-layout conditions. Opposite-layout donors also move occupancy away from receiver targets, so this is a substantial layout mismatch. This does not isolate a particular object feature.

| Third block | Grid | 20° gap |
|---|---:|---:|
| Full field with reference text partition | 61/72 | 33/72 |
| Image profile only | 59/72 | 33/72 |
| Visual mass only | 0/72 | 0/72 |
| Shared profile only | 0/72 | 0/72 |
| Residual profile only | 58/72 | 35/72 |

For the first two blocks, profile and mass controls use the reference visual log partition with live text scores, allowing indirect mass drift. In the third block, for these field arms and the donor comparison, each visual row is offset by the live minus reference nonvisual log partition. This keeps the intended mass exact up to rounding and preserves the live conditional text distribution. The separate query budget arms use live text logits without this offset.

## Can keys predict useful query directions?

Coordinate fits use the 512 balanced images. The targets are horizontal and vertical linear ramps. The transpose applies the adjoint of the mean operator, the pseudoinverse inverts the mean operator, and ridge uses the mean channel Gram plus 0.1 times its mean diagonal per KV group. Directions are mapped back to pre-rotation query coordinates and repeated for the seven heads sharing each group. Directions use no native Q displacement labels. The follow-up contrast averages sign-aligned cardinal destination minus center visual keys over 24 training grids, using known object masks. This introduces location supervision and grid-specific training. No receiver mask enters the test edits. Scale calibration uses cardinal answer labels.

| Method | Expanded calibration norm | Grid at 150 | Grid tuned | Angular at 150 | Angular tuned |
|---|---:|---:|---:|---:|---:|
| Transpose | 475 | 0 | 29 | 1 | 21 |
| Pseudoinverse | 2400 | 0 | 24 | 0 | 12 |
| Ridge | 1050 | 0 | 38 | 0 | 25 |
| Key contrast | 300 | 35 | 59 | 19 | 32 |
| Original fitted Q | 150 reference | 62 | 62 | 34 | 34 |

All columns use 72 trials on groups 60–83. The first calibration over 50–475 reached the upper bound for all three ramp fits. The expanded 75–2400 grid still reaches its upper limit for the pseudoinverse. A high cosine with the average ramp is compatible with poor steering. Geometry in geometry.json uses stacked, head-preserving fields for field_cos and head means for xy_cos. Third-block results at both budgets are in paired_grid.json and paired_angle.json. At 300 the contrast won 59/72 and 36/72, compared with 54/72 and 30/72 for the original axes. At 150 it won 37/72 and 25/72 versus 60/72 and 33/72. One seeded random pair matched to the contrast per-head norms, then normalized per command, gave zero hits at both budgets. These score edits test multi-layer control. They do not establish a K-only single-site write.

## Frozen L21 plane

![Reachability](reach.png)

A single final-token residual addition after L21 uses 48 times the frozen linear combination with coefficients from −1.75 to 1.75 at steps of 0.25. The 225 points include the origin. A region is reachable if any sampled point selects the requested color. This post hoc upper bound within the sampled grid differs from predicting a command on a new image. Headings count scenes, cells count wins at fixed commands after layout alignment. Raw logits are in raster order with horizontal coordinate changing fastest. The five layouts share the same 24 assignments, balanced over four orientations. Native answers were correct on all 480 questions. Selecting a color absent from the scene is counted as failure.

The three collinear objects are 60, 120 and 180 px from the center. Full-plane reach is 5, 13 and 24 of 24. The finer on-ray check at steps of 1/32 through 1.75 reaches 1, 9 and 19. The closest object won only at 0.625 in group 22. No group reached all three on that ray. The dense file includes seven extra points beyond the comparison range. For the paired hull test the center is at (0, 0), the target at (96, 0), and flanks at (165, ±96) or (50, ±96), before rotation. Moving the flanks changes target reach from 11 to 21 of 24 and the mean best margin by 3.50 logits [2.47, 4.60]. This tests physical layout, not convexity in a projected key space.

## Provenance and checks

Qwen2-VL-7B-Instruct, seed 2026121604. Each GPU file records the checkpoint, candidate order and environment. Inputs follow scene() and the earlier frozen L21 and Q fits. Groups 0–23 are primary tests, 24–35 initial calibration, 24–47 subsequent contrast fit and field donors, 48–59 expanded calibration, 60–83 follow-up and 84–107 new paired checks. All grid and angular renderings within each family had distinct pixel hashes across the 108 assignments. Later designs followed inspection of earlier results. Intervals resample scene groups 5,000 times. The summary reports candidate-order top-1 and strict wins excluding ties. Grid H/V/diagonal and angular 25°/45°/65° are paired within group. In the fixed-norm ray score arms all three commands coincide, so those counts only identify which object wins. Use the single-write scan to test radial control.

Zero-edit candidate logits matched native baselines in every replay batch. Sixteen scan points per image were checked against complete decoder runs with exact equality. The fine ray scan also reproduced the eight shared coarse points exactly. These are synthetic tests on one checkpoint.

Run from the repository root with the archived angular fit, native axes and balanced channel caches. The first five entries require the configured Modal environment. Analysis uses the project's local visualization theme.

```sh
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/addressing/field_experiments.py::scan
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/addressing/field_experiments.py::radial
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/addressing/field_experiments.py::fields
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/addressing/field_experiments.py::followup
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/addressing/field_experiments.py::paired
.venv/bin/python -m experiments.visual_binding.addressing.analyze_field_experiments
```
