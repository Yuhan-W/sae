# Causal comparison of natural and operator-derived query bases

Five four-dimensional query subspaces are compared using one physical response calibration, matched intervention budgets and a common set of receivers. In this experiment, motion and referent bases steer visual selection substantially more effectively than the smooth and gain bases. The smooth basis has strong pooled geometric coverage but weak control with the tested commands. These results concern this particular method of orienting and writing the subspaces.

## Results

![Single L21 residual addition](single-write.png)

![Direct visual score intervention](query-write.png)

Each method selects its gain using only the 24 cardinal calibration scenes, maximizing requested color top-1 and then mean target-minus-best-alternative logit margin. The following results use the selected gains with no further tuning.

| Basis | L21 norm | Cardinal /96 | Corners /192 | Angle /144 | Q norm | Cardinal /96 | Corners /192 | Angle /144 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Motion | 80 | 32 | 58 | 60 | 300 | 73 | 101 | 86 |
| Referent | 48 | 64 | 117 | 36 | 300 | 69 | 119 | 49 |
| Smooth | 120 | 3 | 7 | 2 | 600 | 6 | 5 | 5 |
| Gain | 120 | 6 | 49 | 10 | 600 | 12 | 35 | 16 |
| Random | 120 | 0 | 0 | 0 | 600 | 0 | 0 | 0 |

All ordinary center questions were correct (24 cardinal, 48 corner and 48 angular scenes). Candidate ties use the stored candidate order. Strict wins and scene-cluster bootstrap intervals are included in [summary.json](summary.json). All four corner commands succeed on 3/48 scenes for the selected referent residual command and 0/48 for every other selected method. The motion residual command succeeds on all three angular commands on 4/48 scenes.

At residual norm 80, motion, referent, smooth, gain and random yield 58, 125, 0, 41 and 0 out of 192 corner commands. The mean norms of realized centered visual score changes are 430, 587, 294, 582 and 172. With the selected smooth residual norm of 120, the mean realized field norm is 411 and the centered score-field cosine with its intended query command is .618. The selected motion norm of 80 produces a comparable field norm of 430, with a cosine of .923. This is a comparison of aggregate realized response magnitude, not exact field-norm matching per trial. Smooth also performs poorly under direct visual score intervention, so failure of residual transport alone cannot account for its weak control here.

## Basis construction and orientation

Use the archived matched-geometry collection, including the original eight fit trajectories for motion and the 96 fixed-image switch scenes for referent. The operator moments come from the same eight fit trajectories. Each operator basis starts with four group-local directions, normalized in the fit score metric. As in the original smooth-key analysis, reduce the 192 directions to four global directions using SVD of their mean response maps. Gain uses the leading gain eigenvectors. Random uses a seeded random orthogonal frame in whitened coordinates and the same pooling procedure. This is a random local-frame control that has undergone mean-field pooling and physical calibration.

Restrict all five bases to L22–27 and orthonormalize in raw stacked coordinates after restriction. Use the axial samples of the other 16 archived moving-object trajectories to fit a four-by-four linear map from pooled object responses to standardized physical features (x, y, x², y²). Both response and target variation are centered per trajectory or axis panel. This calibration receives object locations and masks for all methods. The resulting axial fit scores are:

| Basis | x | y | x² | y² |
|---|---:|---:|---:|---:|
| Motion | .980 | .979 | .940 | .929 |
| Referent | .977 | .973 | .940 | .848 |
| Smooth | .977 | .987 | .887 | .931 |
| Gain | .533 | .775 | .314 | .473 |
| Random | .691 | .776 | .398 | .503 |

These are fitted donor-axis scores. Basis discovery for motion and the operator frames sees off-axis samples in the archived trajectories. The experiment withholds diagonal **answer supervision** in the gain selection and uses only axial object responses for orientation. It is not a strict cardinal-only basis-discovery experiment. Operator-derived query vectors share a direction across seven heads of each KV group, while natural bases retain head-specific differences.

Use the common feature difference between the source and destination to combine the four calibrated directions. Coordinates are physical pixel offsets divided by 28, with feature scaling inherited from the 9-by-9 movement lattice. Test corners and angular targets extend beyond portions of the original [-4,4] patch support. No target image mask, test gradient, or donor activation is used to generate the command.

## Intervention and verification

Direct intervention adds the score field of the specified query change to native visual logits at the final prompt token in L22–27. It uses the existing visual score replay protocol with live text scores. The earlier visual rows are clamped to the native zero-edit field, which precedes any nonzero edit. The budget is the norm of the raw query edit over those six layers (150, 300, 450 or 600).

For L21, undo final-prompt rotary transformation on the calibrated query directions. Use the transpose of the L22 query projection with input RMSNorm gain to construct four residual directions. Form the command before normalization and scale to residual norm 24, 48, 80 or 120. Add once to the last prompt token at the output of zero-based block 21. Subsequent computation is live. Observe actual L22–27 query changes and their centered visual score responses without further edits. The stored observation columns are raw Q change norm, centered field norm, raw Q cosine to the prescribed query and centered field cosine. The direct score arm records centered field norm alone.

The 24 cardinal assignment IDs are 1200–1223. Corner and angular test layouts use IDs 1224–1271, with the existing scene generators. The corner panel puts four competitors around the center and the angular panel places three equally distant targets with 20-degree separation. Test layouts share assignment IDs. Five methods, four gains and two sites give 17,280 nonzero commands in total. Every batch includes a zero-edit copy and asserts exact agreement with the prepared baseline logits. The bootstrap resamples complete scenes, conditional on the archived fits and selected gains.

Smooth, gain and random reach the upper tested norm on the cardinal calibration set in both arms. Their full attainable control capacity is unresolved. The current comparison uses one shared orientation rule, one fixed residual pullback, one random frame and one gain range. In particular, no inference about the necessity of these bases, or whether different command construction or head-specific operator directions can improve their effectiveness, follows from these runs.

## Reproduction

The checkpoint is Qwen2-VL-7B-Instruct, revision eed13092ef92e448dd6875b2a00151bd3f7db0ac. GPU jobs use H100 and inherit the pinned model and dependency environment. See the per-shard JSON for environment details, raw candidate logits and query observations. The source direction arrays and calibration diagnostics are in [directions.npz](directions.npz) and [construction.json](construction.json).

From the repository root:

```sh
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/spectral/basis_intervention.py::main
PYTHONPATH=. .venv/bin/python -m experiments.visual_binding.spectral.plot_basis_intervention
```

The Modal run completed all ten shards. A local summary serialization error after the last shard was saved was corrected and analysis was recomputed from those unchanged shards. [Run record](https://modal.com/apps/cnwangyuhan/main/ap-SI0i7BUY2H02K7APuCK7Yw).
