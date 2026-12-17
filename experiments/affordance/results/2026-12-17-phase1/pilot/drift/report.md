# Do the same equal-margin errors recur after changing the training scenes?

Changing the button's bearing, rotating the arm or reflecting the scene preserves the true reach margin. We asked whether two readouts trained on disjoint sets of 60 scenes move their predictions in the same direction on the same edited image. This [post hoc diagnostic](../../../../phase1/pilot-drift-scope.md) uses predictions already recorded for the [training-composition check](../../../../phase1/halves-scope.md).

**Some large drifts recur in both single-block fits on the same scenes.** Across the six pooled comparisons, the original-only and added-only fits agreed in sign on 61.7% to 72.5% of rows. Among rows with large drift in the full fit, both single-block fits also showed large drift with the same sign in 36.5% to 53.5% of cases. The remaining rows can differ in magnitude, sign or both. The observed agreement and disagreement do not establish what caused those errors or how a model trained on more scenes would behave.

## How often did the drift recur?

All predictions use the same image-mean site at block 6 and the original direction-specific penalties. The two 60-group training blocks were generated separately. The full fit uses their union. Diagnostic sets A and B have 60 new groups each. Each row below concerns one direction and one control. In the pooled data, arc and rotation each have 120 reference comparisons. Mirror has 240 target endpoint comparisons from the same 120 groups. Endpoints within a group share a scene.

Clip the level predictions to ±64 px. For arc or rotation, subtract the unedited reference prediction. For mirror, subtract the original prediction at the same endpoint. In each scope, the active reference is the smaller median absolute predicted response to the two active edit families. A row is called large when its absolute drift reaches or exceeds the reference for that fit. Recurrence requires both halves to reach their own references with the full fit's sign on a large full-fit row.

| Transfer | Control | Full q95 / active reference | Same sign, original and added | Both large with matching sign | Recurring / large full-fit rows | Mixed-pair mean recurrence |
|---|---|---:|---:|---:|---:|---:|
| Radial → arm | Arc | 1.607 | 87/120 | 23/120 | 18/41 | 0.415 |
| | Rotation | 2.481 | 74/120 | 30/120 | 19/52 | 0.478 |
| | Mirror | 2.274 | 157/240 | 56/240 | 48/93 | 0.516 |
| Arm → radial | Arc | 1.930 | 82/120 | 17/120 | 15/41 | 0.399 |
| | Rotation | 2.303 | 80/120 | 29/120 | 23/43 | 0.421 |
| | Mirror | 2.319 | 161/240 | 52/240 | 40/79 | 0.480 |

The last column averages the same conditional fraction over 32 balanced complementary partitions (seed 2026121715). Each mixed half uses 30 original and 30 added groups. No zero-drift ties occurred in the 594 pair comparisons. Full-fit mirror counts here are endpoint counts. A group with two large mirror drifts contributes twice. A group-maximum summary would count that group once.

For each direction, control and data scope (A, B or pooled), **zero of 66 half fits** had an absolute drift q95 strictly below its own active reference. The 120-group fit also stayed above its own reference in every scope. Those fresh ratios are descriptive. They do not set new tolerances or replace the old-dev comparison.

### How stable is the comparison across A and B?

| Transfer | Control | Original/added recurrence in A | In B | Mixed mean in A | In B |
|---|---|---:|---:|---:|---:|
| Radial → arm | Arc | 7/19 | 12/23 | 0.378 | 0.463 |
| | Rotation | 9/27 | 11/27 | 0.450 | 0.477 |
| | Mirror | 23/47 | 22/44 | 0.505 | 0.548 |
| Arm → radial | Arc | 8/21 | 7/20 | 0.344 | 0.447 |
| | Rotation | 12/20 | 9/22 | 0.461 | 0.433 |
| | Mirror | 22/34 | 17/43 | 0.587 | 0.385 |

In arm → radial mirror comparisons the original/added recurrence changes from 22 of 34 in A to 17 of 43 in B. Read each denominator within its scope. For example, the two blocks give 34 and 43 large mirror rows, while the pooled analysis gives 79. The pooled reference is recomputed from all 120 groups. Adding counts from blocks that use their own medians would give the wrong pooled result.

## What survives averaging over complementary forecasts?

For two signed drifts $a$ and $b$ on matching rows define $H=E[(a^2+b^2)/2]$, $C=E[((a+b)/2)^2]$ and $D=E[((a-b)/2)^2]$. Here $E$ denotes a row average. The identities $H=C+D$ and $E[ab]=C-D$ give a check on arithmetic. Agreement is the uncentered ratio $E[ab]/H$. It can reflect a shared offset or shared scene features. The table uses px² for the first four columns of values. The final column is a mean of pairwise ratios.

| Transfer | Control | H | C | D | Mean product | Agreement | Mixed mean agreement |
|---|---|---:|---:|---:|---:|---:|---:|
| Radial → arm | Arc | 98.36 | 80.54 | 17.81 | 62.73 | 0.638 | 0.548 |
| | Rotation | 242.21 | 168.37 | 73.84 | 94.53 | 0.390 | 0.482 |
| | Mirror | 154.65 | 119.90 | 34.75 | 85.14 | 0.551 | 0.490 |
| Arm → radial | Arc | 95.28 | 72.51 | 22.77 | 49.74 | 0.522 | 0.490 |
| | Rotation | 190.94 | 135.36 | 55.58 | 79.78 | 0.418 | 0.292 |
| | Mirror | 149.84 | 108.36 | 41.48 | 66.88 | 0.446 | 0.354 |

The original/added mean product is positive for every pooled control, and the difference term is appreciable. The same predicted response can persist across fits while its size varies. These are identities for squared drift. They cannot identify a causal feature, isolate a noise variance or establish an irreducible error. We did not fit or promote an averaged predictor.

## Limits

The image-mean features, rendering procedure and evaluation scenes are shared. The site and penalties were selected using the original training block and old dev. The full fit shares training data with each half. The 32 partitions overlap and give no independent sample of learning curves. Thresholding by full-fit drift further conditions the comparison. No inferential bound or decision follows from the sign frequencies.

Both official layouts remain closed under the [existing project rules](../../../../phase1/pilot-scope.md). This post hoc diagnostic has no role in that decision and gives no priority or authorization to any future experiment. No additional model, fit, threshold, experimental group or GPU allocation was used here.

### Record

The [school CPU analysis](../../../../phase1/pilot_drift.py) used the sealed composition predictions. An independent reconstruction from the archived predictions verified the reference medians, drift summaries and all pair records. The [metadata](../../metrics.json) preserve the source and output hashes. See [all 18 summaries](scopes.csv) and [all 594 paired comparisons](pairs.csv) for exact denominators. The [repository check](../../../../verify_phase1.py) checks these exports without access to activation shards or individual model weights.
