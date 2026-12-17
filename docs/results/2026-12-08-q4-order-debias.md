# Q4: image signal under the option-order prior (exploratory, CPU only)

Date: 2026-12-08. Status: exploratory and post hoc, on train and dev logits that were already scored. It is not a
gate, it changes no frozen selection or floor, and test_iid and test_shift remain sealed and unscored.
Companion to `docs/results/2026-12-08-q4-behavior-phase0.md`. Code: `experiments/affordance/debias.py` (tests in
`experiments/affordance/tests/test_debias.py`; not yet committed). Output:
`runs/q4_affordance/debias/debias_report.{json,md}` (local, untracked).

> Historical analysis. The [updated design](../experiments/2026-12-07-q4-affordance.md) and [Phase 0c calibration](2026-12-09-q4-phase0c-dev.md) document what followed.

## Question

In phase 0 and 0b, Qwen2-VL-7B answered horizontal (left/right) questions predominantly with the first-listed
option, for example 92.9% and 97.1% on the two half probes. Reach answers showed question-specific answer and
order effects: P0 answered Yes on all 840 negative-reach trials in both orders, and P1 positive template B mostly chose the
second-listed option (Yes on 6/210 trials with Yes listed first and on 208/210 with No listed first). Is there image-dependent signal in the answer logits beyond these
priors? If so, does it follow the quantity each question asks about?

## Method

- Score per prompt: \(s = \log p(c_0) - \log p(c_1)\), using the two-candidate normalized log-probabilities in fixed
  content order (yes/no, left/right, above/below), clipped at ±20.
- **Within-cell AUC.** Score versus truth, pooled over cells defined by template × listing order, with pair
  weights \(n_{+}n_{-}\) and midrank ties. A constant added to the analyzed (clipped) scores within a cell leaves it unchanged. This also holds for raw
  offsets that preserve the clipped ordering and ties. The
  *within-geometry* variant also conditions on the 15 geometry cells.
- **Order-averaged score.** Each image's scores from the forward and the reverse listing are averaged
  (PriDe-style). This cancels a first-listed bonus that is additive, equal in both orders and not interrupted by clipping. In the probe run both rows use the same question.
  In the judgment runs they come from templates A and B, which take opposite orders on each image, so the
  cancellation also assumes the order effect is additive and template independent. In the report, every image in the counterbalanced and probe runs was paired (`n_unpaired_images` = 0 for
  every run and judgment). That gives 420 images per judgment on train, 210 on dev, and 378, 210 and 420 for the
  button-half, base-half and vertical probes.
- **Out-of-fold debiased balanced accuracy.** The order-averaged score is thresholded at the class-balanced
  midpoint estimated from all other groups (leave one group out). No threshold fallback occurred (`n_threshold_fallback` = 0 everywhere).
- **Reach only.** Spearman correlation between the margin \(m\) and the label-free, cell-centered score, aligned
  so that positive means more "reachable" as \(m\) grows.
- **Position only.** On images where the button's image half differs from its side relative to the pivot
  (`half_disagrees`), the within-cell AUC of the left score is computed against the relative-side truth. On
  these images the image-half truth is its exact complement, and so is the pin's image half, so the two columns
  are one comparison. A value far from 0.5 shows the direction in which scores rank these images. It does not
  identify which object or cue produced the ranking.
- **Intervals.** 95% percentile intervals from 2,000 cluster-bootstrap draws over groups, resampled within each
  geometry cell (seed 20261208). Out-of-fold predictions are held fixed across draws, so those intervals ignore
  threshold uncertainty. Dev has two groups per geometry cell, so its intervals are coarse.

## Results

**Image-half probes** (train, no reach preamble, both orders per eligible image):

| Probe | Images | Raw bal. acc | Within-cell AUC | Order-avg AUC | OOF debiased bal. acc |
| --- | ---: | --- | --- | --- | --- |
| Dot half (left/right) | 378 | 0.565 [0.536, 0.596] | 0.805 [0.707, 0.890] | 0.817 [0.713, 0.903] | 0.717 [0.621, 0.808] |
| Dark-circle half (left/right) | 210 | 0.529 [0.507, 0.553] | 0.900 [0.858, 0.942] | 0.950 [0.915, 0.982] | 0.895 [0.847, 0.943] |
| Dot above/below dark circle | 420 | 0.965 [0.949, 0.981] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.998 [0.993, 1.000] |

**Pin-relative position question**:

| Run | Within-cell AUC | Order-avg AUC | OOF debiased bal. acc | Disagreement images: AUC vs relative side | AUC vs image half |
| --- | --- | --- | --- | --- | --- |
| v1 train (P0, forward) | 0.447 [0.348, 0.538] | — | — | 0.147 [0.057, 0.246] | 0.853 [0.754, 0.943] |
| v1 dev (P0, forward) | 0.548 [0.395, 0.695] | — | — | 0.120 [0.034, 0.225] | 0.880 [0.775, 0.966] |
| P0 train (counterbalanced) | 0.427 [0.354, 0.496] | 0.405 [0.307, 0.505] | 0.431 [0.352, 0.510] | 0.178 [0.085, 0.274] | 0.822 [0.726, 0.915] |
| P1 train (counterbalanced) | 0.725 [0.667, 0.786] | 0.804 [0.739, 0.867] | 0.707 [0.642, 0.776] | 0.523 [0.407, 0.642] | 0.477 [0.358, 0.593] |
| P1 dev (counterbalanced) | 0.748 [0.671, 0.820] | 0.677 [0.575, 0.777] | 0.580 [0.487, 0.671] | 0.528 [0.375, 0.679] | 0.472 [0.321, 0.625] |

The disagreement subset has 360 rows on train (180 images × 2 templates) and 180 rows on dev.

**Reach** (aligned so that 0.5 is chance and positive Spearman means the expected direction):

| Run | Question | Within-cell AUC | Within-geometry AUC | Order-avg AUC | OOF debiased bal. acc | Spearman(m) |
| --- | --- | --- | --- | --- | --- | --- |
| v1 train | positive | 0.570 [0.505, 0.631] | 0.529 [0.479, 0.583] | — | — | 0.162 [0.044, 0.268] |
| v1 train | negative | 0.560 [0.494, 0.623] | 0.539 [0.488, 0.594] | — | — | 0.120 [0.008, 0.231] |
| v1 dev | positive | 0.556 [0.491, 0.622] | 0.582 [0.525, 0.667] | — | — | 0.096 [-0.045, 0.231] |
| v1 dev | negative | 0.594 [0.511, 0.669] | 0.526 [0.488, 0.592] | — | — | 0.190 [0.023, 0.348] |
| P0 train | positive | 0.569 [0.512, 0.624] | 0.534 [0.476, 0.604] | 0.601 [0.534, 0.669] | 0.575 [0.518, 0.627] | 0.162 [0.057, 0.251] |
| P0 train | negative | 0.564 [0.494, 0.630] | 0.548 [0.490, 0.621] | 0.560 [0.464, 0.652] | 0.542 [0.461, 0.617] | 0.095 [-0.030, 0.214] |
| P1 train | positive | 0.574 [0.513, 0.635] | 0.565 [0.521, 0.621] | 0.578 [0.506, 0.652] | 0.560 [0.506, 0.616] | 0.165 [0.065, 0.270] |
| P1 train | negative | 0.504 [0.457, 0.553] | 0.508 [0.438, 0.568] | 0.530 [0.467, 0.591] | 0.530 [0.480, 0.577] | 0.087 [0.002, 0.171] |
| P1 dev | positive | 0.500 [0.434, 0.568] | 0.544 [0.514, 0.608] | 0.503 [0.437, 0.564] | 0.480 [0.445, 0.516] | 0.028 [-0.093, 0.158] |
| P1 dev | negative | 0.541 [0.483, 0.598] | 0.520 [0.455, 0.578] | 0.552 [0.467, 0.634] | 0.513 [0.446, 0.581] | 0.070 [-0.033, 0.163] |

## Interpretation

1. **Image half was decodable from the logits on the eligible train probes.** Raw balanced accuracy was
   0.53-0.57, while the within-cell and order-averaged AUCs were 0.80-0.95. Leave-one-group-out debiased
   balanced accuracy was 0.72 for the dot and 0.90 for the dark circle. That estimate changes both the score
   (averaging) and the decision rule (a learned threshold), so the gain over raw accuracy is not attributed to
   order removal alone. These are train results with no held-out-split probe result yet. They fit the earlier
   observation that departures from the first-listed option were nearly always correct. The vertical probe is near ceiling under every measure, but it
   can be solved from the dot's absolute height, as noted in the phase 0 note.
2. **On disagreement images, P0 scores rank in the image-half direction.** P0 (v1 wording) scores rank these
   images in the image-half direction, which is the inverse of the asked pin-relative side: AUC vs image half is
   0.82-0.88 in three runs. The cue behind this ranking is unresolved, because the pin's image half gives the
   same label there. The full-sample P0 within-cell AUCs are reported separately: 0.447 (v1 train), 0.548
   (v1 dev) and 0.427 (counterbalanced train). Only the last interval lies wholly below 0.5. The full sample also
   contains agreement images and cross-subset pairs, so the disagreement result alone does not fix its direction.
   Under P1 the disagreement-image within-cell AUC is near 0.5 on both splits (0.523, 0.528). Separately, the
   P1 full-sample within-cell AUC is 0.725 (train) and 0.748 (dev), and the order-averaged AUC is 0.804 and
   0.677. No run shows pin-relative ranking on disagreement images.
3. **Reach associations are small and inconsistent across metrics and splits.** Train AUCs range from 0.50 to
   0.60, and train Spearman correlations with margin range from 0.09 to 0.17. Some train intervals exclude
   chance, but train was used to select P1. On dev, the frozen P1 winner gives AUC 0.50-0.55 and Spearman
   0.03-0.07. Every interval includes chance except the positive-question within-geometry AUC, 0.544
   [0.514, 0.608]. On v1 dev the picture is mixed: some intervals exclude chance narrowly and others include it.
   Within-geometry AUCs are often lower than within-cell AUCs on train. The two metrics count different pairs:
   the \(m_0=\pm24\) cells contain only one reach class, so they drop out of the within-geometry AUC. The drop
   therefore does not isolate a between-geometry effect.
4. Image half was decodable on the eligible train probes. Reach associations were small and inconsistent.
   The frozen reach decision is left to the specified test gate.

## Limitations

- The analysis is post hoc and exploratory, with many statistics computed on the same rows. No correction for
  multiplicity was applied, and train results are selection-optimistic for P1.
- In the judgment runs, order averaging relies on an additive, template-independent order effect. The
  within-cell AUC does not rely on it.
- Out-of-fold intervals ignore threshold refitting. Dev intervals rest on two groups per geometry cell.
- A logit-level AUC shows that information reaches the output distribution. It does not show that the model uses
  it to answer, and it says nothing about internal representations.
- The half probes ask about image halves only. They do not test a relation between the objects.

## Consequences

Under the currently frozen design, the test gates require lower bounds above the dev floors for reach
balanced accuracy and both family slopes, with positive aligned point slopes for every template. Confirmatory
phase 2 reach eligibility depends on the test_iid reach gate. The following amendment was approved on 2026-12-08 after these results. It is pending incorporation into the design (with exact estimands,
thresholds, calibration and switch criterion), dual review and a strong-model audit before any GPU run. It is
not yet the operative design:
- The behavioral gate uses order-averaged, debiased metrics. Tests stay sealed.
- Phase 1 reads image-half/position as a positive control and reach as the main question.
- Phase 1 adds blank-image, mirror-flip and shuffled-label controls.
- If reach is weak internally, phase 2 intervenes on position, and reach becomes exploratory.

These results motivate using image half as a candidate positive control. The pin-relative relation is not
supported behaviorally.

## Reproduction

```
python -m pytest experiments/affordance/tests/test_debias.py -q
python -m experiments.affordance.debias report --run P0_train=runs/q4_affordance/pilot0b/S0/P0 --run P1_train=runs/q4_affordance/pilot0b/S0/P1 --run probes_train=runs/q4_affordance/pilot0b/S0/probes --run P1_dev=runs/q4_affordance/winner_P1_S0_dev --run v1_dev=runs/q4_affordance/behavior_dev --run v1_train=runs/q4_affordance/behavior_train --output runs/q4_affordance/debias --n-boot 2000
```
