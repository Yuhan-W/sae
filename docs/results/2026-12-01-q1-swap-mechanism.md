# Q1 swapped-site mechanism: results

> Code, data and design docs for this note are archived on branch `q1-selection-interchange`; Q1 has been handed over to Yuhan.

Date: 2026-12-01 (revised 2026-12-02 with full outcome counts and per-row cross-tabs). Branch: `q1-selection-interchange`.
Design: `docs/experiments/2026-12-01-q1-swap-mechanism.md`.
Code: `experiments/visual_binding/selection_swap_mechanism.py`, `experiments/visual_binding/q1v3_swap.sbatch`.
Run: Burst job 49741 (full). Output: `runs/q1_v3/swap` on Burst (`summary.json` and `groups/*.json`).
Smoke run: job 49419, 4 groups, layer 21, output `runs/q1_v3/swap_49419`.
Elapsed times are in the Slurm logs `q1v3-swap-<jobid>.out` on Burst.

## Question

In the Q1 interchange sweep, writing the donor's position-word residual into the receiver's final token at layer 21 moved the answer to the receiver's other shape in 89 of 120 rows.
This experiment asks why. The design named three readings:

- H0, disruption: overwriting the final token with any position-word state breaks the receiver's own side code, so the answer drifts to the other side regardless of which side the written state encodes. Its diagnostic is `swap_self`.
- H1, attention re-read: the swapped state changes what later attention at the final token reads.
- H2, direct readout: the swapped state is read at the final token by later MLPs and the residual path to the unembedding, without needing attention.

It also asks how much the swapped state projects onto u_F, the first singular direction of the donor-minus-receiver final-token edits, compared with the normal donor final-token edit.

## Setup

60 test groups, 2 templates each (120 rows per condition). Only templates where both receiver and donor baselines are correct count; all 120 rows passed, and no group file was skipped.
Directions u_F12, u_F18, u_F21 were fit on the 60 dev groups (one direction fit per layer on the same 60 dev groups).

Conditions at layer L (all edits replace the receiver's final-token residual h_r^F at L; h_r^P and h_d^P are the receiver's and donor's position-word residuals at L):

| Condition | Written state |
|---|---|
| `raw` | donor final-token state |
| `swap_donor` | donor position-word state h_d^P |
| `swap_self` | receiver's own position-word state h_r^P |
| `add_dP` | h_r^F + (h_d^P - h_r^P) |
| `swap_donor_par` | h_r^F + the u_F component of the swap edit (h_d^P - h_r^F) |
| `swap_donor_perp` | h_r^F + the swap edit minus its u_F component |
| `*_attnfreeze` | as above, with final-token attention outputs in layers > L clamped to the clean receiver run |
| `*_mlpfreeze` | as above, with final-token MLP outputs in layers > L clamped to the clean receiver run |

The swap edit splits exactly into the two other position-word edits: h_d^P - h_r^F = (h_r^P - h_r^F) + (h_d^P - h_r^P), that is, on every row the `swap_donor` edit equals the `swap_self` edit plus the `add_dP` edit, and their projections onto u_F add exactly on every row. This identity is not evidence by itself. The `add_dP` edit is the donor-minus-receiver position-word contrast; it differs in both the side asked about and the image.

Table units and columns:

- Selection margin: log p(transfer) - log p(original); selection shift: its change from the unedited baseline. Shifts are averaged within each group; the tables give the median over groups with a 95% group-bootstrap interval.
- Fraction of `swap_donor`: ratio of the condition's median shift to the same layer's `swap_donor` median shift.
- u_F coefficient ratio: the projection of the written change (h_new - h_r^F) onto the layer's u_F is averaged within each group; the ratio is the median of these group means divided by the same median for `raw`. This is a projection ratio, not a shift ratio. Because each condition takes its own median, these ratios need not add across conditions even though the per-row projections do.
- Outcomes over the 120 rows: original (receiver's left shape kept), transfer (receiver's right shape), content (the donor's right shape), other. Departures = transfer + content + other = 120 - original.

## Results

### Layer 21

| Condition | Median selection shift [95% CI] | Fraction of `swap_donor` | u_F21 coefficient ratio to `raw` | original | transfer | content | other | Departures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` | 21.37 [19.60, 22.18] | 1.53 | 1.00 | 0 | 113 | 7 | 0 | 120 |
| `swap_donor` | 14.00 [13.30, 15.49] | 1.00 | 0.79 | 25 | 89 | 2 | 4 | 95 |
| `swap_self` | 10.03 [9.26, 11.41] | 0.72 | 0.49 | 117 | 3 | 0 | 0 | 3 |
| `add_dP` | 2.92 [2.47, 3.39] | 0.21 | 0.30 | 120 | 0 | 0 | 0 | 0 |
| `swap_donor_par` | 12.63 [11.58, 13.48] | 0.90 | 0.79 | 63 | 57 | 0 | 0 | 57 |
| `swap_donor_perp` | 7.68 [6.40, 8.68] | 0.55 | 0.00 | 120 | 0 | 0 | 0 | 0 |
| `swap_donor_attnfreeze` | 5.99 [5.14, 7.28] | 0.43 | 0.79 | 120 | 0 | 0 | 0 | 0 |
| `swap_donor_mlpfreeze` | 4.77 [4.51, 5.22] | 0.34 | 0.79 | 120 | 0 | 0 | 0 | 0 |
| `raw_attnfreeze` | 2.99 [1.93, 3.84] | 0.21 | 1.00 | 118 | 0 | 2 | 0 | 2 |
| `raw_mlpfreeze` | 8.58 [8.03, 8.95] | 0.61 | 1.00 | 112 | 6 | 2 | 0 | 8 |

### Layer 18

| Condition | Median selection shift [95% CI] | Fraction of `swap_donor` | u_F18 coefficient ratio to `raw` | original | transfer | content | other | Departures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` | 17.14 [15.79, 18.14] | 1.14 | 1.00 | 19 | 101 | 0 | 0 | 101 |
| `swap_donor` | 15.00 [13.31, 15.78] | 1.00 | 0.78 | 22 | 94 | 0 | 4 | 98 |
| `swap_self` | 9.92 [8.78, 11.23] | 0.66 | 0.30 | 110 | 5 | 3 | 2 | 10 |
| `add_dP` | 5.51 [4.92, 6.40] | 0.37 | 0.47 | 120 | 0 | 0 | 0 | 0 |
| `swap_donor_par` | 9.96 [9.34, 11.00] | 0.66 | 0.78 | 88 | 32 | 0 | 0 | 32 |
| `swap_donor_perp` | 9.47 [8.30, 11.36] | 0.63 | 0.00 | 111 | 6 | 3 | 0 | 9 |
| `swap_donor_attnfreeze` | 4.92 [3.64, 5.87] | 0.33 | 0.78 | 120 | 0 | 0 | 0 | 0 |
| `swap_donor_mlpfreeze` | 3.08 [2.66, 3.49] | 0.21 | 0.78 | 120 | 0 | 0 | 0 | 0 |
| `raw_attnfreeze` | 0.50 [0.22, 0.70] | 0.03 | 1.00 | 120 | 0 | 0 | 0 | 0 |
| `raw_mlpfreeze` | 2.57 [2.28, 2.90] | 0.17 | 1.00 | 120 | 0 | 0 | 0 | 0 |

### Layer 12

| Condition | Median selection shift [95% CI] | Fraction of `swap_donor` | u_F12 coefficient ratio to `raw` | original | transfer | content | other | Departures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` | -0.13 [-0.18, -0.10] | -0.01 | 1.00 | 120 | 0 | 0 | 0 | 0 |
| `swap_donor` | 11.70 [9.85, 13.33] | 1.00 | 1.56 | 55 | 43 | 8 | 14 | 65 |
| `swap_self` | 9.09 [8.11, 10.09] | 0.78 | 0.10 | 116 | 4 | 0 | 0 | 4 |
| `add_dP` | 0.16 [0.07, 0.25] | 0.01 | 1.47 | 120 | 0 | 0 | 0 | 0 |
| `swap_donor_par` | -0.19 [-0.24, -0.16] | -0.02 | 1.56 | 120 | 0 | 0 | 0 | 0 |
| `swap_donor_perp` | 11.98 [9.98, 13.57] | 1.02 | 0.00 | 58 | 43 | 6 | 13 | 62 |
| `swap_donor_attnfreeze` | 4.58 [3.59, 5.55] | 0.39 | 1.56 | 119 | 0 | 1 | 0 | 1 |
| `swap_donor_mlpfreeze` | 1.16 [1.02, 1.34] | 0.10 | 1.56 | 120 | 0 | 0 | 0 | 0 |
| `raw_attnfreeze` | -0.17 [-0.21, -0.11] | -0.01 | 1.00 | 120 | 0 | 0 | 0 | 0 |
| `raw_mlpfreeze` | 0.06 [0.03, 0.08] | 0.01 | 1.00 | 120 | 0 | 0 | 0 | 0 |

At layer 12 neither the donor's final-token state (`raw`) nor the u_F12 component of the swap (`swap_donor_par`) changes the answer in any row; both give small negative median shifts (-0.13 [-0.18, -0.10] and -0.19 [-0.24, -0.16]). Adding along u_F12 therefore produced no observed answer changes, and the u_F12 coefficient ratios are reported but not interpreted.
At layer 12, `swap_donor` and `swap_donor_perp` also produce many content and other outcomes (22 and 19 of 120), unlike L18 and L21. Broad disruption of the readout at this depth is one possible explanation; these counts do not identify the cause, and this is separate from the H0 criterion.

### Per-row cross-tabs (from `groups/*.json`)

Rows with a transfer under `swap_donor`, under `swap_donor_par`, or under both:

| Layer | both | `swap_donor_par` only | `swap_donor` only |
|---|---:|---:|---:|
| L21 | 46 | 11 | 43 |
| L18 | 28 | 4 | 66 |
| L12 | 0 | 0 | 43 |

Per-row median of d_sel(`swap_donor`) - [d_sel(`swap_self`) + d_sel(`add_dP`)]: 0.95 at L21, -0.47 at L18, 3.10 at L12.

## Reading against the pre-registered rules

- H0 (disruption: `swap_self` moves at least 30/120 answers away from original): not met at any layer. `swap_self` departs from original in 3, 10 and 4 rows at L21, L18 and L12.
  It still produces a large median shift (10.03, 9.92 and 9.09), so a same-side position-word state written at the final token moves the selection margin substantially while changing few answers.
- H1 (attention freeze keeps under 1/3 of `swap_donor`'s shift and MLP freeze keeps over 2/3) and H2 (the reverse): neither met at any layer.
  Retained fractions (attention, MLP): 0.43 and 0.34 at L21, 0.33 and 0.21 at L18, 0.39 and 0.10 at L12. Both freezes leave zero transfers at all three layers; the only remaining departure is one content outcome under the L12 attention freeze.
- Additive code (`add_dP` at least 50% of `swap_donor`): not met at any layer (0.21 at L21, 0.37 at L18, 0.01 at L12). `add_dP` produces zero departures at every layer.
- Outside u_F (`swap_donor_perp` at least 50% of `swap_donor`): met on the shift at every layer (0.55 at L21, 0.63 at L18, 1.02 at L12). The perpendicular part produces 0 departures at L21 and 9 at L18, but 62 at L12, where it keeps 1.02 times the swap's median shift and the same aggregate transfer count (43); whether the same rows transfer was not cross-tabulated.

Pre-registered verdict: mixed. No hypothesis is supported by its rule; the outside-u_F criterion is met on the shift but, at L21 and L18, without matching departures.

## Reading the swap as two position-word edits

The swap edit is the sum of the `swap_self` edit and the `add_dP` edit on every row (see Setup):

- u_F coefficient ratios, reported as separate summaries: 0.49 (`swap_self`), 0.30 (`add_dP`) and 0.79 (`swap_donor`) at L21; 0.30, 0.47 and 0.78 at L18. The per-row projections add exactly; the medians need not. At L21, the receiver-only edit had a larger median coefficient ratio than the donor-minus-receiver contrast (0.49 versus 0.30). The full-swap ratio was 0.79.
- Margin shifts: the per-row median of the signed residual d_sel(`swap_donor`) - [d_sel(`swap_self`) + d_sel(`add_dP`)] is 0.95 at L21, -0.47 at L18 and 3.10 at L12. A small signed median does not show that individual rows are close to additive; the spread of the residual was not analysed.
- Answer changes are far from additive: `swap_self` and `add_dP` alone depart in 3 and 0 rows at L21 (10 and 0 at L18), while together, as `swap_donor`, they depart in 95 (98 at L18).

A hypothesis motivated by the last point, for original-to-transfer outcomes in these pairs: writing a position-word state removes most of the receiver's preference for the original shape, and the small donor-minus-receiver contrast `add_dP` supplies the remaining push toward the transfer shape. It does not cover content or other outcomes (6 of the 95 swap departures at L21), and testing it needs the per-row baseline and edited margins and the winning shape on each row, which were not analysed here. Because `add_dP` changes both the side asked about and the image, which of the two drives the push is open.

The u_F21 component of the swap moves the answer in 57 of 120 rows (`swap_donor_par`), but only 46 of those are also among `swap_donor`'s 89 transfers; 43 of `swap_donor`'s transfers occur without a `swap_donor_par` transfer. The u_F21 component alone therefore does not account for which rows the full swap moves.

## Freezes

The freezes were applied to the whole edit and were not crossed with `swap_donor_par`, so they do not isolate how the u_F21 component is read. They also remove almost all of `raw`'s answer changes at L21 (113 transfers become 0 under the attention freeze and 6 under the MLP freeze). The supported statement is only that clamping either the final-token attention outputs or the final-token MLP outputs in later layers removes the transfers of the swap. With one sublayer type clamped, the edit can still act through the other and through the residual path to the unembedding, which is part of H2 as designed.

## What this changes

- The 89/120 swapped-site transfers at L21 are reproduced (95/120 departures in total).
- `swap_self` changes few answers (3, 10 and 4 departures), so H0's pre-registered criterion is not met at any layer. Separately, at L12 the swap's many content and other outcomes look like disruption.
- The swap edit equals `swap_self` plus `add_dP`; only `add_dP` is donor-specific (median u_F21 coefficient ratio 0.30, versus 0.49 for the receiver-only `swap_self` edit), and neither part alone changes many answers, while together they do.
- Clamping either final-token sublayer type removes the swap's transfers, but these freezes do not separate the u_F21 route from a general weakening of the edit.

## Caveats

- One model, one dataset (60 test groups), one direction fit per layer on the same 60 dev groups; direction stability across dev samples was not tested.
- The patch is at the last prompt token, so under causal attention no earlier prompt position sees it. With one sublayer type clamped, the edit can still act through the other sublayer type and through the residual stream itself.
- Continuation tokens are scored teacher-forced and do read the patched position; the freezes clamp only the prompt's final token, not the continuation positions.
- Fractions of `swap_donor` compare medians of group means and use the same layer's `swap_donor` shift as denominator (11.70 at L12, so 11.98/11.70 = 1.02 for `swap_donor_perp`; negative L12 fractions come from negative numerators). Fractions of `swap_donor` are shift ratios; u_F coefficient ratios are projection ratios divided by `raw`'s coefficient; the two are not comparable.
- The hypothesis in "Reading the swap as two position-word edits" was not tested; it needs per-row baseline and edited margins and winners.
