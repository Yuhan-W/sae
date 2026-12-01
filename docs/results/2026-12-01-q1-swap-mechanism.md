# Q1 swapped-site mechanism: results

Date: 2026-12-01. Branch: `q1-selection-interchange`.
Design: `docs/experiments/2026-12-01-q1-swap-mechanism.md`.
Code: `experiments/visual_binding/selection_swap_mechanism.py`, `experiments/visual_binding/q1v3_swap.sbatch`.
Run: Burst job 49741, A100 40GB, 849 s for the evaluation step. Output: `runs/q1_v3/swap` on Burst.
Smoke run: job 49419, 4 groups, layer 21, 206 s, output `runs/q1_v3/swap_49419`.
GPU use for this task: about 0.3 GPU-hours.

## Question

In the Q1 interchange sweep, writing the donor's position-word residual into the receiver's final token at layer 21 flipped the selection in 89 of 120 rows.
This experiment asks why. The design named three readings:

- H0, disruption: any foreign state at the final token breaks the readout.
- H1, attention re-read: the swapped state changes what later attention at the final token reads.
- H2, direct readout: later MLPs read the swapped state directly.

It also asks how much the swapped state projects onto u_F, the first singular direction of the donor-minus-receiver final-token edits, compared with the normal donor final-token edit.

## Setup

60 test groups, 2 templates each (120 rows). Only templates where both receiver and donor baselines are correct count.
Directions u_F12, u_F18, u_F21 were fit on the 60 dev groups.
Selection shift is the change in log p(donor answer) minus log p(receiver answer). Medians are over group means, with 95% group-bootstrap intervals.
Outcome counts: original (receiver answer kept), transfer (donor answer), content, other.

Conditions at layer L (all edits replace the receiver's final-token residual at L):

| Condition | Written state |
|---|---|
| `raw` | donor final-token state |
| `swap_donor` | donor position-word state |
| `swap_self` | receiver's own position-word state |
| `add_dP` | receiver final + (donor position-word - receiver position-word) |
| `swap_donor_par` | receiver final + the u_F component of the swap edit |
| `swap_donor_perp` | receiver final + the swap edit minus its u_F component |
| `*_attnfreeze` | as above, with final-token attention outputs in layers > L clamped to the clean receiver run |
| `*_mlpfreeze` | as above, with final-token MLP outputs in layers > L clamped to the clean receiver run |

## Results

### Layer 21

| Condition | Median selection shift [95% CI] | Fraction of `swap_donor` | u_F21 coefficient ratio to `raw` | Transfer / 120 |
|---|---:|---:|---:|---:|
| `raw` | 21.37 [19.60, 22.18] | 1.53 | 1.00 | 113 |
| `swap_donor` | 14.00 [13.30, 15.49] | 1.00 | 0.79 | 89 |
| `swap_self` | 10.03 [9.26, 11.41] | 0.72 | 0.49 | 3 |
| `add_dP` | 2.92 [2.47, 3.39] | 0.21 | 0.30 | 0 |
| `swap_donor_par` | 12.63 [11.58, 13.48] | 0.90 | 0.79 | 57 |
| `swap_donor_perp` | 7.68 [6.40, 8.68] | 0.55 | 0.00 | 0 |
| `swap_donor_attnfreeze` | 5.99 [5.14, 7.28] | 0.43 | 0.79 | 0 |
| `swap_donor_mlpfreeze` | 4.77 [4.51, 5.22] | 0.34 | 0.79 | 0 |
| `raw_attnfreeze` | 2.99 [1.93, 3.84] | 0.21 | 1.00 | 0 |
| `raw_mlpfreeze` | 8.58 [8.03, 8.95] | 0.61 | 1.00 | 6 |

### Layer 18

| Condition | Median selection shift [95% CI] | Fraction of `swap_donor` | u_F18 coefficient ratio to `raw` | Transfer / 120 |
|---|---:|---:|---:|---:|
| `raw` | 17.14 [15.79, 18.14] | 1.14 | 1.00 | 101 |
| `swap_donor` | 15.00 [13.31, 15.78] | 1.00 | 0.78 | 94 |
| `swap_self` | 9.92 [8.78, 11.23] | 0.66 | 0.30 | 5 |
| `add_dP` | 5.51 [4.92, 6.40] | 0.37 | 0.47 | 0 |
| `swap_donor_par` | 9.96 [9.34, 11.00] | 0.66 | 0.78 | 32 |
| `swap_donor_perp` | 9.47 [8.30, 11.36] | 0.63 | 0.00 | 6 |
| `swap_donor_attnfreeze` | 4.92 [3.64, 5.87] | 0.33 | 0.78 | 0 |
| `swap_donor_mlpfreeze` | 3.08 [2.66, 3.49] | 0.21 | 0.78 | 0 |
| `raw_attnfreeze` | 0.50 [0.22, 0.70] | 0.03 | 1.00 | 0 |
| `raw_mlpfreeze` | 2.57 [2.28, 2.90] | 0.17 | 1.00 | 0 |

### Layer 12

At layer 12 the final-token edit itself does nothing (`raw`: -0.13 [-0.18, -0.10], 0 transfers), so u_F12 is fit to near-noise edits and the ratios to `raw` are not meaningful.
`swap_donor` shifts selection by 11.70 [9.85, 13.33] with 43 transfers, 14 other and 8 content outcomes; the many non-transfer changes suggest broad disruption at this depth.
`swap_self` shifts by 9.09 [8.11, 10.09] with 4 transfers. `add_dP` (0.16) and `swap_donor_par` (-0.19) do nothing; `swap_donor_perp` reproduces `swap_donor` (11.98, 43 transfers).
Freezing removes most of the effect: attention freeze keeps 0.39 and 0 transfers, MLP freeze keeps 0.10 and 0 transfers.

## Reading against the pre-registered rules

- H0 (disruption, `swap_self` flips at least 30/120): not met at any layer (3, 5 and 4 transfers at L21, L18 and L12).
  Writing the receiver's own position-word state still produces a large partial shift (about 70% of `swap_donor`'s shift at L18 and L21) without flipping.
  So the median selection shift of `swap_donor` is a poor proxy for its flips: much of it is a generic effect of putting any position-word state at the final token.
- H1 (attention freeze keeps under 1/3 and MLP freeze keeps over 2/3) and H2 (the reverse): neither met.
  Both freezes cut the shift sharply at every layer (L21: 0.43 and 0.34; L18: 0.33 and 0.21), and either freeze removes every transfer.
  The flip needs both the downstream attention and the downstream MLPs at the final token.
- Additive code (`add_dP` at least 50%): not met (0.21 at L21, 0.37 at L18), and `add_dP` never flips.
- Signal outside u_F (`swap_donor_perp` at least 50%): the rule is met on the shift (0.55 at L21, 0.63 at L18), but the perpendicular part flips nothing at L21 and 6/120 at L18.
  The flips at L21 come from the u_F21 component: `swap_donor_par` keeps 0.90 of the shift and 57 of the 89 transfers.

Pre-registered verdict: mixed.

## u_F projection check

The swapped-in donor position-word state projects onto u_F21 with 0.79 times the coefficient of the normal donor final-token edit (median 31.6 vs 40.1). At L18 the ratio is 0.78.
The receiver's own position-word state projects at 0.49 of `raw` on u_F21, and `add_dP` at 0.30.
So the donor position-word state already carries most of the u_F21 signal that the final-token edit uses, which explains why the swap flips most rows, and why its u_F21 component alone flips about half.

## What this changes

- The 89/120 swapped-site result is reproduced exactly (89/120 at L21).
- It is not plain disruption, and it is not an additive position-word difference code.
- At L21 the flip is carried by the swap's projection onto u_F21, the same direction that the final-token edits use.
- That direction is read out through both downstream attention and downstream MLPs at the final token; clamping either one blocks the flip.

## Caveats

- One model, one dataset (60 test groups), one seed for the direction fit.
- The patch is at the last prompt token, so under causal attention no earlier position sees it. The freezes therefore test the final token's own downstream path: with one sublayer type clamped, the edit can still act through the other sublayer type and through the residual stream itself.
- Continuation tokens are scored teacher-forced and do read the patched position; the freezes clamp only the prompt's final token, not the continuation positions.
- Fractions compare medians of group means and can exceed 1 or change sign when the reference shift is small (layer 12).
