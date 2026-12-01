# Q1 next step: why does the swapped-site patch flip the answer?

Date: 2026-12-01. Follows `docs/results/2026-11-30-q1-sae-v2-and-direction.md` (b3fce8b).
GPU budget: 2 GPU-hours cap; expected about 0.5.

## Question
Writing the donor's whole position-word state into the receiver's final token at L21 flips 89/120
answers to the donor's side, yet the final-token edit has almost no component along the
position-word directions (projection patches recover about 1%), and cos(u_F21, u_P21) = 0.23.
How does the swapped state carry "which side" to the answer?

Candidate explanations:
- H0 disruption: overwriting the final token with any position-word state breaks the receiver's own
  side code, and the answer drifts to the other side by default (not side-specific).
- H1 attention re-read: the swapped state works through the attention queries of later layers
  (22-27) at the final token, i.e. the downstream retrieval reads the side from the token-identity
  code in the swapped state, not through u_F21.
- H2 direct readout: the side difference in the position-word state is decoded at the final token
  by later MLPs / the unembedding without needing attention.

## Conditions (receiver final token, layer L in {12, 18, 21}; additive or replacement writes)
Notation at layer L: h_r^F, h_r^P (receiver final / position word, asks "left"), h_d^P (donor
position word, asks "right"); u_F = first right-singular vector of dev edits h_d^F - h_r^F at L,
oriented to positive mean projection.
1. `swap_donor`: h <- h_d^P (replicates the swapped-site control).
2. `swap_self`: h <- h_r^P (receiver's own position-word state; same side). H0 predicts flips here
   too; H1/H2 predict the answer stays original.
3. `add_dP`: h <- h_r^F + (h_d^P - h_r^P) (the left/right difference at the position word, added
   without replacing the final-token state).
4. `swap_donor_par`: h <- h_r^F + u u^T (h_d^P - h_r^F) (only the u_F component of the swap edit).
5. `swap_donor_perp`: h <- h_r^F + (I - u u^T)(h_d^P - h_r^F).
6. `swap_donor_attnfreeze`: as 1, and in every later layer l > L the final-token output of
   self-attention is replaced by its value in the clean (unpatched) receiver run. The patched
   state can then act only through MLPs and the residual path (H2).
7. `swap_donor_mlpfreeze`: as 1, freezing the final-token MLP outputs of layers l > L instead
   (the state can act only through attention, H1).
8. `raw_attnfreeze` and 9. `raw_mlpfreeze`: the ordinary cross-query edit h <- h_d^F with the same
   freezes, as a reference for how the normal selection signal is read.
10. `raw`: h <- h_d^F (reference).

Scoring as before: full-sequence log p over six shapes; dM_sel and outcome counts
(original / transfer / content / other); group-bootstrap 95% CI; test split, 60 groups x 2
templates; u_F fit on dev. Freezing applies at the final prompt position in every forward of the
scoring (prompt and teacher-forced continuations).

Also reported for every condition: the projection of the written change (h_new - h_r^F) on u_F,
compared with that of `raw`, to check whether the swapped state already carries a large u_F
component.

## Pre-registered reading
- H0 supported if `swap_self` flips >= 30/120 answers away from original.
- H1 supported if `swap_donor_attnfreeze` keeps < 1/3 of `swap_donor`'s dM_sel and
  `swap_donor_mlpfreeze` keeps > 2/3.
- H2 supported if the reverse holds.
- `add_dP` >= 50% of `swap_donor` means the position-word side difference is readable at the final
  token as an additive code; `swap_donor_perp` >= 50% means it is carried outside u_F.
Anything else is reported as mixed, without relabeling after the fact.

## Compute
Per group: 3 prompt forwards per template plus 10 conditions x 3 layers of scoring; earlier timing
(0.17 s per scored edit) gives about 15 min for 60 groups. Smoke: 4 groups, all conditions, L21 only.
