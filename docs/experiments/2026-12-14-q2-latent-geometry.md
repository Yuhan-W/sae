# Q2 phase 2e: what do the compact c24 SAE latents write, and are they shared across inks?

Status: proposed 2026-12-14, revision 2 after the strong-model audit of revision 1
(`.agent_work/junqi/2026-12-14-design-audit/audit.md`, GO with changes). CPU only, on existing checkpoints and
captures. No new model forward passes, no training. Follows the
[phase 2d results](../results/2026-12-12-q2-matched-fvu-sae.md). All measures are descriptive geometry; they
cannot establish causal mediation or by themselves explain the behavioral compactness.

## Question

Phases 2c and 2d showed that Matryoshka SAEs (prefix weight 0.8 and 0.1) carry the c24 neutral ink edit with
four latents per ordered ink pair, while TopK control and short-trained TopK SAEs need more. That measure was
behavioral (fraction of the raw logit effect). Two questions remain:

1. **Geometry.** On held-out test groups, does the top-k SAE write point where the dev PCA write points, or does
   it reach a similar logit effect through a different direction?
2. **Reuse.** Are the selected latents organized by ink (a latent preferring "ink = red" that recurs in pairs
   involving red), or is each pair decomposed separately?

## Data

Site c24, both ink-question templates t0 and t1, SAE seeds 0, 1, 2, six inks (15 unordered pairs; a pair and its
reverse share a ranking, see `sae_codes.FORWARD_PAIRS`). Four dictionaries per seed: phase 2b TopK control,
phase 2c Matryoshka (λ = 0.8), phase 2d arm W (Matryoshka, λ = 0.1) and phase 2d arm T (TopK, 500 steps).

Inputs on Burst under `runs/q2_stroop/`: each run's SAE checkpoints `c24_s{seed}/sae.pt`, its
`prepared/prepared.npz` (dev rankings `rank_c24_t{t}_s{seed}`, dev PCA bases `pca_c24_t{t}` and ranks
`pcarank_c24_t{t}`) with `prepared.json`, and a codes capture directory holding the raw c24 state
`c_h_t{t}_L24`: one final-token vector per ink and template, for every dev, test_iid and test_font group.
Raw states do not depend on the SAE.

Validation before any analysis (the run aborts on failure): each capture directory's `run.json` and complete
shards (`complete_shard`); each `prepared.json` bound to its capture run id and dataset id, with the same checks
as `sae_transfer.transfer_run` (around lines 295–308); identical group-id sets across the capture directories used, with raw states taken from the
first run's capture and every other run's states within a relative difference of 1e-3 (separate GPU jobs need
not be bitwise identical; the maximum is recorded); checkpoint SHA-256 values equal to `prepared.json`; ranking and PCA array shapes as in
`sae_transfer._load_bases`; PCA ranks at least 4. `sae_codes._load_records(neutral_only=True)` returns dev groups
only, so test groups are loaded with a separate loader filtered on `split` and `word_type` from `meta.json`.
Exact directory names are verified on Burst and recorded in the output manifest.

Primary evaluation set: test_iid and test_font neutral groups (the groups of the phase 2d primary test).
Rankings and PCA bases come from dev neutral groups, so A is held out. Letters and color-word groups are reported
descriptively.

## Analysis A: write geometry (held out)

For receiver ink \(i\), donor ink \(j\), group \(g\), let \(\Delta = h_j - h_i \in \mathbb{R}^{d}\). For budget
\(k\), with the dev ranking's first \(k\) latents \(S_k\), decoder columns \(D_{S_k} \in \mathbb{R}^{d \times k}\),
codes \(z = \mathrm{encode\_raw}(h)\) and input scale \(s\):

- SAE write \(e_k = s\, D_{S_k} (z_j - z_i)_{S_k}\), as in `sae_transfer._site_edits`;
- PCA write \(p_k = P_k P_k^\top \Delta\), with \(P_k\) the first \(k\) dev PCA columns (uncentered, as in
  `sae_codes._pca`).

Writes use the transfer arithmetic exactly (the shared helper below, float32 SAE products as in
`sae_transfer._site_edits`), and the resulting vectors are promoted to float64 for the geometry. They are the
requested edits; the behavioral runs add them in the residual dtype, so small rounding differences are expected.

Comparisons: SAE4 vs PCA1 (the phase 2d comparison), and the matched budgets SAE1 vs PCA1 and SAE4 vs PCA4.
Per group: \(\cos(e_k, p_{k'})\), \(\cos(e_k, \Delta)\) and the norm ratio \(\|e_k\| / \|p_{k'}\|\).

Zero writes are not dropped. Report, per dictionary, the unconditional rate of \(e_k = 0\) (no selected latent
fires for either ink). Primary aggregates count a zero SAE write as cosine 0 and norm ratio 0 (PCA writes are
zero only if \(\Delta \perp P_k\); count those separately and exclude them for all dictionaries alike, since they
do not depend on the SAE). Secondary aggregates restrict to groups where all four dictionaries' writes are
nonzero (matched support). Aggregation: median over groups within each pair, template and seed, then median
over the 15 pairs; report the range over templates and seeds, per split.

**Behavioral subset.** The phase 2d transfer sampled three ordered pairs per group (`transfer.plan_pairs`,
`PAIR_SEED`), excluded template rows by the clean-prediction rule (`sae_transfer.py` around lines 141–145) and
pooled templates for its verdict (`sae_transfer.summarize`). Report A also on exactly the retained group-pair-template
rows with that aggregation (group means, then pooled templates), next to the exhaustive result. The clean-prediction
exclusions are read from the phase 2d transfer outputs, not recomputed.

**Static check.** Span capture \(c = \|Q_S^\top u_1\|^2\), with \(Q_S\) an orthonormal basis of the top-4
decoder columns and \(u_1\) the first dev PCA column. Containment of \(u_1\) in the span does not imply that the
realized write is parallel to \(u_1\); A's cosines answer that. Null: 1,000 random four-latent sets per pair
(seed 20261214) drawn from latents active on dev neutral rows, matched to the selected latents' dev firing
frequency by decile; analytic reference \(4/d\).

**Reading rule, fixed now.** "The top-4 write is aligned with the PCA write" for a dictionary if the primary
pair-median test cosine \(\cos(e_4, p_1)\) is at least 0.9 for every template and seed on both splits. The four
dictionaries are compared descriptively.

## Analysis B: reuse across pairs

1. **Union size (dev rankings).** Distinct latents across the 15 top-4 sets per template and seed (range 4 to 60),
   and mean Jaccard overlap of top-4 sets for unordered pairs sharing one ink versus sharing none.
2. **Ink preference (dev rankings, test profiles).** For each latent in a pair's top-4 set, its ink profile is its
   mean code per ink over test neutral groups (6-vector). Its preferred ink is the argmax; a tie for the maximum,
   or an all-zero profile, gives no preference (counted). A pair \((i, j)\) is "ink-indexed" if its top-4 set
   contains a latent preferring \(i\) and a latent preferring \(j\). Report the fraction of ink-indexed pairs, also
   restricted to latents with selectivity (largest entry minus the mean of the other five, over the largest
   absolute entry) at least 0.5. Null: within each test group, permute the six ink labels jointly across all
   latents (one permutation per group, 1,000 draws, seed 20261214), recompute profiles and the fraction with
   rankings fixed. Rankings select latents whose codes differ between the two endpoint inks on dev, so some
   endpoint preference is expected by construction; the null tests whether that preference replicates on held-out
   groups, not whether it is surprising given selection.
3. **Additive ink code (held out).** Any balanced set of pair mean edits has rank at most 5, so rank alone says
   nothing. Instead, predict each test edit by the dev mean difference \(\mu_j - \mu_i\) (dev neutral raw states)
   and report the residual energy \(\|\Delta - (\mu_j - \mu_i)\|^2 / \|\Delta\|^2\), median per pair and split. Let
   \(U\) be an orthonormal basis of the span of the centered dev ink means, with numerical rank \(r \le 5\)
   (singular values above \(10^{-6}\) times the largest; \(r\) is reported). For each dictionary, report
   \(\|Q^\top U\|_F^2 / r\), where \(Q\) is an orthonormal basis of its dev union decoder columns, against unions of
   the same size drawn as in A's null (frequency-decile matched).

## Controls and confounds

- A and B2 use dev-fit rankings or bases evaluated on test. B1 is dev only. B3 fits on dev and evaluates on test.
- The glyph-size-by-ink confound of phases 2–2d applies: an ink-preferring latent may track glyph area. The
  readout's size-matched sets select test color-word groups, not neutral groups, so no size-matched neutral
  check exists here; the limitation is stated.
- Seeds index separately trained dictionaries; latent identities are not compared across seeds.
- Random latent sets are matched on activation frequency and restricted to active latents.

## Outputs

`runs/q2_stroop/geometry_v7/` on Burst: `geometry.json` (all per-pair values), `geometry.md` (tables per
dictionary), and `manifest.json` (paths, hashes, group ids, validation results). Copy the summaries back to
`runs/q2_stroop_p2e_dl/`.

## Implementation

New module `experiments/stroop/sae_geometry.py` (CLI `run` with `--run NAME=SAE_ROOT,PREPARED,CODES` repeated
for the four dictionaries, `--output`). Factor the write construction out of `sae_transfer._site_edits` into a
shared helper used by both modules so the writes cannot diverge, keeping `sae_transfer` behavior byte-identical
(its existing tests must pass unchanged). Tests in `experiments/stroop/tests/test_sae_geometry.py` with a tiny
synthetic SAE: a dictionary whose written direction is \(u_1\) gives cosine 1 and span capture 1; an orthogonal
dictionary gives 0; zero writes count as cosine 0 in the primary aggregate; the ink-indexed rule (including ties
and zero profiles) and its joint per-group permutation null on constructed one-hot profiles; and zero residual
energy for exactly additive synthetic states \(b + c_{\text{ink}}\). Runtime target under 30 minutes on one CPU node.
