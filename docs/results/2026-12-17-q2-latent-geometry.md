# Q2 Phase 2e — Geometry of the c24 ink edit

## Question

When four selected SAE latents recover the logit effect of changing ink, how closely does their write follow the first PCA direction fitted to that edit? Do the same latents recur when two edits involve the same ink?

## Outcome

**Only W (Matryoshka, prefix weight 0.1) met the alignment rule.** Its neutral SAE4 versus PCA1 cosines were 0.9379–0.9631 across the 12 combinations of test split, template and SAE seed. For Matryoshka with weight 0.8, template 1 and seed 2 fell below 0.9 on both splits. This matters because that recipe recovered at least 0.959 of the raw logit effect in every archived split-by-seed estimate. Strong behavioral recovery can coexist with a miss on this geometric criterion.

All four recipes reused latents across ink pairs. W used 13–15 distinct latents across the 15 top-four sets per template and seed. Even short-trained TopK indexed both endpoint inks in every pair while missing alignment in all 12 cells. Endpoint indexing alone therefore does not distinguish the aligned recipe. Geometry cannot establish mediation.

## Runs

The [fixed design](../experiments/2026-12-14-q2-latent-geometry.md) concerns the final-token c24 site and six inks. The CPU analysis on NYU Burst used 12 archived checkpoints, no training and no new model forward passes. For each of the four recipes we used the SAE root, prepared directory, capture directory and transfer directory. The analysis used the same two templates and three separately trained SAE seeds (0, 1, 2).

| Label | Recipe | Run key | Directory suffix |
|---|---|---|---|
| TopK | Phase 2b control | p2b | v4 |
| M0.8 | Phase 2c Matryoshka, weight 0.8 | p2c | v5_mat |
| W | Phase 2d Matryoshka, weight 0.1 | w | v6_mw |
| T | Phase 2d TopK, 500 steps | t | v6_ts |

Each input had 240 capture and 108 transfer group directories. The analysis retained 48 dev neutral groups for fitting and 54 groups per test split (12 neutral, 6 letter strings and 36 color words). IID denotes `test_iid` and Font denotes `test_font`. The four captures agreed exactly on the compared c24 states (maximum relative difference 0). The c24 PCA arrays also had identical hashes. Every c24 checkpoint hash matched the prepared metadata. See `manifest.json` for the dataset ID, run IDs, group list, input digests and validation details.

## Results

### A. Direction and size of the realized write

For each neutral group, the SAE write uses the donor-minus-receiver code difference on the dev-ranked coordinates, mapped back through the scaled decoder. The PCA write projects the raw activation difference onto the dev-fitted uncentered PCA basis for that ink pair. We measured the requested vectors before rounding in the residual stream. We first took the median across groups for each pair and then the median over 15 pairs.

“The top-4 write is aligned with the PCA write” for a dictionary if the primary pair-median test cosine \(\cos(e_4,p_1)\) is at least 0.9 for every template and seed on both splits. We used unrounded values. All remaining comparisons are descriptive.

| Recipe / split | t0 s0 | t0 s1 | t0 s2 | t1 s0 | t1 s1 | t1 s2 | ≥ 0.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TopK / IID | 0.9182 | 0.8800 | 0.8855 | 0.9219 | 0.8796 | 0.8941 | 2/6 |
| TopK / Font | 0.9155 | 0.8771 | 0.8849 | 0.9231 | 0.8794 | 0.8934 | 2/6 |
| M0.8 / IID | 0.9196 | 0.9308 | 0.9214 | 0.9029 | 0.9096 | 0.8832 | 5/6 |
| M0.8 / Font | 0.9225 | 0.9306 | 0.9222 | 0.9019 | 0.9102 | 0.8834 | 5/6 |
| W / IID | 0.9587 | 0.9631 | 0.9434 | 0.9512 | 0.9601 | 0.9379 | 6/6 |
| W / Font | 0.9588 | 0.9627 | 0.9439 | 0.9493 | 0.9614 | 0.9381 | 6/6 |
| T / IID | 0.8827 | 0.8876 | 0.8921 | 0.8215 | 0.8422 | 0.8667 | 0/6 |
| T / Font | 0.8854 | 0.8877 | 0.8930 | 0.8206 | 0.8433 | 0.8680 | 0/6 |

Across splits this gives TopK 4/12, M0.8 10/12, W 12/12 and T 0/12. These counts describe consistency across configurations, without a sampling-independence assumption.

**Support and sensitivity.** Each split has 12 neutral groups × 30 ordered pairs × 2 templates × 3 seeds = 2,160 directed evaluations per recipe and comparison. Every recipe had 0/2,160 zero SAE writes at both budgets on each split. There were no zero PCA writes or exclusions. The rule would assign a zero SAE write cosine and norm ratio zero. The common nonzero subset and the primary sample therefore coincide. Ranges below span the six template-seed cells per split. The raw cosine compares SAE4 to the full activation change. The norm column divides the SAE4 norm by the PCA1 norm. The last two cosines match the budgets.

| Recipe / split | SAE4 vs PCA1 | Raw cosine | Norm ratio | SAE1 vs PCA1 | SAE4 vs PCA4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TopK / IID | 0.8796–0.9219 | 0.8452–0.9047 | 0.7373–0.8233 | 0.4820–0.5673 | 0.8755–0.9219 |
| TopK / Font | 0.8771–0.9231 | 0.8462–0.9014 | 0.7385–0.8226 | 0.4820–0.5673 | 0.8729–0.9248 |
| M0.8 / IID | 0.8832–0.9308 | 0.8763–0.8979 | 0.9145–0.9641 | 0.5944–0.6597 | 0.8819–0.9167 |
| M0.8 / Font | 0.8834–0.9306 | 0.8778–0.8982 | 0.9136–0.9531 | 0.5944–0.6597 | 0.8804–0.9186 |
| W / IID | 0.9379–0.9631 | 0.9073–0.9478 | 0.9082–0.9627 | 0.6984–0.7280 | 0.9355–0.9600 |
| W / Font | 0.9381–0.9627 | 0.9092–0.9494 | 0.9050–0.9643 | 0.6984–0.7280 | 0.9364–0.9603 |
| T / IID | 0.8215–0.8921 | 0.8144–0.8737 | 0.6029–0.7529 | 0.4950–0.6071 | 0.8180–0.8889 |
| T / Font | 0.8206–0.8930 | 0.8053–0.8734 | 0.6005–0.7550 | 0.4950–0.6071 | 0.8182–0.8914 |

**Retained behavioral sample.** We used the transfer run's clean-prediction flags and its three sampled ordered pairs per group. All 72 neutral rows per split (12 groups × 3 pairs × 2 templates) were retained for each recipe, reused for each seed. We averaged the sampled pair and template rows within group, then took the median of the 12 means. The geometry columns span seeds. Archived unscaled logit fractions use the earlier transfer summaries with templates pooled. They are distinct quantities. Archived PCA1 recovered 0.9703 on IID and 0.9875 on Font.

| Recipe / split | SAE4 vs PCA1 | Raw cosine | Norm ratio | Archived SAE4 fraction |
| --- | ---: | ---: | ---: | ---: |
| TopK / IID | 0.8788–0.9149 | 0.8510–0.8893 | 0.7484–0.8310 | 0.7479–0.8232 |
| TopK / Font | 0.8764–0.9026 | 0.8522–0.8804 | 0.7655–0.8185 | 0.7018–0.7794 |
| M0.8 / IID | 0.9037–0.9176 | 0.8879–0.8894 | 0.9348–0.9647 | 0.9961–1.0201 |
| M0.8 / Font | 0.8978–0.9051 | 0.8632–0.8812 | 0.9139–0.9281 | 0.9593–0.9914 |
| W / IID | 0.9434–0.9581 | 0.9087–0.9278 | 0.9169–0.9486 | 0.9254–0.9907 |
| W / Font | 0.9325–0.9469 | 0.9070–0.9143 | 0.9052–0.9243 | 0.9082–0.9667 |
| T / IID | 0.8543–0.8754 | 0.8345–0.8574 | 0.6735–0.7014 | 0.7048–0.7440 |
| T / Font | 0.8499–0.8763 | 0.8260–0.8562 | 0.7002–0.7294 | 0.7401–0.7580 |

**Other word types.** These descriptive ranges use the same pair aggregation for SAE4 versus PCA1. Each split contributes 1,080 directed letter-string and 6,480 directed color-word evaluations per recipe across templates and seeds. Every SAE4 write was nonzero in both word types on both splits.

| Recipe | Letters IID | Letters Font | Color IID | Color Font |
| --- | ---: | ---: | ---: | ---: |
| TopK | 0.8693–0.9257 | 0.8753–0.9235 | 0.8706–0.9111 | 0.8710–0.9125 |
| M0.8 | 0.8832–0.9306 | 0.8837–0.9301 | 0.8820–0.9269 | 0.8821–0.9279 |
| W | 0.9351–0.9648 | 0.9364–0.9636 | 0.9321–0.9573 | 0.9326–0.9571 |
| T | 0.8160–0.8914 | 0.8163–0.8915 | 0.8093–0.8898 | 0.8097–0.8915 |

### B. Reuse and the additive ink component

**Decoder spans.** Static capture measures the squared projection of the first dev PCA unit vector into the top-four decoder span, averaged over the 30 directed pairs per template and seed. The union statistic measures the average squared projection of an orthonormal basis of the centered dev ink means into the span of all selected decoder columns. We drew 1,000 sets of the same size from dev-active latents matched by firing-frequency decile, with seed 20261214. Each null column reports the range of null means. The analytic four-dimensional reference is 4/3,584 ≈ 0.001116. The empirical null captures much more than this reference. A span can contain a direction that the actual code differences use only weakly.

The Jaccard columns give the mean overlap of dev top-four sets across 60 pair-of-pair comparisons sharing one ink and 45 sharing none, followed by the range across the six template-seed cells.

| Recipe | Static | Static null | Union size | Shared | Disjoint | Union capture | Union null |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TopK | 0.7846–0.8480 | 0.1970–0.2419 | 13–14 | 0.2895–0.3384 | 0.0000–0.0381 | 0.8563–0.8768 | 0.4224–0.5507 |
| M0.8 | 0.8049–0.8654 | 0.1411–0.1705 | 11–13 | 0.3022–0.3533 | 0.0815–0.2383 | 0.8789–0.9261 | 0.3426–0.4420 |
| W | 0.8740–0.9162 | 0.1509–0.2217 | 13–15 | 0.3162–0.3403 | 0.0381–0.1259 | 0.9335–0.9579 | 0.3466–0.5233 |
| T | 0.6798–0.8105 | 0.1545–0.2021 | 13–18 | 0.2667–0.3054 | 0.0000–0.0423 | 0.8100–0.8790 | 0.3828–0.4747 |

**Ink preferences.** A pair counts as indexed when its top four contain preferences for both endpoints. A preference is the unique maximum of a latent's mean test code over the six inks. No tied maximum or all-zero profile occurred among the selected latents. Requiring selectivity ≥ 0.5 gave the same observed counts for every cell. On IID, Font and pooled groups, M0.8 indexed 10/15 pairs for seed 1 in each template and 15/15 for seeds 0 and 2. The other recipes indexed 15/15 in every cell. The M0.8 indexing shortfall thus occurred on a different seed from its two alignment misses.

The null jointly shuffled the six labels across latents within each group, using one permutation per group in each of 1,000 draws (seed 20261214) with dev rankings fixed. Entries are ranges over templates and seeds. Nulls are fractions. Tail probabilities use the count of draws at least as large as observed plus one, divided by 1,001. We report unadjusted values as descriptive checks. The same permutations contribute to split and pooled summaries. Selection already favors endpoint differences, so this evaluates their held-out consistency.

| Recipe / scope | Indexed | Null mean | Null p95 | Tail p | Selective mean under null | Selective null p95 | Selective tail p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TopK / IID | 15/15 | 0.0895–0.1153 | 0.2667–0.3333 | 0.00100 | 0.0255–0.0398 | 0.1333 | 0.00100 |
| TopK / Font | 15/15 | 0.0857–0.1151 | 0.2667–0.3333 | 0.00100–0.00200 | 0.0259–0.0363 | 0.1333 | 0.00100 |
| TopK / Pooled | 15/15 | 0.0860–0.1125 | 0.2667–0.2700 | 0.00100 | 0.0063–0.0115 | 0.0667 | 0.00100 |
| M0.8 / IID | 10/15 to 15/15 | 0.1535–0.2293 | 0.3333–0.4667 | 0.00100–0.00400 | 0.0009–0.0041 | 0.0000–0.0667 | 0.00100 |
| M0.8 / Font | 10/15 to 15/15 | 0.1613–0.2341 | 0.3333–0.4667 | 0.00100–0.00500 | 0.0021–0.0046 | 0.0000–0.0667 | 0.00100 |
| M0.8 / Pooled | 10/15 to 15/15 | 0.1535–0.2249 | 0.3333–0.4000 | 0.00100–0.00500 | 0.0001–0.0004 | 0.0000 | 0.00100 |
| W / IID | 15/15 | 0.1049–0.1813 | 0.2667–0.4000 | 0.00100–0.00200 | 0.0155–0.0457 | 0.0667–0.2000 | 0.00100 |
| W / Font | 15/15 | 0.1111–0.1904 | 0.2667–0.4000 | 0.00100 | 0.0151–0.0488 | 0.0667–0.2000 | 0.00100 |
| W / Pooled | 15/15 | 0.1023–0.1880 | 0.2667–0.4000 | 0.00100 | 0.0026–0.0115 | 0.0000–0.0667 | 0.00100 |
| T / IID | 15/15 | 0.0853–0.1113 | 0.2000–0.2667 | 0.00100–0.00200 | 0.0260–0.0425 | 0.1333–0.1367 | 0.00100 |
| T / Font | 15/15 | 0.0843–0.1109 | 0.2667–0.2700 | 0.00100 | 0.0292–0.0424 | 0.1333 | 0.00100 |
| T / Pooled | 15/15 | 0.0903–0.1095 | 0.2667 | 0.00100–0.00200 | 0.0118–0.0147 | 0.0667 | 0.00100 |

**Dev-mean prediction.** The six centered ink means have rank 5 for both templates. Centering bounds the rank by five analytically. To assess prediction we subtracted the dev mean difference for each ink pair from the held-out raw difference. The median fraction of squared energy left after subtraction, first across groups and then across the 15 pairs, was 0.1517 on IID and 0.1294 on Font for template 0. Template 1 gave 0.0624 and 0.0568. The dev-mean predictor leaves residual energy on both splits. Its source remains undetermined.

## Deviations and verification

- The design's example CLI omitted the transfer path. The implementation reads that fourth path to recover the behavioral rows. The estimands and thresholds were unchanged.
- The program uses 30 ordered pairs for its verdict and also emits the 15-pair aggregation. Reverse pairs shared PCA bases and rankings. We recomputed both summaries from the per-pair arrays. The largest absolute difference was zero across 432 cells (4 recipes × 2 splits × 3 word types × 3 comparisons × 2 templates × 3 seeds), comparing all three metrics on primary and matched support. Reverse directions are dependent.
- The initial session ended without geometry outputs. A second never started the analysis. The successful run used the same verified sources in an isolated directory and exited with code 0. All three downloaded outputs matched the server SHA-256 values. Original results are under `runs/q2_stroop/geometry_v7/` on Burst and `runs/q2_stroop_p2e_dl/` locally. In `geometry.json`, `A` contains pair medians and counts, `behavioral` the retained-row summaries, `dictionaries` the per-seed and template controls and `additive` the per-pair prediction errors.
- All four archived prepared JSON files matched the manifest hashes. The local phase 2c NPZ matched in full. Local W and T archives contain only six ranking arrays each. Their concatenated array hashes matched the corresponding server arrays for each arm. The full phase 2b NPZ was available on Burst only for this check.

## Limitations and Q2 synthesis

The [earlier behavioral test](2026-12-12-q2-matched-fvu-sae.md) found that a single edit-specific PCA direction recovered most of the neutral logit effect. The W four-latent estimates ranged from 0.9082 to 0.9907. T ranged from 0.7048 to 0.7580. Task-validation fraction of variance unexplained (FVU) was 0.01275–0.01300 for W and 0.01136–0.01146 for TopK. W's same-seed FVU was 12.2–13.5% higher. The short-training control (0.01839–0.01856) tested one way of degrading reconstruction toward the M0.8 level (0.02023–0.02036). These comparisons leave room for other training or reconstruction effects.

W combined compact behavioral recovery with consistent alignment in this experiment. M0.8 showed stronger minimum behavioral recovery but missed the alignment criterion. PCA fits the dev edits directly, while the SAE dictionaries were learned separately and only their ranking uses the dev edits. The comparisons do not isolate a unique mechanism. Four coordinates per pair do not establish a single shared four-dimensional color space. Ink preferences may reflect glyph area, and no size-matched neutral comparison was available. Latent identities were never matched across seeds. The evidence is limited to c24, these templates, training recipes and held-out groups.
