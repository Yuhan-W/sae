# Which diagnostics identify a spatial binding algorithm?

Four frozen models answer every question correctly. Each model supports an artificial XY command. Their natural queries implement different computations. In one hybrid, erasing the fitted XY contrast breaks all corner answers, yet removing the complete coordinate branch leaves all of them correct.

![Natural fields and pairing](fields.png)

## Task and known mechanism

Each scene has six distinct occupied sites on the integer lattice from −4 to 4 on each axis. Six one-hot shapes and six one-hot colors are assigned without replacement. Shape tokens and color tokens are permuted independently and each carries its site features. A prompt contains just the shape. Matching memory indices cannot solve the task. Questions are evaluated in a batch, independently of each other.

Two frozen, single-head cross-attention blocks update the prompt residual. Shape memory is visible only to block 1 and color memory only to block 2. Each uses explicit linear Q, K, V and O weights, scaled dot-product softmax and a skip connection. There is no normalization, MLP, learned visual encoder or training. The attention mask, separate residual slots, one-hot categories and prepared address features supply the task structure. The residual width is 211. Weights act on column vectors. The implementation batches examples by row.

For position p, the three feature vectors are the two coordinates plus squared radius, six sine/cosine pairs (three frequencies times two axes), and an 81-dimensional site ID. Each block is divided by its RMS centered length across the lattice. Each model uses the same concatenated 96-dimensional second-layer K. Only the first layer's output projection changes. The first-layer attention logit is 12 for a shape match and zero otherwise. It copies the weighted address features and a constant into a linear map that produces the second-layer memory. Block 2 selects this memory as Q, reads color values and writes six probabilities to a fresh residual slot.

For a single source site a and candidate p, let the three templates be

$$
T_C(a,p)=2a^\top p-\|p\|^2,\qquad
T_F(a,p)=\frac{\sum_{j=1}^3\sum_{d=1}^2\cos(\omega_j(a_d-p_d))}{\sum_{j=1}^3(1-\cos\omega_j)},\qquad
T_D(a,p)=\mathbf 1[a=p],
$$

with frequencies jπ/6. The first layer's output projection compensates the input scales and head scaling. For first-layer probabilities α, the actual second-layer score equals

$$
s(p)=4\sum_i\alpha_i\sum_{b\in\{C,F,D\}}w_b T_b(p_i,p).
$$

The pure models select one template and the hybrid averages the three. All pure templates have the same ideal one-axis unit-step gap of four score units. Their long-range gaps and Q norms differ substantially. The second block has no access to the numerical target address except via the first block. Across eight configurations the largest absolute difference between analytic and executed scores was below 1.2e−13.

## What the interventions recover

![Interventions](controls.png)

Three assignment seeds (2026122101–03) each yield 128 random scenes × six prompts. All four models score 2,304/2,304. With only one active branch, zeroing that branch produces six-way ties. In the hybrid, each branch alone suffices for every answer, and removing any single branch preserves every answer. This statement concerns winners. Scores and margins can still change.

For each seed a separate set of 64 scenes contains a center, four corners (±3, ±3), and one random axial competitor. Four commands per image give 768 trials, with repeated geometries and randomized identities. The strict winner must exceed every alternative by more than 1e−10. Outputs are color probabilities, not language-model logits.

| Measure | Quadratic | Fourier | ID | Hybrid |
|---|---:|---:|---:|---:|
| Natural centered score rank | 2 | 12 | 80 | 80 |
| Rank for 90% energy | 2 | 8 | 73 | 2 |
| XY share of centered score energy | 100% | 21.72% | 2.50% | 99.71% |
| Full-grid K-derived XY addition /768 | 768 | 768 | 768 | 768 |
| At natural query-difference norm | 768 | 0 | 0 | 768 |
| Natural cardinal composition | 768 | 0 | 0 | 768 |
| Subtract functional XY projection | 0 | 768 | 768 | 0 |
| Restore projection on center | 768 | 0 | 0 | 768 |
| Delete full coordinate block | 0 | 768 | 768 | 768 |

The full-grid controller solves minimum-norm least squares for centered score ramps 8x and 8y using every site, then adds the signed sum weighted by target coordinates to the natural center query. It has seen the corner Keys. The command norm is 1,993, compared with mean natural target–center norms 3,007, 229, 55 and 1,005 respectively. Replacing Q by the two ramps plus a fitted radial term also achieves 2,304/2,304 on the random scenes. No answer-based tuning was used.

For natural composition, estimate central slopes from averaged prompts at (±3,0) and (0,±3) and add the weighted sum to the live center query. For functional ablation, project the score change of the natural target-minus-center Q onto the two ramps over all 81 candidate sites, then lift through the minimum-norm commands. The subtraction is applied to the target prompt. Restoration adds just the projection to the center prompt. A Euclidean variant is saved separately.

The hybrid's coordinate block contains a fixed negative radius penalty. Removing the two slopes alone leaves that penalty active. At a corner its center advantage is 4 × 18 / 3 = 24 score units, larger than the possible advantage of the two remaining branches. Deleting the full three-channel block removes the penalty too. This accounts for the reversal. The exact zero-slope control reproduces the projected deletion outcome even though the interventions differ. Mixture results vary the coordinate weight with equal remaining shares and use the first seed only.

### Controls on address support

The restricted controls also zero out unused K channels. Natural scores are unchanged. A pure ID model still admits exact XY ramps when all keys are known. With only the 17 sites on the coordinate axes used to fit the ramps, the restricted ID model scores 0/768 on corners. The coordinate and Fourier restricted models score 768/768. The unrestricted ID model still scores 768/768 using otherwise dormant channels. Activation edits can access directions outside the range of the actual first-layer write.

For geometry, average each observed query over 16 contexts covering every other lattice site once as a distractor. The score table is centered over source and receiver axes. Singular ranks use relative tolerance 1e−8. On 49 interior sites, one-step central differences of Q and scaled K give positive symmetric pairing at every matched location for every model. A discrete ID lookup passes too. For distances above six lattice units the positive rates are 100%, 28%, 0% and 100% respectively. A discrete central difference is not evidence of a differentiable representation.

The shared K map has identical minimum-norm local dual frames across all models. Integrating along straight versus axis-ordered paths with trapezoids gives cosine .885. Cosines of the straight-path prediction with the actual center-to-corner Q change are .200, .536, .000 and .240. The raw address at each fixed site is invariant. In a separate visualization-independent calculation, zero filling unoccupied sites in 81 cyclic translations of one six-site mask and spatially centering produces only 4.42% shared energy despite this invariance. This masking convention differs from a VLM with real background tokens.

## Positive identification test

Fit three scalar template amplitudes by least squares to scores centered over the six occupied sites. Use 174 on-axis questions from the first scene bank. Test 1,211 off-axis questions from two independent banks. Only the referent is off-axis held out. Candidate sites may recur. The predictor knows the coordinates and exact candidate family, including frequencies. It ignores the tiny finite-temperature leakage in the shape lookup.

| Actual model | Coordinate-only error | Fourier-only error | ID-only error | Joint error |
|---|---:|---:|---:|---:|
| Quadratic | 0.000013 | .817 | .878 | 0.000013 |
| Fourier | .830 | 0.000007 | .560 | 0.000007 |
| ID | .881 | .560 | <1e−12 | <1e−12 |
| Hybrid | .0685 | .774 | .848 | 0.000013 |

Errors are relative Frobenius norms of held-out centered scores. All choices agree on all 1,211 winners for every model. The joint fit recovers hybrid amplitudes (1.33330, 1.33329, 1.33320), compared with 4/3 each. This is a closed-family functional identification test. It does not identify unique hidden weights, establish what training learns, or infer the algorithm of Qwen2-VL.

## Reproduction

From the repository root with the project environment and plotting helpers installed, run

```bash
.venv/bin/python -m experiments.visual_binding.algorithm_zoo.benchmark
.venv/bin/python -m experiments.visual_binding.algorithm_zoo.identify
.venv/bin/python -m experiments.visual_binding.algorithm_zoo.plot
.venv/bin/python -m pytest -q experiments/visual_binding/algorithm_zoo
```

Files include frozen state dictionaries (weights.pt), natural site tables and mixed finite differences (geometry.npz), per-seed results (runs.json), aggregates (summary.json), the mixture sweep (mixture.json) and held-out predictions (identify.json). The runs use CPU float64. The seeds randomize assignments and prompts, not model training.
