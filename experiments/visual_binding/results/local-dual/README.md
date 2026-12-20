# How much of ordinary spatial selection can local dual frames explain?

We vary the neighborhood used to fit a two-axis reader, then separately measure local matching, natural removal and restoration, and artificial steering. The natural contrasts reuse the 48 grids of native-duality. The single-write tasks use new scenes. Their success rates have different denominators and cannot be subtracted to estimate a causal effect.

## Fit and transfer

![Transfer](transfer.png)

Use the post-rotation key secants in dual-write/motion0_1 through motion7_1, with three distractors, 45 anchors, two directions, one merged patch (28 px) per side. For each of 48 layer–KV groups separately and each anchor p, solve

$$
\min_{U\in\mathbb R^{128\times 2}} \sum_{I,r} \frac{w_p(r)}{2n\sum_z w_p(z)}
\|U^\top J_{K,I}(r)-I_2\|_F^2 + \lambda\|U\|_F^2 .
$$

The Gaussian weights use bandwidths 1, 2, 3, 4 or 6 in patches. Zero uses the nearest anchor with equal weights on ties. Infinity gives the matched uniform baseline. The penalty is 0.01 times mean squared secant norm over the training support per group, fixed across bandwidths. Local weights reduce effective sample size. K includes inverse square-root head scaling. Duplicate each covector across seven query heads and undo the fixed final-position rotation. The matched global fit differs from the historical XY fit in coverage, assignment count and regularization. Historical baselines are shown separately.

For new coordinates, interpolate the fitted frames linearly on a triangulation of the anchor lattice. Clip outside the octagonal hull. The path and endpoint frames for displacement p from center are

$$
A(p)=\int_0^1 U(tp)\,dt,\qquad E(p)=U(p).
$$

Use an equal-weight average over 65 samples including both endpoints. Each frame has two columns. The path command is A(p)p. Target coordinates are supplied explicitly. Local frames across all targets span more than two dimensions. This is a location-indexed dictionary, with no test-time training, receiver gradient or answer selection.

On the cached native-duality movement scenes all 24 assignments at 25 matched anchors pass the positive symmetric-part test for every bandwidth. Eighteen assignments also have shape–color pairs absent from the fit. At zero bandwidth the new-scene gain is 0.00512 per unit stacked Q versus 0.00238 globally. It retains 98.4% of the training gain. Reusing a fixed frame over 8 patches away gives 0% positive versus 100% globally. Distances include repeated pairs and depend on absolute location. The test averages across heads before checking positivity.

Refitting after withholding alternating anchor sites still gives 100% positive at the 12 excluded inner anchors across all scales. With only x ≤ 0 in training, the ten right-side anchors yield 85.8% at σ = 1 and 50% globally. These are held-out anchor centers. Neighboring finite differences can share endpoint images. The sparse and left fits have different training budgets from the main sweep.

For antipodal displacements, compare natural Q changes averaged within KV groups after rotation on the last 16 movement assignments. At σ = 1 cosine is .263 at the endpoint and .496 along the straight path, versus .376 globally. Straight and axis-ordered paths have cosine .987 but relative error .138. This does not establish integrability. The calibrated σ = 2 comparison premultiplies the stored row frame by a smoothed natural pairing matrix using only the first eight movement assignments. Its finite-change cosine is .474 versus .477 without calibration.

## Natural necessity and sufficiency

![Removal and restoration](gap.png)

Every image supplies three peripheral prompts relative to its center prompt. For a target-minus-center difference d use the two-column local frame A and the native-duality reference metric M estimated from 512 balanced images. Project onto its span using

$$
P=A(A^\top M A)^{-1}A^\top M .
$$

In the Q arm clamp L16–27 visual scores to the target baseline plus the indicated edit. Text scores stay live. In the L21 arm pull the two metric-weighted rows back through L22–27 query weights and RMSNorm gains, ignoring the RMS denominator and intermediate nonlinearities. Project orthogonally onto this row space in raw residual coordinates. Apply one last-prompt-token addition after block 21 with all later computation live. This readout subspace differs from the artificial L22-only steering construction.

- Removal subtracts Pd on the target prompt. Loss is measured against ordinary target minus center logits.
- Full removal subtracts d. Restoration adds Pd back to that intervention. Recovery is measured relative to full removal. The separate native condition adds Pd on the actual center prompt.
- Controls remove the equal-norm native remainder, use a random direction in the complement at equal norm, or normalize the removal to 64 Q units or 20 residual units. Q also uses random edits at matched centered score-field norm and a fixed field removal budget of half the native contrast on each receiver.
- The wrong-position control integrates toward the opposite point at σ = 2. The elbow control uses horizontal then vertical segments at σ = 2. The kernel control fits gradients of Gaussian bumps of width three patches at the target and center, using the two score directions separately.
- Q steering on the center prompt uses the geometric command at 150, 300, 450 and 600 units, plus a separate native-field-matched arm. The latter needs receiver information. Per-method gain selection uses accuracy then margin on the first 12 images. The remaining 36 supply 108 test decisions. Other natural metrics use all 48 images. Intervals resample images 4,000 times, seed 2026122001. Bandwidth comparisons on these grids are exploratory.

### How much does the gap narrow?

The baseline target–center margin is 9.585. Full removal gives −4.865 for visual Q and −7.710 for the residual. These rows compare mean margin losses and recoveries to those separate baselines. All counts use the same 144 peripheral questions.

| Site and frame | Loss | Recovered | Correct after removal | Correct after restoration | Equal-norm remainder loss |
|---|---:|---:|---:|---:|---:|
| Q global | 1.74 | 1.15 | 144 | 0 | 5.02 |
| Q path 1 | 2.30 | 1.94 | 144 | 3 | 6.52 |
| Q path 2 | 2.45 | 1.93 | 144 | 4 | 6.21 |
| Q historical XY | 2.33 | 1.47 | 144 | 0 | 6.63 |
| L21 global | 2.51 | 2.49 | 143 | 4 | 2.81 |
| L21 path 1 | 3.81 | 4.27 | 139 | 13 | 3.60 |
| L21 path 2 | 3.48 | 3.74 | 141 | 16 | 3.36 |

The local path at σ = 1 adds 0.56 [0.41, 0.71] logits of Q loss and 1.30 [0.96, 1.62] at L21 relative to the matched global fit. At fixed raw edit norm these differences are −0.04 [−0.20, 0.12] and 0.33 [0.23, 0.43]. At fixed field norm Q loss increases 0.23 [0.05, 0.39]. The L21 advantage over its own matched natural remainder is 0.21 [−0.18, 0.60]. The data support a contribution, with limited evidence for unique necessity. The earlier three-axis L21 readout from native-duality removed 4.52 logits and restored 20 answers. Its rank differs.

On the same 108 held-out questions, path 1 steers 95 from the center at selected norm 600. All 95 remain correct when their natural projection is removed on the target prompt. Adding that natural projection on the center prompt wins zero. Matching the geometric command to the full natural Q difference in centered field norm wins three. Global steering wins 76 at 600 and historical XY wins 93 at 450. At 450, path 1 wins 90. Strong artificial control depends on gain and the historical global baseline remains competitive.

## Single-write behavior

![Single-write sweep](single.png)

Use the transposed L22 query weights times RMSNorm gain, then normalize to a fixed write norm. No score intervention is used in this arm. All questions name the center. Report the winner among six color tokens. Groups 800–811 select gains from 48, 80 and 112 separately per layout and method. Groups 812–847 are held out. The figure fixes norm 80. A direct full-forward check for path0 on groups 812 and 844 matches the cached prefix logits exactly across all three tasks.

After inspecting the sweep, freeze the σ = 1 straight path at norm 80. Groups 848–895 change coordinates and assignments, remove grid lines for corners and use direct single writes. Reuse applies the original command at the new layout without updating its coordinates. Prior R uses the earlier fixed XY and Jacobian radial bias (+0.75).

| Layout | Global | Endpoint 1 | Path 1 | Reuse | Prior XY | Prior R | Path 1 all targets |
|---|---:|---:|---:|---:|---:|---:|---:|
| Corners ±126 px, /192 | 87 | 139 | 187 | 190 | 141 | 188 | 43/48 |
| 20°, 40°, 60° at 153 px, /144 | 80 | 55 | 96 | 88 | 72 | 64 | 11/48 |
| 55, 110, 165 px, /144 | 44 | 16 | 51 | 50 | 46 | 43 | 0/48 |

All ordinary center questions were correct in confirmation. Path 1 selected the near, middle and far ray targets 0, 13 and 38 times out of 48. Same-ray normalized global commands have identical direction. The local path can vary with distance but fails to robustly discriminate radius.

## Reproduce

From the repository root use the existing dual-write, radial-control, native-duality and balanced-key-fields caches. Model Qwen2-VL-7B-Instruct revision eed13092ef92e448dd6875b2a00151bd3f7db0ac. Images are 448 px square. The motion and grid assignment seeds come from dual-write and native-duality respectively. Scene and runtime details are in the raw JSON files. Local frame caches are in output/binding_circuit/local-dual.

```bash
export PYTHONPATH=.
.venv/bin/python -m experiments.visual_binding.duality.local_dual
for stage in single ablation residual confirm
do
  .venv/bin/modal run experiments/visual_binding/duality/local_dual.py::$stage
done
.venv/bin/python -m experiments.visual_binding.duality.analyze_local_dual
.venv/bin/python -m experiments.visual_binding.duality.plot_local_dual
```

Raw runs use the stage names. The corresponding summary files contain per-method outcomes and paired comparisons. Geometry records include transfer by distance, withheld anchors and path diagnostics. Numeric intervals are ordered as estimate, lower and upper 95% bounds.
