# Spatial matching across key ensembles

## Main result

**Position functions transfer to photographs.** Four functions learned on synthetic scenes come within half a percentage point of the best four fitted to each of 48 COCO photographs, on average.

| Mean share of score energy on photographs | Qwen2-VL | LLaVA-1.5 |
|---|---:|---:|
| Four functions learned on synthetic scenes | 95.21% | 92.95% |
| Best four functions for each photograph | 95.49% | 93.41% |
| Mean gap, percentage points | 0.28 | 0.45 |
| x, y, x², y² | 94.63% | 90.35% |

**Responses are approximately additive in target position.** Interactions between the axes carry a small share of score energy.

| Share of score energy | Qwen2-VL, synthetic | Qwen2-VL, photographs | LLaVA-1.5, synthetic | LLaVA-1.5, photographs |
|---|---:|---:|---:|---:|
| xy | 0.71% | 0.55% | 0.94% | 0.97% |
| Other interactions | 3.06% | 2.43% | 4.38% | 4.22% |
| All interactions | 3.8% | 3.0% | 5.3% | 5.2% |

The first table uses `stacked`, which pools trajectories within each photograph. The second uses `parts`, which averages ratios over the 16 test trajectories. Both are defined under [Definitions and output keys](#definitions-and-output-keys).

## Run

The two NPZ files are local intermediates. The first command below that runs Python regenerates them for plotting and the kernel atlas. Checksums are in [the local inventory](../local-artifacts.sha256).

Run from the repository root with the [joint spectrum](../joint-modes/README.md) and [pilot](../natural-pilot/README.md) caches present.

```sh
export VECLIB_MAXIMUM_THREADS=4
.venv/bin/python -m experiments.visual_binding.natural.kernel
.venv/bin/python -m experiments.visual_binding.natural.plot_kernel
```

## Definitions and output keys

We retain the original 8 donor and 16 held-out synthetic trajectories, each centered over 81 positions. The synthetic test key metric averages the held-out fields. The COCO metric averages all 48 pilot fields. These comparisons hold motion queries fixed. Both metrics accumulate squared centered scores separately across heads before summing. The 96 pilot shard hashes and frozen Motion directions are checked against prior artifacts.

- **parts** in each model JSON contains 16 × 3 × 5 energy fractions. For each test trajectory Q (positions in columns), evaluate trace(P QᵀGQ) / trace(QᵀGQ) with the identity, synthetic test and photo metrics. P selects orthogonal functions on the target grid with dimensions 2, 2, 1, 12 and 63. They represent linear, separate centered squares, xy, remaining additive and remaining interaction terms. We verify projector ranks, idempotence and total coverage. Figure means weight trajectories equally.
- **metrics** contains the 4 × 4 Motion Grams in synthetic and photo metrics. **eigen** gives generalized eigenvalues of photo relative to synthetic. They refer to optimized combinations of directions. **dist** compares all 3,240 distinct pairs on the held-out mean trajectory. The error uses optimal global scaling and divides by the photo distance norm. Within-distance correlation first removes both means grouped by squared physical separation. **cc** compares leading four position eigenspaces of the two mean-trajectory Grams.
- **stacked** gives one row per photo. We learn the leading four position functions on the donor mean trajectory in the synthetic donor metric. On each photo we stack the 16 held-out trajectories before evaluating energy by a single right projection. Columns give frozen coverage, optimal four-dimensional coverage fitted on that photo, and fixed polynomial coverage. **share** repeats this after averaging queries first. The latter removes trajectory-specific variation. These tests use a common position coordinate across trajectories. They differ from global query-space projection and from natural question switching.
- **raw** and **response** store 48 × 2 × 5 × 4 derivatives under each native prompt's visual-conditional softmax. Columns perturb the four standardized synthetic Motion directions. Rows use patch centers in [-1,1] including padding. Raw outputs are x, y, x², y², xy. Centered outputs replace the final three by within-head variances and covariance. Compute covariance with the score increment in each head, then average over heads and prompts. A finite difference checks the first command on photo zero. Displayed numbers are multiplied by 1,000. These are local derivatives with fixed keys and no downstream propagation.
- **similarity.json** compares synthetic object-patch kernels. Each 81 × 81 matrix crosses queries at one target position with object keys from another position in the same assignment. We double-center, average signed scores over heads, and compare models by Pearson correlation on the 16-assignment mean and separately per assignment. Residual removes the full projected four-by-four block before excluding the diagonal. Within-distance subtracts the mean over all pairs at each physical separation. These are descriptive checks of common structure under a common stimulus design.

The NPZ files contain crossed matrices, distance matrices and mean-trajectory photo Grams. The photo analyses reuse a selected pilot. No new inference, independent photo replication or answer intervention was performed.
