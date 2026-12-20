# Can spatial smoothness recover an address from keys alone?

The trained checkpoint yields a four-dimensional readout with strong coordinate transfer on moving objects. Its raw query vectors overlap weakly with natural Q. Recovering the function and recovering its implementation are distinct tests.

![Shared and moving-object maps](modes.png)

## P0-2. Label-free directions, three different evaluations

Reuse the [matched collection](../functional-geometry/run.json), including its eight fit and 16 held-out assignments, all 81 positions per assignment and 48 layer–KV groups. The same split applies to random seeds 2026122201–03. The basis construction sees only centered post-rotary visual keys F (256 by 128, scaled by inverse square root of head width), image boundaries and the four-neighbor patch graph. No prompts, positions of objects, coverage masks, gradients, queries or answers enter the eigensolver or pooling. Image distribution and the choice to investigate four dimensions reflect the earlier experiments.

Let D stack the 480 horizontal and vertical edge differences times the square root of 256/480. For each group solve

$$
R v=\lambda Gv,\qquad R=\mathbb E[F^\top D^\top DF],\qquad G=\mathbb E[F^\top F].
$$

Whiten with the positive definite G, take the four lowest eigenvalues and verify unit G Gram. [Twelve individual directions](local.png) show the first L22 group. To obtain just four global commands, concatenate the 48 sets of four mean response maps as 192 columns. Take their four leading right singular vectors and use their coefficients to combine the corresponding directions within each group. The resulting four columns have 48 blocks, duplicated over the seven heads for raw-vector comparisons. The figure shows additional singular directions for inspection. Mean maps and object scores sum signed responses across groups. Signs follow the largest absolute training mean pixel. Orientation within the span is not identified.

The gain control selects four leading G eigenvectors. The random control uses one seeded orthogonal frame in whitened coordinates. Both use the same normalization and pooling. A sensitivity run starts from 12 smooth modes per group. [Metrics](smooth.json) include global readouts of sizes 2, 4 and 12 and the four-dimensional coverage within each KV group. Each model NPZ contains the learned blocks, test mean maps, and test maps for each group's first 12 smooth modes.

| Readout on trained model | x | y | x² | y² |
|---|---:|---:|---:|---:|
| Mean patch field coverage |.688|.979|.571|.690|
| Correlation using fit patch coordinates only |.985|.991|.767|.682|
| Object response subspace coverage |.985|.995|.921|.916|
| Median local group coverage |.966|.982|.780|.859|
| Object calibration, held-out score |.984|.995|.915|.915|
| Same calibration, gain control |.460|.904|.628|.566|
| Same calibration, random control |.300|.887|.690|.469|
| Same calibration, 12 local smooth modes |.926|.993|.947|.833|

Coverage is the squared projection fraction onto a span evaluated on the indicated samples. It allows post hoc mixing. Patch calibration regresses centered coordinate maps at patch centers on the four fit mean fields, then correlates predictions with actual held-out object positions. This step uses grid coordinates but no object labels in fitting. Object calibration fits a linear map using donor object positions and masks and measures one minus normalized squared error on unseen assignments. All object scores subtract each trajectory's mean. This tests relative variation within trajectories. The four individual modes are mixtures. In particular the first trained mode has correlation −.96 with y.

Random models retain strong vertical transfer (.982–.989 calibrated y) and almost no horizontal transfer (.000–.007 calibrated x) under this selection. This concerns the smoothest subspace, not the availability of x elsewhere in K. Under this same evaluation the smooth span captures 93.9–99.1% of motion and 95.4–99.2% of referent basis object-response variation, and 98.9–99.4% for the prior derivative dual. For referent directions the raw projection fractions are only .015, .013, .008 and .030, and the full head-preserving score metric yields .168, .239, .252 and .218. No steering performance follows from pooled agreement.

## P0-1. Sign cancellation

For each basis, decompose coefficients in the fit G eigenvectors ordered by decreasing gain. On all 1,296 test fields measure pooled gradient energy divided by pooled centered energy. The independent sign control keeps coefficient magnitudes, using the exact ratio of expected energies (diagonal terms), not the average of random ratios. Shared uses the test mean field. Varying subtracts its second moments. The [band matrix](interference.png) shows gradient contributions divided by the sign-null gradient energy. All nine entries sum to the actual gradient ratio. The diagonal includes within-band interactions.

| Actual roughness / sign control | Full | Shared | Varying |
|---|---:|---:|---:|
| Motion |.786|.761|.864|
| Referent |.753|.735|.839|
| Derivative dual |.684|.581|.857|

All eleven individual directions are smoother than their sign controls on full fields. For reference, using only ranks 1–4, 5–12 or 13–128 gives 1.048, 1.076 and 1.454. The negative cross contribution between the first two bands is about 11% of null gradient energy. This is a geometric observation. It cannot establish optimization for smoothness during training.

## P0-3. Matching Q to an image

Center Q within each movement trajectory. Compare paired energy ratios with the exact average numerator and denominator over the other 80 images in that trajectory. Project Q onto the four physical features separately within trajectory to separate fitted variation and residual. This is descriptive. Bootstrap 16 assignments 3,000 times, seed 2026122501. Trained matched roughness changes by −7.81% [−8.51, −7.11] for total variation, −7.88% [−8.62, −7.13] for the fit and +0.08% [−0.95, +0.99] for the residual. Random total changes are below 0.1% in magnitude.

The 96 new switch images use within-image centered Q, with the fit excluding each tested four-image layout. Compare each K to all 92 other-layout fields. Total roughness is 1.311 matched versus 1.370 shuffled. Predicted variation gives .763 versus .818, residual 1.419 versus 1.431. Both tests break physical correspondence when shuffling. The reduction can reflect position matching alone. A fixed direction on the same image multiset is invariant to permutations in pooled energy by construction.

## Reproduction

From repository root with the original run volume and local matched and switch extracts. The remote step fetches 96 stored records, accumulating float64 moments and independent pairing diagnostics. The next steps use local caches. No fresh forward or intervention.

```sh
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/spectral/smooth_keys.py::collect
.venv/bin/python -m experiments.visual_binding.spectral.smooth_keys
.venv/bin/python -c 'from experiments.visual_binding.spectral.smooth_keys import plot; plot()'
```
