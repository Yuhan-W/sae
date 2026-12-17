# Reproducing the distance and bearing diagnostics

[Results and decision](../results/2026-12-17-distance-bearing/README.md) · [Frozen protocol](protocol.md) · [Provenance and budget](../results/2026-12-17-distance-bearing/metrics.json)

The arm can rotate freely. What happens to its predicted reach margin when the button moves **along** a ray, **around** the pin, or both? Panel A compares equal displacements. Panel B compares two paths to the same endpoint with a fixed horizontal offset. Each has its own 240 scenes. These are new panels. The [earlier training-size study](../results/2026-12-17-phase1/README.md) also used the names A and B for different scenes.

## Offline checks

Run from the repository root with Python 3.10 or newer, NumPy, SciPy and Pillow. The local full raster replay used NumPy 2.2.6 and Pillow 12.3.0. Pytest is needed for the fixtures and Matplotlib for plotting. These commands use no GPU, weights, school account or prior data archive.

```sh
python -m experiments.affordance.polar.verify
python -m pytest -q experiments/affordance/polar
python -m experiments.affordance.polar.verify --pixels 4
python -m experiments.affordance.polar.plot output/q4-polar
```

The [verifier](verify.py) regenerates the 480 scenes from their seeds, checks prompt texts and case-specific scores, verifies the blank cache and rebuilds all nine tables. It checks exact hashes for the released inputs and compares the rebuilt numerical entries with absolute tolerance 2×10⁻⁸ or relative tolerance 2×10⁻⁹. A separate scalar calculation checks both primary estimates and their intervals from the unrounded margin levels, using pair differences within each stratum to calculate sampling variance.

| Panel | Signed difference in mean squares | Estimate, px² | Pointwise 95% interval |
|---|---|---:|---:|
| A | Angular response minus radial response | −129.60 | [−142.82, −116.38] |
| B | Coupled change error minus fixed-ray change error | −31.06 | [−42.39, −19.72] |

The optional `--pixels` pass rerenders all levels in memory, including two distinct blank backgrounds. It checks the recorded hashes of RGB values, masks, centroids and edits and reconstructs [4,560 button steps](../results/2026-12-17-distance-bearing/raster_steps.csv). The argument sets the worker count. Exact raster hashes can depend on library versions. The [plot command](plot.py) draws both figures in a new output directory. The geometry panel uses two fixed scene IDs. The results chart reads the overall and per-scene tables.

## Data guide

The [tables](../results/2026-12-17-distance-bearing/tables/) use `gid` as the scene key and `level` for an image within a scene. Panel A has 19 levels per scene and B has 14. In each panel a blank has no true margin. The mirror inherits its reference margin.

| Files | Contents |
|---|---|
| [design](../results/2026-12-17-distance-bearing/tables/design.csv) and [nuisance](../results/2026-12-17-distance-bearing/tables/nuisance.csv) | Scene parameters, rejection counts, arm and button angles, and balance of nuisance assignments. |
| [levels](../results/2026-12-17-distance-bearing/tables/levels.csv) | Four raw margin predictions in pixels, ground truth, two Yes-minus-No log probabilities, their mean and the two candidate masses. Clip each margin level to ±64 px before computing the primary contrasts. |
| [surfaces](../results/2026-12-17-distance-bearing/surfaces.csv) and [prompt trace](../results/2026-12-17-distance-bearing/prompt_trace.json) | An additional export keyed by scene, level and order. The four case-sensitive log probabilities correspond to `yes`, `Yes`, `no` and `No`. A cache flag marks a repeated blank. Forward presents Yes first. Reverse presents No first. |
| [all](../results/2026-12-17-distance-bearing/tables/all.csv) and [groups](../results/2026-12-17-distance-bearing/tables/groups.csv) | Summary statistics and within-scene contrasts. Use `n120_arm_to_radial` and `clipped` for the primary fit. Average steps within a scene before averaging scenes. Unavailable quantities are empty. |
| [strata](../results/2026-12-17-distance-bearing/tables/strata.csv) and [crossing](../results/2026-12-17-distance-bearing/tables/crossing.csv) | Descriptive subsets, including edits that change reach status. Restricted summaries do not use the full-grid interval. |
| [answer](../results/2026-12-17-distance-bearing/tables/answer.csv) and [clipping](../results/2026-12-17-distance-bearing/tables/clipping.csv) | Option-order sensitivity, candidate mass and clipping by level. Only one question template was scored on these scenes. |

## Source and limits

The [design](polar_design.py), [raster checks](polar_raster.py), [readiness checks](polar_ready.py), [capture](polar_capture.py), [export](polar_export.py), [contrasts](polar_metrics.py) and [table builder](polar_tables.py) retain the bytes recorded in the GPU run, as does the protocol. The [unit tests](test_polar.py) load the deterministic roster from the offline verifier in place of the full prior-archive audit. The [raster measurements](raster_checks.py) and plotting routines were adapted to read from this checkout. The manifest separates the original source hashes from the files used here.

The original run also checked prior geometry, 2,970 previous RGB hashes, the full token schedule, historical parity and all 480 feature shards. Four example feature shards were checked again locally. Those checks require the original archives. The [Phase 1 source notes](../phase1/README.md) identify the pinned Qwen2-VL backend and its differences from the current shared module. Historical acquisition entry points require the frozen archive layout, exact environment, launchers, processor, model and coefficients. Those inputs and machine-specific tooling are outside Git.

This is an offline reconstruction of one recorded run. The panels support diagnosis only. The two official tests remain sealed and the intervention criteria are unchanged.
