# What do higher query components contribute to visual readout?

The strongest effect in this assay is on choosing among objects. Components 5–8 make a sizable contribution to switching the readout from the square to the circle. They also carry size information, but they do not consistently widen the attention footprint. Orientation changes are readily detectable in components 9–16 yet have very little effect on mean attention orientation when replayed on a fixed image.

## Changing the selected object

| Receiver | First 2 | First 4 | First 8 | First 16 | Full minus 5–8 | Full |
|---|---:|---:|---:|---:|---:|---:|
| No competitor | 0 | 16 | 23 | 24 | 20 | 24 |
| Far | 0 | 5 | 24 | 24 | 12 | 24 |
| Same column | 0 | 6 | 24 | 24 | 10 | 24 |
| Same row | 3 | 6 | 24 | 24 | 13 | 24 |
| Both | 0 | 2 | 24 | 24 | 10 | 24 |
| Total | 3 | 35 | 119 | 120 | 65 | 120 |

Entries count destination-color wins out of 24 per row. These are five conditions in the same 24 groups. All 120 native square questions selected the origin, and all native circle questions selected the target. Each projection uses the observed target Q, so the first eight directions are a compression result. These are not the original coordinate-fitted steering axes. The matched random removal for 5–8 retained 120/120 hits. Relative to matched removal, removing 5–8 cost 5.16 target-minus-origin logits [4.10, 6.33] and 4.31 target-minus-triangle logits [3.33, 5.33] in single-competitor conditions. Adding only 5–8 to the origin achieved 19/120 hits. Combining bands matters, and the function is not exclusive to competition. The group sizes and norm budgets differ between bands.

## A query works best with its own competitor layout

We kept the target circle fixed and moved a distractor triangle. In the crossover, both images receive the query from the far scene and then the query from the near scene. When the triangle is near, switching to the near query raises the target-minus-triangle margin by 2.68 logits [2.21, 3.20]. The same switch on the far image costs 1.55 logits [1.18, 1.95]. The difference between effects is 4.23 [3.46, 5.11].

![Near and far receiver effects](competition.png)

On near images the target score changes by +0.18 [−0.05, 0.42] and the competitor score by −2.50 [−2.93, −2.09]. Adding only components 1–2 to the far query gives +0.055 [−0.128, 0.238] in relative margin. Adding 3–16 alone gives +0.94 [0.48, 1.44]. Removing 3–16 from the full edit costs 1.52 [1.06, 2.05] more than subtracting an equally large random perturbation, with 1.33 of that difference attributable to the competitor logit. The remaining directions also matter. These results support conditional discrimination in this setting. They do not establish an exclusive suppression circuit.

## Dense position and footprint changes

The 4,860 native six-color decisions were correct. Averaging over held-out palettes, the centered position prediction score was 58.1% for linear coordinates, 84.2% after adding separate squares, 84.7% with an interaction and 84.7% with separate cubic terms instead of the interaction. The per-palette means use the 56 positions outside the coarse training grid. The within-grid decomposition assigns 81.1% to linear terms, 14.0% to separate squares, 2.2% to other additive terms and 2.6% to interactions. These scores use footprint-averaged Q and a known center. They are not adjacent-edge scores from the earlier experiment.

At 21, 42 and 84 px the mean turns were respectively 111°, 81° and 81° horizontally, and 116°, 85° and 74° vertically. Smaller steps did not yield consistently flatter raw trajectories. A smooth manifold cannot be inferred from the fit to averages. The 21 px stride is smaller than the 28 px merged token pitch.

Components 3–4 carry 48.1% of the linear position term and 38.2% of the separate square term. Components 5–8 carry 36.6% of the large-minus-small change. Components 9–16 carry 26.1% of the horizontal-versus-vertical change and 20.5% of the tilt change. Within 9–16 the held-out paired sign check succeeds on 100% and 97.0% of those two orientation contrasts, respectively. These signals overlap across bands.

![Energy and removal effects](bands.png)

## How much of the attention footprint follows Q?

![Factorial decomposition of attention footprint](crossover.png)

| Contrast | Joint change | Receiver contribution | Q contribution (95% group interval) |
|---|---:|---:|---:|
| Large vs small, px | 1.972 | 1.698 | 0.274 [0.029, 0.521] |
| Horizontal vs vertical | 0.257 | 0.257 | −0.0008 [−0.0046, 0.0030] |
| +45° vs −45° | 0.469 | 0.467 | 0.0023 [0.0003, 0.0045] |

Changing only Q transferred little of the attention orientation despite the reliable activation contrasts. Size showed an interaction. Transferring the large object's Q increased local spread by 1.23 px on small objects but decreased it by 0.69 px on large ones. The mean Q effect was +0.44, +0.27 and −0.22 px across 70, 84 and 98 px apertures. This does not support a context-independent zoom control. The findings apply to the measured average of attention distributions. They do not rule out larger, opposing changes in individual heads.

On the medium-circle receiver the large-minus-small Q contrast gave −0.19 px [−0.53, 0.16] in local spread. Relative to matched removal the contribution from 5–8 was −0.47 px and from 9–16 was +0.33 px. The opposing signs and the receiver interaction argue against assigning a single zoom function to either band. Horizontal and tilt edits each changed their respective normalized second moments by less than 0.002 in absolute mean on this fixed receiver.

## Experimental scope

We used Qwen2-VL-7B-Instruct at revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`. The frozen components are left singular vectors of the 43,008 by 384 matrix of signed, uncentered native increments from [the earlier 3 × 3 motion study](../2026-12-14-native-query-rank/README.md), using all 16 archived scene groups. Each increment stacks the final prompt token's pre-mRoPE Q from 28 heads in decoder blocks 16–27. The new scenes did not enter the fit. Component number indicates variance order in that archive. It does not denote polynomial degree or a particular model layer. The remainder above 16 includes 42,992 dimensions.

![Examples of the two scene families](stimuli.png)

These are actual rendered model inputs from group 2. The competition target is the circle, the origin is the square. The lower row shows five of 15 footprint conditions. All images are 448 px square. There are no grid lines.

### Position, size and shape

We varied both coordinates from −84 to +84 px in 21 px steps relative to image center. All 81 positions were crossed with radii 18, 26 and 34 px, a circle and ellipses at 0°, 90°, +45° and −45° in screen coordinates. Ellipse semiaxes are 1.5 and 1/1.5 times the radius, preserving continuous area within size. Rasterization introduces small differences. Each of four palettes holds target color, two distractors and background fixed. The prompt asks for the oval's color throughout. These 4,860 images contain four palette groups, not 4,860 independent scenes.

Each contrast holds other factors fixed. We compared adjacent positions, largest versus smallest size, horizontal versus vertical elongation, and +45° versus −45° tilt. For each band we divided pooled projected squared change by total squared change within palette and then averaged the four fractions. Band sizes differ, and overlapping information across bands is possible. For a sign check we used the average paired change at 25 coarse positions in three palettes to score paired changes at the other 56 positions in a fourth palette. We rotated the held-out palette. A positive inner product is a hit. This uses both endpoints and does not decode attributes from one image.

For coordinate prediction we averaged Q over the 15 footprints at each position and subtracted the same palette's center. Each fit uses the 5 × 5 coarse locations in three palettes. We report mean held-out energy explained across the four tests on unseen positions and palettes (one minus squared error over squared centered change). The reference center is given. The separate decomposition of the centered 9 × 9 grid uses orthogonal linear, centered square, remaining additive and interaction terms. It is descriptive and uses the full grid. For turns we compare consecutive increments along rows or columns centered on the central coordinate. The strides are 21, 42 and 84 px. These are sampled turns, not differential curvature. Patch phase and rasterization remain possible confounds.

### Competition and causal tests

We sampled 24 paired scene groups with seed 2026121403. Each group fixes the circle and square 112 px apart horizontally or vertically. The third object is absent, a far triangle at offset (±128, ±128), or a triangle 84 px from the target in its column or row. The dense condition adds both a triangle and a diamond. The single-competitor comparisons keep identities, colors and prompt fixed. All masks are checked for overlap and clipping. Positions and colors can repeat across groups.

For binding we transfer the measured change from a square question to a circle question into the square receiver on the same image. Only visual-edge query scores at the last prompt token are replaced. The full contrast includes a change of referent, not just position. We also compare queries for the same circle across layouts. For size, elongation and tilt we transfer both donor endpoints to the same medium circular target in each group. Other image content and the question are fixed. We use cumulative projections, single-band additions, removal of each band from the full endpoint and equal-norm Gaussian subtraction in the complement of both the first 16 directions and the measured residual. Norms are matched before BF16 rounding. Self-Q must reproduce native candidate logits exactly, and the repeated full endpoint must match. Results use six candidate colors.

A further crossover was added after early fixed-receiver observations. We replay each endpoint Q on both endpoint images, preserving the same question. For competition we move the same triangle from far to near, keeping the circle prompt, and average row and column effects within group. The Q contribution is the average of the two within-image second-minus-first Q effects. The receiver contribution is the average of both within-Q image effects, including visual keys, values, text scores and any other live computation. Their sum is the joint endpoint contrast. This decomposition does not isolate K from V. Crossover controls remove components 3–16 or a matched perturbation outside the first 16.

For shape, attention mass is averaged over heads and layers, normalized over token centers in a fixed 84 px disk around the target, then centered at its local centroid. Size is the square root of covariance trace in pixels. Elongation is horizontal minus vertical variance divided by trace. Tilt is twice the xy covariance divided by trace. The 70 and 98 px disks are sensitivity checks. For competition, fractional object masks weight the unnormalized visual attention. Intervals resample 24 scene groups 10,000 times. All comparisons are exploratory, without multiplicity adjustment. We do not infer a dedicated feature from a single contrast.

## Reproduction

[Dense collection](https://modal.com/apps/cnwangyuhan/main/ap-Gl91MeWrlMvbSiHZ7CNsLH) · [Band interventions](https://modal.com/apps/cnwangyuhan/main/ap-rHZWuosLelXm3mVwKFhIRd) · [Crossover](https://modal.com/apps/cnwangyuhan/main/ap-MBzxIHKHx2AFTLges4gvhs) · [Metrics](metrics.json) · [Driver](../../spectral/query_function.py) · [Analysis](../../spectral/analyze_query_function.py)

Use the same archived native-query-translation inputs. Run from the repository root. The first three commands use Modal with the existing read-only model cache. The first two skip previously saved NPZ shards by index. Use a fresh output directory for a changed protocol. The third replaces the crossover files. The local working directory is `output/binding_circuit/query-function/`. The dense and band jobs reported timeouts fetching final logs after saving all shards. All 52 NPZ shards were decoded and analyzed, and the GPU apps completed.

```sh
.venv/bin/modal run -m experiments.visual_binding.spectral.query_function::dense
.venv/bin/modal run -m experiments.visual_binding.spectral.query_function::intervene
.venv/bin/modal run -m experiments.visual_binding.spectral.query_function::cross
.venv/bin/python -m experiments.visual_binding.spectral.analyze_query_function
.venv/bin/python -m pytest -q experiments/visual_binding/tests
```
