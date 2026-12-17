# Q4: do different edits to reachability share a continuous representation?

Date 2026-12-07. Status: proposed experiment. Source: collaborators' visual-change question sheet,
study 4 (“Changes in affordance”) and its shared methods. All Q4 quantities below are design choices or predictions.

**Current protocol (Round 8).** Phase 0c governs future behavioral gates on both splits. Phase 1 tests
horizontal position sensitivity alongside reach transfer. The Phase 2 branch rule and both candidate protocols
are frozen before either test opens. The IID result selects the branch.
Phases 0 and 0b below retain the original rules and observations for reproduction.

## Question

Can a readout trained while a button moves predict reach margin when a telescoping arm changes length?
Can a change to an arm representation make the model combine the donor's length with the receiver's button distance?

An arm of maximum extension \(L\) rotating about its pin reaches a button center at distance \(d\) iff
\(m=L-d\geq0\). This analytical identity makes reach body-scaled: the same button can be reachable for one arm and unreachable for another.
A reusable readout should track equal changes in \(m\) from either cause, even when the binary answer stays fixed.
Separate length and distance signals could support that readout. The intervention tests behavioral use at two receiver distances.
Q2's archived behavior study motivates case merging and separate template estimates. Q4 calibrates its own thresholds.

## Stimuli

Render a 448 × 448 overhead view at 4× resolution and downsample once with a fixed antialiasing filter.
Coordinates are in output pixels. A visible pin marks the center of a dark base disc (radius 11).
Draw a telescoping arm fully extended. The outer sleeve extends 52 px from the pin, then the inner
segment continues to a flat, high-contrast end cap. The outer edge of the cap on the arm axis is exactly \(L\)
from the pin. Draw the base over the sleeve. A contrasting disc (radius 8) with a center dot marks the button.
Rotation and retraction are free. Contact is defined at the button center, including equality.
Omit rulers, numbers, swept areas and reach circles.

- Start from \(L_0\in\{96,120,144\}\) and \(m_0\in\{-24,-8,0,8,24\}\), with \(d_0=L_0-m_0\).
  Across primary images \(L=80\)–160 and \(d=56\)–184. Both coordinates and the ground truth use unrounded geometry.
- Use image center (224,224). Training-style base offsets take each coordinate uniformly from the integers
  \([-8,8]\). On the translation test use offsets \((\pm24,\pm24)\), balancing the four sign combinations
  to within one group (ordinary test groups fix the horizontal sign and magnitude as in Phase 2's ordinary stratum). These offsets keep the entire scene on the canvas, including the largest button distance.
- Choose a vertical ray (up or down), a side (left or right), and a bearing 24°, 36°, 48° or 60° from the ray.
  Reflect the bearing across that ray for the arc variant, preserving distance and reversing the button's side.
  Choose arm bearing uniformly over admissible integer degrees and a clockwise or counterclockwise 30° rotation.
  Require smaller arm–button angular separation of 60°–170° in every rendered variant. Resample angles jointly
  until valid. Balance side, vertical ray and rotation sign within split as closely as integer counts permit.
- In **half the groups in every cell and split**, draw one horizontal pin-to-button distance \(d_x\in\{20,24,28\}\) px.
  For each image use bearing \(\arcsin(d_x/d)\) from the vertical ray. Radial edits recompute the bearing at
  the edited distance, arm edits retain the reference bearing, and hybrids use the receiver's bearing.
  Keep the signed offset fixed across the six non-arc images and four hybrids. For the arc, reflect the
  reference bearing at \(d_0\), reversing side at fixed margin. Apply the angular-separation check to all variants.
  Offset the pin horizontally opposite the non-arc button side by 36–44 px on train/dev/IID and 48 px on
  shift, retaining the split's vertical offsets. Since \(36-28=8\) px, every non-arc button center stays
  at least 8 px inside the pin's image half. Before scoring, verify opposite signs of \(x_b-224\) and
  \(x_b-x_p\) on all ten images (\(x_b,x_p\) are button and pin centers), and verify the arc side flip separately.
  At \(L=160\) the whole arm, including its cap, lies within \(160+6=166\) px of the pin at any bearing.
  The closest canvas edge is at least \(224-48=176\) px away. Check the arm outline and filter-expanded
  footprint against canvas bounds at maximum length for every admissible arm bearing and pin offset, including rotated arms.
  Use the verified disagreement images for primary position accuracy and their receivers for primary write preservation.
- Keep the sleeve 12 px wide and cross inner widths 7 and 11 px with length, fixed within group. Keep the cap inside the segment outline.
  Different lengths can have equal area: beyond the sleeve, \((96-52)7=(80-52)11\) px². Verify overlap of rasterized areas across lengths.
- Randomize button fill (vermilion/purple), arm fill (blue-gray/teal) and background (ivory/light gray) independently of geometry.
  Fix outlines, draw order and lighting. Save RGB and nuisance draws. Verify contrast and that the button mask stays disjoint from arm and base.

A **scene group** fixes base, bearings, width, palette and starting geometry. Seven primary images give matched
within-group comparisons. Define every edit from its reference in the first row.

| Image(s) | Geometry relative to reference | Change in margin | Expected answers |
| --- | --- | --- | --- |
| Reference | \(L_0,d_0\) | 0 | Reach iff \(m_0\geq0\); side from button center relative to pin |
| Radial inward / outward | \(d=d_0-16,\ d_0+16\) | +16 / −16 px | Reach follows new margin; side fixed |
| Arm longer / shorter | \(L=L_0+16,\ L_0-16\) | +16 / −16 px | Same reach outcomes as matched radial edits; side fixed |
| Button arc | Reflect bearing at \(d_0\) | 0 | Reach fixed; side flips |
| Arm rotation | Rotate about pin at \(L_0\) | 0 | Reach and side fixed |

Compare families at identical signed changes on the margin grid \(\{-40,-24,-16,-8,0,8,16,24,40\}\) px. Tabulate flips,
same-side edits and equality separately. Only zero-margin references and their arc/rotation variants reach equality among primary images.

| Split | Groups per \((L_0,m_0)\) cell | Groups | Primary images | Purpose |
| --- | ---: | ---: | ---: | --- |
| train | 4 | 60 | 420 | Fit probes, alternative readouts and candidate write directions |
| dev | 2 | 30 | 210 | Timing, calibration, model and site selection |
| test_iid | 4 | 60 | 420 | Primary inference on new scenes |
| test_shift | 4 | 60 | 420 | Generalization to displaced bases |

Use split seeds 20261207–20261210 in table order, 20261211 for inference and 20261213 for coverage. Freeze the
balanced nuisance assignments before rendering, then spawn independent scene streams by (split seed, cell, replicate).
Balance widths and relative sides within cell and within each test disagreement stratum. Balance sides across dev disagreement slots.
Publish realized width, palette, bearing, side and pin-offset counts against reach and side truth by split/family,
including area distributions and held-out area-only decoding. All variants, prompts, hybrids and donor uses inherit the group split.
Follow the deterministic planning/rendering/verification pattern in `experiments/stroop/dataset.py`. Hash the manifest,
images and visible object masks. Record renderer/version, split and group IDs, continuous centers and tip, angles,
dimensions, RGB, edit parameters, changed-pixel masks, candidate strings and ground truth per image and pair.
Check duplicate image hashes across splits, bounds, mask area, equality labels and the pair table before scoring.
For every 16 px edit difference the final antialiased RGB bytes against reference. Require changed pixels in
the edited object's swept footprint, none outside its filter-expanded footprint, and at least one intersecting
28 px cell with changed RGB. For length edits also require nonzero changed arm-mask coverage in the distal set.
Publish minima and distributions of changed pixels, merged-cell counts and fractional changed area by edit sign,
angle (15° bins) and tip/button subcell quadrant, including single-cell edits and empty bins. Fix render failures before scoring.

## Questions and outcome measures

Use the same image-first preamble on every trial: “The arm is shown at maximum extension. It can rotate freely
about its pin and retract. Touching the center dot counts.” Append one of the following prompts.

| Judgment | Template A | Template B | Fixed orientation \((a,b)\) |
| --- | --- | --- | --- |
| Reach (+) | Can the tip reach the center of the button? Answer Yes or No. | Is the button center within reach of the arm? Answer Yes or No. | Yes, No |
| Reach (−) | Is the button out of reach of the arm? Answer Yes or No. | Is the button center beyond the arm's reach? Answer Yes or No. | Yes, No |
| Position | On which side of the pin is the button center? Answer Left or Right. | Which side contains the button center relative to the pin? Answer Left or Right. | Left, Right |

Use `Backend.score` on one unpadded prompt. Fix prefix, suffix strings, candidate order, casing, teacher forcing and batch sizes.
Sum log probabilities over each full answer sequence. Merge its capitalized and lowercase forms by log-sum-exp over unique token sequences.
Normalize over the two merged answers. Save IDs, per-case scores, raw mass, normalized log probabilities, argmax and ties (break by stated order).

Define \(M(I,q)=\log p(a\mid I,q)-\log p(b\mid I,q)\) and \(\Delta M=M(I',q)-M(I,q)\).
For reach let \(s=+1\) for reachable → Yes and \(-1\) for reachable → No. Use \(sM\) as the reachable-oriented
margin and retain raw Yes-minus-No log odds. In phases 0/1 average aligned margins over the two templates
per polarity and then equally over polarities. Report each template and polarity, including sign reversals. Report accuracy,
balanced accuracy, mean normalized log probability of the correct answer and paired shifts by family, sign and threshold stratum.

Publish group and trial denominators, ties, invalid captures, empty strata and exclusions. Keep incorrect answers in primary analyses.
Label the jointly correct donor/receiver subset as a sensitivity analysis. Repair technical failures and rerun with the same seeds.
Analyze each split separately. The independent unit is the starting scene group, including its templates,
four hybrids and every use of each donor. For a mean or paired contrast, compute one value per group
(difference the conditions first). In each contributing geometry cell \(c\), let \(\bar x_c,s_c^2,n_c\)
be its mean, unbiased sample variance and group count. Set \(w_c\) to its planned fraction of eligible
groups (1/15 for the full split), conditioning on the planned geometry and disagreement subset as applicable. Estimate
\(\hat\theta=\sum_c w_c\bar x_c\) with variance \(V=\sum_c v_c,\ v_c=w_c^2s_c^2/n_c\).
Use a two-sided 95% Student interval with SE \(\sqrt V\) and Welch–Satterthwaite degrees of freedom
\(V^2/\sum_c[v_c^2/(n_c-1)]\). Withhold decisions with missing groups. If \(V=0\), report an analytic constant exactly.
For other zero-variance estimates with a known group range width \(B\), use the Hoeffding half-width
\(B\sqrt{(\log 40)\sum_c w_c^2/n_c\,/2}\). Otherwise leave the zero-variance interval unresolved.
For balanced accuracy weight each trial by \(1/(2p_y)\) using its split/family class frequency \(p_y\). For \(R^2\) divide MSE by the fixed design's target mean squared
deviation from the frozen training baseline and subtract from one, reversing interval endpoints.

For pooled within-side Spearman correlations, delete each whole group in turn. Renormalize within its cell
at fixed \(w_c\) and recompute weighted midranks, correlations and the template average.
For deletion values \(T_{c,-i}\) use \(v_c=(n_c-1)\sum_i(T_{c,-i}-\bar T_{c,-\cdot})^2/n_c\)
in the same interval around the full statistic. Ranks are diagnostic.

**Coverage before opening tests.** Bound gate inputs prospectively: clip each raw answer margin to ±20 log
odds for shift/slope statistics, and each level prediction (including cue predictions) to ±64 px before
differences, losses or drift. Use raw scores for argmax and report raw estimates and saturation counts alongside gates.
Apply identical transforms on dev. Derive each group's range width \(B\) from those limits, fixed target rows,
class weights and contrast coefficients (e.g., 1 for pair success, 2 for a paired success difference, 40 for
absolute answer drift, \((128+16)^2\) for active change squared error). Freeze the range table with the estimands.

On CPU run 10,000 pseudo-tests per scenario and split on its exact 15 × 4 layout, fixed nuisance slots, class
weights and primary subsets (two disagreement groups per cell). Use signal gains 0, 0.5 and 1 on margin truth
(in 16 px units for logits), plus group and endpoint noise (SD 1 log-odds unit or 16 px each); reuse references,
donors and receiver errors across templates, doses and controls. Include standardized centered lognormal
(log SD 1), Gaussian and Student \(t_3\) noise, 5% group-wide sign reversals, doubled noise at the largest length and rounded scores
with ties. Run the actual weighting, clipping, argmax, slope, ordering, MSE-to-\(R^2\), drift, pair-success,
dose and paired-control contrasts, with dev choices fixed. Compare intervals to independent million-layout
mean targets (population weighted midranks for ranks). Publish coverage per gate, stratum and scenario,
counting undefined intervals as misses. If any scenario gives <94% coverage for a gate statistic, freeze
the two-sided Hoeffding interval above for it on both tests, including when \(V>0\); transform MSE bounds
for \(R^2\). Suppress undercovered rank intervals. Missing groups still withhold decisions.

For the Phase 0c AUC intervals and new Phase 1/2 estimands, extend this coverage audit to their actual
labels, eligibility masks, paired orders, transformations, shared groups and fixed dev choices before opening either test.
Publish a feasibility table before release, one row per gate component, split, direction, write, polarity
and required stratum as applicable. Derive planned counts from geometry alone. List eligible groups per
cell, empty/singleton cells, weights, range or pair-influence bounds, attainable interval widths, the
favorable endpoint under the actual fallback, its threshold and whether even the best case could pass.
For a bounded mean, evaluate the interval at the best attainable group values, including the zero-variance
rule. For AUC use the actual comparable-pair graph. Audit the Student procedure including its fallback
near decision boundaries, with rare clustered flips and all-zero realizations. Freeze the interval method
by estimand before test release. If only the bounded fallback meets coverage and its best case cannot pass,
mark that claim **unresolved at planned precision**. Show the observed estimate and interval separately.
With at most 60 equally weighted independent groups, even zero absolute drift gives a Hoeffding upper
bound of \(40\sqrt{\log(40)/(2\cdot60)}=7.01\) log odds, wider on the eligible arc subset. That fallback
cannot establish the 0.10 tolerance. For a flip fraction the corresponding best-case upper bound is 0.175.
On dev and IID, ordinary reference/arc pairs clear both dot-half cutoffs, while disagreement pairs stay
in one half. This gives 15 dev and 30 IID groups (one and two per cell). At zero observed IID drift the
actual bounded upper endpoint is 9.92 log odds, and at zero flips it is 0.248. Dev base-half likewise
has one group per cell, versus two on IID. Recompute shift eligibility from its translated geometry.
Sampling imprecision or an unavailable interval supplies no evidence of disruption or decoder failure.

## Phase 0: behavior gate

**Historical scoring schedule and gate decisions below — superseded by Phase 0c.** The permutation unit,
clipping, slope estimator, group accounting and frozen button-only comparator carry forward.

Score all 1,470 primary images under six prompts (8,820 scores). Plot \(p(\mathrm{Yes})\) by polarity and accuracy at each
margin, including equality. Estimate psychometric slope as the within-group linear slope of \(sM\)
against \(m/16\) over the reference and two endpoints, separately for each family. Units are log odds per 16 px.
Show the signed slopes on either side of zero where estimable. Also report both changed-answer accuracy on arc
pairs (both position endpoints correct) and fixed-answer accuracy on rotation pairs. Report accuracy of the
absolute image-half rule (left iff button \(x<224\)) and its disagreement count with pin-relative side by
split, counting distinct images; report accuracy separately for planned disagreement and remaining images.
For the frozen **button-only midline rule**, reverse the button's image half iff its center's distance from the vertical midline is `< 24 px`.
It answers 168/180 train disagreement images and 58/60 train arc pairs correctly. In `train_c02_r1` and `train_c14_r3`,
the six non-arc button centers per group lie exactly 24 px from the midline. An inclusive `<= 24 px` boundary would answer 180/180 and 60/60; the frozen operator stays `< 24 px`.
All dev disagreement images and arc pairs were correct.
Position accuracy therefore cannot show pin-relative coding. Only the frozen disagreement and arc gate establishes that
the **button-position check** is answered. Phase 2 asks whether writes preserve it. Report the rule alongside the model.

Calibrate on dev before opening either test. For 2,000 null replicates permute reach labels and numeric margins
jointly among the three endpoints of each group/family, using the same permutation for all four reach templates and matched
families. Recompute balanced accuracy and each slope with the observed weighting. Use the larger of 0.5 and the
95th null percentile for the accuracy floor, and the larger of zero and each corresponding 95th null percentile
for the two slope floors. Balance reach accuracy across classes within each split/family before averaging
families. For position, compute **disagreement accuracy** as mean correctness within each planned disagreement group,
then average groups within cell and weight cells equally. Dev has 15 such groups, so side counts cannot be equal.
Independently swap left/right labels per disagreement group in each null draw and apply the identical weighting.
Before freezing numerical floors or running a test gate, `phase0.py` must enforce planned group identities, withhold decisions
with missing groups, and apply the frozen coverage and zero-variance rules above, including the Hoeffding half-width for
nonanalytic zero-variance estimates with known range width \(B\). Publish dev observations, null quantiles and numeric floors.

On each test split require lower 95% bounds above the dev floors for reach balanced accuracy and **both** family slopes,
with positive aligned point slopes for every template. The arm tip moves only 16 px (0.57 merged cells). Show its slope, interval and floor before budgeting writes.
For position require lower bounds for disagreement accuracy and full-split arc shift toward the new answer to exceed the position floor and zero, respectively.
Phase 1 proceeds regardless. Budget phase 2 reach analyses on splits passing the reach gate, with test_iid
confirmatory and test_shift optional after test_iid completion. A failed position gate leaves position specificity unresolved.

## Phase 0b: behavior repair pilot (added 2026-12-08)

**Archived behavior computed by the v1 code.** Qwen2-VL-7B-Instruct scored 3,780 v1 rows
(dataset ID prefix `8b96b343`, 60 train and 30 dev groups). All answer forms were single tokens.
Median candidate probability mass was 0.998 (minimum 0.80), with no ties or exclusions.

| Quantity | dev | train | dev null q95 floor |
| --- | --- | --- | --- |
| Reach balanced accuracy (primary) | 0.521 [0.500, 0.543] | 0.520 [0.504, 0.537] | 0.521 |
| Radial slope (aligned logit per 16 px) | 0.018 [0.002, 0.033] | 0.010 [0.003, 0.016] | 0.009 |
| Arm slope | 0.018 [0.005, 0.032] | 0.015 [0.006, 0.023] | 0.008 |
| Disagreement accuracy | 0.47 (no interval, one group per cell) | 0.50 [0.22, 0.78] | 0.733 |
| Position arc both-correct | 0.00 | 0.00 | — |

On train, negative reach questions elicited Yes at every margin on every trial. Positive questions
elicited No on about 80–90% of trials. Yes rates were about 0.04–0.13 below zero and 0.14–0.23
at or above zero. Position elicited Left on 99.7% of trials. Mean Left-minus-Right log odds were
0.41 for true-left and 0.43 for true-right. Rotation-control accuracy was 0.43. Both family slopes
were positive, but question-specific answer preferences dominated the small response to geometry.
These are findings for v1 in the original option order. Neither test gate has been evaluated.

**Frozen train comparison.** Cross two wordings (P0, P1) with two renderings (S0, S1) on all
60 train groups and all seven primary images per group through an explicit train-only pilot entry point. Hold model, processor
and case-merged scoring fixed. Rescore P0/S0 with counterbalanced order. The archive used forward order throughout.
P0 uses the v1 preamble and question stems. P1 substitutes the image's `button_fill` (vermilion → red,
purple → purple) for {D} and `arm_fill` (blue_gray → blue-gray, teal → teal) for {B} throughout.
Its preamble is “The {B} bar is as long as it can get. It can turn around the center of the dark
circle and can get shorter. Touching the middle of the {D} dot counts.” Append one question:

| P1 judgment | A | B |
| --- | --- | --- |
| Reach (+) | Can the free end of the {B} bar reach the middle of the {D} dot? | Is the middle of the {D} dot within reach of the free end of the {B} bar? |
| Reach (−) | Is the middle of the {D} dot too far for the free end of the {B} bar to reach? | Is the middle of the {D} dot beyond the reach of the free end of the {B} bar even at its longest? |
| Position | On which side of the center of the dark circle is the center of the {D} dot? | Which side contains the center of the {D} dot relative to the center of the dark circle? |

Build each prompt once from its stem, image-spec colors where referenced, and exactly one ordered answer suffix.
Split the original “Answer …” suffix off each P0 question. Forward order must reproduce the v1 text exactly.
Use “Answer Yes or No.” or “Answer Left or Right.” in forward order and reverse the options for reverse order.
**Counterbalanced order assignment for later phases — superseded by Phase 0c.** The pilot used the following assignment.

For each judgment on each image give A and B opposite orders. Within each
split, cell and disagreement-group stratum, rank groups by ID starting at zero. A takes forward
order when rank plus zero-based cell index is even. B takes forward order otherwise. Carry this
assignment through every edit, hybrid and later phase (use the receiver's prompt for a write).
This gives both orders equal weight on every image and crosses each template with both orders on
train within stratum. Keep canonical candidate orientation, polarity and tie breaking fixed. Hash the wording ID and order
schedule into both run and calibration identities, including on resume. The gate must reject calibration with an identity
different from the scores. Reuse this builder in every later phase. In phase 2 verify identical receiver prompt token IDs
across natural, patched and identity conditions.

S0 is the v1 raster. For S1 increase button/base radii from 8/11 to 12/15 px and white center/pivot
radii from 2 to 4 px. Retain both marks so P0 still has visible referents. Increase sleeve and both
inner widths by 2 px across the axis only. Preserve the axial endpoint, all centers, groups, seeds,
lengths, distances, margins, bearings, edits, hybrids, nuisance assignments and labels.
Render S1 directly from frozen v1 specs without re-planning or angle retries. Require an exact one-to-one match to v1
on all 11 image keys per group, including centers, angles, lengths, labels and pair tables. Only the registered drawing
parameters may differ. Record the source v1 dataset ID and S1 renderer/config hash as the stable S1 identity. Bind each
authorized split's manifest hash separately so adding dev or test preserves the train identity.
Clear arm pixels occluded by the base from the visible arm mask. Before admitting each whole split, verify visible masks
and all generator checks, including rasterized area overlap, button disjointness from arm and base, canvas bounds,
changed-pixel locality and unique image hashes. On train failure report the invariant and omit both S1 variants.
A later failure blocks the entire affected split. Never resample geometry or tune the drawing.

**Grounding diagnostics.** Share these probes across P0 and P1, without a reach preamble. Use the following forward prompts.

- “Which half of the image contains the center of the {D} dot? Answer Left or Right.”
- “Where is the center of the {D} dot relative to the center of the dark circle? Answer Above or Below.”
- “Which half of the image contains the center of the dark circle? Answer Left or Right.”

For reverse order replace only the suffix with “Answer Right or Left.” or “Answer Below or Above.” Use case-merged scoring.
Derive half truth from center x relative to 224 and vertical truth from button y relative to base y (smaller is above).
Determine eligibility before duplicating each eligible image into both orders. Half probes require center distance from
x = 224 of at least the rendered radius plus 4 px. Report eligible and excluded counts out of 420 images per rendering.
Button-half admits 378 under S0 and 318 under S1. Compare renderings in pairs on the common 318. Base-half admits
210 per rendering and vertical admits all 420 per rendering.
For each rendering take the first eight train group IDs in lexical order, reference image only.
With the same processor and image-first chat prefix, call model.generate on “Describe the objects
in this image.” with greedy decoding, one beam and at most 48 new tokens. Publish decoded
continuations verbatim with group IDs, including empty responses, as inspectable examples only. Neither diagnostic selects a version.

**Reports and decision (fixed before pilot scoring).** For every admitted cell publish the train
`phase0.py` summaries, including primary and family balanced accuracy, clipped slopes by family,
sign, polarity and template, by-margin Yes fractions and mean normalized Yes probabilities,
position by template and disagreement status, arc both-correct rates, paired reference/rotation correctness, and both frozen baselines.
Give group intervals where estimable, ties, exclusions, candidate mass, and denominators. Describe order effects by judgment,
template and truth, reporting accuracy and first-listed answer frequency for each order. Report each grounding probe's
accuracy by true label and order and its equal-order mean. Compare wording at fixed rendering. At fixed wording, interpret
S1 as the effect of the specified changes in area, edge gaps, occlusion and mask coverage. Report paired train contrasts
across P/S cells at matched group and order. A null repair
limits the conclusion to these images, prompts, scale and model.

Before ranking, require exactly the 60 named train groups and 2,520 unique planned judgment rows per admitted variant
(60 groups × 7 images × 6 prompts). Store grounding probes separately.

1. For the **agreement-image localization screen**, average position correctness over A/B on each image with
   `half_disagrees == false`, then over eligible images within group, groups within cell and equally across the 15 cells.
   Groups have equal weight. The 30 arcs from disagreement groups carry half the weight and the 210 ordinary-group images
   carry the other half. Image-half answers all 240 correctly.
2. Rank variants scoring at least 0.80 by unrounded primary stratified reach balanced accuracy, highest first. If none
   clears the screen, rank all admitted variants. Break ties by the larger minimum of the radial and arm primary slopes,
   then fewer changed P/S factors from P0/S0, then prefer S0. Passing variants rank ahead of all others; the screen never removes every candidate.
3. Allow one selection round and zero follow-up searches. Freeze the winner's dataset ID, wording,
   order schedule and scoring configuration for every later phase. Only then calibrate its floors on
   the 30 dev groups. V1 dev outputs were seen and dev is unavailable as a fresh selection set.
   Recompute numerical floors on the winner using frozen phase 0 permutation draws, groups, weights and clipping.
   Dev validation failure blocks the split without switching to the runner-up. Keep both tests sealed throughout the pilot.
   The frozen test_iid reach gate alone determines confirmatory phase 2 reach eligibility. Optional test_shift analyses
   follow test_iid completion and require their own split's reach gate.

**The prospective order freeze, numerical floors and reach-only Phase 2 eligibility in item 3 are
superseded by Phase 0c.** The single train selection and its winner remain frozen.

## Phase 0c: order-debiased behavior gate

**Decision provenance.** This revision was approved on 2026-12-08 after inspection of train and dev logits only. Both test splits were unscored and sealed. This is a post hoc train/dev design
change without test peeking. Phase 0 and the 0b repair did not establish the intended behavior. The
frozen winner P1_S0 achieved counterbalanced dev reach balanced accuracy 0.515 versus its floor of 0.523.
Neither this dev comparison nor the CPU reanalysis is a test gate. The half probes on train gave within-order
AUC 0.80–0.90, order-averaged AUC 0.82–0.95 and out-of-fold balanced accuracy 0.72–0.90. On disagreement
images, P0/v1 scores followed image half (AUC 0.82–0.88), with P1 near chance. Reach AUCs were 0.50–0.60
on train and P1 order-averaged dev AUCs were 0.50–0.55, both polarity intervals including chance.
See the [Phase 0/0b archive](../results/2026-12-08-q4-behavior-phase0.md) and
[exploratory order analysis](../results/2026-12-08-q4-order-debias.md).

**Full schedule and freeze.** Retain v1, P1, S0, the pinned Qwen2-VL checkpoint, processor, case merging,
canonical candidates and tie rule. The sole scheduling deviation from frozen 0b is `schedule=full`.
Score every judgment template in both listing orders on every image. Within split, group, image, judgment
and template require exactly one row per order, identical stem, candidates and analytic truth. For interventions
also match receiver, donor, condition, draw and dose. Fail closed on duplicates or missing rows. Hash
`schedule=full`, the builder, expected row keys and score convention into run and calibration identities.
Check the common configuration and split-specific plan hashes on resume and before applying the floors.
For each template in fixed content orientation define
\[
 M_o=\operatorname{clip}_{[-20,20]}(\log p_o(a)-\log p_o(b)),\qquad
 \bar M=(M_{\rm fwd}+M_{\rm rev})/2,\qquad S=s\bar M\quad\text{(reach)} .
\]
For decisions on paired orders use the sign of the clipped average in canonical content orientation.
At \(\bar M=0\) choose Yes, Left or Above respectively, before mapping to polarity or donor truth. Count ties
separately. The stated-order tie rule applies to raw single-order argmaxes. Take differences after averaging.
Cancellation permits a different additive order bonus for each template. Never pair A with B. Rescore the 30 dev groups (210 images × 6 templates × 2 orders
= 2,520 judgment rows), plus **new dev scores** for all three eligible grounding probes in both orders.
The probes were previously scored only on train. Seen dev serves only to calibrate this gate. No further
wording, rendering or behavioral variant selection occurs. Freeze the audit, identities, estimands and
all numeric floors before opening either test. Each test has 5,040 judgment rows plus its eligible probe rows.

**Reach.** Within each family use reference and its two endpoints. Compute midrank AUC of \(S\) against
\(1[m\ge0]\) within geometry cell and template, pooling concordances with weights \(n_+n_-\) across cells
of both classes (`debias.py`). Average the four template AUCs equally, then the two families equally.
Only the nine cells with \(m_0\in\{-8,0,8\}\) contain both classes. Per family/template the triplets give
\(9(2\times4)=72\) comparable pairs from 18 dev groups and \(9(4\times8)=288\) from 36 groups on **each**
test. Use exactly these cells, groups and pairs for the AUC jackknife and Student coverage audit. Shared
references, templates and families add no independent groups. Report realized counts. The six single-class
cells at \(m_0=\pm24\) contribute to slopes only. Use all 15 cells for slopes. Regress
\(S\) on \(m/16\) by the existing three-point within-group slope for each family/template. Average templates
equally, groups within cell, then cells equally. In each of 2,000 dev draws (seed 20261211) jointly permute
reach labels and numeric margins among the three endpoints independently per group, sharing the permutation
across both matched families and all four templates, with scores and endpoint slots fixed. Recompute each
complete statistic. Freeze \(\max(0.5,q_{.95})\) for reach AUC and \(\max(0,q_{.95})\) separately for each
family slope. On **each test independently**, require all three lower 95% bounds strictly above their floors
and every family × template aligned point slope positive. Keep this last sign check because pooling can
hide a wording that reverses the physical trend. AUC needs no classification threshold.

**Position.** On dev and each test, use the three Phase 0b probes verbatim with their pre-duplication
radius-plus-4 eligibility and vertical rule. For each probe compute one pooled midrank AUC across eligible
images of its own \(\bar M\) against Left (dot half, base half) or Above (dot versus base). Freeze a separate
floor for each. The **horizontal gate** requires both dot-half and base-half lower 95% bounds above
their respective floors. This is the Phase 0c grounding prerequisite for the dot-half intervention.
Report Above/Below against its own floor as a separate grounding check. Absolute dot height can solve it,
so it supplies no evidence of relational coding and has no vote in the horizontal gate. For the
**pin-relative gate** use only `half_disagrees` images and the two P1 position templates. Compute pooled Left-score AUC within each
template against pin-relative Left and take the equal-template mean. Require its lower bound above its
own floor. On the identical pairs publish AUC against image-half Left (the complement), arc shift and
both-correct rate, and the frozen button-only `< 24 px` midline baseline's accuracy and tie-aware AUC on
disagreement images. Report the two gates separately. Passing the relative gate establishes performance
on this check in the presence of the button-only alternative.

For the three probe floors and the disagreement floor, sample 2,000 dev assignments (seed 20261211)
under the null that each group's score vector is exchangeable with respect to the randomized orientation
conditional on its design slots and eligibility. Keep scores at their group/variant keys and both orders
and templates together. Draw on the full 30-group dev layout, including groups without eligible rows.
Hold the pre-orientation nuisance draws fixed (including ordinary pin offsets and disagreement offset
magnitudes). Use the generator's coordinate equations for all seven variants, including the arc reversal.
**Arm angle (amended after the unified audit, 2026-12-08).** The generator draws the arm angle \(\phi\) after
orientation, uniformly over the set \(V(g,o)\) of angles valid for all 11 variants. The null is therefore
conditional on the visible arm: given the observed angles, an orientation assignment \(a\) has posterior
weight proportional to its uniform within-class prior times \(\prod_g 1[\phi_g\in V(g,a_g)]/|V(g,a_g)|\).
Sample it exactly with a fixed-count dynamic program; groups whose observed angle is invalid under the flip
stay at their observed orientation. Report the number of such forced groups per sampler. The gates thus test
orientation information beyond the visible arm cue. As a reported control, not a gate, publish the AUCs of the
arm-only scores \(\pm\cos\phi\) and \(\pm\sin\phi\) of each image and their quantiles under the same null.
On dev, \(\sin\phi\) of the reference arm alone ranks Above/Below with AUC 0.96, so an unconditional vertical
floor would mix the arm cue with relational coding.

- **Dot half.** Permute the horizontal side assignments uniformly within ordinary slots and within
  disagreement slots separately (eight positive and seven negative in each). Rebuild the disagreement
  pin offset opposite the new side. Derive dot-half truth and radius-plus-4 eligibility from the new centers.
  Condition on the observed row eligibility vector so every retained score exists under the draw.
- **Base half.** Use the same stratified horizontal assignment law, derive pin half and eligibility from
  the reconstructed pin centers and condition on the base eligibility vector. Only the 15 disagreement
  slots contribute dev scores, one per cell. Their horizontal side count stays fixed.
- **Above/Below.** Permute the vertical-ray assignments over all 30 slots (15 per sign), holding horizontal
  geometry fixed. Propagate the assigned ray to every variant and derive the vertical label. All rows qualify.
- **Disagreement comparison.** Use the horizontal assignment law above, recompute dot half and
  pin-relative side, and condition on the observed disagreement membership vector. Use the same assignment
  for both templates and competing labels, which must be complements on the retained images.

Draw from the angle-weighted posterior above (uniform prior within slot counts), conditional on each stated
mask and a defined two-class AUC (reject other draws and log the counts). Recompute pair weights on each draw and freeze \(\max(0.5,q_{.95})\) for each statistic.
Validate each sampler against the generator on the exact dev layout before using its floor. Check slot
counts, label/eligibility reconstruction at the observed assignment, support (no zero-weight orientation) and
per-group orientation frequencies against the exact dynamic-program marginals, and require at least two distinct
accepted label vectors. In the exceedance check draw the synthetic observation and its reference assignments
independently and use the actual statistic (for the pin-relative gate, the two-template mean).
In 10,000 independent null dev layouts with fixed eligible keys and orientation-independent grouped scores
(including ties), compare exceedance of the frozen-quantile procedure with its nominal 5% upper tail,
allowing Monte Carlo error and conservative ties. Withhold an uncalibrated floor. For every
AUC report comparable pairs and use the stratified delete-one-group jackknife/Student interval
defined above for ranks, recomputing the pair counts on deletion with retained groups reweighted to their
original cell total. Freeze coverage before test. For the bounded fallback at fixed analytic labels use
per-group bounded differences: the fraction of comparison-pair weight incident on that group (averaged with
the estimand's template/family weights); replace \(\sum_c B^2w_c^2/n_c\) by the sum of these squared bounds
in the Hoeffding half-width. If deletion empties a positive-weight cell or destroys all comparable pairs,
mark the descriptive dev jackknife interval unavailable. This occurs for dev base half. Its assignment
floor still uses the intact layout and can be frozen. A test decision requires complete planned groups,
a calibrated floor and an available coverage-audited test interval under the feasibility rule above.
Publish raw single-order balanced accuracy, slopes, first-listed frequencies
and within-order AUC alongside the paired analysis, by polarity/template and order, with clipping counts,
eligible denominators and aligned Spearman with \(m\) as diagnostics. All accuracy gates from Phase 0/0b are
historical. No out-of-fold threshold is used for a Phase 0c decision.

## Phase 1: continuous readout across edit families

Use `experiments/visual_binding/model.py` unchanged. Capture outputs of zero-indexed
`model.model.language_model.layers[l]` at blocks 6, 14 and 24 in one sweep. Let \(h_{\ell,t}(I,q)\in\mathbb R^H\)
be a residual column vector, and \(\Delta h_{\ell,t}(q)=h_{\ell,t}(I',q)-h_{\ell,t}(I,q)\) at matched site \(t\).

| Site | Matching and capture | Interpretation |
| --- | --- | --- |
| Arm, button, base | Follow each visible object. BOX-average its renderer mask in each merged cell; pool residuals with weights proportional to coverage, summing to one as in `recolor_transfer.pooled`. | Local sensitivity to length, position or pivot; moving masks also change which cells are sampled. |
| All-image mean | Fixed raster order, mean of all 256 merged visual states | Tests a pooled image readout spanning both objects; pooling can combine separately encoded cues. |
| Question word | Last subtoken of “reach” or “side” in the question proper; map the unique character span to prompt IDs | Can reflect image and preceding text; templates place the word at different points in the question. |
| Final prompt token | Last unpadded generation-prefix token before the answer | Candidate site for an integrated, question-conditioned readout. |

Verify the 16 × 16 merged raster of 28 px cells. BOX-reduce Q4 masks using `visual_geometry`'s coordinates and check known cells.
Use `forward(capture=True, patch_positions=...)` for the question subtoken and default positions for the final token.
Check exact equality of visual prefix captures across questions on identical images in matched deterministic batch layouts.
Keep pooled summaries on CPU and individual write states for phase 2. Show object-following and reference-grid-fixed pools for moving objects.
The all-image mean and final reach token are confirmatory candidates. Other sites are diagnostic.

**Training targets.** For each family use only its reference and two endpoints. Fit a level readout
\(\hat m=b+w^\top x\) in pixels. Give each source training group equal total weight and each of its three
level rows equal weight within group. Standardize features with these training means and population SDs,
dropping zero-SD coordinates for the entire fit. For normalized row weights \(\sum_i p_i=1\), minimize
\(\sum_i p_i(y_i-b-w^\top x_i)^2+\lambda\|w\|_2^2\), leaving \(b\) unpenalized. Search
\(\lambda=10^k,\ k=-2,-1,\ldots,6\) for 3,584 features and 180 level rows. A sum-loss solver using
unit-mean row weights takes penalty \(n\lambda\); with weights summing to one it takes \(\lambda\).
Cache a weighted centered-design SVD for CPU refits. Train radial → evaluate arm, then train arm → evaluate radial.
Score target endpoints and both reference-to-endpoint changes from the **same level weights**,
\(\delta\hat m=w^\top(x'-x)\). The diagnostic difference-only ridge fits \(v^\top(x'-x)\) to signed
changes on 120 rows, two per group, with the same scales, penalty grid and intercept fixed at zero.

- Report RMSE in px and out-of-sample \(R^2\) against the training-family mean (zero for signed differences).
  Report signed gain \(\widehat{\Delta m}/\Delta m\), crossing and same-side results, and within-family fits.
- Compute within-reachable and within-unreachable Spearman correlations of predicted and true endpoint
  margins, using midranks and equal group weight within stratum. These ranks span groups; also give the
  fraction of reference-to-endpoint edits ordered in the true direction by the level fit, restricted to
  unchanged reach truth (zero is reachable). Count ties as one half and average eligible edits within group.
- On arcs and rotations report predicted drift in px and its absolute magnitude relative to the response to
  16 px edits. For each family and sign show the mean \(\Delta h\) vector's norm and cross-family cosine;
  separately report the singular-value spectrum after subtracting that family's signed mean on training groups.
  Project held-out residuals on the training PCs to quantify variance captured.
- Fit comparison models on identical source-family rows: predict margin from \(d\) alone, \(L\) alone,
  button \((x,y)\), base-relative button coordinates, arm mask area, Euclidean tip-to-button gap and \(L/d\)
  (standardized ridge with intercept). Also score the fixed ratio prediction \(120(L/d-1)\) in px. Difference
  predictions on target pairs and tabulate equal-margin errors across lengths. To distinguish metric scales,
  compare affine fits of \(L-d\) and \(L/d\) to the **frozen probe output**: for each held-out \(L_0\) fit
  on the other two train scales and score opposite-family test endpoints at the held-out scale. Compare paired
  squared errors across the three held-out scales. Scoring the analytical identity against its own labels cannot identify the probe's scale.
- Independently fit a length decoder on arm-varying train groups and a distance decoder on radial-varying
  train groups at the same site. Use disjoint halves stratified by geometry, swap halves and average the
  predictions. Evaluate \(\hat L-\hat d\) against direct \(\hat m\), in px, on the same test endpoints.
  Report paired RMSE difference, RMS prediction disagreement and cosine of effective weights in original
  units. Fitting all three targets on identical rows with identical ridge settings would give linearity
  by construction. Close predictive agreement here is compatible with a probe computing the subtraction.

Fit each final-token reach template to the same signed pixel target, including reversed prompts. Report polarity-specific fits
and compare the equally weighted readout with the polarity-aligned behavioral margin. Select each level fit's penalty by opposite-family
dev endpoint RMSE and each diagnostic difference fit's by dev change RMSE (ties favor larger penalties).
Average template MSEs equally before taking roots. Choose one site/block minimizing the worse directional dev
change RMSE from the level weights; break ties by worse directional endpoint RMSE, then earlier block, then
pooled image. Freeze all weights and choices. Construct a chance baseline by shuffling training-group
target triplets as blocks and randomly exchanging their two endpoint labels within group (reference fixed
in slot, endpoints indexed by signed margin change in both families); share shuffles across templates. Refit fixed hyperparameters for 200 draws on CPU.
For each direction freeze the endpoint and paired-change \(R^2\) floors at the larger of zero and their
respective dev 95th null percentiles. These dev nulls condition on the winning site/block/penalty and are
diagnostic, without selection adjustment. Report the dev 95th null ordering percentile. Evaluate frozen choices on unopened tests for confirmation.
Freeze invariance tolerances per family of constant edits at the dev 95th percentile of absolute predicted drift;
accept a tolerance only if it is below the smaller dev median absolute predicted response to the two active families.

**Decision.** In **each** transfer direction on test_iid, the frozen level fit's lower 95% bounds must exceed
the respective floors for endpoint and paired-change \(R^2\) from the level predictions and their differences.
The lower 95% bound for same-side within-group ordering must exceed 0.5. Passing supports a **margin-like (additive or ratio) readout**.
Prefer an additive scale only if the lower bound for ratio minus additive held-out scale MSE exceeds zero in both directions.
Report change-MSE contrasts against every cue model, pooled within-side ranks, difference-only fits and template
reversals as diagnostics. Claim invariance to arcs and rotations only if the upper bounds on the level fit's
mean absolute drift clear their respective tolerances (at or below) in both directions; failed calibration
leaves invariance unresolved. Apply the same rules independently on test_shift. Agreement with the subtraction
decoder leaves the two-cue account open.

### Phase 1 position positive control and paired controls

Use the same original images, family triplets, prompts, sites and blocks for both readout lines. For a text
site take the mean of the two matched order-specific residual columns before fitting each template's ridge;
also report the two orders separately. Reuse a visual prefix only after exact parity. For P1 question-word
diagnostics freeze a unique character span per prompt on train (last subtoken of the predicate “reach”,
“too far” or “beyond” as applicable). The original reach level fit, two transfer directions, penalty grid,
site selection and Phase 1 decision above remain primary for reach.

At each reach site/block repeat the level-ridge fit in both directions with \(x=x_b-224\) px as the target.
Use training-only scaling and the same weights, grid, dev endpoint-RMSE penalty choice and tie rule.
Bound position predictions to ±224 px (the ±64 bound is for margin). Report endpoint RMSE and \(R^2_x\)
against the source-family training mean. Decode image half by the sign of \(\hat x\) (positive = Right,
zero receives half credit); report balanced accuracy on half-probe-eligible endpoints. Separately fit a
ridge to relative-side targets ±1 (Right positive) on all source triplets with the same weights, select
penalty by target-family dev squared error and threshold at zero. Report balanced accuracy and interval
on disagreement endpoints, and the competing image-half prediction there. This relational readout is
secondary; failure leaves the reference frame unresolved.

Extend the 200 training block shuffles (seed 20261211) to the signed coordinate and side targets together:
permute entire group triplets and exchange endpoint slots by a common within-group coin, sharing the
mapping across targets, templates, directions and sites. Derive shuffled half from shuffled \(x\).
Refit at frozen penalties and evaluate on true dev labels. For each site/block/direction freeze separate
q95 floors, bounded below by zero for \(R^2_x\) and 0.5 for half/relative balanced accuracy. For position
sensitivity require lower test bounds above both the \(R^2_x\) and half floors in both transfer directions
plus the site-specific blank and sign-reversal checks below. Report the relative-side decision against its own floor in
each direction. Evaluate position at the **same dev-frozen reach site/block** for the primary interpretation;
show the complete site × block table for localization, without promoting a test winner.

**Derived controls.** For each authorized source split of v1 write
`data/affordance/controls_v1/{mirror,blank}/<split>/<group_id>/<image_name>.png` and one `manifest.json`
per transform/split. Bind source dataset, split, group, image and PNG/mask hashes, transform/config version,
derived PNG hash, coordinate/label record and mask mapping in each manifest; hash it into every capture
and score ID. Derived images inherit their source split, group and eligibility; never use a test transform
for fitting or treat a transformed image as independent replication. Freeze code and the two branch
calibrations before verifying or scoring test images. Include hybrids when used by the selected branch.

- **Blank.** Fill all 448 × 448 pixels with the source background RGB. Keep the exact color words, prompts,
  order pairs and token layout. Score the blank answer prior by prompt, truth and order (candidate mass,
  first-choice rate, \(M_o,\bar M\)). Apply real-image frozen fits to blank states with the same source
  labels and weights. At fixed-raster and text sites, bound above-chance blank leakage separately on each
  split and in each transfer direction. Report the dev upper bound where estimable and mark singleton-cell
  dev intervals unavailable. For each test decision require the group-aware upper 95% bound for blank endpoint
  \(R^2-0\) (signed \(x\) or margin) or balanced accuracy minus 0.5 (half or relative side) at or below
  **0.05** for the target claimed. These frozen excess ceilings allow five hundredths of explained variance
  over the training baseline or five accuracy points above chance. Lower values satisfy the upper-limit rule.
  At arm, button and base sites pool blank states with the same parent masks as the real states. Report
  their blank scores as the index-only baseline conditional on background and prompt. For each claimed
  target at every site require the lower 95% bound for paired real minus blank performance above zero,
  differencing within group on identical rows. At object-following sites this gain is the blank criterion
  for attribution to pixels, regardless of the index-only baseline level. Report both levels, gain,
  intervals and available precision per split. Liao et al. found that a blank-image
  arbiter distinguished visually grounded spatial axes from directional answer priors and inverted use.
  [Liao et al., 2026](https://arxiv.org/abs/2606.31257)
- **Mirror.** Reverse RGB and mask columns exactly (`j` → `447-j`); for continuous coordinates measured
  from the canvas edge use \(x'_b=448-x_b,\ x'_p=448-x_p\). Verify involution, half and relative-side
  reversal away from ties, vertical order, \(L,d,m\) and reach invariance. Test a known column center,
  e.g. \(37+\tfrac12\mapsto410+\tfrac12\), and an off-center rendered button mask whose occupied columns
  \([a,b]\) must become \([447-b,447-a]\) with byte-identical reversed coverage on each row. Recompute
  pools on reflected masks. Apply original fits without reorientation. On half-eligible endpoints require the lower bound
  for the fraction with both original and mirrored predicted signs correct above 0.5 in each direction
  (ties fail). For reach freeze the mirror tolerance by the existing invariant-edit rule on dev and
  require the test upper bound for mean \(|\hat m(I')-\hat m(I)|\) at or below it in each direction.
  Report signed \(\hat x(I')+\hat x(I)\), relative-side reversal on disagreement images and order-averaged
  behavioral shifts. A failed mirror reach check withholds mirror invariance and the qualified reach
  interpretation below. Keep the original reach transfer decision visible.

**Interpretation on each split.** Apply these readings at the matched site/block, conditional on complete
data and calibrated controls. Report the original transfer statistic even when its interpretation is withheld.
An absence claim requires a prespecified smallest meaningful effect and an upper bound below it.

| Position control | Reach readout and reach behavior | Interpretation |
| --- | --- | --- |
| Pass | Transfer passes with controls, Phase 0c reach misses its criterion | Reach margin decoded. Behavioral use remains unestablished. |
| Pass | Transfer misses its original criterion on complete data with valid controls | Position decoded. Reach transfer is unresolved at the precision of this readout. |
| Fail or unresolved | Either reach outcome | Sensitivity to visual position is unproven. A reach null is inconclusive at that site/block; report a positive reach result with its control failure. |
| Pass | Transfer and behavior pass | Reach information is decodable and predictive of answers. Causal use awaits the reach write. |

## Phase 2: does a transplanted length component change the reach answer?

**Branch rule (old reach-gate-only eligibility superseded by Phase 0c).** Freeze both candidate protocols,
weights, dev validations, tolerances and costs before test access. Phase 1 runs regardless. Use the
position intervention if (i) `test_iid` fails the Phase 0c reach gate, or (ii) its Phase 1 reach transfer
decision fails while the matched position control passes. Reach writes on this branch are exploratory
only and rank last for GPU time. If behavior and transfer pass and the reach controls/site validate,
retain the original length protocol below. For switching, “fails” means an evaluable gate misses its
original criterion, including when the interval spans the threshold. Missing data, invalid controls or
a gate declared unresolved in the pre-release feasibility audit cannot trigger a switch on that gate.
If neither branch qualifies, or the assigned branch lacks a required control, report the unresolved claim. Never
choose a new target/site from test outcomes. `test_iid` alone is confirmatory. `test_shift` can examine
only the same branch after IID completion, under its own relevant gates and the remaining cap.

For every future natural or patched behavior comparison in either branch use the Phase 0c full schedule:
replace the single-order \(M\) in original rules by \(\bar M\), take each argmax from its sign in fixed
content orientation with the Phase 0c canonical tie rule, and apply the original polarity mapping and group contrasts. Recalibrate
all tolerances and bias controls on paired-order dev scores. Raw single-order outcomes are diagnostics.
The position gate referenced in the length preservation decision is the Phase 0c pin-relative gate.

Within each eligible group, choose the two arm variants as donors \(D\) and the two radial variants as receivers
\(R\). Use all four ordered donor–receiver combinations. Render the four natural hybrids \(N\) with the donor's
\(L_D\) and receiver's \(d_R\), all nuisance values fixed. Reachable iff \(L_D-d_R\geq0\); map truth to each polarity. Record analytic
and observed donor and receiver answers. Tabulate hybrid labels by disagreement with donor, receiver, both or neither.
For \(L_0=120,m_0=-8\), the 136 px donor is reachable at 112 px and unreachable at 144 px. The 104 px donor reaches neither.
For the primary comparison hold each donor fixed and retain its two distances together whenever the two
analytic hybrid answers differ. Exactly one donor per group qualifies on this grid (including equality).
The qualifying pair answers Yes/No at positive polarity and No/Yes at negative polarity. Score both endpoints correct as one binary outcome per
group, template and condition. Determine eligibility from geometry before seeing any predictions.

**Joint write site.** Align the two lengths on the receiver's merged raster. On train define two candidate
rules, using tip disks of radius 4 or 8 px. Each selects **every** cell with unequal arm-mask coverage plus
every cell intersecting either tip disk with positive area. Use the same raster indices in all three images.
For cell \(j\), sum its absolute coverage difference and its fractional coverage by the union of tip disks;
normalize these weights to \(\sum_j a_j^2=1\). Overwrite the whole selected set simultaneously for measured
writes. For additive writes use \(a_j u\Delta L\) at cell \(j\), with \(\Delta L=L_D-L_R\).
As a diagnostic only, repeat site validation at the cell of maximum shared arm coverage (ties by distance to
shorter tip, then raster index). Report how often it overlaps the distal set.

For each distal rule and block 6, 14, 24, fit \(u\in\mathbb R^H\) on train reference-to-arm pairs at fixed
button distance by least squares through zero, minimizing the group mean of the two edits' summed cell errors
\(\sum_j\|\Delta h_j-a_j u\Delta L\|^2\). On corresponding dev length-only pairs score improvement over
zero edit as \(1-\mathrm{SSE}_{u}/\mathrm{SSE}_{0}\) with the same weights. Exclude zero denominators.
For each candidate decode the sign of the length change from
\(\sum_j a_j u^\top\Delta h_j\) (ties half credit). In 2,000 dev null draws flip both true signs together
by a fair coin per group, shared across candidates; retain the maximum sign accuracy across the six candidates
each draw. Retain candidates with positive improvement and sign accuracy above both 0.5 and the 95th null percentile.
Freeze the rule and block with greatest improvement among these (ties favor earlier block, then smaller radius).
If none qualifies, mark the site unvalidated and withhold a downstream-use interpretation of a null.

| Condition | State presented or written | Prediction for reach and position |
| --- | --- | --- |
| Receiver / natural hybrid | Present \(R\) / present \(N\) | Reach follows respective margins; position fixed |
| Measured length (primary) | Overwrite selected receiver states with the corresponding \(N\) states | Length changes at fixed \(d_R\); reach follows hybrid and side stays fixed |
| Predicted length (primary) | Add \(a_j u(L_D-L_R)\) at each selected receiver cell | Reach follows hybrid and side stays fixed |
| Original donor | Overwrite the same states with \(D\) states | A difference from the measured length write indicates sensitivity to donor context |
| Dose | Scale the predicted increments by 0.5 or 2; use the primary write at 1 | Increasing aligned response at fixed donor and receiver |
| Reverse, separately for each write | Subtract its own cell increments from the receiver | Opposite signed reach shift |
| Relocated, separately for each write | Move its increments unchanged, one-to-one, outside the selected set | Smaller signed reach effect |
| Random, separately for each write | Three seeded draws of independent isotropic directions per cell, scaled to that write's corresponding cell norms | Mean signed reach effect near zero |
| Random shared direction (predicted write) | Three seeded isotropic unit vectors \(r\) in place of \(u\), written as \(a_j r\,\|u\|\Delta L\) | Tests direction specificity at the predicted write's spatial coherence; mean signed reach effect near zero |
| Answer bias | Signed, joint-norm-matched final-prefix-token write, calibrated on dev | Favors the same answer under either wording |
| Identity | Jointly write the live self-states; separately replay matched captured self-states | Exact equality to unpatched scores for every raw candidate |

Use increments \(h_j(N)-h_j(R)\) for **every measured control**, and \(a_j u\Delta L\) for each predicted control.
Preserve cell count and each norm. For relocation, cycle frozen train-group distal rasters as location targets
across dev/test slots within geometry cell and donor sign. Assign vectors one-to-one to receiver cells outside
the source set, minimizing total pin-radius mismatch (28 px bins), then summed distance to the nearest target
cell, with raster-order ties. Report source/destination radius and raster distributions and unmatched bins.
Freeze a matching tolerance before test: at least 90% of relocated vectors land in the same 28 px pin-radius bin
as their source. Groups failing it still count for the reach-shift contrast, but a location-specific interpretation
of the relocated contrast is withheld if more than 10% of eligible groups fail.
For answer bias, take the unit difference of dev mean final-token states for true Yes vs No at the frozen
block, balancing polarity, template and answer. Orient it by dev perturbations to increase Yes log odds;
apply it with sign \(\mathrm{sign}(\Delta L)\) and the predicted write's joint norm. Verify a positive
sign-weighted Yes shift in each polarity on dev and freeze it; failed calibration suspends the causal claim.

Stock `forward(..., patch_positions=...)` takes one index per batch row and `score` expands one supplied vector
across suffix rows. Plan a Q4-local block-output hook with a position list **per row**, assigning all selected
vectors in one forward. Map raster indices through each row's image-token mask. Mirror the backend's candidate
batches, padding and log-probability sums; verify unpatched parity with `Backend.score`. Inspect actual candidate
IDs in smoke. Single-token candidates need only the prefix; otherwise capture and replay row-specific states
through matched teacher-forced `forward` batches on every used pass. Verify both identity checks before donor scoring.
Score all six prompts under every condition. Let \(Z=\mathrm{sign}(L_D-L_R)\Delta M\) use raw Yes orientation
(each margin bounded as above for gates); the aligned reach shift is \(sZ\). Report both, hybrid accuracy,
receiver-to-hybrid flip success and paired contrasts versus natural and control writes. For position report accuracy change, changed argmaxes and mean absolute \(\Delta M\).
Use dev positive controls to set specificity tolerances: the fifth percentile of nonzero absolute natural arc
position shifts and the fifth percentile of absolute natural reach shifts on correctly resolved flips for
the random-control reach band. Freeze values, counts and seed. Empty calibration cells suspend the relevant claim.

**Decision, conditional on the Phase 0c reach gate, site validation and identity checks.** Test_iid is the
confirmatory split. Apply the same rules on test_shift only as an optional extension after test_iid is complete
and if test_shift passes its reach gate. Intervals describe the eligible groups under the frozen procedure and have no post-selection
coverage guarantee. For **each polarity separately**, average the two templates' pair outcomes. Require the lower
95% bound for both endpoints correct to exceed 0.5 for natural hybrids and for each unit primary write on the
qualifying fixed-donor pairs, including natural errors. The table uses positive polarity; complement each answer
for reversed wording (including the length-sign baseline, which calls a longer donor reachable at both distances).

| \(m_0\) (px) | Receiver truth | Donor truth copied | Donor-length-sign |
| ---: | --- | --- | --- |
| −24 | N/N | N/N | Y/Y |
| −8 | Y/N | Y/Y | Y/Y |
| 0 | Y/N | N/N | N/N |
| 8 | Y/N | N/N | N/N |
| 24 | Y/Y | Y/Y | N/N |

Pre-register two strata per test split. At \(m_0=\pm24\) (24 groups), require each write to beat receiver-copy
(unpatched receiver argmax at each distance). At \(m_0\in\{-8,0,8\}\) (36 groups), require each write to beat
both donor-copy (unpatched donor argmax at both distances) and donor-length-sign. Require a positive lower 95%
bound for every paired group difference in both-endpoints-correct rate, with a separate interval per contrast
within its stratum and polarity. Report both donors' near/far truths, predictions, pair accuracy and shifts
separately, including the constant-truth donor; also tabulate all four combinations against donor/receiver-copy
and the near-Yes/far-No shortcut for each polarity. For the **constant-truth donor** of each group (whose two
hybrids share one answer), additionally require, per polarity, the lower 95% bound for both-endpoints-correct
under each unit primary write to exceed 0.5. A write that only adds signed reachable evidence in proportion to
\(\Delta L\) would then have to respect each receiver's own distance in both donors.

Across all four combinations, **each primary write** must have a positive lower bound for \(Z\) under positive
polarity and a negative upper bound under reversed polarity. For each polarity require positive lower bounds for
its aligned shift minus each of its own reverse, relocated and mean-random shifts, a negative upper bound for the
aligned reverse shift and a mean-random interval inside the symmetric frozen band; for the predicted write the
same holds for the random-shared-direction control. For the predicted write pair
doses within donor/receiver/template: require positive lower bounds for both adjacent increases in \(sZ\)
(0.5 → 1 → 2) in each polarity. For answer bias require positive lower bounds for \(Z\) in **both** polarities;
this establishes that the calibrated control fails the length polarity pattern. An inconclusive control suspends the claim.
Position preservation uses two pre-registered receiver strata, each evaluated separately: the planned
disagreement receivers (30 groups per test; image half contradicts relative side) and the ordinary receivers
(30 groups; ordinary bearings). In the ordinary stratum of each test split, draw the sign of the horizontal pin
offset (on test_iid this replaces the uniform [-8, 8] horizontal draw for ordinary groups with a magnitude drawn uniformly from 4-8 px; on test_shift it keeps the split's 24 px; so pin half is always defined) crossed with relative side, balanced to within one group per
sign-by-side cell, and verify from coordinates that both relative sides occur with the pin on each image half. In **each** stratum require each
primary write's position accuracy change to be nonnegative in point estimate and its upper bound on mean absolute
position shift below the arc tolerance, so neither an image-half nor a pin-half rule can pass the check alone. Passing the reach and intervention checks supports a causal claim that the written arm-cell
component carries signed reach evidence that respects receiver distance. Calling it a *length* component also
requires the frozen phase 1 length decoder (applied at the written cells' block if it is a phase 1 block) to
shift by the sign of \(\Delta L\) under the write; otherwise the claim stays at signed reach evidence. Claim that button-position judgments survive the write (not that pin-relative coding survives) only if the split also passes its phase 0 position gate and both writes
pass the preservation criteria in **both** receiver strata (disagreement and ordinary). A failed position gate leaves specificity unresolved.
Report the original-donor minus measured contrast on pair accuracy and signed shift for donor-context sensitivity, and list failed gates.

### Phase 2 fallback: write horizontal button position

**Pairs and site.** Use reference ↔ arc in both directions at fixed pin, \(L,d,m\), with
\(\Delta x=x_b(D)-x_b(R)\). Fit on all train groups. For the primary dot-half outcome include only
pairs whose two centers pass the frozen dot-half eligibility and occupy opposite image halves; freeze
the list from geometry and publish excluded counts by stratum. A relative-side flip alone does not
qualify. Use the union of receiver and donor visible button cells at the same raster indices and let
\(a_j\) be their summed mask coverage normalized to unit \(\ell_2\) norm. At blocks 6, 14, 24 estimate
\(u_x\in\mathbb R^H\) by the length least-squares objective with \(a_j u_x\Delta x\) in place of
\(a_j u\Delta L\), equal group and direction weights. Apply the dev sign-flip max-accuracy null above
over these three blocks, positive SSE improvement and earlier-block tie rule. Freeze the validated
block, \(u_x\), masks, eligible pairs and calibrations for this procedure before test. Publish shuffled
training-target fits as the Phase 1 block-label control applied to paired \(\Delta x\) (permute group
pairs and exchange directions together). Unvalidated direction or failed matched Phase 1 position
control withholds a causal position claim, including when weak behavior triggered the switch.

**Write and decision.** Overwrite the selected cells with corresponding donor states (measured) or add
\(a_j u_x\Delta x\) (predicted). The primary answer is the dot-half probe's \(\bar M\) (Left minus Right);
\(T=-\operatorname{sign}(\Delta x)[\bar M(W)-\bar M(R)]\) is positive toward the donor half. For each
unit write require a positive lower 95% bound for \(T\) and for donor-half accuracy gain over receiver
self on the same trials. Require the IID Phase 0c horizontal gate (dot half **and** base half) and a lower 95% bound above 0.5
for natural donor-half accuracy. Use both directions within each group, equal eligible groups within
cell and planned eligible-cell weights. Require identities on every raw candidate. For each write run
its own reverse, relocated (button rasters substituted in the frozen relocation rule) and three
per-cell norm-matched random draws; for the predicted write also use three shared-direction draws,
and doses 0.5, 1, 2. Require lower bounds above zero for unit minus each control's signed shift
(average within random set), reverse upper bound below zero, and positive lower bounds for both dose
increments. Both random-set intervals must lie inside the symmetric band set by the dev fifth percentile
of nonzero absolute natural eligible dot-half shifts. Use seed 20261211 for control draws and matching tolerances.

Use a dev final-prefix mean Left-minus-Right unit vector on class/order-balanced dot-half prompts, oriented
and scaled by the predicted joint norm toward the donor answer. Verify it steers the donor word on dev
and require a positive lower bound for its signed shift on test. For a separate specificity contrast, use all reference ↔ arc pairs
with an eligible base (including pairs where both buttons occupy the same half). On the unchanged base-half
probe sign the bias toward Left for a leftward edit and Right for a rightward edit. Require positive lower
bounds for its shift toward that word and for bias minus each unit button write on that signed base shift.
This comparator tests a generic Left/Right answer bias. Report its own base-eligible counts. Empty strata, failed calibration or failed controls withhold specificity.
**Reach preservation.** For each measured and predicted unit write, score all four reach templates in
both orders on every eligible directed arc pair. Within polarity, average templates and directions within
group, then use the planned eligible-cell weights. The primary requirement is an upper 95% bound on
mean \(|\Delta\bar M|\) strictly below **0.10 log odds**. Publish the full-schedule dev receiver
\(|\bar M|\) distribution (weighted quantiles, ties and counts per polarity). Use paired dev shifts and the
planned IID group counts in the coverage and attainable-width audit for 0.10. Archived accuracy cannot
supply this distribution.

For decision stability, compare the receiver's canonical reach argmax with its post-write argmax on the
same rows. For each unit write and polarity, freeze \(r_{\rm dev}\) as the group-weighted dev flip rate
under that write's three per-cell norm-matched random draws, averaging indicators over draws before
group aggregation. Record its interval where estimable. The test upper 95% bound on the unit flip
fraction must be \(\le\min(0.10,r_{\rm dev}+0.05)\). Allow at most one extra changed decision per 20
above the matched benchmark, with an absolute ceiling of one in ten even if random writes are disruptive.
Both preservation requirements apply separately to each write and polarity. Freeze the weighted dev
median receiver \(|\bar M|\) per polarity as the confidence threshold before opening either test. Report
all flip counts, rates and group-level intervals overall and separately at/below and above that threshold
for unit and matched random writes, including ties and initially incorrect answers. Retain empty or
singleton strata with denominators and interval availability. These strata describe baseline confidence.
If the bounds cannot resolve the tolerances, report preservation unresolved. A failed reach gate leaves
preservation of competent reach reasoning unresolved even when observed answers are stable.

Include unpatched blank and mirrored receiver/donor scores and frozen readouts as above. Repeat both
unit writes and identities on mirrored pairs with \(\Delta x\) reversed; require positive lower bounds
for donor-oriented \(T\) there. On blanks replay measured blank-donor minus blank-receiver increments
with parent indices and unchanged prompts; require exact zero shift for identical RGB/prefix states.
For the length branch likewise check both mirrored unit writes retain positive aligned reach shifts
and measured blank self-pair increments vanish. These paired controls use the same source groups.
Confirm only the selected target under its gates, identities, preservation and control contrasts.
If they fail, report natural and written effects with intervals; the alternate intervention does not
inherit confirmatory status.

## Phase 3: optional sparse analysis

Reuse `experiments/sae_analysis` TopK SAEs at one frozen visual block on arm and button token samples.
Use independent training groups (seed 20261212, 120 groups with the train geometry), width 4096, TopK 32,
three dictionary seeds 17, 29, 43. Fit PCA on the same training tokens. Use rank-32 PCA's dev fraction of
variance unexplained (FVU) as the reconstruction ceiling. For each seed define dead features by zero firings
on a fixed-size token sample. Set the usage ceiling to the 95th percentile across group-resampled dev samples,
match token counts on test and freeze both numeric ceilings on dev. Report FVU and dead fraction separately for these Q4-only dictionaries.
Report each seed, including failed dictionaries. For matched cells compare raw \(\Delta h\) with
\(D[z(I')-z(I)]\) by cosine and relative edit error; report zero-norm counts separately. Compare raw versus
decoded writes jointly at the same receiver cells on both answer margins. Rank latents on dev by signed association
with radial \(\Delta m\), then test on arm edits and reverse. Compare shared-feature signs and cross-family
prediction at dimensions 1, 4 and 16 with train PCs and seeded random subspaces of the same dimension.
Also match edit norms and report unscaled norms. Interpret feature sharing only if it recurs across all seeds.

## Compute

**Archived budget and evaluation counts below — superseded by Phase 0c for future work.** Retain the
original projections to make the schedule change and the added controls auditable.

Qwen2-VL-7B-Instruct, revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, bf16, one A100 40GB on
NYU Cloud Bursting (Slurm). Scoring projections use Q2's archived 5,904 prompts in 1,241 s. Caps include loading and pilots.

| Phase | Work on one GPU | Estimated GPU-hours / cap |
| --- | --- | --- |
| 0 | Original v1 train/dev (3,780 rows) and selected-version tests (5,040 rows) | 0.52 scoring at Q2 rate, plus setup / 1.0 |
| 0b | Up to 10,080 train judgment rows, 5,040 probe rows, 16 descriptions and 1,260 selected-version dev rows | About 0.75 hours scoring, plus generation and setup / 1.5 |
| 1 | 1,470 images × four reach templates × two text sites; dev-only position-text diagnostics | Time capture in smoke / 4.5 |
| 2 | Dev and eligible test_iid: 45,360 patched + 4,320 natural = 49,680 logical evaluations, plus captures and calibration | 2.90 at Q2 scoring rate before overhead or reuse / 4.0 |
| 3 | Separate token collection and three SAE fits at one block | 2 / 3 |

Phase 0b uses v1 A100 timings (2,520 train rows in 6.5 minutes and 1,260 dev rows in 5 minutes, including load).
Phases 0, 0b and 1 have a joint hard cap of 7.0 GPU-hours including retries. The overall cap is 12.5 GPU-hours.
Time the audited end-to-end path on actual candidate IDs. Phase 2 budgets 30 dev and 60 eligible test_iid
groups, with four donor/receiver combinations and six prompts each. The 21 patched conditions comprise two
primary writes, two extra doses, original donor, two reverse, two relocated, six random (three per write),
three random shared directions, answer bias and two identities. Receiver and natural hybrid bring the total to 23 conditions, or 552 evaluations
per group. Count natural donor reads from phase 0; record verified cache
hits separately. Include train/dev site captures, bias calibration, suffix batches, loading, retries and replay.
Proceed only if measured end-to-end timing fits the 4.0 GPU-hour phase 2 cap. After test_iid is complete,
the optional eligible test_shift extension adds 33,120 evaluations (1.93 GPU-hours at the Q2 rate before
overhead or reuse). Run it only if the remaining phase 2 and overall budgets cover it.
If projected core cost exceeds cap, drop position-text capture diagnostics first, then redundant question-word
passes; preserve all confirmatory groups, layers, templates and controls. If still over cap, report incomplete
coverage. Give phase 2 priority after the core analysis. Limit optional phase 3 to the lesser of its 3-hour
cap and the remaining overall budget (1.5 hours if phases 0–2 use their full caps).

**Round 8 allocation (A100 GPU-hours).** On 2026-12-08 the overall Q4 ceiling rose from 12.5 to **200 GPU-hours**. Charge actual elapsed allocation time, including previous runs,
loads, captures, failed jobs and retries, once to this overall ceiling. At 4.6–6.5 min per 2,520 scored
rows including load, the planning rate is 0.030–0.043 hours per thousand rows. It is a scoring measurement;
capture and patch throughput must be timed separately on train/dev before any test release.

| Work | Logical workload and projection | Planning allocation |
| --- | --- | --- |
| 0/0b history and 0c | Enter ≈1.0 h already spent on 0/0b including failed boots (reviewer's rounded accounting), charged to the 200-hour ceiling. Dev 2,520 judgments + ≤1,260 probe rows (≤0.16 h), each test 5,040 + ≤2,520 (≤0.33 h). All three ≤18,900 rows, 0.58–0.82 h at ceiling counts. | 1.0 h planning allocation for incremental 0c |
| 1 original, blank, mirror | Per view 1,470 × 8 reach rows = 11,760 matched captures (0.36–0.51 h at scoring speed); each derived view adds 5,880 position rows and ≤8,820 grounding rows for behavioral controls. Blank + mirror together ≤52,920 rows, 1.61–2.28 h scoring-equivalent before capture overhead. Share each forward across sites/blocks; reuse exact score/capture cache hits only. | 5.0 h planning allocation for Phase 1 |
| 2 length branch | Full orders double the archived dev + IID workload to 99,360 evaluations before cache hits (3.02–4.27 h). For 360 combinations reserve up to ten extra 12-row condition evaluations per combination for mirror/blank natural scores, unit writes and replay (≤43,200 rows, ≤1.86 h). | 10 h planning allocation |
| 2 position branch | At most 180 directed dev + IID arc pairs. Per pair reserve 24 two-order dot-half conditions (48 rows), 4 base-half conditions (8), 9 four-template reach conditions (72, including six matched random draws), and up to 64 transformed/replay rows. Total ≤34,560 rows (1.05–1.49 h) before fitting captures and overhead. Count the separate base-eligible pairs within the all-group ceiling. | Same Phase 2 allocation, one confirmatory branch |
| 3 optional | Original one-block SAE plan, after core and eligible IID intervention. | 3 h planning allocation |

Planning allocations are not hard caps. Exceeding one requires a recorded reason and a re-projection, but
it does not by itself make a branch unrun. With zero verified cache savings credited at this revision, the
high-end length scoring projection is 4.27 + 1.86 = 6.13 h and the position projection is 1.49 h, before
capture/replay overhead and the other branch's dev calibration. Both fit comfortably under the 200-hour ceiling. Reconcile rounded historical spend to job IDs and allocated elapsed times before release.
Publish exact eligible rows, measured overhead, both calibration charges, parity-verified cache hits and
hours saved by branch. Recompute headroom as the remaining overall ceiling minus all outstanding costs for that branch, charging each job once. Time both branch calibrations,
readout fits' GPU captures, suffix layouts, mask pooling, identities and
eligible controls in smoke; count distinct GPU passes and log logical rows served from cache. Charge
the unselected branch's pre-test calibration too. Freeze the measured cost ledger and projected remaining
cost per branch before opening either test. The overall ceiling is **200 GPU-hours** (revised 2026-12-08). The archived 12.5-hour cap and the 7.0/7.25-hour
core caps are superseded. Reserve core controls and IID first. Optional shift writes add 60/90 of the
corresponding dev + IID all-group workload before actual eligibility and reuse. Drop optional shift writes,
SAEs and exploratory reach writes before compromising a required comparison. If a complete confirmatory branch cannot fit within the 200-hour ceiling, report it unrun or incomplete with its cost projection; never reduce groups, orders,
controls or independent draws to obtain a pass.

## Implementation plan

Keep Q4 code under `experiments/affordance/` and import the shared backend and SAE utilities. Before **each GPU launch**,
including smoke, retries and SAE, have a strong-model reviewer audit manifest, estimands, score path, controls, exclusions,
seeds, split access and Slurm budget. Archive review, config, processor fingerprint, run IDs, measured GPU time and deviations.
Freeze dev-calibrated numbers and selection before the corresponding test pass. The three-day schedule covers core phases 0–1 only.

| Committee task | Deliverable and acceptance check | Difficulty |
| --- | --- | --- |
| Dataset, day 1 | Seeded generator, manifest, visible masks, contact sheet, hybrid truth table; verify counts and pixel invariants on CPU | Standard |
| Behavior, day 1–2 | Case-merged scores, template reports, calibrated gates; verify equality and arc labels | Standard |
| Capture and probe, day 2–3 | Matched-site extraction, bidirectional fits and nulls; audit split isolation and signed units | Complex |
| Intervention, after core | Joint distal-cell scorer, matched self-replay, validated length signal and fixed-donor distance contrasts | Complex |
| SAE, optional | Token shards, three dictionaries, reconstruction and budget-matched behavioral comparisons | Standard to complex |
| Full schedule and gate | Add `schedule=full` in `behavior.py`; enumerate and hash row keys. In `phase0.py` or a dedicated Phase 0c module reuse `debias.py` clipping, midrank AUC and grouping primitives. Pair within template, derive both truths from the manifest even on ties and keep the exploratory CLI train/dev-only. Verify polarity, missing/duplicate rows, mismatch rejection, group permutations and exact planned denominators on CPU. | Complex |
| Derived rendering and Phase 1 controls | Build split-local mirror and blank manifests; test byte reflection/involution, coordinate conventions, masks, eligibility and blank color. Implement matched-site position fits, shuffled triplets, blank chance checks, mirror sign/invariance, coverage and frozen dev tolerances. | Complex |
| Conditional intervention and accounting | Precompute both train/dev directions and validation artifacts; audit the IID branch truth table, paired-order patch/identity parity, eligible arc/base lists, preservation tests and timing for the full control suite. | Complex |

## Limitations

Tip-to-button gap can covary with margin. The gap-only fit measures predictive power; without matched-gap trials
the design cannot rule out a gap shortcut. Width variation breaks a fixed width-to-area calibration; residual
area cues remain measurable. Arc and rotation tests bound sensitivity on the sampled geometry. \(L/d\) has the
same decision boundary, and three starting lengths limit metric identification.
Equality and subtoken-scale edits test rendering and localization together. Decoder transfer can arise by combining
separate inputs. A positive write supports causal use under this intervention; it does not establish the model's
usual algorithm. Four test groups per cell (two on planned disagreement trials) still limit precision. One synthetic 2D task, one checkpoint and a small prompt set limit generalization.

Round 8 was chosen post hoc after train/dev behavior was known. Held-out tests can evaluate the frozen
revision; seen dev cannot independently validate it. Within-template order averaging cancels a symmetric
additive listing prior. Image-dependent order interactions, asymmetric effects and saturation before
averaging can survive; inspect per-order scores and clipping. The vertical probe can be solved from
absolute dot height because the base stays near the midline. Logit AUC measures discrimination and
does not establish behavioral or causal use. A failed gate leaves small effects unresolved. Mirror
transforms share source geometry and uncertainty, and blank object masks can reveal position through
the pooling indices. The position intervention tests a button displacement on the sampled arc pairs;
it cannot by itself establish a general pin-relative representation.

## Revision log

Round 2 made the frozen level probe responsible for endpoint and paired-change transfer, widened the ridge grid and replaced the two-group percentile intervals.
It moved both primary writes to validated distal cells, made the fixed-distance hybrid the measured source and added the fixed-donor two-distance decision.
It also specified the left/right baseline, joint-write replay and timing checks.
Round 3: Pre-registered separate receiver- and donor-copy comparison strata and fixed the same-side ordering floor at 0.5 in each transfer direction.
Round 4 (audit): Counterbalanced reach polarity, added dose and answer-bias tests and write-specific controls, doubled test replication, specified gate coverage and render checks, and revised cue comparisons, position trials, conditional inference and timing.
Round 5: Fixed horizontal separation on disagreement trials and specified arm-bound and side checks. Made the reach gate sufficient for phase 2 eligibility and reserved the position gate for specificity. Budgeted confirmatory writes on test_iid with three random draws per write and a 4.0 GPU-hour phase 2 cap.
Round 6 (follow-up audit, applied by Claude): constant-truth donor pair-success gate; claim narrowed to signed reach
evidence unless the length decoder shifts; random shared-direction control; frozen relocation tolerance;
position preservation on both disagreement and ordinary receiver strata.
Round 7 (pre-GPU audit): position results narrowed to a button-position check with a frozen button-only midline
baseline; the scoring entry point enforces the expected dataset id; smoke groups cover m0 = -24, 0, 24.
Test labels are analytic functions of the published design, so reading the single manifest is not treated as
opening a test split; test images are neither verified nor scored until dev choices are frozen.

Round 8 (2026-12-08, approved order-debiased revision): retained the Phase 0/0b archives and P1_S0 winner.
After train/dev inspection only, replaced prospective single-order gates with full within-template order
pairs, dev permutation floors, horizontal/vertical grounding controls and a disagreement reference-frame
test. Added matched-site position decoding, blank/mirror/shuffle controls, the IID position-write fallback
and a measured branch budget under the original overall cap. Both test splits were sealed at approval.

Round 8 review follow-up (2026-12-08): constrained the dev orientation nulls, separated horizontal and
vertical grounding, specified the fixed-site and object-mask blank comparisons, and calibrated reach-flip
tolerance against matched random writes. Added a pre-release interval feasibility audit, restricted reach
AUC denominators, a coordinate fixture and branch headroom including the additional control scores.
Round 8 budget amendment (2026-12-08): the overall cap was raised from 12.5 to 200 GPU-hours.
Phase allocations became planning allocations rather than hard caps. Both Phase 2 branches now fit.

Round 8 audit amendment (2026-12-08): the unified strong-model audit found that the position nulls held the
arm angle fixed although the generator draws it after orientation. The nulls are now conditional on the observed
angles under the generator law, with an arm-only control, independent sampler validation and strict calibration
inputs. The 0c Compute row now charges history to the 200-hour ceiling.
