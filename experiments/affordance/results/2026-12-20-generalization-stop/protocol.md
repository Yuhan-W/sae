# A · Does the position pattern survive a change of pose and rendering?

[Stop report](README.md) · [Drawing checks](frozen.md) · [Decision status](decision_status.csv) · [Study B](../2026-12-20-causal-intervention/protocol.md)

> **Archived protocol · December 20, 2026.** The initial [timing check](../2026-12-20-causal-intervention/operations.md#forward-counts-and-timing) stopped study A before the first main block. The sample counts and tests below are plans. All eleven model comparisons remain unevaluated.

## Target and reference

**Priority 2.** The target is a randomly tilted arm under the original unsymmetrized S0 drawing rule. The two factors are crossed on a matched subset. A tilt-only comparison and a renderer-only comparison cannot determine what happens when both change. We assign most images to that joint condition. No inference depends on a result from study B.

On December 19, the joint readout kept 95.89% of the parent distance response in the interior and 87.64% when the pin and button were both high. The aligned lower-minus-upper gap was +2.087 px. The matched ray difference between anchors was +1.466 px. Whole-scene vertical translation still moved the joint estimate by 12.28 px RMS. Those are old observations, never pooled with this study.

## Samples and conditions

Cross the 15 length and margin cells with two horizontal sides and two signs of arm tilt. The resulting 60 strata each contribute seven independent full blocks and seven further independent upper-only blocks. Draw all features shared by a block once, before making any variants. The three in-position levels are reference, inward by 16 px and outward by 16 px.

| Sample | Blocks | Conditions | Nonblank images |
|---|---:|---|---:|
| Full target | 420 | Tilted S0, 36 images per block | 15,120 |
| Crossed subset of the 420 | 120 | Add horizontal symmetric, horizontal S0 and tilted symmetric, 36 images each | 12,960 |
| Independent upper-only | 420 | Tilted S0, two interior x positions and three levels | 2,520 |
| Total | 840 distinct | 780 full condition blocks and 420 partial blocks | 30,600 |

The matched subset uses replicates 0 and 1 in each stratum. It adds no independent blocks. The upper-only groups use the identical target distribution, renderer, levels and both x positions of the upper aligned cell. Pool the two sources with weights 0.5 each only for that cell and its parent denominator. Show full-only, upper-only and their difference. No other endpoint uses the extra upper groups. Omitting the remaining conditions on these groups is a prospective allocation decision. Both sample types have the same 36-image target geometry defined before restricting which levels are scored. Apply the same input-only collision screen to each. For a duplicate in a paired horizontal condition, screen that same counterfactual roster for all blocks to avoid conditioning only one source on horizontal eligibility.

**Geometry.** Use a 448 px frame. The pin is at the base of an arm of length $L$. The button reference radius is $d=L-m$. Let $s$ denote the left or right sign, $p$ the upper or lower sign of the anchor, and $b$ the up or down sign of the ray. Positive is right or down. The reference displacement from pin to button is $(s d\sin 24^\circ, b d\cos 24^\circ)^\mathsf{T}$. Use the same ray for radial edits. Keep width, arm color, button color and background independently uniform over the previous two choices each.

- **Fixed pin, interior.** Use pin height $224+pu$ and horizontal coordinates $224+sx$ and $224+s(x+28)$. Cross both heights and both ray signs at both x positions. There are 24 images per condition. At fixed ray and x, changing height translates the entire scene by $2u$.
- **Fixed reference button.** At the inner x position set pin height to $224+pu-bd\cos 24^\circ$. The reference button is at height $224+pu$. The pin and arm move when the ray reverses. The pin stays fixed during the radial edits. Only the reference button is matched. There are 12 images per condition.
- Use $u$ uniformly on the half-pixel grid from 15 to 23.5 px, inclusive. This excludes the 24 px shift-test height without consulting any official inputs. The reference-button panel has pin excursions above 42 px in magnitude. For $d\leq128$ define $v$ as the virtual lateral pin offset toward side $s$ that places the button outline 23–26 px from the side of a 448 px frame. Draw it uniformly on the quarter-pixel grid satisfying $23<216-d\sin24^\circ-v<26$, and take the congruent $x$ in $(0,28]$ modulo 28. For larger radii use a uniform quarter-pixel x from 1 to 10. This preserves the earlier interior horizontal phase rule. No lateral panel, turns or arm-length edits enter this study.

**Pose.** The horizontal arm points opposite the button's horizontal side. At tilt magnitude $a$ and vertical tilt sign $t$, its unit column is $(-s\cos a,t\sin a)^\mathsf{T}$. Use an independent discrete uniform integer from 8° through the cell cap. Both signs are equally weighted. Within that pose hold the arm direction fixed in image coordinates when a ray, height or x changes.

| Arm length in px | Margin −24 | −8 | 0 | +8 | +24 |
|---|---:|---:|---:|---:|---:|
| 96 | 45° | 45° | 45° | 45° | 45° |
| 120 | 26° | 34° | 39° | 44° | 45° |
| 144 | 12° | 18° | 21° | 24° | 31° |

The caps protect both signs in both panels. A continuous-outline check considered 121,392 extreme cases including the stricter 24 px height offset. Minimum clearance was 10.37 px, with angular separation 69° to 159°. This does not validate the eventual rasters. Report the 8–15°, 16–30° and 31–45° bands descriptively with their actual cell support. Larger tilts occur preferentially at shorter lengths. No claim applies to the entire 360° range.

**Rendering.** For the raw arm use the unchanged S0 4× renderer and BOX reduction at a canonical upper inner placement for each ray, panel, pose and edit. As in the previous study, apply exact integer transport for the other rigid placements and verify reversible RGB and mask shifts. Compare each to a direct S0 rendering at its own coordinates. Report differences, including ties, before inference. The primary question concerns translation of the same rendered drawing. A mismatch with direct re-rendering limits that additional interpretation. For the symmetric condition average the canonical S0 rendering with the reflected S0 rendering of the analytically mirrored scene, using half-up rounding for every channel and mask. The mirror must flip both ray and tilt. A ray reversal at fixed nonzero tilt is not an exact mirror.

Check every scene for boundary loss, unintended overlap, the 16 px geometric edit, unchanged arm and base masks across radial edits, button-centroid error at most 0.5 px, matched compensated reference coverage, and complete translations. Require at least eight empty raster pixels at every edge. Count vertical mirror discrepancies for raw S0. Require symmetry for the constructed symmetric mirror including the reflected tilt. Record identical raw and symmetric versions as paired ties and retain them. No stimulus selection by effect size or visibility.

**Blank check.** Each independent block supplies one uniform background with the same P1 color words and both orders. Use these 840 blanks to check that identical RGB and identical prompt rows produce identical raw scores and frozen predictions across geometry labels. The paired visual projections must agree across orders. Blank identifiers and geometry never enter the model. Report distinct blank keys and within-key maximum discrepancies. Any discrepancy fails integrity. Exclude these repeated backgrounds from all scientific estimates.

## Measurements and decisions

Use the frozen 3,584 by 15 coefficient bank on the mean of 256 post-block-6 visual columns. Compute $W^\mathsf{T}x+b_0$ in the original numerical convention. Hold the parent and joint readouts fixed. Preserve all 13 comparator columns as diagnostics. Use P1 positive template A in both orders for parity. Behavior in this study is descriptive only. Require equal image features across the two matched orders.

For each readout clip each predicted level at ±64 px. At each coordinate let $P$ and $J$ denote the parent and joint inward-minus-outward separations, respectively, in pixels. The true separation is 32 px. Define $k=J-0.90P$ in pixels. A positive gap can reflect a smaller parent response. Always show both component changes. The two ray effects use this gap as their operand.

Use equal weights across the two interior x positions unless explicitly restricted. Let $k_{pb}$ be the fixed-pin result for a height and ray combination. The upper aligned cell is $(-,-)$ and the lower aligned cell is $(+,+)$. The inner fixed-pin ray effect is the mean over $p$ of $k^{\mathrm{pin}}_{p,+}-k^{\mathrm{pin}}_{p,-}$ at the inner x only. Apply the same gap subtraction in the fixed-button panel. The anchor difference subtracts that fixed-button effect from the fixed-pin effect within each block. MS denotes mean squared change of the level estimate under a rigid shift, paired on the other coordinate, ray and edit.

**Eleven protected linear contrasts in tilted raw S0** use simultaneous intervals from the [shared rules](../2026-12-20-causal-intervention/operations.md#a-error-accounting). The two denominator checks are included in this count.

| Quantity | Blocks | Rule for the historical pattern |
|---|---:|---|
| Parent separation in the upper cell and over the full interior, two checks | 840 and 420 | Require the corresponding lower bound above zero for any retention claim. |
| Upper gap $U=k_{--}$ | 840 | Upper bound below zero means less than 90% of parent response in the upper corner. |
| Full-interior mean gap | 420 | Lower bound above zero means more than 90% retained on average. |
| Aligned diagonal $D=k_{++}-k_{--}$ | 420 | Lower bound above zero supports the same ordering. Above 1 px also clears the earlier size reference. |
| Fixed-pin inner ray effect, fixed-button ray effect, and their paired difference, three checks | 420 | Require a positive fixed-pin effect and positive difference for anchor dependence in the earlier direction. Separately require the fixed-button interval wholly inside ±1 px to call it small. |
| Parent MS minus joint MS for vertical and horizontal translations, two checks | 420 | Require a positive lower bound for each direction claimed. The steps are 30–47 px vertically and 28 px horizontally. |
| Joint vertical MS minus 16 px² | 420 | A positive lower bound leaves more than 4 px RMS. This planning scale is one quarter of a single 16 px radial edit. |

All inequalities are strict. Classify a resolved opposite effect as such. An interval crossing a boundary is open. Report each result even if another fails. Report retention as 100 times the ratio of aggregate separations with a positive denominator check. Report signed changes, RMS and the percent drop in mean squares. Use raw affine levels as a sensitivity check. If raw and clipped classifications disagree, identify the sensitivity explicitly and withhold an unqualified generalization.

On the 120 matched blocks give all four condition means, each paired tilt effect, each paired renderer effect, and the difference of the two tilt effects across renderers. Include pointwise intervals and a tilt-sign by ray breakdown. These contrasts address attribution descriptively. They cannot establish invariance to either factor. A sign that recurs in the joint target can still change in size. If the fresh horizontal symmetric anchor lacks the earlier trend, report that discrepancy alongside the target result. No pooling of historical and new observations.
