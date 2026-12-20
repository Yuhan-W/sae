# Can a distance readout ignore where the drawing sits?

[Q4 overview](../../README.md) · [Previous validation](../2026-12-18-joint-validation/README.md) · [Seven comparisons](#which-comparisons-are-resolved) · [Whole-scene drift](#does-the-whole-prediction-drift) · [Design](protocol.md)

In the image interior, the joint readout kept **95.89%** of the parent’s distance response. Under a vertical shift of the whole drawing, the joint readout had **33.2%** less mean squared drift than the parent. The remaining drift was substantial. The joint estimate still changed by 12.28 pixels RMS under a move that left the true margin untouched.

The average also hides one weak configuration. With the pin above center and the button even higher, the joint readout retained only **87.64%**. To understand this difference, we varied pin height and the direction from pin to button separately, then repeated the direction comparison with a different endpoint held fixed.

## What counts as a distance response?

An arm of length $L$ can reach a button at distance $d$ when its margin $m=L-d$ is nonnegative. Moving the button inward by 16 px increases the margin by 16 px. Moving it outward decreases the margin by 16 px. The two images therefore differ by 32 px of true margin.

We read a margin from a frozen model for each image. The parent is the original linear readout. The joint readout was previously fitted to reduce translation sensitivity while preserving differences between scenes. The same frozen columns apply throughout. Clip each prediction to ±64 px before calculating the gain $G=\frac{y_{\mathrm{in}}-y_{\mathrm{out}}}{32}$. A gain of one recovers the full edit.

The planned comparison uses $K=G_{\mathrm{joint}}-0.90G_{\mathrm{parent}}$. We call $32K$ the **gap** in pixels. A positive gap means the joint response exceeds 90% of the parent response in that condition. A positive **change in gap** means the first condition in a named subtraction has the higher gap. Either readout can drive that change. Reported retention percentages divide the aggregate joint gain by the aggregate parent gain, with a positive lower 95% bound required for the parent.

**A** holds the pin and horizontal arm fixed while the ray from pin to button points up or down. At a fixed ray, moving the pin from the upper to the lower position translates the whole scene. **B** holds the reference button fixed across rays at the inner horizontal position. The pin and arm compensate. The inward and outward endpoints can still move. **C** compares a 28 px shift toward the lateral boundary with the same shift in the interior of the very same drawings.

[![The same drawing at four anchor and ray combinations. Rows hold the pin fixed, hold the reference button fixed or move the pin toward the side.](anchors.png)](anchors.png)

Read the first two columns of each row together, then the last two. All twelve reference drawings have a margin of −8 px. The controlled height in B belongs to the reference button. The two other rows control the height of the pin.

## Which comparisons are resolved?

The table gives changes in the inward-minus-outward separation in pixels. Parent and joint columns show each readout’s own change. Only the gap column carries the seven protected decisions. Averages use both interior x positions in A, the inner x in B and the matched 480-block subset in C. All differences use the unrounded measurements.

| Contrast | Parent | Joint | Gap | Adjusted interval | ±1 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Aligned lower − upper | −1.709 | 0.549 | 2.087 | [1.656, 2.517] | Beyond |
| A · Lower − upper pin | −0.090 | 0.803 | 0.884 | [0.575, 1.193] | Open |
| A · Down − up ray | −1.618 | −0.254 | 1.203 | [0.898, 1.507] | Open |
| A · Aligned − opposed | 1.104 | 0.034 | −0.959 | [−1.253, −0.666] | Open |
| B · Down − up ray | −1.945 | −1.841 | −0.091 | [−0.435, 0.253] | Inside |
| C · Extra lateral change | −3.739 | −3.046 | 0.319 | [−0.032, 0.669] | Inside |
| C · Change in diagonal | −1.905 | −0.175 | 1.540 | [0.550, 2.530] | Open |

![The gap differs by more than one pixel between the two aligned corners in A. Two other intervals fit inside the one-pixel band. Four cross a size boundary.](effects.png)

The two-sided intervals use a Bonferroni correction across all seven comparisons, about 99.286% coverage each. A sign is resolved only if the interval excludes zero. “Inside” requires both limits strictly within ±1 px. “Beyond” requires both beyond the same boundary. “Open” leaves that size question unsettled.

In A, moving the whole scene down contributes **+0.884 px** to the gap on average. Reversing the ray at a fixed pin contributes **+1.203 px**. Both signs are positive. Neither size is resolved relative to one pixel. Their sum is exactly the aligned diagonal by construction. It gives **+2.087 px** and clears the one-pixel criterion. Its interval still crosses two pixels. The negative aligned-minus-opposed contrast can reflect alignment or proximity to a vertical boundary.

## What does each readout contribute?

The joint readout recovered 17.317 px of the true 32 px separation in A, compared with 18.059 px for the parent. The retention ratio was 95.89% with a pointwise 95% interval of 95.01–96.77%. Both readouts substantially underestimate the size of the distance edit. In B the ratio reached 109.42%, yet the joint response was only 10.133 px.

![The parent and joint readouts change together under some reversals. Each point is an unscaled mean separation, with a pointwise 95% interval.](gains.png)

The upper aligned cell in A retained 87.64% [86.45%, 88.83%]. The lower aligned cell retained 99.17% [97.67%, 100.66%]. The respective gaps were −0.459 and +1.627 px. The change in log retention was +0.124 [0.105, 0.142]. These are descriptive cell summaries. The protected diagonal tests the difference in gaps. Its parent component fell 1.709 px while the joint component rose only 0.549 px.

**The choice of anchor matters.** In B, reversing the ray reduced the parent response by 1.945 px and the joint response by 1.841 px. Their gap changed by just −0.091 px. The adjusted interval spans zero and lies inside ±1 px. This small relative difference can coexist with appreciable changes in both readouts. Matching x as well, the A-inner ray effect was +1.375 px, and the paired A-inner minus B difference was +1.466 [1.110, 1.822] px.

Because the renderer produces exact vertical mirrors, a function only of unsigned vertical edge distances would have zero pin, ray and diagonal contrasts in A. All three adjusted intervals exclude zero. Signed button height, pin and arm location, patch phase and nonlinear interactions remain plausible contributors. The B contrast does not show a common signed gap effect across anchors. The two endpoints cannot both stay fixed when the direction changes.

The ray contrasts also varied with the drawing. Right minus left was −0.672 px in A and −0.917 px in B. Fitted trends across 96 px of reference distance were −2.485 and +2.323 px, respectively. The planned linear height residual was −3.647 [−5.232, −2.063] px. A simple additive linear account of signed heights and a common ray term misses this pattern. Nonlinear position dependence remains possible. These diagnostics use pointwise intervals.

**Near the boundary, the average conceals a change across corners.** In C the average gap changed by −0.205 px across the lateral move and by −0.524 px across the interior move. Their difference fits inside ±1 px. The corresponding lower-minus-upper diagonal changed by +1.337 and −0.203 px. Their difference of +1.540 px has a resolved positive sign and an open size. This comparison is conditional on the ten cells with room for both moves. Nonlinear sensitivity to horizontal position could produce it.

## Does the whole prediction drift?

An offset shared by the inward and outward images cancels in their difference. The [descriptive placement check](placement-plan.md), recorded after launch and before viewing scores, therefore measures drift of the individual margin predictions. It uses all 37,440 images at the three common levels, with the reference and both radial edits paired separately. Every shift preserves the true margin.

| View | Shift | Blocks | Parent RMS | Joint RMS | MS drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | Vertical | 720 | 15.02 | 12.28 | 33.2% |
| B | Vertical | 720 | 13.24 | 11.54 | 24.1% |
| C | Vertical | 480 | 11.01 | 10.20 | 14.2% |
| A on C blocks | Vertical | 480 | 15.10 | 12.59 | 30.5% |
| A | Horizontal | 720 | 7.66 | 6.42 | 29.7% |
| C | Horizontal | 480 | 5.95 | 5.87 | 2.6% |
| A on C blocks | Horizontal | 480 | 7.72 | 6.61 | 26.9% |

RMS is the root mean squared change in pixels. The drop is one minus the ratio of **mean squares**. Vertical shifts span 30–48 px and horizontal shifts are 28 px. They can affect patch phase differently. In A the joint separation itself changed by 7.71 px RMS under vertical translation, despite a signed mean change of only +0.803 px. Opposite changes can cancel on average.

The lateral comparison is particularly revealing. On the same 480 blocks, the horizontal mean square fell by 26.9% in the interior and just 2.6% at the lateral placements. Mean absolute margin error over all five levels was 16.49 px in the interior and 32.22 px laterally for the joint readout. C’s 100.80% retention relative to its own parent does not imply accurate absolute margins.

## What do the controls say?

**Other frozen readouts also show the diagonal.** At equal translation strength the translation-only and permuted controls gave A diagonal gaps of +2.227 and +2.244 px against the same scaled parent. In A their vertical drift was 12.02 and 12.04 px RMS, slightly below the joint value of 12.28. The joint horizontal RMS of 6.42 was lower than their 6.79 and 6.80. The joint method has no uniform advantage in these descriptive comparisons.

**Zero-margin edits still move the estimates.** In A the joint readout changed by +9.423 px inward and −7.894 px outward. The matched 16 px turns toward and away from vertical changed the prediction by +2.047 and −1.196 px despite constant true margin. Turn RMS was 6.45 px. Including both turns in the original 28 px horizontal measure gave parent and joint mean squares of 60.20 and 42.37 px². In B the reference-level ray contrast of the joint-minus-scaled-parent scores was +5.615 px even with the reference button matched.

**Clipping affects one sign check.** Below −64 px there was one parent level and no joint level in A, none for either in B and 59 parent and 90 joint levels in C. Neither readout exceeded +64 px. For a like-for-like sensitivity check we applied the same confidence level to raw scores during reporting. The C mean was +0.368 [0.018, 0.719] px raw, versus +0.319 [−0.032, 0.669] clipped. The primary sign remains unresolved. Both intervals fit inside ±1 px. The other six sign classifications agreed. The 10,000 paired bootstrap intervals at the family-adjusted level agreed with all seven primary sign and one-pixel classifications.

**The native answer rarely followed reachability.** For each prompt order we pooled the two Yes and two No token probabilities separately, then averaged the two log odds per image. The individual orders produced 0 and 1,235 positive scores. Their average was positive for **1 of 56,640** nonblank images, negative for 56,639 and tied for none. The single positive was among 33,408 reachable images. This template supplies little evidence that the model uses the decoded margin in its answers.

## Scope and reproducibility

The study used Qwen2-VL-7B-Instruct at image_mean_6 with 15 frozen columns. All 720 paired blocks were retained. Each of 15 length and margin combinations had 24 draws per horizontal side. A and B used 30 strata and C used 20. Strata and blocks within strata received equal weight. Uncertainty uses within-stratum variances and Welch–Satterthwaite degrees of freedom. Repeated edits and prompt orders are paired observations. Two prescore duplicate draws were replaced under the fixed collision rule. The independence approximation ignores that rare conditioning.

Scene, order and bootstrap seeds were 2026121901, 2026121902 and 2026121903. Model seed was 20261115. The 28,800 A, 8,640 B and 19,200 C images plus 720 logical blank levels gave 114,720 prompt scores. With 1,408 cached blank calls, 16 replays, four fresh repeats and 45 historical checks, the total was 113,377 physical forwards.

The [protocol](protocol.md) limits the evidence to a horizontal arm, a 24° reference ray, a reflection-symmetrized renderer and a 448 px frame. This follow-up addresses a question raised by an earlier generator. Its changed pose and rendering prevent direct replication claims. No earlier validation observations entered these estimates. Both official tests remain sealed. No fitting, model intervention or threshold change followed.

## What should the next experiment test?

The most useful next check is whether the same frozen readout preserves its distance response across arm orientations, particularly in the upper aligned configuration. A fresh design could vary arm angle and rendering separately while keeping the anchor and lateral comparisons paired. This is a proposal. The present results do not justify opening an official test or selecting an intervention.

## Provenance and review

The [earlier validation](../2026-12-18-joint-validation/README.md) motivated this question. Here the 720 blocks were newly drawn. The [archived protocol](protocol.md) specifies the model revision, generator, primary comparisons, resampling and resource plan. The [placement supplement](placement-plan.md) was recorded after launch and before inspecting predictions. During reporting we added intervals for the raw scores at the same confidence level as the primary analysis. Neither addition changes the primary decisions.

Codex assisted with the design, implementation and analysis. Claude CLI accepted the December 19 scientific note in its first results review. A separate local calculation recovered the seven decisions, the 10,000 paired bootstrap resamples and the answer counts from the stored scores. The absolute drift check paired the named image levels a second way. These checks use the same observations.

This reading copy retains the reviewed text and its two result figures. It adds navigation, an illustration of the matched conditions, a proposed next question and this provenance record. The review applies to the scientific note. Its original SHA-256 is `23b78fab8b75aebdff1652dd4a8ccead06508c894f6eed453bc1a28f74c677b5`.
