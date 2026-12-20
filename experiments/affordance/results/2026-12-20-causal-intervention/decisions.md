# Q4 B · Decision appendix

[Results](README.md) · [Intervention key](methods.md#what-the-rows-represent) · [Matched comparisons](comparisons.md) · [Error allocation](operations.md#b-error-accounting)

All 53 prespecified fresh checks use 90 independent drawings in 30 strata. The two development calibration checks use ten ordinary development groups. Signs and equivalence are separate decisions. An unmet screen means that the required inequality was not established. All tests use strict comparisons before rounding. Each conjunction requires all of its specified components. Descriptive checks have no additional share of the 0.05 error budget.

The main analysis clips scores and uses raw Yes odds for generic calibration. The bootstrap column repeats the comparison with 10,000 within-stratum resamples of paired drawings. Agreement refers to the corresponding statistical screen. The t or Hoeffding result remains the decision. Both-ends accuracy and gain are in proportion units. Geometry is in pixels. Other endpoints are in log odds.

## Can a visual write move the dot answer?

The natural both-endpoints accuracy lower bound must exceed 0.5. V must have an upper bound below zero. Each other lower bound must exceed zero. Each component uses one-sided α = 0.005, with a Hoeffding bound on each binary or paired-accuracy quantity. M, D and the controls use signed donor-directed changes.

| Contrast | Mean | Main bound | Screen | Bootstrap | Agree | Raw bound | Raw screen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Natural both correct | +0.94444 | Lower +0.77288 | Met | Lower +0.88889 | Yes | Lower +0.77288 | Met |
| Natural D | +0.95828 | Lower +0.87815 | Met | Lower +0.89718 | Yes | Lower +0.87815 | Met |
| M − 0.25 D | +0.04826 | Lower +0.01526 | Met | Lower +0.02413 | Yes | Lower +0.01526 | Met |
| M − L | +0.17638 | Lower +0.13781 | Met | Lower +0.14791 | Yes | Lower +0.13781 | Met |
| M − Q | +0.29362 | Lower +0.24938 | Met | Lower +0.26237 | Yes | Lower +0.24938 | Met |
| Reverse V | −0.04410 | Upper −0.02717 | Met | Upper −0.03160 | Yes | Upper −0.02717 | Met |
| Donor accuracy gain | +0.17778 | Lower −0.16536 | Unmet | Lower +0.12222 | No | Lower −0.16536 | Unmet |

## Can a matched generic push move Yes?

Both dev lower bounds use a one-sample t distribution with nine degrees of freedom at one-sided 95% confidence. Every lower bound must be strictly greater than +0.01. The fresh four-way conjunction uses one-sided α = 0.005 per component. No semantic polarity sign is applied.

| Dev wording | Mean | Raw lower | Clipped lower | Raw screen |
| --- | --- | --- | --- | --- |
| Positive wording | +0.09220 | +0.07908 | +0.07908 | Met |
| Negative wording | +0.08829 | +0.07740 | +0.07740 | Met |

| Contrast | Mean | Main bound | Screen | Bootstrap | Agree | Clipped bound | Clipped screen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Arm length · pos | +0.09255 | Lower +0.08663 | Met | Lower +0.08803 | Yes | Lower +0.08663 | Met |
| Arm length · neg | +0.09359 | Lower +0.08853 | Met | Lower +0.08977 | Yes | Lower +0.08853 | Met |
| Button distance · pos | +0.09237 | Lower +0.08600 | Met | Lower +0.08751 | Yes | Lower +0.08600 | Met |
| Button distance · neg | +0.09324 | Lower +0.08720 | Met | Lower +0.08872 | Yes | Lower +0.08720 | Met |

## Does the margin change arrive?

Use two-sided α = 0.010/18. Early delivery requires positive D and positive M − 0.50 D at block 6. With delivery and positive D at block 24, specific transmission requires positive M − 0.25 D, M − L, M − Q and M − V there. A small signed response requires a positive lower bound on M + 0.25 D and a negative upper bound on M − 0.25 D. A negative M interval records a reversal separately.

### Arm length

| Contrast | Mean | Main bound | Screen | Bootstrap | Agree | Raw bound | Raw screen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Block 6 · Natural D | +9.30149 | [+7.49374, +11.10924] | Positive | [+8.04124, +10.57374] | Yes | [+7.49374, +11.10924] | Positive |
| Block 6 · M − 0.50 D | −4.09942 | [−4.91764, −3.28120] | Negative | [−4.68443, −3.52757] | Yes | [−4.91764, −3.28120] | Negative |
| Block 24 · Natural D | +6.22958 | [+4.58145, +7.87771] | Positive | [+5.02337, +7.41767] | Yes | [+4.58145, +7.87771] | Positive |
| Block 24 · Local M | +0.91885 | [+0.53598, +1.30173] | Positive | [+0.64750, +1.19526] | Yes | [+0.53598, +1.30173] | Positive |
| Block 24 · M − 0.25 D | −0.63854 | [−1.09560, −0.18148] | Negative | [−0.98045, −0.32179] | Yes | [−1.09560, −0.18148] | Negative |
| Block 24 · M + 0.25 D | +2.47625 | [+1.81948, +3.13302] | Positive | [+2.02735, +2.91999] | Yes | [+1.81948, +3.13302] | Positive |
| Block 24 · M − L | +0.75719 | [+0.21303, +1.30135] | Positive | [+0.38064, +1.11929] | Yes | [+0.21303, +1.30135] | Positive |
| Block 24 · M − Q | +0.93423 | [+0.48574, +1.38271] | Positive | [+0.62395, +1.24971] | Yes | [+0.48574, +1.38271] | Positive |
| Block 24 · M − V | +1.39377 | [+0.69466, +2.09288] | Positive | [+0.88274, +1.88388] | Yes | [+0.69466, +2.09288] | Positive |

### Button distance

| Contrast | Mean | Main bound | Screen | Bootstrap | Agree | Raw bound | Raw screen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Block 6 · Natural D | +8.28782 | [+7.03367, +9.54197] | Positive | [+7.35161, +9.17162] | Yes | [+7.03754, +9.56710] | Positive |
| Block 6 · M − 0.50 D | −3.59929 | [−4.18686, −3.01173] | Negative | [−4.00554, −3.17309] | Yes | [−4.19977, −3.01331] | Negative |
| Block 24 · Natural D | +7.36769 | [+5.59090, +9.14448] | Positive | [+6.10650, +8.71418] | Yes | [+5.59090, +9.14448] | Positive |
| Block 24 · Local M | +1.73157 | [+1.21726, +2.24588] | Positive | [+1.37255, +2.09400] | Yes | [+1.21929, +2.24989] | Positive |
| Block 24 · M − 0.25 D | −0.11035 | [−0.68898, +0.46827] | Open | [−0.52554, +0.31291] | Yes | [−0.68870, +0.47404] | Open |
| Block 24 · M + 0.25 D | +3.57349 | [+2.79744, +4.34955] | Positive | [+3.04792, +4.11348] | Yes | [+2.80059, +4.35244] | Positive |
| Block 24 · M − L | +1.54198 | [+0.82756, +2.25640] | Positive | [+1.05789, +2.03176] | Yes | [+0.82914, +2.26147] | Positive |
| Block 24 · M − Q | +1.73959 | [+1.12500, +2.35418] | Positive | [+1.29609, +2.16287] | Yes | [+1.12754, +2.35890] | Positive |
| Block 24 · M − V | +2.97443 | [+2.10794, +3.84092] | Positive | [+2.37710, +3.57066] | Yes | [+2.11131, +3.84358] | Positive |

## Does the reach answer move?

Each local signed change uses a 99.5% two-sided interval. A small signed family mean needs both polarity intervals strictly inside ±0.01. For the additional specificity controls each M − L and M − Q lower bound must be positive and the V upper bound negative at one-sided α = 0.0025. A specific answer also requires positive direct effects, the working dot control and early delivery. T and M − C use two one-sided tests at 0.0025 for equivalence inside ±0.01. In the tables T denotes T minus the clean receiver.

### Arm length

| Contrast | Mean | Main bound | Screen | Bootstrap | Agree | Raw bound | Raw screen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pos · Local M | −0.00260 | [−0.00817, +0.00296] | Open · small | [−0.00660, +0.00174] | Yes | [−0.00817, +0.00296] | Open · small |
| pos · M − L | −0.00399 | Lower −0.01130 | Unmet | Lower −0.00972 | Yes | Lower −0.01130 | Unmet |
| pos · M − Q | −0.00110 | Lower −0.00752 | Unmet | Lower −0.00567 | Yes | Lower −0.00752 | Unmet |
| pos · Reverse V | −0.00260 | Upper +0.00279 | Unmet | Upper +0.00139 | Yes | Upper +0.00279 | Unmet |
| pos · Transplant T | −0.00365 | [−0.00967, +0.00238] | Met | [−0.00816, +0.00104] | Yes | [−0.00967, +0.00238] | Met |
| pos · M − C | −0.00486 | [−0.01106, +0.00134] | Unmet | [−0.00937, −0.00035] | No | [−0.01106, +0.00134] | Unmet |
| neg · Local M | +0.00121 | [−0.00465, +0.00708] | Open · small | [−0.00330, +0.00556] | Yes | [−0.00465, +0.00708] | Open · small |
| neg · M − L | +0.00174 | Lower −0.00593 | Unmet | Lower −0.00399 | Yes | Lower −0.00593 | Unmet |
| neg · M − Q | +0.00208 | Lower −0.00428 | Unmet | Lower −0.00266 | Yes | Lower −0.00428 | Unmet |
| neg · Reverse V | −0.00069 | Upper +0.00491 | Unmet | Upper +0.00347 | Yes | Upper +0.00491 | Unmet |
| neg · Transplant T | −0.00174 | [−0.00756, +0.00409] | Met | [−0.00608, +0.00278] | Yes | [−0.00756, +0.00409] | Met |
| neg · M − C | +0.00035 | [−0.00716, +0.00785] | Met | [−0.00521, +0.00607] | Yes | [−0.00716, +0.00785] | Met |

### Button distance

| Contrast | Mean | Main bound | Screen | Bootstrap | Agree | Raw bound | Raw screen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pos · Local M | +0.00278 | [−0.00258, +0.00814] | Open · small | [−0.00139, +0.00677] | Yes | [−0.00258, +0.00814] | Open · small |
| pos · M − L | +0.00382 | Lower −0.00374 | Unmet | Lower −0.00174 | Yes | Lower −0.00374 | Unmet |
| pos · M − Q | +0.00266 | Lower −0.00407 | Unmet | Lower −0.00249 | Yes | Lower −0.00407 | Unmet |
| pos · Reverse V | −0.00347 | Upper +0.00129 | Unmet | Upper +0.00017 | Yes | Upper +0.00129 | Unmet |
| pos · Transplant T | +0.00573 | [−0.00077, +0.01223] | Unmet | [+0.00087, +0.01042] | Yes | [−0.00077, +0.01223] | Unmet |
| pos · M − C | +0.00486 | [−0.00251, +0.01223] | Unmet | [−0.00069, +0.01042] | Yes | [−0.00251, +0.01223] | Unmet |
| neg · Local M | +0.00417 | [−0.00138, +0.00971] | Open · small | [+0.00017, +0.00816] | No | [−0.00138, +0.00971] | Open · small |
| neg · M − L | +0.00573 | Lower −0.00229 | Unmet | Lower +0.00000 | No | Lower −0.00229 | Unmet |
| neg · M − Q | +0.00359 | Lower −0.00289 | Unmet | Lower −0.00133 | Yes | Lower −0.00289 | Unmet |
| neg · Reverse V | +0.00139 | Upper +0.00692 | Unmet | Upper +0.00521 | Yes | Upper +0.00692 | Unmet |
| neg · Transplant T | +0.00330 | [−0.00212, +0.00871] | Met | [−0.00087, +0.00729] | Yes | [−0.00212, +0.00871] | Met |
| neg · M − C | +0.00278 | [−0.00401, +0.00957] | Met | [−0.00226, +0.00798] | Yes | [−0.00401, +0.00957] | Met |

## Sensitivity and guardrails

| Family and wording | Inside ±0.005 | Inside ±0.01 | Inside ±0.02 | M changes above zero | Below zero |
| --- | --- | --- | --- | --- | --- |
| Arm length · pos | False | True | True | 38 | 52 |
| Arm length · neg | False | True | True | 45 | 45 |
| Button distance · pos | False | True | True | 59 | 31 |
| Button distance · neg | False | True | True | 54 | 36 |

No answer score clipped. The largest fraction of clipped geometry levels was 4/720. See [inference and sensitivity](README.md#inference-and-sensitivity). Within a paired family a shared clean receiver contributes to both edit contrasts. Absolute changes and tail counts are in [the distribution table](comparisons.md#variation-behind-the-signed-answer-means). A sign change, a threshold disagreement with the raw analysis or clipping of more than 5% of relevant levels limits the corresponding weak-effect or transfer interpretation.

Clipped analysis · 4 of 53 bootstrap comparisons differed. The affected comparisons were `dot/gain`, `arm/pos/M-C`, `radial/neg/M`, `radial/neg/M-L`.

Raw analysis · 4 of 53 bootstrap comparisons differed. The affected comparisons were `dot/gain`, `arm/pos/M-C`, `radial/neg/M`, `radial/neg/M-L`.
