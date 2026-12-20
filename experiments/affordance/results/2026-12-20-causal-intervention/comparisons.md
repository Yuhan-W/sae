# Q4 B · Matched comparisons

[Results](README.md) · [Protected tests](decisions.md) · [Row definitions](methods.md)

All changes are measured from the same unpatched receiver within each directed pair. Arm length and button distance use a sign oriented toward increasing reach margin. Negative wording carries an extra sign reversal for reach answers. Dot changes point toward the donor half. Geometry is measured in pixels. Answer changes use log odds. Tiny values use scientific notation.

D is the natural edit, M the local write, G the full visual write, V reverse, L relocated and Q the three-draw mean. T transplants the last prefix state. C restores that state in the local run. The intervals on M − D, M − G and the context difference are descriptive, pointwise 95% paired Welch intervals. The separate decision appendix contains all inference used for the conclusions.

## Geometry across paired conditions

Each row averages 90 groups. The two differences use the covariance within each drawing.

| Measure | D | M | G | M − D | M − G |
| --- | --- | --- | --- | --- | --- |
| Length · block 6 | +9.30149 | +0.55132 | +9.30149 | −8.75017 [−9.65258, −7.84775] | −8.75017 [−9.65258, −7.84775] |
| Length · block 24 | +6.22958 | +0.91885 | +5.25435 | −5.31073 [−6.14193, −4.47953] | −4.33550 [−5.13189, −3.53910] |
| Length · parent | +12.70907 | +0.64815 | +12.70907 | −12.06092 [−12.81800, −11.30385] | −12.06092 [−12.81800, −11.30385] |
| Length · joint | +12.35481 | +0.72477 | +12.35481 | −11.63004 [−12.33290, −10.92717] | −11.63004 [−12.33290, −10.92717] |
| Distance · block 6 | +8.28782 | +0.54462 | +8.28782 | −7.74321 [−8.38868, −7.09773] | −7.74321 [−8.38868, −7.09773] |
| Distance · block 24 | +7.36769 | +1.73157 | +7.10792 | −5.63612 [−6.53861, −4.73364] | −5.37635 [−6.27068, −4.48203] |
| Distance · parent | +10.08321 | +0.56498 | +10.08321 | −9.51823 [−10.29245, −8.74400] | −9.51823 [−10.29245, −8.74400] |
| Distance · joint | +8.73380 | +0.44380 | +8.73380 | −8.29000 [−8.93958, −7.64042] | −8.29000 [−8.93958, −7.64042] |

| Measure | M | V | L | Q1 | Q2 | Q3 | Q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Length · block 6 | +0.55132 | −0.55146 | +0.55137 | +0.03623 | +0.04053 | −0.00491 | +0.02395 |
| Length · block 24 | +0.91885 | −0.47491 | +0.16167 | +0.01786 | −0.09152 | +0.02754 | −0.01537 |
| Length · parent | +0.64815 | −0.64821 | +0.64809 | −0.08406 | −0.05354 | −0.01191 | −0.04983 |
| Length · joint | +0.72477 | −0.72464 | +0.72465 | −0.11404 | −0.06410 | +0.01275 | −0.05513 |
| Distance · block 6 | +0.54462 | −0.54453 | +0.54477 | +0.02629 | +0.01336 | −0.00133 | +0.01277 |
| Distance · block 24 | +1.73157 | −1.24286 | +0.18959 | +0.03686 | −0.13805 | +0.07712 | −0.00802 |
| Distance · parent | +0.56498 | −0.56500 | +0.56513 | +0.01380 | −0.02352 | −0.02190 | −0.01054 |
| Distance · joint | +0.44380 | −0.44379 | +0.44412 | −0.02228 | −0.00931 | −0.04042 | −0.02400 |

## Geometry by edit direction

Both rows are aligned with the target sign. Shorter and outward moves have already been sign-reversed. Negative values point against the prescribed change. Each row still uses all 90 groups.

| Measure | Move | D | M | G | M − D | M − G |
| --- | --- | --- | --- | --- | --- | --- |
| Length · block 6 | Longer | +7.56125 | +0.49937 | +7.56125 | −7.06189 | −7.06189 |
| Length · block 6 | Shorter | +11.04172 | +0.60327 | +11.04172 | −10.43845 | −10.43845 |
| Length · block 24 | Longer | +5.57962 | +0.97607 | +4.60229 | −4.60356 | −3.62622 |
| Length · block 24 | Shorter | +6.87955 | +0.86164 | +5.90641 | −6.01790 | −5.04477 |
| Length · parent | Longer | +11.34162 | +0.54819 | +11.34162 | −10.79343 | −10.79343 |
| Length · parent | Shorter | +14.07652 | +0.74810 | +14.07652 | −13.32841 | −13.32841 |
| Length · joint | Longer | +10.91993 | +0.69379 | +10.91993 | −10.22615 | −10.22615 |
| Length · joint | Shorter | +13.78968 | +0.75575 | +13.78968 | −13.03393 | −13.03393 |
| Distance · block 6 | Inward | +8.16537 | +0.54485 | +8.16537 | −7.62051 | −7.62051 |
| Distance · block 6 | Outward | +8.41028 | +0.54438 | +8.41028 | −7.86590 | −7.86590 |
| Distance · block 24 | Inward | +6.82713 | +1.53616 | +6.67791 | −5.29097 | −5.14175 |
| Distance · block 24 | Outward | +7.90826 | +1.92698 | +7.53794 | −5.98127 | −5.61096 |
| Distance · parent | Inward | +9.21673 | +0.56865 | +9.21673 | −8.64808 | −8.64808 |
| Distance · parent | Outward | +10.94969 | +0.56131 | +10.94969 | −10.38838 | −10.38838 |
| Distance · joint | Inward | +7.99889 | +0.45087 | +7.99889 | −7.54802 | −7.54802 |
| Distance · joint | Outward | +9.46872 | +0.43674 | +9.46872 | −9.03198 | −9.03198 |

## Answers across paired conditions

Each row averages 90 groups. The two differences use the covariance within each drawing.

| Measure | D | M | G | M − D | M − G |
| --- | --- | --- | --- | --- | --- |
| Length · positive | −0.00312 | −0.00260 | −0.00173 | +0.00052 [−0.00560, +0.00663] | −0.00087 [−0.00719, +0.00545] |
| Length · negative | +0.00416 | +0.00121 | +0.00156 | −0.00295 [−0.00912, +0.00322] | −0.00034 [−0.00628, +0.00559] |
| Distance · positive | +0.01840 | +0.00278 | +0.01424 | −0.01562 [−0.02158, −0.00967] | −0.01146 [−0.01731, −0.00560] |
| Distance · negative | +0.01198 | +0.00417 | +0.00642 | −0.00781 [−0.01310, −0.00252] | −0.00226 [−0.00829, +0.00377] |
| Dot half | +0.95828 | +0.28783 | +0.95586 | −0.67045 [−0.71666, −0.62424] | −0.66802 [−0.71318, −0.62287] |

| Measure | M | V | L | Q1 | Q2 | Q3 | Q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Length · positive | −0.00260 | −0.00260 | +0.00139 | −0.00382 | −0.00017 | −0.00052 | −0.00150 |
| Length · negative | +0.00121 | −0.00069 | −0.00052 | −0.00278 | −0.00069 | +0.00087 | −0.00087 |
| Distance · positive | +0.00278 | −0.00347 | −0.00104 | −0.00017 | −0.00139 | +0.00191 | +0.00012 |
| Distance · negative | +0.00417 | +0.00139 | −0.00156 | +2.49e−07 | +0.00417 | −0.00243 | +0.00058 |
| Dot half | +0.28783 | −0.04410 | +0.11145 | −0.00625 | −0.00243 | −0.00868 | −0.00579 |

## Answers by edit direction

Both rows are aligned with the target sign. Shorter and outward moves have already been sign-reversed. Negative values point against the prescribed change. Each row still uses all 90 groups.

| Measure | Move | D | M | G | M − D | M − G |
| --- | --- | --- | --- | --- | --- | --- |
| Length · positive | Longer | −0.00694 | −0.00243 | +4.54e−06 | +0.00451 | −0.00243 |
| Length · positive | Shorter | +0.00070 | −0.00278 | −0.00347 | −0.00348 | +0.00069 |
| Length · negative | Longer | +0.00486 | +0.00451 | +0.00069 | −0.00034 | +0.00382 |
| Length · negative | Shorter | +0.00347 | −0.00208 | +0.00243 | −0.00555 | −0.00451 |
| Distance · positive | Inward | +0.01597 | +0.00799 | +0.01423 | −0.00799 | −0.00625 |
| Distance · positive | Outward | +0.02083 | −0.00243 | +0.01424 | −0.02326 | −0.01667 |
| Distance · negative | Inward | +0.01840 | +0.00729 | +0.00694 | −0.01111 | +0.00035 |
| Distance · negative | Outward | +0.00556 | +0.00104 | +0.00590 | −0.00451 | −0.00486 |
| Dot half | Reference to arc | +0.95828 | +0.28957 | +0.95759 | −0.66871 | −0.66802 |
| Dot half | Arc to reference | +0.95828 | +0.28610 | +0.95412 | −0.67219 | −0.66803 |

## Decomposing the answer change

M equals the sum of C and M − C on this scale. T measures a transplant into the otherwise clean state. The last column compares these two contexts. The odd and even terms are half the difference and half the sum of M and V.

| Measure | M | C | M − C | T | T − (M − C) |
| --- | --- | --- | --- | --- | --- |
| Length · positive | −0.00260 | +0.00226 | −0.00486 | −0.00365 | +0.00121 [−0.00378, +0.00621] |
| Length · negative | +0.00121 | +0.00087 | +0.00035 | −0.00174 | −0.00208 [−0.00814, +0.00398] |
| Distance · positive | +0.00278 | −0.00208 | +0.00486 | +0.00573 | +0.00087 [−0.00517, +0.00691] |
| Distance · negative | +0.00417 | +0.00139 | +0.00278 | +0.00330 | +0.00052 [−0.00419, +0.00523] |
| Dot half | +0.28783 | +0.03541 | +0.25242 | +0.26006 | +0.00764 [−0.00485, +0.02012] |

| Measure | M | V | Odd | Even |
| --- | --- | --- | --- | --- |
| Length · positive | −0.00260 | −0.00260 | −2.10e−07 | −0.00260 |
| Length · negative | +0.00121 | −0.00069 | +0.00095 | +0.00026 |
| Distance · positive | +0.00278 | −0.00347 | +0.00313 | −0.00035 |
| Distance · negative | +0.00417 | +0.00139 | +0.00139 | +0.00278 |
| Dot half | +0.28783 | −0.04410 | +0.16597 | +0.12187 |

## Variation behind the signed answer means

The first row for each measure summarizes the signed average across two moves within a group. The second describes individual aligned moves. The latter remain paired within groups. Quantiles describe the empirical distributions. A tail is a strict exceedance in the stated direction.

| Measure | Count | Mean | Mean absolute | 2.5% | Median | 97.5% | Below −0.01 | Above +0.01 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Length · positive | 90 | −0.00260 | +0.01371 | −0.03125 | −1.17e−06 | +0.03124 | 35 | 27 |
| Length · positive | 180 | −0.00260 | +0.02968 | −0.06250 | −3.41e−06 | +0.06249 | 70 | 56 |
| Length · negative | 90 | +0.00121 | +0.01302 | −0.03125 | −4.30e−08 | +0.03125 | 27 | 33 |
| Length · negative | 180 | +0.00121 | +0.02587 | −0.06249 | +5.82e−08 | +0.06249 | 56 | 58 |
| Distance · positive | 90 | +0.00278 | +0.01354 | −0.03124 | +3.72e−06 | +0.03125 | 22 | 37 |
| Distance · positive | 180 | +0.00278 | +0.02673 | −0.06248 | +8.63e−07 | +0.06250 | 60 | 66 |
| Distance · negative | 90 | +0.00417 | +0.01250 | −0.03125 | +1.87e−06 | +0.03125 | 19 | 37 |
| Distance · negative | 180 | +0.00417 | +0.02639 | −0.06249 | +9.84e−07 | +0.06250 | 54 | 60 |

## Wording and order

Local effects use the same polarity alignment in either listing order. The paired estimate averages orders before combining templates. Each template estimate uses 90 groups.

| Edit | Template | Yes listed first | No listed first | Paired |
| --- | --- | --- | --- | --- |
| Length | pos A | −0.00278 | −0.00417 | −0.00347 |
| Length | pos B | −0.00070 | −0.00278 | −0.00174 |
| Length | neg A | −0.00208 | −0.00069 | −0.00139 |
| Length | neg B | +0.00625 | +0.00139 | +0.00382 |
| Distance | pos A | −0.00069 | +0.00347 | +0.00139 |
| Distance | pos B | +0.00347 | +0.00486 | +0.00417 |
| Distance | neg A | +0.00903 | +0.00486 | +0.00694 |
| Distance | neg B | +0.00278 | +4.48e−07 | +0.00139 |

## Ratios of means

These descriptive summaries use the 10,000 whole-group resamples. Each denominator stayed positive. Direct paired differences determine all decisions. No ratio is used for reach log odds.

| Measure | M / D | 2.5% | 97.5% |
| --- | --- | --- | --- |
| Length · block 6 | 5.93% | 5.05% | 6.83% |
| Length · block 24 | 14.75% | 12.24% | 17.31% |
| Length · parent | 5.10% | 4.44% | 5.76% |
| Length · joint | 5.87% | 5.20% | 6.54% |
| Distance · block 6 | 6.57% | 5.92% | 7.24% |
| Distance · block 24 | 23.50% | 20.44% | 26.95% |
| Distance · parent | 5.60% | 4.88% | 6.35% |
| Distance · joint | 5.08% | 3.92% | 6.24% |
| Dot half | 30.04% | 28.10% | 31.95% |
