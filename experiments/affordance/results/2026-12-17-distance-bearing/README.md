# Q4 · Does the readout follow distance when the button turns?

[Q4 overview](../../README.md) · [Previous transfer results](../2026-12-17-phase1/README.md) · [Reproduce these estimates](../../polar/README.md)

For a freely rotating arm of maximum length $L$, the reach margin is $L-d$. Moving the button center along a ray changes its distance $d$ from the pin. Moving it around the pin leaves that margin fixed. We measured both changes within scenes using a frozen predictor trained on arm-length edits.

**Distance drove the larger response, and bearing still mattered.** At matched 16 px displacements, the predicted margin changed by 13.32 px RMS for radial moves and 6.91 px for turns. In a separate panel where the button kept its horizontal offset from the pin, the small turn accompanying a change of radius reduced average prediction error. This advantage was small in the 28 px offset subgroup. At the answer level, the one tested question favored “No” on every nonblank image after averaging the two option orders.

![Matched displacements and the two components of the fixed-offset edit](results.png)

The diamond shows the two panel RMS values in A. The right-hand plot reports means in B. Labels are rounded separately. The [geometry diagram](geometry.png) shows why a fixed 24° turn would give an unfair displacement comparison. The two panels have separate samples and estimates.

<details>
<summary>Inspect the matched displacements and the two paths through the same edit</summary>

![Planned displacements for two representative scenes](geometry.png)

</details>

## A · Hold the amount of motion fixed

Among 240 scenes, 219 had a larger mean squared response to radial motion and 21 had a larger response to angular motion. Each scene supplied two radial steps and two equal-length chords starting at 24° from vertical. The true changes were +16 and −16 px along the ray and zero for both turns.

| Response to a 16 px move | Mean absolute change, px | RMS change, px | 95% interval for RMS |
|---|---:|---:|---:|
| Radial | 11.25 | 13.32 | 12.81 to 13.80 |
| Bearing only | 5.45 | 6.91 | 6.28 to 7.48 |

The prespecified paired mean-square difference, angular minus radial, was **−129.60 px²** [−142.82, −116.38]. An ideal margin readout would give −256 px². The measured gap reflects both angular sensitivity and compression of the signed radial response. The RMS ratio of 0.52 describes these two response magnitudes. It is not a fraction of explained variance.

### Does one radial response carry over to another ray?

We repeated the same inward and outward steps along a second ray in each scene. For a given ray, the centered response is half the difference between the inward and outward predictions. Its ideal value is 16 px.

| Bearing | Mean inward change | Mean outward change | Mean centered response |
|---|---:|---:|---:|
| 24° | +9.96 | −10.40 | 10.18 |
| 48° | +9.08 | −8.61 | 8.84 |

Changing rays reduced the mean centered response by 1.34 px [0.71, 1.97 reduction]. The 48° minus 24° difference in radial changes was −0.88 px inward and +1.79 px outward. Its RMS across both steps was 11.13 px. Scene variation was substantial even where the signed mean was small.

At each fixed radius, changing the bearing from 24° to 48° also shifted the predicted level. The means at the inner, reference and outer radii were +1.97, +2.85 and +4.64 px. The corresponding RMS values were 8.69, 9.18 and 9.74 px. These longer, variable displacements test offsets that a change contrast can cancel.

### What if the arm turns too?

The button-only turn at the reference radius changed the prediction by +2.85 px on average. After turning the arm through the same signed 24° first, the button effect was +0.73 px. Their interaction was −2.12 px [−3.27, −0.98]. Arm-only means at the two button positions were +2.82 and +0.70 px. Moving both objects together preserved their angular separation and still produced 13.78 px RMS drift.

The button-only turn reduced the smaller arm–button separation in 128 scenes and increased it in 112. Mean button effects were +1.65 and +4.23 px respectively. Mean joint-turn effects were +1.08 and +6.39 px in those same subsets. Relative separation alone cannot account for a response to the joint turn. The experiment leaves several possibilities, including image position, arm orientation and visual grid alignment.

## B · Decompose the original fixed-horizontal-offset edit

In 240 different scenes, keeping the horizontal pin-to-button offset $h$ fixed changes the bearing to $\arcsin(h/d)$ as the radius changes. We scored both intermediate images for each step. The two paths ended at the same image.

| Edit | Radius first | Bearing second | Bearing first | Radius second | Total |
|---|---:|---:|---:|---:|---:|
| Inward | +10.48 | −0.14 | +2.07 | +8.28 | +10.35 |
| Outward | −8.33 | −2.43 | +0.05 | −10.82 | −10.77 |

Entries are mean changes in predicted margin, in px. Both path sums equal the total before rounding. Averaging the paths assigns half the interaction to each factor. The mean radius and bearing components were +9.38 and +0.96 px inward, and −9.58 and −1.19 px outward. Across both steps, the bearing component had RMS 4.65 px. The difference between the two bearing legs had RMS 11.09 px. The allocation depends on the path convention.

**The turn partly offset fixed-ray prediction errors on average.** Change RMSE fell from 10.42 px on the original ray to 8.81 px with the horizontal offset held constant. The prespecified paired MSE difference, coupled minus fixed-ray, was **−31.06 px²** [−42.39, −19.72]. The difference was −16.63 px² inward and −45.49 px² outward. Error fell in 171 scenes and rose in 69 when averaging the two squared errors per scene.

For fixed-ray error $e$ and the additional bearing leg $a$ at the new radius, the change in squared error is $2ea+a^2$. The mean cross term was −81.41 px² and the added square was +50.35 px². This accounting describes error cancellation, without establishing that the model performs a corrective operation.

| Horizontal offset | Scenes | Coupled minus fixed-ray MSE, px² |
|---|---:|---:|
| 20 px | 76 | −46.51 |
| 24 px | 85 | −44.70 |
| 28 px | 79 | −1.51 |

The last subgroup weakens a general claim that coupling helps. Offset was sampled between scenes. Its association with the effect is descriptive. The small turns here differ from the 16 px chords in A. The pin was displaced 48 px horizontally to protect all intermediate images, beyond the 36–44 px training range for these scenes.

## Controls and sensitivity

All four controls leave the true margin fixed. The table reports RMS changes of the primary predictor, in px, for one paired observation per scene.

| Panel | Side-flipping arc | Arm rotation, 30° | Mirror | Vertical translation, 8 px |
|---|---:|---:|---:|---:|
| A | 9.53 | 13.00 | 11.70 | 11.17 |
| B | 9.33 | 13.08 | 10.24 | 9.97 |

For negative and positive rotation signs, the respective RMS values were 13.39 and 12.60 px in A (121 and 119 scenes), and 13.83 and 12.30 px in B (118 and 122). Translation is a separate sensitivity control. It is not an estimate of stochastic noise.

The two blank backgrounds yielded raw primary margins of +169.44 px on ivory and +138.74 px on light gray. Both saturated at +64 px. Identical blank and prompt combinations replayed exactly. A blank has no reach target. Its extreme outputs caution against interpreting an extrapolated value as a physical margin.

The primary prediction exceeded the clipping range on one nonblank level in A and none in B. A’s mean-square difference was −129.83 px² without clipping and −128.60 px² in the 239 scenes with no nonblank clipping. B’s estimate stayed at −31.06 px². The same two estimates for the earlier 60-group arm-trained fit were −85.30 and −26.13 px² with clipping. The complementary 120-group radial-trained predictor had arm-change RMSEs of 8.82 and 8.70 px on the two A rays, and 9.08 px on B’s reference ray. These are fixed-fit sensitivities.

Each panel contained 144 edits crossing the reach boundary in 144 scenes and 336 edits preserving reach status in 240 scenes per matched edit family. With equal within-scene weighting, the respective change RMSEs were 10.05 and 10.23 px for A’s 24° radial edits, 9.91 and 10.51 px for B’s fixed-ray edits, and 8.78 and 8.84 px for B’s coupled edits. The [full strata](tables/strata.csv) include all starting lengths and margins, signs and nuisance assignments. The [crossing table](tables/crossing.csv) reports ordering, gain, raw change and errors.

## Does the model answer accordingly?

For the new scenes we scored only P1 positive reach template A. The [frozen prompt records](prompt_trace.json) show that the forward order ends in “Answer Yes or No.” and the reverse order ends in “Answer No or Yes.” for every color pairing. We merged lowercase and capitalized surfaces, computed the log probability of Yes minus that of No and averaged the two option orders. In A, the radial and matched angular responses had RMS 0.0706 and 0.0690 logits. Their angular-minus-radial mean-square difference was −0.00023 logit² [−0.00096, +0.00050]. The interval spans zero. The signed radial changes averaged +0.0232 and −0.0156 logits inward and outward. The corresponding coupled changes in B averaged +0.0258 and −0.0216 logits.

| Panel | Nonblank images | Geometrically reachable | Favor Yes with Yes first | Favor Yes with No first | Favor Yes after averaging |
|---|---:|---:|---:|---:|---:|
| A | 4,320 | 2,400 | 0 | 274 | 0 |
| B | 3,120 | 1,728 | 0 | 134 | 0 |

No paired score tied. The signs summarize scored candidate margins, not generated responses. In both panels, the two candidates together received about 0.998 mean probability mass on nonblank inputs. A readout sensitive to distance therefore coexists with an answer preference that never switches after order averaging for this wording. No causal use, multi-template behavioral gate or general model inability follows.

## How much weight should these results carry?

This was a prospective diagnostic after earlier development results. We froze the [protocol](../../polar/protocol.md), both training sizes and directions, the mean of 256 image states at zero-based language block 6, and the ±64 px level clip. The primary predictor was trained on 120 scene groups. Each panel had 60 length-by-margin-by-side-by-ray strata with four independent draws each. Seeds were 2026121711 and 2026121712. We used the unchanged Qwen2-VL-7B-Instruct revision recorded in the [run manifest](metrics.json). No refitting, test-image scoring, threshold revision or intervention took place.

All displayed intervals are approximate pointwise 95% intervals conditional on this sampling grid and frozen fit. They use within-stratum scene variation and Welch–Satterthwaite degrees of freedom. RMS bounds transform intervals for mean squares. They exclude uncertainty across training sets, models and prompts and have no familywise calibration. The [input audit](raster_steps.json) found mean realized centroid steps of 15.98 and 16.00 px in the matched comparison, affecting 3.502 and 3.425 visual grid cells on average. Holding analytic displacement fixed cannot hold Cartesian displacement components or patch placement fixed.

The GPU run completed in 1,663 allocated seconds on one A100. All 480 groups were retained. The eight smoke groups counted once. There were 15,840 logical answer scores, 928 cached blank scores, 16 prompt replays, four fresh repeats and 45 historical checks, for 14,977 physical forwards. The archived reference matched exactly. The server checked all 480 feature shards against the affine map. Four example feature shards were also checked locally. Archived predictions reproduced [all nine tables](tables/) and a [second implementation](../../polar/verify.py) reconstructed the two primary estimates and intervals from individual levels. Post-run [accounting](metrics.json) leaves 1,914 s of the Phase 1 planning allowance after protecting 4,543 s for the two original layouts. Neither official test was opened.

**Next decision.** Keep the tests closed. Before collecting more scenes for this predictor, test whether sensitivity to placement can be reduced while retaining radial and arm responses on new groups. A useful next design would move the pin and button together across several grid offsets, cross those translations with the same radial and angular moves, and retain the native answer controls. This is a proposal. The present panels are spent for validating any revised predictor.

[Full contrasts and intervals](tables/all.csv) · [Raw levels and option orders](tables/levels.csv) · [Clipping](tables/clipping.csv) · [Answer diagnostics](tables/answer.csv) · [Scene counts and signs](additional.json) · [Numerical checks](../../polar/verify.py) · [Reproduction](../../polar/README.md)

[Scene design](tables/design.csv) · [Within-scene contrasts](tables/groups.csv) · [Nuisance balance](tables/nuisance.csv) · [Individual raster steps](raster_steps.csv) · [Case-specific answer scores](surfaces.csv)

## Review and provenance

Codex assisted with the design, implementation and verification. Claude CLI requested evidence connecting the two score columns to the displayed options in its first review. The second review **accepted** the distance and bearing note after the eight prompt texts and their column bindings were checked. Both reviews concerned the evidence supplied for this study. The [earlier training-size report](../2026-12-17-phase1/README.md#review-and-provenance) retains its separate review status.

This reading copy updates links, figure navigation, inline math delimiters and scheduler references. The estimates, intervals and decision are unchanged. The [metadata](metrics.json) identify the reviewed text, original run, source versions, budget and checks. The [offline verifier](../../polar/verify.py) uses exported scores. It adds no observations.
