# How do L21 heads 18–20 transmit a shape reference?

The three heads share a value projection. Their output projections turn the same value contrast into different but consistently positive late-key score changes. Head 18 reads the shape word directly. Heads 19 and 20 rely more heavily on later text positions. Changing what the heads read from the L15 patch has much more effect than changing their attention weights alone.

![Head projections, shape and question-mark contributions, low-rank recovery and causal patching](transport.png)

## Paired natural transformations

The [writer screen](../2026-12-15-writer-alignment/README.md) nominated these heads on separate data. This study uses Qwen2-VL-7B-Instruct and new four-object grids. The question asks the color of a named shape. S denotes the center-object prompt and T a peripheral-object prompt on the identical image. Three T prompts per scene probe both axes and the diagonal. Layer and head indices start at zero.

Let z be the L21 input after RMSNorm at the referring word. Heads 14–20 share value group 2 with 128 channels. For each head the change of its contribution from this token is the sum of two terms.

- Value change at target weight. Multiply the change of z by the shared value projection, then by the head-specific output slice, then scale by the target's weight on the word. The value bias cancels.
- Weight change at source value. Multiply the source value including its bias by the change of attention weight and the same output slice.

This convention assigns the interaction to the first term. It recovers the full word contribution exactly for the archived V. Direct multiplication by the model's actual value matrix reconstructed V differences to within 0.43% relative error. Summed attention inputs agreed with the native SDPA computation within 0.19%.

The scalar readout is the target-minus-center gap in mean visual patch scores across L22–27, averaged over 168 heads with model scaling and mRoPE. Differentiate that readout at the target run with respect to the last-token residual just after L21 attention, before the L21 MLP. The dot product with a write estimates local score change. The two other destinations serve as wrong-key controls. Absolute derivatives do not establish how the model learned the mapping.

| Head | Word attention | Same V, unit weight | Natural weighted V change | Full word change | Other text and prefix | Image | Entire head |
|---|---:|---:|---:|---:|---:|---:|---:|
| H18 | 66.0% | 1.246 | .818 | .793 | .109 | −.034 | .868 |
| H19 | 23.7% | .653 | .154 | .134 | .394 | .024 | .552 |
| H20 | 11.9% | .389 | .045 | .045 | .257 | .002 | .304 |

For the same unweighted V difference the H14–17 projections were −1.094, .173, −.165 and −.668. H18–20 averaged 1.201 [1.169, 1.232] score units higher than these four peers. The three-head weighted V change has mean cosine .492 with the local direction versus .309 for the normalized referring input and .192 for the unnormalized input. This compares coordinates at two distinct token sites. These cosines are descriptive.

## Independent interventions at the actual O input

On groups 16–39, subtract a measured change from the three corresponding pre-output-projection head slices at the last token. Recompute all later operations. Unedited mean score gap was 2.599, attention mass gap 8.65 percentage points and target-minus-center answer margin 9.79 logits. Positive costs mean a loss relative to no subtraction.

| Removed | QK cost | Attention cost (pp) | Margin cost |
|---|---:|---:|---:|
| Entire three heads' differences | 1.787 | 5.01 | 3.73 |
| Shape-word V change | 1.042 | 2.50 | 1.62 |
| Shape-word weight term | −.045 | −.04 | −.06 |
| Other text and prefix | .780 | 1.78 | 1.20 |
| Image contribution | −.008 | −.02 | −.01 |
| Shape V component along each output slice's transpose applied to the gradient | 1.009 | 2.30 | 1.54 |
| Matched random orthogonal component | .000 | .05 | −.00 |

The matched-control margin difference is 1.54 [1.38, 1.71]. All primary edits retained all 72 top-1 answers, so this establishes a margin effect. With a shared attention coefficient (the trial mean for H18–20) the margin loss is 1.12 for H18–20 versus −.41 for H14–16. Equalizing the coefficient removes routing strength as an explanation for that difference.

## Which part is low-dimensional?

Fit uncentered singular vectors to 48 native input differences on 16 development scenes. Separately fit position axes using the same shape word on two images with the corresponding shapes swapped while colors stay in place. The swap can also change context. For the matrix test compute the true right singular vectors of each head's output-times-value map via thin QR and a 128 by 128 SVD. No output gradient enters either fit.

Reconstruction is one minus pooled squared error relative to the squared norm of the native three-head word V write, retaining the observed weights. Restoration removes that native term then adds the approximation. The last column gives the margin deficit relative to an ordinary run, in logits.

| Approximation | Input recovery | V recovery | OV recovery | Margin deficit |
|---|---:|---:|---:|---:|
| Spatial plane at L21 input | 25.7% | 38.6% | 45.6% | .75 |
| Predicted from coordinates | 24.4% | 37.0% | 42.9% | .76 |
| Input SVD 2 | 39.1% | 28.2% | 22.3% | 1.26 |
| Input SVD 4 | 72.5% | 68.2% | 67.7% | .49 |
| Input SVD 8 | 90.1% | 91.4% | 93.2% | .12 |
| Input SVD 16 | 94.3% | 96.2% | 98.0% | .05 |
| Matrix SVD 2 per head | — | — | 7.9% | 1.51 |
| Matrix SVD 4 per head | — | — | 26.7% | 1.17 |
| Matrix SVD 8 per head | — | — | 45.0% | .92 |
| Matrix SVD 16 per head | — | — | 78.9% | .39 |

Rank 8 accounts for 18.1%, 15.0% and 18.6% of the squared Frobenius norms of the three operators. Input SVD and operator SVD optimize different objectives. Low-dimensional task inputs do not establish that the weight matrices are low rank. The earlier L15 plane applied directly to L21 normalized inputs is only a coordinate-overlap check. It does not propagate the intervention from L15.

## L15 path test on new scenes

Groups 40–63 use the center run's L15 referring-word state in the target prompt. We obtained the resulting three L21 head outputs. Then we substituted just those outputs into the ordinary target, and separately restored native outputs during the upstream patch. The displayed QK score uses recomputed late queries and frozen effective keys.

| Intervention | Score gap | Answer margin | Hits |
|---|---:|---:|---:|
| Ordinary target | 2.70 | 9.80 | 72/72 |
| Substitute three head outputs only | 1.07 | 6.56 | 72/72 |
| Substitute values only at native attention | 1.07 | 6.58 | 72/72 |
| Remaining weight term | 2.69 | 9.78 | 72/72 |
| Replace L15 word | −1.10 | −5.72 | 0/72 |
| Restore three native heads during that patch | .44 | −.74 | 22/72 |

Restoration raises margin by 4.98 [4.68, 5.28] and the late score by 1.54 [1.49, 1.59]. The route is sufficient for partial rescue and is replaceable in many trials. The intervention changes lexical and spatial information together. A single role for all three heads is not supported.

## Does the question mark matter only because it follows the word?

In the source analysis, H18's native word contribution had mean signed score projection .779 versus .084 for the question mark. H19 gave .133 and .251, and H20 gave .047 and .175. To check adjacency on groups 64–87, compare "What color is the circle?" with "What color is the circle shown here?" and retain the same answer instruction. Replace only the indicated token's V by its center-prompt counterpart under live target weights in the three heads. The image and template stay fixed within a patch pair.

| Template and token | H18 weight | H19 weight | H20 weight | QK cost | Answer margin cost |
|---|---:|---:|---:|---:|---:|
| Original shape | 67.0% | 23.8% | 12.2% | 1.024 | 1.431 |
| Original ? | 6.5% | 33.6% | 36.0% | .533 | .700 |
| Extended shape | 74.0% | 15.7% | 5.5% | 1.014 | 1.466 |
| Extended shown | .3% | .9% | 2.3% | .004 | .007 |
| Extended here | .5% | 4.3% | 1.5% | .009 | .000 |
| Extended ? | 2.9% | 43.7% | 37.6% | .531 | .707 |

Joint shape and question-mark V replacement cost 2.86 and 2.91 logits on the original and extended templates. All 72 destination answers stayed correct in both templates. The question mark carried context even with two intervening tokens. This does not separate punctuation identity from the end of the question, and it does not prove that the shape token alone caused the state there.

The A10 ran out of memory after 21 groups. The remaining three were completed after adding explicit cache cleanup. An initial restart stopped at an overlap equality check before continuing. The retained repeat of group 84 matched the original after JSON serialization, with identical logits and readouts on both prompts. The repeated group was not counted twice. Both templates and both earlier test sets had all 96 natural candidate answers correct. Maximum zero-edit candidate-logit error was 0.25. No ties occurred. The final replay job also timed out waiting for final log streaming, with all expected data received.

## Reproduction and scope

Seed 2026121503. Each test set uses 24 independent scenes with three destination contrasts per scene. Percentile intervals resample whole scenes 10,000 times. Each row compares the six candidate color logits and uses their original order to break ties. Absence of a change in top-1 does not imply no effect on the continuous readouts. The nominated heads, task and candidate labels do not support claims about arbitrary language or natural images.

The [raw rows](rows.json.gz) include model revision, activation summaries, candidate logits, conditions, scene specifications and driver hashes. [Metrics](metrics.json) uses estimate, lower and upper limit order. Primary conditions report late score gap, visual mass gap (percentage points), and answer margin. Follow-ups report score gap and answer margin only. The operator spectrum uses ranks 2, 4, 8 and 16. Map comparisons are normalized to the three-head word V contrast. A reconstruction score for a different component is not its own variance share. Source contributions in the relay section use the label sequence stored alongside the arrays. In the template follow-up, after1 and after2 refer to the first and second inserted words. Appended digits 18, 19 or 20 restrict the edit to a single head.

Run from the repository root using the pinned project model volume. The final plotting command uses the local data-visualization skill. The primary run also reads the archived L15 spatial-write axes. The main and L15 runs used L40S. The main run timed out waiting for the final log stream after completion. All rows were collected. A pending L40S template job was stopped before scheduling and replaced by the same experiment on an A10. Within-template comparisons use a common GPU and BF16 model. The analysis uses no selected omissions.

```sh
.venv/bin/modal run -m experiments.visual_binding.circuits.ov21
.venv/bin/modal run -m experiments.visual_binding.circuits.ov21_sources::check
.venv/bin/modal run -m experiments.visual_binding.circuits.ov21_tokens::templates
.venv/bin/python -m experiments.visual_binding.circuits.analyze_ov21
.venv/bin/python -m experiments.visual_binding.circuits.plot_ov21
```

[Head transport](../../circuits/ov21.py) · [L15 path](../../circuits/ov21_sources.py) · [Template control](../../circuits/ov21_tokens.py) · [Analysis](../../circuits/analyze_ov21.py) · [Plot](../../circuits/plot_ov21.py) · [Tests](../../tests/test_ov21.py)
