# When can visual evidence change the target of a color answer?

**Visual binding experiment record · November 19 to December 1, 2026**

When asked for the color of a named shape, can Qwen2-VL-7B still change **which object it reads** after a visual edit? Can it still change **the color it reads from that object** once its choice of location is stable?

## Summary

- **Color and shape respond differently to the same visual edit.** At block 27, exchanging colors reversed the local color preference over 91.7% of object-mask coverage while preserving the correct shape preference over 97.0%, using the same 10 eligible scene groups. Exchanging entire objects reversed the shape preference over 99.8% of the overlapping object-mask coverage. [1, 2]
- **The causal effect of a fixed-location color edit follows the shape moved into that location.** After a block 6 visual interchange, the same block 13 left-side color edit became more effective for the incoming shape in 16/16 eligible groups. The corresponding result on the right was 14/16. [3]
- **The model can update color after its choice of location becomes resistant to a layout swap.** Across 40 shape-to-color questions from 20 scenes, complete visual replacement through block 14 yielded the color of the named shape at its new location. Replacement at blocks 15–22 yielded the **new color at the old location**. From block 24, the original color again ranked first. The natural color answer became sharply more readable from the final prompt token around block 21. [4, 5]

These are interventions on one checkpoint and a small synthetic dataset. The timing identifies where changing image-token outputs can alter the answer under this intervention. The location of a reusable selection state and the heads that use it remain open.

## 1. What can the output head read from the image tokens?

Apply the model's final RMSNorm and output head to each cached image-token residual. For a two-candidate contrast, compute the same signed logit margin at each of the 16 × 16 coordinates in the original and edited image. The difference map subtracts the original margin from the edited margin. Each original/edited pair shares a color scale. The renderer supplies the object masks, and the measures weight each token by its mask coverage.

**Color.** The first figure shows the same example twice, with a single recolor and a two-object color swap. Across all 20 groups, block 27 correctly favored the local color over the other object's color over 89.7% of mask coverage before the swap and 94.6% after it. The corresponding share that flipped from the old color to the new one was 87.6%. After the swap, the local color ranked first among all six candidates over 83.3% of mask coverage. Reported values are medians of scene-level averages over the two sides. [1]

![Color logit lens with original and edited stimuli, signed margins, and differences](figures/visual_binding_logit_lens.png)

**Shape.** The two edited images in the next figure have identical colors at each side. The upper condition exchanges colors and leaves the shapes at their original locations. The lower one moves the intact objects. The shape diagnostic uses 10 groups whose two shape names each tokenize as one token. Across these same 10 groups, the block 27 two-color preference flipped over 91.7% of mask coverage after the color swap. Shape preference stayed correct over 97.0% for the color swap and changed to the incoming shape over 99.8% of overlapping coverage for the object swap. For the example scene `g0000`, color and shape were both correctly preferred on the same tokens over 99.9% of left and 99.0% of right mask coverage after the color swap, using the two-candidate contrasts. The joint token-level percentages describe that example. [1, 2]

![Shape logit lens comparing color swaps and whole-object swaps with matching colors at each side](figures/visual_binding_shape_logit_lens.png)

The lens measures how readily the final output head reads a property at each site. For example, after the color swap, correct color ranked first among six candidates over 4.3% of mask coverage at block 13 and 83.3% at block 27 across the 20-group color analysis. Early color information could use a format that this readout does not capture.

## 2. Does a color edit affect the answer for the selected shape?

In the original cross-scene test, the predicted color vectors were means of single-object recolor differences from **other** groups with the same directed color pair. Sixteen groups had donors for both directions. At block 6, median cosine to the held-out scene's swap difference was 0.854. Writing the vectors to the intended regions shifted the color margin by +6.03 logits. Exchanging the write locations gave −0.93 logits. A direct image swap gave +16.30 logits for this experiment's comparison. Shared donor pools make the groups dependent for inference. [6]

The follow-up separated the effects of changing an object's location and changing a color at a location. The receiver and donor images have the **same color at each side**, with the shapes exchanged. After swapping the object-region residuals at block 6, apply the same cross-scene color vector at the same side at block 13. Compare each color write with its own no-write baseline.

![Paired color-margin shifts before and after swapping the visual shape layout](binding_route/color_edit_routing.png)

The color edit's strongest effect switched to the incoming shape in 16/16 left writes and 14/16 right writes. The median effect on the explicit position question stayed large. For the left-side edit it shifted from +5.84 to +5.56 logits. For the right-side edit it shifted from +6.06 to +5.78 logits. With the earlier object interchange alone, both shape questions adopted the donor layout's color answers in 16/16 groups at block 6 and 10/16 at block 13. A background-only interchange flipped neither pair of shape answers at either block, although it moved their margins. [3]

## 3. Can actual image-token states reproduce the effect?

**Single-object recolor.** Replace each token in the edited object's mask with the token at the same coordinate and block from a run on an image of that object in its new color. The local replacement at blocks 6 and 13 made both the shape-based and position-based questions about that object select the new color in all 20 groups. All questions about the unedited object's color and both shape-to-position questions per group retained their correct answers. At block 13, the median new-minus-old color margin gain on the relevant shape question was +13.72 for the local replacement, +19.78 for the full grid and +19.81 for direct image input. These comparisons use the same color edit with two replacement scopes and a natural-input reference. [4]

**Shape swap with two new colors.** Render the same two shapes at exchanged positions and give each location a new color, distinct from both original colors. These four colors distinguish the original answer, the new color at the old location, and the color of the shape at its new location. For example, the receiver is a purple star on the left and an orange triangle on the right. The donor puts a blue triangle on the left and a red star on the right. For the star question, purple, blue and red distinguish the three outcomes.

A block 13 region-only replacement yielded the relocated shape's color in 35/40 questions and the old location's new color in 5/40. Both position-color questions gave the donor colors in all 20 groups. In 13/40 cases, the model gave the relocated shape's color while the independently asked shape-to-position question still selected the original side. The two prompts can therefore respond differently to the same visual change. This limits claims about one common location representation used identically across the two questions. [4]

## 4. When does target selection become less sensitive to new visual evidence?

Sweep visual-token replacement at block 6, block 10 and each block from 13 to 27. Each replacement takes place at **block output**, with the receiver text at that block intact. Use the same 20 groups and two shape-to-color questions per group. Simultaneously measure each block's final-prompt-token candidate logits using the logit lens. [5]

![Layer sweep of visual replacement and text-state logit lens](binding_timing/binding_timing.png)

| Block with full image replacement | Color at the shape's new location | New color at the original location | Original color |
| --- | ---: | ---: | ---: |
| 6, 10, 13, 14 | 40/40 at each block | 0/40 | 0/40 |
| 15–22 | 0/40 | 40/40 at each block | 0/40 |
| 23 | 0/40 | 27/40 | 13/40 |
| 24–27 | 0/40 | 0/40 | 40/40 at each block |

Region-only replacement has an earlier, more gradual loss of retargeting. At blocks 13, 14 and 15, the new location's color wins in 35, 13 and 0 of 40 questions. With the natural donor image, the correct color ranks first among six colors at the final prompt token for 17.5% of questions at block 20, 62.5% at block 21 and 92.5% at block 24. Replacing the full grid at block 13 yields a closely matching trajectory. Replacing at block 26 still changes final candidate margins, even though all 40 original colors retain first rank. [5]

**Interpretation.** The middle window is direct evidence that downstream computation still uses the changed visual content at a previously selected location. It supports a distinction between target selection and later attribute retrieval. Assouel et al. characterize a position-ID mechanism using head and key interventions, including a shape-to-color task. The present experiment adds a three-outcome diagnostic under a mid-inference visual change. It leaves open whether the selection is an abstract spatial index and where it lives. [7]

## Evidence and reproducibility

The directories below contain the figures and derived outputs used in this record. The PNGs are reading copies and the PDFs are vector exports. The JSON files record candidate scores or derived metrics, and the compressed JSON contains the timing run's per-group, per-block candidate scores.

| Directory | Contents |
| --- | --- |
| `figures/` | Color and shape logit-lens figures, per-group measurements and the example heatmaps |
| `binding_route/` | Fixed-location color-edit results before and after shape interchange |
| `binding_replacement/` | Results for same-shape recoloring and shape-plus-color exchanges with actual donor activations |
| `binding_timing/` | Layer sweep, final-prompt-token logit-lens trajectories and timing figure |

All runs reuse the `baseline-smoke` scene groups and the same Qwen2-VL-7B-Instruct revision, `eed13092ef92e448dd6875b2a00151bd3f7db0ac`. The base dataset seed is `20261115`. The synthetic donor uses two distinct new colors selected with a seed sequence consisting of the dataset seed, group index and `41203`. At 448 × 448, the 256 merged visual tokens align to a 16 × 16 grid. Region replacements use the nonzero union of the appropriate receiver and donor object masks. Throughout, block indices start at zero. Candidate outcomes are highest scores within the permitted answers. Differences between two single-token candidates are logit margins.

**Numerical checks.** Matched live self-replacement reproduced the receiver scores exactly at the checked blocks. For the timing run those blocks were 6, 13, 21 and 27. An image write had exactly zero effect on the text lens at its own block and earlier blocks. Timing-run patch scores at blocks 6 and 13 matched the preceding run exactly. The selected-candidate lens at block 27 agreed with the normal full-head logits within 0.125 logit across the timing patches. Final outcome counts use the normal head.

| Source | Data and run records |
| --- | --- |
| **[1] Color lens** | [Per-group measurements](figures/visual_binding_logit_lens.json) · [Vector figure](figures/visual_binding_logit_lens.pdf) · [Modal run](https://modal.com/apps/cnwangyuhan/main/ap-j0NNF1Lq3jKbTNAiUo0Ogv) |
| **[2] Shape lens** | [Per-group measurements](figures/visual_binding_shape_logit_lens.json) · [Vector figure](figures/visual_binding_shape_logit_lens.pdf) · [Modal run](https://modal.com/apps/cnwangyuhan/main/ap-lFtq9CHyrJCSeuZpq6LViN) |
| **[3] Fixed color edit after shape interchange** | [Group scores](binding_route/candidate_logits.json) · [Summary](binding_route/summary.json) · [Vector figure](binding_route/color_edit_routing.pdf) · [Modal run](https://modal.com/apps/cnwangyuhan/main/ap-51Gkb6HGdbFUnKBNFuXroo) |
| **[4] Actual visual-token replacements** | [Group scores](binding_replacement/candidate_logits.json) · [Summary](binding_replacement/summary.json) · [Modal run](https://modal.com/apps/cnwangyuhan/main/ap-hT9RkMJdspmX2gsF2e0gUP) |
| **[5] Replacement and logit-lens timing** | [Compressed group trajectories](binding_timing/trajectories.json.gz) · [Summary](binding_timing/summary.json) · [Vector figure](binding_timing/binding_timing.pdf) · [Modal run](https://modal.com/apps/cnwangyuhan/main/ap-SV1lNGdRcvOcu2ikfjSg20) |
| **[6] Leave-one-group-out recolor transfer** | [Repository verification record](../../VERIFICATION.md#cross-scene-recolor-transfer-2026-11-19) · [Transfer run](https://modal.com/apps/cnwangyuhan/main/ap-EpNHOY5ka9vQOSZScb9qH1) |
| **[7] Position IDs in prior work** | [Assouel et al., *Visual Symbolic Mechanisms*](https://arxiv.org/html/2506.15871v2#S4.SS3) |
