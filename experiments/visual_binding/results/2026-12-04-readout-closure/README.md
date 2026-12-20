# Closing the selection and attribute-readout circuit

This experiment tests whether target changes and attribute edits can be explained by groups of attention edges. It follows the [L15 referring-token rescue](../2026-12-04-selection-readout/README.md) in Qwen2-VL-7B-Instruct. It uses the same checkpoint, BF16 Modal L40S setup, and ten baseline-smoke scene groups. Each group contributes two questions in each query direction. All results below use zero-based indices.

## Attribute readout at a fixed location

The receiver is the original prompt run with the strict donor's 256 image residuals written at the output of block 15. It reads the new attribute at the original location. A B-only donor independently changes that location's queried attribute while leaving the referring attribute layout fixed. The positive control uses the B-only donor's full L15 image residual. Both references have exactly the same post-image text residuals at L15.

The interventions replace image keys, values, or both on selected attention edges in blocks 16–27. The image stream continues natively. Edits are applied to either the final prompt query or all text queries after the image. V-only edits substitute the donor value contribution using the live local attention weights. K+V edits recompute attention with the shared receiver Q and mixed visual/text keys and values. A reverse intervention uses the recolored image state and restores the corresponding edges from the baseline.

| Forward or reverse intervention | Shape → color | Color → shape |
| --- | ---: | ---: |
| Only the four nominated heads, object-region V, forward | 0/20 | 0/20 |
| All heads, object-region V, forward | 15/20 | 4/20 |
| All heads, object-region V, reverse | 16/20 | 3/20 |
| All heads, full-grid V, forward and reverse | 20/20 each | 20/20 each |
| All heads, full-grid K only, forward and reverse | 0/20 each | 0/20 each |
| All heads, full-grid K+V, forward and reverse | 20/20 each | 20/20 each |
| All heads, two-token halo around object, K+V, forward | 20/20 | 19/20 |
| All heads, two-token halo around object, K+V, reverse | 19/20 | 20/20 |

Forward counts select the edited attribute. Reverse counts select the unedited attribute. The whole grid is 16 × 16 merged visual tokens. The object footprint uses the renderer's mask, taking the union of the original and edited silhouettes. The halo dilates this footprint by two grid positions. Full-grid V recovers 93.5%/92.2% of the average forward margin change and 93.8%/87.5% in reverse for color/shape. The full-grid K+V experiment recovers essentially the entire change. Its largest individual candidate-logit error versus the corresponding direct image replacement is 0.25 in BF16. The full-grid K+V condition checks the image-to-text interface. After L15, text can access the changed image state through the decoder's image-directed attention edges.

The opposite object's V alone has an average forward effect below 0.05 logits in either direction. The halo captures more of the change than the silhouette, especially for shape. Tokens beyond the halo carry measurable attribute information in the same-donor comparison. These effects concern information accessible through the edited token projections. They do not localize the image pixels that originally conveyed it.

## Distributed contribution across readers

For object-region V, compare disjoint partitions of head outputs by decoder depth, head-index parity, or the four nominated readers versus their complement. The joint intervention exceeds either partial effect on all 20 queries in both directions, for each partition, in both the forward and reverse tests. The four named readers and their complement shifted the color margin by +3.29 and +6.45 logits individually, and by +11.49 jointly. The +1.76 interaction is the joint change minus the sum of the two individual changes. The paired shape values are +3.34, +3.93 and +8.53, with a +1.27 interaction. This behavior supports distributed, partly additive contribution with a positive interaction in these partitions. It does not establish independent redundant copies of the attribute.

## Selecting a region with text

The strict image state stays fixed. The crossed-source L15 referring-token transplant changes which side the model reads, while the visual residuals remain exactly identical at L15. The tests transplant downstream queries from the successful run or restore their baseline equivalents. The image-score-only condition replaces the dot products to the image keys, keeps non-image dot products live, and renormalizes the attention row. The image-contribution condition instead replaces only the sum of the native weight times value terms over visual keys, keeping the non-image contributions live.

| Aggregate routing intervention, all post-image queries | Shape → color | Color → shape |
| --- | ---: | ---: |
| Referring-token rescue, answers from new position | 20/20 | 19/20 |
| Transplant image-only QK scores, answers from new position | 20/20 | 19/20 |
| Restore original image-only QK scores during rescue, answers from old position | 20/20 | 20/20 |
| Transplant full visual write, fraction of rescue margin recovered | 98.8% | 99.8% |
| Restore full visual write, fraction of rescue margin removed | 95.7% | 98.1% |

The image-only score interventions recover 93.3%/96.7% of the forward margin and remove 91.7%/96.6% in reverse for color/shape. Results are specific to the foreign activation captured at each layer. A successful transplant of all downstream queries is not a test of how the earliest query direction is constructed.

## Transfer from the referring word to later text

The referring-token rescue changes only the L15 referring-word residual. To isolate its first transfer, exchange the keys and values, or values alone, from that word into later text queries. The source word stays unchanged in the receiver of a forward edge transplant. In the reverse test, the rescued word residual stays in place and only its outgoing attention edges receive the baseline content.

| Outgoing edges from the referring word | Shape → color | Color → shape |
| --- | ---: | ---: |
| L16–21 V transplant, later queries, answers from new position | 20/20 | 20/20 |
| L16–21 V restore, later queries, answers from old position | 20/20 | 20/20 |
| L22–27 V transplant, later queries, answers from new position | 0/20 | 0/20 |
| L18-only V transplant, later queries, answers from new position | 0/20 | 0/20 |
| L18-only V restore, later queries, answers from old position | 19/20 | 20/20 |

L18 had the largest single-block restoration effect on both the first four groups and the remaining six. It removed 59.8% of the held-out rescue margin for color and 87.7% for shape. Its forward transfer alone changed the margin without reproducing the full new-position answer. Restricting the L16–21 V transplant to the final query recovered less of the effect than allowing all later text queries. These are conditional edge effects. They identify a major outgoing relay at L18 and leave open how the L15 referring-word state is formed.

## Composing independent selection and content interventions

Capture the Q for selecting the new position from the referring-token rescue on the strict image. Separately capture the K/V for the edited attribute from a B-only image with the unchanged question-side selection state. Combine these traces in the L15 baseline. The same new attribute is edited at either the abandoned or the newly selected position. A direct joint run with the actual B-only image and the L15 referring-token rescue is the behavioral reference.

| Independent intervention on selection and content | Shape → color | Color → shape |
| --- | ---: | ---: |
| New position edited, V only, reads edited attribute | 0/20 | 0/20 |
| Old position edited, Q+K+V, still reads unchanged attribute at new position | 20/20 | 19/20 |
| New position edited, Q+V, reads edited attribute | 20/20 | 17/20 |
| New position edited, Q+K+V, reads edited attribute | 20/20 | 20/20 |
| New position edited, direct joint behavior, reads edited attribute | 20/20 | 19/20 |

The Q+K+V result includes the full grid and all post-image queries. The shape outcome still varies across individual trial margins. The score at the edited shape wins in one more trial under the composed K/V intervention than under the direct joint reference.

## Transfer to clean side questions

A follow-up on December 5 used intact image and text inputs for the receiver. The two prompts ask for the color on the left or right and end with the same one-word instruction. The rescue donors instead answer shape-referenced color questions. For each block in L16–27, transfer all heads' queries at the final prompt position and recompute only the query-to-image dot products. The main transfer takes Q before mRoPE and applies the receiver's positional rotation. The final prompt position is 287 in the donor and 288 in the receiver. An intact recipient forward and a self-query transplant agree exactly. The receiver K, V, and non-image scores remain live.

| Query source | Opposite-side answer, original palette | Opposite-side answer, replacement palette |
| --- | ---: | ---: |
| Intact receiver | 0/20 | 0/20 |
| Rescue Q pointed to the side asked for | 0/20 | 0/20 |
| Rescue Q pointed to the opposite side, same scene | 20/20 | 20/20 |
| Rescue Q pointed to the opposite side, next scene in a fixed cyclic order | 19/20 | 20/20 |

The replacement palette excludes both donor scenes' colors. In scene g0000, the receiver has a yellow triangle on the left and an orange star on the right. When asked for the left color, it answers yellow before intervention and orange after a right-pointing Q transfer. The corresponding donor colors are red in the same-scene rescue and green in the cross-scene rescue. This tests whether a transferred query can direct retrieval of new content from the receiver. The experiment uses a collection of queries across the late blocks in a fixed two-slot layout. It does not establish a context-independent position code.

[Clean query transfer run](https://modal.com/apps/cnwangyuhan/main/ap-ytF12fdWXVf891m8cvTZrz)

## Transfer from completely intact donors

Both source and receiver use normal image and text inputs. Sources ask about each side or each visible shape. The transfer uses the last prompt token in blocks 16–27, applies the receiver's mRoPE to the donor's pre-rotation Q, and changes only scores to image keys. Each receiver gets same-side and opposite-side Q from its own scene and from the next scene in a fixed cyclic order. The original-palette and disjoint-palette images have the same shape layout, and neither source scene contains either color of a disjoint-palette receiver. Baseline scoring uses six candidate-color logits. The initial short-prompt pilot exposed a baseline error. The completed analysis keeps all trials, reports intact accuracy, and repeats the test with the one-word suffix used in earlier runs.

| Cross-scene Q transfer, disjoint palette | Bare questions | Both prompts include the one-word instruction |
| --- | ---: | ---: |
| Shape question → side question | 7/20 | 20/20 |
| Side question → side question | 18/20 | 20/20 |
| Side question → shape question | 18/20 | 20/20 |
| Shape question → shape question | 13/20 | 20/20 |

Counts give the receiver's opposite-side color as the leading candidate. The bare disjoint-palette receiver baselines answer the asked side on 20/20 side questions and 19/20 shape questions. The bare original-palette shape donor is correct on 14/20. Restricting the bare shape-to-side comparison to trials with both donor and receiver correct gives 5/14 opposite-side answers. All the corresponding baselines are correct with the one-word instruction. The same-side control stays on the asked side on every instructed trial. Both prompt ends differ between the bare and instructed runs, so these results do not isolate which end drives the format effect.

[Short questions](https://modal.com/apps/cnwangyuhan/main/ap-BUT2cMzZMUzdTh9VE3IIL1) · [One-word instruction](https://modal.com/apps/cnwangyuhan/main/ap-AYXm1YBXOAkxKxMNWeJiwH)

## Reproduction

Run from the repository root with the existing model and baseline Modal volumes.

```bash
PYTHONPATH=. modal run experiments/visual_binding/binding/readout_closure.py
PYTHONPATH=. modal run experiments/visual_binding/binding/readout_closure.py --study composition --label closure-composition
PYTHONPATH=. modal run experiments/visual_binding/binding/readout_closure.py --study relay --label closure-relay
PYTHONPATH=. modal run experiments/visual_binding/binding/clean_query_transfer.py
PYTHONPATH=. modal run experiments/visual_binding/binding/ordinary_query_transfer.py
PYTHONPATH=. modal run experiments/visual_binding/binding/ordinary_query_transfer.py --word-instruction
```

The [driver](../../binding/readout_closure.py) reads the nominated heads from the earlier record. Raw logits are written under `output/binding_circuit/`. The run checks that the original L15 text states match across B-only image edits, that selective text edits preserve image states, that reconstructed attention agrees with live SDPA head outputs within BF16 numerical tolerance, and that a V-only self-transplant leaves logits exactly unchanged. The scene group is the independent unit. All results are from one checkpoint and one small synthetic dataset.

- [Grouped readout and routing](https://modal.com/apps/cnwangyuhan/main/ap-vJQ9XIqWSrjP8lUdQZUDAD)
- [Spatial and composition tests](https://modal.com/apps/cnwangyuhan/main/ap-gU3mNfl15ZcKHTgSk41mf3)
- [Referring-token relay](https://modal.com/apps/cnwangyuhan/main/ap-p5W06shoawtQKk29j9tjct) and [single-block relay sweep](https://modal.com/apps/cnwangyuhan/main/ap-din4Yfy7UGAiJRcqtD302d)
