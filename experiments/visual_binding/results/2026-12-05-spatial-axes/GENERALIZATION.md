# Generalization of frozen spatial query directions

Can the directions fitted on the original grid redirect visual color readout when the receiver starts elsewhere, the displacements change size, or the four objects no longer form a rectangle? Can flipping one coordinate redirect the readout to the corresponding occupied location?

## Design

The run reuses the saved two-axis fit, scale 2, Qwen2-VL-7B-Instruct revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, and pre-mRoPE queries at the final prompt token in decoder blocks 16–27. The fitting and calibration inputs use seed `20261205`. The new evaluation uses seed `20261206`. No training or calibration examples are regenerated on the GPU. Each scene group shares the same shape, color, and background assignment across six layouts. The four nominal diagonal signs and two orientations of unequal spacing are balanced.

| Layout | Change from the reference |
| --- | --- |
| Reference | Original 3 × 3 geometry with new object assignments. |
| Translated | Moves all four objects together. The receiver is offset by 0.15–0.22 training grid steps per coordinate from the image center. |
| Rescaled | Uses 0.68–0.82 steps on one coordinate and 1.08–1.13 on the other. |
| Irregular | Moves the horizontal and vertical objects off their original axes by 0.25–0.40 steps, preserving the receiver and diagonal target positions. |
| Combined | Applies translation, unequal spacing, and the off-axis offsets. The translation points inward on the longer dimension to keep every object fully inside the image. |
| Competing diagonals | Places the three targets on diagonals from the receiver. Each single-coordinate sign flip of the nominal target lands on a different occupied object on the same image. |

All images keep the original grid lines and use the original shape-to-color question template. The intervention adds the frozen axes weighted by the target-minus-receiver coordinate difference, in units of the original grid spacing. Tests use the same fixed scale for every layout. Each intended displacement has an orthogonal random control of the same norm. For the designated diagonal, two single-axis edits, a rank-one edit, and two sign-flipped edits also match the norm of the learned diagonal edit in concatenated Q space before BF16 conversion. The results record the realized norm after conversion. A full target Q interchange and an exact self-replacement are checked alongside the native candidate logits.

## Results

The frozen two-axis edit returned the designated diagonal target's color in every scene and layout. Success means the target is first among six candidate color tokens. The same 24 scene groups supply the six paired layouts, for 144 total images.

| Layout | Target 1 | Target 2 | Designated diagonal | All three | Diagonal hit by matched horizontal / vertical / rank one |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 14/24 | 19/24 | 24/24 | 12/24 | 11/24 / 6/24 / 12/24 |
| Translated | 15/24 | 16/24 | 24/24 | 12/24 | 9/24 / 9/24 / 12/24 |
| Rescaled | 14/24 | 17/24 | 24/24 | 12/24 | 10/24 / 9/24 / 12/24 |
| Irregular | 19/24 | 24/24 | 24/24 | 19/24 | 12/24 / 13/24 / 12/24 |
| Combined | 19/24 | 22/24 | 24/24 | 17/24 | 12/24 / 12/24 / 12/24 |
| Competing diagonals | 24/24 | 24/24 | 24/24 | 24/24 | 16/24 / 16/24 / 12/24 |

Target 1 and target 2 are the horizontal and vertical neighbors in the three rectangular layouts, the displaced versions of those neighbors in the irregular and combined layouts, and the two sign-flipped alternatives in the competing-diagonal layout.

In the competing-diagonal layout, the unflipped edit returned the designated target's color in 24/24 images. The norm-matched horizontal sign flip returned the color at the prescribed horizontal mirror location in 24/24, and the vertical sign flip returned the color at the prescribed vertical mirror location in 24/24. All three directions switched the answer while keeping the same image and receiver question within each scene. On the combined layout, the mean designated-target attention mass rose from 0.50% to 18.57%, and the mean logit margin against the strongest other present color rose from −9.63 to +7.36.

Across all six layouts, the matched rank-one edit hits every target in the (+,+) and (−,−) quadrants and none in the (+,−) and (−,+) quadrants. Each quadrant contributes six groups per layout. This sign split accounts for the repeated 12/24 result on the paired layouts.

The receiver and all natural target questions were correct on all images (576/576 natural questions). Full target Q interchange was correct for all 432 target edits. The norm-matched random span left the center color first on all 432 control edits. Self-replacement reproduced all six candidate logits exactly on all 144 images. Across the designated-diagonal controls, the largest norm difference after BF16 conversion was 0.022% of the learned edit's norm.

These results support sign-sensitive composition of two directions for visual color readout in the tested arrangements. The weaker individual-target scores and occasional success of norm-matched single-axis edits show that selecting each coordinate independently remains imperfect. The tests use one model revision, two fixed directions, one evaluation seed, and synthetic shape questions. They establish sufficiency for the tested interventions. Necessity during unedited inference and generalization to natural images remain open.

## Reproduction

```bash
PYTHONPATH=. modal run experiments/visual_binding/steering/spatial_axes_generalization.py
```

The default evaluates 24 scene groups across all six layouts. It reads `output/binding_circuit/spatial-axes-fit.npz` and `output/binding_circuit/spatial-axes.json.gz` from the [original run](README.md). It writes `output/binding_circuit/spatial-axes-generalization.json.gz` with input artifact hashes, scene coordinates, edits, candidate logits, per-layer object attention masses, and the native Q difference projected into the frozen fit.

Five cohorts come from the [initial GPU run](https://modal.com/apps/cnwangyuhan/main/ap-h41T61SSZerIzqWwKIrupX). A bounds check found that translation and expanded spacing could clip objects in the initial combined cohort. The [corrected combined run](https://modal.com/apps/cnwangyuhan/main/ap-LvpRYf7vQS0xirIpIlOWBL) changed the translation direction on the longer dimension and replaced that cohort in the assembled output. The initial and corrected source outputs are retained as `spatial-axes-generalization-initial.json.gz` and `spatial-axes-generalization-combined.json.gz` in the same directory. The final driver includes the correction for both full and cohort-only runs.
