# Causal localization of target selection and attribute readout

This pilot asks which components carry a change in the location selected by a question and which components read the requested attribute at that location. It follows up on the [image replacement timing experiment](../2026-12-01-visual-binding/README.md).

## Residual localization

The L13 visual replacement follows the named attribute to its new position on all 20 questions in each direction. The L15 replacement instead reads the new attribute at the original position on all 20 in each direction.

| Crossed-source text patch into the L15 receiver | Shape → color | Color → shape |
| --- | ---: | ---: |
| L15 referring word | 20/20 (12/12 held out) | 19/20 (11/12 held out) |
| L21 final prompt token | 20/20 (12/12 held out) | 20/20 (12/12 held out) |
| L22 final prompt token | 20/20 (12/12 held out) | 5/20 (3/12 held out) |

Counts are predictions of the strict receiver's new-position attribute. The L15 referring-word patch never copies the crossed source's answer category, and the unchanged-selection patch never retargets. At L22, the crossed-source patch instead copies the source answer category in 15/20 color-to-shape trials. The matched donor at that site gives 20/20 new-position answers but cannot distinguish a source answer copy from receiver-side reading.

## Component localization

We tested L15 and L16 at the referring word and L21 at the last prompt token in both directions. Patching any tested single attention head, the full attention output, or the MLP output at one of these sites gave zero new-position top-rank answers on the held-out scenes. At L15, H20 had the largest discovery effect at the referring word and shifted the held-out new-minus-old margin by +1.03 for color and +1.08 for shape, relative to the unchanged-selection source. The whole residual at that site shifted the margin by +13.45 and +19.28 in the component scan. The intervention establishes where selection can be changed. It leaves open when the state was written and whether it accumulated across components.

## Readout and path interventions

All explicit side queries read the strict donor's attributes after the L15 replacement (20/20 per attribute). The old-slot and other-slot attribute edit controls behaved as intended on all 20 queries in each direction.

The four heads selected in the discovery readout screen were L24H21, L23H11, L26H26 and L23H6 for color, and L21H5, L22H13, L23H2 and L26H26 for shape. Each selected head retained a positive old-slot versus other-slot effect on the held-out groups. These are the sets used in the path test. The head sets overlap and each has additional heads with measurable effects in the other direction.

| Held-out path contrast (mean logit margin) | Shape → color | Color → shape |
| --- | ---: | ---: |
| Crossed L15 referring-word rescue | +13.47 | +19.28 |
| Rescue with four selected head outputs restored to the L15 baseline | +9.16 | +13.55 |
| Rescue with four selected queries restored | +10.39 | +14.97 |
| Rescue with same-layer control head outputs restored | +13.13 | +19.30 |
| Four rescued queries transplanted without the referring-word patch | +3.29 | +4.55 |
| Four readers' image keys exchanged between sides before RoPE | +2.26 | +4.05 |
| Four readers' value contributions updated at the selected object | +2.35 | +2.16 |
| Value contribution control at the other object | −0.01 | +0.04 |

Positive shifts in the first six rows favor the strict receiver's new-position attribute over its old-position attribute. The last two rows favor the B-only donor attribute over the old-position attribute. All shifts use the same within-query fixed-image baseline.

The referring-word transplant moved the mean old/new object attention mass of the four readers from 39.2%/0.6% to 0.9%/38.3% for color, and from 26.3%/0.4% to 2.9%/23.3% for shape, across all ten groups. Query-only transfer produced similar spatial attention shifts in these readers and no top-ranked answer flips. Restoring their original outputs removed about a third of the held-out rescue margin. Restoring same-layer control heads had little effect. Swapping the image keys redirected these readers' attention and shifted the margin while all predictions still favored the original location. A value-only intervention at the selected side changed the answer margin with live routing weights.

These interventions identify a partial causal path from the early textual state through late readers to the output. The residual rescue remains strong after restoring the four selected reader outputs. The result leaves additional mediating heads or paths open.

## Design

- Qwen/Qwen2-VL-7B-Instruct at revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, BF16 on Modal L40S with Transformers 4.57.1. Block and head indices are zero-based.
- Baseline-smoke seed `20261115`, dataset `55dc19edd5f1aed13ebec3fdc3e6b4cd4dd3a65dfc3b4bab3c22e0e8ba317b64`. The ten eligible scene groups contain only circle, square, triangle and star, which are single-token candidates. Both objects in each scene are queried in both directions. Image preparation uses 448 × 448 pixels and 256 merged image tokens.
- The strict donor reverses the referring attribute across sides and gives both positions new answer attributes. The original answer, the strict donor answer at the old position, and the strict donor answer at the new position are distinct. Decoder image replacement uses the full 256-token grid at the output of block 13 or 15. The block 15 hybrid is the fixed receiver for all text interventions.
- The matched source is the block 13 hybrid. The crossed source moves the referring attribute in the same direction as the strict donor and has the original answer-attribute layout. Its answer at the new position differs from all three primary outcomes of the strict comparison. The unchanged-selection source uses the same answer-attribute layout as the crossed source, with the referring attributes at their original positions.
- The first four eligible groups rank sites by mean change in the strict new-position minus old-position logit margin under crossed versus unchanged-selection text transfer. The next six groups evaluate those sites. The first scan patches block outputs at the referring word, tokens downstream of that word, or the entire post-image sequence. The component scan patches attention output, MLP output, or individual pre-output-projection head slices at candidate layer–token pairs.
- The readout screen patches head outputs at the final prompt position in blocks 16–26. The donor changes the same answer attribute at either the old selected position or the other position, while keeping the referring attribute fixed. Heads are ranked on the first four groups by the difference in their effects on the changed-attribute margin. The remaining six groups assess the selected heads.
- Path interventions transplant or restore the selected readers' queries, restore their head outputs, exchange left and right halves of pre-RoPE image keys while keeping values fixed, or substitute the value contribution from a rendered object region with live attention weights. Restoration controls use the same number of other heads at the same blocks. The reconstructed attention output is checked against the native SDPA head output. Live visual-state, no-op and independently worded side-query checks are recorded in the run.

The two question directions share scenes. Treat the scene as the unit of independent variation. This pilot isolates causal effects under the tested interventions in one checkpoint. It does not estimate how many redundant paths there are, whether candidate heads are necessary in unmodified processing, or whether the state is a reusable symbolic position index.

## Reproduction

The [Modal driver](../../binding/selection_readout.py) reads the existing `baseline-smoke` manifest and model volumes. The commands run from the repository root.

```bash
PYTHONPATH=. modal run experiments/visual_binding/binding/selection_readout.py --stage residual
PYTHONPATH=. modal run experiments/visual_binding/binding/selection_readout.py --stage readout
PYTHONPATH=. modal run experiments/visual_binding/binding/selection_readout.py --stage component --sites-file experiments/visual_binding/results/2026-12-04-selection-readout/component-sites.json
PYTHONPATH=. modal run experiments/visual_binding/binding/selection_readout.py --stage route --sites-file experiments/visual_binding/results/2026-12-04-selection-readout/route-sites.json
```

The run writes candidate logits to `output/binding_circuit/`, which is ignored by Git. For a split readout run, use `--limit 4 --label readout-discovery` and `--skip 4 --limit 6 --label readout-holdout`.

### Completed GPU runs

- [Residual localization](https://modal.com/apps/cnwangyuhan/main/ap-a5JNmkr8vUJvKOIoMPxQbm)
- [Component localization](https://modal.com/apps/cnwangyuhan/main/ap-TpmMcwl6WigNxFUZIsk6qe)
- [Readout discovery](https://modal.com/apps/cnwangyuhan/main/ap-nT9KP2tt01zaKHCFmOmrdE) and [held-out evaluation](https://modal.com/apps/cnwangyuhan/main/ap-qMnsWZolqSKbcvwSvvjC6N)
- [Path interventions](https://modal.com/apps/cnwangyuhan/main/ap-K9y6xUOoD9ioWxIO24dTOv)
