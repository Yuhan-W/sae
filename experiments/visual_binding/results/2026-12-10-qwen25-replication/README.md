# Visual binding and spatial query geometry in Qwen2.5-VL

Qwen2.5-VL-7B-Instruct reproduces both the selection–readout dissociation and geometry-based steering previously observed in Qwen2-VL. Each result concerns a frozen checkpoint on synthetic shape-to-color scenes. The two query directions were fitted to Qwen2.5-VL's own query vectors.

## Selection and readout

We reused the ten eligible scene groups of the [Qwen2-VL selection study](../2026-12-04-selection-readout/README.md). Four groups locate intervention sites and six separate groups provide 12 holdout questions. Layers and heads use zero-based indices. For the image swap, the donor switches object locations and uses new colors at both sites. The discovery sweep sampled odd blocks from L3 to L25 and chose an earlier site favoring the new-position color and a later site favoring the old-position color. It selected L3 and L15. The text residual scan across L10–22 selected L15 at the referring word and L21 at the last prompt token. These are intervention sites selected on this scan's grid.

| Held-out intervention | Expected output | Hits |
|---|---|---:|
| Ordinary forward | Correct original color | 12/12 |
| Replace visual residuals at L3 | Donor image color at the new position | 12/12 |
| Replace visual residuals at L15 | Donor image color at the old position | 11/12 |
| Add crossed referring-word residual at L15 to the L15 hybrid | Receiver color at the new position | 12/12 |
| Add same-selection referring-word residual at L15 | Receiver color at the old position | 11/12 |
| Add crossed last-prompt-token residual at L21 | Receiver color at the new position | 12/12 |
| Add same-selection last-prompt-token residual at L21 | Receiver color at the old position | 12/12 |
| Transfer opposite-side last-token visual Q to a clean disjoint-palette receiver | Receiver color on the opposite side | 12/12 |
| Transfer same-side last-token visual Q | Receiver color on the original side | 12/12 |
| Transplant visual V on the queried half, full-image recolor donor | Recolored target color | 12/12 |
| Transplant visual V on the other half | Recolored target color | 0/12 |
| Transplant full-grid visual V, in each direction | Corresponding donor color at the fixed site | 12/12 each |
| Transplant full-grid visual K, in each direction | Corresponding donor color at the fixed site | 0/12 each |

The crossed textual donors' own answer wins zero trials at either selected residual site. For the clean Q transfer, the donor and receiver have the same shapes and positions with disjoint palettes. The donor answers correctly on all 12 prompts. The raw donor Q is rotated at the receiver position and only the final token's scores to image keys are replaced. All readout edits span L16–27. The V experiments use live attention weights, and the half-grid control distinguishes queried-side from other-side values. Exact self-Q and same-image residual write-back checks pass.

In the L15 referring-word rescue, the baseline selects the new location in 1/12 cases and the rescue does so in 12/12. Restoring only the outgoing values from the referring word to later text in L16–21 brings this back to 1/12. Restoring L22–27 leaves 12/12. The corresponding new-minus-old average margin is −7.92 at baseline, +8.53 after rescue, −8.02 after early restoration, and +8.52 after late restoration. This is a reverse intervention on a successful rescue.

## Spatial query plane

We use the [original fit and corner protocol](../2026-12-05-spatial-axes/README.md) with 24 fitting groups, eight validation groups, and 24 independent corner test groups. The fit pairs within-scene centered image positions with the final prompt token's pre-mRoPE queries at all 28 heads of L16–27. Fitting and scale selection use cardinal targets. Validation selected gain 2. Every native test color was correct on the 96 original questions.

| Intervention | Horizontal | Vertical | Held-out diagonal | Diagonal attention mass |
|---|---:|---:|---:|---:|
| Center baseline | 0/24 | 0/24 | 0/24 | 0.73% |
| Fitted two-axis edit | 14/24 | 17/24 | 24/24 | 20.13% |
| Norm-matched random 2D span | 0/24 | 0/24 | 0/24 | 1.00% |
| Rank-one truncation | 0/24 | 12/24 | 12/24 | 7.56% |
| Full target Q interchange | 24/24 | 24/24 | 24/24 | 7.71% |

The diagonal target-minus-center logit margin goes from −11.86 to +11.30 under the two-axis edit. Cardinal edits were less reliable than the archived Qwen2-VL counts of 18/24 horizontal and 21/24 vertical on the same split. The random span matches displacement norms and angles. The rank-one truncation can change edit norm.

### Native motion and ordinary inference

We use eight scene groups with two distractor layouts and a 3 × 3 motion grid, drawn from the [native translation protocol](../2026-12-06-native-query-translation/README.md). A prompt names either the mover or a stationary object, with the same rendered images in both conditions. There are 192 rightward or downward adjacent steps per prompt condition.

| Queried object | Correct sign in the plane | Mean aligned gain right / down | Image attention centroid progress right / down |
|---|---:|---:|---:|
| Moving | 189/192 | 0.349 / 0.529 | 52.7% / 53.0% |
| Stationary | 43/192 | −0.083 / −0.103 | 0.0% / 1.8% |

A gain of one means the projected Q change matches the physical step in the registered coordinate system. The frozen plane captures 38.65% of the pooled squared Q changes when the prompt names the mover. Ordinary color accuracy is 144/144 in each prompt condition.

On [12 additional ordinary-binding scenes](../2026-12-06-native-binding-ablation/README.md), removing the center-referenced plane component from the live visual Q at L17–27 drops the average target-minus-center margin from +11.69 to +3.51. The target remains first in 33/36 cases and the other three select the center. Both layerwise norm-matched controls keep 36/36 correct, with mean margins of +7.94 for the measured residual and +11.57 for random directions. The plane causes an extra drop of 4.43 logits versus the measured complement (95% scene bootstrap interval [3.10, 5.88]) and 8.06 versus the random complement ([7.00, 9.32]). Zero edits reproduce the baseline exactly.

## Reproduction and scope

The pinned revision is `cc594898137f460bfe9f0759e9844b3ce807cfb5`. Model execution uses BF16, Transformers 4.57.1, 448 × 448 images, and Modal L40S. No color-to-shape or independent architecture was evaluated in this run. Raw outputs under `output/binding_circuit/qwen25-visual-binding-replication/` include `binding.json.gz`, `geometry.json.gz`, `fit.npz`, and the 16 native motion archives. [Summary metrics](metrics.json) · [Completed Modal run](https://modal.com/apps/cnwangyuhan/main/ap-fxShzfBvygR9nNw26nyzBq)

```sh
.venv/bin/modal run -m experiments.visual_binding.modal_app::prefetch \
  --model Qwen/Qwen2.5-VL-7B-Instruct --revision cc594898137f460bfe9f0759e9844b3ce807cfb5
.venv/bin/modal run -m experiments.visual_binding.transfer.qwen25_replication
.venv/bin/python -m experiments.visual_binding.transfer.analyze_qwen25_replication \
  output/binding_circuit/qwen25-visual-binding-replication
```
