# Frozen spatial plane ablation during ordinary visual binding

In 24 new scene groups, ordinary Qwen2-VL-7B-Instruct answered all 96 shape-to-color questions correctly. All 72 peripheral questions and their paired center questions were therefore eligible. Subtracting the plane component reduced the target-versus-center margin and redirected all five changed decisions to the center. The other 67 decisions remained correct.

## Design

Each 448 × 448 scene places four different shapes and colors at the center, one horizontal neighbor, one vertical neighbor, and the corresponding corner. Quadrants are balanced. Scene seed is `20261210`. Every scene supplies the ordinary center prompt and all three ordinary target prompts. The model revision and frozen fit hashes are included in the raw result. The Q plane is the December 5 fit restricted to L17–27, matching the layers used for rescue subtraction.

Stack the final prompt token's pre-mRoPE queries across the selected layers and all heads. Define $d=q_{\mathrm{target}}-q_{\mathrm{center}}$ from ordinary forward passes on the same image and $P=A_+A_+^+$ for the restricted frozen axes. During a repeat of the target prompt, subtract the appropriate layer block of $Pd$ from the live query used for image scores. Non-image scores and vision keys and values are live. The intervention changes the entire row's softmax normalization. Controls subtract a layerwise norm-matched vector from the observed difference or from a seeded random direction, projected into each layer's local complement. Separate positive controls subtract the full $d$ or clamp the image-scoring query to the recorded center query. Zero delta reproduces the ordinary candidate logits exactly.

## Results

| Intervention | Target top-1 | Center top-1 | Mean target − center logit margin | Target attention | Center attention |
|---|---:|---:|---:|---:|---:|
| Ordinary forward | 72/72 | 0/72 | +9.67 | 8.00% | 0.52% |
| Subtract plane | 67/72 | 5/72 | +3.97 | 4.18% | 2.05% |
| Subtract matched residual | 72/72 | 0/72 | +7.77 | 6.35% | 1.64% |
| Subtract matched random | 72/72 | 0/72 | +9.60 | 8.19% | 0.56% |
| Subtract full difference | 27/72 | 45/72 | −0.66 | 1.32% | 6.77% |
| Clamp image Q to center | 0/72 | 72/72 | −5.58 | 0.61% | 8.42% |

Attention is mean full-row mass within the rendered object footprint, averaged across edited layers and heads. The mean paired margin drop exceeds the matched observed residual by 3.80 logits (95% scene bootstrap interval [3.06, 4.58]) and the matched random direction by 5.63 ([4.99, 6.32]). The excess center selection rate is 6.94 percentage points ([1.39, 13.89]) against either matched control, with three correlated moves retained within each resampled scene. The directional change in both logit margin and object attention supports a causal contribution during ordinary binding. Residual performance is high, and the full difference has a substantially larger behavioral effect. The intervention cancels a fixed center-referenced component measured before the edit, at the final token's visual edges in L17–27. Other states can respond during the edited run.

[Completed GPU run](https://modal.com/apps/cnwangyuhan/main/ap-2ykyr92N4T1wJlijkm5PUK) · [Metrics](metrics.json)

## Reproduction

Use the saved original spatial axes fit and reference under `output/binding_circuit`. Run from the repository root.

```bash
modal run -m experiments.visual_binding.steering.native_binding_ablation
python -m experiments.visual_binding.steering.analyze_native_binding_ablation \
  output/binding_circuit/native-binding-ablation.json.gz \
  experiments/visual_binding/results/2026-12-06-native-binding-ablation/metrics.json
```
