# Linking the L15 referring-token rescue to the spatial query plane

Does an upstream intervention that changes the selected object produce native query changes in the frozen spatial plane? Does removing that part of the change interfere with reading the new position?

## Results

The single L15 rescue produced directionally consistent final-token queries downstream. The horizontal gain had the predicted sign for all 20 questions in each task at every layer from L17 to L27. The mean gain was 0.02–0.04 at L17, 0.55–0.56 at L19 and 0.73–0.78 at L27. Across the full stacked query, the mean horizontal coefficients per step were 0.59 and 0.53. The frozen plane captured 50.8% and 39.0% of the squared rescue-induced query difference for shape-to-color and color-to-shape, respectively.

![Horizontal gain after the single L15 rescue and readout margins after matched query subtractions](rescue-plane.png)

| Condition | Shape-to-color target wins | Mean margin | Color-to-shape target wins | Mean margin |
|---|---:|---:|---:|---:|
| Baseline | 0/20 | −7.59 | 0/20 | −11.82 |
| L15 rescue | 20/20 | +5.98 | 19/20 | +7.76 |
| Remove plane | 5/20 | −0.84 | 1/20 | −3.90 |
| Matched rescue residual | 20/20 | +5.11 | 19/20 | +5.67 |
| Matched random | 20/20 | +5.87 | 19/20 | +7.80 |
| Clamp to baseline Q | 0/20 | −4.48 | 0/20 | −8.81 |

Plane subtraction removes 50.3% and 59.5% of the mean rescue margin gain. The same-norm subtraction along the measured rescue residual removes 6.4% and 10.7%. The extra margin drop from plane subtraction relative to this paired control is 5.95 [5.08, 6.83] and 9.57 [8.39, 10.72] logits, with 95% scene-bootstrap intervals. Averaged across L17–27, the destination-minus-origin object attention changes from +4.45 to −3.26 percentage points for shape-to-color and from +1.89 to −2.34 points for color-to-shape. It stays destination-favoring under both matched controls.

The baseline and rescue candidate logits match the archive exactly in both tasks. The zero-delta pass gives identical rescue logits, with differences in side-attention contrasts below $10^{-6}$. The results support a causal contribution of the frozen query plane downstream of the upstream rescue. The residual left after removing the measured planar component, contributions at other token positions, and the natural dynamics after each subtraction may all affect the remaining rescue margin. The source edit copies the entire referring-token residual. This experiment does not establish a two-dimensional code at L15 or track a single invariant residual state across layers.

[Completed Modal run](https://modal.com/apps/cnwangyuhan/main/ap-iWhlCRef9o0vfl5jqT8Bxq) · [Metrics](metrics.json)

## Experimental setup

The study reuses the ten eligible scene groups from the [archived readout-closure experiment](../2026-12-04-readout-closure/README.md). Each group contributes questions starting on both sides for shape-to-color and color-to-shape. Both tasks use the same scene groups. The checkpoint and frozen axes match the [spatial-axis fit](../2026-12-05-spatial-axes/README.md). Model and fit hashes are stored in the run output.

For both baseline and rescue, write the same strict-scene image residuals at the output of L15. The rescue additionally copies the crossed donor's L15 referring-token residual. At L15, all other token residuals are bitwise identical to those of the baseline. From L16 onward, the baseline and rescue used to measure geometry run with no further intervention. Capture the final prompt token's pre-mRoPE query from all 28 heads at L16–27.

Let $d_\ell=q_\ell^{\mathrm{rescue}}-q_\ell^{\mathrm{base}}$ and write $A_\ell=[a_{\ell,x},a_{\ell,y}]$ for the layer block of the frozen axes. Side centers are at 25% and 75% of the image width, so the intended horizontal displacement $\delta_x$ is +1.5 or −1.5 units of the original fitting grid. The layer gain is

$$
\frac{d_\ell^\top (a_{\ell,x}\delta_x)}
     {\lVert a_{\ell,x}\delta_x\rVert_2^2},
$$

The figure compares each gain to the frozen unscaled prediction of 1. The stacked geometry uses the least-squares projection onto all twelve frozen blocks.

## Causal comparison

At the final token, L16's query is identical in the two native traces. The first attention operation after the rescue can read the modified referring token, and the final token's own query at that layer is computed before this read. Therefore the three matched subtraction conditions operate on **L17–27**. Restrict both frozen columns to those layers, vertically stack them as $A_+$, and project the unperturbed rescue difference $d_+$ onto their span. Then apply each of the following fixed perturbations to the live queries when computing the image scores during a new rescue forward pass.

| Condition | Perturbation |
|---|---|
| Remove plane | Subtract the layer block of $A_+ A_+^+ d_+$. |
| Matched rescue residual | In each layer, project the measured rescue difference to the orthogonal complement of that layer's two columns, match its norm to the removed plane block, and subtract it. |
| Matched random | Use a seeded random direction in the same layer-local complement and match the same norm. |
| Zero delta | Apply zero with the same hook. |
| Clamp to baseline Q | Use pre-recorded baseline queries for the visual logits across L16–27 as a positive control. |

The hook keeps live image keys and values and live non-image logits, then renormalizes the full attention row. The matched edits are fixed using the unperturbed rescue trace. Later-layer live queries can change in response to earlier perturbations. The intervention tests sensitivity to cancelling the measured planar component, with scope limited to the final prompt token and visual attention edges. Controls match layerwise query norm, a comparison in query space. Individual heads and visual score changes can differ in magnitude.

The readout metric is destination minus origin candidate logit. Top-1 considers all candidates. Attention mass is summed over the strict-scene object footprints after averaging heads. Intervals resample the ten scene groups with both questions kept together.

## Reproduction

From the repository root, with the December 5 fit and reference in `output/binding_circuit` and the archived baseline-smoke data mounted through Modal:

```bash
modal run -m experiments.visual_binding.steering.rescue_spatial_plane
python -m experiments.visual_binding.steering.analyze_rescue_spatial_plane \
  output/binding_circuit/rescue-spatial-plane/results.json.gz \
  experiments/visual_binding/results/2026-12-06-rescue-spatial-plane
```

The run directory holds full baseline and rescue queries as well as per-question attention and logits for each intervention.
