# Two-dimensional query response scan

Does changing the coefficients of the frozen axes move image attention along the intended direction? How much does the response depend on an object being present at that location?

## Design

The run freezes the [original query directions and scale 2](README.md), uses the same Qwen2-VL-7B-Instruct revision and final-prompt L16–27 visual-edge intervention, and uses new scene seed `20261207`. Eight paired scene groups cover the four diagonal signs twice. Each group supplies an original rectangular layout, a layout with two occupied mirrored diagonals, and a layout identical to the original except that the designated diagonal object is removed. The original shape-to-color question still refers to the central object. Native target prompts and full target Q interchange are positive controls for each present object.

The two coefficients run from −1.25 to +1.25 original grid steps in increments of 0.25, for 121 points. A separate 16-direction sweep holds the concatenated Q edit norm fixed at that of the learned (+1,+1) edit. The random control applies the same coefficients to an orthogonal two-dimensional span with the same Gram matrix. The run saves the six color logits, 256 visual attention weights per layer averaged over heads, the rendered object masks, and the complete pre-mRoPE native query capture for each present object. Captures retain all 12 layers, 28 heads, and 128 dimensions per head. Attention arrays use float16 storage and native Q arrays store exact BF16 values promoted to float32.

## Results

On the ray from zero toward the designated diagonal, all 24 image-attention centroids advanced monotonically at the sampled steps along the projected target direction. The centroid is calculated from the attention averaged over heads and edited layers and normalized over the image tokens. Progress 1 indicates the intended diagonal displacement along the ray. Footprint mass is the sum of full-attention weights over the diagonal object's rendered mask, using the paired reference mask in the empty condition.

| Layout | Projected centroid progress at unit step | Diagonal footprint attention at zero → unit step | Designated color top-ranked at unit step | Equal-norm learned / random switches from central color |
| --- | ---: | ---: | ---: | ---: |
| Reference grid | 0.622 | 0.53% → 20.69% | 8/8 | 79/128 / 0/128 |
| Competing diagonals | 0.680 | 0.66% → 24.41% | 8/8 | 110/128 / 0/128 |
| Empty diagonal | 0.254 | 0.56% → 2.29% | — | 78/128 / 0/128 |

Attention moves in the intended direction even when the target is removed, but much less of it reaches the vacant footprint. At unit step, the reference and empty layouts differ by 0.368 in mean projected centroid progress and 18.40 percentage points in mean footprint attention. A smooth trajectory of an averaged centroid can also arise from changing the weights on multiple spatial peaks. The per-patch maps support inspection of that ambiguity.

All 88 native shape queries and all 88 corresponding full Q interchanges returned the intended color among six candidates. The zero-coefficient edit reproduced the corresponding intact receiver's logits exactly on all 24 images. The 384 learned-ring and 384 random-ring trials are repeated interventions within eight paired scene groups.

As a descriptive check on the newly stored Q, the frozen span contains a mean 55.3% of squared native center-to-diagonal difference on the reference layout and 34.5% on the competing-diagonal layout. In the reference layout the median projected parallelogram closure error is 0.365 grid steps. In full Q space the median closure residual norm is 1.273 times the native center-to-diagonal difference norm. These differences compare different named shapes in a scene. The residual combines position, object identity, and query effects, so it cannot by itself establish how much spatial information is encoded outside the plane.

## Reproduction

```bash
PYTHONPATH=. modal run experiments/visual_binding/steering/spatial_axes_response.py
```

The [completed Modal run](https://modal.com/apps/cnwangyuhan/main/ap-Ly2OFV4mcP7teMQmhHhftO) writes one compressed NumPy archive per layout and a manifest under `output/binding_circuit/spatial-axes-response/`. Each archive indexes the intervention axis as 121 grid points in row-major order (vertical rows, horizontal columns), 16 learned-ring points, then 16 matched random-ring points. Its native arrays index the listed objects in manifest order. Image coordinates increase rightward and downward. Scene indices refer to the same sampled objects across layouts.
