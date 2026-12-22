# Object-key geometry and natural addresses at initialization

[Address lattices](addresses.pdf) · [Current-layer rotation](rotation.pdf) · [LLaVA collection](https://modal.com/apps/cnwangyuhan/main/ap-8oSewBhZluWYEslTF6QXxD)

## Findings

The K-only ridge uses separate fits before and after the current rotation. Natural query differences act on the rotated keys. All three readers use the same four donor sites. Entries below give off-axis correlations averaged over seeds in the initialization rows.

| Model | K ridge before x / y | K ridge after x / y | Natural x / y |
|---|---|---|---|
| Qwen2-VL initial | .134 / .995 | .198 / .995 | −.022 / .544 |
| Qwen2-VL trained | .988 / .985 | .988 / .986 | .984 / .983 |
| LLaVA initial | .038 / .989 | −.046 / .952 | .055 / −.053 |
| LLaVA trained | .954 / .986 | .292 / .975 | .935 / .993 |

The trained LLaVA horizontal correlation drops sharply under the four-point K-only fit after rotation. Natural query differences on those same post-rotation keys recover high off-axis correlations. This comparison concerns specific readers. It neither bounds optimal decoding nor establishes that Q learned to invert RoPE.

The random post-rotation row-major quadratic explains 97.81% in Qwen and 39.72% in LLaVA. Row alone explains 97.33% and 39.58% respectively. The fixed-phase 5 by 5 control yields 98.18% and 47.02% for the row-major quadratic. High fit alone provides weak evidence for a literal flattened sequence code.

On the trained LLaVA repeat, query and six candidate logits match the archived movement panel exactly. Maximum absolute pooled post-rotation key difference is 3.58e-7. Color hits are 1,883 of 1,944. Each fresh LLaVA initialization has 324 hits.

## Matched design

The two checkpoints use the same 24 movement assignments, four objects, 448 px canvas, target question and 81 physical positions per assignment. One step is 28 px, or one Qwen merged token and 1.5 LLaVA patches. No outcome filtering. The 1,944 trials per network reuse images across models. Six-way hits use the first token of each candidate color. For LLaVA one color spans two tokens.

Qwen2-VL-7B-Instruct uses the archived [paired collection](../functional-geometry/README.md), layers 16–27. LLaVA-1.5-7B uses layers 20–31. The three controls per architecture are fresh full-model Hugging Face draws with seeds 2026122201 through 2026122203, including the visual backbone, language model and multimodal projection. Their weights were cast to bfloat16 while frequency buffers retained their original precision. These draws are architectural references. They do not track the training history of either checkpoint. Model differences include visual tokenization, positional scheme, training and backbone design.

For each render pool the moving object's scaled keys by fractional mask coverage, separately before and after the current language layer's rotary operation. Rotation precedes pooling in the latter measurement. The pre-rotation measure retains all upstream effects. Q is the last prompt token after rotation. The key trajectory crosses renders and differs from a fixed-image field of all visual tokens. This collection does not measure the full-field Laplace spectrum.

## Measurements

- Center each trajectory across positions. Standardize x, y and their squares. Sum projection energies over all stacked channels before dividing by total energy, then average ratios over assignments. Compare with a one-dimensional quadratic in x + W y, where W is 16 or 24. The common 1.5 multiplier in LLaVA cancels under projection. This is a continuous row-major coordinate proxy. The row-only baseline uses y and its square. Neither regression isolates the origin of position information.
- Measure cosine and norm ratio of fitted x and y columns, the smaller-to-larger singular value ratio of this two-column fit, and the energy fraction after subtracting each row mean. The singular value ratio describes linear conditioning only. The 5 by 5 even-coordinate check keeps target patch phase fixed across positions in both models and also changes grid density.
- Estimate two natural axes using signed differences at ±3 on the two axes divided by six, averaged over eight donor assignments. Average Q heads sharing the same key within each group. The alternative ridge fit uses the same four sites, centered within each donor, with penalty 0.01 times the mean training row energy. The address is the pair of inner products with pooled keys, summed over groups. Center addresses per receiver for relative comparisons. The lattice shows means on the 16 remaining assignments. Signed correlations pool the 64 off-axis sites per receiver before averaging maps. Address singular ratios use the linear fit to the mean lattice. This 81-site protocol differs from the older 60-site Qwen atlas.
- Pairing is the mean of corresponding four-feature Q and K direction cosines within each head on the 16 receiver assignments. Fits for this descriptive diagnostic use all positions within each assignment. It differs from both address transfer and the angle between the two K directions.

## Reproduction

Run from the repository root using the archived Qwen paired caches and LLaVA panels. The remote collector reuses completed files per seed. Collection used one L40S. The download, analysis and plotting steps use no GPU.

```sh
export PYTHONPATH=.
.venv/bin/modal run experiments/visual_binding/llava/initialization.py::collect
mkdir -p tmp/llava-init
for name in init0 init1 init2 trained; do
  .venv/bin/modal volume get sae-visual-binding-runs llava-init-v1/$name.npz tmp/llava-init/$name.npz
done
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python -m experiments.visual_binding.llava.compare_init
PYTHONPATH="$HOME/.codex/skills/data-visualization/scripts:." .venv/bin/python -m experiments.visual_binding.llava.plot_init
```

The JSON files retain pre/post measurements, the even-grid sensitivity check, per-direction matching, effective address coordinates, and run provenance. Init 1 through 3 in the plots correspond to files init0 through init2. Raw LLaVA extracts live under llava-init-v1 on the runs volume.
