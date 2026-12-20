# Which native writes transfer the selected object?

A change in the visual contribution to the referring word at L13–15 redirected all 72 answers. At the final token in L16–21, the corresponding visual term alone redirected two. At this later site both the referring word and direct visual inputs mattered. Allowing the MLP to respond increased the answer margin even though clamping its output preserved all 72 last-token switches.

## Answer transfer

Forward replaces outputs in a center-shape query with outputs from a destination-shape query on the same image. Reverse exchanges the prompts and counts returns to the center. Each direction has 72 trials. Hits use the largest of six color logits. No keys, labels or inverse gradients were used to synthesize the writes.

| Output intervention | Ref forward | Ref reverse | Last forward | Last reverse |
|---|---:|---:|---:|---:|
| No edit | 0 | 0 | 0 | 0 |
| Final state at end of window | 72 | 72 | 72 | 72 |
| Attention across window | 67 | 72 | 72 | 72 |
| MLP across window | 0 | 0 | 0 | 0 |
| Both branches from donor | 54 | 55 | 72 | 72 |
| Attention from donor, MLP fixed to original receiver | 65 | 68 | 72 | 72 |
| Weight change with receiver V | 72 | 72 | 2 | 0 |
| V change with receiver weights | 0 | 0 | 17 | 25 |
| Visual contribution change alone | 72 | 72 | 2 | 0 |
| Referring-word V change alone | — | — | 30 | 34 |
| Referring-word contribution change alone | — | — | 36 | 30 |
| Donor attention except referring-word change | — | — | 0 | 0 |
| Donor attention except visual change | — | — | 21 | 12 |

No individual attention or MLP output switched the answer at any tested layer in either window. Joint donor outputs still start from a receiver residual. They need not equal an end-state transplant. At the last token an MLP-only transplant increased forward margin by 2.20 logits. Clamping the MLP during attention transfer cost 2.99 [2.61, 3.39] forward and 3.19 [2.83, 3.52] reverse. The corresponding referring-word costs were 1.01 [0.38, 1.70] and 0.25 [−0.24, 0.74]. These comparisons involve only the named token and layers. MLP computations elsewhere, including those producing donor states, remain available.

## What the residual accumulated

For each trial project the entry difference and each observed branch increment difference onto the end-state difference, then divide by the squared end-state difference norm. This signed accounting sums to one by construction. It does not assign causal percentages. We measured both BF16 additions at the attention skip and at block output.

| Contrast and site | Entry | Attention | MLP |
|---|---:|---:|---:|
| Change word, L15 referring | 75.7% | 11.2% | 13.2% |
| Same word, exchange shapes, L15 referring | 28.1% | 44.0% | 27.9% |
| Change word, L21 last | 13.1% | 54.9% | 32.0% |
| Same word, exchange shapes, L21 last | 12.3% | 55.5% | 32.2% |

For the last-token word change the direct referring-word, visual and remaining text contributions give 26.1%, 24.2% and 4.5% respectively, up to rounding and attention reconstruction error. The shape swap preserves color positions and changes the image. It is a geometry control only. All causal trials above change the prompt on a fixed image.

## Scope and checks

Qwen2-VL-7B-Instruct, seed 20261215, 24 new grid scenes (indices 52–75) with three destinations each. The two runs use the same scenes. Natural answers were 96/96 with identical paired logits across runs. The referring site is the final token of the shape name at L13–15. The later site is the last prompt token at L16–21. At each edited layer we replace the branch output with a frozen donor output or a mixture computed from paired natural traces. Unpatched computation remains live. Holding the MLP fixed replays the original receiver output. Other tokens can still relay the question. These direct paths differ from the earlier all-later-text relay experiment.

For weighted value reads, the contribution from a source subset is its attention-weighted V sum passed through the head output projections. Swap the subset contribution by adding donor minus receiver before the output projection. Weight-only and value-only changes hold the other factor at receiver values. Those partial effects need not add to the full change. Visual values were checked equal across same-image prompts. These operations intervene on activation terms, not OV parameters. No individual writer head, specific MLP feature or internal K subtraction is established.

Maximum relative error for reconstructing the final-token attention output was 0.00261. Maximum candidate-logit differences were 0.25 for zero versus original and 0.25 for reconstructed versus direct donor attention. Ties use candidate order, with counts in metrics (up to five per condition, including three forward word-only contributions). Intervals resample 24 whole scenes 5,000 times. All rows were included. Modal timed out waiting for final log streaming after both entrypoints completed. All expected data files arrived and passed scene, driver hash and natural-logit checks.

Run the following from the repository root with the pinned model volume. The first two commands use a GPU.

```sh
.venv/bin/modal run -m experiments.visual_binding.circuits.native_write_paths
.venv/bin/modal run -m experiments.visual_binding.circuits.native_ov_paths
.venv/bin/python -m experiments.visual_binding.circuits.analyze_native_write_paths
```

[Native writes](../../circuits/native_write_paths.py) · [OV interventions](../../circuits/native_ov_paths.py) · [Analysis](../../circuits/analyze_native_write_paths.py) · [Metrics](metrics.json) · [Raw paired traces and logits](rows.json.gz)
