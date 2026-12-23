# Corner steering with the two frozen query axes

How often does the signed sum of two axial query directions select a corner, counted over every run that reused the original Qwen2-VL fit? Corner targets never entered the fit or its calibration. This is a recount of archived runs. No model was run.

```sh
.venv/bin/python -m experiments.visual_binding.steering.diagonal_tally
```

The script recomputes hits from per-scene logits, except for the original 24 scenes and the 47-scene repeat, which it reads from saved metrics. It first checks that the later runs load the same two columns as the original fit.

| Test | Groups | Corner | Random | All three | Source |
|---|---:|---:|---:|---:|---|
| New scenes | 24 | 24/24 | 0 | 17/24 | [spatial axes](../2026-12-05-spatial-axes/README.md) |
| Six layouts | 24 | 144/144 | 0 | 96/144 | [generalization](../2026-12-05-spatial-axes/GENERALIZATION.md) |
| Dense command scan, two layouts | 8 | 16/16 | 0 | 13/16 | [response](../2026-12-05-spatial-axes/RESPONSE.md) |
| Blender shapes and two flat versions | 12 | 34/36 | | 17/36 | [Blender](../2026-12-06-blender-spatial-transfer/README.md) |
| Household objects | 12 | 12/12 | | 3/12 | [household](../2026-12-06-household-spatial-transfer/README.md) |
| Comparison of fits, two layouts | 48 | 93/96 | 0 | 45/96 | [axis audit](../2026-12-14-query-axis-audit/README.md) |
| Repeat of that comparison | 47 | 94/94 | | 49/94 | [axis audit](../2026-12-14-query-axis-audit/README.md) |
| Grid of the angular study | 48 | 48/48 | 0 | 32/48 | [angular control](../2026-12-16-angular-control/README.md) |
| Comparison with key-derived axes | 96 | 96/96 | 0 | 56/96 | [address space](../address-space/README.md) |
| Total | 319 | 561/566 | | 328/566 | |

With separate fits, Qwen2.5-VL gets 24/24 (all three 9/24). LLaVA gets 16/24 (6/24) on new scenes and 107/144 (58/144) on the six layouts.

- The total is descriptive. The runs differ in layout, purpose and command strength (scale 2, or query norm 150 in the last row), and one group supplies several layouts.
- No scene repeats among the 224 groups in the five tests whose records allow a direct comparison of layout and object assignment. The other tests are not checked against them.
- The sweep on groups 156–179 is excluded because it was used to choose strength. The head-mask runs reuse earlier scenes and are excluded.
- Single residual writes, angular targets within one quadrant and scenes with four occupied corners use other directions or tasks and are not counted here.
