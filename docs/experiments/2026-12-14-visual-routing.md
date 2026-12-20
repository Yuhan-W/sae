# How does a visual query adapt to a changing scene?

**Proposed sequence, 2026-12-14.** Start with a fixed circle, a fixed square and a moving triangle. Ask for the circle's color throughout. Can we predict which alternatives lose ground, locate the computation responsible, and reproduce its effect on new images? This is one study within the broader visual change project.

## What we know

- [Spatial steering](../../experiments/visual_binding/results/2026-12-05-spatial-axes/README.md) established composable edits. [Fitting comparisons](../../experiments/visual_binding/results/2026-12-14-query-axis-audit/README.md) left substantial single-axis errors. Keep the frozen fit as a reference.
- [Native rank recovery](../../experiments/visual_binding/results/2026-12-14-native-query-rank/README.md) and [competition and footprint tests](../../experiments/visual_binding/results/2026-12-14-query-function/README.md) establish that measured query changes can be compressed. The 119/120 rank-eight result uses the destination Q and changes which shape is named. The fixed-circle crossover isolates a different effect. Near Q minus far Q shifts the target-over-triangle margin by +2.68 logits on near images and −1.55 on far images.
- [L15 rescue](../../experiments/visual_binding/results/2026-12-06-rescue-spatial-plane/README.md) and the [spatial ID bridge](../../experiments/visual_binding/results/2026-12-14-spatial-id-bridge/README.md) show that an upstream write can change downstream queries. They leave the origin of competition adaptation open.

## 1. Establish the effect to explain

The following is a new descriptive analysis of the existing 24 crossover groups. On near images, replacing far Q with near Q changed the target, fixed square, moving triangle and mean of three absent color logits by +0.185, −2.180, −2.496 and −2.133. Raw logits can shift together. Use within-answer differences.

| Near Q minus far Q, in logits | Far image | Near image |
|---|---:|---:|
| Circle minus triangle | −1.552 | +2.681 |
| Circle minus square | −1.060 | +2.365 |
| Square minus triangle | −0.492 | +0.316 |

The last row isolates the additional disadvantage of the triangle relative to a visible reference. Its near-minus-far interaction is +0.809 [0.353, 1.313] across groups. The near-image contrast alone is +0.316 [0.000, 0.681]. The two terms add exactly to the first row. This is a decomposition of score differences, not an attribution to separate circuits. The square may itself compete.

In the same archive the near-image change in mask-weighted mean attention mass is +0.679 percentage points at the circle, −0.066 at the triangle and −0.009 at the square. A head average cannot establish that the score effect travels through those patches.

**Next run.** Treat these 24 groups as development data. On fresh groups balance colors, swap the moving and stationary distractor identities, and vary distance along the same ray. The old far condition was diagonal and the near condition axial. Retain the original layout as a replication arm. Use the same two donor queries on both receivers. Keep the question, target, palette and object count fixed within a pair. Report the query-by-receiver interaction for target versus fixed distractor and fixed versus moving distractor separately. Check absent colors, attention mass, regional attention log odds and all six candidate scores. Include the unchanged-query control. Bootstrap whole groups, averaging orientations within group.

**Decision.** If the additional disadvantage follows the moved object across identities, pursue selective competition. If only the broad target advantage transfers, explain target selection. If both disappear, investigate spatial alignment and batching before extending the claim. Both effects may coexist.

## 2. Find the downstream path

Collect per-head target, competitor and background scores, weights and value contributions during step 1. First check whether the contrast survives changing only the relevant Q–K scores on a fixed receiver. Restore those scores to baseline during the full Q change, then replay the suspect changes alone. Keep other scores live and renormalize the entire row. Include matched head sets and spatial controls. Measure the two output contrasts from step 1, not just the predicted score change.

If local patches fail, test the wider visual field and non-image mass. If routing changes survive but fail to explain output, hold weights fixed and patch value contributions through the output projection. Run a detailed K/position or OV analysis only on a path that carries the effect. Select heads on development groups and confirm on independent groups. Previous [readout interventions](../../experiments/visual_binding/results/2026-12-04-readout-closure/README.md) supply the controls.

## 3. Identify where the query change is constructed

Swap the L15 referring-word residual between the same two scenes with the receiver image fixed. Compare the induced downstream scores and margins with direct final-token Q replay. Block the identified path during the swap and restore it separately. Include the known target-movement positive control. If the competition effect transfers, trace the early visual contributions into L15. If it stays with the receiver, test later image reads and other text relays. A null single-site patch cannot rule out redundant encoding.

## 4. Test a predictive model and its scope

Only after the relevant margin and paths are known, compare a coordinate baseline, a contrastive key update and minimum-relative-entropy query fitting. Add Fisher preconditioning only if it resolves a measurable error. Freeze hyperparameters and head selection on development data. Never use the held-out natural endpoint Q or answer logits to construct an edit. Label known masks as oracle supervision. Score both directions of the crossover, unintended changes, and removal/restoration of the predicted component of native Q. Successful synthetic steering alone does not show the model implements an optimizer.

**Finish line.** Replicate the smallest supported mechanism on a second checkpoint and a second task, such as color-to-shape. Report what fails to transfer. A verified pathway and its limitations are a complete result even if the optimization account fails. Use that pathway as the fidelity target for a later SAE comparison against SVD. Keep dense geometry, shape, camera/depth, video and toy-model training as separate extensions.

<details>
<summary>Reproduce the exploratory score check from the repository root</summary>

```sh
.venv/bin/python - <<'PY'
import numpy as np
from experiments.visual_binding.spectral.query_function import ROOT, COLORS_LIST, palette
from experiments.visual_binding.spectral.analyze_query_function import paired

rows = []
for i in range(24):
    ids = [COLORS_LIST.index(c) for c in palette(i + 20)[0]]
    with np.load(ROOT / f"cross-{i}.npz") as f:
        scores = f["logits"][3:][..., ids]
    rows.append((scores[:, :, 2] - scores[:, :, 1]).mean(0))
d = np.asarray(rows)
print("Far and near changes by color role", d.mean(0))
for a, b in [(0, 2), (0, 1), (1, 2)]:
    v = d[:, :, a] - d[:, :, b]
    print(a, b, paired(v[:, 0]), paired(v[:, 1]), paired(v[:, 1] - v[:, 0]))
PY
```

</details>
