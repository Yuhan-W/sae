# Local verification record

Date: 2026-11-15. Scope: phase-one implementation validation on macOS arm64, Python 3.12. No pretrained-model experiment or remote GPU job was executed.

## Automated checks

```bash
.venv/bin/python -m pytest experiments/visual_binding/tests -q
bash -n experiments/visual_binding/run_phase1.sh
.venv/bin/python -m compileall -q experiments/visual_binding
```

Final local result: **15 passed in 4.13 seconds**. Shell syntax, Python compilation, and staged Git whitespace checks also passed.

The test suite contains 15 tests covering:

- Transformation labels, fixed rendering geometry, and group/composition exclusion rules.
- Default-dataset uniqueness and training coverage of all individual colors and shapes.
- Raw patch ordering against actual Qwen2-VL image preprocessing.
- Correct question correspondence under object swaps.
- Actual tiny-model vision, merger, and LLM capture; padding consistency; query-independent visual prefixes.
- Selective vocabulary projection versus the full official forward path.
- Multi-token teacher-forced likelihoods against direct full forwards, with a nontrivial patch fixed at the prompt boundary.
- Identity patch equivalence and hook cleanup after an exception.
- A real-model end-to-end pipeline: 20 groups, six images, eight questions, collection, resume, interventions, and all analyses.
- Incomplete-checkpoint recovery, corrupt completed-checkpoint rejection, changed-runtime rejection, and immutable run configuration.
- Held-out probe fitting and group/dependence-aware uncertainty calculations.

The test model is a randomly initialized Qwen2-VL with three 32-dimensional language blocks, two 32-dimensional vision blocks, and 56 × 56 images. It uses a local word-level test vocabulary through Qwen2TokenizerFast; no downloaded pretrained weights or network are needed for these tests. Its predictions have no scientific interpretation.

## Separate official-asset check

Fetched only processor/tokenizer/configuration assets for:

- Model: `Qwen/Qwen2-VL-7B-Instruct`
- Revision: `eed13092ef92e448dd6875b2a00151bd3f7db0ac`
- Explicit slow processor: `Qwen2VLImageProcessor`

Observed a 448 × 448 image producing `image_grid_thw = [[1, 32, 32]]` and `pixel_values.shape = [1024, 1176]`. The official configuration has 28 language blocks, language width 3584, and vision width 1280. Candidate tokenizations were:

| Answer | Token IDs |
| --- | --- |
| circle | 25857 |
| square | 37476 |
| triangle | 55114 |
| pentagon | 45125, 6113 |
| hexagon | 17308, 6113 |
| star | 11870 |
| left | 2359 |
| right | 1291 |

For the tested position→shape prompt, concatenating each of the six shape strings preserved the prompt/answer token boundary. The implementation defines its scores directly on the saved candidate token sequences.

This asset check does **not** exercise the downloaded model weights, CUDA kernels, full-model memory usage, or throughput.

## Full-resolution data audit

Generated 200 groups at 448 × 448 with seed 20261115 in the ignored local path `data/visual_binding/local_audit_final`.

- Dataset ID: `cd5a2d1af66c9c5cfdd42459b3f8a1217ca7121971d6d0309a56a52c7fae6d75`.
- Split counts: 120 training, 40 validation, 20 IID-test, 20 composition-test.
- 1,200 image files with 1,200 distinct content hashes.
- Visually inspected the generated contact sheet for shapes, colors, slot positions, and six transformations.
- Default patch plan: 76 receiver/query pairs, or 1,140 interventions at three layers and five controls.
- Two selected composition-test receiver groups (`g0054`, `g0049`) lack a content-disjoint donor within that split. Both are explicitly excluded in the patch plan and retained in observational analyses. This follows the split/donor constraints, not model accuracy.

Generated images and experimental outputs are not committed to Git; the generator recreates them.

## Tested package versions

| Package | Local version |
| --- | --- |
| torch | 2.14.1 |
| torchvision | 0.29.2 |
| transformers | 4.57.1 |
| tokenizers | 0.22.2 |
| huggingface-hub | 0.36.2 |
| numpy | 2.5.4 |
| Pillow | 13.0.0 |
| scikit-learn | 1.9.1 |
| pytest | 8.4.2 |

The requirements allow an appropriate CUDA PyTorch/torchvision installation; that environment remains to be tested. Every run records installed versions and rejects incompatible resume.

## Remaining checks before interpreting research results

1. In a Cloud Bursting allocation, execute the one-group pretrained GPU smoke run and inspect behavior, numerical values, memory, and runtime.
2. Confirm shape/color recognition is adequate for each category; treat poor recognition as a task-validity problem, not evidence about binding.
3. Finish collection/interchange with fixed configuration, then inspect all controls and identity-patch differences before substantive interpretation.
4. Use independent seeds/runs and relevant additional controls for confirmatory claims. The initial pilot, forced-choice scoring, synthetic scenes, exploratory probes, and full-vector interventions have the limitations documented in PROTOCOL.md.

No SAE was trained, no mechanistic finding is claimed, and no merge or remote submission is part of this implementation step.
