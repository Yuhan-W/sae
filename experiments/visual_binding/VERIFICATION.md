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

## Modal baseline smoke test

On 2026-11-16, the Modal adapter built a CUDA 12.8 image, cached the pinned
Qwen2-VL-7B-Instruct weights in the model Volume, and ran the baseline in BF16
on one NVIDIA L40S. The initial collection attempt found that the processor's
`use_fast=False` also selected a slow tokenizer. The loader now explicitly uses
the fast tokenizer and the slow Qwen2-VL image processor. All 16 local tests
passed, and a local check using the pinned processor assets confirmed both
classes and the fixed pixel limits.

| Check | Observed |
| --- | --- |
| Collection and resume | 20 groups, 120 images and 960 scored questions. The resumed task added 19 groups under the same run ID. |
| Collection resources | First group 27.80 s plus 9.24 s setup. The next 19 groups took 439.26 s plus 9.87 s setup. Peak CUDA memory was 15.72 GiB allocated and 16.22 GiB reserved. The first group's committed files totaled about 57 MB. |
| Residual patching | Eight receiver/donor pairs, three layers and five controls per pair, for 120 interventions. The reported work time was 39.06 s after setup and the initial shard verification. |
| In-place CPU analysis | All 20 groups and all planned pairs present. The report marked the run complete and contained 51 probe entries. All 960 forced-choice predictions were correct on this simple baseline. |

Run artifacts remain in `sae-visual-binding-runs` under `/baseline-smoke`. The
complete report is `/baseline-smoke/analysis-with-patches/analysis.json`. GPU
work times include processing and checkpoint commits. They exclude cloud queue
time and image build time. The revised dataset and expanded capture plan have
different resource requirements.

The maximum absolute candidate sequence log-score change from the 24 cached
identity interventions was **0.430805**. A focused diagnostic on the worst case
(`g0003`, left query, block 13) gave the following results:

- Recapturing the original four-prompt batch reproduced both the cached residual
  and the recorded scores exactly. The unpatched single-prompt scoring path
  differed from the recorded batch path by up to 0.309001.
- Patching with the single-prompt residual left all one-token candidates
  unchanged. The two multi-token candidates still moved by up to 0.121827
  when that residual was reused in the longer teacher-forced batch.
- Inserting each forward's own residual, recaptured with that forward's exact
  inputs and patch position, yielded zero score change in the diagnostic.

For formal interventions, use an unpatched receiver reference with identical
batching, padding and candidate suffixes, and report a matched-forward no-op
separately from cached self-interchange. Audit the cached self-interchange
error across development groups before interpreting small causal effects.

Modal runs: [weights](https://modal.com/apps/cnwangyuhan/main/ap-KVa8Dt8kuDDwgqddFCCHNG),
[first group](https://modal.com/apps/cnwangyuhan/main/ap-S7dbcYYRdvLd5MrlVs8bC2),
[resumed collection](https://modal.com/apps/cnwangyuhan/main/ap-jYH8SP5uJ2pPEqmGQurHqM),
[patching](https://modal.com/apps/cnwangyuhan/main/ap-V0aSVXFgYo58QnWzJGYsQM),
[analysis](https://modal.com/apps/cnwangyuhan/main/ap-3HIJHpmyQWhfRfgPEow4II),
and [identity diagnostic](https://modal.com/apps/cnwangyuhan/main/ap-bkuasbdgYdZK8vBqyvw5rm).

## Cross-scene recolor transfer, 2026-11-19

Used the existing Qwen2-VL-7B-Instruct baseline smoke collection. For every
receiver and each of its two swap directions, selected actual single-object
recolors of the exact ordered color pair from other scene groups. Donor
variants were target, repeated and nonrepeated recolors. Each donor group
contributed one vote after averaging its applicable edits. Donors could come
from either side and from any original split. This is a leave-one-group-out
development analysis, with overlapping donor pools. It does not test a frozen
train/test split or require different donor shapes.

On the baseline receiver image, the predicted residual addition at each image
token was the sum of the two donor mean vectors weighted by the receiver's
left and right object mask coverage. Controls exchanged the vectors across
sides or wrote only one side. The matched full-grid control replaced every
image token with its activation from the actual color-swapped receiver scene
at the same block, retaining the original text states. Effects are changes in
the destination-minus-original color log probability difference. Both
position-to-color questions and both shape-to-color questions were included.
All six color candidates were verified to be single tokens. The original,
natural swap and every intervention used the same four questions, token IDs,
padding and scoring routine. The final block is a structural negative control
because no later attention block can read an edit to its image-token outputs.

The geometry and intervention code is in `recolor_transfer.py`. Detailed
per-group results and predicted vectors are in the runs Volume under
`/baseline-smoke/recolor-transfer-v1`. The run separately audits exact live
self-interchange and cached self-interchange. The historical text patching
pipeline now also scores an unpatched receiver on the intervention path,
uses that reference for all score changes, and verifies a live self-write on
every candidate forward, including multi-token suffixes. The previously worst
pretrained text example again gave 0.430805 against the old batch reference,
0.121804 for cached self-interchange against the matched baseline, and exactly
zero for the corrected live self-write. All 16 local tests passed, including
matched self-writes for multi-token scores.

[Transfer run](https://modal.com/apps/cnwangyuhan/main/ap-EpNHOY5ka9vQOSZScb9qH1)
and [historical worst-case recheck](https://modal.com/apps/cnwangyuhan/main/ap-GssOgi49nh7ERuY6dGJVML).

Both directed colors had external donors for 16 of 20 groups (1–5 donor groups
per directed color). Groups g0005, g0007, g0010 and g0014 lacked coverage.
The four questions and three layers yielded 192 receiver-question-layer rows.
Within a receiver, average over its two sides for geometry or four questions
for behavioral shifts before taking medians across receivers.

| Block | Predicted vs. true swap cosine | Relative vector error | Aligned edit | Exchanged edit | Full swapped grid | Natural image swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | .854 | .528 | 6.03 | −.93 | 16.30 | 16.30 |
| 13 | .826 | .572 | 5.09 | −1.00 | 16.19 | 16.30 |
| 27 | .713 | .722 | 0 | 0 | 0 | 16.30 |

At blocks 6 and 13 every receiver had a larger aligned than exchanged effect.
In every receiver, for each of the two single-side writes at both blocks, the
mean absolute margin shift was larger for questions about the written side.
For block 6, the on/off medians were 3.52/.14 (left) and 5.84/.31 (right).
At block 13 the corresponding results were 3.67/.14 and 5.94/.25. Both
position- and shape-referenced color questions contributed. Exact live
self-write error was zero throughout; cached visual self-write reached .243832
in individual candidate scores. Small spillovers need cautious interpretation.

Among the 17 receiver sides in 14 groups with both donor locations available,
the same-side-only and opposite-side-only geometric predictors had median
group cosines .844/.807, .820/.777 and .732/.599 at blocks 6, 13 and 27.
This comparison conditions on exact color direction. Donor identities and counts
can differ across locations. Spatial addresses in causal edits were supplied
by the renderer masks. Neither the geometry nor the interventions isolate an
internal pointer, and there was no sparse autoencoder in this run.

## Paired geometry, answer margins and final prompt readout

All 20 baseline groups contributed. For the visual geometry comparison, the
single edit and the full swap give the measured object the same new color.
Each object vector is the coverage-weighted mean over its 16 × 16 grid region.
The centered spectrum uses one left-object swap difference per group and has
rank at most 19. The percentages describe this sample, pooled over color pairs.

| Block | Edited / unedited norm, single edit | Same local edit cosine | Left vs. right swap cosine | First / first three PCs, swap energy |
| --- | ---: | ---: | ---: | ---: |
| 6 | 1.86 | .857 | −.842 | 46% / 80% |
| 13 | 1.72 | .807 | −.839 | 44% / 79% |
| 27 | 1.67 | .761 | −.568 | 42% / 70% |

The position-swap and color-binding-swap images have the same color at each
side. With question wording fixed, the margin favoring the position-swap
image's answer fell by a median 15.88 log-score units for shape-to-color
queries (interquartile range 15.37–16.34) and 0.09 for position-to-color
queries (−0.26–0.35). Each group contributed its mean over two questions.

For the base-to-target-recolor contrast, divide the final prompt residual
difference norm when asking about the edited object by the corresponding norm
when asking about the other object. Wording stays fixed across images for
each difference. Parentheses count groups with a ratio above one.

| Query | Block 6 | Block 13 | Block 27 |
| --- | ---: | ---: | ---: |
| Position to color | 1.01 (12/20) | 1.09 (19/20) | 4.75 (20/20) |
| Shape to color | 0.99 (8/20) | 1.03 (15/20) | 4.40 (20/20) |

Only final prompt states were captured on the text side. These norm ratios
can reflect answer preparation as well as target selection. Each object's
nonzero mask covered 10–36 image tokens in the baseline images.

[Paired geometry and behavior run](https://modal.com/apps/cnwangyuhan/main/ap-yymVPqUjFxaB3xpN1UNmQm),
[opposite-side donor comparison](https://modal.com/apps/cnwangyuhan/main/ap-A0u3VMBJt9kE0hVYTC4J15)
and [text readout run](https://modal.com/apps/cnwangyuhan/main/ap-UVktW67tcXSoq0RmgV2V8H).
