# Visual binding and spatial addressing

Start with the [paper](../../reports/spatial-representations/draft.pdf), the [phase report](reports/phase-report/visual-binding-phase-report.pdf) or the [result archive](results/). The paper's main experiments are indexed below. Run commands in the result notes from the repository root.

| Question | Code | Experiment notes |
|---|---|---|
| Can selection be changed independently of content? | [binding](binding/), [circuits](circuits/) | [Selection and readout](results/2026-12-04-selection-readout/), [OV transport](results/2026-12-15-ov21/) |
| How well do axes transfer? | [steering](steering/), [transfer](transfer/) | [Composition](results/2026-12-05-spatial-axes/), [Qwen2.5](results/2026-12-10-qwen25-replication/) |
| What fields can visual keys express? | [key_fields](key_fields/), [addressing](addressing/) | [Shared fields](results/2026-12-16-shared-key-fields/), [Addresses](results/address-space/) |
| Which directions control behavior? | [duality](duality/) | [Single writes](results/dual-write/), [Radial control](results/radial-control/), [Local frames](results/local-dual/) |
| Which properties persist in native computation? | [geometry](geometry/), [spectral](spectral/) | [Initialization](results/address-alignment/), [Motion and switching](results/functional-geometry/), [Query dimensions](results/spectral-filter/), [Smooth keys](results/smooth-keys/) |
| How does spatial alignment vary across architectures? | [LLaVA](llava/) | [Matched trajectories and switches](results/llava-ab/), [Initialization](results/initialization/) |
| How do keys transmit spatial variation? | [Spectral analysis](spectral/) | [Joint modes and PCA](results/joint-modes/), [Smoothness ranks](results/qwen2-laplace/), [Localization](results/laplace-localization/) |
| Which modes support control? | [Interventions](spectral/) | [Five bases](results/basis-intervention/), [Spectral truncation](results/direct-spectrum/) |
| Which observations identify an algorithm? | [algorithm_zoo](algorithm_zoo/) | [Constructed controls](results/algorithm-zoo/) |

## Running and archiving

The root modules provide the shared dataset, model, collection, patching, analysis and Modal interfaces. Keep their import paths stable for the Stroop and SAE experiments. Use module paths such as `python -m experiments.visual_binding.geometry.matched_qk` for analysis. See [Modal instructions](MODAL.md) for remote jobs. Run `python -m pytest -q experiments/visual_binding` for local tests.

Result folders retain their original names. Git contains the summaries, trial records, plots and selected compact arrays. The [checksum inventory](results/local-artifacts.sha256) lists local arrays, synthetic model weights and the generated rank browser excluded from this snapshot. To verify restored files run `shasum -a 256 -c results/local-artifacts.sha256` from this directory. Checksums identify the original bytes. Recreating files from the linked experiment instructions can require raw captures, Modal volumes or GPU runs and can produce different bytes. Run `tectonic draft.tex` in `reports/spatial-representations` to build the manuscript with the checked-in figure PDFs.

The collection pipeline fingerprints the Python source tree. Use a new run name after changing the package layout. For exact historical collection environments use the original revision. The circuit analyses recognize the old flat driver imports as well as their package-qualified equivalents.

## Phase one baseline

This experiment asks whether visual changes alter object content, spatial selection, or both in Qwen2-VL. It collects raw representations and tests residual interchange before attempting an SAE. The pretrained pilot used 20 groups, 120 images and 960 forced-choice questions. The 200-group configuration below is the planned scale.

## Preliminary findings

Qwen2-VL-7B-Instruct answered all 960 questions correctly. On the same images, differences in answer margins and activations still distinguished the visual edits.

- **Visual geometry.** At block 6, the same local recolor in a single-object edit and a two-object color swap had a median cosine of 0.86. The two objects' swap differences pointed in opposing directions (median cosine −0.84).
- **Cross-scene transfer.** Both directed colors had donors for 16 of 20 receivers. At block 6, the median cosine between predicted and measured regional differences was 0.85. Writing both predicted differences to their corresponding image regions shifted the destination-minus-original color margin by +6.03, compared with −0.93 after exchanging the write locations and +16.30 for the natural image swap. The renderer supplied the spatial masks.
- **Text readout.** At the final prompt token, changing the queried object's color produced a median residual difference norm 4.75 times as large as changing the other object's color for position-based queries at block 27. The ratio was 4.40 for shape-based queries. The queried-side edit also changes the expected answer.

These exploratory results describe one checkpoint and seed. They establish a raw-residual reference for future SAE comparisons. [Layerwise results, controls and run records](VERIFICATION.md#cross-scene-recolor-transfer-2026-11-19).

## Follow-up experiment record

The [December 6 phase report](reports/phase-report/visual-binding-phase-report.pdf) connects the archived timing experiments to the selection and readout circuit, native query transfer, frozen spatial axes, attention response scans, fixed-identity object translation, ordinary-binding ablation, L15 rescue and two-coordinate writes, and layer, head, and orthogonal-complement diagnostics. The [LaTeX source](reports/phase-report/visual-binding-phase-report.tex) uses figures from the report and experiment result directories. Run the following command from the report directory to rebuild the PDF.

    tectonic visual-binding-phase-report.tex

The December 1 record brings together color and shape logit lenses, color edits at fixed image positions, actual donor-token replacements, and the layer sweep of target selection and color retrieval. It includes figures, candidate logits, and per-group timing data. [Read the experiment record](results/2026-12-01-visual-binding/README.md)

The December 4 pilot holds the post-swap image state fixed, localizes a text state that can redirect the answer, and tests attention-head contributions to attribute readout. [Read the selection and readout record](results/2026-12-04-selection-readout/README.md)

The circuit follow-up tests grouped image-to-text reads in both intervention directions, measures spatial spread beyond the object mask, and combines separately sourced selection and content changes. [Read the grouped circuit record](results/2026-12-04-readout-closure/README.md)

The spatial-axis follow-up fits two query directions using only center and cardinal targets, then tests their composition on held-out corners. [Read the spatial-axis record](results/2026-12-05-spatial-axes/README.md)

The frozen-axis evaluation varies receiver position, spacing, and distractor geometry. The response scan measures attention and color decisions across the query plane and retains complete native Q vectors. [Frozen-axis evaluation](results/2026-12-05-spatial-axes/GENERALIZATION.md) · [Response scan](results/2026-12-05-spatial-axes/RESPONSE.md)

The fixed-identity translation study moves one object while preserving its shape, color and prompt. It measures how native queries move in the frozen plane and compares those changes with the calibrated steering edit. [Native query translation study](results/2026-12-06-native-query-translation/README.md)

The L15 rescue follow-up links an upstream referring-token edit to naturally emerging late-query directions and tests whether subtracting the frozen plane disrupts visual readout. [L15 rescue and the spatial query plane](results/2026-12-06-rescue-spatial-plane/README.md)

The ordinary-binding follow-up subtracts the frozen plane from a native target query. The L15 study separately fits and tests a two-coordinate write at the referring word, then subtracts the downstream plane during that write. [Ordinary binding ablation](results/2026-12-06-native-binding-ablation/README.md) · [L15 spatial write](results/2026-12-06-l15-spatial-write/README.md)

A frozen-plane diagnostic maps the edit norm across all 336 heads, tests layer and head subsets, and measures the complete native query component orthogonal to the learned plane. [Spatial plane diagnostics](results/2026-12-06-spatial-plane-diagnostics/README.md)

## What runs

- 200 scene groups, six controlled images per group, eight questions per image: **1,200 images / 9,600 trials** at 448 × 448.
- Group-disjoint training, validation, IID-test, and composition-test splits: **120 / 40 / 20 / 20 groups**. All transformed images stay with their group.
- Full candidate-answer token likelihoods; object-region visual representations and final-prompt residual states at three LLM blocks.
- Held-out linear probes, paired behavior comparisons, and descriptive slot/content alignment.
- Five residual-interchange conditions, including cross-scene donors with disjoint shape vocabularies. Default: up to ten receiver groups per split, two directions, three layers, five controls (**up to 1,200 interventions**).

[PROTOCOL.md](PROTOCOL.md) defines the controls, measurements, interpretation limits, and artifact schema. This is a conceptual follow-up to binding work, not an exact reproduction or a novelty claim.

## Local setup and tests

Run from the repository root. Use Python 3.12; install a compatible PyTorch/torchvision pair for your machine. The requirements pin Transformers because the hooks depend on its Qwen2-VL implementation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/visual_binding/requirements.txt
python -m pytest experiments/visual_binding/tests -q
```

Tests require no Hugging Face credentials, network, downloaded weights, or GPU. They use the actual Transformers Qwen2-VL model, image processor, and hooks with a tiny random configuration and a local test tokenizer. They do not validate the pretrained model's reasoning ability.

Generate and inspect a dataset without loading a model:

```bash
python -m experiments.visual_binding.dataset \
  --output data/visual_binding/seed20261115
```

Inspect `contact_sheet.png` and `manifest.json`. Sampling is seeded and constrained, **not exactly factorial-balanced**; the manifest records actual condition/side/color/shape counts. `--template 1` creates a separate prompt-wording robustness dataset using the same scene-generation seed. Do not combine its trials with template 0 as independent scene groups.

## Model assets and GPU smoke run

The default model is `Qwen/Qwen2-VL-7B-Instruct`, pinned to the publicly resolved commit below. Only that model family is supported. To use the 2B checkpoint, supply its own model name and immutable revision, and use a new run directory.

```bash
# Prefer this on a CPU session with a persistent cache, before allocating a GPU.
python -m experiments.visual_binding.prefetch --weights
```

Without `--weights`, prefetch downloads only configuration/tokenizer/processor assets. Downloads use the normal Hugging Face cache; choose a persistent `HF_HOME` according to your HPC storage policy. The script does not allocate hardware or submit jobs.

Start with one complete scene group, using a small batch. `--max-groups` limits new work without changing the immutable run configuration. Removing that flag resumes the same run.

```bash
BINDING_REVISION=eed13092ef92e448dd6875b2a00151bd3f7db0ac
python -m experiments.visual_binding.collect \
  --data data/visual_binding/seed20261115 \
  --output runs/visual_binding/qwen2vl7b_seed20261115/collection \
  --revision "$BINDING_REVISION" --prompt-batch 4 --candidate-batch 4 \
  --max-groups 1
```

Inspect the completed group's `behavior.json`, confirm finite scores and plausible predictions, and check GPU memory/runtime before the full run. Shape recognition is itself a prerequisite: poor baseline recognition prevents a binding interpretation. The L40S pilot used 15.72 GiB peak allocated CUDA memory and took about 23 seconds per group after setup in the resumed collection.

## Modal execution

See [MODAL.md](MODAL.md) for the remote baseline, and [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) for design options for a later collection.

## Cloud Bursting execution

Use the course's **Cloud Bursting** Open OnDemand allocation, account `csci_ga_2271-2026fa`. **Do not use Torch.** Open a Jupyter or Code Server terminal within an allocated GPU session and run from the repository root. This workflow requires neither direct SSH nor nested `sbatch` submission. Select the GPU/partition in the portal; this repository does not assume an unverified A100 partition name.

```bash
# Activate the environment containing the requirements first.
# Same defaults as the smoke run above, so it resumes that collection.
bash experiments/visual_binding/run_phase1.sh
```

The launcher performs generation, collection, and patching. It does not start a remote allocation. Variables `BINDING_PYTHON`, `BINDING_DATA`, `BINDING_RUN`, `BINDING_MODEL`, `BINDING_REVISION`, `BINDING_SEED`, `BINDING_PROMPT_BATCH`, `BINDING_CANDIDATE_BATCH`, and `BINDING_DTYPE` override its defaults. When changing seeds, also choose distinct data and run paths. Model name and revision must refer to the same checkpoint.

Release the GPU session when collection and patching finish. Run the CPU analysis separately:

```bash
python -m experiments.visual_binding.analyze \
  --data data/visual_binding/seed20261115 \
  --collection runs/visual_binding/qwen2vl7b_seed20261115/collection \
  --patches runs/visual_binding/qwen2vl7b_seed20261115/patches \
  --output outputs/visual_binding/qwen2vl7b_seed20261115
```

The result is an inspectable `analysis.json` with behavior summaries, uncertainty, trial-level probe predictions, alignment, and intervention summaries. Incomplete input is rejected unless `--allow-partial` is explicitly passed; partial analyses are labeled and list missing groups/pairs.

### Efficiency and recovery

Collection hooks all requested layers in one prompt forward pass. Single-token candidates reuse its final logits; multi-token candidates use bounded teacher-forced batches. Only the needed positions pass through the vocabulary head. Visual-prefix states are stored once per scene because they precede the text questions; final-prompt states are saved for all eight questions. Images are still re-encoded across question/scoring passes; cross-query KV/vision caching is not implemented.

At 448 × 448 there are 1,024 raw patches and 256 merged image tokens. Float32 activation storage is roughly **24 GB uncompressed** for the full 7B dataset, excluding weights and small metadata; NPZ compression depends on the collected values. This is a shape-based estimate, not a measured pretrained run. Keep data, model cache, and checkpoints on persistent storage with sufficient quota.

Each scene group is committed atomically with file hashes; patching checkpoints each receiver/query pair. After preemption or the stated 20-minute low-utilization shutdown, rerun the identical command. Completed shards are checked and skipped; incomplete shards are recomputed. Corrupt completed shards raise an error. A killed process can lose the in-progress group/pair, not previously completed shards. There is no artificial GPU keep-alive.

Use one writer per run directory. Changing Python/package versions, source code, model, processor, layers, seed, precision, or batch configuration requires a new collection directory. This conservative policy prevents silent mixtures; `--max-groups` and `--max-pairs` are only work limits. Analysis records its own source/environment and may be rerun separately.

## Files for review

| File | Responsibility |
| --- | --- |
| `dataset.py` | Rendering, paired transformations, question labels, split constraints, manifest |
| `model.py` | Qwen2-VL adapter, token geometry, hooks, scoring, patching |
| `collect.py` | Bounded prompt batches and group checkpoints |
| `patch.py` | Seeded within-split donor pairing and intervention controls |
| `analyze.py` | Grouped estimates, probe fitting/evaluation, descriptive alignment |
| `common.py` | Atomic writes, hashes, source/environment provenance |
| `tests/` | Data invariants and real tiny-model end-to-end validation |

There is no SAE fitting, natural-image dataset, subspace search, necessity ablation, or learned circuit claim in this phase.
