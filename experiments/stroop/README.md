# Q2 Stroop stimuli

The generator creates groups of lowercase text images for the [Q2 Stroop study](../../docs/experiments/2026-12-02-q2-stroop.md). Each group shares a glyph mask and a light background across six colored ink variants and one near-black variant.

From the repository root, run the following command.

```sh
python -m experiments.stroop.dataset --output path/to/stimuli
```

The default run creates 240 groups across `dev`, `test_iid`, and `test_font` at 448 × 448 pixels with seed `20261202`. Use `--seed` and `--size` to change those settings. The size must be at least 224 pixels and divisible by 28. Use `--splits` with comma-separated split names to select splits, including the optional `sae_train` split. Use `--font-dir` to supply a directory containing all nine required TrueType files. By default the generator uses the files bundled with matplotlib.

The output folder contains these files.

- `masks/{group_id}.png` stores the grayscale glyph mask shared by all variants in a group.
- `images/{group_id}_{variant}.png` stores the RGB stimulus for each ink.
- `contact_sheet.png` shows all seven variants for the first group of each word type in each requested split.
- `manifest.json` records the dataset and its provenance.

The manifest's `config` records the schema, seed, image size, split definitions, palette, layout settings, font and generator hashes, matplotlib version, question templates, and answer candidates. Each entry in `groups` records the word and drawn text, font and position, mask path and hash, actual ink bounding box, and variant paths, hashes, colors, conditions, and answers. `balance_counts` tallies groups by split, word type, and font. `dataset_id` is the SHA-256 digest of the manifest payload.

`target_width_fraction` is the nominal target used to fit the font bounding box. `ink_bbox` measures the extent of the rendered glyph mask. Dividing its width by the image width gives the measured ink width fraction, which can fall slightly below the nominal range of 0.35–0.65 and reaches about 0.32 at the default seed.

Rerunning with the same configuration verifies and returns the existing dataset. Use a new output directory when changing the configuration.

## Phase 0 behavior

From the repository root, score the ink and word questions with Qwen2-VL-7B-Instruct, then summarize the completed groups.

```sh
python -m experiments.stroop.behavior score --data data/stroop/seed20261202 --output runs/q2_stroop/behavior --revision eed13092ef92e448dd6875b2a00151bd3f7db0ac
python -m experiments.stroop.behavior summarize --scores runs/q2_stroop/behavior
```

Scoring defaults to `--splits dev,test_iid,test_font`, `--templates 0,1`, and CUDA with bfloat16. Each prompt scores candidates in lowercase and capitalized form by summed token log-probability, then merges each pair with log-sum-exp. In the first full run, lowercase candidates received only 3–13% of next-token probability because the model often answered with a capitalized word; merging forms reduces this casing effect. `candidate_mass` records total probability assigned to all candidate forms, and normalized measures divide merged candidate probability by total mass over canonical candidates. Use `--max-groups N` to limit the number of newly scored groups. A rerun with the same configuration skips completed shards. Use a new output directory for a different configuration.

- `run.json` records the dataset ID, scoring configuration, model and processor provenance, and source hashes.
- `groups/<group_id>/rows.json` contains prompt metadata, answers, merged canonical candidate log-probabilities, per-surface log-probabilities and token counts, `candidate_mass`, predictions, and correctness. The shard's `complete.json` verifies its contents.
- `summary.json` defaults to the score directory. Use `--output` to change the path. The summary uses completed shards and records the row count, bootstrap sample count (`--n-boot`, default 1000), and bootstrap seed (`--seed`, default 20261202).

The summary reports the following fields.

- `accuracy` gives row and group counts, accuracy, mean correct-answer raw log-probability, mean normalized correct-answer probability, and mean candidate mass by split, question, and condition. `per_ink` breaks ink-question accuracy down by split, condition, and ink color.
- `stroop_errors` reports errors on incongruent ink prompts, how many and what fraction of errors name the printed word, and the mean printed-word minus correct-ink log-probability.
- `interference` compares candidate-normalized correct-ink log-probability on incongruent stimuli against neutral stimuli matched by split, font, ink, and template. It reports the estimate, 95% group bootstrap interval, group counts, and rows without a reference. The separate top-level `interference_raw` field retains the same estimate using raw canonical log-probabilities.
- `reverse_effect` reports the within-group incongruent minus congruent difference in candidate-normalized correct-word log-probability, with a 95% group bootstrap interval. The separate top-level `reverse_effect_raw` field retains the raw estimate.
- `gate` reports letter-string ink accuracy and black-ink word accuracy in `test_iid`. Both must reach 90% to pass. Undefined values are stored as `null`.

On NYU Burst, submit from the repository root. The job generates the default dataset if its manifest is missing, scores it, and writes the summary.

```sh
sbatch experiments/stroop/behavior.sbatch
```

For a smoke run, submit with `MAX_GROUPS=4 sbatch experiments/stroop/behavior.sbatch`. The smoke summary covers the completed groups available at that point. Submit again without `MAX_GROUPS` to finish the same scoring run.

## Phase 1: capture and geometry

From the repository root, capture residual-stream states with Qwen2-VL-7B-Instruct on a GPU, then run the encoding analysis on CPU.

```sh
python -m experiments.stroop.capture --data data/stroop/seed20261202 --output runs/q2_stroop/acts --revision eed13092ef92e448dd6875b2a00151bd3f7db0ac
python -m experiments.stroop.geometry --acts runs/q2_stroop/acts --output runs/q2_stroop/geometry
```

Capture defaults to `dev,test_iid,test_font` and decoder block outputs at layers `0,3,6,9,12,15,18,21,24,27`. Use `--splits` and `--capture-layers` to select a subset. Each group is captured in all six colored inks under both ink prompts and both word prompts. Site `a` pools visual tokens using glyph mask coverage. Site `b` is the ` color` token in each ink prompt, and site `c` is the final token of each prompt. Capture compares site `a` across prompts before saving its ink template 0 value.

- `run.json` records the dataset ID, capture configuration, prompts, model and processor provenance, and source hashes.
- `groups/<group_id>/acts.npz` contains float32 arrays of shape `[6, D]` in `red, blue, green, yellow, purple, orange` order. The array keys are `a_L{layer}`, `b_ink_t{template}_L{layer}`, and `c_{question}_t{template}_L{layer}`. Float32 preserves small ink changes in large residual values. Capture rejects non-finite activations before writing the shard.
- `groups/<group_id>/meta.json` records group metadata, glyph coverage and token counts, prompt positions, and the maximum absolute site `a` difference. `complete.json` verifies the shard files. A compatible rerun skips completed groups. `--max-groups N` limits newly captured groups.

Geometry reads completed shards and requires neutral and letters groups from `dev` and neutral reference groups from `test_iid`. `directions.npz` contains float32 vectors of shape `[D]`, keyed by `{site}_L{layer}_{from_ink}_{to_ink}` for the neutral dev estimate and `letters_{site}_L{layer}_{from_ink}_{to_ink}` for the letters dev estimate. `directions.json` records the axis labels, dev group counts, and capture run and dataset IDs.

`geometry_summary.json` reports completed group counts by split and pair type in `group_counts`. Each color-word group contributes once to each of the three conflict pair types. `dev_group_counts` gives the dev counts by word type (color, neutral, and letters). The summary reports test group-level cosine and relative error against the dev neutral predictions at every site and layer. The differences use `test_iid` neutral as the reference and bootstrap the two sets of groups independently. Site `a` is the preregistered encoding site. Its spectrum block reports the mean-change energy fraction and the leading centered energy fractions across observed ordered pairs. The summary also records agreement between the two dev estimates and the maximum site `a` prompt difference across completed shards. Bootstrap defaults are `--n-boot 1000` and `--seed 20261202`.

On NYU Burst, run `sbatch experiments/stroop/capture.sbatch` from the repository root. The job generates the default dataset if needed, captures activations, and runs geometry. Set `DATA`, `OUT`, or `GEO` to override the paths. For a capture-only smoke run, submit with `MAX_GROUPS=4 sbatch experiments/stroop/capture.sbatch`. Submit again without `MAX_GROUPS` to resume capture and run geometry.

## Phase 1: transfer

The transfer test measures how much an ink-change direction shifts the model's ink margin compared with a real recolor of the same text. It tests writes at the visual tokens (site `a`), the ink task-word token (site `b`), and the final prompt token (site `c`). Run capture and geometry first on the same dataset. Both modes require `--acts` (the sbatch passes `ACTS`). Transfer checks that the acts run ID matches the directions and that the model ID, revision, dtype, and processor match the capture run, before any forward pass.

On NYU Burst, submit the dev sweep from the repository root.

```sh
MODE=sweep sbatch experiments/stroop/transfer.sbatch
```

The sweep samples 12 neutral and 12 color-word dev groups. Each neutral group's direction leaves out its own activation change. It measures the ink question with baseline, self, and aligned conditions, plus exchanged-location writes at site `a`. All sites default to layers `0,3,6,9,12,15,18,21,24,27`. Use `layer_ranking` in the sweep summary to inspect the pooled neutral transfer ratios and control intervals, then choose up to three layers per site. The layer numbers below are examples.

```sh
MODE=test LAYERS_A=3,6 LAYERS_B=9 LAYERS_C=12,15 sbatch experiments/stroop/transfer.sbatch
```

The test run covers `test_iid` and `test_font`. It adds cached, oracle, reversed, and five norm-matched random writes to the ink question. The word question is scored at sites `a` and `c` for neutral and color-word groups. It omits random draws to save compute. The word margin subtracts the log-probability of the ink recorded in `word_competitor` from that of the printed word, using the target ink unless it matches the printed word, in which case it uses the source ink. Self writes must reproduce the in-batch baseline margin exactly. Cached writes report the absolute shift as a numerical floor. A neutral or letter-string pair is flagged for exclusion under a template if either clean image predicts the wrong ink. The same flag applies to the corresponding word-question rows.

The Slurm job runs `python -m experiments.stroop.transfer run` and then writes `summary.json` with the `summarize` subcommand. Set `DATA`, `GEO`, `ACTS`, or `OUT` to override paths. The default output is `runs/q2_stroop/transfer_${MODE}`. Use `MAX_GROUPS=N` to limit newly processed groups. A compatible rerun skips completed shards. The run command's `--pair-seed` controls pair selection, sweep group selection, and random directions. Its `--seed` controls the model seed.

- `run.json` records the selected groups, layers, seeds, model, data and activation provenance, and SHA-256 hashes for both direction files. Sweep runs also record the activation run ID used for leave-one-out directions. A change to either direction file requires a new output directory. Each completed `groups/<group_id>/rows.json` stores the clean margins, the natural shift, each write's shift against its batched baseline, identity diagnostics, direction norm, and exclusion flag.
- `summary.json` counts excluded rows and summarizes the retained rows by split, question, template (including pooled), site, layer, and pair type. It averages rows within each group and reports medians and 95% group bootstrap intervals. It also reports aligned and oracle ratios to the natural median, the neutral ink transfer decision on test, and the conflict-minus-neutral natural and aligned contrasts. Undefined ratios are stored as `null`.

To resummarize completed shards, pass the run directory. The default is 1000 bootstrap draws with seed `20261202`, adjustable via `--n-boot` and `--seed`.

```sh
python -m experiments.stroop.transfer summarize --runs runs/q2_stroop/transfer_test
```
