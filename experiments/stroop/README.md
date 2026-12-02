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
