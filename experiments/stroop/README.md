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


## Phase 2: SAE training

Train three TopK SAEs per site and layer with seeds 0, 1, and 2. Each SAE uses width 4096, k = 32, and 6000 steps with AuxK and resampling from the Q1 arm C recipe.
For phase 2b on Modal, see the [operator guide](MODAL.md).

| SAE | Site | Layer | Training data |
| --- | --- | ---: | --- |
| a6 | Glyph image tokens | 6 | Stroop glyph tokens, an equal number of sampled background tokens when available, and layer 6 shape-scene tokens |
| a12 | Glyph image tokens | 12 | Stroop glyph tokens and an equal number of sampled background tokens when available |
| c21 | Question tokens | 21 | Stroop question tokens and Q1 generic C4 text activations |
| c24 | Question tokens | 24 | Stroop question tokens and newly collected generic C4 text activations |

From the repository root on NYU Burst, submit the independent one-GPU C4 job alongside the Stroop jobs. Stroop collection follows CPU dataset preparation, and CPU shape export follows Stroop collection. Start this version of the collector in a fresh `runs/q2_stroop/sae_collect_v4`. Edits to Stroop Python sources change the collection identity, including changes since the first v4 implementation.

```sh
c4=$(sbatch --parsable experiments/stroop/sae_generic.sbatch)
prep=$(PREP=dataset sbatch --parsable experiments/stroop/sae_prep_cpu.sbatch)
collect=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:"${prep%%;*}" \
    experiments/stroop/sae_collect.sbatch)
shape=$(PREP=shape sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:"${collect%%;*}" \
    experiments/stroop/sae_prep_cpu.sbatch)
```

For two-GPU collection, add `--partition=c24m170-a100-2 --gres=gpu:2` to the collection submission. Both workers launch together. Worker 0 publishes the run records, and the other worker waits up to 15 minutes for both records before validating them. Each GPU processes a disjoint set of groups, and a resumed job can use a different GPU count. `MAX_GROUPS` limits new groups per worker. Submit shape export after a full Stroop collection. GPU batch jobs log utilization and memory every 30 seconds to `gpu_util-<job-id>.csv` by default. Set `UTIL_LOG` to override the path.

For an initial collection job and two retries, use this workflow instead. The retry helper prints one job ID per line. A retry requires the previous and all earlier attempts to have failed, so cancellation of an unused retry cannot cause another attempt after success. The jobs resume from completed shards or training checkpoints as applicable. Put scheduler flags before the script path and attach values as `--option=value` or `-ovalue`. [Slurm dependency reference](https://slurm.schedmd.com/sbatch.html#OPT_dependency)

```sh
c4=$(sbatch --parsable experiments/stroop/sae_generic.sbatch)
prep=$(PREP=dataset sbatch --parsable experiments/stroop/sae_prep_cpu.sbatch)
collection_ids=$(bash experiments/stroop/submit_retry.sh 2 --dependency=afterok:"${prep%%;*}" \
    --kill-on-invalid-dep=yes --partition=c24m170-a100-2 --gres=gpu:2 \
    experiments/stroop/sae_collect.sbatch)
chain=$(printf '%s\n' "$collection_ids" | paste -s -d ':' -)
shape=$(PREP=shape sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterany:"$chain" \
    experiments/stroop/sae_prep_cpu.sbatch)
```

Shape export waits for the retry chain to finish, then runs the collection `check` and proceeds only when every selected group is complete. The independent C4 job reuses verified arrays when they cover all requested layers. It recollects incomplete outputs and publishes a new completion record after writing the arrays. If the C4 job is cancelled, resubmit it and use the new job ID in the training dependency.

The dataset uses seed 20261202 and 448 × 448 images. Collection takes the first four layouts per word and font, for 312 groups, and runs all seven inks (including black) under all four prompts. It saves visual rows from ink template 0, with the same glyph and sampled background cells across variants. It saves text rows from immediately after the vision-end token through the final prompt token. Groups whose zero-based index is divisible by ten are held out for Stroop validation. The shape export matches the count of Stroop visual training rows before holding out 5% of the shape sample for validation. Each C4 mix holds out 5% for validation and uses at most 352,000 C4 training rows.

Submit six two-GPU jobs, each with two SAE and seed pairs. The three visual jobs wait for shape export. The three text jobs below wait for both shape export and the verified C4 job. c21 uses the existing Q1 activations by default. All text tasks require the token array and its sibling `run.json` before training starts.

```sh
for seed in 0 1 2; do
    TASKS="a6:$seed a12:$seed" sbatch --partition=c24m170-a100-2 --gres=gpu:2 \
        --kill-on-invalid-dep=yes --dependency=afterok:"${shape%%;*}" \
        experiments/stroop/sae_train.sbatch
    TASKS="c21:$seed c24:$seed" sbatch --partition=c24m170-a100-2 --gres=gpu:2 \
        --kill-on-invalid-dep=yes --dependency=afterok:"${shape%%;*}:${c4%%;*}" \
        experiments/stroop/sae_train.sbatch
done
```

Multi-GPU training checks completed seeds before launching new work. Set `CONCURRENT` to the GPU count and supply `TASKS` in multiples of that count for jobs with several waves. If one or more seeds have already finished and the remaining tasks fit in a single undersized wave, the job warns and runs them. You can also submit a single pending seed on the default one-GPU partition.

To run one seed each for a12 and c24 at a pilot width, depend on both shape export and verified C4.

```sh
TASKS="a12:0 c24:0" WIDTH=8192 sbatch --partition=c24m170-a100-2 --gres=gpu:2 \
    --kill-on-invalid-dep=yes --dependency=afterok:"${shape%%;*}:${c4%%;*}" \
    experiments/stroop/sae_train.sbatch
```

Each job checks that both visual and text collections contain every selected group before training. Set `DATA` or `PER_WORD_FONT` if collection used a different dataset directory or layout count. Completed seeds are reused only when their settings, collection run and shard count, and extra-token file hashes match. Text SAE jobs also check the saved `MAX_EXTRA` cap. Training metrics include separate task and extra-token evaluations for runs that use extra training tokens.

- `runs/q2_stroop/sae_collect_v4/visual` and `runs/q2_stroop/sae_collect_v4/text` contain run metadata and completed group shards with float16 residuals and token metadata. `shape_L6.npy` contains the matched shape sample, and `shape_L6.json` records its provenance and hash.
- `runs/q2_stroop/generic_v4` contains the verified layer 21 and layer 24 C4 activations. Set `GENERIC_OUT` consistently for the C4 job and c24 training to use a different directory.
- `runs/q2_stroop/sae` contains each checkpoint and its metrics in `<name>_s<seed>/`, a log per seed, and the combined `sae_summary.json` and `sae_summary.md` reports. Each seed must have a Stroop validation FVU of at most 0.05 for visual SAEs or 0.01 for text SAEs and a training-mix dead fraction below 10%. An SAE passes when all three seeds pass. The summary also reports FVU for glyph and background rows or for final and non-final prompt rows, plus held-out shape or C4 FVU when available.

The shape-scene collection has layers 6, 13, and 27, so a12 uses only Stroop image tokens. Q1 retained generic C4 activations at layers 12 and 21. The dedicated C4 job collects layers 21 and 24 together using the same text, 400,000-token budget, and seed 20261130. Training defaults to the Q1 layer 21 file. Set `GENERIC_L21` to use the new layer 21 file.

## Phase 2: SAE codes and readout

How do sparse ink representations respond when the printed word conflicts with the ink? After training all twelve SAEs, submit the following job from the repository root. It uses the phase 1 dataset at `data/stroop/seed20261202` and checkpoints at `runs/q2_stroop/sae/<name>_s<seed>/sae.pt`. Override these paths with `DATA` and `SAE_ROOT`. Set `OUT` to change the default output directory `runs/q2_stroop/sae_codes`.

```sh
sbatch experiments/stroop/sae_codes.sbatch
```

1. **Capture.** For all six inks and both ink prompts on dev, test_iid and test_font, each completed group shard contains float32 residuals and SAE codes. Site a pools the 256 residuals and the individually encoded tokens using glyph coverage. It checks exact agreement of image states across prompts and retains float16 image tokens for dev-neutral groups. Site c retains the final token separately for each prompt. The run config records the dataset, SAE hashes and model revision. Set `MAX_GROUPS=N` to capture up to N new groups. Submitting again without the limit resumes capture and runs both analyses.
2. **Prepare.** All 48 manifest dev-neutral groups contribute to the latent rankings and uncentered PCA. Site a re-encodes the saved float16 tokens in float32 and measures edit energy across all token positions. Site c uses the captured final-token codes. In `prepared/prepared.npz`, index `rank_{site}_s{seed}` and `pca_{site}` by the ordered ink pair in `prepared/prepared.json`. Take the first k indices or basis columns. For `random_{site}`, select a draw and its first k columns. The JSON reports the fraction of summed individual latent energies or raw edit energy captured at k = 1, 4, 16 and 64.
3. **Readout.** Open `readout/readout.md` for dev selectivity, test conflict and dev word-by-ink interactions. For each ink, the primary metric subtracts the mean of the other five ink renderings within each group. It measures the change in this contrast from neutral as a fraction of the neutral contrast. The SAE uses preferred-ink latents and the raw readout uses residual projections onto dev-neutral ink directions. Shared shifts across inks cancel in both. A flag means the paired 95% group-bootstrap interval for SAE minus raw excludes zero. The report also includes the historical level metric.

   The glyph-size check summarizes font size and glyph-token coverage in each test split and cohort. Pass `--data` to readout to use manifest font sizes and saved mask PNGs after checking the dataset ID and any recorded group split. Without `--data`, readout reconstructs layouts and masks using the dataset seed, with `--seed` as the fallback (default `20261202`). The reconstruction fallback allows a 1% coverage tolerance for rendering differences, while saved-mask coverage is checked against capture metadata at 1e-6 relative and absolute tolerance. The size-matched readout restricts color groups to the neutral font-size range and reports the retained counts by ink. With six congruent groups per ink before matching, any exclusion makes the congruent aggregate undefined. Glyph size may also scale the ink contrast itself, and restricting the font-size range only partly addresses that possibility.

   The absorption test compares each eligible latent's dev word-by-ink interaction eta with 1,000 whole-group word-label permutations and applies Benjamini–Hochberg FDR control at 0.05. Latents must fire on at least 1% of dev color observations to be eligible. The JSON includes observed and null medians, flagged peak cells and neutral activations, the historical threshold count, and bootstrap diagnostics. Undefined quantities are null.

To rerun either analysis independently from a completed capture:

```sh
OUT=runs/q2_stroop/sae_codes
python -m experiments.stroop.sae_codes prepare --codes "$OUT" --sae-root runs/q2_stroop/sae --output "$OUT/prepared" --device cuda
python -m experiments.stroop.sae_codes readout --codes "$OUT" --output "$OUT/readout" --n-boot 1000
```

## Phase 2: SAE edit writes

How much of the raw ink edit survives SAE decoding, and how many dev-ranked latents carry its behavioral effect? After the codes job has prepared the dev bases, submit the transfer job from the repository root.

```sh
sbatch experiments/stroop/sae_transfer.sbatch
```

The job reuses phase 1 test pairs, prompts and exclusions. It writes the donor state or adds the difference between the two SAE reconstructions at every image position (a6, a12) or the final prompt position (c21, c24). On neutral ink questions it also tests budgets of 1, 4, 16 and 64 with the dev-ranked SAE latents, dev PCA and three random subspaces. Norm matching uses the Frobenius norm across all written positions. A zero edit stays zero and each such norm-matching attempt increments the row's `zero_norm` count.

`requested_norm` is the Frobenius norm of the requested float32 edit; norm matching uses it. `norm` is a diagnostic computed offline from the clean-capture receiver state: the norm of the change the write makes to that state after casting to the model's residual dtype. Each write uses its own batch's clean margin as the baseline. `clean_chunk_diff` records the largest absolute difference from the first batch's clean margin across equal-sized chunks. The run raises an error if that difference exceeds 0.001.

`DATA`, `SAE_ROOT`, `CODES`, `PREPARED` and `OUT` override the job paths. Set `MAX_GROUPS` to limit new groups per submission. Resubmitting with the same configuration resumes verified shards. The default output is `runs/q2_stroop/sae_transfer`.

`summary.md` reports decoded fidelity on both questions, budget fractions and token geometry. The fraction divides the median group effect by the median raw group effect. Paired intervals omit bootstrap draws with zero raw median. An SAE budget carries the edit on a split and site when all three seed fractions reach 0.80 on neutral ink pairs pooled across templates. `summary.json` includes template-specific cells, defined bootstrap counts and geometry sample sizes. Inspect `groups/<group_id>/rows.json` for individual margins, write norms, geometry scopes and exclusions.

```sh
python -m experiments.stroop.sae_transfer summarize --runs runs/q2_stroop/sae_transfer
```

Set `BUDGET_PAIRS=all` to apply budget writes to every ink pair type and compare their fractions with pooled conflict pairs. To limit the follow-up, select `TOP_K=1,4`, `QUESTIONS=ink`, and `SPLITS=test_iid`. Choose a separate `OUT` directory when changing run settings.

### Dev-neutral splice recovery

Replace all image-token states (site a) or the final prompt state (site c) with their SAE reconstructions. Recovery measures the fraction of the mean-replacement loss increase recovered on the six-way ink question. Replaying the captured clean states through the same replacement path provides the reference for acceptance. The report gives both clean-reference and replay-reference recovery with paired group-bootstrap intervals. All inks and templates contribute, including incorrect clean predictions. Site c uses a separate mean vector per template. Both sites report pooled and template-specific results.

Site a uses a separate mean vector for each image-token position, averaged across prompts. Its secondary baseline broadcasts one vector averaged over all prompts and image tokens. The report shows both recoveries and their intervals. Acceptance uses the per-position baseline. The per-ink table pools templates within each ink.

```sh
python -m experiments.stroop.sae_splice run --data "$DATA" --sae-root "$SAE_ROOT" --output "$OUT" --revision "$MODEL_REVISION"
python -m experiments.stroop.sae_splice summarize --runs "$OUT"
python -m experiments.stroop.sae_summary --sae-root "$SAE_ROOT" --collect-root "$COLLECT" --output "$SAE_ROOT" --splice "$OUT/splice_summary.json"
```

Submit splice on `c12m85-a100-1` with one GPU. Concurrent name subsets would overwrite the top-level `run.json` that summarization reads. For a smoke test, set `NAMES=a12,c24 SEEDS=0 MAX_GROUPS=1` when submitting `experiments/stroop/sae_splice.sbatch`. Runs with `MAX_GROUPS=1` only check that the pipeline runs. Use full dev-neutral runs with `MAX_GROUPS` unset for pilot decisions about width or steps. The job defaults to `OUT=$SAE_ROOT/splice`. For a complete run, leave `MAX_GROUPS` unset and set `COLLECT` to also produce the training acceptance report. Splice acceptance requires pooled replay-reference recovery of at least 0.90, an absolute replay-to-clean shift of at most 10% of the mean-minus-replay loss gap, and a training dead fraction below 0.10. A mean-minus-replay gap below 0.1 is uninformative. Omitting `--splice` preserves FVU acceptance.
