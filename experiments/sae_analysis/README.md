# TopK SAE training on visual-binding activations

Train a TopK sparse autoencoder on the image-token residual activations from
one decoder layer. The default split selection uses training groups for fitting
and validation groups for evaluation. A group is usable when all six scene
archives are present, even if training selects a subset of variants.

From the repository root, run a CPU smoke test with synthetic data.

```powershell
& "C:\Users\MAO\AppData\Local\Programs\Python\Python310\python.exe" -m experiments.sae_analysis.train --standin --layer 6 --width 128 --k 8 --steps 800 --batch-size 1024 --lr 1e-3 --device cpu --output "<output>"
```

For collected data, point the CLI at the dataset and collection directories.
The real collection has 256 image tokens per scene and 3584 dimensions per
token. Layers 6, 13, and 27 are available in the collection layout.

```powershell
& "C:\Users\MAO\AppData\Local\Programs\Python\Python310\python.exe" -m experiments.sae_analysis.train --collection "<run>/collection" --data "<run>/data" --layer 6 --output "<output>"
```

- `sae.pt` contains the model, scale, and run configuration.
- `config.json` records the arguments, seeds, dataset and token provenance,
  software versions, and Git metadata when available.
- `metrics.json` records the training history and final train and validation
  metrics. Final reconstruction metrics use raw activation units.

`train.main` raises `FileExistsError` for a non-empty output directory unless
`--overwrite` is enabled. With `--overwrite`, the CLI replaces the three run
files and reuses any existing stand-in under the output directory.

The synthetic stand-in checks the pipeline. It has no layer structure, repeats
the same activations at all three layer keys, and supports no claims about
Qwen2-VL. The stand-in and training seeds both default to 0.

For the Stroop SAE retrain, use `--lr-warmup` for linear warmup in steps and
`--lr-decay-frac` for linear decay to zero over the final fraction of training.
`--balance-sources` draws equally from task rows and extra training tokens, apart
from batch remainders, and weights both reconstruction and AuxK errors by inverse
source variance. `--eval-every` records task and available extra validation FVU at
the requested interval and at the final step. In the Phase 2b Slurm jobs, set
`PER_WORD_FONT=10`, `LR_WARMUP=300`, `LR_DECAY_FRAC=0.3`, and `EVAL_EVERY=500`.
Use `BALANCE=1` for text SAEs and set `WIDTH` to the pilot-selected width
(4096, 16384, or 28672). Set `SUMMARY=0` to skip the final summary for pilot roots.

## Checkpoints, resume and timing

Use `--checkpoint-every INT` for periodic saves, `--max-minutes FLOAT` for a per-session training budget, or `--stop-at-step INT` to stop at a specific step.
`--resume` continues from `<output>/train_state.pt` and rejects changes to the training configuration or training activations. The state file is deleted after completion.
Each history entry includes `elapsed_s` and `tokens_per_s`. The completed run's `metrics.json` reports per-session seconds, throughput, and peak allocated CUDA memory.
The history field `lr` stores the schedule multiplier applied to the configured learning rate.
Bit-identical resume is guaranteed only on CPU. CUDA kernels such as `scatter_` and `topk` may be nondeterministic.

```powershell
& "C:\Users\MAO\AppData\Local\Programs\Python\Python310\python.exe" -m experiments.sae_analysis.train --collection "<run>/collection" --data "<run>/data" --layer 6 --output "<output>" --max-minutes 15 --checkpoint-every 500
& "C:\Users\MAO\AppData\Local\Programs\Python\Python310\python.exe" -m experiments.sae_analysis.train --collection "<run>/collection" --data "<run>/data" --layer 6 --output "<output>" --max-minutes 15 --checkpoint-every 500 --resume
```

## Paired-change geometry

Measure how much an SAE reconstruction changes when a scene is recolored or
swapped, and how much of the activation change appears in the reconstruction
error. The evaluation compares the trained SAE with a randomly initialized SAE
that shares its shape, scale, and decoder bias, and with a PCA reconstruction.
PCA is fitted on training tokens by default, with rank equal to the checkpoint's
TopK setting. Evaluation defaults to validation, IID test, and composition test
groups.

```powershell
& "C:\Users\MAO\AppData\Local\Programs\Python\Python310\python.exe" -m experiments.sae_analysis.geometry --checkpoint "<sae output>/sae.pt" --collection "<run>/collection" --data "<run>/data" --layer 6 --output "<geometry output>"
```

- `rows.csv` contains one row per group and metric. Token metrics compare each
  variant with its base within the union of object-covered tokens and in the
  shared background. The reconstruction, error, and cross fractions sum to 1
  wherever the raw change is large enough to define them. Pooled metrics compare
  recolor reuse and color-swap opposition in raw activations, reconstructions,
  errors, and codes, using each scene's own coverage.
- `geometry.json` records run and PCA fit provenance, medians, means, 95%
  group-bootstrap intervals for the means, and the maximum absolute residual
  of the normalized energy identity. It also reports cross-group recolor cosine
  medians, pair counts, and color-key counts. Recolor pairs can share groups and
  are statistically dependent. Undefined values are stored as JSON `null` and
  CSV `nan`.

The CLI prints one line per method with median target-recolor capture and
reconstruction cosine on object tokens, plus median recolor reuse cosine in raw
activations and reconstructions. A non-empty output directory requires
`--overwrite`.

## Qwen2-VL pilot on Cloud Bursting

Run `bash experiments/sae_analysis/run_qwen_pilot.sh` from the repository root inside
an allocated Cloud Bursting GPU session, after activating the environment from
`experiments/visual_binding/requirements.txt`. It creates the paired-scene data,
collects activations, trains three block-6 TopK SAEs (seeds 0, 1, 2), and runs
paired-change geometry on validation only; IID and composition test splits stay
reserved. Rerunning resumes collection up to `PILOT_MAX_GROUPS` groups total and
training from the last checkpoint, saved every `PILOT_CHECKPOINT_EVERY` steps or
when the `PILOT_MAX_MINUTES` budget is hit. A seed killed before its first
checkpoint restarts at step 0. The first `PILOT_MAX_GROUPS` groups in manifest
order are collected; because splits are shuffled, pilot train and validation
group counts vary, and training records the group IDs it used. Training fails
if no validation group was collected. Override paths and settings with `PILOT_*`
variables, especially `PILOT_DATA`, `PILOT_COLLECTION`, `PILOT_RUN`,
`PILOT_MAX_GROUPS`, and the SAE configuration.
The teammate reports about 23 seconds per scene group on an L40S with 15.7 GiB
peak memory (`experiments/visual_binding/VERIFICATION.md`). This script was
tested locally only with `PILOT_SKIP_COLLECT=1` on synthetic stand-in data.

## Overnight batch job

The Slurm job completes collection to 200 groups, then trains and evaluates layers 6, 13, and 27 on validation only.
Submit from the repository root with `sbatch experiments/sae_analysis/overnight_qwen.sbatch`.
Check progress with `squeue -u $USER` and stop it with `scancel <jobid>`.
Slurm writes `sae-overnight-<jobid>.out` in the submit directory.
Resubmitting resumes collection and training; results go to the new `qwen2vl7b_seed20261115_g200_full` run directory.
Only the validation split is evaluated; IID and composition test splits remain reserved.
This job was tested locally by simulating Slurm with a stand-in; it has not had a real cluster run yet.
