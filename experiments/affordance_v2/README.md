# Q4-v2 P0-Lite

Can a vision-language model use both arm length and button distance when either single cue can give the wrong answer? The two conflict conditions reverse which cue is misleading. The numeric and visual controls probe arithmetic and individual measurements on the same geometries.

The protocol is [the December 20 design](../../docs/experiments/2026-12-20-q4-v2-p0-litmus.md). Official 60-group Burst results (`NO-GO`, Slurm smoke `85973`, full `85981`) are archived under [`results/2026-12-20-p0-litmus/`](results/2026-12-20-p0-litmus/) and analyzed in [the December 20 results report](../../docs/results/2026-12-20-q4-v2-p0-litmus.md). All inputs are generated locally. No legacy datasets, model results or experiment modules are loaded.

## Run from the repository root

Use Python 3.10+, NumPy, Pillow with scalable default fonts (10.1+), SciPy and Matplotlib. Scoring uses PyTorch, torchvision and Transformers 4.57.1 with native model classes. Tests also use pytest and scikit-learn. The tests run offline without pretrained weights.

```bash
pkg=experiments/affordance_v2
python -m pytest -q "$pkg/tests"
sbatch "$pkg/p0_litmus.sbatch" MAX_GROUPS=4
sbatch "$pkg/p0_litmus.sbatch"
```

With Slurm's `--export=NIL`, pass overrides as arguments after the script name. The default model list is `qwen2 qwen25 qwen3`. To include the optional model, pass `'MODELS=qwen2 qwen25 qwen3 idefics3'`. The script uses the Burst environment under `/scratch/$USER/venv-sae` and Hugging Face cache under `/scratch/$USER/hf_cache`. Set `VENV`, `PY` or `HF_HOME` as needed. Verify model availability before budgeting time for a cold cache.

The same steps can be run separately. This example uses a dedicated four-group directory.

```bash
pkg=experiments/affordance_v2
data="$pkg/data/p0_seed20261222_smoke_4"
out="$pkg/runs/p0_smoke_4"
archive="$pkg/results/p0_smoke_4"
python -m experiments.affordance_v2.stimuli generate --output "$data" --max-groups 4
for model in qwen2 qwen25 qwen3
do
    python -m experiments.affordance_v2.litmus run --model "$model" --data "$data" --output "$out" --batch-size 16
done
python -m experiments.affordance_v2.litmus summarize --output "$out" --export "$archive"
python -m experiments.affordance_v2.plot_litmus --summary "$archive/summary.json" --output "$archive"
(cd "$archive" && sha256sum -c SHA256SUMS && sha256sum -c fig1_p0_litmus.sha256)
```

## Audit a run

- Open `contact_sheet.png` and inspect `manifest.json` for the group seed, geometry, image checksums, diagnostic labels, numeric prompts and hybrid donor pairs. The single arm has a 52 px sleeve. Each dual arm has a 32 px sleeve so the shortest 48 px arm still exposes the shaft and 4 px cap. Across conditions, poses and colors stay fixed within each group.
- Each model has a `run.json` with its revision, runtime, candidate token IDs, planned trial digest and group inventory. All four 40-character revisions in `litmus.py` were checked through the [Hugging Face model API](https://huggingface.co/docs/hub/api). The native chat templates and processors use those same revisions. Idefics3 image splitting is disabled.
- Each group has 41 trials with both option orders, totaling 76 image and 6 text-only evaluations. The 4,920 evaluations per full model exclude the eight reference replay evaluations. The replay compares both answer log probabilities in both orders for every reference template, with absolute tolerance 0.001. The report is in `determinism.json`.
- Run the same command to resume. A verified `groups/<group_id>/complete.json` authenticates the bytes of its `result.json`. Groups missing a marker are recomputed. A checksum, configuration or trial mismatch stops the run. Summarization also checks the complete inventory and replay.
- The export includes the manifest, contact sheet, `summary.json`, `go_nogo_verdict.json`, `headline_metrics.csv`, `per_trial.json.gz` and SHA-256 receipts. Join trials to the manifest on group ID and variant. The figure command adds both formats and their receipts. The raw PNGs and resumable shards stay in the data and run directories.

## Scoring and inference

1. Each candidate collects the unique single-token IDs of its original, lowercase and uppercase spellings, with and without a leading space. Sum probability mass after full-vocabulary normalization. Average Yes-minus-No or A-minus-B log odds across both orders. A tie selects Yes or A. Negate the average for negative prompts to obtain semantic evidence for reachability or for A being reachable. A correct-answer margin also changes sign when the truth is No or B.
2. Single-arm accuracy and Mann–Whitney AUC pool the 20 order-averaged trials per group, with half credit for tied AUC scores. The four single-arm wordings are defined in `litmus.py`. Each slope averages semantic evidence across wordings and divides the long-minus-short or inward-minus-outward contrast by two. This gives log odds per 16 px. Subtract arm from distance within each group.
3. Each dual condition averages the two prompt accuracies. Gate 1 tests the two conflict accuracies separately. Its polarity checks use each wording across the three dual images. Conflict-only polarity results are also reported. The conflict minimum is the smaller condition mean within each resample. Polarity consistency measures agreement after accounting for negation.
4. Hybrid predictions average semantic evidence from `pos_A` and `neg_A` for each endpoint. Endpoint accuracy covers all four images, with a second estimate restricted to qualifying pairs. A successful flip needs strictly positive inward and strictly negative outward evidence for the qualifying donor.
5. All models and metrics share the same 1,000 group draws at seed 20261222. Section 4 gates use the unrounded lower 2.5th percentile. Two-sided 95% Student intervals use group means for linear statistics and delete-one-group jackknife standard errors for nonlinear statistics. The minimum is nonsmooth near a tie. Treat its Student interval as an approximation. Single-class smoke draws have undefined balanced accuracy and AUC. The CSV reports the valid count for each metric. Undefined intervals use null bounds in JSON.
6. The study verdict is `SMOKE` for a different seed or group count. At 60 groups with the design seed, either gate passing in any evaluated model yields `GO`. A negative verdict requires the three named Qwen generations. A negative subset yields `INCOMPLETE`. Per-model checks remain available for every scope.
