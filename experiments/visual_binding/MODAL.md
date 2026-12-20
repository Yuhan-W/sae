# Modal execution for the visual binding baseline

The Modal adapter runs the existing baseline end to end. [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) discusses candidate designs for formal collection. In this adapter, collection still uses the six existing conditions and the three default LLM layers, and patching uses whole residuals.

Run these commands from the repository root with the authorized Modal profile. The SDK version checked locally was 1.6.4. The commands below submit remote work. The GPU functions request one L40S with 2 physical CPU cores, 32 GiB RAM and a 20-minute function timeout. The remote baseline was exercised on L40S. See [the Modal smoke test record](VERIFICATION.md#modal-baseline-smoke-test) for timings and the historical identity-control discrepancy, and the [follow-up](VERIFICATION.md#cross-scene-recolor-transfer-2026-11-19) for the corrected control. The image pins PyTorch and torchvision CUDA 12.8 wheels and the principal analysis dependencies.

```bash
# One-time CPU work per model revision.
.venv/bin/modal run experiments/visual_binding/modal_app.py::prefetch

# CPU scene generation and one-group GPU smoke test.
.venv/bin/modal run experiments/visual_binding/modal_app.py::prepare --run-name my-baseline-smoke
.venv/bin/modal run experiments/visual_binding/modal_app.py::collect_gpu --run-name my-baseline-smoke

# Analyze this deliberately incomplete collection on remote CPU.
.venv/bin/modal run experiments/visual_binding/modal_app.py::analyze_cpu \
  --run-name my-baseline-smoke --allow-partial
```

GPU runs print and retain a small JSON report with model load/setup time, elapsed work time, and peak CUDA allocated and reserved memory. Read the group-completion lines alongside the report to count newly collected groups. The work time includes checkpoint I/O. These numbers describe the baseline and exclude cloud queue and image build time.

To exercise the complete baseline after the smoke test, repeat collection with `--max-groups 5` until the 20 groups are complete. This flag counts **new** groups. Patching requires a complete baseline collection so the donor plan has all its source groups. Choose `--per-split` once for each run name, and rerun with the same value for subsequent calls. The `--max-pairs` flag counts **new** pairs.

```bash
.venv/bin/modal run experiments/visual_binding/modal_app.py::patch_gpu \
  --run-name my-baseline-smoke --per-split 1 --max-pairs 1
.venv/bin/modal run experiments/visual_binding/modal_app.py::analyze_cpu \
  --run-name my-baseline-smoke --include-patches --allow-partial
```

Drop `--allow-partial` for final analysis after all selected patch pairs are complete. Analysis without `--include-patches` can run after collection alone. Use `modal run --detach ...` if the task should survive the CLI connection.

The adapter creates two Modal Volume v2 volumes on first use. `sae-visual-binding-models` contains the HF cache and is mounted read-only for GPU stages, which load weights offline. `sae-visual-binding-runs` contains the generated data, activations, patches, reports and analysis under a named run directory. The CLI receives logs and completion summaries. Analysis reads the raw data in place. To list cloud artifacts without transferring them, use:

```bash
.venv/bin/modal volume ls sae-visual-binding-runs /baseline-smoke
```

Collection commits after each complete scene group and patching after each complete pair. A resumed run verifies checkpoint hashes and original run configuration. Use one active writer for a given run name, and wait for a writer to finish before launching the reader. A changed capture implementation or incompatible run configuration requires a new run name. The CPU analysis wrapper flags partial results and places them in a separate output directory.

References: [Modal function entry points](https://modal.com/docs/guide/apps), [Modal Volume persistence](https://modal.com/docs/guide/volumes), and [Modal GPU resources](https://modal.com/docs/guide/gpu).

## Inspect the archived pilot

The archived run is named `baseline-smoke`. The source check on collection and patch resume requires a fresh run name when using changed code. The following CPU entry points read the archived data in place:

```bash
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/geometry/paired_geometry.py
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/binding/text_recolor_readout.py::readout
```

The archived transfer metrics are in `baseline-smoke/recolor-transfer-v1/summary.json` on the runs Volume. The full `recolor_transfer.py` entry point also writes predictions and runs GPU interventions at that location. The separate `identity_recheck.py::diagnose` entry point uses a GPU to reproduce the historical numerical comparison.
