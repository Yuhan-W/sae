# Toy Models of Superposition: a reproducible baseline

Issue [#1](https://github.com/Yuhan-W/sae/issues/1). This is a new experiment, independent of the archived grayscale SAE work.

## Start with the report

The interactive report is authored in `../../reports/superposition/`. After building it, serve its entire `dist` directory:

```bash
python -m http.server 4173 --bind 127.0.0.1 --directory reports/superposition/dist
```

Run that command from the repository root, then open http://127.0.0.1:4173/ . The report reads local result snapshots; its controls select stored models or evaluate an illustrative input. They do not launch training. A portable offline HTML can also be exported with the Data plugin command below.

The reading path is: understand the geometry, compare independent runs, inspect the phase map, then check scientific limitations. Methods and individual runs are expandable. The main sparsity result is supported; the phase reproduction is partial, with documented initialization sensitivity. Read [COMPARISON.md](COMPARISON.md) for the concise scientific outcome.

## Reproduce the experiments

Python 3.12 was used. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r experiments/superposition/requirements.lock.txt
python experiments/superposition/test_model.py
python experiments/superposition/run.py
python experiments/superposition/audit.py
python experiments/superposition/diagnose_phase.py
python experiments/superposition/analyze.py
python experiments/superposition/verify_replay.py
```

`run.py` resumes existing per-seed results only when their configuration hash matches. The included primary results therefore skip training by default. For a fresh, separate full replay without overwriting evidence:

```bash
python experiments/superposition/run.py --out runs/superposition-replay
```

Compare its `all_runs.json` and checkpoints against the retained results. On this same CPU environment, `verify_replay.py` retrains the eight primary ReLU conditions for seed 0 and checks exact weights, biases, training traces, and evaluation losses. That is a full training replay for this group, not a claim that every group or another device was replayed.

To regenerate the downstream audit and analysis for an entirely fresh full bundle, use a separate checkout, copy the chosen run directory to `experiments/superposition/results`, then run the remaining commands. Preserve the original results before doing so. The analysis and report preparer read that documented canonical results directory.

`audit.py` continues 60 prespecified selected models from saved optimizer states for another 10,000 steps. It evaluates before/after weights on identical fresh test inputs. `diagnose_phase.py` is a labeled post-hoc initialization experiment with ten fresh training streams; it is not part of the primary sweep. `analyze.py` verifies saved metrics and computes supplementary two-feature quadrature. No primary model is replaced by a better supplementary result.

## Files and provenance

- `PROTOCOL.md`, `config.json`: primary selection, notation, controls, seeds, metrics and continuation plan.
- `DIAGNOSTIC_PLAN.md`: motivation and design of the post-hoc initialization check.
- `reference/provenance.json`: paper URL, pinned author-notebook commit and original notebook SHA-256.
- `run.py`: training, sampling, held-out evaluation and checkpoints.
- `results/*_seed*.json`: every condition, weights, biases, feature diagnostics and training traces; no discarded runs.
- `results/*_seed*.npz`: non-pickle model arrays.
- `results/*_state.pt`: tensors and AdamW/RNG state for continuation; loaded with `weights_only=True`.
- `results/all_runs.json`: 940 primary model records.
- `results/continuation.json`: 60 paired continuation comparisons, with both original test loss and matched-test pre-continuation loss.
- `results/phase_initialization_diagnostic.json`: ten supplementary initialized runs.
- `results/phase_quadrature.json`: 64/128-order numerical integration comparison for all 810 primary phase models.
- `results/analysis_summary.json`, `implementation_checks.json`, `replay_check.json`, `environment.json`: results and explicit verification scope.
- `figures/`: verified native PNG exports of the default geometry, comparison curve and phase grid, with capture metadata.
- `manifest_sha256.json`: hashes for experiment sources and retained results; excludes itself, caches and the report build.
- `VERIFICATION.md`: numerical and rendered interaction checks, plus limits.

Missing conditional metrics are serialized as null when there are no applicable samples (e.g. inactive-feature error at p=1). An initial serialization-only correction replaced zero placeholders with null; weights, training and measured loss were unchanged. Primary code checks use float64 for formula equivalence; training uses CPU float32. Derived metrics are checked at tolerances appropriate for float32 importance weights.

## Rebuild the report

The report uses the installed Data plugin 1.0.11, its pinned runtime, and authored React content. It contains no external data connection. Locate the installed plugin and use its build tool; the paths below match the environment used here:

```bash
python experiments/superposition/prepare_report.py
node /Users/yuhan/.codex/plugins/cache/openai-curated-remote/data-analytics/1.0.11/scripts/data-app.mjs build --project-dir reports/superposition --separate-data
```

`prepare_report.py` marks a new revision as being authored. After reviewing the new evidence and narrative, set `buildStatus` in `reports/superposition/src/data.json` to `complete` and rebuild. Do not treat regenerating numbers as validating narrative conclusions. App identity stays unchanged. The installed plugin is required for the supported build; the exported HTML does not require it to read the report.

For a portable single-file HTML, export the verified build:

```bash
node /Users/yuhan/.codex/plugins/cache/openai-curated-remote/data-analytics/1.0.11/scripts/data-app.mjs export-offline --project-dir reports/superposition --output /Users/yuhan/Code/sae/reports/superposition/.data-app-offline/exports/superposition.html
```

Keep `dist/index.html`, its content-addressed JSON sidecar and build manifest together when serving the split build. Build caches, dependency environments and offline exports are ignored by Git; the reviewed snapshot, report source, scientific code and curated results are retained.

## Assistance and limits

Code, analysis and report were authored with Codex assistance. The listed checks were actually exercised; they are not independent peer review. This baseline does not implement or validate SAE recovery. Exact boundaries, global optima, natural-image transfer and broader capacity sweeps remain outside this issue's selected scope.

## Dashboard presentation revision — 2026-11-03

The same artifact is now a Data dashboard with a continuous research narrative: task definition, model and objective, a worked antipodal example, learned geometry, independently repeated evidence, and reproduction limits. Primary experimental data, seeds and checkpoints are unchanged. LaTeX formulas are pre-rendered to KaTeX HTML with accessible MathML; their TeX sources and output are retained in `reports/superposition/src/content/shared/equations.json`.

To regenerate formulas from the repository root, install KaTeX 0.16.22 in a local ignored dependency directory and run:

```bash
npm install --prefix .cache/sae-math katex@0.16.22
NODE_PATH="$PWD/.cache/sae-math/node_modules" node experiments/superposition/render_equations.cjs
```

The dashboard uses Data plugin `1.1.0-exp-baseline` for the supported prebuilt build. Replace the older plugin path in the commands above with that installed version. The UI revision was checked separately from the original numerical experiments; it is not a new scientific replication.

### Formula and shared-control correction

Formulas now use KaTeX HTML visual layout, accessible MathML, and embedded WOFF2 fonts rather than native MathML layout alone. `render_equations.cjs` regenerates both equations and the matching CSS/font bundle, with its MIT license. UI selectors use the Data Dropdown, input simulation uses the Data Slider/Switch, and ordinary buttons use the shared Button. Broad button overrides were removed. Controls use public SectionHeader placement because this runtime's card-header control layout compresses titles at phone width. No protected runtime files were modified.

The font embedder preserves all twenty KaTeX @font-face blocks, including src declarations that end at a closing brace rather than a semicolon. It rejects generation if a declaration is lost. Font registration and actual matrix rendering were rechecked after correcting the embedding bug; see VERIFICATION.md.

### Native dashboard composition

The 2026-11-03 cleanup replaces report-style page geometry, duplicate typography rules, custom navigation and hand-built tables with public Data `Section`, `SectionNavigator`, `DataComponent` cards and `DataTable`. The four experiment views are separate modules. The remaining custom CSS is scoped to scientific visual internals, prose measure, disclosures and KaTeX; it no longer owns shared controls or page gutters. The unused report helper components were removed; the report entry point remains only as a shell compatibility alias.

Summary table display rows now contain the derived summaries actually shown. Expanded main, phase and continuation tables have their own source-backed identities, preserving original records and native search, sorting and pagination. All six reviewed query payloads, the artifact ID, experiment configurations and scientific result hashes remain unchanged. This is a presentation revision, not a new replication.
