# SAE grayscale experiment deliverables

- `en_report.pdf`: recommended edition: NeurIPS-style LaTeX paper, consistent column vectors, expanded derivations, compact vector figures, and complete results in appendices.
- `latex/`: complete paper source, official NeurIPS 2026 style, vector figures, generated tables, and new error-decomposition diagnostics. See `latex/README.md` for compilation.
- `report_en.pdf`: earlier paginated A4 report edition, retained for reference.
- `report_en.html`: standalone English report with embedded figures; open in a browser, no server required.
- `report_en.md`: editable English report source with relative figure links.
- `summary_en.md`: English findings and interpretation (translated on 2026-10-20).
- `figures/`: seven publication-resolution PNG figures and editable SVG counterparts.
- `data/`: fixed datasets, per-run/per-factor metrics, learning curves, numerical checks, and summary tables.
- `checkpoints/`: 100 primary selected model checkpoints and visualization arrays.
- `extended/`: the corresponding files for 30 longer-budget runs.
- `code/`: training, evaluation, robustness audit, verification, figure/report generation, frozen environment requirements, and the pre-main-sweep protocol.
- `manifest_sha256.json`: checksums for included artifacts (excluding itself and bytecode).

The summary and this index were updated for the English-only project convention.
The artifact checksums reflect the current bundle; original import hashes and the
translation record are retained in `../import_manifest.json` and
`../english_revision_manifest_2026-10-20.json`. Experimental results were not rerun.

## Reproduce

Run from this directory in Python 3.12. Exact package versions are recorded in `code/requirements.lock.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.lock.txt
python code/experiment.py --out .
python code/experiment.py --out extended --steps 32000 --widths 12 24 48 --ks 2 3
python code/audit.py . extended
python code/verify.py
python code/make_report.py
python code/build_pdf.py
```

To recompute metrics without retraining, use `python code/evaluate_saved.py . extended`, then rerun the audit, verification, and report scripts. Model files are NPZ arrays; no pickle loading is required. The vendored visualization helpers are included so report generation does not depend on a local skill installation.

Editors are calibrated only on calibration data. Source-recovery activity thresholds are evaluated on test data as part of the metric; edit eligibility uses calibration activity. The report distinguishes prespecified outcomes from supplementary audits. Results are finite-budget measurements, not globally optimal solutions.

To rebuild the mathematical paper edition without retraining, run `python latex/prepare_paper.py`, then `cd latex` and `tectonic en_report.tex`.
