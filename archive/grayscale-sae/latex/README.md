# LaTeX paper edition

**Dictionary Width and Single-Coordinate Editing in TopK Sparse Autoencoders**  
*A Controlled Study with Six Grayscale Image Generators*

This is the column-vector mathematical edition of the existing experiment report.
All training results are from the original 100 primary and 30 extended runs.
The overwrite-error decomposition and its verification were added for this edition;
no new models were trained.

## Compile the paper

This folder is self-contained for LaTeX compilation: the manuscript, official style,
generated table fragments, and seven vector PDF figures are included. No Python,
checkpoints, or internet connection is needed once the TeX packages are installed.
Upload the folder's contents to Overleaf and choose `en_report.tex` as the main document,
or run:

```bash
tectonic en_report.tex
```

With a conventional TeX Live installation, run twice to resolve references:

```bash
pdflatex en_report.tex
pdflatex en_report.tex
```

The delivered PDF was compiled using Tectonic 0.17.0. Conventional pdflatex is a
compatible alternative but was not exercised here. References are in the manuscript;
no BibTeX step is required. Do not remove the table fragments or `figures/*.pdf`.

## Official template provenance

- NeurIPS 2026 Call for Papers: https://neurips.cc/Conferences/2026/CallForPapers
- Official template ZIP: https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip
- Retrieved 22 September 2026.
- Included `neurips_2026.sty` is unmodified; SHA-256:
  `c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a`.

The official template is single-column, US Letter, and used in `preprint` mode.
This is a local technical report, not a NeurIPS submission or accepted paper.

## Recompute the paper figures and diagnostics

`prepare_paper.py` requires the **full experiment bundle**, not just this compile-ready
source archive. Keep this folder under `sae_experiment/latex/`, install the parent
`code/requirements.lock.txt`, and run from the experiment directory:

```bash
python latex/prepare_paper.py
cd latex
tectonic en_report.tex
```

The script reads frozen checkpoints and CSVs, regenerates figures and tables, and
checks the column-batch equations and the exact error decomposition. It never trains.

- `edit_decomposition.csv`: per-model error components.
- `edit_decomposition_by_source.csv`: all 780 source/model comparisons.
- `derivation_checks.json`: numerical agreement with existing stored errors and
  independent evaluation of column-batch encoding for all 130 models.
- `figure_selection.json`: representative-model and example-selection provenance.

All displayed standard deviations are sample SD across five initializations;
empirical variance within the exact decomposition uses denominator n.
