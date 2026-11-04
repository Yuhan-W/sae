# Verification record

Verified on 2026-10-23. These are checks performed for this reproduction, not inherited archive claims.

## Scientific implementation and evidence

- Forward predictions and gradients agree with the author's einsum formulation in float64.
- Loss reduction agrees with the author's per-instance feature/example mean and instance sum.
- Identity reconstruction and the exact two-feature antipodal interference example pass.
- Empirical sampler probability, mean and variance agree with the specified independent masked-uniform distribution within the recorded test tolerances.
- All 940 primary records are present and unique by experiment/seed/condition. No primary run was removed.
- Stored Gram matrices and norms reconcile with W; loss reconciles with per-feature MSE and importance; baseline normalization and threshold counts reconcile.
- A complete deterministic replay of all eight main ReLU conditions at seed 0, for 10,000 steps, matches saved weights, biases, training traces and test losses exactly on the same CPU environment. Other groups and devices were not replayed.
- The 60-model continuation audit retains original and matched-test before measurements. Only four dense equal-importance phase cases meet the prespecified change flag. Sparse main endpoint counts persist.
- Ten antipodal-start diagnostic runs are retained separately. All ten reach the operational Shared class; four of ten sparse balanced primary random starts remain near one-feature solutions after continuation.
- Two-feature quadrature is checked at orders 64 and 128. Maximum absolute weighted-loss difference across 810 phase models is 1.83e-5; no rigorous error bound or global optimum is claimed.
- Missing inactive conditional errors at p=1 use null, with sample counts retained.

## Interactive report

The report was built with the supported pinned Data runtime and inspected in the in-app browser.

- Geometry probability, seed and feature controls were exercised. Dense and sparse endpoints change vectors and represented counts; selected-feature measurements update.
- The input amplitude and co-activation controls change reconstructions from the selected fixed model. Reset restores the declared default.
- Main metric switching exposes the threshold control. Threshold selection changes feature-count measurements. Condition selection changes the run table.
- A chart point's Inspect action updates the linked condition table.
- Phase-cell selection updates the selected p/importance and all ten per-seed outcomes. Expanded weights/losses distinguish Monte Carlo from quadrature.
- Source inspection loads the actual definitions, experiment files and evidence flow.
- Default, geometry, comparison and phase visuals were inspected at normal width; geometry and phase were checked at 390×844. At narrow width the phase grid scrolls internally (530px content in a 308px viewport), while the document remains 390px wide.
- Browser error/warning log inspection returned no entries during these checks.
- Native PNG exports of geometry, main comparison and phase grid were saved and visually inspected; titles, labels, legends, selected conditions and captions survived export.

The checks cover the authored scientific controls, not every shared editor/export/publishing permutation. No public deployment, PDF layout validation, external peer review, or cross-device numerical determinism is claimed. The user remains the reviewer for scientific and presentation acceptance.

## Presentation revision — 2026-11-03

The artifact was revised in place with the Data dashboard workflow. Its reading order now defines the reconstruction task, input distribution, tied-weight models and objective before introducing superposition, an explicit two-feature worked example, and empirical evidence. Equations are authored in LaTeX and pre-rendered to MathML with KaTeX 0.16.22; no external rendering service or runtime font download is needed.

Checked the opening, model equations, dense/sparse geometry, feature/input linkage, metric and threshold selectors, condition tables and phase selection in the browser. At 390×844 all thirteen displayed equations fit their containers without horizontal clipping, and page width equals viewport width. Mathematical matrices, subscripts, superscripts and fractions were visually inspected. These are presentation checks; the original scientific result file hashes remain unchanged.

### Formula/control correction verification

Replaced native select/range/checkbox controls with shared Dropdown/Slider/Switch and ordinary buttons with Button. Removed the authored button rule that added 8px/12px padding to shared overflow triggers. Checked actual dropdown opening and selection, dense/sparse counts (2/5), reset, amplitude and co-activation linkage, metric and threshold changes, and menu opening at desktop/phone widths. The card headerControls layout exposed an installed-runtime markup/CSS mismatch at phone width; the final implementation uses public SectionHeader controls and leaves shared cards unmodified.

All thirteen formula blocks now contain KaTeX HTML and accessible MathML. Matching KaTeX WOFF2 fonts are embedded. Browser computed styles confirm KaTeX_Main for the base/operators, KaTeX_Math for italic symbols, and KaTeX_Size families for delimiters. Formulas and page remain contained at 390px. An intermediate rendering error during the control relocation was corrected before the final build. Scientific result files were not changed.

### Correction: font registration and matrix rendering

The earlier font validation was insufficient: a computed font-family name did not establish that its font face was registered. The embedding regex consumed a closing brace and the next @font-face header when the original src property omitted a trailing semicolon. The generated CSS retained only one of twenty declarations, causing glyph fallback and broken matrix delimiters.

The embedding pattern now stops at either a semicolon or a closing brace. Generation checks that no font-face declaration is lost. Verified twenty structurally intact WOFF2 font-face blocks, browser FontFaceSet size 20, and aggregate font-loading status loaded. Visually inspected the second section's tall matrix brackets, two-row vectors, accents and arrows on desktop and at 390px. All thirteen formula containers and the page remain within phone width. The corrected preview is figures/katex_section_two_fixed.png. This corrects prior presentation verification; scientific result files are unchanged.


## Native dashboard composition check — 2026-11-03

The active dashboard now uses the public Data Section/SectionNavigator hierarchy, shared card surfaces and DataTable. Removed duplicate page geometry, typography, generic button/table rules and unused report helper components. Scoped dashboard CSS decreased from 405 to 187 lines. Four experiment views are separate modules with local state; the report entry point is only a compatibility re-export. Protected runtime files are unchanged and the supported prebuilt integrity build passes.

Exercised the default light-theme desktop view (852px) and a 390×844 viewport. Visually inspected section hierarchy, the geometric composite, main chart, phase matrix, native action menus, native tables and the worked-example matrices. At phone width, page scroll width equals 390px; all thirteen equation containers fit, and wide tables scroll internally. Twenty KaTeX fonts remain registered and loaded. No browser error-level console entries were recorded at the final desktop check. Other themes and every shared editor/export permutation were not revalidated.

Exercised dense/sparse geometry selection and reset (two versus five represented features), F3 selection with F4 coactivation, measure and norm-threshold selectors, dense main-condition inspection, ten-run table pagination and search back to the full population, the p=0.01/equal-importance phase cell (six shared, three Feature 1, one Feature 2), expanded weights and MC/quadrature losses, phase source inspection, and the continuation table (60 results, eight pages). Main summary ranges and means are derived from the selected original runs; summary display rows and original source rows are kept separate. Individual-run views have their own source-backed identities.

The six reviewed query payloads and artifact ID match the pre-cleanup snapshot exactly. All 83 scientific result file hashes match the previous manifest. No experimental requirement, training configuration, primary result or scientific conclusion changed. No numerical rerun is represented as part of this UI revision. The final geometry card was captured with the Data app's native export as figures/native_dashboard_geometry.png; earlier figures remain historical captures of prior presentation revisions.
