# Project working agreements

## Language and notation

- Write all project files in English, including documentation, literature notes, code comments, docstrings, notebooks, figure labels, tables, reports, and generated text.
- Use English filenames for new files. Translate non-English prose when importing project material, and record the source and any changes to archived artifacts.
- This file-language convention does not require conversations with the user to be in English.
- Use column-vector mathematical notation consistently. State matrix dimensions where they clarify the computation.

## Research scope and evidence

- The project studies how multimodal language models represent visual change and how their representations support model behavior. Activation geometry, causal interventions, and sparse autoencoders are complementary methods for studying these responses. Do not restrict its scope to group actions, continuous changes, particular dimensions, datasets, or intervention tasks unless explicitly decided.
- Treat historical proposals and literature questions as evolving research notes, not binding experimental plans.
- Distinguish analytical identities, implementation checks, empirical findings, and hypotheses. Do not claim novelty from an incomplete literature search.
- Preserve configurations, seeds, data provenance, and limitations. Do not present archived validation as a new replication.

## Experiment and report usability

- Reduce friction through clearer organization, presentation, and interaction without sacrificing scientific rigor. Reuse this principle across experiments and reports.
- Keep the main reading path focused on the research question, evidence, and interpretation; make detailed methods, configurations, individual runs, and diagnostics easy to inspect on demand.
- Use interaction when it helps readers understand or compare actual experimental results. Provide informative default views that remain understandable without interaction.
- Do not simplify presentation by weakening experimental requirements, omitting necessary controls or independent runs, hiding discrepancies, or selecting only favorable results. Document substantive changes to reference experiments explicitly.

## Report and dashboard authoring

- Choose the presentation for the reader's task: reports emphasize continuous argument, while dashboards emphasize exploration and comparison. Apply the corresponding Data skill. When changing surfaces, adapt the content structure and interactions rather than only changing the surface setting.
- Prefer the Data app's public layout, navigation, cards, controls, tables, menus, and theme system. Reserve custom code and scoped CSS for scientific visuals, mathematical notation, and composition that shared components cannot adequately express. Follow the generated app's authoring guide without duplicating or overriding its runtime rules.
- Establish the research question and problem definition before introducing the model, evidence, interpretation, and limitations. Keep a coherent reading path across prose, formulas, and interactive views; use interaction to clarify the reasoning and inspect supporting detail.
- Render mathematical notation with LaTeX through a supported renderer. Verify actual font loading and visually inspect matrices, fractions, subscripts, and alignment; a declared font family or successful build is insufficient evidence of correct rendering.
- Verify the rendered artifact at desktop and narrow widths, including affected menus, controls, tables, and formulas. Exercise representative filter and drill-down interactions, and confirm that displayed values, source inspection, copying, and exports describe the corresponding data scope. State which checks were performed and any remaining limitations.
- During revisions, remove obsolete styles, duplicate implementations, and unused content components. Keep app identity and existing presentation state intact, and organize code by analytical responsibility without introducing unnecessary abstractions.
