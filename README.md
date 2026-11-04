# How Do Sparse Autoencoders Represent Visual Change?

Research on how sparse autoencoders (SAEs) organize visual variation and what their responses reveal about vision-model representations.

We study relationships between changes in images, model activations, and SAE codes. The aim is to understand what sparse representations preserve, clarify, or distort, and to use that evidence to improve interpretation, evaluation, or learning. Individual features, feature families, and higher-dimensional structures are all possible units of analysis.

Synthetic data and natural images provide complementary settings. The choice of changes, models, datasets, and methods will evolve with the findings.

## Current work

The first milestone is [#1: Reproduce core results from Toy Models of Superposition](https://github.com/Yuhan-W/sae/issues/1). This establishes a controlled baseline for understanding superposition and checking the experimental workflow. Evaluating SAE recovery on those representations is a subsequent step.

The [new reproduction](experiments/superposition/README.md) now includes 940 primary models, a 60-model continuation audit, ten supplementary initialization runs, and an [interactive report](reports/superposition/). The basic sparsity result is supported; the phase-diagram reproduction is partial, with documented initialization sensitivity. See the [reference comparison](experiments/superposition/COMPARISON.md) and [verification record](experiments/superposition/VERIFICATION.md). The archived grayscale study remains a separate experiment.

## Research questions

- How is visual change expressed through individual features and coordinated feature activity?
- Which relationships in the underlying activations are preserved, clarified, or distorted by sparse encoding?
- How can these observations improve the evaluation, interpretation, or use of SAEs?

These questions define the project direction; individual issues specify the experiments needed to make progress.

## Materials

| Location | Contents |
| --- | --- |
| [docs/literature/](docs/literature/README.md) | Dated literature reviews, coverage notes, and limitations |
| [archive/grayscale-sae/](archive/grayscale-sae/README.md) | Earlier grayscale experiment: code, data, checkpoints, figures, and reports |
| [Grayscale study PDF](archive/grayscale-sae/en_report.pdf) | *Dictionary Width and Single-Coordinate Editing in TopK Sparse Autoencoders* |
| [archive/proposal-2026-10-01/](archive/proposal-2026-10-01/README.md) | Historical proposal draft and its PDF |
| [archive/](archive/README.md) | Provenance and migration notes |

The literature notes and proposal capture earlier stages of the discussion. Their specific candidate directions do not constrain the current project. Literature coverage does not establish novelty or independent replication.

## Working practices

Project conventions are recorded in [AGENTS.md](AGENTS.md).

- Write all project files in English, including documentation, comments, figure labels, and generated reports.
- Keep experimental configurations, seeds, model versions, and data provenance with results.
- Compare SAE codes with the original activations and decoded reconstructions.
- Distinguish implementation checks, analytical consequences, empirical findings, and hypotheses.
- Record discrepancies and negative results alongside successful runs.
- Use issues to track questions and experiments; link implementations and evidence back to the relevant issue.
- Document substantive AI assistance and how its outputs were checked.

The new baseline has [installation, training and report instructions](experiments/superposition/README.md). The archived experiment has separate [environment and reproduction instructions](archive/grayscale-sae/README.md); its experiments have not been rerun as part of this reproduction.

## Reference baseline

[Elhage et al., *Toy Models of Superposition* (2022)](https://transformer-circuits.pub/2022/toy_model/index.html).
