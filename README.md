# How Do Multimodal Language Models Represent Visual Change?

We study how visual changes affect the internal representations of multimodal language models (MLLMs) and how those representations support model behavior. We use controlled image edits, activation geometry, and causal interventions to test which responses transfer across scenes and which depend on the object, location, or question. Sparse autoencoders (SAEs) are one method for testing whether a small set of learned features preserves these effects.

## Current research: visual binding

Our first MLLM pilot uses controlled edits to test how Qwen2-VL-7B-Instruct represents color and object location. Across 20 scene groups, the analyses track changes in visual and text activations and in the model's answer scores. Recoloring directions estimated from other scenes partially reproduced the answer-score shifts from real image edits. Writing a direction into one object's image tokens had a larger effect on questions about that object than on questions about the other object. These findings are exploratory results from one model checkpoint and dataset seed. [Pilot overview and results](experiments/visual_binding/README.md) · [Verification record](experiments/visual_binding/VERIFICATION.md)

## Reachability across visual edits

Can a model tell whether an arm can reach a button? A linear readout tracked changes in reach margin across arm and button edits. Reducing translation drift preserved much of the distance response, but the result depended on placement. A local visual intervention moved a downstream margin prediction while the intervals for all four mean signed answer changes lay inside ±0.01 log odds. Weak delivery and strong wording and order effects leave the model’s use of the margin unresolved. The final generalization study stopped at its budget check. The December 19 placement findings remain limited to horizontal arms and symmetric rendering. Both official tests stayed sealed.

[Q4 overview](experiments/affordance/README.md) · [Independent validation](experiments/affordance/results/2026-12-18-joint-validation/README.md) · [Position and bearing](experiments/affordance/results/2026-12-19-position-bearing/README.md) · [Causal intervention](experiments/affordance/results/2026-12-20-causal-intervention/README.md) · [Generalization stop](experiments/affordance/results/2026-12-20-generalization-stop/README.md)

## Method: sparse autoencoder analysis

The TopK SAE pipeline trains on image-token activations and compares paired-edit geometry in the original activations, sparse codes, and reconstructions. Synthetic-data runs and local tests have verified the pipeline. Evaluating how much of the observed Qwen2-VL response an SAE preserves remains a research question. [Training and evaluation instructions](experiments/sae_analysis/README.md)

## Controlled baseline: toy models of superposition

We reproduced the main sparsity result from *Toy Models of Superposition*. The phase-diagram reproduction was partial and sensitive to initialization. This experiment provides a controlled baseline for studying how features share representational dimensions. [Reproduction and interactive report instructions](experiments/superposition/README.md) · [Reference comparison](experiments/superposition/COMPARISON.md) · [Milestone #1](https://github.com/Yuhan-W/sae/issues/1)

## Research notes and working practices

The dated literature notes document prior work and the scope of each review. Use issues to track research questions and experiments, and link them to the implementation and supporting evidence. Preserve configurations, seeds, and data provenance, and document substantive AI assistance and how it was checked. [Literature notes](docs/literature/README.md) · [Project conventions](AGENTS.md)
