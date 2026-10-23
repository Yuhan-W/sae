# SAE code responses: supplementary literature audit and revised research positioning

Original search cutoff: 2026-10-01. Translated and edited on 2026-10-20. The original review examined literature and selected full-text passages; it did not reproduce experiments. Reading-depth statements below describe that earlier review, not a new full-text audit during translation.

**Assessment:** SAE code responses already have several direct lines of research. Response reliability under similar semantics, targeted attribute changes, multiple latents representing one concept, temporal smoothness, and group structure all have precedents. Distortion along continuous visual trajectories and its attribution in ordinary visual SAEs received less coverage in this search. Limited coverage does not establish novelty for the broad topic.

The initial review focused too heavily on equivariance, absorption, and steering. It missed direct work indexed under sensitivity, targeted attribute perturbation, and temporal persistence. The novelty expectations for its four candidate questions should therefore be reduced.

## Search scope and evidence

The original search covered input responses of modern mechanistic-interpretability SAEs: transformations, stability, feature switching, perturbations, continuity, augmentation consistency, trajectories, sensitivity, smoothness, temporal persistence, and composition. It also covered local stability and group/Lie transformations in classical sparse coding.

The audit distinguishes changes to a fixed model's input, changes to training seeds or weights, progression across tokens, progression across denoising steps, and spatial patch coherence. These are related but different experiments. Technical judgments rely on author papers, author websites, and official publication pages; aggregators were used only to discover titles. A full-text check means relevant methods, experiments, and limitations were examined, not that every proof or implementation was verified.

## Additional direct references

| Work | Scope and original reading depth | Implication for research positioning |
| --- | --- | --- |
| Klotz et al., [Evaluating the Interpretability of Sparse Autoencoders with Concept Annotations](https://arxiv.org/abs/2606.24716), ECCV 2026 according to the author arXiv record | Sections 3–4, S1, S3.4, and S6.5: paired visual attribute changes, ordinary SAEs, concept coalitions, and response evaluation. | Direct overlap with changing an image attribute and measuring a group of codes. A primary visual-response reference. |
| Tian et al., [Measuring Sparse Autoencoder Feature Sensitivity](https://arxiv.org/abs/2509.23717), NeurIPS 2025 MI workshop | Sections 3.2, 5, and 7.1; workshop status checked on the author website. Tests activation on generated semantically similar text. | Apparently interpretable features failing to activate across contexts already have a dedicated evaluation. Here, sensitivity concerns recall reliability, not a derivative. |
| Bhalla et al., [Temporal Sparse Autoencoders](https://arxiv.org/abs/2511.05541), ICLR 2026 | Methods, evaluation, and Appendix A: consistency objectives for higher-level codes at neighboring tokens. | Encouraging smooth codes across adjacent observations is not a new methodological idea. Language sequences are not controlled visual trajectories. |
| Luo et al., [Persistent Sparse Autoencoders: Learning Feature-Specific Timescales in Language Model Representations](https://arxiv.org/abs/2607.17117v2), September 2, 2026 preprint revision | Sections 3 and 5: persistence of signals along ordinary SAE feature directions, prediction of future activations from past codes, then recurrence. | Related evidence already exists that a signal can remain in activations while the current code does not fully expose it. The persistence metric primarily uses decoder-direction projections; it is not simply code autocorrelation. |
| Chaudhry et al., [Feature Starvation as Geometric Instability in Sparse Autoencoders](https://arxiv.org/abs/2605.05341), 2026 preprint | Theorem 2, experiments, and limitations: coherence, elastic-net stabilization, and synthetic/LLM evaluations. | Dictionary geometry causing coding instability is already a direct claim. A theorem about an optimal coding map with fixed weights does not automatically establish stability of a trained amortized encoder along image trajectories. |

## Closest visual-response reference

Klotz et al. evaluate SAEs on CLIP and DINOv2 using concept annotations and targeted image edits. They introduce coalition matching and TAPAScore to assess whether matched concepts respond selectively in the expected direction. This directly covers a substantial part of attribute-response evaluation. See the [paper](https://arxiv.org/html/2606.24716).

The earlier full-text review records that the main scores use binary activation and attribute additions/removals, with raw-embedding probes and additional tests of untouched attributes. Edited images and screening do not provide the same ground truth as an analytic renderer. Annotation coverage and editing quality therefore remain relevant limitations. These results do not establish comprehensive coverage of trajectory amplitudes, composition, or encoder-versus-dictionary attribution.

## Related work that should neither be omitted nor conflated

- [Group Crosscoders](https://arxiv.org/abs/2410.24184) and [Equivariant SAE v2](https://arxiv.org/abs/2511.09432v2) directly address group structure and feature families, including synthetic or real-image settings. They are structured learning methods, not comprehensive audits of every ordinary SAE; their ordinary-SAE baselines still matter.
- [A Is for Absorption](https://arxiv.org/abs/2409.14507) examines mechanisms behind detector failures in particular contexts. Not every visual feature switch should be renamed absorption.
- [Evaluating Adversarial Robustness of Concept Representations in SAEs](https://arxiv.org/abs/2505.16004) covers input adversarial perturbations and vulnerable concept responses. These are different from natural geometric changes, but already occupy part of the broad perturbation-robustness question.
- [Not All Language Model Features Are One-Dimensionally Linear](https://arxiv.org/abs/2405.14860), ICLR 2025, examines SAE clustering, circular multidimensional structure, and functional interventions. The original audit screened selected main-text and appendix passages. This is not a visual-input trajectory experiment, but multidimensional feature units have clear precedents.
- [When Structured SAEs Learn Consistent Concepts Across Modalities](https://arxiv.org/abs/2607.08605) concerns spatial and cross-modal consistency. The original review checked its method and conclusions. Region-level coherence differs from consistency across paired transformed images.
- [Interpreting Object-Dependent Concept Brittleness in Text-to-Image Diffusion Models](https://arxiv.org/abs/2609.09909) studies object-dependent concept realization. The original review checked Section 4 and records different SAEs at different denoising timesteps. Their coordinates cannot be assumed shared; this is not direct evidence about continuity of fixed-SAE codes along an input trajectory.
- [Crosscoding Through Time: Sparse Feature Discovery Across Sequence Positions](https://library.sparai.org/reports/crosscoding-through-time-sparse-feature-discovery-across-sequence-positions-f3mk1f/) was screened at the author-report abstract level. It concerns temporal structures in synthetic and real LLM tasks. Do not confuse it with similarly titled work on model pretraining checkpoints.

## Earlier background

[Learning Invariant Features through Topographic Filter Maps](https://www.cs.toronto.edu/~ranzato/publications/kavukcuoglu-cvpr09.pdf), CVPR 2009, learns organized filters and pooling for local invariance. [Disentangling Images with Lie Group Transformations and Sparse Coding](https://proceedings.mlr.press/v197/chau23a.html), 2023 workshop proceedings, decomposes sparse shape and continuous transformation. These were screened at the abstract/introduction level. Neither is directly the frozen-model activation-to-code setting, but grouping sparse codes to track changes is not an entirely new idea.

## Reassessment of the earlier candidate questions

| Earlier question | Existing coverage | Defensible next question |
| --- | --- | --- |
| Do continuous changes produce code switching? | Gating mathematics, sparse-coding stability, temporal methods, and feature manifolds. | Switching alone is not a contribution. Its types, magnitudes, and functional consequences along visual trajectories need specific comparison with prior work. |
| Are attribute responses consistent across contexts? | Sensitivity, absorption, TAPAScore, and object-dependent brittleness. | Specify the additional contexts and mechanisms beyond existing protocols; do not claim the broad question is new. |
| Single latent or feature family? | Group crosscoders, eSAE, FBMP, and multidimensional features. | Showing that several latents outperform one is insufficient by itself. |
| Can individual change rules generalize compositionally? | Group-structured methods, Lie sparse coding, and SAE compositional-generalization work. | Held-out composition mappings for ordinary visual SAEs may be less covered, but composition is not an untouched topic. |

## What would “sufficiently studied” mean?

1. **Instability is known, with methods to measure or improve it:** yes. This cannot be presented as a new discovery.
2. **A comprehensive, reproducible explanation spans models and changes:** this search did not establish that stronger claim. Existing studies have modality and metric boundaries.
3. **There is a publishable contribution here:** neither of the preceding answers establishes this. A concrete increment over the closest work is needed, beyond collecting existing metrics into a benchmark.

## One possible diagnostic direction, not a fixed project scope

Along the same controlled visual trajectory, compare original activations $h(t)$, codes $z(t)$, and decoded reconstructions $Dz(t)+b$. Hold $D$ fixed while changing inference to investigate whether response distortion comes from the base model, dictionary capacity under the coding budget, or encoder/gating behavior. Determine whether code differences merely redistribute coefficients in decoder near-null directions or affect recoverable factors and downstream readouts.

The identity $D(z_2-z_1)=(Dz_2+b)-(Dz_1+b)$ is not a contribution. Evidence that activations contain signals that codes fail to expose also has precedents. What remains to test is whether this diagnosis explains systematic visual-response failures beyond existing geometry, sensitivity, temporal, and perturbation metrics.

Do not compare unnormalized $\|\Delta h\|$ and $\|\Delta z\|$ and call the difference amplification: dimensions and scales differ, and decoder-column rescaling changes code scales. Fix normalization, examine decoded contributions, and compare effective sparsity and fidelity. ReLU codes can be continuous while their support changes; TopK and JumpReLU have different boundary behavior. Support churn alone does not establish semantic loss.

A useful next reading comparison is TAPAScore for visual responses, eSAE for transformation structure, and Persistent SAE for activation/code contrasts. Identify a failure mode their measurements do not distinguish before claiming novelty. This is a reading suggestion, not a requirement to choose continuous trajectories, group actions, or a new architecture.

The original full-text caches and `response_audit_download_log.json` remain under `work/literature_review_2026-10-01/` in the earlier workspace; they were not imported. Failure to find an exactly overlapping paper in this search is not evidence of priority. See the [October 20 synthesis](response_research_map_2026-10-20.md) for broader project framing and the limited scope of the latest source checks.
