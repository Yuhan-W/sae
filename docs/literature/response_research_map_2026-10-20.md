# Reading map: SAE responses to visual change

Updated 2026-10-20. This synthesis complements the [initial review](sae_response_review_2026-10-01.md) and [coverage audit](sae_codes_response_audit_2026-10-01.md). It organizes possible research questions without selecting a fixed experimental plan.

## Scope

The broad question is how changes in images are represented in model activations and SAE codes, and what their relationship reveals about sparse representations. A change may be continuous or discrete, semantic or incidental, controlled or observed. Group actions are one structured case; invertibility, group structure, a known renderer, and complete factor labels are not requirements of the project.

Use column vectors:

$$
h=F(x)\in\mathbb R^d,\qquad z=E(h)\in\mathbb R^m,
\qquad \hat h=Dz+b,\qquad D\in\mathbb R^{d\times m}.
$$

For paired observations $(x,x')$, define $\Delta h=h(x')-h(x)$, $\Delta z=z(x')-z(x)$, and $\Delta\hat h=D\Delta z$. A pair alone does not establish a single-factor intervention: document which changes are controlled, labeled, inferred, or uncertain.

## Distinguish the objects being measured

| Object | Question it can address | What it does not establish by itself |
| --- | --- | --- |
| Original activations $h$ | How the base model responds; what task-relevant information remains accessible. | Whether sparse coding exposes that information faithfully. |
| SAE codes $z$ | Which coordinates or families respond, with what selectivity and dependence on context. | Downstream causal efficacy of changing those coordinates. |
| Decoded activations $\hat h$ | Which activation changes survive reconstruction. | A unique or semantically correct decomposition. |
| Downstream behavior after an internal edit | Whether a specified edit produces its target effect and collateral changes. | Recovery of the true world-generating factors. |

The equation $\Delta\hat h=D\Delta z$ is an identity, not an empirical finding. Likewise, the existence of gating boundaries is not a discovery. Potential evidence concerns their prevalence, context dependence, functional consequences, and explanation relative to meaningful baselines.

## Reference entry points

- **Attribute response and concept matching:** [Klotz et al.](https://arxiv.org/abs/2606.24716) introduce coalition matching and TAPAScore for targeted attribute perturbations in visual embeddings. This is a direct starting point for paired-image response evaluation, including the question of single latents versus coalitions.
- **Symmetry and feature families:** [Group Crosscoders](https://arxiv.org/abs/2410.24184) and [Equivariant SAEs](https://arxiv.org/abs/2511.09432v2) address structured transformation relationships. Their existence prevents treating transformation-aware dictionary learning as untouched; their selected settings do not settle every type of visual change.
- **Detection reliability:** [Feature Sensitivity](https://arxiv.org/abs/2509.23717) evaluates reliability on semantically related text. This motivates distinguishing response amplitude from successful detection across contexts; transferring that evaluation to vision still requires specifying the evidence and task.
- **Temporal structure:** [Persistent SAEs](https://arxiv.org/abs/2607.17117v2) provide a related activation/code perspective in language. Temporal persistence and controlled changes to a fixed scene should not be conflated.

For absorption, adversarial robustness, seed stability, sparse inference, intervention evaluation, and earlier sparse coding, use the annotated bibliography in the initial review and the additional references in the audit.

## Open research directions rather than fixed milestones

1. **Characterization:** what kinds of response appear across changes and contexts, and what is already explained by the base model or coding rule?
2. **Attribution:** when behavior differs between $h$, $z$, and $\hat h$, what evidence separates model behavior, dictionary limitations, and inference behavior?
3. **Representation units:** when are individual coordinates informative, and when do coordinated features provide a more useful description at a controlled complexity budget?
4. **Utility:** can response evidence improve interpretation, evaluation, intervention selection, or learning beyond existing statistics and baselines?

Synthetic data can provide precise controls and reveal metric failures. Natural observations test relevance under uncertain factors and imperfect changes. Neither setting alone establishes a complete account. The choice of changes and methods should follow the findings rather than be fixed by this reading map.

## Evaluation cautions

- Separate fixed-model input responses from cross-seed dictionary stability, cross-token persistence, diffusion-step changes, and spatial coherence.
- A base model may intentionally ignore a change. Weak code response is not an SAE failure unless the relevant signal exists in the activations under study.
- Normalize decoder columns or otherwise specify scale before interpreting code-response magnitudes; code-space and activation-space norms are not directly comparable.
- Support changes need not imply semantic loss. Inspect decoded effects and independently defined readouts.
- Better fixed-dictionary inference supports an encoder diagnosis. Failure to find a better code does not prove that none exists.
- Treat generative edits as imperfect controls, check unintended changes, and avoid leakage across related images.
- Match fidelity, sparsity, and intervention strength where relevant; report trade-offs when exact matching is not possible.

## Verification scope of this update

On 2026-10-20, the arXiv records for the five reference entry points above were reopened to check identity, abstract-level relevance, and available version metadata. Equivariant SAE remains listed as v2 dated 2026-08-07; the concept-annotation paper's record lists ECCV 2026 acceptance. This was a targeted source recheck and editorial synthesis, not an exhaustive search for publications since October 1, a new full-text review of every citation, or an experimental replication. Historical reading-depth labels remain attributed to the original review. All judgments about unexplored space remain provisional.
