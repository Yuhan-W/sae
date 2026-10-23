# SAE transformation responses and transferable interventions: literature review and candidate questions

Original search cutoff: 2026-10-01. Translated and edited on 2026-10-20. This is a research memo; the original review did not run or reproduce the papers' experiments. Reading-depth labels record the earlier review, not a new full-text audit during translation.

**Correction from subsequent searching:** the [supplementary audit](sae_codes_response_audit_2026-10-01.md) identified omitted direct references, especially concept-annotation/TAPAScore evaluation, Feature Sensitivity, and Temporal/Persistent SAEs. It supersedes this memo's earlier novelty expectations for paired attribute responses, feature coalitions, and temporal smoothing. Do not use this initial review alone to justify a project.

Most broad questions considered here already have direct precedents. One candidate worth evaluating is whether response structure revealed by paired input changes predicts and improves intervention transfer beyond existing feature statistics. Limited overlap found in this search does not establish that nobody has studied it or guarantee priority. This candidate does not define or restrict the current project, which concerns visual change more broadly.

## Scope and strength of evidence

This was a targeted review for research positioning, not an exhaustive systematic review. Searches covered SAE feature responses, equivariance, group crosscoders, absorption/splitting, seed stability, subspaces, vision steering, intervention prediction, weak supervision, and causal abstraction, with citation following from directly relevant papers. Sources were mainly author papers, arXiv, and official proceedings. Recent preprints establish potential overlap; their results are not treated as independently validated findings.

Reading levels:

- **A:** relevant methods, experiments, or limitations checked in the main text; not every proof or implementation verified.
- **B:** official abstract or publication-page screening.

Original full-text caches remain under `work/literature_review_2026-10-01/` in the earlier workspace and were not imported. Downloading a paper does not imply reading it. The original review explicitly compared Equivariant SAE v1 and its August 7, 2026 v2; descriptions below concern v2.

## Existing coverage

| Question | Literature coverage | Implication |
| --- | --- | --- |
| How do visual representations respond to rotation and translation? | Established literature, including Lenc and Vedaldi [1]. | Measuring equivariance alone is not a contribution. |
| Do SAE features deactivate, split, or undergo absorption across contexts? | Phenomenological studies, evaluations, and methods [4–7]. | Generic firing inconsistency is not a new finding. |
| Does good reconstruction imply good interpretation or control? | Direct evaluations and counterexamples [5,8,9,23]. | The archived toy experiment is a controlled sanity check. |
| How do SAE feature families relate to group actions? | Fewer papers, but highly direct methods [2,3]. | A small area is not an empty one; synthetic and real-image experiments already exist. |
| Can visual SAE concepts be localized or steered? | Multiple studies [10–12]. | Applying SAEs to vision or demonstrating edits is insufficient by itself. |
| Are features stable across random seeds? | Stable dictionaries and reproducible subspaces [13,14]. | Different from input responses of one fixed SAE. |
| Can groups or subspaces replace single axes? | Hierarchical, manifold, and subspace methods [6,14–16]. | A different representation unit needs a concrete functional benefit. |
| Can statistics predict steering side effects? | Direct work [17]. | Paired-response information must demonstrate incremental value. |
| Can paired changes help without full ground-truth factors? | Established weakly supervised disentanglement and causal representation learning [20,21]. | Unknown factors are not a new problem; identify assumptions and additional evidence. |
| Can response structure support intervention transfer across objects or poses? | Intersection of these areas; no complete match to the proposed protocol was found in this search. | A candidate question requiring strong baselines and independent behavioral evaluation. |

## Closest references for the intervention candidate

- **Group Crosscoders [2]** learn dictionaries from transformed image orbits and discover symmetric feature families. Observing activation moving between latents under rotation, or clustering these latents, already has precedents.
- **Equivariant SAE v2 [3]** evaluates symmetry priors on toy, synthetic-shape, and real scientific-image settings, with ordinary and structured baselines. A contribution cannot be framed as the first group-structured SAE or first real-image application. Intervention transfer would require evidence beyond its reported probing evaluations.
- **Duan [17]** predicts intervention stability and side effects from pre-intervention statistics, including held-out screening. A response-based study must compare prediction or selection with and without paired-response information, not merely report correlation.
- **CaFE [11] and Stevens et al. [10]** motivate separating what inputs cause feature activation from what changing a feature does downstream. Neither claim automatically identifies the world's latent factors.
- **Benchmark reliability [24]** matters: comparable metrics are useful, but benchmark scores should not be treated as error-free ground truth.

## Candidate RQ1: can responses predict and improve intervention transfer?

Historical working title: *Can Transformation Responses Predict Transferable SAE Interventions in Vision Models?*

For a frozen visual model and a specified intervention operation, can responses measured from paired inputs improve selection of interventions that transfer to unseen objects or poses, beyond activation frequency, magnitude, decoder geometry, and intervention strength? Target effects and collateral changes must both be evaluated.

Use column vectors throughout:

$$
h(x)=F(x)\in\mathbb R^d,\qquad z(x)=E(h(x))\in\mathbb R^m,
\qquad \hat h(x)=Dz(x)+b,\qquad D\in\mathbb R^{d\times m}.
$$

In this particular candidate, $g$ denotes a known input transformation. Responses could be scalar invariance, latent permutation, or a transformation within a low-dimensional feature family. An invariant scalar should not be imposed on every semantic factor.

Let $T_a$ specify a target modification, such as setting a selected object's surface reflectance to a value. Do not call a fixed direction an unconditional toggle. Synthetic data can provide the target image $x_a$ and its transformed counterpart $g x_a$. Determine intervention $I_{a,g}$ using training/calibration data only, then apply it to $F(gx)$ at test time. For a frozen downstream model $H$, compare

$$
H(I_{a,g}(F(gx)))\quad\text{with}\quad H(F(gx_a))
$$

on target and non-target outputs. Track object identity through the change. If operations do not commute, use the appropriate ordering rather than counting their noncommutativity as a model failure.

This relationship is not guaranteed by definition. Paired responses constrain detection on natural inputs; internal interventions can leave the activation distribution, and response fitting need not constrain downstream effects. Conversely, a latent varying with angle may be a legitimate equivariant encoding. The research task is to measure relationships and boundaries, not merely restate the absence of a guarantee.

**Avoid tautological evaluation.** Defining $I_g=A_g I A_g^{-1}$ and scoring the corresponding algebraic commutation relation may succeed by construction. Evaluate held-out target changes and downstream behavior that were not used in fitting. Zero interventions can look stable, so side-effect comparisons need a target-effect requirement and target-effect/side-effect curves.

| Component | Synthetic setting: diagnose mechanisms | Natural images: test generalization |
| --- | --- | --- |
| Data | Renderable objects, with geometry, texture, occlusion, and illumination introduced as useful. | Known image edits or transformations; real paired observations where suitable. |
| Known information | Renderer factors and exact target counterfactuals where supported. | Partial changes, correspondences, or labels; no claim of complete latent ground truth. |
| Splits | Split by base object/scene; keep related views together and optionally hold out changes or compositions. | Hold out identities, scenes, or capture sequences; avoid putting augmentations of the same image in both training and test sets. |
| Evaluation | Target effect, non-target factor error, and behavioral agreement with true counterfactuals. | Target changes and non-target preservation in frozen outputs; counterfactual fidelity only with reliable pairs. |
| Supported conclusion | Mechanisms that separate response from control. | Transfer under the tested changes and tasks, not complete causal-factor recovery. |

Image-plane rotation differs from a viewpoint change involving occlusion, disocclusion, and projection. Neither the data nor the broader project must admit a global invertible group action. The table lists options, not a required experimental sequence.

### Baselines and controls for this candidate

1. Passive frequency, magnitude, coactivation, and decoder-geometry statistics, then the same predictor with paired-response information added [17].
2. Ordinary SAEs and applicable structured methods such as group crosscoders or eSAE [2,3]. Compare measured reconstruction/sparsity trade-offs and training budgets, not width alone. Group-based methods are relevant only when their assumptions fit the chosen change.
3. Raw-activation edits, transformation maps such as $A_g\delta h$ where meaningful, and supervised directions [1,8]. Test whether the SAE adds value.
4. Random directions or latent families and edit-norm controls, with target effects also matched so smaller edits are not rewarded merely for doing less.

Input pairs can be collected without internal interventions. However, a predictor trained on intervention outcomes is only intervention-free for its new-feature prediction stage, not throughout training. Using the test target's full difference $F(x_a)-F(x)$ to select an edit is an oracle; reserve it for evaluation or an upper-bound reference.

## Candidate RQ2: when is switching legitimate structure, and when is it additional SAE distortion?

For matched inputs, distinguish these possibilities:

- The original activations have already lost the target information or are themselves unstable.
- Activations preserve the information, but the dictionary cannot represent it under the coding budget.
- The dictionary can represent it, but encoder or TopK allocation fails.
- Individual axes vary while a small feature family changes reproducibly and supports consistent downstream effects.

Compare information and behavior in $h$, $z$, and $\hat h$. Holding $D$ fixed while replacing the encoder with optimization-based sparse inference is a useful diagnostic with precedents [22]. An unsuccessful optimization run does not by itself prove dictionary incapacity. Feature groups should be chosen on training data with explicit dimension or editing budgets; grouping all latents offers little explanatory compression.

RQ2 could explain success or failure of RQ1, but neither is a mandatory project commitment. C²R, Matryoshka, and subspace methods [6,7,16] offer possible mechanism comparisons; exhaustive evaluation or a new architecture is not a prerequisite.

## Decision criteria for the candidate

- If paired responses add no held-out predictive or selection value over passive statistics, do not claim an improved predictor; analyze the boundary instead.
- If raw-activation editing performs equally well, do not claim an SAE control advantage. Preserved or distorted structure may still be informative.
- Improvements only on synthetic models trained for equivariance do not establish natural-image transfer.
- Response heatmaps or a handful of successful edits cannot answer the question alone.
- Report uncertainty across seeds and object/scene groups. Resample at the object or scene level instead of treating many related views as independent evidence.

## Role of the archived experiment

The six-template study with a lossless linear latent representation remains useful for checking column-vector notation, editing code, error decomposition, and metrics. Better reconstruction accompanying worse single-latent editing has broad precedents [5,8], while geometric recovery versus functional validity has a directly related toy audit [23]. Presenting the result with grayscale images does not make it a novel general finding. Its exact error decomposition is a diagnostic tool; this search did not establish theoretical priority.

## Annotated references

Years refer to the cited version or publication record. Entries without verified acceptance are described conservatively as preprints. Reading levels are historical, as defined above.

| ID | Reference | Relevance and boundary | Level |
| --- | --- | --- | --- |
| 1 | Lenc & Vedaldi, 2015. [Understanding Image Representations by Measuring Their Equivariance and Equivalence](https://arxiv.org/abs/1411.5908). CVPR. | Learned correspondences for visual equivariance/equivalence; a raw-activation baseline, not an SAE method. | B |
| 2 | Gorton, 2024. [Group Crosscoders for Mechanistic Analysis of Symmetry](https://arxiv.org/abs/2410.24184). Preprint. | ImageNet/InceptionV1 mixed3b; a dihedral group with 16 rotations and reflections; aligned locations and orbit dictionaries. Focuses on symmetric feature families rather than the proposed systematic intervention-transfer evaluation. | A |
| 3 | Erdogan & Lucic, 2025/2026. [Equivariant Sparse Autoencoders: Mechanistic Interpretability of Neural Networks on Symmetric Data](https://arxiv.org/abs/2511.09432v2). August 7, 2026 v2; arXiv lists NeurIPS 2025 workshops. | v1 was titled *Group Equivariance Meets Mechanistic Interpretability*. v2 includes C4/D4, Shapes, GalaxyMNIST, blood cells, and multiple base models. Recovery, detection, and probing do not establish semantic-intervention transfer. | A |
| 4 | Chanin et al., 2024/2025. [A Is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders](https://arxiv.org/abs/2409.14507). | Detector exceptions, absorption, and splitting; not every failure to activate is absorption. | A |
| 5 | Karvonen et al., 2025. [SAEBench: A Comprehensive Benchmark for Sparse Autoencoders](https://arxiv.org/abs/2503.09532). | Reconstruction, sparse probing, disentanglement, and interventions. Architecture/scale rankings vary; limited supervised concepts and heterogeneous metrics do not justify an arbitrary single quality score. | A |
| 6 | Bussmann et al., 2025. [Matryoshka Sparse Autoencoders](https://proceedings.mlr.press/v267/bussmann25a.html). ICML. | Hierarchical SAE baseline relevant to absorption and concept-level control. | B |
| 7 | Jin et al., 2026. [C²R: Cross-sample Consistency Regularization Mitigates Feature Splitting and Absorption in Sparse Autoencoders](https://proceedings.mlr.press/v306/jin26j.html). ICML. | Cross-sample consistency regularization has precedents. Guarantees are conditional; the paper notes possible suppression of legitimate polysemanticity. | A |
| 8 | Makelov, Lange & Nanda, 2024. [Towards Principled Evaluations of Sparse Autoencoders for Interpretability and Control](https://arxiv.org/abs/2405.08366). | Supervised task features provide a stronger interpretation/control reference than reconstruction alone. | B |
| 9 | Huang et al., 2024. [RAVEL: Evaluating Interpretability Methods on Disentangling Language Model Representations](https://arxiv.org/abs/2402.17700). ACL. | Target-attribute edits with preservation of other attributes; cause/isolation are established evaluation principles. | B |
| 10 | Stevens et al., 2025. [Interpretable and Testable Vision Features via Sparse Autoencoders](https://arxiv.org/abs/2502.06755). v2. | Frozen vision representations and interventions through classification/segmentation heads. Manual feature selection, qualitative evidence, and large OOD edits limit conclusions; task-head evidence does not cover all original-model functions. | A |
| 11 | Han, Kim & Kwak, 2025. [Causal Interpretation of Sparse Autoencoder Features in Vision](https://arxiv.org/abs/2509.00749). CaFE. | Attribution/effective receptive fields and patch insertion examine input-to-feature evidence, not automatically feature-to-downstream effects or world-factor identification. | A |
| 12 | Pach et al., 2025. [Sparse Autoencoders Learn Monosemantic Features in Vision-Language Models](https://arxiv.org/abs/2504.02821). | CLIP concepts and vision-language steering establish direct visual SAE applications. | B |
| 13 | Fel et al., 2025. [Archetypal SAE: Adaptive and Stable Dictionary Learning for Concept Extraction in Large Vision Models](https://arxiv.org/abs/2502.12892). | Data-geometry constraints improve dictionary stability; cross-seed matching differs from response stability across inputs. | A |
| 14 | Gerasimov et al., 2026. [Unstable Features, Reproducible Subspaces: Understanding Seed Dependence in Sparse Autoencoders](https://arxiv.org/abs/2606.12138). Preprint. | Shared subspace structure despite unstable individual features across seeds; not a direct input-transformation test. | A |
| 15 | Michaud, Gorton & McGrath, 2025. [Understanding Sparse Autoencoder Scaling in the Presence of Feature Manifolds](https://arxiv.org/abs/2509.02565). Workshop. | Capacity allocation on manifolds: more atoms need not imply more independent semantic concepts. | A |
| 16 | Dalili & Mahdavi, 2026. [Subspace-Aware Sparse Autoencoders for Effective Mechanistic Interpretability](https://arxiv.org/abs/2606.06333). Preprint. | Subspaces/groups replace individual directions; setting-dependent complexity claims are not universal impossibility results. | A |
| 17 | Duan, 2026. [Pre-Intervention Prediction of Sparse Autoencoder Steering Side Effects](https://arxiv.org/abs/2606.08365). Preprint. | Geometry, activation, coactivation, and logit footprints predict stability/collateral in several LLM/SAE settings. Effects vary; downstream SAE collateral is a proxy. | A |
| 18 | Chalnev, Siu & Conmy, 2024. [Improving Steering Vectors by Targeting Sparse Autoencoder Features](https://arxiv.org/abs/2411.02193). | Optimizes steering from measured intervention effects. Rotation of an activation direction is not physical image rotation. | A |
| 19 | Li et al., 2025/2026. [Evaluating Adversarial Robustness of Concept Representations in Sparse Autoencoders](https://arxiv.org/abs/2505.16004). v2. | Adversarial input changes can disrupt concept responses; the threat model differs from natural visual variation. | A |
| 20 | Locatello et al., 2020. [Weakly-Supervised Disentanglement Without Compromises](https://proceedings.mlr.press/v119/locatello20a.html). ICML. | Paired observations without full factor labels. Identifiability depends on generative/change assumptions, not arbitrary pairs. | B |
| 21 | Brehmer et al., 2022. [Weakly Supervised Causal Representation Learning](https://arxiv.org/abs/2203.16437). | Intervention pairs and causal representations; useful identification assumptions rather than novelty from unknown factors alone. | B |
| 22 | 2026. [Stop Probing, Start Coding: Why Linear Probes and Sparse Autoencoders Fail at Compositional Generalisation](https://arxiv.org/abs/2603.28744). Preprint. | OOD sparse inference and dictionary-versus-encoder diagnosis provide precedents for fixed-dictionary inference comparisons. | A |
| 23 | Bal, 2026. [From Geometric Recovery to Causal Validation: A Reproducible Audit of Sparse Autoencoder Features, from Superposition Geometry to Causal Inertness](https://arxiv.org/abs/2607.12166). Preprint. | Directly relevant geometry/function separation in small synthetic models. Limited seeds in analyses such as read/write decomposition do not establish real-model failure rates. | A |
| 24 | Chanin, 2026. [Are Sparse Autoencoder Benchmarks Reliable?](https://arxiv.org/abs/2605.18229). Preprint. | Abstract reports audits of noise, synthetic-ground-truth correlation, and training-trajectory discrimination in SAEBench. Specific criticisms require independent checking. | B |
| 25 | Geiger et al., 2025. [Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability](https://www.jmlr.org/papers/v26/23-0058.html). JMLR. | Intervention correspondence and faithful abstraction; commuting diagrams are not a new project concept. | B |
| 26 | Farnik et al., 2025. [Jacobian Sparse Autoencoders: Sparsify Computations, Not Just Activations](https://arxiv.org/abs/2502.18147). | Feature-to-feature computations/Jacobians rather than static activations; studying response broadly is not an entirely new direction. | A |

The original suggested reading order was [3], [2], [17], [10–11], then [4–5,24]. The supplementary audit adds more direct visual-response references and should be read first when assessing overlap. The [October 20 synthesis](response_research_map_2026-10-20.md) provides a broader navigation map.

## Limits of coverage

The search did not enumerate every conference or citation graph, reproduce experiments, or comprehensively review continuous groups, object-centric learning, and visual counterfactual editing. Once a concrete empirical finding emerges, audit novelty against the actual changes, models, and intervention operators involved. Omitted work should never be treated as nonexistent.
