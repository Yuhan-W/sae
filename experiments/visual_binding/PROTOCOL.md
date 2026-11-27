# Phase-one protocol and interpretation boundaries

## Research question

When an image changes, which measured representations preserve spatial slot, object content, and the query-selected target? Can a residual interchange change selection of content from the receiver scene without copying the donor's answer?

The broader project asks how multimodal language models represent visual change. Phase one measures behavior, raw activation geometry, and the effects of residual interventions. These measurements provide a baseline for testing whether sparse autoencoders preserve the responses to visual edits. Independent position, color, and shape features are hypotheses to test.

## Scenes and controlled changes

Each group contains two different shapes and initially two different colors, with a third distinct color available for recoloring. Shapes: circle, square, triangle, pentagon, hexagon, star. Colors: red, blue, green, yellow, purple, orange. Centers remain at `(0.25 W, 0.5 H)` and `(0.75 W, 0.5 H)`. Radius and neutral background vary across groups and stay fixed within a group. A shape has a deterministic raster mask; orientations are fixed. Different shapes have different filled areas, which remains a limitation.

A reference side alternates across groups. For reference side left, the conditions are:

| Condition | Left | Right | Contrast |
| --- | --- | --- | --- |
| base | red circle | blue square | Reference |
| position_swap | blue square | red circle | Slot versus moved content |
| target_recolor | green circle | blue square | Local content update |
| repeated_color | red circle | red square | Shared attribute |
| nonrepeated_recolor | red circle | green square | Recoloring without sharing |
| color_binding_swap | blue circle | red square | Reassign colors while keeping shapes in slots |

The right-reference groups mirror which side gets recolored. `target_recolor` is a legacy condition name meaning the *reference object* is recolored; it is not the queried target for every question. Each color change also changes pixel values; repeated versus nonrepeated recoloring is an imperfect control for low-level color differences, not a pure intervention on an abstract binding variable.

The four question families each have two targets:

1. Position → shape: "What shape is on the left/right?"
2. Position → color: "What color is the object on the left/right?"
3. Shape → position: "Is the circle/square on the left or right?"
4. Shape → color: "What color is the circle/square?"

Every prompt requests a one-word answer. Shapes in a scene are unique, so shape-based references are unambiguous. In paired analyses, position questions preserve the slot, while shape questions preserve the named shape. A category such as "circle" is not evidence of a persistent internal object-instance identity.

## Split construction and scope

All six images and their questions remain together. Scene configurations already used in another group are rejected, preventing identical rendered scenes from appearing across groups/splits. Default splits are 120 training, 40 validation, 20 IID-test, 20 composition-test groups. The generator rejects training/validation/IID groups containing either `(red, triangle)` or `(blue, pentagon)` **in any of their six images**. Composition-test groups must contain at least one such pair somewhere among their transformations. Individual colors and shapes remain available in training; tests audit coverage for the default dataset.

A composition-test group can contain individual scenes or queried objects without an unseen composition. `contains_heldout_composition` records scene exposure. The aggregate composition-test result means *performance on held-out-composition groups*, not accuracy exclusively on unseen queried objects. Composition and IID subsets differ in shape/color frequencies. Do not call their raw difference an isolated compositional-generalization effect.

Assignments are constrained random draws, not a fully balanced factorial design. Inspect `balance_counts`, report the realized sample, and use independent dataset seeds for confirmatory follow-up. Template 1 is a wording sensitivity check using the same scenes; do not count it as an independent dataset.

## Representation extraction

For a single image at 448 × 448, Qwen2-VL uses a 32 × 32 raw spatial grid and a 16 × 16 grid after 2 × 2 merging. The adapter validates the actual processor grid and fails if it differs. Raw ordering is merge-block-major; merged ordering is raster. Coordinates and mask coverage are saved, with a direct preprocessing-order test. The slow image processor is explicitly selected to avoid default fast/slow drift.

The saved nodes are:

- `vision_premerge`: input to `visual.merger`, after the final vision transformer block and **before** the merger's own normalization/projection.
- `vision_merged`: output of `visual.merger`, in LLM embedding dimension.
- `visual_L`: image-token residuals at output of zero-based LLM block `L`, before the language model's final normalization.
- `last_L`: final input-token residual at the same block, before generating an answer.

Default blocks are `floor(depth/4)-1`, `floor(depth/2)-1`, and `depth-1`, bounded at zero and deduplicated. For the 28-block 7B checkpoint this gives 6, 13, and 27. These are measurement locations, not discovered special layers. The image prefix precedes the question, so its causal-decoder states cannot incorporate that subsequent question; language-side target information is assessed at the final prompt token.

Mathematically, each residual is a column vector $h\in\mathbb{R}^{d}$. A probe uses $z=Wh+b$, where $W\in\mathbb{R}^{K\times d}$ and $b\in\mathbb{R}^{K}$. Disk arrays store batches as rows for NumPy/PyTorch interoperability. An object's region vector is $\bar h_o=(\sum_t a_{ot}h_t)/(\sum_t a_{ot})$, where $a_{ot}$ is raster-mask coverage of token $t$. Mask-weighted pooling, not a single center patch, is primary. Center indices and all visual tokens are retained for later diagnostics.

## Behavior and descriptive analysis

For each candidate answer with token sequence $(a_1,\ldots,a_m)$, score

$$s(a\mid I,Q)=\sum_{j=1}^{m}\log p(a_j\mid I,Q,a_{<j}).$$

The prediction maximizes this score over six shapes, six colors, or two positions. These are forced-choice answer likelihoods without an EOS score or length normalization, not unrestricted generation accuracy. The tokenizer maps `pentagon` and `hexagon` to two tokens in the pinned checkpoint. Mean-token scores are saved as a sensitivity diagnostic but do not define the primary prediction. Candidate IDs, sums, margins, and predictions are all retained.

Primary behavior records include accuracy, correct-versus-best-alternative margin, and correct-versus-other-object margin. The last metric is undefined when both objects share the requested attribute; such trials are explicitly marked nondiagnostic for selection. A correct answer on those trials provides no evidence that the model selected the right object. Correct output is never labeled "guessing" from a similarity score alone.

Paired analyses record answer/prediction changes, correct-margin changes, and repeated-minus-nonrepeated recoloring effects for position→shape questions, separated by unchanged versus recolored queried object. These are paired differences within groups, not causal localization of an internal pointer.

Descriptive slot/content alignment compares region vectors in base versus position-swap images: same-slot cosine versus moved-content cosine. Absolute cosines and their difference are reported. Common directions, positional embeddings, color, shape, and background can all affect this measurement. It does not identify a unique representational decomposition or establish binding.

Behavior and alignment summaries average within each scene group, then across groups. Their percentile bootstrap resamples entire groups. Probe confidence intervals condition on the fitted probe; they do not include training-sample/model uncertainty. All bootstrap seeds and repetitions are recorded. Small groups and many exploratory contrasts warrant follow-up; no multiple-comparison significance claims are produced.

## Linear probes

Probes use raw region vectors from the vision/merger/LLM visual nodes and final-prompt vectors from each measured LLM block. Targets are side, shape, and color. Language probes are fitted separately for each question family; region probes pool the two spatial regions per image. Standardization and logistic-regression fitting use training groups only. `C` is chosen from 0.01, 0.1, 1, 10 by validation accuracy, with smaller `C` winning ties. Report every measured layer and both held-out splits; do not select a layer using test results.

Predictions, labels, trial IDs, accuracy, and macro recall over observed evaluation labels are saved. A fixed-position visual side probe is a sanity check that can exploit positional encoding. A position-question side probe can read "left/right" from text; a shape-question shape probe can read the named shape. Answer-related probes may read out impending output. None of these decodability results alone demonstrates a slot pointer, factorization, necessity, or a binding mechanism. Null-subspace and SAE comparisons are deferred.

## Residual interchange

Receiver groups and donor groups come from the same split. The cross-scene donor shares **no shape category** with the receiver; therefore receiver original answer, receiver opposite-object answer, and donor answer are distinguishable. Pairing is seeded and fixed before inspecting baseline correctness. Groups without a disjoint donor are explicitly excluded in the saved plan, not silently replaced using correctness. Both query directions are run. In particular, a composition-test receiver containing both triangle and pentagon cannot have a disjoint donor in that split, because every composition-test scene group contains at least one of those shapes. Such groups remain in observational analyses and appear explicitly in patch-plan exclusions.

At a selected block, replace only the receiver's final **prompt** token with the donor's corresponding residual. All other receiver tokens remain as computed. Teacher-forced multi-token scoring patches this same prompt position, not a candidate token. Full-vector interchange can be out of distribution. It tests an intervention on one state at one site, not necessity of an isolated feature or circuit.

Controls:

| Condition | Donor |
| --- | --- |
| identity | Same scene and same question; checks numerical/path consistency |
| same_scene_opposite_query | Receiver scene, opposite position question |
| cross_scene_opposite_role | Disjoint-content scene, opposite position question |
| cross_scene_same_role | Same disjoint-content donor, same position question |
| random_donor | Seeded random scene/query within the split; may overlap by chance |

The first-stage cross-scene test uses the **base** condition. It does not yet map intervention effects over all visual transformations. Capture and observational analysis cover all six conditions.

For cross-scene opposite-role patching, record receiver-original, selection-transfer, donor-answer, or other predictions, alongside continuous log-score changes. A selection-transfer prediction means the output is the receiver's other shape. It supports a restricted selection-transfer hypothesis when appropriate controls hold, not a unique human-readable pointer. Donor-answer predictions are compatible with content transfer. In controls where answer labels coincide, `outcome_matches` can contain multiple labels; those rates are not mutually exclusive.

Report all pairs and the subset where both unpatched baselines are correct, with denominators. Do not interpret success-conditioned results as unconditional performance. Donors can be reused, so patch uncertainty resamples connected components of the receiver/donor/random-donor graph, retaining equal weight per receiver group. If there is only one component, no confidence interval is reported. This is conservative and can leave few independent units; independent datasets/model runs remain necessary for confirmation.

## Artifact schema and provenance

- Dataset: `manifest.json` stores generator hash/config, seed, split, rendering parameters, image hashes, labels, candidate sets, composition flags, realized counts, and a content-derived dataset ID. `contact_sheet.png` is an audit aid.
- Collection `run.json`: immutable config, model revision/config, processor settings, chat template, stable tokenizer hash, layer list, precision/device/seed, code hash, package versions, platform, and Git commit.
- Collection `groups/GROUP/`: six NPZ files and `behavior.json`. NPZ keys include `grid_thw`, raw/merged coordinates, coverage masks, center indices, visual node arrays, and final-prompt arrays. No pickled object arrays are used.
- Collection `complete.json`: written last, containing the run ID and hashes of all shard artifacts.
- Patching: immutable run metadata, `plan.json` with explicit exclusions, and one checkpointed `results.json` per receiver/query pair.
- Analysis: `analysis.json` links its collection and dataset, records its own code/environment/config, lists missing groups, and contains measured results and trial-level probe outputs.

Seeded dataset generation and pair selection are deterministic. Bitwise pretrained GPU reproducibility across hardware, kernels, precision, or package versions is not claimed. One GPU/model/dataset run is not an independent replication.

## Relation to prior work

The design responds to visual symbolic/indexing and spatial-binding questions, including [arXiv:2506.15871v1](https://arxiv.org/html/2506.15871v1) and [arXiv:2603.22278v3](https://arxiv.org/html/2603.22278v3). These links identify relevant work; this implementation does not claim to reproduce their complete datasets, interventions, or conclusions. The code follows the [pinned Transformers Qwen2-VL interface](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen2_vl).

An SAE phase can later ask whether a sparse basis preserves these measured effects relative to raw representations and matched baselines. It must not treat a high feature-turnover percentage as automatic fragmentation, or a successful steering example as a uniquely correct mechanistic explanation.
