# Visual binding experiment plan

This working proposal predates the completed six-condition pilot. The color factorial and expanded capture below are options for future design review. All preliminary results used the six existing conditions. See [the experiment overview](README.md#preliminary-findings).

## Questions and controls

| Question | Primary comparison | Interpretation |
| --- | --- | --- |
| Does a representation track a slot or moved content? | Compare the same grid coordinate and the corresponding coordinate on the moved object after a position swap. Keep the shape reference fixed and separately test shape-to-color (answer unchanged) and shape-to-position (answer changes). | The fixed layout can separate moved content from slot. Absolute horizontal position, relative side, and scan order coincide in this layout. |
| Does recoloring produce a reusable change direction? | Compute paired residual differences in the edited object, unedited object, and background. Train a change direction on one set of scene groups and test across shapes and slots. | Direction consistency measures reuse under the tested interventions. Angle, norm, and performance against matched controls matter. |
| Does sharing a color change shape selection? | Cross two colors independently on the left and right of a fixed shape pair. Score fixed side-to-shape queries in all four cells. Analyze the correct-versus-other-shape margin and the residual interaction. | The interaction removes additive single-side color effects. It can also reflect other nonlinear responses to recoloring. Head and region evidence is needed to connect it to selection. |
| Where does query-conditioned information emerge? | Compare the two targets within each scene, then compare fixed wording across altered scenes and test on a second prompt template. | Wording, target content, and answer changes are recorded separately. Text-only decoding and same-scene query swaps alone have limited interpretability. |

For colors A and B, hold the object masks, positions, background, question and shape answer fixed. With residuals as column vectors, the interaction is

$$
\delta_{\ell,t} = h_{\ell,t}(AA) + h_{\ell,t}(BB) - h_{\ell,t}(AB) - h_{\ell,t}(BA).
$$

For the behavioral margin, use the mean of the two diagonal cells minus the mean of the two off-diagonal cells. Keep all four cells in one group. Report each cell and repeat across different color pairs, shapes, and sides. A general color-swap additivity test needs exact matched single-side edits leading from the same starting scene to the two-sided edit. The four-cell design provides such a path for the A/B swap.

A later layout subset can separate absolute position from relative side by translating both objects together. Testing ordinal position calls for an additional object with target coordinates held fixed. These layout results are outside the initial fixed-slot claim.

## Dataset and pilot

- Use 448 × 448 rendered scenes, two distinct shapes per core group, and the pinned Qwen2-VL-7B-Instruct checkpoint in BF16. Use fixed anchors and match the untouched pixels within each color quartet. Keep a constrained and audited palette, background and layout.
- Start with roughly 20 complete development groups. Test generation, token alignment, resume, and behavior. Include standalone objects to check recognition, plus dual-object baselines to check side queries. Review results by shape, color, position, prompt family, and candidate token length before freezing the generator. Decide whether any categories require different renderings before inspecting held-out effects.
- Target 200 scene groups after design review. Retain the proposed 120/40/20/20 allocation for training, validation, IID test, and composition test, subject to achievable coverage. Keep all variants and prompt templates for a base scene in the same split. Balance the counts of shape pairs, color pairs, edit directions, and answer categories where constraints permit. Publish realized counts and coverage gaps.
- Audit image hashes across splits, exact unchanged pixel masks, changed pixels, lookup labels for each query, and candidate and foil availability. Hold out color–shape assignments across all rendered variants of the development splits. On the composition test, record whether the queried object contains a held-out pairing and report that subset separately.
- Freeze generator/manifest version, seed, splits, model revision, tokenizer, capture schema and analysis contrasts before the formal run. Choose the dense subset before inspecting formal effects, from train/validation groups, stratifying over the available shapes, colors and edit directions. Use whole groups, never isolated successful trials. Keep accuracy filters out of capture.

## Capture once, analyze repeatedly

| Artifact | Full run | Dense development subset |
| --- | --- | --- |
| Inputs and behavior | Expanded token IDs, attention mask, actual position IDs, referent spans, candidate token IDs and sequence log probabilities, grid order and masks, pair labels and model/runtime provenance | Same |
| Text residual and attention outputs | Embedding residual and all 28 LLM block outputs at the final prompt token and all tokens of annotated referent spans. Store per-head slices at the input of attention output projection at those same positions and record the head order. A prompt may have multiple referent spans. | All text positions for residual and attention outputs |
| Vision residual | Last vision block and merger output, plus full LLM image-token grids at zero-based blocks 2, 6, 13, 16, 18, 21, 24 and 27. Store the shared visual prefix once per image after checking the prompt template and causal alignment. Retain the complete background grid. | Full image-token grids at all LLM layers. A few intermediate vision blocks can also provide region means as a first localization pass. |
| Attention routing | Head-output vectors suffice for the initial head screen. | Record selected query rows over all valid keys, including text. Validate any explicit row reconstruction against a reference forward on a small batch. |

Store activations at native BF16 precision in a format with explicit dtype, tensor shape, token ordering and layer metadata. Use FP32 for analysis and report any storage conversion. Keep unpublished raw artifacts and model weights on Modal Volumes. Estimate storage again after fixing the number of variants, prompt positions and dense-subset size. The previous 40–50 GB estimate assumed the six-image baseline and is sensitive to the extra variants and text positions. Benchmark GPU-to-host copying, serialization, Volume commit time, and peak GPU memory with representative batches. Keep per-group integrity checks and a single active writer per run.

## Analysis and head validation

1. Report base recognition, task accuracy, correct-versus-foil margins, and answer stability. Shared-color answers are ambiguous for a color-based selection check. For same-coordinate visual differences, compare edited object, unedited object, inter-object area and far background.
2. Report layerwise paired-difference norms and cosine alignment of differences, and separate same-slot and moved-content comparisons. Fit centering, PCA, whitening or probes on training groups only and evaluate with group-level aggregation. Include raw geometry and paired held-out checks. A reused direction does not establish an independent feature or a position pointer.
3. Estimate a target-slot direction with training data and validate cross-shape/wording transfer. For each layer/head use $W_{O,j}\,\Delta z_j$, where $W_{O,j}$ contains the columns of the fixed output projection belonging to head $j$. Rank heads on validation by paired changes in write direction and score margins. Check routing on the dense subset and retain a comparison with attention concentrated on background or special tokens.
4. Freeze the head shortlist and compare targeted interchange with identity, same-role and same-layer matched controls. Where donor and receiver have disjoint candidate content, score the receiver's original answer, the receiver's other object, and donor content separately. Reuse cached donors and rerun receiver computation downstream of the intervention. Report both margin and answer changes. Distinguish individual effects from any jointly tested head effect.
5. Report uncertainty across groups, accounting for shared donors. Keep the poor-behavior cases visible. Treat the pilot geometry and head search as exploratory evidence. The initial analysis establishes a reference for future SAE experiments. Train an SAE on the unpooled tokens of an explicitly chosen node with dataset and token-sampling provenance.

## Release sequence

1. Review this plan and the Modal adapter locally.
2. After authorization to submit tasks, prefetch weights on CPU, generate the baseline pilot remotely, and collect one group to verify CUDA, candidate scoring, activation geometry and durable checkpoints. Use the GPU report and checkpoint file sizes to set a measured budget. A separate small baseline run can exercise patching and CPU analysis.
3. If a revised design is adopted, implement and locally validate its generator, token metadata and capture schema. Smoke-test those additions on GPU, audit the pilot and freeze the run specification.
4. Submit bounded collection batches. Analyze captures remotely and submit causal runs after fixing the selected sites.
