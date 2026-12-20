# B · Can a visual edit change the answer?

[Results](README.md) · [Decision appendix](decisions.md) · [Shared statistical rules](operations.md#b-error-accounting) · [Study A](../2026-12-20-generalization-stop/protocol.md)

> **Archived protocol · December 20, 2026.** Study B is complete. The prospective text below records the design before measurement. The strict lower bound of +0.01 log odds applies to both development polarities and all four new calibration cells. See the [observed controls](README.md#did-the-controls-work) for the decisions.

## What would count as an answer?

A linear predictor can recover some reach margin from a frozen image representation. Does replacing visual content at language block 6 change what is decodable at the last prompt position of block 24? Does the answer then move toward reachable for a longer arm or a closer button? We test these questions separately. The two edit families can give different answers.

**Priority 1.** Use local, measured, same-context changes. Replacing a vector with a natural counterpart gives a known counterfactual at the edited positions. A full visual replacement, a final-position transplant and a restoration of that position help distinguish a local write that misses the signal from an answer that hardly reacts to a transmitted change.

The earlier dev study found opposite average signed slopes for length and distance. An order-averaged preference for Yes on only 1 of 56,640 recent images concerned one wording. It cannot establish saturation across prompts. We retain continuous scores for every scene.

## Design fixed before outcomes

Use 90 new S0 groups. Each of the 15 length and margin cells has three independent groups on each horizontal button side. Index the cells by increasing length, then increasing margin. Visit them in the separately seeded execution order. Angles, colors and widths are drawn once per group. All edits and orders of one group stay together.

- Draw the pin's horizontal offset uniformly from the integers −3 to 3 and the vertical offset from −8 to 8. This horizontal range is disjoint from the two official designs by construction. Sample up or down and a bearing of 24°, 36°, 48° or 60° from the vertical, independently and uniformly. Sample the arm's integer bearing uniformly among those with 60° to 170° separation from both button rays. Keep geometry, width, palette, background, text and candidate order fixed within each write pair except for the intended edit.
- Start from receiver $R$ at length $L$ and distance $d$. The four natural donors $D$ are longer, shorter, inward and outward, each by 16 px. Length changes hold the button fixed. Distance changes keep the arm and ray fixed. The two edits with positive margin change are longer and inward. The other two have negative sign. Use both signs even when the correct answer stays the same. Equality counts as reachable.
- Reflect the reference button across the vertical through the pin to obtain the arc image at the same margin. Both centers must be in opposite image halves and each at least 12 px from the image midline. Even for an edited radius of 56 px the smallest possible horizontal clearance from the midline is $56\sin24^\circ-3>19.7$ px. Check eligibility on all 90 groups before scoring and retain both directions in every group. Apply the dot-half probe without the reach preamble. It tests horizontal image grounding. It does not establish pin-relative knowledge. Keep all groups regardless of their original predictions.
- Use the full P1 reach schedule from the original builder, two positive and two negative templates, each in both listing orders. Apply every reach condition to all eight rows. The dot-half probe has two orders. Score the two capitalization variants of each candidate via log-sum-exp over unique token sequences. Prespecify row keys down to group, receiver, donor, condition, draw, template and order.

The attempt-zero planning roster from seed 2026122001 has 81 distinct arm angles and 19, 24, 19 and 28 groups at the four ray bearings. Independent angle draws keep replicates exchangeable within a stratum. This is a mixture. No angle-specific inference is planned. Check the final inventory against eligible prior training and diagnostic inputs before release.

## What is written?

Use zero-based post-block residual columns, 256 visual cells on a 16 by 16 raster. A cell spans 28 px on each axis. Map the mask independently through each row's actual image indices. Capture $R$ and $D$ with identical prompt tokens and layout. For each selected cell $j$ define $\delta_j=h^6_j(D)-h^6_j(R)$. Write all selected positions together. Cache only the exact prompt row for that pair in memory. No visual substitution across prompts.

**Arm support.** Take the union of cells with changed total S0 arm-mask coverage, positive intersection with either 8 px tip disk, or any changed RGB pixel of the paired edit. **Button support.** Take the union of cells with positive receiver or donor button-mask coverage and any changed RGB cell. First reject differences outside the filter-expanded footprint of the edited object. Sum the full-resolution byte masks per cell before comparing coverage. Use strict positive area for the disk intersection.

The last RGB rule revises the old distal rule. On the exact attempt-zero roster of 180 planned arm edits, eight would each have missed one changed cell, 67 pixels in total. The union covered all changes. It may include a shaft edge as well as the tip. The estimand is the measured content of this support, with all contextual information carried there.

| Condition | Intervention and purpose |
|---|---|
| R and D | Unpatched receiver and natural edited image. These define the baseline, natural change and source states. |
| M | At block 6 overwrite the support with its paired donor states. This is the primary local write. |
| V | Subtract the same increments from the receiver. This reverse control may be off the natural activation distribution. |
| L | Relocate the increments one-to-one to background cells outside the union of both objects' and base masks and the source set. Preserve the 28 px pin-radius bin for every vector. |
| Q1, Q2, Q3 | Draw independent isotropic unit vectors in 3,584 dimensions for each cell and draw. Match each cell's increment norm. Average the three effects within the group. |
| G | Replace all 256 image states with the natural donor’s block-6 image states. Text after the image can already carry receiver information from earlier layers. These text states are left untouched. |
| T | Run the receiver clean through block 24 and transplant just the final prefix state from M, leaving every other position at its receiver value at that layer. |
| C | Run M, then restore only the final prefix state at block 24 to the receiver value. Later layers can still read other changed positions. |
| Two identities | Independently overwrite live self-states and replay captured self-states at the selected sites and the last prefix position. Both must reproduce the receiver exactly. |
| Blank | Independently capture two identical background-only inputs with the same prompt. Replay their own zero increments on the parent support. Require zero shift exactly. |

These are 12 conditions per directed row in addition to the natural inputs and blank captures. For relocation use the cell-center distance to the pin, binned by the floor of distance divided by 28. Within each bin minimize total squared distance to the clockwise quarter-turn of the source centers about the pin, using sorted raster indices, a frozen assignment implementation and saved destinations. No destination may overlap either scene's foreground. Use the same assignments in both arc directions. Every mapping on the attempt-zero roster had a complete match. Recheck the assignment after any required duplicate redraw. If a full assignment is impossible, stop before scoring. Do not draw again to repair a relocation. Preserve the intended norms before casting, record realized norms after bf16 and reject any nonfinite value or silently missing hook. For overwrites use the captured donor bits directly. Use FP32 for additive increments and cast once.

**Late answer sensitivity.** On the unpatched receiver only, add or subtract a generic Yes direction at the final prefix output of block 24. Normalize the difference between the arithmetic means of the two Yes and the two No rows of the frozen output weight matrix. Fix its sign as written. Run both natural donors, the receiver and both local writes before the bias pair. For each family, template and order let $u_e=h^{24}_{\mathrm{last}}(M_e)-h^{24}_{\mathrm{last}}(R)$. Use the common norm

$$
a=\sqrt{(\|u_+\|_2^2+\|u_-\|_2^2)/2}.
$$

This explicitly matches the change that actually arrives after a local write. The natural donor shift can be much larger. Also record the natural donor norms, both individual local norms, and the realized norms after casting. A zero scale stays zero. Do not increase it. The paired signs cost 32 calls per group. Use half the plus-minus difference in Yes-minus-No log odds with no semantic sign, averaged within polarity and family. The generic direction is a calibration aid. It acts through subsequent blocks, without directly editing logits.

## Scores and paired contrasts

Let $f(X)$ be a geometry prediction or an answer score for condition $X$. For each edit family define the group effect

$$
D_f(X)=\frac{1}{2}\sum_{e\in\{+,-\}}s_e\,[f(X_e)-f(R)].
$$

Here $s_+=1$ and $s_-=-1$. For the natural effect use $X_e=D_e$. Use the same rule for control contrasts. For dot-half, average the two directed changes, with sign positive for a left donor and negative for a right donor.

1. **Block 6.** Use the original Phase 1 image-mean level predictor trained on radial edits for length writes and the arm-trained predictor for radial writes. Report the frozen parent and joint as secondary measurements. They are never substituted for a failed predictor. On raw states a local write changes the linear prediction by $w^\mathsf{T}\sum_{j\in S}\delta_j/256$ before rounding. Verify the identity using the realized post-write states. This is a delivery check.
2. **Block 24.** Use the archived opposite-family level coefficients of `final_reach_24`. For template $t$ and order $o$, compute $z_{to}=w_t^\mathsf{T}h^{24}_{\mathrm{last},to}+b_t$. The final position is the last unpadded generation-prefix token. Average the two order predictions within a template, clip that level at ±64 px, then average the four template predictions equally. Apply the same level convention at block 6. No polarity sign enters either geometry prediction. Save raw values, orders, templates, clipping counts and raw sensitivity. Do not average hidden states across templates first.
3. **Answer.** For each template clip the fixed-orientation log odds for each order to ±20 and average the two. Then difference against the receiver. For reach, multiply by +1 for positive wording or −1 for negative wording and average the two templates within each polarity. Keep polarities separate. For dot-half use Left minus Right. An exact order-averaged tie yields Yes or Left before mapping to truth. Preserve raw logits, case mass, original choices, both single orders and ties. Accuracy, threshold crossings, the odd and even components of M and V, and the pooled semantic mean are descriptive.

## Decision rules

Use the [shared inference rules](operations.md). All thresholds below are prospective diagnostic choices. A group-wise contrast with a natural response always uses the same group's natural change. Never divide by an individual group's estimated effect.

| Check | Evidence required for the stated interpretation |
|---|---|
| Dot-half control | On all 90 groups require natural both-endpoints accuracy above 0.5, a positive natural donor-directed change, M above one quarter of that change, M above L and mean Q, a negative V, and a positive donor-half accuracy gain of M over R. Use lower or upper bounds as appropriate. If it fails, preserve every measured effect but withhold a working-pipeline interpretation of a weak reach response. |
| Delivery by family | Natural block-6 change must be positive and M must carry more than half of it by lower bounds. Otherwise a weak response is unresolved at the local support. Report G and the quarter-share comparison. |
| Block-24 transfer by family | Require a positive natural change. Test M against both +25% and −25% of that change. A lower bound above +25% and M exceeding L, mean Q and V support specific positive transfer. An interval strictly inside both limits supports a small signed response on this probe. Report a resolved reversal separately. Other patterns stay open. |
| Reach response by family | Require the local effect to be positive at both polarities and to exceed L and mean Q with negative V at each polarity for a specific margin-aligned shift. Require the dot and delivery checks for this interpretation. Always report a direct signed effect, including a reversal, even if a control fails. |
| Small mean reach response | Both polarity intervals must fit strictly inside ±0.01 log odds per 16 px edit. Report ±0.005 and ±0.02 only as sensitivity. Include absolute changes, quantiles and positive and negative tails because cancellation can hide large individual changes. |
| Late sensitivity | Require the lower bounds on the generic raw Yes odd response to exceed **+0.01** at each dev polarity and in all four fresh family-by-polarity cells. An effect above zero but below the practical margin cannot show adequate late sensitivity. A miss leaves the cause of any weak reach shift unresolved. Continue the fixed diagnostic if integrity and timing pass. |

A resolved sign and a small magnitude can coexist. Do not call an interval overlapping a threshold a negative finding. Mark the affected weak-effect or transfer interpretation open if more than 5% of the contributing levels in any relevant condition are clipped, or the raw analysis changes the classification. Report loss of sensitivity separately from sign reversal.

## What would the causal evidence support?

- If the local block-6 signal is weak but G moves the downstream probe, the pattern is consistent with a local support that missed distributed information or needed a wider context. A change in G alone does not identify which positions carried it.
- If delivery succeeds but the block-24 change is demonstrably small, the change is weak on this particular frozen projection. Compare the full visual replacement and the output. Another token, layer or nonlinear code may still carry it.
- If specific transfer succeeds and the local answer shift is small, test the two final-position effects. For each aligned answer $Y$, the identity $Y(M)-Y(R)=[Y(M)-Y(C)]+[Y(C)-Y(R)]$ is exact. Compare $Y(T)-Y(R)$ with $Y(M)-Y(C)$. Their difference describes context dependence. If both final-position effects are small at both polarities and the dot-half, delivery, specific block-24 transfer and generic Yes sensitivity checks pass, the result supports weak signed answer sensitivity to this transmitted change despite sensitivity to a generic answer push at the matched scale. Opposing large terms imply cancellation. Do not localize an isolated defect in the answer head.
- A specific reach effect with little readable block-24 transfer is evidence of a response missed by this probe. A specific shift with successful transfer supports a causal effect of the imposed state change. Check both against the natural edits and G. Even concordance cannot establish that the model normally computes reach from margin, that the direction is uniquely necessary, or that any transfer is exclusively mediated by the last prefix token.

Show paired local-minus-full and local-minus-natural changes together with the two constituent responses, also by edit sign. If local and full visual writes move in opposite directions, or the local shift greatly exceeds the natural change, investigate the discrepancy as a possible consequence of mixing states. Do not promote an isolated local effect to evidence of natural behavior.

This study does not implement the confirmatory length-hybrid or position branches. It omits fitted write directions, dose sweeps, donor-copy shortcuts, full natural hybrids and mirrored intervention runs. The claims exclude compositional reasoning, pin-relative preservation, predicted-write efficacy, and mirror generality. No official gate is consumed or relaxed.
