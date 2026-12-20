# How do native writes come to match later visual keys?

The largest rise in last-token alignment occurred at L19–20. Direct visual input accounted for much of the L19 increment, but that increment also favored an incorrect destination. At L20–21, the referring word supplied a large positive contribution and the MLP added a further target-specific component. L21 image input opposed the average score contrast while supporting the correct answer.

![Alignment, signed components, downstream reader sensitivity and removal](alignment.png)

## Natural differences

On the same image we subtract the center-question run from each peripheral-question run. The referring position is the final token of the named shape. The later position is the last prompt token. We record the actual increments after each BF16 residual addition. For each target T and center S, let each reader's effective key contrast be the difference in mean keys over the two binary footprints, including key rotation, inverse query rotation and score scaling. The readout is the mean target-minus-center visual score over the 168 last-token query heads in L22–27. Attention mass and answer margins are separate measurements.

**Fixed direction.** At the end of L21, differentiate that readout with respect to the target prompt's last-token state. Hold this per-trial gradient fixed and project earlier native differences onto it. These signed increments telescope exactly apart from numerical rounding. They measure geometry in a common frame, not the effect of editing the earlier layers. The gradient is evaluated at the target run, unlike the earlier center-based steering experiment.

| Last-token layer | End cosine | Image OV | Referring-word OV | Other text OV | MLP | End projection |
|---|---:|---:|---:|---:|---:|---:|
| Entry to L16 | .337 | — | — | — | — | .969 |
| 16 | .374 | +.254 | +.062 | −.028 | −.096 | 1.161 |
| 17 | .385 | −.013 | +.154 | −.009 | +.015 | 1.309 |
| 18 | .371 | −.014 | +.329 | −.033 | −.036 | 1.554 |
| 19 | .465 | +1.057 | +.023 | −.098 | +.071 | 2.607 |
| 20 | .521 | −.199 | +.737 | +.215 | +.377 | 3.737 |
| 21 | .519 | −.579 | +.785 | +.264 | +.723 | 4.929 |

Source terms reconstruct weighted values through the output projection. Actual branch totals include rounding. Averaging per-destination shares of the final projection gives 19.7% [19.1, 20.3] at entry, 59.0% [57.9, 60.1] from attention, and 21.4% [20.2, 22.5] from MLP. The direct word, image and remaining text shares are 42.5%, 10.2% and 6.3%. These signed shares are neither explained variance nor causal percentages. The L21 projection increased while cosine plateaued because the state difference also grew.

**Local derivative.** Pull each reader contrast back through subsequent blocks to immediately after the attention or MLP addition. Multiply by that branch's observed difference. These estimates include downstream transformations, so they cannot be summed across layers. Independently, the direct identity-skip calculation uses only each reader's RMSNorm and Q projection. No identity skip crosses from a referring token to the last token.

| Site | Full-path attention | Full-path MLP | Attention advantage over wrong target | MLP advantage over wrong target |
|---|---:|---:|---:|---:|
| Ref 13 | −.021 | .043 | −.008 | .005 |
| Ref 14 | .373 | .026 | .087 | .000 |
| Ref 15 | −.030 | −.040 | −.015 | .003 |
| Last 16 | .073 | .022 | −.020 | .048 |
| Last 17 | .050 | .015 | −.007 | .020 |
| Last 18 | .040 | .058 | −.134 | .055 |
| Last 19 | .395 | .102 | −.142 | .072 |
| Last 20 | .530 | .258 | .164 | .036 |
| Last 21 | .543 | .723 | .233 | .289 |

At L14 the referring-token attention effect was .373 [.297, .452]. The L19 image effect was .439 for the true target and .577 for the wrong one. L21 MLP had the largest late target advantage, .289 [.272, .305]. With only direct skips its estimated effect was .659. Earlier relay importance is compatible with weak direct end-token alignment.

**Controls.** Keep the measured writes and the target run's query Jacobian fixed. Change the downstream key contrast only. The mean L21 cosine was .519 for matched keys, .301 for a cyclic wrong destination, .373 for the same positions in a separately drawn scene, and .499 after exchanging the two other objects while holding source and destination fixed. Matched minus cross-scene was .146 [.119, .174]. Matched minus distractor swap was .020 [.014, .027]. The latter keys were themselves similar (cosine .965). Cross-scene draws change multiple object properties and sometimes background. Neither control cleanly identifies an object-identity code. The wrong destination can differ in distance and direction.

## Removing actual writes

Rank heads on development scenes by mean local signed effect for the true minus the cyclic wrong destination. Select four referring-word writers (L14 H0, H8, H13 and L15 H25) and eight last-token writers (L18 H25, L20 H0, H2, H22 and L21 H15, H18, H19, H20). Head numbering starts at zero. The largest held-out differences are L21 H18 (.376), H19 (.234) and H20 (.127). The set was tested jointly. A positive difference can include a less negative effect than the wrong control.

During ordinary target prompts, subtract the measured destination-minus-center increment from the live branch output, leaving later computation free. For each layer the selected heads are summed after output projection. The projected edit removes the component of that sum along the local gradient in residual space. It can extend outside individual head output spans. Orthogonal controls match the norm separately for every trial, layer and branch. They do not match the natural activation distribution. The three random head controls match layer counts but not energy. The same readout defines alignment and QK evaluation, so the more independent checks are actual probability and answer changes.

| Removed on 24 held-out scenes | QK gap | Attention gap (pp) | Answer gap (logits) | Correct /72 |
|---|---:|---:|---:|---:|
| None | 2.604 | 9.02 | 9.69 | 72 |
| Four referring writers | 2.284 | 9.14 | 8.28 | 72 |
| Eight last-token writers | .542 | 3.23 | 6.02 | 72 |
| Aligned part of eight last-token writers | .897 | 4.45 | 6.80 | 72 |
| Orthogonal control for those writers | 2.601 | 9.03 | 9.68 | 72 |
| Last-token MLP aligned part | 1.510 | 6.45 | 8.16 | 72 |
| Last-token MLP orthogonal control | 2.603 | 9.01 | 9.70 | 72 |
| All last-token attention differences | .356 | 1.47 | .27 | 42 |
| Word-to-last contributions | .469 | 2.46 | 2.21 | 64 |

Against layer-matched random heads the eight writers cost 3.16 [2.89, 3.45] answer logits. Against matched orthogonal subtraction the aligned OV and MLP components separately cost 2.88 [2.70, 3.06] and 1.54 [1.41, 1.67]. Removing the aligned image component across L16–21 increased answer margin by .39, yet removing the entire image difference reduced margin by 2.18. The remainder matters.

### Follow-up on 24 additional scenes

These conditions were chosen after the first analysis. Positive costs indicate a reduction relative to no edit. Results concern the same four-slot shape-to-color distribution.

| Removed | QK cost | Attention cost (pp) | Answer cost (logits) |
|---|---:|---:|---:|
| L19 visual | .714 | 1.14 | 1.77 |
| L20 visual | −.161 | .05 | −.21 |
| L21 visual | −.611 | −1.74 | .93 |
| L19 word | .015 | −.03 | .03 |
| L20 word | .657 | .70 | 1.16 |
| L21 word | .935 | 2.16 | 1.32 |
| L19 MLP | .127 | .30 | .19 |
| L20 MLP | .339 | .41 | .64 |
| L21 MLP | .737 | 1.72 | 1.11 |

L21 visual removal increased the score gap by .611 [.554, .667] and attention gap by 1.74 pp while decreasing answer margin by .93 [.75, 1.11]. The aggregate score is insufficient to explain behavior. Jointly removing the aligned parts of the eight last-token writers and L16–21 last-token MLP reduced answer margin by 4.91 [4.60, 5.22] versus matched orthogonal edits. Top-1 stayed 72/72. Removing their full differences reduced accuracy to 51/72.

## Reproduction and checks

Qwen2-VL-7B-Instruct, seed 2026121502. Groups 0–11 for discovery, 12–35 for measurement and removal, 36–59 for the follow-up. All 60 scene specifications were distinct. Fixed four-object layouts, three destinations per scene. Native answers were 96/96 in each test set. Intervals resample 24 scenes together with their three destinations 10,000 times. Comparisons are exploratory. Ties use candidate order (three for all last-token attention removal and one for full joint removal). Zero-edit candidate logits differed by at most .25 under BF16 batching. Relative errors were below .93% for suffix replay, 1.58% for head summation versus rounded residual writes, and .89% for separate reader-layer gradients versus their joint calculation. Both comparison runs had final log-stream timeouts after entrypoint completion. All expected rows were received.

Run the three GPU drivers in order, then the CPU analysis. The final static chart uses the local data-visualization skill. The removal driver gained an optional plan-builder argument for the follow-up after the first run. Its default is the original plan.

```sh
.venv/bin/modal run -m experiments.visual_binding.circuits.writer_alignment
.venv/bin/modal run -m experiments.visual_binding.circuits.writer_removal
.venv/bin/modal run -m experiments.visual_binding.circuits.writer_followup::follow
.venv/bin/python -m experiments.visual_binding.circuits.analyze_writer_alignment
.venv/bin/python -m experiments.visual_binding.circuits.plot_writer_alignment
```

[Metrics](metrics.json) stores mean and percentile bounds in that order. Removal triples are QK gap, attention gap in percentage points and six-color target-minus-center logit margin. [Matrices](matrices.npz) averages over the 24 measured scenes only. Direct maps have destination × writer layer (16–21) × writer head × reader (L22–27 then head). Full-path head_via maps have reader layer × destination × writer layer (13–21) × writer head. [Group arrays](groups.npz) include discovery scenes and omit the two largest matrices. Per-scene versions of these remain in the local output cache. Source splits apply to last-token writes only. Use the first five components for local branch comparisons and the fixed anchor for cumulative accounting. [Raw outcomes](rows.json.gz) include scene layouts, model metadata, hashes and per-trial logits.

[Measurement](../../circuits/writer_alignment.py) · [Interventions](../../circuits/writer_removal.py) · [Follow-up](../../circuits/writer_followup.py) · [Analysis](../../circuits/analyze_writer_alignment.py) · [Plot](../../circuits/plot_writer_alignment.py)
