# Q4 A stopped before the generalization measurement

[Q4 overview](../../README.md) · [Protocol](protocol.md) · [Drawing checks](frozen.md) · [Eleven decisions](decision_status.csv) · [Shared statistical rules](../2026-12-20-causal-intervention/operations.md#a-error-accounting)

**The question remains unanswered.** Would the joint readout preserve its distance response, upper-corner deficit and anchor dependence under tilted arms and the original S0 renderer? Study A reached its first timing checkpoint, where the approved budget rule stopped the run. No main drawing block was acquired. There is no new estimate of retention, anchor dependence or drift. The December 19 observations remain restricted to their original conditions.

## What happened on the A100?

One A100 ran from 05:00:00 to 05:03:33 UTC on December 20, 2026. The scheduler recorded 213 seconds with normal exit. The scientific run status was **time_stop**. Execution ended after exactly 192 of the 63,136 scheduled calls. The 62,944 outstanding calls comprised 61,200 nonblank main calls, 1,680 uniform main calls and 64 end replays.

| Check | Planned calls | Completed | Outcome |
|---|---:|---:|---|
| Historical developmental replay | 64 | 64 | Exact stored log probabilities and margins |
| Stock scoring and capture comparison | 64 | 64 | Passed without an extra physical forward |
| Independent duplicate call | 64 | 64 | All 32 order pairs matched byte for byte |
| Main images and uniform backgrounds | 62,880 | 0 | Never entered |
| End replay | 64 | 0 | Never entered |

The stock and duplicate checks used the same 32 planned images, including four blanks, in both orders. They were reserved for verification. No control row enters a scientific estimate. The 96 paired records had matching visual hashes across orders. The GPU replay against the historical development predictions recorded a maximum affine discrepancy of 0.0 (historical replay). The separate local calculation over all 96 paired records recomputed the 15 outputs from the saved image means. Its maximum absolute discrepancy from the saved predictions was 4.902744876744691e-13 (independent affine check), below the 10⁻⁸ tolerance. None of these checks establishes stability across the full schedule.

## Why the stop was mandatory

The [approved rule](../2026-12-20-causal-intervention/operations.md#forward-counts-and-timing) counts synchronous work in the measured forward rate. The initial 192 calls took 45.674047 seconds in that clock. The latest and cumulative rates were identical at this first checkpoint, about **0.237886 seconds per physical call**.

| Component within the initial window | Seconds | Milliseconds per call | Share |
|---|---:|---:|---:|
| Synchronized model forwards | 22.531049 | 117.35 | 49.33% |
| Timed input and output path | 17.522005 | 91.26 | 38.36% |
| Remaining synchronous work by subtraction | 5.620993 | 29.28 | 12.31% |
| Total used for the forecast | 45.674047 | 237.89 | 100.00% |

Elapsed time was 208.722425 seconds, including 163.048379 seconds outside the measured window. The latter includes 123.278189 seconds of model loading. The remaining allowance for overhead was 436.951621 seconds, the larger of 180 seconds and 600 seconds less time outside the window. It is added once.

The remaining 62,944 calls at the unrounded measured rate with the 10% buffer contributed 16,470.822431 seconds. Adding elapsed time and the remaining allowance gives **17,116.496478 seconds**, about 4 h 45 min 16 s. This exceeds the 10,800-second limit by 6,316.496478 seconds. With that elapsed time and allowance held fixed, the largest admissible rate for the remaining calls was 0.146657 seconds per call. The program made the decision from counts and clocks alone.

The preflight access pattern matters. The two fresh check passes selected 64 image pairs across 30 distinct blocks. The one-block cache changed blocks on each of those selections. The [schedule reconstruction](#checking-the-stop-offline) gives 16 loads of 145 images, 24 of 37 and 24 of 7. The input path materialized 3,376 RGB images for those checks, while only 128 corresponding forwards were executed. These are logical image counts. The measured I/O category includes verification, decompression, image preparation and persistence. It cannot isolate disk latency or assign the entire stop to one cause. The main schedule would visit a block's placements consecutively. Its sustained rate was never observed. The forecast governs the decision without establishing the actual duration of an unrun study.

## What remains unknown?

The [frozen design](frozen.md#independent-samples) contains 420 full blocks and 420 separate upper-only blocks. A matched subset of 120 full blocks crosses pose and renderer. All 30,600 planned nonblank images passed the input checks. The 14,220 shifted S0 images matched direct rendering, and the 8,640 constructed symmetric images passed the mirror check. For unmodified tilted S0, only 3,360 of 17,640 matched a reflected drawing exactly. These are drawing properties.

All eleven protected contrasts remain **unassessed**. Neither parent denominator was tested. Both retention ratios, the two position gaps, the diagonal, both anchor-specific ray effects, their paired difference, both drift reductions and residual vertical drift are unavailable. The matched four-condition means and effects, sign by ray breakdown, additional readouts, behavioral summaries, raw versus clipped sensitivity and empirical bootstrap have no eligible observations. No confidence interval or zero effect can be assigned. The 10,000-resample software rehearsal used synthetic values only.

## Closure

The original ZIP contains 14 members, including one initial array archive and no main or end shard. Its SHA-256 was verified in both directions. The archive verification records 192 rows and the timing-only stop. The [independent verification](#checking-the-stop-offline) reproduced the recorded forecast. A separate gate test verified that the ZIP hash matches its receipt and called the complete-data reader with the recorded time_stop status. It raised ValueError before returning an archive. No endpoint analysis started. The [ledger](../../README.md#gpu-accounting) adds the 213-second allocation once to 42,599 seconds, yielding **42,812 actual GPU seconds**. The separate 4,543-second reserve remains unused, for 47,355 seconds including reserve within the 720,000-second ceiling.

The design permits a single allocation. No replacement job, reduced sample, alternate timing criterion or partial analysis was used. Both official evaluation layouts remain sealed. Study B stays closed. The appropriate conclusion for the Q4 synthesis is that cross-orientation and rendering generalization remains untested in the model.

## Checking the stop offline

Use the original seconds below before rounding. The first window was also the entire measured history. Its rate was $r=45.674046581/192$. The number of remaining calls was $n=63{,}136-192$. Subtract the window from elapsed time to obtain time outside the window. Apply the [shared rule](../2026-12-20-causal-intervention/operations.md#forward-counts-and-timing) once.

| Quantity | Seconds |
|---|---:|
| Elapsed time $t$ | 208.7224251341052 |
| Overhead allowance $R$ | 436.9516214468948 |
| Buffered remainder $1.10rn$ | 16,470.822431218283 |
| Forecast $P=t+1.10rn+R$ | 17,116.496478 |

The input count can be checked independently. The 64 block loads account for $16\times145+24\times37+24\times7=3{,}376$ logical images. The 64 selected pairs required 128 physical calls across both orders. The remaining 64 calls were historical replays. None qualifies as a main block.

The [status table](decision_status.csv) contains one row per planned contrast. The two upper-cell rows would have used 840 blocks each. The other nine would have used 420 each. These rows overlap by design. Every observed main-block count is zero. A missing estimate carries no sign, size or decision about generalization.

## Review and provenance

Claude CLI passed the implementation before acquisition. The first results review returned **REVISE**. The revision separated the historical replay discrepancy from the independent affine calculation and documented the actual rejection of the incomplete archive. The second review returned **ACCEPT** for the stop report. This establishes the audit trail for the stop. The model question remains open.

The reviewed text is preserved with public navigation and evidence labels in place of local file references. The offline arithmetic and provenance notes were added for this edition. The drawing note is a public excerpt. The eleven-row CSV is byte-identical to the reviewed copy.

<details>
<summary>Original records and public file checksums</summary>

The first table identifies the exact source bytes retained at review or acquisition. The source hashes refer to those records before publication edits. They cannot be checked from the relinked pages alone.

| Record | SHA-256 |
|---|---|
| Accepted stop report | `185b3c6260005fc7ea3b4259f13480c96948178fd7b7259bcff6a93b372b4d06` |
| Approved A protocol | `2914c4d73d299737a34c4f5715e308f1adc596752fdf40194384f7ee4bafcfec` |
| Shared statistical and stopping rules | `66859aad08252bed6564d4a6d4f0045c52ad29deb4ce57664cbef1f9586f1f10` |
| Drawing note | `4817e07948a83b30c4b6d8d2e776c0ddfbb25241e1197ba53f8bba7a491ce334` |
| Frozen input audit | `1840034e9295422fe09940ac56c3ba9fc863ba7559802967bef7fab52419b9f6` |
| Original timing-only archive | `d1fa04a7078bcb4ce86103e41e60827ee0ae52a23bed57df81e2f84e20be7ea0` |
| Independent timing calculation | `720b5753feeba6b8bedee5898e7bae594cb083be50b510cfa4f0081ac9ce93bb` |
| Incomplete-archive refusal check | `0dce63b86ea87e037fadb6a539db0f841819e5da74d251aa1745d5abe753b671` |
| Results review, round 1 | `67957bf8e5849887b56d8f78e4a4af5378b8e47c442db62f88383fbe83f6134a` |
| Results review, round 2 | `a6cb86a311beeccd495775608dfafa735edc67e5fc84d4ae8866b17f446464cc` |

The second table covers the files beside this report. To check a local copy, compare the SHA-256 of its exact bytes with the corresponding digest. Markdown and CSV files use UTF-8 and LF. The Git commit identifies this README.

| Record | SHA-256 |
|---|---|
| [protocol.md](protocol.md) | `aebcb240e292a21b6a9953423bae04538d72fd177e9976a44f1e616472877885` |
| [frozen.md](frozen.md) | `7f9e23c1ffebc7900a314bab98fe765cd8181db09064c08b47e4f368bb93e3f7` |
| [decision_status.csv](decision_status.csv) | `de9efc2964feea93c125efb35f4e4014c7eca09654b42b8a3cad79e5d4e67f46` |

</details>

[December 19 evidence and its limits](../2026-12-19-position-bearing/README.md) · [Study B](../2026-12-20-causal-intervention/README.md) · [Q4 overview](../../README.md)
