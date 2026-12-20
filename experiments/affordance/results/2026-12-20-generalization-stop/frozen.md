# Q4 A input freeze

[Stop report](README.md) · [Approved plan](protocol.md) · [Shared rules](../2026-12-20-causal-intervention/operations.md) · [Unassessed comparisons](decision_status.csv)

This record describes the local input checks on December 20, 2026, before model inference. The question is whether changing pose and rendering preserves the upper-corner loss, the contrast between anchors, and the drift of two fixed distance readouts. No estimate from the model appears here.

## Independent samples

The design crosses 15 length and margin cells with two horizontal sides and two tilt signs. Every stratum supplies seven full and seven additional upper-only drawings. Replicates zero and one of the full draws receive all four condition variants. The paired variants supply no additional independent drawings. The seed integers are 2026122011 for scene parameters, 2026122012 for balanced visits and 2026122013 for inference resampling. The generator appends the cell, side bit, vertical tilt bit, sample type, replicate and attempt to the first seed.

| Source | Distinct blocks | 8–15° | 16–30° | 31–45° | Unique nonblank schedule entries |
|---|---:|---:|---:|---:|---:|
| Full, tilted S0 | 420 | 147 | 170 | 103 | 15,120 |
| Additional upper, tilted S0 | 420 | 157 | 178 | 85 | 2,520 |
| Four-way subset of full, three extra views | 120 reused | 44 | 54 | 22 | 12,960 |

The largest-angle band includes only 10 of the 15 cells among full drawings, 10 in the additional upper sample and 8 in the matched subset. The cell counts in the audit identify each eligible comparison. A gradient by angle also changes length and margin coverage.

## Collision screen

The history reconstruction was restricted to allowed training, development and diagnostic inventories. The 540 B drawings contributed only input identities to the collision index. No B endpoint or sign entered eligibility. These covered 128,070 direct geometries and RGB fingerprints including 540 eligible B inputs. The geometry index also included 1,890 earlier mirror records. Reflected RGB was checked against the 2,970 source images from the eligible base inventory. No official layout was opened, enumerated, generated or scored.

Both sample sources underwent the same screen across all 36 placements at both poses and both renderers. All 144 records per accepted block were checked, including unscored counterfactuals. The selection log records seven attempt-zero collisions with preceding inputs. Each replacement used attempt one for the entire block. Selection depends only on inputs. All tied renderer pairs, repeated checks and uniform controls were retained as assigned.

## Raster evidence before scoring

The 120,960 accepted candidate records passed the geometry, occlusion, boundary, centroid, fixed-mask, button matching and transport checks in the raster audit. Among 30,600 scheduled images the smallest empty border was 13 pixels, the largest button-centroid error was 0.155265 pixels and all 20,400 radial edits changed only the button. There were 19,980 transported placements. The rigid steps were exactly 28 pixels laterally and 30 to 47 pixels vertically.

| Comparison on scheduled images | Identical RGB and masks | Comparisons | Largest changed RGB area per image |
|---|---:|---:|---:|
| Tilted S0 vs direct S0 | 17,640 | 17,640 | 0 px |
| Horizontal S0 vs direct S0 | 4,320 | 4,320 | 0 px |
| Tilted S0 vs reflected opposite-tilt S0 | 3,360 | 17,640 | 96 px |
| Horizontal S0 vs reflected S0 | 960 | 4,320 | 368 px |
| Both symmetric conditions vs constructed mirror | 8,640 | 8,640 | 0 px |
| Matched tilted symmetric vs tilted S0 | 960 | 4,320 | 96 px |
| Matched horizontal symmetric vs horizontal S0 | 960 | 4,320 | 368 px |

The two direct comparisons include the canonical positions. Their shifted subsets alone matched in 11,340 of 11,340 and 2,880 of 2,880 cases. Raw S0 can differ under reflection even though integer transport reproduced its own direct render. The analytic mirror flips tilt sign, height and ray. Reversal of a ray alone keeps the pose fixed.

## What the checks establish

The screen established eligibility before scoring. The roster contained 840 independent blocks. The 120 matched blocks were already part of the full sample. The 30,600 nonblank entries describe the main schedule, of which zero were acquired for analysis. Fresh verification calls stayed outside the sample.

Two implementations agreed on the resampling indices and counts across 18,000,000 entries, including reused source windows. They shared a seed. This checks the resampling design only. There were no empirical bootstrap estimates. The [provenance record](README.md#review-and-provenance) identifies the frozen audit and the [shared rules](../2026-12-20-causal-intervention/operations.md#fixed-inputs) identify the coefficient bank.
