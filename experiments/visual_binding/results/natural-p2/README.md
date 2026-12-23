# Natural-image confirmation · P2

[Protocol](protocol.md) · [Paired effects](effects.json) · [Controls](summary.json) · [Figure](confirmation.pdf) · [Panel metadata](panels.json)

## Sample and provenance

The [pilot](../natural-pilot/README.md) used val2017. The confirmation uses [COCO train2017 annotations](https://huggingface.co/datasets/merve/coco/resolve/main/annotations/instances_train2017.json) and original train2017 JPEGs on the COCO S3 bucket. All 148 pilot and confirmation source JPEGs have distinct digests. This rules out exact file overlap between the study splits. The images could have appeared in pretraining.

The preparation prefilters for at least two non-person, non-crowd annotations larger than 3,000 pixels, then applies the original target, overlap, displacement, aspect and equal-token-length tests. For each category combination and axis, consider up to 24 shuffled candidates of each sign. Sort eligible matches by displacement cosine minus 0.08 for each in-range photo. Prioritize distinct combinations per axis and never reuse an image. Two contact-sheet queues (36 then 24 pairs per axis) were visually screened by the assistant before running either model. The screening list records retained row indices and candidate IDs. Some labels remain subjective. No output-based exclusions were made.

Of 120 candidate pairs, 50 were retained, 25 per axis. These cover 41 noun combinations, 30 absent from the pilot. The closest pair to the cosine threshold of −0.6 was −0.945. This is a deliberately strong reversal control. The borrowed displacement may also differ in length. Both targets fall in the synthetic coordinate range on 97/100 photos, compared with 33/48 in the pilot. Compare the directions of effects across panels cautiously.

## Analysis

Each model receives two equal-length questions per photo. Frozen coefficients use differences in standardized x, y, x², y² at the two mask centroids. The control substitutes the paired photograph's coefficients while keeping the current queries, keys and questions as the prediction context. Measure both directions relative to copying the source. Negative explained fractions mean an increase in squared error. Score is centered by visual patch mean. Conditional attention renormalizes over visual tokens. The final column includes competition from text at the source partition. No answer edits or color accuracy tests.

The JSON vectors for prediction follow query, centered score, conditional attention, full visual attention. Paired effects use equal image weights with whole noun-combination clusters resampled. The x and y subsets denote dominant axes. The new-combination subset is an exploratory check added after screening. Shared and varying components use the [pilot attribution definition](../natural-pilot/attribution.md) with 99 other images per shared estimate. Bootstrap intervals on those components condition on the computed templates. The score ceiling is an in-sample fit with four coefficients per image. It does not predict unseen answers. The plot shows paired mean predictions, mean attention contributions with 95% cluster intervals, and a least-squares decomposition of centered score energy.

## Reproduction

Use the original pilot environment and frozen tmp/direct artifacts. Set NATURAL_PANEL=p2 for P2 collection and analysis. Keep downloaded images, panel archive and activations under tmp/p2. The inherited name pilot.zip inside this directory is just the collector's input filename. The panel digest identifies the specific run.

```sh
export PYTHONPATH=tmp/natural/deps:. VECLIB_MAXIMUM_THREADS=4 NATURAL_PANEL=p2
M=experiments.visual_binding.natural
# To regenerate the input archive, place the annotations in tmp/p2/instances.json.
.venv/bin/python -m $M.confirm --screen
.venv/bin/python -m $M.confirm
# For existing volume shards, use the checked-in cache manifest.
for module in download analyze attribution summarize report_p2
do
    .venv/bin/python -m $M.$module || exit 1
done
```

Original [collection run](https://modal.com/apps/cnwangyuhan/main/ap-5d0AmdERulMd1HTNbyyfk8) used the collect module with L40S only. The manifest module records inputs and remote file hashes after a new collection. The model, prompt tokens, CUDA device, library versions, attention reconstruction error and panel SHA are recorded in each shard. Pilot and confirmation share the same model revisions and analytical routines.

## Confirmation results

[All matched pairs](pairs.pdf) · [Pair values as fractions](pairs.csv)

| Measure | Qwen2-VL | LLaVA-1.5 |
|---|---:|---:|
| Actual conditional attention explained | 11.62% | 21.89% |
| Borrowed displacement | −9.49% | −22.12% |
| Paired improvement, percentage points (95% interval) | 21.12 (18.01–24.40) | 44.02 (36.36–52.56) |
| Pair wins (horizontal, vertical) | 49/50 (25, 24) | 50/50 (25, 25) |
| Four terms vs linear only, percentage points | +1.94 | +1.75 |
| Relative score gain | 1.23 | 3.46 |
| Relative Fisher gain | 1.00 | 2.48 |
| Frozen score explained | 20.60% | 29.41% |
| Per-photo descriptive ceiling | 46.77% | 49.75% |

Both models won all 36 pairs with category combinations absent from the pilot. Both query difference contrasts had positive cosine on all 50 pairs. The conditional attention interaction was positive for both models even though the varying-only mean was close to zero for Qwen. Qwen's Fisher interval includes one. Including competition with text also reduced Qwen's four-term advantage over linear to −0.90 percentage points. Results support conditional prediction and selective score gain. They do not show universal Fisher amplification or causal sufficiency on photos.
