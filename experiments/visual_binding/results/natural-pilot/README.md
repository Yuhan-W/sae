# Frozen spatial transfer on COCO val2017

This pilot tests whether synthetic Motion directions predict natural changes in attention when the question switches between objects. It also tests whether the ordering of smooth key modes transfers. All 48 photographs enter the analysis regardless of the generated word. There are no color labels or end-to-end intervention outcomes here.

## Sample and capture

Selection precedes model scoring. We use 24 horizontal and 24 vertical displacements by dominant axis. Seventeen pairs of images have the same two target nouns with opposing displacements (12 horizontal, five vertical). The remaining 14 images supplement the vertical axis. The 22 category combinations recur across images. A single annotated instance can still be ambiguous, occluded or multicolored. Objects and backgrounds vary together across matched photos.

We exclude people as targets and crowd masks. Targets have area 1.2–33% of the square canvas, overlap at most 8% of the smaller mask and centroid separation at least three grid units. Images have short-to-long side ratio at least 0.62. We center on gray square padding and resize to 448 pixels before model preprocessing. Mask centroids use units of 1/16 of the padded side. Both centroids are in the synthetic training range on 33 images. Padding and the selected scene distribution may affect the spectrum.

Each image gets two equal-length prompts of the form “What color is the {noun}? Answer with one word.” Qwen2-VL uses 288 tokens, LLaVA uses 599 on 40 photos and 600 on eight. The 599-token subset gives 22.1% conditional attention explained.

Both 7B models ran on L40S. We store both final-token queries, shared visual keys after RoPE, text log partition, visual attention mass, token IDs and diagnostic logits for the final 12 blocks (Qwen layers 16–27, LLaVA 20–31). The collector checks within-image key equality and reconstructs the attention output. The largest relative errors were 1.05% and 0.49%. Local analysis verifies reconstructed visual mass. See cache.json for volume paths and shard hashes, panels.json for revisions, prompts, image and annotation IDs, and the trial files for run details.

## P0 · Frozen prediction

For mask centroids a and b, predict the query change with the frozen synthetic map
$B[\phi(b)-\phi(a)]$ where $\phi$ uses x, y and their squares standardized on the synthetic axes. The field is the product of this change with the actual image keys, scaled by the inverse square root of head width. We add it to the source visual logits and test the reverse direction with opposite sign. There is no photo-specific fit or rescaling.

Each trial reports one minus squared prediction error divided by squared error from copying the source. Columns cover query, centered score, visual-conditional attention and visual attention with text competition. For the last metric the predicted softmax retains the source text partition. We average over images, with 5,000 bootstrap draws over category combinations (seed 20261231). Negative values mean copying was better.

| Metric | Qwen2-VL | LLaVA-1.5 |
|---|---:|---:|
| Query | 6.7% | 8.1% |
| Centered score | 22.7% | 30.9% |
| Conditional attention (95% interval) | 14.7% (10.1–20.1) | 22.6% (16.1–29.9) |
| Conditional, linear only | 11.4% | 18.5% |
| Conditional, axes exchanged | 1.8% | −0.7% |
| Conditional, displacement shuffled | −2.2% | −6.9% |
| With text competition | 8.6% | 28.9% |

On the matched subset, the correct displacement beats borrowing the other photo's displacement in 17/17 pair averages for both models. Conditional results are 15.2% vs −11.5% and 23.9% vs −21.0%. The four terms improve conditional prediction but Qwen's linear predictor reaches 11.1% with text competition. Supplied mask positions make the destination preference a directional check only.

Separately, project each observed query change onto the frozen four-dimensional span. Relative to its Euclidean complement, score energy per unit query energy is 1.34× and 3.66× higher. Fisher ratios using both endpoint conditional distributions are 1.19× and 2.59×. These ratios measure sensitivity. Cross terms need not vanish. synthetic.json is a reference from existing synthetic switches.

## P1 · Spectrum

Panel B of pilot.pdf applies the original synthetic smoothness truncations to each photo's dominant-axis command. Field cosine compares the centered result to the full command. The endpoint at 128 follows by construction. Panel C compares cumulative energy in each ensemble's own key metric. For LLaVA the horizontal peak shifts from rank 12 to 5, while the vertical peak stays at 1.

For a common test metric, fit the key Gram and grid-difference Gram on one half and evaluate on the other. The two 24-image folds share no category combination, though individual nouns may recur. Keep B fixed. At eight modes, held-out horizontal energy retained (one minus relative squared field error) rises from 12.7% and 12.2% with synthetic modes to 88.4% and 88.4% with photo modes for LLaVA. Qwen moves from 64.9% and 60.5% to 78.7% and 75.5%. These are field reconstructions, without behavioral steering. Rank depends on the key ensemble. This pilot cannot isolate effects of texture, object layout and padding.

## Reproduction

From the repository root use the existing synthetic artifacts in tmp/direct (images.zip and both model NPZ files), the archived Laplace results and the original pilot ZIP in tmp/natural. To rebuild the panel, use [COCO annotations](https://huggingface.co/datasets/merve/coco/resolve/main/annotations/instances_val2017.json) as tmp/natural/instances.json, the pinned Qwen tokenizer in the Hugging Face cache and the [LLaVA tokenizer](https://huggingface.co/llava-hf/llava-1.5-7b-hf/resolve/b234b804b114d9e37bb655e11cbbb5f5e971b7a9/tokenizer.json) as tmp/natural/tok/tokenizer.json. Run the panels module with pycocotools 2.0.11. It fetches original JPEGs from the COCO S3 bucket and verifies existing ZIP members. Images and large activations stay outside version control.

Use the existing volume with Modal access. Only a fresh collection needs the collect module via Modal and the mounted model cache.

```sh
export PYTHONPATH=tmp/natural/deps:.
for module in download analyze summarize spectrum plot
do
    .venv/bin/python -m experiments.visual_binding.natural.$module || exit 1
done
```

The optional synthetic module requires the earlier LLaVA switch caches. The plot module writes pilot.pdf and pilot.png here and examples.png under tmp/natural. The examples use the first matched pair on each axis. Scores are centered per head then averaged. Each observed and predicted pair shares a symmetric scale.
