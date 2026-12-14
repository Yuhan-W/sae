# Can two learned directions compose to steer video motion?

**Handoff · 2026-12-12 · Proposed pilot.** No Wan run, implementation, timing or outcome is implied by this plan. The current request covers planning only. The first runnable milestone is Pilot A. Treat B and C as conditional follow-ups. Keep this study independent of the ongoing visual binding and Koopman experiments.

## What a new session should do first

1. From the repository root, read [AGENTS.md](../AGENTS.md), this file and `git status --short`. Preserve existing work, including untracked files. Use English for project artifacts and column vectors in formulas.
2. Implement under `experiments/video_motion_plane/`. Put raw data in `data/video_motion_plane/`, run artifacts in `runs/video_motion_plane/<run_id>/` and a small, versioned summary in the experiment's `results/<run_id>/`. These paths are proposed. There is no Wan launcher in this plan.
3. Start on CPU. Build the manifest, render a single mirrored example group, inspect masks and trajectories, and test the estimator on known synthetic features. Verify that permuted labels and a position-only feature fail the appropriate controls. Save the exact invocation for each stage.
4. When authorized to run A, prepare weights on CPU, then benchmark one warm group on one GPU. Check the cost projection before scaling. Finish analysis on CPU. Report the decision at the end of A with actual costs and links to the artifacts. Only proceed to further stages within the scope authorized in the new session.

## Motivation and claims

In the [visual binding experiment](../experiments/visual_binding/results/2026-12-05-spatial-axes/README.md), two final-token query directions estimated from cardinal displacements composed to redirect color retrieval toward held-out corners. The [native-motion test](../experiments/visual_binding/results/2026-12-06-native-query-translation/README.md) also measured natural query changes. Transfer that experimental logic to a frozen video DiT. Fit fresh axes in Wan. The VLM weights and final-token convention do not transfer.

Separate three claims. A measures whether internal features of **noised rendered videos** encode motion that generalizes to unseen combinations. B asks whether an edit affects **free generation** along cardinal directions. C tests whether adding the two frozen edits produces the predicted **change relative to a matched unedited video**. Successful A alone supports decodability. A successful edit can still be a position-dependent template. Test transfer across starting points before claiming a reusable motion representation.

## Model and resource envelope

- Use [Wan2.1-T2V-1.3B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) first. Resolve and record the immutable revision, package versions, scheduler configuration, VAE normalization, attention backend, actual layer indexing and token order before collecting. Verify the expected 30 blocks and 12 heads against the loaded model. Run inference with gradients disabled and BF16 where supported, with FP32 statistics. Cache the text embedding and encoded clean clips.
- One A100 80 GB, batch size one initially. Start at 832 × 480, 33 frames, 16 fps. For free generation use 24 scheduler steps, CFG 6, no prompt expansion and a fixed empty negative prompt. These are pilot choices. Record the actual scheduler timesteps and sigmas. T2V fixes the initial noise across edits, **not the initial image**. Measure first-frame drift. Consider [Wan2.1-I2V-14B](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers) only as a separately budgeted extension if this confound dominates.
- Follow the CPU download, persistent cache and checkpoint conventions in [Modal notes](../experiments/visual_binding/MODAL.md). Create an isolated Wan environment and separate run/cache paths. The binding launcher runs Qwen. For NYU, see [Cloud Bursting](../experiments/visual_binding/README.md#cloud-bursting-execution) and verify the current allocation. Release GPU resources before CPU analysis.
- Proposed cumulative limits: A 1.5 GPU-hours, A+B 2.5, A+B+C 5.5. Earlier rough estimate for the full pilot was USD 20–25 with overhead. Neither timing nor price has been measured here. Recheck [current prices](https://modal.com/pricing) and apply the authorized cap. Include warm-up, retries and decoding. Estimate A from measured encoding time per clip plus four hooked forwards and I/O, B/C from end-to-end seconds per decoded clip. Record peak VRAM and disk use. If a stage will exceed its limit, stop at a whole group, mark partial, and report what fits. Do not tune on test data or silently drop controls to fit.

## A · Geometry without full sampling

**Scene.** Render a single matte colored sphere over a lightly textured plane under a fixed, orthographic overhead camera. Save lossless frames, per-frame masks, centers and camera parameters. Use a simple deterministic CPU renderer for the initial pilot if Blender is slow. No occlusion, bounce, collisions or camera drift. Keep texture and lighting stationary. Check that every sphere remains fully visible. Use this identical prompt for all directions and colors:

> A single ball rolls smoothly across a lightly textured tabletop. Overhead view, stationary camera, continuous shot.

**Splits.** Root seed 20261212. Generate independent streams for scene parameters, noise, permutations and bootstrap. Store the realized seeds. Each group shares appearance, midpoint, speed, noise and text across all conditions. Vary color, radius, texture and midpoint across groups. Use balanced mirrored midpoints, including held-out midpoint regions. Vary total travel distance between 80 and 144 pixels, balancing speed across signs and axes. Positive x is screen right and positive y is screen down.

| Groups | Conditions per group | Clips | Purpose |
|---|---|---:|---|
| 00–15 | static, left, right, up, down | 80 | fit |
| 16–19 | same five | 20 | choose site and noise level |
| 20–27 | same five plus four diagonals | 72 | locked evaluation |

Total 172 clips × 4 noise levels = 688 conditional DiT evaluations, excluding smoke checks. For frame index $f=0,\ldots,32$, use $p_f=m+(f/32-1/2)v$. Here $v\in\mathbb R^2$ is total displacement in pixels over a fixed duration, proportional to velocity. Static clips stay at midpoint $m$. Normalize diagonal vectors to the same travel distance as cardinals. Opposite movements reverse the same path and intersect at the middle frame. This removes midpoint cues but endpoints still reveal direction. Include a small diagnostic with matched endpoints and different starts, and compare single middle-time features with full-clip features. Record extra evaluations separately.

**Noise and hooks.** Use deterministic VAE encodings. Verify Wan's latent normalization and flow convention against the installed pipeline. Target noise fractions 0.25, 0.50, 0.75 and 0.90. For the flow convention $z_\sigma=(1-\sigma)z_0+\sigma\epsilon$, pass the corresponding model timestep, recording the exact mapping. Share one noise tensor within group across conditions. Check hooked versus unhooked predictions, finite statistics and the mapping from frames to temporal VAE bins. One latent time bin can encode several frames.

Collect block-output residuals and self-attention Q after Q normalization and before rotary embedding as the primary candidates. Verify the hook captures the intended tensor. Collect K and attention output as secondary diagnostics if affordable. Pool on device. Avoid materializing full attention matrices or storing dense activations for all layers.

- **Primary:** middle latent-time object-region mean, using fractional mask coverage on the actual token grid. Compare with a fixed center-of-path crop. Include a mask-only baseline to detect motion leaking through the pooling rule.
- **Secondary:** global mean, tracked object mean over time, and time-resolved features at a shortlisted block. Preserve the difference between a shared channel direction and a direction defined on a whole spatiotemporal grid. For dense diagnostics stream sums or rerun selected sites.
- **Baselines:** identical centered fit on noised latent features using matched support, plus a time-resolved raw-latent baseline, a position-only predictor, and within-group label shuffles. A raw latent baseline that already solves a task limits conclusions about computation inside the model.

**Fit.** At each candidate site and noise level, subtract the group's static activation. Stack differences as columns of $H\in\mathbb R^{D\times N}$, with corresponding displacements in $V\in\mathbb R^{2\times N}$. Fit on training groups only.

$$
 B=HV^\top(VV^\top)^{-1},\qquad
 \widehat v=B^+\Delta h .
$$

Check rank, singular values, axis cosine and off-axis leakage. Choose one primary site by lowest cardinal validation vector error normalized by travel distance. Freeze the site, preprocessing and axes before evaluating diagonals. Report angular error, quadrant accuracy, signed gain and relative vector error. Count near-zero predictions as failures and disclose the threshold. Compare predicted activation changes $Bv$ to measured changes separately from decoding. Bootstrap whole groups and show the eight individual group results. Repeat selection inside the permutation baseline.

**Proposed A gate.** Require positive cardinal gains for both axes, at least 24/32 correct held-out diagonal quadrants, median diagonal angular error below 30 degrees and an advantage over shuffled and matched raw-input baselines on the primary metric (relative vector error). Treat these as pilot decisions, not significance claims. If the raw input is already at ceiling, record that ambiguity. Inspect matched-endpoint results before attributing success to velocity. If only a dense template works, label it accordingly.

## B · Can a single block redirect free generation?

Use separate calibration seeds 3100–3103. First verify that the neutral prompt produces a trackable object. Use all seeds and retain failures. At the selected block, use the two axes from A. Choose a deployable support before sampling. Either broadcast a channel vector over video tokens or use a predeclared fixed local region around the expected start. Ground-truth future masks are unavailable during generation. Label any use of an unedited reference trajectory as reference-guided. Do not infer local controllability from an oracle mask.

Use a zero-edit replay to check numerical agreement. For a unit screen direction $u$, add $sBu$, rescaled to a fixed fraction of the baseline feature RMS on edited tokens. Start with 0.05 and 0.15 RMS. Test both signs of each cardinal axis, using the same initial noise and applying the same rule to both CFG branches. Edit one block during the first six of 24 denoising steps. Record overlap with the noise levels that worked in A. A different window is a separate calibration if budget permits. Freeze the strength by cardinal paired gain subject to quality checks. Four baselines plus two strengths × four directions × four seeds give 36 clips before technical checks.

**Proposed B gate.** For each axis, opposite edits should shift background-corrected displacements in the expected order for at least three of four seeds. Inspect quality and first-frame drift. If the sphere changes identity, the camera pans, or tracks fail frequently, report the failure and stop before C. A direction that predicts motion may have little causal effect.

## C · Locked composition test

Use eight fresh seeds 4100–4107, each with 13 clips: one unedited, four cardinal, four diagonal, two opposite random controls and two opposite rank-one controls. Total 104 clips. Balance the control diagonal pair across seeds. Use equal travel norms for $u$, combine the original signed axes before scaling, and match edit norms at injection. Use the leading singular component of B for rank one, log degeneracies and compare controls on corresponding diagonal trials. Fix prompt, sampler, noise and strength. Save every output.

Track the ball and estimate global background motion outside its mask. Score the paired change in background-corrected displacement relative to the unedited clip. Report both component signs, angular error, along-axis gain, orthogonal error, absolute trajectory, background drift and first-frame appearance/position changes. Compare each diagonal response to the sum of its cardinal responses with the actual injection coefficients. Count missing, duplicated, deformed, static and untrackable objects separately and include failures in success-rate denominators. Show per-seed results and uncertainty. Test whether unedited early activations predict final trajectories as a separate transfer check, using only information available at that step.

## Handoff artifacts and reading

Save a run manifest, environment and code fingerprint, split and seed tables, per-group atomic shards with checksums, frozen axes and selection record, per-trial predictions, failures and resource log. Resume only compatible shards. For A produce a layer-by-noise validation heatmap and held-out projection plot with true and predicted vectors. For C produce a synchronized nine-panel comparison for the preselected seed 4100 with a link to all seeds. Record negative results and exact rerun commands. Update this plan's status or link to the run summary when work begins.

- [Does Physics Live in the Activations? Appendix C](https://arxiv.org/pdf/2610.03154) tested left-to-right steering on Wan2.1 **I2V-14B**, reporting a benefit from full-resolution directions and failure of pooled steering. Its block and scale are model-specific. This T2V pilot changes the checkpoint, task and estimator.
- [Motion by Queries](https://research.nvidia.com/labs/par/MotionByQueries/index.html) and [QWERTY](https://arxiv.org/abs/2607.01869) motivate investigating self-attention Q and measuring identity drift. Existing motion interventions limit broad novelty claims.
- [Observer and object motion](visual_change_questions.tex) is a possible later extension. First establish fixed-camera composition.
