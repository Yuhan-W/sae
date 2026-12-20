# RQ1 · Which spatial functions predict visual keys?

Position predicts a substantial part of how pooled moving-object keys change across layouts. Separate nonlinear functions of horizontal and vertical coordinates capture much of this signal. Several function families fit equally well at similar widths. The evidence does not identify the model's internal basis.

## Prediction on new scenes

Each number is the median held-out R² over the 48 layer and KV group combinations in Qwen2-VL-7B (L16–27, four KV groups per layer). Higher is better. The primary task predicts **changes within a scene and shape**, with all eight layouts of a group kept in one fold. A zero prediction scores zero. We used absolute image coordinates and keys after mRoPE unless otherwise indicated.

| Basis | Features | Before rotation | After rotation | Unseen moving color | Background grid |
|---|---:|---:|---:|---:|---:|
| Linear | 2 | .239 | .243 | .226 | .140 |
| Linear plus squared radius | 3 | .375 | .377 | .359 | .260 |
| Separate quadratic axes | 4 | .471 | .472 | .462 | .264 |
| Full quadratic | 5 | .472 | .473 | .461 | .263 |
| Cubic | 9 | .612 | .612 | .604 | .330 |
| Quartic | 14 | .685 | .685 | .682 | .388 |
| Separate sixth-degree axes | 12 | .685 | .685 | .677 | .446 |
| Sixth degree | 27 | .715 | .715 | .717 | .484 |
| Cosine products D4 | 14 | .679 | .680 | .679 | .333 |
| Cosine products D6 | 27 | .699 | .700 | .702 | .403 |
| Fourier F1 | 8 | .594 | .594 | .585 | .226 |
| Fourier F2 | 24 | .653 | .655 | .653 | .260 |
| Quadratic + F1 | 13 | .698 | .698 | .692 | .377 |

- Separating the two squared coordinates improves on a single radial term. Adding xy to the separate quadratic axes changes the median by only about 0.1 percentage points. At degree six, interactions add 3.0 points (paired group resampling interval 1.8 to 4.6). This comparison also changes feature count.
- Moving from linear to quadratic gains 23.0 points (21.5 to 24.5). Going from degree four to six gains 3.0 points (1.9 to 4.5). The 13-feature hybrid is competitive with 27 features. Similar fits of polynomials and trigonometric functions leave their mechanistic interpretation open.
- For P6, target-relative coordinates give .680 and mask-averaged patch features give .718. Shuffled coordinates yield −.142. The background grid has its own target and scale. Spatial variation persists even on patches with no object pixels, though contextual information can still enter the keys.
- Similar pre/post results do not remove the effects of earlier positional encoding. Changing ridge strength from .0001 to .01 gives .709 and .705 for P6, respectively, with .715 at .001.

## Shape and radial controls

To equalize position support, these fits use only the three matched radial layouts per shape, except for the midpoint check. Columns give train → test shape, with different scene groups on each side. In the original scenes the fixed object's shape also swaps. All shape transfers are therefore joint layout changes.

| Basis | Triangle → triangle | Square → triangle | Square → square | Triangle → square | Midpoint departure |
|---|---:|---:|---:|---:|---:|
| Linear | .117 | .064 | .112 | .063 | .000 |
| Quadratic | .401 | .298 | .417 | .336 | −.021 |
| Quartic | .497 | .357 | .592 | .415 | .011 |
| Separate sixth-degree axes | .565 | .418 | .668 | .488 | .099 |
| Sixth degree | .272 | .141 | .423 | .201 | .113 |
| Quadratic + F1 | .506 | .358 | .576 | .421 | .025 |

The quartic transfer penalty was 17.7 points for square tests (12.2 to 22.7) and 14.0 for triangle tests (9.5 to 18.3). Full P6 is unstable with sparse radial training, including a triangle-to-square range of .071 to .336 at the alternative ridge strengths. Separate axes transfer more reliably on these layouts. Most samples are axis aligned and the diagonal layout is limited. This design favors additive structure and cannot establish an intrinsic preference for image axes.

The midpoint check excludes every 126 px scene from training, even when centering. It scores **K(126) − [K(84) + K(168)]/2** on new groups, pooling both shapes. The prediction uses the same contrast of the predicted keys. Linear interpolation is the zero baseline. Broad trends across positions are much easier to predict than this local departure. The scores do not measure absolute midpoint accuracy.

## Reproduction and scope

Run `.venv/bin/python -m experiments.visual_binding.key_fields.analyze_key_basis` from the repository root. The [analysis](../../key_fields/analyze_key_basis.py) reuses the [key extraction](../../key_fields/analyze_key_geometry.py) and [competition archive](../2026-12-14-competition-audit/README.md). It checks archive hashes and native QK scores, regenerates the local feature cache and writes [per-group errors](errors.npz) and [metrics](metrics.json). No new model inference is involved.

- All 48 source groups (384 renders) enter exploratory four-fold cross-validation with consecutive blocks of 12. The 240 unique moving centers are disjoint across folds. Three positions per group repeat across shapes. The color check uses six folds by moving color. This does not exclude that color from other objects.
- The moving key is the 128-vector averaged with normalized pixel coverage weights over 256 visual tokens. Subtract separate within-group means across the five triangle and three square layouts from both keys and evaluated features. This defines contrasts, so absolute keys for single images are outside the estimand. The same centering applies to matched radial blocks of three. The shuffle control permutes locations once within each group and shape, using seed 2026121404.
- For pixel coordinates divided by 224 about image center, Pn includes monomials of total degree 1 through n. Axis models omit mixed powers. Dn uses products of cosines with arguments iπ(x+1)/2 and jπ(y+1)/2 for nonnegative frequencies with total order 1 through n. Fn includes sine and cosine at π(ix+jy) for nonzero integer pairs up to maximum absolute frequency n, retaining one of each sign pair. P2_D34 combines P2 with cosine products of total order 3 and 4.
- Regress each key dimension jointly on the same design. Columns use training RMS scale. Use least squares for P1 to match the earlier baseline and ridge penalty .001 times training row count for all other models. R² pools squared error and target energy across held-out rows and dimensions per KV group before taking the median. Paired intervals use 5,000 group resamples of the fixed out-of-fold errors with the same seed. They do not refit models, adjust for exploration or treat heads as independent observations.
- Background uses the per-group grid mean only when the patch is free of all objects in all eight layouts. Fit on the training group average per location and test on a separate group average, also withholding each of four row/column parity classes in turn. Require six training or two test groups per respective cell. The test folds include 254, 254, 250 and 251 cells. Center features and keys by the training-location mean only.
- In metrics, index 4 times the layer offset from L16 plus KV group identifies a key group. In errors, each condition has a denominator array and one residual sum of squares array per basis, with scene groups by KV groups (four folds by KV groups for background). No Q-dependent weighting, attention or behavior is assessed here.
