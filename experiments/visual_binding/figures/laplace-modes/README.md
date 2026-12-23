# Laplacian mode comparison figure

Source: [`../../results/qwen2-laplace/`](../../results/qwen2-laplace/) and [`../../results/llava-ab/`](../../results/llava-ab/) (read-only), produced by `spectral/qwen_laplace.py` and `llava/laplace.py` through the shared estimator `spectral/spatial_modes.py`.

| Page | Claim | Data |
|---|---|---|
| `laplace-modes.html` (landscape, 1760 px) | (a) In Qwen2-VL-7B and LLaVA-1.5-7B the motion query directions for x, y, x², y² give held-out score fields whose DCT peak is the lowest harmonic of the matching axis. (b) In the within-head smoothness order (Rv = λGv) Qwen draws all four from the smoothest ranks (peaks 3, 1, 2, 2); LLaVA draws y and y² from ranks 1–2 but x and x² from ranks 9–16 (peaks 12 and 9; 67% and 47% of score energy in 9–16). (c) In gain order every feature peaks within the top eight ranks in both models (Qwen 8, 3, 1, 5; LLaVA 7, 2, 3, 3). Referent fits agree with motion fits. | `laplace.json` (`motion` and `referent`: `share`, `gain_share`, `isotropic`, `grid`); `laplace_fields.npz` (`motion`: rank-band × feature signed fields) |

Rebuild:

```sh
python3 prepare_data.py
WIDTH=1760 ../render.sh laplace-modes/laplace-modes.html
```

Paper versions, used in `reports/spatial-representations/` (Section 5.1 and the spectral appendix): `paper-fields.html` draws a and b, `paper-gain.html` draws c, both with larger text and no outer margin. They are generated from `laplace-modes.html`; edit that page, not these.

```sh
sed 's/<body>/<body data-part="fields">/' laplace-modes.html > paper-fields.html
sed 's/<body>/<body data-part="gain">/' laplace-modes.html > paper-gain.html
WIDTH=1176 ../render.sh laplace-modes/paper-fields.html
WIDTH=412 ../render.sh laplace-modes/paper-gain.html
cp paper-fields.pdf ../../../../reports/spatial-representations/figures/modes-smoothness.pdf
cp paper-gain.pdf ../../../../reports/spatial-representations/figures/modes-gain.pdf
```

`prepare_data.py` asserts the smoothness and gain peak ranks and the band shares quoted in both run READMEs, and that every DCT peak is the expected harmonic for motion and referent fits. SHA-256 hashes of the inputs are in `DATA.inputs`.

Suggested caption:

> **Spatial readout fields in two VLMs.** (a) Score fields of query directions fitted to object motion, on held-out keys, with their parts from key ranks 1–4 and 9–16: each axis is read by its lowest-frequency field in both models. (b) By smoothness (R v = λ G v), LLaVA draws its horizontal features from ranks 9–16, Qwen from ranks 1–4. (c) By score gain, every feature peaks in the top eight ranks of both models. The models also differ in encoder, grid, depth and training data.

Numbers not printed in the figure: DCT peak shares in (a) Qwen 48, 43, 29, 26%; LLaVA 54, 88, 20, 73%. In Qwen the rightmost token column scores high in every map, a boundary effect not removed here.

New to this figure, not in the run outputs:
- Band shares for ranks 1–4 and 9–16, sums of the saved per-rank arrays.

Conventions:
- The page loads `figure.js` (drawing) and `figure.css` (layout). One row per feature; column heads are written once. Panel labels are a few words; findings go in the caption.
- Score fields: slate-blue to raspberry diverging ramp (`#23507c`, `#9bb4d2`, `#f5f5f3`, `#dba2b5`, `#992d59`, Lab interpolation). Each full field is divided by its 98th-percentile absolute value and clipped; its two band maps use the same scale. Signs are those of the fitted direction. The percentage under a band map is that band's share of score energy.
- Spectra (b, c) are heat strips, one per model: Qwen2-VL on top in a violet ramp (`#f6f5fc` → `#5446b8` → `#231a63`), LLaVA-1.5 below in a saffron ramp (`#fdf6ec` → `#e0892b` → `#7a3c06`), Lab interpolation. Hue marks the model; depth marks the score energy per rank on a power scale (exponent 0.75) that saturates at 50%, shared by the whole figure. Ranks 1–16 are one cell each; the grey number after each strip is the total share in ranks 17–128 (per rank it never exceeds 1.1%, so those cells would be blank). The peak cell of each strip prints its value in percent.
- In (b), brackets under the strips mark ranks 1–4 and 9–16, matching the band maps in (a).
- Referent fits are not drawn; `prepare_data.py` asserts they share every smoothness peak with the motion fits.
- Schibsted Grotesk for text, KaTeX for feature symbols.

Not shown:
- Per-rank values beyond rank 16 (only their total is printed), the isotropic reference, the nested pooled-readout scan and cumulative curves; see the run READMEs.
- Band maps for ranks 5–8 and 17–128 (their shares sum with the shown bands to 100%).
