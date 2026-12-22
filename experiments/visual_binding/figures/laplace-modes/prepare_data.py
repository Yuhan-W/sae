"""Collect the values drawn by the laplace-modes figure.

Reads results/qwen2-laplace and results/llava-ab (both read-only), produced by
spectral/qwen_laplace.py and llava/laplace.py through the shared estimator
spectral/spatial_modes.py, and writes data.js, a global `DATA` object.
SHA-256 hashes of every input are in DATA.inputs.

Per model and feature (x, y, x^2, y^2) of the motion query fit:
  share     score energy by within-head smoothness rank (128 ranks), pooled over heads
  isotropic the same for a head-energy-matched isotropic direction
  bands     signed held-out mean score fields summed over heads, split by rank
            band 1-4, 5-8, 9-16, 17-128; their sum is the full field
  harmonic  share of the full field's DCT-II energy at the peak grid harmonic
  smooth, gain  per-rank score energy (ranks 1-24) in smoothness and gain order,
            for motion and referent fits; smooth_iso is the isotropic reference

Nothing here is refit. Numbers quoted in the run READMEs are asserted below.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
MODELS = [
    dict(key="qwen", dir="qwen2-laplace", name="Qwen2-VL-7B", position="multimodal RoPE",
         grid=16, heads=336, blocks="16–27 of 28"),
    dict(key="llava", dir="llava-ab", name="LLaVA-1.5-7B", position="1D RoPE over raster order",
         grid=24, heads=384, blocks="20–31 of 32"),
]
BANDS = [(0, 4), (4, 8), (8, 16), (16, 128)]
PEAKS = [[1, 0], [0, 1], [2, 0], [0, 2]]
HARMONIC_KEYS = ["first_x", "first_y", "second_x", "second_y"]
README_PEAKS = dict(qwen=[3, 1, 2, 2], llava=[12, 1, 9, 2])
GAIN_PEAKS = dict(qwen=[8, 3, 1, 5], llava=[7, 2, 3, 3])
SHOWN = 24


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(m):
    run = RESULTS / m["dir"]
    d = json.loads((run / "laplace.json").read_text())
    z = np.load(run / "laplace_fields.npz")
    out = dict((k, m[k]) for k in ("key", "name", "position", "grid", "heads", "blocks"))
    mot, ref = d["motion"], d["referent"]
    share, iso = np.array(mot["share"]), np.array(mot["isotropic"])
    fields = z["motion"]  # (band, feature, row = y, column = x)
    assert fields.shape == (4, 4, m["grid"], m["grid"])
    assert list(1 + share.argmax(0)) == README_PEAKS[m["key"]]
    feats = []
    for j in range(4):
        g = mot["grid"]
        assert g["peak"][j] == PEAKS[j] and ref["grid"]["peak"][j] == PEAKS[j]
        full = fields[:, j].sum(0)
        scale = float(np.percentile(abs(full), 98))
        feats.append(dict(
            peak_rank=int(1 + share[:, j].argmax()),
            band_share=[float(share[a:b, j].sum()) for a, b in BANDS],
            band_iso=[float(iso[a:b, j].sum()) for a, b in BANDS],
            band_share_referent=[float(np.array(ref["share"])[a:b, j].sum()) for a, b in BANDS],
            # per-rank spectra, first SHOWN ranks; the isotropic reference exists for the smoothness order only
            smooth=share[:SHOWN, j].tolist(),
            gain=np.array(mot["gain_share"])[:SHOWN, j].tolist(),
            smooth_referent=np.array(ref["share"])[:SHOWN, j].tolist(),
            gain_referent=np.array(ref["gain_share"])[:SHOWN, j].tolist(),
            smooth_iso=iso[:SHOWN, j].tolist(),
            gain_peak=int(1 + np.array(mot["gain_share"])[:, j].argmax()),
            # energy beyond rank 16, drawn as one aggregate bar or cell
            smooth_tail=float(share[16:, j].sum()),
            gain_tail=float(np.array(mot["gain_share"])[16:, j].sum()),
            referent_peak=int(1 + np.array(ref["share"])[:, j].argmax()),
            harmonic=float(g[HARMONIC_KEYS[j]][j]),
            harmonic_referent=float(ref["grid"][HARMONIC_KEYS[j]][j]),
            scale=scale,
            # rounded to 4 significant digits of the display scale; values are drawn after division by scale
            full=np.round(full.ravel() / scale, 4).tolist(),
            bands=[np.round(fields[b, j].ravel() / scale, 4).tolist() for b in range(4)],
        ))
    assert [f["gain_peak"] for f in feats] == GAIN_PEAKS[m["key"]]
    # the figure states that referent fits share every smoothness peak with motion fits
    assert [f["referent_peak"] for f in feats] == README_PEAKS[m["key"]]
    out["features"] = feats
    return out, [run / "laplace.json", run / "laplace_fields.npz"]


def main():
    models, inputs = [], []
    for m in MODELS:
        o, files = collect(m)
        models.append(o)
        inputs += files
    q, l = models
    # README checks: smooth top-4 shares in Qwen, LLaVA x in ranks 9-16.
    np.testing.assert_allclose([f["band_share"][0] for f in q["features"]], [.373, .454, .328, .401], atol=6e-4)
    np.testing.assert_allclose(l["features"][0]["band_share"][2], .673, atol=6e-4)
    np.testing.assert_allclose(q["features"][0]["band_share"][2], .090, atol=6e-4)
    data = dict(
        models=models,
        bands=["1–4", "5–8", "9–16", "17–128"],
        features=["x", "y", "x^2", "y^2"],
        peaks=PEAKS,
        inputs={str(p.relative_to(RESULTS.parent)): sha(p) for p in inputs},
    )
    (HERE / "data.js").write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    for m in models:
        print(m["name"], [f["peak_rank"] for f in m["features"]],
              [[round(v, 3) for v in f["band_share"]] for f in m["features"]],
              [round(f["harmonic"], 3) for f in m["features"]])


if __name__ == "__main__":
    main()
