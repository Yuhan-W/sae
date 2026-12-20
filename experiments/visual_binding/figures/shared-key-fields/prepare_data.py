"""Collect the values drawn by the shared-key-fields figure.

Reads results/2026-12-16-shared-key-fields and the raw per-block Gram files in
output/binding_circuit/balanced-key-fields (both read-only) and writes data.js,
a global `DATA` object. SHA-256 hashes of every input are in DATA.inputs.

fields.npz holds, for each of 48 layer-KV groups (L16-27 x 4 KV heads, in
that order), the eigen-decomposition of the patch Gram E[F F^T] (256 x 256)
split into the shared part (mean field, F_bar F_bar^T) and the varying part
(E[F F^T] - F_bar F_bar^T). `singular` holds square roots of the eigenvalues.

The raw blocks are used only for the held-out coverage matrix, which needs the
one cell the run did not save: varying top-8 modes on the other block's
shared part. The other three cells are recomputed and checked against
summary.json.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RUN = HERE.parents[1] / "results" / "2026-12-16-shared-key-fields"
RAW = REPO / "output" / "binding_circuit" / "balanced-key-fields"
INPUTS = [RUN / "fields.npz", RUN / "summary.json", RUN / "block0.json", RAW / "block0.npz", RAW / "block1.npz"]
SHOWN = 24  # L22, first KV group, as in the run's modes.png
N_MODES = 6
CLIP = 98  # percentile of |entry| used to scale each displayed mode


def split(mean, second):
    """Shared and varying patch Grams and their top-8 modes, as in analyze_shared_key_fields.decompose."""
    stable = mean @ mean.swapaxes(-2, -1)
    gram = np.stack([stable, second - stable])  # (2, 48, 256, 256)
    _, vectors = np.linalg.eigh(gram)
    return gram, vectors[..., ::-1][..., :8]


def coverage():
    """Held-out top-8 coverage: rows = basis part, columns = target part; per group, averaged over both directions."""
    blocks = [np.load(RAW / f"block{i}.npz") for i in range(2)]
    parts = [split(b["mean"], b["second"]) for b in blocks]
    out = np.zeros((2, 2, 48))
    for source, target in [(0, 1), (1, 0)]:
        _, v = parts[source]
        g, _ = parts[target]
        for i in range(2):
            for j in range(2):
                out[i, j] += ((g[j] @ v[i]) * v[i]).sum((-1, -2)) / np.trace(g[j], axis1=-2, axis2=-1) / 2
    return out


def main():
    z = np.load(RUN / "fields.npz")
    s = json.loads((RUN / "summary.json").read_text())
    block0 = json.loads((RUN / "block0.json").read_text())

    vals = z["singular"] ** 2  # (2, 48, 256)
    energy = vals.sum(-1)  # (2, 48)
    curves = vals.cumsum(-1) / energy[..., None]
    rank90 = (curves < 0.9).sum(-1) + 1
    support = [128, 255]  # mean field has <= 128 channels; centered residual <= 255

    # Recompute summary values and check them against summary.json.
    share = energy[0] / energy.sum(0)
    assert np.isclose(share.mean(), s["shared"]["share"])
    assert np.isclose(rank90[0].mean(), s["shared"]["mean_rank90"])
    assert np.isclose(rank90[1].mean(), s["varying"]["mean_rank90"])
    assert np.isclose(curves[0, :, 7].mean(), s["shared"]["top8"])
    assert np.isclose(z["cosine"].mean(), s["mean_cosine"])

    cov = coverage()
    assert np.allclose(cov[0, 0], z["held8"][0]) and np.allclose(cov[1, 1], z["held8"][1])
    assert np.isclose(cov[0, 1].mean(), s["shared_top8_on_varying"])

    modes = z["modes"][:, SHOWN, :, :N_MODES]  # (2, 256, 6), sign: peak positive
    pct = vals[:, SHOWN, :N_MODES] / energy[:, SHOWN, None]
    scale = np.percentile(np.abs(modes), CLIP, axis=1)  # (2, 6)

    data = {
        "shown": {"layer": 16 + SHOWN // 4, "kv": SHOWN % 4},
        "share": {
            "mean": share.mean(),
            "groups": share.reshape(12, 4).tolist(),  # layer x KV group
            "layers": list(range(16, 28)),
            "split": s["shared"]["split_shares"],
        },
        "curves": {
            k: (curves[i, :, : support[i]].mean(0)).tolist()
            for i, k in enumerate(["shared", "varying"])
        },
        "rank90": {"shared": s["shared"]["mean_rank90"], "varying": s["varying"]["mean_rank90"]},
        "top8": {"shared": s["shared"]["top8"], "varying": s["varying"]["top8"]},
        # coverage[i][j]: top-8 modes of part i from one block, on part j of the other block (0 shared, 1 varying)
        "coverage": {
            "mean": cov.mean(-1).tolist(),
            "min": cov.min(-1).tolist(),
            "max": cov.max(-1).tolist(),
            "chance": 8 / 255,  # expected coverage by a random 8-dim subspace of the centered 255-dim space; new to the figure
        },
        "cosine": {"groups": z["cosine"].tolist(), "mean": s["mean_cosine"], "min": s["min_cosine"]},
        "modes": {
            k: {"fields": modes[i].T.tolist(), "pct": pct[i].tolist(), "scale": scale[i].tolist()}
            for i, k in enumerate(["shared", "varying"])
        },
        "clip": CLIP,
        "example": block0["slots"][0],  # patch index of circle, square, triangle
        "design": {"layouts": 512, "blocks": 2, "seed": block0["seed"], "prompt": block0["prompt"]},
    }
    data["inputs"] = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}
    out = json.dumps(data, separators=(",", ":"), default=float)
    (HERE / "data.js").write_text("window.DATA = " + out + ";\n")
    print(np.round(cov.mean(-1), 4), np.round(cov.min(-1), 3), np.round(cov.max(-1), 3))


if __name__ == "__main__":
    main()
