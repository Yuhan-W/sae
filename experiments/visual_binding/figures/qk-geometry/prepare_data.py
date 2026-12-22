"""Query and key trajectories of a moving object, their PCA, and the score components of q.

Run from the repository root:
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python experiments/visual_binding/figures/qk-geometry/prepare_data.py

For each model and signal (query, pooled object key before and after RoPE; trained checkpoints),
fit PCA on the centered 81-position trajectories of the eight donor assignments, concatenated over
heads. Frozen axes are applied to the sixteen held-out assignments.
  share  held-out energy captured by each component
  points mean held-out coordinates in the first three components, rotated rigidly for display
Score components are the joint QK modes of results/joint-modes, read and not refit.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from experiments.visual_binding.llava.common import FIT, TEST, P, decode  # noqa: E402

HERE = Path(__file__).parent
JOINT = Path("experiments/visual_binding/results/joint-modes")
MODELS = [
    dict(name="Qwen2-VL", rope="multimodal RoPE",
         file="output/binding_circuit/functional-geometry/paired-trained.npz", pre="object_pre", post="object_k",
         four=dict(q=.909, post=.939)),
    dict(name="LLaVA-1.5", rope="1D raster RoPE",
         file="tmp/llava-init/trained.npz", pre="pre", post="obj", four=dict(q=.808)),
]
PHI = np.column_stack([P, P**2]).astype(float)
PHI = (PHI - PHI.mean(0)) / PHI.std(0)


def trajectory(x):
    x = x.reshape(24, 81, -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    donors = x[FIT].reshape(-1, x.shape[-1])
    w, v = np.linalg.eigh((donors @ donors.T).astype(float))
    w, v = w[::-1][:5], v[:, ::-1][:, :5]
    coef = x[TEST] @ (donors.T @ v / np.sqrt(w))
    total = float((x[TEST] ** 2).sum())
    share = (coef**2).sum((0, 1)) / total
    maps = coef.mean(0)
    stable = (maps**2).sum(0) * len(coef) / (coef**2).sum((0, 1))
    # A rigid rotation toward (x, y, curvature) sets the viewpoint and leaves the shape unchanged.
    view = np.column_stack([PHI[:, 0], PHI[:, 1], (PHI[:, 2] + PHI[:, 3]) / np.sqrt(2)])
    u, _, vt = np.linalg.svd(maps[:, :3].T @ view)
    points = maps[:, :3] @ (u @ vt)
    fit = np.einsum("spd,pj->sjd", x, PHI) / 81
    four = ((fit**2).sum((1, 2)) * 81 / (x**2).sum((1, 2))).mean()
    # Horizontal position readable from the first components, for the text.
    r2 = []
    for k in (2, 4, 8):
        wk, vk = np.linalg.eigh((donors @ donors.T).astype(float))
        c = (x[TEST] @ (donors.T @ vk[:, ::-1][:, :k] / np.sqrt(wk[::-1][:k]))).reshape(-1, k)
        t = np.tile(PHI[:, 0], len(TEST))
        r2.append(1 - float(((t - c @ np.linalg.lstsq(c, t, rcond=None)[0]) ** 2).mean()))
    return dict(points=np.round(points / abs(points).max(), 4).tolist(), share=share.round(4).tolist()), four, stable, r2


used, out = [], []
for m in MODELS:
    z = np.load(m["file"])
    used.append(m["file"])
    q = z["q"]
    signals = dict(q=decode(q.view(np.uint16)), pre=z[m["pre"]], post=z[m["post"]])
    item = dict(name=m["name"], rope=m["rope"])
    for key, x in signals.items():
        item[key], four, stable, r2 = trajectory(x)
        if key in m["four"]:
            np.testing.assert_allclose(four, m["four"][key], atol=1.1e-3)  # numbers quoted in the paper
        print(m["name"], key, "share", item[key]["share"], "four functions %.3f" % four,
              "repeatable", stable.round(2), "x R2 at 2, 4, 8:", np.round(r2, 2))
    j = np.load(JOINT / f"{m['name']}.npz")
    used.append(str(JOINT / f"{m['name']}.npz"))
    coef = j["query"].mean(0)[:, :5].T
    grid = j["grid"][:5]
    near = abs(np.corrcoef(coef, PHI.T)[:5, 5:]).argmax(1)
    signs = np.sign((coef * PHI.T[near]).sum(1))
    lam = j["eigenvalues"]
    item["joint"] = dict(
        share=(lam[:5] / lam.sum()).round(4).tolist(), side=grid.shape[-1],
        maps=[np.round(s * c / abs(c).max(), 3).tolist() for s, c in zip(signs, coef)],
        fields=[np.round(np.clip(s * g / np.quantile(abs(g), .98), -1, 1), 3).ravel().tolist() for s, g in zip(signs, grid)])
    print(m["name"], "joint", item["joint"]["share"])
    out.append(item)
np.testing.assert_allclose(out[0]["joint"]["share"][:4], [.399, .268, .160, .037], atol=6e-4)
np.testing.assert_allclose(out[1]["joint"]["share"][:4], [.558, .204, .099, .043], atol=6e-4)

(HERE / "data.js").write_text("const DATA = " + json.dumps(dict(
    positions=P.tolist(), models=out,
    sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in used}), separators=(",", ":")) + ";\n")
