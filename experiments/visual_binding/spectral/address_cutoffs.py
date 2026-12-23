"""Held-out moving-object addresses under headwise Laplace truncation."""

import json
from pathlib import Path

import numpy as np

from ..llava import common as ll
from ..llava.compare_init import AXES, MODELS, OFF
from ..llava.compare_init import OUT as INIT
from .qwen_laplace import CACHE
from .spatial_modes import FIT, TEST, WIDTHS, decompose, phi

OUT = INIT.parent / "address-cutoffs"
P = ll.P.astype(float)
SEED = 20261231
DRAWS = 5000
SHOW = [1, 2, 4, 8, 12, 16, 32, 64, 128]


def inputs(model):
    if model == MODELS[0]:
        z = np.load(CACHE / "smooth-trained-fit.npz")
        a = np.load(CACHE / "paired-trained.npz")
        k = a["object_k"]
        q = ll.decode(a["q"].view(np.uint16))
        source = "qwen"
    else:
        z = ll.load("moments0")
        a = np.load("tmp/llava-init/trained.npz")
        assert json.loads(str(a["run"]))["panel_sha"] == ll.SHA
        k = a["obj"]
        q = ll.decode(a["q"])[:, :, :, None, :]
        source = "llava"
    ref = np.load(Path("tmp/direct") / (source + ".npz"))
    g = z["G"].astype(float)
    _, b, _ = decompose(g, z["R"].astype(float))
    # Shape: group x head x channel x reader. Truncate before averaging heads.
    mean = q[FIT].mean(0, dtype=float).reshape(81, -1)
    natural = AXES @ mean
    motion = phi[:, :2].T @ mean / 81
    u = np.vstack([natural, motion]).T.reshape(len(g), -1, 128, 4)
    coeff = (b.transpose(0, 2, 1) @ g)[:, None] @ u
    for c in WIDTHS:
        w = b[:, None, :, :c] @ coeff[:, :, :c]
        np.testing.assert_allclose(
            w[..., 2:].reshape(-1, 2).T,
            ref[f"motion/smooth/{c}"][:2],
            atol=2e-6,
            rtol=2e-5,
        )
    np.testing.assert_allclose(w, u, atol=1e-7)
    # Sum signed scores, using the Fig. 3 convention of averaging shared heads.
    keys = k[TEST].reshape(len(TEST) * 81, len(g), 128).astype(float)
    terms = np.zeros((len(keys), 128, 4))
    for j, weights in enumerate(coeff.mean(1)):
        terms += (keys[:, j] @ b[j])[:, :, None] * weights
    a = terms.cumsum(1).reshape(len(TEST), 81, 128, 4).transpose(2, 0, 1, 3)
    np.testing.assert_allclose(
        a[-1].reshape(-1, 4),
        keys.reshape(len(keys), -1) @ u.mean(1).reshape(-1, 4),
        atol=1e-7,
    )
    a -= a.mean(2, keepdims=True)
    return a, (coeff**2).sum((0, 1)).cumsum(0)


def metrics(a):
    # Pooled correlations on both coordinates nonzero, using all 81 for centering.
    y = a[..., OFF, :].reshape(*a.shape[:-3], -1, 2)
    y = y - y.mean(-2, keepdims=True)
    x = np.tile(P[OFF], (a.shape[-3], 1))
    r = (y * x).sum(-2) / np.sqrt((x * x).sum(0) * (y * y).sum(-2))
    grid = a.mean(-3)
    slope = (np.linalg.pinv(P) @ grid).swapaxes(-1, -2)
    sv = np.linalg.svd(slope, compute_uv=False)
    return np.concatenate(
        [
            r,
            np.diagonal(slope, axis1=-2, axis2=-1),
            (sv[..., 1] / sv[..., 0])[..., None],
        ],
        axis=-1,
    ), slope


def analyze(model):
    a, energy = inputs(model)
    energy /= energy[-1].copy()
    old = json.loads((INIT / f"{model}-trained.json").read_text())["natural"]
    output = {}
    for name, pair in [("natural", slice(0, 2)), ("motion", slice(2, 4))]:
        grid = a[..., pair]
        values, slope = metrics(grid)
        if name == "natural":
            np.testing.assert_allclose(values[-1, :2], old["r"], atol=1e-7)
            np.testing.assert_allclose(values[-1, -1], old["sv_ratio"], atol=1e-7)
            np.testing.assert_allclose(grid[-1].mean(0), old["grid"], atol=1e-7)
        v = np.r_[7, 15]
        draws = np.random.default_rng(SEED).integers(len(TEST), size=(DRAWS, len(TEST)))
        boot = np.concatenate(
            [
                metrics(grid[v][:, ids])[0].transpose(1, 0, 2)
                for ids in np.array_split(draws, 100)
            ]
        )
        change = np.diff(boot, axis=1)[:, 0]
        m = values.copy()
        m[:, 2:4] /= values[-1, 2:4]
        output[name] = {
            "values": values,
            "slope": slope,
            "energy": energy[:, pair],
            "by_assignment_r_8_16": metrics(grid[v, :, None])[0][..., :2],
            "change_8_16": values[15] - values[7],
            "change_ci": np.percentile(change, [2.5, 97.5], axis=0),
        }
        print(model, name, "r_x r_y relative slopes x y, sv ratio")
        print(m[np.array(SHOW) - 1].round(3))
        print("change interval", output[name]["change_ci"].round(3))
    np.savez_compressed(
        OUT / f"{model}.npz",
        addresses=a[np.array(SHOW) - 1],
        cutoffs=SHOW,
        points=P,
        test=TEST,
    )
    return output


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    result = {
        "seed": SEED,
        "draws": DRAWS,
        "fit": FIT,
        "test": TEST,
        "ranks": list(range(1, 129)),
        "columns": ["r_x", "r_y", "slope_x", "slope_y", "sv_ratio"],
        "models": {m: analyze(m) for m in MODELS},
    }
    (OUT / "summary.json").write_text(
        json.dumps(result, default=lambda x: x.tolist(), allow_nan=False, indent=2)
        + "\n"
    )
