"""Position spectra and axis pairing on archived motion trajectories, without inference."""

import json
from pathlib import Path

import numpy as np

from ..llava import common as ll
from ..llava.collect import REV
from ..llava.compare_init import AXES, MODELS, NAMES

BASE = Path("experiments/visual_binding/results")
OUT = BASE / "init-kernels"
CACHE = Path("output/binding_circuit/functional-geometry")
V = ll.phi / 9
X, Y = ll.P.T
XY = X * Y / np.linalg.norm(X * Y)
ADD = (X[:, None] == X) / 9 + (Y[:, None] == Y) / 9 - 1 / 81
SUB = np.stack(
    [np.outer(u, u) for u in V.T]
    + [np.outer(XY, XY), ADD - 1 / 81 - V @ V.T, np.eye(81) - ADD - np.outer(XY, XY)]
)
np.testing.assert_allclose(SUB @ SUB, SUB, atol=1e-12)
np.testing.assert_allclose(SUB.sum(0), np.eye(81) - 1 / 81, atol=1e-12)


def inputs(model, run):
    seed = None if run == "trained" else 2026122201 + NAMES.index(run)
    if model == MODELS[0]:
        z = np.load(CACHE / f"paired-{run}.npz")
        assert json.loads(str(z["meta"]))["init_seed"] == seed
        obj = z["object_k"]
    else:
        z = np.load(f"tmp/llava-init/{run}.npz")
        info = json.loads(str(z["run"]))
        assert (
            info["panel_sha"] == ll.SHA
            and info["seed"] == seed
            and info["revision"] == REV
        )
        obj = z["obj"]
    # Keys were divided by sqrt(128) before object pooling, in both collectors.
    q = ll.decode(z["q"].view(np.uint16)).reshape(24, 81, obj.shape[2], -1, 128)
    return q, obj, seed


def center(z):
    z = z.astype(float)
    return z - z.mean(0)


def spectrum(g):
    g = (g + g.T) / 2
    w, u = np.linalg.eigh(g)
    w = w[::-1] / np.trace(g)
    u = u[:, ::-1]
    assert w[-1] > -1e-9
    # Orient a sign only. No rotation or coordinate fit to the eigenvectors.
    u *= np.sign(u[np.abs(u).argmax(0), np.arange(81)])
    parts = np.einsum("ijk,jk->i", SUB, g) / np.trace(g)
    np.testing.assert_allclose(parts.sum(), 1, atol=1e-7)
    xy = V[:, :2].T @ g @ V[:, :2]
    a, b = np.linalg.eigvalsh(xy)
    return {
        "parts": parts,
        "axial4": parts[:4].sum(),
        "mixed": parts[4] + parts[6],
        "x_axis": parts[0] + parts[2],
        "y_axis": parts[1] + parts[3],
        "balance": np.sqrt(max(0, a) / b),
        "eig": w,
        "top4": w[:4].sum(),
        "effective_rank": 1 / (w @ w),
        "modes": u[:, :6].T,
    }


def independent(q, g):
    # g is a sum over receiver positions, averaged over scenes. Keep Q heads distinct.
    u = q.transpose(1, 0, 2, 3).reshape(len(g), -1, 128)
    y = (u @ g).reshape(len(g), 81, -1).transpose(1, 0, 2).reshape(81, -1)
    return y @ q.reshape(81, -1).T


def transfer(s):
    # Each s is [target, object position], signed mean over heads.
    v = AXES @ s
    mask = (ll.P != 0).all(1)
    return np.array([np.corrcoef(a[mask], b[mask])[0, 1] for a, b in zip(v, ll.P.T)])


def summarize(model, run):
    q, k, seed = inputs(model, run)
    key = "qwen" if model == MODELS[0] else "llava"
    heads = q.shape[2] * q.shape[3]
    train = center(q[ll.FIT].mean(0, dtype=float))
    mu = center(q[ll.TEST].mean(0, dtype=float))
    gfit = 0
    for i in ll.FIT:
        z = center(k[i]).transpose(1, 0, 2)
        gfit = gfit + z.transpose(0, 2, 1) @ z / len(ll.FIT)
    learn = independent(train, gfit)
    frozen = np.linalg.eigh(learn)[1][:, -4:]
    kgram = []
    g = 0
    for i in ll.TEST:
        z = center(k[i]).transpose(1, 0, 2)
        kgram.append((z @ z.transpose(0, 2, 1)).sum(0))
        g = g + z.transpose(0, 2, 1) @ z / len(ll.TEST)
    full = key == "qwen"
    if full:
        z = np.load(CACHE / f"smooth-{run}-test.npz")
        fg = z["G"].astype(float)
        fm = z["mean"].astype(float)
    crossed = []
    borrowed = []
    joint = []
    gram = []
    qgram = []
    grid = []
    energy = np.zeros((4, 4))
    total = 0
    for i in ll.TEST:
        a = center(q[i])
        b = center(k[i]).transpose(1, 2, 0)
        s = (a.transpose(1, 2, 0, 3) @ b[:, None]).reshape(heads, 81, 81)
        crossed.append(s.mean(0))
        borrowed.append((train.mean(2).transpose(1, 0, 2) @ b).mean(0))
        energy += np.square(V.T @ s @ V).sum(0)
        total += np.square(s).sum()
        joint.append((s @ s.transpose(0, 2, 1)).sum(0))
        gram.append(independent(a, g))
        flat = a.reshape(81, -1)
        qgram.append(flat @ flat.T)
        if full:
            grid.append(independent(a, fg))
    np.testing.assert_allclose(np.trace(np.sum(joint, 0)), total)
    s = np.mean(crossed, 0)
    t = np.mean(borrowed, 0)
    pair = energy / total
    if key == "qwen":
        ref = json.loads((BASE / "functional-geometry/paired.json").read_text())[run][
            "cross"
        ]["energy_fraction"]
        np.testing.assert_allclose(pair, ref, atol=1e-7)
    elif run == "trained":
        ref = json.loads((BASE / "llava-ab/motion.json").read_text())["crossed"][
            "energy"
        ]
        np.testing.assert_allclose(pair, ref, atol=1e-7)
    if run == "trained":
        ref = np.load(BASE / "kernel-transfer" / f"{key}.npz")["cross"]
        np.testing.assert_allclose(crossed, ref, atol=2e-7)
    r = {
        "model": model,
        "run": run,
        "seed": seed,
        "pair": pair.T,
        "diagonal": np.trace(pair),
        "signed": (V.T @ s @ V).T / 81,
        "head_rms": np.sqrt(total / (16 * heads * 81**2)),
        "mean_rms": np.sqrt(np.mean(s * s)),
        "axis_corr": transfer(t),
        "within": s,
        "donor": t,
    }
    for name, h in [
        ("object", gram),
        ("matched", joint),
        ("query", qgram),
        ("key", kgram),
        ("grid", grid),
    ]:
        if not h:
            continue
        r[name] = spectrum(np.mean(h, 0))
        r[name]["per_scene"] = np.stack([spectrum(x)["parts"] for x in h])
    h = np.mean(gram, 0)
    r["object"]["frozen4"] = np.trace(frozen.T @ h @ frozen) / np.trace(h)
    assert r["object"]["frozen4"] <= r["object"]["top4"] + 1e-8
    if full:
        fitg = np.load(CACHE / f"smooth-{run}-fit.npz")["G"].astype(float)
        frozen = np.linalg.eigh(independent(train, fitg))[1][:, -4:]
        h = np.mean(grid, 0)
        r["grid"]["frozen4"] = np.trace(frozen.T @ h @ frozen) / np.trace(h)
        r["field"] = (mu.mean(2).transpose(1, 0, 2) @ fm.transpose(0, 2, 1)).mean(0)
    print(
        model,
        run,
        seed,
        r["object"]["axial4"],
        r["diagonal"],
        r["axis_corr"],
        flush=True,
    )
    (OUT / f"{key}-{run}.json").write_text(
        json.dumps(r, default=lambda x: x.tolist(), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for model in MODELS:
        for run in NAMES:
            summarize(model, run)
