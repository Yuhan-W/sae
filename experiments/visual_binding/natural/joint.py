"""Vary only the key ensemble in the archived motion joint spectrum."""

import hashlib
import json

import numpy as np
import torch

from ..spectral import joint_modes as jm
from . import spectrum as sp

OUT = sp.OUT.parent / "joint-ensemble"
N = 8


def photo_fields(model):
    manifest = json.loads((sp.OUT / "cache.json").read_text())
    gs, _, folds = sp.gram(model)
    mean = 0
    for i in range(48):
        path = sp.ROOT / model / f"{i}.npz"
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == manifest[model][1][str(i)]
        )
        k = sp.decode(np.load(path)["k"]).numpy() / 128**0.5
        mean = mean + (k - k.mean(1, keepdims=True)).astype(float) / 48
    return gs, mean, folds


def field(u, m):
    directions = u.reshape(len(u), len(m), -1, 128).sum(2).transpose(1, 2, 0)
    f = (m @ directions).sum(0).T
    side = int(np.sqrt(f.shape[1]))
    return f.reshape(len(u), side, side)


def evaluate(u, gu, t, g, b):
    z = t @ gu.T
    gt = jm.apply_g(t, g)
    cross = z.T @ (gt @ u.T)
    pred = (z.T @ z) * (u @ jm.apply_g(u, g).T)
    held = np.array(
        [
            (2 * np.trace(cross[:k, :k]) - pred[:k, :k].sum()) / (t * gt).sum()
            for k in range(1, N + 1)
        ]
    )
    alignment = jm.span(u, b, g)
    return {
        "held": held,
        "canonical": alignment["canonical_cosines"],
        "top5": alignment["canonical_top5"],
        "coverage": alignment["coverage"][3],
        "coverage5": alignment["coverage"][4],
    }


def compare(a, b, g):
    ag, bg = jm.apply_g(a, g), jm.apply_g(b, g)
    s = a @ ag.T
    t = b @ bg.T
    d = a @ bg.T
    w = np.linalg.solve(np.linalg.cholesky(s), d)
    w = np.linalg.solve(np.linalg.cholesky(t), w.T).T
    return {
        "cos": d / np.sqrt(np.outer(s.diagonal(), t.diagonal())),
        "canonical": {
            str(k): np.linalg.svd(w[:k, :k], compute_uv=False) for k in range(1, N + 1)
        },
    }


def run(model, key):
    gs, m, folds = photo_fields(key)
    q, _, g, gt, mt = jm.inputs(model)
    q = q.reshape(24, 81, -1).astype(float, copy=False)
    q -= q.mean(1, keepdims=True)
    x = q[jm.ll.FIT].reshape(648, -1)
    t = q[jm.ll.TEST].reshape(-1, x.shape[1])
    del q
    phi = jm.ll.phi.T
    b = phi @ x.reshape(8, 81, -1).mean(0) / 81
    np.testing.assert_allclose(
        b, np.load(f"tmp/direct/{key}.npz")["motion/smooth/128"], atol=1e-6
    )
    res = {"folds": folds, "query_sha": hashlib.sha256(x.tobytes()).hexdigest()}
    maps = {}
    syn = jm.OUT / f"{model}.npz"
    old = np.load(syn)
    for label, h in [
        ("synthetic", g),
        ("photo", gs.mean(0)),
        ("halfA", gs[0]),
        ("halfB", gs[1]),
    ]:
        lam, u, gu = jm.fit(x, h)
        if label == "synthetic":
            np.testing.assert_allclose(lam, old["eigenvalues"], atol=1e-7, rtol=1e-6)
            signs = np.sign((u * old["directions"]).sum(1))[:, None]
            u *= signs
            gu *= signs
            np.testing.assert_allclose(u[:N], old["directions"][:N], atol=1e-6)
            ref, refg = u, gu
        else:
            # Orient only, never reorder or rotate.
            signs = np.sign((ref * gu).sum(1))[:, None]
            u *= signs
            gu *= signs
        traj = (t @ gu.T).reshape(16, 81, -1)
        mean = traj.mean(0).T
        corr = jm.cosines(mean, phi)
        row = {
            "energy": lam[:N] / lam.sum(),
            "corr": corr[:N],
            "four": (corr[:N] ** 2).sum(1),
            "repeatable": (mean[:N] ** 2).sum(1) / (traj[:, :, :N] ** 2).sum(1).mean(0),
        }
        if label in ("synthetic", "photo"):
            maps[label + "_query"] = mean[:N].reshape(N, 9, 9)
            maps[label + "_syn"] = field(u[:N], mt)
            maps[label + "_photo"] = field(u[:N], m)
            if label == "synthetic":
                np.testing.assert_allclose(
                    maps[label + "_syn"], old["grid"][:N], atol=1e-6
                )
            row["test_syn"] = evaluate(u, gu, t, gt, b)
            row["test_photo"] = evaluate(u, gu, t, gs.mean(0), b)
        else:
            test = gs[int(label == "halfA")]
            row["test_photo"] = evaluate(u, gu, t, test, b)
            row["baseline"] = evaluate(ref, refg, t, test, b)
            row["comparison"] = compare(ref[:N], u[:N], test)
        if label == "photo":
            for name, h_eval in [("synthetic", gt), ("photo", gs.mean(0))]:
                res["compare_" + name] = compare(ref[:N], u[:N], h_eval)
            for tag in ["query", "syn", "photo"]:
                res["cos_" + tag] = jm.cosines(
                    *(
                        maps[p + "_" + tag].reshape(N, -1)
                        for p in ["synthetic", "photo"]
                    )
                )
        res[label] = row
        print(
            model,
            label,
            np.round(row["energy"][:5], 3),
            np.round(row["test_photo"]["held"][3], 4),
            flush=True,
        )
    np.savez_compressed(OUT / f"{key}.npz", **maps)
    (OUT / f"{key}.json").write_text(
        json.dumps(res, default=lambda a: a.tolist(), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    for model, key in zip(jm.MODELS, ["qwen", "llava"]):
        run(model, key)
