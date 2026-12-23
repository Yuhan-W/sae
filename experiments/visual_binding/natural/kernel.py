"""Functional decomposition, metric transfer and visual conditional responses."""

import json

import numpy as np
import torch

from ..geometry.matched_qk import ADD
from ..spectral import joint_modes as jm
from . import spectrum as sp
from .joint import photo_fields

out = sp.OUT.parent / "kernel-transfer"
phi = jm.ll.phi
p = jm.ll.P
xy = p.prod(1).astype(float)
xy /= np.linalg.norm(xy)
l = phi[:, :2] @ phi[:, :2].T / 81
a = phi[:, 2:] @ phi[:, 2:].T / 81
m = np.outer(xy, xy)
P = np.stack([l, a, m, ADD - 1 / 81 - l - a, np.eye(81) - ADD - m])
np.testing.assert_allclose(P @ P, P, atol=1e-10)
np.testing.assert_allclose(np.trace(P, axis1=1, axis2=2), [2, 2, 1, 12, 63])


def gram(q, g):
    return q @ jm.apply_g(q, g).T


def axes(h):
    return np.linalg.eigh((h + h.T) * 0.5)[1][:, -4:]


def decomp(h):
    return (P * h).sum((1, 2)) / np.trace(h)


def distances(h):
    d = h.diagonal()
    return np.maximum(d[:, None] + d - 2 * h, 0) ** 0.5


def single(key, model):
    gs, _, _ = photo_fields(key)
    gn = gs.mean(0)
    q, k, g, gt, _ = jm.inputs(model)
    q = q.reshape(24, 81, -1).astype(float, copy=False)
    q -= q.mean(1, keepdims=True)
    train = q[jm.ll.FIT].mean(0)
    test = q[jm.ll.TEST].mean(0)
    B = phi.T @ train / 81
    np.testing.assert_allclose(
        B, np.load(f"tmp/direct/{key}.npz")["motion/smooth/128"], atol=1e-6
    )
    shared = axes(gram(train, g))
    cross = []
    parts = []
    for i in jm.ll.TEST:
        u = q[i]
        parts.append([decomp(u @ u.T), decomp(gram(u, gt)), decomp(gram(u, gn))])
        obj = k[i].astype(float)
        v = u.reshape(81, *obj.shape[1:-1], -1, 128).mean(2).reshape(81, -1)
        cross.append(
            v @ (obj - obj.mean(0)).reshape(81, -1).T / obj.shape[1]
        )
    parts = np.array(parts)
    np.testing.assert_allclose(parts.sum(-1), 1)
    metrics = np.stack([gram(B, h) for h in (gt, gn)])
    w = np.linalg.inv(np.linalg.cholesky(metrics[0]))
    eigen = np.linalg.eigvalsh(w @ metrics[1] @ w.T)
    h = np.stack([gram(test, h) for h in (gt, gn)])
    ds, dn = map(distances, h)
    i, j = np.triu_indices(81, 1)
    d, e = ds[i, j], dn[i, j]
    alpha = d @ e / (d @ d)
    delta = p[i] - p[j]
    length = (delta**2).sum(1)

    def remove(z):
        return z - np.bincount(length, z)[length] / np.bincount(length)[length]

    def corr(x, y):
        return np.corrcoef(x, y)[0, 1]

    metrics_dist = {
        "corr": corr(d, e),
        "within": corr(remove(d), remove(e)),
        "error": np.linalg.norm(alpha * d - e) / np.linalg.norm(e),
        "scale": alpha,
    }
    print(key, parts.mean(0), eigen, metrics_dist, flush=True)
    n = 16 if key == "qwen" else 24
    y, x = np.indices((n, n)).reshape(2, -1)
    x, y = [torch.tensor((z + 0.5) * 2 / n - 1, dtype=torch.float32) for z in (x, y)]
    obs = torch.stack([x, y, x * x, y * y, x * y])
    stacked = []
    all_t = torch.tensor(q[jm.ll.TEST], dtype=torch.float32)

    def stacked_gram(kt):
        v = all_t.reshape(16 * 81, len(kt), -1, 128).transpose(0, 1).flatten(1, 2)
        prod = (
            (v @ kt.float())
            .view(len(kt), 16 * 81, -1)
            .transpose(0, 1)
            .reshape_as(all_t)
        )
        h = (prod @ all_t.mT).double().mean(0).numpy()
        return (h + h.T) / 2

    share = []
    response = []
    raw = []
    aggregates = []
    t = torch.tensor(test, dtype=torch.float64)
    for i in range(48):
        z = np.load(sp.ROOT / key / f"{i}.npz")
        keys = sp.decode(z["k"]) / (128**0.5)

        def fields(u, keys=keys):
            return (
                torch.bmm(
                    u.reshape(len(u), len(keys), -1, 128).transpose(0, 1).flatten(1, 2),
                    keys.mT,
                )
                .reshape(len(keys), len(u), -1, n * n)
                .transpose(0, 1)
                .flatten(1, 2)
            )

        att = fields(sp.decode(z["q"])).softmax(-1)
        keys -= keys.mean(1, keepdims=True)
        f = fields(torch.tensor(B, dtype=torch.float32)).transpose(0, 1)
        # Static response at each native prompt and head.
        mu = att @ obs.T
        cov = (att.unsqueeze(-2) * (obs - mu.unsqueeze(-1))) @ f.mT
        raw.append(cov.mean(1).numpy())
        centered = cov.clone()
        centered[:, :, 2] -= 2 * mu[:, :, 0, None] * cov[:, :, 0]
        centered[:, :, 3] -= 2 * mu[:, :, 1, None] * cov[:, :, 1]
        centered[:, :, 4] -= (
            mu[:, :, 1, None] * cov[:, :, 0] + mu[:, :, 0, None] * cov[:, :, 1]
        )
        response.append(centered.mean(1).numpy())
        if i == 0:
            diff = (
                (
                    (att.log() + 0.01 * f[:, 0]).softmax(-1)
                    - (att.log() - 0.01 * f[:, 0]).softmax(-1)
                )
                @ obs.T
            ) / 0.02
            torch.testing.assert_close(
                diff.mean(1), cov[..., 0].mean(1), atol=2e-5, rtol=1e-3
            )
        kt = torch.bmm(keys.mT, keys).double()
        v = t.view(81, len(keys), -1, 128).transpose(0, 1).flatten(1, 2)
        pooled = stacked_gram(kt)
        stacked.append(
            [
                (shared * (pooled @ shared)).sum() / np.trace(pooled),
                np.linalg.eigvalsh(pooled)[-4:].sum() / np.trace(pooled),
                decomp(pooled)[:2].sum(),
            ]
        )
        im = (v @ kt).reshape(len(keys), 81, -1).transpose(0, 1).reshape(81, -1) @ t.T
        im = im.double().numpy()
        aggregates.append(im)
        share.append(
            [
                (shared * (im @ shared)).sum() / np.trace(im),
                np.linalg.eigvalsh((im + im.T) / 2)[-4:].sum() / np.trace(im),
                decomp(im)[:2].sum(),
            ]
        )
    np.testing.assert_allclose(np.mean(aggregates, 0), h[1], atol=1e-4, rtol=1e-4)
    cc = np.linalg.svd(axes(h[0]).T @ axes(h[1]), compute_uv=False)
    share = np.array(share)
    assert np.max(share[:, 0] - share[:, 1]) < 1e-5
    res = {
        "stacked": np.array(stacked),
        "parts": parts,
        "eigen": eigen,
        "dist": metrics_dist,
        "cc": cc,
        "share": share,
        "raw": np.array(raw),
        "response": np.array(response),
        "metrics": metrics,
    }
    print(key, share.mean(0), cc, np.mean(response, (0, 1)), flush=True)
    np.savez_compressed(
        out / f"{key}.npz", cross=cross, dist=[ds, dn], grams=aggregates
    )
    (out / f"{key}.json").write_text(
        json.dumps(res, default=lambda z: z.tolist(), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True, parents=True)
    for key, name in zip(["qwen", "llava"], jm.MODELS):
        single(key, name)
