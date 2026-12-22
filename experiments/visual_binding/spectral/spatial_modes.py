"""Separate within-head generalized modes from the later shared-map SVD."""

import json
from math import isqrt

import numpy as np

from experiments.visual_binding.geometry.matched_qk import FIT, TEST, phi

NAMES = ["x", "y", "x2", "y2"]
WIDTHS = [4, 8, 16, 32, 64, 128]
RANKS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32]


def decompose(g, r):
    w, u = np.linalg.eigh(g)
    assert w.min() > 0
    h = u / np.sqrt(w[:, None, :])
    e, v = np.linalg.eigh(h.transpose(0, 2, 1) @ r @ h)
    b = h @ v
    bt = b.transpose(0, 2, 1)
    np.testing.assert_allclose(
        bt @ g @ b, np.tile(np.eye(128), (len(g), 1, 1)), atol=1e-6
    )
    np.testing.assert_allclose(bt @ r @ b, np.eye(128) * e[:, :, None], atol=1e-6)
    return e, b, h[:, :, ::-1]


def project(q, b, g, test_g):
    # Coefficients in the G metric. Parseval applies to score energy.
    a = b.transpose(0, 2, 1) @ g @ q
    np.testing.assert_allclose(b @ a, q, atol=1e-7)
    en = (a * a).sum(0)
    np.testing.assert_allclose(en.sum(0), (q * (g @ q)).sum((0, 1)), rtol=1e-6)
    null = (b * ((g @ g) @ b)).sum(1).T @ ((q * q).sum(1) / 128)
    held = {}
    for d in WIDTHS:
        err = q - b[:, :, :d] @ a[:, :d]
        held[d] = 1 - (err * (test_g @ err)).sum((0, 1)) / (q * (test_g @ q)).sum(
            (0, 1)
        )
    return dict(share=en / en.sum(0), isotropic=null / null.sum(0), test_retained=held)


def pool(m, b, k, test_mean):
    # Pool by SVD on mean donor maps. Vary both truncations independently.
    maps = m @ b
    side = isqrt(m.shape[1])
    xy = np.indices((side, side))[::-1].reshape(2, -1).T
    xy = xy - (side - 1) / 2
    target = np.c_[xy, xy**2]
    target -= target.mean(0)
    target /= np.linalg.norm(target, axis=0)
    align = (maps.transpose(0, 2, 1) @ target) ** 2
    align = align.sum(0)
    align /= align.sum(0)
    summaries = {}
    images = {}
    for d in WIDTHS:
        a = maps[:, :, :d].transpose(1, 0, 2).reshape(side**2, -1)
        l, u = np.linalg.eigh(a @ a.T)
        w = a.T @ u[:, -1:-33:-1] / np.sqrt(l[-1:-33:-1])
        v = b[:, :, :d] @ w.reshape(len(b), d, 32)
        fields = (test_mean @ v).sum(0)
        flip = np.sign(fields[abs(fields).argmax(0), np.arange(32)])
        images[f"width{d}"] = fields * flip
        responses = (k @ v.reshape(-1, 32)).reshape(24, 81, 32)
        y = responses[FIT].reshape(-1, 32)
        x = np.tile(phi, (len(FIT), 1))
        scores = {}
        for t in RANKS:
            beta = np.linalg.lstsq(y[:, :t], x, rcond=None)[0]
            scores[t] = 1 - ((responses[TEST, :, :t] @ beta - phi) ** 2).mean((0, 1))
        summaries[d] = dict(
            transfer=scores,
            grid_cosine_squared=((target.T @ fields) ** 2 / (fields**2).sum(0)).T,
            singular_values=np.sqrt(l[-1:-33:-1]),
        )
        print(
            "local",
            d,
            "pooled",
            [(t, scores[t].round(3).tolist()) for t in [4, 8, 16, 32]],
            flush=True,
        )
    return align, summaries, images


def grid(mean, q):
    # DCT-II diagonalizes the path graph with free endpoints along each image axis.
    side = isqrt(mean.shape[1])
    c = np.cos(np.pi * np.arange(side)[:, None] * (np.arange(side) + 0.5) / side)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    np.testing.assert_allclose(c @ c.T, np.eye(side), atol=1e-12)
    fields = (mean @ q).transpose(0, 2, 1).reshape(len(q), 4, side, side)
    energy = ((c @ fields @ c.T) ** 2).sum(0)
    np.testing.assert_allclose(energy.sum((1, 2)), (fields**2).sum((0, 2, 3)))
    energy /= energy.sum((1, 2), keepdims=True)
    return dict(
        peak=[np.unravel_index(a.argmax(), a.shape)[::-1] for a in energy],
        horizontal=energy[:, 0, 1:].sum(1),
        vertical=energy[:, 1:, 0].sum(1),
        first_x=energy[:, 0, 1],
        first_y=energy[:, 1, 0],
        second_x=energy[:, 0, 2],
        second_y=energy[:, 2, 0],
    )


def analyze(g, r, m, test_g, test_mean, k, mov, ref, old, out_dir):
    side = isqrt(m.shape[1])
    groups, dim, _ = g.shape
    heads = mov.shape[1] // dim
    assert heads % groups == 0 and side**2 == m.shape[1]
    e, b, gain = decompose(g, r)
    align, pools, images = pool(m, b, k.reshape(1944, -1), test_mean)
    np.testing.assert_allclose(pools[4]["transfer"][4], old, atol=1e-5)
    # Shared K groups contribute once to the label-free SVD. Preserve each
    # distinct query head when measuring energy and signed field contributions.
    if groups != heads:
        b, gain, g, test_g, test_mean = [
            np.repeat(v, heads // groups, axis=0)
            for v in (b, gain, g, test_g, test_mean)
        ]
    out = dict(features=NAMES, median_eigenvalue=np.median(e, axis=0))
    for name, coef in [("motion", mov), ("referent", ref)]:
        q = coef.T.reshape(heads, dim, 4)
        v = project(q, b, g, test_g)
        v["gain_share"] = project(q, gain, g, test_g)["share"]
        v["grid"] = grid(test_mean, q)
        # Retain the signed fields contributed by each band before head summation.
        coeff = b.transpose(0, 2, 1) @ g @ q
        bands = []
        for lo, hi in [(0, 4), (4, 8), (8, 16), (16, 128)]:
            bands.append((test_mean @ (b[:, :, lo:hi] @ coeff[:, lo:hi])).sum(0))
        np.testing.assert_allclose(sum(bands), (test_mean @ q).sum(0), atol=1e-7)
        v["band_fields"] = np.array(bands).transpose(0, 2, 1).reshape(4, 4, side, side)
        out[name] = v
        print(
            name,
            "peak",
            1 + v["share"].argmax(0),
            "cumulative",
            v["share"].cumsum(0)[[3, 7, 15, 31, 63]],
            flush=True,
        )
    out.update(grid_share=align, pools=pools)
    for name in ["motion", "referent"]:
        images[name] = out[name].pop("band_fields")

    out_dir.mkdir(exist_ok=True, parents=True)
    (out_dir / "laplace.json").write_text(
        json.dumps(out, default=lambda a: a.tolist(), allow_nan=False, indent=2) + "\n"
    )
    np.savez_compressed(out_dir / "laplace_fields.npz", **images)
