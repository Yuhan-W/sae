"""Axis decomposition of archived balanced fields and target-following keys."""

import json
import numpy as np
from experiments.visual_binding.geometry.address_alignment import CACHE, OUT, P, NAMES, IDS, dw


def gram(z):
    z = z - z.mean(-2, keepdims=True)
    return z @ z.swapaxes(-1, -2)


def summarize(g, p):
    x, y = p.T
    n = len(x)
    assert n == len(set(x)) * len(set(y)) == len(set(map(tuple, p)))

    def project(x):
        return (x[:, None] == x[None, :]) * len(set(x)) / n - 1 / n

    px, py = project(x), project(y)

    def poly(d):
        u = np.column_stack([p**j for j in range(1, d + 1)]).astype(float)
        u -= u.mean(0)
        return u @ np.linalg.pinv(u)

    assert np.allclose((px + py) @ (px + py), px + py)

    def metrics(h):
        def energy(m):
            return (h * m).sum() / np.trace(h)

        def cos(a, b):
            return a @ h @ b / np.sqrt((a @ h @ a) * (b @ h @ b))

        return dict(
            linear=energy(poly(1)),
            quadratic=energy(poly(2)),
            additive=energy(px + py),
            x=energy(px),
            y=energy(py),
            cos_linear=cos(x, y),
            cos_quadratic=cos(x * x - (x * x).mean(), y * y - (y * y).mean()),
            rank90=int(
                1 + np.sum(np.linalg.eigvalsh(h)[::-1].cumsum() < 0.9 * np.trace(h))
            ),
        )

    return dict(
        total=metrics(g.sum(0)),
        layers=[metrics(h) for h in g.reshape(12, 4, n, n).sum(1)],
        groups=[metrics(h) for h in g],
    )


def split(mean, total, p):
    shared = gram(mean)
    varying = total - shared
    frac = (
        np.trace(shared, axis1=1, axis2=2).sum()
        / np.trace(total, axis1=1, axis2=2).sum()
    )
    return dict(
        shared_fraction=frac,
        **{
            k: summarize(g, p)
            for k, g in [("shared", shared), ("varying", varying), ("full", total)]
        },
    )


def main():
    blocks = [
        np.load(CACHE.parent / "balanced-key-fields" / f"block{i}.npz")
        for i in range(2)
    ]
    a, b = [r["mean"] for r in blocks]
    total = sum(r["second"] for r in blocks) / 2
    p = np.indices((16, 16))[::-1].reshape(2, -1).T - 7.5
    d = {"field": split((a + b) / 2, total, p)}
    # Independent block cross moment removes the self-noise floor.
    cross = (a @ b.swapaxes(-1, -2) + b @ a.swapaxes(-1, -2)) / 2
    d["field"]["cross_additive"] = summarize(cross, p)["total"]["additive"]
    ref = (a + b) / 2
    for parity in (0, 1):
        points = P[P[:, 0] % 2 == parity]
        masks = np.mean(
            [[dw.image(i, x, y, 1)[2] for x, y in points] for i in IDS], axis=0
        )
        np.testing.assert_allclose(masks.sum(1), 1)
        raw = ref[:, (points[:, 1] + 8) * 16 + points[:, 0] + 8, :]
        for key, field in [("single", raw), ("mask", masks @ ref)]:
            r = summarize(gram(field), points)
            d["field"][f"{key}_{parity}"] = r
            print(key, parity, r["total"])
    for name in NAMES:
        z = np.load(CACHE / f"{name}.npz")
        for key in ["pre", "k"]:
            for parity in [0, 1]:
                sel = P[:, 0] % 2 == parity
                points = P[sel]
                v = (
                    z[key][: 24 * len(P)]
                    .reshape(24, len(P), 48, 128)[:, sel]
                    .transpose(0, 2, 1, 3)
                    .astype(float)
                )
                d[f"{name}_{key}_{parity}"] = split(v.mean(0), gram(v).mean(0), points)
    raw = np.load(OUT.parent / "functional-geometry" / "pooled.npz")
    for key in ["pooled_fixed", "pooled_actual", "pooled_attention"]:
        v = raw[key + "_raw"].astype(float).reshape(24, 81, 256)
        v -= v.mean(1, keepdims=True)
        v -= v.mean(2, keepdims=True)
        v = v.reshape(-1, 256)
        g = v.T @ v
        # Split motion-induced pooled fields by spatial axis, never by target position.
        img = v.reshape(-1, 16, 16)
        fit = img.mean(1, keepdims=True) + img.mean(2, keepdims=True)
        ratio = np.sum(fit**2) / np.trace(g)
        d["field"][key + "_motion_additive"] = ratio
        print(key, ratio)
    for k, r in d.items():
        print(
            k,
            round(r["shared_fraction"], 3),
            *[
                np.round(list(r[v]["total"].values())[:3], 3)
                for v in ["shared", "varying", "full"]
            ],
        )
    for k in ["field", "trained_k_0", "trained_k_1"]:
        r = d[k]
        print(k, r["shared"]["total"], r.get("cross_additive"))
        print(np.round([m["additive"] for m in r["shared"]["layers"]], 3))
    (OUT / "key_separability.json").write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    main()
