"""Evaluate directional gain and smooth spatial modes in local CPU memory."""

import numpy as np

from .common import FIT, OUT, TEST, center, fit, load, motion, phi, switches, write


def spectral(g, h, mean, changes):
    def decompose(a):
        w, v = np.linalg.eigh(a)
        return w[:, ::-1], v[:, :, ::-1]

    l, V = decompose(g)
    m, W = decompose(h)
    out = {}
    for name, u in changes.items():
        x = u.reshape(-1, 384, 128).transpose(1, 0, 2)
        raw = ((x @ V) ** 2).sum(1)
        score = raw * l
        fisher = ((x @ W) ** 2).sum(1) * m
        weight = raw.sum(1)

        def ratio(x, w):
            return x.sum() / (weight * w.mean(1)).sum()

        def cum(a):
            return a.sum(0).cumsum() / a.sum()

        wrong = []
        for shift in [1, 2, 3]:
            a = np.roll(g.reshape(12, 32, 128, 128), shift, axis=1).reshape(g.shape)
            wrong.append(ratio((x @ a) * x, np.diagonal(a, axis1=1, axis2=2)))
        shared = mean.transpose(0, 2, 1) @ mean
        assert np.isclose(score.sum(), ((x @ g) * x).sum())
        out[name] = dict(
            relative=ratio(score, l),
            wrong=wrong,
            fisher_relative=ratio(fisher, m),
            raw=cum(raw),
            score=cum(score),
            fisher=cum(fisher),
            shared=((x @ shared) * x).sum() / score.sum(),
            per_layer=score.reshape(12, -1).sum(1)
            / (weight * l.mean(1)).reshape(12, 32).sum(1),
        )
    return out


def modes(z):
    g, r, mean = [z[n].astype(float) for n in ["G", "R", "mean"]]
    w, u = np.linalg.eigh(g)
    assert w.min() > 0
    h = u / np.sqrt(w[:, None, :])
    e, v = np.linalg.eigh(h.transpose(0, 2, 1) @ r @ h)
    for n, b in [("smooth", h @ v[:, :, :4]), ("gain", h[:, :, -4:])]:
        np.testing.assert_allclose(
            b.transpose(0, 2, 1) @ g @ b, np.tile(np.eye(4), (384, 1, 1)), atol=1e-6
        )
        a = (mean @ b).transpose(1, 0, 2).reshape(576, -1)
        lam, U = np.linalg.eigh(a @ a.T)
        weights = a.T @ U[:, -1:-5:-1] / np.sqrt(lam[-1:-5:-1])
        yield n, b @ weights.reshape(384, 4, 4)


def smooth(z, g, mean, ref, mov):
    k = np.stack([load(f"A{i:02d}")["obj"].reshape(81, -1) for i in range(24)])
    k = center(k).reshape(24 * 81, -1)

    def read(v):
        return (k @ v.reshape(-1, 4).astype("f")).astype(float).reshape(24, 81, 4)

    def inner(a, b):
        return np.einsum("hdi,hdj->ij", a, g @ b)

    out = {}
    maps = {}
    for name, b in modes(z):
        y = read(b)
        beta = fit(y[FIT], np.tile(phi, (len(FIT), 1, 1)))
        item = dict(transfer=1 - ((y[TEST] @ beta - phi) ** 2).mean((0, 1)))
        maps[name] = (mean @ b).sum(0)
        obj = np.linalg.qr(y[TEST].reshape(-1, 4))[0]
        raw = np.linalg.qr(b.reshape(-1, 4))[0]
        for label, basis in [("motion", mov), ("referent", ref)]:
            u = basis.T.reshape(384, 128, 4)
            a = read(u)[TEST].reshape(-1, 4)
            cross = inner(b, u)
            item[label] = dict(
                pooled=((obj.T @ a) ** 2).sum(0) / (a * a).sum(0),
                raw=((raw.T @ basis.T) ** 2).sum(0) / (basis * basis).sum(1),
                score=(cross * np.linalg.solve(inner(b, b), cross)).sum(0)
                / np.diag(inner(u, u)),
            )
        out[name] = item
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUT / "modes.npz", **maps)
    return out


def main():
    b = motion()
    sw = switches()
    x = center(sw["x"])
    y = center(sw["q"].astype(float))
    ref = fit(x, y)
    pred = np.empty_like(y)
    for i in range(24):
        mask = np.arange(96) // 4 == i
        pred[mask] = x[mask] @ fit(x[~mask], y[~mask])
    a, c = [load(f"moments{i}") for i in (1, 2)]
    g, h, mean = [(a[k].astype(float) + c[k]) / 2 for k in ["G", "H", "mean"]]
    del a, c
    s = spectral(g, h, mean, dict(motion=phi @ b, referent=pred))
    for n, v in s.items():
        print(n, v["relative"], v["wrong"], v["raw"][7], v["score"][7], flush=True)
    z = smooth(load("moments0"), g, mean, ref, b)
    print(z)
    write("operator.json", dict(spectrum=s, modes=z))


if __name__ == "__main__":
    main()
