"""Geometry in a common sample space, using feature Gram matrices only."""

from experiments.visual_binding.geometry.functional_geometry import np, json, OUT, CACHE, IDS, FIT, TEST, P, f, dw, SEED

SPACES = [
    "word",
    "last",
    "q",
    "fixed",
    "actual",
    "attention",
    "pooled_fixed",
    "pooled_actual",
    "pooled_attention",
]
N = 81
I = np.eye(N)
CENTER = 40
ORIGIN = I - I[CENTER]
ADD = sum((a[:, None] == a[None, :]) / 9 for a in P.T) - np.ones((N, N)) / N
XY = P @ np.linalg.pinv(P)
RECT = I - I[36 + P[:, 0] + 4] - I[9 * (P[:, 1] + 4) + 4] + I[CENTER]
OFF = np.where((P != 0).all(1))[0]
DIST = np.linalg.norm(P[:, None] - P[None], axis=-1)
TRI = np.triu_indices(N, 1)


def interval(v):
    v = np.asarray(v)
    boot = np.random.default_rng(SEED).choice(v, (3000, len(v))).mean(1)
    return [v.mean(), *np.percentile(boot, [2.5, 97.5])]


def sqdist(g):
    a = np.diagonal(g, axis1=-2, axis2=-1)
    return np.maximum(0, a[..., None] + a[..., None, :] - 2 * g)


def basic(g):
    # Per-assignment energy after mean removal on the full 9 x 9 product.
    g = (g + g.T) / 2
    s = np.linalg.eigvalsh(g)[::-1].clip(0)
    curve = s.cumsum() / s.sum()
    dist = np.sqrt(sqdist(g))
    r = RECT[OFF]
    b = ORIGIN[OFF]
    return dict(
        rank90=int((curve < 0.9).sum() + 1),
        rank99=int((curve < 0.99).sum() + 1),
        top2=curve[1],
        xy=np.sum(g * XY) / np.trace(g),
        additive=np.sum(g * ADD) / np.trace(g),
        rectangle=1 - np.trace(r @ g @ r.T) / np.trace(b @ g @ b.T),
        distance=np.corrcoef(dist[TRI], DIST[TRI])[0, 1],
    )


def edge(axis, step):
    i = np.where(P[:, axis] <= 4 - step)[0]
    return i, i + step * (1 if axis == 0 else 9)


def pairs(g, axis, step):
    a, b = edge(axis, step)
    z = I[b] - I[a]
    w = z @ g @ z.T
    den = np.sqrt(np.maximum(w.diagonal(), 1e-24))
    c = w / np.outer(den, den)
    start = P[a]
    same = start[:, axis, None] == start[None, :, axis]
    mask = ~np.eye(len(a), dtype=bool)
    return dict(
        step_cos=c[mask].mean(),
        same_interval=c[mask & same].mean(),
        other_interval=c[~same].mean(),
        gain_cv=den.std() / den.mean(),
    )


def idx(sites, contexts):
    return (contexts[:, None] * N + sites).ravel()


def movement(g, axis, step):
    # Predict increments from deviations from the center state. The target endpoint
    # and all held-out assignment labels are excluded from the fit.
    a, b = edge(axis, step)
    is_fit = (P[a].sum(1) % 2) == 0

    def block(x, y):
        return g[np.ix_(x, y)]

    s, t = [idx(v[is_fit], FIT) for v in (a, b)]
    u, v = [idx(z[~is_fit], TEST) for z in (a, b)]
    sc = s // N * N + CENTER
    uc = u // N * N + CENTER

    def xx(i, ic, j, jc):
        return block(i, j) - block(i, jc) - block(ic, j) + block(ic, jc)

    xx0 = xx(s, sc, s, sc)
    xx1 = xx(u, uc, s, sc)
    yy0 = xx(t, s, t, s)
    yy1 = xx(v, u, t, s)
    y2 = g[v, v] + g[u, u] - 2 * g[v, u]
    # Intercept and ridge on displacement from the origin.
    h = np.eye(len(s)) - 1 / len(s)
    gram = h @ xx0 @ h
    kernel = (xx1 - xx0.mean(0)) @ h
    ridge = 0.01 * np.trace(gram) / len(s)
    base = np.ones_like(kernel) / len(s)
    weights = np.linalg.solve(gram + ridge * np.eye(len(s)), kernel.T).T @ h + base

    def evaluate(w):
        err = y2 + ((w @ yy0) * w - 2 * w * yy1).sum(1)
        return 1 - err.reshape(len(TEST), -1).sum(1) / y2.reshape(len(TEST), -1).sum(1)

    # Across-context alignment for identical start and end locations.
    d = I[b] - I[a]
    z = g.reshape(24, N, 24, N)
    train = z[FIT].mean(0)[:, FIT].mean(1)
    cross = []
    for j in TEST:
        target = d @ z[j, :, j, :] @ d.T
        numer = np.diag(d @ z[j][:, FIT].mean(1) @ d.T)
        cross.append(
            np.mean(numer / np.sqrt(np.diag(d @ train @ d.T) * np.diag(target)))
        )
    return dict(
        constant=evaluate(base), operator=evaluate(weights), cross_cos=np.array(cross)
    )


def analyze(g):
    gs = g.reshape(24, N, 24, N)
    individual = gs[np.arange(24), :, np.arange(24), :]
    vals = [basic(x) for x in individual]
    result = {k: interval([x[k] for x in vals]) for k in vals[0]}
    result["mean_map"] = basic(gs.mean((0, 2)))
    result["shared_fraction"] = np.trace(gs.mean((0, 2))) / np.trace(individual.mean(0))
    # Predict test maps relative to their spatial means, without fitting a test scale.
    donor = gs[FIT].mean(0)[:, FIT].mean(1)
    for name, projection in [
        ("transfer_xy", XY),
        ("transfer_additive", ADD),
        ("transfer_full", I),
    ]:
        energy = np.trace(projection @ donor @ projection.T)
        result[name] = interval(
            [
                (2 * np.sum(projection * gs[j][:, FIT].mean(1)) - energy)
                / np.trace(individual[j])
                for j in TEST
            ]
        )
    result["by_scene"] = vals
    result["steps"] = {}
    for step in [1, 2, 3]:
        p = [[pairs(x, axis, step) for axis in range(2)] for x in individual]
        m = [movement(g, axis, step) for axis in range(2)]
        stats = {
            k: interval([np.mean([a[k] for a in row]) for row in p]) for k in p[0][0]
        }
        stats.update({k: interval((m[0][k] + m[1][k]) / 2) for k in m[0]})
        stats["axes"] = [{k: interval(a[k]) for k in a} for a in m]
        result["steps"][str(step)] = stats
    return result


def main():
    z = np.load(CACHE / "grams.npz")
    target = np.array(
        [f.COLORS_LIST.index(f.receiver_scene(i, dw.SEED)[1][0]["color"]) for i in IDS]
    )
    hits = z["logits_raw"].argmax(1).reshape(24, 81) == target[:, None]
    print("hits", hits.sum(), hits.size)
    results = {"hits": hits.sum(), "n": hits.size}
    for key in SPACES:
        g = z[key].astype(float)
        assert g.shape == (1944, 1944)
        np.testing.assert_allclose(g, g.T, atol=1e-5, rtol=1e-5)
        if key.startswith("pooled"):
            a = z[key + "_raw"].reshape(24, N, -1).astype(float)
            a = (a - a.mean(1, keepdims=True)).reshape(1944, -1)
            assert np.linalg.norm(g - a @ a.T) / np.linalg.norm(g) < 1e-5
        r = analyze(g)
        results[key] = r
        print(
            key,
            np.round(
                [
                    r[k][0]
                    for k in [
                        "rank90",
                        "top2",
                        "xy",
                        "additive",
                        "rectangle",
                        "distance",
                    ]
                ]
                + [
                    r["steps"]["1"][k][0]
                    for k in [
                        "step_cos",
                        "same_interval",
                        "other_interval",
                        "cross_cos",
                        "constant",
                        "operator",
                    ]
                ],
                3,
            ),
            flush=True,
        )
    (OUT / "summary.json").write_text(
        json.dumps(results, default=lambda x: x.tolist(), indent=2)
    )
    np.savez_compressed(
        OUT / "pooled.npz", **{k: z[k] for k in z if k.endswith("_raw")}
    )


if __name__ == "__main__":
    main()
