"""Predict held-out displacements from unit edges and known physical starts."""

from experiments.visual_binding.geometry.analyze_functional_geometry import (
    np,
    json,
    CACHE,
    OUT,
    FIT,
    TEST,
    P,
    N,
    idx,
    edge,
    interval,
)


def predict(g, delta):
    starts, ends = [], []
    for axis in range(2):
        a, b = edge(axis, 1)
        m = P[a].sum(1) % 2 == 0
        starts.append(idx(a[m], FIT))
        ends.append(idx(b[m], FIT))
    s, t = map(np.concatenate, (starts, ends))
    a = np.flatnonzero((P.sum(1) % 2 == 1) & (abs(P + delta) <= 4).all(1))
    u = idx(a, TEST)
    v = u + delta @ [1, 9]

    def design(i, j):
        def lift(z):
            p = P[z % N]
            return np.column_stack((p, p**2))

        return lift(j) - lift(i)

    def cross(i, j):
        return g[np.ix_(i, t)] - g[np.ix_(i, s)] - g[np.ix_(j, t)] + g[np.ix_(j, s)]

    y2 = g[v, v] + g[u, u] - 2 * g[v, u]
    y0, y1 = cross(t, s), cross(v, u)
    out = []
    for dim in [2, 4]:
        w = design(u, v)[:, :dim] @ np.linalg.pinv(design(s, t)[:, :dim])
        err = y2 + ((w @ y0) * w - 2 * w * y1).sum(1)
        out.append(
            1 - err.reshape(len(TEST), -1).sum(1) / y2.reshape(len(TEST), -1).sum(1)
        )
    return np.array(out)


if __name__ == "__main__":
    z = np.load(CACHE / "grams.npz")
    groups = {
        "one": [[1, 0], [0, 1]],
        "two": [[2, 0], [0, 2]],
        "three": [[3, 0], [0, 3]],
        "diagonal": [[1, 1], [1, -1], [-1, 1], [-1, -1]],
    }
    lift = np.column_stack([P, P**2])
    for d in sum(groups.values(), []):
        np.testing.assert_allclose(
            predict(np.tile(lift @ lift.T, (24, 24)), np.array(d))[1], 1, atol=1e-10
        )
    result = {}
    for k in ["word", "q", "fixed", "actual", "attention"]:
        result[k] = {}
        g = z[k].astype(float)
        for name, ds in groups.items():
            x, y = np.mean([predict(g, np.array(d)) for d in ds], axis=0)
            result[k][name] = dict(
                linear=interval(x), quadratic=interval(y), gain=interval(y - x)
            )
            print(k, name, np.round([x.mean(), y.mean()], 4))
    (OUT / "translation_lift.json").write_text(
        json.dumps(dict(steps=groups, results=result), indent=2)
    )
