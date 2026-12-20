"""Scene-level summaries, with no tuning on natural prompts."""

from experiments.visual_binding.duality.native_duality import (
    np,
    json,
    SEED,
    f,
    dw,
    rc,
    assignments,
    INDEX,
    POINTS,
    ANCHORS,
    CACHE,
    OUT,
    basis,
)

U, W, COV = basis()
np.testing.assert_allclose(W @ U.T, np.eye(3), atol=1e-9)


def interval(x):
    x = np.array(x).reshape(len(x), -1).mean(1)
    b = np.random.default_rng(SEED).choice(x, (4000, len(x))).mean(1)
    return [x.mean(), *np.percentile(b, [2.5, 97.5])]


def summary(g):
    ev = np.linalg.eigvalsh((g + g.swapaxes(-2, -1)) / 2)
    diag = np.diagonal(g, axis1=-2, axis2=-1)
    angle = np.degrees(
        np.arctan2(abs(np.stack([g[..., 0, 1], g[..., 1, 0]], -1)), diag)
    )
    return dict(
        matrix=g.reshape(-1, 2, 2).mean(0),
        positive=interval(ev[..., 0] > 0),
        min_eig=np.percentile(ev[..., 0], [5, 50, 95]),
        angle=np.median(angle),
        anisotropy=np.median(
            (ev[..., 1] - ev[..., 0]) / np.maximum(abs(ev).sum(-1), 1e-12)
        ),
        gain=interval(diag),
        sign=interval(diag > 0),
    )


def rot(q):
    return rc.rot(q.reshape(*q.shape[:-1], 48, 7, 128))


def energies(q):
    d = q.reshape(-1, 43008)
    e = d @ np.linalg.pinv(U)
    a = d @ W.T

    def sq(x):
        return (x * x).sum()

    def metric(x):
        z = rot(x).transpose(1, 0, 2, 3).reshape(48, -1, 128)
        return (z * (z @ COV)).sum()

    gram = rot(U).transpose(1, 0, 2, 3).reshape(48, -1, 128)
    g = np.einsum(
        "gijd,gkjd->ik",
        (gram @ COV).reshape(48, 3, 7, 128),
        gram.reshape(48, 3, 7, 128),
    )
    den = metric(d)
    return dict(
        euclidean=sq(e @ U) / sq(d),
        functional=(a * (a @ g)).sum() / den,
        field_by_axis=(a * (a @ g)).sum(0) / den,
        field_euclidean=1 - metric(d - e @ U) / den,
    )


def pooled(q):
    return rot(q).mean(-2).reshape(*q.shape[:-1], -1) / 48


def pair(q, k):
    return pooled(q) @ k.swapaxes(-2, -1)


def corr(x, p):
    # Center each assignment separately to remove image and lexical offsets.
    p = p - p.mean(1, keepdims=True)
    x = x - x.mean(1, keepdims=True)
    a = x.reshape(-1, *x.shape[2:])
    b = p.reshape(-1, *([1] * (a.ndim - 2)), 3)
    return (a * b).sum(0) / np.maximum(np.sqrt((a * a).sum(0) * (b * b).sum(0)), 1e-14)


def geometry(q, k, store):
    k = k.reshape(*q.shape[:-1], -1)
    other = np.roll(k, 7, axis=0)
    if len(q) == 24:
        # Shift the shape and color indices independently.
        other = np.roll(k.reshape(4, 6, *k.shape[1:]), (1, 1), (0, 1)).reshape(k.shape)
    co = q @ W.T
    z = pooled(q)
    maps = {}

    def response(z, k):
        return z @ k.swapaxes(-1, -2)

    maps["native"] = response(z, k)
    maps["cross"] = response(z, other)
    maps["dual"] = pair(U[:2], k)
    maps["xy"] = response(co[..., :2] @ pooled(U[:2]), k)
    maps["radial"] = response(co[..., 2:] @ pooled(U[2:]), k)
    maps["remaining"] = maps["native"] - maps["xy"] - maps["radial"]
    maps["without_xy"] = maps["native"] - maps["xy"]
    maps["cross_remaining"] = maps["cross"] - response(co @ pooled(U), other)
    rng = np.random.default_rng(SEED)
    maps["position_shuffle"] = response(
        z, other[:, rng.permutation(k.shape[1]) if len(q) == 24 else [1, 0]]
    )
    maps["axis_swap"] = maps["cross"][..., ::-1]
    maps["signed_shuffle"] = maps["cross"] * rng.choice([-1, 1], (*k.shape[:2], 1, 2))
    for key, g in maps.items():
        store[key] = g
    return {key: summary(g) for key, g in maps.items()}


def transport(q, k):
    # All 15 receiver identities differing in both shape and color per source.
    x = pooled(q).reshape(1200, -1)
    y = k.reshape(1200, -1).T
    p = pooled(U) @ y
    delta = np.linalg.norm(ANCHORS[:, None] - ANCHORS[None], axis=-1)
    valid = (np.arange(24)[:, None] // 6 != np.arange(24) // 6) & (
        np.arange(24)[:, None] % 6 != np.arange(24) % 6
    )
    out = {}
    for name, z in [
        ("native", x @ y),
        ("xy", (q @ W[:2].T).reshape(1200, 2) @ p[:2]),
        ("fixed", (q @ W.T).reshape(1200, 3) @ p),
        ("dual", np.broadcast_to(p[:2], (600, 2, 1200)).reshape(1200, 1200)),
    ]:
        g = z.reshape(24, 25, 2, 24, 25, 2).transpose(0, 3, 1, 4, 2, 5)[valid]
        if name == "native":
            native = g
        if name == "fixed":
            remain = native - g
        out[name] = g
    out["remaining"] = remain
    rows = {}
    for name, g in out.items():
        rows[name] = []
        for a, b in [(0, 0), (1, 2), (2.01, 4), (4.01, 6), (6.01, 8), (8.01, 12)]:
            block = g[:, (delta >= a) & (delta <= b)].reshape(-1, 2, 2)
            lam = np.linalg.eigvalsh((block + block.transpose(0, 2, 1)) / 2)[:, 0]
            rows[name].append(
                dict(
                    n=len(block),
                    positive=(lam > 0).sum(),
                    rate=(lam > 0).mean(),
                    gain=block.trace(axis1=1, axis2=2).mean() / 2,
                )
            )
    return rows


def movement():
    ids = assignments()

    def load(key):
        return np.array([np.load(CACHE / f"move{i}.npz")[key] for i in ids], float)

    q, k, y, tr = map(load, ["q", "k", "y", "trace"])

    def sec(x):
        return (x[:, INDEX[:, 1::2]] - x[:, INDEX[:, ::2]]) / 2

    target = np.array(
        [f.COLORS_LIST.index(f.receiver_scene(i, dw.SEED)[1][0]["color"]) for i in ids]
    )
    p = np.tile(np.c_[POINTS, (POINTS**2).sum(1)], (24, 1, 1))
    a = q @ W.T
    store = dict(
        anchors=ANCHORS,
        coeff=a,
        trace=corr(tr, p),
        spread=np.sqrt(tr.var(1).mean(0)),
        positions=p,
        ids=ids,
        y=y,
    )
    result = dict(
        hits=(y.argmax(-1) == target[:, None]).sum(),
        n=target.size * len(POINTS),
        coeff=corr(a, p),
        energy=energies(q - q.mean(1, keepdims=True)),
        maps=geometry(sec(q), sec(k), store),
        distance=transport(sec(q), sec(k)),
    )
    np.savez_compressed(OUT / "movement.npz", **store)
    return result


def behavior(rows):
    labs = np.array([r["labels"] for r in rows])

    def margin(y):
        target = labs[:, 1:, None, None]
        center = labs[:, 0, None, None, None]
        return (np.take_along_axis(y, target, -1) - np.take_along_axis(y, center, -1))[
            ..., 0
        ]

    results = {}
    for mode in ["q", "h", "probe"]:

        def field(k):
            return np.array([[a[mode][k] for a in r["edits"]] for r in rows])

        y, s, n = map(field, ["y", "size", "norm"])
        assert np.array_equal(y[:, :, 0], y[:, :, 8]) and np.array_equal(
            y[:, :, 0], y[:, :, -1]
        )
        m = margin(y)
        hits = y.argmax(-1) == labs[:, 1:, None]
        keys = rows[0]["edits"][0][mode]["names"]
        methods = {name: [j] for j, name in enumerate(keys[:9])}
        methods.update(random=[9, 10, 11], field=[12, 13, 14])
        results[mode] = {
            name: dict(
                hits=hits[:, :, idx].sum() / len(idx),
                margin=interval(m[:, :, idx]),
                loss=interval(m[:, :, :1] - m[:, :, idx]),
                vs_both=interval(m[:, :, idx] - m[:, :, 3:4]),
                size=s[:, :, idx].mean(),
                norm=n[:, :, idx].mean(),
            )
            for name, idx in methods.items()
        }
        results[mode]["match_ratio"] = np.percentile(
            s[:, :, 12:15] / s[:, :, 3:4], [5, 50, 95]
        )
        results[mode]["radial_increment"] = interval(m[:, :, 1] - m[:, :, 3])
    ck = np.load(OUT / "checks.npz")
    base = ck["base"]
    yy = ck["y"]
    results["checks"] = dict(
        hits=(base.argmax(-1) == labs).sum(),
        max_diff=abs(yy[:, :, 0] - base[:, None]).max(),
        vs_single=abs(base[:, 1:] - field("y")[:, :, 0]).max(),
        disagree=(base[:, 1:].argmax(-1) != field("y")[:, :, 0].argmax(-1)).sum(),
    )
    c = ck["coeff"]
    results["sites"] = []
    for j in range(4):
        m = margin(yy[:, j, :, 1:].transpose(0, 2, 1, 3))
        a = c[:, j, :, 1:] - c[:, j, :, :1]
        frac = ((a[:, :1] - a) * a[:, :1]).sum((2, 3)) / (a[:, :1] ** 2).sum((2, 3))
        if j == 3:
            np.testing.assert_allclose(
                m, margin(field("y"))[:, :, [0, 3, 4, 6, 7]], atol=0.13
            )
        results["sites"].append(
            dict(
                loss=[interval(x) for x in (m[:, :, :1] - m).transpose(2, 0, 1)],
                late_removed=[interval(x) for x in frac.T],
                vs_orth=interval(m[:, :, 2] - m[:, :, 1]),
            )
        )
    late = ck["late"][:, 1:] - ck["late"][:, :1]
    for mode in ["h", "probe"]:
        change = np.array([[a[mode]["change"][3] for a in r["edits"]] for r in rows])
        results[mode]["late_removed"] = interval(
            -(late * change).sum((1, 2)) / (late**2).sum((1, 2))
        )
    return results


def prompts():
    rows = [json.load(open(CACHE / f"grid{i}.json")) for i in range(48)]

    def load(key):
        return np.array(
            [np.load(CACHE / f"grid{i}.npz")[key] for i in range(48)], float
        )

    q, k, tr = map(load, ["q", "k", "trace"])
    k = k.transpose(0, 3, 1, 2, 4).reshape(48, 4, -1)
    pos = np.array([r["slots"] for r in rows])
    p = np.concatenate([pos, (pos**2).sum(-1, keepdims=True)], -1)

    def sec(z):
        return (
            np.stack([z[:, [1, 2]] - z[:, [0]], z[:, [3]] - z[:, [2, 1]]], 1)
            * pos[:, None, 3, :, None]
        )

    co = q @ W.T
    store = dict(
        positions=p, trace=corr(tr, p), spread=np.sqrt(tr.var(1).mean(0)), coeff=co
    )
    np.testing.assert_allclose(
        np.array([[a["q"]["c"] for a in r["edits"]] for r in rows]),
        co[:, 1:] - co[:, :1],
        atol=0.002,
    )
    read = load("read")
    assert (read == read[:1]).all()
    steer = np.vstack([rc.plane()["h"], rc.vectors()["h"]["jac"]])
    out = dict(
        principal_cos=np.linalg.svd(
            np.linalg.qr(read[0].T)[0].T @ np.linalg.qr(steer.T)[0], compute_uv=False
        ),
        energy=energies(q - q.mean(1, keepdims=True)),
        maps=geometry(sec(q), sec(k), store),
        coeff=corr(co, p),
        by_slot=co.mean(0),
        radial_edge=interval(co[:, 1:3, 2].mean(1) - co[:, 0, 2]),
        radial_corner=interval(co[:, 3, 2] - co[:, 1:3, 2].mean(1)),
        behavior=behavior(rows),
    )
    np.savez_compressed(OUT / "grid.npz", **store)
    (OUT / "interventions.json").write_text(json.dumps(rows))
    return out


def encode(x):
    return x.tolist()


if __name__ == "__main__":
    for name, fn in [("movement", movement), ("grid", prompts)]:
        result = fn()
        (OUT / f"{name}.json").write_text(json.dumps(result, default=encode, indent=2))
        print(name, result["coeff"], result["energy"])
