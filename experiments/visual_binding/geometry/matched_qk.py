"""Matched QK trajectories, crossed scores and unchanged-image mask scores."""

from functools import lru_cache
from experiments.visual_binding.geometry.analyze_functional_geometry import (
    np,
    json,
    OUT,
    CACHE,
    FIT,
    TEST,
    P,
    ADD,
    interval,
    IDS,
    f,
    dw,
)
from experiments.visual_binding.geometry.address_alignment import NAMES

phi = np.column_stack([P, P**2]).astype(float)
phi = (phi - phi.mean(0)) / phi.std(0)
np.testing.assert_allclose(phi.T @ phi / 81, np.eye(4), atol=1.0e-12)
even = P.sum(1) % 2 == 0
offset = (P[None] - P[:, None] + 8) @ [1, 17]


def centered(x, both=False):
    x = x - x.mean(-1, keepdims=True)
    if both:
        x = x - x.mean(-2, keepdims=True)
    return x


def geometry(z):
    z = z.reshape(24, 81, -1)

    def measure(h):
        h = h.astype(float)
        h -= h.mean(0)
        g = h @ h.T
        energy = np.trace(g)
        v = np.diag(phi.T @ g @ phi / 81) / energy
        return [*v, v[:2].sum(), v.sum(), (g * ADD).sum() / energy]

    return dict(
        columns=["x", "y", "x2", "y2", "linear", "quadratic", "additive"],
        per_scene=[measure(h) for h in z],
        shared=measure(z.mean(0, dtype=float)),
    )


@lru_cache(None)
def design(both, quad):
    if quad:
        X = np.einsum("ai,pj->ijap", phi, phi).reshape(16, 81, 81)
    else:
        X = np.eye(289)[offset].transpose(2, 0, 1)
    A = centered(X[:, even], both).reshape(len(X), -1)
    B = centered(X[:, ~even], both).reshape(len(X), -1)
    return A.T @ np.linalg.pinv(A @ A.T, rcond=1e-10), B


def predictions(train, both):
    src = centered(train[:, even], both)
    out = {}
    if not both:
        out["absolute"] = np.broadcast_to(
            src.mean(1, keepdims=True), (len(train), 40, 81)
        )
    for quad in [False, True] if both else [False]:
        A, B = design(both, quad)
        out["quadratic" if quad else "relative"] = (
            src.reshape(len(src), -1) @ A @ B
        ).reshape(len(src), 40, 81)
    if both:
        # A delta spike tests whether coincidence alone explains translation.
        delta = np.eye(81)
        d = centered(delta[even], True)
        out["spike"] = (
            (src * d).sum((1, 2))[:, None, None]
            / (d * d).sum()
            * centered(delta[~even], True)
        )
        X = phi[:, :2]
        # Fit only the independent x-x and y-y terms.
        F = np.einsum("ai,bi->iab", X, X)
        A = centered(F[:, even], True).reshape(2, -1)
        out["axes"] = (
            (src.reshape(len(src), -1) @ np.linalg.pinv(A))
            @ centered(F[:, ~even], True).reshape(2, -1)
        ).reshape(len(src), 40, 81)
    return out


def evaluate(scores, source=None):
    # Scene, head, query location, key location.
    mean = scores[FIT].mean(0, dtype=float)
    result = {}
    for both in [False, True]:
        pred = predictions(mean, both)
        if both and source is not None:
            pred["from_cross"] = predictions(source[FIT].mean(0, dtype=float), True)[
                "relative"
            ]
        targets = centered(scores[TEST][:, :, ~even].astype(float), both)
        for n, h in pred.items():

            def measure(target, predicted):
                num = np.sum((target - predicted) ** 2, axis=(-1, -2))
                den = np.sum(target**2, axis=(-1, -2))
                return interval(1 - num.sum(1) / den.sum(1)), 1 - num.sum(0) / den.sum(
                    0
                )

            joint, heads = measure(targets, h)
            pooled, _ = measure(
                targets.mean(1, keepdims=True), h.mean(0, keepdims=True)
            )
            key = ("interaction_" if both else "row_") + n
            result[key] = dict(
                stacked=joint, pooled=pooled, heads=heads, median=np.median(heads)
            )
    # Flexible full lookup only holds out identities.
    for both in [False, True]:
        s = centered(scores[TEST].astype(float), both)
        a = centered(mean, both)
        result["lookup_interaction" if both else "lookup_row"] = interval(
            1 - ((s - a) ** 2).sum((1, 2, 3)) / (s * s).sum((1, 2, 3))
        )
    return result


def summarize(name):
    z = np.load(CACHE / f"paired-{name}.npz")
    q = (z["q"].astype("uint32") << 16).view("float32")
    k = z["object_k"]
    same = z["same"].transpose(0, 2, 3, 1, 4).reshape(24, 336, 81, 81)
    cross = (
        q.transpose(0, 2, 3, 1, 4).astype(float) @ k.transpose(0, 2, 3, 1)[:, :, None]
    ).reshape(same.shape)
    np.testing.assert_allclose(
        np.diagonal(cross, axis1=2, axis2=3),
        np.diagonal(same, axis1=2, axis2=3),
        rtol=2e-4,
        atol=2e-4,
    )
    assert np.isfinite(cross).all() and np.isfinite(same).all()
    assert ((z["mass"] >= 0) & (z["mass"] < 1.00001)).all()
    np.testing.assert_allclose(z["mask"].sum(2), 1, atol=1e-6)
    target = np.array(
        [f.COLORS_LIST.index(f.receiver_scene(i, dw.SEED)[1][0]["color"]) for i in IDS]
    )
    out = dict(
        meta=json.loads(str(z["meta"])),
        hits=int((z["logits"].argmax(-1) == target[:, None]).sum()),
        mass=z["mass"].mean((0, 1)),
        q=geometry(q),
        k=geometry(k),
        kpre=geometry(z["object_pre"]),
    )
    # Test the projected QK identity independently in feature and score space.
    bq = np.einsum("ai,caghd->cghid", phi / 81, q, optimize=True)
    bk = np.einsum("ai,cagd->cgid", phi / 81, k, optimize=True)
    M = (bq @ bk[:, :, None].swapaxes(-1, -2)).reshape(24, 336, 4, 4)
    cos = M / (
        np.linalg.norm(bq, axis=-1)[..., None]
        * np.linalg.norm(bk, axis=-1)[:, :, None, None, :]
    ).reshape(M.shape)
    np.testing.assert_allclose(M, phi.T @ cross @ phi / 81**2, rtol=1e-8, atol=1e-10)
    for key, score in [("cross", cross), ("same", same)]:
        r = evaluate(score, cross if key == "same" else None)
        T = centered(score[TEST].astype(float), True)
        m = phi.T @ T @ phi / 81**2
        e = (m**2).sum((0, 1))
        ratio = e / (T**2).sum() * 81**2
        # Contrast coincident and noncoincident positions for odd test queries.
        row = centered(score[TEST][:, :, ~even].astype(float))
        hit = np.diagonal(row[:, :, :, ~even], axis1=-2, axis2=-1)
        r["coincidence"] = interval((hit * 81 / 80).mean((1, 2)))
        r["positive_heads"] = (hit.mean((0, 2)) > 0).sum()
        r["pooled_argmax"] = interval(
            (row.mean(1).argmax(-1) == np.flatnonzero(~even)).mean(1)
        )
        r["interaction_fraction"] = interval(
            (centered(row, True) ** 2).sum((1, 2, 3)) / (row**2).sum((1, 2, 3))
        )
        r.update(
            matrix=m.mean((0, 1)),
            energy_fraction=ratio,
            per_head=m.mean(0),
            kernel=score[TEST].mean((0, 1), dtype=float),
        )
        if key == "cross":
            r.update(
                cosine=cos[TEST].mean((0, 1)),
                cosine_heads=cos[TEST].mean(0),
                positive=(np.diagonal(m.mean(0), axis1=-2, axis2=-1) > 0).mean(0),
            )
        out[key] = r
        print(
            name,
            key,
            "matrix",
            np.round(r["matrix"], 5),
            "fraction",
            ratio.sum(),
            flush=True,
        )
        for n, v in r.items():
            if isinstance(v, dict):
                print(n, *np.round([v["stacked"][0], v["pooled"][0], v["median"]], 4))
    for key in ["q", "k", "kpre"]:
        print(key, np.round(np.mean(out[key]["per_scene"], 0)[4:], 4))
    return out


def replay(name):
    z = np.load(CACHE / "paired-check.npz")
    gram = z[name][TEST].sum(1)
    balance = np.array([1, -1, -1, -1])
    assert np.max(abs(balance @ gram @ balance) / gram[:, 0, 0]) < 1e-9
    # Signed attribution by inner product. These sum to one but may be negative.
    result = dict(error=float(z["max_error"]), shapes=json.loads(str(z["shapes"])))
    for j, key in enumerate(["fixed_q", "fixed_k", "joint"], 1):
        share = gram[:, 0, j] / gram[:, 0, 0]
        alone = (2 * gram[:, 0, j] - gram[:, j, j]) / gram[:, 0, 0]
        result[key] = dict(share=interval(share), alone=interval(alone))
    return result


def main():
    d = {}
    run = json.loads((OUT / "run.json").read_text())
    assert run["ids"] == IDS and np.array_equal(run["points"], P)
    assert np.array_equal(run["fit"], FIT) and np.array_equal(run["test"], TEST)
    for name in NAMES:
        assert (CACHE / f"paired-{name}.npz").is_file(), name
        d[name] = summarize(name)
        d[name]["replay"] = replay(name)
        assert d[name]["meta"]["revision"] == run["revision"]
        z = np.load(CACHE / f"paired-{name}.npz")
        if name == "trained":
            mask = z["mask"]
            np.testing.assert_allclose(
                z["logits"].reshape(-1, 6),
                np.load(OUT / "pooled.npz")["logits_raw"],
                rtol=0,
                atol=0,
            )
        else:
            np.testing.assert_array_equal(mask, z["mask"])
    if d:
        (OUT / "paired.json").write_text(
            json.dumps(d, default=lambda x: x.tolist(), allow_nan=False)
        )


if __name__ == "__main__":
    main()
