"""Read out coordinates without fitting signs or rotating natural query axes."""

from experiments.visual_binding.geometry.address_alignment import (
    nd,
    dw,
    f,
    np,
    json,
    CACHE,
    OUT,
    NAMES,
    IDS,
    FIT,
    TEST,
    P,
)

AX = np.where((P == 0).any(1))[0]
HELD = np.where((P != 0).all(1))[0]
CARD = np.array([np.where((P == d).all(1))[0].item() for d in dw.D * 3])
PAIRS = np.stack(
    [
        np.array([np.where((P == d).all(1))[0].item() for d in dw.D * r])
        for r in [1, 3, 5]
    ]
)
SLOTS = np.array([nd.grid(i)[3]["slots"] for i in range(48)])
SEED = 2026122211


def center(z):
    return z - z.mean(-2, keepdims=True)


def sec(z):
    return (z[:, 1::2] - z[:, ::2]) / 6


def unpack(x):
    a, b = np.split(x, [1440], axis=0)
    return a.reshape(24, 60, -1), b[:192].reshape(48, 4, -1), b[192:].reshape(24, 4, -1)


def grid_q(x):
    return (x[:, 1:3] - x[:, :1]) * SLOTS[:, 3, :, None] / (448 / 3 / 28)


def fit(xx, yy):
    x = center(xx).reshape(-1, xx.shape[-1])
    y = np.broadcast_to(center(yy), (*xx.shape[:-1], 2)).reshape(-1, 2)
    g = x @ x.T
    return np.linalg.solve(g + np.eye(len(g)) * (g.trace() / len(g) * 0.01), y).T @ x


def build_axes(q, gq, ctrl, k):
    # Global K-only dual from numerical derivatives along the coordinate axes.
    kd = np.stack(
        [sec(k[FIT][:, p]) * 3 / r for p, r in zip(PAIRS, [1, 3, 5])]
    ).reshape(-1, 2, k.shape[-1])

    def ridge_dual(x):
        z = x.reshape(-1, x.shape[-1])
        gram = z @ z.T
        return (
            np.linalg.solve(
                gram + np.eye(len(gram)) * gram.trace() / len(gram) * 0.01,
                np.tile(np.eye(2), (len(x), 1)),
            ).T
            @ z
        )

    u = sec(q[FIT][:, CARD])
    v = sec(ctrl[FIT])
    return dict(
        natural=u.mean(0),
        fixed=v.mean(0),
        specific=(u - v).mean(0),
        same_image=grid_q(gq).mean(0),
        four=fit(k[FIT][:, CARD], P[CARD]),
        axial=fit(k[FIT][:, AX], P[AX]),
        all=fit(k[FIT], P),
        dual=ridge_dual(kd),
        random=np.linalg.qr(np.random.default_rng(SEED).normal(size=(k.shape[-1], 2)))[
            0
        ].T,
    )


def corr(a, p):
    a, p = np.broadcast_arrays(a, p)
    num = (a * p).sum((-3, -2))
    den = np.sqrt((a * a).sum((-3, -2)) * (p * p).sum((-3, -2)))
    return num / np.maximum(1e-25, den)


def address(k, u):
    return center(k) @ u.T / 48


def metrics(k, u):
    z = address(k, u)
    a = center(z[TEST][:, HELD])
    p = P[HELD][None]
    rng = np.random.default_rng(SEED)
    rows = rng.integers(len(a), size=(1000, len(a)))
    r = corr(a, p)
    ci = np.percentile(corr(a[rows], p), [2.5, 97.5], axis=0)
    # A single positive scalar learned on the four fit positions, no axis flips.
    ref = center(z[FIT][:, CARD])
    slope = max(0, float((ref * P[CARD]).sum() / max(1e-30, (ref**2).sum())))
    affine = np.linalg.lstsq(
        ref.reshape(-1, 2), np.tile(P[CARD], (len(ref), 1)), rcond=1e-10
    )[0]
    affine_r2 = 1 - ((a @ affine - p) ** 2).sum() / ((p**2).sum() * len(a))
    angle = np.degrees(
        np.arctan2(abs(a[..., 0] * p[..., 1] - a[..., 1] * p[..., 0]), (a * p).sum(-1))
    )
    r2 = 1 - ((slope * a - p) ** 2).sum() / ((p**2).sum() * len(a))
    absolute = (k[TEST][:, HELD] @ u.T - k[FIT][:, CARD].mean((0, 1)) @ u.T) / 48
    absolute_r2 = 1 - ((slope * absolute - p) ** 2).sum() / ((p**2).sum() * len(a))
    j = z[TEST][:, nd.INDEX]
    jac = (j[:, :, 1::2] - j[:, :, ::2]) / 2
    eig = np.linalg.eigvalsh((jac + jac.swapaxes(-2, -1)) / 2)
    double = jac[:, (nd.ANCHORS != 0).all(1)]
    ep = np.linalg.eigvalsh((double + double.swapaxes(-2, -1)) / 2)
    return dict(
        r=r,
        ci=ci,
        r2=r2,
        affine_r2=affine_r2,
        absolute_r2=absolute_r2,
        median_angle=np.median(angle),
        quadrant=((a * p) > 0).all(-1).mean(),
        slope=slope,
        positive=(eig[..., 0] > 0).mean(),
        off_axis_positive=(ep[..., 0] > 0).mean(),
        gain=jac.trace(axis1=-2, axis2=-1).mean() / 2,
        std=a.std((0, 1)),
        cos=float(
            (a * p).sum()
            / (np.linalg.norm(a) * np.linalg.norm(p) * np.sqrt(len(a)) + 1e-25)
        ),
        mean_scene_r=np.mean([corr(b[None], p) for b in a], 0),
        single_scene_r=np.array([corr(b[None], p) for b in a]),
        projection_norm=np.linalg.norm(u, axis=1),
    )


def natural_controls(q, k, gk):
    x = center(k[TEST][:, HELD])

    def angular(z):
        return (z * P[HELD]).sum((-2, -1)) / (
            np.linalg.norm(z, axis=(-2, -1)) * np.linalg.norm(P[HELD]) + 1e-24
        )

    rng = np.random.default_rng(SEED)
    donors = sec(q[FIT][:, CARD])
    null = []
    for ds in np.array_split(rng.choice([-1, 1], (256, len(FIT), 2)), 8):
        axes = np.einsum("nsa,sad->nad", ds, donors, optimize=True) / len(donors)
        z = x.reshape(-1, x.shape[-1]) @ axes.reshape(-1, x.shape[-1]).T
        z = z.reshape(len(x), len(HELD), len(ds), 2).transpose(2, 0, 1, 3)
        null.extend(angular(z).mean(1))
    natural = angular(x @ donors.mean(0).T).mean()
    matched = sec(q[TEST][:, CARD])
    single = angular(x[None] @ donors[:, None].swapaxes(-1, -2))
    # Distinct input source: learn from movement, read the four objects in one image.
    grid = center(gk) @ donors.mean(0).T / 48
    sg = center(SLOTS)
    return dict(
        null_quantiles=np.percentile(null, [2.5, 50, 97.5]),
        natural=natural,
        within=angular(x @ matched.swapaxes(-1, -2)).mean(),
        single_mean=single.mean(),
        single_by_source=single.mean(1),
        movement_to_grid=corr(grid, sg),
        grid_sign=(
            (grid[:, 1:3] - grid[:, :1]).diagonal(axis1=1, axis2=2) * SLOTS[:, 3] > 0
        ).mean(0),
    )


def extra(q, gq, ctrl, k):
    # Rotate which two colors are used for each shape. Only the four source positions enter.
    results = []
    for shift in (0, 2, 4):
        donors = np.array(
            [i for i in range(24) if (i % 6 - 2 * (i // 6) - shift) % 6 < 2]
        )
        test = np.setdiff1d(np.arange(24), donors)

        def calc(u):
            z = address(k[test][:, HELD], u)
            a = P[HELD]
            p = a[None]
            ang = np.degrees(
                np.arctan2(
                    abs(z[..., 0] * p[..., 1] - z[..., 1] * p[..., 0]), (z * p).sum(-1)
                )
            )
            return dict(
                r=corr(z, p),
                median_angle=np.median(ang),
                p90_angle=np.percentile(ang, 90),
                quadrant=((z * p) > 0).all(-1).mean(),
                std=z.std((0, 1)),
            )

        results.append(
            dict(
                natural=calc(sec(q[donors][:, CARD]).mean(0)),
                fixed=calc(sec(ctrl[donors]).mean(0)),
                four=calc(fit(k[donors][:, CARD], P[CARD])),
            )
        )
    return results


def noise():
    # A different synthetic model: shared, arbitrary site IDs in the same ambient dimension.
    rng = np.random.default_rng(SEED)
    codes = rng.standard_normal((60, 6144))
    k = np.broadcast_to(codes, (24, 60, 6144))
    info = {
        key: metrics(k, fit(k[FIT][:, j], P[j]))
        for key, j in [("four", CARD), ("axial", AX), ("all", np.arange(60))]
    }
    (OUT / "random_sites.json").write_text(
        json.dumps(info, default=lambda x: x.tolist(), indent=2)
    )


def rows_check(k, u):
    # Within each row remove across-column means. A separate fit uses only three
    # symmetric horizontal pairs on y=0 and never observes a test row.
    def within(a):
        out = a.copy()
        for y in np.unique(P[HELD, 1]):
            j = (P[:, 1] == y) & (P[:, 0] != 0)
            out[:, j] = center(a[:, j])
        return out

    row = P[:, 1] == 0
    kx = within(k)
    x = fit(k[FIT][:, row], P[row])[0]
    indices = {n: v[0] for n, v in u.items() if n in ["four", "natural", "same_image"]}
    indices["horizontal_fit"] = x
    result = {}
    for name, vector in indices.items():
        a = center(k[TEST][:, HELD]) @ vector
        b = kx[TEST][:, HELD] @ vector
        p = P[HELD, 0]

        def cos(a, b):
            return (a * b).sum() / (
                np.linalg.norm(a) * np.linalg.norm(np.broadcast_to(b, a.shape))
            )

        result[name] = dict(
            overall_x=cos(a, p),
            within_row_x=cos(b, p),
            within_rms_ratio=np.linalg.norm(b) / np.linalg.norm(a),
        )
    clean = center(k[TEST][:, HELD])
    result["within_row_k_energy"] = (
        np.linalg.norm(kx[TEST][:, HELD]) ** 2 / np.linalg.norm(clean) ** 2
    )
    # The balanced physical lattice gives equal X and Y energy. Compare measured gains.
    slope = np.linalg.lstsq(
        np.tile(P[HELD], (len(TEST), 1)),
        address(k[TEST][:, HELD], u["natural"]).reshape(-1, 2),
        rcond=None,
    )[0]
    result["linear_map"] = slope
    sv = np.linalg.svd(slope, compute_uv=False)
    result["gain_ratio"] = sv[-1] / sv[0]
    return result


def analyze():
    noise()
    uall = {}
    maps = {}
    summary = {}
    targets = np.array(
        [
            [f.COLORS_LIST.index(o["color"]) for o in f.receiver_scene(i, dw.SEED)[1]]
            for i in IDS
        ]
    )
    gridtarget = np.array([nd.grid(i)[3]["labels"] for i in range(48)])
    for name in NAMES:
        if not (CACHE / f"{name}.npz").exists():
            continue
        data = np.load(CACHE / f"{name}.npz")
        q, gq, ctrl = unpack(
            nd.rc.rot(data["q"].reshape(-1, 48, 128)).reshape(-1, 6144)
        )
        k, gk, _ = unpack(data["k"].astype(float))
        pre = unpack(data["pre"].astype(float))[0]
        y, gy, cy = unpack(data["logits"])
        m = build_axes(q, gq, ctrl, k)
        uall[name] = m["natural"]
        result = {n: metrics(k, u) for n, u in m.items()}
        raw = unpack(data["q"].astype(float))
        preaxes = build_axes(*raw, pre)
        result["pre"] = {
            key: metrics(pre, preaxes[key])
            for key in ["natural", "four", "axial", "all", "same_image"]
        }
        result["row_check"] = rows_check(k, m)
        result["folds"] = extra(q, gq, ctrl, k)
        result["controls"] = natural_controls(q, k, gk)
        result["hits"] = dict(
            move=(y.argmax(-1) == targets[:, 0, None]).sum(),
            grid=(gy.argmax(-1) == gridtarget).sum(),
            fixed=(cy.argmax(-1) == targets[:, 1, None]).sum(),
        )
        if name == "trained":
            orig = np.stack(
                [
                    np.load(nd.CACHE / f"move{i}.npz")["q"]
                    .reshape(60, 48, 7, 128)
                    .mean(2)
                    for i in IDS
                ]
            )
            res = np.stack(
                [np.load(nd.CACHE / f"move{i}.npz")["k"].reshape(60, -1) for i in IDS]
            )
            result["replication"] = dict(
                q_error=np.linalg.norm(raw[0] - orig.reshape(raw[0].shape))
                / np.linalg.norm(orig),
                k_error=np.linalg.norm(k - res) / np.linalg.norm(res),
                grid_max=abs(gy - np.load(nd.OUT / "checks.npz")["base"]).max(),
            )
        # Random orthonormal readers, scored without selecting a favorable seed.
        rng = np.random.default_rng(SEED)
        a = np.stack(
            [np.linalg.qr(rng.normal(size=(6144, 2)))[0].T for _ in range(256)]
        )
        x = center(k[TEST][:, HELD])
        r = (
            (x.reshape(-1, 6144) @ a.reshape(-1, 6144).T)
            .reshape(16, 48, 256, 2)
            .transpose(2, 0, 1, 3)
        )
        rcorr = corr(r, P[HELD])
        result["random_band"] = np.percentile(rcorr, [2.5, 50, 97.5], axis=0)
        result["random_best_min_r"] = rcorr.min(-1).max()
        # Effective addresses computed separately for each layer.
        layers = {}
        for key in ["natural", "same_image", "fixed"]:
            zz = (
                np.einsum(
                    "ipld,ald->lipa",
                    center(k[TEST][:, HELD]).reshape(16, 48, 12, -1),
                    m[key].reshape(2, 12, -1),
                )
                / 4
            )
            layers[key] = corr(zz, P[HELD])
        result["layers"] = layers
        maps[name + "_key"] = k[TEST].mean(0)
        for n, u in m.items():
            maps[name + "_" + n] = address(k[TEST], u)
        summary[name] = result
        print(name, result["hits"], result.get("replication"))
        for key in m:
            print(
                key,
                np.round(result[key]["r"], 3),
                np.round(
                    [
                        result[key]["r2"],
                        result[key]["off_axis_positive"],
                        result[key]["gain"],
                    ],
                    5,
                ),
            )
        print("pre", [(n, np.round(v["r"], 2)) for n, v in result["pre"].items()])
        print("controls", result["controls"])
    for name in summary:
        k = unpack(np.load(CACHE / f"{name}.npz")["k"].astype(float))[0]
        source = "init0" if name == "trained" else "trained"
        if source in uall:
            summary[name]["cross"] = metrics(k, uall[source])
            maps[name + "_cross"] = address(k[TEST], uall[source])
    if len(summary) != len(NAMES):
        raise FileNotFoundError(
            "Run the collection stage for every model before analysis."
        )
    np.savez_compressed(
        OUT / "maps.npz", **maps, p=P, ids=IDS, fit=FIT, test=TEST, held=HELD
    )
    (OUT / "summary.json").write_text(
        json.dumps(summary, default=lambda x: x.tolist(), indent=2)
    )


if __name__ == "__main__":
    analyze()
