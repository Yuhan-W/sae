"""Analyze fixed locality settings with assignments as resampling units."""

from experiments.visual_binding.duality.local_dual import (
    OUT,
    CACHE,
    P,
    nd,
    rc,
    dw,
    f,
    SEED,
    S,
    R,
    frames,
    weights,
    motion,
    calibrated,
    np,
    json,
)


def save(name, result):
    (OUT / (name + ".json")).write_text(
        json.dumps(result, default=lambda x: x.tolist(), indent=2)
    )


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def interval(x):
    a = np.asarray(x).reshape(len(x), -1).mean(1)
    b = np.random.default_rng(SEED).choice(a, (4000, len(a))).mean(1)
    return [a.mean(), *np.percentile(b, [2.5, 97.5])]


def norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)


def cosine(a, b):
    return ((a / norm(a)) * (b / norm(b))).sum(-1)


def geometry():
    q, k = motion()
    selected = np.array([np.argmin(((P - p) ** 2).sum(-1)) for p in nd.ANCHORS])
    assert np.array_equal(P[selected], nd.ANCHORS)
    k = k.reshape(24, 25, 2, -1)
    q = q.reshape(24, 25, 2, -1)
    kt = np.array(
        [np.load(dw.OUT / f"motion{i}_1.npz")["j"][selected, :, 1] for i in range(8)]
    ).reshape(8, 25, 2, -1)
    train = [f.receiver_scene(i, dw.SEED)[1][0] for i in range(8)]
    novel = np.array(
        [f.receiver_scene(i, dw.SEED)[1][0] not in train for i in nd.assignments()]
    )
    dist = norm(nd.ANCHORS[:, None] - nd.ANCHORS)[..., 0]
    bins = [(0, 0), (0.01, 2), (2.01, 4), (4.01, 6), (6.01, 8), (8.01, 12)]
    out = {}

    def stats(g):
        e = np.linalg.eigvalsh((g + g.swapaxes(-2, -1)) / 2)
        return dict(
            pd=interval(e[..., 0] > 0),
            gain=interval(g.trace(axis1=-2, axis2=-1) / 2),
            low=interval(e[..., 0]),
        )

    def matrix(a, b):
        return (
            ((a.reshape(-1, 6144) @ b.reshape(-1, 6144).T) / 48)
            .reshape(25, 2, len(b), 25, 2)
            .transpose(2, 0, 3, 1, 4)
        )

    def same(g):
        return g[:, np.arange(25), np.arange(25)]

    for mode in ["all", "sparse", "left"]:
        bank = np.load(CACHE / f"{mode}.npz")
        out[mode] = {}
        for name, frame in zip(S, bank["u"]):
            u = frame[selected].reshape(25, 2, -1).astype(float)
            # Normalize each command to one full stacked pre-RoPE Q unit.
            scale = norm(
                rc.rot(u.reshape(25, 2, 48, 128), True).reshape(25, 2, -1)
            ) * np.sqrt(7)
            g = matrix(u / scale, k)
            local = same(g)
            info = dict(
                test=stats(local),
                novel=stats(local[novel]),
                train=stats(same(matrix(u / scale, kt))),
                n_novel=novel.sum(),
            )
            if mode == "all":
                info["distance"] = [
                    stats(g[:, (dist >= a) & (dist <= b)]) for a, b in bins
                ]
                info["cos"] = interval(cosine(u, q))
                # Evaluate a normalized change on the same receiver vs its natural pairing.
                nat = q @ k.swapaxes(-1, -2) / 48
                info["pair_cos"] = interval(
                    cosine(local.reshape(24, 25, 4), nat.reshape(24, 25, 4))
                )
                info["cross_gain_ratio"] = (
                    info["test"]["gain"][0] / info["train"]["gain"][0]
                )
            else:
                held = ~bank["mask"][selected]
                info["held"] = stats(local[:, held])
                info["seen"] = stats(local[:, ~held])
                info["n_held"] = held.sum()
            out[mode][name] = info
    # Compare finite natural Q changes between antipodal, observed positions.
    bank = np.load(CACHE / "all.npz")["u"]
    bank = np.concatenate([bank, calibrated(bank[2])[None]])
    positions = nd.POINTS
    pairs = [
        (i, np.argmin(norm(positions + p)))
        for i, p in enumerate(positions)
        if p[0] > 0 or (p[0] == 0 and p[1] > 0)
    ]
    cache = np.stack(
        [np.load(nd.CACHE / f"move{i}.npz")["q"] for i in nd.assignments()[8:]]
    )
    med = []
    for i, j in pairs:
        p = positions[i]
        assert np.array_equal(positions[j], -p)

        def integral(a, b):
            w = weights(np.linspace(a, b, 65)).mean(0)
            return np.einsum("p,a,spagd->sgd", w, b - a, bank, optimize=True).reshape(
                len(bank), -1
            )

        mid = p * [1, -1]
        straight = integral(-p, p)
        elbow = integral(-p, mid) + integral(mid, p)
        endpoint = np.einsum("a,sagd->sgd", p, frames(bank, p, "end")).reshape(
            len(bank), -1
        )
        n = rc.rot(
            (cache[:, i] - cache[:, j]).reshape(-1, 48, 7, 128).mean(-2)
        ).reshape(16, -1)
        med.append(
            [cosine(n[:, None], z[None]).mean(0) for z in [endpoint, straight, elbow]]
            + [cosine(straight, elbow), (norm(straight - elbow) / norm(straight))[:, 0]]
        )
    out["paths"] = {
        name: dict(zip(["endpoint", "straight", "elbow", "agreement", "path_error"], v))
        for name, v in zip(S + ["cal2"], np.mean(med, 0).T)
    }
    save("geometry", out)
    for name in S:
        a = out["all"][name]
        print(
            name,
            "gain,transfer,cos",
            np.round([a["test"]["gain"][0], a["cross_gain_ratio"], a["cos"][0]], 5),
            "pd",
            np.round([z["pd"][0] for z in a["distance"]], 3),
            "held",
            np.round([out[m][name]["held"]["pd"][0] for m in ["sparse", "left"]], 3),
        )
    print(np.round(np.mean(med, 0), 3))


def target_stats(y, labels):
    target = labels[:, 1:]
    target = target.reshape(*target.shape, *([1] * (y.ndim - 2)))
    hit = y.argmax(-1) == target[..., 0]
    correct = np.take_along_axis(y, target, axis=-1)[..., 0]
    margin = correct - np.where(np.arange(6) == target, -np.inf, y).max(-1)
    center = labels[:, 0].reshape(len(y), *([1] * (y.ndim - 1)))
    return hit, margin, correct - np.take_along_axis(y, center, -1)[..., 0]


def single():
    allrows = read("single")
    assert len(allrows) == 144
    out = {}
    for kind in ["angle", "ray", "corners"]:
        rows = [r for r in allrows if r["kind"] == kind]
        assert [r["i"] for r in rows] == list(range(800, 848))
        labs = np.array([r["labels"] for r in rows])
        y = np.array([r["y"] for r in rows])
        base = np.array([r["base"] for r in rows])
        hit, m, _ = target_stats(y, labs)
        names = rows[0]["methods"]
        gains = rows[0]["gains"]
        check = np.array([r["check"] for r in rows if "check" in r])
        ref = y[[12, 44], :, 0, 1]
        result = dict(
            check_diff=abs(check - ref).max(),
            check_disagree=(check.argmax(-1) != ref.argmax(-1)).sum(),
            base=(base[12:].argmax(-1) == labs[12:, 0]).sum(),
            n=hit[12:, :, 0, 0].size,
        )
        selected = []
        for j, name in enumerate(names):
            a = hit[:12, :, j].sum((0, 1))
            b = m[:12, :, j].mean((0, 1))
            g = max(range(len(gains)), key=lambda k: (a[k], b[k], -k))
            selected.append(g)
        g0 = names.index("pathglobal")

        def get(j, g):
            z = hit[12:, :, j, g]
            return dict(
                gain=gains[g],
                hits=z.sum(),
                all=z.all(1).sum(),
                accuracy=interval(z),
                margin=interval(m[12:, :, j, g]),
                center=(y[12:, :, j, g].argmax(-1) == labs[12:, 0, None]).sum(),
            )

        for j, name in enumerate(names):
            g = selected[j]
            result[name] = dict(
                fixed=get(j, 1),
                dev=get(j, g),
                dev_hits=hit[:12, :, j].sum((0, 1)),
                all_gains=hit[12:, :, j].sum((0, 1)),
                fixed_diff=interval(
                    hit[12:, :, j, 1].astype(float) - hit[12:, :, g0, 1]
                ),
                dev_diff=interval(
                    hit[12:, :, j, g].astype(float) - hit[12:, :, g0, selected[g0]]
                ),
            )
        out[kind] = result
        print(kind, result["n"], result["check_diff"], result["check_disagree"])
        for name in names:
            print(
                name,
                result[name]["all_gains"],
                result[name]["dev"]["gain"],
                result[name]["dev"]["all"],
            )
    save("single_summary", out)


def behavior(mode):
    rows = read(mode)
    assert [r["i"] for r in rows] == list(range(48))
    names = rows[0]["methods"]
    labs = np.array([r["labels"] for r in rows])
    y = np.array([r["base"] for r in rows])

    def field(k):
        return np.array([[a[k] for a in r["items"]] for r in rows])

    assert (y.argmax(-1) == labs).all()
    full = field("full")
    mb = target_stats(y[:, 1:], labs)[2]
    mf = target_stats(full, labs)[2]
    data = {
        k: target_stats(np.array([[a["y"][k] for a in r["items"]] for r in rows]), labs)
        for k in rows[0]["items"][0]["y"]
    }
    out = dict(
        base=interval(mb),
        full=interval(mf),
        full_hits=(full.argmax(-1) == labs[:, 1:]).sum(),
        methods={},
    )
    i0 = names.index("pathglobal")
    loss = mb[..., None] - data["remove"][2]
    rescue = data["restore"][2] - mf[..., None]
    gap = mb[..., None] - data["restore"][2]
    for j, name in enumerate(names):
        result = {
            k: dict(
                hits=h[:, :, j].sum(),
                margin=interval(m[:, :, j]),
                target_center=interval(c[:, :, j]),
            )
            for k, (h, m, c) in data.items()
        }
        result.update(
            norm=field("norm")[:, :, j].mean(),
            energy=interval(field("energy")[:, :, j]),
            loss=interval(loss[:, :, j]),
            restored=interval(rescue[:, :, j]),
            missing=interval(gap[:, :, j]),
            fixed_norm_extra=interval(
                data["normremove"][2][:, :, i0] - data["normremove"][2][:, :, j]
            ),
            extra_loss=interval(loss[:, :, j] - loss[:, :, i0]),
            extra_restoration=interval(rescue[:, :, j] - rescue[:, :, i0]),
            vs_orth=interval(data["orth"][2][:, :, j] - data["remove"][2][:, :, j]),
            loss_fraction=loss[:, :, j].mean() / (mb - mf).mean(),
            restore_fraction=rescue[:, :, j].mean() / (mb - mf).mean(),
        )
        for k in ["orth", "random", "fieldrandom", "normremove", "fieldremove"]:
            if k in result:
                result[k]["loss"] = interval(mb - data[k][2][:, :, j])
        if mode == "ablation":
            result.update(
                fixed_field_extra=interval(
                    data["fieldremove"][2][:, :, i0] - data["fieldremove"][2][:, :, j]
                ),
                size=field("size")[:, :, j].mean(),
                fieldnorm=field("fieldnorm")[:, :, j].mean(),
            )
            choices = ["scale150", "scale300", "scale450", "scale600"]
            best = max(
                choices,
                key=lambda k: (
                    data[k][0][:12, :, j].sum(),
                    data[k][1][:12, :, j].mean(),
                ),
            )
            steered = data[best][0][12:, :, j]
            intact = data["remove"][0][12:, :, j]
            result.update(
                dev_gain=best,
                selected_hits=steered.sum(),
                heldout=dict(
                    wins_and_survives=(steered & intact).sum(),
                    failures_after_removal=(~intact).sum(),
                    native_restore=data["restore"][0][12:, :, j].sum(),
                    native_addition=data["native"][0][12:, :, j].sum(),
                    fixed450=data["scale450"][0][12:, :, j].sum(),
                    same_field=data["field"][0][12:, :, j].sum(),
                ),
            )
        out["methods"][name] = result
        print(
            name,
            "norm energy loss restore_delta",
            np.round(
                [
                    result["norm"],
                    result["energy"][0],
                    result["loss"][0],
                    result["restored"][0],
                ],
                3,
            ),
            "hits",
            [result[k]["hits"] for k in ["remove", "restore", "native"]],
            result.get("selected_hits", ""),
        )
    save(mode + "_summary", out)


def confirm():
    rows = read("confirm")
    out = {}
    for kind in ["corners", "angle", "ray"]:
        sub = [r for r in rows if r["kind"] == kind]
        assert [r["i"] for r in sub] == list(range(848, 896))
        lab = np.array([r["labels"] for r in sub])
        hit, m, _ = target_stats(np.array([r["y"] for r in sub]), lab)
        base = np.array([r["base"] for r in sub])
        z = dict(base=(base.argmax(-1) == lab[:, 0]).sum(), n=hit[:, :, 0].size)
        for j, name in enumerate(sub[0]["methods"]):
            a = hit[:, :, j]
            z[name] = dict(
                hits=a.sum(),
                all=a.all(1).sum(),
                per_slot=a.sum(0),
                accuracy=interval(a),
                margin=interval(m[:, :, j]),
                path1_minus=interval(hit[:, :, 0].astype(float) - a),
            )
        print(kind, z)
        out[kind] = z
    save("confirm_summary", out)


if __name__ == "__main__":
    geometry()
    single()
    behavior("ablation")
    behavior("residual")
    confirm()
