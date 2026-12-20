"""Held-out pairing tests and single-write summaries."""

import json
import numpy as np
from experiments.visual_binding.duality.dual_write import OUT, POINTS, ad, axis_sets, spatial_indices, SEED


def read(k):
    return json.loads((OUT / f"{k}.json").read_text())


def rotation(u):
    c, s = ad.tables().astype(float)
    x = u.reshape(2, 48, 7, 128).mean(2)
    return x * c + np.concatenate([-x[..., 64:], x[..., :64]], -1) * s


def geometry():
    j = np.array(
        [[np.load(OUT / f"motion{i}_{c}.npz")["j"] for c in [0, 1]] for i in range(8)]
    ).astype(float)
    assert j.shape == (8, 2, 45, 2, 2, 48, 128)
    fields = {}

    def pair(u, x):
        return np.einsum("agd,icpbgd->icpab", rotation(u), x, optimize=True) / 48

    for k, u in {**axis_sets(), "native": ad.solve()["native"]}.items():
        fields[k] = pair(u, j[:, :, :, :, 1])
    # Match sample count, context, directions and split for both representations.
    pos = np.array(POINTS)
    for side, idx in spatial_indices().items():
        for n, label in enumerate(["pre", "post"]):
            x = j[:, :, :, :, n]
            fit = x[:4, 1][:, idx].reshape(-1, 2, 48, 128)
            fields[label + "_" + side] = pair(ad.solve(fit)["dual"], x[4:])
    results = {}
    for k, g in fields.items():
        sym = (g + g.swapaxes(-1, -2)) / 2
        lam = np.linalg.eigvalsh(sym)[..., 0]
        diag = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        d = np.einsum("ua,...ab,ub->...u", diag, g, diag)
        results[k] = dict(
            pd=(lam > 0).mean((0, 2)).tolist(),
            diagonal=(d > 0).mean((0, 2, 3)).tolist(),
            min_eigen=np.quantile(lam, [0.05, 0.5, 0.95]).tolist(),
            Xsign=(g[..., 0, 0] > 0).mean((0, 2)).tolist(),
            Ysign=(g[..., 1, 1] > 0).mean((0, 2)).tolist(),
            horizontal=[
                round(float(g[:, :, pos[:, 0] == v, 0, 0].mean()), 4)
                for v in range(-6, 7, 2)
            ],
            x_sign=[
                round(float((g[:, :, pos[:, 0] == v, 0, 0] > 0).mean()), 4)
                for v in range(-6, 7, 2)
            ],
        )
        print(
            k,
            np.round(results[k]["pd"], 3),
            results[k]["horizontal"],
            results[k]["x_sign"],
        )
    np.savez(OUT / "maps.npz", **fields)
    (OUT / "geometry.json").write_text(json.dumps(results, indent=2))


def counts(rows, k):
    y = np.array([r[k] for r in rows])
    lab = np.array([r["labels"][1:] for r in rows])
    hit = y.argmax(-1) == lab
    m = np.take_along_axis(y, lab[..., None], axis=2)[..., 0] - np.where(
        np.arange(6) == lab[..., None], -np.inf, y
    ).max(2)
    return dict(
        n=hit.sum(0).tolist(),
        all=int(hit.all(1).sum()),
        margin=m.mean(0).tolist(),
        ties=int((m == 0).sum()),
        strict=(m > 0).sum(0).tolist(),
    )


def behavior():
    results = {}
    for kind in ["grid", "transfer", "angle"]:
        rows = read("test_" + kind)["rows"]
        assert [r["i"] for r in rows] == list(range(244, 292))
        keys = [
            k
            for k in rows[0]
            if k not in ["labels", "pos", "objects", "i", "kind", "base"]
        ]
        results[kind] = {k: counts(rows, k) for k in keys}
        results[kind]["base"] = sum(
            int(np.argmax(r["base"]) == r["labels"][0]) for r in rows
        )
        print(kind, results[kind]["base"])
        for k in keys:
            print(k, results[kind][k]["n"], results[kind][k]["all"])
    (OUT / "behavior.json").write_text(json.dumps(results, indent=2))


def diagonal():
    from experiments.visual_binding.duality.dual_write import broader

    u = broader()
    axes = dict(
        all=u["original"],
        native=ad.solve()["native"],
        **{k: v for k, v in u.items() if k.startswith("post_")},
    )
    x = np.array(
        [[np.load(OUT / f"diag{i}_{c}.npz")["j"] for c in [0, 1]] for i in range(4, 8)]
    )
    results = {}
    for name, v in axes.items():
        g = np.load(OUT / "maps.npz")[name][-4:]
        diag = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        actual = (
            np.einsum("ua,agd,icpugd->icpu", diag, rotation(v), x, optimize=True) / 48
        )
        pred = np.einsum("ua,...ab,ub->...u", diag, g, diag)
        lam = np.linalg.eigvalsh((g + g.swapaxes(-1, -2)) / 2)[..., 0]
        flip = (actual <= 0).any(-1)
        results[name] = dict(
            corr=float(np.corrcoef(actual.ravel(), pred.ravel())[0, 1]),
            rel=float(np.linalg.norm(pred - actual) / np.linalg.norm(actual)),
            sign=float(((pred > 0) == (actual > 0)).mean()),
            positive=int((actual > 0).sum()),
            total=actual.size,
            pd_count=int((lam > 0).sum()),
            pd_fail=int(((lam > 0) & flip).sum()),
            other_count=int((lam <= 0).sum()),
            other_fail=int(((lam <= 0) & flip).sum()),
        )
        print(name, results[name])
    (OUT / "oblique.json").write_text(json.dumps(results, indent=2))


def summarize():
    out = {}
    for dataset in [
        "diagnostic",
        "confirm_grid",
        "confirm_angle",
        "corners",
        "gain_val",
    ]:
        data = read(dataset)
        rows = data["rows"]
        assert len(rows) == 48
        keys = [
            k
            for k in rows[0]
            if k
            not in [
                "labels",
                "pos",
                "objects",
                "i",
                "kind",
                "base",
                "metrics",
                "probes",
            ]
        ]
        results = {k: counts(rows, k) for k in keys}
        results["base"] = sum(int(np.argmax(r["base"]) == r["labels"][0]) for r in rows)
        for k in keys:
            print(dataset, k, results[k]["n"], results[k]["all"])
        if dataset == "diagnostic":
            for i, name in enumerate(data["names"]):
                y = np.array([r["probes"][i][1][2] for r in rows])
                if name != "prior":
                    ref = np.array([r[name][2] for r in read("test_grid")["rows"]])
                    results[name + "_check"] = dict(
                        max_abs=float(abs(y - ref).max()),
                        flips=int((y.argmax(1) != ref.argmax(1)).sum()),
                    )
                results[name] = {
                    f"{a}_{b}": np.mean(
                        [r["metrics"][a][b][i] for r in rows], 0
                    ).tolist()
                    for a in ["q", "field"]
                    for b in ["cos", "rel"]
                }
                results[name]["alignment"] = np.mean(
                    [r["metrics"]["alignment"][i] for r in rows], 0
                ).tolist()
        if dataset in ["corners", "gain_val"]:
            for k in keys:
                lab = np.array([r["labels"] for r in rows])
                y = np.array([r[k] for r in rows]).argmax(-1)
                mat = (y[:, :, None] == lab[:, None, :]).sum(0)
                results[k]["matrix"] = np.column_stack([mat, 48 - mat.sum(1)]).tolist()
                outer = np.take_along_axis(
                    np.array([r[k] for r in rows]), lab[:, None, 1:], axis=2
                )
                ok = outer.argmax(2) == np.arange(4)
                strict = outer.diagonal(axis1=1, axis2=2) > np.where(
                    np.eye(4), -np.inf, outer
                ).max(-1)
                results[k]["corner_only"] = dict(
                    correct=int(ok.sum()),
                    all=int(ok.all(1).sum()),
                    strict=int(strict.sum()),
                )
                hits = (y == lab[:, 1:]).mean(1)
                draws = np.random.default_rng(SEED).integers(48, size=(5000, 48))
                results[k]["ci"] = np.quantile(
                    hits[draws].mean(1), [0.025, 0.975]
                ).tolist()
        if dataset == "gain_val":
            results["choice"] = data["choice"]
        out[dataset] = results
    (OUT / "summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    geometry()
    diagonal()
    behavior()
    summarize()
