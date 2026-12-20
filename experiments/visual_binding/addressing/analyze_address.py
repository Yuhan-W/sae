"""Geometry and prospective readout metrics for the frozen address probes."""

import json
import numpy as np
from experiments.visual_binding.addressing.address_space import (
    f,
    ac,
    ROOT,
    OUT,
    SEED,
    derivatives,
    solve,
    source,
    tables,
    EXTRA,
)


def coherence(x):
    return (x.mean(0) ** 2).sum() / (x**2).sum() * len(x)


def stability():
    j = derivatives()[48:]
    c, s = tables()
    results = {"K": coherence(j)}
    pairs = {}
    for name, u in solve().items():
        a = u.reshape(2, 48, 7, 128)
        v = a * c + np.concatenate([-a[..., 64:], a[..., :64]], -1) * s
        g = np.einsum("ahkd,nbhd->nhkab", v, j)
        z = g.mean((1, 2))
        pairs[name] = z
        per = (g.mean(0) ** 2).sum((-1, -2)) / (g**2).mean(0).sum((-1, -2))
        diag = z.diagonal(axis1=1, axis2=2)
        results[name] = dict(
            mean=z.mean(0).tolist(),
            sd=z.std(0).tolist(),
            positive=(diag > 0).sum(0).tolist(),
            dominant=(diag > abs(z[:, [0, 1], [1, 0]])).sum(0).tolist(),
            coherence=coherence(z),
            unpooled=coherence(g),
            head_quartiles=np.quantile(per, [0.25, 0.5, 0.75]).tolist(),
            layers=[
                coherence(x.mean(2))
                for x in g.reshape(48, 12, 28, 2, 2).transpose(1, 0, 2, 3, 4)
            ],
        )
        print(
            name,
            results[name]["positive"],
            results[name]["dominant"],
            coherence(z),
            coherence(g),
            np.median(per),
        )
    print("K", results["K"])
    np.savez(OUT / "pairs.npz", **pairs)
    for kind in ["grid", "angle"]:
        rows = json.loads((OUT / f"{kind}.json").read_text())["rows"]
        lab = np.array([r["labels"][1:] for r in rows])
        results[kind] = {}
        for k in rows[0]:
            if k.endswith(("150", "300")):
                y = np.array([r[k] for r in rows])
                hits = y.argmax(-1) == lab
                results[kind][k] = hits.sum(0).tolist()
                print(kind, k, hits.sum(), hits.sum(0))
    (OUT / "stability.json").write_text(json.dumps(results, indent=2))


def objects(i, kind):
    from PIL import ImageColor

    im, _, r = source(i, kind)
    w = np.stack(
        [
            (np.asarray(im) == ImageColor.getrgb(f.COLORS[o["color"]]))
            .all(-1)
            .reshape(16, 28, 16, 28)
            .sum((1, 3))
            .flatten()
            for o in r["objects"]
        ]
    )
    assert w.sum(1).min() > 0
    return im, r, w / w.sum(1, keepdims=True)


def features(i, kind, scan):
    a = np.load(ROOT / f"{kind}{i}.npz")
    im, r, w = objects(i, kind)
    lab = np.array(r["labels"])
    y = a["scan"] if scan is None else np.array(scan[i]["scores"])
    indices = [np.linalg.norm(f.SCAN - z, axis=1).argmin() for z in a["z"][:13]]
    delta = abs(y[indices] - a["y"][:13]).max()
    b = a["b"].reshape(-1, 256)
    d = a["diff"][0].reshape(2, -1, 256)
    physical = f.SCAN @ np.array(r["pos"]).T / 149
    projected = f.SCAN @ d.mean(1) @ w.T
    baseline = np.broadcast_to(b.mean(0) @ w.T, projected.shape)

    # Preserve the nonvisual partition as a single extra logit at zero.
    def distribution(b, d):
        prob = b[None] + np.einsum("za,ahp->zhp", f.SCAN.astype("f"), d)
        shift = np.maximum(prob.max(-1, keepdims=True), 0)
        prob -= shift
        np.exp(prob, out=prob)
        prob /= np.exp(-shift) + prob.sum(-1, keepdims=True)
        mass = (prob @ (w.T > 0).astype("f")).transpose(0, 2, 1)
        return mass

    mass = distribution(b, d)
    shared_base = distribution(b.mean(0, keepdims=True), d)
    shared_slope = distribution(b, d.mean(1, keepdims=True))
    x = dict(
        physical=physical[..., None],
        physicalB=np.stack([physical, baseline], -1),
        address=projected[..., None],
        addressB=np.stack([projected, baseline], -1),
        pooled=mass.mean(-1, keepdims=True),
        heads=mass,
        shared_base=shared_base,
        shared_slope=shared_slope,
    )
    yy = y[:, lab]

    def center(v):
        return v - v.mean(1, keepdims=True)

    return dict(
        i=i,
        kind=kind,
        x={k: center(v) for k, v in x.items()},
        y=center(yy),
        full=y,
        lab=lab,
        delta=float(delta),
        err=a["err"],
    )


def margin(y):
    return y - np.where(np.eye(y.shape[1], dtype=bool), -np.inf, y[:, None, :]).max(2)


def compare(row, coef):
    y = row["full"]
    lab = row["lab"]
    true = margin(y)[:, lab]
    out = {}
    for k, x in row["x"].items():
        pred = x @ coef[k]
        if k in ("address", "physical"):
            pred = x[..., 0]
        pm = margin(pred)
        idx = pm.argmax(0)
        budget = np.linalg.norm(f.SCAN, axis=1)

        def first(m):
            return np.where(m > 0, budget[:, None], np.inf).min(0)

        real = first(true)
        est = first(pm)
        good = np.isfinite(real) & np.isfinite(est)
        good[0] = False
        # Compare best angles only for strict reachable targets with nonzero maxima.
        opt = f.SCAN[true.argmax(0)]
        cmd = f.SCAN[idx]
        norm = np.linalg.norm(opt, axis=1) * np.linalg.norm(cmd, axis=1)
        valid = good & (norm > 0)
        angle = np.rad2deg(
            np.arccos(np.clip((opt * cmd).sum(1)[valid] / norm[valid], -1, 1))
        )
        win = pred.argmax(1)
        unseen = ~np.isin(np.arange(225), [112, 113, 111, 127, 97])
        out[k] = dict(
            unseen=int((lab[win] == y.argmax(1))[unseen].sum()),
            correct=int((lab[win] == y.argmax(1)).sum()),
            reachable=(true.max(0)[1:] > 0).tolist(),
            predicted=pm.max(0)[1:].tolist(),
            hit=(true[idx, np.arange(len(idx))][1:] > 0).tolist(),
            angle=angle.tolist(),
            strength=abs(real[good] - est[good]).tolist(),
        )
    return out


def aggregate(rows):
    from scipy.stats import rankdata

    result = {}
    for k in rows[0]:
        a = [r[k] for r in rows]

        def cat(name):
            return np.concatenate([v[name] for v in a])

        y = cat("reachable")
        s = cat("predicted")
        n = y.sum()
        auc = (
            (rankdata(s)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
            if 0 < n < len(y)
            else None
        )
        result[k] = dict(
            unseen=sum(r["unseen"] for r in a) / (220 * len(a)),
            accuracy=sum(r["correct"] for r in a) / (225 * len(a)),
            auc=auc,
            reachable=int(n),
            total=len(y),
            command=int(cat("hit").sum()),
            strict=int((s > 1e-7).sum()),
        )
        for name in ["angle", "strength"]:
            vals = cat(name)
            result[k][name] = [float(np.median(vals)) if len(vals) else None, len(vals)]
    return result


def predict():
    rows = []
    for kind in f.LAYOUTS + EXTRA:
        scan = (
            json.loads((f.OUT / f"scan_{kind}.json").read_text())["rows"]
            if kind in f.LAYOUTS
            else None
        )
        for i in range(24 if scan else 12):
            rows.append(features(i, kind, scan))
        print(kind, flush=True)
    train = [r for r in rows if r["kind"] in f.LAYOUTS and r["i"] < 12]
    test = [r for r in rows if r["kind"] in EXTRA or r["i"] >= 12]
    y = np.concatenate([r["y"].flatten() for r in train])
    coef = {}
    for k in train[0]["x"]:
        x = np.vstack(
            [r["x"][k].reshape(len(r["y"].flatten()), -1) for r in train]
        ).astype(float)
        gram = x.T @ x
        coef[k] = np.linalg.solve(
            gram + np.eye(len(gram)) * 0.01 * gram.trace() / len(gram), x.T @ y
        )
    result = {}
    details = {}
    for kind in f.LAYOUTS + EXTRA:
        details[kind] = [compare(r, coef) for r in test if r["kind"] == kind]
        result[kind] = aggregate(details[kind])
    for name, kinds in [("held", f.LAYOUTS), ("extra", EXTRA)]:
        result[name] = aggregate(sum([details[k] for k in kinds], []))
        print(name, result[name])
    e = np.stack([r["err"] for r in rows]).astype(float)
    result["relative_error"] = np.sqrt(
        e[:, :, 0].sum((0, 2, 3)) / e[:, :, 1].sum((0, 2, 3))
    ).tolist()
    result["max_logit_delta"] = max(r["delta"] for r in rows)
    result["target"] = {
        k: sum(a["heads"]["reachable"][1] for a in details[k]) for k in details
    }
    (OUT / "prediction.json").write_text(json.dumps(result, indent=2))
    (OUT / "decisions.json").write_text(json.dumps(details))
    np.savez(OUT / "coefficients.npz", **coef)
    print(result["relative_error"], result["max_logit_delta"], result["target"])


def audit():
    j = derivatives()
    c, s = tables()
    out = {}

    def paired(x):
        a = np.random.default_rng(SEED).integers(len(x), size=(5000, len(x)))
        return [float(x.mean()), *np.quantile(x[a].mean(1), [0.025, 0.975]).tolist()]

    for name, mask in [
        ("checkerboard", ((np.arange(96) % 4 + np.arange(96) // 4) % 2) == 0),
        ("left", np.arange(96) % 4 < 2),
        ("right", np.arange(96) % 4 >= 2),
        ("upper", np.arange(96) % 16 < 8),
        ("lower", np.arange(96) % 16 >= 8),
    ]:
        u = solve(j[mask])["dual"].reshape(2, 48, 7, 128).mean(2)
        v = u * c + np.concatenate([-u[..., 64:], u[..., :64]], -1) * s
        g = np.einsum("ahd,nbhd->nab", v, j[~mask])
        out[name] = dict(
            by_anchor=(g.reshape(6, 8, 2, 2).mean(0) / 48).tolist(),
            coherence=coherence(g),
            positive=(g.diagonal(axis1=1, axis2=2) > 0).sum(0).tolist(),
            dominant=(g.diagonal(axis1=1, axis2=2) > abs(g[:, [0, 1], [1, 0]]))
            .sum(0)
            .tolist(),
        )
    for kind in ["grid", "angle"]:
        rows = json.loads((OUT / f"confirm_{kind}.json").read_text())["rows"]
        hit = {
            k: np.array([np.argmax(r[k], 1) == r["labels"][1:] for r in rows])
            for k in ["dual", "native", "contrast", "random", "tangent"]
        }
        out[kind] = {k: v.sum(0).tolist() for k, v in hit.items()}
        out[kind]["difference"] = paired(hit["dual"].mean(1) - hit["native"].mean(1))
    for i, gap in [(44, 20), (45, 30)]:
        raw = np.load(ac.OUT / f"attention/{i}-{gap}.npz")
        a = np.load(ROOT / f"case{gap}{i}.npz")
        y = np.array(json.loads((OUT / f"case{i}.json").read_text())["scores"])
        indices = [np.linalg.norm(f.SCAN - z, axis=1).argmin() for z in a["z"][:13]]
        np.testing.assert_array_equal(a["y"][:13], y[indices])
        ids = [ac.ANGLES.index(deg) + 1 for deg in [45 - gap, 45, 45 + gap]]
        out[str(i)] = dict(
            delta=float(abs(a["y"][-3:] - raw["logits"][ids]).max()),
            flips=int((a["y"][-3:].argmax(1) != raw["logits"][ids].argmax(1)).sum()),
        )
    a = np.load(ROOT / "case3045.npz")
    b = np.load(ac.OUT / "attention/45-30.npz")["attention"]
    w = objects(45, "case30")[2] > 0
    for h in [3, 19]:
        p = b[[0, ac.ANGLES.index(75) + 1], 4, h] @ w.T
        out["45"][str(h)] = dict(
            mass=p.tolist(), log_ratio=np.log(p[:, 3] / p[:, 0]).tolist()
        )
    out["45"]["cosines"] = []
    for d in (a["multi"][:, 10], a["diff"][0, :, 4], a["diff"][1, :, 4]):
        x = d[:, [3, 19]]
        x -= x.mean(-1, keepdims=True)
        out["45"]["cosines"].append(
            float(
                np.sum(x[:, 0] * x[:, 1])
                / np.linalg.norm(x[:, 0])
                / np.linalg.norm(x[:, 1])
            )
        )
    (OUT / "audit.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    stability()
    predict()
    audit()
