"""Evaluation with assignment-level uncertainty for third-axis controls."""

import numpy as np
import json
from experiments.visual_binding.duality.radial_control import OUT, SEED, read, POS, rot, load, norm, CACHE


def null():
    # Preserve per-head query norms. Project noise off XY in the same metric.
    a = np.load(OUT / "fit.npz")
    xy = a["xy"]
    rng = np.random.default_rng(SEED + 1)
    v = rng.normal(size=(512, 336, 128)).astype("f")
    v = norm(v) * np.linalg.norm(a["radial"].reshape(336, 128), axis=-1)[None, :, None]
    v = v.reshape(512, -1)
    cov = np.mean(
        [
            np.load(CACHE.parent / f"balanced-key-fields/channels{i}.npz")["channel"]
            for i in range(2)
        ],
        0,
    )
    c, s = np.load(CACHE.parent / "balanced-key-fields/channels0.npz")["tables"]
    axy = rot(xy.reshape(2, 48, 7, 128)) @ cov
    dual = (axy * c - np.concatenate([-axy[..., 64:], axy[..., :64]], -1) * s).reshape(
        2, -1
    )
    v = norm(v - (v @ dual.T) @ np.linalg.inv(xy @ dual.T) @ xy)
    x = load("k")[16:].reshape(8, len(POS), 48, 128)
    score = (
        rot(v.reshape(-1, 48, 7, 128)).sum(2).reshape(512, -1)
        @ (x - x[:, :1]).reshape(-1, 6144).T
    )
    y = a["fields"][0, 16:].flatten()
    t = np.tile((POS**2).sum(1) / 36, 8)
    corr = norm(score - score.mean(1, keepdims=True)) @ norm(t - t.mean())
    slope = score @ norm(t - t.mean()) / np.linalg.norm(t - t.mean())
    actual = float(y @ norm(t - t.mean()) / np.linalg.norm(t - t.mean()))
    res = dict(
        corr_abs=np.quantile(abs(corr), [0.5, 0.95, 0.99, 1]).tolist(),
        slope_abs=np.quantile(abs(slope), [0.5, 0.95, 0.99, 1]).tolist(),
        actual=actual,
    )
    print(res)
    return res


def ci(x):
    draws = np.random.default_rng(SEED).integers(len(x), size=(5000, len(x)))
    return [x.mean(), *np.quantile(x[draws].mean(1), [0.025, 0.975])]


def held(kind, mode):
    rows = read("test_" + kind)["rows"]
    assert [r["i"] for r in rows] == list(range(468, 500))
    config = read("selection")[kind + mode]
    lab = np.array([r["labels"][1:] for r in rows])
    targets = lab.shape[1]

    def get(keys):
        return np.array(
            [
                [
                    r[mode][str(1 if kind == "ray" else j + 1) + ":" + key]
                    for j, key in enumerate(keys)
                ]
                for r in rows
            ]
        )

    def win(keys):
        return get(keys).argmax(2) == lab

    methods = dict(base=["base"] * targets)
    for name, sel in config.items():
        keys = [z[0] for z in sel]
        if kind == "corners":
            keys *= 4
        methods[name] = keys
        if name in ["radial", "static", "jac"]:
            for tag in ["unit", "match"]:
                methods[tag + name] = [tag + k if k != "base" else k for k in keys]
    if kind == "ray":
        methods["geo"] = ["geo" + str(i) for i in range(3)]
    out = {}
    for name, keys in methods.items():
        y = get(keys)
        hit = win(keys)
        scores = np.take_along_axis(y, lab[:, None, :], axis=2)
        inner = scores.argmax(2) == np.arange(targets)
        out[name] = dict(
            hit=hit.sum(0).tolist(),
            all=int(hit.all(1).sum()),
            rank=int(inner.sum()),
            center=int(
                (y.argmax(2) == np.array([r["labels"][0] for r in rows])[:, None]).sum()
            ),
            vs_xy=ci(hit.mean(1) - win(methods["xy"]).mean(1)),
        )
        print(kind, mode, name, hit.sum(), hit.sum(0), hit.all(1).sum(), inner.sum())
    return out


def prompt(mode):
    rows = read("prompts")["rows"]
    assert len(rows) == 96
    out = {}
    for k in rows[0][mode]:
        if k == "base":
            continue

        def signal(name, metric):
            a = np.array([r[mode][name][metric] for r in rows])
            if metric == "y":
                a = np.take_along_axis(a, np.array([r["labels"] for r in rows]), 1)
            return a.reshape(24, 4, -1)

        vals = {}
        for metric in ["score", "objects", "y", "mass"]:
            # Difference against the same unedited prompt.
            diff = signal(k, metric) - signal("base", metric)
            if metric == "mass":
                vals[metric] = ci(diff.mean((1, 2)))
                continue
            spatial = diff[:, :, 1:].mean(2) - diff[:, :, 0]
            # For each object contrast its change when named versus when unnamed.
            named = np.diagonal(diff, axis1=1, axis2=2)
            effect = named - (diff.sum(1) - named) / 3
            vals[metric] = dict(
                physical=ci(spatial.mean(1)),
                by_prompt=spatial.mean(0).tolist(),
                named=ci(effect.mean(1)),
            )
        out[k] = vals
        print(
            mode,
            k,
            [
                (m, round(vals[m]["physical"][0], 3), round(vals[m]["named"][0], 3))
                for m in ["score", "y"]
            ],
            round(vals["mass"][0], 3),
        )
    return out


def scan(mode):
    def load_grid(stage):
        rows = read("scan_" + stage)["rows"]
        y = np.array([r[mode] for r in rows])
        labels = np.array([r["labels"] for r in rows])
        y0 = y.argmax(3)
        return np.where(
            y0[..., None] == labels[:, None, None, :], np.arange(4), -1
        ).max(-1)

    train = load_grid("dev")
    test = load_grid("test")

    def outcome(x):
        hit = x == np.arange(1, 4)
        return dict(count=hit.sum(0).tolist(), all=int(hit.all(1).sum()))

    result = {}
    for name, a, b in [
        ("xy", train[:, :, 10], test[:, :, 10]),
        ("radial", train[:, 1, :], test[:, 1, :]),
        ("free", train.reshape(16, -1), test.reshape(32, -1)),
    ]:
        win = b[..., None] == np.arange(1, 4)
        idx = (a[..., None] == np.arange(1, 4)).sum(0).argmax(0)
        result[name] = dict(
            oracle=win.any(1).sum(0).tolist(),
            all=int(win.any(1).all(-1).sum()),
            index=idx.tolist(),
            frozen=outcome(b[:, idx]),
        )
    x = test[:, 1, :]

    def ordered(row):
        nxt = 1
        for i in row:
            if i == nxt:
                nxt += 1
        return nxt > 3

    result["ordered"] = [i + 468 for i, row in enumerate(x) if ordered(row)]
    print(mode, result)
    return result


def confirm(kind):
    rows = read("confirm_" + kind)["rows"]
    assert [r["i"] for r in rows] == list(range(544, 592))
    lab = np.array([r["labels"] for r in rows])
    targets = lab[:, 1:]
    results = {}
    for k in [
        "xy",
        "jac",
        "orth",
        "raw",
        "match",
        "static",
        "negative",
        "random0",
        "random1",
        "random2",
    ]:
        y = np.array([r[k] for r in rows])
        hit = y.argmax(-1) == targets
        if k == "xy":
            ref = hit
        marg = np.take_along_axis(y, targets[..., None], 2)[..., 0] - np.where(
            targets[..., None] == np.arange(6), -np.inf, y
        ).max(-1)
        p = np.take_along_axis(y, targets[:, None], 2)
        results[k] = dict(
            count=hit.sum(0).tolist(),
            total=int(hit.sum()),
            all=int(hit.all(1).sum()),
            strict=int((marg > 0).sum()),
            center=int((y.argmax(-1) == lab[:, :1]).sum()),
            rank=int((p.argmax(-1) == np.arange(targets.shape[1])).sum()),
            difference=ci((hit.mean(1) - ref.mean(1))),
        )
        print(
            kind,
            k,
            hit.sum(),
            hit.all(1).sum(),
            results[k]["center"],
            results[k]["strict"],
        )
    return results


def controls(mode):
    rows = read("controls")["rows"]
    sweep = read("scan_test")["rows"]
    results = {}
    for k in ["radial", *rows[0][mode]]:
        y = np.stack(
            [r[mode][1] for r in sweep] if k == "radial" else [r[mode][k] for r in rows]
        )
        lab = np.array([r["labels"] for r in rows])
        win = y.argmax(2)[:, :, None] == lab[:, None, :]
        winners = np.where(win, np.arange(4), -1).max(2)
        complete = [
            i + 468
            for i, w in enumerate(winners)
            if list(dict.fromkeys(w)) == [0, 1, 2, 3] and (np.diff(w) >= 0).all()
        ]
        reach = win.any(1)[:, 1:]
        results[k] = dict(
            reach=reach.sum(0).tolist(),
            all=int(reach.all(1).sum()),
            ordered_complete=complete,
        )
        if k == "radial":
            peak = np.array([r[mode + "_mass"] for r in sweep]).argmax(-1)
            results[k]["mass_all_reachable"] = int(
                sum(all(n in p for n in [1, 2, 3]) for p in peak)
            )
        if k == "matched":
            ref = np.array([r[mode][1][10] for r in sweep])
            results[k]["max_delta"] = float(abs(y[:, 10] - ref).max())
            results[k]["flips"] = int((y[:, 10].argmax(1) != ref.argmax(1)).sum())
    return results


if __name__ == "__main__":
    results = dict(null=null())
    for mode in ["q", "h"]:
        for kind in ["corners", "ray"]:
            results[kind + mode] = held(kind, mode)
        results["controls" + mode] = controls(mode)
        results["scan" + mode] = scan(mode)
        results["prompt" + mode] = prompt(mode)
    for kind in ["grid", "plain", "angle"]:
        results[kind] = confirm(kind)
    (OUT / "summary.json").write_text(json.dumps(results, indent=2))
