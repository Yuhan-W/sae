"""Category-pair cluster intervals and pilot sensitivity checks."""

import json

import numpy as np

from .analyze import OUT, cutoffs, groups, rows, seed


def summarize(model):
    d = json.loads((OUT / f"{model}-trials.json").read_text())
    rr = d["rows"]
    category = np.array(["|".join(r["names"]) for r in rows])
    cats = np.unique(category)
    n = len(cats)
    weights = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, size=5000) @ (
        cats[:, None] == category
    )
    w = weights / weights.sum(1, keepdims=True)

    def average(x):
        x = np.asarray(x)
        return dict(mean=x.mean(0), ci=np.percentile(w @ x, [2.5, 97.5], axis=0))

    def data(k):
        return np.array([r["results"][k]["explained"] for r in rr])

    full = data("four")
    e = np.array([r["energy"] for r in rr])

    def ratio(z):
        a, b = z[..., 0, :], z[..., 1, :]
        return ((a / a[..., :1]) / (b / b[..., :1]))[..., 1:]

    ratios = ratio((weights @ e.reshape(len(rr), -1)).reshape(-1, 2, 3))
    matched = [i for i, g in enumerate(groups) if g < 100]
    other = np.array([rr[i]["results"]["same_nouns"]["explained"] for i in matched])
    diff = (full[matched] - other).reshape(-1, 2, 4).mean(1)
    cos = np.array([r["cosine"] for r in d["paired"]])
    size = np.array([r["tokens"] for r in rr])
    support = np.array([r["support"] for r in rr])
    result = dict(
        clusters=n,
        metrics={
            k: average(data(k))
            for k in ["xy", "four", "swap", "shuffled", "random", "moments"]
        },
        paired_differences={
            k: average(full - data(k)) for k in ["xy", "swap", "shuffled", "random"]
        },
        projection=dict(
            fraction=e[:, 0, 0].sum() / e[:, :, 0].sum(),
            gain=ratio(e.sum(0)),
            ci=np.percentile(ratios, [2.5, 97.5], axis=0),
        ),
        matched=dict(
            n=len(cos),
            cosine=cos.mean(),
            positive=int((cos > 0).sum()),
            correct=full[matched].mean(0),
            swapped=other.mean(0),
            better=(diff > 0).sum(0),
        ),
        checks=dict(
            max_error=max(r["run"]["error"] for r in rr),
            lengths=np.unique(size, return_counts=True),
            in_support=support.sum(),
        ),
        subsets={},
        localization={},
        spectral={},
    )
    if len(matched) == len(rr):
        result["matched"]["difference"] = average(full - other)
        result["matched"]["contrast"] = average(np.repeat(cos, 2))
    for k, ix in dict(
        inside=support,
        outside=~support,
        short=size == size.min(),
        horizontal=np.array([r["axis"] == 0 for r in rr]),
        vertical=np.array([r["axis"] == 1 for r in rr]),
        near_square=np.array([min(r["wh"]) / max(r["wh"]) >= 0.75 for r in rows]),
    ).items():
        result["subsets"][k] = dict(
            n=ix.sum(), four=full[ix].mean(0), gain=ratio(e[ix].sum(0))
        )
    for k in ["xy", "four", "swap", "random", "shuffled"]:
        result["localization"][k] = {
            key: sum(r["results"][k][key] > 0 for r in rr)
            for key in ["preference", "att_shift"]
        }
    result["localization"]["natural"] = sum(r["natural"] > 0 for r in rr)
    for j in [0, 1]:
        part = [r["spectral"][j] for r in rr if r["axis"] == j]
        block = {
            k: np.array([[t[k] for t in seq] for seq in part])
            for k in ["cos", "preference", "norm_ratio"]
        }
        result["spectral"]["xy"[j]] = dict(
            cuts=cutoffs,
            positive=(block["preference"] > 0).sum(0),
            **{k: v.mean(0) for k, v in block.items()},
        )
    return result


if __name__ == "__main__":
    res = {m: summarize(m) for m in ["qwen", "llava"]}
    (OUT / "summary.json").write_text(
        json.dumps(res, indent=2, default=lambda x: x.tolist(), allow_nan=False) + "\n"
    )
    for m, r in res.items():
        print(m, r["checks"], r["clusters"])
        for k, v in r["metrics"].items():
            print(k, v["mean"].round(3))
        for k in ["projection", "matched", "localization", "spectral"]:
            print(k, r[k])
        print("CI", r["metrics"]["four"]["ci"])
        print(
            "subsets",
            [(k, v["n"], round(v["four"][2], 3)) for k, v in r["subsets"].items()],
        )
