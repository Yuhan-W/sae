"""Paired comparisons and post hoc sensitivity to behavior on complete scenes."""

import json

import numpy as np

from .common import OUT, write


def paired(x):
    x = np.asarray(x)
    boot = np.random.default_rng(20261223).choice(x, (5000, len(x))).mean(1)
    return [x.mean(), *np.percentile(boot, [2.5, 97.5])]


def main():
    a, b = [json.loads((OUT / n).read_text()) for n in ["motion.json", "switch.json"]]
    ok = np.array(a["baseline"]["group_accuracy"]) == 1
    test = ok[a["test"]]
    u = a["crossed"]["per_assignment"]
    metrics = {n: np.array(a[n]["per_assignment"])[ok].mean(0) for n in ["q", "k"]}
    metrics.update(
        n=int(ok.sum()),
        held_out=int(test.sum()),
        cv={n: np.array(d)[test].mean() for n, d in u.items()},
    )
    effects = {n: paired(np.array(u["quadratic"]) - u[n]) for n in ["relative", "axes"]}
    pred = b["prediction"]

    def score(n):
        return np.array(pred[n]["by_image"])[:, 2].reshape(24, 4).mean(1)

    delta = {
        n: paired(score("frozen") - score(n))
        for n in ["xy", "x_only", "y_only", "swap"]
    }
    for k in ["x_only", "y_only", "frozen", "xy"]:
        print(k, pred[k]["intervals"][2], pred[k]["all_correct"][2])
    print(delta)
    write(
        "checks.json",
        dict(all_correct_motion=metrics, full_minus=effects, frozen_minus=delta),
    )


if __name__ == "__main__":
    main()
