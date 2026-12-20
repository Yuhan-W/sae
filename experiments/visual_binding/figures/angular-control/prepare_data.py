"""Collect the numbers shown in the angular-control figures.

Reads archived outputs in results/2026-12-16-angular-control (read-only) and
writes data.js: a global `DATA` object, so pages also open from file://.
SHA-256 hashes of the inputs are stored under DATA.inputs.
Win-rate bands are 95% percentile intervals from resampling whole scene
groups (5,000 draws, seed 2026121700); they are new to this figure.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "results" / "2026-12-16-angular-control"
ANGLES = list(range(5, 90, 5))
SEED = 2026121700


def curves(gap, key):
    rows = []
    for start in (36, 60):
        rows += json.loads((RUN / f"full{start}_gap{gap}.json").read_text())["rows"]
    assert len(rows) == 48
    targets = np.array([r["labels"] for r in rows])  # center, low, mid, high
    pred = np.array([r[key] for r in rows])[:, 1:].argmax(-1)  # (48, 17)
    win = pred[:, :, None] == targets[:, None, 1:]  # (48, 17, 3)
    other = ~win.any(-1, keepdims=True)
    win = np.concatenate([win, other], -1).astype(float)  # low, mid, high, other
    draws = np.random.default_rng(SEED).integers(48, size=(5000, 48))
    boot = win[draws].mean(1)  # (5000, 17, 4)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    mean = win.mean(0)
    names = ["low", "mid", "high", "other"]
    return {
        n: [
            dict(a=a, m=float(mean[i, k]), lo=float(lo[i, k]), hi=float(hi[i, k]))
            for i, a in enumerate(ANGLES)
        ]
        for k, n in enumerate(names)
    }


def scenes(gap, key):
    """Per-group winner at each command: 0 low, 1 mid, 2 high, 3 other."""
    rows = []
    for start in (36, 60):
        rows += json.loads((RUN / f"full{start}_gap{gap}.json").read_text())["rows"]
    targets = np.array([r["labels"] for r in rows])
    pred = np.array([r[key] for r in rows])[:, 1:].argmax(-1)
    win = np.full(pred.shape, 3)
    for k in range(3):
        win[pred == targets[:, None, k + 1]] = k
    ids = [ANGLES.index(a) for a in (45 - gap, 45, 45 + gap)]
    fixed = np.array([[win[i, ids[k]] == k for k in range(3)] for i in range(len(rows))])
    oracle = np.array([[(win[i] == k).any() for k in range(3)] for i in range(len(rows))])
    return dict(
        win=win.tolist(),
        fixed=fixed.all(1).tolist(),
        oracle=oracle.all(1).tolist(),
    )


def handover(curve, a, b):
    """First command angle where the mean share of b reaches that of a (linear)."""
    d = [p[b]["m"] - p[a]["m"] for p in curve]
    for i in range(1, len(d)):
        if d[i - 1] < 0 <= d[i]:
            t = -d[i - 1] / (d[i] - d[i - 1])
            return ANGLES[i - 1] + 5 * t
    return None


def main():
    full = json.loads((RUN / "full.json").read_text())
    field = json.loads((RUN / "field.json").read_text())
    maps = np.load(RUN / "field_energy.npz")["maps"]  # (block, direction, 256)
    data = dict(
        curves={
            f"{key}-{gap}": curves(gap, key)
            for key in ("multi", "single")
            for gap in (30, 20)
        },
        scenes={
            f"{key}-{gap}": scenes(gap, key)
            for key in ("multi", "single")
            for gap in (30, 20)
        },
        summary={
            f"{key}-{gap}": {
                k: full[f"pooled-{gap}"][key].get(k)
                for k in ("hits", "all_three", "rate", "oracle_all_three",
                          "remapped_all", "center", "middle_peak", "crossover",
                          "positive")
            }
            for key in ("multi", "single", "random")
            for gap in (0, 30, 20)
        },
        field={
            "maps": (1000 * maps.mean(0)).round(3).tolist(),
            "reliability": field["map_reliability"],
            "energy": {
                k: dict(share=v["share"], lo=v["random_range"][0], hi=v["random_range"][1])
                for k, v in field.items()
                if isinstance(v, dict) and "share" in v
            },
        },
    )
    for k, c in data["curves"].items():
        pts = [{n: c[n][i] for n in c} for i in range(len(ANGLES))]
        data["curves"][k]["handover"] = [handover(pts, "low", "mid"), handover(pts, "mid", "high")]
    data["inputs"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(RUN.glob("full*.json")) + [RUN / "field.json", RUN / "field_energy.npz"]
    }
    (HERE / "data.js").write_text("window.DATA = " + json.dumps(data) + ";\n")


if __name__ == "__main__":
    main()
