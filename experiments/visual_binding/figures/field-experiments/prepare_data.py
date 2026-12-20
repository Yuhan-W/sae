"""Collect per-trial outcomes for the field-experiments figures.

Reads results/2026-12-16-field-experiments (read-only) and writes data.js,
a global `DATA` object. SHA-256 hashes of the inputs are in DATA.inputs.
Hits use candidate-order top-1 among six colors, as in summary.json.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "results" / "2026-12-16-field-experiments"
USED = set()


def rows(stage):
    USED.add(f"{stage}.json")
    return json.loads((RUN / f"{stage}.json").read_text())["rows"]


def trials(stage, arms):
    """Hit matrix per arm: 3 commands x 24 groups (grid: H, V, diagonal)."""
    rs = rows(stage)
    labs = np.array([r["labels"][1:] for r in rs])  # (24, 3)
    out = {"groups": [r["i"] for r in rs]}
    for arm in arms:
        y = np.array([r[arm] for r in rs])  # (24, 3, 6)
        out[arm] = (y.argmax(-1) == labs).T.astype(int).tolist()
    return out


def totals(stage, arms):
    rs = rows(stage)
    labs = np.array([r["labels"][1:] for r in rs])
    return {a: int((np.array([r[a] for r in rs]).argmax(-1) == labs).sum()) for a in arms}


def ray():
    """Winner per scene along the dense ray: 0 center, 1 near, 2 middle, 3 far, 4 absent color."""
    rs = rows("dense_ray")
    radii = json.loads((RUN / "dense_ray.json").read_text())["radii"]
    win = []
    for r in rs:
        top = np.array(r["scores"]).argmax(-1)
        lab = r["labels"]
        win.append([lab.index(t) if t in lab else 4 for t in top])
    return {"radii": radii, "win": win, "groups": [r["i"] for r in rs]}


def main():
    s = json.loads((RUN / "summary.json").read_text())
    USED.add("summary.json")
    data = {
        "decompose": trials("fields_grid", ["centered", "shared", "residual", "shuffle"]),
        "decompose20": totals("fields_angle", ["centered", "shared", "residual", "shuffle"]),
        "matched": trials("extended_grid", ["centered", "matched"]),
        "matched20": totals("extended_angle", ["centered", "matched"]),
        "donor": trials("paired_grid", ["same", "opposite"]),
        "donor20": totals("paired_angle", ["same", "opposite"]),
        "ray": ray(),
        "reach": {
            k: {
                "plane": s["scans"][k]["reachable"],
                "on_ray": s["scans"][k]["ray_only"],
                "all_three": s["scans"][k]["all_three"],
            }
            for k in ("grid", "angle", "ray")
        },
        "dense": {"hits": s["dense_ray"]["hits"], "all_three": s["dense_ray"]["all_three"]},
    }
    data["inputs"] = {n: hashlib.sha256((RUN / n).read_bytes()).hexdigest() for n in sorted(USED)}
    (HERE / "data.js").write_text("window.DATA = " + json.dumps(data) + ";\n")


if __name__ == "__main__":
    main()
