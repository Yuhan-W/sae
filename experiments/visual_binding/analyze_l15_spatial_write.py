"""Summarize L15 single-site writes on held-out scenes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def summarize(data):
    rows = data["rows"]
    candidates = data["candidates"]
    colors = np.array([[candidates.index(obj["color"]) for obj in row["objects"]] for row in rows])
    steps = np.array([row["slots"][1:] for row in rows])
    target = colors[:, 1:]
    origin = colors[:, :1]
    scenes = np.random.default_rng(20261211).integers(len(rows), size=(5000, len(rows)))

    def unpack(condition):
        return np.array([row["conditions"][condition]["logits"] for row in rows])

    def margin(logits):
        dest = np.take_along_axis(logits, target[..., None], axis=-1)[..., 0]
        old = np.take_along_axis(logits, origin[..., None], axis=-1)[..., 0]
        return dest - old

    baseline = unpack("base")
    base_margin = margin(baseline)
    full_success = unpack("full_l15").argmax(-1) == target
    selected = f"plane_{data['selected_scale']:g}"
    planar_success = unpack(selected).argmax(-1) == target
    conditions = {}
    for condition in rows[0]["conditions"]:
        logits = unpack(condition)
        hits = logits.argmax(-1) == target
        coordinates = np.array([row["conditions"][condition]["query_coordinates"] for row in rows])
        aligned = coordinates * steps
        crossed = coordinates[:, :2] * (1 - np.abs(steps[:, :2]))
        effects = margin(logits) - base_margin
        mean_margin_ci = np.quantile(effects[scenes].mean(axis=1), [0.025, 0.975], axis=0)
        conditions[condition] = {
            "target_wins": hits.sum(axis=0).tolist(),
            "origin_wins": (logits.argmax(-1) == origin).sum(axis=0).tolist(),
            "target_wins_on_full_positive": (hits & full_success).sum(axis=0).tolist(),
            "retained_wins_on_planar_positive": (hits & planar_success).sum(axis=0).tolist(),
            "mean_target_minus_origin_margin": margin(logits).mean(axis=0).tolist(),
            "margin_change_ci": mean_margin_ci.T.tolist(),
            "axis_gain": [float(aligned[:, 0, 0].mean()), float(aligned[:, 1, 1].mean()),
                          *aligned[:, 2].mean(axis=0).tolist()],
            "axis_positive": [int((aligned[:, 0, 0] > 0).sum()), int((aligned[:, 1, 1] > 0).sum()),
                              int((aligned[:, 2] > 0).all(axis=-1).sum())],
            "mean_cardinal_other_coordinate_magnitude": np.abs(crossed).sum(-1).mean(axis=0).tolist(),
        }
    return {"scenes": len(rows), "train_groups": data["train_groups"], "seed": data["seed"],
            "calibration": data["calibration"], "scale": data["selected_scale"],
            "full_positive": full_success.sum(axis=0).tolist(), "conditions": conditions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.source, "rt") as stream:
        summary = summarize(json.load(stream))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
