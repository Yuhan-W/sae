"""Reanalyze archived confirmation logits. Run with Python and NumPy."""
import json
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parents[2] / "experiments/visual_binding/results/radial-control"


def measure(rows, key):
    scores = np.asarray([row[key] for row in rows])
    labels = np.asarray([row["labels"] for row in rows])
    target = labels[:, 1:]
    assert scores.shape == (*target.shape, 6)
    winner = scores.argmax(-1)
    hit = winner == target
    ordered = np.take_along_axis(scores, labels[:, None, :], axis=2)
    peripheral = ordered[:, :, 1:]
    requested = peripheral.diagonal(axis1=1, axis2=2)
    competitor = np.where(np.eye(target.shape[1], dtype=bool), -np.inf, peripheral).max(-1)
    margins = np.stack([requested - ordered[:, :, 0], requested - competitor], axis=-1)
    print(key, hit.sum(), hit.all(1).sum(), (winner == labels[:, :1]).sum(),
          (requested > competitor).sum(), margins.mean((0, 1)).round(3))
    return margins.mean(1)


if __name__ == "__main__":
    draws = np.random.default_rng(42).integers(48, size=(10000, 48))
    for layout in ("grid", "plain", "angle"):
        rows = json.loads((SOURCE / f"confirm_{layout}.json").read_text())["rows"]
        assert [row["i"] for row in rows] == list(range(544, 592))
        print(layout, "hits, complete scenes, center wins, strict peripheral wins, mean margins")
        baseline = measure(rows, "xy")
        delta = measure(rows, "jac") - baseline
        print("paired changes", delta.mean(0).round(3), "95% scene bootstrap limits")
        print(np.quantile(delta[draws].mean(1), [.025, .975], axis=0).round(3))
