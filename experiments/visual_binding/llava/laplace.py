"""Separate within-head generalized modes from the later shared-map SVD."""

import json

import numpy as np

from experiments.visual_binding.spectral.spatial_modes import analyze

from .common import OUT, center, fit, load, motion, switches


def main():
    z = load("moments0")
    g, r, m = [z[n].astype(float) for n in ("G", "R", "mean")]
    t1, t2 = load("moments1"), load("moments2")
    test_g, test_mean = [(t1[n].astype(float) + t2[n]) / 2 for n in ("G", "mean")]
    del z, t1, t2
    sw = switches()
    ref = fit(center(sw["x"]), center(sw["q"].astype(float)))
    k = np.stack([load(f"A{i:02d}")["obj"].reshape(81, -1) for i in range(24)])
    old = json.loads((OUT / "operator.json").read_text())["modes"]["smooth"]["transfer"]
    analyze(g, r, m, test_g, test_mean, center(k), motion(), ref, old, OUT)


if __name__ == "__main__":
    main()
