"""Mean effective-address lattices at five smoothness cutoffs. Reads archived results only."""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "results/address-cutoffs"
CUTOFFS = [4, 8, 12, 16, 128]
ROPE = {"Qwen2-VL": "multimodal RoPE", "LLaVA-1.5": "1D raster RoPE"}

summary = json.loads((SOURCE / "summary.json").read_text())
models, positions = [], None
for name, rope in ROPE.items():
    cache = np.load(SOURCE / f"{name}.npz")
    points = cache["points"]
    assert positions is None or np.array_equal(points, positions)
    positions = points
    off_axis = (points != 0).all(1)
    steps = []
    for k in CUTOFFS:
        # Assignments x sites x (x, y), from the four-site query differences.
        a = cache["addresses"][cache["cutoffs"].tolist().index(k)][..., :2]
        x = np.tile(points[off_axis], (len(a), 1))
        r = [
            float(np.corrcoef(a[:, off_axis, i].ravel(), x[:, i])[0, 1]) for i in (0, 1)
        ]
        assert np.allclose(r, summary["models"][name]["natural"]["values"][k - 1][:2])
        steps.append({"k": k, "grid": a.mean(0).round(4).tolist(), "r": r})
    models.append({"name": name, "rope": rope, "steps": steps})

data = {"positions": positions.astype(int).tolist(), "models": models}
(HERE / "data.js").write_text("const DATA = " + json.dumps(data) + ";\n")
for m in models:
    print(m["name"], [[round(v, 3) for v in s["r"]] for s in m["steps"]])
