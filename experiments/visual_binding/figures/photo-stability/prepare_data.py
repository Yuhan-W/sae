"""Data for the synthetic-to-photograph stability figure. Run from the repository root (see README.md).

Per-photo coverage comes from results/kernel-transfer. Smoothness spectra come from results/natural-pilot.
"""

import json
from pathlib import Path

import numpy as np

here = Path(__file__).parent
RESULT = here.parents[1] / "results"
SHOWN = 16
# Section 5.1: mean frozen coverage and gap (percent), horizontal peak under synthetic and photographic keys.
STATED = {"qwen": (95.21, 0.28, 3, 2), "llava": (92.95, 0.45, 12, 5)}
ARCHIVE = {"qwen": "qwen2-laplace", "llava": "llava-ab"}

models = []
for key, name in ("qwen", "Qwen2-VL"), ("llava", "LLaVA-1.5"):
    frozen, best, _ = np.array(json.loads((RESULT / f"kernel-transfer/{key}.json").read_text())["stacked"]).T
    assert len(frozen) == 48 and (best >= frozen).all()
    s = json.loads((RESULT / f"natural-pilot/{key}-spectrum.json").read_text())
    share = {k: np.array(s[k]["share"]) for k in ("synthetic", "natural")}  # 128 modes by x, y, x2, y2
    np.testing.assert_allclose(share["synthetic"], json.loads((RESULT / ARCHIVE[key] / "laplace.json").read_text())["motion"]["share"], atol=1e-4)
    for v in share.values():
        np.testing.assert_allclose(v.sum(0), 1, atol=1e-3)
    peak = {k: (v[:, :2].argmax(0) + 1).tolist() for k, v in share.items()}
    want = STATED[key]
    assert abs(100 * frozen.mean() - want[0]) < .006 and abs(100 * (best - frozen).mean() - want[1]) < .006
    assert (peak["synthetic"][0], peak["natural"][0]) == want[2:] and peak["synthetic"][1] == peak["natural"][1] == 1
    models.append(dict(name=name, frozen=frozen.round(5).tolist(), best=best.round(5).tolist(), peak=peak,
                       share={k: v[:SHOWN, :2].T.round(5).tolist() for k, v in share.items()}))
    print(name, "largest gap", (100 * (best - frozen).max()).round(2), "first 8", {k: (100 * v[:8, :2].sum(0)).round(1).tolist() for k, v in share.items()},
          "beyond 16", {k: (100 * v[SHOWN:, :2].sum(0)).round(1).tolist() for k, v in share.items()}, "square peaks", {k: (v[:, 2:].argmax(0) + 1).tolist() for k, v in share.items()})
(here / "data.js").write_text("const DATA = " + json.dumps(dict(models=models)) + ";\n")
