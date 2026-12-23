"""Data for the address, coverage and pairing figure. Run from the repository root (see README.md).

Lattices are copied from init-addresses/data.js (the dQ rows). Coverage and pairing come from results/init-kernels.
"""

import json
from pathlib import Path

import numpy as np

here = Path(__file__).parent
RESULT = here.parents[1] / "results/init-kernels"
text = (here.parent / "init-addresses/data.js").read_text()
old = json.loads(text[text.index("{"):text.rindex("}") + 1])
# Values stated in Section 4.2, in percent: key and score coverage, diagonal pairing.
STATED = {"qwen": dict(random=(97.8, 16.5, 8.4), trained=(93.8, 97.3, 88.8)),
          "llava": dict(random=(None, None, 4.7), trained=(53.4, 92.0, 81.9))}

models = []
for key, source in zip(("qwen", "llava"), old["models"]):
    item = dict(name=source["name"], address=dict(
        random=dict(grid=source["init"]["dQ"]["grid"], r=source["init_r_all"]["dQ"]),
        trained=dict(grid=source["trained"]["dQ"]["grid"], r=[source["trained"]["dQ"]["r"]])))
    for tag, runs in ("random", ("init0", "init1", "init2")), ("trained", ("trained",)):
        z = [json.loads((RESULT / f"{key}-{r}.json").read_text()) for r in runs]
        # Horizontal and vertical shares; each includes the square on its axis.
        cover = np.array([[[r[s]["x_axis"], r[s]["y_axis"]] for s in ("key", "query", "object")] for r in z])
        pair = np.array([r["pair"] for r in z])  # rows object position, columns target position
        diag = np.trace(pair, axis1=1, axis2=2)
        assert np.allclose(diag, [r["diagonal"] for r in z])
        for value, stated in zip((cover[:, 0].sum(-1).mean(), cover[:, 2].sum(-1).mean(), diag.mean()), STATED[key][tag]):
            assert stated is None or abs(100 * value - stated) < 0.06, (key, tag, value, stated)
        item[tag] = dict(cover=cover.mean(0).tolist(), pair=pair.mean(0).tolist(), diagonal=float(diag.mean()))
        print(key, tag, (100 * cover.mean(0)).round(1).tolist(), "seed range", (100 * np.ptp(cover, 0)).max().round(1), "diagonal", (100 * diag).round(1))
    models.append(item)
(here / "data.js").write_text("const DATA = " + json.dumps(dict(positions=old["positions"], models=models)) + ";\n")
