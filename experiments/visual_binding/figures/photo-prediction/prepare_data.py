"""Data for the photograph prediction figure. Run from the repository root (see README.md).

Scores come from cached activations in tmp/p2. Rates come from results/natural-p2.
The per-photo rates shown are recomputed here and checked against the archive.
"""

import csv
import json
import os
from pathlib import Path

os.environ["NATURAL_PANEL"] = "p2"

import numpy as np
import torch
from PIL import Image

from experiments.visual_binding.natural.analyze import OUT, ROOT, center, decode, delta, rows

here = Path(__file__).parent
MODEL, SIDE, CELL = "llava", 24, 32
SHOWN = [330500, 383209]  # cat below the tv, cat on top of the tv
UP, DOWN = np.array([242, 148, 52]), np.array([150, 164, 180])


def tile(field, lim):
    x = np.clip(field / lim, -1, 1)[..., None]
    rgb = 255 + np.abs(x) * (np.where(x > 0, UP, DOWN) - 255)
    return Image.fromarray(np.rint(rgb).astype(np.uint8)).resize(
        (SIDE * CELL, SIDE * CELL), Image.NEAREST
    )


b = torch.tensor(np.load(f"tmp/direct/{MODEL}.npz")["motion/smooth/128"])
trials = json.loads((OUT / f"{MODEL}-trials.json").read_text())["rows"]
# COCO outlines of the four objects, kept here because the full annotation file is slow to parse.
if not (here / "outlines.json").exists():
    wanted = {k for r in rows if r["id"] in SHOWN for k in r["anns"]}
    found = json.loads((ROOT / "instances.json").read_text())["annotations"]
    (here / "outlines.json").write_text(json.dumps({a["id"]: a["segmentation"] for a in found if a["id"] in wanted}))
polygons = json.loads((here / "outlines.json").read_text())
scenes = []
for n, image in enumerate(SHOWN):
    i = next(i for i, r in enumerate(rows) if r["id"] == image)
    row = rows[i]
    assert row["names"] == ["cat", "tv"]
    other = next(j for j, r in enumerate(rows) if r["pair"] == row["pair"] and j != i)
    z = np.load(ROOT / MODEL / f"{i}.npz")
    q, k = decode(z["q"]), decode(z["k"]) / 128**0.5
    s = torch.einsum("dghc,gpc->dghp", q.reshape(2, len(k), -1, 128), k)
    a = s.softmax(-1)
    fields, rates = {}, {}
    for tag, j in ("own", i), ("other", other):
        u = torch.tensor(delta[j]).float() @ b
        f = torch.einsum("ghc,gpc->ghp", u.reshape(len(k), -1, 128), k)
        p = (s + torch.stack([f, -f])).softmax(-1)
        rates[tag] = 1 - float((p - a.flip(0)).square().sum() / (a - a.flip(0)).square().sum())
        archived = trials[i]["results"][{"own": "four", "other": "same_nouns"}[tag]]["explained"][2]
        assert abs(rates[tag] - archived) < 1e-4, (rates[tag], archived)
        fields[tag] = center(f).sum((0, 1)).numpy()
    fields["observed"] = center(s[1] - s[0]).sum((0, 1)).numpy()
    # Crop the gray padding from every map. The crop may cut through a token row.
    (w, h), pad = row["wh"], row["pad"]
    assert w > h and pad[0] == 0
    top, tall = pad[1] * SIDE * CELL / w, h * SIDE * CELL / w
    lim = float(np.quantile(np.abs(fields["observed"]), 0.98))
    for tag in ("observed", "own", "other"):
        tile(fields[tag].reshape(SIDE, SIDE), lim).crop(
            (0, round(top), SIDE * CELL, round(top + tall))
        ).save(here / f"{tag}-{n}.png")
    Image.open(ROOT / "images" / f"{image:012d}.jpg").convert("RGB").save(here / f"photo-{n}.jpg", quality=92)
    shapes = []
    for ann in row["anns"]:
        seg = polygons[str(ann)]
        shapes.append(["M" + "L".join(f"{x:.0f} {y:.0f}" for x, y in np.reshape(p, (-1, 2))) + "Z" for p in seg])
    points = [[(x + 8) * w / 16 - pad[0], (y + 8) * w / 16 - pad[1]] for x, y in row["points"]]
    cos = float(np.corrcoef(fields["observed"], fields["own"])[0, 1])
    scenes.append(dict(id=image, wh=[w, h], shapes=shapes, points=points, rates=rates, map_corr=cos))
    print(image, rates, "pooled map r", round(cos, 3), "limit", lim)

effects = json.loads((OUT / "effects.json").read_text())
with open(OUT / "pairs.csv") as f:
    pairs = list(csv.DictReader(f))
models = []
for key, name in ("llava", "LLaVA-1.5"), ("qwen", "Qwen2-VL"):
    own, other = (np.array([float(p[f"{key}_{t}"]) for p in pairs]) for t in ("actual", "borrowed"))
    e = effects[key]
    assert abs(own.mean() - e["true"]["mean"][2]) < 1e-6 and abs(other.mean() - e["other"]["mean"][2]) < 1e-6
    ceiling = e["oracle"]["mean"]
    split = [e["true"]["mean"][1], e["calibration_gap"]["mean"], 1 - ceiling]
    assert abs(sum(split) - 1) < 1e-6
    models.append(dict(name=name, own=own.round(4).tolist(), other=other.round(4).tolist(),
                       mean=[own.mean(), other.mean()], wins=int((own > other).sum()), split=split))
    print(name, models[-1]["mean"], models[-1]["wins"], split)
(here / "data.js").write_text("const DATA = " + json.dumps(dict(scenes=scenes, models=models)) + ";\n")
