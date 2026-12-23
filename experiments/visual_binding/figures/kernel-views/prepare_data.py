"""Data for the two-view kernel figure. Run from the repository root (see README.md).

Scores come from kernel-atlas/data.js, modes and spectra from results/init-kernels.
"""

import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image

here = Path(__file__).parent
RESULT = here.parents[1] / "results/init-kernels"
IMAGE, SIDE, CELL = 330500, 24, 16
UP, DOWN = np.array([242, 148, 52]), np.array([150, 164, 180])


def tile(field, lim):
    x = np.clip(field / lim, -1, 1)[..., None]
    rgb = 255 + np.abs(x) * (np.where(x > 0, UP, DOWN) - 255)
    return Image.fromarray(np.rint(rgb).astype(np.uint8))


text = (here.parent / "kernel-atlas/data.js").read_text()
records = json.loads(text[text.index("[") :].strip().rstrip(";"))
r = next(r for r in records if (r["model"], r["name"], r["label"]) == ("LLaVA-1.5", f"COCO {IMAGE}", "Held-out mean"))
s = np.frombuffer(base64.b64decode(r["raw"]), "<f4").reshape(81, SIDE * SIDE).astype(float)

# Nine places at 25, 50 and 75% of the padded image: the ends and middle of the motion grid.
# Each lies on a token corner, so the matching patch is the token below and to its right.
targets = [9 * i + j for i in (0, 4, 8) for j in (0, 4, 8)]
patches = [SIDE * i + j for i in (6, 12, 18) for j in (6, 12, 18)]
grid = np.indices((9, 9))[::-1].reshape(2, -1).T / 4 - 1.0
phi = np.column_stack([grid, grid**2])
phi = (phi - phi.mean(0)) / phi.std(0)
coverage = np.sum((phi.T @ s / 9) ** 2) / np.sum(s**2)
assert abs(coverage - r["coverage"]) < 1e-6

photo = Image.open(here.parent / "photo-prediction/photo-0.jpg")
w, h = photo.size
photo.save(here / "photo.jpg", quality=92)
size = SIDE * CELL
top = (w - h) / 2 / w * size  # gray padding above the photograph
lim = float(np.quantile(np.abs(s), 0.98))
for n, (t, p) in enumerate(zip(targets, patches)):
    tile(s[t].reshape(SIDE, SIDE), lim).resize((size, size), Image.NEAREST).crop(
        (0, round(top), size, round(size - top))
    ).save(here / f"field-{n}.png")
    tile(s[:, p].reshape(9, 9), lim).resize((9 * CELL, 9 * CELL), Image.NEAREST).save(here / f"tuning-{n}.png")
print("coverage", coverage, "scale", lim, "clipped", np.mean(np.abs(s) > lim))
print("score for shared cell", s[targets[2], patches[5]])
a = phi.T @ s / 81
where = np.indices((SIDE, SIDE))[::-1].reshape(2, -1)
print("patch slope against patch position", [np.corrcoef(a[i], where[i])[0, 1] for i in (0, 1)])

models = []
for key, name in ("qwen", "Qwen2-VL"), ("llava", "LLaVA-1.5"):
    runs = {k: json.loads((RESULT / f"{key}-{k}.json").read_text())["object"] for k in ("init0", "init1", "init2", "trained")}
    modes = {}
    for tag, k in ("random", "init0"), ("trained", "trained"):
        m = np.array(runs[k]["modes"][:4])
        assert m.shape == (4, 81)
        # Signs are arbitrary. Gradients rise to the right or to the top, bowls open upward.
        c = m @ phi * [1, -1, 1, 1]
        m *= np.sign(c[range(4), np.abs(c).argmax(1)])[:, None]
        modes[tag] = (m / np.abs(m).max(1, keepdims=True)).round(4).tolist()
    curve = {k: np.cumsum(v["eig"])[:8] for k, v in runs.items()}
    for k, v in runs.items():
        assert abs(sum(v["eig"]) - 1) < 1e-6 and abs(curve[k][3] - v["top4"]) < 1e-9
    models.append(dict(name=name, modes=modes, share={"random": runs["init0"]["eig"][:4], "trained": runs["trained"]["eig"][:4]},
                       curves={k: v.round(5).tolist() for k, v in curve.items()}))
    print(name, {k: round(v[3], 3) for k, v in curve.items()})
(here / "data.js").write_text("const DATA = " + json.dumps(dict(coverage=coverage, models=models)) + ";\n")
