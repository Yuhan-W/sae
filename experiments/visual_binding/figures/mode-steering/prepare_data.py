"""Fields, answers and hit rates for the mode-steering figure.

Run from the repository root: .venv/bin/python experiments/visual_binding/figures/mode-steering/prepare_data.py

Scene-specific fields come from collect_scene.py. Answers and curves use the original results.
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
RESULTS = Path("experiments/visual_binding/results")
SPECTRUM = RESULTS / "direct-spectrum"
IMAGES = Path("tmp/direct/images.zip")
FIELDS = HERE / "axis-27.npz"
SCENE, SIZE, CUTS = "axis-27", 480, (4, 8, 16, 32, 64, 128)
SHOWN = (4, 8, 16, 128)
GOALS = dict(right=1, up=2)  # target slots
UP, DOWN = np.array([242, 148, 52]), np.array([150, 164, 180])

meta = json.loads((SPECTRUM / "panels.json").read_text())
row, colors = meta["rows"][SCENE], meta["colors"]
used = [IMAGES, FIELDS.relative_to(Path.cwd()), SPECTRUM / "panels.json"]


def load(path):
    used.append(path)
    return json.loads(path.read_text())


# Recorded answers at equal centered field norm, linear motion command, smoothness order.
run = load(SPECTRUM / "llava.json")
z = run["spectrum"]
tag, offset = list(run["choices"]).index("motion/linear"), 10 * z["matching"].index("field")
cuts = [0 if k == 128 else z["variants"].index(f"smooth/{k}") + offset for k in SHOWN]
rows = [r for r in z["rows"] if r["key"].startswith("axis-")]
assert len(rows) == 48
logits = np.array([r["logits"] for r in rows])[:, tag][:, cuts]  # scene, cutoff, target, color
here = [r["key"] for r in rows].index(SCENE)
assert np.argmax(rows[here]["base"]) == row["labels"][0]
answer = logits[here].argmax(-1)
chance = np.exp(logits[here] - logits[here].max(-1, keepdims=True))
chance = (chance / chance.sum(-1, keepdims=True)).max(-1)  # of the answer, among the six color candidates
goals = {}
for name, slot in GOALS.items():
    goals[name] = dict(target=colors[row["labels"][slot + 1]],
                       answers=[colors[a] for a in answer[:, slot]],
                       chance=chance[:, slot].round(4).tolist())
assert goals["right"]["answers"] == ["green", "green", "red", "red"], goals

# Hit rates over both signs of each axis, and the donor energy admitted by each cutoff.
models = []
for name, key, source in (("LLaVA-1.5", "llava", "llava-ab"), ("Qwen2-VL", "qwen", "qwen2-laplace")):
    summary = load(SPECTRUM / f"{key}-summary.json")
    share = np.cumsum(load(RESULTS / source / "laplace.json")["motion"]["share"], 0)
    curves = {}
    for j, axis in enumerate("xy"):
        hits = summary[axis]["motion/linear"]["smooth"]["field"]["hits"]
        curves[axis] = dict(hits=hits, rate=[h / 96 for h in hits],
                            energy=[float(share[k - 1, j]) for k in CUTS])
    models.append(dict(name=name, **curves))
assert models[0]["x"]["hits"] == [3, 20, 78, 81, 79, 78] and models[0]["y"]["hits"][1:3] == [79, 74]
assert models[1]["x"]["hits"][1:3] == [83, 92] and models[1]["y"]["hits"][1:3] == [89, 95]

# Score maps tint a pale gray copy of the scene. Like the intervention, every cutoff has the same field norm.
scene = Image.open(io.BytesIO(zipfile.ZipFile(IMAGES).read(SCENE))).convert("RGB")
scene = scene.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
gray = np.asarray(scene.convert("L")).astype(float)
base = np.clip(gray / np.quantile(gray, .6), 0, 1)[..., None] * .62 + .38
capture = np.load(FIELDS)
assert capture["scene"].item() == SCENE
assert capture["model"].tolist() == run["model"]
indices = [capture["cuts"].tolist().index(k) for k in SHOWN]
for name, slot in GOALS.items():
    j = capture["slots"].tolist().index(slot)
    np.testing.assert_array_equal(capture["logits"][indices, j], logits[here, :, slot])
    # The edit was norm-matched across heads before summing. Preserve cancellation.
    kept = capture["fields"][indices, j]
    n = kept.shape[-1]
    assert kept.shape == (4, 24, 24)
    scale = np.quantile(np.abs(kept[-1]), .98)
    for k, field in zip(SHOWN, kept):
        t = np.kron(np.clip(field / scale, -1, 1), np.ones((SIZE // n,) * 2))[..., None]
        tint = 1 - np.abs(t) ** 1.3 * (1 - np.where(t > 0, UP, DOWN) / 255)
        Image.fromarray((255 * base * tint).clip(0, 255).astype("uint8")).save(HERE / f"{name}-{k}.png")
    # Goal picture: the target keeps its color and the other objects fade.
    x, y = np.array(row["pos"][slot + 1]) * SIZE / 448 + SIZE / 2
    keep = Image.new("L", (SIZE, SIZE))
    ImageDraw.Draw(keep).rectangle([x - 70, y - 70, x + 70, y + 70], fill=255)
    pale = Image.blend(scene, Image.new("RGB", scene.size, "white"), .68)
    Image.composite(scene, pale, keep).save(HERE / f"goal-{name}.png")

(HERE / "data.js").write_text("const DATA = " + json.dumps(dict(
    scene=SCENE, shape=row["objects"][0]["shape"], cuts=CUTS, goals=goals, models=models,
    sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in used})) + ";\n")
print(json.dumps(goals), json.dumps(models), sep="\n")
