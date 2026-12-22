"""Attention and score maps for the circuit overview.

Run from the repository root: .venv/bin/python experiments/visual_binding/figures/circuit-overview/prepare_data.py
"""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
SOURCE = Path("output/binding_circuit/overview-scenes")
FILES = [SOURCE / "qwen.npz", SOURCE / "00.png", SOURCE / "00.json",
         Path("tmp/overview/scenes.zip"), Path("tmp/direct/qwen.npz")]
PYRAMID, N, SIZE = 3, 16, 448
UP, DOWN = np.array([242, 148, 52]), np.array([150, 164, 180])


def centered(x):
    return x - x.mean(-1, keepdims=True)


data = np.load(FILES[0])
run = json.loads(str(data["run"]))
objects = json.loads(FILES[2].read_text())["objects"]
basis = np.load(FILES[4])["motion/smooth/128"]
delta = np.array(json.loads(zipfile.ZipFile(FILES[3]).read("meta.json"))["rows"]["00"]["delta"][PYRAMID - 1])

# The applied edit: unit linear part plus weighted unit quadratic part, at a fixed norm.
command = delta.copy()
for start, weight in ((0, 1), (2, run["beta"])):
    part = slice(start, start + 2)
    command[part] *= weight / np.linalg.norm(command[part] @ basis[part])
command *= run["norm"] / np.linalg.norm(command @ basis)
fields = centered(data["00/fields"].astype(float)).sum((1, 2))
maps = dict(right=command[0] * fields[0], down=command[1] * fields[1], both=command @ fields,
            pyramid=centered(data["00/scores"][PYRAMID].astype(float)).sum((0, 1)),
            cube=centered(data["00/scores"][0].astype(float)).sum((0, 1)))
maps["own"] = maps["pyramid"] - maps["cube"]
scale = {name: np.quantile(np.abs(values), .98) for name, values in maps.items()}
scale["pyramid"] = scale["cube"] = np.quantile(np.abs(np.r_[maps["pyramid"], maps["cube"]]), .98)
assert command[0] > 0 and command[1] > 0

# Scores tint a pale gray copy of the scene. The two native scores share a scale; every other map has its own.
gray = np.asarray(Image.open(FILES[1]).convert("L").resize((SIZE, SIZE), Image.Resampling.LANCZOS)).astype(float)
base = np.clip(gray / np.quantile(gray, .6), 0, 1)[..., None] * .62 + .38
for name, values in maps.items():
    t = np.clip(values / scale[name], -1, 1).reshape(N, N)
    t = np.kron(t, np.ones((SIZE // N,) * 2))[..., None]
    tint = 1 - np.abs(t) ** 1.3 * (1 - np.where(t > 0, UP, DOWN) / 255)
    Image.fromarray((255 * base * tint).clip(0, 255).astype("uint8")).save(HERE / f"score-{name}.png")

# Mean change on each object, to check the wording under the maps.
for item in objects:
    mask = Image.new("L", (SIZE, SIZE))
    ImageDraw.Draw(mask).polygon([tuple(p) for p in item["silhouette"]], fill=255)
    cover = np.asarray(mask.resize((N, N), Image.Resampling.BOX)).ravel() / 255
    print(item.get("shape", item.get("name")), {k: round(float((v * cover).sum() / cover.sum()), 1) for k, v in maps.items()})

answers = [run["colors"][data["00/native"][0].argmax()], run["colors"][data["00/logits"][PYRAMID - 1].argmax()],
           run["colors"][data["00/native"][PYRAMID].argmax()]]
assert answers == ["red", "green", "green"], answers
attention = dict(cube=data["00/attention"][0].mean((0, 1)), edited=data["00/steered"][PYRAMID - 1].mean(0),
                 pyramid=data["00/attention"][PYRAMID].mean((0, 1)))
print("both vs own:", np.corrcoef(maps["both"], maps["own"])[0, 1].round(3))
shutil.copyfile(FILES[1], HERE / "scene.png")
(HERE / "data.js").write_text("const DATA = " + json.dumps(dict(
    answers=answers, attention={k: [round(float(v), 6) for v in a] for k, a in attention.items()},
    sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES})) + ";\n")
print({k: round(float(a.max()), 4) for k, a in attention.items()})
