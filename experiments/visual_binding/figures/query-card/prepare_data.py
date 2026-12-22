"""Prepare the query card: relit scene, score maps drawn as color, and attention beams.

Run from the repository root: .venv/bin/python experiments/visual_binding/figures/query-card/prepare_data.py
"""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).parent
SOURCE = Path("output/binding_circuit/overview-scenes")
FILES = [SOURCE / "qwen.npz", SOURCE / "00.png", SOURCE / "00.json",
         Path("tmp/overview/scenes.zip"), Path("tmp/direct/qwen.npz")]
PYRAMID, SIZE, N, BEAMS = 3, 896, 16, 10
CARD, US, MODEL = (234, 233, 241), (91, 52, 232), (27, 36, 48)


def centered(x):
    return x - x.mean(-1, keepdims=True)


data = np.load(FILES[0])
run = json.loads(str(data["run"]))
objects = json.loads(FILES[2].read_text())["objects"]
basis = np.load(FILES[4])["motion/smooth/128"]
delta = np.array(json.loads(zipfile.ZipFile(FILES[3]).read("meta.json"))["rows"]["00"]["delta"][PYRAMID - 1])

# The applied command: unit linear part plus weighted unit quadratic part, at a fixed norm.
command = delta.copy()
for start, weight in ((0, 1), (2, run["beta"])):
    part = slice(start, start + 2)
    command[part] *= weight / np.linalg.norm(command[part] @ basis[part])
command *= run["norm"] / np.linalg.norm(command @ basis)
fields = centered(data["00/fields"].astype(float)).sum((1, 2))
maps = dict(right=command[0] * fields[0], down=command[1] * fields[1], both=command @ fields,
            own=centered(data["00/scores"][PYRAMID] - data["00/scores"][0]).sum((0, 1)))
attention = dict(cube=data["00/attention"][0].mean((0, 1)), pushed=data["00/steered"][PYRAMID - 1].mean(0),
                 pyramid=data["00/attention"][PYRAMID].mean((0, 1)))
answers = [run["colors"][i] for i in (data["00/native"][0].argmax(), data["00/logits"][PYRAMID - 1].argmax(),
                                      data["00/native"][PYRAMID].argmax())]
assert answers == ["red", "green", "green"], answers

# Presentation only: divide out the smooth floor lighting so the objects stand on the card.
image = np.asarray(Image.open(FILES[1]).convert("RGB")).astype(float)
near = Image.new("L", (SIZE, SIZE))
for item in objects:
    ImageDraw.Draw(near).polygon([tuple(2 * v for v in p) for p in item["silhouette"]], fill=255)
solid = np.asarray(near) > 0
floor = ~(np.asarray(near.filter(ImageFilter.MaxFilter(121))) > 0)
y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE - .5
terms = np.stack([x**i * y**j for i in range(4) for j in range(4 - i)], -1)
light = np.stack([terms @ np.linalg.lstsq(terms[floor], image[..., c][floor], rcond=None)[0] for c in range(3)], -1)
relit = np.clip(image / light, 0, 1)
edge = np.clip(np.minimum(.5 - abs(x), .5 - abs(y)) / .16, 0, 1)[..., None]
relit = 1 - (1 - relit) * edge * edge * (3 - 2 * edge)  # shadows fade out before the frame
soft = np.asarray(near.filter(ImageFilter.GaussianBlur(1.2))).astype(float)[..., None] / 255
table = np.clip(relit * CARD, 0, 255)
color = table * (1 - soft) + image * soft
gray = image.mean(-1, keepdims=True)
faded = table * (1 - soft) + (gray * .28 + 172) * soft
Image.fromarray(color.astype("uint8")).save(HERE / "scene.png")
# Objects alone, so the beams can run across the table behind them.
Image.fromarray(np.dstack([image, soft * 255]).astype("uint8")).save(HERE / "objects.png")

for name, values in maps.items():
    gain = np.clip(values / np.quantile(np.abs(values), .95), 0, 1) ** .6  # losses stay gray
    lit = np.kron(gain.reshape(N, N), np.ones((SIZE // N,) * 2))[..., None]
    actor = np.array(MODEL if name == "own" else US)
    ground = 1 - (1 - soft) * lit * .13
    out = (faded * (1 - lit) + color * lit) * ground + actor * (1 - ground)
    Image.fromarray(out.clip(0, 255).astype("uint8")).resize((SIZE // 2,) * 2, Image.Resampling.BOX).save(HERE / f"{name}.png")

peak = max(a.max() for a in attention.values())
beams = {k: [dict(x=(i % N + .5) / N, y=(i // N + .5) / N, w=round(float(a[i] / peak), 4))
             for i in np.argsort(-a)[:BEAMS].tolist()] for k, a in attention.items()}
stats = dict(beam_share={k: round(float(np.sort(a)[-BEAMS:].sum() / a.sum()), 3) for k, a in attention.items()},
             correlation=round(float(np.corrcoef(maps["both"], maps["own"])[0, 1]), 3))
(HERE / "data.js").write_text("const DATA = " + json.dumps(dict(
    answers=answers, beams=beams, stats=stats,
    sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES})) + ";\n")
print(stats)
