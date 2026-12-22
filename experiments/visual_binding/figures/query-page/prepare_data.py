"""Light the scene with the model's attention for the first screen of the query page.

Run from the repository root: .venv/bin/python experiments/visual_binding/figures/query-page/prepare_data.py
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).parent
SOURCE = Path("output/binding_circuit/overview-scenes")
FILES = [SOURCE / "qwen.npz", SOURCE / "00.png", SOURCE / "00.json"]
SIZE, N, PAGE = 896, 16, np.array([49, 52, 74.])  # PAGE matches --page in page.css

data = np.load(FILES[0])
run = json.loads(str(data["run"]))
objects = json.loads(FILES[2].read_text())["objects"]
attention = data["00/attention"][0].mean((0, 1))  # cube question, mean over blocks 16-27 and all heads
answer = run["colors"][data["00/native"][0].argmax()]
assert answer == "red", answer

image = np.asarray(Image.open(FILES[1]).convert("RGB")).astype(float)
mask = Image.new("L", (SIZE, SIZE))
for item in objects:
    ImageDraw.Draw(mask).polygon([tuple(2 * v for v in p) for p in item["silhouette"]], fill=255)
floor = ~(np.asarray(mask.filter(ImageFilter.MaxFilter(121))) > 0)
soft = np.asarray(mask.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(1.2))).astype(float)[..., None] / 255

# Presentation only: unread patches fade into the page; read patches show the original render.
y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE - .5
terms = np.stack([x**i * y**j for i in range(4) for j in range(4 - i)], -1)
light = np.stack([terms @ np.linalg.lstsq(terms[floor], image[..., c][floor], rcond=None)[0] for c in range(3)], -1)
dim = np.clip(image / light, 0, 1) * (PAGE + 9) * (1 - soft) + (image * .46 + PAGE * .3) * soft
gain = np.clip(attention / attention.max(), 0, 1) ** .7
lit = np.kron(gain.reshape(N, N), np.ones((SIZE // N,) * 2))[..., None]
out = dim * (1 - lit) + np.clip(image * [1.14, 1.06, .86], 0, 255) * lit  # warm, like Q
seam = np.zeros((SIZE, SIZE, 1))
for k in range(1, N):
    seam[k * SIZE // N, :] = seam[:, k * SIZE // N] = 1
out = out * (1 - .55 * seam) + PAGE * .55 * seam
Image.fromarray(out.clip(0, 255).astype("uint8")).save(HERE / "scene-cube.png")

inside = np.asarray(mask.resize((N, N), Image.Resampling.BOX)).ravel() > 0
provenance = dict(answer=answer, attention_max=float(attention.max()),
                  top_patches=[[int(i) // N, int(i) % N, round(float(gain[i]), 3), bool(inside[i])] for i in np.argsort(-attention)[:12]],
                  sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES})
(HERE / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
print(provenance["top_patches"])
