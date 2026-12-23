"""Score maps for the method overview (Figure 1).

Run from the repository root:
PYTHONPATH=. .venv/bin/python experiments/visual_binding/figures/method-overview/prepare_data.py

Panels b and c reuse the maps and attention of ../circuit-overview. Panel a is computed here:
queries recorded while one object moves in a donor scene, applied to the keys of the overview scene.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiments.visual_binding.geometry.functional_geometry import FIT, IDS, P

HERE = Path(__file__).parent
PREVIOUS = HERE.parent / "circuit-overview"
SOURCE = Path("output/binding_circuit/overview-scenes")
FILES = [SOURCE / "qwen.npz", SOURCE / "00.png", SOURCE / "00.json",
         Path("output/binding_circuit/functional-geometry/paired-trained.npz")]
DONOR, TARGETS = 607, [(-4, -4), (4, -4), (-4, 4), (4, 4)]
EXPECTED = ["cube", "sphere", "cylinder", "pyramid"]
N, SIZE = 16, 448
UP, DOWN = np.array([242, 148, 52]), np.array([150, 164, 180])


def decode(x):
    return (x.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


overview = np.load(FILES[0])
keys = decode(overview["00/keys"])  # block, head, patch, channel
keys -= keys.mean(2, keepdims=True)

# The stored keys must reproduce the recorded score field of a known command.
known = np.load("tmp/direct/qwen.npz")["motion/smooth/128"].reshape(4, 12, 28, 128)[0]
field = overview["00/fields"][0]
np.testing.assert_allclose(np.einsum("bhd,bhnd->bhn", known, keys) / 128**.5,
                           field - field.mean(-1, keepdims=True), atol=1e-4)

queries = decode(np.load(FILES[3])["q"]).reshape(24, 81, 12, 28, 128)[FIT]
scores = np.einsum("spbhd,bhnd->spn", queries, keys, optimize=True) / 128**.5
scores -= scores.mean(1, keepdims=True)  # remove the mean query over the 81 positions
at = [[tuple(p) for p in P].index(t) for t in TARGETS]

# Which of the four objects gains most, for every donor scene.
cover = {}
for item in json.loads(FILES[2].read_text())["objects"]:
    mask = Image.new("L", (SIZE, SIZE))
    ImageDraw.Draw(mask).polygon([tuple(p) for p in item["silhouette"]], fill=255)
    m = np.asarray(mask.resize((N, N), Image.Resampling.BOX)).ravel() / 255
    cover[item.get("shape", item.get("name"))] = m / m.sum()
for scene, row in zip(FIT, scores):
    best = [max(cover, key=lambda k: cover[k] @ row[i]) for i in at]
    assert best == EXPECTED, (IDS[scene], best)
maps = scores[[IDS[i] for i in FIT].index(DONOR)][at]
print({t: {k: round(float(m @ v), 1) for k, m in cover.items()} for t, v in zip(EXPECTED, maps)})

# The same tint as in circuit-overview. The four maps share one scale.
gray = np.asarray(Image.open(FILES[1]).convert("L").resize((SIZE, SIZE), Image.Resampling.LANCZOS)).astype(float)
base = np.clip(gray / np.quantile(gray, .6), 0, 1)[..., None] * .62 + .38
scale = np.quantile(np.abs(maps), .98)
for i, values in enumerate(maps):
    t = np.kron(np.clip(values / scale, -1, 1).reshape(N, N), np.ones((SIZE // N,) * 2))[..., None]
    tint = 1 - np.abs(t) ** 1.3 * (1 - np.where(t > 0, UP, DOWN) / 255)
    Image.fromarray((255 * base * tint).clip(0, 255).astype("uint8")).save(HERE / f"field-{i}.png")

# A paler, less saturated scene so that the blue attention overlay in b and c stands out.
scene = np.asarray(Image.open(PREVIOUS / "scene.png").convert("RGB")).astype(float)
luma = (scene @ [.299, .587, .114])[..., None]
pale = 255 - (255 - (luma + .75 * (scene - luma))) * .78
Image.fromarray(pale.clip(0, 255).astype("uint8")).save(HERE / "scene-pale.png")

data = json.loads((PREVIOUS / "data.js").read_text().removeprefix("const DATA = ").rstrip().rstrip(";"))
data["sha256"] |= {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}
(HERE / "data.js").write_text("const DATA = " + json.dumps(data) + ";\n")
