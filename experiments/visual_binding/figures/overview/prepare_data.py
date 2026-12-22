"""Export overview scene 00 for Qwen2-VL: attention, direction fields and score change.

Run from the repository root: .venv/bin/python experiments/visual_binding/figures/overview/prepare_data.py
"""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SOURCE = Path("output/binding_circuit/overview-scenes")
FILES = [SOURCE / "qwen.npz", SOURCE / "00.png", SOURCE / "00.json",
         Path("tmp/overview/scenes.zip"), Path("tmp/direct/qwen.npz")]
PYRAMID = 3  # object order: cube, sphere, cylinder, pyramid


def centered(x):
    return x - x.mean(-1, keepdims=True)


data = np.load(FILES[0])
run = json.loads(str(data["run"]))
basis = np.load(FILES[4])["motion/smooth/128"]
delta = np.array(json.loads(zipfile.ZipFile(FILES[3]).read("meta.json"))["rows"]["00"]["delta"][PYRAMID - 1])

# Rebuild the applied command: unit linear part plus weighted unit quadratic part, fixed norm.
command = delta.copy()
for start, weight in ((0, 1), (2, run["beta"])):
    part = slice(start, start + 2)
    command[part] *= weight / np.linalg.norm(command[part] @ basis[part])
command *= run["norm"] / np.linalg.norm(command @ basis)

# Fields are centered within each head and summed over the 336 heads.
fields = centered(data["00/fields"].astype(float)).sum((1, 2))
added = command @ fields
own = centered(data["00/scores"][PYRAMID] - data["00/scores"][0]).sum((0, 1))
attention = dict(cube=data["00/attention"][0].mean((0, 1)), pushed=data["00/steered"][PYRAMID - 1].mean(0),
                 pyramid=data["00/attention"][PYRAMID].mean((0, 1)))
answers = [data["00/native"][0].argmax(), data["00/logits"][PYRAMID - 1].argmax(), data["00/native"][PYRAMID].argmax()]
answers = [run["colors"][i] for i in answers]
assert answers == ["red", "green", "green"], answers
assert np.allclose(added, sum(c * f for c, f in zip(command, fields)))

stats = dict(field_rms=(np.abs(command) * fields.std(1)).round(1).tolist(), added_rms=round(float(added.std()), 1),
             own_rms=round(float(own.std()), 1), correlation=round(float(np.corrcoef(added, own)[0, 1]), 3),
             attention_max={k: round(float(v.max()), 4) for k, v in attention.items()})
out = dict(answers=answers, objects=json.loads(FILES[2].read_text())["objects"], stats=stats,
           fields={k: v.round(2).tolist() for k, v in dict(
               x=command[0] * fields[0], y=command[1] * fields[1], added=added, own=own).items()},
           attention={k: v.round(6).tolist() for k, v in attention.items()},
           sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES})
(HERE / "data.js").write_text("const DATA = " + json.dumps(out) + ";\n")
shutil.copyfile(FILES[1], HERE / "scene.png")
print(stats)
