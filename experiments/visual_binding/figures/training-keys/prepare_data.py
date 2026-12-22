"""Object-key components and effective addresses, random initialization against trained.

Run from the repository root:
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python experiments/visual_binding/figures/training-keys/prepare_data.py

  modes      PCA of centered object-key trajectories before RoPE, fitted on 8 donor assignments and
             applied to 16 held-out ones, as in ../qk-geometry. Maps are held-out means.
  addresses  read from ../init-addresses/data.js (the dQ rows); not refit.
init0 is drawn. All three draws enter the printed ranges and checks.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from experiments.visual_binding.llava.common import FIT, TEST, P  # noqa: E402

HERE = Path(__file__).parent
ADDRESS = HERE.parent / "init-addresses/data.js"
RUNS = ["init0", "init1", "init2", "trained"]
MODELS = [
    ("Qwen2-VL", "multimodal RoPE", "output/binding_circuit/functional-geometry/paired-{}.npz", "object_pre"),
    ("LLaVA-1.5", "1D raster RoPE", "tmp/llava-init/{}.npz", "pre"),
]
PHI = np.column_stack([P, P**2]).astype(float)
PHI = (PHI - PHI.mean(0)) / PHI.std(0)


def modes(x):
    x = x.reshape(24, 81, -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    donors = x[FIT].reshape(-1, x.shape[-1])
    w, v = np.linalg.eigh((donors @ donors.T).astype(float))
    w, v = w[::-1][:8], v[:, ::-1][:, :8]
    coef = x[TEST] @ (donors.T @ v / np.sqrt(w))
    share = (coef**2).sum((0, 1)) / float((x[TEST] ** 2).sum())
    maps = coef.mean(0)[:, :4]
    # Fraction of each map that varies between columns, after averaging over rows.
    grid = np.empty((9, 9, 4))
    grid[P[:, 1].astype(int) + 4, P[:, 0].astype(int) + 4] = maps
    across = (grid.mean(0) ** 2).mean(0) / (grid**2).mean((0, 1))
    r2 = {}
    for name, target in zip("xy", PHI.T):
        t = np.tile(target, len(TEST))
        for k in (4, 8):
            c = coef[..., :k].reshape(-1, k)
            r2[f"{name}{k}"] = round(1 - float(((t - c @ np.linalg.lstsq(c, t, rcond=None)[0]) ** 2).mean()), 3)
    near = abs(np.corrcoef(maps.T, PHI.T)[:4, 4:]).argmax(1)
    maps = maps * np.sign((maps * PHI[:, near]).sum(0))
    return dict(share=share[:4].round(4).tolist(), maps=[np.round(m / abs(m).max(), 3).tolist() for m in maps.T]), r2, across


text = ADDRESS.read_text()
old = json.loads(text[text.index("{"):text.rindex("}") + 1])
assert np.array_equal(old["positions"], P)
used, out = [str(ADDRESS.relative_to(Path.cwd())) if ADDRESS.is_absolute() else str(ADDRESS)], []
for (name, rope, file, key), a in zip(MODELS, old["models"]):
    assert a["name"] == name
    item = dict(name=name, rope=rope, modes={}, share_all=[], address=dict(
        init=a["init"]["dQ"], trained=a["trained"]["dQ"], init_r_all=a["init_r_all"]["dQ"]))
    for run in RUNS:
        path = file.format(run)
        used.append(path)
        item["modes"][run], r2, across = modes(np.load(path)[key])
        print(name, run, "share", item["modes"][run]["share"], "R2", r2, "between columns", across.round(3))
        assert r2["y4"] > .9 and (r2["x4"] > .9 if run == "trained" else r2["x4"] < .05)
    print(name, "address extent", [float(np.abs(a[s]["dQ"]["grid"]).max()) for s in ("init", "trained")])
    item["modes"] = {k: item["modes"][k] for k in ("init0", "trained")}
    out.append(item)
(HERE / "data.js").write_text("const DATA = " + json.dumps(dict(
    positions=P.tolist(), models=out,
    sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in used}), separators=(",", ":")) + ";\n")
