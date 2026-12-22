"""Pairing of query and key spatial functions, and the score gain of query changes.

Run from the repository root (about a minute; LLaVA initial matrices are computed here):
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python experiments/visual_binding/figures/qk-pairing/prepare_data.py

pairing  share of the crossed score interaction carried by each pair of functions (rows q, columns k),
         after row and column centering, summed over heads and 16 held-out assignments. Same definition
         as llava/geometry.py:crossed and geometry/matched_qk.py:summarize. Initial: mean of three seeds.
spectra  query and score energy by key gain rank, see spectrum.py; checked against archived values.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from experiments.visual_binding.llava.common import TEST, P, decode  # noqa: E402
from spectrum import FILES, spectrum  # noqa: E402

HERE = Path(__file__).parent
R = Path("experiments/visual_binding/results")
SEEDS = ["init0", "init1", "init2"]
PHI = np.column_stack([P, P**2]).astype(float)
PHI = (PHI - PHI.mean(0)) / PHI.std(0)
used = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in FILES}


def load(path):
    used[str(path)] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return json.loads(Path(path).read_text())


def pairing(run):
    path = f"tmp/llava-init/{run}.npz"
    used[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    z = np.load(path)
    q, k = decode(z["q"][TEST]), z["obj"][TEST]
    terms = total = 0
    for a, b in zip(q, k):
        c = a.transpose(1, 0, 2).astype(float) @ b.transpose(1, 2, 0).astype(float)
        c -= c.mean(-1, keepdims=True)
        c -= c.mean(-2, keepdims=True)
        terms = terms + ((PHI.T @ c @ PHI / 81) ** 2).sum(0)
        total += (c**2).sum()
    return terms / total


paired = load(R / "functional-geometry/paired.json")
metrics = load(R / "spectral-filter/metrics.json")
motion = load(R / "llava-ab/motion.json")
operator = load(R / "llava-ab/operator.json")["spectrum"]["motion"]

np.testing.assert_allclose(pairing("trained"), motion["crossed"]["energy"], rtol=1e-6)
initial = {
    "Qwen2-VL": np.array([paired[s]["cross"]["energy_fraction"] for s in SEEDS]),
    "LLaVA-1.5": np.array([pairing(s) for s in SEEDS]),
}
trained = {"Qwen2-VL": np.array(paired["trained"]["cross"]["energy_fraction"]), "LLaVA-1.5": np.array(motion["crossed"]["energy"])}
qwen = load(R / "spectral-filter/orthogonal.json")["ref"]
llava = load(R / "llava-ab/switch.json")["transmission"]
# Rows are estimates and the two layout-bootstrap bounds. Columns are score and Fisher.
ratios = {
    "qwen": np.vstack([qwen["values"][2], np.array(qwen["interval"])[:, 2]])[:, 1:3],
    "llava": np.vstack([llava["pooled"], llava["ci"]])[:, 1:3],
}
panels = {}
for name, key, want, diagonal in [("Qwen2-VL", "qwen", metrics["trained"]["motion"], .888), ("LLaVA-1.5", "llava", operator, .819)]:
    f = spectrum(key)
    np.testing.assert_allclose(f["gain"], want["relative"], rtol=1e-5)  # archived gains, quoted in the paper
    np.testing.assert_allclose([f["input"][:8].sum(), f["output"][:8].sum()], [want["raw"][7], want["score"][7]], atol=2e-3)
    np.testing.assert_allclose(trained[name].trace(), diagonal, atol=1e-3)
    estimate, low, high = ratios[key]
    assert np.all((low <= estimate) & (estimate <= high))
    panels[name] = dict(ratios=ratios[key].T.tolist())
    for source in ("input", "output", "random"):
        curve = np.cumsum(f[source])
        np.testing.assert_allclose(curve[-1], 1)
        panels[name][source] = curve.round(7).tolist()
    print(name, "top eight", [panels[name][k][7] for k in ("input", "output", "random")], "gain", estimate)

(HERE / "data.js").write_text("const DATA = " + json.dumps(dict(models=[
    dict(name=n, rope=r, initial=initial[n].mean(0).round(5).tolist(), trained=trained[n].round(5).tolist(), panel=panels[n])
    for n, r in [("Qwen2-VL", "multimodal RoPE"), ("LLaVA-1.5", "1D raster RoPE")]], sha256=used), separators=(",", ":")) + ";\n")
