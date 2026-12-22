"""Collect the values drawn by the init-addresses figure.

Reads results/initialization (read-only), produced by llava/compare_init.py, and writes
data.js, a global `DATA` object. SHA-256 hashes of every input are in DATA.inputs.

Per model (Qwen2-VL, LLaVA-1.5) and network (init0 = seed 2026122201, trained):
  K   K-only ridge address after the current layer's rotation ("ridge" in the JSON)
  dQ  natural address: last-token query differences read post-rotation keys ("natural")
  K_pre  K-only ridge address before rotation ("ridge_pre"), drawn only as the grey
         underlay for trained LLaVA
Each address is the mean lattice over the 16 held-out assignments, 81 sites in physical
row-major order (x fastest, y from -4 at the top to 4). r are the off-axis Pearson
correlations with physical x and y. For the initial column, r is also given for all three
draws (init0-init2) so the figure can print their range.

Nothing here is refit. The seed-averaged correlations quoted in the run README are asserted.
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "results" / "initialization"
MODELS = [("qwen", "Qwen2-VL", "multimodal RoPE"), ("llava", "LLaVA-1.5", "1D raster RoPE")]
INITS = ["init0", "init1", "init2"]
READERS = {"K": "ridge", "dQ": "natural", "K_pre": "ridge_pre"}

# README table: off-axis x / y, averaged over the three initial draws (initial rows)
README = {
    ("Qwen2-VL", "initial"): dict(ridge_pre=(.134, .995), ridge=(.198, .995), natural=(-.022, .544)),
    ("Qwen2-VL", "trained"): dict(ridge_pre=(.988, .985), ridge=(.988, .986), natural=(.984, .983)),
    ("LLaVA-1.5", "initial"): dict(ridge_pre=(.038, .989), ridge=(-.046, .952), natural=(.055, -.053)),
    ("LLaVA-1.5", "trained"): dict(ridge_pre=(.954, .986), ridge=(.292, .975), natural=(.935, .993)),
}

P = [(x, y) for y in range(-4, 5) for x in range(-4, 5)]
inputs, models = {}, []
for key, name, position in MODELS:
    runs = {}
    for t in INITS + ["trained"]:
        path = SRC / f"{name}-{t}.json"
        inputs[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        runs[t] = json.loads(path.read_text())
    assert runs["init0"]["run"]["seed"] == 2026122201
    for phase, names in [("initial", INITS), ("trained", ["trained"])]:
        for reader, want in README[(name, phase)].items():
            got = [sum(runs[t][reader]["r"][j] for t in names) / len(names) for j in (0, 1)]
            assert all(abs(g - w) < 1e-3 for g, w in zip(got, want)), (name, phase, reader, got, want)

    def pack(t, reader):
        d = runs[t][READERS[reader]]
        assert len(d["grid"]) == 81
        return dict(grid=[[round(v, 5) for v in p] for p in d["grid"]], r=[round(v, 3) for v in d["r"]],
                    sv_ratio=round(d["sv_ratio"], 3))

    m = dict(key=key, name=name, position=position, hits={t: runs[t]["hits"] for t in runs})
    m["init"] = {r: pack("init0", r) for r in ("K", "dQ")}
    m["trained"] = {r: pack("trained", r) for r in ("K", "dQ", "K_pre")}
    m["init_r_all"] = {r: [[round(v, 3) for v in runs[t][READERS[r]]["r"]] for t in INITS] for r in ("K", "dQ")}
    models.append(m)

out = dict(inputs=inputs, positions=P, models=models)
(HERE / "data.js").write_text("window.DATA = " + json.dumps(out, separators=(",", ":")) + ";\n")
for m in models:
    print(m["name"], {r: m["init_r_all"][r] for r in m["init_r_all"]})
