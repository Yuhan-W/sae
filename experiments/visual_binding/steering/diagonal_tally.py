"""Recount diagonal steering hits from every run that reused the two frozen query axes.

Run from the repository root:
.venv/bin/python -m experiments.visual_binding.steering.diagonal_tally
"""

import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path("output/binding_circuit")
RESULTS = Path("experiments/visual_binding/results")
OUT = RESULTS / "diagonal-tally"
COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]


def load(path):
    with (gzip.open if path.suffix == ".gz" else open)(path) as f:
        return json.load(f)


def score(logits, labels):
    """Hits for scene x [horizontal, vertical, diagonal] commands. Ties follow candidate order."""
    ok = np.asarray(logits).argmax(-1) == np.asarray(labels)[:, 1:]
    return dict(hits=ok.sum(0).tolist(), all_three=int(ok.all(1).sum()), n=len(ok))


def labels(scenes, colors=COLORS):
    return [[colors.index(o["color"]) for o in s["objects"]] for s in scenes]


def key(slots, objects):
    """Scene identity: quadrant or slot layout with the object at each slot. Ignores background."""
    slots = np.asarray(slots, float)
    slots = slots / max(1, np.abs(slots).max())
    return tuple(sorted((*np.round(p, 2).tolist(), o["shape"], o["color"]) for p, o in zip(slots, objects)))


rows, scenes = [], {}


def add(name, groups, data, control=None, layouts=1, ids=()):
    control = control and control["hits"][2]
    rows.append(dict(name=name, groups=groups, layouts=layouts, diagonal=data["hits"][2],
                     cardinal=data["hits"][:2], all_three=data["all_three"], n=data["n"],
                     random_diagonal=control))
    if ids:
        scenes[name] = list(ids)


# The later runs load separate copies of the axes. Require the same columns.
fit = np.load(ROOT / "spatial-axes-fit.npz")["axes"].astype(float)
np.testing.assert_allclose(np.load(ROOT / "native-query-translation/axes.npy").T, fit, rtol=1e-6)
np.testing.assert_allclose(np.load(RESULTS / "address-space/axes.npz")["native"], fit, rtol=1e-6)

# Original withheld corners.
m = load(ROOT / "spatial-axes-metrics.json")["shape"]["conditions"]
pick = lambda c: dict(hits=m[c]["target_counts"][1:], all_three=m[c]["all_three_moves"], n=24)
add("New scenes", 24, pick("axis/2.0"), pick("random/2.0"))

# Six layouts of 24 groups.
data = load(ROOT / "spatial-axes-generalization.json.gz")
s = data["scenes"]
get = lambda name: [[e["logits"] for e in r["edits"] if e["name"] == name] for r in s]
add("Six layouts", 24, score(get("learned"), labels(s)), score(get("random_matched"), labels(s)), 6,
    [key(r["slots"], r["objects"]) for r in s if r["cohort"] == "reference"])
flips = {}
sub = [r for r in s if r["cohort"] == "competing_diagonals"]
for name, target in (("flip_x_matched", 1), ("flip_y_matched", 2)):
    flips[name] = 0
    for r, lab in zip(sub, labels(sub)):
        x = [e["logits"] for e in r["edits"] if e["name"] == name][0]
        # The mirrored location is the occupied slot with one sign reversed.
        want = np.array(r["slots"][3]) * ([-1, 1] if name == "flip_x_matched" else [1, -1])
        slot = int(np.abs(np.array(r["slots"]) - want).sum(1).argmin())
        flips[name] += int(np.argmax(x) == lab[slot])

# Dense command scan, read at the target displacement.
man = load(ROOT / "spatial-axes-response/manifest.json")
x, r0, lab = [], [], []
for layout in ("reference", "competing_diagonals"):
    z = np.load(ROOT / f"spatial-axes-response/{layout}.npz")
    for i, r in enumerate(man["scenes"][layout]):
        at = [int(np.abs(z["grid"] - np.array(p)).sum(1).argmin()) for p in r["slots"][1:]]
        assert np.allclose(z["grid"][at], r["slots"][1:])
        x.append(z["logits"][i, at])
        lab.append(labels([r])[0])
        # Random span with a matched Gram matrix, sampled on a ring at the diagonal norm.
        r0.append((z["logits"][i, 137:].argmax(-1) == lab[-1][3]).any())
add("Dense command scan", 8, score(x, lab), dict(hits=[None, None, int(sum(r0))]), 2,
    [key(r["slots"], r["objects"]) for r in man["scenes"]["reference"]])

# Rendered scenes. Order in the archives is the diagonal sweep, then horizontal, then vertical.
from experiments.visual_binding.transfer.spatial_render_transfer import stimuli  # noqa: E402

lab = [[COLORS.index(o["color"]) for o in stimuli(i)[1]] for i in range(12)]
x = [np.load(ROOT / f"blender-spatial-transfer/{k}.npz")["logits"][:, [5, 6, 4]]
     for k in ("blender_3d", "flat_2d", "grid_2d")]
blender = {k: score(v, lab)["hits"] for k, v in zip(("blender_3d", "flat_2d", "grid_2d"), x)}
add("Blender shapes and two flat versions", 12, score(np.concatenate(x), lab * 3), layouts=3)
lab = [[COLORS.index(o["color"]) for o in stimuli(i, household=True)[1]] for i in range(12)]
add("Household objects", 12, score(np.load(ROOT / "household-spatial-transfer/data.npz")["logits"][:, [5, 6, 4]], lab))

# Audit of fitting methods, frozen axes only, two layouts.
z = load(ROOT / "query-axis-audit/results.json.gz")["rows"]
s = z["reference"] + z["shifted"]
get = lambda name: [r["edits"][name]["logits"] for r in s]
add("Fit comparison, grid and shifted", 48, score(get("frozen"), labels(s)), score(get("random"), labels(s)), 2,
    [key(r["slots"], r["objects"]) for r in z["reference"]])
f = load(RESULTS / "2026-12-14-query-axis-audit/metrics.json")["followup"]
f = [f[k]["methods"]["original_2"] for k in ("reference", "shifted")]
add("Repeat on new scenes", 47, dict(hits=np.sum([v["hits"] for v in f], 0).tolist(),
                                     all_three=sum(v["all_three"] for v in f), n=94), layouts=2)

# Later grids. Command strength is scale 2 in the first and query norm 150 in the others.
s = sum((load(RESULTS / f"2026-12-16-angular-control/{k}.json")["rows"] for k in ("full36_gap0", "full60_gap0")), [])
lab = [r["labels"] for r in s]
add("Grid in the angular study", 48, score([r["multi"][1:] for r in s], lab), score([r["random"] for r in s], lab),
    ids=[key([[0, 0], [r["sign"][0], 0], [0, r["sign"][1]], r["sign"]], r["objects"]) for r in s])
s = [load(RESULTS / f"address-space/{k}.json")["rows"] for k in ("grid", "confirm_grid")]
lab = [r["labels"] for r in s[0] + s[1]]
add("Comparison with key-derived axes", 96,
    score([r["native150"] for r in s[0]] + [r["native"] for r in s[1]], lab),
    score([r["random150"] for r in s[0]] + [r["random"] for r in s[1]], lab),
    ids=[key(r["pos"], r["objects"]) for r in s[0] + s[1]])

# Other models, with axes fitted separately under the same split.
g = load(ROOT / "qwen25-visual-binding-replication/geometry.json.gz")["corners"]
get = lambda name: [r["conditions"][name]["logits"][1:] for r in g]
others = {"Qwen2.5-VL": dict(new=score(get("axis/2.0"), labels(g)), random=score(get("random/2.0"), labels(g)))}
c = load(RESULTS / "direct-spectrum/llava-summary.json")["composition"]
names = ["reference", "translated", "rescaled", "irregular", "combined", "competing_diagonals"]
others["LLaVA-1.5"] = dict(
    new=c["test"]["axis"], random=c["test"]["random"],
    layouts=dict(hits=np.sum([c[k]["axis"]["hits"] for k in names], 0).tolist(),
                 all_three=sum(c[k]["axis"]["all_three"] for k in names), n=144),
    layouts_random=int(sum(c[k]["random"]["hits"][2] for k in names)))

total = dict(diagonal=sum(r["diagonal"] for r in rows), n=sum(r["n"] for r in rows),
             all_three=sum(r["all_three"] for r in rows), groups=sum(r["groups"] for r in rows))
flat = [(n, k) for n, v in scenes.items() for k in v]
seen, repeats = {}, []
for n, k in flat:
    if k in seen:
        repeats.append([seen[k], n])
    seen.setdefault(k, n)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    out = dict(rows=rows, total=total, sign_flips=flips, blender=blender, others=others,
               repeated_scenes=dict(compared=len(flat), repeats=repeats))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        print(r)
    print(total, flips, blender, others, len(flat), repeats, sep="\n")
