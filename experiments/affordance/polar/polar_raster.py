"""Prescore geometry, raster and prompt checks for the locked polar design."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image, __version__ as pillow_version

from polar_design import (previous, q, ds, require, digest, exact, file_hash, read_json, atomic_npz,
                          HERE, NAMES, ZIP_NAME, ZIP_SHA, ROSTER, plan, positions, tally)

PIXELS = "5e2f0df9c3ec19f9afdc01578eecb9c698a5a8064b0ff23cc7946ca4444abef1"
INPUTS = HERE / "stimuli"
CORE = ("polar_design.py", "polar_raster.py", "polar_capture.py", "polar.sbatch", "protocol.md",
        "polar_ready.py", "polar_export.py", "polar_metrics.py", "polar_tables.py", "test_polar.py")


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def prompts(g):
    return [("reach_pos", "A", order, q.bh.build_prompt("P1", "reach_pos", "A", order, g))
            for order in q.ORDERS]


def edges(panel):
    # These edits must only affect the named object, including all off-diagonal legs.
    if panel == "A":
        links = [("wide", "wide_in"), ("wide", "wide_out"), ("reference", "wide"),
                 ("in", "wide_in"), ("out", "wide_out"), ("turn_arm", "turn_both"),
                 ("reference", "chord_minus"), ("reference", "chord_plus"),
                 ("long", "wide_long"), ("short", "wide_short")]
        arms = [("wide", "wide_long"), ("wide", "wide_short"),
                ("reference", "turn_arm"), ("wide", "turn_both")]
    else:
        links = [(u, v) for k in ("in", "out") for u, v in
                 [("reference", "beta_"+k), (k, "joint_"+k), ("beta_"+k, "joint_"+k), ("reference", "joint_"+k)]]
        arms = []
    links += [("reference", k) for k in ("in", "out", "arc")]
    arms += [("reference", k) for k in ("long", "short", "rotation")]
    return [(u, v, "button") for u, v in links]+[(u, v, "arm") for u, v in arms]


def render(g, save):
    gid, panel = g["gid"], g["panel"]
    specs = positions(g, g["phi"])
    rec, arrays, masks = {}, {}, {}
    rows, edits = [], []
    for name in NAMES[panel][:-2]:
        s = specs[name]
        im, m = ds.render_image(s)
        raw = {k: np.array(v) for k, v in m.items()}
        ds._check_image(dict(images=specs, disagree=panel=="B"), name, s, raw, gid+"/"+name, ds.RENDERINGS["S0"])
        pix = np.array(im)
        right = s["button"][0] > 224
        other = raw["button"][:, :224] if right else raw["button"][:, 224:]
        require(not other.any() and raw["button"].any(), "Disc crosses midline")
        # Coverage weighted centroids independently check that a shifted target was rendered.
        xx = raw["button"].sum(axis=0).astype(float)
        yy = raw["button"].sum(axis=1).astype(float)
        axis = np.arange(448)+0.5
        center = [float(axis @ w / w.sum()) for w in (xx, yy)]
        require(np.linalg.norm(np.subtract(center, s["button"])) < .4, "Raster centroid")
        arrays[name], masks[name] = pix, raw
        rows.append([name, sha(pix), *[sha(raw[k]) for k in q.OBJECTS], *center])
    for u, v, obj in edges(panel):
        require(all(np.array_equal(masks[u][o], masks[v][o]) for o in q.OBJECTS if o != obj), "Nuisance changed")
        delta = dict(family=obj)
        ds._check_edit(delta, specs[v], arrays[v], masks[v], (arrays[u], masks[u]), gid+"/"+u+"-"+v)
        edits.append([u, v, obj, delta["changed_pixels"], delta["changed_cells"]])
    arrays["mirror"] = arrays["reference"][:, ::-1].copy()
    arrays["blank"] = np.asarray(Image.new("RGB", (448,448), ds.BACKGROUNDS[g["background"]]))
    rows.extend([[name, sha(arrays[name])] for name in ("mirror","blank")])
    rec.update(gid=gid, hashes=rows, edges=edits)
    if save:
        path = INPUTS/(gid+".npz")
        require(not path.exists(), "Preserve inputs")
        atomic_npz(path, rgb=np.stack([arrays[n] for n in NAMES[panel]]))
        rec["npz"] = file_hash(path)
    return rec


def common(groups, recs, prior):
    require(digest(groups) == ROSTER and len(groups) == len(recs) == 480, "Roster")
    require(file_hash(prior) == PIXELS, "Pixel history")
    prior_hashes = read_json(prior)
    used = {x[0] for k in ("original","pilot") for x in prior_hashes[k].values()}
    known = len(used)
    require(known == 2970, "Old raster count")
    blank, rows, links = set(), 0, 0
    for g, rec in zip(groups, recs, strict=True):
        panel = g["panel"]
        require(rec["gid"] == g["gid"] and tuple(r[0] for r in rec["hashes"]) == NAMES[panel], "Input order")
        require([tuple(r[:3]) for r in rec["edges"]] == edges(panel), "Edge order")
        links += len(rec["edges"])
        for label, h, *_ in rec["hashes"]:
            rows += 1
            if label == "blank":
                blank.add(h)
            else:
                require(h not in used, "Duplicate decoded RGB " + g["gid"] + "/" + label)
                used.add(h)
    require(rows == 7920 and len(used)-known == 7440 and len(blank) == 2 and not (blank & used), "Counts")
    return dict(roster=ROSTER, old_rgb=known, nonblank=len(used)-known, blanks=len(blank), levels=rows,
                scores=2*rows, links=links, pixels=digest([r["hashes"] for r in recs]),
                edge_stats=digest([r["edges"] for r in recs]), draws=tally(groups))


def check_schedule(groups, path):
    require(file_hash(path) == previous.FROZEN["tokens.json"], "Prompt lock")
    tokens = read_json(path)
    used = {p for g in groups for p in prompts(g)}
    allowed = {tuple(row[:4]) for row in tokens["prompts"] if row[:2] == ["reach_pos", "A"]}
    require(used == allowed and len(used) == 8 and all(len(x)==1 for x in tokens["candidates"].values()), "Schedule")
    return tokens


def locked_inputs():
    previous.pin()
    require(file_hash(previous.PILOT / ZIP_NAME) == ZIP_SHA, "Prior frozen fit archive")
    return {f:file_hash(HERE/f) for f in CORE}


def prepare(save, archive, token_path, path, workers):
    require(not path.exists(), "Preserve previous audit")
    sources = locked_inputs() if save else {}
    groups = plan()
    require(digest(groups) == ROSTER, "Plan hash")
    check_schedule(groups, token_path)
    if save:
        INPUTS.mkdir(exist_ok=False)
    recs = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, rec in enumerate(pool.map(lambda g: render(g, save), groups), 1):
            recs.append(rec)
            if i % 80 == 0:
                print("AUDITED", i, flush=True)
    summary = common(groups, recs, archive)
    exact(path, dict(summary=summary, groups=groups, records=recs, sources=sources,
                     versions=[np.__version__, pillow_version], renderer=q.PINNED["affordance/dataset"],
                     program=file_hash(__file__), design=file_hash(HERE/"polar_design.py")))
    print("AUDIT", file_hash(path), summary["pixels"], summary["edge_stats"], summary["links"], flush=True)


if __name__ == "__main__":
    require(sys.argv[1:] == ["prepare"], "Explicit prescore mode")
    prepare(True, previous.PILOT/"p1_pixel_check.json", q.BASE/"tokens.json", HERE/"inputs.json", 6)
