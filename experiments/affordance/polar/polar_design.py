"""Q4 polar edits. Only fresh groups are rendered. Existing manifests supply identity checks."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import math

import numpy as np
from PIL import Image
import pilot_inputs as previous
from phase1_inputs import ds, require, file_hash, digest, read_json, exact
import phase1_inputs as q
from experiments.visual_binding.common import atomic_npz

HERE = Path(__file__).resolve().parent
SEEDS = {"A": 2026121711, "B": 2026121712}
SIGNS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
REPS = 4
PAIR = ("in", "out")
CONTROLS = ("long", "short", "arc", "rotation", "translation", "mirror", "blank")
NAMES = {
    "A": ("reference", "in", "out", "wide", "wide_in", "wide_out",
          "turn_arm", "turn_both", "chord_minus", "chord_plus", "wide_long", "wide_short") + CONTROLS,
    "B": ("reference", "in", "out", "beta_in", "beta_out", "joint_in", "joint_out") + CONTROLS,
}
ZIP_NAME = "q4_p1_extension_20261217_b1.zip"
ZIP_SHA = "381a2cb0ca5e55bc69901517d5217f0f267cee4d70789deb4e3995da1a5266d2"
PINS = {"pilot_inputs.py": "d4bcdd03c6142c4176355421917ab38057d6225a8a5186a791f5b774a0cb3f49",
        "pilot_capture.py": "67e15e978f4728f0c2ea69d84ff17c238c6863c785543f672245796d7250d16e"}
ROSTER = "3f83867aeea6602badc5b9cb8fd1fcf653046a02a41956633bd7c6468e2e65a8"


def positions(g, phi):
    L, d = g["L"], g["d"]
    a = g["panel"] == "A"
    sx, sy = g["sx"], g["sy"]
    dx = g["dx"]
    beta = 24.0 if a else math.degrees(math.asin(dx / d))
    specs = {}

    def add(name, r=d, b=beta, ell=L, side=sx, arm=phi, delta=0):
        x, y = g["offset"]
        draw = dict(g, ordinary_bearing=b, offset=[x, y + delta])
        specs[name] = ds._image_spec(draw, ell, r, side, arm % 360)

    add("reference")
    for tag, step in zip(PAIR, (-16, 16)):
        add(tag, r=d + step)
    if a:
        add("wide", b=48.0)
        add("wide_in", r=d-16, b=48.0)
        add("wide_out", r=d+16, b=48.0)
        # Angle increases clockwise from the right in raster coordinates.
        shifted_phi = phi - sx * sy * 24
        add("turn_arm", arm=shifted_phi)
        add("turn_both", b=48.0, arm=shifted_phi)
        angle = math.degrees(2 * math.asin(8 / d))
        add("chord_minus", b=beta-angle)
        add("chord_plus", b=beta+angle)
        add("wide_long", b=48.0, ell=L+16)
        add("wide_short", b=48.0, ell=L-16)
    else:
        for tag, step in zip(PAIR, (-16, 16)):
            b1 = math.degrees(math.asin(dx / (d + step)))
            add("beta_" + tag, b=b1)
            add("joint_" + tag, b=b1, r=d+step)
    add("long", ell=L+16)
    add("short", ell=L-16)
    add("arc", side=-sx)
    add("rotation", arm=phi + 30*g["rot"])
    add("translation", delta=8 if g["offset"][1] <= 0 else -8)
    return specs


def pin_ok(specs):
    for spec in specs.values():
        gap = abs(spec["button"][0]-224)
        if gap < 9:
            return False
        # At >= 11 px, three spare pixels exceed the BOX footprint and subpixel rounding.
        if gap < 11:
            _, masks = ds.render_image(spec)
            disc = np.asarray(masks["button"])
            if (disc[:, :224] if spec["button"][0] > 224 else disc[:, 224:]).any():
                return False
    return True


def sample(panel, cell, quadrant, rep):
    L, m = ds.CELLS[cell]
    sx, sy = SIGNS[quadrant]
    rng = np.random.default_rng([SEEDS[panel], cell, quadrant, rep])

    def choice(vals):
        return vals[int(rng.integers(len(vals)))]

    a = panel == "A"
    g = dict(gid=f"{panel}{cell:02d}_{quadrant}_{rep}", panel=panel, cell=cell, quadrant=quadrant,
             rep=rep, L=L, d=L-m, m=m, sx=sx, sy=sy, rot=choice((-1, 1)),
             dx=None if a else choice(ds.DISAGREE_DX), inner_width=choice(ds.INNER_WIDTHS),
             arm_fill=choice(tuple(ds.ARM_FILLS)), button_fill=choice(tuple(ds.BUTTON_FILLS)),
             background=choice(tuple(ds.BACKGROUNDS)))
    # Only a lower-chord center in the smallest reference cell can approach the midline in A.
    for attempt in range(1, 10001):
        g["offset"] = [int(rng.integers(-8, 9)) if a else -sx*48, int(rng.integers(-8, 9))]
        trial = positions(g, 0)
        if pin_ok(trial):
            break
    else:
        raise ValueError("Pin placement")
    g["pin_draws"] = attempt
    for attempt in range(1, 10001):
        phi = int(rng.integers(360))
        specs = positions(g, phi)
        if all(60.00000001 < s["separation"] < 169.99999999 and ds._inside_canvas(s)
               for s in specs.values()):
            break
    else:
        raise ValueError("Joint angular support " + g["gid"])
    g.update(phi=phi, phi_draws=attempt)
    return g


def validate(g, specs):
    a = g["panel"] == "A"
    require(set(specs) == set(NAMES[g["panel"]][:-2]), "Incomplete factorial")
    ref = specs["reference"]
    for name, s in specs.items():
        p, b = s["pin"], s["button"]
        require(s["L"]-s["d"] == s["m"] and (s["m"] >= 0) == s["reach"], "Margin")
        require(abs(math.dist(p, b)-s["d"]) < 1e-8 and abs(math.dist(p, s["tip"])-s["L"]) < 1e-8, "Radii")
        require((b[1]-p[1])*g["sy"] > 0 and (b[0]-p[0])*g["sx"]*(-1 if name=="arc" else 1)>0, "Ray")
        require(abs(b[0]-224) >= 9 and (name == "arc" or s["half_disagrees"] == (not a)), "Image half")
        require(60 < s["separation"] < 170 and ds._inside_canvas(s), "Angle or canvas")
        if name != "translation":
            require(p == ref["pin"], "Fixed pin")
        else:
            require(math.dist(p, ref["pin"]) == 8 and abs(math.dist(b, ref["button"])-8)<1e-8, "Translation")
        if name not in ("rotation", "turn_arm", "turn_both"):
            require(s["phi"] == g["phi"], "Arm angle")
    for tag, step in zip(PAIR, (-16, 16)):
        at = specs[tag]
        require(at["d"] == g["d"]+step and at["beta"] == ref["beta"], "Fixed ray")
        if a:
            wide, w = specs["wide"], specs["wide_"+tag]
            require(w["d"] == at["d"] and w["beta"] == wide["beta"] == ref["beta"]+24, "Factorial")
            chord = specs["chord_minus" if step < 0 else "chord_plus"]
            require(abs(math.dist(ref["button"], chord["button"])-16) < 1e-8 and chord["d"] == g["d"], "Chord")
            require(abs(specs["turn_both"]["separation"]-ref["separation"])<1e-8, "Co-rotation")
            db = specs["wide"]["separation"]-ref["separation"]
            da = specs["turn_arm"]["separation"]-ref["separation"]
            require(abs(abs(db)-24)<1e-8 and abs(db+da)<1e-8, "Separation sign")
        else:
            u, v = specs["beta_"+tag], specs["joint_"+tag]
            require(u["d"] == ref["d"] and v["d"] == at["d"] and u["beta"] == v["beta"], "B rectangle")
            require(abs(v["button"][0]-ref["button"][0]) < 1e-8 and
                    abs(abs(v["button"][0]-v["pin"][0])-g["dx"]) < 1e-8, "Fixed dx")
    require(all(specs[n]["m"] == g["m"]+v for n, v in (("long",16), ("short",-16), ("arc",0),
                                                        ("rotation",0), ("translation",0))), "Control geometry")


def plan():
    q.source_hashes()
    require(all(file_hash(q.BASE/f) == h for f, h in PINS.items()), "Archived source IDs")
    previous_groups, _ = previous.planned()
    old = ds.load_dataset(previous.OLD, verify_images=False)
    require(old["dataset_id"] == q.DATASET, "Public geometry manifest")
    # Keys use geometry only. Neither official test raster is opened.
    seen = {previous.key(s) for g in old["groups"] + previous_groups for s in g["images"].values()}
    groups = [sample(panel, cell, quadrant, rep) for panel in SEEDS for cell in range(15)
              for quadrant in range(4) for rep in range(REPS)]
    for g in groups:
        specs = positions(g, g["phi"])
        validate(g, specs)
        for s in [*specs.values(), q.transformed(specs["reference"], "mirror")]:
            k = previous.key(s)
            require(k not in seen, "Repeated stimulus " + g["gid"])
            seen.add(k)
    require(len({g["gid"] for g in groups}) == len(groups) == 480, "Group count")
    return groups


def tally(groups):
    rows = []
    for panel in SEEDS:
        for cell in range(15):
            sub = [g for g in groups if g["panel"] == panel and g["cell"] == cell]
            require(Counter(g["quadrant"] for g in sub) == Counter({k: 4 for k in range(4)}), "Stratum size")
            rows.append(dict(panel=panel, cell=cell, n=len(sub),
                             pin_rejections=sum(g["pin_draws"]-1 for g in sub),
                             phi_rejections=sum(g["phi_draws"]-1 for g in sub)))
    return rows
