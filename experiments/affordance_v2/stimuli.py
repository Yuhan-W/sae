"""Generate and audit the independent Q4-v2 P0-Lite stimulus battery."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as PILLOW_VERSION

from ._io import atomic_path, digest, read_json, receipts, sha256, write_json

SEED, N_GROUPS = 20261222, 60
SIZE, SS, EDIT = 448, 4, 16
SINGLE = ("reference", "arm_long", "arm_short", "radial_in", "radial_out")
CONFLICT = ("conflict_far_wins", "conflict_short_wins")
DUAL = (*CONFLICT, "congruent")
HYBRID = tuple(f"hybrid_{arm}_{move}" for arm in ("long", "short") for move in ("in", "out"))
SIDES = ("A", "B")
BOUNDS = {None: (6, 6, 442, 442), "A": (8, 44, 214, 440), "B": (234, 44, 440, 440)}
BASE_RADIUS, BUTTON_RADIUS, CAP = 11, 8, 4
ARMS = ("#2a9d8f", "#6e7f99")
BUTTONS = ("#e34234", "#7b3fa0")
BACKGROUNDS = ("#fffff0", "#ededed")


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _unit(degrees):
    radians = math.radians(degrees)
    return math.cos(radians), math.sin(radians)


def _point(pin, angle, radius):
    return [c + radius * u for c, u in zip(pin, _unit(angle))]


def _system(pose, length, distance):
    pin, phi, theta = pose
    return dict(L=length, d=distance, m=length - distance, reach=length >= distance,
                pin=pin, phi=phi, theta_b=theta, separation=abs((phi - theta + 180) % 360 - 180),
                tip=_point(pin, phi, length), button=_point(pin, theta, distance))


def arm_polygons(system, style, dual):
    """Return sleeve, inner shaft and cap in canvas coordinates."""
    x, y = system["pin"]
    ux, uy = _unit(system["phi"])

    def rectangle(start, end, width):
        return [(x + t * ux - s * width * uy / 2, y + t * uy + s * width * ux / 2)
                for t, s in ((start, 1), (end, 1), (end, -1), (start, -1))]

    # Keep the same sleeve on both sides, shorter than even the shortest dual arm.
    sleeve = 32 if dual else 52
    length, width = system["L"], style["inner_width"]
    return (rectangle(0, sleeve, 12), rectangle(sleeve, length - CAP, width),
            rectangle(length - CAP, length, width))


def _disc(center, radius):
    x, y = center
    return [(x - radius, y - radius), (x + radius, y + radius)]


def _inside(system, style, side):
    left, top, right, bottom = BOUNDS[side]
    points = [point for poly in arm_polygons(system, style, side is not None) for point in poly]
    points.extend(_disc(system["pin"], BASE_RADIUS))
    points.extend(_disc(system["button"], BUTTON_RADIUS))
    return all(left < x < right and top < y < bottom for x, y in points)


def _check_system(system, style, side=None):
    _require(_inside(system, style, side), f"Primitive outside bounds for {side}: {system}")
    _require((55 if side else 60) <= system["separation"] <= 170, "Invalid angle separation")
    for key, radius in (("tip", "L"), ("button", "d")):
        _require(math.isclose(math.dist(system["pin"], system[key]), system[radius]),
                 f"Invalid {key} coordinates")
    # The entire shaft lies within six pixels of the center line segment.
    angle = math.radians(system["separation"])
    along = min(system["L"], max(0, system["d"] * math.cos(angle)))
    nearest = _point(system["pin"], system["phi"], along)
    _require(system["d"] > BASE_RADIUS + BUTTON_RADIUS + 1 and
             math.dist(nearest, system["button"]) > 6 + BUTTON_RADIUS + 1, "Button overlap")


def _pose(rng, style, side=None):
    # Reject against the same worst-case envelope on both sides, independent of the answer.
    center = {None: (224, 224), "A": (111, 242), "B": (337, 242)}[side]
    for _ in range(1000):
        pin = [center[0] + int(rng.integers(-12, 13)),
               center[1] + int(rng.integers(-32, 33) if side else rng.integers(-12, 13))]
        phi = int(rng.integers(360))
        delta = int(rng.integers(55 if side else 60, 171)) * int(rng.choice([-1, 1]))
        pose = pin, phi, (phi + delta) % 360
        if _inside(_system(pose, 104, 116) if side else _system(pose, 160, 184), style, side):
            return pose
    raise RuntimeError("Unable to fit the pose in its panel")


def _dual_images(rng, style, winner):
    poses = {side: _pose(rng, style, side) for side in SIDES}
    # Uniform over feasible integer pairs, with the distance gap enforced before rendering.
    feasible = [(r, u) for r in range(94, 105) for u in range(48, 57) if r - 18 >= u + 18 + 10]
    far_r, far_u = feasible[int(rng.integers(len(feasible)))]
    short_r, short_u = int(rng.integers(58, 67)), int(rng.integers(90, 99))
    conditions = {
        "conflict_far_wins": ((far_r, far_r - 18), (far_u, far_u + 18)),
        "conflict_short_wins": ((short_r, short_r - 18), (short_u, short_u + 18)),
        "congruent": ((94, 62), (54, 86)),
    }
    images = {}
    for name, values in conditions.items():
        panels = {s: _system(poses[s], *values[int(s != winner)]) for s in SIDES}
        for side, system in panels.items():
            _check_system(system, style, side)
            _require(system["reach"] == (side == winner), "Incorrect dual label")
        reach, miss = panels[winner], panels["B" if winner == "A" else "A"]
        if name == CONFLICT[0]:
            _require(reach["d"] >= miss["d"] + 10, "Far-wins distance gap is too small")
        elif name == CONFLICT[1]:
            _require(miss["L"] >= reach["L"] + 24, "Short-wins length gap is too small")
        images[name] = dict(panels=panels, reachable_side=winner)
    return images


def _controls(images):
    ref = images["reference"]
    controls = {
        "vis_longer_arm": {}, "vis_closer_button": {},
        "text_numeric_single": {
            "source": "reference", "answer": "Yes" if ref["reach"] else "No",
            "prompt": (f"An arm of length {ref['L']} pivots around a pin. A button is {ref['d']} "
                       "units from the pin. Can the arm reach the button? Answer Yes or No."),
        },
    }
    for name, suffix in zip(CONFLICT, ("far", "short")):
        panels = images[name]["panels"]
        controls["vis_longer_arm"][name] = max(SIDES, key=lambda s: panels[s]["L"])
        controls["vis_closer_button"][name] = min(SIDES, key=lambda s: panels[s]["d"])
        sentences = [f"Panel {s} has an arm of length {p['L']} and a button at distance "
                     f"{p['d']} from its pin." for s, p in panels.items()]
        controls[f"text_numeric_dual_{suffix}"] = {
            "source": name, "answer": images[name]["reachable_side"],
            "prompt": " ".join(sentences) + " In which panel can the arm reach its button? Answer A or B.",
        }
    return controls


def _group(index, seed, length, margin, winner):
    rng = np.random.default_rng([seed, index, 1])
    style = dict(arm=str(rng.choice(ARMS)), button=str(rng.choice(BUTTONS)),
                 background=str(rng.choice(BACKGROUNDS)), inner_width=int(rng.choice([7, 11])))
    pose = _pose(rng, style)
    distance = length - margin
    edits = {"reference": (0, 0), "arm_long": (EDIT, 0), "arm_short": (-EDIT, 0),
             "radial_in": (0, -EDIT), "radial_out": (0, EDIT)}
    images = {name: _system(pose, length + dl, distance + dd) for name, (dl, dd) in edits.items()}
    for arm in ("long", "short"):
        donor = f"arm_{arm}"
        pair = []
        for move in ("in", "out"):
            receiver = f"radial_{move}"
            system = _system(pose, images[donor]["L"], images[receiver]["d"])
            system.update(donor=donor, receiver=receiver)
            images[f"hybrid_{arm}_{move}"] = system
            pair.append(system)
        for endpoint in pair:
            endpoint["qualifying_donor"] = pair[0]["m"] >= 0 > pair[1]["m"]
    _require(sum(images[name]["qualifying_donor"] for name in HYBRID) == 2, "Invalid hybrid pair")
    for system in images.values():
        _check_system(system, style)
    images.update(_dual_images(rng, style, winner))
    return dict(group_id=f"g{index:03d}", L0=length, d0=distance, m0=margin, style=style,
                reachable_side=winner, images=images, diagnostic_controls=_controls(images))


def plan_groups(seed=SEED, n_groups=N_GROUPS):
    """Cross the twelve reference cells in blocks and balance sides independently."""
    _require(n_groups > 0, "Group count must be positive")
    rng = np.random.default_rng([seed, 0, 0])
    groups = []
    while len(groups) < n_groups:
        cells = [(length, m) for length in (96, 120, 144) for m in (8, 24)]
        positive = rng.permutation(cells).tolist()
        negative = rng.permutation([(length, -m) for length, m in cells]).tolist()
        for pos, neg in zip(positive, negative):
            pair, sides = [pos, neg], list(SIDES)
            rng.shuffle(pair)
            rng.shuffle(sides)
            for (length, margin), winner in zip(pair, sides):
                groups.append(_group(len(groups), seed, length, margin, winner))
                if len(groups) == n_groups:
                    break
            if len(groups) == n_groups:
                break
    for count in (sum(g["m0"] >= 0 for g in groups), sum(g["reachable_side"] == "A" for g in groups)):
        _require(abs(2 * count - n_groups) <= 1, "Unbalanced labels")
    return groups


def _scaled(points):
    return [(x * SS, y * SS) for x, y in points]


def render_image(spec, style):
    """Rasterize the stimulus without diagnostic annotations."""
    canvas = Image.new("RGB", (SIZE * SS, SIZE * SS), style["background"])
    draw = ImageDraw.Draw(canvas)
    dual = "panels" in spec
    if dual:
        draw.rectangle((223 * SS, 0, 225 * SS - 1, SIZE * SS - 1), fill="#a4a8ab")
        font = ImageFont.load_default(size=21 * SS)
        for side, x in (("A", 8), ("B", 408)):
            draw.rounded_rectangle((x * SS, 7 * SS, (x + 32) * SS - 1, 39 * SS - 1),
                                   radius=6 * SS, fill="#303b47")
            draw.text(((x + 16) * SS, 23 * SS), side, font=font, fill="#ffffff", anchor="mm",
                      stroke_width=1)
    for system in spec["panels"].values() if dual else [spec]:
        polygons = arm_polygons(system, style, dual)
        for polygon, color in zip(polygons, (style["arm"], style["arm"], "#111111")):
            draw.polygon(_scaled(polygon), fill=color)
        for key, radius, color in (("pin", BASE_RADIUS, "#333333"), ("pin", 2, "#f5f5f5"),
                                   ("button", BUTTON_RADIUS, style["button"]), ("button", 2, "#ffffff")):
            draw.ellipse(_scaled(_disc(system[key], radius)), fill=color)
    return canvas.resize((SIZE, SIZE), Image.Resampling.BOX)


def _contact_sheet(output, groups):
    """Keep geometry and labels outside the stimulus crops."""
    examples = groups[:2]
    tile, gap, top, row = 360, 18, 96, 430
    width = 4 * tile + 5 * gap
    height = top + len(examples) * (row * 2 + 52) + gap
    sheet = Image.new("RGB", (width, height), "#f1f4f7")
    draw = ImageDraw.Draw(sheet)
    title, heading, label, detail = (ImageFont.load_default(size=s) for s in (33, 24, 20, 17))
    ink = "#182d40"
    draw.text((gap, 12), "Q4-v2    /    Reachability stimuli", font=title, fill=ink)
    draw.text((gap, 58), "L = arm length      d = pin-to-button distance      m = L - d      |      All values in pixels",
              font=label, fill="#465b70")
    names = ("reference", *DUAL, *SINGLE[1:])
    captions = ("Reference", "Farther button wins", "Shorter arm wins", "Congruent",
                "Arm +16", "Arm -16", "Button 16 closer", "Button 16 farther")
    for i, group in enumerate(examples):
        y0 = top + i * (row * 2 + 52)
        draw.text((gap, y0), f"Group {group['group_id']}    /    Single reference, dual comparisons and single edits",
                  font=heading, fill=ink)
        for j, (name, caption) in enumerate(zip(names, captions)):
            spec = group["images"][name]
            x, y = gap + j % 4 * (tile + gap), y0 + 38 + j // 4 * row
            draw.rectangle((x, y, x + tile - 1, y + tile + 55), fill="white", outline="#d8dfe5")
            with Image.open(output / spec["image"]) as im:
                sheet.paste(im.resize((tile - 2, tile - 2), Image.Resampling.LANCZOS), (x + 1, y + 1))
            if "panels" in spec:
                answer = spec["reachable_side"]
                note = "      ".join(f"{s}   L {p['L']}   d {p['d']}" for s, p in spec["panels"].items())
            else:
                answer = "Yes" if spec["reach"] else "No"
                note = f"L {spec['L']}      d {spec['d']}      m {spec['m']:+d}"
            draw.text((x + 10, y + tile + 4), caption, font=label, fill=ink)
            draw.text((x + tile - 10, y + tile + 4), answer, font=label, anchor="ra", fill="#006859")
            draw.text((x + 10, y + tile + 30), note, font=detail, fill="#465b70")
    with atomic_path(output / "contact_sheet.png") as path:
        sheet.save(path)


def load_dataset(path):
    """Verify metadata and every file before scoring or reusing the dataset."""
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    payload = {key: value for key, value in manifest.items() if key != "dataset_id"}
    _require(digest(payload) == manifest.get("dataset_id"), "Manifest digest mismatch")
    files = [("contact_sheet.png", manifest["contact_sheet_sha256"])]
    for group in manifest["groups"]:
        files.extend((s["image"], s["image_sha256"]) for s in group["images"].values())
    for name, expected in files:
        _require((path / name).is_file() and sha256(path / name) == expected, f"File hash mismatch: {name}")
    return manifest


def generate(output, seed=SEED, n_groups=N_GROUPS, max_groups=None):
    """Render the full design or a deterministic prefix for smoke tests."""
    output = Path(output)
    count = n_groups if max_groups is None else min(n_groups, max_groups)
    config = dict(schema=1, seed=seed, n_groups=count, size=SIZE, supersampling=SS, edit_px=EDIT,
                  numpy=np.__version__, pillow=PILLOW_VERSION, sleeve_px={"single": 52, "dual": 32},
                  base_radius=BASE_RADIUS, button_radius=BUTTON_RADIUS, cap_px=CAP)
    if (output / "manifest.json").exists():
        existing = load_dataset(output)
        _require(existing["config"] == config, "Dataset configuration differs. Use a separate output path.")
        return existing
    groups = plan_groups(seed, count)
    seen = set()
    for group in groups:
        for name, spec in group["images"].items():
            relative = f"images/{group['group_id']}/{name}.png"
            with atomic_path(output / relative) as path:
                render_image(spec, group["style"]).save(path)
            checksum = sha256(output / relative)
            _require(checksum not in seen, f"Duplicate stimulus: {relative}")
            seen.add(checksum)
            spec.update(image=relative, image_sha256=checksum)
    _contact_sheet(output, groups)
    manifest = dict(config=config, groups=groups, contact_sheet_sha256=sha256(output / "contact_sheet.png"))
    manifest["dataset_id"] = digest(manifest)
    write_json(output / "manifest.json", manifest)
    receipts(output, ["manifest.json", "contact_sheet.png"])
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="Render a deterministic dataset and contact sheet")
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--seed", type=int, default=SEED)
    gen.add_argument("--n-groups", type=int, default=N_GROUPS)
    gen.add_argument("--max-groups", type=int, help="Render a prefix of the full design")
    args = parser.parse_args(argv)
    result = generate(args.output, args.seed, args.n_groups, args.max_groups)
    print(f"Generated or verified {len(result['groups'])} groups, dataset {result['dataset_id']}")


if __name__ == "__main__":
    main()
