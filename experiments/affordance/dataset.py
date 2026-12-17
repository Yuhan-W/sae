"""Plan, render, and verify the Q4 affordance stimuli."""

import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, __version__ as PILLOW_VERSION

from experiments.visual_binding.common import atomic_json, digest, file_hash, read_json


SIZE = 448
SS = 4
TOKEN_PX = 28
CENTER = (224.0, 224.0)
BASE_RADIUS = 11
PIN_RADIUS = 2
SLEEVE_LENGTH = 52
SLEEVE_WIDTH = 12
INNER_WIDTHS = (7, 11)
CAP_LENGTH = 4
BUTTON_RADIUS = 8
BUTTON_DOT_RADIUS = 2
RENDERINGS = {
    "S0": dict(button_radius=BUTTON_RADIUS, base_radius=BASE_RADIUS, button_dot_radius=BUTTON_DOT_RADIUS,
               pin_radius=PIN_RADIUS, sleeve_width=SLEEVE_WIDTH, inner_width_delta=0),
    "S1": dict(button_radius=12, base_radius=15, button_dot_radius=4, pin_radius=4,
               sleeve_width=14, inner_width_delta=2),
}
L0_VALUES = (96, 120, 144)
M0_VALUES = (-24, -8, 0, 8, 24)
EDIT = 16
ORDINARY_BEARINGS = (24, 36, 48, 60)
DISAGREE_DX = (20, 24, 28)
ROTATION_DEG = 30
SEPARATION_RANGE = (60, 170)
COLORS = {"base": "#333333", "pin": "#f5f5f5", "cap": "#111111", "button_dot": "#ffffff"}
BUTTON_FILLS = {"vermilion": "#e34234", "purple": "#7b3fa0"}
ARM_FILLS = {"blue_gray": "#6e7f99", "teal": "#2a9d8f"}
BACKGROUNDS = {"ivory": "#fffff0", "light_gray": "#ededed"}
SPLITS = {"train": (20261207, 4), "dev": (20261208, 2), "test_iid": (20261209, 4),
          "test_shift": (20261210, 4)}
DEFAULT_SPLITS = ("train", "dev", "test_iid", "test_shift")
CELLS = [(L0, m0) for L0 in L0_VALUES for m0 in M0_VALUES]
PROMPTS = {
    "preamble": "The arm is shown at maximum extension. It can rotate freely about its pin and "
                "retract. Touching the center dot counts.",
    "reach_pos": {
        "A": "Can the tip reach the center of the button? Answer Yes or No.",
        "B": "Is the button center within reach of the arm? Answer Yes or No.",
    },
    "reach_neg": {
        "A": "Is the button out of reach of the arm? Answer Yes or No.",
        "B": "Is the button center beyond the arm's reach? Answer Yes or No.",
    },
    "position": {
        "A": "On which side of the pin is the button center? Answer Left or Right.",
        "B": "Which side contains the button center relative to the pin? Answer Left or Right.",
    },
}
CANDIDATES = {"reach": ("Yes", "No"), "position": ("Left", "Right")}


def _balanced(levels, count, rng):
    values = [levels[index % len(levels)] for index in range(count)]
    rng.shuffle(values)
    return values


def _nuisance_assignments(split, seed, replicates):
    rng = np.random.default_rng([seed, 999])
    count = len(CELLS) * replicates
    levels = {
        "button_fill": tuple(BUTTON_FILLS), "arm_fill": tuple(ARM_FILLS),
        "background": tuple(BACKGROUNDS), "sy": (-1, 1), "rot_sign": (1, -1),
    }
    columns = [_balanced(values, count, rng) for values in levels.values()]
    assignments = [dict(zip(levels, row)) for row in zip(*columns)]
    ordinary = assignments[::2]
    disagree = assignments[1::2]
    for row, beta in zip(ordinary, _balanced(ORDINARY_BEARINGS, len(ordinary), rng)):
        row["ordinary_bearing"] = beta
    for row, dx in zip(disagree, _balanced(DISAGREE_DX, len(disagree), rng)):
        row["disagree_dx"] = dx
    if replicates == 4:
        for start in range(0, count, replicates):
            rows = assignments[start:start + replicates]
            for first, second in ((0, 2), (1, 3)):
                side = (1, -1)[int(rng.integers(2))]
                rows[first]["sx"], rows[second]["sx"] = side, -side
            width_index = int(rng.integers(2))
            for replicate, row in enumerate(rows):
                row["inner_width"] = INNER_WIDTHS[width_index if replicate in (0, 3) else 1 - width_index]
    else:
        for rows in (ordinary, disagree):
            sides = _balanced((1, -1), len(rows), rng)
            widths = _balanced(INNER_WIDTHS, len(rows), rng)
            for row, side, width in zip(rows, sides, widths):
                row.update(sx=side, inner_width=width)
    if split == "test_shift":
        for row, oy in zip(assignments, _balanced((-24, 24), count, rng)):
            row["oy"] = oy
    if split in ("test_iid", "test_shift"):
        for side in (1, -1):
            rows = [row for row in ordinary if row["sx"] == side]
            for row, sign in zip(rows, _balanced((1, -1), len(rows), rng)):
                row["ox_sign"] = sign
    return assignments


def _offsets(split, nuisance, disagree, rng):
    oy = nuisance["oy"] if split == "test_shift" else int(rng.integers(-8, 9))
    if disagree:
        ox = -nuisance["sx"] * (48 if split == "test_shift" else int(rng.integers(36, 45)))
    elif split in ("test_iid", "test_shift"):
        ox = nuisance["ox_sign"] * (24 if split == "test_shift" else int(rng.integers(4, 9)))
    else:
        ox = int(rng.integers(-8, 9))
    return [ox, oy]


def _direction(phi):
    angle = math.radians(phi)
    return math.cos(angle), math.sin(angle)


def _image_spec(group, length, distance, side, phi):
    dx = group.get("disagree_dx")
    beta = group["ordinary_bearing"] if dx is None else math.degrees(math.asin(dx / distance))
    angle = math.radians(beta)
    px, py = pin = [center + offset for center, offset in zip(CENTER, group["offset"])]
    bx, by = button = [px + distance * side * math.sin(angle),
                       py + distance * group["sy"] * math.cos(angle)]
    theta_b = math.degrees(math.atan2(by - py, bx - px))
    ux, uy = _direction(phi)
    margin = length - distance
    reach = margin >= 0
    relative_side = "Right" if bx > px else "Left"
    image_half = "Right" if bx >= CENTER[0] else "Left"
    return {
        "L": length, "d": distance, "m": margin, "reach": reach,
        "reach_answer_pos": "Yes" if reach else "No", "reach_answer_neg": "No" if reach else "Yes",
        "pin": pin, "button": button, "tip": [px + length * ux, py + length * uy],
        "beta": beta, "theta_b": theta_b, "phi": phi, "separation": abs((phi - theta_b + 180) % 360 - 180),
        "sx": side, "sy": group["sy"], "relative_side": relative_side, "image_half": image_half,
        "half_disagrees": relative_side != image_half, "offset": group["offset"],
        "inner_width": group["inner_width"], "button_fill": group["button_fill"],
        "arm_fill": group["arm_fill"], "background": group["background"],
    }


def _rectangle(pin, direction, start, end, width):
    px, py = pin
    ux, uy = direction
    return [(px + distance * ux - side * width / 2 * uy,
             py + distance * uy + side * width / 2 * ux)
            for distance, side in ((start, 1), (end, 1), (end, -1), (start, -1))]


def _arm_polygons(spec, params=None):
    params = RENDERINGS["S0"] if params is None else params
    pin, direction = spec["pin"], _direction(spec["phi"])
    length, width = spec["L"], spec["inner_width"] + params["inner_width_delta"]
    return [
        _rectangle(pin, direction, SLEEVE_LENGTH, length - CAP_LENGTH, width),
        _rectangle(pin, direction, length - CAP_LENGTH, length, width),
        _rectangle(pin, direction, 0, SLEEVE_LENGTH, params["sleeve_width"]),
    ]


def _disc_bounds(center, radius):
    x, y = center
    return (x - radius, y - radius), (x + radius, y + radius)


def _inside_canvas(spec, params=None):
    params = RENDERINGS["S0"] if params is None else params
    points = [point for polygon in _arm_polygons(spec, params) for point in polygon]
    points.extend(_disc_bounds(spec["pin"], params["base_radius"]))
    points.extend(_disc_bounds(spec["button"], params["button_radius"]))
    return all(2 <= coordinate < SIZE - 2 for point in points for coordinate in point)


def _pair_tables(images):
    reference = images["reference"]
    edits = {}
    for family, names in (("radial", ("radial_in", "radial_out")), ("arm", ("arm_long", "arm_short")),
                          ("control", ("arc", "rotation"))):
        for name in names:
            edits[name] = {"family": family, "delta_m": images[name]["m"] - reference["m"],
                           "crosses_zero": images[name]["reach"] != reference["reach"]}

    hybrids = {}
    for direction in ("long", "short"):
        donor = f"arm_{direction}"
        inward, outward = (f"hybrid_{direction}_{move}" for move in ("in", "out"))
        qualifies = images[inward]["reach"] != images[outward]["reach"]
        for name, receiver in ((inward, "radial_in"), (outward, "radial_out")):
            hybrids[name] = {
                "donor": donor, "receiver": receiver, "L_D": images[donor]["L"], "d_R": images[receiver]["d"],
                "hybrid_reach": images[name]["reach"], "donor_reach": images[donor]["reach"],
                "receiver_reach": images[receiver]["reach"], "qualifying_donor": qualifies,
            }
    return edits, hybrids


def plan_groups(split):
    """Return the deterministic geometry and pair tables for a split."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    seed, replicates = SPLITS[split]
    assignments = _nuisance_assignments(split, seed, replicates)
    groups = []
    for cell, (L0, m0) in enumerate(CELLS):
        d0 = L0 - m0
        for replicate in range(replicates):
            rng = np.random.default_rng([seed, cell, replicate])
            nuisance = assignments[cell * replicates + replicate]
            disagree = replicate % 2 == 1
            group_id = f"{split}_c{cell:02d}_r{replicate}"
            group = dict(nuisance, group_id=group_id, split=split, cell=cell, replicate=replicate,
                         L0=L0, m0=m0, d0=d0, disagree=disagree, offset=_offsets(split, nuisance, disagree, rng))
            sx = group["sx"]
            for _ in range(10_000):
                phi = int(rng.integers(360))
                variants = {
                    "reference": (L0, d0, sx, phi),
                    "radial_in": (L0, d0 - EDIT, sx, phi),
                    "radial_out": (L0, d0 + EDIT, sx, phi),
                    "arm_long": (L0 + EDIT, d0, sx, phi),
                    "arm_short": (L0 - EDIT, d0, sx, phi),
                    "arc": (L0, d0, -sx, phi),
                    "rotation": (L0, d0, sx, (phi + group["rot_sign"] * ROTATION_DEG) % 360),
                    "hybrid_long_in": (L0 + EDIT, d0 - EDIT, sx, phi),
                    "hybrid_long_out": (L0 + EDIT, d0 + EDIT, sx, phi),
                    "hybrid_short_in": (L0 - EDIT, d0 - EDIT, sx, phi),
                    "hybrid_short_out": (L0 - EDIT, d0 + EDIT, sx, phi),
                }
                images = {name: _image_spec(group, *values) for name, values in variants.items()}
                if all(SEPARATION_RANGE[0] <= spec["separation"] <= SEPARATION_RANGE[1]
                       and _inside_canvas(spec) for spec in images.values()):
                    break
            else:
                raise RuntimeError(f"No valid arm angle found for {group_id} after 10,000 draws.")
            edits, hybrids = _pair_tables(images)
            group.update(beta0=images["reference"]["beta"], phi=phi, images=images, edits=edits, hybrids=hybrids)
            groups.append(group)
    return groups


def render_image(spec, params=None):
    """Render one scene and its three object coverage masks."""
    params = RENDERINGS["S0"] if params is None else params
    image = Image.new("RGB", (SS * SIZE, SS * SIZE), BACKGROUNDS[spec["background"]])
    masks = {name: Image.new("L", image.size) for name in ("arm", "button", "base")}
    draw = ImageDraw.Draw(image)
    mask_draws = {name: ImageDraw.Draw(mask) for name, mask in masks.items()}
    arm_fill = ARM_FILLS[spec["arm_fill"]]
    for polygon, fill in zip(_arm_polygons(spec, params), (arm_fill, COLORS["cap"], arm_fill)):
        points = [(x * SS, y * SS) for x, y in polygon]
        draw.polygon(points, fill=fill)
        mask_draws["arm"].polygon(points, fill=255)
    discs = (
        ("base", spec["pin"], params["base_radius"], COLORS["base"]),
        (None, spec["pin"], params["pin_radius"], COLORS["pin"]),
        ("button", spec["button"], params["button_radius"], BUTTON_FILLS[spec["button_fill"]]),
        (None, spec["button"], params["button_dot_radius"], COLORS["button_dot"]),
    )
    for name, center, radius, fill in discs:
        bounds = [(x * SS, y * SS) for x, y in _disc_bounds(center, radius)]
        draw.ellipse(bounds, fill=fill)
        if name is not None:
            mask_draws[name].ellipse(bounds, fill=255)
    size = (SIZE, SIZE)
    coverage = {
        name: mask.resize(size, Image.Resampling.BOX) for name, mask in masks.items()
    }
    if params == RENDERINGS["S1"]:
        coverage["arm"].paste(0, (0, 0, SIZE, SIZE), coverage["base"].point(lambda x: 255 if x else 0))
    return image.resize(size, Image.Resampling.BOX), coverage


def _check_image(group, name, spec, masks, image_id, params=None):
    if params is not None and not _inside_canvas(spec, params):
        raise RuntimeError(f"Object reaches the canvas border for {image_id}.")
    if params == RENDERINGS["S1"] and ((masks["arm"] > 0) & (masks["base"] > 0)).any():
        raise RuntimeError(f"Visible arm overlaps the base for {image_id}.")
    if (abs(math.dist(spec["pin"], spec["button"]) - spec["d"]) > 1e-6
            or not SEPARATION_RANGE[0] <= spec["separation"] <= SEPARATION_RANGE[1]):
        raise RuntimeError(f"Invalid geometry for {image_id}.")
    for mask in masks.values():
        if mask[:2].any() or mask[-2:].any() or mask[:, :2].any() or mask[:, -2:].any():
            raise RuntimeError(f"Object reaches the canvas border for {image_id}.")
    if ((masks["button"] > 0) & ((masks["arm"] > 0) | (masks["base"] > 0))).any():
        raise RuntimeError(f"Button overlaps the arm or base for {image_id}.")
    if name == "arc":
        if spec["relative_side"] == group["images"]["reference"]["relative_side"]:
            raise RuntimeError(f"Arc did not flip the relative side for {image_id}.")
    elif group["disagree"] and not spec["half_disagrees"]:
        raise RuntimeError(f"Relative side and image half agree for {image_id}.")


def _changed_cells(pixels):
    cells = SIZE // TOKEN_PX
    return int(pixels.reshape(cells, TOKEN_PX, cells, TOKEN_PX).any(axis=(1, 3)).sum())


def _check_edit(edit, spec, image, masks, reference, image_id):
    reference_image, reference_masks = reference
    changed = (image != reference_image).any(axis=2)
    edited_object = "arm" if edit["family"] == "arm" else "button"
    before, after = reference_masks[edited_object], masks[edited_object]
    padded = np.pad((before > 0) | (after > 0), 1)
    allowed = np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).any(axis=(-2, -1))
    cell_count = _changed_cells(changed)
    if not cell_count or (changed & ~allowed).any():
        raise RuntimeError(f"Unexpected changed pixels for {image_id}.")
    if edited_object == "arm" and not _changed_cells(before != after):
        raise RuntimeError(f"Arm coverage did not change for {image_id}.")
    angle = spec["phi"] if edited_object == "arm" else spec["theta_b"]
    edit.update(changed_pixels=int(changed.sum()), changed_cells=cell_count, edited_object=edited_object,
                angle_bin=int((angle % 360) // 15))


def _balance_counts(groups):
    fields = ("button_fill", "arm_fill", "background", "sy", "rot_sign", "ordinary_bearing",
              "disagree_dx", "sx", "inner_width", "ox_sign")
    strata = {"all": groups, "ordinary": [group for group in groups if not group["disagree"]],
              "disagree": [group for group in groups if group["disagree"]]}
    counts = {}
    for stratum, rows in strata.items():
        counts[stratum] = {field: dict(Counter(str(row[field]) for row in rows if field in row))
                           for field in fields if any(field in row for row in rows)}
        for index, field in enumerate(("ox", "oy")):
            counts[stratum][field] = dict(Counter(str(row["offset"][index]) for row in rows))
        truths = {family: Counter(Yes=0, No=0) for family in ("reference", "radial", "arm", "control", "hybrid")}
        for group in rows:
            for name, spec in group["images"].items():
                family = group["edits"].get(name, {}).get("family", "reference" if name == "reference" else "hybrid")
                truths[family][spec["reach_answer_pos"]] += 1
        counts[stratum]["reach_by_family"] = {family: dict(truth) for family, truth in truths.items()}
    if "ox_sign" in counts["ordinary"]:
        counts["ordinary"]["sign_by_side"] = {
            str(side): {str(sign): sum(row["sx"] == side and row["ox_sign"] == sign for row in strata["ordinary"])
                        for sign in (1, -1)}
            for side in (1, -1)
        }
    return counts


def _render_summary(groups):
    summary = {}
    for family in ("radial", "arm"):
        edits = [edit for group in groups for edit in group["edits"].values() if edit["family"] == family]
        summary[family] = {}
        for field in ("changed_pixels", "changed_cells"):
            values = [edit[field] for edit in edits]
            summary[family][field] = {"min": min(values), "median": median(values)}
    return summary


def _write_contact_sheet(output, groups_by_split):
    thumbnail = 112
    sheet = Image.new("RGB", (6 * thumbnail, len(groups_by_split) * thumbnail))
    for row, groups in enumerate(groups_by_split.values()):
        for column, group in enumerate(groups[:6]):
            with Image.open(output / group["images"]["reference"]["image"]) as image:
                sheet.paste(image.resize((thumbnail, thumbnail), Image.Resampling.BOX),
                            (column * thumbnail, row * thumbnail))
    sheet.save(output / "contact_sheet.png")


def generate(output, splits=DEFAULT_SPLITS):
    """Render the requested splits and write their hashed manifest."""
    splits = list(splits)
    if not splits or any(split not in SPLITS for split in splits) or len(splits) != len(set(splits)):
        raise ValueError("splits must contain known split names without duplicates.")
    output = Path(output)
    config = json.loads(json.dumps({
        "schema": 1, "size": SIZE, "ss": SS, "token_px": TOKEN_PX, "center": CENTER,
        "base_radius": BASE_RADIUS, "pin_radius": PIN_RADIUS, "sleeve_length": SLEEVE_LENGTH,
        "sleeve_width": SLEEVE_WIDTH, "inner_widths": INNER_WIDTHS, "cap_length": CAP_LENGTH,
        "button_radius": BUTTON_RADIUS, "button_dot_radius": BUTTON_DOT_RADIUS,
        "l0_values": L0_VALUES, "m0_values": M0_VALUES, "edit": EDIT, "cells": CELLS,
        "ordinary_bearings": ORDINARY_BEARINGS, "disagree_dx": DISAGREE_DX,
        "rotation_deg": ROTATION_DEG, "separation_range": SEPARATION_RANGE, "colors": COLORS,
        "button_fills": BUTTON_FILLS, "arm_fills": ARM_FILLS, "backgrounds": BACKGROUNDS,
        "splits": splits, "split_specs": SPLITS, "default_splits": DEFAULT_SPLITS,
        "prompts": PROMPTS, "candidates": CANDIDATES, "generator_sha256": file_hash(__file__),
        "numpy_version": np.__version__, "pillow_version": PILLOW_VERSION,
    }))
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        existing = load_dataset(output)
        if existing["config"] != config:
            raise ValueError("Existing dataset has a different configuration.")
        return existing

    groups_by_split = {split: plan_groups(split) for split in splits}
    return _render_dataset(output, config, groups_by_split)


def _render_dataset(output, config, groups_by_split, params=None, originals=None):
    (output / "masks").mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    image_hashes = set()
    for groups in groups_by_split.values():
        for group in groups:
            qualifying = {pair["donor"] for pair in group["hybrids"].values() if pair["qualifying_donor"]}
            if len(qualifying) != 1:
                raise RuntimeError(f"Expected one qualifying donor for {group['group_id']}.")
            for name in ("reference", *(key for key in group["images"] if key != "reference")):
                spec = group["images"][name]
                image_id = f"{group['group_id']}_{name}"
                image, masks = render_image(spec, params)
                rgb = np.asarray(image)
                coverage = {obj: np.asarray(mask) for obj, mask in masks.items()}
                _check_image(group, name, spec, coverage, image_id, params)
                if name == "reference":
                    reference = rgb, coverage
                elif name in group["edits"] and group["edits"][name]["delta_m"]:
                    _check_edit(group["edits"][name], spec, rgb, coverage, reference, image_id)
                spec["image"] = f"images/{image_id}.png"
                image.save(output / spec["image"])
                spec["image_sha256"] = file_hash(output / spec["image"])
                if spec["image_sha256"] in image_hashes:
                    raise RuntimeError(f"Duplicate image for {image_id}.")
                image_hashes.add(spec["image_sha256"])
                spec["masks"] = {}
                for obj, mask in masks.items():
                    relative_path = f"masks/{image_id}_{obj}.png"
                    mask.save(output / relative_path)
                    spec["masks"][obj] = {"path": relative_path, "sha256": file_hash(output / relative_path)}

    manifest = {
        "config": config, "groups": [group for groups in groups_by_split.values() for group in groups],
        "balance_counts": {split: _balance_counts(groups) for split, groups in groups_by_split.items()},
        "render_checks": {split: _render_summary(groups) for split, groups in groups_by_split.items()},
    }
    if originals is not None:
        for group in manifest["groups"]:
            original = originals[group["group_id"]]
            if len(group["images"]) != 11 or _frozen_group(original) != _frozen_group(group):
                raise RuntimeError(f"Frozen spec or pair table mismatch for {group['group_id']}.")
        manifest["split_hashes"] = {split: digest(groups) for split, groups in groups_by_split.items()}
    manifest["dataset_id"] = digest(manifest)
    _write_contact_sheet(output, groups_by_split)
    atomic_json(output / "manifest.json", manifest)
    return manifest


def _frozen_group(group):
    frozen = deepcopy(group)
    for spec in frozen["images"].values():
        for key in ("image", "image_sha256", "masks"):
            spec.pop(key)
    for table in ("edits", "hybrids"):
        for pair in frozen[table].values():
            for key in ("changed_pixels", "changed_cells"):
                pair.pop(key, None)
    return frozen


def derive_rendering(source, output, rendering, splits):
    """Render selected frozen groups and publish their manifest after validation."""
    manifest = load_dataset(source, verify_images=False)
    source_config = manifest["config"]
    v1_drawing = {key: value for key, value in RENDERINGS["S0"].items() if key != "inner_width_delta"}
    v1_drawing["inner_widths"] = list(INNER_WIDTHS)
    if "rendering" in source_config or any(source_config.get(key) != value for key, value in v1_drawing.items()):
        raise ValueError("derive_rendering requires the frozen v1 source")
    splits = list(splits)
    if not splits or len(set(splits)) != len(splits) or set(splits) - set(manifest["config"]["splits"]):
        raise ValueError("Expected unique split names present in the source dataset.")
    if rendering != "S1":
        raise ValueError("Only S1 is a derived rendering.")
    params = RENDERINGS[rendering]
    identity = dict(source_dataset_id=manifest["dataset_id"], rendering=rendering,
                    rendering_params=params, visible_masks=True)
    config = dict(manifest["config"], **identity)
    config.update({key: value for key, value in params.items() if key != "inner_width_delta"})
    config.update(inner_widths=[width + params["inner_width_delta"] for width in config["inner_widths"]],
                  splits=splits, renderer_sha256=file_hash(__file__), variant_id=digest(identity))
    output = Path(output)
    if (output / "manifest.json").exists():
        existing = load_dataset(output, verify_images=False)
        if existing["config"] != config:
            raise ValueError("Existing dataset configuration differs from requested derivation.")
        return load_dataset(output)
    originals = {g["group_id"]: g for g in manifest["groups"] if g["split"] in splits}
    groups = {s: [deepcopy(g) for g in originals.values() if g["split"] == s] for s in splits}
    return _render_dataset(output, config, groups, params, originals)


def load_dataset(path, verify_images=True):
    """Load a manifest and verify its digest and optionally its image and mask hashes."""
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    payload = {key: value for key, value in manifest.items() if key != "dataset_id"}
    if digest(payload) != manifest.get("dataset_id"):
        raise ValueError("Dataset manifest hash mismatch: manifest.json")
    if verify_images:
        for group in manifest["groups"]:
            for spec in group["images"].values():
                files = [(spec["image"], spec["image_sha256"])]
                files.extend((mask["path"], mask["sha256"]) for mask in spec["masks"].values())
                for relative_path, expected_hash in files:
                    try:
                        actual_hash = file_hash(path / relative_path)
                    except FileNotFoundError as error:
                        raise ValueError(f"Dataset file missing: {relative_path}") from error
                    if actual_hash != expected_hash:
                        raise ValueError(f"Dataset file hash mismatch: {relative_path}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--derive-from", type=Path)
    parser.add_argument("--rendering", choices=["S1"])
    parser.add_argument("--splits", default=",".join(DEFAULT_SPLITS), help="Comma-separated split names.")
    args = parser.parse_args()
    splits = [split.strip() for split in args.splits.split(",")]
    if bool(args.derive_from) != bool(args.rendering):
        parser.error("--derive-from and --rendering must be supplied together")
    manifest = (derive_rendering(args.derive_from, args.output, args.rendering, splits)
                if args.derive_from else generate(args.output, splits))
    print(manifest["dataset_id"])


if __name__ == "__main__":
    main()
