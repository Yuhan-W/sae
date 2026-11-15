"""Deterministic paired scenes with group and composition holdouts."""
from __future__ import annotations
import argparse
from collections import Counter
import math
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .common import atomic_json, digest, file_hash, read_json

SHAPES = ("circle", "square", "triangle", "pentagon", "hexagon", "star")
COLORS = {"red": "#d73027", "blue": "#3267c8", "green": "#24934c",
          "yellow": "#e8bb20", "purple": "#9449b2", "orange": "#ed8427"}
SIDES = ("left", "right")
VARIANTS = ("base", "position_swap", "target_recolor", "repeated_color",
            "nonrepeated_recolor", "color_binding_swap")
HELDOUT = (("red", "triangle"), ("blue", "pentagon"))
FAMILIES = ("position_shape", "position_color", "shape_position", "shape_color")


def variants(shapes, colors, edited_side):
    base = [{"shape": s, "color": c} for s, c in zip(shapes, colors[:2])]
    result = {"base": base, "position_swap": list(reversed(base)),
              "color_binding_swap": [{"shape": shapes[i], "color": colors[1-i]} for i in range(2)]}
    for name in ("target_recolor", "repeated_color", "nonrepeated_recolor"):
        result[name] = [dict(obj) for obj in base]
    result["target_recolor"][edited_side]["color"] = colors[2]
    result["repeated_color"][1-edited_side]["color"] = colors[edited_side]
    result["nonrepeated_recolor"][1-edited_side]["color"] = colors[2]
    return {name: result[name] for name in VARIANTS}


def queries(objects, template=0):
    rows = []
    for family in FAMILIES:
        for side, obj in enumerate(objects):
            position = SIDES[side]
            if family == "position_shape":
                question = (f"What shape is on the {position}?" if template == 0 else
                            f"Name the shape of the {position} object.")
                answer, candidates = obj["shape"], SHAPES
            elif family == "position_color":
                question = (f"What color is the object on the {position}?" if template == 0 else
                            f"Name the color of the {position} object.")
                answer, candidates = obj["color"], tuple(COLORS)
            elif family == "shape_position":
                question = (f"Is the {obj['shape']} on the left or right?" if template == 0 else
                            f"Give the position of the {obj['shape']}: left or right.")
                answer, candidates = position, SIDES
            else:
                question = (f"What color is the {obj['shape']}?" if template == 0 else
                            f"Name the color of the object shaped like a {obj['shape']}.")
                answer, candidates = obj["color"], tuple(COLORS)
            other = objects[1-side]
            foil = (other["shape"] if family == "position_shape" else
                    SIDES[1-side] if family == "shape_position" else other["color"])
            rows.append({"query_id": f"{family}_{position}", "family": family,
                         "target_side": side, "target_shape": obj["shape"], "target_color": obj["color"],
                         "question": question + " Answer with one word.", "answer": answer,
                         "foil": foil, "selection_diagnostic": answer != foil,
                         "candidates": list(candidates), "template": template})
    return rows


def object_mask(shape, side, size, radius):
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    x, y = size * (0.25 if side == 0 else 0.75), size * 0.5
    r = size * radius
    box = (round(x-r), round(y-r), round(x+r), round(y+r))
    if shape == "circle":
        draw.ellipse(box, fill=255)
    elif shape == "square":
        draw.rectangle(box, fill=255)
    else:
        n = {"triangle": 3, "pentagon": 5, "hexagon": 6, "star": 10}[shape]
        points = []
        for i in range(n):
            rr = r * (0.46 if shape == "star" and i % 2 else 1)
            theta = -math.pi / 2 + 2 * math.pi * i / n
            points.append((round(x + rr*math.cos(theta)), round(y + rr*math.sin(theta))))
        draw.polygon(points, fill=255)
    return mask


def render(objects, size, radius, background):
    image = Image.new("RGB", (size, size), background)
    for side, obj in enumerate(objects):
        image.paste(COLORS[obj["color"]], mask=object_mask(obj["shape"], side, size, radius))
    return image


def generate(output, groups=200, seed=20261115, size=448, template=0):
    if groups < 20 or groups % 20:
        raise ValueError("groups must be a positive multiple of 20 (at least 20).")
    if size % 28 or size < 56:
        raise ValueError("size must be a multiple of 28 and at least 56.")
    output = Path(output)
    config = {"groups": groups, "seed": seed, "size": size, "template": template,
              "heldout_compositions": HELDOUT, "schema": 1, "generator_sha256": file_hash(__file__)}
    config = json.loads(json.dumps(config))
    if (output / "manifest.json").exists():
        existing = load_dataset(output)
        if existing["config"] != config:
            raise ValueError("Existing dataset has a different configuration.")
        return existing
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    split_names = ["train"]*(groups*6//10) + ["validation"]*(groups*2//10)
    split_names += ["test_iid"]*(groups//10) + ["test_composition"]*(groups//10)
    rng.shuffle(split_names)
    records = []
    counts = Counter()
    seen_scenes = set()
    for index, split in enumerate(split_names):
        edited_side = index % 2
        radius = float(rng.choice([0.105, 0.12, 0.135]))
        background = str(rng.choice(["#ffffff", "#f3f3f3", "#e8e8e8"]))
        for _ in range(10000):
            shapes = rng.choice(SHAPES, 2, replace=False).tolist()
            colors = rng.choice(tuple(COLORS), 3, replace=False).tolist()
            scenes = variants(shapes, colors, edited_side)
            contains = any((o["color"], o["shape"]) in HELDOUT for v in scenes.values() for o in v)
            scene_keys = {(radius, background, tuple((o["color"], o["shape"]) for o in scene))
                          for scene in scenes.values()}
            if contains == (split == "test_composition") and not scene_keys.intersection(seen_scenes):
                seen_scenes.update(scene_keys)
                break
        else:
            raise RuntimeError("Could not sample a valid group.")
        group_id = f"g{index:04d}"
        group = {"group_id": group_id, "split": split, "edited_side": edited_side,
                 "radius": radius, "background": background, "scenes": []}
        for variant, objects in scenes.items():
            rel = f"images/{group_id}_{variant}.png"
            (output / "images").mkdir(exist_ok=True)
            render(objects, size, radius, background).save(output / rel)
            scene = {"scene_id": f"{group_id}_{variant}", "variant": variant, "image": rel,
                     "image_sha256": file_hash(output / rel), "objects": objects,
                     "queries": queries(objects, template),
                     "contains_heldout_composition": any((o["color"], o["shape"]) in HELDOUT for o in objects)}
            group["scenes"].append(scene)
            for side, obj in enumerate(objects):
                counts[f"{split}/{variant}/{SIDES[side]}/{obj['color']}/{obj['shape']}"] += 1
        records.append(group)
    manifest = {"config": config, "groups": records, "balance_counts": dict(sorted(counts.items()))}
    manifest["dataset_id"] = digest(manifest)
    atomic_json(output / "manifest.json", manifest)
    # Representative contact sheet is a data audit, not a model result.
    thumb = size // 2
    sheet = Image.new("RGB", (6*thumb, 4*(thumb+24)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, group in enumerate(records[:4]):
        for col, scene in enumerate(group["scenes"]):
            with Image.open(output / scene["image"]) as im:
                sheet.paste(im.resize((thumb, thumb)), (col*thumb, row*(thumb+24)))
            draw.text((col*thumb+2, row*(thumb+24)+thumb), scene["variant"], fill="black")
    sheet.save(output / "contact_sheet.png")
    return manifest


def load_dataset(path, verify_images=True):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    payload = {k: v for k, v in manifest.items() if k != "dataset_id"}
    if digest(payload) != manifest["dataset_id"]:
        raise ValueError("Dataset manifest hash mismatch.")
    if verify_images:
        for group in manifest["groups"]:
            for scene in group["scenes"]:
                if file_hash(path / scene["image"]) != scene["image_sha256"]:
                    raise ValueError(f"Image changed: {scene['image']}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--groups", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--template", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    result = generate(**vars(args))
    print(f"Dataset {result['dataset_id']}: {len(result['groups'])} groups")

if __name__ == "__main__":
    main()
