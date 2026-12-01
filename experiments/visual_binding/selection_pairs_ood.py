"""Generate held-out wording and scene conditions for Q1 steering.

The full conditions necessarily reuse the original (B, C, D) triples.
Excluding the original dataset makes the full (A, B, C, D) quadruples new.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import selection_pairs as pairs
from .common import atomic_json, digest, file_hash
from .dataset import COLORS, SHAPES, SIDES, render

CONDITIONS = ("T", "S", "TS")
TEMPLATES = (
    "Which shape is on the {side} side of the image?",
    "Name the shape that is on the {side}.",
    "On the {side}, what shape do you see?",
)
QUESTION_SUFFIX = " Answer with one word."
SHIFTED_RADII = (0.15, 0.165, 0.18)
SHIFTED_BACKGROUNDS = ("#efe0cd", "#dbe8f1", "#e2ecd9")
DATA_ROOT = Path("runs/q1_v4")
ORIGINAL_DATA = Path("runs/q1_selection/data_g60x60")


def generate_pairs(output, condition, dev_groups=60, test_groups=60, size=448, *, exclude=None):
    if not 1 <= dev_groups <= 60 or not 0 <= test_groups <= 60:
        raise ValueError("Expected 1-60 dev and 0-60 test groups.")
    if size % 28 or size < 56:
        raise ValueError("Size must be a multiple of 28 and at least 56.")
    output = Path(output)
    seed = 20261203 + CONDITIONS.index(condition)
    templates = TEMPLATES if "T" in condition else None
    radii = SHIFTED_RADII if "S" in condition else pairs.RADII
    backgrounds = SHIFTED_BACKGROUNDS if "S" in condition else pairs.BACKGROUNDS
    excluded_dataset_id = None
    excluded_quadruples = set()
    if exclude is not None:
        excluded = pairs.load_pairs(exclude, verify_images=False)
        excluded_dataset_id = excluded["dataset_id"]
        for group in excluded["groups"]:
            candidates = group["candidates"]
            excluded_quadruples.add((candidates["donor_left"], candidates["content"],
                                     candidates["original"], candidates["transfer"]))
    config = {
        "condition": condition, "dev_groups": dev_groups, "test_groups": test_groups,
        "seed": seed, "size": size, "schema": pairs.SCHEMA, "generator_sha256": file_hash(__file__),
        "reference_generator_sha256": file_hash(pairs.__file__),
        "templates": list(templates) if templates else [0, 1],
        "question_suffix": QUESTION_SUFFIX,
        "excluded_dataset_id": excluded_dataset_id,
        "scene_options": {"radius": list(radii), "background": list(backgrounds),
                          "horizontal_offset": "unsupported by dataset.render"},
        "shifted_scene_knobs": ["radius", "background"] if "S" in condition else [],
    }
    if (output / "manifest.json").exists():
        existing = pairs.load_pairs(output)
        if existing["config"] != config:
            raise ValueError("Existing dataset has a different configuration.")
        return existing

    triples = pairs.split_triples(seed)
    rng = np.random.default_rng([seed, 1])
    groups, image_hashes = [], []
    (output / "images").mkdir(parents=True, exist_ok=True)
    for split, count in zip(pairs.SPLITS, (dev_groups, test_groups)):
        for b, c, d in triples[split][:count]:
            available = [shape for shape in SHAPES
                         if shape not in (b, c, d) and (shape, b, c, d) not in excluded_quadruples]
            if not available:
                raise ValueError(f"No donor-left shape remains for triple {(b, c, d)}.")
            a = str(rng.choice(available))
            radius = float(rng.choice(radii))
            background = str(rng.choice(backgrounds))
            group_id = f"g{len(groups):04d}"
            group = {"group_id": group_id, "split": split, "radius": radius,
                     "background": background, "queries": [],
                     "candidates": {"original": c, "transfer": d, "content": b, "donor_left": a}}
            for role, shapes in (("donor", (a, b)), ("receiver", (c, d))):
                colors = rng.choice(list(COLORS), 2, replace=False).tolist()
                objects = [{"shape": shape, "color": color} for shape, color in zip(shapes, colors)]
                rel = f"images/{group_id}_{role}.png"
                render(objects, size, radius, background).save(output / rel, format="PNG")
                image_hash = file_hash(output / rel)
                image_hashes.append(image_hash)
                group[role] = {"objects": objects, "image": rel, "image_sha256": image_hash}
            for template in range(len(config["templates"])):
                for role, side in (("donor", 1), ("receiver", 0)):
                    row = pairs._position_query(group[role]["objects"], template, side)
                    question = row["question"]
                    if templates:
                        question = templates[template].format(side=SIDES[side]) + QUESTION_SUFFIX
                    group["queries"].append({"role": role, "template": template,
                                             "query_id": row["query_id"], "question": question,
                                             "answer": row["answer"], "candidates": row["candidates"]})
            groups.append(group)
    manifest = {"config": config, "groups": groups,
                "triples": {split: [list(t) for t in triples[split]] for split in pairs.SPLITS},
                "dataset_id": digest({"config": config, "image_sha256": image_hashes})}
    atomic_json(output / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--exclude-data", type=Path, default=ORIGINAL_DATA)
    args = parser.parse_args(argv)
    manifest = generate_pairs(args.output, args.condition, exclude=args.exclude_data)
    print(f"Dataset {manifest['dataset_id']}: 60 dev + 60 test groups")


if __name__ == "__main__":
    main()
