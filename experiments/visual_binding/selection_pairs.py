"""Donor/receiver scene pairs for the Q1 selection-interchange experiment."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .common import atomic_json, digest, file_hash, read_json
from .dataset import COLORS, SHAPES, queries, render

RADII = (0.105, 0.12, 0.135)
BACKGROUNDS = ("#ffffff", "#f3f3f3", "#e8e8e8")
SPLITS = ("dev", "test")
SCHEMA = 1


def split_triples(seed: int) -> dict[str, list[tuple[str, str, str]]]:
    triples = [(b, c, d) for b in SHAPES for c in SHAPES for d in SHAPES
               if len({b, c, d}) == 3]
    rng = np.random.default_rng(seed)
    triples = [triples[i] for i in rng.permutation(len(triples))]
    result = {split: [] for split in SPLITS}
    counts = {split: {role: Counter() for role in "BCD"} for split in SPLITS}
    for triple in triples:
        costs = {}
        for split in SPLITS:
            if len(result[split]) < 60:
                costs[split] = sum(counts[split][role][shape]
                                   for role, shape in zip("BCD", triple))
        split = min(costs, key=lambda name: (costs[name], SPLITS.index(name)))
        result[split].append(triple)
        for role, shape in zip("BCD", triple):
            counts[split][role][shape] += 1
    return result


def _position_query(objects, template, side):
    return next(row for row in queries(objects, template)
                if row["family"] == "position_shape" and row["target_side"] == side)


def generate_pairs(output, dev_groups=60, test_groups=60, seed=20261130, size=448) -> dict:
    if dev_groups < 1 or test_groups < 0:
        raise ValueError("dev_groups must be at least 1 and test_groups at least 0.")
    if size % 28 or size < 56:
        raise ValueError("size must be a multiple of 28 and at least 56.")
    output = Path(output)
    config = {"dev_groups": dev_groups, "test_groups": test_groups, "seed": seed,
              "size": size, "schema": SCHEMA, "generator_sha256": file_hash(__file__)}
    config = json.loads(json.dumps(config))
    if (output / "manifest.json").exists():
        existing = load_pairs(output)
        if existing["config"] != config:
            raise ValueError("Existing dataset has a different configuration.")
        return existing

    triples = split_triples(seed)
    rng = np.random.default_rng([seed, 1])
    records = []
    (output / "images").mkdir(parents=True, exist_ok=True)
    for i in range(dev_groups + test_groups):
        split = "dev" if i < dev_groups else "test"
        j = i if split == "dev" else i - dev_groups
        b, c, d = triples[split][j % 60]
        a = str(rng.choice([shape for shape in SHAPES if shape not in (b, c, d)]))
        radius = float(rng.choice(RADII))
        background = str(rng.choice(BACKGROUNDS))
        donor_colors = rng.choice(list(COLORS), 2, replace=False).tolist()
        receiver_colors = rng.choice(list(COLORS), 2, replace=False).tolist()
        donor_objects = [{"shape": a, "color": donor_colors[0]},
                         {"shape": b, "color": donor_colors[1]}]
        receiver_objects = [{"shape": c, "color": receiver_colors[0]},
                            {"shape": d, "color": receiver_colors[1]}]
        group_id = f"g{i:04d}"
        group = {"group_id": group_id, "split": split, "radius": radius,
                 "background": background}
        image_hashes = {}
        for role, objects in (("donor", donor_objects), ("receiver", receiver_objects)):
            rel = f"images/{group_id}_{role}.png"
            render(objects, size, radius, background).save(output / rel, format="PNG")
            image_hashes[role] = file_hash(output / rel)
            group[role] = {"objects": objects, "image": rel,
                           "image_sha256": image_hashes[role]}
        group["queries"] = []
        for template in (0, 1):
            for role, objects, side in (("donor", donor_objects, 1),
                                        ("receiver", receiver_objects, 0)):
                row = _position_query(objects, template, side)
                group["queries"].append({"role": role, "template": template,
                                         "query_id": row["query_id"],
                                         "question": row["question"], "answer": row["answer"],
                                         "candidates": row["candidates"]})
        group["candidates"] = {"original": c, "transfer": d, "content": b,
                               "donor_left": a}
        records.append(group)
    manifest = {"config": config, "groups": records,
                "triples": {split: [list(t) for t in triples[split]] for split in SPLITS}}
    all_hashes = [group[role]["image_sha256"] for group in records
                  for role in ("donor", "receiver")]
    manifest["dataset_id"] = digest({"config": config, "image_sha256": all_hashes})
    atomic_json(output / "manifest.json", manifest)
    return manifest


def load_pairs(path, verify_images=True) -> dict:
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    all_hashes = [group[role]["image_sha256"] for group in manifest["groups"]
                  for role in ("donor", "receiver")]
    if digest({"config": manifest["config"], "image_sha256": all_hashes}) != manifest["dataset_id"]:
        raise ValueError("Dataset manifest hash mismatch.")
    if verify_images:
        for group in manifest["groups"]:
            for role in ("donor", "receiver"):
                rel = group[role]["image"]
                if file_hash(path / rel) != group[role]["image_sha256"]:
                    raise ValueError(f"Image changed: {rel}")
    return manifest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dev-groups", type=int, default=60)
    parser.add_argument("--test-groups", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--size", type=int, default=448)
    args = parser.parse_args(argv)
    manifest = generate_pairs(**vars(args))
    n_dev = sum(group["split"] == "dev" for group in manifest["groups"])
    n_test = sum(group["split"] == "test" for group in manifest["groups"])
    print(f"Dataset {manifest['dataset_id']}: {n_dev} dev + {n_test} test groups")


if __name__ == "__main__":
    main()
