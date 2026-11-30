"""Load visual-binding activations and generate a synthetic stand-in."""

import json
from pathlib import Path
from typing import Iterable

import numpy as np


VARIANTS = (
    "base", "position_swap", "target_recolor", "repeated_color",
    "nonrepeated_recolor", "color_binding_swap",
)
SPLITS = ("train", "validation", "test_iid", "test_composition")


def load_manifest(data_dir: str | Path) -> dict:
    """Read the dataset manifest."""
    return json.loads((Path(data_dir) / "manifest.json").read_text(encoding="utf-8"))


def collection_dataset_id(collection_dir: str | Path) -> str | None:
    """Read the dataset identifier recorded by a collection run, when present."""
    path = Path(collection_dir) / "run.json"
    if not path.is_file():
        return None
    run = json.loads(path.read_text(encoding="utf-8"))
    return run.get("spec", {}).get("config", {}).get("dataset_id")


def check_collection_matches(collection_dir: str | Path, manifest: dict) -> str | None:
    """Reject collection metadata bound to a different manifest dataset."""
    collection_id = collection_dataset_id(collection_dir)
    if collection_id is not None and collection_id != manifest["dataset_id"]:
        raise ValueError(
            f"Collection dataset_id {collection_id!r} does not match manifest dataset_id "
            f"{manifest['dataset_id']!r}"
        )
    return collection_id


def scene_path(collection_dir: str | Path, group_id: str, variant: str) -> Path:
    """Return the archive path for one scene."""
    return Path(collection_dir) / "groups" / group_id / f"{variant}.npz"


def load_scene(collection_dir: str | Path, group_id: str, variant: str, layer: int) -> dict:
    """Read one layer's image-token activations, coverage, and grid coordinates."""
    path = scene_path(collection_dir, group_id, variant)
    key = f"visual_{layer}"
    with np.load(path, allow_pickle=False) as scene:
        if key not in scene:
            raise KeyError(f"{path} is missing {key}")
        return {
            "tokens": scene[key].astype(np.float32, copy=False),
            "coverage": scene["merged_coverage"].astype(np.float32, copy=False),
            "yx": scene["merged_yx"].astype(np.int64, copy=False),
        }


def usable_groups(
    manifest: dict, collection_dir: str | Path, splits: Iterable[str],
) -> tuple[list[dict], list[str]]:
    """Find complete groups and report missing group IDs in manifest order."""
    splits = tuple(splits)
    unknown = set(splits).difference(SPLITS)
    if unknown:
        raise ValueError(f"Unknown splits: {', '.join(sorted(unknown))}")

    groups, missing = [], []
    for group in manifest["groups"]:
        if group["split"] not in splits:
            continue
        group_id = group["group_id"]
        if all(scene_path(collection_dir, group_id, variant).is_file() for variant in VARIANTS):
            groups.append(group)
        else:
            missing.append(group_id)
    return groups, missing


def collect_tokens(
    collection_dir: str | Path, manifest: dict, layer: int, splits: Iterable[str], *,
    variants: Iterable[str] = VARIANTS, max_tokens: int | None = None, seed: int = 0,
) -> tuple[np.ndarray, dict]:
    """Stack image tokens and record the selection used to construct the batch."""
    splits, variants = list(splits), list(variants)
    groups, missing = usable_groups(manifest, collection_dir, splits)
    if not groups:
        raise ValueError(f"No usable groups for splits {splits}")
    group_ids = [group["group_id"] for group in groups]
    tokens = np.concatenate([
        load_scene(collection_dir, group_id, variant, layer)["tokens"]
        for group_id in group_ids for variant in variants
    ], axis=0)
    if max_tokens is not None and len(tokens) > max_tokens:
        indices = np.random.default_rng(seed).choice(len(tokens), size=max_tokens, replace=False)
        tokens = tokens[np.sort(indices)]
    return tokens, {
        "layer": layer, "splits": splits, "variants": variants, "group_ids": group_ids,
        "missing_group_ids": missing, "n_tokens": len(tokens), "d": tokens.shape[1],
        "max_tokens": max_tokens, "seed": seed,
    }


def load_text_shards(
    shards_dir, layer, *, val_every=10, max_train_tokens=None, seed=0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load completed text shards and split their residuals by group index."""
    if val_every < 2:
        raise ValueError("val_every must be at least 2")
    shards_dir = Path(shards_dir)
    run = json.loads((shards_dir / "run.json").read_text(encoding="utf-8"))
    run_id = run["run_id"]
    batches, groups = [], []
    for shard in sorted((shards_dir / "shards").glob("s*/")):
        marker = shard / "complete.json"
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8"))["run_id"] != run_id:
            continue
        path = shard / f"layer_{layer}.npz"
        if not path.is_file():
            raise ValueError(f"Completed shard is missing layer {layer}: {path}")
        with np.load(path, allow_pickle=False) as data:
            batches.append(data["h"].astype(np.float32, copy=False))
            groups.append(data["group_index"])

    if not any(len(batch) for batch in batches):
        raise ValueError(f"No rows loaded for layer {layer} from {shards_dir}")
    h = np.concatenate(batches)
    validation = np.concatenate(groups) % val_every == 0
    train_h, val_h = h[~validation], h[validation]
    if max_train_tokens is not None and max_train_tokens < len(train_h):
        indices = np.random.default_rng(seed).choice(len(train_h), size=max_train_tokens, replace=False)
        train_h = train_h[np.sort(indices)]
    if not len(train_h) or not len(val_h):
        raise ValueError("Training and validation splits must both contain rows")
    return train_h, val_h, {
        "source": "text_shards", "shards_dir": str(shards_dir), "run_id": run_id,
        "dataset_id": run["spec"]["config"]["dataset_id"], "layer": layer,
        "n_shards": len(batches), "val_every": val_every, "n_train": len(train_h),
        "n_val": len(val_h), "d": h.shape[1], "max_train_tokens": max_train_tokens, "seed": seed,
    }


def _scene_objects(shapes: np.ndarray, colors: np.ndarray, edited_side: int) -> dict:
    """Construct the six visual-binding variants for two objects."""
    base = [{"shape": shape, "color": color} for shape, color in zip(shapes, colors)]
    target_recolor = [obj.copy() for obj in base]
    repeated_color = [obj.copy() for obj in base]
    nonrepeated_recolor = [obj.copy() for obj in base]
    target_recolor[edited_side]["color"] = colors[2]
    repeated_color[1 - edited_side]["color"] = colors[edited_side]
    nonrepeated_recolor[1 - edited_side]["color"] = colors[2]
    return {
        "base": base,
        "position_swap": list(reversed(base)),
        "target_recolor": target_recolor,
        "repeated_color": repeated_color,
        "nonrepeated_recolor": nonrepeated_recolor,
        "color_binding_swap": [
            {"shape": shapes[0], "color": colors[1]},
            {"shape": shapes[1], "color": colors[0]},
        ],
    }


def write_standin(
    root: str | Path, *, n_groups: int = 20, d: int = 64, grid: int = 8,
    seed: int = 0, noise: float = 0.05,
) -> tuple[Path, Path]:
    """Write synthetic activations and a manifest in the collection layout.

    For token t, the column vector h_t in R^d is
    0.5 p_t + (1 - a_{0,t} - a_{1,t}) g
    + sum_{s in {0,1}} a_{s,t} (u_{color_s} + v_{shape_s} + 0.5 w_s)
    + noise * n_t / sqrt(d).
    Each a_{s,t} is the binary disk coverage for side s. The vectors p_t,
    g, u, v, and w are unit Gaussian position, background, color, shape,
    and slot atoms. The scene-specific n_t are independent N(0, I_d) draws.
    Arrays store h_t as rows and repeat the same values at layers 6, 13, and 27.
    """
    root = Path(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"Stand-in root is not an empty directory: {root}")
    if n_groups < 10:
        raise ValueError("n_groups must be at least 10")

    rng = np.random.default_rng(seed)
    colors = ("red", "green", "blue", "yellow", "purple", "orange")
    shapes = ("circle", "square", "triangle", "pentagon", "hexagon", "star")
    n_tokens = grid * grid
    atoms = rng.normal(size=(len(colors) + len(shapes) + 3 + n_tokens, d))
    atoms /= np.linalg.norm(atoms, axis=1, keepdims=True)
    color_rows, shape_rows, slots, background, positions = np.split(atoms, (6, 12, 14, 15))
    color_atoms = dict(zip(colors, color_rows))
    shape_atoms = dict(zip(shapes, shape_rows))

    yx = np.indices((grid, grid), dtype=np.int64).reshape(2, -1).T
    centers = np.array([
        [grid / 2 - 0.5, grid * 0.25 - 0.5],
        [grid / 2 - 0.5, grid * 0.75 - 0.5],
    ])
    distance_squared = ((yx[None, :, :] - centers[:, None, :]) ** 2).sum(axis=-1)
    coverage = (distance_squared <= (0.2 * grid) ** 2).astype(np.float32)
    occupied = coverage.sum(axis=0)
    assert np.all(occupied <= 1)
    shared_tokens = 0.5 * positions + (1 - occupied[:, None]) * background

    data_dir, collection_dir = root / "data", root / "collection"
    data_dir.mkdir(parents=True)
    n_train = int(n_groups * 0.6)
    n_val = int(n_groups * 0.2)
    n_iid = int(n_groups * 0.1)
    split_sizes = (n_train, n_val, n_iid, n_groups - n_train - n_val - n_iid)
    splits = [split for split, count in zip(SPLITS, split_sizes) for _ in range(count)]
    groups = []
    for i, split in enumerate(splits):
        group_id = f"g{i:04d}"
        edited_side = i % 2
        objects_by_variant = _scene_objects(
            rng.choice(shapes, size=2, replace=False),
            rng.choice(colors, size=3, replace=False),
            edited_side,
        )
        scenes = []
        for variant in VARIANTS:
            objects = objects_by_variant[variant]
            object_rows = np.stack([
                color_atoms[obj["color"]] + shape_atoms[obj["shape"]] + 0.5 * slots[side]
                for side, obj in enumerate(objects)
            ])
            scene_noise = rng.normal(size=(n_tokens, d)) * (noise / np.sqrt(d))
            h = (shared_tokens + coverage.T @ object_rows + scene_noise).astype(np.float32)
            path = scene_path(collection_dir, group_id, variant)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, visual_6=h, visual_13=h, visual_27=h,
                     merged_coverage=coverage, merged_yx=yx)
            scenes.append({"scene_id": f"{group_id}_{variant}", "variant": variant, "objects": objects})
        groups.append({"group_id": group_id, "split": split, "edited_side": edited_side, "scenes": scenes})

    manifest = {
        "config": {
            "standin": True, "n_groups": n_groups, "d": d, "grid": grid,
            "seed": seed, "noise": noise, "generator": "experiments/sae_analysis/activations.py",
        },
        "dataset_id": f"standin-seed{seed}-d{d}-g{n_groups}",
        "groups": groups,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    collection_dir.mkdir(parents=True, exist_ok=True)
    (collection_dir / "run.json").write_text(json.dumps({
        "spec": {"config": {"dataset_id": manifest["dataset_id"]}}, "run_id": "standin",
    }, indent=1), encoding="utf-8")
    return data_dir, collection_dir
