"""Collect Stroop tokens for SAE training and export shape-scene tokens."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import time
import zlib

import numpy as np
from PIL import Image

from experiments.sae_analysis.activations import (
    check_collection_matches, collect_tokens, load_manifest,
)
from experiments.stroop.capture import HookedStates, coverage_weights, site_positions
from experiments.stroop.dataset import QUESTIONS, TRAIN_FONTS, VARIANTS, load_dataset
from experiments.visual_binding.common import (
    atomic_json, atomic_npz, complete_shard, digest, file_hash, finish_shard,
    initialize_run, read_json,
)

VISUAL_LAYERS = (6, 12)
TEXT_LAYERS = (21, 24)
GROUPS_PER_WORD_FONT = 4
PROMPTS = [
    (f"{question}_t{index}", question, index, text)
    for question in ("ink", "word") for index, text in enumerate(QUESTIONS[question])
]


def select_groups(manifest, per_word_font=GROUPS_PER_WORD_FONT) -> list[dict]:
    """Select the first layouts per word and training font."""
    cells = defaultdict(list)
    word_order = dict.fromkeys(group["word"] for group in manifest["groups"])
    training_words = set()
    for group in manifest["groups"]:
        if group["split"] == "sae_train":
            word, font = group["word"], group["font"]
            training_words.add(word)
            cells[word, font].append(group)
    if not training_words or per_word_font < 1:
        raise ValueError("No groups selected from sae_train.")
    selected = []
    for word in word_order:
        if word not in training_words:
            continue
        for font in TRAIN_FONTS:
            groups = cells[word, font]
            if len(groups) < per_word_font:
                raise ValueError(f"Too few groups for word {word!r}, font {font!r}: "
                                 f"found {len(groups)}, need {per_word_font}.")
            selected.extend(groups[:per_word_font])
    return selected


def background_sample(weights, n, rng) -> np.ndarray:
    """Sample uncovered cells without replacement and sort by cell index."""
    available = np.flatnonzero(weights == 0)
    return np.sort(rng.choice(available, min(n, len(available)), replace=False))


def collect_group(data, group, group_index, size, backend, states_fn, visual_layers,
                  text_layers, seed, vision_end_id, *, meta=None) -> tuple[dict, dict]:
    """Return separate visual and text layer arrays, and populate optional group metadata."""
    data = Path(data)
    group_id = group["group_id"]
    with Image.open(data / group["mask"]) as mask:
        weights = coverage_weights(mask, size)
    glyph = np.flatnonzero(weights > 0)
    if not len(glyph):
        raise ValueError(f"The glyph mask has no coverage in {group_id}.")
    rng = np.random.default_rng([seed, zlib.crc32(group_id.encode())])
    background = background_sample(weights, len(glyph), rng)
    cells = np.concatenate((glyph, background))
    visual, text = {}, {}
    max_diff = 0.0
    positions = {}
    layers = sorted(set(visual_layers) | set(text_layers))
    image_token_id = backend.model.config.image_token_id
    variants = {variant["variant"]: variant["image"] for variant in group["variants"]}

    for vi, variant in enumerate(VARIANTS):
        positions[variant] = {}
        first_image_states = {}
        visual_rows = {
            "group_index": np.full(len(cells), group_index, dtype=np.int32),
            "variant": np.full(len(cells), vi, dtype=np.int8),
            "cell": cells.astype(np.int16),
            "is_glyph": weights[cells] > 0,
            "coverage": weights[cells],
        }
        with Image.open(data / variants[variant]) as source, source.convert("RGB") as image:
            for pi, (label, _, _, prompt) in enumerate(PROMPTS):
                input_ids, hidden = states_fn(backend, image, prompt, layers)
                context = f"{group_id} for {variant} {label}"
                if any(not np.isfinite(states).all() for states in hidden.values()):
                    raise ValueError(f"Non-finite activation in {context}.")
                pos = site_positions(input_ids, image_token_id, None, n_image_tokens=len(weights))
                image_indices = pos["image"]
                start, end = image_indices[-1] + 2, pos["c"]
                if vision_end_id is not None and (
                    start - 1 > end or input_ids[start - 1] != vision_end_id
                ):
                    raise ValueError(f"Expected <|vision_end|> immediately after image tokens in {context}.")
                if start > end:
                    raise ValueError(f"Empty question span in {context}.")
                positions[variant][label] = {
                    "image_first": image_indices[0], "image_last": image_indices[-1],
                    "vision_end": start - 1, "question_start": start, "c": end,
                }

                for layer in visual_layers:
                    image_states = hidden[layer][image_indices]
                    if pi == 0:
                        first_image_states[layer] = image_states
                        visual.setdefault(layer, []).append({
                            **visual_rows, "h": image_states[cells].astype(np.float16),
                        })
                    else:
                        diff = float(np.max(np.abs(np.subtract(
                            image_states, first_image_states[layer], dtype=np.float64,
                        ))))
                        if diff > 1e-3:
                            raise ValueError(f"Image-token states depend on the prompt in {context}, "
                                             f"layer {layer} (max absolute difference {diff:g}).")
                        max_diff = max(max_diff, diff)

                count = end - start + 1
                offsets = np.arange(count - 1, -1, -1, dtype=np.int16)
                text_rows = {
                    "group_index": np.full(count, group_index, dtype=np.int32),
                    "variant": np.full(count, vi, dtype=np.int8),
                    "prompt": np.full(count, pi, dtype=np.int8),
                    "offset_from_end": offsets,
                    "is_final": offsets == 0,
                    "token_id": np.asarray(input_ids[start:end + 1], dtype=np.int32),
                }
                for layer in text_layers:
                    text.setdefault(layer, []).append({
                        **text_rows, "h": hidden[layer][start:end + 1].astype(np.float16),
                    })
    if meta is not None:
        meta.update({key: group[key] for key in ("group_id", "word", "word_type", "font")})
        meta.update(n_glyph=len(glyph), n_background=len(background),
                    coverage_sum=float(weights.sum()), site_a_max_abs_diff=max_diff,
                    positions=positions)
    return tuple({
        layer: {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
        for layer, batches in rows.items()
    } for rows in (visual, text))


def write_group(folders, completed, run_ids, meta, visual, text):
    """Write both kinds of shard and publish their completion markers."""
    for kind, arrays in (("visual", visual), ("text", text)):
        folder = folders[kind]
        if completed[kind]:
            (folder / "complete.json").unlink()
        filenames = ["meta.json"]
        for layer, rows in arrays.items():
            filename = f"layer_{layer}.npz"
            atomic_npz(folder / filename, **rows)
            filenames.append(filename)
        atomic_json(folder / "meta.json", meta)
        finish_shard(folder, run_ids[kind], filenames)


def collect_dataset(data, output, backend, states_fn, model_spec, visual_layers, text_layers,
                    per_word_font=GROUPS_PER_WORD_FONT, seed=20261202,
                    max_groups=None, *, num_workers=1, worker_index=0,
                    init_only=False) -> dict[str, str]:
    """Collect paired visual and text shards with group-level resume."""
    if not 0 <= worker_index < num_workers:
        raise ValueError("Require 0 <= worker-index < num-workers.")
    data, output = Path(data), Path(output)
    manifest = load_dataset(data)
    groups = select_groups(manifest, per_word_font)
    visual_layers, text_layers = list(visual_layers), list(text_layers)
    layers_by_kind = {"visual": visual_layers, "text": text_layers}
    source = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    config = {
        "dataset_id": manifest["dataset_id"], "model": model_spec,
        "prompts": QUESTIONS, "variants": list(VARIANTS), "per_word_font": per_word_font,
        "seed": seed, "group_ids": [group["group_id"] for group in groups],
        "visual_rows": "ink_t0 forward; glyph cells (coverage > 0) plus an equal number of sampled background cells",
        "text_rows": "after vision_end through final prompt token",
        "dtype_saved": "float16", "stroop_source_sha256": digest(source),
    }
    if worker_index > 0 and not init_only:
        deadline = time.monotonic() + 15 * 60
        while missing := [kind for kind in layers_by_kind
                          if not (output / kind / "run.json").is_file()]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for worker 0 to initialize {', '.join(missing)} in {output}.")
            time.sleep(min(5, remaining))
    run_ids = {
        kind: initialize_run(output / kind, {**config, "kind": kind, "layers": layers})
        for kind, layers in layers_by_kind.items()
    }
    if init_only:
        return run_ids
    size = manifest["config"]["size"]
    vision_end_id = backend.model.config.vision_end_token_id
    done = 0
    pending = deque()
    indices = range(worker_index, len(groups), num_workers)
    with ThreadPoolExecutor(max_workers=1) as writer:
        for i in indices:
            while pending and pending[0].done():
                pending.popleft().result()
            if max_groups is not None and done >= max_groups:
                break
            folders = {kind: output / kind / "shards" / f"s{i:05d}" for kind in run_ids}
            completed = {kind: complete_shard(folder, run_ids[kind])
                         for kind, folder in folders.items()}
            if all(completed.values()):
                continue
            meta = {}
            visual, text = collect_group(data, groups[i], i, size, backend, states_fn,
                                         visual_layers, text_layers, seed, vision_end_id, meta=meta)
            if len(pending) == 2:
                pending.popleft().result()
            pending.append(writer.submit(write_group, folders, completed, run_ids, meta, visual, text))
            done += 1
            if done % 10 == 0:
                print(f"{done}/{len(indices)} new groups collected", flush=True)
        for future in pending:
            future.result()
    return run_ids


def completed_layer_paths(shards_dir, layer):
    """Yield layer files from shards whose markers match the current run."""
    shards_dir = Path(shards_dir)
    run_id = read_json(shards_dir / "run.json")["run_id"]
    for shard in sorted((shards_dir / "shards").glob("s*/")):
        marker = shard / "complete.json"
        if not marker.is_file() or read_json(marker)["run_id"] != run_id:
            continue
        path = shard / f"layer_{layer}.npz"
        if not path.is_file():
            raise ValueError(f"Completed shard is missing layer {layer}: {path}")
        yield path


def check_collection(data, output, per_word_font):
    """Print and check completed shards for the selected training groups."""
    manifest = load_dataset(Path(data), verify_images=False)
    group_ids = [group["group_id"] for group in select_groups(manifest, per_word_font)]
    complete = True
    for kind in ("visual", "text"):
        directory = Path(output) / kind
        count = 0
        loader_count = 0
        if (directory / "run.json").is_file():
            run = read_json(directory / "run.json")
            config = run["spec"]["config"]
            if config["dataset_id"] == manifest["dataset_id"] and config["group_ids"] == group_ids:
                shards = directory / "shards"
                expected = {shards / f"s{i:05d}" for i in range(len(group_ids))}
                count = sum(complete_shard(shard, run["run_id"]) for shard in expected)
                completed = set()
                for shard in shards.glob("s*/"):
                    marker = shard / "complete.json"
                    if marker.is_file() and read_json(marker)["run_id"] == run["run_id"]:
                        completed.add(shard)
                loader_count = len(completed)
                for shard in sorted(completed - expected):
                    print(f"{kind}: extra completed shard {shard}")
        print(f"{kind}: {count}/{len(group_ids)} completed shards")
        complete = complete and count == loader_count == len(group_ids)
    return complete


def count_training_rows(shards_dir, layer, val_every=10) -> int:
    """Count training rows (group_index % val_every != 0) in completed shards of one layer."""
    if val_every < 2:
        raise ValueError("val_every must be at least 2.")
    total = 0
    for path in completed_layer_paths(shards_dir, layer):
        with np.load(path, allow_pickle=False) as shard:
            total += int(np.count_nonzero(shard["group_index"] % val_every != 0))
    return total


def export_collection(data, collection, layer, splits, output, max_tokens=None, match_shards=None,
                      val_every=10, seed=0, cap_to_available: bool = False) -> dict:
    """Export a deterministic shape-scene sample with its source and file hash."""
    if (max_tokens is None) == (match_shards is None):
        raise ValueError("Specify exactly one of max_tokens or match_shards.")
    manifest = load_manifest(data)
    check_collection_matches(collection, manifest)
    if match_shards is not None:
        if val_every < 2:
            raise ValueError("val_every must be at least 2.")
        max_tokens = count_training_rows(match_shards, layer, val_every)
    if max_tokens < 1:
        raise ValueError("The requested token count must be positive.")
    splits = list(splits)
    tokens, prov = collect_tokens(collection, manifest, layer, splits, max_tokens=max_tokens, seed=seed)
    if len(tokens) < max_tokens and not cap_to_available:
        raise ValueError(f"Requested {max_tokens} tokens, but the collection supplied {len(tokens)}.")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=output.parent, prefix=".partial-")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, tokens.astype(np.float16), allow_pickle=False)
        record = {
            "data": str(data), "collection": str(collection), "layer": layer, "splits": splits,
            "requested": max_tokens, "n_tokens": len(tokens),
            "match_shards": str(match_shards) if match_shards is not None else None,
            "seed": seed, "sha256": file_hash(temporary),
            "provenance": {key: value for key, value in prov.items() if key != "group_ids"},
        }
        if cap_to_available:
            record["capped"] = len(tokens) < max_tokens
        atomic_json(output.with_suffix(".json"), record)
        os.replace(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    collect = subcommands.add_parser("collect", help="Collect Stroop visual and question tokens")
    collect.add_argument("--data", required=True)
    collect.add_argument("--output", required=True)
    collect.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    for kind, default in (("visual", VISUAL_LAYERS), ("text", TEXT_LAYERS)):
        collect.add_argument(f"--{kind}-layers", type=lambda value: tuple(map(int, value.split(","))),
                             default=default)
    collect.add_argument("--per-word-font", type=int, default=GROUPS_PER_WORD_FONT)
    collect.add_argument("--max-groups", type=int)
    collect.add_argument("--num-workers", type=int, default=1)
    collect.add_argument("--worker-index", type=int, default=0)
    collect.add_argument("--init-only", action="store_true", help="Write run records without collecting shards")
    collect.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    collect.add_argument("--device", default="cuda")
    collect.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    collect.add_argument("--candidate-batch", type=int, default=8)
    collect.add_argument("--seed", type=int, default=20261202)

    check = subcommands.add_parser("check", help="Check that selected training groups were collected")
    check.add_argument("--data", required=True)
    check.add_argument("--output", required=True)
    check.add_argument("--per-word-font", type=int, default=GROUPS_PER_WORD_FONT)

    export = subcommands.add_parser("export-collection", help="Export shape-scene image tokens")
    export.add_argument("--data", required=True)
    export.add_argument("--collection", required=True)
    export.add_argument("--layer", type=int, required=True)
    export.add_argument("--output", required=True, type=Path)
    export.add_argument("--splits", default="train")
    size = export.add_mutually_exclusive_group(required=True)
    size.add_argument("--max-tokens", type=int)
    size.add_argument("--match-shards")
    export.add_argument("--val-every", type=int, default=10)
    export.add_argument("--seed", type=int, default=0)
    export.add_argument("--cap-to-available", action="store_true")

    args = parser.parse_args()
    if args.command == "check":
        if not check_collection(args.data, args.output, args.per_word_font):
            raise SystemExit(1)
        return
    if args.command == "export-collection":
        export_collection(args.data, args.collection, args.layer, args.splits.split(","),
                          args.output, args.max_tokens, args.match_shards, args.val_every, args.seed,
                          cap_to_available=args.cap_to_available)
        return
    if not 0 <= args.worker_index < args.num_workers:
        parser.error("require 0 <= worker-index < num-workers")
    size = load_dataset(args.data, verify_images=False)["config"]["size"]
    model_spec = {key: getattr(args, key) for key in (
        "model", "revision", "dtype", "seed", "device", "candidate_batch",
    )}
    if args.init_only:
        from experiments.visual_binding.model import Backend

        processor = Backend.load_processor(args.model, args.revision, size)
        model_spec["processor"] = Backend.describe_processor(processor)
        backend, states_fn = None, None
    else:
        from experiments.visual_binding.collect import backend_from_args

        args.layers = None
        backend = backend_from_args(args, size)
        model_spec["processor"] = backend.processor_spec()
        states_fn = HookedStates()
    collect_dataset(args.data, args.output, backend, states_fn, model_spec,
                    args.visual_layers, args.text_layers, args.per_word_font, args.seed,
                    args.max_groups, num_workers=args.num_workers, worker_index=args.worker_index,
                    init_only=args.init_only)


if __name__ == "__main__":
    main()
