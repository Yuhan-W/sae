"""Collect question-token residuals for training text-token SAEs (Q1 phase B)."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .collect import backend_from_args
from .common import atomic_npz, complete_shard, finish_shard, initialize_run
from .dataset import SIDES, queries
from .selection_pairs import load_pairs
from .selection_sweep import locate_word, parse_list


ROLES = ("donor", "receiver")
FIELDS = ("group_index", "image_role", "side", "template", "offset_from_end",
          "is_position_word", "is_final", "token_id")


def question_span(input_ids_1d, vision_end_id) -> tuple[int, int]:
    """Return the inclusive span after the image through the final prompt token."""
    positions = (input_ids_1d == vision_end_id).nonzero()
    if len(positions) != 1:
        raise ValueError("Expected exactly one vision-end token")
    start, end = int(positions[0, 0]) + 1, len(input_ids_1d) - 1
    if start > end:
        raise ValueError("Expected at least one token after the vision-end token")
    return start, end


def capture_tokens(backend, inputs, layers, start, end) -> dict[int, np.ndarray]:
    """Capture one prompt's residual vectors at the requested layers."""
    blocks = backend.model.model.language_model.layers
    saved, handles = {}, []

    def block_hook(layer):
        def callback(module, args, output):
            state = output[0] if isinstance(output, tuple) else output
            saved[layer] = state[0, start:end + 1].detach().float().cpu().numpy()
        return callback

    try:
        for layer in layers:
            handles.append(blocks[layer].register_forward_hook(block_hook(layer)))
        backend.forward(inputs, logit_start=-1)
    finally:
        for handle in handles:
            handle.remove()
    return saved


def collect_text(data, output, backend, model_spec, layers, groups_limit=None,
                 shard_size=25, split="all") -> str:
    """Collect question-token residuals in resumable, group-aligned shards."""
    data, output = Path(data), Path(output)
    manifest = load_pairs(data)
    layers = list(layers)
    depth = len(backend.model.model.language_model.layers)
    if any(layer not in range(depth) for layer in layers):
        raise ValueError(f"Layers must be in range(0, {depth})")
    if shard_size < 1:
        raise ValueError("shard_size must be at least 1")
    if split not in ("all", "dev", "test"):
        raise ValueError(f"Unknown split: {split}")

    config = {
        "dataset_id": manifest["dataset_id"], "model": model_spec, "layers": layers,
        "shard_size": shard_size, "split": split, "groups_limit": groups_limit,
        "span": "after_vision_end_to_final_prompt_token", "dtype_saved": "float16",
    }
    run_id = initialize_run(output, config)
    groups = [group for group in manifest["groups"] if split == "all" or group["split"] == split]
    groups = groups[:groups_limit]
    vision_end_id = backend.model.config.vision_end_token_id
    tokenizer = backend.processor.tokenizer
    metadata_dtype = np.dtype(list(zip(
        FIELDS, (np.int32, np.int8, np.int8, np.int8, np.int16, np.bool_, np.bool_, np.int32),
    )))
    for j, first in enumerate(range(0, len(groups), shard_size)):
        target = output / "shards" / f"s{j:05d}"
        if complete_shard(target, run_id):
            continue
        rows = []
        residuals = {layer: [] for layer in layers}
        for group in groups[first:first + shard_size]:
            group_index = int(group["group_id"][1:])
            for role_index, role in enumerate(ROLES):
                scene = group[role]
                with Image.open(data / scene["image"]) as source:
                    image = source.convert("RGB")
                for side in (0, 1):
                    for template in (0, 1):
                        question = next(
                            row["question"] for row in queries(scene["objects"], template)
                            if row["family"] == "position_shape" and row["target_side"] == side
                        )
                        inputs = backend.prepare(image, [question])
                        ids = inputs["input_ids"][0]
                        start, end = question_span(ids, vision_end_id)
                        pos = locate_word(tokenizer, ids, SIDES[side])
                        if not start <= pos <= end:
                            raise ValueError("Position word is outside the question span")
                        captured = capture_tokens(backend, inputs, layers, start, end)
                        for layer, states in captured.items():
                            residuals[layer].append(states)
                        rows.extend(
                            (group_index, role_index, side, template, end - t,
                             t == pos, t == end, token_id)
                            for t, token_id in enumerate(ids[start:end + 1].tolist(), start)
                        )

        records = np.array(rows, dtype=metadata_dtype)
        metadata = {field: records[field] for field in FIELDS}
        filenames = []
        for layer, batches in residuals.items():
            filename = f"layer_{layer}.npz"
            atomic_npz(target / filename, h=np.concatenate(batches).astype(np.float16), **metadata)
            filenames.append(filename)
        finish_shard(target, run_id, filenames)
        print(f"Completed shard {j} ({len(rows)} tokens)")
    return run_id


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", required=True, type=lambda text: parse_list(text, int))
    parser.add_argument("--groups-limit", type=int)
    parser.add_argument("--shard-size", type=int, default=25)
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--candidate-batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    manifest = load_pairs(args.data)
    backend = backend_from_args(args, manifest["config"]["size"])
    model_spec = {"name": args.model, "revision": args.revision, "dtype": args.dtype,
                  "device": args.device, "seed": args.seed}
    collect_text(args.data, args.output, backend, model_spec, args.layers,
                 groups_limit=args.groups_limit, shard_size=args.shard_size, split=args.split)


if __name__ == "__main__":
    main()
