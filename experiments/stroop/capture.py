"""Capture Q2 Stroop residual-stream states into resumable group shards."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.stroop.dataset import COLOR_WORDS, DEFAULT_SPLITS, QUESTIONS
from experiments.stroop.dataset import TOKEN_PX, load_dataset
from experiments.visual_binding.common import (
    atomic_json, atomic_npz, complete_shard, digest, file_hash, finish_shard, initialize_run,
)

LAYERS = tuple(range(0, 28, 3))


def coverage_weights(mask_image, size, token_px=TOKEN_PX) -> np.ndarray:
    """Return the fraction of each merged visual cell covered by glyph ink."""
    if size <= 0 or token_px <= 0 or size % token_px or mask_image.size != (size, size):
        raise ValueError("The square mask must match the image size and tile into visual cells.")
    side = size // token_px
    # Resize in floating point to preserve fractional mask values such as half coverage.
    cells = mask_image.convert("F").resize((side, side), Image.Resampling.BOX)
    return np.asarray(cells, dtype=np.float32).ravel() / 255


def site_positions(input_ids: list[int], image_token_id, color_token_id: int | None,
                   *, n_image_tokens=(448 // TOKEN_PX) ** 2) -> dict:
    image = [index for index, token in enumerate(input_ids) if token == image_token_id]
    if len(image) != n_image_tokens or not image:
        raise ValueError(f"Expected {n_image_tokens} image tokens, found {len(image)}.")
    task = None
    if color_token_id is not None:
        matches = [index for index, token in enumerate(input_ids) if token == color_token_id]
        if len(matches) != 1:
            raise ValueError(f'Expected one " color" token, found {len(matches)}.')
        task = matches[0]
    return {"image": image, "b": task, "c": len(input_ids) - 1}


def pool_sites(hidden: dict[int, np.ndarray], positions, weights) -> dict[str, np.ndarray]:
    if len(positions["image"]) != len(weights):
        raise ValueError("Image token count does not match the coverage grid.")
    total = weights.sum()
    if total <= 0:
        raise ValueError("The glyph mask has no coverage.")
    pooled = {}
    for layer, states in hidden.items():
        pooled[f"a_L{layer}"] = (weights @ states[positions["image"]]) / total
        if positions["b"] is not None:
            pooled[f"b_L{layer}"] = states[positions["b"]]
        pooled[f"c_L{layer}"] = states[positions["c"]]
    return pooled


class HookedStates:
    """Read the first batch row from the requested decoder block outputs."""

    def __call__(self, backend, image, prompt, layers):
        import torch

        inputs = backend.prepare(image, [prompt])
        blocks = backend.model.model.language_model.layers
        states, handles = {}, []

        def block_hook(layer):
            def save_state(_module, _args, output):
                state = output[0] if isinstance(output, tuple) else output
                states[layer] = state[0].detach().to("cpu", torch.float32, copy=True).numpy()

            return save_state

        try:
            for layer in layers:
                handles.append(blocks[layer].register_forward_hook(block_hook(layer)))
            backend.forward(inputs, logit_start=-1)
        finally:
            for handle in handles:
                handle.remove()
        return inputs["input_ids"][0].tolist(), states


def _capture_group(data, group, size, backend, states_fn, layers, color_token_id):
    with Image.open(data / group["mask"]) as mask:
        weights = coverage_weights(mask, size)
    image_token_id = backend.model.config.image_token_id
    variants = {variant["variant"]: variant for variant in group["variants"]}
    arrays = defaultdict(list)
    prompt_positions = {}
    max_diff = 0.0
    for ink in COLOR_WORDS:
        with Image.open(data / variants[ink]["image"]) as source, source.convert("RGB") as image:
            for question, prompts in QUESTIONS.items():
                for template, prompt in enumerate(prompts):
                    label = f"{question}_t{template}"
                    input_ids, hidden = states_fn(backend, image, prompt, layers)
                    if any(not np.isfinite(states).all() for states in hidden.values()):
                        raise ValueError(f"Non-finite activation in {group['group_id']} for {ink} {label}.")
                    positions = site_positions(input_ids, image_token_id,
                                               color_token_id if question == "ink" else None,
                                               n_image_tokens=len(weights))
                    indices = positions["image"]
                    recorded = {"b": positions["b"], "c": positions["c"],
                                "image_first": indices[0], "image_last": indices[-1]}
                    if prompt_positions.setdefault(label, recorded) != recorded:
                        raise ValueError(f"Token positions changed across inks for {label}.")
                    pooled = pool_sites(hidden, positions, weights)
                    if any(not np.isfinite(vector).all() for vector in pooled.values()):
                        raise ValueError(f"Non-finite pooled activation in {group['group_id']} for "
                                         f"{ink} {label}.")
                    for layer in layers:
                        key = f"a_L{layer}"
                        if label == "ink_t0":
                            arrays[key].append(pooled[key])
                        else:
                            delta = np.subtract(pooled[key], arrays[key][-1], dtype=np.float64)
                            max_diff = max(max_diff, float(np.max(np.abs(delta))))
                        if question == "ink":
                            arrays[f"b_{label}_L{layer}"].append(pooled[f"b_L{layer}"])
                        arrays[f"c_{label}_L{layer}"].append(pooled[f"c_L{layer}"])
    meta = {key: group[key] for key in ("group_id", "split", "word", "word_type", "font")}
    meta.update(inks=list(COLOR_WORDS), coverage_sum=float(weights.sum()),
                n_glyph_tokens=int(np.count_nonzero(weights > 0)),
                n_background_tokens=int(np.count_nonzero(weights == 0)),
                positions=prompt_positions, site_a_max_abs_diff=max_diff)
    return {key: np.asarray(values, dtype=np.float32) for key, values in arrays.items()}, meta


def capture_dataset(data, output, backend, states_fn, model_spec, splits, layers,
                    max_groups=None) -> str:
    data, output = Path(data), Path(output)
    manifest = load_dataset(data)
    splits, layers = list(splits), list(layers)
    if not layers or min(layers) < 0 or len(layers) != len(set(layers)):
        raise ValueError("Capture layers must be nonnegative and unique.")
    unknown = set(splits) - set(manifest["config"]["splits"])
    if unknown:
        raise ValueError(f"Splits absent from dataset: {', '.join(sorted(unknown))}")
    groups = [group for group in manifest["groups"] if group["split"] in splits]
    if not groups:
        raise ValueError("No groups for the selected splits.")
    source = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    config = {"dataset_id": manifest["dataset_id"], "splits": splits, "layers": layers,
              "model": model_spec, "prompts": QUESTIONS, "sites": ["a", "b", "c"],
              "stroop_source_sha256": digest(source)}
    run_id = initialize_run(output, config)
    color_ids = backend.processor.tokenizer.encode(" color", add_special_tokens=False)
    if len(color_ids) != 1:
        raise ValueError('The task word " color" must encode to one token.')

    done = 0
    for group in groups:
        if max_groups is not None and done >= max_groups:
            break
        folder = output / "groups" / group["group_id"]
        if complete_shard(folder, run_id):
            continue
        arrays, meta = _capture_group(data, group, manifest["config"]["size"], backend,
                                      states_fn, layers, color_ids[0])
        atomic_npz(folder / "acts.npz", **arrays)
        atomic_json(folder / "meta.json", meta)
        finish_shard(folder, run_id, ["acts.npz", "meta.json"])
        done += 1
        if done % 10 == 0:
            print(f"{done}/{len(groups)} groups", flush=True)
    return run_id


def _capture(args):
    from experiments.visual_binding.collect import backend_from_args

    size = load_dataset(args.data, verify_images=False)["config"]["size"]
    backend = backend_from_args(args, size)
    model_spec = {"model": args.model, "revision": args.revision, "dtype": args.dtype,
                  "seed": args.seed, "device": args.device, "layers": args.layers,
                  "candidate_batch": args.candidate_batch, "processor": backend.processor_spec()}
    capture_dataset(args.data, args.output, backend, HookedStates(), model_spec,
                    args.splits.split(","), args.capture_layers, args.max_groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--splits", default=",".join(DEFAULT_SPLITS))
    parser.add_argument("--capture-layers", type=lambda value: tuple(map(int, value.split(","))),
                        default=LAYERS)
    parser.add_argument("--max-groups", type=int)
    parser.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--candidate-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261115)
    _capture(parser.parse_args())


if __name__ == "__main__":
    main()
