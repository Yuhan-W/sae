"""Q1 phase A: text-token site x layer interchange from donor to receiver prompts."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .collect import backend_from_args
from .common import atomic_json, initialize_run, read_json
from .dataset import SHAPES
from .model import Patch
from .selection_pairs import load_pairs

SITES = ("position", "final")
CONDITIONS = ("cross_query", "same_query", "identity", "random_matched", "swapped_site")
DEFAULT_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27)
POSITION_WORDS = ("left", "right")


def parse_list(text, cast=str) -> list:
    items = [cast(item) for item in (part.strip() for part in text.split(",")) if item]
    if not items:
        raise ValueError("Expected a non-empty comma-separated list.")
    return items


def locate_word(tokenizer, input_ids, word) -> int:
    sequences = {tuple(tokenizer.encode(text, add_special_tokens=False))
                 for text in (word, " " + word)}
    ids = input_ids.tolist()
    sites = {start + len(seq) - 1 for seq in sequences if seq
             for start in range(len(ids) - len(seq) + 1)
             if tuple(ids[start:start + len(seq)]) == seq}
    if len(sites) != 1:
        raise ValueError(f"Position word {word!r} found {len(sites)} times")
    return sites.pop()


def capture_sites(backend, inputs, layers, positions: dict[str, int]) -> dict[tuple[str, int], torch.Tensor]:
    saved, handles = {}, []
    blocks = backend.model.model.language_model.layers

    def block_hook(layer):
        def callback(module, args, output):
            state = output[0] if isinstance(output, tuple) else output
            for site, position in positions.items():
                saved[site, layer] = state[0, position].detach().clone().unsqueeze(0)
        return callback

    try:
        for layer in layers:
            handles.append(blocks[layer].register_forward_hook(block_hook(layer)))
        backend.forward(inputs, logit_start=-1)
    finally:
        for handle in handles:
            handle.remove()
    return saved


def sweep(data, output, backend, model_spec, layers, sites=SITES, conditions=CONDITIONS,
          split="all", groups_limit=None, seed=20261130) -> str:
    data, output = Path(data), Path(output)
    manifest = load_pairs(data)
    layers, sites, conditions = list(layers), list(sites), list(conditions)
    depth = len(backend.model.model.language_model.layers)
    if any(layer not in range(depth) for layer in layers):
        raise ValueError("Invalid zero-based language-model block index.")
    if not set(sites).issubset(SITES):
        raise ValueError("Invalid patch site.")
    if not set(conditions).issubset(CONDITIONS):
        raise ValueError("Invalid patch condition.")
    if split not in ("all", "dev", "test"):
        raise ValueError("Invalid split.")
    config = {"dataset_id": manifest["dataset_id"], "model": model_spec,
              "layers": layers, "sites": sites, "conditions": conditions, "split": split,
              "groups_limit": groups_limit, "seed": seed, "candidate_batch": backend.candidate_batch,
              "scoring": "sum_answer_tokens_no_eos"}
    run_id = initialize_run(output, config)
    groups = [group for group in manifest["groups"] if split in ("all", group["split"])]
    tokenizer = backend.processor.tokenizer
    shapes = list(SHAPES)
    for group in groups[:groups_limit]:
        group_id = group["group_id"]
        target = output / "groups" / f"{group_id}.json"
        if target.exists():
            if read_json(target).get("run_id") == run_id:
                continue
            raise ValueError(f"Mismatched group file: {target}")

        images = {}
        for role in ("receiver", "donor"):
            with Image.open(data / group[role]["image"]) as source:
                images[role] = source.convert("RGB")
        queries = {(query["role"], query["template"]): query for query in group["queries"]}
        candidates = group["candidates"]
        outcomes = {shape: label for label, shape in candidates.items()}
        group_index = int(group_id[1:])
        baselines, rows = {}, []
        for template in (0, 1):
            rq, dq = queries["receiver", template], queries["donor", template]
            prompts = {
                "receiver": backend.prepare(images["receiver"], [rq["question"]]),
                "donor": backend.prepare(images["donor"], [dq["question"]]),
                "donor_same_query": backend.prepare(images["donor"], [rq["question"]]),
            }
            answers = {"receiver": rq["answer"], "donor": dq["answer"],
                       "donor_same_query": candidates["donor_left"]}
            left, right = POSITION_WORDS
            positions, states, baseline = {}, {}, {}
            for role, inputs in prompts.items():
                word = right if role == "donor" else left
                positions[role] = {
                    "position": locate_word(tokenizer, inputs["input_ids"][0], word),
                    "final": inputs["input_ids"].shape[1] - 1,
                }
                states[role] = capture_sites(backend, inputs, layers, positions[role])
                scored = backend.score(inputs, shapes)
                baseline[role] = {"log_probs": scored["log_probs"], "prediction": scored["prediction"],
                                  "correct": scored["prediction"] == answers[role]}
            baselines[str(template)] = {**baseline, "positions": positions}

            receiver_scores = baseline["receiver"]["log_probs"]
            for site in sites:
                position = positions["receiver"][site]
                other_site = "final" if site == "position" else "position"
                for layer in layers:
                    key = (site, layer)
                    for condition in conditions:
                        if condition == "cross_query":
                            values = states["donor"][key]
                        elif condition == "same_query":
                            values = states["donor_same_query"][key]
                        elif condition == "identity":
                            values = None
                        elif condition == "random_matched":
                            receiver = states["receiver"][key].float()
                            edit = states["donor"][key].float() - receiver
                            rng = np.random.default_rng([seed, group_index, template, SITES.index(site), layer])
                            random = rng.standard_normal(receiver.shape[-1])
                            edit_norm = edit.norm().item()
                            if edit_norm == 0.0:
                                random.fill(0)
                            else:
                                random *= edit_norm / np.linalg.norm(random)
                            values = receiver + torch.as_tensor(random, dtype=torch.float32, device=receiver.device)
                        else:  # swapped_site
                            values = states["donor"][other_site, layer]
                        scored = backend.score(prompts["receiver"], shapes, patch=Patch(layer, values),
                                               patch_position=position)
                        log_probs = scored["log_probs"]
                        prediction = scored["prediction"]
                        max_change = max(abs(after - before) for after, before in zip(log_probs, receiver_scores))
                        if condition == "identity" and max_change != 0.0:
                            raise ValueError("Identity patch changed receiver scores")
                        scores_by_shape = dict(zip(shapes, log_probs))
                        rows.append({"group_id": group_id, "split": group["split"], "template": template,
                                     "condition": condition, "site": site, "layer": layer, "position": position,
                                     "logp": {label: scores_by_shape[shape] for label, shape in candidates.items()},
                                     "log_probs": log_probs, "prediction": prediction,
                                     "outcome": outcomes.get(prediction, "other"), "max_score_change": max_change})

        atomic_json(target, {"run_id": run_id, "group_id": group_id, "split": group["split"],
                             "candidates": candidates, "baselines": baselines, "rows": rows})
        print(f"Completed {group_id}", flush=True)
    return run_id


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", default=",".join(map(str, DEFAULT_LAYERS)),
                        type=lambda text: parse_list(text, int))
    parser.add_argument("--sites", default=",".join(SITES), type=parse_list)
    parser.add_argument("--conditions", default=",".join(CONDITIONS), type=parse_list)
    parser.add_argument("--groups-limit", type=int)
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--candidate-batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    manifest = load_pairs(args.data)
    backend = backend_from_args(args, manifest["config"]["size"])
    model_spec = {"name": args.model, "revision": args.revision, "dtype": args.dtype,
                  "device": args.device, "seed": args.seed}
    sweep(args.data, args.output, backend, model_spec, args.layers, sites=args.sites,
          conditions=args.conditions, split=args.split, groups_limit=args.groups_limit, seed=args.seed)


if __name__ == "__main__":
    main()
