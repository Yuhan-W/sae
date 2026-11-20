"""Cross-scene residual interchange with answer-content and same-role controls."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .common import atomic_json, initialize_run, read_json, complete_shard, finish_shard, digest, source_hash, provenance
from .dataset import load_dataset, SHAPES
from .collect import model_arguments, backend_from_args
from .model import Patch


def make_pairs(manifest, seed=20261115, per_split=10):
    if per_split < 1:
        raise ValueError("per_split must be positive.")
    rng = np.random.default_rng(seed)
    pairs, excluded = [], []
    for split in sorted(set(g["split"] for g in manifest["groups"])):
        groups = [g for g in manifest["groups"] if g["split"] == split]
        order = rng.permutation(len(groups))[:per_split]
        for index in order:
            receiver = groups[int(index)]
            shapes = {o["shape"] for o in receiver["scenes"][0]["objects"]}
            possible = [g for g in groups if not shapes.intersection(o["shape"] for o in g["scenes"][0]["objects"])]
            if not possible:
                excluded.append({"group_id": receiver["group_id"], "split": split, "reason": "no_content_disjoint_donor"})
                continue
            donor = possible[int(rng.integers(len(possible)))]
            random_donor = groups[int(rng.integers(len(groups)))]
            random_side = int(rng.integers(2))
            for side in (0, 1):
                pairs.append({"pair_id": f"{receiver['group_id']}_{side}", "split": split,
                              "receiver": receiver["group_id"], "donor": donor["group_id"],
                              "receiver_side": side, "donor_side": 1-side,
                              "random_donor": random_donor["group_id"], "random_side": random_side})
    return {"pairs": pairs, "excluded": excluded, "seed": seed, "per_split": per_split}


def patch_run(data, collection, output, backend, model_spec, seed=20261115, per_split=10, max_pairs=None,
              *, on_checkpoint=None):
    data, collection, output = Path(data), Path(collection), Path(output)
    manifest = load_dataset(data)
    parent = read_json(collection / "run.json")
    config = parent["spec"]["config"]
    environment = provenance()
    if parent["spec"]["runtime"] != {key: environment[key] for key in ("python", "packages")}:
        raise ValueError("Python/package versions differ from collection.")
    if parent["spec"]["source_sha256"] != source_hash():
        raise ValueError("Experiment source changed since collection; use the collected source revision.")
    if digest(config["processor"]) != digest(backend.processor_spec()):
        raise ValueError("Processor differs from collection.")
    if config["dataset_id"] != manifest["dataset_id"] or config["model"] != model_spec:
        raise ValueError("Patching must use the exact collected dataset and model specification.")
    if config["layers"] != backend.layers or digest(config["model_config"]) != digest(backend.model.config.to_dict()):
        raise ValueError("Patching model configuration/layers differ from collection.")
    plan = make_pairs(manifest, seed, per_split)
    run_id = initialize_run(output, {"parent_run": parent["run_id"], "plan": plan, "model": model_spec,
                                     "layers": backend.layers, "candidate_batch": backend.candidate_batch})
    atomic_json(output / "plan.json", plan)
    groups = {g["group_id"]: g for g in manifest["groups"]}
    cache = {}
    def source(group_id):
        if group_id not in cache:
            path = collection / "groups" / group_id
            if not complete_shard(path, parent["run_id"]):
                raise ValueError(f"Missing completed collection group {group_id}; finish collection first.")
            with np.load(path / "base.npz", allow_pickle=False) as stored:
                states = {f"last_{layer}": stored[f"last_{layer}"].copy() for layer in backend.layers}
            cache[group_id] = (states, read_json(path / "behavior.json")["scenes"][0]["queries"])
        return cache[group_id]
    done = 0
    for pair in plan["pairs"]:
        target = output / "pairs" / pair["pair_id"]
        if complete_shard(target, run_id):
            continue
        if max_pairs is not None and done >= max_pairs:
            break
        side = pair["receiver_side"]
        receiver = groups[pair["receiver"]]
        scene = receiver["scenes"][0]
        own_states, own_behavior = source(pair["receiver"])
        donor_states, donor_behavior = source(pair["donor"])
        random_states, random_behavior = source(pair["random_donor"])
        with Image.open(data / scene["image"]) as im:
            inputs = backend.prepare(im.convert("RGB"), [scene["queries"][side]["question"]])
        original = scene["objects"][side]["shape"]
        selection_transfer = scene["objects"][1-side]["shape"]
        controls = [("identity", own_states, side, own_behavior),
                    ("same_scene_opposite_query", own_states, 1-side, own_behavior),
                    ("cross_scene_opposite_role", donor_states, 1-side, donor_behavior),
                    ("cross_scene_same_role", donor_states, side, donor_behavior),
                    ("random_donor", random_states, pair["random_side"], random_behavior)]
        reference = backend.score(inputs, list(SHAPES))
        baseline = dict(zip(reference["candidates"], reference["log_probs"]))
        rows = []
        noop_error = {}
        for layer in backend.layers:
            noop = backend.score(inputs, list(SHAPES), patch=Patch(layer, None))
            noop_error[layer] = max(abs(a-b) for a,b in zip(noop["log_probs"], reference["log_probs"]))
            if noop_error[layer] != 0:
                raise ValueError(f"Matched-forward identity changed candidate scores at layer {layer}.")
            for control, states, query_index, behavior in controls:
                value = torch.from_numpy(states[f"last_{layer}"][query_index:query_index+1])
                scores = backend.score(inputs, list(SHAPES), patch=Patch(layer, value))
                donor_answer = behavior[query_index]["answer"]
                prediction = scores["prediction"]
                labels = {"receiver_original": original, "selection_transfer": selection_transfer,
                          "donor_answer": donor_answer}
                matches = [name for name, answer in labels.items() if prediction == answer]
                mapping = dict(zip(scores["candidates"], scores["log_probs"]))
                rows.append({"layer": layer, "control": control, **scores, "outcome_matches": matches or ["other"],
                             "labels": labels, "both_baselines_correct": bool(reference["prediction"] == original and behavior[query_index]["correct"]),
                             "selection_minus_original": mapping[selection_transfer]-mapping[original],
                             "selection_margin_change": (mapping[selection_transfer]-mapping[original])-(baseline[selection_transfer]-baseline[original]),
                             "max_score_change": max(abs(mapping[c]-baseline[c]) for c in SHAPES)})
        atomic_json(target / "results.json", {**pair, "rows": rows, "matched_baseline": reference,
                                              "matched_noop_max_score_change": noop_error})
        finish_shard(target, run_id, ["results.json"])
        if on_checkpoint is not None:
            on_checkpoint()
        done += 1
        print(f"Completed patch pair {pair['pair_id']}", flush=True)
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-split", type=int, default=10, help="Maximum receiver groups per split, two query directions each")
    parser.add_argument("--max-pairs", type=int)
    model_arguments(parser)
    args = parser.parse_args()
    manifest = load_dataset(args.data)
    backend = backend_from_args(args, manifest["config"]["size"])
    spec = {"name": args.model, "revision": args.revision, "dtype": args.dtype, "device": args.device, "seed": args.seed}
    patch_run(args.data, args.collection, args.output, backend, spec, args.seed, args.per_split, args.max_pairs)

if __name__ == "__main__":
    main()
