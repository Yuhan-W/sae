"""Collect behavior and residual activations, checkpointing complete scene groups."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .common import atomic_json, atomic_npz, initialize_run, complete_shard, finish_shard
from .dataset import load_dataset
from .model import Backend, visual_geometry


def model_arguments(parser):
    parser.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--candidate-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261115)


def backend_from_args(args, size):
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
    return Backend.load(args.model, args.revision, args.device, args.dtype, args.layers, args.candidate_batch, size)


def score_record(query, scored):
    values = dict(zip(scored["candidates"], scored["log_probs"]))
    correct = values[query["answer"]]
    alternatives = [v for c, v in values.items() if c != query["answer"]]
    return {**query, **scored, "correct": scored["prediction"] == query["answer"],
            "correct_margin": correct-max(alternatives),
            "selection_margin": correct-values[query["foil"]] if query["selection_diagnostic"] else None}


def collect(data, output, backend, model_spec, prompt_batch=8, max_groups=None, *, on_checkpoint=None):
    if prompt_batch < 1:
        raise ValueError("prompt_batch must be positive.")
    data, output = Path(data), Path(output)
    manifest = load_dataset(data)
    config = {"dataset_id": manifest["dataset_id"], "model": model_spec,
              "layers": backend.layers, "prompt_batch": prompt_batch,
              "candidate_batch": backend.candidate_batch, "scoring": "sum_answer_tokens_no_eos",
              "model_config": backend.model.config.to_dict(),
              "execution": {"device": str(backend.device), "cuda_version": torch.version.cuda,
                            "gpu_name": torch.cuda.get_device_name(backend.device) if backend.device.type == "cuda" else None},
              "processor": backend.processor_spec()}
    run_id = initialize_run(output, config)
    done = 0
    for group in manifest["groups"]:
        target = output / "groups" / group["group_id"]
        if complete_shard(target, run_id):
            continue
        if max_groups is not None and done >= max_groups:
            break
        target.mkdir(parents=True, exist_ok=True)
        records, filenames = [], []
        for scene in group["scenes"]:
            with Image.open(data / scene["image"]) as source:
                image = source.convert("RGB")
            arrays, scored_rows = {}, []
            for start in range(0, len(scene["queries"]), prompt_batch):
                qs = scene["queries"][start:start+prompt_batch]
                inputs = backend.prepare(image, [q["question"] for q in qs])
                logits, captured = backend.forward(inputs, capture=True, logit_start=-1)
                grids = inputs["image_grid_thw"].cpu().numpy()
                if not np.all(grids == grids[0]):
                    raise ValueError("Unexpected unequal image grids.")
                raw_count = int(np.prod(grids[0]))
                merge = backend.model.config.vision_config.spatial_merge_size
                merged_count = raw_count // merge**2
                expected_size = manifest["config"]["size"]
                patch_size = backend.model.config.vision_config.patch_size
                if tuple(grids[0]) != (1, expected_size//patch_size, expected_size//patch_size):
                    raise ValueError("Processor resized the image unexpectedly; token mapping is invalid.")
                if start == 0:
                    arrays.update(visual_geometry(grids[0], merge, expected_size, scene["objects"], group["radius"]))
                    arrays["grid_thw"] = grids[0]
                    arrays["vision_premerge"] = captured["vision_premerge"][:raw_count]
                    arrays["vision_merged"] = captured["vision_merged"][:merged_count]
                for name, values in captured.items():
                    if name.startswith("last_"):
                        arrays.setdefault(name, []).append(values)
                    elif name.startswith("visual_") and start == 0:
                        # Image tokens precede questions in the causal decoder; do not store eight duplicates.
                        arrays[name] = values[0]
                for j, query in enumerate(qs):
                    active = inputs["attention_mask"][j].bool()
                    single = {"input_ids": inputs["input_ids"][j:j+1, active],
                              "attention_mask": inputs["attention_mask"][j:j+1, active],
                              "pixel_values": inputs["pixel_values"][j*raw_count:(j+1)*raw_count],
                              "image_grid_thw": inputs["image_grid_thw"][j:j+1]}
                    score = backend.score(single, query["candidates"], prefix_logits=logits[j:j+1])
                    scored_rows.append(score_record(query, score))
            arrays = {k: np.concatenate(v, axis=0) if isinstance(v, list) else v for k, v in arrays.items()}
            filename = f"{scene['variant']}.npz"
            atomic_npz(target / filename, **arrays)
            filenames.append(filename)
            records.append({"scene_id": scene["scene_id"], "variant": scene["variant"],
                            "objects": scene["objects"], "contains_heldout_composition": scene["contains_heldout_composition"],
                            "queries": scored_rows})
        atomic_json(target / "behavior.json", {"group_id": group["group_id"], "split": group["split"],
                    "edited_side": group["edited_side"], "scenes": records})
        finish_shard(target, run_id, [*filenames, "behavior.json"])
        if on_checkpoint is not None:
            on_checkpoint()
        done += 1
        print(f"Completed {group['group_id']} ({group['split']}); checkpoint committed", flush=True)
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt-batch", type=int, default=8)
    parser.add_argument("--max-groups", type=int, help="Optional smoke-run limit; resume without this flag")
    model_arguments(parser)
    args = parser.parse_args()
    manifest = load_dataset(args.data)
    backend = backend_from_args(args, manifest["config"]["size"])
    model_spec = {"name": args.model, "revision": args.revision, "dtype": args.dtype,
                  "device": args.device, "seed": args.seed}
    collect(args.data, args.output, backend, model_spec, args.prompt_batch, args.max_groups)

if __name__ == "__main__":
    main()
