"""Interchange queries between unpatched side and object questions."""
import gzip
import json
from pathlib import Path

import modal

from experiments.visual_binding.binding.clean_query_transfer import queries_only
from experiments.visual_binding.dataset import COLORS, render
from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.binding.readout_closure import run_trace
from experiments.visual_binding.binding.selection_readout import LATE, READ_ONLY, ROOT, SHAPES, Runner, stimuli

app = modal.App("visual-binding-ordinary-query-transfer")
TASKS = ("side", "shape")


def prompts(objects, task, word_instruction):
    if task == "side":
        questions = [f"What color is on the {side}?" for side in ("left", "right")]
    else:
        questions = [f"What color is the {obj['shape']}?" for obj in objects]
    suffix = " Answer with one word." if word_instruction else ""
    return [question + suffix for question in questions]


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(limit: int, word_instruction: bool):
    import torch
    from experiments.visual_binding.collect import backend_from_args

    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    cfg = manifest["config"]
    backend = backend_from_args(model_args(cfg["seed"]), cfg["size"])
    blocks = backend.model.model.language_model.layers
    heads = {"all": {layer: list(range(blocks[layer].self_attn.num_heads))
                     for layer in range(LATE+1, len(blocks))}}
    placeholder = torch.ones((1, 1, 1, 256), device=backend.device, dtype=torch.bool)
    masks = [placeholder, placeholder]
    colors = list(COLORS)
    contexts = []
    scenes = [
        (g, next(s["objects"] for s in g["scenes"] if s["variant"] == "base"))
        for g in manifest["groups"]
    ]
    eligible = [(g, objects) for g, objects in scenes if all(obj["shape"] in SHAPES for obj in objects)]

    def clean_trace(group, objects, task):
        questions = prompts(objects, task, word_instruction)
        image = render(objects, cfg["size"], group["radius"], group["background"])
        runner = Runner(backend, [image], questions, colors)
        logits, trace, _ = run_trace(runner, None, masks, heads, capture=True)
        direct = backend.forward(runner.inputs_base, logit_start=-1)[0][:, -1, runner.candidates]
        torch.testing.assert_close(direct.float().cpu(), logits, rtol=0, atol=0)
        return runner, trace, logits

    for group, base in eligible[:limit]:
        gid = group["group_id"]
        strict, *_ = stimuli(base, cfg, gid, "shape_color")
        donors = {}
        for task in TASKS:
            runner, trace, logits = clean_trace(group, strict, task)
            donors[task] = {"same": queries_only(trace), "opposite": queries_only(trace, reverse=True),
                            "baseline": logits.tolist(), "questions": prompts(strict, task, word_instruction),
                            "last_position": runner.inputs_base["input_ids"].shape[-1]-1}
        contexts.append({"group": group, "objects": strict, "donors": donors})
        print(f"Captured native queries for {gid}", flush=True)

    rows = []
    for i, context in enumerate(contexts):
        foreign = contexts[(i + 1) % len(contexts)]
        group, strict = context["group"], context["objects"]
        donor_scenes = {"same_scene": context, "cross_scene": foreign}
        blocked = {obj["color"] for source in donor_scenes.values() for obj in source["objects"]}
        new_colors = [color for color in colors if color not in blocked][:2]
        assert len(new_colors) == 2
        recolored = [{**obj, "color": color} for obj, color in zip(strict, new_colors)]
        for palette, objects in (("original", strict), ("disjoint", recolored)):
            for target_task in TASKS:
                runner, native_trace, logits = clean_trace(group, objects, target_task)
                outcomes = {"native": logits.tolist()}

                def transfer(source):
                    plan = [("q_image_raw", "last", "all", placeholder, source, "all")]
                    return run_trace(runner, None, masks, heads, plan=plan)[0].tolist()

                outcomes["self"] = transfer(queries_only(native_trace))
                assert outcomes["native"] == outcomes["self"]
                for scope, source_context in donor_scenes.items():
                    for source_task in TASKS:
                        for target in ("same", "opposite"):
                            source = source_context["donors"][source_task][target]
                            outcomes[f"{scope}/{source_task}/{target}"] = transfer(source)
                rows.append({"group": group["group_id"], "foreign_group": foreign["group"]["group_id"],
                             "palette": palette, "receiver_task": target_task, "objects": objects,
                             "questions": prompts(objects, target_task, word_instruction),
                             "last_position": runner.inputs_base["input_ids"].shape[-1]-1,
                             "logits": outcomes})
        print(f"Tested clean query transfer for {group['group_id']}", flush=True)
    metadata = [{"group": context["group"]["group_id"], "objects": context["objects"],
                 "tasks": {task: {key: values[key] for key in ("questions", "baseline", "last_position")}
                           for task, values in context["donors"].items()}}
                for context in contexts]
    return {"dataset_id": manifest["dataset_id"], "revision": model_args(cfg["seed"]).revision,
            "candidates": colors, "word_instruction": word_instruction, "layers": list(heads["all"]), "sources": metadata, "rows": rows}


@app.local_entrypoint()
def main(limit: int = 10, word_instruction: bool = False):
    if not 2 <= limit <= 10:
        raise ValueError("Choose two to ten scenes for cross-scene transfer.")
    result = measure.remote(limit, word_instruction)
    label = "ordinary-query-transfer-word" if word_instruction else "ordinary-query-transfer"
    output = Path("output/binding_circuit") / f"{label}.json.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt") as handle:
        json.dump(result, handle)
