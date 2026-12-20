"""Transfer final-token visual queries from a binding rescue to intact side questions."""
import gzip
import hashlib
import json
from pathlib import Path

import modal

from experiments.visual_binding.dataset import COLORS
from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.binding.readout_closure import get_visual, run_trace
from experiments.visual_binding.binding.selection_readout import (
    LATE, READ_ONLY, ROOT, SHAPES, Runner, edit, positions_by_site, stimuli,
)

app = modal.App("visual-binding-clean-query-transfer")


def queries_only(trace, reverse=False):
    return {layer: {key: (state[key][:, :, -1:].flip(0) if reverse else state[key][:, :, -1:]).clone()
                    for key in ("q", "q_raw")}
            for layer, state in trace.items()}


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(limit: int):
    import torch
    from PIL import Image
    from experiments.visual_binding.collect import backend_from_args
    from experiments.visual_binding.dataset import render

    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    cfg = manifest["config"]
    backend = backend_from_args(model_args(cfg["seed"]), cfg["size"])
    blocks = backend.model.model.language_model.layers
    groups = {"all": {layer: list(range(blocks[layer].self_attn.num_heads))
                      for layer in range(LATE + 1, len(blocks))}}
    shape_groups = [g for g in manifest["groups"] if all(
        o["shape"] in SHAPES for s in g["scenes"] if s["variant"] == "base" for o in s["objects"])]
    contexts = []

    for group in shape_groups[:limit]:
        gid = group["group_id"]
        base = next(s for s in group["scenes"] if s["variant"] == "base")
        path = ROOT / "data" / base["image"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == base["image_sha256"]
        with Image.open(path) as image:
            original = image.convert("RGB")
        strict, crossed, _, questions, refs, candidates, labels = stimuli(
            base["objects"], cfg, gid, "shape_color")
        images = [original] + [render(objects, cfg["size"], group["radius"], group["background"])
                               for objects in (strict, crossed)]
        runner = Runner(backend, images, questions, candidates)
        region = torch.ones((1, 1, 1, 256), device=backend.device, dtype=torch.bool)
        fixed = (LATE, get_visual(runner, 1))
        _, noun_source = runner.run(layout=2, record={("res", LATE)})
        noun = edit("res", LATE, positions_by_site(runner, questions, refs)["referent"], noun_source["res", LATE])
        source_logits, trace, _ = run_trace(runner, fixed, [region, region], groups,
                                            text_edit=noun, capture=True)
        contexts.append({"group": group, "strict": strict,
                         "opposite": queries_only(trace), "same": queries_only(trace, reverse=True),
                         "source_logits": source_logits.tolist(), "source_labels": labels,
                         "source_last": runner.inputs_base["input_ids"].shape[-1] - 1})
        print(f"Q captured for {gid}", flush=True)

    rows = []
    for i, context in enumerate(contexts):
        foreign = contexts[(i + 1) % len(contexts)]
        group, strict = context["group"], context["strict"]
        questions = [f"What color is on the {side}? Answer with one word." for side in ("left", "right")]
        occupied = {obj["color"] for c in (context, foreign) for obj in c["strict"]}
        recolors = [color for color in COLORS if color not in occupied][:2]
        assert len(recolors) == 2
        recolored = [{**obj, "color": color} for obj, color in zip(strict, recolors)]
        for layout_name, objects in (("original_palette", strict), ("new_palette", recolored)):
            image = render(objects, cfg["size"], group["radius"], group["background"])
            receiver = Runner(backend, [image], questions, list(COLORS))
            ref, native_trace, _ = run_trace(receiver, None, [region, region], groups, capture=True)
            ordinary_logits = backend.forward(receiver.inputs_base, logit_start=-1)[0][:, -1, receiver.candidates]
            torch.testing.assert_close(ordinary_logits.float().cpu(), ref, rtol=0, atol=0)
            outcomes = {"native": ref.tolist()}
            for name, donor in (("self", queries_only(native_trace)), ("same", context["same"]),
                                ("opposite", context["opposite"]), ("cross_scene", foreign["opposite"])):
                modes = ("q_image_raw", "q_image") if name == "opposite" else ("q_image_raw",)
                for mode in modes:
                    plan = [(mode, "last", "all", region, donor, "all")]
                    scores, _, _ = run_trace(receiver, None, [region, region], groups, plan=plan)
                    outcomes[f"{name}/{mode}"] = scores.tolist()
            assert outcomes["self/q_image_raw"] == outcomes["native"]
            rows.append({"group": group["group_id"], "foreign_group": foreign["group"]["group_id"],
                         "palette": layout_name, "questions": questions, "objects": objects,
                         "source_objects": strict, "foreign_source_objects": foreign["strict"],
                         "source_logits": context["source_logits"], "source_labels": context["source_labels"],
                         "source_last": context["source_last"],
                         "receiver_last": receiver.inputs_base["input_ids"].shape[-1] - 1,
                         "logits": outcomes})
        print(f"Clean transfer tested for {group['group_id']}", flush=True)
    return {"dataset_id": manifest["dataset_id"], "revision": model_args(cfg["seed"]).revision,
            "candidates": list(COLORS), "layers": list(groups["all"]), "rows": rows}


@app.local_entrypoint()
def main(limit: int = 10):
    if not 2 <= limit <= 10:
        raise ValueError("Choose two to ten scenes for cross-scene transfer.")
    result = measure.remote(limit)
    output = Path("output/binding_circuit/clean-query-transfer.json.gz")
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt") as handle:
        json.dump(result, handle)
