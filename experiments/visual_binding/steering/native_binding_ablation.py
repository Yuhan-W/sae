"""Remove relative spatial query components during ordinary visual binding."""

import gzip
import json

import modal

from experiments.visual_binding.modal_app import gpu_options
from experiments.visual_binding.steering.native_query_translation import OUTPUT, load_fit
from experiments.visual_binding.binding.readout_closure import run_trace
from experiments.visual_binding.steering.rescue_spatial_plane import components
from experiments.visual_binding.binding.selection_readout import READ_ONLY
from experiments.visual_binding.steering.spatial_axes import (
    COLORS_LIST, QUADRANTS, SHAPES, QueryExperiment, questions, render_grid,
)

app = modal.App("visual-binding-native-ablation")
SEED = 20261210


def receiver_scene(index, seed=SEED):
    import numpy as np

    rng = np.random.default_rng([seed, index])
    x, y = QUADRANTS[index % 4]
    slots = ((0, 0), (x, 0), (0, y), (x, y))
    colors = rng.choice(COLORS_LIST, len(slots), replace=False)
    objects = [{"shape": shape, "color": str(color)} for shape, color in zip(rng.permutation(SHAPES), colors)]
    background = str(rng.choice(("#fff", "#f3f3f3", "#e8e8e8")))
    return slots, objects, background


def ablate(exp, runner, masks, center_q, target_q, axes, base_logits, base_trace):
    """Subtract fixed reference deltas from live visual queries in L17–27."""
    import torch

    layers = exp.layers[1:]
    groups = {"all": {layer: exp.heads["all"][layer] for layer in layers}}
    delta = (target_q[:, 1:].double() - center_q[:, 1:].double()).flatten(2)
    coordinates, planar, matched, random = components(delta, axes)
    conditions = {
        "zero": ("q_image_raw_delta", torch.zeros_like(delta)),
        "plane": ("q_image_raw_delta", -planar),
        "matched_residual": ("q_image_raw_delta", -matched),
        "matched_random": ("q_image_raw_delta", -random),
        "full_delta": ("q_image_raw_delta", -delta),
        "center_clamp": ("q_image_raw", center_q[:, 1:].expand_as(target_q[:, 1:])),
    }
    mask = torch.as_tensor(masks, device=exp.backend.device, dtype=torch.float32)

    def pack(logits, trace):
        attention = torch.stack([trace[layer]["attention"] for layer in layers], dim=1)
        return {"logits": logits.tolist(), "attention": (attention @ mask.T).tolist()}

    outcomes = {"base": pack(base_logits, base_trace)}
    for name, (mode, change) in conditions.items():
        change = change.reshape(len(delta), len(layers), *exp.shape).float()
        donor = {layer: {"q_raw": change[:, i, :, None]} for i, layer in enumerate(layers)}
        plan = [(mode, "last", "all", exp.placeholder, donor, "all")]
        logits, trace, _ = run_trace(
            runner, None, [exp.placeholder] * 2, groups, plan=plan, capture=True, capture_attention=True,
        )
        if name == "zero":
            torch.testing.assert_close(logits, base_logits, rtol=0, atol=0)
        outcomes[name] = pack(logits, trace)
    return outcomes, coordinates.tolist()


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(indices, frozen, meta):
    import torch

    exp = QueryExperiment()
    if meta["layers"] != list(exp.layers) or meta["shape"] != [len(exp.layers), *exp.shape]:
        raise ValueError("Frozen fit and receiver query dimensions differ.")
    axes = torch.from_numpy(frozen).to(device=exp.backend.device, dtype=torch.double)
    axes = axes.reshape(len(exp.layers), -1, 2)[1:]
    results = []
    for index in indices:
        slots, objects, background = receiver_scene(index)
        image, mask = render_grid(slots, objects, background)
        runner = exp.runner(image, questions(slots, objects, "shape"))
        logits, trace = exp.trace(runner, record_attention=True)
        q = exp.queries(trace)
        outcomes, coords = ablate(exp, runner, mask, q[:1], q, axes, logits, trace)
        print(f"Scene {index} complete", flush=True)
        results.append({"scene": index, "slots": slots, "objects": objects, "background": background,
                        "coordinates": coords, "conditions": outcomes})
    return results


@app.local_entrypoint()
def main(count: int = 24, label: str = "native-binding-ablation"):
    if count < 4 or count % 4:
        raise ValueError("Use a positive multiple of four to balance quadrants.")
    axes, meta = load_fit()
    jobs = [(list(range(i, min(i + 6, count))), axes, meta) for i in range(0, count, 6)]
    rows = [row for batch in measure.starmap(jobs) for row in batch]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUTPUT / f"{label}.json.gz", "wt") as stream:
        json.dump({**meta, "seed": SEED, "candidates": COLORS_LIST, "rows": rows}, stream)
