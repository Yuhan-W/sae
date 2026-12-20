"""Localize the frozen spatial edit and test the complete native orthogonal complement."""

import gzip
import json
from pathlib import Path

import modal

from experiments.visual_binding.modal_app import gpu_options
from experiments.visual_binding.steering.native_query_translation import OUTPUT, load_fit, measure_transfer, transfer_jobs
from experiments.visual_binding.binding.readout_closure import run_trace
from experiments.visual_binding.binding.selection_readout import READ_ONLY
from experiments.visual_binding.steering.spatial_axes import COLORS_LIST, QueryExperiment, questions, render_grid
from experiments.visual_binding.steering.spatial_axes_generalization import layout, scene

app = modal.App("visual-binding-spatial-plane-diagnostics")
SEED = 20261212
WINDOW = (18, 24)
BUDGETS = (10, 25)
RANDOM_REPEATS = 3
TRANSFER_ROOT = OUTPUT / "native-query-translation"


def head_design(axes, layers, shape):
    import numpy as np

    blocks = axes.reshape(*shape, 2)
    energy = np.square(blocks.astype(np.float64)).sum(axis=2)
    energy /= energy.sum(axis=(0, 1), keepdims=True)
    ranking = np.argsort(-energy.mean(axis=-1).ravel(), kind="stable")
    window = (np.asarray(layers) >= WINDOW[0]) & (np.asarray(layers) <= WINDOW[1])
    window = np.broadcast_to(window[:, None], energy.shape[:2])
    masks = {"full": np.ones_like(window), "window": window, "outside": ~window}
    rng = np.random.default_rng(SEED)
    for budget in BUDGETS:
        count = round(len(ranking) * budget / 100)
        top = np.zeros(len(ranking), dtype=bool)
        top[ranking[:count]] = True
        top = top.reshape(window.shape)
        masks[f"top_{budget}"] = top
        for replicate in range(RANDOM_REPEATS):
            random = np.zeros_like(window)
            for layer_index, size in enumerate(top.sum(axis=1)):
                random[layer_index, rng.choice(top.shape[1], int(size), replace=False)] = True
            masks[f"random_{budget}_{replicate + 1}"] = random
    return energy, masks


def measure_steering(exp, axes, masks, scale):
    import numpy as np
    import torch

    axes = axes.reshape(len(exp.layers), *exp.shape, 2)
    condition_names = list(masks)
    active_heads = np.stack([masks[name] for name in condition_names]).repeat(3, axis=0)
    # The zero edit uses the existing self-Q check. Other rows replace only enabled heads.
    active_heads = np.concatenate((np.ones_like(active_heads[:1]), active_heads))
    active_heads = torch.as_tensor(active_heads, device=exp.backend.device)
    rows = []
    for index in range(24):
        slots = layout(index, "reference")
        objects, background = scene(index)
        image, spatial = render_grid(slots, objects, background)
        prompt = questions(slots, objects, "shape")[0]
        steps = np.asarray(slots[1:]) - slots[0]
        delta = scale * np.einsum("tc,lhfc->tlhf", steps, axes)
        all_deltas = np.concatenate([delta * masks[name][None, :, :, None] for name in condition_names])
        runner = exp.runner(image, [prompt] * (len(all_deltas) + 1))
        baseline, trace = exp.trace(runner)
        source = exp.queries(trace)
        source[1:] += torch.from_numpy(all_deltas).to(source)
        donor = exp.source(source)
        for layer_index, layer in enumerate(exp.layers):
            donor[layer]["head_mask"] = active_heads[:, layer_index]
        plan = [("q_image_raw", "last", "all", exp.placeholder, donor, "all")]
        scores, trace, _ = run_trace(runner, None, [exp.placeholder] * 2, exp.heads, plan=plan,
                                     capture=True, capture_attention=True)
        torch.testing.assert_close(scores[0], baseline[0], rtol=0, atol=0)
        masks_tensor = torch.as_tensor(spatial, device=source.device, dtype=torch.float32)
        attention = torch.stack([trace[layer]["attention"] for layer in exp.layers], dim=1)
        masses = (attention @ masks_tensor.T).mean(dim=1)
        rows.append({"scene": index, "slots": slots, "objects": objects, "background": background,
                     "baseline_logits": scores[0].tolist(), "baseline_attention": masses[0].tolist(),
                     "logits": scores[1:].reshape(len(masks), 3, -1).tolist(),
                     "attention": masses[1:].reshape(len(masks), 3, -1).tolist()})
        print(f"Steering scene {index + 1}/24", flush=True)
    return {"conditions": condition_names, "rows": rows}


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(axes, masks, meta, jobs):
    exp = QueryExperiment()
    if tuple(meta["layers"]) != exp.layers or tuple(meta["shape"]) != (len(exp.layers), *exp.shape):
        raise ValueError("Frozen fit and query layout differ.")
    steering = measure_steering(exp, axes, masks, meta["steering_scale"])
    receiver_results = []
    for start in range(0, len(jobs), 8):
        receiver_results.extend(measure_transfer(exp, jobs[start:start+8], meta["layers"], meta["shape"]))
        print(f"Transfer {len(receiver_results)}/{len(jobs)}", flush=True)
    return steering, receiver_results


@app.local_entrypoint()
def main(label: str = "spatial-plane-diagnostics"):
    import numpy as np

    axes, meta = load_fit()
    _, masks = head_design(axes, meta["layers"], meta["shape"])
    transfer_meta, jobs = transfer_jobs(TRANSFER_ROOT, include_orthogonal=True)
    if any(meta[key] != transfer_meta[key] for key in ("fit_sha256", "revision", "layers", "shape")):
        raise ValueError("The transfer archive uses a different frozen query plane.")
    archived = json.loads((TRANSFER_ROOT / "transfer.json").read_text())
    steering, transfer = measure.remote(axes, masks, meta, jobs)
    path = Path(OUTPUT) / f"{label}.json.gz"
    with gzip.open(path, "wt") as stream:
        json.dump({**meta, "seed": SEED, "steering": steering, "masks": {k: v.tolist() for k, v in masks.items()},
                   "candidates": COLORS_LIST,
                   "transfer": {"conditions": [*archived["conditions"], "orthogonal_native_delta"],
                                "rows": transfer}}, stream)
