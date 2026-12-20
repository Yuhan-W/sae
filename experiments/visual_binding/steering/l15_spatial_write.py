"""Fit and test a two-coordinate edit at the L15 referring word."""

import gzip
import json

import modal

from experiments.visual_binding.modal_app import gpu_options
from experiments.visual_binding.steering.native_binding_ablation import receiver_scene
from experiments.visual_binding.steering.native_query_translation import OUTPUT, load_fit
from experiments.visual_binding.binding.readout_closure import run_trace
from experiments.visual_binding.binding.selection_readout import LATE, READ_ONLY, Runner, edit, positions_by_site, take
from experiments.visual_binding.steering.spatial_axes import (
    COLORS_LIST, SHAPES, QueryExperiment, fit, fit_controls, questions, render_grid,
)

app = modal.App("visual-binding-l15-spatial-write")
SEED = 20261211
FIT_POINTS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
FIXED = ((-1.19, -1.19), (1.19, -1.19), (1.19, 1.19))
SCALES = (0.5, 1.0, 2.0, 4.0)


def collect_fit(exp, count):
    import numpy as np
    import torch

    states, xy, ids = [], [], []
    for index in range(count):
        rng = np.random.default_rng([SEED, 0, index])
        first = SHAPES[index % len(SHAPES)]
        shapes = (first, *rng.permutation([shape for shape in SHAPES if shape != first]))
        objects = [{"shape": str(shape), "color": str(color)}
                   for shape, color in zip(shapes, rng.choice(COLORS_LIST, 4, replace=False))]
        background = str(rng.choice(("#fff", "#f3f3f3", "#e8e8e8")))
        images = [render_grid((point, *FIXED), objects, background)[0] for point in FIT_POINTS]
        prompts = questions(FIT_POINTS, objects, "shape")[:1]
        runner = Runner(exp.backend, images, prompts, list(COLORS_LIST))
        positions = positions_by_site(runner, prompts, [first])["referent"]
        for layout, point in enumerate(FIT_POINTS):
            _, saved = runner.run(layout=layout, record={("res", LATE)})
            states.append(take(saved["res", LATE], positions).flatten(1).float().cpu())
            xy.append(point)
            ids.append(index)
    axes, _ = fit(torch.cat(states), torch.tensor(xy, dtype=torch.float32), torch.tensor(ids))
    return axes


def evaluate(exp, index, split, axes, scales, frozen, final=False):
    import numpy as np
    import torch

    slots, objects, background = receiver_scene(index, SEED + split)
    image, object_mask = render_grid(slots, objects, background)
    mask = torch.as_tensor(object_mask, device=exp.backend.device, dtype=torch.float32)
    n = 3 if final else 2
    prompt = questions(slots, objects, "shape")[0]
    prompts = [prompt] * n
    runner = exp.runner(image, prompts)
    positions = positions_by_site(runner, prompts, [objects[0]["shape"]] * n)["referent"]

    def trace(text_edit=None, plan=()):
        return run_trace(runner, None, [exp.placeholder] * 2, exp.heads, text_edit=text_edit, plan=plan,
                         capture=True, capture_attention=True)

    base_logits, base_trace, base_state = trace()
    base_q = exp.queries(base_trace)
    base_edit = edit("res", LATE, positions, base_state["res", LATE])
    original = base_edit[3]
    steps = torch.tensor(slots[1:n+1], dtype=axes.dtype)
    displacement = steps @ axes.T

    def pack(logits, captured):
        delta = (exp.queries(captured) - base_q).flatten(1).double().cpu()
        coordinates = delta @ torch.linalg.pinv(frozen).T
        averages = torch.stack([captured[layer]["attention"] for layer in exp.layers], dim=1)
        return {"logits": logits.tolist(), "query_coordinates": coordinates.tolist(),
                "attention": (averages @ mask.T).tolist()}

    outcomes = {"base": pack(base_logits, base_trace)}

    def write(name, change):
        values = original.float() + change.reshape_as(original).to(original.device)
        injection = (*base_edit[:3], values.to(original.dtype), None)
        logits, captured, _ = trace(text_edit=injection)
        outcomes[name] = pack(logits, captured)
        return injection, captured

    for scale in scales:
        injection, edited_trace = write(f"plane_{scale:g}", scale * displacement)
    if final:
        _, rank_one, _ = fit_controls(axes)
        control = steps @ rank_one.T
        control *= displacement.norm(dim=-1, keepdim=True) / control.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        write("matched_rank_one", scales[0] * control)

        donor_tokens = []
        for target in range(1, n+1):
            # The donor names the same shape at the new location. Its palette excludes both scored colors.
            rng = np.random.default_rng([SEED, split, index, target])
            excluded = {objects[0]["color"], objects[target]["color"]}
            colors = rng.permutation([color for color in COLORS_LIST if color not in excluded])
            swapped = [dict(obj, color=str(color)) for obj, color in zip(objects, colors)]
            swapped[0]["shape"], swapped[target]["shape"] = swapped[target]["shape"], swapped[0]["shape"]
            donor_image, _ = render_grid(slots, swapped, background)
            donor = exp.runner(donor_image, [prompt])
            _, saved = donor.run(record={("res", LATE)})
            donor_tokens.append(take(saved["res", LATE], positions[:1]))
        full = (*base_edit[:3], torch.cat(donor_tokens), None)
        full_logits, full_trace, _ = trace(full)
        outcomes["full_l15"] = pack(full_logits, full_trace)

        from experiments.visual_binding.steering.rescue_spatial_plane import components

        axes_by_layer = frozen.reshape(len(exp.layers), -1, 2)[1:].to(original.device)
        delta = (exp.queries(edited_trace) - base_q)[:, 1:].flatten(2).double()
        _, planar, off_plane, _ = components(delta, axes_by_layer)
        for name, change in (("subtract_downstream_plane", planar), ("subtract_downstream_matched", off_plane)):
            change = -change.reshape(n, len(exp.layers)-1, *exp.shape).float()
            source = {layer: {"q_raw": change[:, i, :, None]} for i, layer in enumerate(exp.layers[1:])}
            heads = {"all": {layer: exp.heads["all"][layer] for layer in exp.layers[1:]}}
            plan = [("q_image_raw_delta", "last", "all", exp.placeholder, source, "all")]
            logits, captured, _ = run_trace(runner, None, [exp.placeholder] * 2, heads, plan=plan,
                                           text_edit=injection, capture=True, capture_attention=True)
            outcomes[name] = pack(logits, captured)

    return {"scene": index, "slots": slots, "objects": objects, "background": background, "conditions": outcomes}


def choose_scale(rows):
    import numpy as np

    table = {}
    for scale in SCALES:
        hits, margins = [], []
        for row in rows:
            colors = [COLORS_LIST.index(obj["color"]) for obj in row["objects"]]
            logits = np.asarray(row["conditions"][f"plane_{scale:g}"]["logits"])
            hits.extend(logits.argmax(-1) == colors[1:3])
            margins.extend(logits[np.arange(2), colors[1:3]] - logits[:, colors[0]])
        table[scale] = (int(sum(hits)), float(np.mean(margins)))
    return max(table, key=table.get), table


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def fit_and_test(frozen, meta, train, validation, count):
    import torch

    exp = QueryExperiment()
    if meta["layers"] != list(exp.layers) or meta["shape"] != [len(exp.layers), *exp.shape]:
        raise ValueError("Frozen fit and receiver query dimensions differ.")
    frozen = torch.from_numpy(frozen).double()
    axes = collect_fit(exp, train)
    print("L15 fitting complete", flush=True)
    validation_rows = [evaluate(exp, i, 1, axes, SCALES, frozen) for i in range(validation)]
    scale, calibration = choose_scale(validation_rows)
    print(f"Calibration complete; scale={scale}", flush=True)
    rows = []
    for i in range(count):
        rows.append(evaluate(exp, i, 2, axes, (scale,), frozen, final=True))
        print(f"Test scene {i} complete", flush=True)
    return axes.numpy(), {"selected_scale": scale, "calibration": calibration,
                          "validation": validation_rows, "rows": rows}


@app.local_entrypoint()
def main(train: int = 24, validation: int = 8, count: int = 24, label: str = "l15-spatial-write"):
    import numpy as np

    if any(value < 4 or value % 4 for value in (train, validation, count)):
        raise ValueError("Use positive multiples of four.")
    frozen, meta = load_fit()
    axes, data = fit_and_test.remote(frozen, meta, train, validation, count)
    np.save(OUTPUT / f"{label}-axes.npy", axes)
    with gzip.open(OUTPUT / f"{label}.json.gz", "wt") as stream:
        json.dump({**meta, **data, "seed": SEED, "train_groups": train, "candidates": COLORS_LIST}, stream)
