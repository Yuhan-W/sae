"""Transfer Kang-style spatial IDs into a frozen visual-query routing assay."""
import gzip
import hashlib
import json
from pathlib import Path

import modal

from experiments.visual_binding.steering.l15_spatial_write import SCALES, choose_scale
from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.steering.native_binding_ablation import receiver_scene
from experiments.visual_binding.steering.native_query_translation import OUTPUT, load_fit
from experiments.visual_binding.binding.readout_closure import run_trace
from experiments.visual_binding.steering.rescue_spatial_plane import components
from experiments.visual_binding.binding.selection_readout import LATE, READ_ONLY, Runner, edit, positions_by_site, take
from experiments.visual_binding.steering.spatial_axes import COLORS_LIST, SHAPES, QueryExperiment, questions, render_grid

app = modal.App("visual-binding-spatial-id-bridge")
SEED = 20261214
GRID = (-1, -1/3, 1/3, 1)


def extract(exp):
    import numpy as np
    import torch

    states, manifest = [], []
    for i in range(24):
        rng = np.random.default_rng([SEED, i])
        obj = dict(shape=SHAPES[i % 4], color=str(rng.choice(COLORS_LIST)))
        bg = str(rng.choice(["#fff", "#f3f3f3", "#e8e8e8"]))
        prompt = f"Is there a {obj['shape']}?"
        images = [render_grid([(x, y)], [obj], bg, grid=False)[0] for y in GRID for x in GRID]
        runner = Runner(exp.backend, images, [prompt], list(COLORS_LIST))
        pos = positions_by_site(runner, [prompt], [obj["shape"]])["referent"][:, -1:]
        group = []
        for j in range(16):
            _, saved = runner.run(layout=j, record={("res", LATE)})
            group.append(take(saved["res", LATE], pos).flatten().float().cpu())
        states.append(torch.stack(group).reshape(4, 4, -1))
        manifest.append(dict(**obj, background=bg, prompt=prompt))
    states = torch.stack(states)
    # Kang et al., Eqs. 2-4. Six equally weighted exemplars per shape.
    ids = (states - states.mean((1, 2), keepdim=True)).mean(0)
    return states, ids, manifest


def contrast(ids, x, y):
    """Interpolate only the missing zero coordinates on the even grid."""
    def indices(v):
        return {-1: [0], 0: [1, 2], 1: [3]}[v]
    return ids[indices(y)][:, indices(x)].mean((0, 1)) - ids[1:3, 1:3].mean((0, 1))


def evaluate(exp, ids, axes, i, scale=None):
    import torch

    test = scale is not None
    n = 3 if test else 2
    slots, objects, bg = receiver_scene(i, SEED + (2 if test else 1))
    image, masks = render_grid(slots, objects, bg)
    prompts = [questions(slots, objects, "shape")[0]] * n
    runner = exp.runner(image, prompts)
    pos = positions_by_site(runner, prompts, [objects[0]["shape"]] * n)["referent"][:, -1:]
    region = exp.placeholder
    layers = exp.layers[1:]
    heads = {"all": {layer: exp.heads["all"][layer] for layer in layers}}
    outcomes = {}

    def run(name, injection=None, change=None, clamp=False):
        plan = []
        if change is not None:
            values = change.reshape(n, len(layers), *exp.shape).float()
            if clamp:
                values = values.to(base.dtype)
            src = {l: {"q_raw": values[:, j, :, None]} for j, l in enumerate(layers)}
            mode = "q_image_raw" if clamp else "q_image_raw_delta"
            plan = [(mode, "last", "all", region, src, "all")]
        logits, trace, saved = run_trace(runner, None, [region]*2, heads, plan=plan, text_edit=injection,
                                         capture=True, capture_attention=True)
        attention = torch.stack([trace[l]["attention"] for l in layers], 1)
        outcomes[name] = dict(logits=logits.tolist(), attention=(attention.cpu() @ torch.tensor(masks).float().T).tolist())
        return exp.queries(trace), saved

    q0, saved = run("baseline")
    base = q0[:, 1:].flatten(2).to(saved["res", LATE].dtype)
    spec = edit("res", LATE, pos, saved["res", LATE])
    orig = spec[3]
    shift = torch.stack([contrast(ids, *p) for p in slots[1:n+1]]).to(orig.device)
    row = dict(scene=i, objects=objects, slots=slots, background=bg, conditions=outcomes)

    def write(name, amount):
        values = (orig.float() + amount.reshape_as(orig)).to(orig.dtype)
        injection = (*spec[:3], values, None)
        q, _ = run(name, injection)
        return q, injection

    if not test:
        for s in SCALES:
            write(f"plane_{s:g}", s*shift)
        return row

    q, injection = write("id", scale*shift)
    row["relative_write_norm"] = (scale*shift.norm(dim=1)/orig.float().flatten(1).norm(dim=1)).tolist()
    gen = torch.Generator().manual_seed(SEED + 100 + i)
    noise = torch.randn(shift.shape, generator=gen).to(orig.device)
    write("random_write", noise * (scale*shift.norm(dim=1)/noise.norm(dim=1))[:, None])
    write("reverse", scale*torch.stack([contrast(ids, -x, -y) for x, y in slots[1:]]).to(orig.device))
    delta = (q - q0)[:, 1:].flatten(2).double()
    coords, plane, matched, random = components(delta, axes)
    row["coordinates"] = coords.tolist()
    row["energy"] = [plane.square().sum((1, 2)).tolist(), delta.square().sum((1, 2)).tolist()]
    run("zero", injection, torch.zeros_like(plane))
    if outcomes["zero"]["logits"] != outcomes["id"]["logits"]:
        raise ValueError("Zero edit changed logits")
    for name, part in (("remove", plane), ("remove_matched", matched), ("remove_random", random)):
        run(name, injection, -part)
    # Block the whole visual-Q path, then restore only the specified component.
    for name, part in (("block", 0), ("restore", plane), ("restore_matched", matched), ("replay", delta)):
        run(name, injection, base.double()+part, clamp=True)
    if outcomes["replay"]["logits"] != outcomes["id"]["logits"]:
        raise ValueError("Full query replay changed logits")
    return row, (q-q0).cpu().numpy()


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def collect(frozen, meta):
    import numpy as np
    import torch
    import transformers
    from time import perf_counter

    start = perf_counter()
    exp = QueryExperiment()
    assert list(exp.layers) == meta["layers"] and meta["shape"] == [len(exp.layers), *exp.shape]
    axes = torch.tensor(frozen, device=exp.backend.device, dtype=torch.double).reshape(len(exp.layers), -1, 2)[1:]
    states, ids, manifest = extract(exp)
    print("Extraction complete", flush=True)
    validation = [evaluate(exp, ids, axes, i) for i in range(8)]
    scale, calibration = choose_scale(validation)
    print("Calibration", calibration, flush=True)
    rows, changes = [], []
    for i in range(24):
        row, change = evaluate(exp, ids, axes, i, scale)
        rows.append(row)
        changes.append(change)
        print("Test group", i, flush=True)
    return dict(**meta, model=model_args(SEED).model, seed=SEED, candidates=COLORS_LIST, grid=GRID,
                manifest=manifest, validation=validation, calibration=calibration, scale=scale, rows=rows,
                torch=str(torch.__version__), transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                seconds=perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated()), states.numpy(), np.stack(changes)


@app.local_entrypoint()
def main():
    import numpy as np

    frozen, meta = load_fit()
    data, states, changes = collect.remote(frozen, meta)
    data["driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    np.savez_compressed(OUTPUT/"spatial-id-bridge.npz", states=states, changes=changes, axes=frozen)
    with gzip.open(OUTPUT/"spatial-id-bridge.json.gz", "wt") as f:
        json.dump(data, f, allow_nan=False)
