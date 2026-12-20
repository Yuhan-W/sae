"""Test frozen synthetic-scene spatial interventions on rendered familiar objects."""

import gzip
import io
import json

import modal

from experiments.visual_binding.modal_app import gpu_options
from experiments.visual_binding.steering.native_binding_ablation import ablate
from experiments.visual_binding.steering.native_query_translation import OUTPUT, load_fit
from experiments.visual_binding.binding.readout_closure import run_trace
from experiments.visual_binding.steering.rescue_spatial_plane import components
from experiments.visual_binding.binding.selection_readout import LATE, READ_ONLY, edit, positions_by_site
from experiments.visual_binding.steering.spatial_axes import COLORS_LIST, QueryExperiment
from experiments.visual_binding.steering.spatial_plane_diagnostics import head_design
from experiments.visual_binding.transfer.spatial_render_transfer import SWEEP, measure_scene, read_blender, render_blender

app = modal.App("visual-binding-household-spatial-transfer")
ROOT = OUTPUT / "household-spatial-transfer"
ABLATIONS = ("base", "plane", "matched_residual", "matched_random", "full_delta", "center_clamp")
COMPONENTS = ("start", "plane", "orthogonal", "full")
STEER = ("full", "window", "outside", "top_25", "random_25_1", "random_25_2", "random_25_3")


def measure_extra(exp, image, masks, prompts, objects, moves, axes, meta, pairs, full_q):
    import numpy as np
    import torch

    # Separate prompts can have different lengths. The hook needs image tokens at fixed batch indices.
    ablation = []
    restricted = torch.as_tensor(axes, device=full_q.device, dtype=torch.double).reshape(len(exp.layers), -1, 2)[1:]
    for i, (score, trace) in enumerate(pairs[1:], 1):
        receiver = exp.runner(image, [prompts[i]])
        conditions, _ = ablate(exp, receiver, masks, full_q[:1], full_q[i:i+1], restricted, score, trace)
        ablation.append([conditions[name]["logits"][0] for name in ABLATIONS])

    steps = moves[[5, 6, 4]]
    runner = exp.runner(image, [prompts[0]] * 3)
    base_logits, trace, saved = run_trace(runner, None, [exp.placeholder] * 2, exp.heads, capture=True)
    q = exp.queries(trace)
    positions = positions_by_site(runner, [prompts[0]] * 3, [objects[0]["shape"]] * 3)["referent"][:, -1:]
    text = edit("res", LATE, positions, saved["res", LATE])
    l15_delta = torch.from_numpy(steps @ meta["l15_axes"].T * meta["l15_scale"]).to(q)
    modified = (*text[:3], (text[3].float() + l15_delta[:, None]).to(text[3].dtype), None)
    l15_logits, l15_trace, _ = run_trace(runner, None, [exp.placeholder] * 2, exp.heads,
                                       text_edit=modified, capture=True)
    l15_delta_q = (exp.queries(l15_trace) - q).double()
    l15_q_delta = l15_delta_q.flatten(1).cpu().numpy()
    _, planar, control, _ = components(l15_delta_q[:, 1:].flatten(2), restricted)
    downstream = []
    groups = {"all": {layer: exp.heads["all"][layer] for layer in exp.layers[1:]}}
    for component in (planar, control):
        correction = -component.reshape(len(q), len(exp.layers)-1, *exp.shape).float()
        source = {layer: {"q_raw": correction[:, j, :, None]} for j, layer in enumerate(exp.layers[1:])}
        plan = [("q_image_raw_delta", "last", "all", exp.placeholder, source, "all")]
        scores, _, _ = run_trace(runner, None, [exp.placeholder] * 2, groups, text_edit=modified, plan=plan)
        downstream.append(scores.numpy())

    full_delta = (full_q[1:] - full_q[:1]).flatten(1).double()
    basis = torch.as_tensor(axes, device=q.device, dtype=torch.double)
    projected = (full_delta @ torch.linalg.pinv(basis).T) @ basis.T
    query_components = (torch.zeros_like(full_delta), projected, full_delta - projected, full_delta)
    split_logits = []
    for change in query_components:
        scores, _ = exp.trace(runner, exp.source(full_q[:1] + change.reshape_as(q).float()))
        split_logits.append(scores.numpy())
    _, designs = head_design(axes, meta["layers"], meta["shape"])
    shifts = (steps @ axes.T * meta["steering_scale"]).reshape(q.shape)
    steer_logits = []
    for name in STEER:
        active = torch.from_numpy(designs[name].copy()).to(q.device)
        source = exp.source(q + torch.from_numpy(shifts).to(q) * active[None, :, :, None])
        for j, layer in enumerate(exp.layers):
            source[layer]["head_mask"] = active[j].expand(len(q), -1)
        plan = [("q_image_raw", "last", "all", exp.placeholder, source, "all")]
        scores, _, _ = run_trace(runner, None, [exp.placeholder] * 2, exp.heads, plan=plan)
        steer_logits.append(scores.numpy())

    return {"ablation": np.asarray(ablation), "l15_logits": l15_logits.numpy(),
            "l15_query_coefficients": l15_q_delta @ np.linalg.pinv(axes.astype(float)).T,
            "l15_baseline": base_logits.numpy(), "masked_steer": np.stack(steer_logits),
            "l15_downstream": np.stack(downstream), "split_query": np.stack(split_logits)}


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(rendered, axes, meta):
    import numpy as np

    exp = QueryExperiment()
    if tuple(meta["layers"]) != exp.layers or tuple(meta["shape"]) != (len(exp.layers), *exp.shape):
        raise ValueError("Frozen fit does not match model query layout.")
    rows = [measure_scene(exp, index, "blender_3d", axes, meta, frames, household=True)
            for index, frames in rendered.items()]
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
    return buffer.getvalue()


@app.local_entrypoint()
def main(count: int = 12, blender: str = "blender", reuse_renders: bool = False):
    import numpy as np

    if count < 4 or count % 4:
        raise ValueError("Choose a positive multiple of four to cover all quadrant signs.")
    if not reuse_renders:
        render_blender(ROOT, blender, count, household=True)
    axes, meta = load_fit()
    l15_fit = np.load(OUTPUT / "l15-spatial-write-axes.npy")
    with gzip.open(OUTPUT / "l15-spatial-write.json.gz", "rt") as stream:
        l15_meta = json.load(stream)
    if l15_meta["fit_sha256"] != meta["fit_sha256"]:
        raise ValueError("Frozen upstream and downstream fits do not match the earlier evaluation.")
    meta["l15_scale"] = l15_meta["selected_scale"]
    fits = {**meta, "l15_axes": l15_fit}
    (ROOT / "data.npz").write_bytes(measure.remote(read_blender(ROOT, count), axes, fits))
    (ROOT / "manifest.json").write_text(json.dumps({
        **meta, "count": count, "candidates": COLORS_LIST, "sweep": SWEEP,
        "ablation": ABLATIONS, "masked_steer": STEER, "split_query": COMPONENTS,
    }, indent=2) + "\n")
