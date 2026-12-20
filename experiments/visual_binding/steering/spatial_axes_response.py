"""Scan the frozen spatial query plane and capture full native queries."""

import gzip
import hashlib
import io
import json
from pathlib import Path

import modal

from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.binding.selection_readout import READ_ONLY
from experiments.visual_binding.steering.spatial_axes import (
    COLORS_LIST, QUADRANTS, SEED as FIT_SEED, SHAPES, QueryExperiment, fit_controls, questions, render_grid,
)

app = modal.App("visual-binding-spatial-axes-response")
SEED = 20261207
LAYOUTS = ("reference", "competing_diagonals", "empty_diagonal")
OUTPUT = Path("output/binding_circuit")
BATCH_SIZE = 16


def scene(index, layout):
    import numpy as np

    rng = np.random.default_rng([SEED, index])
    x, y = QUADRANTS[index % 4]
    slots = ((0, 0), (x, 0), (0, y), (x, y))
    if layout == "competing_diagonals":
        slots = ((0, 0), (-x, y), (x, -y), (x, y))
    colors = rng.choice(COLORS_LIST, 4, replace=False).tolist()
    shapes = rng.permutation(SHAPES).tolist()
    objects = [{"shape": shape, "color": color} for shape, color in zip(shapes, colors)]
    n = 3 if layout == "empty_diagonal" else 4
    return slots[:n], objects[:n], (x, y), str(rng.choice(["#ffffff", "#f3f3f3", "#e8e8e8"]))


def design(axes, scale):
    import numpy as np

    ticks = np.linspace(-1.25, 1.25, 11, dtype=np.float32)
    grid = np.stack(np.meshgrid(ticks, ticks), axis=-1).reshape(-1, 2)
    gram = axes.astype(np.float64).T @ axes
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    transform = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    radius = np.linalg.norm(axes.astype(np.float64) @ np.ones(2))
    ring = (np.stack((np.cos(angles), np.sin(angles)), axis=-1) @ transform * radius).astype(np.float32)
    return ticks, grid, ring, float(radius * scale)


def measure_scene(exp, index, layout, grid, ring, axes, random_axes, scale):
    import numpy as np
    import torch

    slots, objects, diagonal, background = scene(index, layout)
    image, mask = render_grid(slots, objects, background)
    prompts = questions(slots, objects, "shape")
    natural_logits, natural_trace = exp.trace(exp.runner(image, prompts), record_attention=True)
    native_q = exp.queries(natural_trace).cpu().numpy()

    def attention(trace):
        return torch.stack([trace[layer]["attention"] for layer in exp.layers], dim=1).cpu().numpy()

    receiver = exp.runner(image, [prompts[0]] * BATCH_SIZE)
    baseline, baseline_trace = exp.trace(receiver)
    q0 = exp.queries(baseline_trace)
    deltas = np.concatenate((grid @ axes.T, ring @ axes.T, ring @ random_axes.T)) * scale
    # Add native target replacements as a separate positive control.
    batches = []
    for start in range(0, len(deltas), BATCH_SIZE):
        delta = deltas[start:start+BATCH_SIZE]
        source = q0.clone()
        source[:len(delta)] += torch.from_numpy(delta).reshape_as(source[:len(delta)]).to(source.device)
        logits, trace = exp.trace(receiver, exp.source(source), record_attention=True)
        batches.append((logits[:len(delta)].numpy(), attention(trace)[:len(delta)]))
    logits = np.concatenate([batch[0] for batch in batches])
    image_attention = np.concatenate([batch[1] for batch in batches])
    zero = int(np.flatnonzero(np.all(grid == 0, axis=1))[0])
    np.testing.assert_array_equal(logits[zero], baseline[zero % BATCH_SIZE].numpy())

    source = q0.clone()
    source[:len(slots)] = torch.as_tensor(native_q, device=source.device)
    full_logits, full_trace = exp.trace(receiver, exp.source(source), record_attention=True)
    return (
        {"scene": index, "slots": slots, "objects": objects, "background": background, "diagonal": diagonal},
        {"logits": logits, "attention": image_attention.astype(np.float16), "object_mask": mask,
         "native_q": native_q, "native_logits": natural_logits.numpy(),
         "native_attention": attention(natural_trace).astype(np.float16),
         "full_logits": full_logits[:len(slots)].numpy(),
         "full_attention": attention(full_trace)[:len(slots)].astype(np.float16)},
    )


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(layout, frozen, layers, shape, scale, count):
    import numpy as np
    import torch

    exp = QueryExperiment()
    if tuple(layers) != exp.layers or tuple(shape) != (len(exp.layers), *exp.shape):
        raise ValueError("The frozen fit does not match the query layout.")
    axes = frozen.T.copy()
    random_axes, _, _ = fit_controls(torch.from_numpy(axes))
    ticks, grid, ring, radius = design(axes, scale)
    array_rows, scenes = [], []
    for index in range(count):
        meta, row = measure_scene(exp, index, layout, grid, ring, axes, random_axes.numpy(), scale)
        scenes.append(meta)
        array_rows.append(row)
        print(f"{layout}: {index+1}/{count}", flush=True)
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer, ticks=ticks, grid=grid, ring=ring, ring_q_norm=radius,
        **{key: np.stack([row[key] for row in array_rows]) for key in array_rows[0]},
    )
    return layout, scenes, buffer.getvalue()


@app.local_entrypoint()
def main(count: int = 8, label: str = "spatial-axes-response"):
    import numpy as np

    if count < 4 or count % 4:
        raise ValueError("Use a positive multiple of four to balance the diagonal signs.")
    fit_path = OUTPUT / "spatial-axes-fit.npz"
    reference_path = OUTPUT / "spatial-axes.json.gz"
    with gzip.open(reference_path, "rt") as handle:
        reference = json.load(handle)
    revision = model_args(FIT_SEED).revision
    if reference["revision"] != revision or reference["seed"] != FIT_SEED:
        raise ValueError("The reference does not match the pinned model revision and fit seed.")
    with np.load(fit_path) as fit:
        axes, layers, shape = fit["axes"], fit["layers"].tolist(), fit["shape"].tolist()
    if layers != reference["layers"] or not np.allclose(axes @ axes.T, reference["axis_gram"], rtol=5e-5):
        raise ValueError("The frozen fit does not match the reference run.")
    scale = reference["selected_scale"]
    output = OUTPUT / label
    output.mkdir(parents=True, exist_ok=True)
    scenes = {}
    jobs = [(layout, axes, layers, shape, scale, count) for layout in LAYOUTS]
    for layout, rows, arrays in measure.starmap(jobs, order_outputs=False):
        temporary = output / f"{layout}.tmp"
        temporary.write_bytes(arrays)
        temporary.replace(output / f"{layout}.npz")
        scenes[layout] = rows
    temporary = output / "manifest.tmp"
    temporary.write_text(json.dumps({
        "seed": SEED, "fit_seed": FIT_SEED, "revision": revision, "layers": layers,
        "scale": scale, "candidates": COLORS_LIST, "scenes": scenes,
        "fit_sha256": hashlib.sha256(fit_path.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "intervention_order": ["grid", "learned_ring", "random_ring"],
    }, indent=2) + "\n")
    temporary.replace(output / "manifest.json")
