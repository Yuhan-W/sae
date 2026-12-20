"""Evaluate frozen spatial Q directions on paired, previously unseen layouts."""

import gzip
import hashlib
import json
from pathlib import Path

import modal

from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.binding.selection_readout import READ_ONLY
from experiments.visual_binding.steering.spatial_axes import (
    COLORS_LIST, QUADRANTS, SEED as FIT_SEED, SHAPES, QueryExperiment, fit_controls, questions, render_grid,
)

app = modal.App("visual-binding-spatial-axes-generalization")
TEST_SEED = 20261206
COHORTS = ("reference", "translated", "rescaled", "irregular", "combined", "competing_diagonals")
OUTPUT_DIR = Path("output/binding_circuit")


def scene(index):
    import numpy as np

    rng = np.random.default_rng([TEST_SEED, index])
    colors = rng.choice(COLORS_LIST, 4, replace=False).tolist()
    shapes = rng.permutation(SHAPES).tolist()
    objects = [{"shape": shape, "color": color} for shape, color in zip(shapes, colors)]
    background = str(rng.choice(["#ffffff", "#f3f3f3", "#e8e8e8"]))
    return objects, background


def layout(index, cohort):
    import numpy as np

    x, y = QUADRANTS[index % 4]
    if cohort == "competing_diagonals":
        return ((0, 0), (-x, y), (x, -y), (x, y))

    rng = np.random.default_rng([TEST_SEED, index, 1])
    origin = np.zeros(2)
    if cohort in ("translated", "combined"):
        origin = rng.uniform(.15, .22, 2) * rng.choice((-1, 1), size=2)
    sx, sy = 1., 1.
    if cohort in ("rescaled", "combined"):
        short, long = rng.uniform(.68, .82), rng.uniform(1.08, 1.13)
        sx, sy = (short, long) if (index // 4) % 2 == 0 else (long, short)
    if cohort == "combined":
        # Translate inward on the longer dimension so edge objects remain fully visible.
        long_dimension = int(sy > sx)
        origin[long_dimension] = -abs(origin[long_dimension]) * (x, y)[long_dimension]
    jitter_x, jitter_y = 0., 0.
    if cohort in ("irregular", "combined"):
        jitter_x, jitter_y = rng.uniform(.25, .40, 2)
    offsets = ((0, 0), (x * sx, -y * jitter_y), (-x * jitter_x, y * sy), (x * sx, y * sy))
    return (np.asarray(offsets) + origin).tolist()


def match_norm(vectors, norms):
    return vectors * (norms / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12))


def displacements(slots, axes, random_axes, rank_one, scale):
    import torch

    coordinates = torch.as_tensor(slots, dtype=axes.dtype)
    relative = coordinates[1:] - coordinates[0]
    learned = scale * (relative @ axes.T)
    norms = learned.norm(dim=-1, keepdim=True)
    diagonal = relative[-1:]

    # These controls target the same diagonal with one axis or the wrong signs.
    # Match the norm in concatenated Q space before the model's BF16 cast.
    horizontal = diagonal * diagonal.new_tensor([1, 0])
    vertical = diagonal * diagonal.new_tensor([0, 1])
    controls = {
        "horizontal_matched": horizontal @ axes.T,
        "vertical_matched": vertical @ axes.T,
        "rank_one_matched": diagonal @ rank_one.T,
        "flip_x_matched": (diagonal * diagonal.new_tensor([-1, 1])) @ axes.T,
        "flip_y_matched": (diagonal * diagonal.new_tensor([1, -1])) @ axes.T,
    }
    return {
        "learned": learned,
        "random_matched": match_norm(relative @ random_axes.T, norms),
        **{name: match_norm(vector, norms[-1:]) for name, vector in controls.items()},
    }


def measure_scene(exp, index, cohort, axes, decoder, random_axes, rank_one, scale):
    import torch

    slots = layout(index, cohort)
    objects, background = scene(index)
    image, spatial = render_grid(slots, objects, background)
    prompts = questions(slots, objects, "shape")
    natural_logits, natural_trace = exp.trace(exp.runner(image, prompts))
    natural_q = exp.queries(natural_trace)
    decoded = (natural_q[1:] - natural_q[:1]).cpu().flatten(1) @ decoder.T

    deltas = displacements(slots, axes, random_axes, rank_one, scale)
    # One unchanged receiver prompt per row, including a self-replacement row.
    labels = ["self", *["full_q"] * 3]
    targets = [0, 1, 2, 3]
    receiver_count = len(labels) + sum(len(delta) for delta in deltas.values())
    receiver = exp.runner(image, [prompts[0]] * receiver_count)
    baseline_logits, baseline_trace = exp.trace(receiver, record_attention=True)
    q0 = exp.queries(baseline_trace)
    source = q0.clone()
    source[1:4] = natural_q[1:]
    for name, delta in deltas.items():
        start = len(labels)
        labels.extend([name] * len(delta))
        targets.extend([1, 2, 3] if len(delta) == 3 else [3])
        source[start:len(labels)] += delta.reshape_as(source[start:len(labels)]).to(source.device)
    logits, trace = exp.trace(receiver, exp.source(source), record_attention=True)
    torch.testing.assert_close(logits[0], baseline_logits[0], rtol=0, atol=0)
    torch.testing.assert_close(baseline_logits, baseline_logits[:1].expand_as(baseline_logits), rtol=0, atol=0)

    mask = torch.as_tensor(spatial, dtype=torch.float32, device=q0.device)
    masses = torch.stack([trace[layer]["attention"] @ mask.T for layer in exp.layers], dim=1)
    baseline_masses = torch.stack([baseline_trace[layer]["attention"][0] @ mask.T for layer in exp.layers])
    realized = (source.to(torch.bfloat16).float() - q0).flatten(1).norm(dim=-1)
    return {
        "scene": index, "cohort": cohort, "slots": slots, "objects": objects, "background": background,
        "natural_logits": natural_logits.tolist(), "decoded_relative_xy": decoded.tolist(),
        "baseline_logits": baseline_logits[0].tolist(), "baseline_attention": baseline_masses.tolist(),
        "edits": [
            {"name": name, "target": target, "logits": logits[row].tolist(),
             "attention": masses[row].tolist(), "realized_q_norm": float(realized[row])}
            for row, (name, target) in enumerate(zip(labels, targets))
        ],
    }


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(axes, shape, layers, scale, count, cohorts):
    import torch

    exp = QueryExperiment()
    if tuple(layers) != exp.layers or tuple(shape) != (len(exp.layers), *exp.shape):
        raise ValueError("The frozen fit does not match the model's layer and head layout.")
    axes = torch.as_tensor(axes, dtype=torch.float32).T.contiguous()
    random_axes, rank_one, _ = fit_controls(axes)
    decoder = torch.linalg.pinv(axes)
    rows = []
    for cohort in cohorts:
        for index in range(count):
            rows.append(measure_scene(exp, index, cohort, axes, decoder, random_axes, rank_one, scale))
        print(f"Completed {cohort}: {count} scenes", flush=True)
    return rows


@app.local_entrypoint()
def main(
    count: int = 24,
    fit_path: str = str(OUTPUT_DIR / "spatial-axes-fit.npz"),
    reference_path: str = str(OUTPUT_DIR / "spatial-axes.json.gz"),
    output_path: str = "",
    cohort: str = "",
):
    import numpy as np

    if count < 8 or count % 8:
        raise ValueError("Use a positive multiple of eight to balance signs and spacing.")
    if cohort and cohort not in COHORTS:
        raise ValueError(f"Unknown layout: {cohort}")
    with gzip.open(reference_path, "rt") as handle:
        reference = json.load(handle)
    revision = model_args(FIT_SEED).revision
    if reference["revision"] != revision or reference["seed"] != FIT_SEED:
        raise ValueError("The reference run must use the original model revision and fit seed.")
    with np.load(fit_path) as frozen:
        axes = frozen["axes"]
        shape, layers = frozen["shape"].tolist(), frozen["layers"].tolist()
    if layers != reference["layers"] or not np.allclose(axes @ axes.T, reference["axis_gram"], rtol=5e-5):
        raise ValueError("The saved fit does not match the reference run.")

    scale = reference["selected_scale"]
    cohorts = (cohort,) if cohort else COHORTS
    suffix = f"-{cohort}" if cohort else ""
    output = Path(output_path) if output_path else OUTPUT_DIR / f"spatial-axes-generalization{suffix}.json.gz"
    rows = measure.remote(axes, shape, layers, scale, count, cohorts)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as handle:
        json.dump({
            "fit_sha256": hashlib.sha256(Path(fit_path).read_bytes()).hexdigest(),
            "reference_sha256": hashlib.sha256(Path(reference_path).read_bytes()).hexdigest(),
            "fit_seed": FIT_SEED, "test_seed": TEST_SEED, "revision": revision, "layers": layers,
            "scale": scale, "candidates": COLORS_LIST, "scenes_per_cohort": count,
            "cohorts": cohorts, "scenes": rows,
        }, handle)
    temporary.replace(output)
