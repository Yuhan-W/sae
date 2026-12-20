"""Measure fixed-prompt native query increments across matched object translations."""

import gzip
import hashlib
import io
import json
from pathlib import Path

import modal

from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.binding.selection_readout import READ_ONLY
from experiments.visual_binding.steering.spatial_axes import (
    COLORS_LIST, SEED as FIT_SEED, SHAPES, QueryExperiment, questions, render_grid,
)

app = modal.App("visual-binding-native-query-translation")
SEED = 20261208
OUTPUT = Path("output/binding_circuit")
POSITIONS = tuple((x, y) for y in (-0.5625, 0, 0.5625) for x in (-0.5625, 0, 0.5625))
LAYOUTS = ("perimeter", "irregular")


def scene(index, layout):
    import numpy as np

    rng = np.random.default_rng([SEED, index])
    colors = rng.choice(COLORS_LIST, 4, replace=False).tolist()
    objects = [
        {"shape": shape, "color": color}
        for shape, color in zip(rng.permutation(SHAPES).tolist(), colors)
    ]
    fixed = np.array(((-1.19, -0.37), (1.19, -0.37), (1.19, 0.37)))
    if layout == "irregular":
        fixed = np.array(((-1.19, 0.37), (0.29, -1.19), (0.37, 1.19)))
    fixed = np.rot90(np.eye(2), index % 4) @ fixed.T
    background = str(rng.choice(("#ffffff", "#f3f3f3", "#e8e8e8")))
    return objects, fixed.T.tolist(), background


def measure_scene(exp, index, layout, layers):
    import numpy as np
    import torch

    objects, fixed, background = scene(index, layout)
    prompts = questions((None,) * 4, objects, "shape")[:2]
    queries, scores, attention, masks = [], [], [], []
    for point in POSITIONS:
        image, mask = render_grid((point, *fixed), objects, background)
        logits, trace = exp.trace(exp.runner(image, prompts), record_attention=True)
        queries.append(exp.queries(trace).cpu().numpy())
        scores.append(logits.numpy())
        attention.append(torch.stack([trace[layer]["attention"] for layer in layers], dim=1).cpu().numpy())
        masks.append(mask)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, q=queries, logits=scores, attention=attention, mask=masks)
    print(f"{layout} scene {index} complete", flush=True)
    return index, layout, buffer.getvalue()


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(indices, layout, layers, shape):
    exp = QueryExperiment()
    if tuple(layers) != exp.layers or tuple(shape) != (len(exp.layers), *exp.shape):
        raise ValueError("The frozen fit does not match the query layout.")
    return [measure_scene(exp, index, layout, layers) for index in indices]


def load_fit():
    import numpy as np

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
    metadata = {
        "revision": revision, "fit_seed": FIT_SEED, "layers": layers, "shape": shape,
        "steering_scale": reference["selected_scale"],
        "fit_sha256": hashlib.sha256(fit_path.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
    }
    return axes.T.copy(), metadata


@app.local_entrypoint()
def main(count: int = 16, label: str = "native-query-translation"):
    import numpy as np

    if count < 4 or count % 4:
        raise ValueError("Use a positive multiple of four to balance stimulus rotations.")
    axes, metadata = load_fit()
    for index in range(count):
        for layout in LAYOUTS:
            _, fixed, _ = scene(index, layout)
            for point in POSITIONS:
                slots = np.asarray((point, *fixed))
                distance = np.abs(slots[:, None] - slots).max(axis=-1)
                if np.any(distance[np.triu_indices(len(slots), k=1)] < 0.55):
                    raise ValueError(f"Object bounding boxes could overlap at {point} in {layout}/{index}")
    output = OUTPUT / label
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(list(range(i, min(i + 4, count))), layout, metadata["layers"], metadata["shape"])
            for i in range(0, count, 4) for layout in LAYOUTS]
    scenes = {layout: [] for layout in LAYOUTS}
    for batch in measure.starmap(jobs, order_outputs=False):
        for index, layout, data in batch:
            path = output / f"{layout}-{index:02d}.npz"
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(data)
            temporary.replace(path)
    for index in range(count):
        for layout in LAYOUTS:
            objects, fixed, background = scene(index, layout)
            scenes[layout].append({"scene": index, "objects": objects, "fixed": fixed, "background": background})
    np.save(output / "axes.npy", axes)
    (output / "manifest.json").write_text(json.dumps({
        **metadata, "seed": SEED, "positions": POSITIONS, "candidates": COLORS_LIST, "scenes": scenes,
        "question_order": ["moving_object", "stationary_object"],
    }, indent=2) + "\n")


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def transfer_batch(jobs, layers, shape):
    return measure_transfer(QueryExperiment(), jobs, layers, shape)


def measure_transfer(exp, jobs, layers, shape):
    import numpy as np
    import torch

    if tuple(layers) != exp.layers or tuple(shape) != (len(exp.layers), *exp.shape):
        raise ValueError("The frozen fit does not match the query layout.")
    results = []
    for job in jobs:
        image, mask = render_grid(job["positions"], job["objects"], job["background"])
        prompt = questions(job["positions"], job["objects"], "shape")[0]
        source = torch.from_numpy(job["queries"]).to(exp.backend.device).reshape(-1, *shape)
        runner = exp.runner(image, [prompt] * (len(source) + 1))
        baseline_scores, trace = exp.trace(runner, record_attention=True)
        self_q = exp.queries(trace)[:1]
        source = torch.cat((self_q, source))
        logits, trace = exp.trace(runner, exp.source(source), record_attention=True)
        torch.testing.assert_close(logits[0], baseline_scores[0], rtol=0, atol=0)
        attention = torch.stack([trace[layer]["attention"] for layer in layers], dim=1).cpu().numpy()
        visual = attention.mean(axis=1)
        full = np.column_stack((visual, 1 - visual.sum(axis=-1)))
        start, end = [COLORS_LIST.index(obj["color"]) for obj in job["objects"]]
        results.append({
            "scene": job["scene"], "layout": job["layout"], "direction": job["direction"],
            "positions": job["positions"], "objects": job["objects"], "background": job["background"],
            "logits": logits.tolist(), "margin": (logits[:, end] - logits[:, start]).tolist(),
            "correct_destination": (logits.argmax(-1) == end).tolist(),
            "correct_origin": (logits.argmax(-1) == start).tolist(),
            "attention_mass": (visual @ mask.T).tolist(),
            "attention_tv_from_native_end": (np.abs(full - full[2]).sum(axis=-1) / 2).tolist(),
        })
    return results


def transfer_jobs(root, include_orthogonal=False):
    """Build the paired fixed receivers and their pre-registered query conditions."""
    import numpy as np

    from experiments.visual_binding.steering.analyze_native_query_translation import edges

    meta = json.loads((root / "manifest.json").read_text())
    axes = np.load(root / "axes.npy").astype(np.float64)
    kernel = np.linalg.pinv(axes)
    positions = np.asarray(meta["positions"])
    jobs = []
    for layout_index, (layout, scenes) in enumerate(meta["scenes"].items()):
        for scene_meta in scenes:
            index = scene_meta["scene"]
            objects = scene_meta["objects"]
            rng = np.random.default_rng([SEED, 1, layout_index, index])
            colors = rng.permutation(sorted(set(COLORS_LIST) - {obj["color"] for obj in objects}))
            receiver_objects = [
                {"shape": objects[0]["shape"], "color": str(colors[0])},
                {"shape": objects[2]["shape"], "color": str(colors[1])},
            ]
            with np.load(root / f"{layout}-{index:02d}.npz") as data:
                q = data["q"][:, 0].reshape(len(positions), -1)
            for direction, pairs in enumerate(edges()):
                start, end = pairs[(index + 3 * layout_index) % len(pairs)]
                predicted = axes @ (positions[end] - positions[start])
                delta = q[end] - q[start]
                projection = axes @ (kernel @ delta)
                queries = [q[start], q[end], q[start] + predicted,
                           q[start] + meta["steering_scale"] * predicted, q[start] + projection]
                if include_orthogonal:
                    queries.append(q[end] - projection)
                jobs.append({
                    "scene": index, "layout": layout, "direction": ("right", "down")[direction],
                    "positions": positions[[start, end]].tolist(), "objects": receiver_objects,
                    "background": str(rng.choice(("#edf1f5", "#faf6ec"))),
                    "queries": np.asarray(queries, dtype=np.float32),
                })
    return meta, jobs


@app.local_entrypoint()
def transfer(label: str = "native-query-translation"):
    """Compare frozen predictions with natural queries on independent fixed receivers."""
    root = OUTPUT / label
    meta, jobs = transfer_jobs(root)
    batches = [jobs[i:i+8] for i in range(0, len(jobs), 8)]
    output = []
    for result in transfer_batch.starmap(
        [(batch, meta["layers"], meta["shape"]) for batch in batches]
    ):
        output.extend(result)
    (root / "transfer.json").write_text(json.dumps({
        "conditions": ["receiver_self", "native_start", "native_end", "frozen_prediction",
                       "steering_scale_prediction", "projected_native_delta"],
        "rows": output,
    }, indent=2) + "\n")
