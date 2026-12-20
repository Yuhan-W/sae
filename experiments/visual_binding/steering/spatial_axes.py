"""Fit two spatial query directions without targeting corners and test their composition."""
import gzip
import json
from pathlib import Path

import modal

from experiments.visual_binding.dataset import COLORS, object_mask
from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.binding.readout_closure import run_trace
from experiments.visual_binding.binding.selection_readout import LATE, READ_ONLY, Runner

app = modal.App("visual-binding-spatial-axes")
SEED = 20261205
SIZE = 448
COLORS_LIST = tuple(COLORS)
SHAPES = ("circle", "square", "triangle", "star")
QUADRANTS = ((1, 1), (-1, 1), (-1, -1), (1, -1))
SCALES = (0.5, 1.0, 2.0, 4.0)
NAMES = ("center", "horizontal", "vertical", "corner")


def scene(index, split):
    import numpy as np

    rng = np.random.default_rng([SEED, split, index])
    x, y = QUADRANTS[index % 4]
    slots = ((0, 0), (x, 0), (0, y), (x, y))
    colors = rng.choice(COLORS_LIST, 4, replace=False).tolist()
    shapes = rng.permutation(SHAPES).tolist()
    objects = [{"shape": shape, "color": color}
               for shape, color in zip(shapes, colors)]
    return slots, objects, str(rng.choice(["#ffffff", "#f3f3f3", "#e8e8e8"]))


def render_grid(slots, objects, background, *, grid=True):
    import numpy as np
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (SIZE, SIZE), background)
    draw = ImageDraw.Draw(image)
    if grid:
        for i in (1, 2):
            edge = SIZE * i // 3
            draw.line((edge, 0, edge, SIZE), fill="#bfc3c7", width=1)
            draw.line((0, edge, SIZE, edge), fill="#bfc3c7", width=1)
    coverage = []
    for (x, y), obj in zip(slots, objects):
        center = (SIZE * (0.5 + x/3), SIZE * (0.5 + y/3))
        source = object_mask(obj["shape"], 0, SIZE, .09)
        dx, dy = round(center[0]-SIZE*.25), round(center[1]-SIZE*.5)
        moved = Image.new("L", (SIZE, SIZE))
        moved.paste(source, (dx, dy))
        image.paste(COLORS[obj["color"]], mask=moved)
        coverage.append(np.asarray(moved.resize((16, 16), Image.Resampling.BOX)).ravel() > 0)
    return image, np.array(coverage)


def questions(slots, objects, task):
    if task == "shape":
        return [f"What color is the {obj['shape']}? Answer with one word." for obj in objects]
    return [f"What color is the object in row {y+2}, column {x+2} of the grid? Answer with one word."
            for x, y in slots]


class QueryExperiment:
    def __init__(self, args=None):
        import torch
        from experiments.visual_binding.collect import backend_from_args

        self.backend = backend_from_args(model_args(SEED) if args is None else args, SIZE)
        blocks = self.backend.model.model.language_model.layers
        self.layers = tuple(range(LATE+1, len(blocks)))
        self.heads = {"all": {layer: list(range(blocks[layer].self_attn.num_heads)) for layer in self.layers}}
        self.shape = (blocks[self.layers[0]].self_attn.num_heads, blocks[self.layers[0]].self_attn.head_dim)
        self.placeholder = torch.ones((1, 1, 1, 256), device=self.backend.device, dtype=torch.bool)

    def trace(self, runner, source=None, record_attention=False):
        plan = [] if source is None else [("q_image_raw", "last", "all", self.placeholder, source, "all")]
        return run_trace(runner, None, [self.placeholder]*2, self.heads, plan=plan, capture=True,
                         capture_attention=record_attention)[:2]

    def queries(self, trace):
        import torch

        return torch.stack([trace[layer]["q_raw"][:, :, -1].float() for layer in self.layers], dim=1)

    def source(self, q):
        dtype = self.backend.model.model.language_model.layers[self.layers[0]].self_attn.q_proj.weight.dtype
        q = q.to(dtype=dtype)
        return {layer: {"q_raw": q[:, i, :, None]} for i, layer in enumerate(self.layers)}

    def runner(self, image, prompts):
        return Runner(self.backend, [image], prompts, list(COLORS_LIST))


def collect(exp, count):
    import torch

    qs, coords, ids, outcomes = [], [], [], []
    for index in range(count):
        slots, objects, background = scene(index, 0)
        # Each object's identity appears at each of the three fitted slots exactly once,
        # with a fourth rotation making the corner a distractor for every object.
        for rotation in range(4):
            arranged = objects[rotation:] + objects[:rotation]
            image, _ = render_grid(slots, arranged, background)
            runner = exp.runner(image, questions(slots[:3], arranged[:3], "shape"))
            logits, trace = exp.trace(runner)
            qs.append(exp.queries(trace).cpu())
            coords.extend(slots[:3])
            ids.extend([index]*3)
            outcomes.extend([[truth["color"], COLORS_LIST[int(guessed)]]
                             for truth, guessed in zip(arranged, logits.argmax(-1))])
        if index % 4 == 3:
            print(f"Collected {index+1} fitting scenes", flush=True)
    return torch.cat(qs), torch.tensor(coords, dtype=torch.float32), torch.tensor(ids), outcomes


def fit(qs, xy, ids):
    import torch

    design, values = [], []
    for group_id in ids.unique():
        x, y = xy[ids == group_id], qs[ids == group_id].flatten(1)
        design.append(x-x.mean(0))
        values.append(y-y.mean(0))
    x, y = torch.cat(design), torch.cat(values)
    axes = torch.linalg.lstsq(x, y).solution.T.contiguous()
    intercept = (qs.flatten(1)-xy @ axes.T).mean(0)
    return axes, intercept


def fit_controls(axes):
    import torch

    u, singular, vt = torch.linalg.svd(axes, full_matrices=False)
    generator = torch.Generator().manual_seed(SEED+1)
    random = torch.randn(axes.shape, generator=generator)
    random -= u @ (u.T @ random)
    random, _ = torch.linalg.qr(random)
    # Match the norm and mutual angle of the two fitted directions.
    rotated = random @ (u.T @ axes)
    rank_one = (u[:, :1] * singular[:1]) @ vt[:1]
    return rotated, rank_one, singular


def test_scene(exp, index, split, axes, intercept, random, rank_one, tasks, selected_scale=None):
    import torch

    slots, objects, background = scene(index, split)
    image, spatial = render_grid(slots, objects, background)
    count = 4 if selected_scale is not None else 3
    coordinates = torch.tensor(slots[:count], dtype=torch.float32)
    rows = []
    for task in tasks:
        prompts = questions(slots[:count], objects[:count], task)
        natural_runner = exp.runner(image, prompts)
        natural_logits, natural_trace = exp.trace(natural_runner, record_attention=True)
        natural_q = exp.queries(natural_trace)
        decoded = (natural_q.cpu().flatten(1)-intercept) @ torch.linalg.pinv(axes).T
        # The center question is identical in every intervention batch row.
        receiver = exp.runner(image, [prompts[0]]*count)
        reference, baseline = exp.trace(receiver, record_attention=True)
        q0 = exp.queries(baseline)
        row = {"task": task, "scene": index, "slots": slots, "objects": objects, "questions": prompts,
               "natural": natural_logits.tolist(), "decoded_xy": decoded.tolist(), "conditions": {}}
        mask = torch.as_tensor(spatial, dtype=torch.float32, device=q0.device)
        layout_delta = {name: (coordinates @ directions.T).reshape(q0.shape).to(q0.device)
                        for name, directions in (("axis", axes), ("random", random), ("rank_one", rank_one))}

        def store(name, logits, trace):
            masses = torch.stack([trace[layer]["attention"] @ mask.T for layer in exp.layers])
            row["conditions"][name] = {"logits": logits.tolist(), "attention": masses.tolist()}

        store("baseline", reference, baseline)
        conditions = {f"axis/{scale}": q0+scale*layout_delta["axis"] for scale in SCALES}
        if selected_scale is not None:
            conditions.update({"full_q": natural_q,
                               f"random/{selected_scale}": q0+selected_scale*layout_delta["random"],
                               f"rank_one/{selected_scale}": q0+selected_scale*layout_delta["rank_one"],
                               "self": q0})
        for name, source in conditions.items():
            scores, trace = exp.trace(receiver, exp.source(source), record_attention=True)
            if name == "self":
                torch.testing.assert_close(scores, reference, rtol=0, atol=0)
            store(name, scores, trace)
        rows.append(row)
    return rows


def choose_scale(rows):
    scores = {}
    for scale in SCALES:
        wins, margins = 0, []
        for row in rows:
            targets = [COLORS_LIST.index(obj["color"]) for obj in row["objects"]]
            for slot in (1, 2):
                logits = row["conditions"][f"axis/{scale}"]["logits"][slot]
                wins += max(range(len(logits)), key=logits.__getitem__) == targets[slot]
                margins.append(logits[targets[slot]] - max(logits[i] for i in targets if i != targets[slot]))
        scores[scale] = (wins, sum(margins)/len(margins))
    return max(scores, key=scores.get), scores


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(train: int, validation: int, test: int):
    exp = QueryExperiment()
    qs, xy, ids, fitting = collect(exp, train)
    axes, intercept = fit(qs, xy, ids)
    random, rank_one, singular = fit_controls(axes)
    validation_rows, test_rows = [], []
    for index in range(validation):
        validation_rows.extend(test_scene(exp, index, 1, axes, intercept, random, rank_one, ("shape",)))
        print(f"Validation scene {index+1}/{validation}", flush=True)
    selected_scale, validation_scores = choose_scale(validation_rows)
    for index in range(test):
        test_rows.extend(test_scene(exp, index, 2, axes, intercept, random, rank_one, ("shape", "position"),
                                    selected_scale=selected_scale))
        print(f"Test scene {index+1}/{test}", flush=True)
    gram = axes.T @ axes
    return {"seed": SEED, "revision": model_args(SEED).revision, "layers": exp.layers,
            "train_groups": train, "validation_groups": validation, "test_groups": test,
            "candidates": COLORS_LIST, "names": NAMES, "scales": SCALES, "fit_targets": xy.unique(dim=0).tolist(),
            "selected_scale": selected_scale, "validation_scores": validation_scores, "axis_gram": gram.tolist(), "axis_singular_values": singular.tolist(), "train_predictions": fitting,
            "validation": validation_rows, "test": test_rows,
            "fit": {"axes": axes.T.tolist(), "intercept": intercept.tolist(),
                    "shape": [len(exp.layers), *exp.shape]}}


@app.local_entrypoint()
def main(train: int = 24, validation: int = 8, test: int = 24, label: str = "spatial-axes"):
    import numpy as np

    if any(size < 4 or size % 4 for size in (train, validation, test)):
        raise ValueError("Use positive multiples of four to balance all four quadrants.")
    result = measure.remote(train, validation, test)
    output = Path("output/binding_circuit") / f"{label}.json.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    fitted = result.pop("fit")
    np.savez_compressed(output.with_name(f"{label}-fit.npz"),
                        axes=np.asarray(fitted["axes"], dtype=np.float32),
                        intercept=np.asarray(fitted["intercept"], dtype=np.float32),
                        shape=np.asarray(fitted["shape"]), layers=np.asarray(result["layers"]))
    with gzip.open(output, "wt") as handle:
        json.dump(result, handle)
