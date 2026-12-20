"""Compare frozen query axes on matched flat and near-overhead 3D scenes."""

import io
import json
from pathlib import Path
import subprocess

import modal

from experiments.visual_binding.modal_app import gpu_options
from experiments.visual_binding.steering.native_query_translation import OUTPUT, load_fit, scene as motion_scene
from experiments.visual_binding.binding.selection_readout import READ_ONLY
from experiments.visual_binding.steering.spatial_axes import COLORS_LIST, QUADRANTS, SHAPES, QueryExperiment, questions, render_grid
from experiments.visual_binding.dataset import COLORS

RENDERINGS = ("grid_2d", "flat_2d", "blender_3d")
ROOT = OUTPUT / "blender-spatial-transfer"

app = modal.App("visual-binding-spatial-3d-transfer")
SEED = 20261213
SWEEP = (0, 0.25, 0.5, 0.75, 1.0)


def stimuli(index, household=False):
    import numpy as np

    rng = np.random.default_rng([SEED + household, index])
    x, y = QUADRANTS[index % 4]
    slots = ((0, 0), (x, 0), (0, y), (x, y))
    categories = ("mug", "car", "watering can", "camera") if household else SHAPES
    objects = [{"shape": str(shape), "color": str(color)} for shape, color in
               zip(rng.permutation(categories), rng.choice(COLORS_LIST, 4, replace=False))]
    if index == 0 and household:
        objects = [dict(shape=shape, color=color) for shape, color in
                   zip(categories, ("blue", "orange", "green", "purple"))]
    _, fixed, background = motion_scene(index, "irregular")
    diagonal = np.asarray((x, y), dtype=float)
    positions = [tuple(step * diagonal) for step in (-0.5625, 0, 0.5625)]
    return slots, objects, fixed, background, positions


def measure_scene(exp, index, kind, axes, meta, rendered, household=False):
    import numpy as np
    import torch
    from PIL import Image

    slots, objects, fixed, background, positions = stimuli(index, household)

    def frame(label, positions):
        if rendered is None:
            return render_grid(positions, objects, background, grid=kind == "grid_2d")
        png, masks = rendered[label]
        with Image.open(io.BytesIO(png)) as image:
            return image.convert("RGB"), masks

    image, masks = frame("steer", slots)
    prompts = questions(slots, objects, "shape")
    if household:
        pairs = [exp.trace(exp.runner(image, [prompt]), record_attention=True) for prompt in prompts]
        native = torch.cat([score for score, _ in pairs])
        full_q = torch.cat([exp.queries(trace) for _, trace in pairs])
    else:
        native, trace = exp.trace(exp.runner(image, prompts))
        full_q = exp.queries(trace)
    moves = np.concatenate((np.outer(SWEEP, slots[-1]), np.asarray(slots[1:3])), axis=0)
    runner = exp.runner(image, [prompts[0]] * (len(moves)+3))
    baseline, trace = exp.trace(runner)
    source = exp.queries(trace)
    delta = moves @ axes.T * meta["steering_scale"]
    source[:len(delta)] += torch.from_numpy(delta).reshape_as(source[:len(delta)]).to(source)
    source[len(delta):] = full_q[1:]
    logits, traces = exp.trace(runner, exp.source(source), record_attention=True)
    torch.testing.assert_close(logits[0], baseline[0], rtol=0, atol=0)
    attn = torch.stack([traces[layer]["attention"] for layer in exp.layers]).mean(dim=0).cpu().numpy()

    q, motion_logits, motion_attention, motion_masks = [], [], [], []
    for i, pos in enumerate(positions):
        moving_image, mask = frame(f"move-{i}", (pos, *fixed))
        batches = [[prompt] for prompt in prompts[:2]] if household else [prompts[:2]]
        captures = [exp.trace(exp.runner(moving_image, batch), record_attention=True) for batch in batches]
        q.append(torch.cat([exp.queries(traces).flatten(1) for _, traces in captures]).cpu().numpy())
        motion_logits.append(torch.cat([scores for scores, _ in captures]).numpy())
        motion_attention.append(torch.cat([
            torch.stack([traces[layer]["attention"] for layer in exp.layers]).mean(dim=0)
            for _, traces in captures
        ]).cpu().numpy())
        motion_masks.append(mask)
    print(f"{kind} scene {index} complete", flush=True)
    extra = {}
    if household:
        from experiments.visual_binding.transfer.household_spatial_transfer import measure_extra

        extra = measure_extra(exp, image, masks, prompts, objects, moves, axes, meta, pairs, full_q)
    return {"native": native.numpy(), "logits": logits.numpy(), "attention": attn,
            "masks": masks, "motion_q": np.stack(q), "motion_logits": np.stack(motion_logits),
            "motion_attention": np.stack(motion_attention), "motion_masks": np.stack(motion_masks), **extra}


def render_blender(root, blender, count, household=False):
    directory = root / "renders"
    directory.mkdir(parents=True, exist_ok=True)
    frames = []
    for index in range(count):
        slots, objects, fixed, _, positions = stimuli(index, household)
        layouts = [("steer", slots), *((f"move-{i}", (pos, *fixed)) for i, pos in enumerate(positions))]
        for label, coords in layouts:
            frames.append({"name": f"{index:02d}-{label}", "slots": coords, "objects": objects,
                           "save_scene": index == 0 and label == "steer"})
    request = directory / "request.json"
    request.write_text(json.dumps({"palette": COLORS, "frames": frames}, indent=2) + "\n")
    renderer = Path(__file__).with_name("spatial_render_3d.py").resolve()
    subprocess.run([blender, "-b", "--python-exit-code", "1", "-P", str(renderer), "--",
                    str(request.resolve()), str(directory.resolve())], check=True)


def read_blender(root, count):
    import numpy as np
    from PIL import Image, ImageDraw

    data = {}
    for index in range(count):
        data[index] = {}
        for label in ("steer", "move-0", "move-1", "move-2"):
            path = root / "renders" / f"{index:02d}-{label}"
            annotations = json.loads(path.with_suffix(".json").read_text())
            masks = []
            for faces in annotations:
                mask = Image.new("L", (448, 448))
                draw = ImageDraw.Draw(mask)
                for face in faces:
                    draw.polygon(list(map(tuple, face)), fill=255)
                masks.append(np.asarray(mask.resize((16, 16), Image.Resampling.BOX)).ravel() > 0)
            data[index][label] = (path.with_suffix(".png").read_bytes(), np.stack(masks))
    return data


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(count, axes, meta, rendered):
    import numpy as np

    exp = QueryExperiment()
    if tuple(meta["layers"]) != exp.layers or tuple(meta["shape"]) != (len(exp.layers), *exp.shape):
        raise ValueError("Frozen fit does not match the model query layout.")
    outputs = {}
    for kind in RENDERINGS:
        rows = [measure_scene(exp, i, kind, axes, meta, rendered.get(i) if kind == "blender_3d" else None)
                for i in range(count)]
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **{key: np.stack([r[key] for r in rows]) for key in rows[0]})
        outputs[kind] = buffer.getvalue()
    return outputs


@app.local_entrypoint()
def main(count: int = 12, blender: str = "blender", render_only: bool = False, reuse_renders: bool = False):
    if count < 1 or (not render_only and count % 4):
        raise ValueError("Use a positive count and balance quadrant signs for model runs.")
    if not reuse_renders:
        render_blender(ROOT, blender, count)
    if render_only:
        return
    axes, meta = load_fit()
    renders = read_blender(ROOT, count)
    for kind, data in measure.remote(count, axes, meta, renders).items():
        (ROOT / f"{kind}.npz").write_bytes(data)
    (ROOT / "manifest.json").write_text(json.dumps({
        **meta, "seed": SEED, "count": count, "candidates": COLORS_LIST, "sweep": SWEEP,
        "steering_order": ["diagonal_sweep", "horizontal", "vertical", "full_q_x_y_diagonal"],
        "layouts": RENDERINGS,
    }, indent=2) + "\n")
