"""Collect a synchronized diagonal query edit and native cube trajectory."""

import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess

import modal
import numpy as np
from PIL import Image, ImageDraw

from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.steering.native_query_translation import OUTPUT, load_fit
from experiments.visual_binding.binding.selection_readout import READ_ONLY
from experiments.visual_binding.steering.spatial_axes import COLORS_LIST, SIZE, QueryExperiment

app = modal.App("visual-binding-ceramic-diagonal-demo")
ROOT = OUTPUT / "ceramic-diagonal-demo"
PROMPT = "What color is the cube? Answer with one word."
SLOTS = ((-0.64, -0.62), (0.64, -0.62), (-0.64, 0.62), (0.64, 0.62))
OBJECTS = [dict(shape=shape, color=color) for shape, color in zip(
    ("cube", "sphere", "cylinder", "pyramid"), ("red", "blue", "yellow", "green"))]
PALETTE = {"red": "#C94E40", "blue": "#3268BB", "green": "#549746", "yellow": "#D9AD32"}


def render(blender, directory, positions):
    directory.mkdir(parents=True, exist_ok=True)
    # Keep the pyramid visible and clear the cube's path and destination.
    motion_distractors = (*SLOTS[1:3], (0.96, 0.0))
    frames = [dict(name="fixed", slots=SLOTS, objects=OBJECTS, save_scene=True)]
    frames.extend(dict(name=f"move-{i:02d}", slots=(point.tolist(), *motion_distractors), objects=OBJECTS)
                  for i, point in enumerate(positions))
    request = directory / "render-request.json"
    request.write_text(json.dumps(dict(palette=PALETTE, frames=frames, ceramic=True), indent=2) + "\n")
    renderer = Path(__file__).with_name("spatial_render_3d.py").resolve()
    with (directory / "blender.log").open("w") as log:
        subprocess.run([blender, "-b", "--python-exit-code", "1", "-P", str(renderer), "--",
                        str(request.resolve()), str(directory.resolve())], stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    return [frame["name"] for frame in frames]


def masks(directory, name):
    polygons = json.loads((directory / f"{name}.json").read_text())
    grids = []
    occupied = np.zeros((SIZE, SIZE), dtype=bool)
    for faces in polygons:
        raster = Image.new("L", (SIZE, SIZE))
        draw = ImageDraw.Draw(raster)
        for face in faces:
            if not all(0 < x < SIZE and 0 < y < SIZE for x, y in face):
                raise ValueError(f"Clipped object in {name}")
            draw.polygon([tuple(point) for point in face], fill=255)
        pixels = np.asarray(raster) > 0
        if (occupied & pixels).any():
            raise ValueError(f"Overlapping object silhouettes in {name}")
        occupied |= pixels
        grids.append(np.asarray(raster.resize((16, 16), Image.Resampling.BOX)) / 255)
    return np.stack(grids)


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(pngs, axes, meta, displacement):
    import torch

    exp = QueryExperiment()
    if tuple(meta["layers"]) != exp.layers or tuple(meta["shape"]) != (len(exp.layers), *exp.shape):
        raise ValueError("The frozen fit does not match the model query layout.")
    fixed = Image.open(io.BytesIO(pngs[0])).convert("RGB")
    receiver = exp.runner(fixed, [PROMPT])
    baseline_logits, baseline_trace = exp.trace(receiver, record_attention=True)
    baseline_q = exp.queries(baseline_trace)
    applied = displacement * meta["steering_scale"]
    deltas = applied @ axes.T
    edited_logits, edited_attention, native_q, native_logits, native_attention = [], [], [], [], []

    def attention(trace):
        return torch.cat([trace[layer]["attention"] for layer in exp.layers]).float().cpu().numpy()

    for i, (delta, png) in enumerate(zip(deltas, pngs[1:], strict=True)):
        edit = torch.from_numpy(delta).to(baseline_q).reshape_as(baseline_q)
        scores, trace = exp.trace(receiver, exp.source(baseline_q + edit), record_attention=True)
        if i == 0:
            torch.testing.assert_close(scores, baseline_logits, rtol=0, atol=0)
            np.testing.assert_allclose(attention(trace), attention(baseline_trace), atol=1e-6, rtol=1e-4)
        edited_logits.append(scores[0].numpy())
        edited_attention.append(attention(trace))
        image = Image.open(io.BytesIO(png)).convert("RGB")
        scores, trace = exp.trace(exp.runner(image, [PROMPT]), record_attention=True)
        native_q.append(exp.queries(trace)[0].cpu().numpy())
        native_logits.append(scores[0].numpy())
        native_attention.append(attention(trace))
        print(f"Measured diagonal sample {i + 1}/{len(deltas)}", flush=True)

    q = np.stack(native_q)
    q_delta = (q.astype(float) - q[0]).reshape(len(q), -1)
    projected = q_delta @ np.linalg.pinv(axes.astype(float)).T
    buffer = io.BytesIO()
    np.savez_compressed(buffer, edited_logits=edited_logits, edited_attention=edited_attention,
                        native_logits=native_logits, native_attention=native_attention, native_q=q,
                        projected=projected, applied=applied, displacement=displacement, axes=axes)
    return buffer.getvalue()


def stage_balanced_cool(source, directory, names):
    directory.mkdir(parents=True, exist_ok=True)
    source_frames = {}
    for name in names:
        source_name = "f-balanced-cool" if name == "fixed" else f"moves/{name}"
        original = source / f"{source_name}.png"
        target = directory / f"{name}.png"
        with Image.open(original) as image:
            if image.size != (2 * SIZE, 2 * SIZE):
                raise ValueError(f"Expected an 896 px source rendering: {original}")
            image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(target)
        polygons = original.with_suffix(".json")
        shutil.copyfile(polygons, target.with_suffix(".json"))
        source_frames[name] = {
            "source": str(original), "source_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "model_input_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "silhouette_sha256": hashlib.sha256(polygons.read_bytes()).hexdigest(),
        }
    return {
        "scene_style": "f-balanced-cool", "source_size": [2 * SIZE, 2 * SIZE],
        "model_input_size": [SIZE, SIZE], "resampling": "Pillow Lanczos on source RGB",
        "palette": dict(zip((obj["color"] for obj in OBJECTS), ("#BE3B2F", "#587C9F", "#C6A554", "#4B9443"))),
        "motion_pyramid_slot": [1.04, -0.08], "source_frames": source_frames,
    }


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure_head_maps(png, expected_logits, expected_attention):
    import torch
    from experiments.visual_binding.binding.readout_closure import run_trace

    exp = QueryExperiment()
    image = Image.open(io.BytesIO(png)).convert("RGB")
    runner = exp.runner(image, [PROMPT])
    logits, trace, _ = run_trace(runner, None, [exp.placeholder] * 2, {}, capture=True,
                                 capture_head_attention=True)
    attention = torch.stack([trace[layer]["head_attention"][0].cpu() for layer in exp.layers])
    torch.testing.assert_close(logits[0], torch.from_numpy(expected_logits), rtol=0, atol=0)
    torch.testing.assert_close(attention.mean(dim=1), torch.from_numpy(expected_attention),
                               rtol=1e-4, atol=1e-6)
    return attention.numpy()


@app.local_entrypoint()
def main(blender: str = "blender", render_only: bool = False, reuse_renders: bool = False,
         scene_look_study: str = "", head_maps_only: bool = False):
    if head_maps_only:
        root = ROOT.with_name("ceramic-diagonal-balanced-cool")
        manifest = json.loads((root / "manifest.json").read_text())
        png = (root / "renders" / "fixed.png").read_bytes()
        model = model_args(manifest["fit_seed"])
        expected_hash = manifest["source_frames"]["fixed"]["model_input_sha256"]
        if (manifest["prompt"] != PROMPT or manifest["revision"] != model.revision
                or manifest["model"] != model.model or hashlib.sha256(png).hexdigest() != expected_hash):
            raise ValueError("The fixed input or model does not match the balanced-cool run.")
        with np.load(root / "forwards.npz") as prior:
            attention = measure_head_maps.remote(png, prior["edited_logits"][0], prior["edited_attention"][0])
        head_count = manifest["shape"][1]
        heads = [(layer, head) for layer in manifest["layers"] for head in range(head_count)]
        if (attention.shape != (len(manifest["layers"]), head_count, 256)
                or not np.all(np.isfinite(attention)) or np.any(attention < 0)
                or np.any(attention.sum(axis=-1) > 1 + 1e-6)):
            raise ValueError("Unexpected head attention output.")
        np.savez_compressed(root / "head_attention.npz", heads=heads, attention=attention.reshape(-1, 256))
        return

    root = ROOT.with_name("ceramic-diagonal-balanced-cool") if scene_look_study else ROOT
    directory = root / "renders"
    positions = np.linspace(SLOTS[0], SLOTS[-1], 13)
    names = ["fixed", *(f"move-{i:02d}" for i in range(len(positions)))]
    scene_meta = {}
    if scene_look_study:
        scene_meta = stage_balanced_cool(Path(scene_look_study), directory, names)
    elif not reuse_renders and render(blender, directory, positions) != names:
        raise ValueError("Unexpected render order")
    coverage = np.stack([masks(directory, name) for name in names])
    if render_only:
        return
    axes, meta = load_fit()
    data = measure.remote([(directory / f"{name}.png").read_bytes() for name in names],
                          axes, meta, positions - positions[0])
    (root / "forwards.npz").write_bytes(data)
    np.save(root / "patch_coverage.npy", coverage)
    manifest = {**meta, **scene_meta, "model": model_args(meta["fit_seed"]).model, "prompt": PROMPT,
                "objects": OBJECTS, "fixed_slots": SLOTS, "motion_positions": positions.tolist(),
                "candidates": COLORS_LIST, "frames": names,
                "attention": "Last-token probability on each image patch, averaged over heads within each layer."}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
