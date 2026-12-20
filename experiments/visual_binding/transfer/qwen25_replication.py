"""Replicate selection, visual readout, and spatial query experiments on Qwen2.5-VL."""

import gzip
import hashlib
import json
from pathlib import Path

import modal
import numpy as np

from experiments.visual_binding.dataset import render
from experiments.visual_binding.modal_app import gpu_options, model_args, model_specification
from experiments.visual_binding.steering.native_binding_ablation import ablate, receiver_scene
from experiments.visual_binding.steering.native_query_translation import LAYOUTS, OUTPUT, POSITIONS, measure_scene, scene as motion_scene
from experiments.visual_binding.binding.readout_closure import run_trace
from experiments.visual_binding.binding.selection_readout import READ_ONLY, ROOT as PATCH_ROOT, Runner, edit, positions_by_site, stimuli
from experiments.visual_binding.steering.spatial_axes import (
    COLORS_LIST, SEED, SHAPES, SIZE, QueryExperiment, choose_scale, collect, fit, fit_controls,
    questions, render_grid, test_scene,
)

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
ROOT = OUTPUT / "qwen25-visual-binding-replication"
app = modal.App("qwen25-visual-binding-replication")


def experiment(seed):
    args = model_args(seed)
    args.model, args.revision = MODEL, REVISION
    return QueryExperiment(args), model_specification(args)


def patch_case(exp, case, config):
    from PIL import Image
    import torch

    group, original = case
    path = PATCH_ROOT / "data" / original["image"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != original["image_sha256"]:
        raise ValueError(f"Unexpected source image: {path}")
    base = original["objects"]
    strict, crossed, control, prompts, refs, candidates, labels = stimuli(
        base, config, group["group_id"], "shape_color")

    def image(objects):
        return render(objects, config["size"], group["radius"], group["background"])

    with Image.open(path) as raw:
        base_image = raw.convert("RGB")
    runner = Runner(exp.backend, [base_image, image(strict), image(crossed), image(control)], prompts, candidates)
    positions = positions_by_site(runner, prompts, refs)
    colors = [obj["color"] for obj in base]
    new_colors = [color for color in candidates if color not in colors][:2]
    replacement = [{**obj, "color": color} for obj, color in zip(base, new_colors)]
    receiver = Runner(exp.backend, [image(replacement)], prompts, candidates)
    return runner, positions, labels, receiver, [candidates.index(c) for c in new_colors], (base, strict, crossed, control)


def fixed_visual(runner, state, layer):
    return layer, state["res", layer][:, runner.start:runner.end]


def patch_sweep(runner, depths):
    records = {("res", l) for l in depths}
    baseline, states = runner.run(record=records)
    strict, donor = runner.run(layout=1, record=records)
    own, _ = runner.run(image=fixed_visual(runner, states, depths[0]))
    np.testing.assert_array_equal(own.numpy(), baseline.numpy())
    values = {l: runner.run(image=fixed_visual(runner, donor, l))[0][0].tolist() for l in depths}
    return baseline[0].tolist(), strict[0].tolist(), values, donor


def text_sweep(runner, sites, fixed_layer, donor, layers):
    image = fixed_visual(runner, donor, fixed_layer)
    records = {("res", layer) for layer in layers}
    baseline, _ = runner.run(image=image)
    results = {}
    for name, layout in (("crossed", 2), ("same_selection", 3)):
        _, source = runner.run(layout=layout, record=records)
        results[name] = {
            site: {layer: runner.run(image=image, edits=[edit("res", layer, sites[site], source["res", layer])])[0][0].tolist()
                   for layer in layers}
            for site in ("referent", "last-0")
        }
    return baseline[0].tolist(), results


def readout(exp, runner, receiver, fixed_layer):
    import torch

    region = exp.placeholder
    all_heads = exp.heads["all"]
    layers = tuple(layer for layer in exp.layers if layer > fixed_layer)
    if not layers:
        raise ValueError("Discovery left no layers for late readout.")
    groups = {"late": {layer: all_heads[layer] for layer in layers}}

    def trace(target, plan=()):
        return run_trace(target, None, [region] * 2, groups, plan=plan, capture=True)[0:2]

    base, base_trace = trace(runner)
    other, other_trace = trace(receiver)

    def source_q(q):
        return {layer: {"q_raw": exp.source(q)[layer]["q_raw"]} for layer in layers}

    orig_q = exp.queries(base_trace)
    base_q = exp.queries(other_trace)
    def transplant(mode, source, mask):
        return [(mode, "last", "late", mask, source, "all")]

    noop, _ = trace(receiver, transplant("q_image_raw", source_q(base_q), region))
    np.testing.assert_array_equal(noop.numpy(), other.numpy())
    tests = {}
    for name, q in (("same_side_q", orig_q), ("opposite_side_q", orig_q.flip((0,)))):
        tests[name] = trace(receiver, transplant("q_image_raw", source_q(q), region))[0].tolist()
    grid = torch.ones((2, 1, 256, 1), device=exp.backend.device, dtype=torch.bool)
    for mode in ("v", "k"):
        tests[f"{mode}_forward"] = trace(runner, transplant(mode, other_trace, grid))[0].tolist()
        tests[f"{mode}_reverse"] = trace(receiver, transplant(mode, base_trace, grid))[0].tolist()
    left = torch.arange(256, device=exp.backend.device) % 16 < 8
    target = torch.stack((left, ~left))[:, None, :, None]
    tests["v_target_half"] = trace(runner, transplant("v", other_trace, target))[0].tolist()
    tests["v_other_half"] = trace(runner, transplant("v", other_trace, ~target))[0].tolist()
    tests["source"] = base.tolist()
    tests["receiver"] = other.tolist()
    return tests


def relay_restore(exp, runner, sites, visual, referent_layer):
    import torch

    positions = sites["referent"]
    if not torch.equal(positions[0], positions[1]):
        raise ValueError("Matched referent token span required for the relay intervention.")
    start, end = int(positions.min()), int(positions.max()) + 1
    mask = torch.ones((2, 1, end - start, 1), device=exp.backend.device, dtype=torch.bool)
    capture_mask = mask[0, ..., 0][None, :, None, :]
    _, crossed = runner.run(layout=2, record={('res', referent_layer)})
    rescue = edit("res", referent_layer, positions, crossed["res", referent_layer])

    def trace(groups, text_edit=None, plan=()):
        return run_trace(runner, visual, [capture_mask] * 2, groups, plan=plan,
                         text_edit=text_edit, capture=True, edge_span=(start, end))[:2]

    layers = [layer for layer in exp.layers if layer > referent_layer]
    all_heads = exp.heads["all"]
    windows = {name: {layer: all_heads[layer] for layer in window} for name, window in
               (("all", layers), ("first_six", layers[:6]), ("remaining", layers[6:])) if window}
    baseline, source = trace(windows)
    rescued, _ = trace(windows, text_edit=rescue)
    results = {"baseline": baseline.tolist(), "rescue": rescued.tolist()}
    for window in windows:
        plan = [("v", "post", window, mask, source, "all")]
        results[f"restore_{window}"] = trace(windows, text_edit=rescue, plan=plan)[0].tolist()
    return {"windows": {name: list(group) for name, group in windows.items()}, "logits": results}


def occurrences(rows, getter, column):
    scores = np.concatenate([np.asarray(getter(row)) for row in rows])
    labels = np.concatenate([np.asarray(row["labels"])[:, column] for row in rows])
    margin = scores[np.arange(len(scores)), labels] - np.where(
        np.arange(scores.shape[1]) == labels[:, None], -np.inf, scores).max(axis=1)
    return int((scores.argmax(axis=1) == labels).sum()), float(margin.mean())


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def binding(discovery_count, holdout_count):
    manifest = json.loads((PATCH_ROOT / "data/manifest.json").read_text())
    cfg = manifest["config"]
    exp, model = experiment(cfg["seed"])
    cases = [(group, next(s for s in group["scenes"] if s["variant"] == "base"))
             for group in manifest["groups"]]
    cases = [(g, s) for g, s in cases if all(obj["shape"] in SHAPES for obj in s["objects"])]
    total = discovery_count + holdout_count
    if total > len(cases):
        raise ValueError(f"Only {len(cases)} original eligible groups.")
    depths = tuple(range(3, len(exp.backend.model.model.language_model.layers) - 2, 2))
    text_depths = tuple(range(10, 23))
    discovery = []
    for group in cases[:discovery_count]:
        runner, _, labels, _, _, objects = patch_case(exp, group, cfg)
        baseline, strict, visual, _ = patch_sweep(runner, depths)
        discovery.append(dict(scene=group[0]["group_id"], labels=labels, baseline=baseline,
                              strict=strict, visual=visual, objects=objects))
    pairs = [(a, b) for a in depths for b in depths if a < b and b < exp.layers[-2]]
    early, late = max(pairs, key=lambda p: tuple(np.add(
        occurrences(discovery, lambda r: r["visual"][p[0]], 2),
        occurrences(discovery, lambda r: r["visual"][p[1]], 1),
    )))
    for row, group in zip(discovery, cases[:discovery_count], strict=True):
        runner, sites, _, _, _, _ = patch_case(exp, group, cfg)
        _, donor = runner.run(layout=1, record={("res", late)})
        fixed, text = text_sweep(runner, sites, late, donor, text_depths)
        row.update(fixed=fixed, text=text)
    selected = {site: max(text_depths, key=lambda depth:
                          occurrences(discovery, lambda r: r["text"]["crossed"][site][depth], 2))
                for site in ("referent", "last-0")}
    print(f"Discovered visual patches L{early}/L{late}, text patches {selected}", flush=True)
    holdout = []
    for group in cases[discovery_count:total]:
        runner, sites, labels, receiver, recolored, objects = patch_case(exp, group, cfg)
        baseline, strict, visual, donor = patch_sweep(runner, (early, late))
        fixed, text = text_sweep(runner, sites, late, donor, sorted(set(selected.values())))
        scores = readout(exp, runner, receiver, late)
        relay = relay_restore(exp, runner, sites, fixed_visual(runner, donor, late), selected["referent"])
        holdout.append(dict(scene=group[0]["group_id"], labels=labels, objects=objects, baseline=baseline,
                            strict=strict, visual=visual, fixed=fixed, text=text, readout=scores,
                            recolored_colors=recolored, relay=relay))
        print(f"Binding holdout {group[0]['group_id']} complete", flush=True)
    return dict(model=model, dataset_id=manifest["dataset_id"], candidates=COLORS_LIST, task="shape_color",
                early=early, late=late, selection_sites=selected, discovery=discovery, holdout=holdout)


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def geometry(train, validation, test, motion, ablation_count):
    import torch

    exp, model = experiment(SEED)
    q, xy, ids, train_predictions = collect(exp, train)
    axes, intercept = fit(q, xy, ids)
    random, rank_one, singular = fit_controls(axes)

    def corner_rows(count, split, scale=None):
        return [row for i in range(count) for row in
                test_scene(exp, i, split, axes, intercept, random, rank_one, ("shape",), selected_scale=scale)]

    validation_rows = corner_rows(validation, 1)
    scale, validation_scores = choose_scale(validation_rows)
    corners = corner_rows(test, 2, scale)
    print(f"Corner tests complete with scale {scale:g}", flush=True)
    motion_records = []
    for layout in LAYOUTS:
        for index in range(motion):
            record = measure_scene(exp, index, layout, exp.layers)
            motion_records.append(record)
            print(f"Motion {layout}/{index} complete", flush=True)
    restricted = axes.to(device=exp.backend.device, dtype=torch.double).reshape(len(exp.layers), -1, 2)[1:]
    ablations = []
    for index in range(ablation_count):
        slots, objects, background = receiver_scene(index)
        image, mask = render_grid(slots, objects, background)
        runner = exp.runner(image, questions(slots, objects, "shape"))
        logits, trace = exp.trace(runner, record_attention=True)
        native = exp.queries(trace)
        outcomes, coordinates = ablate(exp, runner, mask, native[:1], native, restricted, logits, trace)
        ablations.append(dict(scene=index, slots=slots, objects=objects, outcomes=outcomes, coordinates=coordinates))
    meta = dict(model=model, layers=exp.layers, head_shape=exp.shape, candidates=COLORS_LIST,
                train_groups=train, train_predictions=train_predictions, selected_scale=scale,
                validation_scores=validation_scores, validation=validation_rows, corners=corners, ablations=ablations,
                axis_singular_values=singular.tolist(), motion_positions=POSITIONS)
    return meta, {"axes": axes.numpy(), "intercept": intercept.numpy(),
                  "random_axes": random.numpy(), "rank_one_axes": rank_one.numpy()}, motion_records


@app.local_entrypoint()
def main(study: str = "both", train: int = 24, validation: int = 8, test: int = 24, motion: int = 8,
         ablation_count: int = 12, discovery: int = 4, holdout: int = 6):
    if study not in ("both", "binding", "geometry"):
        raise ValueError("Select both, binding, or geometry.")
    ROOT.mkdir(parents=True, exist_ok=True)
    binding_job = binding.spawn(discovery, holdout) if study in ("both", "binding") else None
    geometry_job = geometry.spawn(train, validation, test, motion, ablation_count) if study != "binding" else None
    if binding_job is not None:
        result = binding_job.get()
        with gzip.open(ROOT / "binding.json.gz", "wt") as handle:
            json.dump(result, handle)
    if geometry_job is not None:
        meta, arrays, records = geometry_job.get()
        np.savez_compressed(ROOT / "fit.npz", **arrays)
        with gzip.open(ROOT / "geometry.json.gz", "wt") as handle:
            json.dump(meta, handle)
        for index, layout, content in records:
            (ROOT / f"motion-{layout}-{index:02d}.npz").write_bytes(content)
