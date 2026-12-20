"""Test whether the L15 referring-token rescue uses the frozen spatial query plane."""

import gzip
import hashlib
import io
import json
from pathlib import Path

import modal

from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.steering.native_query_translation import OUTPUT, load_fit
from experiments.visual_binding.binding.readout_closure import get_visual, run_trace
from experiments.visual_binding.binding.selection_readout import (
    LATE, READ_ONLY, ROOT, SHAPES, Runner, edit, positions_by_site, stimuli,
)

app = modal.App("visual-binding-rescue-spatial-plane")
SEED = 20261209


def components(delta, axes):
    """Project in the stacked space and match controls within each layer."""
    import torch

    coordinates = delta.flatten(1) @ torch.linalg.pinv(axes.flatten(0, 1)).T
    projected = torch.einsum("bq,lhq->blh", coordinates, axes)
    local_basis, _ = torch.linalg.qr(axes)

    def match_off_plane(source):
        local_coefficients = torch.einsum("blh,lhq->blq", source, local_basis)
        residual = source - torch.einsum("blq,lhq->blh", local_coefficients, local_basis)
        residual_norm = residual.norm(dim=-1, keepdim=True)
        matched = residual * (projected.norm(dim=-1, keepdim=True) / residual_norm.clamp_min(1e-12))
        torch.testing.assert_close(matched.norm(dim=-1), projected.norm(dim=-1), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(torch.einsum("blh,lhq->blq", matched, local_basis),
                                   torch.zeros_like(local_coefficients), rtol=0, atol=1e-10)
        return matched

    generator = torch.Generator().manual_seed(SEED)
    random = torch.randn(delta.shape, generator=generator, dtype=delta.dtype).to(delta.device)
    return coordinates, projected, match_off_plane(delta), match_off_plane(random)


def measure_case(runner, strict, questions, refs, axes, layers, shape, cfg, group):
    import torch
    from experiments.visual_binding.model import visual_geometry

    heads = list(range(shape[1]))
    groups = {"all": {layer: heads for layer in layers}}
    grid = runner.inputs_base["image_grid_thw"][0].cpu().tolist()
    coverage = visual_geometry(grid, 2, cfg["size"], strict, group["radius"])["merged_coverage"]
    masks = torch.as_tensor(coverage > 0, device=runner.backend.device)
    side_masks = [mask[None, None, None, :] for mask in masks]
    region = torch.ones((1, 1, 1, 256), device=runner.backend.device, dtype=torch.bool)
    positions = positions_by_site(runner, questions, refs)["referent"]
    fixed = (LATE, get_visual(runner, 1))
    _, crossed = runner.run(layout=2, record={("res", LATE)})
    rescue = edit("res", LATE, positions, crossed["res", LATE])

    def trace(plan=(), text_edit=None):
        return run_trace(runner, fixed, side_masks, groups, plan=plan, text_edit=text_edit,
                         capture=True, capture_attention=True)

    base_logits, base_trace, base = trace()
    rescue_logits, rescue_trace, rescued = trace(text_edit=rescue)
    base_state = base["res", LATE]
    rescue_state = rescued["res", LATE]
    unchanged = torch.ones(base_state.shape[:2], dtype=torch.bool, device=base_state.device)
    unchanged.scatter_(1, positions, False)
    torch.testing.assert_close(base_state[unchanged], rescue_state[unchanged], rtol=0, atol=0)
    assert (base_state[~unchanged] != rescue_state[~unchanged]).any()

    def queries(captured):
        return torch.stack([captured[layer]["q_raw"][:, :, -1] for layer in layers], dim=1)

    def save(logits, captured):
        attention = torch.stack([captured[layer]["attention"] for layer in layers], dim=1)
        return {"logits": logits.tolist(), "side_attention": (attention @ masks.float().T).tolist()}

    base_q, rescue_q = queries(base_trace), queries(rescue_trace)
    delta = (rescue_q.double() - base_q.double()).flatten(2)
    coordinates = delta.flatten(1) @ torch.linalg.pinv(axes.flatten(0, 1)).T
    full_projection = torch.einsum("bq,lhq->blh", coordinates, axes)
    # At the input to L16, the final token has yet to attend to the edited referent.
    torch.testing.assert_close(delta[:, 0], torch.zeros_like(delta[:, 0]), rtol=0, atol=0)
    _, projected, off_plane, random = components(delta[:, 1:], axes[1:])

    def after_first_read(values):
        return torch.cat((torch.zeros_like(delta[:, :1]), values), dim=1)
    results = {"base": save(base_logits, base_trace), "rescue": save(rescue_logits, rescue_trace)}
    conditions = {
        "zero_delta": ("q_image_raw_delta", torch.zeros_like(delta)),
        "remove_plane": ("q_image_raw_delta", -after_first_read(projected)),
        "remove_matched_rescue_residual": ("q_image_raw_delta", -after_first_read(off_plane)),
        "remove_matched_random": ("q_image_raw_delta", -after_first_read(random)),
        "clamp_to_base": ("q_image_raw", base_q),
    }
    for name, (mode, source) in conditions.items():
        source = source.reshape(len(delta), *shape).float()
        donor = {layer: {"q_raw": source[:, i, :, None]} for i, layer in enumerate(layers)}
        logits, captured, _ = trace(plan=[(mode, "last", "all", region, donor, "all")], text_edit=rescue)
        if name == "zero_delta":
            torch.testing.assert_close(logits, rescue_logits, rtol=0, atol=0)
        results[name] = save(logits, captured)

    x_axis = axes[:, :, 0]
    signed_steps = torch.tensor([1.5, -1.5], device=delta.device, dtype=delta.dtype)
    expected = signed_steps[:, None, None] * x_axis
    cosine = torch.nn.functional.cosine_similarity(delta, expected, dim=-1)
    gain = (delta * expected).sum(dim=-1) / expected.square().sum(dim=-1)
    geometry = {
        "coordinates": coordinates.tolist(),
        "layer_gain_along_horizontal": gain.tolist(),
        "layer_cosine_with_horizontal": cosine.tolist(),
        "layer_delta_norm": delta.norm(dim=-1).tolist(),
        "layer_full_projection_norm": full_projection.norm(dim=-1).tolist(),
        "layer_removed_norm": after_first_read(projected).norm(dim=-1).tolist(),
    }
    return results, geometry, base_q.float().cpu().numpy(), rescue_q.float().cpu().numpy()


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(direction, axes, meta, count, skip):
    import numpy as np
    import torch
    from PIL import Image
    from experiments.visual_binding.collect import backend_from_args
    from experiments.visual_binding.dataset import render

    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    cfg = manifest["config"]
    args = model_args(cfg["seed"])
    if args.revision != meta["revision"]:
        raise ValueError("The rescue checkpoint differs from the frozen fit.")
    backend = backend_from_args(args, cfg["size"])
    blocks = backend.model.model.language_model.layers
    layers = list(range(LATE + 1, len(blocks)))
    attn = blocks[layers[0]].self_attn
    shape = (len(layers), attn.num_heads, attn.head_dim)
    if meta["layers"] != layers or tuple(meta["shape"]) != shape:
        raise ValueError("The frozen fit does not match the rescue query layout.")
    axes = torch.from_numpy(axes).to(device=backend.device, dtype=torch.double).reshape(len(layers), -1, 2)
    eligible = [g for g in manifest["groups"] if all(
        obj["shape"] in SHAPES for s in g["scenes"] if s["variant"] == "base" for obj in s["objects"]
    )]
    rows, base_queries, rescue_queries = [], [], []
    for group in eligible[skip:skip+count]:
        original = next(s for s in group["scenes"] if s["variant"] == "base")
        path = ROOT / "data" / original["image"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == original["image_sha256"]
        with Image.open(path) as image:
            base_image = image.convert("RGB")
        strict, crossed, _, questions, refs, candidates, labels = stimuli(
            original["objects"], cfg, group["group_id"], direction
        )
        images = [base_image, *(render(items, cfg["size"], group["radius"], group["background"])
                                for items in (strict, crossed))]
        runner = Runner(backend, images, questions, candidates)
        results, geometry, base_q, rescue_q = measure_case(runner, strict, questions, refs, axes,
                                                            layers, shape, cfg, group)
        rows.append({"group": group["group_id"], "labels": labels, "candidates": candidates,
                     "questions": questions, "results": results, "geometry": geometry})
        base_queries.append(base_q)
        rescue_queries.append(rescue_q)
        print(f"{direction} {group['group_id']} complete", flush=True)
    if len(rows) != count:
        raise ValueError("The archive contains too few eligible scene groups.")
    buffer = io.BytesIO()
    np.savez_compressed(buffer, base_q=base_queries, rescue_q=rescue_queries)
    return direction, manifest["dataset_id"], rows, buffer.getvalue()


@app.local_entrypoint()
def main(count: int = 10, skip: int = 0, label: str = "rescue-spatial-plane"):
    if count < 1 or skip < 0 or skip + count > 10:
        raise ValueError("Select nonempty groups from the archived ten-group rescue study.")
    axes, meta = load_fit()
    output = OUTPUT / label
    output.mkdir(parents=True, exist_ok=True)
    directions = ("shape_color", "color_shape")
    runs = {}
    for direction, dataset_id, rows, data in measure.starmap(
        [(direction, axes, meta, count, skip) for direction in directions], order_outputs=False
    ):
        (output / f"{direction}.npz").write_bytes(data)
        runs[direction] = {"dataset_id": dataset_id, "rows": rows}
    with gzip.open(output / "results.json.gz", "wt") as stream:
        json.dump({**meta, "control_seed": SEED, "skip": skip, "runs": runs}, stream)
