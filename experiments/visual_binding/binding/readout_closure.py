"""Test visual readout closure with grouped attention-edge interventions."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import modal

from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.binding.selection_readout import (
    LATE, READ_ONLY, ROOT, SHAPES, Runner, edit, positions_by_site, stimuli,
)

app = modal.App("visual-binding-readout-closure")


def bind_attention(attn, runner, trace, interventions, handles):
    """Modify selected query outputs while leaving the image stream native."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    data = {}
    vis = slice(runner.start, runner.end)

    def input_hook(module, args, kwargs):
        data.update(kwargs)

    def projection(name):
        def hook(module, args, output):
            data[name] = output
        return hook

    def attention_output(module, args):
        native = args[0]
        batch, length, _ = native.shape
        dim, nh = attn.head_dim, attn.num_heads
        q, k, v = (data[name].view(batch, length, -1, dim).transpose(1, 2) for name in "qkv")
        raw_q = q
        q, k = apply_multimodal_rotary_pos_emb(
            q, k, *data["position_embeddings"], attn.rope_scaling["mrope_section"])
        k, v = (repeat_kv(t, attn.num_key_value_groups) for t in (k, v))

        def mask_for(pos):
            mask = data.get("attention_mask")
            if mask is not None:
                return mask[..., pos, :length].contiguous()
            keys = torch.arange(length, device=q.device)
            return (keys[None] <= keys[pos, None])[None, None]

        def scores_for(queries, keys):
            return (queries.float() @ keys.float().transpose(-1, -2)) * attn.scaling

        def normalize(scores, mask):
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, -torch.inf)
            else:
                scores = scores + mask
            return scores.softmax(-1)

        if trace is not None:
            post = slice(runner.end, length)
            p = normalize(scores_for(q[:, :, post], k), mask_for(post))
            image_weights = p[..., vis]
            reference = native.view(batch, length, nh, dim)[:, post].transpose(1, 2)
            torch.testing.assert_close((p @ v.float()).to(reference.dtype), reference, rtol=.025, atol=.06)
            trace.update({"q": q[:, :, post].clone(), "q_raw": raw_q[:, :, post].clone(), "k": k[:, :, vis].clone(), "v": v[:, :, vis].clone(),
                          "all": image_weights @ v[:, :, vis].float(),
                          "left": (image_weights * trace["regions"][0]) @ v[:, :, vis].float(),
                          "right": (image_weights * trace["regions"][1]) @ v[:, :, vis].float()})
            if trace.get("capture_attention"):
                trace["attention"] = image_weights[:, :, -1].mean(dim=1)
            if trace.get("capture_head_attention"):
                trace["head_attention"] = image_weights[:, :, -1].clone()

        if interventions:
            output = native.view(batch, length, nh, dim).clone()
            for mode, qs, hs, region, donor, kind in interventions:
                pos = slice(-1, None) if qs == "last" else slice(runner.end, length)
                qq, kk, vv = q[:, hs, pos], k[:, hs], v[:, hs]
                mask = mask_for(pos)
                here = native.view(batch, length, nh, dim)[:, pos, hs].transpose(1, 2)
                if mode in ("qv", "qkv", "q_image_v"):
                    source_q = donor["q"][:, hs]
                    if qs == "last":
                        source_q = source_q[:, :, -1:]
                    vv = vv.clone()
                    vv[:, :, vis] = torch.where(region, donor["v"][:, hs], vv[:, :, vis])
                    if mode == "qkv":
                        kk = kk.clone()
                        kk[:, :, vis] = torch.where(region, donor["k"][:, hs], kk[:, :, vis])
                    if mode == "q_image_v":
                        scores = scores_for(qq, kk)
                        scores[..., vis] = scores_for(source_q, kk[:, :, vis])
                        updated = (normalize(scores, mask) @ vv.float()).to(here.dtype)
                    else:
                        updated = F.scaled_dot_product_attention(
                            source_q.contiguous(), kk.contiguous(), vv.contiguous(),
                            attn_mask=mask, scale=attn.scaling)
                elif mode in ("k", "kv"):
                    kk = kk.clone()
                    kk[:, :, vis] = torch.where(region, donor["k"][:, hs], kk[:, :, vis])
                    if mode == "kv":
                        vv = vv.clone()
                        vv[:, :, vis] = torch.where(region, donor["v"][:, hs], vv[:, :, vis])
                    updated = F.scaled_dot_product_attention(qq.contiguous(), kk.contiguous(), vv.contiguous(),
                                                            attn_mask=mask, scale=attn.scaling)
                elif mode in ("q", "q_image", "q_image_raw", "q_image_raw_delta"):
                    is_raw = mode in ("q_image_raw", "q_image_raw_delta")
                    source_q = donor["q_raw" if is_raw else "q"][:, hs]
                    if qs == "last":
                        source_q = source_q[:, :, -1:]
                    if mode == "q_image_raw_delta":
                        source_q = (raw_q[:, hs, pos].float() + source_q).to(raw_q.dtype)
                    if is_raw:
                        cos, sin = (table[..., pos, :] for table in data["position_embeddings"])
                        source_q, _ = apply_multimodal_rotary_pos_emb(
                            source_q, source_q, cos, sin, attn.rope_scaling["mrope_section"])
                    if mode == "q":
                        updated = F.scaled_dot_product_attention(
                            source_q.contiguous(), kk.contiguous(), vv.contiguous(),
                            attn_mask=mask, scale=attn.scaling)
                    else:
                        scores = scores_for(qq, kk)
                        live = normalize(scores, mask)
                        replacement = scores_for(source_q, kk[:, :, vis])
                        if "head_mask" in donor:
                            replacement = torch.where(donor["head_mask"][:, hs, None, None],
                                                      replacement, scores[..., vis])
                        scores[..., vis] = replacement
                        patch = normalize(scores, mask)
                        if trace is not None and trace.get("capture_attention"):
                            assert qs == "last" and len(hs) == nh
                            trace["attention"] = patch[:, :, -1, vis].mean(dim=1)
                        updated = (here.float() + (patch - live) @ vv.float()).to(here.dtype)
                else:
                    p = normalize(scores_for(qq, kk), mask)[..., vis]
                    if mode == "v":
                        delta = (p * region[..., 0].unsqueeze(-2)) @ (
                            donor["v"][:, hs].float() - vv[:, :, vis].float())
                    else:
                        current = (p * region[..., 0].unsqueeze(-2)) @ vv[:, :, vis].float()
                        source = donor[kind][:, hs]
                        if qs == "last":
                            source = source[:, :, -1:]
                        delta = source - current
                    updated = (here.float() + delta).to(here.dtype)
                output[:, pos, hs] = updated.transpose(1, 2)
            return (output.flatten(2), *args[1:])

    handles.append(attn.register_forward_pre_hook(input_hook, with_kwargs=True))
    for name in "qkv":
        handles.append(getattr(attn, f"{name}_proj").register_forward_hook(projection(name)))
    handles.append(attn.o_proj.register_forward_pre_hook(attention_output))


def run_trace(runner, image, regions, groups, plan=(), text_edit=None, capture=False, prefix=None, edge_span=None,
              capture_attention=False, capture_head_attention=False):
    scheduled = defaultdict(list)
    for mode, query, group, region, donor, kind in plan:
        for layer, heads in groups[group].items():
            scheduled[layer].append((mode, query, heads, region, donor[layer], kind))
    traces, handles = {}, []
    span = runner if edge_span is None else SimpleNamespace(start=edge_span[0], end=edge_span[1])
    try:
        for layer in range(LATE + 1, len(runner.blocks)):
            trace = {"regions": regions, "capture_attention": capture_attention} if capture else None
            if trace is not None:
                trace["capture_head_attention"] = capture_head_attention
                traces[layer] = trace
            if capture or scheduled[layer]:
                bind_attention(runner.blocks[layer].self_attn, span, trace, scheduled[layer], handles)
        logits, saved = runner.run(image=image, edits=[text_edit] if text_edit else [],
                                   prefix=prefix, record={("res", LATE)} if capture else ())
    finally:
        for handle in handles:
            handle.remove()
    return logits[0], traces, saved


def get_visual(runner, layout):
    _, saved = runner.run(layout=layout, record={("res", LATE)})
    return saved["res", LATE][:, runner.start:runner.end]


def measure_case(runner, layouts, refs, questions, labels, direction, strict, cfg, group, top, study):
    import numpy as np
    import torch
    from experiments.visual_binding.model import visual_geometry

    layers = range(LATE + 1, len(runner.blocks))
    heads = list(range(runner.blocks[LATE+1].self_attn.num_heads))
    lookup = defaultdict(list)
    for layer, head in top:
        lookup[layer].append(head)
    groups = {"all": {l: heads for l in layers},
              "early": {l: heads for l in layers if l <= 21},
              "late": {l: heads for l in layers if l > 21},
              "even": {l: heads[::2] for l in layers},
              "odd": {l: heads[1::2] for l in layers},
              "top": dict(lookup),
              "rest": {l: [h for h in heads if h not in lookup[l]] for l in layers}}
    grid = runner.inputs_base["image_grid_thw"][0].cpu().tolist()
    coverage = visual_geometry(grid, 2, cfg["size"], strict, group["radius"])["merged_coverage"]
    # When changing shape, include the union of the old and counterfactual silhouettes.
    for i, objects in enumerate(layouts):
        other = visual_geometry(grid, 2, cfg["size"], objects, group["radius"])["merged_coverage"]
        coverage[i] = np.maximum(coverage[i], other[i])
    obj = torch.as_tensor(coverage > 0, device=runner.backend.device)
    assert obj.shape == (2, 256) and not (obj[0] & obj[1]).any()
    old, other = obj[:, None, :, None], obj.flip(0)[:, None, :, None]
    grid_mask = torch.ones_like(old)
    spatial = {"object": old, "other": other, "outside": ~old, "grid": grid_mask}
    # These masks are fixed across rows for separating left and right contributions.
    side_masks = [obj[i][None, None, None, :] for i in range(2)]
    spatial.update({side: obj[i][None, None, :, None] for i, side in enumerate(("left","right"))})

    fixed = (LATE, get_visual(runner, 1))
    changed = (LATE, torch.stack([get_visual(runner, 4+i)[i] for i in range(2)]))
    token_sites = positions_by_site(runner, questions, refs)
    _, crossed = runner.run(layout=2, record={("res", LATE)})
    name = "referent"
    rescue = edit("res", LATE, token_sites[name], crossed["res", LATE])
    if study == "relay":
        positions = token_sites[name]
        assert torch.equal(positions[0], positions[1])
        start, end = int(positions.min()), int(positions.max()) + 1
        assert end - start == positions.shape[1]
        span = (start, end)
        region = torch.ones((2, 1, end-start, 1), device=runner.backend.device, dtype=torch.bool)
        source_masks = [region[0, ..., 0].unsqueeze(0).unsqueeze(0)] * 2
        base_logits, base_edges, base_saved = run_trace(
            runner, fixed, source_masks, groups, capture=True, edge_span=span)
        rescue_logits, rescue_edges, rescue_saved = run_trace(
            runner, fixed, source_masks, groups, text_edit=rescue, capture=True, edge_span=span)
        base_state = base_saved["res", LATE]
        rescue_state = rescue_saved["res", LATE]
        torch.testing.assert_close(base_state[:, :start], rescue_state[:, :start], rtol=0, atol=0)
        torch.testing.assert_close(base_state[:, end:], rescue_state[:, end:], rtol=0, atol=0)
        results = {"base": base_logits.tolist(), "rescue": rescue_logits.tolist()}
        for layer in layers:
            groups[f"L{layer}"] = {layer: heads}
        for sense, source, state in (("raise", rescue_edges, base_state),
                                     ("restore", base_edges, rescue_state)):
            probes = [(mode, query, group_name) for query in ("post", "last")
                      for group_name in ("all", "early", "late") for mode in ("kv", "v")]
            probes += [("v", "post", f"L{layer}") for layer in layers]
            for mode, query, group_name in probes:
                plan = [(mode, query, group_name, region, source, "all")]
                logits, _, _ = run_trace(runner, fixed, source_masks, groups, plan=plan,
                                         prefix=(LATE, state), edge_span=span)
                results[f"{sense}/{mode}/{query}/referent/{group_name}"] = logits.tolist()
        return {"labels": labels, "direction": direction, "group": group["group_id"], "logits": results}

    base_logits, base_trace, base_state = run_trace(runner, fixed, side_masks, groups, capture=True)
    donor_logits, donor_trace, donor_state = run_trace(runner, changed, side_masks, groups, capture=True)
    rescued_logits, rescue_trace, rescue_state = run_trace(runner, fixed, side_masks, groups,
                                                           text_edit=rescue, capture=True)
    all_text = slice(runner.end, None)
    old_state, new_state, retarget_state = [x["res", LATE] for x in (base_state, donor_state, rescue_state)]
    torch.testing.assert_close(old_state[:, all_text], new_state[:, all_text], rtol=0, atol=0)
    torch.testing.assert_close(old_state[:, runner.start:runner.end],
                               retarget_state[:, runner.start:runner.end], rtol=0, atol=0)

    results = {"base": base_logits.tolist(), "donor": donor_logits.tolist(), "rescue": rescued_logits.tolist()}

    def add(key, source, target, mode, query="post", group_name="all", region="grid", kind="all"):
        image, state = target
        plan = [(mode, query, group_name, spatial[region], source, kind)]
        logits, _, _ = run_trace(runner, image, side_masks, groups, plan=plan, prefix=(LATE, state))
        results[key] = logits.tolist()

    base = (fixed, old_state)
    donor = (changed, new_state)
    retarget = (fixed, retarget_state)

    noop, _, _ = run_trace(runner, fixed, side_masks, groups,
                            plan=[("v", "post", "all", grid_mask, base_trace, "all")],
                            prefix=(LATE, old_state))
    torch.testing.assert_close(noop, base_logits, rtol=0, atol=0)

    if study == "composition":
        import torch.nn.functional as F

        support = old[:, 0, :, 0].reshape(2, 1, 16, 16).float()
        for radius in (1, 2):
            footprint = F.max_pool2d(support, 2*radius+1, stride=1, padding=radius).bool()
            spatial[f"dilated_{radius}"] = footprint.reshape(2, 1, 256, 1)
            spatial[f"beyond_{radius}"] = ~spatial[f"dilated_{radius}"]
        for mode in ("v", "kv"):
            for region in ("dilated_1", "dilated_2", "beyond_2"):
                add(f"forward/{mode}/post/{region}/all", donor_trace, base, mode, region=region)
                add(f"reverse/{mode}/post/{region}/all", base_trace, donor, mode, region=region)

        new_image = (LATE, torch.stack([get_visual(runner, 6+i)[i] for i in range(2)]))
        new_logits, new_trace, _ = run_trace(runner, new_image, side_masks, groups, capture=True)
        results["new_donor"] = new_logits.tolist()
        add("joint/q_only/post/grid/all", rescue_trace, base, "q")
        for slot, image, content_trace in (("old", changed, donor_trace), ("new", new_image, new_trace)):
            full_joint, _, _ = run_trace(runner, image, side_masks, groups, text_edit=rescue)
            results[f"joint/{slot}/behavioral"] = full_joint.tolist()
            add(f"joint/{slot}/v_only", content_trace, base, "v")
            combined = {
                layer: {**content_trace[layer], "q": rescue_trace[layer]["q"]} for layer in layers
            }
            for mode in ("qv", "q_image_v", "qkv"):
                for query in ("last", "post"):
                    add(f"joint/{slot}/{mode}/{query}", combined, base, mode, query=query)
        return {"labels": labels, "direction": direction, "group": group["group_id"], "logits": results}

    for sense, source, target in (("forward", donor_trace, base), ("reverse", base_trace, donor)):
        for group_name in groups:
            add(f"{sense}/v/post/object/{group_name}", source, target, "v", group_name=group_name, region="object")
        for region in ("outside", "other", "grid"):
            add(f"{sense}/v/post/{region}/all", source, target, "v", region=region)
        for mode in ("v", "kv"):
            add(f"{sense}/{mode}/last/grid/all", source, target, mode, query="last")
        for region in ("object", "outside", "grid"):
            add(f"{sense}/kv/post/{region}/all", source, target, "kv", region=region)
        add(f"{sense}/k/post/grid/all", source, target, "k")

    for sense, source, target in (("raise", rescue_trace, base), ("restore", base_trace, retarget)):
        for query in ("post", "last"):
            for group_name in ("all", "early", "late"):
                add(f"{sense}/edge/{query}/grid/{group_name}", source, target, "edge", query=query,
                    group_name=group_name)
        for side in ("left", "right"):
            add(f"{sense}/edge/post/{side}/all", source, target, "edge", region=side, kind=side)
        for mode in ("q", "q_image"):
            for query in ("last", "post"):
                add(f"{sense}/{mode}/{query}/grid/all", source, target, mode, query=query)
    return {"labels": labels, "direction": direction, "group": group["group_id"], "logits": results}


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(sites: dict, limit: int, skip: int, study: str):
    from PIL import Image
    from experiments.visual_binding.collect import backend_from_args
    from experiments.visual_binding.dataset import render

    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    cfg = manifest["config"]
    backend = backend_from_args(model_args(cfg["seed"]), cfg["size"])
    rows = []
    eligible = [g for g in manifest["groups"]
                if all(o["shape"] in SHAPES for s in g["scenes"] if s["variant"] == "base" for o in s["objects"])]
    for group in eligible[skip:skip+limit]:
        original = next(s for s in group["scenes"] if s["variant"] == "base")
        path = ROOT / "data" / original["image"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == original["image_sha256"]
        with Image.open(path) as image:
            base_image = image.convert("RGB")
        objects = original["objects"]
        for direction in ("shape_color", "color_shape"):
            strict, crossed, control, questions, refs, candidates, labels = stimuli(
                objects, cfg, group["group_id"], direction)
            attribute = "color" if direction == "shape_color" else "shape"
            donor_objects = []
            for i in range(2):
                modified = [dict(obj) for obj in strict]
                modified[i][attribute] = crossed[1-i][attribute]
                donor_objects.append(modified)
            new_slot_objects = []
            if study == "composition":
                for i in range(2):
                    modified = [dict(obj) for obj in strict]
                    modified[1-i][attribute] = crossed[1-i][attribute]
                    new_slot_objects.append(modified)
            rendered = (strict, crossed, control, *donor_objects, *new_slot_objects)
            layouts = [base_image, *(render(items, cfg["size"], group["radius"], group["background"])
                                     for items in rendered)]
            runner = Runner(backend, layouts, questions, candidates)
            row = measure_case(runner, donor_objects, refs, questions, labels, direction, strict, cfg,
                               group, sites[direction]["readout"], study)
            row["candidates"] = candidates
            row["questions"] = questions
            rows.append(row)
            print(f"Completed {group['group_id']} {direction}", flush=True)
    return {"dataset_id": manifest["dataset_id"], "revision": model_args(cfg["seed"]).revision,
            "sites": sites, "rows": rows}


@app.local_entrypoint()
def main(limit: int = 10, skip: int = 0, label: str = "closure", study: str = "closure"):
    if study not in ("closure", "composition", "relay"):
        raise ValueError("Choose closure, composition, or relay.")
    if limit < 1 or skip < 0 or limit + skip > 10:
        raise ValueError("Select a nonempty range within the ten eligible groups.")
    sites_path = Path(__file__).parents[1] / "results/2026-12-04-selection-readout/route-sites.json"
    result = measure.remote(json.loads(sites_path.read_text()), limit, skip, study)
    output = Path("output/binding_circuit")
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(output / f"{label}.json.gz", "wt") as stream:
        json.dump(result, stream)
