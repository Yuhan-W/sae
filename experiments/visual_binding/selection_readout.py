"""Trace and intervene on the target-selection and attribute-readout path."""
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path

import modal

from experiments.visual_binding.modal_app import gpu_options, model_args, runs

app = modal.App("visual-binding-selection-readout")
ROOT = Path("/runs/baseline-smoke")
READ_ONLY = {**gpu_options["volumes"], ROOT.parent: runs.with_mount_options(read_only=True)}
SHAPES = ("circle", "square", "triangle", "star")
EARLY, LATE = 13, 15


def referent_positions(backend, ids, question, referent):
    """Map the referring word to actual model token positions."""
    tokenizer = backend.processor.tokenizer
    end = (ids == tokenizer.convert_tokens_to_ids("<|vision_end|>")).nonzero().item()
    tail = ids[end + 1:].tolist()
    decoded = tokenizer.decode(tail, clean_up_tokenization_spaces=False)
    start = decoded.index(question) + question.index(referent)
    finish = start + len(referent)
    offsets = [len(tokenizer.decode(tail[:i], clean_up_tokenization_spaces=False))
               for i in range(len(tail) + 1)]
    token_ids = [end + 1 + i for i, (lo, hi) in enumerate(zip(offsets, offsets[1:]))
                 if lo < finish and hi > start]
    assert token_ids and referent in tokenizer.decode(ids[token_ids].tolist())
    return token_ids


class Runner:
    def __init__(self, backend, layouts, questions, candidates):
        import torch

        self.backend = backend
        self.model = backend.model.model
        self.blocks = self.model.language_model.layers
        self.inputs = [backend.prepare(image, questions) for image in layouts]
        first = self.inputs[0]
        for inputs in self.inputs[1:]:
            for key in ("input_ids", "attention_mask", "image_grid_thw"):
                assert torch.equal(first[key], inputs[key])
        self.image = first["input_ids"] == backend.model.config.image_token_id
        self.start = int(self.image[0].nonzero().min())
        self.end = int(self.image[0].nonzero().max()) + 1
        assert self.end - self.start == 256 and self.image[:, self.start:self.end].all()
        self.batch = len(questions)
        self.inputs_base = first
        seqs = backend.candidate_ids(candidates)
        assert all(len(seq) == 1 for seq in seqs)
        self.candidates = [seq[0] for seq in seqs]
        self.cached = []
        with torch.inference_mode():
            for inputs in self.inputs:
                # Cache the immutable vision-tower output for each layout.
                self.cached.append(self.model.visual(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"]))

    def module(self, site, layer):
        block = self.blocks[layer]
        return {"res": block, "attn": block.self_attn, "mlp": block.mlp,
                "head": block.self_attn.o_proj, "q": block.self_attn.q_proj}[site]

    def run(self, layout=0, image=None, edits=(), record=(), paths=None, prefix=None):
        """Each edit variant has its own batch of identical receiver prompts."""
        import torch

        variants = [item if isinstance(item, list) else [item] for item in edits]
        repeats = len(variants) or 1
        handles, saved = [], {}
        batch = self.batch
        device = self.backend.device
        inputs = {key: self.inputs[layout][key].repeat(repeats, 1)
                  for key in ("input_ids", "attention_mask", "image_grid_thw", "pixel_values")}
        expected_vision = self.cached[layout].repeat(repeats, 1)

        def image_write(module, args, out):
            updated = out[0].clone()
            updated[:, self.start:self.end] = image[1].repeat(repeats, 1, 1)
            return (updated, *out[1:])

        def change(tensor, site, layer):
            relevant = [(i, positions, values, head) for i, variant in enumerate(variants)
                        for kind, block, positions, values, head in variant if (kind, block) == (site, layer)]
            if not relevant:
                return tensor
            result = tensor.clone()
            for i, positions, values, head in relevant:
                rows = torch.arange(batch, device=device) + i * batch
                if isinstance(positions, slice):
                    result[rows, positions] = values
                elif head is None:
                    result[rows[:, None], positions] = values
                else:
                    width = self.blocks[layer].self_attn.head_dim
                    sl = slice(head * width, (head + 1) * width)
                    result[rows[:, None], positions, sl] = values
            return result

        def hook(site, layer, capture):
            def callback(module, args, out=None):
                tensor = args[0] if site == "head" else (out[0] if isinstance(out, tuple) else out)
                modified = change(tensor, site, layer)
                if capture:
                    saved[site, layer] = modified.clone()
                if site == "head":
                    return (modified, *args[1:])
                return (modified, *out[1:]) if isinstance(out, tuple) else modified
            return callback

        try:
            # Bypass the tower entirely while preserving the model's normal image scatter and RoPE.
            from unittest.mock import patch
            if image is not None and (prefix is None or image[0] > prefix[0]):
                handles.append(self.blocks[image[0]].register_forward_hook(image_write))
            for site, layer in set(record) | {(edit[0], edit[1]) for group in variants for edit in group}:
                module = self.module(site, layer)
                callback = hook(site, layer, (site, layer) in record)
                handles.append(module.register_forward_pre_hook(callback) if site == "head" else
                               module.register_forward_hook(callback))
            if paths is not None:
                assert repeats == 1
                for layer, spec in paths.items():
                    bind_path(self.blocks[layer].self_attn, spec, handles)
            with ExitStack() as stack:
                stack.enter_context(patch.object(self.model.visual, "forward", return_value=expected_vision))
                if prefix is not None:
                    cutoff, state = prefix
                    assert cutoff < min((edit[1] for group in variants for edit in group), default=len(self.blocks))
                    for block in self.blocks[:cutoff]:
                        stack.enter_context(patch.object(block, "forward", side_effect=lambda x, **_: (x,)))
                    stack.enter_context(patch.object(self.blocks[cutoff], "forward",
                                                     return_value=(state.repeat(repeats, 1, 1),)))
                logits = self.backend.forward(inputs, logit_start=-1)[0][:, -1, self.candidates]
            return logits.float().reshape(repeats, batch, -1).cpu(), saved
        finally:
            for handle in handles:
                handle.remove()

    def scan(self, image, edits, prefix_states, width=12):
        import torch

        batches = []
        for i in range(0, len(edits), width):
            chunk = edits[i:i + width]
            cutoff = min(e[1] for e in chunk) - 1
            prefix = (cutoff, prefix_states["res", cutoff])
            batches.append(self.run(image=image, edits=chunk, prefix=prefix)[0])
        return torch.cat(batches)


def bind_path(attn, spec, handles):
    """Measure selected attention edges and replace their value contribution."""
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    args, proj = {}, {}
    saved = spec["capture"]
    heads = spec["heads"]
    visual = spec["visual"]

    def capture_args(module, positional, keywords):
        args.update(keywords)

    def capture_projection(name):
        def capture(module, positional, result):
            proj[name] = result
        return capture

    def value_contribution(module, positional):
        head_input = positional[0]
        count, length = head_input.shape[:2]
        width = attn.head_dim
        q, k, v = (proj[name].view(count, length, -1, width).transpose(1, 2) for name in "qkv")
        raw_q, raw_k = q, k
        rope = (*args["position_embeddings"], attn.rope_scaling["mrope_section"])
        q, k = apply_multimodal_rotary_pos_emb(q, k, *rope)
        v = repeat_kv(v, attn.num_key_value_groups)[:, heads]

        def weights_for(keys):
            keys = repeat_kv(keys, attn.num_key_value_groups)[:, heads]
            scores = (q[:, heads, -1:].float() @ keys.float().transpose(-1, -2)) * attn.scaling
            mask = args.get("attention_mask")
            if mask is not None:
                tail = mask[..., -1:, :length]
                if tail.dtype == torch.bool:
                    scores = scores.masked_fill(~tail, -torch.inf)
                else:
                    scores = scores + tail
            return scores.softmax(-1)

        weights = weights_for(k)
        exact = weights @ v.float()
        native = head_input[:, -1].reshape(count, -1, width)[:, heads]
        torch.testing.assert_close(exact.squeeze(-2).to(native.dtype), native, rtol=0.02, atol=0.04)
        donor = spec.get("donor_values")
        delta = None
        if spec.get("exchange_keys"):
            swapped = raw_k.clone()
            visual_keys = raw_k[:, :, visual].unflatten(2, (16, 16))
            swapped[:, :, visual] = visual_keys.roll(8, dims=3).flatten(2, 3)
            _, rotated_swap = apply_multimodal_rotary_pos_emb(raw_q, swapped, *rope)
            exchange = weights_for(rotated_swap)
            delta = (exchange - weights) @ v.float()
            weights = exchange
        elif donor is not None:
            region = spec["region"][:, None, None, :]
            delta = (weights[..., visual] * region) @ (donor.float() - v[:, :, visual].float())
        saved["weights"] = weights[:, :, 0, visual].clone()
        saved["values"] = v[:, :, visual].clone()
        if delta is not None:
            updated = head_input.clone()
            split = updated[:, -1].reshape(count, -1, width)
            split[:, heads] = (native.float() + delta.squeeze(-2)).to(native.dtype)
            return (updated, *positional[1:])

    handles.append(attn.register_forward_pre_hook(capture_args, with_kwargs=True))
    for name in "qkv":
        handles.append(getattr(attn, f"{name}_proj").register_forward_hook(capture_projection(name)))
    handles.append(attn.o_proj.register_forward_pre_hook(value_contribution))


def stimuli(base, cfg, gid, direction):
    import numpy as np
    from experiments.visual_binding.dataset import COLORS

    if direction == "shape_color":
        swapped = [obj["shape"] for obj in base][::-1]
        free = [color for color in COLORS if color not in {obj["color"] for obj in base}]
        chosen = np.random.default_rng([cfg["seed"], int(gid[1:]), 41203]).choice(
            free, 2, replace=False).tolist()
        strict = [{"shape": swapped[i], "color": chosen[i]} for i in range(2)]
        crossed = [{"shape": swapped[i], "color": base[i]["color"]} for i in range(2)]
        a, b, candidates = "shape", "color", list(COLORS)
    else:
        remaining = [shape for shape in SHAPES if shape not in {obj["shape"] for obj in base}]
        if int(gid[1:]) % 2:
            remaining.reverse()
        strict = [{"color": base[1-i]["color"], "shape": remaining[i]} for i in range(2)]
        crossed = [{"color": base[1-i]["color"], "shape": base[i]["shape"]} for i in range(2)]
        a, b, candidates = "color", "shape", list(SHAPES)
    control = [{**obj, a: base[i][a]} for i, obj in enumerate(crossed)]
    questions = [(f"What color is the {obj[a]}?" if a == "shape" else
                  f"What shape is the {obj[a]} object?") + " Answer with one word." for obj in base]
    labels = [[candidates.index(value) for value in (obj[b], strict[i][b], strict[1-i][b],
                                                    crossed[1-i][b])]
              for i, obj in enumerate(base)]
    assert all(len(set(row[:3])) == 3 and row[2] != row[3] and row[1] != row[3] for row in labels)
    return strict, crossed, control, questions, [obj[a] for obj in base], candidates, labels


def positions_by_site(runner, questions, referents):
    import torch

    ids = runner.inputs_base["input_ids"]
    positions = [referent_positions(runner.backend, ids[i].cpu(), q, ref)
                 for i, (q, ref) in enumerate(zip(questions, referents))]
    assert len({len(p) for p in positions}) == 1
    ref = torch.tensor(positions, device=ids.device)
    last = ids.shape[1] - 1
    return {"referent": ref, "all_text": slice(runner.end, None),
            **{f"last-{offset}": torch.full((runner.batch, 1), last-offset, device=ids.device)
               for offset in range(last - max(p[-1] for p in positions))}}


def take(state, pos):
    import torch

    if isinstance(pos, slice):
        return state[:, pos].clone()
    return state[torch.arange(state.shape[0], device=state.device)[:, None], pos].clone()


def edit(kind, layer, positions, state, head=None, width=None):
    values = take(state, positions)
    if head is not None:
        values = values[..., head * width:(head + 1) * width]
    return kind, layer, positions, values, head


def route_test(runner, pos, fixed_visual, matched, crossed, control, sites, read_heads, cfg, group, strict,
               b_donor_states):
    import torch
    from experiments.visual_binding.model import visual_geometry

    layer, name = sites[0]
    read_heads = [(layer_id, h) for layer_id, h in read_heads if layer_id > layer]
    if not read_heads:
        raise ValueError("No candidate reader follows the selection patch.")
    # Keep the same heads in the Q and V tests and the mediation intervention.
    heads_by_layer = {}
    for layer_id, h in read_heads:
        heads_by_layer.setdefault(layer_id, []).append(h)
    visual = slice(runner.start, runner.end)
    final = pos["last-0"]
    kind_record = {(kind, l) for l in heads_by_layer for kind in ("head", "q")}
    spatial = visual_geometry(runner.inputs_base["image_grid_thw"][0].cpu().tolist(), 2,
                              cfg["size"], strict, group["radius"])["merged_coverage"]
    position_masks = torch.from_numpy(spatial > 0).to(runner.backend.device)
    assert position_masks.shape == (2, 256) and not (position_masks[0] & position_masks[1]).any()

    def path_specs(donors=None, region=None):
        return {l: {"capture": {}, "heads": hs, "visual": visual, "region": region,
                    "donor_values": None if donors is None else donors[l]["capture"]["values"]}
                for l, hs in heads_by_layer.items()}

    def run(selection=(), overrides=(), paths=None, record=()):
        edits = [*selection, *overrides]
        return runner.run(image=fixed_visual, edits=[edits] if edits else [], record=record, paths=paths)

    def restore(kind, source, heads=read_heads):
        return [edit(kind, l, final, source[kind, l], h, runner.blocks[l].self_attn.head_dim)
                for l, h in heads]

    # Same-layer, same-count restoration control.
    control_heads = [(l, h) for l, hs in heads_by_layer.items() for h in
                     [i for i in range(runner.blocks[l].self_attn.num_heads) if i not in hs][:len(hs)]]

    def masses(paths):
        return {l: {"heads": info["heads"], "left": info["capture"]["weights"][..., position_masks[0]].sum(-1).tolist(),
                    "right": info["capture"]["weights"][..., position_masks[1]].sum(-1).tolist()}
                for l, info in paths.items()}

    trials = {}
    fixed_paths = path_specs()
    ref, fixed_heads = run(paths=fixed_paths, record=kind_record)
    trials["baseline"] = ref[0].tolist()
    trials["attention_baseline"] = masses(fixed_paths)
    grid = runner.inputs_base["image_grid_thw"][0].tolist()
    assert grid == [1, 32, 32]
    key_paths = path_specs()
    for spec in key_paths.values():
        spec["exchange_keys"] = True
    exchanged, _ = run(paths=key_paths)
    trials["k_exchange"] = exchanged[0].tolist()
    trials["attention_k_exchange"] = masses(key_paths)
    check_image_layer = max(heads_by_layer)
    image_record = {("res", check_image_layer)}
    _, baseline_state = run(record=image_record)
    selection_conditions = (
        ("matched", matched, layer, name),
        ("crossed", crossed, layer, name),
        ("control", control, layer, name),
        ("all_text_positive", matched, LATE, "all_text"),
    )
    for source_name, source, block, token_site in selection_conditions:
        selection = [edit("res", block, pos[token_site], source["res", block])]
        rescue_paths = path_specs()
        rescued, rescued_heads = run(selection, paths=rescue_paths, record=kind_record | image_record)
        torch.testing.assert_close(rescued_heads["res", check_image_layer][:, visual],
                                   baseline_state["res", check_image_layer][:, visual], rtol=0, atol=0)
        q_only_paths = path_specs()
        q_only, _ = run(overrides=restore("q", rescued_heads), paths=q_only_paths)
        head_restored, _ = run(selection, restore("head", fixed_heads))
        q_restored, _ = run(selection, restore("q", fixed_heads))
        control_restored, _ = run(selection, restore("head", fixed_heads, control_heads))
        trials[source_name] = {"rescue": rescued[0].tolist(), "q_only": q_only[0].tolist(),
                               "control_restored": control_restored[0].tolist(),
                               "head_restored": head_restored[0].tolist(), "q_restored": q_restored[0].tolist(),
                               "attention_rescue": masses(rescue_paths), "attention_q_only": masses(q_only_paths)}

    def value_donors(layouts):
        donor_paths = []
        for layout in layouts:
            trace = path_specs()
            runner.run(image=(LATE, layout), paths=trace)
            donor_paths.append(trace)
        combined = path_specs()
        for l, info in combined.items():
            info["capture"]["values"] = torch.stack([path[l]["capture"]["values"][i]
                                                     for i, path in enumerate(donor_paths)])
        return combined
    noop_paths = path_specs(fixed_paths, position_masks)
    noop, _ = run(paths=noop_paths)
    torch.testing.assert_close(noop, ref, rtol=0, atol=0)
    for region, region_mask in (("old_slot", position_masks), ("other_slot", position_masks.flip(0))):
        scores, _ = run(paths=path_specs(value_donors(b_donor_states[region]), region_mask))
        trials["v_" + region] = scores[0].tolist()

    return {"selection_site": [layer, name], "readout_heads": read_heads,
            "control_heads": control_heads, "trials": trials}


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def measure(stage: str, sites: dict, limit: int, skip: int):
    import torch
    from PIL import Image
    from experiments.visual_binding.collect import backend_from_args
    from experiments.visual_binding.dataset import render

    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    cfg = manifest["config"]
    backend = backend_from_args(model_args(cfg["seed"]), cfg["size"])
    rows = []
    for group in manifest["groups"]:
        original = next(s for s in group["scenes"] if s["variant"] == "base")
        base = original["objects"]
        gid = group["group_id"]
        if not all(obj["shape"] in SHAPES for obj in base):
            continue
        if skip:
            skip -= 1
            continue
        path = ROOT / "data" / original["image"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == original["image_sha256"]
        with Image.open(path) as img:
            original_image = img.convert("RGB")
        for direction in ("shape_color", "color_shape"):
            strict, crossed, control, questions, refs, candidates, labels = stimuli(base, cfg, gid, direction)
            imgs = [original_image, *(render(objects, cfg["size"], group["radius"], group["background"])
                                      for objects in (strict, crossed, control))]
            if stage in ("readout", "route"):
                b = "color" if direction == "shape_color" else "shape"
                for i in range(2):
                    for side in (i, 1-i):
                        modified = [{**obj} for obj in strict]
                        modified[side][b] = crossed[1-i][b]
                        imgs.append(render(modified, cfg["size"], group["radius"], group["background"]))
            runner = Runner(backend, imgs, questions, candidates)
            pos = positions_by_site(runner, questions, refs)
            sites_here = sites.get(direction, [])
            if stage == "residual":
                layer_sites = [("res", layer, name, None) for layer in range(12, 23) for name in pos]
            elif stage == "readout":
                layer_sites = [("head", layer, "last-0", h) for layer in range(16, 27)
                               for h in range(runner.blocks[layer].self_attn.num_heads)]
            elif stage == "route":
                layer, name = sites_here["selection"][0]
                layer_sites = [("res", layer, name, None)]
            else:
                layer_sites = [("res", layer, name, None) for layer, name in sites_here]
                for layer, name in sites_here:
                    layer_sites += [(kind, layer, name, None) for kind in ("attn", "mlp")]
                    if name != "all_text":
                        layer_sites += [("head", layer, name, h)
                                        for h in range(runner.blocks[layer].self_attn.num_heads)]
                layer_sites = list(dict.fromkeys(layer_sites))
            record = {(kind, layer) for kind, layer, *_ in layer_sites}
            for layer in (EARLY, LATE):
                record.add(("res", layer))
            _, strict_states = runner.run(layout=1, record={("res", EARLY), ("res", LATE)})
            early_visual = (EARLY, strict_states["res", EARLY][:, runner.start:runner.end].clone())
            fixed_visual = (LATE, strict_states["res", LATE][:, runner.start:runner.end].clone())
            original_scores, _ = runner.run()
            prefix_keys = {("res", layer-1) for _, layer, _, _ in layer_sites}
            reference, fixed = runner.run(image=fixed_visual, record=record | prefix_keys)
            early_scores, matched = runner.run(image=early_visual, record=record)
            if stage == "route":
                torch.testing.assert_close(matched["res", LATE][:, runner.start:runner.end],
                                           fixed_visual[1], rtol=0, atol=0)
                text_positive = edit("res", LATE, pos["all_text"], matched["res", LATE])
                torch.testing.assert_close(runner.run(image=fixed_visual, edits=[text_positive])[0],
                                           early_scores, rtol=0, atol=0)
            extra = {}
            if stage == "readout":
                collections = []
                for variant, offset in (("old_slot", 0), ("other_slot", 1)):
                    scores, contexts = [], []
                    for i in range(2):
                        _, visual_states = runner.run(layout=4+2*i+offset, record={("res", LATE)})
                        visual = (LATE, visual_states["res", LATE][:, runner.start:runner.end])
                        changed, trace = runner.run(image=visual, record=record)
                        scores.append(changed[0, i].tolist())
                        contexts.append(trace)
                    contexts = {key: torch.stack([context[key][i] for i, context in enumerate(contexts)])
                                for key in record}
                    collections.append((variant, contexts))
                    extra[variant] = scores
            else:
                _, crossed_states = runner.run(layout=2, record=record)
                _, control_states = runner.run(layout=3, record=record)
                collections = [("matched", matched), ("crossed", crossed_states), ("control", control_states)]
            native_scores = backend.forward(runner.inputs_base, logit_start=-1)[0][:, -1, runner.candidates]
            torch.testing.assert_close(original_scores[0], native_scores.float().cpu(), rtol=0, atol=0)
            state = fixed["res", LATE]
            noop = edit("res", LATE, pos["all_text"], state)
            actual = state[:, runner.start:runner.end]
            torch.testing.assert_close(actual, fixed_visual[1], rtol=0, atol=0)
            torch.testing.assert_close(runner.run(image=fixed_visual, edits=[noop])[0], reference, rtol=0, atol=0)
            if stage != "route":
                prefix_key = max(prefix_keys)
                torch.testing.assert_close(runner.run(image=fixed_visual,
                                                       prefix=(prefix_key[1], fixed[prefix_key]))[0],
                                           reference, rtol=0, atol=0)
                kind, layer, name, head = layer_sites[-1]
                test_edit = edit(kind, layer, pos[name], matched[kind, layer], head,
                                 runner.blocks[layer].self_attn.head_dim)
                full = runner.run(image=fixed_visual, edits=[test_edit])[0]
                torch.testing.assert_close(runner.scan(fixed_visual, [test_edit], fixed), full, rtol=0, atol=0)
            if stage == "route":
                donor_images = {
                    name: [runner.run(layout=i, record={("res", LATE)})[1]["res", LATE][
                        :, runner.start:runner.end] for i in indices]
                    for name, indices in (("old_slot", (4, 6)), ("other_slot", (5, 7)))
                }
                extra = route_test(runner, pos, fixed_visual, matched, crossed_states, control_states,
                                   sites_here["selection"], sites_here["readout"], cfg, group, strict, donor_images)
                attribute = "color" if direction == "shape_color" else "shape"
                side_questions = [f"What {attribute} is on the {side}? Answer with one word."
                                  for side in ("left", "right")]
                side_runner = Runner(backend, imgs[:2], side_questions, candidates)
                _, side_trace = side_runner.run(layout=1, record={("res", LATE)})
                side_image = (LATE, side_trace["res", LATE][:, side_runner.start:side_runner.end])
                side_logits, _ = side_runner.run(image=side_image)
                extra["side_logits"] = side_logits[0].tolist()
                collections = []
            result = {}
            for tag, states in collections:
                edits = [edit(kind, layer, pos[name], states[kind, layer], head,
                              runner.blocks[layer].self_attn.head_dim) for kind, layer, name, head in layer_sites]
                result[tag] = runner.scan(fixed_visual, edits, fixed).tolist()
            rows.append({"group": gid, "direction": direction, "labels": labels, "candidates": candidates,
                         "questions": questions, "layouts": {"base": base, "strict": strict,
                                                             "crossed": crossed, "control": control},
                         "token_positions": {name: p.tolist() for name, p in pos.items() if not isinstance(p, slice)},
                         "original": original_scores[0].tolist(), "reference": reference[0].tolist(),
                         "early": early_scores[0].tolist(), "sites": layer_sites, "results": result,
                         "positive_controls": extra})
            print(f"{stage}: {gid} {direction} ({len(layer_sites)} sites)", flush=True)
        if len(rows) == 2 * limit:
            break
    return {"dataset_id": manifest["dataset_id"], "revision": model_args(cfg["seed"]).revision,
            "early_image_block": EARLY, "fixed_image_block": LATE, "rows": rows}


@app.local_entrypoint()
def main(stage: str = "residual", limit: int = 10, sites_file: str = "", skip: int = 0,
         label: str = ""):
    if stage not in {"residual", "component", "readout", "route"}:
        raise ValueError("Choose residual, component, readout, or route.")
    if stage in {"component", "route"} and not sites_file:
        raise ValueError("This stage requires a sites file from the discovery scans.")
    if limit < 1 or skip < 0 or skip + limit > 10:
        raise ValueError("Choose a range within the ten eligible baseline groups.")
    sites = json.loads(Path(sites_file).read_text()) if sites_file else {}
    result = measure.remote(stage, sites, limit, skip)
    output = Path("output/binding_circuit")
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(output / f"{label or stage}.json.gz", "wt") as handle:
        json.dump(result, handle)
