"""Phase 6 Bundle 1 runner: C1 prompt-defense mechanism, C2 induction factorial, B2 shared-6 isolation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.stroop import attention_hooks as hooks, circuit as c, counterfactual as cf
from experiments.stroop import path_closure as path, path_data as data, phase41_closure as p41
from experiments.stroop import phase5_trials as p5t, phase6_conditions as grid
from experiments.stroop.phase6_summary import OUTPUT, summarize
from experiments.visual_binding.common import atomic_json, digest, read_json

DATA_ROOT = Path("data/stroop/phase5")


def _prompt_inputs(backend, folder, group, role, template):
    with Image.open(Path(folder) / group["variants"][role]["image"]) as source:
        return backend.prepare(source.convert("RGB"), [grid.PROMPTS[template]])


def _glyph_mask(folder, group, role):
    with Image.open(Path(folder) / group["variants"][role]["mask"]) as source:
        arr = np.asarray(source.convert("L"), dtype=np.float32) / 255.0
    # Pool 448x448 mask to 16x16 merged patch grid (28x28 per visual token) for Qwen.
    if arr.shape == (448, 448):
        return arr.reshape(16, 28, 16, 28).mean(axis=(1, 3)).reshape(-1) > 0.0
    return None


def _visual_invariance(backend, inputs_a, inputs_b, trace_a, trace_b, layers):
    """Compare prefix token IDs, visual spans, raw K, rotated K, and V between two prompts."""
    img_id = backend.model.config.image_token_id

    def meta(x):
        ids = x["input_ids"][0]
        pos = (ids == img_id).nonzero().flatten()
        return dict(
            prompt_len=int(ids.numel()),
            n_visual=int(pos.numel()),
            visual_span=[int(pos[0]), int(pos[-1]) + 1],
            prefix_ids=ids[:int(pos[-1]) + 1].tolist(),
        )

    ma, mb = meta(inputs_a), meta(inputs_b)
    stats = dict(
        prompt_lens=[ma["prompt_len"], mb["prompt_len"]],
        visual_spans=[ma["visual_span"], mb["visual_span"]],
        identical_visual_span=ma["visual_span"] == mb["visual_span"],
        identical_prefix_ids=ma["prefix_ids"] == mb["prefix_ids"],
    )
    for field in ("k_vis_raw", "k_vis", "v_vis"):
        max_abs, max_rel, exact_num, exact_den = 0.0, 0.0, 0, 0
        for layer in layers:
            a, b = trace_a[layer][field].float(), trace_b[layer][field].float()
            diff = (a - b).abs()
            max_abs = max(max_abs, float(diff.max()))
            denom = a.abs().max().clamp_min(1e-12)
            max_rel = max(max_rel, float(diff.max() / denom))
            exact_num += int((a == b).sum())
            exact_den += int(a.numel())
        stats[field] = dict(max_abs=max_abs, max_rel=max_rel, exact_eq_frac=exact_num / max(1, exact_den))
    return stats


def _natural_word8_stats(backend, rec_base, rec_other, group, heads, glyph_mask=None):
    """Project natural (other - base) word_8 writes onto frozen clean base RMSNorm contrast axis."""
    contrast = c.rms_contrast(backend, rec_base, group["B"], group["A"])
    blocks = hooks.decoder(backend).layers
    by_layer = defaultdict(list)
    for l, h in heads:
        by_layer[l].append(h)
    vis_dla_a = vis_dla_b = txt_dla_a = txt_dla_b = mass_a = mass_b = gmass_a = gmass_b = 0.0
    for layer, hs in by_layer.items():
        attn = blocks[layer].self_attn
        axis = (attn.o_proj.weight.float().T @ contrast).reshape(hooks.head_count(attn), -1)[hs]
        ta, tb = rec_base["trace"][layer], rec_other["trace"][layer]
        vis_dla_a += float((ta["vis_ov"][0, hs].float() * axis).sum())
        vis_dla_b += float((tb["vis_ov"][0, hs].float() * axis).sum())
        txt_dla_a += float((ta["text_ov"][0, hs].float() * axis).sum())
        txt_dla_b += float((tb["text_ov"][0, hs].float() * axis).sum())
        mass_a += float(ta["vis_mass"][0, hs].sum())
        mass_b += float(tb["vis_mass"][0, hs].sum())
        if glyph_mask is not None and ta["vis_weights"].shape[-1] == len(glyph_mask):
            gm = torch.as_tensor(glyph_mask, device=ta["vis_weights"].device, dtype=torch.float32)
            gmass_a += float((ta["vis_weights"][0, hs].float() * gm).sum())
            gmass_b += float((tb["vis_weights"][0, hs].float() * gm).sum())
    n_h = len(heads)
    return dict(
        base_vis_dla=vis_dla_a, other_vis_dla=vis_dla_b, delta_vis_dla=vis_dla_b - vis_dla_a,
        base_text_dla=txt_dla_a, other_text_dla=txt_dla_b, delta_text_dla=txt_dla_b - txt_dla_a,
        base_vis_mass=mass_a / n_h, other_vis_mass=mass_b / n_h, delta_vis_mass=(mass_b - mass_a) / n_h,
        base_glyph_mass=gmass_a / n_h if glyph_mask is not None else None,
        other_glyph_mass=gmass_b / n_h if glyph_mask is not None else None,
        base_glyph_cond=(gmass_a / max(mass_a, 1e-12)) if glyph_mask is not None else None,
        other_glyph_cond=(gmass_b / max(mass_b, 1e-12)) if glyph_mask is not None else None,
    )


def _load_heldout(data_root, model, max_groups):
    split = data.OOD_FRESH if model == "idefics3" else data.OOD
    folder = Path(data_root) / data.PHASE5_DATA[split].name
    if not (folder / "manifest.json").exists():
        manifest = data.generate(folder, split, max_groups, archived=(split == data.OOD))
    elif split == data.OOD:
        manifest = p41._dataset(folder, split, max_groups)
    else:
        manifest = data.load_dataset(folder, split)
    groups = manifest["groups"][:data.limit(max_groups, 48)]
    return folder, manifest, groups


def _run_group(backend, model, folder, group, cells, sets, layers, batch_size):
    """Capture each (template, role) once per scene and execute all Phase 6 edits in paired batches."""
    split = data.OOD_FRESH if model == "idefics3" else data.OOD
    candidates = data.COLORS[split]
    # Determine every unique (template, role) needed as receiver or donor.
    by_rec = defaultdict(dict)
    needed_roles = set()
    need_post = set()
    for name, cell in cells.items():
        rec_key = (cell["template"], cell["receiver"])
        by_rec[rec_key][name] = cell
        needed_roles.add(rec_key)
        for ed in cell["edits"]:
            d = ed["donor"]
            if d in (cf.ALIGNED, cf.DON):
                needed_roles.add((cell["template"], d))
            elif d in ("U_hard", "P_def", "T0", "T1"):
                needed_roles.add((d, cf.REC))
                if ed["scope"] == "post":
                    need_post.add((d, cf.REC))
    # Always capture U_hard, P_def, and P_len baselines on rec_conflict for C1.0 invariance & length control.
    for t in ("U_hard", "P_def", "P_len"):
        needed_roles.add((t, cf.REC))

    inputs, records = {}, {}
    baselines = defaultdict(dict)
    for template, role in sorted(needed_roles):
        x = _prompt_inputs(backend, folder, group, role, template)
        inputs[(template, role)] = x
        is_rec = (template, role) in by_rec
        rec = c.capture_prompt(
            backend, x, layers, (), replay=is_rec, candidates=candidates,
            capture_post=((template, role) in need_post),
        )
        records[(template, role)] = rec
        baselines[template][role] = cf._score_fields(rec["score"])

    # Compute exact token-ID shared suffixes for prompt-pair transplants.
    suffix_info = {}
    for rec_p, don_p in (("U_hard", "P_def"), ("P_def", "U_hard")):
        suffix_info[f"{rec_p}<-{don_p}"] = grid.shared_suffix_width(
            backend, inputs[(rec_p, cf.REC)], inputs[(don_p, cf.REC)]
        )
    if model == "qwen2" and ("T0", cf.REC) in inputs and ("T1", cf.REC) in inputs:
        suffix_info["T0<-T1"] = grid.shared_suffix_width(
            backend, inputs[("T0", cf.REC)], inputs[("T1", cf.REC)]
        )

    # C1.0 direct visual K/V invariance audit & natural word_8 activation shift.
    gmask = _glyph_mask(folder, group, cf.REC) if model != "idefics3" else None
    invariance = dict(
        P_def_vs_U_hard=_visual_invariance(
            backend, inputs[("U_hard", cf.REC)], inputs[("P_def", cf.REC)],
            records[("U_hard", cf.REC)]["trace"], records[("P_def", cf.REC)]["trace"], layers,
        ),
        P_len_vs_U_hard=_visual_invariance(
            backend, inputs[("U_hard", cf.REC)], inputs[("P_len", cf.REC)],
            records[("U_hard", cf.REC)]["trace"], records[("P_len", cf.REC)]["trace"], layers,
        ),
    )
    natural_word8 = dict(
        P_def_vs_U_hard=_natural_word8_stats(
            backend, records[("U_hard", cf.REC)], records[("P_def", cf.REC)], group, sets["word_8"], gmask
        ),
        P_len_vs_U_hard=_natural_word8_stats(
            backend, records[("U_hard", cf.REC)], records[("P_len", cf.REC)], group, sets["word_8"], gmask
        ),
    )

    # Execute all interventions grouped by receiver capture.
    effects, self_abs = {}, {}
    for (template, receiver), subset in by_rec.items():
        rec = records[(template, receiver)]
        donors = {"clamp": rec["trace"]}
        for d in (cf.ALIGNED, cf.DON):
            if (template, d) in records:
                donors[d] = records[(template, d)]["trace"]
        for d in ("U_hard", "P_def", "T0", "T1"):
            if (d, cf.REC) in records:
                donors[d] = records[(d, cf.REC)]["trace"]

        has_clamp = any(cell["clamp"] for cell in subset.values())
        observer = path.WordReadout(backend, rec, group, sets["word_8"]) if has_clamp else None
        plans = {}
        for name, cell in subset.items():
            # Inject exact token-ID shared suffix width for suffix-scoped edits.
            resolved = dict(cell, edits=[
                dict(e, suffix_width=(
                    suffix_info[f"{template}<-{e['donor']}"]["width"]
                    if (e["scope"] == "post" and "/suffix/" in name and e["donor"] in ("U_hard", "P_def", "T1"))
                    else e.get("suffix_width")
                ))
                for e in cell["edits"]
            ])
            plans[name] = grid.compile_plan(resolved, sets, donors)
        plans["self"] = c.plan_edit("self", layers=layers)
        scores, delta = c.replay(backend, rec, plans, batch_size, observer=observer, paired=True)
        if not delta < 1e-3:
            raise ValueError(f"Self replay exceeded tolerance ({delta}) on {group['group_id']} {template}/{receiver}.")
        self_abs[f"{template}/{receiver}"] = delta
        for name, cell in subset.items():
            score = scores[name]
            eff = dict(
                **cf._score_fields(score),
                baseline=cf._score_fields(score["baseline"]),
                batch_logit_drift=score["batch_logit_drift"],
                batch_label_drift=score["batch_label_drift"],
            )
            if observer:
                for key in observer.metrics:
                    eff[key] = score[key]
                # Hard smoke-test gate: clamped target word_8 visual DLA shift MUST be identically 0.
                if "+clamp_word_8" in name or name.endswith("clamp_only_word_8"):
                    if abs(eff["delta_word8_vis_dla"]) > 1e-5:
                        raise ValueError(
                            f"Live clamp overwritten or failed on {name}: delta_word8_vis_dla={eff['delta_word8_vis_dla']}"
                        )
            effects[name] = eff

    return dict(
        group,
        baselines={k: dict(v) for k, v in baselines.items()},
        effects=effects,
        self_abs=self_abs,
        max_self_abs=max(self_abs.values()),
        invariance=invariance,
        natural_word8=natural_word8,
        suffix_info=suffix_info,
    )


@torch.inference_mode()
def run_model(model, data_root, output, backend, *, max_groups=None, batch_size=16,
              head_selection=None, midlayer_selection=None, idefics_selection=None, verify_digests=True):
    folder, manifest, groups = _load_heldout(data_root, model, max_groups)
    if model == "idefics3":
        sets, meta = grid.idefics_frozen_sets(idefics_selection, verify_digests=verify_digests)
        layers = grid.IDEFICS_LAYERS
    else:
        sets, meta = grid.qwen_frozen_sets(model, head_selection, midlayer_selection, verify_digests=verify_digests)
        layers = grid.LATE_LAYERS
    # Note: build initial cells with placeholder suffix_widths=None; exact token-ID widths resolved per scene.
    cells = grid.all_conditions(model)
    config = p41._config(backend, model, manifest, groups, batch_size)
    config.update(
        phase="phase6_bundle1",
        layers=list(layers),
        head_sets=sets,
        selection_meta=meta,
        prompts={k: grid.PROMPTS[k] for k in ("U_hard", "P_def", "P_len", "T0", "T1")},
        conditions=cells,
        max_groups=max_groups,
    )

    def trial(group):
        start = p5t.now(backend)
        row = _run_group(backend, model, folder, group, cells, sets, layers, batch_size)
        row["elapsed_s"] = p5t.now(backend) - start
        return row

    return path._shards(Path(output) / model, config, groups, trial)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-datasets", "run-qwen-phase6", "run-idefics3-c1"):
        cmd = sub.add_parser(name)
        if name == "prepare-datasets":
            cmd.add_argument("--data-root", type=Path, default=DATA_ROOT)
            cmd.add_argument("--max-groups", type=int)
            continue
        if name == "run-qwen-phase6":
            cmd.add_argument("--model", choices=("qwen2", "qwen25"), required=True)
            cmd.add_argument("--head-selection", type=Path)
            cmd.add_argument("--midlayer-selection", type=Path)
        else:
            cmd.set_defaults(model="idefics3")
            cmd.add_argument("--idefics-selection", type=Path)
        cmd.add_argument("--data-root", type=Path, default=DATA_ROOT)
        cmd.add_argument("--output", type=Path, default=OUTPUT)
        cmd.add_argument("--max-groups", type=int)
        cmd.add_argument("--batch-size", type=int, default=16)
        cmd.add_argument("--device", default="cuda")
        cmd.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    rep = sub.add_parser("summarize")
    rep.add_argument("--output", type=Path, default=OUTPUT)
    rep.add_argument("--export", type=Path)
    rep.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.command == "prepare-datasets":
        for model_key, split in (("qwen2", data.OOD), ("idefics3", data.OOD_FRESH)):
            _, m, _ = _load_heldout(args.data_root, model_key, args.max_groups)
            print(f"{split} {m['dataset_id']}", flush=True)
        return
    if args.command == "summarize":
        return summarize(args.output, n_boot=args.n_boot, export=args.export)
    backend = hooks.load_stroop_backend(*path._checkpoint(args.model), args.device, args.dtype)
    return run_model(
        args.model, args.data_root, args.output, backend,
        max_groups=args.max_groups, batch_size=args.batch_size,
        head_selection=getattr(args, "head_selection", None),
        midlayer_selection=getattr(args, "midlayer_selection", None),
        idefics_selection=getattr(args, "idefics_selection", None),
    )


if __name__ == "__main__":
    main()
