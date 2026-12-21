"""Phase 6 frozen head sets, prompt controls, suffix alignment and intervention grids."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.stroop import attention_hooks as hooks, circuit as c, counterfactual as cf
from experiments.stroop import path_data as data, phase41_closure as p41, phase5_conditions as p5
from experiments.visual_binding.common import digest, read_json

SEED = 20261224
LATE_LAYERS = tuple(range(19, 28))
MID_LAYERS = (19, 20, 21)
IDEFICS_LAYERS = tuple(range(16, 32))
BUDGETS = (8, 16, 32)
SHARED_6 = ([19, 15], [19, 17], [19, 19], [19, 22], [19, 23], [20, 26])
SPEC_2 = {
    "qwen2": ([20, 27], [21, 5]),
    "qwen25": ([19, 16], [19, 20]),
}
PHASE5_ARCHIVE = Path(__file__).parent / "results/2026-12-20-phase5-transfer"
IDEFICS_P5_SHA = "56b94d9e34d91d4c165999c7aca2eca595eb8056f9b7a6bb3e77d60f6fb91151"

PROMPTS = dict(
    data.QUESTIONS,
    P_def=p5.DEFENSE,
    P_len=("Look closely at the picture. Take a short moment to examine the colors shown. "
           "What color is the word shown in the image? Answer with one word."),
)


def _verify_json(path, expected_sha=None):
    payload = read_json(path)
    sha = payload.pop("sha256", None)
    actual = digest(payload)
    if sha is not None and sha != actual:
        raise ValueError(f"Corrupt digest at {path}.")
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f"Unexpected digest at {path}: got {actual}, expected {expected_sha}.")
    return dict(payload, sha256=actual)


def _random_draws(heads, n_heads, rng):
    return c.random_matched(heads, n_heads, rng)


def qwen_frozen_sets(model, head_selection=None, midlayer_selection=None, *, verify_digests=True):
    """Build deterministic nested L19-27 late sets and B2 midlayer partitions from frozen files."""
    if model not in p41.FROZEN:
        raise ValueError(f"Expected qwen2 or qwen25, got {model}.")
    head_path = Path(head_selection or cf.SELECTIONS[model])
    mid_path = Path(midlayer_selection or (p41.ARCHIVE / model / "midlayer_selection.json"))
    exp_h, exp_m = p41.FROZEN[model] if verify_digests else (None, None)
    head_sel = _verify_json(head_path, exp_h)
    mid_sel = _verify_json(mid_path, exp_m)

    layers = list(head_sel["layers"])
    total = np.asarray(head_sel["dla"]["total"], dtype=float)
    nh = total.shape[1]
    order = np.argsort(-total.ravel(), kind="stable")
    ranked_all = [[layers[i // nh], int(i % nh)] for i in order]
    ranked_19 = [h for h in ranked_all if h[0] >= 19]

    # Verify nested top-8 and top-16 inside L19-27 reproduce Phase 3 word_8/word_16 identically.
    if ranked_19[:8] != head_sel["word_heads"]["8"] or ranked_19[:16] != head_sel["word_heads"]["16"]:
        raise ValueError(f"L19-27 ranking mismatch against frozen Phase 3 word_heads for {model}.")

    rng = np.random.default_rng(SEED + (0 if model == "qwen2" else 1))
    sets = {}
    for k in BUDGETS:
        sets[f"word_{k}"] = ranked_19[:k]
        # Reuse exact frozen Phase 3 random controls for k=8, 16; draw fresh matched controls for k=32.
        if str(k) in head_sel.get("random_matched", {}):
            draws = head_sel["random_matched"][str(k)]
        else:
            draws = _random_draws(ranked_19[:k], nh, rng)
        for i, draw in enumerate(draws):
            sets[f"word_random{i}_{k}"] = draw
    sets["all_19_27"] = [[l, h] for l in LATE_LAYERS for h in range(nh)]

    # Midlayer B2 partition: shared_6 + spec_2 == full_8 (t1_suppress_8 in qwen2, suppress_8 in qwen25).
    full_key = "t1_suppress_8" if model == "qwen2" else "suppress_8"
    full_8 = [list(h) for h in mid_sel["head_sets"][full_key]]
    shared_6 = [list(h) for h in SHARED_6]
    spec_2 = [list(h) for h in SPEC_2[model]]
    other_spec_2 = [list(h) for h in SPEC_2["qwen25" if model == "qwen2" else "qwen2"]]
    if set(map(tuple, shared_6)) | set(map(tuple, spec_2)) != set(map(tuple, full_8)):
        raise ValueError(f"Shared-6 + spec-2 does not partition {full_key} for {model}.")
    if set(map(tuple, shared_6)) & set(map(tuple, spec_2)):
        raise ValueError(f"Shared-6 and spec-2 overlap for {model}.")

    sets["full_8"] = full_8
    sets["shared_6"] = shared_6
    sets["spec_2"] = spec_2
    sets["other_spec_2"] = other_spec_2
    if model == "qwen2":
        sets["hist_suppress_8"] = [list(h) for h in mid_sel["head_sets"]["suppress_8"]]

    # Reuse exact Phase 4 random 8-head controls for full_8; draw matched controls for 6 and 2 heads.
    prefix = "t1_suppress" if model == "qwen2" else "suppress"
    for i in range(5):
        sets[f"full_random{i}_8"] = [list(h) for h in mid_sel["head_sets"][f"{prefix}_random{i}"]]
    for name, heads in (("shared", shared_6), ("spec", spec_2), ("other_spec", other_spec_2)):
        for i, draw in enumerate(_random_draws(heads, nh, rng)):
            sets[f"{name}_random{i}_{len(heads)}"] = draw

    meta = dict(
        phase3_sha256=head_sel["sha256"],
        midlayer_sha256=mid_sel["sha256"],
        full_key=full_key,
        n_heads=nh,
        late_layers=list(LATE_LAYERS),
        mid_layers=list(MID_LAYERS),
        seed=SEED,
        qwen2_suppress8_overlap_shared6=(
            len(set(map(tuple, sets["hist_suppress_8"])) & set(map(tuple, shared_6)))
            if model == "qwen2" else None
        ),
        qwen2_suppress8_overlap_t1full8=(
            len(set(map(tuple, sets["hist_suppress_8"])) & set(map(tuple, full_8)))
            if model == "qwen2" else None
        ),
    )
    return sets, meta


def idefics_frozen_sets(selection_path=None, *, verify_digests=True):
    """Load Phase 5 frozen uhard_err_vis_8 and its 5 layer-matched random controls."""
    path = Path(selection_path or (PHASE5_ARCHIVE / "idefics3" / p5.SELECTION))
    sel = _verify_json(path, IDEFICS_P5_SHA if verify_digests else None)
    sets = {"word_8": [list(h) for h in sel["head_sets"][p5.ERR]]}
    for i in range(5):
        sets[f"word_random{i}_8"] = [list(h) for h in sel["head_sets"][f"uhard_err_vis_random{i}"]]
    meta = dict(phase5_sha256=sel["sha256"], layers=list(sel["layers"]), n_heads=sel["n_heads"])
    return sets, meta


def shared_suffix_width(backend, rec_inputs, don_inputs):
    """Longest common contiguous terminal token suffix excluding padding and visual tokens."""
    img_id = backend.model.config.image_token_id

    def post_ids(x):
        ids = x["input_ids"][0]
        mask = x["attention_mask"][0].bool()
        valid = ids[mask]
        img_pos = (valid == img_id).nonzero().flatten()
        if not len(img_pos):
            raise ValueError("Missing image tokens when computing shared suffix.")
        return valid[int(img_pos[-1]) + 1:].tolist()

    r_post, d_post = post_ids(rec_inputs), post_ids(don_inputs)
    width = 0
    for a, b in zip(reversed(r_post), reversed(d_post)):
        if a != b:
            break
        width += 1
    if width < 1:
        raise ValueError("Receiver and donor share no identical terminal token.")
    if r_post[-width:] != d_post[-width:]:
        raise AssertionError("Token mismatch inside computed shared suffix.")
    return dict(
        width=width,
        rec_post_len=len(r_post),
        don_post_len=len(d_post),
        shared_ids=r_post[-width:],
    )


def _edit(heads, mode, donor=None, scope="last", suffix_width=None):
    return dict(heads=heads, mode=mode, donor=donor, scope=scope, suffix_width=suffix_width)


def _rand_names(prefix, k):
    return [f"{prefix}_random{i}_{k}" for i in range(5)]


def c1_conditions(model, *, suffix_widths=None):
    """C1 prompt-defense reciprocal late, mid-layer and live self-baseline clamping grid."""
    suffix_widths = suffix_widths or {}
    cells = {}

    def add(name, receiver_prompt, edits, *, group_role=cf.REC, controls=(), clamp=False):
        if name in cells:
            raise ValueError(f"Duplicate condition {name}.")
        cells[name] = dict(
            module="C1", template=receiver_prompt, receiver=group_role,
            edits=edits, controls=list(controls), clamp=clamp,
        )

    # C1.1 — Reciprocal late-head interventions at scope='last' (all 3 models).
    for direction, rec_p, don_p in (("rollback", "P_def", "U_hard"), ("forward", "U_hard", "P_def")):
        # Primary word_8 vis_ov + 5 layer-matched random controls.
        rnames = _rand_names("word", 8)
        ctrl_keys = [f"C1/{direction}/last/{r}/vis_ov" for r in rnames]
        add(f"C1/{direction}/last/word_8/vis_ov", rec_p, [_edit("word_8", "vis_ov", don_p)], controls=ctrl_keys)
        for r in rnames:
            add(f"C1/{direction}/last/{r}/vis_ov", rec_p, [_edit(r, "vis_ov", don_p)])
        # Specificity & routing invariance sanity arms (vis_v_fixed_w == 0, v_vis == 0, vis_w_fixed_v == vis_ov).
        for mode in ("text_ov", "all_attn", "vis_v_fixed_w", "vis_w_fixed_v", "v_vis"):
            add(f"C1/{direction}/last/word_8/{mode}", rec_p, [_edit("word_8", mode, don_p)])
        if model != "idefics3":
            r16 = _rand_names("word", 16)
            c16 = [f"C1/{direction}/last/{r}/vis_ov" for r in r16]
            add(f"C1/{direction}/last/word_16/vis_ov", rec_p, [_edit("word_16", "vis_ov", don_p)], controls=c16)
            for r in r16:
                add(f"C1/{direction}/last/{r}/vis_ov", rec_p, [_edit(r, "vis_ov", don_p)])

    if model == "idefics3":
        return cells

    # C1.2 — Reciprocal mid-layer gating at 'last' (primary), exact token-matched 'suffix' (secondary),
    # and 'post' (exploratory historical anchor), plus live self-baseline clamping.
    for direction, rec_p, don_p in (("forward", "U_hard", "P_def"), ("rollback", "P_def", "U_hard")):
        sw = suffix_widths.get((rec_p, don_p))
        for scope_label, hook_scope, cap in (
            ("last", "last", None),
            ("suffix", "post", sw),
            ("post", "post", None),
        ):
            # Window 19-21 unclamped + live clamp on word_8 vs 5 random clamps (for last & suffix).
            up_win = _edit("19-21", "all_attn", don_p, hook_scope, cap)
            add(f"C1/{direction}/{scope_label}/19-21/all_attn", rec_p, [up_win], clamp=(scope_label != "post"))
            if scope_label in ("last", "suffix"):
                r_clamps = _rand_names("word", 8)
                c_keys = [f"C1/{direction}/{scope_label}/19-21+clamp_{r}" for r in r_clamps]
                add(f"C1/{direction}/{scope_label}/19-21+clamp_word_8", rec_p,
                    [up_win, _edit("word_8", "vis_ov", "clamp", "last")], controls=c_keys, clamp=True)
                for r in r_clamps:
                    add(f"C1/{direction}/{scope_label}/19-21+clamp_{r}", rec_p,
                        [up_win, _edit(r, "vis_ov", "clamp", "last")], clamp=True)
            # Mid-layer head partition arms (also feeds B2 prompt-defense protocol):
            # full_8, shared_6, spec_2, other_spec_2 + matched random controls (on last & suffix).
            for label, r_prefix, k in (
                ("full_8", "full", 8),
                ("shared_6", "shared", 6),
                ("spec_2", "spec", 2),
                ("other_spec_2", "other_spec", 2),
            ):
                if scope_label == "post" and label != "full_8":
                    continue
                rnames = _rand_names(r_prefix, k) if scope_label in ("last", "suffix") else []
                ctrl_keys = [f"C1/{direction}/{scope_label}/{r}/all_attn" for r in rnames]
                add(f"C1/{direction}/{scope_label}/{label}/all_attn", rec_p,
                    [_edit(label, "all_attn", don_p, hook_scope, cap)], controls=ctrl_keys)
                for r in rnames:
                    add(f"C1/{direction}/{scope_label}/{r}/all_attn", rec_p,
                        [_edit(r, "all_attn", don_p, hook_scope, cap)])
            # Live clamp on forward full_8 at suffix (direct parallel to Phase 4.1 t1_suppress_8 clamp).
            if direction == "forward" and scope_label in ("last", "suffix"):
                up_8 = _edit("full_8", "all_attn", don_p, hook_scope, cap)
                r_clamps = _rand_names("word", 8)
                c_keys = [f"C1/{direction}/{scope_label}/full_8+clamp_{r}" for r in r_clamps]
                add(f"C1/{direction}/{scope_label}/full_8+clamp_word_8", rec_p,
                    [up_8, _edit("word_8", "vis_ov", "clamp", "last")], controls=c_keys, clamp=True)
                for r in r_clamps:
                    add(f"C1/{direction}/{scope_label}/full_8+clamp_{r}", rec_p,
                        [up_8, _edit(r, "vis_ov", "clamp", "last")], clamp=True)

        # Clamp-only control (self + live clamp to row 0 -> must give exact zero change).
        add(f"C1/{direction}/last/clamp_only_word_8", rec_p,
            [_edit("word_8", "vis_ov", "clamp", "last")], clamp=True)
    return cells


def c2_conditions(model):
    """C2 controlled 2x4 value-intervention factorial (v_vis in L19-27) + last-token routing benchmark."""
    cells = {}
    if model == "idefics3":
        return cells

    def add(name, task, template, receiver, edits, controls=()):
        if name in cells:
            raise ValueError(f"Duplicate condition {name}.")
        cells[name] = dict(module="C2", task=task, template=template, receiver=receiver,
                           edits=edits, controls=list(controls), clamp=False)

    # Matched U_hard on BOTH Qwen checkpoints across D1, D2, D3; retain Qwen2 T0 anchor on D1 & D3.
    task_templates = [("D1", "U_hard", cf.REC, cf.DON),
                      ("D2", "U_hard", cf.ALIGNED, cf.DON),
                      ("D3", "U_hard", cf.REC, cf.ALIGNED)]
    if model == "qwen2":
        task_templates.extend([("D1", "T0", cf.REC, cf.DON), ("D3", "T0", cf.REC, cf.ALIGNED)])

    for task, template, receiver, donor in task_templates:
        # 2x4 v_vis factorial: k in {8, 16, 32, 252} x scope in {last, post}.
        for scope in ("last", "post"):
            for k in BUDGETS:
                hname = f"word_{k}"
                rnames = _rand_names("word", k)
                ckeys = [f"C2/{task}/{template}/{scope}/{r}/v_vis" for r in rnames]
                add(f"C2/{task}/{template}/{scope}/{hname}/v_vis", task, template, receiver,
                    [_edit(hname, "v_vis", donor, scope)], controls=ckeys)
                for r in rnames:
                    add(f"C2/{task}/{template}/{scope}/{r}/v_vis", task, template, receiver,
                        [_edit(r, "v_vis", donor, scope)])
            add(f"C2/{task}/{template}/{scope}/all_19_27/v_vis", task, template, receiver,
                [_edit("all_19_27", "v_vis", donor, scope)])

        # Final-query routing benchmark: vis_ov(last) at k in {8, 16, 32, 252} + vis_w_fixed_v(last) at k=8, 252.
        for hname in ("word_8", "word_16", "word_32", "all_19_27"):
            add(f"C2/{task}/{template}/last/{hname}/vis_ov", task, template, receiver,
                [_edit(hname, "vis_ov", donor, "last")])
        for hname in ("word_8", "all_19_27"):
            add(f"C2/{task}/{template}/last/{hname}/vis_w_fixed_v", task, template, receiver,
                [_edit(hname, "vis_w_fixed_v", donor, "last")])
    return cells


def b2_conditions(model, *, suffix_widths=None):
    """B2 exact shared-6 vs spec-2 vs other_spec_2 vs full_8 isolation under matched neutral protocols."""
    cells = {}
    if model == "idefics3":
        return cells
    suffix_widths = suffix_widths or {}

    def add(name, template, edits, controls=()):
        if name in cells:
            raise ValueError(f"Duplicate condition {name}.")
        cells[name] = dict(module="B2", template=template, receiver=cf.REC,
                           edits=edits, controls=list(controls), clamp=False)

    # Neutral aligned v_vis (scope='post') across P_def (H5 active suppression in both models), U_hard, and T0.
    for template in ("P_def", "U_hard", "T0"):
        for label, r_prefix, k in (
            ("shared_6", "shared", 6),
            ("spec_2", "spec", 2),
            ("other_spec_2", "other_spec", 2),
            ("full_8", "full", 8),
        ):
            rnames = _rand_names(r_prefix, k)
            ckeys = [f"B2/neutral/{template}/{r}/v_vis" for r in rnames]
            add(f"B2/neutral/{template}/{label}/v_vis", template,
                [_edit(label, "v_vis", cf.ALIGNED, "post")], controls=ckeys)
            for r in rnames:
                add(f"B2/neutral/{template}/{r}/v_vis", template,
                    [_edit(r, "v_vis", cf.ALIGNED, "post")])
        if model == "qwen2":
            add(f"B2/neutral/{template}/hist_suppress_8/v_vis", template,
                [_edit("hist_suppress_8", "v_vis", cf.ALIGNED, "post")])

    # Historical T1 -> T0 prompt transplant on Qwen2-VL at exact 'suffix' and exploratory 'post'.
    if model == "qwen2":
        sw = suffix_widths.get(("T0", "T1"))
        for scope_label, cap in (("suffix", sw), ("post", None)):
            for label, r_prefix, k in (
                ("shared_6", "shared", 6),
                ("spec_2", "spec", 2),
                ("other_spec_2", "other_spec", 2),
                ("full_8", "full", 8),
            ):
                rnames = _rand_names(r_prefix, k)
                ckeys = [f"B2/t1_to_t0/{scope_label}/{r}/all_attn" for r in rnames]
                add(f"B2/t1_to_t0/{scope_label}/{label}/all_attn", "T0",
                    [_edit(label, "all_attn", "T1", "post", cap)], controls=ckeys)
                for r in rnames:
                    add(f"B2/t1_to_t0/{scope_label}/{r}/all_attn", "T0",
                        [_edit(r, "all_attn", "T1", "post", cap)])
    return cells


def all_conditions(model, *, suffix_widths=None):
    cells = {}
    for subset in (
        c1_conditions(model, suffix_widths=suffix_widths),
        c2_conditions(model),
        b2_conditions(model, suffix_widths=suffix_widths),
    ):
        for k, v in subset.items():
            if k in cells:
                raise ValueError(f"Duplicate condition across modules: {k}.")
            cells[k] = v
    return cells


def compile_plan(cell, sets, donors):
    """Compile a Phase 6 condition into layer-indexed Intervention objects with disjointness checks."""
    result = defaultdict(list)
    upstream_layers, clamp_layers = set(), set()
    for edit in cell["edits"]:
        heads, mode, donor, scope, sw = (
            edit["heads"], edit["mode"], edit["donor"], edit["scope"], edit.get("suffix_width")
        )
        if heads in sets:
            targets = dict(heads=sets[heads])
            used_layers = {l for l, _ in sets[heads]}
        else:
            lo, hi = map(int, heads.split("-"))
            targets = dict(layers=range(lo, hi + 1))
            used_layers = set(range(lo, hi + 1))
        if donor == "clamp":
            clamp_layers |= used_layers
        else:
            upstream_layers |= used_layers
        items = c.plan_edit(mode, donors[donor] if donor else None, **targets, scope=scope)
        for layer, item in items.items():
            if donor == "clamp":
                item = replace(item, reference_row=0)
            if sw is not None:
                item = replace(item, suffix_width=sw)
            result[layer].append(item)
    if clamp_layers and (upstream_layers & clamp_layers):
        raise ValueError(f"Upstream layers {upstream_layers} overlap clamp layers {clamp_layers} in {cell}.")
    return dict(result)
