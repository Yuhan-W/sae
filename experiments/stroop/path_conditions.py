"""The Phase 4 intervention grid. Each cell names every donor, write, scope and head set."""

from experiments.stroop.counterfactual import ALIGNED, DON, REC

MID = (19, 20, 21)
QWEN_WINDOWS = ("15-18", "19-21", "22-24", "25-27")
IDEFICS_WINDOWS = ("16-19", "20-23", "24-27", "28-31")
MODELS = ("qwen2", "qwen25", "idefics3")
FACTORS = ("vis_ov", "vis_v_fixed_w", "vis_w_fixed_v")
RESCUE = (*FACTORS, "text_ov", "zero")
CONTROLS = {
    "ink_neutral": ALIGNED, "ink_congruent": "congruent",
    "word_read_conflict": REC, "word_read_black": "black_word",
}


def matched_names(selected):
    prefix, budget = selected.rsplit("_", 1)
    if prefix == "word":
        return [f"random{i}_{budget}" for i in range(5)]
    suffix = "" if budget == "8" else f"_{budget}"
    return [f"{prefix}_random{i}{suffix}" for i in range(5)]


def _edit(heads, mode, donor=ALIGNED):
    scope = "post" if mode in ("v_vis", "k_vis", "mlp_replace", "all_attn") else "last"
    if mode in ("zero", "vis_zero", "text_zero"):
        donor = None
    elif mode == "mean_vis":
        donor = "mean_vis"
    return dict(heads=heads, mode=mode, donor=donor, scope=scope)


def conditions(model):
    if model not in MODELS:
        raise ValueError(f"Unknown model {model}")
    idefics = model == "idefics3"
    cells = {}

    def add(name, task, template, receiver, edits, controls=()):
        if name in cells:
            raise ValueError(f"Duplicate condition {name}")
        cells[name] = dict(task=task, template=template, receiver=receiver,
                           edits=edits, controls=list(controls))

    def family(task, template, receiver, heads, modes, donor=ALIGNED, *, matched=True, joint=False):
        for mode in modes:
            def key(group):
                label = "19-21+" + group if joint else group
                return f"{task}/{template}/{label}/{mode}"

            randoms = matched_names(heads) if matched else []
            for group in [heads, *randoms]:
                edits = [_edit("19-21", "v_vis", donor)] if joint else []
                edits.append(_edit(group, mode, donor))
                refs = [key(control) for control in randoms] if group == heads else []
                add(key(group), task, template, receiver, edits, refs)

    if not idefics:
        for template in ("T0", "T1"):
            for prefix in (("suppress", "t1_suppress") if model == "qwen2" else ("suppress",)):
                for width in (4, 8):
                    family("P1", template, REC, f"{prefix}_{width}", ("v_vis", "k_vis"))
            family("P1", template, REC, "19-21", ("v_vis", "k_vis", "mlp_replace"), matched=False)
            for layer in MID:
                family("P1", template, REC, f"{layer}-{layer}", ("mlp_replace",), matched=False)

    if model == "qwen2":
        upstream = _edit("19-21", "all_attn", "T1")
        downstream = _edit("word_8", "vis_ov", "T1")
        for name, edits in {
            "upstream_window": [upstream],
            "upstream_block_word8": [upstream, _edit("word_8", "vis_ov", "clamp")],
            "downstream_only": [downstream],
            "joint_path": [upstream, downstream],
        }.items():
            add(f"P2/T0/{name}", "P2", "T0", REC, edits)
        prefix = "P2/T0/upstream_heads/"
        randoms = matched_names("t1_suppress_8")
        for heads in ["t1_suppress_8", *randoms]:
            refs = [prefix + r for r in randoms] if heads == "t1_suppress_8" else []
            add(prefix + heads, "P2", "T0", REC, [_edit(heads, "all_attn", "T1")], refs)
    if model == "qwen25":
        for template in ("T0", "U_hard"):
            for heads in ("suppress_8", "19-21"):
                swap = _edit(heads, "v_vis")
                add(f"P2/{template}/suppress_swap/{heads}", "P2", template, REC, [swap])
                add(f"P2/{template}/suppress_swap_block_word8/{heads}", "P2", template, REC,
                    [swap, _edit("word_8", "vis_ov")])

    for template in (("T0", "U_hard") if model == "qwen25" else ("T0",)):
        for task, receiver in (("D1", REC), ("D2", ALIGNED)):
            family(task, template, receiver, "word_8", FACTORS, DON)
            family(task, template, receiver, "word_16", FACTORS if idefics else ("vis_ov",), DON)
            if not idefics:
                family(task, template, receiver, "19-21", ("v_vis",), DON, matched=False)
                for heads in ("word_8", "word_16"):
                    family(task, template, receiver, heads, ("vis_ov",), DON, joint=True)
            ceiling = "16-31" if idefics else "19-27"
            family(task, template, receiver, ceiling, ("v_vis",), DON, matched=False)

    for template in (("T0",) if idefics else ("T0", "U0", "U1", "U_hard")):
        family("D3", template, REC, "word_8", RESCUE)
        if idefics:
            family("D3", template, REC, "word_16", RESCUE)
    for task, role in CONTROLS.items():
        template = "word" if task.startswith("word_read") else "T0"
        modes = ("zero", "vis_ov", "vis_v_fixed_w") if role == REC else ("zero",)
        for heads in (("word_8", "word_16") if idefics else ("word_8",)):
            family("D4/" + task, template, role, heads, modes)
    for window in IDEFICS_WINDOWS if idefics else QWEN_WINDOWS:
        family("H3", "T0", REC, window, ("v_vis", "k_vis"), matched=False)
    return cells


def plan(cell, sets, donors):
    """Preserve both stages even when a selected late head is also in the upstream window."""
    from collections import defaultdict
    from dataclasses import replace
    from experiments.stroop.circuit import plan_edit

    result = defaultdict(list)
    for edit in cell["edits"]:
        heads, mode, donor = (edit[k] for k in ("heads", "mode", "donor"))
        if heads in sets:
            targets = dict(heads=sets[heads])
        else:
            lo, hi = map(int, heads.split("-"))
            targets = dict(layers=range(lo, hi + 1))
        parts = {"zero": "total", "vis_zero": "vis_only", "text_zero": "text_only"}
        if mode in parts:
            items = plan_edit("head_zero", part=parts[mode], **targets, scope=edit["scope"])
        else:
            if mode == "mean_vis":
                mode, donor = "vis_ov", "mean_vis"
            items = plan_edit(mode, donors[donor] if donor else None, **targets, scope=edit["scope"])
        for layer, item in items.items():
            result[layer].append(replace(item, reference_row=0) if donor == "clamp" else item)
    return dict(result)
