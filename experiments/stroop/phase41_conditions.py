"""Frozen Phase 4.1 intervention grids and shared condition names."""

from experiments.stroop.counterfactual import ALIGNED, DON, REC
from experiments.stroop.path_conditions import (
    CONTROLS, FACTORS, IDEFICS_WINDOWS, MODELS, RESCUE, _edit, matched_names,
)

PRIMARY = ("T0", "U_hard")
GATE_PROMPTS = (("T0", ALIGNED), ("T0", REC), ("U_hard", REC), ("word", REC), ("word", "black_word"))
GENERATE = tuple(f"D3/{template}/word_8/{mode}" for template in PRIMARY for mode in ("vis_ov", "text_ov"))


def clamp_paths(model):
    """Map each unblocked path to its word clamp and five downstream random clamps."""
    if model == "qwen2":
        paths = [("T0", "upstream_window", ""), ("T0", "upstream_heads", "/t1_suppress_8")]
        suffix = "_clamp_"
    elif model == "qwen25":
        paths = [(t, "suppress_swap", "/" + u) for t in PRIMARY for u in ("suppress_8", "19-21")]
        suffix = "_clamp_self_"
    else:
        return {}
    result = {}
    for template, stage, target in paths:
        prefix = f"P21/{template}/{stage}"
        clamped = prefix + suffix
        result[prefix + target] = (clamped + "word8" + target,
                                   [f"{clamped}random{i}{target}" for i in range(5)])
    return result


def _qwen(model):
    cells = {}

    def add(name, edits, controls=()):
        cells[name] = dict(task="P21", template=name.split("/")[1], receiver=REC,
                           edits=edits, controls=list(controls))

    for name, (word, randoms) in clamp_paths(model).items():
        controls = []
        if model == "qwen2":
            window = name.endswith("upstream_window")
            upstream = _edit("19-21" if window else "t1_suppress_8", "all_attn", "T1")
            if not window:
                for heads in matched_names("t1_suppress_8"):
                    control = name.replace("t1_suppress_8", heads)
                    controls.append(control)
                    add(control, [_edit(heads, "all_attn", "T1")])
        else:
            upstream = _edit(name.split("/")[-1], "v_vis")
        add(name, [upstream], controls)
        add(word, [upstream, _edit("word_8", "vis_ov", "clamp")], randoms)
        for control, heads in zip(randoms, matched_names("word_8"), strict=True):
            add(control, [upstream, _edit(heads, "vis_ov", "clamp")])
    return cells


def _idefics3():
    cells = {}

    def family(task, template, receiver, heads, modes, donor=ALIGNED):
        randoms = matched_names(heads) if heads.startswith("word_") else []
        for mode in modes:
            prefix = f"{task}/{template}/"
            refs = [f"{prefix}{r}/{mode}" for r in randoms]
            for group in [heads, *randoms]:
                cells[f"{prefix}{group}/{mode}"] = dict(
                    task=task, template=template, receiver=receiver, edits=[_edit(group, mode, donor)],
                    controls=refs if group == heads else [])

    for template in ("T0", "U0", "U1", "U_hard"):
        family("D3", template, REC, "word_8", RESCUE)
    for template in PRIMARY:
        family("D3", template, REC, "word_16", ("vis_ov", "zero"))
        for task, receiver in (("D1", REC), ("D2", ALIGNED)):
            family(task, template, receiver, "word_8", FACTORS, DON)
            family(task, template, receiver, "word_16", ("vis_ov",), DON)
            family(task, template, receiver, "16-31", ("v_vis",), DON)
    for task, receiver in CONTROLS.items():
        template = "word" if task.startswith("word_read") else "T0"
        # Aligned neutral on itself is an identity control for both replacement modes.
        family("D4/" + task, template, receiver, "word_8", ("zero", "vis_ov", "vis_v_fixed_w"))
    for window in IDEFICS_WINDOWS:
        family("H3", "T0", REC, window, ("v_vis", "k_vis"))
    return cells


def conditions(model):
    if model not in MODELS:
        raise ValueError(f"Unknown model {model}")
    return _idefics3() if model == "idefics3" else _qwen(model)
