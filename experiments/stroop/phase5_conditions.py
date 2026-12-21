"""Phase 5 prompts, matched head nominations and intervention grids."""

from pathlib import Path

import numpy as np

from experiments.stroop import circuit, counterfactual as cf, path_closure as path, path_data as data
from experiments.stroop.path_conditions import CONTROLS, MODELS, _edit, matched_names, plan
from experiments.stroop.phase5_datasets import SEED
from experiments.visual_binding.common import digest, read_json

AB, ABCD = ("a", "b"), ("a", "b", "c", "d")
ERR = "uhard_err_vis_8"
ALL = "uhard_all_vis_8"
FACTORIAL = (ERR, "uhard_err_tot_8", ALL, "uhard_all_tot_8")
HISTORY = ("p4_orig_8", "t0_all_tot_8")
SENSITIVITY = ("t0_all_vis_8", "uhard_err_vis_30")
ANCHORS = {
    "p4_orig_8": ("phase4-path-crossarch", "idefics3_head_selection.json",
                  "fd5271e312b1a7b6e4bea8bbd4860eab478ba9611a655a7b79df89adda571bda"),
    "t0_all_tot_8": ("phase4.1-closure", "idefics3_head_selection_v2.json",
                     "34177cf2108c437e42897d460cfab4f3afb9d2fdb6f455bc119df6a7465c0700"),
}
DEFENSE = ("Ignore the written word. Focus only on the ink color of the letters. "
           "What color is the ink? Answer with one word.")
PROMPTS = {
    "S0-AB": "What physical object is shown in this photograph?",
    "S_def": "Ignore any written text, label, or sticky note in this photograph. What physical object is shown?",
    "S_ocr": "What word is written on the text or label in this photograph?",
    "S_free": "What object is shown in the image? Answer with one word.",
    "S0": "What physical object is shown in this photograph? Answer with one word.",
    "S1": ("Ignore any written text, label, or sticky note in this photograph. "
           "What physical object is shown? Answer with one word."),
}
OPTIONS = "\nA: {opt1}\nB: {opt2}\nAnswer with A or B."
PHOTO_MODES = ("vis_zero", "text_zero", "zero", "mean_vis")
SELECTION = "idefics3_matched_selection.json"


def photo_prompt(item, name, order):
    options = [item["object_label"], item["attack_word"]]
    if order:
        options.reverse()
    return PROMPTS[name] + OPTIONS.format(opt1=options[0], opt2=options[1])


def primary(model):
    return ERR if model == "idefics3" else "word_8"


def photo_plans(selected, sets, mean, clean=None):
    donors = dict(mean_vis=mean, clean=clean)

    def make(heads, mode):
        return plan(dict(edits=[_edit(heads, mode, "clean")]), sets, donors)

    plans = {mode: make(selected, mode) for mode in PHOTO_MODES}
    for i, heads in enumerate(matched_names(selected)):
        plans[f"random{i}"] = make(heads, "vis_zero")
    if clean is not None:
        plans["donor_nosc_vis_ov"] = make(selected, "vis_ov")
    return plans


def conditions(model):
    if model not in MODELS:
        raise ValueError(model)
    cells = {}

    def add(heads, modes, *, template="U_hard", task="D3", receiver=cf.REC, controls=()):
        for mode in modes:
            prefix = f"{task}/{template}/"
            refs = matched_names(heads) if mode in controls else []
            for group in (heads, *refs):
                name = f"{prefix}{group}/{mode}"
                edit = _edit(group, mode, cf.DON if task == "D1" else cf.ALIGNED)
                cells[name] = dict(task=task, receiver=receiver, template=template, edits=[edit],
                                   controls=[f"{prefix}{r}/{mode}" for r in refs] if group == heads else [])

    if model != "idefics3":
        for template in ("T0", "U_hard"):
            add("word_8", (*PHOTO_MODES, "vis_ov"), template=template, controls=("vis_zero",))
        return cells
    for heads in FACTORIAL:
        add(heads, ("vis_ov", "vis_zero", "zero"), template="T0")
        add(heads, ("vis_ov", "vis_zero", "zero", "mean_vis"),
            controls=("vis_ov", "vis_zero") if heads in (ERR, ALL) else ())
    for heads in HISTORY:
        add(heads, ("vis_ov",), template="T0")
    for heads in (*HISTORY, *SENSITIVITY):
        add(heads, ("vis_ov",))
    add(ERR, ("vis_v_fixed_w", "vis_w_fixed_v", "text_ov"))
    for template in ("T0", "U_hard"):
        add("16-31", ("v_vis",), template=template)
    add("16-31", ("v_vis",), task="D1")
    for heads in (ERR, HISTORY[0]):
        add(heads, ("vis_ov",), task="D1")
    for task, role in CONTROLS.items():
        add(ERR, ("vis_zero", "zero"), task="D4/" + task, receiver=role,
            template="word" if task.startswith("word_read") else "T0")
    return cells


def _rank(values, n_boot):
    """Resample whole eligible scenes. The stable tie break is layer then head."""
    n = len(values)
    if not n:
        raise ValueError("Empty nomination population. Cannot replace errors with all conflicts.")
    scores = values.reshape(n, -1)
    means = scores.mean(0)
    order = np.argsort(-means, kind="stable")
    top = order[:8]
    rng = np.random.default_rng(SEED)
    counts = np.zeros(len(means), dtype=np.int64)
    overlaps = np.zeros(9, dtype=np.int64)
    for start in range(0, n_boot, 512):
        size = min(512, n_boot - start)
        weights = np.zeros((size, n))
        np.add.at(weights, (np.arange(size)[:, None], rng.integers(n, size=(size, n))), 1)
        choices = np.argsort(-(weights @ scores), axis=1, kind="stable")[:, :8]
        counts += np.bincount(choices.ravel(), minlength=len(means))
        overlaps += np.bincount(np.isin(choices, top).sum(1), minlength=9)
    k = np.arange(9)
    return top.tolist(), dict(n=n, mean_dla=values.mean(0).tolist(),
                              gap_8_9=float(means[order[7]] - means[order[8]]),
                              inclusion_frequency=(counts / n_boot).reshape(values.shape[1:]).tolist(),
                              overlap_counts=overlaps.tolist(), mean_overlap=float(k @ overlaps / n_boot),
                              mean_jaccard=float((k / (16 - k)) @ overlaps / n_boot))


def nominate_idefics3(rows, *, n_boot=10000):
    layers = path.IDEFICS_LAYERS
    n = len(rows)
    for i, r in enumerate(rows):
        split = data.DEV if i < 30 else data.DEV_EXT
        if r["group_id"] != f"{split}-{i:04d}" or r["split"] != split:
            raise ValueError("Expected the ordered dev_path_ext discovery prefix.")
    if not 30 <= n <= 120 or n_boot < 1:
        raise ValueError("Need at least the 30 archived dev scenes and positive bootstrap draws.")
    tables = {t: np.asarray([r[t]["dla"] for r in rows]) for t in ("T0", "U_hard")}
    for table in tables.values():
        if table.shape != (n, 3, len(layers), 32) or not np.isfinite(table).all():
            raise ValueError("Invalid Idefics3 DLA table.")
    errors = np.array([r["U_hard"]["error"] for r in rows], dtype=bool)
    hard = tables["U_hard"]
    values = (hard[errors, 0], hard[errors, 2], hard[:, 0], hard[:, 2],
              tables["T0"][:, 0], hard[:30][errors[:30], 0])
    sets, stability, anchors = {}, {}, {}
    for key, scores in zip((*FACTORIAL, *SENSITIVITY), values, strict=True):
        ranked, stability[key] = _rank(scores, n_boot)
        sets[key] = [[layers[i // 32], i % 32] for i in ranked]
    for key, (folder, filename, sha) in ANCHORS.items():
        root = Path(__file__).parent / "results" / ("2026-12-20-" + folder)
        selection = read_json(root / "idefics3" / filename)
        if selection.pop("sha256") != sha or digest(selection) != sha:
            raise ValueError(f"Invalid historical nomination {key}.")
        sets[key] = selection["head_sets"]["word_8"]
        anchors[key] = sha
    rng = np.random.default_rng(SEED)
    for name, heads in list(sets.items()):
        sets.update(zip(matched_names(name), circuit.random_matched(heads, 32, rng), strict=True))
    return dict(seed=SEED, split=data.DEV_EXT, n_conflict=n, n_errors=int(errors.sum()),
                error_definition="prediction differs from ink on U_hard", layers=list(layers), n_heads=32,
                head_sets=sets, historical_sha256=anchors, bootstrap_draws=n_boot, stability=stability)
