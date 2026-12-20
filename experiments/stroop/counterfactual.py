"""Phase 3.5 frozen-head tri-color counterfactuals and visual K/V swaps.

Generate independent scenes, run one model at a time, then summarize paired
effects without loading a checkpoint. All interventions use template T0.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import tempfile

import matplotlib
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

from experiments.stroop import behavior, dataset as ds
from experiments.stroop.capture import coverage_weights
from experiments.visual_binding.common import (
    atomic_json, complete_shard, digest, file_hash, finish_shard, initialize_run, read_json,
)

SEED = 20261221
SIZE = 448
MARGIN = ds.TOKEN_PX
DATA = Path("data/stroop/confirm_fresh_seed20261221")
OUTPUT = Path("runs/q2_stroop/phase35")
ARCHIVE = Path(__file__).parent / "results/2026-12-20-phase3"
SELECTIONS = {"qwen2": ARCHIVE / "phase3a_head_selection.json",
              "qwen25": ARCHIVE / "qwen25_head_selection.json"}
REC, DON = "rec_conflict", "don_conflict"
ALIGNED, SHIFTED = "don_neutral_aligned", "don_neutral_shifted"
VARIANTS = {REC: "B", DON: "C", ALIGNED: "N", SHIFTED: "N", "congruent": "A", "black_word": "B"}


def _limit(max_groups):
    if max_groups is not None and max_groups < 2:
        raise ValueError("Use at least 2 independent groups.")
    return min(36, max_groups) if max_groups is not None else 36


def _assignments(seed):
    """Each round is balanced. The sixth repeats one nonzero B offset."""
    rng = np.random.default_rng(seed)
    colors = rng.permutation(ds.COLOR_WORDS).tolist()
    offsets = rng.permutation(np.arange(1, 6)).tolist()
    for i, offset in enumerate(offsets + offsets[:1]):
        other = offsets[(i + 1) % 5] if i < 5 else offsets[2]
        fonts = rng.permutation(ds.TRAIN_FONTS).tolist()
        for a, font, neutral in zip(rng.permutation(6), fonts, ds.NEUTRAL_TEST + ds.NEUTRAL_DEV):
            yield dict(A=colors[a], B=colors[(a + offset) % 6], C=colors[(a + other) % 6],
                       N=neutral, font=font)


@lru_cache(maxsize=1)
def _legacy_centers(directory):
    """Exclude actual glyph centers from all three original evaluation splits."""
    centers = set()
    for split in ds.DEFAULT_SPLITS:
        for g in ds.plan_groups(split, 20261202, SIZE, directory):
            mask = ds.glyph_mask(g["text"], directory / g["font"], g["font_size"],
                                 g["text_origin"], SIZE)
            for x0, y0, x1, y1 in (mask.getbbox(), g["text_box"]):
                centers.add(((x0 + x1) / 2, (y0 + y1) / 2))
    return frozenset(centers)


def _glyph(word, path, width):
    # Match actual ink extents, including side bearings. Even dimensions put
    # every bounding-box center on the exact same integer pixel coordinate.
    size, (left, top, _, _) = ds._fit_font(word, path, SIZE, width, SIZE - 2 * MARGIN)
    mask = ds.glyph_mask(word, path, size, (MARGIN - left, MARGIN - top), SIZE)
    crop = mask.crop(mask.getbbox())
    height = 2 * round(crop.height * width / (2 * crop.width))
    # A positive interpolation kernel keeps faint edge pixels on both sides.
    glyph = crop.resize((width, height), Image.Resampling.BILINEAR)
    if glyph.getbbox() != (0, 0, width, height):
        raise ValueError(f"Resizing moved the glyph center for {word} in {path.name}.")
    return size, glyph


def _centers(rng, width, glyphs, blocked):
    half = max(g.height for _, g in glyphs.values()) // 2
    rec = glyphs["B"][1].height // 2
    neutral = glyphs["N"][1].height // 2

    def sample(radius):
        return int(rng.integers(MARGIN + radius, SIZE - MARGIN - radius + 1))

    for _ in range(1000):
        center = sample(width // 2), sample(half)
        shifted = sample(width // 2), sample(neutral)
        y, sy = center[1], shifted[1]
        # Pixel boxes are half-open. Require disjoint merged-token rows too.
        separate = ((y + rec - 1) // ds.TOKEN_PX < (sy - neutral) // ds.TOKEN_PX or
                    (sy + neutral - 1) // ds.TOKEN_PX < (y - rec) // ds.TOKEN_PX)
        if separate and center not in blocked and shifted not in blocked:
            blocked.update((center, shifted))
            return center, shifted
    raise RuntimeError("Cannot place non-overlapping neutral donor inside the safe margins.")


def _render_group(output, directory, index, assignment, blocked, *, seed=SEED,
                  prefix="confirm", palette=None, min_iou=0.):
    rng = np.random.default_rng([seed, index, 35])
    gid = f"{prefix}-{index:04d}"
    palette = ds.INKS if palette is None else palette
    background = str(rng.choice(ds.BACKGROUNDS))
    for _ in range(100):
        width = 2 * round(SIZE * rng.uniform(*ds.WIDTH_RANGE) / 2)
        glyphs = {key: _glyph(assignment[key], directory / assignment["font"], width)
                  for key in "ABCN"}
        center, shifted = _centers(rng, width, glyphs, blocked)
        if not min_iou:
            break
        occupied = []
        for key in "BN":
            glyph = glyphs[key][1]
            mask = Image.new("L", (SIZE, SIZE))
            mask.paste(glyph, (center[0] - width // 2, center[1] - glyph.height // 2))
            occupied.append(coverage_weights(mask, SIZE) > 0)
        rec, neutral = occupied
        if (rec & neutral).sum() >= min_iou * (rec | neutral).sum():
            break
        blocked.difference_update((center, shifted))
    else:
        raise RuntimeError(f"Cannot achieve aligned token IoU of {min_iou} in {gid}.")
    variants, cells = {}, {}
    for role, key in VARIANTS.items():
        cx, cy = shifted if role == SHIFTED else center
        size, glyph = glyphs[key]
        mask = Image.new("L", (SIZE, SIZE))
        mask.paste(glyph, (cx - width // 2, cy - glyph.height // 2))
        ink = "black" if role == "black_word" else assignment["A"]
        color = ds.BLACK if ink == "black" else palette[ink]
        img_path = f"images/{gid}_{role}.png"
        mask_path = f"masks/{gid}_{role}.png"
        ds.render(mask, color, background, SIZE).save(output / img_path)
        # Preserve antialiasing in RGB. A stored mask marks every covered pixel.
        binary = mask.point([0] + [255] * 255)
        binary.save(output / mask_path)
        cells[role] = coverage_weights(binary, SIZE) > 0
        variants[role] = dict(word=assignment[key], ink=ink, ink_hex=color, font_size=size,
                              cx=cx, cy=cy, ink_bbox=list(binary.getbbox()),
                              image=img_path, image_sha256=file_hash(output / img_path),
                              mask=mask_path, mask_sha256=file_hash(output / mask_path))

    def iou(role):
        return float((cells[REC] & cells[role]).sum() / (cells[REC] | cells[role]).sum())

    return dict(group_id=gid, **assignment, background=background, target_width=width,
                cx=center[0], cy=center[1], variants=variants,
                glyph_token_iou_aligned=iou(ALIGNED), glyph_token_iou_shifted=iou(SHIFTED))


def _contact_sheet(output, groups, directory):
    thumb, gap = 168, 6
    sheet = Image.new("RGB", ((thumb + gap) * 6 + gap, 36 + (thumb + gap) * len(groups)), "#e2e9ee")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(directory / ds.TRAIN_FONTS[1]), 13)
    labels = ("Conflict B", "Donor C", "Neutral aligned", "Neutral shifted", "Congruent A", "Black B")
    for col, (role, label) in enumerate(zip(VARIANTS, labels)):
        x = gap + col * (thumb + gap)
        draw.text((x + thumb / 2, 18), label, font=font, fill="#182c41", anchor="mm")
        for i, group in enumerate(groups):
            with Image.open(output / group["variants"][role]["image"]) as image:
                sheet.paste(image.resize((thumb, thumb), Image.Resampling.LANCZOS),
                            (x, 36 + i * (thumb + gap)))
    sheet.save(output / "contact_sheet.png")


def _validate_groups(groups):
    if len(groups) < 2 or len({g["group_id"] for g in groups}) != len(groups):
        raise ValueError("Expected distinct confirmation groups.")
    images = set()
    for group in groups:
        if len({group[k] for k in "ABC"}) != 3 or set(group["variants"]) != set(VARIANTS):
            raise ValueError("Expected three distinct colors and six paired images.")
        for role, key in VARIANTS.items():
            v = group["variants"][role]
            ink = "black" if role == "black_word" else group["A"]
            if v["word"] != group[key] or v["ink"] != ink:
                raise ValueError(f"Inconsistent stimulus labels for {role}.")
            if v["image_sha256"] in images:
                raise ValueError("Confirmation images cannot be shared across conditions or groups.")
            images.add(v["image_sha256"])


def load_dataset(data):
    data = Path(data)
    manifest = ds.load_dataset(data, verify_images=False)
    cfg = manifest["config"]
    if (cfg.get("design") != "confirm_fresh" or cfg["seed"] != SEED or cfg["size"] != SIZE
            or len(manifest["groups"]) != cfg["n_groups"]
            or digest(cfg["questions"]) != digest(ds.QUESTIONS)
            or digest(cfg["candidates"]) != digest(ds.CANDIDATES)):
        raise ValueError("Expected the fresh Phase 3.5 dataset.")
    _validate_groups(manifest["groups"])
    for group in manifest["groups"]:
        for variant in group["variants"].values():
            for key in ("image", "mask"):
                path = data / variant[key]
                if not path.is_file() or file_hash(path) != variant[key + "_sha256"]:
                    raise ValueError(f"Missing or corrupt confirmation file {path}")
    return manifest


def generate(output=DATA, max_groups=None):
    """Render a deterministic prefix of the full balanced confirmation design."""
    output = Path(output)
    directory = ds.font_dir()
    count = _limit(max_groups)
    config = dict(design="confirm_fresh", seed=SEED, size=SIZE, n_groups=count,
                  excluded_seed=20261202, excluded_splits=ds.DEFAULT_SPLITS,
                  margin_px=MARGIN, token_px=ds.TOKEN_PX, width_range=ds.WIDTH_RANGE,
                  mask="positive glyph coverage", candidates=ds.CANDIDATES, questions=ds.QUESTIONS,
                  matplotlib_version=matplotlib.__version__, pillow_version=PIL.__version__,
                  font_sha256=ds.font_files(directory), generator_sha256=file_hash(__file__),
                  dataset_source_sha256=file_hash(ds.__file__))
    config = json.loads(json.dumps(config))
    if (output / "manifest.json").exists():
        existing = load_dataset(output)
        if existing["config"] != config:
            raise ValueError("Existing confirmation dataset has a different configuration.")
        return existing
    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "masks").mkdir(exist_ok=True)
    blocked = set(_legacy_centers(directory))
    groups = [_render_group(output, directory, i, assignment, blocked)
              for i, assignment in enumerate(list(_assignments(SEED))[:count])]
    _validate_groups(groups)
    manifest = dict(config=config, groups=groups)
    manifest["dataset_id"] = digest(manifest)
    _contact_sheet(output, groups[:6], directory)
    atomic_json(output / "manifest.json", manifest)
    return manifest


VISUAL = ("vis_v_fixed_w", "vis_w_fixed_v", "q_vis", "vis_ov")
RANDOM = tuple(f"random{i}_8" for i in range(5))
# Question, receiver, donor, non-identity interventions. Self is shared by all
# identical prompt/receiver pairs, including the controls for each head set.
TASKS = {
    "D1": ("ink", REC, DON, VISUAL),
    "D2": ("ink", ALIGNED, DON, VISUAL),
    "D3": ("ink", REC, ALIGNED, (*VISUAL, "zero")),
    "D4/word_read_conflict": ("word", REC, ALIGNED, ("zero", "vis_ov", "vis_v_fixed_w")),
    "D4/word_read_black": ("word", "black_word", None, ("zero",)),
    "D4/ink_congruent": ("ink", "congruent", None, ("zero",)),
    "D4/ink_neutral": ("ink", ALIGNED, None, ("zero",)),
}


def _checkpoint(model):
    from experiments.stroop import attention_hooks as hooks

    return {"qwen2": (hooks.QWEN2_MODEL, hooks.QWEN2_REVISION),
            "qwen25": (hooks.QWEN25_MODEL, hooks.QWEN25_REVISION)}[model]


def _selection(path, model, model_spec=None):
    from experiments.stroop.circuit import read_selection

    selection = read_selection(path, model=model_spec)
    spec = selection["model"]
    if (spec["model"], spec["revision"]) != _checkpoint(model):
        raise ValueError("Selection does not match the requested checkpoint.")
    return selection


def _frozen_heads(backend, model, path):
    from experiments.stroop import circuit

    selection = _selection(path, model, backend.stroop_spec)
    layers, nh = selection["layers"], selection["n_heads"]
    blocks = backend.model.model.language_model.layers
    if (layers != list(circuit.LAYERS) or max(layers) >= len(blocks)
            or any(blocks[layer].self_attn.num_heads != nh for layer in layers)):
        raise ValueError("Frozen layer or head dimensions differ from the decoder.")
    word = selection["word_heads"]["8"]
    controls = selection["random_matched"]["8"]
    if len(controls) != len(RANDOM):
        raise ValueError("Expected five frozen random controls.")
    sets = {"word_8": word, **dict(zip(RANDOM, controls))}
    universe = {(l, h) for l in layers for h in range(nh)}
    counts = Counter(l for l, _ in word)
    for name, heads in sets.items():
        indices = set(map(tuple, heads))
        if (len(heads) != 8 or len(indices) != 8 or not indices <= universe
                or Counter(l for l, _ in heads) != counts):
            raise ValueError(f"Invalid layer-matched head set {name}.")
    sets["complement"] = sorted(universe - set(map(tuple, word)))
    return selection, sets


def conditions():
    """One specification per reported cell, shared between execution and audit."""
    from experiments.stroop.circuit import WINDOWS

    cells = {}
    for task, (question, receiver, donor, modes) in TASKS.items():
        for heads in ("word_8", *RANDOM):
            for mode in ("self", *modes):
                source = None if mode in ("self", "zero") else donor
                cells[f"{task}/{heads}/{mode}"] = dict(
                    task=task, question=question, receiver=receiver, donor=source,
                    heads=heads, mode=mode, scope="last")

    # H1's post-scope cells are also the all-head references for H2.
    for mode in ("v_vis", "k_vis"):
        for alignment, donor in (("aligned", ALIGNED), ("shifted", SHIFTED)):
            edits = [("H1", "all_heads", "post"), ("H1", "all_heads", "last"),
                     ("H2", "word_8", "post"), ("H2", "complement", "post")]
            if donor == ALIGNED:
                edits.extend(("H3", f"{lo}-{hi}", "post") for lo, hi in WINDOWS)
            for task, heads, scope in edits:
                cells[f"{task}/{alignment}/{heads}/{scope}/{mode}"] = dict(
                    task=task, question="ink", receiver=REC, donor=donor,
                    heads=heads, mode=mode, scope=scope)
    return cells


def _plan(cell, layers, sets, donors):
    from experiments.stroop.circuit import plan_edit

    heads = cell["heads"]
    if cell["task"] == "H3":
        lo, hi = map(int, heads.split("-"))
        layers = [layer for layer in layers if lo <= layer <= hi]
    mode = "head_zero" if cell["mode"] == "zero" else cell["mode"]
    return plan_edit(mode, donors.get(cell["donor"]), layers=layers,
                     heads=sets.get(heads), scope=cell["scope"])


def _word_scores(backend, inputs, plans):
    """Score all 24 surface forms at the original prompt boundary, including tails."""
    import torch
    from experiments.stroop.attention_hooks import attention_session, score_stroop_candidates
    from experiments.stroop.circuit import check_self

    def score(plan):
        cm = attention_session(backend, plan, None, interventions=plan) if plan else None
        return score_stroop_candidates(backend, inputs, ds.CANDIDATES["word"], hook_cm=cm)

    def surface_logp(result):
        return torch.tensor(list(result["surface_log_probs"].values()))

    # Check complete singleton surface sequences before merging case variants.
    clean = score({})
    scores = {"self": score(plans["self"])}
    delta = check_self(surface_logp(clean), surface_logp(scores["self"]))
    scores.update({name: score(plan) for name, plan in plans.items() if name != "self"})
    return scores, delta


def _score_fields(score):
    fields = ("candidate_mass", "bare_candidate_mass", "top1_vocab_id", "top1_vocab_prob", "top1_vocab_token")
    return dict(prediction=score["prediction"], log_probs=score["log_probs"],
                **{key: score[key] for key in fields if key in score})


def _run_group(backend, data, group, layers, sets, cells, batch_size):
    from experiments.stroop import circuit as c

    def inputs(role, question="ink"):
        return c.inputs_for(backend, data, group["variants"][role], question=question)

    # Reuse the aligned neutral capture for its donor and receiver roles.
    aligned = c.capture_prompt(backend, inputs(ALIGNED), layers, (), replay=True)
    donors = {role: c.capture_prompt(backend, inputs(role), layers, ())["trace"]
              for role in (DON, SHIFTED)}
    donors[ALIGNED] = aligned["trace"]
    by_prompt = defaultdict(dict)
    for name, cell in cells.items():
        by_prompt[cell["question"], cell["receiver"]][name] = cell

    word_layers = sorted({l for l, _ in sets["word_8"]})
    word_donor = c.capture_prompt(backend, inputs(ALIGNED, "word"), word_layers, ())["trace"]
    effects, checks = {}, {}
    for (question, receiver), subset in by_prompt.items():
        word = question == "word"
        sources = {ALIGNED: word_donor} if word else donors
        plans = {"self": c.plan_edit("self", layers=word_layers if word else layers)}
        for name, cell in subset.items():
            if cell["mode"] != "self":
                plans[name] = _plan(cell, layers, sets, sources)
        if word:
            scores, delta = _word_scores(backend, inputs(receiver, "word"), plans)
        else:
            record = aligned if receiver == ALIGNED else c.capture_prompt(
                backend, inputs(receiver), layers, (), replay=True)
            scores, delta = c.replay(backend, record, plans, batch_size)
        checks[f"{question}/{receiver}"] = delta
        for name, cell in subset.items():
            score = scores["self" if cell["mode"] == "self" else name]
            result = _score_fields(score)
            # Preserve the precise shape-matched reference used by circuit.replay.
            if "baseline" in score:
                result.update(baseline=_score_fields(score["baseline"]),
                              batch_logit_drift=score["batch_logit_drift"])
            effects[name] = result
    return dict(**group, effects=effects, self_abs=checks)


def run(data, output, backend, model, head_selection=None, max_groups=None, batch_size=16):
    """Run a single frozen model under output/<model>/groups, resuming verified shards."""
    from experiments.stroop import circuit as c

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    limit = _limit(max_groups)
    selection, sets = _frozen_heads(backend, model, head_selection or SELECTIONS[model])
    manifest = load_dataset(data)
    groups = manifest["groups"][:limit]
    ids = [g["group_id"] for g in groups]
    if (selection["dataset_id"] == manifest["dataset_id"] or
            set(ids).intersection(selection["groups"])):
        raise ValueError("Confirmation dataset overlaps discovery.")
    forms = [s for word in ds.CANDIDATES["word"] for s in behavior.surface_forms(word)]
    tokens = dict(zip(forms, backend.candidate_ids(forms)))
    cells = conditions()
    config = dict(model=backend.stroop_spec, model_key=model, dataset_id=manifest["dataset_id"],
                  dataset=manifest["config"], selection_sha256=selection["sha256"],
                  discovery_dataset_id=selection["dataset_id"], layers=selection["layers"],
                  head_sets=sets, conditions=cells, groups=ids, template=0, surface_ids=tokens,
                  scoring="sum_answer_tokens_no_eos", batch_size=batch_size, source=c.source_hash())
    root = Path(output) / model
    run_id = initialize_run(root, config)
    print(f"{model} multi-token forms: {[s for s in forms if len(tokens[s]) > 1]}", flush=True)
    for i, group in enumerate(groups, 1):
        folder = root / "groups" / group["group_id"]
        if complete_shard(folder, run_id):
            continue
        row = _run_group(backend, data, group, selection["layers"], sets, cells, batch_size)
        atomic_json(folder / "rows.json", [row])
        finish_shard(folder, run_id, ["rows.json"])
        print(f"{model} {group['group_id']} ({i}/{len(groups)})", flush=True)
    return run_id


def _trial_metrics(row, name, cell):
    """Return paired changes and the numerators for conditional rates."""
    task = cell["task"]
    edited = row["effects"][name]
    base = edited.get("baseline")
    if base is None:
        reference = "D3/word_8/self" if task.startswith("H") else f"{task}/{cell['heads']}/self"
        base = row["effects"][reference]
    a, b, c = (row[key] for key in "ABC")
    target = b if cell["question"] == "word" else a
    before, after = base["prediction"], edited["prediction"]
    correct, now = before == target, after == target
    p, q = base["log_probs"], edited["log_probs"]

    def change(key):
        return q[key] - p[key]

    def margin(scores):
        return scores[target] - max(v for k, v in scores.items() if k != target)

    result = dict(baseline_accuracy=correct, accuracy=now, delta_accuracy=int(now) - int(correct))
    if task in ("D1", "D2"):
        result.update(c_top1=after == c, delta_margin_ca=change(c) - change(a), delta_logp_c=change(c))
    if task in ("D1", "D3"):
        result["baseline_b_errors"] = before == b
    if task == "D1":
        result.update(a_top1=after == a, b_top1=after == b,
                      c_top1_on_b_errors=before == b and after == c,
                      delta_margin_cb=change(c) - change(b))
    elif task == "D2":
        result.update(error_rate=not now, induced_c_error=correct and after == c,
                      induced_any_error=correct and not now)
    elif task == "D3":
        result.update(rescue=before == b and now, lost_rate=correct and not now,
                      delta_margin_iw=change(a) - change(b), delta_margin=margin(q) - margin(p))
    elif task.startswith("D4/"):
        result["delta_margin"] = margin(q) - margin(p)
    else:
        result.update(delta_logp_ink=change(a), delta_logp_word=change(b),
                      delta_margin_iw=change(a) - change(b))
    return result


DENOMINATORS = {"c_top1_on_b_errors": "baseline_b_errors", "rescue": "baseline_b_errors",
                "induced_c_error": "baseline_accuracy", "induced_any_error": "baseline_accuracy"}


def summarize_rows(rows, n_boot=1000, seed=SEED):
    """Bootstrap whole groups with the same draws for every cell and contrast.

    Condition D2 induction on a correct baseline. D1 redirection on errors and
    D3 rescue use only baseline B predictions. Undefined ratios stay null.
    """
    from experiments.stroop.circuit import estimate

    cells = conditions()
    if not rows or len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("Expected a single record per completed scene.")
    if any(set(r["effects"]) != set(cells) for r in rows):
        raise ValueError("Incomplete Phase 3.5 condition grid.")
    samples = {}
    for name, cell in cells.items():
        trials = [_trial_metrics(row, name, cell) for row in rows]
        samples[name] = {k: np.asarray([t[k] for t in trials], dtype=float) for k in trials[0]}

    results = {}
    for name, cell in cells.items():
        data = samples[name]
        stats = {}
        compare = cell["task"].startswith("D") and cell["heads"] == "word_8"
        controls = [samples[name.replace("/word_8/", f"/{key}/")] for key in RANDOM] if compare else []
        paired = {}
        for key, values in data.items():
            if key == "baseline_b_errors":
                stats[key] = int(values.sum())
                continue
            denominator = data.get(DENOMINATORS.get(key))
            stats[key] = estimate(rows, values, n_boot, seed, denominator)
            if compare and key != "baseline_accuracy":
                # Average the five matched draws within each scene, before
                # resampling. They are controls, never independent replicates.
                reference = np.mean([draw[key] for draw in controls], axis=0)
                paired[key] = estimate(rows, values - reference, n_boot, seed, denominator)
        if paired:
            stats["word_minus_random_mean"] = paired
        if cell["task"] == "D2":
            stats["baseline_correct"] = int(data["baseline_accuracy"].sum())
        if cell["task"] == "D3":
            stats.update(flips=int(data["rescue"].sum()), lost=int(data["lost_rate"].sum()))
        results[name] = stats
    return results


def _write_reports(directory, summary, trials):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in (("per_trial.json.gz", trials), ("summary.json", summary)):
        data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if name.endswith(".gz"):
            data = gzip.compress(data, mtime=0)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
            handle.write(data)
        Path(handle.name).replace(directory / name)


def summarize(output=OUTPUT, n_boot=1000, seed=SEED, export=None):
    """Aggregate only verified complete shards, recording coverage per model."""
    from experiments.stroop import circuit as c

    models, trials = {}, {}
    dataset_id = None
    for model in SELECTIONS:
        root = Path(output) / model
        if not (root / "run.json").is_file():
            continue
        record = read_json(root / "run.json")
        cfg = record["spec"]["config"]
        if (record["run_id"] != digest(record["spec"]) or cfg["model_key"] != model
                or cfg["conditions"] != conditions()):
            raise ValueError(f"Inconsistent Phase 3.5 provenance for {model}.")
        rows = c.load_rows(root)
        if not rows:
            continue
        if dataset_id is not None and dataset_id != cfg["dataset_id"]:
            raise ValueError("Models used different confirmation datasets.")
        dataset_id = cfg["dataset_id"]
        trials[model] = dict(run=record, groups=rows)
        models[model] = dict(
            run_id=record["run_id"], selection_sha256=cfg["selection_sha256"],
            n_expected=len(cfg["groups"]), n_groups=len(rows),
            max_self_abs=max(v for row in rows for k, v in row["self_abs"].items() if k.startswith("ink/")),
            max_word_self_logp_abs=max(v for row in rows for k, v in row["self_abs"].items()
                                       if k.startswith("word/")),
            max_batch_logit_drift=max(s.get("batch_logit_drift", 0)
                                      for row in rows for s in row["effects"].values()),
            effects=summarize_rows(rows, n_boot, seed))
    if not models:
        raise ValueError("No completed Phase 3.5 groups.")
    metadata = dict(dataset_id=dataset_id, n_boot=n_boot, seed=seed, bootstrap_unit="group_id",
                    denominator=DENOMINATORS, margin="target_minus_best_rival",
                    margin_iw="ink_minus_printed_color_word")
    summary, audit = dict(metadata, models=models), dict(metadata, models=trials)
    _write_reports(output, summary, audit)
    if export is not None:
        _write_reports(export, summary, audit)
    print(f"Saved summary.json and per_trial.json.gz under {output}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--output", "--data", type=Path, default=DATA)
    gen.add_argument("--max-groups", type=int)
    execute = commands.add_parser("run")
    execute.add_argument("--model", choices=SELECTIONS, required=True)
    execute.add_argument("--data", type=Path, default=DATA)
    execute.add_argument("--output", type=Path, default=OUTPUT)
    execute.add_argument("--head-selection", type=Path)
    execute.add_argument("--max-groups", type=int)
    execute.add_argument("--batch-size", type=int, default=16)
    execute.add_argument("--device", default="cuda")
    execute.add_argument("--dtype", default="bfloat16")
    report = commands.add_parser("summarize")
    report.add_argument("--output", type=Path, default=OUTPUT)
    report.add_argument("--export", type=Path, help="Also archive both audit files here")
    report.add_argument("--n-boot", type=int, default=1000)
    report.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    if args.command == "generate":
        manifest = generate(args.output, args.max_groups)
        print(f"Generated {len(manifest['groups'])} groups, dataset {manifest['dataset_id']}")
    elif args.command == "run":
        from experiments.stroop.attention_hooks import load_stroop_backend

        _limit(args.max_groups)
        # Catch a missing, damaged or wrong-model archive before allocating 7B weights.
        frozen = _selection(args.head_selection or SELECTIONS[args.model], args.model)
        if args.dtype != frozen["model"]["dtype"]:
            parser.error("The requested dtype differs from the frozen model specification.")
        backend = load_stroop_backend(*_checkpoint(args.model), args.device, args.dtype)
        run(args.data, args.output, backend, args.model, args.head_selection,
            args.max_groups, args.batch_size)
    else:
        summarize(args.output, args.n_boot, args.seed, args.export)


if __name__ == "__main__":
    main()
