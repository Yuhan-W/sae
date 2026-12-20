"""Phase 4 dev nomination, path patching, unseen-domain transfer and third-model replication."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from experiments.stroop import attention_hooks as hooks, behavior, circuit as c, counterfactual as cf
from experiments.stroop.path_conditions import MID, conditions, matched_names, plan
from experiments.stroop.path_data import (
    COLORS, DATA, DEV, NEUTRALS, OOD, QUESTIONS, SEEDS, check_disjoint, generate, limit, load_dataset,
)
from experiments.stroop.path_summary import OUTPUT, summarize, summarize_rows
from experiments.visual_binding.common import (
    atomic_json, complete_shard, digest, finish_shard, initialize_run, read_json,
)

IDEFICS_LAYERS = tuple(range(16, 32))
SELECTION_FILES = {"idefics3": "idefics3_head_selection.json",
                   "qwen2": "midlayer_selection.json", "qwen25": "midlayer_selection.json"}


def _checkpoint(model):
    if model == "idefics3":
        return hooks.IDEFICS3_MODEL, hooks.IDEFICS3_REVISION
    return cf._checkpoint(model)


def _inputs(backend, data, group, role, template):
    with Image.open(Path(data) / group["variants"][role]["image"]) as source:
        with source.convert("RGB") as image:
            return backend.prepare(image, [QUESTIONS[template]])


def _config(backend, model, manifest, groups, batch_size):
    spec = backend.stroop_spec
    if (spec["model"], spec["revision"]) != _checkpoint(model):
        raise ValueError("Backend and requested checkpoint differ.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    forms = [s for word in manifest["config"]["candidates"]["word"] for s in behavior.surface_forms(word)]
    ids = dict(zip(forms, backend.candidate_ids(forms)))
    return dict(model=spec, model_key=model, dataset_id=manifest["dataset_id"], dataset=manifest["config"],
                groups=[g["group_id"] for g in groups], batch_size=batch_size, source=c.source_hash(),
                scoring="sum_answer_tokens_no_eos", surface_ids=ids,
                self_metric="candidate_log_probs" if spec["dtype"] == "bfloat16" else "full_logits")


def _shards(root, config, groups, function):
    """Only a verified marker makes a scene visible to subsequent stages."""
    run_id = initialize_run(root, config)
    run = read_json(root / "run.json")
    if run["run_id"] != run_id or digest(run["spec"]) != run_id:
        raise ValueError("Invalid run digest.")
    for index, group in enumerate(groups, 1):
        gid = group["group_id"]
        folder = root / "groups" / gid
        if complete_shard(folder, run_id):
            continue
        row = function(group)
        atomic_json(folder / "result.json", dict(row, group_id=gid))
        finish_shard(folder, run_id, ["result.json"])
        print(f"{config['model_key']} {root.name} {gid} ({index}/{len(groups)}) "
              f"max_self_abs={row.get('max_self_abs', 'unscored')}", flush=True)
    return run_id


def _rows(root):
    return [read_json(folder / "result.json") for folder in c.completed(root, require_all=True)]


def _freeze(path, selection):
    sealed = dict(selection, sha256=digest(selection))
    if path.exists():
        if digest(read_json(path)) != digest(sealed):
            raise ValueError(f"Refusing to change frozen selection or digest at {path}.")
    else:
        atomic_json(path, sealed)
    return sealed


def _width(backend, layers):
    blocks = hooks.decoder(backend).layers
    if max(layers) >= len(blocks):
        raise ValueError("Missing required decoder layer.")
    widths = {hooks.head_count(blocks[i].self_attn) for i in layers}
    if len(widths) != 1:
        raise ValueError("Unexpected decoder head dimensions.")
    return widths.pop()


def _nominate(sets, prefix, ranking, budgets, nh, rng):
    for n in budgets:
        if len(ranking) < n:
            raise ValueError(f"Cannot select {n} heads from {len(ranking)}.")
        key = f"{prefix}_{n}"
        sets[key] = ranking[:n]
        draws = c.random_matched(sets[key], nh, rng)
        sets.update(zip(matched_names(key), draws, strict=True))


def _validate_sets(sets, keys, layers, nh):
    universe = {(l, h) for l in layers for h in range(nh)}
    for key in keys:
        width = int(key.rsplit("_", 1)[1])
        if key not in sets:
            raise ValueError(f"Missing frozen selection {key}.")
        counts = Counter(layer for layer, _ in sets[key])
        for name in [key, *matched_names(key)]:
            heads = sets.get(name, [])
            indices = set(map(tuple, heads))
            if (len(heads) != width or len(indices) != width or not indices <= universe
                    or Counter(layer for layer, _ in heads) != counts):
                raise ValueError(f"Invalid layer-matched head set {name}.")


def _read_frozen(path, backend, model, dev, held, max_groups=None):
    selection = read_json(path)
    sha = selection.pop("sha256", None)
    if sha != digest(selection):
        raise ValueError("Invalid Phase 4 selection digest.")
    layers = IDEFICS_LAYERS if model == "idefics3" else MID
    width = _width(backend, layers)
    ids = selection["groups"]
    cap = 30 if model == "idefics3" else 24
    available = [g["group_id"] for g in dev["groups"][:cap]]
    count = limit(max_groups, len(available))
    if (selection["split"] != DEV or selection["dataset_id"] != dev["dataset_id"]
            or len(ids) < count or ids != available[:len(ids)]
            or selection["model_key"] != model
            or selection["layers"] != list(layers) or selection["n_heads"] != width
            or digest(selection["model"]) != digest(backend.stroop_spec)
            or not set(ids).isdisjoint(g["group_id"] for g in held["groups"])):
        raise ValueError("Frozen nomination does not match the dev split or model.")
    keys = ["word_4", "word_8", "word_16"] if model == "idefics3" else ["suppress_4", "suppress_8"]
    if model == "qwen2":
        keys += ["t1_suppress_4", "t1_suppress_8"]
    _validate_sets(selection["head_sets"], keys, layers, width)
    return dict(selection, sha256=sha)


def _dev_scan(backend, data, g, templates, nh, batch_size):
    def margin(score):
        return score["log_probs"][g["A"]] - score["log_probs"][g["B"]]

    scans, checks, drift = {}, [], []
    for template in templates:
        def capture(role):
            return c.capture_prompt(backend, _inputs(backend, data, g, role, template),
                                    MID, (), replay=role == cf.REC, capture_mlp=True)

        rec, donor = capture(cf.REC), capture(cf.ALIGNED)["trace"]
        plans = {"self": c.plan_edit("self", layers=MID)}
        for layer in MID:
            for h in range(nh):
                for mode in ("v_vis", "k_vis"):
                    plans[f"{layer}/{h}/{mode}"] = c.plan_edit(mode, donor, heads=[[layer, h]], scope="post")
            plans[f"{layer}/mlp"] = c.plan_edit("mlp_replace", donor, layers=[layer], scope="post")
        scores, delta = c.replay(backend, rec, plans, batch_size, paired=True)
        checks.append(delta)
        scores.pop("self")
        scans[template] = {name: margin(s) - margin(s["baseline"]) for name, s in scores.items()}
        drift.extend(s["batch_label_drift"] for s in scores.values())
    hard = hooks.score_stroop_candidates(backend, _inputs(backend, data, g, cf.REC, "U_hard"), COLORS[DEV])
    return dict(scans=scans, hard=hard, hard_error=hard["prediction"] != g["A"],
                batch_label_changes=sum(drift), max_self_abs=max(checks, default=0.))


@torch.inference_mode()
def discover_midlayer(data, output, backend, model, max_groups=None, batch_size=16):
    manifest = load_dataset(data, DEV)
    if model not in cf.SELECTIONS:
        raise ValueError("Mid-layer discovery requires a Qwen model.")
    groups = manifest["groups"][:limit(max_groups, 30)]
    templates = ["T0", "T1"] if model == "qwen2" else ["T0"]
    root = Path(output) / model
    nh = _width(backend, MID)
    config = _config(backend, model, manifest, groups, batch_size)
    config.update(templates=templates, n_scan=min(24, len(groups)), layers=list(MID), n_heads=nh)
    scan_ids = set(config["groups"][:24])
    run_id = _shards(root / "discovery", config, groups, lambda group: _dev_scan(
        backend, data, group, templates if group["group_id"] in scan_ids else (), nh, batch_size))
    rows = _rows(root / "discovery")
    tables, sets = {}, {}
    rng = np.random.default_rng(SEEDS[DEV])
    for template in templates:
        def mean(key):
            return float(np.mean([r["scans"][template][key] for r in rows[:24]]))

        heads, mlps = [], []
        for layer in MID:
            mlps.append(dict(layer=layer, delta_margin_iw=mean(f"{layer}/mlp")))
            for h in range(nh):
                v, k = [mean(f"{layer}/{h}/{mode}_vis") for mode in ("v", "k")]
                heads.append(dict(layer=layer, head=h, delta_margin_iw_v=v, delta_margin_iw_k=k,
                                  rebound_score=-(v + k) / 2))
        heads.sort(key=lambda row: -row["rebound_score"])
        tables[template] = dict(heads=heads, mlps=mlps)
        _nominate(sets, "suppress" if template == "T0" else "t1_suppress",
                  [[r["layer"], r["head"]] for r in heads], (4, 8), nh, rng)
    errors = sum(r["hard_error"] for r in rows)
    selection = dict(run_id=run_id, split=DEV, dataset_id=manifest["dataset_id"], seed=SEEDS[DEV],
                     model_key=model, model=backend.stroop_spec, n_heads=nh, layers=list(MID),
                     groups=config["groups"][:24], scores=tables, head_sets=sets,
                     max_self_abs=max(r["max_self_abs"] for r in rows),
                     U_hard=dict(n=len(rows), errors=errors, reached_20_errors=errors >= 20))
    print(f"{model} U_hard dev errors {errors}/{len(rows)}", flush=True)
    return _freeze(root / SELECTION_FILES[model], selection)


class WordReadout:
    """Measure live head writes along the clean word-minus-ink RMSNorm derivative.

    The local DLA uses one fixed axis for both rows. Behavioral changes always
    come from the full edited suffix including the actual final normalization.
    """

    metrics = ("delta_word8_dla", "delta_word8_vis_dla", "delta_word8_vis_mass")

    def __init__(self, backend, rec, g, heads):
        contrast = c.rms_contrast(backend, rec, g["B"], g["A"])
        blocks = hooks.decoder(backend).layers
        self.layers = defaultdict(list)
        for layer, head in heads:
            self.layers[layer].append(head)
        self.axes = {}
        for layer, selected in self.layers.items():
            attn = blocks[layer].self_attn
            axis = (attn.o_proj.weight.float().T @ contrast).view(-1, attn.head_dim)
            self.axes[layer] = axis[selected]

    def __call__(self, trace):
        terms = []
        for layer, heads in self.layers.items():
            values, axis = trace[layer], self.axes[layer]
            dla = [(values[key][:, heads] * axis).sum((-1, -2)) for key in ("head_out", "vis_ov")]
            terms.append(torch.stack([*dla, values["vis_mass"][:, heads].sum(1)], 1))
        return torch.stack(terms).sum(0)


def _run_template(backend, data, group, template, cells, layers, sets, batch_size):
    """Share one native capture per image within this template, including the natural C donor."""
    by_receiver = defaultdict(dict)
    for name, cell in cells.items():
        by_receiver[cell["receiver"]][name] = cell
    sources = {edit["donor"] for cell in cells.values() for edit in cell["edits"]}
    candidates = COLORS[OOD] if template != "word" else COLORS[OOD] + NEUTRALS[OOD]
    records, donors, checks, effects = {}, {}, {}, {}
    mlp = any(e["mode"] == "mlp_replace" for cell in cells.values() for e in cell["edits"])

    def capture(role, question, post=False):
        x = _inputs(backend, data, group, role, question)
        return c.capture_prompt(backend, x, layers, (), replay=role in by_receiver and not post,
                                candidates=candidates, capture_post=post, capture_mlp=mlp and role == cf.ALIGNED)

    for role in dict.fromkeys([*by_receiver, cf.ALIGNED, cf.DON]):
        if role in by_receiver or role in sources:
            records[role] = capture(role, template)
            donors[role] = records[role]["trace"]
    if "clamp" in sources:
        donors["clamp"] = donors[cf.REC]
    if "T1" in sources:
        t1 = capture(cf.REC, "T1", post=True)
        donors["T1"] = t1["trace"]
    for receiver, subset in by_receiver.items():
        rec = records[receiver]
        for mediation in (False, True):
            plans = {name: plan(cell, sets, donors) for name, cell in subset.items()
                     if (cell["task"] == "P2") == mediation}
            if not plans:
                continue
            observer = WordReadout(backend, rec, group, sets["word_8"]) if mediation else None
            plans["self"] = c.plan_edit("self", layers=layers)
            scores, delta = c.replay(backend, rec, plans, batch_size, observer=observer, paired=True)
            checks[receiver + ("/path" if mediation else "")] = delta
            for name, score in scores.items():
                if name == "self":
                    continue
                effects[name] = dict(**cf._score_fields(score), baseline=cf._score_fields(score["baseline"]),
                                     batch_logit_drift=score["batch_logit_drift"],
                                     batch_label_drift=score["batch_label_drift"])
                if observer:
                    effects[name].update({k: score[k] for k in observer.metrics})
    baselines = {role: cf._score_fields(r["score"]) for role, r in records.items()}
    return effects, checks, baselines


def _run_group(backend, data, group, cells, layers, sets, batch_size):
    by_template = defaultdict(dict)
    for name, cell in cells.items():
        by_template[cell["template"]][name] = cell
    effects, checks, baselines = {}, {}, {}
    for template, subset in by_template.items():
        results, errors, baselines[template] = _run_template(
            backend, data, group, template, subset, layers, sets, batch_size)
        effects.update(results)
        checks.update({f"{template}/{key}": value for key, value in errors.items()})
    donor_errors = {t: scores[cf.DON]["prediction"] == group["C"] for t, scores in baselines.items()
                    if cf.DON in scores}
    return dict(**group, effects=effects, self_abs=checks, max_self_abs=max(checks.values()),
                baselines=baselines, donor_C_error=donor_errors)


def _held_out(data, output, backend, model, held, sets, selections, max_groups, batch_size, **metadata):
    cells = conditions(model)
    layers = IDEFICS_LAYERS if model == "idefics3" else c.LAYERS
    groups = held["groups"][:limit(max_groups, 48)]
    config = _config(backend, model, held, groups, batch_size)
    config.update(head_sets=sets, layers=list(layers), conditions=cells, selections=selections,
                  post_alignment="right_aligned_shared_suffix", **metadata)
    return _shards(Path(output) / model, config, groups, lambda g: _run_group(
        backend, data, g, cells, layers, sets, batch_size))


@torch.inference_mode()
def run_qwen(data, output, backend, model, *, dev_data=DATA[DEV], head_selection=None,
             midlayer_selection=None, max_groups=None, batch_size=16):
    dev, held = load_dataset(dev_data, DEV), load_dataset(data, OOD)
    check_disjoint(dev, held)
    frozen, _ = cf._frozen_heads(backend, model, head_selection or cf.SELECTIONS[model])
    if (frozen["dataset_id"] == held["dataset_id"] or
            not set(frozen["groups"]).isdisjoint(g["group_id"] for g in held["groups"])):
        raise ValueError("Phase 3 discovery overlaps held-out data.")
    mid = _read_frozen(midlayer_selection or Path(output) / model / SELECTION_FILES[model],
                       backend, model, dev, held, max_groups)
    sets = dict(c.head_sets(frozen, include_ink=False))
    _validate_sets(sets, ("word_8", "word_16"), c.LAYERS, frozen["n_heads"])
    sets.update(mid["head_sets"])
    return _held_out(data, output, backend, model, held, sets, {"phase3": frozen, "midlayer": mid},
                     max_groups, batch_size)


def _behavior_group(backend, data, group, candidates):
    observations = {}
    for template in QUESTIONS:
        roles = (cf.REC, "black_word") if template == "word" else (cf.REC, cf.ALIGNED, "congruent")
        for role in roles:
            word = template == "word"
            x = _inputs(backend, data, group, role, template)
            scored = hooks.score_stroop_candidates(backend, x, candidates["word" if word else "ink"])
            target = group["B" if word else "A"]
            observations[f"{template}/{role}"] = dict(**scored, target=target,
                                                       correct=scored["prediction"] == target)
    return dict(observations=observations)


def behavior_gate(backend, root, data, manifest, groups):
    """Gate on T0 neutral ink and word reading pooled over conflict and black ink."""
    split = manifest["config"]["design"]
    setting = "split" if backend.image_splitting else "single"
    folder = root / "behavior" / f"{split}_{setting}"
    config = _config(backend, "idefics3", manifest, groups, 1)
    run_id = _shards(folder, config, groups, lambda g: _behavior_group(
        backend, data, g, manifest["config"]["candidates"]))
    observations = [r["observations"] for r in _rows(folder)]
    accuracy = {name: sum(r[name]["correct"] for r in observations) / len(groups) for name in observations[0]}
    neutral = accuracy["T0/" + cf.ALIGNED]
    reading = (accuracy["word/" + cf.REC] + accuracy["word/black_word"]) / 2
    gate = dict(split=split, run_id=run_id, image_splitting=backend.image_splitting,
                n_groups=len(groups), neutral_accuracy=neutral, word_read_accuracy=reading,
                n_neutral=len(groups), n_word_read=2 * len(groups), accuracy=accuracy,
                passed=min(neutral, reading) >= .9)
    atomic_json(folder / "gate.json", gate)
    print(f"Idefics3 {split} {setting} neutral={neutral:.3f} reading={reading:.3f}", flush=True)
    return gate


def _idefics_discovery(backend, data, root, dev, groups, batch_size):
    if dev["config"]["design"] != DEV:
        raise ValueError("Idefics3 discovery requires dev_path.")
    layers = IDEFICS_LAYERS
    nh = _width(backend, layers)

    def trial(group):
        rec = c.capture_prompt(backend, _inputs(backend, data, group, cf.REC, "T0"), layers, ())
        dla = c.direct_attribution(backend, rec, layers, group["B"], group["A"])
        return dict(dla=dla.tolist(), score=rec["score"], word_error=rec["score"]["prediction"] == group["B"])

    config = _config(backend, "idefics3", dev, groups, batch_size)
    config.update(layers=list(layers), n_heads=nh)
    run_id = _shards(root / "discovery", config, groups, trial)
    rows = _rows(root / "discovery")
    errors = [r for r in rows if r["word_error"]]
    # A dev set without B predictions still supports a word-minus-ink derivative.
    means = np.mean([r["dla"] for r in (errors or rows)], axis=0)
    if means.shape != (3, len(layers), nh) or not np.isfinite(means).all():
        raise ValueError("Invalid dev DLA table.")
    order = np.argsort(-means[2].ravel(), kind="stable").tolist()
    ranking = [[layers[i // nh], i % nh] for i in order]
    sets = {}
    _nominate(sets, "word", ranking, (4, 8, 16), nh, np.random.default_rng(SEEDS[DEV]))
    frozen = dict(run_id=run_id, split=DEV, dataset_id=dev["dataset_id"], seed=SEEDS[DEV],
                  model_key="idefics3", model=backend.stroop_spec, groups=config["groups"],
                  n_heads=nh, layers=list(layers), n_errors=len(errors),
                  dla_population="word_errors" if errors else "all_dev_conflicts_no_word_errors",
                  dla=dict(zip(("vis_ov", "text_ov", "total"), means.tolist())), head_sets=sets)
    return _freeze(root / SELECTION_FILES["idefics3"], frozen)


@torch.inference_mode()
def run_idefics3(data, output, backend, *, dev_data=DATA[DEV], max_groups=None, batch_size=16,
                 image_splitting=False):
    dev, held = load_dataset(dev_data, DEV), load_dataset(data, OOD)
    check_disjoint(dev, held)
    dev_groups = dev["groups"][:limit(max_groups, 30)]
    test_groups = held["groups"][:limit(max_groups, 48)]
    root = Path(output) / "idefics3"
    if backend.image_splitting != image_splitting:
        backend.set_image_splitting(image_splitting)
    gates = [behavior_gate(backend, root, dev_data, dev, dev_groups)]
    if not gates[-1]["passed"] and not backend.image_splitting:
        backend.set_image_splitting(True)
        gates.append(behavior_gate(backend, root, dev_data, dev, dev_groups))
    atomic_json(root / "behavior_gate.json", gates)
    if not gates[-1]["passed"]:
        raise ValueError("Idefics3 dev behavior gate below 90%. No head nomination or causal evaluation.")
    _idefics_discovery(backend, dev_data, root, dev, dev_groups, batch_size)
    selection = _read_frozen(root / SELECTION_FILES["idefics3"], backend, "idefics3", dev, held, max_groups)
    # Freeze preprocessing and head selection before inspecting any held-out responses.
    gates.append(behavior_gate(backend, root, data, held, test_groups))
    atomic_json(root / "behavior_gate.json", gates)
    if not gates[-1]["passed"]:
        raise ValueError("Idefics3 held-out behavior gate below 90%. No causal evaluation.")
    return _held_out(data, output, backend, "idefics3", held, selection["head_sets"],
                     {"idefics3": selection}, max_groups, batch_size, behavior_gates=gates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--split", choices=DATA, required=True)
    gen.add_argument("--output", "--data", type=Path)
    gen.add_argument("--max-groups", type=int)
    for command in ("discover-midlayer", "run-qwen", "run-idefics3"):
        cmd = sub.add_parser(command)
        if command != "run-idefics3":
            cmd.add_argument("--model", choices=cf.SELECTIONS, required=True)
        else:
            cmd.set_defaults(model="idefics3")
            cmd.add_argument("--image-splitting", action="store_true")
        if command == "run-qwen":
            cmd.add_argument("--head-selection", type=Path)
            cmd.add_argument("--midlayer-selection", type=Path)
        if command != "discover-midlayer":
            cmd.add_argument("--dev-data", type=Path, default=DATA[DEV])
        cmd.add_argument("--data", type=Path, default=DATA[DEV if command == "discover-midlayer" else OOD])
        cmd.add_argument("--output", type=Path, default=OUTPUT)
        cmd.add_argument("--max-groups", type=int)
        cmd.add_argument("--batch-size", type=int, default=16)
        cmd.add_argument("--device", default="cuda")
        cmd.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    report = sub.add_parser("summarize")
    report.add_argument("--output", type=Path, default=OUTPUT)
    report.add_argument("--export", type=Path)
    report.add_argument("--n-boot", type=int, default=1000)
    report.add_argument("--seed", type=int, default=SEEDS[OOD])
    args = parser.parse_args(argv)
    if args.command == "generate":
        result = generate(args.output, args.split, args.max_groups)
        print(f"{args.split} {len(result['groups'])} groups, dataset {result['dataset_id']}")
        return
    if args.command == "summarize":
        summarize(args.output, args.n_boot, args.seed, args.export)
        return
    limit(args.max_groups, 48)
    if args.command == "discover-midlayer":
        load_dataset(args.data, DEV)
    if args.command == "run-qwen":
        selection = cf._selection(args.head_selection or cf.SELECTIONS[args.model], args.model)
        if args.dtype != selection["model"]["dtype"]:
            parser.error("The frozen model and requested dtype differ.")
    extra = {"image_splitting": args.image_splitting} if args.model == "idefics3" else {}
    backend = hooks.load_stroop_backend(*_checkpoint(args.model), args.device, args.dtype, **extra)
    common = dict(max_groups=args.max_groups, batch_size=args.batch_size)
    if args.command == "discover-midlayer":
        discover_midlayer(args.data, args.output, backend, args.model, **common)
    elif args.command == "run-qwen":
        run_qwen(args.data, args.output, backend, args.model, dev_data=args.dev_data,
                 head_selection=args.head_selection, midlayer_selection=args.midlayer_selection, **common)
    else:
        run_idefics3(args.data, args.output, backend, dev_data=args.dev_data, **common, **extra)


if __name__ == "__main__":
    main()
