"""Phase 4.1 targeted Qwen clamping and Idefics3 boundary and generation checks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch

from experiments.stroop import attention_hooks as hooks, circuit as c, counterfactual as cf
from experiments.stroop import dataset, path_closure as path, path_data as data
from experiments.stroop.path_conditions import plan
from experiments.stroop.path_data import DATA, DEV, OOD, SEEDS, limit
from experiments.stroop.phase41_conditions import GATE_PROMPTS, GENERATE, PRIMARY, conditions
from experiments.stroop.phase41_summary import OUTPUT, summarize
from experiments.visual_binding.common import atomic_json, digest, file_hash, read_json

ARCHIVE = Path(__file__).parent / "results/2026-12-20-phase4-path-crossarch"
SELECTION = "idefics3_head_selection_v2.json"
# Canonical JSON digests exclude the sha256 field itself.
FROZEN = {
    "qwen2": ("8185e306fc4fa342076b6519ee93edc31c54ece52147969226cbd97282d72bea",
              "a5c3483273a2940d689a86d96615bdb255ccb415e6096c746e77b80ca6f103a7"),
    "qwen25": ("110df50543281eda832f9e3841125973bdda5e7e3b1e0b37a482524ebdf7e1b2",
               "6ec2a6dccb7f1ed1a3b7f0a27fd9b6813c06b65f3bf63dff5eb920862d2732b1"),
}
DATA_IDS = {DEV: "bee05972dada7a921eebdea31b25de6b76e890f1142aa34e5d77daea15103908",
            OOD: "101071bfde840ddef36122bcf53197b3a2313671b663b6c67d3565e22788347e"}


def _archive(split):
    manifest = read_json(ARCHIVE / f"{split}_manifest.json")
    if (manifest["dataset_id"] != DATA_IDS[split]
            or digest({k: v for k, v in manifest.items() if k != "dataset_id"}) != DATA_IDS[split]):
        raise ValueError(f"Invalid archived {split} digest.")
    return manifest


def _dataset(folder, split, max_groups):
    """Authenticate archived inputs even after scoring-only edits to the generator module."""
    manifest = dataset.load_dataset(folder, verify_images=False)
    if manifest["dataset_id"] == DATA_IDS[split]:
        for group in manifest["groups"]:
            for variant in group["variants"].values():
                for kind in ("image", "mask"):
                    if file_hash(Path(folder) / variant[kind]) != variant[kind + "_sha256"]:
                        raise ValueError(f"Corrupt {split} {kind}.")
        if file_hash(Path(folder) / "contact_sheet.png") != manifest["contact_sheet_sha256"]:
            raise ValueError("Corrupt contact sheet.")
    else:
        # A rebuild records current source and renderer versions. Keep its true ID
        # and require identical scenes, file hashes and prompts for a full run.
        manifest = data.load_dataset(folder, split)
        frozen = _archive(split)
        if limit(max_groups, 48) == 48 and (manifest["groups"] != frozen["groups"] or any(
                manifest["config"][k] != frozen["config"][k] for k in ("questions", "candidates"))):
            raise ValueError(f"Full {split} run requires the frozen Phase 4 scenes.")
    return manifest


def _splits(dev_data, held_data, max_groups):
    limit(max_groups, 48)
    dev, held = _dataset(dev_data, DEV, max_groups), _dataset(held_data, OOD, max_groups)
    data.check_disjoint(dev, held)
    return dev, held


def _selection_paths(model, head_selection, midlayer_selection):
    files = (head_selection or cf.SELECTIONS[model],
             midlayer_selection or ARCHIVE / model / "midlayer_selection.json")
    for filename, expected in zip(files, FROZEN[model], strict=True):
        frozen = read_json(filename)
        if frozen.pop("sha256", None) != expected or digest(frozen) != expected:
            raise ValueError(f"Invalid frozen selection digest for {model} at {filename}.")
    return files


def _config(backend, model, manifest, groups, batch_size):
    spec = backend.stroop_spec
    if (spec["model"], spec["revision"]) != path._checkpoint(model):
        raise ValueError("Backend and requested checkpoint differ.")
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    forms, seqs = hooks.surface_sequences(backend, manifest["config"]["candidates"]["word"])
    config = dict(model=spec, model_key=model, dataset_id=manifest["dataset_id"], dataset=manifest["config"],
                  groups=[g["group_id"] for g in groups], batch_size=batch_size, source=c.source_hash(),
                  scoring="sum_answer_tokens_no_eos", surface_ids=dict(zip(forms, seqs, strict=True)),
                  n_distinct_sequences=len(set(map(tuple, seqs))),
                  self_metric="candidate_log_probs" if spec["dtype"] == "bfloat16" else "full_logits")
    if model == "idefics3":
        config.update(include_leading_space=True, generation=dict(
            max_new_tokens=6, do_sample=False, use_cache=False, scope="last_prompt_token",
            parse="first_candidate_word_boundary"))
    return config


def parse_prediction(text, candidates):
    match = re.search(r"\b(?:" + "|".join(map(re.escape, candidates)) + r")\b", text, re.IGNORECASE)
    return match.group().lower() if match else None


def _generate(backend, inputs, candidates, score, target, *, edits=None, baseline=None, word=None):
    cm = hooks.attention_session(backend, edits, None, interventions=edits) if edits else None
    result = hooks.greedy_generate_stroop(backend, inputs, max_new_tokens=6, hook_cm=cm)
    pred = parse_prediction(result["generated_text"], candidates)
    correct = pred == target
    result.update(parsed_prediction=pred, matches_forced_choice=pred == score["prediction"],
                  forced_prediction=score["prediction"], forced_correct=score["prediction"] == target,
                  target=target, correct=correct, rescue=None)
    if baseline is not None:
        result.update(baseline_correct=baseline["correct"], baseline_prediction=baseline["parsed_prediction"],
                      rescue=baseline["parsed_prediction"] == word and correct)
    return result


def behavior_gate(backend, root, folder, manifest, groups):
    """Apply the Phase 4 neutral and pooled reading gate using the fixed answer boundary."""
    split = manifest["config"]["design"]
    setting = "split" if backend.image_splitting else "single"
    directory = root / "behavior" / f"{split}_{setting}"
    config = _config(backend, "idefics3", manifest, groups, 1)

    def trial(group):
        observations = {}
        for template, role in GATE_PROMPTS:
            inputs = path._inputs(backend, folder, group, role, template)
            word = template == "word"
            candidates = config["dataset"]["candidates"]["word" if word else "ink"]
            score = hooks.score_stroop_candidates(backend, inputs, candidates)
            target = group["B" if word else "A"]
            observations[f"{template}/{role}"] = dict(
                **score, target=target, correct=score["prediction"] == target,
                free_gen=_generate(backend, inputs, candidates, score, target))
        return dict(observations=observations)

    run_id = path._shards(directory, config, groups, trial)
    observations = {row["group_id"]: row["observations"] for row in path._rows(directory)}
    by_prompt = {}
    for template, role in GATE_PROMPTS:
        name = f"{template}/{role}"
        obs = [results[name] for results in observations.values()]
        by_prompt[name] = dict(
            accuracy=float(np.mean([s["correct"] for s in obs])),
            greedy_accuracy=float(np.mean([s["free_gen"]["correct"] for s in obs])),
            agreement=float(np.mean([s["free_gen"]["matches_forced_choice"] for s in obs])),
            candidate_mass=float(np.mean([s["candidate_mass"] for s in obs])),
            bare_candidate_mass=float(np.mean([s["bare_candidate_mass"] for s in obs])))
    neutral = by_prompt["T0/" + cf.ALIGNED]["accuracy"]
    reading = (by_prompt["word/" + cf.REC]["accuracy"] + by_prompt["word/black_word"]["accuracy"]) / 2
    gate = dict(split=split, run_id=run_id, directory=directory.name, n_groups=len(groups),
                image_splitting=backend.image_splitting, prompts=by_prompt, neutral_accuracy=neutral,
                word_read_accuracy=reading, passed=min(neutral, reading) >= .9)
    atomic_json(directory / "gate.json", gate)
    return gate, observations


def nominate_idefics3(rows, layers=path.IDEFICS_LAYERS, seed=SEEDS[DEV]):
    """Rank all T0 conflicts. Error-only and U_hard rankings are diagnostics only."""
    n = len(rows)
    if (n < 2 or len({r["group_id"] for r in rows}) != n
            or any(r["split"] != DEV for r in rows)):
        raise ValueError("Expected distinct dev_path conflict scenes.")
    tables = {t: np.asarray([r[t]["dla"] for r in rows], dtype=float) for t in PRIMARY}
    t0, hard = tables["T0"], tables["U_hard"]
    if (t0.ndim != 4 or t0.shape[1:3] != (3, len(layers)) or hard.shape != t0.shape
            or not np.isfinite(t0).all() or not np.isfinite(hard).all()):
        raise ValueError("Invalid dev DLA table.")
    nh = t0.shape[-1]

    def rank(total):
        return np.argsort(-total.mean(axis=0).ravel(), kind="stable").tolist()

    total = t0[:, 2]
    order = rank(total)
    top = set(order[:8])
    sets = {}
    path._nominate(sets, "word", [[layers[i // nh], i % nh] for i in order],
                   c.BUDGETS, nh, np.random.default_rng(seed))

    def overlap(scores):
        return len(top.intersection(rank(scores)[:8])) if len(scores) else None

    rng = np.random.default_rng(seed)
    draws = np.array([overlap(total[idx]) for idx in rng.integers(n, size=(200, n))])
    loo = [overlap(np.delete(total, i, axis=0)) for i in range(n)]
    stability = dict(bootstrap_draws=len(draws), overlap_unit="shared heads out of eight",
                     bootstrap_top8_mean_jaccard=float(np.mean(draws / (16 - draws))),
                     bootstrap_top8_mean_overlap=float(draws.mean()), loo_top8_mean_overlap=float(np.mean(loo)),
                     overlap_with_U_hard_all=overlap(hard[:, 2]))
    for template in PRIMARY:
        errors = np.array([r[template]["error"] for r in rows], dtype=bool)
        stability["n_" + template + "_errors"] = int(errors.sum())
        stability["overlap_with_" + template + "_errors"] = overlap(tables[template][errors, 2])
    return dict(split=DEV, seed=seed, layers=list(layers), n_heads=nh, n_conflict=n,
                dla_population="all_dev_conflicts_T0", error_definition="prediction differs from ink",
                dla=dict(zip(("vis_ov", "text_ov", "total"), t0.mean(axis=0).tolist())),
                head_sets=sets, **stability)


def _discover(backend, root, folder, dev, groups, batch_size):
    if dev["config"]["design"] != DEV:
        raise ValueError("Head discovery requires dev_path.")
    layers = path.IDEFICS_LAYERS
    config = _config(backend, "idefics3", dev, groups, batch_size)
    config.update(layers=list(layers), n_heads=path._width(backend, layers), templates=list(PRIMARY))

    def trial(group):
        row = dict(split=group["split"], A=group["A"], B=group["B"])
        for template in PRIMARY:
            inputs = path._inputs(backend, folder, group, cf.REC, template)
            rec = c.capture_prompt(backend, inputs, layers, (), candidates=data.COLORS[DEV])
            dla = c.direct_attribution(backend, rec, layers, group["B"], group["A"])
            row[template] = dict(dla=dla.tolist(), score=rec["score"],
                                 error=rec["score"]["prediction"] != group["A"])
        return row

    run_id = path._shards(root / "discovery", config, groups, trial)
    selection = nominate_idefics3(path._rows(root / "discovery"))
    selection.update(run_id=run_id, dataset_id=dev["dataset_id"], model_key="idefics3",
                     model=backend.stroop_spec, groups=config["groups"])
    return path._freeze(root / SELECTION, selection)


def _run_template(backend, folder, group, template, cells, layers, sets, batch_size, row):
    """Run each receiver once per batch geometry and reuse its exact donors for generation."""
    by_receiver = defaultdict(dict)
    for name, cell in cells.items():
        by_receiver[cell["receiver"]][name] = cell
    sources = {edit["donor"] for cell in cells.values() for edit in cell["edits"]}
    candidates = data.COLORS[OOD] + (data.NEUTRALS[OOD] if template == "word" else ())
    inputs, records, donors = {}, {}, {}
    baselines = row["baselines"][template] = {}
    for role in dict.fromkeys([*by_receiver, cf.ALIGNED, cf.DON]):
        if role in by_receiver or role in sources:
            inputs[role] = path._inputs(backend, folder, group, role, template)
            rec = c.capture_prompt(backend, inputs[role], layers, (), replay=role in by_receiver,
                                   candidates=candidates)
            records[role], donors[role] = rec, rec["trace"]
            baselines[role] = cf._score_fields(rec["score"])
    if "T1" in sources:
        x = path._inputs(backend, folder, group, cf.REC, "T1")
        t1 = c.capture_prompt(backend, x, layers, (), candidates=candidates, capture_post=True)
        donors["T1"] = t1["trace"]
        row["baselines"]["T1"] = {cf.REC: cf._score_fields(t1["score"])}
    if "clamp" in sources:
        donors["clamp"] = donors[cf.REC]  # plan() binds reference_row=0 in every paired batch.
    for receiver, subset in by_receiver.items():
        rec = records[receiver]
        observer = path.WordReadout(backend, rec, group, sets["word_8"]) if "clamp" in sources else None
        plans = {name: plan(cell, sets, donors) for name, cell in subset.items()}
        plans["self"] = c.plan_edit("self", layers=layers)
        scores, delta = c.replay(backend, rec, plans, batch_size, observer=observer, paired=True)
        row["self_abs"][f"{template}/{receiver}"] = delta
        for name in subset:
            score = scores[name]
            effect = dict(**cf._score_fields(score), baseline=cf._score_fields(score["baseline"]),
                          batch_logit_drift=score["batch_logit_drift"], batch_label_drift=score["batch_label_drift"])
            if observer:
                effect.update({key: score[key] for key in observer.metrics})
            row["effects"][name] = effect
            if name in GENERATE:
                row["free_gen"][name] = _generate(
                    backend, inputs[receiver], candidates, score, group["A"], edits=plans[name],
                    baseline=row["free_gen"][f"{template}/{receiver}"], word=group["B"])


def _held_out(folder, output, backend, model, held, sets, selections, max_groups, batch_size,
              gates=None, observations=None):
    groups = held["groups"][:limit(max_groups, 48)]
    layers = path.IDEFICS_LAYERS if model == "idefics3" else c.LAYERS
    cells = conditions(model)
    config = _config(backend, model, held, groups, batch_size)
    config.update(head_sets=sets, layers=list(layers), conditions=cells, selections=selections,
                  max_groups=max_groups, behavior_gates=gates, post_alignment="right_aligned_shared_suffix")
    templates = defaultdict(dict)
    for name, cell in cells.items():
        templates[cell["template"]][name] = cell

    def trial(group):
        row = dict(group, baselines={}, effects={}, self_abs={})
        if observations is not None:
            row["free_gen"] = {name: score["free_gen"] for name, score in observations[group["group_id"]].items()}
        for template, subset in templates.items():
            _run_template(backend, folder, group, template, subset, layers, sets, batch_size, row)
        row["max_self_abs"] = max(row["self_abs"].values())
        row["donor_C_error"] = {t: b[cf.DON]["prediction"] == group["C"]
                                for t, b in row["baselines"].items() if cf.DON in b}
        return row

    return path._shards(Path(output) / model, config, groups, trial)


@torch.inference_mode()
def run_qwen_clamp(data, output, backend, model, *, dev_data=DATA[DEV], head_selection=None,
                   midlayer_selection=None, max_groups=None, batch_size=16):
    head, middle = _selection_paths(model, head_selection, midlayer_selection)
    dev, held = _splits(dev_data, data, max_groups)
    frozen, sets = cf._frozen_heads(backend, model, head)
    sets.pop("complement")
    if (frozen["dataset_id"] == held["dataset_id"] or
            not set(frozen["groups"]).isdisjoint(g["group_id"] for g in held["groups"])):
        raise ValueError("Phase 3 discovery overlaps held-out data.")
    # The pinned upstream ranking was computed on the complete archived dev split,
    # including when a smoke run uses only a prefix of locally rendered scenes.
    source = _archive(DEV) if read_json(middle)["dataset_id"] == DATA_IDS[DEV] else dev
    mid = path._read_frozen(middle, backend, model, source, held, max_groups)
    sets.update(mid["head_sets"])
    return _held_out(data, output, backend, model, held, sets, dict(phase3=frozen, midlayer=mid),
                     max_groups, batch_size)


@torch.inference_mode()
def run_idefics3_v2(data, output, backend, *, dev_data=DATA[DEV], max_groups=None, batch_size=16,
                    image_splitting=False):
    dev, held = _splits(dev_data, data, max_groups)
    root = Path(output) / "idefics3"
    dev_groups = dev["groups"][:limit(max_groups, 30)]
    test_groups = held["groups"][:limit(max_groups, 48)]
    gates = []
    for setting in ([True] if image_splitting else [False, True]):
        if backend.image_splitting != setting:
            backend.set_image_splitting(setting)
        gate, _ = behavior_gate(backend, root, dev_data, dev, dev_groups)
        gates.append(gate)
        atomic_json(root / "behavior_gate.json", gates)
        if gate["passed"]:
            break
    else:
        raise ValueError("Idefics3 dev behavior gate below 90%. No head nomination.")
    _discover(backend, root, dev_data, dev, dev_groups, batch_size)
    selection = path._read_frozen(root / SELECTION, backend, "idefics3", dev, held, max_groups)
    gate, observations = behavior_gate(backend, root, data, held, test_groups)
    gates.append(gate)
    atomic_json(root / "behavior_gate.json", gates)
    if not gate["passed"]:
        raise ValueError("Idefics3 held-out behavior gate below 90%. No causal evaluation.")
    return _held_out(data, output, backend, "idefics3", held, selection["head_sets"],
                     dict(idefics3=selection), max_groups, batch_size, gates, observations)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run-qwen-clamp", "run-idefics3-v2"):
        cmd = sub.add_parser(name)
        if name == "run-qwen-clamp":
            cmd.add_argument("--model", choices=FROZEN, required=True)
            cmd.add_argument("--head-selection", type=Path)
            cmd.add_argument("--midlayer-selection", type=Path)
        else:
            cmd.set_defaults(model="idefics3")
            cmd.add_argument("--image-splitting", action="store_true")
        cmd.add_argument("--dev-data", type=Path, default=DATA[DEV])
        cmd.add_argument("--data", type=Path, default=DATA[OOD])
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
    if args.command == "summarize":
        return summarize(args.output, args.n_boot, args.seed, args.export)
    limit(args.max_groups, 48)
    common = dict(dev_data=args.dev_data, max_groups=args.max_groups, batch_size=args.batch_size)
    if args.model == "idefics3":
        backend = hooks.load_stroop_backend(*path._checkpoint(args.model), args.device, args.dtype,
                                            image_splitting=args.image_splitting)
        return run_idefics3_v2(args.data, args.output, backend, image_splitting=args.image_splitting, **common)
    head, mid = _selection_paths(args.model, args.head_selection, args.midlayer_selection)
    if cf._selection(head, args.model)["model"]["dtype"] != args.dtype:
        parser.error("The frozen model and requested dtype differ.")
    backend = hooks.load_stroop_backend(*path._checkpoint(args.model), args.device, args.dtype)
    return run_qwen_clamp(args.data, args.output, backend, args.model, head_selection=head,
                          midlayer_selection=mid, **common)


if __name__ == "__main__":
    main()
