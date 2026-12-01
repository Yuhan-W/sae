"""Evaluate a fixed final-token steering direction on held-out conditions."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .analyze_selection import _fmt, bootstrap_median_ci, margins
from .collect import backend_from_args
from .common import atomic_json, initialize_run, read_json
from .dataset import SHAPES, SIDES
from .model import Patch
from .selection_decompose import _candidate_logp
from .selection_direction_compare import OUTCOMES, _random_units, capture_group, fit_direction
from .selection_pairs import load_pairs
from .selection_pairs_ood import CONDITIONS, DATA_ROOT, ORIGINAL_DATA
from .selection_sweep import capture_sites, locate_word

EDITS = ("baseline", "raw", "const", "const_refit", "random")
N_RANDOM = 5


def capture_condition_group(backend, data, group, layers, *, score_baselines):
    """Capture both sides for every template in the condition's manifest."""
    images = {}
    for role in ("receiver", "donor"):
        with Image.open(data / group[role]["image"]) as source:
            images[role] = source.convert("RGB")
    queries = {(row["role"], row["template"]): row for row in group["queries"]}
    tokenizer = backend.processor.tokenizer
    for template in sorted({template for _, template in queries}):
        states, baseline = {}, {}
        for role, side in zip(("receiver", "donor"), SIDES):
            query = queries[role, template]
            inputs = backend.prepare(images[role], [query["question"]])
            ids = inputs["input_ids"][0]
            positions = {"position": locate_word(tokenizer, ids, side), "final": len(ids) - 1}
            states[role] = capture_sites(backend, inputs, layers, positions)
            if score_baselines:
                scored = backend.score(inputs, list(SHAPES))
                baseline[role] = {"log_probs": scored["log_probs"], "prediction": scored["prediction"],
                                  "correct": scored["prediction"] == query["answer"]}
            if role == "receiver":
                receiver_inputs, receiver_positions = inputs, positions
        yield {"template": template, "R": receiver_inputs, "positions": receiver_positions,
               "states": states, "baseline": baseline}


def _fit(backend, data, manifest, layer, capture):
    edits = []
    site = ("final", layer)
    for group in manifest["groups"]:
        if group["split"] != "dev":
            continue
        for row in capture(backend, data, group, [layer], score_baselines=False):
            donor = row["states"]["donor"][site].cpu().double()
            receiver = row["states"]["receiver"][site].cpu().double()
            edits.append((donor - receiver).numpy())
    if not edits:
        raise ValueError("The dev split contains no rows.")
    direction, _, c, rank = fit_direction(np.concatenate(edits))
    return {"direction": direction.tolist(), "c": c, "rank": rank, "n_rows": len(edits)}


def _score_row(backend, state, candidates, layer, replacement=None):
    base = state["baseline"]["receiver"]
    scored = base
    if replacement is not None:
        scored = backend.score(state["R"], list(SHAPES), patch=Patch(layer, replacement),
                               patch_position=state["positions"]["final"])
    logp = _candidate_logp(candidates, scored["log_probs"])
    base_sel, base_cont = margins(_candidate_logp(candidates, base["log_probs"]))
    m_sel, m_cont = margins(logp)
    prediction = scored["prediction"]
    outcomes = {candidates[label]: label for label in OUTCOMES if label != "other"}
    return {"template": state["template"], "prediction": prediction,
            "outcome": outcomes.get(prediction, "other"),
            "d_sel": m_sel - base_sel, "d_cont": m_cont - base_cont,
            "log_probs": scored["log_probs"]}


def evaluate_group(backend, data, group, layer, original, refit, seed):
    candidates = group["candidates"]
    baselines, rows = {}, []
    site = ("final", layer)
    for state in capture_condition_group(backend, data, group, [layer], score_baselines=True):
        baseline = state["baseline"]
        baselines[str(state["template"])] = baseline
        if not all(result["correct"] for result in baseline.values()):
            continue
        receiver = state["states"]["receiver"][site].float()
        donor = state["states"]["donor"][site].float()
        # As in direction compare, every template uses left receivers and right donors.
        # The fit orients the direction using donor minus receiver, then applies c unchanged.
        const = original["c"] * receiver.new_tensor(original["direction"]).unsqueeze(0)
        const_refit = refit["c"] * receiver.new_tensor(refit["direction"]).unsqueeze(0)
        const_norm = const.norm().item()
        rows.append({"name": "baseline", "edit_norm": 0.0,
                     **_score_row(backend, state, candidates, layer)})
        for name, replacement, edit in (("raw", donor, donor - receiver),
                                        ("const", receiver + const, const),
                                        ("const_refit", receiver + const_refit, const_refit)):
            rows.append({"name": name, "edit_norm": edit.norm().item(),
                         **_score_row(backend, state, candidates, layer, replacement)})
        for draw in range(N_RANDOM):
            rng = np.random.default_rng([seed, draw])
            unit = receiver.new_tensor(_random_units(rng, 1, receiver.shape[1]))
            edit = const_norm * (unit / unit.norm())
            rows.append({"name": "random", "draw": draw, "edit_norm": edit.norm().item(),
                         **_score_row(backend, state, candidates, layer, receiver + edit)})
    return {"group_id": group["group_id"], "split": group["split"], "candidates": candidates,
            "baselines": baselines, "rows": rows}


def verdict(baseline_accuracy, const_flip_rate, fraction_of_raw, random_flip_rate):
    if baseline_accuracy < 0.80:
        return "Model fails task"
    if const_flip_rate is None or const_flip_rate < 0.30:
        return "Does not generalize"
    if (const_flip_rate >= 0.70 and fraction_of_raw is not None and fraction_of_raw >= 0.50
            and random_flip_rate is not None and random_flip_rate <= 0.05):
        return "Generalizes"
    return "Partial"


def _summarize_condition(groups, original, refit, n_boot, seed):
    correct = Counter()
    n_pairs = n_included = 0
    group_values = {name: [] for name in EDITS}
    counts = {name: Counter() for name in EDITS}
    for group in groups:
        for baseline in group["baselines"].values():
            n_pairs += 1
            for role in ("receiver", "donor"):
                correct[role] += baseline[role]["correct"]
            n_included += all(result["correct"] for result in baseline.values())
        shifts = {name: [] for name in EDITS}
        for row in group["rows"]:
            name = row["name"]
            shifts[name].append(row["d_sel"])
            counts[name][row["outcome"]] += 1
        for name, values in shifts.items():
            if values:
                group_values[name].append(float(np.mean(values)))

    edits = {}
    for name, values in group_values.items():
        outcomes = {label: counts[name][label] for label in OUTCOMES}
        total = sum(outcomes.values())
        edits[name] = {"median_d_sel": float(np.median(values)) if values else None,
                       "ci_d_sel": list(bootstrap_median_ci(values, n_boot, seed)),
                       "n_groups": len(values), "n_trials": total, "outcomes": outcomes,
                       "flip_rate": outcomes["transfer"] / total if total else None}

    raw = edits["raw"]["median_d_sel"]
    for edit in edits.values():
        median = edit["median_d_sel"]
        edit["fraction_of_raw"] = median / raw if raw and median is not None else None
    accuracy = sum(correct.values()) / (2 * n_pairs)
    const = edits["const"]
    cosine = float(np.clip(np.dot(original["direction"], refit["direction"]), -1, 1))
    return {"n_groups": len(groups), "n_pairs": n_pairs, "n_included": n_included,
            "baseline_accuracy": accuracy, "baseline_correct": dict(correct),
            "receiver_accuracy": correct["receiver"] / n_pairs, "donor_accuracy": correct["donor"] / n_pairs,
            "direction_cosine": cosine, "edits": edits,
            "verdict": verdict(accuracy, const["flip_rate"],
                               const["fraction_of_raw"] if raw and raw > 0 else None,
                               edits["random"]["flip_rate"])}


def summary_markdown(summary):
    lines = [
        "# Q1 steering-vector generalization", "",
        "Baseline accuracy pools receiver and donor answers. Edits include only pairs with both correct.",
        "Shifts are averaged within each group before taking medians and bootstrapping groups.",
        "Random flip rates pool five fixed directions per included pair. Flips select the receiver's other shape.",
        "A nonpositive raw shift cannot satisfy the shift criterion. A random flip rate above 5% caps the verdict at Partial.",
        "Cosine at least 0.7 supports direction alignment. A successful refit can support a change in direction.",
        "", "| Condition | Baseline accuracy | Included pairs | Direction cosine | Verdict |",
        "|---|---:|---:|---:|---|",
    ]
    for condition, result in summary["conditions"].items():
        lines.append(f"| {condition} | {result['baseline_accuracy']:.1%} | "
                     f"{result['n_included']}/{result['n_pairs']} | {result['direction_cosine']:.3f} | "
                     f"{result['verdict']} |")
    lines.extend(["", "| Condition | Edit | Median selection shift [95% CI] | Fraction of raw | "
                  "Flip rate | " + " | ".join(OUTCOMES) + " |",
                  "|---|---|---:|---:|---:|" + "---:|" * len(OUTCOMES)])
    for condition, result in summary["conditions"].items():
        for name, edit in result["edits"].items():
            shift = _fmt(edit["median_d_sel"], edit["ci_d_sel"])
            fraction, flip_rate = edit["fraction_of_raw"], edit["flip_rate"]
            fraction_text = "n/a" if fraction is None else f"{fraction:.3f}"
            flip_text = "n/a" if flip_rate is None else f"{flip_rate:.1%}"
            counts = " | ".join(str(edit["outcomes"][label]) for label in OUTCOMES)
            lines.append(f"| {condition} | `{name}` | {shift} | {fraction_text} | {flip_text} | {counts} |")
    return "\n".join(lines) + "\n"


def evaluate(original_data, condition_data, output, backend, model_spec, *, layer=21,
             groups_limit=None, seed=20261130, n_boot=1000):
    output, original_data = Path(output), Path(original_data)
    condition_data = {name: Path(path) for name, path in condition_data.items()}
    if layer not in range(len(backend.model.model.language_model.layers)):
        raise ValueError("Expected a valid zero-based language-model block index.")
    if groups_limit is not None and groups_limit < 1:
        raise ValueError("groups_limit must be positive.")
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    original = load_pairs(original_data)
    manifests = {name: load_pairs(path) for name, path in condition_data.items()}
    test_groups = {}
    for name, manifest in manifests.items():
        if manifest["config"].get("condition") != name:
            raise ValueError(f"Dataset at {condition_data[name]} does not match condition {name}.")
        if manifest["config"].get("excluded_dataset_id") != original["dataset_id"]:
            raise ValueError(f"Condition {name} must exclude original dataset {original['dataset_id']}.")
        if manifest["config"]["size"] != original["config"]["size"]:
            raise ValueError(f"Image size for {name} differs from the original dataset.")
        test_groups[name] = [g for g in manifest["groups"] if g["split"] == "test"][:groups_limit]
        if not test_groups[name]:
            raise ValueError(f"Condition {name} has no test groups.")

    config = {"original_dataset_id": original["dataset_id"],
              "conditions": {name: manifest["dataset_id"] for name, manifest in manifests.items()},
              "model": model_spec, "layer": layer, "groups_limit": groups_limit,
              "seed": seed, "n_boot": n_boot, "n_random": N_RANDOM}
    fit_path = output / "fit.json"
    fit = read_json(fit_path) if fit_path.exists() else None
    if fit is not None and fit.get("config") != config:
        raise ValueError("Existing fit has a different configuration.")
    run_id = initialize_run(output, config)
    if fit is None:
        fit = {"config": config, "original": _fit(backend, original_data, original, layer, capture_group),
               "refits": {name: _fit(backend, condition_data[name], manifest, layer, capture_condition_group)
                          for name, manifest in manifests.items()}}
        atomic_json(fit_path, fit)

    summary = {"run_id": run_id, "config": config, "conditions": {}}
    for name, groups in test_groups.items():
        group_results = []
        refit = fit["refits"][name]
        for group in groups:
            target = output / name / "groups" / f"{group['group_id']}.json"
            if target.exists():
                result = read_json(target)
                if result.get("run_id") != run_id:
                    raise ValueError(f"Mismatched group file: {target}")
            else:
                result = evaluate_group(backend, condition_data[name], group, layer, fit["original"], refit, seed)
                result.update(run_id=run_id, condition=name)
                atomic_json(target, result)
            group_results.append(result)
        summary["conditions"][name] = _summarize_condition(group_results, fit["original"], refit, n_boot, seed)
    atomic_json(output / "summary.json", summary)
    (output / "summary.md").write_text(summary_markdown(summary), encoding="ascii", newline="\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-data", type=Path, default=ORIGINAL_DATA)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--output", required=True)
    parser.add_argument("--groups-limit", type=int, help="Limit test groups per condition. Fit on all dev groups.")
    parser.add_argument("--layer", type=int, default=21, help="Zero-based language-model block index")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--candidate-batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    names = [name.strip() for name in args.conditions.split(",")]
    if len(set(names)) != len(names) or any(name not in CONDITIONS for name in names):
        parser.error("--conditions must contain distinct comma-separated names from T,S,TS")
    args.layers = [args.layer]
    size = load_pairs(args.original_data, verify_images=False)["config"]["size"]
    backend = backend_from_args(args, size)
    model_spec = {"name": args.model, "revision": args.revision, "device": args.device,
                  "dtype": args.dtype, "candidate_batch": args.candidate_batch, "seed": args.seed}
    evaluate(args.original_data, {name: DATA_ROOT / f"data_{name}" for name in names},
             args.output, backend, model_spec, layer=args.layer, groups_limit=args.groups_limit,
             seed=args.seed, n_boot=args.bootstrap)
    print(Path(args.output) / "summary.json")


if __name__ == "__main__":
    main()
