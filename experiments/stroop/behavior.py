"""Score Q2 Stroop prompts and summarize phase 0 behavior."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.stroop.dataset import DEFAULT_SPLITS, VARIANTS, load_dataset
from experiments.visual_binding.common import (
    atomic_json, complete_shard, digest, file_hash, finish_shard, initialize_run, read_json,
)

CASE_FORMS = ("lower", "capitalized")


def surface_forms(candidate, *, leading_space=False) -> list[str]:
    forms = [candidate, candidate.capitalize()]
    return forms + [" " + form for form in forms] if leading_space else forms


def merge_surface_scores(candidates, surfaces, surface_log_probs, *, seqs=None):
    """Keep all surface labels for inspection, counting each encoding once per word."""
    scores = dict(zip(surfaces, map(float, surface_log_probs), strict=True))
    groups = {c.lower(): {} for c in candidates}
    keys = surfaces if seqs is None else map(tuple, seqs)
    for form, key in zip(surfaces, keys, strict=True):
        groups[form.strip().lower()][key] = scores[form]
    merged = {c: float(np.logaddexp.reduce(list(groups[c.lower()].values()))) for c in candidates}
    return scores, merged


def surface_mass(scores, seqs):
    """Sum distinct answer sequences across the whole candidate vocabulary."""
    unique = dict(zip(map(tuple, seqs), scores, strict=True))
    return float(np.exp(min(float(np.logaddexp.reduce(list(unique.values()))), 0.)))


def plan_rows(group, config, templates=(0, 1)) -> list[dict]:
    metadata = {key: group[key] for key in ("group_id", "split", "word", "word_type", "text", "font")}
    rows = []
    for variant in group["variants"]:
        stimulus = {key: variant[key] for key in ("variant", "ink", "condition")}
        for question in ("ink", "word"):
            answer = variant[f"{question}_answer"]
            if answer is None:
                continue
            for template in templates:
                rows.append({**metadata, **stimulus, "question": question, "template": template,
                             "prompt": config["questions"][question][template], "answer": answer,
                             "candidates": list(config["candidates"][question])})
    return rows


def score_dataset(data, output, backend, model_spec, splits=DEFAULT_SPLITS,
                  templates=(0, 1), max_groups=None) -> str:
    data, output = Path(data), Path(output)
    manifest = load_dataset(data)
    splits, templates = list(splits), list(templates)
    unknown = set(splits) - set(manifest["config"]["splits"])
    if unknown:
        raise ValueError(f"Splits absent from dataset: {', '.join(sorted(unknown))}")
    groups = [group for group in manifest["groups"] if group["split"] in splits]
    if not groups:
        raise ValueError("No groups for the selected splits.")
    source = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    config = {"dataset_id": manifest["dataset_id"], "splits": splits, "templates": templates,
              "model": model_spec, "scoring": "sum_answer_tokens_no_eos",
              "case_forms": list(CASE_FORMS),
              "stroop_source_sha256": digest(source)}
    run_id = initialize_run(output, config)

    done = 0
    for group in groups:
        if max_groups is not None and done >= max_groups:
            break
        folder = output / "groups" / group["group_id"]
        if complete_shard(folder, run_id):
            continue
        by_variant = defaultdict(list)
        for row in plan_rows(group, manifest["config"], templates):
            by_variant[row["variant"]].append(row)
        rows = []
        for variant in group["variants"]:
            prompts = by_variant[variant["variant"]]
            if not prompts:
                continue
            with Image.open(data / variant["image"]) as source_image, source_image.convert("RGB") as image:
                for row in prompts:
                    candidates = row["candidates"]
                    inputs = backend.prepare(image, [row["prompt"]])
                    surfaces = [form for candidate in candidates for form in surface_forms(candidate)]
                    scored = backend.score(inputs, surfaces)
                    surface_log_probs, log_probs = merge_surface_scores(
                        candidates, surfaces, scored["log_probs"], seqs=scored["token_ids"])
                    candidate_mass = surface_mass(scored["log_probs"], scored["token_ids"])
                    prediction = max(candidates, key=log_probs.get)
                    rows.append({**row, "log_probs": log_probs, "surface_log_probs": surface_log_probs,
                                 "candidate_mass": candidate_mass,
                                 "n_tokens": {form: len(ids) for form, ids in zip(surfaces, scored["token_ids"])},
                                 "prediction": prediction, "correct": prediction == row["answer"]})
        atomic_json(folder / "rows.json", rows)
        finish_shard(folder, run_id, ["rows.json"])
        done += 1
        if done % 10 == 0:
            print(f"{done}/{len(groups)} groups", flush=True)
    return run_id


def load_rows(output) -> list[dict]:
    output = Path(output)
    run_id = read_json(output / "run.json")["run_id"]
    rows = []
    incomplete = 0
    for folder in (output / "groups").iterdir() if (output / "groups").is_dir() else ():
        if folder.is_dir():
            if complete_shard(folder, run_id):
                rows.extend(read_json(folder / "rows.json"))
            else:
                incomplete += 1
    if incomplete:
        print(f"Warning: ignored {incomplete} incomplete group shard(s).")
    variant_order = {name: index for index, name in enumerate(VARIANTS)}
    return sorted(rows, key=lambda row: (row["group_id"], variant_order[row["variant"]],
                                         row["question"], row["template"]))


def _answer_logp(row):
    return float(row["log_probs"][row["answer"]])


def _normalized_logp(row, candidate):
    values = list(row["log_probs"].values())
    return float(row["log_probs"][candidate] - np.logaddexp.reduce(values))


def _normalized_answer_logp(row):
    return _normalized_logp(row, row["answer"])


def _accuracy(rows):
    return sum(bool(row["correct"]) for row in rows) / len(rows)


def _interval(samples):
    return [float(value) for value in np.percentile(samples, [2.5, 97.5])] if len(samples) else [None, None]


def _matched_interference(color_groups, neutral_groups):
    neutral_cells = defaultdict(list)
    for group in neutral_groups:
        for cell, logp in group:
            neutral_cells[cell].append(logp)
    references = {cell: sum(values) / len(values) for cell, values in neutral_cells.items()}
    group_values = []
    missing = 0
    for group in color_groups:
        differences = [logp - references[cell] for cell, logp in group if cell in references]
        missing += len(group) - len(differences)
        if differences:
            group_values.append(sum(differences) / len(differences))
    estimate = sum(group_values) / len(group_values) if group_values else None
    return estimate, missing


def _interference(color_rows, neutral_rows, n_boot, seed, logp_fn=_answer_logp):
    groups = []
    for rows in (color_rows, neutral_rows):
        by_group = defaultdict(list)
        for row in rows:
            cell = (row["font"], row["ink"], row["template"])
            by_group[row["group_id"]].append((cell, logp_fn(row)))
        groups.append(list(by_group.values()))
    color, neutral = groups
    estimate, missing = _matched_interference(color, neutral)
    samples = []
    if estimate is not None:
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            sampled_color = [color[i] for i in rng.integers(len(color), size=len(color))]
            sampled_neutral = [neutral[i] for i in rng.integers(len(neutral), size=len(neutral))]
            value, _ = _matched_interference(sampled_color, sampled_neutral)
            if value is not None:
                samples.append(value)
    return {"estimate": estimate, "ci95": _interval(samples), "n_color_groups": len(color),
            "n_neutral_groups": len(neutral), "n_rows_without_reference": missing,
            "method": "Independent color and neutral group percentile bootstrap with rematched references"}


def _reverse_effect(rows, n_boot, seed, logp_fn=_answer_logp):
    by_group = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        by_group[row["group_id"]][row["template"]][row["condition"]].append(logp_fn(row))
    group_values = []
    for templates in by_group.values():
        differences = []
        for conditions in templates.values():
            if "incongruent" in conditions and "congruent" in conditions:
                incongruent, congruent = conditions["incongruent"], conditions["congruent"]
                differences.append(sum(incongruent) / len(incongruent) - sum(congruent) / len(congruent))
        if differences:
            group_values.append(sum(differences) / len(differences))
    estimate, samples = None, []
    if group_values:
        estimate = sum(group_values) / len(group_values)
        rng = np.random.default_rng(seed)
        samples = rng.choice(group_values, size=(n_boot, len(group_values)), replace=True).mean(axis=1)
    return {"estimate": estimate, "ci95": _interval(samples), "n_color_groups": len(group_values),
            "method": "Color group percentile bootstrap of within-group template contrasts"}


def summarize(rows, n_boot=1000, seed=20261202) -> dict:
    by_condition, by_ink = defaultdict(list), defaultdict(list)
    for row in rows:
        split, question, condition = (row[key] for key in ("split", "question", "condition"))
        by_condition[split, question, condition].append(row)
        if question == "ink":
            by_ink[split, condition, row["ink"]].append(row)

    accuracy = {"/".join(key): {"n_rows": len(bucket),
                               "n_groups": len({row["group_id"] for row in bucket}),
                               "accuracy": _accuracy(bucket),
                               "mean_logp_correct": sum(map(_answer_logp, bucket)) / len(bucket),
                               "mean_p_correct_normalized": sum(np.exp(_normalized_answer_logp(row))
                                                                 for row in bucket) / len(bucket),
                               "mean_candidate_mass": (sum(row["candidate_mass"] for row in bucket) / len(bucket)
                                                       if all("candidate_mass" in row for row in bucket) else None)}
                for key, bucket in by_condition.items()}
    per_ink = {"/".join(key): _accuracy(bucket) for key, bucket in by_ink.items()}
    stroop_errors, interference, interference_raw, reverse_effect, reverse_effect_raw = {}, {}, {}, {}, {}
    splits = {split for split, _, _ in by_condition}
    for split in sorted(splits):
        conflict = by_condition.get((split, "ink", "incongruent"), [])
        if conflict:
            errors = [row for row in conflict if not row["correct"]]
            named_word = sum(row["prediction"] == row["word"] for row in conflict)
            margins = [float(row["log_probs"][row["word"]]) - _answer_logp(row) for row in conflict]
            stroop_errors[split] = {"n_rows": len(conflict), "n_errors": len(errors), "n_name_word": named_word,
                                    "fraction_errors_name_word": named_word / len(errors) if errors else None,
                                    "mean_conflict_margin": sum(margins) / len(margins)}
        neutral = by_condition.get((split, "ink", "neutral"), [])
        effect = _interference(conflict, neutral, n_boot, seed, _normalized_answer_logp)
        effect["method"] += " using candidate-normalized canonical log-probabilities"
        interference[split] = effect
        raw = _interference(conflict, neutral, n_boot, seed, _answer_logp)
        raw["method"] += " using raw canonical log-probabilities"
        interference_raw[split] = raw
        word_rows = (by_condition.get((split, "word", "incongruent"), [])
                     + by_condition.get((split, "word", "congruent"), []))
        effect = _reverse_effect(word_rows, n_boot, seed, _normalized_answer_logp)
        effect["method"] += " using candidate-normalized canonical log-probabilities"
        reverse_effect[split] = effect
        raw = _reverse_effect(word_rows, n_boot, seed, _answer_logp)
        raw["method"] += " using raw canonical log-probabilities"
        reverse_effect_raw[split] = raw

    gate = None
    if "test_iid" in splits:
        color = accuracy.get("test_iid/ink/letters", {}).get("accuracy")
        reading = accuracy.get("test_iid/word/black", {}).get("accuracy")
        gate = {"single_cue_color": color, "single_cue_reading": reading,
                "passed": all(value is not None and value >= 0.90 for value in (color, reading))}
    return {"accuracy": accuracy, "per_ink": per_ink, "stroop_errors": stroop_errors,
            "interference": interference, "interference_raw": interference_raw,
            "reverse_effect": reverse_effect, "reverse_effect_raw": reverse_effect_raw, "gate": gate,
            "n_boot": n_boot, "seed": seed, "n_rows": len(rows)}


def _score(args):
    from experiments.visual_binding.collect import backend_from_args

    size = load_dataset(args.data, verify_images=False)["config"]["size"]
    backend = backend_from_args(args, size)
    model_spec = {"model": args.model, "revision": args.revision, "dtype": args.dtype,
                  "seed": args.seed, "device": args.device, "layers": args.layers,
                  "candidate_batch": args.candidate_batch,
                  "processor": backend.processor_spec()}
    score_dataset(args.data, args.output, backend, model_spec, args.splits.split(","),
                  tuple(map(int, args.templates.split(","))), args.max_groups)


def _summarize(args):
    result = summarize(load_rows(args.scores), args.n_boot, args.seed)
    atomic_json(args.output or Path(args.scores) / "summary.json", result)
    print(f"Gate: {result['gate']}")
    for split, effect in result["interference"].items():
        print(f"{split} interference: {effect['estimate']} (95% CI {effect['ci95']}); raw: "
              f"{result['interference_raw'][split]['estimate']} (95% CI {result['interference_raw'][split]['ci95']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    score = commands.add_parser("score", help="Score the dataset with the model")
    score.add_argument("--data", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--splits", default=",".join(DEFAULT_SPLITS))
    score.add_argument("--templates", default="0,1")
    score.add_argument("--max-groups", type=int)
    score.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    score.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    score.add_argument("--device", default="cuda")
    score.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    score.add_argument("--layers", type=int, nargs="+")
    score.add_argument("--candidate-batch", type=int, default=8)
    score.add_argument("--seed", type=int, default=20261115)
    score.set_defaults(handler=_score)

    summary = commands.add_parser("summarize", help="Summarize completed score shards")
    summary.add_argument("--scores", required=True)
    summary.add_argument("--output")
    summary.add_argument("--n-boot", type=int, default=1000)
    summary.add_argument("--seed", type=int, default=20261202)
    summary.set_defaults(handler=_summarize)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
