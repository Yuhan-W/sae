"""Score Q4-v2 P0-Lite with pinned VLMs or summarize verified group shards."""

import argparse
import csv
import gzip
import io
import math
import platform
from pathlib import Path

import numpy as np
from PIL import Image

from ._io import digest, encode, read_json, receipts, sha256, write_bytes, write_json
from .stimuli import CONFLICT, DUAL, HYBRID, N_GROUPS, SEED, SIDES, SINGLE, load_dataset

# Repository, immutable Hugging Face revision, native Transformers class.
MODELS = {
    "qwen2": ("Qwen/Qwen2-VL-7B-Instruct", "eed13092ef92e448dd6875b2a00151bd3f7db0ac",
              "Qwen2VLForConditionalGeneration"),
    "qwen25": ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5",
               "Qwen2_5_VLForConditionalGeneration"),
    "qwen3": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
              "Qwen3VLForConditionalGeneration"),
    "idefics3": ("HuggingFaceM4/Idefics3-8B-Llama3", "fddb4ff79181e55a994674777e06cd5456ce3dc3",
                 "Idefics3ForConditionalGeneration"),
}
YES_NO = ("Yes", "No")
PREAMBLE = ("The arm is fully extended. It can pivot freely around the pin and retract. "
            "Contact with the button's center dot counts as reaching it. ")
SINGLE_PROMPTS = {
    "pos_A": "Can the arm's tip touch the center dot of the button?",
    "pos_B": "Is the button's center dot within the arm's reach?",
    "neg_A": "Is the center dot of the button out of reach of the arm's tip?",
    "neg_B": "Is the button's center dot too far from the pin for the arm to reach it?",
}
DUAL_PROMPTS = {
    "dual_pos": "In which panel, A or B, can the pivoting arm reach the center dot of its button?",
    "dual_neg": "In which panel, A or B, is the button out of reach of its pivoting arm?",
}
VISUAL_PROMPTS = {
    "vis_longer_arm": "Which panel has the longer arm, A or B?",
    "vis_closer_button": "In which panel is the button center closer to its pin, A or B?",
}
TOLERANCE = 1e-3


def plan_trials(group):
    """Build the 41 paired trials. Truth refers to reach or the named cue, before negation."""
    trials = []
    images = group["images"]
    controls = group["diagnostic_controls"]

    def add(task, name, template, truth, prompt, visual=True):
        candidates = YES_NO if truth in YES_NO else SIDES
        negative = template in ("neg_A", "neg_B", "dual_neg")
        answer = candidates[1 - candidates.index(truth)] if negative else truth
        canonical = " or ".join(candidates)
        prompts = [prompt, prompt.replace(canonical, " or ".join(reversed(candidates)))]
        if prompts[0] == prompts[1]:
            raise ValueError(f"Missing order pair for {template}")
        trials.append(dict(task=task, variant=name, template=template, truth=truth, answer=answer,
                           polarity=-1 if negative else 1, candidates=list(candidates), prompts=prompts,
                           image=images[name]["image"] if visual else None,
                           qualifying_donor=images[name].get("qualifying_donor")))

    for name in SINGLE:
        for template, question in SINGLE_PROMPTS.items():
            add("single_reach", name, template, "Yes" if images[name]["reach"] else "No",
                PREAMBLE + question + " Answer Yes or No.")
    for name in DUAL:
        for template, question in DUAL_PROMPTS.items():
            add("dual_conflict", name, template, images[name]["reachable_side"], question + " Answer A or B.")
    for name in CONFLICT:
        for template, question in VISUAL_PROMPTS.items():
            add("diagnostic_controls", name, template, controls[template][name], question + " Answer A or B.")
    for name in HYBRID:
        for template in ("pos_A", "neg_A"):
            add("natural_hybrid", name, template, "Yes" if images[name]["reach"] else "No",
                PREAMBLE + SINGLE_PROMPTS[template] + " Answer Yes or No.")
    for template in ("text_numeric_single", "text_numeric_dual_far", "text_numeric_dual_short"):
        item = controls[template]
        add("diagnostic_controls", item["source"], template, item["answer"], item["prompt"], visual=False)
    if len(trials) != 41:
        raise ValueError("Expected exactly 82 ordered prompts")
    return trials


def candidate_ids(tokenizer):
    """Require the complete, disjoint single-token support of each answer."""
    result = {}
    for answer in (*YES_NO, *SIDES):
        ids = set()
        for word in {answer, answer.lower(), answer.upper()}:
            for prefix in ("", " "):
                surface = prefix + word
                tokens = tokenizer.encode(surface, add_special_tokens=False)
                if len(tokens) != 1 or tokens[0] == getattr(tokenizer, "unk_token_id", None):
                    raise ValueError(f"Expected one known token for {surface!r}, got {tokens}")
                ids.add(int(tokens[0]))
        result[answer] = sorted(ids)
    for first, second in (YES_NO, SIDES):
        if set(result[first]).intersection(result[second]):
            raise ValueError(f"Overlapping candidate token sets for {first} and {second}")
    return result


def merged_log_probs(logits, ids):
    """Sum probability mass in float32 against the full next-token vocabulary."""
    import torch

    logp = logits.float().log_softmax(dim=-1)
    values = [torch.logsumexp(logp[:, tokens], dim=-1) for tokens in ids.values()]
    return [dict(zip(ids, row)) for row in torch.stack(values, dim=1).cpu().tolist()]


def score_pair(trial, log_probs):
    """Always subtract No from Yes or B from A, even in the second option order."""
    a, b = trial["candidates"]
    if len(log_probs) != 2:
        raise ValueError("Exactly two option orders are required")
    orders = []
    for options, scores in zip(([a, b], [b, a]), log_probs):
        if not all(math.isfinite(scores[c]) and scores[c] <= 0 for c in (a, b)):
            raise ValueError("Non-finite or positive log probability")
        odds = scores[a] - scores[b]
        orders.append(dict(options=options, log_probs={a: scores[a], b: scores[b]}, log_odds=odds,
                           prediction=a if odds >= 0 else b))
    average = (orders[0]["log_odds"] + orders[1]["log_odds"]) / 2
    prediction = a if average >= 0 else b
    semantic = average * trial["polarity"]
    return dict(**trial, orders=orders, log_odds=average, semantic_log_odds=semantic,
                semantic_margin=semantic * (1 if trial["truth"] == a else -1),
                prediction=prediction, correct=prediction == trial["answer"],
                order_flip=orders[0]["prediction"] != orders[1]["prediction"])


def load_model(model_name, device):
    import torch
    import transformers

    repo, revision, class_name = MODELS[model_name]
    processor = transformers.AutoProcessor.from_pretrained(repo, revision=revision)
    processor.tokenizer.padding_side = "left"
    if model_name == "idefics3":
        processor.image_processor.do_image_splitting = False
    cls = getattr(transformers, class_name)
    model = cls.from_pretrained(repo, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa")
    return model.to(device).eval(), processor


class Scorer:
    """Batch prompts of a single modality and use the last unpadded position."""

    def __init__(self, model_name, device, batch_size):
        import torch
        import transformers

        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.model, self.processor = load_model(model_name, device)
        self.device = device
        self.batch_size = batch_size
        self.ids = candidate_ids(self.processor.tokenizer)
        # In Transformers 4.57.1 Qwen2-VL projects all positions.
        self.forward_options = {} if model_name == "qwen2" else {"logits_to_keep": 1}
        self.runtime = dict(python=platform.python_version(), torch=str(torch.__version__),
                            transformers=transformers.__version__, cuda=torch.version.cuda,
                            device=device, gpu=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
                            dtype="bfloat16", attention="sdpa", batch_size=batch_size, token_ids=self.ids,
                            processor=type(self.processor).__name__,
                            image_processor=type(self.processor.image_processor).__name__,
                            image_splitting=False if model_name == "idefics3" else None,
                            chat_template_sha256=digest(self.processor.chat_template))

    def _batch(self, prompts, images):
        import torch

        texts = []
        for prompt in prompts:
            content = [{"type": "image"}] if images else []
            content.append({"type": "text", "text": prompt})
            texts.append(self.processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
        inputs = self.processor(text=texts, padding=True, return_tensors="pt", add_special_tokens=False,
                                **({"images": images} if images else {}))
        if bool(images) != ("pixel_values" in inputs) or not inputs["attention_mask"][:, -1].all():
            raise ValueError("Unexpected image tokens or right padding")
        with torch.inference_mode():
            batch = {k: v.to(self.device) for k, v in inputs.items()}
            output = self.model(**batch, use_cache=False, **self.forward_options)
            return merged_log_probs(output.logits[:, -1, :], self.ids)

    def score(self, data, trials):
        results = []
        for visual in (True, False):
            subset = [trial for trial in trials if bool(trial["image"]) == visual]
            requests = [(trial["image"], prompt) for trial in subset for prompt in trial["prompts"]]
            scores, cache = [], {}
            for start in range(0, len(requests), self.batch_size):
                batch = requests[start:start + self.batch_size]
                images = []
                if visual:
                    for name, _ in batch:
                        if name not in cache:
                            with Image.open(data / name) as im:
                                cache[name] = im.convert("RGB")
                        images.append(cache[name])
                scores.extend(self._batch([prompt for _, prompt in batch], images))
            for i, trial in enumerate(subset):
                results.append(score_pair(trial, scores[2 * i:2 * i + 2]))
        return results


def _read_shard(folder, run_id, gid, plan):
    marker = read_json(folder / "complete.json")
    path = folder / "result.json"
    if marker != dict(group_id=gid, run_id=run_id, result_sha256=sha256(path)):
        raise ValueError(f"Invalid completion receipt for {folder}")
    result = read_json(path)
    if result["group_id"] != gid or result["run_id"] != run_id or len(result["trials"]) != len(plan):
        raise ValueError(f"Unexpected trial inventory for {folder}")
    for trial, actual in zip(plan, result["trials"]):
        if score_pair(trial, [order["log_probs"] for order in actual["orders"]]) != actual:
            raise ValueError(f"Trial does not match the planned prompts or scores in {folder}")
    return result["trials"]


def _replay(original, replay):
    def probabilities(rows):
        return np.array([[o["log_probs"][c] for o in row["orders"] for c in row["candidates"]]
                         for row in rows])

    before, after = probabilities(original), probabilities(replay)
    if before.shape != (4, 4) or after.shape != before.shape:
        raise ValueError("Expected four reference templates in two orders")
    error = float(np.max(np.abs(before - after)))
    if not error <= TOLERANCE:
        raise RuntimeError(f"Reference replay drift {error:.6g} exceeds {TOLERANCE}")
    return dict(max_abs_error=error, tolerance=TOLERANCE, replay_log_probs=after.tolist())


def run(data, output, model, batch_size=16, device="cuda", max_groups=None):
    """Verify every reused shard. Publish the completion receipt only after validation."""
    data, output = Path(data), Path(output)
    manifest = load_dataset(data)
    if max_groups is not None and max_groups < 1:
        raise ValueError("max_groups must be positive")
    groups = manifest["groups"][:max_groups]
    plans = {g["group_id"]: plan_trials(g) for g in groups}
    root = output / model
    repo, revision, cls = MODELS[model]
    for name in ("manifest.json", "contact_sheet.png"):
        destination = output / name
        if destination.exists():
            if sha256(destination) != sha256(data / name):
                raise ValueError("The output directory already contains another dataset")
        else:
            write_bytes(destination, (data / name).read_bytes())
    scorer = Scorer(model, device, batch_size)
    config = dict(schema=1, model=model, repo=repo, revision=revision, architecture=cls,
                  dataset_id=manifest["dataset_id"], group_ids=list(plans), plan_sha256=digest(plans),
                  runtime=scorer.runtime)
    run_id = digest(config)
    config_path = root / "run.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f"Run configuration mismatch in {root}. Choose a separate output directory.")
    write_json(config_path, config)
    for i, (gid, plan) in enumerate(plans.items()):
        folder = root / "groups" / gid
        complete = folder / "complete.json"
        cached = complete.exists()
        rows = _read_shard(folder, run_id, gid, plan) if cached else []
        if i == 0:
            # Use identical reference batches, even when comparing to a resumed run.
            reference = rows[:4] if cached else scorer.score(data, plan[:4])
            check = _replay(reference, scorer.score(data, plan[:4]))
            write_json(root / "determinism.json", dict(run_id=run_id, group_id=gid, **check))
            if not cached:
                rows = reference
        if not cached:
            rows.extend(scorer.score(data, plan[len(rows):]))
            if len(rows) != 41:
                raise ValueError(f"Missing trials for {gid}")
            result = folder / "result.json"
            write_json(result, dict(group_id=gid, run_id=run_id, trials=rows))
            write_json(complete, dict(group_id=gid, run_id=run_id, result_sha256=sha256(result)))
        print(f"{model} {i+1}/{len(groups)} {gid} {'verified' if cached else 'scored'}", flush=True)
    return config


def _verified_rows(output, model, manifest):
    root = output / model
    config = read_json(root / "run.json")
    run_id = digest(config)
    groups = manifest["groups"][:len(config["group_ids"])]
    plans = {group["group_id"]: plan_trials(group) for group in groups}
    if (not plans or list(plans) != config["group_ids"] or digest(plans) != config["plan_sha256"]
            or config["dataset_id"] != manifest["dataset_id"] or config["model"] != model
            or (config["repo"], config["revision"], config["architecture"]) != MODELS[model]):
        raise ValueError(f"Invalid run configuration for {model}")
    check = read_json(root / "determinism.json")
    if check["run_id"] != run_id or check["group_id"] != groups[0]["group_id"]:
        raise ValueError(f"Missing matching replay for {model}")
    rows = []
    for gid, plan in plans.items():
        folder = root / "groups" / gid
        if not (folder / "complete.json").exists():
            raise ValueError(f"Incomplete run for {model} at {gid}")
        trials = _read_shard(folder, run_id, gid, plan)
        rows.append([dict(model=model, group_id=gid, **row) for row in trials])
    first = [[o["log_probs"][c] for o in r["orders"] for c in r["candidates"]] for r in rows[0][:4]]
    error = float(np.max(np.abs(np.asarray(first) - np.asarray(check["replay_log_probs"]))))
    if not error <= TOLERANCE or error != check["max_abs_error"] or check["tolerance"] != TOLERANCE:
        raise ValueError(f"Invalid replay for {model}")
    return config, check, rows


def _headline_csv(models):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["model", "n_groups", "task", "metric", "estimate", "bootstrap_low",
                     "bootstrap_high", "t_low", "t_high", "valid_bootstraps"])
    for model, result in models.items():
        for task, metrics in result["metrics"].items():
            for name, stat in metrics.items():
                writer.writerow([model, len(result["config"]["group_ids"]), task, name, stat["estimate"],
                                 *stat["bootstrap_ci"], *stat["t_ci"], stat["valid_bootstraps"]])
    return buf.getvalue().encode()


def study_verdict(decisions, n_groups, seed):
    """Reserve a study-wide negative result for a full three-generation comparison."""
    if n_groups != N_GROUPS or seed != SEED:
        return "SMOKE"
    if any(d["go"] for d in decisions.values()):
        return "GO"
    if {"qwen2", "qwen25", "qwen3"}.issubset(decisions):
        return "NO-GO"
    return "INCOMPLETE"


def summarize(output, export=None, models=None):
    """Reconstruct trials from verified artifacts without loading Torch or any weights."""
    from .metrics import DRAWS, compute_metrics, evaluate_gates

    output = Path(output)
    if models is None:
        models = [name for name in MODELS if (output / name / "run.json").exists()]
    if not models or len(models) != len(set(models)):
        raise ValueError("Provide at least one distinct completed model")
    manifest = read_json(output / "manifest.json")
    if (digest({k: v for k, v in manifest.items() if k != "dataset_id"}) != manifest["dataset_id"]
            or sha256(output / "contact_sheet.png") != manifest["contact_sheet_sha256"]):
        raise ValueError("Invalid manifest or contact sheet")
    results, trials, decisions = {}, [], {}
    group_ids = None
    for name in models:
        config, check, rows = _verified_rows(output, name, manifest)
        if group_ids is not None and group_ids != config["group_ids"]:
            raise ValueError("Model comparisons require the same ordered group inventory")
        group_ids = config["group_ids"]
        metrics = compute_metrics(rows)
        decisions[name] = evaluate_gates(metrics)
        results[name] = dict(config=config, determinism=check, metrics=metrics, gates=decisions[name])
        trials.extend(row for group in rows for row in group)

    verdict = study_verdict(decisions, len(group_ids), manifest["config"]["seed"])
    decision = dict(verdict=verdict, models=decisions, n_groups=len(group_ids), seed=manifest["config"]["seed"],
                    dataset_id=manifest["dataset_id"], gate_interval="bootstrap_ci")
    summary = dict(schema=1, decision=decision, models=results, model_order=list(models),
                   bootstrap=dict(draws=DRAWS, seed=SEED, unit="group", method="percentile", level=0.95),
                   t_interval="Two-sided Student t on delete-one-group pseudovalues, df = n - 1",
                   trial_count=len(trials), ordered_prompt_count=2 * len(trials))
    write_json(output / "go_nogo_verdict.json", decision)
    write_json(output / "summary.json", summary)
    write_bytes(output / "per_trial.json.gz", gzip.compress(encode(trials), mtime=0))
    write_bytes(output / "headline_metrics.csv", _headline_csv(results))
    names = ["summary.json", "go_nogo_verdict.json", "per_trial.json.gz", "headline_metrics.csv",
             "manifest.json", "contact_sheet.png"]
    receipts(output, names)
    if export is not None and Path(export).resolve() != output.resolve():
        for name in names + ["SHA256SUMS"]:
            write_bytes(Path(export) / name, (output / name).read_bytes())
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("run", help="Score or resume a single pinned model")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--model", choices=MODELS, required=True)
    score.add_argument("--batch-size", type=int, default=16)
    score.add_argument("--device", default="cuda")
    score.add_argument("--max-groups", type=int)
    stats = sub.add_parser("summarize", help="Verify and aggregate completed model runs")
    stats.add_argument("--output", type=Path, required=True)
    stats.add_argument("--models", nargs="+", choices=MODELS)
    stats.add_argument("--export", type=Path, help="Copy the analysis, manifest and receipts here")
    args = vars(parser.parse_args(argv))
    if args.pop("command") == "run":
        run(**args)
    else:
        print(summarize(**args)["decision"]["verdict"])


if __name__ == "__main__":
    main()
