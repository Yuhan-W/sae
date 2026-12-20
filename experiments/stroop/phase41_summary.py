"""Paired scene bootstrap, exact binary comparisons and audit exports for Phase 4.1."""

from __future__ import annotations

import csv
from math import comb
from pathlib import Path
import tempfile

import numpy as np

from experiments.stroop import counterfactual as cf, path_summary as phase4
from experiments.stroop.path_conditions import MODELS
from experiments.stroop.path_data import NEW_INKS, OOD, SEEDS
from experiments.stroop.phase41_conditions import GATE_PROMPTS, GENERATE, clamp_paths, conditions
from experiments.visual_binding.common import digest, read_json

OUTPUT = Path("runs/q2_stroop/phase41")
DENOMINATORS = dict(phase4.DENOMINATORS, rescue_any_error="baseline_errors")


def exact_p(gained, lost):
    """Two-sided conditional McNemar test on discordant binary pairs."""
    n = gained + lost
    return min(1., 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / (1 << n))


def _paired(left, right, mask):
    gained = int(((left > right) & mask).sum())
    lost = int(((left < right) & mask).sum())
    return dict(gained=gained, lost=lost, exact_p=exact_p(gained, lost) if mask.any() else None)


def visible_unseen_color(row):
    return row["A"] in NEW_INKS or row["B"] in NEW_INKS


def _cohorts(rows, cell, model):
    unseen = np.array([any(r[key] in NEW_INKS for key in "ABC") for r in rows])
    cohorts = dict(all=np.ones(len(rows), dtype=bool), unseen_color=unseen, classic_color=~unseen,
                   visible_unseen_color=np.array([visible_unseen_color(r) for r in rows]))
    if cell["task"] in ("D1", "D2"):
        cohorts["donor_C_error"] = np.array([
            r["baselines"][cell["template"]][cf.DON]["prediction"] == r["C"] for r in rows])
    if model == "qwen2":
        cohorts["t0_B_t1_A"] = np.array([
            r["baselines"]["T0"][cf.REC]["prediction"] == r["B"] and
            r["baselines"]["T1"][cf.REC]["prediction"] == r["A"] for r in rows])
    return cohorts


def _draws(rows, n_boot, seed):
    n = len(rows)
    if not n or len({r["group_id"] for r in rows}) != n or n_boot < 1:
        raise ValueError("Require distinct completed scenes and positive bootstrap draws.")
    choices = np.random.default_rng(seed).integers(n, size=(n_boot, n))
    draws = np.zeros((n_boot, n))
    np.add.at(draws, (np.arange(n_boot)[:, None], choices), 1)
    return draws


def _columns(trials):
    return {k: np.asarray([t[k] for t in trials], dtype=float) for k in trials[0]}


def _trial(row, name, cell):
    # P21 shares P2's signed margin, DLA and conditional rescue definitions.
    if cell["task"] == "P21":
        cell = dict(cell, task="P2")
    values = phase4._trial_metrics(row, name, cell)
    effect = row["effects"][name]
    for key in ("candidate_mass", "bare_candidate_mass", "top1_vocab_prob"):
        if key in effect:
            values[key] = effect[key]
            values["baseline_" + key] = effect["baseline"][key]
    return values


def _random_mean(values, controls):
    if len(controls) != 5 or any(not np.array_equal(values[k], ref[k]) for ref in controls
                                 for k in values if k.startswith("baseline_")):
        raise ValueError("Expected five shape-matched controls on the same baseline population.")
    return {k: np.mean([ref[k] for ref in controls], axis=0) for k in values if not k.startswith("baseline_")}


def _difference(left, right):
    return {k: left[k] - right[k] for k in right if not k.startswith("baseline_")}


def _estimate(values, mask, eligible, draws, *, comparison=None):
    stats = phase4._estimates(values, mask, eligible, draws)
    if comparison is not None:
        left, right = comparison
        pairs = _paired(left, right, mask)
        stats.update(pairs)
        stats["delta_accuracy"].update(pairs)
        if "rescue" in stats:
            stats["rescue"].update(_paired(left, right, mask & eligible["rescue"]))
    return stats


def summarize_rows(rows, model, n_boot=1000, seed=SEEDS[OOD], *, cells=None):
    cells = conditions(model) if cells is None else cells
    draws = _draws(rows, n_boot, seed)
    if any(set(r["effects"]) != set(cells) for r in rows):
        raise ValueError("Incomplete Phase 4.1 condition grid.")
    samples = {name: _columns([_trial(r, name, cell) for r in rows]) for name, cell in cells.items()}
    paths = clamp_paths(model)
    results = {}
    for name, cell in cells.items():
        values = samples[name]
        comparisons, binary_pairs = {}, {}
        if cell["controls"]:
            random = _random_mean(values, [samples[k] for k in cell["controls"]])
            comparisons.update(random_mean=random, selected_minus_random=_difference(values, random))
        if name in paths:
            word, controls = paths[name]
            clamped = samples[word]
            random = _random_mean(values, [samples[k] for k in controls])
            if any(not np.array_equal(values[k], clamped[k]) for k in values if k.startswith("baseline_")):
                raise ValueError("Inconsistent unblocked and clamped baselines.")
            comparisons.update(unblocked_minus_clamp_word8=_difference(values, clamped),
                               clamp_word8_minus_clamp_random=_difference(clamped, random),
                               unblocked_minus_clamp_random=_difference(values, random))
            binary_pairs["unblocked_minus_clamp_word8"] = values["accuracy"], clamped["accuracy"]
            # The five-draw mean is fractional. Test each binary pairing separately.
            for i, control in enumerate(controls):
                for label, left in (("unblocked", values), ("clamp_word8", clamped)):
                    contrast = f"{label}_minus_clamp_random{i}"
                    a, b = left["accuracy"], samples[control]["accuracy"]
                    comparisons[contrast] = dict(delta_accuracy=a - b)
                    binary_pairs[contrast] = a, b
        results[name] = {}
        for cohort, mask in _cohorts(rows, cell, model).items():
            eligible = {k: values[v].astype(bool) for k, v in DENOMINATORS.items() if k in values}
            if cohort == "t0_B_t1_A":
                eligible["rescue"] = mask
            stats = _estimate(values, mask, eligible, draws,
                              comparison=(values["accuracy"], values["baseline_accuracy"]))
            for contrast, vectors in comparisons.items():
                stats[contrast] = _estimate(vectors, mask, eligible, draws, comparison=binary_pairs.get(contrast))
            results[name][cohort] = dict(n=int(mask.sum()), **stats)
    return results


def _free_trial(row, name):
    gen = row["free_gen"][name]
    correct = int(gen["correct"])
    result = dict(accuracy=correct, forced_accuracy=gen["forced_correct"],
                  greedy_minus_forced=correct - int(gen["forced_correct"]),
                  matches_forced_choice=gen["matches_forced_choice"], parsed=gen["parsed_prediction"] is not None)
    if name in GENERATE:
        score = row["effects"][name]
        before = gen["baseline_correct"]
        result.update(baseline_accuracy=before, baseline_errors=not before, delta_accuracy=correct - int(before),
                      baseline_b_errors=gen["baseline_prediction"] == row["B"],
                      rescue=gen["rescue"], rescue_any_error=correct, lost_rate=not correct)
    else:
        template, receiver = name.split("/")
        score = row["baselines"][template][receiver]
    for key in ("candidate_mass", "bare_candidate_mass", "top1_vocab_prob"):
        result[key] = score[key]
    return result


def summarize_free_gen(rows, n_boot=1000, seed=SEEDS[OOD]):
    draws = _draws(rows, n_boot, seed)
    names = [f"{t}/{role}" for t, role in GATE_PROMPTS] + list(GENERATE)
    if any(set(row["free_gen"]) != set(names) for row in rows):
        raise ValueError("Incomplete free-generation grid.")
    results = {}
    for name in names:
        values = _columns([_free_trial(row, name) for row in rows])
        eligible = {k: values[v].astype(bool) for k, v in DENOMINATORS.items() if k in values}
        results[name] = {}
        for cohort, mask in _cohorts(rows, dict(task="free_gen"), "idefics3").items():
            pair = (values["accuracy"], values["baseline_accuracy"]) if name in GENERATE else None
            stats = _estimate(values, mask, eligible, draws, comparison=pair)
            stats["greedy_minus_forced"].update(_paired(values["accuracy"], values["forced_accuracy"], mask))
            results[name][cohort] = dict(n=int(mask.sum()), **stats)
    return results


def _export(directory, summary, trials):
    directory = Path(directory)
    cf._write_reports(directory, summary, trials)
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8", newline="", delete=False) as f:
        writer = csv.writer(f)
        writer.writerow(["model", "condition", "cohort", "n_groups", "contrast", "metric", "estimate",
                         "lower95", "upper95", "denominator", "valid_draws", "small_denominator", "degenerate",
                         "gained", "lost", "exact_p"])
        for model, result in summary["models"].items():
            for section in ("effects", "free_gen_summary"):
                for name, cohorts in result.get(section, {}).items():
                    if "random" in name:
                        continue
                    for cohort, stats in cohorts.items():
                        contrasts = {"free_gen" if section == "free_gen_summary" else "observed": stats}
                        contrasts.update({k: v for k, v in stats.items() if isinstance(v, dict) and "estimate" not in v})
                        for contrast, metrics in contrasts.items():
                            for key, item in metrics.items():
                                if isinstance(item, dict) and "estimate" in item:
                                    writer.writerow([model, name, cohort, stats["n"], contrast, key, item["estimate"],
                                                     *item["ci95"], item["denominator"], item["valid_draws"],
                                                     item["small_denominator"], item["degenerate"], item.get("gained"),
                                                     item.get("lost"), item.get("exact_p")])
    Path(f.name).replace(directory / "headline_metrics.csv")


def summarize(output=OUTPUT, n_boot=1000, seed=SEEDS[OOD], export=None):
    """Allow concurrent jobs to finish independently. Only complete verified scenes enter a snapshot."""
    models, audit, dataset_id = {}, {}, None
    for model in MODELS:
        root = Path(output) / model
        if not (root / "run.json").is_file():
            continue
        run = read_json(root / "run.json")
        config = run["spec"]["config"]
        if (config["model_key"] != model or config["dataset"]["design"] != OOD
                or config["conditions"] != conditions(model)):
            raise ValueError("Inconsistent Phase 4.1 model, split or grid.")
        selections = config["selections"]
        for selection in selections.values():
            if digest({k: v for k, v in selection.items() if k != "sha256"}) != selection["sha256"]:
                raise ValueError("Invalid archived selection digest.")
        rows = phase4._verified_rows(root, run)
        if not rows:
            continue
        if dataset_id is not None and dataset_id != config["dataset_id"]:
            raise ValueError("Cannot pool different held-out datasets.")
        dataset_id = config["dataset_id"]
        error = max(r["max_self_abs"] for r in rows)
        if not error < 1e-3:
            raise ValueError("Self identity check failed.")
        audit[model] = dict(run=run, groups=rows)
        models[model] = dict(
            n_groups=len(rows), n_expected=len(config["groups"]), run_id=run["run_id"],
            max_groups=config["max_groups"], selection_sha256={k: v["sha256"] for k, v in selections.items()},
            self_metric=config["self_metric"], max_self_abs=error,
            batch_label_changes=sum(v["batch_label_drift"] for row in rows for v in row["effects"].values()),
            max_batch_logit_drift=max(v["batch_logit_drift"] for row in rows for v in row["effects"].values()),
            effects=summarize_rows(rows, model, n_boot, seed))
        if model == "idefics3":
            sources = {"discovery": selections[model]["run_id"]}
            sources.update({"behavior/" + g["directory"]: g["run_id"] for g in config["behavior_gates"]})
            for subdir, expected in sources.items():
                record = read_json(root / subdir / "run.json")
                trials = phase4._verified_rows(root / subdir, record)
                if record["run_id"] != expected or len(trials) != len(record["spec"]["config"]["groups"]):
                    raise ValueError("Missing or inconsistent discovery or gate data.")
                audit[model][Path(subdir).name] = dict(run=record, groups=trials)
            models[model].update(behavior_gates=config["behavior_gates"], selection=selections[model],
                                 free_gen_summary=summarize_free_gen(rows, n_boot, seed))
    if not models:
        raise ValueError("No completed Phase 4.1 groups.")
    metadata = dict(dataset_id=dataset_id, seed=seed, n_boot=n_boot, bootstrap_unit="group_id",
                    denominators=DENOMINATORS, visible_unseen_color="A or B is pink or brown",
                    classic_color="none of A, B or C is pink or brown",
                    t0_B_t1_A="natural T0 B and T1 A, rescue over the entire cohort",
                    exact_test="Two-sided conditional McNemar test on paired binary outcomes",
                    random_mean="Mean of five matched controls within each scene",
                    clamp_random="Bootstrap the five-draw mean. Exact tests use each numbered binary clamp.",
                    bare_candidate_mass="Same forward pass restricted to the two bare forms")
    summary = dict(metadata, models=models)
    trials = dict(metadata, models=audit)
    _export(output, summary, trials)
    if export is not None:
        _export(export, summary, trials)
    print(f"Saved summary, per-trial data and headline metrics under {output}", flush=True)
    return summary
