"""Phase 4 group-paired estimates, conditional denominators and archival exports."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile

import numpy as np

from experiments.stroop import counterfactual as cf
from experiments.stroop.path_conditions import MODELS, conditions
from experiments.stroop.path_data import OOD, SEEDS
from experiments.visual_binding.common import complete_shard, digest, read_json

OUTPUT = Path("runs/q2_stroop/phase4")
DENOMINATORS = {"rescue": "baseline_b_errors", "c_top1_on_b_errors": "baseline_b_errors",
                "induced_c_error": "baseline_accuracy", "lost_rate": "baseline_accuracy"}


def _trial_metrics(row, name, cell):
    edited = row["effects"][name]
    baseline = edited["baseline"]
    a, b, c = (row[k] for k in "ABC")
    p, q = baseline["log_probs"], edited["log_probs"]
    before, after = baseline["prediction"], edited["prediction"]
    task = cell["task"]
    target = b if cell["template"] == "word" else a
    correct, now = before == target, after == target
    result = dict(baseline_accuracy=correct, accuracy=now, delta_accuracy=int(now) - int(correct))

    def margin(scores):
        return scores[target] - max(v for key, v in scores.items() if key != target)

    if task.startswith("D4/"):
        return dict(result, delta_margin=margin(q) - margin(p))
    da, db, dc = (q[key] - p[key] for key in (a, b, c))
    if task in ("P1", "P2", "H3"):
        others = [key for key in p if key not in (a, b)]

        def other(scores):
            return float(np.logaddexp.reduce([scores[key] for key in others]))

        result.update(dA=da, dB=db, dOther=other(q) - other(p), delta_margin_iw=da - db)
        if task == "P2":
            result.update({key: edited[key] for key in ("delta_word8_dla", "delta_word8_vis_dla",
                                                       "delta_word8_vis_mass")})
    if task in ("D1", "D2"):
        result.update(c_top1=after == c, c_top2=c in sorted(q, key=q.get, reverse=True)[:2],
                      c_gt_b=q[c] > q[b], delta_logp_c=dc, delta_margin_ca=dc - da)
        if task == "D1":
            result.update(baseline_b_errors=before == b, c_top1_on_b_errors=after == c)
        else:
            result.update(induced_c_error=after == c)
    if task in ("D3", "P2"):
        result.update(baseline_b_errors=before == b, rescue=after == a, lost_rate=after != a,
                      delta_margin_iw=da - db, delta_margin=margin(q) - margin(p))
    return result


def _cohorts(rows, cell, model):
    unseen = np.array([r["unseen_color_involved"] for r in rows], dtype=bool)
    cohorts = dict(all=np.ones(len(rows), dtype=bool), unseen_color=unseen, classic_color=~unseen)
    if cell["task"] in ("D1", "D2"):
        # Cohort membership is fixed by the unedited donor under the same prompt.
        cohorts["donor_C_error"] = np.array([
            r["baselines"][cell["template"]][cf.DON]["prediction"] == r["C"] for r in rows])
    if cell["task"] == "P2" and model == "qwen2":
        cohorts["t0_B_t1_A"] = np.array([
            r["baselines"]["T0"][cf.REC]["prediction"] == r["B"] and
            r["baselines"]["T1"][cf.REC]["prediction"] == r["A"] for r in rows])
    return cohorts


def _blocked_reference(name):
    if name in ("P2/T0/upstream_window", "P2/T0/joint_path"):
        return "P2/T0/upstream_block_word8"
    if name.startswith("P2/") and "/suppress_swap/" in name:
        return name.replace("/suppress_swap/", "/suppress_swap_block_word8/")
    return None


def _estimates(values, population, eligibility, draws):
    """Apply the same group multiplicities to numerator and denominator in every draw."""
    result = {}
    for key, vector in values.items():
        eligible = population & eligibility.get(key, True)
        n = int(eligible.sum())
        valid, lo, hi, estimate = 0, None, None, None
        if n:
            weights = draws[:, eligible]
            counts = weights.sum(1)
            keep = counts > 0
            valid = int(keep.sum())
            estimate = float(np.mean(vector[eligible]))
            if valid:
                means = np.einsum("ij,j->i", weights, vector[eligible])
                lo, hi = np.quantile(means[keep] / counts[keep], [.025, .975]).tolist()
        result[key] = dict(estimate=estimate, ci95=[lo, hi], denominator=n, valid_draws=valid,
                           small_denominator=n < 5, degenerate=lo == hi)
    return result


def summarize_rows(rows, model, n_boot=1000, seed=SEEDS[OOD], *, cells=None):
    """Resample independent scenes. Never count matched random draws as extra trials."""
    cells = conditions(model) if cells is None else cells
    n = len(rows)
    if not n or len({r["group_id"] for r in rows}) != n or n_boot < 1:
        raise ValueError("Require distinct completed scenes and positive bootstrap draws.")
    if any(set(r["effects"]) != set(cells) for r in rows):
        raise ValueError("Incomplete Phase 4 condition grid.")
    choices = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    draws = np.zeros((n_boot, n), dtype=float)
    np.add.at(draws, (np.arange(n_boot)[:, None], choices), 1)
    samples = {}
    for name, cell in cells.items():
        trials = [_trial_metrics(row, name, cell) for row in rows]
        samples[name] = {key: np.array([t[key] for t in trials], dtype=float) for key in trials[0]}

    stats = {}
    for name, cell in cells.items():
        values = samples[name]
        eligible = {k: values[required].astype(bool) for k, required in DENOMINATORS.items() if k in values}
        blocked = _blocked_reference(name)
        if blocked in samples:
            mediation = {key: v - samples[blocked][key] for key, v in values.items()
                         if not key.startswith("baseline_")}
        refs = [samples[ref] for ref in cell["controls"]]
        if refs:
            if len(refs) != 5 or any(not np.array_equal(r[key], values[key]) for r in refs
                                     for key in values if key.startswith("baseline_")):
                raise ValueError("Matched controls require five paired baseline populations.")
            reference = {key: np.mean([r[key] for r in refs], axis=0)
                         for key in values if not key.startswith("baseline_")}
            contrast = {key: values[key] - v for key, v in reference.items()}
        stats[name] = {}
        for cohort, population in _cohorts(rows, cell, model).items():
            # Paired T0 → T1 membership is defined by natural predictions, even
            # if the in-batch reference roundoff changed an argmax.
            masks = dict(eligible, rescue=population) if cohort == "t0_B_t1_A" else eligible
            effects = _estimates(values, population, masks, draws)
            if refs:
                effects["random_mean"] = _estimates(reference, population, masks, draws)
                effects["selected_minus_random"] = _estimates(contrast, population, masks, draws)
            if blocked in samples:
                effects["minus_blocked"] = _estimates(mediation, population, masks, draws)
            stats[name][cohort] = dict(n=int(population.sum()), **effects)
    return stats


def _verified_rows(root, record):
    if record["run_id"] != digest(record["spec"]):
        raise ValueError(f"Invalid run digest at {root}.")
    rows = []
    for gid in record["spec"]["config"]["groups"]:
        folder = root / "groups" / gid
        if complete_shard(folder, record["run_id"]):
            if set(read_json(folder / "complete.json")["files"]) != {"result.json"}:
                raise ValueError(f"Invalid completion marker for {gid}.")
            row = read_json(folder / "result.json")
            if row["group_id"] != gid:
                raise ValueError(f"Mismatched group ID at {folder}.")
            rows.append(row)
    return rows


def _export(directory, summary, trials):
    directory = Path(directory)
    cf._write_reports(directory, summary, trials)
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8", newline="", delete=False) as f:
        writer = csv.writer(f)
        writer.writerow(["model", "condition", "cohort", "n_groups", "contrast", "metric", "estimate",
                         "lower95", "upper95", "denominator", "valid_draws", "small_denominator", "degenerate"])
        for model, results in summary["models"].items():
            for name, cohorts in results["effects"].items():
                if "random" in name:
                    continue
                for cohort, stats in cohorts.items():
                    for contrast in ("observed", "random_mean", "selected_minus_random", "minus_blocked"):
                        metrics = stats if contrast == "observed" else stats.get(contrast, {})
                        for key, cell in metrics.items():
                            if not isinstance(cell, dict) or "estimate" not in cell:
                                continue
                            writer.writerow([model, name, cohort, stats["n"], contrast, key, cell["estimate"],
                                             *cell["ci95"], cell["denominator"], cell["valid_draws"],
                                             cell["small_denominator"], cell["degenerate"]])
    Path(f.name).replace(directory / "headline_metrics.csv")


def summarize(output=OUTPUT, n_boot=1000, seed=SEEDS[OOD], export=None):
    models, audit, dataset_id = {}, {}, None
    for model in MODELS:
        root = Path(output) / model
        if not (root / "run.json").is_file():
            continue
        record = read_json(root / "run.json")
        cfg = record["spec"]["config"]
        if cfg["model_key"] != model or cfg["dataset"]["design"] != OOD or cfg["conditions"] != conditions(model):
            raise ValueError("Inconsistent Phase 4 model, dataset or condition grid.")
        for frozen in cfg["selections"].values():
            if frozen["sha256"] != digest({k: v for k, v in frozen.items() if k != "sha256"}):
                raise ValueError("Invalid archived selection digest.")
        rows = _verified_rows(root, record)
        if not rows:
            continue
        if dataset_id is not None and cfg["dataset_id"] != dataset_id:
            raise ValueError("Cannot pool different held-out datasets.")
        dataset_id = cfg["dataset_id"]
        audit[model] = dict(run=record, groups=rows)
        source_ids = {f["run_id"] for key, f in cfg["selections"].items() if key != "phase3"}
        source_ids.update(gate["run_id"] for gate in cfg.get("behavior_gates", []))
        for directory in [root / "discovery", *sorted((root / "behavior").glob("*"))]:
            if (directory / "run.json").is_file():
                run = read_json(directory / "run.json")
                if run["run_id"] in source_ids:
                    audit[model][directory.name] = dict(run=run, groups=_verified_rows(directory, run))
        error = max(r["max_self_abs"] for r in rows)
        if not error < 1e-3:
            raise ValueError("Self identity check failed.")
        models[model] = dict(
            n_groups=len(rows), n_expected=len(cfg["groups"]), run_id=record["run_id"],
            selection_sha256={k: f["sha256"] for k, f in cfg["selections"].items()},
            max_self_abs=error, self_metric=cfg["self_metric"],
            batch_label_changes=sum(v["batch_label_drift"] for row in rows for v in row["effects"].values()),
            max_batch_logit_drift=max(
                v["batch_logit_drift"] for row in rows for v in row["effects"].values()),
            behavior_gates=cfg.get("behavior_gates"), dev_stress=cfg["selections"].get("midlayer", {}).get("U_hard"),
            effects=summarize_rows(rows, model, n_boot, seed))
    if not models:
        raise ValueError("No completed Phase 4 groups.")
    metadata = dict(dataset_id=dataset_id, seed=seed, n_boot=n_boot, bootstrap_unit="group_id",
                    denominators=DENOMINATORS, small_denominator="fewer than five eligible groups",
                    t0_B_t1_A="natural T0 B prediction and T1 A prediction, rescue over the entire pair cohort",
                    minus_blocked="within-scene difference from the same upstream edit with word_8 blocked",
                    dOther="change in log summed candidate probability excluding A and B",
                    delta_word8_dla="summed word-minus-ink DLA along the clean final RMSNorm derivative",
                    delta_word8_vis_mass="change in summed attention mass over the eight heads",
                    post_alignment="match the shared suffix from the prompt end, preserving unmatched positions")
    summary, trials = dict(metadata, models=models), dict(metadata, models=audit)
    _export(output, summary, trials)
    if export is not None:
        _export(export, summary, trials)
    print(f"Saved summary, trial archive and headline metrics under {output}", flush=True)
    return summary
