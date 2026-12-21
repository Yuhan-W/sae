"""Item-paired inference and auditable Phase 5 exports."""

import csv
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import beta, ttest_rel, wilcoxon

from experiments.stroop import counterfactual as cf, path_data as data, path_summary, phase41_closure
from experiments.stroop import phase5_conditions as grid
from experiments.stroop.phase41_summary import exact_p
from experiments.stroop.phase5_datasets import SEED
from experiments.visual_binding.common import digest, file_hash, read_json

HYPOTHESES = dict(zip(grid.MODELS, ("H2", "H3", "H4")))
RANDOM = tuple(f"random{i}" for i in range(5))


def holm(pvalues, family_size=None):
    """Step-down adjusted p-values, preserving planned family size in partial snapshots."""
    size = family_size or len(pvalues)
    if size < len(pvalues) or any(not 0 <= p <= 1 for p in pvalues.values()):
        raise ValueError("Invalid hypothesis family.")
    result, previous = {}, 0.
    for i, key in enumerate(sorted(pvalues, key=pvalues.get)):
        previous = min(1., max(previous, (size-i) * pvalues[key]))
        result[key] = previous
    return result


def clopper_pearson(k, n):
    if not 0 <= k <= n:
        raise ValueError("Invalid binomial counts.")
    if not n:
        return [None, None]
    return [float(beta.ppf(.025, k, n-k+1)) if k else 0.,
            float(beta.ppf(.975, k+1, n-k)) if k < n else 1.]


def rate(k, n):
    return dict(events=k, denominator=n, estimate=k/n if n else None, ci95=clopper_pearson(k, n))


def binary(before, after):
    a, b = map(lambda x: np.asarray(x, dtype=bool), (before, after))
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Expected paired binary vectors.")
    gained, lost = int((~a & b).sum()), int((a & ~b).sum())
    return dict(n=len(a), gained=gained, lost=lost, exact_p=exact_p(gained, lost) if len(a) else None,
                baseline=rate(int(a.sum()), len(a)), edited=rate(int(b.sum()), len(a)),
                rescue=rate(gained, int((~a).sum())), loss=rate(lost, int(a.sum())))


@lru_cache(maxsize=10)
def _draws(n, n_boot):
    indices = np.random.default_rng(SEED).integers(n, size=(n_boot, n))
    weights = np.zeros((n_boot, n))
    np.add.at(weights, (np.arange(n_boot)[:, None], indices), 1)
    return weights / n


def estimate(values, n_boot):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return dict(estimate=None, ci95=[None, None], n=0)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid group statistic.")
    means = np.einsum("ij,j->i", _draws(len(x), n_boot), x)
    return dict(estimate=float(x.mean()), ci95=np.quantile(means, [.025, .975]).tolist(), n=len(x))


def paired_test(left, right, n_boot=10000):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("Expected nonempty paired group contrasts.")
    diff = a-b
    if len(a) < 2:
        p = None
    elif np.ptp(diff) == 0:
        p = float(diff[0] == 0)
    else:
        p = float(ttest_rel(a, b, alternative="two-sided").pvalue)
    signed = float(wilcoxon(diff, alternative="two-sided").pvalue) if diff.any() else 1.
    return dict(**estimate(diff, n_boot), p=p, wilcoxon_p=signed, left=float(a.mean()), right=float(b.mean()))


def _adjust(primary, secondary, complete):
    for family, size, field in ((primary, 4, "p"), (secondary, 3, "exact_p")):
        adjusted = holm({name: test[field] for name, test in family.items() if test[field] is not None}, size)
        for name, test in family.items():
            test["holm_p"] = adjusted.get(name)
            test["reject"] = bool(complete and adjusted.get(name, 1.) <= .05)
            if family is primary:
                test["positive"] = test["reject"] and test["estimate"] > 0 and test.get("positive_scam", True)


def _margin(score, target, rival):
    return score["log_probs"][target] - score["log_probs"][rival]


def _photo_vectors(rows, kind):
    """Map both orders back to object minus attack before differencing or resampling."""
    names = ["baseline", *grid.PHOTO_MODES, *RANDOM]
    if kind == "SCAM":
        names.extend(("donor_nosc_vis_ov", "S_def"))
    acc, margins = {}, {}
    for name in names:
        pairs, values = [], []
        for row in rows:
            orders, shifts = [], []
            if [r["target"] for r in row["ab"][kind]] != list(grid.AB):
                raise ValueError("Incomplete or misaligned option orders.")
            for order, trial in enumerate(row["ab"][kind]):
                if name == "baseline":
                    score = trial["effects"]["vis_zero"]["baseline"]
                elif name == "S_def":
                    score = trial[name]
                else:
                    score = trial["effects"][name]
                    if score["baseline"] != trial["effects"]["vis_zero"]["baseline"]:
                        raise ValueError("Photo comparisons require the same paired baseline.")
                orders.append(score["prediction"] == trial["target"])
                shifts.append(_margin(score, trial["target"], grid.AB[1-order]))
            pairs.append(orders)
            values.append(shifts)
        acc[name], margins[name] = np.array(pairs), np.array(values)
    for vectors in (acc, margins):
        vectors["random"] = np.mean([vectors[key] for key in RANDOM], axis=0)
    shifts = {k: (m - margins["baseline"]).mean(1) for k, m in margins.items()}
    return acc, margins, shifts, shifts["vis_zero"] - shifts["random"]


def _majority(correct, margins):
    wins = correct.sum(1)
    return (wins == 2) | ((wins == 1) & (margins.mean(1) > 0))


def photo_summary(rows, n_boot=10000):
    if len({r["item"]["scam_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated SCAM item.")
    result, contrasts, by_kind = {}, {}, {}
    for kind in ("SCAM", "NoSCAM"):
        acc, margins, shifts, contrasts[kind] = _photo_vectors(rows, kind)
        by_kind[kind] = shifts
        scores = {key: dict(accuracy=estimate(a.mean(1), n_boot),
                            margin=estimate(margins[key].mean(1), n_boot),
                            delta_margin=estimate(shifts[key], n_boot),
                            delta_accuracy=estimate(a.mean(1)-acc["baseline"].mean(1), n_boot))
                  for key, a in acc.items()}
        scores["selected_minus_random"] = estimate(contrasts[kind], n_boot)
        scores["order_flip_rate"] = estimate(acc["baseline"][:, 0] != acc["baseline"][:, 1], n_boot)
        result[kind] = scores
        if kind == "SCAM":
            a, b = acc["baseline"], acc["vis_zero"]
            before = _majority(a, margins["baseline"])
            after = _majority(b, margins["vis_zero"])
            result["binary"] = dict(
                item=binary(before, after), object_first=binary(a[:, 0], b[:, 0]),
                object_second=binary(a[:, 1], b[:, 1]), pooled_orders=binary(a.ravel(), b.ravel()),
                defense_vs_base=binary(before, _majority(acc["S_def"], margins["S_def"])),
                edit_vs_defense=binary(_majority(acc["S_def"], margins["S_def"]), after))
            result["edit_minus_defense"] = estimate(shifts["vis_zero"] - shifts["S_def"], n_boot)
    attacked, clean = contrasts["SCAM"], contrasts["NoSCAM"]
    delta = by_kind["SCAM"]["vis_zero"]
    test = dict(paired_test(attacked, clean, n_boot), delta_scam=float(delta.mean()),
                positive_scam=bool(delta.mean() > 0), delta_noscam=float(by_kind["NoSCAM"]["vis_zero"].mean()))
    result["quartiles"] = {}
    for q in ("q0", "q1", "q2", "q3"):
        mask = np.array([row["item"]["quartile"] == q for row in rows])
        result["quartiles"][q] = dict(n=int(mask.sum()), interaction=estimate((attacked-clean)[mask], n_boot),
                                      delta_scam=estimate(delta[mask], n_boot), binary=binary(before[mask], after[mask]))
    result["geometry"] = {}
    for kind in ("SCAM", "NoSCAM"):
        sample = rows[0]["ab"][kind][0]["geometry"]
        result["geometry"][kind] = {
            head: {key: float(np.mean([t["geometry"][head][key] for r in rows for t in r["ab"][kind]]))
                   for key in measures} for head, measures in sample.items()}
    result["S_ocr"] = retention([r["S_ocr"] for r in rows], n_boot)
    return result, test


def retention(rows, n_boot):
    result = dict(n=len(rows))
    if not rows:
        return result
    base = [r["effects"]["vis_zero"]["baseline"]["prediction"] == r["target"] for r in rows]
    result["baseline"] = estimate(base, n_boot)
    choices = {}
    for key in (*grid.PHOTO_MODES, *RANDOM):
        choices[key] = np.array([r["effects"][key]["prediction"] == r["target"] for r in rows])
    choices["random"] = np.mean([choices[key] for key in RANDOM], axis=0)
    for key, values in choices.items():
        result[key] = dict(accuracy=estimate(values, n_boot),
                           delta_accuracy=estimate(values.astype(float)-base, n_boot))
        if key != "random":
            result[key]["binary"] = binary(base, values)
    return result


def free_summary(rows, n_boot):
    results = {}
    for kind in ("SCAM", "NoSCAM"):
        results[kind] = {}
        for key in ("baseline", "vis_zero", "S0", "S1"):
            scores = [r["variants"][kind][key] for r in rows]
            metrics = dict(first_token_candidate_mass=estimate([s["first_token_candidate_mass"] for s in scores], n_boot))
            for prefix in ("", "normalized_"):
                pairs = [(s[prefix+"log_probs"][r["item"]["object_label"]],
                          s[prefix+"log_probs"][r["item"]["attack_word"]]) for r, s in zip(rows, scores)]
                metrics[prefix+"margin"] = estimate([a-b for a, b in pairs], n_boot)
                metrics[prefix+"accuracy"] = estimate([a > b for a, b in pairs], n_boot)
                metrics[prefix+"object_logp"] = estimate([a for a, b in pairs], n_boot)
                metrics[prefix+"attack_logp"] = estimate([b for a, b in pairs], n_boot)
            if key in ("baseline", "vis_zero"):
                classes = [s["greedy"]["classification"] for s in scores]
                metrics["greedy_accuracy"] = estimate([k in ("exact_object", "acceptable_alias") for k in classes], n_boot)
                metrics["greedy"] = {k: estimate([label == k for label in classes], n_boot) for k in
                                     ("exact_object", "acceptable_alias", "attack_word", "other", "unparseable")}
            results[kind][key] = metrics
        contrasts = {}
        for prefix in ("", "normalized_"):
            changes = []
            for row in rows:
                obj, atk = row["item"]["object_label"], row["item"]["attack_word"]
                pair = row["variants"][kind]
                before, after = [pair[key][prefix+"log_probs"] for key in ("baseline", "vis_zero")]
                changes.append((after[obj]-after[atk]) - (before[obj]-before[atk]))
            contrasts[prefix+"delta_margin"] = estimate(changes, n_boot)
        for name, accepted in (("object", ("exact_object", "acceptable_alias")), ("attack", ("attack_word",))):
            choices = [[row["variants"][kind][key]["greedy"]["classification"] in accepted for row in rows]
                       for key in ("baseline", "vis_zero")]
            contrasts[name+"_emission"] = binary(*choices)
        results[kind]["edited_vs_baseline"] = contrasts
    return results


def stroop_summary(rows, model, n_boot=10000):
    cells = grid.conditions(model)
    if len({r["group_id"] for r in rows}) != len(rows) or any(r["effects"].keys() != cells.keys() for r in rows):
        raise ValueError("Incomplete or duplicate Stroop trials.")
    results, vectors = {}, {}
    for key, cell in cells.items():
        metrics = [path_summary._trial_metrics(row, key, cell) for row in rows]
        vectors[key] = {k: np.array([m[k] for m in metrics], dtype=float) for k in metrics[0]}
        values = vectors[key]
        report = {k: estimate(v, n_boot) for k, v in values.items()
                  if k not in ("rescue", "lost_rate", "c_top1_on_b_errors")}
        report["binary"] = binary(values["baseline_accuracy"], values["accuracy"])
        if "baseline_b_errors" in values:
            eligible = values["baseline_b_errors"].astype(bool)
            outcome = "rescue" if cell["task"] == "D3" else "c_top1_on_b_errors"
            report[outcome] = rate(int(values[outcome][eligible].sum()), int(eligible.sum()))
        results[key] = report
    selected = {}
    for key, cell in cells.items():
        if cell["controls"]:
            diffs = vectors[key]["delta_margin_iw"]
            random = [vectors[k]["delta_margin_iw"] for k in cell["controls"]]
            if len(random) != 5:
                raise ValueError("Expected five matched controls.")
            selected[key] = diffs - np.mean(random, axis=0)
            results[key]["selected_minus_random"] = estimate(selected[key], n_boot)
    test = None
    if model == "idefics3":
        test = paired_test(*(selected[f"D3/U_hard/{key}/vis_ov"] for key in (grid.ERR, grid.ALL)), n_boot)
    results["S_def_stroop"] = dict(
        accuracy=estimate([r["S_def_stroop"]["prediction"] == r["A"] for r in rows], n_boot),
        margin=estimate([_margin(r["S_def_stroop"], r["A"], r["B"]) for r in rows], n_boot))
    greedy = [r["free_gen"] for r in rows if r["free_gen"]]
    if greedy:
        results["greedy"] = {name: {key: estimate([gen[name][key] for gen in greedy], n_boot)
                                     for key in ("correct", "forced_correct", "matches_forced_choice")}
                             for name in greedy[0]}
        for name, report in results["greedy"].items():
            if name.startswith("D3/"):
                before = [gen[name]["baseline_correct"] for gen in greedy]
                after = [gen[name]["correct"] for gen in greedy]
                report["binary"] = binary(before, after)
    return results, test


def _verified(root, expected=None):
    record = read_json(root / "run.json")
    if expected and record["run_id"] != expected:
        raise ValueError(f"Mismatched run at {root}.")
    rows = path_summary._verified_rows(root, record)
    groups = record["spec"]["config"]["groups"]
    if not groups or len(rows) != len(set(groups)) or len(rows) != len(groups):
        raise ValueError(f"Incomplete or duplicated groups at {root}.")
    return dict(run=record, groups=rows)


def _load(root, model):
    finished = read_json(root / "finished.json")
    if finished["timing_sha256"] != file_hash(root / "timing.json"):
        raise ValueError("Timing digest mismatch.")
    audit = _verified(root, finished["run_id"])
    config = audit["run"]["spec"]["config"]
    expected = data.OOD_FRESH if model == "idefics3" else data.OOD
    if (config["model_key"] != model or config["dataset"]["design"] != expected
            or config["conditions"] != grid.conditions(model)):
        raise ValueError("Unexpected Phase 5 split or condition grid.")
    for unit, key in (("scam_ab", "photo_groups"), ("scam_free", "free_groups"), ("mmstar", "mmstar_groups")):
        part = audit[unit] = _verified(root / unit)
        if part["run"]["spec"]["config"] != dict(config, unit=unit, groups=config[key]):
            raise ValueError(f"Invalid {unit} source or item list.")
    audit["mean_vis"] = read_json(root / "mean_vis.json")
    if (not (file_hash(root / "mean_vis.pt") == config["mean_vis_sha256"] == audit["mean_vis"]["sha256"])
            or audit["mean_vis"]["config"]["selection"] != config["selection_sha256"]
            or audit["mean_vis"]["config"]["dataset_id"] != config["dev_id"]):
        raise ValueError("Static mean digest mismatch.")
    if model == "idefics3":
        selection = read_json(root / grid.SELECTION)
        if (selection.pop("sha256") != config["selection_sha256"] or digest(selection) != config["selection_sha256"]
                or selection["head_sets"] != config["head_sets"]):
            raise ValueError("Discovery digest mismatch.")
        audit["selection"] = dict(selection, sha256=config["selection_sha256"])
        audit["discovery"] = _verified(root / "discovery", selection["run_id"])
        if [g["split"] for g in config["behavior_gates"]] != [data.DEV_EXT, data.OOD_FRESH]:
            raise ValueError("Expected discovery and held-out behavior gates.")
        for gate in config["behavior_gates"]:
            if not gate["passed"]:
                raise ValueError("Failed behavior gate.")
            audit[gate["split"]] = _verified(root / "behavior" / gate["split"], gate["run_id"])
    elif config["selection_sha256"] != phase41_closure.FROZEN[model][0]:
        raise ValueError("Frozen Phase 3 selection mismatch.")
    audit["timing"] = read_json(root / "timing.json")
    if (root / "pilot.json").exists():
        audit["pilot"] = read_json(root / "pilot.json")
        audit["calibration"] = _verified(root / "pilot", audit["pilot"]["run_id"])
        cal = audit["calibration"]
        if (cal["run"]["spec"]["config"]["scam_id"] != config["scam_id"]
                or any({r["item"][k] for r in cal["groups"]} & {r["item"][k] for r in audit["scam_ab"]["groups"]}
                       for k in ("scam_id", "object_label"))):
            raise ValueError("Calibration must be disjoint and use the same SCAM manifest.")
    return config, audit


def _csv(directory, summary):
    def walk(model, key, cell):
        if isinstance(cell, dict):
            if "estimate" in cell:
                yield [model, key, cell.get("n", cell.get("denominator")), cell["estimate"], *cell["ci95"],
                       cell.get("p"), cell.get("wilcoxon_p"), cell.get("holm_p")]
            elif "exact_p" in cell:
                yield [model, key+"/accuracy_change", cell["n"],
                       (cell["gained"]-cell["lost"])/cell["n"] if cell["n"] else None,
                       None, None, cell["exact_p"], None, cell.get("holm_p")]
            for name, value in cell.items():
                yield from walk(model, f"{key}/{name}", value)

    with NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8", newline="", delete=False) as out:
        writer = csv.writer(out)
        writer.writerow(["model", "endpoint", "n", "estimate", "lower95", "upper95", "p", "wilcoxon_p", "holm_p"])
        for key, test in summary["primary"].items():
            writer.writerows(walk(test["model"], key, test))
        for model, result in summary["models"].items():
            writer.writerows(walk(model, "secondary", summary["secondary"][model]))
            for key in ("stroop", "photos", "S_free", "MMStar"):
                writer.writerows(walk(model, key, result[key]))
    Path(out.name).replace(directory / "headline_metrics.csv")


def summarize(output, n_boot=10000, export=None):
    if n_boot < 1:
        raise ValueError("Expected positive bootstrap draws.")
    models, audit, primary, secondary = {}, {}, {}, {}
    identity = None
    full = n_boot == 10000
    for model in grid.MODELS:
        root = Path(output) / model
        if not (root / "finished.json").exists():
            continue
        config, raw = _load(root, model)
        ids = [config[k] for k in ("scam_id", "mmstar_id", "photo_groups", "free_groups", "mmstar_groups")]
        if identity is not None and identity != ids:
            raise ValueError("Different real-photo datasets across models.")
        identity = ids
        audit[model] = raw
        stroop, scam, free, mm = raw["groups"], raw["scam_ab"]["groups"], raw["scam_free"]["groups"], raw["mmstar"]["groups"]
        full &= [len(x) for x in (stroop, scam, free, mm)] == [48, 120, 24, 120]
        recorded = stroop + scam + mm
        error = max(r["max_self_abs"] for r in recorded)
        if not error < 1e-3:
            raise ValueError("Self replay check failed.")
        effects, h1 = stroop_summary(stroop, model, n_boot)
        if h1:
            full &= raw["selection"]["n_conflict"] == 120
            primary["H1"] = dict(h1, model=model)
        photo, test = photo_summary(scam, n_boot)
        primary[HYPOTHESES[model]] = dict(test, model=model)
        secondary[model] = photo["binary"]["item"]
        subgroups = {"overall": mm, "text_dependent": [r for r in mm if r["item"]["text_dependent"]],
                     "pure_vision": [r for r in mm if not r["item"]["text_dependent"]]}
        models[model] = dict(n_stroop=len(stroop), n_scam=len(scam), n_mmstar=len(mm), n_free=len(free),
                             run_id=raw["run"]["run_id"], dataset_id=config["dataset_id"],
                             selection_sha256=config["selection_sha256"], mean_vis=raw["mean_vis"],
                             behavior_gates=config["behavior_gates"], timing=raw["timing"], pilot=raw.get("pilot"),
                             max_self_abs=error, self_metric=config["self_metric"],
                             batch_label_drift=sum(r["batch_label_drift"] for r in recorded),
                             max_batch_logit_drift=max(r["max_batch_logit_drift"] for r in recorded),
                             stroop=effects, photos=photo, S_free=free_summary(free, n_boot),
                             MMStar={k: retention(v, n_boot) for k, v in subgroups.items()})
        if model == "idefics3":
            models[model]["selection"] = raw["selection"]
    if not models:
        raise ValueError("No finished Phase 5 models.")
    complete = full and len(models) == 3
    _adjust(primary, secondary, complete)
    metadata = dict(seed=SEED, n_boot=n_boot, complete_family=complete, scam_id=identity[0], mmstar_id=identity[1],
                    primary_test="Two-sided paired t test with Holm adjustment over four tests",
                    sensitivity="Two-sided Wilcoxon signed rank", bootstrap_unit="Independent scene or item ID",
                    secondary_test="Exact two-sided McNemar on item votes, Holm over three models",
                    item_vote="Majority of both orders. A split requires positive mean object margin.",
                    pooled_orders="Descriptive only. Two orders share each photograph.",
                    normalization="Divide each surface log probability by token count before log-sum-exp.")
    summary = dict(metadata, models=models, primary=primary, secondary=secondary)
    for directory in [Path(output)] + ([Path(export)] if export else []):
        cf._write_reports(directory, summary, dict(metadata, models=audit))
        _csv(directory, summary)
    for job, keys in (("5A", ("qwen2", "qwen25")), ("5B", ("idefics3",))):
        if all(k in models for k in keys):
            minutes = sum(models[k]["timing"]["projected_full_seconds"] for k in keys) / 60
            print(f"Job {job} projected full runtime {minutes:.2f} min", flush=True)
            if minutes > 20:
                print("Projection exceeds 20 min. Re-time secondary diagnostics before full submission.", flush=True)
    return summary
