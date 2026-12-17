"""CPU statistics and frozen dev thresholds for the Q4 behavior gate."""

import argparse
from collections import defaultdict
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from experiments.affordance.behavior import JUDGMENTS, OPTIONS, POLARITY, TEMPLATES, load_rows
from experiments.affordance.dataset import SPLITS, load_dataset
from experiments.visual_binding.common import atomic_json, read_json

CLIP = 20.0
# Group range widths. The endpoint slope is half the difference of two
# clipped margins, so it spans [-CLIP, CLIP] and has width 2*CLIP.
# a signed shift ranges from -2*CLIP to +2*CLIP. Accuracy uses split class weights.
RANGE_B = {"balanced_accuracy": lambda p: 1 / (2 * min(p, 1-p)),
           "slope": 2 * CLIP, "disagreement": 1, "arc_both_correct": 1,
           "arc_signed_shift": 4 * CLIP}
N_NULL = 2000
NULL_SEED = 20261211
FAMILIES = {"radial": ("reference", "radial_in", "radial_out"),
            "arm": ("reference", "arm_long", "arm_short")}
SLOT_DELTA = (0, 16, -16)
MIDLINE_BAND = 24.0
PROMPTS = [(j, t) for j in POLARITY for t in TEMPLATES]


def _beta_fraction(a, b, x):
    """Evaluate the incomplete beta continued fraction using modified Lentz iteration."""
    def safe(v):
        return v if abs(v) > 1e-300 else 1e-300

    c = 1.0
    d = 1 / safe(1 - (a + b) * x / (a + 1))
    result = d
    for m in range(1, 1000):
        k = a + 2 * m
        for term in (m * (b - m) * x / ((k - 1) * k),
                     -(a + m) * (a + b + m) * x / (k * (k + 1))):
            d = 1 / safe(1 + term * d)
            c = safe(1 + term / c)
            change = c * d
            result *= change
        if abs(change - 1) < 2e-14:
            return result
    raise ArithmeticError("Incomplete beta fraction failed to converge")


def t_ppf(p, df):
    """Invert the Student t tail using its regularized incomplete beta identity."""
    if not (0 < p < 1 and df > 0):
        raise ValueError("Expected an interior probability and positive degrees of freedom")
    if p <= 0.5:
        return 0.0 if p == 0.5 else -t_ppf(1 - p, df)
    a, b = df / 2, 0.5
    norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)

    def tail(t):
        x, y = df / (df + t*t), t*t / (df + t*t)
        front = math.exp(norm - a * math.log1p(t*t / df) + b * math.log(y))
        if x < (a + 1) / (a + b + 2):
            return front * _beta_fraction(a, b, x) / (2 * a)
        return (1 - front * _beta_fraction(b, a, y) / b) / 2

    lo, hi = 0.0, 1.0
    while tail(hi) > 1 - p:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if tail(mid) > 1 - p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def hoeffding(B, cell_counts):
    """Return the equal-cell Hoeffding half-width for a given group range width."""
    counts = np.asarray(cell_counts)
    if counts.size == 0 or np.any(counts <= 0):
        raise ValueError("All planned cells need positive counts")
    return B * math.sqrt(math.log(40) * np.sum(1 / counts) / (2 * counts.size**2))


def stratified(values_by_group, cell_of_group, n_cells=15, B=None, analytic_constant=False,
               planned_groups=None):
    cells = [[] for _ in range(n_cells)]
    for group, value in values_by_group.items():
        cell = cell_of_group[group]
        if not (0 <= cell < n_cells and math.isfinite(value)):
            raise ValueError("Invalid geometry cell or nonfinite group value")
        cells[cell].append(value)
    result = dict(estimate=None, interval=None, se=None, df=None, n_groups=len(values_by_group),
                  n_cells=sum(bool(c) for c in cells), zero_variance=False)
    if planned_groups is not None and set(values_by_group) != set(planned_groups):
        return dict(result, reason="missing groups")
    if not all(cells):
        return dict(result, reason="missing cells")
    theta = fmean(fmean(c) for c in cells)
    result["estimate"] = theta
    if any(len(c) == 1 for c in cells):
        return dict(result, reason="cell with one group")
    terms = [float(np.var(c, ddof=1)) / (len(c) * n_cells**2) if min(c) != max(c) else 0.
             for c in cells]
    variance = sum(terms)
    se = math.sqrt(variance)
    if not variance:
        result.update(se=se, zero_variance=True)
        if analytic_constant:
            return dict(result, interval=[theta, theta], reason="analytic constant")
        if B is None:
            return dict(result, reason="zero variance unresolved")
        width = hoeffding(B, list(map(len, cells)))
        return dict(result, interval=[theta-width, theta+width], reason="hoeffding")
    df = variance**2 / sum(v*v / (len(c)-1) for v, c in zip(terms, cells))
    width = t_ppf(0.975, df) * se
    return dict(result, interval=[theta-width, theta+width], se=se, df=df)


def planned_groups(split, disagreement=False):
    return [f"{split}_c{cell:02d}_r{rep}" for cell in range(15)
            for rep in range(SPLITS[split][1]) if not disagreement or rep % 2]


def read_identity(scores_dir):
    config = read_json(Path(scores_dir) / "run.json")["spec"]["config"]
    keys = ("dataset_id", "wording", "schedule", "prompt_spec_sha256", "order_assignment_sha256",
            "split_hashes")
    return {**{k: config.get(k) for k in keys},
            **{k: v for k, v in config.items() if "variant" in k or k == "rendering"}}


def _index(rows, planned=None):
    if len({r["split"] for r in rows}) != 1:
        raise ValueError("Expected rows from exactly one nonempty split")
    groups, cells = defaultdict(dict), {}
    for r in rows:
        g = r["group_id"]
        key = (r["image_name"], r["judgment"], r["template"])
        if key in groups[g]:
            raise ValueError(f"Duplicate trial for {g}: {key}")
        groups[g][key] = r
        cells[g] = r["cell"]
    return ({g: groups[g] for g in sorted(groups)}, cells,
            planned is not None and set(groups) != set(planned))


def _reach(groups):
    # Array axes are group, family slot, and prompt. Align predictions to reach truth.
    families = {}
    for family, names in FAMILIES.items():
        trials = [[[group[name, j, t] for j, t in PROMPTS] for name in names]
                  for group in groups.values()]
        truth = np.array([[slot[0]["reach"] for slot in g] for g in trials], dtype=bool)
        pred = np.array([[[(r["prediction"] == "yes") == (r["polarity"] == 1)
                           for r in slot] for slot in g] for g in trials])
        margins = np.clip([[[r["aligned_margin"] for r in slot] for slot in g]
                           for g in trials], -CLIP, CLIP)
        # Subtracting the reference m/16 gives the same centered OLS regressor.
        x = np.array(SLOT_DELTA) / 16
        p = truth.mean()
        families[family] = truth, pred, margins, x, p
    return families


def _family_values(data, order):
    truth, predictions, margins, x, p = data
    labels = truth[:, order, None]
    accuracy = np.mean((predictions == labels) / (2 * np.where(labels, p, 1-p)), axis=(1, 2))
    slopes = np.einsum("gsp,s->gp", margins, x[list(order)]) / np.dot(x, x)
    return accuracy, slopes


def _position(groups):
    disagreement, endpoints, shifts = {}, {}, {}
    for g, group in groups.items():
        selected = [r["correct"] for r in group.values()
                    if r["judgment"] == "position" and r["half_disagrees"]]
        if selected:
            disagreement[g] = fmean(selected)
        pairs = [(group["reference", "position", t], group["arc", "position", t])
                 for t in TEMPLATES]
        endpoints[g] = fmean(a["correct"] and b["correct"] for a, b in pairs)
        shifts[g] = fmean((1 if b["answer"] == "left" else -1) *
                          (np.clip(b["margin"], -CLIP, CLIP) - np.clip(a["margin"], -CLIP, CLIP))
                          for a, b in pairs)
    return disagreement, endpoints, shifts


def _observed(groups, cells, split):
    planned = planned_groups(split)

    def estimate(values, B):
        return stratified(dict(zip(groups, values, strict=True)), cells, B=B, planned_groups=planned)

    balanced, slopes, signed, frequencies = {}, {}, {}, {}
    family_accuracy = []
    for family, data in _reach(groups).items():
        accuracy, prompt_slopes = _family_values(data, (0, 1, 2))
        family_accuracy.append(accuracy)
        balanced[family] = estimate(accuracy, RANGE_B["balanced_accuracy"](data[-1]))
        frequencies[family] = {"true": float(data[-1]), "false": float(1-data[-1])}
        primary = prompt_slopes.mean(axis=1)
        slopes[family] = {"primary": estimate(primary, RANGE_B["slope"]), "by_prompt": {
            j: {t: estimate(prompt_slopes[:, PROMPTS.index((j, t))], RANGE_B["slope"]) for t in TEMPLATES}
            for j in POLARITY}}
        signed[family] = {}
        for negative, label in ((True, "negative"), (False, "nonnegative")):
            by_cell = defaultdict(list)
            for g, value in zip(groups, primary):
                if (groups[g]["reference", "reach_pos", "A"]["m"] < 0) == negative:
                    by_cell[cells[g]].append(value)
            signed[family][label] = fmean(map(fmean, by_cell.values())) if by_cell else None
    primary_width = fmean(RANGE_B["balanced_accuracy"](v["true"]) for v in frequencies.values())
    balanced["primary"] = estimate(np.mean(family_accuracy, axis=0), primary_width)
    pos = {key: stratified(values, cells, B=RANGE_B[key],
                           planned_groups=planned_groups(split, disagreement=(key == "disagreement")))
           for key, values in zip(
        ("disagreement", "arc_both_correct", "arc_signed_shift"), _position(groups))}
    return dict(balanced_accuracy=balanced, class_frequency=frequencies, slopes=slopes,
                signed_slopes=signed, position=pos)


def _rate(rows):
    return dict(trials=len(rows), groups=len({r["group_id"] for r in rows}),
                accuracy=fmean(r["correct"] for r in rows) if rows else None)


def order_effects(rows):
    bins = defaultdict(list)
    for row in rows:
        j = row["judgment"]
        truth = row["reach"] if j in POLARITY else row["answer"]
        bins[j, row["template"], truth, row.get("order", "forward")].append(row)
    return [dict(judgment=j, template=t, truth=truth, order=order, n=len(rs),
                 accuracy=fmean(r["correct"] for r in rs),
                 first_listed_frequency=fmean(r["prediction"] == r.get("first_listed", OPTIONS[j][0])
                                              for r in rs))
            for (j, t, truth, order), rs in sorted(bins.items())]


def _baselines(groups, manifest_groups):
    results = {}
    for rule in ("image_half", "button_only"):
        strata = {"disagreement": [], "other": [], "arc_pairs": []}
        for g, group in groups.items():
            scores = {}
            for name in sorted({key[0] for key in group}):
                spec = manifest_groups[g]["images"][name]
                answer = spec["image_half"].lower()
                if rule == "button_only" and abs(spec["button"][0] - 224) < MIDLINE_BAND:
                    answer = "right" if answer == "left" else "left"
                scores[name] = answer == spec["relative_side"].lower()
                strata["disagreement" if spec["half_disagrees"] else "other"].append(scores[name])
            strata["arc_pairs"].append(scores["arc"] and scores["reference"])
        results[rule] = {k: dict(count=len(v), accuracy=fmean(v) if v else None)
                         for k, v in strata.items()}
    return results


def summarize(rows, manifest):
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    specs = {g["group_id"]: g for g in manifest["groups"]}
    result = {}
    for split, trials in by_split.items():
        groups, cells, missing = _index(trials, planned_groups(split))
        if missing:
            result[split] = dict(estimate=None, interval=None, reason="missing groups")
            continue
        stats = _observed(groups, cells, split)
        stats["order_effects"] = order_effects(trials)
        masses = [r["candidate_mass"] for r in trials if "candidate_mass" in r]
        if masses:
            stats["candidate_mass"] = dict(minimum=min(masses), median=float(np.median(masses)))
        stats["denominators"] = dict(groups=len(groups), rows=len(trials), exclusions=0,
                                     ties=sum(r.get("tie", r["margin"] == 0) for r in trials))
        stats["accuracy"] = {j: {t: _rate([r for r in trials if (r["judgment"], r["template"])
                                                  == (j, t)]) for t in TEMPLATES} for j in JUDGMENTS}
        stats["by_margin"] = {}
        for j in POLARITY:
            bins = defaultdict(list)
            for r in trials:
                if r["judgment"] == j:
                    bins[r["m"]].append(r)
            stats["by_margin"][j] = {str(m): dict(_rate(rs), p_yes=fmean(r["prediction"] == "yes"
                                                                         for r in rs),
                                                   mean_p_yes=fmean(math.exp(r["normalized_log_probs"]["yes"])
                                                                    for r in rs)
                                                   if all("normalized_log_probs" in r for r in rs) else None)
                                     for m, rs in sorted(bins.items())}
        stats["position"]["by_template"] = {t: {label: _rate([
            r for r in trials if r["judgment"] == "position" and r["template"] == t
            and r["half_disagrees"] == flag]) for flag, label in ((True, "disagreement"),
                                                                  (False, "other"))}
                                             for t in TEMPLATES}
        stats["position"]["baselines"] = _baselines(groups, specs)
        stats["rotation"] = _rate([r for r in trials if r["image_name"] == "rotation"
                                   and r["judgment"] in POLARITY])
        pairs = [(g["reference", j, t], g["rotation", j, t]) for g in groups.values() for j, t in PROMPTS]
        stats["rotation"].update(pairs=len(pairs), both_correct=fmean(a["correct"] and b["correct"] for a, b in pairs),
                                 agree=fmean(a["prediction"] == b["prediction"] for a, b in pairs))
        result[split] = stats
    return result


def _point_samples(samples, ids, cells):
    """Apply the stratified point estimator to each row of null replicates."""
    labels = np.array([cells[g] for g in ids])
    if set(labels) != set(range(15)):
        raise ValueError("Calibration requires observations in all 15 cells")
    return np.mean([samples[:, labels == c].mean(axis=1) for c in range(15)], axis=0)


def calibrate(rows_dev, identity=None, seed=NULL_SEED, n_null=N_NULL):
    if not rows_dev or any(r["split"] != "dev" for r in rows_dev):
        raise ValueError("Calibration requires dev rows only")
    groups, cells, missing = _index(rows_dev, planned_groups("dev"))
    if missing or set(_position(groups)[0]) != set(planned_groups("dev", disagreement=True)):
        raise ValueError("Cannot calibrate: missing groups")
    observed = _observed(groups, cells, "dev")
    rng = np.random.default_rng(seed)
    orders = list(permutations(range(3)))
    choices = rng.integers(len(orders), size=(n_null, len(groups)))
    columns = np.arange(len(groups))
    accuracies, samples = [], {}
    for family, data in _reach(groups).items():
        # Cache the six possible within-group results before gathering replicates.
        acc, slopes = zip(*[_family_values(data, order) for order in orders])
        accuracies.append(np.asarray(acc)[choices, columns])
        draws = np.asarray(slopes).mean(axis=2)[choices, columns]
        samples[family] = _point_samples(draws, groups, cells)
    samples["accuracy"] = _point_samples(np.mean(accuracies, axis=0), groups, cells)
    disagreement = _position(groups)[0]
    values = np.array(list(disagreement.values()))
    flips = rng.integers(2, size=(n_null, len(values)))
    samples["position"] = _point_samples(np.where(flips, 1-values, values), disagreement, cells)
    quantiles = {k: {f"q{q}": float(np.percentile(v, q)) for q in (5, 50, 95, 99)}
                 for k, v in samples.items()}
    return dict(identity=identity, observed=observed, null_quantiles=quantiles, seed=seed, n_null=n_null,
                accuracy_floor=max(0.5, quantiles["accuracy"]["q95"]),
                slope_floor={f: max(0., quantiles[f]["q95"]) for f in FAMILIES},
                position_floor=max(0.5, quantiles["position"]["q95"]))


def gate(rows_split, calibration, identity=None):
    frozen = calibration.get("identity") or {}
    identity = identity or {}
    # Order assignment digests bind the actual groups and therefore vary by split.
    for key in (frozen.keys() | identity.keys()) - {"dataset_id", "order_assignment_sha256", "split_hashes"}:
        if frozen.get(key) != identity.get(key):
            raise ValueError(f"Calibration identity mismatch for {key}")
    old, new = frozen.get("split_hashes") or {}, identity.get("split_hashes") or {}
    if (frozen.get("dataset_id") != identity.get("dataset_id") or
            any(old[k] != new[k] for k in old.keys() & new.keys())):
        raise ValueError("Calibration dataset identity mismatch")
    split = rows_split[0]["split"] if rows_split else None
    if split is None:
        return dict(reach_pass=None, position_pass=None, reach_reason="missing groups", position_reason="missing groups")
    groups, cells, missing = _index(rows_split, planned_groups(split))
    if missing:
        return dict(split=split, reach_pass=None, position_pass=None, reach_reason="missing groups",
                    position_reason="missing groups")
    stats = _observed(groups, cells, split)
    reach = [(stats["balanced_accuracy"]["primary"], calibration["accuracy_floor"])]
    reach.extend((stats["slopes"][f]["primary"], calibration["slope_floor"][f]) for f in FAMILIES)
    position = [(stats["position"]["disagreement"], calibration["position_floor"]),
                (stats["position"]["arc_signed_shift"], 0)]
    prompts = [stats["slopes"][f]["by_prompt"][j][t] for f in FAMILIES for j, t in PROMPTS]
    for name, checks in (("reach", reach), ("position", position)):
        estimates = [s for s, floor in checks] + (prompts if name == "reach" else [])
        reasons = sorted({s["reason"] for s in estimates if s["interval"] is None})
        passed = all(s["interval"][0] > floor for s, floor in checks) if not reasons else None
        if passed and name == "reach":
            passed = all(s["estimate"] > 0 for s in prompts)
        stats[name + "_pass"] = passed
        if reasons:
            stats[name + "_reason"] = ", ".join(reasons)
    stats["floors"] = {k: calibration[k] for k in ("accuracy_floor", "slope_floor", "position_floor")}
    stats["split"] = rows_split[0]["split"]
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("summarize", "calibrate", "gate"):
        command = commands.add_parser(name)
        command.add_argument("--scores", type=Path, required=True)
        command.add_argument("--output", type=Path)
        if name == "summarize":
            command.add_argument("--data", type=Path, required=True)
        if name == "gate":
            command.add_argument("--split", required=True)
            command.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "gate" and args.split == "dev":
        parser.error("The gate requires a split other than dev")
    rows = load_rows(args.scores)
    if args.command == "summarize":
        result = summarize(rows, load_dataset(args.data, verify_images=False))
        filename = "phase0_summary.json"
    elif args.command == "calibrate":
        result = calibrate([r for r in rows if r["split"] == "dev"], read_identity(args.scores))
        filename = "phase0_calibration.json"
    else:
        result = gate([r for r in rows if r["split"] == args.split],
                      json.loads(args.calibration.read_text(encoding="utf-8")), read_identity(args.scores))
        filename = f"phase0_gate_{args.split}.json"
    atomic_json(args.output or args.scores / filename, result)


if __name__ == "__main__":
    main()
