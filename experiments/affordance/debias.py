"""Estimate image-dependent signal from existing Q4 train/dev logits."""

import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path

import numpy as np

from experiments.affordance.behavior import load_rows
from experiments.visual_binding.common import atomic_json


STATUS = "exploratory; train/dev only; not a gate; tests sealed"
SCORE_CLIP = 20
PAIR_METRICS = (
    "order_avg_auc", "order_avg_geometry_auc", "oof_balanced_accuracy",
    "n_unpaired_images", "n_threshold_fallback",
)


def score(row):
    c0, c1 = row["candidates"]
    nlp = row["normalized_log_probs"]
    difference = nlp[c0] - nlp[c1]
    if not math.isfinite(difference):
        raise ValueError("Non-finite score")
    return max(-SCORE_CLIP, min(SCORE_CLIP, difference))


def truth(row):
    judgment = row["judgment"]
    if judgment == "reach_pos":
        return int(row["reach"])
    if judgment == "reach_neg":
        return int(not row["reach"])
    if judgment == "position":
        return int(row["relative_side"] == "Left")
    if row["tie"]:
        raise ValueError("Cannot derive probe truth from a tied prediction")
    return int((row["prediction"] == row["candidates"][0]) == row["correct"])


def order(row):
    return row.get("order", "forward")


def _auc_stat(scores, labels, cells):
    """Cache score ties within cells for all weighted AUC evaluations.

    Cell IDs must be contiguous integers starting at zero. Invariance to per-cell offsets holds for
    offsets applied after clipping (or raw offsets that preserve the clipped order and ties).
    """
    ties, bins = np.unique(np.column_stack((cells, scores)), axis=0, return_inverse=True)
    bins = bins.ravel()
    bin_cells = ties[:, 0].astype(int)
    starts = np.r_[True, bin_cells[1:] != bin_cells[:-1]][:len(bin_cells)]

    def evaluate(weights):
        positive = np.bincount(bins[labels], weights[labels], minlength=len(bin_cells))
        negative = np.bincount(bins[~labels], weights[~labels], minlength=len(bin_cells))
        n_pos = np.bincount(bin_cells, positive)
        n_neg = np.bincount(bin_cells, negative)
        pairs = n_pos @ n_neg
        if not pairs:
            return None
        below = np.cumsum(negative) - negative
        # Each tied negative contributes half a win, equivalent to using midranks.
        wins = positive @ (below - below[starts][bin_cells] + negative / 2)
        return float(wins / pairs)

    return evaluate


def auc(pos_scores, neg_scores):
    if not len(pos_scores) or not len(neg_scores):
        return None
    scores = np.concatenate((pos_scores, neg_scores))
    labels = np.arange(len(scores)) < len(pos_scores)
    return _auc_stat(scores, labels, np.zeros(len(scores), dtype=int))(np.ones(len(scores)))


def pooled_auc(cells):
    wins = pairs = 0
    for positive, negative in cells:
        weight = len(positive) * len(negative)
        if weight:
            wins += weight * auc(positive, negative)
            pairs += weight
    return wins / pairs if pairs else None


def _cell_ids(keys):
    ids = {}
    return np.array([ids.setdefault(key, len(ids)) for key in keys], dtype=int)


def _balanced_accuracy(correct, labels, weights):
    totals = np.bincount(labels, weights, minlength=2)
    if not totals.all():
        return None
    return float(np.mean(np.bincount(labels, weights * correct, minlength=2) / totals))


def _matched_pairs(rows, labels):
    images = defaultdict(list)
    for i, row in enumerate(rows):
        images[row["group_id"], row["image_name"]].append(i)
    first, second, skipped = [], [], []
    for indices in images.values():
        if len(indices) != 2 or {order(rows[i]) for i in indices} != {"forward", "reverse"}:
            skipped.append(indices[0])
            continue
        i, j = indices
        assert labels[i] == labels[j], "Paired rows disagree on truth"
        first.append(i)
        second.append(j)
    return tuple(np.array(indices, dtype=int) for indices in (first, second, skipped))


def _oof_predictions(scores, labels, groups):
    thresholds = np.zeros(len(scores))
    fallback = np.zeros(len(scores), dtype=bool)
    for group in np.unique(groups):
        held_out = groups == group
        positive = scores[~held_out & labels]
        negative = scores[~held_out & ~labels]
        if len(positive) and len(negative):
            thresholds[held_out] = (positive.mean() + negative.mean()) / 2
        else:
            fallback[held_out] = True
    return scores > thresholds, fallback


def _midranks(values, weights):
    _, inverse = np.unique(values, return_inverse=True)
    inverse = inverse.ravel()
    counts = np.bincount(inverse, weights)
    return (np.cumsum(counts) - counts / 2)[inverse]


def _spearman(scores, margins, cells, weights, direction):
    keep = weights > 0
    scores, margins, cells, weights = scores[keep], margins[keep], cells[keep], weights[keep]
    totals = np.bincount(cells, weights)
    means = np.bincount(cells, weights * scores) / np.maximum(totals, 1)
    x = _midranks(direction * (scores - means[cells]), weights)
    y = _midranks(margins, weights)
    x -= np.average(x, weights=weights)
    y -= np.average(y, weights=weights)
    denominator = math.sqrt((weights @ (x * x)) * (weights @ (y * y)))
    return float((weights @ (x * y)) / denominator) if denominator else None


def _judgment_report(rows, groups, draws):
    judgment = rows[0]["judgment"]
    scores = np.array([score(row) for row in rows])
    labels = np.array([truth(row) for row in rows], dtype=bool)
    correct = np.array([row["prediction"] == row["candidates"][int(not label)]
                        for row, label in zip(rows, labels)])
    cells = _cell_ids((row["template"], order(row)) for row in rows)
    geometry = _cell_ids((c, row["cell"]) for c, row in zip(cells, rows))
    within = _auc_stat(scores, labels, cells)
    within_geometry = _auc_stat(scores, labels, geometry)

    paired = {order(row) for row in rows} == {"forward", "reverse"}
    if paired:
        first, second, skipped = _matched_pairs(rows, labels)
        averaged = (scores[first] + scores[second]) / 2
        pair_labels = labels[first]
        pair_auc = _auc_stat(averaged, pair_labels, np.zeros(len(first), dtype=int))
        pair_geometry = _auc_stat(
            averaged, pair_labels, _cell_ids(rows[i]["cell"] for i in first)
        )
        predictions, fallback = _oof_predictions(
            averaged, pair_labels, np.array([rows[i]["group_id"] for i in first])
        )
        pair_correct = predictions == pair_labels
    if judgment.startswith("reach_"):
        margins = np.array([row["m"] for row in rows])
        direction = 1 if judgment == "reach_pos" else -1
    if judgment == "position":
        disagree = np.array([row["half_disagrees"] for row in rows], dtype=bool)
        disagree_rows = [row for row in rows if row["half_disagrees"]]
        disagree_cells = _cell_ids((row["template"], order(row)) for row in disagree_rows)
        half_labels = np.array([row["image_half"] == "Left" for row in disagree_rows], dtype=bool)
        relative_auc = _auc_stat(scores[disagree], labels[disagree], disagree_cells)
        half_auc = _auc_stat(scores[disagree], half_labels, disagree_cells)

    def statistics(weights):
        result = {
            "n_rows": int(weights.sum()),
            "n_class_0": int(weights[~labels].sum()),
            "n_class_1": int(weights[labels].sum()),
            "raw_balanced_accuracy": _balanced_accuracy(correct, labels, weights),
            "within_cell_auc": within(weights),
            "within_geometry_auc": within_geometry(weights),
        }
        if paired:
            pair_weights = weights[first]
            result.update(zip(PAIR_METRICS, (
                pair_auc(pair_weights), pair_geometry(pair_weights),
                _balanced_accuracy(pair_correct, pair_labels, pair_weights),
                int(weights[skipped].sum()), int(pair_weights[fallback].sum()),
            )))
        else:
            result.update(dict.fromkeys(PAIR_METRICS))
        if judgment.startswith("reach_"):
            result["spearman_m"] = (
                _spearman(scores, margins, cells, weights, direction) if weights.any() else None
            )
        if judgment == "position":
            subset = weights[disagree]
            result.update(n_disagree_rows=int(subset.sum()),
                          disagree_auc_relative=relative_auc(subset),
                          disagree_auc_image_half=half_auc(subset))
        return result

    observed = statistics(np.ones(len(rows), dtype=int))
    samples = defaultdict(list)
    for draw in draws:
        for name, value in statistics(draw[groups]).items():
            if value is not None:
                samples[name].append(value)
    result = {
        name: {"estimate": value, "interval": np.percentile(samples[name], [2.5, 97.5]).tolist()
               if samples[name] else None, "n_valid_boot": len(samples[name])}
        for name, value in observed.items()
    }
    if not paired:
        result["order_avg_note"] = "single order"
    return result


def report(runs: dict[str, Path], n_boot=2000, seed=20261208) -> dict:
    result = {
        "status": STATUS,
        "config": {
            "n_boot": n_boot, "seed": seed, "score_clip": SCORE_CLIP,
            "bootstrap": "Resample groups with replacement within each geometry cell. "
                         "OOF predictions and threshold fallback flags are fixed from the original data. "
                         "Fallback counts are per image.",
        },
        "inputs": {}, "results": {},
    }
    for name, path in runs.items():
        rows = load_rows(Path(path))
        splits = sorted({row["split"] for row in rows})
        if set(splits) - {"train", "dev"}:
            raise ValueError(f"{name} contains a split outside train/dev: {splits}")
        result["inputs"][name] = {
            "path": str(path), "sha256": hashlib.sha256((Path(path) / "run.json").read_bytes()).hexdigest(),
            "n_rows": len(rows), "splits": splits,
        }
        keys = sorted({(row["cell"], row["group_id"]) for row in rows})
        group_ids = {key: i for i, key in enumerate(keys)}
        strata, judgments = defaultdict(list), defaultdict(list)
        for i, (cell, _) in enumerate(keys):
            strata[cell].append(i)
        for row in rows:
            judgments[row["judgment"]].append(row)
        rng = np.random.default_rng(seed)
        draws = np.zeros((n_boot, len(keys)), dtype=int)
        for stratum in strata.values():
            picked = rng.choice(stratum, size=(n_boot, len(stratum)))
            np.add.at(draws, (np.arange(n_boot)[:, None], picked), 1)
        result["results"][name] = {
            judgment: _judgment_report(subset, np.array([
                group_ids[row["cell"], row["group_id"]] for row in subset
            ]), draws)
            for judgment, subset in sorted(judgments.items())
        }
    return result


def markdown(result) -> str:
    def format_stat(stat, digits=3):
        if stat is None or stat["estimate"] is None:
            return "—"
        estimate = f'{stat["estimate"]:.{digits}f}'
        interval = stat["interval"]
        return f"{estimate} [{interval[0]:.{digits}f}, {interval[1]:.{digits}f}]" if interval else estimate

    metrics = ("raw_balanced_accuracy", "within_cell_auc", "within_geometry_auc",
               "order_avg_auc", "oof_balanced_accuracy", "spearman_m")
    lines = [result["status"], ""]
    for name, judgments in result["results"].items():
        lines += [f"## {name}", "",
                  "| Judgment | n | Raw bal. acc | Within-cell AUC | Within-geometry AUC | "
                  "Order-avg AUC | OOF debiased bal. acc | Spearman(m) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for judgment, stats in judgments.items():
            values = [judgment, str(stats["n_rows"]["estimate"])]
            values += [format_stat(stats.get(metric)) for metric in metrics]
            lines.append("| " + " | ".join(values) + " |")
        lines.append("")
        if "position" in judgments:
            position = judgments["position"]
            lines += ["| Position disagreement rows | Relative-side AUC | Image-half AUC |",
                      "| --- | --- | --- |", "| " + " | ".join([
                          str(position["n_disagree_rows"]["estimate"]),
                          format_stat(position["disagree_auc_relative"]),
                          format_stat(position["disagree_auc_image_half"]),
                      ]) + " |", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True).add_parser("report")
    command.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--n-boot", type=int, default=2000)
    command.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    runs = {}
    for spec in args.run:
        name, separator, path = spec.partition("=")
        if not separator or not name.strip() or not path.strip():
            command.error(f"expected NAME=DIR, got {spec!r}")
        if name in runs:
            command.error(f"duplicate run name: {name}")
        runs[name] = path
    if args.n_boot < 0:
        command.error("--n-boot must be nonnegative")
    result = report(runs, args.n_boot, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "debias_report.json", result)
    (args.output / "debias_report.md").write_text(markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
