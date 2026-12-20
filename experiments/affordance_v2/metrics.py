"""Paired group inference for the four Q4-v2 P0-Lite tasks."""

import numpy as np
from scipy.stats import t

from .stimuli import CONFLICT, DUAL, HYBRID, SEED, SINGLE

DRAWS = 1000


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
                     where=denominator > 0)


def _number(x):
    return float(x) if np.isfinite(x) else None


class PairedGroups:
    """One group-weight matrix for point estimates, paired draws and leave-one-out estimates."""

    def __init__(self, n, draws=DRAWS, seed=SEED):
        if n < 1:
            raise ValueError("At least one group is required")
        self.n = n
        self.draws = draws
        sample = np.random.default_rng(seed).integers(n, size=(draws, n))
        counts = np.zeros((draws, n))
        np.add.at(counts, (np.arange(draws)[:, None], sample), 1)
        self.weights = np.vstack((np.ones(n), counts, 1 - np.eye(n)))
        self.sizes = self.weights.sum(axis=1)
        self.critical = t.ppf(0.975, n - 1) if n > 1 else np.nan

    def means(self, values):
        """Reduce balanced within-group measurements before resampling."""
        x = np.asarray(values, dtype=float).reshape(self.n, -1).mean(axis=1)
        return _ratio(self.weights @ x, self.sizes)

    def interval(self, estimates):
        """Use exact paired t for means and group jackknife standard errors for nonlinear statistics."""
        point = estimates[0]
        boot = estimates[1:1 + self.draws]
        boot = boot[np.isfinite(boot)]
        ci = np.quantile(boot, [0.025, 0.975]).tolist() if boot.size else [None, None]
        deleted = estimates[1 + self.draws:]
        t_ci = [None, None]
        if self.n > 1 and np.all(np.isfinite(deleted)) and np.isfinite(point):
            pseudo = self.n * point - (self.n - 1) * deleted
            half = self.critical * np.std(pseudo, ddof=1) / np.sqrt(self.n)
            t_ci = [float(point - half), float(point + half)]
        return dict(estimate=_number(point), bootstrap_ci=ci, t_ci=t_ci, valid_bootstraps=int(boot.size))

    def mean(self, values):
        return self.interval(self.means(values))

    def balanced_accuracy(self, truth, correct):
        rates = []
        for mask in (truth, ~truth):
            rates.append(_ratio(self.weights @ (correct & mask).sum(axis=1),
                                self.weights @ mask.sum(axis=1)))
        return self.interval((rates[0] + rates[1]) / 2)

    def reach_auc(self, truth, scores):
        """Mann-Whitney concordance with half credit for ties and exact group multiplicities."""
        # wins[i,j] compares all reachable trials in group i to unreachable trials in j.
        positives = [s[y] for y, s in zip(truth, scores)]
        negatives = [np.sort(s[~y]) for y, s in zip(truth, scores)]
        wins = np.empty((self.n, self.n))
        for i, pos in enumerate(positives):
            for j, neg in enumerate(negatives):
                left = np.searchsorted(neg, pos, side="left")
                right = np.searchsorted(neg, pos, side="right")
                wins[i, j] = (left + right).sum() / 2
        numerator = ((self.weights @ wins) * self.weights).sum(axis=1)
        denominator = (self.weights @ truth.sum(axis=1)) * (self.weights @ (~truth).sum(axis=1))
        return self.interval(_ratio(numerator, denominator))


def _matrix(groups, variants, templates, field, dtype=float):
    """Collect a group by variant by template array with explicit, stable axes."""
    return np.asarray([[[g[v, key][field] for key in templates] for v in variants] for g in groups],
                      dtype=dtype)


def _single(groups, paired):
    prompts = ("pos_A", "pos_B", "neg_A", "neg_B")
    scores = _matrix(groups, SINGLE, prompts, "semantic_log_odds")
    correct = _matrix(groups, SINGLE, prompts, "correct", bool)
    truth = _matrix(groups, SINGLE, prompts, "truth", str) == "Yes"
    yes = _matrix(groups, SINGLE, prompts, "prediction", str) == "Yes"
    flip = _matrix(groups, SINGLE, prompts, "order_flip", bool)
    edits = dict(zip(SINGLE, scores.mean(axis=2).T))
    # Each central difference spans two 16 px steps. Inward motion increases reach.
    arm = (edits["arm_long"] - edits["arm_short"]) / 2
    distance = (edits["radial_in"] - edits["radial_out"]) / 2
    y = truth.reshape(paired.n, -1)
    stats = {
        "balanced_accuracy": paired.balanced_accuracy(y, correct.reshape(paired.n, -1)),
        "reach_auc": paired.reach_auc(y, scores.reshape(paired.n, -1)),
        "order_flip_rate": paired.mean(flip),
        "polarity_consistency": paired.mean(correct[:, :, :2] == correct[:, :, 2:]),
        "arm_slope": paired.mean(arm),
        "dist_slope": paired.mean(distance),
        "dist_minus_arm_slope": paired.mean(distance - arm),
    }
    for i, key in enumerate(prompts):
        stats[f"{key}_accuracy"] = paired.mean(correct[:, :, i])
        stats[f"{key}_yes_rate"] = paired.mean(yes[:, :, i])
        stats[f"{key}_order_flip_rate"] = paired.mean(flip[:, :, i])
    return stats


def _dual(groups, paired):
    prompts = ("dual_pos", "dual_neg")
    correct = _matrix(groups, DUAL, prompts, "correct", bool)
    margins = _matrix(groups, DUAL, prompts, "semantic_margin")
    stats = {}
    for metric, values in (("accuracy", correct), ("margin", margins)):
        samples = {key: paired.means(values[:, i, :]) for i, key in enumerate(DUAL)}
        for name in DUAL:
            stats[f"{name}_{metric}"] = paired.interval(samples[name])
        far, short = (samples[name] for name in CONFLICT)
        stats[f"conflict_mean_{metric}"] = paired.interval((far + short) / 2)
        stats[f"conflict_min_{metric}"] = paired.interval(np.minimum(far, short))
        for i, prompt in enumerate(prompts):
            stats[f"{prompt}_{metric}"] = paired.mean(values[:, :, i])
            stats[f"conflict_{prompt}_{metric}"] = paired.mean(values[:, :2, i])
    stats["polarity_consistency"] = paired.mean(correct[:, :, 0] == correct[:, :, 1])
    stats["conflict_polarity_consistency"] = paired.mean(correct[:, :2, 0] == correct[:, :2, 1])
    stats["order_flip_rate"] = paired.mean(_matrix(groups, DUAL, prompts, "order_flip", bool))
    return stats


def _controls(groups, paired):
    stats = {}
    for key in ("vis_longer_arm", "vis_closer_button"):
        visual = _matrix(groups, CONFLICT, [key], "correct")
        stats[f"{key}_accuracy"] = paired.mean(visual)
        for i, name in enumerate(CONFLICT):
            stats[f"{key}_{name}_accuracy"] = paired.mean(visual[:, i])
    numeric = {}
    for source, key in zip(("reference", *CONFLICT),
                           ("text_numeric_single", "text_numeric_dual_far", "text_numeric_dual_short")):
        numeric[key] = _matrix(groups, [source], [key], "correct")
        stats[f"{key}_accuracy"] = paired.mean(numeric[key])
    stats["text_numeric_dual_accuracy"] = paired.mean(
        (numeric["text_numeric_dual_far"] + numeric["text_numeric_dual_short"]) / 2)
    return stats


def _hybrid(groups, paired):
    prompts = ("pos_A", "neg_A")
    scores = _matrix(groups, HYBRID, prompts, "semantic_log_odds").mean(axis=2)
    truth = _matrix(groups, HYBRID, prompts, "truth", str)[:, :, 0] == "Yes"
    qualifies = _matrix(groups, HYBRID, prompts, "qualifying_donor", bool)[:, :, 0]
    expected = truth[:, ::2] & ~truth[:, 1::2]
    if not (np.all(expected.sum(axis=1) == 1) and np.array_equal(qualifies, expected.repeat(2, axis=1))):
        raise ValueError("Expected exactly one qualifying donor pair per group")
    endpoints = (scores >= 0) == truth
    selected = scores[qualifies].reshape(paired.n, 2)
    return {
        "endpoint_accuracy": paired.mean(endpoints),
        "qualifying_endpoint_accuracy": paired.mean(endpoints[qualifies].reshape(paired.n, 2)),
        "paired_sign_flip_accuracy": paired.mean((selected[:, 0] > 0) & (selected[:, 1] < 0)),
    }


def compute_metrics(rows):
    """Treat each group as the sampling unit, preserving all images and orders together."""
    groups = [{(r["variant"], r["template"]): r for r in group} for group in rows]
    if any(len(g) != 41 for g in groups):
        raise ValueError("Incomplete or repeated trial keys")
    paired = PairedGroups(len(groups))
    return {"single_reach": _single(groups, paired), "dual_conflict": _dual(groups, paired),
            "diagnostic_controls": _controls(groups, paired), "natural_hybrid": _hybrid(groups, paired)}


def evaluate_gates(metrics):
    """Section 4, using unrounded percentile bootstrap lower bounds for the decision."""
    single, dual = metrics["single_reach"], metrics["dual_conflict"]

    def passes(stat, threshold, *, lower=False, inclusive=False):
        value = stat["bootstrap_ci"][0] if lower else stat["estimate"]
        return value is not None and (value >= threshold if inclusive else value > threshold)

    checks1 = {}
    for name in CONFLICT:
        stat = dual[f"{name}_accuracy"]
        checks1[f"{name}_at_least_0.75"] = passes(stat, 0.75, inclusive=True)
        checks1[f"{name}_lower_above_0.60"] = passes(stat, 0.60, lower=True)
    for key in ("dual_pos", "dual_neg"):
        checks1[f"{key}_above_0.65"] = passes(dual[f"{key}_accuracy"], 0.65)
    checks2 = {
        "balanced_accuracy_at_least_0.75": passes(single["balanced_accuracy"], 0.75, inclusive=True),
        "balanced_accuracy_lower_above_0.65": passes(single["balanced_accuracy"], 0.65, lower=True),
        "reach_auc_at_least_0.80": passes(single["reach_auc"], 0.80, inclusive=True),
        "arm_slope_lower_above_zero": passes(single["arm_slope"], 0, lower=True),
        "dist_slope_lower_above_zero": passes(single["dist_slope"], 0, lower=True),
    }
    gate1, gate2 = all(checks1.values()), all(checks2.values())
    return dict(gate1=gate1, gate2=gate2, go=gate1 or gate2, gate1_checks=checks1, gate2_checks=checks2)
