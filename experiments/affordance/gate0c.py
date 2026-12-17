"""Phase 0c order-debiased behavior gate: dev statistics, permutation floors and test decisions.

Implements the "Phase 0c: order-debiased behavior gate" section of
docs/experiments/2026-12-07-q4-affordance.md. Dev runs calibrate floors; test runs are evaluated only
against a frozen floors file. The Student coverage audit and the Hoeffding fallback are not implemented
here and are reported as pending; no test decision is issued while they are pending.
"""

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import itertools
import math
from pathlib import Path

import numpy as np
from scipy import stats

from experiments.affordance import behavior, dataset
from experiments.affordance.behavior import PRIMARY_IMAGES, load_rows
from experiments.affordance.debias import SCORE_CLIP, score as clipped_score
from experiments.visual_binding.common import atomic_json, digest, file_hash, read_json


NULL_SEED = 20261211
N_DRAWS = 2000
N_VALIDATION_LAYOUTS = 10_000
REACH_TEMPLATES = (("reach_pos", "A"), ("reach_pos", "B"), ("reach_neg", "A"), ("reach_neg", "B"))
POSITION_TEMPLATES = ("A", "B")
# Endpoint slots ordered by margin (m0 - 16, m0, m0 + 16); both families share the margin vector.
FAMILIES = {"radial": ("radial_out", "reference", "radial_in"), "arm": ("arm_short", "reference", "arm_long")}
SLOT_OFFSETS = np.array([-16.0, 0.0, 16.0])
PERMUTATIONS = np.array(list(itertools.permutations(range(3))))
PROBE_LABELS = {"probe_button_half": "left", "probe_base_half": "left", "probe_vertical": "above"}
STATUS = "Phase 0c gate; coverage audit and Hoeffding fallback pending"


# ----------------------------------------------------------------------------- pairing


def paired_scores(rows, expect_judgments=None):
    """Return {(group, image, judgment, template): record} with the order-averaged clipped score.

    Fails closed unless every key has exactly one forward and one reverse row with identical stem,
    candidates and analytic answer. Scores are oriented to the canonical first candidate.
    """
    buckets = defaultdict(dict)
    for row in rows:
        key = (row["group_id"], row["image_name"], row["judgment"], row["template"])
        order = row.get("order")
        if order not in ("forward", "reverse"):
            raise ValueError(f"Row without a listing order: {key}")
        if order in buckets[key]:
            raise ValueError(f"Duplicate {order} row: {key}")
        buckets[key][order] = row
    paired = {}
    clipped = 0
    for key, orders in buckets.items():
        if set(orders) != {"forward", "reverse"}:
            raise ValueError(f"Missing listing order for {key}")
        forward, reverse = orders["forward"], orders["reverse"]
        stem = [r["prompt"].rsplit(" Answer ", 1)[0] for r in (forward, reverse)]
        if stem[0] != stem[1] or forward["candidates"] != reverse["candidates"] or forward["answer"] != reverse["answer"]:
            raise ValueError(f"Order pair disagrees on stem, candidates or answer: {key}")
        values = [clipped_score(r) for r in (forward, reverse)]
        clipped += sum(abs(v) >= SCORE_CLIP for v in values)
        paired[key] = dict(forward, mbar=float(np.mean(values)), m_forward=values[0], m_reverse=values[1])
    if expect_judgments is not None and {k[2] for k in paired} != set(expect_judgments):
        raise ValueError(f"Expected judgments {sorted(expect_judgments)}, got {sorted({k[2] for k in paired})}")
    return paired, clipped


# ----------------------------------------------------------------------------- AUC helpers


def _cell_pair_auc(scores, labels, weights, cells):
    """Pooled within-cell midrank AUC; labels may carry a leading draw axis.

    scores: (n,), labels: (..., n) bool, weights: (n,), cells: (n,) int. Returns (...,) AUC and pair weight.
    """
    same = cells[:, None] == cells[None, :]
    cmp = (scores[:, None] > scores[None, :]) + 0.5 * (scores[:, None] == scores[None, :])
    w = weights[:, None] * weights[None, :] * same
    pos = labels.astype(float)
    neg = 1.0 - pos
    num = np.einsum("...i,ij,...j->...", pos, w * cmp, neg)
    den = np.einsum("...i,ij,...j->...", pos, w, neg)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), den


def _midrank_auc_draws(scores, labels):
    """Unstratified midrank AUC for many label vectors at once (labels: (D, n) bool)."""
    ranks = stats.rankdata(scores)
    n_pos = labels.sum(axis=1)
    n_neg = labels.shape[1] - n_pos
    with np.errstate(invalid="ignore", divide="ignore"):
        result = (labels @ ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return np.where((n_pos > 0) & (n_neg > 0), result, np.nan)


def _jackknife_stratum_variance(values, bounded=False):
    values = np.asarray(values)
    if not bounded:
        return values.var(axis=-1) * (values.shape[-1] - 1)
    # Bounded [0, 1] statistics (AUCs) only: weighted deletion estimates of an exactly degenerate AUC can differ by
    # roundoff. Treat a spread within 1e-12 times max(1, max(abs(values))) as constant within this stratum.
    scale = np.maximum(1., np.max(np.abs(values), axis=-1))
    constant = np.ptp(values, axis=-1) <= 1e-12 * scale
    return np.where(constant, 0., values.var(axis=-1) * (values.shape[-1] - 1))


def _student_interval(estimate, replicates, strata, bounded=False):
    """Stratified delete-one-group jackknife with a two-sided 95% Student interval.

    Combine cell variance contributions with Welch-Satterthwaite degrees of freedom.
    """
    interval = dict(estimate=estimate, lower=None, upper=None, se=None, df=None, available=False,
                    provisional=True, pending="coverage audit")
    if estimate is None or not np.isfinite(estimate) or not replicates:
        return interval
    by_cell = defaultdict(list)
    for group, value in replicates.items():
        by_cell[strata[group]].append(value)
    contributions = []
    denominator = 0.0
    for values in by_cell.values():
        n = len(values)
        if n < 2 or not np.all(np.isfinite(values)):
            return interval
        v = float(_jackknife_stratum_variance(values, bounded))
        contributions.append(v)
        denominator += v ** 2 / (n - 1)
    variance = sum(contributions)
    if variance == 0:
        return dict(interval, zero_variance=True)
    df = variance ** 2 / denominator
    se = math.sqrt(variance)
    half = float(stats.t.ppf(0.975, df)) * se
    return dict(interval, lower=estimate - half, upper=estimate + half, se=se, df=df, available=True)


def composite_interval(interval, kappa, hoeffding_half, method):
    """Apply the frozen width rule to a scalar jackknife result."""
    estimate = interval.get("estimate")
    if estimate is None or not math.isfinite(estimate):
        raise ValueError("A finite estimate is required")
    if method not in ("student", "hoeffding"):
        raise ValueError("Unknown interval method")
    half = hoeffding_half
    used = "hoeffding"
    if method == "student" and interval["available"] and not interval.get("zero_variance"):
        width = interval["upper"] - estimate
        if math.isfinite(width) and width > 0:
            half = kappa * width
            used = "student"
    return dict(lower=estimate - half, upper=estimate + half, method_used=used, kappa=kappa)


def load_frozen_methods(path, expected_sha256):
    """Read a hash-pinned Phase 0c v2 freeze."""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"Missing frozen audit file {path}") from exc
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Frozen audit SHA-256 mismatch")
    audit = json.loads(raw)
    if audit.get("version") != 2 or audit.get("run_type") != "freeze":
        raise ValueError("Expected a v2 freeze run")
    methods = {}
    for name in ("reach_auc", *("reach_slope_" + f for f in FAMILIES), *PROBE_LABELS, "pin_relative"):
        try:
            choice = audit["final_methods"][name]
            method, kappa = choice["method"], choice["kappa"]
            widths = {s: audit["hoeffding_half"][name][s] for s in ("test_iid", "test_shift")}
            valid = ((method == "student" and math.isfinite(kappa) and kappa >= 1)
                     or (method == "hoeffding" and kappa is None))
            if not valid or not all(math.isfinite(w) and w > 0 for w in widths.values()):
                raise ValueError(f"Invalid frozen interval for {name}")
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Missing or invalid frozen interval for {name}") from exc
        methods[name] = dict(method=method, kappa=kappa, hoeffding_half=widths)
    return methods


def _jackknife(statistic, groups, cells):
    """Delete each group; retained groups of its cell are reweighted to the original cell total.

    statistic(weights_by_group) -> float. Only groups listed in `groups` are deleted.
    """
    counts = defaultdict(int)
    for g in groups:
        counts[cells[g]] += 1
    replicates = {}
    for g in groups:
        c = cells[g]
        if counts[c] < 2:
            return None
        weights = {h: (counts[c] / (counts[c] - 1) if cells[h] == c else 1.0) for h in groups if h != g}
        weights[g] = 0.0
        replicates[g] = statistic(weights)
    return replicates


# ----------------------------------------------------------------------------- reach


def reach_table(paired, groups):
    """Arrays for the reach estimands: S (F, T, G, 3), margins (G, 3), cells (G,)."""
    group_ids = [g["group_id"] for g in groups]
    S = np.zeros((len(FAMILIES), len(REACH_TEMPLATES), len(groups), 3))
    margins = np.zeros((len(groups), 3))
    for gi, group in enumerate(groups):
        for fi, names in enumerate(FAMILIES.values()):
            ms = [group["images"][name]["m"] for name in names]
            if not np.allclose(np.array(ms) - group["m0"], SLOT_OFFSETS):
                raise ValueError(f"Unexpected endpoint margins for {group['group_id']}: {ms}")
            margins[gi] = ms
            for ti, (judgment, template) in enumerate(REACH_TEMPLATES):
                for si, name in enumerate(names):
                    record = paired[group["group_id"], name, judgment, template]
                    S[fi, ti, gi, si] = record["polarity"] * record["mbar"]
    return S, margins, np.array([g["cell"] for g in groups]), group_ids


def _reach_statistics(S, margins, cells, labels=None, x=None, group_weights=None):
    """Return (auc_by_ft, overall_auc, slope_by_ft, slope_by_family); supports a leading draw axis.

    labels: (..., G, 3) bool; x: (..., G, 3) margin / 16; group_weights: (G,).
    """
    F, T, G, _ = S.shape
    if labels is None:
        labels = margins >= 0
    if x is None:
        x = margins / 16.0
    w = np.ones(G) if group_weights is None else np.asarray(group_weights, float)
    unit_cells = np.repeat(cells, 3)
    unit_w = np.repeat(w, 3)
    flat_labels = labels.reshape(labels.shape[:-2] + (G * 3,))
    auc = np.zeros(labels.shape[:-2] + (F, T))
    for fi in range(F):
        for ti in range(T):
            auc[..., fi, ti], _ = _cell_pair_auc(S[fi, ti].ravel(), flat_labels, unit_w, unit_cells)
    overall = np.nanmean(np.nanmean(auc, axis=-1), axis=-1)
    xc = x - x.mean(axis=-1, keepdims=True)
    denom = (xc ** 2).sum(axis=-1)  # (..., G)
    # slopes (..., F, T, G)
    slopes = np.einsum("...gs,ftgs->...ftg", xc, S - S.mean(axis=-1, keepdims=True)) / denom[..., None, None, :]
    # average groups within cell (weighted), then cells equally
    cell_ids = np.unique(cells)
    member = (cells[None, :] == cell_ids[:, None]) * w[None, :]  # (C, G)
    cell_means = np.einsum("...ftg,cg->...ftc", slopes, member) / member.sum(axis=1)
    slope_ft = cell_means.mean(axis=-1)
    slope_f = slope_ft.mean(axis=-1)
    return auc, overall, slope_ft, slope_f


def reach_analysis(paired, groups, n_draws=N_DRAWS, seed=NULL_SEED):
    S, margins, cells, group_ids = reach_table(paired, groups)
    auc_ft, auc, slope_ft, slope_f = _reach_statistics(S, margins, cells)
    rng = np.random.default_rng([seed, 1])
    picks = rng.integers(len(PERMUTATIONS), size=(n_draws, len(groups)))
    perm = PERMUTATIONS[picks]  # (D, G, 3): slot s receives margin index perm[s]
    permuted = np.take_along_axis(np.broadcast_to(margins, perm.shape), perm, axis=-1)
    _, null_auc, _, null_slope_f = _reach_statistics(S, margins, cells, labels=permuted >= 0, x=permuted / 16.0)
    floors = {"auc": max(0.5, float(np.quantile(null_auc, 0.95)))}
    for fi, family in enumerate(FAMILIES):
        floors[f"slope_{family}"] = max(0.0, float(np.quantile(null_slope_f[:, fi], 0.95)))

    cell_of = dict(zip(group_ids, cells.tolist()))
    two_class = {c for c in np.unique(cells) if (margins[cells == c] >= 0).any() and (margins[cells == c] < 0).any()}
    auc_groups = [g for g, c in zip(group_ids, cells) if c in two_class]

    def stat(index, which):
        def evaluate(weights):
            gw = np.array([weights.get(g, 1.0) for g in group_ids])
            _, a, _, sf = _reach_statistics(S, margins, cells, group_weights=gw)
            return float(a) if which == "auc" else float(sf[index])
        return evaluate

    intervals = {"auc": _student_interval(float(auc), _jackknife(stat(None, "auc"), auc_groups, cell_of), cell_of, bounded=True)}
    for fi, family in enumerate(FAMILIES):
        reps = _jackknife(stat(fi, "slope"), group_ids, cell_of)
        intervals[f"slope_{family}"] = _student_interval(float(slope_f[fi]), reps, cell_of)
    pairs = {}
    for fi, family in enumerate(FAMILIES):
        for ti, (j, t) in enumerate(REACH_TEMPLATES):
            _, den = _cell_pair_auc(S[fi, ti].ravel(), (margins >= 0).ravel(), np.ones(len(groups) * 3),
                                    np.repeat(cells, 3))
            pairs[f"{family}/{j}/{t}"] = int(den)
    return {
        "auc_by_family_template": {f"{fam}/{j}/{t}": float(auc_ft[fi, ti]) for fi, fam in enumerate(FAMILIES)
                                   for ti, (j, t) in enumerate(REACH_TEMPLATES)},
        "slope_by_family_template": {f"{fam}/{j}/{t}": float(slope_ft[fi, ti]) for fi, fam in enumerate(FAMILIES)
                                     for ti, (j, t) in enumerate(REACH_TEMPLATES)},
        "comparable_pairs": pairs, "auc_cells": sorted(int(c) for c in two_class), "auc_groups": len(auc_groups),
        "intervals": intervals, "floors": floors,
        "null_quantiles": {"auc_q95": float(np.quantile(null_auc, 0.95)),
                           **{f"slope_{f}_q95": float(np.quantile(null_slope_f[:, i], 0.95))
                              for i, f in enumerate(FAMILIES)}},
    }


# ----------------------------------------------------------------------------- geometry samplers


def _oriented(group, orientation):
    sx, sy = orientation
    offset = group["offset"]
    if group["disagree"]:
        offset = [-sx * abs(offset[0]), offset[1]]
    return dict(group, sx=int(sx), sy=int(sy), offset=offset)


def _variants(g, phi, hybrids=False):
    length, distance, side = g["L0"], g["d0"], g["sx"]
    edit = dataset.EDIT
    yield "reference", (length, distance, side, phi)
    yield "radial_in", (length, distance - edit, side, phi)
    yield "radial_out", (length, distance + edit, side, phi)
    yield "arm_long", (length + edit, distance, side, phi)
    yield "arm_short", (length - edit, distance, side, phi)
    yield "arc", (length, distance, -side, phi)
    yield "rotation", (length, distance, side, (phi + g["rot_sign"] * dataset.ROTATION_DEG) % 360)
    if hybrids:
        for arm, dl in (("long", edit), ("short", -edit)):
            for move, dd in (("in", -edit), ("out", edit)):
                yield f"hybrid_{arm}_{move}", (length + dl, distance + dd, side, phi)


@lru_cache(maxsize=512)
def _valid_angles(geometry):
    g = json.loads(geometry)
    lo, hi = dataset.SEPARATION_RANGE
    def valid(phi):
        specs = (dataset._image_spec(g, *args) for _, args in _variants(g, phi, hybrids=True))
        return all(lo <= spec["separation"] <= hi and dataset._inside_canvas(spec) for spec in specs)
    return frozenset(phi for phi in range(360) if valid(phi))


def valid_angles(group, orientation):
    """Admissible integer arm angles for the (sx, sy) orientation of this group."""
    geometry = {k: v for k, v in group.items() if k not in ("images", "hybrids", "edits")}
    return _valid_angles(json.dumps(_oriented(geometry, orientation), sort_keys=True))


def _layout(groups, sx=None, sy=None):
    out = {}
    for i, group in enumerate(groups):
        g = _oriented(group, (group["sx"] if sx is None else sx[i], group["sy"] if sy is None else sy[i]))
        out[g["group_id"]] = {name: dataset._image_spec(g, *args) for name, args in _variants(g, g["phi"])}
    return out


def _derived(layout, config):
    """Per (group, image): dot-half/base-half/vertical labels and eligibility, disagreement and relative side."""
    table = {}
    for gid, images in layout.items():
        for name, spec in images.items():
            (bx, by), (px, py) = spec["button"], spec["pin"]
            table[gid, name] = {
                "probe_button_half": (abs(bx - 224) >= config["button_radius"] + 4, bx < 224),
                "probe_base_half": (abs(px - 224) >= config["base_radius"] + 4, px < 224),
                "probe_vertical": (by != py, by < py),
                "disagree": spec["half_disagrees"], "relative_left": spec["relative_side"] == "Left",
                "half_left": spec["image_half"] == "Left", "button_x": bx,
            }
    return table


class FixedSumLaw:
    """Product weights (negative, positive), conditional on exactly k positive signs."""

    def __init__(self, weights, k):
        weights = np.asarray(weights, float)
        n = len(weights)
        self.k = k
        def prefix(rows):
            sums = np.zeros((n + 1, k + 1))
            sums[0, 0] = 1
            for i, (neg, pos) in enumerate(rows):
                sums[i + 1] = neg * sums[i]
                sums[i + 1, 1:] += pos * sums[i, :-1]
            return sums
        forward = prefix(weights)
        suffix = prefix(weights[::-1])[::-1]
        total = forward[n, k]
        if total <= 0:
            raise ValueError("Empty fixed-count orientation support")
        self.marginals = np.zeros(n)
        self.prob = np.zeros((n, k + 1))
        for i, (_, pos) in enumerate(weights):
            self.marginals[i] = pos * np.dot(forward[i, :k], suffix[i + 1, :k][::-1]) / total
            np.divide(pos * forward[i, :-1], forward[i + 1, 1:], out=self.prob[i, 1:],
                      where=forward[i + 1, 1:] > 0)
        self.marginals = np.clip(self.marginals, 0, 1)

    def draw(self, n, rng):
        remaining = np.full(n, self.k)
        samples = np.empty((len(self.prob), n), bool)
        for i in reversed(range(len(self.prob))):
            samples[i] = rng.random(n) < self.prob[i, remaining]
            remaining -= samples[i]
        return samples.T


class AssignmentSampler:
    """Conditional orientation sampler for one probe or the disagreement comparison."""

    def __init__(self, kind, groups, config, keys, mask_key):
        self.kind, self.groups, self.config, self.keys, self.mask_key = kind, groups, config, keys, mask_key
        axis = "sy" if kind == "probe_vertical" else "sx"
        self.signs = np.array([g[axis] for g in groups])
        self.weights = np.zeros((len(groups), 2))
        for i, g in enumerate(groups):
            for col, sign in enumerate((-1, 1)):
                orientation = (g["sx"], sign) if axis == "sy" else (sign, g["sy"])
                angles = valid_angles(g, orientation)
                if g["phi"] in angles:
                    self.weights[i, col] = 1 / len(angles)
                elif sign == self.signs[i]:
                    raise ValueError(f"Observed phi outside generator support for {g['group_id']}")
        self.forced_groups = int((self.weights == 0).any(axis=1).sum())
        classes = np.array([axis == "sx" and g["disagree"] for g in groups])
        self.laws = []
        self.marginals = np.empty(len(groups))
        for slot in np.unique(classes):
            idx = np.flatnonzero(classes == slot)
            law = FixedSumLaw(self.weights[idx], int((self.signs[idx] > 0).sum()))
            self.laws.append((idx, law))
            self.marginals[idx] = law.marginals

        # Geometry is group-local. Cache both rebuilt layouts at the observed angles.
        observed = _derived(_layout(groups), config)
        self.observed_mask = self._mask(observed)
        self.mask_ok = np.empty((2, len(groups)), bool)
        self.label_options = []
        group_index = {g["group_id"]: i for i, g in enumerate(groups)}
        self.key_groups = np.array([group_index[k[0]] for k in keys])
        for col, sign in enumerate((-1, 1)):
            table = _derived(_layout(groups, **{axis: [sign] * len(groups)}), config)
            matches = np.array(self._mask(table)) == self.observed_mask
            for gid, i in group_index.items():
                self.mask_ok[col, i] = matches[[key[0] == gid for key in sorted(table)]].all()
            self.label_options.append(self.labels(table))
        self.label_options = np.asarray(self.label_options)
        self.rejected = dict(mask=0, one_class=0)

    def _mask(self, table):
        if self.mask_key == "disagree":
            return tuple(table[k]["disagree"] for k in sorted(table))
        return tuple(table[k][self.mask_key][0] for k in sorted(table))

    def labels(self, table):
        if self.kind == "disagreement":
            return np.array([table[k]["relative_left"] for k in self.keys])
        return np.array([table[k][self.kind][1] for k in self.keys])

    def assignments(self, n, rng):
        result = np.empty((n, len(self.groups)), bool)
        for idx, law in self.laws:
            result[:, idx] = law.draw(n, rng)
        return result

    def _label_draws(self, assignments):
        return np.where(assignments[:, self.key_groups], self.label_options[1], self.label_options[0])

    def draws(self, n, rng, max_tries=100_000):
        accepted = []
        missing = n
        for _ in range(max_tries):
            assignments = self.assignments(missing, rng)
            valid = np.ones(missing, bool)
            for sign, group in zip(*np.where(~self.mask_ok)):
                valid &= assignments[:, group] != sign
            self.rejected["mask"] += int((~valid).sum())
            labels = self._label_draws(assignments[valid])
            both = labels.any(axis=1) & ~labels.all(axis=1)
            self.rejected["one_class"] += int((~both).sum())
            accepted.append(labels[both])
            missing -= int(both.sum())
            if missing == 0:
                return np.concatenate(accepted)
        raise RuntimeError(f"{self.kind}: no complete draw after {max_tries} tries")

    def draw(self, rng, max_tries=100_000):
        return self.draws(1, rng, max_tries)[0]


VALIDATION_CHECKS = ("reconstruction", "support", "frequencies_ok", "diversity", "exceedance_ok", "slot_counts_ok")


def validate_sampler(sampler, observed_labels, observed_mask, seed, n_layouts=N_VALIDATION_LAYOUTS,
                     n_draws=N_DRAWS):
    rng = np.random.default_rng([seed, 7])
    raw = sampler.assignments(4096, rng)
    p = sampler.marginals
    freq = raw.mean(axis=0)
    se = np.sqrt(p * (1 - p) / len(raw))
    group_ids = [g["group_id"] for g in sampler.groups]
    side = np.array([g["sx"] for g in sampler.groups])
    disagree = np.array([g["disagree"] for g in sampler.groups])
    observed = sampler._label_draws((sampler.signs > 0)[None])[0]
    checks = dict(reconstruction=bool(np.array_equal(observed, observed_labels)
                                      and np.array_equal(sampler.observed_mask, observed_mask)),
                  support=bool(np.all(sampler.weights[np.arange(len(p)), raw.astype(int)] > 0)),
                  slot_counts_ok=all(np.all(raw[:, idx].sum(axis=1) == law.k) for idx, law in sampler.laws),
                  frequencies_ok=bool(np.all(np.abs(freq - p) <= 4 * se + 1e-14)),
                  marginal_positive=dict(zip(group_ids, p.tolist())),
                  observed_frequency=dict(zip(group_ids, freq.tolist())), n_unconditioned=len(raw),
                  slot_counts=dict(ordinary_pos=int((side[~disagree] > 0).sum()),
                                   disagree_pos=int((side[disagree] > 0).sum()),
                                   ordinary_neg=int((side[~disagree] < 0).sum()),
                                   disagree_neg=int((side[disagree] < 0).sum()),
                                   vertical_up=sum(g["sy"] < 0 for g in sampler.groups)))
    exceed = ties = 0
    diversity = False
    for _ in range(n_layouts):
        # Every layout has fresh IID accepted assignments, including its observation.
        labels = sampler.draws(n_draws + 1, rng)
        diversity |= bool(np.any(labels != observed_labels) and np.any(labels != labels[0]))
        templates = 2 if sampler.kind == "disagreement" else 1
        ranks = np.zeros(len(observed_labels))
        for _ in range(templates):
            group_scores = rng.integers(5, size=len(p))
            scores = group_scores[sampler.key_groups] + rng.integers(3, size=len(ranks))
            ranks += stats.rankdata(scores) / templates
        # The shared labels make the mean template AUC linear in the mean midranks.
        count = labels.sum(axis=1)
        rank_sum = np.einsum("ij,j->i", labels, ranks)
        auc = (rank_sum - count * (count + 1) / 2) / (count * (len(ranks) - count))
        floor = max(0.5, float(np.quantile(auc[1:], 0.95)))
        exceed += auc[0] > floor
        ties += auc[0] == floor
    checks.update(diversity=diversity, null_exceedance=exceed / n_layouts, null_ties_at_floor=ties / n_layouts,
                  exceedance_ok=bool(exceed / n_layouts <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / n_layouts)))
    return checks


# ----------------------------------------------------------------------------- position


def _probe_rows(paired, probe):
    keys = sorted(k for k in paired if k[2] == probe)
    scores = np.array([paired[k]["mbar"] for k in keys])
    labels = np.array([paired[k]["answer"] == PROBE_LABELS[probe] for k in keys])
    return keys, scores, labels


def _pooled_auc_interval(keys, scores, labels, cells_of, extra_scores=None):
    """Single pooled AUC (optionally averaged over templates) with the stratified jackknife."""
    groups = sorted({k[0] for k in keys})
    gidx = np.array([groups.index(k[0]) for k in keys])

    def value(weights):
        w = np.array([weights.get(groups[i], 1.0) for i in gidx])
        auc, _ = _cell_pair_auc(scores, labels, w, np.zeros(len(keys), int))
        return float(auc)

    estimate = value({})
    reps = _jackknife(value, groups, cells_of)
    interval = _student_interval(estimate, reps, cells_of, bounded=True)
    _, pairs = _cell_pair_auc(scores, labels, np.ones(len(keys)), np.zeros(len(keys), int))
    interval["comparable_pairs"] = int(pairs)
    interval["n_rows"] = len(keys)
    interval["n_groups"] = len(groups)
    return interval


def _arm_control(layout, keys, labels, draws):
    phi = np.deg2rad([layout[gid][name]["phi"] for gid, name in keys])
    controls = {}
    nulls = []
    for name, values in (("ux", np.cos(phi)), ("uy", np.sin(phi))):
        for sign, scores in (("", values), ("-", -values)):
            null = _midrank_auc_draws(scores, draws)
            nulls.append(null)
            controls[sign + name] = dict(auc=float(_midrank_auc_draws(scores, labels[None])[0]),
                                         null_q95=float(np.quantile(null, 0.95)))
    controls["max"] = dict(auc=max(v["auc"] for v in controls.values()),
                           null_q95=float(np.quantile(np.max(nulls, axis=0), 0.95)))
    return controls


def position_analysis(paired_probes, paired_judgments, groups, config, n_draws=N_DRAWS, seed=NULL_SEED,
                      n_layouts=N_VALIDATION_LAYOUTS):
    cells_of = {g["group_id"]: g["cell"] for g in groups}
    layout = {g["group_id"]: {k: g["images"][k] for k in PRIMARY_IMAGES} for g in groups}
    all_keys = sorted((gid, name) for gid, images in layout.items() for name in images)
    observed = _derived(_layout(groups), config)
    result = {}
    for index, probe in enumerate(PROBE_LABELS):
        keys, scores, labels = _probe_rows(paired_probes, probe)
        derived_labels = np.array([observed[k[0], k[1]][probe][1] for k in keys])
        eligible = {(k[0], k[1]) for k in keys}
        expected = {k for k, v in observed.items() if v[probe][0]}
        sampler = AssignmentSampler(probe, groups, config, [(k[0], k[1]) for k in keys], probe)
        rng = np.random.default_rng([seed, 100 + index])
        null = sampler.draws(n_draws, rng)
        null_auc = _midrank_auc_draws(scores, null)
        entry = _pooled_auc_interval(keys, scores, labels, cells_of)
        entry.update(floor=max(0.5, float(np.nanquantile(null_auc, 0.95))),
                     null_q95=float(np.nanquantile(null_auc, 0.95)), rejections=dict(sampler.rejected),
                     labels_match_generator=bool(np.array_equal(labels, derived_labels)),
                     eligibility_matches_generator=eligible == expected)
        entry.update(arm_only_control=_arm_control(layout, sampler.keys, labels, null),
                     forced_groups=sampler.forced_groups, observed_phi_valid=True)
        if n_layouts:
            entry["validation"] = validate_sampler(sampler, labels, [k in eligible for k in all_keys],
                                                   seed + index, n_layouts, n_draws)
            entry["validation_rejections"] = {k: v - entry["rejections"][k] for k, v in sampler.rejected.items()}
        result[probe] = entry

    # Pin-relative gate on disagreement images, two P1 position templates.
    keys_by_t = {}
    for t in POSITION_TEMPLATES:
        keys = sorted(k for k in paired_judgments if k[2] == "position" and k[3] == t
                      and paired_judgments[k]["half_disagrees"])
        keys_by_t[t] = keys
    image_keys = [(k[0], k[1]) for k in keys_by_t["A"]]
    if image_keys != [(k[0], k[1]) for k in keys_by_t["B"]]:
        raise ValueError("Position templates cover different disagreement images")
    S = np.stack([[paired_judgments[k]["mbar"] for k in keys_by_t[t]] for t in POSITION_TEMPLATES])
    rel = np.array([paired_judgments[k]["relative_side"] == "Left" for k in keys_by_t["A"]])
    half = np.array([paired_judgments[k]["image_half"] == "Left" for k in keys_by_t["A"]])
    if not np.array_equal(rel, ~half):
        raise ValueError("Pin-relative and image-half labels are not complements on disagreement images")
    groups_list = sorted({k[0] for k in image_keys})
    gidx = np.array([groups_list.index(k[0]) for k in image_keys])

    def mean_auc(labels, weights):
        w = np.array([weights.get(groups_list[i], 1.0) for i in gidx])
        return float(np.mean([_cell_pair_auc(S[ti], labels, w, np.zeros(len(gidx), int))[0]
                              for ti in range(len(POSITION_TEMPLATES))]))

    estimate = mean_auc(rel, {})
    reps = _jackknife(lambda w: mean_auc(rel, w), groups_list, cells_of)
    interval = _student_interval(estimate, reps, cells_of, bounded=True)
    sampler = AssignmentSampler("disagreement", groups, config, image_keys, "disagree")
    rng = np.random.default_rng([seed, 200])
    null = sampler.draws(n_draws, rng)
    null_auc = np.mean([_midrank_auc_draws(S[ti], null) for ti in range(len(POSITION_TEMPLATES))], axis=0)
    signs = np.sign(S.mean(axis=0))
    both = np.array([[(S[ti, i] >= 0) == rel[i] for i in range(len(rel))] for ti in range(len(POSITION_TEMPLATES))])
    interval.update(
        floor=max(0.5, float(np.nanquantile(null_auc, 0.95))), null_q95=float(np.nanquantile(null_auc, 0.95)),
        rejections=dict(sampler.rejected), n_images=len(image_keys), n_groups=len(groups_list),
        auc_vs_image_half=float(np.mean([_midrank_auc_draws(S[ti], half[None])[0] for ti in range(2)])),
        both_templates_correct_rate=float(both.all(axis=0).mean()),
        n_zero_template_mean=int((signs == 0).sum()),
    )
    # Arc pairs over all planned groups (and disagreement groups): signed shift toward the arc answer and
    # both-endpoints-correct rate, using the paired score with the tie at zero choosing Left.
    arc = {"all": defaultdict(list), "disagreement": defaultdict(list)}
    for group in groups:
        for t in POSITION_TEMPLATES:
            ref = paired_judgments[group["group_id"], "reference", "position", t]
            new_ = paired_judgments[group["group_id"], "arc", "position", t]
            sign = 1 if new_["relative_side"] == "Left" else -1
            shift = sign * (new_["mbar"] - ref["mbar"])
            correct = all((r["mbar"] >= 0) == (r["relative_side"] == "Left") for r in (ref, new_))
            for stratum in ("all", "disagreement") if group["disagree"] else ("all",):
                arc[stratum]["shift"].append(shift)
                arc[stratum]["both"].append(correct)
    interval["arc"] = {k: {"signed_shift": float(np.mean(v["shift"])), "both_correct": float(np.mean(v["both"])),
                           "n_group_template_pairs": len(v["shift"]), "n_groups": len(v["shift"]) // len(POSITION_TEMPLATES)} for k, v in arc.items()}
    # Frozen button-only midline rule: image half, reversed iff |x - 224| < 24 px.
    baseline_left = np.array([(observed[k]["half_left"] != (abs(observed[k]["button_x"] - 224) < 24))
                              for k in image_keys])
    interval["button_only_baseline"] = {
        "accuracy": float(np.mean(baseline_left == rel)),
        "auc": float(_midrank_auc_draws(baseline_left.astype(float), rel[None])[0]),
    }
    interval.update(arm_only_control=_arm_control(layout, image_keys, rel, null),
                    forced_groups=sampler.forced_groups, observed_phi_valid=True,
                    comparable_pairs={t: int(rel.sum() * (~rel).sum()) for t in POSITION_TEMPLATES},
                    paired_exact_zeros={t: int((s == 0).sum()) for t, s in zip(POSITION_TEMPLATES, S)})
    if n_layouts:
        membership = set(image_keys)
        interval["validation"] = validate_sampler(sampler, rel, [k in membership for k in all_keys],
                                                  seed + 50, n_layouts, n_draws)
        interval["validation_rejections"] = {k: v - interval["rejections"][k] for k, v in sampler.rejected.items()}
    result["pin_relative"] = interval
    return result


# ----------------------------------------------------------------------------- driver


DATASET_ID = "8b96b3433c6c8cd4a9da34b8ee89e8831fafe77388de3d700abe8b22b90c4830"
SCORE_CONVENTION = "clip20(log p(c0) - log p(c1)), mean over orders, canonical orientation"
GEOMETRY_FIELDS = ("m", "relative_side", "image_half", "half_disagrees", "reach")
FROZEN_MODEL = {"model": "Qwen/Qwen2-VL-7B-Instruct", "revision": "eed13092ef92e448dd6875b2a00151bd3f7db0ac",
                "dtype": "bfloat16"}


def _calibration_inputs(judgment_dir, probe_dir):
    inputs = {kind: read_json(Path(path) / "run.json")
              for kind, path in (("judgments", judgment_dir), ("probes", probe_dir))}
    for kind, record in inputs.items():
        # Shards are verified against run_id, so run_id must be the digest of the stated spec.
        if "spec" not in record or record.get("run_id") != digest(record["spec"]):
            raise ValueError(f"{kind} run_id does not match its run spec")
    configs = [inputs[k]["spec"]["config"] for k in ("judgments", "probes")]
    for config in configs:
        if config.get("dataset_id") != DATASET_ID or config.get("splits") != ["dev"]:
            raise ValueError("Calibration requires the frozen dataset_id and dev split")
        model = config.get("model")
        if not isinstance(model, dict) or any(model.get(k) != v for k, v in FROZEN_MODEL.items()):
            raise ValueError("Model spec is missing or differs from the frozen model identity")
    judgments, probes = configs
    if judgments["model"] != probes["model"]:
        raise ValueError("Judgment and probe model specs differ")
    if judgments.get("wording") != "P1" or judgments.get("schedule") != "full":
        raise ValueError("Calibration requires P1 wording and full schedule")
    return inputs


def _expected_plans(groups, config):
    judgments, probes = [], []
    for g in groups:
        judgments.extend(behavior.plan_rows(g, config, wording="P1", schedule="full"))
        for name in PRIMARY_IMAGES:
            spec = g["images"][name]
            for probe, (eligible, target) in behavior._probe_targets(spec, config).items():
                if eligible:
                    for i, order in enumerate(behavior.ORDERS):
                        candidates = list(behavior.OPTIONS[probe])
                        probes.append(dict(group_id=g["group_id"], image_name=name, judgment=probe, template="P",
                                           order=order, split="dev", candidates=candidates, answer=target,
                                           first_listed=candidates[i], polarity=None,
                                           prompt=behavior.build_prompt(None, probe, "P", order, spec)))
    return judgments, probes


def _check_plan(rows, expected):
    def key(row):
        return tuple(row[f] for f in ("group_id", "image_name", "judgment", "template", "order"))
    plan = {key(row): row for row in expected}
    if len(rows) != len(plan) or {key(row) for row in rows} != plan.keys():
        raise ValueError("Scored row keys differ from the expected dev plan")
    for row in rows:
        for field, value in plan[key(row)].items():
            if field not in row or row[field] != value:
                raise ValueError(f"Row {key(row)} differs from expected {field}")
    return sorted((*k, row["prompt"]) for k, row in plan.items())


def _diagnostics(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["judgment"], row["template"], row["order"]].append(row)
    result = {}
    for (judgment, template, order), records in buckets.items():
        scores = np.array([clipped_score(r) for r in records])
        labels = np.array([r["answer"] == r["candidates"][0] for r in records])
        first = np.array([r["first_listed"] == r["candidates"][0] for r in records])
        prediction = (scores > 0) | ((scores == 0) & first)
        values = dict(raw_balanced_accuracy=float(np.mean([np.mean(prediction[labels == t] == t)
                                                           for t in (False, True)])),
                      first_listed_frequency=float(np.mean(prediction == first)),
                      clipped_count=sum(abs(r["normalized_log_probs"][r["candidates"][0]]
                                            - r["normalized_log_probs"][r["candidates"][1]]) > SCORE_CLIP
                                        for r in records))
        if judgment in behavior.POLARITY:
            by_family = {}
            for family, names in FAMILIES.items():
                select = np.array([r["image_name"] in names for r in records])
                cells = np.array([r["cell"] for r in records])[select]
                auc, _ = _cell_pair_auc(scores[select], labels[select], np.ones(select.sum()), cells)
                by_family[family] = float(auc)
            values.update(within_order_auc=float(np.mean(list(by_family.values()))), auc_by_family=by_family)
        else:
            values["within_order_auc"] = float(_midrank_auc_draws(scores, labels[None])[0])
        result["/".join((judgment, template, order))] = values
    return result


def _certified(position, n_draws, n_layouts):
    if n_draws != N_DRAWS or n_layouts != N_VALIDATION_LAYOUTS:
        return False
    for kind in (*PROBE_LABELS, "pin_relative"):
        entry = position.get(kind, {})
        if not entry.get("observed_phi_valid") or not all(entry.get("validation", {}).get(check) is True
                                                          for check in VALIDATION_CHECKS):
            return False
        if kind in PROBE_LABELS and not (entry.get("labels_match_generator")
                                         and entry.get("eligibility_matches_generator")):
            return False
    return True


def calibrate(judgment_dir, probe_dir, output, n_draws=N_DRAWS, n_layouts=N_VALIDATION_LAYOUTS):
    inputs = _calibration_inputs(judgment_dir, probe_dir)
    manifest = dataset.load_dataset(Path("data/affordance/v1"), verify_images=False)
    if manifest["dataset_id"] != DATASET_ID:
        raise ValueError("Unexpected calibration manifest")
    groups = [g for g in manifest["groups"] if g["split"] == "dev"]
    generated = {g["group_id"]: g for g in dataset.plan_groups("dev")}
    if len(groups) != 30 or {g["group_id"] for g in groups} != generated.keys():
        raise ValueError("Expected all 30 planned dev groups")
    for group in groups:
        for name in behavior.ALL_IMAGES:
            reference = generated[group["group_id"]]["images"][name]
            if any(group["images"][name][f] != reference[f] for f in GEOMETRY_FIELDS):
                raise ValueError(f"Manifest geometry differs from generator for {group['group_id']}/{name}")
    config = manifest["config"]
    expected_j, expected_p = _expected_plans(groups, config)
    dev_ids = set(generated)
    for folder in (judgment_dir, probe_dir):
        if any(p.is_dir() and p.name not in dev_ids for p in (Path(folder) / "groups").iterdir()):
            raise ValueError("Unexpected group shard outside the dev plan")
    judgments = load_rows(judgment_dir, expect_groups=30, expect_rows=2520)
    probes = load_rows(probe_dir, expect_groups=30, expect_rows=len(expected_p))
    plan_hash = digest(sorted(_check_plan(judgments, expected_j) + _check_plan(probes, expected_p)))
    paired_j, clipped_j = paired_scores(judgments, behavior.JUDGMENTS)
    paired_p, clipped_p = paired_scores(probes, tuple(PROBE_LABELS))
    reach = reach_analysis(paired_j, groups, n_draws=n_draws)
    position = position_analysis(paired_p, paired_j, groups, config, n_draws=n_draws, n_layouts=n_layouts)
    floors = {**{f"reach_{k}": v for k, v in reach["floors"].items()},
              **{k: v["floor"] for k, v in position.items()}}
    calibration_ok = _certified(position, n_draws, n_layouts)
    result = {
        "status": STATUS, "split": "dev", "seed": NULL_SEED, "n_draws": n_draws, "n_validation_layouts": n_layouts,
        "source_sha256": file_hash(__file__),
        "inputs": inputs, "expected_plan_sha256": plan_hash, "score_convention": SCORE_CONVENTION,
        "diagnostics": _diagnostics(judgments + probes),
        "clipped_scores": {"judgments": clipped_j, "probes": clipped_p},
        "reach": reach, "position": position, "floors": floors, "floors_calibrated": calibration_ok,
        "pending": ["Student coverage audit (seed 20261213)", "Hoeffding fallback", "feasibility table"],
    }
    result["floors_id"] = digest({"floors": floors, "source": result["source_sha256"], "inputs": inputs,
                                  "expected_plan_sha256": plan_hash, "score_convention": SCORE_CONVENTION})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Withhold uncalibrated floors: failed runs go to separate diagnostic files and never replace certified ones.
    stem = "phase0c_dev" if calibration_ok else "phase0c_dev_UNCERTIFIED"
    atomic_json(output / f"{stem}.json", result)
    (output / f"{stem}.md").write_bytes(markdown(result).encode("utf-8"))
    return result


def _fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def markdown(result):
    certified = result.get("floors_calibrated") is True
    lines = [f"# Phase 0c {result['split']} calibration", "", f"Status: {result['status']}.", "",
             "Floors calibrated: " + ("yes" if certified else "**NO: floors withheld, diagnostics only**") + ".", "",
             "| Statistic | Estimate | 95% interval | df | Floor |", "|---|---|---|---|---|"]
    reach = result["reach"]
    for name, iv in reach["intervals"].items():
        lines.append(f"| reach {name} | {_fmt(iv['estimate'])} | {_fmt(iv['lower'])} to {_fmt(iv['upper'])} | "
                     f"{iv['df']} | {_fmt(reach['floors'][name])} |")
    for name, iv in result["position"].items():
        lines.append(f"| {name} | {_fmt(iv['estimate'])} | {_fmt(iv['lower'])} to {_fmt(iv['upper'])} | "
                     f"{iv['df']} | {_fmt(iv['floor'])} |")
    lines += ["", "Family x template reach slopes: " + ", ".join(
        f"{k} {_fmt(v)}" for k, v in reach["slope_by_family_template"].items()), "",
        "Family x template reach AUC: " + ", ".join(f"{k} {_fmt(v)}" for k, v in reach["auc_by_family_template"].items()),
        "", f"Pending before any test decision: {', '.join(result['pending'])}.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--judgments", required=True)
    cal.add_argument("--probes", required=True)
    cal.add_argument("--output", required=True)
    cal.add_argument("--draws", type=int, default=N_DRAWS)
    cal.add_argument("--layouts", type=int, default=N_VALIDATION_LAYOUTS)
    args = parser.parse_args()
    if args.command == "calibrate":
        result = calibrate(args.judgments, args.probes, args.output, args.draws, args.layouts)
        print(markdown(result))
        if not result["floors_calibrated"]:
            raise SystemExit("Calibration not certified; floors withheld (see phase0c_dev_UNCERTIFIED.*).")


if __name__ == "__main__":
    main()
