"""Geometry-only, pre-test coverage audit for the seven Phase 0c statistics."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import stats
from threadpoolctl import threadpool_limits

from experiments.affordance import dataset, gate0c as gate


SEED = 20261213
SPLITS = ("test_iid", "test_shift")
SLOPES = tuple("reach_slope_" + f for f in gate.FAMILIES)
POSITION = (*gate.PROBE_LABELS, "pin_relative")
ESTIMANDS = ("reach_auc", *SLOPES, *POSITION)
RUNS = Path("runs/q4_affordance/phase0c")
# Vary one stressor at a time against the matched Gaussian scenario at each gain.
SCENARIOS = [(gain, noise, stress) for gain in (0, 0.5, 1)
             for noise, stress in (("gaussian", "ordinary"), ("t3", "ordinary"),
                                   ("lognormal", "ordinary"), ("gaussian", "reversals"),
                                   ("gaussian", "largest_margin"), ("gaussian", "rounded"))]
TARGET_LAYOUTS = 2048


@dataclass
class Layout:
    """Cell per planned group and analytic labels for one template/family."""

    cells: np.ndarray
    group: np.ndarray  # index per eligible image
    truth: np.ndarray  # m/16 for reach, signed unit label otherwise
    within_cell: bool = False

    @property
    def active(self):
        return np.unique(self.group)


def layouts(split):
    groups = dataset.plan_groups(split)
    cells = np.array([g["cell"] for g in groups])
    indices = {g["group_id"]: i for i, g in enumerate(groups)}
    margins = (np.array([g["m0"] for g in groups])[:, None] + gate.SLOT_OFFSETS) / 16
    active = np.isin(cells, [c for c in np.unique(cells)
                             if (margins[cells == c] < 0).any() and (margins[cells == c] >= 0).any()])
    group = np.repeat(np.arange(len(groups)), 3)
    keep = np.repeat(active, 3)
    result = {"reach_auc": Layout(cells, group[keep], margins.ravel()[keep], True)}
    result.update({name: Layout(cells, group, margins.ravel(), True) for name in SLOPES})
    derived = gate._derived(gate._layout(groups), dataset.RENDERINGS["S0"])
    for name in POSITION:
        records = [(indices[g], row["relative_left"] if name == "pin_relative" else row[name][1])
                   for (g, _), row in derived.items()
                   if (row["disagree"] if name == "pin_relative" else row[name][0])]
        ids, labels = map(np.asarray, zip(*records))
        result[name] = Layout(cells, ids, 2 * labels.astype(int) - 1)
    return result


def _pairs(layout):
    pos = np.flatnonzero(layout.truth >= 0)
    neg = np.flatnonzero(layout.truth < 0)
    return pos, neg


def _influence(name, layout):
    cells, group = layout.cells, layout.group
    if name in SLOPES:
        _, inverse, counts = np.unique(cells, return_inverse=True, return_counts=True)
        return 2 * gate.SCORE_CLIP / (len(counts) * counts[inverse]), None
    pos, neg = _pairs(layout)
    incident = np.zeros(len(cells))
    pairs = 0
    strata = cells[group] if layout.within_cell else np.zeros(len(group), int)
    for c in np.unique(strata):
        p = np.bincount(group[pos[strata[pos] == c]], minlength=len(cells))
        n = np.bincount(group[neg[strata[neg] == c]], minlength=len(cells))
        pairs += p.sum() * n.sum()
        incident += p * n.sum() + n * p.sum() - p * n
    return incident / pairs, int(pairs)


def hoeffding_halfwidth(estimand, layout):
    """Two-sided 95% half-width for the group ranges or incident pair weights."""
    bounds, _ = _influence(estimand, layout)
    return float(np.sqrt(np.log(40) / 2 * (bounds @ bounds)))


class Jackknife:
    """Build gate deletion weights once. Evaluate Welch intervals over batches of scores."""

    bounded = False  # AucPlan overrides: roundoff tolerance applies to bounded AUC statistics only.

    def __init__(self, layout):
        self.layout = layout
        active = layout.active
        cells = layout.cells
        self.strata = [np.flatnonzero(cells[active] == c) for c in np.unique(cells[active])]
        def weights(mapping):
            return [mapping.get(i, 1.) for i in range(len(cells))]
        reps = gate._jackknife(weights, active, dict(enumerate(cells)))
        rows = [weights({})] + ([] if reps is None else list(reps.values()))
        self.weights = np.array(rows)

    def half(self, values):
        if values.shape[1] == 1:
            return np.full(len(values), np.nan)
        reps = values[:, 1:]
        variance = np.zeros(len(values))
        denominator = np.zeros(len(values))
        for idx in self.strata:
            v = gate._jackknife_stratum_variance(reps[:, idx], self.bounded)
            variance += v
            denominator += v ** 2 / (len(idx) - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            df = variance ** 2 / denominator
        return stats.t.ppf(.975, df) * np.sqrt(variance)


class AucPlan(Jackknife):
    """Weighted concordances with half credit for ties. Templates have identical pair graphs."""

    bounded = True

    def __init__(self, layout):
        super().__init__(layout)
        self.pos, self.neg = _pairs(layout)
        group = layout.group
        p, n = group[self.pos], group[self.neg]
        i, j = np.where(layout.cells[p, None] == layout.cells[n])
        self.i, self.j = self.pos[i], self.neg[j]
        w = self.weights
        if layout.within_cell:
            pair_w = w[:, p[i]] * w[:, n[j]]
            self.coeff = (pair_w / pair_w.sum(axis=1, keepdims=True)).T.copy()
        else:
            # w_g w_h = 1 + d_g + d_h + d_g d_h. The quadratic term is
            # supported only in the deletion cell, even for a pooled AUC.
            delta = w - 1
            self.linear = delta[:, group].T.copy()
            self.quadratic = (delta[:, p[i]] * delta[:, n[j]]).T.copy()
            self.den = w[:, p].sum(axis=1) * w[:, n].sum(axis=1)

    def values(self, scores, target=False):
        # Input axes: layout draw, template (or family x template), eligible image.
        if self.layout.within_cell:
            a, b = scores[..., self.i], scores[..., self.j]
            wins = ((a > b) + .5 * (a == b)).mean(axis=1)
            return wins.mean(axis=1, keepdims=True) if target else wins @ self.coeff
        ranks = stats.rankdata(scores, axis=-1)
        # Midrank difference counts opposite-class scores below, ties weighted by 1/2.
        wp = (ranks[..., self.pos] - stats.rankdata(scores[..., self.pos], axis=-1)).mean(axis=1)
        total = wp.sum(axis=1, keepdims=True)
        if target:
            return total / self.den[0]
        wn = len(self.pos) - (ranks[..., self.neg] - stats.rankdata(scores[..., self.neg], axis=-1)).mean(axis=1)
        incident = np.empty((len(scores), scores.shape[-1]))
        incident[:, self.pos], incident[:, self.neg] = wp, wn
        a, b = scores[..., self.i], scores[..., self.j]
        local = ((a > b) + .5 * (a == b)).mean(axis=1)
        return (total + incident @ self.linear + local @ self.quadratic) / self.den


def _noise(rng, shape, family):
    if family == "t3":
        return rng.standard_t(3, shape) / np.sqrt(3)
    z = rng.standard_normal(shape)
    if family == "lognormal":
        return (np.exp(z) - np.exp(.5)) / np.sqrt(np.e * np.expm1(1))
    return z


def _scores(rng, scenario, size, templates, group, truth, n_groups, reach=False):
    gain, family, stress = scenario
    effect = _noise(rng, (size, 1, n_groups), family)[:, :, group]
    scale = np.where(np.abs(truth) == 2.5, 2., 1.) if reach and stress == "largest_margin" else 1.
    sign = 1.
    if stress == "reversals":
        sign = np.where(rng.random((size, 1, n_groups)) < .05, -1., 1.)[:, :, group]
    orders = []
    for bias in (1., -1.):
        endpoint = _noise(rng, (size, templates, len(group)), family)
        raw = sign * (gain * truth + scale * (effect + endpoint)) + bias
        if stress == "rounded":
            raw = np.round(raw * 2) / 2
        orders.append(np.clip(raw, -gate.SCORE_CLIP, gate.SCORE_CLIP))
    return (orders[0] + orders[1]) / 2


def _draw(rng, scenario, size, plans, target, *, template_slopes=False):
    slope = plans[SLOPES[0]]
    layout = slope.layout
    ng = len(layout.cells)
    margins = layout.truth.reshape(ng, 3)
    # Simulate aligned reach scores once per distinct image, sharing the reference.
    slots = ((0, 1, 2), (3, 1, 4))
    truth = margins[:, [0, 1, 2, 0, 2]].ravel()
    reach = _scores(rng, scenario, size, len(gate.REACH_TEMPLATES), np.repeat(np.arange(ng), 5),
                    truth, ng, reach=True).reshape(size, -1, ng, 5)
    active = plans["reach_auc"].layout.active
    auc_scores = []
    per_template = []
    results = {}
    for name, indices in zip(SLOPES, slots):
        s = reach[..., list(indices)]
        auc_scores.append(s[:, :, active, :].reshape(size, s.shape[1], -1))
        differences = (s[..., 2] - s[..., 0]) / 2
        slopes = differences.mean(axis=1)
        if template_slopes:
            per_template.append((differences @ slope.weights[:1].T / ng)[..., 0])
        # Every planned cell has four groups; deletions preserve its total weight.
        w = slope.weights[:1] if target else slope.weights
        results[name] = slopes @ w.T / ng
    if template_slopes:
        results["reach_template_slopes"] = np.concatenate(per_template, axis=1)
    results["reach_auc"] = plans["reach_auc"].values(np.concatenate(auc_scores, axis=1), target)
    for name in POSITION:
        plan = plans[name]
        layout = plan.layout
        scores = _scores(rng, scenario, size, 2 if name == "pin_relative" else 1,
                         layout.group, layout.truth, ng)
        results[name] = plan.values(scores, target)
    return results


def coverage_hits(estimate, half, target):
    return np.isfinite(half) & (half > 0) & (np.abs(estimate - target) <= half)


def freeze_methods(rows):
    return {name: ("hoeffding" if min(r["student_coverage"] for r in rows if r["estimand"] == name) < .94
                   else "student_jackknife") for name in sorted({r["estimand"] for r in rows})}


def _scenario(plans, widths, scenario, indices, sims, target_layouts):
    target_draws = {name: [] for name in plans}
    observations = {name: [] for name in plans}
    for target, count in ((True, target_layouts), (False, sims)):
        rng = np.random.default_rng([SEED, *indices, int(target)])
        for start in range(0, count, 48):
            draws = _draw(rng, scenario, min(48, count - start), plans, target)
            for name, values in draws.items():
                if target:
                    target_draws[name].append(values[:, 0])
                else:
                    observations[name].append(np.column_stack((values[:, 0], plans[name].half(values))))
    for name in plans:
        estimate, half = np.concatenate(observations[name]).T
        draws = np.concatenate(target_draws[name])
        target = draws.mean()
        target_mc_se = float(draws.std(ddof=1) / np.sqrt(len(draws))) if len(draws) > 1 else None
        yield dict(estimand=name, target=float(target), target_mc_se=target_mc_se,
                   unavailable=int((~np.isfinite(half) | (half <= 0)).sum()),
                   student_coverage=float(coverage_hits(estimate, half, target).mean()),
                   hoeffding_coverage=float(coverage_hits(estimate, widths[name], target).mean()))


def _floors():
    calibrated = RUNS / "calibration/phase0c_dev.json"
    preview = RUNS / "reach_dev_preview.json"
    if calibrated.exists():
        return json.loads(calibrated.read_text(encoding="utf-8"))["floors"], calibrated.as_posix()
    if preview.exists():
        floors = json.loads(preview.read_text(encoding="utf-8"))["floors"]
        return {"reach_" + k: v for k, v in floors.items()}, preview.as_posix()
    return {}, None


def _feasibility(name, split, layout, method, floor):
    counts = {int(c): int((layout.cells[layout.active] == c).sum()) for c in np.unique(layout.cells)}
    bounds, pairs = _influence(name, layout)
    half = hoeffding_halfwidth(name, layout)
    maximum = gate.SCORE_CLIP if name in SLOPES else 1.
    # At a perfect endpoint every deletion is identical: use the bounded fallback.
    lower = maximum - half
    possible = None if floor is None else bool(lower > floor)
    return dict(estimand=name, split=split, method=method, eligible_groups_per_cell=counts,
                empty_cells=[k for k, v in counts.items() if not v],
                singleton_cells=[k for k, v in counts.items() if v == 1],
                comparable_pairs_per_component=pairs, group_bounds=bounds.tolist(),
                hoeffding_halfwidth=half, endpoint_width=2 * half, maximum=maximum,
                best_case_lower=lower, floor=floor, endpoint_can_pass=possible,
                status={None: "floor pending", True: "can pass", False: "unresolved at planned precision"}[possible])


NOTES = [
    "Only analytic test geometry is used. The seed sequence is [20261213, split index, scenario index, target flag].",
    "Group and independent order-specific endpoint noise each have SD 1. Reach uses aligned margin/16, "
    "and position uses signed labels. Group effects and reversals are shared across templates and orders. "
    "Both reach families reuse the same reference. Biases are +1 and -1 before clipping at ±20 and order averaging.",
    "At each gain, ordinary Gaussian, variance-standardized t3 and standardized centered lognormal (log SD 1) "
    "are evaluated. Separate Gaussian stresses reverse whole groups with probability .05, double both noise terms "
    "at the largest absolute reach margin (40 px), or round each order to 0.5 before clipping. "
    "The largest-margin scenario is an ordinary Gaussian control for position.",
    "Targets average independent exact-layout statistics in one larger simulation, preserving within-group "
    "pair weights. These are finite Monte Carlo approximations to the design's million-layout means. "
    "Target MC SE is the sample SD across target layouts divided by the square root of their count. "
    "Student coverage MC SE is sqrt(p(1-p)/N), using the observed minimum coverage p "
    "and the pseudo-test count N for its split and scenario.",
    "Unavailable and zero-variance Student intervals count as misses. Below .94 in any split or scenario "
    "selects Hoeffding on both splits. The design freeze uses 10,000 pseudo-tests per scenario and split.",
    "Hoeffding half-width is sqrt(log(40)/2 times the sum of squared group bounds). An AUC bound counts "
    "each incident pair once, including pairs with both images in one group. Slope bounds use range 40 "
    "and equal cell weights divided among the groups in each cell.",
    "Reach pairs are per family/template, pin-relative pairs per template. Slopes have no pair denominator. "
    "At the maximum all deletion estimates coincide. Endpoint widths use Hoeffding there; away from that "
    "endpoint Student widths depend on scores. Equality with a floor cannot pass.",
    "Base-half dev has one eligible disagreement group per cell, so its descriptive jackknife is unavailable. "
    "Each test has two designated disagreement groups per cell. Base-half eligibility includes two groups per "
    "IID cell and all four per shift cell. On shift, an ordinary group in cell 4 also contributes pin-relative "
    "disagreement images, giving 31 eligible groups. Floors shown are placeholders for feasibility.",
]


def markdown(r):
    lines = ["# Phase 0c pre-test coverage audit", "",
             f"Seed {SEED}. {r['sims']:,} pseudo-tests and {r['target_layouts']:,} independent target layouts "
             f"per split and scenario. {r['run_type']}. Floor source: {r['floor_source']}.", "",
             "## Minimum coverage over both splits and all scenarios", "",
             "| Estimand | Student | Student MC SE | Within 2 MC SE of 0.94 | Hoeffding | Selected method |",
             "|---|---|---|---|---|---|"]
    for name in ESTIMANDS:
        rows = [row for row in r["coverage"] if row["estimand"] == name]
        minimum = min(row["student_coverage"] for row in rows)
        se = np.sqrt(minimum * (1 - minimum) / r["sims"])
        near_cutoff = "Yes" if abs(minimum - .94) <= 2 * se else "No"
        lines.append(f"| {name} | {minimum:.4f} | {se:.5f} | {near_cutoff} | "
                     f"{min(row['hoeffding_coverage'] for row in rows):.4f} | {r['frozen_methods'][name]} |")
    lines += ["", "## Feasibility at the favorable endpoint", "",
             "| Split | Estimand | Method | Groups by cell | Empty | Singleton | Pairs | Hoeffding half-width | "
             "Endpoint width | Lower | Floor | Status |", "|" + "---|" * 12]
    def fmt(x):
        return "—" if x is None else f"{x:.5f}"
    for f in r["feasibility"]:
        lines.append("| " + " | ".join(map(str, [f["split"], f["estimand"], f["method"],
                     ", ".join(map(str, f["eligible_groups_per_cell"].values())), f["empty_cells"], f["singleton_cells"],
                     f["comparable_pairs_per_component"] or "—", fmt(f["hoeffding_halfwidth"]), fmt(f["endpoint_width"]),
                     fmt(f["best_case_lower"]), fmt(f["floor"]), f["status"]])) + " |")
    lines += ["", "## Methods and interpretation", "", *[s + "\n" for s in r["notes"]],
              "## Coverage by scenario", "", "| Split | Estimand | Gain / noise / stress | Target | "
              "Target MC SE | Student | Unavailable | Hoeffding |", "|" + "---|" * 8]
    for row in r["coverage"]:
        lines.append(f"| {row['split']} | {row['estimand']} | {row['scenario']} | {row['target']:.5f} | "
                     f"{fmt(row['target_mc_se'])} | {row['student_coverage']:.4f} | {row['unavailable']} | {row['hoeffding_coverage']:.4f} |")
    return "\n".join(lines) + "\n"


def audit(output, sims=2000, *, target_layouts=TARGET_LAYOUTS):
    if min(sims, target_layouts) < 1:
        raise ValueError("Simulation counts must be positive")
    start = perf_counter()
    coverage, geometry = [], {}
    with threadpool_limits(limits=1, user_api="blas"):
        for si, split in enumerate(SPLITS):
            geometry[split] = ls = layouts(split)
            plans = {k: (Jackknife(v) if k in SLOPES else AucPlan(v)) for k, v in ls.items()}
            widths = {k: hoeffding_halfwidth(k, v) for k, v in ls.items()}
            for j, scenario in enumerate(SCENARIOS):
                key = "/".join(map(str, scenario))
                coverage.extend(dict(row, split=split, scenario=key) for row in
                                _scenario(plans, widths, scenario, (si, j), sims, target_layouts))
    methods = freeze_methods(coverage)
    floors, source = _floors()
    feasibility = [_feasibility(k, split, ls[k], methods[k], floors.get(k))
                   for split, ls in geometry.items() for k in ESTIMANDS]
    result = dict(seed=SEED, sims=sims, target_layouts=target_layouts, splits=SPLITS, scenarios=SCENARIOS,
                  run_type="Design freeze" if sims == 10000 else "Diagnostic run", notes=NOTES, floor_source=source,
                  coverage=coverage, frozen_methods=methods, feasibility=feasibility, seconds=perf_counter()-start)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "coverage0c.json").write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    (output / "coverage0c.md").write_bytes(markdown(result).encode())
    return result


V2_GAINS = (0, 0.1, 0.2, 0.3, 0.5, 1)
NOISE_STRESS = (("gaussian", "ordinary"), ("t3", "ordinary"), ("lognormal", "ordinary"),
                ("gaussian", "reversals"), ("gaussian", "largest_margin"), ("gaussian", "rounded"))
V2_SCENARIOS = [(g, n, s) for g in V2_GAINS for n, s in NOISE_STRESS]
V2_SEEDS = dict(screen=20261214, calibrate=20261215, validate=20261216, boundary=20261217,
                targets=20261218, extension=20261219)
V2_TARGET_LAYOUTS = 16384
KAPPAS = tuple(round(1.05 + 0.05 * i, 2) for i in range(20))
# The 2026-12-14 gate inference amendment replaces two-sided 0.94 with lower
# one-sided 0.97 (nominal 0.975) because Phase 0c gates use only the lower endpoint.
LOWER_MIN = 0.97
BOUNDARY_GAINS = tuple(round(0.05 * i, 2) for i in range(11))
POWER_GAIN = 0.5
POWER_MIN = 0.8
EXTENSION_COPIES = (1, 2)
POWER_SCENARIO = (POWER_GAIN, "gaussian", "ordinary")
GATES = {"reach": ("reach_auc", *SLOPES), "horizontal": ("probe_button_half", "probe_base_half")}


def extended_layout(layout, copies):
    return Layout(np.tile(layout.cells, copies + 1),
                  np.concatenate([layout.group + k * len(layout.cells) for k in range(copies + 1)]),
                  np.tile(layout.truth, copies + 1), layout.within_cell)


def _batches_v2(plans, scenario, indices, count, seed, target):
    rng = np.random.default_rng([seed, *indices])
    for start in range(0, count, 48):
        size = min(48, count - start)
        if "reach_auc" in plans:
            yield _draw(rng, scenario, size, plans, target, template_slopes=not target)
        else:
            # Independent position scores for the horizontal extension.
            draws = {}
            for name, plan in plans.items():
                layout = plan.layout
                scores = _scores(rng, scenario, size, 1, layout.group, layout.truth, len(layout.cells))
                draws[name] = plan.values(scores, target)
            yield draws


def _targets_v2(plans, scenario, indices, n_layouts):
    batches = list(_batches_v2(plans, scenario, indices, n_layouts, V2_SEEDS["targets"], True))
    targets = {}
    for name in plans:
        values = np.concatenate([b[name][:, 0] for b in batches])
        se = float(values.std(ddof=1) / np.sqrt(n_layouts)) if n_layouts > 1 else None
        targets[name] = dict(target=float(values.mean()), target_mc_se=se)
    return targets


def _observe_v2(plans, scenario, indices, sims, seed):
    observations = {name: [] for name in plans}
    slopes = []
    for batch in _batches_v2(plans, scenario, indices, sims, seed, False):
        for name, plan in plans.items():
            values = batch[name]
            observations[name].append(np.column_stack((values[:, 0], plan.half(values))))
        if "reach_template_slopes" in batch:
            slopes.append(batch["reach_template_slopes"])
    result = {}
    for name, batches in observations.items():
        estimate, half = np.concatenate(batches).T
        result[name] = dict(estimate=estimate, student_half=half)
    if slopes:
        result["reach_template_slopes"] = np.concatenate(slopes)
    return result


def composite_bounds(estimate, student_half, kappa, hoeffding_half, method):
    if method == "hoeffding":
        half = hoeffding_half
        substituted = np.zeros_like(estimate, dtype=bool)
    elif method == "student":
        substituted = ~np.isfinite(student_half) | (student_half <= 0)
        half = np.where(substituted, hoeffding_half, kappa * student_half)
    else:
        raise ValueError("Unknown interval method")
    return estimate - half, estimate + half, substituted


def coverage_v2(lower, upper, substituted, target):
    left, right = lower <= target, upper >= target
    p = float(left.mean())
    return dict(lower_coverage=p, upper_coverage=float(right.mean()), two_sided=float((left & right).mean()),
                lower_mc_se=float(np.sqrt(p * (1 - p) / len(left))), substituted=int(substituted.sum()))


def select_methods_v2(evaluate):
    """Evaluate one grid per stage. Each minimum retains its split and scenario."""
    screen = evaluate("screen", {name: (1.,) for name in ESTIMANDS})
    needs = {name: KAPPAS for name in ESTIMANDS if screen[name][1.]["minimum"] < LOWER_MIN}
    calibration = evaluate("calibrate", needs) if needs else {}
    candidates = {}
    selection = {}
    for name in ESTIMANDS:
        minima = None
        chosen = 1.
        if name in needs:
            minima = {k: calibration[name][k]["minimum"] for k in KAPPAS}
            chosen = next((k for k in KAPPAS if minima[k] >= LOWER_MIN), None)
        if chosen is not None:
            candidates[name] = (chosen,)
        selection[name] = dict(screen_min=screen[name][1.]["minimum"], calibration_min=minima,
                               chosen_kappa=chosen)
    validation = evaluate("validate", candidates)
    methods = {}
    for name, row in selection.items():
        k = row["chosen_kappa"]
        worst = validation[name][k] if k is not None else {}
        passed = k is not None and worst["minimum"] >= LOWER_MIN
        method = "student" if passed else "hoeffding"
        row.update(validation_min=worst.get("minimum"), validation_split=worst.get("split"),
                   validation_scenario=worst.get("scenario"), final_method=method)
        methods[name] = dict(method=method, kappa=k if passed else None)
    return selection, methods


def _floors_v2(mode):
    if mode not in ("freeze", "placeholder"):
        raise ValueError("Unknown floor mode")
    path = RUNS / ("calibration/phase0c_dev.json" if mode == "freeze" else "reach_dev_preview.json")
    if not path.is_file():
        raise ValueError(f"Missing floor file {path}")
    raw = path.read_bytes()
    data = json.loads(raw)
    floors = data.get("floors", {})
    floors_id = None
    if mode == "freeze":
        floors_id = data.get("floors_id")
        if data.get("floors_calibrated") is not True or not floors_id:
            raise ValueError("Certified calibration and floors_id required")
    else:
        floors = {"reach_" + k: v for k, v in floors.items()}
        floors.update(dict.fromkeys(POSITION, .5))
    if not isinstance(floors, dict) or not all(
        type(floors.get(n)) in (int, float) and np.isfinite(floors[n]) for n in ESTIMANDS
    ):
        raise ValueError("Missing or invalid Phase 0c floor")
    return dict(floors=floors, floors_source=path.as_posix(), floors_id=floors_id,
                floors_sha256=sha256(raw).hexdigest())


def _key(scenario):
    return "/".join(map(str, scenario))


def _selection_runs(plans, widths, sims, target_layouts):
    targets, validation = {}, {}

    def evaluate(stage, grid):
        minima = {name: {k: dict(minimum=2.) for k in ks} for name, ks in grid.items()}
        for si, split in enumerate(SPLITS):
            for j, scenario in enumerate(V2_SCENARIOS):
                key = split, _key(scenario)
                if stage == "screen":
                    targets[key] = _targets_v2(plans[split], scenario, (si, j), target_layouts)
                obs = _observe_v2(plans[split], scenario, (si, j), sims, V2_SEEDS[stage])
                if stage == "validate":
                    validation[key] = obs
                for name, ks in grid.items():
                    for k in ks:
                        lower, _, _ = composite_bounds(**obs[name], kappa=k, method="student",
                                                       hoeffding_half=widths[name][split])
                        p = float((lower <= targets[key][name]["target"]).mean())
                        if p < minima[name][k]["minimum"]:
                            minima[name][k] = dict(minimum=p, split=split, scenario=key[1])
        return minima

    selection, methods = select_methods_v2(evaluate)
    return selection, methods, targets, validation


def gate_passes(passes, template_slopes):
    reach = np.all(template_slopes > 0, axis=1)
    for name in GATES["reach"]:
        reach &= passes[name]
    return dict(reach=reach, horizontal=passes["probe_button_half"] & passes["probe_base_half"])


def _label(names, targets, floors):
    return "false_pass" if any(targets[n]["target"] <= floors[n] for n in names) else "power"


def _validation_rows(validation, targets, methods, widths, floors):
    coverage, power, flags = [], [], {s: {} for s in SPLITS}
    for (split, scenario), obs in validation.items():
        truth = targets[split, scenario]
        passes = {}
        for name in ESTIMANDS:
            bounds = composite_bounds(**obs[name], **methods[name], hoeffding_half=widths[name][split])
            lower, upper, _ = bounds
            info = dict(split=split, scenario=scenario, estimand=name)
            coverage.append(dict(**info, **truth[name], **coverage_v2(*bounds, truth[name]["target"])))
            passes[name] = lower > floors[name]
            power.append(dict(**info, rate=float(passes[name].mean()), label=_label([name], truth, floors),
                              median_half_width=float(np.median((upper - lower) / 2))))
        for name, mask in gate_passes(passes, obs["reach_template_slopes"]).items():
            rate = float(mask.mean())
            power.append(dict(split=split, scenario=scenario, estimand=name, rate=rate,
                              label=_label(GATES[name], truth, floors), median_half_width=None))
            if scenario == _key(POWER_SCENARIO) and rate < POWER_MIN:
                flags[split][name] = "underpowered at planned precision"
    return coverage, power, flags


def _boundary(plans, methods, widths, floors, sims, target_layouts):
    rows = []
    for si, split in enumerate(SPLITS):
        best = {n: dict(split=split, estimand=n, gain=None, rate=None, label="none below floor")
                for n in ESTIMANDS}
        for j, gain in enumerate(BOUNDARY_GAINS):
            scenario = (gain, "gaussian", "ordinary")
            indices = si, 100 + j
            truth = _targets_v2(plans[split], scenario, indices, target_layouts)
            obs = _observe_v2(plans[split], scenario, indices, sims, V2_SEEDS["boundary"])
            for name in ESTIMANDS:
                if truth[name]["target"] <= floors[name]:
                    lower, _, _ = composite_bounds(**obs[name], **methods[name], hoeffding_half=widths[name][split])
                    best[name].update(gain=gain, **truth[name], label="false_pass",
                                      rate=float((lower > floors[name]).mean()))
        rows.extend(best.values())
    return rows


def _extension(iid, methods, floors, planned_targets, sims, target_layouts):
    names = GATES["horizontal"]
    reachable = _label(names, planned_targets, floors) == "power"
    rows = []
    minimum = None
    for copies in EXTENSION_COPIES:
        plans = {n: AucPlan(extended_layout(iid[n].layout, copies)) for n in names}
        indices = 0, 200 + copies
        truth = _targets_v2(plans, POWER_SCENARIO, indices, target_layouts)
        obs = _observe_v2(plans, POWER_SCENARIO, indices, sims, V2_SEEDS["extension"])
        joint = np.ones(sims, bool)
        for name in names:
            width = hoeffding_halfwidth(name, plans[name].layout)
            lower, _, _ = composite_bounds(**obs[name], **methods[name], hoeffding_half=width)
            joint &= lower > floors[name]
        rate = float(joint.mean())
        label = _label(names, truth, floors)
        rows.append(dict(copies=copies, additional_groups_per_cell=4 * copies, targets=truth,
                         rate=rate, label=label))
        if reachable and label == "power" and rate >= POWER_MIN and minimum is None:
            minimum = 4 * copies
    return dict(rows=rows, minimum_additional_groups_per_cell=minimum or "unreachable by extension")


def markdown_v2(r):
    lines = ["# Phase 0c coverage audit v2", "",
             f"Run type {r['run_type']}, floor mode {r['mode']}. {r['sims']:,} pseudo-tests and "
             f"{r['target_layouts']:,} target layouts per split and scenario.",
             f"Floors from {r['floors_source']} (ID {r['floors_id']}).", "", r["disclosure"]]

    def fmt(x):
        return "-" if x is None else f"{x:.5f}" if isinstance(x, float) else str(x)

    def table(title, rows, fields):
        lines.extend(["", "## " + title, "", "| " + " | ".join(f.replace("_", " ") for f in fields) + " |",
                      "|" + "---|" * len(fields)])
        for row in rows:
            lines.append("| " + " | ".join(fmt(row.get(f)) for f in fields) + " |")

    table("Minimum lower coverage and candidate validation",
          [dict(estimand=n, **row) for n, row in r["selection"].items()],
          ("estimand", "screen_min", "chosen_kappa", "validation_min", "final_method"))
    gates = [dict(row, flag=r["flags"][row["split"]].get(row["estimand"])) for row in r["power"]
             if row["scenario"] == _key(POWER_SCENARIO) and row["estimand"] in GATES]
    table("Joint passes at gain 0.5 under ordinary Gaussian noise", gates,
          ("split", "estimand", "label", "rate", "flag"))
    ext = r["extension"]
    if ext:
        table("IID horizontal extension at gain 0.5", ext["rows"], ("additional_groups_per_cell", "label", "rate"))
        lines.extend(["", f"Minimum additional groups per cell — {ext['minimum_additional_groups_per_cell']}.",
                      "Adding groups requires owner approval and a design revision before scoring."])
    else:
        lines.extend(["", "## IID horizontal extension", "", "The IID horizontal gate was not flagged."])
    if "boundary" in r:
        table("Largest Gaussian grid gain at or below the floor", r["boundary"],
              ("split", "estimand", "gain", "target", "target_mc_se", "label", "rate"))
    table("Endpoint feasibility", r["feasibility"],
          ("split", "estimand", "method", "hoeffding_halfwidth", "endpoint_width", "best_case_lower", "floor", "status"))
    table("Validation coverage under final methods", r["coverage"],
          ("split", "estimand", "scenario", "target", "target_mc_se", "lower_coverage", "lower_mc_se",
           "upper_coverage", "two_sided", "substituted"))
    table("Marginal and joint passes", r["power"],
          ("split", "estimand", "scenario", "label", "rate", "median_half_width"))
    lines.extend(["", "## Notes", "", *[s + "\n" for s in r["notes"]]])
    return "\n".join(lines)


def audit_v2(output, mode="placeholder", sims=10000, target_layouts=V2_TARGET_LAYOUTS):
    if min(sims, target_layouts) < 1:
        raise ValueError("Simulation counts must be positive")
    start = perf_counter()
    metadata = _floors_v2(mode)
    floors = metadata["floors"]
    run_type = mode if sims == 10000 and target_layouts == V2_TARGET_LAYOUTS else "diagnostic"
    with threadpool_limits(limits=1, user_api="blas"):
        plans = {s: {n: Jackknife(layout) if n in SLOPES else AucPlan(layout) for n, layout in layouts(s).items()}
                 for s in SPLITS}
        widths = {n: {s: hoeffding_halfwidth(n, plans[s][n].layout) for s in SPLITS} for n in ESTIMANDS}
        selection, methods, targets, validation = _selection_runs(plans, widths, sims, target_layouts)
        coverage, power, flags = _validation_rows(validation, targets, methods, widths, floors)
        if mode == "freeze":
            metadata["boundary"] = _boundary(plans, methods, widths, floors, sims, target_layouts)
        extension = None
        if "horizontal" in flags["test_iid"]:
            extension = _extension(plans["test_iid"], methods, floors, targets["test_iid", _key(POWER_SCENARIO)],
                                   sims, target_layouts)
    feasibility = [_feasibility(n, s, plans[s][n].layout, methods[n]["method"], floors[n])
                   for s in SPLITS for n in ESTIMANDS]
    disclosure = ("The amendment was written after the v1 audit selected Hoeffding for all seven statistics. "
                  "No test data or position floor had been seen. See "
                  "docs/experiments/2026-12-14-q4-gate-inference-amendment.md.")
    notes = [
        "Only analytic test geometry is used. Coverage claims apply only to the evaluated grid. "
        "Independent simulated target means are shared across stages. Target MC SE uses the sample SD.",
        "Screen at kappa 1, calibrate if needed from 1.05 to 2 in steps of 0.05, then validate once. "
        "Each stage requires lower coverage of at least 0.97 everywhere. Lower MC SE is sqrt(p(1-p)/N). "
        "Unavailable or zero-width Student intervals use Hoeffding. Final Hoeffding selections use it on every draw.",
        "Reach requires all three bounds above their floors and all eight template slopes positive. "
        "Horizontal requires both half probes. A target at or below its floor makes a pass a false pass. "
        "Joint rates below 0.8 at gain 0.5 under ordinary Gaussian noise trigger flags.",
        NOTES[1], NOTES[2], NOTES[5], NOTES[6],
    ]
    result = dict(version=2, mode=mode, run_type=run_type, seeds=V2_SEEDS, sims=sims, target_layouts=target_layouts,
                  scenarios=V2_SCENARIOS, **metadata, selection=selection, final_methods=methods, hoeffding_half=widths,
                  coverage=coverage, power=power, flags=flags, extension=extension, feasibility=feasibility,
                  disclosure=disclosure, notes=notes, seconds=perf_counter() - start,
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "coverage0c_v2.json").write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    (output / "coverage0c_v2.md").write_bytes(markdown_v2(result).encode())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("audit")
    cmd.add_argument("--output", required=True, type=Path)
    cmd.add_argument("--sims", default=2000, type=int)
    v2 = sub.add_parser("audit-v2")
    v2.add_argument("--output", required=True, type=Path)
    v2.add_argument("--mode", choices=("placeholder", "freeze"), required=True)
    v2.add_argument("--sims", default=10000, type=int)
    v2.add_argument("--target-layouts", default=V2_TARGET_LAYOUTS, type=int)
    args = parser.parse_args()
    if args.command == "audit-v2":
        result = audit_v2(args.output, args.mode, args.sims, args.target_layouts)
        print(f"{result['run_type']} completed in {result['seconds']:.1f} seconds.")
        for name, choice in result["final_methods"].items():
            print(f"{name}: {choice['method']} {choice['kappa']}")
        return
    result = audit(args.output, args.sims)
    print(f"{result['run_type']} completed in {result['seconds']:.1f} seconds.")
    for k, method in result["frozen_methods"].items():
        minimum = min(r["student_coverage"] for r in result["coverage"] if r["estimand"] == k)
        print(f"{k}: {minimum:.4f} {method}")


if __name__ == "__main__":
    main()
