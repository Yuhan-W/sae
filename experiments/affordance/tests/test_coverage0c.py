import json

import numpy as np
import pytest

from experiments.affordance import coverage0c as audit, gate0c as gate


def test_planned_pair_counts():
    for split in audit.SPLITS:
        plans = audit.layouts(split)
        reach = plans["reach_auc"]
        assert audit._influence("reach_auc", reach)[1] == 288
        assert len(reach.active) == 36
        base = plans["probe_base_half"]
        assert np.bincount(base.cells[base.active]).tolist() == [2 if split == "test_iid" else 4] * 15
        relative = plans["pin_relative"]
        assert len(relative.active) == (30 if split == "test_iid" else 31)


def test_hoeffding_counts_incident_pair_only_once():
    # Two positives and two negatives. Group 0 contains one of each and
    # touches three of the four pairs. The other two groups touch two each.
    layout = audit.Layout(np.zeros(3, int), np.array([0, 0, 1, 2]), np.array([1, -1, 1, -1]))
    expected = np.sqrt(np.log(40) / 2 * (.75**2 + 2 * .5**2))
    assert audit.hoeffding_halfwidth("pin_relative", layout) == pytest.approx(expected)


def test_unavailable_and_zero_variance_are_misses():
    assert audit.coverage_hits(np.ones(4), np.array([np.nan, 0., .1, np.inf]), 1.).tolist() == [
        False, False, True, False]
    layout = audit.Layout(np.array([0, 0]), np.arange(2), np.array([1, -1]))
    plan = audit.AucPlan(layout)
    assert np.isnan(plan.half(np.ones((1, 3)))).all()
    singleton = audit.Jackknife(audit.Layout(np.arange(2), np.arange(2), layout.truth))
    assert np.isnan(singleton.half(np.ones((1, 1)))).all()


@pytest.mark.parametrize("separated", [False, True], ids=["tied", "separated"])
def test_planned_iid_degenerate_auc_intervals_are_misses(monkeypatch, separated):
    layouts = audit.layouts("test_iid")
    plans = {name: (audit.Jackknife(layout) if name in audit.SLOPES else audit.AucPlan(layout))
             for name, layout in layouts.items()}

    def fixed_scores(rng, scenario, size, templates, group, truth, n_groups, reach=False):
        scores = (truth >= 0).astype(float) if separated else np.zeros_like(truth)
        return np.broadcast_to(scores, (size, templates, len(truth)))

    monkeypatch.setattr(audit, "_scores", fixed_scores)
    scenario = audit.SCENARIOS[0]
    draws = audit._draw(np.random.default_rng(0), scenario, 2, plans, False)
    widths = {name: audit.hoeffding_halfwidth(name, layout) for name, layout in layouts.items()}
    rows = {row["estimand"]: row for row in audit._scenario(plans, widths, scenario, (0, 0), 2, 2)}
    target = 1. if separated else .5
    for name in ("reach_auc", "probe_button_half", "probe_vertical"):
        plan = plans[name]
        values = draws[name]
        np.testing.assert_allclose(values, target, rtol=0, atol=1e-14)
        assert np.isnan(plan.half(values)).all()
        assert rows[name]["target"] == target
        assert rows[name]["target_mc_se"] == 0.
        assert rows[name]["unavailable"] == 2
        assert rows[name]["student_coverage"] == 0.
        interval = gate._student_interval(values[0, 0], dict(zip(plan.layout.active, values[0, 1:])),
                                          dict(enumerate(plan.layout.cells)), bounded=True)
        assert not interval["available"]
        assert interval["zero_variance"]


def test_freeze_uses_worst_scenario_across_splits():
    rows = [dict(estimand=k, split=s, student_coverage=c) for k, c1, c2 in
            [("a", .99, .9399), ("b", .94, .95)] for s, c in zip(audit.SPLITS, (c1, c2))]
    assert audit.freeze_methods(rows) == {"a": "hoeffding", "b": "student_jackknife"}


def test_batched_pooled_interval_matches_gate_with_ties():
    cells = np.array([0, 0, 0, 1, 1])
    groups = np.array([0, 0, 1, 2, 2, 3, 3, 4])
    truth = np.array([-1, 1, 1, -1, 1, -1, 1, -1])
    plan = audit.AucPlan(audit.Layout(cells, groups, truth))
    scores = np.random.default_rng(33).integers(-2, 3, (2, len(groups)))
    keys = list(zip(groups, range(len(groups))))
    reference = gate._pooled_auc_interval(keys, scores[0], truth > 0, dict(enumerate(cells)))
    values = plan.values(scores[None, :1])
    np.testing.assert_allclose(values[0, 0], reference["estimate"])
    np.testing.assert_allclose(plan.half(values)[0], reference["upper"] - reference["estimate"])
    # Pin-relative averages template statistics before forming its interval.
    def statistic(weights):
        w = np.array([weights.get(g, 1.) for g in groups])
        return np.mean([gate._cell_pair_auc(s, truth > 0, w, np.zeros(len(groups)))[0] for s in scores])
    reps = gate._jackknife(statistic, np.unique(groups), dict(enumerate(cells)))
    np.testing.assert_allclose(plan.values(scores[None])[0], [statistic({}), *reps.values()])


def test_batched_reach_matches_gate_for_full_and_deleted_samples(monkeypatch):
    ls = audit.layouts("test_iid")
    plans = {k: (audit.Jackknife(v) if k in audit.SLOPES else audit.AucPlan(v)) for k, v in ls.items()}
    rng = np.random.default_rng(31)
    scores = rng.integers(-3, 4, (1, 4, 60, 5))
    original = audit._scores
    def fixed(*args, reach=False):
        return scores.reshape(1, 4, -1) if reach else original(*args)
    monkeypatch.setattr(audit, "_scores", fixed)
    values = audit._draw(rng, audit.SCENARIOS[0], 1, plans, False)
    tensor = np.stack([scores[0][..., idx] for idx in ([0, 1, 2], [3, 1, 4])])
    margins = ls[audit.SLOPES[0]].truth.reshape(-1, 3) * 16
    for k in ("reach_auc", *audit.SLOPES):
        plan = plans[k]
        for i in [0, 1, len(plan.weights) - 1]:
            _, auc, _, slopes = gate._reach_statistics(tensor, margins, plan.layout.cells, group_weights=plan.weights[i])
            expected = auc if k == "reach_auc" else slopes[audit.SLOPES.index(k)]
            assert values[k][0, i] == pytest.approx(expected)


def test_audit_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "load_rows", lambda *a, **kw: pytest.fail("Unexpected score read"))
    result = audit.audit(tmp_path, sims=2, target_layouts=3)
    stored = json.loads((tmp_path / "coverage0c.json").read_text())
    assert len(stored["coverage"]) == len(audit.SCENARIOS) * 2 * 7
    assert len(stored["feasibility"]) == 14
    assert stored["frozen_methods"] == result["frozen_methods"]
    assert "## Coverage by scenario" in (tmp_path / "coverage0c.md").read_text(encoding="utf-8")


def test_small_positive_slope_variance_is_not_rounded_away():
    from experiments.affordance import gate0c
    values = np.zeros(4)
    values[0] = 2.22e-13
    assert gate0c._jackknife_stratum_variance(values) > 0
    assert gate0c._jackknife_stratum_variance(values, bounded=True) == 0
    reps = {g: (2.22e-13 if g == 0 else 0.0) for g in range(4)}
    assert gate0c._student_interval(1e-11, reps, {g: 0 for g in range(4)})["available"]
