from hashlib import sha256
import json

import numpy as np
import pytest

from experiments.affordance import coverage0c as audit, gate0c as gate


def test_composite_matches_scalar():
    strata = {0: 0, 1: 0}
    intervals = [gate._student_interval(.5, reps, strata) for reps in
                 ({0: .49, 1: .51}, None, {0: .5, 1: .5})]
    h = intervals[0]["upper"] - .5
    lower, upper, mask = audit.composite_bounds(np.full(3, .5), np.array([h, np.nan, 0]), 1.5, .4, "student")
    assert mask.tolist() == [False, True, True]
    np.testing.assert_allclose(lower, [.5 - 1.5 * h, .1, .1])
    np.testing.assert_allclose(upper, [.5 + 1.5 * h, .9, .9])
    for i, interval in enumerate(intervals):
        result = gate.composite_interval(interval, 1.5, .4, "student")
        assert result == dict(lower=lower[i], upper=upper[i], kappa=1.5,
                              method_used="hoeffding" if i else "student")
    for interval in ({}, {"estimate": np.nan}):
        with pytest.raises(ValueError):
            gate.composite_interval(interval, None, .4, "hoeffding")


def test_tails_include_equality():
    row = audit.coverage_v2(np.array([0, 1, -2, -1]), np.array([0, 2, -1, -.5]),
                            np.array([True, False, False, False]), 0)
    assert row == dict(lower_coverage=.75, upper_coverage=.5, two_sided=.25, substituted=1,
                       lower_mc_se=np.sqrt(.75 * .25 / 4))


def test_selection():
    a, b, c, d = audit.ESTIMANDS[:4]
    stages = []

    def evaluate(stage, grid):
        stages.append(stage)
        if stage == "calibrate":
            assert set(grid) == {b, d}
        if stage == "validate":
            assert d not in grid and grid[b] == (1.1,)
        def minimum(name, k):
            failed = (name == d or (name == b and k < 1.1) or (stage == "validate" and name == c))
            return dict(minimum=.969 if failed else .97, split="test_shift", scenario="worst")
        return {n: {k: minimum(n, k) for k in ks} for n, ks in grid.items()}

    selection, methods = audit.select_methods_v2(evaluate)
    assert stages == ["screen", "calibrate", "validate"]
    assert methods[a] == dict(method="student", kappa=1.)
    assert methods[b] == dict(method="student", kappa=1.1)
    assert methods[c] == methods[d] == dict(method="hoeffding", kappa=None)
    assert selection[c]["validation_min"] == .969
    assert selection[c]["validation_split"] == "test_shift"
    assert selection[d]["validation_min"] is None


def test_joint_gates():
    rng = np.random.default_rng(audit.V2_SEEDS["validate"])
    x, y = rng.random((2, 20000)) < .6
    slopes = np.ones((len(x), 8))
    passes = {n: np.ones(len(x), bool) for n in audit.ESTIMANDS}
    passes.update(probe_button_half=x, probe_base_half=y)
    joint = audit.gate_passes(passes, slopes)
    assert joint["horizontal"].mean() == pytest.approx(x.mean() * y.mean(), abs=.01)
    assert joint["reach"].all()
    passes["probe_base_half"] = x
    slopes[0, 7], slopes[1, 0] = 0., -1.
    joint = audit.gate_passes(passes, slopes)
    np.testing.assert_array_equal(joint["horizontal"], x)
    assert np.flatnonzero(~joint["reach"]).tolist() == [0, 1]


def test_template_slopes_preserve_v1_draw_and_rng():
    plans = {n: audit.Jackknife(layout) if n in audit.SLOPES else audit.AucPlan(layout)
             for n, layout in audit.layouts("test_iid").items()}
    a, b = (np.random.default_rng(audit.SEED) for _ in range(2))
    old = audit._draw(a, audit.SCENARIOS[3], 5, plans, False)
    new = audit._draw(b, audit.SCENARIOS[3], 5, plans, False, template_slopes=True)
    assert a.random() == b.random()
    for n in audit.ESTIMANDS:
        np.testing.assert_array_equal(old[n], new[n])
    assert new["reach_template_slopes"].shape == (5, 8)
    means = new["reach_template_slopes"].reshape(5, 2, 4).mean(axis=2)
    np.testing.assert_allclose(means, np.column_stack([old[n][:, 0] for n in audit.SLOPES]), atol=1e-14)


def test_extension_balance():
    name = "probe_base_half"
    layout = audit.layouts("test_iid")[name]
    ext = audit.extended_layout(layout, 1)
    np.testing.assert_array_equal(np.bincount(ext.cells), 2 * np.bincount(layout.cells))
    for c in np.unique(layout.cells):
        original = layout.truth[layout.cells[layout.group] == c]
        np.testing.assert_array_equal(ext.truth[ext.cells[ext.group] == c], np.tile(original, 2))
    assert len(ext.active) == 2 * len(layout.active)
    assert audit.hoeffding_halfwidth(name, ext) < audit.hoeffding_halfwidth(name, layout)


def test_frozen_loader(tmp_path):
    path = tmp_path / "audit.json"
    with pytest.raises(ValueError, match="Missing"):
        gate.load_frozen_methods(path, "")
    choice = dict(method="student", kappa=1.1)
    widths = dict.fromkeys(audit.SPLITS, .4)
    data = dict(version=2, run_type="diagnostic", final_methods=dict.fromkeys(audit.ESTIMANDS, choice),
                hoeffding_half=dict.fromkeys(audit.ESTIMANDS, widths))

    def write():
        raw = json.dumps(data).encode()
        path.write_bytes(raw)
        return sha256(raw).hexdigest()

    with pytest.raises(ValueError, match="freeze"):
        gate.load_frozen_methods(path, write())
    data["run_type"] = "freeze"
    digest = write()
    with pytest.raises(ValueError, match="SHA-256"):
        gate.load_frozen_methods(path, "wrong")
    assert gate.load_frozen_methods(path, digest) == {
        n: dict(**choice, hoeffding_half=widths) for n in audit.ESTIMANDS}
    del choice["kappa"]
    with pytest.raises(ValueError):
        gate.load_frozen_methods(path, write())


def test_freeze_needs_certification(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "RUNS", tmp_path)
    path = tmp_path / "calibration/phase0c_dev.json"
    with pytest.raises(ValueError):
        audit._floors_v2("freeze")
    path.parent.mkdir()
    data = dict(floors_calibrated=False, floors_id="example", floors=dict.fromkeys(audit.ESTIMANDS, .5))
    path.write_bytes(json.dumps(data).encode())
    with pytest.raises(ValueError):
        audit._floors_v2("freeze")
    data["floors_calibrated"] = True
    path.write_bytes(json.dumps(data).encode())
    result = audit.audit_v2(tmp_path, mode="freeze", sims=2, target_layouts=1)
    assert result["floors_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert result["run_type"] == "diagnostic"
    assert len(result["boundary"]) == 14


def test_freeze_rejects_boolean_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "RUNS", tmp_path)
    path = tmp_path / "calibration/phase0c_dev.json"
    path.parent.mkdir()
    floors = dict.fromkeys(audit.ESTIMANDS, .5)
    floors["probe_base_half"] = False
    data = dict(floors_calibrated=True, floors_id="example", floors=floors)
    path.write_bytes(json.dumps(data).encode())
    with pytest.raises(ValueError, match="Missing or invalid Phase 0c floor"):
        audit._floors_v2("freeze")


def test_smoke(tmp_path, monkeypatch):
    # Only synthetic test inputs. A placeholder cannot certify any floor.
    monkeypatch.setattr(audit, "RUNS", tmp_path)
    preview = tmp_path / "reach_dev_preview.json"
    floors = {"auc": 0.55, "slope_radial": 0.005, "slope_arm": 0.006}
    preview.write_text(json.dumps({"floors": floors}), encoding="utf-8")
    audit.audit_v2(tmp_path, mode="placeholder", sims=96, target_layouts=96)
    raw = (tmp_path / "coverage0c_v2.json").read_bytes()
    assert b"NaN" not in raw
    data = json.loads(raw)
    assert data["run_type"] == "diagnostic"
    assert data["floors_id"] is None and "boundary" not in data
    assert len(data["coverage"]) == 72 * 7
    assert len(data["power"]) == 72 * 9
    assert (tmp_path / "coverage0c_v2.md").is_file()
