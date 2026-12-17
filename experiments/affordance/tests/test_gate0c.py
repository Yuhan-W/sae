import json
import math

import numpy as np
import pytest

from experiments.affordance import dataset, gate0c
from experiments.affordance.behavior import OPTIONS, ORDERS, PRIMARY_IMAGES, build_prompt, plan_rows


CONFIG = dataset.RENDERINGS["S0"]


@pytest.fixture(scope="module")
def groups():
    return dataset.plan_groups("dev")


def _scored(row, m):
    a, b = row["candidates"]
    p = 1 / (1 + math.exp(-m))
    return dict(row, normalized_log_probs={a: math.log(p), b: math.log(1 - p)})


def _judgment_rows(groups, signal=1.0, order_bias=2.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for group in groups:
        for row in plan_rows(group, CONFIG, wording="P1", schedule="full"):
            bias = order_bias if row["order"] == "forward" else -order_bias
            if row["judgment"] == "position":
                base = signal * (1 if row["relative_side"] == "Left" else -1)
            else:
                base = row["polarity"] * signal * row["m"] / 16
            rows.append(_scored(row, base + bias + rng.normal(0, 0.3)))
    return rows


def _probe_rows(groups, signal=1.0, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for group in groups:
        for name in PRIMARY_IMAGES:
            spec = group["images"][name]
            for probe, (eligible, answer) in {
                "probe_button_half": (abs(spec["button"][0] - 224) >= 12, "left" if spec["button"][0] < 224 else "right"),
                "probe_vertical": (spec["button"][1] != spec["pin"][1], "above" if spec["button"][1] < spec["pin"][1] else "below"),
                "probe_base_half": (abs(spec["pin"][0] - 224) >= 15, "left" if spec["pin"][0] < 224 else "right"),
            }.items():
                if not eligible:
                    continue
                for order in ORDERS:
                    row = dict(group_id=group["group_id"], split="dev", image_name=name, judgment=probe, template="P",
                               order=order, answer=answer, candidates=list(OPTIONS[probe]), polarity=None,
                               prompt=build_prompt(None, probe, "P", order, spec))
                    base = signal * (1 if answer == OPTIONS[probe][0] else -1)
                    rows.append(_scored(row, base + rng.normal(0, 0.3)))
    return rows


def test_pairing_cancels_order_bias(groups):
    paired, _ = gate0c.paired_scores(_judgment_rows(groups[:2], signal=0.0, order_bias=3.0, seed=2))
    assert all(abs(r["mbar"]) < 1.5 for r in paired.values())
    assert len(paired) == 2 * 7 * 6


def test_pairing_fails_closed(groups):
    rows = _judgment_rows(groups[:1])
    with pytest.raises(ValueError, match="Missing listing order"):
        gate0c.paired_scores([r for r in rows if not (r["order"] == "reverse" and r["image_name"] == "arc")])
    with pytest.raises(ValueError, match="Duplicate"):
        gate0c.paired_scores(rows + rows[:1])


def test_reach_signal_and_null(groups):
    perfect, _ = gate0c.paired_scores(_judgment_rows(groups, signal=1.0))
    result = gate0c.reach_analysis(perfect, groups, n_draws=300)
    assert result["intervals"]["auc"]["estimate"] == 1.0
    assert result["intervals"]["auc"]["zero_variance"] and not result["intervals"]["auc"]["available"]
    strong, _ = gate0c.paired_scores(_judgment_rows(groups, signal=0.15, seed=4))
    result = gate0c.reach_analysis(strong, groups, n_draws=300)
    assert 0.7 < result["intervals"]["auc"]["estimate"] < 1.0
    assert result["intervals"]["auc"]["provisional"]
    assert result["intervals"]["auc"]["lower"] > result["floors"]["auc"]
    assert all(v > 0 for v in result["slope_by_family_template"].values())
    assert result["auc_groups"] == 18 and len(result["auc_cells"]) == 9
    assert set(result["comparable_pairs"].values()) == {72}
    null, _ = gate0c.paired_scores(_judgment_rows(groups, signal=0.0, seed=3))
    result = gate0c.reach_analysis(null, groups, n_draws=300)
    assert result["intervals"]["auc"]["lower"] < result["floors"]["auc"]


def test_layout_reconstructs_generator(groups):
    rebuilt = gate0c._layout(groups)
    for group in groups:
        for name in PRIMARY_IMAGES:
            for key in ("button", "pin", "relative_side", "image_half", "half_disagrees", "m"):
                assert rebuilt[group["group_id"]][name][key] == group["images"][name][key]


def test_position_analysis_runs(groups):
    probes, _ = gate0c.paired_scores(_probe_rows(groups))
    judgments, _ = gate0c.paired_scores(_judgment_rows(groups))
    result = gate0c.position_analysis(probes, judgments, groups, CONFIG, n_draws=200, n_layouts=50)
    for probe in gate0c.PROBE_LABELS:
        assert result[probe]["labels_match_generator"] and result[probe]["eligibility_matches_generator"]
        assert result[probe]["estimate"] > 0.9
        assert result[probe]["validation"]["reconstruction"]
    assert not result["probe_base_half"]["available"]  # one disagreement group per cell on dev
    assert result["pin_relative"]["estimate"] > 0.9
    assert result["pin_relative"]["validation"]["slot_counts"]["disagree_pos"] == 8
    assert result["pin_relative"]["arc"]["all"]["n_group_template_pairs"] == 60 and result["pin_relative"]["arc"]["all"]["signed_shift"] > 0
    assert result["pin_relative"]["button_only_baseline"]["accuracy"] > 0.9
    assert result["pin_relative"]["arc"]["all"]["n_groups"] == 30
    for kind in (*gate0c.PROBE_LABELS, "pin_relative"):
        validation = result[kind]["validation"]
        assert all(validation[check] for check in gate0c.VALIDATION_CHECKS if check != "exceedance_ok"), kind
        assert "max" in result[kind]["arm_only_control"]


def test_fixed_sum_law_marginals_match_brute_force():
    import itertools
    rng = np.random.default_rng(0)
    weights = rng.random((7, 2))
    weights[2, 0] = 0.0  # forced positive
    weights[5, 1] = 0.0  # forced negative
    k = 3
    law = gate0c.FixedSumLaw(weights, k)
    total, marg = 0.0, np.zeros(7)
    for bits in itertools.product((0, 1), repeat=7):
        if sum(bits) != k:
            continue
        w = np.prod([weights[i, b] for i, b in enumerate(bits)])
        total += w
        marg += w * np.array(bits)
    assert np.allclose(law.marginals, marg / total)
    draws = law.draw(40_000, np.random.default_rng(1))
    assert (draws.sum(axis=1) == k).all() and draws[:, 2].all() and not draws[:, 5].any()
    assert np.allclose(draws.mean(axis=0), marg / total, atol=0.02)


def test_observed_angles_are_admissible(groups):
    for group in groups:
        assert group["phi"] in gate0c.valid_angles(group, (group["sx"], group["sy"]))


def _sampler(groups, kind="probe_vertical"):
    observed = gate0c._derived(gate0c._layout(groups), CONFIG)
    keys = sorted(k for k, v in observed.items() if v[kind][0])
    return gate0c.AssignmentSampler(kind, groups, CONFIG, keys, kind), keys, observed


def test_validation_rejects_constant_and_unsupported_samplers(groups):
    sampler, keys, observed = _sampler(groups, "probe_button_half")
    labels = sampler.labels(observed)
    mask = [observed[k]["probe_button_half"][0] for k in sorted(observed)]
    good = gate0c.validate_sampler(sampler, labels, mask, seed=3, n_layouts=20, n_draws=100)
    assert good["support"] and good["frequencies_ok"] and good["diversity"]
    constant, _, _ = _sampler(groups, "probe_button_half")
    observed_assignment = constant.signs > 0
    constant.assignments = lambda n, rng: np.tile(observed_assignment, (n, 1))
    bad = gate0c.validate_sampler(constant, labels, mask, seed=3, n_layouts=20, n_draws=100)
    assert not (bad["frequencies_ok"] and bad["diversity"])
    assert sampler.forced_groups > 0
    unsupported, _, _ = _sampler(groups, "probe_button_half")
    forced = int(np.flatnonzero((unsupported.weights == 0).any(axis=1))[0])
    zero_col = int(np.flatnonzero(unsupported.weights[forced] == 0)[0])
    original = unsupported.assignments

    def broken(n, rng):
        result = original(n, rng)
        result[:, forced] = bool(zero_col)
        return result

    unsupported.assignments = broken
    assert not gate0c.validate_sampler(unsupported, labels, mask, seed=3, n_layouts=5, n_draws=50)["support"]


def test_welch_df_hand_example():
    reps = {"a": 1.0, "b": 3.0, "c": 2.0, "d": 2.0, "e": 4.0}
    strata = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 1}
    iv = gate0c._student_interval(2.5, reps, strata)
    v0 = 1 / 2 * 2.0          # (n-1)/n * sum sq dev, n=2, mean 2
    v1 = 2 / 3 * (4 / 9 + 4 / 9 + 16 / 9)  # n=3, mean 8/3
    assert iv["se"] == pytest.approx(math.sqrt(v0 + v1))
    assert iv["df"] == pytest.approx((v0 + v1) ** 2 / (v0 ** 2 / 1 + v1 ** 2 / 2))
    assert iv["available"] and iv["provisional"]


def test_strict_inputs(tmp_path, groups):
    judgments, probes = gate0c._expected_plans(groups, CONFIG)
    gate0c._check_plan(probes, probes)
    with pytest.raises(ValueError, match="row keys"):
        gate0c._check_plan([r for r in probes if r["image_name"] != "arc"], probes)
    bad = [dict(r) for r in judgments]
    bad[0]["wording"] = "P0"
    with pytest.raises(ValueError, match="wording"):
        gate0c._check_plan(bad, judgments)
    from experiments.visual_binding.common import digest

    def write(kind, config, run_id=None):
        spec = {"config": config}
        (tmp_path / kind).mkdir(exist_ok=True)
        (tmp_path / kind / "run.json").write_text(json.dumps({"spec": spec, "run_id": run_id or digest(spec)}),
                                                  encoding="utf-8")
        return digest(spec)

    model = dict(gate0c.FROZEN_MODEL, device="cuda")
    judgment = dict(dataset_id=gate0c.DATASET_ID, splits=["dev"], model=model, wording="P1", schedule="full")
    probe = dict(dataset_id=gate0c.DATASET_ID, splits=["dev"], model=model)
    write("j", judgment)
    probe_id = write("p", probe)
    gate0c._calibration_inputs(tmp_path / "j", tmp_path / "p")
    for field, value, message in (("wording", "P0", "P1 wording"), ("dataset_id", "x", "dataset_id")):
        write("j", dict(judgment, **{field: value}))
        with pytest.raises(ValueError, match=message):
            gate0c._calibration_inputs(tmp_path / "j", tmp_path / "p")
    write("j", judgment)
    # A changed model revision that keeps the old run_id must fail the spec digest check.
    write("p", dict(probe, model=dict(model, revision="other")), run_id=probe_id)
    with pytest.raises(ValueError, match="run_id"):
        gate0c._calibration_inputs(tmp_path / "j", tmp_path / "p")
    write("p", dict(probe, model={}))
    with pytest.raises(ValueError, match="frozen model"):
        gate0c._calibration_inputs(tmp_path / "j", tmp_path / "p")


def test_uncertified_output_is_withheld(tmp_path, monkeypatch):
    fake = {"split": "dev", "status": "x", "floors_calibrated": False,
            "reach": {"intervals": {}, "floors": {}, "slope_by_family_template": {}, "auc_by_family_template": {}},
            "position": {}, "pending": []}
    assert "floors withheld" in gate0c.markdown(fake)


def test_certification_requires_registered_counts_and_checks():
    entry = {"observed_phi_valid": True, "labels_match_generator": True, "eligibility_matches_generator": True,
             "validation": {c: True for c in gate0c.VALIDATION_CHECKS}}
    position = {k: dict(entry) for k in (*gate0c.PROBE_LABELS, "pin_relative")}
    assert gate0c._certified(position, gate0c.N_DRAWS, gate0c.N_VALIDATION_LAYOUTS)
    assert not gate0c._certified(position, gate0c.N_DRAWS, 0)
    position["probe_vertical"] = dict(entry, eligibility_matches_generator=False)
    assert not gate0c._certified(position, gate0c.N_DRAWS, gate0c.N_VALIDATION_LAYOUTS)
    position["probe_vertical"] = {k: v for k, v in entry.items() if k != "validation"}
    assert not gate0c._certified(position, gate0c.N_DRAWS, gate0c.N_VALIDATION_LAYOUTS)
