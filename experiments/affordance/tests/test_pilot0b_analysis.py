"""Synthetic checks for phase 0b train analysis."""

import json
import math

import pytest

from experiments.affordance import behavior, phase0, pilot0b
from experiments.affordance.tests.test_phase0 import synthetic


def test_planned_groups_and_zero_variance():
    values, cells = dict(a=1, b=1), dict(a=0, b=0)
    def estimate(**kwargs):
        return phase0.stratified(values, cells, 1, **kwargs)
    missing = estimate(planned_groups=["a", "b", "c"])
    assert missing["interval"] is None and missing["reason"] == "missing groups"
    assert estimate()["reason"] == "zero variance unresolved" and estimate()["interval"] is None
    width = 2 * math.sqrt(math.log(40) / 4)
    assert estimate(B=2)["interval"] == pytest.approx([1-width, 1+width])
    assert estimate(B=2)["reason"] == "hoeffding"
    assert estimate(analytic_constant=True)["interval"] == [1, 1]


@pytest.mark.parametrize("key", ["wording", "prompt_spec_sha256"])
def test_gate_identity(key):
    with pytest.raises(ValueError, match=key):
        phase0.gate([], {"identity": {key: "original"}}, {key: "different"})


def test_gate_requires_same_dataset_across_disjoint_splits():
    calibration = {"identity": {"dataset_id": "S0", "split_hashes": {"dev": "a"}}}
    scores = {"dataset_id": "S1", "split_hashes": {"test_iid": "b"}}
    with pytest.raises(ValueError, match="dataset identity"):
        phase0.gate([], calibration, scores)
    scores["dataset_id"] = "S0"
    assert phase0.gate([], calibration, scores)["reach_reason"] == "missing groups"


@pytest.mark.parametrize(("change", "message"), [
    ({"model": {"model": "other", "processor": "original"}}, "identity mismatch"),
    ({"model": {"model": "original", "processor": "other"}}, "identity mismatch"),
    ({"model": {"model": "original"}}, "Missing model or processor"),
    ({"scoring": "mean"}, "Unregistered scoring"),
    ({"case_forms": ["lower"]}, "Unregistered scoring"),
])
def test_report_rejects_incomparable_variants_before_ranking(tmp_path, change, message):
    config = dict(model=dict(model="original", processor="original"),
                  scoring="sum_answer_tokens_no_eos", case_forms=["lower", "capitalized"])
    variants = {}
    for name, settings in (("P0_S0", config), ("P1_S0", {**config, **change})):
        path = tmp_path / name
        path.mkdir()
        (path / "run.json").write_text(json.dumps({"spec": {"config": settings}}), encoding="utf-8")
        variants[name] = path
    with pytest.raises(ValueError, match=message):
        pilot0b.report(variants, {"S0": tmp_path}, {"S0": tmp_path}, {"S0": tmp_path})


@pytest.mark.parametrize("label", ["Probe", "Description"])
def test_diagnostics_must_match_variant_processor(label):
    manifest = {"dataset_id": "S0"}
    scoring = {"model": {"model": "original", "processor": "original"}}
    diagnostic = dict(manifest, model={"model": "original", "processor": "other"})
    with pytest.raises(ValueError, match=f"{label} model or processor identity mismatch"):
        pilot0b._diagnostic_identity(diagnostic, manifest, scoring, label)


def test_localization_weights():
    rows = [dict(group_id=g, cell=c, judgment="position", half_disagrees=False,
                 correct=correct, image_name=name)
            for g, c, names, correct in [("a", 0, ["ref", "arc", "rot"], True),
                                         ("b", 0, ["arc"], False), ("c", 1, ["ref"], True)]
            for name in names for _ in behavior.TEMPLATES]
    result = pilot0b.localization_screen(rows, 2)
    assert result["estimate"] == .75 and not result["passed"]


def test_selection():
    def entry(passed, acc, slope):
        return dict(localization=dict(passed=passed), balanced_accuracy=acc, min_slope=slope)
    variants = {k: entry(False, .8, 1.) for k in ("P1_S1", "P0_S1", "P1_S0", "P0_S0")}
    assert [r["variant"] for r in pilot0b.select(variants)["ranking"]] == [
        "P0_S0", "P1_S0", "P0_S1", "P1_S1"]
    variants["P1_S1"] = entry(False, .8, 1.01)
    assert pilot0b.select(variants)["winner"] == "P1_S1"
    variants["P0_S1"] = entry(True, .51, 0.)
    assert pilot0b.select(variants)["winner"] == "P0_S1"


def test_paired_common_images():
    def row(name, order, correct):
        return dict(judgment="probe_button_half", group_id="a", cell=0, image_name=name,
                    order=order, correct=correct)
    s0 = [row(name, order, name == "extra") for name in ("ref", "extra") for order in behavior.ORDERS]
    s1 = [row("ref", order, order == "reverse") for order in behavior.ORDERS]
    result = pilot0b.paired_button_half(s1, s0, 1)
    assert result["common_images"] == 1 and result["estimate"] == .5


def test_first_option_responder():
    rows = synthetic("train")
    for r in rows:
        reverse = (r["replicate"] // 2 + r["cell"] + (r["template"] == "B")) % 2
        r["order"] = behavior.ORDERS[reverse]
        r["first_listed"] = r["prediction"] = behavior.OPTIONS[r["judgment"]][reverse]
        r["correct"] = r["answer"] == r["prediction"]
        r["margin"] = -1 if reverse else 1
        if r["polarity"]:
            r["aligned_margin"] = r["margin"] * r["polarity"]
    table = phase0.order_effects(rows)
    assert len(table) == 24 and sum(record["n"] for record in table) == 2520
    assert all(record["first_listed_frequency"] == 1 for record in table)
    assert pilot0b.localization_screen(rows)["estimate"] == .5
    groups, cells, _ = phase0._index(rows)
    observed = phase0._observed(groups, cells, "train")
    assert observed["balanced_accuracy"]["primary"]["estimate"] == .5
    assert all(s["primary"]["estimate"] == 0 for s in observed["slopes"].values())
