"""Synthetic checks for the Q4 order-prior analysis."""

import numpy as np
import pytest

from experiments.affordance import debias


def _rows(n_images=16, shuffle=False):
    labels = np.arange(n_images) % 2 == 0
    truths = np.random.default_rng(7).permutation(labels) if shuffle else labels
    rows = []
    for i, (signal, label) in enumerate(zip(labels, truths)):
        group = i // 4
        for order, prior in (("forward", 5), ("reverse", -5)):
            value = prior + (0.5 if signal else -0.5)
            prediction = "left" if value > 0 else "right"
            rows.append({
                "judgment": "position",
                "candidates": ["left", "right"],
                "normalized_log_probs": {
                    "left": -float(np.logaddexp(0, -value)),
                    "right": -float(np.logaddexp(0, value)),
                },
                "order": order,
                "template": "A" if (order == "forward") == (group % 2 == 0) else "B",
                "group_id": f"g{group}",
                "cell": group % 2,
                "image_name": f"i{i}",
                "split": "train",
                "prediction": prediction,
                "correct": (prediction == "left") == label,
                "tie": False,
                "relative_side": "Left" if label else "Right",
                "image_half": "Right" if label else "Left",
                "half_disagrees": True,
            })
    return rows


@pytest.fixture
def analyze(tmp_path, monkeypatch):
    (tmp_path / "run.json").write_text("{}", encoding="utf-8")

    def run(rows, n_boot=20, seed=10):
        monkeypatch.setattr(debias, "load_rows", lambda path: rows)
        return debias.report({"synthetic": tmp_path}, n_boot, seed)["results"]["synthetic"]

    return run


def test_auc_midrank_and_pair_weighting():
    assert debias.auc([1, 1], [1]) == 0.5
    assert debias.auc([2], [1]) == 1.0
    assert debias.auc([], [1]) is None
    assert debias.auc([1], []) is None
    assert debias.pooled_auc([([2], [1]), ([0, 0], [1, 1]), ([], [1])]) == 0.2
    assert debias.pooled_auc([([1], [])]) is None


def test_within_cell_auc_is_invariant_to_cell_offsets(analyze):
    rows = _rows(240, shuffle=True)
    before = analyze(rows)["position"]["within_cell_auc"]
    for row in rows:
        offset = 4 if row["template"] == "A" else -4
        offset += 3 if row["order"] == "forward" else -3
        row["normalized_log_probs"]["left"] += offset
    assert analyze(rows)["position"]["within_cell_auc"] == before


def test_order_average_recovers_signal(analyze):
    position = analyze(_rows())["position"]
    assert position["raw_balanced_accuracy"]["estimate"] <= 0.6
    assert position["order_avg_auc"]["estimate"] >= 0.95
    assert position["oof_balanced_accuracy"]["estimate"] >= 0.95
    assert position["order_avg_geometry_auc"]["estimate"] == 1.0
    assert position["n_threshold_fallback"]["estimate"] == 0
    assert position["n_disagree_rows"]["estimate"] == 32
    assert position["disagree_auc_image_half"]["estimate"] == pytest.approx(
        1 - position["disagree_auc_relative"]["estimate"]
    )


def test_shuffled_truth_and_deterministic_bootstrap(analyze):
    rows = _rows(240, shuffle=True)
    first = analyze(rows, n_boot=40, seed=19)
    assert first == analyze(rows, n_boot=40, seed=19)
    auc = first["position"]["order_avg_auc"]
    assert 0.4 <= auc["estimate"] <= 0.6
    assert auc["n_valid_boot"] == 40


@pytest.mark.parametrize("reach", [False, True])
def test_judgment_truth(reach):
    assert debias.truth({"judgment": "reach_pos", "reach": reach}) == int(reach)
    assert debias.truth({"judgment": "reach_neg", "reach": reach}) == int(not reach)
    assert debias.truth({"judgment": "position", "relative_side": "Left" if reach else "Right"}) == int(reach)


@pytest.mark.parametrize("judgment,candidates", [
    ("probe_vertical", ["above", "below"]),
    ("probe_button_half", ["left", "right"]),
    ("probe_base_half", ["left", "right"]),
])
def test_probe_truth(judgment, candidates):
    for predicted in (0, 1):
        for correct in (False, True):
            row = {"judgment": judgment, "candidates": candidates,
                   "prediction": candidates[predicted], "correct": correct, "tie": False}
            assert debias.truth(row) == int((predicted == 0) == correct)
    row["tie"] = True
    with pytest.raises(ValueError, match="tied"):
        debias.truth(row)


@pytest.mark.parametrize("split", ["test_iid", "test_shift"])
def test_sealed_splits(analyze, split):
    rows = _rows()
    rows[0]["split"] = split
    with pytest.raises(ValueError, match=split):
        analyze(rows)


def test_unpaired_and_single_order_images(analyze):
    rows = _rows()
    paired = analyze(rows[1:])["position"]
    assert paired["n_unpaired_images"]["estimate"] == 1
    forward = [row for row in rows if row.pop("order") == "forward"]
    single = analyze(forward)["position"]
    for field in debias.PAIR_METRICS:
        assert single[field] == {"estimate": None, "interval": None, "n_valid_boot": 0}
    assert single["order_avg_note"] == "single order"


def test_threshold_fallback_counts_images(analyze):
    position = analyze(_rows(4))["position"]
    assert position["n_threshold_fallback"] == {
        "estimate": 4, "interval": [4.0, 4.0], "n_valid_boot": 20,
    }
    assert position["oof_balanced_accuracy"]["estimate"] == 1.0


def test_score_clipping_and_nonfinite_rejection(analyze):
    rows = _rows()
    rows[0]["normalized_log_probs"]["right"] = -100
    assert debias.score(rows[0]) == 20
    rows[0]["normalized_log_probs"]["right"] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        analyze(rows)
