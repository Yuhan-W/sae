"""Check compatibility, token locations, steering edits, and verdict thresholds."""
from pathlib import Path

import pytest

from experiments.visual_binding import selection_pairs as original_pairs
from experiments.visual_binding import selection_steer_generalize as steer
from experiments.visual_binding.dataset import SIDES
from experiments.visual_binding.selection_pairs_ood import TEMPLATES, generate_pairs


def test_original_manifest_unchanged(tmp_path):
    original = tmp_path / "original"
    config = {"dev_groups": 2, "test_groups": 2, "seed": 5, "size": 56}
    prior = original_pairs.generate_pairs(original, **config)
    before = (original / "manifest.json").read_bytes()
    for condition in ("T", "S", "TS"):
        generate_pairs(tmp_path / condition, condition, dev_groups=2, test_groups=2, size=56)
    regenerated = tmp_path / "regenerated"
    assert original_pairs.generate_pairs(regenerated, **config) == prior
    assert (regenerated / "manifest.json").read_bytes() == before
    assert original_pairs.generate_pairs(original, **config) == prior
    assert (original / "manifest.json").read_bytes() == before


@pytest.mark.parametrize("condition", ["T", "TS"])
def test_heldout_templates_locate_sites(tmp_path, tiny_backend, monkeypatch, condition):
    data = tmp_path / condition
    manifest = generate_pairs(data, condition, dev_groups=1, test_groups=0, size=56)
    group = manifest["groups"][0]
    suffix = " Answer with one word."
    assert manifest["config"]["question_suffix"] == suffix
    tokenizer = tiny_backend.processor.tokenizer
    capture = steer.capture_sites
    seen = []

    def check_capture(backend, inputs, layers, positions):
        ids = inputs["input_ids"][0]
        side = SIDES[len(seen) % 2]
        assert ids[positions["position"]].item() == tokenizer.convert_tokens_to_ids(side)
        assert positions["position"] < positions["final"] == len(ids) - 1
        assert ids[positions["final"]].item() == tokenizer.convert_tokens_to_ids("assistant")
        seen.append(side)
        return capture(backend, inputs, layers, positions)

    monkeypatch.setattr(steer, "capture_sites", check_capture)
    rows = list(steer.capture_condition_group(tiny_backend, data, group, [2], score_baselines=False))
    assert [row["template"] for row in rows] == list(range(3))
    assert seen == list(SIDES) * 3
    for row in group["queries"]:
        side = "left" if row["role"] == "receiver" else "right"
        assert row["question"] == TEMPLATES[row["template"]].format(side=side) + suffix


@pytest.mark.parametrize("condition", ["T", "S", "TS"])
def test_condition_excludes_original_quadruples(tmp_path, condition):
    original_data = tmp_path / "original"
    original = original_pairs.generate_pairs(original_data, dev_groups=2, test_groups=2, size=56)
    manifest = generate_pairs(tmp_path / condition, condition, size=56, exclude=original_data)
    assert manifest["config"]["excluded_dataset_id"] == original["dataset_id"]

    def quadruples(groups):
        roles = ("donor_left", "content", "original", "transfer")
        return {tuple(group["candidates"][role] for role in roles) for group in groups}

    original_quadruples = quadruples(original["groups"])
    dev = quadruples(group for group in manifest["groups"] if group["split"] == "dev")
    test = quadruples(group for group in manifest["groups"] if group["split"] == "test")
    assert len(dev) == len(test) == 60
    assert dev.isdisjoint(test)
    assert (dev | test).isdisjoint(original_quadruples)
    assert {row[1:] for row in original_quadruples} <= {row[1:] for row in dev | test}


def test_evaluate_requires_original_exclusion(tmp_path, tiny_backend):
    original_data = tmp_path / "original"
    data = tmp_path / "T"
    output = tmp_path / "output"
    original_pairs.generate_pairs(original_data, dev_groups=1, test_groups=1, size=56)
    manifest = generate_pairs(data, "T", dev_groups=1, test_groups=1, size=56)
    assert manifest["config"]["excluded_dataset_id"] is None

    with pytest.raises(ValueError, match="Condition T must exclude original dataset"):
        steer.evaluate(original_data, {"T": data}, output, tiny_backend, {}, layer=2)
    assert not output.exists()


@pytest.mark.parametrize("coefficient", [0.0, 2.5])
def test_const_and_random_edits(tmp_path, tiny_backend, monkeypatch, coefficient):
    data = tmp_path / "T"
    manifest = generate_pairs(data, "T", dev_groups=1, test_groups=1, size=56)
    group = manifest["groups"][1]
    capture = steer.capture_condition_group

    def include_baselines(*args, **kwargs):
        for state in capture(*args, **kwargs):
            # The random model supplies real scores, with eligibility forced for this edit test.
            for baseline in state["baseline"].values():
                baseline["correct"] = True
            yield state

    monkeypatch.setattr(steer, "capture_condition_group", include_baselines)
    fit = {"direction": [1.0] + [0.0] * 31, "c": coefficient}
    result = steer.evaluate_group(tiny_backend, Path(data), group, 2, fit, fit, 5)
    for template in range(3):
        rows = [row for row in result["rows"] if row["template"] == template]
        const, = [row for row in rows if row["name"] == "const"]
        assert const["edit_norm"] == coefficient
        if coefficient == 0:
            assert const["d_sel"] == 0.0
            assert const["d_cont"] == 0.0
        random = [row for row in rows if row["name"] == "random"]
        assert [row["draw"] for row in random] == list(range(5))
        assert all(row["edit_norm"] == pytest.approx(const["edit_norm"]) for row in random)


@pytest.mark.parametrize(("accuracy", "flips", "fraction", "random_flips", "expected"), [
    (0.80, 0.70, 0.50, 0.05, "Generalizes"),
    (0.799, 0.70, 0.50, 0.05, "Model fails task"),
    (0.80, 0.699, 0.50, 0.05, "Partial"),
    (0.80, 0.30, 0.50, 0.05, "Partial"),
    (0.80, 0.299, 0.50, 0.05, "Does not generalize"),
    (0.80, 0.70, 0.499, 0.05, "Partial"),
    (0.80, 0.70, 0.50, 0.051, "Partial"),
])
def test_verdict_boundaries(accuracy, flips, fraction, random_flips, expected):
    assert steer.verdict(accuracy, flips, fraction, random_flips) == expected
