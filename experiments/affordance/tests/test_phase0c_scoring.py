"""Phase 0c scoring: full within-template order schedule and dev grounding probes."""

from collections import Counter

import pytest

from experiments.affordance import behavior
from experiments.visual_binding.common import read_json


class Backend:
    """Scores every surface equally, so every raw row is an exact tie."""

    def prepare(self, image, prompts):
        return prompts

    def score(self, inputs, surfaces):
        return dict(log_probs=[-2.0] * len(surfaces), token_ids=[[1]] * len(surfaces))


def test_full_schedule_rows(v1_manifest):
    group = behavior._planned_groups(v1_manifest, "dev")[0]
    rows = behavior.plan_rows(group, v1_manifest["config"], wording="P1", schedule="full")
    assert len(rows) == 7 * 3 * 2 * 2
    keys = Counter((r["image_name"], r["judgment"], r["template"]) for r in rows)
    assert set(keys.values()) == {2}
    by_key = {}
    for r in rows:
        by_key.setdefault((r["image_name"], r["judgment"], r["template"]), {})[r["order"]] = r
    for pair in by_key.values():
        forward, reverse = pair["forward"], pair["reverse"]
        assert forward["answer"] == reverse["answer"] and forward["candidates"] == reverse["candidates"]
        stem_f, _, suffix_f = forward["prompt"].rpartition(" Answer ")
        stem_r, _, suffix_r = reverse["prompt"].rpartition(" Answer ")
        assert stem_f == stem_r and suffix_f != suffix_r
        assert forward["first_listed"] != reverse["first_listed"]
        assert forward["schedule"] == "full"
    # Forward rows are identical to the forward-schedule rows apart from the schedule label.
    forward_only = behavior.plan_rows(group, v1_manifest["config"], wording="P1", schedule="forward")
    strip = lambda r: {k: v for k, v in r.items() if k != "schedule"}
    assert [strip(r) for r in rows if r["order"] == "forward"] == [strip(r) for r in forward_only]


def test_full_schedule_scoring_and_load(v1_dir, tmp_path, v1_manifest):
    ids = [g["group_id"] for g in behavior._planned_groups(v1_manifest, "dev")[:2]]
    behavior.score_dataset(v1_dir, tmp_path, Backend(), {}, ["dev"], group_ids=ids, wording="P1",
                           schedule="full", expected_dataset_id=v1_manifest["dataset_id"])
    rows = behavior.load_rows(tmp_path, expect_groups=2, expect_rows=2 * 84)
    assert Counter(r["order"] for r in rows) == {"forward": 84, "reverse": 84}
    config = read_json(tmp_path / "run.json")["spec"]["config"]
    assert config["schedule"] == "full" and config["wording"] == "P1"
    with pytest.raises(ValueError):
        behavior.load_rows(tmp_path, expect_rows=2 * 42)


def test_dev_probes(v1_dir, tmp_path, v1_manifest):
    groups = behavior._planned_groups(v1_manifest, "dev")
    assert len(groups) == 30
    behavior._probes(v1_dir, tmp_path, Backend(), v1_manifest, {}, groups[:2])
    rows = behavior.load_rows(tmp_path)
    assert {r["split"] for r in rows} == {"dev"}
    pairs = Counter((r["group_id"], r["image_name"], r["judgment"]) for r in rows)
    assert set(pairs.values()) == {2}
    config = read_json(tmp_path / "run.json")["spec"]["config"]
    assert config["splits"] == ["dev"] and "prompt_spec_sha256" in config


@pytest.mark.parametrize("split", ["test_iid", "test_shift"])
def test_probes_refuse_test_splits(v1_manifest, split):
    with pytest.raises(ValueError):
        behavior._planned_groups(v1_manifest, split)


def test_raw_ties_choose_first_listed(v1_manifest):
    group = next(g for g in v1_manifest["groups"] if g["split"] == "dev")
    rows = behavior.plan_rows(group, v1_manifest["config"], wording="P1", schedule="full")
    scored = [behavior._score_row(row, None, Backend()) for row in rows[:12]]
    assert {r["order"] for r in scored} == {"forward", "reverse"}
    for r in scored:
        assert r["tie"] and r["prediction"] == r["first_listed"]
        assert r["correct"] == (r["first_listed"] == r["answer"])
