"""Exercise scoring, pairing, inference and resumable CLIs without pretrained weights."""

from collections import Counter
from copy import deepcopy
import csv
import gzip
import hashlib
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.stats import t
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch
import transformers

from experiments.affordance_v2 import litmus as l
from experiments.affordance_v2 import metrics as m
from experiments.affordance_v2 import stimuli as s


class Tokenizer:
    """Collapse title and uppercase forms to test alias handling."""

    padding_side = "right"

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        word = text.strip()
        base = {"yes": 0, "no": 4, "a": 8, "b": 12}[word.lower()]
        return [base + 2 * text.startswith(" ") + word.islower()]


def test_exact_surface_union_normalizes_over_the_whole_vocabulary():
    ids = l.candidate_ids(Tokenizer())
    assert ids == {"Yes": [0, 1, 2, 3], "No": [4, 5, 6, 7], "A": [8, 9, 10, 11], "B": [12, 13, 14, 15]}
    logits = torch.arange(36).reshape(2, 18).float() / 4
    scores = l.merged_log_probs(logits, ids)
    for i, row in enumerate(scores):
        weights = np.exp(logits[i].numpy().astype(float))
        for key, tokens in ids.items():
            assert row[key] == pytest.approx(math.log(weights[tokens].sum() / weights.sum()), abs=1e-6)
        assert sum(map(math.exp, row.values())) < 1


@pytest.mark.parametrize("tokens", [[1, 2], [], [4]])
def test_rejects_inexact_or_ambiguous_token_sets(tokens):
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: tokens)
    with pytest.raises(ValueError):
        l.candidate_ids(tokenizer)


def _planned(group):
    for name, image in group["images"].items():
        image["image"] = f"{group['group_id']}/{name}.png"
    return l.plan_trials(group)


def test_paired_prompt_inventory_and_exact_cue_images():
    group = s.plan_groups(n_groups=1)[0]
    plan = _planned(group)
    assert Counter(row["task"] for row in plan) == {
        "single_reach": 20, "dual_conflict": 6, "diagnostic_controls": 7, "natural_hybrid": 8}
    assert len(plan) == 41 and sum(bool(row["image"]) for row in plan) == 38
    for trial in plan:
        a, b = trial["candidates"]
        normal, reversed_prompt = trial["prompts"]
        assert f"{a} or {b}" in normal
        assert reversed_prompt == normal.replace(f"{a} or {b}", f"{b} or {a}")
        assert f"{a} or {b}" not in reversed_prompt
        if trial["template"].startswith("vis_"):
            assert trial["variant"] in s.CONFLICT
            assert trial["image"] == group["images"][trial["variant"]]["image"]
        if trial["template"].startswith("text_"):
            assert trial["image"] is None
            assert normal == group["diagnostic_controls"][trial["template"]]["prompt"]
        if trial["task"] == "natural_hybrid":
            assert trial["template"] in ("pos_A", "neg_A")
    dual = next(r for r in plan if r["template"] == "dual_pos")
    assert dual["prompts"][0] == ("In which panel, A or B, can the pivoting arm reach the center dot "
                                   "of its button? Answer A or B.")


@pytest.mark.parametrize("template,sign", [("pos_A", 1), ("neg_B", -1), ("dual_pos", 1), ("dual_neg", -1)])
def test_log_odds_use_canonical_order_then_reverse_negative_semantics(template, sign):
    plan = _planned(s.plan_groups(n_groups=1)[0])
    trial = next(r for r in plan if r["template"] == template)
    a, b = trial["candidates"]
    row = l.score_pair(trial, [{a: -1.0, b: -4.0}, {a: -2.0, b: -1.0}])
    assert [o["log_odds"] for o in row["orders"]] == [3, -1]
    assert [o["options"] for o in row["orders"]] == [[a, b], [b, a]]
    assert row["order_flip"] and row["prediction"] == a and row["log_odds"] == 1
    assert row["semantic_log_odds"] == sign
    assert row["semantic_margin"] == sign * (1 if row["truth"] == a else -1)
    assert row["correct"] == (row["semantic_margin"] > 0)
    with pytest.raises(ValueError, match="two option orders"):
        l.score_pair(trial, [{a: -1, b: -2}])


def test_paired_group_bootstrap_and_t_interval_match_direct_computation():
    delta = np.array([0.71, -0.4, 0.5, 0.77, 0.35, -0.01])
    paired = m.PairedGroups(len(delta))
    result = paired.mean(delta)
    draws = np.random.default_rng(20261222).choice(delta, (1000, len(delta)), replace=True).mean(axis=1)
    assert result["bootstrap_ci"] == pytest.approx(np.percentile(draws, [2.5, 97.5]))
    half = t.ppf(0.975, 5) * delta.std(ddof=1) / np.sqrt(6)
    assert result["t_ci"] == pytest.approx([delta.mean() - half, delta.mean() + half])
    assert result["valid_bootstraps"] == 1000


def test_auc_ties_balanced_accuracy_and_non_linear_resampling():
    y = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 0], [0, 1, 0]], dtype=bool)
    scores = np.array([[1, 1, -2], [1, 2, 3], [-1, 2, -1], [0, 0, 0]])
    paired = m.PairedGroups(4)
    auc = paired.reach_auc(y, scores)
    balanced = paired.balanced_accuracy(y, (scores >= 0) == y)
    assert auc["estimate"] == pytest.approx(roc_auc_score(y.ravel(), scores.ravel()))
    assert balanced["estimate"] == pytest.approx(balanced_accuracy_score(y.ravel(), (scores >= 0).ravel()))
    indices = np.random.default_rng(s.SEED).integers(4, size=(1000, 4))

    def direct(idx):
        values = scores[idx]
        pos, neg = values[y[idx]], values[~y[idx]]
        return np.mean((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg))

    assert auc["bootstrap_ci"] == pytest.approx(np.percentile([direct(idx) for idx in indices], [2.5, 97.5]))
    deleted = np.array([direct(np.delete(np.arange(4), i)) for i in range(4)])
    half = t.ppf(0.975, 3) * np.sqrt(3 / 4 * np.sum((deleted - deleted.mean()) ** 2))
    assert auc["t_ci"] == pytest.approx([auc["estimate"] - half, auc["estimate"] + half])
    undefined = m.PairedGroups(1).reach_auc(np.array([[False]]), np.array([[1]]))
    assert undefined["estimate"] is None and undefined["t_ci"] == [None, None]
    assert undefined["valid_bootstraps"] == 0 and undefined["bootstrap_ci"] == [None, None]


def _synthetic(count=8):
    """Noiseless oracle for sign, unit and aggregation checks."""
    rows = []
    for g in s.plan_groups(n_groups=count):
        batch = []
        for trial in _planned(g):
            a, b = trial["candidates"]
            strength = 8 if trial["truth"] == a else -8
            if trial["task"] in ("single_reach", "natural_hybrid"):
                spec = g["images"][trial["variant"]]
                strength = (spec["L"] - spec["d"]) / 16
            odds = strength * trial["polarity"]
            probs = [{a: -10 + (odds + bias) / 2, b: -10 - (odds + bias) / 2} for bias in (-2, 2)]
            batch.append(l.score_pair(trial, probs))
        rows.append(batch)
    return rows


def test_all_metrics_slopes_minimum_and_qualifying_pairs():
    rows = _synthetic(60)
    stats = m.compute_metrics(rows)
    assert sum(len(r) * 2 for r in rows) == 4920
    assert all(v["valid_bootstraps"] == 1000 for task in stats.values() for v in task.values())
    single = stats["single_reach"]
    for name in ("balanced_accuracy", "reach_auc", "arm_slope", "dist_slope", "polarity_consistency"):
        assert single[name]["estimate"] == pytest.approx(1)
    assert single["dist_minus_arm_slope"]["t_ci"] == pytest.approx([0, 0])
    assert single["order_flip_rate"]["estimate"] > 0
    assert all(stat["estimate"] == 1 for stat in stats["natural_hybrid"].values())
    assert all(stat["estimate"] == 1 for stat in stats["diagnostic_controls"].values())
    assert stats["dual_conflict"]["conflict_min_margin"]["estimate"] == 8
    assert m.evaluate_gates(stats)["go"]

    # Opposite condition errors give min(mean far, mean short) = .5 and mean(group min) = 0.
    for i, group in enumerate(rows):
        for row in group:
            if row["task"] == "dual_conflict" and row["variant"] == s.CONFLICT[i % 2]:
                row["correct"] = False
                row["semantic_margin"] *= -1
            if row["qualifying_donor"] and row["variant"].endswith("_out"):
                row["semantic_log_odds"] = 1
    stats = m.compute_metrics(rows)
    dual = stats["dual_conflict"]
    assert dual["conflict_min_accuracy"]["estimate"] == 0.5
    assert dual["conflict_mean_accuracy"]["bootstrap_ci"] == [0.5, 0.5]
    assert dual["conflict_min_accuracy"]["bootstrap_ci"][0] < 0.5
    assert stats["natural_hybrid"]["paired_sign_flip_accuracy"]["estimate"] == 0
    assert stats["natural_hybrid"]["endpoint_accuracy"]["estimate"] == 0.75


def test_distance_minus_arm_uses_paired_groups_and_the_inward_direction():
    rows = _synthetic(12)
    for i, group in enumerate(rows):
        for trial in group:
            if trial["task"] != "single_reach":
                continue
            factor = i / 8
            delta = {"arm_long": factor, "arm_short": -factor,
                     "radial_in": 2 * factor, "radial_out": -2 * factor}
            trial["semantic_log_odds"] += delta.get(trial["variant"], 0)
    single = m.compute_metrics(rows)["single_reach"]
    direct = m.PairedGroups(12).mean(np.arange(12) / 8)
    for key in ("estimate", "bootstrap_ci", "t_ci"):
        assert single["dist_minus_arm_slope"][key] == pytest.approx(direct[key])
    assert single["dist_slope"]["estimate"] > single["arm_slope"]["estimate"] > 1


def test_study_verdict_distinguishes_negative_incomplete_and_smoke():
    decisions = {name: {"go": False} for name in ("qwen2", "qwen25", "qwen3")}
    assert l.study_verdict(decisions, 60, s.SEED) == "NO-GO"
    del decisions["qwen3"]
    assert l.study_verdict(decisions, 60, s.SEED) == "INCOMPLETE"
    decisions["qwen25"]["go"] = True
    assert l.study_verdict(decisions, 60, s.SEED) == "GO"
    assert l.study_verdict(decisions, 4, s.SEED) == "SMOKE"
    assert l.study_verdict(decisions, 60, s.SEED + 1) == "SMOKE"


def _thresholds():
    def metric(value, low):
        return dict(estimate=value, bootstrap_ci=[low, 1], t_ci=[0, 1])

    return {
        "dual_conflict": {
            "conflict_far_wins_accuracy": metric(0.75, 0.60001),
            "conflict_short_wins_accuracy": metric(0.75, 0.60001),
            "dual_pos_accuracy": metric(0.65001, 0.5), "dual_neg_accuracy": metric(0.65001, 0.5)},
        "single_reach": {
            "balanced_accuracy": metric(0.75, 0.65001), "reach_auc": metric(0.80, 0.6),
            "arm_slope": metric(0.1, 0.0001), "dist_slope": metric(0.1, 0.0001)},
    }


@pytest.mark.parametrize("task,key,field,value", [
    ("dual_conflict", "conflict_far_wins_accuracy", "estimate", 0.74999),
    ("dual_conflict", "conflict_short_wins_accuracy", "estimate", 0.74999),
    ("dual_conflict", "conflict_far_wins_accuracy", "lower", 0.6),
    ("dual_conflict", "conflict_short_wins_accuracy", "lower", 0.6),
    ("dual_conflict", "dual_pos_accuracy", "estimate", 0.65),
    ("dual_conflict", "dual_neg_accuracy", "estimate", 0.65),
    ("single_reach", "balanced_accuracy", "estimate", 0.74999),
    ("single_reach", "balanced_accuracy", "lower", 0.65),
    ("single_reach", "reach_auc", "estimate", 0.79999),
    ("single_reach", "arm_slope", "lower", 0.0),
    ("single_reach", "dist_slope", "lower", 0.0),
    ("single_reach", "dist_slope", "lower", None),
])
def test_preregistered_edge_cases_and_either_gate_suffices(task, key, field, value):
    stats = _thresholds()
    passing = m.evaluate_gates(stats)
    assert passing["gate1"] and passing["gate2"] and passing["go"]
    if field == "lower":
        stats[task][key]["bootstrap_ci"][0] = value
    else:
        stats[task][key]["estimate"] = value
    verdict = m.evaluate_gates(stats)
    assert verdict["gate1"] == (task != "dual_conflict")
    assert verdict["gate2"] == (task != "single_reach")
    assert verdict["go"]
    stats["dual_conflict"]["dual_neg_accuracy"]["estimate"] = 0.65
    stats["single_reach"]["arm_slope"]["bootstrap_ci"][0] = -0.01
    assert not m.evaluate_gates(stats)["go"]


class MockProcessor:
    def __init__(self):
        self.tokenizer = Tokenizer()
        self.image_processor = SimpleNamespace(do_image_splitting=True)
        self.chat_template = "mock"
        self.batches = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        content = messages[0]["content"]
        return ("<image>" if content[0]["type"] == "image" else "") + content[-1]["text"]

    def __call__(self, text, padding, return_tensors, add_special_tokens, **kwargs):
        assert padding and return_tensors == "pt" and not add_special_tokens
        assert self.tokenizer.padding_side == "left"
        visual = "images" in kwargs
        assert all(t.startswith("<image>") == visual for t in text)
        self.batches.append((visual, len(text)))
        ids = torch.tensor([[0, int("Answer No or Yes" in t or "Answer B or A" in t)] for t in text])
        batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
        if visual:
            assert len(kwargs["images"]) == len(text)
            assert all(im.size == (448, 448) and im.mode == "RGB" for im in kwargs["images"])
            batch["pixel_values"] = torch.ones((len(text), 1))
        return batch


class MockModel:
    def __init__(self, drift=False):
        self.drift = drift
        self.calls = 0
        self.options = []

    def to(self, device):
        assert device == "cpu"
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask, use_cache, pixel_values=None, **kwargs):
        assert not use_cache and not torch.is_grad_enabled()
        self.options.append(kwargs)
        self.calls += 1
        logits = torch.zeros(len(input_ids), 2, 18)
        logits[:, 0, :] = 50
        logits[:, -1, 0:4] = (2.0 - 3.0 * input_ids[:, -1:]) + (self.calls if self.drift else 0)
        logits[:, -1, 8:12] = 1
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("name,cls,prefix", [
    ("qwen2", "Qwen2VLForConditionalGeneration", "eed13092ef92e448dd6875b2a00151bd3f7db0ac"),
    ("qwen25", "Qwen2_5_VLForConditionalGeneration", "cc594898137f460bfe9f0759e9844b3ce807cfb5"),
    ("qwen3", "Qwen3VLForConditionalGeneration", "0c351dd01ed8"),
    ("idefics3", "Idefics3ForConditionalGeneration", "fddb4ff79181"),
])
def test_native_loader_pins_processor_model_and_forward_options(monkeypatch, name, cls, prefix):
    model, processor = MockModel(), MockProcessor()
    proc, load = Mock(return_value=processor), Mock(return_value=model)
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", proc)
    monkeypatch.setattr(getattr(transformers, cls), "from_pretrained", load)
    scorer = l.Scorer(name, "cpu", 16)
    repo, sha, _ = l.MODELS[name]
    assert len(sha) == 40 and sha.startswith(prefix)
    proc.assert_called_once_with(repo, revision=sha)
    load.assert_called_once_with(repo, revision=sha, dtype=torch.bfloat16, attn_implementation="sdpa")
    assert processor.image_processor.do_image_splitting == (name != "idefics3")
    scorer._batch(["Test"], [l.Image.new("RGB", (448, 448))])
    scorer._batch(["Test"], [])
    assert model.options == ([{}, {}] if name == "qwen2" else [{"logits_to_keep": 1}] * 2)


@pytest.fixture(scope="module")
def smoke_data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("smoke")
    s.generate(folder, max_groups=4)
    return folder


def test_run_resume_and_export_cli(monkeypatch, smoke_data, tmp_path):
    model, processor = MockModel(), MockProcessor()
    processor.tokenizer.padding_side = "left"
    monkeypatch.setattr(l, "load_model", lambda *_: (model, processor))
    output, export = tmp_path / "runs", tmp_path / "archive"
    args = ["run", "--model", "qwen3", "--device", "cpu", "--data", str(smoke_data),
            "--output", str(output), "--batch-size", "16"]
    l.main(args)
    root = output / "qwen3"
    assert sum(n for visual, n in processor.batches if visual) == 4 * 76 + 8
    assert sum(n for visual, n in processor.batches if not visual) == 4 * 6
    assert max(n for _, n in processor.batches) == 16
    assert l.read_json(root / "determinism.json")["max_abs_error"] == 0
    first = root / "groups" / "g000" / "result.json"
    receipt = root / "groups" / "g000" / "complete.json"
    assert l.read_json(receipt)["result_sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    checked = l.read_json(first)["trials"][0]
    assert checked["log_odds"] == pytest.approx(0.5, abs=1e-6)
    assert [o["log_odds"] for o in checked["orders"]] == pytest.approx([2.0, -1.0], abs=1e-6)
    assert checked["order_flip"]
    original = first.stat().st_mtime_ns
    processor.batches.clear()
    l.main(args)
    assert processor.batches == [(True, 8)] and first.stat().st_mtime_ns == original
    (root / "groups" / "g003" / "complete.json").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        l.summarize(output)
    processor.batches.clear()
    l.main(args)
    assert sum(n for _, n in processor.batches) == 82 + 8
    l.main(["summarize", "--output", str(output), "--export", str(export)])
    summary = l.read_json(export / "summary.json")
    assert summary["trial_count"] == 41 * 4 and summary["ordered_prompt_count"] == 82 * 4
    assert l.read_json(export / "go_nogo_verdict.json")["verdict"] == "SMOKE"
    trials = json.loads(gzip.decompress((export / "per_trial.json.gz").read_bytes()))
    assert len(trials) == 164 and all(len(r["orders"]) == 2 for r in trials)
    assert all(r["model"] == "qwen3" for r in trials)
    headline = list(csv.DictReader((export / "headline_metrics.csv").read_text().splitlines()))
    assert {r["task"] for r in headline} == set(summary["models"]["qwen3"]["metrics"])
    # A smoke draw containing only one class has no defined AUC or balanced accuracy.
    labels = np.array([[r["truth"] == "Yes" for r in trials if r["group_id"] == gid
                        and r["task"] == "single_reach"] for gid in ("g000", "g001", "g002", "g003")])
    indices = np.random.default_rng(s.SEED).integers(4, size=(1000, 4))
    sampled = labels[indices].reshape(1000, -1)
    valid = np.count_nonzero(sampled.any(axis=1) & ~sampled.all(axis=1))
    assert valid == 992
    for r in headline:
        expected = valid if r["metric"] in ("reach_auc", "balanced_accuracy") else 1000
        assert int(r["valid_bootstraps"]) == expected
    for line in (export / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ")
        assert hashlib.sha256((export / name).read_bytes()).hexdigest() == sha
        assert (output / name).read_bytes() == (export / name).read_bytes()
    with pytest.raises(ValueError, match="configuration mismatch"):
        l.main(args + ["--batch-size", "8"])
    first.write_text("{}")
    with pytest.raises(ValueError, match="completion receipt"):
        l.summarize(output)
    with pytest.raises(ValueError, match="completion receipt"):
        l.main(args)


def test_replay_drift_fails_before_any_group_is_committed(monkeypatch, smoke_data, tmp_path):
    processor = MockProcessor()
    processor.tokenizer.padding_side = "left"
    monkeypatch.setattr(l, "load_model", lambda *_: (MockModel(drift=True), processor))
    with pytest.raises(RuntimeError, match="replay drift"):
        l.run(smoke_data, tmp_path, "qwen2", device="cpu")
    assert not list(tmp_path.rglob("complete.json"))


def test_replay_uses_absolute_log_probs_even_if_the_odds_are_identical():
    rows = _synthetic(1)[0][:4]
    changed = deepcopy(rows)
    for candidate in ("Yes", "No"):
        changed[0]["orders"][1]["log_probs"][candidate] -= 0.0009
    assert l._replay(rows, changed)["max_abs_error"] == pytest.approx(0.0009)
    for candidate in ("Yes", "No"):
        changed[0]["orders"][1]["log_probs"][candidate] -= 0.0002
    with pytest.raises(RuntimeError, match="replay drift"):
        l._replay(rows, changed)
