"""Offline acceptance tests for the Phase 4.1 scoring, execution and reporting paths."""

from contextlib import contextmanager
import csv
import gzip
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import subprocess

from matplotlib import font_manager
import numpy as np
from PIL import Image
import pytest
import torch

from experiments.stroop import attention_hooks as hooks, behavior, circuit, counterfactual as cf
from experiments.stroop import path_conditions, path_data as data, phase41_closure as p
from experiments.stroop import phase41_conditions as grid, phase41_summary as stats, plot_phase41 as plot
from experiments.stroop.tests.test_attention_hooks import tiny_backend, tiny_idefics
from experiments.stroop.tests.test_path_closure import _fixture_backend
from experiments.visual_binding.common import atomic_json, digest, read_json


@pytest.fixture(scope="module", autouse=True)
def fast_cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def prompt(first=8, last=10):
    ids = torch.tensor([[first, 5, 3, 3, 6, 9, last]])
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids))


def test_aliases_and_unrestricted_mass():
    assert behavior.surface_forms("red") == ["red", "Red"]
    assert behavior.surface_forms("red", leading_space=True) == ["red", "Red", " red", " Red"]
    forms = ["blue", " red", "Blue", "red", "Red", " Red"]
    scores = np.log([.1, .05, .2, .05, .25, .3])
    seqs = [[4], [3, 6], [5], [3, 6], [2], [1]]
    merged = hooks.merge_logits(["red", "blue"], forms, scores, seqs=seqs)
    assert merged["log_probs"] == pytest.approx(dict(red=np.log(.6), blue=np.log(.3)))
    assert merged["candidate_mass"] == pytest.approx(.9)
    assert merged["bare_candidate_mass"] == pytest.approx(.6)
    assert cf._score_fields(merged)["candidate_mass"] == merged["candidate_mass"]
    assert hooks.merge_logits(["red"], ["red", "Red"], [0., 0.])["candidate_mass"] == 1.
    collision = hooks.merge_logits(["red", "blue"], ["red", "blue"], [-2., -2.], seqs=[[4], [4]])
    assert collision["candidate_mass"] == pytest.approx(np.exp(-2.))


def test_dev_multi_token_forms_and_config_aliases():
    b = tiny_idefics()
    model, revision = p.path._checkpoint("idefics3")
    b.stroop_spec = dict(model=model, revision=revision, dtype="float32")
    forms = {"red": [20], "Red": [20], " red": [30], " Red": [31],
             "lamp": [42], "Lamp": [43, 62], " lamp": [44], " Lamp": [45]}
    b.processor.tokenizer.encode = lambda s, **kw: forms[s]
    candidates = ["red", "lamp"]
    config = p._config(b, "idefics3", dict(dataset_id="tiny", config=dict(candidates=dict(word=candidates))), [], 1)
    assert config["surface_ids"] == forms and config["n_distinct_sequences"] == 7
    x = prompt()
    score = hooks.score_stroop_candidates(b, x, candidates)
    ids = torch.cat([x["input_ids"], torch.tensor([[43]])], 1)
    full = b.forward(dict(input_ids=ids, attention_mask=torch.ones_like(ids)))[0][0].log_softmax(-1)
    assert score["surface_log_probs"]["Lamp"] == pytest.approx(float(full[-2, 43] + full[-1, 62]))
    assert score["candidate_mass"] == pytest.approx(float(full[-2, [20, 30, 31, 42, 44, 45]].exp().sum()
                                                         + (full[-2, 43] + full[-1, 62]).exp()))


@pytest.mark.parametrize("model", ["qwen2", "qwen25", "idefics3", "alias"])
def test_boundary_dla_and_replay(model, monkeypatch):
    qwen = model.startswith("qwen")
    b = tiny_backend(model == "qwen25") if qwen else tiny_idefics()
    candidates = ["red", "blue"]
    surfaces = [s for word in candidates for s in behavior.surface_forms(word, leading_space=not qwen)]
    tokenizer = b.processor.tokenizer
    forms = [s for s in surfaces if model != "alias" or not s.startswith(" ")]
    tokenizer.encode = lambda s, **kw: [20 + forms.index(s.lstrip() if model == "alias" else s)]
    tokenizer.decode = lambda ids: " ".join(map(str, ids))
    expected = list(range(20, 20 + len(forms)))
    assert circuit.ink_ids(b, candidates) == expected
    assert hooks.backend_surface_forms(b, "red") == surfaces[:len(surfaces) // 2]
    x = prompt()
    score = hooks.score_stroop_candidates(b, x, candidates)
    record = circuit.capture_prompt(b, x, [0, 1], (), replay=True, candidates=candidates)
    assert record["score"] == score
    logp = record["logits"].log_softmax(-1)
    assert score["candidate_mass"] == pytest.approx(float(logp[expected].exp().sum()))
    assert 0 < score["candidate_mass"] <= 1.
    assert score["top1_vocab_id"] == int(logp.argmax())
    assert score["top1_vocab_prob"] == pytest.approx(float(logp.max().exp()))
    assert score["top1_vocab_token"] == str(int(logp.argmax()))
    if qwen:
        for word, i in zip(candidates, [20, 22]):
            assert score["log_probs"][word] == np.logaddexp(float(logp[i]), float(logp[i + 1]))
    elif model == "alias":
        assert score["bare_candidate_mass"] == score["candidate_mass"]
    else:
        assert score["bare_candidate_mass"] < score["candidate_mass"]

    h = torch.randn(64, requires_grad=True)
    logits = b.model.lm_head(hooks.decoder(b).norm(h))
    red, blue = torch.tensor(expected).chunk(2)
    exact, = torch.autograd.grad(logits[red].logsumexp(0) - logits[blue].logsumexp(0), h)
    torch.testing.assert_close(circuit.rms_contrast(b, dict(logits=logits, final=h), "red", "blue"), exact)

    check = circuit.check_self
    observed = []

    def verify(*args, **kwargs):
        observed.append(kwargs["candidate_ids"])
        return check(*args, **kwargs)

    monkeypatch.setattr(circuit, "check_self", verify)
    plans = dict(self=circuit.plan_edit("self", layers=[0, 1]), zero=circuit.plan_edit("head_zero", layers=[1]))
    edited, error = circuit.replay(b, record, plans, batch_size=1, paired=True)
    assert observed == [expected, expected] and error < 1e-3
    for item in (edited["self"], edited["zero"], edited["zero"]["baseline"]):
        assert 0 < item["candidate_mass"] <= 1
        assert item["top1_vocab_token"] == str(item["top1_vocab_id"])


def test_greedy_prompt_boundary_self_and_actual_edit(monkeypatch):
    b = tiny_idefics()
    tokenizer = b.processor.tokenizer
    tokenizer.decode = lambda ids: " ".join(str(i) for i in ids)
    x = prompt()
    ids = torch.tensor([[1, 5, 3, 3, 3, 3, 6, 10]])
    x.update(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.randn(1, 1, 3, 8, 8),
             pixel_attention_mask=torch.ones(1, 1, 8, 8, dtype=torch.bool))
    width = ids.size(1)
    native = b.model.generate

    def generate(**kw):
        assert hooks._prompt_width.get() == width
        assert not kw["do_sample"] and not kw["use_cache"] and kw["max_new_tokens"] == 6
        return native(**kw)

    monkeypatch.setattr(b.model, "generate", generate)
    clean = hooks.greedy_generate_stroop(b, x)
    cm = hooks.attention_session(b, [0, 1], None, interventions=circuit.plan_edit("self", layers=[0, 1]))
    assert hooks.greedy_generate_stroop(b, x, hook_cm=cm) == clean
    assert len(clean["generated_ids"]) == 6
    before, after = [], []
    proj = hooks.decoder(b).layers[0].self_attn.o_proj

    @contextmanager
    def instrument():
        first = proj.register_forward_pre_hook(lambda m, a: before.append(a[0].clone()))
        try:
            with hooks.attention_session(b, [0], None, interventions={0: hooks.Intervention("head_zero")}):
                last = proj.register_forward_pre_hook(lambda m, a: after.append(a[0].clone()))
                try:
                    yield
                finally:
                    last.remove()
        finally:
            first.remove()

    hooks.greedy_generate_stroop(b, x, hook_cm=instrument())
    assert hooks._prompt_width.get() is None
    assert [z.size(1) for z in after] == list(range(width, width + 6))
    for u, v in zip(before, after, strict=True):
        assert (u != v).any(-1).nonzero().tolist() == [[0, width - 1]]
        assert v[0, width - 1].count_nonzero() == 0
    assert p.parse_prediction("predicted: reddish! BLUE, red.", ["red", "blue"]) == "blue"
    assert p.parse_prediction("The word is 'River'.", ["red", "river"]) == "river"
    assert p.parse_prediction("brownish or infrared", ["red", "brown"]) is None


@pytest.mark.parametrize("stop", [21, 22])
def test_eos_and_end_of_utterance(stop):
    b = tiny_idefics()
    tokenizer = b.processor.tokenizer
    tokenizer.eos_token_id = 21
    tokenizer.convert_tokens_to_ids = lambda name: 22 if name == "<end_of_utterance>" else None
    tokenizer.decode = lambda ids: "".join({20: " Red", 21: "EOS", 22: "EOU"}[i] for i in ids)
    tokens = iter([20, stop])

    def force(module, args, output):
        output.fill_(-10.)
        output[:, -1, next(tokens)] = 10.

    handle = b.model.lm_head.register_forward_hook(force)
    try:
        assert hooks.greedy_generate_stroop(b, prompt()) == dict(generated_ids=[20, stop], generated_text=" Red")
    finally:
        handle.remove()


@pytest.mark.parametrize("model", ["qwen2", "qwen25"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_clean_clamp_changes_residual_but_restores_visual_write(model, dtype):
    b = tiny_backend(model == "qwen25", depth=28, heads=28)
    b.model.to(dtype)
    head, mid = p._selection_paths(model, None, None)
    sets = dict(read_json(mid)["head_sets"], word_8=read_json(head)["word_heads"]["8"])
    rec = circuit.capture_prompt(b, prompt(), circuit.LAYERS, (), replay=True)
    donor = circuit.capture_prompt(b, prompt(16, 11), circuit.LAYERS, (), capture_post=True)["trace"]
    # A deliberately wrong stored clamp donor exposes any fallback to a captured row.
    donors = {"T1": donor, cf.ALIGNED: donor, "clamp": donor}
    cells = grid.conditions(model)
    name = ("P21/T0/upstream_heads/t1_suppress_8" if model == "qwen2" else "P21/T0/suppress_swap/suppress_8")
    clamp, _ = grid.clamp_paths(model)[name]
    plans = {key: path_conditions.plan(cells[key], sets, donors) for key in (name, clamp)}
    assert all(e.reference_row == 0 for items in plans[clamp].values() for e in items if e.mode == "vis_ov")
    plans["self"] = circuit.plan_edit("self", layers=circuit.LAYERS)
    observer = p.path.WordReadout(b, rec, dict(A="red", B="blue"), sets["word_8"])
    changed = {}

    def probe(i):
        def save(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if len(h) == 4:
                changed[i] = (h[3, -1] - h[0, -1]).abs().max().item()
        return save

    handles = [hooks.decoder(b).layers[i].register_forward_hook(probe(i)) for i in (21, 27)]
    try:
        scores, error = circuit.replay(b, rec, plans, batch_size=2, paired=True, observer=observer)
    finally:
        for handle in handles:
            handle.remove()
    assert error < 1e-3 and changed[21] > 0 and changed[27] > 0
    assert scores[name]["delta_word8_vis_dla"] != 0.
    assert abs(scores[clamp]["delta_word8_vis_dla"]) < (1e-4 if dtype == torch.float32 else 1e-2)
    assert set(observer.metrics) <= scores[clamp].keys()


def test_stable_nomination_uses_all_t0_conflicts():
    rows = []
    for i in range(30):
        t0 = np.zeros((3, 16, 4))
        t0[2, 2:4] = 2.
        if i == 0:
            t0[2, :2] = 9.
        hard = np.zeros_like(t0)
        hard[2, 3:5] = 4.
        rows.append(dict(group_id=str(i), split=data.DEV, T0=dict(error=i == 0, dla=t0),
                         U_hard=dict(error=False, dla=hard)))
    result = p.nominate_idefics3(rows)
    assert result == p.nominate_idefics3(rows)
    assert result["n_conflict"] == 30 and result["dla_population"] == "all_dev_conflicts_T0"
    assert result["head_sets"]["word_8"] == [[l, h] for l in (18, 19) for h in range(4)]
    assert result["bootstrap_draws"] == 200 and result["seed"] == 20261220
    assert 0 < result["bootstrap_top8_mean_jaccard"] <= 1
    assert 0 < result["bootstrap_top8_mean_overlap"] <= 8
    assert result["loo_top8_mean_overlap"] == 8
    assert result["n_T0_errors"] == 1 and result["overlap_with_T0_errors"] == 0
    assert result["overlap_with_U_hard_all"] == 4 and result["n_U_hard_errors"] == 0
    assert result["overlap_with_U_hard_errors"] is None
    p.path._validate_sets(result["head_sets"], ("word_4", "word_8", "word_16"), list(range(16, 32)), 4)
    rows[0]["split"] = data.OOD
    with pytest.raises(ValueError, match="dev_path"):
        p.nominate_idefics3(rows)


def test_exact_p_cohorts_and_paired_clamp_contrasts():
    assert stats.exact_p(7, 0) == stats.exact_p(0, 7) == .015625
    assert stats.exact_p(0, 0) == 1 and stats.exact_p(1, 2) == 1
    groups = list(data._assignments(data.OOD))
    cohorts = stats._cohorts(groups, dict(task="D3"), "idefics3")
    assert {key: mask.sum() for key, mask in cohorts.items()} == {
        "all": 48, "unseen_color": 24, "visible_unseen_color": 16, "classic_color": 24}
    assert all(not stats.visible_unseen_color(g) for g in groups if g["C"] in data.NEW_INKS)
    name = "P21/T0/upstream_window"
    word, randoms = grid.clamp_paths("qwen2")[name]
    cells = {k: grid.conditions("qwen2")[k] for k in (name, word, *randoms)}

    def score(red):
        return dict(prediction="red" if red else "blue", log_probs=dict(red=-1. if red else -3., blue=-2., pink=-5.))

    rows = []
    for i in range(7):
        effects = {k: dict(**score(k == name or k in randoms[:2]), baseline=score(False),
                           delta_word8_dla=i, delta_word8_vis_dla=0., delta_word8_vis_mass=0.) for k in cells}
        rows.append(dict(group_id=str(i), A="red", B="blue", C="pink", effects=effects,
                         baselines={"T0": {cf.REC: score(False)}, "T1": {cf.REC: score(True)}}))
    result = stats.summarize_rows(rows, "qwen2", cells=cells)
    base = result[name]["t0_B_t1_A"]
    assert base["exact_p"] == base["delta_accuracy"]["exact_p"] == .015625
    assert base["unblocked_minus_clamp_word8"]["exact_p"] == .015625
    assert base["unblocked_minus_clamp_random0"]["exact_p"] == 1
    assert base["clamp_word8_minus_clamp_random0"]["exact_p"] == .015625
    assert base["unblocked_minus_clamp_random4"]["exact_p"] == .015625
    assert "exact_p" not in base["unblocked_minus_clamp_random"]
    assert base["unblocked_minus_clamp_word8"]["delta_margin_iw"]["estimate"] == 2.
    assert base["clamp_word8_minus_clamp_random"]["accuracy"]["estimate"] == pytest.approx(-.4)
    assert base["unblocked_minus_clamp_random"]["rescue"]["ci95"] == pytest.approx([.6, .6])
    assert result[word]["all"]["selected_minus_random"]["accuracy"]["estimate"] == pytest.approx(-.4)
    assert result[name]["visible_unseen_color"]["rescue"]["estimate"] is None
    assert result[name]["visible_unseen_color"]["exact_p"] is None
    assert result[name]["all"]["rescue"]["denominator"] == 7
    assert result[name]["all"]["rescue"]["valid_draws"] == 1000


def test_grid_scope_and_coverage():
    q2, q25, idefics = [grid.conditions(m) for m in ("qwen2", "qwen25", "idefics3")]
    assert (len(q2) + 1, len(q25), len(idefics)) == (20, 28, 324)  # Plus Qwen2's self replay.
    for model, cells in (("qwen2", q2), ("qwen25", q25)):
        for name, (word, controls) in grid.clamp_paths(model).items():
            assert cells[word]["controls"] == controls
            for key in (word, *controls):
                first, last = cells[key]["edits"]
                assert [first] == cells[name]["edits"]
                assert first["scope"] == "post" and first["donor"] == ("T1" if model == "qwen2" else cf.ALIGNED)
                assert last["mode"] == "vis_ov" and last["donor"] == "clamp" and last["scope"] == "last"
    for key, cell in idefics.items():
        edit, = cell["edits"]
        if edit["heads"].startswith("word_"):
            assert len(cell["controls"]) == 5 and all(k in idefics for k in cell["controls"])
        if cell["task"] in ("D1", "D2"):
            assert edit["donor"] == cf.DON
        if key.startswith("D4/"):
            assert edit["mode"] in ("vis_ov", "vis_v_fixed_w", "zero")
    assert len([key for key in idefics if key.startswith("D4/")]) == 72
    assert all(f"D3/{t}/word_8/{m}" in idefics for t in ("T0", "U0", "U1", "U_hard")
               for m in path_conditions.RESCUE)
    assert set(grid.GENERATE) <= idefics.keys()


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    root = tmp_path_factory.mktemp("phase41")
    return {s: (root / s, data.generate(root / s, s, 30 if s == data.DEV else 2)) for s in data.DATA}


def _idefics(splits):
    b = _fixture_backend("idefics3", splits)
    words = list(data.INKS) + list(data.NEUTRALS[data.DEV]) + list(data.UNSEEN_WORDS)
    bare = [s for w in words for s in behavior.surface_forms(w)]
    forms = bare + [" " + s for s in bare]
    tokenizer = b.processor.tokenizer
    tokenizer.encode = lambda s, **kw: [20 + forms.index(s)]
    tokenizer.decode = lambda ids: "".join(forms[i - 20] if 20 <= i < 20 + len(forms) else "?" for i in ids)
    # Move the fixture's calibrated answers to the leading-space IDs only.
    with torch.no_grad():
        w = b.model.lm_head.weight
        w[20 + len(bare):36 + len(bare)] = w[20:36].clone()
        w[20:36] = 0
    return b


def test_capture_both_templates_on_all_dev_scenes(splits, tmp_path):
    b = _idefics(splits)
    dev_dir, manifest = splits[data.DEV]
    b.prepare = lambda image, questions: prompt(last=11 if questions == [data.QUESTIONS["U_hard"]] else 10)
    result = p._discover(b, tmp_path, dev_dir, manifest, manifest["groups"], 16)
    assert result["n_conflict"] == 30 and len(result["groups"]) == 30
    assert result["layers"] == list(range(16, 32))
    rows = p.path._rows(tmp_path / "discovery")
    assert all(np.shape(row[t]["dla"]) == (3, 16, 32) for row in rows for t in grid.PRIMARY)
    assert not np.array_equal(rows[0]["T0"]["dla"], rows[0]["U_hard"]["dla"])
    np.testing.assert_allclose(result["dla"]["total"], np.mean([r["T0"]["dla"][2] for r in rows], axis=0))
    with pytest.raises(ValueError, match="dev_path"):
        p._discover(b, tmp_path, *splits[data.OOD], [], 16)


def test_gate_failure_precedes_nomination_and_full_run_requires_frozen_data(splits, tmp_path):
    held = splits[data.OOD][0]
    with pytest.raises(ValueError, match="frozen Phase 4 scenes"):
        p._dataset(held, data.OOD, None)
    b = _fixture_backend("idefics3", splits, pass_gate=False)
    with pytest.raises(ValueError, match="dev behavior gate"):
        p.run_idefics3_v2(held, tmp_path, b, dev_data=splits[data.DEV][0], max_groups=2)
    root = tmp_path / "idefics3"
    assert [g["image_splitting"] for g in read_json(root / "behavior_gate.json")] == [False, True]
    assert not (root / p.SELECTION).exists() and not (root / "run.json").exists()


def _fixture_selections(model, backend, directory, monkeypatch):
    """Pin only the local test models to their own re-sealed copies of the real head sets."""
    paths = p._selection_paths(model, None, None)
    args, pins = [], []
    for option, source in zip(("head-selection", "midlayer-selection"), paths):
        target = directory / f"{model}-{option}.json"
        frozen = read_json(source)
        frozen.pop("sha256")
        frozen["model"] = backend.stroop_spec
        pins.append(digest(frozen))
        atomic_json(target, dict(frozen, sha256=pins[-1]))
        args.extend(["--" + option, str(target)])
    with pytest.raises(ValueError, match="digest"):
        p._selection_paths(model, args[1], args[3])
    monkeypatch.setitem(p.FROZEN, model, pins)
    return args


def _check_figure(summary, export):
    plot.main(["--summary", str(export / "summary.json"), "--output", str(export)])
    pdf = (export / (plot.NAME + ".pdf")).read_bytes()
    assert pdf.startswith(b"%PDF") and b"DejaVuSans" in pdf
    with Image.open(export / (plot.NAME + ".png")) as image:
        assert round(image.info["dpi"][0]) == 300 and min(image.size) > 3500
    with plot.plt.rc_context(plot.theme.THEME):
        fig = plot.figure(summary)
        try:
            fig.canvas.draw()
            assert len(fig.axes) == 9
            assert font_manager.findfont(fig.axes[0].title.get_fontproperties()).endswith("DejaVuSans-Bold.ttf")
            elements = list(fig.texts)
            for ax in fig.axes:
                elements.extend([ax.title, ax.yaxis.label, ax.get_legend(), *ax.get_xticklabels()])
                elements.extend(t for v, t in zip(ax.get_yticks(), ax.get_yticklabels())
                                if ax.get_ylim()[0] <= v <= ax.get_ylim()[1])
            boxes = [e.get_window_extent() for e in elements if e.get_visible()]
            assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
        finally:
            plot.plt.close(fig)


def test_end_to_end_cli_and_exports(splits, tmp_path, monkeypatch):
    args = ["--data", str(splits[data.OOD][0]), "--dev-data", str(splits[data.DEV][0]),
            "--output", str(tmp_path), "--max-groups", "2", "--dtype", "float32", "--device", "cpu"]
    for model in grid.MODELS:
        if model == "idefics3":
            backend = _idefics(splits)
            cmd = ["run-idefics3-v2"]
        else:
            backend = _fixture_backend(model, splits)
            cmd = ["run-qwen-clamp", "--model", model, *_fixture_selections(model, backend, tmp_path, monkeypatch)]
        monkeypatch.setattr(hooks, "load_stroop_backend", lambda *a, **kw: backend)
        p.main([*cmd, *args])
        root = tmp_path / model
        rows = p.path._rows(root)
        assert len(rows) == 2 and max(r["max_self_abs"] for r in rows) < 1e-3
        for row in rows:
            assert row["effects"].keys() == grid.conditions(model).keys()
            for effect in row["effects"].values():
                for item in [effect, effect["baseline"]]:
                    assert 0 <= item["candidate_mass"] <= 1 and 0 <= item["top1_vocab_prob"] <= 1
                    assert "top1_vocab_id" in item and "top1_vocab_token" in item
                if model != "idefics3":
                    assert set(p.path.WordReadout.metrics) <= effect.keys()
        if model == "idefics3":
            gates = read_json(root / "behavior_gate.json")
            assert [g["split"] for g in gates] == [data.DEV, data.OOD] and all(g["passed"] for g in gates)
            assert read_json(root / p.SELECTION)["dla_population"] == "all_dev_conflicts_T0"
            assert all(len(g["prompts"]) == 5 for g in gates)
            for row in rows:
                assert len(row["free_gen"]) == 9
                for gen in row["free_gen"].values():
                    assert len(gen["generated_ids"]) <= 6 and gen["generated_text"]
                    assert gen["matches_forced_choice"] == (gen["parsed_prediction"] == gen["forced_prediction"])
                    assert gen["correct"] == (gen["parsed_prediction"] == gen["target"])
                    if gen["rescue"] is not None:
                        assert gen["rescue"] == (gen["baseline_prediction"] == row["B"] and gen["correct"])
            shard = root / "groups" / rows[0]["group_id"] / "result.json"
            stamp = shard.stat().st_mtime_ns
            p.main([*cmd, *args])
            assert shard.stat().st_mtime_ns == stamp
    export = tmp_path / "export"
    p.main(["summarize", "--output", str(tmp_path), "--export", str(export), "--n-boot", "11"])
    summary = read_json(export / "summary.json")
    assert summary == read_json(tmp_path / "summary.json")
    assert set(summary["models"]) == set(grid.MODELS)
    free = summary["models"]["idefics3"]["free_gen_summary"]
    probe = free["T0/rec_conflict"]["all"]
    assert probe["candidate_mass"]["estimate"] > probe["bare_candidate_mass"]["estimate"]
    assert all("exact_p" in free[name]["all"] for name in grid.GENERATE)
    raw = json.loads(gzip.decompress((export / "per_trial.json.gz").read_bytes()))
    for model in grid.MODELS:
        assert raw["models"][model]["groups"] == p.path._rows(tmp_path / model)
    assert "discovery" in raw["models"]["idefics3"]
    with (export / "headline_metrics.csv").open() as f:
        metrics = list(csv.DictReader(f))
    assert {"selected_minus_random", "unblocked_minus_clamp_word8", "clamp_word8_minus_clamp_random",
            "unblocked_minus_clamp_random", "free_gen"} <= {r["contrast"] for r in metrics}
    assert any(r["metric"] == "delta_accuracy" and r["exact_p"] for r in metrics)
    _check_figure(summary, export)


@pytest.mark.parametrize("filename", ["phase41a_qwen_clamp.sbatch", "phase41b_idefics3.sbatch", "phase41_common.sh"])
def test_burst_syntax_and_positional_smoke(filename, tmp_path):
    path = Path(p.__file__).parent / filename
    bash = shutil.which("bash")
    assert bash and b"\r" not in path.read_bytes() and "#SBATCH --export=NIL" in path.read_text()
    subprocess.run([bash, "-n", path.as_posix()], check=True)
    if filename.endswith(".sh"):
        assert "flock -x" in path.read_text()
        return
    env = dict(os.environ, PY="echo", OUT=tmp_path.as_posix(), IMAGE_SPLITTING="1",
               SLURM_SUBMIT_DIR=path.parents[2].as_posix(), MAX_GROUPS="")
    result = subprocess.run([bash, path.as_posix(), "2"], env=env, check=True, capture_output=True, text=True)
    assert "--max-groups 2" in result.stdout and "--export " not in result.stdout
    assert "phase41_closure summarize" in result.stdout and "plot_phase41" in result.stdout
    if filename.startswith("phase41a"):
        assert result.stdout.count("run-qwen-clamp") == 2
        assert "qwen2/midlayer_selection.json" in result.stdout and "qwen25/midlayer_selection.json" in result.stdout
    else:
        assert "run-idefics3-v2" in result.stdout and "--image-splitting" in result.stdout
