"""Phase 4 offline acceptance tests. No checkpoints or networks are required."""

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest
import torch

from experiments.stroop import attention_hooks as hooks, circuit, counterfactual as cf, dataset as ds
from experiments.stroop import path_closure as p, path_conditions as grid, path_data as data
from experiments.stroop.tests.test_attention_hooks import tiny_backend, tiny_idefics
from experiments.visual_binding.common import atomic_json, digest, read_json


@pytest.fixture(scope="module", autouse=True)
def fast_cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    directory = tmp_path_factory.mktemp("scenes")
    return {split: (directory / split, data.generate(directory / split, split)) for split in data.DATA}


def test_design_and_alignment(splits, tmp_path):
    dev, held = [splits[split][1] for split in (data.DEV, data.OOD)]
    data.check_disjoint(dev, held)
    assert not set(data.UNSEEN_FONTS) & set(ds.TRAIN_FONTS + ds.HELDOUT_FONTS)
    assert not set(data.UNSEEN_WORDS) & set(ds.NEUTRAL_DEV + ds.NEUTRAL_TEST)
    assert set(data.NEW_INKS).isdisjoint(ds.INKS)
    assert data.NEW_INKS == {"pink": "#e63e8e", "brown": "#8c4a1c"}
    for split, (path, manifest) in splits.items():
        assert manifest == data.generate(path, split)
        assert (path / "contact_sheet.png").is_file()
        groups = manifest["groups"]
        assert len(groups) == (30 if split == data.DEV else 48)
        assert set(g["font"] for g in groups) == set(data.FONTS[split])
        assert set(g["N"] for g in groups) == set(data.NEUTRALS[split])
        for key in "ABC":
            assert set(g[key] for g in groups) == set(data.COLORS[split])
        assert sum(g["unseen_color_involved"] for g in groups) == (0 if split == data.DEV else 24)
        assert len({v["image_sha256"] for g in groups for v in g["variants"].values()}) == 6 * len(groups)
        for g in groups:
            cells = {}
            for role, v in g["variants"].items():
                with Image.open(path / v["mask"]) as mask:
                    assert mask.size == (448, 448)
                    x0, y0, x1, y1 = mask.getbbox()
                    center = (x0 + x1) / 2, (y0 + y1) / 2
                    assert center not in cf._legacy_centers(ds.font_dir())
                    cells[role] = np.asarray(mask).reshape(16, 28, 16, 28).any((1, 3))
            rec, neutral, shifted = [cells[k] for k in (cf.REC, cf.ALIGNED, cf.SHIFTED)]
            assert g["glyph_token_iou_aligned"] == (rec & neutral).sum() / (rec | neutral).sum() >= .5
            assert not (rec & shifted).any()
    p.main(["generate", "--split", data.OOD, "--output", str(tmp_path), "--max-groups", "2"])
    small = data.load_dataset(tmp_path)
    assert small["groups"] == held["groups"][:2]
    (tmp_path / small["groups"][0]["variants"][cf.REC]["mask"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="corrupt"):
        data.load_dataset(tmp_path)
    with pytest.raises(ValueError, match="dev_path"):
        p.discover_midlayer(splits[data.OOD][0], tmp_path, None, "qwen2")
    with pytest.raises(ValueError, match="dev_path"):
        p._idefics_discovery(None, None, None, held, [], 16)


def _fixture_backend(model, splits, *, pass_gate=True):
    """Use real decoder widths in heads, small per-head dimensions and a toy image code.

    Encode synthetic labels as the final prompt token only for the gate fixture.
    Its readout is calibrated offline so the strict production gate runs unmodified.
    """
    idefics = model == "idefics3"
    b = tiny_idefics(depth=32, heads=32) if idefics else tiny_backend(model == "qwen25", 28, heads=28)
    name, revision = p._checkpoint(model)
    b.stroop_spec = dict(model=name, revision=revision, dtype="float32", fixture=True)
    b.processor_spec = lambda: dict(fixture=True)
    words = list(data.INKS) + list(ds.NEUTRAL_DEV) + list(data.UNSEEN_WORDS)
    forms = [s for w in words for s in (w, w.capitalize())]
    b.processor.tokenizer.encode = lambda text, add_special_tokens=False: [20 + forms.index(text)]
    labels = {}
    for folder, manifest in splits.values():
        for g in manifest["groups"][:2]:
            for role, variant in g["variants"].items():
                with Image.open(folder / variant["image"]) as img:
                    labels[hashlib.sha256(img.convert("RGB").tobytes()).digest()] = (g, role)

    def prepare(image, questions):
        fingerprint = hashlib.sha256(image.tobytes()).digest()
        group, role = labels[fingerprint]
        prompt = list(data.QUESTIONS.values()).index(questions[0])
        target = group["A"]
        if questions[0] == data.QUESTIONS["word"] or (role == cf.REC and prompt == 0):
            target = group["B"]
        if role == cf.DON:
            target = group["C"]
        last = 60 + words.index(target) if idefics else 10 + prompt
        prefix = [1, 5, 3, 3, 6] if idefics else [5, 3, 3, 6]
        ids = torch.tensor([[7 + fingerprint[0] % 10, *prefix, *([9] if prompt != 1 else []), last]])
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

    b.prepare = prepare
    if idefics:
        with torch.no_grad():
            b.model.lm_head.weight.zero_()
            if pass_gate:
                embeddings = b.model.get_input_embeddings().weight
                embeddings[8:17] = embeddings[7] + .01 * embeddings[8:17]
                ids = torch.tensor([[7, 1, 5, 3, 3, 6, 9, 60 + i] for i in range(8)])
                hidden = b.model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                       use_cache=False).last_hidden_state[:, -1]
                b.model.lm_head.weight[20:36:2] = 10 * torch.linalg.pinv(hidden).T
    return b


def test_gate_failure_is_logged_and_does_not_nominate(splits, tmp_path):
    b = _fixture_backend("idefics3", splits, pass_gate=False)
    with pytest.raises(ValueError, match="dev behavior gate"):
        p.run_idefics3(splits[data.OOD][0], tmp_path, b, dev_data=splits[data.DEV][0], max_groups=2)
    assert [g["image_splitting"] for g in read_json(tmp_path / "idefics3/behavior_gate.json")] == [False, True]
    assert not (tmp_path / "idefics3/idefics3_head_selection.json").exists()


@pytest.mark.parametrize("model", grid.MODELS)
def test_end_to_end_and_resume(model, splits, tmp_path, monkeypatch):
    dev, held = (splits[s][0] for s in (data.DEV, data.OOD))
    root = tmp_path / model
    b = _fixture_backend(model, splits)
    monkeypatch.setattr(hooks, "load_stroop_backend", lambda *args, **kwargs: b)
    args = ["--output", str(tmp_path), "--max-groups", "2", "--dtype", "float32", "--device", "cpu"]
    if model != "idefics3":
        frozen = cf._selection(cf.SELECTIONS[model], model)
        frozen.pop("sha256")
        frozen.update(model=b.stroop_spec)
        path = tmp_path / "phase3.json"
        atomic_json(path, dict(frozen, sha256=digest(frozen)))
        args += ["--model", model]
        p.main(["discover-midlayer", "--data", str(dev), *args])
        mid = read_json(root / "midlayer_selection.json")
        assert set(mid["scores"]) == ({"T0", "T1"} if model == "qwen2" else {"T0"})
        for table in mid["scores"].values():
            assert len(table["heads"]) == 84 and len(table["mlps"]) == 3
            h = table["heads"][0]
            assert h["rebound_score"] == -(h["delta_margin_iw_v"] + h["delta_margin_iw_k"]) / 2
        args = ["run-qwen", "--head-selection", str(path), *args]
    else:
        args = ["run-idefics3", *args]
    args += ["--data", str(held), "--dev-data", str(dev)]
    p.main(args)
    if model == "idefics3":
        selection = read_json(root / p.SELECTION_FILES[model])
        assert np.shape(selection["dla"]["total"]) == (16, 32)
        assert selection["n_errors"] == 2
        assert all(g["passed"] for g in read_json(root / "behavior_gate.json"))
    rows = p._rows(root)
    assert len(rows) == 2
    assert max(r["max_self_abs"] for r in rows) == 0
    cells = p.conditions(model)
    for r in rows:
        assert set(r["effects"]) == set(cells)
        for name, score in r["effects"].items():
            assert "baseline" in score and "batch_logit_drift" in score
            if name.startswith("P2/"):
                assert set(p.WordReadout.metrics) <= set(score)
        assert len([k for k in cells if k.startswith("H3/")]) == 8
        if model == "qwen2":
            assert abs(r["effects"]["P2/T0/upstream_block_word8"]["delta_word8_vis_dla"]) < 1e-5
            assert r["effects"]["P2/T0/upstream_window"]["delta_word8_dla"] != 0.
        if model == "qwen25":
            assert "D2/U_hard/19-21+word_16/vis_ov" in cells
            assert "P2/U_hard/suppress_swap_block_word8/19-21" in cells
    shard = root / "groups" / rows[0]["group_id"]
    stamp = (shard / "result.json").stat().st_mtime_ns
    p.main(args)
    assert (shard / "result.json").stat().st_mtime_ns == stamp
    export = tmp_path / "archive"
    p.main(["summarize", "--output", str(tmp_path), "--export", str(export), "--n-boot", "7"])
    summary = read_json(export / "summary.json")
    assert set(summary["models"]) == {model}
    assert summary == read_json(tmp_path / "summary.json")
    raw = json.loads(gzip.decompress((export / "per_trial.json.gz").read_bytes()))
    assert raw["models"][model]["groups"] == rows
    with (export / "headline_metrics.csv").open() as f:
        assert any(r["cohort"] == "donor_C_error" and r["metric"] == "c_top1" for r in csv.DictReader(f))
    assert summary["models"][model]["max_self_abs"] == 0
    effects = summary["models"][model]["effects"]
    if model == "qwen2":
        upstream = effects["P2/T0/upstream_window"]["all"]
        blocked = effects["P2/T0/upstream_block_word8"]["all"]
        assert upstream["minus_blocked"]["delta_word8_dla"]["estimate"] == pytest.approx(
            upstream["delta_word8_dla"]["estimate"] - blocked["delta_word8_dla"]["estimate"])
        assert "t0_B_t1_A" in effects["P2/T0/joint_path"]
    if model == "idefics3":
        assert effects["D1/T0/word_8/vis_ov"]["donor_C_error"]["n"] == 2
    if model != "idefics3":
        atomic_json(root / "midlayer_selection.json", dict(mid, n_heads=1))
        with pytest.raises(ValueError, match="digest"):
            p.main(args)
        atomic_json(root / "midlayer_selection.json", mid)
        atomic_json(path, dict(frozen, sha256="bad"))
        with pytest.raises(ValueError, match="digest"):
            p.main(args)
    (shard / "result.json").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        p._rows(root)


def test_overlapping_qwen2_joint_path_keeps_both_writes():
    sets = dict(circuit.head_sets(cf._selection(cf.SELECTIONS["qwen2"], "qwen2"), include_ink=False))
    donors = {cf.DON: {layer: {"layer": layer} for layer in circuit.LAYERS}}
    cell = grid.conditions("qwen2")["D1/T0/19-21+word_16/vis_ov"]
    edits = grid.plan(cell, sets, donors)
    assert [(e.mode, e.scope) for e in edits[21]] == [("v_vis", "post"), ("vis_ov", "last")]
    assert edits[21][0].heads is None and edits[21][1].heads == [2]


def test_paired_bootstrap_and_conditional_denominators():
    grid_all = grid.conditions("qwen25")
    names = ["D1/T0/word_8/vis_ov", "D2/U_hard/word_8/vis_ov", "D3/U0/word_8/zero"]
    cells = {k: grid_all[k] for key in names for k in [key, *grid_all[key]["controls"]]}

    def score(winner):
        values = dict(red=-5., blue=-3., green=-4., brown=-7.)
        values[winner] = -1.
        return dict(log_probs=values, prediction=winner)

    rows = []
    for i in range(4):
        row = dict(group_id=f"g{i}", A="red", B="blue", C="green", unseen_color_involved=i >= 2,
                   baselines={"T0": {cf.DON: score("green" if i == 0 else "red")},
                              "U_hard": {cf.DON: score("green" if i > 1 else "red")}}, effects={})
        for name in cells:
            before = "blue" if i == 0 else "red"
            if name.startswith("D3"):
                after = "red"
            elif "random" in name:
                after = "green" if "random0" in name else "blue"
            else:
                after = "green" if i < 2 else "red"
            row["effects"][name] = dict(**score(after), baseline=score(before))
        rows.append(row)
    results = p.summarize_rows(rows, "qwen25", cells=cells)
    d1, d2, d3 = [results[k] for k in names]
    assert d1["all"]["c_top1"]["estimate"] == .5
    assert d1["all"]["c_top1"]["ci95"] == [0., 1.]
    assert d1["donor_C_error"]["c_top1"]["estimate"] == 1
    assert d1["donor_C_error"]["c_gt_b"]["estimate"] == 1
    assert d1["donor_C_error"]["delta_logp_c"]["estimate"] == 3
    assert d1["donor_C_error"]["delta_margin_ca"]["estimate"] == 3
    assert d1["donor_C_error"]["c_top1"]["denominator"] == 1
    assert d1["donor_C_error"]["c_top1"]["small_denominator"]
    assert d1["donor_C_error"]["c_top1"]["degenerate"]
    assert d1["all"]["selected_minus_random"]["c_top1"]["estimate"] == pytest.approx(.3)
    assert d1["all"]["selected_minus_random"]["c_top1"]["ci95"] == pytest.approx([-.2, .8])
    assert d2["donor_C_error"]["n"] == 2 and d2["donor_C_error"]["c_top1"]["estimate"] == 0
    assert d2["classic_color"]["c_top1"]["estimate"] == 1
    assert d2["all"]["induced_c_error"]["denominator"] == 3
    assert d3["all"]["rescue"]["estimate"] == 1
    assert d3["unseen_color"]["rescue"]["estimate"] is None
    assert d3["unseen_color"]["rescue"]["ci95"] == [None, None]
    with pytest.raises(ValueError, match="distinct"):
        p.summarize_rows(rows + rows, "qwen25", cells=cells)
    rows[0]["effects"].pop(names[0])
    with pytest.raises(ValueError, match="Incomplete"):
        p.summarize_rows(rows, "qwen25", cells=cells)


@pytest.mark.parametrize("script", ["phase4a_qwen_path.sbatch", "phase4b_idefics3.sbatch"])
def test_slurm_smoke_commands(script, tmp_path):
    bash = shutil.which("bash")
    assert bash
    path = Path(p.__file__).parent / script
    assert b"\r" not in path.read_bytes()
    subprocess.run([bash, "-n", path.as_posix()], check=True)
    env = dict(os.environ, OUT=tmp_path.as_posix(), PY="echo", MAX_GROUPS="2",
               SLURM_SUBMIT_DIR=path.parents[2].as_posix(), IMAGE_SPLITTING="1")
    result = subprocess.run([bash, path.as_posix()], env=env, capture_output=True, text=True, check=True)
    assert "--split dev_path" in result.stdout and "--split ood_unseen" in result.stdout
    assert "--max-groups 2" in result.stdout and "phase4" in result.stdout
    assert "--export " not in result.stdout and "plot_phase4" in result.stdout
    if script.startswith("phase4a"):
        assert "phase3a_head_selection.json" in result.stdout and "qwen25_head_selection.json" in result.stdout
        assert result.stdout.count("discover-midlayer") == 2 and result.stdout.count("run-qwen") == 2
    else:
        assert "run-idefics3" in result.stdout and "--image-splitting" in result.stdout
