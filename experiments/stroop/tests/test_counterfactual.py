"""Fresh-scene design, frozen intervention grid and offline Phase 3.5 audit."""

from collections import Counter
import gzip
import json

import numpy as np
from PIL import Image
import pytest
import torch

from experiments.stroop import attention_hooks, circuit, counterfactual as cf, dataset as ds, plot_phase35
from experiments.stroop.attention_hooks import attention_session, score_stroop_candidates
from experiments.stroop.tests.test_attention_hooks import tiny_backend
from experiments.visual_binding.common import atomic_json, digest, read_json


@pytest.fixture
def fast_cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def test_fresh_design_and_actual_masks(tmp_path):
    with pytest.raises(ValueError, match="at least 2"):
        cf.generate(tmp_path, 1)
    manifest = cf.generate(tmp_path)
    assert manifest == cf.load_dataset(tmp_path)
    assert (tmp_path / "contact_sheet.png").is_file()
    groups = manifest["groups"]
    assert len(groups) == 36
    for key, domain in (("A", ds.COLOR_WORDS), ("B", ds.COLOR_WORDS), ("C", ds.COLOR_WORDS),
                        ("font", ds.TRAIN_FONTS), ("N", ds.NEUTRAL_TEST + ds.NEUTRAL_DEV)):
        assert Counter(g[key] for g in groups) == {item: 6 for item in domain}
    assert [g["N"] for g in groups] == list(ds.NEUTRAL_TEST + ds.NEUTRAL_DEV) * 6
    pairs = Counter((g["A"], g["B"]) for g in groups)
    assert Counter(pairs.values()) == {1: 24, 2: 6}
    legacy = cf._legacy_centers(ds.font_dir())
    hashes = set()
    for group in groups:
        assert len({group[k] for k in "ABC"}) == 3
        cells = {}
        for role, key in zip(cf.VARIANTS, "BCNNAB", strict=True):
            v = group["variants"][role]
            assert v["word"] == group[key]
            assert v["ink_hex"] == (ds.BLACK if role == "black_word" else ds.INKS[group["A"]])
            assert v["image_sha256"] not in hashes
            hashes.add(v["image_sha256"])
            with Image.open(tmp_path / v["image"]) as image:
                assert image.size == (448, 448)
            with Image.open(tmp_path / v["mask"]) as mask:
                assert mask.size == (448, 448) and set(np.unique(mask)) == {0, 255}
                box = mask.getbbox()
                assert list(box) == v["ink_bbox"]
                assert min(box) >= 28 and max(box) <= 420
                assert box[2] - box[0] == group["target_width"]
                center = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                assert center not in legacy
                assert (center == (group["cx"], group["cy"])) == (role != cf.SHIFTED)
                cells[role] = np.asarray(mask).reshape(16, 28, 16, 28).any(axis=(1, 3))
        for role, suffix in ((cf.ALIGNED, "aligned"), (cf.SHIFTED, "shifted")):
            rec, other = cells[cf.REC], cells[role]
            iou = (rec & other).sum() / (rec | other).sum()
            assert group[f"glyph_token_iou_{suffix}"] == iou
            assert (iou == 0) == (role == cf.SHIFTED)
    assert len(hashes) == 216
    with pytest.raises(ValueError, match="different configuration"):
        cf.generate(tmp_path, 2)
    (tmp_path / groups[0]["variants"][cf.ALIGNED]["mask"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        cf.load_dataset(tmp_path)


def tiny_selection(path, model):
    """Use real 28-block decoders and fixture-only heads matched to their width."""
    backend = tiny_backend(new=model == "qwen25", depth=28)
    name, revision = cf._checkpoint(model)
    backend.stroop_spec = dict(model=name, revision=revision, dtype="float32", fixture=True)
    # Encode an image-specific token before the visual span. The tiny backend
    # has no image processor, and all six paired backgrounds are identical.
    prepare = backend.prepare
    markers = {}

    def distinct_images(image, questions):
        x = prepare(image, questions)
        marker = markers.setdefault(image.tobytes(), 44 + len(markers))
        ids = torch.cat([torch.tensor([[marker]]), x["input_ids"]], dim=1)
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

    backend.prepare = distinct_images
    heads = [[l, 0] for l in range(20, 28)]
    controls = [[[l, 1 + (i + (i // 3) * l) % 3] for l, _ in heads] for i in range(5)]
    frozen = dict(dataset_id="discovery", split="dev", groups=["dev-0001"], model=backend.stroop_spec,
                  n_heads=4, layers=list(circuit.LAYERS), word_heads={"8": heads},
                  random_matched={"8": controls})
    atomic_json(path, dict(frozen, sha256=digest(frozen)))
    return backend


def test_frozen_grid_and_rejections(tmp_path, fast_cpu):
    path = tmp_path / "selection.json"
    backend = tiny_selection(path, "qwen2")
    frozen, sets = cf._frozen_heads(backend, "qwen2", path)
    assert sets["word_8"] == frozen["word_heads"]["8"]
    assert [sets[name] for name in cf.RANDOM] == frozen["random_matched"]["8"]
    assert len(sets["complement"]) == 13 * 4 - 8
    assert not set(sets["complement"]).intersection(map(tuple, sets["word_8"]))
    cells = cf.conditions()
    assert Counter(k.split("/")[0] for k in cells) == dict(D1=30, D2=30, D3=36, D4=60,
                                                           H1=8, H2=8, H3=8)
    traces = {role: {l: {"role": role} for l in circuit.LAYERS}
              for role in (cf.ALIGNED, cf.SHIFTED, cf.DON)}
    for name, cell in cells.items():
        plan = cf._plan(cell, circuit.LAYERS, sets, traces)
        if name.startswith("H3/"):
            lo, hi = map(int, cell["heads"].split("-"))
            assert list(plan) == list(range(lo, hi + 1))
        elif cell["heads"] == "all_heads":
            assert list(plan) == list(circuit.LAYERS)
        else:
            patched = {(l, h) for l, edit in plan.items() for h in edit.heads}
            assert patched == set(map(tuple, sets[cell["heads"]]))
        for edit in plan.values():
            assert edit.scope == cell["scope"]
            assert (edit.donor or {}).get("role") == cell["donor"]
    with pytest.raises(ValueError, match="checkpoint"):
        cf._frozen_heads(backend, "qwen25", path)
    backend.stroop_spec = dict(backend.stroop_spec, dtype="bfloat16")
    with pytest.raises(ValueError, match="Model differs"):
        cf._frozen_heads(backend, "qwen2", path)
    atomic_json(path, dict(frozen, n_heads=28))
    with pytest.raises(ValueError, match="digest"):
        cf._frozen_heads(backend, "qwen2", path)


def test_two_model_pipeline_resume_and_word_tails(tmp_path, fast_cpu, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "runs"
    cf.main(["generate", "--output", str(data), "--max-groups", "2"])
    groups = cf.generate(data, 2)["groups"]
    for model in ("qwen2", "qwen25"):
        path = tmp_path / f"{model}.json"
        backend = tiny_selection(path, model)
        monkeypatch.setitem(cf.SELECTIONS, model, path)
        monkeypatch.setattr(attention_hooks, "load_stroop_backend", lambda *args: backend)
        cf.main(["run", "--model", model, "--device", "cpu", "--dtype", "float32",
                 "--data", str(data), "--output", str(out), "--max-groups", "2"])
        shard = out / model / "groups" / groups[0]["group_id"]
        stamp = (shard / "rows.json").stat().st_mtime_ns
        cf.run(data, out, backend, model, path, batch_size=16)
        assert (shard / "rows.json").stat().st_mtime_ns == stamp
        assert (shard / "complete.json").exists()
        row, = read_json(shard / "rows.json")
        assert max(row["self_abs"].values()) < 1e-5
        assert (row["effects"]["H1/aligned/all_heads/post/v_vis"]["log_probs"]
                != row["effects"]["H1/shifted/all_heads/post/v_vis"]["log_probs"])
        for key, score in row["effects"].items():
            kind = "word" if "word_read" in key else "ink"
            assert set(score["log_probs"]) == set(ds.CANDIDATES[kind])
        # Check edited garden by explicitly forcing its second token. The edit
        # belongs on the last prompt position even during the extended pass.
        inputs = circuit.inputs_for(backend, data, groups[0]["variants"][cf.REC], question="word")
        heads = read_json(path)["word_heads"]["8"]
        plan = circuit.plan_edit("head_zero", heads=heads)
        cm = attention_session(backend, plan, None, interventions=plan)
        reference = score_stroop_candidates(backend, inputs, ["garden"], hook_cm=cm)
        score = row["effects"]["D4/word_read_conflict/word_8/zero"]
        assert score["log_probs"]["garden"] == pytest.approx(reference["log_probs"]["garden"])
        assert reference["surface_log_probs"]["garden"] < -6
        assert abs(score["log_probs"]["garden"] - reference["surface_log_probs"]["Garden"]) > 1e-5
        if model == "qwen2":
            assert set(cf.summarize(out, n_boot=10)["models"]) == {"qwen2"}
    archive = tmp_path / "archive"
    cf.main(["summarize", "--output", str(out), "--export", str(archive)])
    summary = read_json(out / "summary.json")
    assert set(summary["models"]) == {"qwen2", "qwen25"}
    assert summary["n_boot"] == 1000
    assert summary == read_json(archive / "summary.json")
    plot_phase35.render(out / "figures", archive / "summary.json")
    assert (out / "figures" / (plot_phase35.NAME + ".pdf")).is_file()
    payload = json.loads(gzip.decompress((archive / "per_trial.json.gz").read_bytes()))
    for model, result in summary["models"].items():
        raw = payload["models"][model]
        assert result["n_groups"] == result["n_expected"] == 2
        assert raw["run"]["spec"]["config"]["surface_ids"]["garden"] == [56, 57]
        assert cf.summarize_rows(raw["groups"]) == result["effects"]
    (shard / "rows.json").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt completed shard"):
        cf.summarize(out, n_boot=1)


def test_paired_rates_and_margin_definitions():
    def score(winner, word=False):
        candidates = ds.CANDIDATES["word" if word else "ink"]
        values = dict.fromkeys(candidates, -6.)
        values[winner] = -1.
        return dict(prediction=winner, log_probs=values)

    rows = []
    for i in range(2):
        row = dict(group_id=f"group-{i}", A="red", B="blue", C="green", N="garden", effects={})
        for name, cell in cf.conditions().items():
            task = cell["task"]
            word = cell["question"] == "word"
            before = "blue" if i == 0 else "red"
            if word:
                before = "blue"
            elif cell["receiver"] == cf.ALIGNED:
                before = "red" if i == 0 else "blue"
            base = score(before, word)
            if cell["mode"] == "self" or cell["heads"] in cf.RANDOM:
                result = base
            elif task in ("D1", "D2"):
                result = score("green")
            elif word:
                result = score("garden", word=True)
            else:
                result = score("red" if i == 0 else "blue")
            if task.startswith("H"):
                # A same-shape reference can have different values even with
                # the same winner. Both reported deltas must use this record.
                ref = dict(base["log_probs"], red=base["log_probs"]["red"] - .25)
                result = dict(result, baseline=dict(base, log_probs=ref))
            row["effects"][name] = result
        rows.append(row)

    stats = cf.summarize_rows(rows, n_boot=100)
    redirect = stats["D1/word_8/vis_ov"]
    assert redirect["baseline_b_errors"] == 1
    assert redirect["c_top1"]["estimate"] == redirect["c_top1_on_b_errors"]["estimate"] == 1
    assert redirect["delta_logp_c"]["estimate"] == 5
    assert redirect["delta_margin_cb"]["estimate"] == redirect["delta_margin_ca"]["estimate"] == 7.5
    assert redirect["word_minus_random_mean"]["c_top1"]["ci95"] == [1., 1.]
    intrusion = stats["D2/word_8/vis_v_fixed_w"]
    assert intrusion["baseline_accuracy"]["estimate"] == .5
    assert intrusion["induced_c_error"]["estimate"] == intrusion["induced_any_error"]["estimate"] == 1
    rescue = stats["D3/word_8/zero"]
    assert rescue["baseline_b_errors"] == rescue["flips"] == rescue["lost"] == 1
    assert rescue["rescue"]["estimate"] == 1
    assert rescue["delta_accuracy"]["estimate"] == 0
    assert rescue["delta_accuracy"]["ci95"] == [-1, 1]
    word = stats["D4/word_read_conflict/word_8/vis_v_fixed_w"]
    assert word["delta_margin"]["estimate"] == -10
    assert word["delta_accuracy"]["estimate"] == -1
    for name, metrics in stats.items():
        if name.startswith("H"):
            assert metrics["delta_logp_ink"]["estimate"] == .25
            assert metrics["delta_logp_word"]["estimate"] == 0
            assert metrics["delta_margin_iw"]["estimate"] == .25
    no_errors = cf.summarize_rows(rows[1:], n_boot=5)
    for task, metric in (("D1", "c_top1_on_b_errors"), ("D2", "induced_c_error"), ("D3", "rescue")):
        assert no_errors[f"{task}/word_8/vis_ov"][metric] == dict(estimate=None, ci95=[None, None])
    with pytest.raises(ValueError, match="single record"):
        cf.summarize_rows(rows + rows)
    rows[0]["effects"].pop("D3/random4_8/zero")
    with pytest.raises(ValueError, match="Incomplete"):
        cf.summarize_rows(rows)
