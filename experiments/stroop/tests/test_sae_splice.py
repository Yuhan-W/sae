"""CPU checks for the dev-neutral splice experiment and its training report."""

from collections import defaultdict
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

from experiments.sae_analysis.sae import TopKSAE, save_checkpoint
from experiments.stroop import dataset, sae_splice as splice, sae_summary
from experiments.stroop.tests.test_transfer import FAKE_SPEC, FakeBackend
from experiments.visual_binding.common import atomic_json, digest, file_hash, read_json


def test_loss_and_recovery():
    scores = np.log([1., 2., 3., 4., 5., 6.])
    assert splice.ink_loss(scores, 1) == pytest.approx(-np.log(2 / 21))
    row = dict(group_id="g", site="a", L_clean=0.2, L_replay=0.2, L_mean=1.2, L_mean_pooled=0.4,
               L_splice={"0": 0.3}, clean_correct=True)
    cell = splice._cell([row], 0, 100, np.random.default_rng(1))
    assert cell["accepted_splice"] is True
    assert cell["recovery"] == pytest.approx(0.9)
    assert cell["ci95"] == pytest.approx([0.9, 0.9])
    assert cell["recovery_replay"] == cell["recovery"]
    assert cell["ci95_replay"] == cell["ci95"]
    assert cell["replay_ok"] is True
    assert cell["recovery_pooled"] == pytest.approx(0.5)
    assert cell["ci95_pooled"] == pytest.approx([0.5, 0.5])
    cell = splice._cell([{**row, "L_mean": 0.25}], 0, 100, np.random.default_rng(1))
    assert cell["accepted_splice"] == "uninformative"
    assert cell["recovery"] == pytest.approx(-1)


def test_incompatible_image_counts_and_shared_layers(tmp_path):
    def prompts(n):
        yield {"template": 0}, {}, {"a": list(range(n))}, {6: np.ones((n, 2))}, 0.

    with pytest.raises(ValueError, match="Image-token count"):
        splice._means(tmp_path, {"names": ["a6"]}, [2, 1], prompts)
    with pytest.raises(ValueError, match="share a capture layer"):
        next(splice._prompts(None, {}, None, None, ["a6", "c6"], []))


@pytest.mark.parametrize("replay", [1.2, 2.0])
def test_replay_ratio_unavailable_for_nonpositive_gap(replay):
    row = dict(group_id="g", site="c", L_clean=0.2, L_replay=replay, L_mean=1.2,
               L_splice={"0": 0.3}, clean_correct=True)
    cell = splice._cell([row], 0, 10, np.random.default_rng(1))
    assert cell["replay_ratio"] is None
    assert cell["replay_ok"] is False
    assert cell["accepted_splice"] == "uninformative"


@pytest.mark.parametrize(("mean", "reconstruction", "expected"), [
    (0.3, 0.21, True),
    (0.299999, 0.21, "uninformative"),
    (0.3, 0.210001, False),
])
def test_repeated_rows_at_thresholds(mean, reconstruction, expected):
    rows = [dict(site="c", group_id=g, L_clean=0.2, L_replay=0.2, L_mean=mean, L_splice={"0": reconstruction},
                 clean_correct=True) for g in range(48) for _ in range(12)]
    cell = splice._cell(rows, 0, 100, np.random.default_rng(1))
    assert cell["accepted_splice"] == expected


def test_replay_ratio_at_cutoff():
    row = dict(group_id="g", site="c", L_clean=0.3, L_replay=0.4, L_mean=1.4,
               L_splice={"0": 0.4}, clean_correct=True)
    cell = splice._cell([row], 0, 10, np.random.default_rng(1))
    assert cell["replay_ratio"] > 0.10
    assert cell["replay_ok"] is True


def test_clean_prediction_uses_condition_batch(tmp_path, monkeypatch):
    Image.new("L", (56, 56), 255).save(tmp_path / "mask.png")
    Image.new("RGB", (56, 56), dataset.INKS[dataset.COLOR_WORDS[0]]).save(tmp_path / "image.png")
    group = dict(group_id="g", font="fixture", word="sun", mask="mask.png",
                 variants=[dict(variant=ink, image="image.png") for ink in dataset.COLOR_WORDS])
    capture_scores = np.repeat([0., -1e-5, -2., -2., -2., -2.], 2)
    batch_scores = np.repeat([-1e-5, 0., -2., -2., -2., -2.], 2)

    def near_tie(backend, inputs, layer, positions, conditions, sequences, capture=None):
        if capture is not None:
            return capture_scores[None, :], {2: np.zeros((1, 6), dtype=np.float32)}
        return np.tile(batch_scores, (len(conditions), 1)), None

    backend = FakeBackend()
    monkeypatch.setattr(splice, "run_conditions", near_tie)
    row, inputs, pos, states, capture_loss = next(splice._prompts(tmp_path, group, 56, backend, ["c2"], []))
    measured = splice._measure(backend, inputs, pos["c"], states[2], {"mean_c2_t0": states[2][0]},
                               row, "c2", {}, [], "cpu", [], 2)
    assert capture_scores[::2].argmax() == 0
    assert measured["clean_correct"] is False
    assert measured["L_clean"] == pytest.approx(splice.ink_loss(batch_scores[::2], 0), abs=1e-12)
    assert measured["L_clean"] - capture_loss == pytest.approx(1e-5)


def test_identity_means_and_resume(tmp_path, monkeypatch):
    monkeypatch.setitem(dataset.SPLITS, "dev", {
        "fonts": dataset.TRAIN_FONTS[:1], "words": ("sun", "green", dataset.LETTERS), "layouts": 1})
    data, root, out = (tmp_path / p for p in ("data", "saes", "out"))
    dataset.generate(data, splits=["dev"], size=224)
    names = ["a0", "c2"]
    backend = FakeBackend()
    # Give image positions distinct nonnegative states for the identity SAE.
    def add_position(module, inputs, output):
        hidden = output[0].clone()
        hidden[:, :, 0] += torch.arange(hidden.shape[1], dtype=hidden.dtype) / 16
        return (hidden,)

    backend.blocks[0].register_forward_hook(add_position)
    sae = TopKSAE(6, 6, 6)
    with torch.no_grad():
        sae.W_enc.copy_(torch.eye(6))
        sae.W_dec.copy_(torch.eye(6))
    for name in names:
        monkeypatch.setitem(splice.SAE_NAMES, (name[0], int(name[1:])), name)
        folder = root / f"{name}_s0"
        folder.mkdir(parents=True)
        save_checkpoint(sae, folder / "sae.pt", {})
    with pytest.raises(FileNotFoundError):
        splice.load_splice_saes(root, names, [1], "cpu")

    direct = defaultdict(list)
    writes = defaultdict(list)
    original = splice.run_conditions

    def record(*args):
        result = original(*args)
        if len(args) == 7 and len(direct["a0"]) < 12:
            states = result[1]
            template = len(direct["a0"]) % 2
            direct["a0"].append(states[0])
            direct[f"c2_t{template}"].append(states[2])
        if args[2] == 0:
            for label, _, value in args[4]:
                if label in ("mean", "mean_pooled"):
                    writes[label].append(value)
        return result

    monkeypatch.setattr(splice, "run_conditions", record)
    args = (data, root, out, backend, FAKE_SPEC, names, [0])
    options = dict(max_groups=1, max_batch=3, device="cpu")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        run_id = splice.splice_run(*args, **options)
        calls = backend.calls
        assert splice.splice_run(*args, **options) == run_id
        assert backend.calls == calls
        with np.load(out / "means.npz") as means:
            for key, states in direct.items():
                vectors = np.stack(states) if key == "a0" else np.concatenate(states)
                expected = vectors.mean(axis=0, dtype=np.float64)
                np.testing.assert_allclose(means[f"mean_{key}"], expected)
                assert means[f"count_{key}"] == len(states)
                if key == "a0":
                    pooled = vectors.mean(axis=(0, 1), dtype=np.float64)
                    assert not np.allclose(expected, pooled)
                    np.testing.assert_allclose(means["mean_pooled_a0"], pooled)
                    assert means["count_pooled_a0"] == vectors.shape[0] * vectors.shape[1]
                    for label, baseline in (("mean", expected), ("mean_pooled", pooled)):
                        assert len(writes[label]) == len(states)
                        for write in writes[label]:
                            np.testing.assert_allclose(write, np.broadcast_to(baseline, expected.shape))
        config = read_json(out / "run.json")["spec"]["config"]
        assert config["complete"] is False
        assert {"capture.py", "transfer.py"} <= config["stroop_source_sha256"].keys()
        assert config["sae_source_sha256"] == file_hash(Path(splice.__file__).parents[1] / "sae_analysis" / "sae.py")
        folder = out / "runs" / digest(config) / "groups" / config["group_ids"][0]
        rows = read_json(folder / "rows.json")
        assert len(rows) == 24
        for row in rows:
            assert row["L_splice"]["0"] == pytest.approx(row["L_clean"], abs=1e-5)
            assert row["L_replay"] == pytest.approx(row["L_clean"], abs=1e-6)
            assert ("L_mean_pooled" in row) == (row["site"] == "a")
        summary = splice.summarize(out)
        assert summary["complete"] is False
        assert summary["accepted_splice"] == dict.fromkeys(names, "incomplete")
        assert "Truncated run: verdicts are not certifying." in (out / "splice_summary.md").read_text()
        assert summary["expected_groups"] == 1
        assert summary["expected_prompts_per_cell"] == 12
        assert all(c["full_coverage"] for c in summary["rows"] if c["template"] == "all")
        with pytest.raises(ValueError, match="Splice summary is from a truncated run"):
            sae_summary.summarize(root, out, out, splice=out / "splice_summary.json")
        assert len(summary["rows"]) == 6
        for name in names:
            assert {c["template"] for c in summary["rows"] if c["name"] == name} == {"all", 0, 1}
            ink_cells = [c for c in summary["by_ink"] if c["name"] == name and c["seed"] == 0]
            assert [c["ink"] for c in ink_cells] == list(dataset.COLOR_WORDS)
            for c in ink_cells:
                selected = [r for r in rows if r["site"] == name[0] and r["ink"] == c["ink"]]
                assert c["n_prompts"] == len(selected) == len(dataset.QUESTIONS["ink"])
                assert c["L_mean"] == pytest.approx(np.mean([r["L_mean"] for r in selected]))
        for cell in summary["rows"]:
            assert ("recovery_pooled" in cell) == (cell["name"] == "a0")
            assert ("ci95_pooled" in cell) == (cell["name"] == "a0")
            if cell["gap"] != 0:
                assert cell["recovery"] == pytest.approx(1)
            assert cell["replay_ok"] == (cell["gap"] > 0)
        assert any(c["gap"] >= 0.1 for c in summary["rows"])
        assert next(c for c in summary["rows"] if c["template"] == 1)["clean_accuracy"] == pytest.approx(1/6)
        assert all(b"\r" not in (out / ("splice_summary." + ext)).read_bytes() for ext in ("json", "md"))
        partial_config = {**config, "complete": True, "group_ids": [*config["group_ids"], "unmeasured"]}
        partial_dir = out / "runs" / digest(partial_config)
        partial_id = splice.initialize_run(partial_dir, partial_config)
        atomic_json(out / "run.json", read_json(partial_dir / "run.json"))
        measured = partial_dir / "groups" / config["group_ids"][0]
        atomic_json(measured / "rows.json", rows)
        splice.finish_shard(measured, partial_id, ["rows.json"])
        partial = splice.summarize(out)
        assert partial["complete"] is False
        assert partial["expected_groups"] == 2
        assert partial["expected_prompts_per_cell"] == 24
        pooled = [c for c in partial["rows"] if c["template"] == "all"]
        assert len(pooled) == len(names)
        assert all(not c["full_coverage"] for c in pooled)
        atomic_json(out / "run.json", read_json(folder.parents[1] / "run.json"))

        rows[0]["L_splice"].clear()
        atomic_json(folder / "rows.json", rows)
        splice.finish_shard(folder, run_id, ["rows.json"])
        assert splice.summarize(out)["accepted_splice"][names[0]] == "incomplete"
        save_checkpoint(sae, root / "a0_s0" / "sae.pt", {"revision": 2})
        assert splice.splice_run(*args, **options) != run_id
        assert backend.calls > calls
    finally:
        torch.set_num_threads(threads)


def test_training_acceptance(tmp_path, monkeypatch):
    root, collect, out = (tmp_path / p for p in ("saes", "collect", "out"))
    checkpoint = root / "a6_s0" / "sae.pt"
    checkpoint.parent.mkdir(parents=True)
    save_checkpoint(TopKSAE(2, 2, 2), checkpoint, {})
    atomic_json(collect / "visual" / "run.json", {"run_id": "test"})
    atomic_json(checkpoint.with_name("config.json"), {
        "layer": 6, "train_provenance": {"run_id": "test", "n_shards": 0}, "text_val_every": 3})
    metrics = {"val": {"fvu": 0.8, "l0": 2, "dead_fraction": 0}, "train": {"dead_fraction": 0.09}}
    atomic_json(checkpoint.with_name("metrics.json"), metrics)
    monkeypatch.setattr(sae_summary, "completed_layer_paths", lambda *args: [])
    monkeypatch.setattr(sae_summary, "_validation_subsets", lambda *args: {})
    args = (root, collect, out)
    legacy = sae_summary.summarize(*args)
    assert legacy["rows"][0]["accepted"] is False
    files = [out / f"sae_summary.{ext}" for ext in ("md", "json")]
    legacy_bytes = [p.read_bytes() for p in files]
    path = tmp_path / "splice.json"
    report = {"complete": True, "sae_sha256": {"a6_s0": file_hash(checkpoint)}, "rows": [
        {"name": "a6", "seed": 0, "template": "all", "full_coverage": True, "recovery": 0.90 - 1e-14, "gap": 0.1 - 1e-14,
         "recovery_replay": 0.90 - 1e-14, "replay_ok": True, "replay_ratio": 0.,
         "recovery_pooled": 0.1}], "by_ink": [{"name": "a6", "seed": 0, "ink": "red", "recovery": 0.0}]}
    atomic_json(path, report)
    assert sae_summary.summarize(*args, splice=path)["rows"][0]["accepted"] is True
    report["rows"][0]["full_coverage"] = False
    atomic_json(path, report)
    with pytest.raises(ValueError, match="incomplete pooled coverage"):
        sae_summary.summarize(*args, splice=path)
    report["rows"][0].update(full_coverage=True, recovery_replay=0.89, recovery_pooled=1.)
    atomic_json(path, report)
    assert sae_summary.summarize(*args, splice=path)["rows"][0]["accepted"] is False
    report["rows"][0]["recovery_replay"] = 0.90
    atomic_json(path, report)
    metrics["train"]["dead_fraction"] = 0.10
    atomic_json(checkpoint.with_name("metrics.json"), metrics)
    assert sae_summary.summarize(*args, splice=path)["rows"][0]["accepted"] is False
    report["rows"][0]["gap"] = 0.05
    atomic_json(path, report)
    result = sae_summary.summarize(*args, splice=path)
    assert result["rows"][0]["accepted"] is None
    assert result["saes"]["a6"]["verdict"] == "uninformative"
    assert "n/a" in files[0].read_text()
    report["sae_sha256"]["a6_s0"] = "wrong"
    atomic_json(path, report)
    with pytest.raises(ValueError, match="Splice summary SAE checkpoints differ"):
        sae_summary.summarize(*args, splice=path)
    metrics["train"]["dead_fraction"] = 0.09
    atomic_json(checkpoint.with_name("metrics.json"), metrics)
    sae_summary.summarize(*args)
    assert [p.read_bytes() for p in files] == legacy_bytes


def test_misaligned_capture_fails_splice_acceptance(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    ink = dataset.COLOR_WORDS[0]
    Image.new("L", (56, 56), 255).save(data / "mask.png")
    Image.new("RGB", (56, 56), dataset.INKS[ink]).save(data / "image.png")
    group = dict(group_id="g", font="fixture", word="sun", mask="mask.png",
                 variants=[dict(variant=ink, image="image.png")])
    backend = FakeBackend()
    sequences = backend.candidate_ids([form for word in dataset.COLOR_WORDS
                                       for form in splice.surface_forms(word)])
    original = splice.run_conditions

    def misaligned_capture(backend, inputs, layer, positions, conditions, sequences, capture=None):
        scores, states = original(backend, inputs, layer, positions, conditions, sequences, capture)
        if capture is not None:
            states[2] = np.roll(states[2], 1, axis=1)
        return scores, states

    monkeypatch.setattr(splice, "run_conditions", misaligned_capture)
    row, inputs, positions, states, _ = next(splice._prompts(data, group, 56, backend, ["c2"], sequences))
    h = states[2]
    mean = h[0].copy()
    mean[0] -= 1
    model = TopKSAE(6, 6, 6)
    with torch.no_grad():
        model.W_enc.copy_(torch.eye(6))
        model.W_dec.copy_(torch.eye(6))
    measured = splice._measure(backend, inputs, positions["c"], h, {"mean_c2_t0": mean},
                               row, "c2", {("c2", 0): model}, [0], "cpu", sequences, 5)
    assert measured["L_self"] == pytest.approx(measured["L_clean"], abs=1e-6)
    cell = splice._cell([measured], 0, 10, np.random.default_rng(1))
    assert cell["gap"] >= 0.1
    assert cell["recovery_replay"] == pytest.approx(1.)
    assert cell["replay_ratio"] > 0.10
    assert cell["replay_ok"] is False
    assert cell["accepted_splice"] is False

    root, collect, out = (tmp_path / p for p in ("saes", "collect", "out"))
    checkpoint = root / "c2_s0" / "sae.pt"
    checkpoint.parent.mkdir(parents=True)
    save_checkpoint(model, checkpoint, {})
    atomic_json(collect / "text" / "run.json", {"run_id": "test"})
    atomic_json(checkpoint.with_name("config.json"), {
        "layer": 2, "train_provenance": {"run_id": "test", "n_shards": 0}, "text_val_every": 3})
    atomic_json(checkpoint.with_name("metrics.json"), {
        "val": {"fvu": 0., "l0": 6, "dead_fraction": 0.}, "train": {"dead_fraction": 0.}})
    report = tmp_path / "splice.json"
    atomic_json(report, {"complete": True, "sae_sha256": {"c2_s0": file_hash(checkpoint)},
                         "rows": [dict(name="c2", seed=0, template="all", full_coverage=True, **cell)]})
    monkeypatch.setitem(sae_summary.SAES, "c2", ("text", 2))
    monkeypatch.setattr(sae_summary, "_validation_subsets", lambda *args: {})
    result = sae_summary.summarize(root, collect, out, splice=report)
    seed = next(row for row in result["rows"] if row["name"] == "c2" and row["seed"] == 0)
    assert seed["splice_recovery_replay"] == pytest.approx(1.)
    assert seed["splice_replay_ratio"] == pytest.approx(cell["replay_ratio"])
    assert seed["splice_replay_ok"] is False
    assert seed["accepted"] is False
    markdown = (out / "sae_summary.md").read_text(encoding="utf-8")
    assert "| Replay recovery | Replay ratio |" in markdown


def test_default_reports_match_pre_splice_fixture(monkeypatch):
    from experiments.stroop.tests.test_sae_summary import SAESummaryTests

    # Fixed byte digests from the pre-splice sae_summary on this trained-shard fixture.
    # atomic_json uses native line endings, while the Markdown writer always uses LF.
    expected_json = ("379adf694cd96de2084c0b7e19abdc58e0e495e6e2c3124fc50c1673b366d0c7"
                     if os.linesep == "\r\n" else
                     "944193fd9e41a5a1e88afda7d93bb8c70aa581efd28bafd1bd01a1b5a78991e7")
    expected_md = "612dde48f896f5a34e3438f9d587c7dffd5565b03ef0e815a07f6f4d58dac2c5"
    summarize = sae_summary.summarize
    checked = []

    def check_report(sae_root, collect_root, output):
        result = summarize(sae_root, collect_root, output)
        encoded = (output / "sae_summary.json").read_bytes()
        for path in (sae_root, collect_root):
            encoded = encoded.replace(json.dumps(str(path)).encode(), json.dumps(path.name).encode())
        assert hashlib.sha256(encoded).hexdigest() == expected_json
        assert hashlib.sha256((output / "sae_summary.md").read_bytes()).hexdigest() == expected_md
        checked.append(output)
        return result

    monkeypatch.setattr(sae_summary, "summarize", check_report)
    SAESummaryTests("test_summary_from_trained_shards").test_summary_from_trained_shards()
    assert len(checked) == 1


@pytest.mark.skipif(not shutil.which("bash"), reason="bash is unavailable")
def test_slurm_syntax():
    script = Path(__file__).resolve().parents[1] / "sae_splice.sbatch"
    subprocess.run([shutil.which("bash"), "-n", script.name], cwd=script.parent, check=True)
