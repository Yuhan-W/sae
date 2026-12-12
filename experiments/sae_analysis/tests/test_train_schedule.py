"""Verify scheduled learning rates, source balancing, and periodic validation."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from experiments.sae_analysis import train
from experiments.visual_binding.common import atomic_json, file_hash, finish_shard


@pytest.fixture
def tokens():
    rng = np.random.default_rng(11)
    return rng.normal(size=(64, 8)).astype(np.float32), rng.normal(size=(24, 8)).astype(np.float32)


def assert_models_equal(actual, expected):
    for name, value in actual.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("resample_every", [0, 5])
def test_schedule_defaults_preserve_trajectory(tokens, resample_every):
    options = dict(width=32, k=2, steps=20, batch_size=16, dead_steps=2,
                   resample_every=resample_every, resample_pool=24)
    implicit, _ = train.train_sae(*tokens, **options)
    explicit, metrics = train.train_sae(
        *tokens, **options, lr_warmup=0, lr_decay_frac=0.0, source_sizes=None,
        balance_sources=False, eval_every=0, extra_val_h=None,
    )
    assert_models_equal(implicit, explicit)
    assert metrics["history"][-1]["lr"] == 1.0
    assert metrics["val_history"] == []
    assert "val_sha256" not in metrics
    assert "train_sources" not in metrics
    if resample_every:
        assert any(entry["n_resampled"] for entry in metrics["resample_log"])


def test_learning_rate_schedule(tokens):
    _, metrics = train.train_sae(
        *tokens, width=32, k=2, steps=10, batch_size=16, log_every=1, lr_warmup=2, lr_decay_frac=0.3,
    )
    assert [row["lr"] for row in metrics["history"]] == [0.5, 1, 1, 1, 1, 1, 1, 2 / 3, 1 / 3, 0]


@pytest.mark.parametrize(("sample_size", "first_count"), [(16, 8), (17, 9)])
def test_balanced_sampling(sample_size, first_count):
    generator = torch.Generator().manual_seed(11)
    for _ in range(10):
        indices = train._balanced_indices(sample_size, (40, 24), generator)
        assert len(indices) == sample_size
        assert ((0 <= indices[:first_count]) & (indices[:first_count] < 40)).all()
        assert ((40 <= indices[first_count:]) & (indices[first_count:] < 64)).all()


def test_source_loss_weights():
    task = np.tile([[1.0], [-1.0]], (32, 8)).astype(np.float32)
    extra = task[:2] * 10
    _, metrics = train.train_sae(
        np.concatenate([task, extra]), task[:2], width=32, k=2, steps=2, batch_size=16,
        source_sizes=(64, 2), balance_sources=True,
    )
    variances = np.asarray(metrics["source_variance"])
    weights = np.asarray(metrics["source_weights"])
    assert weights[0] / weights[1] == pytest.approx(100, abs=1e-9, rel=0)
    np.testing.assert_allclose(weights * variances, variances.mean(), atol=1e-9, rtol=0)
    row = metrics["history"][-1]
    assert row["train_loss"] != row["train_mse"]


def test_balanced_resampling(tokens, monkeypatch):
    task, val = tokens
    pool_batches = []
    forward = train.TopKSAE.forward

    def capture_pool(model, batch):
        if len(batch) != 16:
            pool_batches.append(batch.clone())
        return forward(model, batch)

    monkeypatch.setattr(train.TopKSAE, "forward", capture_pool)
    options = dict(width=32, k=2, steps=12, batch_size=16, dead_steps=1,
                   source_sizes=(61, 3), balance_sources=True, resample_every=3, resample_pool=12)
    first, metrics = train.train_sae(task, val, **options)
    second, repeated = train.train_sae(task, val, **options)
    assert_models_equal(first, second)
    assert metrics["resample_log"] == repeated["resample_log"]
    assert pool_batches
    normalized = torch.from_numpy(task) / metrics["scale"]
    for pool in pool_batches:
        matches = (pool[:, None] == normalized).all(dim=2)
        assert matches[:, :61].any(dim=1).sum().item() == 6
        assert matches[:, 61:].sum(dim=0).tolist() == [1, 1, 1]
        assert matches.sum(dim=0).max().item() == 1
    assert metrics["train_sources"] == [train.evaluate(first, task[:61]),
                                        train.evaluate(first, task[61:])]


@pytest.mark.parametrize("eval_every", [4, 5])
def test_periodic_evaluation_preserves_trajectory(tokens, eval_every):
    options = dict(width=32, k=2, steps=15, batch_size=16, dead_steps=2,
                   resample_every=5, resample_pool=24)
    expected, baseline = train.train_sae(*tokens, **options)
    actual, metrics = train.train_sae(*tokens, **options, eval_every=eval_every)
    assert_models_equal(actual, expected)
    assert metrics["resample_log"] == baseline["resample_log"]
    assert [row["step"] for row in metrics["val_history"]] == [*range(eval_every, 15, eval_every), 15]
    assert all(row["val_extra_fvu"] is None for row in metrics["val_history"])
    assert metrics["val_history"][-1]["val_fvu"] == metrics["val"]["fvu"]


def test_resume_with_schedule_balancing_and_evaluation(tokens, tmp_path):
    extra_val = tokens[1] * 2
    options = dict(width=32, k=2, steps=20, batch_size=16, dead_steps=2, log_every=1,
                   lr_warmup=2, lr_decay_frac=0.3, source_sizes=(40, 24), balance_sources=True,
                   eval_every=4, extra_val_h=extra_val)
    expected, uninterrupted = train.train_sae(*tokens, **options)
    path = tmp_path / "train_state.pt"
    _, partial = train.train_sae(*tokens, **options, state_path=path, stop_at_step=10)
    assert partial["val_history"] == uninterrupted["val_history"][:2]

    with pytest.raises(ValueError, match="Training state mismatch: lr_decay_frac"):
        train.train_sae(*tokens, **{**options, "lr_decay_frac": 0.2}, state_path=path, resume=True)
    with pytest.raises(ValueError, match="Training state mismatch: val_sha256"):
        train.train_sae(tokens[0], tokens[1] * 3, **options, state_path=path, resume=True)
    actual, resumed = train.train_sae(*tokens, **options, state_path=path, resume=True)
    assert_models_equal(actual, expected)
    assert resumed["val_history"] == uninterrupted["val_history"]
    assert resumed["val_history"][-1]["val_extra_fvu"] == train.evaluate(actual, extra_val)["fvu"]


def test_cli_balance_sources(tokens, tmp_path, capsys):
    output = tmp_path / "out"
    args = [
        "--standin", "--standin-d", "8", "--layer", "6", "--output", str(output),
        "--width", "16", "--k", "2", "--steps", "3", "--batch-size", "8", "--device", "cpu",
        "--max-train-tokens", "40", "--balance-sources",
    ]
    with pytest.raises(SystemExit) as error:
        train.main(args)
    assert error.value.code == 2
    assert "--balance-sources requires --extra-train-tokens" in capsys.readouterr().err

    extra_path = tmp_path / "extra.npy"
    np.save(extra_path, tokens[1])
    train.main([*args, "--extra-train-tokens", str(extra_path)])
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert config["balance_sources"] is True
    assert metrics["source_sizes"] == [40, 24]
    assert len(metrics["train_sources"]) == 2


def test_cli_unbalanced_extra_tokens_preserve_trajectory(tokens, tmp_path, monkeypatch):
    extra_path = tmp_path / "shape_L6.npy"
    np.save(extra_path, tokens[0])
    output = tmp_path / "out"
    original = train.train_sae

    def compare(train_h, val_h, **options):
        assert options["balance_sources"] is False
        assert options["source_sizes"] == (40, 61)
        expected, baseline = original(train_h, val_h, **{**options, "source_sizes": None})
        actual, metrics = original(train_h, val_h, **options)
        assert_models_equal(actual, expected)
        assert metrics["resample_log"] == baseline["resample_log"]
        assert any(entry["n_resampled"] for entry in metrics["resample_log"])
        assert metrics["train_sources"] == [train.evaluate(actual, rows)
                                            for rows in (train_h[:40], train_h[40:])]
        return actual, metrics

    monkeypatch.setattr(train, "train_sae", compare)
    train.main([
        "--standin", "--standin-d", "8", "--layer", "6", "--output", str(output),
        "--width", "32", "--k", "2", "--steps", "12", "--batch-size", "8", "--device", "cpu",
        "--max-train-tokens", "40", "--extra-train-tokens", str(extra_path),
        "--extra-val-fraction", "0.05", "--dead-steps", "1", "--resample-every", "3",
        "--resample-pool", "24",
    ])
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["source_sizes"] == [40, 61]
    assert len(metrics["train_sources"]) == 2


def test_completed_seed_settings_check(tmp_path):
    sbatch = Path(__file__).resolve().parents[2] / "stroop" / "sae_train.sbatch"
    snippet = sbatch.read_text(encoding="utf-8").split('if "$PY" -c \'\n', 1)[1].split("\n' ", 1)[0]
    output = tmp_path / "c21_s0"
    output.mkdir()
    (output / "sae.pt").touch()
    shards = tmp_path / "collect" / "text"
    other_shards = shards.with_name("visual")
    for directory in (shards, other_shards):
        atomic_json(directory / "run.json", {"run_id": "collection"})
        shard = directory / "shards" / "s00000"
        shard.mkdir(parents=True)
        (shard / "layer_21.npz").touch()
        (shard / "layer_24.npz").touch()
        finish_shard(shard, "collection", ["layer_21.npz", "layer_24.npz"])
    extra = tmp_path / "extra.npy"
    extra.write_bytes(b"extra token file")
    other_extra = tmp_path / "other.npy"
    other_extra.write_bytes(b"different extra token file")
    config = {"train_provenance": {"shards_dir": str(shards), "run_id": "collection", "n_shards": 1},
              "extra_train_token_sources": [{"path": str(extra), "sha256": file_hash(extra)}],
              "layer": 21, "seed": 0, "text_val_every": 10, "extra_val_fraction": 0.05,
              "max_extra_tokens": 352000}
    (output / "config.json").write_text(json.dumps(config), encoding="utf-8")
    metrics = {"width": 16, "k": 32, "steps": 6000}
    (output / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    args = [sys.executable, "-c", snippet, str(output)]
    requested = ["16", "32", "6000", "0", "0", "0", "0", "", "", str(shards), "21", "352000", "0", "10", "0.05",
                 str(extra)]
    matching = subprocess.run([*args, *requested], capture_output=True, text=True)
    assert matching.returncode == 0, matching.stderr
    for index, key, replacement in (
        (0, "width", "32"), (1, "k", "16"), (2, "steps", "3000"),
        (3, "lr_warmup", "10"), (4, "lr_decay_frac", "0.5"),
        (5, "balance_sources", "1"), (6, "eval_every", "10"),
        (7, "matryoshka_prefixes", "4,8"), (8, "matryoshka_prefix_weight", "0.5"),
        (9, "shards_dir", str(other_shards)),
        (10, "layer", "24"), (11, "max_extra_tokens", "1000"),
        (12, "seed", "1"), (13, "text_val_every", "5"), (14, "extra_val_fraction", "0.1"),
        (15, "extra_train_token_sources", str(other_extra)),
    ):
        changed = requested.copy()
        changed[index] = replacement
        mismatch = subprocess.run([*args, *changed], capture_output=True, text=True)
        assert mismatch.returncode == 3, mismatch.stderr
        assert f"{key} (saved=" in mismatch.stderr

    for key, value in (("run_id", "different"), ("n_shards", 2)):
        changed = {**config, "train_provenance": {**config["train_provenance"], key: value}}
        atomic_json(output / "config.json", changed)
        mismatch = subprocess.run([*args, *requested], capture_output=True, text=True)
        assert mismatch.returncode == 3, mismatch.stderr
        assert f"{key} (saved=" in mismatch.stderr

    atomic_json(output / "config.json", config)
    missing = subprocess.run([*args, *requested[:-1], str(tmp_path / "missing.npy")],
                             capture_output=True, text=True)
    assert missing.returncode == 3, missing.stderr
    assert "could not verify extra_train_token_sources" in missing.stderr
    assert "missing.npy" in missing.stderr

    atomic_json(output / "config.json", {**config, "train_provenance": []})
    malformed = subprocess.run([*args, *requested], capture_output=True, text=True)
    assert malformed.returncode == 3, malformed.stderr
    assert "could not verify train_provenance" in malformed.stderr

    for key in ("layer", "seed", "text_val_every", "extra_val_fraction"):
        changed = {**config, key: str(config[key])}
        for invalid in (changed, {k: v for k, v in config.items() if k != key}):
            atomic_json(output / "config.json", invalid)
            mismatch = subprocess.run([*args, *requested], capture_output=True, text=True)
            assert mismatch.returncode == 3, mismatch.stderr
            assert f"could not verify {key}" in mismatch.stderr

    no_extra = {k: v for k, v in config.items() if k not in ("extra_train_token_sources", "max_extra_tokens")}
    atomic_json(output / "config.json", {**no_extra, "extra_val_fraction": 0.0})
    matching = subprocess.run([*args, *requested[:11], "", "0", "10", "0.0"], capture_output=True, text=True)
    assert matching.returncode == 0, matching.stderr

    atomic_json(output / "metrics.json", {**metrics, "matryoshka_prefixes": [4, 8]})
    nested = [*requested[:7], "4,8", *requested[8:11], "", "0", "10", "0.0"]
    matching = subprocess.run([*args, *nested], capture_output=True, text=True)
    assert matching.returncode == 0, matching.stderr
    mismatch = subprocess.run([*args, *requested[:11], "", "0", "10", "0.0"], capture_output=True, text=True)
    assert mismatch.returncode == 3 and "matryoshka_prefixes (saved=" in mismatch.stderr, mismatch.stderr

    atomic_json(output / "metrics.json", {**metrics, "matryoshka_prefixes": [4, 8], "matryoshka_prefix_weight": 0.25})
    weighted = [*requested[:7], "4,8", "0.25", *requested[9:11], "", "0", "10", "0.0"]
    matching = subprocess.run([*args, *weighted], capture_output=True, text=True)
    assert matching.returncode == 0, matching.stderr
    mismatch = subprocess.run([*args, *nested], capture_output=True, text=True)
    assert mismatch.returncode == 3 and "matryoshka_prefix_weight (saved=" in mismatch.stderr, mismatch.stderr


@pytest.mark.skipif(not shutil.which("bash"), reason="bash is unavailable")
def test_completed_seed_verifier_error_aborts_job(tmp_path):
    sbatch = Path(__file__).resolve().parents[2] / "stroop" / "sae_train.sbatch"
    output = tmp_path / "a12_s0"
    output.mkdir()
    for filename in ("sae.pt", "config.json", "metrics.json"):
        (output / filename).touch()
    shell = """
fake_python() {
    case "$1:$2" in
        -m:experiments.stroop.sae_collect) return 0 ;;
        -c:*) return 7 ;;
        *) touch "$SAE_ROOT/training-started" ;;
    esac
}
source experiments/stroop/sae_train.sbatch
"""
    env = {**os.environ, "SLURM_SUBMIT_DIR": ".", "SAE": "a12", "SEEDS": "0",
           "SAE_ROOT": Path(os.path.relpath(tmp_path, sbatch.parents[2])).as_posix(),
           "VENV": (tmp_path / "no-venv").as_posix(),
           "PY": "fake_python", "SUMMARY": "0"}
    result = subprocess.run([shutil.which("bash"), "-c", shell], cwd=sbatch.parents[2],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 7, result.stderr
    assert "Verification of completed seed a12_s0 failed with exit status 7. Training aborted." in result.stderr
    assert not (tmp_path / "training-started").exists()


@pytest.mark.parametrize("count", [1, 4])
def test_cli_balance_sources_rejects_constant_extra_tokens(tokens, tmp_path, capsys, count):
    task, val = tokens
    extra = np.ones((count, task.shape[1]), dtype=np.float32)
    message = "requires positive, finite variance in each source"
    with pytest.raises(ValueError, match=message):
        train.train_sae(
            np.concatenate([task, extra]), val, width=16, k=2, steps=3, batch_size=8,
            source_sizes=(len(task), count), balance_sources=True,
        )

    extra_path = tmp_path / "constant.npy"
    np.save(extra_path, extra)
    with pytest.raises(SystemExit) as error:
        train.main([
            "--standin", "--standin-d", "8", "--layer", "6", "--output", str(tmp_path / "out"),
            "--width", "16", "--k", "2", "--steps", "3", "--batch-size", "8", "--device", "cpu",
            "--max-train-tokens", "40", "--balance-sources", "--extra-train-tokens", str(extra_path),
        ])
    assert error.value.code == 2
    assert f"error: --balance-sources {message}" in capsys.readouterr().err
