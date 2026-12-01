"""Verify anti-dead training, checkpoint resume, and extra-token evaluation."""

import json
import math

import numpy as np
import pytest
import torch

from experiments.sae_analysis import train
from experiments.sae_analysis.sae import TopKSAE


@pytest.fixture
def tokens():
    rng = np.random.default_rng(4)
    return rng.normal(size=(64, 8)).astype(np.float32), rng.normal(size=(24, 8)).astype(np.float32)


def assert_models_equal(actual, expected):
    for name, value in actual.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0, msg=name)


def test_resampling_defaults_preserve_trajectory(tokens):
    options = dict(width=32, k=2, steps=20, batch_size=16, dead_steps=2)
    implicit, implicit_metrics = train.train_sae(*tokens, **options)
    explicit, explicit_metrics = train.train_sae(
        *tokens, **options, aux_k=None, resample_every=0, resample_until=None,
        resample_pool=16384, resample_enc_scale=0.2, data_on_device=False,
    )
    assert_models_equal(implicit, explicit)
    assert implicit_metrics["resample_log"] == explicit_metrics["resample_log"] == []


def test_resampling_revives_dead_latents(tokens):
    options = dict(width=64, k=2, steps=300, batch_size=16, dead_steps=20)
    _, baseline = train.train_sae(*tokens, **options)
    model, metrics = train.train_sae(*tokens, **options, resample_every=50)

    assert [row["step"] for row in metrics["resample_log"]] == [50, 100, 150]
    assert any(row["n_resampled"] > 0 for row in metrics["resample_log"])
    torch.testing.assert_close(model.W_dec.norm(dim=0), torch.ones(model.width), rtol=0, atol=1e-5)
    assert metrics["train"]["dead_fraction"] < baseline["train"]["dead_fraction"]


def test_resume_with_resampling(tokens, tmp_path):
    options = dict(width=32, k=2, steps=30, batch_size=8, dead_steps=2,
                   resample_every=5, resample_until=30, resample_pool=24)
    expected, expected_metrics = train.train_sae(*tokens, **options)
    path = tmp_path / "train_state.pt"
    _, partial = train.train_sae(*tokens, **options, state_path=path, stop_at_step=10)
    assert partial["step"] == 10
    assert partial["resample_log"][0]["n_resampled"] > 0

    model, metrics = train.train_sae(*tokens, **options, state_path=path, resume=True)
    assert_models_equal(model, expected)
    assert metrics["resample_log"] == expected_metrics["resample_log"]
    assert metrics["resample_log"][-1]["step"] == 25


def test_resume_legacy_state(tokens, tmp_path):
    options = dict(width=32, k=2, steps=20, batch_size=16, dead_steps=2)
    expected, _ = train.train_sae(*tokens, **options)
    path = tmp_path / "train_state.pt"
    train.train_sae(*tokens, **options, state_path=path, stop_at_step=10)
    state = torch.load(path, map_location="cpu")
    del state["resample_generator"], state["resample_log"]
    for key in ("resample_every", "resample_until", "resample_pool", "resample_enc_scale", "data_on_device"):
        del state["train_config"][key]
    torch.save(state, path)

    model, metrics = train.train_sae(*tokens, **options, state_path=path, resume=True)
    assert_models_equal(model, expected)
    assert metrics["resample_log"] == []


@pytest.mark.parametrize("cap", [None, 5])
def test_cli_extra_token_validation(tokens, tmp_path, cap, capsys):
    extra = tokens[1]
    extra_path = tmp_path / "extra.npy"
    np.save(extra_path, extra)
    output = tmp_path / "out"
    args = [
        "--standin", "--standin-d", "8", "--layer", "6", "--output", str(output),
        "--width", "16", "--k", "2", "--steps", "3", "--batch-size", "8", "--device", "cpu",
        "--aux-k", "256", "--dead-steps", "0", "--seed", "7",
        "--extra-train-tokens", str(extra_path), "--extra-val-fraction", "0.2",
    ]
    if cap is not None:
        args.extend(["--max-extra-tokens", str(cap)])
    train.main(args)

    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    n_val = round(0.2 * len(extra))
    assert config["aux_k"] == metrics["aux_k"] == 256
    assert config["extra_val_fraction"] == 0.2
    assert config["n_extra_val"] == n_val
    assert config["n_extra_train"] == (len(extra) - n_val if cap is None else cap)
    assert "val_mix" in metrics
    model = TopKSAE.from_checkpoint(output / "sae.pt")
    val_order = np.random.default_rng(7).permutation(len(extra))[:n_val]
    assert metrics["val_extra"] == train.evaluate(model, extra[val_order])
    summary = capsys.readouterr().out
    assert "dead fraction (val)" in summary
    assert "dead fraction (train)" in summary


def test_cli_large_held_out_extra_tokens_produce_finite_metrics(tokens, tmp_path):
    extra = tokens[1].copy()
    held_out_row = np.random.default_rng(7).permutation(len(extra))[0]
    extra[held_out_row, 0] = 1e20
    extra_path = tmp_path / "extra.npy"
    np.save(extra_path, extra)
    output = tmp_path / "out"
    train.main([
        "--standin", "--standin-d", "8", "--layer", "6", "--output", str(output),
        "--width", "16", "--k", "2", "--steps", "3", "--batch-size", "8", "--device", "cpu",
        "--seed", "7", "--extra-train-tokens", str(extra_path), "--extra-val-fraction", "0.5",
    ])

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    json.dumps(metrics, allow_nan=False)
    for split in ("val_extra", "val_mix", "train"):
        for name, value in metrics[split].items():
            if name == "fvu" and value is None:
                continue
            assert value is not None and math.isfinite(value), (split, name, value)


@pytest.mark.parametrize("copy_source", [False, True])
def test_cli_duplicate_extra_token_sources(tokens, tmp_path, copy_source):
    extra_path = tmp_path / "extra.npy"
    np.save(extra_path, tokens[1])
    repeated_path = extra_path
    if copy_source:
        repeated_path = tmp_path / "extra_copy.npy"
        repeated_path.write_bytes(extra_path.read_bytes())
    args = [
        "--standin", "--standin-d", "8", "--layer", "6",
        "--width", "16", "--k", "2", "--steps", "3", "--batch-size", "8", "--device", "cpu",
        "--extra-train-tokens", str(extra_path), str(repeated_path),
    ]
    with pytest.raises(ValueError, match="Duplicate --extra-train-tokens source with held-out split") as error:
        train.main([*args, "--output", str(tmp_path / "split"), "--extra-val-fraction", "0.2"])
    assert str(error.value).endswith(str(repeated_path))

    output = tmp_path / "no_split"
    train.main([*args, "--output", str(output), "--extra-val-fraction", "0"])
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["n_extra_train"] == 2 * len(tokens[1])
    assert config["n_extra_val"] == 0
    assert (output / "sae.pt").is_file()


@pytest.mark.parametrize("invalid_value", [np.nan, 1e39], ids=["nan", "float32_overflow"])
def test_cli_rejects_invalid_held_out_extra_tokens(tokens, tmp_path, invalid_value):
    extra = tokens[1].astype(np.float64)
    held_out_row = np.random.default_rng(7).permutation(len(extra))[0]
    extra[held_out_row, 0] = invalid_value
    extra_path = tmp_path / "extra.npy"
    np.save(extra_path, extra)

    with pytest.raises(ValueError, match="must contain finite floating-point values") as error:
        train.main([
            "--standin", "--standin-d", "8", "--layer", "6", "--output", str(tmp_path / "out"),
            "--width", "16", "--k", "2", "--steps", "3", "--batch-size", "8", "--device", "cpu",
            "--seed", "7", "--extra-train-tokens", str(extra_path), "--extra-val-fraction", "0.5",
        ])
    assert str(extra_path) in str(error.value)


def test_data_on_device_cpu_fallback(tokens):
    options = dict(width=32, k=2, steps=20, batch_size=16, dead_steps=2, device="cpu")
    expected, _ = train.train_sae(*tokens, **options, data_on_device=False)
    with pytest.warns(UserWarning, match="data_on_device requires a CUDA device") as recorded:
        model, _ = train.train_sae(*tokens, **options, data_on_device=True)
    assert len(recorded) == 1
    assert_models_equal(model, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_resident_data_uses_same_batch_indices(tokens, monkeypatch):
    original_randint = torch.randint
    draws = []

    def record_randint(*args, **kwargs):
        indices = original_randint(*args, **kwargs)
        if kwargs.get("generator") is not None:
            draws.append(indices.clone())
        return indices

    monkeypatch.setattr(torch, "randint", record_randint)
    options = dict(width=32, k=2, steps=5, batch_size=16, dead_steps=0, log_every=1,
                   resample_every=2, resample_pool=32)
    train.train_sae(*tokens, **options, device="cpu")
    cpu_draws = draws.copy()
    draws.clear()

    _, metrics = train.train_sae(*tokens, **options, device="cuda", data_on_device=True)
    assert len(draws) == len(cpu_draws) == len(metrics["history"]) == options["steps"]
    for cuda_indices, cpu_indices in zip(draws, cpu_draws):
        torch.testing.assert_close(cuda_indices, cpu_indices, rtol=0, atol=0)
    assert all(np.isfinite(row["train_mse"]) and np.isfinite(row["aux_loss"]) for row in metrics["history"])
