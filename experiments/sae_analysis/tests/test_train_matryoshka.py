"""Verify the optional Matryoshka (nested prefix) reconstruction loss."""

import json

import numpy as np
import pytest
import torch

from experiments.sae_analysis import train
from experiments.sae_analysis.sae import TopKSAE


@pytest.fixture
def tokens():
    rng = np.random.default_rng(7)
    return rng.normal(size=(64, 8)).astype(np.float32), rng.normal(size=(24, 8)).astype(np.float32)


@pytest.mark.parametrize("weight", [None, 0.3])
def test_matryoshka_error_matches_hand_computation(weight):
    torch.manual_seed(0)
    model = TopKSAE(d=5, width=6, k=3)
    with torch.no_grad():
        model.b_dec.copy_(torch.randn(5))
    x = torch.randn(4, 5)
    x_hat, z = model(x)
    full = (x - x_hat).square().sum(dim=-1)
    expected = full / 3 if weight is None else (1 - weight) * full
    prefix_weight = 1 / 3 if weight is None else weight / 2
    for p in (2, 4):
        manual = torch.zeros_like(x) + model.b_dec
        for j in range(p):
            manual = manual + z[:, j:j + 1] * model.W_dec[:, j]
        expected = expected + prefix_weight * (x - manual).square().sum(dim=-1)
    actual = train._matryoshka_error(model, x, z, (2, 4), full, weight=weight)
    torch.testing.assert_close(actual, expected)


def test_weighted_error_matches_equal_average():
    torch.manual_seed(0)
    model = TopKSAE(d=5, width=10, k=4)
    x = torch.randn(4, 5)
    x_hat, z = model(x)
    full = (x - x_hat).square().sum(dim=-1)
    args = (model, x, z, (1, 2, 4, 7), full)
    torch.testing.assert_close(train._matryoshka_error(*args, weight=0.8), train._matryoshka_error(*args))


@pytest.mark.parametrize("weight,prefixes", [
    *((weight, (4, 16)) for weight in (0, 1, -0.1, 1.5, float("nan"), True)),
    (0.5, None),
])
def test_invalid_prefix_weights_rejected(tokens, weight, prefixes):
    with pytest.raises(ValueError, match="matryoshka_prefix_weight"):
        train.train_sae(*tokens, width=32, k=2, steps=2, batch_size=16,
                        matryoshka_prefixes=prefixes, matryoshka_prefix_weight=weight)


def test_prefix_weight_recorded_only_when_given(tokens):
    options = dict(width=32, k=2, steps=2, batch_size=16, matryoshka_prefixes=(4, 16))
    _, unweighted = train.train_sae(*tokens, **options)
    _, weighted = train.train_sae(*tokens, **options, matryoshka_prefix_weight=0.5)
    assert "matryoshka_prefix_weight" not in unweighted
    assert weighted["matryoshka_prefix_weight"] == 0.5


@pytest.mark.parametrize("resume_weight", [None, 0.25])
def test_resume_refuses_mismatched_prefix_weight(tokens, tmp_path, resume_weight):
    options = dict(width=32, k=2, steps=6, batch_size=16, state_path=tmp_path / "state.pt",
                   matryoshka_prefixes=(4, 16))
    train.train_sae(*tokens, **options, stop_at_step=3, matryoshka_prefix_weight=0.5)
    with pytest.raises(ValueError, match="matryoshka_prefix_weight"):
        train.train_sae(*tokens, **options, resume=True, matryoshka_prefix_weight=resume_weight)


@pytest.mark.parametrize("prefixes", [(), (0, 4), (4, 4), (8, 4), (4, 32), (2.5,), (True,)])
def test_invalid_prefixes_rejected(tokens, prefixes):
    with pytest.raises(ValueError, match="matryoshka_prefixes"):
        train.train_sae(*tokens, width=32, k=2, steps=2, batch_size=16, matryoshka_prefixes=prefixes)


def test_prefix_training_records_config_and_changes_trajectory(tokens):
    options = dict(width=32, k=2, steps=10, batch_size=16)
    plain, plain_metrics = train.train_sae(*tokens, **options)
    nested, metrics = train.train_sae(*tokens, **options, matryoshka_prefixes=(4, 16))
    assert "matryoshka_prefixes" not in plain_metrics
    assert metrics["matryoshka_prefixes"] == [4, 16]
    assert isinstance(nested, TopKSAE)
    assert not torch.equal(plain.W_dec, nested.W_dec)


def test_prefix_beyond_last_latent_gets_no_prefix_gradient():
    torch.manual_seed(1)
    model = TopKSAE(d=4, width=6, k=6)
    x = torch.randn(3, 4)
    _, z = model(x)
    loss = train._matryoshka_error(model, x, z, (2,), torch.zeros(3)).sum()
    loss.backward()
    assert torch.count_nonzero(model.W_dec.grad[:, 2:]) == 0
    assert torch.count_nonzero(model.W_dec.grad[:, :2]) > 0


@pytest.mark.parametrize("resume_prefixes", [None, (4, 8)])
def test_resume_refuses_mismatched_prefixes(tokens, tmp_path, resume_prefixes):
    state = tmp_path / "state.pt"
    options = dict(width=32, k=2, steps=6, batch_size=16, state_path=state)
    train.train_sae(*tokens, **options, stop_at_step=3, matryoshka_prefixes=(4, 16))
    with pytest.raises(ValueError, match="matryoshka_prefixes"):
        train.train_sae(*tokens, **options, resume=True, matryoshka_prefixes=resume_prefixes)


def test_resume_with_same_prefixes_matches_uninterrupted(tokens, tmp_path):
    options = dict(width=32, k=2, steps=6, batch_size=16, matryoshka_prefixes=(4, 16))
    straight, _ = train.train_sae(*tokens, **options)
    state = tmp_path / "state.pt"
    train.train_sae(*tokens, **options, state_path=state, stop_at_step=3)
    resumed, metrics = train.train_sae(*tokens, **options, state_path=state, resume=True)
    assert metrics["completed"]
    for name, value in resumed.state_dict().items():
        torch.testing.assert_close(value, straight.state_dict()[name], rtol=0, atol=0, msg=name)


def test_cli_rejects_bad_prefix_list(tmp_path):
    with pytest.raises(SystemExit):
        train.main(["--standin", "--layer", "0", "--width", "16", "--matryoshka-prefixes", "8,4",
                    "--output", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        train.main(["--standin", "--layer", "0", "--width", "16", "--matryoshka-prefixes", "a,b",
                    "--output", str(tmp_path / "out2")])


@pytest.mark.parametrize("options", [["0.5"], ["1", "--matryoshka-prefixes", "4,8"]])
def test_cli_rejects_invalid_prefix_weight(tmp_path, capsys, options):
    with pytest.raises(SystemExit) as error:
        train.main(["--standin", "--layer", "0", "--width", "16",
                    "--output", str(tmp_path), "--matryoshka-prefix-weight", *options])
    assert error.value.code == 2
    assert "--matryoshka-prefix-weight" in capsys.readouterr().err


def test_cli_records_prefix_weight(tmp_path):
    output = tmp_path / "out"
    train.main(["--standin", "--layer", "6", "--width", "16", "--k", "2", "--steps", "2",
                "--matryoshka-prefixes", "4,8", "--matryoshka-prefix-weight", "0.25",
                "--output", str(output)])
    assert json.loads((output / "config.json").read_text())["matryoshka_prefix_weight"] == 0.25
