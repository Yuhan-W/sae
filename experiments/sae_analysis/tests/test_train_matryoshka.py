"""Verify the optional Matryoshka (nested prefix) reconstruction loss."""

import numpy as np
import pytest
import torch

from experiments.sae_analysis import train
from experiments.sae_analysis.sae import TopKSAE


@pytest.fixture
def tokens():
    rng = np.random.default_rng(7)
    return rng.normal(size=(64, 8)).astype(np.float32), rng.normal(size=(24, 8)).astype(np.float32)


def test_matryoshka_error_matches_hand_computation():
    torch.manual_seed(0)
    model = TopKSAE(d=5, width=6, k=3)
    with torch.no_grad():
        model.b_dec.copy_(torch.randn(5))
    x = torch.randn(4, 5)
    x_hat, z = model(x)
    full = (x - x_hat).square().sum(dim=-1)
    expected = full.clone()
    for p in (2, 4):
        manual = torch.zeros_like(x) + model.b_dec
        for j in range(p):
            manual = manual + z[:, j:j + 1] * model.W_dec[:, j]
        expected = expected + (x - manual).square().sum(dim=-1)
    expected = expected / 3
    actual = train._matryoshka_error(model, x, z, (2, 4), full)
    torch.testing.assert_close(actual, expected)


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
