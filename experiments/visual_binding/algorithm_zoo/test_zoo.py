"""Tests of the forward calculations and the interpretation controls."""

import torch
import pytest
from .model import Binding, MIX, A, C, S, MEM, ANS, ROUTES, analytic, scenes
from .benchmark import (
    positions,
    directions,
    KEY,
    corner_run,
    sites,
    SEEDS,
    branch_edits,
)


@pytest.mark.parametrize("name", MIX)
def test_equations_and_permutations(name):
    p = positions(100, 20)
    inputs, labels, order = scenes(p, 2)
    q, s, c = inputs
    assert not q[..., MEM].any() and not q[..., ANS].any()
    assert not s[..., C].any() and not c[..., S].any()
    model = Binding(name)
    y, _, obs = model(inputs)
    assert torch.equal(y.argmax(2), labels)
    torch.testing.assert_close(obs["score"], analytic(name, p, order))
    torch.testing.assert_close(y, model((q, s.roll(1, 1), c.flip(1)))[0])
    torch.testing.assert_close(y[:, [1]], model((q[:, [1]], s, c))[0])
    torch.testing.assert_close(y, Binding(name, True)(inputs)[0])
    # Re-pair colors with different sites while preserving the color multiset.
    swapped = c.clone()
    swapped[..., C] = c[..., C].roll(1, 1)
    assert (model((q, s, swapped))[0].argmax(2) != labels).all()


@pytest.mark.parametrize("name", MIX)
def test_known_routes(name):
    x, labels, _ = scenes(positions(77, 12), 90)
    model = Binding(name)
    q = model(x)[2]["q"]
    scores = branch_edits(model, x, labels, q)
    for route, w in zip(ROUTES, MIX[name]):
        assert scores[route + "_only"]["correct"] == (labels.numel() if w else 0)
        assert scores[route + "_delete"]["ties"] == (labels.numel() if w == 1 else 0)


def test_inactive_keys_and_ramp_support():
    commands, _ = directions(KEY)
    train = (torch.cartesian_prod(torch.arange(9), torch.arange(9)) == 4).any(1)
    for restricted in [False, True]:
        m = Binding("id", restricted)
        k = KEY @ m.read.k.weight[:, A].T
        u, err = directions(k)
        assert err < 1e-10
        if not restricted:
            torch.testing.assert_close(u, commands)
        test = corner_run(m, SEEDS[0], u, sites(m), directions(k, train)[0])
        assert test["k_add"]["correct"] == 256 and test["remove"]["correct"] == 256
        assert test["held_add"]["correct"] == (0 if restricted else 256)


def test_hybrid_bias():
    m = Binding("hybrid")
    u, _ = directions(KEY)
    test = corner_run(
        m, SEEDS[0], u, sites(m), directions(KEY, (KEY[:, :2] == 0).any(1))[0]
    )
    assert test["delete_coordinate"]["correct"] == 256
    assert test["zero_slope"]["correct"] == test["remove"]["correct"] == 0


@pytest.mark.parametrize("name", MIX)
def test_score_identification(name):
    from .identify import predict

    result = predict(Binding(name))
    for key in ("coordinate", "fourier", "id"):
        assert result[key]["top1"] == result["test"]
    coeff = torch.tensor(result["joint"]["coefficients"], dtype=torch.float64)
    torch.testing.assert_close(
        coeff, 4 * torch.tensor(MIX[name], dtype=torch.float64), rtol=0, atol=0.0003
    )
    assert result["joint"]["relative_error"] < 0.00002


def test_serialization(tmp_path):
    p = positions(71, 6)
    x, _, _ = scenes(p, 72)
    file = tmp_path / "model.pt"
    original = Binding("id")
    torch.save(original.state_dict(), file)
    loaded = Binding("coordinate")
    loaded.load_state_dict(torch.load(file, weights_only=True))
    torch.testing.assert_close(original(x)[0], loaded(x)[0])
