"""Positive and negative controls on the geometry diagnostics."""

import numpy as np
from experiments.visual_binding.geometry.analyze_functional_geometry import basic, P, N, movement, pairs


def test_linear():
    z = np.tile(P, (24, 1)).astype(float)
    gram = z @ z.T
    r = basic(gram[:N, :N])
    np.testing.assert_allclose(
        [r[k] for k in ["additive", "xy", "distance", "rectangle"]], 1
    )
    assert r["rank90"] == 2
    for axis in range(2):
        stats = movement(gram, axis, 1)
        for v in stats.values():
            np.testing.assert_allclose(v, 1, atol=1e-8)


def test_categorical():
    a = np.eye(9)[P + 4].reshape(N, 18)
    a -= a.mean(0)
    g = a @ a.T
    r = basic(g)
    np.testing.assert_allclose([r["rectangle"], r["additive"]], 1)
    np.testing.assert_allclose(r["xy"], 0.125)
    p = pairs(g, 0, 1)
    assert p["other_interval"] < 0 and p["same_interval"] > 0.999
    s = -((P[:, None] - P[None, :]) ** 2).sum(2).astype(float)
    s -= s.mean(1, keepdims=True)
    s -= s.mean(0)
    np.testing.assert_allclose(basic(s @ s.T)["xy"], 1)
    assert basic(np.eye(N) - 1 / N)["rectangle"] < 0


def test_phase_rotation():
    t = 2 * np.pi * P / 9
    a = np.tile(np.column_stack([np.sin(t), np.cos(t)]), (24, 1))
    r = movement(a @ a.T, 0, 1)
    assert r["operator"].min() > 0.999
    assert r["constant"].max() < 0.05


def test_translated_spot():
    from experiments.visual_binding.geometry.align_functional_steps import compare

    z = np.eye(256)[16 * (P[:, 1] + 8) + P[:, 0] + 8]
    for axis in range(2):
        absolute, aligned, reverse = compare(z, axis)
        np.testing.assert_allclose(aligned, 1)
        assert reverse < 0.01 and absolute < 0.01


def test_relative_and_absolute_predictions():
    from experiments.visual_binding.geometry.matched_qk import centered, predictions, offset, even, phi

    rng = np.random.default_rng(132)
    kernel = rng.normal(size=(2, 289))[:, offset] + rng.normal(size=(2, 81, 1))
    absolute = rng.normal(size=(2, 1, 81)) + rng.normal(size=(2, 81, 1))
    for both in [False, True]:
        y = kernel + absolute if both else kernel
        np.testing.assert_allclose(
            predictions(y, both)["relative"], centered(y[:, ~even], both), atol=1e-9
        )
    np.testing.assert_allclose(
        predictions(absolute, False)["absolute"],
        centered(absolute[:, ~even]),
        atol=1e-9,
    )
    y = phi @ rng.normal(size=(2, 4, 4)) @ phi.T + absolute
    np.testing.assert_allclose(
        predictions(y, True)["quadratic"], centered(y[:, ~even], True), atol=1e-9
    )
