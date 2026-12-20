"""Check coordinate conventions, held-out geometry and query contrasts."""

import numpy as np
from experiments.visual_binding.geometry.analyze_address_alignment import (
    P,
    FIT,
    TEST,
    HELD,
    AX,
    CARD,
    metrics,
    grid_q,
    SLOTS,
    sec,
)


def test_protocol():
    assert len(HELD) == 48 and len(TEST) == 16
    assert set(FIT).isdisjoint(TEST)
    assert set(AX).isdisjoint(HELD)
    np.testing.assert_allclose(sec(P[None, CARD])[0], np.eye(2))
    np.testing.assert_allclose(
        grid_q(SLOTS * 448 / 3 / 28), np.tile(np.eye(2), (48, 1, 1))
    )


def test_metrics():
    k = np.tile(P, (24, 1, 1)).astype(float)
    u = np.eye(2) * 48
    for sign in [1, -1]:
        out = metrics(k, sign * u)
        np.testing.assert_allclose(out["r"], [sign, sign])
        np.testing.assert_allclose(out["r2"], int(sign == 1))
        assert out["off_axis_positive"] == int(sign == 1)
        np.testing.assert_allclose(out["affine_r2"], 1)
    k[TEST] += 10
    out = metrics(k, u)
    assert out["absolute_r2"] < 0
    np.testing.assert_allclose(out["r2"], 1)
