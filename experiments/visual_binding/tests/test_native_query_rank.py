"""Analytic checks for finite-grid geometry and increment subspaces."""
import numpy as np
import pytest

pytest.importorskip("modal")
from experiments.visual_binding.spectral.analyze_native_query_rank import angles, bending, planes
from experiments.visual_binding.spectral.native_query_rank import basis, increments


def test_flat_and_curved_grids():
    x, y = np.meshgrid([-1., 0, 1], [-1., 0, 1])
    flat = np.stack((x, y, x*0), -1).reshape(9, 3)
    turn, bend = bending(flat)
    np.testing.assert_allclose(turn, 0)
    np.testing.assert_allclose(bend, 0)
    q = flat.copy()
    q[:, 2] = q[:, 0]**2
    turn, bend = bending(q)
    np.testing.assert_allclose(turn[0], 90)
    np.testing.assert_allclose(turn[1], 0)
    np.testing.assert_allclose(bend, [1/np.sqrt(2), 0])
    local = planes(q)
    np.testing.assert_allclose(angles(local[0], local[1]), [0, 90], atol=1e-5)


def test_increment_svd_and_translation():
    rng = np.random.default_rng(23)
    q = rng.standard_normal((2, 3, 9, 80))
    x = increments(q).reshape(-1, 80)
    np.testing.assert_allclose(increments(q+3), increments(q), atol=1e-14)
    s, v = basis(x, 4)
    _, direct, vt = np.linalg.svd(x, full_matrices=False)
    np.testing.assert_allclose(s[:48], direct[:48])
    np.testing.assert_allclose(v.T@v, vt[:4].T@vt[:4], atol=1e-12)
