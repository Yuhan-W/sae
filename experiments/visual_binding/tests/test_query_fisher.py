import numpy as np

from experiments.visual_binding.spectral.analyze_query_fisher import components


def test_fisher_and_full_step_kl():
    native = np.array([0.1, 0.3, 0.4, 0.2])
    for u in [np.array([1.5, -0.5]), np.array([-90.0, -90.0]), np.array([0.3, 2.0])]:
        mass, profile, km, kp = components(native[:2], u)
        delta = np.r_[u, 0.0, 0.0]
        edited = native * np.exp(delta)
        edited /= edited.sum()
        np.testing.assert_allclose(km + kp, native @ np.log(native / edited))
        np.testing.assert_allclose(mass + profile, native @ delta**2 - (native @ delta) ** 2)
        np.testing.assert_allclose(
            2 * components(native[:2], 1e-5 * u)[2:].sum() / 1e-10, mass + profile, rtol=1e-4
        )
        if u[0] == u[1]:
            np.testing.assert_allclose([profile, kp], 0.0, atol=1e-12)
        if native[:2] @ u == 0:
            assert mass == 0
