"""Numerical and rendering checks for dense visual readout experiments."""
import numpy as np
import pytest
import torch

pytest.importorskip("modal")
from experiments.visual_binding.spectral.query_function import SHAPES, NAMES, make_edits, render
from experiments.visual_binding.spectral.analyze_query_function import TOKENS, moments, factorial


def test_equal_area_and_orientation():
    masks = np.stack([render([(0,0,34,k,"red")],"#fff")[1][0] for k in SHAPES])
    assert np.ptp(masks.sum(1))/masks.sum(1).mean() < .025
    a = moments(masks,np.zeros(2))
    assert a["aspect"][1] > 0 > a["aspect"][2]
    assert a["tilt"][3] > 0 > a["tilt"][4]
    assert len(TOKENS)==256


def test_band_removal_and_recovery():
    g = torch.Generator().manual_seed(42)
    q = torch.randn(3,64,generator=g)
    axes = torch.eye(64)[:16]
    src,energy = make_edits(*q,axes,42)
    out = dict(zip(NAMES,src,strict=True))
    for j in range(5):
        delta = out[f"only_{j}"]-q[0]
        torch.testing.assert_close(q[1]-out[f"remove_{j}"],delta)
        torch.testing.assert_close((q[1]-out[f"control_{j}"]).square().sum(),energy[j])
    torch.testing.assert_close(out["rank16"]-q[0],q[1]-out["only_4"])


def test_factorial_effects():
    data = np.zeros((24,2,8))
    data[:,1] += 3
    data[:,:,2] += 2
    s = factorial(data)
    assert s["whole"][0] == 5 and s["query"][0] == 2 and s["receiver"][0] == 3
