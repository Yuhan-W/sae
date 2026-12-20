import numpy as np
import torch

from experiments.visual_binding.circuits.writer_removal import parts
from experiments.visual_binding.circuits.analyze_writer_alignment import ci


def test_matching_and_projection():
    rng = torch.Generator().manual_seed(15)
    x, g = torch.randn(2, 3, 128, generator=rng)
    aligned, orth = parts(x, g, rng)
    torch.testing.assert_close((aligned * g).sum(-1), (x * g).sum(-1))
    torch.testing.assert_close(aligned.norm(dim=-1), orth.norm(dim=-1))
    torch.testing.assert_close((orth * g).sum(-1), torch.zeros(3), atol=2e-6, rtol=0)
    assert not (parts(x * 0, g, rng)[0]).any()


def test_group_bootstrap():
    x = np.arange(24)[:, None] * np.array([1.0, 2.0])
    summary = np.array(ci(x))
    np.testing.assert_allclose(summary[1], summary[0] * 2)
    np.testing.assert_allclose(summary[:, 0], x.mean(0))


def test_head_and_mask_contrasts():
    # Check vectorized indexing against explicit paired selection.
    t = torch.arange(6 * 3 * 28 * 4).reshape(6, 3, 28, 4)
    ix = torch.arange(3)
    torch.testing.assert_close(
        t[:, ix, :, ix + 1].transpose(0, 1), torch.stack([t[:, i, :, i + 1] for i in ix], 1)
    )
